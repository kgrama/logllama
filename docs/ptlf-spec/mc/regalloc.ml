(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* regalloc.ml -- Target-independent Iterated Register Coalescing        *)
(*   (Chaitin-Briggs / George-Appel) graph-coloring register allocator   *)
(*   with loop-depth spill weighting, move coalescing, and call-site     *)
(*   live-range splitting for both GPR and vector register classes.      *)
(* ===================================================================== *)

open Mir

module IntSet = Set.Make(Int)
module IntMap = Map.Make(Int)

type reg_class =
  | RCGpr
  | RCVec

type target_regs = {
  gpr_callee : int list;
  gpr_caller : int list;
  vec_caller : int list;
  allow_b256 : bool;
  (* callees the encoder lowers inline using only non-allocatable scratch regs *)
  inline_callee : string -> bool;
  (* BAsr / BLsl / BU32Shr are lowered inline, not as helper calls *)
  inline_shifts : bool;
}

type alloc_result = {
  gpr_reg         : (vreg, int) Hashtbl.t;
  vec_reg         : (vreg, int) Hashtbl.t;
  used_gpr_callee : int list;
  (* Per-instruction caller-save sets keyed by (block_idx, instr_idx):
     list of (vreg, phys_reg) live across that call and in a caller-saved reg. *)
  call_save_gpr   : (int * int, (vreg * int) list) Hashtbl.t;
  call_save_vec   : (int * int, (vreg * int) list) Hashtbl.t;
}

let reg_class_of_ty ~allow_b256 = function
  | TI32 | TI64 | TPtr -> Some RCGpr
  | TV16 | TV32 -> Some RCVec
  | TB256 -> if allow_b256 then Some RCVec else None
  | TVoid | TStruct _ -> None

(* Extract (defs, uses, is_call, move_pair option) for an MIR instruction *)
let instr_def_use (tregs : target_regs) = function
  | IConstI32 (d, _) | IConstI64 (d, _) | ILeaSym (d, _) | IAlloca (d, _)
  | IV16Lanes d | IV32Lanes d ->
    ([d], [], false, None)
  | IMov (d, s) ->
    ([d], [s], false, Some (d, s))
  | II32ToI64S (d, s) | II32ToI64Z (d, s) | II64ToI32 (d, s)
  | ILoad (d, _, s, _) | IStructGet (d, s, _, _)
  | IV16Imm (d, _, s, _) | IV16LoadU (d, s) | IV16LoadU8 (d, s)
  | IV32Imm (d, _, s, _) | IV32LoadU (d, s) | IB8ShiftImm (d, _, s, _)
  | IB256LoadU (d, s) ->
    ([d], [s], false, None)
  | IV16HMaxU16 (d, s) ->
    ([d], [s], true, None)
  | IUnop (d, op, s) ->
    let is_c = match op with UAbs | UZToNat -> true | UNeg | UNotBool -> false in
    ([d], [s], is_c, None)
  | IBinop (d, op, a, b) ->
    let is_c = match op with
      | BAsr | BLsl | BU32Shr -> not tregs.inline_shifts
      | BZDiv | BZMod | BZPow | BTestBit | BU32Div | BU32Mod -> true
      | _ -> false
    in
    ([d], [a; b], is_c, None)
  | IBinop64 (d, _, a, b) | IPtrAdd (d, a, b) ->
    ([d], [a; b], false, None)
  | IStore (_, p, _, v) | IV16StoreU (p, v) | IV32StoreU (p, v) | IB256StoreU (p, v) ->
    ([], [p; v], false, None)
  | INth (d, idx, _, _, defv) ->
    ([d], [idx; defv], true, None)
  | IStructMake (d, _, fields) ->
    ([d], fields, false, None)
  | ICall (d, callee, args) ->
    ([d], args, not (tregs.inline_callee callee), None)
  | ICallVoid (_, args) ->
    ([], args, true, None)
  | IV16Op (d, op, args) ->
    let is_c = match op with V16LutLog1p | V16LutLog1m -> true | _ -> false in
    ([d], args, is_c, None)
  | IV32Op (d, _, args) ->
    ([d], args, false, None)

let term_uses_succs = function
  | TRet v -> ([v], [])
  | TRetVoid -> ([], [])
  | TJmp l -> ([], [l])
  | TBr (c, t, f) -> ([c], [t; f])

(* Estimate per-block loop depth via back-edges (succ_idx <= blk_idx) *)
let compute_loop_weights (fn : func) : float array =
  let n = List.length fn.fn_blocks in
  let lbl_to_idx = Hashtbl.create (n + 1) in
  List.iteri (fun i b -> Hashtbl.replace lbl_to_idx b.b_label i) fn.fn_blocks;
  let depth = Array.make n 0 in
  List.iteri (fun i b ->
    let _, succs = term_uses_succs b.b_term in
    List.iter (fun sl ->
      match Hashtbl.find_opt lbl_to_idx sl with
      | Some j when j <= i ->
        for k = j to i do depth.(k) <- depth.(k) + 1 done
      | _ -> ()
    ) succs
  ) fn.fn_blocks;
  Array.init n (fun i ->
    let d = min depth.(i) 4 in
    10.0 ** float_of_int d)

(* Backward liveness analysis over CFG blocks for a single register class *)
let compute_liveness (tregs : target_regs) (fn : func) (is_rc : vreg -> bool) =
  let blks = Array.of_list fn.fn_blocks in
  let n = Array.length blks in
  let lbl_to_idx = Hashtbl.create (n + 1) in
  Array.iteri (fun i b -> Hashtbl.replace lbl_to_idx b.b_label i) blks;

  let b_use = Array.make n IntSet.empty in
  let b_def = Array.make n IntSet.empty in
  let b_succ = Array.make n [] in

  for i = 0 to n - 1 do
    let u = ref IntSet.empty in
    let d = ref IntSet.empty in
    List.iter (fun ins ->
      let defs, uses, _, _ = instr_def_use tregs ins in
      List.iter (fun v -> if is_rc v && not (IntSet.mem v !d) then u := IntSet.add v !u) uses;
      List.iter (fun v -> if is_rc v then d := IntSet.add v !d) defs
    ) blks.(i).b_instrs;
    let tuses, succs = term_uses_succs blks.(i).b_term in
    List.iter (fun v -> if is_rc v && not (IntSet.mem v !d) then u := IntSet.add v !u) tuses;
    b_use.(i) <- !u;
    b_def.(i) <- !d;
    b_succ.(i) <- List.filter_map (fun sl -> Hashtbl.find_opt lbl_to_idx sl) succs
  done;

  let live_in = Array.make n IntSet.empty in
  let live_out = Array.make n IntSet.empty in
  let changed = ref true in
  while !changed do
    changed := false;
    for i = n - 1 downto 0 do
      let out_s = List.fold_left (fun acc s -> IntSet.union acc live_in.(s)) IntSet.empty b_succ.(i) in
      let in_s = IntSet.union b_use.(i) (IntSet.diff out_s b_def.(i)) in
      if not (IntSet.equal out_s live_out.(i)) || not (IntSet.equal in_s live_in.(i)) then begin
        live_out.(i) <- out_s;
        live_in.(i) <- in_s;
        changed := true
      end
    done
  done;
  (blks, live_in, live_out)

(* Iterated Register Coalescing (Chaitin-Briggs + conservative Briggs/George coalescing) *)
let color_class
    (tregs : target_regs)
    (fn : func)
    ~(allow_b256 : bool)
    (rc : reg_class)
    (callee_regs : int list)
    (caller_regs : int list)
    (weights : float array) =
  let all_regs = callee_regs @ caller_regs in
  let k_colors = List.length all_regs in
  let res_reg = Hashtbl.create 32 in
  let call_saves = Hashtbl.create 16 in
  if k_colors = 0 then (res_reg, call_saves)
  else begin
    let is_rc v =
      match Hashtbl.find_opt fn.fn_vregs v with
      | Some t ->
        (match reg_class_of_ty ~allow_b256 t with
         | Some c -> c = rc
         | None -> false)
      | None -> false
    in
    let blks, _live_in, live_out = compute_liveness tregs fn is_rc in
    let n_blks = Array.length blks in

    (* Collect all active vregs in this class, spill costs, call crossings, interference, moves *)
    let nodes = ref IntSet.empty in
    let adj : (int, IntSet.t) Hashtbl.t = Hashtbl.create 64 in
    let spill_cost : (int, float) Hashtbl.t = Hashtbl.create 64 in
    let crosses_call : (int, float) Hashtbl.t = Hashtbl.create 32 in
    let moves = ref [] in
    let call_live_tbl : (int * int, IntSet.t) Hashtbl.t = Hashtbl.create 16 in

    let ensure_node v =
      if is_rc v && not (IntSet.mem v !nodes) then begin
        nodes := IntSet.add v !nodes;
        Hashtbl.replace adj v IntSet.empty;
        Hashtbl.replace spill_cost v 0.0
      end
    in
    let add_cost v c =
      ensure_node v;
      let cur = match Hashtbl.find_opt spill_cost v with Some x -> x | None -> 0.0 in
      Hashtbl.replace spill_cost v (cur +. c)
    in
    let add_edge u v =
      if u <> v then begin
        ensure_node u; ensure_node v;
        Hashtbl.replace adj u (IntSet.add v (Hashtbl.find adj u));
        Hashtbl.replace adj v (IntSet.add u (Hashtbl.find adj v))
      end
    in

    (* Parameters are defined at entry *)
    List.iteri (fun i (_, pt) ->
      match reg_class_of_ty ~allow_b256 pt with
      | Some c when c = rc ->
        ensure_node i;
        add_cost i 1.0
      | _ -> ()
    ) fn.fn_params;

    for bi = 0 to n_blks - 1 do
      let w = weights.(bi) in
      let b = blks.(bi) in
      let live = ref live_out.(bi) in
      let tuses, _ = term_uses_succs b.b_term in
      List.iter (fun v ->
        if is_rc v then begin
          add_cost v w;
          live := IntSet.add v !live
        end
      ) tuses;
      let instrs = Array.of_list b.b_instrs in
      for ii = Array.length instrs - 1 downto 0 do
        let ins = instrs.(ii) in
        let defs, uses, is_call, mv_opt = instr_def_use tregs ins in
        let defs_rc = List.filter is_rc defs in
        let uses_rc = List.filter is_rc uses in
        List.iter (fun d -> add_cost d w) defs_rc;
        List.iter (fun u -> add_cost u w) uses_rc;
        (* Standard interference: defs interfere with everything in live (except move src) *)
        (match mv_opt with
         | Some (d, s) when is_rc d && is_rc s ->
           moves := (d, s, w) :: !moves;
           IntSet.iter (fun l -> if l <> s then add_edge d l) !live
         | _ ->
           List.iter (fun d -> IntSet.iter (fun l -> add_edge d l) !live) defs_rc);
        (* Remove defs from live *)
        List.iter (fun d -> live := IntSet.remove d !live) defs_rc;
        (* Record vregs live across call *)
        if is_call && not (IntSet.is_empty !live) then begin
          Hashtbl.replace call_live_tbl (bi, ii) !live;
          IntSet.iter (fun v ->
            let cur = match Hashtbl.find_opt crosses_call v with Some x -> x | None -> 0.0 in
            Hashtbl.replace crosses_call v (cur +. w)
          ) !live
        end;
        (* Add uses to live *)
        List.iter (fun u -> live := IntSet.add u !live) uses_rc
      done
    done;

    (* All entry parameters live simultaneously at function entry *)
    let entry_params = ref [] in
    List.iteri (fun i (_, pt) ->
      match reg_class_of_ty ~allow_b256 pt with
      | Some c when c = rc -> entry_params := i :: !entry_params
      | _ -> ()
    ) fn.fn_params;
    List.iter (fun p1 -> List.iter (fun p2 -> add_edge p1 p2) !entry_params) !entry_params;

    (* Union-Find for move coalescing *)
    let parent = Hashtbl.create (IntSet.cardinal !nodes + 4) in
    IntSet.iter (fun v -> Hashtbl.replace parent v v) !nodes;
    let rec find v =
      let p = Hashtbl.find parent v in
      if p = v then v else (let r = find p in Hashtbl.replace parent v r; r)
    in

    (* Briggs conservative coalescing on move list sorted by loop weight desc *)
    let sorted_moves = List.sort (fun (_, _, w1) (_, _, w2) -> compare w2 w1) !moves in
    let active_adj = Hashtbl.create (IntSet.cardinal !nodes + 4) in
    IntSet.iter (fun v -> Hashtbl.replace active_adj v (Hashtbl.find adj v)) !nodes;
    let node_cost = Hashtbl.copy spill_cost in
    let node_cc = Hashtbl.copy crosses_call in
    let active_nodes = ref !nodes in

    (* George test: every neighbour of [x] already interferes with [y] or has low degree *)
    let george x y =
      let adj_y = Hashtbl.find active_adj y in
      IntSet.for_all (fun t ->
        IntSet.mem t adj_y || IntSet.cardinal (Hashtbl.find active_adj t) < k_colors
      ) (Hashtbl.find active_adj x)
    in
    List.iter (fun (d, s, _w) ->
      let u0 = find d and v0 = find s in
      if u0 <> v0 then begin
        let adj_u0 = Hashtbl.find active_adj u0 in
        if not (IntSet.mem v0 adj_u0) then begin
          let adj_v0 = Hashtbl.find active_adj v0 in
          let combined = IntSet.union adj_u0 adj_v0 in
          let high_deg = IntSet.fold (fun nb acc ->
            let deg = IntSet.cardinal (Hashtbl.find active_adj nb) in
            let deg' = if IntSet.mem u0 (Hashtbl.find active_adj nb) && IntSet.mem v0 (Hashtbl.find active_adj nb)
                       then deg - 1 else deg in
            if deg' >= k_colors then acc + 1 else acc
          ) combined 0 in
          (* merge v into u; swap so the George test holds for v when only that direction passes *)
          let ok, u, v =
            if high_deg < k_colors || george v0 u0 then (true, u0, v0)
            else if george u0 v0 then (true, v0, u0)
            else (false, u0, v0)
          in
          let adj_v = Hashtbl.find active_adj v in
          if ok then begin
            (* Coalesce v into u *)
            Hashtbl.replace parent v u;
            active_nodes := IntSet.remove v !active_nodes;
            IntSet.iter (fun nb ->
              let s_nb = Hashtbl.find active_adj nb in
              let s_nb = IntSet.add u (IntSet.remove v s_nb) in
              Hashtbl.replace active_adj nb s_nb
            ) adj_v;
            Hashtbl.replace active_adj u (IntSet.remove u (IntSet.remove v combined));
            let cu = Hashtbl.find node_cost u and cv = Hashtbl.find node_cost v in
            Hashtbl.replace node_cost u (cu +. cv);
            let ccu = match Hashtbl.find_opt node_cc u with Some x -> x | None -> 0.0 in
            let ccv = match Hashtbl.find_opt node_cc v with Some x -> x | None -> 0.0 in
            if ccu +. ccv > 0.0 then Hashtbl.replace node_cc u (ccu +. ccv)
          end
        end
      end
    ) sorted_moves;

    (* Chaitin-Briggs Simplify + Potential Spill stack *)
    let work_adj = Hashtbl.create (IntSet.cardinal !active_nodes + 4) in
    IntSet.iter (fun u -> Hashtbl.replace work_adj u (Hashtbl.find active_adj u)) !active_nodes;
    let rem = ref !active_nodes in
    let select_stack = ref [] in

    while not (IntSet.is_empty !rem) do
      (* Find a low-degree node (< k_colors) *)
      let low_opt = IntSet.fold (fun u acc ->
        match acc with
        | Some _ -> acc
        | None ->
          if IntSet.cardinal (Hashtbl.find work_adj u) < k_colors then Some u else None
      ) !rem None in
      let pick = match low_opt with
        | Some u -> u
        | None ->
          (* Potential spill: pick node with minimum (spill_cost / degree) *)
          let best_u = ref (-1) and best_metric = ref infinity in
          IntSet.iter (fun u ->
            let deg = max 1 (IntSet.cardinal (Hashtbl.find work_adj u)) in
            let c = Hashtbl.find node_cost u in
            let m = c /. float_of_int deg in
            if m < !best_metric then begin best_metric := m; best_u := u end
          ) !rem;
          !best_u
      in
      rem := IntSet.remove pick !rem;
      let nbs = Hashtbl.find work_adj pick in
      IntSet.iter (fun nb ->
        if IntSet.mem nb !rem then
          Hashtbl.replace work_adj nb (IntSet.remove pick (Hashtbl.find work_adj nb))
      ) nbs;
      select_stack := pick :: !select_stack
    done;

    (* Select colors: prefer callee-saved for call-crossing vregs, caller-saved for leaf vregs *)
    let color = Hashtbl.create (IntSet.cardinal !active_nodes + 4) in
    let callee_set = List.fold_left (fun s r -> IntSet.add r s) IntSet.empty callee_regs in
    List.iter (fun u ->
      let used = IntSet.fold (fun nb acc ->
        match Hashtbl.find_opt color nb with
        | Some c -> IntSet.add c acc
        | None -> acc
      ) (Hashtbl.find active_adj u) IntSet.empty in
      let cc_w = match Hashtbl.find_opt node_cc u with Some x -> x | None -> 0.0 in
      let pref = if cc_w > 0.0 then callee_regs @ caller_regs else caller_regs @ callee_regs in
      (* If a node crosses calls heavily and only caller-saved regs remain, only assign a
         caller-saved reg if the vreg's total use/def weight exceeds 2x call-crossing save/restore cost. *)
      let chosen = List.find_opt (fun r -> not (IntSet.mem r used)) pref in
      match chosen with
      | Some r ->
        let is_cs = IntSet.mem r callee_set in
        if is_cs || cc_w = 0.0 || Hashtbl.find node_cost u > 2.5 *. cc_w then
          Hashtbl.replace color u r
      | None -> () (* Actual spill to stack slot *)
    ) !select_stack;

    (* Map every original vreg to its coalesced representative's color *)
    IntSet.iter (fun v ->
      let rep = find v in
      match Hashtbl.find_opt color rep with
      | Some r -> Hashtbl.replace res_reg v r
      | None -> ()
    ) !nodes;

    (* Build per-call-site live-range split save/restore lists for caller-saved regs *)
    Hashtbl.iter (fun (bi, ii) live_set ->
      let saves = ref [] in
      let seen_regs = ref IntSet.empty in
      IntSet.iter (fun v ->
        match Hashtbl.find_opt res_reg v with
        | Some r when not (IntSet.mem r callee_set) && not (IntSet.mem r !seen_regs) ->
          seen_regs := IntSet.add r !seen_regs;
          saves := (v, r) :: !saves
        | _ -> ()
      ) live_set;
      if !saves <> [] then Hashtbl.replace call_saves (bi, ii) !saves
    ) call_live_tbl;

    (res_reg, call_saves)
  end

let allocate (tregs : target_regs) (fn : func) : alloc_result =
  let weights = compute_loop_weights fn in
  let gpr_reg, call_save_gpr = color_class tregs fn ~allow_b256:tregs.allow_b256 RCGpr tregs.gpr_callee tregs.gpr_caller weights in
  let vec_reg, call_save_vec = color_class tregs fn ~allow_b256:tregs.allow_b256 RCVec [] tregs.vec_caller weights in
  let callee_set = List.fold_left (fun s r -> IntSet.add r s) IntSet.empty tregs.gpr_callee in
  let used_set = Hashtbl.fold (fun _ r acc ->
    if IntSet.mem r callee_set then IntSet.add r acc else acc
  ) gpr_reg IntSet.empty in
  let used_gpr_callee = List.filter (fun r -> IntSet.mem r used_set) tregs.gpr_callee in
  { gpr_reg; vec_reg; used_gpr_callee; call_save_gpr; call_save_vec }
