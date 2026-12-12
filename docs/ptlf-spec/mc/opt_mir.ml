(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* opt_mir.ml -- Target-independent local & intra-procedural MIR         *)
(*   optimizer (zero C compiler):                                        *)
(*   1. Small single-block leaf function inlining                        *)
(*   2. Local constant propagation, constant folding & algebraic simp    *)
(*   3. Local copy propagation (safe with non-SSA loop-carried vregs)    *)
(*   4. Constant branch folding & unreachable block pruning              *)
(*   5. Iterated global dead-code elimination (DCE)                      *)
(* ===================================================================== *)

open Mir

(* --- Helpers: vreg uses & defs per instruction --- *)

let instr_def = function
  | IConstI32 (d, _) | IConstI64 (d, _) | ILeaSym (d, _) | IAlloca (d, _)
  | IMov (d, _) | II32ToI64S (d, _) | II32ToI64Z (d, _) | II64ToI32 (d, _)
  | IUnop (d, _, _) | IBinop (d, _, _, _) | IBinop64 (d, _, _, _)
  | IPtrAdd (d, _, _) | ILoad (d, _, _, _) | INth (d, _, _, _, _)
  | IStructMake (d, _, _) | IStructGet (d, _, _, _) | ICall (d, _, _)
  | IV16Op (d, _, _) | IV16Imm (d, _, _, _) | IV16Lanes d
  | IV16LoadU (d, _) | IV16LoadU8 (d, _) | IV16HMaxU16 (d, _)
  | IV32Op (d, _, _) | IV32Imm (d, _, _, _) | IV32Lanes d
  | IV32LoadU (d, _) | IB8ShiftImm (d, _, _, _) | IB256LoadU (d, _) -> Some d
  | IStore _ | ICallVoid _ | IV16StoreU _ | IV32StoreU _ | IB256StoreU _ -> None

let instr_has_side_effect = function
  | IStore _ | ICall _ | ICallVoid _ | IV16StoreU _ | IV32StoreU _
  | IB256StoreU _ | IAlloca _ -> true
  | _ -> false

let instr_uses = function
  | IConstI32 _ | IConstI64 _ | ILeaSym _ | IAlloca _ | IV16Lanes _ | IV32Lanes _ -> []
  | IMov (_, a) | II32ToI64S (_, a) | II32ToI64Z (_, a) | II64ToI32 (_, a)
  | IUnop (_, _, a) | ILoad (_, _, a, _) | IStructGet (_, a, _, _)
  | IV16Imm (_, _, a, _) | IV16LoadU (_, a) | IV16LoadU8 (_, a) | IV16HMaxU16 (_, a)
  | IV32Imm (_, _, a, _) | IV32LoadU (_, a) | IB8ShiftImm (_, _, a, _) | IB256LoadU (_, a) -> [a]
  | IBinop (_, _, a, b) | IBinop64 (_, _, a, b) | IPtrAdd (_, a, b)
  | IStore (_, a, _, b) | IV16StoreU (a, b) | IV32StoreU (a, b) | IB256StoreU (a, b) -> [a; b]
  | INth (_, idx, _, _, defv) -> [idx; defv]
  | IStructMake (_, _, args) | ICall (_, _, args) | ICallVoid (_, args)
  | IV16Op (_, _, args) | IV32Op (_, _, args) -> args

let map_uses (f : vreg -> vreg) = function
  | (IConstI32 _ | IConstI64 _ | ILeaSym _ | IAlloca _ | IV16Lanes _ | IV32Lanes _) as i -> i
  | IMov (d, a) -> IMov (d, f a)
  | II32ToI64S (d, a) -> II32ToI64S (d, f a)
  | II32ToI64Z (d, a) -> II32ToI64Z (d, f a)
  | II64ToI32 (d, a) -> II64ToI32 (d, f a)
  | IUnop (d, op, a) -> IUnop (d, op, f a)
  | IBinop (d, op, a, b) -> IBinop (d, op, f a, f b)
  | IBinop64 (d, op, a, b) -> IBinop64 (d, op, f a, f b)
  | IPtrAdd (d, a, b) -> IPtrAdd (d, f a, f b)
  | ILoad (d, w, a, off) -> ILoad (d, w, f a, off)
  | IStore (w, a, off, b) -> IStore (w, f a, off, f b)
  | INth (d, idx, tbl, len, defv) -> INth (d, f idx, tbl, len, f defv)
  | IStructMake (d, s, args) -> IStructMake (d, s, List.map f args)
  | IStructGet (d, a, s, i) -> IStructGet (d, f a, s, i)
  | ICall (d, fn, args) -> ICall (d, fn, List.map f args)
  | ICallVoid (fn, args) -> ICallVoid (fn, List.map f args)
  | IV16Op (d, op, args) -> IV16Op (d, op, List.map f args)
  | IV16Imm (d, op, a, k) -> IV16Imm (d, op, f a, k)
  | IV16LoadU (d, a) -> IV16LoadU (d, f a)
  | IV16LoadU8 (d, a) -> IV16LoadU8 (d, f a)
  | IV16StoreU (a, b) -> IV16StoreU (f a, f b)
  | IV16HMaxU16 (d, a) -> IV16HMaxU16 (d, f a)
  | IV32Op (d, op, args) -> IV32Op (d, op, List.map f args)
  | IV32Imm (d, op, a, k) -> IV32Imm (d, op, f a, k)
  | IV32LoadU (d, a) -> IV32LoadU (d, f a)
  | IV32StoreU (a, b) -> IV32StoreU (f a, f b)
  | IB8ShiftImm (d, op, a, k) -> IB8ShiftImm (d, op, f a, k)
  | IB256LoadU (d, a) -> IB256LoadU (d, f a)
  | IB256StoreU (a, b) -> IB256StoreU (f a, f b)

let remap_instr (fd : vreg -> vreg) (fu : vreg -> vreg) = function
  | IConstI32 (d, k) -> IConstI32 (fd d, k)
  | IConstI64 (d, k) -> IConstI64 (fd d, k)
  | ILeaSym (d, s) -> ILeaSym (fd d, s)
  | IAlloca (d, sz) -> IAlloca (fd d, sz)
  | IMov (d, a) -> IMov (fd d, fu a)
  | II32ToI64S (d, a) -> II32ToI64S (fd d, fu a)
  | II32ToI64Z (d, a) -> II32ToI64Z (fd d, fu a)
  | II64ToI32 (d, a) -> II64ToI32 (fd d, fu a)
  | IUnop (d, op, a) -> IUnop (fd d, op, fu a)
  | IBinop (d, op, a, b) -> IBinop (fd d, op, fu a, fu b)
  | IBinop64 (d, op, a, b) -> IBinop64 (fd d, op, fu a, fu b)
  | IPtrAdd (d, a, b) -> IPtrAdd (fd d, fu a, fu b)
  | ILoad (d, w, a, off) -> ILoad (fd d, w, fu a, off)
  | IStore (w, a, off, b) -> IStore (w, fu a, off, fu b)
  | INth (d, idx, tbl, len, defv) -> INth (fd d, fu idx, tbl, len, fu defv)
  | IStructMake (d, s, args) -> IStructMake (fd d, s, List.map fu args)
  | IStructGet (d, a, s, i) -> IStructGet (fd d, fu a, s, i)
  | ICall (d, fn, args) -> ICall (fd d, fn, List.map fu args)
  | ICallVoid (fn, args) -> ICallVoid (fn, List.map fu args)
  | IV16Op (d, op, args) -> IV16Op (fd d, op, List.map fu args)
  | IV16Imm (d, op, a, k) -> IV16Imm (fd d, op, fu a, k)
  | IV16Lanes d -> IV16Lanes (fd d)
  | IV16LoadU (d, a) -> IV16LoadU (fd d, fu a)
  | IV16LoadU8 (d, a) -> IV16LoadU8 (fd d, fu a)
  | IV16StoreU (a, b) -> IV16StoreU (fu a, fu b)
  | IV16HMaxU16 (d, a) -> IV16HMaxU16 (fd d, fu a)
  | IV32Op (d, op, args) -> IV32Op (fd d, op, List.map fu args)
  | IV32Imm (d, op, a, k) -> IV32Imm (fd d, op, fu a, k)
  | IV32Lanes d -> IV32Lanes (fd d)
  | IV32LoadU (d, a) -> IV32LoadU (fd d, fu a)
  | IV32StoreU (a, b) -> IV32StoreU (fu a, fu b)
  | IB8ShiftImm (d, op, a, k) -> IB8ShiftImm (fd d, op, fu a, k)
  | IB256LoadU (d, a) -> IB256LoadU (fd d, fu a)
  | IB256StoreU (a, b) -> IB256StoreU (fu a, fu b)

(* --- 32-bit exact constant folding --- *)

let i32_wrap (x : int) : int = Int32.to_int (Int32.of_int x)

let fold_unop op a =
  let a32 = Int32.of_int a in
  match op with
  | UNeg -> Some (Int32.to_int (Int32.neg a32))
  | UNotBool -> Some (if a32 = 0l then 1 else 0)
  | UAbs -> Some (Int32.to_int (Int32.abs a32))
  | UZToNat -> Some (if a32 < 0l then 0 else Int32.to_int a32)

let fold_binop op a b =
  let a32 = Int32.of_int a and b32 = Int32.of_int b in
  match op with
  | BAdd | BU32Add -> Some (Int32.to_int (Int32.add a32 b32))
  | BSub | BU32Sub -> Some (Int32.to_int (Int32.sub a32 b32))
  | BMul | BU32Mul -> Some (Int32.to_int (Int32.mul a32 b32))
  | BAnd -> Some (Int32.to_int (Int32.logand a32 b32))
  | BOr  -> Some (Int32.to_int (Int32.logor a32 b32))
  | BXor -> Some (Int32.to_int (Int32.logxor a32 b32))
  | BAsr -> Some (Int32.to_int (Int32.shift_right a32 (b land 31)))
  | BLsl -> Some (Int32.to_int (Int32.shift_left a32 (b land 31)))
  | BU32Shr -> Some (Int32.to_int (Int32.shift_right_logical a32 (b land 31)))
  | BMin -> Some (if a32 <= b32 then a else b)
  | BMax -> Some (if a32 >= b32 then a else b)
  | BTestBit ->
    if b >= 0 && b < 32 then Some (if Int32.logand (Int32.shift_right a32 b) 1l <> 0l then 1 else 0)
    else None
  | BCmpEq -> Some (if a32 = b32 then 1 else 0)
  | BCmpNe -> Some (if a32 <> b32 then 1 else 0)
  | BCmpLt -> Some (if a32 < b32 then 1 else 0)
  | BCmpLe -> Some (if a32 <= b32 then 1 else 0)
  | BCmpGt -> Some (if a32 > b32 then 1 else 0)
  | BCmpGe -> Some (if a32 >= b32 then 1 else 0)
  | BZDiv | BZMod | BZPow | BU32Div | BU32Mod -> None

let fold_binop64 op a b =
  match op with
  | B64Add -> Some (Int64.add a b)
  | B64Sub -> Some (Int64.sub a b)
  | B64Mul -> Some (Int64.mul a b)
  | B64And -> Some (Int64.logand a b)
  | B64Or  -> Some (Int64.logor a b)
  | B64Xor -> Some (Int64.logxor a b)
  | B64Shl -> Some (Int64.shift_left a (Int64.to_int b land 63))
  | B64Shr -> Some (Int64.shift_right_logical a (Int64.to_int b land 63))
  | _ -> None

(* --- Pass 1: Small pure leaf & multi-block function inlining --- *)

let has_asm_fastpath = function
  | "p16_mul" | "ptlf_ext_p16_mul_z"
  | "p16_div" | "ptlf_ext_p16_div_z"
  | "ptlf_ext_m_msb32"
  | "ptlf_ext_m_q8_encode_norm_r"
  | "ptlf_m_q8_encode_hsum" | "ptlf_ext_m_q8_encode_hsum"
  | "ptlf_isa_b8_mac_i8" | "ptlf_ext_isa_mac_i8_b8"
  | "ptlf_ext_isa_vnni_mac_i8_b8"
  | "ptlf_isa_b8_swar2_mac_m7" | "ptlf_ext_isa_swar2_mac_m7_b8"
  | "ptlf_isa_b8_mac2x2_i8" | "ptlf_ext_isa_mac2x2_i8_b8"
  | "ptlf_ext_isa_vnni_mac2x2_i8_b8"
  | "ptlf_isa_b8_hsum"
  | "ptlf_isa_b8_mac_m9" | "ptlf_ext_isa_mac_m9_b8"
  | "ptlf_isa_b8_swar2_mac_m9" | "ptlf_ext_isa_swar2_mac_m9_b8"
  | "ptlf_ext_isa_chunk_acc_b8"
  | "ptlf_ext_isa_hsum8_shr3_b8"
  | "ptlf_isa_b8_dot_i16" | "ptlf_ext_isa_vnni_dot_i16_b8"
  | "ptlf_ext_isa_dot32_i16_b32"
  | "ptlf_acc_merge" -> true
  | _ -> false

let is_inlinable_leaf (fn : func) : bool =
  if has_asm_fastpath fn.fn_name then false
  else
  let n_blks = List.length fn.fn_blocks in
  if n_blks = 0 || n_blks > 12 then false
  else
    let n_ins = List.fold_left (fun acc b -> acc + List.length b.b_instrs) 0 fn.fn_blocks in
    let n_calls =
      List.fold_left (fun acc b ->
        List.fold_left (fun c ins -> match ins with ICall _ | ICallVoid _ -> c + 1 | _ -> c) acc b.b_instrs
      ) 0 fn.fn_blocks
    in
    let calls_ok = (n_calls = 0) || (n_blks = 1 && n_ins <= 10 && n_calls = 1) in
    let no_self_call =
      List.for_all (fun b ->
        List.for_all (function
          | ICall (_, callee, _) | ICallVoid (callee, _) -> callee <> fn.fn_name
          | _ -> true) b.b_instrs) fn.fn_blocks
    in
    n_ins <= 48 && calls_ok && no_self_call
    && List.for_all (fun b ->
         List.for_all (function
           | IAlloca _ | IStore _ | IV16StoreU _ | IV32StoreU _ | IB256StoreU _ -> false
           | _ -> true) b.b_instrs) fn.fn_blocks
    && List.for_all (fun (_, t) -> match t with TStruct _ -> false | _ -> true) fn.fn_params
    && (match fn.fn_ret with TStruct _ -> false | _ -> true)

let inline_leaves_in_func (leaf_tbl : (string, func) Hashtbl.t) (fn : func) : func =
  let next_v = ref 0 in
  Hashtbl.iter (fun v _ -> if v >= !next_v then next_v := v + 1) fn.fn_vregs;
  let fresh ty =
    let v = !next_v in
    incr next_v;
    Hashtbl.replace fn.fn_vregs v ty;
    v
  in
  let next_lbl = ref 0 in
  List.iter (fun b -> if b.b_label >= !next_lbl then next_lbl := b.b_label + 1) fn.fn_blocks;
  let fresh_lbl () = let l = !next_lbl in incr next_lbl; l in
  let inlined_cnt = ref 0 in
  let max_inlines = 48 in
  let can_inline callee args =
    if !inlined_cnt >= max_inlines then None
    else match Hashtbl.find_opt leaf_tbl callee with
    | None -> None
    | Some lfn when lfn.fn_name = fn.fn_name -> None
    | Some lfn ->
      if List.length args <> List.length lfn.fn_params then None
      else Some lfn
  in
  let make_arg_map lfn args =
    let vmap = Hashtbl.create 32 in
    let init_moves =
      List.mapi (fun idx ((_, pty), arg_v) ->
        let fv = fresh pty in
        Hashtbl.replace vmap idx fv;
        IMov (fv, arg_v)) (List.combine lfn.fn_params args)
    in
    let get_v v =
      match Hashtbl.find_opt vmap v with
      | Some nv -> nv
      | None ->
        let ty = match Hashtbl.find_opt lfn.fn_vregs v with Some t -> t | None -> TI32 in
        let nv = fresh ty in
        Hashtbl.replace vmap v nv;
        nv
    in
    (init_moves, get_v)
  in
  let opt_blk blk =
    let out_blks = ref [] in
    let cur_lbl = ref blk.b_label in
    let acc = ref [] in
    let emit_call dst_opt callee args orig_ins =
      match can_inline callee args with
      | None -> acc := orig_ins :: !acc
      | Some lfn ->
        incr inlined_cnt;
        let (init_moves, get_v) = make_arg_map lfn args in
        (match lfn.fn_blocks with
         | [cblk] ->
           let body = List.map (fun ins -> remap_instr get_v get_v ins) cblk.b_instrs in
           let epilogue =
             match dst_opt, cblk.b_term with
             | Some d, TRet rv -> [IMov (d, get_v rv)]
             | _ -> []
           in
           List.iter (fun e -> acc := e :: !acc) (init_moves @ body @ epilogue)
         | entry :: _ ->
           let lbl_tbl = Hashtbl.create 16 in
           let lmap l =
             match Hashtbl.find_opt lbl_tbl l with
             | Some nl -> nl
             | None -> let nl = fresh_lbl () in Hashtbl.replace lbl_tbl l nl; nl
           in
           let cont_lbl = fresh_lbl () in
           let head_ins = List.rev !acc @ init_moves in
           out_blks := { b_label = !cur_lbl; b_instrs = head_ins; b_term = TJmp (lmap entry.b_label) } :: !out_blks;
           List.iter (fun cb ->
             let body = List.map (fun ins -> remap_instr get_v get_v ins) cb.b_instrs in
             let (extra, term') =
               match cb.b_term with
               | TJmp t -> ([], TJmp (lmap t))
               | TBr (c, t, f) -> ([], TBr (get_v c, lmap t, lmap f))
               | TRet rv ->
                 (match dst_opt with
                  | Some d -> ([IMov (d, get_v rv)], TJmp cont_lbl)
                  | None -> ([], TJmp cont_lbl))
               | TRetVoid -> ([], TJmp cont_lbl)
             in
             out_blks := { b_label = lmap cb.b_label; b_instrs = body @ extra; b_term = term' } :: !out_blks
           ) lfn.fn_blocks;
           cur_lbl := cont_lbl;
           acc := []
         | [] -> acc := orig_ins :: !acc)
    in
    List.iter (fun ins ->
      match ins with
      | ICall (d, callee, args) -> emit_call (Some d) callee args ins
      | ICallVoid (callee, args) -> emit_call None callee args ins
      | _ -> acc := ins :: !acc
    ) blk.b_instrs;
    out_blks := { b_label = !cur_lbl; b_instrs = List.rev !acc; b_term = blk.b_term } :: !out_blks;
    List.rev !out_blks
  in
  { fn with fn_blocks = List.concat (List.map opt_blk fn.fn_blocks) }

(* --- Pass 2: Local constant/copy propagation & algebraic simplification --- *)

let opt_block_local (fn : func) (blk : block) : block =
  let c32_tbl : (vreg, int) Hashtbl.t = Hashtbl.create 32 in
  let c64_tbl : (vreg, int64) Hashtbl.t = Hashtbl.create 16 in
  let copy_tbl : (vreg, vreg) Hashtbl.t = Hashtbl.create 32 in
  let resolve v =
    match Hashtbl.find_opt copy_tbl v with Some r -> r | None -> v
  in
  let kill_vreg d =
    Hashtbl.remove c32_tbl d;
    Hashtbl.remove c64_tbl d;
    Hashtbl.remove copy_tbl d;
    (* Invalidate any copy entry pointing to d *)
    let to_rm = ref [] in
    Hashtbl.iter (fun k v -> if v = d then to_rm := k :: !to_rm) copy_tbl;
    List.iter (Hashtbl.remove copy_tbl) !to_rm
  in
  let vtype v = match Hashtbl.find_opt fn.fn_vregs v with Some t -> t | None -> TI32 in
  let out = ref [] in
  let emit ins = out := ins :: !out in
  List.iter (fun ins ->
    let ins = map_uses resolve ins in
    let simp =
      match ins with
      | IMov (d, s) when d = s -> None
      | IUnop (d, op, a) ->
        (match Hashtbl.find_opt c32_tbl a with
         | Some va -> (match fold_unop op va with Some r -> Some (IConstI32 (d, r)) | None -> Some ins)
         | None -> Some ins)
      | IBinop (d, op, a, b) ->
        (match Hashtbl.find_opt c32_tbl a, Hashtbl.find_opt c32_tbl b with
         | Some va, Some vb ->
           (match fold_binop op va vb with Some r -> Some (IConstI32 (d, r)) | None -> Some ins)
         | _, Some 0 when op = BAdd || op = BSub || op = BOr || op = BXor || op = BLsl || op = BAsr || op = BU32Add || op = BU32Sub || op = BU32Shr ->
           Some (IMov (d, a))
         | Some 0, _ when op = BAdd || op = BOr || op = BXor || op = BU32Add ->
           Some (IMov (d, b))
         | _, Some 0 when op = BMul || op = BU32Mul || op = BAnd ->
           Some (IConstI32 (d, 0))
         | Some 0, _ when op = BMul || op = BU32Mul || op = BAnd ->
           Some (IConstI32 (d, 0))
         | _, Some 1 when op = BMul || op = BU32Mul ->
           Some (IMov (d, a))
         | Some 1, _ when op = BMul || op = BU32Mul ->
           Some (IMov (d, b))
         | _ when a = b ->
           (match op with
            | BSub | BU32Sub | BXor | BCmpNe | BCmpLt | BCmpGt -> Some (IConstI32 (d, 0))
            | BCmpEq | BCmpLe | BCmpGe -> Some (IConstI32 (d, 1))
            | BAnd | BOr | BMin | BMax -> Some (IMov (d, a))
            | _ -> Some ins)
         | _ -> Some ins)
      | IBinop64 (d, op, a, b) ->
        (match Hashtbl.find_opt c64_tbl a, Hashtbl.find_opt c64_tbl b with
         | Some va, Some vb ->
           (match fold_binop64 op va vb with Some r -> Some (IConstI64 (d, r)) | None -> Some ins)
         | _, Some 0L when op = B64Add || op = B64Sub || op = B64Or || op = B64Xor || op = B64Shl || op = B64Shr ->
           Some (IMov (d, a))
         | Some 0L, _ when op = B64Add || op = B64Or || op = B64Xor ->
           Some (IMov (d, b))
         | _, Some 1L when op = B64Mul -> Some (IMov (d, a))
         | Some 1L, _ when op = B64Mul -> Some (IMov (d, b))
         | _ -> Some ins)
      | II32ToI64S (d, a) ->
        (match Hashtbl.find_opt c32_tbl a with
         | Some va -> Some (IConstI64 (d, Int64.of_int32 (Int32.of_int va)))
         | None -> Some ins)
      | II32ToI64Z (d, a) ->
        (match Hashtbl.find_opt c32_tbl a with
         | Some va -> Some (IConstI64 (d, Int64.logand (Int64.of_int32 (Int32.of_int va)) 0xffffffffL))
         | None -> Some ins)
      | II64ToI32 (d, a) ->
        (match Hashtbl.find_opt c64_tbl a with
         | Some va -> Some (IConstI32 (d, Int32.to_int (Int64.to_int32 va)))
         | None -> Some ins)
      | _ -> Some ins
    in
    match simp with
    | None -> ()
    | Some s_ins ->
      (match instr_def s_ins with
       | Some d ->
         kill_vreg d;
         (match s_ins with
          | IConstI32 (_, k) -> Hashtbl.replace c32_tbl d (i32_wrap k)
          | IConstI64 (_, k) -> Hashtbl.replace c64_tbl d k
          | IMov (_, src) when vtype d = vtype src ->
            let root = resolve src in
            if root <> d then Hashtbl.replace copy_tbl d root;
            (match Hashtbl.find_opt c32_tbl root with Some k -> Hashtbl.replace c32_tbl d k | None -> ());
            (match Hashtbl.find_opt c64_tbl root with Some k -> Hashtbl.replace c64_tbl d k | None -> ())
          | _ -> ())
       | None -> ());
      emit s_ins
  ) blk.b_instrs;
  let term' =
    match blk.b_term with
    | TRet v -> TRet (resolve v)
    | TBr (c, tl, fl) ->
      let c' = resolve c in
      (match Hashtbl.find_opt c32_tbl c' with
       | Some 0 -> TJmp fl
       | Some _ -> TJmp tl
       | None -> TBr (c', tl, fl))
    | t -> t
  in
  { blk with b_instrs = List.rev !out; b_term = term' }

(* --- Pass 3: Unreachable block pruning --- *)

let prune_unreachable (fn : func) : func =
  match fn.fn_blocks with
  | [] -> fn
  | entry :: _ ->
    let blk_map = Hashtbl.create 32 in
    List.iter (fun b -> Hashtbl.replace blk_map b.b_label b) fn.fn_blocks;
    let vis = Hashtbl.create 32 in
    let rec dfs lbl =
      if not (Hashtbl.mem vis lbl) then begin
        Hashtbl.replace vis lbl ();
        match Hashtbl.find_opt blk_map lbl with
        | None -> ()
        | Some b ->
          (match b.b_term with
           | TJmp t -> dfs t
           | TBr (_, t, f) -> dfs t; dfs f
           | TRet _ | TRetVoid -> ())
      end
    in
    dfs entry.b_label;
    { fn with fn_blocks = List.filter (fun b -> Hashtbl.mem vis b.b_label) fn.fn_blocks }

(* --- Pass 4: Global Dead Code Elimination (iterated) --- *)

let dce_func (fn : func) : func =
  let rec loop blks =
    let used = Hashtbl.create 128 in
    let mark v = Hashtbl.replace used v () in
    List.iter (fun b ->
      List.iter (fun ins -> List.iter mark (instr_uses ins)) b.b_instrs;
      match b.b_term with
      | TRet v -> mark v
      | TBr (c, _, _) -> mark c
      | TJmp _ | TRetVoid -> ()
    ) blks;
    let removed = ref false in
    let blks' = List.map (fun b ->
      let ins' = List.filter (fun ins ->
        if instr_has_side_effect ins then true
        else match instr_def ins with
          | None -> true
          | Some d ->
            if Hashtbl.mem used d then true
            else (removed := true; false)
      ) b.b_instrs in
      { b with b_instrs = ins' }
    ) blks in
    if !removed then loop blks' else blks'
  in
  { fn with fn_blocks = loop fn.fn_blocks }

(* --- Whole-program MIR optimization entry point --- *)

let optimize_program (prog : program) : program =
  (* First run local opt + DCE on all functions so small leaves shrink before inlining *)
  let pre_opt fn =
    fn |> (fun f -> { f with fn_blocks = List.map (opt_block_local f) f.fn_blocks })
       |> prune_unreachable
       |> dce_func
  in
  let run_inline_round funcs =
    let leaf_tbl = Hashtbl.create 128 in
    List.iter (fun fn -> if is_inlinable_leaf fn then Hashtbl.replace leaf_tbl fn.fn_name fn) funcs;
    List.map (fun fn -> fn |> inline_leaves_in_func leaf_tbl |> pre_opt) funcs
  in
  let funcs1 = List.map pre_opt prog.p_funcs in
  let funcs2 = funcs1 |> run_inline_round |> run_inline_round in
  { prog with p_funcs = funcs2 }
