(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* frontend_ast.ml -- Lower Rocq-extracted OCaml AST to PTLF MIR.        *)
(*                                                                       *)
(* Parses ptlf_extracted.mli + ptlf_extracted.ml via OCaml compiler-libs *)
(* and emits target-independent Mir.program (tables, scalar functions,   *)
(* and portable v16/v32 SIMD lane kernels).                              *)
(* ===================================================================== *)

open Parsetree
open Asttypes
open Mir

type ctype =
  | CTInt
  | CTBool
  | CTIntList
  | CTPair of ctype * ctype
  | CTRecord of string

type val_sig = {
  args : ctype list;
  ret  : ctype;
}

type record_def = {
  rname  : string;
  fields : (string * ctype) list;
}

let sanitize_ident (s : string) : string =
  let b = Buffer.create (String.length s + 4) in
  String.iter (fun c ->
    if c = '\'' then Buffer.add_string b "_p"
    else Buffer.add_char b c
  ) s;
  let res = Buffer.contents b in
  match res with
  | "int" | "char" | "void" | "return" | "if" | "else" | "for" | "while"
  | "switch" | "case" | "default" | "const" | "static" | "inline" | "signed"
  | "unsigned" | "long" | "short" | "float" | "double" | "struct" | "auto"
  | "register" | "extern" | "typedef" | "sizeof" | "goto" | "break"
  | "continue" | "do" | "enum" | "union" | "volatile" | "restrict" ->
    res ^ "_v"
  | _ -> res

let c_func_name (s : string) : string = "ptlf_ext_" ^ sanitize_ident s
let c_tbl_name (s : string) : string = "ptlf_ext_tbl_" ^ sanitize_ident s

let starts_with ~prefix s =
  let lp = String.length prefix in
  String.length s >= lp && String.sub s 0 lp = prefix

let ends_with ~suffix s =
  let ls = String.length s and lsf = String.length suffix in
  ls >= lsf && String.sub s (ls - lsf) lsf = suffix

let is_isa_record_name = function
  | "b8_t" | "b16_t" | "b32_t" | "b32_i16_t" | "b32_i32_t" | "b32_pair_t" -> true
  | _ -> false

let is_v16_kernel name = starts_with ~prefix:"isa_" name && ends_with ~suffix:"_v16" name
let is_v32_kernel name = starts_with ~prefix:"isa_" name && ends_with ~suffix:"_v32" name

let is_block_isa_kernel name =
  starts_with ~prefix:"isa_" name && not (is_v16_kernel name || is_v32_kernel name)

let is_block_isa_helper name =
  starts_with ~prefix:"b8_" name || starts_with ~prefix:"b16_" name || starts_with ~prefix:"b32_" name
  || name = "s16_sat" || name = "s8_sat" || name = "m9_to_i8_signed_lane" || name = "quad4_b8"
  || name = "dot32_q8_term" || name = "dot8_b8"

let rec mir_ty_of_ctype = function
  | CTInt | CTBool -> TI32
  | CTIntList -> TPtr
  | CTPair (CTInt, CTInt) | CTPair (CTBool, CTInt) | CTPair (CTInt, CTBool) | CTPair (CTBool, CTBool) ->
    TStruct "pair2"
  | CTPair (CTPair (CTInt, CTInt), CTInt) -> TStruct "pair3"
  | CTPair (CTPair (CTPair (CTInt, CTInt), CTInt), CTInt) -> TStruct "pair4"
  | CTPair (CTRecord "b8_t", CTRecord "b8_t") -> TStruct "b8_pair_t"
  | CTPair _ -> failwith "unsupported nested pair type"
  | CTRecord ("b8_t" | "b16_t" | "b32_t") -> TB256
  | CTRecord r -> TStruct r

let lident_str (lid : Longident.t) : string =
  String.concat "." (Longident.flatten lid)

let rec ctype_of_core_type (records : (string, record_def) Hashtbl.t) (ct : core_type) : ctype =
  match ct.ptyp_desc with
  | Ptyp_constr ({ txt = Longident.Lident "int"; _ }, []) -> CTInt
  | Ptyp_constr ({ txt = Longident.Lident "bool"; _ }, []) -> CTBool
  | Ptyp_constr ({ txt = Longident.Lident "list"; _ },
                 [ { ptyp_desc = Ptyp_constr ({ txt = Longident.Lident "int"; _ }, []); _ } ]) -> CTIntList
  | Ptyp_constr ({ txt = Longident.Lident name; _ }, []) when Hashtbl.mem records name ->
    CTRecord name
  | Ptyp_tuple [(None, a); (None, b)] ->
    CTPair (ctype_of_core_type records a, ctype_of_core_type records b)
  | _ -> failwith "unsupported core_type in .mli"

let rec parse_sig_type (records : (string, record_def) Hashtbl.t) (ct : core_type) : val_sig =
  match ct.ptyp_desc with
  | Ptyp_arrow (Nolabel, arg, rest) ->
    let s = parse_sig_type records rest in
    { args = ctype_of_core_type records arg :: s.args; ret = s.ret }
  | _ ->
    { args = []; ret = ctype_of_core_type records ct }

let parse_mli (path : string) =
  let ic = open_in path in
  let lb = Lexing.from_channel ic in
  let items = Parse.interface lb in
  close_in ic;
  let records = Hashtbl.create 16 in
  let fields  = Hashtbl.create 64 in
  let sigs    = Hashtbl.create 512 in
  List.iter (fun item ->
    match item.psig_desc with
    | Psig_type (_, tds) ->
      List.iter (fun td ->
        match td.ptype_kind with
        | Ptype_record lds ->
          let rname = td.ptype_name.txt in
          let rfields = List.map (fun ld ->
            (ld.pld_name.txt, ctype_of_core_type records ld.pld_type)
          ) lds in
          let rdef = { rname; fields = rfields } in
          Hashtbl.replace records rname rdef;
          List.iter (fun (fn, ft) -> Hashtbl.replace fields fn (rdef, ft)) rfields
        | _ -> ()
      ) tds
    | Psig_value vd ->
      let name = vd.pval_name.txt in
      (try
         let s = parse_sig_type records vd.pval_type in
         Hashtbl.replace sigs name s
       with _ -> ())
    | _ -> ()
  ) items;
  (sigs, records, fields)

(* Constant folding for ExtrOcamlZInt binary encodings and ExtrOcamlNatInt succ chains *)
let rec try_fold_int (e : expression) : int option =
  match e.pexp_desc with
  | Pexp_constant { pconst_desc = Pconst_integer (s, None); _ } ->
    Some (int_of_string s)
  | Pexp_apply ({ pexp_desc = Pexp_ident { txt = Longident.Lident "~-"; _ }; _ }, [ (Nolabel, arg) ]) ->
    (match try_fold_int arg with Some v -> Some (-v) | None -> None)
  | Pexp_apply ({ pexp_desc = Pexp_ident { txt = lid; _ }; _ }, [ (Nolabel, arg) ])
    when lident_str lid = "Stdlib.Int.succ" ->
    (match try_fold_int arg with Some v -> Some (v + 1) | None -> None)
  | Pexp_apply (fn, [ (Nolabel, arg) ]) ->
    (match fn.pexp_desc, try_fold_int arg with
     | Pexp_function ([ { pparam_desc = Pparam_val (Nolabel, None, { ppat_desc = Ppat_var { txt = p; _ }; _ }); _ } ],
                      None, Pfunction_body body), Some v ->
       (match body.pexp_desc with
        | Pexp_apply ({ pexp_desc = Pexp_ident { txt = Longident.Lident "*"; _ }; _ },
            [ (Nolabel, { pexp_desc = Pexp_constant { pconst_desc = Pconst_integer ("2", None); _ }; _ });
              (Nolabel, { pexp_desc = Pexp_ident { txt = Longident.Lident vname; _ }; _ }) ])
          when vname = p -> Some (2 * v)
        | Pexp_apply ({ pexp_desc = Pexp_ident { txt = Longident.Lident "+"; _ }; _ },
            [ (Nolabel, { pexp_desc = Pexp_constant { pconst_desc = Pconst_integer ("1", None); _ }; _ });
              (Nolabel, { pexp_desc = Pexp_apply (
                  { pexp_desc = Pexp_ident { txt = Longident.Lident "*"; _ }; _ },
                  [ (Nolabel, { pexp_desc = Pexp_constant { pconst_desc = Pconst_integer ("2", None); _ }; _ });
                    (Nolabel, { pexp_desc = Pexp_ident { txt = Longident.Lident vname; _ }; _ }) ]); _ }) ])
          when vname = p -> Some (1 + 2 * v)
        | _ -> None)
     | _ -> None)
  | _ -> None

let rec try_fold_int_list (e : expression) : int list option =
  match e.pexp_desc with
  | Pexp_construct ({ txt = Longident.Lident "[]"; _ }, None) -> Some []
  | Pexp_construct ({ txt = Longident.Lident "::"; _ }, Some { pexp_desc = Pexp_tuple [(None, hd); (None, tl)]; _ }) ->
    (match try_fold_int hd, try_fold_int_list tl with
     | Some v, Some rest -> Some (v :: rest)
     | _ -> None)
  | _ -> None

let extract_single_param (fn : expression) : (string option * expression) option =
  match fn.pexp_desc with
  | Pexp_function ([ { pparam_desc = Pparam_val (Nolabel, None, pat); _ } ], None, Pfunction_body body) ->
    (match pat.ppat_desc with
     | Ppat_var { txt = n; _ } -> Some (Some n, body)
     | Ppat_any -> Some (None, body)
     | _ -> None)
  | _ -> None

let is_testbit_lambda (fn : expression) : bool =
  match fn.pexp_desc with
  | Pexp_function ([ { pparam_desc = Pparam_val (Nolabel, None, { ppat_desc = Ppat_var { txt = "a"; _ }; _ }); _ };
                     { pparam_desc = Pparam_val (Nolabel, None, { ppat_desc = Ppat_var { txt = "n"; _ }; _ }); _ } ],
                   None, Pfunction_body body) ->
    (match body.pexp_desc with
     | Pexp_apply ({ pexp_desc = Pexp_ident { txt = Longident.Lident "<>"; _ }; _ }, [ _; _ ]) -> true
     | _ -> false)
  | _ -> false

let is_nat_rec_lambda (fn : expression) : bool =
  match fn.pexp_desc with
  | Pexp_function ([ { pparam_desc = Pparam_val (Nolabel, None, { ppat_desc = Ppat_var { txt = "fO"; _ }; _ }); _ };
                     { pparam_desc = Pparam_val (Nolabel, None, { ppat_desc = Ppat_var { txt = "fS"; _ }; _ }); _ };
                     { pparam_desc = Pparam_val (Nolabel, None, { ppat_desc = Ppat_var { txt = "n"; _ }; _ }); _ } ],
                   None, Pfunction_body _) -> true
  | _ -> false

let is_b2z_lambda (fn : expression) : bool =
  match fn.pexp_desc with
  | Pexp_function ([ { pparam_desc = Pparam_val (Nolabel, None, { ppat_desc = Ppat_var { txt = "b"; _ }; _ }); _ } ],
                   None, Pfunction_body { pexp_desc = Pexp_ifthenelse (
                     { pexp_desc = Pexp_ident { txt = Longident.Lident "b"; _ }; _ },
                     { pexp_desc = Pexp_constant { pconst_desc = Pconst_integer ("1", None); _ }; _ },
                     Some { pexp_desc = Pexp_constant { pconst_desc = Pconst_integer ("0", None); _ }; _ }); _ }) -> true
  | _ -> false

let is_z_to_nat_lambda (fn : expression) : bool =
  match fn.pexp_desc with
  | Pexp_function ([ { pparam_desc = Pparam_val (Nolabel, None, { ppat_desc = Ppat_var { txt = "z"; _ }; _ }); _ } ],
                   None, Pfunction_body { pexp_desc = Pexp_ifthenelse (
                     _,
                     { pexp_desc = Pexp_constant { pconst_desc = Pconst_integer ("0", None); _ }; _ },
                     Some { pexp_desc = Pexp_ident { txt = Longident.Lident "z"; _ }; _ }); _ }) -> true
  | _ -> false

let wrap_pat_let (vname : string) (pat : pattern) (body : expression) : expression =
  let loc = pat.ppat_loc in
  let vexpr = {
    pexp_desc = Pexp_ident { txt = Longident.Lident vname; loc };
    pexp_loc = loc; pexp_loc_stack = []; pexp_attributes = [];
  } in
  let vb = {
    pvb_pat = pat; pvb_expr = vexpr; pvb_constraint = None;
    pvb_attributes = []; pvb_loc = loc;
  } in
  { body with pexp_desc = Pexp_let (Nonrecursive, [ vb ], body) }

let extract_params (e : expression) : string list * expression =
  let idx = ref 0 in
  let rec go acc cur =
    match cur.pexp_desc with
    | Pexp_function (params, None, Pfunction_body body) ->
      let (pnames, body') = List.fold_right (fun p (ns, b) ->
        match p.pparam_desc with
        | Pparam_val (Nolabel, None, { ppat_desc = Ppat_var { txt = n; _ }; _ }) ->
          (n :: ns, b)
        | Pparam_val (Nolabel, None, { ppat_desc = Ppat_any; _ }) ->
          incr idx; (Printf.sprintf "_u%d" !idx :: ns, b)
        | Pparam_val (Nolabel, None, pat) ->
          incr idx;
          let vn = Printf.sprintf "_arg%d" !idx in
          (vn :: ns, wrap_pat_let vn pat b)
        | _ -> failwith "unsupported function parameter"
      ) params ([], body) in
      go (acc @ pnames) body'
    | Pexp_function (params, None, Pfunction_cases (cases, loc, _)) ->
      let (pnames, body') = List.fold_right (fun p (ns, b) ->
        match p.pparam_desc with
        | Pparam_val (Nolabel, None, { ppat_desc = Ppat_var { txt = n; _ }; _ }) ->
          (n :: ns, b)
        | Pparam_val (Nolabel, None, { ppat_desc = Ppat_any; _ }) ->
          incr idx; (Printf.sprintf "_u%d" !idx :: ns, b)
        | Pparam_val (Nolabel, None, p') ->
          incr idx;
          let vn = Printf.sprintf "_arg%d" !idx in
          (vn :: ns, wrap_pat_let vn p' b)
        | _ -> failwith "unsupported function parameter"
      ) params ([],
        match cases with
        | [ { pc_lhs = pat; pc_guard = None; pc_rhs = body } ] ->
          wrap_pat_let "_pc" pat body
        | [ { pc_lhs = { ppat_desc = Ppat_construct ({ txt = Longident.Lident "true"; _ }, None); _ }; pc_guard = None; pc_rhs = et };
            { pc_lhs = { ppat_desc = Ppat_construct ({ txt = Longident.Lident "false"; _ }, None); _ }; pc_guard = None; pc_rhs = ef } ] ->
          let scr = { pexp_desc = Pexp_ident { txt = Longident.Lident "_pc"; loc };
                      pexp_loc = loc; pexp_loc_stack = []; pexp_attributes = [] } in
          { pexp_desc = Pexp_ifthenelse (scr, et, Some ef);
            pexp_loc = loc; pexp_loc_stack = []; pexp_attributes = [] }
        | [ { pc_lhs = { ppat_desc = Ppat_construct ({ txt = Longident.Lident "false"; _ }, None); _ }; pc_guard = None; pc_rhs = ef };
            { pc_lhs = { ppat_desc = Ppat_construct ({ txt = Longident.Lident "true"; _ }, None); _ }; pc_guard = None; pc_rhs = et } ] ->
          let scr = { pexp_desc = Pexp_ident { txt = Longident.Lident "_pc"; loc };
                      pexp_loc = loc; pexp_loc_stack = []; pexp_attributes = [] } in
          { pexp_desc = Pexp_ifthenelse (scr, et, Some ef);
            pexp_loc = loc; pexp_loc_stack = []; pexp_attributes = [] }
        | _ ->
          let scr = { pexp_desc = Pexp_ident { txt = Longident.Lident "_pc"; loc };
                      pexp_loc = loc; pexp_loc_stack = []; pexp_attributes = [] } in
          { pexp_desc = Pexp_match (scr, cases);
            pexp_loc = loc; pexp_loc_stack = []; pexp_attributes = [] }) in
      (acc @ pnames @ ["_pc"], body')
    | _ -> (acc, cur)
  in
  go [] e

let extract_params_arity (n_expected : int) (e : expression) : string list * expression =
  let (pnames, body) = extract_params e in
  let got = List.length pnames in
  if got = n_expected then (pnames, body)
  else if got < n_expected then begin
    let extra = List.init (n_expected - got) (fun i -> Printf.sprintf "_eta%d" i) in
    let loc = body.pexp_loc in
    let args = List.map (fun n ->
      (Nolabel, { pexp_desc = Pexp_ident { txt = Longident.Lident n; loc };
                  pexp_loc = loc; pexp_loc_stack = []; pexp_attributes = [] })
    ) extra in
    let app = { body with pexp_desc = Pexp_apply (body, args) } in
    (pnames @ extra, app)
  end else
    failwith (Printf.sprintf "more params (%d) than signature (%d)" got n_expected)

(* CFG builder *)
type fn_builder = {
  fb_vregs     : (vreg, ty) Hashtbl.t;
  fb_next_vreg : int ref;
  fb_next_lbl  : int ref;
  fb_cur_lbl   : label ref;
  fb_cur_insns : instr list ref;
  fb_blocks    : block list ref;
}

let create_builder () =
  { fb_vregs = Hashtbl.create 64;
    fb_next_vreg = ref 0;
    fb_next_lbl = ref 1;
    fb_cur_lbl = ref 0;
    fb_cur_insns = ref [];
    fb_blocks = ref [] }

let fresh_vreg fb (t : ty) : vreg =
  let r = !(fb.fb_next_vreg) in
  incr fb.fb_next_vreg;
  Hashtbl.add fb.fb_vregs r t;
  r

let fresh_label fb : label =
  let l = !(fb.fb_next_lbl) in
  incr fb.fb_next_lbl;
  l

let emit fb (i : instr) =
  fb.fb_cur_insns := i :: !(fb.fb_cur_insns)

let finish_block fb (t : term) =
  let blk = { b_label = !(fb.fb_cur_lbl); b_instrs = List.rev !(fb.fb_cur_insns); b_term = t } in
  fb.fb_blocks := blk :: !(fb.fb_blocks);
  fb.fb_cur_insns := []

let start_block fb (l : label) =
  fb.fb_cur_lbl := l;
  fb.fb_cur_insns := []

type lower_env = {
  sigs      : (string, val_sig) Hashtbl.t;
  records   : (string, record_def) Hashtbl.t;
  fields    : (string, record_def * ctype) Hashtbl.t;
  int_lists : (string, int) Hashtbl.t;
  consts    : (string, unit) Hashtbl.t;
  locals    : (string * (vreg * ctype)) list;
  macros    : (string * (string list * expression)) list;
  fb        : fn_builder;
}

let rec bind_pat env (pat : pattern) (rv : vreg) (rt : ctype) : lower_env =
  match pat.ppat_desc with
  | Ppat_var { txt = name; _ } ->
    { env with locals = (name, (rv, rt)) :: env.locals }
  | Ppat_any -> env
  | Ppat_tuple ([(None, p1); (None, p2)], Closed) ->
    (match rt with
     | CTPair (t1, t2) ->
       let sname = match mir_ty_of_ctype rt with TStruct s -> s | _ -> assert false in
       let r1 = fresh_vreg env.fb (mir_ty_of_ctype t1) in
       let r2 = fresh_vreg env.fb (mir_ty_of_ctype t2) in
       emit env.fb (IStructGet (r1, rv, sname, 0));
       emit env.fb (IStructGet (r2, rv, sname, 1));
       let env1 = bind_pat env p1 r1 t1 in
       bind_pat env1 p2 r2 t2
     | _ -> failwith "tuple pattern on non-pair")
  | _ -> failwith "unsupported pattern in let binding"

let rec lower_expr env (e : expression) : vreg * ctype =
  match try_fold_int e with
  | Some v ->
    let r = fresh_vreg env.fb TI32 in
    emit env.fb (IConstI32 (r, v));
    (r, CTInt)
  | None ->
    match e.pexp_desc with
    | Pexp_construct ({ txt = Longident.Lident "true"; _ }, None) ->
      let r = fresh_vreg env.fb TI32 in
      emit env.fb (IConstI32 (r, 1));
      (r, CTBool)
    | Pexp_construct ({ txt = Longident.Lident "false"; _ }, None) ->
      let r = fresh_vreg env.fb TI32 in
      emit env.fb (IConstI32 (r, 0));
      (r, CTBool)
    | Pexp_ident { txt = lid; _ } ->
      let name = lident_str lid in
      (match List.assoc_opt name env.locals with
       | Some vt -> vt
       | None ->
         if Hashtbl.mem env.consts name then begin
           let s = Hashtbl.find env.sigs name in
           let r = fresh_vreg env.fb (mir_ty_of_ctype s.ret) in
           emit env.fb (ICall (r, c_func_name name, []));
           (r, s.ret)
         end else
           failwith ("unbound identifier: " ^ name))
    | Pexp_field (recv, { txt = lid; _ }) ->
      let fname = lident_str lid in
      let (rv, rt) = lower_expr env recv in
      (match rt with
       | CTRecord rname ->
         let rdef = Hashtbl.find env.records rname in
         let rec find_idx i = function
           | [] -> failwith ("unknown field " ^ fname ^ " on " ^ rname)
           | (fn, ft) :: rest -> if fn = fname then (i, ft) else find_idx (i + 1) rest
         in
         let (fidx, ft) = find_idx 0 rdef.fields in
         let r = fresh_vreg env.fb (mir_ty_of_ctype ft) in
         emit env.fb (IStructGet (r, rv, rname, fidx));
         (r, ft)
       | _ -> failwith ("field access on non-record: " ^ fname))
    | Pexp_record (field_inits, None) ->
      (match field_inits with
       | [] -> failwith "empty record literal"
       | ({ txt = lid0; _ }, _) :: _ ->
         let f0 = lident_str lid0 in
         let (rdef, _) =
           match Hashtbl.find_opt env.fields f0 with
           | Some x -> x
           | None -> failwith ("unknown record field: " ^ f0)
         in
         let vals = List.map (fun ({ txt = lid; _ }, fe) ->
           let (fv, _) = lower_expr env fe in
           (lident_str lid, fv)
         ) field_inits in
         let ordered = List.map (fun (fn, _) ->
           match List.assoc_opt fn vals with
           | Some v -> v
           | None -> failwith ("missing field in record literal: " ^ fn)
         ) rdef.fields in
         let rt = CTRecord rdef.rname in
         let r = fresh_vreg env.fb (TStruct rdef.rname) in
         emit env.fb (IStructMake (r, rdef.rname, ordered));
         (r, rt))
    | Pexp_tuple [(None, e1); (None, e2)] ->
      let (r1, t1) = lower_expr env e1 in
      let (r2, t2) = lower_expr env e2 in
      let pt = CTPair (t1, t2) in
      let sname = match mir_ty_of_ctype pt with TStruct s -> s | _ -> assert false in
      let r = fresh_vreg env.fb (TStruct sname) in
      emit env.fb (IStructMake (r, sname, [r1; r2]));
      (r, pt)
    | Pexp_let (Nonrecursive, [ { pvb_pat = { ppat_desc = Ppat_var { txt = mname; _ }; _ };
                                  pvb_expr = ({ pexp_desc = Pexp_function (mparams, None, Pfunction_body mbody); _ }); _ } ], body) ->
      let mpnames = List.map (fun p ->
        match p.pparam_desc with
        | Pparam_val (Nolabel, None, { ppat_desc = Ppat_var { txt = n; _ }; _ }) -> n
        | _ -> failwith "unsupported local function parameter"
      ) mparams in
      lower_expr { env with macros = (mname, (mpnames, mbody)) :: env.macros } body
    | Pexp_let (Nonrecursive, [ vb ], body) ->
      let (rv, rt) = lower_expr env vb.pvb_expr in
      let env' = bind_pat env vb.pvb_pat rv rt in
      lower_expr env' body
    | Pexp_ifthenelse (cond, e_then, Some e_else) ->
      let (cv, _) = lower_expr env cond in
      let l_then = fresh_label env.fb in
      let l_else = fresh_label env.fb in
      let l_join = fresh_label env.fb in
      finish_block env.fb (TBr (cv, l_then, l_else));
      start_block env.fb l_then;
      let (tv, tt) = lower_expr env e_then in
      let res = fresh_vreg env.fb (mir_ty_of_ctype tt) in
      emit env.fb (IMov (res, tv));
      finish_block env.fb (TJmp l_join);
      start_block env.fb l_else;
      let (ev, et) = lower_expr env e_else in
      if tt <> et then failwith "if/else branch type mismatch";
      emit env.fb (IMov (res, ev));
      finish_block env.fb (TJmp l_join);
      start_block env.fb l_join;
      (res, tt)
    | Pexp_apply (fn, args) ->
      let arg_exprs = List.map (fun (lbl, a) ->
        if lbl <> Nolabel then failwith "labeled argument not supported";
        a
      ) args in
      if is_testbit_lambda fn then begin
        match arg_exprs with
        | [a1; a2] ->
          let (v1, _) = lower_expr env a1 in
          let (v2, _) = lower_expr env a2 in
          let r = fresh_vreg env.fb TI32 in
          emit env.fb (IBinop (r, BTestBit, v1, v2));
          (r, CTBool)
        | _ -> failwith "testbit expects 2 args"
      end else if is_b2z_lambda fn then begin
        match arg_exprs with
        | [a1] ->
          let (v1, _) = lower_expr env a1 in
          (v1, CTInt) (* bool is already 0/1 in TI32 *)
        | _ -> failwith "b2z expects 1 arg"
      end else if is_z_to_nat_lambda fn then begin
        match arg_exprs with
        | [a1] ->
          let (v1, _) = lower_expr env a1 in
          let r = fresh_vreg env.fb TI32 in
          emit env.fb (IUnop (r, UZToNat, v1));
          (r, CTInt)
        | _ -> failwith "z_to_nat expects 1 arg"
      end else if is_nat_rec_lambda fn then begin
        match arg_exprs with
        | [fO; fS; scr] ->
          let (_, e0) = match extract_single_param fO with Some x -> x | None -> failwith "bad fO" in
          let (svar, es) = match extract_single_param fS with Some x -> x | None -> failwith "bad fS" in
          let (sv, _) = lower_expr env scr in
          let c0 = fresh_vreg env.fb TI32 in
          emit env.fb (IConstI32 (c0, 0));
          let is_z = fresh_vreg env.fb TI32 in
          emit env.fb (IBinop (is_z, BCmpEq, sv, c0));
          let l_zero = fresh_label env.fb in
          let l_succ = fresh_label env.fb in
          let l_join = fresh_label env.fb in
          finish_block env.fb (TBr (is_z, l_zero, l_succ));
          start_block env.fb l_zero;
          let (r0, t0) = lower_expr env e0 in
          let res = fresh_vreg env.fb (mir_ty_of_ctype t0) in
          emit env.fb (IMov (res, r0));
          finish_block env.fb (TJmp l_join);
          start_block env.fb l_succ;
          let env_s = match svar with
            | Some vn ->
              let c1 = fresh_vreg env.fb TI32 in
              emit env.fb (IConstI32 (c1, 1));
              let pred = fresh_vreg env.fb TI32 in
              emit env.fb (IBinop (pred, BSub, sv, c1));
              { env with locals = (vn, (pred, CTInt)) :: env.locals }
            | None -> env
          in
          let (rs, _) = lower_expr env_s es in
          emit env.fb (IMov (res, rs));
          finish_block env.fb (TJmp l_join);
          start_block env.fb l_join;
          (res, t0)
        | _ -> failwith "nat recursor expects 3 args"
      end else begin
        match fn.pexp_desc with
        | Pexp_ident { txt = lid; _ } -> lower_call env (lident_str lid) arg_exprs
        | _ -> failwith "higher-order call not supported"
      end
    | _ -> failwith "unsupported OCaml expression"

and lower_call env fname args : vreg * ctype =
  let bin op rt a b =
    let (va, _) = lower_expr env a in
    let (vb, _) = lower_expr env b in
    let r = fresh_vreg env.fb TI32 in
    emit env.fb (IBinop (r, op, va, vb));
    (r, rt)
  in
  match fname, args with
  | "~-", [a] ->
    let (va, _) = lower_expr env a in
    let r = fresh_vreg env.fb TI32 in
    emit env.fb (IUnop (r, UNeg, va));
    (r, CTInt)
  | "abs", [a] ->
    let (va, _) = lower_expr env a in
    let r = fresh_vreg env.fb TI32 in
    emit env.fb (IUnop (r, UAbs, va));
    (r, CTInt)
  | "negb", [a] ->
    let (va, _) = lower_expr env a in
    let r = fresh_vreg env.fb TI32 in
    emit env.fb (IUnop (r, UNotBool, va));
    (r, CTBool)
  | "Stdlib.Int.succ", [a] ->
    let (va, _) = lower_expr env a in
    let c1 = fresh_vreg env.fb TI32 in
    emit env.fb (IConstI32 (c1, 1));
    let r = fresh_vreg env.fb TI32 in
    emit env.fb (IBinop (r, BAdd, va, c1));
    (r, CTInt)
  | "+", [a; b] -> bin BAdd CTInt a b
  | "-", [a; b] -> bin BSub CTInt a b
  | "*", [a; b] -> bin BMul CTInt a b
  | "Z.div", [a; b] -> bin BZDiv CTInt a b
  | "Z.modulo", [a; b] -> bin BZMod CTInt a b
  | "Z.pow", [a; b] -> bin BZPow CTInt a b
  | "min", [a; b] -> bin BMin CTInt a b
  | "max", [a; b] -> bin BMax CTInt a b
  | "land", [a; b] -> bin BAnd CTInt a b
  | "lor", [a; b] -> bin BOr CTInt a b
  | "lxor", [a; b] -> bin BXor CTInt a b
  | "asr", [a; b] -> bin BAsr CTInt a b
  | "lsl", [a; b] -> bin BLsl CTInt a b
  | "u32_add", [a; b] -> bin BU32Add CTInt a b
  | "u32_sub", [a; b] -> bin BU32Sub CTInt a b
  | "u32_mul", [a; b] -> bin BU32Mul CTInt a b
  | "u32_shr", [a; b] -> bin BU32Shr CTInt a b
  | "u32_div", [a; b] -> bin BU32Div CTInt a b
  | "u32_mod", [a; b] -> bin BU32Mod CTInt a b
  | "=", [a; b] -> bin BCmpEq CTBool a b
  | "<>", [a; b] -> bin BCmpNe CTBool a b
  | "<", [a; b] -> bin BCmpLt CTBool a b
  | "<=", [a; b] -> bin BCmpLe CTBool a b
  | ">", [a; b] -> bin BCmpGt CTBool a b
  | ">=", [a; b] -> bin BCmpGe CTBool a b
  | "&&", [a; b] ->
    let (va, _) = lower_expr env a in
    let res = fresh_vreg env.fb TI32 in
    let l_rhs = fresh_label env.fb in
    let l_false = fresh_label env.fb in
    let l_join = fresh_label env.fb in
    finish_block env.fb (TBr (va, l_rhs, l_false));
    start_block env.fb l_rhs;
    let (vb, _) = lower_expr env b in
    emit env.fb (IMov (res, vb));
    finish_block env.fb (TJmp l_join);
    start_block env.fb l_false;
    emit env.fb (IConstI32 (res, 0));
    finish_block env.fb (TJmp l_join);
    start_block env.fb l_join;
    (res, CTBool)
  | "||", [a; b] ->
    let (va, _) = lower_expr env a in
    let res = fresh_vreg env.fb TI32 in
    let l_true = fresh_label env.fb in
    let l_rhs = fresh_label env.fb in
    let l_join = fresh_label env.fb in
    finish_block env.fb (TBr (va, l_true, l_rhs));
    start_block env.fb l_true;
    emit env.fb (IConstI32 (res, 1));
    finish_block env.fb (TJmp l_join);
    start_block env.fb l_rhs;
    let (vb, _) = lower_expr env b in
    emit env.fb (IMov (res, vb));
    finish_block env.fb (TJmp l_join);
    start_block env.fb l_join;
    (res, CTBool)
  | "nth", [idx_e; { pexp_desc = Pexp_ident { txt = tbl_lid; _ }; _ }; def_e] ->
    let tname = lident_str tbl_lid in
    (match Hashtbl.find_opt env.int_lists tname with
     | Some len ->
       let (vi, _) = lower_expr env idx_e in
       let (vd, _) = lower_expr env def_e in
       let r = fresh_vreg env.fb TI32 in
       emit env.fb (INth (r, vi, c_tbl_name tname, len, vd));
       (r, CTInt)
     | None -> failwith ("nth on unknown constant int list: " ^ tname))
  | ("b8_srai" | "b8_srli" | "b8_slli"), [a; imm] ->
    let (va, _) = lower_expr env a in
    let n = match try_fold_int imm with
      | Some v -> v
      | None -> failwith ("SIMD shift count must be constant in " ^ fname)
    in
    let op = match fname with "b8_srai" -> V32Srai | "b8_srli" -> V32Srli | _ -> V32Slli in
    let r = fresh_vreg env.fb TB256 in
    emit env.fb (IB8ShiftImm (r, op, va, n));
    (r, CTRecord "b8_t")
  | _ when List.mem_assoc fname env.macros ->
    let (mpnames, mbody) = List.assoc fname env.macros in
    let evaluated = List.map (lower_expr env) args in
    let locals' = List.combine mpnames evaluated @ env.locals in
    lower_expr { env with locals = locals' } mbody
  | _ ->
    let is_bprim =
      (starts_with ~prefix:"b8_" fname
       && fname <> "b8_0" && fname <> "b8_1" && fname <> "b8_2" && fname <> "b8_3"
       && fname <> "b8_4" && fname <> "b8_5" && fname <> "b8_6" && fname <> "b8_7")
      || (starts_with ~prefix:"b16_" fname && fname <> "b16_lo" && fname <> "b16_hi")
      || (starts_with ~prefix:"b32_" fname
          && fname <> "b32_lo" && fname <> "b32_hi"
          && fname <> "b32_i16_lo" && fname <> "b32_i16_hi"
          && fname <> "b32_i32_0" && fname <> "b32_i32_1" && fname <> "b32_i32_2" && fname <> "b32_i32_3"
          && fname <> "b32_p0" && fname <> "b32_p1")
    in
    (match Hashtbl.find_opt env.sigs fname with
     | Some s ->
       if List.length s.args <> List.length args then
         failwith ("arity mismatch calling " ^ fname);
       let vargs = List.map (fun a -> fst (lower_expr env a)) args in
       let r = fresh_vreg env.fb (mir_ty_of_ctype s.ret) in
       let callee = if is_bprim then "ptlf_isa_" ^ sanitize_ident fname else c_func_name fname in
       emit env.fb (ICall (r, callee, vargs));
       (r, s.ret)
     | None -> failwith ("unsupported function call: " ^ fname))

(* Lower v16/v32 portable SIMD lane kernels *)
let rec lower_simd_expr fb consts (vty : ty) (locals : (string * vreg) list) (e : expression) : vreg =
  match e.pexp_desc with
  | Pexp_ident { txt = lid; _ } ->
    let name = lident_str lid in
    (match List.assoc_opt name locals with
     | Some v -> v
     | None ->
       if Hashtbl.mem consts name then begin
         let r = fresh_vreg fb TI32 in
         emit fb (ICall (r, c_func_name name, []));
         r
       end else failwith ("unbound ident in SIMD kernel: " ^ name))
  | Pexp_let (Nonrecursive, [ vb ], body) ->
    let rhs = lower_simd_expr fb consts vty locals vb.pvb_expr in
    (match vb.pvb_pat.ppat_desc with
     | Ppat_var { txt = vname; _ } ->
       lower_simd_expr fb consts vty ((vname, rhs) :: locals) body
     | _ -> failwith "unsupported let pattern in SIMD kernel")
  | Pexp_apply ({ pexp_desc = Pexp_ident { txt = lid; _ }; _ }, args) ->
    let fn = lident_str lid in
    let arg_es = List.map snd args in
    let eval_scalar a =
      match try_fold_int a with
      | Some v ->
        let r = fresh_vreg fb TI32 in
        emit fb (IConstI32 (r, v));
        r
      | None -> lower_simd_expr fb consts vty locals a
    in
    let eval_vec a = lower_simd_expr fb consts vty locals a in
    let emit_v16 op vs =
      let r = fresh_vreg fb TV16 in
      emit fb (IV16Op (r, op, vs));
      r
    in
    let emit_v32 op vs =
      let r = fresh_vreg fb TV32 in
      emit fb (IV32Op (r, op, vs));
      r
    in
    (match fn, arg_es with
     | "v16_set1", [a] -> emit_v16 V16Set1 [eval_scalar a]
     | "v16_and", [a; b] -> emit_v16 V16And [eval_vec a; eval_vec b]
     | "v16_or", [a; b] -> emit_v16 V16Or [eval_vec a; eval_vec b]
     | "v16_xor", [a; b] -> emit_v16 V16Xor [eval_vec a; eval_vec b]
     | "v16_andnot", [a; b] -> emit_v16 V16AndNot [eval_vec a; eval_vec b]
     | "v16_adds_u16", [a; b] -> emit_v16 V16AddsU16 [eval_vec a; eval_vec b]
     | "v16_subs_u16", [a; b] -> emit_v16 V16SubsU16 [eval_vec a; eval_vec b]
     | "v16_min_u16", [a; b] -> emit_v16 V16MinU16 [eval_vec a; eval_vec b]
     | "v16_max_u16", [a; b] -> emit_v16 V16MaxU16 [eval_vec a; eval_vec b]
     | "v16_add", [a; b] -> emit_v16 V16Add [eval_vec a; eval_vec b]
     | "v16_sub", [a; b] -> emit_v16 V16Sub [eval_vec a; eval_vec b]
     | "v16_mullo", [a; b] -> emit_v16 V16MulLo [eval_vec a; eval_vec b]
     | "v16_mulhi_u16", [a; b] -> emit_v16 V16MulHiU16 [eval_vec a; eval_vec b]
     | "v16_mulhrs_s16", [a; b] -> emit_v16 V16MulHrsS16 [eval_vec a; eval_vec b]
     | "v16_abs_s16", [a] -> emit_v16 V16AbsS16 [eval_vec a]
     | "v16_sign_s16", [a; b] -> emit_v16 V16SignS16 [eval_vec a; eval_vec b]
     | "v16_cmpeq", [a; b] -> emit_v16 V16CmpEq [eval_vec a; eval_vec b]
     | "v16_cmpgt_s", [a; b] -> emit_v16 V16CmpGtS [eval_vec a; eval_vec b]
     | "v16_lut_log1p", [a] -> emit_v16 V16LutLog1p [eval_vec a]
     | "v16_lut_log1m", [a] -> emit_v16 V16LutLog1m [eval_vec a]
     | "v16_slli", [a; imm] ->
       let n = match try_fold_int imm with Some v -> v | None -> failwith "v16_slli imm" in
       let r = fresh_vreg fb TV16 in
       emit fb (IV16Imm (r, V16Slli, eval_vec a, n)); r
     | "v16_srli", [a; imm] ->
       let n = match try_fold_int imm with Some v -> v | None -> failwith "v16_srli imm" in
       let r = fresh_vreg fb TV16 in
       emit fb (IV16Imm (r, V16Srli, eval_vec a, n)); r
     | "v32_set1", [a] -> emit_v32 V32Set1 [eval_scalar a]
     | "v32_add", [a; b] -> emit_v32 V32Add [eval_vec a; eval_vec b]
     | "v32_uadd", [a; b] -> emit_v32 V32UAdd [eval_vec a; eval_vec b]
     | "v32_sub", [a; b] -> emit_v32 V32Sub [eval_vec a; eval_vec b]
     | "v32_mullo", [a; b] -> emit_v32 V32MulLo [eval_vec a; eval_vec b]
     | "v32_and", [a; b] -> emit_v32 V32And [eval_vec a; eval_vec b]
     | "v32_or", [a; b] -> emit_v32 V32Or [eval_vec a; eval_vec b]
     | "v32_xor", [a; b] -> emit_v32 V32Xor [eval_vec a; eval_vec b]
     | "v32_min", [a; b] -> emit_v32 V32Min [eval_vec a; eval_vec b]
     | "v32_max", [a; b] -> emit_v32 V32Max [eval_vec a; eval_vec b]
     | "v32_abs", [a] -> emit_v32 V32Abs [eval_vec a]
     | "v32_cmpeq", [a; b] -> emit_v32 V32CmpEq [eval_vec a; eval_vec b]
     | "v32_cmpgt", [a; b] -> emit_v32 V32CmpGt [eval_vec a; eval_vec b]
     | "v32_select", [m; a; b] -> emit_v32 V32Select [eval_vec m; eval_vec a; eval_vec b]
     | "v32_srai", [a; imm] ->
       let n = match try_fold_int imm with Some v -> v | None -> failwith "v32_srai imm" in
       let r = fresh_vreg fb TV32 in
       emit fb (IV32Imm (r, V32Srai, eval_vec a, n)); r
     | "v32_srli", [a; imm] ->
       let n = match try_fold_int imm with Some v -> v | None -> failwith "v32_srli imm" in
       let r = fresh_vreg fb TV32 in
       emit fb (IV32Imm (r, V32Srli, eval_vec a, n)); r
     | "v32_slli", [a; imm] ->
       let n = match try_fold_int imm with Some v -> v | None -> failwith "v32_slli imm" in
       let r = fresh_vreg fb TV32 in
       emit fb (IV32Imm (r, V32Slli, eval_vec a, n)); r
     | _ when is_v16_kernel fn || is_v32_kernel fn ->
       let vargs = List.map eval_vec arg_es in
       let r = fresh_vreg fb vty in
       emit fb (ICall (r, c_func_name fn, vargs));
       r
     | _ -> failwith ("unsupported op in SIMD kernel: " ^ fn))
  | _ -> failwith "unsupported expr in SIMD kernel"

let parse_program ~(mli_path : string) ~(ml_path : string) : Mir.program =
  let (sigs, records, fields) = parse_mli mli_path in
  let consts = Hashtbl.create 32 in
  let int_lists = Hashtbl.create 16 in
  Hashtbl.iter (fun k s -> if s.args = [] then Hashtbl.replace consts k ()) sigs;

  let ic = open_in ml_path in
  let lb = Lexing.from_channel ic in
  let items = Parse.implementation lb in
  close_in ic;

  let structs = ref [
    { sd_name = "pair2";      sd_fields = [("fst", TI32); ("snd", TI32)] };
    { sd_name = "pair3";      sd_fields = [("fst", TStruct "pair2"); ("snd", TI32)] };
    { sd_name = "pair4";      sd_fields = [("fst", TStruct "pair3"); ("snd", TI32)] };
    { sd_name = "b32_i16_t";  sd_fields = [("b32_i16_lo", TB256); ("b32_i16_hi", TB256)] };
    { sd_name = "b32_i32_t";  sd_fields = [("b32_i32_0", TB256); ("b32_i32_1", TB256); ("b32_i32_2", TB256); ("b32_i32_3", TB256)] };
    { sd_name = "b32_pair_t"; sd_fields = [("b32_p0", TB256); ("b32_p1", TB256)] };
    { sd_name = "b8_pair_t";  sd_fields = [("fst", TB256); ("snd", TB256)] };
  ] in
  let tables = ref [] in
  let funcs = ref [] in

  List.iter (fun item ->
    match item.pstr_desc with
    | Pstr_type (_, tds) ->
      List.iter (fun td ->
        match td.ptype_kind with
        | Ptype_record _ ->
          let rname = td.ptype_name.txt in
          if not (is_isa_record_name rname) then
            (match Hashtbl.find_opt records rname with
             | Some rdef ->
               let sd = {
                 sd_name = rname;
                 sd_fields = List.map (fun (fn, ft) -> (sanitize_ident fn, mir_ty_of_ctype ft)) rdef.fields;
               } in
               structs := !structs @ [sd]
             | None -> ())
        | _ -> ()
      ) tds
    | Pstr_value ((Nonrecursive | Recursive), [ vb ]) ->
      (match vb.pvb_pat.ppat_desc with
       | Ppat_var { txt = name; _ } ->
         if name = "negb" || name = "nth"
            || starts_with ~prefix:"u32_" name
            || starts_with ~prefix:"v16_" name || starts_with ~prefix:"v32_" name
            || is_block_isa_helper name then ()
         else if is_v16_kernel name || is_v32_kernel name then begin
           let vty = if is_v16_kernel name then TV16 else TV32 in
           let (pnames, body) = extract_params vb.pvb_expr in
           let fb = create_builder () in
           let locals = List.map (fun pn -> (pn, fresh_vreg fb vty)) pnames in
           let ret_v = lower_simd_expr fb consts vty locals body in
           finish_block fb (TRet ret_v);
           let fn = {
             fn_name = c_func_name name;
             fn_params = List.map (fun pn -> (sanitize_ident pn, vty)) pnames;
             fn_ret = vty;
             fn_vregs = fb.fb_vregs;
             fn_blocks = List.rev !(fb.fb_blocks);
           } in
           funcs := fn :: !funcs
         end else begin
           match Hashtbl.find_opt sigs name with
           | None -> failwith ("top-level binding missing from .mli: " ^ name)
           | Some s when s.args = [] && s.ret = CTIntList ->
             (match try_fold_int_list vb.pvb_expr with
              | Some vals ->
                let len = List.length vals in
                Hashtbl.replace int_lists name len;
                let tname = c_tbl_name name in
                tables := { rt_name = tname; rt_vals = vals } :: !tables;
                let fb = create_builder () in
                let r = fresh_vreg fb TPtr in
                emit fb (ILeaSym (r, tname));
                finish_block fb (TRet r);
                let fn = {
                  fn_name = c_func_name name;
                  fn_params = [];
                  fn_ret = TPtr;
                  fn_vregs = fb.fb_vregs;
                  fn_blocks = List.rev !(fb.fb_blocks);
                } in
                funcs := fn :: !funcs
              | None -> failwith ("non-constant int list: " ^ name))
           | Some s ->
             let (pnames, body) = extract_params_arity (List.length s.args) vb.pvb_expr in
             let fb = create_builder () in
             let param_list = List.combine pnames s.args in
             let locals = List.map (fun (pn, pt) ->
               let r = fresh_vreg fb (mir_ty_of_ctype pt) in
               (pn, (r, pt))
             ) param_list in
             let env = { sigs; records; fields; int_lists; consts; locals; macros = []; fb } in
             let (ret_v, _) = lower_expr env body in
             finish_block fb (TRet ret_v);
             let fn = {
               fn_name = c_func_name name;
               fn_params = List.map (fun (pn, pt) -> (sanitize_ident pn, mir_ty_of_ctype pt)) param_list;
               fn_ret = mir_ty_of_ctype s.ret;
               fn_vregs = fb.fb_vregs;
               fn_blocks = List.rev !(fb.fb_blocks);
             } in
             funcs := fn :: !funcs
         end
       | _ -> failwith "unsupported top-level let pattern")
    | _ -> ()
  ) items;
  { p_structs = !structs; p_tables = List.rev !tables; p_strings = []; p_funcs = List.rev !funcs }
