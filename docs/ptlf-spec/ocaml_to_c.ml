(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ocaml_to_c.ml -- Transpile Rocq-extracted OCaml to pure-int C99.      *)
(*                                                                       *)
(* Parses ptlf_extracted.mli + ptlf_extracted.ml via OCaml compiler-libs *)
(* (Parse.interface / Parse.implementation), folds ExtrOcamlZInt binary  *)
(* constants and nat succ chains, lowers records, tuples, recursion, and *)
(* nat-recursors into strict ISO C99 + C++17 with zero float/double/     *)
(* int64_t. Fails closed on any unsupported OCaml AST construct.         *)
(* ===================================================================== *)

open Parsetree
open Asttypes

type ctype =
  | TInt
  | TBool
  | TPair of ctype * ctype
  | TRecord of string

type val_sig = {
  args : ctype list;
  ret  : ctype;
}

type record_def = {
  rname  : string;
  fields : (string * ctype) list;
}

let rec ctype_of_core_type (records : (string, record_def) Hashtbl.t) (ct : core_type) : ctype =
  match ct.ptyp_desc with
  | Ptyp_constr ({ txt = Longident.Lident "int"; _ }, []) -> TInt
  | Ptyp_constr ({ txt = Longident.Lident "bool"; _ }, []) -> TBool
  | Ptyp_constr ({ txt = Longident.Lident name; _ }, []) when Hashtbl.mem records name ->
    TRecord name
  | Ptyp_tuple [(None, a); (None, b)] ->
    TPair (ctype_of_core_type records a, ctype_of_core_type records b)
  | _ -> failwith "unsupported core_type in .mli"

let rec parse_sig_type (records : (string, record_def) Hashtbl.t) (ct : core_type) : val_sig =
  match ct.ptyp_desc with
  | Ptyp_arrow (Nolabel, arg, rest) ->
    let s = parse_sig_type records rest in
    { args = ctype_of_core_type records arg :: s.args; ret = s.ret }
  | _ ->
    { args = []; ret = ctype_of_core_type records ct }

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

let c_func_name (s : string) : string =
  "ptlf_ext_" ^ sanitize_ident s

let c_record_name (s : string) : string =
  "ptlf_ext_" ^ sanitize_ident s ^ "_t"

let rec ctype_name = function
  | TInt -> "int32_t"
  | TBool -> "int"
  | TRecord name -> c_record_name name
  | TPair (TInt, TInt) -> "ptlf_ext_pair2_t"
  | TPair (TPair (TInt, TInt), TInt) -> "ptlf_ext_pair3_t"
  | TPair (TPair (TPair (TInt, TInt), TInt), TInt) -> "ptlf_ext_pair4_t"
  | _ -> failwith "unsupported tuple shape for C struct type"

let lident_str (lid : Longident.t) : string =
  String.concat "." (Longident.flatten lid)

(* Fold ExtrOcamlZInt binary constant encodings and ExtrOcamlNatInt succ chains *)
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
        (* 2 * p *)
        | Pexp_apply ({ pexp_desc = Pexp_ident { txt = Longident.Lident "*"; _ }; _ },
            [ (Nolabel, { pexp_desc = Pexp_constant { pconst_desc = Pconst_integer ("2", None); _ }; _ });
              (Nolabel, { pexp_desc = Pexp_ident { txt = Longident.Lident vname; _ }; _ }) ])
          when vname = p -> Some (2 * v)
        (* 1 + (2 * p) *)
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

let extract_single_param (fn : expression) : (string option * expression) option =
  match fn.pexp_desc with
  | Pexp_function ([ { pparam_desc = Pparam_val (Nolabel, None, pat); _ } ], None, Pfunction_body body) ->
    (match pat.ppat_desc with
     | Ppat_var { txt = n; _ } -> Some (Some n, body)
     | Ppat_any -> Some (None, body)
     | _ -> None)
  | _ -> None

(* Recognize inlined Z.testbit: (fun a n -> ((a asr n) land 1) <> 0) *)
let is_testbit_lambda (fn : expression) : bool =
  match fn.pexp_desc with
  | Pexp_function ([ { pparam_desc = Pparam_val (Nolabel, None, { ppat_desc = Ppat_var { txt = "a"; _ }; _ }); _ };
                     { pparam_desc = Pparam_val (Nolabel, None, { ppat_desc = Ppat_var { txt = "n"; _ }; _ }); _ } ],
                   None, Pfunction_body body) ->
    (match body.pexp_desc with
     | Pexp_apply ({ pexp_desc = Pexp_ident { txt = Longident.Lident "<>"; _ }; _ }, [ _; _ ]) -> true
     | _ -> false)
  | _ -> false

(* Recognize inlined ExtrOcamlNatInt nat recursor:
   (fun fO fS n -> if n=0 then fO () else fS (n-1)) *)
let is_nat_rec_lambda (fn : expression) : bool =
  match fn.pexp_desc with
  | Pexp_function ([ { pparam_desc = Pparam_val (Nolabel, None, { ppat_desc = Ppat_var { txt = "fO"; _ }; _ }); _ };
                     { pparam_desc = Pparam_val (Nolabel, None, { ppat_desc = Ppat_var { txt = "fS"; _ }; _ }); _ };
                     { pparam_desc = Pparam_val (Nolabel, None, { ppat_desc = Ppat_var { txt = "n"; _ }; _ }); _ } ],
                   None, Pfunction_body _) -> true
  | _ -> false

(* Recognize inlined Z.b2z: (fun b -> if b then 1 else 0) *)
let is_b2z_lambda (fn : expression) : bool =
  match fn.pexp_desc with
  | Pexp_function ([ { pparam_desc = Pparam_val (Nolabel, None, { ppat_desc = Ppat_var { txt = "b"; _ }; _ }); _ } ],
                   None, Pfunction_body { pexp_desc = Pexp_ifthenelse (
                     { pexp_desc = Pexp_ident { txt = Longident.Lident "b"; _ }; _ },
                     { pexp_desc = Pexp_constant { pconst_desc = Pconst_integer ("1", None); _ }; _ },
                     Some { pexp_desc = Pexp_constant { pconst_desc = Pconst_integer ("0", None); _ }; _ }); _ }) -> true
  | _ -> false

(* Recognize inlined Z.to_nat: (fun z -> if z <= 0 then 0 else z) *)
let is_z_to_nat_lambda (fn : expression) : bool =
  match fn.pexp_desc with
  | Pexp_function ([ { pparam_desc = Pparam_val (Nolabel, None, { ppat_desc = Ppat_var { txt = "z"; _ }; _ }); _ } ],
                   None, Pfunction_body { pexp_desc = Pexp_ifthenelse (
                     _,
                     { pexp_desc = Pexp_constant { pconst_desc = Pconst_integer ("0", None); _ }; _ },
                     Some { pexp_desc = Pexp_ident { txt = Longident.Lident "z"; _ }; _ }); _ }) -> true
  | _ -> false

type env = {
  sigs    : (string, val_sig) Hashtbl.t;
  records : (string, record_def) Hashtbl.t;
  fields  : (string, record_def * ctype) Hashtbl.t;
  locals  : (string * ctype) list;
  consts  : (string, unit) Hashtbl.t;
  buf     : Buffer.t;
  tmp_id  : int ref;
}

let fresh_tmp (env : env) : string =
  let n = !(env.tmp_id) in
  incr env.tmp_id;
  Printf.sprintf "_t%d" n

let emit_line (env : env) (indent : int) (s : string) =
  for _ = 1 to indent do Buffer.add_string env.buf "  " done;
  Buffer.add_string env.buf s;
  Buffer.add_char env.buf '\n'

(* Lower an expression to a C expression string + its ctype, emitting any
   preceding helper statements into env.buf at indentation level [indent]. *)
let rec lower_expr (env : env) (indent : int) (e : expression) : string * ctype =
  match try_fold_int e with
  | Some v -> (Printf.sprintf "INT32_C(%d)" v, TInt)
  | None ->
    match e.pexp_desc with
    | Pexp_construct ({ txt = Longident.Lident "true"; _ }, None) -> ("1", TBool)
    | Pexp_construct ({ txt = Longident.Lident "false"; _ }, None) -> ("0", TBool)

    | Pexp_ident { txt = lid; _ } ->
      let name = lident_str lid in
      (match List.assoc_opt name env.locals with
       | Some t -> (sanitize_ident name, t)
       | None ->
         if Hashtbl.mem env.consts name then
           let s = Hashtbl.find env.sigs name in
           (c_func_name name ^ "()", s.ret)
         else
           failwith ("unbound identifier: " ^ name))

    | Pexp_field (recv, { txt = lid; _ }) ->
      let fname = lident_str lid in
      let (rs, rt) = lower_expr env indent recv in
      (match rt with
       | TRecord rname ->
         let rdef = Hashtbl.find env.records rname in
         (match List.assoc_opt fname rdef.fields with
          | Some ft -> (Printf.sprintf "%s.%s" rs (sanitize_ident fname), ft)
          | None -> failwith ("unknown field " ^ fname ^ " on record " ^ rname))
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
           let fn = lident_str lid in
           let (fs, _) = lower_expr env indent fe in
           (fn, fs)
         ) field_inits in
         let ordered = List.map (fun (fn, _) ->
           match List.assoc_opt fn vals with
           | Some v -> v
           | None -> failwith ("missing field in record literal: " ^ fn)
         ) rdef.fields in
         let rt = TRecord rdef.rname in
         let tmp = fresh_tmp env in
         emit_line env indent
           (Printf.sprintf "%s %s = { %s };" (ctype_name rt) tmp (String.concat ", " ordered));
         (tmp, rt))

    | Pexp_tuple [(None, e1); (None, e2)] ->
      let (s1, t1) = lower_expr env indent e1 in
      let (s2, t2) = lower_expr env indent e2 in
      let pt = TPair (t1, t2) in
      let tmp = fresh_tmp env in
      emit_line env indent (Printf.sprintf "%s %s = { %s, %s };" (ctype_name pt) tmp s1 s2);
      (tmp, pt)

    | Pexp_let (Nonrecursive, [ vb ], body) ->
      let (rhs_s, rhs_t) = lower_expr env indent vb.pvb_expr in
      let env' = bind_pattern env indent vb.pvb_pat rhs_s rhs_t in
      lower_expr env' indent body

    | Pexp_ifthenelse (cond, e_then, Some e_else) ->
      let (cs, _) = lower_expr env indent cond in
      let sub_t = { env with buf = Buffer.create 64 } in
      let (ts, tt) = lower_expr sub_t 0 e_then in
      let sub_e = { env with buf = Buffer.create 64 } in
      let (es, et) = lower_expr sub_e 0 e_else in
      if tt <> et then failwith "if/else branch type mismatch";
      if Buffer.length sub_t.buf = 0 && Buffer.length sub_e.buf = 0 then
        (Printf.sprintf "((%s) ? (%s) : (%s))" cs ts es, tt)
      else begin
        let res = fresh_tmp env in
        emit_line env indent (Printf.sprintf "%s %s;" (ctype_name tt) res);
        emit_line env indent (Printf.sprintf "if (%s) {" cs);
        let (ts2, _) = lower_expr env (indent + 1) e_then in
        emit_line env (indent + 1) (Printf.sprintf "%s = %s;" res ts2);
        emit_line env indent "} else {";
        let (es2, _) = lower_expr env (indent + 1) e_else in
        emit_line env (indent + 1) (Printf.sprintf "%s = %s;" res es2);
        emit_line env indent "}";
        (res, tt)
      end

    | Pexp_apply (fn, args) ->
      let arg_exprs = List.map (fun (lbl, a) ->
        if lbl <> Nolabel then failwith "labeled argument not supported";
        a
      ) args in
      if is_testbit_lambda fn then begin
        match arg_exprs with
        | [a1; a2] ->
          let (s1, _) = lower_expr env indent a1 in
          let (s2, _) = lower_expr env indent a2 in
          (Printf.sprintf "ptlf_ext_testbit(%s, %s)" s1 s2, TBool)
        | _ -> failwith "testbit expects 2 args"
      end else if is_b2z_lambda fn then begin
        match arg_exprs with
        | [a1] ->
          let (s1, _) = lower_expr env indent a1 in
          (Printf.sprintf "((%s) ? INT32_C(1) : INT32_C(0))" s1, TInt)
        | _ -> failwith "b2z expects 1 arg"
      end else if is_z_to_nat_lambda fn then begin
        match arg_exprs with
        | [a1] ->
          let (s1, _) = lower_expr env indent a1 in
          (Printf.sprintf "ptlf_ext_z_to_nat(%s)" s1, TInt)
        | _ -> failwith "z_to_nat expects 1 arg"
      end else if is_nat_rec_lambda fn then begin
        match arg_exprs with
        | [fO; fS; scr] ->
          let (_, e0) = match extract_single_param fO with Some x -> x | None -> failwith "bad fO" in
          let (svar, es) = match extract_single_param fS with Some x -> x | None -> failwith "bad fS" in
          let (ss, _) = lower_expr env indent scr in
          let sub_0 = { env with buf = Buffer.create 64 } in
          let (_, t0) = lower_expr sub_0 0 e0 in
          let res = fresh_tmp env in
          emit_line env indent (Printf.sprintf "%s %s;" (ctype_name t0) res);
          emit_line env indent (Printf.sprintf "if (%s == INT32_C(0)) {" ss);
          let (r0, _) = lower_expr env (indent + 1) e0 in
          emit_line env (indent + 1) (Printf.sprintf "%s = %s;" res r0);
          emit_line env indent "} else {";
          let env_s = match svar with
            | Some vn ->
              let cvn = sanitize_ident vn in
              emit_line env (indent + 1) (Printf.sprintf "const int32_t %s = (%s - INT32_C(1));" cvn ss);
              { env with locals = (vn, TInt) :: env.locals }
            | None -> env
          in
          let (rs, _) = lower_expr env_s (indent + 1) es in
          emit_line env (indent + 1) (Printf.sprintf "%s = %s;" res rs);
          emit_line env indent "}";
          (res, t0)
        | _ -> failwith "nat recursor expects 3 args"
      end else begin
        match fn.pexp_desc with
        | Pexp_ident { txt = lid; _ } ->
          let fname = lident_str lid in
          lower_call env indent fname arg_exprs
        | _ -> failwith "higher-order call not supported"
      end

    | _ -> failwith "unsupported OCaml expression"

and bind_pattern (env : env) (indent : int) (pat : pattern) (rhs_s : string) (rhs_t : ctype) : env =
  match pat.ppat_desc with
  | Ppat_var { txt = name; _ } ->
    let cname = sanitize_ident name in
    emit_line env indent (Printf.sprintf "const %s %s = %s;" (ctype_name rhs_t) cname rhs_s);
    { env with locals = (name, rhs_t) :: env.locals }
  | Ppat_any -> env
  | Ppat_tuple ([(None, p1); (None, p2)], Closed) ->
    (match rhs_t with
     | TPair (t1, t2) ->
       let base =
         if String.for_all (fun c -> (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c = '_') rhs_s
         then rhs_s
         else begin
           let tmp = fresh_tmp env in
           emit_line env indent (Printf.sprintf "const %s %s = %s;" (ctype_name rhs_t) tmp rhs_s);
           tmp
         end
       in
       let env1 = bind_pattern env indent p1 (base ^ ".fst") t1 in
       bind_pattern env1 indent p2 (base ^ ".snd") t2
     | _ -> failwith "tuple pattern on non-pair type")
  | _ -> failwith "unsupported pattern in let binding"

and lower_call (env : env) (indent : int) (fname : string) (args : expression list) : string * ctype =
  let eval2 a b =
    let (sa, _) = lower_expr env indent a in
    let (sb, _) = lower_expr env indent b in
    (sa, sb)
  in
  match fname, args with
  (* Unary ops *)
  | "~-", [a] -> let (s, _) = lower_expr env indent a in (Printf.sprintf "(-(%s))" s, TInt)
  | "abs", [a] -> let (s, _) = lower_expr env indent a in (Printf.sprintf "ptlf_ext_abs(%s)" s, TInt)
  | "negb", [a] -> let (s, _) = lower_expr env indent a in (Printf.sprintf "(!(%s))" s, TBool)
  | "Stdlib.Int.succ", [a] -> let (s, _) = lower_expr env indent a in (Printf.sprintf "(%s + INT32_C(1))" s, TInt)

  (* Binary integer arithmetic *)
  | "+", [a; b] -> let (sa, sb) = eval2 a b in (Printf.sprintf "(%s + %s)" sa sb, TInt)
  | "-", [a; b] -> let (sa, sb) = eval2 a b in (Printf.sprintf "(%s - %s)" sa sb, TInt)
  | "*", [a; b] -> let (sa, sb) = eval2 a b in (Printf.sprintf "(%s * %s)" sa sb, TInt)
  | "Z.div", [a; b] -> let (sa, sb) = eval2 a b in (Printf.sprintf "ptlf_ext_zdiv(%s, %s)" sa sb, TInt)
  | "Z.modulo", [a; b] -> let (sa, sb) = eval2 a b in (Printf.sprintf "ptlf_ext_zmod(%s, %s)" sa sb, TInt)
  | "Z.pow", [a; b] -> let (sa, sb) = eval2 a b in (Printf.sprintf "ptlf_ext_zpow(%s, %s)" sa sb, TInt)
  | "min", [a; b] -> let (sa, sb) = eval2 a b in (Printf.sprintf "ptlf_ext_min(%s, %s)" sa sb, TInt)
  | "max", [a; b] -> let (sa, sb) = eval2 a b in (Printf.sprintf "ptlf_ext_max(%s, %s)" sa sb, TInt)

  (* Bitwise ops *)
  | "land", [a; b] -> let (sa, sb) = eval2 a b in (Printf.sprintf "(%s & %s)" sa sb, TInt)
  | "lor", [a; b] -> let (sa, sb) = eval2 a b in (Printf.sprintf "(%s | %s)" sa sb, TInt)
  | "lxor", [a; b] -> let (sa, sb) = eval2 a b in (Printf.sprintf "(%s ^ %s)" sa sb, TInt)
  | "asr", [a; b] -> let (sa, sb) = eval2 a b in (Printf.sprintf "ptlf_ext_asr(%s, %s)" sa sb, TInt)
  | "lsl", [a; b] -> let (sa, sb) = eval2 a b in (Printf.sprintf "ptlf_ext_lsl(%s, %s)" sa sb, TInt)

  (* Comparisons & booleans *)
  | "=", [a; b] -> let (sa, sb) = eval2 a b in (Printf.sprintf "(%s == %s)" sa sb, TBool)
  | "<>", [a; b] -> let (sa, sb) = eval2 a b in (Printf.sprintf "(%s != %s)" sa sb, TBool)
  | "<", [a; b] -> let (sa, sb) = eval2 a b in (Printf.sprintf "(%s < %s)" sa sb, TBool)
  | "<=", [a; b] -> let (sa, sb) = eval2 a b in (Printf.sprintf "(%s <= %s)" sa sb, TBool)
  | ">", [a; b] -> let (sa, sb) = eval2 a b in (Printf.sprintf "(%s > %s)" sa sb, TBool)
  | ">=", [a; b] -> let (sa, sb) = eval2 a b in (Printf.sprintf "(%s >= %s)" sa sb, TBool)
  | "||", [a; b] -> let (sa, sb) = eval2 a b in (Printf.sprintf "(%s || %s)" sa sb, TBool)
  | "&&", [a; b] -> let (sa, sb) = eval2 a b in (Printf.sprintf "(%s && %s)" sa sb, TBool)

  (* Call to another extracted PTLF function *)
  | _ ->
    (match Hashtbl.find_opt env.sigs fname with
     | Some s ->
       if List.length s.args <> List.length args then
         failwith ("arity mismatch calling " ^ fname);
       let sargs = List.map (fun a -> fst (lower_expr env indent a)) args in
       (Printf.sprintf "%s(%s)" (c_func_name fname) (String.concat ", " sargs), s.ret)
     | None -> failwith ("unsupported function call: " ^ fname))

(* Lower a tail expression directly to return statement(s) for clean C99 *)
let rec lower_tail (env : env) (indent : int) (e : expression) : unit =
  match e.pexp_desc with
  | Pexp_let (Nonrecursive, [ vb ], body) ->
    let (rhs_s, rhs_t) = lower_expr env indent vb.pvb_expr in
    let env' = bind_pattern env indent vb.pvb_pat rhs_s rhs_t in
    lower_tail env' indent body
  | Pexp_ifthenelse (cond, e_then, Some e_else) ->
    let (cs, _) = lower_expr env indent cond in
    emit_line env indent (Printf.sprintf "if (%s) {" cs);
    lower_tail env (indent + 1) e_then;
    emit_line env indent "} else {";
    lower_tail env (indent + 1) e_else;
    emit_line env indent "}"
  | Pexp_apply (fn, [(Nolabel, fO); (Nolabel, fS); (Nolabel, scr)]) when is_nat_rec_lambda fn ->
    let (_, e0) = match extract_single_param fO with Some x -> x | None -> failwith "bad fO" in
    let (svar, es) = match extract_single_param fS with Some x -> x | None -> failwith "bad fS" in
    let (ss, _) = lower_expr env indent scr in
    emit_line env indent (Printf.sprintf "if (%s == INT32_C(0)) {" ss);
    lower_tail env (indent + 1) e0;
    emit_line env indent "} else {";
    let env_s = match svar with
      | Some vn ->
        let cvn = sanitize_ident vn in
        emit_line env (indent + 1) (Printf.sprintf "const int32_t %s = (%s - INT32_C(1));" cvn ss);
        { env with locals = (vn, TInt) :: env.locals }
      | None -> env
    in
    lower_tail env_s (indent + 1) es;
    emit_line env indent "}"
  | _ ->
    let (res, _) = lower_expr env indent e in
    emit_line env indent (Printf.sprintf "return %s;" res)

let extract_params (e : expression) : string list * expression =
  match e.pexp_desc with
  | Pexp_function (params, None, Pfunction_body body) ->
    let names = List.map (fun p ->
      match p.pparam_desc with
      | Pparam_val (Nolabel, None, { ppat_desc = Ppat_var { txt = n; _ }; _ }) -> n
      | _ -> failwith "unsupported function parameter pattern"
    ) params in
    (names, body)
  | _ -> ([], e)

let parse_mli (path : string) =
  let ic = open_in path in
  let lb = Lexing.from_channel ic in
  let items = Parse.interface lb in
  close_in ic;
  let records = Hashtbl.create 16 in
  let fields = Hashtbl.create 32 in
  let sigs = Hashtbl.create 64 in
  (* First pass: record type declarations *)
  List.iter (fun item ->
    match item.psig_desc with
    | Psig_type (_, tds) ->
      List.iter (fun td ->
        match td.ptype_kind with
        | Ptype_record lds ->
          let rname = td.ptype_name.txt in
          let flds = List.map (fun ld ->
            (ld.pld_name.txt, ctype_of_core_type records ld.pld_type)
          ) lds in
          let rdef = { rname; fields = flds } in
          Hashtbl.replace records rname rdef;
          List.iter (fun (fn, ft) -> Hashtbl.replace fields fn (rdef, ft)) flds
        | _ -> ()
      ) tds
    | _ -> ()
  ) items;
  (* Second pass: value signatures *)
  List.iter (fun item ->
    match item.psig_desc with
    | Psig_value vd ->
      let name = vd.pval_name.txt in
      if name <> "negb" then begin
        try
          let s = parse_sig_type records vd.pval_type in
          Hashtbl.replace sigs name s
        with Failure _ -> ()
      end
    | _ -> ()
  ) items;
  (sigs, records, fields)

let emit_header_preamble (oc : out_channel) =
  output_string oc
"/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. */
/* =====================================================================
 * ptlf_extracted.h -- Pure-integer C99 kernels extracted from Rocq.
 *
 * AUTO-GENERATED via: Rocq Extraction -> OCaml -> ocaml_to_c.ml -> C99.
 * DO NOT EDIT BY HAND. Regenerate with: sh docs/ptlf-spec/emit_ocaml_c.sh
 * ===================================================================== */
#ifndef PTLF_EXTRACTED_H
#define PTLF_EXTRACTED_H

#include <stdint.h>

typedef struct { int32_t fst; int32_t snd; } ptlf_ext_pair2_t;
typedef struct { ptlf_ext_pair2_t fst; int32_t snd; } ptlf_ext_pair3_t;
typedef struct { ptlf_ext_pair3_t fst; int32_t snd; } ptlf_ext_pair4_t;

static inline int32_t ptlf_ext_abs(int32_t a) {
  return a < 0 ? -a : a;
}

static inline int32_t ptlf_ext_min(int32_t a, int32_t b) {
  return a < b ? a : b;
}

static inline int32_t ptlf_ext_max(int32_t a, int32_t b) {
  return a > b ? a : b;
}

static inline int32_t ptlf_ext_z_to_nat(int32_t z) {
  return z <= 0 ? 0 : z;
}

/* Floor division matching Coq Z.div (returns 0 when b == 0). */
static inline int32_t ptlf_ext_zdiv(int32_t a, int32_t b) {
  if (b == 0) return 0;
  int32_t q = a / b;
  int32_t r = a % b;
  if (r != 0 && ((a < 0) != (b < 0))) q -= 1;
  return q;
}

/* Floor modulo matching Coq Z.modulo (returns 0 when b == 0). */
static inline int32_t ptlf_ext_zmod(int32_t a, int32_t b) {
  if (b == 0) return 0;
  int32_t r = a % b;
  if (r != 0 && ((r < 0) != (b < 0))) r += b;
  return r;
}

/* Integer power matching Coq Z.pow (returns 0 when e < 0). */
static inline int32_t ptlf_ext_zpow(int32_t b, int32_t e) {
  if (e < 0) return 0;
  int32_t acc = 1;
  int32_t x = b;
  uint32_t n = (uint32_t)e;
  while (n != 0) {
    if (n & 1u) acc *= x;
    x *= x;
    n >>= 1u;
  }
  return acc;
}

/* Arithmetic right shift matching Coq Z.shiftr (UB-free in C99). */
static inline int32_t ptlf_ext_asr(int32_t a, int32_t n) {
  if (n <= 0) return a;
  if (n >= 31) return a < 0 ? -1 : 0;
  uint32_t s = (uint32_t)n;
  return a >= 0 ? (int32_t)((uint32_t)a >> s)
                : (int32_t)(~((~(uint32_t)a) >> s));
}

static inline int32_t ptlf_ext_lsl(int32_t a, int32_t n) {
  if (n <= 0) return a;
  if (n >= 32) return 0;
  return (int32_t)((uint32_t)a << (uint32_t)n);
}

static inline int ptlf_ext_testbit(int32_t a, int32_t n) {
  if (n < 0) return 0;
  return (ptlf_ext_asr(a, n) & 1) != 0;
}

"

let () =
  if Array.length Sys.argv <> 4 then begin
    Printf.eprintf "Usage: %s <input.mli> <input.ml> <output.h>\n" Sys.argv.(0);
    exit 2
  end;
  let mli_path = Sys.argv.(1) in
  let ml_path  = Sys.argv.(2) in
  let out_path = Sys.argv.(3) in

  let (sigs, records, fields) = parse_mli mli_path in
  let consts = Hashtbl.create 16 in
  Hashtbl.iter (fun k s -> if s.args = [] then Hashtbl.replace consts k ()) sigs;

  let ic = open_in ml_path in
  let lb = Lexing.from_channel ic in
  let items = Parse.implementation lb in
  close_in ic;

  let oc = open_out out_path in
  emit_header_preamble oc;

  let emitted = ref 0 in
  List.iter (fun item ->
    match item.pstr_desc with
    | Pstr_module _ -> ()
    | Pstr_type (_, tds) ->
      List.iter (fun td ->
        match td.ptype_kind with
        | Ptype_record _ ->
          let rname = td.ptype_name.txt in
          (match Hashtbl.find_opt records rname with
           | Some rdef ->
             let fstr = String.concat " " (List.map (fun (fn, ft) ->
               Printf.sprintf "%s %s;" (ctype_name ft) (sanitize_ident fn)
             ) rdef.fields) in
             Printf.fprintf oc "typedef struct { %s } %s;\n\n" fstr (c_record_name rname)
           | None -> ())
        | _ -> ()
      ) tds
    | Pstr_value ((Nonrecursive | Recursive), [ vb ]) ->
      (match vb.pvb_pat.ppat_desc with
       | Ppat_var { txt = name; _ } ->
         if name = "negb" then ()
         else begin
           match Hashtbl.find_opt sigs name with
           | None ->
             failwith ("top-level binding missing from .mli: " ^ name)
           | Some s ->
             let (pnames, body) = extract_params vb.pvb_expr in
             if List.length pnames <> List.length s.args then
               failwith ("param count mismatch for " ^ name);
             let locals = List.combine pnames s.args in
             let params_c =
               if locals = [] then "void"
               else String.concat ", " (List.map (fun (n, t) ->
                 Printf.sprintf "%s %s" (ctype_name t) (sanitize_ident n)
               ) locals)
             in
             let buf = Buffer.create 256 in
             let env = { sigs; records; fields; locals; consts; buf; tmp_id = ref 0 } in
             lower_tail env 1 body;
             Printf.fprintf oc "static inline %s %s(%s) {\n%s}\n\n"
               (ctype_name s.ret) (c_func_name name) params_c (Buffer.contents buf);
             incr emitted
         end
       | _ -> failwith "unsupported top-level let pattern")
    | _ -> ()
  ) items;

  output_string oc "#endif /* PTLF_EXTRACTED_H */\n";
  close_out oc;
  Printf.printf "ocaml_to_c: emitted %d proved functions/constants to %s\n" !emitted out_path
