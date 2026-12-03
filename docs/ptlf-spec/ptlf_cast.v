(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_cast.v -- Typed pure-integer C-AST, decidable purity checkers,   *)
(*                executable Rocq semantics, and deterministic C printer.*)
(* ===================================================================== *)

From Stdlib Require Import List ZArith Bool String Ascii.
Import ListNotations.

Open Scope string_scope.
Open Scope Z_scope.

(* --------------------------------------------------------------------- *)
(* 1. Typed C-AST                                                        *)
(* --------------------------------------------------------------------- *)

Inductive ctype : Type :=
  | CT_Void
  | CT_Int
  | CT_Size
  | CT_U8
  | CT_I8
  | CT_U16
  | CT_I16
  | CT_U32
  | CT_I32
  | CT_UIntPtr
  | CT_I64                          (* ggml tensor ne[] interop only *)
  | CT_Vec512
  | CT_Vec256
  | CT_Vec128_U16
  | CT_Vec128_I16
  | CT_Mask16
  | CT_Struct (name : string)
  | CT_Named (name : string)
  | CT_Ptr (is_const : bool) (elem : ctype)
  | CT_F32_Boundary                 (* quarantined API boundary only *)
  | CT_F64_Boundary.                (* quarantined API boundary only *)

Inductive cunop : Type :=
  | CU_Neg | CU_Not | CU_BitNot | CU_Deref | CU_Addr | CU_PreInc | CU_PreDec.

Inductive cbinop : Type :=
  | CB_Add | CB_Sub | CB_Mul | CB_Div | CB_Mod
  | CB_Shl | CB_Shr | CB_And | CB_Or | CB_Xor
  | CB_LAnd | CB_LOr
  | CB_Eq | CB_Ne | CB_Lt | CB_Le | CB_Gt | CB_Ge.

Inductive cassop : Type :=
  | CA_Eq | CA_Add | CA_Sub | CA_Mul | CA_And | CA_Or | CA_Xor | CA_Shl | CA_Shr.

Inductive cfield : Type :=
  | CF_Field (ty : ctype) (name : string) (arr_len : option nat).

Inductive cexpr : Type :=
  | CE_Var (name : string)
  | CE_Int (z : Z)
  | CE_UInt (z : Z)
  | CE_Str (s : string)
  | CE_Un (op : cunop) (e : cexpr)
  | CE_Bin (op : cbinop) (a b : cexpr)
  | CE_Tern (c t f : cexpr)
  | CE_Cast (ty : ctype) (e : cexpr)
  | CE_Call (fn : string) (args : list cexpr)
  | CE_Idx (arr idx : cexpr)
  | CE_Field (s : cexpr) (field : string)
  | CE_Arrow (p : cexpr) (field : string)
  | CE_Sizeof (ty : ctype)
  | CE_SizeofE (e : cexpr)
  | CE_InitList (elems : list cexpr)
  | CE_Post (is_inc : bool) (e : cexpr).

Inductive cstmt : Type :=
  | CS_Skip
  | CS_Decl (is_const is_static : bool) (ty : ctype) (name : string) (init : option cexpr)
  | CS_DeclArr (is_const is_static : bool) (ty : ctype) (name : string) (dims : list nat) (init : option (list cexpr))
  | CS_SharedArr (ty : ctype) (name : string) (dims : list nat)
  | CS_TypedefStruct (name : string) (fields : list cfield)
  | CS_Assign (lhs : cexpr) (op : cassop) (rhs : cexpr)
  | CS_Expr (e : cexpr)
  | CS_Return (e : option cexpr)
  | CS_If (cond : cexpr) (thn els : list cstmt)
  | CS_While (cond : cexpr) (body : list cstmt)
  | CS_For (init_s : cstmt) (cond : cexpr) (step_s : cstmt) (body : list cstmt)
  | CS_Break
  | CS_Continue
  | CS_Block (body : list cstmt)
  | CS_Pragma (p : string)
  | CS_IfDef (cond : string) (thn els : list cstmt)
  | CS_Comment (c : string).

Inductive cdecl : Type :=
  | CD_PragmaOnce
  | CD_Include (is_sys : bool) (path : string)
  | CD_Define (name : string) (val : cexpr)
  | CD_DefineEmpty (name : string)
  | CD_TypedefStruct (name : string) (fields : list cfield)
  | CD_TypedefStructTag (tag name : string) (fields : list cfield)
  | CD_TypedefEnum (name : string) (items : list (string * option Z))
  | CD_StaticInlineFn (ret : ctype) (name : string) (params : list (ctype * string)) (body : list cstmt)
  | CD_DeviceInlineFn (ret : ctype) (name : string) (params : list (ctype * string)) (body : list cstmt)
  | CD_GlobalFn (name : string) (params : list (ctype * string)) (body : list cstmt)
  | CD_IfDef (cond : string) (thn els : list cdecl)
  | CD_Comment (c : string).

(* --------------------------------------------------------------------- *)
(* 2. Decidable Purity Checkers (No Float / No Int64 by Construction)    *)
(* --------------------------------------------------------------------- *)

Fixpoint ctype_no_float (t : ctype) : bool :=
  match t with
  | CT_F32_Boundary | CT_F64_Boundary => false
  | CT_Ptr _ e => ctype_no_float e
  | _ => true
  end.

Fixpoint ctype_pure_int (t : ctype) : bool :=
  match t with
  | CT_F32_Boundary | CT_F64_Boundary | CT_I64 => false
  | CT_Ptr _ e => ctype_pure_int e
  | _ => true
  end.

Fixpoint cexpr_check (ft : ctype -> bool) (e : cexpr) : bool :=
  match e with
  | CE_Var _ | CE_Int _ | CE_UInt _ | CE_Str _ => true
  | CE_Un _ a => cexpr_check ft a
  | CE_Bin _ a b => andb (cexpr_check ft a) (cexpr_check ft b)
  | CE_Tern c t f => andb (cexpr_check ft c) (andb (cexpr_check ft t) (cexpr_check ft f))
  | CE_Cast ty a => andb (ft ty) (cexpr_check ft a)
  | CE_Call _ args => forallb (cexpr_check ft) args
  | CE_Idx a i => andb (cexpr_check ft a) (cexpr_check ft i)
  | CE_Field a _ | CE_Arrow a _ => cexpr_check ft a
  | CE_Sizeof ty => ft ty
  | CE_SizeofE a => cexpr_check ft a
  | CE_InitList es => forallb (cexpr_check ft) es
  | CE_Post _ a => cexpr_check ft a
  end.

Definition cfield_check (ft : ctype -> bool) (f : cfield) : bool :=
  match f with CF_Field ty _ _ => ft ty end.

Fixpoint cstmt_check (ft : ctype -> bool) (s : cstmt) : bool :=
  match s with
  | CS_Skip | CS_Break | CS_Continue | CS_Pragma _ | CS_Comment _ => true
  | CS_Decl _ _ ty _ o =>
      andb (ft ty) (match o with Some e => cexpr_check ft e | None => true end)
  | CS_DeclArr _ _ ty _ _ o =>
      andb (ft ty) (match o with Some es => forallb (cexpr_check ft) es | None => true end)
  | CS_SharedArr ty _ _ => ft ty
  | CS_TypedefStruct _ fs => forallb (cfield_check ft) fs
  | CS_Assign l _ r => andb (cexpr_check ft l) (cexpr_check ft r)
  | CS_Expr e => cexpr_check ft e
  | CS_Return o => match o with Some e => cexpr_check ft e | None => true end
  | CS_If c t f => andb (cexpr_check ft c) (andb (forallb (cstmt_check ft) t) (forallb (cstmt_check ft) f))
  | CS_While c b => andb (cexpr_check ft c) (forallb (cstmt_check ft) b)
  | CS_For i c st b =>
      andb (cstmt_check ft i) (andb (cexpr_check ft c) (andb (cstmt_check ft st) (forallb (cstmt_check ft) b)))
  | CS_Block b => forallb (cstmt_check ft) b
  | CS_IfDef _ t f => andb (forallb (cstmt_check ft) t) (forallb (cstmt_check ft) f)
  end.

Fixpoint cdecl_check (ft : ctype -> bool) (d : cdecl) : bool :=
  match d with
  | CD_PragmaOnce | CD_Include _ _ | CD_DefineEmpty _ | CD_Comment _ | CD_TypedefEnum _ _ => true
  | CD_Define _ e => cexpr_check ft e
  | CD_TypedefStruct _ fs | CD_TypedefStructTag _ _ fs => forallb (cfield_check ft) fs
  | CD_StaticInlineFn ret _ params body | CD_DeviceInlineFn ret _ params body =>
      andb (ft ret) (andb (forallb (fun p => ft (fst p)) params) (forallb (cstmt_check ft) body))
  | CD_GlobalFn _ params body =>
      andb (forallb (fun p => ft (fst p)) params) (forallb (cstmt_check ft) body)
  | CD_IfDef _ t f => andb (forallb (cdecl_check ft) t) (forallb (cdecl_check ft) f)
  end.

Definition decls_no_float (ds : list cdecl) : bool :=
  forallb (cdecl_check ctype_no_float) ds.

Definition decls_pure_int (ds : list cdecl) : bool :=
  forallb (cdecl_check ctype_pure_int) ds.

(* Pure-int implies no-float *)
Lemma ctype_pure_int_no_float : forall t, ctype_pure_int t = true -> ctype_no_float t = true.
Proof.
  induction t; simpl; intro H; try reflexivity; try discriminate.
  apply IHt. exact H.
Qed.

(* --------------------------------------------------------------------- *)
(* 3. Executable Rocq Semantics for Pure-Integer Expressions & Stmts     *)
(* --------------------------------------------------------------------- *)

Definition cenv := string -> Z.

Definition env_upd (env : cenv) (x : string) (v : Z) : cenv :=
  fun y => if String.eqb x y then v else env y.

Definition z_of_bool (b : bool) : Z := if b then 1 else 0.

Definition eval_cast_z (ty : ctype) (v : Z) : Z :=
  match ty with
  | CT_U8  => v mod 256
  | CT_U16 => v mod 65536
  | CT_U32 => v mod 4294967296
  | CT_I8  => let m := v mod 256 in if m >=? 128 then m - 256 else m
  | CT_I16 => let m := v mod 65536 in if m >=? 32768 then m - 65536 else m
  | CT_I32 | CT_Int => let m := v mod 4294967296 in if m >=? 2147483648 then m - 4294967296 else m
  | _ => v
  end.

Definition eval_binop_z (op : cbinop) (a b : Z) : Z :=
  match op with
  | CB_Add  => a + b
  | CB_Sub  => a - b
  | CB_Mul  => a * b
  | CB_Div  => Z.quot a b
  | CB_Mod  => Z.rem a b
  | CB_Shl  => Z.shiftl a b
  | CB_Shr  => Z.shiftr a b
  | CB_And  => Z.land a b
  | CB_Or   => Z.lor a b
  | CB_Xor  => Z.lxor a b
  | CB_LAnd => z_of_bool (andb (negb (a =? 0)) (negb (b =? 0)))
  | CB_LOr  => z_of_bool (orb  (negb (a =? 0)) (negb (b =? 0)))
  | CB_Eq   => z_of_bool (a =? b)
  | CB_Ne   => z_of_bool (negb (a =? b))
  | CB_Lt   => z_of_bool (a <? b)
  | CB_Le   => z_of_bool (a <=? b)
  | CB_Gt   => z_of_bool (b <? a)
  | CB_Ge   => z_of_bool (b <=? a)
  end.

Definition eval_assop_z (op : cassop) (old v : Z) : Z :=
  match op with
  | CA_Eq  => v
  | CA_Add => old + v
  | CA_Sub => old - v
  | CA_Mul => old * v
  | CA_And => Z.land old v
  | CA_Or  => Z.lor old v
  | CA_Xor => Z.lxor old v
  | CA_Shl => Z.shiftl old v
  | CA_Shr => Z.shiftr old v
  end.

Definition cfun_env := string -> list Z -> Z.

Fixpoint ceval_expr (fenv : cfun_env) (env : cenv) (e : cexpr) : Z :=
  match e with
  | CE_Var x => env x
  | CE_Int z => z
  | CE_UInt z => z
  | CE_Str _ => 0
  | CE_Un op a =>
      let va := ceval_expr fenv env a in
      match op with
      | CU_Neg => - va
      | CU_Not => z_of_bool (va =? 0)
      | CU_BitNot => Z.lnot va
      | CU_PreInc => va + 1
      | CU_PreDec => va - 1
      | CU_Deref | CU_Addr => va
      end
  | CE_Bin op a b => eval_binop_z op (ceval_expr fenv env a) (ceval_expr fenv env b)
  | CE_Tern c t f =>
      if (ceval_expr fenv env c =? 0) then ceval_expr fenv env f else ceval_expr fenv env t
  | CE_Cast ty a => eval_cast_z ty (ceval_expr fenv env a)
  | CE_Call fn args => fenv fn (map (ceval_expr fenv env) args)
  | CE_Post _ a => ceval_expr fenv env a
  | CE_Idx _ _ | CE_Field _ _ | CE_Arrow _ _ | CE_Sizeof _ | CE_SizeofE _ | CE_InitList _ => 0
  end.

Inductive cres : Type :=
  | CR_Next (env : cenv)
  | CR_Ret (v : Z).

Fixpoint ceval_stmts (fuel : nat) (fenv : cfun_env) (env : cenv) (ss : list cstmt) : cres :=
  match fuel with
  | O => CR_Next env
  | S fuel' =>
      match ss with
      | [] => CR_Next env
      | s :: rest =>
          let r :=
            match s with
            | CS_Skip | CS_Break | CS_Continue | CS_Pragma _ | CS_Comment _ => CR_Next env
            | CS_Decl _ _ ty x o =>
                let v := match o with Some e => eval_cast_z ty (ceval_expr fenv env e) | None => 0 end in
                CR_Next (env_upd env x v)
            | CS_DeclArr _ _ _ _ _ _ | CS_SharedArr _ _ _ | CS_TypedefStruct _ _ => CR_Next env
            | CS_Assign (CE_Var x) op rhs =>
                let v := eval_assop_z op (env x) (ceval_expr fenv env rhs) in
                CR_Next (env_upd env x v)
            | CS_Assign _ _ _ => CR_Next env
            | CS_Expr _ => CR_Next env
            | CS_Return o =>
                CR_Ret (match o with Some e => ceval_expr fenv env e | None => 0 end)
            | CS_If c thn els =>
                if (ceval_expr fenv env c =? 0)
                then ceval_stmts fuel' fenv env els
                else ceval_stmts fuel' fenv env thn
            | CS_Block b => ceval_stmts fuel' fenv env b
            | CS_While c b =>
                if (ceval_expr fenv env c =? 0) then CR_Next env
                else
                  match ceval_stmts fuel' fenv env b with
                  | CR_Ret v => CR_Ret v
                  | CR_Next env' => ceval_stmts fuel' fenv env' [CS_While c b]
                  end
            | CS_For init_s c step_s b =>
                match ceval_stmts fuel' fenv env [init_s] with
                | CR_Ret v => CR_Ret v
                | CR_Next env1 => ceval_stmts fuel' fenv env1 [CS_While c (b ++ [step_s])]
                end
            | CS_IfDef _ thn _ => ceval_stmts fuel' fenv env thn
            end
          in
          match r with
          | CR_Ret v => CR_Ret v
          | CR_Next env' => ceval_stmts fuel' fenv env' rest
          end
      end
  end.

Definition ceval_fn (fuel : nat) (fenv : cfun_env) (ret : ctype) (body : list cstmt) (env : cenv) : Z :=
  match ceval_stmts fuel fenv env body with
  | CR_Ret v => eval_cast_z ret v
  | CR_Next _ => 0
  end.

(* --------------------------------------------------------------------- *)
(* 4. Deterministic C Printer (AST -> C Header Source)                   *)
(* --------------------------------------------------------------------- *)

Definition cnl : string := String (ascii_of_nat 10) EmptyString.

Definition cdigit (d : Z) : ascii := ascii_of_nat (48 + Z.to_nat d).

Fixpoint cupos_str (fuel : nat) (z : Z) (acc : string) : string :=
  match fuel with
  | O => acc
  | S fuel' =>
      let acc' := String (cdigit (z mod 10)) acc in
      if z / 10 =? 0 then acc' else cupos_str fuel' (z / 10) acc'
  end.

Definition czstr (z : Z) : string :=
  if z <? 0 then String.append "-" (cupos_str 20 (- z) "")
  else cupos_str 20 z "".

Fixpoint cindent (n : nat) : string :=
  match n with
  | O => ""
  | S n' => String.append "    " (cindent n')
  end.

Fixpoint print_ctype (t : ctype) : string :=
  match t with
  | CT_Void => "void"
  | CT_Int => "int"
  | CT_Size => "size_t"
  | CT_U8 => "uint8_t"
  | CT_I8 => "int8_t"
  | CT_U16 => "uint16_t"
  | CT_I16 => "int16_t"
  | CT_U32 => "uint32_t"
  | CT_I32 => "int32_t"
  | CT_UIntPtr => "uintptr_t"
  | CT_I64 => "int64_t"
  | CT_Vec512 => "__m512i"
  | CT_Vec256 => "__m256i"
  | CT_Vec128_U16 => "uint16x8_t"
  | CT_Vec128_I16 => "int16x8_t"
  | CT_Mask16 => "__mmask16"
  | CT_Struct s => String.append "struct " s
  | CT_Named s => s
  | CT_Ptr true e => String.concat "" ["const "; print_ctype e; " *"]
  | CT_Ptr false e => String.concat "" [print_ctype e; " *"]
  | CT_F32_Boundary => "float"
  | CT_F64_Boundary => "double"
  end.

Definition print_unop (op : cunop) : string :=
  match op with
  | CU_Neg => "-" | CU_Not => "!" | CU_BitNot => "~"
  | CU_Deref => "*" | CU_Addr => "&" | CU_PreInc => "++" | CU_PreDec => "--"
  end.

Definition print_binop (op : cbinop) : string :=
  match op with
  | CB_Add => " + " | CB_Sub => " - " | CB_Mul => " * " | CB_Div => " / " | CB_Mod => " % "
  | CB_Shl => " << " | CB_Shr => " >> " | CB_And => " & " | CB_Or => " | " | CB_Xor => " ^ "
  | CB_LAnd => " && " | CB_LOr => " || "
  | CB_Eq => " == " | CB_Ne => " != " | CB_Lt => " < " | CB_Le => " <= " | CB_Gt => " > " | CB_Ge => " >= "
  end.

Definition print_assop (op : cassop) : string :=
  match op with
  | CA_Eq => " = " | CA_Add => " += " | CA_Sub => " -= " | CA_Mul => " *= "
  | CA_And => " &= " | CA_Or => " |= " | CA_Xor => " ^= " | CA_Shl => " <<= " | CA_Shr => " >>= "
  end.

Fixpoint print_cexpr (e : cexpr) : string :=
  match e with
  | CE_Var x => x
  | CE_Int z => czstr z
  | CE_UInt z => String.append (czstr z) "u"
  | CE_Str s => String.concat "" [""""; s; """"]
  | CE_Un op a => String.concat "" ["("; print_unop op; print_cexpr a; ")"]
  | CE_Bin op a b => String.concat "" ["("; print_cexpr a; print_binop op; print_cexpr b; ")"]
  | CE_Tern c t f => String.concat "" ["("; print_cexpr c; " ? "; print_cexpr t; " : "; print_cexpr f; ")"]
  | CE_Cast ty a => String.concat "" ["(("; print_ctype ty; ")("; print_cexpr a; "))"]
  | CE_Call fn args => String.concat "" [fn; "("; String.concat ", " (map print_cexpr args); ")"]
  | CE_Idx a i => String.concat "" [print_cexpr a; "["; print_cexpr i; "]"]
  | CE_Field a f => String.concat "" [print_cexpr a; "."; f]
  | CE_Arrow a f => String.concat "" [print_cexpr a; "->"; f]
  | CE_Sizeof ty => String.concat "" ["sizeof("; print_ctype ty; ")"]
  | CE_SizeofE a => String.concat "" ["sizeof("; print_cexpr a; ")"]
  | CE_InitList es => String.concat "" ["{"; String.concat ", " (map print_cexpr es); "}"]
  | CE_Post is_inc a => String.concat "" ["("; print_cexpr a; if is_inc then "++" else "--"; ")"]
  end.

Definition print_cfield (f : cfield) : string :=
  match f with
  | CF_Field ty name None =>
      String.concat "" ["    "; print_ctype ty; " "; name; ";"; cnl]
  | CF_Field ty name (Some n) =>
      String.concat "" ["    "; print_ctype ty; " "; name; "["; czstr (Z.of_nat n); "];"; cnl]
  end.

Definition print_dims (ds : list nat) : string :=
  String.concat "" (map (fun d => String.concat "" ["["; czstr (Z.of_nat d); "]"]) ds).

Definition print_inline_stmt (s : cstmt) : string :=
  match s with
  | CS_Skip => ""
  | CS_Decl is_const _ ty name o =>
      let cp := if is_const then "const " else "" in
      match o with
      | Some e => String.concat "" [cp; print_ctype ty; " "; name; " = "; print_cexpr e]
      | None   => String.concat "" [cp; print_ctype ty; " "; name]
      end
  | CS_Assign l op r => String.concat "" [print_cexpr l; print_assop op; print_cexpr r]
  | CS_Expr e => print_cexpr e
  | _ => ""
  end.

Fixpoint print_cstmt (ind : nat) (s : cstmt) : string :=
  let pad := cindent ind in
  match s with
  | CS_Skip => ""
  | CS_Comment c => String.concat "" [pad; "// "; c; cnl]
  | CS_Pragma p => String.concat "" ["#pragma "; p; cnl]
  | CS_Decl is_const is_static ty name o =>
      let sp := if is_static then "static " else "" in
      let cp := if is_const then "const " else "" in
      match o with
      | Some e => String.concat "" [pad; sp; cp; print_ctype ty; " "; name; " = "; print_cexpr e; ";"; cnl]
      | None   => String.concat "" [pad; sp; cp; print_ctype ty; " "; name; ";"; cnl]
      end
  | CS_DeclArr is_const is_static ty name dims o =>
      let sp := if is_static then "static " else "" in
      let cp := if is_const then "const " else "" in
      match o with
      | Some es =>
          String.concat "" [pad; sp; cp; print_ctype ty; " "; name; print_dims dims;
                            " = {"; String.concat ", " (map print_cexpr es); "};"; cnl]
      | None =>
          String.concat "" [pad; sp; cp; print_ctype ty; " "; name; print_dims dims; ";"; cnl]
      end
  | CS_SharedArr ty name dims =>
      String.concat "" [pad; "__shared__ "; print_ctype ty; " "; name; print_dims dims; ";"; cnl]
  | CS_TypedefStruct name fs =>
      String.concat "" [pad; "typedef struct {"; cnl; String.concat "" (map print_cfield fs); pad; "} "; name; ";"; cnl]
  | CS_Assign l op r =>
      String.concat "" [pad; print_cexpr l; print_assop op; print_cexpr r; ";"; cnl]
  | CS_Expr e =>
      String.concat "" [pad; print_cexpr e; ";"; cnl]
  | CS_Return o =>
      match o with
      | Some e => String.concat "" [pad; "return "; print_cexpr e; ";"; cnl]
      | None   => String.concat "" [pad; "return;"; cnl]
      end
  | CS_Break => String.concat "" [pad; "break;"; cnl]
  | CS_Continue => String.concat "" [pad; "continue;"; cnl]
  | CS_Block b =>
      String.concat "" [pad; "{"; cnl; String.concat "" (map (print_cstmt (S ind)) b); pad; "}"; cnl]
  | CS_If c t f =>
      let tb := String.concat "" (map (print_cstmt (S ind)) t) in
      match f with
      | [] => String.concat "" [pad; "if ("; print_cexpr c; ") {"; cnl; tb; pad; "}"; cnl]
      | _  =>
          let fb := String.concat "" (map (print_cstmt (S ind)) f) in
          String.concat "" [pad; "if ("; print_cexpr c; ") {"; cnl; tb; pad; "} else {"; cnl; fb; pad; "}"; cnl]
      end
  | CS_While c b =>
      String.concat "" [pad; "while ("; print_cexpr c; ") {"; cnl;
                        String.concat "" (map (print_cstmt (S ind)) b); pad; "}"; cnl]
  | CS_For init_s c step_s b =>
      String.concat "" [pad; "for ("; print_inline_stmt init_s; "; "; print_cexpr c; "; "; print_inline_stmt step_s; ") {"; cnl;
                        String.concat "" (map (print_cstmt (S ind)) b); pad; "}"; cnl]
  | CS_IfDef cond t f =>
      let tb := String.concat "" (map (print_cstmt ind) t) in
      match f with
      | [] => String.concat "" ["#if "; cond; cnl; tb; "#endif"; cnl]
      | _  =>
          let fb := String.concat "" (map (print_cstmt ind) f) in
          String.concat "" ["#if "; cond; cnl; tb; "#else"; cnl; fb; "#endif"; cnl]
      end
  end.

Definition print_param (p : ctype * string) : string :=
  String.concat "" [print_ctype (fst p); " "; snd p].

Definition print_enum_item (it : string * option Z) : string :=
  match it with
  | (k, Some v) => String.concat "" ["    "; k; " = "; czstr v; ","; cnl]
  | (k, None)   => String.concat "" ["    "; k; ","; cnl]
  end.

Fixpoint print_cdecl (d : cdecl) : string :=
  match d with
  | CD_PragmaOnce => String.append "#pragma once" cnl
  | CD_Comment c => String.concat "" ["// "; c; cnl]
  | CD_Include true p => String.concat "" ["#include <"; p; ">"; cnl]
  | CD_Include false p => String.concat "" ["#include """; p; """"; cnl]
  | CD_Define name val => String.concat "" ["#define "; name; " "; print_cexpr val; cnl]
  | CD_DefineEmpty name => String.concat "" ["#define "; name; cnl]
  | CD_TypedefStruct name fs =>
      String.concat "" ["typedef struct {"; cnl; String.concat "" (map print_cfield fs); "} "; name; ";"; cnl]
  | CD_TypedefStructTag tag name fs =>
      String.concat "" ["typedef struct "; tag; " {"; cnl; String.concat "" (map print_cfield fs); "} "; name; ";"; cnl]
  | CD_TypedefEnum name items =>
      String.concat "" ["typedef enum {"; cnl; String.concat "" (map print_enum_item items); "} "; name; ";"; cnl]
  | CD_StaticInlineFn ret name params body =>
      let ps := match params with [] => "void" | _ => String.concat ", " (map print_param params) end in
      String.concat "" ["static inline "; print_ctype ret; " "; name; "("; ps; ") {"; cnl;
                        String.concat "" (map (print_cstmt 1) body); "}"; cnl]
  | CD_DeviceInlineFn ret name params body =>
      let ps := match params with [] => "void" | _ => String.concat ", " (map print_param params) end in
      String.concat "" ["__device__ __forceinline__ "; print_ctype ret; " "; name; "("; ps; ") {"; cnl;
                        String.concat "" (map (print_cstmt 1) body); "}"; cnl]
  | CD_GlobalFn name params body =>
      let ps := match params with [] => "void" | _ => String.concat ", " (map print_param params) end in
      String.concat "" ["__global__ void "; name; "("; ps; ") {"; cnl;
                        String.concat "" (map (print_cstmt 1) body); "}"; cnl]
  | CD_IfDef cond t f =>
      let tb := String.concat "" (map print_cdecl t) in
      match f with
      | [] => String.concat "" ["#if "; cond; cnl; tb; "#endif"; cnl]
      | _  =>
          let fb := String.concat "" (map print_cdecl f) in
          String.concat "" ["#if "; cond; cnl; tb; "#else"; cnl; fb; "#endif"; cnl]
      end
  end.

Definition print_header (ds : list cdecl) : string :=
  String.concat "" (map print_cdecl ds).
