(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_ccuda.v -- Typed pure-integer CUDA C-AST for PTLF16 device       *)
(*                 primitives and kernels, purity proofs, and emitter.   *)
(*                                                                       *)
(* Outputs (via @@FILE markers):                                         *)
(*   ptlf_cuda.cuh -- standalone pure-integer CUDA PTLF16 header         *)
(* ===================================================================== *)

From Stdlib Require Import List ZArith Bool String Ascii.
From PTLF Require Import ptlf_cast ptlf_cuda_proofs.
From Ltac2 Require Import Ltac2.
Import ListNotations.

Open Scope string_scope.
Open Scope Z_scope.

(* --------------------------------------------------------------------- *)
(* 1. Local AST Shorthands                                               *)
(* --------------------------------------------------------------------- *)

Local Definition cv := CE_Var.
Local Definition ci := CE_Int.
Local Definition cu := CE_UInt.
Local Definition cadd a b := CE_Bin CB_Add a b.
Local Definition csub a b := CE_Bin CB_Sub a b.
Local Definition cmul a b := CE_Bin CB_Mul a b.
Local Definition cdiv a b := CE_Bin CB_Div a b.
Local Definition cmod a b := CE_Bin CB_Mod a b.
Local Definition cshl a b := CE_Bin CB_Shl a b.
Local Definition cshr a b := CE_Bin CB_Shr a b.
Local Definition cand a b := CE_Bin CB_And a b.
Local Definition cor  a b := CE_Bin CB_Or  a b.
Local Definition cxor a b := CE_Bin CB_Xor a b.
Local Definition cland a b := CE_Bin CB_LAnd a b.
Local Definition clor  a b := CE_Bin CB_LOr  a b.
Local Definition ceq  a b := CE_Bin CB_Eq  a b.
Local Definition cne  a b := CE_Bin CB_Ne  a b.
Local Definition clt  a b := CE_Bin CB_Lt  a b.
Local Definition cle  a b := CE_Bin CB_Le  a b.
Local Definition cgt  a b := CE_Bin CB_Gt  a b.
Local Definition cge  a b := CE_Bin CB_Ge  a b.
Local Definition cneg a := CE_Un CU_Neg a.
Local Definition cnot a := CE_Un CU_Not a.
Local Definition cderef a := CE_Un CU_Deref a.
Local Definition caddr a := CE_Un CU_Addr a.
Local Definition cpreinc a := CE_Un CU_PreInc a.
Local Definition cpredec a := CE_Un CU_PreDec a.
Local Definition ctern := CE_Tern.
Local Definition ccast := CE_Cast.
Local Definition ccall := CE_Call.
Local Definition cidx := CE_Idx.
Local Definition cfield := CE_Field.
Local Definition clet ty name init := CS_Decl false false ty name (Some init).
Local Definition cclet ty name init := CS_Decl true false ty name (Some init).
Local Definition clet0 ty name := CS_Decl false false ty name None.
Local Definition cset l r := CS_Assign l CA_Eq r.
Local Definition caddset l r := CS_Assign l CA_Add r.
Local Definition cshrset l r := CS_Assign l CA_Shr r.
Local Definition cret e := CS_Return (Some e).
Local Definition cret0 := CS_Return None.
Local Definition cif c t := CS_If c t [].
Local Definition cifelse c t f := CS_If c t f.

Local Definition p_u16  := CT_Ptr false CT_U16.
Local Definition cp_u16 := CT_Ptr true  CT_U16.
Local Definition p_u8   := CT_Ptr false CT_U8.
Local Definition cp_i8  := CT_Ptr true  CT_I8.
Local Definition p_i32  := CT_Ptr false CT_I32.
Local Definition cp_i32 := CT_Ptr true  CT_I32.
Local Definition cp_u32 := CT_Ptr true  CT_U32.

Local Definition full_warp_mask : cexpr := cu 4294967295.

(* --------------------------------------------------------------------- *)
(* 2. Device Primitives (__device__ __forceinline__)                     *)
(* --------------------------------------------------------------------- *)

Definition fn_d_code_r : cdecl :=
  CD_DeviceInlineFn CT_U16 "ptlf_d_code_r" [(CT_U16, "c")] [
    cret (ccast CT_U16 (cand (cv "c") (cv "PTLF_CODE_MAX16")))
  ].

Definition fn_d_code_neg : cdecl :=
  CD_DeviceInlineFn CT_Int "ptlf_d_code_neg" [(CT_U16, "c")] [
    cret (cne (cand (cv "c") (cv "PTLF_SIGN16")) (ci 0))
  ].

Definition fn_d_neg : cdecl :=
  CD_DeviceInlineFn CT_U16 "ptlf_d_neg" [(CT_U16, "c")] [
    cret (ctern (ceq (ccall "ptlf_d_code_r" [cv "c"]) (ci 0))
                (ci 0)
                (ccast CT_U16 (cxor (cv "c") (cv "PTLF_SIGN16"))))
  ].

Definition fn_d_mul : cdecl :=
  CD_DeviceInlineFn CT_U16 "ptlf_d_mul" [(CT_U16, "c1"); (CT_U16, "c2")] [
    clet CT_U16 "r1" (ccall "ptlf_d_code_r" [cv "c1"]);
    clet CT_U16 "r2" (ccall "ptlf_d_code_r" [cv "c2"]);
    cif (clor (ceq (cv "r1") (ci 0)) (ceq (cv "r2") (ci 0))) [cret (ci 0)];
    clet CT_Int "neg" (cxor (ccall "ptlf_d_code_neg" [cv "c1"]) (ccall "ptlf_d_code_neg" [cv "c2"]));
    clet CT_I32 "r_raw" (csub (cadd (ccast CT_I32 (cv "r1")) (ccast CT_I32 (cv "r2"))) (cv "PTLF_BIAS16"));
    clet CT_U16 "r" (ccast CT_U16 (ctern (clt (cv "r_raw") (ci 1)) (ci 1)
                                         (ctern (cgt (cv "r_raw") (cv "PTLF_CODE_MAX16")) (cv "PTLF_CODE_MAX16") (cv "r_raw"))));
    cret (ctern (cv "neg") (ccast CT_U16 (cor (cv "PTLF_SIGN16") (cv "r"))) (cv "r"))
  ].

Definition fn_d_div : cdecl :=
  CD_DeviceInlineFn CT_U16 "ptlf_d_div" [(CT_U16, "c1"); (CT_U16, "c2")] [
    clet CT_U16 "r1" (ccall "ptlf_d_code_r" [cv "c1"]);
    clet CT_U16 "r2" (ccall "ptlf_d_code_r" [cv "c2"]);
    cif (clor (ceq (cv "r1") (ci 0)) (ceq (cv "r2") (ci 0))) [cret (ci 0)];
    clet CT_Int "neg" (cxor (ccall "ptlf_d_code_neg" [cv "c1"]) (ccall "ptlf_d_code_neg" [cv "c2"]));
    clet CT_I32 "r_raw" (cadd (csub (ccast CT_I32 (cv "r1")) (ccast CT_I32 (cv "r2"))) (cv "PTLF_BIAS16"));
    clet CT_U16 "r" (ccast CT_U16 (ctern (clt (cv "r_raw") (ci 1)) (ci 1)
                                         (ctern (cgt (cv "r_raw") (cv "PTLF_CODE_MAX16")) (cv "PTLF_CODE_MAX16") (cv "r_raw"))));
    cret (ctern (cv "neg") (ccast CT_U16 (cor (cv "PTLF_SIGN16") (cv "r"))) (cv "r"))
  ].

Definition fn_d_sqrt : cdecl :=
  CD_DeviceInlineFn CT_U16 "ptlf_d_sqrt" [(CT_U16, "c")] [
    clet CT_U16 "r" (ccall "ptlf_d_code_r" [cv "c"]);
    cif (clor (ceq (cv "r") (ci 0)) (ccall "ptlf_d_code_neg" [cv "c"])) [cret (ci 0)];
    clet CT_I32 "e" (csub (ccast CT_I32 (cv "r")) (cv "PTLF_BIAS16"));
    clet CT_I32 "q_fl" (ctern (cge (cv "e") (ci 0)) (cdiv (cv "e") (ci 2)) (cdiv (csub (cv "e") (ci 1)) (ci 2)));
    clet CT_I32 "rp" (cadd (cv "PTLF_BIAS16") (cv "q_fl"));
    cret (ccast CT_U16 (ctern (clt (cv "rp") (ci 1)) (ci 1)
                              (ctern (cgt (cv "rp") (cv "PTLF_CODE_MAX16")) (cv "PTLF_CODE_MAX16") (cv "rp"))))
  ].

Definition fn_d_rsqrt : cdecl :=
  CD_DeviceInlineFn CT_U16 "ptlf_d_rsqrt" [(CT_U16, "c")] [
    clet CT_U16 "r" (ccall "ptlf_d_code_r" [cv "c"]);
    cif (clor (ceq (cv "r") (ci 0)) (ccall "ptlf_d_code_neg" [cv "c"])) [cret (ci 0)];
    clet CT_I32 "e" (csub (ccast CT_I32 (cv "r")) (cv "PTLF_BIAS16"));
    clet CT_I32 "q_fl" (ctern (cge (cv "e") (ci 0)) (cdiv (cv "e") (ci 2)) (cdiv (csub (cv "e") (ci 1)) (ci 2)));
    clet CT_I32 "rp" (csub (cv "PTLF_BIAS16") (cv "q_fl"));
    cret (ccast CT_U16 (ctern (clt (cv "rp") (ci 1)) (ci 1)
                              (ctern (cgt (cv "rp") (cv "PTLF_CODE_MAX16")) (cv "PTLF_CODE_MAX16") (cv "rp"))))
  ].

(* Register-only degree-3 Horner polynomial for mant[k] (ptlf_amx_epilogue.v: mant_poly3) *)
Definition fn_d_mant_poly3 : cdecl :=
  CD_DeviceInlineFn CT_I32 "ptlf_d_mant_poly3" [(CT_I32, "k")] [
    clet CT_I32 "t1" (cadd (cshr (cmul (ci 87) (cv "k")) (ci 8)) (ci 388));
    clet CT_I32 "t2" (cadd (cshr (cmul (cv "t1") (cv "k")) (ci 8)) (ci 1244));
    cret (cadd (ci 2048) (cshr (cadd (cmul (cv "t2") (cv "k")) (ci 128)) (ci 8)))
  ].

(* 4-bit binary exponentiation scaling by T^-d (ptlf_amx_epilogue.v: scale_down_binexp) *)
Definition fn_d_scale_down_binexp : cdecl :=
  CD_DeviceInlineFn CT_I32 "ptlf_d_scale_down_binexp" [(CT_I32, "s"); (CT_I32, "d")] [
    cif (cle (cv "d") (ci 0)) [cret (cv "s")];
    cif (cge (cv "d") (cv "PTLF_ADD_CUTOFF")) [cret (ci 0)];
    cif (cand (cv "d") (ci 1)) [cset (cv "s") (cshr (cmul (cv "s") (ci 1113)) (ci 11))];
    cif (cand (cv "d") (ci 2)) [cset (cv "s") (cshr (cmul (cv "s") (ci 605)) (ci 11))];
    cif (cand (cv "d") (ci 4)) [cset (cv "s") (cshr (cmul (cv "s") (ci 179)) (ci 11))];
    cif (cand (cv "d") (ci 8)) [cset (cv "s") (cshr (cmul (cv "s") (ci 16)) (ci 11))];
    cret (cv "s")
  ].

Definition fn_d_inv_q_binexp : cdecl :=
  CD_DeviceInlineFn CT_I32 "ptlf_d_inv_q_binexp" [(CT_I32, "d")] [
    cret (ccall "ptlf_d_scale_down_binexp" [ci 2048; cv "d"])
  ].

(* Overflow-free accumulator merge with two-step normalization *)
Definition fn_d_acc_merge : cdecl :=
  CD_DeviceInlineFn CT_Void "ptlf_d_acc_merge"
    [(p_i32, "sum"); (p_i32, "q"); (CT_I32, "cs"); (CT_I32, "cq")] [
    cif (ceq (cv "cs") (ci 0)) [cret0];
    clet CT_I32 "as_" (cderef (cv "sum"));
    clet CT_I32 "aq" (cderef (cv "q"));
    cifelse (ceq (cv "as_") (ci 0))
      [ cset (cv "as_") (cv "cs");
        cset (cv "aq") (cv "cq") ]
      [ clet CT_I32 "q_new" (ctern (cge (cv "aq") (cv "cq")) (cv "aq") (cv "cq"));
        clet CT_I32 "s_acc" (ccall "ptlf_d_scale_down_binexp" [cv "as_"; csub (cv "q_new") (cv "aq")]);
        clet CT_I32 "s_c" (ccall "ptlf_d_scale_down_binexp" [cv "cs"; csub (cv "q_new") (cv "cq")]);
        cset (cv "as_") (cadd (cv "s_acc") (cv "s_c"));
        cset (cv "aq") (cv "q_new") ];
    clet CT_I32 "a" (ctern (clt (cv "as_") (ci 0)) (cneg (cv "as_")) (cv "as_"));
    CS_While (cge (cv "a") (ci 1048576)) [
      cset (cv "as_") (cshr (cmul (cshr (cv "as_") (ci 1)) (ci 1113)) (ci 10));
      caddset (cv "aq") (ci 1);
      cset (cv "a") (ctern (clt (cv "as_") (ci 0)) (cneg (cv "as_")) (cv "as_"))
    ];
    cset (cderef (cv "sum")) (cv "as_");
    cset (cderef (cv "q")) (cv "aq")
  ].

(* Register-only mantissa encoder via 8-step binary search on ptlf_d_mant_poly3 *)
Definition fn_d_encode_mant : cdecl :=
  CD_DeviceInlineFn CT_U16 "ptlf_d_encode_mant"
    [(CT_Int, "neg"); (CT_I32, "q_out"); (CT_I32, "s")] [
    cif (cle (cv "s") (ci 0)) [cret (ci 0)];
    CS_While (cge (cv "s") (ci 7714527)) [
      cset (cv "s") (ctern (cge (cv "s") (ci 60000000))
                           (ccast CT_I32 (cmul (cshr (ccast CT_U32 (cv "s")) (ci 12)) (cu 2227)))
                           (cshr (cmul (cshr (cv "s") (ci 6)) (ci 2227)) (ci 6)));
      CS_Expr (cpreinc (cv "q_out"))
    ];
    CS_While (clt (cv "s") (ci 4194304)) [
      cset (cv "s") (cshr (cmul (cshr (cv "s") (ci 5)) (ci 3767)) (ci 6));
      CS_Expr (cpredec (cv "q_out"));
      cif (cle (cv "s") (ci 0)) [cret (ci 0)]
    ];
    clet CT_I32 "target" (cshr (cv "s") (ci 11));
    clet CT_I32 "lo" (ci 0);
    clet CT_I32 "hi" (ci 255);
    CS_For (clet CT_Int "step" (ci 0)) (clt (cv "step") (ci 8)) (CS_Expr (cpreinc (cv "step"))) [
      clet CT_I32 "mid" (cshr (cadd (cadd (cv "lo") (cv "hi")) (ci 1)) (ci 1));
      cifelse (cle (ccall "ptlf_d_mant_poly3" [cv "mid"]) (cv "target"))
        [ cset (cv "lo") (cv "mid") ]
        [ cset (cv "hi") (csub (cv "mid") (ci 1)) ]
    ];
    clet CT_I32 "r_raw" (cadd (cadd (cmul (cv "q_out") (cv "PTLF_RUNGS16")) (cv "lo")) (cv "PTLF_BIAS16"));
    clet CT_U16 "r_out" (ccast CT_U16 (ctern (clt (cv "r_raw") (ci 1)) (ci 1)
                                             (ctern (cgt (cv "r_raw") (cv "PTLF_CODE_MAX16")) (cv "PTLF_CODE_MAX16") (cv "r_raw"))));
    cret (ctern (cv "neg") (ccast CT_U16 (cor (cv "PTLF_SIGN16") (cv "r_out"))) (cv "r_out"))
  ].

Definition fn_d_acc_finish : cdecl :=
  CD_DeviceInlineFn CT_U16 "ptlf_d_acc_finish" [(CT_I32, "sum"); (CT_I32, "q")] [
    cif (ceq (cv "sum") (ci 0)) [cret (ci 0)];
    clet CT_Int "neg" (clt (cv "sum") (ci 0));
    clet CT_I32 "s" (ctern (cv "neg") (cneg (cv "sum")) (cv "sum"));
    CS_While (cge (cv "s") (ci 1048576)) [
      cset (cv "s") (cshr (cmul (cshr (cv "s") (ci 1)) (ci 1113)) (ci 10));
      CS_Expr (cpreinc (cv "q"))
    ];
    cret (ccall "ptlf_d_encode_mant" [cv "neg"; cv "q"; cshl (cv "s") (ci 10)])
  ].

Definition fn_d_add_to_acc : cdecl :=
  CD_DeviceInlineFn CT_Void "ptlf_d_add_to_acc"
    [(p_i32, "sum"); (p_i32, "q"); (CT_U16, "c")] [
    clet CT_U16 "r" (ccall "ptlf_d_code_r" [cv "c"]);
    cif (ceq (cv "r") (ci 0)) [cret0];
    clet CT_I32 "cq" (csub (ccast CT_I32 (cshr (cv "r") (ci 8))) (ci 64));
    clet CT_I32 "val" (cshl (ccall "ptlf_d_mant_poly3" [ccast CT_I32 (cand (cv "r") (ci 255))]) (ci 1));
    clet CT_I32 "cs" (ctern (ccall "ptlf_d_code_neg" [cv "c"]) (cneg (cv "val")) (cv "val"));
    CS_Expr (ccall "ptlf_d_acc_merge" [cv "sum"; cv "q"; cv "cs"; cv "cq"])
  ].

(* Pure-register PTLF16 add/sub without lookup tables *)
Definition fn_d_add : cdecl :=
  CD_DeviceInlineFn CT_U16 "ptlf_d_add" [(CT_U16, "c1"); (CT_U16, "c2")] [
    clet CT_U16 "r1" (ccall "ptlf_d_code_r" [cv "c1"]);
    clet CT_U16 "r2" (ccall "ptlf_d_code_r" [cv "c2"]);
    cif (ceq (cv "r1") (ci 0)) [cret (ctern (ceq (cv "r2") (ci 0)) (ci 0) (cv "c2"))];
    cif (ceq (cv "r2") (ci 0)) [cret (cv "c1")];
    clet CT_Int "n1" (ccall "ptlf_d_code_neg" [cv "c1"]);
    clet CT_Int "n2" (ccall "ptlf_d_code_neg" [cv "c2"]);
    cif (clt (cv "r1") (cv "r2")) [
      clet CT_U16 "tr" (cv "r1");
      cset (cv "r1") (cv "r2");
      cset (cv "r2") (cv "tr");
      clet CT_Int "tn" (cv "n1");
      cset (cv "n1") (cv "n2");
      cset (cv "n2") (cv "tn")
    ];
    cif (cland (ceq (cv "r1") (cv "r2")) (cne (cv "n1") (cv "n2"))) [cret (ci 0)];
    clet CT_I32 "q1" (csub (ccast CT_I32 (cshr (cv "r1") (ci 8))) (ci 64));
    clet CT_I32 "q2" (csub (ccast CT_I32 (cshr (cv "r2") (ci 8))) (ci 64));
    clet CT_I32 "d" (csub (cv "q1") (cv "q2"));
    cif (cge (cv "d") (cv "PTLF_ADD_CUTOFF")) [
      cret (ctern (cv "n1") (ccast CT_U16 (cor (cv "PTLF_SIGN16") (cv "r1"))) (cv "r1"))
    ];
    clet CT_I32 "v1" (cshl (ccall "ptlf_d_mant_poly3" [ccast CT_I32 (cand (cv "r1") (ci 255))]) (ci 11));
    clet CT_I32 "v2" (cmul (ccall "ptlf_d_mant_poly3" [ccast CT_I32 (cand (cv "r2") (ci 255))])
                           (ccall "ptlf_d_inv_q_binexp" [cv "d"]));
    clet CT_I32 "s" (ctern (ceq (cv "n1") (cv "n2")) (cadd (cv "v1") (cv "v2")) (csub (cv "v1") (cv "v2")));
    cif (cle (cv "s") (ci 0)) [cret (ci 0)];
    cret (ccall "ptlf_d_encode_mant" [cv "n1"; cv "q1"; cv "s"])
  ].

Definition fn_d_sub : cdecl :=
  CD_DeviceInlineFn CT_U16 "ptlf_d_sub" [(CT_U16, "c1"); (CT_U16, "c2")] [
    cret (ccall "ptlf_d_add" [cv "c1"; ccall "ptlf_d_neg" [cv "c2"]])
  ].

Definition fn_d_of_pos_int : cdecl :=
  CD_DeviceInlineFn CT_U16 "ptlf_d_of_pos_int" [(CT_I32, "n")] [
    cif (cle (cv "n") (ci 0)) [cret (ci 0)];
    cif (ceq (cv "n") (ci 1)) [cret (cv "PTLF_ONE16")];
    clet CT_I32 "q" (ci 0);
    CS_While (cge (cv "n") (ci 8388608)) [
      cset (cv "n") (cmul (cshr (cv "n") (ci 12)) (ci 2227));
      CS_Expr (cpreinc (cv "q"))
    ];
    CS_While (cge (cv "n") (ci 32768)) [
      cset (cv "n") (cshr (cadd (cmul (cshr (cv "n") (ci 4)) (ci 2227)) (ci 128)) (ci 8));
      CS_Expr (cpreinc (cv "q"))
    ];
    CS_While (cge (cv "n") (ci 4096)) [
      cset (cv "n") (cshr (cadd (cmul (cv "n") (ci 2227)) (ci 2048)) (ci 12));
      CS_Expr (cpreinc (cv "q"))
    ];
    clet CT_I32 "s" (cshl (cv "n") (ci 11));
    CS_While (cge (cv "s") (ci 3767)) [
      cset (cv "s") (cshr (cadd (cmul (cshr (cv "s") (ci 4)) (ci 2227)) (ci 128)) (ci 8));
      CS_Expr (cpreinc (cv "q"))
    ];
    cret (ccall "ptlf_d_encode_mant" [ci 0; cv "q"; cshl (cv "s") (ci 11)])
  ].

Definition fn_d_exp : cdecl :=
  CD_DeviceInlineFn CT_U16 "ptlf_d_exp" [(CT_U16, "c")] [
    clet CT_U16 "r" (ccall "ptlf_d_code_r" [cv "c"]);
    cif (ceq (cv "r") (ci 0)) [cret (cv "PTLF_ONE16")];
    clet CT_U16 "t" (ccall "ptlf_d_mul" [cv "c"; cv "PTLF_INV_LN_T16"]);
    clet CT_U16 "rt" (ccall "ptlf_d_code_r" [cv "t"]);
    cif (ceq (cv "rt") (ci 0)) [cret (cv "PTLF_ONE16")];
    clet CT_Int "neg" (ccall "ptlf_d_code_neg" [cv "t"]);
    clet CT_I32 "qt" (csub (ccast CT_I32 (cshr (cv "rt") (ci 8))) (ci 64));
    clet CT_I32 "kt" (ccast CT_I32 (cand (cv "rt") (ci 255)));
    cif (cge (cv "qt") (ci 7)) [cret (ctern (cv "neg") (ci 1) (cv "PTLF_CODE_MAX16"))];
    cif (clt (cv "qt") (ci (-13))) [cret (cv "PTLF_ONE16")];
    clet CT_I32 "mval" (ccall "ptlf_d_mant_poly3" [cv "kt"]);
    cifelse (cge (cv "qt") (ci 0))
      [ CS_For (clet CT_I32 "i" (ci 0)) (clt (cv "i") (cv "qt")) (CS_Expr (cpreinc (cv "i"))) [
          cset (cv "mval") (cshr (cmul (cv "mval") (ci 3767)) (ci 11))
        ] ]
      [ cset (cv "mval") (cshr (cmul (cv "mval") (ccall "ptlf_d_inv_q_binexp" [cneg (cv "qt")])) (ci 11)) ];
    clet CT_I32 "de" (cshr (cadd (cv "mval") (ci 4)) (ci 3));
    clet CT_I32 "rp" (ctern (cv "neg") (csub (cv "PTLF_BIAS16") (cv "de")) (cadd (cv "PTLF_BIAS16") (cv "de")));
    cret (ccast CT_U16 (ctern (clt (cv "rp") (ci 1)) (ci 1)
                              (ctern (cgt (cv "rp") (cv "PTLF_CODE_MAX16")) (cv "PTLF_CODE_MAX16") (cv "rp"))))
  ].

(* Exact PTLF16 natural log: (r - BIAS16) / 18922 *)
Definition fn_d_ln : cdecl :=
  CD_DeviceInlineFn CT_U16 "ptlf_d_ln" [(CT_U16, "c")] [
    clet CT_U16 "r" (ccall "ptlf_d_code_r" [cv "c"]);
    cif (ceq (cv "r") (ci 0)) [cret (ccast CT_U16 (cor (cv "PTLF_SIGN16") (cv "PTLF_CODE_MAX16")))];
    clet CT_I32 "d" (csub (ccast CT_I32 (cv "r")) (cv "PTLF_BIAS16"));
    cif (ceq (cv "d") (ci 0)) [cret (ci 0)];
    clet CT_U16 "abs_d" (ccall "ptlf_d_of_pos_int" [ctern (clt (cv "d") (ci 0)) (cneg (cv "d")) (cv "d")]);
    clet CT_U16 "res" (ccall "ptlf_d_div" [cv "abs_d"; ci 18922]);
    cret (ctern (clt (cv "d") (ci 0)) (ccall "ptlf_d_neg" [cv "res"]) (cv "res"))
  ].

Definition fn_d_sigmoid : cdecl :=
  CD_DeviceInlineFn CT_U16 "ptlf_d_sigmoid" [(CT_U16, "c")] [
    cret (ccall "ptlf_d_div" [cv "PTLF_ONE16";
                              ccall "ptlf_d_add" [cv "PTLF_ONE16";
                                                  ccall "ptlf_d_exp" [ccall "ptlf_d_neg" [cv "c"]]]])
  ].

Definition fn_d_silu : cdecl :=
  CD_DeviceInlineFn CT_U16 "ptlf_d_silu" [(CT_U16, "c")] [
    cret (ccall "ptlf_d_mul" [cv "c"; ccall "ptlf_d_sigmoid" [cv "c"]])
  ].

Definition fn_d_swiglu : cdecl :=
  CD_DeviceInlineFn CT_U16 "ptlf_d_swiglu" [(CT_U16, "gate"); (CT_U16, "up")] [
    cret (ccall "ptlf_d_mul" [ccall "ptlf_d_silu" [cv "gate"]; cv "up"])
  ].

Definition fn_d_gt : cdecl :=
  CD_DeviceInlineFn CT_Int "ptlf_d_gt" [(CT_U16, "a"); (CT_U16, "b")] [
    clet CT_U16 "ra" (ccall "ptlf_d_code_r" [cv "a"]);
    clet CT_U16 "rb" (ccall "ptlf_d_code_r" [cv "b"]);
    clet CT_Int "sa" (ctern (ceq (cv "ra") (ci 0)) (ci 0) (ctern (ccall "ptlf_d_code_neg" [cv "a"]) (ci (-1)) (ci 1)));
    clet CT_Int "sb" (ctern (ceq (cv "rb") (ci 0)) (ci 0) (ctern (ccall "ptlf_d_code_neg" [cv "b"]) (ci (-1)) (ci 1)));
    cif (cne (cv "sa") (cv "sb")) [cret (cgt (cv "sa") (cv "sb"))];
    cif (cgt (cv "sa") (ci 0)) [cret (cgt (cv "ra") (cv "rb"))];
    cif (clt (cv "sa") (ci 0)) [cret (clt (cv "ra") (cv "rb"))];
    cret (ci 0)
  ].

(* 5-stage warp butterfly reduction (ptlf_cuda_proofs.v: cuda_warp_reduce32_lane0) *)
Definition fn_d_warp_reduce_acc : cdecl :=
  CD_DeviceInlineFn CT_Void "ptlf_d_warp_reduce_acc" [(p_i32, "sum"); (p_i32, "q")] [
    CS_For (clet CT_Int "stride" (ci 16)) (cge (cv "stride") (ci 1)) (cshrset (cv "stride") (ci 1)) [
      clet CT_I32 "os" (ccall "__shfl_xor_sync" [full_warp_mask; cderef (cv "sum"); cv "stride"]);
      clet CT_I32 "oq" (ccall "__shfl_xor_sync" [full_warp_mask; cderef (cv "q"); cv "stride"]);
      CS_Expr (ccall "ptlf_d_acc_merge" [cv "sum"; cv "q"; cv "os"; cv "oq"])
    ]
  ].

(* 32-bit BAM quarter-wave trig reduction (ptlf_rope_partial.v) *)
Definition fn_d_bam_sincos : cdecl :=
  CD_DeviceInlineFn CT_Void "ptlf_d_bam_sincos"
    [(CT_U32, "angle"); (cp_u16, "sin_qtr"); (p_u16, "out_sin"); (p_u16, "out_cos")] [
    clet CT_U32 "quad" (cshr (cv "angle") (ci 30));
    clet CT_U32 "idx" (cand (cshr (cv "angle") (ci 20)) (cu 1023));
    clet CT_U16 "s0" (cidx (cv "sin_qtr") (cv "idx"));
    clet CT_U16 "c0" (cidx (cv "sin_qtr") (csub (cu 1024) (cv "idx")));
    cifelse (ceq (cv "quad") (cu 0))
      [ cset (cderef (cv "out_sin")) (cv "s0");
        cset (cderef (cv "out_cos")) (cv "c0") ]
      [ cifelse (ceq (cv "quad") (cu 1))
          [ cset (cderef (cv "out_sin")) (cv "c0");
            cset (cderef (cv "out_cos")) (ccall "ptlf_d_neg" [cv "s0"]) ]
          [ cifelse (ceq (cv "quad") (cu 2))
              [ cset (cderef (cv "out_sin")) (ccall "ptlf_d_neg" [cv "s0"]);
                cset (cderef (cv "out_cos")) (ccall "ptlf_d_neg" [cv "c0"]) ]
              [ cset (cderef (cv "out_sin")) (ccall "ptlf_d_neg" [cv "c0"]);
                cset (cderef (cv "out_cos")) (cv "s0") ] ] ]
  ].

(* m7 element quantize/dequantize helpers for GPU AdamW *)
Definition fn_d_m7_dequant : cdecl :=
  CD_DeviceInlineFn CT_U16 "ptlf_d_m7_dequant" [(CT_U16, "scale"); (CT_U8, "packed")] [
    clet CT_I32 "mag" (ccast CT_I32 (cand (cv "packed") (ci 127)));
    cif (clor (ceq (cv "scale") (ci 0)) (ceq (cv "mag") (ci 0))) [cret (ci 0)];
    clet CT_I32 "r2" (csub (ccast CT_I32 (cv "scale")) (cmul (csub (ci 127) (cv "mag")) (ci 16)));
    clet CT_U16 "rc" (ccast CT_U16 (ctern (clt (cv "r2") (ci 1)) (ci 1)
                                          (ctern (cgt (cv "r2") (cv "PTLF_CODE_MAX16")) (cv "PTLF_CODE_MAX16") (cv "r2"))));
    cret (ctern (cne (cand (cv "packed") (ci 128)) (ci 0)) (ccast CT_U16 (cor (cv "PTLF_SIGN16") (cv "rc"))) (cv "rc"))
  ].

Definition fn_d_m7_quant : cdecl :=
  CD_DeviceInlineFn CT_U8 "ptlf_d_m7_quant" [(CT_U16, "scale"); (CT_U16, "c")] [
    clet CT_U16 "r" (ccall "ptlf_d_code_r" [cv "c"]);
    cif (clor (ceq (cv "scale") (ci 0)) (ceq (cv "r") (ci 0))) [cret (ci 0)];
    clet CT_I32 "delta" (ctern (cle (cv "scale") (cv "r")) (ci 0) (ccast CT_I32 (csub (cv "scale") (cv "r"))));
    clet CT_I32 "idx" (cshr (cadd (cv "delta") (ci 8)) (ci 4));
    cif (cge (cv "idx") (ci 127)) [cret (ci 0)];
    clet CT_U8 "mag" (ccast CT_U8 (csub (ci 127) (cv "idx")));
    clet CT_U8 "sg" (ctern (ccall "ptlf_d_code_neg" [cv "c"]) (ccast CT_U8 (ci 128)) (ccast CT_U8 (ci 0)));
    cret (ccast CT_U8 (cor (cv "sg") (cv "mag")))
  ].

(* --------------------------------------------------------------------- *)
(* 3. CUDA __global__ Kernels                                            *)
(* --------------------------------------------------------------------- *)

Local Definition grid_idx_1d : cexpr :=
  cadd (cmul (cfield (cv "blockIdx") "x") (cfield (cv "blockDim") "x")) (cfield (cv "threadIdx") "x").

(* Elementwise 1D kernels (ptlf_cuda_proofs.v: cuda_grid_idx_bijection) *)
Definition fn_k_mul : cdecl :=
  CD_GlobalFn "ptlf_cuda_mul_kernel"
    [(p_u16, "dst"); (cp_u16, "a"); (cp_u16, "b"); (CT_U32, "n")] [
    clet CT_U32 "idx" grid_idx_1d;
    cif (clt (cv "idx") (cv "n")) [
      cset (cidx (cv "dst") (cv "idx"))
           (ccall "ptlf_d_mul" [cidx (cv "a") (cv "idx"); cidx (cv "b") (cv "idx")])
    ]
  ].

Definition fn_k_add : cdecl :=
  CD_GlobalFn "ptlf_cuda_add_kernel"
    [(p_u16, "dst"); (cp_u16, "a"); (cp_u16, "b"); (CT_U32, "n")] [
    clet CT_U32 "idx" grid_idx_1d;
    cif (clt (cv "idx") (cv "n")) [
      cset (cidx (cv "dst") (cv "idx"))
           (ccall "ptlf_d_add" [cidx (cv "a") (cv "idx"); cidx (cv "b") (cv "idx")])
    ]
  ].

Definition fn_k_sub : cdecl :=
  CD_GlobalFn "ptlf_cuda_sub_kernel"
    [(p_u16, "dst"); (cp_u16, "a"); (cp_u16, "b"); (CT_U32, "n")] [
    clet CT_U32 "idx" grid_idx_1d;
    cif (clt (cv "idx") (cv "n")) [
      cset (cidx (cv "dst") (cv "idx"))
           (ccall "ptlf_d_sub" [cidx (cv "a") (cv "idx"); cidx (cv "b") (cv "idx")])
    ]
  ].

Definition fn_k_swiglu : cdecl :=
  CD_GlobalFn "ptlf_cuda_swiglu_kernel"
    [(p_u16, "dst"); (cp_u16, "gate"); (cp_u16, "up"); (CT_U32, "n")] [
    clet CT_U32 "idx" grid_idx_1d;
    cif (clt (cv "idx") (cv "n")) [
      cset (cidx (cv "dst") (cv "idx"))
           (ccall "ptlf_d_swiglu" [cidx (cv "gate") (cv "idx"); cidx (cv "up") (cv "idx")])
    ]
  ].

(* RMSNorm: 1 warp per row *)
Definition fn_k_rmsnorm : cdecl :=
  CD_GlobalFn "ptlf_cuda_rmsnorm_kernel"
    [(p_u16, "dst"); (cp_u16, "x"); (cp_u16, "gamma"); (CT_U16, "eps"); (CT_U32, "n_rows"); (CT_U32, "n_cols")] [
    CS_SharedArr CT_U16 "s_irms" [1%nat];
    clet CT_U32 "row" (cfield (cv "blockIdx") "x");
    clet CT_U32 "lane" (cand (cfield (cv "threadIdx") "x") (cu 31));
    cif (clor (cge (cv "row") (cv "n_rows")) (ceq (cv "n_cols") (cu 0))) [cret0];
    clet cp_u16 "px" (cadd (cv "x") (cmul (cv "row") (cv "n_cols")));
    clet p_u16 "pd" (cadd (cv "dst") (cmul (cv "row") (cv "n_cols")));
    clet CT_I32 "acc_s" (ci 0);
    clet CT_I32 "acc_q" (ci 0);
    CS_For (clet CT_U32 "i" (cv "lane")) (clt (cv "i") (cv "n_cols")) (caddset (cv "i") (cu 32)) [
      clet CT_U16 "xi" (cidx (cv "px") (cv "i"));
      CS_Expr (ccall "ptlf_d_add_to_acc" [caddr (cv "acc_s"); caddr (cv "acc_q"); ccall "ptlf_d_mul" [cv "xi"; cv "xi"]])
    ];
    CS_Expr (ccall "ptlf_d_warp_reduce_acc" [caddr (cv "acc_s"); caddr (cv "acc_q")]);
    cif (ceq (cv "lane") (cu 0)) [
      clet CT_U16 "sum_sq" (ccall "ptlf_d_acc_finish" [cv "acc_s"; cv "acc_q"]);
      clet CT_U16 "mean_sq" (ccall "ptlf_d_div" [cv "sum_sq"; ccall "ptlf_d_of_pos_int" [ccast CT_I32 (cv "n_cols")]]);
      cset (cidx (cv "s_irms") (ci 0)) (ccall "ptlf_d_rsqrt" [ccall "ptlf_d_add" [cv "mean_sq"; cv "eps"]])
    ];
    CS_Expr (ccall "__syncthreads" []);
    clet CT_U16 "irms" (cidx (cv "s_irms") (ci 0));
    CS_For (clet CT_U32 "i" (cv "lane")) (clt (cv "i") (cv "n_cols")) (caddset (cv "i") (cu 32)) [
      clet CT_U16 "v" (ccall "ptlf_d_mul" [cidx (cv "px") (cv "i"); cv "irms"]);
      cset (cidx (cv "pd") (cv "i")) (ctern (cv "gamma") (ccall "ptlf_d_mul" [cv "v"; cidx (cv "gamma") (cv "i")]) (cv "v"))
    ]
  ].

(* 32-bit BAM quarter-wave partial RoPE over (token, head, pair) *)
Definition fn_k_rope_bam : cdecl :=
  CD_GlobalFn "ptlf_cuda_rope_bam_kernel"
    [(p_u16, "dst"); (cp_u16, "x"); (cp_i32, "pos"); (cp_u32, "rope_step"); (cp_u16, "sin_qtr");
     (CT_U32, "n_tokens"); (CT_U32, "n_heads"); (CT_U32, "head_dim"); (CT_U32, "n_rot"); (CT_Int, "rope_type")] [
    clet CT_U32 "h" (cfield (cv "blockIdx") "x");
    clet CT_U32 "t" (cfield (cv "blockIdx") "y");
    cif (clor (cge (cv "h") (cv "n_heads")) (cge (cv "t") (cv "n_tokens"))) [cret0];
    clet CT_U32 "eff_rot" (ctern (cland (cgt (cv "n_rot") (cu 0)) (cle (cv "n_rot") (cv "head_dim"))) (cv "n_rot") (cv "head_dim"));
    clet CT_U32 "half" (cshr (cv "eff_rot") (ci 1));
    clet CT_Int "is_split" (clor (ceq (cv "rope_type") (ci 2)) (clor (ceq (cv "rope_type") (ci 8)) (ceq (cv "rope_type") (ci 40))));
    clet CT_U32 "base" (cmul (cadd (cmul (cv "t") (cv "n_heads")) (cv "h")) (cv "head_dim"));
    clet CT_U32 "pos_u" (ccast CT_U32 (cidx (cv "pos") (cv "t")));
    CS_For (clet CT_U32 "j" (cfield (cv "threadIdx") "x")) (clt (cv "j") (cv "half")) (caddset (cv "j") (cfield (cv "blockDim") "x")) [
      clet CT_U32 "ang" (cmul (cv "pos_u") (cidx (cv "rope_step") (cv "j")));
      clet CT_U16 "s" (ci 0);
      clet CT_U16 "c" (ci 0);
      CS_Expr (ccall "ptlf_d_bam_sincos" [cv "ang"; cv "sin_qtr"; caddr (cv "s"); caddr (cv "c")]);
      clet CT_U32 "i0" (ctern (cv "is_split") (cv "j") (cshl (cv "j") (ci 1)));
      clet CT_U32 "i1" (ctern (cv "is_split") (cadd (cv "j") (cv "half")) (cadd (cshl (cv "j") (ci 1)) (cu 1)));
      clet CT_U16 "x0" (cidx (cv "x") (cadd (cv "base") (cv "i0")));
      clet CT_U16 "x1" (cidx (cv "x") (cadd (cv "base") (cv "i1")));
      cset (cidx (cv "dst") (cadd (cv "base") (cv "i0")))
           (ccall "ptlf_d_sub" [ccall "ptlf_d_mul" [cv "x0"; cv "c"]; ccall "ptlf_d_mul" [cv "x1"; cv "s"]]);
      cset (cidx (cv "dst") (cadd (cv "base") (cv "i1")))
           (ccall "ptlf_d_add" [ccall "ptlf_d_mul" [cv "x0"; cv "s"]; ccall "ptlf_d_mul" [cv "x1"; cv "c"]])
    ];
    CS_For (clet CT_U32 "k" (cadd (cv "eff_rot") (cfield (cv "threadIdx") "x"))) (clt (cv "k") (cv "head_dim")) (caddset (cv "k") (cfield (cv "blockDim") "x")) [
      cset (cidx (cv "dst") (cadd (cv "base") (cv "k"))) (cidx (cv "x") (cadd (cv "base") (cv "k")))
    ]
  ].

(* DP4A GEMV: 1 warp per output row, 8x __dp4a per 32-elem block (cuda_dp4a_exact, cuda_warp_stride_partition) *)
Definition fn_k_m_gemv_dp4a : cdecl :=
  CD_GlobalFn "ptlf_cuda_m_gemv_dp4a_kernel"
    [(p_u16, "dst"); (cp_i8, "w_i8"); (cp_u16, "w_scales"); (cp_u16, "row_scales");
     (cp_i8, "x_i8"); (cp_u16, "x_scales"); (CT_U16, "s_T"); (CT_U16, "had5_scale");
     (CT_U32, "n_rows"); (CT_U32, "nb")] [
    clet CT_U32 "r" (cfield (cv "blockIdx") "x");
    clet CT_U32 "lane" (cand (cfield (cv "threadIdx") "x") (cu 31));
    cif (cge (cv "r") (cv "n_rows")) [cret0];
    clet cp_i32 "w_row32" (ccast cp_i32 (cadd (cv "w_i8") (cmul (cmul (cv "r") (cv "nb")) (cu 32))));
    clet cp_u16 "w_sc" (cadd (cv "w_scales") (cmul (cv "r") (cv "nb")));
    clet cp_i32 "x_vec32" (ccast cp_i32 (cv "x_i8"));
    clet CT_I32 "acc_s" (ci 0);
    clet CT_I32 "acc_q" (ci 0);
    CS_For (clet CT_U32 "b" (cv "lane")) (clt (cv "b") (cv "nb")) (caddset (cv "b") (cu 32)) [
      clet cp_i32 "wp" (cadd (cv "w_row32") (cmul (cv "b") (cu 8)));
      clet cp_i32 "xp" (cadd (cv "x_vec32") (cmul (cv "b") (cu 8)));
      clet CT_I32 "dot" (ci 0);
      CS_IfDef "defined(__CUDA_ARCH__)" [CS_Pragma "unroll"] [];
      CS_For (clet CT_Int "i" (ci 0)) (clt (cv "i") (ci 8)) (CS_Expr (cpreinc (cv "i"))) [
        cset (cv "dot") (ccall "__dp4a" [cidx (cv "wp") (cv "i"); cidx (cv "xp") (cv "i"); cv "dot"])
      ];
      cif (cne (cv "dot") (ci 0)) [
        clet CT_U16 "rs" (ccall "ptlf_d_code_r" [ccall "ptlf_d_mul" [cidx (cv "w_sc") (cv "b"); cidx (cv "x_scales") (cv "b")]]);
        cif (cne (cv "rs") (ci 0)) [
          clet CT_I32 "cq" (csub (ccast CT_I32 (cshr (cv "rs") (ci 8))) (ci 64));
          clet CT_I32 "cs" (cshr (cmul (cv "dot") (ccall "ptlf_d_mant_poly3" [ccast CT_I32 (cand (cv "rs") (ci 255))])) (ci 13));
          CS_Expr (ccall "ptlf_d_acc_merge" [caddr (cv "acc_s"); caddr (cv "acc_q"); cv "cs"; cv "cq"])
        ]
      ]
    ];
    CS_Expr (ccall "ptlf_d_warp_reduce_acc" [caddr (cv "acc_s"); caddr (cv "acc_q")]);
    cif (ceq (cv "lane") (cu 0)) [
      clet CT_U16 "srt" (ctern (cv "row_scales") (ccall "ptlf_d_mul" [cv "s_T"; cidx (cv "row_scales") (cv "r")]) (cv "s_T"));
      clet CT_U16 "total_scale" (ccall "ptlf_d_mul" [cv "srt"; cv "had5_scale"]);
      cset (cidx (cv "dst") (cv "r")) (ccall "ptlf_d_mul" [cv "total_scale"; ccall "ptlf_d_acc_finish" [cv "acc_s"; cv "acc_q"]])
    ]
  ].

(* DP4A GEMM: 2D grid (row r = blockIdx.x, token t = blockIdx.y), warp-per-(r,t) + optional Top-K m7 residual *)
Definition fn_k_m_gemm_dp4a : cdecl :=
  CD_GlobalFn "ptlf_cuda_m_gemm_dp4a_kernel"
    [(p_u16, "dst"); (cp_i8, "w_i8"); (cp_u16, "w_scales"); (cp_u16, "row_scales");
     (cp_i8, "x_i8"); (cp_u16, "x_scales");
     (cp_i8, "corr_i8"); (cp_u16, "corr_scales"); (cp_u16, "corr_modes"); (CT_U32, "corr_k");
     (cp_i8, "hx_i8"); (cp_u16, "hx_scales"); (CT_U32, "nb_pow2");
     (CT_U16, "s_T"); (CT_U16, "had5_scale");
     (CT_U32, "n_rows"); (CT_U32, "n_tokens"); (CT_U32, "nb")] [
    clet CT_U32 "r" (cfield (cv "blockIdx") "x");
    clet CT_U32 "t" (cfield (cv "blockIdx") "y");
    clet CT_U32 "lane" (cand (cfield (cv "threadIdx") "x") (cu 31));
    cif (clor (cge (cv "r") (cv "n_rows")) (cge (cv "t") (cv "n_tokens"))) [cret0];
    clet cp_i32 "w_row32" (ccast cp_i32 (cadd (cv "w_i8") (cmul (cmul (cv "r") (cv "nb")) (cu 32))));
    clet cp_u16 "w_sc" (cadd (cv "w_scales") (cmul (cv "r") (cv "nb")));
    clet cp_i32 "x_tok32" (ccast cp_i32 (cadd (cv "x_i8") (cmul (cmul (cv "t") (cv "nb")) (cu 32))));
    clet cp_u16 "x_sc" (cadd (cv "x_scales") (cmul (cv "t") (cv "nb")));
    clet CT_I32 "acc_s" (ci 0);
    clet CT_I32 "acc_q" (ci 0);
    CS_For (clet CT_U32 "b" (cv "lane")) (clt (cv "b") (cv "nb")) (caddset (cv "b") (cu 32)) [
      clet cp_i32 "wp" (cadd (cv "w_row32") (cmul (cv "b") (cu 8)));
      clet cp_i32 "xp" (cadd (cv "x_tok32") (cmul (cv "b") (cu 8)));
      clet CT_I32 "dot" (ci 0);
      CS_IfDef "defined(__CUDA_ARCH__)" [CS_Pragma "unroll"] [];
      CS_For (clet CT_Int "i" (ci 0)) (clt (cv "i") (ci 8)) (CS_Expr (cpreinc (cv "i"))) [
        cset (cv "dot") (ccall "__dp4a" [cidx (cv "wp") (cv "i"); cidx (cv "xp") (cv "i"); cv "dot"])
      ];
      cif (cne (cv "dot") (ci 0)) [
        clet CT_U16 "rs" (ccall "ptlf_d_code_r" [ccall "ptlf_d_mul" [cidx (cv "w_sc") (cv "b"); cidx (cv "x_sc") (cv "b")]]);
        cif (cne (cv "rs") (ci 0)) [
          clet CT_I32 "cq" (csub (ccast CT_I32 (cshr (cv "rs") (ci 8))) (ci 64));
          clet CT_I32 "cs" (cshr (cmul (cv "dot") (ccall "ptlf_d_mant_poly3" [ccast CT_I32 (cand (cv "rs") (ci 255))])) (ci 13));
          CS_Expr (ccall "ptlf_d_acc_merge" [caddr (cv "acc_s"); caddr (cv "acc_q"); cv "cs"; cv "cq"])
        ]
      ]
    ];
    cif (cland (cv "corr_i8") (cland (cgt (cv "corr_k") (cu 0)) (cv "hx_i8"))) [
      CS_For (clet CT_U32 "cj" (cv "lane")) (clt (cv "cj") (cv "corr_k")) (caddset (cv "cj") (cu 32)) [
        clet CT_U32 "slot" (cadd (cmul (cv "r") (cv "corr_k")) (cv "cj"));
        clet CT_U16 "cs_w" (cidx (cv "corr_scales") (cv "slot"));
        cif (ceq (cv "cs_w") (ci 0)) [CS_Continue];
        clet CT_U32 "cm" (ccast CT_U32 (cidx (cv "corr_modes") (cv "slot")));
        clet cp_i32 "cw32" (ccast cp_i32 (cadd (cv "corr_i8") (cmul (cv "slot") (cu 32))));
        clet cp_i32 "cx32" (ccast cp_i32 (cadd (cv "hx_i8") (cmul (cadd (cmul (cv "t") (cv "nb_pow2")) (cv "cm")) (cu 32))));
        clet CT_I32 "cdot" (ci 0);
        CS_IfDef "defined(__CUDA_ARCH__)" [CS_Pragma "unroll"] [];
        CS_For (clet CT_Int "i" (ci 0)) (clt (cv "i") (ci 8)) (CS_Expr (cpreinc (cv "i"))) [
          cset (cv "cdot") (ccall "__dp4a" [cidx (cv "cw32") (cv "i"); cidx (cv "cx32") (cv "i"); cv "cdot"])
        ];
        cif (cne (cv "cdot") (ci 0)) [
          clet CT_U16 "crs" (ccall "ptlf_d_code_r" [ccall "ptlf_d_mul" [cv "cs_w"; cidx (cv "hx_scales") (cadd (cmul (cv "t") (cv "nb_pow2")) (cv "cm"))]]);
          cif (cne (cv "crs") (ci 0)) [
            clet CT_I32 "ccq" (csub (ccast CT_I32 (cshr (cv "crs") (ci 8))) (ci 64));
            clet CT_I32 "ccs" (cshr (cmul (cv "cdot") (ccall "ptlf_d_mant_poly3" [ccast CT_I32 (cand (cv "crs") (ci 255))])) (ci 13));
            CS_Expr (ccall "ptlf_d_acc_merge" [caddr (cv "acc_s"); caddr (cv "acc_q"); cv "ccs"; cv "ccq"])
          ]
        ]
      ]
    ];
    CS_Expr (ccall "ptlf_d_warp_reduce_acc" [caddr (cv "acc_s"); caddr (cv "acc_q")]);
    cif (ceq (cv "lane") (cu 0)) [
      clet CT_U16 "srt" (ctern (cv "row_scales") (ccall "ptlf_d_mul" [cv "s_T"; cidx (cv "row_scales") (cv "r")]) (cv "s_T"));
      clet CT_U16 "total_scale" (ccall "ptlf_d_mul" [cv "srt"; cv "had5_scale"]);
      cset (cidx (cv "dst") (cadd (cmul (cv "t") (cv "n_rows")) (cv "r")))
           (ccall "ptlf_d_mul" [cv "total_scale"; ccall "ptlf_d_acc_finish" [cv "acc_s"; cv "acc_q"]])
    ]
  ].

(* INT8 Tensor Core WMMA 16x16x32 GEMM: 1 warp per 16x16 tile (cuda_wmma_k32_split_exact, cuda_wmma_k32_no_overflow) *)
Definition fn_k_m_gemm_wmma : cdecl :=
  CD_GlobalFn "ptlf_cuda_m_gemm_wmma_kernel"
    [(p_u16, "dst"); (cp_i8, "w_i8"); (cp_u16, "w_scales"); (cp_u16, "row_scales");
     (cp_i8, "x_i8"); (cp_u16, "x_scales");
     (CT_U16, "s_T"); (CT_U16, "had5_scale");
     (CT_U32, "n_rows"); (CT_U32, "n_tokens"); (CT_U32, "nb")] [
    CS_IfDef "defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)" [
      CS_SharedArr CT_I8  "s_a"    [16%nat; 32%nat];
      CS_SharedArr CT_I8  "s_b"    [16%nat; 32%nat];
      CS_SharedArr CT_I32 "s_dots" [256%nat];
      CS_SharedArr CT_I32 "s_sum"  [256%nat];
      CS_SharedArr CT_I32 "s_q"    [256%nat];
      clet CT_U32 "t0" (cmul (cfield (cv "blockIdx") "y") (cu 16));
      clet CT_U32 "r0" (cmul (cfield (cv "blockIdx") "x") (cu 16));
      clet CT_U32 "lane" (cand (cfield (cv "threadIdx") "x") (cu 31));
      CS_For (clet CT_U32 "k" (cu 0)) (clt (cv "k") (cu 8)) (CS_Expr (cpreinc (cv "k"))) [
        clet CT_U32 "idx" (cadd (cmul (cv "k") (cu 32)) (cv "lane"));
        cset (cidx (cv "s_sum") (cv "idx")) (ci 0);
        cset (cidx (cv "s_q") (cv "idx")) (ci 0)
      ];
      CS_For (clet CT_U32 "b" (cu 0)) (clt (cv "b") (cv "nb")) (CS_Expr (cpreinc (cv "b"))) [
        CS_For (clet CT_U32 "ti" (cu 0)) (clt (cv "ti") (cu 16)) (CS_Expr (cpreinc (cv "ti"))) [
          clet CT_U32 "t" (cadd (cv "t0") (cv "ti"));
          cset (cidx (cidx (cv "s_a") (cv "ti")) (cv "lane"))
               (ctern (clt (cv "t") (cv "n_tokens"))
                      (cidx (cv "x_i8") (cadd (cmul (cadd (cmul (cv "t") (cv "nb")) (cv "b")) (cu 32)) (cv "lane")))
                      (ccast CT_I8 (ci 0)))
        ];
        CS_For (clet CT_U32 "ri" (cu 0)) (clt (cv "ri") (cu 16)) (CS_Expr (cpreinc (cv "ri"))) [
          clet CT_U32 "r" (cadd (cv "r0") (cv "ri"));
          cset (cidx (cidx (cv "s_b") (cv "ri")) (cv "lane"))
               (ctern (clt (cv "r") (cv "n_rows"))
                      (cidx (cv "w_i8") (cadd (cmul (cadd (cmul (cv "r") (cv "nb")) (cv "b")) (cu 32)) (cv "lane")))
                      (ccast CT_I8 (ci 0)))
        ];
        CS_Expr (ccall "__syncthreads" []);
        clet0 (CT_Named "nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, signed char, nvcuda::wmma::row_major>") "fa";
        clet0 (CT_Named "nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, signed char, nvcuda::wmma::col_major>") "fb";
        clet0 (CT_Named "nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, int>") "fc";
        CS_Expr (ccall "nvcuda::wmma::fill_fragment" [cv "fc"; ci 0]);
        CS_Expr (ccall "nvcuda::wmma::load_matrix_sync" [cv "fa"; caddr (cidx (cidx (cv "s_a") (ci 0)) (ci 0)); cu 32]);
        CS_Expr (ccall "nvcuda::wmma::load_matrix_sync" [cv "fb"; caddr (cidx (cidx (cv "s_b") (ci 0)) (ci 0)); cu 32]);
        CS_Expr (ccall "nvcuda::wmma::mma_sync" [cv "fc"; cv "fa"; cv "fb"; cv "fc"]);
        CS_Expr (ccall "nvcuda::wmma::load_matrix_sync" [cv "fa"; caddr (cidx (cidx (cv "s_a") (ci 0)) (ci 16)); cu 32]);
        CS_Expr (ccall "nvcuda::wmma::load_matrix_sync" [cv "fb"; caddr (cidx (cidx (cv "s_b") (ci 0)) (ci 16)); cu 32]);
        CS_Expr (ccall "nvcuda::wmma::mma_sync" [cv "fc"; cv "fa"; cv "fb"; cv "fc"]);
        CS_Expr (ccall "nvcuda::wmma::store_matrix_sync" [cv "s_dots"; cv "fc"; cu 16; cv "nvcuda::wmma::mem_row_major"]);
        CS_Expr (ccall "__syncthreads" []);
        CS_For (clet CT_U32 "k" (cu 0)) (clt (cv "k") (cu 8)) (CS_Expr (cpreinc (cv "k"))) [
          clet CT_U32 "idx" (cadd (cmul (cv "k") (cu 32)) (cv "lane"));
          clet CT_U32 "ti" (cshr (cv "idx") (ci 4));
          clet CT_U32 "ri" (cand (cv "idx") (cu 15));
          clet CT_U32 "t" (cadd (cv "t0") (cv "ti"));
          clet CT_U32 "r" (cadd (cv "r0") (cv "ri"));
          cif (cland (clt (cv "t") (cv "n_tokens")) (clt (cv "r") (cv "n_rows"))) [
            clet CT_I32 "dot" (cidx (cv "s_dots") (cv "idx"));
            cif (cne (cv "dot") (ci 0)) [
              clet CT_U16 "rs" (ccall "ptlf_d_code_r"
                [ccall "ptlf_d_mul" [cidx (cv "w_scales") (cadd (cmul (cv "r") (cv "nb")) (cv "b"));
                                     cidx (cv "x_scales") (cadd (cmul (cv "t") (cv "nb")) (cv "b"))]]);
              cif (cne (cv "rs") (ci 0)) [
                clet CT_I32 "cq" (csub (ccast CT_I32 (cshr (cv "rs") (ci 8))) (ci 64));
                clet CT_I32 "cs" (cshr (cmul (cv "dot") (ccall "ptlf_d_mant_poly3" [ccast CT_I32 (cand (cv "rs") (ci 255))])) (ci 13));
                CS_Expr (ccall "ptlf_d_acc_merge" [caddr (cidx (cv "s_sum") (cv "idx")); caddr (cidx (cv "s_q") (cv "idx")); cv "cs"; cv "cq"])
              ]
            ]
          ]
        ]
      ];
      CS_For (clet CT_U32 "k" (cu 0)) (clt (cv "k") (cu 8)) (CS_Expr (cpreinc (cv "k"))) [
        clet CT_U32 "idx" (cadd (cmul (cv "k") (cu 32)) (cv "lane"));
        clet CT_U32 "ti" (cshr (cv "idx") (ci 4));
        clet CT_U32 "ri" (cand (cv "idx") (cu 15));
        clet CT_U32 "t" (cadd (cv "t0") (cv "ti"));
        clet CT_U32 "r" (cadd (cv "r0") (cv "ri"));
        cif (cland (clt (cv "t") (cv "n_tokens")) (clt (cv "r") (cv "n_rows"))) [
          clet CT_U16 "raw" (ccall "ptlf_d_acc_finish" [cidx (cv "s_sum") (cv "idx"); cidx (cv "s_q") (cv "idx")]);
          clet CT_U16 "sc" (ctern (cv "row_scales") (ccall "ptlf_d_mul" [cv "s_T"; cidx (cv "row_scales") (cv "r")]) (cv "s_T"));
          cset (cidx (cv "dst") (cadd (cmul (cv "t") (cv "n_rows")) (cv "r")))
               (ccall "ptlf_d_mul" [cv "sc"; ccall "ptlf_d_mul" [cv "had5_scale"; cv "raw"]])
        ]
      ]
    ] [
      CS_Expr (ccast CT_Void (cv "dst"));
      CS_Expr (ccast CT_Void (cv "w_i8"));
      CS_Expr (ccast CT_Void (cv "w_scales"));
      CS_Expr (ccast CT_Void (cv "row_scales"));
      CS_Expr (ccast CT_Void (cv "x_i8"));
      CS_Expr (ccast CT_Void (cv "x_scales"));
      CS_Expr (ccast CT_Void (cv "s_T"));
      CS_Expr (ccast CT_Void (cv "had5_scale"));
      CS_Expr (ccast CT_Void (cv "n_rows"));
      CS_Expr (ccast CT_Void (cv "n_tokens"));
      CS_Expr (ccast CT_Void (cv "nb"))
    ]
  ].

(* Softmax: 1 warp per row, pure-integer max, exp, warp-sum, optional attn_sinks, div *)
Definition fn_k_softmax : cdecl :=
  CD_GlobalFn "ptlf_cuda_softmax_kernel"
    [(p_u16, "dst"); (cp_u16, "x"); (cp_u16, "attn_sinks"); (CT_U32, "n_rows"); (CT_U32, "n_cols")] [
    CS_SharedArr CT_U16 "s_denom" [1%nat];
    clet CT_U32 "row" (cfield (cv "blockIdx") "x");
    clet CT_U32 "lane" (cand (cfield (cv "threadIdx") "x") (cu 31));
    cif (clor (cge (cv "row") (cv "n_rows")) (ceq (cv "n_cols") (cu 0))) [cret0];
    clet cp_u16 "px" (cadd (cv "x") (cmul (cv "row") (cv "n_cols")));
    clet p_u16 "pd" (cadd (cv "dst") (cmul (cv "row") (cv "n_cols")));
    clet CT_U16 "m" (ctern (cv "attn_sinks") (cidx (cv "attn_sinks") (cv "row")) (cidx (cv "px") (ci 0)));
    CS_For (clet CT_U32 "i" (cv "lane")) (clt (cv "i") (cv "n_cols")) (caddset (cv "i") (cu 32)) [
      cif (ccall "ptlf_d_gt" [cidx (cv "px") (cv "i"); cv "m"]) [
        cset (cv "m") (cidx (cv "px") (cv "i"))
      ]
    ];
    CS_For (clet CT_Int "stride" (ci 16)) (cge (cv "stride") (ci 1)) (cshrset (cv "stride") (ci 1)) [
      clet CT_U16 "om" (ccast CT_U16 (ccall "__shfl_xor_sync" [full_warp_mask; ccast CT_I32 (cv "m"); cv "stride"]));
      cif (ccall "ptlf_d_gt" [cv "om"; cv "m"]) [
        cset (cv "m") (cv "om")
      ]
    ];
    clet CT_I32 "acc_s" (ci 0);
    clet CT_I32 "acc_q" (ci 0);
    CS_For (clet CT_U32 "i" (cv "lane")) (clt (cv "i") (cv "n_cols")) (caddset (cv "i") (cu 32)) [
      clet CT_U16 "ex" (ccall "ptlf_d_exp" [ccall "ptlf_d_sub" [cidx (cv "px") (cv "i"); cv "m"]]);
      cset (cidx (cv "pd") (cv "i")) (cv "ex");
      CS_Expr (ccall "ptlf_d_add_to_acc" [caddr (cv "acc_s"); caddr (cv "acc_q"); cv "ex"])
    ];
    cif (cland (cv "attn_sinks") (ceq (cv "lane") (cu 0))) [
      CS_Expr (ccall "ptlf_d_add_to_acc"
        [caddr (cv "acc_s"); caddr (cv "acc_q");
         ccall "ptlf_d_exp" [ccall "ptlf_d_sub" [cidx (cv "attn_sinks") (cv "row"); cv "m"]]])
    ];
    CS_Expr (ccall "ptlf_d_warp_reduce_acc" [caddr (cv "acc_s"); caddr (cv "acc_q")]);
    cif (ceq (cv "lane") (cu 0)) [
      cset (cidx (cv "s_denom") (ci 0)) (ccall "ptlf_d_acc_finish" [cv "acc_s"; cv "acc_q"])
    ];
    CS_Expr (ccall "__syncthreads" []);
    clet CT_U16 "denom" (cidx (cv "s_denom") (ci 0));
    CS_For (clet CT_U32 "i" (cv "lane")) (clt (cv "i") (cv "n_cols")) (caddset (cv "i") (cu 32)) [
      cset (cidx (cv "pd") (cv "i")) (ccall "ptlf_d_div" [cidx (cv "pd") (cv "i"); cv "denom"])
    ]
  ].

(* Pure-integer m7-state AdamW update: 1 thread per 32-element block *)
Definition fn_k_adamw_m7 : cdecl :=
  CD_GlobalFn "ptlf_cuda_adamw_m7_kernel"
    [(p_u16, "w"); (p_u16, "m_scales"); (p_u8, "m_qs");
     (p_u16, "v_scales"); (p_u8, "v_qs"); (cp_u16, "g");
     (CT_U16, "lr"); (CT_U16, "b1"); (CT_U16, "b2");
     (CT_U16, "inv_1mb1t"); (CT_U16, "inv_1mb2t");
     (CT_U16, "eps"); (CT_U16, "wd");
     (CT_U32, "n"); (CT_U32, "n_blocks")] [
    clet CT_U32 "b" grid_idx_1d;
    cif (cge (cv "b") (cv "n_blocks")) [cret0];
    clet CT_U32 "off" (cmul (cv "b") (cu 32));
    clet CT_U32 "rem" (csub (cv "n") (cv "off"));
    clet CT_U32 "len" (ctern (clt (cv "rem") (cu 32)) (cv "rem") (cu 32));
    clet CT_U16 "omb1" (ccall "ptlf_d_sub" [cv "PTLF_ONE16"; cv "b1"]);
    clet CT_U16 "omb2" (ccall "ptlf_d_sub" [cv "PTLF_ONE16"; cv "b2"]);
    CS_DeclArr false false CT_U16 "mb" [32%nat] None;
    CS_DeclArr false false CT_U16 "vb" [32%nat] None;
    clet CT_U16 "ms_in" (cidx (cv "m_scales") (cv "b"));
    clet CT_U16 "vs_in" (cidx (cv "v_scales") (cv "b"));
    clet CT_U16 "ms_out" (ci 0);
    clet CT_U16 "vs_out" (ci 0);
    CS_For (clet CT_U32 "i" (cu 0)) (clt (cv "i") (cv "len")) (CS_Expr (cpreinc (cv "i"))) [
      clet CT_U32 "pos" (cadd (cv "off") (cv "i"));
      clet CT_U16 "mi_prev" (ctern (cv "ms_in") (ccall "ptlf_d_m7_dequant" [cv "ms_in"; cidx (cv "m_qs") (cv "pos")]) (ci 0));
      clet CT_U16 "vi_prev" (ctern (cv "vs_in") (ccall "ptlf_d_m7_dequant" [cv "vs_in"; cidx (cv "v_qs") (cv "pos")]) (ci 0));
      clet CT_U16 "gi" (cidx (cv "g") (cv "pos"));
      clet CT_U16 "mi" (ccall "ptlf_d_add" [ccall "ptlf_d_mul" [cv "b1"; cv "mi_prev"]; ccall "ptlf_d_mul" [cv "omb1"; cv "gi"]]);
      clet CT_U16 "vi" (ccall "ptlf_d_add" [ccall "ptlf_d_mul" [cv "b2"; cv "vi_prev"];
                                            ccall "ptlf_d_mul" [cv "omb2"; ccall "ptlf_d_mul" [cv "gi"; cv "gi"]]]);
      cset (cidx (cv "mb") (cv "i")) (cv "mi");
      cset (cidx (cv "vb") (cv "i")) (cv "vi");
      clet CT_U16 "rm" (ccall "ptlf_d_code_r" [cv "mi"]);
      cif (cgt (cv "rm") (cv "ms_out")) [cset (cv "ms_out") (cv "rm")];
      clet CT_U16 "rv" (ccall "ptlf_d_code_r" [cv "vi"]);
      cif (cgt (cv "rv") (cv "vs_out")) [cset (cv "vs_out") (cv "rv")];
      clet CT_U16 "m_hat" (ccall "ptlf_d_mul" [cv "mi"; cv "inv_1mb1t"]);
      clet CT_U16 "v_hat" (ccall "ptlf_d_mul" [cv "vi"; cv "inv_1mb2t"]);
      clet CT_U16 "upd" (ccall "ptlf_d_mul" [cv "m_hat"; ccall "ptlf_d_rsqrt" [ccall "ptlf_d_add" [cv "v_hat"; cv "eps"]]]);
      cif (cv "wd") [
        cset (cv "upd") (ccall "ptlf_d_add" [cv "upd"; ccall "ptlf_d_mul" [cv "wd"; cidx (cv "w") (cv "pos")]])
      ];
      cset (cidx (cv "w") (cv "pos")) (ccall "ptlf_d_sub" [cidx (cv "w") (cv "pos"); ccall "ptlf_d_mul" [cv "lr"; cv "upd"]])
    ];
    cset (cidx (cv "m_scales") (cv "b")) (cv "ms_out");
    cset (cidx (cv "v_scales") (cv "b")) (cv "vs_out");
    CS_For (clet CT_U32 "i" (cu 0)) (clt (cv "i") (cv "len")) (CS_Expr (cpreinc (cv "i"))) [
      clet CT_U32 "pos" (cadd (cv "off") (cv "i"));
      cset (cidx (cv "m_qs") (cv "pos")) (ccall "ptlf_d_m7_quant" [cv "ms_out"; cidx (cv "mb") (cv "i")]);
      cset (cidx (cv "v_qs") (cv "pos")) (ccall "ptlf_d_m7_quant" [cv "vs_out"; cidx (cv "vb") (cv "i")])
    ]
  ].

Definition fn_d_shift_rung : cdecl :=
  CD_DeviceInlineFn CT_U16 "ptlf_d_shift_rung" [(CT_I32, "dq"); (CT_U16, "c")] [
    clet CT_U16 "r" (ccall "ptlf_d_code_r" [cv "c"]);
    cif (ceq (cv "r") (ci 0)) [cret (ci 0)];
    clet CT_I32 "r2" (cadd (ccast CT_I32 (cv "r")) (cmul (cv "dq") (cv "PTLF_RUNGS16")));
    clet CT_U16 "rc" (ccast CT_U16 (ctern (clt (cv "r2") (ci 1)) (ci 1)
                                          (ctern (cgt (cv "r2") (cv "PTLF_CODE_MAX16")) (cv "PTLF_CODE_MAX16") (cv "r2"))));
    cret (ctern (ccall "ptlf_d_code_neg" [cv "c"]) (ccast CT_U16 (cor (cv "PTLF_SIGN16") (cv "rc"))) (cv "rc"))
  ].

Definition fn_k_max_r : cdecl :=
  CD_GlobalFn "ptlf_cuda_max_r_kernel" [
    (CT_Ptr false CT_U32, "out_max");
    (cp_u16, "data");
    (CT_Size, "n")
  ] [
    clet CT_Size "idx" (cadd (cmul (ccast CT_Size (cfield (cv "blockIdx") "x")) (ccast CT_Size (cfield (cv "blockDim") "x")))
                              (ccast CT_Size (cfield (cv "threadIdx") "x")));
    clet CT_Size "stride" (cmul (ccast CT_Size (cfield (cv "gridDim") "x")) (ccast CT_Size (cfield (cv "blockDim") "x")));
    clet CT_U32 "mx" (cu 0);
    CS_For (clet CT_Size "i" (cv "idx")) (clt (cv "i") (cv "n")) (caddset (cv "i") (cv "stride")) [
      clet CT_U32 "rv" (ccast CT_U32 (ccall "ptlf_d_code_r" [cidx (cv "data") (cv "i")]));
      cif (cgt (cv "rv") (cv "mx")) [cset (cv "mx") (cv "rv")]
    ];
    CS_For (clet CT_Int "d" (ci 16)) (cge (cv "d") (ci 1)) (cshrset (cv "d") (ci 1)) [
      clet CT_U32 "p" (ccall "__shfl_xor_sync" [full_warp_mask; cv "mx"; cv "d"]);
      cif (cgt (cv "p") (cv "mx")) [cset (cv "mx") (cv "p")]
    ];
    cif (ceq (cand (cfield (cv "threadIdx") "x") (cu 31)) (cu 0)) [
      CS_Expr (ccall "atomicMax" [cv "out_max"; cv "mx"])
    ]
  ].

Definition fn_k_pack_weights : cdecl :=
  CD_GlobalFn "ptlf_cuda_pack_weights_kernel" [
    (CT_Ptr false CT_I8, "dst_i8");
    (p_u16, "dst_scales");
    (p_u16, "dst_row_scales");
    (cp_u16, "src");
    (cp_u16, "gamma");
    (cp_i8, "level_i8");
    (CT_U16, "s_T");
    (CT_U32, "n_rows");
    (CT_U32, "n_cols");
    (CT_U32, "nb");
    (CT_Int, "B")
  ] [
    clet CT_U32 "r" (cfield (cv "blockIdx") "x");
    cif (cge (cv "r") (cv "n_rows")) [cret0];
    clet CT_U32 "tid" (cfield (cv "threadIdx") "x");
    clet CT_U32 "warp" (cshr (cv "tid") (cu 5));
    clet CT_U32 "lane" (cand (cv "tid") (cu 31));
    clet CT_Size "row_off" (cmul (ccast CT_Size (cv "r")) (ccast CT_Size (cv "n_cols")));
    CS_SharedArr CT_U32 "smax" [8%nat];
    CS_SharedArr CT_U16 "s_r_sh" [1%nat];
    clet CT_U32 "rmax" (cu 0);
    CS_For (clet CT_U32 "c" (cv "tid")) (clt (cv "c") (cv "n_cols")) (caddset (cv "c") (cu 256)) [
      clet CT_U16 "v" (cidx (cv "src") (cadd (cv "row_off") (ccast CT_Size (cv "c"))));
      cif (cne (cv "gamma") (cv "NULL")) [
        cset (cv "v") (ccall "ptlf_d_mul" [cv "v"; cidx (cv "gamma") (cv "c")])
      ];
      cset (cv "v") (ccall "ptlf_d_div" [cv "v"; cv "s_T"]);
      clet CT_U32 "rv" (ccast CT_U32 (ccall "ptlf_d_code_r" [cv "v"]));
      cif (cgt (cv "rv") (cv "rmax")) [cset (cv "rmax") (cv "rv")]
    ];
    CS_For (clet CT_Int "d" (ci 16)) (cge (cv "d") (ci 1)) (cshrset (cv "d") (ci 1)) [
      clet CT_U32 "p" (ccall "__shfl_xor_sync" [full_warp_mask; cv "rmax"; cv "d"]);
      cif (cgt (cv "p") (cv "rmax")) [cset (cv "rmax") (cv "p")]
    ];
    cif (ceq (cv "lane") (cu 0)) [
      cset (cidx (cv "smax") (cv "warp")) (cv "rmax")
    ];
    CS_Expr (ccall "__syncthreads" []);
    cif (ceq (cv "tid") (cu 0)) [
      clet CT_U32 "bm" (cu 0);
      CS_For (clet CT_Int "w" (ci 0)) (clt (cv "w") (ci 8)) (CS_Expr (cpreinc (cv "w"))) [
        cif (cgt (cidx (cv "smax") (cv "w")) (cv "bm")) [
          cset (cv "bm") (cidx (cv "smax") (cv "w"))
        ]
      ];
      clet CT_U16 "sr" (ccall "ptlf_d_add" [ccast CT_U16 (cv "bm"); cv "PTLF_ONE16"]);
      cset (cidx (cv "dst_row_scales") (cv "r")) (cv "sr");
      cset (cidx (cv "s_r_sh") (ci 0)) (cv "sr")
    ];
    CS_Expr (ccall "__syncthreads" []);
    clet CT_U16 "s_r" (cidx (cv "s_r_sh") (ci 0));
    clet CT_I32 "stride" (cmul (ci 16) (cshl (ci 1) (csub (ci 7) (cv "B"))));
    clet CT_I32 "lvls" (csub (cshl (ci 1) (cv "B")) (ci 1));
    clet CT_I32 "half_stride" (cshr (cv "stride") (ci 1));
    clet CT_Size "row_blk" (cmul (ccast CT_Size (cv "r")) (ccast CT_Size (cv "nb")));
    CS_For (clet CT_U32 "b" (cv "warp")) (clt (cv "b") (cv "nb")) (caddset (cv "b") (cu 8)) [
      clet CT_U32 "off" (cmul (cv "b") (cu 32));
      clet CT_U32 "rem" (csub (cv "n_cols") (cv "off"));
      clet CT_U32 "len" (ctern (clt (cv "rem") (cu 32)) (cv "rem") (cu 32));
      clet CT_U32 "si" (cv "lane");
      cif (clt (cv "len") (cu 32)) [
        clet CT_U32 "period" (cmul (cu 2) (cv "len"));
        clet CT_U32 "m" (cmod (cv "lane") (cv "period"));
        cset (cv "si") (ctern (clt (cv "m") (cv "len")) (cv "m") (csub (csub (cv "period") (cu 1)) (cv "m")))
      ];
      clet CT_U32 "col" (cadd (cv "off") (cv "si"));
      clet CT_U16 "v" (cidx (cv "src") (cadd (cv "row_off") (ccast CT_Size (cv "col"))));
      cif (cne (cv "gamma") (cv "NULL")) [
        cset (cv "v") (ccall "ptlf_d_mul" [cv "v"; cidx (cv "gamma") (cv "col")])
      ];
      cset (cv "v") (ccall "ptlf_d_div" [ccall "ptlf_d_div" [cv "v"; cv "s_T"]; cv "s_r"]);
      cif (cne (cand (cshr (cu 2272753800) (cv "lane")) (cu 1)) (cu 0)) [
        cset (cv "v") (ccall "ptlf_d_neg" [cv "v"])
      ];
      CS_For (clet CT_Int "d" (ci 1)) (clt (cv "d") (ci 32)) (cset (cv "d") (cshl (cv "d") (ci 1))) [
        clet CT_U16 "partner" (ccast CT_U16 (ccall "__shfl_xor_sync" [full_warp_mask; ccast CT_U32 (cv "v"); cv "d"]));
        cset (cv "v") (ctern (ceq (cand (cv "lane") (ccast CT_U32 (cv "d"))) (cu 0))
                             (ccall "ptlf_d_add" [cv "v"; cv "partner"])
                             (ccall "ptlf_d_sub" [cv "partner"; cv "v"]))
      ];
      cset (cv "v") (ccall "ptlf_d_shift_rung" [ci (-3); cv "v"]);
      cif (clt (cv "len") (cu 32)) [
        clet CT_U16 "ts" (ccall "ptlf_d_sqrt" [ccall "ptlf_d_div" [ccall "ptlf_d_of_pos_int" [ccast CT_I32 (cv "len")];
                                                                   ccall "ptlf_d_of_pos_int" [ci 32]]]);
        cset (cv "v") (ccall "ptlf_d_mul" [cv "v"; cv "ts"])
      ];
      clet CT_U32 "sc32" (ccast CT_U32 (ccall "ptlf_d_code_r" [cv "v"]));
      CS_For (clet CT_Int "d" (ci 16)) (cge (cv "d") (ci 1)) (cshrset (cv "d") (ci 1)) [
        clet CT_U32 "p" (ccall "__shfl_xor_sync" [full_warp_mask; cv "sc32"; cv "d"]);
        cif (cgt (cv "p") (cv "sc32")) [cset (cv "sc32") (cv "p")]
      ];
      clet CT_U16 "sc" (ccast CT_U16 (cv "sc32"));
      cif (ceq (cv "lane") (cu 0)) [
        cset (cidx (cv "dst_scales") (cadd (cv "row_blk") (ccast CT_Size (cv "b")))) (cv "sc")
      ];
      clet CT_U16 "rv" (ccall "ptlf_d_code_r" [cv "v"]);
      clet CT_I8 "v8" (ci 0);
      cif (cland (cne (cv "sc") (ci 0)) (cne (cv "rv") (ci 0))) [
        clet CT_I32 "delta" (ctern (cle (cv "sc") (cv "rv")) (ci 0) (ccast CT_I32 (csub (cv "sc") (cv "rv"))));
        clet CT_I32 "idx" (cdiv (cadd (cv "delta") (cv "half_stride")) (cv "stride"));
        cif (clt (cv "idx") (cv "lvls")) [
          clet CT_I8 "mag" (cidx (cv "level_i8") (csub (cv "lvls") (cv "idx")));
          cset (cv "v8") (ctern (ccall "ptlf_d_code_neg" [cv "v"]) (ccast CT_I8 (cneg (cv "mag"))) (cv "mag"))
        ]
      ];
      cset (cidx (cv "dst_i8") (cadd (cmul (cadd (cv "row_blk") (ccast CT_Size (cv "b"))) (ccast CT_Size (cu 32))) (ccast CT_Size (cv "lane")))) (cv "v8")
    ]
  ].

(* Pure-integer FlashAttention: tiled online-softmax (B_c = 32, O(1) shared memory). *)
(* Grid: (n_head, n_tokens), Block: 32 (1 warp per (token, head)), supports hd <= 256. *)
Definition fn_k_flash_attn : cdecl :=
  CD_GlobalFn "ptlf_cuda_flash_attn_kernel" [
    (p_u16, "dst");
    (cp_u16, "q");
    (cp_u16, "k");
    (cp_u16, "v");
    (cp_u32, "c_start");
    (cp_u32, "c_len");
    (cp_u16, "attn_sinks");
    (CT_U16, "attn_scale");
    (CT_U32, "n_tokens");
    (CT_U32, "n_head");
    (CT_U32, "n_head_kv");
    (CT_U32, "hd")
  ] [
    clet CT_U32 "h" (cfield (cv "blockIdx") "x");
    clet CT_U32 "t" (cfield (cv "blockIdx") "y");
    cif (clor (cge (cv "h") (cv "n_head")) (cge (cv "t") (cv "n_tokens"))) [cret0];
    clet CT_U32 "lane" (cfield (cv "threadIdx") "x");
    clet CT_U32 "kv_group" (cdiv (cv "n_head") (cv "n_head_kv"));
    clet CT_U32 "kh" (cdiv (cv "h") (cv "kv_group"));
    clet CT_U32 "q_dim" (cmul (cv "n_head") (cv "hd"));
    clet CT_U32 "kv_dim" (cmul (cv "n_head_kv") (cv "hd"));
    clet CT_U32 "cs" (cidx (cv "c_start") (cv "t"));
    clet CT_U32 "n_ctx" (cidx (cv "c_len") (cv "t"));
    clet CT_U32 "n_regs" (cdiv (cadd (cv "hd") (cu 31)) (cu 32));
    CS_SharedArr CT_U16 "s_scores" [32%nat];
    CS_SharedArr CT_U16 "s_probs"  [32%nat];
    CS_DeclArr false false CT_U16 "q_reg" [8%nat] None;
    CS_DeclArr false false CT_U16 "o_reg" [8%nat] None;
    clet CT_Size "q_base" (cadd (cmul (ccast CT_Size (cv "t")) (ccast CT_Size (cv "q_dim")))
                                (cmul (ccast CT_Size (cv "h")) (ccast CT_Size (cv "hd"))));
    CS_For (clet CT_U32 "ri" (cu 0)) (clt (cv "ri") (cv "n_regs")) (CS_Expr (cpreinc (cv "ri"))) [
      clet CT_U32 "d" (cadd (cmul (cv "ri") (cu 32)) (cv "lane"));
      cset (cidx (cv "q_reg") (cv "ri")) (ctern (clt (cv "d") (cv "hd")) (cidx (cv "q") (cadd (cv "q_base") (ccast CT_Size (cv "d")))) (ci 0));
      cset (cidx (cv "o_reg") (cv "ri")) (ci 0)
    ];
    clet CT_Int "has_m" (ci 0);
    clet CT_U16 "m_cur" (ci 0);
    clet CT_U16 "l_cur" (ci 0);
    cif (cne (cv "attn_sinks") (cv "NULL")) [
      cset (cv "has_m") (ci 1);
      cset (cv "m_cur") (cidx (cv "attn_sinks") (cv "h"));
      cset (cv "l_cur") (cv "PTLF_ONE16")
    ];
    CS_For (clet CT_U32 "c0" (cu 0)) (clt (cv "c0") (cv "n_ctx")) (caddset (cv "c0") (cu 32)) [
      clet CT_U32 "rem" (csub (cv "n_ctx") (cv "c0"));
      clet CT_U32 "tile_n" (ctern (clt (cv "rem") (cu 32)) (cv "rem") (cu 32));
      CS_For (clet CT_U32 "j" (cu 0)) (clt (cv "j") (cv "tile_n")) (CS_Expr (cpreinc (cv "j"))) [
        clet CT_Size "k_base" (cadd (cmul (ccast CT_Size (cadd (cadd (cv "cs") (cv "c0")) (cv "j"))) (ccast CT_Size (cv "kv_dim")))
                                    (cmul (ccast CT_Size (cv "kh")) (ccast CT_Size (cv "hd"))));
        clet CT_I32 "dsum" (ci 0);
        clet CT_I32 "dq" (ci 0);
        CS_For (clet CT_U32 "ri" (cu 0)) (clt (cv "ri") (cv "n_regs")) (CS_Expr (cpreinc (cv "ri"))) [
          clet CT_U32 "d" (cadd (cmul (cv "ri") (cu 32)) (cv "lane"));
          cif (clt (cv "d") (cv "hd")) [
            clet CT_U16 "kv" (cidx (cv "k") (cadd (cv "k_base") (ccast CT_Size (cv "d"))));
            CS_Expr (ccall "ptlf_d_add_to_acc" [caddr (cv "dsum"); caddr (cv "dq"); ccall "ptlf_d_mul" [cidx (cv "q_reg") (cv "ri"); cv "kv"]])
          ]
        ];
        CS_Expr (ccall "ptlf_d_warp_reduce_acc" [caddr (cv "dsum"); caddr (cv "dq")]);
        cif (ceq (cv "lane") (cu 0)) [
          cset (cidx (cv "s_scores") (cv "j")) (ccall "ptlf_d_mul" [cv "attn_scale"; ccall "ptlf_d_acc_finish" [cv "dsum"; cv "dq"]])
        ]
      ];
      CS_Expr (ccall "__syncwarp" [full_warp_mask]);
      clet CT_U16 "m_tile" (cidx (cv "s_scores") (ci 0));
      CS_For (clet CT_U32 "j" (cu 1)) (clt (cv "j") (cv "tile_n")) (CS_Expr (cpreinc (cv "j"))) [
        cif (ccall "ptlf_d_gt" [cidx (cv "s_scores") (cv "j"); cv "m_tile"]) [
          cset (cv "m_tile") (cidx (cv "s_scores") (cv "j"))
        ]
      ];
      clet CT_U16 "m_new" (ctern (clor (ceq (cv "has_m") (ci 0)) (ccall "ptlf_d_gt" [cv "m_tile"; cv "m_cur"])) (cv "m_tile") (cv "m_cur"));
      clet CT_U16 "alpha" (ctern (cv "has_m") (ccall "ptlf_d_exp" [ccall "ptlf_d_sub" [cv "m_cur"; cv "m_new"]]) (ci 0));
      clet CT_U16 "p_lane" (ctern (clt (cv "lane") (cv "tile_n"))
                                  (ccall "ptlf_d_exp" [ccall "ptlf_d_sub" [cidx (cv "s_scores") (cv "lane"); cv "m_new"]])
                                  (ci 0));
      cset (cidx (cv "s_probs") (cv "lane")) (cv "p_lane");
      CS_Expr (ccall "__syncwarp" [full_warp_mask]);
      clet CT_I32 "lsum" (ci 0);
      clet CT_I32 "lq" (ci 0);
      CS_Expr (ccall "ptlf_d_add_to_acc" [caddr (cv "lsum"); caddr (cv "lq"); cv "p_lane"]);
      CS_Expr (ccall "ptlf_d_warp_reduce_acc" [caddr (cv "lsum"); caddr (cv "lq")]);
      clet CT_U16 "l_tile" (ccall "ptlf_d_acc_finish" [cv "lsum"; cv "lq"]);
      clet CT_U16 "l_new" (ctern (cv "has_m") (ccall "ptlf_d_add" [ccall "ptlf_d_mul" [cv "l_cur"; cv "alpha"]; cv "l_tile"]) (cv "l_tile"));
      CS_For (clet CT_U32 "ri" (cu 0)) (clt (cv "ri") (cv "n_regs")) (CS_Expr (cpreinc (cv "ri"))) [
        clet CT_U32 "d" (cadd (cmul (cv "ri") (cu 32)) (cv "lane"));
        cif (clt (cv "d") (cv "hd")) [
          clet CT_I32 "osum" (ci 0);
          clet CT_I32 "oq" (ci 0);
          cif (cv "has_m") [
            CS_Expr (ccall "ptlf_d_add_to_acc" [caddr (cv "osum"); caddr (cv "oq"); ccall "ptlf_d_mul" [cidx (cv "o_reg") (cv "ri"); cv "alpha"]])
          ];
          CS_For (clet CT_U32 "j" (cu 0)) (clt (cv "j") (cv "tile_n")) (CS_Expr (cpreinc (cv "j"))) [
            clet CT_Size "v_idx" (cadd (cadd (cmul (ccast CT_Size (cadd (cadd (cv "cs") (cv "c0")) (cv "j"))) (ccast CT_Size (cv "kv_dim")))
                                             (cmul (ccast CT_Size (cv "kh")) (ccast CT_Size (cv "hd"))))
                                       (ccast CT_Size (cv "d")));
            CS_Expr (ccall "ptlf_d_add_to_acc" [caddr (cv "osum"); caddr (cv "oq"); ccall "ptlf_d_mul" [cidx (cv "s_probs") (cv "j"); cidx (cv "v") (cv "v_idx")]])
          ];
          cset (cidx (cv "o_reg") (cv "ri")) (ccall "ptlf_d_acc_finish" [cv "osum"; cv "oq"])
        ]
      ];
      cset (cv "m_cur") (cv "m_new");
      cset (cv "l_cur") (cv "l_new");
      cset (cv "has_m") (ci 1)
    ];
    CS_For (clet CT_U32 "ri" (cu 0)) (clt (cv "ri") (cv "n_regs")) (CS_Expr (cpreinc (cv "ri"))) [
      clet CT_U32 "d" (cadd (cmul (cv "ri") (cu 32)) (cv "lane"));
      cif (clt (cv "d") (cv "hd")) [
        cset (cidx (cv "dst") (cadd (cv "q_base") (ccast CT_Size (cv "d")))) (ccall "ptlf_d_div" [cidx (cv "o_reg") (cv "ri"); cv "l_cur"])
      ]
    ]
  ].

(* --------------------------------------------------------------------- *)
(* 4. Complete CUDA Header AST and Machine-Checked Purity Proofs         *)
(* --------------------------------------------------------------------- *)

Definition ptlf_cuda_ast : list cdecl := [
  CD_Comment "SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0";
  CD_Comment "Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF.";
  CD_Comment "Generated by docs/ptlf-spec/ptlf_ccuda.v from ptlf_cuda_proofs.v. Do not edit.";
  CD_Comment "Pure-integer CUDA PTLF16 device primitives and kernels (zero float, zero double, zero int64_t).";
  CD_PragmaOnce;
  CD_Include true "stdint.h";
  CD_Include true "stddef.h";
  CD_IfDef "defined(__CUDACC__)" [
    CD_Include true "mma.h"
  ] [];
  CD_IfDef "!defined(PTLF_BIAS16)" [
    CD_Define "PTLF_RUNGS16"    (ci 256);
    CD_Define "PTLF_BIAS16"     (ci 16384);
    CD_Define "PTLF_SIGN16"     (ci 32768);
    CD_Define "PTLF_CODE_MAX16" (ci 32767);
    CD_Define "PTLF_ONE16"      (ci 16384);
    CD_Define "PTLF_ADD_CUTOFF" (ci 14);
    CD_Define "PTLF_INV_LN_T16" (ci 16592)
  ] [];
  fn_d_code_r;
  fn_d_code_neg;
  fn_d_neg;
  fn_d_mul;
  fn_d_div;
  fn_d_shift_rung;
  fn_d_sqrt;
  fn_d_rsqrt;
  fn_d_mant_poly3;
  fn_d_scale_down_binexp;
  fn_d_inv_q_binexp;
  fn_d_acc_merge;
  fn_d_encode_mant;
  fn_d_acc_finish;
  fn_d_add_to_acc;
  fn_d_add;
  fn_d_sub;
  fn_d_of_pos_int;
  fn_d_exp;
  fn_d_ln;
  fn_d_sigmoid;
  fn_d_silu;
  fn_d_swiglu;
  fn_d_gt;
  fn_d_warp_reduce_acc;
  fn_d_bam_sincos;
  fn_d_m7_dequant;
  fn_d_m7_quant;
  fn_k_mul;
  fn_k_add;
  fn_k_sub;
  fn_k_swiglu;
  fn_k_rmsnorm;
  fn_k_rope_bam;
  fn_k_m_gemv_dp4a;
  fn_k_m_gemm_dp4a;
  fn_k_m_gemm_wmma;
  fn_k_softmax;
  fn_k_adamw_m7;
  fn_k_max_r;
  fn_k_pack_weights;
  fn_k_flash_attn
].

Theorem ptlf_cuda_pure_int : decls_pure_int ptlf_cuda_ast = true.
Proof.
  vm_compute. reflexivity.
Qed.

Theorem ptlf_cuda_no_float : decls_no_float ptlf_cuda_ast = true.
Proof.
  vm_compute. reflexivity.
Qed.

Definition ptlf_ccuda_files : list (string * string) :=
  [ ("ptlf_cuda.cuh", print_header ptlf_cuda_ast) ].

Ltac2 rec str_len (s : constr) : int :=
  match! s with
  | EmptyString => 0
  | String _ ?r => Int.add 1 (str_len r)
  end.

Ltac2 ascii_code (a : constr) : int :=
  match! a with
  | Ascii ?b0 ?b1 ?b2 ?b3 ?b4 ?b5 ?b6 ?b7 =>
      let bit b k := match! b with true => k | false => 0 end in
      Int.add (bit b0 1)
        (Int.add (bit b1 2)
          (Int.add (bit b2 4)
            (Int.add (bit b3 8)
              (Int.add (bit b4 16)
                (Int.add (bit b5 32)
                  (Int.add (bit b6 64) (bit b7 128)))))))
  end.

Ltac2 rec str_fill (buf : string) (i : int) (s : constr) : unit :=
  match! s with
  | EmptyString => ()
  | String ?a ?r =>
      String.set buf i (Char.of_int (ascii_code a));
      str_fill buf (Int.add i 1) r
  end.

Ltac2 to_ltac2_string (s : constr) : string :=
  let buf := String.make (str_len s) (Char.of_int 32) in
  str_fill buf 0 s;
  buf.

Ltac2 rec emit_files (l : constr) : unit :=
  match! l with
  | nil => ()
  | (?path, ?text) :: ?r =>
      Message.print (Message.of_string
        (String.app "@@FILE " (to_ltac2_string path)));
      Message.print (Message.of_string (to_ltac2_string text));
      emit_files r
  end.

Goal True.
Proof.
  emit_files (Std.eval_vm None constr:(ptlf_ccuda_files)).
  exact Logic.I.
Qed.
