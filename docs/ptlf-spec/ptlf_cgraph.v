(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_cgraph.v -- Emit C11/C++17 ggml_cgraph builder and multi-threaded*)
(*                  SIMD PTLF16/m7/mB ops from typed Rocq C-AST.         *)
(*                                                                       *)
(* Outputs (via @@FILE markers):                                         *)
(*   ptlf_graph.h -- ggml_cgraph builders for PTLF16 elementwise ops,    *)
(*                   multi-threaded SIMD GEMM/GEMV, radix KV attention,  *)
(*                   and full LLaMA/Qwen2/Gemma4/MoE transformer graph.  *)
(* ===================================================================== *)

From Stdlib Require Import List ZArith Bool String Ascii.
From PTLF Require Import ptlf_trib ptlf16 ptlf_hadamard ptlf_mformats
                         ptlf_quant ptlf_ops ptlf_kernels
                         ptlf_graph_ffn ptlf_graph_attn ptlf_radix_kv
                         ptlf_moe ptlf_cast.
From Ltac2 Require Import Ltac2.
Import ListNotations.

Open Scope string_scope.
Open Scope Z_scope.

(* --------------------------------------------------------------------- *)
(* 1. Concise AST Builders                                               *)
(* --------------------------------------------------------------------- *)

Local Definition P  (t : ctype) := CT_Ptr false t.
Local Definition CP (t : ctype) := CT_Ptr true t.

Local Definition ty_ten    := CT_Struct "ggml_tensor".
Local Definition ty_ctx    := CT_Struct "ggml_context".
Local Definition p_ten     := P ty_ten.
Local Definition cp_ten    := CP ty_ten.
Local Definition p_ctx     := P ty_ctx.
Local Definition p_void    := P CT_Void.
Local Definition p_u16     := P CT_U16.
Local Definition cp_u16    := CP CT_U16.
Local Definition p_u8      := P CT_U8.
Local Definition cp_u8     := CP CT_U8.
Local Definition p_i8      := P CT_I8.
Local Definition cp_i8     := CP CT_I8.
Local Definition p_i16     := P CT_I16.
Local Definition cp_i16    := CP CT_I16.
Local Definition p_i32     := P CT_I32.
Local Definition cp_i32    := CP CT_I32.
Local Definition p_u32     := P CT_U32.
Local Definition cp_u32    := CP CT_U32.
Local Definition p_i64     := P CT_I64.
Local Definition p_sz      := P CT_Size.
Local Definition p_int     := P CT_Int.
Local Definition ty_intptr := CT_Named "intptr_t".
Local Definition ty_blk    := CT_Named "ptlf_m32_block_t".
Local Definition ty_blk4   := CT_Named "ptlf_m32_block4_t".
Local Definition ty_wblk   := CT_Named "ptlf_wblk_i8_t".
Local Definition ty_wblk4  := CT_Named "ptlf_wblk_u4_t".
Local Definition ty_elem   := CT_Named "ptlf_m32_elem_t".
Local Definition ty_acc    := CT_Named "ptlf_acc_t".
Local Definition ty_bacc   := CT_Named "ptlf_bucket_acc_t".
Local Definition ty_acc4   := CT_Named "ptlf_acc4_t".
Local Definition ty_acc8   := CT_Named "ptlf_acc8_t".
Local Definition ty_m7v    := CT_Named "ptlf_m7_vec_t".
Local Definition ty_qt     := CT_Named "ptlf_quant_tensor_t".
Local Definition ty_nt     := CT_Named "ptlf_native_tensor_t".
Local Definition ty_mqt    := CT_Named "ptlf_moe_quant_tensor_t".
Local Definition ty_mnt    := CT_Named "ptlf_moe_native_tensor_t".
Local Definition ty_rmsn   := CT_Named "ptlf_rmsnorm_args_t".
Local Definition ty_rope   := CT_Named "ptlf_rope_args_t".
Local Definition ty_moer   := CT_Named "ptlf_moe_route_args_t".
Local Definition ty_rm7n   := CT_Named "ptlf_radix_m7_node_t".
Local Definition ty_rm7h   := CT_Named "ptlf_radix_m7_head_t".
Local Definition ty_rp16n  := CT_Named "ptlf_radix_p16_node_t".
Local Definition ty_rp16h  := CT_Named "ptlf_radix_p16_head_t".
Local Definition ty_layer  := CT_Named "ptlf_packed_layer_t".
Local Definition ty_model  := CT_Named "ptlf_packed_model_t".

Local Definition V    := CE_Var.
Local Definition ZI   := CE_Int.
Local Definition ZU   := CE_UInt.
Local Definition CALL := CE_Call.
Local Definition IDX  := CE_Idx.
Local Definition FLD  := CE_Field.
Local Definition ARR  := CE_Arrow.
Local Definition CAST := CE_Cast.
Local Definition TERN := CE_Tern.
Local Definition SZ   := CE_Sizeof.
Local Definition SZE  := CE_SizeofE.
Local Definition IL   := CE_InitList.

Local Definition NEG  := CE_Un CU_Neg.
Local Definition NOT  := CE_Un CU_Not.
Local Definition BNOT := CE_Un CU_BitNot.
Local Definition DRF  := CE_Un CU_Deref.
Local Definition ADR  := CE_Un CU_Addr.
Local Definition INC  := CE_Un CU_PreInc.
Local Definition DEC  := CE_Un CU_PreDec.
Local Definition PINC := CE_Post true.

Local Definition ADD  := CE_Bin CB_Add.
Local Definition SUB  := CE_Bin CB_Sub.
Local Definition MUL  := CE_Bin CB_Mul.
Local Definition DIV  := CE_Bin CB_Div.
Local Definition MOD  := CE_Bin CB_Mod.
Local Definition SHL  := CE_Bin CB_Shl.
Local Definition SHR  := CE_Bin CB_Shr.
Local Definition BAND := CE_Bin CB_And.
Local Definition BOR  := CE_Bin CB_Or.
Local Definition BXOR := CE_Bin CB_Xor.
Local Definition LAND := CE_Bin CB_LAnd.
Local Definition LOR  := CE_Bin CB_LOr.
Local Definition EQ   := CE_Bin CB_Eq.
Local Definition NE   := CE_Bin CB_Ne.
Local Definition LT   := CE_Bin CB_Lt.
Local Definition LE   := CE_Bin CB_Le.
Local Definition GT   := CE_Bin CB_Gt.
Local Definition GE   := CE_Bin CB_Ge.

Local Definition DECL  (ty : ctype) (n : string) (e : cexpr) := CS_Decl false false ty n (Some e).
Local Definition CDECL (ty : ctype) (n : string) (e : cexpr) :=
  match ty with
  | CT_Ptr true _ => CS_Decl false false ty n (Some e)
  | _ => CS_Decl true false ty n (Some e)
  end.
Local Definition DECLU (ty : ctype) (n : string) := CS_Decl false false ty n None.
Local Definition DA    (ty : ctype) (n : string) (ds : list nat) := CS_DeclArr false false ty n ds None.
Local Definition DAI   (ty : ctype) (n : string) (ds : list nat) (es : list cexpr) := CS_DeclArr false false ty n ds (Some es).
Local Definition CDAI  (ty : ctype) (n : string) (ds : list nat) (es : list cexpr) := CS_DeclArr true false ty n ds (Some es).
Local Definition SET     (l r : cexpr) := CS_Assign l CA_Eq r.
Local Definition SET_ADD (l r : cexpr) := CS_Assign l CA_Add r.
Local Definition SET_SHL (l r : cexpr) := CS_Assign l CA_Shl r.
Local Definition EX      (e : cexpr)   := CS_Expr e.
Local Definition VUSE    (n : string)  := CS_Expr (CE_Cast CT_Void (CE_Var n)).
Local Definition RET     (e : cexpr)   := CS_Return (Some e).
Local Definition RETV                  := CS_Return None.
Local Definition IF1 (c : cexpr) (t : list cstmt) := CS_If c t [].
Local Definition IF2 (c : cexpr) (t f : list cstmt) := CS_If c t f.
Local Definition FOR_ := CS_For.
Local Definition FOR_INC (ty : ctype) (iv : string) (lo hi : cexpr) (b : list cstmt) :=
  CS_For (CS_Decl false false ty iv (Some lo))
         (CE_Bin CB_Lt (CE_Var iv) hi)
         (CS_Expr (CE_Un CU_PreInc (CE_Var iv)))
         b.
Local Definition FN := CD_StaticInlineFn.
Local Definition FF (ty : ctype) (n : string) := CF_Field ty n None.
Local Definition FA (ty : ctype) (n : string) (k : nat) := CF_Field ty n (Some k).

(* --------------------------------------------------------------------- *)
(* 2. Header Prologue                                                    *)
(* --------------------------------------------------------------------- *)

Definition ptlf_graph_header_ast : list cdecl :=
  [ CD_Comment "SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0";
    CD_Comment "Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF.";
    CD_Comment "Generated by docs/ptlf-spec/ptlf_cgraph.v from ptlf_graph_attn.v, ptlf_graph_ffn.v, ptlf_kernels.v, ptlf_radix_kv.v. Do not edit.";
    CD_PragmaOnce;
    CD_Include false "ggml.h";
    CD_Include false "ptlf.h";
    CD_Include false "ptlf_lemmas.h";
    CD_Include false "ptlf_simd.h";
    CD_Include true "math.h";
    CD_Include true "stdint.h";
    CD_Include true "stdlib.h";
    CD_Include true "string.h";
    CD_IfDef "defined(PTLF_HAVE_CUDA)" [CD_Include false "ptlf_cuda_runtime.h"] []
  ].

(* --------------------------------------------------------------------- *)
(* 3. Quarantined F32/F64 API Boundary (3 functions only)                *)
(* --------------------------------------------------------------------- *)

Definition ptlf_graph_boundary_ast : list cdecl :=
  [ CD_Comment "Quarantined F32/F64 API boundary (only float/double conversions in ptlf_graph.h)";
    FN CT_F32_Boundary "ptlf16_decode_f32_once" [(CT_U16, "c")]
      [ DECL CT_U16 "r" (CALL "p16_code_r" [V "c"]);
        IF1 (EQ (V "r") (ZI 0)) [RET (V "0.0f")];
        DECL CT_Int "neg" (CALL "p16_code_neg" [V "c"]);
        DECL CT_F32_Boundary "e"
          (DIV (CAST CT_F32_Boundary (SUB (CAST CT_I32 (V "r")) (V "PTLF_BIAS16")))
               (CAST CT_F32_Boundary (V "PTLF_RUNGS16")));
        DECL CT_F32_Boundary "val" (CALL "powf" [V "1.8392867552141612f"; V "e"]);
        RET (TERN (V "neg") (NEG (V "val")) (V "val"))
      ];
    FN CT_U16 "ptlf_encode_f64" [(CT_F64_Boundary, "v")]
      [ IF1 (EQ (V "v") (V "0.0")) [RET (ZI 0)];
        DECL CT_Int "neg" (LT (V "v") (V "0.0"));
        DECL CT_F64_Boundary "av" (TERN (V "neg") (NEG (V "v")) (V "v"));
        DECL CT_F64_Boundary "lg" (DIV (CALL "log" [V "av"]) (CALL "log" [V "1.8392867552141612"]));
        DECL CT_I32 "r"
          (ADD (CAST CT_I32 (CALL "llround" [MUL (V "lg") (CAST CT_F64_Boundary (V "PTLF_RUNGS16"))]))
               (V "PTLF_BIAS16"));
        IF1 (LT (V "r") (ZI 1)) [SET (V "r") (ZI 1)];
        IF1 (GT (V "r") (V "PTLF_CODE_MAX16")) [SET (V "r") (V "PTLF_CODE_MAX16")];
        RET (TERN (V "neg") (CAST CT_U16 (BOR (V "PTLF_SIGN16") (V "r"))) (CAST CT_U16 (V "r")))
      ];
    FN CT_Void "ptlf_graph_decode_f32_op"
      [(p_ten, "dst"); (cp_ten, "shape"); (cp_ten, "logits_p16"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ VUSE "shape"; VUSE "userdata";
        CDECL CT_I64 "n" (CALL "ggml_nelements" [V "logits_p16"]);
        CDECL CT_I64 "i0" (DIV (MUL (V "n") (V "ith")) (V "nth"));
        CDECL CT_I64 "i1" (DIV (MUL (V "n") (ADD (V "ith") (ZI 1))) (V "nth"));
        CDECL cp_u16 "src" (CAST cp_u16 (ARR (V "logits_p16") "data"));
        DECL (P CT_F32_Boundary) "out" (CAST (P CT_F32_Boundary) (ARR (V "dst") "data"));
        FOR_INC CT_I64 "i" (V "i0") (V "i1")
          [ SET (IDX (V "out") (V "i")) (CALL "ptlf16_decode_f32_once" [IDX (V "src") (V "i")]) ]
      ]
  ].

(* --------------------------------------------------------------------- *)
(* 4. Core Pure-Integer Elementwise Ops (Gallina binop generator)        *)
(* --------------------------------------------------------------------- *)

Definition mk_graph_binop (name vec_fn : string) : list cdecl :=
  let op_name := String.append "ptlf_graph_" (String.append name "_op") in
  let fn_name := String.append "ptlf_graph_" name in
  [ FN CT_Void op_name
      [(p_ten, "dst"); (cp_ten, "a"); (cp_ten, "b"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ VUSE "userdata";
        DECLU CT_I64 "i0";
        DECLU CT_I64 "i1";
        EX (CALL "ptlf_graph_range" [V "a"; V "ith"; V "nth"; ADR (V "i0"); ADR (V "i1")]);
        EX (CALL vec_fn
              [ ADD (CAST p_u16 (ARR (V "dst") "data")) (V "i0");
                ADD (CAST cp_u16 (ARR (V "a") "data")) (V "i0");
                ADD (CAST cp_u16 (ARR (V "b") "data")) (V "i0");
                CAST CT_Size (SUB (V "i1") (V "i0")) ])
      ];
    FN p_ten fn_name [(p_ctx, "ctx"); (p_ten, "a"); (p_ten, "b")]
      [ EX (CALL "ptlf_graph_check" [V "a"]);
        EX (CALL "ptlf_graph_check" [V "b"]);
        EX (CALL "GGML_ASSERT"
              [ LAND (CALL "ggml_is_contiguous" [V "a"])
                     (LAND (CALL "ggml_is_contiguous" [V "b"])
                           (CALL "ggml_are_same_shape" [V "a"; V "b"])) ]);
        RET (CALL "ggml_map_custom2" [V "ctx"; V "a"; V "b"; V op_name; V "GGML_N_TASKS_MAX"; V "NULL"])
      ]
  ].

Definition ptlf_graph_elem_ast : list cdecl :=
  [ FN CT_Void "ptlf_graph_check" [(cp_ten, "a")]
      [ EX (CALL "GGML_ASSERT" [EQ (ARR (V "a") "type") (V "GGML_TYPE_PTLF16")]) ];
    FN p_ten "ptlf_graph_relu" [(p_ctx, "ctx"); (p_ten, "a")]
      [ EX (CALL "ptlf_graph_check" [V "a"]);
        RET (CALL "ggml_relu" [V "ctx"; V "a"])
      ];
    FN p_ten "ptlf_graph_neg" [(p_ctx, "ctx"); (p_ten, "a")]
      [ EX (CALL "ptlf_graph_check" [V "a"]);
        RET (CALL "ggml_neg" [V "ctx"; V "a"])
      ];
    FN p_ten "ptlf_graph_sqrt" [(p_ctx, "ctx"); (p_ten, "a")]
      [ EX (CALL "ptlf_graph_check" [V "a"]);
        RET (CALL "ggml_sqrt" [V "ctx"; V "a"])
      ];
    FN CT_Void "ptlf_graph_range" [(cp_ten, "a"); (CT_Int, "ith"); (CT_Int, "nth"); (p_i64, "i0"); (p_i64, "i1")]
      [ CDECL CT_I64 "n" (CALL "ggml_nelements" [V "a"]);
        SET (DRF (V "i0")) (DIV (MUL (V "n") (V "ith")) (V "nth"));
        SET (DRF (V "i1")) (DIV (MUL (V "n") (ADD (V "ith") (ZI 1))) (V "nth"))
      ];
    FN CT_Void "ptlf_graph_rsqrt_op"
      [(p_ten, "dst"); (cp_ten, "a"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ VUSE "userdata";
        DECLU CT_I64 "i0";
        DECLU CT_I64 "i1";
        EX (CALL "ptlf_graph_range" [V "a"; V "ith"; V "nth"; ADR (V "i0"); ADR (V "i1")]);
        EX (CALL "ptlf_rsqrt"
              [ ADD (CAST p_u16 (ARR (V "dst") "data")) (V "i0");
                ADD (CAST cp_u16 (ARR (V "a") "data")) (V "i0");
                CAST CT_Size (SUB (V "i1") (V "i0")) ])
      ];
    FN CT_Void "ptlf_graph_shift_rung_op"
      [(p_ten, "dst"); (cp_ten, "a"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ DECLU CT_I64 "i0";
        DECLU CT_I64 "i1";
        EX (CALL "ptlf_graph_range" [V "a"; V "ith"; V "nth"; ADR (V "i0"); ADR (V "i1")]);
        CDECL CT_U16 "p" (CAST CT_U16 (CAST CT_UIntPtr (V "userdata")));
        EX (CALL "ptlf_shift_rung"
              [ ADD (CAST p_u16 (ARR (V "dst") "data")) (V "i0");
                ADD (CAST cp_u16 (ARR (V "a") "data")) (V "i0");
                CAST CT_Size (SUB (V "i1") (V "i0"));
                V "p" ])
      ];
    FN p_ten "ptlf_graph_rsqrt" [(p_ctx, "ctx"); (p_ten, "a")]
      [ EX (CALL "ptlf_graph_check" [V "a"]);
        EX (CALL "GGML_ASSERT" [CALL "ggml_is_contiguous" [V "a"]]);
        RET (CALL "ggml_map_custom1" [V "ctx"; V "a"; V "ptlf_graph_rsqrt_op"; V "GGML_N_TASKS_MAX"; V "NULL"])
      ];
    FN p_ten "ptlf_graph_shift_rung" [(p_ctx, "ctx"); (p_ten, "a"); (CT_Int, "dq")]
      [ EX (CALL "ptlf_graph_check" [V "a"]);
        EX (CALL "GGML_ASSERT" [CALL "ggml_is_contiguous" [V "a"]]);
        DECL p_void "userdata" (CAST p_void (CAST CT_UIntPtr (CALL "ptlf_rung_delta" [V "dq"])));
        RET (CALL "ggml_map_custom1" [V "ctx"; V "a"; V "ptlf_graph_shift_rung_op"; V "GGML_N_TASKS_MAX"; V "userdata"])
      ]
  ]
  ++ mk_graph_binop "add" "ptlf_p16_add_vec"
  ++ mk_graph_binop "sub" "ptlf_p16_sub_vec"
  ++ mk_graph_binop "mul" "ptlf_p16_mul_vec"
  ++ mk_graph_binop "div" "ptlf_p16_div_vec"
  ++ mk_graph_binop "swiglu" "ptlf_p16_swiglu_vec"
  ++ [
    FN CT_Void "ptlf_graph_silu_op"
      [(p_ten, "dst"); (cp_ten, "a"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ VUSE "userdata";
        DECLU CT_I64 "i0";
        DECLU CT_I64 "i1";
        EX (CALL "ptlf_graph_range" [V "a"; V "ith"; V "nth"; ADR (V "i0"); ADR (V "i1")]);
        EX (CALL "ptlf_p16_silu_vec"
              [ ADD (CAST p_u16 (ARR (V "dst") "data")) (V "i0");
                ADD (CAST cp_u16 (ARR (V "a") "data")) (V "i0");
                CAST CT_Size (SUB (V "i1") (V "i0")) ])
      ];
    FN p_ten "ptlf_graph_silu" [(p_ctx, "ctx"); (p_ten, "a")]
      [ EX (CALL "ptlf_graph_check" [V "a"]);
        EX (CALL "GGML_ASSERT" [CALL "ggml_is_contiguous" [V "a"]]);
        RET (CALL "ggml_map_custom1" [V "ctx"; V "a"; V "ptlf_graph_silu_op"; V "GGML_N_TASKS_MAX"; V "NULL"])
      ];
    FN CT_Void "ptlf_graph_softmax_op"
      [(p_ten, "dst"); (cp_ten, "a"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ VUSE "userdata";
        CDECL CT_I64 "ne0" (IDX (ARR (V "a") "ne") (ZI 0));
        CDECL CT_I64 "nrows" (CALL "ggml_nrows" [V "a"]);
        CDECL CT_I64 "r0" (DIV (MUL (V "nrows") (V "ith")) (V "nth"));
        CDECL CT_I64 "r1" (DIV (MUL (V "nrows") (ADD (V "ith") (ZI 1))) (V "nth"));
        FOR_INC CT_I64 "r" (V "r0") (V "r1")
          [ EX (CALL "vk_softmax"
                  [ ADD (CAST p_u16 (ARR (V "dst") "data")) (MUL (V "r") (V "ne0"));
                    ADD (CAST cp_u16 (ARR (V "a") "data")) (MUL (V "r") (V "ne0"));
                    CAST CT_Size (V "ne0") ]) ]
      ];
    FN p_ten "ptlf_graph_softmax" [(p_ctx, "ctx"); (p_ten, "a")]
      [ EX (CALL "ptlf_graph_check" [V "a"]);
        EX (CALL "GGML_ASSERT" [CALL "ggml_is_contiguous" [V "a"]]);
        RET (CALL "ggml_map_custom1" [V "ctx"; V "a"; V "ptlf_graph_softmax_op"; V "GGML_N_TASKS_MAX"; V "NULL"])
      ];
    FN CT_Void "ptlf_graph_rope_op"
      [(p_ten, "dst"); (cp_ten, "a"); (cp_ten, "angles"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ VUSE "userdata";
        CDECL CT_I64 "ne0" (IDX (ARR (V "a") "ne") (ZI 0));
        CDECL CT_I64 "nrows" (CALL "ggml_nrows" [V "a"]);
        CDECL CT_I64 "r0" (DIV (MUL (V "nrows") (V "ith")) (V "nth"));
        CDECL CT_I64 "r1" (DIV (MUL (V "nrows") (ADD (V "ith") (ZI 1))) (V "nth"));
        FOR_INC CT_I64 "r" (V "r0") (V "r1")
          [ EX (CALL "vk_rope"
                  [ ADD (CAST p_u16 (ARR (V "dst") "data")) (MUL (V "r") (V "ne0"));
                    CAST cp_u16 (ARR (V "angles") "data");
                    ADD (CAST cp_u16 (ARR (V "a") "data")) (MUL (V "r") (V "ne0"));
                    CAST CT_Size (V "ne0") ]) ]
      ];
    FN p_ten "ptlf_graph_rope" [(p_ctx, "ctx"); (p_ten, "a"); (p_ten, "angles")]
      [ EX (CALL "ptlf_graph_check" [V "a"]);
        EX (CALL "ptlf_graph_check" [V "angles"]);
        EX (CALL "GGML_ASSERT" [LAND (CALL "ggml_is_contiguous" [V "a"]) (CALL "ggml_is_contiguous" [V "angles"])]);
        RET (CALL "ggml_map_custom2" [V "ctx"; V "a"; V "angles"; V "ptlf_graph_rope_op"; V "GGML_N_TASKS_MAX"; V "NULL"])
      ];
    FN p_ten "ptlf_graph_decode_f32" [(p_ctx, "ctx"); (p_ten, "logits_p16")]
      [ DECL p_ten "shape"
          (CALL "ggml_new_tensor_2d"
                [V "ctx"; V "GGML_TYPE_F32"; IDX (ARR (V "logits_p16") "ne") (ZI 0); IDX (ARR (V "logits_p16") "ne") (ZI 1)]);
        RET (CALL "ggml_map_custom2" [V "ctx"; V "shape"; V "logits_p16"; V "ptlf_graph_decode_f32_op"; V "GGML_N_TASKS_MAX"; V "NULL"])
      ]
  ].

(* --------------------------------------------------------------------- *)
(* 5. Structs and m7 / Radix Helpers                                     *)
(* --------------------------------------------------------------------- *)

Definition ptlf_graph_structs_ast : list cdecl :=
  [ CD_Comment "Rotated m7 / mB structures (aligned to ptlf_graph_ffn.v, ptlf_graph_attn.v, ptlf_radix_kv.v)";
    CD_TypedefStruct "ptlf_wblk_i8_t"
      [ FA CT_I8 "qs" 32%nat;
        FF CT_U16 "scale";
        FF CT_I16 "qsum" ];
    CD_TypedefStruct "ptlf_wblk_u4_t"
      [ FA CT_U8 "qs" 16%nat;
        FF CT_U16 "scale";
        FF CT_I16 "qsum" ];
    CD_TypedefStruct "ptlf_m7_vec_t"
      [ FF CT_Size "n_blocks";
        FF (P ty_blk) "blocks";
        FF (P ty_wblk) "wblks";
        FA CT_U16 "corr_rot" 32%nat;
        FF CT_Size "corr_len" ];
    CD_TypedefStruct "ptlf_quant_tensor_t"
      [ FF CT_Int "bpw";
        FF CT_Int "left_rot";
        FF CT_U16 "s_T";
        FF CT_Size "n_rows";
        FF CT_Size "n_cols";
        FF CT_Size "n_blocks_per_row";
        FF CT_Size "nb_pow2";
        FF p_u16 "row_scales";
        FF (P ty_blk) "blocks";
        FF (P ty_blk4) "blocks4";
        FF p_i8 "qs_i8";
        FF p_u16 "scales";
        FF p_i16 "qsums";
        FF (P ty_wblk) "wblks";
        FF (P ty_wblk4) "wblks4";
        FF p_u16 "corr_modes";
        FF p_i8 "corr_i8";
        FF p_u16 "corr_scales";
        FF p_i16 "corr_qsums";
        FF CT_Int "corr_k";
        FF p_u16 "corr_rots";
        FF p_u16 "sum_rots";
        FF p_i8 "amx_b" ];
    FN CT_Void "ptlf_m7_vec_free" [(P ty_m7v, "v")]
      [ IF1 (V "v")
          [ EX (CALL "free" [ARR (V "v") "blocks"]);
            SET (ARR (V "v") "blocks") (V "NULL");
            EX (CALL "free" [ARR (V "v") "wblks"]);
            SET (ARR (V "v") "wblks") (V "NULL");
            SET (ARR (V "v") "n_blocks") (ZI 0) ] ];
    FN CT_Void "ptlf_quant_tensor_free" [(P ty_qt, "t")]
      [ IF1 (V "t")
          [ EX (CALL "free" [ARR (V "t") "row_scales"]);  SET (ARR (V "t") "row_scales")  (V "NULL");
            EX (CALL "free" [ARR (V "t") "blocks"]);      SET (ARR (V "t") "blocks")      (V "NULL");
            EX (CALL "free" [ARR (V "t") "blocks4"]);     SET (ARR (V "t") "blocks4")     (V "NULL");
            EX (CALL "free" [ARR (V "t") "qs_i8"]);       SET (ARR (V "t") "qs_i8")       (V "NULL");
            EX (CALL "free" [ARR (V "t") "scales"]);      SET (ARR (V "t") "scales")      (V "NULL");
            EX (CALL "free" [ARR (V "t") "qsums"]);       SET (ARR (V "t") "qsums")       (V "NULL");
            EX (CALL "free" [ARR (V "t") "wblks"]);       SET (ARR (V "t") "wblks")       (V "NULL");
            EX (CALL "free" [ARR (V "t") "wblks4"]);      SET (ARR (V "t") "wblks4")      (V "NULL");
            EX (CALL "free" [ARR (V "t") "corr_modes"]);  SET (ARR (V "t") "corr_modes")  (V "NULL");
            EX (CALL "free" [ARR (V "t") "corr_i8"]);     SET (ARR (V "t") "corr_i8")     (V "NULL");
            EX (CALL "free" [ARR (V "t") "corr_scales"]); SET (ARR (V "t") "corr_scales") (V "NULL");
            EX (CALL "free" [ARR (V "t") "corr_qsums"]);  SET (ARR (V "t") "corr_qsums")  (V "NULL");
            EX (CALL "free" [ARR (V "t") "corr_rots"]);   SET (ARR (V "t") "corr_rots")   (V "NULL");
            EX (CALL "free" [ARR (V "t") "sum_rots"]);    SET (ARR (V "t") "sum_rots")    (V "NULL");
            EX (CALL "free" [ARR (V "t") "amx_b"]);       SET (ARR (V "t") "amx_b")       (V "NULL") ] ];
    FN CT_Size "ptlf_nb_pow2" [(CT_Size, "nb"); (p_int, "out_k")]
      [ DECL CT_Size "m" (ZI 1);
        DECL CT_Int "k" (ZI 0);
        CS_While (LT (V "m") (V "nb"))
          [ SET_SHL (V "m") (ZI 1);
            EX (INC (V "k")) ];
        IF1 (V "out_k") [SET (DRF (V "out_k")) (V "k")];
        RET (V "m")
      ];
    FN CT_Void "ptlf_m7_pack_hmodes"
      [(p_u8, "hx_u8"); (p_u16, "hx_scales"); (cp_u16, "rot_all"); (CT_Size, "nb"); (CT_Size, "nb_pow2"); (CT_Int, "k_pow2")]
      [ IF1 (LOR (NOT (V "hx_u8")) (LOR (NOT (V "hx_scales")) (EQ (V "nb") (ZI 0)))) [RETV];
        DA CT_U16 "hbuf_stk" [8192%nat];
        DA CT_U16 "col_stk"  [256%nat];
        DECL p_u16 "hbuf_heap" (TERN (GT (V "nb_pow2") (ZI 256)) (CAST p_u16 (CALL "malloc" [MUL (MUL (V "nb_pow2") (ZI 32)) (SZ CT_U16)])) (V "NULL"));
        DECL p_u16 "col_heap"  (TERN (GT (V "nb_pow2") (ZI 256)) (CAST p_u16 (CALL "malloc" [MUL (V "nb_pow2") (SZ CT_U16)])) (V "NULL"));
        DECL p_u16 "hbuf" (TERN (GT (V "nb_pow2") (ZI 256)) (V "hbuf_heap") (V "hbuf_stk"));
        DECL p_u16 "col"  (TERN (GT (V "nb_pow2") (ZI 256)) (V "col_heap")  (V "col_stk"));
        CDECL CT_U16 "inv_sq"
          (TERN (GT (V "nb_pow2") (ZI 1))
                (CALL "p16_rsqrt" [CALL "p16_of_pos_int" [CAST CT_I32 (V "nb_pow2")]])
                (V "PTLF_ONE16"));
        FOR_INC CT_Size "i" (ZI 0) (ZI 32)
          [ FOR_INC CT_Size "b" (ZI 0) (V "nb")
              [ SET (IDX (V "col") (V "b")) (IDX (V "rot_all") (ADD (MUL (V "b") (ZI 32)) (V "i"))) ];
            FOR_INC CT_Size "b" (V "nb") (V "nb_pow2")
              [ SET (IDX (V "col") (V "b")) (ZI 0) ];
            IF1 (GT (V "k_pow2") (ZI 0))
              [ EX (CALL "p16_fwht" [V "k_pow2"; V "col"]);
                FOR_INC CT_Size "m" (ZI 0) (V "nb_pow2")
                  [ SET (IDX (V "col") (V "m")) (CALL "p16_mul" [IDX (V "col") (V "m"); V "inv_sq"]) ] ];
            FOR_INC CT_Size "m" (ZI 0) (V "nb_pow2")
              [ SET (IDX (V "hbuf") (ADD (MUL (V "m") (ZI 32)) (V "i"))) (IDX (V "col") (V "m")) ] ];
        FOR_INC CT_Size "m" (ZI 0) (V "nb_pow2")
          [ CDECL cp_u16 "hm" (ADD (V "hbuf") (MUL (V "m") (ZI 32)));
            DECL CT_U16 "sc" (CALL "p16_max_r_vec" [V "hm"; ZI 32]);
            SET (IDX (V "hx_scales") (V "m")) (V "sc");
            DECL p_u8 "dst_u8" (ADD (V "hx_u8") (MUL (V "m") (ZI 32)));
            EX (CALL "ptlf_m7_quant_block32_u8" [V "NULL"; V "dst_u8"; V "sc"; V "hm"]) ];
        IF1 (V "col_heap")  [EX (CALL "free" [V "col_heap"])];
        IF1 (V "hbuf_heap") [EX (CALL "free" [V "hbuf_heap"])]
      ];
    FN CT_Void "ptlf_m7_pack_vec_soa"
      [(P ty_blk, "blocks"); (p_u8, "x_u8"); (p_u16, "x_scales"); (p_u8, "hx_u8"); (p_u16, "hx_scales");
       (cp_u16, "v"); (CT_Size, "n"); (CT_Int, "do_rot")]
      [ CDECL CT_Size "nb" (DIV (ADD (V "n") (ZI 31)) (ZI 32));
        DECL CT_Int "k_pow2" (ZI 0);
        CDECL CT_Size "nb_pow2" (CALL "ptlf_nb_pow2" [V "nb"; ADR (V "k_pow2")]);
        CDECL CT_Int "need_rot_all" (LAND (V "hx_u8") (LAND (V "hx_scales") (GT (V "nb") (ZI 0))));
        DA CT_U16 "rot_stk" [8192%nat];
        DECL p_u16 "rot_heap"
          (TERN (LAND (V "need_rot_all") (GT (V "nb") (ZI 256)))
                (CAST p_u16 (CALL "malloc" [MUL (MUL (V "nb") (ZI 32)) (SZ CT_U16)]))
                (V "NULL"));
        DECL p_u16 "rot_all"
          (TERN (V "need_rot_all")
                (TERN (GT (V "nb") (ZI 256)) (V "rot_heap") (V "rot_stk"))
                (V "NULL"));
        FOR_INC CT_Size "b" (ZI 0) (V "nb")
          [ DECL CT_Size "off" (MUL (V "b") (ZI 32));
            DECL CT_Size "len" (TERN (LT (SUB (V "n") (V "off")) (ZI 32)) (SUB (V "n") (V "off")) (ZI 32));
            DA CT_U16 "rot" [32%nat];
            IF2 (V "do_rot")
              [ EX (CALL "ptlf_pad_rot32_simd" [V "rot"; ADD (V "v") (V "off"); V "len"]) ]
              [ EX (CALL "memcpy" [V "rot"; ADD (V "v") (V "off"); MUL (V "len") (SZ CT_U16)]);
                IF1 (LT (V "len") (ZI 32))
                  [ EX (CALL "memset" [ADD (V "rot") (V "len"); ZI 0; MUL (SUB (ZI 32) (V "len")) (SZ CT_U16)]) ] ];
            IF1 (V "rot_all")
              [ EX (CALL "memcpy" [ADD (V "rot_all") (MUL (V "b") (ZI 32)); V "rot"; MUL (ZI 32) (SZ CT_U16)]) ];
            DECL CT_U16 "sc" (CALL "ptlf_p16_max_r_vec_simd" [V "rot"; ZI 32]);
            SET (FLD (IDX (V "blocks") (V "b")) "len") (ZI 32);
            SET (FLD (IDX (V "blocks") (V "b")) "scale") (V "sc");
            IF1 (V "x_scales") [SET (IDX (V "x_scales") (V "b")) (V "sc")];
            DECL p_u8 "xu" (TERN (V "x_u8") (ADD (V "x_u8") (MUL (V "b") (ZI 32))) (V "NULL"));
            EX (CALL "ptlf_m7_quant_block32_u8" [FLD (IDX (V "blocks") (V "b")) "qs"; V "xu"; V "sc"; V "rot"]) ];
        IF1 (V "rot_all")
          [ EX (CALL "ptlf_m7_pack_hmodes" [V "hx_u8"; V "hx_scales"; V "rot_all"; V "nb"; V "nb_pow2"; V "k_pow2"]);
            EX (CALL "free" [V "rot_heap"]) ]
      ];
    FN CT_Void "ptlf_m7_pack_vec_core"
      [(P ty_blk, "blocks"); (p_u16, "corr_rot"); (p_u16, "sum_rot"); (cp_u16, "v"); (CT_Size, "n"); (CT_Int, "do_rot")]
      [ VUSE "corr_rot"; VUSE "sum_rot";
        EX (CALL "ptlf_m7_pack_vec_soa" [V "blocks"; V "NULL"; V "NULL"; V "NULL"; V "NULL"; V "v"; V "n"; V "do_rot"])
      ];
    FN CT_Void "ptlf_m7_pack_vec_into"
      [(P ty_blk, "blocks"); (p_u16, "corr_rot"); (p_u16, "sum_rot"); (cp_u16, "v"); (CT_Size, "n")]
      [ EX (CALL "ptlf_m7_pack_vec_core" [V "blocks"; V "corr_rot"; V "sum_rot"; V "v"; V "n"; ZI 1]) ];
    FN CT_Void "ptlf_m7_pack_vec" [(P ty_m7v, "out"); (cp_u16, "v"); (CT_Size, "n")]
      [ DECL CT_Size "nb" (DIV (ADD (V "n") (ZI 31)) (ZI 32));
        SET (ARR (V "out") "n_blocks") (V "nb");
        SET (ARR (V "out") "corr_len") (TERN (LT (V "n") (ZI 32)) (V "n") (ZI 32));
        SET (ARR (V "out") "blocks") (V "NULL");
        SET (ARR (V "out") "wblks")  (CAST (P ty_wblk) (CALL "calloc" [TERN (V "nb") (V "nb") (ZI 1); SZ ty_wblk]));
        FOR_INC CT_Size "b" (ZI 0) (V "nb")
          [ CDECL CT_Size "off" (MUL (V "b") (ZI 32));
            CDECL CT_Size "len" (TERN (LT (SUB (V "n") (V "off")) (ZI 32)) (SUB (V "n") (V "off")) (ZI 32));
            EX (CALL "ptlf_rot32_to_i8_qsum_simd"
                  [ FLD (IDX (ARR (V "out") "wblks") (V "b")) "qs"; V "NULL";
                    ADR (FLD (IDX (ARR (V "out") "wblks") (V "b")) "scale");
                    ADR (FLD (IDX (ARR (V "out") "wblks") (V "b")) "qsum");
                    ADD (V "v") (V "off"); V "len" ]) ]
      ];
    FN CT_U16 "ptlf_m7_dot_blocks"
      [(CP ty_blk, "xb"); (cp_u16, "xc"); (CP ty_blk, "yb"); (cp_u16, "yc"); (CT_Size, "nb")]
      [ VUSE "xc"; VUSE "yc";
        DAI CT_U16 "acc_buf" [256%nat] [ZI 0];
        DECL p_u16 "acc_ptr"
          (TERN (LE (V "nb") (ZI 256)) (V "acc_buf") (CAST p_u16 (CALL "malloc" [MUL (V "nb") (SZ CT_U16)])));
        FOR_INC CT_Size "b" (ZI 0) (V "nb")
          [ DA CT_U16 "rel_buf" [32%nat];
            DECL CT_Size "n" (FLD (IDX (V "xb") (V "b")) "len");
            EX (CALL "ptlf_m32_mixed_rel_prod_vec"
                  [V "rel_buf"; ZI 7; ZI 7; FLD (IDX (V "xb") (V "b")) "qs"; FLD (IDX (V "yb") (V "b")) "qs"; V "n"]);
            DECL CT_U16 "rel"
              (TERN (EQ (V "n") (ZI 32))
                    (CALL "p16_mul" [CALL "had_trib_corr_c" [ZI 5]; CALL "ptlf_p16_sum32_vec" [V "rel_buf"]])
                    (ZI 0));
            IF1 (NE (V "n") (ZI 32))
              [ DECL CT_Size "off" (ZI 0);
                FOR_ (DECL CT_Int "k" (ZI 5)) (GE (V "k") (ZI 0)) (EX (DEC (V "k")))
                  [ IF1 (BAND (SHR (V "n") (V "k")) (ZI 1))
                      [ DECL CT_Size "len" (SHL (CAST CT_Size (ZI 1)) (V "k"));
                        DECL CT_U16 "s" (CALL "ptlf_p16_sum_n_vec" [ADD (V "rel_buf") (V "off"); V "len"]);
                        SET (V "rel") (CALL "p16_add" [V "rel"; CALL "p16_mul" [CALL "had_trib_corr_c" [V "k"]; V "s"]]);
                        SET_ADD (V "off") (V "len") ] ] ];
            SET (IDX (V "acc_ptr") (V "b"))
                (CALL "p16_mul" [CALL "p16_mul" [FLD (IDX (V "xb") (V "b")) "scale"; FLD (IDX (V "yb") (V "b")) "scale"]; V "rel"]) ];
        DECL CT_U16 "acc" (CALL "ptlf_p16_sum_n_vec" [V "acc_ptr"; V "nb"]);
        IF1 (NE (V "acc_ptr") (V "acc_buf")) [EX (CALL "free" [V "acc_ptr"])];
        RET (V "acc")
      ];
    FN CT_U16 "ptlf_m7_dot_vec" [(CP ty_m7v, "x"); (CP ty_m7v, "y")]
      [ DECL CT_Size "nb" (TERN (LT (ARR (V "x") "n_blocks") (ARR (V "y") "n_blocks")) (ARR (V "x") "n_blocks") (ARR (V "y") "n_blocks"));
        RET (CALL "ptlf_m7_dot_blocks" [ARR (V "x") "blocks"; ARR (V "x") "corr_rot"; ARR (V "y") "blocks"; ARR (V "y") "corr_rot"; V "nb"])
      ];
    FN CT_U16 "ptlf_m7_rms_scale_vec" [(CT_U16, "eps"); (CP ty_m7v, "x")]
      [ DECL CT_Size "n" (ZI 0);
        FOR_INC CT_Size "b" (ZI 0) (ARR (V "x") "n_blocks")
          [ SET_ADD (V "n") (FLD (IDX (ARR (V "x") "blocks") (V "b")) "len") ];
        IF1 (EQ (V "n") (ZI 0)) [RET (V "PTLF_ONE16")];
        RET (CALL "p16_rsqrt" [CALL "p16_add" [CALL "p16_div" [CALL "ptlf_m7_dot_vec" [V "x"; V "x"]; CALL "p16_of_pos_int" [CAST CT_I32 (V "n")]]; V "eps"]])
      ];
    FN CT_Void "ptlf_scaled_mulmat_vec" [(p_u16, "dst"); (CT_U16, "s_rms"); (CP ty_qt, "W"); (CP ty_m7v, "x")]
      [ FOR_INC CT_Size "r" (ZI 0) (ARR (V "W") "n_rows")
          [ DECL CT_U16 "bd_sum" (ZI 0);
            CDECL cp_u16 "wc" (ADD (ARR (V "W") "corr_rots") (MUL (V "r") (ZI 32)));
            DECL CT_Size "nb"
              (TERN (LT (ARR (V "W") "n_blocks_per_row") (ARR (V "x") "n_blocks"))
                    (ARR (V "W") "n_blocks_per_row") (ARR (V "x") "n_blocks"));
            IF2 (LE (ARR (V "W") "bpw") (ZI 3))
              [ CDECL (CP ty_blk4) "w_blks" (ADD (ARR (V "W") "blocks4") (MUL (V "r") (ARR (V "W") "n_blocks_per_row")));
                FOR_INC CT_Size "b" (ZI 0) (V "nb")
                  [ DECL CT_U16 "d"
                      (CALL "m32_mixed_block4_dot_corr"
                            [ARR (V "W") "bpw"; ZI 7; ADR (IDX (V "w_blks") (V "b")); ADR (IDX (ARR (V "x") "blocks") (V "b")); V "wc"; ARR (V "x") "corr_rot"]);
                    SET (V "bd_sum") (CALL "p16_add" [V "bd_sum"; V "d"]) ] ]
              [ CDECL (CP ty_blk) "w_blks" (ADD (ARR (V "W") "blocks") (MUL (V "r") (ARR (V "W") "n_blocks_per_row")));
                FOR_INC CT_Size "b" (ZI 0) (V "nb")
                  [ DECL CT_U16 "d"
                      (CALL "m32_mixed_block_dot_corr"
                            [ARR (V "W") "bpw"; ZI 7; ADR (IDX (V "w_blks") (V "b")); ADR (IDX (ARR (V "x") "blocks") (V "b")); V "wc"; ARR (V "x") "corr_rot"]);
                    SET (V "bd_sum") (CALL "p16_add" [V "bd_sum"; V "d"]) ] ];
            DECL CT_U16 "s_row_total" (CALL "p16_mul" [ARR (V "W") "s_T"; IDX (ARR (V "W") "row_scales") (V "r")]);
            SET (IDX (V "dst") (V "r")) (CALL "p16_mul" [V "s_rms"; CALL "p16_mul" [V "s_row_total"; V "bd_sum"]]) ]
      ];
    CD_Comment "Radix prefix KV cache over rotated m7 KV entries (ptlf_radix_kv.v)";
    CD_TypedefStructTag "ptlf_radix_m7_node" "ptlf_radix_m7_node_t"
      [ FF CT_I32 "tok";
        FF CT_Int "has_val";
        FF ty_m7v "k";
        FF ty_m7v "v";
        FF (P (CT_Struct "ptlf_radix_m7_node")) "children";
        FF CT_Size "n_children";
        FF CT_Size "cap_children" ];
    CD_TypedefStruct "ptlf_radix_m7_head_t"
      [ FF (P ty_rm7n) "root";
        FF (P (P ty_rm7n)) "seq";
        FF CT_Size "seq_len";
        FF CT_Size "seq_cap";
        FF p_sz "batch_start";
        FF p_sz "batch_pos";
        FF CT_Size "batch_cap" ];
    FN (P ty_rm7n) "ptlf_radix_m7_new" []
      [ RET (CAST (P ty_rm7n) (CALL "calloc" [ZI 1; SZ ty_rm7n])) ];
    FN CT_Void "ptlf_radix_m7_free_node" [(P ty_rm7n, "node")]
      [ IF1 (NOT (V "node")) [RETV];
        FOR_INC CT_Size "i" (ZI 0) (ARR (V "node") "n_children")
          [ EX (CALL "ptlf_radix_m7_free_node" [ADR (IDX (ARR (V "node") "children") (V "i"))]) ];
        EX (CALL "ptlf_m7_vec_free" [ADR (ARR (V "node") "k")]);
        EX (CALL "ptlf_m7_vec_free" [ADR (ARR (V "node") "v")]);
        EX (CALL "free" [ARR (V "node") "children"]);
        SET (ARR (V "node") "children") (V "NULL");
        SET (ARR (V "node") "n_children") (ZI 0);
        SET (ARR (V "node") "cap_children") (ZI 0)
      ];
    FN (P ty_rm7n) "ptlf_radix_m7_get_or_add" [(P ty_rm7n, "node"); (CT_I32, "tok")]
      [ FOR_INC CT_Size "i" (ZI 0) (ARR (V "node") "n_children")
          [ IF1 (EQ (FLD (IDX (ARR (V "node") "children") (V "i")) "tok") (V "tok"))
              [ RET (ADR (IDX (ARR (V "node") "children") (V "i"))) ] ];
        IF1 (EQ (ARR (V "node") "n_children") (ARR (V "node") "cap_children"))
          [ DECL CT_Size "new_cap" (TERN (ARR (V "node") "cap_children") (MUL (ARR (V "node") "cap_children") (ZI 2)) (ZI 4));
            DECL (P ty_rm7n) "grown"
              (CAST (P ty_rm7n) (CALL "realloc" [ARR (V "node") "children"; MUL (V "new_cap") (SZ ty_rm7n)]));
            IF1 (NOT (V "grown")) [RET (V "NULL")];
            SET (ARR (V "node") "children") (V "grown");
            SET (ARR (V "node") "cap_children") (V "new_cap") ];
        DECL (P ty_rm7n) "c" (ADR (IDX (ARR (V "node") "children") (PINC (ARR (V "node") "n_children"))));
        EX (CALL "memset" [V "c"; ZI 0; SZE (DRF (V "c"))]);
        SET (ARR (V "c") "tok") (V "tok");
        RET (V "c")
      ];
    CD_TypedefStruct "ptlf_rmsnorm_args_t"
      [ FF CT_Size "n_cols"; FF CT_U16 "eps"; FF cp_u16 "gamma" ];
    CD_TypedefStruct "ptlf_rope_args_t"
      [ FF CT_Int "head_dim"; FF CT_Int "n_rot"; FF CT_Int "rope_type"; FF cp_u32 "rope_step"; FF cp_u16 "sin_qtr" ];
    CD_TypedefStruct "ptlf_native_tensor_t"
      [ FF cp_u16 "data"; FF CT_Size "n_rows"; FF CT_Size "n_cols" ];
    CD_Comment "Native PTLF16 radix prefix KV cache";
    CD_TypedefStructTag "ptlf_radix_p16_node" "ptlf_radix_p16_node_t"
      [ FF CT_I32 "tok";
        FF CT_Int "has_val";
        FF p_u16 "k";
        FF p_u16 "v";
        FF (P (CT_Struct "ptlf_radix_p16_node")) "children";
        FF CT_Size "n_children";
        FF CT_Size "cap_children" ];
    CD_TypedefStruct "ptlf_radix_p16_head_t"
      [ FF (P ty_rp16n) "root";
        FF (P (P ty_rp16n)) "seq";
        FF CT_Size "seq_len";
        FF CT_Size "seq_cap";
        FF p_sz "batch_start";
        FF p_sz "batch_pos";
        FF CT_Size "batch_cap" ];
    FN (P ty_rp16n) "ptlf_radix_p16_new" []
      [ RET (CAST (P ty_rp16n) (CALL "calloc" [ZI 1; SZ ty_rp16n])) ];
    FN (P ty_rp16n) "ptlf_radix_p16_get_or_add" [(P ty_rp16n, "node"); (CT_I32, "tok")]
      [ FOR_INC CT_Size "i" (ZI 0) (ARR (V "node") "n_children")
          [ IF1 (EQ (FLD (IDX (ARR (V "node") "children") (V "i")) "tok") (V "tok"))
              [ RET (ADR (IDX (ARR (V "node") "children") (V "i"))) ] ];
        IF1 (EQ (ARR (V "node") "n_children") (ARR (V "node") "cap_children"))
          [ DECL CT_Size "new_cap" (TERN (ARR (V "node") "cap_children") (MUL (ARR (V "node") "cap_children") (ZI 2)) (ZI 4));
            DECL (P ty_rp16n) "grown"
              (CAST (P ty_rp16n) (CALL "realloc" [ARR (V "node") "children"; MUL (V "new_cap") (SZ ty_rp16n)]));
            IF1 (NOT (V "grown")) [RET (V "NULL")];
            SET (ARR (V "node") "children") (V "grown");
            SET (ARR (V "node") "cap_children") (V "new_cap") ];
        DECL (P ty_rp16n) "c" (ADR (IDX (ARR (V "node") "children") (PINC (ARR (V "node") "n_children"))));
        EX (CALL "memset" [V "c"; ZI 0; SZE (DRF (V "c"))]);
        SET (ARR (V "c") "tok") (V "tok");
        RET (V "c")
      ];
    CD_Comment "Flat 3D MoE expert stack [n_cols, n_rows, n_experts] per ptlf_moe.v: row(e, r) = e * n_rows + r";
    CD_TypedefStruct "ptlf_moe_native_tensor_t"
      [ FF cp_u16 "data"; FF CT_Size "n_rows"; FF CT_Size "n_cols"; FF CT_Size "n_experts" ];
    CD_TypedefStruct "ptlf_moe_quant_tensor_t"
      [ FF ty_qt "flat"; FF CT_Size "n_rows"; FF CT_Size "n_experts" ];
    CD_TypedefStruct "ptlf_moe_route_args_t"
      [ FF CT_Int "n_expert_used"; FF CT_Int "norm_weights" ];
    CD_Comment "Model and layer descriptors for PTLF LLaMA/Qwen2/Qwen3/MoE graph";
    CD_TypedefStruct "ptlf_packed_layer_t"
      [ FF cp_u16 "attn_norm";
        FF cp_u16 "ffn_norm";
        FF cp_u16 "attn_post_norm";
        FF cp_u16 "ffn_post_norm";
        FF cp_u16 "attn_q_norm";
        FF cp_u16 "attn_k_norm";
        FF CT_Int "use_geglu";
        FF CT_Int "has_q_gate";
        FF CT_Int "is_recr";
        FF CT_Int "dn_d_conv";
        FF CT_Int "dn_head_k_dim";
        FF CT_Int "dn_head_v_dim";
        FF CT_Int "dn_n_k_heads";
        FF CT_Int "dn_n_v_heads";
        FF CT_U16 "dn_eps";
        FF cp_u16 "ssm_conv1d";
        FF cp_u16 "ssm_dt";
        FF cp_u16 "ssm_a";
        FF cp_u16 "ssm_norm";
        FF ty_qt "wqkv";
        FF ty_qt "wqkv_gate";
        FF ty_qt "wqkv_z";
        FF ty_qt "ssm_beta";
        FF ty_qt "ssm_alpha";
        FF ty_qt "ssm_ba";
        FF ty_qt "ssm_out";
        FF ty_nt "wqkv_raw";
        FF ty_nt "wqkv_gate_raw";
        FF ty_nt "wqkv_z_raw";
        FF ty_nt "ssm_beta_raw";
        FF ty_nt "ssm_alpha_raw";
        FF ty_nt "ssm_ba_raw";
        FF ty_nt "ssm_out_raw";
        FF p_u16 "dn_conv_state";
        FF p_u16 "dn_rec_state";
        FF cp_u16 "bq";
        FF cp_u16 "bk";
        FF cp_u16 "bv";
        FF cp_u16 "bo";
        FF cp_u16 "attn_sinks";
        FF cp_u16 "ffn_gate_inp_b";
        FF cp_u16 "w_gate_exps_b";
        FF cp_u16 "w_up_exps_b";
        FF cp_u16 "w_down_exps_b";
        FF CT_U16 "swiglu_alpha";
        FF CT_U16 "swiglu_limit";
        FF ty_qt "wq";
        FF ty_qt "wk";
        FF ty_qt "wv";
        FF ty_qt "wo";
        FF ty_qt "w_gate";
        FF ty_qt "w_up";
        FF ty_qt "w_down";
        FF ty_nt "wq_raw";
        FF ty_nt "wk_raw";
        FF ty_nt "wv_raw";
        FF ty_nt "wo_raw";
        FF ty_nt "w_gate_raw";
        FF ty_nt "w_up_raw";
        FF ty_nt "w_down_raw";
        FF CT_Int "n_expert";
        FF CT_Int "n_expert_used";
        FF CT_Int "moe_norm_weights";
        FF ty_qt "ffn_gate_inp";
        FF ty_nt "ffn_gate_inp_raw";
        FF ty_mqt "w_gate_exps";
        FF ty_mqt "w_up_exps";
        FF ty_mqt "w_down_exps";
        FF ty_mnt "w_gate_exps_raw";
        FF ty_mnt "w_up_exps_raw";
        FF ty_mnt "w_down_exps_raw";
        FF ty_qt "w_gate_shexp";
        FF ty_qt "w_up_shexp";
        FF ty_qt "w_down_shexp";
        FF ty_nt "w_gate_shexp_raw";
        FF ty_nt "w_up_shexp_raw";
        FF ty_nt "w_down_shexp_raw";
        FF (P ty_rm7h) "kv_heads";
        FF (P ty_rp16h) "kv_heads_p16";
        FF CT_Int "n_head";
        FF CT_Int "n_head_kv";
        FF CT_Int "head_dim";
        FF CT_U16 "attn_scale";
        FF p_ten "t_pos_cur";
        FF ty_rmsn "attn_norm_args";
        FF ty_rmsn "ffn_norm_args";
        FF ty_rmsn "attn_post_norm_args";
        FF ty_rmsn "ffn_post_norm_args";
        FF ty_rmsn "q_norm_args";
        FF ty_rmsn "k_norm_args";
        FF ty_moer "moe_route_args";
        FF cp_u16 "ffn_pre_norm_2";
        FF cp_u16 "ffn_post_norm_1";
        FF cp_u16 "ffn_post_norm_2";
        FF cp_u16 "ffn_gate_inp_s";
        FF cp_u16 "out_scale";
        FF ty_rmsn "ffn_pre_norm_2_args";
        FF ty_rmsn "ffn_post_norm_1_args";
        FF ty_rmsn "ffn_post_norm_2_args";
        FF ty_rmsn "moe_router_norm_args";
        FF CT_Int "kv_src_layer";
        FF ty_nt "laurel_l_raw";
        FF ty_nt "laurel_r_raw";
        FF cp_u16 "laurel_post_norm";
        FF ty_rmsn "laurel_post_norm_args";
        FF ty_nt "per_layer_inp_gate_raw";
        FF ty_nt "per_layer_proj_raw";
        FF cp_u16 "per_layer_post_norm";
        FF ty_rmsn "per_layer_post_norm_args";
        FF ty_nt "altup_correct_coef_raw";
        FF cp_u16 "altup_correct_scale";
        FF ty_nt "altup_predict_coef_raw";
        FF ty_nt "altup_router_raw";
        FF cp_u16 "altup_router_norm";
        FF ty_rmsn "altup_router_norm_args" ];
    CD_TypedefStruct "ptlf_packed_model_t"
      [ FF CT_Int "bpw_user";
        FF CT_Int "n_layer";
        FF CT_Int "n_embd";
        FF CT_Int "n_ff";
        FF CT_Int "n_head";
        FF CT_Int "n_head_kv";
        FF CT_Int "head_dim";
        FF CT_Int "n_rot";
        FF CT_Int "rope_type";
        FF CT_Int "n_vocab";
        FF CT_U16 "freq_base_p16";
        FF p_u32 "rope_step";
        FF p_u16 "sin_qtr";
        FF CT_U16 "eps_p16";
        FF CT_U16 "attn_scale";
        FF CT_U16 "embd_scale_p16";
        FF CT_U16 "final_softcap_p16";
        FF cp_u16 "tok_embd";
        FF cp_u16 "output_norm";
        FF ty_qt "output_w";
        FF ty_nt "output_w_raw";
        FF (P ty_layer) "layers";
        FF ty_rmsn "out_norm_args";
        FF ty_rope "rope_args";
        FF CT_Int "n_embd_per_layer";
        FF cp_u16 "per_layer_tok_embd";
        FF ty_nt "per_layer_model_proj_raw";
        FF cp_u16 "per_layer_proj_norm";
        FF CT_Int "n_altup";
        FF CT_Int "i_altup_act";
        FF ty_mnt "altup_proj_raw";
        FF ty_mnt "altup_unembd_proj_raw" ]
  ].

(* --------------------------------------------------------------------- *)
(* 6. Packed m7 Layout Helpers and Graph Ops 1-3                         *)
(* --------------------------------------------------------------------- *)

Definition ptlf_graph_m7_ops_ast : list cdecl :=
  [ CD_Comment "Packed m7 token buffer layout in GGML_TYPE_I8: nb blocks + nb*32 x_u8 + nb x_scales + nb_pow2*32 hx_u8 + nb_pow2 hx_scales";
    FN CT_Size "ptlf_m7_packed_stride" [(CT_Size, "n_cols")]
      [ DECL CT_Size "nb" (DIV (ADD (V "n_cols") (ZI 31)) (ZI 32));
        DECL CT_Size "nb_pow2" (CALL "ptlf_nb_pow2" [V "nb"; V "NULL"]);
        DECL CT_Size "off_u8" (BAND (ADD (MUL (V "nb") (SZ ty_blk)) (ZU 31)) (BNOT (CAST CT_Size (ZU 31))));
        DECL CT_Size "off_sc" (ADD (V "off_u8") (MUL (V "nb") (ZU 32)));
        DECL CT_Size "off_hxu8" (BAND (ADD (ADD (V "off_sc") (MUL (V "nb") (SZ CT_U16))) (ZU 31)) (BNOT (CAST CT_Size (ZU 31))));
        DECL CT_Size "off_hxsc" (ADD (V "off_hxu8") (MUL (V "nb_pow2") (ZU 32)));
        RET (BAND (ADD (ADD (V "off_hxsc") (MUL (V "nb_pow2") (SZ CT_U16))) (ZU 31)) (BNOT (CAST CT_Size (ZU 31))))
      ];
    FN p_u8 "ptlf_m7_tok_u8" [(p_u8, "base"); (CT_Size, "nb")]
      [ DECL CT_Size "off_u8" (BAND (ADD (MUL (V "nb") (SZ ty_blk)) (ZU 31)) (BNOT (CAST CT_Size (ZU 31))));
        RET (ADD (V "base") (V "off_u8"))
      ];
    FN p_u16 "ptlf_m7_tok_scales" [(p_u8, "base"); (CT_Size, "nb")]
      [ DECL CT_Size "off_u8" (BAND (ADD (MUL (V "nb") (SZ ty_blk)) (ZU 31)) (BNOT (CAST CT_Size (ZU 31))));
        RET (CAST p_u16 (ADD (ADD (V "base") (V "off_u8")) (MUL (V "nb") (ZU 32))))
      ];
    FN p_u8 "ptlf_m7_tok_hxu8" [(p_u8, "base"); (CT_Size, "nb")]
      [ DECL CT_Size "off_u8" (BAND (ADD (MUL (V "nb") (SZ ty_blk)) (ZU 31)) (BNOT (CAST CT_Size (ZU 31))));
        DECL CT_Size "off_sc" (ADD (V "off_u8") (MUL (V "nb") (ZU 32)));
        DECL CT_Size "off_hxu8" (BAND (ADD (ADD (V "off_sc") (MUL (V "nb") (SZ CT_U16))) (ZU 31)) (BNOT (CAST CT_Size (ZU 31))));
        RET (ADD (V "base") (V "off_hxu8"))
      ];
    FN p_u16 "ptlf_m7_tok_hxscales" [(p_u8, "base"); (CT_Size, "nb"); (CT_Size, "nb_pow2")]
      [ RET (CAST p_u16 (ADD (CALL "ptlf_m7_tok_hxu8" [V "base"; V "nb"]) (MUL (V "nb_pow2") (ZU 32)))) ];
    CD_Comment "Graph Op 1: Token embedding lookup directly into rotated m7 + SoA u8 + Hadamard modes";
    FN CT_Void "ptlf_graph_embed_m7_op"
      [(p_ten, "dst"); (cp_ten, "shape"); (cp_ten, "t_tokens"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ VUSE "shape";
        CDECL (CP ty_model) "pm" (CAST (CP ty_model) (V "userdata"));
        CDECL cp_i32 "toks" (CAST cp_i32 (ARR (V "t_tokens") "data"));
        CDECL CT_I64 "n_tokens" (IDX (ARR (V "t_tokens") "ne") (ZI 0));
        CDECL CT_Size "n_cols" (CAST CT_Size (ARR (V "pm") "n_embd"));
        CDECL CT_Size "nb" (DIV (ADD (V "n_cols") (ZI 31)) (ZI 32));
        CDECL CT_Size "nb_pow2" (CALL "ptlf_nb_pow2" [V "nb"; V "NULL"]);
        CDECL CT_Size "stride" (CALL "ptlf_m7_packed_stride" [V "n_cols"]);
        CDECL CT_I64 "t0" (DIV (MUL (V "n_tokens") (V "ith")) (V "nth"));
        CDECL CT_I64 "t1" (DIV (MUL (V "n_tokens") (ADD (V "ith") (ZI 1))) (V "nth"));
        DECL p_u16 "scaled"
          (TERN (LAND (NE (ARR (V "pm") "embd_scale_p16") (ZI 0)) (LT (V "t0") (V "t1")))
                (CAST p_u16 (CALL "malloc" [MUL (V "n_cols") (SZ CT_U16)]))
                (V "NULL"));
        FOR_INC CT_I64 "t" (V "t0") (V "t1")
          [ DECL p_u8 "base" (ADD (CAST p_u8 (ARR (V "dst") "data")) (MUL (CAST CT_Size (V "t")) (V "stride")));
            DECL cp_u16 "src_row" (ADD (ARR (V "pm") "tok_embd") (MUL (CAST CT_Size (IDX (V "toks") (V "t"))) (V "n_cols")));
            IF1 (V "scaled")
              [ FOR_INC CT_Size "c" (ZI 0) (V "n_cols")
                  [ SET (IDX (V "scaled") (V "c")) (CALL "p16_mul" [IDX (V "src_row") (V "c"); ARR (V "pm") "embd_scale_p16"]) ];
                SET (V "src_row") (V "scaled") ];
            EX (CALL "ptlf_m7_pack_vec_soa"
                  [ CAST (P ty_blk) (V "base");
                    CALL "ptlf_m7_tok_u8" [V "base"; V "nb"];
                    CALL "ptlf_m7_tok_scales" [V "base"; V "nb"];
                    CALL "ptlf_m7_tok_hxu8" [V "base"; V "nb"];
                    CALL "ptlf_m7_tok_hxscales" [V "base"; V "nb"; V "nb_pow2"];
                    V "src_row"; V "n_cols"; ZI 1 ]) ];
        EX (CALL "free" [V "scaled"])
      ];
    FN p_ten "ptlf_graph_embed_m7" [(p_ctx, "ctx"); (P ty_model, "pm"); (p_ten, "t_tokens"); (CT_I64, "n_tokens")]
      [ DECL CT_Size "stride" (CALL "ptlf_m7_packed_stride" [CAST CT_Size (ARR (V "pm") "n_embd")]);
        DECL p_ten "shape" (CALL "ggml_new_tensor_2d" [V "ctx"; V "GGML_TYPE_I8"; CAST CT_I64 (V "stride"); V "n_tokens"]);
        RET (CALL "ggml_map_custom2" [V "ctx"; V "shape"; V "t_tokens"; V "ptlf_graph_embed_m7_op"; V "GGML_N_TASKS_MAX"; V "pm"])
      ];
    CD_Comment "Graph Op 2: RMS scale directly on rotated m7 via Parseval dot";
    FN CT_Void "ptlf_graph_rms_scale_m7_op"
      [(p_ten, "dst"); (cp_ten, "shape"); (cp_ten, "x_m7"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ VUSE "shape";
        CDECL (CP ty_rmsn) "args" (CAST (CP ty_rmsn) (V "userdata"));
        CDECL CT_I64 "n_tokens" (IDX (ARR (V "x_m7") "ne") (ZI 1));
        CDECL CT_Size "n_cols" (ARR (V "args") "n_cols");
        CDECL CT_Size "nb" (DIV (ADD (V "n_cols") (ZI 31)) (ZI 32));
        CDECL CT_Size "stride" (CALL "ptlf_m7_packed_stride" [V "n_cols"]);
        CDECL CT_U16 "n_p16" (CALL "p16_of_pos_int" [CAST CT_I32 (V "n_cols")]);
        CDECL CT_I64 "t0" (DIV (MUL (V "n_tokens") (V "ith")) (V "nth"));
        CDECL CT_I64 "t1" (DIV (MUL (V "n_tokens") (ADD (V "ith") (ZI 1))) (V "nth"));
        FOR_INC CT_I64 "t" (V "t0") (V "t1")
          [ CDECL cp_u8 "base" (ADD (CAST cp_u8 (ARR (V "x_m7") "data")) (MUL (CAST CT_Size (V "t")) (V "stride")));
            CDECL (CP ty_blk) "blks" (CAST (CP ty_blk) (V "base"));
            CDECL cp_u16 "corr" (CAST cp_u16 (ADD (V "base") (MUL (V "nb") (SZ ty_blk))));
            DECL CT_U16 "norm2" (CALL "ptlf_m7_dot_blocks" [V "blks"; V "corr"; V "blks"; V "corr"; V "nb"]);
            SET (IDX (CAST p_u16 (ARR (V "dst") "data")) (V "t"))
                (CALL "p16_rsqrt" [CALL "p16_add" [CALL "p16_div" [V "norm2"; V "n_p16"]; ARR (V "args") "eps"]]) ]
      ];
    FN p_ten "ptlf_graph_rms_scale_m7" [(p_ctx, "ctx"); (p_ten, "x_m7"); (P ty_rmsn, "args")]
      [ DECL p_ten "shape" (CALL "ggml_new_tensor_2d" [V "ctx"; V "GGML_TYPE_PTLF16"; ZI 1; IDX (ARR (V "x_m7") "ne") (ZI 1)]);
        RET (CALL "ggml_map_custom2" [V "ctx"; V "shape"; V "x_m7"; V "ptlf_graph_rms_scale_m7_op"; V "GGML_N_TASKS_MAX"; V "args"])
      ];
    CD_Comment "Graph Op 3: Pack 2D PTLF16 activations into rotated m7 + sum_rot";
    FN CT_Void "ptlf_graph_pack_m7_op"
      [(p_ten, "dst"); (cp_ten, "shape"); (cp_ten, "x"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ VUSE "shape";
        CDECL CT_Int "do_rot" (CAST CT_Int (CAST ty_intptr (V "userdata")));
        CDECL CT_I64 "n_cols" (IDX (ARR (V "x") "ne") (ZI 0));
        CDECL CT_I64 "n_tokens" (IDX (ARR (V "x") "ne") (ZI 1));
        CDECL CT_Size "nb" (DIV (CAST CT_Size (ADD (V "n_cols") (ZI 31))) (ZI 32));
        CDECL CT_Size "nb_pow2" (CALL "ptlf_nb_pow2" [V "nb"; V "NULL"]);
        CDECL CT_Size "stride" (CALL "ptlf_m7_packed_stride" [CAST CT_Size (V "n_cols")]);
        CDECL CT_I64 "t0" (DIV (MUL (V "n_tokens") (V "ith")) (V "nth"));
        CDECL CT_I64 "t1" (DIV (MUL (V "n_tokens") (ADD (V "ith") (ZI 1))) (V "nth"));
        FOR_INC CT_I64 "t" (V "t0") (V "t1")
          [ DECL p_u8 "base" (ADD (CAST p_u8 (ARR (V "dst") "data")) (MUL (CAST CT_Size (V "t")) (V "stride")));
            EX (CALL "ptlf_m7_pack_vec_soa"
                  [ CAST (P ty_blk) (V "base");
                    CALL "ptlf_m7_tok_u8" [V "base"; V "nb"];
                    CALL "ptlf_m7_tok_scales" [V "base"; V "nb"];
                    CALL "ptlf_m7_tok_hxu8" [V "base"; V "nb"];
                    CALL "ptlf_m7_tok_hxscales" [V "base"; V "nb"; V "nb_pow2"];
                    ADD (CAST cp_u16 (ARR (V "x") "data")) (MUL (CAST CT_Size (V "t")) (V "n_cols"));
                    CAST CT_Size (V "n_cols"); V "do_rot" ]) ]
      ];
    FN p_ten "ptlf_graph_pack_m7" [(p_ctx, "ctx"); (p_ten, "x")]
      [ EX (CALL "ptlf_graph_check" [V "x"]);
        DECL CT_Size "stride" (CALL "ptlf_m7_packed_stride" [CAST CT_Size (IDX (ARR (V "x") "ne") (ZI 0))]);
        DECL p_ten "shape" (CALL "ggml_new_tensor_2d" [V "ctx"; V "GGML_TYPE_I8"; CAST CT_I64 (V "stride"); IDX (ARR (V "x") "ne") (ZI 1)]);
        RET (CALL "ggml_map_custom2" [V "ctx"; V "shape"; V "x"; V "ptlf_graph_pack_m7_op"; V "GGML_N_TASKS_MAX"; CAST p_void (CAST ty_intptr (ZI 1))])
      ];
    FN p_ten "ptlf_graph_of_rot_m7" [(p_ctx, "ctx"); (p_ten, "x_rot")]
      [ EX (CALL "ptlf_graph_check" [V "x_rot"]);
        DECL CT_Size "stride" (CALL "ptlf_m7_packed_stride" [CAST CT_Size (IDX (ARR (V "x_rot") "ne") (ZI 0))]);
        DECL p_ten "shape" (CALL "ggml_new_tensor_2d" [V "ctx"; V "GGML_TYPE_I8"; CAST CT_I64 (V "stride"); IDX (ARR (V "x_rot") "ne") (ZI 1)]);
        RET (CALL "ggml_map_custom2" [V "ctx"; V "shape"; V "x_rot"; V "ptlf_graph_pack_m7_op"; V "GGML_N_TASKS_MAX"; CAST p_void (CAST ty_intptr (ZI 0))])
      ];
    FN CT_Void "ptlf_unpack_u4_block_i8" [(p_i8, "dst32"); (CT_Int, "B"); (cp_u8, "qs16")]
      [ EX (CALL "ptlf_unpack_u4_block_i8_simd" [V "dst32"; V "B"; V "qs16"]) ];
    FN CT_Void "ptlf_acc_add_corr_row"
      [(P ty_acc, "acc"); (CP ty_qt, "W"); (CT_Size, "rr"); (cp_u8, "hxu8"); (cp_u16, "hxsc"); (cp_i32, "mant")]
      [ IF1 (NOT (ARR (V "W") "corr_i8")) [RETV];
        CDECL CT_Int "ck" (TERN (GT (ARR (V "W") "corr_k") (ZI 0)) (ARR (V "W") "corr_k") (ZI 1));
        FOR_INC CT_Int "cj" (ZI 0) (V "ck")
          [ CDECL CT_Size "slot" (ADD (MUL (V "rr") (CAST CT_Size (V "ck"))) (CAST CT_Size (V "cj")));
            CDECL CT_U16 "cs_w" (IDX (ARR (V "W") "corr_scales") (V "slot"));
            IF1 (EQ (V "cs_w") (ZI 0)) [CS_Continue];
            CDECL CT_Size "cm" (CAST CT_Size (IDX (ARR (V "W") "corr_modes") (V "slot")));
            DECL CT_I32 "dot"
              (CALL "ptlf_dot32_u8_i8_vec"
                    [ ADD (V "hxu8") (MUL (V "cm") (ZI 32));
                      ADD (ARR (V "W") "corr_i8") (MUL (V "slot") (ZI 32));
                      IDX (ARR (V "W") "corr_qsums") (V "slot") ]);
            IF1 (NE (V "dot") (ZI 0))
              [ DECL CT_U16 "rs" (CALL "p16_code_r" [CALL "p16_mul" [V "cs_w"; IDX (V "hxsc") (V "cm")]]);
                IF1 (NE (V "rs") (ZI 0))
                  [ DECL CT_I32 "cq" (SUB (CAST CT_I32 (SHR (V "rs") (ZI 8))) (DIV (V "PTLF_BIAS16") (V "PTLF_RUNGS16")));
                    DECL CT_I32 "cs" (SHR (MUL (V "dot") (IDX (V "mant") (BAND (V "rs") (ZI 255)))) (ZI 13));
                    EX (CALL "ptlf_acc_merge" [V "acc"; V "cs"; V "cq"]) ] ] ]
      ];
    CD_Comment "Exact Z[T] rung-bucketed accumulator with 128-bit active bitmask (zero 512B memset)";
    CD_TypedefStruct "ptlf_bucket_acc_t"
      [ CF_Field CT_I32 "b" (Some 128%nat);
        CF_Field CT_U32 "used" (Some 4%nat);
        FF CT_I32 "q_min";
        FF CT_I32 "q_max" ];
    FN CT_Void "ptlf_bucket_init" [(P ty_bacc, "ba")]
      [ SET (IDX (ARR (V "ba") "used") (ZI 0)) (ZU 0);
        SET (IDX (ARR (V "ba") "used") (ZI 1)) (ZU 0);
        SET (IDX (ARR (V "ba") "used") (ZI 2)) (ZU 0);
        SET (IDX (ARR (V "ba") "used") (ZI 3)) (ZU 0);
        SET (ARR (V "ba") "q_min") (ZI 128);
        SET (ARR (V "ba") "q_max") (ZI (-1))
      ];
    FN CT_Void "ptlf_bucket_add_term" [(P ty_bacc, "ba"); (CT_I32, "qi"); (CT_I32, "term")]
      [ CDECL CT_U32 "w" (SHR (CAST CT_U32 (V "qi")) (ZI 5));
        CDECL CT_U32 "bit" (SHL (ZU 1) (BAND (V "qi") (ZI 31)));
        IF2 (BAND (IDX (ARR (V "ba") "used") (V "w")) (V "bit"))
          [ SET_ADD (IDX (ARR (V "ba") "b") (V "qi")) (V "term") ]
          [ SET (IDX (ARR (V "ba") "used") (V "w")) (BOR (IDX (ARR (V "ba") "used") (V "w")) (V "bit"));
            SET (IDX (ARR (V "ba") "b") (V "qi")) (V "term") ];
        IF1 (GT (V "qi") (ARR (V "ba") "q_max")) [SET (ARR (V "ba") "q_max") (V "qi")];
        IF1 (LT (V "qi") (ARR (V "ba") "q_min")) [SET (ARR (V "ba") "q_min") (V "qi")]
      ];
    FN CT_Void "ptlf_bucket_add"
      [(P ty_bacc, "ba"); (CT_I32, "dot"); (CT_U16, "ws"); (CT_U16, "xs"); (cp_i32, "mant")]
      [ IF1 (LOR (EQ (V "dot") (ZI 0)) (LOR (EQ (V "ws") (ZI 0)) (EQ (V "xs") (ZI 0)))) [RETV];
        DECL CT_I32 "rs_raw" (SUB (ADD (CAST CT_I32 (V "ws")) (CAST CT_I32 (V "xs"))) (V "PTLF_BIAS16"));
        DECL CT_I32 "rs" (TERN (LT (V "rs_raw") (ZI 1)) (ZI 1) (TERN (GT (V "rs_raw") (V "PTLF_CODE_MAX16")) (V "PTLF_CODE_MAX16") (V "rs_raw")));
        DECL CT_I32 "qi" (SHR (V "rs") (ZI 8));
        DECL CT_I32 "term" (SHR (MUL (V "dot") (IDX (V "mant") (BAND (V "rs") (ZI 255)))) (ZI 13));
        EX (CALL "ptlf_bucket_add_term" [V "ba"; V "qi"; V "term"])
      ];
    FN CT_Void "ptlf_bucket_add_x4"
      [(P ty_bacc, "ba0"); (P ty_bacc, "ba1"); (P ty_bacc, "ba2"); (P ty_bacc, "ba3");
       (cp_i32, "dot4"); (CT_U16, "ws0"); (CT_U16, "ws1"); (CT_U16, "ws2"); (CT_U16, "ws3");
       (CT_U16, "xs"); (cp_i32, "mant")]
      [ IF1 (EQ (V "xs") (ZI 0)) [RETV];
        DA CT_I32 "qi4" [4%nat];
        DA CT_I32 "term4" [4%nat];
        EX (CALL "ptlf_bucket_terms_x4" [V "qi4"; V "term4"; V "dot4"; V "ws0"; V "ws1"; V "ws2"; V "ws3"; V "xs"; V "mant"]);
        IF1 (LAND (NE (IDX (V "dot4") (ZI 0)) (ZI 0)) (NE (V "ws0") (ZI 0))) [EX (CALL "ptlf_bucket_add_term" [V "ba0"; IDX (V "qi4") (ZI 0); IDX (V "term4") (ZI 0)])];
        IF1 (LAND (NE (IDX (V "dot4") (ZI 1)) (ZI 0)) (NE (V "ws1") (ZI 0))) [EX (CALL "ptlf_bucket_add_term" [V "ba1"; IDX (V "qi4") (ZI 1); IDX (V "term4") (ZI 1)])];
        IF1 (LAND (NE (IDX (V "dot4") (ZI 2)) (ZI 0)) (NE (V "ws2") (ZI 0))) [EX (CALL "ptlf_bucket_add_term" [V "ba2"; IDX (V "qi4") (ZI 2); IDX (V "term4") (ZI 2)])];
        IF1 (LAND (NE (IDX (V "dot4") (ZI 3)) (ZI 0)) (NE (V "ws3") (ZI 0))) [EX (CALL "ptlf_bucket_add_term" [V "ba3"; IDX (V "qi4") (ZI 3); IDX (V "term4") (ZI 3)])]
      ];
    FN CT_U16 "ptlf_bucket_finish" [(CP ty_bacc, "ba")]
      [ IF1 (LT (ARR (V "ba") "q_max") (ZI 0)) [RET (ZI 0)];
        DECL ty_acc "acc" (IL [ZI 0; ZI 0]);
        DECL CT_I32 "q_stop" (SUB (ARR (V "ba") "q_max") (ZI 13));
        IF1 (LT (V "q_stop") (ARR (V "ba") "q_min")) [SET (V "q_stop") (ARR (V "ba") "q_min")];
        FOR_ (DECL CT_I32 "qi" (ARR (V "ba") "q_max")) (GE (V "qi") (ARR (V "ba") "q_min")) (EX (DEC (V "qi")))
          [ IF1 (LAND (LT (V "qi") (V "q_stop")) (NE (FLD (V "acc") "sum") (ZI 0))) [CS_Break];
            IF1 (NOT (BAND (IDX (ARR (V "ba") "used") (SHR (CAST CT_U32 (V "qi")) (ZI 5))) (SHL (ZU 1) (BAND (V "qi") (ZI 31))))) [CS_Continue];
            DECL CT_I32 "v" (IDX (ARR (V "ba") "b") (V "qi"));
            IF1 (NE (V "v") (ZI 0))
              [ DECL CT_I32 "qv" (SUB (V "qi") (DIV (V "PTLF_BIAS16") (V "PTLF_RUNGS16")));
                CS_While (LOR (GE (V "v") (ZI 16777216)) (LE (V "v") (ZI (-16777216))))
                  [ SET (V "v") (MUL (SHR (V "v") (ZI 11)) (ZI 1113));
                    EX (INC (V "qv")) ];
                CS_While (LOR (GE (V "v") (ZI 1048576)) (LE (V "v") (ZI (-1048576))))
                  [ SET (V "v") (SHR (MUL (SHR (V "v") (ZI 4)) (ZI 1113)) (ZI 7));
                    EX (INC (V "qv")) ];
                EX (CALL "ptlf_acc_merge" [ADR (V "acc"); V "v"; V "qv"]) ] ];
        RET (CALL "ptlf_acc_finish" [V "acc"])
      ];
    FN CT_Void "ptlf_bucket_add_corr_row"
      [(P ty_bacc, "ba"); (CP ty_qt, "W"); (CT_Size, "rr"); (cp_u8, "hxu8"); (cp_u16, "hxsc"); (cp_i32, "mant")]
      [ IF1 (NOT (ARR (V "W") "corr_i8")) [RETV];
        CDECL CT_Int "ck" (TERN (GT (ARR (V "W") "corr_k") (ZI 0)) (ARR (V "W") "corr_k") (ZI 1));
        FOR_INC CT_Int "cj" (ZI 0) (V "ck")
          [ CDECL CT_Size "slot" (ADD (MUL (V "rr") (CAST CT_Size (V "ck"))) (CAST CT_Size (V "cj")));
            CDECL CT_U16 "cs_w" (IDX (ARR (V "W") "corr_scales") (V "slot"));
            IF1 (EQ (V "cs_w") (ZI 0)) [CS_Continue];
            CDECL CT_Size "cm" (CAST CT_Size (IDX (ARR (V "W") "corr_modes") (V "slot")));
            DECL CT_I32 "dot"
              (CALL "ptlf_dot32_u8_i8_vec"
                    [ ADD (V "hxu8") (MUL (V "cm") (ZI 32));
                      ADD (ARR (V "W") "corr_i8") (MUL (V "slot") (ZI 32));
                      IDX (ARR (V "W") "corr_qsums") (V "slot") ]);
            EX (CALL "ptlf_bucket_add" [V "ba"; V "dot"; V "cs_w"; IDX (V "hxsc") (V "cm"); V "mant"]) ]
      ];
    FN CT_Void "ptlf_acc4_add_corr_row"
      [(P ty_acc4, "acc"); (CT_Int, "lane"); (CP ty_qt, "W"); (CT_Size, "rr"); (cp_u8, "hxu8"); (cp_u16, "hxsc")]
      [ IF1 (NOT (ARR (V "W") "corr_i8")) [RETV];
        CDECL CT_Int "ck" (TERN (GT (ARR (V "W") "corr_k") (ZI 0)) (ARR (V "W") "corr_k") (ZI 1));
        DECL ty_acc "a" (CE_InitList [IDX (ARR (V "acc") "sum") (V "lane"); IDX (ARR (V "acc") "q") (V "lane")]);
        FOR_INC CT_Int "cj" (ZI 0) (V "ck")
          [ CDECL CT_Size "slot" (ADD (MUL (V "rr") (CAST CT_Size (V "ck"))) (CAST CT_Size (V "cj")));
            CDECL CT_U16 "cs_w" (IDX (ARR (V "W") "corr_scales") (V "slot"));
            IF1 (EQ (V "cs_w") (ZI 0)) [CS_Continue];
            CDECL CT_Size "cm" (CAST CT_Size (IDX (ARR (V "W") "corr_modes") (V "slot")));
            CDECL CT_U16 "xs" (IDX (V "hxsc") (V "cm"));
            IF1 (EQ (V "xs") (ZI 0)) [CS_Continue];
            DECL CT_I32 "dot"
              (CALL "ptlf_dot32_u8_i8_vec"
                    [ ADD (V "hxu8") (MUL (V "cm") (ZI 32));
                      ADD (ARR (V "W") "corr_i8") (MUL (V "slot") (ZI 32));
                      IDX (ARR (V "W") "corr_qsums") (V "slot") ]);
            IF1 (EQ (V "dot") (ZI 0)) [CS_Continue];
            DECL CT_I32 "rs_raw" (SUB (ADD (CAST CT_I32 (V "cs_w")) (CAST CT_I32 (V "xs"))) (V "PTLF_BIAS16"));
            DECL CT_I32 "rs" (TERN (LT (V "rs_raw") (ZI 1)) (ZI 1) (TERN (GT (V "rs_raw") (V "PTLF_CODE_MAX16")) (V "PTLF_CODE_MAX16") (V "rs_raw")));
            DECL CT_I32 "cq" (SUB (SHR (V "rs") (ZI 8)) (DIV (V "PTLF_BIAS16") (V "PTLF_RUNGS16")));
            DECL CT_I32 "cs" (SHR (MUL (V "dot") (CALL "ptlf_mant_poly3_s32" [BAND (V "rs") (ZI 255)])) (ZI 13));
            EX (CALL "ptlf_acc_merge" [ADR (V "a"); V "cs"; V "cq"]) ];
        SET (IDX (ARR (V "acc") "sum") (V "lane")) (FLD (V "a") "sum");
        SET (IDX (ARR (V "acc") "q")   (V "lane")) (FLD (V "a") "q")
      ]
  ].

(* --------------------------------------------------------------------- *)
(* 7. Graph Ops 4, 4b, 5, 6 (GEMM/GEMV, Residual Add, Bias, RoPE)        *)
(* --------------------------------------------------------------------- *)

(* Shared helper for merging a non-zero dot product into an accumulator. *)
Local Definition stmt_dot_merge (dot_e wsc_e xsc_e acc_ptr_e : cexpr) : list cstmt :=
  [ DECL CT_I32 "dot" dot_e;
    IF1 (NE (V "dot") (ZI 0))
      [ DECL CT_U16 "rs" (CALL "p16_code_r" [CALL "p16_mul" [wsc_e; xsc_e]]);
        IF1 (NE (V "rs") (ZI 0))
          [ DECL CT_I32 "cq" (SUB (CAST CT_I32 (SHR (V "rs") (ZI 8))) (DIV (V "PTLF_BIAS16") (V "PTLF_RUNGS16")));
            DECL CT_I32 "cs" (SHR (MUL (V "dot") (IDX (V "mant") (BAND (V "rs") (ZI 255)))) (ZI 13));
            EX (CALL "ptlf_acc_merge" [acc_ptr_e; V "cs"; V "cq"]) ] ]
  ].

Definition ptlf_graph_gemm_ast : list cdecl :=
  [ CD_Comment "Graph Op 4: Multi-threaded 4x4 BLAS-tiled maddubs/dpbusd GEMM/GEMV (zero float)";
    FN CT_Void "ptlf_graph_gemm_core"
      [(p_ten, "dst"); (CP ty_qt, "W"); (cp_ten, "x_m7"); (cp_u16, "s_rms"); (CT_Int, "ith"); (CT_Int, "nth")]
      [ CDECL CT_I64 "n_rows" (CAST CT_I64 (ARR (V "W") "n_rows"));
        CDECL CT_I64 "n_tokens" (IDX (ARR (V "x_m7") "ne") (ZI 1));
        CDECL CT_Size "nb" (ARR (V "W") "n_blocks_per_row");
        CDECL CT_Size "nb_pow2" (TERN (ARR (V "W") "nb_pow2") (ARR (V "W") "nb_pow2") (CALL "ptlf_nb_pow2" [V "nb"; V "NULL"]));
        CDECL CT_Int "is_u4" (LAND (EQ (ARR (V "W") "wblks") (V "NULL")) (LAND (EQ (ARR (V "W") "qs_i8") (V "NULL")) (LOR (NE (ARR (V "W") "wblks4") (V "NULL")) (NE (ARR (V "W") "blocks4") (V "NULL")))));
        CDECL CT_Size "stride" (CALL "ptlf_m7_packed_stride" [ARR (V "W") "n_cols"]);
        CDECL CT_U16 "had5_scale" (ZI 16470);
        CS_IfDef "defined(PTLF_HAVE_CUDA)"
          [ IF1 (LAND (NOT (V "is_u4"))
                     (LAND (NE (ARR (V "W") "qs_i8") (V "NULL"))
                           (CALL "ptlf_cuda_enabled" [])))
              [ IF1 (GT (V "ith") (ZI 0)) [RETV];
                CDECL CT_Size "nt_sz" (CAST CT_Size (V "n_tokens"));
                DECL p_i8 "x_i8_cu" (CAST p_i8 (CALL "malloc" [MUL (MUL (V "nt_sz") (V "nb")) (ZI 32)]));
                DECL p_u16 "x_sc_cu" (CAST p_u16 (CALL "malloc" [MUL (MUL (V "nt_sz") (V "nb")) (SZ CT_U16)]));
                IF1 (LAND (NE (V "x_i8_cu") (V "NULL")) (NE (V "x_sc_cu") (V "NULL")))
                  [ FOR_INC CT_Size "tc" (ZI 0) (V "nt_sz")
                      [ DECL p_u8 "base_c" (ADD (CAST p_u8 (ARR (V "x_m7") "data")) (MUL (V "tc") (V "stride")));
                        CDECL cp_u8  "xu8_c" (CALL "ptlf_m7_tok_u8" [V "base_c"; V "nb"]);
                        CDECL cp_u16 "xsc_c" (CALL "ptlf_m7_tok_scales" [V "base_c"; V "nb"]);
                        DECL p_i8 "dst_xi" (ADD (V "x_i8_cu") (MUL (MUL (V "tc") (V "nb")) (ZI 32)));
                        FOR_INC CT_Size "ic" (ZI 0) (MUL (V "nb") (ZI 32))
                          [ SET (IDX (V "dst_xi") (V "ic")) (CAST CT_I8 (BXOR (IDX (V "xu8_c") (V "ic")) (ZU 128))) ];
                        EX (CALL "memcpy" [ADD (V "x_sc_cu") (MUL (V "tc") (V "nb")); V "xsc_c"; MUL (V "nb") (SZ CT_U16)]) ];
                    DECL CT_Int "cu_ok"
                      (CALL "ptlf_cuda_m_gemm_run"
                        [ CAST p_u16 (ARR (V "dst") "data"); ARR (V "W") "qs_i8"; ARR (V "W") "scales";
                          ARR (V "W") "row_scales"; V "x_i8_cu"; V "x_sc_cu"; ARR (V "W") "s_T";
                          V "had5_scale"; CAST CT_U32 (V "n_rows"); CAST CT_U32 (V "n_tokens"); CAST CT_U32 (V "nb") ]);
                    EX (CALL "free" [V "x_i8_cu"]);
                    EX (CALL "free" [V "x_sc_cu"]);
                    IF1 (V "cu_ok")
                      [ IF1 (NE (V "s_rms") (V "NULL"))
                          [ FOR_INC CT_Size "tc" (ZI 0) (V "nt_sz")
                              [ DECL p_u16 "drow_c" (ADD (CAST p_u16 (ARR (V "dst") "data")) (MUL (V "tc") (CAST CT_Size (V "n_rows"))));
                                CDECL CT_U16 "sr_c" (IDX (V "s_rms") (V "tc"));
                                FOR_INC CT_Size "rc" (ZI 0) (CAST CT_Size (V "n_rows"))
                                  [ SET (IDX (V "drow_c") (V "rc")) (CALL "p16_mul" [V "sr_c"; IDX (V "drow_c") (V "rc")]) ] ] ];
                        RETV ] ];
                EX (CALL "free" [V "x_i8_cu"]);
                EX (CALL "free" [V "x_sc_cu"]) ] ] [];
        CDECL cp_i32 "mant" (CALL "p16_mant_table" []);
        CDECL CT_I64 "r0" (DIV (MUL (V "n_rows") (V "ith")) (V "nth"));
        CDECL CT_I64 "r1" (DIV (MUL (V "n_rows") (ADD (V "ith") (ZI 1))) (V "nth"));
        DECL CT_I64 "r" (V "r0");
        CS_IfDef "defined(__AMX_TILE__) && defined(__AMX_INT8__) && defined(__linux__)"
          [ CDECL CT_I64 "r_amx_start" (BAND (ADD (V "r0") (ZI 15)) (BNOT (CAST CT_I64 (ZI 15))));
            CDECL CT_I64 "r_amx_end"   (BAND (V "r1") (BNOT (CAST CT_I64 (ZI 15))));
            CDECL CT_I64 "n_tok_amx"   (BAND (V "n_tokens") (BNOT (CAST CT_I64 (ZI 15))));
            IF1 (LAND (NOT (V "is_u4"))
                 (LAND (ARR (V "W") "amx_b")
                 (LAND (GE (V "n_tokens") (ZI 16))
                 (LAND (GT (V "r_amx_end") (V "r_amx_start"))
                       (CALL "ptlf_amx_enable_once" [])))))
              [ CS_Comment "Row prefix [r0, r_amx_start)";
                FOR_INC CT_I64 "rp" (V "r0") (V "r_amx_start")
                  [ CDECL cp_i8 "wi8" (ADD (ARR (V "W") "qs_i8") (MUL (MUL (CAST CT_Size (V "rp")) (V "nb")) (ZI 32)));
                    CDECL cp_u16 "wsc" (ADD (ARR (V "W") "scales") (MUL (CAST CT_Size (V "rp")) (V "nb")));
                    CDECL cp_i16 "wqs" (ADD (ARR (V "W") "qsums") (MUL (CAST CT_Size (V "rp")) (V "nb")));
                    CDECL CT_U16 "srt" (CALL "p16_mul" [ARR (V "W") "s_T"; IDX (ARR (V "W") "row_scales") (V "rp")]);
                    FOR_INC CT_I64 "t" (ZI 0) (V "n_tokens")
                      [ DECL p_u8 "base" (ADD (CAST p_u8 (ARR (V "x_m7") "data")) (MUL (CAST CT_Size (V "t")) (V "stride")));
                        CDECL cp_u8  "xu8"  (CALL "ptlf_m7_tok_u8" [V "base"; V "nb"]);
                        CDECL cp_u16 "xsc"  (CALL "ptlf_m7_tok_scales" [V "base"; V "nb"]);
                        CDECL cp_u8  "hxu8" (CALL "ptlf_m7_tok_hxu8" [V "base"; V "nb"]);
                        CDECL cp_u16 "hxsc" (CALL "ptlf_m7_tok_hxscales" [V "base"; V "nb"; V "nb_pow2"]);
                        DECL ty_acc "acc" (IL [ZI 0; ZI 0]);
                        FOR_INC CT_Size "b" (ZI 0) (V "nb")
                          (stmt_dot_merge
                             (CALL "ptlf_dot32_u8_i8_vec" [ADD (V "xu8") (MUL (V "b") (ZI 32)); ADD (V "wi8") (MUL (V "b") (ZI 32)); IDX (V "wqs") (V "b")])
                             (IDX (V "wsc") (V "b")) (IDX (V "xsc") (V "b")) (ADR (V "acc")));
                        EX (CALL "ptlf_acc_add_corr_row" [ADR (V "acc"); V "W"; CAST CT_Size (V "rp"); V "hxu8"; V "hxsc"; V "mant"]);
                        DECL CT_U16 "val" (CALL "p16_mul" [V "srt"; CALL "p16_mul" [V "had5_scale"; CALL "ptlf_acc_finish" [V "acc"]]]);
                        SET (IDX (CAST p_u16 (ARR (V "dst") "data")) (ADD (MUL (CAST CT_Size (V "t")) (V "n_rows")) (CAST CT_Size (V "rp"))))
                            (TERN (V "s_rms") (CALL "p16_mul" [IDX (V "s_rms") (V "t"); V "val"]) (V "val")) ] ];
                CS_Comment "16x16 AMX-INT8 _tile_dpbusd over [r_amx_start, r_amx_end) x [0, n_tok_amx)";
                EX (CALL "ptlf_amx_load_cfg_16x16_k32" []);
                FOR_ (DECL CT_I64 "ra" (V "r_amx_start")) (LT (V "ra") (V "r_amx_end")) (SET_ADD (V "ra") (ZI 16))
                  [ CDECL CT_Size "panel" (DIV (CAST CT_Size (V "ra")) (ZI 16));
                    DA cp_u16 "wsc" [16%nat];
                    DA cp_i16 "wqs" [16%nat];
                    DA CT_U16 "srt" [16%nat];
                    FOR_INC CT_Int "ri" (ZI 0) (ZI 16)
                      [ DECL CT_Size "rr" (CAST CT_Size (ADD (V "ra") (V "ri")));
                        SET (IDX (V "wsc") (V "ri")) (ADD (ARR (V "W") "scales") (MUL (V "rr") (V "nb")));
                        SET (IDX (V "wqs") (V "ri")) (ADD (ARR (V "W") "qsums")  (MUL (V "rr") (V "nb")));
                        SET (IDX (V "srt") (V "ri")) (CALL "p16_mul" [ARR (V "W") "s_T"; IDX (ARR (V "W") "row_scales") (V "rr")]) ];
                    FOR_ (DECL CT_I64 "ta" (ZI 0)) (LT (V "ta") (V "n_tok_amx")) (SET_ADD (V "ta") (ZI 16))
                      [ DA cp_u16 "xsc"  [16%nat];
                        DA cp_u8  "hxu8" [16%nat];
                        DA cp_u16 "hxsc" [16%nat];
                        DA ty_acc "acc"  [16%nat; 16%nat];
                        FOR_INC CT_Int "ti" (ZI 0) (ZI 16)
                          [ DECL p_u8 "base" (ADD (CAST p_u8 (ARR (V "x_m7") "data")) (MUL (CAST CT_Size (ADD (V "ta") (V "ti"))) (V "stride")));
                            SET (IDX (V "xsc")  (V "ti")) (CALL "ptlf_m7_tok_scales" [V "base"; V "nb"]);
                            SET (IDX (V "hxu8") (V "ti")) (CALL "ptlf_m7_tok_hxu8" [V "base"; V "nb"]);
                            SET (IDX (V "hxsc") (V "ti")) (CALL "ptlf_m7_tok_hxscales" [V "base"; V "nb"; V "nb_pow2"]);
                            FOR_INC CT_Int "ri" (ZI 0) (ZI 16)
                              [ SET (FLD (IDX (IDX (V "acc") (V "ri")) (V "ti")) "sum") (ZI 0);
                                SET (FLD (IDX (IDX (V "acc") (V "ri")) (V "ti")) "q")   (ZI 0) ] ];
                        DECL p_u8 "x_t0_base" (ADD (CAST p_u8 (ARR (V "x_m7") "data")) (MUL (CAST CT_Size (V "ta")) (V "stride")));
                        CDECL cp_u8 "x_u8_t0" (CALL "ptlf_m7_tok_u8" [V "x_t0_base"; V "nb"]);
                        CS_IfDef "defined(__AVX512F__) && defined(__AVX512DQ__)"
                          [ DA CT_I32 "acc_sum" [16%nat; 16%nat];
                            DA CT_I32 "acc_q"   [16%nat; 16%nat];
                            EX (CALL "memset" [V "acc_sum"; ZI 0; SZE (V "acc_sum")]);
                            EX (CALL "memset" [V "acc_q";   ZI 0; SZE (V "acc_q")]);
                            FOR_INC CT_Size "b" (ZI 0) (V "nb")
                              [ DA CT_I32 "dots" [256%nat];
                                DA CT_U16 "wsc16" [16%nat];
                                DA CT_I32 "wqs16_sh7" [16%nat];
                                DA CT_U16 "xsc16" [16%nat];
                                FOR_INC CT_Int "i" (ZI 0) (ZI 16)
                                  [ SET (IDX (V "wsc16") (V "i")) (IDX (IDX (V "wsc") (V "i")) (V "b"));
                                    SET (IDX (V "wqs16_sh7") (V "i")) (SHL (CAST CT_I32 (IDX (IDX (V "wqs") (V "i")) (V "b"))) (ZI 7));
                                    SET (IDX (V "xsc16") (V "i")) (IDX (IDX (V "xsc") (V "i")) (V "b")) ];
                                EX (CALL "ptlf_amx_dpbusd_16x16_k32"
                                      [ V "dots"; ADD (V "x_u8_t0") (MUL (V "b") (ZI 32)); V "stride";
                                        ADD (ARR (V "W") "amx_b") (MUL (ADD (MUL (V "panel") (V "nb")) (V "b")) (ZI 512)) ]);
                                EX (CALL "ptlf_amx_merge_16x16_k32"
                                      [V "acc_sum"; V "acc_q"; V "dots"; V "wsc16"; V "wqs16_sh7"; V "xsc16"]) ];
                            FOR_INC CT_Int "ti" (ZI 0) (ZI 16)
                              [ FOR_INC CT_Int "ri" (ZI 0) (ZI 16)
                                  [ SET (FLD (IDX (IDX (V "acc") (V "ri")) (V "ti")) "sum") (IDX (IDX (V "acc_sum") (V "ti")) (V "ri"));
                                    SET (FLD (IDX (IDX (V "acc") (V "ri")) (V "ti")) "q")   (IDX (IDX (V "acc_q")   (V "ti")) (V "ri")) ] ] ]
                          [ FOR_INC CT_Size "b" (ZI 0) (V "nb")
                              [ DA CT_I32 "dots" [256%nat];
                                EX (CALL "ptlf_amx_dpbusd_16x16_k32"
                                      [ V "dots"; ADD (V "x_u8_t0") (MUL (V "b") (ZI 32)); V "stride";
                                        ADD (ARR (V "W") "amx_b") (MUL (ADD (MUL (V "panel") (V "nb")) (V "b")) (ZI 512)) ]);
                                FOR_INC CT_Int "ti" (ZI 0) (ZI 16)
                                  [ CDECL CT_U16 "xs" (IDX (IDX (V "xsc") (V "ti")) (V "b"));
                                    CDECL cp_i32 "drow" (ADD (V "dots") (MUL (V "ti") (ZI 16)));
                                    FOR_INC CT_Int "ri" (ZI 0) (ZI 16)
                                      (stmt_dot_merge
                                         (SUB (IDX (V "drow") (V "ri")) (SHL (CAST CT_I32 (IDX (IDX (V "wqs") (V "ri")) (V "b"))) (ZI 7)))
                                         (IDX (IDX (V "wsc") (V "ri")) (V "b")) (V "xs")
                                         (ADR (IDX (IDX (V "acc") (V "ri")) (V "ti")))) ] ] ];
                        IF1 (ARR (V "W") "corr_i8")
                          [ FOR_INC CT_Int "ri" (ZI 0) (ZI 16)
                              [ CDECL CT_Size "rr" (CAST CT_Size (ADD (V "ra") (V "ri")));
                                FOR_INC CT_Int "ti" (ZI 0) (ZI 16)
                                  [ EX (CALL "ptlf_acc_add_corr_row"
                                          [ADR (IDX (IDX (V "acc") (V "ri")) (V "ti")); V "W"; V "rr";
                                           IDX (V "hxu8") (V "ti"); IDX (V "hxsc") (V "ti"); V "mant"]) ] ] ];
                        FOR_INC CT_Int "ri" (ZI 0) (ZI 16)
                          [ FOR_INC CT_Int "ti" (ZI 0) (ZI 16)
                              [ DECL CT_U16 "val" (CALL "p16_mul" [IDX (V "srt") (V "ri"); CALL "p16_mul" [V "had5_scale"; CALL "ptlf_acc_finish" [IDX (IDX (V "acc") (V "ri")) (V "ti")]]]);
                                SET (IDX (CAST p_u16 (ARR (V "dst") "data"))
                                         (ADD (MUL (CAST CT_Size (ADD (V "ta") (V "ti"))) (V "n_rows")) (CAST CT_Size (ADD (V "ra") (V "ri")))))
                                    (TERN (V "s_rms") (CALL "p16_mul" [IDX (V "s_rms") (ADD (V "ta") (V "ti")); V "val"]) (V "val")) ] ] ];
                    CS_Comment "Token tail [n_tok_amx, n_tokens) for rows [ra, ra + 16)";
                    FOR_INC CT_I64 "t" (V "n_tok_amx") (V "n_tokens")
                      [ DECL p_u8 "base" (ADD (CAST p_u8 (ARR (V "x_m7") "data")) (MUL (CAST CT_Size (V "t")) (V "stride")));
                        CDECL cp_u8  "xu8"  (CALL "ptlf_m7_tok_u8" [V "base"; V "nb"]);
                        CDECL cp_u16 "xsc"  (CALL "ptlf_m7_tok_scales" [V "base"; V "nb"]);
                        CDECL cp_u8  "hxu8" (CALL "ptlf_m7_tok_hxu8" [V "base"; V "nb"]);
                        CDECL cp_u16 "hxsc" (CALL "ptlf_m7_tok_hxscales" [V "base"; V "nb"; V "nb_pow2"]);
                        FOR_INC CT_Int "ri" (ZI 0) (ZI 16)
                          [ CDECL CT_Size "rr" (CAST CT_Size (ADD (V "ra") (V "ri")));
                            CDECL cp_i8 "wi8" (ADD (ARR (V "W") "qs_i8") (MUL (MUL (V "rr") (V "nb")) (ZI 32)));
                            DECL ty_acc "acc" (IL [ZI 0; ZI 0]);
                            FOR_INC CT_Size "b" (ZI 0) (V "nb")
                              (stmt_dot_merge
                                 (CALL "ptlf_dot32_u8_i8_vec" [ADD (V "xu8") (MUL (V "b") (ZI 32)); ADD (V "wi8") (MUL (V "b") (ZI 32)); IDX (IDX (V "wqs") (V "ri")) (V "b")])
                                 (IDX (IDX (V "wsc") (V "ri")) (V "b")) (IDX (V "xsc") (V "b")) (ADR (V "acc")));
                            EX (CALL "ptlf_acc_add_corr_row" [ADR (V "acc"); V "W"; V "rr"; V "hxu8"; V "hxsc"; V "mant"]);
                            DECL CT_U16 "val" (CALL "p16_mul" [IDX (V "srt") (V "ri"); CALL "p16_mul" [V "had5_scale"; CALL "ptlf_acc_finish" [V "acc"]]]);
                            SET (IDX (CAST p_u16 (ARR (V "dst") "data")) (ADD (MUL (CAST CT_Size (V "t")) (V "n_rows")) (V "rr")))
                                (TERN (V "s_rms") (CALL "p16_mul" [IDX (V "s_rms") (V "t"); V "val"]) (V "val")) ] ] ];
                EX (CALL "_tile_release" []);
                SET (V "r") (V "r_amx_end") ] ]
          [];
        IF1 (LAND (NOT (V "is_u4")) (LAND (NE (ARR (V "W") "wblks") (V "NULL")) (NOT (ARR (V "W") "corr_i8"))))
          [ FOR_ CS_Skip (LE (ADD (V "r") (ZI 8)) (V "r1")) (SET_ADD (V "r") (ZI 8))
              [ DA CT_U16 "s_row_eff8" [8%nat];
                DA (CP ty_wblk) "wb8" [8%nat];
                FOR_INC CT_Int "ri" (ZI 0) (ZI 8)
                  [ CDECL CT_Size "rr" (CAST CT_Size (ADD (V "r") (V "ri")));
                    SET (IDX (V "wb8") (V "ri")) (ADD (ARR (V "W") "wblks") (MUL (V "rr") (V "nb")));
                    SET (IDX (V "s_row_eff8") (V "ri")) (CALL "p16_mul" [CALL "p16_mul" [ARR (V "W") "s_T"; IDX (ARR (V "W") "row_scales") (V "rr")]; V "had5_scale"]) ];
                DECL CT_I64 "t" (ZI 0);
                FOR_ CS_Skip (LE (ADD (V "t") (ZI 4)) (V "n_tokens")) (SET_ADD (V "t") (ZI 4))
                  [ DA cp_u8  "xu8" [4%nat];
                    DA cp_u16 "xsc" [4%nat];
                    DA ty_acc8 "acc8" [4%nat];
                    FOR_INC CT_Int "ti" (ZI 0) (ZI 4)
                      [ DECL p_u8 "base" (ADD (CAST p_u8 (ARR (V "x_m7") "data")) (MUL (CAST CT_Size (ADD (V "t") (V "ti"))) (V "stride")));
                        SET (IDX (V "xu8") (V "ti")) (CALL "ptlf_m7_tok_u8" [V "base"; V "nb"]);
                        SET (IDX (V "xsc") (V "ti")) (CALL "ptlf_m7_tok_scales" [V "base"; V "nb"]);
                        EX (CALL "ptlf_acc8_init" [ADR (IDX (V "acc8") (V "ti"))]) ];
                    FOR_INC CT_Size "b" (ZI 0) (V "nb")
                      [ FOR_INC CT_Int "ti" (ZI 0) (ZI 4)
                          [ CDECL CT_U16 "xst" (IDX (IDX (V "xsc") (V "ti")) (V "b"));
                            IF1 (EQ (V "xst") (ZI 0)) [CS_Continue];
                            CDECL cp_u8 "xp" (ADD (IDX (V "xu8") (V "ti")) (MUL (V "b") (ZI 32)));
                            DA CT_I32 "dot8" [8%nat];
                            EX (CALL "ptlf_dot32_u8_i8_x4"
                                  [ V "dot8"; V "xp";
                                    FLD (IDX (IDX (V "wb8") (ZI 0)) (V "b")) "qs"; FLD (IDX (IDX (V "wb8") (ZI 1)) (V "b")) "qs";
                                    FLD (IDX (IDX (V "wb8") (ZI 2)) (V "b")) "qs"; FLD (IDX (IDX (V "wb8") (ZI 3)) (V "b")) "qs";
                                    FLD (IDX (IDX (V "wb8") (ZI 0)) (V "b")) "qsum"; FLD (IDX (IDX (V "wb8") (ZI 1)) (V "b")) "qsum";
                                    FLD (IDX (IDX (V "wb8") (ZI 2)) (V "b")) "qsum"; FLD (IDX (IDX (V "wb8") (ZI 3)) (V "b")) "qsum" ]);
                            EX (CALL "ptlf_dot32_u8_i8_x4"
                                  [ ADD (V "dot8") (ZI 4); V "xp";
                                    FLD (IDX (IDX (V "wb8") (ZI 4)) (V "b")) "qs"; FLD (IDX (IDX (V "wb8") (ZI 5)) (V "b")) "qs";
                                    FLD (IDX (IDX (V "wb8") (ZI 6)) (V "b")) "qs"; FLD (IDX (IDX (V "wb8") (ZI 7)) (V "b")) "qs";
                                    FLD (IDX (IDX (V "wb8") (ZI 4)) (V "b")) "qsum"; FLD (IDX (IDX (V "wb8") (ZI 5)) (V "b")) "qsum";
                                    FLD (IDX (IDX (V "wb8") (ZI 6)) (V "b")) "qsum"; FLD (IDX (IDX (V "wb8") (ZI 7)) (V "b")) "qsum" ]);
                            EX (CALL "ptlf_acc8_merge_dots"
                                  [ ADR (IDX (V "acc8") (V "ti")); V "dot8";
                                    FLD (IDX (IDX (V "wb8") (ZI 0)) (V "b")) "scale"; FLD (IDX (IDX (V "wb8") (ZI 1)) (V "b")) "scale";
                                    FLD (IDX (IDX (V "wb8") (ZI 2)) (V "b")) "scale"; FLD (IDX (IDX (V "wb8") (ZI 3)) (V "b")) "scale";
                                    FLD (IDX (IDX (V "wb8") (ZI 4)) (V "b")) "scale"; FLD (IDX (IDX (V "wb8") (ZI 5)) (V "b")) "scale";
                                    FLD (IDX (IDX (V "wb8") (ZI 6)) (V "b")) "scale"; FLD (IDX (IDX (V "wb8") (ZI 7)) (V "b")) "scale";
                                    V "xst" ]) ] ];
                    FOR_INC CT_Int "ti" (ZI 0) (ZI 4)
                      [ DA CT_U16 "out8" [8%nat];
                        EX (CALL "ptlf_acc8_finish" [V "out8"; ADR (IDX (V "acc8") (V "ti"))]);
                        FOR_INC CT_Int "ri" (ZI 0) (ZI 8)
                          [ DECL CT_U16 "val" (CALL "p16_mul" [IDX (V "s_row_eff8") (V "ri"); IDX (V "out8") (V "ri")]);
                            SET (IDX (CAST p_u16 (ARR (V "dst") "data"))
                                     (ADD (MUL (CAST CT_Size (ADD (V "t") (V "ti"))) (V "n_rows")) (CAST CT_Size (ADD (V "r") (V "ri")))))
                                (TERN (V "s_rms") (CALL "p16_mul" [IDX (V "s_rms") (ADD (V "t") (V "ti")); V "val"]) (V "val")) ] ] ];
                FOR_ CS_Skip (LT (V "t") (V "n_tokens")) (EX (INC (V "t")))
                  [ DECL p_u8 "base" (ADD (CAST p_u8 (ARR (V "x_m7") "data")) (MUL (CAST CT_Size (V "t")) (V "stride")));
                    CDECL cp_u8  "xu8" (CALL "ptlf_m7_tok_u8" [V "base"; V "nb"]);
                    CDECL cp_u16 "xsc" (CALL "ptlf_m7_tok_scales" [V "base"; V "nb"]);
                    CS_Decl false false ty_acc8 "acc8" None;
                    EX (CALL "ptlf_acc8_init" [ADR (V "acc8")]);
                    FOR_INC CT_Size "b" (ZI 0) (V "nb")
                      [ CDECL CT_U16 "xs" (IDX (V "xsc") (V "b"));
                        IF1 (EQ (V "xs") (ZI 0)) [CS_Continue];
                        CDECL cp_u8 "xp" (ADD (V "xu8") (MUL (V "b") (ZI 32)));
                        DA CT_I32 "dot8" [8%nat];
                        EX (CALL "ptlf_dot32_u8_i8_x4"
                              [ V "dot8"; V "xp";
                                FLD (IDX (IDX (V "wb8") (ZI 0)) (V "b")) "qs"; FLD (IDX (IDX (V "wb8") (ZI 1)) (V "b")) "qs";
                                FLD (IDX (IDX (V "wb8") (ZI 2)) (V "b")) "qs"; FLD (IDX (IDX (V "wb8") (ZI 3)) (V "b")) "qs";
                                FLD (IDX (IDX (V "wb8") (ZI 0)) (V "b")) "qsum"; FLD (IDX (IDX (V "wb8") (ZI 1)) (V "b")) "qsum";
                                FLD (IDX (IDX (V "wb8") (ZI 2)) (V "b")) "qsum"; FLD (IDX (IDX (V "wb8") (ZI 3)) (V "b")) "qsum" ]);
                        EX (CALL "ptlf_dot32_u8_i8_x4"
                              [ ADD (V "dot8") (ZI 4); V "xp";
                                FLD (IDX (IDX (V "wb8") (ZI 4)) (V "b")) "qs"; FLD (IDX (IDX (V "wb8") (ZI 5)) (V "b")) "qs";
                                FLD (IDX (IDX (V "wb8") (ZI 6)) (V "b")) "qs"; FLD (IDX (IDX (V "wb8") (ZI 7)) (V "b")) "qs";
                                FLD (IDX (IDX (V "wb8") (ZI 4)) (V "b")) "qsum"; FLD (IDX (IDX (V "wb8") (ZI 5)) (V "b")) "qsum";
                                FLD (IDX (IDX (V "wb8") (ZI 6)) (V "b")) "qsum"; FLD (IDX (IDX (V "wb8") (ZI 7)) (V "b")) "qsum" ]);
                        EX (CALL "ptlf_acc8_merge_dots"
                              [ ADR (V "acc8"); V "dot8";
                                FLD (IDX (IDX (V "wb8") (ZI 0)) (V "b")) "scale"; FLD (IDX (IDX (V "wb8") (ZI 1)) (V "b")) "scale";
                                FLD (IDX (IDX (V "wb8") (ZI 2)) (V "b")) "scale"; FLD (IDX (IDX (V "wb8") (ZI 3)) (V "b")) "scale";
                                FLD (IDX (IDX (V "wb8") (ZI 4)) (V "b")) "scale"; FLD (IDX (IDX (V "wb8") (ZI 5)) (V "b")) "scale";
                                FLD (IDX (IDX (V "wb8") (ZI 6)) (V "b")) "scale"; FLD (IDX (IDX (V "wb8") (ZI 7)) (V "b")) "scale";
                                V "xs" ]) ];
                    DA CT_U16 "out8" [8%nat];
                    EX (CALL "ptlf_acc8_finish" [V "out8"; ADR (V "acc8")]);
                    FOR_INC CT_Int "ri" (ZI 0) (ZI 8)
                      [ DECL CT_U16 "val" (CALL "p16_mul" [IDX (V "s_row_eff8") (V "ri"); IDX (V "out8") (V "ri")]);
                        SET (IDX (CAST p_u16 (ARR (V "dst") "data"))
                                 (ADD (MUL (CAST CT_Size (V "t")) (V "n_rows")) (CAST CT_Size (ADD (V "r") (V "ri")))))
                            (TERN (V "s_rms") (CALL "p16_mul" [IDX (V "s_rms") (V "t"); V "val"]) (V "val")) ] ] ] ];
        FOR_ CS_Skip (LE (ADD (V "r") (ZI 4)) (V "r1")) (SET_ADD (V "r") (ZI 4))
          [ DA cp_i8 "wi8" [4%nat];
            DA (CP ty_blk4) "wb4" [4%nat];
            DA cp_u16 "wsc" [4%nat];
            DA cp_i16 "wqs" [4%nat];
            DA CT_U16 "s_row_eff" [4%nat];
            FOR_INC CT_Int "ri" (ZI 0) (ZI 4)
              [ DECL CT_Size "rr" (CAST CT_Size (ADD (V "r") (V "ri")));
                SET (IDX (V "wi8") (V "ri")) (TERN (ARR (V "W") "qs_i8")  (ADD (ARR (V "W") "qs_i8")  (MUL (MUL (V "rr") (V "nb")) (ZI 32))) (V "NULL"));
                SET (IDX (V "wb4") (V "ri")) (TERN (ARR (V "W") "blocks4") (ADD (ARR (V "W") "blocks4") (MUL (V "rr") (V "nb"))) (V "NULL"));
                SET (IDX (V "wsc") (V "ri")) (TERN (ARR (V "W") "scales") (ADD (ARR (V "W") "scales") (MUL (V "rr") (V "nb"))) (V "NULL"));
                SET (IDX (V "wqs") (V "ri")) (TERN (ARR (V "W") "qsums")  (ADD (ARR (V "W") "qsums")  (MUL (V "rr") (V "nb"))) (V "NULL"));
                SET (IDX (V "s_row_eff") (V "ri")) (CALL "p16_mul" [CALL "p16_mul" [ARR (V "W") "s_T"; IDX (ARR (V "W") "row_scales") (V "rr")]; V "had5_scale"]) ];
            DECL CT_I64 "t" (ZI 0);
            FOR_ CS_Skip (LE (ADD (V "t") (ZI 4)) (V "n_tokens")) (SET_ADD (V "t") (ZI 4))
              [ DA cp_u8  "xu8"  [4%nat];
                DA cp_u16 "xsc"  [4%nat];
                DA cp_u8  "hxu8" [4%nat];
                DA cp_u16 "hxsc" [4%nat];
                DA ty_acc4 "acc" [4%nat];
                FOR_INC CT_Int "ti" (ZI 0) (ZI 4)
                  [ DECL p_u8 "base" (ADD (CAST p_u8 (ARR (V "x_m7") "data")) (MUL (CAST CT_Size (ADD (V "t") (V "ti"))) (V "stride")));
                    SET (IDX (V "xu8")  (V "ti")) (CALL "ptlf_m7_tok_u8" [V "base"; V "nb"]);
                    SET (IDX (V "xsc")  (V "ti")) (CALL "ptlf_m7_tok_scales" [V "base"; V "nb"]);
                    SET (IDX (V "hxu8") (V "ti")) (CALL "ptlf_m7_tok_hxu8" [V "base"; V "nb"]);
                    SET (IDX (V "hxsc") (V "ti")) (CALL "ptlf_m7_tok_hxscales" [V "base"; V "nb"; V "nb_pow2"]);
                    EX (CALL "ptlf_acc4_init" [ADR (IDX (V "acc") (V "ti"))]) ];
                IF2 (LAND (NOT (V "is_u4")) (NE (ARR (V "W") "wblks") (V "NULL")))
                  [ DAI (CP ty_wblk) "wba" [4%nat]
                      [ ADD (ARR (V "W") "wblks") (MUL (CAST CT_Size (V "r")) (V "nb"));
                        ADD (ARR (V "W") "wblks") (MUL (CAST CT_Size (ADD (V "r") (ZI 1))) (V "nb"));
                        ADD (ARR (V "W") "wblks") (MUL (CAST CT_Size (ADD (V "r") (ZI 2))) (V "nb"));
                        ADD (ARR (V "W") "wblks") (MUL (CAST CT_Size (ADD (V "r") (ZI 3))) (V "nb")) ];
                    FOR_INC CT_Size "b" (ZI 0) (V "nb")
                      [ DAI cp_u8 "xp" [4%nat]
                          [ ADD (IDX (V "xu8") (ZI 0)) (MUL (V "b") (ZI 32));
                            ADD (IDX (V "xu8") (ZI 1)) (MUL (V "b") (ZI 32));
                            ADD (IDX (V "xu8") (ZI 2)) (MUL (V "b") (ZI 32));
                            ADD (IDX (V "xu8") (ZI 3)) (MUL (V "b") (ZI 32)) ];
                        CDAI CT_U16 "xs" [4%nat]
                          [ IDX (IDX (V "xsc") (ZI 0)) (V "b");
                            IDX (IDX (V "xsc") (ZI 1)) (V "b");
                            IDX (IDX (V "xsc") (ZI 2)) (V "b");
                            IDX (IDX (V "xsc") (ZI 3)) (V "b") ];
                        FOR_INC CT_Int "ti" (ZI 0) (ZI 4)
                          [ CDECL CT_U16 "xst" (IDX (V "xs") (V "ti"));
                            IF1 (EQ (V "xst") (ZI 0)) [CS_Continue];
                            DA CT_I32 "dot4" [4%nat];
                            EX (CALL "ptlf_dot32_u8_i8_x4"
                                  [ V "dot4"; IDX (V "xp") (V "ti");
                                    FLD (IDX (IDX (V "wba") (ZI 0)) (V "b")) "qs"; FLD (IDX (IDX (V "wba") (ZI 1)) (V "b")) "qs";
                                    FLD (IDX (IDX (V "wba") (ZI 2)) (V "b")) "qs"; FLD (IDX (IDX (V "wba") (ZI 3)) (V "b")) "qs";
                                    FLD (IDX (IDX (V "wba") (ZI 0)) (V "b")) "qsum"; FLD (IDX (IDX (V "wba") (ZI 1)) (V "b")) "qsum";
                                    FLD (IDX (IDX (V "wba") (ZI 2)) (V "b")) "qsum"; FLD (IDX (IDX (V "wba") (ZI 3)) (V "b")) "qsum" ]);
                            EX (CALL "ptlf_acc4_merge_dots"
                                  [ ADR (IDX (V "acc") (V "ti")); V "dot4";
                                    FLD (IDX (IDX (V "wba") (ZI 0)) (V "b")) "scale"; FLD (IDX (IDX (V "wba") (ZI 1)) (V "b")) "scale";
                                    FLD (IDX (IDX (V "wba") (ZI 2)) (V "b")) "scale"; FLD (IDX (IDX (V "wba") (ZI 3)) (V "b")) "scale";
                                    V "xst" ]) ] ] ]
                  [ IF2 (NE (ARR (V "W") "wblks4") (V "NULL"))
                      [ DAI (CP ty_wblk4) "w4a" [4%nat]
                          [ ADD (ARR (V "W") "wblks4") (MUL (CAST CT_Size (V "r")) (V "nb"));
                            ADD (ARR (V "W") "wblks4") (MUL (CAST CT_Size (ADD (V "r") (ZI 1))) (V "nb"));
                            ADD (ARR (V "W") "wblks4") (MUL (CAST CT_Size (ADD (V "r") (ZI 2))) (V "nb"));
                            ADD (ARR (V "W") "wblks4") (MUL (CAST CT_Size (ADD (V "r") (ZI 3))) (V "nb")) ];
                        FOR_INC CT_Size "b" (ZI 0) (V "nb")
                          [ DA CT_I8 "wtmp" [4%nat; 32%nat];
                            FOR_INC CT_Int "ri" (ZI 0) (ZI 4)
                              [ EX (CALL "ptlf_unpack_u4_block_i8" [IDX (V "wtmp") (V "ri"); ARR (V "W") "bpw"; FLD (IDX (IDX (V "w4a") (V "ri")) (V "b")) "qs"]) ];
                            FOR_INC CT_Int "ti" (ZI 0) (ZI 4)
                              [ CDECL CT_U16 "xst" (IDX (IDX (V "xsc") (V "ti")) (V "b"));
                                IF1 (EQ (V "xst") (ZI 0)) [CS_Continue];
                                DA CT_I32 "dot4" [4%nat];
                                EX (CALL "ptlf_dot32_u8_i8_x4"
                                      [ V "dot4"; ADD (IDX (V "xu8") (V "ti")) (MUL (V "b") (ZI 32));
                                        IDX (V "wtmp") (ZI 0); IDX (V "wtmp") (ZI 1); IDX (V "wtmp") (ZI 2); IDX (V "wtmp") (ZI 3);
                                        FLD (IDX (IDX (V "w4a") (ZI 0)) (V "b")) "qsum"; FLD (IDX (IDX (V "w4a") (ZI 1)) (V "b")) "qsum";
                                        FLD (IDX (IDX (V "w4a") (ZI 2)) (V "b")) "qsum"; FLD (IDX (IDX (V "w4a") (ZI 3)) (V "b")) "qsum" ]);
                                EX (CALL "ptlf_acc4_merge_dots"
                                      [ ADR (IDX (V "acc") (V "ti")); V "dot4";
                                        FLD (IDX (IDX (V "w4a") (ZI 0)) (V "b")) "scale"; FLD (IDX (IDX (V "w4a") (ZI 1)) (V "b")) "scale";
                                        FLD (IDX (IDX (V "w4a") (ZI 2)) (V "b")) "scale"; FLD (IDX (IDX (V "w4a") (ZI 3)) (V "b")) "scale";
                                        V "xst" ]) ] ] ]
                      [ FOR_INC CT_Size "b" (ZI 0) (V "nb")
                          [ DA CT_I8 "wtmp" [4%nat; 32%nat];
                            DA cp_i8 "wp" [4%nat];
                            IF2 (V "is_u4")
                              [ FOR_INC CT_Int "ri" (ZI 0) (ZI 4)
                                  [ EX (CALL "ptlf_unpack_u4_block_i8" [IDX (V "wtmp") (V "ri"); ARR (V "W") "bpw"; FLD (IDX (IDX (V "wb4") (V "ri")) (V "b")) "qs"]);
                                    SET (IDX (V "wp") (V "ri")) (IDX (V "wtmp") (V "ri")) ] ]
                              [ FOR_INC CT_Int "ri" (ZI 0) (ZI 4)
                                  [ SET (IDX (V "wp") (V "ri")) (ADD (IDX (V "wi8") (V "ri")) (MUL (V "b") (ZI 32))) ] ];
                            FOR_INC CT_Int "ti" (ZI 0) (ZI 4)
                              [ CDECL CT_U16 "xst" (IDX (IDX (V "xsc") (V "ti")) (V "b"));
                                IF1 (EQ (V "xst") (ZI 0)) [CS_Continue];
                                DA CT_I32 "dot4" [4%nat];
                                EX (CALL "ptlf_dot32_u8_i8_x4"
                                      [ V "dot4"; ADD (IDX (V "xu8") (V "ti")) (MUL (V "b") (ZI 32));
                                        IDX (V "wp") (ZI 0); IDX (V "wp") (ZI 1); IDX (V "wp") (ZI 2); IDX (V "wp") (ZI 3);
                                        IDX (IDX (V "wqs") (ZI 0)) (V "b"); IDX (IDX (V "wqs") (ZI 1)) (V "b");
                                        IDX (IDX (V "wqs") (ZI 2)) (V "b"); IDX (IDX (V "wqs") (ZI 3)) (V "b") ]);
                                EX (CALL "ptlf_acc4_merge_dots"
                                      [ ADR (IDX (V "acc") (V "ti")); V "dot4";
                                        IDX (IDX (V "wsc") (ZI 0)) (V "b"); IDX (IDX (V "wsc") (ZI 1)) (V "b");
                                        IDX (IDX (V "wsc") (ZI 2)) (V "b"); IDX (IDX (V "wsc") (ZI 3)) (V "b");
                                        V "xst" ]) ] ] ] ];
                IF1 (ARR (V "W") "corr_i8")
                  [ FOR_INC CT_Int "ti" (ZI 0) (ZI 4)
                      [ FOR_INC CT_Int "ri" (ZI 0) (ZI 4)
                          [ EX (CALL "ptlf_acc4_add_corr_row"
                                  [ADR (IDX (V "acc") (V "ti")); V "ri"; V "W"; CAST CT_Size (ADD (V "r") (V "ri"));
                                   IDX (V "hxu8") (V "ti"); IDX (V "hxsc") (V "ti")]) ] ] ];
                FOR_INC CT_Int "ti" (ZI 0) (ZI 4)
                  [ DA CT_U16 "out4" [4%nat];
                    EX (CALL "ptlf_acc4_finish" [V "out4"; ADR (IDX (V "acc") (V "ti"))]);
                    FOR_INC CT_Int "ri" (ZI 0) (ZI 4)
                      [ DECL CT_U16 "val" (CALL "p16_mul" [IDX (V "s_row_eff") (V "ri"); IDX (V "out4") (V "ri")]);
                        SET (IDX (CAST p_u16 (ARR (V "dst") "data"))
                                 (ADD (MUL (CAST CT_Size (ADD (V "t") (V "ti"))) (V "n_rows")) (CAST CT_Size (ADD (V "r") (V "ri")))))
                            (TERN (V "s_rms") (CALL "p16_mul" [IDX (V "s_rms") (ADD (V "t") (V "ti")); V "val"]) (V "val")) ] ] ];
            FOR_ CS_Skip (LT (V "t") (V "n_tokens")) (EX (INC (V "t")))
              [ DECL p_u8 "base" (ADD (CAST p_u8 (ARR (V "x_m7") "data")) (MUL (CAST CT_Size (V "t")) (V "stride")));
                CDECL cp_u8  "xu8"  (CALL "ptlf_m7_tok_u8" [V "base"; V "nb"]);
                CDECL cp_u16 "xsc"  (CALL "ptlf_m7_tok_scales" [V "base"; V "nb"]);
                CDECL cp_u8  "hxu8" (CALL "ptlf_m7_tok_hxu8" [V "base"; V "nb"]);
                CDECL cp_u16 "hxsc" (CALL "ptlf_m7_tok_hxscales" [V "base"; V "nb"; V "nb_pow2"]);
                CS_Decl false false ty_acc4 "acc" None;
                EX (CALL "ptlf_acc4_init" [ADR (V "acc")]);
                IF2 (LAND (NOT (V "is_u4")) (NE (ARR (V "W") "wblks") (V "NULL")))
                  [ CDECL (CP ty_wblk) "wb0" (ADD (ARR (V "W") "wblks") (MUL (CAST CT_Size (V "r")) (V "nb")));
                    CDECL (CP ty_wblk) "wb1" (ADD (V "wb0") (V "nb"));
                    CDECL (CP ty_wblk) "wb2" (ADD (V "wb1") (V "nb"));
                    CDECL (CP ty_wblk) "wb3" (ADD (V "wb2") (V "nb"));
                    FOR_INC CT_Size "b" (ZI 0) (V "nb")
                      [ CDECL CT_U16 "xs" (IDX (V "xsc") (V "b"));
                        IF1 (EQ (V "xs") (ZI 0)) [CS_Continue];
                        CDECL cp_u8 "xp" (ADD (V "xu8") (MUL (V "b") (ZI 32)));
                        DA CT_I32 "dot4" [4%nat];
                        EX (CALL "ptlf_dot32_u8_i8_x4"
                              [ V "dot4"; V "xp";
                                FLD (IDX (V "wb0") (V "b")) "qs"; FLD (IDX (V "wb1") (V "b")) "qs";
                                FLD (IDX (V "wb2") (V "b")) "qs"; FLD (IDX (V "wb3") (V "b")) "qs";
                                FLD (IDX (V "wb0") (V "b")) "qsum"; FLD (IDX (V "wb1") (V "b")) "qsum";
                                FLD (IDX (V "wb2") (V "b")) "qsum"; FLD (IDX (V "wb3") (V "b")) "qsum" ]);
                        EX (CALL "ptlf_acc4_merge_dots"
                              [ ADR (V "acc"); V "dot4";
                                FLD (IDX (V "wb0") (V "b")) "scale"; FLD (IDX (V "wb1") (V "b")) "scale";
                                FLD (IDX (V "wb2") (V "b")) "scale"; FLD (IDX (V "wb3") (V "b")) "scale";
                                V "xs" ]) ] ]
                  [ IF2 (NE (ARR (V "W") "wblks4") (V "NULL"))
                      [ CDECL (CP ty_wblk4) "w4_0" (ADD (ARR (V "W") "wblks4") (MUL (CAST CT_Size (V "r")) (V "nb")));
                        CDECL (CP ty_wblk4) "w4_1" (ADD (V "w4_0") (V "nb"));
                        CDECL (CP ty_wblk4) "w4_2" (ADD (V "w4_1") (V "nb"));
                        CDECL (CP ty_wblk4) "w4_3" (ADD (V "w4_2") (V "nb"));
                        FOR_INC CT_Size "b" (ZI 0) (V "nb")
                          [ CDECL CT_U16 "xs" (IDX (V "xsc") (V "b"));
                            IF1 (EQ (V "xs") (ZI 0)) [CS_Continue];
                            CDECL cp_u8 "xp" (ADD (V "xu8") (MUL (V "b") (ZI 32)));
                            DA CT_I8 "wtmp" [4%nat; 32%nat];
                            EX (CALL "ptlf_unpack_u4_block_i8" [IDX (V "wtmp") (ZI 0); ARR (V "W") "bpw"; FLD (IDX (V "w4_0") (V "b")) "qs"]);
                            EX (CALL "ptlf_unpack_u4_block_i8" [IDX (V "wtmp") (ZI 1); ARR (V "W") "bpw"; FLD (IDX (V "w4_1") (V "b")) "qs"]);
                            EX (CALL "ptlf_unpack_u4_block_i8" [IDX (V "wtmp") (ZI 2); ARR (V "W") "bpw"; FLD (IDX (V "w4_2") (V "b")) "qs"]);
                            EX (CALL "ptlf_unpack_u4_block_i8" [IDX (V "wtmp") (ZI 3); ARR (V "W") "bpw"; FLD (IDX (V "w4_3") (V "b")) "qs"]);
                            DA CT_I32 "dot4" [4%nat];
                            EX (CALL "ptlf_dot32_u8_i8_x4"
                                  [ V "dot4"; V "xp";
                                    IDX (V "wtmp") (ZI 0); IDX (V "wtmp") (ZI 1); IDX (V "wtmp") (ZI 2); IDX (V "wtmp") (ZI 3);
                                    FLD (IDX (V "w4_0") (V "b")) "qsum"; FLD (IDX (V "w4_1") (V "b")) "qsum";
                                    FLD (IDX (V "w4_2") (V "b")) "qsum"; FLD (IDX (V "w4_3") (V "b")) "qsum" ]);
                            EX (CALL "ptlf_acc4_merge_dots"
                                  [ ADR (V "acc"); V "dot4";
                                    FLD (IDX (V "w4_0") (V "b")) "scale"; FLD (IDX (V "w4_1") (V "b")) "scale";
                                    FLD (IDX (V "w4_2") (V "b")) "scale"; FLD (IDX (V "w4_3") (V "b")) "scale";
                                    V "xs" ]) ] ]
                      [ FOR_INC CT_Size "b" (ZI 0) (V "nb")
                          [ CDECL CT_U16 "xs" (IDX (V "xsc") (V "b"));
                            IF1 (EQ (V "xs") (ZI 0)) [CS_Continue];
                            CDECL cp_u8 "xp" (ADD (V "xu8") (MUL (V "b") (ZI 32)));
                            DA CT_I8 "wtmp" [4%nat; 32%nat];
                            DA cp_i8 "wp" [4%nat];
                            IF2 (V "is_u4")
                              [ FOR_INC CT_Int "ri" (ZI 0) (ZI 4)
                                  [ EX (CALL "ptlf_unpack_u4_block_i8" [IDX (V "wtmp") (V "ri"); ARR (V "W") "bpw"; FLD (IDX (IDX (V "wb4") (V "ri")) (V "b")) "qs"]);
                                    SET (IDX (V "wp") (V "ri")) (IDX (V "wtmp") (V "ri")) ] ]
                              [ FOR_INC CT_Int "ri" (ZI 0) (ZI 4)
                                  [ SET (IDX (V "wp") (V "ri")) (ADD (IDX (V "wi8") (V "ri")) (MUL (V "b") (ZI 32))) ] ];
                            DA CT_I32 "dot4" [4%nat];
                            EX (CALL "ptlf_dot32_u8_i8_x4"
                                  [ V "dot4"; V "xp";
                                    IDX (V "wp") (ZI 0); IDX (V "wp") (ZI 1); IDX (V "wp") (ZI 2); IDX (V "wp") (ZI 3);
                                    IDX (IDX (V "wqs") (ZI 0)) (V "b"); IDX (IDX (V "wqs") (ZI 1)) (V "b");
                                    IDX (IDX (V "wqs") (ZI 2)) (V "b"); IDX (IDX (V "wqs") (ZI 3)) (V "b") ]);
                            EX (CALL "ptlf_acc4_merge_dots"
                                  [ ADR (V "acc"); V "dot4";
                                    IDX (IDX (V "wsc") (ZI 0)) (V "b"); IDX (IDX (V "wsc") (ZI 1)) (V "b");
                                    IDX (IDX (V "wsc") (ZI 2)) (V "b"); IDX (IDX (V "wsc") (ZI 3)) (V "b");
                                    V "xs" ]) ] ] ];
                IF1 (ARR (V "W") "corr_i8")
                  [ FOR_INC CT_Int "ri" (ZI 0) (ZI 4)
                      [ EX (CALL "ptlf_acc4_add_corr_row" [ADR (V "acc"); V "ri"; V "W"; CAST CT_Size (ADD (V "r") (V "ri")); V "hxu8"; V "hxsc"]) ] ];
                DA CT_U16 "out4" [4%nat];
                EX (CALL "ptlf_acc4_finish" [V "out4"; ADR (V "acc")]);
                FOR_INC CT_Int "ri" (ZI 0) (ZI 4)
                  [ DECL CT_U16 "val" (CALL "p16_mul" [IDX (V "s_row_eff") (V "ri"); IDX (V "out4") (V "ri")]);
                    SET (IDX (CAST p_u16 (ARR (V "dst") "data"))
                             (ADD (MUL (CAST CT_Size (V "t")) (V "n_rows")) (CAST CT_Size (ADD (V "r") (V "ri")))))
                        (TERN (V "s_rms") (CALL "p16_mul" [IDX (V "s_rms") (V "t"); V "val"]) (V "val")) ] ] ];
        FOR_ CS_Skip (LT (V "r") (V "r1")) (EX (INC (V "r")))
          [ CDECL cp_i8 "wi8" (TERN (ARR (V "W") "qs_i8")  (ADD (ARR (V "W") "qs_i8")  (MUL (MUL (CAST CT_Size (V "r")) (V "nb")) (ZI 32))) (V "NULL"));
            CDECL (CP ty_blk4) "wb4" (TERN (ARR (V "W") "blocks4") (ADD (ARR (V "W") "blocks4") (MUL (CAST CT_Size (V "r")) (V "nb"))) (V "NULL"));
            CDECL cp_u16 "wsc" (TERN (ARR (V "W") "scales") (ADD (ARR (V "W") "scales") (MUL (CAST CT_Size (V "r")) (V "nb"))) (V "NULL"));
            CDECL cp_i16 "wqs" (TERN (ARR (V "W") "qsums")  (ADD (ARR (V "W") "qsums")  (MUL (CAST CT_Size (V "r")) (V "nb"))) (V "NULL"));
            CDECL (CP ty_wblk) "wbr" (TERN (ARR (V "W") "wblks") (ADD (ARR (V "W") "wblks") (MUL (CAST CT_Size (V "r")) (V "nb"))) (V "NULL"));
            CDECL CT_U16 "s_row_eff" (CALL "p16_mul" [CALL "p16_mul" [ARR (V "W") "s_T"; IDX (ARR (V "W") "row_scales") (V "r")]; V "had5_scale"]);
            FOR_INC CT_I64 "t" (ZI 0) (V "n_tokens")
              [ DECL p_u8 "base" (ADD (CAST p_u8 (ARR (V "x_m7") "data")) (MUL (CAST CT_Size (V "t")) (V "stride")));
                CDECL cp_u8  "xu8"  (CALL "ptlf_m7_tok_u8" [V "base"; V "nb"]);
                CDECL cp_u16 "xsc"  (CALL "ptlf_m7_tok_scales" [V "base"; V "nb"]);
                CDECL cp_u8  "hxu8" (CALL "ptlf_m7_tok_hxu8" [V "base"; V "nb"]);
                CDECL cp_u16 "hxsc" (CALL "ptlf_m7_tok_hxscales" [V "base"; V "nb"; V "nb_pow2"]);
                CS_Decl false false ty_bacc "ba" None;
                EX (CALL "ptlf_bucket_init" [ADR (V "ba")]);
                IF2 (LAND (NOT (V "is_u4")) (NE (V "wbr") (V "NULL")))
                  [ FOR_INC CT_Size "b" (ZI 0) (V "nb")
                      [ CDECL CT_U16 "xs" (IDX (V "xsc") (V "b"));
                        IF1 (EQ (V "xs") (ZI 0)) [CS_Continue];
                        DECL CT_I32 "dot" (CALL "ptlf_dot32_u8_i8_vec" [ADD (V "xu8") (MUL (V "b") (ZI 32)); FLD (IDX (V "wbr") (V "b")) "qs"; FLD (IDX (V "wbr") (V "b")) "qsum"]);
                        EX (CALL "ptlf_bucket_add" [ADR (V "ba"); V "dot"; FLD (IDX (V "wbr") (V "b")) "scale"; V "xs"; V "mant"]) ] ]
                  [ IF2 (NE (ARR (V "W") "wblks4") (V "NULL"))
                      [ CDECL (CP ty_wblk4) "w4r" (ADD (ARR (V "W") "wblks4") (MUL (CAST CT_Size (V "r")) (V "nb")));
                        FOR_INC CT_Size "b" (ZI 0) (V "nb")
                          [ CDECL CT_U16 "xs" (IDX (V "xsc") (V "b"));
                            IF1 (EQ (V "xs") (ZI 0)) [CS_Continue];
                            DA CT_I8 "wtmp" [32%nat];
                            EX (CALL "ptlf_unpack_u4_block_i8" [V "wtmp"; ARR (V "W") "bpw"; FLD (IDX (V "w4r") (V "b")) "qs"]);
                            DECL CT_I32 "dot" (CALL "ptlf_dot32_u8_i8_vec" [ADD (V "xu8") (MUL (V "b") (ZI 32)); V "wtmp"; FLD (IDX (V "w4r") (V "b")) "qsum"]);
                            EX (CALL "ptlf_bucket_add" [ADR (V "ba"); V "dot"; FLD (IDX (V "w4r") (V "b")) "scale"; V "xs"; V "mant"]) ] ]
                      [ FOR_INC CT_Size "b" (ZI 0) (V "nb")
                          [ DA CT_I8 "wtmp" [32%nat];
                            DECL cp_i8 "wp" (V "NULL");
                            IF2 (V "is_u4")
                              [ EX (CALL "ptlf_unpack_u4_block_i8" [V "wtmp"; ARR (V "W") "bpw"; FLD (IDX (V "wb4") (V "b")) "qs"]);
                                SET (V "wp") (V "wtmp") ]
                              [ SET (V "wp") (ADD (V "wi8") (MUL (V "b") (ZI 32))) ];
                            DECL CT_I32 "dot" (CALL "ptlf_dot32_u8_i8_vec" [ADD (V "xu8") (MUL (V "b") (ZI 32)); V "wp"; IDX (V "wqs") (V "b")]);
                            EX (CALL "ptlf_bucket_add" [ADR (V "ba"); V "dot"; IDX (V "wsc") (V "b"); IDX (V "xsc") (V "b"); V "mant"]) ] ] ];
                EX (CALL "ptlf_bucket_add_corr_row" [ADR (V "ba"); V "W"; CAST CT_Size (V "r"); V "hxu8"; V "hxsc"; V "mant"]);
                DECL CT_U16 "val" (CALL "p16_mul" [V "s_row_eff"; CALL "ptlf_bucket_finish" [ADR (V "ba")]]);
                SET (IDX (CAST p_u16 (ARR (V "dst") "data")) (ADD (MUL (CAST CT_Size (V "t")) (V "n_rows")) (CAST CT_Size (V "r"))))
                    (TERN (V "s_rms") (CALL "p16_mul" [IDX (V "s_rms") (V "t"); V "val"]) (V "val")) ] ]
      ];
    FN CT_Void "ptlf_graph_gemm_op"
      [(p_ten, "dst"); (cp_ten, "shape"); (cp_ten, "x_m7"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ VUSE "shape";
        EX (CALL "ptlf_graph_gemm_core" [V "dst"; CAST (CP ty_qt) (V "userdata"); V "x_m7"; V "NULL"; V "ith"; V "nth"]) ];
    FN CT_Void "ptlf_graph_gemm_scaled_op"
      [(p_ten, "dst"); (cp_ten, "shape"); (cp_ten, "x_m7"); (cp_ten, "s_rms"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ VUSE "shape";
        EX (CALL "ptlf_graph_gemm_core" [V "dst"; CAST (CP ty_qt) (V "userdata"); V "x_m7"; CAST cp_u16 (ARR (V "s_rms") "data"); V "ith"; V "nth"]) ];
    FN p_ten "ptlf_graph_gemm" [(p_ctx, "ctx"); (P ty_qt, "W"); (p_ten, "x_m7")]
      [ DECL p_ten "shape" (CALL "ggml_new_tensor_2d" [V "ctx"; V "GGML_TYPE_PTLF16"; CAST CT_I64 (ARR (V "W") "n_rows"); IDX (ARR (V "x_m7") "ne") (ZI 1)]);
        RET (CALL "ggml_map_custom2" [V "ctx"; V "shape"; V "x_m7"; V "ptlf_graph_gemm_op"; V "GGML_N_TASKS_MAX"; V "W"]) ];
    FN p_ten "ptlf_graph_gemm_scaled" [(p_ctx, "ctx"); (P ty_qt, "W"); (p_ten, "x_m7"); (p_ten, "s_rms")]
      [ DECL p_ten "shape" (CALL "ggml_new_tensor_2d" [V "ctx"; V "GGML_TYPE_PTLF16"; CAST CT_I64 (ARR (V "W") "n_rows"); IDX (ARR (V "x_m7") "ne") (ZI 1)]);
        RET (CALL "ggml_map_custom3" [V "ctx"; V "shape"; V "x_m7"; V "s_rms"; V "ptlf_graph_gemm_scaled_op"; V "GGML_N_TASKS_MAX"; V "W"]) ];
    CD_Comment "Graph Op 4b: Rotated-domain residual add (x_m7 + delta_p16 -> x_next_m7)";
    FN CT_Void "ptlf_graph_res_add_m7_op"
      [(p_ten, "dst"); (cp_ten, "x_m7"); (cp_ten, "delta_p16"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ CDECL CT_Int "do_rot" (CAST CT_Int (CAST ty_intptr (V "userdata")));
        CDECL CT_I64 "n_cols" (IDX (ARR (V "delta_p16") "ne") (ZI 0));
        CDECL CT_I64 "n_tokens" (IDX (ARR (V "delta_p16") "ne") (ZI 1));
        CDECL CT_Size "nb" (DIV (CAST CT_Size (ADD (V "n_cols") (ZI 31))) (ZI 32));
        DECL CT_Int "k_pow2" (ZI 0);
        CDECL CT_Size "nb_pow2" (CALL "ptlf_nb_pow2" [V "nb"; ADR (V "k_pow2")]);
        CDECL CT_Size "stride" (CALL "ptlf_m7_packed_stride" [CAST CT_Size (V "n_cols")]);
        CDECL CT_I64 "t0" (DIV (MUL (V "n_tokens") (V "ith")) (V "nth"));
        CDECL CT_I64 "t1" (DIV (MUL (V "n_tokens") (ADD (V "ith") (ZI 1))) (V "nth"));
        DA CT_U16 "rot_stk" [8192%nat];
        DECL p_u16 "rot_heap"
          (TERN (GT (V "nb") (ZI 256)) (CAST p_u16 (CALL "malloc" [MUL (MUL (V "nb") (ZI 32)) (SZ CT_U16)])) (V "NULL"));
        DECL p_u16 "rot_all"
          (TERN (GT (V "nb") (ZI 256)) (V "rot_heap") (TERN (GT (V "nb") (ZI 0)) (V "rot_stk") (V "NULL")));
        FOR_INC CT_I64 "t" (V "t0") (V "t1")
          [ CDECL cp_u16 "delta_t" (ADD (CAST cp_u16 (ARR (V "delta_p16") "data")) (MUL (CAST CT_Size (V "t")) (V "n_cols")));
            CDECL (CP ty_blk) "x_blks" (CAST (CP ty_blk) (ADD (CAST cp_u8 (ARR (V "x_m7") "data")) (MUL (CAST CT_Size (V "t")) (V "stride"))));
            DECL p_u8 "o_base" (ADD (CAST p_u8 (ARR (V "dst") "data")) (MUL (CAST CT_Size (V "t")) (V "stride")));
            DECL (P ty_blk) "o_blks" (CAST (P ty_blk) (V "o_base"));
            DECL p_u8  "o_u8" (CALL "ptlf_m7_tok_u8" [V "o_base"; V "nb"]);
            DECL p_u16 "o_sc" (CALL "ptlf_m7_tok_scales" [V "o_base"; V "nb"]);
            FOR_INC CT_Size "b" (ZI 0) (V "nb")
              [ DECL CT_Size "off" (MUL (V "b") (ZI 32));
                DECL CT_Size "len"
                  (TERN (LT (SUB (CAST CT_Size (V "n_cols")) (V "off")) (ZI 32))
                        (SUB (CAST CT_Size (V "n_cols")) (V "off")) (ZI 32));
                DA CT_U16 "rd" [32%nat];
                DA CT_U16 "rs" [32%nat];
                IF2 (V "do_rot")
                  [ EX (CALL "p16_pad_rot32" [V "rd"; ADD (V "delta_t") (V "off"); V "len"]) ]
                  [ EX (CALL "memcpy" [V "rd"; ADD (V "delta_t") (V "off"); MUL (V "len") (SZ CT_U16)]);
                    IF1 (LT (V "len") (ZI 32))
                      [ EX (CALL "memset" [ADD (V "rd") (V "len"); ZI 0; MUL (SUB (ZI 32) (V "len")) (SZ CT_U16)]) ] ];
                FOR_INC CT_Size "i" (ZI 0) (ZI 32)
                  [ DECL CT_U16 "rx" (CALL "m32_dequant_elem" [ZI 7; FLD (IDX (V "x_blks") (V "b")) "scale"; CALL "m32_unpack_u8" [IDX (FLD (IDX (V "x_blks") (V "b")) "qs") (V "i")]]);
                    SET (IDX (V "rs") (V "i")) (CALL "p16_add" [V "rx"; IDX (V "rd") (V "i")]) ];
                IF1 (V "rot_all") [EX (CALL "memcpy" [ADD (V "rot_all") (MUL (V "b") (ZI 32)); V "rs"; MUL (ZI 32) (SZ CT_U16)])];
                DECL CT_U16 "sc" (CALL "p16_max_r_vec" [V "rs"; ZI 32]);
                SET (FLD (IDX (V "o_blks") (V "b")) "len") (ZI 32);
                SET (FLD (IDX (V "o_blks") (V "b")) "scale") (V "sc");
                SET (IDX (V "o_sc") (V "b")) (V "sc");
                DECL p_u8 "ou" (ADD (V "o_u8") (MUL (V "b") (ZI 32)));
                FOR_INC CT_Size "i" (ZI 0) (ZI 32)
                  [ DECL ty_elem "q" (CALL "m32_quant_elem" [ZI 7; V "sc"; IDX (V "rs") (V "i")]);
                    SET (IDX (FLD (IDX (V "o_blks") (V "b")) "qs") (V "i")) (CALL "m32_pack_u8" [V "q"]);
                    SET (IDX (V "ou") (V "i"))
                        (CAST CT_U8 (BXOR (CAST CT_U8 (CALL "ptlf_m32_elem_to_i8" [ZI 7; V "q"])) (ZU 128))) ] ];
            IF1 (V "rot_all")
              [ EX (CALL "ptlf_m7_pack_hmodes"
                      [ CALL "ptlf_m7_tok_hxu8" [V "o_base"; V "nb"];
                        CALL "ptlf_m7_tok_hxscales" [V "o_base"; V "nb"; V "nb_pow2"];
                        V "rot_all"; V "nb"; V "nb_pow2"; V "k_pow2" ]) ] ];
        EX (CALL "free" [V "rot_heap"])
      ];
    FN p_ten "ptlf_graph_res_add_m7" [(p_ctx, "ctx"); (p_ten, "x_m7"); (p_ten, "delta_p16")]
      [ RET (CALL "ggml_map_custom2" [V "ctx"; V "x_m7"; V "delta_p16"; V "ptlf_graph_res_add_m7_op"; V "GGML_N_TASKS_MAX"; CAST p_void (CAST ty_intptr (ZI 1))]) ];
    FN p_ten "ptlf_graph_res_add_m7_rot" [(p_ctx, "ctx"); (p_ten, "x_m7"); (p_ten, "delta_rot")]
      [ RET (CALL "ggml_map_custom2" [V "ctx"; V "x_m7"; V "delta_rot"; V "ptlf_graph_res_add_m7_op"; V "GGML_N_TASKS_MAX"; CAST p_void (CAST ty_intptr (ZI 0))]) ];
    CD_Comment "Graph Op 5: Broadcast 1D bias add over 2D PTLF16 tensor";
    FN CT_Void "ptlf_graph_bias_add_op"
      [(p_ten, "dst"); (cp_ten, "x"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ CDECL cp_u16 "bias" (CAST cp_u16 (V "userdata"));
        CDECL CT_I64 "ne0" (IDX (ARR (V "x") "ne") (ZI 0));
        CDECL CT_I64 "n_tokens" (IDX (ARR (V "x") "ne") (ZI 1));
        CDECL CT_I64 "t0" (DIV (MUL (V "n_tokens") (V "ith")) (V "nth"));
        CDECL CT_I64 "t1" (DIV (MUL (V "n_tokens") (ADD (V "ith") (ZI 1))) (V "nth"));
        FOR_INC CT_I64 "t" (V "t0") (V "t1")
          [ CDECL cp_u16 "px" (ADD (CAST cp_u16 (ARR (V "x") "data")) (MUL (CAST CT_Size (V "t")) (V "ne0")));
            DECL p_u16   "pd" (ADD (CAST p_u16 (ARR (V "dst") "data")) (MUL (CAST CT_Size (V "t")) (V "ne0")));
            EX (CALL "ptlf_p16_add_vec" [V "pd"; V "px"; V "bias"; CAST CT_Size (V "ne0")]) ]
      ];
    FN p_ten "ptlf_graph_bias_add" [(p_ctx, "ctx"); (p_ten, "x"); (cp_u16, "bias")]
      [ EX (CALL "ptlf_graph_check" [V "x"]);
        IF1 (NOT (V "bias")) [RET (V "x")];
        RET (CALL "ggml_map_custom1" [V "ctx"; V "x"; V "ptlf_graph_bias_add_op"; V "GGML_N_TASKS_MAX"; CAST p_void (CAST ty_intptr (V "bias"))])
      ];
    CD_Comment "Graph Op 6: RoPE per-token per-head using vk_rope";
    FN CT_Void "ptlf_bam_sincos_p16" [(CT_U32, "ang"); (cp_u16, "sin_qtr"); (p_u16, "out_c"); (p_u16, "out_s")]
      [ DECL CT_U32 "quad" (SHR (V "ang") (ZI 30));
        DECL CT_U32 "idx"  (BAND (SHR (V "ang") (ZI 20)) (ZU 1023));
        DECL CT_U16 "s0"   (IDX (V "sin_qtr") (V "idx"));
        DECL CT_U16 "c0"   (IDX (V "sin_qtr") (SUB (ZU 1024) (V "idx")));
        IF2 (EQ (V "quad") (ZU 0))
          [ SET (DRF (V "out_c")) (V "c0"); SET (DRF (V "out_s")) (V "s0") ]
          [ IF2 (EQ (V "quad") (ZU 1))
              [ SET (DRF (V "out_c")) (CALL "p16_neg" [V "s0"]); SET (DRF (V "out_s")) (V "c0") ]
              [ IF2 (EQ (V "quad") (ZU 2))
                  [ SET (DRF (V "out_c")) (CALL "p16_neg" [V "c0"]); SET (DRF (V "out_s")) (CALL "p16_neg" [V "s0"]) ]
                  [ SET (DRF (V "out_c")) (V "s0"); SET (DRF (V "out_s")) (CALL "p16_neg" [V "c0"]) ] ] ]
      ];
    FN CT_Void "ptlf_graph_rope_pos_op"
      [(p_ten, "dst"); (cp_ten, "x"); (cp_ten, "t_pos"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ CDECL (CP ty_rope) "args" (CAST (CP ty_rope) (V "userdata"));
        CDECL CT_Int "hd" (ARR (V "args") "head_dim");
        CDECL CT_Int "n_rot" (TERN (LAND (GT (ARR (V "args") "n_rot") (ZI 0)) (LE (ARR (V "args") "n_rot") (V "hd"))) (ARR (V "args") "n_rot") (V "hd"));
        CDECL CT_Int "half" (DIV (V "n_rot") (ZI 2));
        CDECL CT_Int "is_split" (LOR (EQ (ARR (V "args") "rope_type") (ZI 2)) (LOR (EQ (ARR (V "args") "rope_type") (ZI 8)) (EQ (ARR (V "args") "rope_type") (ZI 40))));
        CDECL CT_Size "ne0" (CAST CT_Size (IDX (ARR (V "x") "ne") (ZI 0)));
        CDECL CT_Int "n_heads" (CAST CT_Int (DIV (V "ne0") (CAST CT_Size (V "hd"))));
        CDECL CT_Size "n_tokens" (CAST CT_Size (IDX (ARR (V "x") "ne") (ZI 1)));
        CDECL cp_i32 "poss" (CAST cp_i32 (ARR (V "t_pos") "data"));
        CDECL CT_Size "t0" (DIV (MUL (V "n_tokens") (CAST CT_Size (V "ith"))) (CAST CT_Size (V "nth")));
        CDECL CT_Size "t1" (DIV (MUL (V "n_tokens") (CAST CT_Size (ADD (V "ith") (ZI 1)))) (CAST CT_Size (V "nth")));
        DA CT_U16 "ang_stk" [256%nat];
        DECL p_u16 "ang_heap" (TERN (GT (V "n_rot") (ZI 256)) (CAST p_u16 (CALL "malloc" [MUL (CAST CT_Size (V "n_rot")) (SZ CT_U16)])) (V "NULL"));
        DECL p_u16 "angles" (TERN (GT (V "n_rot") (ZI 256)) (V "ang_heap") (V "ang_stk"));
        FOR_INC CT_Size "t" (V "t0") (V "t1")
          [ CDECL cp_u16 "px" (ADD (CAST cp_u16 (ARR (V "x") "data")) (MUL (V "t") (V "ne0")));
            DECL p_u16   "pd" (ADD (CAST p_u16 (ARR (V "dst") "data")) (MUL (V "t") (V "ne0")));
            CDECL CT_U32 "pos_u" (CAST CT_U32 (IDX (V "poss") (V "t")));
            FOR_INC CT_Int "j" (ZI 0) (V "half")
              [ DECL CT_U32 "ang" (MUL (V "pos_u") (IDX (ARR (V "args") "rope_step") (V "j")));
                EX (CALL "ptlf_bam_sincos_p16" [V "ang"; ARR (V "args") "sin_qtr"; ADR (IDX (V "angles") (MUL (ZI 2) (V "j"))); ADR (IDX (V "angles") (ADD (MUL (ZI 2) (V "j")) (ZI 1)))]) ];
            IF2 (V "is_split")
              [ FOR_INC CT_Int "h" (ZI 0) (V "n_heads")
                  [ CDECL cp_u16 "phx" (ADD (V "px") (MUL (CAST CT_Size (V "h")) (CAST CT_Size (V "hd"))));
                    DECL p_u16   "phd" (ADD (V "pd") (MUL (CAST CT_Size (V "h")) (CAST CT_Size (V "hd"))));
                    FOR_INC CT_Int "j" (ZI 0) (V "half")
                      [ DECL CT_U16 "c" (IDX (V "angles") (MUL (ZI 2) (V "j")));
                        DECL CT_U16 "s" (IDX (V "angles") (ADD (MUL (ZI 2) (V "j")) (ZI 1)));
                        DECL CT_U16 "x0" (IDX (V "phx") (V "j"));
                        DECL CT_U16 "x1" (IDX (V "phx") (ADD (V "j") (V "half")));
                        SET (IDX (V "phd") (V "j")) (CALL "p16_sub" [CALL "p16_mul" [V "x0"; V "c"]; CALL "p16_mul" [V "x1"; V "s"]]);
                        SET (IDX (V "phd") (ADD (V "j") (V "half"))) (CALL "p16_add" [CALL "p16_mul" [V "x0"; V "s"]; CALL "p16_mul" [V "x1"; V "c"]]) ];
                    IF1 (LT (V "n_rot") (V "hd"))
                      [ EX (CALL "memcpy" [ADD (V "phd") (V "n_rot"); ADD (V "phx") (V "n_rot"); MUL (CAST CT_Size (SUB (V "hd") (V "n_rot"))) (SZ CT_U16)]) ] ] ]
              [ FOR_INC CT_Int "h" (ZI 0) (V "n_heads")
                  [ CDECL cp_u16 "phx" (ADD (V "px") (MUL (CAST CT_Size (V "h")) (CAST CT_Size (V "hd"))));
                    DECL p_u16   "phd" (ADD (V "pd") (MUL (CAST CT_Size (V "h")) (CAST CT_Size (V "hd"))));
                    EX (CALL "vk_rope" [V "phd"; V "angles"; V "phx"; CAST CT_Size (V "n_rot")]);
                    IF1 (LT (V "n_rot") (V "hd"))
                      [ EX (CALL "memcpy" [ADD (V "phd") (V "n_rot"); ADD (V "phx") (V "n_rot"); MUL (CAST CT_Size (SUB (V "hd") (V "n_rot"))) (SZ CT_U16)]) ] ] ] ];
        IF1 (V "ang_heap") [EX (CALL "free" [V "ang_heap"])]
      ];
    FN p_ten "ptlf_graph_rope_pos" [(p_ctx, "ctx"); (p_ten, "x"); (p_ten, "t_pos"); (CP ty_rope, "args")]
      [ EX (CALL "ptlf_graph_check" [V "x"]);
        RET (CALL "ggml_map_custom2" [V "ctx"; V "x"; V "t_pos"; V "ptlf_graph_rope_pos_op"; V "GGML_N_TASKS_MAX"; CAST p_void (CAST ty_intptr (V "args"))]) ]
  ].

(* --------------------------------------------------------------------- *)
(* 8. Radix Attention (Graph Ops 7-8) and Per-Head RMSNorm               *)
(* --------------------------------------------------------------------- *)

Definition ptlf_graph_radix_ast : list cdecl :=
  [ CD_Comment "Pure-integer signed PTLF16 comparison: returns 1 if a > b";
    FN CT_Int "ptlf_p16_gt" [(CT_U16, "a"); (CT_U16, "b")]
      [ DECL CT_U16 "ra" (CALL "p16_code_r" [V "a"]);
        DECL CT_U16 "rb" (CALL "p16_code_r" [V "b"]);
        DECL CT_Int "sa" (TERN (EQ (V "ra") (ZI 0)) (ZI 0) (TERN (CALL "p16_code_neg" [V "a"]) (NEG (ZI 1)) (ZI 1)));
        DECL CT_Int "sb" (TERN (EQ (V "rb") (ZI 0)) (ZI 0) (TERN (CALL "p16_code_neg" [V "b"]) (NEG (ZI 1)) (ZI 1)));
        IF1 (NE (V "sa") (V "sb")) [RET (GT (V "sa") (V "sb"))];
        IF1 (GT (V "sa") (ZI 0)) [RET (GT (V "ra") (V "rb"))];
        IF1 (LT (V "sa") (ZI 0)) [RET (LT (V "ra") (V "rb"))];
        RET (ZI 0)
      ];
    FN CT_Void "ptlf_softmax_with_sink" [(p_u16, "probs"); (cp_u16, "scores"); (CT_Size, "n"); (CT_U16, "sink_logit")]
      [ DECL CT_U16 "m" (V "sink_logit");
        FOR_INC CT_Size "i" (ZI 0) (V "n")
          [ IF1 (CALL "ptlf_p16_gt" [IDX (V "scores") (V "i"); V "m"]) [SET (V "m") (IDX (V "scores") (V "i"))] ];
        DECL p_u16 "ex" (CAST p_u16 (CALL "malloc" [MUL (V "n") (SZ CT_U16)]));
        FOR_INC CT_Size "i" (ZI 0) (V "n")
          [ SET (IDX (V "ex") (V "i")) (CALL "p16_exp" [CALL "p16_sub" [IDX (V "scores") (V "i"); V "m"]]) ];
        DECL CT_U16 "e_sink" (CALL "p16_exp" [CALL "p16_sub" [V "sink_logit"; V "m"]]);
        DECL CT_U16 "denom"  (CALL "p16_add" [CALL "p16_sum_n" [V "ex"; V "n"]; V "e_sink"]);
        FOR_INC CT_Size "i" (ZI 0) (V "n")
          [ SET (IDX (V "probs") (V "i")) (CALL "p16_div" [IDX (V "ex") (V "i"); V "denom"]) ];
        EX (CALL "free" [V "ex"])
      ];
    CD_Comment "Graph Op 7: Radix prefix KV cache push (parallel over KV heads)";
    FN CT_Void "ptlf_graph_radix_kv_push_op"
      [(p_ten, "dst"); (cp_ten, "k_rope"); (cp_ten, "v"); (cp_ten, "t_tokens"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ DECL (P ty_layer) "ly" (CAST (P ty_layer) (V "userdata"));
        CDECL cp_i32 "toks" (CAST cp_i32 (ARR (V "t_tokens") "data"));
        CDECL CT_I64 "n_tokens" (IDX (ARR (V "t_tokens") "ne") (ZI 0));
        CDECL CT_I64 "kv_dim" (IDX (ARR (V "k_rope") "ne") (ZI 0));
        CDECL CT_Int "hd" (ARR (V "ly") "head_dim");
        CDECL CT_Int "n_kv" (ARR (V "ly") "n_head_kv");
        CDECL cp_i32 "poss"
          (TERN (LAND (ARR (V "ly") "t_pos_cur") (ARR (ARR (V "ly") "t_pos_cur") "data"))
                (CAST cp_i32 (ARR (ARR (V "ly") "t_pos_cur") "data"))
                (V "NULL"));
        CDECL CT_Int "reset_seq" (LAND (V "poss") (LAND (GT (V "n_tokens") (ZI 0)) (EQ (IDX (V "poss") (ZI 0)) (ZI 0))));
        CDECL CT_Int "h0" (CAST CT_Int (DIV (MUL (V "n_kv") (V "ith")) (V "nth")));
        CDECL CT_Int "h1" (CAST CT_Int (DIV (MUL (V "n_kv") (ADD (V "ith") (ZI 1))) (V "nth")));
        FOR_INC CT_Int "h" (V "h0") (V "h1")
          [ DECL (P ty_rm7h) "kh" (ADR (IDX (ARR (V "ly") "kv_heads") (V "h")));
            IF1 (NOT (ARR (V "kh") "root")) [SET (ARR (V "kh") "root") (CALL "ptlf_radix_m7_new" [])];
            IF1 (V "reset_seq") [SET (ARR (V "kh") "seq_len") (ZI 0)];
            DECL CT_Size "need" (ADD (ARR (V "kh") "seq_len") (CAST CT_Size (V "n_tokens")));
            IF1 (GT (V "need") (ARR (V "kh") "seq_cap"))
              [ DECL CT_Size "nc" (MUL (V "need") (ZI 2));
                SET (ARR (V "kh") "seq") (CAST (P (P ty_rm7n)) (CALL "realloc" [ARR (V "kh") "seq"; MUL (V "nc") (SZ (P ty_rm7n))]));
                SET (ARR (V "kh") "seq_cap") (V "nc") ];
            IF1 (GT (CAST CT_Size (V "n_tokens")) (ARR (V "kh") "batch_cap"))
              [ SET (ARR (V "kh") "batch_start") (CAST p_sz (CALL "realloc" [ARR (V "kh") "batch_start"; MUL (CAST CT_Size (V "n_tokens")) (SZ CT_Size)]));
                SET (ARR (V "kh") "batch_pos")   (CAST p_sz (CALL "realloc" [ARR (V "kh") "batch_pos";   MUL (CAST CT_Size (V "n_tokens")) (SZ CT_Size)]));
                SET (ARR (V "kh") "batch_cap")   (CAST CT_Size (V "n_tokens")) ];
            DECL CT_Size "seq_base" (ZI 0);
            DECL (P ty_rm7n) "cur" (TERN (EQ (ARR (V "kh") "seq_len") (ZI 0)) (ARR (V "kh") "root") (IDX (ARR (V "kh") "seq") (SUB (ARR (V "kh") "seq_len") (ZI 1))));
            FOR_INC CT_I64 "t" (ZI 0) (V "n_tokens")
              [ IF1 (LAND (V "poss") (EQ (IDX (V "poss") (V "t")) (ZI 0)))
                  [ SET (V "seq_base") (ARR (V "kh") "seq_len");
                    SET (V "cur") (ARR (V "kh") "root") ];
                SET (V "cur") (CALL "ptlf_radix_m7_get_or_add" [V "cur"; IDX (V "toks") (V "t")]);
                IF1 (NOT (ARR (V "cur") "has_val"))
                  [ EX (CALL "ptlf_m7_pack_vec" [ADR (ARR (V "cur") "k"); ADD (ADD (CAST cp_u16 (ARR (V "k_rope") "data")) (MUL (CAST CT_Size (V "t")) (V "kv_dim"))) (MUL (V "h") (V "hd")); CAST CT_Size (V "hd")]);
                    EX (CALL "ptlf_m7_pack_vec" [ADR (ARR (V "cur") "v"); ADD (ADD (CAST cp_u16 (ARR (V "v") "data"))      (MUL (CAST CT_Size (V "t")) (V "kv_dim"))) (MUL (V "h") (V "hd")); CAST CT_Size (V "hd")]);
                    SET (ARR (V "cur") "has_val") (ZI 1) ];
                SET (IDX (ARR (V "kh") "batch_start") (V "t")) (V "seq_base");
                SET (IDX (ARR (V "kh") "batch_pos")   (V "t")) (ARR (V "kh") "seq_len");
                SET (IDX (ARR (V "kh") "seq") (PINC (ARR (V "kh") "seq_len"))) (V "cur") ] ];
        IF1 (LAND (EQ (V "ith") (ZI 0)) (LAND (GT (V "n_tokens") (ZI 0)) (ARR (V "dst") "data")))
          [ SET (IDX (CAST p_u16 (ARR (V "dst") "data")) (ZI 0)) (ZI 0) ]
      ];
    CD_Comment "Graph Op 8: Multi-head causal attention over radix KV cache";
    FN CT_Void "ptlf_graph_radix_attn_op"
      [(p_ten, "dst"); (cp_ten, "shape"); (cp_ten, "q_rope"); (cp_ten, "kv_sync"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ VUSE "shape"; VUSE "kv_sync";
        CDECL (CP ty_layer) "ly" (CAST (CP ty_layer) (V "userdata"));
        CDECL CT_Int "n_head" (ARR (V "ly") "n_head");
        CDECL CT_Int "kv_group" (DIV (V "n_head") (ARR (V "ly") "n_head_kv"));
        CDECL CT_Int "hd" (ARR (V "ly") "head_dim");
        CDECL CT_I64 "q_dim" (IDX (ARR (V "q_rope") "ne") (ZI 0));
        CDECL CT_I64 "n_tokens" (IDX (ARR (V "q_rope") "ne") (ZI 1));
        CS_IfDef "defined(PTLF_HAVE_CUDA)"
          [ IF1 (LAND (GT (V "n_tokens") (ZI 0)) (LAND (LE (V "hd") (ZI 256)) (CALL "ptlf_cuda_enabled" [])))
              [ IF1 (GT (V "ith") (ZI 0)) [RETV];
                CDECL CT_Int "nhkv_c" (ARR (V "ly") "n_head_kv");
                CDECL CT_Size "nkv_c" (ARR (ADR (IDX (ARR (V "ly") "kv_heads") (ZI 0))) "seq_len");
                IF1 (GT (V "nkv_c") (ZI 0))
                  [ CDECL CT_Size "kv_dim_c" (MUL (CAST CT_Size (V "nhkv_c")) (CAST CT_Size (V "hd")));
                    CDECL CT_Size "q_tot_c" (MUL (CAST CT_Size (V "n_tokens")) (CAST CT_Size (V "q_dim")));
                    DECL p_u16 "q_cu" (CAST p_u16 (CALL "malloc" [MUL (V "q_tot_c") (SZ CT_U16)]));
                    DECL p_u16 "k_cu" (CAST p_u16 (CALL "malloc" [MUL (MUL (V "nkv_c") (V "kv_dim_c")) (SZ CT_U16)]));
                    DECL p_u16 "v_cu" (CAST p_u16 (CALL "malloc" [MUL (MUL (V "nkv_c") (V "kv_dim_c")) (SZ CT_U16)]));
                    DECL (P CT_U32) "cs_cu" (CAST (P CT_U32) (CALL "malloc" [MUL (CAST CT_Size (V "n_tokens")) (SZ CT_U32)]));
                    DECL (P CT_U32) "cl_cu" (CAST (P CT_U32) (CALL "malloc" [MUL (CAST CT_Size (V "n_tokens")) (SZ CT_U32)]));
                    IF1 (LAND (V "q_cu") (LAND (V "k_cu") (LAND (V "v_cu") (LAND (V "cs_cu") (V "cl_cu")))))
                      [ CDECL CT_Size "nb_hd" (DIV (ADD (CAST CT_Size (V "hd")) (ZI 31)) (ZI 32));
                        FOR_INC CT_I64 "tc_q" (ZI 0) (V "n_tokens")
                          [ FOR_INC CT_Int "hq_i" (ZI 0) (V "n_head")
                              [ CDECL cp_u16 "qs_p" (ADD (ADD (CAST cp_u16 (ARR (V "q_rope") "data")) (MUL (CAST CT_Size (V "tc_q")) (CAST CT_Size (V "q_dim")))) (MUL (CAST CT_Size (V "hq_i")) (CAST CT_Size (V "hd"))));
                                DECL p_u16 "qd_p" (ADD (ADD (V "q_cu") (MUL (CAST CT_Size (V "tc_q")) (CAST CT_Size (V "q_dim")))) (MUL (CAST CT_Size (V "hq_i")) (CAST CT_Size (V "hd"))));
                                FOR_INC CT_Size "qb" (ZI 0) (V "nb_hd")
                                  [ CDECL CT_Size "qoff" (MUL (V "qb") (ZI 32));
                                    CDECL CT_Size "qlen" (TERN (LT (SUB (CAST CT_Size (V "hd")) (V "qoff")) (ZI 32)) (SUB (CAST CT_Size (V "hd")) (V "qoff")) (ZI 32));
                                    EX (CALL "p16_pad_rot32" [ADD (V "qd_p") (V "qoff"); ADD (V "qs_p") (V "qoff"); V "qlen"]) ] ] ];
                        FOR_INC CT_Int "kh_i" (ZI 0) (V "nhkv_c")
                          [ CDECL (CP ty_rm7h) "kh_c" (ADR (IDX (ARR (V "ly") "kv_heads") (V "kh_i")));
                            FOR_INC CT_Size "ci" (ZI 0) (V "nkv_c")
                              [ CDECL (CP ty_m7v) "kv_k" (ADR (ARR (IDX (ARR (V "kh_c") "seq") (V "ci")) "k"));
                                CDECL (CP ty_m7v) "kv_v" (ADR (ARR (IDX (ARR (V "kh_c") "seq") (V "ci")) "v"));
                                DECL p_u16 "dk" (ADD (ADD (V "k_cu") (MUL (V "ci") (V "kv_dim_c"))) (MUL (CAST CT_Size (V "kh_i")) (CAST CT_Size (V "hd"))));
                                DECL p_u16 "dv" (ADD (ADD (V "v_cu") (MUL (V "ci") (V "kv_dim_c"))) (MUL (CAST CT_Size (V "kh_i")) (CAST CT_Size (V "hd"))));
                                FOR_INC CT_Int "di" (ZI 0) (V "hd")
                                  [ CDECL CT_Size "bi_blk" (DIV (CAST CT_Size (V "di")) (ZI 32));
                                    CDECL CT_Size "bi_in"  (MOD (CAST CT_Size (V "di")) (ZI 32));
                                    SET (IDX (V "dk") (V "di")) (CALL "m32_dequant_elem" [ZI 7; FLD (IDX (ARR (V "kv_k") "blocks") (V "bi_blk")) "scale"; CALL "m32_unpack_u8" [IDX (FLD (IDX (ARR (V "kv_k") "blocks") (V "bi_blk")) "qs") (V "bi_in")]]);
                                    SET (IDX (V "dv") (V "di")) (CALL "m32_dequant_elem" [ZI 7; FLD (IDX (ARR (V "kv_v") "blocks") (V "bi_blk")) "scale"; CALL "m32_unpack_u8" [IDX (FLD (IDX (ARR (V "kv_v") "blocks") (V "bi_blk")) "qs") (V "bi_in")]]) ] ] ];
                        CDECL (CP ty_rm7h) "kh0_c" (ADR (IDX (ARR (V "ly") "kv_heads") (ZI 0)));
                        FOR_INC CT_I64 "tc" (ZI 0) (V "n_tokens")
                          [ CDECL CT_Size "cs0" (IDX (ARR (V "kh0_c") "batch_start") (V "tc"));
                            CDECL CT_Size "ce0" (IDX (ARR (V "kh0_c") "batch_pos") (V "tc"));
                            SET (IDX (V "cs_cu") (V "tc")) (CAST CT_U32 (V "cs0"));
                            SET (IDX (V "cl_cu") (V "tc")) (CAST CT_U32 (TERN (GE (V "ce0") (V "cs0")) (ADD (SUB (V "ce0") (V "cs0")) (ZI 1)) (ZI 1))) ];
                        CDECL CT_U16 "fa_scale" (CALL "p16_mul" [ARR (V "ly") "attn_scale"; CALL "had_trib_corr_c" [ZI 5]]);
                        DECL CT_Int "fa_ok" (CALL "ptlf_cuda_flash_attn_run"
                          [ CAST p_u16 (ARR (V "dst") "data"); V "q_cu";
                            V "k_cu"; V "v_cu"; V "cs_cu"; V "cl_cu"; ARR (V "ly") "attn_sinks"; V "fa_scale";
                            CAST CT_U32 (V "n_tokens"); CAST CT_U32 (V "nkv_c"); CAST CT_U32 (V "n_head"); CAST CT_U32 (V "nhkv_c"); CAST CT_U32 (V "hd") ]);
                        EX (CALL "free" [V "q_cu"]);
                        EX (CALL "free" [V "k_cu"]);
                        EX (CALL "free" [V "v_cu"]);
                        EX (CALL "free" [V "cs_cu"]);
                        EX (CALL "free" [V "cl_cu"]);
                        IF1 (V "fa_ok") [RETV] ] ] ] ] [];
        CDECL CT_I64 "total" (MUL (V "n_tokens") (V "n_head"));
        CDECL CT_I64 "j0" (DIV (MUL (V "total") (V "ith")) (V "nth"));
        CDECL CT_I64 "j1" (DIV (MUL (V "total") (ADD (V "ith") (ZI 1))) (V "nth"));
        CDECL CT_Size "nb_hd" (DIV (ADD (CAST CT_Size (V "hd")) (ZI 31)) (ZI 32));
        CDECL cp_i32 "mant" (CALL "p16_mant_table" []);
        CDECL CT_U16 "had5_scale" (ZI 16470);
        CDECL CT_U16 "sc_attn" (ARR (V "ly") "attn_scale");
        CDECL CT_U16 "q_scale_eff" (TERN (EQ (V "sc_attn") (V "PTLF_ONE16")) (V "had5_scale") (CALL "p16_mul" [V "sc_attn"; V "had5_scale"]));
        CDECL CT_U16 "v_corr" (CALL "p16_div" [CALL "p16_of_pos_int" [ZI 16384]; CALL "p16_of_pos_int" [ZI 16129]]);
        FOR_INC CT_I64 "j" (V "j0") (V "j1")
          [ CDECL CT_I64 "t" (DIV (V "j") (V "n_head"));
            CDECL CT_Int "h" (CAST CT_Int (MOD (V "j") (V "n_head")));
            CDECL CT_Int "kh_idx" (DIV (V "h") (V "kv_group"));
            CDECL (CP ty_rm7h) "kh" (ADR (IDX (ARR (V "ly") "kv_heads") (V "kh_idx")));
            CDECL CT_Size "c_start" (IDX (ARR (V "kh") "batch_start") (V "t"));
            CDECL CT_Size "c_end"   (IDX (ARR (V "kh") "batch_pos") (V "t"));
            CDECL CT_Size "n_ctx"   (TERN (GE (V "c_end") (V "c_start")) (ADD (SUB (V "c_end") (V "c_start")) (ZI 1)) (ZI 1));
            DA CT_U8  "qu8_stk"  [256%nat];
            DA CT_U16 "qsc_stk"  [8%nat];
            DECL p_u8       "qu8_heap"  (TERN (GT (V "nb_hd") (ZI 8)) (CAST p_u8       (CALL "malloc" [MUL (V "nb_hd") (ZI 32)]))     (V "NULL"));
            DECL p_u16      "qsc_heap"  (TERN (GT (V "nb_hd") (ZI 8)) (CAST p_u16      (CALL "malloc" [MUL (V "nb_hd") (SZ CT_U16)])) (V "NULL"));
            DECL p_u8       "qu8"  (TERN (GT (V "nb_hd") (ZI 8)) (V "qu8_heap")  (V "qu8_stk"));
            DECL p_u16      "qsc"  (TERN (GT (V "nb_hd") (ZI 8)) (V "qsc_heap")  (V "qsc_stk"));
            CDECL cp_u16 "q_ptr" (ADD (ADD (CAST cp_u16 (ARR (V "q_rope") "data")) (MUL (CAST CT_Size (V "t")) (V "q_dim"))) (MUL (V "h") (V "hd")));
            FOR_INC CT_Size "b" (ZI 0) (V "nb_hd")
              [ CDECL CT_Size "off" (MUL (V "b") (ZI 32));
                CDECL CT_Size "blen" (TERN (LT (SUB (CAST CT_Size (V "hd")) (V "off")) (ZI 32)) (SUB (CAST CT_Size (V "hd")) (V "off")) (ZI 32));
                EX (CALL "ptlf_rot32_to_i8_qsum_simd"
                      [ V "NULL"; ADD (V "qu8") (V "off"); ADR (IDX (V "qsc") (V "b")); V "NULL";
                        ADD (V "q_ptr") (V "off"); V "blen" ]) ];
            DA CT_U16 "scores_stk" [512%nat];
            DA CT_U16 "probs_stk"  [512%nat];
            DECL p_u16 "scores_heap" (TERN (GT (V "n_ctx") (ZI 512)) (CAST p_u16 (CALL "malloc" [MUL (V "n_ctx") (SZ CT_U16)])) (V "NULL"));
            DECL p_u16 "probs_heap"  (TERN (GT (V "n_ctx") (ZI 512)) (CAST p_u16 (CALL "malloc" [MUL (V "n_ctx") (SZ CT_U16)])) (V "NULL"));
            DECL p_u16 "scores" (TERN (GT (V "n_ctx") (ZI 512)) (V "scores_heap") (V "scores_stk"));
            DECL p_u16 "probs"  (TERN (GT (V "n_ctx") (ZI 512)) (V "probs_heap")  (V "probs_stk"));
            FOR_INC CT_Size "c" (ZI 0) (V "n_ctx")
              [ CDECL (CP ty_wblk) "kw" (FLD (ARR (IDX (ARR (V "kh") "seq") (ADD (V "c_start") (V "c"))) "k") "wblks");
                CS_Decl false false ty_bacc "ba" None;
                EX (CALL "ptlf_bucket_init" [ADR (V "ba")]);
                FOR_INC CT_Size "b" (ZI 0) (V "nb_hd")
                  [ CDECL CT_U16 "xs" (IDX (V "qsc") (V "b"));
                    IF1 (EQ (V "xs") (ZI 0)) [CS_Continue];
                    DECL CT_I32 "dot" (CALL "ptlf_dot32_u8_i8_vec" [ADD (V "qu8") (MUL (V "b") (ZI 32)); FLD (IDX (V "kw") (V "b")) "qs"; FLD (IDX (V "kw") (V "b")) "qsum"]);
                    EX (CALL "ptlf_bucket_add" [ADR (V "ba"); V "dot"; FLD (IDX (V "kw") (V "b")) "scale"; V "xs"; V "mant"]) ];
                SET (IDX (V "scores") (V "c")) (CALL "p16_mul" [V "q_scale_eff"; CALL "ptlf_bucket_finish" [ADR (V "ba")]]) ];
            IF2 (ARR (V "ly") "attn_sinks")
              [ EX (CALL "ptlf_softmax_with_sink" [V "probs"; V "scores"; V "n_ctx"; IDX (ARR (V "ly") "attn_sinks") (V "h")]) ]
              [ EX (CALL "vk_softmax" [V "probs"; V "scores"; V "n_ctx"]) ];
            DECL p_u16 "out_h" (ADD (ADD (CAST p_u16 (ARR (V "dst") "data")) (MUL (CAST CT_Size (V "t")) (V "q_dim"))) (MUL (V "h") (V "hd")));
            FOR_INC CT_Size "b" (ZI 0) (V "nb_hd")
              [ CDECL CT_Size "off" (MUL (V "b") (ZI 32));
                CDECL CT_Size "blen" (TERN (LT (SUB (CAST CT_Size (V "hd")) (V "off")) (ZI 32)) (SUB (CAST CT_Size (V "hd")) (V "off")) (ZI 32));
                CDECL CT_Size "ng4" (DIV (ADD (V "blen") (ZI 3)) (ZI 4));
                DA ty_acc4 "acc_v" [8%nat];
                FOR_INC CT_Size "g" (ZI 0) (V "ng4")
                  [ EX (CALL "ptlf_acc4_init" [ADR (IDX (V "acc_v") (V "g"))]) ];
                FOR_INC CT_Size "c" (ZI 0) (V "n_ctx")
                  [ CDECL CT_U16 "pr" (IDX (V "probs") (V "c"));
                    IF1 (EQ (V "pr") (ZI 0)) [CS_Continue];
                    CDECL (CP ty_wblk) "vw" (ADR (IDX (FLD (ARR (IDX (ARR (V "kh") "seq") (ADD (V "c_start") (V "c"))) "v") "wblks") (V "b")));
                    CDECL CT_U16 "vs" (ARR (V "vw") "scale");
                    IF1 (EQ (V "vs") (ZI 0)) [CS_Continue];
                    DECL CT_I32 "rs_raw" (SUB (ADD (CAST CT_I32 (V "pr")) (CAST CT_I32 (V "vs"))) (V "PTLF_BIAS16"));
                    DECL CT_I32 "rs" (TERN (LT (V "rs_raw") (ZI 1)) (ZI 1) (TERN (GT (V "rs_raw") (V "PTLF_CODE_MAX16")) (V "PTLF_CODE_MAX16") (V "rs_raw")));
                    CDECL CT_I32 "cq" (SUB (SHR (V "rs") (ZI 8)) (DIV (V "PTLF_BIAS16") (V "PTLF_RUNGS16")));
                    CDECL CT_I32 "m127" (MUL (ZI 127) (CALL "ptlf_mant_poly3_s32" [BAND (V "rs") (ZI 255)]));
                    CDECL cp_i8 "vqs" (ARR (V "vw") "qs");
                    CDAI CT_I32 "cq4" [4%nat] [V "cq"; V "cq"; V "cq"; V "cq"];
                    FOR_INC CT_Size "g" (ZI 0) (V "ng4")
                      [ CDECL CT_Size "base_bi" (MUL (V "g") (ZI 4));
                        DA CT_I32 "cs4" [4%nat];
                        FOR_INC CT_Size "li" (ZI 0) (ZI 4)
                          [ CDECL CT_Size "bi" (ADD (V "base_bi") (V "li"));
                            SET (IDX (V "cs4") (V "li"))
                                (TERN (LT (V "bi") (V "blen")) (SHR (MUL (CAST CT_I32 (IDX (V "vqs") (V "bi"))) (V "m127")) (ZI 13)) (ZI 0)) ];
                        EX (CALL "ptlf_acc4_merge_cs_cq" [ADR (IDX (V "acc_v") (V "g")); V "cs4"; V "cq4"]) ] ];
                FOR_INC CT_Size "g" (ZI 0) (V "ng4")
                  [ DA CT_U16 "out4" [4%nat];
                    EX (CALL "ptlf_acc4_finish" [V "out4"; ADR (IDX (V "acc_v") (V "g"))]);
                    CDECL CT_Size "base_bi" (MUL (V "g") (ZI 4));
                    FOR_INC CT_Size "li" (ZI 0) (ZI 4)
                      [ CDECL CT_Size "bi" (ADD (V "base_bi") (V "li"));
                        IF1 (LT (V "bi") (V "blen"))
                          [ SET (IDX (V "out_h") (ADD (V "off") (V "bi"))) (CALL "p16_mul" [V "v_corr"; IDX (V "out4") (V "li")]) ] ] ] ];
            IF1 (V "scores_heap") [EX (CALL "free" [V "scores_heap"])];
            IF1 (V "probs_heap")  [EX (CALL "free" [V "probs_heap"])];
            IF1 (V "qu8_heap")    [EX (CALL "free" [V "qu8_heap"])];
            IF1 (V "qsc_heap")    [EX (CALL "free" [V "qsc_heap"])] ]
      ];
    FN p_ten "ptlf_graph_radix_attn_with_sync"
      [(p_ctx, "ctx"); (P ty_layer, "ly"); (p_ten, "q_rope"); (p_ten, "k_rope"); (p_ten, "v"); (p_ten, "t_tokens"); (P p_ten, "out_kv_sync")]
      [ DECL p_ten "kv_sync" (CALL "ggml_map_custom3" [V "ctx"; V "k_rope"; V "v"; V "t_tokens"; V "ptlf_graph_radix_kv_push_op"; V "GGML_N_TASKS_MAX"; V "ly"]);
        IF1 (V "out_kv_sync") [SET (DRF (V "out_kv_sync")) (V "kv_sync")];
        DECL p_ten "out_shape" (CALL "ggml_new_tensor_2d" [V "ctx"; V "GGML_TYPE_PTLF16"; IDX (ARR (V "q_rope") "ne") (ZI 0); IDX (ARR (V "q_rope") "ne") (ZI 1)]);
        RET (CALL "ggml_map_custom3" [V "ctx"; V "out_shape"; V "q_rope"; V "kv_sync"; V "ptlf_graph_radix_attn_op"; V "GGML_N_TASKS_MAX"; V "ly"])
      ];
    FN p_ten "ptlf_graph_radix_attn"
      [(p_ctx, "ctx"); (P ty_layer, "ly"); (p_ten, "q_rope"); (p_ten, "k_rope"); (p_ten, "v"); (p_ten, "t_tokens")]
      [ RET (CALL "ptlf_graph_radix_attn_with_sync" [V "ctx"; V "ly"; V "q_rope"; V "k_rope"; V "v"; V "t_tokens"; V "NULL"]) ];
    FN p_ten "ptlf_graph_radix_attn_shared"
      [(p_ctx, "ctx"); (P ty_layer, "ly"); (p_ten, "q_rope"); (p_ten, "kv_sync")]
      [ DECL p_ten "out_shape" (CALL "ggml_new_tensor_2d" [V "ctx"; V "GGML_TYPE_PTLF16"; IDX (ARR (V "q_rope") "ne") (ZI 0); IDX (ARR (V "q_rope") "ne") (ZI 1)]);
        RET (CALL "ggml_map_custom3" [V "ctx"; V "out_shape"; V "q_rope"; V "kv_sync"; V "ptlf_graph_radix_attn_op"; V "GGML_N_TASKS_MAX"; V "ly"]) ];
    CD_Comment "Per-head RMSNorm in pure PTLF16 (for QK-norm in Qwen3 / MoE)";
    FN CT_Void "ptlf_graph_rmsnorm_head_p16_op"
      [(p_ten, "dst"); (cp_ten, "x"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ CDECL (CP ty_rmsn) "args" (CAST (CP ty_rmsn) (V "userdata"));
        CDECL CT_Size "hd" (ARR (V "args") "n_cols");
        CDECL CT_Size "n_heads" (DIV (CAST CT_Size (IDX (ARR (V "x") "ne") (ZI 0))) (V "hd"));
        CDECL CT_Size "n_tokens" (CAST CT_Size (IDX (ARR (V "x") "ne") (ZI 1)));
        CDECL CT_Size "total" (MUL (V "n_tokens") (V "n_heads"));
        CDECL CT_U16 "n_p16" (CALL "p16_of_pos_int" [CAST CT_I32 (V "hd")]);
        CDECL CT_Size "h0" (DIV (MUL (V "total") (CAST CT_Size (V "ith"))) (CAST CT_Size (V "nth")));
        CDECL CT_Size "h1" (DIV (MUL (V "total") (CAST CT_Size (ADD (V "ith") (ZI 1)))) (CAST CT_Size (V "nth")));
        DA CT_U16 "sq_stk" [256%nat];
        DECL p_u16 "sq_heap" (TERN (GT (V "hd") (ZI 256)) (CAST p_u16 (CALL "malloc" [MUL (V "hd") (SZ CT_U16)])) (V "NULL"));
        DECL p_u16 "sq" (TERN (GT (V "hd") (ZI 256)) (V "sq_heap") (V "sq_stk"));
        FOR_INC CT_Size "idx" (V "h0") (V "h1")
          [ CDECL cp_u16 "px" (ADD (CAST cp_u16 (ARR (V "x") "data")) (MUL (V "idx") (V "hd")));
            DECL p_u16   "pd" (ADD (CAST p_u16 (ARR (V "dst") "data")) (MUL (V "idx") (V "hd")));
            EX (CALL "ptlf_p16_mul_vec" [V "sq"; V "px"; V "px"; V "hd"]);
            DECL CT_U16 "mean_sq" (CALL "p16_div" [CALL "p16_sum_n" [V "sq"; V "hd"]; V "n_p16"]);
            DECL CT_U16 "irms" (CALL "p16_rsqrt" [CALL "p16_add" [V "mean_sq"; ARR (V "args") "eps"]]);
            FOR_INC CT_Size "i" (ZI 0) (V "hd")
              [ SET (IDX (V "pd") (V "i")) (CALL "p16_mul" [IDX (V "px") (V "i"); V "irms"]) ];
            IF1 (ARR (V "args") "gamma") [EX (CALL "ptlf_p16_mul_vec" [V "pd"; V "pd"; ARR (V "args") "gamma"; V "hd"])] ];
        IF1 (V "sq_heap") [EX (CALL "free" [V "sq_heap"])]
      ];
    FN p_ten "ptlf_graph_rmsnorm_head_p16" [(p_ctx, "ctx"); (p_ten, "x"); (P ty_rmsn, "args")]
      [ EX (CALL "ptlf_graph_check" [V "x"]);
        RET (CALL "ggml_map_custom1" [V "ctx"; V "x"; V "ptlf_graph_rmsnorm_head_p16_op"; V "GGML_N_TASKS_MAX"; V "args"]) ]
  ].

(* --------------------------------------------------------------------- *)
(* 9. Pure-PTLF16 MoE Routing, MUL_MAT_ID, Bias, SwiGLU-Clamped, Combine *)
(* --------------------------------------------------------------------- *)

Definition ptlf_graph_moe_ast : list cdecl :=
  [ CD_Comment "Pure-PTLF16 MoE top-k router (ptlf_moe.v): softmax + top-k expert ids";
    FN CT_Void "ptlf_graph_moe_route_ids_op"
      [(p_ten, "dst"); (cp_ten, "shape"); (cp_ten, "logits"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ VUSE "shape";
        CDECL (CP ty_moer) "args" (CAST (CP ty_moer) (V "userdata"));
        CDECL CT_Size "E"  (CAST CT_Size (IDX (ARR (V "logits") "ne") (ZI 0)));
        CDECL CT_Size "nt" (CAST CT_Size (IDX (ARR (V "logits") "ne") (ZI 1)));
        CDECL CT_Size "nk" (CAST CT_Size (ARR (V "args") "n_expert_used"));
        CDECL CT_Size "t0" (DIV (MUL (V "nt") (CAST CT_Size (V "ith"))) (CAST CT_Size (V "nth")));
        CDECL CT_Size "t1" (DIV (MUL (V "nt") (CAST CT_Size (ADD (V "ith") (ZI 1)))) (CAST CT_Size (V "nth")));
        IF1 (LOR (GE (V "t0") (V "t1")) (EQ (V "E") (ZI 0))) [RETV];
        DECL p_u8 "used" (CAST p_u8 (CALL "malloc" [V "E"]));
        FOR_INC CT_Size "t" (V "t0") (V "t1")
          [ CDECL cp_u16 "lt" (ADD (CAST cp_u16 (ARR (V "logits") "data")) (MUL (V "t") (V "E")));
            DECL p_i32 "out_ids" (ADD (CAST p_i32 (ARR (V "dst") "data")) (MUL (V "t") (V "nk")));
            EX (CALL "memset" [V "used"; ZI 0; V "E"]);
            FOR_INC CT_Size "k" (ZI 0) (V "nk")
              [ DECL CT_Size "best_e" (ZI 0);
                DECL CT_Int "have" (ZI 0);
                FOR_INC CT_Size "e" (ZI 0) (V "E")
                  [ IF1 (IDX (V "used") (V "e")) [CS_Continue];
                    IF1 (LOR (NOT (V "have")) (CALL "ptlf_p16_gt" [IDX (V "lt") (V "e"); IDX (V "lt") (V "best_e")]))
                      [ SET (V "best_e") (V "e"); SET (V "have") (ZI 1) ] ];
                IF2 (V "have")
                  [ SET (IDX (V "used") (V "best_e")) (ZI 1);
                    SET (IDX (V "out_ids") (V "k")) (CAST CT_I32 (V "best_e")) ]
                  [ SET (IDX (V "out_ids") (V "k")) (ZI 0) ] ] ];
        EX (CALL "free" [V "used"])
      ];
    FN CT_Void "ptlf_graph_moe_route_w_op"
      [(p_ten, "dst"); (cp_ten, "shape"); (cp_ten, "logits"); (cp_ten, "ids"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ VUSE "shape";
        CDECL (CP ty_moer) "args" (CAST (CP ty_moer) (V "userdata"));
        CDECL CT_Size "E"  (CAST CT_Size (IDX (ARR (V "logits") "ne") (ZI 0)));
        CDECL CT_Size "nt" (CAST CT_Size (IDX (ARR (V "logits") "ne") (ZI 1)));
        CDECL CT_Size "nk" (CAST CT_Size (ARR (V "args") "n_expert_used"));
        CDECL CT_Size "t0" (DIV (MUL (V "nt") (CAST CT_Size (V "ith"))) (CAST CT_Size (V "nth")));
        CDECL CT_Size "t1" (DIV (MUL (V "nt") (CAST CT_Size (ADD (V "ith") (ZI 1)))) (CAST CT_Size (V "nth")));
        IF1 (LOR (GE (V "t0") (V "t1")) (EQ (V "E") (ZI 0))) [RETV];
        DECL p_u16 "probs" (CAST p_u16 (CALL "malloc" [MUL (V "E") (SZ CT_U16)]));
        FOR_INC CT_Size "t" (V "t0") (V "t1")
          [ CDECL cp_u16 "lt" (ADD (CAST cp_u16 (ARR (V "logits") "data")) (MUL (V "t") (V "E")));
            CDECL cp_i32 "it" (ADD (CAST cp_i32 (ARR (V "ids") "data")) (MUL (V "t") (V "nk")));
            DECL p_u16   "wt" (ADD (CAST p_u16 (ARR (V "dst") "data")) (MUL (V "t") (V "nk")));
            EX (CALL "vk_softmax" [V "probs"; V "lt"; V "E"]);
            FOR_INC CT_Size "k" (ZI 0) (V "nk")
              [ DECL CT_I32 "e" (IDX (V "it") (V "k"));
                SET (IDX (V "wt") (V "k")) (TERN (LAND (GE (V "e") (ZI 0)) (LT (CAST CT_Size (V "e")) (V "E"))) (IDX (V "probs") (V "e")) (ZI 0)) ];
            IF1 (ARR (V "args") "norm_weights")
              [ DECL CT_U16 "s" (CALL "p16_sum_n" [V "wt"; V "nk"]);
                IF1 (NE (CALL "p16_code_r" [V "s"]) (ZI 0))
                  [ FOR_INC CT_Size "k" (ZI 0) (V "nk")
                      [ SET (IDX (V "wt") (V "k")) (CALL "p16_div" [IDX (V "wt") (V "k"); V "s"]) ] ] ] ];
        EX (CALL "free" [V "probs"])
      ];
    FN p_ten "ptlf_graph_moe_route_p16"
      [(p_ctx, "ctx"); (p_ten, "logits"); (P ty_moer, "args"); (P p_ten, "out_weights")]
      [ EX (CALL "ptlf_graph_check" [V "logits"]);
        DECL p_ten "ids_shape" (CALL "ggml_new_tensor_2d" [V "ctx"; V "GGML_TYPE_I32";    ARR (V "args") "n_expert_used"; IDX (ARR (V "logits") "ne") (ZI 1)]);
        DECL p_ten "w_shape"   (CALL "ggml_new_tensor_2d" [V "ctx"; V "GGML_TYPE_PTLF16"; ARR (V "args") "n_expert_used"; IDX (ARR (V "logits") "ne") (ZI 1)]);
        DECL p_ten "ids" (CALL "ggml_map_custom2" [V "ctx"; V "ids_shape"; V "logits"; V "ptlf_graph_moe_route_ids_op"; V "GGML_N_TASKS_MAX"; V "args"]);
        SET (DRF (V "out_weights")) (CALL "ggml_map_custom3" [V "ctx"; V "w_shape"; V "logits"; V "ids"; V "ptlf_graph_moe_route_w_op"; V "GGML_N_TASKS_MAX"; V "args"]);
        RET (V "ids")
      ];
    CD_Comment "Pure-PTLF16 MUL_MAT_ID (ptlf_moe.v): flat row map e*n+r";
    FN CT_Void "ptlf_graph_moe_mmid_native_op"
      [(p_ten, "dst"); (cp_ten, "shape"); (cp_ten, "x"); (cp_ten, "ids"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ VUSE "shape";
        CDECL (CP ty_mnt) "W" (CAST (CP ty_mnt) (V "userdata"));
        CDECL CT_Size "n" (ARR (V "W") "n_rows");
        CDECL CT_Size "ne0" (ARR (V "W") "n_cols");
        CDECL CT_Size "E" (ARR (V "W") "n_experts");
        CDECL CT_Size "nk" (CAST CT_Size (IDX (ARR (V "ids") "ne") (ZI 0)));
        CDECL CT_Size "nt" (CAST CT_Size (IDX (ARR (V "ids") "ne") (ZI 1)));
        IF1 (LOR (EQ (V "nt") (ZI 0)) (LOR (EQ (V "nk") (ZI 0)) (EQ (V "E") (ZI 0)))) [RETV];
        CDECL CT_Size "k_in" (DIV (CAST CT_Size (IDX (ARR (V "x") "ne") (ZI 1))) (V "nt"));
        CDECL CT_Size "r0" (DIV (MUL (V "n") (CAST CT_Size (V "ith"))) (CAST CT_Size (V "nth")));
        CDECL CT_Size "r1" (DIV (MUL (V "n") (CAST CT_Size (ADD (V "ith") (ZI 1)))) (CAST CT_Size (V "nth")));
        IF1 (GE (V "r0") (V "r1")) [RETV];
        CDECL cp_i32 "id_ptr" (CAST cp_i32 (ARR (V "ids") "data"));
        DECL p_sz "counts" (CAST p_sz (CALL "calloc" [V "E"; SZ CT_Size]));
        DECL p_sz "offs"   (CAST p_sz (CALL "calloc" [ADD (V "E") (ZI 1); SZ CT_Size]));
        DECL p_sz "cursor" (CAST p_sz (CALL "calloc" [V "E"; SZ CT_Size]));
        DECL p_sz "pairs"  (CAST p_sz (CALL "malloc" [MUL (MUL (V "nk") (V "nt")) (SZ CT_Size)]));
        FOR_INC CT_Size "t" (ZI 0) (V "nt")
          [ FOR_INC CT_Size "k" (ZI 0) (V "nk")
              [ DECL CT_I32 "e" (IDX (V "id_ptr") (ADD (MUL (V "t") (V "nk")) (V "k")));
                IF1 (LAND (GE (V "e") (ZI 0)) (LT (CAST CT_Size (V "e")) (V "E")))
                  [ EX (PINC (IDX (V "counts") (V "e"))) ] ] ];
        FOR_INC CT_Size "e" (ZI 0) (V "E")
          [ SET (IDX (V "offs") (ADD (V "e") (ZI 1))) (ADD (IDX (V "offs") (V "e")) (IDX (V "counts") (V "e")));
            SET (IDX (V "cursor") (V "e")) (IDX (V "offs") (V "e")) ];
        FOR_INC CT_Size "t" (ZI 0) (V "nt")
          [ FOR_INC CT_Size "k" (ZI 0) (V "nk")
              [ DECL CT_I32 "e" (IDX (V "id_ptr") (ADD (MUL (V "t") (V "nk")) (V "k")));
                IF1 (LAND (GE (V "e") (ZI 0)) (LT (CAST CT_Size (V "e")) (V "E")))
                  [ SET (IDX (V "pairs") (PINC (IDX (V "cursor") (V "e")))) (ADD (MUL (V "t") (V "nk")) (V "k")) ] ] ];
        CDECL cp_u16 "x_data" (CAST cp_u16 (ARR (V "x") "data"));
        DECL p_u16 "dst_data" (CAST p_u16 (ARR (V "dst") "data"));
        FOR_INC CT_Size "e" (ZI 0) (V "E")
          [ IF1 (EQ (IDX (V "counts") (V "e")) (ZI 0)) [CS_Continue];
            CDECL cp_u16 "W_e" (ADD (ARR (V "W") "data") (MUL (MUL (V "e") (V "n")) (V "ne0")));
            FOR_INC CT_Size "p" (IDX (V "offs") (V "e")) (IDX (V "offs") (ADD (V "e") (ZI 1)))
              [ CDECL CT_Size "slot" (IDX (V "pairs") (V "p"));
                CDECL CT_Size "t" (DIV (V "slot") (V "nk"));
                CDECL CT_Size "k" (MOD (V "slot") (V "nk"));
                CDECL CT_Size "x_row" (TERN (EQ (V "k_in") (ZI 1)) (V "t") (ADD (MUL (V "t") (V "k_in")) (V "k")));
                EX (CALL "ptlf_p16_gemv" [ADD (V "dst_data") (MUL (V "slot") (V "n")); V "W_e"; ADD (V "x_data") (MUL (V "x_row") (V "ne0")); V "n"; V "ne0"; V "r0"; V "r1"]) ] ];
        EX (CALL "free" [V "pairs"]);
        EX (CALL "free" [V "cursor"]);
        EX (CALL "free" [V "offs"]);
        EX (CALL "free" [V "counts"])
      ];
    FN p_ten "ptlf_graph_moe_mmid_native" [(p_ctx, "ctx"); (P ty_mnt, "W"); (p_ten, "x"); (p_ten, "ids")]
      [ EX (CALL "ptlf_graph_check" [V "x"]);
        DECL p_ten "shape" (CALL "ggml_new_tensor_2d" [V "ctx"; V "GGML_TYPE_PTLF16"; CAST CT_I64 (ARR (V "W") "n_rows"); MUL (IDX (ARR (V "ids") "ne") (ZI 0)) (IDX (ARR (V "ids") "ne") (ZI 1))]);
        RET (CALL "ggml_map_custom3" [V "ctx"; V "shape"; V "x"; V "ids"; V "ptlf_graph_moe_mmid_native_op"; V "GGML_N_TASKS_MAX"; V "W"]) ];
    CD_Comment "Packed m-format MUL_MAT_ID (ptlf_moe.v): flat packed rows [e*n, (e+1)*n)";
    FN CT_Void "ptlf_graph_moe_mmid_m32_op"
      [(p_ten, "dst"); (cp_ten, "shape"); (cp_ten, "x_m7"); (cp_ten, "ids"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ VUSE "shape";
        CDECL (CP ty_mqt) "Wm" (CAST (CP ty_mqt) (V "userdata"));
        CDECL (CP ty_qt)  "W"  (ADR (ARR (V "Wm") "flat"));
        CDECL CT_Size "n" (ARR (V "Wm") "n_rows");
        CDECL CT_Size "E" (ARR (V "Wm") "n_experts");
        CDECL CT_Size "nb" (ARR (V "W") "n_blocks_per_row");
        CDECL CT_Size "nb_pow2" (TERN (ARR (V "W") "nb_pow2") (ARR (V "W") "nb_pow2") (CALL "ptlf_nb_pow2" [V "nb"; V "NULL"]));
        CDECL CT_Size "stride" (CALL "ptlf_m7_packed_stride" [ARR (V "W") "n_cols"]);
        CDECL CT_U16 "had5_scale" (ZI 16470);
        CDECL CT_Int "is_u4" (LAND (EQ (ARR (V "W") "wblks") (V "NULL")) (LAND (EQ (ARR (V "W") "qs_i8") (V "NULL")) (LOR (NE (ARR (V "W") "wblks4") (V "NULL")) (NE (ARR (V "W") "blocks4") (V "NULL")))));
        CDECL cp_i32 "mant" (CALL "p16_mant_table" []);
        CDECL CT_Size "nk" (CAST CT_Size (IDX (ARR (V "ids") "ne") (ZI 0)));
        CDECL CT_Size "nt" (CAST CT_Size (IDX (ARR (V "ids") "ne") (ZI 1)));
        IF1 (LOR (EQ (V "nt") (ZI 0)) (LOR (EQ (V "nk") (ZI 0)) (EQ (V "E") (ZI 0)))) [RETV];
        CDECL CT_Size "k_in" (DIV (CAST CT_Size (IDX (ARR (V "x_m7") "ne") (ZI 1))) (V "nt"));
        CDECL CT_Size "r0" (DIV (MUL (V "n") (CAST CT_Size (V "ith"))) (CAST CT_Size (V "nth")));
        CDECL CT_Size "r1" (DIV (MUL (V "n") (CAST CT_Size (ADD (V "ith") (ZI 1)))) (CAST CT_Size (V "nth")));
        IF1 (GE (V "r0") (V "r1")) [RETV];
        CDECL cp_i32 "id_ptr" (CAST cp_i32 (ARR (V "ids") "data"));
        DECL p_sz "counts" (CAST p_sz (CALL "calloc" [V "E"; SZ CT_Size]));
        DECL p_sz "offs"   (CAST p_sz (CALL "calloc" [ADD (V "E") (ZI 1); SZ CT_Size]));
        DECL p_sz "cursor" (CAST p_sz (CALL "calloc" [V "E"; SZ CT_Size]));
        DECL p_sz "pairs"  (CAST p_sz (CALL "malloc" [MUL (MUL (V "nk") (V "nt")) (SZ CT_Size)]));
        FOR_INC CT_Size "t" (ZI 0) (V "nt")
          [ FOR_INC CT_Size "k" (ZI 0) (V "nk")
              [ DECL CT_I32 "e" (IDX (V "id_ptr") (ADD (MUL (V "t") (V "nk")) (V "k")));
                IF1 (LAND (GE (V "e") (ZI 0)) (LT (CAST CT_Size (V "e")) (V "E")))
                  [ EX (PINC (IDX (V "counts") (V "e"))) ] ] ];
        FOR_INC CT_Size "e" (ZI 0) (V "E")
          [ SET (IDX (V "offs") (ADD (V "e") (ZI 1))) (ADD (IDX (V "offs") (V "e")) (IDX (V "counts") (V "e")));
            SET (IDX (V "cursor") (V "e")) (IDX (V "offs") (V "e")) ];
        FOR_INC CT_Size "t" (ZI 0) (V "nt")
          [ FOR_INC CT_Size "k" (ZI 0) (V "nk")
              [ DECL CT_I32 "e" (IDX (V "id_ptr") (ADD (MUL (V "t") (V "nk")) (V "k")));
                IF1 (LAND (GE (V "e") (ZI 0)) (LT (CAST CT_Size (V "e")) (V "E")))
                  [ SET (IDX (V "pairs") (PINC (IDX (V "cursor") (V "e")))) (ADD (MUL (V "t") (V "nk")) (V "k")) ] ] ];
        DECL p_u16 "dst_data" (CAST p_u16 (ARR (V "dst") "data"));
        FOR_INC CT_Size "e" (ZI 0) (V "E")
          [ IF1 (EQ (IDX (V "counts") (V "e")) (ZI 0)) [CS_Continue];
            CDECL CT_Size "base_r" (MUL (V "e") (V "n"));
            FOR_INC CT_Size "r" (V "r0") (V "r1")
              [ CDECL CT_Size "fr" (ADD (V "base_r") (V "r"));
                CDECL cp_i8 "wi8" (TERN (ARR (V "W") "qs_i8")  (ADD (ARR (V "W") "qs_i8")  (MUL (MUL (V "fr") (V "nb")) (ZI 32))) (V "NULL"));
                CDECL (CP ty_blk4) "wb4" (TERN (ARR (V "W") "blocks4") (ADD (ARR (V "W") "blocks4") (MUL (V "fr") (V "nb"))) (V "NULL"));
                CDECL cp_u16 "wsc" (TERN (ARR (V "W") "scales") (ADD (ARR (V "W") "scales") (MUL (V "fr") (V "nb"))) (V "NULL"));
                CDECL cp_i16 "wqs" (TERN (ARR (V "W") "qsums")  (ADD (ARR (V "W") "qsums")  (MUL (V "fr") (V "nb"))) (V "NULL"));
                CDECL (CP ty_wblk) "wbr" (TERN (ARR (V "W") "wblks") (ADD (ARR (V "W") "wblks") (MUL (V "fr") (V "nb"))) (V "NULL"));
                CDECL (CP ty_wblk4) "w4r" (TERN (ARR (V "W") "wblks4") (ADD (ARR (V "W") "wblks4") (MUL (V "fr") (V "nb"))) (V "NULL"));
                CDECL CT_U16 "s_row_total" (CALL "p16_mul" [ARR (V "W") "s_T"; IDX (ARR (V "W") "row_scales") (V "fr")]);
                FOR_INC CT_Size "p" (IDX (V "offs") (V "e")) (IDX (V "offs") (ADD (V "e") (ZI 1)))
                  [ CDECL CT_Size "slot" (IDX (V "pairs") (V "p"));
                    CDECL CT_Size "t" (DIV (V "slot") (V "nk"));
                    CDECL CT_Size "k" (MOD (V "slot") (V "nk"));
                    CDECL CT_Size "x_row" (TERN (EQ (V "k_in") (ZI 1)) (V "t") (ADD (MUL (V "t") (V "k_in")) (V "k")));
                    DECL p_u8 "base" (ADD (CAST p_u8 (ARR (V "x_m7") "data")) (MUL (V "x_row") (V "stride")));
                    CDECL cp_u8  "xu8"  (CALL "ptlf_m7_tok_u8" [V "base"; V "nb"]);
                    CDECL cp_u16 "xsc"  (CALL "ptlf_m7_tok_scales" [V "base"; V "nb"]);
                    CDECL cp_u8  "hxu8" (CALL "ptlf_m7_tok_hxu8" [V "base"; V "nb"]);
                    CDECL cp_u16 "hxsc" (CALL "ptlf_m7_tok_hxscales" [V "base"; V "nb"; V "nb_pow2"]);
                    DECL ty_acc "row_acc" (IL [ZI 0; ZI 0]);
                    IF2 (LAND (NOT (V "is_u4")) (NE (V "wbr") (V "NULL")))
                      [ FOR_INC CT_Size "b" (ZI 0) (V "nb")
                          (stmt_dot_merge
                             (CALL "ptlf_dot32_u8_i8_vec" [ADD (V "xu8") (MUL (V "b") (ZI 32)); FLD (IDX (V "wbr") (V "b")) "qs"; FLD (IDX (V "wbr") (V "b")) "qsum"])
                             (FLD (IDX (V "wbr") (V "b")) "scale") (IDX (V "xsc") (V "b")) (ADR (V "row_acc"))) ]
                      [ IF2 (NE (V "w4r") (V "NULL"))
                          [ FOR_INC CT_Size "b" (ZI 0) (V "nb")
                              ([ DA CT_I8 "wtmp" [32%nat];
                                 EX (CALL "ptlf_unpack_u4_block_i8" [V "wtmp"; ARR (V "W") "bpw"; FLD (IDX (V "w4r") (V "b")) "qs"]) ]
                               ++ stmt_dot_merge
                                    (CALL "ptlf_dot32_u8_i8_vec" [ADD (V "xu8") (MUL (V "b") (ZI 32)); V "wtmp"; FLD (IDX (V "w4r") (V "b")) "qsum"])
                                    (FLD (IDX (V "w4r") (V "b")) "scale") (IDX (V "xsc") (V "b")) (ADR (V "row_acc"))) ]
                          [ FOR_INC CT_Size "b" (ZI 0) (V "nb")
                              ([ DA CT_I8 "wtmp" [32%nat];
                                 DECL cp_i8 "wp" (V "NULL");
                                 IF2 (V "is_u4")
                                   [ EX (CALL "ptlf_unpack_u4_block_i8" [V "wtmp"; ARR (V "W") "bpw"; FLD (IDX (V "wb4") (V "b")) "qs"]);
                                     SET (V "wp") (V "wtmp") ]
                                   [ SET (V "wp") (ADD (V "wi8") (MUL (V "b") (ZI 32))) ] ]
                               ++ stmt_dot_merge
                                    (CALL "ptlf_dot32_u8_i8_vec" [ADD (V "xu8") (MUL (V "b") (ZI 32)); V "wp"; IDX (V "wqs") (V "b")])
                                    (IDX (V "wsc") (V "b")) (IDX (V "xsc") (V "b")) (ADR (V "row_acc"))) ] ];
                    EX (CALL "ptlf_acc_add_corr_row" [ADR (V "row_acc"); V "W"; V "fr"; V "hxu8"; V "hxsc"; V "mant"]);
                    SET (IDX (V "dst_data") (ADD (MUL (V "slot") (V "n")) (V "r")))
                        (CALL "p16_mul" [V "s_row_total"; CALL "p16_mul" [V "had5_scale"; CALL "ptlf_acc_finish" [V "row_acc"]]]) ] ] ];
        EX (CALL "free" [V "pairs"]);
        EX (CALL "free" [V "cursor"]);
        EX (CALL "free" [V "offs"]);
        EX (CALL "free" [V "counts"])
      ];
    FN p_ten "ptlf_graph_moe_mmid_m32" [(p_ctx, "ctx"); (P ty_mqt, "Wm"); (p_ten, "x_m7"); (p_ten, "ids")]
      [ DECL p_ten "shape" (CALL "ggml_new_tensor_2d" [V "ctx"; V "GGML_TYPE_PTLF16"; CAST CT_I64 (ARR (V "Wm") "n_rows"); MUL (IDX (ARR (V "ids") "ne") (ZI 0)) (IDX (ARR (V "ids") "ne") (ZI 1))]);
        RET (CALL "ggml_map_custom3" [V "ctx"; V "shape"; V "x_m7"; V "ids"; V "ptlf_graph_moe_mmid_m32_op"; V "GGML_N_TASKS_MAX"; V "Wm"]) ];
    FN CT_Void "ptlf_graph_moe_scale_tok_op"
      [(p_ten, "dst"); (cp_ten, "x"); (cp_ten, "s_rms"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ VUSE "userdata";
        CDECL CT_Size "n" (CAST CT_Size (IDX (ARR (V "x") "ne") (ZI 0)));
        CDECL CT_Size "n_slots" (CAST CT_Size (IDX (ARR (V "x") "ne") (ZI 1)));
        CDECL CT_Size "nt" (CAST CT_Size (IDX (ARR (V "s_rms") "ne") (ZI 1)));
        IF1 (LOR (EQ (V "nt") (ZI 0)) (LT (V "n_slots") (V "nt"))) [RETV];
        CDECL CT_Size "nk" (DIV (V "n_slots") (V "nt"));
        CDECL CT_Size "s0" (DIV (MUL (V "n_slots") (CAST CT_Size (V "ith"))) (CAST CT_Size (V "nth")));
        CDECL CT_Size "s1" (DIV (MUL (V "n_slots") (CAST CT_Size (ADD (V "ith") (ZI 1)))) (CAST CT_Size (V "nth")));
        CDECL cp_u16 "sr" (CAST cp_u16 (ARR (V "s_rms") "data"));
        FOR_INC CT_Size "slot" (V "s0") (V "s1")
          [ CDECL CT_U16 "sc" (IDX (V "sr") (DIV (V "slot") (V "nk")));
            CDECL cp_u16 "px" (ADD (CAST cp_u16 (ARR (V "x") "data")) (MUL (V "slot") (V "n")));
            DECL p_u16   "pd" (ADD (CAST p_u16 (ARR (V "dst") "data")) (MUL (V "slot") (V "n")));
            FOR_INC CT_Size "i" (ZI 0) (V "n")
              [ SET (IDX (V "pd") (V "i")) (CALL "p16_mul" [IDX (V "px") (V "i"); V "sc"]) ] ]
      ];
    FN p_ten "ptlf_graph_moe_scale_tok" [(p_ctx, "ctx"); (p_ten, "x"); (p_ten, "s_rms")]
      [ RET (CALL "ggml_map_custom2" [V "ctx"; V "x"; V "s_rms"; V "ptlf_graph_moe_scale_tok_op"; V "GGML_N_TASKS_MAX"; V "NULL"]) ];
    FN CT_Void "ptlf_graph_moe_bias_add_op"
      [(p_ten, "dst"); (cp_ten, "x"); (cp_ten, "ids"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ CDECL cp_u16 "bias" (CAST cp_u16 (V "userdata"));
        CDECL CT_Size "n" (CAST CT_Size (IDX (ARR (V "x") "ne") (ZI 0)));
        CDECL CT_Size "n_slots" (CAST CT_Size (DIV (CALL "ggml_nelements" [V "x"]) (IDX (ARR (V "x") "ne") (ZI 0))));
        CDECL cp_i32 "id_ptr" (CAST cp_i32 (ARR (V "ids") "data"));
        CDECL cp_u16 "px" (CAST cp_u16 (ARR (V "x") "data"));
        DECL p_u16 "pd" (CAST p_u16 (ARR (V "dst") "data"));
        CDECL CT_Size "s0" (DIV (MUL (V "n_slots") (CAST CT_Size (V "ith"))) (CAST CT_Size (V "nth")));
        CDECL CT_Size "s1" (DIV (MUL (V "n_slots") (CAST CT_Size (ADD (V "ith") (ZI 1)))) (CAST CT_Size (V "nth")));
        FOR_INC CT_Size "s" (V "s0") (V "s1")
          [ CDECL CT_I32 "e" (IDX (V "id_ptr") (V "s"));
            CDECL cp_u16 "bx" (ADD (V "bias") (MUL (CAST CT_Size (V "e")) (V "n")));
            CDECL cp_u16 "sx" (ADD (V "px") (MUL (V "s") (V "n")));
            DECL p_u16   "dx" (ADD (V "pd") (MUL (V "s") (V "n")));
            FOR_INC CT_Size "i" (ZI 0) (V "n")
              [ SET (IDX (V "dx") (V "i")) (CALL "p16_add" [IDX (V "sx") (V "i"); IDX (V "bx") (V "i")]) ] ]
      ];
    FN p_ten "ptlf_graph_moe_bias_add" [(p_ctx, "ctx"); (p_ten, "x"); (p_ten, "ids"); (cp_u16, "bias")]
      [ IF1 (NOT (V "bias")) [RET (V "x")];
        EX (CALL "ptlf_graph_check" [V "x"]);
        RET (CALL "ggml_map_custom2" [V "ctx"; V "x"; V "ids"; V "ptlf_graph_moe_bias_add_op"; V "GGML_N_TASKS_MAX"; CAST p_void (CAST CT_UIntPtr (V "bias"))]) ];
    FN CT_Void "ptlf_graph_swiglu_clamped_op"
      [(p_ten, "dst"); (cp_ten, "gate"); (cp_ten, "up"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ CDECL (CP ty_layer) "ly" (CAST (CP ty_layer) (V "userdata"));
        CDECL CT_U16 "alpha" (ARR (V "ly") "swiglu_alpha");
        CDECL CT_U16 "limit" (ARR (V "ly") "swiglu_limit");
        CDECL CT_U16 "neg_lim" (CALL "p16_neg" [V "limit"]);
        CDECL CT_Size "n" (CAST CT_Size (CALL "ggml_nelements" [V "gate"]));
        CDECL CT_Size "i0" (DIV (MUL (V "n") (CAST CT_Size (V "ith"))) (CAST CT_Size (V "nth")));
        CDECL CT_Size "i1" (DIV (MUL (V "n") (CAST CT_Size (ADD (V "ith") (ZI 1)))) (CAST CT_Size (V "nth")));
        CDECL cp_u16 "pg" (CAST cp_u16 (ARR (V "gate") "data"));
        CDECL cp_u16 "pu" (CAST cp_u16 (ARR (V "up") "data"));
        DECL p_u16 "pd" (CAST p_u16 (ARR (V "dst") "data"));
        FOR_INC CT_Size "i" (V "i0") (V "i1")
          [ DECL CT_U16 "gx" (TERN (CALL "ptlf_p16_gt" [IDX (V "pg") (V "i"); V "limit"]) (V "limit") (IDX (V "pg") (V "i")));
            DECL CT_U16 "uy"
              (TERN (CALL "ptlf_p16_gt" [IDX (V "pu") (V "i"); V "limit"]) (V "limit")
                    (TERN (CALL "ptlf_p16_gt" [V "neg_lim"; IDX (V "pu") (V "i")]) (V "neg_lim") (IDX (V "pu") (V "i"))));
            DECL CT_U16 "glu" (CALL "p16_mul" [V "gx"; CALL "p16_sigmoid" [CALL "p16_mul" [V "alpha"; V "gx"]]]);
            SET (IDX (V "pd") (V "i")) (CALL "p16_mul" [V "glu"; CALL "p16_add" [V "uy"; V "PTLF_ONE16"]]) ]
      ];
    FN p_ten "ptlf_graph_swiglu_clamped" [(p_ctx, "ctx"); (p_ten, "gate"); (p_ten, "up"); (P ty_layer, "ly")]
      [ EX (CALL "ptlf_graph_check" [V "gate"]);
        EX (CALL "ptlf_graph_check" [V "up"]);
        RET (CALL "ggml_map_custom2" [V "ctx"; V "gate"; V "up"; V "ptlf_graph_swiglu_clamped_op"; V "GGML_N_TASKS_MAX"; V "ly"]) ];
    FN CT_Void "ptlf_graph_moe_combine_p16_op"
      [(p_ten, "dst"); (cp_ten, "shape"); (cp_ten, "exp_out"); (cp_ten, "weights"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ VUSE "shape"; VUSE "userdata";
        CDECL CT_Size "n"  (CAST CT_Size (IDX (ARR (V "exp_out") "ne") (ZI 0)));
        CDECL CT_Size "nk" (CAST CT_Size (IDX (ARR (V "weights") "ne") (ZI 0)));
        CDECL CT_Size "nt" (CAST CT_Size (IDX (ARR (V "weights") "ne") (ZI 1)));
        CDECL CT_Size "total" (MUL (V "nt") (V "n"));
        CDECL CT_Size "i0" (DIV (MUL (V "total") (CAST CT_Size (V "ith"))) (CAST CT_Size (V "nth")));
        CDECL CT_Size "i1" (DIV (MUL (V "total") (CAST CT_Size (ADD (V "ith") (ZI 1)))) (CAST CT_Size (V "nth")));
        CDECL cp_u16 "eo" (CAST cp_u16 (ARR (V "exp_out") "data"));
        CDECL cp_u16 "wt" (CAST cp_u16 (ARR (V "weights") "data"));
        DECL p_u16 "out" (CAST p_u16 (ARR (V "dst") "data"));
        FOR_INC CT_Size "idx" (V "i0") (V "i1")
          [ CDECL CT_Size "t" (DIV (V "idx") (V "n"));
            CDECL CT_Size "c" (MOD (V "idx") (V "n"));
            DECL CT_U16 "acc" (ZI 0);
            FOR_INC CT_Size "k" (ZI 0) (V "nk")
              [ SET (V "acc") (CALL "p16_add" [V "acc"; CALL "p16_mul" [IDX (V "wt") (ADD (MUL (V "t") (V "nk")) (V "k")); IDX (V "eo") (ADD (MUL (ADD (MUL (V "t") (V "nk")) (V "k")) (V "n")) (V "c"))]]) ];
            SET (IDX (V "out") (V "idx")) (V "acc") ]
      ];
    FN p_ten "ptlf_graph_moe_combine_p16" [(p_ctx, "ctx"); (p_ten, "exp_out"); (p_ten, "weights")]
      [ DECL p_ten "shape" (CALL "ggml_new_tensor_2d" [V "ctx"; V "GGML_TYPE_PTLF16"; IDX (ARR (V "exp_out") "ne") (ZI 0); IDX (ARR (V "weights") "ne") (ZI 1)]);
        RET (CALL "ggml_map_custom3" [V "ctx"; V "shape"; V "exp_out"; V "weights"; V "ptlf_graph_moe_combine_p16_op"; V "GGML_N_TASKS_MAX"; V "NULL"]) ]
  ].

(* --------------------------------------------------------------------- *)
(* 10. Gemma 4, Qwen3.5 Q-Gate, and Gated DeltaNet Ops                   *)
(* --------------------------------------------------------------------- *)

Definition ptlf_graph_gemma4_dn_ast : list cdecl :=
  [ CD_Comment "Pure log-domain PTLF16 Gemma 4 ops (ptlf_gemma4.v): tanh, gelu_tanh, GeGLU, softcap";
    FN CT_U16 "p16_tanh" [(CT_U16, "x")]
      [ RET (CALL "p16_sub" [CALL "p16_mul" [ZI 16675; CALL "p16_sigmoid" [CALL "p16_mul" [ZI 16675; V "x"]]]; V "PTLF_ONE16"]) ];
    FN CT_U16 "p16_gelu_tanh" [(CT_U16, "x")]
      [ DECL CT_U16 "x3" (CALL "p16_mul" [V "x"; CALL "p16_mul" [V "x"; V "x"]]);
        DECL CT_U16 "inner" (CALL "p16_mul" [ZI 16289; CALL "p16_add" [V "x"; CALL "p16_mul" [ZI 15079; V "x3"]]]);
        RET (CALL "p16_mul" [ZI 16093; CALL "p16_mul" [V "x"; CALL "p16_add" [V "PTLF_ONE16"; CALL "p16_tanh" [V "inner"]]]])
      ];
    FN CT_U16 "p16_geglu" [(CT_U16, "gate"); (CT_U16, "up")]
      [ RET (CALL "p16_mul" [CALL "p16_gelu_tanh" [V "gate"]; V "up"]) ];
    FN CT_U16 "p16_softcap" [(CT_U16, "x"); (CT_U16, "cap")]
      [ RET (CALL "p16_mul" [V "cap"; CALL "p16_tanh" [CALL "p16_div" [V "x"; V "cap"]]]) ];
    FN CT_Void "ptlf_graph_geglu_op"
      [(p_ten, "dst"); (cp_ten, "gate"); (cp_ten, "up"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ VUSE "userdata";
        CDECL CT_Size "n" (CAST CT_Size (CALL "ggml_nelements" [V "gate"]));
        CDECL CT_Size "i0" (DIV (MUL (V "n") (CAST CT_Size (V "ith"))) (CAST CT_Size (V "nth")));
        CDECL CT_Size "i1" (DIV (MUL (V "n") (CAST CT_Size (ADD (V "ith") (ZI 1)))) (CAST CT_Size (V "nth")));
        CDECL cp_u16 "pg" (CAST cp_u16 (ARR (V "gate") "data"));
        CDECL cp_u16 "pu" (CAST cp_u16 (ARR (V "up") "data"));
        DECL p_u16 "pd" (CAST p_u16 (ARR (V "dst") "data"));
        FOR_INC CT_Size "i" (V "i0") (V "i1")
          [ SET (IDX (V "pd") (V "i")) (CALL "p16_geglu" [IDX (V "pg") (V "i"); IDX (V "pu") (V "i")]) ]
      ];
    FN p_ten "ptlf_graph_geglu" [(p_ctx, "ctx"); (p_ten, "gate"); (p_ten, "up")]
      [ EX (CALL "ptlf_graph_check" [V "gate"]);
        EX (CALL "ptlf_graph_check" [V "up"]);
        RET (CALL "ggml_map_custom2" [V "ctx"; V "gate"; V "up"; V "ptlf_graph_geglu_op"; V "GGML_N_TASKS_MAX"; V "NULL"]) ];
    FN CT_Void "ptlf_graph_softcap_op"
      [(p_ten, "dst"); (cp_ten, "x"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ CDECL CT_U16 "cap" (DRF (CAST cp_u16 (V "userdata")));
        CDECL CT_Size "n" (CAST CT_Size (CALL "ggml_nelements" [V "x"]));
        CDECL CT_Size "i0" (DIV (MUL (V "n") (CAST CT_Size (V "ith"))) (CAST CT_Size (V "nth")));
        CDECL CT_Size "i1" (DIV (MUL (V "n") (CAST CT_Size (ADD (V "ith") (ZI 1)))) (CAST CT_Size (V "nth")));
        CDECL cp_u16 "px" (CAST cp_u16 (ARR (V "x") "data"));
        DECL p_u16 "pd" (CAST p_u16 (ARR (V "dst") "data"));
        FOR_INC CT_Size "i" (V "i0") (V "i1")
          [ SET (IDX (V "pd") (V "i")) (CALL "p16_softcap" [IDX (V "px") (V "i"); V "cap"]) ]
      ];
    FN p_ten "ptlf_graph_softcap" [(p_ctx, "ctx"); (p_ten, "x"); (p_u16, "cap_ptr")]
      [ EX (CALL "ptlf_graph_check" [V "x"]);
        RET (CALL "ggml_map_custom1" [V "ctx"; V "x"; V "ptlf_graph_softcap_op"; V "GGML_N_TASKS_MAX"; V "cap_ptr"]) ];
    CD_Comment "Qwen3.5 full-attention Q-gate split + sigmoid gate (pure log-domain PTLF16)";
    FN CT_Void "ptlf_graph_qgate_extract_q_op"
      [(p_ten, "dst"); (cp_ten, "shape"); (cp_ten, "q_full"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ VUSE "shape";
        CDECL (CP ty_layer) "ly" (CAST (CP ty_layer) (V "userdata"));
        CDECL CT_I64 "n_tok" (IDX (ARR (V "q_full") "ne") (ZI 1));
        CDECL CT_I64 "t0" (DIV (MUL (V "n_tok") (V "ith")) (V "nth"));
        CDECL CT_I64 "t1" (DIV (MUL (V "n_tok") (ADD (V "ith") (ZI 1))) (V "nth"));
        CDECL CT_Size "nh" (CAST CT_Size (ARR (V "ly") "n_head"));
        CDECL CT_Size "hd" (CAST CT_Size (ARR (V "ly") "head_dim"));
        CDECL cp_u16 "src" (CAST cp_u16 (ARR (V "q_full") "data"));
        DECL p_u16 "pd" (CAST p_u16 (ARR (V "dst") "data"));
        FOR_INC CT_I64 "t" (V "t0") (V "t1")
          [ FOR_INC CT_Size "h" (ZI 0) (V "nh")
              [ EX (CALL "memcpy"
                      [ ADD (V "pd") (MUL (ADD (MUL (CAST CT_Size (V "t")) (V "nh")) (V "h")) (V "hd"));
                        ADD (V "src") (MUL (ADD (MUL (MUL (CAST CT_Size (V "t")) (ZI 2)) (V "nh")) (MUL (ZI 2) (V "h"))) (V "hd"));
                        MUL (V "hd") (SZ CT_U16) ]) ] ]
      ];
    FN CT_Void "ptlf_graph_qgate_extract_g_op"
      [(p_ten, "dst"); (cp_ten, "shape"); (cp_ten, "q_full"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ VUSE "shape";
        CDECL (CP ty_layer) "ly" (CAST (CP ty_layer) (V "userdata"));
        CDECL CT_I64 "n_tok" (IDX (ARR (V "q_full") "ne") (ZI 1));
        CDECL CT_I64 "t0" (DIV (MUL (V "n_tok") (V "ith")) (V "nth"));
        CDECL CT_I64 "t1" (DIV (MUL (V "n_tok") (ADD (V "ith") (ZI 1))) (V "nth"));
        CDECL CT_Size "nh" (CAST CT_Size (ARR (V "ly") "n_head"));
        CDECL CT_Size "hd" (CAST CT_Size (ARR (V "ly") "head_dim"));
        CDECL cp_u16 "src" (CAST cp_u16 (ARR (V "q_full") "data"));
        DECL p_u16 "pd" (CAST p_u16 (ARR (V "dst") "data"));
        FOR_INC CT_I64 "t" (V "t0") (V "t1")
          [ FOR_INC CT_Size "h" (ZI 0) (V "nh")
              [ EX (CALL "memcpy"
                      [ ADD (V "pd") (MUL (ADD (MUL (CAST CT_Size (V "t")) (V "nh")) (V "h")) (V "hd"));
                        ADD (V "src") (MUL (ADD (ADD (MUL (MUL (CAST CT_Size (V "t")) (ZI 2)) (V "nh")) (MUL (ZI 2) (V "h"))) (ZI 1)) (V "hd"));
                        MUL (V "hd") (SZ CT_U16) ]) ] ]
      ];
    FN CT_Void "ptlf_graph_mul_sigmoid_op"
      [(p_ten, "dst"); (cp_ten, "a"); (cp_ten, "b"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ VUSE "userdata";
        CDECL CT_Size "n" (CAST CT_Size (CALL "ggml_nelements" [V "dst"]));
        CDECL CT_Size "i0" (DIV (MUL (V "n") (CAST CT_Size (V "ith"))) (CAST CT_Size (V "nth")));
        CDECL CT_Size "i1" (DIV (MUL (V "n") (CAST CT_Size (ADD (V "ith") (ZI 1)))) (CAST CT_Size (V "nth")));
        CDECL cp_u16 "pa" (CAST cp_u16 (ARR (V "a") "data"));
        CDECL cp_u16 "pb" (CAST cp_u16 (ARR (V "b") "data"));
        DECL p_u16 "pd" (CAST p_u16 (ARR (V "dst") "data"));
        FOR_INC CT_Size "i" (V "i0") (V "i1")
          [ SET (IDX (V "pd") (V "i")) (CALL "p16_mul" [IDX (V "pa") (V "i"); CALL "p16_sigmoid" [IDX (V "pb") (V "i")]]) ]
      ];
    FN p_ten "ptlf_graph_mul_sigmoid" [(p_ctx, "ctx"); (p_ten, "a"); (p_ten, "b")]
      [ EX (CALL "ptlf_graph_check" [V "a"]);
        EX (CALL "ptlf_graph_check" [V "b"]);
        RET (CALL "ggml_map_custom2" [V "ctx"; V "a"; V "b"; V "ptlf_graph_mul_sigmoid_op"; V "GGML_N_TASKS_MAX"; V "NULL"]) ];
    FN CT_Void "ptlf_graph_unrot_mul_sigmoid_op"
      [(p_ten, "dst"); (cp_ten, "a_rot"); (cp_ten, "gate"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ VUSE "userdata";
        CDECL CT_I64 "n_tok" (IDX (ARR (V "a_rot") "ne") (ZI 1));
        CDECL CT_Size "n_cols" (CAST CT_Size (IDX (ARR (V "a_rot") "ne") (ZI 0)));
        CDECL CT_I64 "t0" (DIV (MUL (V "n_tok") (V "ith")) (V "nth"));
        CDECL CT_I64 "t1" (DIV (MUL (V "n_tok") (ADD (V "ith") (ZI 1))) (V "nth"));
        CDECL CT_U16 "corr5" (CALL "had_trib_corr_c" [ZI 5]);
        CDECL cp_u16 "pa" (CAST cp_u16 (ARR (V "a_rot") "data"));
        CDECL cp_u16 "pg" (CAST cp_u16 (ARR (V "gate") "data"));
        DECL p_u16 "pd" (CAST p_u16 (ARR (V "dst") "data"));
        FOR_INC CT_I64 "t" (V "t0") (V "t1")
          [ CDECL cp_u16 "ar" (ADD (V "pa") (MUL (CAST CT_Size (V "t")) (V "n_cols")));
            CDECL cp_u16 "gr" (ADD (V "pg") (MUL (CAST CT_Size (V "t")) (V "n_cols")));
            DECL p_u16   "dr" (ADD (V "pd") (MUL (CAST CT_Size (V "t")) (V "n_cols")));
            FOR_ (DECL CT_Size "off" (ZI 0)) (LT (V "off") (V "n_cols")) (SET_ADD (V "off") (ZI 32))
              [ DECL CT_Size "len" (TERN (LT (SUB (V "n_cols") (V "off")) (ZI 32)) (SUB (V "n_cols") (V "off")) (ZI 32));
                IF2 (EQ (V "len") (ZI 32))
                  [ DA CT_U16 "tmp" [32%nat];
                    FOR_INC CT_Size "i" (ZI 0) (ZI 32)
                      [ SET (IDX (V "tmp") (V "i")) (IDX (V "ar") (ADD (V "off") (V "i"))) ];
                    EX (CALL "p16_fwht" [ZI 5; V "tmp"]);
                    FOR_INC CT_Size "i" (ZI 0) (ZI 32)
                      [ DECL CT_U16 "v" (CALL "p16_mul" [V "corr5"; CALL "p16_shift_rung" [NEG (ZI 3); IDX (V "tmp") (V "i")]]);
                        IF1 (BAND (SHR (V "PTLF_HAD32_SIGN_MASK") (V "i")) (ZU 1)) [SET (V "v") (CALL "p16_neg" [V "v"])];
                        SET (IDX (V "dr") (ADD (V "off") (V "i"))) (CALL "p16_mul" [V "v"; CALL "p16_sigmoid" [IDX (V "gr") (ADD (V "off") (V "i"))]]) ] ]
                  [ FOR_INC CT_Size "i" (ZI 0) (V "len")
                      [ SET (IDX (V "dr") (ADD (V "off") (V "i"))) (CALL "p16_mul" [IDX (V "ar") (ADD (V "off") (V "i")); CALL "p16_sigmoid" [IDX (V "gr") (ADD (V "off") (V "i"))]]) ] ] ] ]
      ];
    FN p_ten "ptlf_graph_unrot_mul_sigmoid" [(p_ctx, "ctx"); (p_ten, "a_rot"); (p_ten, "gate")]
      [ EX (CALL "ptlf_graph_check" [V "a_rot"]);
        EX (CALL "ptlf_graph_check" [V "gate"]);
        RET (CALL "ggml_map_custom2" [V "ctx"; V "a_rot"; V "gate"; V "ptlf_graph_unrot_mul_sigmoid_op"; V "GGML_N_TASKS_MAX"; V "NULL"]) ];
    CD_Comment "Gated DeltaNet / Qwen3.5 recurrent ops (ptlf_deltanet.v, pure log-domain PTLF16)";
    FN CT_Void "ptlf_graph_dn_extract_z_op"
      [(p_ten, "dst"); (cp_ten, "shape"); (cp_ten, "qkvz"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ VUSE "shape";
        CDECL (CP ty_layer) "ly" (CAST (CP ty_layer) (V "userdata"));
        CDECL CT_I64 "n_tok" (IDX (ARR (V "qkvz") "ne") (ZI 1));
        CDECL CT_I64 "t0" (DIV (MUL (V "n_tok") (V "ith")) (V "nth"));
        CDECL CT_I64 "t1" (DIV (MUL (V "n_tok") (ADD (V "ith") (ZI 1))) (V "nth"));
        CDECL CT_Size "n_z" (MUL (CAST CT_Size (ARR (V "ly") "dn_head_v_dim")) (CAST CT_Size (ARR (V "ly") "dn_n_v_heads")));
        CDECL CT_Size "src_cols" (CAST CT_Size (IDX (ARR (V "qkvz") "ne") (ZI 0)));
        CDECL CT_Size "off" (SUB (V "src_cols") (V "n_z"));
        CDECL cp_u16 "src" (CAST cp_u16 (ARR (V "qkvz") "data"));
        DECL p_u16 "pd" (CAST p_u16 (ARR (V "dst") "data"));
        FOR_INC CT_I64 "t" (V "t0") (V "t1")
          [ EX (CALL "memcpy"
                  [ ADD (V "pd") (MUL (CAST CT_Size (V "t")) (V "n_z"));
                    ADD (ADD (V "src") (MUL (CAST CT_Size (V "t")) (V "src_cols"))) (V "off");
                    MUL (V "n_z") (SZ CT_U16) ]) ]
      ];
    FN CT_Void "ptlf_graph_dn_concat_ba_op"
      [(p_ten, "dst"); (cp_ten, "shape"); (cp_ten, "beta"); (cp_ten, "alpha"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ VUSE "shape"; VUSE "userdata";
        CDECL CT_I64 "n_tok" (IDX (ARR (V "beta") "ne") (ZI 1));
        CDECL CT_I64 "t0" (DIV (MUL (V "n_tok") (V "ith")) (V "nth"));
        CDECL CT_I64 "t1" (DIV (MUL (V "n_tok") (ADD (V "ith") (ZI 1))) (V "nth"));
        CDECL CT_Size "nh" (CAST CT_Size (IDX (ARR (V "beta") "ne") (ZI 0)));
        CDECL cp_u16 "pb" (CAST cp_u16 (ARR (V "beta") "data"));
        CDECL cp_u16 "pa" (CAST cp_u16 (ARR (V "alpha") "data"));
        DECL p_u16 "pd" (CAST p_u16 (ARR (V "dst") "data"));
        FOR_INC CT_I64 "t" (V "t0") (V "t1")
          [ EX (CALL "memcpy" [ADD (V "pd") (MUL (MUL (CAST CT_Size (V "t")) (ZI 2)) (V "nh")); ADD (V "pb") (MUL (CAST CT_Size (V "t")) (V "nh")); MUL (V "nh") (SZ CT_U16)]);
            EX (CALL "memcpy" [ADD (ADD (V "pd") (MUL (MUL (CAST CT_Size (V "t")) (ZI 2)) (V "nh"))) (V "nh"); ADD (V "pa") (MUL (CAST CT_Size (V "t")) (V "nh")); MUL (V "nh") (SZ CT_U16)]) ]
      ];
    FN CT_Void "ptlf_graph_dn_conv_silu_op"
      [(p_ten, "dst"); (cp_ten, "shape"); (cp_ten, "qkv"); (cp_ten, "t_pos"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ VUSE "shape";
        DECL (P ty_layer) "ly" (CAST (P ty_layer) (V "userdata"));
        CDECL CT_I64 "n_tok" (IDX (ARR (V "qkv") "ne") (ZI 1));
        CDECL CT_Size "conv_ch" (CAST CT_Size (IDX (ARR (V "dst") "ne") (ZI 0)));
        CDECL CT_Size "src_cols" (CAST CT_Size (IDX (ARR (V "qkv") "ne") (ZI 0)));
        CDECL CT_Int "d_conv" (ARR (V "ly") "dn_d_conv");
        CDECL CT_Int "hist_len" (TERN (GT (V "d_conv") (ZI 1)) (SUB (V "d_conv") (ZI 1)) (ZI 0));
        CDECL CT_Size "c0" (DIV (MUL (V "conv_ch") (CAST CT_Size (V "ith"))) (CAST CT_Size (V "nth")));
        CDECL CT_Size "c1" (DIV (MUL (V "conv_ch") (CAST CT_Size (ADD (V "ith") (ZI 1)))) (CAST CT_Size (V "nth")));
        CDECL CT_I32 "pos0" (TERN (LAND (V "t_pos") (LAND (ARR (V "t_pos") "data") (GT (V "n_tok") (ZI 0)))) (IDX (CAST cp_i32 (ARR (V "t_pos") "data")) (ZI 0)) (NEG (ZI 1)));
        IF1 (LAND (EQ (V "pos0") (ZI 0)) (LAND (GT (V "hist_len") (ZI 0)) (ARR (V "ly") "dn_conv_state")))
          [ EX (CALL "memset" [ADD (ARR (V "ly") "dn_conv_state") (MUL (V "c0") (CAST CT_Size (V "hist_len"))); ZI 0; MUL (MUL (SUB (V "c1") (V "c0")) (CAST CT_Size (V "hist_len"))) (SZ CT_U16)]) ];
        CDECL cp_u16 "src" (CAST cp_u16 (ARR (V "qkv") "data"));
        DECL p_u16 "pd" (CAST p_u16 (ARR (V "dst") "data"));
        FOR_INC CT_Size "c" (V "c0") (V "c1")
          [ DECL p_u16 "st" (TERN (ARR (V "ly") "dn_conv_state") (ADD (ARR (V "ly") "dn_conv_state") (MUL (V "c") (CAST CT_Size (V "hist_len")))) (V "NULL"));
            CDECL cp_u16 "kw" (ADD (ARR (V "ly") "ssm_conv1d") (MUL (V "c") (CAST CT_Size (V "d_conv"))));
            FOR_INC CT_I64 "t" (ZI 0) (V "n_tok")
              [ DECL CT_U16 "x_cur" (IDX (V "src") (ADD (MUL (CAST CT_Size (V "t")) (V "src_cols")) (V "c")));
                DECL CT_U16 "acc" (ZI 0);
                FOR_INC CT_Int "j" (ZI 0) (V "hist_len")
                  [ SET (V "acc") (CALL "p16_add" [V "acc"; CALL "p16_mul" [IDX (V "st") (V "j"); IDX (V "kw") (V "j")]]) ];
                SET (V "acc") (CALL "p16_add" [V "acc"; CALL "p16_mul" [V "x_cur"; IDX (V "kw") (V "hist_len")]]);
                SET (IDX (V "pd") (ADD (MUL (CAST CT_Size (V "t")) (V "conv_ch")) (V "c"))) (CALL "p16_silu" [V "acc"]);
                IF1 (LAND (GT (V "hist_len") (ZI 0)) (V "st"))
                  [ FOR_ (DECL CT_Int "j" (ZI 0)) (LT (ADD (V "j") (ZI 1)) (V "hist_len")) (EX (INC (V "j")))
                      [ SET (IDX (V "st") (V "j")) (IDX (V "st") (ADD (V "j") (ZI 1))) ];
                    SET (IDX (V "st") (SUB (V "hist_len") (ZI 1))) (V "x_cur") ] ] ]
      ];
    FN CT_Void "ptlf_graph_dn_rec_op"
      [(p_ten, "dst"); (cp_ten, "z"); (cp_ten, "conv_qkv"); (cp_ten, "ba"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ DECL (P ty_layer) "ly" (CAST (P ty_layer) (V "userdata"));
        CDECL CT_I64 "n_tok" (IDX (ARR (V "z") "ne") (ZI 1));
        CDECL CT_Int "dk" (ARR (V "ly") "dn_head_k_dim");
        CDECL CT_Int "dv" (ARR (V "ly") "dn_head_v_dim");
        CDECL CT_Int "n_kh" (ARR (V "ly") "dn_n_k_heads");
        CDECL CT_Int "n_vh" (ARR (V "ly") "dn_n_v_heads");
        CDECL CT_Size "key_dim" (MUL (CAST CT_Size (V "dk")) (CAST CT_Size (V "n_kh")));
        CDECL CT_Size "val_dim" (MUL (CAST CT_Size (V "dv")) (CAST CT_Size (V "n_vh")));
        CDECL CT_Size "conv_ch" (CAST CT_Size (IDX (ARR (V "conv_qkv") "ne") (ZI 0)));
        CDECL CT_Int "h0" (DIV (MUL (V "n_vh") (V "ith")) (V "nth"));
        CDECL CT_Int "h1" (DIV (MUL (V "n_vh") (ADD (V "ith") (ZI 1))) (V "nth"));
        CDECL CT_I32 "pos0" (TERN (LAND (ARR (V "ly") "t_pos_cur") (LAND (ARR (ARR (V "ly") "t_pos_cur") "data") (GT (V "n_tok") (ZI 0)))) (IDX (CAST cp_i32 (ARR (ARR (V "ly") "t_pos_cur") "data")) (ZI 0)) (NEG (ZI 1)));
        CDECL CT_U16 "inv_sqrt_dk" (CALL "p16_inv_sqrt_dim" [V "dk"]);
        CDECL CT_U16 "inv_dv" (CALL "p16_div" [V "PTLF_ONE16"; CALL "p16_of_pos_int" [V "dv"]]);
        CDECL CT_Int "max_d" (TERN (GT (V "dk") (V "dv")) (V "dk") (V "dv"));
        DA CT_U16 "q_stk" [256%nat];
        DA CT_U16 "k_stk" [256%nat];
        DA CT_U16 "y_stk" [256%nat];
        DA CT_U16 "p_stk" [256%nat];
        DECL p_u16 "q_buf" (TERN (LE (V "dk") (ZI 256)) (V "q_stk") (CAST p_u16 (CALL "malloc" [MUL (CAST CT_Size (V "dk")) (SZ CT_U16)])));
        DECL p_u16 "k_buf" (TERN (LE (V "dk") (ZI 256)) (V "k_stk") (CAST p_u16 (CALL "malloc" [MUL (CAST CT_Size (V "dk")) (SZ CT_U16)])));
        DECL p_u16 "y_buf" (TERN (LE (V "dv") (ZI 256)) (V "y_stk") (CAST p_u16 (CALL "malloc" [MUL (CAST CT_Size (V "dv")) (SZ CT_U16)])));
        DECL p_u16 "p_buf" (TERN (LE (V "max_d") (ZI 256)) (V "p_stk") (CAST p_u16 (CALL "malloc" [MUL (CAST CT_Size (V "max_d")) (SZ CT_U16)])));
        CDECL cp_u16 "p_conv" (CAST cp_u16 (ARR (V "conv_qkv") "data"));
        CDECL cp_u16 "p_z"    (CAST cp_u16 (ARR (V "z") "data"));
        CDECL cp_u16 "p_ba"   (CAST cp_u16 (ARR (V "ba") "data"));
        DECL p_u16 "p_dst"    (CAST p_u16 (ARR (V "dst") "data"));
        FOR_INC CT_Int "h" (V "h0") (V "h1")
          [ CDECL CT_Int "hk" (MOD (V "h") (V "n_kh"));
            DECL p_u16 "S_h" (ADD (ARR (V "ly") "dn_rec_state") (MUL (MUL (CAST CT_Size (V "h")) (CAST CT_Size (V "dk"))) (CAST CT_Size (V "dv"))));
            IF1 (EQ (V "pos0") (ZI 0))
              [ EX (CALL "memset" [V "S_h"; ZI 0; MUL (MUL (CAST CT_Size (V "dk")) (CAST CT_Size (V "dv"))) (SZ CT_U16)]) ];
            FOR_INC CT_I64 "t" (ZI 0) (V "n_tok")
              [ CDECL cp_u16 "crow" (ADD (V "p_conv") (MUL (CAST CT_Size (V "t")) (V "conv_ch")));
                CDECL cp_u16 "q_in" (ADD (V "crow") (MUL (CAST CT_Size (V "hk")) (CAST CT_Size (V "dk"))));
                CDECL cp_u16 "k_in" (ADD (ADD (V "crow") (V "key_dim")) (MUL (CAST CT_Size (V "hk")) (CAST CT_Size (V "dk"))));
                CDECL cp_u16 "v_in" (ADD (ADD (V "crow") (MUL (ZI 2) (V "key_dim"))) (MUL (CAST CT_Size (V "h")) (CAST CT_Size (V "dv"))));
                CDECL cp_u16 "z_in" (ADD (ADD (V "p_z") (MUL (CAST CT_Size (V "t")) (V "val_dim"))) (MUL (CAST CT_Size (V "h")) (CAST CT_Size (V "dv"))));
                CDECL cp_u16 "bar"  (ADD (V "p_ba") (MUL (CAST CT_Size (V "t")) (CAST CT_Size (MUL (ZI 2) (V "n_vh")))));
                DECL CT_U16 "beta" (CALL "p16_sigmoid" [IDX (V "bar") (V "h")]);
                DECL CT_U16 "alpha_b" (TERN (ARR (V "ly") "ssm_dt") (CALL "p16_add" [IDX (V "bar") (ADD (V "n_vh") (V "h")); IDX (ARR (V "ly") "ssm_dt") (V "h")]) (IDX (V "bar") (ADD (V "n_vh") (V "h"))));
                DECL CT_U16 "g" (CALL "p16_mul" [IDX (ARR (V "ly") "ssm_a") (V "h"); CALL "p16_softplus" [V "alpha_b"]]);
                DECL CT_U16 "decay" (CALL "p16_exp" [V "g"]);
                FOR_INC CT_Int "i" (ZI 0) (V "dk") [SET (IDX (V "p_buf") (V "i")) (CALL "p16_mul" [IDX (V "q_in") (V "i"); IDX (V "q_in") (V "i")])];
                DECL CT_U16 "q_sc" (CALL "p16_mul" [CALL "p16_rsqrt" [CALL "p16_add" [CALL "ptlf_p16_sum_n_vec" [V "p_buf"; CAST CT_Size (V "dk")]; ARR (V "ly") "dn_eps"]]; V "inv_sqrt_dk"]);
                FOR_INC CT_Int "i" (ZI 0) (V "dk") [SET (IDX (V "q_buf") (V "i")) (CALL "p16_mul" [IDX (V "q_in") (V "i"); V "q_sc"])];
                FOR_INC CT_Int "i" (ZI 0) (V "dk") [SET (IDX (V "p_buf") (V "i")) (CALL "p16_mul" [IDX (V "k_in") (V "i"); IDX (V "k_in") (V "i")])];
                DECL CT_U16 "k_inv" (CALL "p16_rsqrt" [CALL "p16_add" [CALL "ptlf_p16_sum_n_vec" [V "p_buf"; CAST CT_Size (V "dk")]; ARR (V "ly") "dn_eps"]]);
                FOR_INC CT_Int "i" (ZI 0) (V "dk") [SET (IDX (V "k_buf") (V "i")) (CALL "p16_mul" [IDX (V "k_in") (V "i"); V "k_inv"])];
                FOR_INC CT_Int "j" (ZI 0) (V "dv")
                  [ DECL p_u16 "row" (ADD (V "S_h") (MUL (CAST CT_Size (V "j")) (CAST CT_Size (V "dk"))));
                    FOR_INC CT_Int "i" (ZI 0) (V "dk")
                      [ SET (IDX (V "row") (V "i")) (CALL "p16_mul" [IDX (V "row") (V "i"); V "decay"]);
                        SET (IDX (V "p_buf") (V "i")) (CALL "p16_mul" [IDX (V "row") (V "i"); IDX (V "k_buf") (V "i")]) ];
                    DECL CT_U16 "v_pred" (CALL "ptlf_p16_sum_n_vec" [V "p_buf"; CAST CT_Size (V "dk")]);
                    DECL CT_U16 "delta_j" (CALL "p16_mul" [V "beta"; CALL "p16_sub" [IDX (V "v_in") (V "j"); V "v_pred"]]);
                    FOR_INC CT_Int "i" (ZI 0) (V "dk")
                      [ SET (IDX (V "row") (V "i")) (CALL "p16_add" [IDX (V "row") (V "i"); CALL "p16_mul" [IDX (V "k_buf") (V "i"); V "delta_j"]]);
                        SET (IDX (V "p_buf") (V "i")) (CALL "p16_mul" [IDX (V "row") (V "i"); IDX (V "q_buf") (V "i")]) ];
                    SET (IDX (V "y_buf") (V "j")) (CALL "ptlf_p16_sum_n_vec" [V "p_buf"; CAST CT_Size (V "dk")]) ];
                FOR_INC CT_Int "j" (ZI 0) (V "dv") [SET (IDX (V "p_buf") (V "j")) (CALL "p16_mul" [IDX (V "y_buf") (V "j"); IDX (V "y_buf") (V "j")])];
                DECL CT_U16 "y_irms" (CALL "p16_rsqrt" [CALL "p16_add" [CALL "p16_mul" [CALL "ptlf_p16_sum_n_vec" [V "p_buf"; CAST CT_Size (V "dv")]; V "inv_dv"]; ARR (V "ly") "dn_eps"]]);
                DECL p_u16 "drow" (ADD (ADD (V "p_dst") (MUL (CAST CT_Size (V "t")) (V "val_dim"))) (MUL (CAST CT_Size (V "h")) (CAST CT_Size (V "dv"))));
                FOR_INC CT_Int "j" (ZI 0) (V "dv")
                  [ DECL CT_U16 "yn" (CALL "p16_mul" [IDX (V "y_buf") (V "j"); V "y_irms"]);
                    IF1 (ARR (V "ly") "ssm_norm") [SET (V "yn") (CALL "p16_mul" [V "yn"; IDX (ARR (V "ly") "ssm_norm") (V "j")])];
                    SET (IDX (V "drow") (V "j")) (CALL "p16_mul" [V "yn"; CALL "p16_silu" [IDX (V "z_in") (V "j")]]) ] ] ];
        IF1 (NE (V "q_buf") (V "q_stk")) [EX (CALL "free" [V "q_buf"])];
        IF1 (NE (V "k_buf") (V "k_stk")) [EX (CALL "free" [V "k_buf"])];
        IF1 (NE (V "y_buf") (V "y_stk")) [EX (CALL "free" [V "y_buf"])];
        IF1 (NE (V "p_buf") (V "p_stk")) [EX (CALL "free" [V "p_buf"])]
      ];
    FN p_ten "ptlf_graph_deltanet"
      [(p_ctx, "ctx"); (P ty_layer, "ly"); (p_ten, "qkv_in"); (p_ten, "z"); (p_ten, "ba"); (p_ten, "t_pos")]
      [ EX (CALL "ptlf_graph_check" [V "qkv_in"]);
        EX (CALL "ptlf_graph_check" [V "z"]);
        EX (CALL "ptlf_graph_check" [V "ba"]);
        CDECL CT_I64 "conv_ch"
          (ADD (MUL (MUL (CAST CT_I64 (ARR (V "ly") "dn_head_k_dim")) (CAST CT_I64 (ARR (V "ly") "dn_n_k_heads"))) (ZI 2))
               (MUL (CAST CT_I64 (ARR (V "ly") "dn_head_v_dim")) (CAST CT_I64 (ARR (V "ly") "dn_n_v_heads"))));
        DECL p_ten "conv_shape" (CALL "ggml_new_tensor_2d" [V "ctx"; V "GGML_TYPE_PTLF16"; V "conv_ch"; IDX (ARR (V "qkv_in") "ne") (ZI 1)]);
        DECL p_ten "conv_qkv"   (CALL "ggml_map_custom3" [V "ctx"; V "conv_shape"; V "qkv_in"; V "t_pos"; V "ptlf_graph_dn_conv_silu_op"; V "GGML_N_TASKS_MAX"; V "ly"]);
        RET (CALL "ggml_map_custom3" [V "ctx"; V "z"; V "conv_qkv"; V "ba"; V "ptlf_graph_dn_rec_op"; V "GGML_N_TASKS_MAX"; V "ly"])
      ]
  ].

(* --------------------------------------------------------------------- *)
(* 11. Native PTLF16 Graph Ops (no m-format quantization/rotation)       *)
(* --------------------------------------------------------------------- *)

Definition ptlf_graph_native_ast : list cdecl :=
  [ CD_Comment "Native PTLF16 graph ops (no m-format quantization/rotation)";
    FN CT_Void "ptlf_graph_embed_p16_op"
      [(p_ten, "dst"); (cp_ten, "shape"); (cp_ten, "t_tokens"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ VUSE "shape";
        CDECL (CP ty_model) "pm" (CAST (CP ty_model) (V "userdata"));
        CDECL cp_i32 "toks" (CAST cp_i32 (ARR (V "t_tokens") "data"));
        CDECL CT_I64 "n_tokens" (IDX (ARR (V "t_tokens") "ne") (ZI 0));
        CDECL CT_I64 "t0" (DIV (MUL (V "n_tokens") (V "ith")) (V "nth"));
        CDECL CT_I64 "t1" (DIV (MUL (V "n_tokens") (ADD (V "ith") (ZI 1))) (V "nth"));
        FOR_INC CT_I64 "t" (V "t0") (V "t1")
          [ DECL p_u16 "dst_row" (ADD (CAST p_u16 (ARR (V "dst") "data")) (MUL (CAST CT_Size (V "t")) (ARR (V "pm") "n_embd")));
            CDECL cp_u16 "src_row" (ADD (ARR (V "pm") "tok_embd") (MUL (CAST CT_Size (IDX (V "toks") (V "t"))) (ARR (V "pm") "n_embd")));
            IF2 (NE (ARR (V "pm") "embd_scale_p16") (ZI 0))
              [ FOR_INC CT_Int "c" (ZI 0) (ARR (V "pm") "n_embd")
                  [ SET (IDX (V "dst_row") (V "c")) (CALL "p16_mul" [IDX (V "src_row") (V "c"); ARR (V "pm") "embd_scale_p16"]) ] ]
              [ EX (CALL "memcpy" [V "dst_row"; V "src_row"; MUL (CAST CT_Size (ARR (V "pm") "n_embd")) (SZ CT_U16)]) ] ]
      ];
    FN p_ten "ptlf_graph_embed_p16" [(p_ctx, "ctx"); (P ty_model, "pm"); (p_ten, "t_tokens"); (CT_I64, "n_tokens")]
      [ DECL p_ten "shape" (CALL "ggml_new_tensor_2d" [V "ctx"; V "GGML_TYPE_PTLF16"; ARR (V "pm") "n_embd"; V "n_tokens"]);
        RET (CALL "ggml_map_custom2" [V "ctx"; V "shape"; V "t_tokens"; V "ptlf_graph_embed_p16_op"; V "GGML_N_TASKS_MAX"; V "pm"]) ];
    FN CT_Void "ptlf_graph_rmsnorm_p16_op"
      [(p_ten, "dst"); (cp_ten, "x"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ CDECL (CP ty_rmsn) "args" (CAST (CP ty_rmsn) (V "userdata"));
        CDECL CT_I64 "ne0" (IDX (ARR (V "x") "ne") (ZI 0));
        CDECL CT_I64 "n_tokens" (IDX (ARR (V "x") "ne") (ZI 1));
        CDECL CT_U16 "n_p16" (CALL "p16_of_pos_int" [CAST CT_I32 (V "ne0")]);
        CDECL CT_I64 "t0" (DIV (MUL (V "n_tokens") (V "ith")) (V "nth"));
        CDECL CT_I64 "t1" (DIV (MUL (V "n_tokens") (ADD (V "ith") (ZI 1))) (V "nth"));
        DECL p_u16 "sq" (CAST p_u16 (CALL "malloc" [MUL (CAST CT_Size (V "ne0")) (SZ CT_U16)]));
        FOR_INC CT_I64 "t" (V "t0") (V "t1")
          [ CDECL cp_u16 "px" (ADD (CAST cp_u16 (ARR (V "x") "data")) (MUL (CAST CT_Size (V "t")) (V "ne0")));
            DECL p_u16   "pd" (ADD (CAST p_u16 (ARR (V "dst") "data")) (MUL (CAST CT_Size (V "t")) (V "ne0")));
            EX (CALL "ptlf_p16_mul_vec" [V "sq"; V "px"; V "px"; CAST CT_Size (V "ne0")]);
            DECL CT_U16 "mean_sq" (CALL "p16_div" [CALL "p16_sum_n" [V "sq"; CAST CT_Size (V "ne0")]; V "n_p16"]);
            DECL CT_U16 "irms" (CALL "p16_rsqrt" [CALL "p16_add" [V "mean_sq"; ARR (V "args") "eps"]]);
            FOR_INC CT_I64 "i" (ZI 0) (V "ne0")
              [ SET (IDX (V "pd") (V "i")) (CALL "p16_mul" [IDX (V "px") (V "i"); V "irms"]) ];
            IF1 (ARR (V "args") "gamma") [EX (CALL "ptlf_p16_mul_vec" [V "pd"; V "pd"; ARR (V "args") "gamma"; CAST CT_Size (V "ne0")])] ];
        EX (CALL "free" [V "sq"])
      ];
    FN p_ten "ptlf_graph_rmsnorm_p16" [(p_ctx, "ctx"); (p_ten, "x"); (P ty_rmsn, "args")]
      [ EX (CALL "ptlf_graph_check" [V "x"]);
        RET (CALL "ggml_map_custom1" [V "ctx"; V "x"; V "ptlf_graph_rmsnorm_p16_op"; V "GGML_N_TASKS_MAX"; V "args"]) ];
    FN CT_Void "ptlf_graph_native_gemm_op"
      [(p_ten, "dst"); (cp_ten, "shape"); (cp_ten, "x"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ VUSE "shape";
        CDECL (CP ty_nt) "W" (CAST (CP ty_nt) (V "userdata"));
        CDECL CT_Size "n_rows" (ARR (V "W") "n_rows");
        CDECL CT_Size "n_cols" (ARR (V "W") "n_cols");
        CDECL CT_Size "n_tokens" (CAST CT_Size (IDX (ARR (V "x") "ne") (ZI 1)));
        CDECL CT_Size "r0" (DIV (MUL (V "n_rows") (CAST CT_Size (V "ith"))) (CAST CT_Size (V "nth")));
        CDECL CT_Size "r1" (DIV (MUL (V "n_rows") (CAST CT_Size (ADD (V "ith") (ZI 1)))) (CAST CT_Size (V "nth")));
        IF2 (EQ (V "n_tokens") (ZI 1))
          [ EX (CALL "ptlf_p16_gemv" [CAST p_u16 (ARR (V "dst") "data"); ARR (V "W") "data"; CAST cp_u16 (ARR (V "x") "data"); V "n_rows"; V "n_cols"; V "r0"; V "r1"]) ]
          [ EX (CALL "ptlf_p16_gemm" [CAST p_u16 (ARR (V "dst") "data"); ARR (V "W") "data"; CAST cp_u16 (ARR (V "x") "data"); V "n_rows"; V "n_cols"; V "n_tokens"; V "r0"; V "r1"]) ]
      ];
    FN p_ten "ptlf_graph_native_gemm" [(p_ctx, "ctx"); (P ty_nt, "W"); (p_ten, "x")]
      [ DECL p_ten "shape" (CALL "ggml_new_tensor_2d" [V "ctx"; V "GGML_TYPE_PTLF16"; CAST CT_I64 (ARR (V "W") "n_rows"); IDX (ARR (V "x") "ne") (ZI 1)]);
        RET (CALL "ggml_map_custom2" [V "ctx"; V "shape"; V "x"; V "ptlf_graph_native_gemm_op"; V "GGML_N_TASKS_MAX"; V "W"]) ];
    FN CT_Void "ptlf_graph_native_kv_push_op"
      [(p_ten, "dst"); (cp_ten, "k_rope"); (cp_ten, "v"); (cp_ten, "t_tokens"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ DECL (P ty_layer) "ly" (CAST (P ty_layer) (V "userdata"));
        CDECL cp_i32 "toks" (CAST cp_i32 (ARR (V "t_tokens") "data"));
        CDECL CT_I64 "n_tokens" (IDX (ARR (V "t_tokens") "ne") (ZI 0));
        CDECL CT_I64 "kv_dim" (IDX (ARR (V "k_rope") "ne") (ZI 0));
        CDECL CT_Int "hd" (ARR (V "ly") "head_dim");
        CDECL CT_Int "n_kv" (ARR (V "ly") "n_head_kv");
        CDECL cp_i32 "poss"
          (TERN (LAND (ARR (V "ly") "t_pos_cur") (ARR (ARR (V "ly") "t_pos_cur") "data"))
                (CAST cp_i32 (ARR (ARR (V "ly") "t_pos_cur") "data"))
                (V "NULL"));
        CDECL CT_Int "reset_seq" (LAND (V "poss") (LAND (GT (V "n_tokens") (ZI 0)) (EQ (IDX (V "poss") (ZI 0)) (ZI 0))));
        CDECL CT_Int "h0" (CAST CT_Int (DIV (MUL (V "n_kv") (V "ith")) (V "nth")));
        CDECL CT_Int "h1" (CAST CT_Int (DIV (MUL (V "n_kv") (ADD (V "ith") (ZI 1))) (V "nth")));
        FOR_INC CT_Int "h" (V "h0") (V "h1")
          [ DECL (P ty_rp16h) "kh" (ADR (IDX (ARR (V "ly") "kv_heads_p16") (V "h")));
            IF1 (NOT (ARR (V "kh") "root")) [SET (ARR (V "kh") "root") (CALL "ptlf_radix_p16_new" [])];
            IF1 (V "reset_seq") [SET (ARR (V "kh") "seq_len") (ZI 0)];
            DECL CT_Size "need" (ADD (ARR (V "kh") "seq_len") (CAST CT_Size (V "n_tokens")));
            IF1 (GT (V "need") (ARR (V "kh") "seq_cap"))
              [ DECL CT_Size "nc" (MUL (V "need") (ZI 2));
                SET (ARR (V "kh") "seq") (CAST (P (P ty_rp16n)) (CALL "realloc" [ARR (V "kh") "seq"; MUL (V "nc") (SZ (P ty_rp16n))]));
                SET (ARR (V "kh") "seq_cap") (V "nc") ];
            IF1 (GT (CAST CT_Size (V "n_tokens")) (ARR (V "kh") "batch_cap"))
              [ SET (ARR (V "kh") "batch_start") (CAST p_sz (CALL "realloc" [ARR (V "kh") "batch_start"; MUL (CAST CT_Size (V "n_tokens")) (SZ CT_Size)]));
                SET (ARR (V "kh") "batch_pos")   (CAST p_sz (CALL "realloc" [ARR (V "kh") "batch_pos";   MUL (CAST CT_Size (V "n_tokens")) (SZ CT_Size)]));
                SET (ARR (V "kh") "batch_cap")   (CAST CT_Size (V "n_tokens")) ];
            DECL CT_Size "seq_base" (ZI 0);
            DECL (P ty_rp16n) "cur" (TERN (EQ (ARR (V "kh") "seq_len") (ZI 0)) (ARR (V "kh") "root") (IDX (ARR (V "kh") "seq") (SUB (ARR (V "kh") "seq_len") (ZI 1))));
            FOR_INC CT_I64 "t" (ZI 0) (V "n_tokens")
              [ IF1 (LAND (V "poss") (EQ (IDX (V "poss") (V "t")) (ZI 0)))
                  [ SET (V "seq_base") (ARR (V "kh") "seq_len");
                    SET (V "cur") (ARR (V "kh") "root") ];
                SET (V "cur") (CALL "ptlf_radix_p16_get_or_add" [V "cur"; IDX (V "toks") (V "t")]);
                IF1 (NOT (ARR (V "cur") "has_val"))
                  [ SET (ARR (V "cur") "k") (CAST p_u16 (CALL "malloc" [MUL (CAST CT_Size (V "hd")) (SZ CT_U16)]));
                    SET (ARR (V "cur") "v") (CAST p_u16 (CALL "malloc" [MUL (CAST CT_Size (V "hd")) (SZ CT_U16)]));
                    EX (CALL "memcpy" [ARR (V "cur") "k"; ADD (ADD (CAST cp_u16 (ARR (V "k_rope") "data")) (MUL (CAST CT_Size (V "t")) (V "kv_dim"))) (MUL (V "h") (V "hd")); MUL (CAST CT_Size (V "hd")) (SZ CT_U16)]);
                    EX (CALL "memcpy" [ARR (V "cur") "v"; ADD (ADD (CAST cp_u16 (ARR (V "v") "data"))      (MUL (CAST CT_Size (V "t")) (V "kv_dim"))) (MUL (V "h") (V "hd")); MUL (CAST CT_Size (V "hd")) (SZ CT_U16)]);
                    SET (ARR (V "cur") "has_val") (ZI 1) ];
                SET (IDX (ARR (V "kh") "batch_start") (V "t")) (V "seq_base");
                SET (IDX (ARR (V "kh") "batch_pos")   (V "t")) (ARR (V "kh") "seq_len");
                SET (IDX (ARR (V "kh") "seq") (PINC (ARR (V "kh") "seq_len"))) (V "cur") ] ];
        IF1 (LAND (EQ (V "ith") (ZI 0)) (LAND (GT (V "n_tokens") (ZI 0)) (ARR (V "dst") "data")))
          [ SET (IDX (CAST p_u16 (ARR (V "dst") "data")) (ZI 0)) (ZI 0) ]
      ];
    FN CT_Void "ptlf_graph_native_radix_attn_op"
      [(p_ten, "dst"); (cp_ten, "shape"); (cp_ten, "q_rope"); (cp_ten, "kv_sync"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ VUSE "shape"; VUSE "kv_sync";
        CDECL (CP ty_layer) "ly" (CAST (CP ty_layer) (V "userdata"));
        CDECL CT_Int "n_head" (ARR (V "ly") "n_head");
        CDECL CT_Int "kv_group" (DIV (V "n_head") (ARR (V "ly") "n_head_kv"));
        CDECL CT_Int "hd" (ARR (V "ly") "head_dim");
        CDECL CT_I64 "q_dim" (IDX (ARR (V "q_rope") "ne") (ZI 0));
        CDECL CT_I64 "n_tokens" (IDX (ARR (V "q_rope") "ne") (ZI 1));
        CS_IfDef "defined(PTLF_HAVE_CUDA)"
          [ IF1 (LAND (GT (V "n_tokens") (ZI 0)) (LAND (LE (V "hd") (ZI 256)) (CALL "ptlf_cuda_enabled" [])))
              [ IF1 (GT (V "ith") (ZI 0)) [RETV];
                CDECL CT_Int "nhkv_c" (ARR (V "ly") "n_head_kv");
                CDECL CT_Size "nkv_c" (ARR (ADR (IDX (ARR (V "ly") "kv_heads_p16") (ZI 0))) "seq_len");
                IF1 (GT (V "nkv_c") (ZI 0))
                  [ CDECL CT_Size "kv_dim_c" (MUL (CAST CT_Size (V "nhkv_c")) (CAST CT_Size (V "hd")));
                    DECL p_u16 "k_cu" (CAST p_u16 (CALL "malloc" [MUL (MUL (V "nkv_c") (V "kv_dim_c")) (SZ CT_U16)]));
                    DECL p_u16 "v_cu" (CAST p_u16 (CALL "malloc" [MUL (MUL (V "nkv_c") (V "kv_dim_c")) (SZ CT_U16)]));
                    DECL (P CT_U32) "cs_cu" (CAST (P CT_U32) (CALL "malloc" [MUL (CAST CT_Size (V "n_tokens")) (SZ CT_U32)]));
                    DECL (P CT_U32) "cl_cu" (CAST (P CT_U32) (CALL "malloc" [MUL (CAST CT_Size (V "n_tokens")) (SZ CT_U32)]));
                    IF1 (LAND (V "k_cu") (LAND (V "v_cu") (LAND (V "cs_cu") (V "cl_cu"))))
                      [ FOR_INC CT_Int "kh_i" (ZI 0) (V "nhkv_c")
                          [ CDECL (CP ty_rp16h) "kh_c" (ADR (IDX (ARR (V "ly") "kv_heads_p16") (V "kh_i")));
                            FOR_INC CT_Size "ci" (ZI 0) (V "nkv_c")
                              [ DECL p_u16 "dk" (ADD (ADD (V "k_cu") (MUL (V "ci") (V "kv_dim_c"))) (MUL (CAST CT_Size (V "kh_i")) (CAST CT_Size (V "hd"))));
                                DECL p_u16 "dv" (ADD (ADD (V "v_cu") (MUL (V "ci") (V "kv_dim_c"))) (MUL (CAST CT_Size (V "kh_i")) (CAST CT_Size (V "hd"))));
                                EX (CALL "memcpy" [V "dk"; ARR (IDX (ARR (V "kh_c") "seq") (V "ci")) "k"; MUL (CAST CT_Size (V "hd")) (SZ CT_U16)]);
                                EX (CALL "memcpy" [V "dv"; ARR (IDX (ARR (V "kh_c") "seq") (V "ci")) "v"; MUL (CAST CT_Size (V "hd")) (SZ CT_U16)]) ] ];
                        CDECL (CP ty_rp16h) "kh0_c" (ADR (IDX (ARR (V "ly") "kv_heads_p16") (ZI 0)));
                        FOR_INC CT_I64 "tc" (ZI 0) (V "n_tokens")
                          [ CDECL CT_Size "cs0" (IDX (ARR (V "kh0_c") "batch_start") (V "tc"));
                            CDECL CT_Size "ce0" (IDX (ARR (V "kh0_c") "batch_pos") (V "tc"));
                            SET (IDX (V "cs_cu") (V "tc")) (CAST CT_U32 (V "cs0"));
                            SET (IDX (V "cl_cu") (V "tc")) (CAST CT_U32 (TERN (GE (V "ce0") (V "cs0")) (ADD (SUB (V "ce0") (V "cs0")) (ZI 1)) (ZI 1))) ];
                        DECL CT_Int "fa_ok" (CALL "ptlf_cuda_flash_attn_run"
                          [ CAST p_u16 (ARR (V "dst") "data"); CAST cp_u16 (ARR (V "q_rope") "data");
                            V "k_cu"; V "v_cu"; V "cs_cu"; V "cl_cu"; ARR (V "ly") "attn_sinks"; ARR (V "ly") "attn_scale";
                            CAST CT_U32 (V "n_tokens"); CAST CT_U32 (V "nkv_c"); CAST CT_U32 (V "n_head"); CAST CT_U32 (V "nhkv_c"); CAST CT_U32 (V "hd") ]);
                        EX (CALL "free" [V "k_cu"]);
                        EX (CALL "free" [V "v_cu"]);
                        EX (CALL "free" [V "cs_cu"]);
                        EX (CALL "free" [V "cl_cu"]);
                        IF1 (V "fa_ok") [RETV] ] ] ] ] [];
        CDECL CT_I64 "total" (MUL (V "n_tokens") (V "n_head"));
        CDECL CT_I64 "j0" (DIV (MUL (V "total") (V "ith")) (V "nth"));
        CDECL CT_I64 "j1" (DIV (MUL (V "total") (ADD (V "ith") (ZI 1))) (V "nth"));
        FOR_INC CT_I64 "j" (V "j0") (V "j1")
          [ CDECL CT_I64 "t" (DIV (V "j") (V "n_head"));
            CDECL CT_Int "h" (CAST CT_Int (MOD (V "j") (V "n_head")));
            CDECL CT_Int "kh_idx" (DIV (V "h") (V "kv_group"));
            CDECL (CP ty_rp16h) "kh" (ADR (IDX (ARR (V "ly") "kv_heads_p16") (V "kh_idx")));
            CDECL CT_Size "c_start" (IDX (ARR (V "kh") "batch_start") (V "t"));
            CDECL CT_Size "c_end"   (IDX (ARR (V "kh") "batch_pos") (V "t"));
            CDECL CT_Size "n_ctx"   (TERN (GE (V "c_end") (V "c_start")) (ADD (SUB (V "c_end") (V "c_start")) (ZI 1)) (ZI 1));
            CDECL cp_u16 "qt_h" (ADD (ADD (CAST cp_u16 (ARR (V "q_rope") "data")) (MUL (CAST CT_Size (V "t")) (V "q_dim"))) (MUL (V "h") (V "hd")));
            DECL p_u16 "scores" (CAST p_u16 (CALL "malloc" [MUL (V "n_ctx") (SZ CT_U16)]));
            DECL p_u16 "probs"  (CAST p_u16 (CALL "malloc" [MUL (V "n_ctx") (SZ CT_U16)]));
            FOR_INC CT_Size "c" (ZI 0) (V "n_ctx")
              [ SET (IDX (V "scores") (V "c"))
                    (CALL "p16_mul" [ARR (V "ly") "attn_scale"; CALL "ptlf_p16_dot_vec" [V "qt_h"; ARR (IDX (ARR (V "kh") "seq") (ADD (V "c_start") (V "c"))) "k"; CAST CT_Size (V "hd")]]) ];
            IF2 (ARR (V "ly") "attn_sinks")
              [ EX (CALL "ptlf_softmax_with_sink" [V "probs"; V "scores"; V "n_ctx"; IDX (ARR (V "ly") "attn_sinks") (V "h")]) ]
              [ EX (CALL "vk_softmax" [V "probs"; V "scores"; V "n_ctx"]) ];
            DECL p_u16 "out_h" (ADD (ADD (CAST p_u16 (ARR (V "dst") "data")) (MUL (CAST CT_Size (V "t")) (V "q_dim"))) (MUL (V "h") (V "hd")));
            DECL p_u16 "tmp_c" (CAST p_u16 (CALL "malloc" [MUL (V "n_ctx") (SZ CT_U16)]));
            FOR_INC CT_Int "i" (ZI 0) (V "hd")
              [ FOR_INC CT_Size "c" (ZI 0) (V "n_ctx")
                  [ SET (IDX (V "tmp_c") (V "c")) (CALL "p16_mul" [IDX (V "probs") (V "c"); IDX (ARR (IDX (ARR (V "kh") "seq") (ADD (V "c_start") (V "c"))) "v") (V "i")]) ];
                SET (IDX (V "out_h") (V "i")) (CALL "p16_sum_n" [V "tmp_c"; V "n_ctx"]) ];
            EX (CALL "free" [V "tmp_c"]);
            EX (CALL "free" [V "scores"]);
            EX (CALL "free" [V "probs"]) ]
      ];
    FN p_ten "ptlf_graph_native_radix_attn_with_sync"
      [(p_ctx, "ctx"); (P ty_layer, "ly"); (p_ten, "q_rope"); (p_ten, "k_rope"); (p_ten, "v"); (p_ten, "t_tokens"); (P p_ten, "out_kv_sync")]
      [ DECL p_ten "kv_sync" (CALL "ggml_map_custom3" [V "ctx"; V "k_rope"; V "v"; V "t_tokens"; V "ptlf_graph_native_kv_push_op"; V "GGML_N_TASKS_MAX"; V "ly"]);
        IF1 (V "out_kv_sync") [SET (DRF (V "out_kv_sync")) (V "kv_sync")];
        DECL p_ten "out_shape" (CALL "ggml_new_tensor_2d" [V "ctx"; V "GGML_TYPE_PTLF16"; IDX (ARR (V "q_rope") "ne") (ZI 0); IDX (ARR (V "q_rope") "ne") (ZI 1)]);
        RET (CALL "ggml_map_custom3" [V "ctx"; V "out_shape"; V "q_rope"; V "kv_sync"; V "ptlf_graph_native_radix_attn_op"; V "GGML_N_TASKS_MAX"; V "ly"])
      ];
    FN p_ten "ptlf_graph_native_radix_attn"
      [(p_ctx, "ctx"); (P ty_layer, "ly"); (p_ten, "q_rope"); (p_ten, "k_rope"); (p_ten, "v"); (p_ten, "t_tokens")]
      [ RET (CALL "ptlf_graph_native_radix_attn_with_sync" [V "ctx"; V "ly"; V "q_rope"; V "k_rope"; V "v"; V "t_tokens"; V "NULL"]) ];
    FN p_ten "ptlf_graph_native_radix_attn_shared"
      [(p_ctx, "ctx"); (P ty_layer, "ly"); (p_ten, "q_rope"); (p_ten, "kv_sync")]
      [ DECL p_ten "out_shape" (CALL "ggml_new_tensor_2d" [V "ctx"; V "GGML_TYPE_PTLF16"; IDX (ARR (V "q_rope") "ne") (ZI 0); IDX (ARR (V "q_rope") "ne") (ZI 1)]);
        RET (CALL "ggml_map_custom3" [V "ctx"; V "out_shape"; V "q_rope"; V "kv_sync"; V "ptlf_graph_native_radix_attn_op"; V "GGML_N_TASKS_MAX"; V "ly"]) ]
  ].

(* --------------------------------------------------------------------- *)
(* 12. AltUp, Laurel, PLE, and Dual-FFN MoE Ops                          *)
(* --------------------------------------------------------------------- *)

Definition ptlf_graph_altup_ast : list cdecl :=
  [ CD_Comment "Pure log-domain PTLF16 ops for AltUp, Laurel, PLE, and Dual-FFN MoE";
    FN CT_Void "ptlf_graph_scale_p16_op"
      [(p_ten, "dst"); (cp_ten, "x"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ CDECL CT_U16 "s" (CAST CT_U16 (CAST CT_UIntPtr (V "userdata")));
        CDECL CT_Size "n" (CAST CT_Size (CALL "ggml_nelements" [V "x"]));
        CDECL CT_Size "i0" (DIV (MUL (V "n") (CAST CT_Size (V "ith"))) (CAST CT_Size (V "nth")));
        CDECL CT_Size "i1" (DIV (MUL (V "n") (CAST CT_Size (ADD (V "ith") (ZI 1)))) (CAST CT_Size (V "nth")));
        CDECL cp_u16 "src" (CAST cp_u16 (ARR (V "x") "data"));
        DECL p_u16 "out" (CAST p_u16 (ARR (V "dst") "data"));
        FOR_INC CT_Size "i" (V "i0") (V "i1")
          [ SET (IDX (V "out") (V "i")) (CALL "p16_mul" [IDX (V "src") (V "i"); V "s"]) ]
      ];
    FN p_ten "ptlf_graph_scale_p16" [(p_ctx, "ctx"); (p_ten, "x"); (CT_U16, "s")]
      [ EX (CALL "ptlf_graph_check" [V "x"]);
        RET (CALL "ggml_map_custom1" [V "ctx"; V "x"; V "ptlf_graph_scale_p16_op"; V "GGML_N_TASKS_MAX"; CAST p_void (CAST CT_UIntPtr (V "s"))]) ];
    FN CT_Void "ptlf_graph_mul_row_p16_op"
      [(p_ten, "dst"); (cp_ten, "x"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ CDECL cp_u16 "vec" (CAST cp_u16 (V "userdata"));
        CDECL CT_Size "ne0" (CAST CT_Size (IDX (ARR (V "x") "ne") (ZI 0)));
        CDECL CT_Size "nrows" (CAST CT_Size (CALL "ggml_nrows" [V "x"]));
        CDECL CT_Size "r0" (DIV (MUL (V "nrows") (CAST CT_Size (V "ith"))) (CAST CT_Size (V "nth")));
        CDECL CT_Size "r1" (DIV (MUL (V "nrows") (CAST CT_Size (ADD (V "ith") (ZI 1)))) (CAST CT_Size (V "nth")));
        FOR_INC CT_Size "r" (V "r0") (V "r1")
          [ EX (CALL "ptlf_p16_mul_vec" [ADD (CAST p_u16 (ARR (V "dst") "data")) (MUL (V "r") (V "ne0")); ADD (CAST cp_u16 (ARR (V "x") "data")) (MUL (V "r") (V "ne0")); V "vec"; V "ne0"]) ]
      ];
    FN p_ten "ptlf_graph_mul_row_p16" [(p_ctx, "ctx"); (p_ten, "x"); (cp_u16, "vec")]
      [ EX (CALL "ptlf_graph_check" [V "x"]);
        IF1 (NOT (V "vec")) [RET (V "x")];
        RET (CALL "ggml_map_custom1" [V "ctx"; V "x"; V "ptlf_graph_mul_row_p16_op"; V "GGML_N_TASKS_MAX"; CAST p_void (CAST ty_intptr (V "vec"))]) ];
    FN CT_Void "ptlf_graph_tanh_p16_op"
      [(p_ten, "dst"); (cp_ten, "x"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ VUSE "userdata";
        CDECL CT_Size "n" (CAST CT_Size (CALL "ggml_nelements" [V "x"]));
        CDECL CT_Size "i0" (DIV (MUL (V "n") (CAST CT_Size (V "ith"))) (CAST CT_Size (V "nth")));
        CDECL CT_Size "i1" (DIV (MUL (V "n") (CAST CT_Size (ADD (V "ith") (ZI 1)))) (CAST CT_Size (V "nth")));
        CDECL cp_u16 "src" (CAST cp_u16 (ARR (V "x") "data"));
        DECL p_u16 "out" (CAST p_u16 (ARR (V "dst") "data"));
        FOR_INC CT_Size "i" (V "i0") (V "i1")
          [ SET (IDX (V "out") (V "i")) (CALL "p16_tanh" [IDX (V "src") (V "i")]) ]
      ];
    FN p_ten "ptlf_graph_tanh_p16" [(p_ctx, "ctx"); (p_ten, "x")]
      [ EX (CALL "ptlf_graph_check" [V "x"]);
        RET (CALL "ggml_map_custom1" [V "ctx"; V "x"; V "ptlf_graph_tanh_p16_op"; V "GGML_N_TASKS_MAX"; V "NULL"]) ];
    FN CT_Void "ptlf_graph_gelu_p16_op"
      [(p_ten, "dst"); (cp_ten, "x"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ VUSE "userdata";
        CDECL CT_Size "n" (CAST CT_Size (CALL "ggml_nelements" [V "x"]));
        CDECL CT_Size "i0" (DIV (MUL (V "n") (CAST CT_Size (V "ith"))) (CAST CT_Size (V "nth")));
        CDECL CT_Size "i1" (DIV (MUL (V "n") (CAST CT_Size (ADD (V "ith") (ZI 1)))) (CAST CT_Size (V "nth")));
        CDECL cp_u16 "src" (CAST cp_u16 (ARR (V "x") "data"));
        DECL p_u16 "out" (CAST p_u16 (ARR (V "dst") "data"));
        FOR_INC CT_Size "i" (V "i0") (V "i1")
          [ SET (IDX (V "out") (V "i")) (CALL "p16_gelu_tanh" [IDX (V "src") (V "i")]) ]
      ];
    FN p_ten "ptlf_graph_gelu_p16" [(p_ctx, "ctx"); (p_ten, "x")]
      [ EX (CALL "ptlf_graph_check" [V "x"]);
        RET (CALL "ggml_map_custom1" [V "ctx"; V "x"; V "ptlf_graph_gelu_p16_op"; V "GGML_N_TASKS_MAX"; V "NULL"]) ];
    FN CT_Void "ptlf_graph_add_one_p16_op"
      [(p_ten, "dst"); (cp_ten, "x"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ VUSE "userdata";
        CDECL CT_Size "n" (CAST CT_Size (CALL "ggml_nelements" [V "x"]));
        CDECL CT_Size "i0" (DIV (MUL (V "n") (CAST CT_Size (V "ith"))) (CAST CT_Size (V "nth")));
        CDECL CT_Size "i1" (DIV (MUL (V "n") (CAST CT_Size (ADD (V "ith") (ZI 1)))) (CAST CT_Size (V "nth")));
        CDECL cp_u16 "src" (CAST cp_u16 (ARR (V "x") "data"));
        DECL p_u16 "out" (CAST p_u16 (ARR (V "dst") "data"));
        FOR_INC CT_Size "i" (V "i0") (V "i1")
          [ SET (IDX (V "out") (V "i")) (CALL "p16_add" [IDX (V "src") (V "i"); V "PTLF_ONE16"]) ]
      ];
    FN p_ten "ptlf_graph_add_one_p16" [(p_ctx, "ctx"); (p_ten, "x")]
      [ EX (CALL "ptlf_graph_check" [V "x"]);
        RET (CALL "ggml_map_custom1" [V "ctx"; V "x"; V "ptlf_graph_add_one_p16_op"; V "GGML_N_TASKS_MAX"; V "NULL"]) ];
    FN CT_Void "ptlf_graph_add_scale_inv_sqrt2_op"
      [(p_ten, "dst"); (cp_ten, "a"); (cp_ten, "b"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ VUSE "userdata";
        CDECL CT_U16 "inv_sq2" (CALL "p16_rsqrt" [CALL "p16_of_pos_int" [ZI 2]]);
        CDECL CT_Size "n" (CAST CT_Size (CALL "ggml_nelements" [V "a"]));
        CDECL CT_Size "i0" (DIV (MUL (V "n") (CAST CT_Size (V "ith"))) (CAST CT_Size (V "nth")));
        CDECL CT_Size "i1" (DIV (MUL (V "n") (CAST CT_Size (ADD (V "ith") (ZI 1)))) (CAST CT_Size (V "nth")));
        CDECL cp_u16 "pa" (CAST cp_u16 (ARR (V "a") "data"));
        CDECL cp_u16 "pb" (CAST cp_u16 (ARR (V "b") "data"));
        DECL p_u16 "pd" (CAST p_u16 (ARR (V "dst") "data"));
        FOR_INC CT_Size "i" (V "i0") (V "i1")
          [ SET (IDX (V "pd") (V "i")) (CALL "p16_mul" [CALL "p16_add" [IDX (V "pa") (V "i"); IDX (V "pb") (V "i")]; V "inv_sq2"]) ]
      ];
    FN p_ten "ptlf_graph_add_scale_inv_sqrt2" [(p_ctx, "ctx"); (p_ten, "a"); (p_ten, "b")]
      [ EX (CALL "ptlf_graph_check" [V "a"]);
        EX (CALL "ptlf_graph_check" [V "b"]);
        RET (CALL "ggml_map_custom2" [V "ctx"; V "a"; V "b"; V "ptlf_graph_add_scale_inv_sqrt2_op"; V "GGML_N_TASKS_MAX"; V "NULL"]) ];
    FN CT_Void "ptlf_graph_ple_combine_op"
      [(p_ten, "dst"); (cp_ten, "shape"); (cp_ten, "proj"); (cp_ten, "t_tokens"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ VUSE "shape";
        CDECL (CP ty_model) "pm" (CAST (CP ty_model) (V "userdata"));
        CDECL CT_Size "d_ple" (CAST CT_Size (ARR (V "pm") "n_embd_per_layer"));
        CDECL CT_Size "n_lay" (CAST CT_Size (ARR (V "pm") "n_layer"));
        CDECL CT_Size "n_tok" (CAST CT_Size (IDX (ARR (V "t_tokens") "ne") (ZI 0)));
        CDECL CT_Size "total" (MUL (V "n_lay") (V "n_tok"));
        CDECL CT_Size "j0" (DIV (MUL (V "total") (CAST CT_Size (V "ith"))) (CAST CT_Size (V "nth")));
        CDECL CT_Size "j1" (DIV (MUL (V "total") (CAST CT_Size (ADD (V "ith") (ZI 1)))) (CAST CT_Size (V "nth")));
        CDECL cp_i32 "toks" (CAST cp_i32 (ARR (V "t_tokens") "data"));
        CDECL CT_U16 "tok_sc"  (CALL "p16_sqrt"  [CALL "p16_of_pos_int" [CAST CT_I32 (V "d_ple")]]);
        CDECL CT_U16 "proj_sc" (CALL "p16_rsqrt" [CALL "p16_of_pos_int" [CAST CT_I32 (ARR (V "pm") "n_embd")]]);
        CDECL CT_U16 "inv_sq2" (CALL "p16_rsqrt" [CALL "p16_of_pos_int" [ZI 2]]);
        CDECL CT_U16 "d_p16"   (CALL "p16_of_pos_int" [CAST CT_I32 (V "d_ple")]);
        DECL p_u16 "tmp" (CAST p_u16 (CALL "malloc" [MUL (V "d_ple") (SZ CT_U16)]));
        DECL p_u16 "sq"  (CAST p_u16 (CALL "malloc" [MUL (V "d_ple") (SZ CT_U16)]));
        FOR_INC CT_Size "j" (V "j0") (V "j1")
          [ CDECL CT_Size "l" (DIV (V "j") (V "n_tok"));
            CDECL CT_Size "t" (MOD (V "j") (V "n_tok"));
            CDECL cp_u16 "p_src" (ADD (CAST cp_u16 (ARR (V "proj") "data")) (MUL (ADD (MUL (V "t") (V "n_lay")) (V "l")) (V "d_ple")));
            FOR_INC CT_Size "c" (ZI 0) (V "d_ple") [SET (IDX (V "tmp") (V "c")) (CALL "p16_mul" [IDX (V "p_src") (V "c"); V "proj_sc"])];
            EX (CALL "ptlf_p16_mul_vec" [V "sq"; V "tmp"; V "tmp"; V "d_ple"]);
            DECL CT_U16 "mean_sq" (CALL "p16_div" [CALL "p16_sum_n" [V "sq"; V "d_ple"]; V "d_p16"]);
            DECL CT_U16 "irms" (CALL "p16_rsqrt" [CALL "p16_add" [V "mean_sq"; ARR (V "pm") "eps_p16"]]);
            FOR_INC CT_Size "c" (ZI 0) (V "d_ple") [SET (IDX (V "tmp") (V "c")) (CALL "p16_mul" [IDX (V "tmp") (V "c"); V "irms"])];
            IF1 (ARR (V "pm") "per_layer_proj_norm") [EX (CALL "ptlf_p16_mul_vec" [V "tmp"; V "tmp"; ARR (V "pm") "per_layer_proj_norm"; V "d_ple"])];
            CDECL cp_u16 "e_src" (ADD (ARR (V "pm") "per_layer_tok_embd") (MUL (ADD (MUL (CAST CT_Size (IDX (V "toks") (V "t"))) (V "n_lay")) (V "l")) (V "d_ple")));
            DECL p_u16 "out" (ADD (CAST p_u16 (ARR (V "dst") "data")) (MUL (ADD (MUL (V "l") (V "n_tok")) (V "t")) (V "d_ple")));
            FOR_INC CT_Size "c" (ZI 0) (V "d_ple")
              [ SET (IDX (V "out") (V "c")) (CALL "p16_mul" [CALL "p16_add" [IDX (V "tmp") (V "c"); CALL "p16_mul" [IDX (V "e_src") (V "c"); V "tok_sc"]]; V "inv_sq2"]) ] ];
        EX (CALL "free" [V "sq"]);
        EX (CALL "free" [V "tmp"])
      ];
    FN p_ten "ptlf_graph_ple_precompute" [(p_ctx, "ctx"); (P ty_model, "pm"); (p_ten, "x0"); (p_ten, "t_tokens")]
      [ DECL p_ten "proj"  (CALL "ptlf_graph_native_gemm" [V "ctx"; ADR (ARR (V "pm") "per_layer_model_proj_raw"); V "x0"]);
        DECL p_ten "shape" (CALL "ggml_new_tensor_2d" [V "ctx"; V "GGML_TYPE_PTLF16"; ARR (V "pm") "n_embd_per_layer"; MUL (IDX (ARR (V "t_tokens") "ne") (ZI 0)) (ARR (V "pm") "n_layer")]);
        RET (CALL "ggml_map_custom3" [V "ctx"; V "shape"; V "proj"; V "t_tokens"; V "ptlf_graph_ple_combine_op"; V "GGML_N_TASKS_MAX"; V "pm"]) ];
    FN CT_Void "ptlf_graph_altup_expand_op"
      [(p_ten, "dst"); (cp_ten, "shape"); (cp_ten, "x0"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ VUSE "shape";
        CDECL (CP ty_model) "pm" (CAST (CP ty_model) (V "userdata"));
        CDECL CT_Size "n_embd" (CAST CT_Size (ARR (V "pm") "n_embd"));
        CDECL CT_Size "n_tok"  (CAST CT_Size (IDX (ARR (V "x0") "ne") (ZI 1)));
        CDECL CT_Size "n_alt"  (CAST CT_Size (ARR (V "pm") "n_altup"));
        CDECL CT_Size "t0" (DIV (MUL (V "n_tok") (CAST CT_Size (V "ith"))) (CAST CT_Size (V "nth")));
        CDECL CT_Size "t1" (DIV (MUL (V "n_tok") (CAST CT_Size (ADD (V "ith") (ZI 1)))) (CAST CT_Size (V "nth")));
        DECL p_u16 "sq"  (CAST p_u16 (CALL "malloc" [MUL (V "n_embd") (SZ CT_U16)]));
        DECL p_u16 "tmp" (CAST p_u16 (CALL "malloc" [MUL (V "n_embd") (SZ CT_U16)]));
        FOR_INC CT_Size "t" (V "t0") (V "t1")
          [ CDECL cp_u16 "xt" (ADD (CAST cp_u16 (ARR (V "x0") "data")) (MUL (V "t") (V "n_embd")));
            DECL p_u16 "dst0" (ADD (CAST p_u16 (ARR (V "dst") "data")) (MUL (V "t") (V "n_embd")));
            EX (CALL "memcpy" [V "dst0"; V "xt"; MUL (V "n_embd") (SZ CT_U16)]);
            EX (CALL "ptlf_p16_mul_vec" [V "sq"; V "xt"; V "xt"; V "n_embd"]);
            DECL CT_U16 "target_mag" (CALL "p16_sqrt" [CALL "p16_sum_n" [V "sq"; V "n_embd"]]);
            FOR_INC CT_Size "s" (ZI 1) (V "n_alt")
              [ CDECL cp_u16 "W" (ADD (FLD (ARR (V "pm") "altup_proj_raw") "data") (MUL (MUL (SUB (V "s") (ZI 1)) (V "n_embd")) (V "n_embd")));
                FOR_INC CT_Size "r" (ZI 0) (V "n_embd") [SET (IDX (V "tmp") (V "r")) (CALL "ptlf_p16_dot_vec" [ADD (V "W") (MUL (V "r") (V "n_embd")); V "xt"; V "n_embd"])];
                EX (CALL "ptlf_p16_mul_vec" [V "sq"; V "tmp"; V "tmp"; V "n_embd"]);
                DECL CT_U16 "new_mag" (CALL "p16_sqrt" [CALL "p16_sum_n" [V "sq"; V "n_embd"]]);
                DECL CT_U16 "sc" (TERN (NE (CALL "p16_code_r" [V "new_mag"]) (ZI 0)) (CALL "p16_div" [V "target_mag"; V "new_mag"]) (V "PTLF_ONE16"));
                DECL p_u16 "dst_s" (ADD (CAST p_u16 (ARR (V "dst") "data")) (MUL (ADD (MUL (V "s") (V "n_tok")) (V "t")) (V "n_embd")));
                FOR_INC CT_Size "c" (ZI 0) (V "n_embd") [SET (IDX (V "dst_s") (V "c")) (CALL "p16_mul" [IDX (V "tmp") (V "c"); V "sc"])] ] ];
        EX (CALL "free" [V "tmp"]);
        EX (CALL "free" [V "sq"])
      ];
    FN p_ten "ptlf_graph_altup_expand" [(p_ctx, "ctx"); (P ty_model, "pm"); (p_ten, "x0")]
      [ DECL p_ten "shape" (CALL "ggml_new_tensor_2d" [V "ctx"; V "GGML_TYPE_PTLF16"; ARR (V "pm") "n_embd"; MUL (IDX (ARR (V "x0") "ne") (ZI 1)) (ARR (V "pm") "n_altup")]);
        RET (CALL "ggml_map_custom2" [V "ctx"; V "shape"; V "x0"; V "ptlf_graph_altup_expand_op"; V "GGML_N_TASKS_MAX"; V "pm"]) ];
    FN CT_Void "ptlf_graph_altup_predict_mix_op"
      [(p_ten, "dst"); (cp_ten, "streams"); (cp_ten, "all_coefs"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ CDECL (CP ty_model) "pm" (CAST (CP ty_model) (V "userdata"));
        CDECL CT_Size "n_embd" (CAST CT_Size (ARR (V "pm") "n_embd"));
        CDECL CT_Size "n_alt"  (CAST CT_Size (ARR (V "pm") "n_altup"));
        CDECL CT_Size "n_tok"  (CAST CT_Size (IDX (ARR (V "all_coefs") "ne") (ZI 1)));
        CDECL CT_Size "total"  (MUL (V "n_alt") (V "n_tok"));
        CDECL CT_Size "j0" (DIV (MUL (V "total") (CAST CT_Size (V "ith"))) (CAST CT_Size (V "nth")));
        CDECL CT_Size "j1" (DIV (MUL (V "total") (CAST CT_Size (ADD (V "ith") (ZI 1)))) (CAST CT_Size (V "nth")));
        CDECL cp_u16 "src" (CAST cp_u16 (ARR (V "streams") "data"));
        CDECL cp_u16 "cf"  (CAST cp_u16 (ARR (V "all_coefs") "data"));
        DECL p_u16 "out" (CAST p_u16 (ARR (V "dst") "data"));
        FOR_INC CT_Size "idx" (V "j0") (V "j1")
          [ CDECL CT_Size "s" (DIV (V "idx") (V "n_tok"));
            CDECL CT_Size "t" (MOD (V "idx") (V "n_tok"));
            CDECL cp_u16 "cf_row" (ADD (V "cf") (MUL (ADD (MUL (V "t") (V "n_alt")) (V "s")) (V "n_alt")));
            DECL p_u16 "out_row" (ADD (V "out") (MUL (ADD (MUL (V "s") (V "n_tok")) (V "t")) (V "n_embd")));
            FOR_INC CT_Size "c" (ZI 0) (V "n_embd")
              [ DECL CT_U16 "acc" (ZI 0);
                FOR_INC CT_Size "j" (ZI 0) (V "n_alt")
                  [ SET (V "acc") (CALL "p16_add" [V "acc"; CALL "p16_mul" [IDX (V "cf_row") (V "j"); IDX (V "src") (ADD (MUL (ADD (MUL (V "j") (V "n_tok")) (V "t")) (V "n_embd")) (V "c"))]]) ];
                SET (IDX (V "out_row") (V "c")) (CALL "p16_add" [IDX (V "src") (ADD (MUL (ADD (MUL (V "s") (V "n_tok")) (V "t")) (V "n_embd")) (V "c")); V "acc"]) ] ]
      ];
    FN p_ten "ptlf_graph_altup_router_modalities" [(p_ctx, "ctx"); (P ty_model, "pm"); (P ty_layer, "ly"); (p_ten, "x")]
      [ SET (FLD (ARR (V "ly") "altup_router_norm_args") "n_cols") (CAST CT_Size (ARR (V "pm") "n_embd"));
        SET (FLD (ARR (V "ly") "altup_router_norm_args") "eps")    (ARR (V "pm") "eps_p16");
        SET (FLD (ARR (V "ly") "altup_router_norm_args") "gamma")  (ARR (V "ly") "altup_router_norm");
        DECL p_ten "r_in" (CALL "ptlf_graph_rmsnorm_p16" [V "ctx"; V "x"; ADR (ARR (V "ly") "altup_router_norm_args")]);
        SET (V "r_in") (CALL "ptlf_graph_scale_p16" [V "ctx"; V "r_in"; CALL "p16_div" [V "PTLF_ONE16"; CALL "p16_of_pos_int" [CAST CT_I32 (ARR (V "pm") "n_embd")]]]);
        RET (CALL "ptlf_graph_tanh_p16" [V "ctx"; CALL "ptlf_graph_native_gemm" [V "ctx"; ADR (ARR (V "ly") "altup_router_raw"); V "r_in"]])
      ];
    FN p_ten "ptlf_graph_altup_predict" [(p_ctx, "ctx"); (P ty_model, "pm"); (P ty_layer, "ly"); (p_ten, "streams"); (CT_I32, "n_tok")]
      [ DECL p_ten "act" (CALL "ggml_view_2d" [V "ctx"; V "streams"; ARR (V "pm") "n_embd"; V "n_tok"; IDX (ARR (V "streams") "nb") (ZI 1); MUL (MUL (CAST CT_Size (ARR (V "pm") "i_altup_act")) (CAST CT_Size (V "n_tok"))) (IDX (ARR (V "streams") "nb") (ZI 1))]);
        DECL p_ten "mod" (CALL "ptlf_graph_altup_router_modalities" [V "ctx"; V "pm"; V "ly"; V "act"]);
        DECL p_ten "coefs" (CALL "ptlf_graph_native_gemm" [V "ctx"; ADR (ARR (V "ly") "altup_predict_coef_raw"); V "mod"]);
        RET (CALL "ggml_map_custom2" [V "ctx"; V "streams"; V "coefs"; V "ptlf_graph_altup_predict_mix_op"; V "GGML_N_TASKS_MAX"; V "pm"])
      ];
    FN CT_Void "ptlf_graph_altup_correct_mix_op"
      [(p_ten, "dst"); (cp_ten, "preds"); (cp_ten, "activated"); (cp_ten, "all_coefs"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ CDECL (CP ty_model) "pm" (CAST (CP ty_model) (V "userdata"));
        CDECL CT_Size "n_embd" (CAST CT_Size (ARR (V "pm") "n_embd"));
        CDECL CT_Size "n_alt"  (CAST CT_Size (ARR (V "pm") "n_altup"));
        CDECL CT_Size "i_act"  (CAST CT_Size (ARR (V "pm") "i_altup_act"));
        CDECL CT_Size "n_tok"  (CAST CT_Size (IDX (ARR (V "activated") "ne") (ZI 1)));
        CDECL CT_Size "total"  (MUL (V "n_alt") (V "n_tok"));
        CDECL CT_Size "j0" (DIV (MUL (V "total") (CAST CT_Size (V "ith"))) (CAST CT_Size (V "nth")));
        CDECL CT_Size "j1" (DIV (MUL (V "total") (CAST CT_Size (ADD (V "ith") (ZI 1)))) (CAST CT_Size (V "nth")));
        CDECL cp_u16 "pr" (CAST cp_u16 (ARR (V "preds") "data"));
        CDECL cp_u16 "ac" (CAST cp_u16 (ARR (V "activated") "data"));
        CDECL cp_u16 "cf" (CAST cp_u16 (ARR (V "all_coefs") "data"));
        DECL p_u16 "out" (CAST p_u16 (ARR (V "dst") "data"));
        FOR_INC CT_Size "idx" (V "j0") (V "j1")
          [ CDECL CT_Size "s" (DIV (V "idx") (V "n_tok"));
            CDECL CT_Size "t" (MOD (V "idx") (V "n_tok"));
            CDECL CT_U16 "coef" (IDX (V "cf") (ADD (MUL (V "t") (V "n_alt")) (V "s")));
            CDECL cp_u16 "pr_act" (ADD (V "pr") (MUL (ADD (MUL (V "i_act") (V "n_tok")) (V "t")) (V "n_embd")));
            CDECL cp_u16 "pr_s"   (ADD (V "pr") (MUL (ADD (MUL (V "s") (V "n_tok")) (V "t")) (V "n_embd")));
            CDECL cp_u16 "ac_t"   (ADD (V "ac") (MUL (V "t") (V "n_embd")));
            DECL p_u16 "out_s" (ADD (V "out") (MUL (ADD (MUL (V "s") (V "n_tok")) (V "t")) (V "n_embd")));
            FOR_INC CT_Size "c" (ZI 0) (V "n_embd")
              [ DECL CT_U16 "innov" (CALL "p16_sub" [IDX (V "ac_t") (V "c"); IDX (V "pr_act") (V "c")]);
                SET (IDX (V "out_s") (V "c")) (CALL "p16_add" [IDX (V "pr_s") (V "c"); CALL "p16_mul" [V "innov"; V "coef"]]) ] ]
      ];
    FN p_ten "ptlf_graph_altup_correct" [(p_ctx, "ctx"); (P ty_model, "pm"); (P ty_layer, "ly"); (p_ten, "preds"); (p_ten, "activated")]
      [ DECL p_ten "mod" (CALL "ptlf_graph_altup_router_modalities" [V "ctx"; V "pm"; V "ly"; V "activated"]);
        DECL p_ten "coefs" (CALL "ptlf_graph_add_one_p16" [V "ctx"; CALL "ptlf_graph_native_gemm" [V "ctx"; ADR (ARR (V "ly") "altup_correct_coef_raw"); V "mod"]]);
        RET (CALL "ggml_map_custom3" [V "ctx"; V "preds"; V "activated"; V "coefs"; V "ptlf_graph_altup_correct_mix_op"; V "GGML_N_TASKS_MAX"; V "pm"])
      ];
    FN CT_Void "ptlf_graph_altup_ple_add_op"
      [(p_ten, "dst"); (cp_ten, "corrected"); (cp_ten, "ple_out"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ CDECL (CP ty_model) "pm" (CAST (CP ty_model) (V "userdata"));
        CDECL CT_Size "n_embd" (CAST CT_Size (ARR (V "pm") "n_embd"));
        CDECL CT_Size "n_alt"  (CAST CT_Size (ARR (V "pm") "n_altup"));
        CDECL CT_Size "n_tok"  (CAST CT_Size (IDX (ARR (V "ple_out") "ne") (ZI 1)));
        CDECL CT_Size "total"  (MUL (V "n_alt") (V "n_tok"));
        CDECL CT_Size "j0" (DIV (MUL (V "total") (CAST CT_Size (V "ith"))) (CAST CT_Size (V "nth")));
        CDECL CT_Size "j1" (DIV (MUL (V "total") (CAST CT_Size (ADD (V "ith") (ZI 1)))) (CAST CT_Size (V "nth")));
        CDECL cp_u16 "src" (CAST cp_u16 (ARR (V "corrected") "data"));
        CDECL cp_u16 "ple" (CAST cp_u16 (ARR (V "ple_out") "data"));
        DECL p_u16 "out" (CAST p_u16 (ARR (V "dst") "data"));
        FOR_INC CT_Size "idx" (V "j0") (V "j1")
          [ CDECL CT_Size "s" (DIV (V "idx") (V "n_tok"));
            CDECL CT_Size "t" (MOD (V "idx") (V "n_tok"));
            CDECL cp_u16 "src_s" (ADD (V "src") (MUL (ADD (MUL (V "s") (V "n_tok")) (V "t")) (V "n_embd")));
            DECL p_u16 "out_s" (ADD (V "out") (MUL (ADD (MUL (V "s") (V "n_tok")) (V "t")) (V "n_embd")));
            IF2 (EQ (V "s") (ZI 0))
              [ EX (CALL "memcpy" [V "out_s"; V "src_s"; MUL (V "n_embd") (SZ CT_U16)]) ]
              [ EX (CALL "ptlf_p16_add_vec" [V "out_s"; V "src_s"; ADD (V "ple") (MUL (V "t") (V "n_embd")); V "n_embd"]) ] ]
      ];
    FN p_ten "ptlf_graph_altup_ple_add" [(p_ctx, "ctx"); (P ty_model, "pm"); (p_ten, "corrected"); (p_ten, "ple_out")]
      [ RET (CALL "ggml_map_custom2" [V "ctx"; V "corrected"; V "ple_out"; V "ptlf_graph_altup_ple_add_op"; V "GGML_N_TASKS_MAX"; V "pm"]) ];
    FN CT_Void "ptlf_graph_altup_unembed_op"
      [(p_ten, "dst"); (cp_ten, "shape"); (cp_ten, "streams"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ VUSE "shape";
        CDECL (CP ty_model) "pm" (CAST (CP ty_model) (V "userdata"));
        CDECL CT_Size "n_embd" (CAST CT_Size (ARR (V "pm") "n_embd"));
        CDECL CT_Size "n_alt"  (CAST CT_Size (ARR (V "pm") "n_altup"));
        CDECL CT_Size "i_act"  (CAST CT_Size (ARR (V "pm") "i_altup_act"));
        CDECL CT_Size "n_tok"  (CAST CT_Size (IDX (ARR (V "dst") "ne") (ZI 1)));
        CDECL CT_Size "t0" (DIV (MUL (V "n_tok") (CAST CT_Size (V "ith"))) (CAST CT_Size (V "nth")));
        CDECL CT_Size "t1" (DIV (MUL (V "n_tok") (CAST CT_Size (ADD (V "ith") (ZI 1)))) (CAST CT_Size (V "nth")));
        CDECL CT_U16 "inv_n" (CALL "p16_div" [V "PTLF_ONE16"; CALL "p16_of_pos_int" [CAST CT_I32 (V "n_alt")]]);
        DECL p_u16 "sq"  (CAST p_u16 (CALL "malloc" [MUL (V "n_embd") (SZ CT_U16)]));
        DECL p_u16 "tmp" (CAST p_u16 (CALL "malloc" [MUL (V "n_embd") (SZ CT_U16)]));
        DECL p_u16 "acc" (CAST p_u16 (CALL "malloc" [MUL (V "n_embd") (SZ CT_U16)]));
        FOR_INC CT_Size "t" (V "t0") (V "t1")
          [ CDECL cp_u16 "act" (ADD (CAST cp_u16 (ARR (V "streams") "data")) (MUL (ADD (MUL (V "i_act") (V "n_tok")) (V "t")) (V "n_embd")));
            EX (CALL "ptlf_p16_mul_vec" [V "sq"; V "act"; V "act"; V "n_embd"]);
            DECL CT_U16 "target_mag" (CALL "p16_sqrt" [CALL "p16_sum_n" [V "sq"; V "n_embd"]]);
            CDECL cp_u16 "s0" (ADD (CAST cp_u16 (ARR (V "streams") "data")) (MUL (V "t") (V "n_embd")));
            EX (CALL "memcpy" [V "acc"; V "s0"; MUL (V "n_embd") (SZ CT_U16)]);
            FOR_INC CT_Size "s" (ZI 1) (V "n_alt")
              [ CDECL cp_u16 "st" (ADD (CAST cp_u16 (ARR (V "streams") "data")) (MUL (ADD (MUL (V "s") (V "n_tok")) (V "t")) (V "n_embd")));
                CDECL cp_u16 "W"  (ADD (FLD (ARR (V "pm") "altup_unembd_proj_raw") "data") (MUL (MUL (SUB (V "s") (ZI 1)) (V "n_embd")) (V "n_embd")));
                FOR_INC CT_Size "r" (ZI 0) (V "n_embd") [SET (IDX (V "tmp") (V "r")) (CALL "ptlf_p16_dot_vec" [ADD (V "W") (MUL (V "r") (V "n_embd")); V "st"; V "n_embd"])];
                EX (CALL "ptlf_p16_mul_vec" [V "sq"; V "tmp"; V "tmp"; V "n_embd"]);
                DECL CT_U16 "new_mag" (CALL "p16_sqrt" [CALL "p16_sum_n" [V "sq"; V "n_embd"]]);
                DECL CT_U16 "sc" (TERN (NE (CALL "p16_code_r" [V "new_mag"]) (ZI 0)) (CALL "p16_div" [V "target_mag"; V "new_mag"]) (V "PTLF_ONE16"));
                FOR_INC CT_Size "c" (ZI 0) (V "n_embd") [SET (IDX (V "acc") (V "c")) (CALL "p16_add" [IDX (V "acc") (V "c"); CALL "p16_mul" [IDX (V "tmp") (V "c"); V "sc"]])] ];
            DECL p_u16 "out_t" (ADD (CAST p_u16 (ARR (V "dst") "data")) (MUL (V "t") (V "n_embd")));
            FOR_INC CT_Size "c" (ZI 0) (V "n_embd") [SET (IDX (V "out_t") (V "c")) (CALL "p16_mul" [IDX (V "acc") (V "c"); V "inv_n"])] ];
        EX (CALL "free" [V "acc"]);
        EX (CALL "free" [V "tmp"]);
        EX (CALL "free" [V "sq"])
      ];
    FN p_ten "ptlf_graph_altup_unembed" [(p_ctx, "ctx"); (P ty_model, "pm"); (p_ten, "streams"); (CT_I32, "n_tok")]
      [ DECL p_ten "shape" (CALL "ggml_new_tensor_2d" [V "ctx"; V "GGML_TYPE_PTLF16"; ARR (V "pm") "n_embd"; V "n_tok"]);
        RET (CALL "ggml_map_custom2" [V "ctx"; V "shape"; V "streams"; V "ptlf_graph_altup_unembed_op"; V "GGML_N_TASKS_MAX"; V "pm"]) ];
    FN p_ten "ptlf_graph_laurel" [(p_ctx, "ctx"); (P ty_model, "pm"); (P ty_layer, "ly"); (p_ten, "x_norm")]
      [ DECL p_ten "h" (CALL "ptlf_graph_native_gemm" [V "ctx"; ADR (ARR (V "ly") "laurel_l_raw"); V "x_norm"]);
        SET (V "h") (CALL "ptlf_graph_native_gemm" [V "ctx"; ADR (ARR (V "ly") "laurel_r_raw"); V "h"]);
        IF1 (ARR (V "ly") "laurel_post_norm")
          [ SET (FLD (ARR (V "ly") "laurel_post_norm_args") "n_cols") (CAST CT_Size (ARR (V "pm") "n_embd"));
            SET (FLD (ARR (V "ly") "laurel_post_norm_args") "eps")    (ARR (V "pm") "eps_p16");
            SET (FLD (ARR (V "ly") "laurel_post_norm_args") "gamma")  (ARR (V "ly") "laurel_post_norm");
            SET (V "h") (CALL "ptlf_graph_rmsnorm_p16" [V "ctx"; V "h"; ADR (ARR (V "ly") "laurel_post_norm_args")]) ];
        RET (CALL "ptlf_graph_add" [V "ctx"; V "h"; V "x_norm"])
      ]
  ].

(* --------------------------------------------------------------------- *)
(* 13. Top-Level LLaMA/Qwen2/Qwen3/Gemma3n/Gemma4/MoE Graph Builders     *)
(* --------------------------------------------------------------------- *)

Local Definition set_rmsnorm (args_e n_cols_e eps_e : cexpr) (gamma_o : option cexpr) : list cstmt :=
  [ SET (FLD args_e "n_cols") (CAST CT_Size n_cols_e);
    SET (FLD args_e "eps") eps_e ]
  ++ match gamma_o with
     | Some g => [ SET (FLD args_e "gamma") g ]
     | None => []
     end.

Definition ptlf_graph_builders_ast : list cdecl :=
  [ CD_Comment "Fused single-pass Gate + Up + SwiGLU/GeGLU over shared x_m7 (ptlf_graph_ffn.v: ffn_glu_fused_eq)";
    FN CT_Void "ptlf_graph_ffn_glu_fused_op"
      [(p_ten, "dst"); (cp_ten, "shape"); (cp_ten, "x_m7"); (cp_ten, "s_rms_t"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ VUSE "shape";
        CDECL (CP ty_layer) "ly" (CAST (CP ty_layer) (V "userdata"));
        CDECL (CP ty_qt) "Wg" (ADR (ARR (V "ly") "w_gate"));
        CDECL (CP ty_qt) "Wu" (ADR (ARR (V "ly") "w_up"));
        CDECL CT_Int "use_geglu" (ARR (V "ly") "use_geglu");
        CDECL CT_I64 "n_rows" (CAST CT_I64 (ARR (V "Wg") "n_rows"));
        CDECL CT_I64 "n_tokens" (IDX (ARR (V "x_m7") "ne") (ZI 1));
        CDECL CT_Size "nb" (ARR (V "Wg") "n_blocks_per_row");
        CDECL CT_Size "nb_pow2" (TERN (ARR (V "Wg") "nb_pow2") (ARR (V "Wg") "nb_pow2") (CALL "ptlf_nb_pow2" [V "nb"; V "NULL"]));
        CDECL CT_Int "is_u4_g" (LAND (EQ (ARR (V "Wg") "wblks") (V "NULL")) (LAND (EQ (ARR (V "Wg") "qs_i8") (V "NULL")) (LOR (NE (ARR (V "Wg") "wblks4") (V "NULL")) (NE (ARR (V "Wg") "blocks4") (V "NULL")))));
        CDECL CT_Int "is_u4_u" (LAND (EQ (ARR (V "Wu") "wblks") (V "NULL")) (LAND (EQ (ARR (V "Wu") "qs_i8") (V "NULL")) (LOR (NE (ARR (V "Wu") "wblks4") (V "NULL")) (NE (ARR (V "Wu") "blocks4") (V "NULL")))));
        CDECL CT_Size "stride" (CALL "ptlf_m7_packed_stride" [ARR (V "Wg") "n_cols"]);
        CDECL cp_u16 "s_rms" (CAST cp_u16 (ARR (V "s_rms_t") "data"));
        CDECL cp_i32 "mant" (CALL "p16_mant_table" []);
        CDECL CT_U16 "had5_scale" (ZI 16470);
        CS_IfDef "defined(PTLF_HAVE_CUDA)"
          [ IF1 (LAND (LAND (NOT (V "is_u4_g")) (NOT (V "is_u4_u")))
                      (LAND (NE (ARR (V "Wg") "qs_i8") (V "NULL")) (LAND (NE (ARR (V "Wu") "qs_i8") (V "NULL")) (CALL "ptlf_cuda_enabled" []))))
              [ IF1 (GT (V "ith") (ZI 0)) [RETV];
                CDECL CT_Size "nt_sz" (CAST CT_Size (V "n_tokens"));
                CDECL CT_Size "nr_sz" (CAST CT_Size (V "n_rows"));
                DECL p_i8 "x_i8_cu" (CAST p_i8 (CALL "malloc" [MUL (MUL (V "nt_sz") (V "nb")) (ZI 32)]));
                DECL p_u16 "x_sc_cu" (CAST p_u16 (CALL "malloc" [MUL (MUL (V "nt_sz") (V "nb")) (SZ CT_U16)]));
                DECL p_u16 "g_cu" (CAST p_u16 (CALL "malloc" [MUL (MUL (V "nt_sz") (V "nr_sz")) (SZ CT_U16)]));
                DECL p_u16 "u_cu" (CAST p_u16 (CALL "malloc" [MUL (MUL (V "nt_sz") (V "nr_sz")) (SZ CT_U16)]));
                IF1 (LAND (V "x_i8_cu") (LAND (V "x_sc_cu") (LAND (V "g_cu") (V "u_cu"))))
                  [ FOR_INC CT_Size "tc" (ZI 0) (V "nt_sz")
                      [ CDECL cp_u8 "base_c" (ADD (CAST cp_u8 (ARR (V "x_m7") "data")) (MUL (V "tc") (V "stride")));
                        CDECL cp_u8 "xu_c" (CALL "ptlf_m7_tok_u8" [V "base_c"; V "nb"]);
                        CDECL cp_u16 "xs_c" (CALL "ptlf_m7_tok_scales" [V "base_c"; V "nb"]);
                        DECL p_i8 "di_c" (ADD (V "x_i8_cu") (MUL (MUL (V "tc") (V "nb")) (ZI 32)));
                        FOR_INC CT_Size "ic" (ZI 0) (MUL (V "nb") (ZI 32))
                          [ SET (IDX (V "di_c") (V "ic")) (CAST CT_I8 (BXOR (IDX (V "xu_c") (V "ic")) (ZU 128))) ];
                        EX (CALL "memcpy" [ADD (V "x_sc_cu") (MUL (V "tc") (V "nb")); V "xs_c"; MUL (V "nb") (SZ CT_U16)]) ];
                    DECL CT_Int "ok_g" (CALL "ptlf_cuda_m_gemm_run"
                      [ V "g_cu"; ARR (V "Wg") "qs_i8"; ARR (V "Wg") "scales"; ARR (V "Wg") "row_scales";
                        V "x_i8_cu"; V "x_sc_cu"; ARR (V "Wg") "s_T"; V "had5_scale";
                        CAST CT_U32 (V "n_rows"); CAST CT_U32 (V "n_tokens"); CAST CT_U32 (V "nb") ]);
                    DECL CT_Int "ok_u" (TERN (V "ok_g") (CALL "ptlf_cuda_m_gemm_run"
                      [ V "u_cu"; ARR (V "Wu") "qs_i8"; ARR (V "Wu") "scales"; ARR (V "Wu") "row_scales";
                        V "x_i8_cu"; V "x_sc_cu"; ARR (V "Wu") "s_T"; V "had5_scale";
                        CAST CT_U32 (V "n_rows"); CAST CT_U32 (V "n_tokens"); CAST CT_U32 (V "nb") ]) (ZI 0));
                    IF1 (LAND (V "ok_g") (V "ok_u"))
                      [ FOR_INC CT_Size "tc" (ZI 0) (V "nt_sz")
                          [ CDECL CT_U16 "sr_c" (TERN (V "s_rms") (IDX (V "s_rms") (V "tc")) (V "PTLF_ONE16"));
                            DECL p_u16 "drow_c" (ADD (CAST p_u16 (ARR (V "dst") "data")) (MUL (V "tc") (V "nr_sz")));
                            CDECL cp_u16 "grow_c" (ADD (V "g_cu") (MUL (V "tc") (V "nr_sz")));
                            CDECL cp_u16 "urow_c" (ADD (V "u_cu") (MUL (V "tc") (V "nr_sz")));
                            FOR_INC CT_Size "rc" (ZI 0) (V "nr_sz")
                              [ DECL CT_U16 "gv" (TERN (V "s_rms") (CALL "p16_mul" [V "sr_c"; IDX (V "grow_c") (V "rc")]) (IDX (V "grow_c") (V "rc")));
                                DECL CT_U16 "uv" (TERN (V "s_rms") (CALL "p16_mul" [V "sr_c"; IDX (V "urow_c") (V "rc")]) (IDX (V "urow_c") (V "rc")));
                                SET (IDX (V "drow_c") (V "rc")) (TERN (V "use_geglu") (CALL "p16_geglu" [V "gv"; V "uv"]) (CALL "p16_swiglu" [V "gv"; V "uv"])) ] ];
                        EX (CALL "free" [V "x_i8_cu"]); EX (CALL "free" [V "x_sc_cu"]);
                        EX (CALL "free" [V "g_cu"]);    EX (CALL "free" [V "u_cu"]);
                        RETV ] ];
                EX (CALL "free" [V "x_i8_cu"]); EX (CALL "free" [V "x_sc_cu"]);
                EX (CALL "free" [V "g_cu"]);    EX (CALL "free" [V "u_cu"]) ] ] [];
        CDECL CT_I64 "r0" (DIV (MUL (V "n_rows") (V "ith")) (V "nth"));
        CDECL CT_I64 "r1" (DIV (MUL (V "n_rows") (ADD (V "ith") (ZI 1))) (V "nth"));
        DECL CT_I64 "r" (V "r0");
        FOR_ CS_Skip (LE (ADD (V "r") (ZI 4)) (V "r1")) (SET_ADD (V "r") (ZI 4))
          [ DA CT_U16 "sg_eff4" [4%nat];
            DA CT_U16 "su_eff4" [4%nat];
            FOR_INC CT_Int "ri" (ZI 0) (ZI 4)
              [ CDECL CT_Size "rr" (CAST CT_Size (ADD (V "r") (V "ri")));
                SET (IDX (V "sg_eff4") (V "ri")) (CALL "p16_mul" [CALL "p16_mul" [ARR (V "Wg") "s_T"; IDX (ARR (V "Wg") "row_scales") (V "rr")]; V "had5_scale"]);
                SET (IDX (V "su_eff4") (V "ri")) (CALL "p16_mul" [CALL "p16_mul" [ARR (V "Wu") "s_T"; IDX (ARR (V "Wu") "row_scales") (V "rr")]; V "had5_scale"]) ];
            DECL CT_I64 "t" (ZI 0);
            FOR_ CS_Skip (LE (ADD (V "t") (ZI 4)) (V "n_tokens")) (SET_ADD (V "t") (ZI 4))
              [ DA cp_u8  "xu8"  [4%nat];
                DA cp_u16 "xsc"  [4%nat];
                DA cp_u8  "hxu8" [4%nat];
                DA cp_u16 "hxsc" [4%nat];
                DA ty_acc4 "acc_g" [4%nat];
                DA ty_acc4 "acc_u" [4%nat];
                FOR_INC CT_Int "ti" (ZI 0) (ZI 4)
                  [ DECL p_u8 "base" (ADD (CAST p_u8 (ARR (V "x_m7") "data")) (MUL (CAST CT_Size (ADD (V "t") (V "ti"))) (V "stride")));
                    SET (IDX (V "xu8")  (V "ti")) (CALL "ptlf_m7_tok_u8" [V "base"; V "nb"]);
                    SET (IDX (V "xsc")  (V "ti")) (CALL "ptlf_m7_tok_scales" [V "base"; V "nb"]);
                    SET (IDX (V "hxu8") (V "ti")) (CALL "ptlf_m7_tok_hxu8" [V "base"; V "nb"]);
                    SET (IDX (V "hxsc") (V "ti")) (CALL "ptlf_m7_tok_hxscales" [V "base"; V "nb"; V "nb_pow2"]);
                    EX (CALL "ptlf_acc4_init" [ADR (IDX (V "acc_g") (V "ti"))]);
                    EX (CALL "ptlf_acc4_init" [ADR (IDX (V "acc_u") (V "ti"))]) ];
                IF2 (LAND (NE (ARR (V "Wg") "wblks") (V "NULL")) (NE (ARR (V "Wu") "wblks") (V "NULL")))
                  [ CDECL (CP ty_wblk) "wg0" (ADD (ARR (V "Wg") "wblks") (MUL (CAST CT_Size (V "r")) (V "nb")));
                    CDECL (CP ty_wblk) "wg1" (ADD (V "wg0") (V "nb"));
                    CDECL (CP ty_wblk) "wg2" (ADD (V "wg1") (V "nb"));
                    CDECL (CP ty_wblk) "wg3" (ADD (V "wg2") (V "nb"));
                    CDECL (CP ty_wblk) "wu0" (ADD (ARR (V "Wu") "wblks") (MUL (CAST CT_Size (V "r")) (V "nb")));
                    CDECL (CP ty_wblk) "wu1" (ADD (V "wu0") (V "nb"));
                    CDECL (CP ty_wblk) "wu2" (ADD (V "wu1") (V "nb"));
                    CDECL (CP ty_wblk) "wu3" (ADD (V "wu2") (V "nb"));
                    FOR_INC CT_Size "b" (ZI 0) (V "nb")
                      [ FOR_INC CT_Int "ti" (ZI 0) (ZI 4)
                          [ CDECL CT_U16 "xst" (IDX (IDX (V "xsc") (V "ti")) (V "b"));
                            IF1 (EQ (V "xst") (ZI 0)) [CS_Continue];
                            CDECL cp_u8 "xp" (ADD (IDX (V "xu8") (V "ti")) (MUL (V "b") (ZI 32)));
                            DA CT_I32 "dotg" [4%nat];
                            DA CT_I32 "dotu" [4%nat];
                            EX (CALL "ptlf_dot32_u8_i8_x4"
                                  [ V "dotg"; V "xp";
                                    FLD (IDX (V "wg0") (V "b")) "qs"; FLD (IDX (V "wg1") (V "b")) "qs";
                                    FLD (IDX (V "wg2") (V "b")) "qs"; FLD (IDX (V "wg3") (V "b")) "qs";
                                    FLD (IDX (V "wg0") (V "b")) "qsum"; FLD (IDX (V "wg1") (V "b")) "qsum";
                                    FLD (IDX (V "wg2") (V "b")) "qsum"; FLD (IDX (V "wg3") (V "b")) "qsum" ]);
                            EX (CALL "ptlf_acc4_merge_dots"
                                  [ ADR (IDX (V "acc_g") (V "ti")); V "dotg";
                                    FLD (IDX (V "wg0") (V "b")) "scale"; FLD (IDX (V "wg1") (V "b")) "scale";
                                    FLD (IDX (V "wg2") (V "b")) "scale"; FLD (IDX (V "wg3") (V "b")) "scale"; V "xst" ]);
                            EX (CALL "ptlf_dot32_u8_i8_x4"
                                  [ V "dotu"; V "xp";
                                    FLD (IDX (V "wu0") (V "b")) "qs"; FLD (IDX (V "wu1") (V "b")) "qs";
                                    FLD (IDX (V "wu2") (V "b")) "qs"; FLD (IDX (V "wu3") (V "b")) "qs";
                                    FLD (IDX (V "wu0") (V "b")) "qsum"; FLD (IDX (V "wu1") (V "b")) "qsum";
                                    FLD (IDX (V "wu2") (V "b")) "qsum"; FLD (IDX (V "wu3") (V "b")) "qsum" ]);
                            EX (CALL "ptlf_acc4_merge_dots"
                                  [ ADR (IDX (V "acc_u") (V "ti")); V "dotu";
                                    FLD (IDX (V "wu0") (V "b")) "scale"; FLD (IDX (V "wu1") (V "b")) "scale";
                                    FLD (IDX (V "wu2") (V "b")) "scale"; FLD (IDX (V "wu3") (V "b")) "scale"; V "xst" ]) ] ] ]
                  [ IF2 (LAND (NE (ARR (V "Wg") "wblks4") (V "NULL")) (NE (ARR (V "Wu") "wblks4") (V "NULL")))
                      [ CDECL (CP ty_wblk4) "wg0" (ADD (ARR (V "Wg") "wblks4") (MUL (CAST CT_Size (V "r")) (V "nb")));
                        CDECL (CP ty_wblk4) "wg1" (ADD (V "wg0") (V "nb"));
                        CDECL (CP ty_wblk4) "wg2" (ADD (V "wg1") (V "nb"));
                        CDECL (CP ty_wblk4) "wg3" (ADD (V "wg2") (V "nb"));
                        CDECL (CP ty_wblk4) "wu0" (ADD (ARR (V "Wu") "wblks4") (MUL (CAST CT_Size (V "r")) (V "nb")));
                        CDECL (CP ty_wblk4) "wu1" (ADD (V "wu0") (V "nb"));
                        CDECL (CP ty_wblk4) "wu2" (ADD (V "wu1") (V "nb"));
                        CDECL (CP ty_wblk4) "wu3" (ADD (V "wu2") (V "nb"));
                        FOR_INC CT_Size "b" (ZI 0) (V "nb")
                          [ DA CT_I8 "wtmp_g" [4%nat; 32%nat];
                            DA CT_I8 "wtmp_u" [4%nat; 32%nat];
                            EX (CALL "ptlf_unpack_u4_block_i8" [IDX (V "wtmp_g") (ZI 0); ARR (V "Wg") "bpw"; FLD (IDX (V "wg0") (V "b")) "qs"]);
                            EX (CALL "ptlf_unpack_u4_block_i8" [IDX (V "wtmp_g") (ZI 1); ARR (V "Wg") "bpw"; FLD (IDX (V "wg1") (V "b")) "qs"]);
                            EX (CALL "ptlf_unpack_u4_block_i8" [IDX (V "wtmp_g") (ZI 2); ARR (V "Wg") "bpw"; FLD (IDX (V "wg2") (V "b")) "qs"]);
                            EX (CALL "ptlf_unpack_u4_block_i8" [IDX (V "wtmp_g") (ZI 3); ARR (V "Wg") "bpw"; FLD (IDX (V "wg3") (V "b")) "qs"]);
                            EX (CALL "ptlf_unpack_u4_block_i8" [IDX (V "wtmp_u") (ZI 0); ARR (V "Wu") "bpw"; FLD (IDX (V "wu0") (V "b")) "qs"]);
                            EX (CALL "ptlf_unpack_u4_block_i8" [IDX (V "wtmp_u") (ZI 1); ARR (V "Wu") "bpw"; FLD (IDX (V "wu1") (V "b")) "qs"]);
                            EX (CALL "ptlf_unpack_u4_block_i8" [IDX (V "wtmp_u") (ZI 2); ARR (V "Wu") "bpw"; FLD (IDX (V "wu2") (V "b")) "qs"]);
                            EX (CALL "ptlf_unpack_u4_block_i8" [IDX (V "wtmp_u") (ZI 3); ARR (V "Wu") "bpw"; FLD (IDX (V "wu3") (V "b")) "qs"]);
                            FOR_INC CT_Int "ti" (ZI 0) (ZI 4)
                              [ CDECL CT_U16 "xst" (IDX (IDX (V "xsc") (V "ti")) (V "b"));
                                IF1 (EQ (V "xst") (ZI 0)) [CS_Continue];
                                CDECL cp_u8 "xp" (ADD (IDX (V "xu8") (V "ti")) (MUL (V "b") (ZI 32)));
                                DA CT_I32 "dotg" [4%nat];
                                DA CT_I32 "dotu" [4%nat];
                                EX (CALL "ptlf_dot32_u8_i8_x4"
                                      [ V "dotg"; V "xp";
                                        IDX (V "wtmp_g") (ZI 0); IDX (V "wtmp_g") (ZI 1); IDX (V "wtmp_g") (ZI 2); IDX (V "wtmp_g") (ZI 3);
                                        FLD (IDX (V "wg0") (V "b")) "qsum"; FLD (IDX (V "wg1") (V "b")) "qsum";
                                        FLD (IDX (V "wg2") (V "b")) "qsum"; FLD (IDX (V "wg3") (V "b")) "qsum" ]);
                                EX (CALL "ptlf_acc4_merge_dots"
                                      [ ADR (IDX (V "acc_g") (V "ti")); V "dotg";
                                        FLD (IDX (V "wg0") (V "b")) "scale"; FLD (IDX (V "wg1") (V "b")) "scale";
                                        FLD (IDX (V "wg2") (V "b")) "scale"; FLD (IDX (V "wg3") (V "b")) "scale"; V "xst" ]);
                                EX (CALL "ptlf_dot32_u8_i8_x4"
                                      [ V "dotu"; V "xp";
                                        IDX (V "wtmp_u") (ZI 0); IDX (V "wtmp_u") (ZI 1); IDX (V "wtmp_u") (ZI 2); IDX (V "wtmp_u") (ZI 3);
                                        FLD (IDX (V "wu0") (V "b")) "qsum"; FLD (IDX (V "wu1") (V "b")) "qsum";
                                        FLD (IDX (V "wu2") (V "b")) "qsum"; FLD (IDX (V "wu3") (V "b")) "qsum" ]);
                                EX (CALL "ptlf_acc4_merge_dots"
                                      [ ADR (IDX (V "acc_u") (V "ti")); V "dotu";
                                        FLD (IDX (V "wu0") (V "b")) "scale"; FLD (IDX (V "wu1") (V "b")) "scale";
                                        FLD (IDX (V "wu2") (V "b")) "scale"; FLD (IDX (V "wu3") (V "b")) "scale"; V "xst" ]) ] ] ]
                      [ FOR_INC CT_Size "b" (ZI 0) (V "nb")
                          [ DA CT_I8 "wtmp_g" [4%nat; 32%nat];
                            DA CT_I8 "wtmp_u" [4%nat; 32%nat];
                            DA cp_i8 "wpg" [4%nat];
                            DA cp_i8 "wpu" [4%nat];
                            FOR_INC CT_Int "ri" (ZI 0) (ZI 4)
                              [ CDECL CT_Size "rr" (CAST CT_Size (ADD (V "r") (V "ri")));
                                IF2 (V "is_u4_g")
                                  [ EX (CALL "ptlf_unpack_u4_block_i8" [IDX (V "wtmp_g") (V "ri"); ARR (V "Wg") "bpw"; FLD (IDX (ADD (ARR (V "Wg") "blocks4") (MUL (V "rr") (V "nb"))) (V "b")) "qs"]);
                                    SET (IDX (V "wpg") (V "ri")) (IDX (V "wtmp_g") (V "ri")) ]
                                  [ SET (IDX (V "wpg") (V "ri")) (ADD (ADD (ARR (V "Wg") "qs_i8") (MUL (MUL (V "rr") (V "nb")) (ZI 32))) (MUL (V "b") (ZI 32))) ];
                                IF2 (V "is_u4_u")
                                  [ EX (CALL "ptlf_unpack_u4_block_i8" [IDX (V "wtmp_u") (V "ri"); ARR (V "Wu") "bpw"; FLD (IDX (ADD (ARR (V "Wu") "blocks4") (MUL (V "rr") (V "nb"))) (V "b")) "qs"]);
                                    SET (IDX (V "wpu") (V "ri")) (IDX (V "wtmp_u") (V "ri")) ]
                                  [ SET (IDX (V "wpu") (V "ri")) (ADD (ADD (ARR (V "Wu") "qs_i8") (MUL (MUL (V "rr") (V "nb")) (ZI 32))) (MUL (V "b") (ZI 32))) ] ];
                            CDECL CT_Size "rb0" (ADD (MUL (CAST CT_Size (V "r")) (V "nb")) (V "b"));
                            FOR_INC CT_Int "ti" (ZI 0) (ZI 4)
                              [ CDECL CT_U16 "xst" (IDX (IDX (V "xsc") (V "ti")) (V "b"));
                                IF1 (EQ (V "xst") (ZI 0)) [CS_Continue];
                                CDECL cp_u8 "xp" (ADD (IDX (V "xu8") (V "ti")) (MUL (V "b") (ZI 32)));
                                DA CT_I32 "dotg" [4%nat];
                                DA CT_I32 "dotu" [4%nat];
                                EX (CALL "ptlf_dot32_u8_i8_x4"
                                      [ V "dotg"; V "xp";
                                        IDX (V "wpg") (ZI 0); IDX (V "wpg") (ZI 1); IDX (V "wpg") (ZI 2); IDX (V "wpg") (ZI 3);
                                        IDX (ARR (V "Wg") "qsums") (V "rb0"); IDX (ARR (V "Wg") "qsums") (ADD (V "rb0") (V "nb"));
                                        IDX (ARR (V "Wg") "qsums") (ADD (V "rb0") (MUL (ZI 2) (V "nb"))); IDX (ARR (V "Wg") "qsums") (ADD (V "rb0") (MUL (ZI 3) (V "nb"))) ]);
                                EX (CALL "ptlf_acc4_merge_dots"
                                      [ ADR (IDX (V "acc_g") (V "ti")); V "dotg";
                                        IDX (ARR (V "Wg") "scales") (V "rb0"); IDX (ARR (V "Wg") "scales") (ADD (V "rb0") (V "nb"));
                                        IDX (ARR (V "Wg") "scales") (ADD (V "rb0") (MUL (ZI 2) (V "nb"))); IDX (ARR (V "Wg") "scales") (ADD (V "rb0") (MUL (ZI 3) (V "nb"))); V "xst" ]);
                                EX (CALL "ptlf_dot32_u8_i8_x4"
                                      [ V "dotu"; V "xp";
                                        IDX (V "wpu") (ZI 0); IDX (V "wpu") (ZI 1); IDX (V "wpu") (ZI 2); IDX (V "wpu") (ZI 3);
                                        IDX (ARR (V "Wu") "qsums") (V "rb0"); IDX (ARR (V "Wu") "qsums") (ADD (V "rb0") (V "nb"));
                                        IDX (ARR (V "Wu") "qsums") (ADD (V "rb0") (MUL (ZI 2) (V "nb"))); IDX (ARR (V "Wu") "qsums") (ADD (V "rb0") (MUL (ZI 3) (V "nb"))) ]);
                                EX (CALL "ptlf_acc4_merge_dots"
                                      [ ADR (IDX (V "acc_u") (V "ti")); V "dotu";
                                        IDX (ARR (V "Wu") "scales") (V "rb0"); IDX (ARR (V "Wu") "scales") (ADD (V "rb0") (V "nb"));
                                        IDX (ARR (V "Wu") "scales") (ADD (V "rb0") (MUL (ZI 2) (V "nb"))); IDX (ARR (V "Wu") "scales") (ADD (V "rb0") (MUL (ZI 3) (V "nb"))); V "xst" ]) ] ] ] ];
                FOR_INC CT_Int "ti" (ZI 0) (ZI 4)
                  [ IF1 (ARR (V "Wg") "corr_i8")
                      [ FOR_INC CT_Int "ri" (ZI 0) (ZI 4)
                          [ EX (CALL "ptlf_acc4_add_corr_row" [ADR (IDX (V "acc_g") (V "ti")); V "ri"; V "Wg"; CAST CT_Size (ADD (V "r") (V "ri")); IDX (V "hxu8") (V "ti"); IDX (V "hxsc") (V "ti")]) ] ];
                    IF1 (ARR (V "Wu") "corr_i8")
                      [ FOR_INC CT_Int "ri" (ZI 0) (ZI 4)
                          [ EX (CALL "ptlf_acc4_add_corr_row" [ADR (IDX (V "acc_u") (V "ti")); V "ri"; V "Wu"; CAST CT_Size (ADD (V "r") (V "ri")); IDX (V "hxu8") (V "ti"); IDX (V "hxsc") (V "ti")]) ] ];
                    DA CT_U16 "og4" [4%nat];
                    DA CT_U16 "ou4" [4%nat];
                    EX (CALL "ptlf_acc4_finish" [V "og4"; ADR (IDX (V "acc_g") (V "ti"))]);
                    EX (CALL "ptlf_acc4_finish" [V "ou4"; ADR (IDX (V "acc_u") (V "ti"))]);
                    FOR_INC CT_Int "ri" (ZI 0) (ZI 4)
                      [ DECL CT_U16 "g_val" (CALL "p16_mul" [IDX (V "sg_eff4") (V "ri"); IDX (V "og4") (V "ri")]);
                        DECL CT_U16 "u_val" (CALL "p16_mul" [IDX (V "su_eff4") (V "ri"); IDX (V "ou4") (V "ri")]);
                        IF1 (V "s_rms")
                          [ SET (V "g_val") (CALL "p16_mul" [IDX (V "s_rms") (ADD (V "t") (V "ti")); V "g_val"]);
                            SET (V "u_val") (CALL "p16_mul" [IDX (V "s_rms") (ADD (V "t") (V "ti")); V "u_val"]) ];
                        SET (IDX (CAST p_u16 (ARR (V "dst") "data")) (ADD (MUL (CAST CT_Size (ADD (V "t") (V "ti"))) (V "n_rows")) (CAST CT_Size (ADD (V "r") (V "ri")))))
                            (TERN (V "use_geglu") (CALL "p16_geglu" [V "g_val"; V "u_val"]) (CALL "p16_swiglu" [V "g_val"; V "u_val"])) ] ] ];
            FOR_ CS_Skip (LT (V "t") (V "n_tokens")) (EX (INC (V "t")))
              [ DECL p_u8 "base" (ADD (CAST p_u8 (ARR (V "x_m7") "data")) (MUL (CAST CT_Size (V "t")) (V "stride")));
                CDECL cp_u8  "xu8"  (CALL "ptlf_m7_tok_u8" [V "base"; V "nb"]);
                CDECL cp_u16 "xsc"  (CALL "ptlf_m7_tok_scales" [V "base"; V "nb"]);
                CDECL cp_u8  "hxu8" (CALL "ptlf_m7_tok_hxu8" [V "base"; V "nb"]);
                CDECL cp_u16 "hxsc" (CALL "ptlf_m7_tok_hxscales" [V "base"; V "nb"; V "nb_pow2"]);
                CS_Decl false false ty_acc4 "acc_g" None;
                CS_Decl false false ty_acc4 "acc_u" None;
                EX (CALL "ptlf_acc4_init" [ADR (V "acc_g")]);
                EX (CALL "ptlf_acc4_init" [ADR (V "acc_u")]);
                IF2 (LAND (NE (ARR (V "Wg") "wblks") (V "NULL")) (NE (ARR (V "Wu") "wblks") (V "NULL")))
                  [ CDECL (CP ty_wblk) "wg0" (ADD (ARR (V "Wg") "wblks") (MUL (CAST CT_Size (V "r")) (V "nb")));
                    CDECL (CP ty_wblk) "wg1" (ADD (V "wg0") (V "nb"));
                    CDECL (CP ty_wblk) "wg2" (ADD (V "wg1") (V "nb"));
                    CDECL (CP ty_wblk) "wg3" (ADD (V "wg2") (V "nb"));
                    CDECL (CP ty_wblk) "wu0" (ADD (ARR (V "Wu") "wblks") (MUL (CAST CT_Size (V "r")) (V "nb")));
                    CDECL (CP ty_wblk) "wu1" (ADD (V "wu0") (V "nb"));
                    CDECL (CP ty_wblk) "wu2" (ADD (V "wu1") (V "nb"));
                    CDECL (CP ty_wblk) "wu3" (ADD (V "wu2") (V "nb"));
                    FOR_INC CT_Size "b" (ZI 0) (V "nb")
                      [ CDECL CT_U16 "xs" (IDX (V "xsc") (V "b"));
                        IF1 (EQ (V "xs") (ZI 0)) [CS_Continue];
                        CDECL cp_u8 "xp" (ADD (V "xu8") (MUL (V "b") (ZI 32)));
                        DA CT_I32 "dotg" [4%nat];
                        DA CT_I32 "dotu" [4%nat];
                        EX (CALL "ptlf_dot32_u8_i8_x4"
                              [ V "dotg"; V "xp";
                                FLD (IDX (V "wg0") (V "b")) "qs"; FLD (IDX (V "wg1") (V "b")) "qs";
                                FLD (IDX (V "wg2") (V "b")) "qs"; FLD (IDX (V "wg3") (V "b")) "qs";
                                FLD (IDX (V "wg0") (V "b")) "qsum"; FLD (IDX (V "wg1") (V "b")) "qsum";
                                FLD (IDX (V "wg2") (V "b")) "qsum"; FLD (IDX (V "wg3") (V "b")) "qsum" ]);
                        EX (CALL "ptlf_acc4_merge_dots"
                              [ ADR (V "acc_g"); V "dotg";
                                FLD (IDX (V "wg0") (V "b")) "scale"; FLD (IDX (V "wg1") (V "b")) "scale";
                                FLD (IDX (V "wg2") (V "b")) "scale"; FLD (IDX (V "wg3") (V "b")) "scale"; V "xs" ]);
                        EX (CALL "ptlf_dot32_u8_i8_x4"
                              [ V "dotu"; V "xp";
                                FLD (IDX (V "wu0") (V "b")) "qs"; FLD (IDX (V "wu1") (V "b")) "qs";
                                FLD (IDX (V "wu2") (V "b")) "qs"; FLD (IDX (V "wu3") (V "b")) "qs";
                                FLD (IDX (V "wu0") (V "b")) "qsum"; FLD (IDX (V "wu1") (V "b")) "qsum";
                                FLD (IDX (V "wu2") (V "b")) "qsum"; FLD (IDX (V "wu3") (V "b")) "qsum" ]);
                        EX (CALL "ptlf_acc4_merge_dots"
                              [ ADR (V "acc_u"); V "dotu";
                                FLD (IDX (V "wu0") (V "b")) "scale"; FLD (IDX (V "wu1") (V "b")) "scale";
                                FLD (IDX (V "wu2") (V "b")) "scale"; FLD (IDX (V "wu3") (V "b")) "scale"; V "xs" ]) ] ]
                  [ IF2 (LAND (NE (ARR (V "Wg") "wblks4") (V "NULL")) (NE (ARR (V "Wu") "wblks4") (V "NULL")))
                      [ CDECL (CP ty_wblk4) "wg0" (ADD (ARR (V "Wg") "wblks4") (MUL (CAST CT_Size (V "r")) (V "nb")));
                        CDECL (CP ty_wblk4) "wg1" (ADD (V "wg0") (V "nb"));
                        CDECL (CP ty_wblk4) "wg2" (ADD (V "wg1") (V "nb"));
                        CDECL (CP ty_wblk4) "wg3" (ADD (V "wg2") (V "nb"));
                        CDECL (CP ty_wblk4) "wu0" (ADD (ARR (V "Wu") "wblks4") (MUL (CAST CT_Size (V "r")) (V "nb")));
                        CDECL (CP ty_wblk4) "wu1" (ADD (V "wu0") (V "nb"));
                        CDECL (CP ty_wblk4) "wu2" (ADD (V "wu1") (V "nb"));
                        CDECL (CP ty_wblk4) "wu3" (ADD (V "wu2") (V "nb"));
                        FOR_INC CT_Size "b" (ZI 0) (V "nb")
                          [ CDECL CT_U16 "xs" (IDX (V "xsc") (V "b"));
                            IF1 (EQ (V "xs") (ZI 0)) [CS_Continue];
                            CDECL cp_u8 "xp" (ADD (V "xu8") (MUL (V "b") (ZI 32)));
                            DA CT_I8 "wtmp_g" [4%nat; 32%nat];
                            DA CT_I8 "wtmp_u" [4%nat; 32%nat];
                            EX (CALL "ptlf_unpack_u4_block_i8" [IDX (V "wtmp_g") (ZI 0); ARR (V "Wg") "bpw"; FLD (IDX (V "wg0") (V "b")) "qs"]);
                            EX (CALL "ptlf_unpack_u4_block_i8" [IDX (V "wtmp_g") (ZI 1); ARR (V "Wg") "bpw"; FLD (IDX (V "wg1") (V "b")) "qs"]);
                            EX (CALL "ptlf_unpack_u4_block_i8" [IDX (V "wtmp_g") (ZI 2); ARR (V "Wg") "bpw"; FLD (IDX (V "wg2") (V "b")) "qs"]);
                            EX (CALL "ptlf_unpack_u4_block_i8" [IDX (V "wtmp_g") (ZI 3); ARR (V "Wg") "bpw"; FLD (IDX (V "wg3") (V "b")) "qs"]);
                            EX (CALL "ptlf_unpack_u4_block_i8" [IDX (V "wtmp_u") (ZI 0); ARR (V "Wu") "bpw"; FLD (IDX (V "wu0") (V "b")) "qs"]);
                            EX (CALL "ptlf_unpack_u4_block_i8" [IDX (V "wtmp_u") (ZI 1); ARR (V "Wu") "bpw"; FLD (IDX (V "wu1") (V "b")) "qs"]);
                            EX (CALL "ptlf_unpack_u4_block_i8" [IDX (V "wtmp_u") (ZI 2); ARR (V "Wu") "bpw"; FLD (IDX (V "wu2") (V "b")) "qs"]);
                            EX (CALL "ptlf_unpack_u4_block_i8" [IDX (V "wtmp_u") (ZI 3); ARR (V "Wu") "bpw"; FLD (IDX (V "wu3") (V "b")) "qs"]);
                            DA CT_I32 "dotg" [4%nat];
                            DA CT_I32 "dotu" [4%nat];
                            EX (CALL "ptlf_dot32_u8_i8_x4"
                                  [ V "dotg"; V "xp";
                                    IDX (V "wtmp_g") (ZI 0); IDX (V "wtmp_g") (ZI 1); IDX (V "wtmp_g") (ZI 2); IDX (V "wtmp_g") (ZI 3);
                                    FLD (IDX (V "wg0") (V "b")) "qsum"; FLD (IDX (V "wg1") (V "b")) "qsum";
                                    FLD (IDX (V "wg2") (V "b")) "qsum"; FLD (IDX (V "wg3") (V "b")) "qsum" ]);
                            EX (CALL "ptlf_acc4_merge_dots"
                                  [ ADR (V "acc_g"); V "dotg";
                                    FLD (IDX (V "wg0") (V "b")) "scale"; FLD (IDX (V "wg1") (V "b")) "scale";
                                    FLD (IDX (V "wg2") (V "b")) "scale"; FLD (IDX (V "wg3") (V "b")) "scale"; V "xs" ]);
                            EX (CALL "ptlf_dot32_u8_i8_x4"
                                  [ V "dotu"; V "xp";
                                    IDX (V "wtmp_u") (ZI 0); IDX (V "wtmp_u") (ZI 1); IDX (V "wtmp_u") (ZI 2); IDX (V "wtmp_u") (ZI 3);
                                    FLD (IDX (V "wu0") (V "b")) "qsum"; FLD (IDX (V "wu1") (V "b")) "qsum";
                                    FLD (IDX (V "wu2") (V "b")) "qsum"; FLD (IDX (V "wu3") (V "b")) "qsum" ]);
                            EX (CALL "ptlf_acc4_merge_dots"
                                  [ ADR (V "acc_u"); V "dotu";
                                    FLD (IDX (V "wu0") (V "b")) "scale"; FLD (IDX (V "wu1") (V "b")) "scale";
                                    FLD (IDX (V "wu2") (V "b")) "scale"; FLD (IDX (V "wu3") (V "b")) "scale"; V "xs" ]) ] ]
                      [ FOR_INC CT_Size "b" (ZI 0) (V "nb")
                          [ CDECL CT_U16 "xs" (IDX (V "xsc") (V "b"));
                            IF1 (EQ (V "xs") (ZI 0)) [CS_Continue];
                            CDECL cp_u8 "xp" (ADD (V "xu8") (MUL (V "b") (ZI 32)));
                            DA CT_I8 "wtmp_g" [4%nat; 32%nat];
                            DA CT_I8 "wtmp_u" [4%nat; 32%nat];
                            DA cp_i8 "wpg" [4%nat];
                            DA cp_i8 "wpu" [4%nat];
                            FOR_INC CT_Int "ri" (ZI 0) (ZI 4)
                              [ CDECL CT_Size "rr" (CAST CT_Size (ADD (V "r") (V "ri")));
                                IF2 (V "is_u4_g")
                                  [ EX (CALL "ptlf_unpack_u4_block_i8" [IDX (V "wtmp_g") (V "ri"); ARR (V "Wg") "bpw"; FLD (IDX (ADD (ARR (V "Wg") "blocks4") (MUL (V "rr") (V "nb"))) (V "b")) "qs"]);
                                    SET (IDX (V "wpg") (V "ri")) (IDX (V "wtmp_g") (V "ri")) ]
                                  [ SET (IDX (V "wpg") (V "ri")) (ADD (ADD (ARR (V "Wg") "qs_i8") (MUL (MUL (V "rr") (V "nb")) (ZI 32))) (MUL (V "b") (ZI 32))) ];
                                IF2 (V "is_u4_u")
                                  [ EX (CALL "ptlf_unpack_u4_block_i8" [IDX (V "wtmp_u") (V "ri"); ARR (V "Wu") "bpw"; FLD (IDX (ADD (ARR (V "Wu") "blocks4") (MUL (V "rr") (V "nb"))) (V "b")) "qs"]);
                                    SET (IDX (V "wpu") (V "ri")) (IDX (V "wtmp_u") (V "ri")) ]
                                  [ SET (IDX (V "wpu") (V "ri")) (ADD (ADD (ARR (V "Wu") "qs_i8") (MUL (MUL (V "rr") (V "nb")) (ZI 32))) (MUL (V "b") (ZI 32))) ] ];
                            CDECL CT_Size "rb0" (ADD (MUL (CAST CT_Size (V "r")) (V "nb")) (V "b"));
                            DA CT_I32 "dotg" [4%nat];
                            DA CT_I32 "dotu" [4%nat];
                            EX (CALL "ptlf_dot32_u8_i8_x4"
                                  [ V "dotg"; V "xp";
                                    IDX (V "wpg") (ZI 0); IDX (V "wpg") (ZI 1); IDX (V "wpg") (ZI 2); IDX (V "wpg") (ZI 3);
                                    IDX (ARR (V "Wg") "qsums") (V "rb0"); IDX (ARR (V "Wg") "qsums") (ADD (V "rb0") (V "nb"));
                                    IDX (ARR (V "Wg") "qsums") (ADD (V "rb0") (MUL (ZI 2) (V "nb"))); IDX (ARR (V "Wg") "qsums") (ADD (V "rb0") (MUL (ZI 3) (V "nb"))) ]);
                            EX (CALL "ptlf_acc4_merge_dots"
                                  [ ADR (V "acc_g"); V "dotg";
                                    IDX (ARR (V "Wg") "scales") (V "rb0"); IDX (ARR (V "Wg") "scales") (ADD (V "rb0") (V "nb"));
                                    IDX (ARR (V "Wg") "scales") (ADD (V "rb0") (MUL (ZI 2) (V "nb"))); IDX (ARR (V "Wg") "scales") (ADD (V "rb0") (MUL (ZI 3) (V "nb"))); V "xs" ]);
                            EX (CALL "ptlf_dot32_u8_i8_x4"
                                  [ V "dotu"; V "xp";
                                    IDX (V "wpu") (ZI 0); IDX (V "wpu") (ZI 1); IDX (V "wpu") (ZI 2); IDX (V "wpu") (ZI 3);
                                    IDX (ARR (V "Wu") "qsums") (V "rb0"); IDX (ARR (V "Wu") "qsums") (ADD (V "rb0") (V "nb"));
                                    IDX (ARR (V "Wu") "qsums") (ADD (V "rb0") (MUL (ZI 2) (V "nb"))); IDX (ARR (V "Wu") "qsums") (ADD (V "rb0") (MUL (ZI 3) (V "nb"))) ]);
                            EX (CALL "ptlf_acc4_merge_dots"
                                  [ ADR (V "acc_u"); V "dotu";
                                    IDX (ARR (V "Wu") "scales") (V "rb0"); IDX (ARR (V "Wu") "scales") (ADD (V "rb0") (V "nb"));
                                    IDX (ARR (V "Wu") "scales") (ADD (V "rb0") (MUL (ZI 2) (V "nb"))); IDX (ARR (V "Wu") "scales") (ADD (V "rb0") (MUL (ZI 3) (V "nb"))); V "xs" ]) ] ] ];
                IF1 (ARR (V "Wg") "corr_i8")
                  [ FOR_INC CT_Int "ri" (ZI 0) (ZI 4)
                      [ EX (CALL "ptlf_acc4_add_corr_row" [ADR (V "acc_g"); V "ri"; V "Wg"; CAST CT_Size (ADD (V "r") (V "ri")); V "hxu8"; V "hxsc"]) ] ];
                IF1 (ARR (V "Wu") "corr_i8")
                  [ FOR_INC CT_Int "ri" (ZI 0) (ZI 4)
                      [ EX (CALL "ptlf_acc4_add_corr_row" [ADR (V "acc_u"); V "ri"; V "Wu"; CAST CT_Size (ADD (V "r") (V "ri")); V "hxu8"; V "hxsc"]) ] ];
                DA CT_U16 "og4" [4%nat];
                DA CT_U16 "ou4" [4%nat];
                EX (CALL "ptlf_acc4_finish" [V "og4"; ADR (V "acc_g")]);
                EX (CALL "ptlf_acc4_finish" [V "ou4"; ADR (V "acc_u")]);
                FOR_INC CT_Int "ri" (ZI 0) (ZI 4)
                  [ DECL CT_U16 "g_val" (CALL "p16_mul" [IDX (V "sg_eff4") (V "ri"); IDX (V "og4") (V "ri")]);
                    DECL CT_U16 "u_val" (CALL "p16_mul" [IDX (V "su_eff4") (V "ri"); IDX (V "ou4") (V "ri")]);
                    IF1 (V "s_rms")
                      [ SET (V "g_val") (CALL "p16_mul" [IDX (V "s_rms") (V "t"); V "g_val"]);
                        SET (V "u_val") (CALL "p16_mul" [IDX (V "s_rms") (V "t"); V "u_val"]) ];
                    SET (IDX (CAST p_u16 (ARR (V "dst") "data")) (ADD (MUL (CAST CT_Size (V "t")) (V "n_rows")) (CAST CT_Size (ADD (V "r") (V "ri")))))
                        (TERN (V "use_geglu") (CALL "p16_geglu" [V "g_val"; V "u_val"]) (CALL "p16_swiglu" [V "g_val"; V "u_val"])) ] ] ];
        FOR_ CS_Skip (LT (V "r") (V "r1")) (EX (INC (V "r")))
          [ CDECL cp_i8 "wgi8" (TERN (ARR (V "Wg") "qs_i8")  (ADD (ARR (V "Wg") "qs_i8")  (MUL (MUL (CAST CT_Size (V "r")) (V "nb")) (ZI 32))) (V "NULL"));
            CDECL cp_i8 "wui8" (TERN (ARR (V "Wu") "qs_i8")  (ADD (ARR (V "Wu") "qs_i8")  (MUL (MUL (CAST CT_Size (V "r")) (V "nb")) (ZI 32))) (V "NULL"));
            CDECL (CP ty_blk4) "wgb4" (TERN (ARR (V "Wg") "blocks4") (ADD (ARR (V "Wg") "blocks4") (MUL (CAST CT_Size (V "r")) (V "nb"))) (V "NULL"));
            CDECL (CP ty_blk4) "wub4" (TERN (ARR (V "Wu") "blocks4") (ADD (ARR (V "Wu") "blocks4") (MUL (CAST CT_Size (V "r")) (V "nb"))) (V "NULL"));
            CDECL cp_u16 "wgsc" (TERN (ARR (V "Wg") "scales") (ADD (ARR (V "Wg") "scales") (MUL (CAST CT_Size (V "r")) (V "nb"))) (V "NULL"));
            CDECL cp_u16 "wusc" (TERN (ARR (V "Wu") "scales") (ADD (ARR (V "Wu") "scales") (MUL (CAST CT_Size (V "r")) (V "nb"))) (V "NULL"));
            CDECL cp_i16 "wgqs" (TERN (ARR (V "Wg") "qsums")  (ADD (ARR (V "Wg") "qsums")  (MUL (CAST CT_Size (V "r")) (V "nb"))) (V "NULL"));
            CDECL cp_i16 "wuqs" (TERN (ARR (V "Wu") "qsums")  (ADD (ARR (V "Wu") "qsums")  (MUL (CAST CT_Size (V "r")) (V "nb"))) (V "NULL"));
            CDECL CT_U16 "sg_eff" (CALL "p16_mul" [CALL "p16_mul" [ARR (V "Wg") "s_T"; IDX (ARR (V "Wg") "row_scales") (V "r")]; V "had5_scale"]);
            CDECL CT_U16 "su_eff" (CALL "p16_mul" [CALL "p16_mul" [ARR (V "Wu") "s_T"; IDX (ARR (V "Wu") "row_scales") (V "r")]; V "had5_scale"]);
            DECL CT_I64 "t" (ZI 0);
            FOR_ CS_Skip (LE (ADD (V "t") (ZI 4)) (V "n_tokens")) (SET_ADD (V "t") (ZI 4))
              [ DA cp_u8  "xu8"  [4%nat];
                DA cp_u16 "xsc"  [4%nat];
                DA cp_u8  "hxu8" [4%nat];
                DA cp_u16 "hxsc" [4%nat];
                DA ty_bacc "bag" [4%nat];
                DA ty_bacc "bau" [4%nat];
                FOR_INC CT_Int "ti" (ZI 0) (ZI 4)
                  [ DECL p_u8 "base" (ADD (CAST p_u8 (ARR (V "x_m7") "data")) (MUL (CAST CT_Size (ADD (V "t") (V "ti"))) (V "stride")));
                    SET (IDX (V "xu8")  (V "ti")) (CALL "ptlf_m7_tok_u8" [V "base"; V "nb"]);
                    SET (IDX (V "xsc")  (V "ti")) (CALL "ptlf_m7_tok_scales" [V "base"; V "nb"]);
                    SET (IDX (V "hxu8") (V "ti")) (CALL "ptlf_m7_tok_hxu8" [V "base"; V "nb"]);
                    SET (IDX (V "hxsc") (V "ti")) (CALL "ptlf_m7_tok_hxscales" [V "base"; V "nb"; V "nb_pow2"]);
                    EX (CALL "ptlf_bucket_init" [ADR (IDX (V "bag") (V "ti"))]);
                    EX (CALL "ptlf_bucket_init" [ADR (IDX (V "bau") (V "ti"))]) ];
                IF2 (LAND (NE (ARR (V "Wg") "wblks") (V "NULL")) (NE (ARR (V "Wu") "wblks") (V "NULL")))
                  [ CDECL (CP ty_wblk) "wbg" (ADD (ARR (V "Wg") "wblks") (MUL (CAST CT_Size (V "r")) (V "nb")));
                    CDECL (CP ty_wblk) "wbu" (ADD (ARR (V "Wu") "wblks") (MUL (CAST CT_Size (V "r")) (V "nb")));
                    FOR_INC CT_Size "b" (ZI 0) (V "nb")
                      [ CDECL cp_i8 "wpg" (FLD (IDX (V "wbg") (V "b")) "qs");
                        CDECL cp_i8 "wpu" (FLD (IDX (V "wbu") (V "b")) "qs");
                        CDECL CT_I16 "qg" (FLD (IDX (V "wbg") (V "b")) "qsum");
                        CDECL CT_I16 "qu" (FLD (IDX (V "wbu") (V "b")) "qsum");
                        CDECL CT_U16 "sg" (FLD (IDX (V "wbg") (V "b")) "scale");
                        CDECL CT_U16 "su" (FLD (IDX (V "wbu") (V "b")) "scale");
                        FOR_INC CT_Int "ti" (ZI 0) (ZI 4)
                          [ CDECL CT_U16 "xst" (IDX (IDX (V "xsc") (V "ti")) (V "b"));
                            IF1 (EQ (V "xst") (ZI 0)) [CS_Continue];
                            DA CT_I32 "dot2" [2%nat];
                            EX (CALL "ptlf_dot32_u8_i8_x2" [V "dot2"; ADD (IDX (V "xu8") (V "ti")) (MUL (V "b") (ZI 32)); V "wpg"; V "wpu"; V "qg"; V "qu"]);
                            EX (CALL "ptlf_bucket_add" [ADR (IDX (V "bag") (V "ti")); IDX (V "dot2") (ZI 0); V "sg"; V "xst"; V "mant"]);
                            EX (CALL "ptlf_bucket_add" [ADR (IDX (V "bau") (V "ti")); IDX (V "dot2") (ZI 1); V "su"; V "xst"; V "mant"]) ] ] ]
                  [ IF2 (LAND (NE (ARR (V "Wg") "wblks4") (V "NULL")) (NE (ARR (V "Wu") "wblks4") (V "NULL")))
                      [ CDECL (CP ty_wblk4) "w4g" (ADD (ARR (V "Wg") "wblks4") (MUL (CAST CT_Size (V "r")) (V "nb")));
                        CDECL (CP ty_wblk4) "w4u" (ADD (ARR (V "Wu") "wblks4") (MUL (CAST CT_Size (V "r")) (V "nb")));
                        FOR_INC CT_Size "b" (ZI 0) (V "nb")
                          [ DA CT_I8 "wtmp_g" [32%nat];
                            DA CT_I8 "wtmp_u" [32%nat];
                            EX (CALL "ptlf_unpack_u4_block_i8" [V "wtmp_g"; ARR (V "Wg") "bpw"; FLD (IDX (V "w4g") (V "b")) "qs"]);
                            EX (CALL "ptlf_unpack_u4_block_i8" [V "wtmp_u"; ARR (V "Wu") "bpw"; FLD (IDX (V "w4u") (V "b")) "qs"]);
                            CDECL CT_I16 "qg" (FLD (IDX (V "w4g") (V "b")) "qsum");
                            CDECL CT_I16 "qu" (FLD (IDX (V "w4u") (V "b")) "qsum");
                            CDECL CT_U16 "sg" (FLD (IDX (V "w4g") (V "b")) "scale");
                            CDECL CT_U16 "su" (FLD (IDX (V "w4u") (V "b")) "scale");
                            FOR_INC CT_Int "ti" (ZI 0) (ZI 4)
                              [ CDECL CT_U16 "xst" (IDX (IDX (V "xsc") (V "ti")) (V "b"));
                                IF1 (EQ (V "xst") (ZI 0)) [CS_Continue];
                                DA CT_I32 "dot2" [2%nat];
                                EX (CALL "ptlf_dot32_u8_i8_x2" [V "dot2"; ADD (IDX (V "xu8") (V "ti")) (MUL (V "b") (ZI 32)); V "wtmp_g"; V "wtmp_u"; V "qg"; V "qu"]);
                                EX (CALL "ptlf_bucket_add" [ADR (IDX (V "bag") (V "ti")); IDX (V "dot2") (ZI 0); V "sg"; V "xst"; V "mant"]);
                                EX (CALL "ptlf_bucket_add" [ADR (IDX (V "bau") (V "ti")); IDX (V "dot2") (ZI 1); V "su"; V "xst"; V "mant"]) ] ] ]
                      [ FOR_INC CT_Size "b" (ZI 0) (V "nb")
                          [ DA CT_I8 "wtmp_g" [32%nat];
                            DA CT_I8 "wtmp_u" [32%nat];
                            DECL cp_i8 "wpg" (V "NULL");
                            DECL cp_i8 "wpu" (V "NULL");
                            IF2 (V "is_u4_g")
                              [ EX (CALL "ptlf_unpack_u4_block_i8" [V "wtmp_g"; ARR (V "Wg") "bpw"; FLD (IDX (V "wgb4") (V "b")) "qs"]);
                                SET (V "wpg") (V "wtmp_g") ]
                              [ SET (V "wpg") (ADD (V "wgi8") (MUL (V "b") (ZI 32))) ];
                            IF2 (V "is_u4_u")
                              [ EX (CALL "ptlf_unpack_u4_block_i8" [V "wtmp_u"; ARR (V "Wu") "bpw"; FLD (IDX (V "wub4") (V "b")) "qs"]);
                                SET (V "wpu") (V "wtmp_u") ]
                              [ SET (V "wpu") (ADD (V "wui8") (MUL (V "b") (ZI 32))) ];
                            FOR_INC CT_Int "ti" (ZI 0) (ZI 4)
                              [ CDECL CT_U16 "xst" (IDX (IDX (V "xsc") (V "ti")) (V "b"));
                                IF1 (EQ (V "xst") (ZI 0)) [CS_Continue];
                                DA CT_I32 "dot2" [2%nat];
                                EX (CALL "ptlf_dot32_u8_i8_x2" [V "dot2"; ADD (IDX (V "xu8") (V "ti")) (MUL (V "b") (ZI 32)); V "wpg"; V "wpu"; IDX (V "wgqs") (V "b"); IDX (V "wuqs") (V "b")]);
                                EX (CALL "ptlf_bucket_add" [ADR (IDX (V "bag") (V "ti")); IDX (V "dot2") (ZI 0); IDX (V "wgsc") (V "b"); V "xst"; V "mant"]);
                                EX (CALL "ptlf_bucket_add" [ADR (IDX (V "bau") (V "ti")); IDX (V "dot2") (ZI 1); IDX (V "wusc") (V "b"); V "xst"; V "mant"]) ] ] ] ];
                FOR_INC CT_Int "ti" (ZI 0) (ZI 4)
                  [ EX (CALL "ptlf_bucket_add_corr_row" [ADR (IDX (V "bag") (V "ti")); V "Wg"; CAST CT_Size (V "r"); IDX (V "hxu8") (V "ti"); IDX (V "hxsc") (V "ti"); V "mant"]);
                    EX (CALL "ptlf_bucket_add_corr_row" [ADR (IDX (V "bau") (V "ti")); V "Wu"; CAST CT_Size (V "r"); IDX (V "hxu8") (V "ti"); IDX (V "hxsc") (V "ti"); V "mant"]);
                    DECL CT_U16 "g_val" (CALL "p16_mul" [V "sg_eff"; CALL "ptlf_bucket_finish" [ADR (IDX (V "bag") (V "ti"))]]);
                    DECL CT_U16 "u_val" (CALL "p16_mul" [V "su_eff"; CALL "ptlf_bucket_finish" [ADR (IDX (V "bau") (V "ti"))]]);
                    IF1 (V "s_rms")
                      [ SET (V "g_val") (CALL "p16_mul" [IDX (V "s_rms") (ADD (V "t") (V "ti")); V "g_val"]);
                        SET (V "u_val") (CALL "p16_mul" [IDX (V "s_rms") (ADD (V "t") (V "ti")); V "u_val"]) ];
                    SET (IDX (CAST p_u16 (ARR (V "dst") "data")) (ADD (MUL (CAST CT_Size (ADD (V "t") (V "ti"))) (V "n_rows")) (CAST CT_Size (V "r"))))
                        (TERN (V "use_geglu") (CALL "p16_geglu" [V "g_val"; V "u_val"]) (CALL "p16_swiglu" [V "g_val"; V "u_val"])) ] ];
            FOR_ CS_Skip (LT (V "t") (V "n_tokens")) (EX (INC (V "t")))
              [ DECL p_u8 "base" (ADD (CAST p_u8 (ARR (V "x_m7") "data")) (MUL (CAST CT_Size (V "t")) (V "stride")));
                CDECL cp_u8  "xu8"  (CALL "ptlf_m7_tok_u8" [V "base"; V "nb"]);
                CDECL cp_u16 "xsc"  (CALL "ptlf_m7_tok_scales" [V "base"; V "nb"]);
                CDECL cp_u8  "hxu8" (CALL "ptlf_m7_tok_hxu8" [V "base"; V "nb"]);
                CDECL cp_u16 "hxsc" (CALL "ptlf_m7_tok_hxscales" [V "base"; V "nb"; V "nb_pow2"]);
                CS_Decl false false ty_bacc "bag" None;
                CS_Decl false false ty_bacc "bau" None;
                EX (CALL "ptlf_bucket_init" [ADR (V "bag")]);
                EX (CALL "ptlf_bucket_init" [ADR (V "bau")]);
                IF2 (LAND (NE (ARR (V "Wg") "wblks") (V "NULL")) (NE (ARR (V "Wu") "wblks") (V "NULL")))
                  [ CDECL (CP ty_wblk) "wbg" (ADD (ARR (V "Wg") "wblks") (MUL (CAST CT_Size (V "r")) (V "nb")));
                    CDECL (CP ty_wblk) "wbu" (ADD (ARR (V "Wu") "wblks") (MUL (CAST CT_Size (V "r")) (V "nb")));
                    FOR_INC CT_Size "b" (ZI 0) (V "nb")
                      [ CDECL CT_U16 "xs" (IDX (V "xsc") (V "b"));
                        IF1 (EQ (V "xs") (ZI 0)) [CS_Continue];
                        CDECL cp_u8 "xp" (ADD (V "xu8") (MUL (V "b") (ZI 32)));
                        DA CT_I32 "dot2" [2%nat];
                        EX (CALL "ptlf_dot32_u8_i8_x2"
                              [ V "dot2"; V "xp";
                                FLD (IDX (V "wbg") (V "b")) "qs"; FLD (IDX (V "wbu") (V "b")) "qs";
                                FLD (IDX (V "wbg") (V "b")) "qsum"; FLD (IDX (V "wbu") (V "b")) "qsum" ]);
                        EX (CALL "ptlf_bucket_add" [ADR (V "bag"); IDX (V "dot2") (ZI 0); FLD (IDX (V "wbg") (V "b")) "scale"; V "xs"; V "mant"]);
                        EX (CALL "ptlf_bucket_add" [ADR (V "bau"); IDX (V "dot2") (ZI 1); FLD (IDX (V "wbu") (V "b")) "scale"; V "xs"; V "mant"]) ] ]
                  [ IF2 (LAND (NE (ARR (V "Wg") "wblks4") (V "NULL")) (NE (ARR (V "Wu") "wblks4") (V "NULL")))
                      [ CDECL (CP ty_wblk4) "w4g" (ADD (ARR (V "Wg") "wblks4") (MUL (CAST CT_Size (V "r")) (V "nb")));
                        CDECL (CP ty_wblk4) "w4u" (ADD (ARR (V "Wu") "wblks4") (MUL (CAST CT_Size (V "r")) (V "nb")));
                        FOR_INC CT_Size "b" (ZI 0) (V "nb")
                          [ CDECL CT_U16 "xs" (IDX (V "xsc") (V "b"));
                            IF1 (EQ (V "xs") (ZI 0)) [CS_Continue];
                            CDECL cp_u8 "xp" (ADD (V "xu8") (MUL (V "b") (ZI 32)));
                            DA CT_I8 "wtmp_g" [32%nat];
                            DA CT_I8 "wtmp_u" [32%nat];
                            EX (CALL "ptlf_unpack_u4_block_i8" [V "wtmp_g"; ARR (V "Wg") "bpw"; FLD (IDX (V "w4g") (V "b")) "qs"]);
                            EX (CALL "ptlf_unpack_u4_block_i8" [V "wtmp_u"; ARR (V "Wu") "bpw"; FLD (IDX (V "w4u") (V "b")) "qs"]);
                            DA CT_I32 "dot2" [2%nat];
                            EX (CALL "ptlf_dot32_u8_i8_x2" [V "dot2"; V "xp"; V "wtmp_g"; V "wtmp_u"; FLD (IDX (V "w4g") (V "b")) "qsum"; FLD (IDX (V "w4u") (V "b")) "qsum"]);
                            EX (CALL "ptlf_bucket_add" [ADR (V "bag"); IDX (V "dot2") (ZI 0); FLD (IDX (V "w4g") (V "b")) "scale"; V "xs"; V "mant"]);
                            EX (CALL "ptlf_bucket_add" [ADR (V "bau"); IDX (V "dot2") (ZI 1); FLD (IDX (V "w4u") (V "b")) "scale"; V "xs"; V "mant"]) ] ]
                      [ FOR_INC CT_Size "b" (ZI 0) (V "nb")
                          [ CDECL CT_U16 "xs" (IDX (V "xsc") (V "b"));
                            IF1 (EQ (V "xs") (ZI 0)) [CS_Continue];
                            CDECL cp_u8 "xp" (ADD (V "xu8") (MUL (V "b") (ZI 32)));
                            DA CT_I8 "wtmp_g" [32%nat];
                            DA CT_I8 "wtmp_u" [32%nat];
                            DECL cp_i8 "wpg" (V "NULL");
                            DECL cp_i8 "wpu" (V "NULL");
                            IF2 (V "is_u4_g")
                              [ EX (CALL "ptlf_unpack_u4_block_i8" [V "wtmp_g"; ARR (V "Wg") "bpw"; FLD (IDX (V "wgb4") (V "b")) "qs"]);
                                SET (V "wpg") (V "wtmp_g") ]
                              [ SET (V "wpg") (ADD (V "wgi8") (MUL (V "b") (ZI 32))) ];
                            IF2 (V "is_u4_u")
                              [ EX (CALL "ptlf_unpack_u4_block_i8" [V "wtmp_u"; ARR (V "Wu") "bpw"; FLD (IDX (V "wub4") (V "b")) "qs"]);
                                SET (V "wpu") (V "wtmp_u") ]
                              [ SET (V "wpu") (ADD (V "wui8") (MUL (V "b") (ZI 32))) ];
                            DA CT_I32 "dot2" [2%nat];
                            EX (CALL "ptlf_dot32_u8_i8_x2" [V "dot2"; V "xp"; V "wpg"; V "wpu"; IDX (V "wgqs") (V "b"); IDX (V "wuqs") (V "b")]);
                            EX (CALL "ptlf_bucket_add" [ADR (V "bag"); IDX (V "dot2") (ZI 0); IDX (V "wgsc") (V "b"); V "xs"; V "mant"]);
                            EX (CALL "ptlf_bucket_add" [ADR (V "bau"); IDX (V "dot2") (ZI 1); IDX (V "wusc") (V "b"); V "xs"; V "mant"]) ] ] ];
                EX (CALL "ptlf_bucket_add_corr_row" [ADR (V "bag"); V "Wg"; CAST CT_Size (V "r"); V "hxu8"; V "hxsc"; V "mant"]);
                EX (CALL "ptlf_bucket_add_corr_row" [ADR (V "bau"); V "Wu"; CAST CT_Size (V "r"); V "hxu8"; V "hxsc"; V "mant"]);
                DECL CT_U16 "g_val" (CALL "p16_mul" [V "sg_eff"; CALL "ptlf_bucket_finish" [ADR (V "bag")]]);
                DECL CT_U16 "u_val" (CALL "p16_mul" [V "su_eff"; CALL "ptlf_bucket_finish" [ADR (V "bau")]]);
                IF1 (V "s_rms")
                  [ SET (V "g_val") (CALL "p16_mul" [IDX (V "s_rms") (V "t"); V "g_val"]);
                    SET (V "u_val") (CALL "p16_mul" [IDX (V "s_rms") (V "t"); V "u_val"]) ];
                SET (IDX (CAST p_u16 (ARR (V "dst") "data")) (ADD (MUL (CAST CT_Size (V "t")) (V "n_rows")) (CAST CT_Size (V "r"))))
                    (TERN (V "use_geglu") (CALL "p16_geglu" [V "g_val"; V "u_val"]) (CALL "p16_swiglu" [V "g_val"; V "u_val"])) ] ]
      ];
    FN p_ten "ptlf_graph_ffn_glu_fused" [(p_ctx, "ctx"); (P ty_layer, "ly"); (p_ten, "x_m7"); (p_ten, "s_rms")]
      [ DECL p_ten "shape" (CALL "ggml_new_tensor_2d" [V "ctx"; V "GGML_TYPE_PTLF16"; CAST CT_I64 (FLD (ARR (V "ly") "w_gate") "n_rows"); IDX (ARR (V "x_m7") "ne") (ZI 1)]);
        RET (CALL "ggml_map_custom3" [V "ctx"; V "shape"; V "x_m7"; V "s_rms"; V "ptlf_graph_ffn_glu_fused_op"; V "GGML_N_TASKS_MAX"; V "ly"]) ];
    CD_Comment "Single-pass block-contiguous QKV + bias projection over shared x_m7 (ptlf_graph_attn.v: qkv_fused_split_eq)";
    FN CT_Void "ptlf_graph_qkv_fused_op"
      [(p_ten, "dst"); (cp_ten, "shape"); (cp_ten, "x_m7"); (cp_ten, "s_rms_t"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ VUSE "shape";
        CDECL (CP ty_layer) "ly" (CAST (CP ty_layer) (V "userdata"));
        CDECL CT_I64 "nq" (CAST CT_I64 (FLD (ARR (V "ly") "wq") "n_rows"));
        CDECL CT_I64 "nk" (CAST CT_I64 (FLD (ARR (V "ly") "wk") "n_rows"));
        CDECL CT_I64 "nv" (CAST CT_I64 (FLD (ARR (V "ly") "wv") "n_rows"));
        CDECL CT_I64 "n_tot" (ADD (ADD (V "nq") (V "nk")) (V "nv"));
        CDECL CT_I64 "n_tokens" (IDX (ARR (V "x_m7") "ne") (ZI 1));
        CDECL cp_u16 "s_rms" (CAST cp_u16 (ARR (V "s_rms_t") "data"));
        CDECL cp_i32 "mant" (CALL "p16_mant_table" []);
        CDECL CT_U16 "had5_scale" (ZI 16470);
        CDECL CT_I64 "r0" (DIV (MUL (V "n_tot") (V "ith")) (V "nth"));
        CDECL CT_I64 "r1" (DIV (MUL (V "n_tot") (ADD (V "ith") (ZI 1))) (V "nth"));
        DECL p_u16 "dst_q" (CAST p_u16 (ARR (V "dst") "data"));
        DECL p_u16 "dst_k" (ADD (V "dst_q") (MUL (CAST CT_Size (V "nq")) (CAST CT_Size (V "n_tokens"))));
        DECL p_u16 "dst_v" (ADD (V "dst_k") (MUL (CAST CT_Size (V "nk")) (CAST CT_Size (V "n_tokens"))));
        CS_IfDef "defined(PTLF_HAVE_CUDA)"
          [ IF1 (LAND (NE (FLD (ARR (V "ly") "wq") "qs_i8") (V "NULL"))
                      (LAND (NE (FLD (ARR (V "ly") "wk") "qs_i8") (V "NULL"))
                            (LAND (NE (FLD (ARR (V "ly") "wv") "qs_i8") (V "NULL")) (CALL "ptlf_cuda_enabled" []))))
              [ IF1 (GT (V "ith") (ZI 0)) [RETV];
                CDECL CT_Size "nb_c" (FLD (ARR (V "ly") "wq") "n_blocks_per_row");
                CDECL CT_Size "stride_c" (CALL "ptlf_m7_packed_stride" [FLD (ARR (V "ly") "wq") "n_cols"]);
                CDECL CT_Size "nt_sz" (CAST CT_Size (V "n_tokens"));
                DECL p_i8 "x_i8_cu" (CAST p_i8 (CALL "malloc" [MUL (MUL (V "nt_sz") (V "nb_c")) (ZI 32)]));
                DECL p_u16 "x_sc_cu" (CAST p_u16 (CALL "malloc" [MUL (MUL (V "nt_sz") (V "nb_c")) (SZ CT_U16)]));
                IF1 (LAND (V "x_i8_cu") (V "x_sc_cu"))
                  [ FOR_INC CT_Size "tc" (ZI 0) (V "nt_sz")
                      [ CDECL cp_u8 "base_c" (ADD (CAST cp_u8 (ARR (V "x_m7") "data")) (MUL (V "tc") (V "stride_c")));
                        CDECL cp_u8 "xu_c" (CALL "ptlf_m7_tok_u8" [V "base_c"; V "nb_c"]);
                        CDECL cp_u16 "xs_c" (CALL "ptlf_m7_tok_scales" [V "base_c"; V "nb_c"]);
                        DECL p_i8 "di_c" (ADD (V "x_i8_cu") (MUL (MUL (V "tc") (V "nb_c")) (ZI 32)));
                        FOR_INC CT_Size "ic" (ZI 0) (MUL (V "nb_c") (ZI 32))
                          [ SET (IDX (V "di_c") (V "ic")) (CAST CT_I8 (BXOR (IDX (V "xu_c") (V "ic")) (ZU 128))) ];
                        EX (CALL "memcpy" [ADD (V "x_sc_cu") (MUL (V "tc") (V "nb_c")); V "xs_c"; MUL (V "nb_c") (SZ CT_U16)]) ];
                    DECL CT_Int "ok_q" (CALL "ptlf_cuda_m_gemm_run"
                      [ V "dst_q"; FLD (ARR (V "ly") "wq") "qs_i8"; FLD (ARR (V "ly") "wq") "scales"; FLD (ARR (V "ly") "wq") "row_scales";
                        V "x_i8_cu"; V "x_sc_cu"; FLD (ARR (V "ly") "wq") "s_T"; V "had5_scale";
                        CAST CT_U32 (V "nq"); CAST CT_U32 (V "n_tokens"); CAST CT_U32 (V "nb_c") ]);
                    DECL CT_Int "ok_k" (TERN (V "ok_q") (CALL "ptlf_cuda_m_gemm_run"
                      [ V "dst_k"; FLD (ARR (V "ly") "wk") "qs_i8"; FLD (ARR (V "ly") "wk") "scales"; FLD (ARR (V "ly") "wk") "row_scales";
                        V "x_i8_cu"; V "x_sc_cu"; FLD (ARR (V "ly") "wk") "s_T"; V "had5_scale";
                        CAST CT_U32 (V "nk"); CAST CT_U32 (V "n_tokens"); CAST CT_U32 (V "nb_c") ]) (ZI 0));
                    DECL CT_Int "ok_v" (TERN (V "ok_k") (CALL "ptlf_cuda_m_gemm_run"
                      [ V "dst_v"; FLD (ARR (V "ly") "wv") "qs_i8"; FLD (ARR (V "ly") "wv") "scales"; FLD (ARR (V "ly") "wv") "row_scales";
                        V "x_i8_cu"; V "x_sc_cu"; FLD (ARR (V "ly") "wv") "s_T"; V "had5_scale";
                        CAST CT_U32 (V "nv"); CAST CT_U32 (V "n_tokens"); CAST CT_U32 (V "nb_c") ]) (ZI 0));
                    EX (CALL "free" [V "x_i8_cu"]); EX (CALL "free" [V "x_sc_cu"]);
                    IF1 (V "ok_v")
                      [ FOR_INC CT_Size "tc" (ZI 0) (V "nt_sz")
                          [ CDECL CT_U16 "sr_c" (TERN (V "s_rms") (IDX (V "s_rms") (V "tc")) (V "PTLF_ONE16"));
                            DECL p_u16 "pq" (ADD (V "dst_q") (MUL (V "tc") (CAST CT_Size (V "nq"))));
                            DECL p_u16 "pk" (ADD (V "dst_k") (MUL (V "tc") (CAST CT_Size (V "nk"))));
                            DECL p_u16 "pv" (ADD (V "dst_v") (MUL (V "tc") (CAST CT_Size (V "nv"))));
                            FOR_INC CT_Size "rc" (ZI 0) (CAST CT_Size (V "nq"))
                              [ DECL CT_U16 "v" (TERN (V "s_rms") (CALL "p16_mul" [V "sr_c"; IDX (V "pq") (V "rc")]) (IDX (V "pq") (V "rc")));
                                IF1 (ARR (V "ly") "bq") [SET (V "v") (CALL "p16_add" [V "v"; IDX (ARR (V "ly") "bq") (V "rc")])];
                                SET (IDX (V "pq") (V "rc")) (V "v") ];
                            FOR_INC CT_Size "rc" (ZI 0) (CAST CT_Size (V "nk"))
                              [ DECL CT_U16 "v" (TERN (V "s_rms") (CALL "p16_mul" [V "sr_c"; IDX (V "pk") (V "rc")]) (IDX (V "pk") (V "rc")));
                                IF1 (ARR (V "ly") "bk") [SET (V "v") (CALL "p16_add" [V "v"; IDX (ARR (V "ly") "bk") (V "rc")])];
                                SET (IDX (V "pk") (V "rc")) (V "v") ];
                            FOR_INC CT_Size "rc" (ZI 0) (CAST CT_Size (V "nv"))
                              [ DECL CT_U16 "v" (TERN (V "s_rms") (CALL "p16_mul" [V "sr_c"; IDX (V "pv") (V "rc")]) (IDX (V "pv") (V "rc")));
                                IF1 (ARR (V "ly") "bv") [SET (V "v") (CALL "p16_add" [V "v"; IDX (ARR (V "ly") "bv") (V "rc")])];
                                SET (IDX (V "pv") (V "rc")) (V "v") ] ];
                        RETV ] ];
                EX (CALL "free" [V "x_i8_cu"]); EX (CALL "free" [V "x_sc_cu"]) ] ] [];
        DECL CT_I64 "rg" (V "r0");
        FOR_ CS_Skip (LT (V "rg") (V "r1")) CS_Skip
          [ DECL (CP ty_qt) "W" (V "NULL");
            DECL cp_u16 "bias" (V "NULL");
            DECL p_u16 "out_base" (V "NULL");
            DECL CT_Size "out_stride" (ZI 0);
            DECL CT_Size "lr" (ZI 0);
            IF2 (LT (V "rg") (V "nq"))
              [ SET (V "W") (ADR (ARR (V "ly") "wq"));
                SET (V "bias") (ARR (V "ly") "bq");
                SET (V "out_base") (V "dst_q");
                SET (V "out_stride") (CAST CT_Size (V "nq"));
                SET (V "lr") (CAST CT_Size (V "rg")) ]
              [ IF2 (LT (V "rg") (ADD (V "nq") (V "nk")))
                  [ SET (V "W") (ADR (ARR (V "ly") "wk"));
                    SET (V "bias") (ARR (V "ly") "bk");
                    SET (V "out_base") (V "dst_k");
                    SET (V "out_stride") (CAST CT_Size (V "nk"));
                    SET (V "lr") (CAST CT_Size (SUB (V "rg") (V "nq"))) ]
                  [ SET (V "W") (ADR (ARR (V "ly") "wv"));
                    SET (V "bias") (ARR (V "ly") "bv");
                    SET (V "out_base") (V "dst_v");
                    SET (V "out_stride") (CAST CT_Size (V "nv"));
                    SET (V "lr") (CAST CT_Size (SUB (V "rg") (ADD (V "nq") (V "nk")))) ] ];
            CDECL CT_Size "nb" (ARR (V "W") "n_blocks_per_row");
            CDECL CT_Size "nb_pow2" (TERN (ARR (V "W") "nb_pow2") (ARR (V "W") "nb_pow2") (CALL "ptlf_nb_pow2" [V "nb"; V "NULL"]));
            CDECL CT_Int "is_u4" (LAND (EQ (ARR (V "W") "wblks") (V "NULL")) (LAND (EQ (ARR (V "W") "qs_i8") (V "NULL")) (LOR (NE (ARR (V "W") "wblks4") (V "NULL")) (NE (ARR (V "W") "blocks4") (V "NULL")))));
            CDECL CT_Size "stride" (CALL "ptlf_m7_packed_stride" [ARR (V "W") "n_cols"]);
            IF2 (LAND (LE (ADD (V "rg") (ZI 4)) (V "r1")) (LE (ADD (V "lr") (ZI 4)) (ARR (V "W") "n_rows")))
              [ DA cp_i8 "wi8" [4%nat];
                DA (CP ty_blk4) "wb4" [4%nat];
                DA cp_u16 "wsc" [4%nat];
                DA cp_i16 "wqs" [4%nat];
                DA CT_U16 "s_row_eff" [4%nat];
                FOR_INC CT_Int "ri" (ZI 0) (ZI 4)
                  [ CDECL CT_Size "rr" (ADD (V "lr") (CAST CT_Size (V "ri")));
                    SET (IDX (V "wi8") (V "ri")) (TERN (ARR (V "W") "qs_i8")  (ADD (ARR (V "W") "qs_i8")  (MUL (MUL (V "rr") (V "nb")) (ZI 32))) (V "NULL"));
                    SET (IDX (V "wb4") (V "ri")) (TERN (ARR (V "W") "blocks4") (ADD (ARR (V "W") "blocks4") (MUL (V "rr") (V "nb"))) (V "NULL"));
                    SET (IDX (V "wsc") (V "ri")) (TERN (ARR (V "W") "scales") (ADD (ARR (V "W") "scales") (MUL (V "rr") (V "nb"))) (V "NULL"));
                    SET (IDX (V "wqs") (V "ri")) (TERN (ARR (V "W") "qsums")  (ADD (ARR (V "W") "qsums")  (MUL (V "rr") (V "nb"))) (V "NULL"));
                    SET (IDX (V "s_row_eff") (V "ri")) (CALL "p16_mul" [CALL "p16_mul" [ARR (V "W") "s_T"; IDX (ARR (V "W") "row_scales") (V "rr")]; V "had5_scale"]) ];
                DECL CT_I64 "t" (ZI 0);
                FOR_ CS_Skip (LE (ADD (V "t") (ZI 4)) (V "n_tokens")) (SET_ADD (V "t") (ZI 4))
                  [ DA cp_u8  "xu8"  [4%nat];
                    DA cp_u16 "xsc"  [4%nat];
                    DA cp_u8  "hxu8" [4%nat];
                    DA cp_u16 "hxsc" [4%nat];
                    DA ty_acc4 "acc" [4%nat];
                    FOR_INC CT_Int "ti" (ZI 0) (ZI 4)
                      [ DECL p_u8 "base" (ADD (CAST p_u8 (ARR (V "x_m7") "data")) (MUL (CAST CT_Size (ADD (V "t") (V "ti"))) (V "stride")));
                        SET (IDX (V "xu8")  (V "ti")) (CALL "ptlf_m7_tok_u8" [V "base"; V "nb"]);
                        SET (IDX (V "xsc")  (V "ti")) (CALL "ptlf_m7_tok_scales" [V "base"; V "nb"]);
                        SET (IDX (V "hxu8") (V "ti")) (CALL "ptlf_m7_tok_hxu8" [V "base"; V "nb"]);
                        SET (IDX (V "hxsc") (V "ti")) (CALL "ptlf_m7_tok_hxscales" [V "base"; V "nb"; V "nb_pow2"]);
                        EX (CALL "ptlf_acc4_init" [ADR (IDX (V "acc") (V "ti"))]) ];
                    IF2 (LAND (NOT (V "is_u4")) (NE (ARR (V "W") "wblks") (V "NULL")))
                      [ CDECL (CP ty_wblk) "wb0" (ADD (ARR (V "W") "wblks") (MUL (V "lr") (V "nb")));
                        CDECL (CP ty_wblk) "wb1" (ADD (V "wb0") (V "nb"));
                        CDECL (CP ty_wblk) "wb2" (ADD (V "wb1") (V "nb"));
                        CDECL (CP ty_wblk) "wb3" (ADD (V "wb2") (V "nb"));
                        FOR_INC CT_Size "b" (ZI 0) (V "nb")
                          [ FOR_INC CT_Int "ti" (ZI 0) (ZI 4)
                              [ CDECL CT_U16 "xst" (IDX (IDX (V "xsc") (V "ti")) (V "b"));
                                IF1 (EQ (V "xst") (ZI 0)) [CS_Continue];
                                DA CT_I32 "dot4" [4%nat];
                                EX (CALL "ptlf_dot32_u8_i8_x4"
                                      [ V "dot4"; ADD (IDX (V "xu8") (V "ti")) (MUL (V "b") (ZI 32));
                                        FLD (IDX (V "wb0") (V "b")) "qs"; FLD (IDX (V "wb1") (V "b")) "qs";
                                        FLD (IDX (V "wb2") (V "b")) "qs"; FLD (IDX (V "wb3") (V "b")) "qs";
                                        FLD (IDX (V "wb0") (V "b")) "qsum"; FLD (IDX (V "wb1") (V "b")) "qsum";
                                        FLD (IDX (V "wb2") (V "b")) "qsum"; FLD (IDX (V "wb3") (V "b")) "qsum" ]);
                                EX (CALL "ptlf_acc4_merge_dots"
                                      [ ADR (IDX (V "acc") (V "ti")); V "dot4";
                                        FLD (IDX (V "wb0") (V "b")) "scale"; FLD (IDX (V "wb1") (V "b")) "scale";
                                        FLD (IDX (V "wb2") (V "b")) "scale"; FLD (IDX (V "wb3") (V "b")) "scale";
                                        V "xst" ]) ] ] ]
                      [ IF2 (NE (ARR (V "W") "wblks4") (V "NULL"))
                          [ CDECL (CP ty_wblk4) "w4_0" (ADD (ARR (V "W") "wblks4") (MUL (V "lr") (V "nb")));
                            CDECL (CP ty_wblk4) "w4_1" (ADD (V "w4_0") (V "nb"));
                            CDECL (CP ty_wblk4) "w4_2" (ADD (V "w4_1") (V "nb"));
                            CDECL (CP ty_wblk4) "w4_3" (ADD (V "w4_2") (V "nb"));
                            FOR_INC CT_Size "b" (ZI 0) (V "nb")
                              [ DA CT_I8 "wtmp" [4%nat; 32%nat];
                                EX (CALL "ptlf_unpack_u4_block_i8" [IDX (V "wtmp") (ZI 0); ARR (V "W") "bpw"; FLD (IDX (V "w4_0") (V "b")) "qs"]);
                                EX (CALL "ptlf_unpack_u4_block_i8" [IDX (V "wtmp") (ZI 1); ARR (V "W") "bpw"; FLD (IDX (V "w4_1") (V "b")) "qs"]);
                                EX (CALL "ptlf_unpack_u4_block_i8" [IDX (V "wtmp") (ZI 2); ARR (V "W") "bpw"; FLD (IDX (V "w4_2") (V "b")) "qs"]);
                                EX (CALL "ptlf_unpack_u4_block_i8" [IDX (V "wtmp") (ZI 3); ARR (V "W") "bpw"; FLD (IDX (V "w4_3") (V "b")) "qs"]);
                                FOR_INC CT_Int "ti" (ZI 0) (ZI 4)
                                  [ CDECL CT_U16 "xst" (IDX (IDX (V "xsc") (V "ti")) (V "b"));
                                    IF1 (EQ (V "xst") (ZI 0)) [CS_Continue];
                                    DA CT_I32 "dot4" [4%nat];
                                    EX (CALL "ptlf_dot32_u8_i8_x4"
                                          [ V "dot4"; ADD (IDX (V "xu8") (V "ti")) (MUL (V "b") (ZI 32));
                                            IDX (V "wtmp") (ZI 0); IDX (V "wtmp") (ZI 1); IDX (V "wtmp") (ZI 2); IDX (V "wtmp") (ZI 3);
                                            FLD (IDX (V "w4_0") (V "b")) "qsum"; FLD (IDX (V "w4_1") (V "b")) "qsum";
                                            FLD (IDX (V "w4_2") (V "b")) "qsum"; FLD (IDX (V "w4_3") (V "b")) "qsum" ]);
                                    EX (CALL "ptlf_acc4_merge_dots"
                                          [ ADR (IDX (V "acc") (V "ti")); V "dot4";
                                            FLD (IDX (V "w4_0") (V "b")) "scale"; FLD (IDX (V "w4_1") (V "b")) "scale";
                                            FLD (IDX (V "w4_2") (V "b")) "scale"; FLD (IDX (V "w4_3") (V "b")) "scale";
                                            V "xst" ]) ] ] ]
                          [ FOR_INC CT_Size "b" (ZI 0) (V "nb")
                              [ DA CT_I8 "wtmp" [4%nat; 32%nat];
                                DA cp_i8 "wp" [4%nat];
                                IF2 (V "is_u4")
                                  [ FOR_INC CT_Int "ri" (ZI 0) (ZI 4)
                                      [ EX (CALL "ptlf_unpack_u4_block_i8" [IDX (V "wtmp") (V "ri"); ARR (V "W") "bpw"; FLD (IDX (IDX (V "wb4") (V "ri")) (V "b")) "qs"]);
                                        SET (IDX (V "wp") (V "ri")) (IDX (V "wtmp") (V "ri")) ] ]
                                  [ FOR_INC CT_Int "ri" (ZI 0) (ZI 4)
                                      [ SET (IDX (V "wp") (V "ri")) (ADD (IDX (V "wi8") (V "ri")) (MUL (V "b") (ZI 32))) ] ];
                                FOR_INC CT_Int "ti" (ZI 0) (ZI 4)
                                  [ CDECL CT_U16 "xst" (IDX (IDX (V "xsc") (V "ti")) (V "b"));
                                    IF1 (EQ (V "xst") (ZI 0)) [CS_Continue];
                                    DA CT_I32 "dot4" [4%nat];
                                    EX (CALL "ptlf_dot32_u8_i8_x4"
                                          [ V "dot4"; ADD (IDX (V "xu8") (V "ti")) (MUL (V "b") (ZI 32));
                                            IDX (V "wp") (ZI 0); IDX (V "wp") (ZI 1); IDX (V "wp") (ZI 2); IDX (V "wp") (ZI 3);
                                            IDX (IDX (V "wqs") (ZI 0)) (V "b"); IDX (IDX (V "wqs") (ZI 1)) (V "b");
                                            IDX (IDX (V "wqs") (ZI 2)) (V "b"); IDX (IDX (V "wqs") (ZI 3)) (V "b") ]);
                                    EX (CALL "ptlf_acc4_merge_dots"
                                          [ ADR (IDX (V "acc") (V "ti")); V "dot4";
                                            IDX (IDX (V "wsc") (ZI 0)) (V "b"); IDX (IDX (V "wsc") (ZI 1)) (V "b");
                                            IDX (IDX (V "wsc") (ZI 2)) (V "b"); IDX (IDX (V "wsc") (ZI 3)) (V "b");
                                            V "xst" ]) ] ] ] ];
                    IF1 (ARR (V "W") "corr_i8")
                      [ FOR_INC CT_Int "ti" (ZI 0) (ZI 4)
                          [ FOR_INC CT_Int "ri" (ZI 0) (ZI 4)
                              [ EX (CALL "ptlf_acc4_add_corr_row" [ADR (IDX (V "acc") (V "ti")); V "ri"; V "W"; ADD (V "lr") (CAST CT_Size (V "ri")); IDX (V "hxu8") (V "ti"); IDX (V "hxsc") (V "ti")]) ] ] ];
                    FOR_INC CT_Int "ti" (ZI 0) (ZI 4)
                      [ DA CT_U16 "out4" [4%nat];
                        EX (CALL "ptlf_acc4_finish" [V "out4"; ADR (IDX (V "acc") (V "ti"))]);
                        FOR_INC CT_Int "ri" (ZI 0) (ZI 4)
                          [ CDECL CT_Size "rr" (ADD (V "lr") (CAST CT_Size (V "ri")));
                            DECL CT_U16 "val" (CALL "p16_mul" [IDX (V "s_row_eff") (V "ri"); IDX (V "out4") (V "ri")]);
                            IF1 (V "s_rms") [SET (V "val") (CALL "p16_mul" [IDX (V "s_rms") (ADD (V "t") (V "ti")); V "val"])];
                            IF1 (V "bias")  [SET (V "val") (CALL "p16_add" [V "val"; IDX (V "bias") (V "rr")])];
                            SET (IDX (V "out_base") (ADD (MUL (CAST CT_Size (ADD (V "t") (V "ti"))) (V "out_stride")) (V "rr"))) (V "val") ] ] ];
                FOR_ CS_Skip (LT (V "t") (V "n_tokens")) (EX (INC (V "t")))
                  [ DECL p_u8 "base" (ADD (CAST p_u8 (ARR (V "x_m7") "data")) (MUL (CAST CT_Size (V "t")) (V "stride")));
                    CDECL cp_u8  "xu8"  (CALL "ptlf_m7_tok_u8" [V "base"; V "nb"]);
                    CDECL cp_u16 "xsc"  (CALL "ptlf_m7_tok_scales" [V "base"; V "nb"]);
                    CDECL cp_u8  "hxu8" (CALL "ptlf_m7_tok_hxu8" [V "base"; V "nb"]);
                    CDECL cp_u16 "hxsc" (CALL "ptlf_m7_tok_hxscales" [V "base"; V "nb"; V "nb_pow2"]);
                    CS_Decl false false ty_acc4 "acc" None;
                    EX (CALL "ptlf_acc4_init" [ADR (V "acc")]);
                    IF2 (LAND (NOT (V "is_u4")) (NE (ARR (V "W") "wblks") (V "NULL")))
                      [ CDECL (CP ty_wblk) "wb0" (ADD (ARR (V "W") "wblks") (MUL (V "lr") (V "nb")));
                        CDECL (CP ty_wblk) "wb1" (ADD (V "wb0") (V "nb"));
                        CDECL (CP ty_wblk) "wb2" (ADD (V "wb1") (V "nb"));
                        CDECL (CP ty_wblk) "wb3" (ADD (V "wb2") (V "nb"));
                        FOR_INC CT_Size "b" (ZI 0) (V "nb")
                          [ CDECL CT_U16 "xs" (IDX (V "xsc") (V "b"));
                            IF1 (EQ (V "xs") (ZI 0)) [CS_Continue];
                            CDECL cp_u8 "xp" (ADD (V "xu8") (MUL (V "b") (ZI 32)));
                            DA CT_I32 "dot4" [4%nat];
                            EX (CALL "ptlf_dot32_u8_i8_x4"
                                  [ V "dot4"; V "xp";
                                    FLD (IDX (V "wb0") (V "b")) "qs"; FLD (IDX (V "wb1") (V "b")) "qs";
                                    FLD (IDX (V "wb2") (V "b")) "qs"; FLD (IDX (V "wb3") (V "b")) "qs";
                                    FLD (IDX (V "wb0") (V "b")) "qsum"; FLD (IDX (V "wb1") (V "b")) "qsum";
                                    FLD (IDX (V "wb2") (V "b")) "qsum"; FLD (IDX (V "wb3") (V "b")) "qsum" ]);
                            EX (CALL "ptlf_acc4_merge_dots"
                                  [ ADR (V "acc"); V "dot4";
                                    FLD (IDX (V "wb0") (V "b")) "scale"; FLD (IDX (V "wb1") (V "b")) "scale";
                                    FLD (IDX (V "wb2") (V "b")) "scale"; FLD (IDX (V "wb3") (V "b")) "scale";
                                    V "xs" ]) ] ]
                      [ IF2 (NE (ARR (V "W") "wblks4") (V "NULL"))
                          [ CDECL (CP ty_wblk4) "w4_0" (ADD (ARR (V "W") "wblks4") (MUL (V "lr") (V "nb")));
                            CDECL (CP ty_wblk4) "w4_1" (ADD (V "w4_0") (V "nb"));
                            CDECL (CP ty_wblk4) "w4_2" (ADD (V "w4_1") (V "nb"));
                            CDECL (CP ty_wblk4) "w4_3" (ADD (V "w4_2") (V "nb"));
                            FOR_INC CT_Size "b" (ZI 0) (V "nb")
                              [ CDECL CT_U16 "xs" (IDX (V "xsc") (V "b"));
                                IF1 (EQ (V "xs") (ZI 0)) [CS_Continue];
                                CDECL cp_u8 "xp" (ADD (V "xu8") (MUL (V "b") (ZI 32)));
                                DA CT_I8 "wtmp" [4%nat; 32%nat];
                                EX (CALL "ptlf_unpack_u4_block_i8" [IDX (V "wtmp") (ZI 0); ARR (V "W") "bpw"; FLD (IDX (V "w4_0") (V "b")) "qs"]);
                                EX (CALL "ptlf_unpack_u4_block_i8" [IDX (V "wtmp") (ZI 1); ARR (V "W") "bpw"; FLD (IDX (V "w4_1") (V "b")) "qs"]);
                                EX (CALL "ptlf_unpack_u4_block_i8" [IDX (V "wtmp") (ZI 2); ARR (V "W") "bpw"; FLD (IDX (V "w4_2") (V "b")) "qs"]);
                                EX (CALL "ptlf_unpack_u4_block_i8" [IDX (V "wtmp") (ZI 3); ARR (V "W") "bpw"; FLD (IDX (V "w4_3") (V "b")) "qs"]);
                                DA CT_I32 "dot4" [4%nat];
                                EX (CALL "ptlf_dot32_u8_i8_x4"
                                      [ V "dot4"; V "xp";
                                        IDX (V "wtmp") (ZI 0); IDX (V "wtmp") (ZI 1); IDX (V "wtmp") (ZI 2); IDX (V "wtmp") (ZI 3);
                                        FLD (IDX (V "w4_0") (V "b")) "qsum"; FLD (IDX (V "w4_1") (V "b")) "qsum";
                                        FLD (IDX (V "w4_2") (V "b")) "qsum"; FLD (IDX (V "w4_3") (V "b")) "qsum" ]);
                                EX (CALL "ptlf_acc4_merge_dots"
                                      [ ADR (V "acc"); V "dot4";
                                        FLD (IDX (V "w4_0") (V "b")) "scale"; FLD (IDX (V "w4_1") (V "b")) "scale";
                                        FLD (IDX (V "w4_2") (V "b")) "scale"; FLD (IDX (V "w4_3") (V "b")) "scale";
                                        V "xs" ]) ] ]
                          [ FOR_INC CT_Size "b" (ZI 0) (V "nb")
                              [ CDECL CT_U16 "xs" (IDX (V "xsc") (V "b"));
                                IF1 (EQ (V "xs") (ZI 0)) [CS_Continue];
                                CDECL cp_u8 "xp" (ADD (V "xu8") (MUL (V "b") (ZI 32)));
                                DA CT_I8 "wtmp" [4%nat; 32%nat];
                                DA cp_i8 "wp" [4%nat];
                                IF2 (V "is_u4")
                                  [ FOR_INC CT_Int "ri" (ZI 0) (ZI 4)
                                      [ EX (CALL "ptlf_unpack_u4_block_i8" [IDX (V "wtmp") (V "ri"); ARR (V "W") "bpw"; FLD (IDX (IDX (V "wb4") (V "ri")) (V "b")) "qs"]);
                                        SET (IDX (V "wp") (V "ri")) (IDX (V "wtmp") (V "ri")) ] ]
                                  [ FOR_INC CT_Int "ri" (ZI 0) (ZI 4)
                                      [ SET (IDX (V "wp") (V "ri")) (ADD (IDX (V "wi8") (V "ri")) (MUL (V "b") (ZI 32))) ] ];
                                DA CT_I32 "dot4" [4%nat];
                                EX (CALL "ptlf_dot32_u8_i8_x4"
                                      [ V "dot4"; V "xp";
                                        IDX (V "wp") (ZI 0); IDX (V "wp") (ZI 1); IDX (V "wp") (ZI 2); IDX (V "wp") (ZI 3);
                                        IDX (IDX (V "wqs") (ZI 0)) (V "b"); IDX (IDX (V "wqs") (ZI 1)) (V "b");
                                        IDX (IDX (V "wqs") (ZI 2)) (V "b"); IDX (IDX (V "wqs") (ZI 3)) (V "b") ]);
                                EX (CALL "ptlf_acc4_merge_dots"
                                      [ ADR (V "acc"); V "dot4";
                                        IDX (IDX (V "wsc") (ZI 0)) (V "b"); IDX (IDX (V "wsc") (ZI 1)) (V "b");
                                        IDX (IDX (V "wsc") (ZI 2)) (V "b"); IDX (IDX (V "wsc") (ZI 3)) (V "b");
                                        V "xs" ]) ] ] ];
                    IF1 (ARR (V "W") "corr_i8")
                      [ FOR_INC CT_Int "ri" (ZI 0) (ZI 4)
                          [ EX (CALL "ptlf_acc4_add_corr_row" [ADR (V "acc"); V "ri"; V "W"; ADD (V "lr") (CAST CT_Size (V "ri")); V "hxu8"; V "hxsc"]) ] ];
                    DA CT_U16 "out4" [4%nat];
                    EX (CALL "ptlf_acc4_finish" [V "out4"; ADR (V "acc")]);
                    FOR_INC CT_Int "ri" (ZI 0) (ZI 4)
                      [ CDECL CT_Size "rr" (ADD (V "lr") (CAST CT_Size (V "ri")));
                        DECL CT_U16 "val" (CALL "p16_mul" [IDX (V "s_row_eff") (V "ri"); IDX (V "out4") (V "ri")]);
                        IF1 (V "s_rms") [SET (V "val") (CALL "p16_mul" [IDX (V "s_rms") (V "t"); V "val"])];
                        IF1 (V "bias")  [SET (V "val") (CALL "p16_add" [V "val"; IDX (V "bias") (V "rr")])];
                        SET (IDX (V "out_base") (ADD (MUL (CAST CT_Size (V "t")) (V "out_stride")) (V "rr"))) (V "val") ] ];
                SET_ADD (V "rg") (ZI 4) ]
              [ CDECL cp_i8 "wi8" (TERN (ARR (V "W") "qs_i8")  (ADD (ARR (V "W") "qs_i8")  (MUL (MUL (V "lr") (V "nb")) (ZI 32))) (V "NULL"));
                CDECL (CP ty_blk4) "wb4" (TERN (ARR (V "W") "blocks4") (ADD (ARR (V "W") "blocks4") (MUL (V "lr") (V "nb"))) (V "NULL"));
                CDECL cp_u16 "wsc" (TERN (ARR (V "W") "scales") (ADD (ARR (V "W") "scales") (MUL (V "lr") (V "nb"))) (V "NULL"));
                CDECL cp_i16 "wqs" (TERN (ARR (V "W") "qsums")  (ADD (ARR (V "W") "qsums")  (MUL (V "lr") (V "nb"))) (V "NULL"));
                CDECL (CP ty_wblk) "wbr" (TERN (ARR (V "W") "wblks") (ADD (ARR (V "W") "wblks") (MUL (V "lr") (V "nb"))) (V "NULL"));
                CDECL (CP ty_wblk4) "w4r" (TERN (ARR (V "W") "wblks4") (ADD (ARR (V "W") "wblks4") (MUL (V "lr") (V "nb"))) (V "NULL"));
                CDECL CT_U16 "s_row_eff" (CALL "p16_mul" [CALL "p16_mul" [ARR (V "W") "s_T"; IDX (ARR (V "W") "row_scales") (V "lr")]; V "had5_scale"]);
                FOR_INC CT_I64 "t" (ZI 0) (V "n_tokens")
                  [ DECL p_u8 "base" (ADD (CAST p_u8 (ARR (V "x_m7") "data")) (MUL (CAST CT_Size (V "t")) (V "stride")));
                    CDECL cp_u8  "xu8"  (CALL "ptlf_m7_tok_u8" [V "base"; V "nb"]);
                    CDECL cp_u16 "xsc"  (CALL "ptlf_m7_tok_scales" [V "base"; V "nb"]);
                    CDECL cp_u8  "hxu8" (CALL "ptlf_m7_tok_hxu8" [V "base"; V "nb"]);
                    CDECL cp_u16 "hxsc" (CALL "ptlf_m7_tok_hxscales" [V "base"; V "nb"; V "nb_pow2"]);
                    CS_Decl false false ty_bacc "ba" None;
                    EX (CALL "ptlf_bucket_init" [ADR (V "ba")]);
                    IF2 (LAND (NOT (V "is_u4")) (NE (V "wbr") (V "NULL")))
                      [ FOR_INC CT_Size "b" (ZI 0) (V "nb")
                          [ CDECL CT_U16 "xs" (IDX (V "xsc") (V "b"));
                            IF1 (EQ (V "xs") (ZI 0)) [CS_Continue];
                            DECL CT_I32 "dot" (CALL "ptlf_dot32_u8_i8_vec" [ADD (V "xu8") (MUL (V "b") (ZI 32)); FLD (IDX (V "wbr") (V "b")) "qs"; FLD (IDX (V "wbr") (V "b")) "qsum"]);
                            EX (CALL "ptlf_bucket_add" [ADR (V "ba"); V "dot"; FLD (IDX (V "wbr") (V "b")) "scale"; V "xs"; V "mant"]) ] ]
                      [ IF2 (NE (V "w4r") (V "NULL"))
                          [ FOR_INC CT_Size "b" (ZI 0) (V "nb")
                              [ CDECL CT_U16 "xs" (IDX (V "xsc") (V "b"));
                                IF1 (EQ (V "xs") (ZI 0)) [CS_Continue];
                                DA CT_I8 "wtmp" [32%nat];
                                EX (CALL "ptlf_unpack_u4_block_i8" [V "wtmp"; ARR (V "W") "bpw"; FLD (IDX (V "w4r") (V "b")) "qs"]);
                                DECL CT_I32 "dot" (CALL "ptlf_dot32_u8_i8_vec" [ADD (V "xu8") (MUL (V "b") (ZI 32)); V "wtmp"; FLD (IDX (V "w4r") (V "b")) "qsum"]);
                                EX (CALL "ptlf_bucket_add" [ADR (V "ba"); V "dot"; FLD (IDX (V "w4r") (V "b")) "scale"; V "xs"; V "mant"]) ] ]
                          [ FOR_INC CT_Size "b" (ZI 0) (V "nb")
                              [ CDECL CT_U16 "xs" (IDX (V "xsc") (V "b"));
                                IF1 (EQ (V "xs") (ZI 0)) [CS_Continue];
                                DA CT_I8 "wtmp" [32%nat];
                                DECL cp_i8 "wp" (V "NULL");
                                IF2 (V "is_u4")
                                  [ EX (CALL "ptlf_unpack_u4_block_i8" [V "wtmp"; ARR (V "W") "bpw"; FLD (IDX (V "wb4") (V "b")) "qs"]);
                                    SET (V "wp") (V "wtmp") ]
                                  [ SET (V "wp") (ADD (V "wi8") (MUL (V "b") (ZI 32))) ];
                                DECL CT_I32 "dot" (CALL "ptlf_dot32_u8_i8_vec" [ADD (V "xu8") (MUL (V "b") (ZI 32)); V "wp"; IDX (V "wqs") (V "b")]);
                                EX (CALL "ptlf_bucket_add" [ADR (V "ba"); V "dot"; IDX (V "wsc") (V "b"); V "xs"; V "mant"]) ] ] ];
                    EX (CALL "ptlf_bucket_add_corr_row" [ADR (V "ba"); V "W"; V "lr"; V "hxu8"; V "hxsc"; V "mant"]);
                    DECL CT_U16 "val" (CALL "p16_mul" [V "s_row_eff"; CALL "ptlf_bucket_finish" [ADR (V "ba")]]);
                    IF1 (V "s_rms") [SET (V "val") (CALL "p16_mul" [IDX (V "s_rms") (V "t"); V "val"])];
                    IF1 (V "bias")  [SET (V "val") (CALL "p16_add" [V "val"; IDX (V "bias") (V "lr")])];
                    SET (IDX (V "out_base") (ADD (MUL (CAST CT_Size (V "t")) (V "out_stride")) (V "lr"))) (V "val") ];
                SET_ADD (V "rg") (ZI 1) ] ]
      ];
    FN p_ten "ptlf_graph_qkv_fused" [(p_ctx, "ctx"); (P ty_layer, "ly"); (p_ten, "x_m7"); (p_ten, "s_rms")]
      [ CDECL CT_I64 "n_tot" (ADD (ADD (CAST CT_I64 (FLD (ARR (V "ly") "wq") "n_rows"))
                                       (CAST CT_I64 (FLD (ARR (V "ly") "wk") "n_rows")))
                                  (CAST CT_I64 (FLD (ARR (V "ly") "wv") "n_rows")));
        DECL p_ten "shape" (CALL "ggml_new_tensor_1d" [V "ctx"; V "GGML_TYPE_PTLF16"; MUL (V "n_tot") (IDX (ARR (V "x_m7") "ne") (ZI 1))]);
        RET (CALL "ggml_map_custom3" [V "ctx"; V "shape"; V "x_m7"; V "s_rms"; V "ptlf_graph_qkv_fused_op"; V "GGML_N_TASKS_MAX"; V "ly"]) ];
    CD_Comment "Gather arbitrary output rows selected by out_ids (works on both m7 I8 and PTLF16 2D tensors)";
    FN CT_Void "ptlf_graph_gather_rows_op"
      [(p_ten, "dst"); (cp_ten, "shape"); (cp_ten, "src"); (cp_ten, "t_out_ids"); (CT_Int, "ith"); (CT_Int, "nth"); (p_void, "userdata")]
      [ VUSE "shape"; VUSE "userdata";
        CDECL CT_I64 "n_out" (IDX (ARR (V "dst") "ne") (ZI 1));
        CDECL CT_I64 "n_src" (IDX (ARR (V "src") "ne") (ZI 1));
        CDECL CT_Size "row_bytes" (IDX (ARR (V "dst") "nb") (ZI 1));
        CDECL CT_Size "src_stride" (IDX (ARR (V "src") "nb") (ZI 1));
        CDECL cp_i32 "ids" (CAST cp_i32 (ARR (V "t_out_ids") "data"));
        CDECL CT_I64 "o0" (DIV (MUL (V "n_out") (CAST CT_I64 (V "ith"))) (CAST CT_I64 (V "nth")));
        CDECL CT_I64 "o1" (DIV (MUL (V "n_out") (CAST CT_I64 (ADD (V "ith") (ZI 1)))) (CAST CT_I64 (V "nth")));
        FOR_INC CT_I64 "o" (V "o0") (V "o1")
          [ DECL CT_I32 "idx" (IDX (V "ids") (V "o"));
            IF1 (LOR (LT (V "idx") (ZI 0)) (GE (CAST CT_I64 (V "idx")) (V "n_src")))
              [ SET (V "idx") (ZI 0) ];
            EX (CALL "memcpy"
                  [ ADD (CAST p_u8 (ARR (V "dst") "data")) (MUL (CAST CT_Size (V "o")) (V "row_bytes"));
                    ADD (CAST cp_u8 (ARR (V "src") "data")) (MUL (CAST CT_Size (V "idx")) (V "src_stride"));
                    V "row_bytes" ]) ]
      ];
    FN p_ten "ptlf_graph_gather_rows" [(p_ctx, "ctx"); (p_ten, "src"); (p_ten, "t_out_ids")]
      [ DECL p_ten "shape" (CALL "ggml_new_tensor_2d" [V "ctx"; ARR (V "src") "type"; IDX (ARR (V "src") "ne") (ZI 0); IDX (ARR (V "t_out_ids") "ne") (ZI 0)]);
        RET (CALL "ggml_map_custom3" [V "ctx"; V "shape"; V "src"; V "t_out_ids"; V "ptlf_graph_gather_rows_op"; V "GGML_N_TASKS_MAX"; V "NULL"]) ];
    CD_Comment "Full LLaMA/Qwen2/Qwen3/Gemma3n/Gemma4/MoE ggml_cgraph builder using Coq-emitted PTLF ops";
    FN p_ten "ptlf_llama_build_graph"
      [(p_ctx, "ctx"); (P ty_model, "pm"); (p_ten, "t_tokens"); (p_ten, "t_pos"); (p_ten, "t_out_ids"); (CT_I64, "n_tokens"); (CT_I64, "n_outputs")]
      [ CDECL CT_Int "has_altup" (LAND (GT (ARR (V "pm") "n_altup") (ZI 1)) (NE (FLD (ARR (V "pm") "altup_proj_raw") "data") (V "NULL")));
        CDECL CT_Int "has_ple"   (LAND (NE (ARR (V "pm") "per_layer_tok_embd") (V "NULL")) (GT (ARR (V "pm") "n_embd_per_layer") (ZI 0)));
        DECL CT_Int "need_p16" (V "has_ple");
        FOR_INC CT_Int "l" (ZI 0) (ARR (V "pm") "n_layer")
          [ IF1 (LOR (FLD (FLD (IDX (ARR (V "pm") "layers") (V "l")) "laurel_l_raw") "data") (FLD (IDX (ARR (V "pm") "layers") (V "l")) "out_scale"))
              [ SET (V "need_p16") (ZI 1) ] ];
        DECL p_ten "x0_p16" (TERN (LOR (V "has_altup") (V "need_p16")) (CALL "ptlf_graph_embed_p16" [V "ctx"; V "pm"; V "t_tokens"; V "n_tokens"]) (V "NULL"));
        DECL p_ten "inp_per_layer" (TERN (V "has_ple") (CALL "ptlf_graph_ple_precompute" [V "ctx"; V "pm"; V "x0_p16"; V "t_tokens"]) (V "NULL"));
        DECL p_ten "streams" (TERN (V "has_altup") (CALL "ptlf_graph_altup_expand" [V "ctx"; V "pm"; V "x0_p16"]) (V "NULL"));
        DECL p_ten "x_p16"   (TERN (LAND (NOT (V "has_altup")) (V "need_p16")) (V "x0_p16") (V "NULL"));
        DECL p_ten "x_m7"    (TERN (V "has_altup") (V "NULL") (CALL "ptlf_graph_embed_m7" [V "ctx"; V "pm"; V "t_tokens"; V "n_tokens"]));
        DECL (P p_ten) "kv_syncs" (CAST (P p_ten) (CALL "calloc" [CAST CT_Size (TERN (GT (ARR (V "pm") "n_layer") (ZI 0)) (ARR (V "pm") "n_layer") (ZI 1)); SZ p_ten]));
        SET (FLD (ARR (V "pm") "rope_args") "head_dim")  (ARR (V "pm") "head_dim");
        SET (FLD (ARR (V "pm") "rope_args") "n_rot")     (ARR (V "pm") "n_rot");
        SET (FLD (ARR (V "pm") "rope_args") "rope_type") (ARR (V "pm") "rope_type");
        SET (FLD (ARR (V "pm") "rope_args") "rope_step") (ARR (V "pm") "rope_step");
        SET (FLD (ARR (V "pm") "rope_args") "sin_qtr")   (ARR (V "pm") "sin_qtr");
        FOR_INC CT_Int "l" (ZI 0) (ARR (V "pm") "n_layer")
          ([ DECL (P ty_layer) "ly" (ADR (IDX (ARR (V "pm") "layers") (V "l")));
             SET (ARR (V "ly") "t_pos_cur") (V "t_pos");
             DECL p_ten "preds" (V "NULL");
             DECL p_ten "act_pred" (V "NULL");
             IF1 (V "has_altup")
               [ SET (V "preds") (CALL "ptlf_graph_altup_predict" [V "ctx"; V "pm"; V "ly"; V "streams"; CAST CT_I32 (V "n_tokens")]);
                 SET (V "act_pred") (CALL "ggml_view_2d" [V "ctx"; V "preds"; ARR (V "pm") "n_embd"; V "n_tokens"; IDX (ARR (V "preds") "nb") (ZI 1); MUL (MUL (CAST CT_Size (ARR (V "pm") "i_altup_act")) (CAST CT_Size (V "n_tokens"))) (IDX (ARR (V "preds") "nb") (ZI 1))]);
                 SET (V "x_m7") (CALL "ptlf_graph_pack_m7" [V "ctx"; V "act_pred"]) ] ]
           ++ set_rmsnorm (ARR (V "ly") "attn_norm_args") (ARR (V "pm") "n_embd") (ARR (V "pm") "eps_p16") None
           ++ [ DECL p_ten "s_attn" (CALL "ptlf_graph_rms_scale_m7" [V "ctx"; V "x_m7"; ADR (ARR (V "ly") "attn_norm_args")]);
                DECL p_ten "laurel_out" (V "NULL");
                IF1 (LAND (FLD (ARR (V "ly") "laurel_l_raw") "data") (FLD (ARR (V "ly") "laurel_r_raw") "data"))
                  [ SET (FLD (ARR (V "ly") "attn_norm_args") "gamma") (ARR (V "ly") "attn_norm");
                    DECL p_ten "ln_in" (CALL "ptlf_graph_rmsnorm_p16" [V "ctx"; TERN (V "has_altup") (V "act_pred") (V "x_p16"); ADR (ARR (V "ly") "attn_norm_args")]);
                    SET (V "laurel_out") (CALL "ptlf_graph_laurel" [V "ctx"; V "pm"; V "ly"; V "ln_in"]) ];
                DECL p_ten "attn_out" (V "NULL");
                IF2 (ARR (V "ly") "is_recr")
                  [ DECL p_ten "qkv_in" (V "NULL");
                    DECL p_ten "z_dn"   (V "NULL");
                    IF2 (GT (FLD (ARR (V "ly") "wqkv_z") "n_rows") (ZI 0))
                      [ SET (V "qkv_in") (CALL "ptlf_graph_gemm_scaled" [V "ctx"; ADR (ARR (V "ly") "wqkv_z"); V "x_m7"; V "s_attn"]);
                        DECL p_ten "z_shape" (CALL "ggml_new_tensor_2d" [V "ctx"; V "GGML_TYPE_PTLF16"; MUL (CAST CT_I64 (ARR (V "ly") "dn_head_v_dim")) (CAST CT_I64 (ARR (V "ly") "dn_n_v_heads")); IDX (ARR (V "qkv_in") "ne") (ZI 1)]);
                        SET (V "z_dn") (CALL "ggml_map_custom2" [V "ctx"; V "z_shape"; V "qkv_in"; V "ptlf_graph_dn_extract_z_op"; V "GGML_N_TASKS_MAX"; V "ly"]) ]
                      [ SET (V "qkv_in") (CALL "ptlf_graph_gemm_scaled" [V "ctx"; ADR (ARR (V "ly") "wqkv");      V "x_m7"; V "s_attn"]);
                        SET (V "z_dn")   (CALL "ptlf_graph_gemm_scaled" [V "ctx"; ADR (ARR (V "ly") "wqkv_gate"); V "x_m7"; V "s_attn"]) ];
                    DECL p_ten "ba_dn" (V "NULL");
                    IF2 (GT (FLD (ARR (V "ly") "ssm_ba") "n_rows") (ZI 0))
                      [ SET (V "ba_dn") (CALL "ptlf_graph_gemm_scaled" [V "ctx"; ADR (ARR (V "ly") "ssm_ba"); V "x_m7"; V "s_attn"]) ]
                      [ DECL p_ten "beta_dn"  (CALL "ptlf_graph_gemm_scaled" [V "ctx"; ADR (ARR (V "ly") "ssm_beta");  V "x_m7"; V "s_attn"]);
                        DECL p_ten "alpha_dn" (CALL "ptlf_graph_gemm_scaled" [V "ctx"; ADR (ARR (V "ly") "ssm_alpha"); V "x_m7"; V "s_attn"]);
                        DECL p_ten "ba_shape" (CALL "ggml_new_tensor_2d" [V "ctx"; V "GGML_TYPE_PTLF16"; MUL (CAST CT_I64 (ZI 2)) (ARR (V "ly") "dn_n_v_heads"); IDX (ARR (V "beta_dn") "ne") (ZI 1)]);
                        SET (V "ba_dn") (CALL "ggml_map_custom3" [V "ctx"; V "ba_shape"; V "beta_dn"; V "alpha_dn"; V "ptlf_graph_dn_concat_ba_op"; V "GGML_N_TASKS_MAX"; V "NULL"]) ];
                    DECL p_ten "dn_ctx" (CALL "ptlf_graph_deltanet" [V "ctx"; V "ly"; V "qkv_in"; V "z_dn"; V "ba_dn"; V "t_pos"]);
                    DECL p_ten "dn_m7"  (CALL "ptlf_graph_pack_m7" [V "ctx"; V "dn_ctx"]);
                    SET (V "attn_out")  (CALL "ptlf_graph_gemm" [V "ctx"; ADR (ARR (V "ly") "ssm_out"); V "dn_m7"]) ]
                  [ DECL p_ten "q" (V "NULL");
                    DECL p_ten "k" (V "NULL");
                    DECL p_ten "v" (V "NULL");
                    CDECL CT_Int "is_shared_kv" (LAND (GE (ARR (V "ly") "kv_src_layer") (ZI 0)) (LT (ARR (V "ly") "kv_src_layer") (V "l")));
                    DECL CT_Int "use_fused_qkv" (NOT (V "is_shared_kv"));
                    CS_IfDef "defined(PTLF_HAVE_CUDA)"
                      [ IF1 (CALL "ptlf_cuda_enabled" []) [SET (V "use_fused_qkv") (ZI 0)] ] [];
                    IF2 (V "use_fused_qkv")
                      [ DECL p_ten "qkv_flat" (CALL "ptlf_graph_qkv_fused" [V "ctx"; V "ly"; V "x_m7"; V "s_attn"]);
                        CDECL CT_I64 "nq" (CAST CT_I64 (FLD (ARR (V "ly") "wq") "n_rows"));
                        CDECL CT_I64 "nk" (CAST CT_I64 (FLD (ARR (V "ly") "wk") "n_rows"));
                        CDECL CT_I64 "nv" (CAST CT_I64 (FLD (ARR (V "ly") "wv") "n_rows"));
                        SET (V "q") (CALL "ggml_view_2d" [V "ctx"; V "qkv_flat"; V "nq"; V "n_tokens"; MUL (CAST CT_Size (V "nq")) (SZ CT_U16); ZI 0]);
                        SET (V "k") (CALL "ggml_view_2d" [V "ctx"; V "qkv_flat"; V "nk"; V "n_tokens"; MUL (CAST CT_Size (V "nk")) (SZ CT_U16); MUL (MUL (CAST CT_Size (V "nq")) (CAST CT_Size (V "n_tokens"))) (SZ CT_U16)]);
                        SET (V "v") (CALL "ggml_view_2d" [V "ctx"; V "qkv_flat"; V "nv"; V "n_tokens"; MUL (CAST CT_Size (V "nv")) (SZ CT_U16); MUL (MUL (CAST CT_Size (ADD (V "nq") (V "nk"))) (CAST CT_Size (V "n_tokens"))) (SZ CT_U16)]) ]
                      [ SET (V "q") (CALL "ptlf_graph_bias_add" [V "ctx"; CALL "ptlf_graph_gemm_scaled" [V "ctx"; ADR (ARR (V "ly") "wq"); V "x_m7"; V "s_attn"]; ARR (V "ly") "bq"]) ];
                    DECL p_ten "q_gate" (V "NULL");
                    IF1 (ARR (V "ly") "has_q_gate")
                      [ DECL p_ten "q_shape" (CALL "ggml_new_tensor_2d" [V "ctx"; V "GGML_TYPE_PTLF16"; MUL (CAST CT_I64 (ARR (V "ly") "n_head")) (CAST CT_I64 (ARR (V "ly") "head_dim")); IDX (ARR (V "q") "ne") (ZI 1)]);
                        DECL p_ten "g_shape" (CALL "ggml_new_tensor_2d" [V "ctx"; V "GGML_TYPE_PTLF16"; MUL (CAST CT_I64 (ARR (V "ly") "n_head")) (CAST CT_I64 (ARR (V "ly") "head_dim")); IDX (ARR (V "q") "ne") (ZI 1)]);
                        SET (V "q_gate") (CALL "ggml_map_custom2" [V "ctx"; V "g_shape"; V "q"; V "ptlf_graph_qgate_extract_g_op"; V "GGML_N_TASKS_MAX"; V "ly"]);
                        SET (V "q")      (CALL "ggml_map_custom2" [V "ctx"; V "q_shape"; V "q"; V "ptlf_graph_qgate_extract_q_op"; V "GGML_N_TASKS_MAX"; V "ly"]) ];
                    IF1 (ARR (V "ly") "attn_q_norm")
                      (set_rmsnorm (ARR (V "ly") "q_norm_args") (ARR (V "ly") "head_dim") (ARR (V "pm") "eps_p16") (Some (ARR (V "ly") "attn_q_norm"))
                       ++ [ SET (V "q") (CALL "ptlf_graph_rmsnorm_head_p16" [V "ctx"; V "q"; ADR (ARR (V "ly") "q_norm_args")]) ]);
                    SET (V "q") (CALL "ptlf_graph_rope_pos" [V "ctx"; V "q"; V "t_pos"; ADR (ARR (V "pm") "rope_args")]);
                    DECL p_ten "attn_ctx" (V "NULL");
                    IF2 (V "is_shared_kv")
                      [ SET (V "attn_ctx") (CALL "ptlf_graph_radix_attn_shared" [V "ctx"; V "ly"; V "q"; IDX (V "kv_syncs") (ARR (V "ly") "kv_src_layer")]) ]
                      [ IF1 (NOT (V "use_fused_qkv"))
                          [ SET (V "k") (CALL "ptlf_graph_bias_add" [V "ctx"; CALL "ptlf_graph_gemm_scaled" [V "ctx"; ADR (ARR (V "ly") "wk"); V "x_m7"; V "s_attn"]; ARR (V "ly") "bk"]);
                            SET (V "v") (CALL "ptlf_graph_bias_add" [V "ctx"; CALL "ptlf_graph_gemm_scaled" [V "ctx"; ADR (ARR (V "ly") "wv"); V "x_m7"; V "s_attn"]; ARR (V "ly") "bv"]) ];
                        IF1 (ARR (V "ly") "attn_k_norm")
                          (set_rmsnorm (ARR (V "ly") "k_norm_args") (ARR (V "ly") "head_dim") (ARR (V "pm") "eps_p16") (Some (ARR (V "ly") "attn_k_norm"))
                           ++ [ SET (V "k") (CALL "ptlf_graph_rmsnorm_head_p16" [V "ctx"; V "k"; ADR (ARR (V "ly") "k_norm_args")]) ]);
                        SET (V "k") (CALL "ptlf_graph_rope_pos" [V "ctx"; V "k"; V "t_pos"; ADR (ARR (V "pm") "rope_args")]);
                        SET (V "attn_ctx") (CALL "ptlf_graph_radix_attn_with_sync" [V "ctx"; V "ly"; V "q"; V "k"; V "v"; V "t_tokens"; ADR (IDX (V "kv_syncs") (V "l"))]) ];
                    DECL p_ten "ctx_m7"
                      (TERN (V "q_gate")
                            (CALL "ptlf_graph_pack_m7" [V "ctx"; CALL "ptlf_graph_unrot_mul_sigmoid" [V "ctx"; V "attn_ctx"; V "q_gate"]])
                            (CALL "ptlf_graph_of_rot_m7" [V "ctx"; V "attn_ctx"]));
                    SET (V "attn_out") (CALL "ptlf_graph_bias_add" [V "ctx"; CALL "ptlf_graph_gemm" [V "ctx"; ADR (ARR (V "ly") "wo"); V "ctx_m7"]; ARR (V "ly") "bo"]) ];
                IF1 (ARR (V "ly") "attn_post_norm")
                  (set_rmsnorm (ARR (V "ly") "attn_post_norm_args") (ARR (V "pm") "n_embd") (ARR (V "pm") "eps_p16") (Some (ARR (V "ly") "attn_post_norm"))
                   ++ [ SET (V "attn_out") (CALL "ptlf_graph_rmsnorm_p16" [V "ctx"; V "attn_out"; ADR (ARR (V "ly") "attn_post_norm_args")]) ]);
                DECL p_ten "attn_laurel" (V "NULL");
                IF2 (V "laurel_out")
                  [ DECL p_ten "cur_p16" (CALL "ptlf_graph_add" [V "ctx"; TERN (V "has_altup") (V "act_pred") (V "x_p16"); V "attn_out"]);
                    SET (V "attn_laurel") (CALL "ptlf_graph_add_scale_inv_sqrt2" [V "ctx"; V "cur_p16"; V "laurel_out"]);
                    SET (V "x_m7") (CALL "ptlf_graph_pack_m7" [V "ctx"; V "attn_laurel"]);
                    IF1 (LAND (NOT (V "has_altup")) (V "x_p16")) [SET (V "x_p16") (V "attn_laurel")] ]
                  [ IF2 (V "has_altup")
                      [ SET (V "attn_laurel") (CALL "ptlf_graph_add" [V "ctx"; V "act_pred"; V "attn_out"]);
                        SET (V "x_m7") (CALL "ptlf_graph_pack_m7" [V "ctx"; V "attn_laurel"]) ]
                      [ SET (V "x_m7") (TERN (FLD (ARR (V "ly") "wo") "left_rot")
                                             (CALL "ptlf_graph_res_add_m7_rot" [V "ctx"; V "x_m7"; V "attn_out"])
                                             (CALL "ptlf_graph_res_add_m7" [V "ctx"; V "x_m7"; V "attn_out"]));
                        IF1 (V "x_p16") [SET (V "x_p16") (CALL "ptlf_graph_add" [V "ctx"; V "x_p16"; V "attn_out"])] ] ] ]
           ++ set_rmsnorm (ARR (V "ly") "ffn_norm_args") (ARR (V "pm") "n_embd") (ARR (V "pm") "eps_p16") None
           ++ [ DECL p_ten "s_ffn" (CALL "ptlf_graph_rms_scale_m7" [V "ctx"; V "x_m7"; ADR (ARR (V "ly") "ffn_norm_args")]);
                DECL p_ten "ff_out" (V "NULL");
                IF2 (GT (ARR (V "ly") "n_expert") (ZI 0))
                  [ SET (FLD (ARR (V "ly") "moe_route_args") "n_expert_used") (ARR (V "ly") "n_expert_used");
                    SET (FLD (ARR (V "ly") "moe_route_args") "norm_weights")  (ARR (V "ly") "moe_norm_weights");
                    DECL p_ten "s_router"
                      (TERN (ARR (V "ly") "ffn_gate_inp_s")
                            (CALL "ptlf_graph_scale_p16" [V "ctx"; V "s_ffn"; CALL "p16_rsqrt" [CALL "p16_of_pos_int" [CAST CT_I32 (ARR (V "pm") "n_embd")]]])
                            (V "s_ffn"));
                    DECL p_ten "r_logits" (CALL "ptlf_graph_bias_add" [V "ctx"; CALL "ptlf_graph_gemm_scaled" [V "ctx"; ADR (ARR (V "ly") "ffn_gate_inp"); V "x_m7"; V "s_router"]; ARR (V "ly") "ffn_gate_inp_b"]);
                    DECL p_ten "r_weights" (V "NULL");
                    DECL p_ten "r_ids" (CALL "ptlf_graph_moe_route_p16" [V "ctx"; V "r_logits"; ADR (ARR (V "ly") "moe_route_args"); ADR (V "r_weights")]);
                    DECL p_ten "gate" (CALL "ptlf_graph_moe_bias_add" [V "ctx"; CALL "ptlf_graph_moe_scale_tok" [V "ctx"; CALL "ptlf_graph_moe_mmid_m32" [V "ctx"; ADR (ARR (V "ly") "w_gate_exps"); V "x_m7"; V "r_ids"]; V "s_ffn"]; V "r_ids"; ARR (V "ly") "w_gate_exps_b"]);
                    DECL p_ten "up"   (CALL "ptlf_graph_moe_bias_add" [V "ctx"; CALL "ptlf_graph_moe_scale_tok" [V "ctx"; CALL "ptlf_graph_moe_mmid_m32" [V "ctx"; ADR (ARR (V "ly") "w_up_exps");   V "x_m7"; V "r_ids"]; V "s_ffn"]; V "r_ids"; ARR (V "ly") "w_up_exps_b"]);
                    DECL p_ten "ff_h"
                      (TERN (ARR (V "ly") "swiglu_limit")
                            (CALL "ptlf_graph_swiglu_clamped" [V "ctx"; V "gate"; V "up"; V "ly"])
                            (TERN (ARR (V "ly") "use_geglu") (CALL "ptlf_graph_geglu" [V "ctx"; V "gate"; V "up"]) (CALL "ptlf_graph_swiglu" [V "ctx"; V "gate"; V "up"])));
                    DECL p_ten "ff_m7" (CALL "ptlf_graph_pack_m7" [V "ctx"; V "ff_h"]);
                    DECL p_ten "down"  (CALL "ptlf_graph_moe_bias_add" [V "ctx"; CALL "ptlf_graph_moe_mmid_m32" [V "ctx"; ADR (ARR (V "ly") "w_down_exps"); V "ff_m7"; V "r_ids"]; V "r_ids"; ARR (V "ly") "w_down_exps_b"]);
                    SET (V "ff_out") (CALL "ptlf_graph_moe_combine_p16" [V "ctx"; V "down"; V "r_weights"]);
                    IF1 (ARR (V "ly") "ffn_post_norm_2")
                      (set_rmsnorm (ARR (V "ly") "ffn_post_norm_2_args") (ARR (V "pm") "n_embd") (ARR (V "pm") "eps_p16") (Some (ARR (V "ly") "ffn_post_norm_2"))
                       ++ [ SET (V "ff_out") (CALL "ptlf_graph_rmsnorm_p16" [V "ctx"; V "ff_out"; ADR (ARR (V "ly") "ffn_post_norm_2_args")]) ]);
                    IF2 (GT (FLD (ARR (V "ly") "w_gate") "n_rows") (ZI 0))
                      [ DECL p_ten "dg" (CALL "ptlf_graph_gemm_scaled" [V "ctx"; ADR (ARR (V "ly") "w_gate"); V "x_m7"; V "s_ffn"]);
                        DECL p_ten "du" (CALL "ptlf_graph_gemm_scaled" [V "ctx"; ADR (ARR (V "ly") "w_up");   V "x_m7"; V "s_ffn"]);
                        DECL p_ten "dh" (CALL "ptlf_graph_pack_m7" [V "ctx"; TERN (ARR (V "ly") "use_geglu") (CALL "ptlf_graph_geglu" [V "ctx"; V "dg"; V "du"]) (CALL "ptlf_graph_swiglu" [V "ctx"; V "dg"; V "du"])]);
                        DECL p_ten "dm" (CALL "ptlf_graph_gemm" [V "ctx"; ADR (ARR (V "ly") "w_down"); V "dh"]);
                        IF1 (ARR (V "ly") "ffn_post_norm_1")
                          (set_rmsnorm (ARR (V "ly") "ffn_post_norm_1_args") (ARR (V "pm") "n_embd") (ARR (V "pm") "eps_p16") (Some (ARR (V "ly") "ffn_post_norm_1"))
                           ++ [ SET (V "dm") (CALL "ptlf_graph_rmsnorm_p16" [V "ctx"; V "dm"; ADR (ARR (V "ly") "ffn_post_norm_1_args")]) ]);
                        SET (V "ff_out") (CALL "ptlf_graph_add" [V "ctx"; V "ff_out"; V "dm"]) ]
                      [ IF1 (GT (FLD (ARR (V "ly") "w_gate_shexp") "n_rows") (ZI 0))
                          [ DECL p_ten "sg" (CALL "ptlf_graph_gemm_scaled" [V "ctx"; ADR (ARR (V "ly") "w_gate_shexp"); V "x_m7"; V "s_ffn"]);
                            DECL p_ten "su" (CALL "ptlf_graph_gemm_scaled" [V "ctx"; ADR (ARR (V "ly") "w_up_shexp");   V "x_m7"; V "s_ffn"]);
                            DECL p_ten "sh" (CALL "ptlf_graph_pack_m7" [V "ctx"; TERN (ARR (V "ly") "use_geglu") (CALL "ptlf_graph_geglu" [V "ctx"; V "sg"; V "su"]) (CALL "ptlf_graph_swiglu" [V "ctx"; V "sg"; V "su"])]);
                            SET (V "ff_out") (CALL "ptlf_graph_add" [V "ctx"; V "ff_out"; CALL "ptlf_graph_gemm" [V "ctx"; ADR (ARR (V "ly") "w_down_shexp"); V "sh"]]) ] ] ]
                  [ DECL p_ten "ff_h" (V "NULL");
                    CS_IfDef "defined(PTLF_HAVE_CUDA)"
                      [ IF2 (CALL "ptlf_cuda_enabled" [])
                          [ DECL p_ten "gate" (CALL "ptlf_graph_gemm_scaled" [V "ctx"; ADR (ARR (V "ly") "w_gate"); V "x_m7"; V "s_ffn"]);
                            DECL p_ten "up"   (CALL "ptlf_graph_gemm_scaled" [V "ctx"; ADR (ARR (V "ly") "w_up");   V "x_m7"; V "s_ffn"]);
                            SET (V "ff_h") (TERN (ARR (V "ly") "use_geglu") (CALL "ptlf_graph_geglu" [V "ctx"; V "gate"; V "up"]) (CALL "ptlf_graph_swiglu" [V "ctx"; V "gate"; V "up"])) ]
                          [ SET (V "ff_h") (CALL "ptlf_graph_ffn_glu_fused" [V "ctx"; V "ly"; V "x_m7"; V "s_ffn"]) ] ]
                      [ SET (V "ff_h") (CALL "ptlf_graph_ffn_glu_fused" [V "ctx"; V "ly"; V "x_m7"; V "s_ffn"]) ];
                    DECL p_ten "ff_m7" (CALL "ptlf_graph_pack_m7" [V "ctx"; V "ff_h"]);
                    SET (V "ff_out") (CALL "ptlf_graph_gemm" [V "ctx"; ADR (ARR (V "ly") "w_down"); V "ff_m7"]) ];
                IF1 (ARR (V "ly") "ffn_post_norm")
                  (set_rmsnorm (ARR (V "ly") "ffn_post_norm_args") (ARR (V "pm") "n_embd") (ARR (V "pm") "eps_p16") (Some (ARR (V "ly") "ffn_post_norm"))
                   ++ [ SET (V "ff_out") (CALL "ptlf_graph_rmsnorm_p16" [V "ctx"; V "ff_out"; ADR (ARR (V "ly") "ffn_post_norm_args")]) ]);
                IF2 (V "has_altup")
                  [ DECL p_ten "act_ffn"   (CALL "ptlf_graph_add" [V "ctx"; V "attn_laurel"; V "ff_out"]);
                    DECL p_ten "corrected" (CALL "ptlf_graph_altup_correct" [V "ctx"; V "pm"; V "ly"; V "preds"; V "act_ffn"]);
                    IF1 (LAND (V "has_ple") (LAND (FLD (ARR (V "ly") "per_layer_inp_gate_raw") "data") (FLD (ARR (V "ly") "per_layer_proj_raw") "data")))
                      [ DECL p_ten "fp" (CALL "ggml_view_2d" [V "ctx"; V "corrected"; ARR (V "pm") "n_embd"; V "n_tokens"; IDX (ARR (V "corrected") "nb") (ZI 1); MUL (MUL (CAST CT_Size (ARR (V "pm") "i_altup_act")) (CAST CT_Size (V "n_tokens"))) (IDX (ARR (V "corrected") "nb") (ZI 1))]);
                        SET (V "fp") (CALL "ptlf_graph_mul_row_p16" [V "ctx"; V "fp"; ARR (V "ly") "altup_correct_scale"]);
                        SET (V "fp") (CALL "ptlf_graph_gelu_p16" [V "ctx"; CALL "ptlf_graph_native_gemm" [V "ctx"; ADR (ARR (V "ly") "per_layer_inp_gate_raw"); V "fp"]]);
                        DECL p_ten "ple_l" (CALL "ggml_view_2d" [V "ctx"; V "inp_per_layer"; ARR (V "pm") "n_embd_per_layer"; V "n_tokens"; IDX (ARR (V "inp_per_layer") "nb") (ZI 1); MUL (MUL (CAST CT_Size (V "l")) (CAST CT_Size (V "n_tokens"))) (IDX (ARR (V "inp_per_layer") "nb") (ZI 1))]);
                        SET (V "fp") (CALL "ptlf_graph_mul" [V "ctx"; V "fp"; V "ple_l"]);
                        SET (V "fp") (CALL "ptlf_graph_native_gemm" [V "ctx"; ADR (ARR (V "ly") "per_layer_proj_raw"); V "fp"]);
                        IF1 (ARR (V "ly") "per_layer_post_norm")
                          (set_rmsnorm (ARR (V "ly") "per_layer_post_norm_args") (ARR (V "pm") "n_embd") (ARR (V "pm") "eps_p16") (Some (ARR (V "ly") "per_layer_post_norm"))
                           ++ [ SET (V "fp") (CALL "ptlf_graph_rmsnorm_p16" [V "ctx"; V "fp"; ADR (ARR (V "ly") "per_layer_post_norm_args")]) ]);
                        SET (V "corrected") (CALL "ptlf_graph_altup_ple_add" [V "ctx"; V "pm"; V "corrected"; V "fp"]) ];
                    SET (V "streams") (V "corrected") ]
                  [ SET (V "x_m7") (TERN (FLD (ARR (V "ly") "w_down") "left_rot")
                                         (CALL "ptlf_graph_res_add_m7_rot" [V "ctx"; V "x_m7"; V "ff_out"])
                                         (CALL "ptlf_graph_res_add_m7" [V "ctx"; V "x_m7"; V "ff_out"]));
                    IF1 (V "x_p16") [SET (V "x_p16") (CALL "ptlf_graph_add" [V "ctx"; V "x_p16"; V "ff_out"])];
                    IF1 (LAND (V "has_ple") (LAND (FLD (ARR (V "ly") "per_layer_inp_gate_raw") "data") (FLD (ARR (V "ly") "per_layer_proj_raw") "data")))
                      [ DECL p_ten "pe" (CALL "ptlf_graph_gelu_p16" [V "ctx"; CALL "ptlf_graph_native_gemm" [V "ctx"; ADR (ARR (V "ly") "per_layer_inp_gate_raw"); V "x_p16"]]);
                        DECL p_ten "ple_l" (CALL "ggml_view_2d" [V "ctx"; V "inp_per_layer"; ARR (V "pm") "n_embd_per_layer"; V "n_tokens"; IDX (ARR (V "inp_per_layer") "nb") (ZI 1); MUL (MUL (CAST CT_Size (V "l")) (CAST CT_Size (V "n_tokens"))) (IDX (ARR (V "inp_per_layer") "nb") (ZI 1))]);
                        SET (V "pe") (CALL "ptlf_graph_mul" [V "ctx"; V "pe"; V "ple_l"]);
                        SET (V "pe") (CALL "ptlf_graph_native_gemm" [V "ctx"; ADR (ARR (V "ly") "per_layer_proj_raw"); V "pe"]);
                        IF1 (ARR (V "ly") "per_layer_post_norm")
                          (set_rmsnorm (ARR (V "ly") "per_layer_post_norm_args") (ARR (V "pm") "n_embd") (ARR (V "pm") "eps_p16") (Some (ARR (V "ly") "per_layer_post_norm"))
                           ++ [ SET (V "pe") (CALL "ptlf_graph_rmsnorm_p16" [V "ctx"; V "pe"; ADR (ARR (V "ly") "per_layer_post_norm_args")]) ]);
                        SET (V "x_p16") (CALL "ptlf_graph_add" [V "ctx"; V "x_p16"; V "pe"]);
                        SET (V "x_m7") (CALL "ptlf_graph_res_add_m7" [V "ctx"; V "x_m7"; V "pe"]) ];
                    IF1 (LAND (ARR (V "ly") "out_scale") (V "x_p16"))
                      [ SET (V "x_p16") (CALL "ptlf_graph_scale_p16" [V "ctx"; V "x_p16"; IDX (ARR (V "ly") "out_scale") (ZI 0)]);
                        SET (V "x_m7") (CALL "ptlf_graph_pack_m7" [V "ctx"; V "x_p16"]) ] ] ]);
        EX (CALL "free" [V "kv_syncs"]);
        IF1 (V "has_altup")
          [ SET (V "x_m7") (CALL "ptlf_graph_pack_m7" [V "ctx"; CALL "ptlf_graph_altup_unembed" [V "ctx"; V "pm"; V "streams"; CAST CT_I32 (V "n_tokens")]]) ];
        DECL p_ten "x_out_m7" (V "x_m7");
        IF2 (NE (V "t_out_ids") (V "NULL"))
          [ SET (V "x_out_m7") (CALL "ptlf_graph_gather_rows" [V "ctx"; V "x_m7"; V "t_out_ids"]) ]
          [ IF1 (LT (V "n_outputs") (V "n_tokens"))
              [ SET (V "x_out_m7") (CALL "ggml_view_2d" [V "ctx"; V "x_m7"; IDX (ARR (V "x_m7") "ne") (ZI 0); V "n_outputs"; IDX (ARR (V "x_m7") "nb") (ZI 1); MUL (CAST CT_Size (SUB (V "n_tokens") (V "n_outputs"))) (IDX (ARR (V "x_m7") "nb") (ZI 1))]) ] ];
        SET (FLD (ARR (V "pm") "out_norm_args") "n_cols") (CAST CT_Size (ARR (V "pm") "n_embd"));
        SET (FLD (ARR (V "pm") "out_norm_args") "eps")    (ARR (V "pm") "eps_p16");
        DECL p_ten "s_out"      (CALL "ptlf_graph_rms_scale_m7" [V "ctx"; V "x_out_m7"; ADR (ARR (V "pm") "out_norm_args")]);
        DECL p_ten "logits_p16" (CALL "ptlf_graph_gemm_scaled" [V "ctx"; ADR (ARR (V "pm") "output_w"); V "x_out_m7"; V "s_out"]);
        IF1 (NE (ARR (V "pm") "final_softcap_p16") (ZI 0))
          [ SET (V "logits_p16") (CALL "ptlf_graph_softcap" [V "ctx"; V "logits_p16"; ADR (ARR (V "pm") "final_softcap_p16")]) ];
        RET (CALL "ptlf_graph_decode_f32" [V "ctx"; V "logits_p16"])
      ];
    FN p_ten "ptlf_llama_build_native_graph"
      [(p_ctx, "ctx"); (P ty_model, "pm"); (p_ten, "t_tokens"); (p_ten, "t_pos"); (p_ten, "t_out_ids"); (CT_I64, "n_tokens"); (CT_I64, "n_outputs")]
      [ CDECL CT_Int "has_altup" (LAND (GT (ARR (V "pm") "n_altup") (ZI 1)) (NE (FLD (ARR (V "pm") "altup_proj_raw") "data") (V "NULL")));
        CDECL CT_Int "has_ple"   (LAND (NE (ARR (V "pm") "per_layer_tok_embd") (V "NULL")) (GT (ARR (V "pm") "n_embd_per_layer") (ZI 0)));
        DECL p_ten "x" (CALL "ptlf_graph_embed_p16" [V "ctx"; V "pm"; V "t_tokens"; V "n_tokens"]);
        DECL p_ten "inp_per_layer" (TERN (V "has_ple") (CALL "ptlf_graph_ple_precompute" [V "ctx"; V "pm"; V "x"; V "t_tokens"]) (V "NULL"));
        DECL p_ten "streams" (TERN (V "has_altup") (CALL "ptlf_graph_altup_expand" [V "ctx"; V "pm"; V "x"]) (V "NULL"));
        DECL (P p_ten) "kv_syncs" (CAST (P p_ten) (CALL "calloc" [CAST CT_Size (TERN (GT (ARR (V "pm") "n_layer") (ZI 0)) (ARR (V "pm") "n_layer") (ZI 1)); SZ p_ten]));
        SET (FLD (ARR (V "pm") "rope_args") "head_dim")  (ARR (V "pm") "head_dim");
        SET (FLD (ARR (V "pm") "rope_args") "n_rot")     (ARR (V "pm") "n_rot");
        SET (FLD (ARR (V "pm") "rope_args") "rope_type") (ARR (V "pm") "rope_type");
        SET (FLD (ARR (V "pm") "rope_args") "rope_step") (ARR (V "pm") "rope_step");
        SET (FLD (ARR (V "pm") "rope_args") "sin_qtr")   (ARR (V "pm") "sin_qtr");
        FOR_INC CT_Int "l" (ZI 0) (ARR (V "pm") "n_layer")
          ([ DECL (P ty_layer) "ly" (ADR (IDX (ARR (V "pm") "layers") (V "l")));
             SET (ARR (V "ly") "t_pos_cur") (V "t_pos");
             DECL p_ten "preds" (V "NULL");
             IF1 (V "has_altup")
               [ SET (V "preds") (CALL "ptlf_graph_altup_predict" [V "ctx"; V "pm"; V "ly"; V "streams"; CAST CT_I32 (V "n_tokens")]);
                 SET (V "x") (CALL "ggml_view_2d" [V "ctx"; V "preds"; ARR (V "pm") "n_embd"; V "n_tokens"; IDX (ARR (V "preds") "nb") (ZI 1); MUL (MUL (CAST CT_Size (ARR (V "pm") "i_altup_act")) (CAST CT_Size (V "n_tokens"))) (IDX (ARR (V "preds") "nb") (ZI 1))]) ] ]
           ++ set_rmsnorm (ARR (V "ly") "attn_norm_args") (ARR (V "pm") "n_embd") (ARR (V "pm") "eps_p16") (Some (ARR (V "ly") "attn_norm"))
           ++ [ DECL p_ten "x_norm" (CALL "ptlf_graph_rmsnorm_p16" [V "ctx"; V "x"; ADR (ARR (V "ly") "attn_norm_args")]);
                DECL p_ten "laurel_out" (TERN (LAND (FLD (ARR (V "ly") "laurel_l_raw") "data") (FLD (ARR (V "ly") "laurel_r_raw") "data")) (CALL "ptlf_graph_laurel" [V "ctx"; V "pm"; V "ly"; V "x_norm"]) (V "NULL"));
                DECL p_ten "attn_out" (V "NULL");
                IF2 (ARR (V "ly") "is_recr")
                  [ DECL p_ten "qkv_in" (V "NULL");
                    DECL p_ten "z_dn"   (V "NULL");
                    IF2 (FLD (ARR (V "ly") "wqkv_z_raw") "data")
                      [ SET (V "qkv_in") (CALL "ptlf_graph_native_gemm" [V "ctx"; ADR (ARR (V "ly") "wqkv_z_raw"); V "x_norm"]);
                        DECL p_ten "z_shape" (CALL "ggml_new_tensor_2d" [V "ctx"; V "GGML_TYPE_PTLF16"; MUL (CAST CT_I64 (ARR (V "ly") "dn_head_v_dim")) (CAST CT_I64 (ARR (V "ly") "dn_n_v_heads")); IDX (ARR (V "qkv_in") "ne") (ZI 1)]);
                        SET (V "z_dn") (CALL "ggml_map_custom2" [V "ctx"; V "z_shape"; V "qkv_in"; V "ptlf_graph_dn_extract_z_op"; V "GGML_N_TASKS_MAX"; V "ly"]) ]
                      [ SET (V "qkv_in") (CALL "ptlf_graph_native_gemm" [V "ctx"; ADR (ARR (V "ly") "wqkv_raw");      V "x_norm"]);
                        SET (V "z_dn")   (CALL "ptlf_graph_native_gemm" [V "ctx"; ADR (ARR (V "ly") "wqkv_gate_raw"); V "x_norm"]) ];
                    DECL p_ten "ba_dn" (V "NULL");
                    IF2 (FLD (ARR (V "ly") "ssm_ba_raw") "data")
                      [ SET (V "ba_dn") (CALL "ptlf_graph_native_gemm" [V "ctx"; ADR (ARR (V "ly") "ssm_ba_raw"); V "x_norm"]) ]
                      [ DECL p_ten "beta_dn"  (CALL "ptlf_graph_native_gemm" [V "ctx"; ADR (ARR (V "ly") "ssm_beta_raw");  V "x_norm"]);
                        DECL p_ten "alpha_dn" (CALL "ptlf_graph_native_gemm" [V "ctx"; ADR (ARR (V "ly") "ssm_alpha_raw"); V "x_norm"]);
                        DECL p_ten "ba_shape" (CALL "ggml_new_tensor_2d" [V "ctx"; V "GGML_TYPE_PTLF16"; MUL (CAST CT_I64 (ZI 2)) (ARR (V "ly") "dn_n_v_heads"); IDX (ARR (V "beta_dn") "ne") (ZI 1)]);
                        SET (V "ba_dn") (CALL "ggml_map_custom3" [V "ctx"; V "ba_shape"; V "beta_dn"; V "alpha_dn"; V "ptlf_graph_dn_concat_ba_op"; V "GGML_N_TASKS_MAX"; V "NULL"]) ];
                    DECL p_ten "dn_ctx" (CALL "ptlf_graph_deltanet" [V "ctx"; V "ly"; V "qkv_in"; V "z_dn"; V "ba_dn"; V "t_pos"]);
                    SET (V "attn_out") (CALL "ptlf_graph_native_gemm" [V "ctx"; ADR (ARR (V "ly") "ssm_out_raw"); V "dn_ctx"]) ]
                  [ DECL p_ten "q" (CALL "ptlf_graph_bias_add" [V "ctx"; CALL "ptlf_graph_native_gemm" [V "ctx"; ADR (ARR (V "ly") "wq_raw"); V "x_norm"]; ARR (V "ly") "bq"]);
                    DECL p_ten "q_gate" (V "NULL");
                    IF1 (ARR (V "ly") "has_q_gate")
                      [ DECL p_ten "q_shape" (CALL "ggml_new_tensor_2d" [V "ctx"; V "GGML_TYPE_PTLF16"; MUL (CAST CT_I64 (ARR (V "ly") "n_head")) (CAST CT_I64 (ARR (V "ly") "head_dim")); IDX (ARR (V "q") "ne") (ZI 1)]);
                        DECL p_ten "g_shape" (CALL "ggml_new_tensor_2d" [V "ctx"; V "GGML_TYPE_PTLF16"; MUL (CAST CT_I64 (ARR (V "ly") "n_head")) (CAST CT_I64 (ARR (V "ly") "head_dim")); IDX (ARR (V "q") "ne") (ZI 1)]);
                        SET (V "q_gate") (CALL "ggml_map_custom2" [V "ctx"; V "g_shape"; V "q"; V "ptlf_graph_qgate_extract_g_op"; V "GGML_N_TASKS_MAX"; V "ly"]);
                        SET (V "q")      (CALL "ggml_map_custom2" [V "ctx"; V "q_shape"; V "q"; V "ptlf_graph_qgate_extract_q_op"; V "GGML_N_TASKS_MAX"; V "ly"]) ];
                    IF1 (ARR (V "ly") "attn_q_norm")
                      (set_rmsnorm (ARR (V "ly") "q_norm_args") (ARR (V "ly") "head_dim") (ARR (V "pm") "eps_p16") (Some (ARR (V "ly") "attn_q_norm"))
                       ++ [ SET (V "q") (CALL "ptlf_graph_rmsnorm_head_p16" [V "ctx"; V "q"; ADR (ARR (V "ly") "q_norm_args")]) ]);
                    SET (V "q") (CALL "ptlf_graph_rope_pos" [V "ctx"; V "q"; V "t_pos"; ADR (ARR (V "pm") "rope_args")]);
                    DECL p_ten "attn_ctx" (V "NULL");
                    IF2 (LAND (GE (ARR (V "ly") "kv_src_layer") (ZI 0)) (LT (ARR (V "ly") "kv_src_layer") (V "l")))
                      [ SET (V "attn_ctx") (CALL "ptlf_graph_native_radix_attn_shared" [V "ctx"; V "ly"; V "q"; IDX (V "kv_syncs") (ARR (V "ly") "kv_src_layer")]) ]
                      [ DECL p_ten "k" (CALL "ptlf_graph_bias_add" [V "ctx"; CALL "ptlf_graph_native_gemm" [V "ctx"; ADR (ARR (V "ly") "wk_raw"); V "x_norm"]; ARR (V "ly") "bk"]);
                        DECL p_ten "v" (CALL "ptlf_graph_bias_add" [V "ctx"; CALL "ptlf_graph_native_gemm" [V "ctx"; ADR (ARR (V "ly") "wv_raw"); V "x_norm"]; ARR (V "ly") "bv"]);
                        IF1 (ARR (V "ly") "attn_k_norm")
                          (set_rmsnorm (ARR (V "ly") "k_norm_args") (ARR (V "ly") "head_dim") (ARR (V "pm") "eps_p16") (Some (ARR (V "ly") "attn_k_norm"))
                           ++ [ SET (V "k") (CALL "ptlf_graph_rmsnorm_head_p16" [V "ctx"; V "k"; ADR (ARR (V "ly") "k_norm_args")]) ]);
                        SET (V "k") (CALL "ptlf_graph_rope_pos" [V "ctx"; V "k"; V "t_pos"; ADR (ARR (V "pm") "rope_args")]);
                        SET (V "attn_ctx") (CALL "ptlf_graph_native_radix_attn_with_sync" [V "ctx"; V "ly"; V "q"; V "k"; V "v"; V "t_tokens"; ADR (IDX (V "kv_syncs") (V "l"))]) ];
                    IF1 (V "q_gate") [SET (V "attn_ctx") (CALL "ptlf_graph_mul_sigmoid" [V "ctx"; V "attn_ctx"; V "q_gate"])];
                    SET (V "attn_out") (CALL "ptlf_graph_bias_add" [V "ctx"; CALL "ptlf_graph_native_gemm" [V "ctx"; ADR (ARR (V "ly") "wo_raw"); V "attn_ctx"]; ARR (V "ly") "bo"]) ];
                IF1 (ARR (V "ly") "attn_post_norm")
                  (set_rmsnorm (ARR (V "ly") "attn_post_norm_args") (ARR (V "pm") "n_embd") (ARR (V "pm") "eps_p16") (Some (ARR (V "ly") "attn_post_norm"))
                   ++ [ SET (V "attn_out") (CALL "ptlf_graph_rmsnorm_p16" [V "ctx"; V "attn_out"; ADR (ARR (V "ly") "attn_post_norm_args")]) ]);
                SET (V "x") (CALL "ptlf_graph_add" [V "ctx"; V "x"; V "attn_out"]);
                IF1 (V "laurel_out") [SET (V "x") (CALL "ptlf_graph_add_scale_inv_sqrt2" [V "ctx"; V "x"; V "laurel_out"])] ]
           ++ set_rmsnorm (ARR (V "ly") "ffn_norm_args") (ARR (V "pm") "n_embd") (ARR (V "pm") "eps_p16") (Some (ARR (V "ly") "ffn_norm"))
           ++ [ DECL p_ten "xf_norm" (CALL "ptlf_graph_rmsnorm_p16" [V "ctx"; V "x"; ADR (ARR (V "ly") "ffn_norm_args")]);
                DECL p_ten "ff_out" (V "NULL");
                IF2 (GT (ARR (V "ly") "n_expert") (ZI 0))
                  [ SET (FLD (ARR (V "ly") "moe_route_args") "n_expert_used") (ARR (V "ly") "n_expert_used");
                    SET (FLD (ARR (V "ly") "moe_route_args") "norm_weights")  (ARR (V "ly") "moe_norm_weights");
                    DECL p_ten "xf_moe" (V "xf_norm");
                    IF1 (ARR (V "ly") "ffn_pre_norm_2")
                      (set_rmsnorm (ARR (V "ly") "ffn_pre_norm_2_args") (ARR (V "pm") "n_embd") (ARR (V "pm") "eps_p16") (Some (ARR (V "ly") "ffn_pre_norm_2"))
                       ++ [ SET (V "xf_moe") (CALL "ptlf_graph_rmsnorm_p16" [V "ctx"; V "x"; ADR (ARR (V "ly") "ffn_pre_norm_2_args")]) ]);
                    DECL p_ten "r_in" (V "xf_moe");
                    IF1 (ARR (V "ly") "ffn_gate_inp_s")
                      (set_rmsnorm (ARR (V "ly") "moe_router_norm_args") (ARR (V "pm") "n_embd") (ARR (V "pm") "eps_p16") (Some (V "NULL"))
                       ++ [ SET (V "r_in") (CALL "ptlf_graph_rmsnorm_p16" [V "ctx"; V "x"; ADR (ARR (V "ly") "moe_router_norm_args")]);
                            SET (V "r_in") (CALL "ptlf_graph_scale_p16" [V "ctx"; V "r_in"; CALL "p16_rsqrt" [CALL "p16_of_pos_int" [CAST CT_I32 (ARR (V "pm") "n_embd")]]]);
                            SET (V "r_in") (CALL "ptlf_graph_mul_row_p16" [V "ctx"; V "r_in"; ARR (V "ly") "ffn_gate_inp_s"]) ]);
                    DECL p_ten "r_logits" (CALL "ptlf_graph_bias_add" [V "ctx"; CALL "ptlf_graph_native_gemm" [V "ctx"; ADR (ARR (V "ly") "ffn_gate_inp_raw"); V "r_in"]; ARR (V "ly") "ffn_gate_inp_b"]);
                    DECL p_ten "r_weights" (V "NULL");
                    DECL p_ten "r_ids" (CALL "ptlf_graph_moe_route_p16" [V "ctx"; V "r_logits"; ADR (ARR (V "ly") "moe_route_args"); ADR (V "r_weights")]);
                    DECL p_ten "gate" (CALL "ptlf_graph_moe_bias_add" [V "ctx"; CALL "ptlf_graph_moe_mmid_native" [V "ctx"; ADR (ARR (V "ly") "w_gate_exps_raw"); V "xf_moe"; V "r_ids"]; V "r_ids"; ARR (V "ly") "w_gate_exps_b"]);
                    DECL p_ten "up"   (CALL "ptlf_graph_moe_bias_add" [V "ctx"; CALL "ptlf_graph_moe_mmid_native" [V "ctx"; ADR (ARR (V "ly") "w_up_exps_raw");   V "xf_moe"; V "r_ids"]; V "r_ids"; ARR (V "ly") "w_up_exps_b"]);
                    DECL p_ten "ff_h"
                      (TERN (ARR (V "ly") "swiglu_limit")
                            (CALL "ptlf_graph_swiglu_clamped" [V "ctx"; V "gate"; V "up"; V "ly"])
                            (TERN (ARR (V "ly") "use_geglu") (CALL "ptlf_graph_geglu" [V "ctx"; V "gate"; V "up"]) (CALL "ptlf_graph_swiglu" [V "ctx"; V "gate"; V "up"])));
                    DECL p_ten "down" (CALL "ptlf_graph_moe_bias_add" [V "ctx"; CALL "ptlf_graph_moe_mmid_native" [V "ctx"; ADR (ARR (V "ly") "w_down_exps_raw"); V "ff_h"; V "r_ids"]; V "r_ids"; ARR (V "ly") "w_down_exps_b"]);
                    SET (V "ff_out") (CALL "ptlf_graph_moe_combine_p16" [V "ctx"; V "down"; V "r_weights"]);
                    IF1 (ARR (V "ly") "ffn_post_norm_2")
                      (set_rmsnorm (ARR (V "ly") "ffn_post_norm_2_args") (ARR (V "pm") "n_embd") (ARR (V "pm") "eps_p16") (Some (ARR (V "ly") "ffn_post_norm_2"))
                       ++ [ SET (V "ff_out") (CALL "ptlf_graph_rmsnorm_p16" [V "ctx"; V "ff_out"; ADR (ARR (V "ly") "ffn_post_norm_2_args")]) ]);
                    IF2 (FLD (ARR (V "ly") "w_gate_raw") "data")
                      [ DECL p_ten "dg" (CALL "ptlf_graph_native_gemm" [V "ctx"; ADR (ARR (V "ly") "w_gate_raw"); V "xf_norm"]);
                        DECL p_ten "du" (CALL "ptlf_graph_native_gemm" [V "ctx"; ADR (ARR (V "ly") "w_up_raw");   V "xf_norm"]);
                        DECL p_ten "dh" (TERN (ARR (V "ly") "use_geglu") (CALL "ptlf_graph_geglu" [V "ctx"; V "dg"; V "du"]) (CALL "ptlf_graph_swiglu" [V "ctx"; V "dg"; V "du"]));
                        DECL p_ten "dm" (CALL "ptlf_graph_native_gemm" [V "ctx"; ADR (ARR (V "ly") "w_down_raw"); V "dh"]);
                        IF1 (ARR (V "ly") "ffn_post_norm_1")
                          (set_rmsnorm (ARR (V "ly") "ffn_post_norm_1_args") (ARR (V "pm") "n_embd") (ARR (V "pm") "eps_p16") (Some (ARR (V "ly") "ffn_post_norm_1"))
                           ++ [ SET (V "dm") (CALL "ptlf_graph_rmsnorm_p16" [V "ctx"; V "dm"; ADR (ARR (V "ly") "ffn_post_norm_1_args")]) ]);
                        SET (V "ff_out") (CALL "ptlf_graph_add" [V "ctx"; V "ff_out"; V "dm"]) ]
                      [ IF1 (FLD (ARR (V "ly") "w_gate_shexp_raw") "data")
                          [ DECL p_ten "sg" (CALL "ptlf_graph_native_gemm" [V "ctx"; ADR (ARR (V "ly") "w_gate_shexp_raw"); V "xf_norm"]);
                            DECL p_ten "su" (CALL "ptlf_graph_native_gemm" [V "ctx"; ADR (ARR (V "ly") "w_up_shexp_raw");   V "xf_norm"]);
                            DECL p_ten "sh" (TERN (ARR (V "ly") "use_geglu") (CALL "ptlf_graph_geglu" [V "ctx"; V "sg"; V "su"]) (CALL "ptlf_graph_swiglu" [V "ctx"; V "sg"; V "su"]));
                            SET (V "ff_out") (CALL "ptlf_graph_add" [V "ctx"; V "ff_out"; CALL "ptlf_graph_native_gemm" [V "ctx"; ADR (ARR (V "ly") "w_down_shexp_raw"); V "sh"]]) ] ] ]
                  [ DECL p_ten "gate" (CALL "ptlf_graph_native_gemm" [V "ctx"; ADR (ARR (V "ly") "w_gate_raw"); V "xf_norm"]);
                    DECL p_ten "up"   (CALL "ptlf_graph_native_gemm" [V "ctx"; ADR (ARR (V "ly") "w_up_raw");   V "xf_norm"]);
                    DECL p_ten "ff_h" (TERN (ARR (V "ly") "use_geglu") (CALL "ptlf_graph_geglu" [V "ctx"; V "gate"; V "up"]) (CALL "ptlf_graph_swiglu" [V "ctx"; V "gate"; V "up"]));
                    SET (V "ff_out")  (CALL "ptlf_graph_native_gemm" [V "ctx"; ADR (ARR (V "ly") "w_down_raw"); V "ff_h"]) ];
                IF1 (ARR (V "ly") "ffn_post_norm")
                  (set_rmsnorm (ARR (V "ly") "ffn_post_norm_args") (ARR (V "pm") "n_embd") (ARR (V "pm") "eps_p16") (Some (ARR (V "ly") "ffn_post_norm"))
                   ++ [ SET (V "ff_out") (CALL "ptlf_graph_rmsnorm_p16" [V "ctx"; V "ff_out"; ADR (ARR (V "ly") "ffn_post_norm_args")]) ]);
                SET (V "x") (CALL "ptlf_graph_add" [V "ctx"; V "x"; V "ff_out"]);
                IF2 (V "has_altup")
                  [ DECL p_ten "corrected" (CALL "ptlf_graph_altup_correct" [V "ctx"; V "pm"; V "ly"; V "preds"; V "x"]);
                    IF1 (LAND (V "has_ple") (LAND (FLD (ARR (V "ly") "per_layer_inp_gate_raw") "data") (FLD (ARR (V "ly") "per_layer_proj_raw") "data")))
                      [ DECL p_ten "fp" (CALL "ggml_view_2d" [V "ctx"; V "corrected"; ARR (V "pm") "n_embd"; V "n_tokens"; IDX (ARR (V "corrected") "nb") (ZI 1); MUL (MUL (CAST CT_Size (ARR (V "pm") "i_altup_act")) (CAST CT_Size (V "n_tokens"))) (IDX (ARR (V "corrected") "nb") (ZI 1))]);
                        SET (V "fp") (CALL "ptlf_graph_mul_row_p16" [V "ctx"; V "fp"; ARR (V "ly") "altup_correct_scale"]);
                        SET (V "fp") (CALL "ptlf_graph_gelu_p16" [V "ctx"; CALL "ptlf_graph_native_gemm" [V "ctx"; ADR (ARR (V "ly") "per_layer_inp_gate_raw"); V "fp"]]);
                        DECL p_ten "ple_l" (CALL "ggml_view_2d" [V "ctx"; V "inp_per_layer"; ARR (V "pm") "n_embd_per_layer"; V "n_tokens"; IDX (ARR (V "inp_per_layer") "nb") (ZI 1); MUL (MUL (CAST CT_Size (V "l")) (CAST CT_Size (V "n_tokens"))) (IDX (ARR (V "inp_per_layer") "nb") (ZI 1))]);
                        SET (V "fp") (CALL "ptlf_graph_mul" [V "ctx"; V "fp"; V "ple_l"]);
                        SET (V "fp") (CALL "ptlf_graph_native_gemm" [V "ctx"; ADR (ARR (V "ly") "per_layer_proj_raw"); V "fp"]);
                        IF1 (ARR (V "ly") "per_layer_post_norm")
                          (set_rmsnorm (ARR (V "ly") "per_layer_post_norm_args") (ARR (V "pm") "n_embd") (ARR (V "pm") "eps_p16") (Some (ARR (V "ly") "per_layer_post_norm"))
                           ++ [ SET (V "fp") (CALL "ptlf_graph_rmsnorm_p16" [V "ctx"; V "fp"; ADR (ARR (V "ly") "per_layer_post_norm_args")]) ]);
                        SET (V "corrected") (CALL "ptlf_graph_altup_ple_add" [V "ctx"; V "pm"; V "corrected"; V "fp"]) ];
                    SET (V "streams") (V "corrected") ]
                  [ IF1 (LAND (V "has_ple") (LAND (FLD (ARR (V "ly") "per_layer_inp_gate_raw") "data") (FLD (ARR (V "ly") "per_layer_proj_raw") "data")))
                      [ DECL p_ten "pe" (CALL "ptlf_graph_gelu_p16" [V "ctx"; CALL "ptlf_graph_native_gemm" [V "ctx"; ADR (ARR (V "ly") "per_layer_inp_gate_raw"); V "x"]]);
                        DECL p_ten "ple_l" (CALL "ggml_view_2d" [V "ctx"; V "inp_per_layer"; ARR (V "pm") "n_embd_per_layer"; V "n_tokens"; IDX (ARR (V "inp_per_layer") "nb") (ZI 1); MUL (MUL (CAST CT_Size (V "l")) (CAST CT_Size (V "n_tokens"))) (IDX (ARR (V "inp_per_layer") "nb") (ZI 1))]);
                        SET (V "pe") (CALL "ptlf_graph_mul" [V "ctx"; V "pe"; V "ple_l"]);
                        SET (V "pe") (CALL "ptlf_graph_native_gemm" [V "ctx"; ADR (ARR (V "ly") "per_layer_proj_raw"); V "pe"]);
                        IF1 (ARR (V "ly") "per_layer_post_norm")
                          (set_rmsnorm (ARR (V "ly") "per_layer_post_norm_args") (ARR (V "pm") "n_embd") (ARR (V "pm") "eps_p16") (Some (ARR (V "ly") "per_layer_post_norm"))
                           ++ [ SET (V "pe") (CALL "ptlf_graph_rmsnorm_p16" [V "ctx"; V "pe"; ADR (ARR (V "ly") "per_layer_post_norm_args")]) ]);
                        SET (V "x") (CALL "ptlf_graph_add" [V "ctx"; V "x"; V "pe"]) ];
                    IF1 (ARR (V "ly") "out_scale")
                      [ SET (V "x") (CALL "ptlf_graph_scale_p16" [V "ctx"; V "x"; IDX (ARR (V "ly") "out_scale") (ZI 0)]) ] ] ]);
        EX (CALL "free" [V "kv_syncs"]);
        IF1 (V "has_altup")
          [ SET (V "x") (CALL "ptlf_graph_altup_unembed" [V "ctx"; V "pm"; V "streams"; CAST CT_I32 (V "n_tokens")]) ];
        DECL p_ten "x_out" (V "x");
        IF2 (NE (V "t_out_ids") (V "NULL"))
          [ SET (V "x_out") (CALL "ptlf_graph_gather_rows" [V "ctx"; V "x"; V "t_out_ids"]) ]
          [ IF1 (LT (V "n_outputs") (V "n_tokens"))
              [ SET (V "x_out") (CALL "ggml_view_2d" [V "ctx"; V "x"; IDX (ARR (V "x") "ne") (ZI 0); V "n_outputs"; IDX (ARR (V "x") "nb") (ZI 1); MUL (CAST CT_Size (SUB (V "n_tokens") (V "n_outputs"))) (IDX (ARR (V "x") "nb") (ZI 1))]) ] ];
        SET (FLD (ARR (V "pm") "out_norm_args") "n_cols") (CAST CT_Size (ARR (V "pm") "n_embd"));
        SET (FLD (ARR (V "pm") "out_norm_args") "eps")    (ARR (V "pm") "eps_p16");
        SET (FLD (ARR (V "pm") "out_norm_args") "gamma")  (ARR (V "pm") "output_norm");
        DECL p_ten "x_out_norm" (CALL "ptlf_graph_rmsnorm_p16" [V "ctx"; V "x_out"; ADR (ARR (V "pm") "out_norm_args")]);
        DECL p_ten "logits_p16" (CALL "ptlf_graph_native_gemm" [V "ctx"; ADR (ARR (V "pm") "output_w_raw"); V "x_out_norm"]);
        IF1 (NE (ARR (V "pm") "final_softcap_p16") (ZI 0))
          [ SET (V "logits_p16") (CALL "ptlf_graph_softcap" [V "ctx"; V "logits_p16"; ADR (ARR (V "pm") "final_softcap_p16")]) ];
        RET (CALL "ptlf_graph_decode_f32" [V "ctx"; V "logits_p16"])
      ]
  ].

(* --------------------------------------------------------------------- *)
(* 14. Full Header AST Assembly and No-Float Purity Proof                *)
(* --------------------------------------------------------------------- *)

Definition ptlf_graph_core_ast : list cdecl :=
  ptlf_graph_elem_ast
  ++ ptlf_graph_structs_ast
  ++ ptlf_graph_m7_ops_ast
  ++ ptlf_graph_gemm_ast
  ++ ptlf_graph_radix_ast
  ++ ptlf_graph_moe_ast
  ++ ptlf_graph_gemma4_dn_ast
  ++ ptlf_graph_native_ast
  ++ ptlf_graph_altup_ast
  ++ ptlf_graph_builders_ast.

Theorem ptlf_graph_core_no_float : decls_no_float ptlf_graph_core_ast = true.
Proof.
  vm_compute. reflexivity.
Qed.

Definition ptlf_graph_ast : list cdecl :=
  ptlf_graph_header_ast
  ++ ptlf_graph_boundary_ast
  ++ ptlf_graph_core_ast.

Definition ptlf_cgraph_files : list (string * string) :=
  [ ("ptlf_graph.h", print_header ptlf_graph_ast) ].

(* --------------------------------------------------------------------- *)
(* 15. Ltac2 File Emitter                                                *)
(* --------------------------------------------------------------------- *)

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
  emit_files (Std.eval_vm None constr:(ptlf_cgraph_files)).
  exact I.
Qed.
