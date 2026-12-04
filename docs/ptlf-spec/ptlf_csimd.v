(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_csimd.v -- Emit SIMD-vectorized (AVX512, AVX2, NEON, AMX,        *)
(*                 scalar) PTLF16 and m32 vector kernels from typed AST. *)
(*                                                                       *)
(* Outputs (via @@FILE markers):                                         *)
(*   ptlf_simd.h -- Vectorized branchless PTLF16/m32 ops.                *)
(* ===================================================================== *)

From Stdlib Require Import List ZArith Bool String Ascii.
From PTLF Require Import ptlf_cast.
From Ltac2 Require Import Ltac2.
Import ListNotations.

Open Scope string_scope.
Open Scope Z_scope.

(* --------------------------------------------------------------------- *)
(* 1. Local AST Shorthands                                               *)
(* --------------------------------------------------------------------- *)

Definition t_m128    : ctype := CT_Named "__m128i".
Definition t_mask32  : ctype := CT_Named "__mmask32".
Definition t_u8x8    : ctype := CT_Named "uint8x8_t".
Definition t_u8x8x2  : ctype := CT_Named "uint8x8x2_t".
Definition t_u8x16   : ctype := CT_Named "uint8x16_t".
Definition t_i8x16   : ctype := CT_Named "int8x16_t".
Definition t_u16x4   : ctype := CT_Named "uint16x4_t".
Definition t_i32x4   : ctype := CT_Named "int32x4_t".
Definition t_u32x4   : ctype := CT_Named "uint32x4_t".
Definition t_i32x2   : ctype := CT_Named "int32x2_t".
Definition t_acc     : ctype := CT_Named "ptlf_acc_t".
Definition t_acc4    : ctype := CT_Named "ptlf_acc4_t".
Definition t_acc8    : ctype := CT_Named "ptlf_acc8_t".
Definition t_m32elem : ctype := CT_Named "ptlf_m32_elem_t".
Definition t_amxcfg  : ctype := CT_Named "ptlf_amx_tilecfg_t".
Definition t_long    : ctype := CT_Named "long".
Definition t_char    : ctype := CT_Named "char".

Definition ptr  (t : ctype) : ctype := CT_Ptr false t.
Definition cptr (t : ctype) : ctype := CT_Ptr true  t.

Definition V := CE_Var.
Definition I := CE_Int.
Definition U := CE_UInt.
Definition C := CE_Call.
Definition cast := CE_Cast.
Definition idx := CE_Idx.
Definition fld := CE_Field.
Definition arr := CE_Arrow.
Definition tern := CE_Tern.

Definition add  a b := CE_Bin CB_Add  a b.
Definition sub  a b := CE_Bin CB_Sub  a b.
Definition mul  a b := CE_Bin CB_Mul  a b.
Definition div_ a b := CE_Bin CB_Div  a b.
Definition shl  a b := CE_Bin CB_Shl  a b.
Definition shr  a b := CE_Bin CB_Shr  a b.
Definition band a b := CE_Bin CB_And  a b.
Definition bxor a b := CE_Bin CB_Xor  a b.
Definition land a b := CE_Bin CB_LAnd a b.
Definition lor  a b := CE_Bin CB_LOr  a b.
Definition ceq  a b := CE_Bin CB_Eq   a b.
Definition cne  a b := CE_Bin CB_Ne   a b.
Definition clt  a b := CE_Bin CB_Lt   a b.
Definition cle  a b := CE_Bin CB_Le   a b.
Definition cgt  a b := CE_Bin CB_Gt   a b.
Definition cge  a b := CE_Bin CB_Ge   a b.

Definition neg     a := CE_Un CU_Neg    a.
Definition lnot    a := CE_Un CU_Not    a.
Definition bnot    a := CE_Un CU_BitNot a.
Definition deref   a := CE_Un CU_Deref  a.
Definition addr    a := CE_Un CU_Addr   a.
Definition preinc  a := CE_Un CU_PreInc a.
Definition postinc a := CE_Post true a.

Definition decl   ty x e := CS_Decl false false ty x (Some e).
Definition decl0  ty x   := CS_Decl false false ty x None.
Definition cdecl_ ty x e := CS_Decl true  false ty x (Some e).
Definition sdecl  ty x e := CS_Decl false true  ty x (Some e).
Definition set_   l r    := CS_Assign l CA_Eq  r.
Definition addeq  l r    := CS_Assign l CA_Add r.
Definition ret    e      := CS_Return (Some e).
Definition retv          := CS_Return None.
Definition if1    c t    := CS_If c t [].
Definition ife    c t f  := CS_If c t f.

Definition for_inc ty v lo hi body :=
  CS_For (decl ty v lo) (clt (V v) hi) (CS_Expr (preinc (V v))) body.

Definition for_inc_le ty v lo hi body :=
  CS_For (decl ty v lo) (cle (V v) hi) (CS_Expr (preinc (V v))) body.

Definition for_tail v hi body :=
  CS_For CS_Skip (clt (V v) hi) (CS_Expr (preinc (V v))) body.

Definition for_step v step hi body :=
  CS_For CS_Skip (cle (add (V v) (I step)) hi) (addeq (V v) (I step)) body.

(* Shared SIMD horizontal max helpers *)
Definition hmax_m128_stmts (mx_expr : cexpr) (dst_var : string) (decl_dst : bool) : list cstmt :=
  [ decl t_m128 "mx" mx_expr;
    set_ (V "mx") (C "_mm_max_epu16" [V "mx"; C "_mm_shuffle_epi32" [V "mx"; I 78]]);
    set_ (V "mx") (C "_mm_max_epu16" [V "mx"; C "_mm_shuffle_epi32" [V "mx"; I 177]]);
    set_ (V "mx") (C "_mm_max_epu16" [V "mx"; C "_mm_shufflelo_epi16" [V "mx"; I 177]]);
    if decl_dst
    then decl CT_U16 dst_var (cast CT_U16 (C "_mm_extract_epi16" [V "mx"; I 0]))
    else set_ (V dst_var) (cast CT_U16 (C "_mm_extract_epi16" [V "mx"; I 0])) ].

Definition hmax_avx512_stmts (v512 : cexpr) (dst_var : string) (decl_dst : bool) : list cstmt :=
  decl CT_Vec256 "v256"
    (C "_mm256_max_epu16" [C "_mm512_castsi512_si256" [v512]; C "_mm512_extracti64x4_epi64" [v512; I 1]])
  :: hmax_m128_stmts
       (C "_mm_max_epu16" [C "_mm256_castsi256_si128" [V "v256"]; C "_mm256_extracti128_si256" [V "v256"; I 1]])
       dst_var decl_dst.

Definition hmax_avx2_stmts (v256 : cexpr) (dst_var : string) (decl_dst : bool) : list cstmt :=
  hmax_m128_stmts
    (C "_mm_max_epu16" [C "_mm256_castsi256_si128" [v256]; C "_mm256_extracti128_si256" [v256; I 1]])
    dst_var decl_dst.

Definition hmax_neon_stmts (v128 : cexpr) (dst_var : string) (decl_dst : bool) : list cstmt :=
  [ CS_IfDef "defined(__aarch64__)"
      [ if decl_dst
        then decl CT_U16 dst_var (C "vmaxvq_u16" [v128])
        else set_ (V dst_var) (C "vmaxvq_u16" [v128]) ]
      [ decl t_u16x4 "m4" (C "vmax_u16" [C "vget_low_u16" [v128]; C "vget_high_u16" [v128]]);
        set_ (V "m4") (C "vpmax_u16" [V "m4"; V "m4"]);
        set_ (V "m4") (C "vpmax_u16" [V "m4"; V "m4"]);
        if decl_dst
        then decl CT_U16 dst_var (C "vget_lane_u16" [V "m4"; I 0])
        else set_ (V dst_var) (C "vget_lane_u16" [V "m4"; I 0]) ] ].

(* Shared m32 mixed-m setup constants *)
Definition m32_mixed_setup_stmts : list cstmt :=
  [ cdecl_ CT_I16 "lvls_w"   (cast CT_I16 (sub (shl (I 1) (V "Bw")) (I 1)));
    cdecl_ CT_I16 "lvls_a"   (cast CT_I16 (sub (shl (I 1) (V "Ba")) (I 1)));
    cdecl_ CT_I16 "stride_w" (cast CT_I16 (mul (I 16) (shl (I 1) (sub (I 7) (V "Bw")))));
    cdecl_ CT_I16 "stride_a" (cast CT_I16 (mul (I 16) (shl (I 1) (sub (I 7) (V "Ba"))))) ].

(* --------------------------------------------------------------------- *)
(* 2. Mixed-m Vectorized Relative Product Kernels                        *)
(* --------------------------------------------------------------------- *)

Definition fn_m32_mixed_rel_prod_vec : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_m32_mixed_rel_prod_vec"
    [(ptr CT_U16, "out"); (CT_Int, "Bw"); (CT_Int, "Ba");
     (cptr CT_U8, "ws"); (cptr CT_U8, "as_"); (CT_Size, "n")]
    [ decl CT_Size "i" (I 0);
      CS_IfDef "defined(__AVX512BW__)"
        (m32_mixed_setup_stmts ++
         [ cdecl_ CT_Vec512 "v_zero"   (C "_mm512_setzero_si512" []);
           cdecl_ CT_Vec512 "v_bias"   (C "_mm512_set1_epi16" [cast CT_I16 (V "PTLF_BIAS16")]);
           cdecl_ CT_Vec512 "v_one"    (C "_mm512_set1_epi16" [I 1]);
           cdecl_ CT_Vec512 "v_sign16" (C "_mm512_set1_epi16" [cast CT_I16 (V "PTLF_SIGN16")]);
           cdecl_ CT_Vec512 "v_lw"     (C "_mm512_set1_epi16" [V "lvls_w"]);
           cdecl_ CT_Vec512 "v_la"     (C "_mm512_set1_epi16" [V "lvls_a"]);
           cdecl_ CT_Vec512 "v_sw"     (C "_mm512_set1_epi16" [V "stride_w"]);
           cdecl_ CT_Vec512 "v_sa"     (C "_mm512_set1_epi16" [V "stride_a"]);
           cdecl_ CT_Vec512 "v_mask7f" (C "_mm512_set1_epi16" [I 127]);
           cdecl_ CT_Vec512 "v_mask80" (C "_mm512_set1_epi16" [I 128]);
           for_step "i" 32 (V "n")
             [ cdecl_ CT_Vec512 "vw_raw" (C "_mm512_cvtepu8_epi16" [C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (add (V "ws") (V "i"))]]);
               cdecl_ CT_Vec512 "va_raw" (C "_mm512_cvtepu8_epi16" [C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (add (V "as_") (V "i"))]]);
               cdecl_ CT_Vec512 "v_jw"   (C "_mm512_and_si512" [V "vw_raw"; V "v_mask7f"]);
               cdecl_ CT_Vec512 "v_ja"   (C "_mm512_and_si512" [V "va_raw"; V "v_mask7f"]);
               cdecl_ CT_Vec512 "v_nw"   (C "_mm512_and_si512" [V "vw_raw"; V "v_mask80"]);
               cdecl_ CT_Vec512 "v_na"   (C "_mm512_and_si512" [V "va_raw"; V "v_mask80"]);
               cdecl_ t_mask32  "k_nz"   (cast t_mask32 (band (C "_mm512_cmpgt_epi16_mask" [V "v_jw"; V "v_zero"])
                                                              (C "_mm512_cmpgt_epi16_mask" [V "v_ja"; V "v_zero"])));
               cdecl_ CT_Vec512 "v_dw"   (C "_mm512_mullo_epi16" [C "_mm512_sub_epi16" [V "v_lw"; V "v_jw"]; V "v_sw"]);
               cdecl_ CT_Vec512 "v_da"   (C "_mm512_mullo_epi16" [C "_mm512_sub_epi16" [V "v_la"; V "v_ja"]; V "v_sa"]);
               cdecl_ CT_Vec512 "v_r"    (C "_mm512_max_epi16" [V "v_one"; C "_mm512_sub_epi16" [V "v_bias"; C "_mm512_add_epi16" [V "v_dw"; V "v_da"]]]);
               cdecl_ t_mask32  "k_sx"   (C "_mm512_cmpgt_epi16_mask" [C "_mm512_xor_si512" [V "v_nw"; V "v_na"]; V "v_zero"]);
               cdecl_ CT_Vec512 "v_sg"   (C "_mm512_or_si512" [V "v_r"; C "_mm512_maskz_mov_epi16" [V "k_sx"; V "v_sign16"]]);
               CS_Expr (C "_mm512_storeu_si512" [cast (ptr CT_Vec512) (add (V "out") (V "i"));
                                                 C "_mm512_maskz_mov_epi16" [V "k_nz"; V "v_sg"]]) ] ])
        [ CS_IfDef "defined(__AVX2__)"
            (m32_mixed_setup_stmts ++
             [ cdecl_ CT_Vec256 "v_zero"   (C "_mm256_setzero_si256" []);
               cdecl_ CT_Vec256 "v_bias"   (C "_mm256_set1_epi16" [cast CT_I16 (V "PTLF_BIAS16")]);
               cdecl_ CT_Vec256 "v_one"    (C "_mm256_set1_epi16" [I 1]);
               cdecl_ CT_Vec256 "v_sign16" (C "_mm256_set1_epi16" [cast CT_I16 (V "PTLF_SIGN16")]);
               cdecl_ CT_Vec256 "v_lw"     (C "_mm256_set1_epi16" [V "lvls_w"]);
               cdecl_ CT_Vec256 "v_la"     (C "_mm256_set1_epi16" [V "lvls_a"]);
               cdecl_ CT_Vec256 "v_sw"     (C "_mm256_set1_epi16" [V "stride_w"]);
               cdecl_ CT_Vec256 "v_sa"     (C "_mm256_set1_epi16" [V "stride_a"]);
               cdecl_ CT_Vec256 "v_mask7f" (C "_mm256_set1_epi16" [I 127]);
               cdecl_ CT_Vec256 "v_mask80" (C "_mm256_set1_epi16" [I 128]);
               for_step "i" 16 (V "n")
                 [ cdecl_ CT_Vec256 "vw_raw" (C "_mm256_cvtepu8_epi16" [C "_mm_loadu_si128" [cast (cptr t_m128) (add (V "ws") (V "i"))]]);
                   cdecl_ CT_Vec256 "va_raw" (C "_mm256_cvtepu8_epi16" [C "_mm_loadu_si128" [cast (cptr t_m128) (add (V "as_") (V "i"))]]);
                   cdecl_ CT_Vec256 "v_jw"   (C "_mm256_and_si256" [V "vw_raw"; V "v_mask7f"]);
                   cdecl_ CT_Vec256 "v_ja"   (C "_mm256_and_si256" [V "va_raw"; V "v_mask7f"]);
                   cdecl_ CT_Vec256 "v_nw"   (C "_mm256_and_si256" [V "vw_raw"; V "v_mask80"]);
                   cdecl_ CT_Vec256 "v_na"   (C "_mm256_and_si256" [V "va_raw"; V "v_mask80"]);
                   cdecl_ CT_Vec256 "v_nz"   (C "_mm256_and_si256" [C "_mm256_cmpgt_epi16" [V "v_jw"; V "v_zero"];
                                                                    C "_mm256_cmpgt_epi16" [V "v_ja"; V "v_zero"]]);
                   cdecl_ CT_Vec256 "v_dw"   (C "_mm256_mullo_epi16" [C "_mm256_sub_epi16" [V "v_lw"; V "v_jw"]; V "v_sw"]);
                   cdecl_ CT_Vec256 "v_da"   (C "_mm256_mullo_epi16" [C "_mm256_sub_epi16" [V "v_la"; V "v_ja"]; V "v_sa"]);
                   cdecl_ CT_Vec256 "v_r"    (C "_mm256_max_epi16" [V "v_one"; C "_mm256_sub_epi16" [V "v_bias"; C "_mm256_add_epi16" [V "v_dw"; V "v_da"]]]);
                   cdecl_ CT_Vec256 "v_sxor" (C "_mm256_cmpgt_epi16" [C "_mm256_xor_si256" [V "v_nw"; V "v_na"]; V "v_zero"]);
                   cdecl_ CT_Vec256 "v_sg"   (C "_mm256_or_si256" [V "v_r"; C "_mm256_and_si256" [V "v_sxor"; V "v_sign16"]]);
                   CS_Expr (C "_mm256_storeu_si256" [cast (ptr CT_Vec256) (add (V "out") (V "i"));
                                                     C "_mm256_and_si256" [V "v_nz"; V "v_sg"]]) ] ])
            [ CS_IfDef "defined(__ARM_NEON)"
                (m32_mixed_setup_stmts ++
                 [ cdecl_ CT_Vec128_I16 "v_zero"   (C "vdupq_n_s16" [I 0]);
                   cdecl_ CT_Vec128_I16 "v_bias"   (C "vdupq_n_s16" [cast CT_I16 (V "PTLF_BIAS16")]);
                   cdecl_ CT_Vec128_I16 "v_one"    (C "vdupq_n_s16" [I 1]);
                   cdecl_ CT_Vec128_U16 "v_sign16" (C "vdupq_n_u16" [cast CT_U16 (V "PTLF_SIGN16")]);
                   cdecl_ CT_Vec128_I16 "v_lw"     (C "vdupq_n_s16" [V "lvls_w"]);
                   cdecl_ CT_Vec128_I16 "v_la"     (C "vdupq_n_s16" [V "lvls_a"]);
                   cdecl_ CT_Vec128_I16 "v_sw"     (C "vdupq_n_s16" [V "stride_w"]);
                   cdecl_ CT_Vec128_I16 "v_sa"     (C "vdupq_n_s16" [V "stride_a"]);
                   cdecl_ t_u8x8        "v_mask7f" (C "vdup_n_u8" [I 127]);
                   cdecl_ t_u8x8        "v_mask80" (C "vdup_n_u8" [I 128]);
                   for_step "i" 8 (V "n")
                     [ cdecl_ t_u8x8        "vw_raw" (C "vld1_u8" [add (V "ws") (V "i")]);
                       cdecl_ t_u8x8        "va_raw" (C "vld1_u8" [add (V "as_") (V "i")]);
                       cdecl_ CT_Vec128_I16 "v_jw"   (C "vreinterpretq_s16_u16" [C "vmovl_u8" [C "vand_u8" [V "vw_raw"; V "v_mask7f"]]]);
                       cdecl_ CT_Vec128_I16 "v_ja"   (C "vreinterpretq_s16_u16" [C "vmovl_u8" [C "vand_u8" [V "va_raw"; V "v_mask7f"]]]);
                       cdecl_ t_u8x8        "v_nx"   (C "veor_u8" [C "vand_u8" [V "vw_raw"; V "v_mask80"]; C "vand_u8" [V "va_raw"; V "v_mask80"]]);
                       cdecl_ CT_Vec128_U16 "v_nz"   (C "vandq_u16" [C "vcgtq_s16" [V "v_jw"; V "v_zero"]; C "vcgtq_s16" [V "v_ja"; V "v_zero"]]);
                       cdecl_ CT_Vec128_I16 "v_dw"   (C "vmulq_s16" [C "vsubq_s16" [V "v_lw"; V "v_jw"]; V "v_sw"]);
                       cdecl_ CT_Vec128_I16 "v_da"   (C "vmulq_s16" [C "vsubq_s16" [V "v_la"; V "v_ja"]; V "v_sa"]);
                       cdecl_ CT_Vec128_U16 "v_r"    (C "vreinterpretq_u16_s16" [C "vmaxq_s16" [V "v_one"; C "vsubq_s16" [V "v_bias"; C "vaddq_s16" [V "v_dw"; V "v_da"]]]]);
                       cdecl_ CT_Vec128_U16 "v_sxor" (C "vcgtq_s16" [C "vreinterpretq_s16_u16" [C "vmovl_u8" [V "v_nx"]]; V "v_zero"]);
                       cdecl_ CT_Vec128_U16 "v_sg"   (C "vorrq_u16" [V "v_r"; C "vandq_u16" [V "v_sxor"; V "v_sign16"]]);
                       CS_Expr (C "vst1q_u16" [add (V "out") (V "i"); C "vandq_u16" [V "v_nz"; V "v_sg"]]) ] ])
                [] ] ];
      for_tail "i" (V "n")
        [ set_ (idx (V "out") (V "i"))
               (C "m32_mixed_rel_prod" [V "Bw"; V "Ba"; C "m32_unpack_u8" [idx (V "ws") (V "i")]; C "m32_unpack_u8" [idx (V "as_") (V "i")]]) ] ].

Definition fn_m32_mixed_rel_prod_u4_vec : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_m32_mixed_rel_prod_u4_vec"
    [(ptr CT_U16, "out"); (CT_Int, "Bw"); (CT_Int, "Ba");
     (cptr CT_U8, "ws4"); (cptr CT_U8, "as_"); (CT_Size, "n")]
    [ decl CT_Size "i" (I 0);
      CS_IfDef "defined(__AVX512BW__)"
        (m32_mixed_setup_stmts ++
         [ cdecl_ CT_Vec512 "v_zero"   (C "_mm512_setzero_si512" []);
           cdecl_ CT_Vec512 "v_bias"   (C "_mm512_set1_epi16" [cast CT_I16 (V "PTLF_BIAS16")]);
           cdecl_ CT_Vec512 "v_one"    (C "_mm512_set1_epi16" [I 1]);
           cdecl_ CT_Vec512 "v_sign16" (C "_mm512_set1_epi16" [cast CT_I16 (V "PTLF_SIGN16")]);
           cdecl_ CT_Vec512 "v_lw"     (C "_mm512_set1_epi16" [V "lvls_w"]);
           cdecl_ CT_Vec512 "v_la"     (C "_mm512_set1_epi16" [V "lvls_a"]);
           cdecl_ CT_Vec512 "v_sw"     (C "_mm512_set1_epi16" [V "stride_w"]);
           cdecl_ CT_Vec512 "v_sa"     (C "_mm512_set1_epi16" [V "stride_a"]);
           cdecl_ t_m128    "v_nib"    (C "_mm_set1_epi8" [I 15]);
           cdecl_ CT_Vec512 "v_mask07" (C "_mm512_set1_epi16" [I 7]);
           cdecl_ CT_Vec512 "v_mask08" (C "_mm512_set1_epi16" [I 8]);
           cdecl_ CT_Vec512 "v_mask7f" (C "_mm512_set1_epi16" [I 127]);
           cdecl_ CT_Vec512 "v_mask80" (C "_mm512_set1_epi16" [I 128]);
           for_step "i" 32 (V "n")
             [ cdecl_ t_m128    "raw16"  (C "_mm_loadu_si128" [cast (cptr t_m128) (add (V "ws4") (shr (V "i") (I 1)))]);
               cdecl_ t_m128    "lo"     (C "_mm_and_si128" [V "raw16"; V "v_nib"]);
               cdecl_ t_m128    "hi"     (C "_mm_and_si128" [C "_mm_srli_epi16" [V "raw16"; I 4]; V "v_nib"]);
               cdecl_ CT_Vec256 "unp32"  (C "_mm256_inserti128_si256" [C "_mm256_castsi128_si256" [C "_mm_unpacklo_epi8" [V "lo"; V "hi"]];
                                                                       C "_mm_unpackhi_epi8" [V "lo"; V "hi"]; I 1]);
               cdecl_ CT_Vec512 "vw_raw" (C "_mm512_cvtepu8_epi16" [V "unp32"]);
               cdecl_ CT_Vec512 "va_raw" (C "_mm512_cvtepu8_epi16" [C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (add (V "as_") (V "i"))]]);
               cdecl_ CT_Vec512 "v_jw"   (C "_mm512_and_si512" [V "vw_raw"; V "v_mask07"]);
               cdecl_ CT_Vec512 "v_ja"   (C "_mm512_and_si512" [V "va_raw"; V "v_mask7f"]);
               cdecl_ CT_Vec512 "v_nw"   (C "_mm512_slli_epi16" [C "_mm512_and_si512" [V "vw_raw"; V "v_mask08"]; I 4]);
               cdecl_ CT_Vec512 "v_na"   (C "_mm512_and_si512" [V "va_raw"; V "v_mask80"]);
               cdecl_ t_mask32  "k_nz"   (cast t_mask32 (band (C "_mm512_cmpgt_epi16_mask" [V "v_jw"; V "v_zero"])
                                                              (C "_mm512_cmpgt_epi16_mask" [V "v_ja"; V "v_zero"])));
               cdecl_ CT_Vec512 "v_dw"   (C "_mm512_mullo_epi16" [C "_mm512_sub_epi16" [V "v_lw"; V "v_jw"]; V "v_sw"]);
               cdecl_ CT_Vec512 "v_da"   (C "_mm512_mullo_epi16" [C "_mm512_sub_epi16" [V "v_la"; V "v_ja"]; V "v_sa"]);
               cdecl_ CT_Vec512 "v_r"    (C "_mm512_max_epi16" [V "v_one"; C "_mm512_sub_epi16" [V "v_bias"; C "_mm512_add_epi16" [V "v_dw"; V "v_da"]]]);
               cdecl_ t_mask32  "k_sx"   (C "_mm512_cmpgt_epi16_mask" [C "_mm512_xor_si512" [V "v_nw"; V "v_na"]; V "v_zero"]);
               cdecl_ CT_Vec512 "v_sg"   (C "_mm512_or_si512" [V "v_r"; C "_mm512_maskz_mov_epi16" [V "k_sx"; V "v_sign16"]]);
               CS_Expr (C "_mm512_storeu_si512" [cast (ptr CT_Vec512) (add (V "out") (V "i"));
                                                 C "_mm512_maskz_mov_epi16" [V "k_nz"; V "v_sg"]]) ] ])
        [ CS_IfDef "defined(__AVX2__)"
            (m32_mixed_setup_stmts ++
             [ cdecl_ CT_Vec256 "v_zero"   (C "_mm256_setzero_si256" []);
               cdecl_ CT_Vec256 "v_bias"   (C "_mm256_set1_epi16" [cast CT_I16 (V "PTLF_BIAS16")]);
               cdecl_ CT_Vec256 "v_one"    (C "_mm256_set1_epi16" [I 1]);
               cdecl_ CT_Vec256 "v_sign16" (C "_mm256_set1_epi16" [cast CT_I16 (V "PTLF_SIGN16")]);
               cdecl_ CT_Vec256 "v_lw"     (C "_mm256_set1_epi16" [V "lvls_w"]);
               cdecl_ CT_Vec256 "v_la"     (C "_mm256_set1_epi16" [V "lvls_a"]);
               cdecl_ CT_Vec256 "v_sw"     (C "_mm256_set1_epi16" [V "stride_w"]);
               cdecl_ CT_Vec256 "v_sa"     (C "_mm256_set1_epi16" [V "stride_a"]);
               cdecl_ t_m128    "v_nib"    (C "_mm_set1_epi8" [I 15]);
               cdecl_ CT_Vec256 "v_mask07" (C "_mm256_set1_epi16" [I 7]);
               cdecl_ CT_Vec256 "v_mask08" (C "_mm256_set1_epi16" [I 8]);
               cdecl_ CT_Vec256 "v_mask7f" (C "_mm256_set1_epi16" [I 127]);
               cdecl_ CT_Vec256 "v_mask80" (C "_mm256_set1_epi16" [I 128]);
               for_step "i" 16 (V "n")
                 [ cdecl_ t_m128    "raw8"   (C "_mm_loadl_epi64" [cast (cptr t_m128) (add (V "ws4") (shr (V "i") (I 1)))]);
                   cdecl_ t_m128    "lo"     (C "_mm_and_si128" [V "raw8"; V "v_nib"]);
                   cdecl_ t_m128    "hi"     (C "_mm_and_si128" [C "_mm_srli_epi16" [V "raw8"; I 4]; V "v_nib"]);
                   cdecl_ CT_Vec256 "vw_raw" (C "_mm256_cvtepu8_epi16" [C "_mm_unpacklo_epi8" [V "lo"; V "hi"]]);
                   cdecl_ CT_Vec256 "va_raw" (C "_mm256_cvtepu8_epi16" [C "_mm_loadu_si128" [cast (cptr t_m128) (add (V "as_") (V "i"))]]);
                   cdecl_ CT_Vec256 "v_jw"   (C "_mm256_and_si256" [V "vw_raw"; V "v_mask07"]);
                   cdecl_ CT_Vec256 "v_ja"   (C "_mm256_and_si256" [V "va_raw"; V "v_mask7f"]);
                   cdecl_ CT_Vec256 "v_nw"   (C "_mm256_slli_epi16" [C "_mm256_and_si256" [V "vw_raw"; V "v_mask08"]; I 4]);
                   cdecl_ CT_Vec256 "v_na"   (C "_mm256_and_si256" [V "va_raw"; V "v_mask80"]);
                   cdecl_ CT_Vec256 "v_nz"   (C "_mm256_and_si256" [C "_mm256_cmpgt_epi16" [V "v_jw"; V "v_zero"];
                                                                    C "_mm256_cmpgt_epi16" [V "v_ja"; V "v_zero"]]);
                   cdecl_ CT_Vec256 "v_dw"   (C "_mm256_mullo_epi16" [C "_mm256_sub_epi16" [V "v_lw"; V "v_jw"]; V "v_sw"]);
                   cdecl_ CT_Vec256 "v_da"   (C "_mm256_mullo_epi16" [C "_mm256_sub_epi16" [V "v_la"; V "v_ja"]; V "v_sa"]);
                   cdecl_ CT_Vec256 "v_r"    (C "_mm256_max_epi16" [V "v_one"; C "_mm256_sub_epi16" [V "v_bias"; C "_mm256_add_epi16" [V "v_dw"; V "v_da"]]]);
                   cdecl_ CT_Vec256 "v_sxor" (C "_mm256_cmpgt_epi16" [C "_mm256_xor_si256" [V "v_nw"; V "v_na"]; V "v_zero"]);
                   cdecl_ CT_Vec256 "v_sg"   (C "_mm256_or_si256" [V "v_r"; C "_mm256_and_si256" [V "v_sxor"; V "v_sign16"]]);
                   CS_Expr (C "_mm256_storeu_si256" [cast (ptr CT_Vec256) (add (V "out") (V "i"));
                                                     C "_mm256_and_si256" [V "v_nz"; V "v_sg"]]) ] ])
            [ CS_IfDef "defined(__ARM_NEON)"
                (m32_mixed_setup_stmts ++
                 [ cdecl_ CT_Vec128_I16 "v_zero"   (C "vdupq_n_s16" [I 0]);
                   cdecl_ CT_Vec128_I16 "v_bias"   (C "vdupq_n_s16" [cast CT_I16 (V "PTLF_BIAS16")]);
                   cdecl_ CT_Vec128_I16 "v_one"    (C "vdupq_n_s16" [I 1]);
                   cdecl_ CT_Vec128_U16 "v_sign16" (C "vdupq_n_u16" [cast CT_U16 (V "PTLF_SIGN16")]);
                   cdecl_ CT_Vec128_I16 "v_lw"     (C "vdupq_n_s16" [V "lvls_w"]);
                   cdecl_ CT_Vec128_I16 "v_la"     (C "vdupq_n_s16" [V "lvls_a"]);
                   cdecl_ CT_Vec128_I16 "v_sw"     (C "vdupq_n_s16" [V "stride_w"]);
                   cdecl_ CT_Vec128_I16 "v_sa"     (C "vdupq_n_s16" [V "stride_a"]);
                   cdecl_ t_u8x8        "v_nib"    (C "vdup_n_u8" [I 15]);
                   cdecl_ t_u8x8        "v_mask07" (C "vdup_n_u8" [I 7]);
                   cdecl_ t_u8x8        "v_mask08" (C "vdup_n_u8" [I 8]);
                   cdecl_ t_u8x8        "v_mask7f" (C "vdup_n_u8" [I 127]);
                   cdecl_ t_u8x8        "v_mask80" (C "vdup_n_u8" [I 128]);
                   for_step "i" 16 (V "n")
                     [ cdecl_ t_u8x8   "raw8" (C "vld1_u8" [add (V "ws4") (shr (V "i") (I 1))]);
                       cdecl_ t_u8x8x2 "zp"   (C "vzip_u8" [C "vand_u8" [V "raw8"; V "v_nib"]; C "vshr_n_u8" [V "raw8"; I 4]]);
                       for_inc CT_Int "h" (I 0) (I 2)
                         [ cdecl_ t_u8x8        "vw_raw" (idx (fld (V "zp") "val") (V "h"));
                           cdecl_ t_u8x8        "va_raw" (C "vld1_u8" [add (add (V "as_") (V "i")) (cast CT_Size (mul (V "h") (I 8)))]);
                           cdecl_ CT_Vec128_I16 "v_jw"   (C "vreinterpretq_s16_u16" [C "vmovl_u8" [C "vand_u8" [V "vw_raw"; V "v_mask07"]]]);
                           cdecl_ CT_Vec128_I16 "v_ja"   (C "vreinterpretq_s16_u16" [C "vmovl_u8" [C "vand_u8" [V "va_raw"; V "v_mask7f"]]]);
                           cdecl_ t_u8x8        "v_nw"   (C "vshl_n_u8" [C "vand_u8" [V "vw_raw"; V "v_mask08"]; I 4]);
                           cdecl_ t_u8x8        "v_nx"   (C "veor_u8" [V "v_nw"; C "vand_u8" [V "va_raw"; V "v_mask80"]]);
                           cdecl_ CT_Vec128_U16 "v_nz"   (C "vandq_u16" [C "vcgtq_s16" [V "v_jw"; V "v_zero"]; C "vcgtq_s16" [V "v_ja"; V "v_zero"]]);
                           cdecl_ CT_Vec128_I16 "v_dw"   (C "vmulq_s16" [C "vsubq_s16" [V "v_lw"; V "v_jw"]; V "v_sw"]);
                           cdecl_ CT_Vec128_I16 "v_da"   (C "vmulq_s16" [C "vsubq_s16" [V "v_la"; V "v_ja"]; V "v_sa"]);
                           cdecl_ CT_Vec128_U16 "v_r"    (C "vreinterpretq_u16_s16" [C "vmaxq_s16" [V "v_one"; C "vsubq_s16" [V "v_bias"; C "vaddq_s16" [V "v_dw"; V "v_da"]]]]);
                           cdecl_ CT_Vec128_U16 "v_sxor" (C "vcgtq_s16" [C "vreinterpretq_s16_u16" [C "vmovl_u8" [V "v_nx"]]; V "v_zero"]);
                           cdecl_ CT_Vec128_U16 "v_sg"   (C "vorrq_u16" [V "v_r"; C "vandq_u16" [V "v_sxor"; V "v_sign16"]]);
                           CS_Expr (C "vst1q_u16" [add (add (V "out") (V "i")) (cast CT_Size (mul (V "h") (I 8)));
                                                   C "vandq_u16" [V "v_nz"; V "v_sg"]]) ] ] ])
                [] ] ];
      for_tail "i" (V "n")
        [ set_ (idx (V "out") (V "i"))
               (C "m32_mixed_rel_prod" [V "Bw"; V "Ba"; C "m32_get_u4" [V "ws4"; V "i"]; C "m32_unpack_u8" [idx (V "as_") (V "i")]]) ] ].

(* --------------------------------------------------------------------- *)
(* 3. PTLF16 Elementwise SIMD Kernels (mul, div, relu, neg, add/sub/etc) *)
(* --------------------------------------------------------------------- *)

Definition fn_p16_mul_vec : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_p16_mul_vec"
    [(ptr CT_U16, "dst"); (cptr CT_U16, "a"); (cptr CT_U16, "b"); (CT_Size, "n")]
    [ decl CT_Size "i" (I 0);
      CS_IfDef "defined(__AVX512BW__)"
        [ cdecl_ CT_Vec512 "v_zero"   (C "_mm512_setzero_si512" []);
          cdecl_ CT_Vec512 "v_one"    (C "_mm512_set1_epi16" [I 1]);
          cdecl_ CT_Vec512 "v_bias"   (C "_mm512_set1_epi16" [cast CT_I16 (V "PTLF_BIAS16")]);
          cdecl_ CT_Vec512 "v_cmax"   (C "_mm512_set1_epi16" [cast CT_I16 (V "PTLF_CODE_MAX16")]);
          cdecl_ CT_Vec512 "v_sign16" (C "_mm512_set1_epi16" [cast CT_I16 (V "PTLF_SIGN16")]);
          for_step "i" 32 (V "n")
            [ cdecl_ CT_Vec512 "va"        (C "_mm512_loadu_si512" [cast (cptr CT_Vec512) (add (V "a") (V "i"))]);
              cdecl_ CT_Vec512 "vb"        (C "_mm512_loadu_si512" [cast (cptr CT_Vec512) (add (V "b") (V "i"))]);
              cdecl_ CT_Vec512 "ra"        (C "_mm512_and_si512" [V "va"; V "v_cmax"]);
              cdecl_ CT_Vec512 "rb"        (C "_mm512_and_si512" [V "vb"; V "v_cmax"]);
              cdecl_ t_mask32  "nz"        (cast t_mask32 (band (C "_mm512_cmpgt_epi16_mask" [V "ra"; V "v_zero"])
                                                                (C "_mm512_cmpgt_epi16_mask" [V "rb"; V "v_zero"])));
              cdecl_ CT_Vec512 "sum_e"     (C "_mm512_subs_epu16" [C "_mm512_adds_epu16" [V "ra"; V "rb"]; V "v_bias"]);
              cdecl_ CT_Vec512 "r_clamped" (C "_mm512_min_epu16" [V "v_cmax"; C "_mm512_max_epu16" [V "v_one"; V "sum_e"]]);
              cdecl_ CT_Vec512 "sg"        (C "_mm512_and_si512" [C "_mm512_xor_si512" [V "va"; V "vb"]; V "v_sign16"]);
              CS_Expr (C "_mm512_storeu_si512" [cast (ptr CT_Vec512) (add (V "dst") (V "i"));
                                                C "_mm512_maskz_mov_epi16" [V "nz"; C "_mm512_or_si512" [V "r_clamped"; V "sg"]]]) ] ]
        [ CS_IfDef "defined(__AVX2__)"
            [ cdecl_ CT_Vec256 "v_zero"   (C "_mm256_setzero_si256" []);
              cdecl_ CT_Vec256 "v_one"    (C "_mm256_set1_epi16" [I 1]);
              cdecl_ CT_Vec256 "v_bias"   (C "_mm256_set1_epi16" [cast CT_I16 (V "PTLF_BIAS16")]);
              cdecl_ CT_Vec256 "v_cmax"   (C "_mm256_set1_epi16" [cast CT_I16 (V "PTLF_CODE_MAX16")]);
              cdecl_ CT_Vec256 "v_sign16" (C "_mm256_set1_epi16" [cast CT_I16 (V "PTLF_SIGN16")]);
              for_step "i" 16 (V "n")
                [ cdecl_ CT_Vec256 "va"        (C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (add (V "a") (V "i"))]);
                  cdecl_ CT_Vec256 "vb"        (C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (add (V "b") (V "i"))]);
                  cdecl_ CT_Vec256 "ra"        (C "_mm256_and_si256" [V "va"; V "v_cmax"]);
                  cdecl_ CT_Vec256 "rb"        (C "_mm256_and_si256" [V "vb"; V "v_cmax"]);
                  cdecl_ CT_Vec256 "nz"        (C "_mm256_and_si256" [C "_mm256_cmpgt_epi16" [V "ra"; V "v_zero"];
                                                                      C "_mm256_cmpgt_epi16" [V "rb"; V "v_zero"]]);
                  cdecl_ CT_Vec256 "sum_e"     (C "_mm256_subs_epu16" [C "_mm256_adds_epu16" [V "ra"; V "rb"]; V "v_bias"]);
                  cdecl_ CT_Vec256 "r_clamped" (C "_mm256_min_epu16" [V "v_cmax"; C "_mm256_max_epu16" [V "v_one"; V "sum_e"]]);
                  cdecl_ CT_Vec256 "sg"        (C "_mm256_and_si256" [C "_mm256_xor_si256" [V "va"; V "vb"]; V "v_sign16"]);
                  CS_Expr (C "_mm256_storeu_si256" [cast (ptr CT_Vec256) (add (V "dst") (V "i"));
                                                    C "_mm256_and_si256" [V "nz"; C "_mm256_or_si256" [V "r_clamped"; V "sg"]]]) ] ]
            [ CS_IfDef "defined(__ARM_NEON)"
                [ cdecl_ CT_Vec128_U16 "v_zero"   (C "vdupq_n_u16" [I 0]);
                  cdecl_ CT_Vec128_U16 "v_one"    (C "vdupq_n_u16" [I 1]);
                  cdecl_ CT_Vec128_U16 "v_bias"   (C "vdupq_n_u16" [cast CT_U16 (V "PTLF_BIAS16")]);
                  cdecl_ CT_Vec128_U16 "v_cmax_u" (C "vdupq_n_u16" [cast CT_U16 (V "PTLF_CODE_MAX16")]);
                  cdecl_ CT_Vec128_U16 "v_sign16" (C "vdupq_n_u16" [cast CT_U16 (V "PTLF_SIGN16")]);
                  for_step "i" 8 (V "n")
                    [ cdecl_ CT_Vec128_U16 "va"        (C "vld1q_u16" [add (V "a") (V "i")]);
                      cdecl_ CT_Vec128_U16 "vb"        (C "vld1q_u16" [add (V "b") (V "i")]);
                      cdecl_ CT_Vec128_U16 "ra"        (C "vandq_u16" [V "va"; V "v_cmax_u"]);
                      cdecl_ CT_Vec128_U16 "rb"        (C "vandq_u16" [V "vb"; V "v_cmax_u"]);
                      cdecl_ CT_Vec128_U16 "nz"        (C "vandq_u16" [C "vcgtq_u16" [V "ra"; V "v_zero"]; C "vcgtq_u16" [V "rb"; V "v_zero"]]);
                      cdecl_ CT_Vec128_U16 "sum_e"     (C "vqsubq_u16" [C "vqaddq_u16" [V "ra"; V "rb"]; V "v_bias"]);
                      cdecl_ CT_Vec128_U16 "r_clamped" (C "vminq_u16" [V "v_cmax_u"; C "vmaxq_u16" [V "v_one"; V "sum_e"]]);
                      cdecl_ CT_Vec128_U16 "sg"        (C "vandq_u16" [C "veorq_u16" [V "va"; V "vb"]; V "v_sign16"]);
                      CS_Expr (C "vst1q_u16" [add (V "dst") (V "i"); C "vandq_u16" [V "nz"; C "vorrq_u16" [V "r_clamped"; V "sg"]]]) ] ]
                [] ] ];
      for_tail "i" (V "n")
        [ set_ (idx (V "dst") (V "i")) (C "p16_mul" [idx (V "a") (V "i"); idx (V "b") (V "i")]) ] ].

Definition fn_p16_div_vec : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_p16_div_vec"
    [(ptr CT_U16, "dst"); (cptr CT_U16, "a"); (cptr CT_U16, "b"); (CT_Size, "n")]
    [ decl CT_Size "i" (I 0);
      CS_IfDef "defined(__AVX512BW__)"
        [ cdecl_ CT_Vec512 "v_zero"   (C "_mm512_setzero_si512" []);
          cdecl_ CT_Vec512 "v_one"    (C "_mm512_set1_epi16" [I 1]);
          cdecl_ CT_Vec512 "v_bias"   (C "_mm512_set1_epi16" [cast CT_I16 (V "PTLF_BIAS16")]);
          cdecl_ CT_Vec512 "v_cmax"   (C "_mm512_set1_epi16" [cast CT_I16 (V "PTLF_CODE_MAX16")]);
          cdecl_ CT_Vec512 "v_sign16" (C "_mm512_set1_epi16" [cast CT_I16 (V "PTLF_SIGN16")]);
          for_step "i" 32 (V "n")
            [ cdecl_ CT_Vec512 "va"        (C "_mm512_loadu_si512" [cast (cptr CT_Vec512) (add (V "a") (V "i"))]);
              cdecl_ CT_Vec512 "vb"        (C "_mm512_loadu_si512" [cast (cptr CT_Vec512) (add (V "b") (V "i"))]);
              cdecl_ CT_Vec512 "ra"        (C "_mm512_and_si512" [V "va"; V "v_cmax"]);
              cdecl_ CT_Vec512 "rb"        (C "_mm512_and_si512" [V "vb"; V "v_cmax"]);
              cdecl_ t_mask32  "nz"        (cast t_mask32 (band (C "_mm512_cmpgt_epi16_mask" [V "ra"; V "v_zero"])
                                                                (C "_mm512_cmpgt_epi16_mask" [V "rb"; V "v_zero"])));
              cdecl_ CT_Vec512 "diff_e"    (C "_mm512_subs_epu16" [C "_mm512_adds_epu16" [V "ra"; V "v_bias"]; V "rb"]);
              cdecl_ CT_Vec512 "r_clamped" (C "_mm512_min_epu16" [V "v_cmax"; C "_mm512_max_epu16" [V "v_one"; V "diff_e"]]);
              cdecl_ CT_Vec512 "sg"        (C "_mm512_and_si512" [C "_mm512_xor_si512" [V "va"; V "vb"]; V "v_sign16"]);
              CS_Expr (C "_mm512_storeu_si512" [cast (ptr CT_Vec512) (add (V "dst") (V "i"));
                                                C "_mm512_maskz_mov_epi16" [V "nz"; C "_mm512_or_si512" [V "r_clamped"; V "sg"]]]) ] ]
        [ CS_IfDef "defined(__AVX2__)"
            [ cdecl_ CT_Vec256 "v_zero"   (C "_mm256_setzero_si256" []);
              cdecl_ CT_Vec256 "v_one"    (C "_mm256_set1_epi16" [I 1]);
              cdecl_ CT_Vec256 "v_bias"   (C "_mm256_set1_epi16" [cast CT_I16 (V "PTLF_BIAS16")]);
              cdecl_ CT_Vec256 "v_cmax"   (C "_mm256_set1_epi16" [cast CT_I16 (V "PTLF_CODE_MAX16")]);
              cdecl_ CT_Vec256 "v_sign16" (C "_mm256_set1_epi16" [cast CT_I16 (V "PTLF_SIGN16")]);
              for_step "i" 16 (V "n")
                [ cdecl_ CT_Vec256 "va"        (C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (add (V "a") (V "i"))]);
                  cdecl_ CT_Vec256 "vb"        (C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (add (V "b") (V "i"))]);
                  cdecl_ CT_Vec256 "ra"        (C "_mm256_and_si256" [V "va"; V "v_cmax"]);
                  cdecl_ CT_Vec256 "rb"        (C "_mm256_and_si256" [V "vb"; V "v_cmax"]);
                  cdecl_ CT_Vec256 "nz"        (C "_mm256_and_si256" [C "_mm256_cmpgt_epi16" [V "ra"; V "v_zero"];
                                                                      C "_mm256_cmpgt_epi16" [V "rb"; V "v_zero"]]);
                  cdecl_ CT_Vec256 "diff_e"    (C "_mm256_subs_epu16" [C "_mm256_adds_epu16" [V "ra"; V "v_bias"]; V "rb"]);
                  cdecl_ CT_Vec256 "r_clamped" (C "_mm256_min_epu16" [V "v_cmax"; C "_mm256_max_epu16" [V "v_one"; V "diff_e"]]);
                  cdecl_ CT_Vec256 "sg"        (C "_mm256_and_si256" [C "_mm256_xor_si256" [V "va"; V "vb"]; V "v_sign16"]);
                  CS_Expr (C "_mm256_storeu_si256" [cast (ptr CT_Vec256) (add (V "dst") (V "i"));
                                                    C "_mm256_and_si256" [V "nz"; C "_mm256_or_si256" [V "r_clamped"; V "sg"]]]) ] ]
            [ CS_IfDef "defined(__ARM_NEON)"
                [ cdecl_ CT_Vec128_U16 "v_zero"   (C "vdupq_n_u16" [I 0]);
                  cdecl_ CT_Vec128_U16 "v_one"    (C "vdupq_n_u16" [I 1]);
                  cdecl_ CT_Vec128_U16 "v_bias"   (C "vdupq_n_u16" [cast CT_U16 (V "PTLF_BIAS16")]);
                  cdecl_ CT_Vec128_U16 "v_cmax_u" (C "vdupq_n_u16" [cast CT_U16 (V "PTLF_CODE_MAX16")]);
                  cdecl_ CT_Vec128_U16 "v_sign16" (C "vdupq_n_u16" [cast CT_U16 (V "PTLF_SIGN16")]);
                  for_step "i" 8 (V "n")
                    [ cdecl_ CT_Vec128_U16 "va"        (C "vld1q_u16" [add (V "a") (V "i")]);
                      cdecl_ CT_Vec128_U16 "vb"        (C "vld1q_u16" [add (V "b") (V "i")]);
                      cdecl_ CT_Vec128_U16 "ra"        (C "vandq_u16" [V "va"; V "v_cmax_u"]);
                      cdecl_ CT_Vec128_U16 "rb"        (C "vandq_u16" [V "vb"; V "v_cmax_u"]);
                      cdecl_ CT_Vec128_U16 "nz"        (C "vandq_u16" [C "vcgtq_u16" [V "ra"; V "v_zero"]; C "vcgtq_u16" [V "rb"; V "v_zero"]]);
                      cdecl_ CT_Vec128_U16 "diff_e"    (C "vqsubq_u16" [C "vqaddq_u16" [V "ra"; V "v_bias"]; V "rb"]);
                      cdecl_ CT_Vec128_U16 "r_clamped" (C "vminq_u16" [V "v_cmax_u"; C "vmaxq_u16" [V "v_one"; V "diff_e"]]);
                      cdecl_ CT_Vec128_U16 "sg"        (C "vandq_u16" [C "veorq_u16" [V "va"; V "vb"]; V "v_sign16"]);
                      CS_Expr (C "vst1q_u16" [add (V "dst") (V "i"); C "vandq_u16" [V "nz"; C "vorrq_u16" [V "r_clamped"; V "sg"]]]) ] ]
                [] ] ];
      for_tail "i" (V "n")
        [ set_ (idx (V "dst") (V "i")) (C "p16_div" [idx (V "a") (V "i"); idx (V "b") (V "i")]) ] ].

Definition fn_p16_relu_vec : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_p16_relu_vec"
    [(ptr CT_U16, "dst"); (cptr CT_U16, "src"); (CT_Size, "n")]
    [ decl CT_Size "i" (I 0);
      CS_IfDef "defined(__AVX512BW__)"
        [ for_step "i" 32 (V "n")
            [ cdecl_ CT_Vec512 "vx"       (C "_mm512_loadu_si512" [cast (cptr CT_Vec512) (add (V "src") (V "i"))]);
              cdecl_ CT_Vec512 "neg_mask" (C "_mm512_srai_epi16" [V "vx"; I 15]);
              CS_Expr (C "_mm512_storeu_si512" [cast (ptr CT_Vec512) (add (V "dst") (V "i"));
                                                C "_mm512_andnot_si512" [V "neg_mask"; V "vx"]]) ] ]
        [ CS_IfDef "defined(__AVX2__)"
            [ cdecl_ CT_Vec256 "v_zero" (C "_mm256_setzero_si256" []);
              for_step "i" 16 (V "n")
                [ cdecl_ CT_Vec256 "vx"       (C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (add (V "src") (V "i"))]);
                  cdecl_ CT_Vec256 "neg_mask" (C "_mm256_srai_epi16" [V "vx"; I 15]);
                  CS_Expr (C "_mm256_storeu_si256" [cast (ptr CT_Vec256) (add (V "dst") (V "i"));
                                                    C "_mm256_andnot_si256" [V "neg_mask"; V "vx"]]) ];
              CS_Expr (cast CT_Void (V "v_zero")) ]
            [ CS_IfDef "defined(__ARM_NEON)"
                [ for_step "i" 8 (V "n")
                    [ cdecl_ CT_Vec128_I16 "vx"       (C "vld1q_s16" [cast (cptr CT_I16) (add (V "src") (V "i"))]);
                      cdecl_ CT_Vec128_U16 "pos_mask" (C "vcgeq_s16" [V "vx"; C "vdupq_n_s16" [I 0]]);
                      CS_Expr (C "vst1q_u16" [add (V "dst") (V "i");
                                              C "vandq_u16" [C "vreinterpretq_u16_s16" [V "vx"]; V "pos_mask"]]) ] ]
                [] ] ];
      for_tail "i" (V "n")
        [ set_ (idx (V "dst") (V "i")) (C "p16_relu" [idx (V "src") (V "i")]) ] ].

Definition fn_p16_neg_vec : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_p16_neg_vec"
    [(ptr CT_U16, "dst"); (cptr CT_U16, "src"); (CT_Size, "n")]
    [ decl CT_Size "i" (I 0);
      CS_IfDef "defined(__AVX512BW__)"
        [ cdecl_ CT_Vec512 "v_zero"   (C "_mm512_setzero_si512" []);
          cdecl_ CT_Vec512 "v_cmax"   (C "_mm512_set1_epi16" [cast CT_I16 (V "PTLF_CODE_MAX16")]);
          cdecl_ CT_Vec512 "v_sign16" (C "_mm512_set1_epi16" [cast CT_I16 (V "PTLF_SIGN16")]);
          for_step "i" 32 (V "n")
            [ cdecl_ CT_Vec512 "vx" (C "_mm512_loadu_si512" [cast (cptr CT_Vec512) (add (V "src") (V "i"))]);
              cdecl_ t_mask32  "nz" (C "_mm512_cmpgt_epi16_mask" [C "_mm512_and_si512" [V "vx"; V "v_cmax"]; V "v_zero"]);
              CS_Expr (C "_mm512_storeu_si512" [cast (ptr CT_Vec512) (add (V "dst") (V "i"));
                                                C "_mm512_maskz_mov_epi16" [V "nz"; C "_mm512_xor_si512" [V "vx"; V "v_sign16"]]]) ] ]
        [ CS_IfDef "defined(__AVX2__)"
            [ cdecl_ CT_Vec256 "v_zero"   (C "_mm256_setzero_si256" []);
              cdecl_ CT_Vec256 "v_cmax"   (C "_mm256_set1_epi16" [cast CT_I16 (V "PTLF_CODE_MAX16")]);
              cdecl_ CT_Vec256 "v_sign16" (C "_mm256_set1_epi16" [cast CT_I16 (V "PTLF_SIGN16")]);
              for_step "i" 16 (V "n")
                [ cdecl_ CT_Vec256 "vx" (C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (add (V "src") (V "i"))]);
                  cdecl_ CT_Vec256 "nz" (C "_mm256_cmpgt_epi16" [C "_mm256_and_si256" [V "vx"; V "v_cmax"]; V "v_zero"]);
                  CS_Expr (C "_mm256_storeu_si256" [cast (ptr CT_Vec256) (add (V "dst") (V "i"));
                                                    C "_mm256_and_si256" [V "nz"; C "_mm256_xor_si256" [V "vx"; V "v_sign16"]]]) ] ]
            [ CS_IfDef "defined(__ARM_NEON)"
                [ cdecl_ CT_Vec128_U16 "v_zero"   (C "vdupq_n_u16" [I 0]);
                  cdecl_ CT_Vec128_U16 "v_cmax"   (C "vdupq_n_u16" [cast CT_U16 (V "PTLF_CODE_MAX16")]);
                  cdecl_ CT_Vec128_U16 "v_sign16" (C "vdupq_n_u16" [cast CT_U16 (V "PTLF_SIGN16")]);
                  for_step "i" 8 (V "n")
                    [ cdecl_ CT_Vec128_U16 "vx" (C "vld1q_u16" [add (V "src") (V "i")]);
                      cdecl_ CT_Vec128_U16 "nz" (C "vcgtq_u16" [C "vandq_u16" [V "vx"; V "v_cmax"]; V "v_zero"]);
                      CS_Expr (C "vst1q_u16" [add (V "dst") (V "i");
                                              C "vandq_u16" [V "nz"; C "veorq_u16" [V "vx"; V "v_sign16"]]]) ] ]
                [] ] ];
      for_tail "i" (V "n")
        [ set_ (idx (V "dst") (V "i")) (C "p16_neg" [idx (V "src") (V "i")]) ] ].

Definition fn_p16_add_vec : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_p16_add_vec"
    [(ptr CT_U16, "dst"); (cptr CT_U16, "a"); (cptr CT_U16, "b"); (CT_Size, "n")]
    [ for_inc CT_Size "i" (I 0) (V "n")
        [ set_ (idx (V "dst") (V "i")) (C "p16_add" [idx (V "a") (V "i"); idx (V "b") (V "i")]) ] ].

Definition fn_p16_sub_vec : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_p16_sub_vec"
    [(ptr CT_U16, "dst"); (cptr CT_U16, "a"); (cptr CT_U16, "b"); (CT_Size, "n")]
    [ for_inc CT_Size "i" (I 0) (V "n")
        [ set_ (idx (V "dst") (V "i")) (C "p16_sub" [idx (V "a") (V "i"); idx (V "b") (V "i")]) ] ].

Definition fn_p16_silu_vec : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_p16_silu_vec"
    [(ptr CT_U16, "dst"); (cptr CT_U16, "src"); (CT_Size, "n")]
    [ for_inc CT_Size "i" (I 0) (V "n")
        [ set_ (idx (V "dst") (V "i")) (C "p16_silu" [idx (V "src") (V "i")]) ] ].

Definition fn_p16_swiglu_vec : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_p16_swiglu_vec"
    [(ptr CT_U16, "dst"); (cptr CT_U16, "gate"); (cptr CT_U16, "up"); (CT_Size, "n")]
    [ CS_Expr (C "ptlf_p16_silu_vec" [V "dst"; V "gate"; V "n"]);
      CS_Expr (C "ptlf_p16_mul_vec"  [V "dst"; V "dst"; V "up"; V "n"]) ].

Definition fn_fwht32_vec : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_fwht32_vec"
    [(ptr CT_U16, "v")]
    [ CS_Expr (C "p16_fwht" [I 5; V "v"]);
      for_inc CT_Size "i" (I 0) (I 32)
        [ set_ (idx (V "v") (V "i")) (C "p16_shift_rung" [I (-3); idx (V "v") (V "i")]) ] ].

(* --------------------------------------------------------------------- *)
(* 4. Horizontal Max, Row Accumulator, Block Reduction, Dot & GEMV       *)
(* --------------------------------------------------------------------- *)

Definition fn_p16_max_r_vec_simd : cdecl :=
  CD_StaticInlineFn CT_U16 "ptlf_p16_max_r_vec_simd"
    [(cptr CT_U16, "v"); (CT_Size, "n")]
    [ decl CT_U16  "r_max" (I 0);
      decl CT_Size "i"     (I 0);
      CS_IfDef "defined(__AVX512BW__)"
        ([ cdecl_ CT_Vec512 "v_cmax" (C "_mm512_set1_epi16" [cast CT_I16 (V "PTLF_CODE_MAX16")]);
           decl   CT_Vec512 "vmax"   (C "_mm512_setzero_si512" []);
           for_step "i" 32 (V "n")
             [ cdecl_ CT_Vec512 "vc" (C "_mm512_loadu_si512" [cast (cptr CT_Vec512) (add (V "v") (V "i"))]);
               set_ (V "vmax") (C "_mm512_max_epu16" [V "vmax"; C "_mm512_and_si512" [V "vc"; V "v_cmax"]]) ] ]
         ++ hmax_avx512_stmts (V "vmax") "r_max" false)
        [ CS_IfDef "defined(__AVX2__)"
            ([ cdecl_ CT_Vec256 "v_cmax" (C "_mm256_set1_epi16" [cast CT_I16 (V "PTLF_CODE_MAX16")]);
               decl   CT_Vec256 "vmax"   (C "_mm256_setzero_si256" []);
               for_step "i" 16 (V "n")
                 [ cdecl_ CT_Vec256 "vc" (C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (add (V "v") (V "i"))]);
                   set_ (V "vmax") (C "_mm256_max_epu16" [V "vmax"; C "_mm256_and_si256" [V "vc"; V "v_cmax"]]) ] ]
             ++ hmax_avx2_stmts (V "vmax") "r_max" false)
            [ CS_IfDef "defined(__ARM_NEON)"
                ([ cdecl_ CT_Vec128_U16 "v_cmax" (C "vdupq_n_u16" [cast CT_U16 (V "PTLF_CODE_MAX16")]);
                   decl   CT_Vec128_U16 "vmax"   (C "vdupq_n_u16" [I 0]);
                   for_step "i" 8 (V "n")
                     [ cdecl_ CT_Vec128_U16 "vc" (C "vld1q_u16" [add (V "v") (V "i")]);
                       set_ (V "vmax") (C "vmaxq_u16" [V "vmax"; C "vandq_u16" [V "vc"; V "v_cmax"]]) ] ]
                 ++ hmax_neon_stmts (V "vmax") "r_max" false)
                [] ] ];
      for_tail "i" (V "n")
        [ decl CT_U16 "r" (cast CT_U16 (band (idx (V "v") (V "i")) (V "PTLF_CODE_MAX16")));
          if1 (cgt (V "r") (V "r_max")) [set_ (V "r_max") (V "r")] ];
      ret (V "r_max") ].

Definition td_ptlf_acc_t : cdecl :=
  CD_TypedefStruct "ptlf_acc_t"
    [ CF_Field CT_I32 "sum" None;
      CF_Field CT_I32 "q"   None ].

Definition fn_p16_sum_block_acc : cdecl :=
  CD_StaticInlineFn CT_I32 "ptlf_p16_sum_block_acc"
    [(cptr CT_U16, "v"); (CT_Size, "n"); (CT_U16, "r_max"); (ptr CT_I32, "out_q")]
    [ if1 (ceq (V "r_max") (I 0))
        [ set_ (deref (V "out_q")) (I 0); ret (I 0) ];
      decl (cptr CT_I32) "mant"  (C "p16_mant_table" []);
      decl (cptr CT_I32) "inv_q" (C "p16_inv_q_table" []);
      cdecl_ CT_I32 "q_max_u" (cast CT_I32 (shr (V "r_max") (I 8)));
      cdecl_ CT_I32 "q_max"   (sub (V "q_max_u") (div_ (V "PTLF_BIAS16") (V "PTLF_RUNGS16")));
      decl   CT_I32 "sum"     (I 0);
      for_inc CT_Size "i" (I 0) (V "n")
        [ decl CT_U16 "c" (idx (V "v") (V "i"));
          decl CT_U16 "r" (cast CT_U16 (band (V "c") (V "PTLF_CODE_MAX16")));
          if1 (ceq (V "r") (I 0)) [CS_Continue];
          decl CT_I32 "d" (sub (V "q_max_u") (cast CT_I32 (shr (V "r") (I 8))));
          if1 (cge (V "d") (V "PTLF_ADD_CUTOFF")) [CS_Continue];
          decl CT_I32 "val" (mul (idx (V "mant") (band (V "r") (I 255))) (idx (V "inv_q") (V "d")));
          addeq (V "sum") (tern (band (V "c") (V "PTLF_SIGN16")) (neg (V "val")) (V "val")) ];
      if1 (ceq (V "sum") (I 0))
        [ set_ (deref (V "out_q")) (I 0); ret (I 0) ];
      decl CT_Int "neg" (clt (V "sum") (I 0));
      decl CT_I32 "s"   (tern (V "neg") (neg (V "sum")) (V "sum"));
      if1 (clt (V "s") (I 16384))
        [ decl CT_U16 "exact" (C "p16_sum_kahan" [V "v"; V "n"]);
          decl CT_U16 "re"    (C "p16_code_r" [V "exact"]);
          if1 (ceq (V "re") (I 0))
            [ set_ (deref (V "out_q")) (I 0); ret (I 0) ];
          set_ (deref (V "out_q")) (sub (cast CT_I32 (shr (V "re") (I 8))) (div_ (V "PTLF_BIAS16") (V "PTLF_RUNGS16")));
          decl CT_I32 "val" (mul (idx (V "mant") (band (V "re") (I 255))) (I 2));
          ret (tern (band (V "exact") (V "PTLF_SIGN16")) (neg (V "val")) (V "val")) ];
      set_ (deref (V "out_q")) (V "q_max");
      ret (shr (V "sum") (I 10)) ].

Definition fn_acc_merge : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_acc_merge"
    [(ptr t_acc, "acc"); (CT_I32, "c_sum"); (CT_I32, "c_q")]
    [ if1 (ceq (V "c_sum") (I 0)) [retv];
      ife (ceq (arr (V "acc") "sum") (I 0))
        [ set_ (arr (V "acc") "sum") (V "c_sum");
          set_ (arr (V "acc") "q")   (V "c_q") ]
        [ decl (cptr CT_I32) "inv_q" (C "p16_inv_q_table" []);
          ife (ceq (V "c_q") (arr (V "acc") "q"))
            [ addeq (arr (V "acc") "sum") (V "c_sum") ]
            [ ife (cgt (V "c_q") (arr (V "acc") "q"))
                [ decl CT_I32 "d" (sub (V "c_q") (arr (V "acc") "q"));
                  set_ (arr (V "acc") "sum")
                       (add (V "c_sum")
                            (tern (clt (V "d") (V "PTLF_ADD_CUTOFF"))
                                  (shr (mul (arr (V "acc") "sum") (idx (V "inv_q") (V "d"))) (I 11))
                                  (I 0)));
                  set_ (arr (V "acc") "q") (V "c_q") ]
                [ decl CT_I32 "d" (sub (arr (V "acc") "q") (V "c_q"));
                  if1 (clt (V "d") (V "PTLF_ADD_CUTOFF"))
                    [ addeq (arr (V "acc") "sum") (shr (mul (V "c_sum") (idx (V "inv_q") (V "d"))) (I 11)) ] ] ] ];
      decl CT_I32 "s" (tern (clt (arr (V "acc") "sum") (I 0)) (neg (arr (V "acc") "sum")) (arr (V "acc") "sum"));
      CS_While (cge (V "s") (shl (I 1) (I 20)))
        [ set_  (arr (V "acc") "sum") (shr (mul (arr (V "acc") "sum") (I 1113)) (I 11));
          addeq (arr (V "acc") "q")   (I 1);
          set_  (V "s") (tern (clt (arr (V "acc") "sum") (I 0)) (neg (arr (V "acc") "sum")) (arr (V "acc") "sum")) ] ].

Definition fn_acc_finish : cdecl :=
  CD_StaticInlineFn CT_U16 "ptlf_acc_finish"
    [(t_acc, "acc")]
    [ if1 (ceq (fld (V "acc") "sum") (I 0)) [ret (I 0)];
      decl CT_Int "neg" (clt (fld (V "acc") "sum") (I 0));
      decl CT_I32 "s"   (tern (V "neg") (neg (fld (V "acc") "sum")) (fld (V "acc") "sum"));
      CS_While (cge (V "s") (shl (I 1) (I 20)))
        [ set_ (V "s") (shr (mul (V "s") (I 1113)) (I 11));
          CS_Expr (preinc (fld (V "acc") "q")) ];
      ret (C "p16_encode_mant" [V "neg"; fld (V "acc") "q"; shl (V "s") (I 10)]) ].

Definition fn_p16_sum_block256_rmax_vec : cdecl :=
  CD_StaticInlineFn CT_U16 "ptlf_p16_sum_block256_rmax_vec"
    [(cptr CT_U16, "v"); (CT_Size, "n"); (CT_U16, "r_max")]
    [ if1 (ceq (V "r_max") (I 0)) [ret (I 0)];
      decl (cptr CT_I32) "mant"  (C "p16_mant_table" []);
      decl (cptr CT_I32) "inv_q" (C "p16_inv_q_table" []);
      cdecl_ CT_I32 "q_max_u" (cast CT_I32 (shr (V "r_max") (I 8)));
      cdecl_ CT_I32 "q_max"   (sub (V "q_max_u") (div_ (V "PTLF_BIAS16") (V "PTLF_RUNGS16")));
      decl   CT_I32 "sum"     (I 0);
      for_inc CT_Size "i" (I 0) (V "n")
        [ decl CT_U16 "c" (idx (V "v") (V "i"));
          decl CT_U16 "r" (cast CT_U16 (band (V "c") (V "PTLF_CODE_MAX16")));
          if1 (ceq (V "r") (I 0)) [CS_Continue];
          decl CT_I32 "d" (sub (V "q_max_u") (cast CT_I32 (shr (V "r") (I 8))));
          if1 (cge (V "d") (V "PTLF_ADD_CUTOFF")) [CS_Continue];
          decl CT_I32 "val" (mul (idx (V "mant") (band (V "r") (I 255))) (idx (V "inv_q") (V "d")));
          addeq (V "sum") (tern (band (V "c") (V "PTLF_SIGN16")) (neg (V "val")) (V "val")) ];
      if1 (ceq (V "sum") (I 0)) [ret (I 0)];
      decl CT_Int "neg" (clt (V "sum") (I 0));
      decl CT_I32 "s"   (tern (V "neg") (neg (V "sum")) (V "sum"));
      if1 (clt (V "s") (I 16384)) [ret (C "p16_sum_kahan" [V "v"; V "n"])];
      ret (C "p16_encode_mant" [V "neg"; V "q_max"; V "s"]) ].

Definition fn_p16_sum_block256_vec : cdecl :=
  CD_StaticInlineFn CT_U16 "ptlf_p16_sum_block256_vec"
    [(cptr CT_U16, "v"); (CT_Size, "n")]
    [ ret (C "ptlf_p16_sum_block256_rmax_vec" [V "v"; V "n"; C "ptlf_p16_max_r_vec_simd" [V "v"; V "n"]]) ].

Definition fn_p16_sum32_vec : cdecl :=
  CD_StaticInlineFn CT_U16 "ptlf_p16_sum32_vec"
    [(cptr CT_U16, "v")]
    [ ret (C "ptlf_p16_sum_block256_vec" [V "v"; I 32]) ].

Definition fn_p16_sum_n_vec : cdecl :=
  CD_StaticInlineFn CT_U16 "ptlf_p16_sum_n_vec"
    [(cptr CT_U16, "v"); (CT_Size, "n")]
    [ if1 (cle (V "n") (I 256)) [ret (C "ptlf_p16_sum_block256_vec" [V "v"; V "n"])];
      CS_DeclArr false false CT_U16 "partials" [256%nat] None;
      decl CT_Size "np" (I 0);
      CS_For (decl CT_Size "off" (I 0))
             (land (clt (V "off") (V "n")) (clt (V "np") (I 256)))
             (addeq (V "off") (I 256))
        [ decl CT_Size "len" (tern (clt (sub (V "n") (V "off")) (I 256)) (sub (V "n") (V "off")) (I 256));
          set_ (idx (V "partials") (postinc (V "np")))
               (C "ptlf_p16_sum_block256_vec" [add (V "v") (V "off"); V "len"]) ];
      ret (C "ptlf_p16_sum_block256_vec" [V "partials"; V "np"]) ].

Definition fn_p16_dot_vec : cdecl :=
  CD_StaticInlineFn CT_U16 "ptlf_p16_dot_vec"
    [(cptr CT_U16, "w"); (cptr CT_U16, "x"); (CT_Size, "n")]
    [ decl t_acc "acc" (CE_InitList [I 0; I 0]);
      CS_For (decl CT_Size "off" (I 0)) (clt (V "off") (V "n")) (addeq (V "off") (I 256))
        [ CS_DeclArr false false CT_U16 "prod" [256%nat] None;
          decl CT_Size "len" (tern (clt (sub (V "n") (V "off")) (I 256)) (sub (V "n") (V "off")) (I 256));
          CS_Expr (C "ptlf_p16_mul_vec" [V "prod"; add (V "w") (V "off"); add (V "x") (V "off"); V "len"]);
          decl CT_I32 "cq" (I 0);
          decl CT_I32 "cs" (C "ptlf_p16_sum_block_acc"
                              [V "prod"; V "len"; C "ptlf_p16_max_r_vec_simd" [V "prod"; V "len"]; addr (V "cq")]);
          CS_Expr (C "ptlf_acc_merge" [addr (V "acc"); V "cs"; V "cq"]) ];
      ret (C "ptlf_acc_finish" [V "acc"]) ].

Definition fn_p16_gemv : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_p16_gemv"
    [(ptr CT_U16, "dst"); (cptr CT_U16, "W"); (cptr CT_U16, "x");
     (CT_Size, "n_rows"); (CT_Size, "n_cols"); (CT_Size, "r0"); (CT_Size, "r1")]
    [ CS_Expr (cast CT_Void (V "n_rows"));
      for_inc CT_Size "r" (V "r0") (V "r1")
        [ set_ (idx (V "dst") (V "r"))
               (C "ptlf_p16_dot_vec" [add (V "W") (mul (V "r") (V "n_cols")); V "x"; V "n_cols"]) ] ].

(* --------------------------------------------------------------------- *)
(* 5. Block32 int16 Conversion, dot32_i16, and Native PTLF16 GEMM        *)
(* --------------------------------------------------------------------- *)

Definition fn_p16_block32_to_i16 : cdecl :=
  CD_StaticInlineFn CT_Int "ptlf_p16_block32_to_i16"
    [(ptr CT_I16, "dst32"); (cptr CT_U16, "src"); (CT_Size, "len"); (ptr CT_I32, "out_q")]
    [ decl CT_U16 "r_max" (C "ptlf_p16_max_r_vec_simd" [V "src"; V "len"]);
      if1 (ceq (V "r_max") (I 0))
        [ set_ (deref (V "out_q")) (I 0);
          CS_Expr (C "memset" [V "dst32"; I 0; mul (I 32) (CE_Sizeof CT_I16)]);
          ret (I 0) ];
      decl (cptr CT_I32) "mant"  (C "p16_mant_table" []);
      decl (cptr CT_I32) "inv_q" (C "p16_inv_q_table" []);
      cdecl_ CT_I32 "q_max_u" (cast CT_I32 (shr (V "r_max") (I 8)));
      set_ (deref (V "out_q")) (sub (V "q_max_u") (div_ (V "PTLF_BIAS16") (V "PTLF_RUNGS16")));
      for_inc CT_Size "i" (I 0) (V "len")
        [ decl CT_U16 "c" (idx (V "src") (V "i"));
          decl CT_U16 "r" (cast CT_U16 (band (V "c") (V "PTLF_CODE_MAX16")));
          if1 (ceq (V "r") (I 0))
            [ set_ (idx (V "dst32") (V "i")) (I 0); CS_Continue ];
          decl CT_I32 "d" (sub (V "q_max_u") (cast CT_I32 (shr (V "r") (I 8))));
          if1 (cge (V "d") (V "PTLF_ADD_CUTOFF"))
            [ set_ (idx (V "dst32") (V "i")) (I 0); CS_Continue ];
          decl CT_I32 "v" (shr (mul (idx (V "mant") (band (V "r") (I 255))) (idx (V "inv_q") (V "d"))) (I 10));
          set_ (idx (V "dst32") (V "i"))
               (tern (band (V "c") (V "PTLF_SIGN16")) (cast CT_I16 (neg (V "v"))) (cast CT_I16 (V "v"))) ];
      for_inc CT_Size "i" (V "len") (I 32)
        [ set_ (idx (V "dst32") (V "i")) (I 0) ];
      ret (I 1) ].

Definition fn_dot32_i16_vec : cdecl :=
  CD_StaticInlineFn CT_I32 "ptlf_dot32_i16_vec"
    [(cptr CT_I16, "a"); (cptr CT_I16, "b")]
    [ CS_IfDef "defined(__AVX512F__)"
        [ decl CT_Vec512 "va" (C "_mm512_loadu_si512" [cast (cptr CT_Vec512) (V "a")]);
          decl CT_Vec512 "vb" (C "_mm512_loadu_si512" [cast (cptr CT_Vec512) (V "b")]);
          ret (C "_mm512_reduce_add_epi32" [C "_mm512_madd_epi16" [V "va"; V "vb"]]) ]
        [ CS_IfDef "defined(__AVX2__)"
            [ decl CT_Vec256 "p0"  (C "_mm256_madd_epi16"
                                      [C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (V "a")];
                                       C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (V "b")]]);
              decl CT_Vec256 "p1"  (C "_mm256_madd_epi16"
                                      [C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (add (V "a") (I 16))];
                                       C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (add (V "b") (I 16))]]);
              decl CT_Vec256 "acc" (C "_mm256_add_epi32" [V "p0"; V "p1"]);
              decl t_m128    "s4"  (C "_mm_add_epi32" [C "_mm256_castsi256_si128" [V "acc"]; C "_mm256_extracti128_si256" [V "acc"; I 1]]);
              decl t_m128    "s2"  (C "_mm_add_epi32" [V "s4"; C "_mm_srli_si128" [V "s4"; I 8]]);
              decl t_m128    "s1"  (C "_mm_add_epi32" [V "s2"; C "_mm_srli_si128" [V "s2"; I 4]]);
              ret (C "_mm_cvtsi128_si32" [V "s1"]) ]
            [ CS_IfDef "defined(__ARM_NEON)"
                [ decl t_i32x4 "acc" (C "vdupq_n_s32" [I 0]);
                  CS_For (decl CT_Int "off" (I 0)) (clt (V "off") (I 32)) (addeq (V "off") (I 8))
                    [ decl CT_Vec128_I16 "va" (C "vld1q_s16" [add (V "a") (V "off")]);
                      decl CT_Vec128_I16 "vb" (C "vld1q_s16" [add (V "b") (V "off")]);
                      set_ (V "acc") (C "vmlal_s16" [V "acc"; C "vget_low_s16"  [V "va"]; C "vget_low_s16"  [V "vb"]]);
                      set_ (V "acc") (C "vmlal_s16" [V "acc"; C "vget_high_s16" [V "va"]; C "vget_high_s16" [V "vb"]]) ];
                  CS_IfDef "defined(__aarch64__)"
                    [ ret (C "vaddvq_s32" [V "acc"]) ]
                    [ decl t_i32x2 "s2" (C "vadd_s32" [C "vget_low_s32" [V "acc"]; C "vget_high_s32" [V "acc"]]);
                      ret (C "vget_lane_s32" [C "vpadd_s32" [V "s2"; V "s2"]; I 0]) ] ]
                [ decl CT_I32 "sum" (I 0);
                  for_inc CT_Int "i" (I 0) (I 32)
                    [ addeq (V "sum") (mul (cast CT_I32 (idx (V "a") (V "i"))) (cast CT_I32 (idx (V "b") (V "i")))) ];
                  ret (V "sum") ] ] ] ].

Definition fn_p16_gemm_blas : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_p16_gemm_blas"
    [(ptr CT_U16, "dst"); (cptr CT_U16, "W"); (cptr CT_U16, "X");
     (CT_Size, "n_rows"); (CT_Size, "n_cols"); (CT_Size, "n_tokens"); (CT_Size, "r0"); (CT_Size, "r1")]
    [ if1 (lor (cge (V "r0") (V "r1")) (lor (ceq (V "n_tokens") (I 0)) (ceq (V "n_cols") (I 0)))) [retv];
      if1 (ceq (V "n_tokens") (I 1))
        [ CS_Expr (C "ptlf_p16_gemv" [V "dst"; V "W"; V "X"; V "n_rows"; V "n_cols"; V "r0"; V "r1"]);
          retv ];
      cdecl_ CT_Size "nb" (div_ (add (V "n_cols") (I 31)) (I 32));
      decl (ptr CT_I16) "x_i16" (cast (ptr CT_I16) (C "malloc" [mul (mul (mul (V "n_tokens") (V "nb")) (I 32)) (CE_Sizeof CT_I16)]));
      decl (ptr CT_I32) "x_q"   (cast (ptr CT_I32) (C "malloc" [mul (mul (V "n_tokens") (V "nb")) (CE_Sizeof CT_I32)]));
      decl (ptr CT_U8)  "x_nz"  (cast (ptr CT_U8)  (C "malloc" [mul (mul (V "n_tokens") (V "nb")) (CE_Sizeof CT_U8)]));
      for_inc CT_Size "t" (I 0) (V "n_tokens")
        [ decl (cptr CT_U16) "xt" (add (V "X") (mul (V "t") (V "n_cols")));
          for_inc CT_Size "b" (I 0) (V "nb")
            [ decl CT_Size "off" (mul (V "b") (I 32));
              decl CT_Size "len" (tern (clt (sub (V "n_cols") (V "off")) (I 32)) (sub (V "n_cols") (V "off")) (I 32));
              set_ (idx (V "x_nz") (add (mul (V "b") (V "n_tokens")) (V "t")))
                   (cast CT_U8 (C "ptlf_p16_block32_to_i16"
                                  [ add (V "x_i16") (mul (add (mul (V "b") (V "n_tokens")) (V "t")) (I 32));
                                    add (V "xt") (V "off");
                                    V "len";
                                    addr (idx (V "x_q") (add (mul (V "b") (V "n_tokens")) (V "t"))) ])) ] ];
      CS_DeclArr false false t_acc "acc_stack" [1024%nat] None;
      decl (ptr t_acc) "acc"
        (tern (cle (V "n_tokens") (I 256))
              (V "acc_stack")
              (cast (ptr t_acc) (C "malloc" [mul (mul (I 4) (V "n_tokens")) (CE_Sizeof t_acc)])));
      decl CT_Size "r" (V "r0");
      for_step "r" 4 (V "r1")
        [ CS_Expr (C "memset" [V "acc"; I 0; mul (mul (I 4) (V "n_tokens")) (CE_Sizeof t_acc)]);
          for_inc CT_Size "b" (I 0) (V "nb")
            [ decl CT_Size "off" (mul (V "b") (I 32));
              decl CT_Size "len" (tern (clt (sub (V "n_cols") (V "off")) (I 32)) (sub (V "n_cols") (V "off")) (I 32));
              CS_DeclArr false false CT_I16 "w_i16" [4%nat; 32%nat] None;
              CS_DeclArr false false CT_I32 "w_q"   [4%nat] None;
              CS_DeclArr false false CT_Int "w_nz"  [4%nat] None;
              for_inc CT_Int "ri" (I 0) (I 4)
                [ set_ (idx (V "w_nz") (V "ri"))
                       (C "ptlf_p16_block32_to_i16"
                          [ idx (V "w_i16") (V "ri");
                            add (add (V "W") (mul (add (V "r") (cast CT_Size (V "ri"))) (V "n_cols"))) (V "off");
                            V "len";
                            addr (idx (V "w_q") (V "ri")) ]) ];
              decl (cptr CT_I16) "xb_i16" (add (V "x_i16") (mul (mul (V "b") (V "n_tokens")) (I 32)));
              decl (cptr CT_I32) "xb_q"   (add (V "x_q")   (mul (V "b") (V "n_tokens")));
              decl (cptr CT_U8)  "xb_nz"  (add (V "x_nz")  (mul (V "b") (V "n_tokens")));
              for_inc CT_Size "t" (I 0) (V "n_tokens")
                [ if1 (lnot (idx (V "xb_nz") (V "t"))) [CS_Continue];
                  decl (cptr CT_I16) "xt_i16" (add (V "xb_i16") (mul (V "t") (I 32)));
                  cdecl_ CT_I32      "xt_q"   (idx (V "xb_q") (V "t"));
                  for_inc CT_Int "ri" (I 0) (I 4)
                    [ if1 (lnot (idx (V "w_nz") (V "ri"))) [CS_Continue];
                      decl CT_I32 "dot" (C "ptlf_dot32_i16_vec" [idx (V "w_i16") (V "ri"); V "xt_i16"]);
                      decl CT_I32 "cs"  (shr (V "dot") (I 12));
                      if1 (cne (V "cs") (I 0))
                        [ CS_Expr (C "ptlf_acc_merge"
                                     [ addr (idx (V "acc") (add (mul (cast CT_Size (V "ri")) (V "n_tokens")) (V "t")));
                                       V "cs";
                                       add (idx (V "w_q") (V "ri")) (V "xt_q") ]) ] ] ] ];
          for_inc CT_Int "ri" (I 0) (I 4)
            [ for_inc CT_Size "t" (I 0) (V "n_tokens")
                [ set_ (idx (V "dst") (add (mul (V "t") (V "n_rows")) (add (V "r") (cast CT_Size (V "ri")))))
                       (C "ptlf_acc_finish" [idx (V "acc") (add (mul (cast CT_Size (V "ri")) (V "n_tokens")) (V "t"))]) ] ] ];
      for_tail "r" (V "r1")
        [ CS_Expr (C "memset" [V "acc"; I 0; mul (V "n_tokens") (CE_Sizeof t_acc)]);
          for_inc CT_Size "b" (I 0) (V "nb")
            [ decl CT_Size "off" (mul (V "b") (I 32));
              decl CT_Size "len" (tern (clt (sub (V "n_cols") (V "off")) (I 32)) (sub (V "n_cols") (V "off")) (I 32));
              CS_DeclArr false false CT_I16 "w_i16" [32%nat] None;
              decl CT_I32 "w_q" (I 0);
              if1 (lnot (C "ptlf_p16_block32_to_i16"
                           [V "w_i16"; add (add (V "W") (mul (V "r") (V "n_cols"))) (V "off"); V "len"; addr (V "w_q")]))
                [CS_Continue];
              decl (cptr CT_I16) "xb_i16" (add (V "x_i16") (mul (mul (V "b") (V "n_tokens")) (I 32)));
              decl (cptr CT_I32) "xb_q"   (add (V "x_q")   (mul (V "b") (V "n_tokens")));
              decl (cptr CT_U8)  "xb_nz"  (add (V "x_nz")  (mul (V "b") (V "n_tokens")));
              for_inc CT_Size "t" (I 0) (V "n_tokens")
                [ if1 (lnot (idx (V "xb_nz") (V "t"))) [CS_Continue];
                  decl CT_I32 "dot" (C "ptlf_dot32_i16_vec" [V "w_i16"; add (V "xb_i16") (mul (V "t") (I 32))]);
                  decl CT_I32 "cs"  (shr (V "dot") (I 12));
                  if1 (cne (V "cs") (I 0))
                    [ CS_Expr (C "ptlf_acc_merge" [addr (idx (V "acc") (V "t")); V "cs"; add (V "w_q") (idx (V "xb_q") (V "t"))]) ] ] ];
          for_inc CT_Size "t" (I 0) (V "n_tokens")
            [ set_ (idx (V "dst") (add (mul (V "t") (V "n_rows")) (V "r")))
                   (C "ptlf_acc_finish" [idx (V "acc") (V "t")]) ] ];
      if1 (cne (V "acc") (V "acc_stack")) [CS_Expr (C "free" [V "acc"])];
      CS_Expr (C "free" [V "x_nz"]);
      CS_Expr (C "free" [V "x_q"]);
      CS_Expr (C "free" [V "x_i16"]) ].

(* Helpers for 4-token unrolled loop inside ptlf_p16_gemm *)
Definition gemm_4tok_tail_stmts (hmax_body : list cstmt) : list cstmt :=
  hmax_body ++
  [ for_inc CT_Size "j" (V "i") (V "len")
      [ decl CT_U16 "pv" (C "p16_mul" [idx (V "w_row") (add (V "off") (V "j"));
                                       idx (idx (V "xs_arr") (V "k")) (add (V "off") (V "j"))]);
        set_ (idx (idx (V "prod") (V "k")) (V "j")) (V "pv");
        decl CT_U16 "rv" (cast CT_U16 (band (V "pv") (V "PTLF_CODE_MAX16")));
        if1 (cgt (V "rv") (V "rm")) [set_ (V "rm") (V "rv")] ];
    decl CT_I32 "cq" (I 0);
    decl CT_I32 "cs" (C "ptlf_p16_sum_block_acc" [idx (V "prod") (V "k"); V "len"; V "rm"; addr (V "cq")]);
    CS_Expr (C "ptlf_acc_merge" [addr (idx (V "acc") (V "k")); V "cs"; V "cq"]) ].

Definition gemm_4tok_x_decls : list cstmt :=
  [ decl (cptr CT_U16) "x0" (add (V "X") (mul (add (V "t") (I 0)) (V "n_cols")));
    decl (cptr CT_U16) "x1" (add (V "X") (mul (add (V "t") (I 1)) (V "n_cols")));
    decl (cptr CT_U16) "x2" (add (V "X") (mul (add (V "t") (I 2)) (V "n_cols")));
    decl (cptr CT_U16) "x3" (add (V "X") (mul (add (V "t") (I 3)) (V "n_cols")));
    CS_DeclArr false false t_acc "acc" [4%nat]
      (Some [ CE_InitList [I 0; I 0]; CE_InitList [I 0; I 0];
              CE_InitList [I 0; I 0]; CE_InitList [I 0; I 0] ]) ].

Definition gemm_4tok_finish_loop : cstmt :=
  for_inc CT_Int "k" (I 0) (I 4)
    [ set_ (idx (V "dst") (add (mul (add (V "t") (cast CT_Size (V "k"))) (V "n_rows")) (V "r")))
           (C "ptlf_acc_finish" [idx (V "acc") (V "k")]) ].

Definition gemm_avx512_tok (k : string) (xvar : string) : list cstmt :=
  [ cdecl_ CT_Vec512 ("vx" ++ k) (C "_mm512_loadu_si512" [cast (cptr CT_Vec512) (add (add (V xvar) (V "off")) (V "i"))]);
    cdecl_ CT_Vec512 ("rx" ++ k) (C "_mm512_and_si512" [V ("vx" ++ k); V "v_cmax"]);
    cdecl_ CT_Vec512 ("r" ++ k ++ "c")
      (C "_mm512_min_epu16" [V "v_cmax"; C "_mm512_max_epu16" [V "v_one";
         C "_mm512_subs_epu16" [C "_mm512_adds_epu16" [V "rw"; V ("rx" ++ k)]; V "v_bias"]]]);
    cdecl_ t_mask32 ("nz" ++ k) (cast t_mask32 (band (V "nzw") (C "_mm512_cmpgt_epi16_mask" [V ("rx" ++ k); V "v_zero"])));
    cdecl_ CT_Vec512 ("p" ++ k)
      (C "_mm512_maskz_mov_epi16" [V ("nz" ++ k);
         C "_mm512_or_si512" [V ("r" ++ k ++ "c");
           C "_mm512_and_si512" [C "_mm512_xor_si512" [V "vw"; V ("vx" ++ k)]; V "v_sign16"]]]) ].

Definition gemm_avx2_tok (k : string) (xvar : string) : list cstmt :=
  [ cdecl_ CT_Vec256 ("vx" ++ k) (C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (add (add (V xvar) (V "off")) (V "i"))]);
    cdecl_ CT_Vec256 ("rx" ++ k) (C "_mm256_and_si256" [V ("vx" ++ k); V "v_cmax"]);
    cdecl_ CT_Vec256 ("r" ++ k ++ "c")
      (C "_mm256_min_epu16" [V "v_cmax"; C "_mm256_max_epu16" [V "v_one";
         C "_mm256_subs_epu16" [C "_mm256_adds_epu16" [V "rw"; V ("rx" ++ k)]; V "v_bias"]]]);
    cdecl_ CT_Vec256 ("nz" ++ k) (C "_mm256_and_si256" [V "nzw"; C "_mm256_cmpgt_epi16" [V ("rx" ++ k); V "v_zero"]]);
    cdecl_ CT_Vec256 ("p" ++ k)
      (C "_mm256_and_si256" [V ("nz" ++ k);
         C "_mm256_or_si256" [V ("r" ++ k ++ "c");
           C "_mm256_and_si256" [C "_mm256_xor_si256" [V "vw"; V ("vx" ++ k)]; V "v_sign16"]]]) ].

Definition gemm_neon_tok (k : string) (xvar : string) : list cstmt :=
  [ cdecl_ CT_Vec128_U16 ("vx" ++ k) (C "vld1q_u16" [add (add (V xvar) (V "off")) (V "i")]);
    cdecl_ CT_Vec128_U16 ("rx" ++ k) (C "vandq_u16" [V ("vx" ++ k); V "v_cmax_u"]);
    cdecl_ CT_Vec128_U16 ("r" ++ k ++ "c")
      (C "vreinterpretq_u16_s16" [C "vminq_s16" [V "v_cmax_s"; C "vmaxq_s16" [V "v_one";
         C "vreinterpretq_s16_u16" [C "vqsubq_u16" [C "vqaddq_u16" [V "rw"; V ("rx" ++ k)]; V "v_bias"]]]]]);
    cdecl_ CT_Vec128_U16 ("nz" ++ k) (C "vandq_u16" [V "nzw"; C "vcgtq_u16" [V ("rx" ++ k); V "v_zero"]]);
    cdecl_ CT_Vec128_U16 ("p" ++ k)
      (C "vandq_u16" [V ("nz" ++ k);
         C "vorrq_u16" [V ("r" ++ k ++ "c");
           C "vandq_u16" [C "veorq_u16" [V "vw"; V ("vx" ++ k)]; V "v_sign16"]]]) ].

Definition fn_p16_gemm : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_p16_gemm"
    [(ptr CT_U16, "dst"); (cptr CT_U16, "W"); (cptr CT_U16, "X");
     (CT_Size, "n_rows"); (CT_Size, "n_cols"); (CT_Size, "n_tokens"); (CT_Size, "r0"); (CT_Size, "r1")]
    [ CS_Expr (C "ptlf_p16_gemm_blas" [V "dst"; V "W"; V "X"; V "n_rows"; V "n_cols"; V "n_tokens"; V "r0"; V "r1"]);
      retv;
      for_inc CT_Size "r" (V "r0") (V "r1")
        [ decl (cptr CT_U16) "w_row" (add (V "W") (mul (V "r") (V "n_cols")));
          decl CT_Size "t" (I 0);
          CS_IfDef "defined(__AVX512BW__)"
            [ cdecl_ CT_Vec512 "v_zero"   (C "_mm512_setzero_si512" []);
              cdecl_ CT_Vec512 "v_one"    (C "_mm512_set1_epi16" [I 1]);
              cdecl_ CT_Vec512 "v_bias"   (C "_mm512_set1_epi16" [cast CT_I16 (V "PTLF_BIAS16")]);
              cdecl_ CT_Vec512 "v_cmax"   (C "_mm512_set1_epi16" [cast CT_I16 (V "PTLF_CODE_MAX16")]);
              cdecl_ CT_Vec512 "v_sign16" (C "_mm512_set1_epi16" [cast CT_I16 (V "PTLF_SIGN16")]);
              for_step "t" 4 (V "n_tokens")
                (gemm_4tok_x_decls ++
                 [ CS_For (decl CT_Size "off" (I 0)) (clt (V "off") (V "n_cols")) (addeq (V "off") (I 256))
                     [ decl CT_Size "len" (tern (clt (sub (V "n_cols") (V "off")) (I 256)) (sub (V "n_cols") (V "off")) (I 256));
                       CS_DeclArr false false CT_U16 "prod" [4%nat; 256%nat] None;
                       decl CT_Vec512 "vmax0" (V "v_zero");
                       decl CT_Vec512 "vmax1" (V "v_zero");
                       decl CT_Vec512 "vmax2" (V "v_zero");
                       decl CT_Vec512 "vmax3" (V "v_zero");
                       decl CT_Size   "i"     (I 0);
                       for_step "i" 32 (V "len")
                         ([ cdecl_ CT_Vec512 "vw"  (C "_mm512_loadu_si512" [cast (cptr CT_Vec512) (add (add (V "w_row") (V "off")) (V "i"))]);
                            cdecl_ CT_Vec512 "rw"  (C "_mm512_and_si512" [V "vw"; V "v_cmax"]);
                            cdecl_ t_mask32  "nzw" (C "_mm512_cmpgt_epi16_mask" [V "rw"; V "v_zero"]) ]
                          ++ gemm_avx512_tok "0" "x0"
                          ++ gemm_avx512_tok "1" "x1"
                          ++ gemm_avx512_tok "2" "x2"
                          ++ gemm_avx512_tok "3" "x3"
                          ++ [ CS_Expr (C "_mm512_storeu_si512" [cast (ptr CT_Vec512) (add (idx (V "prod") (I 0)) (V "i")); V "p0"]);
                               CS_Expr (C "_mm512_storeu_si512" [cast (ptr CT_Vec512) (add (idx (V "prod") (I 1)) (V "i")); V "p1"]);
                               CS_Expr (C "_mm512_storeu_si512" [cast (ptr CT_Vec512) (add (idx (V "prod") (I 2)) (V "i")); V "p2"]);
                               CS_Expr (C "_mm512_storeu_si512" [cast (ptr CT_Vec512) (add (idx (V "prod") (I 3)) (V "i")); V "p3"]);
                               set_ (V "vmax0") (C "_mm512_max_epu16" [V "vmax0"; C "_mm512_maskz_mov_epi16" [V "nz0"; V "r0c"]]);
                               set_ (V "vmax1") (C "_mm512_max_epu16" [V "vmax1"; C "_mm512_maskz_mov_epi16" [V "nz1"; V "r1c"]]);
                               set_ (V "vmax2") (C "_mm512_max_epu16" [V "vmax2"; C "_mm512_maskz_mov_epi16" [V "nz2"; V "r2c"]]);
                               set_ (V "vmax3") (C "_mm512_max_epu16" [V "vmax3"; C "_mm512_maskz_mov_epi16" [V "nz3"; V "r3c"]]) ]);
                       CS_DeclArr true  false CT_Vec512      "vmax_arr" [4%nat] (Some [V "vmax0"; V "vmax1"; V "vmax2"; V "vmax3"]);
                       CS_DeclArr false false (cptr CT_U16)  "xs_arr"   [4%nat] (Some [V "x0"; V "x1"; V "x2"; V "x3"]);
                       for_inc CT_Int "k" (I 0) (I 4)
                         (gemm_4tok_tail_stmts (hmax_avx512_stmts (idx (V "vmax_arr") (V "k")) "rm" true)) ];
                   gemm_4tok_finish_loop ]) ]
            [ CS_IfDef "defined(__AVX2__)"
                [ cdecl_ CT_Vec256 "v_zero"   (C "_mm256_setzero_si256" []);
                  cdecl_ CT_Vec256 "v_one"    (C "_mm256_set1_epi16" [I 1]);
                  cdecl_ CT_Vec256 "v_bias"   (C "_mm256_set1_epi16" [cast CT_I16 (V "PTLF_BIAS16")]);
                  cdecl_ CT_Vec256 "v_cmax"   (C "_mm256_set1_epi16" [cast CT_I16 (V "PTLF_CODE_MAX16")]);
                  cdecl_ CT_Vec256 "v_sign16" (C "_mm256_set1_epi16" [cast CT_I16 (V "PTLF_SIGN16")]);
                  for_step "t" 4 (V "n_tokens")
                    (gemm_4tok_x_decls ++
                     [ CS_For (decl CT_Size "off" (I 0)) (clt (V "off") (V "n_cols")) (addeq (V "off") (I 256))
                         [ decl CT_Size "len" (tern (clt (sub (V "n_cols") (V "off")) (I 256)) (sub (V "n_cols") (V "off")) (I 256));
                           CS_DeclArr false false CT_U16 "prod" [4%nat; 256%nat] None;
                           decl CT_Vec256 "vmax0" (V "v_zero");
                           decl CT_Vec256 "vmax1" (V "v_zero");
                           decl CT_Vec256 "vmax2" (V "v_zero");
                           decl CT_Vec256 "vmax3" (V "v_zero");
                           decl CT_Size   "i"     (I 0);
                           for_step "i" 16 (V "len")
                             ([ cdecl_ CT_Vec256 "vw"  (C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (add (add (V "w_row") (V "off")) (V "i"))]);
                                cdecl_ CT_Vec256 "rw"  (C "_mm256_and_si256" [V "vw"; V "v_cmax"]);
                                cdecl_ CT_Vec256 "nzw" (C "_mm256_cmpgt_epi16" [V "rw"; V "v_zero"]) ]
                              ++ gemm_avx2_tok "0" "x0"
                              ++ gemm_avx2_tok "1" "x1"
                              ++ gemm_avx2_tok "2" "x2"
                              ++ gemm_avx2_tok "3" "x3"
                              ++ [ CS_Expr (C "_mm256_storeu_si256" [cast (ptr CT_Vec256) (add (idx (V "prod") (I 0)) (V "i")); V "p0"]);
                                   CS_Expr (C "_mm256_storeu_si256" [cast (ptr CT_Vec256) (add (idx (V "prod") (I 1)) (V "i")); V "p1"]);
                                   CS_Expr (C "_mm256_storeu_si256" [cast (ptr CT_Vec256) (add (idx (V "prod") (I 2)) (V "i")); V "p2"]);
                                   CS_Expr (C "_mm256_storeu_si256" [cast (ptr CT_Vec256) (add (idx (V "prod") (I 3)) (V "i")); V "p3"]);
                                   set_ (V "vmax0") (C "_mm256_max_epu16" [V "vmax0"; C "_mm256_and_si256" [V "r0c"; V "nz0"]]);
                                   set_ (V "vmax1") (C "_mm256_max_epu16" [V "vmax1"; C "_mm256_and_si256" [V "r1c"; V "nz1"]]);
                                   set_ (V "vmax2") (C "_mm256_max_epu16" [V "vmax2"; C "_mm256_and_si256" [V "r2c"; V "nz2"]]);
                                   set_ (V "vmax3") (C "_mm256_max_epu16" [V "vmax3"; C "_mm256_and_si256" [V "r3c"; V "nz3"]]) ]);
                           CS_DeclArr true  false CT_Vec256     "vmax_arr" [4%nat] (Some [V "vmax0"; V "vmax1"; V "vmax2"; V "vmax3"]);
                           CS_DeclArr false false (cptr CT_U16) "xs_arr"   [4%nat] (Some [V "x0"; V "x1"; V "x2"; V "x3"]);
                           for_inc CT_Int "k" (I 0) (I 4)
                             (gemm_4tok_tail_stmts (hmax_avx2_stmts (idx (V "vmax_arr") (V "k")) "rm" true)) ];
                       gemm_4tok_finish_loop ]) ]
                [ CS_IfDef "defined(__ARM_NEON)"
                    [ cdecl_ CT_Vec128_U16 "v_zero"   (C "vdupq_n_u16" [I 0]);
                      cdecl_ CT_Vec128_I16 "v_one"    (C "vdupq_n_s16" [I 1]);
                      cdecl_ CT_Vec128_U16 "v_bias"   (C "vdupq_n_u16" [cast CT_U16 (V "PTLF_BIAS16")]);
                      cdecl_ CT_Vec128_U16 "v_cmax_u" (C "vdupq_n_u16" [cast CT_U16 (V "PTLF_CODE_MAX16")]);
                      cdecl_ CT_Vec128_I16 "v_cmax_s" (C "vdupq_n_s16" [cast CT_I16 (V "PTLF_CODE_MAX16")]);
                      cdecl_ CT_Vec128_U16 "v_sign16" (C "vdupq_n_u16" [cast CT_U16 (V "PTLF_SIGN16")]);
                      for_step "t" 4 (V "n_tokens")
                        (gemm_4tok_x_decls ++
                         [ CS_For (decl CT_Size "off" (I 0)) (clt (V "off") (V "n_cols")) (addeq (V "off") (I 256))
                             [ decl CT_Size "len" (tern (clt (sub (V "n_cols") (V "off")) (I 256)) (sub (V "n_cols") (V "off")) (I 256));
                               CS_DeclArr false false CT_U16 "prod" [4%nat; 256%nat] None;
                               decl CT_Vec128_U16 "vmax0" (V "v_zero");
                               decl CT_Vec128_U16 "vmax1" (V "v_zero");
                               decl CT_Vec128_U16 "vmax2" (V "v_zero");
                               decl CT_Vec128_U16 "vmax3" (V "v_zero");
                               decl CT_Size       "i"     (I 0);
                               for_step "i" 8 (V "len")
                                 ([ cdecl_ CT_Vec128_U16 "vw"  (C "vld1q_u16" [add (add (V "w_row") (V "off")) (V "i")]);
                                    cdecl_ CT_Vec128_U16 "rw"  (C "vandq_u16" [V "vw"; V "v_cmax_u"]);
                                    cdecl_ CT_Vec128_U16 "nzw" (C "vcgtq_u16" [V "rw"; V "v_zero"]) ]
                                  ++ gemm_neon_tok "0" "x0"
                                  ++ gemm_neon_tok "1" "x1"
                                  ++ gemm_neon_tok "2" "x2"
                                  ++ gemm_neon_tok "3" "x3"
                                  ++ [ CS_Expr (C "vst1q_u16" [add (idx (V "prod") (I 0)) (V "i"); V "p0"]);
                                       CS_Expr (C "vst1q_u16" [add (idx (V "prod") (I 1)) (V "i"); V "p1"]);
                                       CS_Expr (C "vst1q_u16" [add (idx (V "prod") (I 2)) (V "i"); V "p2"]);
                                       CS_Expr (C "vst1q_u16" [add (idx (V "prod") (I 3)) (V "i"); V "p3"]);
                                       set_ (V "vmax0") (C "vmaxq_u16" [V "vmax0"; C "vandq_u16" [V "r0c"; V "nz0"]]);
                                       set_ (V "vmax1") (C "vmaxq_u16" [V "vmax1"; C "vandq_u16" [V "r1c"; V "nz1"]]);
                                       set_ (V "vmax2") (C "vmaxq_u16" [V "vmax2"; C "vandq_u16" [V "r2c"; V "nz2"]]);
                                       set_ (V "vmax3") (C "vmaxq_u16" [V "vmax3"; C "vandq_u16" [V "r3c"; V "nz3"]]) ]);
                               CS_DeclArr true  false CT_Vec128_U16 "vmax_arr" [4%nat] (Some [V "vmax0"; V "vmax1"; V "vmax2"; V "vmax3"]);
                               CS_DeclArr false false (cptr CT_U16) "xs_arr"   [4%nat] (Some [V "x0"; V "x1"; V "x2"; V "x3"]);
                               for_inc CT_Int "k" (I 0) (I 4)
                                 (gemm_4tok_tail_stmts (hmax_neon_stmts (idx (V "vmax_arr") (V "k")) "rm" true)) ];
                           gemm_4tok_finish_loop ]) ]
                    [] ] ];
          for_tail "t" (V "n_tokens")
            [ set_ (idx (V "dst") (add (mul (V "t") (V "n_rows")) (V "r")))
                   (C "ptlf_p16_dot_vec" [V "w_row"; add (V "X") (mul (V "t") (V "n_cols")); V "n_cols"]) ] ] ].

(* --------------------------------------------------------------------- *)
(* 6. mB int8 Table & u8 x i8 VNNI / AVX2 / NEON Dot32                   *)
(* --------------------------------------------------------------------- *)

Definition fn_m32_level_i8_table : cdecl :=
  CD_StaticInlineFn (cptr CT_I8) "ptlf_m32_level_i8_table"
    [(CT_Int, "B")]
    [ CS_DeclArr false true CT_I8 "tbl" [8%nat; 128%nat] None;
      sdecl CT_Int "inited" (I 0);
      if1 (lnot (V "inited"))
        [ decl (cptr CT_I32) "mant"  (C "p16_mant_table" []);
          decl (cptr CT_I32) "inv_q" (C "p16_inv_q_table" []);
          for_inc_le CT_Int "b" (I 2) (I 7)
            [ cdecl_ CT_I32 "stride" (mul (I 16) (shl (I 1) (sub (I 7) (V "b"))));
              cdecl_ CT_I32 "lvls"   (sub (shl (I 1) (V "b")) (I 1));
              set_ (idx (idx (V "tbl") (V "b")) (I 0)) (I 0);
              for_inc_le CT_I32 "m" (I 1) (V "lvls")
                [ decl CT_I32 "diff" (mul (sub (V "lvls") (V "m")) (V "stride"));
                  decl CT_I32 "q"    (shr (V "diff") (I 8));
                  decl CT_I32 "k"    (band (V "diff") (I 255));
                  decl0 CT_I32 "mag";
                  ife (ceq (V "k") (I 0))
                    [ set_ (V "mag")
                           (tern (clt (V "q") (V "PTLF_ADD_CUTOFF"))
                                 (shr (add (mul (I 127) (idx (V "inv_q") (V "q"))) (I 1024)) (I 11))
                                 (I 0)) ]
                    [ decl CT_I32 "t"
                        (tern (clt (add (V "q") (I 1)) (V "PTLF_ADD_CUTOFF"))
                              (shr (mul (idx (V "mant") (sub (I 256) (V "k"))) (idx (V "inv_q") (add (V "q") (I 1)))) (I 11))
                              (I 0));
                      set_ (V "mag") (shr (add (mul (I 127) (V "t")) (I 1024)) (I 11)) ];
                  if1 (cgt (V "mag") (I 127)) [set_ (V "mag") (I 127)];
                  set_ (idx (idx (V "tbl") (V "b")) (V "m")) (cast CT_I8 (V "mag")) ] ];
          set_ (V "inited") (I 1) ];
      ret (idx (V "tbl") (tern (land (cge (V "B") (I 2)) (cle (V "B") (I 7))) (V "B") (I 7))) ].

Definition fn_m32_elem_to_i8 : cdecl :=
  CD_StaticInlineFn CT_I8 "ptlf_m32_elem_to_i8"
    [(CT_Int, "B"); (t_m32elem, "q")]
    [ if1 (ceq (fld (V "q") "mag") (I 0)) [ret (I 0)];
      decl CT_I8 "mag" (idx (C "ptlf_m32_level_i8_table" [V "B"]) (fld (V "q") "mag"));
      ret (tern (fld (V "q") "neg") (cast CT_I8 (neg (V "mag"))) (V "mag")) ].

Definition fn_m32_u4_lut16 : cdecl :=
  CD_StaticInlineFn (cptr CT_I8) "ptlf_m32_u4_lut16"
    [(CT_Int, "B")]
    [ CS_DeclArr false true CT_I8 "lut" [4%nat; 16%nat] None;
      sdecl CT_Int "inited" (I 0);
      if1 (lnot (V "inited"))
        [ for_inc_le CT_Int "b" (I 2) (I 3)
            [ for_inc CT_Int "n" (I 0) (I 16)
                [ set_ (idx (idx (V "lut") (V "b")) (V "n"))
                       (C "ptlf_m32_elem_to_i8"
                          [ V "b";
                            C "m32_make_elem"
                              [ cast CT_U8 (band (shr (V "n") (I 3)) (I 1));
                                cast CT_U8 (band (V "n") (I 7)) ] ]) ] ];
          set_ (V "inited") (I 1) ];
      ret (idx (V "lut") (tern (ceq (V "B") (I 2)) (I 2) (I 3))) ].

Definition fn_unpack_u4_block_i8_simd : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_unpack_u4_block_i8_simd"
    [(ptr CT_I8, "dst32"); (CT_Int, "B"); (cptr CT_U8, "qs16")]
    [ decl (cptr CT_I8) "lut" (C "ptlf_m32_u4_lut16" [V "B"]);
      CS_IfDef "defined(__AVX2__)"
        [ decl t_m128 "raw" (C "_mm_loadu_si128" [cast (cptr t_m128) (V "qs16")]);
          decl t_m128 "mask" (C "_mm_set1_epi8" [I 15]);
          decl t_m128 "lo" (C "_mm_and_si128" [V "raw"; V "mask"]);
          decl t_m128 "hi" (C "_mm_and_si128" [C "_mm_srli_epi16" [V "raw"; I 4]; V "mask"]);
          decl t_m128 "nib0" (C "_mm_unpacklo_epi8" [V "lo"; V "hi"]);
          decl t_m128 "nib1" (C "_mm_unpackhi_epi8" [V "lo"; V "hi"]);
          decl CT_Vec256 "nibs" (C "_mm256_inserti128_si256" [C "_mm256_castsi128_si256" [V "nib0"]; V "nib1"; I 1]);
          decl CT_Vec256 "lut256" (C "_mm256_broadcastsi128_si256" [C "_mm_loadu_si128" [cast (cptr t_m128) (V "lut")]]);
          decl CT_Vec256 "out" (C "_mm256_shuffle_epi8" [V "lut256"; V "nibs"]);
          CS_Expr (C "_mm256_storeu_si256" [cast (ptr CT_Vec256) (V "dst32"); V "out"]) ]
        [ CS_IfDef "defined(__aarch64__)"
            [ decl t_u8x16 "raw" (C "vld1q_u8" [V "qs16"]);
              decl t_u8x16 "lo" (C "vandq_u8" [V "raw"; C "vdupq_n_u8" [I 15]]);
              decl t_u8x16 "hi" (C "vshrq_n_u8" [V "raw"; I 4]);
              decl t_i8x16 "tbl" (C "vld1q_s8" [V "lut"]);
              decl t_i8x16 "r_lo" (C "vqtbl1q_s8" [V "tbl"; V "lo"]);
              decl t_i8x16 "r_hi" (C "vqtbl1q_s8" [V "tbl"; V "hi"]);
              CS_Expr (C "vst1q_s8" [V "dst32"; C "vzip1q_s8" [V "r_lo"; V "r_hi"]]);
              CS_Expr (C "vst1q_s8" [add (V "dst32") (I 16); C "vzip2q_s8" [V "r_lo"; V "r_hi"]]) ]
            [ for_inc CT_Size "i" (I 0) (I 16)
                [ decl CT_U8 "b" (idx (V "qs16") (V "i"));
                  set_ (idx (V "dst32") (mul (V "i") (I 2))) (idx (V "lut") (band (V "b") (I 15)));
                  set_ (idx (V "dst32") (add (mul (V "i") (I 2)) (I 1))) (idx (V "lut") (shr (V "b") (I 4))) ] ] ] ].

Definition fn_m7_u8_lut : cdecl :=
  CD_StaticInlineFn (cptr CT_U8) "ptlf_m7_u8_lut"
    []
    [ CS_DeclArr false true CT_U8 "lut" [256%nat] None;
      sdecl CT_Int "inited" (I 0);
      if1 (lnot (V "inited"))
        [ for_inc CT_Int "p" (I 0) (I 256)
            [ decl t_m32elem "q" (C "m32_unpack_u8" [cast CT_U8 (V "p")]);
              set_ (idx (V "lut") (V "p"))
                   (cast CT_U8 (bxor (cast CT_U8 (C "ptlf_m32_elem_to_i8" [I 7; V "q"])) (U 128))) ];
          set_ (V "inited") (I 1) ];
      ret (V "lut") ].

Definition fn_m7_quant_block32_u8 : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_m7_quant_block32_u8"
    [(ptr CT_U8, "dst_qs"); (ptr CT_U8, "dst_xu"); (CT_U16, "sc"); (cptr CT_U16, "rot")]
    [ if1 (ceq (V "sc") (I 0))
        [ if1 (V "dst_qs") [CS_Expr (C "memset" [V "dst_qs"; I 0; I 32])];
          if1 (V "dst_xu") [CS_Expr (C "memset" [V "dst_xu"; I 128; I 32])];
          retv ];
      decl (cptr CT_U8) "lut" (tern (V "dst_xu") (C "ptlf_m7_u8_lut" []) (V "NULL"));
      CS_IfDef "defined(__AVX2__)"
        [ decl CT_Vec256 "vsc"     (C "_mm256_set1_epi16" [cast CT_I16 (V "sc")]);
          decl CT_Vec256 "vmask_r" (C "_mm256_set1_epi16" [I 32767]);
          decl CT_Vec256 "vmask_s" (C "_mm256_set1_epi16" [cast CT_I16 (I (-32768))]);
          decl CT_Vec256 "v8"      (C "_mm256_set1_epi16" [I 8]);
          decl CT_Vec256 "v127"    (C "_mm256_set1_epi16" [I 127]);
          decl CT_Vec256 "v0"      (C "_mm256_setzero_si256" []);
          decl CT_Vec256 "vc0"     (C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (V "rot")]);
          decl CT_Vec256 "vr0"     (C "_mm256_and_si256" [V "vc0"; V "vmask_r"]);
          decl CT_Vec256 "vi0"     (C "_mm256_srli_epi16" [C "_mm256_add_epi16" [C "_mm256_subs_epu16" [V "vsc"; V "vr0"]; V "v8"]; I 4]);
          decl CT_Vec256 "vm0"     (C "_mm256_andnot_si256" [C "_mm256_cmpeq_epi16" [V "vr0"; V "v0"]; C "_mm256_subs_epu16" [V "v127"; V "vi0"]]);
          decl CT_Vec256 "vs0"     (C "_mm256_and_si256" [C "_mm256_srli_epi16" [C "_mm256_and_si256" [V "vc0"; V "vmask_s"]; I 8]; C "_mm256_cmpgt_epi16" [V "vm0"; V "v0"]]);
          decl CT_Vec256 "vp0"     (C "_mm256_or_si256" [V "vm0"; V "vs0"]);
          decl CT_Vec256 "vc1"     (C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (add (V "rot") (I 16))]);
          decl CT_Vec256 "vr1"     (C "_mm256_and_si256" [V "vc1"; V "vmask_r"]);
          decl CT_Vec256 "vi1"     (C "_mm256_srli_epi16" [C "_mm256_add_epi16" [C "_mm256_subs_epu16" [V "vsc"; V "vr1"]; V "v8"]; I 4]);
          decl CT_Vec256 "vm1"     (C "_mm256_andnot_si256" [C "_mm256_cmpeq_epi16" [V "vr1"; V "v0"]; C "_mm256_subs_epu16" [V "v127"; V "vi1"]]);
          decl CT_Vec256 "vs1"     (C "_mm256_and_si256" [C "_mm256_srli_epi16" [C "_mm256_and_si256" [V "vc1"; V "vmask_s"]; I 8]; C "_mm256_cmpgt_epi16" [V "vm1"; V "v0"]]);
          decl CT_Vec256 "vp1"     (C "_mm256_or_si256" [V "vm1"; V "vs1"]);
          decl CT_Vec256 "vq32"    (C "_mm256_permute4x64_epi64" [C "_mm256_packus_epi16" [V "vp0"; V "vp1"]; I 216]);
          CS_DeclArr false false CT_U8 "qtmp" [32%nat] None;
          decl (ptr CT_U8) "qp"    (tern (V "dst_qs") (V "dst_qs") (V "qtmp"));
          CS_Expr (C "_mm256_storeu_si256" [cast (ptr CT_Vec256) (V "qp"); V "vq32"]);
          if1 (V "dst_xu")
            [ for_inc CT_Size "i" (I 0) (I 32)
                [ set_ (idx (V "dst_xu") (V "i")) (idx (V "lut") (idx (V "qp") (V "i"))) ] ] ]
        [ for_inc CT_Size "i" (I 0) (I 32)
            [ decl t_m32elem "q" (C "m32_quant_elem" [I 7; V "sc"; idx (V "rot") (V "i")]);
              decl CT_U8 "p" (C "m32_pack_u8" [V "q"]);
              if1 (V "dst_qs") [set_ (idx (V "dst_qs") (V "i")) (V "p")];
              if1 (V "dst_xu") [set_ (idx (V "dst_xu") (V "i")) (idx (V "lut") (V "p"))] ] ] ].

(* Gather-free scalar mant_poly3 & scale_down_binexp (proved in ptlf_amx_epilogue.v) *)
Definition fn_mant_poly3_s32 : cdecl :=
  CD_StaticInlineFn CT_I32 "ptlf_mant_poly3_s32"
    [(CT_I32, "k")]
    [ decl CT_I32 "t1" (add (shr (mul (V "k") (I 87)) (I 8)) (I 388));
      decl CT_I32 "t2" (add (shr (mul (V "t1") (V "k")) (I 8)) (I 1244));
      ret (add (I 2048) (shr (add (mul (V "t2") (V "k")) (I 128)) (I 8))) ].

Definition fn_scale_down_binexp_s32 : cdecl :=
  CD_StaticInlineFn CT_I32 "ptlf_scale_down_binexp_s32"
    [(CT_I32, "s"); (CT_I32, "d")]
    [ if1 (cge (V "d") (I 14)) [ret (I 0)];
      if1 (band (V "d") (I 1)) [set_ (V "s") (shr (mul (V "s") (I 1113)) (I 11))];
      if1 (band (V "d") (I 2)) [set_ (V "s") (shr (mul (V "s") (I 605))  (I 11))];
      if1 (band (V "d") (I 4)) [set_ (V "s") (shr (mul (V "s") (I 179))  (I 11))];
      if1 (band (V "d") (I 8)) [set_ (V "s") (shr (mul (V "s") (I 16))   (I 11))];
      ret (V "s") ].

(* Gather-free 4-wide bucket term kernel using mant_poly3 (AVX2, NEON, scalar) *)
Definition fn_bucket_terms_x4 : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_bucket_terms_x4"
    [(ptr CT_I32, "out_qi4"); (ptr CT_I32, "out_term4"); (cptr CT_I32, "dot4");
     (CT_U16, "ws0"); (CT_U16, "ws1"); (CT_U16, "ws2"); (CT_U16, "ws3");
     (CT_U16, "xs"); (cptr CT_I32, "mant")]
    [ CS_Expr (cast CT_Void (V "mant"));
      CS_IfDef "defined(__AVX2__)"
        [ decl t_m128 "vws" (C "_mm_set_epi32" [cast CT_I32 (V "ws3"); cast CT_I32 (V "ws2"); cast CT_I32 (V "ws1"); cast CT_I32 (V "ws0")]);
          decl t_m128 "vxs" (C "_mm_set1_epi32" [sub (cast CT_I32 (V "xs")) (V "PTLF_BIAS16")]);
          decl t_m128 "vrs" (C "_mm_min_epi32" [C "_mm_max_epi32" [C "_mm_add_epi32" [V "vws"; V "vxs"]; C "_mm_set1_epi32" [I 1]]; C "_mm_set1_epi32" [V "PTLF_CODE_MAX16"]]);
          decl t_m128 "vqi" (C "_mm_srli_epi32" [V "vrs"; I 8]);
          decl t_m128 "vk"  (C "_mm_and_si128"  [V "vrs"; C "_mm_set1_epi32" [I 255]]);
          decl t_m128 "vt1" (C "_mm_add_epi32" [C "_mm_srai_epi32" [C "_mm_mullo_epi32" [V "vk"; C "_mm_set1_epi32" [I 87]]; I 8]; C "_mm_set1_epi32" [I 388]]);
          decl t_m128 "vt2" (C "_mm_add_epi32" [C "_mm_srai_epi32" [C "_mm_mullo_epi32" [V "vt1"; V "vk"]; I 8]; C "_mm_set1_epi32" [I 1244]]);
          decl t_m128 "vm"  (C "_mm_add_epi32" [C "_mm_set1_epi32" [I 2048];
                               C "_mm_srai_epi32" [C "_mm_add_epi32" [C "_mm_mullo_epi32" [V "vt2"; V "vk"]; C "_mm_set1_epi32" [I 128]]; I 8]]);
          decl t_m128 "vd"  (C "_mm_loadu_si128" [cast (cptr t_m128) (V "dot4")]);
          decl t_m128 "vt"  (C "_mm_srai_epi32" [C "_mm_mullo_epi32" [V "vd"; V "vm"]; I 13]);
          CS_Expr (C "_mm_storeu_si128" [cast (ptr t_m128) (V "out_qi4"); V "vqi"]);
          CS_Expr (C "_mm_storeu_si128" [cast (ptr t_m128) (V "out_term4"); V "vt"]) ]
        [ CS_IfDef "defined(__ARM_NEON)"
            [ CS_DeclArr false false CT_I32 "wsa" [4%nat] (Some [cast CT_I32 (V "ws0"); cast CT_I32 (V "ws1"); cast CT_I32 (V "ws2"); cast CT_I32 (V "ws3")]);
              decl t_i32x4 "vws" (C "vld1q_s32" [V "wsa"]);
              decl t_i32x4 "vxs" (C "vdupq_n_s32" [sub (cast CT_I32 (V "xs")) (V "PTLF_BIAS16")]);
              decl t_i32x4 "vrs" (C "vminq_s32" [C "vmaxq_s32" [C "vaddq_s32" [V "vws"; V "vxs"]; C "vdupq_n_s32" [I 1]]; C "vdupq_n_s32" [V "PTLF_CODE_MAX16"]]);
              decl t_i32x4 "vqi" (C "vshrq_n_s32" [V "vrs"; I 8]);
              decl t_i32x4 "vk"  (C "vandq_s32" [V "vrs"; C "vdupq_n_s32" [I 255]]);
              decl t_i32x4 "vt1" (C "vaddq_s32" [C "vshrq_n_s32" [C "vmulq_s32" [V "vk"; C "vdupq_n_s32" [I 87]]; I 8]; C "vdupq_n_s32" [I 388]]);
              decl t_i32x4 "vt2" (C "vaddq_s32" [C "vshrq_n_s32" [C "vmulq_s32" [V "vt1"; V "vk"]; I 8]; C "vdupq_n_s32" [I 1244]]);
              decl t_i32x4 "vm"  (C "vaddq_s32" [C "vdupq_n_s32" [I 2048];
                                   C "vshrq_n_s32" [C "vaddq_s32" [C "vmulq_s32" [V "vt2"; V "vk"]; C "vdupq_n_s32" [I 128]]; I 8]]);
              decl t_i32x4 "vd"  (C "vld1q_s32" [V "dot4"]);
              decl t_i32x4 "vt"  (C "vshrq_n_s32" [C "vmulq_s32" [V "vd"; V "vm"]; I 13]);
              CS_Expr (C "vst1q_s32" [V "out_qi4"; V "vqi"]);
              CS_Expr (C "vst1q_s32" [V "out_term4"; V "vt"]) ]
            [ CS_DeclArr false false CT_U16 "wsa" [4%nat] (Some [V "ws0"; V "ws1"; V "ws2"; V "ws3"]);
              decl CT_I32 "xs_b" (sub (cast CT_I32 (V "xs")) (V "PTLF_BIAS16"));
              for_inc CT_Int "i" (I 0) (I 4)
                [ decl CT_I32 "rs_raw" (add (cast CT_I32 (idx (V "wsa") (V "i"))) (V "xs_b"));
                  decl CT_I32 "rs" (tern (clt (V "rs_raw") (I 1)) (I 1) (tern (cgt (V "rs_raw") (V "PTLF_CODE_MAX16")) (V "PTLF_CODE_MAX16") (V "rs_raw")));
                  set_ (idx (V "out_qi4") (V "i")) (shr (V "rs") (I 8));
                  set_ (idx (V "out_term4") (V "i")) (shr (mul (idx (V "dot4") (V "i")) (C "ptlf_mant_poly3_s32" [band (V "rs") (I 255)])) (I 13)) ] ] ] ].

Definition fn_dot32_u8_i8_vec : cdecl :=
  CD_StaticInlineFn CT_I32 "ptlf_dot32_u8_i8_vec"
    [(cptr CT_U8, "x_u8"); (cptr CT_I8, "w_i8"); (CT_I16, "w_qsum")]
    [ CS_IfDef "defined(__AVX512VNNI__) && defined(__AVX512VL__)"
        [ decl CT_Vec256 "xv"  (C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (V "x_u8")]);
          decl CT_Vec256 "wv"  (C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (V "w_i8")]);
          decl CT_Vec256 "acc" (C "_mm256_dpbusd_epi32" [C "_mm256_setzero_si256" []; V "xv"; V "wv"]);
          decl t_m128    "s4"  (C "_mm_add_epi32" [C "_mm256_castsi256_si128" [V "acc"]; C "_mm256_extracti128_si256" [V "acc"; I 1]]);
          decl t_m128    "s2"  (C "_mm_add_epi32" [V "s4"; C "_mm_srli_si128" [V "s4"; I 8]]);
          decl t_m128    "s1"  (C "_mm_add_epi32" [V "s2"; C "_mm_srli_si128" [V "s2"; I 4]]);
          ret (sub (C "_mm_cvtsi128_si32" [V "s1"]) (shl (cast CT_I32 (V "w_qsum")) (I 7))) ]
        [ CS_IfDef "defined(__AVX2__)"
            [ decl CT_Vec256 "x_i8" (C "_mm256_xor_si256" [C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (V "x_u8")];
                                                           C "_mm256_set1_epi8" [cast t_char (I 128)]]);
              decl CT_Vec256 "w_v"  (C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (V "w_i8")]);
              decl CT_Vec256 "ax"   (C "_mm256_abs_epi8"  [V "x_i8"]);
              decl CT_Vec256 "sw"   (C "_mm256_sign_epi8" [V "w_v"; V "x_i8"]);
              decl CT_Vec256 "p16"  (C "_mm256_maddubs_epi16" [V "ax"; V "sw"]);
              decl CT_Vec256 "acc"  (C "_mm256_madd_epi16" [V "p16"; C "_mm256_set1_epi16" [I 1]]);
              decl t_m128    "s4"   (C "_mm_add_epi32" [C "_mm256_castsi256_si128" [V "acc"]; C "_mm256_extracti128_si256" [V "acc"; I 1]]);
              decl t_m128    "s2"   (C "_mm_add_epi32" [V "s4"; C "_mm_srli_si128" [V "s4"; I 8]]);
              decl t_m128    "s1"   (C "_mm_add_epi32" [V "s2"; C "_mm_srli_si128" [V "s2"; I 4]]);
              CS_Expr (cast CT_Void (V "w_qsum"));
              ret (C "_mm_cvtsi128_si32" [V "s1"]) ]
            [ CS_IfDef "defined(__ARM_NEON)"
                [ decl t_i32x4   "acc"   (C "vdupq_n_s32" [I 0]);
                  cdecl_ t_u8x16 "v_xor" (C "vdupq_n_u8" [I 128]);
                  CS_For (decl CT_Int "off" (I 0)) (clt (V "off") (I 32)) (addeq (V "off") (I 16))
                    [ decl t_i8x16       "xv" (C "vreinterpretq_s8_u8" [C "veorq_u8" [C "vld1q_u8" [add (V "x_u8") (V "off")]; V "v_xor"]]);
                      decl t_i8x16       "wv" (C "vld1q_s8" [add (V "w_i8") (V "off")]);
                      decl CT_Vec128_I16 "lo" (C "vmull_s8" [C "vget_low_s8"  [V "xv"]; C "vget_low_s8"  [V "wv"]]);
                      decl CT_Vec128_I16 "hi" (C "vmull_s8" [C "vget_high_s8" [V "xv"]; C "vget_high_s8" [V "wv"]]);
                      set_ (V "acc") (C "vpadalq_s16" [V "acc"; V "lo"]);
                      set_ (V "acc") (C "vpadalq_s16" [V "acc"; V "hi"]) ];
                  CS_Expr (cast CT_Void (V "w_qsum"));
                  CS_IfDef "defined(__aarch64__)"
                    [ ret (C "vaddvq_s32" [V "acc"]) ]
                    [ decl t_i32x2 "s2" (C "vadd_s32" [C "vget_low_s32" [V "acc"]; C "vget_high_s32" [V "acc"]]);
                      ret (C "vget_lane_s32" [C "vpadd_s32" [V "s2"; V "s2"]; I 0]) ] ]
                [ decl CT_I32 "sum" (I 0);
                  for_inc CT_Int "i" (I 0) (I 32)
                    [ addeq (V "sum") (mul (cast CT_I32 (cast CT_I8 (bxor (idx (V "x_u8") (V "i")) (U 128))))
                                           (cast CT_I32 (idx (V "w_i8") (V "i")))) ];
                  CS_Expr (cast CT_Void (V "w_qsum"));
                  ret (V "sum") ] ] ] ].

(* Shared-activation 2-row dot32: loads/transforms x_u8 ONCE for Gate+Up *)
Definition fn_dot32_u8_i8_x2 : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_dot32_u8_i8_x2"
    [(ptr CT_I32, "out2"); (cptr CT_U8, "x_u8");
     (cptr CT_I8, "w0"); (cptr CT_I8, "w1");
     (CT_I16, "wq0"); (CT_I16, "wq1")]
    [ CS_IfDef "defined(__AVX512VNNI__) && defined(__AVX512VL__)"
        [ decl CT_Vec256 "xv" (C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (V "x_u8")]);
          decl CT_Vec256 "a0" (C "_mm256_dpbusd_epi32" [C "_mm256_setzero_si256" []; V "xv"; C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (V "w0")]]);
          decl CT_Vec256 "a1" (C "_mm256_dpbusd_epi32" [C "_mm256_setzero_si256" []; V "xv"; C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (V "w1")]]);
          decl t_m128 "s0" (C "_mm_add_epi32" [C "_mm256_castsi256_si128" [V "a0"]; C "_mm256_extracti128_si256" [V "a0"; I 1]]);
          decl t_m128 "s1" (C "_mm_add_epi32" [C "_mm256_castsi256_si128" [V "a1"]; C "_mm256_extracti128_si256" [V "a1"; I 1]]);
          decl t_m128 "h01" (C "_mm_hadd_epi32" [V "s0"; V "s1"]);
          decl t_m128 "r01" (C "_mm_hadd_epi32" [V "h01"; V "h01"]);
          set_ (idx (V "out2") (I 0)) (sub (C "_mm_cvtsi128_si32" [V "r01"]) (shl (cast CT_I32 (V "wq0")) (I 7)));
          set_ (idx (V "out2") (I 1)) (sub (C "_mm_extract_epi32" [V "r01"; I 1]) (shl (cast CT_I32 (V "wq1")) (I 7))) ]
        [ CS_IfDef "defined(__AVX2__)"
            [ decl CT_Vec256 "x_i8" (C "_mm256_xor_si256" [C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (V "x_u8")];
                                                           C "_mm256_set1_epi8" [cast t_char (I 128)]]);
              decl CT_Vec256 "ax"   (C "_mm256_abs_epi8" [V "x_i8"]);
              decl CT_Vec256 "ones" (C "_mm256_set1_epi16" [I 1]);
              decl CT_Vec256 "a0"   (C "_mm256_madd_epi16" [C "_mm256_maddubs_epi16" [V "ax"; C "_mm256_sign_epi8" [C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (V "w0")]; V "x_i8"]]; V "ones"]);
              decl CT_Vec256 "a1"   (C "_mm256_madd_epi16" [C "_mm256_maddubs_epi16" [V "ax"; C "_mm256_sign_epi8" [C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (V "w1")]; V "x_i8"]]; V "ones"]);
              decl t_m128 "s0" (C "_mm_add_epi32" [C "_mm256_castsi256_si128" [V "a0"]; C "_mm256_extracti128_si256" [V "a0"; I 1]]);
              decl t_m128 "s1" (C "_mm_add_epi32" [C "_mm256_castsi256_si128" [V "a1"]; C "_mm256_extracti128_si256" [V "a1"; I 1]]);
              decl t_m128 "h01" (C "_mm_hadd_epi32" [V "s0"; V "s1"]);
              decl t_m128 "r01" (C "_mm_hadd_epi32" [V "h01"; V "h01"]);
              CS_Expr (cast CT_Void (V "wq0")); CS_Expr (cast CT_Void (V "wq1"));
              set_ (idx (V "out2") (I 0)) (C "_mm_cvtsi128_si32" [V "r01"]);
              set_ (idx (V "out2") (I 1)) (C "_mm_extract_epi32" [V "r01"; I 1]) ]
            [ set_ (idx (V "out2") (I 0)) (C "ptlf_dot32_u8_i8_vec" [V "x_u8"; V "w0"; V "wq0"]);
              set_ (idx (V "out2") (I 1)) (C "ptlf_dot32_u8_i8_vec" [V "x_u8"; V "w1"; V "wq1"]) ] ] ].

(* Shared-activation 4-row dot32: loads/transforms x_u8 ONCE for 4 rows;
   uses proved 4x4 transpose-reduction (transpose4x4_hsum_exact) instead of 3x vphaddd *)
Definition fn_dot32_u8_i8_x4 : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_dot32_u8_i8_x4"
    [(ptr CT_I32, "out4"); (cptr CT_U8, "x_u8");
     (cptr CT_I8, "w0"); (cptr CT_I8, "w1"); (cptr CT_I8, "w2"); (cptr CT_I8, "w3");
     (CT_I16, "wq0"); (CT_I16, "wq1"); (CT_I16, "wq2"); (CT_I16, "wq3")]
    [ CS_IfDef "defined(__AVX512VNNI__) && defined(__AVX512VL__)"
        [ decl CT_Vec256 "xv" (C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (V "x_u8")]);
          decl CT_Vec256 "a0" (C "_mm256_dpbusd_epi32" [C "_mm256_setzero_si256" []; V "xv"; C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (V "w0")]]);
          decl CT_Vec256 "a1" (C "_mm256_dpbusd_epi32" [C "_mm256_setzero_si256" []; V "xv"; C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (V "w1")]]);
          decl CT_Vec256 "a2" (C "_mm256_dpbusd_epi32" [C "_mm256_setzero_si256" []; V "xv"; C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (V "w2")]]);
          decl CT_Vec256 "a3" (C "_mm256_dpbusd_epi32" [C "_mm256_setzero_si256" []; V "xv"; C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (V "w3")]]);
          decl t_m128 "s0"   (C "_mm_add_epi32" [C "_mm256_castsi256_si128" [V "a0"]; C "_mm256_extracti128_si256" [V "a0"; I 1]]);
          decl t_m128 "s1"   (C "_mm_add_epi32" [C "_mm256_castsi256_si128" [V "a1"]; C "_mm256_extracti128_si256" [V "a1"; I 1]]);
          decl t_m128 "s2"   (C "_mm_add_epi32" [C "_mm256_castsi256_si128" [V "a2"]; C "_mm256_extracti128_si256" [V "a2"; I 1]]);
          decl t_m128 "s3"   (C "_mm_add_epi32" [C "_mm256_castsi256_si128" [V "a3"]; C "_mm256_extracti128_si256" [V "a3"; I 1]]);
          decl t_m128 "t0"   (C "_mm_unpacklo_epi32" [V "s0"; V "s1"]);
          decl t_m128 "t1"   (C "_mm_unpacklo_epi32" [V "s2"; V "s3"]);
          decl t_m128 "t2"   (C "_mm_unpackhi_epi32" [V "s0"; V "s1"]);
          decl t_m128 "t3"   (C "_mm_unpackhi_epi32" [V "s2"; V "s3"]);
          decl t_m128 "col0" (C "_mm_unpacklo_epi64" [V "t0"; V "t1"]);
          decl t_m128 "col1" (C "_mm_unpackhi_epi64" [V "t0"; V "t1"]);
          decl t_m128 "col2" (C "_mm_unpacklo_epi64" [V "t2"; V "t3"]);
          decl t_m128 "col3" (C "_mm_unpackhi_epi64" [V "t2"; V "t3"]);
          decl t_m128 "r4"   (C "_mm_add_epi32" [C "_mm_add_epi32" [V "col0"; V "col1"]; C "_mm_add_epi32" [V "col2"; V "col3"]]);
          decl t_m128 "q4"   (C "_mm_slli_epi32" [C "_mm_set_epi32" [cast CT_I32 (V "wq3"); cast CT_I32 (V "wq2"); cast CT_I32 (V "wq1"); cast CT_I32 (V "wq0")]; I 7]);
          CS_Expr (C "_mm_storeu_si128" [cast (ptr t_m128) (V "out4"); C "_mm_sub_epi32" [V "r4"; V "q4"]]) ]
        [ CS_IfDef "defined(__AVX2__)"
            [ decl CT_Vec256 "x_i8" (C "_mm256_xor_si256" [C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (V "x_u8")];
                                                           C "_mm256_set1_epi8" [cast t_char (I 128)]]);
              decl CT_Vec256 "ax"   (C "_mm256_abs_epi8" [V "x_i8"]);
              decl CT_Vec256 "ones" (C "_mm256_set1_epi16" [I 1]);
              decl CT_Vec256 "a0"   (C "_mm256_madd_epi16" [C "_mm256_maddubs_epi16" [V "ax"; C "_mm256_sign_epi8" [C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (V "w0")]; V "x_i8"]]; V "ones"]);
              decl CT_Vec256 "a1"   (C "_mm256_madd_epi16" [C "_mm256_maddubs_epi16" [V "ax"; C "_mm256_sign_epi8" [C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (V "w1")]; V "x_i8"]]; V "ones"]);
              decl CT_Vec256 "a2"   (C "_mm256_madd_epi16" [C "_mm256_maddubs_epi16" [V "ax"; C "_mm256_sign_epi8" [C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (V "w2")]; V "x_i8"]]; V "ones"]);
              decl CT_Vec256 "a3"   (C "_mm256_madd_epi16" [C "_mm256_maddubs_epi16" [V "ax"; C "_mm256_sign_epi8" [C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (V "w3")]; V "x_i8"]]; V "ones"]);
              decl t_m128 "s0"   (C "_mm_add_epi32" [C "_mm256_castsi256_si128" [V "a0"]; C "_mm256_extracti128_si256" [V "a0"; I 1]]);
              decl t_m128 "s1"   (C "_mm_add_epi32" [C "_mm256_castsi256_si128" [V "a1"]; C "_mm256_extracti128_si256" [V "a1"; I 1]]);
              decl t_m128 "s2"   (C "_mm_add_epi32" [C "_mm256_castsi256_si128" [V "a2"]; C "_mm256_extracti128_si256" [V "a2"; I 1]]);
              decl t_m128 "s3"   (C "_mm_add_epi32" [C "_mm256_castsi256_si128" [V "a3"]; C "_mm256_extracti128_si256" [V "a3"; I 1]]);
              decl t_m128 "t0"   (C "_mm_unpacklo_epi32" [V "s0"; V "s1"]);
              decl t_m128 "t1"   (C "_mm_unpacklo_epi32" [V "s2"; V "s3"]);
              decl t_m128 "t2"   (C "_mm_unpackhi_epi32" [V "s0"; V "s1"]);
              decl t_m128 "t3"   (C "_mm_unpackhi_epi32" [V "s2"; V "s3"]);
              decl t_m128 "col0" (C "_mm_unpacklo_epi64" [V "t0"; V "t1"]);
              decl t_m128 "col1" (C "_mm_unpackhi_epi64" [V "t0"; V "t1"]);
              decl t_m128 "col2" (C "_mm_unpacklo_epi64" [V "t2"; V "t3"]);
              decl t_m128 "col3" (C "_mm_unpackhi_epi64" [V "t2"; V "t3"]);
              decl t_m128 "r4"   (C "_mm_add_epi32" [C "_mm_add_epi32" [V "col0"; V "col1"]; C "_mm_add_epi32" [V "col2"; V "col3"]]);
              CS_Expr (cast CT_Void (V "wq0")); CS_Expr (cast CT_Void (V "wq1"));
              CS_Expr (cast CT_Void (V "wq2")); CS_Expr (cast CT_Void (V "wq3"));
              CS_Expr (C "_mm_storeu_si128" [cast (ptr t_m128) (V "out4"); V "r4"]) ]
            [ CS_IfDef "defined(__ARM_NEON)"
                [ cdecl_ t_u8x16 "v_xor" (C "vdupq_n_u8" [I 128]);
                  decl t_i32x4 "a0" (C "vdupq_n_s32" [I 0]);
                  decl t_i32x4 "a1" (C "vdupq_n_s32" [I 0]);
                  decl t_i32x4 "a2" (C "vdupq_n_s32" [I 0]);
                  decl t_i32x4 "a3" (C "vdupq_n_s32" [I 0]);
                  CS_For (decl CT_Int "off" (I 0)) (clt (V "off") (I 32)) (addeq (V "off") (I 16))
                    [ decl t_i8x16 "xv" (C "vreinterpretq_s8_u8" [C "veorq_u8" [C "vld1q_u8" [add (V "x_u8") (V "off")]; V "v_xor"]]);
                      decl t_i8x16 "wv0" (C "vld1q_s8" [add (V "w0") (V "off")]);
                      decl t_i8x16 "wv1" (C "vld1q_s8" [add (V "w1") (V "off")]);
                      decl t_i8x16 "wv2" (C "vld1q_s8" [add (V "w2") (V "off")]);
                      decl t_i8x16 "wv3" (C "vld1q_s8" [add (V "w3") (V "off")]);
                      set_ (V "a0") (C "vpadalq_s16" [C "vpadalq_s16" [V "a0"; C "vmull_s8" [C "vget_low_s8" [V "xv"]; C "vget_low_s8" [V "wv0"]]];
                                                      C "vmull_s8" [C "vget_high_s8" [V "xv"]; C "vget_high_s8" [V "wv0"]]]);
                      set_ (V "a1") (C "vpadalq_s16" [C "vpadalq_s16" [V "a1"; C "vmull_s8" [C "vget_low_s8" [V "xv"]; C "vget_low_s8" [V "wv1"]]];
                                                      C "vmull_s8" [C "vget_high_s8" [V "xv"]; C "vget_high_s8" [V "wv1"]]]);
                      set_ (V "a2") (C "vpadalq_s16" [C "vpadalq_s16" [V "a2"; C "vmull_s8" [C "vget_low_s8" [V "xv"]; C "vget_low_s8" [V "wv2"]]];
                                                      C "vmull_s8" [C "vget_high_s8" [V "xv"]; C "vget_high_s8" [V "wv2"]]]);
                      set_ (V "a3") (C "vpadalq_s16" [C "vpadalq_s16" [V "a3"; C "vmull_s8" [C "vget_low_s8" [V "xv"]; C "vget_low_s8" [V "wv3"]]];
                                                      C "vmull_s8" [C "vget_high_s8" [V "xv"]; C "vget_high_s8" [V "wv3"]]]) ];
                  CS_Expr (cast CT_Void (V "wq0")); CS_Expr (cast CT_Void (V "wq1"));
                  CS_Expr (cast CT_Void (V "wq2")); CS_Expr (cast CT_Void (V "wq3"));
                  CS_IfDef "defined(__aarch64__)"
                    [ decl t_i32x4 "p01" (C "vpaddq_s32" [V "a0"; V "a1"]);
                      decl t_i32x4 "p23" (C "vpaddq_s32" [V "a2"; V "a3"]);
                      CS_Expr (C "vst1q_s32" [V "out4"; C "vpaddq_s32" [V "p01"; V "p23"]]) ]
                    [ set_ (idx (V "out4") (I 0)) (C "vget_lane_s32" [C "vpadd_s32" [C "vadd_s32" [C "vget_low_s32" [V "a0"]; C "vget_high_s32" [V "a0"]]; C "vadd_s32" [C "vget_low_s32" [V "a0"]; C "vget_high_s32" [V "a0"]]]; I 0]);
                      set_ (idx (V "out4") (I 1)) (C "vget_lane_s32" [C "vpadd_s32" [C "vadd_s32" [C "vget_low_s32" [V "a1"]; C "vget_high_s32" [V "a1"]]; C "vadd_s32" [C "vget_low_s32" [V "a1"]; C "vget_high_s32" [V "a1"]]]; I 0]);
                      set_ (idx (V "out4") (I 2)) (C "vget_lane_s32" [C "vpadd_s32" [C "vadd_s32" [C "vget_low_s32" [V "a2"]; C "vget_high_s32" [V "a2"]]; C "vadd_s32" [C "vget_low_s32" [V "a2"]; C "vget_high_s32" [V "a2"]]]; I 0]);
                      set_ (idx (V "out4") (I 3)) (C "vget_lane_s32" [C "vpadd_s32" [C "vadd_s32" [C "vget_low_s32" [V "a3"]; C "vget_high_s32" [V "a3"]]; C "vadd_s32" [C "vget_low_s32" [V "a3"]; C "vget_high_s32" [V "a3"]]]; I 0]) ] ]
                [ set_ (idx (V "out4") (I 0)) (C "ptlf_dot32_u8_i8_vec" [V "x_u8"; V "w0"; V "wq0"]);
                  set_ (idx (V "out4") (I 1)) (C "ptlf_dot32_u8_i8_vec" [V "x_u8"; V "w1"; V "wq1"]);
                  set_ (idx (V "out4") (I 2)) (C "ptlf_dot32_u8_i8_vec" [V "x_u8"; V "w2"; V "wq2"]);
                  set_ (idx (V "out4") (I 3)) (C "ptlf_dot32_u8_i8_vec" [V "x_u8"; V "w3"; V "wq3"]) ] ] ] ].

(* --------------------------------------------------------------------- *)
(* 6b. Register-Resident 4-Wide SIMD Accumulator (acc_merge_x4)          *)
(*     & Vectorized 5-Stage Fixed-Point FWHT32 (fwht32_stage5_equiv)     *)
(* --------------------------------------------------------------------- *)

Definition td_ptlf_acc4_t : cdecl :=
  CD_TypedefStruct "ptlf_acc4_t"
    [ CF_Field CT_I32 "sum" (Some 4%nat);
      CF_Field CT_I32 "q"   (Some 4%nat) ].

Definition fn_acc4_init : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_acc4_init"
    [(ptr t_acc4, "a")]
    [ for_inc CT_Int "i" (I 0) (I 4)
        [ set_ (idx (arr (V "a") "sum") (V "i")) (I 0);
          set_ (idx (arr (V "a") "q")   (V "i")) (I 0) ] ].

Definition fn_sse_scale_down_binexp : cdecl :=
  CD_StaticInlineFn t_m128 "ptlf_sse_scale_down_binexp"
    [(t_m128, "s"); (t_m128, "d")]
    [ decl t_m128 "m_zero" (C "_mm_cmpgt_epi32" [V "d"; C "_mm_set1_epi32" [I 13]]);
      set_ (V "s") (C "_mm_andnot_si128" [V "m_zero"; V "s"]);
      decl t_m128 "m0" (C "_mm_cmpeq_epi32" [C "_mm_and_si128" [V "d"; C "_mm_set1_epi32" [I 1]]; C "_mm_set1_epi32" [I 1]]);
      set_ (V "s") (C "_mm_blendv_epi8" [V "s"; C "_mm_srai_epi32" [C "_mm_mullo_epi32" [V "s"; C "_mm_set1_epi32" [I 1113]]; I 11]; V "m0"]);
      decl t_m128 "m1" (C "_mm_cmpeq_epi32" [C "_mm_and_si128" [V "d"; C "_mm_set1_epi32" [I 2]]; C "_mm_set1_epi32" [I 2]]);
      set_ (V "s") (C "_mm_blendv_epi8" [V "s"; C "_mm_srai_epi32" [C "_mm_mullo_epi32" [V "s"; C "_mm_set1_epi32" [I 605]];  I 11]; V "m1"]);
      decl t_m128 "m2" (C "_mm_cmpeq_epi32" [C "_mm_and_si128" [V "d"; C "_mm_set1_epi32" [I 4]]; C "_mm_set1_epi32" [I 4]]);
      set_ (V "s") (C "_mm_blendv_epi8" [V "s"; C "_mm_srai_epi32" [C "_mm_mullo_epi32" [V "s"; C "_mm_set1_epi32" [I 179]];  I 11]; V "m2"]);
      decl t_m128 "m3" (C "_mm_cmpeq_epi32" [C "_mm_and_si128" [V "d"; C "_mm_set1_epi32" [I 8]]; C "_mm_set1_epi32" [I 8]]);
      set_ (V "s") (C "_mm_blendv_epi8" [V "s"; C "_mm_srai_epi32" [C "_mm_mullo_epi32" [V "s"; C "_mm_set1_epi32" [I 16]];   I 11]; V "m3"]);
      ret (V "s") ].

Definition fn_neon_scale_down_binexp : cdecl :=
  CD_StaticInlineFn t_i32x4 "ptlf_neon_scale_down_binexp"
    [(t_i32x4, "s"); (t_i32x4, "d")]
    [ decl t_u32x4 "m_zero" (C "vcgeq_s32" [V "d"; C "vdupq_n_s32" [I 14]]);
      set_ (V "s") (C "vbslq_s32" [V "m_zero"; C "vdupq_n_s32" [I 0]; V "s"]);
      decl t_u32x4 "m0" (C "vtstq_s32" [V "d"; C "vdupq_n_s32" [I 1]]);
      set_ (V "s") (C "vbslq_s32" [V "m0"; C "vshrq_n_s32" [C "vmulq_s32" [V "s"; C "vdupq_n_s32" [I 1113]]; I 11]; V "s"]);
      decl t_u32x4 "m1" (C "vtstq_s32" [V "d"; C "vdupq_n_s32" [I 2]]);
      set_ (V "s") (C "vbslq_s32" [V "m1"; C "vshrq_n_s32" [C "vmulq_s32" [V "s"; C "vdupq_n_s32" [I 605]];  I 11]; V "s"]);
      decl t_u32x4 "m2" (C "vtstq_s32" [V "d"; C "vdupq_n_s32" [I 4]]);
      set_ (V "s") (C "vbslq_s32" [V "m2"; C "vshrq_n_s32" [C "vmulq_s32" [V "s"; C "vdupq_n_s32" [I 179]];  I 11]; V "s"]);
      decl t_u32x4 "m3" (C "vtstq_s32" [V "d"; C "vdupq_n_s32" [I 8]]);
      set_ (V "s") (C "vbslq_s32" [V "m3"; C "vshrq_n_s32" [C "vmulq_s32" [V "s"; C "vdupq_n_s32" [I 16]];   I 11]; V "s"]);
      ret (V "s") ].

Definition fn_acc4_merge_cs_cq : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_acc4_merge_cs_cq"
    [(ptr t_acc4, "acc"); (cptr CT_I32, "cs4"); (cptr CT_I32, "cq4")]
    [ CS_IfDef "defined(__AVX2__)"
        [ decl t_m128 "v_zero" (C "_mm_setzero_si128" []);
          decl t_m128 "v_cs"   (C "_mm_loadu_si128" [cast (cptr t_m128) (V "cs4")]);
          decl t_m128 "m_cs_z" (C "_mm_cmpeq_epi32" [V "v_cs"; V "v_zero"]);
          if1 (ceq (C "_mm_movemask_epi8" [V "m_cs_z"]) (I 65535)) [retv];
          decl t_m128 "v_cq"   (C "_mm_loadu_si128" [cast (cptr t_m128) (V "cq4")]);
          decl t_m128 "as"     (C "_mm_loadu_si128" [cast (cptr t_m128) (arr (V "acc") "sum")]);
          decl t_m128 "aq"     (C "_mm_loadu_si128" [cast (cptr t_m128) (arr (V "acc") "q")]);
          decl t_m128 "m_as_z" (C "_mm_cmpeq_epi32" [V "as"; V "v_zero"]);
          decl t_m128 "q_new"  (C "_mm_max_epi32" [V "aq"; V "v_cq"]);
          decl t_m128 "s_acc"  (C "ptlf_sse_scale_down_binexp" [V "as";   C "_mm_sub_epi32" [V "q_new"; V "aq"]]);
          decl t_m128 "s_c"    (C "ptlf_sse_scale_down_binexp" [V "v_cs"; C "_mm_sub_epi32" [V "q_new"; V "v_cq"]]);
          decl t_m128 "sum1"   (C "_mm_add_epi32" [V "s_acc"; V "s_c"]);
          decl t_m128 "res_s"  (C "_mm_blendv_epi8" [C "_mm_blendv_epi8" [V "sum1"; V "v_cs"; V "m_as_z"]; V "as"; V "m_cs_z"]);
          decl t_m128 "res_q"  (C "_mm_blendv_epi8" [C "_mm_blendv_epi8" [V "q_new"; V "v_cq"; V "m_as_z"]; V "aq"; V "m_cs_z"]);
          decl t_m128 "v_lim"  (C "_mm_set1_epi32" [I 1048575]);
          decl t_m128 "m_hi"   (C "_mm_cmpgt_epi32" [C "_mm_abs_epi32" [V "res_s"]; V "v_lim"]);
          if1 (C "_mm_movemask_epi8" [V "m_hi"])
            [ decl t_m128 "v_1113" (C "_mm_set1_epi32" [I 1113]);
              decl t_m128 "v_one"  (C "_mm_set1_epi32" [I 1]);
              set_ (V "res_s") (C "_mm_blendv_epi8" [V "res_s"; C "_mm_srai_epi32" [C "_mm_mullo_epi32" [C "_mm_srai_epi32" [V "res_s"; I 1]; V "v_1113"]; I 10]; V "m_hi"]);
              set_ (V "res_q") (C "_mm_blendv_epi8" [V "res_q"; C "_mm_add_epi32" [V "res_q"; V "v_one"]; V "m_hi"]);
              set_ (V "m_hi")  (C "_mm_cmpgt_epi32" [C "_mm_abs_epi32" [V "res_s"]; V "v_lim"]);
              if1 (C "_mm_movemask_epi8" [V "m_hi"])
                [ set_ (V "res_s") (C "_mm_blendv_epi8" [V "res_s"; C "_mm_srai_epi32" [C "_mm_mullo_epi32" [C "_mm_srai_epi32" [V "res_s"; I 1]; V "v_1113"]; I 10]; V "m_hi"]);
                  set_ (V "res_q") (C "_mm_blendv_epi8" [V "res_q"; C "_mm_add_epi32" [V "res_q"; V "v_one"]; V "m_hi"]) ] ];
          CS_Expr (C "_mm_storeu_si128" [cast (ptr t_m128) (arr (V "acc") "sum"); V "res_s"]);
          CS_Expr (C "_mm_storeu_si128" [cast (ptr t_m128) (arr (V "acc") "q");   V "res_q"]) ]
        [ CS_IfDef "defined(__ARM_NEON)"
            [ decl t_i32x4 "v_zero" (C "vdupq_n_s32" [I 0]);
              decl t_i32x4 "v_cs"   (C "vld1q_s32" [V "cs4"]);
              decl t_u32x4 "m_cs_z" (C "vceqq_s32" [V "v_cs"; V "v_zero"]);
              decl t_i32x4 "v_cq"   (C "vld1q_s32" [V "cq4"]);
              decl t_i32x4 "as"     (C "vld1q_s32" [arr (V "acc") "sum"]);
              decl t_i32x4 "aq"     (C "vld1q_s32" [arr (V "acc") "q"]);
              decl t_u32x4 "m_as_z" (C "vceqq_s32" [V "as"; V "v_zero"]);
              decl t_i32x4 "q_new"  (C "vmaxq_s32" [V "aq"; V "v_cq"]);
              decl t_i32x4 "s_acc"  (C "ptlf_neon_scale_down_binexp" [V "as";   C "vsubq_s32" [V "q_new"; V "aq"]]);
              decl t_i32x4 "s_c"    (C "ptlf_neon_scale_down_binexp" [V "v_cs"; C "vsubq_s32" [V "q_new"; V "v_cq"]]);
              decl t_i32x4 "sum1"   (C "vaddq_s32" [V "s_acc"; V "s_c"]);
              decl t_i32x4 "res_s"  (C "vbslq_s32" [V "m_cs_z"; V "as"; C "vbslq_s32" [V "m_as_z"; V "v_cs"; V "sum1"]]);
              decl t_i32x4 "res_q"  (C "vbslq_s32" [V "m_cs_z"; V "aq"; C "vbslq_s32" [V "m_as_z"; V "v_cq"; V "q_new"]]);
              decl t_i32x4 "v_lim"  (C "vdupq_n_s32" [I 1048576]);
              decl t_i32x4 "v_1113" (C "vdupq_n_s32" [I 1113]);
              decl t_i32x4 "v_one"  (C "vdupq_n_s32" [I 1]);
              decl t_u32x4 "m_hi"   (C "vcgeq_s32" [C "vabsq_s32" [V "res_s"]; V "v_lim"]);
              set_ (V "res_s") (C "vbslq_s32" [V "m_hi"; C "vshrq_n_s32" [C "vmulq_s32" [C "vshrq_n_s32" [V "res_s"; I 1]; V "v_1113"]; I 10]; V "res_s"]);
              set_ (V "res_q") (C "vbslq_s32" [V "m_hi"; C "vaddq_s32" [V "res_q"; V "v_one"]; V "res_q"]);
              set_ (V "m_hi")  (C "vcgeq_s32" [C "vabsq_s32" [V "res_s"]; V "v_lim"]);
              set_ (V "res_s") (C "vbslq_s32" [V "m_hi"; C "vshrq_n_s32" [C "vmulq_s32" [C "vshrq_n_s32" [V "res_s"; I 1]; V "v_1113"]; I 10]; V "res_s"]);
              set_ (V "res_q") (C "vbslq_s32" [V "m_hi"; C "vaddq_s32" [V "res_q"; V "v_one"]; V "res_q"]);
              CS_Expr (C "vst1q_s32" [arr (V "acc") "sum"; V "res_s"]);
              CS_Expr (C "vst1q_s32" [arr (V "acc") "q";   V "res_q"]) ]
            [ for_inc CT_Int "i" (I 0) (I 4)
                [ decl CT_I32 "cs" (idx (V "cs4") (V "i"));
                  if1 (ceq (V "cs") (I 0)) [CS_Continue];
                  decl CT_I32 "cq" (idx (V "cq4") (V "i"));
                  decl CT_I32 "as" (idx (arr (V "acc") "sum") (V "i"));
                  decl CT_I32 "aq" (idx (arr (V "acc") "q")   (V "i"));
                  decl CT_I32 "res_s" (I 0);
                  decl CT_I32 "res_q" (I 0);
                  ife (ceq (V "as") (I 0))
                    [ set_ (V "res_s") (V "cs"); set_ (V "res_q") (V "cq") ]
                    [ decl CT_I32 "q_new" (tern (cge (V "aq") (V "cq")) (V "aq") (V "cq"));
                      set_ (V "res_s") (add (C "ptlf_scale_down_binexp_s32" [V "as"; sub (V "q_new") (V "aq")])
                                            (C "ptlf_scale_down_binexp_s32" [V "cs"; sub (V "q_new") (V "cq")]));
                      set_ (V "res_q") (V "q_new") ];
                  if1 (lor (cge (V "res_s") (I 1048576)) (cle (V "res_s") (I (-1048576))))
                    [ set_ (V "res_s") (shr (mul (shr (V "res_s") (I 1)) (I 1113)) (I 10));
                      CS_Expr (preinc (V "res_q"));
                      if1 (lor (cge (V "res_s") (I 1048576)) (cle (V "res_s") (I (-1048576))))
                        [ set_ (V "res_s") (shr (mul (shr (V "res_s") (I 1)) (I 1113)) (I 10));
                          CS_Expr (preinc (V "res_q")) ] ];
                  set_ (idx (arr (V "acc") "sum") (V "i")) (V "res_s");
                  set_ (idx (arr (V "acc") "q")   (V "i")) (V "res_q") ] ] ] ].

Definition fn_acc4_merge_dots : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_acc4_merge_dots"
    [(ptr t_acc4, "acc"); (cptr CT_I32, "dot4");
     (CT_U16, "ws0"); (CT_U16, "ws1"); (CT_U16, "ws2"); (CT_U16, "ws3");
     (CT_U16, "xs")]
    [ if1 (ceq (V "xs") (I 0)) [retv];
      CS_IfDef "defined(__AVX2__)"
        [ decl t_m128 "v_zero" (C "_mm_setzero_si128" []);
          decl t_m128 "vws"    (C "_mm_set_epi32" [cast CT_I32 (V "ws3"); cast CT_I32 (V "ws2"); cast CT_I32 (V "ws1"); cast CT_I32 (V "ws0")]);
          decl t_m128 "m_wnz"  (C "_mm_cmpgt_epi32" [V "vws"; V "v_zero"]);
          decl t_m128 "vxs"    (C "_mm_set1_epi32" [sub (cast CT_I32 (V "xs")) (V "PTLF_BIAS16")]);
          decl t_m128 "vrs"    (C "_mm_min_epi32" [C "_mm_max_epi32" [C "_mm_add_epi32" [V "vws"; V "vxs"]; C "_mm_set1_epi32" [I 1]]; C "_mm_set1_epi32" [V "PTLF_CODE_MAX16"]]);
          decl t_m128 "v_cq"   (C "_mm_sub_epi32" [C "_mm_srli_epi32" [V "vrs"; I 8]; C "_mm_set1_epi32" [div_ (V "PTLF_BIAS16") (V "PTLF_RUNGS16")]]);
          decl t_m128 "vk"     (C "_mm_and_si128" [V "vrs"; C "_mm_set1_epi32" [I 255]]);
          decl t_m128 "vt1"    (C "_mm_add_epi32" [C "_mm_srai_epi32" [C "_mm_mullo_epi32" [V "vk"; C "_mm_set1_epi32" [I 87]]; I 8]; C "_mm_set1_epi32" [I 388]]);
          decl t_m128 "vt2"    (C "_mm_add_epi32" [C "_mm_srai_epi32" [C "_mm_mullo_epi32" [V "vt1"; V "vk"]; I 8]; C "_mm_set1_epi32" [I 1244]]);
          decl t_m128 "vm"     (C "_mm_add_epi32" [C "_mm_set1_epi32" [I 2048];
                                  C "_mm_srai_epi32" [C "_mm_add_epi32" [C "_mm_mullo_epi32" [V "vt2"; V "vk"]; C "_mm_set1_epi32" [I 128]]; I 8]]);
          decl t_m128 "vd"     (C "_mm_loadu_si128" [cast (cptr t_m128) (V "dot4")]);
          decl t_m128 "v_cs"   (C "_mm_and_si128" [V "m_wnz"; C "_mm_srai_epi32" [C "_mm_mullo_epi32" [V "vd"; V "vm"]; I 13]]);
          CS_DeclArr false false CT_I32 "cs4" [4%nat] None;
          CS_DeclArr false false CT_I32 "cq4" [4%nat] None;
          CS_Expr (C "_mm_storeu_si128" [cast (ptr t_m128) (V "cs4"); V "v_cs"]);
          CS_Expr (C "_mm_storeu_si128" [cast (ptr t_m128) (V "cq4"); V "v_cq"]);
          CS_Expr (C "ptlf_acc4_merge_cs_cq" [V "acc"; V "cs4"; V "cq4"]) ]
        [ CS_IfDef "defined(__ARM_NEON)"
            [ CS_DeclArr false false CT_I32 "wsa" [4%nat] (Some [cast CT_I32 (V "ws0"); cast CT_I32 (V "ws1"); cast CT_I32 (V "ws2"); cast CT_I32 (V "ws3")]);
              decl t_i32x4 "vws"   (C "vld1q_s32" [V "wsa"]);
              decl t_u32x4 "m_wnz" (C "vcgtq_s32" [V "vws"; C "vdupq_n_s32" [I 0]]);
              decl t_i32x4 "vxs"   (C "vdupq_n_s32" [sub (cast CT_I32 (V "xs")) (V "PTLF_BIAS16")]);
              decl t_i32x4 "vrs"   (C "vminq_s32" [C "vmaxq_s32" [C "vaddq_s32" [V "vws"; V "vxs"]; C "vdupq_n_s32" [I 1]]; C "vdupq_n_s32" [V "PTLF_CODE_MAX16"]]);
              decl t_i32x4 "v_cq"  (C "vsubq_s32" [C "vshrq_n_s32" [V "vrs"; I 8]; C "vdupq_n_s32" [div_ (V "PTLF_BIAS16") (V "PTLF_RUNGS16")]]);
              decl t_i32x4 "vk"    (C "vandq_s32" [V "vrs"; C "vdupq_n_s32" [I 255]]);
              decl t_i32x4 "vt1"   (C "vaddq_s32" [C "vshrq_n_s32" [C "vmulq_s32" [V "vk"; C "vdupq_n_s32" [I 87]]; I 8]; C "vdupq_n_s32" [I 388]]);
              decl t_i32x4 "vt2"   (C "vaddq_s32" [C "vshrq_n_s32" [C "vmulq_s32" [V "vt1"; V "vk"]; I 8]; C "vdupq_n_s32" [I 1244]]);
              decl t_i32x4 "vm"    (C "vaddq_s32" [C "vdupq_n_s32" [I 2048];
                                     C "vshrq_n_s32" [C "vaddq_s32" [C "vmulq_s32" [V "vt2"; V "vk"]; C "vdupq_n_s32" [I 128]]; I 8]]);
              decl t_i32x4 "vd"    (C "vld1q_s32" [V "dot4"]);
              decl t_i32x4 "v_cs"  (C "vbslq_s32" [V "m_wnz"; C "vshrq_n_s32" [C "vmulq_s32" [V "vd"; V "vm"]; I 13]; C "vdupq_n_s32" [I 0]]);
              CS_DeclArr false false CT_I32 "cs4" [4%nat] None;
              CS_DeclArr false false CT_I32 "cq4" [4%nat] None;
              CS_Expr (C "vst1q_s32" [V "cs4"; V "v_cs"]);
              CS_Expr (C "vst1q_s32" [V "cq4"; V "v_cq"]);
              CS_Expr (C "ptlf_acc4_merge_cs_cq" [V "acc"; V "cs4"; V "cq4"]) ]
            [ CS_DeclArr false false CT_U16 "wsa" [4%nat] (Some [V "ws0"; V "ws1"; V "ws2"; V "ws3"]);
              CS_DeclArr false false CT_I32 "cs4" [4%nat] None;
              CS_DeclArr false false CT_I32 "cq4" [4%nat] None;
              decl CT_I32 "xs_b" (sub (cast CT_I32 (V "xs")) (V "PTLF_BIAS16"));
              for_inc CT_Int "i" (I 0) (I 4)
                [ ife (lor (ceq (idx (V "wsa") (V "i")) (I 0)) (ceq (idx (V "dot4") (V "i")) (I 0)))
                    [ set_ (idx (V "cs4") (V "i")) (I 0); set_ (idx (V "cq4") (V "i")) (I 0) ]
                    [ decl CT_I32 "rs_raw" (add (cast CT_I32 (idx (V "wsa") (V "i"))) (V "xs_b"));
                      decl CT_I32 "rs" (tern (clt (V "rs_raw") (I 1)) (I 1) (tern (cgt (V "rs_raw") (V "PTLF_CODE_MAX16")) (V "PTLF_CODE_MAX16") (V "rs_raw")));
                      set_ (idx (V "cq4") (V "i")) (sub (shr (V "rs") (I 8)) (div_ (V "PTLF_BIAS16") (V "PTLF_RUNGS16")));
                      set_ (idx (V "cs4") (V "i")) (shr (mul (idx (V "dot4") (V "i")) (C "ptlf_mant_poly3_s32" [band (V "rs") (I 255)])) (I 13)) ] ];
              CS_Expr (C "ptlf_acc4_merge_cs_cq" [V "acc"; V "cs4"; V "cq4"]) ] ] ].

Definition fn_acc4_finish : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_acc4_finish"
    [(ptr CT_U16, "out4"); (cptr t_acc4, "acc")]
    [ for_inc CT_Int "i" (I 0) (I 4)
        [ decl t_acc "a" (CE_InitList [idx (arr (V "acc") "sum") (V "i"); idx (arr (V "acc") "q") (V "i")]);
          set_ (idx (V "out4") (V "i")) (C "ptlf_acc_finish" [V "a"]) ] ].

(* Vectorized 5-stage radix-2 integer FWHT32 (proved in fwht32_stage5_equiv, fwht32_i32_no_overflow) *)
Definition fwht_avx2_stage3 (r : string) : list cstmt :=
  [ decl CT_Vec256 (r ++ "_sw") (C "_mm256_permute2x128_si256" [V r; V r; I 1]);
    set_ (V r) (C "_mm256_blend_epi32" [C "_mm256_add_epi32" [V r; V (r ++ "_sw")];
                                        C "_mm256_sub_epi32" [V (r ++ "_sw"); V r]; I 240]) ].

Definition fwht_avx2_stage4 (r : string) : list cstmt :=
  [ decl CT_Vec256 (r ++ "_s4") (C "_mm256_shuffle_epi32" [V r; I 78]);
    set_ (V r) (C "_mm256_blend_epi32" [C "_mm256_add_epi32" [V r; V (r ++ "_s4")];
                                        C "_mm256_sub_epi32" [V (r ++ "_s4"); V r]; I 204]) ].

Definition fwht_avx2_stage5 (r : string) : list cstmt :=
  [ decl CT_Vec256 (r ++ "_s5") (C "_mm256_shuffle_epi32" [V r; I 177]);
    set_ (V r) (C "_mm256_blend_epi32" [C "_mm256_add_epi32" [V r; V (r ++ "_s5")];
                                        C "_mm256_sub_epi32" [V (r ++ "_s5"); V r]; I 170]) ].

Definition fn_fwht32_i32_simd : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_fwht32_i32_simd"
    [(ptr CT_I32, "v")]
    [ CS_IfDef "defined(__AVX2__)"
        ([ decl CT_Vec256 "r0" (C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (V "v")]);
           decl CT_Vec256 "r1" (C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (add (V "v") (I 8))]);
           decl CT_Vec256 "r2" (C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (add (V "v") (I 16))]);
           decl CT_Vec256 "r3" (C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (add (V "v") (I 24))]);
           decl CT_Vec256 "t0" (C "_mm256_add_epi32" [V "r0"; V "r2"]);
           decl CT_Vec256 "t2" (C "_mm256_sub_epi32" [V "r0"; V "r2"]);
           decl CT_Vec256 "t1" (C "_mm256_add_epi32" [V "r1"; V "r3"]);
           decl CT_Vec256 "t3" (C "_mm256_sub_epi32" [V "r1"; V "r3"]);
           set_ (V "r0") (C "_mm256_add_epi32" [V "t0"; V "t1"]);
           set_ (V "r1") (C "_mm256_sub_epi32" [V "t0"; V "t1"]);
           set_ (V "r2") (C "_mm256_add_epi32" [V "t2"; V "t3"]);
           set_ (V "r3") (C "_mm256_sub_epi32" [V "t2"; V "t3"]) ]
         ++ fwht_avx2_stage3 "r0" ++ fwht_avx2_stage3 "r1" ++ fwht_avx2_stage3 "r2" ++ fwht_avx2_stage3 "r3"
         ++ fwht_avx2_stage4 "r0" ++ fwht_avx2_stage4 "r1" ++ fwht_avx2_stage4 "r2" ++ fwht_avx2_stage4 "r3"
         ++ fwht_avx2_stage5 "r0" ++ fwht_avx2_stage5 "r1" ++ fwht_avx2_stage5 "r2" ++ fwht_avx2_stage5 "r3"
         ++ [ CS_Expr (C "_mm256_storeu_si256" [cast (ptr CT_Vec256) (V "v"); V "r0"]);
              CS_Expr (C "_mm256_storeu_si256" [cast (ptr CT_Vec256) (add (V "v") (I 8));  V "r1"]);
              CS_Expr (C "_mm256_storeu_si256" [cast (ptr CT_Vec256) (add (V "v") (I 16)); V "r2"]);
              CS_Expr (C "_mm256_storeu_si256" [cast (ptr CT_Vec256) (add (V "v") (I 24)); V "r3"]) ])
        [ for_inc CT_Int "i" (I 0) (I 16)
            [ decl CT_I32 "a" (idx (V "v") (V "i")); decl CT_I32 "b" (idx (V "v") (add (V "i") (I 16)));
              set_ (idx (V "v") (V "i")) (add (V "a") (V "b")); set_ (idx (V "v") (add (V "i") (I 16))) (sub (V "a") (V "b")) ];
          CS_For (decl CT_Int "b" (I 0)) (clt (V "b") (I 32)) (addeq (V "b") (I 16))
            [ for_inc CT_Int "i" (I 0) (I 8)
                [ decl CT_I32 "a" (idx (V "v") (add (V "b") (V "i"))); decl CT_I32 "c" (idx (V "v") (add (add (V "b") (V "i")) (I 8)));
                  set_ (idx (V "v") (add (V "b") (V "i"))) (add (V "a") (V "c")); set_ (idx (V "v") (add (add (V "b") (V "i")) (I 8))) (sub (V "a") (V "c")) ] ];
          CS_For (decl CT_Int "b" (I 0)) (clt (V "b") (I 32)) (addeq (V "b") (I 8))
            [ for_inc CT_Int "i" (I 0) (I 4)
                [ decl CT_I32 "a" (idx (V "v") (add (V "b") (V "i"))); decl CT_I32 "c" (idx (V "v") (add (add (V "b") (V "i")) (I 4)));
                  set_ (idx (V "v") (add (V "b") (V "i"))) (add (V "a") (V "c")); set_ (idx (V "v") (add (add (V "b") (V "i")) (I 4))) (sub (V "a") (V "c")) ] ];
          CS_For (decl CT_Int "b" (I 0)) (clt (V "b") (I 32)) (addeq (V "b") (I 4))
            [ for_inc CT_Int "i" (I 0) (I 2)
                [ decl CT_I32 "a" (idx (V "v") (add (V "b") (V "i"))); decl CT_I32 "c" (idx (V "v") (add (add (V "b") (V "i")) (I 2)));
                  set_ (idx (V "v") (add (V "b") (V "i"))) (add (V "a") (V "c")); set_ (idx (V "v") (add (add (V "b") (V "i")) (I 2))) (sub (V "a") (V "c")) ] ];
          CS_For (decl CT_Int "b" (I 0)) (clt (V "b") (I 32)) (addeq (V "b") (I 2))
            [ decl CT_I32 "a" (idx (V "v") (V "b")); decl CT_I32 "c" (idx (V "v") (add (V "b") (I 1)));
              set_ (idx (V "v") (V "b")) (add (V "a") (V "c")); set_ (idx (V "v") (add (V "b") (I 1))) (sub (V "a") (V "c")) ] ] ].

(* Vectorized fixed-point p16_pad_rot32: factors q_max, converts to int32 via
   mant_poly3 + scale_down_binexp, runs 5-stage SIMD FWHT32, encodes at q_max - 3 *)
Definition fn_pad_rot32_simd : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_pad_rot32_simd"
    [(ptr CT_U16, "rot32"); (cptr CT_U16, "src"); (CT_Size, "len")]
    [ if1 (ceq (V "len") (I 0))
        [ CS_Expr (C "memset" [V "rot32"; I 0; mul (I 32) (CE_Sizeof CT_U16)]);
          retv ];
      CS_DeclArr false false CT_U16 "tmp" [32%nat] None;
      ife (ceq (V "len") (I 32))
        [ for_inc CT_Size "i" (I 0) (I 32)
            [ decl CT_U16 "c" (idx (V "src") (V "i"));
              set_ (idx (V "tmp") (V "i"))
                   (tern (band (shr (V "PTLF_HAD32_SIGN_MASK") (V "i")) (U 1)) (C "p16_neg" [V "c"]) (V "c")) ] ]
        [ decl CT_Size "period" (mul (I 2) (V "len"));
          for_inc CT_Size "i" (I 0) (I 32)
            [ decl CT_Size "m"  (CE_Bin CB_Mod (V "i") (V "period"));
              decl CT_Size "si" (tern (clt (V "m") (V "len")) (V "m") (sub (sub (V "period") (I 1)) (V "m")));
              decl CT_U16 "c" (idx (V "src") (V "si"));
              set_ (idx (V "tmp") (V "i"))
                   (tern (band (shr (V "PTLF_HAD32_SIGN_MASK") (V "i")) (U 1)) (C "p16_neg" [V "c"]) (V "c")) ] ];
      decl CT_U16 "r_max" (C "ptlf_p16_max_r_vec_simd" [V "tmp"; I 32]);
      if1 (ceq (V "r_max") (I 0))
        [ CS_Expr (C "memset" [V "rot32"; I 0; mul (I 32) (CE_Sizeof CT_U16)]);
          retv ];
      cdecl_ CT_I32 "q_max_u" (cast CT_I32 (shr (V "r_max") (I 8)));
      cdecl_ CT_I32 "q_max"   (sub (V "q_max_u") (div_ (V "PTLF_BIAS16") (V "PTLF_RUNGS16")));
      CS_DeclArr false false CT_I32 "fx" [32%nat] None;
      CS_IfDef "defined(__AVX2__)"
        [ decl t_m128 "v_qmax" (C "_mm_set1_epi32" [V "q_max_u"]);
          decl t_m128 "v_rmask" (C "_mm_set1_epi32" [V "PTLF_CODE_MAX16"]);
          decl t_m128 "v_smask" (C "_mm_set1_epi32" [V "PTLF_SIGN16"]);
          decl t_m128 "v_zero"  (C "_mm_setzero_si128" []);
          CS_For (decl CT_Size "i" (I 0)) (clt (V "i") (I 32)) (addeq (V "i") (I 4))
            [ decl t_m128 "vc"  (C "_mm_cvtepu16_epi32" [C "_mm_loadl_epi64" [cast (cptr t_m128) (add (V "tmp") (V "i"))]]);
              decl t_m128 "vr"  (C "_mm_and_si128" [V "vc"; V "v_rmask"]);
              decl t_m128 "mnz" (C "_mm_cmpgt_epi32" [V "vr"; V "v_zero"]);
              decl t_m128 "vd"  (C "_mm_sub_epi32" [V "v_qmax"; C "_mm_srli_epi32" [V "vr"; I 8]]);
              decl t_m128 "vk"  (C "_mm_and_si128" [V "vr"; C "_mm_set1_epi32" [I 255]]);
              decl t_m128 "vt1" (C "_mm_add_epi32" [C "_mm_srai_epi32" [C "_mm_mullo_epi32" [V "vk"; C "_mm_set1_epi32" [I 87]]; I 8]; C "_mm_set1_epi32" [I 388]]);
              decl t_m128 "vt2" (C "_mm_add_epi32" [C "_mm_srai_epi32" [C "_mm_mullo_epi32" [V "vt1"; V "vk"]; I 8]; C "_mm_set1_epi32" [I 1244]]);
              decl t_m128 "vm"  (C "_mm_add_epi32" [C "_mm_set1_epi32" [I 2048];
                                   C "_mm_srai_epi32" [C "_mm_add_epi32" [C "_mm_mullo_epi32" [V "vt2"; V "vk"]; C "_mm_set1_epi32" [I 128]]; I 8]]);
              decl t_m128 "vsc" (C "_mm_and_si128" [V "mnz"; C "ptlf_sse_scale_down_binexp" [V "vm"; V "vd"]]);
              decl t_m128 "mneg" (C "_mm_cmpeq_epi32" [C "_mm_and_si128" [V "vc"; V "v_smask"]; V "v_smask"]);
              decl t_m128 "vout" (C "_mm_blendv_epi8" [V "vsc"; C "_mm_sub_epi32" [V "v_zero"; V "vsc"]; V "mneg"]);
              CS_Expr (C "_mm_storeu_si128" [cast (ptr t_m128) (add (V "fx") (V "i")); V "vout"]) ] ]
        [ for_inc CT_Size "i" (I 0) (I 32)
            [ decl CT_U16 "c" (idx (V "tmp") (V "i"));
              decl CT_U16 "r" (cast CT_U16 (band (V "c") (V "PTLF_CODE_MAX16")));
              ife (ceq (V "r") (I 0))
                [ set_ (idx (V "fx") (V "i")) (I 0) ]
                [ decl CT_I32 "d" (sub (V "q_max_u") (cast CT_I32 (shr (V "r") (I 8))));
                  decl CT_I32 "v" (C "ptlf_scale_down_binexp_s32" [C "ptlf_mant_poly3_s32" [band (V "r") (I 255)]; V "d"]);
                  set_ (idx (V "fx") (V "i")) (tern (band (V "c") (V "PTLF_SIGN16")) (neg (V "v")) (V "v")) ] ] ];
      CS_Expr (C "ptlf_fwht32_i32_simd" [V "fx"]);
      decl CT_I32 "q_out" (sub (V "q_max") (I 3));
      decl CT_U16 "scale" (tern (land (cgt (V "len") (I 0)) (clt (V "len") (I 32)))
                            (C "p16_sqrt" [C "p16_div" [C "p16_of_pos_int" [cast CT_I32 (V "len")]; C "p16_of_pos_int" [I 32]]])
                            (V "PTLF_ONE16"));
      for_inc CT_Size "i" (I 0) (I 32)
        [ decl CT_I32 "v" (idx (V "fx") (V "i"));
          ife (ceq (V "v") (I 0))
            [ set_ (idx (V "rot32") (V "i")) (I 0) ]
            [ decl CT_Int "is_neg" (clt (V "v") (I 0));
              decl CT_I32 "mag" (tern (V "is_neg") (neg (V "v")) (V "v"));
              decl CT_U16 "code" (C "p16_encode_mant" [V "is_neg"; V "q_out"; shl (V "mag") (I 11)]);
              set_ (idx (V "rot32") (V "i")) (tern (cne (V "scale") (V "PTLF_ONE16")) (C "p16_mul" [V "code"; V "scale"]) (V "code")) ] ] ].

(* --------------------------------------------------------------------- *)
(* 6c. 8-Wide AVX2 (__m256i) Register-Resident Accumulator (acc_merge_x8)*)
(*     & Fused FWHT32 int32 -> u8 / i8+qsum Quantizers                   *)
(* --------------------------------------------------------------------- *)

Definition td_ptlf_acc8_t : cdecl :=
  CD_TypedefStruct "ptlf_acc8_t"
    [ CF_Field CT_I32 "sum" (Some 8%nat);
      CF_Field CT_I32 "q"   (Some 8%nat) ].

Definition fn_acc8_init : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_acc8_init"
    [(ptr t_acc8, "a")]
    [ for_inc CT_Int "i" (I 0) (I 8)
        [ set_ (idx (arr (V "a") "sum") (V "i")) (I 0);
          set_ (idx (arr (V "a") "q")   (V "i")) (I 0) ] ].

Definition fn_avx2_scale_down_binexp : cdecl :=
  CD_StaticInlineFn CT_Vec256 "ptlf_avx2_scale_down_binexp"
    [(CT_Vec256, "s"); (CT_Vec256, "d")]
    [ decl CT_Vec256 "m_zero" (C "_mm256_cmpgt_epi32" [V "d"; C "_mm256_set1_epi32" [I 13]]);
      set_ (V "s") (C "_mm256_andnot_si256" [V "m_zero"; V "s"]);
      decl CT_Vec256 "m0" (C "_mm256_cmpeq_epi32" [C "_mm256_and_si256" [V "d"; C "_mm256_set1_epi32" [I 1]]; C "_mm256_set1_epi32" [I 1]]);
      set_ (V "s") (C "_mm256_blendv_epi8" [V "s"; C "_mm256_srai_epi32" [C "_mm256_mullo_epi32" [V "s"; C "_mm256_set1_epi32" [I 1113]]; I 11]; V "m0"]);
      decl CT_Vec256 "m1" (C "_mm256_cmpeq_epi32" [C "_mm256_and_si256" [V "d"; C "_mm256_set1_epi32" [I 2]]; C "_mm256_set1_epi32" [I 2]]);
      set_ (V "s") (C "_mm256_blendv_epi8" [V "s"; C "_mm256_srai_epi32" [C "_mm256_mullo_epi32" [V "s"; C "_mm256_set1_epi32" [I 605]];  I 11]; V "m1"]);
      decl CT_Vec256 "m2" (C "_mm256_cmpeq_epi32" [C "_mm256_and_si256" [V "d"; C "_mm256_set1_epi32" [I 4]]; C "_mm256_set1_epi32" [I 4]]);
      set_ (V "s") (C "_mm256_blendv_epi8" [V "s"; C "_mm256_srai_epi32" [C "_mm256_mullo_epi32" [V "s"; C "_mm256_set1_epi32" [I 179]];  I 11]; V "m2"]);
      decl CT_Vec256 "m3" (C "_mm256_cmpeq_epi32" [C "_mm256_and_si256" [V "d"; C "_mm256_set1_epi32" [I 8]]; C "_mm256_set1_epi32" [I 8]]);
      set_ (V "s") (C "_mm256_blendv_epi8" [V "s"; C "_mm256_srai_epi32" [C "_mm256_mullo_epi32" [V "s"; C "_mm256_set1_epi32" [I 16]];   I 11]; V "m3"]);
      ret (V "s") ].

Definition fn_acc8_merge_dots : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_acc8_merge_dots"
    [(ptr t_acc8, "acc"); (cptr CT_I32, "dot8");
     (CT_U16, "ws0"); (CT_U16, "ws1"); (CT_U16, "ws2"); (CT_U16, "ws3");
     (CT_U16, "ws4"); (CT_U16, "ws5"); (CT_U16, "ws6"); (CT_U16, "ws7");
     (CT_U16, "xs")]
    [ if1 (ceq (V "xs") (I 0)) [retv];
      CS_IfDef "defined(__AVX2__)"
        [ decl CT_Vec256 "v_zero" (C "_mm256_setzero_si256" []);
          decl CT_Vec256 "vws"    (C "_mm256_set_epi32"
                                    [cast CT_I32 (V "ws7"); cast CT_I32 (V "ws6"); cast CT_I32 (V "ws5"); cast CT_I32 (V "ws4");
                                     cast CT_I32 (V "ws3"); cast CT_I32 (V "ws2"); cast CT_I32 (V "ws1"); cast CT_I32 (V "ws0")]);
          decl CT_Vec256 "m_wnz"  (C "_mm256_cmpgt_epi32" [V "vws"; V "v_zero"]);
          decl CT_Vec256 "vxs"    (C "_mm256_set1_epi32" [sub (cast CT_I32 (V "xs")) (V "PTLF_BIAS16")]);
          decl CT_Vec256 "vrs"    (C "_mm256_min_epi32" [C "_mm256_max_epi32" [C "_mm256_add_epi32" [V "vws"; V "vxs"]; C "_mm256_set1_epi32" [I 1]]; C "_mm256_set1_epi32" [V "PTLF_CODE_MAX16"]]);
          decl CT_Vec256 "v_cq"   (C "_mm256_sub_epi32" [C "_mm256_srli_epi32" [V "vrs"; I 8]; C "_mm256_set1_epi32" [div_ (V "PTLF_BIAS16") (V "PTLF_RUNGS16")]]);
          decl CT_Vec256 "vk"     (C "_mm256_and_si256" [V "vrs"; C "_mm256_set1_epi32" [I 255]]);
          decl CT_Vec256 "vt1"    (C "_mm256_add_epi32" [C "_mm256_srai_epi32" [C "_mm256_mullo_epi32" [V "vk"; C "_mm256_set1_epi32" [I 87]]; I 8]; C "_mm256_set1_epi32" [I 388]]);
          decl CT_Vec256 "vt2"    (C "_mm256_add_epi32" [C "_mm256_srai_epi32" [C "_mm256_mullo_epi32" [V "vt1"; V "vk"]; I 8]; C "_mm256_set1_epi32" [I 1244]]);
          decl CT_Vec256 "vm"     (C "_mm256_add_epi32" [C "_mm256_set1_epi32" [I 2048];
                                     C "_mm256_srai_epi32" [C "_mm256_add_epi32" [C "_mm256_mullo_epi32" [V "vt2"; V "vk"]; C "_mm256_set1_epi32" [I 128]]; I 8]]);
          decl CT_Vec256 "vd"     (C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (V "dot8")]);
          decl CT_Vec256 "v_cs"   (C "_mm256_and_si256" [V "m_wnz"; C "_mm256_srai_epi32" [C "_mm256_mullo_epi32" [V "vd"; V "vm"]; I 13]]);
          decl CT_Vec256 "m_cs_z" (C "_mm256_cmpeq_epi32" [V "v_cs"; V "v_zero"]);
          if1 (ceq (C "_mm256_movemask_epi8" [V "m_cs_z"]) (I (-1))) [retv];
          decl CT_Vec256 "as"     (C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (arr (V "acc") "sum")]);
          decl CT_Vec256 "aq"     (C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (arr (V "acc") "q")]);
          decl CT_Vec256 "m_as_z" (C "_mm256_cmpeq_epi32" [V "as"; V "v_zero"]);
          decl CT_Vec256 "q_new"  (C "_mm256_max_epi32" [V "aq"; V "v_cq"]);
          decl CT_Vec256 "s_acc"  (C "ptlf_avx2_scale_down_binexp" [V "as";   C "_mm256_sub_epi32" [V "q_new"; V "aq"]]);
          decl CT_Vec256 "s_c"    (C "ptlf_avx2_scale_down_binexp" [V "v_cs"; C "_mm256_sub_epi32" [V "q_new"; V "v_cq"]]);
          decl CT_Vec256 "sum1"   (C "_mm256_add_epi32" [V "s_acc"; V "s_c"]);
          decl CT_Vec256 "res_s"  (C "_mm256_blendv_epi8" [C "_mm256_blendv_epi8" [V "sum1"; V "v_cs"; V "m_as_z"]; V "as"; V "m_cs_z"]);
          decl CT_Vec256 "res_q"  (C "_mm256_blendv_epi8" [C "_mm256_blendv_epi8" [V "q_new"; V "v_cq"; V "m_as_z"]; V "aq"; V "m_cs_z"]);
          decl CT_Vec256 "v_lim"  (C "_mm256_set1_epi32" [I 1048575]);
          decl CT_Vec256 "m_hi"   (C "_mm256_cmpgt_epi32" [C "_mm256_abs_epi32" [V "res_s"]; V "v_lim"]);
          if1 (C "_mm256_movemask_epi8" [V "m_hi"])
            [ decl CT_Vec256 "v_1113" (C "_mm256_set1_epi32" [I 1113]);
              decl CT_Vec256 "v_one"  (C "_mm256_set1_epi32" [I 1]);
              set_ (V "res_s") (C "_mm256_blendv_epi8" [V "res_s"; C "_mm256_srai_epi32" [C "_mm256_mullo_epi32" [C "_mm256_srai_epi32" [V "res_s"; I 1]; V "v_1113"]; I 10]; V "m_hi"]);
              set_ (V "res_q") (C "_mm256_blendv_epi8" [V "res_q"; C "_mm256_add_epi32" [V "res_q"; V "v_one"]; V "m_hi"]);
              set_ (V "m_hi")  (C "_mm256_cmpgt_epi32" [C "_mm256_abs_epi32" [V "res_s"]; V "v_lim"]);
              if1 (C "_mm256_movemask_epi8" [V "m_hi"])
                [ set_ (V "res_s") (C "_mm256_blendv_epi8" [V "res_s"; C "_mm256_srai_epi32" [C "_mm256_mullo_epi32" [C "_mm256_srai_epi32" [V "res_s"; I 1]; V "v_1113"]; I 10]; V "m_hi"]);
                  set_ (V "res_q") (C "_mm256_blendv_epi8" [V "res_q"; C "_mm256_add_epi32" [V "res_q"; V "v_one"]; V "m_hi"]) ] ];
          CS_Expr (C "_mm256_storeu_si256" [cast (ptr CT_Vec256) (arr (V "acc") "sum"); V "res_s"]);
          CS_Expr (C "_mm256_storeu_si256" [cast (ptr CT_Vec256) (arr (V "acc") "q");   V "res_q"]) ]
        [ decl t_acc4 "lo" (CE_InitList [CE_InitList [idx (arr (V "acc") "sum") (I 0); idx (arr (V "acc") "sum") (I 1); idx (arr (V "acc") "sum") (I 2); idx (arr (V "acc") "sum") (I 3)];
                                         CE_InitList [idx (arr (V "acc") "q")   (I 0); idx (arr (V "acc") "q")   (I 1); idx (arr (V "acc") "q")   (I 2); idx (arr (V "acc") "q")   (I 3)]]);
          decl t_acc4 "hi" (CE_InitList [CE_InitList [idx (arr (V "acc") "sum") (I 4); idx (arr (V "acc") "sum") (I 5); idx (arr (V "acc") "sum") (I 6); idx (arr (V "acc") "sum") (I 7)];
                                         CE_InitList [idx (arr (V "acc") "q")   (I 4); idx (arr (V "acc") "q")   (I 5); idx (arr (V "acc") "q")   (I 6); idx (arr (V "acc") "q")   (I 7)]]);
          CS_Expr (C "ptlf_acc4_merge_dots" [addr (V "lo"); V "dot8"; V "ws0"; V "ws1"; V "ws2"; V "ws3"; V "xs"]);
          CS_Expr (C "ptlf_acc4_merge_dots" [addr (V "hi"); add (V "dot8") (I 4); V "ws4"; V "ws5"; V "ws6"; V "ws7"; V "xs"]);
          for_inc CT_Int "i" (I 0) (I 4)
            [ set_ (idx (arr (V "acc") "sum") (V "i")) (idx (fld (V "lo") "sum") (V "i"));
              set_ (idx (arr (V "acc") "q")   (V "i")) (idx (fld (V "lo") "q")   (V "i"));
              set_ (idx (arr (V "acc") "sum") (add (V "i") (I 4))) (idx (fld (V "hi") "sum") (V "i"));
              set_ (idx (arr (V "acc") "q")   (add (V "i") (I 4))) (idx (fld (V "hi") "q")   (V "i")) ] ] ].

Definition fn_acc8_finish : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_acc8_finish"
    [(ptr CT_U16, "out8"); (cptr t_acc8, "acc")]
    [ for_inc CT_Int "i" (I 0) (I 8)
        [ decl t_acc "a" (CE_InitList [idx (arr (V "acc") "sum") (V "i"); idx (arr (V "acc") "q") (V "i")]);
          set_ (idx (V "out8") (V "i")) (C "ptlf_acc_finish" [V "a"]) ] ].

(* Fused FWHT32 int32 -> direct signed int8 + block scale + qsum (proved in rot32_i32_quant_no_overflow):
   eliminates 32x scalar p16_encode_mant and 32x scalar lut[qp[i]] round-trip. *)
Definition fn_rot32_to_i8_qsum_simd : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_rot32_to_i8_qsum_simd"
    [(ptr CT_I8, "dst_i8"); (ptr CT_U8, "dst_u8"); (ptr CT_U16, "out_sc"); (ptr CT_I16, "out_qsum");
     (cptr CT_U16, "src"); (CT_Size, "len")]
    [ if1 (ceq (V "len") (I 0))
        [ if1 (V "dst_i8") [CS_Expr (C "memset" [V "dst_i8"; I 0; I 32])];
          if1 (V "dst_u8") [CS_Expr (C "memset" [V "dst_u8"; I 128; I 32])];
          set_ (deref (V "out_sc")) (I 0);
          if1 (V "out_qsum") [set_ (deref (V "out_qsum")) (I 0)];
          retv ];
      CS_DeclArr false false CT_U16 "tmp" [32%nat] None;
      ife (ceq (V "len") (I 32))
        [ for_inc CT_Size "i" (I 0) (I 32)
            [ decl CT_U16 "c" (idx (V "src") (V "i"));
              set_ (idx (V "tmp") (V "i"))
                   (tern (band (shr (V "PTLF_HAD32_SIGN_MASK") (V "i")) (U 1)) (C "p16_neg" [V "c"]) (V "c")) ] ]
        [ decl CT_Size "period" (mul (I 2) (V "len"));
          for_inc CT_Size "i" (I 0) (I 32)
            [ decl CT_Size "m"  (CE_Bin CB_Mod (V "i") (V "period"));
              decl CT_Size "si" (tern (clt (V "m") (V "len")) (V "m") (sub (sub (V "period") (I 1)) (V "m")));
              decl CT_U16 "c" (idx (V "src") (V "si"));
              set_ (idx (V "tmp") (V "i"))
                   (tern (band (shr (V "PTLF_HAD32_SIGN_MASK") (V "i")) (U 1)) (C "p16_neg" [V "c"]) (V "c")) ] ];
      decl CT_U16 "r_max" (C "ptlf_p16_max_r_vec_simd" [V "tmp"; I 32]);
      if1 (ceq (V "r_max") (I 0))
        [ if1 (V "dst_i8") [CS_Expr (C "memset" [V "dst_i8"; I 0; I 32])];
          if1 (V "dst_u8") [CS_Expr (C "memset" [V "dst_u8"; I 128; I 32])];
          set_ (deref (V "out_sc")) (I 0);
          if1 (V "out_qsum") [set_ (deref (V "out_qsum")) (I 0)];
          retv ];
      cdecl_ CT_I32 "q_max_u" (cast CT_I32 (shr (V "r_max") (I 8)));
      cdecl_ CT_I32 "q_max"   (sub (V "q_max_u") (div_ (V "PTLF_BIAS16") (V "PTLF_RUNGS16")));
      CS_DeclArr false false CT_I32 "fx" [32%nat] None;
      CS_IfDef "defined(__AVX2__)"
        [ decl t_m128 "v_qmax"  (C "_mm_set1_epi32" [V "q_max_u"]);
          decl t_m128 "v_rmask" (C "_mm_set1_epi32" [V "PTLF_CODE_MAX16"]);
          decl t_m128 "v_smask" (C "_mm_set1_epi32" [V "PTLF_SIGN16"]);
          decl t_m128 "v_zero"  (C "_mm_setzero_si128" []);
          CS_For (decl CT_Size "i" (I 0)) (clt (V "i") (I 32)) (addeq (V "i") (I 4))
            [ decl t_m128 "vc"   (C "_mm_cvtepu16_epi32" [C "_mm_loadl_epi64" [cast (cptr t_m128) (add (V "tmp") (V "i"))]]);
              decl t_m128 "vr"   (C "_mm_and_si128" [V "vc"; V "v_rmask"]);
              decl t_m128 "mnz"  (C "_mm_cmpgt_epi32" [V "vr"; V "v_zero"]);
              decl t_m128 "vd"   (C "_mm_sub_epi32" [V "v_qmax"; C "_mm_srli_epi32" [V "vr"; I 8]]);
              decl t_m128 "vk"   (C "_mm_and_si128" [V "vr"; C "_mm_set1_epi32" [I 255]]);
              decl t_m128 "vt1"  (C "_mm_add_epi32" [C "_mm_srai_epi32" [C "_mm_mullo_epi32" [V "vk"; C "_mm_set1_epi32" [I 87]]; I 8]; C "_mm_set1_epi32" [I 388]]);
              decl t_m128 "vt2"  (C "_mm_add_epi32" [C "_mm_srai_epi32" [C "_mm_mullo_epi32" [V "vt1"; V "vk"]; I 8]; C "_mm_set1_epi32" [I 1244]]);
              decl t_m128 "vm"   (C "_mm_add_epi32" [C "_mm_set1_epi32" [I 2048];
                                    C "_mm_srai_epi32" [C "_mm_add_epi32" [C "_mm_mullo_epi32" [V "vt2"; V "vk"]; C "_mm_set1_epi32" [I 128]]; I 8]]);
              decl t_m128 "vsc"  (C "_mm_and_si128" [V "mnz"; C "ptlf_sse_scale_down_binexp" [V "vm"; V "vd"]]);
              decl t_m128 "mneg" (C "_mm_cmpeq_epi32" [C "_mm_and_si128" [V "vc"; V "v_smask"]; V "v_smask"]);
              decl t_m128 "vout" (C "_mm_blendv_epi8" [V "vsc"; C "_mm_sub_epi32" [V "v_zero"; V "vsc"]; V "mneg"]);
              CS_Expr (C "_mm_storeu_si128" [cast (ptr t_m128) (add (V "fx") (V "i")); V "vout"]) ] ]
        [ for_inc CT_Size "i" (I 0) (I 32)
            [ decl CT_U16 "c" (idx (V "tmp") (V "i"));
              decl CT_U16 "r" (cast CT_U16 (band (V "c") (V "PTLF_CODE_MAX16")));
              ife (ceq (V "r") (I 0))
                [ set_ (idx (V "fx") (V "i")) (I 0) ]
                [ decl CT_I32 "d" (sub (V "q_max_u") (cast CT_I32 (shr (V "r") (I 8))));
                  decl CT_I32 "v" (C "ptlf_scale_down_binexp_s32" [C "ptlf_mant_poly3_s32" [band (V "r") (I 255)]; V "d"]);
                  set_ (idx (V "fx") (V "i")) (tern (band (V "c") (V "PTLF_SIGN16")) (neg (V "v")) (V "v")) ] ] ];
      CS_Expr (C "ptlf_fwht32_i32_simd" [V "fx"]);
      decl CT_I32 "max_abs" (I 0);
      for_inc CT_Size "i" (I 0) (I 32)
        [ decl CT_I32 "a" (tern (clt (idx (V "fx") (V "i")) (I 0)) (neg (idx (V "fx") (V "i"))) (idx (V "fx") (V "i")));
          if1 (cgt (V "a") (V "max_abs")) [set_ (V "max_abs") (V "a")] ];
      if1 (ceq (V "max_abs") (I 0))
        [ if1 (V "dst_i8") [CS_Expr (C "memset" [V "dst_i8"; I 0; I 32])];
          if1 (V "dst_u8") [CS_Expr (C "memset" [V "dst_u8"; I 128; I 32])];
          set_ (deref (V "out_sc")) (I 0);
          if1 (V "out_qsum") [set_ (deref (V "out_qsum")) (I 0)];
          retv ];
      decl CT_U16 "sc" (C "p16_encode_mant" [I 0; sub (V "q_max") (I 3); shl (V "max_abs") (I 11)]);
      if1 (clt (V "len") (I 32))
        [ decl CT_U16 "scale" (C "p16_sqrt" [C "p16_div" [C "p16_of_pos_int" [cast CT_I32 (V "len")]; C "p16_of_pos_int" [I 32]]]);
          set_ (V "sc") (C "p16_mul" [V "sc"; V "scale"]) ];
      set_ (deref (V "out_sc")) (V "sc");
      cdecl_ CT_I32 "rec" (div_ (add (I 4161536) (shr (V "max_abs") (I 1))) (V "max_abs"));
      decl CT_I32 "qsum" (I 0);
      CS_IfDef "defined(__AVX2__)"
        [ decl CT_Vec256 "vrec"  (C "_mm256_set1_epi32" [V "rec"]);
          decl CT_Vec256 "v16k"  (C "_mm256_set1_epi32" [I 16384]);
          decl CT_Vec256 "v127"  (C "_mm256_set1_epi32" [I 127]);
          decl CT_Vec256 "vx0"   (C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (V "fx")]);
          decl CT_Vec256 "vx1"   (C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (add (V "fx") (I 8))]);
          decl CT_Vec256 "vx2"   (C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (add (V "fx") (I 16))]);
          decl CT_Vec256 "vx3"   (C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (add (V "fx") (I 24))]);
          decl CT_Vec256 "q0"    (C "_mm256_sign_epi32" [C "_mm256_min_epi32" [V "v127"; C "_mm256_srai_epi32" [C "_mm256_add_epi32" [C "_mm256_mullo_epi32" [C "_mm256_abs_epi32" [V "vx0"]; V "vrec"]; V "v16k"]; I 15]]; V "vx0"]);
          decl CT_Vec256 "q1"    (C "_mm256_sign_epi32" [C "_mm256_min_epi32" [V "v127"; C "_mm256_srai_epi32" [C "_mm256_add_epi32" [C "_mm256_mullo_epi32" [C "_mm256_abs_epi32" [V "vx1"]; V "vrec"]; V "v16k"]; I 15]]; V "vx1"]);
          decl CT_Vec256 "q2"    (C "_mm256_sign_epi32" [C "_mm256_min_epi32" [V "v127"; C "_mm256_srai_epi32" [C "_mm256_add_epi32" [C "_mm256_mullo_epi32" [C "_mm256_abs_epi32" [V "vx2"]; V "vrec"]; V "v16k"]; I 15]]; V "vx2"]);
          decl CT_Vec256 "q3"    (C "_mm256_sign_epi32" [C "_mm256_min_epi32" [V "v127"; C "_mm256_srai_epi32" [C "_mm256_add_epi32" [C "_mm256_mullo_epi32" [C "_mm256_abs_epi32" [V "vx3"]; V "vrec"]; V "v16k"]; I 15]]; V "vx3"]);
          if1 (V "out_qsum")
            [ decl CT_Vec256 "qs8" (C "_mm256_add_epi32" [C "_mm256_add_epi32" [V "q0"; V "q1"]; C "_mm256_add_epi32" [V "q2"; V "q3"]]);
              decl t_m128 "qs4" (C "_mm_add_epi32" [C "_mm256_castsi256_si128" [V "qs8"]; C "_mm256_extracti128_si256" [V "qs8"; I 1]]);
              decl t_m128 "qs2" (C "_mm_add_epi32" [V "qs4"; C "_mm_srli_si128" [V "qs4"; I 8]]);
              decl t_m128 "qs1" (C "_mm_add_epi32" [V "qs2"; C "_mm_srli_si128" [V "qs2"; I 4]]);
              set_ (V "qsum") (C "_mm_cvtsi128_si32" [V "qs1"]) ];
          decl CT_Vec256 "p01" (C "_mm256_permute4x64_epi64" [C "_mm256_packs_epi32" [V "q0"; V "q1"]; I 216]);
          decl CT_Vec256 "p23" (C "_mm256_permute4x64_epi64" [C "_mm256_packs_epi32" [V "q2"; V "q3"]; I 216]);
          decl CT_Vec256 "qi8" (C "_mm256_permute4x64_epi64" [C "_mm256_packs_epi16" [V "p01"; V "p23"]; I 216]);
          if1 (V "dst_i8") [CS_Expr (C "_mm256_storeu_si256" [cast (ptr CT_Vec256) (V "dst_i8"); V "qi8"])];
          if1 (V "dst_u8") [CS_Expr (C "_mm256_storeu_si256" [cast (ptr CT_Vec256) (V "dst_u8"); C "_mm256_xor_si256" [V "qi8"; C "_mm256_set1_epi8" [cast t_char (I 128)]]])] ]
        [ for_inc CT_Size "i" (I 0) (I 32)
            [ decl CT_I32 "v" (idx (V "fx") (V "i"));
              decl CT_I32 "a" (tern (clt (V "v") (I 0)) (neg (V "v")) (V "v"));
              decl CT_I32 "m" (shr (add (mul (V "a") (V "rec")) (I 16384)) (I 15));
              if1 (cgt (V "m") (I 127)) [set_ (V "m") (I 127)];
              decl CT_I32 "qv" (tern (clt (V "v") (I 0)) (neg (V "m")) (V "m"));
              addeq (V "qsum") (V "qv");
              if1 (V "dst_i8") [set_ (idx (V "dst_i8") (V "i")) (cast CT_I8 (V "qv"))];
              if1 (V "dst_u8") [set_ (idx (V "dst_u8") (V "i")) (cast CT_U8 (bxor (cast CT_U8 (cast CT_I8 (V "qv"))) (U 128)))] ] ];
      if1 (V "out_qsum") [set_ (deref (V "out_qsum")) (cast CT_I16 (V "qsum"))] ].

(* Zero-transpose row-wise AVX2 fixed-point FWHT + fused direct u8 quantization
   for Hadamard residual modes (m3/m2; proved in hmodes_fwht_i32_no_overflow, rot32_i32_quant_no_overflow). *)
Definition fn_m7_pack_hmodes_simd : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_m7_pack_hmodes_simd"
    [(ptr CT_U8, "hx_u8"); (ptr CT_U16, "hx_scales"); (cptr CT_U16, "rot_all");
     (CT_Size, "nb"); (CT_Size, "nb_pow2"); (CT_Int, "k_pow2")]
    [ if1 (lor (lnot (V "hx_u8")) (lor (lnot (V "hx_scales")) (ceq (V "nb") (I 0)))) [retv];
      decl CT_U16 "r_max" (C "ptlf_p16_max_r_vec_simd" [V "rot_all"; mul (V "nb") (I 32)]);
      if1 (ceq (V "r_max") (I 0))
        [ CS_Expr (C "memset" [V "hx_scales"; I 0; mul (V "nb_pow2") (CE_Sizeof CT_U16)]);
          CS_Expr (C "memset" [V "hx_u8"; I 128; mul (V "nb_pow2") (I 32)]);
          retv ];
      cdecl_ CT_I32 "q_max_u" (cast CT_I32 (shr (V "r_max") (I 8)));
      cdecl_ CT_I32 "q_max"   (sub (V "q_max_u") (div_ (V "PTLF_BIAS16") (V "PTLF_RUNGS16")));
      cdecl_ CT_U16 "inv_sq"  (tern (cgt (V "nb_pow2") (I 1)) (C "p16_rsqrt" [C "p16_of_pos_int" [cast CT_I32 (V "nb_pow2")]]) (V "PTLF_ONE16"));
      CS_DeclArr false false CT_I32 "hbuf_stk" [8192%nat] None;
      decl (ptr CT_I32) "hbuf_heap" (tern (cgt (V "nb_pow2") (I 256)) (cast (ptr CT_I32) (C "malloc" [mul (mul (V "nb_pow2") (I 32)) (CE_Sizeof CT_I32)])) (V "NULL"));
      decl (ptr CT_I32) "hbuf" (tern (cgt (V "nb_pow2") (I 256)) (V "hbuf_heap") (V "hbuf_stk"));
      CS_IfDef "defined(__AVX2__)"
        [ decl t_m128 "v_qmax"  (C "_mm_set1_epi32" [V "q_max_u"]);
          decl t_m128 "v_rmask" (C "_mm_set1_epi32" [V "PTLF_CODE_MAX16"]);
          decl t_m128 "v_smask" (C "_mm_set1_epi32" [V "PTLF_SIGN16"]);
          decl t_m128 "v_zero"  (C "_mm_setzero_si128" []);
          cdecl_ CT_Size "n_elems" (mul (V "nb") (I 32));
          CS_For (decl CT_Size "i" (I 0)) (clt (V "i") (V "n_elems")) (addeq (V "i") (I 4))
            [ decl t_m128 "vc"   (C "_mm_cvtepu16_epi32" [C "_mm_loadl_epi64" [cast (cptr t_m128) (add (V "rot_all") (V "i"))]]);
              decl t_m128 "vr"   (C "_mm_and_si128" [V "vc"; V "v_rmask"]);
              decl t_m128 "mnz"  (C "_mm_cmpgt_epi32" [V "vr"; V "v_zero"]);
              decl t_m128 "vd"   (C "_mm_sub_epi32" [V "v_qmax"; C "_mm_srli_epi32" [V "vr"; I 8]]);
              decl t_m128 "vk"   (C "_mm_and_si128" [V "vr"; C "_mm_set1_epi32" [I 255]]);
              decl t_m128 "vt1"  (C "_mm_add_epi32" [C "_mm_srai_epi32" [C "_mm_mullo_epi32" [V "vk"; C "_mm_set1_epi32" [I 87]]; I 8]; C "_mm_set1_epi32" [I 388]]);
              decl t_m128 "vt2"  (C "_mm_add_epi32" [C "_mm_srai_epi32" [C "_mm_mullo_epi32" [V "vt1"; V "vk"]; I 8]; C "_mm_set1_epi32" [I 1244]]);
              decl t_m128 "vm"   (C "_mm_add_epi32" [C "_mm_set1_epi32" [I 2048];
                                    C "_mm_srai_epi32" [C "_mm_add_epi32" [C "_mm_mullo_epi32" [V "vt2"; V "vk"]; C "_mm_set1_epi32" [I 128]]; I 8]]);
              decl t_m128 "vsc"  (C "_mm_and_si128" [V "mnz"; C "ptlf_sse_scale_down_binexp" [V "vm"; V "vd"]]);
              decl t_m128 "mneg" (C "_mm_cmpeq_epi32" [C "_mm_and_si128" [V "vc"; V "v_smask"]; V "v_smask"]);
              decl t_m128 "vout" (C "_mm_blendv_epi8" [V "vsc"; C "_mm_sub_epi32" [V "v_zero"; V "vsc"]; V "mneg"]);
              CS_Expr (C "_mm_storeu_si128" [cast (ptr t_m128) (add (V "hbuf") (V "i")); V "vout"]) ] ]
        [ cdecl_ CT_Size "n_elems" (mul (V "nb") (I 32));
          for_inc CT_Size "i" (I 0) (V "n_elems")
            [ decl CT_U16 "c" (idx (V "rot_all") (V "i"));
              decl CT_U16 "r" (cast CT_U16 (band (V "c") (V "PTLF_CODE_MAX16")));
              ife (ceq (V "r") (I 0))
                [ set_ (idx (V "hbuf") (V "i")) (I 0) ]
                [ decl CT_I32 "d" (sub (V "q_max_u") (cast CT_I32 (shr (V "r") (I 8))));
                  decl CT_I32 "v" (C "ptlf_scale_down_binexp_s32" [C "ptlf_mant_poly3_s32" [band (V "r") (I 255)]; V "d"]);
                  set_ (idx (V "hbuf") (V "i")) (tern (band (V "c") (V "PTLF_SIGN16")) (neg (V "v")) (V "v")) ] ] ];
      if1 (clt (V "nb") (V "nb_pow2"))
        [ CS_Expr (C "memset" [add (V "hbuf") (mul (V "nb") (I 32)); I 0; mul (mul (sub (V "nb_pow2") (V "nb")) (I 32)) (CE_Sizeof CT_I32)]) ];
      if1 (cgt (V "k_pow2") (I 0))
        [ CS_For (decl CT_Size "step" (I 1)) (clt (V "step") (V "nb_pow2")) (CS_Assign (V "step") CA_Shl (I 1))
            [ CS_For (decl CT_Size "base" (I 0)) (clt (V "base") (V "nb_pow2")) (addeq (V "base") (mul (V "step") (I 2)))
                [ for_inc CT_Size "j" (I 0) (V "step")
                    [ decl (ptr CT_I32) "ra" (add (V "hbuf") (mul (add (V "base") (V "j")) (I 32)));
                      decl (ptr CT_I32) "rb" (add (V "hbuf") (mul (add (add (V "base") (V "j")) (V "step")) (I 32)));
                      CS_IfDef "defined(__AVX2__)"
                        [ CS_For (decl CT_Size "k" (I 0)) (clt (V "k") (I 32)) (addeq (V "k") (I 8))
                            [ decl CT_Vec256 "va" (C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (add (V "ra") (V "k"))]);
                              decl CT_Vec256 "vb" (C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (add (V "rb") (V "k"))]);
                              CS_Expr (C "_mm256_storeu_si256" [cast (ptr CT_Vec256) (add (V "ra") (V "k")); C "_mm256_add_epi32" [V "va"; V "vb"]]);
                              CS_Expr (C "_mm256_storeu_si256" [cast (ptr CT_Vec256) (add (V "rb") (V "k")); C "_mm256_sub_epi32" [V "va"; V "vb"]]) ] ]
                        [ for_inc CT_Size "k" (I 0) (I 32)
                            [ decl CT_I32 "va" (idx (V "ra") (V "k"));
                              decl CT_I32 "vb" (idx (V "rb") (V "k"));
                              set_ (idx (V "ra") (V "k")) (add (V "va") (V "vb"));
                              set_ (idx (V "rb") (V "k")) (sub (V "va") (V "vb")) ] ] ] ] ] ];
      for_inc CT_Size "m" (I 0) (V "nb_pow2")
        [ decl (cptr CT_I32) "row" (add (V "hbuf") (mul (V "m") (I 32)));
          decl (ptr CT_U8) "dst_u8" (add (V "hx_u8") (mul (V "m") (I 32)));
          decl CT_I32 "max_abs" (I 0);
          for_inc CT_Size "i" (I 0) (I 32)
            [ decl CT_I32 "a" (tern (clt (idx (V "row") (V "i")) (I 0)) (neg (idx (V "row") (V "i"))) (idx (V "row") (V "i")));
              if1 (cgt (V "a") (V "max_abs")) [set_ (V "max_abs") (V "a")] ];
          if1 (ceq (V "max_abs") (I 0))
            [ set_ (idx (V "hx_scales") (V "m")) (I 0);
              CS_Expr (C "memset" [V "dst_u8"; I 128; I 32]);
              CS_Continue ];
          decl CT_I32 "s_enc" (V "max_abs");
          decl CT_I32 "q_m"   (V "q_max");
          CS_While (cge (V "s_enc") (I 1048576))
            [ set_ (V "s_enc") (shr (mul (shr (V "s_enc") (I 4)) (I 1113)) (I 7));
              CS_Expr (preinc (V "q_m")) ];
          decl CT_U16 "sc" (C "p16_encode_mant" [I 0; V "q_m"; shl (V "s_enc") (I 11)]);
          if1 (cgt (V "k_pow2") (I 0)) [set_ (V "sc") (C "p16_mul" [V "sc"; V "inv_sq"])];
          set_ (idx (V "hx_scales") (V "m")) (V "sc");
          decl CT_Int "sh" (I 0);
          decl CT_I32 "m_sh" (V "max_abs");
          CS_While (cgt (V "m_sh") (I 120544))
            [ set_ (V "m_sh") (shr (V "m_sh") (I 1));
              CS_Expr (preinc (V "sh")) ];
          cdecl_ CT_I32 "rec" (div_ (add (I 4161536) (shr (V "m_sh") (I 1))) (V "m_sh"));
          CS_IfDef "defined(__AVX2__)"
            [ decl CT_Vec256 "vrec" (C "_mm256_set1_epi32" [V "rec"]);
              decl CT_Vec256 "v16k" (C "_mm256_set1_epi32" [I 16384]);
              decl CT_Vec256 "v127" (C "_mm256_set1_epi32" [I 127]);
              decl t_m128 "vsh" (C "_mm_cvtsi32_si128" [V "sh"]);
              decl CT_Vec256 "vx0" (C "_mm256_sra_epi32" [C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (V "row")]; V "vsh"]);
              decl CT_Vec256 "vx1" (C "_mm256_sra_epi32" [C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (add (V "row") (I 8))]; V "vsh"]);
              decl CT_Vec256 "vx2" (C "_mm256_sra_epi32" [C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (add (V "row") (I 16))]; V "vsh"]);
              decl CT_Vec256 "vx3" (C "_mm256_sra_epi32" [C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (add (V "row") (I 24))]; V "vsh"]);
              decl CT_Vec256 "q0"  (C "_mm256_sign_epi32" [C "_mm256_min_epi32" [V "v127"; C "_mm256_srai_epi32" [C "_mm256_add_epi32" [C "_mm256_mullo_epi32" [C "_mm256_abs_epi32" [V "vx0"]; V "vrec"]; V "v16k"]; I 15]]; V "vx0"]);
              decl CT_Vec256 "q1"  (C "_mm256_sign_epi32" [C "_mm256_min_epi32" [V "v127"; C "_mm256_srai_epi32" [C "_mm256_add_epi32" [C "_mm256_mullo_epi32" [C "_mm256_abs_epi32" [V "vx1"]; V "vrec"]; V "v16k"]; I 15]]; V "vx1"]);
              decl CT_Vec256 "q2"  (C "_mm256_sign_epi32" [C "_mm256_min_epi32" [V "v127"; C "_mm256_srai_epi32" [C "_mm256_add_epi32" [C "_mm256_mullo_epi32" [C "_mm256_abs_epi32" [V "vx2"]; V "vrec"]; V "v16k"]; I 15]]; V "vx2"]);
              decl CT_Vec256 "q3"  (C "_mm256_sign_epi32" [C "_mm256_min_epi32" [V "v127"; C "_mm256_srai_epi32" [C "_mm256_add_epi32" [C "_mm256_mullo_epi32" [C "_mm256_abs_epi32" [V "vx3"]; V "vrec"]; V "v16k"]; I 15]]; V "vx3"]);
              decl CT_Vec256 "p01" (C "_mm256_permute4x64_epi64" [C "_mm256_packs_epi32" [V "q0"; V "q1"]; I 216]);
              decl CT_Vec256 "p23" (C "_mm256_permute4x64_epi64" [C "_mm256_packs_epi32" [V "q2"; V "q3"]; I 216]);
              decl CT_Vec256 "qi8" (C "_mm256_permute4x64_epi64" [C "_mm256_packs_epi16" [V "p01"; V "p23"]; I 216]);
              CS_Expr (C "_mm256_storeu_si256" [cast (ptr CT_Vec256) (V "dst_u8"); C "_mm256_xor_si256" [V "qi8"; C "_mm256_set1_epi8" [cast t_char (I 128)]]]) ]
            [ for_inc CT_Size "i" (I 0) (I 32)
                [ decl CT_I32 "v" (shr (idx (V "row") (V "i")) (V "sh"));
                  decl CT_I32 "a" (tern (clt (V "v") (I 0)) (neg (V "v")) (V "v"));
                  decl CT_I32 "mg" (shr (add (mul (V "a") (V "rec")) (I 16384)) (I 15));
                  if1 (cgt (V "mg") (I 127)) [set_ (V "mg") (I 127)];
                  decl CT_I32 "qv" (tern (clt (V "v") (I 0)) (neg (V "mg")) (V "mg"));
                  set_ (idx (V "dst_u8") (V "i")) (cast CT_U8 (bxor (cast CT_U8 (cast CT_I8 (V "qv"))) (U 128))) ] ] ];
      if1 (V "hbuf_heap") [CS_Expr (C "free" [V "hbuf_heap"])] ].

(* --------------------------------------------------------------------- *)
(* 7. Intel AMX-INT8 + AVX512F/DQ Epilogue                               *)
(* --------------------------------------------------------------------- *)

Definition td_amx_tilecfg_t : cdecl :=
  CD_TypedefStruct "ptlf_amx_tilecfg_t"
    [ CF_Field CT_U8  "palette_id" None;
      CF_Field CT_U8  "start_row"  None;
      CF_Field CT_U8  "reserved_0" (Some 14%nat);
      CF_Field CT_U16 "colsb"      (Some 16%nat);
      CF_Field CT_U8  "rows"       (Some 16%nat) ].

Definition fn_amx_enable_once : cdecl :=
  CD_StaticInlineFn CT_Int "ptlf_amx_enable_once" []
    [ sdecl CT_Int "state" (I 0);
      if1 (ceq (V "state") (I 0))
        [ decl t_long "rc" (C "syscall" [V "SYS_arch_prctl"; I 4131; I 18]);
          set_ (V "state") (tern (ceq (V "rc") (I 0)) (I 1) (I (-1))) ];
      ret (ceq (V "state") (I 1)) ].

Definition fn_amx_pack_b16_k32 : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_amx_pack_b16_k32"
    [(ptr CT_I8, "dst512"); (cptr CT_I8, "row0"); (CT_Size, "row_stride")]
    [ for_inc CT_Size "k4" (I 0) (I 8)
        [ for_inc CT_Size "ri" (I 0) (I 16)
            [ decl (cptr CT_I8) "src" (add (add (V "row0") (mul (V "ri") (V "row_stride"))) (mul (V "k4") (I 4)));
              decl (ptr  CT_I8) "dst" (add (add (V "dst512") (mul (V "k4") (I 64))) (mul (V "ri") (I 4)));
              set_ (idx (V "dst") (I 0)) (idx (V "src") (I 0));
              set_ (idx (V "dst") (I 1)) (idx (V "src") (I 1));
              set_ (idx (V "dst") (I 2)) (idx (V "src") (I 2));
              set_ (idx (V "dst") (I 3)) (idx (V "src") (I 3)) ] ] ].

Definition fn_amx_load_cfg_16x16_k32 : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_amx_load_cfg_16x16_k32" []
    [ decl0 t_amxcfg "cfg";
      CS_Expr (C "memset" [addr (V "cfg"); I 0; CE_SizeofE (V "cfg")]);
      set_ (fld (V "cfg") "palette_id") (I 1);
      set_ (idx (fld (V "cfg") "rows")  (I 0)) (I 16);
      set_ (idx (fld (V "cfg") "colsb") (I 0)) (I 64);
      set_ (idx (fld (V "cfg") "rows")  (I 4)) (I 16);
      set_ (idx (fld (V "cfg") "colsb") (I 4)) (I 32);
      set_ (idx (fld (V "cfg") "rows")  (I 6)) (I 8);
      set_ (idx (fld (V "cfg") "colsb") (I 6)) (I 64);
      CS_Expr (C "_tile_loadconfig" [addr (V "cfg")]) ].

Definition fn_amx_dpbusd_16x16_k32 : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_amx_dpbusd_16x16_k32"
    [(ptr CT_I32, "dot_16x16"); (cptr CT_U8, "x_u8_t0"); (CT_Size, "x_stride"); (cptr CT_I8, "amx_b512")]
    [ CS_Expr (C "_tile_zero"   [I 0]);
      CS_Expr (C "_tile_loadd"  [I 4; V "x_u8_t0"; cast CT_Int (V "x_stride")]);
      CS_Expr (C "_tile_loadd"  [I 6; V "amx_b512"; I 64]);
      CS_Expr (C "_tile_dpbusd" [I 0; I 4; I 6]);
      CS_Expr (C "_tile_stored" [I 0; V "dot_16x16"; I 64]) ].

Definition fn_avx512_scale_down_binexp : cdecl :=
  CD_StaticInlineFn CT_Vec512 "ptlf_avx512_scale_down_binexp"
    [(CT_Vec512, "s"); (CT_Vec512, "d")]
    [ cdecl_ CT_Mask16 "m_zero" (C "_mm512_cmpge_epi32_mask" [V "d"; C "_mm512_set1_epi32" [I 14]]);
      cdecl_ CT_Mask16 "m_b0"   (C "_mm512_test_epi32_mask"  [V "d"; C "_mm512_set1_epi32" [I 1]]);
      cdecl_ CT_Mask16 "m_b1"   (C "_mm512_test_epi32_mask"  [V "d"; C "_mm512_set1_epi32" [I 2]]);
      cdecl_ CT_Mask16 "m_b2"   (C "_mm512_test_epi32_mask"  [V "d"; C "_mm512_set1_epi32" [I 4]]);
      cdecl_ CT_Mask16 "m_b3"   (C "_mm512_test_epi32_mask"  [V "d"; C "_mm512_set1_epi32" [I 8]]);
      set_ (V "s") (C "_mm512_mask_mov_epi32"  [V "s"; V "m_zero"; C "_mm512_setzero_si512" []]);
      set_ (V "s") (C "_mm512_mask_srai_epi32" [V "s"; V "m_b0"; C "_mm512_mullo_epi32" [V "s"; C "_mm512_set1_epi32" [I 1113]]; I 11]);
      set_ (V "s") (C "_mm512_mask_srai_epi32" [V "s"; V "m_b1"; C "_mm512_mullo_epi32" [V "s"; C "_mm512_set1_epi32" [I 605]];  I 11]);
      set_ (V "s") (C "_mm512_mask_srai_epi32" [V "s"; V "m_b2"; C "_mm512_mullo_epi32" [V "s"; C "_mm512_set1_epi32" [I 179]];  I 11]);
      set_ (V "s") (C "_mm512_mask_srai_epi32" [V "s"; V "m_b3"; C "_mm512_mullo_epi32" [V "s"; C "_mm512_set1_epi32" [I 16]];   I 11]);
      ret (V "s") ].

Definition fn_avx512_mant_poly3 : cdecl :=
  CD_StaticInlineFn CT_Vec512 "ptlf_avx512_mant_poly3"
    [(CT_Vec512, "k")]
    [ decl CT_Vec512 "t1" (C "_mm512_add_epi32" [C "_mm512_srai_epi32" [C "_mm512_mullo_epi32" [V "k"; C "_mm512_set1_epi32" [I 87]]; I 8];
                                                C "_mm512_set1_epi32" [I 388]]);
      decl CT_Vec512 "t2" (C "_mm512_add_epi32" [C "_mm512_srai_epi32" [C "_mm512_mullo_epi32" [V "t1"; V "k"]; I 8];
                                                C "_mm512_set1_epi32" [I 1244]]);
      ret (C "_mm512_add_epi32" [C "_mm512_set1_epi32" [I 2048];
             C "_mm512_srai_epi32" [C "_mm512_add_epi32" [C "_mm512_mullo_epi32" [V "t2"; V "k"]; C "_mm512_set1_epi32" [I 128]]; I 8]]) ].

Definition fn_avx512_acc_merge_16 : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_avx512_acc_merge_16"
    [(ptr CT_Vec512, "acc_sum"); (ptr CT_Vec512, "acc_q"); (CT_Vec512, "cs"); (CT_Vec512, "cq")]
    [ cdecl_ CT_Vec512 "v_zero"  (C "_mm512_setzero_si512" []);
      cdecl_ CT_Mask16 "m_cs_nz" (C "_mm512_cmpneq_epi32_mask" [V "cs"; V "v_zero"]);
      if1 (lnot (V "m_cs_nz")) [retv];
      cdecl_ CT_Vec512 "as"     (deref (V "acc_sum"));
      cdecl_ CT_Vec512 "aq"     (deref (V "acc_q"));
      cdecl_ CT_Mask16 "m_as_z" (C "_mm512_cmpeq_epi32_mask" [V "as"; V "v_zero"]);
      cdecl_ CT_Mask16 "m_both" (band (V "m_cs_nz") (bnot (V "m_as_z")));
      cdecl_ CT_Mask16 "m_init" (band (V "m_cs_nz") (V "m_as_z"));
      decl CT_Vec512 "q_new" (C "_mm512_max_epi32" [V "aq"; V "cq"]);
      decl CT_Vec512 "s_acc" (C "ptlf_avx512_scale_down_binexp" [V "as"; C "_mm512_sub_epi32" [V "q_new"; V "aq"]]);
      decl CT_Vec512 "s_c"   (C "ptlf_avx512_scale_down_binexp" [V "cs"; C "_mm512_sub_epi32" [V "q_new"; V "cq"]]);
      decl CT_Vec512 "sum1"  (C "_mm512_add_epi32" [V "s_acc"; V "s_c"]);
      decl CT_Vec512 "res_s" (C "_mm512_mask_mov_epi32" [C "_mm512_mask_mov_epi32" [V "as"; V "m_both"; V "sum1"]; V "m_init"; V "cs"]);
      decl CT_Vec512 "res_q" (C "_mm512_mask_mov_epi32" [C "_mm512_mask_mov_epi32" [V "aq"; V "m_both"; V "q_new"]; V "m_init"; V "cq"]);
      cdecl_ CT_Vec512 "v_lim"  (C "_mm512_set1_epi32" [I 1048576]);
      cdecl_ CT_Vec512 "v_1113" (C "_mm512_set1_epi32" [I 1113]);
      cdecl_ CT_Vec512 "v_one"  (C "_mm512_set1_epi32" [I 1]);
      decl CT_Mask16 "m_hi" (C "_mm512_cmpge_epi32_mask" [C "_mm512_abs_epi32" [V "res_s"]; V "v_lim"]);
      if1 (V "m_hi")
        [ set_ (V "res_s") (C "_mm512_mask_srai_epi32" [V "res_s"; V "m_hi";
                              C "_mm512_mullo_epi32" [C "_mm512_srai_epi32" [V "res_s"; I 1]; V "v_1113"]; I 10]);
          set_ (V "res_q") (C "_mm512_mask_add_epi32" [V "res_q"; V "m_hi"; V "res_q"; V "v_one"]);
          set_ (V "m_hi")  (C "_mm512_cmpge_epi32_mask" [C "_mm512_abs_epi32" [V "res_s"]; V "v_lim"]);
          if1 (V "m_hi")
            [ set_ (V "res_s") (C "_mm512_mask_srai_epi32" [V "res_s"; V "m_hi";
                                  C "_mm512_mullo_epi32" [C "_mm512_srai_epi32" [V "res_s"; I 1]; V "v_1113"]; I 10]);
              set_ (V "res_q") (C "_mm512_mask_add_epi32" [V "res_q"; V "m_hi"; V "res_q"; V "v_one"]) ] ];
      set_ (deref (V "acc_sum")) (V "res_s");
      set_ (deref (V "acc_q"))   (V "res_q") ].

Definition fn_amx_merge_16x16_k32 : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_amx_merge_16x16_k32"
    [(CT_I32, "acc_sum[16][16]"); (CT_I32, "acc_q[16][16]");
     (cptr CT_I32, "dots");
     (cptr CT_U16, "wsc16"); (cptr CT_I32, "wqs16_sh7");
     (cptr CT_U16, "xsc16")]
    [ cdecl_ CT_Vec512 "v_zero" (C "_mm512_setzero_si512" []);
      cdecl_ CT_Vec512 "v_one"  (C "_mm512_set1_epi32" [I 1]);
      cdecl_ CT_Vec512 "v_bias" (C "_mm512_set1_epi32" [V "PTLF_BIAS16"]);
      cdecl_ CT_Vec512 "v_cmax" (C "_mm512_set1_epi32" [V "PTLF_CODE_MAX16"]);
      cdecl_ CT_Vec512 "v_64"   (C "_mm512_set1_epi32" [div_ (V "PTLF_BIAS16") (V "PTLF_RUNGS16")]);
      cdecl_ CT_Vec512 "v_255"  (C "_mm512_set1_epi32" [I 255]);
      cdecl_ CT_Vec512 "v_wsc"  (C "_mm512_and_si512" [C "_mm512_cvtepu16_epi32" [C "_mm256_loadu_si256" [cast (cptr CT_Vec256) (V "wsc16")]]; V "v_cmax"]);
      cdecl_ CT_Vec512 "v_wqs7" (C "_mm512_loadu_si512" [cast (cptr CT_Vec512) (V "wqs16_sh7")]);
      cdecl_ CT_Mask16 "m_wnz"  (C "_mm512_cmpgt_epi32_mask" [V "v_wsc"; V "v_zero"]);
      for_inc CT_Int "ti" (I 0) (I 16)
        [ cdecl_ CT_I32 "xs" (cast CT_I32 (band (idx (V "xsc16") (V "ti")) (V "PTLF_CODE_MAX16")));
          if1 (ceq (V "xs") (I 0)) [CS_Continue];
          cdecl_ CT_Vec512 "v_dot"    (C "_mm512_sub_epi32" [C "_mm512_loadu_si512" [cast (cptr CT_Vec512) (add (V "dots") (mul (V "ti") (I 16)))]; V "v_wqs7"]);
          cdecl_ CT_Vec512 "v_rs_raw" (C "_mm512_sub_epi32" [C "_mm512_add_epi32" [V "v_wsc"; C "_mm512_set1_epi32" [V "xs"]]; V "v_bias"]);
          cdecl_ CT_Vec512 "v_rs"     (C "_mm512_maskz_mov_epi32" [V "m_wnz"; C "_mm512_min_epi32" [V "v_cmax"; C "_mm512_max_epi32" [V "v_one"; V "v_rs_raw"]]]);
          cdecl_ CT_Vec512 "v_cq"     (C "_mm512_sub_epi32" [C "_mm512_srli_epi32" [V "v_rs"; I 8]; V "v_64"]);
          cdecl_ CT_Vec512 "v_mant"   (C "ptlf_avx512_mant_poly3" [C "_mm512_and_si512" [V "v_rs"; V "v_255"]]);
          cdecl_ CT_Vec512 "v_cs"     (C "_mm512_maskz_mov_epi32" [V "m_wnz"; C "_mm512_srai_epi32" [C "_mm512_mullo_epi32" [V "v_dot"; V "v_mant"]; I 13]]);
          decl CT_Vec512 "as" (C "_mm512_loadu_si512" [cast (cptr CT_Vec512) (idx (V "acc_sum") (V "ti"))]);
          decl CT_Vec512 "aq" (C "_mm512_loadu_si512" [cast (cptr CT_Vec512) (idx (V "acc_q")   (V "ti"))]);
          CS_Expr (C "ptlf_avx512_acc_merge_16" [addr (V "as"); addr (V "aq"); V "v_cs"; V "v_cq"]);
          CS_Expr (C "_mm512_storeu_si512" [cast (ptr CT_Vec512) (idx (V "acc_sum") (V "ti")); V "as"]);
          CS_Expr (C "_mm512_storeu_si512" [cast (ptr CT_Vec512) (idx (V "acc_q")   (V "ti")); V "aq"]) ] ].

(* --------------------------------------------------------------------- *)
(* 8. Complete Typed Header AST & Pure-Integer Proof                     *)
(* --------------------------------------------------------------------- *)

Definition ptlf_simd_ast : list cdecl :=
  [ CD_Comment "SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0";
    CD_Comment "Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF.";
    CD_Comment "Generated by docs/ptlf-spec/ptlf_csimd.v from ptlf16.v & ptlf_kernels.v. Do not edit.";
    CD_Comment "SIMD-vectorized hot vector ops for PTLF16 and mixed-m m32 (AVX512, AVX2, NEON, AMX, scalar).";
    CD_PragmaOnce;
    CD_Include false "ptlf_lemmas.h";
    CD_Include true  "stdlib.h";
    CD_Include true  "string.h";
    CD_IfDef "defined(__AVX512BW__) || defined(__AVX2__) || defined(__AMX_TILE__)"
      [ CD_Include true "immintrin.h" ]
      [ CD_IfDef "defined(__ARM_NEON)"
          [ CD_Include true "arm_neon.h" ]
          [] ];
    CD_IfDef "defined(__AMX_TILE__) && defined(__AMX_INT8__) && defined(__linux__)"
      [ CD_Include true "sys/syscall.h";
        CD_Include true "unistd.h" ]
      [];
    CD_Comment "Vectorized branchless mixed-m (Bw, Ba) relative element product (packed uint8_t).";
    fn_m32_mixed_rel_prod_vec;
    CD_Comment "Vectorized branchless mixed-m (Bw<=3 nibble-packed, Ba u8) relative element product.";
    fn_m32_mixed_rel_prod_u4_vec;
    CD_Comment "Vectorized branchless PTLF16 multiply: out[i] = p16_mul(a[i], b[i])";
    fn_p16_mul_vec;
    CD_Comment "Vectorized branchless PTLF16 divide: out[i] = p16_div(a[i], b[i])";
    fn_p16_div_vec;
    CD_Comment "Vectorized branchless PTLF16 ReLU and Neg";
    fn_p16_relu_vec;
    fn_p16_neg_vec;
    CD_Comment "Vectorized PTLF16 add / sub / silu / swiglu";
    fn_p16_add_vec;
    fn_p16_sub_vec;
    fn_p16_silu_vec;
    fn_p16_swiglu_vec;
    CD_Comment "32-element Hadamard butterfly vector op (full padded 32-element block)";
    fn_fwht32_vec;
    CD_Comment "SIMD horizontal max-r over uint16_t array";
    fn_p16_max_r_vec_simd;
    CD_Comment "Row-level linear int32_t accumulator (do not emit PTLF16 until row is complete)";
    td_ptlf_acc_t;
    fn_p16_sum_block_acc;
    fn_acc_merge;
    fn_acc_finish;
    CD_Comment "Fixed-point PTLF16 block reduction with known r_max (bit-exact with p16_sum_block256)";
    fn_p16_sum_block256_rmax_vec;
    fn_p16_sum_block256_vec;
    fn_p16_sum32_vec;
    fn_p16_sum_n_vec;
    CD_Comment "Native PTLF16 SIMD dot product (accumulates across chunks, emits once at end)";
    fn_p16_dot_vec;
    CD_Comment "Native PTLF16 GEMV: dst[r] = dot(W[r], x)";
    fn_p16_gemv;
    CD_Comment "Convert a 32-element PTLF16 block to signed int16_t (1.0 * T^q = 4096, max |v| = 7532 <= 8191 -> zero int32 overflow in dot32)";
    fn_p16_block32_to_i16;
    CD_Comment "32-element int16 x int16 -> int32 dot product via vpmaddwd (zero gather/scatter/shuffle/float)";
    fn_dot32_i16_vec;
    CD_Comment "Native PTLF16 GEMM: 4-row x N-token vpmaddwd BLAS tile (converts X once and each W block once across all tokens)";
    fn_p16_gemm_blas;
    CD_Comment "Native PTLF16 GEMM: dispatches to 4-row x N-token vpmaddwd BLAS tile";
    fn_p16_gemm;
    CD_Comment "Pure-integer mB mag -> signed int8_t magnitude table (127 * T^(-(lvls - mag) * stride(B) / 256))";
    fn_m32_level_i8_table;
    fn_m32_elem_to_i8;
    CD_Comment "16-entry signed int8 LUT + SIMD pshufb/vtbl nibble unpacker for m3/m2 (exact)";
    fn_m32_u4_lut16;
    fn_unpack_u4_block_i8_simd;
    CD_Comment "256-entry m7 packed->u8 LUT + AVX2 block32 m7 quantizer + gather-free 4-wide SIMD bucket term kernel";
    fn_m7_u8_lut;
    fn_m7_quant_block32_u8;
    fn_mant_poly3_s32;
    fn_scale_down_binexp_s32;
    fn_bucket_terms_x4;
    CD_Comment "32-element uint8(x_i8 + 128) x int8(w_i8) dot product (4x4 transpose-reduced on AVX512-VNNI/AVX2, NEON, scalar)";
    fn_dot32_u8_i8_vec;
    fn_dot32_u8_i8_x2;
    fn_dot32_u8_i8_x4;
    CD_Comment "Register-resident 4-wide SIMD accumulator (mant_poly3 + scale_down_binexp, zero gather, zero stack buckets)";
    td_ptlf_acc4_t;
    fn_acc4_init;
    CD_IfDef "defined(__AVX2__)" [ fn_sse_scale_down_binexp ] [];
    CD_IfDef "defined(__ARM_NEON)" [ fn_neon_scale_down_binexp ] [];
    fn_acc4_merge_cs_cq;
    fn_acc4_merge_dots;
    fn_acc4_finish;
    CD_Comment "Vectorized 5-stage fixed-point FWHT32 + pad_rot32 (proved in fwht32_stage5_equiv, fwht32_i32_no_overflow)";
    fn_fwht32_i32_simd;
    fn_pad_rot32_simd;
    CD_Comment "8-wide AVX2 register-resident accumulator (acc_merge_x8) & fused FWHT32 -> i8/u8+qsum quantizer";
    td_ptlf_acc8_t;
    fn_acc8_init;
    CD_IfDef "defined(__AVX2__)" [ fn_avx2_scale_down_binexp ] [];
    fn_acc8_merge_dots;
    fn_acc8_finish;
    fn_rot32_to_i8_qsum_simd;
    fn_m7_pack_hmodes_simd;
    CD_IfDef "defined(__AMX_TILE__) && defined(__AMX_INT8__) && defined(__linux__)"
      [ td_amx_tilecfg_t;
        fn_amx_enable_once;
        CD_Comment "Pack 16 weight rows x 32 int8 into AMX VNNI B-tile: 8 K-groups x 16 rows x 4 bytes = 512 bytes";
        fn_amx_pack_b16_k32;
        fn_amx_load_cfg_16x16_k32;
        fn_amx_dpbusd_16x16_k32;
        CD_IfDef "defined(__AVX512F__) && defined(__AVX512DQ__)"
          [ fn_avx512_scale_down_binexp;
            fn_avx512_mant_poly3;
            fn_avx512_acc_merge_16;
            fn_amx_merge_16x16_k32 ]
          [] ]
      [] ].

Theorem ptlf_simd_pure_int : decls_pure_int ptlf_simd_ast = true.
Proof.
  vm_compute. reflexivity.
Qed.

Definition ptlf_csimd_files : list (string * string) :=
  [ ("ptlf_simd.h", print_header ptlf_simd_ast) ].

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
  emit_files (Std.eval_vm None constr:(ptlf_csimd_files)).
  exact Logic.I.
Qed.
