(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_ctrain.v -- Emit pure-PTLF16 training kernels & fused-update     *)
(*                  trainer via typed Rocq C-AST (zero float/double).    *)
(*                                                                       *)
(* Outputs (via @@FILE markers):                                         *)
(*   ptlf_train.h -- PTLF16 forward-with-activations, fused backward     *)
(*                   with single scratch grad buffer, and AdamW/SGD.     *)
(* ===================================================================== *)

From Stdlib Require Import List ZArith Bool String Ascii.
From PTLF Require Import ptlf_trib ptlf16 ptlf_hadamard ptlf_mformats
                         ptlf_quant ptlf_ops ptlf_kernels ptlf_train
                         ptlf_cast ptlf_train_amx_moe_ssm.
From Ltac2 Require Import Ltac2.
Import ListNotations.

Open Scope string_scope.
Open Scope Z_scope.

(* Short AST builders *)
Local Definition v := CE_Var.
Local Definition zi := CE_Int.
Local Definition zu := CE_UInt.
Local Definition call := CE_Call.
Local Definition idx := CE_Idx.
Local Definition fld := CE_Field.
Local Definition arr := CE_Arrow.
Local Definition cast := CE_Cast.
Local Definition un := CE_Un.
Local Definition bin := CE_Bin.
Local Definition tern := CE_Tern.

Local Definition u8p := CT_Ptr false CT_U8.
Local Definition cu8p := CT_Ptr true CT_U8.
Local Definition i8p := CT_Ptr false CT_I8.
Local Definition ci8p := CT_Ptr true CT_I8.
Local Definition i16p := CT_Ptr false CT_I16.
Local Definition ci16p := CT_Ptr true CT_I16.
Local Definition u16p := CT_Ptr false CT_U16.
Local Definition cu16p := CT_Ptr true CT_U16.
Local Definition i32p := CT_Ptr false CT_I32.
Local Definition ci32p := CT_Ptr true CT_I32.
Local Definition cu32p := CT_Ptr true CT_U32.
Local Definition szp := CT_Ptr false CT_Size.
Local Definition m32_t := CT_Named "ptlf_m32_block_t".
Local Definition m32_elem_t := CT_Named "ptlf_m32_elem_t".
Local Definition acc_t := CT_Named "ptlf_acc_t".
Local Definition m32p := CT_Ptr false m32_t.
Local Definition param_t := CT_Named "ptlf_train_param_t".
Local Definition paramp := CT_Ptr false param_t.
Local Definition layer_t := CT_Named "ptlf_train_layer_t".
Local Definition layerp := CT_Ptr false layer_t.
Local Definition model_t := CT_Named "ptlf_train_model_t".
Local Definition modelp := CT_Ptr false model_t.
Local Definition cpackedp := CT_Ptr true (CT_Named "ptlf_packed_model_t").
Local Definition cpackedlp := CT_Ptr true (CT_Named "ptlf_packed_layer_t").
Local Definition actl_t := CT_Named "ptlf_act_layer_t".
Local Definition actlp := CT_Ptr false actl_t.
Local Definition amx_cond : string :=
  "defined(__AMX_TILE__) && defined(__AMX_INT8__) && defined(__linux__) && defined(__AVX512F__) && defined(__AVX512DQ__)".

Local Definition decl (ty : ctype) (x : string) (e : cexpr) : cstmt :=
  CS_Decl false false ty x (Some e).
Local Definition cdecl_v (ty : ctype) (x : string) (e : cexpr) : cstmt :=
  CS_Decl true false ty x (Some e).
Local Definition set (l r : cexpr) : cstmt := CS_Assign l CA_Eq r.
Local Definition add_eq (l r : cexpr) : cstmt := CS_Assign l CA_Add r.
Local Definition inc (x : string) : cstmt := CS_Expr (CE_Un CU_PreInc (CE_Var x)).
Local Definition dec (x : string) : cstmt := CS_Expr (CE_Un CU_PreDec (CE_Var x)).
Local Definition addr (e : cexpr) : cexpr := CE_Un CU_Addr e.
Local Definition deref (e : cexpr) : cexpr := CE_Un CU_Deref e.
Local Definition lnot (e : cexpr) : cexpr := CE_Un CU_Not e.
Local Definition stmt_call (fn : string) (args : list cexpr) : cstmt :=
  CS_Expr (CE_Call fn args).
Local Definition omp_for : cstmt :=
  CS_IfDef "defined(_OPENMP)" [CS_Pragma "omp parallel for schedule(static)"] [].
Local Definition malloc_u16 (cnt : cexpr) : cexpr :=
  CE_Cast u16p (CE_Call "malloc" [CE_Bin CB_Mul cnt (CE_Sizeof CT_U16)]).
Local Definition calloc_u16 (cnt : cexpr) : cexpr :=
  CE_Cast u16p (CE_Call "calloc" [cnt; CE_Sizeof CT_U16]).
Local Definition free_e (e : cexpr) : cstmt :=
  CS_Expr (CE_Call "free" [e]).
Local Definition for_sz (i : string) (lo hi : cexpr) (body : list cstmt) : cstmt :=
  CS_For (CS_Decl false false CT_Size i (Some lo))
         (CE_Bin CB_Lt (CE_Var i) hi)
         (inc i)
         body.
Local Definition for_int (i : string) (lo hi : cexpr) (body : list cstmt) : cstmt :=
  CS_For (CS_Decl false false CT_Int i (Some lo))
         (CE_Bin CB_Lt (CE_Var i) hi)
         (inc i)
         body.
Local Definition step_param (p_expr : cexpr) (wd_expr : cexpr) : cstmt :=
  stmt_call "ptlf_train_param_step"
    [p_expr; v "gbuf"; arr (v "tm") "use_adamw"; v "lr"; v "b1"; v "b2";
     v "inv_1mb1t"; v "inv_1mb2t"; v "eps"; wd_expr].
Local Definition step_param_slice (p_expr slice_idx slice_n wd_expr : cexpr) : cstmt :=
  stmt_call "ptlf_train_param_step_slice"
    [p_expr; slice_idx; slice_n; v "gbuf"; arr (v "tm") "use_adamw"; v "lr"; v "b1"; v "b2";
     v "inv_1mb1t"; v "inv_1mb2t"; v "eps"; wd_expr].

(* Pure-PTLF16 sin/cos via bounded Q16 angle reduction + Q15 quadrant-folded Taylor *)
Definition fn_p16_angle_to_q16 : cdecl :=
  CD_StaticInlineFn CT_U32 "p16_angle_abs_q16_mod2pi" [(CT_U16, "theta")] [
    decl CT_U16 "r" (call "p16_code_r" [v "theta"]);
    CS_If (bin CB_Eq (v "r") (zi 0)) [CS_Return (Some (zu 0))] [];
    decl CT_I32 "q" (bin CB_Sub (cast CT_I32 (bin CB_Shr (v "r") (zi 8))) (zi 64));
    decl CT_I32 "k" (cast CT_I32 (bin CB_And (v "r") (zi 255)));
    decl ci32p "mant" (call "p16_mant_table" []);
    decl CT_U32 "rem" (bin CB_Shl (cast CT_U32 (idx (v "mant") (v "k"))) (zi 5));
    CS_If (bin CB_Lt (v "q") (zi 0)) [
      decl CT_I32 "steps" (un CU_Neg (v "q"));
      for_int "i" (zi 0) (v "steps") [
        decl CT_U32 "a" (bin CB_Shr (v "rem") (zi 16));
        decl CT_U32 "b" (bin CB_And (v "rem") (zu 65535));
        set (v "rem")
          (bin CB_Add (bin CB_Mul (v "a") (zu 35631))
                      (bin CB_Shr (bin CB_Add (bin CB_Mul (v "b") (zu 35631)) (zu 32768)) (zi 16)));
        CS_If (bin CB_Eq (v "rem") (zu 0)) [CS_Break] []
      ]
    ] [
      for_int "i" (zi 0) (v "q") [
        CS_If (bin CB_Ge (v "rem") (zu 2147483648)) [
          set (v "rem") (bin CB_Mod (v "rem") (zu 411775))
        ] [];
        decl CT_U32 "a" (bin CB_Shr (v "rem") (zi 16));
        decl CT_U32 "b" (bin CB_And (v "rem") (zu 65535));
        set (v "rem")
          (bin CB_Add
            (bin CB_Add (bin CB_Add (v "rem") (bin CB_Mul (v "a") (zu 55003)))
                        (bin CB_Shr (bin CB_Add (bin CB_Mul (v "b") (zu 55003)) (zu 32768)) (zi 16)))
            (bin CB_Shr (bin CB_Mul (v "a") (zu 32550)) (zi 16)))
      ]
    ];
    CS_Return (Some (bin CB_Mod (v "rem") (zu 411775)))
  ].

Definition fn_p16_from_q15 : cdecl :=
  CD_StaticInlineFn CT_U16 "p16_from_q15" [(CT_I32, "val")] [
    CS_If (bin CB_Eq (v "val") (zi 0)) [CS_Return (Some (zi 0))] [];
    decl CT_Int "neg" (bin CB_Lt (v "val") (zi 0));
    decl CT_I32 "av" (tern (v "neg") (un CU_Neg (v "val")) (v "val"));
    CS_If (bin CB_Ge (v "av") (zi 32768)) [
      CS_Return (Some (tern (v "neg") (call "p16_neg" [v "PTLF_ONE16"]) (v "PTLF_ONE16")))
    ] [];
    decl CT_U16 "mag" (call "p16_div" [call "p16_of_pos_int" [v "av"]; zi 20753]);
    CS_Return (Some (tern (v "neg") (call "p16_neg" [v "mag"]) (v "mag")))
  ].

Definition fn_p16_reduce_angle : cdecl :=
  CD_StaticInlineFn CT_U16 "p16_reduce_angle" [(CT_U16, "theta")] [
    decl CT_U32 "rem" (call "p16_angle_abs_q16_mod2pi" [v "theta"]);
    decl CT_I32 "srem"
      (tern (bin CB_Gt (v "rem") (zu 205887))
            (bin CB_Sub (cast CT_I32 (v "rem")) (zi 411775))
            (cast CT_I32 (v "rem")));
    CS_If (call "p16_code_neg" [v "theta"]) [set (v "srem") (un CU_Neg (v "srem"))] [];
    CS_If (bin CB_Eq (v "srem") (zi 0)) [CS_Return (Some (zi 0))] [];
    decl CT_Int "neg" (bin CB_Lt (v "srem") (zi 0));
    decl CT_I32 "av" (tern (v "neg") (un CU_Neg (v "srem")) (v "srem"));
    decl CT_U16 "mag" (call "p16_div" [call "p16_of_pos_int" [v "av"]; zi 21044]);
    CS_Return (Some (tern (v "neg") (call "p16_neg" [v "mag"]) (v "mag")))
  ].

Definition fn_p16_sincos : cdecl :=
  CD_StaticInlineFn CT_Void "p16_sincos"
    [(CT_U16, "theta"); (u16p, "out_sin"); (u16p, "out_cos")] [
    CS_If (bin CB_Eq (call "p16_code_r" [v "theta"]) (zi 0)) [
      set (deref (v "out_sin")) (zi 0);
      set (deref (v "out_cos")) (v "PTLF_ONE16");
      CS_Return None
    ] [];
    decl CT_Int "neg" (call "p16_code_neg" [v "theta"]);
    decl CT_U32 "rem" (call "p16_angle_abs_q16_mod2pi" [v "theta"]);
    decl CT_U32 "quad_u" (bin CB_Div (bin CB_Add (v "rem") (zu 51472)) (zu 102944));
    decl CT_I32 "u_q16" (bin CB_Sub (cast CT_I32 (v "rem")) (cast CT_I32 (bin CB_Mul (v "quad_u") (zu 102944))));
    decl CT_I32 "u" (bin CB_Shr (v "u_q16") (zi 1));
    decl CT_U32 "quad" (bin CB_And (v "quad_u") (zu 3));
    decl CT_I32 "u2" (bin CB_Shr (bin CB_Mul (v "u") (v "u")) (zi 15));
    decl CT_I32 "u4" (bin CB_Shr (bin CB_Mul (v "u2") (v "u2")) (zi 15));
    decl CT_I32 "c_q15" (bin CB_Add (bin CB_Sub (zi 32768) (bin CB_Shr (v "u2") (zi 1))) (bin CB_Div (v "u4") (zi 24)));
    decl CT_I32 "u3" (bin CB_Shr (bin CB_Mul (v "u") (v "u2")) (zi 15));
    decl CT_I32 "u5" (bin CB_Shr (bin CB_Mul (v "u") (v "u4")) (zi 15));
    decl CT_I32 "s_q15" (bin CB_Add (bin CB_Sub (v "u") (bin CB_Div (v "u3") (zi 6))) (bin CB_Div (v "u5") (zi 120)));
    decl CT_I32 "sn" (zi 0);
    decl CT_I32 "cs" (zi 32768);
    CS_If (bin CB_Eq (v "quad") (zu 0)) [
      set (v "sn") (v "s_q15"); set (v "cs") (v "c_q15")
    ] [
      CS_If (bin CB_Eq (v "quad") (zu 1)) [
        set (v "sn") (v "c_q15"); set (v "cs") (un CU_Neg (v "s_q15"))
      ] [
        CS_If (bin CB_Eq (v "quad") (zu 2)) [
          set (v "sn") (un CU_Neg (v "s_q15")); set (v "cs") (un CU_Neg (v "c_q15"))
        ] [
          set (v "sn") (un CU_Neg (v "c_q15")); set (v "cs") (v "s_q15")
        ]
      ]
    ];
    CS_If (v "neg") [set (v "sn") (un CU_Neg (v "sn"))] [];
    set (deref (v "out_sin")) (call "p16_from_q15" [v "sn"]);
    set (deref (v "out_cos")) (call "p16_from_q15" [v "cs"])
  ].

(* Cross-entropy loss + gradient *)
Definition fn_cross_entropy_grad : cdecl :=
  CD_StaticInlineFn CT_U16 "ptlf_p16_cross_entropy_grad"
    [(u16p, "dlogits"); (cu16p, "logits"); (ci32p, "targets");
     (CT_Size, "n_tokens"); (CT_Size, "n_vocab")] [
    CS_If (bin CB_LOr (bin CB_Eq (v "n_tokens") (zi 0)) (bin CB_Eq (v "n_vocab") (zi 0)))
      [CS_Return (Some (zi 0))] [];
    cdecl_v CT_U16 "inv_nt"
      (call "p16_div" [v "PTLF_ONE16"; call "p16_of_pos_int" [cast CT_I32 (v "n_tokens")]]);
    decl u16p "losses" (cast u16p (call "calloc" [v "n_tokens"; CE_Sizeof CT_U16]));
    omp_for;
    for_sz "t" (zi 0) (v "n_tokens") [
      decl cu16p "z" (bin CB_Add (v "logits") (bin CB_Mul (v "t") (v "n_vocab")));
      decl u16p "dz" (bin CB_Add (v "dlogits") (bin CB_Mul (v "t") (v "n_vocab")));
      decl CT_U16 "m" (idx (v "z") (zi 0));
      for_sz "v" (zi 1) (v "n_vocab") [
        CS_If (call "p16_le_signed" [v "m"; idx (v "z") (v "v")])
          [set (v "m") (idx (v "z") (v "v"))] []
      ];
      for_sz "v" (zi 0) (v "n_vocab") [
        set (idx (v "dz") (v "v")) (call "p16_exp" [call "p16_sub" [idx (v "z") (v "v"); v "m"]])
      ];
      decl CT_U16 "S" (zi 0);
      CS_For (decl CT_Size "off" (zi 0))
             (bin CB_Lt (v "off") (v "n_vocab"))
             (add_eq (v "off") (zi 65536)) [
        decl CT_Size "len"
          (tern (bin CB_Lt (bin CB_Sub (v "n_vocab") (v "off")) (zi 65536))
                (bin CB_Sub (v "n_vocab") (v "off"))
                (zi 65536));
        set (v "S") (call "p16_add" [v "S"; call "ptlf_p16_sum_n_vec" [bin CB_Add (v "dz") (v "off"); v "len"]])
      ];
      for_sz "v" (zi 0) (v "n_vocab") [
        set (idx (v "dz") (v "v")) (call "p16_div" [idx (v "dz") (v "v"); v "S"])
      ];
      decl CT_I32 "y" (idx (v "targets") (v "t"));
      CS_If (bin CB_LAnd (bin CB_Ge (v "y") (zi 0)) (bin CB_Lt (cast CT_Size (v "y")) (v "n_vocab"))) [
        set (idx (v "losses") (v "t"))
          (call "p16_sub" [call "p16_ln" [v "S"]; call "p16_sub" [idx (v "z") (v "y"); v "m"]]);
        set (idx (v "dz") (v "y")) (call "p16_sub" [idx (v "dz") (v "y"); v "PTLF_ONE16"])
      ] [];
      for_sz "v" (zi 0) (v "n_vocab") [
        set (idx (v "dz") (v "v")) (call "p16_mul" [idx (v "dz") (v "v"); v "inv_nt"])
      ]
    ];
    decl CT_U16 "total_loss" (call "p16_sum_n" [v "losses"; v "n_tokens"]);
    free_e (v "losses");
    CS_Return (Some (call "p16_mul" [v "total_loss"; v "inv_nt"]))
  ].

(* CUDA INT8 Tensor Core / DP4A training GEMM dispatch (ptlf_cuda_proofs.v) *)
Definition fn_train_cuda_gemm : cdecl :=
  CD_IfDef "defined(PTLF_HAVE_CUDA)" [
    CD_StaticInlineFn CT_Int "ptlf_train_cuda_gemm"
      [(u16p, "dst"); (cu16p, "A"); (cu16p, "B");
       (CT_Size, "M"); (CT_Size, "N"); (CT_Size, "K")] [
      CS_If (bin CB_LOr (lnot (call "ptlf_cuda_enabled" []))
               (bin CB_LOr (bin CB_Eq (v "M") (zi 0))
                  (bin CB_LOr (bin CB_Eq (v "N") (zi 0)) (bin CB_Eq (v "K") (zi 0)))))
        [CS_Return (Some (zi 0))] [];
      cdecl_v CT_Size "nb" (bin CB_Div (bin CB_Add (v "K") (zi 31)) (zi 32));
      decl i8p "a_i8" (cast i8p (call "calloc" [bin CB_Mul (bin CB_Mul (v "M") (v "nb")) (zi 32); CE_Sizeof CT_I8]));
      decl u16p "a_sc" (calloc_u16 (bin CB_Mul (v "M") (v "nb")));
      decl i8p "b_i8" (cast i8p (call "calloc" [bin CB_Mul (bin CB_Mul (v "N") (v "nb")) (zi 32); CE_Sizeof CT_I8]));
      decl u16p "b_sc" (calloc_u16 (bin CB_Mul (v "N") (v "nb")));
      CS_If (bin CB_LOr (lnot (v "a_i8"))
               (bin CB_LOr (lnot (v "a_sc"))
                  (bin CB_LOr (lnot (v "b_i8")) (lnot (v "b_sc"))))) [
        free_e (v "a_i8"); free_e (v "a_sc"); free_e (v "b_i8"); free_e (v "b_sc");
        CS_Return (Some (zi 0))
      ] [];
      omp_for;
      for_sz "m" (zi 0) (v "M") [
        decl cu16p "a_row" (bin CB_Add (v "A") (bin CB_Mul (v "m") (v "K")));
        for_sz "b" (zi 0) (v "nb") [
          decl CT_Size "off" (bin CB_Mul (v "b") (zi 32));
          decl CT_Size "len"
            (tern (bin CB_Lt (bin CB_Sub (v "K") (v "off")) (zi 32))
                  (bin CB_Sub (v "K") (v "off")) (zi 32));
          decl CT_U16 "sc" (call "p16_max_r_vec" [bin CB_Add (v "a_row") (v "off"); v "len"]);
          set (idx (v "a_sc") (bin CB_Add (bin CB_Mul (v "m") (v "nb")) (v "b"))) (v "sc");
          decl i8p "dst_i8" (bin CB_Add (v "a_i8") (bin CB_Mul (bin CB_Add (bin CB_Mul (v "m") (v "nb")) (v "b")) (zi 32)));
          for_sz "i" (zi 0) (v "len") [
            decl m32_elem_t "q" (call "m32_quant_elem" [zi 7; v "sc"; idx (v "a_row") (bin CB_Add (v "off") (v "i"))]);
            set (idx (v "dst_i8") (v "i")) (call "ptlf_m32_elem_to_i8" [zi 7; v "q"])
          ]
        ]
      ];
      omp_for;
      for_sz "n" (zi 0) (v "N") [
        decl cu16p "b_row" (bin CB_Add (v "B") (bin CB_Mul (v "n") (v "K")));
        for_sz "b" (zi 0) (v "nb") [
          decl CT_Size "off" (bin CB_Mul (v "b") (zi 32));
          decl CT_Size "len"
            (tern (bin CB_Lt (bin CB_Sub (v "K") (v "off")) (zi 32))
                  (bin CB_Sub (v "K") (v "off")) (zi 32));
          decl CT_U16 "sc" (call "p16_max_r_vec" [bin CB_Add (v "b_row") (v "off"); v "len"]);
          set (idx (v "b_sc") (bin CB_Add (bin CB_Mul (v "n") (v "nb")) (v "b"))) (v "sc");
          decl i8p "dst_i8" (bin CB_Add (v "b_i8") (bin CB_Mul (bin CB_Add (bin CB_Mul (v "n") (v "nb")) (v "b")) (zi 32)));
          for_sz "i" (zi 0) (v "len") [
            decl m32_elem_t "q" (call "m32_quant_elem" [zi 7; v "sc"; idx (v "b_row") (bin CB_Add (v "off") (v "i"))]);
            set (idx (v "dst_i8") (v "i")) (call "ptlf_m32_elem_to_i8" [zi 7; v "q"])
          ]
        ]
      ];
      cdecl_v CT_U16 "p128" (call "p16_of_pos_int" [zi 128]);
      cdecl_v CT_U16 "p127" (call "p16_of_pos_int" [zi 127]);
      cdecl_v CT_U16 "unrot_scale"
        (call "p16_div" [call "p16_mul" [v "p128"; v "p128"]; call "p16_mul" [v "p127"; v "p127"]]);
      decl CT_Int "ok" (call "ptlf_cuda_train_gemm_run" [
        v "dst"; v "a_i8"; v "a_sc"; v "b_i8"; v "b_sc"; v "unrot_scale";
        cast CT_U32 (v "M"); cast CT_U32 (v "N"); cast CT_U32 (v "nb")
      ]);
      free_e (v "a_i8"); free_e (v "a_sc"); free_e (v "b_i8"); free_e (v "b_sc");
      CS_Return (Some (v "ok"))
    ]
  ] [
    CD_StaticInlineFn CT_Int "ptlf_train_cuda_gemm"
      [(u16p, "dst"); (cu16p, "A"); (cu16p, "B");
       (CT_Size, "M"); (CT_Size, "N"); (CT_Size, "K")] [
      CS_Expr (cast CT_Void (v "dst")); CS_Expr (cast CT_Void (v "A"));
      CS_Expr (cast CT_Void (v "B")); CS_Expr (cast CT_Void (v "M"));
      CS_Expr (cast CT_Void (v "N")); CS_Expr (cast CT_Void (v "K"));
      CS_Return (Some (zi 0))
    ]
  ].

(* AMX-INT8 training GEMM (ptlf_train_amx_moe_ssm.v) *)
Definition fn_train_amx_gemm : cdecl :=
  CD_IfDef amx_cond [
    CD_StaticInlineFn CT_Int "ptlf_train_amx_gemm"
      [(u16p, "dst"); (cu16p, "A"); (cu16p, "B");
       (CT_Size, "M"); (CT_Size, "N"); (CT_Size, "K")] [
      CS_If (call "ptlf_train_cuda_gemm" [v "dst"; v "A"; v "B"; v "M"; v "N"; v "K"])
        [CS_Return (Some (zi 1))] [];
      CS_If (bin CB_LOr (lnot (call "ptlf_amx_enable_once" []))
               (bin CB_LOr (bin CB_Eq (v "M") (zi 0))
                  (bin CB_LOr (bin CB_Eq (v "N") (zi 0)) (bin CB_Eq (v "K") (zi 0)))))
        [CS_Return (Some (zi 0))] [];
      cdecl_v CT_Size "M_pad" (bin CB_And (bin CB_Add (v "M") (zi 15)) (un CU_BitNot (cast CT_Size (zi 15))));
      cdecl_v CT_Size "N_pad" (bin CB_And (bin CB_Add (v "N") (zi 15)) (un CU_BitNot (cast CT_Size (zi 15))));
      cdecl_v CT_Size "nb" (bin CB_Div (bin CB_Add (v "K") (zi 31)) (zi 32));
      cdecl_v CT_Size "n_panels" (bin CB_Div (v "N_pad") (zi 16));
      decl u8p "a_u8" (cast u8p (call "calloc" [bin CB_Mul (bin CB_Mul (v "M_pad") (v "nb")) (zi 32); CE_Sizeof CT_U8]));
      decl u16p "a_sc" (calloc_u16 (bin CB_Mul (v "M_pad") (v "nb")));
      decl i8p "b_i8" (cast i8p (call "calloc" [bin CB_Mul (bin CB_Mul (v "N_pad") (v "nb")) (zi 32); CE_Sizeof CT_I8]));
      decl u16p "b_sc" (calloc_u16 (bin CB_Mul (v "N_pad") (v "nb")));
      decl i16p "b_qs" (cast i16p (call "calloc" [bin CB_Mul (v "N_pad") (v "nb"); CE_Sizeof CT_I16]));
      decl i8p "b_amx" (cast i8p (call "calloc" [bin CB_Mul (bin CB_Mul (v "n_panels") (v "nb")) (zi 512); CE_Sizeof CT_I8]));
      CS_If (bin CB_LOr (lnot (v "a_u8"))
               (bin CB_LOr (lnot (v "a_sc"))
                  (bin CB_LOr (lnot (v "b_i8"))
                     (bin CB_LOr (lnot (v "b_sc"))
                        (bin CB_LOr (lnot (v "b_qs")) (lnot (v "b_amx"))))))) [
        free_e (v "a_u8"); free_e (v "a_sc"); free_e (v "b_i8");
        free_e (v "b_sc"); free_e (v "b_qs"); free_e (v "b_amx");
        CS_Return (Some (zi 0))
      ] [];
      omp_for;
      for_sz "m" (zi 0) (v "M") [
        decl cu16p "a_row" (bin CB_Add (v "A") (bin CB_Mul (v "m") (v "K")));
        for_sz "b" (zi 0) (v "nb") [
          decl CT_Size "off" (bin CB_Mul (v "b") (zi 32));
          decl CT_Size "len"
            (tern (bin CB_Lt (bin CB_Sub (v "K") (v "off")) (zi 32))
                  (bin CB_Sub (v "K") (v "off")) (zi 32));
          decl CT_U16 "sc" (call "p16_max_r_vec" [bin CB_Add (v "a_row") (v "off"); v "len"]);
          set (idx (v "a_sc") (bin CB_Add (bin CB_Mul (v "b") (v "M_pad")) (v "m"))) (v "sc");
          decl u8p "dst_u8" (bin CB_Add (v "a_u8") (bin CB_Mul (bin CB_Add (bin CB_Mul (v "b") (v "M_pad")) (v "m")) (zi 32)));
          for_sz "i" (zi 0) (v "len") [
            decl m32_elem_t "q" (call "m32_quant_elem" [zi 7; v "sc"; idx (v "a_row") (bin CB_Add (v "off") (v "i"))]);
            set (idx (v "dst_u8") (v "i"))
              (cast CT_U8 (bin CB_Xor (cast CT_U8 (call "ptlf_m32_elem_to_i8" [zi 7; v "q"])) (zu 128)))
          ];
          for_sz "i" (v "len") (zi 32) [
            set (idx (v "dst_u8") (v "i")) (zu 128)
          ]
        ]
      ];
      omp_for;
      for_sz "n" (zi 0) (v "N") [
        decl cu16p "b_row" (bin CB_Add (v "B") (bin CB_Mul (v "n") (v "K")));
        for_sz "b" (zi 0) (v "nb") [
          decl CT_Size "off" (bin CB_Mul (v "b") (zi 32));
          decl CT_Size "len"
            (tern (bin CB_Lt (bin CB_Sub (v "K") (v "off")) (zi 32))
                  (bin CB_Sub (v "K") (v "off")) (zi 32));
          decl CT_U16 "sc" (call "p16_max_r_vec" [bin CB_Add (v "b_row") (v "off"); v "len"]);
          set (idx (v "b_sc") (bin CB_Add (bin CB_Mul (v "b") (v "N_pad")) (v "n"))) (v "sc");
          decl i8p "dst_i8" (bin CB_Add (v "b_i8") (bin CB_Mul (bin CB_Add (bin CB_Mul (v "b") (v "N_pad")) (v "n")) (zi 32)));
          decl CT_I32 "qsum" (zi 0);
          for_sz "i" (zi 0) (v "len") [
            decl m32_elem_t "q" (call "m32_quant_elem" [zi 7; v "sc"; idx (v "b_row") (bin CB_Add (v "off") (v "i"))]);
            decl CT_I8 "qi" (call "ptlf_m32_elem_to_i8" [zi 7; v "q"]);
            set (idx (v "dst_i8") (v "i")) (v "qi");
            add_eq (v "qsum") (cast CT_I32 (v "qi"))
          ];
          set (idx (v "b_qs") (bin CB_Add (bin CB_Mul (v "b") (v "N_pad")) (v "n"))) (cast CT_I16 (v "qsum"))
        ]
      ];
      omp_for;
      for_sz "panel" (zi 0) (v "n_panels") [
        for_sz "b" (zi 0) (v "nb") [
          stmt_call "ptlf_amx_pack_b16_k32"
            [bin CB_Add (v "b_amx") (bin CB_Mul (bin CB_Add (bin CB_Mul (v "panel") (v "nb")) (v "b")) (zi 512));
             bin CB_Add (v "b_i8") (bin CB_Mul (bin CB_Add (bin CB_Mul (v "b") (v "N_pad")) (bin CB_Mul (v "panel") (zi 16))) (zi 32));
             zi 32]
        ]
      ];
      cdecl_v CT_U16 "p128" (call "p16_of_pos_int" [zi 128]);
      cdecl_v CT_U16 "p127" (call "p16_of_pos_int" [zi 127]);
      cdecl_v CT_U16 "unrot_scale"
        (call "p16_div" [call "p16_mul" [v "p128"; v "p128"]; call "p16_mul" [v "p127"; v "p127"]]);
      CS_IfDef "defined(_OPENMP)" [CS_Pragma "omp parallel"] [];
      CS_Block [
        stmt_call "ptlf_amx_load_cfg_16x16_k32" [];
        CS_IfDef "defined(_OPENMP)" [CS_Pragma "omp for schedule(static)"] [];
        for_sz "panel" (zi 0) (v "n_panels") [
          decl CT_Size "n0" (bin CB_Mul (v "panel") (zi 16));
          CS_For (decl CT_Size "m0" (zi 0))
                 (bin CB_Lt (v "m0") (v "M_pad"))
                 (add_eq (v "m0") (zi 16)) [
            CS_DeclArr false false CT_I32 "acc_sum" [16%nat; 16%nat] None;
            CS_DeclArr false false CT_I32 "acc_q" [16%nat; 16%nat] None;
            stmt_call "memset" [v "acc_sum"; zi 0; CE_SizeofE (v "acc_sum")];
            stmt_call "memset" [v "acc_q"; zi 0; CE_SizeofE (v "acc_q")];
            for_sz "b" (zi 0) (v "nb") [
              CS_DeclArr false false CT_I32 "dots" [256%nat] None;
              stmt_call "ptlf_amx_dpbusd_16x16_k32"
                [v "dots";
                 bin CB_Add (v "a_u8") (bin CB_Mul (bin CB_Add (bin CB_Mul (v "b") (v "M_pad")) (v "m0")) (zi 32));
                 zi 32;
                 bin CB_Add (v "b_amx") (bin CB_Mul (bin CB_Add (bin CB_Mul (v "panel") (v "nb")) (v "b")) (zi 512))];
              CS_DeclArr false false CT_I32 "wqs7" [16%nat] None;
              decl ci16p "qs_ptr" (bin CB_Add (v "b_qs") (bin CB_Add (bin CB_Mul (v "b") (v "N_pad")) (v "n0")));
              for_int "ni" (zi 0) (zi 16) [
                set (idx (v "wqs7") (v "ni")) (bin CB_Shl (cast CT_I32 (idx (v "qs_ptr") (v "ni"))) (zi 7))
              ];
              stmt_call "ptlf_amx_merge_16x16_k32"
                [v "acc_sum"; v "acc_q"; v "dots";
                 bin CB_Add (v "b_sc") (bin CB_Add (bin CB_Mul (v "b") (v "N_pad")) (v "n0"));
                 v "wqs7";
                 bin CB_Add (v "a_sc") (bin CB_Add (bin CB_Mul (v "b") (v "M_pad")) (v "m0"))]
            ];
            for_sz "mi" (zi 0) (zi 16) [
              CS_If (bin CB_Ge (bin CB_Add (v "m0") (v "mi")) (v "M")) [CS_Break] [];
              decl u16p "dst_row" (bin CB_Add (bin CB_Add (v "dst") (bin CB_Mul (bin CB_Add (v "m0") (v "mi")) (v "N"))) (v "n0"));
              for_sz "ni" (zi 0) (zi 16) [
                CS_If (bin CB_Ge (bin CB_Add (v "n0") (v "ni")) (v "N")) [CS_Break] [];
                decl acc_t "acc" (CE_InitList [idx (idx (v "acc_sum") (v "mi")) (v "ni"); idx (idx (v "acc_q") (v "mi")) (v "ni")]);
                set (idx (v "dst_row") (v "ni")) (call "p16_mul" [v "unrot_scale"; call "ptlf_acc_finish" [v "acc"]])
              ]
            ]
          ]
        ]
      ];
      free_e (v "a_u8"); free_e (v "a_sc"); free_e (v "b_i8");
      free_e (v "b_sc"); free_e (v "b_qs"); free_e (v "b_amx");
      CS_Return (Some (zi 1))
    ]
  ] [
    CD_StaticInlineFn CT_Int "ptlf_train_amx_gemm"
      [(u16p, "dst"); (cu16p, "A"); (cu16p, "B");
       (CT_Size, "M"); (CT_Size, "N"); (CT_Size, "K")] [
      CS_Return (Some (call "ptlf_train_cuda_gemm" [v "dst"; v "A"; v "B"; v "M"; v "N"; v "K"]))
    ]
  ].

(* GEMM backward *)
Definition fn_gemm_bwd_x : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_p16_gemm_bwd_x"
    [(u16p, "dX"); (cu16p, "dY"); (cu16p, "W");
     (CT_Size, "n_tokens"); (CT_Size, "n_rows"); (CT_Size, "n_cols")] [
    CS_IfDef "defined(PTLF_HAVE_CUDA)" [
      CS_If (bin CB_LAnd (bin CB_Gt (v "n_tokens") (zi 0))
               (bin CB_LAnd (bin CB_Gt (v "n_rows") (zi 0))
                  (bin CB_LAnd (bin CB_Gt (v "n_cols") (zi 0)) (call "ptlf_cuda_enabled" [])))) [
        decl u16p "W_T" (malloc_u16 (bin CB_Mul (v "n_cols") (v "n_rows")));
        CS_If (v "W_T") [
          omp_for;
          for_sz "c" (zi 0) (v "n_cols") [
            decl u16p "wt_row" (bin CB_Add (v "W_T") (bin CB_Mul (v "c") (v "n_rows")));
            for_sz "r" (zi 0) (v "n_rows") [
              set (idx (v "wt_row") (v "r")) (idx (v "W") (bin CB_Add (bin CB_Mul (v "r") (v "n_cols")) (v "c")))
            ]
          ];
          decl CT_Int "ok" (call "ptlf_train_amx_gemm" [v "dX"; v "dY"; v "W_T"; v "n_tokens"; v "n_cols"; v "n_rows"]);
          stmt_call "free" [v "W_T"];
          CS_If (v "ok") [CS_Return None] []
        ] []
      ] []
    ] [];
    CS_IfDef amx_cond [
      CS_If (bin CB_LAnd (bin CB_Gt (v "n_tokens") (zi 0))
               (bin CB_LAnd (bin CB_Gt (v "n_rows") (zi 0))
                  (bin CB_LAnd (bin CB_Gt (v "n_cols") (zi 0)) (call "ptlf_amx_enable_once" [])))) [
        decl u16p "W_T" (malloc_u16 (bin CB_Mul (v "n_cols") (v "n_rows")));
        CS_If (v "W_T") [
          omp_for;
          for_sz "c" (zi 0) (v "n_cols") [
            decl u16p "wt_row" (bin CB_Add (v "W_T") (bin CB_Mul (v "c") (v "n_rows")));
            for_sz "r" (zi 0) (v "n_rows") [
              set (idx (v "wt_row") (v "r")) (idx (v "W") (bin CB_Add (bin CB_Mul (v "r") (v "n_cols")) (v "c")))
            ]
          ];
          decl CT_Int "ok" (call "ptlf_train_amx_gemm" [v "dX"; v "dY"; v "W_T"; v "n_tokens"; v "n_cols"; v "n_rows"]);
          free_e (v "W_T");
          CS_If (v "ok") [CS_Return None] []
        ] []
      ] []
    ] [];
    for_sz "t" (zi 0) (v "n_tokens") [
      decl cu16p "dy_t" (bin CB_Add (v "dY") (bin CB_Mul (v "t") (v "n_rows")));
      decl u16p "dx_t" (bin CB_Add (v "dX") (bin CB_Mul (v "t") (v "n_cols")));
      stmt_call "memset" [v "dx_t"; zi 0; bin CB_Mul (v "n_cols") (CE_Sizeof CT_U16)];
      omp_for;
      CS_For (decl CT_Size "c0" (zi 0))
             (bin CB_Lt (v "c0") (v "n_cols"))
             (add_eq (v "c0") (zi 64)) [
        decl CT_Size "len"
          (tern (bin CB_Lt (bin CB_Sub (v "n_cols") (v "c0")) (zi 64))
                (bin CB_Sub (v "n_cols") (v "c0"))
                (zi 64));
        CS_DeclArr false false CT_U16 "acc" [64%nat] None;
        stmt_call "memset" [v "acc"; zi 0; CE_SizeofE (v "acc")];
        for_sz "r" (zi 0) (v "n_rows") [
          decl CT_U16 "dy" (idx (v "dy_t") (v "r"));
          CS_If (bin CB_Eq (call "p16_code_r" [v "dy"]) (zi 0)) [CS_Continue] [];
          decl cu16p "wr" (bin CB_Add (bin CB_Add (v "W") (bin CB_Mul (v "r") (v "n_cols"))) (v "c0"));
          for_sz "i" (zi 0) (v "len") [
            set (idx (v "acc") (v "i"))
              (call "p16_add" [idx (v "acc") (v "i"); call "p16_mul" [v "dy"; idx (v "wr") (v "i")]])
          ]
        ];
        stmt_call "memcpy" [bin CB_Add (v "dx_t") (v "c0"); v "acc"; bin CB_Mul (v "len") (CE_Sizeof CT_U16)]
      ]
    ]
  ].

Definition fn_gemm_bwd_w : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_p16_gemm_bwd_w"
    [(u16p, "dW"); (cu16p, "dY"); (cu16p, "X");
     (CT_Size, "n_tokens"); (CT_Size, "n_rows"); (CT_Size, "n_cols")] [
    CS_IfDef "defined(PTLF_HAVE_CUDA)" [
      CS_If (bin CB_LAnd (bin CB_Gt (v "n_tokens") (zi 0))
               (bin CB_LAnd (bin CB_Gt (v "n_rows") (zi 0))
                  (bin CB_LAnd (bin CB_Gt (v "n_cols") (zi 0)) (call "ptlf_cuda_enabled" [])))) [
        decl u16p "dY_T" (malloc_u16 (bin CB_Mul (v "n_rows") (v "n_tokens")));
        decl u16p "X_T" (malloc_u16 (bin CB_Mul (v "n_cols") (v "n_tokens")));
        CS_If (bin CB_LAnd (v "dY_T") (v "X_T")) [
          omp_for;
          for_sz "r" (zi 0) (v "n_rows") [
            decl u16p "dy_tr" (bin CB_Add (v "dY_T") (bin CB_Mul (v "r") (v "n_tokens")));
            for_sz "t" (zi 0) (v "n_tokens") [
              set (idx (v "dy_tr") (v "t")) (idx (v "dY") (bin CB_Add (bin CB_Mul (v "t") (v "n_rows")) (v "r")))
            ]
          ];
          omp_for;
          for_sz "c" (zi 0) (v "n_cols") [
            decl u16p "x_tc" (bin CB_Add (v "X_T") (bin CB_Mul (v "c") (v "n_tokens")));
            for_sz "t" (zi 0) (v "n_tokens") [
              set (idx (v "x_tc") (v "t")) (idx (v "X") (bin CB_Add (bin CB_Mul (v "t") (v "n_cols")) (v "c")))
            ]
          ];
          decl CT_Int "ok" (call "ptlf_train_amx_gemm" [v "dW"; v "dY_T"; v "X_T"; v "n_rows"; v "n_cols"; v "n_tokens"]);
          stmt_call "free" [v "dY_T"];
          stmt_call "free" [v "X_T"];
          CS_If (v "ok") [CS_Return None] []
        ] [
          stmt_call "free" [v "dY_T"];
          stmt_call "free" [v "X_T"]
        ]
      ] []
    ] [];
    CS_IfDef amx_cond [
      CS_If (bin CB_LAnd (bin CB_Gt (v "n_tokens") (zi 0))
               (bin CB_LAnd (bin CB_Gt (v "n_rows") (zi 0))
                  (bin CB_LAnd (bin CB_Gt (v "n_cols") (zi 0)) (call "ptlf_amx_enable_once" [])))) [
        decl u16p "dY_T" (malloc_u16 (bin CB_Mul (v "n_rows") (v "n_tokens")));
        decl u16p "X_T" (malloc_u16 (bin CB_Mul (v "n_cols") (v "n_tokens")));
        CS_If (bin CB_LAnd (v "dY_T") (v "X_T")) [
          omp_for;
          for_sz "r" (zi 0) (v "n_rows") [
            decl u16p "dy_tr" (bin CB_Add (v "dY_T") (bin CB_Mul (v "r") (v "n_tokens")));
            for_sz "t" (zi 0) (v "n_tokens") [
              set (idx (v "dy_tr") (v "t")) (idx (v "dY") (bin CB_Add (bin CB_Mul (v "t") (v "n_rows")) (v "r")))
            ]
          ];
          omp_for;
          for_sz "c" (zi 0) (v "n_cols") [
            decl u16p "x_tc" (bin CB_Add (v "X_T") (bin CB_Mul (v "c") (v "n_tokens")));
            for_sz "t" (zi 0) (v "n_tokens") [
              set (idx (v "x_tc") (v "t")) (idx (v "X") (bin CB_Add (bin CB_Mul (v "t") (v "n_cols")) (v "c")))
            ]
          ];
          decl CT_Int "ok" (call "ptlf_train_amx_gemm" [v "dW"; v "dY_T"; v "X_T"; v "n_rows"; v "n_cols"; v "n_tokens"]);
          free_e (v "dY_T"); free_e (v "X_T");
          CS_If (v "ok") [CS_Return None] []
        ] [
          free_e (v "dY_T"); free_e (v "X_T")
        ]
      ] []
    ] [];
    omp_for;
    for_sz "r" (zi 0) (v "n_rows") [
      decl u16p "dw_row" (bin CB_Add (v "dW") (bin CB_Mul (v "r") (v "n_cols")));
      stmt_call "memset" [v "dw_row"; zi 0; bin CB_Mul (v "n_cols") (CE_Sizeof CT_U16)];
      for_sz "t" (zi 0) (v "n_tokens") [
        decl CT_U16 "dy" (idx (v "dY") (bin CB_Add (bin CB_Mul (v "t") (v "n_rows")) (v "r")));
        CS_If (bin CB_Eq (call "p16_code_r" [v "dy"]) (zi 0)) [CS_Continue] [];
        decl cu16p "xt" (bin CB_Add (v "X") (bin CB_Mul (v "t") (v "n_cols")));
        for_sz "c" (zi 0) (v "n_cols") [
          set (idx (v "dw_row") (v "c"))
            (call "p16_add" [idx (v "dw_row") (v "c"); call "p16_mul" [v "dy"; idx (v "xt") (v "c")]])
        ]
      ]
    ]
  ].

(* RMSNorm forward/backward *)
Definition fn_rmsnorm_fwd_save : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_p16_rmsnorm_fwd_save"
    [(u16p, "dst"); (u16p, "irms_out"); (cu16p, "x"); (cu16p, "gamma");
     (CT_U16, "eps"); (CT_Size, "n_tokens"); (CT_Size, "n_cols")] [
    cdecl_v CT_U16 "n_p16" (call "p16_of_pos_int" [cast CT_I32 (v "n_cols")]);
    for_sz "t" (zi 0) (v "n_tokens") [
      decl cu16p "px" (bin CB_Add (v "x") (bin CB_Mul (v "t") (v "n_cols")));
      decl u16p "pd" (bin CB_Add (v "dst") (bin CB_Mul (v "t") (v "n_cols")));
      decl u16p "sq" (malloc_u16 (v "n_cols"));
      stmt_call "ptlf_p16_mul_vec" [v "sq"; v "px"; v "px"; v "n_cols"];
      decl CT_U16 "mean_sq" (call "p16_div" [call "p16_sum_n" [v "sq"; v "n_cols"]; v "n_p16"]);
      free_e (v "sq");
      decl CT_U16 "irms" (call "p16_rsqrt" [call "p16_add" [v "mean_sq"; v "eps"]]);
      set (idx (v "irms_out") (v "t")) (v "irms");
      for_sz "i" (zi 0) (v "n_cols") [
        set (idx (v "pd") (v "i")) (call "p16_mul" [idx (v "px") (v "i"); v "irms"])
      ];
      CS_If (v "gamma") [stmt_call "ptlf_p16_mul_vec" [v "pd"; v "pd"; v "gamma"; v "n_cols"]] []
    ]
  ].

Definition fn_rmsnorm_bwd : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_p16_rmsnorm_bwd"
    [(u16p, "dx"); (u16p, "dgamma"); (cu16p, "dy"); (cu16p, "x");
     (cu16p, "gamma"); (cu16p, "irms"); (CT_Size, "n_tokens"); (CT_Size, "n_cols")] [
    cdecl_v CT_U16 "n_p16" (call "p16_of_pos_int" [cast CT_I32 (v "n_cols")]);
    CS_If (v "dgamma")
      [stmt_call "memset" [v "dgamma"; zi 0; bin CB_Mul (v "n_cols") (CE_Sizeof CT_U16)]] [];
    decl u16p "u" (malloc_u16 (v "n_cols"));
    decl u16p "g" (malloc_u16 (v "n_cols"));
    decl u16p "gu" (malloc_u16 (v "n_cols"));
    for_sz "t" (zi 0) (v "n_tokens") [
      decl cu16p "px" (bin CB_Add (v "x") (bin CB_Mul (v "t") (v "n_cols")));
      decl cu16p "pdy" (bin CB_Add (v "dy") (bin CB_Mul (v "t") (v "n_cols")));
      decl u16p "pdx" (bin CB_Add (v "dx") (bin CB_Mul (v "t") (v "n_cols")));
      decl CT_U16 "ir" (idx (v "irms") (v "t"));
      for_sz "i" (zi 0) (v "n_cols") [
        set (idx (v "u") (v "i")) (call "p16_mul" [idx (v "px") (v "i"); v "ir"]);
        CS_If (v "dgamma") [
          set (idx (v "dgamma") (v "i"))
            (call "p16_add" [idx (v "dgamma") (v "i"); call "p16_mul" [idx (v "pdy") (v "i"); idx (v "u") (v "i")]])
        ] [];
        set (idx (v "g") (v "i"))
          (tern (v "gamma") (call "p16_mul" [idx (v "pdy") (v "i"); idx (v "gamma") (v "i")]) (idx (v "pdy") (v "i")));
        set (idx (v "gu") (v "i")) (call "p16_mul" [idx (v "g") (v "i"); idx (v "u") (v "i")])
      ];
      decl CT_U16 "dot_gu" (call "p16_div" [call "p16_sum_n" [v "gu"; v "n_cols"]; v "n_p16"]);
      for_sz "i" (zi 0) (v "n_cols") [
        set (idx (v "pdx") (v "i"))
          (call "p16_mul" [v "ir"; call "p16_sub" [idx (v "g") (v "i"); call "p16_mul" [idx (v "u") (v "i"); v "dot_gu"]]])
      ]
    ];
    free_e (v "u");
    free_e (v "g");
    free_e (v "gu")
  ].

Definition fn_rmsnorm_head_fwd_save : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_p16_rmsnorm_head_fwd_save"
    [(u16p, "dst"); (u16p, "irms_out"); (cu16p, "x"); (cu16p, "gamma");
     (CT_U16, "eps"); (CT_Size, "n_tokens"); (CT_Size, "n_head"); (CT_Size, "head_dim")] [
    stmt_call "ptlf_p16_rmsnorm_fwd_save"
      [v "dst"; v "irms_out"; v "x"; v "gamma"; v "eps"; bin CB_Mul (v "n_tokens") (v "n_head"); v "head_dim"]
  ].

Definition fn_rmsnorm_head_bwd : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_p16_rmsnorm_head_bwd"
    [(u16p, "dx"); (u16p, "dgamma"); (cu16p, "dy"); (cu16p, "x");
     (cu16p, "gamma"); (cu16p, "irms"); (CT_Size, "n_tokens"); (CT_Size, "n_head"); (CT_Size, "head_dim")] [
    stmt_call "ptlf_p16_rmsnorm_bwd"
      [v "dx"; v "dgamma"; v "dy"; v "x"; v "gamma"; v "irms"; bin CB_Mul (v "n_tokens") (v "n_head"); v "head_dim"]
  ].

(* RoPE angles + forward/backward *)
Definition fn_fill_rope_angles : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_train_fill_rope_angles"
    [(u16p, "angles"); (CT_I32, "pos"); (CT_Int, "head_dim"); (CT_U16, "freq_base_p16")] [
    cdecl_v CT_U16 "ln_base" (call "p16_ln" [v "freq_base_p16"]);
    cdecl_v CT_U16 "hd_p16" (call "p16_of_pos_int" [v "head_dim"]);
    cdecl_v CT_U16 "pos_p16" (tern (bin CB_Eq (v "pos") (zi 0)) (zi 0) (call "p16_of_pos_int" [v "pos"]));
    CS_For (decl CT_Int "i" (zi 0))
           (bin CB_Lt (v "i") (v "head_dim"))
           (add_eq (v "i") (zi 2)) [
      decl CT_U16 "exp_arg"
        (tern (bin CB_Eq (v "i") (zi 0))
              (zi 0)
              (call "p16_neg" [call "p16_mul" [v "ln_base"; call "p16_div" [call "p16_of_pos_int" [v "i"]; v "hd_p16"]]]));
      decl CT_U16 "inv_freq"
        (tern (bin CB_Eq (v "i") (zi 0)) (v "PTLF_ONE16") (call "p16_exp" [v "exp_arg"]));
      decl CT_U16 "theta" (call "p16_mul" [v "pos_p16"; v "inv_freq"]);
      decl CT_U16 "s" (zi 0);
      decl CT_U16 "c" (v "PTLF_ONE16");
      stmt_call "p16_sincos" [v "theta"; addr (v "s"); addr (v "c")];
      set (idx (v "angles") (v "i")) (v "c");
      set (idx (v "angles") (bin CB_Add (v "i") (zi 1))) (v "s")
    ]
  ].

Definition fn_fill_rope_angles_ex : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_train_fill_rope_angles_ex"
    [(u16p, "angles"); (CT_I32, "pos"); (CT_Int, "head_dim"); (CT_U16, "freq_base_p16");
     (cu32p, "rope_step"); (cu16p, "sin_qtr")] [
    CS_If (bin CB_LAnd (bin CB_Ne (v "rope_step") (v "NULL")) (bin CB_Ne (v "sin_qtr") (v "NULL"))) [
      decl CT_Int "half" (bin CB_Div (v "head_dim") (zi 2));
      decl CT_U32 "pos_u" (cast CT_U32 (v "pos"));
      for_int "j" (zi 0) (v "half") [
        decl CT_U32 "ang" (bin CB_Mul (v "pos_u") (idx (v "rope_step") (v "j")));
        stmt_call "ptlf_bam_sincos_p16"
          [v "ang"; v "sin_qtr";
           addr (idx (v "angles") (bin CB_Mul (zi 2) (v "j")));
           addr (idx (v "angles") (bin CB_Add (bin CB_Mul (zi 2) (v "j")) (zi 1)))]
      ];
      CS_Return None
    ] [];
    stmt_call "ptlf_train_fill_rope_angles" [v "angles"; v "pos"; v "head_dim"; v "freq_base_p16"]
  ].

Definition fn_rope_fwd_ex : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_p16_rope_fwd_ex"
    [(u16p, "dst"); (cu16p, "x"); (ci32p, "pos");
     (CT_Int, "head_dim"); (CT_Int, "n_heads"); (CT_U16, "freq_base_p16");
     (CT_Int, "rope_type"); (CT_Size, "n_tokens");
     (cu32p, "rope_step"); (cu16p, "sin_qtr")] [
    decl u16p "angles" (malloc_u16 (cast CT_Size (v "head_dim")));
    for_sz "t" (zi 0) (v "n_tokens") [
      stmt_call "ptlf_train_fill_rope_angles_ex"
        [v "angles"; idx (v "pos") (v "t"); v "head_dim"; v "freq_base_p16"; v "rope_step"; v "sin_qtr"];
      for_int "h" (zi 0) (v "n_heads") [
        decl cu16p "xh"
          (bin CB_Add (v "x")
            (bin CB_Mul (bin CB_Add (bin CB_Mul (v "t") (cast CT_Size (v "n_heads"))) (cast CT_Size (v "h")))
                        (cast CT_Size (v "head_dim"))));
        decl u16p "dh"
          (bin CB_Add (v "dst")
            (bin CB_Mul (bin CB_Add (bin CB_Mul (v "t") (cast CT_Size (v "n_heads"))) (cast CT_Size (v "h")))
                        (cast CT_Size (v "head_dim"))));
        CS_If (bin CB_Eq (v "rope_type") (zi 2)) [
          decl CT_Int "half" (bin CB_Div (v "head_dim") (zi 2));
          for_int "i" (zi 0) (v "half") [
            decl CT_U16 "c" (idx (v "angles") (bin CB_Mul (zi 2) (v "i")));
            decl CT_U16 "s" (idx (v "angles") (bin CB_Add (bin CB_Mul (zi 2) (v "i")) (zi 1)));
            decl CT_U16 "x0" (idx (v "xh") (v "i"));
            decl CT_U16 "x1" (idx (v "xh") (bin CB_Add (v "i") (v "half")));
            set (idx (v "dh") (v "i"))
              (call "p16_sub" [call "p16_mul" [v "x0"; v "c"]; call "p16_mul" [v "x1"; v "s"]]);
            set (idx (v "dh") (bin CB_Add (v "i") (v "half")))
              (call "p16_add" [call "p16_mul" [v "x0"; v "s"]; call "p16_mul" [v "x1"; v "c"]])
          ]
        ] [
          stmt_call "vk_rope" [v "dh"; v "angles"; v "xh"; cast CT_Size (v "head_dim")]
        ]
      ]
    ];
    free_e (v "angles")
  ].

Definition fn_rope_bwd_ex : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_p16_rope_bwd_ex"
    [(u16p, "dx"); (cu16p, "dy"); (ci32p, "pos");
     (CT_Int, "head_dim"); (CT_Int, "n_heads"); (CT_U16, "freq_base_p16");
     (CT_Int, "rope_type"); (CT_Size, "n_tokens");
     (cu32p, "rope_step"); (cu16p, "sin_qtr")] [
    decl u16p "angles" (malloc_u16 (cast CT_Size (v "head_dim")));
    for_sz "t" (zi 0) (v "n_tokens") [
      stmt_call "ptlf_train_fill_rope_angles_ex"
        [v "angles"; idx (v "pos") (v "t"); v "head_dim"; v "freq_base_p16"; v "rope_step"; v "sin_qtr"];
      for_int "h" (zi 0) (v "n_heads") [
        decl cu16p "yh"
          (bin CB_Add (v "dy")
            (bin CB_Mul (bin CB_Add (bin CB_Mul (v "t") (cast CT_Size (v "n_heads"))) (cast CT_Size (v "h")))
                        (cast CT_Size (v "head_dim"))));
        decl u16p "xh"
          (bin CB_Add (v "dx")
            (bin CB_Mul (bin CB_Add (bin CB_Mul (v "t") (cast CT_Size (v "n_heads"))) (cast CT_Size (v "h")))
                        (cast CT_Size (v "head_dim"))));
        CS_If (bin CB_Eq (v "rope_type") (zi 2)) [
          decl CT_Int "half" (bin CB_Div (v "head_dim") (zi 2));
          for_int "i" (zi 0) (v "half") [
            decl CT_U16 "c" (idx (v "angles") (bin CB_Mul (zi 2) (v "i")));
            decl CT_U16 "s" (idx (v "angles") (bin CB_Add (bin CB_Mul (zi 2) (v "i")) (zi 1)));
            decl CT_U16 "y0" (idx (v "yh") (v "i"));
            decl CT_U16 "y1" (idx (v "yh") (bin CB_Add (v "i") (v "half")));
            set (idx (v "xh") (v "i"))
              (call "p16_add" [call "p16_mul" [v "y0"; v "c"]; call "p16_mul" [v "y1"; v "s"]]);
            set (idx (v "xh") (bin CB_Add (v "i") (v "half")))
              (call "p16_sub" [call "p16_mul" [v "y1"; v "c"]; call "p16_mul" [v "y0"; v "s"]])
          ]
        ] [
          for_int "i" (zi 0) (bin CB_Div (v "head_dim") (zi 2)) [
            decl CT_U16 "c" (idx (v "angles") (bin CB_Mul (zi 2) (v "i")));
            decl CT_U16 "s" (idx (v "angles") (bin CB_Add (bin CB_Mul (zi 2) (v "i")) (zi 1)));
            decl CT_U16 "y0" (idx (v "yh") (bin CB_Mul (zi 2) (v "i")));
            decl CT_U16 "y1" (idx (v "yh") (bin CB_Add (bin CB_Mul (zi 2) (v "i")) (zi 1)));
            set (idx (v "xh") (bin CB_Mul (zi 2) (v "i")))
              (call "p16_add" [call "p16_mul" [v "y0"; v "c"]; call "p16_mul" [v "y1"; v "s"]]);
            set (idx (v "xh") (bin CB_Add (bin CB_Mul (zi 2) (v "i")) (zi 1)))
              (call "p16_sub" [call "p16_mul" [v "y1"; v "c"]; call "p16_mul" [v "y0"; v "s"]])
          ]
        ]
      ]
    ];
    free_e (v "angles")
  ].

Definition fn_rope_fwd : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_p16_rope_fwd"
    [(u16p, "dst"); (cu16p, "x"); (ci32p, "pos");
     (CT_Int, "head_dim"); (CT_Int, "n_heads"); (CT_U16, "freq_base_p16");
     (CT_Int, "rope_type"); (CT_Size, "n_tokens")] [
    stmt_call "ptlf_p16_rope_fwd_ex"
      [v "dst"; v "x"; v "pos"; v "head_dim"; v "n_heads"; v "freq_base_p16";
       v "rope_type"; v "n_tokens"; v "NULL"; v "NULL"]
  ].

Definition fn_rope_bwd : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_p16_rope_bwd"
    [(u16p, "dx"); (cu16p, "dy"); (ci32p, "pos");
     (CT_Int, "head_dim"); (CT_Int, "n_heads"); (CT_U16, "freq_base_p16");
     (CT_Int, "rope_type"); (CT_Size, "n_tokens")] [
    decl u16p "angles" (malloc_u16 (cast CT_Size (v "head_dim")));
    for_sz "t" (zi 0) (v "n_tokens") [
      stmt_call "ptlf_train_fill_rope_angles" [v "angles"; idx (v "pos") (v "t"); v "head_dim"; v "freq_base_p16"];
      for_int "h" (zi 0) (v "n_heads") [
        decl cu16p "yh"
          (bin CB_Add (v "dy")
            (bin CB_Mul (bin CB_Add (bin CB_Mul (v "t") (cast CT_Size (v "n_heads"))) (cast CT_Size (v "h")))
                        (cast CT_Size (v "head_dim"))));
        decl u16p "xh"
          (bin CB_Add (v "dx")
            (bin CB_Mul (bin CB_Add (bin CB_Mul (v "t") (cast CT_Size (v "n_heads"))) (cast CT_Size (v "h")))
                        (cast CT_Size (v "head_dim"))));
        CS_If (bin CB_Eq (v "rope_type") (zi 2)) [
          decl CT_Int "half" (bin CB_Div (v "head_dim") (zi 2));
          for_int "i" (zi 0) (v "half") [
            decl CT_U16 "c" (idx (v "angles") (bin CB_Mul (zi 2) (v "i")));
            decl CT_U16 "s" (idx (v "angles") (bin CB_Add (bin CB_Mul (zi 2) (v "i")) (zi 1)));
            decl CT_U16 "y0" (idx (v "yh") (v "i"));
            decl CT_U16 "y1" (idx (v "yh") (bin CB_Add (v "i") (v "half")));
            set (idx (v "xh") (v "i"))
              (call "p16_add" [call "p16_mul" [v "y0"; v "c"]; call "p16_mul" [v "y1"; v "s"]]);
            set (idx (v "xh") (bin CB_Add (v "i") (v "half")))
              (call "p16_sub" [call "p16_mul" [v "y1"; v "c"]; call "p16_mul" [v "y0"; v "s"]])
          ]
        ] [
          CS_For (decl CT_Int "i" (zi 0))
                 (bin CB_Lt (bin CB_Add (v "i") (zi 1)) (v "head_dim"))
                 (add_eq (v "i") (zi 2)) [
            decl CT_U16 "c" (idx (v "angles") (v "i"));
            decl CT_U16 "s" (idx (v "angles") (bin CB_Add (v "i") (zi 1)));
            decl CT_U16 "y0" (idx (v "yh") (v "i"));
            decl CT_U16 "y1" (idx (v "yh") (bin CB_Add (v "i") (zi 1)));
            set (idx (v "xh") (v "i"))
              (call "p16_add" [call "p16_mul" [v "y0"; v "c"]; call "p16_mul" [v "y1"; v "s"]]);
            set (idx (v "xh") (bin CB_Add (v "i") (zi 1)))
              (call "p16_sub" [call "p16_mul" [v "y1"; v "c"]; call "p16_mul" [v "y0"; v "s"]])
          ]
        ]
      ]
    ];
    free_e (v "angles")
  ].

(* SwiGLU backward *)
Definition fn_swiglu_bwd : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_p16_swiglu_bwd"
    [(u16p, "dgate"); (u16p, "dup"); (cu16p, "dh");
     (cu16p, "gate"); (cu16p, "up"); (CT_Size, "n")] [
    for_sz "i" (zi 0) (v "n") [
      decl CT_U16 "g" (idx (v "gate") (v "i"));
      decl CT_U16 "u" (idx (v "up") (v "i"));
      decl CT_U16 "d" (idx (v "dh") (v "i"));
      decl CT_U16 "sig" (call "p16_sigmoid" [v "g"]);
      decl CT_U16 "sil" (call "p16_mul" [v "g"; v "sig"]);
      decl CT_U16 "dsil"
        (call "p16_mul" [v "sig"; call "p16_add" [v "PTLF_ONE16"; call "p16_mul" [v "g"; call "p16_sub" [v "PTLF_ONE16"; v "sig"]]]]);
      set (idx (v "dup") (v "i")) (call "p16_mul" [v "d"; v "sil"]);
      set (idx (v "dgate") (v "i")) (call "p16_mul" [v "d"; call "p16_mul" [v "u"; v "dsil"]])
    ]
  ].

(* Causal GQA attention forward/backward *)
Definition fn_causal_attn_fwd : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_p16_causal_attn_fwd"
    [(u16p, "out"); (u16p, "probs_out");
     (cu16p, "q"); (cu16p, "k"); (cu16p, "v");
     (CT_Int, "n_head"); (CT_Int, "n_head_kv"); (CT_Int, "head_dim");
     (CT_U16, "attn_scale"); (CT_Size, "n_tokens")] [
    cdecl_v CT_Int "q_dim" (bin CB_Mul (v "n_head") (v "head_dim"));
    cdecl_v CT_Int "kv_dim" (bin CB_Mul (v "n_head_kv") (v "head_dim"));
    cdecl_v CT_Int "n_rep" (bin CB_Div (v "n_head") (v "n_head_kv"));
    stmt_call "memset"
      [v "probs_out"; zi 0;
       bin CB_Mul (bin CB_Mul (bin CB_Mul (cast CT_Size (v "n_head")) (v "n_tokens")) (v "n_tokens")) (CE_Sizeof CT_U16)];
    omp_for;
    for_int "h" (zi 0) (v "n_head") [
      cdecl_v CT_Int "h_kv" (bin CB_Div (v "h") (v "n_rep"));
      decl u16p "ph_base"
        (bin CB_Add (v "probs_out") (bin CB_Mul (bin CB_Mul (cast CT_Size (v "h")) (v "n_tokens")) (v "n_tokens")));
      decl u16p "tmp_c" (malloc_u16 (v "n_tokens"));
      for_sz "t" (zi 0) (v "n_tokens") [
        decl cu16p "qt"
          (bin CB_Add (bin CB_Add (v "q") (bin CB_Mul (v "t") (cast CT_Size (v "q_dim"))))
                      (bin CB_Mul (cast CT_Size (v "h")) (cast CT_Size (v "head_dim"))));
        decl u16p "pt" (bin CB_Add (v "ph_base") (bin CB_Mul (v "t") (v "n_tokens")));
        decl CT_Size "len" (bin CB_Add (v "t") (zi 1));
        for_sz "s" (zi 0) (v "len") [
          decl cu16p "ks"
            (bin CB_Add (bin CB_Add (v "k") (bin CB_Mul (v "s") (cast CT_Size (v "kv_dim"))))
                        (bin CB_Mul (cast CT_Size (v "h_kv")) (cast CT_Size (v "head_dim"))));
          set (idx (v "pt") (v "s"))
            (call "p16_mul" [v "attn_scale"; call "ptlf_p16_dot_vec" [v "qt"; v "ks"; cast CT_Size (v "head_dim")]])
        ];
        stmt_call "vk_softmax" [v "pt"; v "pt"; v "len"];
        decl u16p "oh"
          (bin CB_Add (bin CB_Add (v "out") (bin CB_Mul (v "t") (cast CT_Size (v "q_dim"))))
                      (bin CB_Mul (cast CT_Size (v "h")) (cast CT_Size (v "head_dim"))));
        for_int "i" (zi 0) (v "head_dim") [
          for_sz "s" (zi 0) (v "len") [
            decl cu16p "vs"
              (bin CB_Add (bin CB_Add (v "v") (bin CB_Mul (v "s") (cast CT_Size (v "kv_dim"))))
                          (bin CB_Mul (cast CT_Size (v "h_kv")) (cast CT_Size (v "head_dim"))));
            set (idx (v "tmp_c") (v "s")) (call "p16_mul" [idx (v "pt") (v "s"); idx (v "vs") (v "i")])
          ];
          set (idx (v "oh") (v "i")) (call "p16_sum_n" [v "tmp_c"; v "len"])
        ]
      ];
      free_e (v "tmp_c")
    ]
  ].

Definition fn_causal_attn_bwd : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_p16_causal_attn_bwd"
    [(u16p, "dq"); (u16p, "dk"); (u16p, "dv");
     (cu16p, "dout"); (cu16p, "q"); (cu16p, "k"); (cu16p, "v"); (cu16p, "probs");
     (CT_Int, "n_head"); (CT_Int, "n_head_kv"); (CT_Int, "head_dim");
     (CT_U16, "attn_scale"); (CT_Size, "n_tokens")] [
    cdecl_v CT_Int "q_dim" (bin CB_Mul (v "n_head") (v "head_dim"));
    cdecl_v CT_Int "kv_dim" (bin CB_Mul (v "n_head_kv") (v "head_dim"));
    cdecl_v CT_Int "n_rep" (bin CB_Div (v "n_head") (v "n_head_kv"));
    stmt_call "memset" [v "dq"; zi 0; bin CB_Mul (bin CB_Mul (v "n_tokens") (cast CT_Size (v "q_dim"))) (CE_Sizeof CT_U16)];
    stmt_call "memset" [v "dk"; zi 0; bin CB_Mul (bin CB_Mul (v "n_tokens") (cast CT_Size (v "kv_dim"))) (CE_Sizeof CT_U16)];
    stmt_call "memset" [v "dv"; zi 0; bin CB_Mul (bin CB_Mul (v "n_tokens") (cast CT_Size (v "kv_dim"))) (CE_Sizeof CT_U16)];
    decl u16p "dprobs" (malloc_u16 (v "n_tokens"));
    decl u16p "dscore" (malloc_u16 (v "n_tokens"));
    decl u16p "tmp_pd" (malloc_u16 (v "n_tokens"));
    for_int "h" (zi 0) (v "n_head") [
      cdecl_v CT_Int "h_kv" (bin CB_Div (v "h") (v "n_rep"));
      decl cu16p "ph_base"
        (bin CB_Add (v "probs") (bin CB_Mul (bin CB_Mul (cast CT_Size (v "h")) (v "n_tokens")) (v "n_tokens")));
      for_sz "t" (zi 0) (v "n_tokens") [
        decl cu16p "doh"
          (bin CB_Add (bin CB_Add (v "dout") (bin CB_Mul (v "t") (cast CT_Size (v "q_dim"))))
                      (bin CB_Mul (cast CT_Size (v "h")) (cast CT_Size (v "head_dim"))));
        decl cu16p "qt"
          (bin CB_Add (bin CB_Add (v "q") (bin CB_Mul (v "t") (cast CT_Size (v "q_dim"))))
                      (bin CB_Mul (cast CT_Size (v "h")) (cast CT_Size (v "head_dim"))));
        decl cu16p "pt" (bin CB_Add (v "ph_base") (bin CB_Mul (v "t") (v "n_tokens")));
        decl CT_Size "len" (bin CB_Add (v "t") (zi 1));
        for_sz "s" (zi 0) (v "len") [
          decl cu16p "vs"
            (bin CB_Add (bin CB_Add (v "v") (bin CB_Mul (v "s") (cast CT_Size (v "kv_dim"))))
                        (bin CB_Mul (cast CT_Size (v "h_kv")) (cast CT_Size (v "head_dim"))));
          decl u16p "dvs"
            (bin CB_Add (bin CB_Add (v "dv") (bin CB_Mul (v "s") (cast CT_Size (v "kv_dim"))))
                        (bin CB_Mul (cast CT_Size (v "h_kv")) (cast CT_Size (v "head_dim"))));
          for_int "i" (zi 0) (v "head_dim") [
            set (idx (v "dvs") (v "i"))
              (call "p16_add" [idx (v "dvs") (v "i"); call "p16_mul" [idx (v "pt") (v "s"); idx (v "doh") (v "i")]])
          ];
          set (idx (v "dprobs") (v "s"))
            (call "ptlf_p16_dot_vec" [v "doh"; v "vs"; cast CT_Size (v "head_dim")]);
          set (idx (v "tmp_pd") (v "s"))
            (call "p16_mul" [idx (v "pt") (v "s"); idx (v "dprobs") (v "s")])
        ];
        decl CT_U16 "ds_t" (call "p16_sum_n" [v "tmp_pd"; v "len"]);
        for_sz "s" (zi 0) (v "len") [
          set (idx (v "dscore") (v "s"))
            (call "p16_mul" [v "attn_scale"; call "p16_mul" [idx (v "pt") (v "s"); call "p16_sub" [idx (v "dprobs") (v "s"); v "ds_t"]]])
        ];
        decl u16p "dqt"
          (bin CB_Add (bin CB_Add (v "dq") (bin CB_Mul (v "t") (cast CT_Size (v "q_dim"))))
                      (bin CB_Mul (cast CT_Size (v "h")) (cast CT_Size (v "head_dim"))));
        for_sz "s" (zi 0) (v "len") [
          decl cu16p "ks"
            (bin CB_Add (bin CB_Add (v "k") (bin CB_Mul (v "s") (cast CT_Size (v "kv_dim"))))
                        (bin CB_Mul (cast CT_Size (v "h_kv")) (cast CT_Size (v "head_dim"))));
          decl u16p "dks"
            (bin CB_Add (bin CB_Add (v "dk") (bin CB_Mul (v "s") (cast CT_Size (v "kv_dim"))))
                        (bin CB_Mul (cast CT_Size (v "h_kv")) (cast CT_Size (v "head_dim"))));
          decl CT_U16 "ds" (idx (v "dscore") (v "s"));
          for_int "i" (zi 0) (v "head_dim") [
            set (idx (v "dqt") (v "i"))
              (call "p16_add" [idx (v "dqt") (v "i"); call "p16_mul" [v "ds"; idx (v "ks") (v "i")]]);
            set (idx (v "dks") (v "i"))
              (call "p16_add" [idx (v "dks") (v "i"); call "p16_mul" [v "ds"; idx (v "qt") (v "i")]])
          ]
        ]
      ]
    ];
    free_e (v "dprobs");
    free_e (v "dscore");
    free_e (v "tmp_pd")
  ].

(* Bias gradient *)
Definition fn_bias_bwd : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_p16_bias_bwd"
    [(u16p, "dbias"); (cu16p, "dy"); (CT_Size, "n_tokens"); (CT_Size, "n_cols")] [
    CS_If (lnot (v "dbias")) [CS_Return None] [];
    stmt_call "memset" [v "dbias"; zi 0; bin CB_Mul (v "n_cols") (CE_Sizeof CT_U16)];
    for_sz "t" (zi 0) (v "n_tokens") [
      stmt_call "ptlf_p16_add_vec" [v "dbias"; v "dbias"; bin CB_Add (v "dy") (bin CB_Mul (v "t") (v "n_cols")); v "n_cols"]
    ]
  ].

(* Clamped SwiGLU forward/backward (ptlf_train_amx_moe_ssm.v) *)
Definition fn_swiglu_clamped_fwd : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_p16_swiglu_clamped_fwd"
    [(u16p, "dst"); (cu16p, "gate"); (cu16p, "up");
     (CT_U16, "alpha"); (CT_U16, "limit"); (CT_Size, "n")] [
    cdecl_v CT_U16 "neg_lim" (call "p16_neg" [v "limit"]);
    for_sz "i" (zi 0) (v "n") [
      decl CT_U16 "gx" (tern (call "ptlf_p16_gt" [idx (v "gate") (v "i"); v "limit"]) (v "limit") (idx (v "gate") (v "i")));
      decl CT_U16 "uy"
        (tern (call "ptlf_p16_gt" [idx (v "up") (v "i"); v "limit"])
              (v "limit")
              (tern (call "ptlf_p16_gt" [v "neg_lim"; idx (v "up") (v "i")]) (v "neg_lim") (idx (v "up") (v "i"))));
      decl CT_U16 "glu" (call "p16_mul" [v "gx"; call "p16_sigmoid" [call "p16_mul" [v "alpha"; v "gx"]]]);
      set (idx (v "dst") (v "i")) (call "p16_mul" [v "glu"; call "p16_add" [v "uy"; v "PTLF_ONE16"]])
    ]
  ].

Definition fn_swiglu_clamped_bwd : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_p16_swiglu_clamped_bwd"
    [(u16p, "dgate"); (u16p, "dup"); (cu16p, "dh");
     (cu16p, "gate"); (cu16p, "up");
     (CT_U16, "alpha"); (CT_U16, "limit"); (CT_Size, "n")] [
    cdecl_v CT_U16 "neg_lim" (call "p16_neg" [v "limit"]);
    for_sz "i" (zi 0) (v "n") [
      decl CT_U16 "g" (idx (v "gate") (v "i"));
      decl CT_U16 "u" (idx (v "up") (v "i"));
      decl CT_U16 "d" (idx (v "dh") (v "i"));
      decl CT_Int "g_hi" (call "ptlf_p16_gt" [v "g"; v "limit"]);
      decl CT_Int "u_hi" (call "ptlf_p16_gt" [v "u"; v "limit"]);
      decl CT_Int "u_lo" (call "ptlf_p16_gt" [v "neg_lim"; v "u"]);
      decl CT_U16 "gx" (tern (v "g_hi") (v "limit") (v "g"));
      decl CT_U16 "uy" (tern (v "u_hi") (v "limit") (tern (v "u_lo") (v "neg_lim") (v "u")));
      decl CT_U16 "ag" (call "p16_mul" [v "alpha"; v "gx"]);
      decl CT_U16 "sig" (call "p16_sigmoid" [v "ag"]);
      decl CT_U16 "glu" (call "p16_mul" [v "gx"; v "sig"]);
      decl CT_U16 "dglu"
        (call "p16_mul" [v "sig"; call "p16_add" [v "PTLF_ONE16"; call "p16_mul" [v "ag"; call "p16_sub" [v "PTLF_ONE16"; v "sig"]]]]);
      set (idx (v "dup") (v "i"))
        (tern (bin CB_LOr (v "u_hi") (v "u_lo")) (zi 0) (call "p16_mul" [v "d"; v "glu"]));
      set (idx (v "dgate") (v "i"))
        (tern (v "g_hi") (zi 0) (call "p16_mul" [v "d"; call "p16_mul" [call "p16_add" [v "uy"; v "PTLF_ONE16"]; v "dglu"]]))
    ]
  ].

(* MoE router forward: softmax + top-K selection + optional renorm *)
Definition fn_moe_route_fwd : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_moe_route_fwd"
    [(i32p, "ids_out"); (u16p, "probs_out"); (u16p, "w_out"); (u16p, "w_sum_out");
     (cu16p, "logits"); (CT_Size, "n_tokens"); (CT_Size, "n_exp");
     (CT_Size, "topk"); (CT_Int, "norm_weights")] [
    for_sz "t" (zi 0) (v "n_tokens") [
      decl u16p "pt" (bin CB_Add (v "probs_out") (bin CB_Mul (v "t") (v "n_exp")));
      stmt_call "vk_softmax" [v "pt"; bin CB_Add (v "logits") (bin CB_Mul (v "t") (v "n_exp")); v "n_exp"];
      decl i32p "id_t" (bin CB_Add (v "ids_out") (bin CB_Mul (v "t") (v "topk")));
      decl u16p "w_t" (bin CB_Add (v "w_out") (bin CB_Mul (v "t") (v "topk")));
      for_sz "k" (zi 0) (v "topk") [
        decl CT_Size "best_e" (zi 0);
        decl CT_Int "have" (zi 0);
        for_sz "e" (zi 0) (v "n_exp") [
          decl CT_Int "used" (zi 0);
          for_sz "j" (zi 0) (v "k") [
            CS_If (bin CB_Eq (idx (v "id_t") (v "j")) (cast CT_I32 (v "e"))) [
              set (v "used") (zi 1);
              CS_Break
            ] []
          ];
          CS_If (v "used") [CS_Continue] [];
          CS_If (bin CB_LOr (lnot (v "have")) (call "ptlf_p16_gt" [idx (v "pt") (v "e"); idx (v "pt") (v "best_e")])) [
            set (v "best_e") (v "e");
            set (v "have") (zi 1)
          ] []
        ];
        set (idx (v "id_t") (v "k")) (cast CT_I32 (v "best_e"));
        set (idx (v "w_t") (v "k")) (idx (v "pt") (v "best_e"))
      ];
      decl CT_U16 "w_sum" (call "p16_sum_n" [v "w_t"; v "topk"]);
      set (idx (v "w_sum_out") (v "t")) (v "w_sum");
      CS_If (bin CB_LAnd (v "norm_weights") (bin CB_Ne (v "w_sum") (zi 0))) [
        for_sz "k" (zi 0) (v "topk") [
          set (idx (v "w_t") (v "k")) (call "p16_div" [idx (v "w_t") (v "k"); v "w_sum"])
        ]
      ] []
    ]
  ].

(* DeltaNet causal conv1d + SiLU forward/backward *)
Definition fn_dn_conv_fwd : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_dn_conv_fwd"
    [(u16p, "conv_pre"); (u16p, "conv_qkv"); (cu16p, "qkv_in"); (cu16p, "conv1d_w");
     (CT_Size, "n_tokens"); (CT_Size, "conv_ch"); (CT_Int, "d_conv")] [
    omp_for;
    for_sz "c" (zi 0) (v "conv_ch") [
      decl cu16p "kw" (bin CB_Add (v "conv1d_w") (bin CB_Mul (v "c") (cast CT_Size (v "d_conv"))));
      for_sz "t" (zi 0) (v "n_tokens") [
        decl CT_U16 "acc" (zi 0);
        for_int "j" (zi 0) (v "d_conv") [
          decl CT_Int "ts" (bin CB_Sub (cast CT_Int (v "t")) (bin CB_Sub (bin CB_Sub (v "d_conv") (zi 1)) (v "j")));
          CS_If (bin CB_Ge (v "ts") (zi 0)) [
            set (v "acc")
              (call "p16_add" [v "acc"; call "p16_mul" [idx (v "qkv_in") (bin CB_Add (bin CB_Mul (cast CT_Size (v "ts")) (v "conv_ch")) (v "c")); idx (v "kw") (v "j")]])
          ] []
        ];
        set (idx (v "conv_pre") (bin CB_Add (bin CB_Mul (v "t") (v "conv_ch")) (v "c"))) (v "acc");
        set (idx (v "conv_qkv") (bin CB_Add (bin CB_Mul (v "t") (v "conv_ch")) (v "c"))) (call "p16_silu" [v "acc"])
      ]
    ]
  ].

Definition fn_dn_conv_bwd : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_dn_conv_bwd"
    [(u16p, "d_qkv_in"); (u16p, "d_conv1d_w"); (cu16p, "d_conv_qkv");
     (cu16p, "conv_pre"); (cu16p, "qkv_in"); (cu16p, "conv1d_w");
     (CT_Size, "n_tokens"); (CT_Size, "conv_ch"); (CT_Int, "d_conv")] [
    stmt_call "memset" [v "d_qkv_in"; zi 0; bin CB_Mul (bin CB_Mul (v "n_tokens") (v "conv_ch")) (CE_Sizeof CT_U16)];
    stmt_call "memset" [v "d_conv1d_w"; zi 0; bin CB_Mul (bin CB_Mul (v "conv_ch") (cast CT_Size (v "d_conv"))) (CE_Sizeof CT_U16)];
    omp_for;
    for_sz "c" (zi 0) (v "conv_ch") [
      decl cu16p "kw" (bin CB_Add (v "conv1d_w") (bin CB_Mul (v "c") (cast CT_Size (v "d_conv"))));
      decl u16p "dkw" (bin CB_Add (v "d_conv1d_w") (bin CB_Mul (v "c") (cast CT_Size (v "d_conv"))));
      for_sz "t" (zi 0) (v "n_tokens") [
        decl CT_U16 "pre" (idx (v "conv_pre") (bin CB_Add (bin CB_Mul (v "t") (v "conv_ch")) (v "c")));
        decl CT_U16 "sig" (call "p16_sigmoid" [v "pre"]);
        decl CT_U16 "dsil"
          (call "p16_mul" [v "sig"; call "p16_add" [v "PTLF_ONE16"; call "p16_mul" [v "pre"; call "p16_sub" [v "PTLF_ONE16"; v "sig"]]]]);
        decl CT_U16 "dpre" (call "p16_mul" [idx (v "d_conv_qkv") (bin CB_Add (bin CB_Mul (v "t") (v "conv_ch")) (v "c")); v "dsil"]);
        for_int "j" (zi 0) (v "d_conv") [
          decl CT_Int "ts" (bin CB_Sub (cast CT_Int (v "t")) (bin CB_Sub (bin CB_Sub (v "d_conv") (zi 1)) (v "j")));
          CS_If (bin CB_Ge (v "ts") (zi 0)) [
            decl CT_Size "idx_ts" (bin CB_Add (bin CB_Mul (cast CT_Size (v "ts")) (v "conv_ch")) (v "c"));
            set (idx (v "dkw") (v "j"))
              (call "p16_add" [idx (v "dkw") (v "j"); call "p16_mul" [v "dpre"; idx (v "qkv_in") (v "idx_ts")]]);
            set (idx (v "d_qkv_in") (v "idx_ts"))
              (call "p16_add" [idx (v "d_qkv_in") (v "idx_ts"); call "p16_mul" [v "dpre"; idx (v "kw") (v "j")]])
          ] []
        ]
      ]
    ]
  ].

(* DeltaNet recurrence forward saving S_hist, y, y_irms *)
Definition fn_dn_rec_fwd : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_dn_rec_fwd"
    [(u16p, "dn_ctx"); (u16p, "S_hist"); (u16p, "y_out"); (u16p, "y_irms_out");
     (cu16p, "conv_qkv"); (cu16p, "z"); (cu16p, "ba");
     (cu16p, "ssm_dt"); (cu16p, "ssm_a"); (cu16p, "ssm_norm");
     (CT_Int, "dk"); (CT_Int, "dv"); (CT_Int, "n_kh"); (CT_Int, "n_vh");
     (CT_U16, "dn_eps"); (CT_Size, "n_tokens")] [
    cdecl_v CT_Size "key_dim" (bin CB_Mul (cast CT_Size (v "dk")) (cast CT_Size (v "n_kh")));
    cdecl_v CT_Size "val_dim" (bin CB_Mul (cast CT_Size (v "dv")) (cast CT_Size (v "n_vh")));
    cdecl_v CT_Size "conv_ch" (bin CB_Add (bin CB_Mul (zi 2) (v "key_dim")) (v "val_dim"));
    cdecl_v CT_Size "state_sz" (bin CB_Mul (cast CT_Size (v "dv")) (cast CT_Size (v "dk")));
    cdecl_v CT_U16 "inv_sqrt_dk" (call "p16_inv_sqrt_dim" [v "dk"]);
    cdecl_v CT_U16 "inv_dv" (call "p16_div" [v "PTLF_ONE16"; call "p16_of_pos_int" [v "dv"]]);
    cdecl_v CT_Int "max_d" (tern (bin CB_Gt (v "dk") (v "dv")) (v "dk") (v "dv"));
    omp_for;
    for_int "h" (zi 0) (v "n_vh") [
      cdecl_v CT_Int "hk" (bin CB_Mod (v "h") (v "n_kh"));
      decl u16p "q_buf" (malloc_u16 (cast CT_Size (v "dk")));
      decl u16p "k_buf" (malloc_u16 (cast CT_Size (v "dk")));
      decl u16p "p_buf" (malloc_u16 (cast CT_Size (v "max_d")));
      for_sz "t" (zi 0) (v "n_tokens") [
        decl cu16p "crow" (bin CB_Add (v "conv_qkv") (bin CB_Mul (v "t") (v "conv_ch")));
        decl cu16p "q_in" (bin CB_Add (v "crow") (bin CB_Mul (cast CT_Size (v "hk")) (cast CT_Size (v "dk"))));
        decl cu16p "k_in" (bin CB_Add (bin CB_Add (v "crow") (v "key_dim")) (bin CB_Mul (cast CT_Size (v "hk")) (cast CT_Size (v "dk"))));
        decl cu16p "v_in" (bin CB_Add (bin CB_Add (v "crow") (bin CB_Mul (zi 2) (v "key_dim"))) (bin CB_Mul (cast CT_Size (v "h")) (cast CT_Size (v "dv"))));
        decl cu16p "z_in" (bin CB_Add (bin CB_Add (v "z") (bin CB_Mul (v "t") (v "val_dim"))) (bin CB_Mul (cast CT_Size (v "h")) (cast CT_Size (v "dv"))));
        decl cu16p "bar" (bin CB_Add (v "ba") (bin CB_Mul (v "t") (cast CT_Size (bin CB_Mul (zi 2) (v "n_vh")))));
        decl CT_U16 "beta" (call "p16_sigmoid" [idx (v "bar") (v "h")]);
        decl CT_U16 "alpha_b"
          (tern (v "ssm_dt") (call "p16_add" [idx (v "bar") (bin CB_Add (v "n_vh") (v "h")); idx (v "ssm_dt") (v "h")])
                (idx (v "bar") (bin CB_Add (v "n_vh") (v "h"))));
        decl CT_U16 "g" (call "p16_mul" [idx (v "ssm_a") (v "h"); call "p16_softplus" [v "alpha_b"]]);
        decl CT_U16 "decay" (call "p16_exp" [v "g"]);
        for_int "i" (zi 0) (v "dk") [
          set (idx (v "p_buf") (v "i")) (call "p16_mul" [idx (v "q_in") (v "i"); idx (v "q_in") (v "i")])
        ];
        decl CT_U16 "q_sc"
          (call "p16_mul" [call "p16_rsqrt" [call "p16_add" [call "ptlf_p16_sum_n_vec" [v "p_buf"; cast CT_Size (v "dk")]; v "dn_eps"]]; v "inv_sqrt_dk"]);
        for_int "i" (zi 0) (v "dk") [
          set (idx (v "q_buf") (v "i")) (call "p16_mul" [idx (v "q_in") (v "i"); v "q_sc"])
        ];
        for_int "i" (zi 0) (v "dk") [
          set (idx (v "p_buf") (v "i")) (call "p16_mul" [idx (v "k_in") (v "i"); idx (v "k_in") (v "i")])
        ];
        decl CT_U16 "k_inv"
          (call "p16_rsqrt" [call "p16_add" [call "ptlf_p16_sum_n_vec" [v "p_buf"; cast CT_Size (v "dk")]; v "dn_eps"]]);
        for_int "i" (zi 0) (v "dk") [
          set (idx (v "k_buf") (v "i")) (call "p16_mul" [idx (v "k_in") (v "i"); v "k_inv"])
        ];
        decl cu16p "S_prev" (bin CB_Add (v "S_hist") (bin CB_Mul (bin CB_Add (bin CB_Mul (v "t") (cast CT_Size (v "n_vh"))) (cast CT_Size (v "h"))) (v "state_sz")));
        decl u16p "S_cur" (bin CB_Add (v "S_hist") (bin CB_Mul (bin CB_Add (bin CB_Mul (bin CB_Add (v "t") (zi 1)) (cast CT_Size (v "n_vh"))) (cast CT_Size (v "h"))) (v "state_sz")));
        decl u16p "y_row" (bin CB_Add (bin CB_Add (v "y_out") (bin CB_Mul (v "t") (v "val_dim"))) (bin CB_Mul (cast CT_Size (v "h")) (cast CT_Size (v "dv"))));
        for_int "j" (zi 0) (v "dv") [
          decl cu16p "sp_row" (bin CB_Add (v "S_prev") (bin CB_Mul (cast CT_Size (v "j")) (cast CT_Size (v "dk"))));
          decl u16p "sc_row" (bin CB_Add (v "S_cur") (bin CB_Mul (cast CT_Size (v "j")) (cast CT_Size (v "dk"))));
          for_int "i" (zi 0) (v "dk") [
            decl CT_U16 "sdec" (call "p16_mul" [idx (v "sp_row") (v "i"); v "decay"]);
            set (idx (v "sc_row") (v "i")) (v "sdec");
            set (idx (v "p_buf") (v "i")) (call "p16_mul" [v "sdec"; idx (v "k_buf") (v "i")])
          ];
          decl CT_U16 "v_pred" (call "ptlf_p16_sum_n_vec" [v "p_buf"; cast CT_Size (v "dk")]);
          decl CT_U16 "delta_j" (call "p16_mul" [v "beta"; call "p16_sub" [idx (v "v_in") (v "j"); v "v_pred"]]);
          for_int "i" (zi 0) (v "dk") [
            decl CT_U16 "sn" (call "p16_add" [idx (v "sc_row") (v "i"); call "p16_mul" [idx (v "k_buf") (v "i"); v "delta_j"]]);
            set (idx (v "sc_row") (v "i")) (v "sn");
            set (idx (v "p_buf") (v "i")) (call "p16_mul" [v "sn"; idx (v "q_buf") (v "i")])
          ];
          set (idx (v "y_row") (v "j")) (call "ptlf_p16_sum_n_vec" [v "p_buf"; cast CT_Size (v "dk")])
        ];
        for_int "j" (zi 0) (v "dv") [
          set (idx (v "p_buf") (v "j")) (call "p16_mul" [idx (v "y_row") (v "j"); idx (v "y_row") (v "j")])
        ];
        decl CT_U16 "y_irms"
          (call "p16_rsqrt" [call "p16_add" [call "p16_mul" [call "ptlf_p16_sum_n_vec" [v "p_buf"; cast CT_Size (v "dv")]; v "inv_dv"]; v "dn_eps"]]);
        set (idx (v "y_irms_out") (bin CB_Add (bin CB_Mul (v "t") (cast CT_Size (v "n_vh"))) (cast CT_Size (v "h")))) (v "y_irms");
        decl u16p "drow" (bin CB_Add (bin CB_Add (v "dn_ctx") (bin CB_Mul (v "t") (v "val_dim"))) (bin CB_Mul (cast CT_Size (v "h")) (cast CT_Size (v "dv"))));
        for_int "j" (zi 0) (v "dv") [
          decl CT_U16 "yn" (call "p16_mul" [idx (v "y_row") (v "j"); v "y_irms"]);
          CS_If (v "ssm_norm") [set (v "yn") (call "p16_mul" [v "yn"; idx (v "ssm_norm") (v "j")])] [];
          set (idx (v "drow") (v "j")) (call "p16_mul" [v "yn"; call "p16_silu" [idx (v "z_in") (v "j")]])
        ]
      ];
      free_e (v "q_buf"); free_e (v "k_buf"); free_e (v "p_buf")
    ]
  ].

(* DeltaNet reverse-time BPTT backward (deltanet_bptt_adjoint_identity) *)
Definition fn_dn_rec_bwd : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_dn_rec_bwd"
    [(u16p, "d_conv_qkv"); (u16p, "d_z"); (u16p, "d_ba");
     (u16p, "d_ssm_norm"); (u16p, "d_ssm_a"); (u16p, "d_ssm_dt");
     (cu16p, "d_dn_ctx"); (cu16p, "S_hist"); (cu16p, "y_out"); (cu16p, "y_irms_out");
     (cu16p, "conv_qkv"); (cu16p, "z"); (cu16p, "ba");
     (cu16p, "ssm_dt"); (cu16p, "ssm_a"); (cu16p, "ssm_norm");
     (CT_Int, "dk"); (CT_Int, "dv"); (CT_Int, "n_kh"); (CT_Int, "n_vh");
     (CT_U16, "dn_eps"); (CT_Size, "n_tokens")] [
    cdecl_v CT_Size "key_dim" (bin CB_Mul (cast CT_Size (v "dk")) (cast CT_Size (v "n_kh")));
    cdecl_v CT_Size "val_dim" (bin CB_Mul (cast CT_Size (v "dv")) (cast CT_Size (v "n_vh")));
    cdecl_v CT_Size "conv_ch" (bin CB_Add (bin CB_Mul (zi 2) (v "key_dim")) (v "val_dim"));
    cdecl_v CT_Size "state_sz" (bin CB_Mul (cast CT_Size (v "dv")) (cast CT_Size (v "dk")));
    cdecl_v CT_U16 "inv_sqrt_dk" (call "p16_inv_sqrt_dim" [v "dk"]);
    cdecl_v CT_U16 "inv_dv" (call "p16_div" [v "PTLF_ONE16"; call "p16_of_pos_int" [v "dv"]]);
    cdecl_v CT_Int "max_d" (tern (bin CB_Gt (v "dk") (v "dv")) (v "dk") (v "dv"));
    stmt_call "memset" [v "d_conv_qkv"; zi 0; bin CB_Mul (bin CB_Mul (v "n_tokens") (v "conv_ch")) (CE_Sizeof CT_U16)];
    stmt_call "memset" [v "d_z"; zi 0; bin CB_Mul (bin CB_Mul (v "n_tokens") (v "val_dim")) (CE_Sizeof CT_U16)];
    stmt_call "memset" [v "d_ba"; zi 0; bin CB_Mul (bin CB_Mul (v "n_tokens") (cast CT_Size (bin CB_Mul (zi 2) (v "n_vh")))) (CE_Sizeof CT_U16)];
    stmt_call "memset" [v "d_ssm_norm"; zi 0; bin CB_Mul (cast CT_Size (v "dv")) (CE_Sizeof CT_U16)];
    stmt_call "memset" [v "d_ssm_a"; zi 0; bin CB_Mul (cast CT_Size (v "n_vh")) (CE_Sizeof CT_U16)];
    stmt_call "memset" [v "d_ssm_dt"; zi 0; bin CB_Mul (cast CT_Size (v "n_vh")) (CE_Sizeof CT_U16)];
    decl u16p "adj_S" (calloc_u16 (v "state_sz"));
    decl u16p "q_buf" (malloc_u16 (cast CT_Size (v "dk")));
    decl u16p "k_buf" (malloc_u16 (cast CT_Size (v "dk")));
    decl u16p "adj_q" (malloc_u16 (cast CT_Size (v "dk")));
    decl u16p "adj_k" (malloc_u16 (cast CT_Size (v "dk")));
    decl u16p "adj_S_row" (malloc_u16 (cast CT_Size (v "dk")));
    decl u16p "adj_o" (malloc_u16 (cast CT_Size (v "dv")));
    decl u16p "g_buf" (malloc_u16 (cast CT_Size (v "dv")));
    decl u16p "u_buf" (malloc_u16 (cast CT_Size (v "dv")));
    decl u16p "gu_buf" (malloc_u16 (cast CT_Size (v "dv")));
    decl u16p "p_buf" (malloc_u16 (cast CT_Size (v "max_d")));
    for_int "h" (zi 0) (v "n_vh") [
      cdecl_v CT_Int "hk" (bin CB_Mod (v "h") (v "n_kh"));
      stmt_call "memset" [v "adj_S"; zi 0; bin CB_Mul (v "state_sz") (CE_Sizeof CT_U16)];
      CS_For (decl CT_Int "ti" (bin CB_Sub (cast CT_Int (v "n_tokens")) (zi 1)))
             (bin CB_Ge (v "ti") (zi 0))
             (dec "ti") [
        decl CT_Size "t" (cast CT_Size (v "ti"));
        decl cu16p "crow" (bin CB_Add (v "conv_qkv") (bin CB_Mul (v "t") (v "conv_ch")));
        decl cu16p "q_in" (bin CB_Add (v "crow") (bin CB_Mul (cast CT_Size (v "hk")) (cast CT_Size (v "dk"))));
        decl cu16p "k_in" (bin CB_Add (bin CB_Add (v "crow") (v "key_dim")) (bin CB_Mul (cast CT_Size (v "hk")) (cast CT_Size (v "dk"))));
        decl cu16p "v_in" (bin CB_Add (bin CB_Add (v "crow") (bin CB_Mul (zi 2) (v "key_dim"))) (bin CB_Mul (cast CT_Size (v "h")) (cast CT_Size (v "dv"))));
        decl cu16p "z_in" (bin CB_Add (bin CB_Add (v "z") (bin CB_Mul (v "t") (v "val_dim"))) (bin CB_Mul (cast CT_Size (v "h")) (cast CT_Size (v "dv"))));
        decl u16p "dz_out" (bin CB_Add (bin CB_Add (v "d_z") (bin CB_Mul (v "t") (v "val_dim"))) (bin CB_Mul (cast CT_Size (v "h")) (cast CT_Size (v "dv"))));
        decl cu16p "dc" (bin CB_Add (bin CB_Add (v "d_dn_ctx") (bin CB_Mul (v "t") (v "val_dim"))) (bin CB_Mul (cast CT_Size (v "h")) (cast CT_Size (v "dv"))));
        decl cu16p "y_row" (bin CB_Add (bin CB_Add (v "y_out") (bin CB_Mul (v "t") (v "val_dim"))) (bin CB_Mul (cast CT_Size (v "h")) (cast CT_Size (v "dv"))));
        decl CT_U16 "y_irms" (idx (v "y_irms_out") (bin CB_Add (bin CB_Mul (v "t") (cast CT_Size (v "n_vh"))) (cast CT_Size (v "h"))));
        for_int "j" (zi 0) (v "dv") [
          decl CT_U16 "zj" (idx (v "z_in") (v "j"));
          decl CT_U16 "sig_z" (call "p16_sigmoid" [v "zj"]);
          decl CT_U16 "sil_z" (call "p16_mul" [v "zj"; v "sig_z"]);
          decl CT_U16 "dsil_z"
            (call "p16_mul" [v "sig_z"; call "p16_add" [v "PTLF_ONE16"; call "p16_mul" [v "zj"; call "p16_sub" [v "PTLF_ONE16"; v "sig_z"]]]]);
          decl CT_U16 "uj" (call "p16_mul" [idx (v "y_row") (v "j"); v "y_irms"]);
          decl CT_U16 "ynj" (tern (v "ssm_norm") (call "p16_mul" [v "uj"; idx (v "ssm_norm") (v "j")]) (v "uj"));
          set (idx (v "dz_out") (v "j")) (call "p16_mul" [idx (v "dc") (v "j"); call "p16_mul" [v "ynj"; v "dsil_z"]]);
          decl CT_U16 "dyn" (call "p16_mul" [idx (v "dc") (v "j"); v "sil_z"]);
          CS_If (v "ssm_norm") [
            set (idx (v "d_ssm_norm") (v "j")) (call "p16_add" [idx (v "d_ssm_norm") (v "j"); call "p16_mul" [v "dyn"; v "uj"]])
          ] [];
          decl CT_U16 "gj" (tern (v "ssm_norm") (call "p16_mul" [v "dyn"; idx (v "ssm_norm") (v "j")]) (v "dyn"));
          set (idx (v "u_buf") (v "j")) (v "uj");
          set (idx (v "g_buf") (v "j")) (v "gj");
          set (idx (v "gu_buf") (v "j")) (call "p16_mul" [v "gj"; v "uj"])
        ];
        decl CT_U16 "dot_gu" (call "p16_mul" [call "ptlf_p16_sum_n_vec" [v "gu_buf"; cast CT_Size (v "dv")]; v "inv_dv"]);
        for_int "j" (zi 0) (v "dv") [
          set (idx (v "adj_o") (v "j"))
            (call "p16_mul" [v "y_irms"; call "p16_sub" [idx (v "g_buf") (v "j"); call "p16_mul" [idx (v "u_buf") (v "j"); v "dot_gu"]]])
        ];
        decl cu16p "bar" (bin CB_Add (v "ba") (bin CB_Mul (v "t") (cast CT_Size (bin CB_Mul (zi 2) (v "n_vh")))));
        decl u16p "dbar" (bin CB_Add (v "d_ba") (bin CB_Mul (v "t") (cast CT_Size (bin CB_Mul (zi 2) (v "n_vh")))));
        decl CT_U16 "beta" (call "p16_sigmoid" [idx (v "bar") (v "h")]);
        decl CT_U16 "alpha_b"
          (tern (v "ssm_dt") (call "p16_add" [idx (v "bar") (bin CB_Add (v "n_vh") (v "h")); idx (v "ssm_dt") (v "h")])
                (idx (v "bar") (bin CB_Add (v "n_vh") (v "h"))));
        decl CT_U16 "sp" (call "p16_softplus" [v "alpha_b"]);
        decl CT_U16 "decay" (call "p16_exp" [call "p16_mul" [idx (v "ssm_a") (v "h"); v "sp"]]);
        for_int "i" (zi 0) (v "dk") [
          set (idx (v "p_buf") (v "i")) (call "p16_mul" [idx (v "q_in") (v "i"); idx (v "q_in") (v "i")])
        ];
        decl CT_U16 "q_inv" (call "p16_rsqrt" [call "p16_add" [call "ptlf_p16_sum_n_vec" [v "p_buf"; cast CT_Size (v "dk")]; v "dn_eps"]]);
        decl CT_U16 "q_sc" (call "p16_mul" [v "q_inv"; v "inv_sqrt_dk"]);
        for_int "i" (zi 0) (v "dk") [
          set (idx (v "q_buf") (v "i")) (call "p16_mul" [idx (v "q_in") (v "i"); v "q_sc"])
        ];
        for_int "i" (zi 0) (v "dk") [
          set (idx (v "p_buf") (v "i")) (call "p16_mul" [idx (v "k_in") (v "i"); idx (v "k_in") (v "i")])
        ];
        decl CT_U16 "k_inv" (call "p16_rsqrt" [call "p16_add" [call "ptlf_p16_sum_n_vec" [v "p_buf"; cast CT_Size (v "dk")]; v "dn_eps"]]);
        for_int "i" (zi 0) (v "dk") [
          set (idx (v "k_buf") (v "i")) (call "p16_mul" [idx (v "k_in") (v "i"); v "k_inv"])
        ];
        decl cu16p "S_prev" (bin CB_Add (v "S_hist") (bin CB_Mul (bin CB_Add (bin CB_Mul (v "t") (cast CT_Size (v "n_vh"))) (cast CT_Size (v "h"))) (v "state_sz")));
        decl cu16p "S_cur" (bin CB_Add (v "S_hist") (bin CB_Mul (bin CB_Add (bin CB_Mul (bin CB_Add (v "t") (zi 1)) (cast CT_Size (v "n_vh"))) (cast CT_Size (v "h"))) (v "state_sz")));
        stmt_call "memset" [v "adj_q"; zi 0; bin CB_Mul (cast CT_Size (v "dk")) (CE_Sizeof CT_U16)];
        stmt_call "memset" [v "adj_k"; zi 0; bin CB_Mul (cast CT_Size (v "dk")) (CE_Sizeof CT_U16)];
        decl CT_U16 "adj_beta" (zi 0);
        decl CT_U16 "adj_decay" (zi 0);
        decl u16p "dcrow" (bin CB_Add (v "d_conv_qkv") (bin CB_Mul (v "t") (v "conv_ch")));
        for_int "j" (zi 0) (v "dv") [
          decl cu16p "sp_row" (bin CB_Add (v "S_prev") (bin CB_Mul (cast CT_Size (v "j")) (cast CT_Size (v "dk"))));
          decl cu16p "sc_row" (bin CB_Add (v "S_cur") (bin CB_Mul (cast CT_Size (v "j")) (cast CT_Size (v "dk"))));
          decl u16p "aS_row" (bin CB_Add (v "adj_S") (bin CB_Mul (cast CT_Size (v "j")) (cast CT_Size (v "dk"))));
          for_int "i" (zi 0) (v "dk") [
            set (idx (v "p_buf") (v "i")) (call "p16_mul" [call "p16_mul" [idx (v "sp_row") (v "i"); v "decay"]; idx (v "k_buf") (v "i")])
          ];
          decl CT_U16 "v_pred" (call "ptlf_p16_sum_n_vec" [v "p_buf"; cast CT_Size (v "dk")]);
          decl CT_U16 "v_diff" (call "p16_sub" [idx (v "v_in") (v "j"); v "v_pred"]);
          decl CT_U16 "delta_j" (call "p16_mul" [v "beta"; v "v_diff"]);
          decl CT_U16 "aoj" (idx (v "adj_o") (v "j"));
          for_int "i" (zi 0) (v "dk") [
            decl CT_U16 "a_scur" (call "p16_add" [idx (v "aS_row") (v "i"); call "p16_mul" [idx (v "q_buf") (v "i"); v "aoj"]]);
            set (idx (v "adj_S_row") (v "i")) (v "a_scur");
            set (idx (v "adj_q") (v "i")) (call "p16_add" [idx (v "adj_q") (v "i"); call "p16_mul" [idx (v "sc_row") (v "i"); v "aoj"]]);
            set (idx (v "p_buf") (v "i")) (call "p16_mul" [idx (v "k_buf") (v "i"); v "a_scur"])
          ];
          decl CT_U16 "adj_delta" (call "ptlf_p16_sum_n_vec" [v "p_buf"; cast CT_Size (v "dk")]);
          decl CT_U16 "adj_vj" (call "p16_mul" [v "beta"; v "adj_delta"]);
          set (idx (v "dcrow") (bin CB_Add (bin CB_Add (bin CB_Mul (zi 2) (v "key_dim")) (bin CB_Mul (cast CT_Size (v "h")) (cast CT_Size (v "dv")))) (cast CT_Size (v "j")))) (v "adj_vj");
          decl CT_U16 "adj_vpred" (call "p16_neg" [v "adj_vj"]);
          set (v "adj_beta") (call "p16_add" [v "adj_beta"; call "p16_mul" [v "v_diff"; v "adj_delta"]]);
          for_int "i" (zi 0) (v "dk") [
            decl CT_U16 "sdec" (call "p16_mul" [idx (v "sp_row") (v "i"); v "decay"]);
            decl CT_U16 "a_sdec" (call "p16_add" [idx (v "adj_S_row") (v "i"); call "p16_mul" [idx (v "k_buf") (v "i"); v "adj_vpred"]]);
            set (idx (v "adj_k") (v "i"))
              (call "p16_add" [idx (v "adj_k") (v "i"); call "p16_add" [call "p16_mul" [v "delta_j"; idx (v "adj_S_row") (v "i")]; call "p16_mul" [v "sdec"; v "adj_vpred"]]]);
            set (v "adj_decay") (call "p16_add" [v "adj_decay"; call "p16_mul" [idx (v "sp_row") (v "i"); v "a_sdec"]]);
            set (idx (v "aS_row") (v "i")) (call "p16_mul" [v "decay"; v "a_sdec"])
          ]
        ];
        for_int "i" (zi 0) (v "dk") [
          set (idx (v "p_buf") (v "i")) (call "p16_mul" [idx (v "adj_q") (v "i"); idx (v "q_in") (v "i")])
        ];
        decl CT_U16 "coeff_q" (call "p16_mul" [call "p16_mul" [v "q_inv"; v "q_inv"]; call "ptlf_p16_sum_n_vec" [v "p_buf"; cast CT_Size (v "dk")]]);
        decl u16p "dq_dst" (bin CB_Add (v "dcrow") (bin CB_Mul (cast CT_Size (v "hk")) (cast CT_Size (v "dk"))));
        for_int "i" (zi 0) (v "dk") [
          decl CT_U16 "dqi" (call "p16_mul" [v "q_sc"; call "p16_sub" [idx (v "adj_q") (v "i"); call "p16_mul" [idx (v "q_in") (v "i"); v "coeff_q"]]]);
          set (idx (v "dq_dst") (v "i")) (call "p16_add" [idx (v "dq_dst") (v "i"); v "dqi"])
        ];
        for_int "i" (zi 0) (v "dk") [
          set (idx (v "p_buf") (v "i")) (call "p16_mul" [idx (v "adj_k") (v "i"); idx (v "k_in") (v "i")])
        ];
        decl CT_U16 "coeff_k" (call "p16_mul" [call "p16_mul" [v "k_inv"; v "k_inv"]; call "ptlf_p16_sum_n_vec" [v "p_buf"; cast CT_Size (v "dk")]]);
        decl u16p "dk_dst" (bin CB_Add (bin CB_Add (v "dcrow") (v "key_dim")) (bin CB_Mul (cast CT_Size (v "hk")) (cast CT_Size (v "dk"))));
        for_int "i" (zi 0) (v "dk") [
          decl CT_U16 "dki" (call "p16_mul" [v "k_inv"; call "p16_sub" [idx (v "adj_k") (v "i"); call "p16_mul" [idx (v "k_in") (v "i"); v "coeff_k"]]]);
          set (idx (v "dk_dst") (v "i")) (call "p16_add" [idx (v "dk_dst") (v "i"); v "dki"])
        ];
        set (idx (v "dbar") (v "h")) (call "p16_mul" [v "adj_beta"; call "p16_mul" [v "beta"; call "p16_sub" [v "PTLF_ONE16"; v "beta"]]]);
        decl CT_U16 "adj_g" (call "p16_mul" [v "adj_decay"; v "decay"]);
        set (idx (v "d_ssm_a") (v "h")) (call "p16_add" [idx (v "d_ssm_a") (v "h"); call "p16_mul" [v "adj_g"; v "sp"]]);
        decl CT_U16 "adj_ab" (call "p16_mul" [call "p16_mul" [v "adj_g"; idx (v "ssm_a") (v "h")]; call "p16_sigmoid" [v "alpha_b"]]);
        set (idx (v "dbar") (bin CB_Add (v "n_vh") (v "h"))) (v "adj_ab");
        CS_If (v "ssm_dt") [
          set (idx (v "d_ssm_dt") (v "h")) (call "p16_add" [idx (v "d_ssm_dt") (v "h"); v "adj_ab"])
        ] []
      ]
    ];
    free_e (v "adj_S"); free_e (v "q_buf"); free_e (v "k_buf");
    free_e (v "adj_q"); free_e (v "adj_k"); free_e (v "adj_S_row");
    free_e (v "adj_o"); free_e (v "g_buf"); free_e (v "u_buf");
    free_e (v "gu_buf"); free_e (v "p_buf")
  ].

(* Orthonormal Hadamard H*D forward and D*H inverse per 32-element block *)
Definition fn_had32_fwd_row : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_had32_fwd_row"
    [(u16p, "dst"); (cu16p, "src"); (CT_Size, "n_cols")] [
    cdecl_v CT_U16 "c5" (call "p16_sqrt" [call "had_trib_corr_c" [zi 5]]);
    decl CT_Size "off" (zi 0);
    CS_For CS_Skip
           (bin CB_Le (bin CB_Add (v "off") (zi 32)) (v "n_cols"))
           (add_eq (v "off") (zi 32)) [
      CS_DeclArr false false CT_U16 "tmp" [32%nat] None;
      stmt_call "p16_pad_rot32" [v "tmp"; bin CB_Add (v "src") (v "off"); zi 32];
      for_sz "i" (zi 0) (zi 32) [
        set (idx (v "dst") (bin CB_Add (v "off") (v "i"))) (call "p16_mul" [idx (v "tmp") (v "i"); v "c5"])
      ]
    ];
    CS_If (bin CB_LAnd (bin CB_Lt (v "off") (v "n_cols")) (bin CB_Ne (v "dst") (v "src"))) [
      stmt_call "memcpy"
        [bin CB_Add (v "dst") (v "off"); bin CB_Add (v "src") (v "off");
         bin CB_Mul (bin CB_Sub (v "n_cols") (v "off")) (CE_Sizeof CT_U16)]
    ] []
  ].

Definition fn_had32_inv_row : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_had32_inv_row"
    [(u16p, "dst"); (cu16p, "src"); (CT_Size, "n_cols")] [
    cdecl_v CT_U16 "c5" (call "p16_sqrt" [call "had_trib_corr_c" [zi 5]]);
    decl CT_Size "off" (zi 0);
    CS_For CS_Skip
           (bin CB_Le (bin CB_Add (v "off") (zi 32)) (v "n_cols"))
           (add_eq (v "off") (zi 32)) [
      CS_DeclArr false false CT_U16 "tmp" [32%nat] None;
      stmt_call "memcpy" [v "tmp"; bin CB_Add (v "src") (v "off"); bin CB_Mul (zi 32) (CE_Sizeof CT_U16)];
      stmt_call "p16_fwht" [zi 5; v "tmp"];
      for_sz "i" (zi 0) (zi 32) [
        decl CT_U16 "v" (call "p16_mul" [call "p16_shift_rung" [zi (-3); idx (v "tmp") (v "i")]; v "c5"]);
        set (idx (v "dst") (bin CB_Add (v "off") (v "i")))
          (tern (bin CB_And (bin CB_Shr (v "PTLF_HAD32_SIGN_MASK") (v "i")) (zu 1))
                (call "p16_neg" [v "v"])
                (v "v"))
      ]
    ];
    CS_If (bin CB_LAnd (bin CB_Lt (v "off") (v "n_cols")) (bin CB_Ne (v "dst") (v "src"))) [
      stmt_call "memcpy"
        [bin CB_Add (v "dst") (v "off"); bin CB_Add (v "src") (v "off");
         bin CB_Mul (bin CB_Sub (v "n_cols") (v "off")) (CE_Sizeof CT_U16)]
    ] []
  ].

Definition fn_had32_fwd_mat_inplace : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_had32_fwd_mat_inplace"
    [(u16p, "mat"); (CT_Size, "n_rows"); (CT_Size, "n_cols")] [
    omp_for;
    for_sz "r" (zi 0) (v "n_rows") [
      stmt_call "ptlf_had32_fwd_row"
        [bin CB_Add (v "mat") (bin CB_Mul (v "r") (v "n_cols"));
         bin CB_Add (v "mat") (bin CB_Mul (v "r") (v "n_cols"));
         v "n_cols"]
    ]
  ].

Definition fn_had32_inv_mat_inplace : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_had32_inv_mat_inplace"
    [(u16p, "mat"); (CT_Size, "n_rows"); (CT_Size, "n_cols")] [
    omp_for;
    for_sz "r" (zi 0) (v "n_rows") [
      stmt_call "ptlf_had32_inv_row"
        [bin CB_Add (v "mat") (bin CB_Mul (v "r") (v "n_cols"));
         bin CB_Add (v "mat") (bin CB_Mul (v "r") (v "n_cols"));
         v "n_cols"]
    ]
  ].

(* Lazy m7 block allocator + SGD/AdamW optimizers *)
Definition fn_alloc_m7_zero : cdecl :=
  CD_StaticInlineFn m32p "ptlf_train_alloc_m7_zero" [(CT_Size, "n_blocks")] [
    decl m32p "blks"
      (cast m32p (call "malloc" [bin CB_Mul (tern (v "n_blocks") (v "n_blocks") (zi 1)) (CE_Sizeof m32_t)]));
    CS_If (lnot (v "blks")) [CS_Return (Some (v "NULL"))] [];
    omp_for;
    for_sz "b" (zi 0) (v "n_blocks") [
      set (fld (idx (v "blks") (v "b")) "scale") (zi 0);
      set (fld (idx (v "blks") (v "b")) "len") (zi 32);
      stmt_call "memset" [fld (idx (v "blks") (v "b")) "qs"; zi 0; zi 32]
    ];
    CS_Return (Some (v "blks"))
  ].

Definition fn_sgd_step_m7 : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_p16_sgd_step_m7"
    [(u16p, "w"); (m32p, "m_m7"); (cu16p, "g");
     (CT_U16, "lr"); (CT_U16, "beta"); (CT_U16, "wd");
     (CT_Size, "n"); (CT_Size, "n_blocks")] [
    omp_for;
    for_sz "b" (zi 0) (v "n_blocks") [
      decl CT_Size "off" (bin CB_Mul (v "b") (zi 32));
      decl CT_Size "len"
        (tern (bin CB_Lt (bin CB_Sub (v "n") (v "off")) (zi 32))
              (bin CB_Sub (v "n") (v "off"))
              (zi 32));
      CS_DeclArr false false CT_U16 "mb" [32%nat] None;
      cdecl_v CT_U16 "ms_in" (tern (v "m_m7") (fld (idx (v "m_m7") (v "b")) "scale") (zi 0));
      for_sz "i" (zi 0) (v "len") [
        decl CT_U16 "gi" (idx (v "g") (bin CB_Add (v "off") (v "i")));
        decl CT_U16 "mi_prev"
          (tern (bin CB_LAnd (v "m_m7") (v "ms_in"))
                (call "m32_dequant_elem"
                  [zi 7; v "ms_in"; call "m32_unpack_u8" [idx (fld (idx (v "m_m7") (v "b")) "qs") (v "i")]])
                (zi 0));
        decl CT_U16 "mi"
          (tern (v "m_m7") (call "p16_add" [call "p16_mul" [v "beta"; v "mi_prev"]; v "gi"]) (v "gi"));
        set (idx (v "mb") (v "i")) (v "mi");
        decl CT_U16 "upd"
          (tern (v "wd")
                (call "p16_add" [v "mi"; call "p16_mul" [v "wd"; idx (v "w") (bin CB_Add (v "off") (v "i"))]])
                (v "mi"));
        set (idx (v "w") (bin CB_Add (v "off") (v "i")))
          (call "p16_sub" [idx (v "w") (bin CB_Add (v "off") (v "i")); call "p16_mul" [v "lr"; v "upd"]])
      ];
      CS_If (v "m_m7") [
        decl CT_U16 "ms_out" (call "p16_max_r_vec" [v "mb"; v "len"]);
        set (fld (idx (v "m_m7") (v "b")) "scale") (v "ms_out");
        set (fld (idx (v "m_m7") (v "b")) "len") (cast CT_U8 (v "len"));
        for_sz "i" (zi 0) (v "len") [
          set (idx (fld (idx (v "m_m7") (v "b")) "qs") (v "i"))
            (call "m32_pack_u8" [call "m32_quant_elem" [zi 7; v "ms_out"; idx (v "mb") (v "i")]])
        ]
      ] []
    ]
  ].

Definition fn_adamw_step_m7 : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_p16_adamw_step_m7"
    [(u16p, "w"); (m32p, "m_m7"); (m32p, "v_m7"); (cu16p, "g");
     (CT_U16, "lr"); (CT_U16, "b1"); (CT_U16, "b2");
     (CT_U16, "inv_1mb1t"); (CT_U16, "inv_1mb2t");
     (CT_U16, "eps"); (CT_U16, "wd"); (CT_Size, "n"); (CT_Size, "n_blocks")] [
    CS_IfDef "defined(PTLF_HAVE_CUDA)" [
      CS_If (bin CB_LAnd (bin CB_Ge (v "n") (zi 4096))
              (call "ptlf_cuda_adamw_m7_run"
                [v "w"; v "g"; v "lr"; v "b1"; v "b2"; v "inv_1mb1t"; v "inv_1mb2t"; v "eps"; v "wd"; v "n"; v "n_blocks"])) [
        CS_Return None
      ] []
    ] [];
    cdecl_v CT_U16 "omb1" (call "p16_sub" [v "PTLF_ONE16"; v "b1"]);
    cdecl_v CT_U16 "omb2" (call "p16_sub" [v "PTLF_ONE16"; v "b2"]);
    omp_for;
    for_sz "b" (zi 0) (v "n_blocks") [
      decl CT_Size "off" (bin CB_Mul (v "b") (zi 32));
      decl CT_Size "len"
        (tern (bin CB_Lt (bin CB_Sub (v "n") (v "off")) (zi 32))
              (bin CB_Sub (v "n") (v "off"))
              (zi 32));
      CS_DeclArr false false CT_U16 "mb" [32%nat] None;
      CS_DeclArr false false CT_U16 "vb" [32%nat] None;
      cdecl_v CT_U16 "ms_in" (fld (idx (v "m_m7") (v "b")) "scale");
      cdecl_v CT_U16 "vs_in" (fld (idx (v "v_m7") (v "b")) "scale");
      for_sz "i" (zi 0) (v "len") [
        decl CT_U16 "mi_prev"
          (tern (v "ms_in")
                (call "m32_dequant_elem"
                  [zi 7; v "ms_in"; call "m32_unpack_u8" [idx (fld (idx (v "m_m7") (v "b")) "qs") (v "i")]])
                (zi 0));
        decl CT_U16 "vi_prev"
          (tern (v "vs_in")
                (call "m32_dequant_elem"
                  [zi 7; v "vs_in"; call "m32_unpack_u8" [idx (fld (idx (v "v_m7") (v "b")) "qs") (v "i")]])
                (zi 0));
        decl CT_U16 "gi" (idx (v "g") (bin CB_Add (v "off") (v "i")));
        decl CT_U16 "mi" (call "p16_add" [call "p16_mul" [v "b1"; v "mi_prev"]; call "p16_mul" [v "omb1"; v "gi"]]);
        decl CT_U16 "vi" (call "p16_add" [call "p16_mul" [v "b2"; v "vi_prev"]; call "p16_mul" [v "omb2"; call "p16_mul" [v "gi"; v "gi"]]]);
        set (idx (v "mb") (v "i")) (v "mi");
        set (idx (v "vb") (v "i")) (v "vi");
        decl CT_U16 "m_hat" (call "p16_mul" [v "mi"; v "inv_1mb1t"]);
        decl CT_U16 "v_hat" (call "p16_mul" [v "vi"; v "inv_1mb2t"]);
        decl CT_U16 "upd" (call "p16_mul" [v "m_hat"; call "p16_rsqrt" [call "p16_add" [v "v_hat"; v "eps"]]]);
        CS_If (v "wd") [
          set (v "upd") (call "p16_add" [v "upd"; call "p16_mul" [v "wd"; idx (v "w") (bin CB_Add (v "off") (v "i"))]])
        ] [];
        set (idx (v "w") (bin CB_Add (v "off") (v "i")))
          (call "p16_sub" [idx (v "w") (bin CB_Add (v "off") (v "i")); call "p16_mul" [v "lr"; v "upd"]])
      ];
      decl CT_U16 "ms_out" (call "p16_max_r_vec" [v "mb"; v "len"]);
      decl CT_U16 "vs_out" (call "p16_max_r_vec" [v "vb"; v "len"]);
      set (fld (idx (v "m_m7") (v "b")) "scale") (v "ms_out");
      set (fld (idx (v "m_m7") (v "b")) "len") (cast CT_U8 (v "len"));
      set (fld (idx (v "v_m7") (v "b")) "scale") (v "vs_out");
      set (fld (idx (v "v_m7") (v "b")) "len") (cast CT_U8 (v "len"));
      for_sz "i" (zi 0) (v "len") [
        set (idx (fld (idx (v "m_m7") (v "b")) "qs") (v "i"))
          (call "m32_pack_u8" [call "m32_quant_elem" [zi 7; v "ms_out"; idx (v "mb") (v "i")]]);
        set (idx (fld (idx (v "v_m7") (v "b")) "qs") (v "i"))
          (call "m32_pack_u8" [call "m32_quant_elem" [zi 7; v "vs_out"; idx (v "vb") (v "i")]])
      ]
    ]
  ].

(* Training parameter / layer / model structs *)
Definition struct_train_param : cdecl :=
  CD_TypedefStruct "ptlf_train_param_t" [
    CF_Field u16p "w" None;
    CF_Field m32p "m_m7" None;
    CF_Field m32p "v_m7" None;
    CF_Field CT_Size "n_rows" None;
    CF_Field CT_Size "n_cols" None;
    CF_Field CT_Size "n" None;
    CF_Field CT_Size "n_blocks" None;
    CF_Field CT_Int "owns_w" None;
    CF_Field CT_Int "rotated" None
  ].

Definition struct_train_layer : cdecl :=
  CD_TypedefStruct "ptlf_train_layer_t" [
    CF_Field param_t "attn_norm" None;
    CF_Field param_t "attn_q_norm" None;
    CF_Field param_t "attn_k_norm" None;
    CF_Field param_t "wq" None;
    CF_Field param_t "wk" None;
    CF_Field param_t "wv" None;
    CF_Field param_t "wo" None;
    CF_Field param_t "bq" None;
    CF_Field param_t "bk" None;
    CF_Field param_t "bv" None;
    CF_Field param_t "ffn_norm" None;
    CF_Field param_t "w_gate" None;
    CF_Field param_t "w_up" None;
    CF_Field param_t "w_down" None;
    (* MoE fields *)
    CF_Field CT_Int "n_expert" None;
    CF_Field CT_Int "n_expert_used" None;
    CF_Field CT_Int "moe_norm_weights" None;
    CF_Field CT_Size "ff_exp_dim" None;
    CF_Field CT_U16 "swiglu_alpha" None;
    CF_Field CT_U16 "swiglu_limit" None;
    CF_Field param_t "ffn_gate_inp" None;
    CF_Field param_t "ffn_gate_inp_b" None;
    CF_Field param_t "w_gate_exps" None;
    CF_Field param_t "w_up_exps" None;
    CF_Field param_t "w_down_exps" None;
    CF_Field param_t "w_gate_exps_b" None;
    CF_Field param_t "w_up_exps_b" None;
    CF_Field param_t "w_down_exps_b" None;
    CF_Field param_t "w_gate_shexp" None;
    CF_Field param_t "w_up_shexp" None;
    CF_Field param_t "w_down_shexp" None;
    (* DeltaNet / SSM fields *)
    CF_Field CT_Int "is_recr" None;
    CF_Field CT_Int "dn_d_conv" None;
    CF_Field CT_Int "dn_head_k_dim" None;
    CF_Field CT_Int "dn_head_v_dim" None;
    CF_Field CT_Int "dn_n_k_heads" None;
    CF_Field CT_Int "dn_n_v_heads" None;
    CF_Field CT_U16 "dn_eps" None;
    CF_Field param_t "wqkv" None;
    CF_Field param_t "wqkv_gate" None;
    CF_Field param_t "wqkv_z" None;
    CF_Field param_t "ssm_beta" None;
    CF_Field param_t "ssm_alpha" None;
    CF_Field param_t "ssm_ba" None;
    CF_Field param_t "ssm_out" None;
    CF_Field param_t "ssm_conv1d" None;
    CF_Field param_t "ssm_dt" None;
    CF_Field param_t "ssm_a" None;
    CF_Field param_t "ssm_norm" None
  ].

Definition struct_train_model : cdecl :=
  CD_TypedefStruct "ptlf_train_model_t" [
    CF_Field CT_Int "n_layer" None;
    CF_Field CT_Int "n_embd" None;
    CF_Field CT_Int "n_ff" None;
    CF_Field CT_Int "n_head" None;
    CF_Field CT_Int "n_head_kv" None;
    CF_Field CT_Int "head_dim" None;
    CF_Field CT_Int "rope_type" None;
    CF_Field CT_Int "n_vocab" None;
    CF_Field CT_U16 "freq_base_p16" None;
    CF_Field CT_U16 "eps_p16" None;
    CF_Field CT_U16 "attn_scale" None;
    CF_Field CT_Int "use_adamw" None;
    CF_Field CT_Int "step" None;
    CF_Field CT_U16 "b1_t" None;
    CF_Field CT_U16 "b2_t" None;
    CF_Field CT_Int "tied_out" None;
    CF_Field cu32p "rope_step" None;
    CF_Field cu16p "sin_qtr" None;
    CF_Field u16p "grad_scratch" None;
    CF_Field CT_Size "grad_scratch_cap" None;
    CF_Field param_t "tok_embd" None;
    CF_Field param_t "output_norm" None;
    CF_Field param_t "output_w" None;
    CF_Field layerp "layers" None
  ].

(* Model lifecycle & helpers *)
Definition fn_param_init : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_train_param_init"
    [(paramp, "p"); (cu16p, "src"); (CT_Size, "n_rows"); (CT_Size, "n_cols");
     (CT_Int, "inplace"); (CT_Int, "rotate"); (CT_Int, "already_rotated"); (szp, "max_n")] [
    set (arr (v "p") "n_rows") (v "n_rows");
    set (arr (v "p") "n_cols") (v "n_cols");
    set (arr (v "p") "n") (bin CB_Mul (v "n_rows") (v "n_cols"));
    set (arr (v "p") "n_blocks") (bin CB_Div (bin CB_Add (arr (v "p") "n") (zi 31)) (zi 32));
    set (arr (v "p") "m_m7") (v "NULL");
    set (arr (v "p") "v_m7") (v "NULL");
    set (arr (v "p") "owns_w") (zi 0);
    set (arr (v "p") "rotated") (zi 0);
    CS_If (bin CB_LOr (lnot (v "src")) (bin CB_Eq (arr (v "p") "n") (zi 0))) [
      set (arr (v "p") "w") (v "NULL");
      set (arr (v "p") "n") (zi 0);
      set (arr (v "p") "n_blocks") (zi 0);
      CS_Return None
    ] [];
    CS_If (bin CB_Gt (arr (v "p") "n") (deref (v "max_n"))) [
      set (deref (v "max_n")) (arr (v "p") "n")
    ] [];
    CS_If (v "inplace") [
      set (arr (v "p") "w") (cast u16p (cast CT_UIntPtr (v "src")));
      set (arr (v "p") "owns_w") (zi 0)
    ] [
      set (arr (v "p") "w") (malloc_u16 (arr (v "p") "n"));
      stmt_call "memcpy" [arr (v "p") "w"; v "src"; bin CB_Mul (arr (v "p") "n") (CE_Sizeof CT_U16)];
      set (arr (v "p") "owns_w") (zi 1)
    ];
    CS_If (v "rotate") [
      CS_If (lnot (v "already_rotated")) [
        stmt_call "ptlf_had32_fwd_mat_inplace" [arr (v "p") "w"; v "n_rows"; v "n_cols"]
      ] [];
      set (arr (v "p") "rotated") (zi 1)
    ] []
  ].

Definition fn_param_free : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_train_param_free" [(paramp, "p")] [
    CS_If (arr (v "p") "owns_w") [free_e (arr (v "p") "w")] [];
    free_e (arr (v "p") "m_m7");
    free_e (arr (v "p") "v_m7");
    set (arr (v "p") "w") (v "NULL");
    set (arr (v "p") "m_m7") (v "NULL");
    set (arr (v "p") "v_m7") (v "NULL");
    set (arr (v "p") "owns_w") (zi 0);
    set (arr (v "p") "rotated") (zi 0)
  ].

Definition fn_model_from_packed_ex : cdecl :=
  CD_StaticInlineFn modelp "ptlf_train_model_from_packed_ex"
    [(cpackedp, "pm"); (CT_Int, "use_adamw"); (CT_Int, "inplace")] [
    decl modelp "tm" (cast modelp (call "calloc" [zi 1; CE_Sizeof model_t]));
    set (arr (v "tm") "n_layer") (arr (v "pm") "n_layer");
    set (arr (v "tm") "n_embd") (arr (v "pm") "n_embd");
    set (arr (v "tm") "n_ff") (arr (v "pm") "n_ff");
    set (arr (v "tm") "n_head") (arr (v "pm") "n_head");
    set (arr (v "tm") "n_head_kv") (arr (v "pm") "n_head_kv");
    set (arr (v "tm") "head_dim") (arr (v "pm") "head_dim");
    set (arr (v "tm") "rope_type") (arr (v "pm") "rope_type");
    set (arr (v "tm") "n_vocab") (arr (v "pm") "n_vocab");
    set (arr (v "tm") "freq_base_p16") (arr (v "pm") "freq_base_p16");
    set (arr (v "tm") "eps_p16") (arr (v "pm") "eps_p16");
    set (arr (v "tm") "attn_scale") (arr (v "pm") "attn_scale");
    set (arr (v "tm") "use_adamw") (v "use_adamw");
    set (arr (v "tm") "b1_t") (v "PTLF_ONE16");
    set (arr (v "tm") "b2_t") (v "PTLF_ONE16");
    set (arr (v "tm") "rope_step") (arr (v "pm") "rope_step");
    set (arr (v "tm") "sin_qtr") (arr (v "pm") "sin_qtr");
    decl CT_Size "max_n" (zi 0);
    decl CT_Int "tied_out"
      (bin CB_LAnd
        (bin CB_Ne (fld (arr (v "pm") "output_w_raw") "data") (v "NULL"))
        (bin CB_Eq (fld (arr (v "pm") "output_w_raw") "data") (arr (v "pm") "tok_embd")));
    set (arr (v "tm") "tied_out") (v "tied_out");
    stmt_call "ptlf_train_param_init"
      [addr (arr (v "tm") "tok_embd"); arr (v "pm") "tok_embd";
       cast CT_Size (arr (v "pm") "n_vocab"); cast CT_Size (arr (v "pm") "n_embd");
       v "inplace"; zi 1; zi 0; addr (v "max_n")];
    stmt_call "ptlf_train_param_init"
      [addr (arr (v "tm") "output_norm"); arr (v "pm") "output_norm";
       zi 1; cast CT_Size (arr (v "pm") "n_embd");
       v "inplace"; zi 0; zi 0; addr (v "max_n")];
    CS_If (v "tied_out") [
      set (arr (v "tm") "output_w") (arr (v "tm") "tok_embd");
      set (fld (arr (v "tm") "output_w") "owns_w") (zi 0)
    ] [
      stmt_call "ptlf_train_param_init"
        [addr (arr (v "tm") "output_w"); fld (arr (v "pm") "output_w_raw") "data";
         fld (arr (v "pm") "output_w_raw") "n_rows"; fld (arr (v "pm") "output_w_raw") "n_cols";
         v "inplace"; zi 1; zi 0; addr (v "max_n")]
    ];
    set (arr (v "tm") "layers")
      (cast layerp (call "calloc" [cast CT_Size (arr (v "pm") "n_layer"); CE_Sizeof layer_t]));
    for_int "l" (zi 0) (arr (v "pm") "n_layer") [
      decl cpackedlp "s" (addr (idx (arr (v "pm") "layers") (v "l")));
      decl layerp "d" (addr (idx (arr (v "tm") "layers") (v "l")));
      stmt_call "ptlf_train_param_init"
        [addr (arr (v "d") "attn_norm"); arr (v "s") "attn_norm";
         zi 1; cast CT_Size (arr (v "pm") "n_embd"); v "inplace"; zi 0; zi 0; addr (v "max_n")];
      stmt_call "ptlf_train_param_init"
        [addr (arr (v "d") "attn_q_norm"); arr (v "s") "attn_q_norm";
         zi 1; cast CT_Size (arr (v "pm") "head_dim"); v "inplace"; zi 0; zi 0; addr (v "max_n")];
      stmt_call "ptlf_train_param_init"
        [addr (arr (v "d") "attn_k_norm"); arr (v "s") "attn_k_norm";
         zi 1; cast CT_Size (arr (v "pm") "head_dim"); v "inplace"; zi 0; zi 0; addr (v "max_n")];
      stmt_call "ptlf_train_param_init"
        [addr (arr (v "d") "wq"); fld (arr (v "s") "wq_raw") "data";
         fld (arr (v "s") "wq_raw") "n_rows"; fld (arr (v "s") "wq_raw") "n_cols";
         v "inplace"; zi 1; zi 0; addr (v "max_n")];
      stmt_call "ptlf_train_param_init"
        [addr (arr (v "d") "wk"); fld (arr (v "s") "wk_raw") "data";
         fld (arr (v "s") "wk_raw") "n_rows"; fld (arr (v "s") "wk_raw") "n_cols";
         v "inplace"; zi 1; zi 0; addr (v "max_n")];
      stmt_call "ptlf_train_param_init"
        [addr (arr (v "d") "wv"); fld (arr (v "s") "wv_raw") "data";
         fld (arr (v "s") "wv_raw") "n_rows"; fld (arr (v "s") "wv_raw") "n_cols";
         v "inplace"; zi 1; zi 0; addr (v "max_n")];
      stmt_call "ptlf_train_param_init"
        [addr (arr (v "d") "wo"); fld (arr (v "s") "wo_raw") "data";
         fld (arr (v "s") "wo_raw") "n_rows"; fld (arr (v "s") "wo_raw") "n_cols";
         v "inplace"; zi 1; zi 0; addr (v "max_n")];
      stmt_call "ptlf_train_param_init"
        [addr (arr (v "d") "bq"); arr (v "s") "bq";
         zi 1; fld (arr (v "s") "wq_raw") "n_rows"; v "inplace"; zi 0; zi 0; addr (v "max_n")];
      stmt_call "ptlf_train_param_init"
        [addr (arr (v "d") "bk"); arr (v "s") "bk";
         zi 1; fld (arr (v "s") "wk_raw") "n_rows"; v "inplace"; zi 0; zi 0; addr (v "max_n")];
      stmt_call "ptlf_train_param_init"
        [addr (arr (v "d") "bv"); arr (v "s") "bv";
         zi 1; fld (arr (v "s") "wv_raw") "n_rows"; v "inplace"; zi 0; zi 0; addr (v "max_n")];
      stmt_call "ptlf_train_param_init"
        [addr (arr (v "d") "ffn_norm"); arr (v "s") "ffn_norm";
         zi 1; cast CT_Size (arr (v "pm") "n_embd"); v "inplace"; zi 0; zi 0; addr (v "max_n")];
      stmt_call "ptlf_train_param_init"
        [addr (arr (v "d") "w_gate"); fld (arr (v "s") "w_gate_raw") "data";
         fld (arr (v "s") "w_gate_raw") "n_rows"; fld (arr (v "s") "w_gate_raw") "n_cols";
         v "inplace"; zi 1; zi 0; addr (v "max_n")];
      stmt_call "ptlf_train_param_init"
        [addr (arr (v "d") "w_up"); fld (arr (v "s") "w_up_raw") "data";
         fld (arr (v "s") "w_up_raw") "n_rows"; fld (arr (v "s") "w_up_raw") "n_cols";
         v "inplace"; zi 1; zi 0; addr (v "max_n")];
      stmt_call "ptlf_train_param_init"
        [addr (arr (v "d") "w_down"); fld (arr (v "s") "w_down_raw") "data";
         fld (arr (v "s") "w_down_raw") "n_rows"; fld (arr (v "s") "w_down_raw") "n_cols";
         v "inplace"; zi 1; zi 0; addr (v "max_n")];
      (* MoE parameters *)
      set (arr (v "d") "n_expert") (arr (v "s") "n_expert");
      set (arr (v "d") "n_expert_used") (arr (v "s") "n_expert_used");
      set (arr (v "d") "moe_norm_weights") (arr (v "s") "moe_norm_weights");
      set (arr (v "d") "ff_exp_dim") (fld (arr (v "s") "w_gate_exps_raw") "n_rows");
      set (arr (v "d") "swiglu_alpha") (arr (v "s") "swiglu_alpha");
      set (arr (v "d") "swiglu_limit") (arr (v "s") "swiglu_limit");
      stmt_call "ptlf_train_param_init"
        [addr (arr (v "d") "ffn_gate_inp"); fld (arr (v "s") "ffn_gate_inp_raw") "data";
         fld (arr (v "s") "ffn_gate_inp_raw") "n_rows"; fld (arr (v "s") "ffn_gate_inp_raw") "n_cols";
         v "inplace"; zi 0; zi 0; addr (v "max_n")];
      stmt_call "ptlf_train_param_init"
        [addr (arr (v "d") "ffn_gate_inp_b"); arr (v "s") "ffn_gate_inp_b";
         zi 1; fld (arr (v "s") "ffn_gate_inp_raw") "n_rows";
         v "inplace"; zi 0; zi 0; addr (v "max_n")];
      decl CT_Size "tmp_max" (zi 0);
      stmt_call "ptlf_train_param_init"
        [addr (arr (v "d") "w_gate_exps"); fld (arr (v "s") "w_gate_exps_raw") "data";
         bin CB_Mul (fld (arr (v "s") "w_gate_exps_raw") "n_experts") (fld (arr (v "s") "w_gate_exps_raw") "n_rows");
         fld (arr (v "s") "w_gate_exps_raw") "n_cols";
         v "inplace"; zi 0; zi 0; addr (v "tmp_max")];
      CS_If (fld (arr (v "d") "w_gate_exps") "w") [
        decl CT_Size "en" (bin CB_Mul (fld (arr (v "s") "w_gate_exps_raw") "n_rows") (fld (arr (v "s") "w_gate_exps_raw") "n_cols"));
        set (fld (arr (v "d") "w_gate_exps") "n_blocks")
          (bin CB_Mul (fld (arr (v "s") "w_gate_exps_raw") "n_experts") (bin CB_Div (bin CB_Add (v "en") (zi 31)) (zi 32)));
        CS_If (bin CB_Gt (v "en") (v "max_n")) [set (v "max_n") (v "en")] []
      ] [];
      stmt_call "ptlf_train_param_init"
        [addr (arr (v "d") "w_up_exps"); fld (arr (v "s") "w_up_exps_raw") "data";
         bin CB_Mul (fld (arr (v "s") "w_up_exps_raw") "n_experts") (fld (arr (v "s") "w_up_exps_raw") "n_rows");
         fld (arr (v "s") "w_up_exps_raw") "n_cols";
         v "inplace"; zi 0; zi 0; addr (v "tmp_max")];
      CS_If (fld (arr (v "d") "w_up_exps") "w") [
        decl CT_Size "en" (bin CB_Mul (fld (arr (v "s") "w_up_exps_raw") "n_rows") (fld (arr (v "s") "w_up_exps_raw") "n_cols"));
        set (fld (arr (v "d") "w_up_exps") "n_blocks")
          (bin CB_Mul (fld (arr (v "s") "w_up_exps_raw") "n_experts") (bin CB_Div (bin CB_Add (v "en") (zi 31)) (zi 32)));
        CS_If (bin CB_Gt (v "en") (v "max_n")) [set (v "max_n") (v "en")] []
      ] [];
      stmt_call "ptlf_train_param_init"
        [addr (arr (v "d") "w_down_exps"); fld (arr (v "s") "w_down_exps_raw") "data";
         bin CB_Mul (fld (arr (v "s") "w_down_exps_raw") "n_experts") (fld (arr (v "s") "w_down_exps_raw") "n_rows");
         fld (arr (v "s") "w_down_exps_raw") "n_cols";
         v "inplace"; zi 0; zi 0; addr (v "tmp_max")];
      CS_If (fld (arr (v "d") "w_down_exps") "w") [
        decl CT_Size "en" (bin CB_Mul (fld (arr (v "s") "w_down_exps_raw") "n_rows") (fld (arr (v "s") "w_down_exps_raw") "n_cols"));
        set (fld (arr (v "d") "w_down_exps") "n_blocks")
          (bin CB_Mul (fld (arr (v "s") "w_down_exps_raw") "n_experts") (bin CB_Div (bin CB_Add (v "en") (zi 31)) (zi 32)));
        CS_If (bin CB_Gt (v "en") (v "max_n")) [set (v "max_n") (v "en")] []
      ] [];
      stmt_call "ptlf_train_param_init"
        [addr (arr (v "d") "w_gate_exps_b"); arr (v "s") "w_gate_exps_b";
         fld (arr (v "s") "w_gate_exps_raw") "n_experts"; fld (arr (v "s") "w_gate_exps_raw") "n_rows";
         v "inplace"; zi 0; zi 0; addr (v "tmp_max")];
      CS_If (fld (arr (v "d") "w_gate_exps_b") "w") [
        decl CT_Size "en" (fld (arr (v "s") "w_gate_exps_raw") "n_rows");
        set (fld (arr (v "d") "w_gate_exps_b") "n_blocks")
          (bin CB_Mul (fld (arr (v "s") "w_gate_exps_raw") "n_experts") (bin CB_Div (bin CB_Add (v "en") (zi 31)) (zi 32)));
        CS_If (bin CB_Gt (v "en") (v "max_n")) [set (v "max_n") (v "en")] []
      ] [];
      stmt_call "ptlf_train_param_init"
        [addr (arr (v "d") "w_up_exps_b"); arr (v "s") "w_up_exps_b";
         fld (arr (v "s") "w_up_exps_raw") "n_experts"; fld (arr (v "s") "w_up_exps_raw") "n_rows";
         v "inplace"; zi 0; zi 0; addr (v "tmp_max")];
      CS_If (fld (arr (v "d") "w_up_exps_b") "w") [
        decl CT_Size "en" (fld (arr (v "s") "w_up_exps_raw") "n_rows");
        set (fld (arr (v "d") "w_up_exps_b") "n_blocks")
          (bin CB_Mul (fld (arr (v "s") "w_up_exps_raw") "n_experts") (bin CB_Div (bin CB_Add (v "en") (zi 31)) (zi 32)));
        CS_If (bin CB_Gt (v "en") (v "max_n")) [set (v "max_n") (v "en")] []
      ] [];
      stmt_call "ptlf_train_param_init"
        [addr (arr (v "d") "w_down_exps_b"); arr (v "s") "w_down_exps_b";
         fld (arr (v "s") "w_down_exps_raw") "n_experts"; fld (arr (v "s") "w_down_exps_raw") "n_rows";
         v "inplace"; zi 0; zi 0; addr (v "tmp_max")];
      CS_If (fld (arr (v "d") "w_down_exps_b") "w") [
        decl CT_Size "en" (fld (arr (v "s") "w_down_exps_raw") "n_rows");
        set (fld (arr (v "d") "w_down_exps_b") "n_blocks")
          (bin CB_Mul (fld (arr (v "s") "w_down_exps_raw") "n_experts") (bin CB_Div (bin CB_Add (v "en") (zi 31)) (zi 32)));
        CS_If (bin CB_Gt (v "en") (v "max_n")) [set (v "max_n") (v "en")] []
      ] [];
      stmt_call "ptlf_train_param_init"
        [addr (arr (v "d") "w_gate_shexp"); fld (arr (v "s") "w_gate_shexp_raw") "data";
         fld (arr (v "s") "w_gate_shexp_raw") "n_rows"; fld (arr (v "s") "w_gate_shexp_raw") "n_cols";
         v "inplace"; zi 0; zi 0; addr (v "max_n")];
      stmt_call "ptlf_train_param_init"
        [addr (arr (v "d") "w_up_shexp"); fld (arr (v "s") "w_up_shexp_raw") "data";
         fld (arr (v "s") "w_up_shexp_raw") "n_rows"; fld (arr (v "s") "w_up_shexp_raw") "n_cols";
         v "inplace"; zi 0; zi 0; addr (v "max_n")];
      stmt_call "ptlf_train_param_init"
        [addr (arr (v "d") "w_down_shexp"); fld (arr (v "s") "w_down_shexp_raw") "data";
         fld (arr (v "s") "w_down_shexp_raw") "n_rows"; fld (arr (v "s") "w_down_shexp_raw") "n_cols";
         v "inplace"; zi 0; zi 0; addr (v "max_n")];
      (* DeltaNet / SSM parameters *)
      set (arr (v "d") "is_recr") (arr (v "s") "is_recr");
      set (arr (v "d") "dn_d_conv") (arr (v "s") "dn_d_conv");
      set (arr (v "d") "dn_head_k_dim") (arr (v "s") "dn_head_k_dim");
      set (arr (v "d") "dn_head_v_dim") (arr (v "s") "dn_head_v_dim");
      set (arr (v "d") "dn_n_k_heads") (arr (v "s") "dn_n_k_heads");
      set (arr (v "d") "dn_n_v_heads") (arr (v "s") "dn_n_v_heads");
      set (arr (v "d") "dn_eps") (arr (v "s") "dn_eps");
      decl CT_Size "dn_conv_ch"
        (bin CB_Add (bin CB_Mul (bin CB_Mul (cast CT_Size (arr (v "s") "dn_head_k_dim")) (cast CT_Size (arr (v "s") "dn_n_k_heads"))) (zi 2))
                    (bin CB_Mul (cast CT_Size (arr (v "s") "dn_head_v_dim")) (cast CT_Size (arr (v "s") "dn_n_v_heads"))));
      stmt_call "ptlf_train_param_init"
        [addr (arr (v "d") "wqkv"); fld (arr (v "s") "wqkv_raw") "data";
         fld (arr (v "s") "wqkv_raw") "n_rows"; fld (arr (v "s") "wqkv_raw") "n_cols";
         v "inplace"; zi 0; zi 0; addr (v "max_n")];
      stmt_call "ptlf_train_param_init"
        [addr (arr (v "d") "wqkv_gate"); fld (arr (v "s") "wqkv_gate_raw") "data";
         fld (arr (v "s") "wqkv_gate_raw") "n_rows"; fld (arr (v "s") "wqkv_gate_raw") "n_cols";
         v "inplace"; zi 0; zi 0; addr (v "max_n")];
      stmt_call "ptlf_train_param_init"
        [addr (arr (v "d") "wqkv_z"); fld (arr (v "s") "wqkv_z_raw") "data";
         fld (arr (v "s") "wqkv_z_raw") "n_rows"; fld (arr (v "s") "wqkv_z_raw") "n_cols";
         v "inplace"; zi 0; zi 0; addr (v "max_n")];
      stmt_call "ptlf_train_param_init"
        [addr (arr (v "d") "ssm_beta"); fld (arr (v "s") "ssm_beta_raw") "data";
         fld (arr (v "s") "ssm_beta_raw") "n_rows"; fld (arr (v "s") "ssm_beta_raw") "n_cols";
         v "inplace"; zi 0; zi 0; addr (v "max_n")];
      stmt_call "ptlf_train_param_init"
        [addr (arr (v "d") "ssm_alpha"); fld (arr (v "s") "ssm_alpha_raw") "data";
         fld (arr (v "s") "ssm_alpha_raw") "n_rows"; fld (arr (v "s") "ssm_alpha_raw") "n_cols";
         v "inplace"; zi 0; zi 0; addr (v "max_n")];
      stmt_call "ptlf_train_param_init"
        [addr (arr (v "d") "ssm_ba"); fld (arr (v "s") "ssm_ba_raw") "data";
         fld (arr (v "s") "ssm_ba_raw") "n_rows"; fld (arr (v "s") "ssm_ba_raw") "n_cols";
         v "inplace"; zi 0; zi 0; addr (v "max_n")];
      stmt_call "ptlf_train_param_init"
        [addr (arr (v "d") "ssm_out"); fld (arr (v "s") "ssm_out_raw") "data";
         fld (arr (v "s") "ssm_out_raw") "n_rows"; fld (arr (v "s") "ssm_out_raw") "n_cols";
         v "inplace"; zi 0; zi 0; addr (v "max_n")];
      stmt_call "ptlf_train_param_init"
        [addr (arr (v "d") "ssm_conv1d"); arr (v "s") "ssm_conv1d";
         v "dn_conv_ch"; cast CT_Size (arr (v "s") "dn_d_conv");
         v "inplace"; zi 0; zi 0; addr (v "max_n")];
      stmt_call "ptlf_train_param_init"
        [addr (arr (v "d") "ssm_dt"); arr (v "s") "ssm_dt";
         zi 1; cast CT_Size (arr (v "s") "dn_n_v_heads");
         v "inplace"; zi 0; zi 0; addr (v "max_n")];
      stmt_call "ptlf_train_param_init"
        [addr (arr (v "d") "ssm_a"); arr (v "s") "ssm_a";
         zi 1; cast CT_Size (arr (v "s") "dn_n_v_heads");
         v "inplace"; zi 0; zi 0; addr (v "max_n")];
      stmt_call "ptlf_train_param_init"
        [addr (arr (v "d") "ssm_norm"); arr (v "s") "ssm_norm";
         zi 1; cast CT_Size (arr (v "s") "dn_head_v_dim");
         v "inplace"; zi 0; zi 0; addr (v "max_n")]
    ];
    set (arr (v "tm") "grad_scratch_cap") (v "max_n");
    set (arr (v "tm") "grad_scratch")
      (cast u16p (call "calloc" [tern (v "max_n") (v "max_n") (zi 1); CE_Sizeof CT_U16]));
    CS_Return (Some (v "tm"))
  ].

Definition fn_model_from_packed : cdecl :=
  CD_StaticInlineFn modelp "ptlf_train_model_from_packed"
    [(cpackedp, "pm"); (CT_Int, "use_adamw")] [
    CS_Return (Some (call "ptlf_train_model_from_packed_ex" [v "pm"; v "use_adamw"; zi 0]))
  ].

Definition fn_model_free : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_train_model_free" [(modelp, "tm")] [
    CS_If (lnot (v "tm")) [CS_Return None] [];
    free_e (arr (v "tm") "grad_scratch");
    stmt_call "ptlf_train_param_free" [addr (arr (v "tm") "tok_embd")];
    stmt_call "ptlf_train_param_free" [addr (arr (v "tm") "output_norm")];
    stmt_call "ptlf_train_param_free" [addr (arr (v "tm") "output_w")];
    for_int "l" (zi 0) (arr (v "tm") "n_layer") [
      decl layerp "d" (addr (idx (arr (v "tm") "layers") (v "l")));
      stmt_call "ptlf_train_param_free" [addr (arr (v "d") "attn_norm")];
      stmt_call "ptlf_train_param_free" [addr (arr (v "d") "attn_q_norm")];
      stmt_call "ptlf_train_param_free" [addr (arr (v "d") "attn_k_norm")];
      stmt_call "ptlf_train_param_free" [addr (arr (v "d") "wq")];
      stmt_call "ptlf_train_param_free" [addr (arr (v "d") "wk")];
      stmt_call "ptlf_train_param_free" [addr (arr (v "d") "wv")];
      stmt_call "ptlf_train_param_free" [addr (arr (v "d") "wo")];
      stmt_call "ptlf_train_param_free" [addr (arr (v "d") "bq")];
      stmt_call "ptlf_train_param_free" [addr (arr (v "d") "bk")];
      stmt_call "ptlf_train_param_free" [addr (arr (v "d") "bv")];
      stmt_call "ptlf_train_param_free" [addr (arr (v "d") "ffn_norm")];
      stmt_call "ptlf_train_param_free" [addr (arr (v "d") "w_gate")];
      stmt_call "ptlf_train_param_free" [addr (arr (v "d") "w_up")];
      stmt_call "ptlf_train_param_free" [addr (arr (v "d") "w_down")];
      stmt_call "ptlf_train_param_free" [addr (arr (v "d") "ffn_gate_inp")];
      stmt_call "ptlf_train_param_free" [addr (arr (v "d") "ffn_gate_inp_b")];
      stmt_call "ptlf_train_param_free" [addr (arr (v "d") "w_gate_exps")];
      stmt_call "ptlf_train_param_free" [addr (arr (v "d") "w_up_exps")];
      stmt_call "ptlf_train_param_free" [addr (arr (v "d") "w_down_exps")];
      stmt_call "ptlf_train_param_free" [addr (arr (v "d") "w_gate_exps_b")];
      stmt_call "ptlf_train_param_free" [addr (arr (v "d") "w_up_exps_b")];
      stmt_call "ptlf_train_param_free" [addr (arr (v "d") "w_down_exps_b")];
      stmt_call "ptlf_train_param_free" [addr (arr (v "d") "w_gate_shexp")];
      stmt_call "ptlf_train_param_free" [addr (arr (v "d") "w_up_shexp")];
      stmt_call "ptlf_train_param_free" [addr (arr (v "d") "w_down_shexp")];
      stmt_call "ptlf_train_param_free" [addr (arr (v "d") "wqkv")];
      stmt_call "ptlf_train_param_free" [addr (arr (v "d") "wqkv_gate")];
      stmt_call "ptlf_train_param_free" [addr (arr (v "d") "wqkv_z")];
      stmt_call "ptlf_train_param_free" [addr (arr (v "d") "ssm_beta")];
      stmt_call "ptlf_train_param_free" [addr (arr (v "d") "ssm_alpha")];
      stmt_call "ptlf_train_param_free" [addr (arr (v "d") "ssm_ba")];
      stmt_call "ptlf_train_param_free" [addr (arr (v "d") "ssm_out")];
      stmt_call "ptlf_train_param_free" [addr (arr (v "d") "ssm_conv1d")];
      stmt_call "ptlf_train_param_free" [addr (arr (v "d") "ssm_dt")];
      stmt_call "ptlf_train_param_free" [addr (arr (v "d") "ssm_a")];
      stmt_call "ptlf_train_param_free" [addr (arr (v "d") "ssm_norm")]
    ];
    free_e (arr (v "tm") "layers");
    free_e (v "tm")
  ].

Definition fn_gemm_mt : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_train_gemm_mt"
    [(u16p, "dst"); (cu16p, "W"); (cu16p, "X");
     (CT_Size, "n_rows"); (CT_Size, "n_cols"); (CT_Size, "n_tokens")] [
    CS_If (call "ptlf_train_amx_gemm" [v "dst"; v "X"; v "W"; v "n_tokens"; v "n_rows"; v "n_cols"])
      [CS_Return None] [];
    CS_IfDef "defined(_OPENMP)" [
      CS_Pragma "omp parallel";
      CS_Block [
        decl CT_Int "ith" (call "omp_get_thread_num" []);
        decl CT_Int "nth" (call "omp_get_num_threads" []);
        decl CT_Size "r0" (bin CB_Div (bin CB_Mul (v "n_rows") (cast CT_Size (v "ith"))) (cast CT_Size (v "nth")));
        decl CT_Size "r1" (bin CB_Div (bin CB_Mul (v "n_rows") (cast CT_Size (bin CB_Add (v "ith") (zi 1)))) (cast CT_Size (v "nth")));
        CS_If (bin CB_Eq (v "n_tokens") (zi 1))
          [stmt_call "ptlf_p16_gemv" [v "dst"; v "W"; v "X"; v "n_rows"; v "n_cols"; v "r0"; v "r1"]]
          [stmt_call "ptlf_p16_gemm" [v "dst"; v "W"; v "X"; v "n_rows"; v "n_cols"; v "n_tokens"; v "r0"; v "r1"]]
      ]
    ] [
      CS_If (bin CB_Eq (v "n_tokens") (zi 1))
        [stmt_call "ptlf_p16_gemv" [v "dst"; v "W"; v "X"; v "n_rows"; v "n_cols"; zi 0; v "n_rows"]]
        [stmt_call "ptlf_p16_gemm" [v "dst"; v "W"; v "X"; v "n_rows"; v "n_cols"; v "n_tokens"; zi 0; v "n_rows"]]
    ]
  ].

Definition fn_param_step : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_train_param_step"
    [(paramp, "p"); (cu16p, "g"); (CT_Int, "use_adamw");
     (CT_U16, "lr"); (CT_U16, "b1"); (CT_U16, "b2");
     (CT_U16, "inv_1mb1t"); (CT_U16, "inv_1mb2t"); (CT_U16, "eps"); (CT_U16, "wd")] [
    CS_If (bin CB_LOr (lnot (arr (v "p") "w")) (bin CB_Eq (arr (v "p") "n") (zi 0)))
      [CS_Return None] [];
    CS_If (lnot (arr (v "p") "m_m7")) [
      set (arr (v "p") "m_m7") (call "ptlf_train_alloc_m7_zero" [arr (v "p") "n_blocks"])
    ] [];
    CS_If (v "use_adamw") [
      CS_If (lnot (arr (v "p") "v_m7")) [
        set (arr (v "p") "v_m7") (call "ptlf_train_alloc_m7_zero" [arr (v "p") "n_blocks"])
      ] [];
      stmt_call "ptlf_p16_adamw_step_m7"
        [arr (v "p") "w"; arr (v "p") "m_m7"; arr (v "p") "v_m7"; v "g";
         v "lr"; v "b1"; v "b2"; v "inv_1mb1t"; v "inv_1mb2t"; v "eps"; v "wd";
         arr (v "p") "n"; arr (v "p") "n_blocks"]
    ] [
      stmt_call "ptlf_p16_sgd_step_m7"
        [arr (v "p") "w"; arr (v "p") "m_m7"; v "g";
         v "lr"; v "b1"; v "wd"; arr (v "p") "n"; arr (v "p") "n_blocks"]
    ]
  ].

(* Sparse slice update for a single active MoE expert *)
Definition fn_param_step_slice : cdecl :=
  CD_StaticInlineFn CT_Void "ptlf_train_param_step_slice"
    [(paramp, "p"); (CT_Size, "slice_idx"); (CT_Size, "slice_n"); (cu16p, "g"); (CT_Int, "use_adamw");
     (CT_U16, "lr"); (CT_U16, "b1"); (CT_U16, "b2");
     (CT_U16, "inv_1mb1t"); (CT_U16, "inv_1mb2t"); (CT_U16, "eps"); (CT_U16, "wd")] [
    CS_If (bin CB_LOr (lnot (arr (v "p") "w")) (bin CB_Eq (v "slice_n") (zi 0)))
      [CS_Return None] [];
    CS_If (lnot (arr (v "p") "m_m7")) [
      set (arr (v "p") "m_m7") (call "ptlf_train_alloc_m7_zero" [arr (v "p") "n_blocks"])
    ] [];
    cdecl_v CT_Size "s_blks" (bin CB_Div (bin CB_Add (v "slice_n") (zi 31)) (zi 32));
    cdecl_v CT_Size "w_off" (bin CB_Mul (v "slice_idx") (v "slice_n"));
    cdecl_v CT_Size "b_off" (bin CB_Mul (v "slice_idx") (v "s_blks"));
    CS_If (v "use_adamw") [
      CS_If (lnot (arr (v "p") "v_m7")) [
        set (arr (v "p") "v_m7") (call "ptlf_train_alloc_m7_zero" [arr (v "p") "n_blocks"])
      ] [];
      stmt_call "ptlf_p16_adamw_step_m7"
        [bin CB_Add (arr (v "p") "w") (v "w_off");
         bin CB_Add (arr (v "p") "m_m7") (v "b_off");
         bin CB_Add (arr (v "p") "v_m7") (v "b_off");
         v "g"; v "lr"; v "b1"; v "b2"; v "inv_1mb1t"; v "inv_1mb2t"; v "eps"; v "wd";
         v "slice_n"; v "s_blks"]
    ] [
      stmt_call "ptlf_p16_sgd_step_m7"
        [bin CB_Add (arr (v "p") "w") (v "w_off");
         bin CB_Add (arr (v "p") "m_m7") (v "b_off");
         v "g"; v "lr"; v "b1"; v "wd"; v "slice_n"; v "s_blks"]
    ]
  ].

(* Full forward + fused backward/update step *)
Definition train_step_fwd_attn_dn : list cstmt := [
  cdecl_v CT_Int "dk" (arr (v "ly") "dn_head_k_dim");
  cdecl_v CT_Int "dv" (arr (v "ly") "dn_head_v_dim");
  cdecl_v CT_Int "n_kh" (arr (v "ly") "dn_n_k_heads");
  cdecl_v CT_Int "n_vh" (arr (v "ly") "dn_n_v_heads");
  cdecl_v CT_Size "key_dim" (bin CB_Mul (cast CT_Size (v "dk")) (cast CT_Size (v "n_kh")));
  cdecl_v CT_Size "val_dim" (bin CB_Mul (cast CT_Size (v "dv")) (cast CT_Size (v "n_vh")));
  cdecl_v CT_Size "conv_ch" (bin CB_Add (bin CB_Mul (zi 2) (v "key_dim")) (v "val_dim"));
  set (arr (v "ac") "dn_qkv_in") (malloc_u16 (bin CB_Mul (v "n_tokens") (v "conv_ch")));
  set (arr (v "ac") "dn_z") (calloc_u16 (bin CB_Mul (v "n_tokens") (v "val_dim")));
  CS_If (fld (arr (v "ly") "wqkv_z") "w") [
    cdecl_v CT_Size "qkvz_dim" (fld (arr (v "ly") "wqkv_z") "n_rows");
    decl u16p "qkvz" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "qkvz_dim")));
    stmt_call "ptlf_train_gemm_mt" [v "qkvz"; fld (arr (v "ly") "wqkv_z") "w"; arr (v "ac") "x_an"; v "qkvz_dim"; v "E"; v "n_tokens"];
    cdecl_v CT_Size "z_off" (bin CB_Sub (v "qkvz_dim") (v "val_dim"));
    for_sz "t" (zi 0) (v "n_tokens") [
      stmt_call "memcpy"
        [bin CB_Add (arr (v "ac") "dn_qkv_in") (bin CB_Mul (v "t") (v "conv_ch"));
         bin CB_Add (v "qkvz") (bin CB_Mul (v "t") (v "qkvz_dim"));
         bin CB_Mul (v "conv_ch") (CE_Sizeof CT_U16)];
      stmt_call "memcpy"
        [bin CB_Add (arr (v "ac") "dn_z") (bin CB_Mul (v "t") (v "val_dim"));
         bin CB_Add (bin CB_Add (v "qkvz") (bin CB_Mul (v "t") (v "qkvz_dim"))) (v "z_off");
         bin CB_Mul (v "val_dim") (CE_Sizeof CT_U16)]
    ];
    free_e (v "qkvz")
  ] [
    stmt_call "ptlf_train_gemm_mt" [arr (v "ac") "dn_qkv_in"; fld (arr (v "ly") "wqkv") "w"; arr (v "ac") "x_an"; v "conv_ch"; v "E"; v "n_tokens"];
    CS_If (fld (arr (v "ly") "wqkv_gate") "w") [
      stmt_call "ptlf_train_gemm_mt" [arr (v "ac") "dn_z"; fld (arr (v "ly") "wqkv_gate") "w"; arr (v "ac") "x_an"; v "val_dim"; v "E"; v "n_tokens"]
    ] []
  ];
  set (arr (v "ac") "dn_ba") (calloc_u16 (bin CB_Mul (v "n_tokens") (cast CT_Size (bin CB_Mul (zi 2) (v "n_vh")))));
  CS_If (fld (arr (v "ly") "ssm_ba") "w") [
    stmt_call "ptlf_train_gemm_mt" [arr (v "ac") "dn_ba"; fld (arr (v "ly") "ssm_ba") "w"; arr (v "ac") "x_an"; cast CT_Size (bin CB_Mul (zi 2) (v "n_vh")); v "E"; v "n_tokens"]
  ] [
    decl u16p "b_tmp" (calloc_u16 (bin CB_Mul (v "n_tokens") (cast CT_Size (v "n_vh"))));
    decl u16p "a_tmp" (calloc_u16 (bin CB_Mul (v "n_tokens") (cast CT_Size (v "n_vh"))));
    CS_If (fld (arr (v "ly") "ssm_beta") "w") [
      stmt_call "ptlf_train_gemm_mt" [v "b_tmp"; fld (arr (v "ly") "ssm_beta") "w"; arr (v "ac") "x_an"; cast CT_Size (v "n_vh"); v "E"; v "n_tokens"]
    ] [];
    CS_If (fld (arr (v "ly") "ssm_alpha") "w") [
      stmt_call "ptlf_train_gemm_mt" [v "a_tmp"; fld (arr (v "ly") "ssm_alpha") "w"; arr (v "ac") "x_an"; cast CT_Size (v "n_vh"); v "E"; v "n_tokens"]
    ] [];
    for_sz "t" (zi 0) (v "n_tokens") [
      stmt_call "memcpy"
        [bin CB_Add (arr (v "ac") "dn_ba") (bin CB_Mul (v "t") (cast CT_Size (bin CB_Mul (zi 2) (v "n_vh"))));
         bin CB_Add (v "b_tmp") (bin CB_Mul (v "t") (cast CT_Size (v "n_vh")));
         bin CB_Mul (cast CT_Size (v "n_vh")) (CE_Sizeof CT_U16)];
      stmt_call "memcpy"
        [bin CB_Add (bin CB_Add (arr (v "ac") "dn_ba") (bin CB_Mul (v "t") (cast CT_Size (bin CB_Mul (zi 2) (v "n_vh"))))) (cast CT_Size (v "n_vh"));
         bin CB_Add (v "a_tmp") (bin CB_Mul (v "t") (cast CT_Size (v "n_vh")));
         bin CB_Mul (cast CT_Size (v "n_vh")) (CE_Sizeof CT_U16)]
    ];
    free_e (v "b_tmp"); free_e (v "a_tmp")
  ];
  set (arr (v "ac") "dn_conv_pre") (malloc_u16 (bin CB_Mul (v "n_tokens") (v "conv_ch")));
  set (arr (v "ac") "dn_conv_qkv") (malloc_u16 (bin CB_Mul (v "n_tokens") (v "conv_ch")));
  stmt_call "ptlf_dn_conv_fwd"
    [arr (v "ac") "dn_conv_pre"; arr (v "ac") "dn_conv_qkv"; arr (v "ac") "dn_qkv_in";
     fld (arr (v "ly") "ssm_conv1d") "w"; v "n_tokens"; v "conv_ch"; arr (v "ly") "dn_d_conv"];
  set (arr (v "ac") "dn_S_hist")
    (calloc_u16 (bin CB_Mul (bin CB_Mul (bin CB_Add (v "n_tokens") (zi 1)) (cast CT_Size (v "n_vh")))
                            (bin CB_Mul (cast CT_Size (v "dv")) (cast CT_Size (v "dk")))));
  set (arr (v "ac") "dn_y") (malloc_u16 (bin CB_Mul (v "n_tokens") (v "val_dim")));
  set (arr (v "ac") "dn_y_irms") (malloc_u16 (bin CB_Mul (v "n_tokens") (cast CT_Size (v "n_vh"))));
  set (arr (v "ac") "dn_ctx") (malloc_u16 (bin CB_Mul (v "n_tokens") (v "val_dim")));
  stmt_call "ptlf_dn_rec_fwd"
    [arr (v "ac") "dn_ctx"; arr (v "ac") "dn_S_hist"; arr (v "ac") "dn_y"; arr (v "ac") "dn_y_irms";
     arr (v "ac") "dn_conv_qkv"; arr (v "ac") "dn_z"; arr (v "ac") "dn_ba";
     fld (arr (v "ly") "ssm_dt") "w"; fld (arr (v "ly") "ssm_a") "w"; fld (arr (v "ly") "ssm_norm") "w";
     v "dk"; v "dv"; v "n_kh"; v "n_vh"; arr (v "ly") "dn_eps"; v "n_tokens"];
  decl u16p "attn_out" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "E")));
  stmt_call "ptlf_train_gemm_mt" [v "attn_out"; fld (arr (v "ly") "ssm_out") "w"; arr (v "ac") "dn_ctx"; v "E"; v "val_dim"; v "n_tokens"];
  stmt_call "ptlf_p16_add_vec" [v "x"; arr (v "ac") "x_in"; v "attn_out"; bin CB_Mul (v "n_tokens") (v "E")];
  free_e (v "attn_out")
].

Definition train_step_fwd_attn_std : list cstmt := [
  CS_If (fld (arr (v "ly") "wq") "rotated") [
    stmt_call "ptlf_had32_fwd_mat_inplace" [arr (v "ac") "x_an"; v "n_tokens"; v "E"]
  ] [];
  decl u16p "q_pre" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "Q")));
  decl u16p "k_pre" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "KV")));
  set (arr (v "ac") "v") (malloc_u16 (bin CB_Mul (v "n_tokens") (v "KV")));
  stmt_call "ptlf_train_gemm_mt" [v "q_pre"; fld (arr (v "ly") "wq") "w"; arr (v "ac") "x_an"; v "Q"; v "E"; v "n_tokens"];
  stmt_call "ptlf_train_gemm_mt" [v "k_pre"; fld (arr (v "ly") "wk") "w"; arr (v "ac") "x_an"; v "KV"; v "E"; v "n_tokens"];
  stmt_call "ptlf_train_gemm_mt" [arr (v "ac") "v"; fld (arr (v "ly") "wv") "w"; arr (v "ac") "x_an"; v "KV"; v "E"; v "n_tokens"];
  for_sz "t" (zi 0) (v "n_tokens") [
    CS_If (fld (arr (v "ly") "bq") "w") [
      stmt_call "ptlf_p16_add_vec"
        [bin CB_Add (v "q_pre") (bin CB_Mul (v "t") (v "Q"));
         bin CB_Add (v "q_pre") (bin CB_Mul (v "t") (v "Q"));
         fld (arr (v "ly") "bq") "w"; v "Q"]
    ] [];
    CS_If (fld (arr (v "ly") "bk") "w") [
      stmt_call "ptlf_p16_add_vec"
        [bin CB_Add (v "k_pre") (bin CB_Mul (v "t") (v "KV"));
         bin CB_Add (v "k_pre") (bin CB_Mul (v "t") (v "KV"));
         fld (arr (v "ly") "bk") "w"; v "KV"]
    ] [];
    CS_If (fld (arr (v "ly") "bv") "w") [
      stmt_call "ptlf_p16_add_vec"
        [bin CB_Add (arr (v "ac") "v") (bin CB_Mul (v "t") (v "KV"));
         bin CB_Add (arr (v "ac") "v") (bin CB_Mul (v "t") (v "KV"));
         fld (arr (v "ly") "bv") "w"; v "KV"]
    ] []
  ];
  CS_If (fld (arr (v "ly") "attn_q_norm") "w") [
    set (arr (v "ac") "q_pre_norm") (v "q_pre");
    set (arr (v "ac") "irms_q") (malloc_u16 (bin CB_Mul (v "n_tokens") (cast CT_Size (arr (v "tm") "n_head"))));
    decl u16p "q_norm" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "Q")));
    stmt_call "ptlf_p16_rmsnorm_head_fwd_save"
      [v "q_norm"; arr (v "ac") "irms_q"; arr (v "ac") "q_pre_norm";
       fld (arr (v "ly") "attn_q_norm") "w"; arr (v "tm") "eps_p16";
       v "n_tokens"; cast CT_Size (arr (v "tm") "n_head"); cast CT_Size (arr (v "tm") "head_dim")];
    set (v "q_pre") (v "q_norm")
  ] [];
  CS_If (fld (arr (v "ly") "attn_k_norm") "w") [
    set (arr (v "ac") "k_pre_norm") (v "k_pre");
    set (arr (v "ac") "irms_k") (malloc_u16 (bin CB_Mul (v "n_tokens") (cast CT_Size (arr (v "tm") "n_head_kv"))));
    decl u16p "k_norm" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "KV")));
    stmt_call "ptlf_p16_rmsnorm_head_fwd_save"
      [v "k_norm"; arr (v "ac") "irms_k"; arr (v "ac") "k_pre_norm";
       fld (arr (v "ly") "attn_k_norm") "w"; arr (v "tm") "eps_p16";
       v "n_tokens"; cast CT_Size (arr (v "tm") "n_head_kv"); cast CT_Size (arr (v "tm") "head_dim")];
    set (v "k_pre") (v "k_norm")
  ] [];
  set (arr (v "ac") "q_rope") (malloc_u16 (bin CB_Mul (v "n_tokens") (v "Q")));
  set (arr (v "ac") "k_rope") (malloc_u16 (bin CB_Mul (v "n_tokens") (v "KV")));
  stmt_call "ptlf_p16_rope_fwd_ex"
    [arr (v "ac") "q_rope"; v "q_pre"; v "pos";
     arr (v "tm") "head_dim"; arr (v "tm") "n_head"; arr (v "tm") "freq_base_p16"; arr (v "tm") "rope_type"; v "n_tokens";
     arr (v "tm") "rope_step"; arr (v "tm") "sin_qtr"];
  stmt_call "ptlf_p16_rope_fwd_ex"
    [arr (v "ac") "k_rope"; v "k_pre"; v "pos";
     arr (v "tm") "head_dim"; arr (v "tm") "n_head_kv"; arr (v "tm") "freq_base_p16"; arr (v "tm") "rope_type"; v "n_tokens";
     arr (v "tm") "rope_step"; arr (v "tm") "sin_qtr"];
  free_e (v "q_pre");
  free_e (v "k_pre");
  set (arr (v "ac") "probs")
    (malloc_u16 (bin CB_Mul (bin CB_Mul (cast CT_Size (arr (v "tm") "n_head")) (v "n_tokens")) (v "n_tokens")));
  set (arr (v "ac") "attn_ctx") (malloc_u16 (bin CB_Mul (v "n_tokens") (v "Q")));
  stmt_call "ptlf_p16_causal_attn_fwd"
    [arr (v "ac") "attn_ctx"; arr (v "ac") "probs"; arr (v "ac") "q_rope"; arr (v "ac") "k_rope"; arr (v "ac") "v";
     arr (v "tm") "n_head"; arr (v "tm") "n_head_kv"; arr (v "tm") "head_dim"; arr (v "tm") "attn_scale"; v "n_tokens"];
  CS_If (fld (arr (v "ly") "wo") "rotated") [
    stmt_call "ptlf_had32_fwd_mat_inplace" [arr (v "ac") "attn_ctx"; v "n_tokens"; v "Q"]
  ] [];
  decl u16p "attn_out" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "E")));
  stmt_call "ptlf_train_gemm_mt" [v "attn_out"; fld (arr (v "ly") "wo") "w"; arr (v "ac") "attn_ctx"; v "E"; v "Q"; v "n_tokens"];
  stmt_call "ptlf_p16_add_vec" [v "x"; arr (v "ac") "x_in"; v "attn_out"; bin CB_Mul (v "n_tokens") (v "E")];
  free_e (v "attn_out")
].

Definition train_step_fwd_ffn_moe : list cstmt := [
  cdecl_v CT_Size "n_exp" (cast CT_Size (arr (v "ly") "n_expert"));
  cdecl_v CT_Size "topk" (cast CT_Size (tern (bin CB_Gt (arr (v "ly") "n_expert_used") (zi 0)) (arr (v "ly") "n_expert_used") (zi 1)));
  cdecl_v CT_Size "Fe" (arr (v "ly") "ff_exp_dim");
  decl u16p "r_logits" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "n_exp")));
  stmt_call "ptlf_train_gemm_mt" [v "r_logits"; fld (arr (v "ly") "ffn_gate_inp") "w"; arr (v "ac") "x_fn"; v "n_exp"; v "E"; v "n_tokens"];
  CS_If (fld (arr (v "ly") "ffn_gate_inp_b") "w") [
    for_sz "t" (zi 0) (v "n_tokens") [
      stmt_call "ptlf_p16_add_vec"
        [bin CB_Add (v "r_logits") (bin CB_Mul (v "t") (v "n_exp"));
         bin CB_Add (v "r_logits") (bin CB_Mul (v "t") (v "n_exp"));
         fld (arr (v "ly") "ffn_gate_inp_b") "w"; v "n_exp"]
    ]
  ] [];
  set (arr (v "ac") "moe_ids") (cast i32p (call "malloc" [bin CB_Mul (bin CB_Mul (v "n_tokens") (v "topk")) (CE_Sizeof CT_I32)]));
  set (arr (v "ac") "moe_probs") (malloc_u16 (bin CB_Mul (v "n_tokens") (v "n_exp")));
  set (arr (v "ac") "moe_w") (malloc_u16 (bin CB_Mul (v "n_tokens") (v "topk")));
  set (arr (v "ac") "moe_w_sum") (malloc_u16 (v "n_tokens"));
  stmt_call "ptlf_moe_route_fwd"
    [arr (v "ac") "moe_ids"; arr (v "ac") "moe_probs"; arr (v "ac") "moe_w"; arr (v "ac") "moe_w_sum";
     v "r_logits"; v "n_tokens"; v "n_exp"; v "topk"; arr (v "ly") "moe_norm_weights"];
  free_e (v "r_logits");
  cdecl_v CT_Size "n_slots" (bin CB_Mul (v "n_tokens") (v "topk"));
  set (arr (v "ac") "moe_gate") (malloc_u16 (bin CB_Mul (v "n_slots") (v "Fe")));
  set (arr (v "ac") "moe_up") (malloc_u16 (bin CB_Mul (v "n_slots") (v "Fe")));
  set (arr (v "ac") "moe_h") (malloc_u16 (bin CB_Mul (v "n_slots") (v "Fe")));
  set (arr (v "ac") "moe_down") (malloc_u16 (bin CB_Mul (v "n_slots") (v "E")));
  decl u16p "ff_out" (calloc_u16 (bin CB_Mul (v "n_tokens") (v "E")));
  for_sz "t" (zi 0) (v "n_tokens") [
    decl cu16p "xt" (bin CB_Add (arr (v "ac") "x_fn") (bin CB_Mul (v "t") (v "E")));
    decl u16p "ft" (bin CB_Add (v "ff_out") (bin CB_Mul (v "t") (v "E")));
    for_sz "k" (zi 0) (v "topk") [
      decl CT_Size "slot" (bin CB_Add (bin CB_Mul (v "t") (v "topk")) (v "k"));
      decl CT_Size "e" (cast CT_Size (idx (arr (v "ac") "moe_ids") (v "slot")));
      decl u16p "mg" (bin CB_Add (arr (v "ac") "moe_gate") (bin CB_Mul (v "slot") (v "Fe")));
      decl u16p "mu" (bin CB_Add (arr (v "ac") "moe_up") (bin CB_Mul (v "slot") (v "Fe")));
      decl u16p "mh" (bin CB_Add (arr (v "ac") "moe_h") (bin CB_Mul (v "slot") (v "Fe")));
      decl u16p "md" (bin CB_Add (arr (v "ac") "moe_down") (bin CB_Mul (v "slot") (v "E")));
      stmt_call "ptlf_train_gemm_mt" [v "mg"; bin CB_Add (fld (arr (v "ly") "w_gate_exps") "w") (bin CB_Mul (bin CB_Mul (v "e") (v "Fe")) (v "E")); v "xt"; v "Fe"; v "E"; zi 1];
      stmt_call "ptlf_train_gemm_mt" [v "mu"; bin CB_Add (fld (arr (v "ly") "w_up_exps") "w") (bin CB_Mul (bin CB_Mul (v "e") (v "Fe")) (v "E")); v "xt"; v "Fe"; v "E"; zi 1];
      CS_If (fld (arr (v "ly") "w_gate_exps_b") "w") [
        stmt_call "ptlf_p16_add_vec" [v "mg"; v "mg"; bin CB_Add (fld (arr (v "ly") "w_gate_exps_b") "w") (bin CB_Mul (v "e") (v "Fe")); v "Fe"]
      ] [];
      CS_If (fld (arr (v "ly") "w_up_exps_b") "w") [
        stmt_call "ptlf_p16_add_vec" [v "mu"; v "mu"; bin CB_Add (fld (arr (v "ly") "w_up_exps_b") "w") (bin CB_Mul (v "e") (v "Fe")); v "Fe"]
      ] [];
      CS_If (bin CB_Ne (arr (v "ly") "swiglu_alpha") (zi 0)) [
        stmt_call "ptlf_p16_swiglu_clamped_fwd" [v "mh"; v "mg"; v "mu"; arr (v "ly") "swiglu_alpha"; arr (v "ly") "swiglu_limit"; v "Fe"]
      ] [
        stmt_call "ptlf_p16_swiglu_vec" [v "mh"; v "mg"; v "mu"; v "Fe"]
      ];
      stmt_call "ptlf_train_gemm_mt" [v "md"; bin CB_Add (fld (arr (v "ly") "w_down_exps") "w") (bin CB_Mul (bin CB_Mul (v "e") (v "E")) (v "Fe")); v "mh"; v "E"; v "Fe"; zi 1];
      CS_If (fld (arr (v "ly") "w_down_exps_b") "w") [
        stmt_call "ptlf_p16_add_vec" [v "md"; v "md"; bin CB_Add (fld (arr (v "ly") "w_down_exps_b") "w") (bin CB_Mul (v "e") (v "E")); v "E"]
      ] [];
      decl CT_U16 "wk" (idx (arr (v "ac") "moe_w") (v "slot"));
      for_sz "c" (zi 0) (v "E") [
        set (idx (v "ft") (v "c")) (call "p16_add" [idx (v "ft") (v "c"); call "p16_mul" [v "wk"; idx (v "md") (v "c")]])
      ]
    ]
  ];
  CS_If (fld (arr (v "ly") "w_gate_shexp") "w") [
    cdecl_v CT_Size "Fs" (fld (arr (v "ly") "w_gate_shexp") "n_rows");
    set (arr (v "ac") "sh_gate") (malloc_u16 (bin CB_Mul (v "n_tokens") (v "Fs")));
    set (arr (v "ac") "sh_up") (malloc_u16 (bin CB_Mul (v "n_tokens") (v "Fs")));
    set (arr (v "ac") "sh_h") (malloc_u16 (bin CB_Mul (v "n_tokens") (v "Fs")));
    stmt_call "ptlf_train_gemm_mt" [arr (v "ac") "sh_gate"; fld (arr (v "ly") "w_gate_shexp") "w"; arr (v "ac") "x_fn"; v "Fs"; v "E"; v "n_tokens"];
    stmt_call "ptlf_train_gemm_mt" [arr (v "ac") "sh_up"; fld (arr (v "ly") "w_up_shexp") "w"; arr (v "ac") "x_fn"; v "Fs"; v "E"; v "n_tokens"];
    stmt_call "ptlf_p16_swiglu_vec" [arr (v "ac") "sh_h"; arr (v "ac") "sh_gate"; arr (v "ac") "sh_up"; bin CB_Mul (v "n_tokens") (v "Fs")];
    decl u16p "sh_out" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "E")));
    stmt_call "ptlf_train_gemm_mt" [v "sh_out"; fld (arr (v "ly") "w_down_shexp") "w"; arr (v "ac") "sh_h"; v "E"; v "Fs"; v "n_tokens"];
    stmt_call "ptlf_p16_add_vec" [v "ff_out"; v "ff_out"; v "sh_out"; bin CB_Mul (v "n_tokens") (v "E")];
    free_e (v "sh_out")
  ] [];
  stmt_call "ptlf_p16_add_vec" [v "x"; arr (v "ac") "x_mid"; v "ff_out"; bin CB_Mul (v "n_tokens") (v "E")];
  free_e (v "ff_out")
].

Definition train_step_fwd_ffn_dense : list cstmt := [
  CS_If (fld (arr (v "ly") "w_gate") "rotated") [
    stmt_call "ptlf_had32_fwd_mat_inplace" [arr (v "ac") "x_fn"; v "n_tokens"; v "E"]
  ] [];
  set (arr (v "ac") "gate") (malloc_u16 (bin CB_Mul (v "n_tokens") (v "F")));
  set (arr (v "ac") "up") (malloc_u16 (bin CB_Mul (v "n_tokens") (v "F")));
  set (arr (v "ac") "ff_h") (malloc_u16 (bin CB_Mul (v "n_tokens") (v "F")));
  stmt_call "ptlf_train_gemm_mt" [arr (v "ac") "gate"; fld (arr (v "ly") "w_gate") "w"; arr (v "ac") "x_fn"; v "F"; v "E"; v "n_tokens"];
  stmt_call "ptlf_train_gemm_mt" [arr (v "ac") "up"; fld (arr (v "ly") "w_up") "w"; arr (v "ac") "x_fn"; v "F"; v "E"; v "n_tokens"];
  stmt_call "ptlf_p16_swiglu_vec" [arr (v "ac") "ff_h"; arr (v "ac") "gate"; arr (v "ac") "up"; bin CB_Mul (v "n_tokens") (v "F")];
  CS_If (fld (arr (v "ly") "w_down") "rotated") [
    stmt_call "ptlf_had32_fwd_mat_inplace" [arr (v "ac") "ff_h"; v "n_tokens"; v "F"]
  ] [];
  decl u16p "ff_out" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "E")));
  stmt_call "ptlf_train_gemm_mt" [v "ff_out"; fld (arr (v "ly") "w_down") "w"; arr (v "ac") "ff_h"; v "E"; v "F"; v "n_tokens"];
  stmt_call "ptlf_p16_add_vec" [v "x"; arr (v "ac") "x_mid"; v "ff_out"; bin CB_Mul (v "n_tokens") (v "E")];
  free_e (v "ff_out")
].

Definition train_step_fwd_layer : list cstmt := [
  decl layerp "ly" (addr (idx (arr (v "tm") "layers") (v "l")));
  decl actlp "ac" (addr (idx (v "acts") (v "l")));
  set (arr (v "ac") "x_in") (malloc_u16 (bin CB_Mul (v "n_tokens") (v "E")));
  stmt_call "memcpy" [arr (v "ac") "x_in"; v "x"; bin CB_Mul (bin CB_Mul (v "n_tokens") (v "E")) (CE_Sizeof CT_U16)];
  set (arr (v "ac") "x_an") (malloc_u16 (bin CB_Mul (v "n_tokens") (v "E")));
  set (arr (v "ac") "irms_a") (malloc_u16 (v "n_tokens"));
  stmt_call "ptlf_p16_rmsnorm_fwd_save"
    [arr (v "ac") "x_an"; arr (v "ac") "irms_a"; arr (v "ac") "x_in";
     fld (arr (v "ly") "attn_norm") "w"; arr (v "tm") "eps_p16"; v "n_tokens"; v "E"];
  CS_If (bin CB_Ne (arr (v "ly") "is_recr") (zi 0))
    train_step_fwd_attn_dn
    train_step_fwd_attn_std;
  set (arr (v "ac") "x_mid") (malloc_u16 (bin CB_Mul (v "n_tokens") (v "E")));
  stmt_call "memcpy" [arr (v "ac") "x_mid"; v "x"; bin CB_Mul (bin CB_Mul (v "n_tokens") (v "E")) (CE_Sizeof CT_U16)];
  set (arr (v "ac") "x_fn") (malloc_u16 (bin CB_Mul (v "n_tokens") (v "E")));
  set (arr (v "ac") "irms_f") (malloc_u16 (v "n_tokens"));
  stmt_call "ptlf_p16_rmsnorm_fwd_save"
    [arr (v "ac") "x_fn"; arr (v "ac") "irms_f"; arr (v "ac") "x_mid";
     fld (arr (v "ly") "ffn_norm") "w"; arr (v "tm") "eps_p16"; v "n_tokens"; v "E"];
  CS_If (bin CB_LAnd (bin CB_Gt (arr (v "ly") "n_expert") (zi 0)) (bin CB_Ne (fld (arr (v "ly") "w_gate_exps") "w") (v "NULL")))
    train_step_fwd_ffn_moe
    train_step_fwd_ffn_dense
].

Definition train_step_bwd_ffn_moe : list cstmt := [
  cdecl_v CT_Size "n_exp" (cast CT_Size (arr (v "ly") "n_expert"));
  cdecl_v CT_Size "topk" (cast CT_Size (tern (bin CB_Gt (arr (v "ly") "n_expert_used") (zi 0)) (arr (v "ly") "n_expert_used") (zi 1)));
  cdecl_v CT_Size "Fe" (arr (v "ly") "ff_exp_dim");
  cdecl_v CT_Size "n_slots" (bin CB_Mul (v "n_tokens") (v "topk"));
  decl u16p "d_x_fn" (calloc_u16 (bin CB_Mul (v "n_tokens") (v "E")));
  decl u16p "d_r_logits" (calloc_u16 (bin CB_Mul (v "n_tokens") (v "n_exp")));
  decl u16p "d_x_mid" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "E")));
  CS_If (fld (arr (v "ly") "w_gate_shexp") "w") [
    cdecl_v CT_Size "Fs" (fld (arr (v "ly") "w_gate_shexp") "n_rows");
    decl u16p "d_sh_h" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "Fs")));
    decl u16p "d_sh_g" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "Fs")));
    decl u16p "d_sh_u" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "Fs")));
    decl u16p "d_sh_x" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "E")));
    stmt_call "ptlf_p16_gemm_bwd_x" [v "d_sh_h"; v "dx"; fld (arr (v "ly") "w_down_shexp") "w"; v "n_tokens"; v "E"; v "Fs"];
    stmt_call "ptlf_p16_gemm_bwd_w" [v "gbuf"; v "dx"; arr (v "ac") "sh_h"; v "n_tokens"; v "E"; v "Fs"];
    step_param (addr (arr (v "ly") "w_down_shexp")) (v "wd");
    stmt_call "ptlf_p16_swiglu_bwd" [v "d_sh_g"; v "d_sh_u"; v "d_sh_h"; arr (v "ac") "sh_gate"; arr (v "ac") "sh_up"; bin CB_Mul (v "n_tokens") (v "Fs")];
    stmt_call "ptlf_p16_gemm_bwd_x" [v "d_sh_x"; v "d_sh_g"; fld (arr (v "ly") "w_gate_shexp") "w"; v "n_tokens"; v "Fs"; v "E"];
    stmt_call "ptlf_p16_add_vec" [v "d_x_fn"; v "d_x_fn"; v "d_sh_x"; bin CB_Mul (v "n_tokens") (v "E")];
    stmt_call "ptlf_p16_gemm_bwd_x" [v "d_sh_x"; v "d_sh_u"; fld (arr (v "ly") "w_up_shexp") "w"; v "n_tokens"; v "Fs"; v "E"];
    stmt_call "ptlf_p16_add_vec" [v "d_x_fn"; v "d_x_fn"; v "d_sh_x"; bin CB_Mul (v "n_tokens") (v "E")];
    stmt_call "ptlf_p16_gemm_bwd_w" [v "gbuf"; v "d_sh_g"; arr (v "ac") "x_fn"; v "n_tokens"; v "Fs"; v "E"];
    step_param (addr (arr (v "ly") "w_gate_shexp")) (v "wd");
    stmt_call "ptlf_p16_gemm_bwd_w" [v "gbuf"; v "d_sh_u"; arr (v "ac") "x_fn"; v "n_tokens"; v "Fs"; v "E"];
    step_param (addr (arr (v "ly") "w_up_shexp")) (v "wd");
    free_e (v "d_sh_h"); free_e (v "d_sh_g"); free_e (v "d_sh_u"); free_e (v "d_sh_x");
    free_e (arr (v "ac") "sh_gate"); free_e (arr (v "ac") "sh_up"); free_e (arr (v "ac") "sh_h")
  ] [];
  decl u16p "d_w" (malloc_u16 (v "topk"));
  decl u16p "d_psel" (malloc_u16 (v "topk"));
  decl u16p "g_full" (calloc_u16 (v "n_exp"));
  for_sz "t" (zi 0) (v "n_tokens") [
    decl cu16p "dxt" (bin CB_Add (v "dx") (bin CB_Mul (v "t") (v "E")));
    decl cu16p "pt" (bin CB_Add (arr (v "ac") "moe_probs") (bin CB_Mul (v "t") (v "n_exp")));
    decl u16p "drt" (bin CB_Add (v "d_r_logits") (bin CB_Mul (v "t") (v "n_exp")));
    decl CT_U16 "dot_w_dw" (zi 0);
    for_sz "k" (zi 0) (v "topk") [
      decl CT_Size "slot" (bin CB_Add (bin CB_Mul (v "t") (v "topk")) (v "k"));
      decl CT_U16 "dwk" (call "ptlf_p16_dot_vec" [v "dxt"; bin CB_Add (arr (v "ac") "moe_down") (bin CB_Mul (v "slot") (v "E")); v "E"]);
      set (idx (v "d_w") (v "k")) (v "dwk");
      set (v "dot_w_dw") (call "p16_add" [v "dot_w_dw"; call "p16_mul" [idx (arr (v "ac") "moe_w") (v "slot"); v "dwk"]])
    ];
    decl CT_U16 "wsum" (idx (arr (v "ac") "moe_w_sum") (v "t"));
    stmt_call "memset" [v "g_full"; zi 0; bin CB_Mul (v "n_exp") (CE_Sizeof CT_U16)];
    decl CT_U16 "dot_pg" (zi 0);
    for_sz "k" (zi 0) (v "topk") [
      decl CT_Size "slot" (bin CB_Add (bin CB_Mul (v "t") (v "topk")) (v "k"));
      decl CT_Size "e" (cast CT_Size (idx (arr (v "ac") "moe_ids") (v "slot")));
      decl CT_U16 "dpk"
        (tern (bin CB_LAnd (arr (v "ly") "moe_norm_weights") (bin CB_Ne (v "wsum") (zi 0)))
              (call "p16_div" [call "p16_sub" [idx (v "d_w") (v "k"); v "dot_w_dw"]; v "wsum"])
              (idx (v "d_w") (v "k")));
      set (idx (v "d_psel") (v "k")) (v "dpk");
      set (idx (v "g_full") (v "e")) (v "dpk");
      set (v "dot_pg") (call "p16_add" [v "dot_pg"; call "p16_mul" [idx (v "pt") (v "e"); v "dpk"]])
    ];
    for_sz "e" (zi 0) (v "n_exp") [
      set (idx (v "drt") (v "e")) (call "p16_mul" [idx (v "pt") (v "e"); call "p16_sub" [idx (v "g_full") (v "e"); v "dot_pg"]])
    ]
  ];
  free_e (v "d_w"); free_e (v "d_psel"); free_e (v "g_full");
  decl u16p "dx_r" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "E")));
  stmt_call "ptlf_p16_gemm_bwd_x" [v "dx_r"; v "d_r_logits"; fld (arr (v "ly") "ffn_gate_inp") "w"; v "n_tokens"; v "n_exp"; v "E"];
  stmt_call "ptlf_p16_add_vec" [v "d_x_fn"; v "d_x_fn"; v "dx_r"; bin CB_Mul (v "n_tokens") (v "E")];
  free_e (v "dx_r");
  stmt_call "ptlf_p16_gemm_bwd_w" [v "gbuf"; v "d_r_logits"; arr (v "ac") "x_fn"; v "n_tokens"; v "n_exp"; v "E"];
  step_param (addr (arr (v "ly") "ffn_gate_inp")) (v "wd");
  CS_If (fld (arr (v "ly") "ffn_gate_inp_b") "w") [
    stmt_call "ptlf_p16_bias_bwd" [v "gbuf"; v "d_r_logits"; v "n_tokens"; v "n_exp"];
    step_param (addr (arr (v "ly") "ffn_gate_inp_b")) (zi 0)
  ] [];
  free_e (v "d_r_logits");
  decl u8p "touched" (cast u8p (call "calloc" [v "n_exp"; CE_Sizeof CT_U8]));
  for_sz "s" (zi 0) (v "n_slots") [
    set (idx (v "touched") (idx (arr (v "ac") "moe_ids") (v "s"))) (zi 1)
  ];
  decl szp "e_toks" (cast szp (call "malloc" [bin CB_Mul (v "n_slots") (CE_Sizeof CT_Size)]));
  decl szp "e_slots" (cast szp (call "malloc" [bin CB_Mul (v "n_slots") (CE_Sizeof CT_Size)]));
  for_sz "e" (zi 0) (v "n_exp") [
    CS_If (lnot (idx (v "touched") (v "e"))) [CS_Continue] [];
    decl CT_Size "cnt" (zi 0);
    for_sz "t" (zi 0) (v "n_tokens") [
      for_sz "k" (zi 0) (v "topk") [
        decl CT_Size "slot" (bin CB_Add (bin CB_Mul (v "t") (v "topk")) (v "k"));
        CS_If (bin CB_Eq (cast CT_Size (idx (arr (v "ac") "moe_ids") (v "slot"))) (v "e")) [
          set (idx (v "e_toks") (v "cnt")) (v "t");
          set (idx (v "e_slots") (v "cnt")) (v "slot");
          inc "cnt"
        ] []
      ]
    ];
    decl u16p "e_x" (malloc_u16 (bin CB_Mul (v "cnt") (v "E")));
    decl u16p "e_dy" (malloc_u16 (bin CB_Mul (v "cnt") (v "E")));
    decl u16p "e_gate" (malloc_u16 (bin CB_Mul (v "cnt") (v "Fe")));
    decl u16p "e_up" (malloc_u16 (bin CB_Mul (v "cnt") (v "Fe")));
    decl u16p "e_h" (malloc_u16 (bin CB_Mul (v "cnt") (v "Fe")));
    for_sz "j" (zi 0) (v "cnt") [
      decl CT_Size "tj" (idx (v "e_toks") (v "j"));
      decl CT_Size "sj" (idx (v "e_slots") (v "j"));
      decl CT_U16 "wj" (idx (arr (v "ac") "moe_w") (v "sj"));
      stmt_call "memcpy" [bin CB_Add (v "e_x") (bin CB_Mul (v "j") (v "E")); bin CB_Add (arr (v "ac") "x_fn") (bin CB_Mul (v "tj") (v "E")); bin CB_Mul (v "E") (CE_Sizeof CT_U16)];
      stmt_call "memcpy" [bin CB_Add (v "e_gate") (bin CB_Mul (v "j") (v "Fe")); bin CB_Add (arr (v "ac") "moe_gate") (bin CB_Mul (v "sj") (v "Fe")); bin CB_Mul (v "Fe") (CE_Sizeof CT_U16)];
      stmt_call "memcpy" [bin CB_Add (v "e_up") (bin CB_Mul (v "j") (v "Fe")); bin CB_Add (arr (v "ac") "moe_up") (bin CB_Mul (v "sj") (v "Fe")); bin CB_Mul (v "Fe") (CE_Sizeof CT_U16)];
      stmt_call "memcpy" [bin CB_Add (v "e_h") (bin CB_Mul (v "j") (v "Fe")); bin CB_Add (arr (v "ac") "moe_h") (bin CB_Mul (v "sj") (v "Fe")); bin CB_Mul (v "Fe") (CE_Sizeof CT_U16)];
      decl u16p "dyj" (bin CB_Add (v "e_dy") (bin CB_Mul (v "j") (v "E")));
      decl cu16p "dxt" (bin CB_Add (v "dx") (bin CB_Mul (v "tj") (v "E")));
      for_sz "c" (zi 0) (v "E") [
        set (idx (v "dyj") (v "c")) (call "p16_mul" [v "wj"; idx (v "dxt") (v "c")])
      ]
    ];
    decl u16p "e_dh" (malloc_u16 (bin CB_Mul (v "cnt") (v "Fe")));
    decl u16p "e_dg" (malloc_u16 (bin CB_Mul (v "cnt") (v "Fe")));
    decl u16p "e_du" (malloc_u16 (bin CB_Mul (v "cnt") (v "Fe")));
    decl u16p "e_dx" (malloc_u16 (bin CB_Mul (v "cnt") (v "E")));
    decl u16p "e_dx2" (malloc_u16 (bin CB_Mul (v "cnt") (v "E")));
    stmt_call "ptlf_p16_gemm_bwd_x" [v "e_dh"; v "e_dy"; bin CB_Add (fld (arr (v "ly") "w_down_exps") "w") (bin CB_Mul (bin CB_Mul (v "e") (v "E")) (v "Fe")); v "cnt"; v "E"; v "Fe"];
    stmt_call "ptlf_p16_gemm_bwd_w" [v "gbuf"; v "e_dy"; v "e_h"; v "cnt"; v "E"; v "Fe"];
    step_param_slice (addr (arr (v "ly") "w_down_exps")) (v "e") (bin CB_Mul (v "E") (v "Fe")) (v "wd");
    CS_If (fld (arr (v "ly") "w_down_exps_b") "w") [
      stmt_call "ptlf_p16_bias_bwd" [v "gbuf"; v "e_dy"; v "cnt"; v "E"];
      step_param_slice (addr (arr (v "ly") "w_down_exps_b")) (v "e") (v "E") (zi 0)
    ] [];
    CS_If (bin CB_Ne (arr (v "ly") "swiglu_alpha") (zi 0)) [
      stmt_call "ptlf_p16_swiglu_clamped_bwd" [v "e_dg"; v "e_du"; v "e_dh"; v "e_gate"; v "e_up"; arr (v "ly") "swiglu_alpha"; arr (v "ly") "swiglu_limit"; bin CB_Mul (v "cnt") (v "Fe")]
    ] [
      stmt_call "ptlf_p16_swiglu_bwd" [v "e_dg"; v "e_du"; v "e_dh"; v "e_gate"; v "e_up"; bin CB_Mul (v "cnt") (v "Fe")]
    ];
    stmt_call "ptlf_p16_gemm_bwd_x" [v "e_dx"; v "e_dg"; bin CB_Add (fld (arr (v "ly") "w_gate_exps") "w") (bin CB_Mul (bin CB_Mul (v "e") (v "Fe")) (v "E")); v "cnt"; v "Fe"; v "E"];
    stmt_call "ptlf_p16_gemm_bwd_x" [v "e_dx2"; v "e_du"; bin CB_Add (fld (arr (v "ly") "w_up_exps") "w") (bin CB_Mul (bin CB_Mul (v "e") (v "Fe")) (v "E")); v "cnt"; v "Fe"; v "E"];
    stmt_call "ptlf_p16_add_vec" [v "e_dx"; v "e_dx"; v "e_dx2"; bin CB_Mul (v "cnt") (v "E")];
    for_sz "j" (zi 0) (v "cnt") [
      decl CT_Size "tj" (idx (v "e_toks") (v "j"));
      stmt_call "ptlf_p16_add_vec"
        [bin CB_Add (v "d_x_fn") (bin CB_Mul (v "tj") (v "E"));
         bin CB_Add (v "d_x_fn") (bin CB_Mul (v "tj") (v "E"));
         bin CB_Add (v "e_dx") (bin CB_Mul (v "j") (v "E")); v "E"]
    ];
    stmt_call "ptlf_p16_gemm_bwd_w" [v "gbuf"; v "e_dg"; v "e_x"; v "cnt"; v "Fe"; v "E"];
    step_param_slice (addr (arr (v "ly") "w_gate_exps")) (v "e") (bin CB_Mul (v "Fe") (v "E")) (v "wd");
    stmt_call "ptlf_p16_gemm_bwd_w" [v "gbuf"; v "e_du"; v "e_x"; v "cnt"; v "Fe"; v "E"];
    step_param_slice (addr (arr (v "ly") "w_up_exps")) (v "e") (bin CB_Mul (v "Fe") (v "E")) (v "wd");
    CS_If (fld (arr (v "ly") "w_gate_exps_b") "w") [
      stmt_call "ptlf_p16_bias_bwd" [v "gbuf"; v "e_dg"; v "cnt"; v "Fe"];
      step_param_slice (addr (arr (v "ly") "w_gate_exps_b")) (v "e") (v "Fe") (zi 0)
    ] [];
    CS_If (fld (arr (v "ly") "w_up_exps_b") "w") [
      stmt_call "ptlf_p16_bias_bwd" [v "gbuf"; v "e_du"; v "cnt"; v "Fe"];
      step_param_slice (addr (arr (v "ly") "w_up_exps_b")) (v "e") (v "Fe") (zi 0)
    ] [];
    free_e (v "e_x"); free_e (v "e_dy"); free_e (v "e_gate"); free_e (v "e_up"); free_e (v "e_h");
    free_e (v "e_dh"); free_e (v "e_dg"); free_e (v "e_du"); free_e (v "e_dx"); free_e (v "e_dx2")
  ];
  free_e (v "touched"); free_e (v "e_toks"); free_e (v "e_slots");
  stmt_call "ptlf_p16_rmsnorm_bwd" [v "d_x_mid"; v "gbuf"; v "d_x_fn"; arr (v "ac") "x_mid"; fld (arr (v "ly") "ffn_norm") "w"; arr (v "ac") "irms_f"; v "n_tokens"; v "E"];
  step_param (addr (arr (v "ly") "ffn_norm")) (zi 0);
  stmt_call "ptlf_p16_add_vec" [v "dx"; v "dx"; v "d_x_mid"; bin CB_Mul (v "n_tokens") (v "E")];
  free_e (v "d_x_fn"); free_e (v "d_x_mid");
  free_e (arr (v "ac") "moe_ids"); free_e (arr (v "ac") "moe_probs"); free_e (arr (v "ac") "moe_w");
  free_e (arr (v "ac") "moe_w_sum"); free_e (arr (v "ac") "moe_gate"); free_e (arr (v "ac") "moe_up");
  free_e (arr (v "ac") "moe_h"); free_e (arr (v "ac") "moe_down");
  free_e (arr (v "ac") "x_fn"); free_e (arr (v "ac") "irms_f"); free_e (arr (v "ac") "x_mid")
].

Definition train_step_bwd_ffn_dense : list cstmt := [
  decl u16p "d_ff_h" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "F")));
  decl u16p "d_gate" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "F")));
  decl u16p "d_up" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "F")));
  decl u16p "d_x_fn" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "E")));
  decl u16p "d_x_fn2" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "E")));
  decl u16p "d_x_mid" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "E")));
  stmt_call "ptlf_p16_gemm_bwd_x" [v "d_ff_h"; v "dx"; fld (arr (v "ly") "w_down") "w"; v "n_tokens"; v "E"; v "F"];
  CS_If (fld (arr (v "ly") "w_down") "rotated") [
    stmt_call "ptlf_had32_inv_mat_inplace" [v "d_ff_h"; v "n_tokens"; v "F"]
  ] [];
  stmt_call "ptlf_p16_gemm_bwd_w" [v "gbuf"; v "dx"; arr (v "ac") "ff_h"; v "n_tokens"; v "E"; v "F"];
  step_param (addr (arr (v "ly") "w_down")) (v "wd");
  stmt_call "ptlf_p16_swiglu_bwd" [v "d_gate"; v "d_up"; v "d_ff_h"; arr (v "ac") "gate"; arr (v "ac") "up"; bin CB_Mul (v "n_tokens") (v "F")];
  stmt_call "ptlf_p16_gemm_bwd_x" [v "d_x_fn"; v "d_gate"; fld (arr (v "ly") "w_gate") "w"; v "n_tokens"; v "F"; v "E"];
  stmt_call "ptlf_p16_gemm_bwd_x" [v "d_x_fn2"; v "d_up"; fld (arr (v "ly") "w_up") "w"; v "n_tokens"; v "F"; v "E"];
  stmt_call "ptlf_p16_add_vec" [v "d_x_fn"; v "d_x_fn"; v "d_x_fn2"; bin CB_Mul (v "n_tokens") (v "E")];
  CS_If (fld (arr (v "ly") "w_gate") "rotated") [
    stmt_call "ptlf_had32_inv_mat_inplace" [v "d_x_fn"; v "n_tokens"; v "E"]
  ] [];
  stmt_call "ptlf_p16_gemm_bwd_w" [v "gbuf"; v "d_gate"; arr (v "ac") "x_fn"; v "n_tokens"; v "F"; v "E"];
  step_param (addr (arr (v "ly") "w_gate")) (v "wd");
  stmt_call "ptlf_p16_gemm_bwd_w" [v "gbuf"; v "d_up"; arr (v "ac") "x_fn"; v "n_tokens"; v "F"; v "E"];
  step_param (addr (arr (v "ly") "w_up")) (v "wd");
  stmt_call "ptlf_p16_rmsnorm_bwd" [v "d_x_mid"; v "gbuf"; v "d_x_fn"; arr (v "ac") "x_mid"; fld (arr (v "ly") "ffn_norm") "w"; arr (v "ac") "irms_f"; v "n_tokens"; v "E"];
  step_param (addr (arr (v "ly") "ffn_norm")) (zi 0);
  stmt_call "ptlf_p16_add_vec" [v "dx"; v "dx"; v "d_x_mid"; bin CB_Mul (v "n_tokens") (v "E")];
  free_e (v "d_ff_h"); free_e (v "d_gate"); free_e (v "d_up");
  free_e (v "d_x_fn"); free_e (v "d_x_fn2"); free_e (v "d_x_mid");
  free_e (arr (v "ac") "gate"); free_e (arr (v "ac") "up"); free_e (arr (v "ac") "ff_h");
  free_e (arr (v "ac") "x_fn"); free_e (arr (v "ac") "irms_f"); free_e (arr (v "ac") "x_mid")
].

Definition train_step_bwd_attn_dn : list cstmt := [
  cdecl_v CT_Int "dk" (arr (v "ly") "dn_head_k_dim");
  cdecl_v CT_Int "dv" (arr (v "ly") "dn_head_v_dim");
  cdecl_v CT_Int "n_kh" (arr (v "ly") "dn_n_k_heads");
  cdecl_v CT_Int "n_vh" (arr (v "ly") "dn_n_v_heads");
  cdecl_v CT_Size "key_dim" (bin CB_Mul (cast CT_Size (v "dk")) (cast CT_Size (v "n_kh")));
  cdecl_v CT_Size "val_dim" (bin CB_Mul (cast CT_Size (v "dv")) (cast CT_Size (v "n_vh")));
  cdecl_v CT_Size "conv_ch" (bin CB_Add (bin CB_Mul (zi 2) (v "key_dim")) (v "val_dim"));
  decl u16p "d_dn_ctx" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "val_dim")));
  stmt_call "ptlf_p16_gemm_bwd_x" [v "d_dn_ctx"; v "dx"; fld (arr (v "ly") "ssm_out") "w"; v "n_tokens"; v "E"; v "val_dim"];
  stmt_call "ptlf_p16_gemm_bwd_w" [v "gbuf"; v "dx"; arr (v "ac") "dn_ctx"; v "n_tokens"; v "E"; v "val_dim"];
  step_param (addr (arr (v "ly") "ssm_out")) (v "wd");
  decl u16p "d_conv_qkv" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "conv_ch")));
  decl u16p "d_z" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "val_dim")));
  decl u16p "d_ba" (malloc_u16 (bin CB_Mul (v "n_tokens") (cast CT_Size (bin CB_Mul (zi 2) (v "n_vh")))));
  decl u16p "d_ssm_norm" (malloc_u16 (cast CT_Size (v "dv")));
  decl u16p "d_ssm_a" (malloc_u16 (cast CT_Size (v "n_vh")));
  decl u16p "d_ssm_dt" (malloc_u16 (cast CT_Size (v "n_vh")));
  stmt_call "ptlf_dn_rec_bwd"
    [v "d_conv_qkv"; v "d_z"; v "d_ba"; v "d_ssm_norm"; v "d_ssm_a"; v "d_ssm_dt";
     v "d_dn_ctx"; arr (v "ac") "dn_S_hist"; arr (v "ac") "dn_y"; arr (v "ac") "dn_y_irms";
     arr (v "ac") "dn_conv_qkv"; arr (v "ac") "dn_z"; arr (v "ac") "dn_ba";
     fld (arr (v "ly") "ssm_dt") "w"; fld (arr (v "ly") "ssm_a") "w"; fld (arr (v "ly") "ssm_norm") "w";
     v "dk"; v "dv"; v "n_kh"; v "n_vh"; arr (v "ly") "dn_eps"; v "n_tokens"];
  CS_If (fld (arr (v "ly") "ssm_norm") "w") [
    stmt_call "memcpy" [v "gbuf"; v "d_ssm_norm"; bin CB_Mul (cast CT_Size (v "dv")) (CE_Sizeof CT_U16)];
    step_param (addr (arr (v "ly") "ssm_norm")) (zi 0)
  ] [];
  CS_If (fld (arr (v "ly") "ssm_a") "w") [
    stmt_call "memcpy" [v "gbuf"; v "d_ssm_a"; bin CB_Mul (cast CT_Size (v "n_vh")) (CE_Sizeof CT_U16)];
    step_param (addr (arr (v "ly") "ssm_a")) (zi 0)
  ] [];
  CS_If (fld (arr (v "ly") "ssm_dt") "w") [
    stmt_call "memcpy" [v "gbuf"; v "d_ssm_dt"; bin CB_Mul (cast CT_Size (v "n_vh")) (CE_Sizeof CT_U16)];
    step_param (addr (arr (v "ly") "ssm_dt")) (zi 0)
  ] [];
  decl u16p "d_qkv_in" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "conv_ch")));
  stmt_call "ptlf_dn_conv_bwd"
    [v "d_qkv_in"; v "gbuf"; v "d_conv_qkv"; arr (v "ac") "dn_conv_pre"; arr (v "ac") "dn_qkv_in";
     fld (arr (v "ly") "ssm_conv1d") "w"; v "n_tokens"; v "conv_ch"; arr (v "ly") "dn_d_conv"];
  step_param (addr (arr (v "ly") "ssm_conv1d")) (v "wd");
  decl u16p "dx_an" (calloc_u16 (bin CB_Mul (v "n_tokens") (v "E")));
  decl u16p "dx_tmp" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "E")));
  decl u16p "dx_in" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "E")));
  CS_If (fld (arr (v "ly") "wqkv_z") "w") [
    cdecl_v CT_Size "qkvz_dim" (fld (arr (v "ly") "wqkv_z") "n_rows");
    cdecl_v CT_Size "z_off" (bin CB_Sub (v "qkvz_dim") (v "val_dim"));
    decl u16p "d_qkvz" (calloc_u16 (bin CB_Mul (v "n_tokens") (v "qkvz_dim")));
    for_sz "t" (zi 0) (v "n_tokens") [
      stmt_call "memcpy"
        [bin CB_Add (v "d_qkvz") (bin CB_Mul (v "t") (v "qkvz_dim"));
         bin CB_Add (v "d_qkv_in") (bin CB_Mul (v "t") (v "conv_ch"));
         bin CB_Mul (v "conv_ch") (CE_Sizeof CT_U16)];
      stmt_call "memcpy"
        [bin CB_Add (bin CB_Add (v "d_qkvz") (bin CB_Mul (v "t") (v "qkvz_dim"))) (v "z_off");
         bin CB_Add (v "d_z") (bin CB_Mul (v "t") (v "val_dim"));
         bin CB_Mul (v "val_dim") (CE_Sizeof CT_U16)]
    ];
    stmt_call "ptlf_p16_gemm_bwd_x" [v "dx_tmp"; v "d_qkvz"; fld (arr (v "ly") "wqkv_z") "w"; v "n_tokens"; v "qkvz_dim"; v "E"];
    stmt_call "ptlf_p16_add_vec" [v "dx_an"; v "dx_an"; v "dx_tmp"; bin CB_Mul (v "n_tokens") (v "E")];
    stmt_call "ptlf_p16_gemm_bwd_w" [v "gbuf"; v "d_qkvz"; arr (v "ac") "x_an"; v "n_tokens"; v "qkvz_dim"; v "E"];
    step_param (addr (arr (v "ly") "wqkv_z")) (v "wd");
    free_e (v "d_qkvz")
  ] [
    stmt_call "ptlf_p16_gemm_bwd_x" [v "dx_tmp"; v "d_qkv_in"; fld (arr (v "ly") "wqkv") "w"; v "n_tokens"; v "conv_ch"; v "E"];
    stmt_call "ptlf_p16_add_vec" [v "dx_an"; v "dx_an"; v "dx_tmp"; bin CB_Mul (v "n_tokens") (v "E")];
    stmt_call "ptlf_p16_gemm_bwd_w" [v "gbuf"; v "d_qkv_in"; arr (v "ac") "x_an"; v "n_tokens"; v "conv_ch"; v "E"];
    step_param (addr (arr (v "ly") "wqkv")) (v "wd");
    CS_If (fld (arr (v "ly") "wqkv_gate") "w") [
      stmt_call "ptlf_p16_gemm_bwd_x" [v "dx_tmp"; v "d_z"; fld (arr (v "ly") "wqkv_gate") "w"; v "n_tokens"; v "val_dim"; v "E"];
      stmt_call "ptlf_p16_add_vec" [v "dx_an"; v "dx_an"; v "dx_tmp"; bin CB_Mul (v "n_tokens") (v "E")];
      stmt_call "ptlf_p16_gemm_bwd_w" [v "gbuf"; v "d_z"; arr (v "ac") "x_an"; v "n_tokens"; v "val_dim"; v "E"];
      step_param (addr (arr (v "ly") "wqkv_gate")) (v "wd")
    ] []
  ];
  CS_If (fld (arr (v "ly") "ssm_ba") "w") [
    stmt_call "ptlf_p16_gemm_bwd_x" [v "dx_tmp"; v "d_ba"; fld (arr (v "ly") "ssm_ba") "w"; v "n_tokens"; cast CT_Size (bin CB_Mul (zi 2) (v "n_vh")); v "E"];
    stmt_call "ptlf_p16_add_vec" [v "dx_an"; v "dx_an"; v "dx_tmp"; bin CB_Mul (v "n_tokens") (v "E")];
    stmt_call "ptlf_p16_gemm_bwd_w" [v "gbuf"; v "d_ba"; arr (v "ac") "x_an"; v "n_tokens"; cast CT_Size (bin CB_Mul (zi 2) (v "n_vh")); v "E"];
    step_param (addr (arr (v "ly") "ssm_ba")) (v "wd")
  ] [
    decl u16p "d_b" (malloc_u16 (bin CB_Mul (v "n_tokens") (cast CT_Size (v "n_vh"))));
    decl u16p "d_a" (malloc_u16 (bin CB_Mul (v "n_tokens") (cast CT_Size (v "n_vh"))));
    for_sz "t" (zi 0) (v "n_tokens") [
      stmt_call "memcpy"
        [bin CB_Add (v "d_b") (bin CB_Mul (v "t") (cast CT_Size (v "n_vh")));
         bin CB_Add (v "d_ba") (bin CB_Mul (v "t") (cast CT_Size (bin CB_Mul (zi 2) (v "n_vh"))));
         bin CB_Mul (cast CT_Size (v "n_vh")) (CE_Sizeof CT_U16)];
      stmt_call "memcpy"
        [bin CB_Add (v "d_a") (bin CB_Mul (v "t") (cast CT_Size (v "n_vh")));
         bin CB_Add (bin CB_Add (v "d_ba") (bin CB_Mul (v "t") (cast CT_Size (bin CB_Mul (zi 2) (v "n_vh"))))) (cast CT_Size (v "n_vh"));
         bin CB_Mul (cast CT_Size (v "n_vh")) (CE_Sizeof CT_U16)]
    ];
    CS_If (fld (arr (v "ly") "ssm_beta") "w") [
      stmt_call "ptlf_p16_gemm_bwd_x" [v "dx_tmp"; v "d_b"; fld (arr (v "ly") "ssm_beta") "w"; v "n_tokens"; cast CT_Size (v "n_vh"); v "E"];
      stmt_call "ptlf_p16_add_vec" [v "dx_an"; v "dx_an"; v "dx_tmp"; bin CB_Mul (v "n_tokens") (v "E")];
      stmt_call "ptlf_p16_gemm_bwd_w" [v "gbuf"; v "d_b"; arr (v "ac") "x_an"; v "n_tokens"; cast CT_Size (v "n_vh"); v "E"];
      step_param (addr (arr (v "ly") "ssm_beta")) (v "wd")
    ] [];
    CS_If (fld (arr (v "ly") "ssm_alpha") "w") [
      stmt_call "ptlf_p16_gemm_bwd_x" [v "dx_tmp"; v "d_a"; fld (arr (v "ly") "ssm_alpha") "w"; v "n_tokens"; cast CT_Size (v "n_vh"); v "E"];
      stmt_call "ptlf_p16_add_vec" [v "dx_an"; v "dx_an"; v "dx_tmp"; bin CB_Mul (v "n_tokens") (v "E")];
      stmt_call "ptlf_p16_gemm_bwd_w" [v "gbuf"; v "d_a"; arr (v "ac") "x_an"; v "n_tokens"; cast CT_Size (v "n_vh"); v "E"];
      step_param (addr (arr (v "ly") "ssm_alpha")) (v "wd")
    ] [];
    free_e (v "d_b"); free_e (v "d_a")
  ];
  stmt_call "ptlf_p16_rmsnorm_bwd" [v "dx_in"; v "gbuf"; v "dx_an"; arr (v "ac") "x_in"; fld (arr (v "ly") "attn_norm") "w"; arr (v "ac") "irms_a"; v "n_tokens"; v "E"];
  step_param (addr (arr (v "ly") "attn_norm")) (zi 0);
  stmt_call "ptlf_p16_add_vec" [v "dx"; v "dx"; v "dx_in"; bin CB_Mul (v "n_tokens") (v "E")];
  free_e (v "d_dn_ctx"); free_e (v "d_conv_qkv"); free_e (v "d_z"); free_e (v "d_ba");
  free_e (v "d_ssm_norm"); free_e (v "d_ssm_a"); free_e (v "d_ssm_dt"); free_e (v "d_qkv_in");
  free_e (v "dx_an"); free_e (v "dx_tmp"); free_e (v "dx_in");
  free_e (arr (v "ac") "dn_qkv_in"); free_e (arr (v "ac") "dn_z"); free_e (arr (v "ac") "dn_ba");
  free_e (arr (v "ac") "dn_conv_pre"); free_e (arr (v "ac") "dn_conv_qkv");
  free_e (arr (v "ac") "dn_S_hist"); free_e (arr (v "ac") "dn_y"); free_e (arr (v "ac") "dn_y_irms");
  free_e (arr (v "ac") "dn_ctx"); free_e (arr (v "ac") "x_an"); free_e (arr (v "ac") "irms_a");
  free_e (arr (v "ac") "x_in")
].

Definition train_step_bwd_attn_std : list cstmt := [
  decl u16p "d_ctx" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "Q")));
  decl u16p "d_qr" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "Q")));
  decl u16p "d_kr" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "KV")));
  decl u16p "d_v" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "KV")));
  decl u16p "d_q" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "Q")));
  decl u16p "d_k" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "KV")));
  stmt_call "ptlf_p16_gemm_bwd_x" [v "d_ctx"; v "dx"; fld (arr (v "ly") "wo") "w"; v "n_tokens"; v "E"; v "Q"];
  CS_If (fld (arr (v "ly") "wo") "rotated") [
    stmt_call "ptlf_had32_inv_mat_inplace" [v "d_ctx"; v "n_tokens"; v "Q"]
  ] [];
  stmt_call "ptlf_p16_gemm_bwd_w" [v "gbuf"; v "dx"; arr (v "ac") "attn_ctx"; v "n_tokens"; v "E"; v "Q"];
  step_param (addr (arr (v "ly") "wo")) (v "wd");
  stmt_call "ptlf_p16_causal_attn_bwd"
    [v "d_qr"; v "d_kr"; v "d_v"; v "d_ctx"; arr (v "ac") "q_rope"; arr (v "ac") "k_rope";
     arr (v "ac") "v"; arr (v "ac") "probs";
     arr (v "tm") "n_head"; arr (v "tm") "n_head_kv"; arr (v "tm") "head_dim"; arr (v "tm") "attn_scale"; v "n_tokens"];
  stmt_call "ptlf_p16_rope_bwd_ex"
    [v "d_q"; v "d_qr"; v "pos"; arr (v "tm") "head_dim"; arr (v "tm") "n_head";
     arr (v "tm") "freq_base_p16"; arr (v "tm") "rope_type"; v "n_tokens";
     arr (v "tm") "rope_step"; arr (v "tm") "sin_qtr"];
  stmt_call "ptlf_p16_rope_bwd_ex"
    [v "d_k"; v "d_kr"; v "pos"; arr (v "tm") "head_dim"; arr (v "tm") "n_head_kv";
     arr (v "tm") "freq_base_p16"; arr (v "tm") "rope_type"; v "n_tokens";
     arr (v "tm") "rope_step"; arr (v "tm") "sin_qtr"];
  CS_If (fld (arr (v "ly") "attn_q_norm") "w") [
    decl u16p "d_q_pre" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "Q")));
    stmt_call "ptlf_p16_rmsnorm_head_bwd"
      [v "d_q_pre"; v "gbuf"; v "d_q"; arr (v "ac") "q_pre_norm";
       fld (arr (v "ly") "attn_q_norm") "w"; arr (v "ac") "irms_q";
       v "n_tokens"; cast CT_Size (arr (v "tm") "n_head"); cast CT_Size (arr (v "tm") "head_dim")];
    step_param (addr (arr (v "ly") "attn_q_norm")) (zi 0);
    stmt_call "memcpy" [v "d_q"; v "d_q_pre"; bin CB_Mul (bin CB_Mul (v "n_tokens") (v "Q")) (CE_Sizeof CT_U16)];
    free_e (v "d_q_pre"); free_e (arr (v "ac") "q_pre_norm"); free_e (arr (v "ac") "irms_q")
  ] [];
  CS_If (fld (arr (v "ly") "attn_k_norm") "w") [
    decl u16p "d_k_pre" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "KV")));
    stmt_call "ptlf_p16_rmsnorm_head_bwd"
      [v "d_k_pre"; v "gbuf"; v "d_k"; arr (v "ac") "k_pre_norm";
       fld (arr (v "ly") "attn_k_norm") "w"; arr (v "ac") "irms_k";
       v "n_tokens"; cast CT_Size (arr (v "tm") "n_head_kv"); cast CT_Size (arr (v "tm") "head_dim")];
    step_param (addr (arr (v "ly") "attn_k_norm")) (zi 0);
    stmt_call "memcpy" [v "d_k"; v "d_k_pre"; bin CB_Mul (bin CB_Mul (v "n_tokens") (v "KV")) (CE_Sizeof CT_U16)];
    free_e (v "d_k_pre"); free_e (arr (v "ac") "k_pre_norm"); free_e (arr (v "ac") "irms_k")
  ] [];
  CS_If (fld (arr (v "ly") "bq") "w") [
    stmt_call "ptlf_p16_bias_bwd" [v "gbuf"; v "d_q"; v "n_tokens"; v "Q"];
    step_param (addr (arr (v "ly") "bq")) (zi 0)
  ] [];
  CS_If (fld (arr (v "ly") "bk") "w") [
    stmt_call "ptlf_p16_bias_bwd" [v "gbuf"; v "d_k"; v "n_tokens"; v "KV"];
    step_param (addr (arr (v "ly") "bk")) (zi 0)
  ] [];
  CS_If (fld (arr (v "ly") "bv") "w") [
    stmt_call "ptlf_p16_bias_bwd" [v "gbuf"; v "d_v"; v "n_tokens"; v "KV"];
    step_param (addr (arr (v "ly") "bv")) (zi 0)
  ] [];
  decl u16p "dx_an" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "E")));
  decl u16p "dx_tmp" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "E")));
  decl u16p "dx_in" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "E")));
  stmt_call "ptlf_p16_gemm_bwd_x" [v "dx_an"; v "d_q"; fld (arr (v "ly") "wq") "w"; v "n_tokens"; v "Q"; v "E"];
  stmt_call "ptlf_p16_gemm_bwd_x" [v "dx_tmp"; v "d_k"; fld (arr (v "ly") "wk") "w"; v "n_tokens"; v "KV"; v "E"];
  stmt_call "ptlf_p16_add_vec" [v "dx_an"; v "dx_an"; v "dx_tmp"; bin CB_Mul (v "n_tokens") (v "E")];
  stmt_call "ptlf_p16_gemm_bwd_x" [v "dx_tmp"; v "d_v"; fld (arr (v "ly") "wv") "w"; v "n_tokens"; v "KV"; v "E"];
  stmt_call "ptlf_p16_add_vec" [v "dx_an"; v "dx_an"; v "dx_tmp"; bin CB_Mul (v "n_tokens") (v "E")];
  CS_If (fld (arr (v "ly") "wq") "rotated") [
    stmt_call "ptlf_had32_inv_mat_inplace" [v "dx_an"; v "n_tokens"; v "E"]
  ] [];
  stmt_call "ptlf_p16_gemm_bwd_w" [v "gbuf"; v "d_q"; arr (v "ac") "x_an"; v "n_tokens"; v "Q"; v "E"];
  step_param (addr (arr (v "ly") "wq")) (v "wd");
  stmt_call "ptlf_p16_gemm_bwd_w" [v "gbuf"; v "d_k"; arr (v "ac") "x_an"; v "n_tokens"; v "KV"; v "E"];
  step_param (addr (arr (v "ly") "wk")) (v "wd");
  stmt_call "ptlf_p16_gemm_bwd_w" [v "gbuf"; v "d_v"; arr (v "ac") "x_an"; v "n_tokens"; v "KV"; v "E"];
  step_param (addr (arr (v "ly") "wv")) (v "wd");
  stmt_call "ptlf_p16_rmsnorm_bwd" [v "dx_in"; v "gbuf"; v "dx_an"; arr (v "ac") "x_in"; fld (arr (v "ly") "attn_norm") "w"; arr (v "ac") "irms_a"; v "n_tokens"; v "E"];
  step_param (addr (arr (v "ly") "attn_norm")) (zi 0);
  stmt_call "ptlf_p16_add_vec" [v "dx"; v "dx"; v "dx_in"; bin CB_Mul (v "n_tokens") (v "E")];
  free_e (v "d_ctx"); free_e (v "d_qr"); free_e (v "d_kr"); free_e (v "d_v"); free_e (v "d_q"); free_e (v "d_k");
  free_e (v "dx_an"); free_e (v "dx_tmp"); free_e (v "dx_in");
  free_e (arr (v "ac") "q_rope"); free_e (arr (v "ac") "k_rope"); free_e (arr (v "ac") "v");
  free_e (arr (v "ac") "probs"); free_e (arr (v "ac") "attn_ctx"); free_e (arr (v "ac") "x_an");
  free_e (arr (v "ac") "irms_a"); free_e (arr (v "ac") "x_in")
].

Definition train_step_bwd_layer : list cstmt := [
  decl layerp "ly" (addr (idx (arr (v "tm") "layers") (v "l")));
  decl actlp "ac" (addr (idx (v "acts") (v "l")));
  CS_If (bin CB_LAnd (bin CB_Gt (arr (v "ly") "n_expert") (zi 0)) (bin CB_Ne (fld (arr (v "ly") "w_gate_exps") "w") (v "NULL")))
    train_step_bwd_ffn_moe
    train_step_bwd_ffn_dense;
  CS_If (bin CB_Ne (arr (v "ly") "is_recr") (zi 0))
    train_step_bwd_attn_dn
    train_step_bwd_attn_std
].

Definition fn_train_step : cdecl :=
  CD_StaticInlineFn CT_U16 "ptlf_train_step"
    [(modelp, "tm"); (ci32p, "tokens"); (ci32p, "targets");
     (CT_Size, "n_tokens"); (CT_U16, "lr"); (CT_U16, "wd")] [
    cdecl_v CT_Int "L" (arr (v "tm") "n_layer");
    cdecl_v CT_Size "E" (cast CT_Size (arr (v "tm") "n_embd"));
    cdecl_v CT_Size "F" (cast CT_Size (arr (v "tm") "n_ff"));
    cdecl_v CT_Size "Q" (bin CB_Mul (cast CT_Size (arr (v "tm") "n_head")) (cast CT_Size (arr (v "tm") "head_dim")));
    cdecl_v CT_Size "KV" (bin CB_Mul (cast CT_Size (arr (v "tm") "n_head_kv")) (cast CT_Size (arr (v "tm") "head_dim")));
    cdecl_v CT_Size "V" (cast CT_Size (arr (v "tm") "n_vocab"));
    cdecl_v CT_U16 "b1" (zi 16340);
    cdecl_v CT_U16 "b2" (zi 16383);
    cdecl_v CT_U16 "eps" (zi 10580);
    CS_If (bin CB_Ne (v "lr") (zi 0)) [
      add_eq (arr (v "tm") "step") (zi 1);
      set (arr (v "tm") "b1_t") (call "p16_mul" [arr (v "tm") "b1_t"; v "b1"]);
      set (arr (v "tm") "b2_t") (call "p16_mul" [arr (v "tm") "b2_t"; v "b2"])
    ] [];
    cdecl_v CT_U16 "inv_1mb1t" (call "p16_div" [v "PTLF_ONE16"; call "p16_sub" [v "PTLF_ONE16"; arr (v "tm") "b1_t"]]);
    cdecl_v CT_U16 "inv_1mb2t" (call "p16_div" [v "PTLF_ONE16"; call "p16_sub" [v "PTLF_ONE16"; arr (v "tm") "b2_t"]]);
    decl i32p "pos" (cast i32p (call "malloc" [bin CB_Mul (v "n_tokens") (CE_Sizeof CT_I32)]));
    for_sz "t" (zi 0) (v "n_tokens") [
      set (idx (v "pos") (v "t")) (cast CT_I32 (v "t"))
    ];
    CS_TypedefStruct "ptlf_act_layer_t" [
      CF_Field u16p "x_in" None;
      CF_Field u16p "x_an" None;
      CF_Field u16p "irms_a" None;
      CF_Field u16p "q_pre_norm" None;
      CF_Field u16p "irms_q" None;
      CF_Field u16p "k_pre_norm" None;
      CF_Field u16p "irms_k" None;
      CF_Field u16p "q_rope" None;
      CF_Field u16p "k_rope" None;
      CF_Field u16p "v" None;
      CF_Field u16p "probs" None;
      CF_Field u16p "attn_ctx" None;
      CF_Field u16p "x_mid" None;
      CF_Field u16p "x_fn" None;
      CF_Field u16p "irms_f" None;
      CF_Field u16p "gate" None;
      CF_Field u16p "up" None;
      CF_Field u16p "ff_h" None;
      CF_Field i32p "moe_ids" None;
      CF_Field u16p "moe_probs" None;
      CF_Field u16p "moe_w" None;
      CF_Field u16p "moe_w_sum" None;
      CF_Field u16p "moe_gate" None;
      CF_Field u16p "moe_up" None;
      CF_Field u16p "moe_h" None;
      CF_Field u16p "moe_down" None;
      CF_Field u16p "sh_gate" None;
      CF_Field u16p "sh_up" None;
      CF_Field u16p "sh_h" None;
      CF_Field u16p "dn_qkv_in" None;
      CF_Field u16p "dn_z" None;
      CF_Field u16p "dn_ba" None;
      CF_Field u16p "dn_conv_pre" None;
      CF_Field u16p "dn_conv_qkv" None;
      CF_Field u16p "dn_S_hist" None;
      CF_Field u16p "dn_y" None;
      CF_Field u16p "dn_y_irms" None;
      CF_Field u16p "dn_ctx" None
    ];
    decl actlp "acts" (cast actlp (call "calloc" [cast CT_Size (v "L"); CE_Sizeof actl_t]));
    decl u16p "x" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "E")));
    for_sz "t" (zi 0) (v "n_tokens") [
      decl CT_I32 "tok" (idx (v "tokens") (v "t"));
      CS_If (bin CB_LAnd (bin CB_Ge (v "tok") (zi 0)) (bin CB_Lt (cast CT_Size (v "tok")) (v "V"))) [
        CS_If (fld (arr (v "tm") "tok_embd") "rotated") [
          stmt_call "ptlf_had32_inv_row"
            [bin CB_Add (v "x") (bin CB_Mul (v "t") (v "E"));
             bin CB_Add (fld (arr (v "tm") "tok_embd") "w") (bin CB_Mul (cast CT_Size (v "tok")) (v "E"));
             v "E"]
        ] [
          stmt_call "memcpy"
            [bin CB_Add (v "x") (bin CB_Mul (v "t") (v "E"));
             bin CB_Add (fld (arr (v "tm") "tok_embd") "w") (bin CB_Mul (cast CT_Size (v "tok")) (v "E"));
             bin CB_Mul (v "E") (CE_Sizeof CT_U16)]
        ]
      ] [
        stmt_call "memset" [bin CB_Add (v "x") (bin CB_Mul (v "t") (v "E")); zi 0; bin CB_Mul (v "E") (CE_Sizeof CT_U16)]
      ]
    ];
    for_int "l" (zi 0) (v "L") train_step_fwd_layer;
    decl u16p "x_out_norm" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "E")));
    decl u16p "irms_out" (malloc_u16 (v "n_tokens"));
    stmt_call "ptlf_p16_rmsnorm_fwd_save"
      [v "x_out_norm"; v "irms_out"; v "x"; fld (arr (v "tm") "output_norm") "w"; arr (v "tm") "eps_p16"; v "n_tokens"; v "E"];
    CS_If (fld (arr (v "tm") "output_w") "rotated") [
      stmt_call "ptlf_had32_fwd_mat_inplace" [v "x_out_norm"; v "n_tokens"; v "E"]
    ] [];
    decl u16p "logits" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "V")));
    decl u16p "dlogits" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "V")));
    stmt_call "ptlf_train_gemm_mt" [v "logits"; fld (arr (v "tm") "output_w") "w"; v "x_out_norm"; v "V"; v "E"; v "n_tokens"];
    decl CT_U16 "loss" (call "ptlf_p16_cross_entropy_grad" [v "dlogits"; v "logits"; v "targets"; v "n_tokens"; v "V"]);
    free_e (v "logits");
    CS_If (bin CB_Eq (v "lr") (zi 0)) [
      free_e (v "dlogits"); free_e (v "x_out_norm"); free_e (v "irms_out"); free_e (v "x");
      for_int "l" (zi 0) (v "L") [
        decl actlp "ac" (addr (idx (v "acts") (v "l")));
        free_e (arr (v "ac") "x_in"); free_e (arr (v "ac") "x_an"); free_e (arr (v "ac") "irms_a");
        free_e (arr (v "ac") "q_pre_norm"); free_e (arr (v "ac") "irms_q");
        free_e (arr (v "ac") "k_pre_norm"); free_e (arr (v "ac") "irms_k");
        free_e (arr (v "ac") "q_rope"); free_e (arr (v "ac") "k_rope");
        free_e (arr (v "ac") "v"); free_e (arr (v "ac") "probs"); free_e (arr (v "ac") "attn_ctx");
        free_e (arr (v "ac") "x_mid"); free_e (arr (v "ac") "x_fn"); free_e (arr (v "ac") "irms_f");
        free_e (arr (v "ac") "gate"); free_e (arr (v "ac") "up"); free_e (arr (v "ac") "ff_h");
        free_e (arr (v "ac") "moe_ids"); free_e (arr (v "ac") "moe_probs"); free_e (arr (v "ac") "moe_w");
        free_e (arr (v "ac") "moe_w_sum"); free_e (arr (v "ac") "moe_gate"); free_e (arr (v "ac") "moe_up");
        free_e (arr (v "ac") "moe_h"); free_e (arr (v "ac") "moe_down");
        free_e (arr (v "ac") "sh_gate"); free_e (arr (v "ac") "sh_up"); free_e (arr (v "ac") "sh_h");
        free_e (arr (v "ac") "dn_qkv_in"); free_e (arr (v "ac") "dn_z"); free_e (arr (v "ac") "dn_ba");
        free_e (arr (v "ac") "dn_conv_pre"); free_e (arr (v "ac") "dn_conv_qkv");
        free_e (arr (v "ac") "dn_S_hist"); free_e (arr (v "ac") "dn_y"); free_e (arr (v "ac") "dn_y_irms");
        free_e (arr (v "ac") "dn_ctx")
      ];
      free_e (v "acts"); free_e (v "pos");
      CS_Return (Some (v "loss"))
    ] [];
    CS_Comment "Fused backward + immediate optimizer update per parameter using grad_scratch";
    decl u16p "gbuf" (arr (v "tm") "grad_scratch");
    decl u16p "dx_norm" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "E")));
    decl u16p "dx" (malloc_u16 (bin CB_Mul (v "n_tokens") (v "E")));
    stmt_call "ptlf_p16_gemm_bwd_x" [v "dx_norm"; v "dlogits"; fld (arr (v "tm") "output_w") "w"; v "n_tokens"; v "V"; v "E"];
    CS_If (fld (arr (v "tm") "output_w") "rotated") [
      stmt_call "ptlf_had32_inv_mat_inplace" [v "dx_norm"; v "n_tokens"; v "E"]
    ] [];
    decl u16p "g_tied" (v "NULL");
    stmt_call "ptlf_p16_gemm_bwd_w" [v "gbuf"; v "dlogits"; v "x_out_norm"; v "n_tokens"; v "V"; v "E"];
    CS_If (arr (v "tm") "tied_out") [
      set (v "g_tied") (malloc_u16 (fld (arr (v "tm") "tok_embd") "n"));
      stmt_call "memcpy" [v "g_tied"; v "gbuf"; bin CB_Mul (fld (arr (v "tm") "tok_embd") "n") (CE_Sizeof CT_U16)]
    ] [
      step_param (addr (arr (v "tm") "output_w")) (v "wd")
    ];
    free_e (v "dlogits"); free_e (v "x_out_norm");
    stmt_call "ptlf_p16_rmsnorm_bwd" [v "dx"; v "gbuf"; v "dx_norm"; v "x"; fld (arr (v "tm") "output_norm") "w"; v "irms_out"; v "n_tokens"; v "E"];
    step_param (addr (arr (v "tm") "output_norm")) (zi 0);
    free_e (v "dx_norm"); free_e (v "irms_out"); free_e (v "x");
    CS_For (decl CT_Int "l" (bin CB_Sub (v "L") (zi 1)))
           (bin CB_Ge (v "l") (zi 0))
           (dec "l")
           train_step_bwd_layer;
    CS_If (fld (arr (v "tm") "tok_embd") "rotated") [
      stmt_call "ptlf_had32_fwd_mat_inplace" [v "dx"; v "n_tokens"; v "E"]
    ] [];
    CS_If (v "g_tied") [
      stmt_call "memcpy" [v "gbuf"; v "g_tied"; bin CB_Mul (fld (arr (v "tm") "tok_embd") "n") (CE_Sizeof CT_U16)];
      free_e (v "g_tied")
    ] [
      stmt_call "memset" [v "gbuf"; zi 0; bin CB_Mul (fld (arr (v "tm") "tok_embd") "n") (CE_Sizeof CT_U16)]
    ];
    for_sz "t" (zi 0) (v "n_tokens") [
      decl CT_I32 "tok" (idx (v "tokens") (v "t"));
      CS_If (bin CB_LAnd (bin CB_Ge (v "tok") (zi 0)) (bin CB_Lt (cast CT_Size (v "tok")) (v "V"))) [
        stmt_call "ptlf_p16_add_vec"
          [bin CB_Add (v "gbuf") (bin CB_Mul (cast CT_Size (v "tok")) (v "E"));
           bin CB_Add (v "gbuf") (bin CB_Mul (cast CT_Size (v "tok")) (v "E"));
           bin CB_Add (v "dx") (bin CB_Mul (v "t") (v "E"));
           v "E"]
      ] []
    ];
    step_param (addr (arr (v "tm") "tok_embd")) (v "wd");
    free_e (v "dx"); free_e (v "acts"); free_e (v "pos");
    CS_Return (Some (v "loss"))
  ].

(* Complete ptlf_train.h C-AST *)
Definition ptlf_train_ast : list cdecl := [
  CD_Comment "SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0";
  CD_Comment "Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF.";
  CD_Comment "Generated by docs/ptlf-spec/ptlf_ctrain.v from ptlf_train.v. Do not edit.";
  CD_PragmaOnce;
  CD_Include false "ptlf.h";
  CD_Include false "ptlf_lemmas.h";
  CD_Include false "ptlf_simd.h";
  CD_Include false "ptlf_graph.h";
  CD_Include true "stdint.h";
  CD_Include true "stdlib.h";
  CD_Include true "string.h";
  CD_IfDef "defined(_OPENMP)" [CD_Include true "omp.h"] [];
  CD_IfDef "defined(PTLF_HAVE_CUDA)" [CD_Include false "ptlf_cuda_runtime.h"] [];
  CD_Comment "Pure-PTLF16 sin/cos on reduced angle in [-pi, pi]";
  fn_p16_angle_to_q16;
  fn_p16_from_q15;
  fn_p16_reduce_angle;
  fn_p16_sincos;
  CD_Comment "Cross-entropy loss + gradient w.r.t. logits in pure PTLF16.";
  fn_cross_entropy_grad;
  CD_Comment "CUDA INT8 Tensor Core / DP4A training GEMM";
  fn_train_cuda_gemm;
  CD_Comment "AMX-INT8 training GEMM (ptlf_train_amx_moe_ssm.v)";
  fn_train_amx_gemm;
  CD_Comment "GEMM backward w.r.t. X: dX[t, c] = sum_r dY[t, r] * W[r, c] (AMX or sequential W[r] access)";
  fn_gemm_bwd_x;
  CD_Comment "GEMM backward w.r.t. W: dW[r, c] = sum_t dY[t, r] * X[t, c] (AMX or writes into scratch dW)";
  fn_gemm_bwd_w;
  CD_Comment "RMSNorm forward saving irms[n_tokens]";
  fn_rmsnorm_fwd_save;
  CD_Comment "RMSNorm backward: computes dx[n_tokens, n_cols] and writes dgamma[n_cols]";
  fn_rmsnorm_bwd;
  CD_Comment "Per-head RMSNorm forward/backward (Qwen3 QK-norm: [n_tokens * n_head, head_dim])";
  fn_rmsnorm_head_fwd_save;
  fn_rmsnorm_head_bwd;
  CD_Comment "Pure-PTLF16 RoPE angles + forward/backward";
  fn_fill_rope_angles;
  fn_fill_rope_angles_ex;
  fn_rope_fwd_ex;
  fn_rope_bwd_ex;
  fn_rope_fwd;
  fn_rope_bwd;
  CD_Comment "SwiGLU backward: h = silu(gate) * up";
  fn_swiglu_bwd;
  CD_Comment "Causal GQA attention forward saving probs[n_head, n_tokens, n_tokens]";
  fn_causal_attn_fwd;
  CD_Comment "Causal GQA attention backward";
  fn_causal_attn_bwd;
  CD_Comment "Bias gradient: dbias[c] = sum_t dy[t, c]";
  fn_bias_bwd;
  CD_Comment "Clamped SwiGLU forward/backward and MoE top-K router";
  fn_swiglu_clamped_fwd;
  fn_swiglu_clamped_bwd;
  fn_moe_route_fwd;
  CD_Comment "Gated DeltaNet conv1d + recurrence forward/backward (BPTT)";
  fn_dn_conv_fwd;
  fn_dn_conv_bwd;
  fn_dn_rec_fwd;
  fn_dn_rec_bwd;
  CD_Comment "Orthonormal Hadamard H*D forward and D*H inverse per 32-element block (ptlf_train.v)";
  fn_had32_fwd_row;
  fn_had32_inv_row;
  fn_had32_fwd_mat_inplace;
  fn_had32_inv_mat_inplace;
  CD_Comment "Lazy OpenMP-parallel zero-initialized m7 block array";
  fn_alloc_m7_zero;
  CD_Comment "Pure-PTLF16 SGD with m7-compressed momentum state";
  fn_sgd_step_m7;
  CD_Comment "Pure-PTLF16 AdamW step with m7-compressed moment states (ptlf_m32_block_t)";
  fn_adamw_step_m7;
  CD_Comment "Mutable PTLF16 parameter + lazy m7 optimizer states (zero-copy + optional H*D basis)";
  struct_train_param;
  struct_train_layer;
  struct_train_model;
  fn_param_init;
  fn_param_free;
  fn_model_from_packed_ex;
  fn_model_from_packed;
  fn_model_free;
  fn_gemm_mt;
  fn_param_step;
  fn_param_step_slice;
  CD_Comment "One full forward + fused backward/update step in pure PTLF16.";
  fn_train_step
].

(* Purity theorem: ptlf_train.h contains zero float, double, or int64 types *)
Theorem ptlf_train_pure_int : decls_pure_int ptlf_train_ast = true.
Proof.
  vm_compute. reflexivity.
Qed.

Definition ptlf_ctrain_files : list (string * string) :=
  [ ("ptlf_train.h", print_header ptlf_train_ast) ].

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
  emit_files (Std.eval_vm None constr:(ptlf_ctrain_files)).
  exact I.
Qed.
