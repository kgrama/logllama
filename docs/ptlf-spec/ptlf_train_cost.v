(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_train_cost.v -- Complete Coq cost model for all PTLF training    *)
(* ops (forward, cross-entropy loss, backward dX/dW, and m7 AdamW/SGD    *)
(* optimizer steps) plus certified training graph simplifications.       *)
(*                                                                       *)
(* Zero Admitted, zero Axioms.                                           *)
(* ===================================================================== *)

From Stdlib Require Import List ZArith Lia.
From PTLF Require Import ptlf_infer_cost.
Import ListNotations.

Open Scope Z_scope.

(* --------------------------------------------------------------------- *)
(* 1. Complete taxonomy of all PTLF training ops                         *)
(* --------------------------------------------------------------------- *)

Inductive train_op : Type :=
  (* Forward *)
  | TOpEmbedFwd         (n_tok n_embd : Z)
  | TOpRmsNormFwd       (n_tok dim : Z)
  | TOpGemmFwd          (isa n_tok n_out n_in : Z)
  | TOpRopeFwd          (n_tok n_heads head_dim : Z)
  | TOpCausalAttnFwd    (n_tok n_head head_dim : Z)
  | TOpSwiGluFwd        (n_tok n_ff : Z)
  | TOpResAdd           (n_tok dim : Z)
  | TOpCrossEntropyGrad (n_tok n_vocab : Z)
  (* Backward *)
  | TOpGemmBwdX         (isa n_tok n_out n_in : Z)
  | TOpGemmBwdW         (isa n_tok n_out n_in : Z)
  | TOpCausalAttnBwd    (n_tok n_head head_dim : Z)
  | TOpRopeBwd          (n_tok n_heads head_dim : Z)
  | TOpRmsNormBwd       (n_tok dim : Z)
  | TOpSwiGluBwd        (n_tok n_ff : Z)
  | TOpBiasBwd          (n_tok dim : Z)
  | TOpEmbedBwd         (n_tok n_embd : Z)
  (* Optimizer (m7 polynomial-packed states) *)
  | TOpAdamWM7          (n_params : Z)
  | TOpSgdM7            (n_params : Z)
  (* Simplified / fused training ops (Rules T1-T5) *)
  | TOpGemmBwdXNoTrans  (isa n_tok n_out n_in : Z)
  | TOpGemmBwdWOptFused (isa n_tok n_out n_in use_adamw : Z)
  | TOpGemmFwdT45       (isa n_tok n_out n_in : Z)
  | TOpGemmBwdXT45      (isa n_tok n_out n_in : Z)
  | TOpGemmBwdWOptT45   (isa n_tok n_out n_in use_adamw : Z).

(* Coq-proved runtime policies for Rules T4 (L2 blocking) and T5 (m7 int8 GEMM) *)
Definition ptlf_train_block_m (isa : Z) : Z :=
  if isa =? ISA_SCALAR then 32 else 64.

Definition ptlf_train_block_n (isa : Z) : Z :=
  if isa =? ISA_SCALAR then 32 else 64.

Definition ptlf_train_gemm_bpw (isa M N K : Z) : Z :=
  if andb (andb (4 <=? M) (4 <=? N)) (andb (32 <=? K) (0 <=? isa)) then 7 else 9.

(* Helper: untiled m9 SIMD GEMM core cost (baseline) *)
Definition train_m9_gemm_core (isa M N K : Z) : op_cost :=
  let m  := Z.max 0 M in
  let n  := Z.max 0 N in
  let nb := ceil_div K 32 in
  let w_loads := ceil_div m (gemm_tok_tile 9 isa) in
  let insns := m * n * (nb * gemm_blk_insns 9 isa + 8) in
  let bytes := w_loads * n * nb * 66 + m * nb * 66 + m * n * 2 in
  mk_cost insns bytes.

(* Helper: Rule T4 + T5 cache-blocked GEMM core cost (Bm x Bn L2 blocking, B in {7, 9}) *)
Definition train_gemm_tiled_core (B isa M N K : Z) : op_cost :=
  let m  := Z.max 0 M in
  let n  := Z.max 0 N in
  let nb := ceil_div K 32 in
  let blk_b := if B <=? 7 then 34 else 66 in
  let bm := ptlf_train_block_m isa in
  let bn := ptlf_train_block_n isa in
  let insns := m * n * (nb * gemm_blk_insns B isa + 8) in
  let bytes := ceil_div m bm * n * nb * blk_b + ceil_div n bn * m * nb * blk_b + m * n * 2 in
  mk_cost insns bytes.

(* Per-op training cost (insns + bytes) *)
Definition train_op_cost (op : train_op) : op_cost :=
  match op with
  | TOpEmbedFwd n_tok n_embd =>
      let nt := Z.max 0 n_tok in let d := Z.max 0 n_embd in
      mk_cost (nt * d * 2) (nt * d * 4)

  | TOpRmsNormFwd n_tok dim =>
      let nt := Z.max 0 n_tok in let d := Z.max 0 dim in
      mk_cost (nt * (d * 6 + 16)) (nt * d * 4 + d * 2 + nt * 2)

  | TOpGemmFwd isa n_tok n_out n_in =>
      let nt := Z.max 0 n_tok in let no := Z.max 0 n_out in
      let nb := ceil_div n_in 32 in
      (* quantize A (nt*nb) + quantize W (no*nb) to m9 i16 + m9 GEMM *)
      let q_cost := mk_cost ((nt + no) * nb * 24) ((nt + no) * nb * 130) in
      cost_add q_cost (train_m9_gemm_core isa nt no n_in)

  | TOpRopeFwd n_tok n_heads head_dim =>
      let nt := Z.max 0 n_tok in let nh := Z.max 0 n_heads in let hd := Z.max 0 head_dim in
      mk_cost (nt * nh * ceil_div hd 2 * 10) (nt * nh * hd * 4)

  | TOpCausalAttnFwd n_tok n_head head_dim =>
      let nt := Z.max 0 n_tok in let nh := Z.max 0 n_head in
      let hd := Z.max 0 head_dim in let pairs := nt * (nt + 1) / 2 in
      mk_cost (nh * (pairs * (hd * 6 + 18))) (nh * (pairs * 2 + nt * hd * 8))

  | TOpSwiGluFwd n_tok n_ff =>
      let nt := Z.max 0 n_tok in let nf := Z.max 0 n_ff in
      mk_cost (nt * nf * 18) (nt * nf * 6)

  | TOpResAdd n_tok dim =>
      let nt := Z.max 0 n_tok in let d := Z.max 0 dim in
      mk_cost (nt * d * 4) (nt * d * 6)

  | TOpCrossEntropyGrad n_tok n_vocab =>
      let nt := Z.max 0 n_tok in let nv := Z.max 0 n_vocab in
      mk_cost (nt * nv * 22) (nt * nv * 4)

  | TOpGemmBwdX isa n_tok n_out n_in =>
      let nt := Z.max 0 n_tok in let no := Z.max 0 n_out in let ni := Z.max 0 n_in in
      let nb_o := ceil_div n_out 32 in
      (* full W_T transpose (no*ni*4 B) + quantize dY & W_T to m9 + m9 GEMM *)
      let trans := mk_cost (no * ni * 2) (no * ni * 4) in
      let quant := mk_cost ((nt + ni) * nb_o * 24) ((nt + ni) * nb_o * 130) in
      cost_add trans (cost_add quant (train_m9_gemm_core isa nt ni n_out))

  | TOpGemmBwdW isa n_tok n_out n_in =>
      let nt := Z.max 0 n_tok in let no := Z.max 0 n_out in let ni := Z.max 0 n_in in
      let nb_t := ceil_div n_tok 32 in
      (* transpose dY_T + X_T + quantize both to m9 + m9 GEMM *)
      let trans := mk_cost ((no + ni) * nt * 2) ((no + ni) * nt * 4) in
      let quant := mk_cost ((no + ni) * nb_t * 24) ((no + ni) * nb_t * 130) in
      cost_add trans (cost_add quant (train_m9_gemm_core isa no ni n_tok))

  | TOpCausalAttnBwd n_tok n_head head_dim =>
      let nt := Z.max 0 n_tok in let nh := Z.max 0 n_head in
      let hd := Z.max 0 head_dim in let pairs := nt * (nt + 1) / 2 in
      mk_cost (nh * (pairs * (hd * 12 + 24))) (nh * (pairs * 4 + nt * hd * 12))

  | TOpRopeBwd n_tok n_heads head_dim =>
      let nt := Z.max 0 n_tok in let nh := Z.max 0 n_heads in let hd := Z.max 0 head_dim in
      mk_cost (nt * nh * ceil_div hd 2 * 10) (nt * nh * hd * 4)

  | TOpRmsNormBwd n_tok dim =>
      let nt := Z.max 0 n_tok in let d := Z.max 0 dim in
      mk_cost (nt * (d * 10 + 16)) (nt * d * 8 + d * 4)

  | TOpSwiGluBwd n_tok n_ff =>
      let nt := Z.max 0 n_tok in let nf := Z.max 0 n_ff in
      mk_cost (nt * nf * 28) (nt * nf * 10)

  | TOpBiasBwd n_tok dim =>
      let nt := Z.max 0 n_tok in let d := Z.max 0 dim in
      mk_cost (nt * d * 4) (nt * d * 2 + d * 4)

  | TOpEmbedBwd n_tok n_embd =>
      let nt := Z.max 0 n_tok in let d := Z.max 0 n_embd in
      mk_cost (nt * d * 4) (nt * d * 6)

  | TOpAdamWM7 n_params =>
      let nb := ceil_div n_params 32 in
      (* unpack m+v (2*34B), read w+g (2*64B), update (140 insns/blk), write w+m+v (64+68B) *)
      mk_cost (nb * 140) (nb * 328)

  | TOpSgdM7 n_params =>
      let nb := ceil_div n_params 32 in
      (* unpack m (34B), read w+g (128B), update (80 insns/blk), write w+m (98B) *)
      mk_cost (nb * 80) (nb * 260)

  | TOpGemmBwdXNoTrans isa n_tok n_out n_in =>
      (* Rule T1: no W_T copy, only quantize dY + tiled m9 GEMM directly on W *)
      let nt := Z.max 0 n_tok in let ni := Z.max 0 n_in in
      let nb_o := ceil_div n_out 32 in
      let quant := mk_cost (nt * nb_o * 24) (nt * nb_o * 130) in
      cost_add quant (train_m9_gemm_core isa nt ni n_out)

  | TOpGemmBwdWOptFused isa n_tok n_out n_in use_adamw =>
      (* Rules T2 + T3: tiled dW without dY_T/X_T copies, fused with m7 AdamW/SGD (skips dW R/W!) *)
      let no := Z.max 0 n_out in let ni := Z.max 0 n_in in
      let nb_t := ceil_div n_tok 32 in
      let nb_p := ceil_div (no * ni) 32 in
      let quant := mk_cost ((no + ni) * nb_t * 24) ((no + ni) * nb_t * 130) in
      let core  := train_m9_gemm_core isa no ni n_tok in
      (* optimizer reads w+m(+v) directly, skips reading/writing dW (saves 128 B/blk!) *)
      let opt_i := if use_adamw =? 0 then nb_p * 80 else nb_p * 140 in
      let opt_b := if use_adamw =? 0 then nb_p * 196 else nb_p * 264 in
      cost_add quant (cost_add (mk_cost (cost_insns core) (cost_bytes core - no * ni * 2))
                               (mk_cost opt_i opt_b))

  | TOpGemmFwdT45 isa n_tok n_out n_in =>
      (* Rules T4 + T5: quantize A & W to m7 int8 (34 B/blk) + Bm x Bn blocked m7 GEMM *)
      let nt := Z.max 0 n_tok in let no := Z.max 0 n_out in
      let nb := ceil_div n_in 32 in
      let q_cost := mk_cost ((nt + no) * nb * 26) ((nt + no) * nb * 98) in
      cost_add q_cost (train_gemm_tiled_core 7 isa nt no n_in)

  | TOpGemmBwdXT45 isa n_tok n_out n_in =>
      (* Rules T1 + T4 + T5: no W_T copy, quantize dY to m7 + blocked m7 GEMM *)
      let nt := Z.max 0 n_tok in let ni := Z.max 0 n_in in
      let nb_o := ceil_div n_out 32 in
      let quant := mk_cost (nt * nb_o * 26) (nt * nb_o * 98) in
      cost_add quant (train_gemm_tiled_core 7 isa nt ni n_out)

  | TOpGemmBwdWOptT45 isa n_tok n_out n_in use_adamw =>
      (* Rules T2 + T3 + T4 + T5: blocked m7 dW fused directly into m7 AdamW/SGD *)
      let no := Z.max 0 n_out in let ni := Z.max 0 n_in in
      let nb_t := ceil_div n_tok 32 in
      let nb_p := ceil_div (no * ni) 32 in
      let quant := mk_cost ((no + ni) * nb_t * 26) ((no + ni) * nb_t * 98) in
      let core  := train_gemm_tiled_core 7 isa no ni n_tok in
      let opt_i := if use_adamw =? 0 then nb_p * 80 else nb_p * 140 in
      let opt_b := if use_adamw =? 0 then nb_p * 196 else nb_p * 264 in
      cost_add quant (cost_add (mk_cost (cost_insns core) (cost_bytes core - no * ni * 2))
                               (mk_cost opt_i opt_b))
  end.

Fixpoint train_plan_cost (ops : list train_op) : op_cost :=
  match ops with
  | [] => cost_zero
  | op :: r => cost_add (train_op_cost op) (train_plan_cost r)
  end.

(* --------------------------------------------------------------------- *)
(* 2. Full dense-model training step plan & Coq simplifier               *)
(* --------------------------------------------------------------------- *)

Definition train_linear_ops (isa nt no nin use_adamw : Z) : list train_op :=
  [ TOpGemmFwd isa nt no nin;
    TOpGemmBwdX isa nt no nin;
    TOpGemmBwdW isa nt no nin;
    if use_adamw =? 0 then TOpSgdM7 (no * nin) else TOpAdamWM7 (no * nin) ].

Definition train_layer_plan (cfg : model_cfg) (isa nt use_adamw : Z) : list train_op :=
  let d    := cfg_n_embd cfg in
  let nh   := cfg_n_head cfg in
  let nkv  := cfg_n_head_kv cfg in
  let hd   := cfg_head_dim cfg in
  let nf   := cfg_n_ff cfg in
  let nq   := nh * hd in
  let kv_d := nkv * hd in
  [ TOpRmsNormFwd nt d; TOpRmsNormBwd nt d;
    TOpRopeFwd nt (nh + nkv) hd; TOpRopeBwd nt (nh + nkv) hd;
    TOpCausalAttnFwd nt nh hd; TOpCausalAttnBwd nt nh hd;
    TOpResAdd nt d; TOpRmsNormFwd nt d; TOpRmsNormBwd nt d;
    TOpSwiGluFwd nt nf; TOpSwiGluBwd nt nf; TOpResAdd nt d ]
  ++ train_linear_ops isa nt nq d use_adamw
  ++ train_linear_ops isa nt kv_d d use_adamw
  ++ train_linear_ops isa nt kv_d d use_adamw
  ++ train_linear_ops isa nt d nq use_adamw
  ++ train_linear_ops isa nt nf d use_adamw
  ++ train_linear_ops isa nt nf d use_adamw
  ++ train_linear_ops isa nt d nf use_adamw.

Fixpoint simplify_train_plan (ops : list train_op) : list train_op :=
  match ops with
  (* Rule T1: eliminate W_T transpose + weight re-quantization in dX backward *)
  | TOpGemmBwdX isa nt no ni :: rest =>
      TOpGemmBwdXNoTrans isa nt no ni :: simplify_train_plan rest

  (* Rules T2 + T3: fuse dW backward directly into AdamW/SGD (no dY_T/X_T or dW R/W) *)
  | TOpGemmBwdW isa nt no ni :: ((TOpAdamWM7 np :: rest) as tl) =>
      if np =? no * ni
      then TOpGemmBwdWOptFused isa nt no ni 1 :: simplify_train_plan rest
      else TOpGemmBwdW isa nt no ni :: simplify_train_plan tl

  | TOpGemmBwdW isa nt no ni :: ((TOpSgdM7 np :: rest) as tl) =>
      if np =? no * ni
      then TOpGemmBwdWOptFused isa nt no ni 0 :: simplify_train_plan rest
      else TOpGemmBwdW isa nt no ni :: simplify_train_plan tl

  | op :: rest => op :: simplify_train_plan rest
  | [] => []
  end.

(* Full Rules T1-T5 simplifier: adds L2 cache blocking (T4) + m7 int8 GEMM (T5) *)
Fixpoint simplify_train_plan_t45 (ops : list train_op) : list train_op :=
  match ops with
  | TOpGemmFwd isa nt no ni :: rest =>
      TOpGemmFwdT45 isa nt no ni :: simplify_train_plan_t45 rest
  | TOpGemmBwdX isa nt no ni :: rest =>
      TOpGemmBwdXT45 isa nt no ni :: simplify_train_plan_t45 rest
  | TOpGemmBwdW isa nt no ni :: ((TOpAdamWM7 np :: rest) as tl) =>
      if np =? no * ni
      then TOpGemmBwdWOptT45 isa nt no ni 1 :: simplify_train_plan_t45 rest
      else TOpGemmBwdW isa nt no ni :: simplify_train_plan_t45 tl
  | TOpGemmBwdW isa nt no ni :: ((TOpSgdM7 np :: rest) as tl) =>
      if np =? no * ni
      then TOpGemmBwdWOptT45 isa nt no ni 0 :: simplify_train_plan_t45 rest
      else TOpGemmBwdW isa nt no ni :: simplify_train_plan_t45 tl
  | op :: rest => op :: simplify_train_plan_t45 rest
  | [] => []
  end.

Definition train_step_cost (cfg : model_cfg) (isa nt use_adamw : Z) : op_cost :=
  let d  := cfg_n_embd cfg in
  let nv := cfg_n_vocab cfg in
  let head_tail := train_plan_cost
    ([ TOpEmbedFwd nt d; TOpEmbedBwd nt d;
       TOpRmsNormFwd nt d; TOpRmsNormBwd nt d;
       TOpCrossEntropyGrad nt nv ]
     ++ train_linear_ops isa nt nv d use_adamw) in
  let layer := train_plan_cost (train_layer_plan cfg isa nt use_adamw) in
  cost_add head_tail (cost_scale (Z.max 0 (cfg_n_layer cfg)) layer).

Definition train_step_simplified_cost (cfg : model_cfg) (isa nt use_adamw : Z) : op_cost :=
  let d  := cfg_n_embd cfg in
  let nv := cfg_n_vocab cfg in
  let head_tail := train_plan_cost (simplify_train_plan
    ([ TOpEmbedFwd nt d; TOpEmbedBwd nt d;
       TOpRmsNormFwd nt d; TOpRmsNormBwd nt d;
       TOpCrossEntropyGrad nt nv ]
     ++ train_linear_ops isa nt nv d use_adamw)) in
  let layer := train_plan_cost (simplify_train_plan (train_layer_plan cfg isa nt use_adamw)) in
  cost_add head_tail (cost_scale (Z.max 0 (cfg_n_layer cfg)) layer).

Definition train_step_t45_cost (cfg : model_cfg) (isa nt use_adamw : Z) : op_cost :=
  let d  := cfg_n_embd cfg in
  let nv := cfg_n_vocab cfg in
  let head_tail := train_plan_cost (simplify_train_plan_t45
    ([ TOpEmbedFwd nt d; TOpEmbedBwd nt d;
       TOpRmsNormFwd nt d; TOpRmsNormBwd nt d;
       TOpCrossEntropyGrad nt nv ]
     ++ train_linear_ops isa nt nv d use_adamw)) in
  let layer := train_plan_cost (simplify_train_plan_t45 (train_layer_plan cfg isa nt use_adamw)) in
  cost_add head_tail (cost_scale (Z.max 0 (cfg_n_layer cfg)) layer).

(* --------------------------------------------------------------------- *)
(* 3. Proved training cost theorems                                      *)
(* --------------------------------------------------------------------- *)

Theorem train_plan_cost_app : forall p1 p2,
  train_plan_cost (p1 ++ p2) = cost_add (train_plan_cost p1) (train_plan_cost p2).
Proof.
  induction p1 as [| op r IH]; intros p2; simpl.
  - destruct (train_plan_cost p2). unfold cost_add, cost_zero; simpl. f_equal; lia.
  - rewrite IH.
    destruct (train_op_cost op), (train_plan_cost r), (train_plan_cost p2).
    unfold cost_add; simpl. f_equal; lia.
Qed.

Theorem sgd_cheaper_than_adamw : forall n_params,
  0 < n_params ->
  cost_insns (train_op_cost (TOpSgdM7 n_params)) < cost_insns (train_op_cost (TOpAdamWM7 n_params)) /\
  cost_bytes (train_op_cost (TOpSgdM7 n_params)) < cost_bytes (train_op_cost (TOpAdamWM7 n_params)).
Proof.
  intros n Hn. cbn [train_op_cost cost_insns cost_bytes].
  assert (Hnb : 1 <= ceil_div n 32).
  { unfold ceil_div. destruct (n <=? 0) eqn:H0; [apply Z.leb_le in H0; lia |].
    apply Z.div_le_lower_bound; lia. }
  lia.
Qed.

Theorem bwd_x_no_transpose_strict_less : forall isa nt no ni,
  0 < no -> 0 < ni ->
  cost_insns (train_op_cost (TOpGemmBwdXNoTrans isa nt no ni)) <
    cost_insns (train_op_cost (TOpGemmBwdX isa nt no ni)) /\
  cost_bytes (train_op_cost (TOpGemmBwdXNoTrans isa nt no ni)) <
    cost_bytes (train_op_cost (TOpGemmBwdX isa nt no ni)).
Proof.
  intros isa nt no ni Hno Hni.
  cbn [train_op_cost cost_add cost_insns cost_bytes]; cbv zeta.
  rewrite !(Z.max_r 0 no) by lia.
  rewrite !(Z.max_r 0 ni) by lia.
  pose proof (ceil_div_nonneg no 32 ltac:(lia)) as Hnbo.
  split; nia.
Qed.

(* Concrete proved reductions on Qwen2.5-0.5B-Instruct (seq=128, AVX2, AdamW & SGD) *)
Theorem qwen05b_train_adamw_simplify_strict :
  cost_insns (train_step_simplified_cost cfg_qwen05b ISA_AVX2 128 1) <
    cost_insns (train_step_cost cfg_qwen05b ISA_AVX2 128 1) /\
  cost_bytes (train_step_simplified_cost cfg_qwen05b ISA_AVX2 128 1) <
    cost_bytes (train_step_cost cfg_qwen05b ISA_AVX2 128 1).
Proof. split; vm_compute; reflexivity. Qed.

Theorem qwen05b_train_sgd_simplify_strict :
  cost_insns (train_step_simplified_cost cfg_qwen05b ISA_AVX2 128 0) <
    cost_insns (train_step_cost cfg_qwen05b ISA_AVX2 128 0) /\
  cost_bytes (train_step_simplified_cost cfg_qwen05b ISA_AVX2 128 0) <
    cost_bytes (train_step_cost cfg_qwen05b ISA_AVX2 128 0).
Proof. split; vm_compute; reflexivity. Qed.

(* Universal Rule T5 theorem: m7 int8 tiled GEMM never uses more insns and always uses strictly fewer bytes than m9 *)
Theorem train_m7_gemm_le_m9 : forall isa M N K,
  0 < M -> 0 < N -> 0 < K ->
  cost_insns (train_gemm_tiled_core 7 isa M N K) <= cost_insns (train_gemm_tiled_core 9 isa M N K) /\
  cost_bytes (train_gemm_tiled_core 7 isa M N K) <  cost_bytes (train_gemm_tiled_core 9 isa M N K).
Proof.
  intros isa M N K HM HN HK.
  cbn [train_gemm_tiled_core cost_insns cost_bytes]; cbv zeta.
  rewrite (Z.max_r 0 M) by lia. rewrite (Z.max_r 0 N) by lia.
  assert (Hnb : 1 <= ceil_div K 32).
  { unfold ceil_div. destruct (K <=? 0) eqn:H0; [apply Z.leb_le in H0; lia |].
    apply Z.div_le_lower_bound; lia. }
  assert (Hbm : 0 < ptlf_train_block_m isa) by (unfold ptlf_train_block_m; destruct (isa =? ISA_SCALAR); lia).
  assert (Hbn : 0 < ptlf_train_block_n isa) by (unfold ptlf_train_block_n; destruct (isa =? ISA_SCALAR); lia).
  assert (Hcm : 1 <= ceil_div M (ptlf_train_block_m isa)).
  { unfold ceil_div. destruct (M <=? 0) eqn:H0; [apply Z.leb_le in H0; lia |].
    apply Z.div_le_lower_bound; lia. }
  assert (Hcn : 1 <= ceil_div N (ptlf_train_block_n isa)).
  { unfold ceil_div. destruct (N <=? 0) eqn:H0; [apply Z.leb_le in H0; lia |].
    apply Z.div_le_lower_bound; lia. }
  assert (Hins : gemm_blk_insns 7 isa <= gemm_blk_insns 9 isa).
  { unfold gemm_blk_insns, ISA_SCALAR, ISA_AMX, ISA_I8MM, ISA_VNNI, ISA_AVX512, ISA_NEON; simpl.
    destruct (isa =? 0); [lia |].
    destruct (isa =? 4); [destruct (isa =? 2), (isa =? 5); lia |].
    destruct (isa =? 6); [destruct (isa =? 2), (isa =? 5); lia |].
    destruct (isa =? 3); [destruct (isa =? 2), (isa =? 5); lia |].
    destruct (isa =? 2); [lia |].
    destruct (isa =? 5); lia. }
  change (7 <=? 7) with true. change (9 <=? 7) with false.
  assert (Hmn : 0 < M * N) by nia.
  assert (Hp1 : 0 < ceil_div M (ptlf_train_block_m isa) * N * ceil_div K 32) by nia.
  assert (Hp2 : 0 < ceil_div N (ptlf_train_block_n isa) * M * ceil_div K 32) by nia.
  split; nia.
Qed.

(* Concrete Rules T1-T5 proved reductions on Qwen2.5-0.5B across all 6 SIMD ISAs *)
Theorem qwen05b_train_t45_strict_all_isas :
  (cost_insns (train_step_t45_cost cfg_qwen05b ISA_AVX2 128 1) < cost_insns (train_step_cost cfg_qwen05b ISA_AVX2 128 1) /\
   cost_bytes (train_step_t45_cost cfg_qwen05b ISA_AVX2 128 1) < cost_bytes (train_step_cost cfg_qwen05b ISA_AVX2 128 1)) /\
  (cost_insns (train_step_t45_cost cfg_qwen05b ISA_AVX512 128 1) < cost_insns (train_step_cost cfg_qwen05b ISA_AVX512 128 1) /\
   cost_bytes (train_step_t45_cost cfg_qwen05b ISA_AVX512 128 1) < cost_bytes (train_step_cost cfg_qwen05b ISA_AVX512 128 1)) /\
  (cost_insns (train_step_t45_cost cfg_qwen05b ISA_VNNI 128 1) < cost_insns (train_step_cost cfg_qwen05b ISA_VNNI 128 1) /\
   cost_bytes (train_step_t45_cost cfg_qwen05b ISA_VNNI 128 1) < cost_bytes (train_step_cost cfg_qwen05b ISA_VNNI 128 1)) /\
  (cost_insns (train_step_t45_cost cfg_qwen05b ISA_AMX 128 1) < cost_insns (train_step_cost cfg_qwen05b ISA_AMX 128 1) /\
   cost_bytes (train_step_t45_cost cfg_qwen05b ISA_AMX 128 1) < cost_bytes (train_step_cost cfg_qwen05b ISA_AMX 128 1)) /\
  (cost_insns (train_step_t45_cost cfg_qwen05b ISA_NEON 128 1) < cost_insns (train_step_cost cfg_qwen05b ISA_NEON 128 1) /\
   cost_bytes (train_step_t45_cost cfg_qwen05b ISA_NEON 128 1) < cost_bytes (train_step_cost cfg_qwen05b ISA_NEON 128 1)) /\
  (cost_insns (train_step_t45_cost cfg_qwen05b ISA_I8MM 128 1) < cost_insns (train_step_cost cfg_qwen05b ISA_I8MM 128 1) /\
   cost_bytes (train_step_t45_cost cfg_qwen05b ISA_I8MM 128 1) < cost_bytes (train_step_cost cfg_qwen05b ISA_I8MM 128 1)).
Proof. repeat split; vm_compute; reflexivity. Qed.

(* Scalar C99 accessors (in 1e6 units = M-insns / MB, staged /1000 to stay in int32_t) *)
(* simp = 0: baseline m9 untiled; simp = 1: Rules T1-T3; simp >= 2: Rules T1-T5 (L2 blocked + m7) *)
Definition train_core_mins (B isa M N K : Z) : Z :=
  let m := Z.max 0 M in let n := Z.max 0 N in
  let inner := ceil_div K 32 * gemm_blk_insns B isa + 8 in
  ((m * n / 1000) * inner) / 1000.

Definition train_m9_core_mb (isa M N K : Z) : Z :=
  let m := Z.max 0 M in let n := Z.max 0 N in let nb := ceil_div K 32 in
  let tile := ceil_div m (gemm_tok_tile 9 isa) in
  ((tile * n / 1000) * (nb * 66) + m * nb * 66 / 1000 + m * n * 2 / 1000) / 1000.

Definition train_t45_core_mb (isa M N K : Z) : Z :=
  let m := Z.max 0 M in let n := Z.max 0 N in let nb := ceil_div K 32 in
  let cm := ceil_div m (ptlf_train_block_m isa) in
  let cn := ceil_div n (ptlf_train_block_n isa) in
  ((cm * n / 1000) * (nb * 34) + (cn * m / 1000) * (nb * 34) + m * n * 2 / 1000) / 1000.

Definition train_lin_mins_z (isa nt no ni use_adamw simp : Z) : Z :=
  let nt0 := Z.max 0 nt in let no0 := Z.max 0 no in let ni0 := Z.max 0 ni in
  let nb_i := ceil_div ni0 32 in let nb_o := ceil_div no0 32 in
  let nb_t := ceil_div nt0 32 in let nb_p := ceil_div (no0 * ni0) 32 in
  let B := if 2 <=? simp then 7 else 9 in
  let q_i := if 2 <=? simp then 26 else 24 in
  let opt_i := if use_adamw =? 0 then nb_p * 80 / 1000 else nb_p * 140 / 1000 in
  let fwd := train_core_mins B isa nt0 no0 ni0 + ((nt0 + no0) * nb_i * q_i) / 1000000 in
  let bx  := train_core_mins B isa nt0 ni0 no0 +
             (if simp =? 0 then (no0 * ni0 * 2 / 1000 + (nt0 + ni0) * nb_o * 24 / 1000) / 1000
              else (nt0 * nb_o * q_i) / 1000000) in
  let bw  := train_core_mins B isa no0 ni0 nt0 +
             (if simp =? 0 then ((no0 + ni0) * nt0 * 2 / 1000 + (no0 + ni0) * nb_t * 24 / 1000 + opt_i) / 1000
              else ((no0 + ni0) * nb_t * q_i / 1000 + opt_i) / 1000) in
  fwd + bx + bw.

Definition train_lin_mb_z (isa nt no ni use_adamw simp : Z) : Z :=
  let nt0 := Z.max 0 nt in let no0 := Z.max 0 no in let ni0 := Z.max 0 ni in
  let nb_i := ceil_div ni0 32 in let nb_o := ceil_div no0 32 in
  let nb_t := ceil_div nt0 32 in let nb_p := ceil_div (no0 * ni0) 32 in
  let q_b := if 2 <=? simp then 98 else 130 in
  let opt_kb := if use_adamw =? 0
                then (if simp =? 0 then nb_p * 260 / 1000 else nb_p * 196 / 1000)
                else (if simp =? 0 then nb_p * 328 / 1000 else nb_p * 264 / 1000) in
  let fwd_c := if 2 <=? simp then train_t45_core_mb isa nt0 no0 ni0 else train_m9_core_mb isa nt0 no0 ni0 in
  let bx_c  := if 2 <=? simp then train_t45_core_mb isa nt0 ni0 no0 else train_m9_core_mb isa nt0 ni0 no0 in
  let bw_c  := if 2 <=? simp then train_t45_core_mb isa no0 ni0 nt0 else train_m9_core_mb isa no0 ni0 nt0 in
  let fwd := fwd_c + ((nt0 + no0) * nb_i * q_b) / 1000000 in
  let bx  := bx_c +
             (if simp =? 0 then (no0 * ni0 * 4 / 1000 + (nt0 + ni0) * nb_o * 130 / 1000) / 1000
              else (nt0 * nb_o * q_b) / 1000000) in
  let bw  := bw_c +
             (if simp =? 0 then ((no0 + ni0) * nt0 * 4 / 1000 + (no0 + ni0) * nb_t * 130 / 1000 + opt_kb) / 1000
              else ((no0 + ni0) * nb_t * q_b / 1000 + opt_kb - no0 * ni0 * 2 / 1000) / 1000) in
  fwd + bx + bw.

Definition cost_train_step_mins (n_layer n_embd n_head n_head_kv head_dim n_ff n_vocab isa n_tok use_adamw simp : Z) : Z :=
  let nt := Z.max 0 n_tok in let nq := n_head * head_dim in let kv := n_head_kv * head_dim in
  let pairs := nt * (nt + 1) / 2 in
  let lay_lin := train_lin_mins_z isa nt nq n_embd use_adamw simp
               + 2 * train_lin_mins_z isa nt kv n_embd use_adamw simp
               + train_lin_mins_z isa nt n_embd nq use_adamw simp
               + 2 * train_lin_mins_z isa nt n_ff n_embd use_adamw simp
               + train_lin_mins_z isa nt n_embd n_ff use_adamw simp in
  let lay_misc := (n_head * pairs * (head_dim * 18 + 42) + nt * n_ff * 46) / 1000000 in
  let head_c := train_lin_mins_z isa nt n_vocab n_embd use_adamw simp + (nt * n_vocab * 22) / 1000000 in
  Z.max 0 n_layer * (lay_lin + lay_misc) + head_c.

Definition cost_train_step_mb (n_layer n_embd n_head n_head_kv head_dim n_ff n_vocab isa n_tok use_adamw simp : Z) : Z :=
  let nt := Z.max 0 n_tok in let nq := n_head * head_dim in let kv := n_head_kv * head_dim in
  let pairs := nt * (nt + 1) / 2 in
  let lay_lin := train_lin_mb_z isa nt nq n_embd use_adamw simp
               + 2 * train_lin_mb_z isa nt kv n_embd use_adamw simp
               + train_lin_mb_z isa nt n_embd nq use_adamw simp
               + 2 * train_lin_mb_z isa nt n_ff n_embd use_adamw simp
               + train_lin_mb_z isa nt n_embd n_ff use_adamw simp in
  let lay_misc := (n_head * (pairs * 6 + nt * head_dim * 20) + nt * n_ff * 16) / 1000000 in
  let head_c := train_lin_mb_z isa nt n_vocab n_embd use_adamw simp + (nt * n_vocab * 4) / 1000000 in
  Z.max 0 n_layer * (lay_lin + lay_misc) + head_c.

(* --------------------------------------------------------------------- *)
(* 4. Rule T6: Sliding-window causal attention + stop-grad Radix KV carry*)
(* --------------------------------------------------------------------- *)

Definition ptlf_train_sw_start (t W : Z) : Z :=
  if W <=? 0 then 0 else Z.max 0 (t - W + 1).

Definition ptlf_train_sw_len (t W : Z) : Z :=
  t - ptlf_train_sw_start t W + 1.

Definition ptlf_train_radix_carry_len (n_prev W : Z) : Z :=
  if W <=? 0 then 0 else Z.min (Z.max 0 n_prev) W.

(* Number of prefix stop-gradient Radix KV tokens visible to token t under window W *)
Definition ptlf_train_radix_prefix_use (t W carry : Z) : Z :=
  if W <=? 0 then 0
  else let need := W - (t + 1) in
       if need <=? 0 then 0 else Z.min (Z.max 0 carry) need.

Theorem ptlf_train_sw_bounds : forall t W,
  0 <= t -> 0 < W ->
  0 <= ptlf_train_sw_start t W <= t /\
  1 <= ptlf_train_sw_len t W <= W.
Proof.
  intros t W Ht HW.
  unfold ptlf_train_sw_len, ptlf_train_sw_start.
  destruct (W <=? 0) eqn:H0; [apply Z.leb_le in H0; lia |].
  lia.
Qed.

Theorem ptlf_train_radix_carry_bounded : forall n_prev W,
  0 < W ->
  0 <= ptlf_train_radix_carry_len n_prev W <= W.
Proof.
  intros n_prev W HW.
  unfold ptlf_train_radix_carry_len.
  destruct (W <=? 0) eqn:H0; [apply Z.leb_le in H0; lia |].
  lia.
Qed.

Theorem ptlf_train_sw_total_keys_bounded : forall t W carry,
  0 <= t -> 0 < W -> 0 <= carry <= W ->
  ptlf_train_radix_prefix_use t W carry + ptlf_train_sw_len t W <= W.
Proof.
  intros t W carry Ht HW Hc.
  unfold ptlf_train_radix_prefix_use, ptlf_train_sw_len, ptlf_train_sw_start.
  destruct (W <=? 0) eqn:H0; [apply Z.leb_le in H0; lia |].
  destruct (W - (t + 1) <=? 0) eqn:Hn.
  - apply Z.leb_le in Hn. lia.
  - apply Z.leb_gt in Hn. lia.
Qed.

Theorem ptlf_train_sw_strict_fewer_pairs : forall seq W,
  0 < W -> 2 * W <= seq ->
  seq * W < seq * (seq + 1) / 2.
Proof.
  intros seq W HW Hle.
  assert (Hge : 2 * (seq * W + 1) <= seq * (seq + 1)) by nia.
  apply Z.lt_le_trans with (m := seq * W + 1); [lia |].
  apply Z.div_le_lower_bound; lia.
Qed.

(* --------------------------------------------------------------------- *)
(* 5. Coq signed m9 attention wsum helpers + OpenMP parallelism policy   *)
(* --------------------------------------------------------------------- *)

Definition ptlf_train_wsum_signed_rel (rel_mag is_neg : Z) : Z :=
  if is_neg =? 0 then rel_mag else - rel_mag.

Definition ptlf_train_wsum_shift (len : Z) : Z :=
  if len <=? 64 then 0
  else if len <=? 1024 then 4
  else 8.

Definition ptlf_train_omp_min_elems : Z := 4096.

(* Formal OpenMP fork/join + barrier cost model for training parallelism *)
Definition omp_barrier_insns : Z := 20000.

Definition omp_serial_cost (work_per_item n_items : Z) : Z :=
  work_per_item * n_items.

Definition omp_par_cost (n_threads work_per_item n_items : Z) : Z :=
  if n_threads <=? 1 then omp_serial_cost work_per_item n_items
  else omp_barrier_insns + ceil_div (work_per_item * n_items) n_threads.

Definition ptlf_train_omp_use (in_par n_threads work_per_item n_items : Z) : Z :=
  if in_par =? 0 then
    if 1 <? n_threads then
      if omp_par_cost n_threads work_per_item n_items <? omp_serial_cost work_per_item n_items
      then 1 else 0
    else 0
  else 0.

(* Effective parallelism wall-clock cost for an op with n_tasks independent tasks *)
Definition omp_task_wall_cost (n_threads n_tasks task_work : Z) : Z :=
  if n_threads <=? 1 then n_tasks * task_work
  else omp_barrier_insns + ceil_div n_tasks n_threads * task_work.

Theorem ptlf_train_omp_no_nested : forall in_par T w n,
  in_par <> 0 ->
  ptlf_train_omp_use in_par T w n = 0.
Proof.
  intros in_par T w n Hne. unfold ptlf_train_omp_use.
  destruct (Z.eqb_spec in_par 0); [lia | reflexivity].
Qed.

Theorem ptlf_train_omp_use_sound : forall in_par T w n,
  ptlf_train_omp_use in_par T w n = 1 ->
  in_par = 0 /\ 1 < T /\ omp_par_cost T w n < omp_serial_cost w n.
Proof.
  intros in_par T w n H. unfold ptlf_train_omp_use in H.
  destruct (Z.eqb_spec in_par 0) as [H0|H0]; [| discriminate].
  destruct (Z.ltb_spec 1 T) as [HT|HT]; [| discriminate].
  destruct (Z.ltb_spec (omp_par_cost T w n) (omp_serial_cost w n)) as [Hlt|Hlt]; [| discriminate].
  repeat split; assumption.
Qed.

(* Concrete GQA proof: on Qwen2.5-0.5B (H=14, H_kv=2, seq=256, T=12),
   2-phase (H + H_kv*seq) attention backward has strictly lower wall-clock cost
   than H_kv-only scheduling. *)
Theorem ptlf_train_omp_2phase_attn_bwd_better :
  let T := 12 in
  let H := 14 in
  let H_kv := 2 in
  let seq := 256 in
  let per_head_q := seq * seq * 64 in
  let per_kv_tok := (H / H_kv) * seq * 64 in
  omp_task_wall_cost T H per_head_q + omp_task_wall_cost T (H_kv * seq) per_kv_tok <
  omp_task_wall_cost T H_kv ((H / H_kv) * per_head_q + seq * per_kv_tok).
Proof. vm_compute. reflexivity. Qed.

Theorem ptlf_train_wsum_signed_rel_abs : forall r neg,
  0 <= r -> Z.abs (ptlf_train_wsum_signed_rel r neg) = r.
Proof.
  intros r neg Hr. unfold ptlf_train_wsum_signed_rel.
  destruct (neg =? 0); lia.
Qed.

Theorem ptlf_train_wsum_shift_bounds : forall len,
  0 <= ptlf_train_wsum_shift len <= 8.
Proof.
  intros len. unfold ptlf_train_wsum_shift.
  destruct (len <=? 64); [lia | destruct (len <=? 1024); lia].
Qed.
