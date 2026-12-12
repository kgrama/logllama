(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_model_sandwich.v -- Sandwich-norm decoder class, arch_id 1.      *)
(*                                                                       *)
(* Each branch output takes an RMS norm before the residual add.  The    *)
(* per-model files in models/ instantiate this class.                    *)
(*                                                                       *)
(* Covers:                                                               *)
(*   1. Loader flags                                                     *)
(*   2. Real tanh, GELU-tanh, GeGLU and logit soft-cap                   *)
(*   3. Embedding scale, sandwich-norm block, soft-capped LM head        *)
(*   4. Dimension and logit-count theorems                               *)
(*                                                                       *)
(* The theorems of part 2 are about real functions.  No theorem here     *)
(* bounds the distance from p16_geglu_z or p16_softcap_z to them.        *)
(* ===================================================================== *)

From Stdlib Require Import List ZArith Reals Bool Lia Lra.
From PTLF Require Import ptlf16 ptlf_quant ptlf_ops ptlf_graph_ffn ptlf_graph_attn
                         ptlf_pure_log ptlf_loader ptlf_model_common.
Import ListNotations.

(* --------------------------------------------------------------------- *)
(* 1. Loader flags                                                       *)
(* --------------------------------------------------------------------- *)

Definition gemma_cfg : model_cfg := mk_model_cfg ARCH_GEMMA false false.

Theorem gemma_flags :
  model_flags_of gemma_cfg = mk_model_flags true false false false false true false false.
Proof. reflexivity. Qed.

Theorem gemma_glu_is_geglu :
  dense_glu_kind (model_flags_of gemma_cfg) = GluGe.
Proof. reflexivity. Qed.

(* --------------------------------------------------------------------- *)
(* 2. Real tanh, GELU-tanh, GeGLU, soft-cap                              *)
(* --------------------------------------------------------------------- *)

Section GemmaReal.

Open Scope R_scope.

Definition r_sigmoid (x : R) : R := / (1 + exp (- x)).

Lemma r_sigmoid_bounds : forall x, 0 < r_sigmoid x < 1.
Proof.
  intro x. unfold r_sigmoid.
  pose proof (exp_pos (- x)) as He.
  split.
  - apply Rinv_0_lt_compat. lra.
  - apply Rmult_lt_reg_l with (1 + exp (- x)); [lra|].
    rewrite Rinv_r by lra. lra.
Qed.

Lemma r_sigmoid_sym : forall x, r_sigmoid (- x) = 1 - r_sigmoid x.
Proof.
  intro x. unfold r_sigmoid.
  rewrite Ropp_involutive.
  pose proof (exp_pos x) as Hp.
  pose proof (exp_pos (- x)) as Hn.
  assert (Hprod : exp x * exp (- x) = 1).
  { rewrite <- exp_plus. replace (x + - x) with 0 by ring. apply exp_0. }
  apply Rmult_eq_reg_l with ((1 + exp x) * (1 + exp (- x))); [| nra].
  field_simplify; try nra.
Qed.

Definition r_tanh (x : R) : R := 2 * r_sigmoid (2 * x) - 1.

Theorem r_tanh_0 : r_tanh 0 = 0.
Proof.
  unfold r_tanh, r_sigmoid.
  replace (- (2 * 0)) with 0 by ring.
  rewrite exp_0. field.
Qed.

Theorem r_tanh_odd : forall x, r_tanh (- x) = - r_tanh x.
Proof.
  intro x. unfold r_tanh.
  replace (2 * - x) with (- (2 * x)) by ring.
  rewrite r_sigmoid_sym. ring.
Qed.

Theorem r_tanh_bounds : forall x, -1 < r_tanh x < 1.
Proof.
  intro x. unfold r_tanh.
  pose proof (r_sigmoid_bounds (2 * x)). lra.
Qed.

Theorem r_tanh_abs_le_1 : forall x, Rabs (r_tanh x) <= 1.
Proof.
  intro x. pose proof (r_tanh_bounds x).
  apply Rabs_le. lra.
Qed.

Definition r_gelu_tanh (c1 c2 x : R) : R :=
  (1 / 2) * x * (1 + r_tanh (c1 * (x + c2 * x * x * x))).

Definition r_geglu (c1 c2 gate up : R) : R :=
  r_gelu_tanh c1 c2 gate * up.

Theorem r_gelu_tanh_0 : forall c1 c2, r_gelu_tanh c1 c2 0 = 0.
Proof. intros c1 c2. unfold r_gelu_tanh. ring. Qed.

Theorem r_geglu_zero_gate : forall c1 c2 up, r_geglu c1 c2 0 up = 0.
Proof. intros c1 c2 up. unfold r_geglu. rewrite r_gelu_tanh_0. ring. Qed.

Theorem r_geglu_zero_up : forall c1 c2 gate, r_geglu c1 c2 gate 0 = 0.
Proof. intros c1 c2 gate. unfold r_geglu. ring. Qed.

(* |GELU-tanh(x)| <= |x|. *)
Theorem r_gelu_tanh_abs_le : forall c1 c2 x,
  Rabs (r_gelu_tanh c1 c2 x) <= Rabs x.
Proof.
  intros c1 c2 x. unfold r_gelu_tanh.
  pose proof (r_tanh_bounds (c1 * (x + c2 * x * x * x))) as Ht.
  set (t := r_tanh (c1 * (x + c2 * x * x * x))) in *.
  replace (1 / 2 * x * (1 + t)) with (x * ((1 + t) / 2)) by field.
  rewrite Rabs_mult.
  rewrite (Rabs_pos_eq ((1 + t) / 2)) by lra.
  pose proof (Rabs_pos x). nra.
Qed.

(* Soft-cap: cap * tanh(x / cap). *)
Definition r_softcap (cap x : R) : R := cap * r_tanh (x / cap).

Theorem r_softcap_0 : forall cap, cap <> 0 -> r_softcap cap 0 = 0.
Proof.
  intros cap Hcap. unfold r_softcap.
  replace (0 / cap) with 0 by (field; exact Hcap).
  rewrite r_tanh_0. ring.
Qed.

Theorem r_softcap_odd : forall cap x,
  cap <> 0 -> r_softcap cap (- x) = - r_softcap cap x.
Proof.
  intros cap x Hcap. unfold r_softcap.
  replace (- x / cap) with (- (x / cap)) by (field; exact Hcap).
  rewrite r_tanh_odd. ring.
Qed.

Theorem r_softcap_strict_bounds : forall cap x,
  0 < cap -> - cap < r_softcap cap x < cap.
Proof.
  intros cap x Hcap. unfold r_softcap.
  pose proof (r_tanh_bounds (x / cap)). nra.
Qed.

Theorem r_softcap_abs_le : forall cap x,
  0 < cap -> Rabs (r_softcap cap x) <= cap.
Proof.
  intros cap x Hcap.
  pose proof (r_softcap_strict_bounds cap x Hcap).
  apply Rabs_le. lra.
Qed.

Theorem embd_scale_pos : forall n : nat, (0 < n)%nat -> 0 < sqrt (INR n).
Proof. intros n Hn. apply sqrt_lt_R0, lt_0_INR, Hn. Qed.

Theorem embd_scale_sq : forall n : nat, sqrt (INR n) * sqrt (INR n) = INR n.
Proof. intro n. apply sqrt_sqrt, pos_INR. Qed.

End GemmaReal.

(* --------------------------------------------------------------------- *)
(* 3. Embedding scale, sandwich-norm block, soft-capped LM head          *)
(* --------------------------------------------------------------------- *)

Open Scope Z_scope.

(* PTLF16 code of sqrt(n_embd), as the loader computes embd_scale_p16. *)
Definition gemma_embd_scale (n_embd : nat) : Z :=
  p16_sqrt (p16_of_pos_int (Z.of_nat n_embd)).

Definition gemma_embed (n_embd : nat) (x : ptlf_quant_act) : ptlf_quant_act :=
  m7_scale (gemma_embd_scale n_embd) x.

Record sandwich_layer : Type := mk_sandwich_layer {
  sl_attn          : attn_params;
  sl_ffn           : ffn_params;
  sl_attn_post_eps : Z;
  sl_ffn_post_eps  : Z
}.

(* x1 = x + norm(attn(x)), out = x1 + norm(ffn(x1)).  f is the GLU. *)
Definition sandwich_block (f : Z -> Z -> Z) (rope : list (Z * Z)) (l : sandwich_layer)
    : block_fn :=
  fun cache x =>
    let r  := attn_branch (sl_attn l) rope cache x in
    let x1 := m7_add x (m7_rms_norm (sl_attn_post_eps l) (fst r)) in
    let b  := ffn_glu_branch f (sl_ffn l) x1 in
    (m7_add x1 (m7_rms_norm (sl_ffn_post_eps l) b), snd r).

Definition sandwich_glu_block (k : glu_kind) (rope : list (Z * Z)) (l : sandwich_layer)
    : block_fn :=
  sandwich_block (glu_fn k) rope l.

(* cap = 0 means no soft-cap, as final_softcap_p16 = 0 in the loader. *)
Definition softcap_logits (cap : Z) (logits : list Z) : list Z :=
  if code_r cap =? 0 then logits else map (p16_softcap_z cap) logits.

Record sandwich_params : Type := mk_sandwich_params {
  gp_n_embd     : nat;
  gp_scale_embd : bool;
  gp_layers     : list sandwich_layer;
  gp_eps        : Z;
  gp_head       : ptlf_quant_tensor;
  gp_cap        : Z
}.

Definition sandwich_embed (p : sandwich_params) (x : ptlf_quant_act) : ptlf_quant_act :=
  if gp_scale_embd p then gemma_embed (gp_n_embd p) x else x.

Definition sandwich_step (k : glu_kind) (p : sandwich_params) (rope : list (Z * Z))
    (caches : list kv_cache) (x : ptlf_quant_act) : list Z * list kv_cache :=
  let r := stack (map (sandwich_glu_block k rope) (gp_layers p)) caches (sandwich_embed p x) in
  (softcap_logits (gp_cap p) (lm_head (gp_eps p) (gp_head p) (fst r)), snd r).

Definition sandwich_layer_ok (d : nat) (l : sandwich_layer) : Prop :=
  attn_ok d (sl_attn l) /\ ffn_ok d (sl_ffn l).

(* --------------------------------------------------------------------- *)
(* 4. Theorems                                                           *)
(* --------------------------------------------------------------------- *)

Theorem gemma_embed_has_dim : forall d n x,
  m7_has_dim d x -> m7_has_dim d (gemma_embed n x).
Proof. intros. apply m7_scale_has_dim. assumption. Qed.

Theorem sandwich_block_keeps_dim : forall d f rope l,
  sandwich_layer_ok d l -> block_keeps_dim d (sandwich_block f rope l).
Proof.
  intros d f rope l [Ha Hf] c x Hx. unfold sandwich_block. cbv zeta. cbn [fst].
  apply m7_add_has_dim.
  - apply m7_add_has_dim; [exact Hx|].
    apply m7_rms_norm_has_dim, attn_branch_has_dim, Ha.
  - apply m7_rms_norm_has_dim, ffn_glu_branch_has_dim, Hf.
Qed.

Theorem sandwich_block_cache_grow : forall f rope l cache x,
  length (at_heads (sl_attn l)) = length cache ->
  map (@length kv_entry) (snd (sandwich_block f rope l cache x))
  = map (fun c => S (length c)) cache.
Proof.
  intros f rope l cache x H. unfold sandwich_block. cbv zeta. cbn [snd].
  apply attn_branch_cache_grow, H.
Qed.

Theorem sandwich_embed_has_dim : forall d p x,
  m7_has_dim d x -> m7_has_dim d (sandwich_embed p x).
Proof.
  intros d p x Hx. unfold sandwich_embed.
  destruct (gp_scale_embd p); [apply gemma_embed_has_dim, Hx | exact Hx].
Qed.

Theorem sandwich_stack_has_dim : forall d k p rope caches x,
  Forall (sandwich_layer_ok d) (gp_layers p) ->
  m7_has_dim d x ->
  m7_has_dim d (fst (stack (map (sandwich_glu_block k rope) (gp_layers p)) caches
                           (sandwich_embed p x))).
Proof.
  intros d k p rope caches x Hall Hx.
  apply stack_has_dim; [|apply sandwich_embed_has_dim, Hx].
  apply Forall_map. eapply Forall_impl; [|exact Hall].
  intros l Hl. apply sandwich_block_keeps_dim, Hl.
Qed.

Theorem softcap_logits_length : forall cap logits,
  length (softcap_logits cap logits) = length logits.
Proof.
  intros cap logits. unfold softcap_logits.
  destruct (code_r cap =? 0); [reflexivity | apply length_map].
Qed.

(* A zero logit stays zero under the soft-cap. *)
Theorem softcap_logits_zero : forall cap n,
  softcap_logits cap (repeat 0 n) = repeat 0 n.
Proof.
  intros cap n. unfold softcap_logits.
  destruct (code_r cap =? 0); [reflexivity|].
  induction n as [|n IH]; [reflexivity|].
  cbn [repeat map]. rewrite p16_softcap_z_zero_x, IH. reflexivity.
Qed.

Theorem sandwich_step_logits_length : forall k p rope caches x,
  length (fst (sandwich_step k p rope caches x)) = length (qten_rows (gp_head p)).
Proof.
  intros. unfold sandwich_step. cbv zeta. cbn [fst].
  rewrite softcap_logits_length. apply lm_head_length.
Qed.
