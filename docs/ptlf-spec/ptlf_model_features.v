(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_model_features.v -- Optional model features on m7 nodes.         *)
(*                                                                       *)
(* Covers:                                                               *)
(*   1. Attention-sink softmax on PTLF16 codes                           *)
(*   2. Shared KV layers: the loader source layer                        *)
(*   3. AltUp correct step on a list of m7 streams                       *)
(*   4. Clamped SwiGLU with alpha 1.702 and limit 7                      *)
(*   5. Partial RoPE dimension and tensor widths                         *)
(* ===================================================================== *)

From Stdlib Require Import List ZArith Reals Bool Lia Lra.
From PTLF Require Import ptlf16 ptlf_quant ptlf_ops ptlf_graph_ffn ptlf_graph_attn
                         ptlf_pure_log ptlf_loader ptlf_altup_ple ptlf_attn_sinks_glu
                         ptlf_model_common.
Import ListNotations.

Open Scope Z_scope.

(* --------------------------------------------------------------------- *)
(* 1. Attention-sink softmax                                             *)
(* --------------------------------------------------------------------- *)

(* The sink score joins the softmax and its weight is dropped. *)
Definition p16_sink_softmax (sink : Z) (scores : list Z) : list Z :=
  firstn (length scores) (p16_softmax (scores ++ [sink])).

Theorem p16_sink_softmax_length : forall sink scores,
  length (p16_sink_softmax sink scores) = length scores.
Proof.
  intros sink scores. unfold p16_sink_softmax.
  rewrite length_firstn, p16_softmax_length, length_app. cbn [length]. lia.
Qed.

(* --------------------------------------------------------------------- *)
(* 2. Shared KV layers                                                   *)
(* --------------------------------------------------------------------- *)

(* A layer at or past n_kv_from_start has no KV weights.  The loader gives
   it the source layer of kv_shared_src. *)
Theorem shared_kv_loader_src : forall n_kv_from_start l is_swa,
  2 <= n_kv_from_start ->
  n_kv_from_start <= l ->
  loader_kv_src_layer false (kv_shared_src n_kv_from_start is_swa) l
  = kv_shared_src n_kv_from_start is_swa.
Proof.
  intros n l is_swa Hn Hl. unfold loader_kv_src_layer, kv_shared_src. cbn [negb andb].
  destruct is_swa.
  - replace (0 <=? n - 2) with true by (symmetry; apply Z.leb_le; lia).
    replace (n - 2 <? l) with true by (symmetry; apply Z.ltb_lt; lia). reflexivity.
  - replace (0 <=? n - 1) with true by (symmetry; apply Z.leb_le; lia).
    replace (n - 1 <? l) with true by (symmetry; apply Z.ltb_lt; lia). reflexivity.
Qed.

(* The source layer owns its cache: it is below n_kv_from_start. *)
Theorem shared_kv_src_is_owner : forall n_kv_from_start l is_swa,
  2 <= n_kv_from_start ->
  n_kv_from_start <= l ->
  0 <= loader_kv_src_layer false (kv_shared_src n_kv_from_start is_swa) l < n_kv_from_start.
Proof.
  intros n l is_swa Hn Hl. rewrite shared_kv_loader_src by assumption.
  apply (kv_shared_no_chain n l is_swa Hn Hl).
Qed.

(* --------------------------------------------------------------------- *)
(* 3. AltUp correct step                                                 *)
(* --------------------------------------------------------------------- *)

Definition altup_streams_ok (d n : nat) (ss : list ptlf_quant_act) : Prop :=
  length ss = n /\ Forall (m7_has_dim d) ss.

(* corrected_s = pred_s + coef_s * (act - pred_act), on rotated blocks. *)
Definition altup_correct (coefs : list Z) (preds : list ptlf_quant_act)
    (pred_act act : ptlf_quant_act) : list ptlf_quant_act :=
  let innov := m7_sub act pred_act in
  map (fun cp => m7_add (snd cp) (m7_scale (fst cp) innov)) (combine coefs preds).

Theorem altup_correct_ok : forall d n coefs preds pred_act act,
  length coefs = n ->
  altup_streams_ok d n preds ->
  m7_has_dim d pred_act -> m7_has_dim d act ->
  altup_streams_ok d n (altup_correct coefs preds pred_act act).
Proof.
  intros d n coefs preds pred_act act Hc [Hlen Hall] Hpa Ha.
  unfold altup_correct. cbv zeta. split.
  - rewrite length_map, length_combine. lia.
  - apply Forall_forall. intros v Hin. apply in_map_iff in Hin.
    destruct Hin as [[c p] [<- Hin]]. cbn [fst snd].
    apply in_combine_r in Hin. rewrite Forall_forall in Hall.
    apply m7_add_has_dim; [apply Hall, Hin|].
    apply m7_scale_has_dim, m7_sub_has_dim; assumption.
Qed.

(* Every stream element has one flat index in [0, n_altup * n_tokens * n_embd). *)
Theorem altup_stream_index_unique : forall n_embd n_tokens n_altup s1 t1 c1 s2 t2 c2,
  0 < n_embd -> 0 < n_tokens -> 0 < n_altup ->
  0 <= s1 < n_altup -> 0 <= t1 < n_tokens -> 0 <= c1 < n_embd ->
  0 <= s2 < n_altup -> 0 <= t2 < n_tokens -> 0 <= c2 < n_embd ->
  altup_idx n_embd n_tokens s1 t1 c1 = altup_idx n_embd n_tokens s2 t2 c2 ->
  s1 = s2 /\ t1 = t2 /\ c1 = c2.
Proof. exact altup_idx_injective. Qed.

(* --------------------------------------------------------------------- *)
(* 4. Clamped SwiGLU, alpha 1.702, limit 7                               *)
(* --------------------------------------------------------------------- *)

Theorem r_swiglu_oai_zero_gate : forall up,
  r_swiglu_clamped 1.702 7 0 up = 0%R.
Proof. intro up. apply r_swiglu_clamped_zero_gate. lra. Qed.

Theorem r_swiglu_oai_zero_up_neg1 : forall gate,
  r_swiglu_clamped 1.702 7 gate (-1) = 0%R.
Proof. intro gate. apply r_swiglu_clamped_zero_up_neg1. lra. Qed.

(* --------------------------------------------------------------------- *)
(* 5. Partial RoPE dimension and tensor widths                           *)
(* --------------------------------------------------------------------- *)

(* The rotated width of a layer is in (0, head_dim]. *)
Theorem rope_n_rot_in_range : forall n_rot head_dim,
  0 < head_dim -> 0 < ptlf_layer_rope_n_rot n_rot head_dim <= head_dim.
Proof. exact ptlf_layer_rope_n_rot_bounds. Qed.

(* The output weights load at 7 bits, embeddings and norms at 9. *)
Theorem lmhead_bpw : forall B_user, select_tensor_bpw B_user 2 RoleLMHead = 7.
Proof. reflexivity. Qed.

Theorem embed_bpw : forall B_user rank, select_tensor_bpw B_user rank RoleEmbed = 9.
Proof. reflexivity. Qed.

Theorem linear2d_bpw : forall B_user,
  select_tensor_bpw B_user 2 RoleLinear2D = clamp_bpw B_user.
Proof. reflexivity. Qed.
