(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* Written by gen_models.py from model_tokens.tsv.  Do not edit. *)
(*
   qwen35.v -- src/models/qwen35.cpp

   Spec classes: dense, hybrid.
   Source tokens: attn, attn_gate, attn_kv, attn_post_norm, base_delta_net, build_ffn, embd_scale, ffn_par, ffn_silu, is_recr, norm_rms, qk_norm, rope, ssm.
   Source features with no node in the spec graph: attention output gate; query and key norm; state-space or delta-net mixer.
   The token list comes from a text search of the source.  No theorem
   links these definitions to the C graph builder.
*)

From Stdlib Require Import List ZArith Bool Lia.
From PTLF Require Import ptlf16 ptlf_quant ptlf_ops ptlf_graph_ffn ptlf_graph_attn ptlf_loader ptlf_model_common ptlf_model_dense ptlf_model_recurrent.
Import ListNotations.

Open Scope Z_scope.

Definition m_qwen35_cfg : model_cfg := mk_model_cfg ARCH_QWEN false false.

Theorem m_qwen35_flags :
  model_flags_of m_qwen35_cfg = mk_model_flags false false false false false false false false.
Proof. reflexivity. Qed.

Definition m_qwen35_opt : model_opt_settings := opt_settings_of true.

Theorem m_qwen35_opt_eq :
  m_qwen35_opt = mk_model_opt_settings 7 8 1 16 false.
Proof. reflexivity. Qed.

Definition m_qwen35_glu : glu_kind := dense_glu_kind (model_flags_of m_qwen35_cfg).

Theorem m_qwen35_glu_eq : m_qwen35_glu = GluSwi.
Proof. reflexivity. Qed.

(* The gated feed-forward of the model source. *)
Definition m_qwen35_src_ffn : src_ffn := SrcSwiGLU.

(* Whether the loader GLU kind is the kind of the model source. *)
Theorem m_qwen35_glu_vs_source : glu_matches_src m_qwen35_glu m_qwen35_src_ffn = true.
Proof. reflexivity. Qed.

Theorem m_qwen35_zero_gate : forall up, glu_fn m_qwen35_glu 0 up = 0.
Proof. intro up. apply glu_fn_zero_gate. exact I. Qed.

Definition m_qwen35_step := dense_step m_qwen35_glu.

Theorem m_qwen35_stack_has_dim : forall d p rope caches x,
  Forall (dense_layer_ok d) (dp_layers p) ->
  m7_has_dim d x ->
  m7_has_dim d (fst (stack (map (dense_block m_qwen35_glu rope) (dp_layers p)) caches x)).
Proof. intros. apply dense_stack_has_dim; assumption. Qed.

Theorem m_qwen35_logits_length : forall p rope caches x,
  length (fst (m_qwen35_step p rope caches x)) = length (qten_rows (dp_head p)).
Proof. intros. apply dense_step_logits_length. Qed.

Theorem m_qwen35_cache_grow : forall rope l cache x,
  length (at_heads (dl_attn l)) = length cache ->
  map (@length kv_entry) (snd (dense_block m_qwen35_glu rope l cache x))
  = map (fun c => S (length c)) cache.
Proof. intros. apply dense_block_cache_grow. assumption. Qed.

(* A recurrent layer keeps the cache.  The mixer is a parameter. *)
Definition m_qwen35_layer_block (recr : bool) (mix : mixer) (pf : ffn_params)
    (attn : block_fn) : block_fn :=
  if recr then recr_block (glu_fn m_qwen35_glu) mix pf else attn.

Theorem m_qwen35_layer_keeps_dim : forall d recr mix pf attn,
  mixer_keeps_dim d mix -> ffn_ok d pf -> block_keeps_dim d attn ->
  block_keeps_dim d (m_qwen35_layer_block recr mix pf attn).
Proof.
  intros d recr mix pf attn Hm Hf Ha. unfold m_qwen35_layer_block.
  destruct recr; [apply recr_block_keeps_dim; assumption | exact Ha].
Qed.

Theorem m_qwen35_recr_cache_same : forall mix pf attn cache x,
  snd (m_qwen35_layer_block true mix pf attn cache x) = cache.
Proof. reflexivity. Qed.

(* The source marks layer i recurrent unless (i + 1) is a multiple of
   the full-attention interval. *)
Theorem m_qwen35_first_attn_layer : forall interval,
  (0 < interval)%nat ->
  is_recr_layer interval (interval - 1) = false /\
  forall i, (i + 1 < interval)%nat -> is_recr_layer interval i = true.
Proof.
  intros interval H. split; [apply first_attn_layer, H|].
  intros i Hi. apply recr_before_first_attn, Hi.
Qed.
