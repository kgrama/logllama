(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* Written by gen_models.py from model_tokens.tsv.  Do not edit. *)
(*
   kimi_k31.v -- src/models/kimi-k31.cpp

   Spec classes: moe, hybrid.
   Source tokens: attn, attn_gate, base_delta_net, embd_scale, ffn_other, is_recr, moe, norm_layer, norm_rms, shexp, ssm.
   Source features with no node in the spec graph: attention output gate; an activation other than SiLU, GELU, ReLU; LayerNorm in the graph; state-space or delta-net mixer.
   The token list comes from a text search of the source.  No theorem
   links these definitions to the C graph builder.
*)

From Stdlib Require Import List ZArith Bool Lia.
From PTLF Require Import ptlf16 ptlf_quant ptlf_ops ptlf_graph_ffn ptlf_graph_attn ptlf_loader ptlf_model_common ptlf_model_dense ptlf_model_moe ptlf_model_recurrent.
Import ListNotations.

Open Scope Z_scope.

Definition m_kimi_k31_cfg : model_cfg := mk_model_cfg ARCH_SSM_RWKV false false.

Theorem m_kimi_k31_flags :
  model_flags_of m_kimi_k31_cfg = mk_model_flags false false false false false false false false.
Proof. reflexivity. Qed.

Definition m_kimi_k31_opt : model_opt_settings := opt_settings_of true.

Theorem m_kimi_k31_opt_eq :
  m_kimi_k31_opt = mk_model_opt_settings 7 8 1 16 false.
Proof. reflexivity. Qed.

Definition m_kimi_k31_glu : glu_kind := dense_glu_kind (model_flags_of m_kimi_k31_cfg).

Theorem m_kimi_k31_glu_eq : m_kimi_k31_glu = GluSwi.
Proof. reflexivity. Qed.

(* The gated feed-forward of the model source. *)
Definition m_kimi_k31_src_ffn : src_ffn := SrcOther.

(* Expert GLU: clamped SwiGLU, then ReGLU, then GeGLU, then SwiGLU. *)
Definition m_kimi_k31_moe_glu : glu_kind :=
  moe_glu_kind None (model_flags_of m_kimi_k31_cfg).

Theorem m_kimi_k31_moe_glu_eq : m_kimi_k31_moe_glu = GluSwi.
Proof. reflexivity. Qed.

Theorem m_kimi_k31_moe_glu_vs_source : 
  glu_matches_src (m_kimi_k31_moe_glu) m_kimi_k31_src_ffn = false.
Proof. reflexivity. Qed.

Theorem m_kimi_k31_moe_zero_gate : forall up, glu_fn m_kimi_k31_moe_glu 0 up = 0.
Proof. intro up. apply glu_fn_zero_gate. exact I. Qed.

(* The router reads the layer input when the flag is set. *)
Definition m_kimi_k31_pre_attn : bool := mf_moe_pre_attn (model_flags_of m_kimi_k31_cfg).

Theorem m_kimi_k31_pre_attn_eq : m_kimi_k31_pre_attn = false.
Proof. reflexivity. Qed.

Definition m_kimi_k31_moe_step :=
  moe_step (m_kimi_k31_moe_glu) m_kimi_k31_glu m_kimi_k31_pre_attn.

Theorem m_kimi_k31_moe_stack_has_dim : forall d k p rope caches x,
  Forall (moe_layer_ok d) (mm_layers p) ->
  m7_has_dim d x ->
  m7_has_dim d (fst (stack (map (moe_block k m_kimi_k31_glu m_kimi_k31_pre_attn rope) (mm_layers p))
                           caches x)).
Proof. intros. apply moe_stack_has_dim; assumption. Qed.

Theorem m_kimi_k31_moe_logits_length : forall k p rope caches x,
  length (fst (moe_step k m_kimi_k31_glu m_kimi_k31_pre_attn p rope caches x))
  = length (qten_rows (mm_head p)).
Proof. intros. apply moe_step_logits_length. Qed.

(* The selected experts are distinct and inside the expert count. *)
Theorem m_kimi_k31_moe_selection : forall d l xr,
  moe_layer_ok d l ->
  NoDup (moe_ids (ml_moe l) xr) /\
  length (moe_ids (ml_moe l) xr) = moe_used (ml_moe l) /\
  forall e, In e (moe_ids (ml_moe l) xr) -> (e < moe_E (ml_moe l))%nat.
Proof. exact moe_layer_selection. Qed.

(* Loader weight normalization with no expert_weights_norm key. *)
Theorem m_kimi_k31_moe_norm_weights : forall router_scale,
  loader_moe_norm_weights ARCH_SSM_RWKV false false router_scale
  = orb false router_scale.
Proof. intros []; reflexivity. Qed.

(* A recurrent layer keeps the cache.  The mixer is a parameter. *)
Definition m_kimi_k31_layer_block (recr : bool) (mix : mixer) (pf : ffn_params)
    (attn : block_fn) : block_fn :=
  if recr then recr_block (glu_fn m_kimi_k31_glu) mix pf else attn.

Theorem m_kimi_k31_layer_keeps_dim : forall d recr mix pf attn,
  mixer_keeps_dim d mix -> ffn_ok d pf -> block_keeps_dim d attn ->
  block_keeps_dim d (m_kimi_k31_layer_block recr mix pf attn).
Proof.
  intros d recr mix pf attn Hm Hf Ha. unfold m_kimi_k31_layer_block.
  destruct recr; [apply recr_block_keeps_dim; assumption | exact Ha].
Qed.

Theorem m_kimi_k31_recr_cache_same : forall mix pf attn cache x,
  snd (m_kimi_k31_layer_block true mix pf attn cache x) = cache.
Proof. reflexivity. Qed.
