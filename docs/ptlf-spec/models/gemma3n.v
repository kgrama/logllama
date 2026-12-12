(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* Written by gen_models.py from model_tokens.tsv.  Do not edit. *)
(*
   gemma3n.v -- src/models/gemma3n.cpp

   Spec classes: none.
   No block definition: the source builds no gated feed-forward.
   Source tokens: altup, attn, attn_kv, attn_post_norm, embd_scale, ffn_post_norm, kv_share, laurel, norm_rms, ple, qk_norm, rope, softcap.
   Source features with no node in the spec graph: Laurel branch; query and key norm.
   The token list comes from a text search of the source.  No theorem
   links these definitions to the C graph builder.
*)

From Stdlib Require Import List ZArith Bool Lia.
From PTLF Require Import ptlf16 ptlf_quant ptlf_ops ptlf_graph_ffn ptlf_graph_attn ptlf_loader ptlf_model_common ptlf_model_dense ptlf_model_sandwich ptlf_altup_ple ptlf_model_features.
Import ListNotations.

Open Scope Z_scope.

Definition m_gemma3n_cfg : model_cfg := mk_model_cfg ARCH_GEMMA3N true true.

Theorem m_gemma3n_flags :
  model_flags_of m_gemma3n_cfg = mk_model_flags true false false false true true false false.
Proof. reflexivity. Qed.

Definition m_gemma3n_opt : model_opt_settings := opt_settings_of true.

Theorem m_gemma3n_opt_eq :
  m_gemma3n_opt = mk_model_opt_settings 7 8 1 16 false.
Proof. reflexivity. Qed.

Definition m_gemma3n_glu : glu_kind := dense_glu_kind (model_flags_of m_gemma3n_cfg).

Theorem m_gemma3n_glu_eq : m_gemma3n_glu = GluGe.
Proof. reflexivity. Qed.

(* The gated feed-forward of the model source. *)
Definition m_gemma3n_src_ffn : src_ffn := SrcOther.

(* The soft-cap keeps the logit count. *)
Theorem m_gemma3n_softcap_length : forall cap logits,
  length (softcap_logits cap logits) = length logits.
Proof. exact softcap_logits_length. Qed.

(* A layer with no KV weights reads the cache of an owner layer. *)
Theorem m_gemma3n_shared_kv_src : forall l is_swa,
  20 <= l ->
  0 <= loader_kv_src_layer false (kv_shared_src 20 is_swa) l < 20.
Proof. intros. apply shared_kv_src_is_owner; lia. Qed.

(* The AltUp correct step keeps the stream count and each dimension. *)
Theorem m_gemma3n_altup_correct_ok : forall d n coefs preds pred_act act,
  length coefs = n ->
  altup_streams_ok d n preds ->
  m7_has_dim d pred_act -> m7_has_dim d act ->
  altup_streams_ok d n (altup_correct coefs preds pred_act act).
Proof. exact altup_correct_ok. Qed.
