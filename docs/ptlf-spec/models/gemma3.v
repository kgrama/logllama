(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* Written by gen_models.py from model_tokens.tsv.  Do not edit. *)
(*
   gemma3.v -- src/models/gemma3.cpp

   Spec classes: sandwich.
   Source tokens: attn, attn_kv, attn_post_norm, build_ffn, embd_scale, ffn_gelu, ffn_par, ffn_post_norm, norm_rms, qk_norm, rope, softcap.
   Source features with no node in the spec graph: query and key norm.
   The token list comes from a text search of the source.  No theorem
   links these definitions to the C graph builder.
*)

From Stdlib Require Import List ZArith Bool Lia.
From PTLF Require Import ptlf16 ptlf_quant ptlf_ops ptlf_graph_ffn ptlf_graph_attn ptlf_loader ptlf_model_common ptlf_model_dense ptlf_model_sandwich.
Import ListNotations.

Open Scope Z_scope.

Definition m_gemma3_cfg : model_cfg := mk_model_cfg ARCH_GEMMA false false.

Theorem m_gemma3_flags :
  model_flags_of m_gemma3_cfg = mk_model_flags true false false false false true false false.
Proof. reflexivity. Qed.

Definition m_gemma3_opt : model_opt_settings := opt_settings_of true.

Theorem m_gemma3_opt_eq :
  m_gemma3_opt = mk_model_opt_settings 7 8 1 16 false.
Proof. reflexivity. Qed.

Definition m_gemma3_glu : glu_kind := dense_glu_kind (model_flags_of m_gemma3_cfg).

Theorem m_gemma3_glu_eq : m_gemma3_glu = GluGe.
Proof. reflexivity. Qed.

(* The gated feed-forward of the model source. *)
Definition m_gemma3_src_ffn : src_ffn := SrcGeGLU.

(* Whether the loader GLU kind is the kind of the model source. *)
Theorem m_gemma3_glu_vs_source : glu_matches_src m_gemma3_glu m_gemma3_src_ffn = true.
Proof. reflexivity. Qed.

Theorem m_gemma3_zero_gate : forall up, glu_fn m_gemma3_glu 0 up = 0.
Proof. intro up. apply glu_fn_zero_gate. exact I. Qed.

(* The loader sets the embedding scale from the flags. *)
Definition m_gemma3_scale_embd : bool := mf_embd_scale (model_flags_of m_gemma3_cfg).

Theorem m_gemma3_scale_embd_eq : m_gemma3_scale_embd = true.
Proof. reflexivity. Qed.

Definition m_gemma3_step := sandwich_step m_gemma3_glu.

Theorem m_gemma3_stack_has_dim : forall d p rope caches x,
  Forall (sandwich_layer_ok d) (gp_layers p) ->
  m7_has_dim d x ->
  m7_has_dim d (fst (stack (map (sandwich_glu_block m_gemma3_glu rope) (gp_layers p)) caches
                           (sandwich_embed p x))).
Proof. intros. apply sandwich_stack_has_dim; assumption. Qed.

Theorem m_gemma3_logits_length : forall p rope caches x,
  length (fst (m_gemma3_step p rope caches x)) = length (qten_rows (gp_head p)).
Proof. intros. apply sandwich_step_logits_length. Qed.

Theorem m_gemma3_cache_grow : forall rope l cache x,
  length (at_heads (sl_attn l)) = length cache ->
  map (@length kv_entry) (snd (sandwich_glu_block m_gemma3_glu rope l cache x))
  = map (fun c => S (length c)) cache.
Proof. intros. apply sandwich_block_cache_grow. assumption. Qed.

(* The soft-cap keeps the logit count. *)
Theorem m_gemma3_softcap_length : forall cap logits,
  length (softcap_logits cap logits) = length logits.
Proof. exact softcap_logits_length. Qed.
