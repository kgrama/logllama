(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* Written by gen_models.py from model_tokens.tsv.  Do not edit. *)
(*
   t5.v -- src/models/t5.cpp

   Spec classes: dense.
   Source tokens: attn, attn_cross, attn_kv, attn_no_cache, ffn_gelu, ffn_par, ffn_relu, ffn_seq, norm_rms.
   Source features with no node in the spec graph: cross attention; attention with no KV cache; feed-forward with no gate (LLM_FFN_SEQ).
   The token list comes from a text search of the source.  No theorem
   links these definitions to the C graph builder.
*)

From Stdlib Require Import List ZArith Bool Lia.
From PTLF Require Import ptlf16 ptlf_quant ptlf_ops ptlf_graph_ffn ptlf_graph_attn ptlf_loader ptlf_model_common ptlf_model_dense.
Import ListNotations.

Open Scope Z_scope.

Definition m_t5_cfg : model_cfg := mk_model_cfg ARCH_T5 false false.

Theorem m_t5_flags :
  model_flags_of m_t5_cfg = mk_model_flags false false false false false false false false.
Proof. reflexivity. Qed.

Definition m_t5_opt : model_opt_settings := opt_settings_of true.

Theorem m_t5_opt_eq :
  m_t5_opt = mk_model_opt_settings 7 8 1 16 false.
Proof. reflexivity. Qed.

Definition m_t5_glu : glu_kind := dense_glu_kind (model_flags_of m_t5_cfg).

Theorem m_t5_glu_eq : m_t5_glu = GluSwi.
Proof. reflexivity. Qed.

(* The gated feed-forward of the model source. *)
Definition m_t5_src_ffn : src_ffn := SrcOther.

(* Whether the loader GLU kind is the kind of the model source. *)
Theorem m_t5_glu_vs_source : glu_matches_src m_t5_glu m_t5_src_ffn = false.
Proof. reflexivity. Qed.

Theorem m_t5_zero_gate : forall up, glu_fn m_t5_glu 0 up = 0.
Proof. intro up. apply glu_fn_zero_gate. exact I. Qed.

Definition m_t5_step := dense_step m_t5_glu.

Theorem m_t5_stack_has_dim : forall d p rope caches x,
  Forall (dense_layer_ok d) (dp_layers p) ->
  m7_has_dim d x ->
  m7_has_dim d (fst (stack (map (dense_block m_t5_glu rope) (dp_layers p)) caches x)).
Proof. intros. apply dense_stack_has_dim; assumption. Qed.

Theorem m_t5_logits_length : forall p rope caches x,
  length (fst (m_t5_step p rope caches x)) = length (qten_rows (dp_head p)).
Proof. intros. apply dense_step_logits_length. Qed.

Theorem m_t5_cache_grow : forall rope l cache x,
  length (at_heads (dl_attn l)) = length cache ->
  map (@length kv_entry) (snd (dense_block m_t5_glu rope l cache x))
  = map (fun c => S (length c)) cache.
Proof. intros. apply dense_block_cache_grow. assumption. Qed.
