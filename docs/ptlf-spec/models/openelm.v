(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* Written by gen_models.py from model_tokens.tsv.  Do not edit. *)
(*
   openelm.v -- src/models/openelm.cpp

   Spec classes: dense.
   Source tokens: attn, attn_kv, build_ffn, embd_scale, ffn_par, ffn_silu, norm_rms, qk_norm, rope.
   Source features with no node in the spec graph: query and key norm.
   The token list comes from a text search of the source.  No theorem
   links these definitions to the C graph builder.
*)

From Stdlib Require Import List ZArith Bool Lia.
From PTLF Require Import ptlf16 ptlf_quant ptlf_ops ptlf_graph_ffn ptlf_graph_attn ptlf_loader ptlf_model_common ptlf_model_dense.
Import ListNotations.

Open Scope Z_scope.

Definition m_openelm_cfg : model_cfg := mk_model_cfg ARCH_LLAMA false false.

Theorem m_openelm_flags :
  model_flags_of m_openelm_cfg = mk_model_flags false false false false false false false false.
Proof. reflexivity. Qed.

Definition m_openelm_opt : model_opt_settings := opt_settings_of true.

Theorem m_openelm_opt_eq :
  m_openelm_opt = mk_model_opt_settings 7 8 1 16 false.
Proof. reflexivity. Qed.

Definition m_openelm_glu : glu_kind := dense_glu_kind (model_flags_of m_openelm_cfg).

Theorem m_openelm_glu_eq : m_openelm_glu = GluSwi.
Proof. reflexivity. Qed.

(* The gated feed-forward of the model source. *)
Definition m_openelm_src_ffn : src_ffn := SrcSwiGLU.

(* Whether the loader GLU kind is the kind of the model source. *)
Theorem m_openelm_glu_vs_source : glu_matches_src m_openelm_glu m_openelm_src_ffn = true.
Proof. reflexivity. Qed.

Theorem m_openelm_zero_gate : forall up, glu_fn m_openelm_glu 0 up = 0.
Proof. intro up. apply glu_fn_zero_gate. exact I. Qed.

Definition m_openelm_step := dense_step m_openelm_glu.

Theorem m_openelm_stack_has_dim : forall d p rope caches x,
  Forall (dense_layer_ok d) (dp_layers p) ->
  m7_has_dim d x ->
  m7_has_dim d (fst (stack (map (dense_block m_openelm_glu rope) (dp_layers p)) caches x)).
Proof. intros. apply dense_stack_has_dim; assumption. Qed.

Theorem m_openelm_logits_length : forall p rope caches x,
  length (fst (m_openelm_step p rope caches x)) = length (qten_rows (dp_head p)).
Proof. intros. apply dense_step_logits_length. Qed.

Theorem m_openelm_cache_grow : forall rope l cache x,
  length (at_heads (dl_attn l)) = length cache ->
  map (@length kv_entry) (snd (dense_block m_openelm_glu rope l cache x))
  = map (fun c => S (length c)) cache.
Proof. intros. apply dense_block_cache_grow. assumption. Qed.
