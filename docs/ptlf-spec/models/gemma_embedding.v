(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* Written by gen_models.py from model_tokens.tsv.  Do not edit. *)
(*
   gemma_embedding.v -- src/models/gemma-embedding.cpp

   Spec classes: none.
   No block definition: the source builds attention with no KV cache.
   Source tokens: attn, attn_no_cache, attn_post_norm, build_ffn, embd_scale, ffn_gelu, ffn_par, ffn_post_norm, norm_rms, qk_norm, rope.
   Source features with no node in the spec graph: attention with no KV cache; query and key norm.
   The token list comes from a text search of the source.  No theorem
   links these definitions to the C graph builder.
*)

From Stdlib Require Import List ZArith Bool Lia.
From PTLF Require Import ptlf16 ptlf_quant ptlf_ops ptlf_graph_ffn ptlf_graph_attn ptlf_loader ptlf_model_common ptlf_model_dense.
Import ListNotations.

Open Scope Z_scope.

Definition m_gemma_embedding_cfg : model_cfg := mk_model_cfg ARCH_GEMMA1 false false.

Theorem m_gemma_embedding_flags :
  model_flags_of m_gemma_embedding_cfg = mk_model_flags true false false false false true false false.
Proof. reflexivity. Qed.

Definition m_gemma_embedding_opt : model_opt_settings := opt_settings_of false.

Theorem m_gemma_embedding_opt_eq :
  m_gemma_embedding_opt = mk_model_opt_settings 7 0 0 16 false.
Proof. reflexivity. Qed.

Definition m_gemma_embedding_glu : glu_kind := dense_glu_kind (model_flags_of m_gemma_embedding_cfg).

Theorem m_gemma_embedding_glu_eq : m_gemma_embedding_glu = GluGe.
Proof. reflexivity. Qed.

(* The gated feed-forward of the model source. *)
Definition m_gemma_embedding_src_ffn : src_ffn := SrcGeGLU.
