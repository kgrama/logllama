(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* Written by gen_models.py from model_tokens.tsv.  Do not edit. *)
(*
   modern_bert.v -- src/models/modern-bert.cpp

   Spec classes: none.
   No block definition: the source builds attention with no KV cache.
   Source tokens: attn, attn_no_cache, build_ffn, embd_scale, ffn_other, ffn_relu, ffn_seq, norm_layer, rope.
   Source features with no node in the spec graph: attention with no KV cache; an activation other than SiLU, GELU, ReLU; feed-forward with no gate (LLM_FFN_SEQ); LayerNorm in the graph.
   The token list comes from a text search of the source.  No theorem
   links these definitions to the C graph builder.
*)

From Stdlib Require Import List ZArith Bool Lia.
From PTLF Require Import ptlf16 ptlf_quant ptlf_ops ptlf_graph_ffn ptlf_graph_attn ptlf_loader ptlf_model_common ptlf_model_dense.
Import ListNotations.

Open Scope Z_scope.

Definition m_modern_bert_cfg : model_cfg := mk_model_cfg ARCH_BERT false false.

Theorem m_modern_bert_flags :
  model_flags_of m_modern_bert_cfg = mk_model_flags false false false false false false false false.
Proof. reflexivity. Qed.

Definition m_modern_bert_opt : model_opt_settings := opt_settings_of false.

Theorem m_modern_bert_opt_eq :
  m_modern_bert_opt = mk_model_opt_settings 7 0 0 16 false.
Proof. reflexivity. Qed.

Definition m_modern_bert_glu : glu_kind := dense_glu_kind (model_flags_of m_modern_bert_cfg).

Theorem m_modern_bert_glu_eq : m_modern_bert_glu = GluSwi.
Proof. reflexivity. Qed.

(* The gated feed-forward of the model source. *)
Definition m_modern_bert_src_ffn : src_ffn := SrcOther.
