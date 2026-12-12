(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* Written by gen_models.py from model_tokens.tsv.  Do not edit. *)
(*
   llada_moe.v -- src/models/llada-moe.cpp

   Spec classes: none.
   No block definition: the source builds attention with no KV cache.
   Source tokens: attn, attn_no_cache, embd_scale, ffn_silu, moe, norm_rms, qk_norm, rope.
   Source features with no node in the spec graph: attention with no KV cache; query and key norm.
   The token list comes from a text search of the source.  No theorem
   links these definitions to the C graph builder.
*)

From Stdlib Require Import List ZArith Bool Lia.
From PTLF Require Import ptlf16 ptlf_quant ptlf_ops ptlf_graph_ffn ptlf_graph_attn ptlf_loader ptlf_model_common ptlf_model_dense.
Import ListNotations.

Open Scope Z_scope.

Definition m_llada_moe_cfg : model_cfg := mk_model_cfg ARCH_OTHER false false.

Theorem m_llada_moe_flags :
  model_flags_of m_llada_moe_cfg = mk_model_flags false false false false false false false false.
Proof. reflexivity. Qed.

Definition m_llada_moe_opt : model_opt_settings := opt_settings_of true.

Theorem m_llada_moe_opt_eq :
  m_llada_moe_opt = mk_model_opt_settings 7 8 1 16 false.
Proof. reflexivity. Qed.

Definition m_llada_moe_glu : glu_kind := dense_glu_kind (model_flags_of m_llada_moe_cfg).

Theorem m_llada_moe_glu_eq : m_llada_moe_glu = GluSwi.
Proof. reflexivity. Qed.

(* The gated feed-forward of the model source. *)
Definition m_llada_moe_src_ffn : src_ffn := SrcSwiGLU.
