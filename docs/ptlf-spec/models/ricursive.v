(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* Written by gen_models.py from model_tokens.tsv.  Do not edit. *)
(*
   ricursive.v -- src/models/ricursive.cpp

   Spec classes: none.
   No block definition: the source builds no gated feed-forward.
   Source tokens: attn, attn_gate, attn_kv, attn_post_norm, embd_scale, ffn_post_norm, norm_rms, qk_norm, rope.
   Source features with no node in the spec graph: attention output gate; query and key norm.
   The token list comes from a text search of the source.  No theorem
   links these definitions to the C graph builder.
*)

From Stdlib Require Import List ZArith Bool Lia.
From PTLF Require Import ptlf16 ptlf_quant ptlf_ops ptlf_graph_ffn ptlf_graph_attn ptlf_loader ptlf_model_common ptlf_model_dense.
Import ListNotations.

Open Scope Z_scope.

Definition m_ricursive_cfg : model_cfg := mk_model_cfg ARCH_OTHER false false.

Theorem m_ricursive_flags :
  model_flags_of m_ricursive_cfg = mk_model_flags false false false false false false false false.
Proof. reflexivity. Qed.

Definition m_ricursive_opt : model_opt_settings := opt_settings_of true.

Theorem m_ricursive_opt_eq :
  m_ricursive_opt = mk_model_opt_settings 7 8 1 16 false.
Proof. reflexivity. Qed.

Definition m_ricursive_glu : glu_kind := dense_glu_kind (model_flags_of m_ricursive_cfg).

Theorem m_ricursive_glu_eq : m_ricursive_glu = GluSwi.
Proof. reflexivity. Qed.

(* The gated feed-forward of the model source. *)
Definition m_ricursive_src_ffn : src_ffn := SrcOther.
