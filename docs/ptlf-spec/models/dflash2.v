(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* Written by gen_models.py from model_tokens.tsv.  Do not edit. *)
(*
   dflash2.v -- src/models/dflash2.cpp

   Spec classes: none.
   No block definition: the source builds no attention graph of its own.
   Source tokens: softcap.
   Source features with no node in the spec graph: none found.
   The token list comes from a text search of the source.  No theorem
   links these definitions to the C graph builder.
*)

From Stdlib Require Import List ZArith Bool Lia.
From PTLF Require Import ptlf16 ptlf_quant ptlf_ops ptlf_graph_ffn ptlf_graph_attn ptlf_loader ptlf_model_common ptlf_model_dense ptlf_model_sandwich.
Import ListNotations.

Open Scope Z_scope.

Definition m_dflash2_cfg : model_cfg := mk_model_cfg ARCH_OTHER false false.

Theorem m_dflash2_flags :
  model_flags_of m_dflash2_cfg = mk_model_flags false false false false false false false false.
Proof. reflexivity. Qed.

Definition m_dflash2_opt : model_opt_settings := opt_settings_of true.

Theorem m_dflash2_opt_eq :
  m_dflash2_opt = mk_model_opt_settings 7 8 1 16 false.
Proof. reflexivity. Qed.

Definition m_dflash2_glu : glu_kind := dense_glu_kind (model_flags_of m_dflash2_cfg).

Theorem m_dflash2_glu_eq : m_dflash2_glu = GluSwi.
Proof. reflexivity. Qed.

(* The gated feed-forward of the model source. *)
Definition m_dflash2_src_ffn : src_ffn := SrcOther.

(* The soft-cap keeps the logit count. *)
Theorem m_dflash2_softcap_length : forall cap logits,
  length (softcap_logits cap logits) = length logits.
Proof. exact softcap_logits_length. Qed.
