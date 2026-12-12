(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* Written by gen_models.py from model_tokens.tsv.  Do not edit. *)
(*
   arwkv7.v -- src/models/arwkv7.cpp

   Spec classes: none.
   No block definition: RWKV layers have no node in this spec.
   Source tokens: base_rwkv7, build_ffn, ffn_par, ffn_silu, norm_rms, time_mix.
   Source features with no node in the spec graph: RWKV time mix.
   The token list comes from a text search of the source.  No theorem
   links these definitions to the C graph builder.
*)

From Stdlib Require Import List ZArith Bool Lia.
From PTLF Require Import ptlf16 ptlf_quant ptlf_ops ptlf_graph_ffn ptlf_graph_attn ptlf_loader ptlf_model_common ptlf_model_dense.
Import ListNotations.

Open Scope Z_scope.

Definition m_arwkv7_cfg : model_cfg := mk_model_cfg ARCH_SSM_RWKV false false.

Theorem m_arwkv7_flags :
  model_flags_of m_arwkv7_cfg = mk_model_flags false false false false false false false false.
Proof. reflexivity. Qed.

Definition m_arwkv7_opt : model_opt_settings := opt_settings_of true.

Theorem m_arwkv7_opt_eq :
  m_arwkv7_opt = mk_model_opt_settings 7 8 1 16 false.
Proof. reflexivity. Qed.

Definition m_arwkv7_glu : glu_kind := dense_glu_kind (model_flags_of m_arwkv7_cfg).

Theorem m_arwkv7_glu_eq : m_arwkv7_glu = GluSwi.
Proof. reflexivity. Qed.

(* The gated feed-forward of the model source. *)
Definition m_arwkv7_src_ffn : src_ffn := SrcSwiGLU.
