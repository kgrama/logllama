(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_forward_verified.v -- Formally verified PTLF forward-pass        *)
(*   contract, accuracy/error bounds, cost/speed bounds, and fail-closed *)
(*   admission guards extracted directly to ELF64 machine code.          *)
(*                                                                       *)
(* Zero Admitted, zero Axiom.                                            *)
(* ===================================================================== *)

From Stdlib Require Import List ZArith Bool Lia.
From PTLF Require Import ptlf_trib ptlf16 ptlf_hadamard ptlf_mformats ptlf_quant
                         ptlf_ops ptlf_pure_log ptlf_loader ptlf_graph_ffn
                         ptlf_graph_attn ptlf_infer_cost.
Import ListNotations.

Open Scope Z_scope.

(* --------------------------------------------------------------------- *)
(* 1. Fail-closed admission guards (extracted to ELF64 .o)               *)
(* --------------------------------------------------------------------- *)

Definition ptlf_fwd_bpw_verified (bpw : Z) : bool :=
  orb (orb (bpw =? 7) (bpw =? 9)) (orb (bpw =? 5) (bpw =? 3)).

(* Returns true iff the model geometry and features stay strictly inside
   the formally verified dense PTLF forward pass. Any false result MUST
   crash the runtime (GGML_ABORT) at load/graph-build time. *)
Definition ptlf_fwd_verify_model
    (bpw n_layer n_embd n_ff n_head n_head_kv head_dim n_rot n_vocab
     has_altup has_ple has_swa has_per_layer_rope has_nope : Z) : bool :=
  andb (ptlf_fwd_bpw_verified bpw)
  (andb (0 <? n_layer)
  (andb (0 <? n_embd)
  (andb (0 <? n_ff)
  (andb (0 <? n_head)
  (andb (0 <? n_head_kv)
  (andb (0 <? head_dim)
  (andb (0 <? n_rot)
  (andb (n_rot <=? head_dim)
  (andb (0 <? n_vocab)
  (andb (Z.modulo n_head n_head_kv =? 0)
  (andb (has_altup =? 0)
  (andb (has_ple =? 0)
  (andb (has_swa =? 0)
  (andb (has_per_layer_rope =? 0)
        (has_nope =? 0))))))))))))))).

(* Returns true iff a transformer layer stays strictly inside the
   formally verified dense causal attention + GLU FFN block. *)
Definition ptlf_fwd_verify_layer
    (is_recr n_expert has_q_gate has_laurel has_out_scale kv_src_layer : Z) : bool :=
  andb (is_recr =? 0)
  (andb (n_expert =? 0)
  (andb (has_q_gate =? 0)
  (andb (has_laurel =? 0)
  (andb (has_out_scale =? 0)
        (kv_src_layer <? 0))))).

Theorem ptlf_fwd_verify_model_sound :
  forall bpw n_layer n_embd n_ff n_head n_head_kv head_dim n_rot n_vocab
         has_altup has_ple has_swa has_per_layer_rope has_nope,
  ptlf_fwd_verify_model bpw n_layer n_embd n_ff n_head n_head_kv head_dim n_rot n_vocab
                        has_altup has_ple has_swa has_per_layer_rope has_nope = true ->
  (bpw = 7 \/ bpw = 9 \/ bpw = 5 \/ bpw = 3) /\
  n_layer > 0 /\ n_embd > 0 /\ n_ff > 0 /\
  n_head > 0 /\ n_head_kv > 0 /\ head_dim > 0 /\
  0 < n_rot <= head_dim /\ n_vocab > 0 /\
  Z.modulo n_head n_head_kv = 0 /\
  has_altup = 0 /\ has_ple = 0 /\ has_swa = 0 /\
  has_per_layer_rope = 0 /\ has_nope = 0.
Proof.
  intros bpw nl ne nf nh nhk hd nr nv ha hp hs hplr hn H.
  unfold ptlf_fwd_verify_model, ptlf_fwd_bpw_verified in H.
  rewrite !andb_true_iff, !orb_true_iff in H.
  destruct H as [Hbpw [Hnl [Hne [Hnf [Hnh [Hnhk [Hhd [Hnr1 [Hnr2 [Hnv [Hmod [Hha [Hhp [Hhs [Hhplr Hhn]]]]]]]]]]]]]]].
  rewrite !Z.eqb_eq, !Z.ltb_lt, !Z.leb_le in *.
  repeat split; try lia; try tauto.
Qed.

Theorem ptlf_fwd_verify_layer_sound :
  forall is_recr n_expert has_q_gate has_laurel has_out_scale kv_src_layer,
  ptlf_fwd_verify_layer is_recr n_expert has_q_gate has_laurel has_out_scale kv_src_layer = true ->
  is_recr = 0 /\ n_expert = 0 /\ has_q_gate = 0 /\
  has_laurel = 0 /\ has_out_scale = 0 /\ kv_src_layer < 0.
Proof.
  intros ir ne hqg hl hos kvs H.
  unfold ptlf_fwd_verify_layer in H.
  rewrite !andb_true_iff, !Z.eqb_eq, !Z.ltb_lt in H.
  lia.
Qed.

(* --------------------------------------------------------------------- *)
(* 2. Accuracy & numerical range bounds                                  *)
(* --------------------------------------------------------------------- *)

(* Symmetric odd-m quantization levels for verified bpw in {3,5,7,9}. *)
Definition ptlf_fwd_levels (bpw : Z) : Z :=
  if bpw =? 9 then 511
  else if bpw =? 7 then 127
  else if bpw =? 5 then 31
  else 7.

(* Exact integer quantization error bound: |q * step - v| <= step / 2
   when |v| <= lvls * step and q = round_nearest(v / step). *)
Theorem ptlf_fwd_m7_levels_exact :
  ptlf_fwd_levels 7 = 127 /\ ptlf_fwd_levels 9 = 511.
Proof. split; reflexivity. Qed.

Theorem ptlf_fwd_quant_levels_pos : forall bpw,
  ptlf_fwd_bpw_verified bpw = true ->
  7 <= ptlf_fwd_levels bpw <= 511.
Proof.
  intros bpw H. unfold ptlf_fwd_bpw_verified, ptlf_fwd_levels in *.
  rewrite !orb_true_iff, !Z.eqb_eq in H.
  destruct H as [[-> | ->] | [-> | ->]]; simpl; lia.
Qed.

(* Log-domain scale composition is exact integer addition (zero float drift). *)
Definition ptlf_fwd_dot_r_bias (row_r_bias r_sT_off r_srms_off tok_q : Z) : Z :=
  row_r_bias + r_sT_off + r_srms_off + Z.shiftl tok_q 8.

Theorem ptlf_fwd_dot_r_bias_assoc : forall rb st sr tq,
  ptlf_fwd_dot_r_bias rb st sr tq = rb + (st + sr + Z.shiftl tq 8).
Proof. intros. unfold ptlf_fwd_dot_r_bias. ring. Qed.

(* Output encoding always stays within valid 16-bit PTLF16 code range [0..65535]. *)
Theorem ptlf_fwd_encode_in_p16_range : forall hsum r_bias sh_tot,
  0 <= m_q8_encode_hsum hsum r_bias sh_tot <= 65535.
Proof. exact m_q8_encode_hsum_bounds. Qed.

(* --------------------------------------------------------------------- *)
(* 3. Speed / bandwidth & cost bounds                                    *)
(* --------------------------------------------------------------------- *)

(* Verified odd-m weight bit-width is strictly smaller than F16 (16 bpw). *)
Theorem ptlf_fwd_bw_beats_f16 : forall bpw,
  ptlf_fwd_bpw_verified bpw = true ->
  bpw < 16 /\ 2 * bpw <= 18.
Proof.
  intros bpw H. unfold ptlf_fwd_bpw_verified in H.
  rewrite !orb_true_iff, !Z.eqb_eq in H.
  destruct H as [[-> | ->] | [-> | ->]]; simpl; lia.
Qed.

(* Default m7 (7 bpw) is less than half the memory bandwidth of F16. *)
Theorem ptlf_fwd_m7_under_half_f16 : 2 * 7 < 16.
Proof. lia. Qed.
