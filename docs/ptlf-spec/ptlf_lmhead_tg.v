(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_lmhead_tg.v -- Two-stage TG LM head (m3 GEMV + n=8 m9 GEMM)      *)
(*                     with Radix KV prefix verification and rollback.   *)
(* ===================================================================== *)

From Stdlib Require Import List ZArith Bool Lia.
From PTLF Require Import ptlf_trib ptlf16 ptlf_mformats ptlf_quant ptlf_ops
                         ptlf_graph_ffn ptlf_graph_attn ptlf_radix_kv
                         ptlf_loader ptlf_pure_log ptlf_simd_isa.
Import ListNotations.

Open Scope Z_scope.

Definition ptlf_tg_enable_m3_stage : bool := false.
Definition ptlf_tg_batch_size      : Z := 8.
Definition ptlf_lmhead_draft_bpw   : Z := 3.
Definition ptlf_lmhead_verify_bpw  : Z := 9.

(* Select active LM head odd m-format for current decode step:
   - Batched evaluation (n_out >= 8): m9 GEMM directly
   - TG steps 0..6 (buf_count + n_out < 8): m3 GEMV initial output
   - TG step 7 (buf_count + n_out >= 8): m9 GEMM over accumulated n=8 batch *)
Definition tg_lmhead_select_bpw (n_out buf_count : Z) : Z :=
  if 8 <=? n_out then ptlf_lmhead_verify_bpw
  else if buf_count + n_out <? ptlf_tg_batch_size then ptlf_lmhead_draft_bpw
  else ptlf_lmhead_verify_bpw.

Definition tg_lmhead_should_verify (n_out buf_count : Z) : bool :=
  (n_out <? ptlf_tg_batch_size) && (ptlf_tg_batch_size <=? buf_count + n_out).

Definition tg_lmhead_next_count (n_out buf_count : Z) : Z :=
  if ptlf_tg_batch_size <=? n_out then 0
  else if ptlf_tg_batch_size <=? buf_count + n_out then 0
  else buf_count + n_out.

Definition tg_lmhead_rollback_pos (base_pos n_accepted : Z) : Z :=
  base_pos + n_accepted + 1.

Definition tg_radix_clamp_len (pos cur_len : Z) : Z :=
  if (0 <=? pos) && (pos <=? cur_len) then pos else cur_len.

Definition tg_effective_pos (raw_pos pos_delta : Z) : Z :=
  if raw_pos <=? 0 then 0 else Z.max 0 (raw_pos - pos_delta).

Definition tg_update_pos_delta (raw_pos expected_rb_pos cur_delta : Z) : Z :=
  if raw_pos <=? 0 then 0
  else if expected_rb_pos <? 0 then cur_delta
  else Z.max 0 (raw_pos - expected_rb_pos).

Definition p16_gt_signed_z (a b : Z) : bool :=
  negb (p16_le_signed a b).

(* Pure-PTLF16 argmax over a logit vector (index of strict first maximum) *)
Fixpoint p16_argmax_loop (vs : list Z) (idx best_idx best_val : Z) : Z :=
  match vs with
  | [] => best_idx
  | v :: rest =>
      if p16_gt_signed_z v best_val
      then p16_argmax_loop rest (idx + 1) idx v
      else p16_argmax_loop rest (idx + 1) best_idx best_val
  end.

Definition p16_argmax_vec (vs : list Z) : Z :=
  match vs with
  | [] => 0
  | v0 :: rest => p16_argmax_loop rest 1 0 v0
  end.

(* Radix KV sequence rollback to causal prefix of length n_keep *)
Definition radix_kv_rollback (n_keep : nat) (kv_seq : kv_head) : kv_head :=
  firstn n_keep kv_seq.

(* 8-token LM head weight traffic (bytes) per 32-col block row:
   m9 block = 44B (uint32[11], R=1023), m3 block = 16B (uint32[4], R=15) *)
Definition cost_lmhead_8tok_direct_m9_bytes (n_vocab nb_embd : Z) : Z :=
  8 * n_vocab * nb_embd * 44.

Definition cost_lmhead_8tok_staged_m3_m9_bytes (n_vocab nb_embd : Z) : Z :=
  7 * n_vocab * nb_embd * 16 + n_vocab * nb_embd * 44.

(* --------------------------------------------------------------------- *)
(* Formal Proofs (zero Admitted)                                         *)
(* --------------------------------------------------------------------- *)

Theorem tg_lmhead_draft_uses_m3 : forall buf_count,
  0 <= buf_count < 7 ->
  tg_lmhead_select_bpw 1 buf_count = 3 /\
  tg_lmhead_should_verify 1 buf_count = false /\
  tg_lmhead_next_count 1 buf_count = buf_count + 1.
Proof.
  intros buf_count Hc.
  unfold tg_lmhead_select_bpw, tg_lmhead_should_verify, tg_lmhead_next_count,
         ptlf_tg_batch_size, ptlf_lmhead_draft_bpw, ptlf_lmhead_verify_bpw.
  destruct (8 <=? 1) eqn:E1; [ apply Z.leb_le in E1; lia |].
  destruct (buf_count + 1 <? 8) eqn:E2; [| apply Z.ltb_ge in E2; lia ].
  destruct (8 <=? buf_count + 1) eqn:E3; [ apply Z.leb_le in E3; lia |].
  simpl. repeat split; reflexivity.
Qed.

Theorem tg_lmhead_step8_uses_m9_gemm :
  tg_lmhead_select_bpw 1 7 = 9 /\
  tg_lmhead_should_verify 1 7 = true /\
  tg_lmhead_next_count 1 7 = 0.
Proof.
  vm_compute. repeat split; reflexivity.
Qed.

Theorem tg_lmhead_batch_ge8_uses_m9_gemm : forall n_out buf_count,
  8 <= n_out ->
  tg_lmhead_select_bpw n_out buf_count = 9 /\
  tg_lmhead_should_verify n_out buf_count = false /\
  tg_lmhead_next_count n_out buf_count = 0.
Proof.
  intros n_out buf_count Hn.
  unfold tg_lmhead_select_bpw, tg_lmhead_should_verify, tg_lmhead_next_count,
         ptlf_tg_batch_size, ptlf_lmhead_verify_bpw.
  destruct (8 <=? n_out) eqn:E1; [| apply Z.leb_gt in E1; lia ].
  destruct (n_out <? 8) eqn:E2; [ apply Z.ltb_lt in E2; lia |].
  simpl. repeat split; reflexivity.
Qed.

Theorem tg_radix_clamp_len_bounds : forall pos cur_len,
  0 <= cur_len ->
  0 <= tg_radix_clamp_len pos cur_len <= cur_len.
Proof.
  intros pos cur_len Hcur. unfold tg_radix_clamp_len.
  destruct (Z.leb_spec 0 pos); destruct (Z.leb_spec pos cur_len); simpl; lia.
Qed.

Theorem tg_effective_pos_after_rollback : forall raw_pos rb_pos cur_delta,
  0 < raw_pos -> 0 <= rb_pos <= raw_pos ->
  let d' := tg_update_pos_delta raw_pos rb_pos cur_delta in
  tg_effective_pos raw_pos d' = rb_pos.
Proof.
  intros raw_pos rb_pos cur_delta Hraw Hrb d'.
  unfold d', tg_update_pos_delta, tg_effective_pos.
  destruct (Z.leb_spec raw_pos 0); [lia|].
  destruct (Z.ltb_spec rb_pos 0); [lia|].
  lia.
Qed.

Theorem radix_kv_rollback_exact_prefix :
  forall (base spec_kvs : kv_head) (draft_toks m9_toks : list Z),
  let n_acc := length (prefix_match draft_toks m9_toks) in
  (n_acc < length spec_kvs)%nat ->
  radix_kv_rollback (length base + S n_acc) (base ++ spec_kvs) =
  base ++ firstn (S n_acc) spec_kvs.
Proof.
  intros base spec_kvs draft_toks m9_toks n_acc Hlt.
  unfold radix_kv_rollback.
  rewrite firstn_app.
  replace (length base + S n_acc - length base)%nat with (S n_acc) by lia.
  rewrite firstn_all2 by lia.
  reflexivity.
Qed.

Theorem tg_m3_m9_accepted_tokens_agree :
  forall (draft_toks m9_toks : list Z),
  let n_acc := length (prefix_match draft_toks m9_toks) in
  firstn n_acc draft_toks = firstn n_acc m9_toks.
Proof.
  intros draft_toks m9_toks n_acc. unfold n_acc.
  rewrite <- prefix_match_soundness.
  rewrite <- prefix_match_soundness_r.
  reflexivity.
Qed.

(* 2.256x LM head weight byte reduction (156 vs 352 bytes per row-block over 8 tokens) *)
Theorem lmhead_staged_m3_m9_saves_bandwidth : forall n_vocab nb_embd,
  0 < n_vocab -> 0 < nb_embd ->
  9 * cost_lmhead_8tok_staged_m3_m9_bytes n_vocab nb_embd <
  4 * cost_lmhead_8tok_direct_m9_bytes n_vocab nb_embd.
Proof.
  intros n_vocab nb_embd Hv Hb.
  unfold cost_lmhead_8tok_staged_m3_m9_bytes, cost_lmhead_8tok_direct_m9_bytes.
  assert (HP : 0 < n_vocab * nb_embd) by nia.
  replace (7 * n_vocab * nb_embd * 16 + n_vocab * nb_embd * 44) with (156 * (n_vocab * nb_embd)) by ring.
  replace (8 * n_vocab * nb_embd * 44) with (352 * (n_vocab * nb_embd)) by ring.
  lia.
Qed.
