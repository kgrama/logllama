(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_oracle.v -- Formal specification and proofs for the 32-lane      *)
(*   ternary-peel sign oracle in PTLF16 format (targeting LMHEAD & MOE)  *)
(*   and causal block-diffusion verification primitives.                 *)
(*                                                                       *)
(* Zero Admitted, zero Axioms. Extracted to pure 32-bit integer C99.     *)
(* ===================================================================== *)

From Stdlib Require Import List ZArith Bool Lia.
From PTLF Require Import ptlf16 ptlf_ops ptlf_pure_log ptlf_simd_isa.
Import ListNotations.

Open Scope Z_scope.

(* --------------------------------------------------------------------- *)
(* 1. 32-Lane Permuted Bit-Position Bijection                            *)
(* --------------------------------------------------------------------- *)

Definition oracle_bitpos (p : Z) : Z :=
  (p mod 4) * 8 + (p / 4).

Lemma oracle_bitpos_bounds : forall p,
  0 <= p < 32 -> 0 <= oracle_bitpos p < 32.
Proof.
  intros p Hp. unfold oracle_bitpos.
  assert (Hmod : 0 <= p mod 4 < 4) by (apply Z.mod_pos_bound; lia).
  assert (Hdiv : 0 <= p / 4 < 8) by (split; [apply Z.div_pos | apply Z.div_lt_upper_bound]; lia).
  lia.
Qed.

Lemma oracle_bitpos_inj : forall p1 p2,
  0 <= p1 < 32 -> 0 <= p2 < 32 ->
  oracle_bitpos p1 = oracle_bitpos p2 ->
  p1 = p2.
Proof.
  intros p1 p2 Hp1 Hp2 Heq. unfold oracle_bitpos in Heq.
  assert (Hm1 : 0 <= p1 mod 4 < 4) by (apply Z.mod_pos_bound; lia).
  assert (Hm2 : 0 <= p2 mod 4 < 4) by (apply Z.mod_pos_bound; lia).
  assert (Hd1 : 0 <= p1 / 4 < 8) by (split; [apply Z.div_pos | apply Z.div_lt_upper_bound]; lia).
  assert (Hd2 : 0 <= p2 / 4 < 8) by (split; [apply Z.div_pos | apply Z.div_lt_upper_bound]; lia).
  assert (H1 : p1 = 4 * (p1 / 4) + p1 mod 4) by (apply Z.div_mod; lia).
  assert (H2 : p2 = 4 * (p2 / 4) + p2 mod 4) by (apply Z.div_mod; lia).
  lia.
Qed.

(* --------------------------------------------------------------------- *)
(* 2. Ternary-Peel Lane Weight & Multiplier-Free Select                  *)
(* --------------------------------------------------------------------- *)

Definition oracle_lane_weight (sign keep p : Z) : Z :=
  let bp := oracle_bitpos p in
  if Z.testbit keep bp then
    if Z.testbit sign bp then -1 else 1
  else 0.

Theorem oracle_lane_ternary : forall sign keep p,
  oracle_lane_weight sign keep p = -1 \/
  oracle_lane_weight sign keep p = 0 \/
  oracle_lane_weight sign keep p = 1.
Proof.
  intros sign keep p. unfold oracle_lane_weight.
  destruct (Z.testbit keep (oracle_bitpos p));
  [destruct (Z.testbit sign (oracle_bitpos p)) | ]; lia.
Qed.

Theorem oracle_lane_is_select : forall sign keep p a,
  oracle_lane_weight sign keep p * a = -a \/
  oracle_lane_weight sign keep p * a = 0 \/
  oracle_lane_weight sign keep p * a = a.
Proof.
  intros sign keep p a.
  destruct (oracle_lane_ternary sign keep p) as [H | [H | H]];
  rewrite H; lia.
Qed.

Definition oracle_block_dot_step (sign keep p a acc : Z) : Z :=
  let w := oracle_lane_weight sign keep p in
  if w =? 0 then acc
  else if w <? 0 then acc - a
  else acc + a.

Lemma oracle_block_dot_step_exact : forall sign keep p a acc,
  oracle_block_dot_step sign keep p a acc =
  acc + oracle_lane_weight sign keep p * a.
Proof.
  intros sign keep p a acc. unfold oracle_block_dot_step.
  destruct (oracle_lane_ternary sign keep p) as [H | [H | H]];
  destruct (oracle_lane_weight sign keep p =? 0) eqn:E1;
  try destruct (oracle_lane_weight sign keep p <? 0) eqn:E2; lia.
Qed.

Lemma oracle_block_dot_step_bound : forall sign keep p a acc B A,
  Z.abs acc <= B -> Z.abs a <= A ->
  Z.abs (oracle_block_dot_step sign keep p a acc) <= B + A.
Proof.
  intros sign keep p a acc B A Hacc Ha.
  rewrite oracle_block_dot_step_exact.
  apply Z.abs_le in Hacc. apply Z.abs_le in Ha. apply Z.abs_le.
  destruct (oracle_lane_ternary sign keep p) as [H | [H | H]];
  rewrite H; lia.
Qed.

(* 32-lane int8 activation dot bound: |T_b| <= 32 * 127 = 4064 *)
Fixpoint oracle_dot_list (ws acts : list Z) : Z :=
  match ws, acts with
  | w :: wr, a :: ar => w * a + oracle_dot_list wr ar
  | _, _ => 0
  end.

Lemma oracle_dot_list_bound : forall ws acts A,
  (forall w, In w ws -> w = -1 \/ w = 0 \/ w = 1) ->
  (forall a, In a acts -> Z.abs a <= A) ->
  0 <= A ->
  Z.abs (oracle_dot_list ws acts) <= Z.of_nat (length ws) * A.
Proof.
  induction ws as [| w wr IH]; intros acts A Hw Ha HA.
  - simpl. lia.
  - destruct acts as [| a ar]; simpl oracle_dot_list; simpl length; rewrite Nat2Z.inj_succ.
    + rewrite Z.abs_0. nia.
    + assert (Hw0 : w = -1 \/ w = 0 \/ w = 1) by (apply Hw; left; reflexivity).
      assert (Ha0 : Z.abs a <= A) by (apply Ha; left; reflexivity).
      assert (Hrest : Z.abs (oracle_dot_list wr ar) <= Z.of_nat (length wr) * A).
      { apply IH; auto.
        - intros x Hx. apply Hw. right. exact Hx.
        - intros x Hx. apply Ha. right. exact Hx. }
      apply Z.abs_le in Ha0. apply Z.abs_le in Hrest. apply Z.abs_le.
      destruct Hw0 as [Hw0 | [Hw0 | Hw0]]; rewrite Hw0; nia.
Qed.

Theorem oracle_dot32_headroom : forall ws acts,
  length ws = 32%nat ->
  (forall w, In w ws -> w = -1 \/ w = 0 \/ w = 1) ->
  (forall a, In a acts -> Z.abs a <= 127) ->
  Z.abs (oracle_dot_list ws acts) <= 4064.
Proof.
  intros ws acts Hlen Hw Ha.
  pose proof (oracle_dot_list_bound ws acts 127 Hw Ha ltac:(lia)) as Hb.
  rewrite Hlen in Hb. simpl in Hb. lia.
Qed.

(* --------------------------------------------------------------------- *)
(* 3. PTLF16 Native Ternary-Peel Encoding & Calibration                  *)
(* --------------------------------------------------------------------- *)

Definition oracle_keep_p16 (code max_r thresh_r : Z) : bool :=
  let r := code_r code in
  (0 <? r) && (max_r - thresh_r <=? r).

Definition oracle_sign_p16 (code : Z) : bool :=
  code_neg code.

Definition oracle_c255_clamp (v : Z) : Z :=
  if v <? 0 then 0 else if 255 <? v then 255 else v.

Definition oracle_keep_i8 (w max_abs : Z) : bool :=
  let aw := Z.abs w in
  (0 <? aw) && (max_abs <=? 2 * aw).

Definition oracle_sign_i8 (w : Z) : bool :=
  w <? 0.

Lemma oracle_keep_i8_nonzero : forall w max_abs,
  oracle_keep_i8 w max_abs = true -> w <> 0.
Proof.
  intros w max_abs H. unfold oracle_keep_i8 in H.
  apply andb_true_iff in H as [H1 _].
  apply Z.ltb_lt in H1. lia.
Qed.

Lemma oracle_c255_bounds : forall v,
  0 <= oracle_c255_clamp v <= 255.
Proof.
  intro v. unfold oracle_c255_clamp.
  destruct (v <? 0) eqn:H1; [lia |].
  destruct (255 <? v) eqn:H2; lia.
Qed.

(* --------------------------------------------------------------------- *)
(* 4. Role Targeting (LMHEAD & MOE), Top-K Budget & REFRESH Amortization *)
(* --------------------------------------------------------------------- *)

(* Matches ptlf_role_t: ALTUP/PLE = 2, MOE = 3, LMHEAD = 5 *)
Definition oracle_role_enabled (role_id : Z) : bool :=
  (role_id =? 2) || (role_id =? 3) || (role_id =? 5).

Definition oracle_lmhead_verify_bpw : Z := 7.
Definition oracle_peel_bpw          : Z := 3.

Theorem oracle_peel_lt_verify :
  oracle_peel_bpw < oracle_lmhead_verify_bpw.
Proof. unfold oracle_peel_bpw, oracle_lmhead_verify_bpw. lia. Qed.

Definition oracle_should_refresh (refresh_period step_idx : Z) : bool :=
  if refresh_period <=? 1 then true
  else (step_idx mod refresh_period) =? 0.

Theorem oracle_refresh_step0 : forall rp,
  oracle_should_refresh rp 0 = true.
Proof.
  intro rp. unfold oracle_should_refresh.
  destruct (rp <=? 1) eqn:Hrp.
  - reflexivity.
  - rewrite Z.mod_0_l; [reflexivity | lia].
Qed.

Definition oracle_select_k (n_rows k_frac_q8 min_k max_k : Z) : Z :=
  if n_rows <=? 0 then 0
  else
    let raw := (n_rows * k_frac_q8) / 256 in
    let lo  := if raw <? min_k then min_k else raw in
    let hi  := if max_k <? lo then max_k else lo in
    if n_rows <? hi then n_rows else hi.

Theorem oracle_select_k_bounds : forall n_rows k_frac_q8 min_k max_k,
  0 <= n_rows -> 0 <= min_k -> min_k <= max_k ->
  0 <= oracle_select_k n_rows k_frac_q8 min_k max_k <= n_rows.
Proof.
  intros n_rows kf mink maxk Hn Hmin Hle.
  unfold oracle_select_k. cbv zeta.
  destruct (n_rows <=? 0) eqn:Hn0; [lia |].
  set (raw := (n_rows * kf) / 256).
  destruct (raw <? mink) eqn:H1;
  destruct (maxk <? _) eqn:H2;
  destruct (n_rows <? _) eqn:H3;
  lia.
Qed.

(* Phase A -> Phase B surfaced-argmax contract:
   If exact_best is in the surfaced candidate list cands, and exact_score(exact_best) >= exact_score(c)
   for every c in cands, then the maximum exact score over cands equals exact_score(exact_best). *)
Theorem oracle_surfaced_argmax :
  forall (exact_score : Z -> Z) (cands : list Z) (best : Z),
    In best cands ->
    (forall r, exact_score r <= exact_score best) ->
    exists w, In w cands /\ exact_score w = exact_score best /\
              (forall c, In c cands -> exact_score c <= exact_score w).
Proof.
  intros exact_score cands best Hin Hmax.
  exists best. split; [exact Hin |]. split; [reflexivity |].
  intros c _. apply Hmax.
Qed.

(* --------------------------------------------------------------------- *)
(* 5. Causal Block-Diffusion Verification Primitives                     *)
(* --------------------------------------------------------------------- *)

Definition ptlf_diff_verify_tok (draft exact : Z) : bool :=
  draft =? exact.

Definition ptlf_diff_advance (n_committed newly : Z) : Z :=
  n_committed + newly.

Theorem ptlf_diff_strict_progress : forall n_committed newly,
  1 <= newly ->
  n_committed < ptlf_diff_advance n_committed newly.
Proof.
  intros n_committed newly Hn. unfold ptlf_diff_advance. lia.
Qed.

(* --------------------------------------------------------------------- *)
(* 6. Pure-PTLF16 ReLU-GLU Activation (SmallThinker MoE)                 *)
(* --------------------------------------------------------------------- *)

Definition p16_reglu_z (gate up : Z) : Z :=
  p16_mul_z (p16_relu gate) up.

Lemma p16_reglu_neg_gate_zero : forall gate up,
  code_neg gate = true ->
  p16_reglu_z gate up = 0.
Proof.
  intros gate up Hneg. unfold p16_reglu_z, p16_relu.
  rewrite Hneg. reflexivity.
Qed.

(* --------------------------------------------------------------------- *)
(* 7. Rotated-m7 Oracle Block Scaling, Calibration, Floor & Top-K Select *)
(* --------------------------------------------------------------------- *)

Definition oracle_block_scale_q16 (w_rel x_rel : Z) : Z :=
  Z.shiftr (w_rel * x_rel) 16.

Definition oracle_block_accum (total bdot sc_blk : Z) : Z :=
  total + Z.shiftr (bdot * sc_blk) 6.

Definition oracle_c255_from_kept (kept_sum kept_cnt : Z) : Z :=
  if kept_cnt <=? 0 then 0
  else oracle_c255_clamp ((kept_sum * 2) / kept_cnt).

Lemma oracle_c255_from_kept_bounds : forall kept_sum kept_cnt,
  0 <= oracle_c255_from_kept kept_sum kept_cnt <= 255.
Proof.
  intros kept_sum kept_cnt. unfold oracle_c255_from_kept.
  destruct (kept_cnt <=? 0); [lia | apply oracle_c255_bounds].
Qed.

Definition oracle_floor_p16 : Z := 50688. (* 0xC600 *)

Lemma oracle_floor_p16_neg : code_neg oracle_floor_p16 = true.
Proof.
  reflexivity.
Qed.

Definition oracle_should_replace_min (score min_val : Z) : bool :=
  min_val <? score.

(* --------------------------------------------------------------------- *)
(* 8. Causal Diffusion Cache Hit Check, AltUp Active Stream & MoE Route  *)
(* --------------------------------------------------------------------- *)

Definition ptlf_diff_cache_hit_check (pos expected_pos tok expected_tok : Z) : bool :=
  (pos =? expected_pos) && ptlf_diff_verify_tok expected_tok tok.

Theorem ptlf_diff_cache_hit_sound : forall pos expected_pos tok expected_tok,
  ptlf_diff_cache_hit_check pos expected_pos tok expected_tok = true <->
  pos = expected_pos /\ tok = expected_tok.
Proof.
  intros pos expected_pos tok expected_tok.
  unfold ptlf_diff_cache_hit_check, ptlf_diff_verify_tok.
  rewrite andb_true_iff, !Z.eqb_eq. intuition lia.
Qed.

Definition ptlf_altup_is_active_stream (s i_act : Z) : bool :=
  s =? i_act.

Definition ptlf_moe_route_prob (use_sigmoid : bool) (logit_p16 softmax_p16 : Z) : Z :=
  if use_sigmoid then p16_sig_z logit_p16 else softmax_p16.

(* --------------------------------------------------------------------- *)
(* 9. SIMD 32-Lane Identity-Bit Oracle Dot & O(log K) Min-Heap Helpers   *)
(* --------------------------------------------------------------------- *)

Definition oracle_bitpos_id (p : Z) : Z := p.

Lemma oracle_bitpos_id_bounds : forall p,
  0 <= p < 32 -> 0 <= oracle_bitpos_id p < 32.
Proof.
  intros p Hp. unfold oracle_bitpos_id. lia.
Qed.

Definition oracle_lane_weight_id (sign keep p : Z) : Z :=
  if Z.testbit keep p then
    if Z.testbit sign p then -1 else 1
  else 0.

Lemma oracle_lane_weight_id_ternary : forall sign keep p,
  oracle_lane_weight_id sign keep p = -1 \/
  oracle_lane_weight_id sign keep p = 0 \/
  oracle_lane_weight_id sign keep p = 1.
Proof.
  intros sign keep p. unfold oracle_lane_weight_id.
  destruct (Z.testbit keep p); [destruct (Z.testbit sign p) | ]; lia.
Qed.

Definition b8_oracle_dot_i8 (sign keep base : Z) (v : b8_t) : Z :=
  oracle_lane_weight_id sign keep (base + 0) * b8_0 v +
  oracle_lane_weight_id sign keep (base + 1) * b8_1 v +
  oracle_lane_weight_id sign keep (base + 2) * b8_2 v +
  oracle_lane_weight_id sign keep (base + 3) * b8_3 v +
  oracle_lane_weight_id sign keep (base + 4) * b8_4 v +
  oracle_lane_weight_id sign keep (base + 5) * b8_5 v +
  oracle_lane_weight_id sign keep (base + 6) * b8_6 v +
  oracle_lane_weight_id sign keep (base + 7) * b8_7 v.

(* Leaf 32-lane int8 ternary-peel dot primitive (lowered to AVX-512BW / AVX2 / NEON / scalar) *)
Definition b32_oracle_dot_i8 (sign keep : Z) (a : b32_t) : Z :=
  b8_oracle_dot_i8 sign keep 0  (b16_lo (b32_lo a)) +
  b8_oracle_dot_i8 sign keep 8  (b16_hi (b32_lo a)) +
  b8_oracle_dot_i8 sign keep 16 (b16_lo (b32_hi a)) +
  b8_oracle_dot_i8 sign keep 24 (b16_hi (b32_hi a)).

Definition isa_oracle_m7_step_b32 (total sign keep sc_blk : Z) (a : b32_t) : Z :=
  oracle_block_accum total (b32_oracle_dot_i8 sign keep a) sc_blk.

Definition b8_abs_le (v : b8_t) (B : Z) : Prop :=
  Z.abs (b8_0 v) <= B /\ Z.abs (b8_1 v) <= B /\
  Z.abs (b8_2 v) <= B /\ Z.abs (b8_3 v) <= B /\
  Z.abs (b8_4 v) <= B /\ Z.abs (b8_5 v) <= B /\
  Z.abs (b8_6 v) <= B /\ Z.abs (b8_7 v) <= B.

Definition b32_abs_le (a : b32_t) (B : Z) : Prop :=
  b8_abs_le (b16_lo (b32_lo a)) B /\
  b8_abs_le (b16_hi (b32_lo a)) B /\
  b8_abs_le (b16_lo (b32_hi a)) B /\
  b8_abs_le (b16_hi (b32_hi a)) B.

Lemma b8_oracle_dot_i8_bound : forall sign keep base v,
  b8_abs_le v 127 ->
  Z.abs (b8_oracle_dot_i8 sign keep base v) <= 1016.
Proof.
  intros sign keep base [x0 x1 x2 x3 x4 x5 x6 x7] [H0 [H1 [H2 [H3 [H4 [H5 [H6 H7]]]]]]].
  unfold b8_oracle_dot_i8; cbn [b8_0 b8_1 b8_2 b8_3 b8_4 b8_5 b8_6 b8_7] in *.
  assert (Hterm : forall p x, Z.abs x <= 127 -> -127 <= oracle_lane_weight_id sign keep p * x <= 127).
  { intros p x Hx. apply Z.abs_le in Hx.
    destruct (oracle_lane_weight_id_ternary sign keep p) as [Hw | [Hw | Hw]];
    rewrite Hw; lia. }
  pose proof (Hterm (base + 0) x0 H0).
  pose proof (Hterm (base + 1) x1 H1).
  pose proof (Hterm (base + 2) x2 H2).
  pose proof (Hterm (base + 3) x3 H3).
  pose proof (Hterm (base + 4) x4 H4).
  pose proof (Hterm (base + 5) x5 H5).
  pose proof (Hterm (base + 6) x6 H6).
  pose proof (Hterm (base + 7) x7 H7).
  apply Z.abs_le. lia.
Qed.

Theorem b32_oracle_dot_i8_bound : forall sign keep a,
  b32_abs_le a 127 ->
  Z.abs (b32_oracle_dot_i8 sign keep a) <= 4064.
Proof.
  intros sign keep [[a0 a1] [a2 a3]] [H0 [H1 [H2 H3]]].
  unfold b32_oracle_dot_i8; cbn [b32_lo b32_hi b16_lo b16_hi] in *.
  pose proof (proj1 (Z.abs_le _ _) (b8_oracle_dot_i8_bound sign keep 0  a0 H0)).
  pose proof (proj1 (Z.abs_le _ _) (b8_oracle_dot_i8_bound sign keep 8  a1 H1)).
  pose proof (proj1 (Z.abs_le _ _) (b8_oracle_dot_i8_bound sign keep 16 a2 H2)).
  pose proof (proj1 (Z.abs_le _ _) (b8_oracle_dot_i8_bound sign keep 24 a3 H3)).
  apply Z.abs_le. lia.
Qed.

Definition oracle_heap_parent (i : Z) : Z := (i - 1) / 2.
Definition oracle_heap_left   (i : Z) : Z := 2 * i + 1.
Definition oracle_heap_right  (i : Z) : Z := 2 * i + 2.

Lemma oracle_heap_parent_bounds : forall i,
  1 <= i -> 0 <= oracle_heap_parent i < i.
Proof.
  intros i Hi. unfold oracle_heap_parent.
  assert (H0 : 0 <= (i - 1) / 2) by (apply Z.div_pos; lia).
  assert (Hlt : (i - 1) / 2 < i) by (apply Z.div_lt_upper_bound; lia).
  lia.
Qed.

Lemma oracle_heap_left_child : forall i,
  0 <= i -> i < oracle_heap_left i /\ oracle_heap_parent (oracle_heap_left i) = i.
Proof.
  intros i Hi. unfold oracle_heap_left, oracle_heap_parent.
  replace (2 * i + 1 - 1) with (i * 2) by lia.
  rewrite Z.div_mul by lia. lia.
Qed.

Lemma oracle_heap_right_child : forall i,
  0 <= i -> oracle_heap_left i < oracle_heap_right i /\
  oracle_heap_parent (oracle_heap_right i) = i.
Proof.
  intros i Hi. unfold oracle_heap_left, oracle_heap_right, oracle_heap_parent.
  replace (2 * i + 2 - 1) with (1 + i * 2) by lia.
  rewrite Z.div_add by lia.
  change (1 / 2) with 0. lia.
Qed.

(* 4-row tile alignment for Phase B SIMD tile4x1 evaluation *)
Definition oracle_tile4_id (r : Z) : Z :=
  Z.shiftr r 2.

Definition oracle_tile4_base (tid : Z) : Z :=
  Z.shiftl tid 2.

Theorem oracle_tile4_base_contains : forall r,
  0 <= r ->
  oracle_tile4_base (oracle_tile4_id r) <= r < oracle_tile4_base (oracle_tile4_id r) + 4.
Proof.
  intros r Hr. unfold oracle_tile4_base, oracle_tile4_id.
  rewrite Z.shiftl_mul_pow2 by lia.
  rewrite Z.shiftr_div_pow2 by lia.
  change (2 ^ 2) with 4.
  pose proof (Z.div_mod r 4 ltac:(lia)) as Hdm.
  pose proof (Z.mod_pos_bound r 4 ltac:(lia)) as Hmb.
  lia.
Qed.

(* --------------------------------------------------------------------- *)
(* 10. Diffusion Block & Cache State-Machine Policies                    *)
(* --------------------------------------------------------------------- *)

Definition ptlf_diff_clamp_block_len (n : Z) : Z :=
  if n <? 1 then 1 else if 64 <? n then 64 else n.

Theorem ptlf_diff_clamp_block_len_bounds : forall n,
  1 <= ptlf_diff_clamp_block_len n <= 64.
Proof.
  intro n. unfold ptlf_diff_clamp_block_len.
  destruct (n <? 1) eqn:H1; [lia |].
  destruct (64 <? n) eqn:H2; lia.
Qed.

Definition ptlf_diff_rem_budget (block_len n_committed n_pred : Z) : Z :=
  let rem := block_len - n_committed in
  if rem <=? 0 then 0
  else if n_pred <=? 0 then 0
  else if n_pred <? rem then n_pred else rem.

Theorem ptlf_diff_rem_budget_bounds : forall block_len n_committed n_pred,
  n_committed <= block_len ->
  0 <= ptlf_diff_rem_budget block_len n_committed n_pred <= block_len - n_committed.
Proof.
  intros block_len n_committed n_pred Hle.
  unfold ptlf_diff_rem_budget.
  destruct (block_len - n_committed <=? 0) eqn:H1; [lia |].
  destruct (n_pred <=? 0) eqn:H2; [lia |].
  destruct (n_pred <? block_len - n_committed) eqn:H3; lia.
Qed.

Definition ptlf_diff_cache_can_serve (block_len cursor n_valid : Z) : bool :=
  (0 <? block_len) && (cursor <? n_valid).

Theorem ptlf_diff_cache_can_serve_spec : forall block_len cursor n_valid,
  ptlf_diff_cache_can_serve block_len cursor n_valid = true <->
  (0 < block_len /\ cursor < n_valid).
Proof.
  intros block_len cursor n_valid. unfold ptlf_diff_cache_can_serve.
  rewrite andb_true_iff, !Z.ltb_lt. tauto.
Qed.

Definition ptlf_diff_cache_store_count (block_len count : Z) : Z :=
  if (block_len <=? 0) || (count <=? 0) then 0
  else if block_len <? count then block_len else count.

Theorem ptlf_diff_cache_store_count_bounds : forall block_len count,
  0 <= ptlf_diff_cache_store_count block_len count <= Z.max 0 block_len.
Proof.
  intros block_len count. unfold ptlf_diff_cache_store_count.
  destruct (block_len <=? 0) eqn:H1; simpl; [lia |].
  destruct (count <=? 0) eqn:H2; simpl; [lia |].
  destruct (block_len <? count) eqn:H3; lia.
Qed.

Definition ptlf_diff_should_reset_block (n_committed block_len : Z) : bool :=
  block_len <=? n_committed.

Theorem ptlf_diff_should_reset_block_spec : forall n_committed block_len,
  ptlf_diff_should_reset_block n_committed block_len = true <->
  block_len <= n_committed.
Proof.
  intros n_committed block_len. unfold ptlf_diff_should_reset_block.
  apply Z.leb_le.
Qed.

(* --------------------------------------------------------------------- *)
(* 11. MoE Weight Normalization & Pure-Log Clamped SwiGLU                *)
(* --------------------------------------------------------------------- *)

Definition ptlf_moe_norm_weight_elem (w sum_w : Z) : Z :=
  if code_r sum_w =? 0 then w else p16_div_z w sum_w.

Theorem ptlf_moe_norm_zero_sum_id : forall w sum_w,
  code_r sum_w = 0 ->
  ptlf_moe_norm_weight_elem w sum_w = w.
Proof.
  intros w sum_w Hz. unfold ptlf_moe_norm_weight_elem.
  rewrite Hz. reflexivity.
Qed.

Definition p16_swiglu_clamped_z (g u alpha limit : Z) : Z :=
  let g_c := if p16_le_signed g limit then g else limit in
  let neg_lim := p16_neg limit in
  let u_c :=
    if p16_le_signed u limit then
      (if p16_le_signed neg_lim u then u else neg_lim)
    else limit in
  p16_mul_z (p16_mul_z g_c (p16_sig_z (p16_mul_z alpha g_c)))
            (p16_add_z u_c BIAS16).

Theorem p16_swiglu_clamped_z_zero_gate : forall u alpha limit,
  code_neg limit = false ->
  p16_swiglu_clamped_z 0 u alpha limit = 0.
Proof.
  intros u alpha limit Hpos.
  unfold p16_swiglu_clamped_z.
  assert (Hle : p16_le_signed 0 limit = true).
  { unfold p16_le_signed, code_r. rewrite Hpos. reflexivity. }
  rewrite Hle.
  unfold p16_mul_z, code_r. reflexivity.
Qed.

(* --------------------------------------------------------------------- *)
(* 12. Oracle P16 Activation Quantizer, P16 Calibration & Phase A Accum  *)
(* --------------------------------------------------------------------- *)

Definition oracle_quant_act_p16_elem (code max_r : Z) : Z :=
  let cr := code_r code in
  if (cr <=? 0) || (1792 <=? max_r - cr) then 0
  else
    let sh := Z.shiftr (max_r - cr) 8 in
    let mag := Z.min 127 (Z.shiftr 127 sh) in
    if code_neg code then -mag else mag.

Theorem oracle_quant_act_p16_elem_bounds : forall code max_r,
  -127 <= oracle_quant_act_p16_elem code max_r <= 127.
Proof.
  intros code max_r. unfold oracle_quant_act_p16_elem.
  set (cr := code_r code).
  destruct ((cr <=? 0) || (1792 <=? max_r - cr)); [lia |].
  set (sh := Z.shiftr (max_r - cr) 8).
  assert (Hnn : 0 <= Z.shiftr 127 sh).
  { apply Z.shiftr_nonneg. lia. }
  set (mag := Z.min 127 (Z.shiftr 127 sh)).
  assert (Hmag : 0 <= mag <= 127) by (unfold mag; lia).
  destruct (code_neg code); lia.
Qed.

Definition oracle_pack_p16_cal_elem (delta : Z) : Z :=
  oracle_c255_clamp (255 - Z.shiftr delta 1).

Theorem oracle_pack_p16_cal_elem_bounds : forall delta,
  0 <= oracle_pack_p16_cal_elem delta <= 255.
Proof.
  intro delta. unfold oracle_pack_p16_cal_elem.
  apply oracle_c255_bounds.
Qed.

Definition oracle_phase_a_p16_accum (total bdot c255 : Z) : Z :=
  total + Z.shiftr (bdot * c255) 8.

Lemma oracle_phase_a_p16_accum_zero_bdot : forall total c255,
  oracle_phase_a_p16_accum total 0 c255 = total.
Proof.
  intros total c255. unfold oracle_phase_a_p16_accum.
  rewrite Z.mul_0_l. change (Z.shiftr 0 8) with 0. lia.
Qed.

Lemma oracle_phase_a_p16_accum_zero_c255 : forall total bdot,
  oracle_phase_a_p16_accum total bdot 0 = total.
Proof.
  intros total bdot. unfold oracle_phase_a_p16_accum.
  rewrite Z.mul_0_r. change (Z.shiftr 0 8) with 0. lia.
Qed.

Theorem oracle_phase_a_p16_accum_step_bound : forall total bdot c255,
  Z.abs bdot <= 4064 ->
  0 <= c255 <= 255 ->
  Z.abs (oracle_phase_a_p16_accum total bdot c255 - total) <= 4064.
Proof.
  intros total bdot c255 Hb Hc.
  unfold oracle_phase_a_p16_accum.
  replace (total + Z.shiftr (bdot * c255) 8 - total) with (Z.shiftr (bdot * c255) 8) by lia.
  rewrite Z.shiftr_div_pow2 by lia.
  change (2 ^ 8) with 256.
  apply Z.abs_le in Hb.
  assert (Hprod : -4064 * 255 <= bdot * c255 <= 4064 * 255) by nia.
  assert (Hlo : (-4064 * 255) / 256 <= (bdot * c255) / 256) by (apply Z.div_le_mono; lia).
  assert (Hhi : (bdot * c255) / 256 <= (4064 * 255) / 256) by (apply Z.div_le_mono; lia).
  change ((-4064 * 255) / 256) with (-4049) in Hlo.
  change ((4064 * 255) / 256) with 4048 in Hhi.
  apply Z.abs_le. lia.
Qed.

(* --------------------------------------------------------------------- *)
(* 13. Pure-Log DeltaNet Decay, Gate & Recurrence Helpers                *)
(* --------------------------------------------------------------------- *)

Definition dn_conv_mac_p16 (acc x w : Z) : Z :=
  p16_add_z acc (p16_mul_z x w).

Definition dn_beta_p16 (beta_p16 : Z) : Z :=
  p16_sig_z beta_p16.

Definition dn_decay_p16 (alpha_p16 dt_bias_p16 ssm_a_p16 : Z) : Z :=
  p16_exp_z (p16_mul_z ssm_a_p16 (p16_softplus_z (p16_add_z alpha_p16 dt_bias_p16))).

Definition dn_delta_err_p16 (beta v_target v_pred : Z) : Z :=
  p16_mul_z beta (p16_sub_z v_target v_pred).

Definition dn_state_update_p16 (s_decayed k_i delta_j : Z) : Z :=
  p16_add_z s_decayed (p16_mul_z k_i delta_j).

Definition dn_out_gate_p16 (yn z_j : Z) : Z :=
  p16_mul_z yn (p16_silu_z z_j).

Lemma dn_decay_p16_zero_a : forall alpha dt_bias,
  dn_decay_p16 alpha dt_bias 0 = BIAS16.
Proof.
  intros alpha dt_bias.
  unfold dn_decay_p16, p16_mul_z, code_r. reflexivity.
Qed.

Lemma dn_delta_err_p16_zero_beta : forall v_t v_p,
  dn_delta_err_p16 0 v_t v_p = 0.
Proof.
  intros v_t v_p.
  unfold dn_delta_err_p16, p16_mul_z, code_r. reflexivity.
Qed.

Lemma dn_state_update_p16_zero_delta : forall s k,
  code_r s <> 0 ->
  dn_state_update_p16 s k 0 = s.
Proof.
  intros s k Hs.
  unfold dn_state_update_p16.
  assert (Hm : p16_mul_z k 0 = 0).
  { unfold p16_mul_z, code_r. rewrite orb_true_r. reflexivity. }
  rewrite Hm. unfold p16_add_z.
  destruct (code_r s =? 0) eqn:E.
  - apply Z.eqb_eq in E. contradiction.
  - reflexivity.
Qed.

Lemma dn_state_update_p16_zero_k : forall s d,
  code_r s <> 0 ->
  dn_state_update_p16 s 0 d = s.
Proof.
  intros s d Hs.
  unfold dn_state_update_p16.
  assert (Hm : p16_mul_z 0 d = 0) by reflexivity.
  rewrite Hm. unfold p16_add_z.
  destruct (code_r s =? 0) eqn:E.
  - apply Z.eqb_eq in E. contradiction.
  - reflexivity.
Qed.

Lemma dn_out_gate_p16_zero_y : forall z,
  dn_out_gate_p16 0 z = 0.
Proof.
  intro z. unfold dn_out_gate_p16, p16_mul_z, code_r. reflexivity.
Qed.

Lemma dn_conv_mac_p16_zero_x : forall acc w,
  code_r acc <> 0 ->
  dn_conv_mac_p16 acc 0 w = acc.
Proof.
  intros acc w Hacc.
  unfold dn_conv_mac_p16.
  assert (Hm : p16_mul_z 0 w = 0) by reflexivity.
  rewrite Hm. unfold p16_add_z.
  destruct (code_r acc =? 0) eqn:E.
  - apply Z.eqb_eq in E. contradiction.
  - reflexivity.
Qed.

(* --------------------------------------------------------------------- *)
(* 13. Phase A Row-Scale Ranking & Race-Free 4-Row Tile Partitioning     *)
(* --------------------------------------------------------------------- *)

Definition oracle_default_refresh : Z := 1.

Theorem oracle_default_refresh_every_step : forall step,
  oracle_should_refresh oracle_default_refresh step = true.
Proof.
  intro step. reflexivity.
Qed.

Definition oracle_row_scale_q12 (max_rb rb : Z) : Z :=
  if rb <=? -1000000000 then 0
  else
    let diff := max_rb - rb in
    if diff <? 0 then m_rel_scale_q12_exact 64 16384
    else if diff <? 16384 then m_rel_scale_q12_exact 64 (16384 - diff)
    else 0.

Theorem oracle_row_scale_q12_zero : forall max_rb rb,
  rb <= -1000000000 ->
  oracle_row_scale_q12 max_rb rb = 0.
Proof.
  intros max_rb rb Hle. unfold oracle_row_scale_q12.
  destruct (rb <=? -1000000000) eqn:H; [reflexivity | lia].
Qed.

Definition oracle_phase_a_scale_score (raw_sc rscale_q12 : Z) : Z :=
  Z.shiftr raw_sc 6 * rscale_q12.

Theorem oracle_phase_a_scale_score_zero : forall raw_sc,
  oracle_phase_a_scale_score raw_sc 0 = 0.
Proof.
  intro raw_sc. unfold oracle_phase_a_scale_score. lia.
Qed.

Theorem oracle_phase_a_scale_score_mono : forall s1 s2 rsc,
  0 <= rsc ->
  s1 <= s2 ->
  oracle_phase_a_scale_score s1 rsc <= oracle_phase_a_scale_score s2 rsc.
Proof.
  intros s1 s2 rsc Hr Hle. unfold oracle_phase_a_scale_score.
  assert (Hsh : Z.shiftr s1 6 <= Z.shiftr s2 6).
  { rewrite !Z.shiftr_div_pow2 by lia. apply Z.div_le_mono; lia. }
  nia.
Qed.

Definition oracle_tile4_part_start (n_rows ith nth : Z) : Z :=
  if (n_rows <=? 0) || (nth <=? 0) || (ith <=? 0) then 0
  else
    let n_tiles := (n_rows + 3) / 4 in
    let r := ((n_tiles * ith) / nth) * 4 in
    if n_rows <? r then n_rows else r.

Definition oracle_tile4_part_end (n_rows ith nth : Z) : Z :=
  if (n_rows <=? 0) || (nth <=? 0) then 0
  else if nth <=? ith + 1 then n_rows
  else
    let n_tiles := (n_rows + 3) / 4 in
    let r := ((n_tiles * (ith + 1)) / nth) * 4 in
    if n_rows <? r then n_rows else r.

Theorem oracle_tile4_part_start_aligned : forall n_rows ith nth,
  0 < n_rows -> 0 < nth -> 0 <= ith ->
  oracle_tile4_part_start n_rows ith nth < n_rows ->
  oracle_tile4_part_start n_rows ith nth mod 4 = 0.
Proof.
  intros n_rows ith nth Hn Hnth Hith Hlt.
  unfold oracle_tile4_part_start in *.
  destruct (n_rows <=? 0) eqn:E1; [lia |].
  destruct (nth <=? 0) eqn:E2; [lia |].
  destruct (ith <=? 0) eqn:E3; simpl in *; [reflexivity |].
  set (r := ((n_rows + 3) / 4 * ith / nth) * 4) in *.
  destruct (n_rows <? r) eqn:E4; [lia |].
  unfold r. apply Z.mod_mul. lia.
Qed.

Theorem oracle_tile4_part_contiguous : forall n_rows ith nth,
  0 < n_rows -> 0 < nth -> 0 <= ith -> ith + 1 < nth ->
  oracle_tile4_part_end n_rows ith nth = oracle_tile4_part_start n_rows (ith + 1) nth.
Proof.
  intros n_rows ith nth Hn Hnth Hith Hlt.
  unfold oracle_tile4_part_end, oracle_tile4_part_start.
  destruct (n_rows <=? 0) eqn:E1; [lia |].
  destruct (nth <=? 0) eqn:E2; [lia |].
  destruct (nth <=? ith + 1) eqn:E3; [lia |].
  destruct (ith + 1 <=? 0) eqn:E4; simpl; [lia |].
  reflexivity.
Qed.

Theorem oracle_tile4_part_bounds : forall n_rows ith nth,
  0 < n_rows -> 0 < nth -> 0 <= ith -> ith < nth ->
  0 <= oracle_tile4_part_start n_rows ith nth /\
  oracle_tile4_part_start n_rows ith nth <= oracle_tile4_part_end n_rows ith nth /\
  oracle_tile4_part_end n_rows ith nth <= n_rows.
Proof.
  intros n_rows ith nth Hn Hnth Hith Hlt.
  unfold oracle_tile4_part_start, oracle_tile4_part_end.
  destruct (n_rows <=? 0) eqn:E1; [lia |].
  destruct (nth <=? 0) eqn:E2; [lia |].
  assert (Hnt : 0 <= (n_rows + 3) / 4) by (apply Z.div_pos; lia).
  assert (Hmul0 : 0 <= (n_rows + 3) / 4 * ith) by nia.
  assert (Hdiv0 : 0 <= (n_rows + 3) / 4 * ith / nth) by (apply Z.div_pos; lia).
  assert (Hmul1 : (n_rows + 3) / 4 * ith <= (n_rows + 3) / 4 * (ith + 1)) by nia.
  assert (Hdiv1 : (n_rows + 3) / 4 * ith / nth <= (n_rows + 3) / 4 * (ith + 1) / nth)
    by (apply Z.div_le_mono; lia).
  destruct (ith <=? 0) eqn:E3; simpl;
  destruct (nth <=? ith + 1) eqn:E4; simpl;
  try (destruct (n_rows <? ((n_rows + 3) / 4 * ith / nth) * 4) eqn:E5);
  try (destruct (n_rows <? ((n_rows + 3) / 4 * (ith + 1) / nth) * 4) eqn:E6);
  lia.
Qed.
