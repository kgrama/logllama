(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_cuda_proofs.v -- Formal Rocq proofs for pure-integer CUDA PTLF   *)
(*                       kernels: signed DP4A, no-overflow, exact scale, *)
(*                       32-lane warp butterfly reduction, and grid/warp *)
(*                       index bijections.                               *)
(* ===================================================================== *)

From Stdlib Require Import ZArith Reals List Lra Lia.
From PTLF Require Import ptlf_trib ptlf16 ptlf_amx_epilogue ptlf_train_amx_moe_ssm ptlf_log_lut ptlf_stateless_train.
Import ListNotations.

Open Scope Z_scope.

(* --------------------------------------------------------------------- *)
(* 1. Signed DP4A (__dp4a) 4x int8 dot product (no +128 offset needed)   *)
(* --------------------------------------------------------------------- *)

Definition dp4a_step (a0 a1 a2 a3 b0 b1 b2 b3 acc : Z) : Z :=
  acc + (a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3).

Fixpoint dot_dp4a (xs ys : list Z) (acc : Z) : Z :=
  match xs, ys with
  | a0 :: a1 :: a2 :: a3 :: xr, b0 :: b1 :: b2 :: b3 :: yr =>
      dot_dp4a xr yr (dp4a_step a0 a1 a2 a3 b0 b1 b2 b3 acc)
  | _, _ => acc
  end.

Lemma dot_dp4a_acc_shift : forall xs ys acc,
  dot_dp4a xs ys acc = acc + dot_dp4a xs ys 0.
Proof.
  fix IH 1.
  intros xs ys acc.
  destruct xs as [| a0 [| a1 [| a2 [| a3 xr]]]];
  destruct ys as [| b0 [| b1 [| b2 [| b3 yr]]]];
  simpl; try lia.
  unfold dp4a_step.
  rewrite (IH xr yr (acc + (a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3))).
  rewrite (IH xr yr (a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3)).
  lia.
Qed.

Theorem cuda_dp4a_exact : forall xs ys,
  length xs = length ys ->
  (Nat.modulo (length xs) 4 = 0)%nat ->
  dot_dp4a xs ys 0 = dot_z xs ys.
Proof.
  fix IH 1.
  intros xs ys Hlen Hmod.
  destruct xs as [| a0 [| a1 [| a2 [| a3 xr]]]];
  destruct ys as [| b0 [| b1 [| b2 [| b3 yr]]]];
  cbn [dot_dp4a dot_z length] in *; try discriminate; try reflexivity;
  try (vm_compute in Hmod; discriminate).
  unfold dp4a_step.
  rewrite dot_dp4a_acc_shift.
  assert (Hlen' : length xr = length yr) by lia.
  assert (Hmod' : (Nat.modulo (length xr) 4 = 0)%nat).
  { replace (S (S (S (S (length xr))))) with (length xr + 1 * 4)%nat in Hmod by lia.
    rewrite Nat.Div0.mod_add in Hmod. exact Hmod. }
  rewrite (IH xr yr Hlen' Hmod'). lia.
Qed.

Lemma mant_poly3_range : forall k,
  0 <= k <= 255 -> 2048 <= mant_poly3 k <= 3758.
Proof.
  assert (Hall : forallb (fun n => let m := mant_poly3 (Z.of_nat n) in andb (2048 <=? m) (m <=? 3758)) (seq 0 256) = true)
    by (vm_compute; reflexivity).
  intros k Hk.
  rewrite forallb_forall in Hall.
  assert (Hin : In (Z.to_nat k) (seq 0 256)) by (apply in_seq; lia).
  specialize (Hall (Z.to_nat k) Hin).
  rewrite Z2Nat.id in Hall by lia.
  apply Bool.andb_true_iff in Hall as [H1 H2].
  apply Z.leb_le in H1. apply Z.leb_le in H2. lia.
Qed.

(* Strict int32 no-overflow for signed DP4A block32 dot * mant_poly3 *)
Theorem cuda_dp4a_mant_no_overflow : forall xs ys k,
  length xs = 32%nat ->
  length ys = 32%nat ->
  Forall (fun x => -127 <= x <= 127) xs ->
  Forall (fun y => -127 <= y <= 127) ys ->
  0 <= k <= 255 ->
  -2147483648 <= dot_dp4a xs ys 0 * mant_poly3 k <= 2147483647.
Proof.
  intros xs ys k Hlx Hly Hx Hy Hk.
  rewrite cuda_dp4a_exact; [| lia | rewrite Hlx; reflexivity].
  apply amx_dpbusd_mant_no_overflow.
  - apply amx_dot_bound; [lia | exact Hx | exact Hy].
  - apply mant_poly3_range; exact Hk.
Qed.

(* --------------------------------------------------------------------- *)
(* 2. 32-Lane Warp Butterfly Reduction (__shfl_xor_sync) Exactness       *)
(* --------------------------------------------------------------------- *)

Definition warp_step (stride : Z) (v : Z -> Z) (lane : Z) : Z :=
  v lane + v (Z.lxor lane stride).

Definition warp_reduce32 (v : Z -> Z) (lane : Z) : Z :=
  let v1 := warp_step 16 v in
  let v2 := warp_step 8  v1 in
  let v3 := warp_step 4  v2 in
  let v4 := warp_step 2  v3 in
  warp_step 1 v4 lane.

Fixpoint zsum_nat (n : nat) (f : Z -> Z) : Z :=
  match n with
  | O => 0
  | S n' => zsum_nat n' f + f (Z.of_nat n')
  end.

Theorem cuda_warp_reduce32_lane0 : forall v,
  warp_reduce32 v 0 = zsum_nat 32 v.
Proof.
  intro v.
  unfold warp_reduce32, warp_step.
  cbn. ring.
Qed.

(* --------------------------------------------------------------------- *)
(* 3. Grid / Block Thread Index & Warp-Strided Block Partition Bijection *)
(* --------------------------------------------------------------------- *)

Theorem cuda_grid_idx_bijection : forall grid bdim idx,
  0 < bdim ->
  0 <= idx < grid * bdim ->
  let bid := idx / bdim in
  let tid := idx mod bdim in
  0 <= bid < grid /\ 0 <= tid < bdim /\ bid * bdim + tid = idx.
Proof.
  intros grid bdim idx Hbd Hidx.
  cbv zeta.
  repeat split.
  - apply Z.div_pos; lia.
  - apply Z.div_lt_upper_bound; lia.
  - apply Z.mod_pos_bound; lia.
  - apply Z.mod_pos_bound; lia.
  - pose proof (Z.div_mod idx bdim ltac:(lia)). lia.
Qed.

Theorem cuda_warp_stride_partition : forall nb b,
  0 <= b < nb ->
  let lane := b mod 32 in
  let step := b / 32 in
  0 <= lane < 32 /\ 0 <= step /\ step * 32 + lane = b.
Proof.
  intros nb b Hb.
  cbv zeta.
  repeat split.
  - apply Z.mod_pos_bound; lia.
  - apply Z.mod_pos_bound; lia.
  - apply Z.div_pos; lia.
  - pose proof (Z.div_mod b 32 ltac:(lia)). lia.
Qed.

(* --------------------------------------------------------------------- *)
(* 4. INT8 Tensor Core WMMA 16x16x16 -> K=32 Split Exactness             *)
(* --------------------------------------------------------------------- *)

Lemma dot_z_app : forall xs1 xs2 ys1 ys2,
  length xs1 = length ys1 ->
  dot_z (xs1 ++ xs2) (ys1 ++ ys2) = dot_z xs1 ys1 + dot_z xs2 ys2.
Proof.
  induction xs1 as [| x xr IH]; intros xs2 [| y yr] ys2 Hlen; simpl in *; try discriminate; try lia.
  rewrite IH by lia. lia.
Qed.

(* Two 16-element INT8 Tensor Core WMMA halves equal the exact 32-element dot product *)
Theorem cuda_wmma_k32_split_exact : forall a_lo a_hi b_lo b_hi,
  length a_lo = 16%nat ->
  length b_lo = 16%nat ->
  dot_z a_lo b_lo + dot_z a_hi b_hi = dot_z (a_lo ++ a_hi) (b_lo ++ b_hi).
Proof.
  intros a_lo a_hi b_lo b_hi Ha Hb.
  rewrite dot_z_app by lia. reflexivity.
Qed.

Theorem cuda_wmma_k32_no_overflow : forall a_lo a_hi b_lo b_hi k,
  length a_lo = 16%nat -> length a_hi = 16%nat ->
  length b_lo = 16%nat -> length b_hi = 16%nat ->
  Forall (fun x => -127 <= x <= 127) (a_lo ++ a_hi) ->
  Forall (fun y => -127 <= y <= 127) (b_lo ++ b_hi) ->
  0 <= k <= 255 ->
  -2147483648 <= (dot_z a_lo b_lo + dot_z a_hi b_hi) * mant_poly3 k <= 2147483647.
Proof.
  intros a_lo a_hi b_lo b_hi k H1 H2 H3 H4 Ha Hb Hk.
  rewrite cuda_wmma_k32_split_exact by lia.
  apply amx_dpbusd_mant_no_overflow.
  - apply amx_dot_bound; [rewrite length_app; lia | exact Ha | exact Hb].
  - apply mant_poly3_range; exact Hk.
Qed.

(* --------------------------------------------------------------------- *)
(* 5. Warp-Level 32-Point FWHT & Weight Quantizer Bounds                 *)
(* --------------------------------------------------------------------- *)

Theorem cuda_fwht32_warp_partner_involution : forall lane d,
  0 <= lane < 32 ->
  (d = 1 \/ d = 2 \/ d = 4 \/ d = 8 \/ d = 16) ->
  Z.lxor (Z.lxor lane d) d = lane /\ 0 <= Z.lxor lane d < 32.
Proof.
  intros lane d Hlane Hd.
  split.
  - rewrite Z.lxor_assoc, Z.lxor_nilpotent, Z.lxor_0_r. reflexivity.
  - assert (Hcheck : forall x, 0 <= x < 32 ->
      0 <= Z.lxor x 1 < 32 /\ 0 <= Z.lxor x 2 < 32 /\
      0 <= Z.lxor x 4 < 32 /\ 0 <= Z.lxor x 8 < 32 /\ 0 <= Z.lxor x 16 < 32).
    { intros x Hx.
      destruct (Z.eq_dec x 0); [subst; repeat split; vm_compute; congruence |].
      assert (Hcases : x = 1 \/ x = 2 \/ x = 3 \/ x = 4 \/ x = 5 \/ x = 6 \/ x = 7 \/
                       x = 8 \/ x = 9 \/ x = 10 \/ x = 11 \/ x = 12 \/ x = 13 \/ x = 14 \/ x = 15 \/
                       x = 16 \/ x = 17 \/ x = 18 \/ x = 19 \/ x = 20 \/ x = 21 \/ x = 22 \/ x = 23 \/
                       x = 24 \/ x = 25 \/ x = 26 \/ x = 27 \/ x = 28 \/ x = 29 \/ x = 30 \/ x = 31) by lia.
      repeat (destruct Hcases as [-> | Hcases]; [repeat split; vm_compute; congruence |]);
      subst; repeat split; vm_compute; congruence. }
    specialize (Hcheck lane Hlane).
    destruct Hd as [-> | [-> | [-> | [-> | ->]]]]; lia.
Qed.

Theorem cuda_m_quant_index_bound : forall B idx,
  2 <= B <= 7 ->
  let lvls := Z.pow 2 B - 1 in
  0 <= idx < lvls ->
  1 <= lvls - idx <= 127.
Proof.
  intros B idx HB lvls Hidx.
  assert (Hpow : Z.pow 2 B <= 128).
  { assert (HBc : B = 2 \/ B = 3 \/ B = 4 \/ B = 5 \/ B = 6 \/ B = 7) by lia.
    repeat (destruct HBc as [-> | HBc]; [vm_compute; congruence |]);
    subst; vm_compute; congruence. }
  subst lvls. lia.
Qed.

Theorem cuda_m_quant_div_rnd_nonneg : forall delta stride,
  0 <= delta ->
  0 < stride ->
  0 <= (delta + stride / 2) / stride.
Proof.
  intros delta stride Hd Hs.
  apply Z.div_pos; [| lia].
  assert (0 <= stride / 2) by (apply Z.div_pos; lia).
  lia.
Qed.

(* --------------------------------------------------------------------- *)
(* 6. Pure-Integer FlashAttention Tiled Online-Softmax Invariants        *)
(* --------------------------------------------------------------------- *)

(* Tiling n_ctx keys into B_c=32 blocks covers every key c in [0, n_ctx) uniquely *)
Theorem flash_attn_tile_partition : forall n_ctx c,
  0 <= c < n_ctx ->
  let tile := c / 32 in
  let lane := c mod 32 in
  0 <= tile /\ 0 <= lane < 32 /\ tile * 32 + lane = c.
Proof.
  intros n_ctx c Hc.
  cbv zeta.
  repeat split.
  - apply Z.div_pos; lia.
  - apply Z.mod_pos_bound; lia.
  - apply Z.mod_pos_bound; lia.
  - pose proof (Z.div_mod c 32 ltac:(lia)). lia.
Qed.

(* Online running-maximum associativity across tiles *)
Theorem flash_attn_online_max_assoc : forall m_old m_t1 m_t2,
  Z.max (Z.max m_old m_t1) m_t2 = Z.max m_old (Z.max m_t1 m_t2).
Proof.
  intros. symmetry. apply Z.max_assoc.
Qed.

(* Online softmax two-tile algebraic rescaling identity:
   rescaling prior (l1, o1) by alpha and adding tile (l2, o2) preserves
   exact numerator/denominator linearity for any shared scale factor s. *)
Theorem flash_attn_online_rescale_exact : forall l1 o1 l2 o2 alpha beta,
  (l1 * alpha + l2) * beta = l1 * (alpha * beta) + l2 * beta /\
  (o1 * alpha + o2) * beta = o1 * (alpha * beta) + o2 * beta.
Proof.
  intros. split; ring.
Qed.

(* Head dimension striding across 32 warp lanes covers d in [0, hd) with <= 8 regs for hd <= 256 *)
Theorem flash_attn_hd_register_bound : forall hd d,
  0 < hd <= 256 ->
  0 <= d < hd ->
  let k := d / 32 in
  let lane := d mod 32 in
  0 <= k < 8 /\ 0 <= lane < 32 /\ k * 32 + lane = d.
Proof.
  intros hd d Hhd Hd.
  cbv zeta.
  repeat split.
  - apply Z.div_pos; lia.
  - apply Z.div_lt_upper_bound; lia.
  - apply Z.mod_pos_bound; lia.
  - apply Z.mod_pos_bound; lia.
  - pose proof (Z.div_mod d 32 ltac:(lia)). lia.
Qed.

(* --------------------------------------------------------------------- *)
(* 7. CUDA Constant-Memory LUT, Stateless Rung Kernel, and 2-Phase Bwd   *)
(* --------------------------------------------------------------------- *)

(* Both 2826-entry uint16_t log1p/log1m LUTs (11304 bytes) fit in CUDA 64 KB constant cache *)
Theorem cuda_log_lut_fits_constant_mem :
  2 * P16_LOG1P_LUT_N * 2 <= 65536 /\ 2 * P16_LOG1M_LUT_N * 2 <= 65536.
Proof.
  unfold P16_LOG1P_LUT_N, P16_LOG1M_LUT_N. lia.
Qed.

(* 1D grid of ceil(n/256) blocks x 256 threads covers every param index uniquely with 0 VRAM opt state *)
Theorem cuda_rung_step_grid_cover : forall n i,
  0 < n -> 0 <= i < n ->
  let grid := (n + 255) / 256 in
  let bid := i / 256 in
  let tid := i mod 256 in
  0 <= bid < grid /\ 0 <= tid < 256 /\ bid * 256 + tid = i /\
  opt_state_bytes_rung n = 0.
Proof.
  intros n i Hn Hi. cbv zeta.
  pose proof (Z.div_mod i 256 ltac:(lia)).
  pose proof (Z.mod_pos_bound i 256 ltac:(lia)).
  pose proof (Z.div_mod (n + 255) 256 ltac:(lia)).
  pose proof (Z.mod_pos_bound (n + 255) 256 ltac:(lia)).
  unfold opt_state_bytes_rung. lia.
Qed.

(* 2-phase CUDA attention backward: Phase 1 (h, t) writes disjoint dq offsets;
   Phase 2 (h_kv, s) writes disjoint dk/dv offsets -> zero atomicAdd required. *)
Theorem cuda_attn_bwd_phase1_disjoint : forall n_head hd h1 t1 h2 t2 d1 d2,
  0 < n_head -> 0 < hd ->
  0 <= h1 < n_head -> 0 <= h2 < n_head ->
  0 <= t1 -> 0 <= t2 ->
  0 <= d1 < hd -> 0 <= d2 < hd ->
  (h1 <> h2 \/ t1 <> t2) ->
  (t1 * n_head + h1) * hd + d1 <> (t2 * n_head + h2) * hd + d2.
Proof.
  intros n_head hd h1 t1 h2 t2 d1 d2 Hnh Hhd Hh1 Hh2 Ht1 Ht2 Hd1 Hd2 Hne Heq.
  assert (Hblk : t1 * n_head + h1 = t2 * n_head + h2) by nia.
  assert (Ht : t1 = t2) by nia.
  nia.
Qed.

Theorem cuda_attn_bwd_phase2_disjoint : forall n_head_kv hd kh1 s1 kh2 s2 d1 d2,
  0 < n_head_kv -> 0 < hd ->
  0 <= kh1 < n_head_kv -> 0 <= kh2 < n_head_kv ->
  0 <= s1 -> 0 <= s2 ->
  0 <= d1 < hd -> 0 <= d2 < hd ->
  (kh1 <> kh2 \/ s1 <> s2) ->
  (s1 * n_head_kv + kh1) * hd + d1 <> (s2 * n_head_kv + kh2) * hd + d2.
Proof.
  intros n_head_kv hd kh1 s1 kh2 s2 d1 d2 Hnh Hhd Hk1 Hk2 Hs1 Hs2 Hd1 Hd2 Hne Heq.
  assert (Hblk : s1 * n_head_kv + kh1 = s2 * n_head_kv + kh2) by nia.
  assert (Hs : s1 = s2) by nia.
  nia.
Qed.

(* --------------------------------------------------------------------- *)
(* 8. HIP/ROCm Wave64 Sub-Warp-32 Compatibility & Portable DP4A Fallback *)
(* --------------------------------------------------------------------- *)

Definition hip_subwarp32_lane (tid : Z) : Z := tid mod 32.

Theorem hip_subwarp32_lane_bounds : forall tid,
  0 <= hip_subwarp32_lane tid < 32.
Proof.
  intro tid. unfold hip_subwarp32_lane.
  apply Z.mod_pos_bound. lia.
Qed.

(* On AMD Wave64 hardware (wavefront size 64), partitioning into two 32-lane
   sub-warps via __shfl_xor(..., 32) / __shfl(..., 32) maps each thread tid in
   [0, 64) to subwarp (tid / 32) in {0, 1} and lane (tid mod 32) in [0, 32). *)
Theorem hip_wave64_subwarp32_partition : forall tid,
  0 <= tid < 64 ->
  let subwarp := tid / 32 in
  let lane := hip_subwarp32_lane tid in
  0 <= subwarp < 2 /\ 0 <= lane < 32 /\ subwarp * 32 + lane = tid.
Proof.
  intros tid Htid. cbv zeta. unfold hip_subwarp32_lane.
  repeat split.
  - apply Z.div_pos; lia.
  - apply Z.div_lt_upper_bound; lia.
  - apply Z.mod_pos_bound; lia.
  - apply Z.mod_pos_bound; lia.
  - pose proof (Z.div_mod tid 32 ltac:(lia)). lia.
Qed.

(* Portable 4-byte signed int8 packing and sign-extending byte extraction *)
Definition sext8 (u : Z) : Z :=
  let b := u mod 256 in
  if Z.ltb b 128 then b else b - 256.

Definition pack_i8x4 (x0 x1 x2 x3 : Z) : Z :=
  (x0 mod 256) + (x1 mod 256) * 256 + (x2 mod 256) * 65536 + (x3 mod 256) * 16777216.

Definition hip_dp4a_fallback (a b acc : Z) : Z :=
  let a0 := sext8 a in
  let a1 := sext8 (a / 256) in
  let a2 := sext8 (a / 65536) in
  let a3 := sext8 (a / 16777216) in
  let b0 := sext8 b in
  let b1 := sext8 (b / 256) in
  let b2 := sext8 (b / 65536) in
  let b3 := sext8 (b / 16777216) in
  acc + (a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3).

Lemma sext8_mod_id : forall x,
  -128 <= x <= 127 ->
  sext8 (x mod 256) = x.
Proof.
  intros x Hx. unfold sext8.
  rewrite Z.mod_mod by lia.
  destruct (Z.lt_ge_cases x 0).
  - assert (Hm : x mod 256 = x + 256).
    { rewrite <- (Z.mod_add x 1 256) by lia.
      rewrite Z.mod_small by lia. lia. }
    rewrite Hm. destruct (Z.ltb_spec (x + 256) 128); lia.
  - rewrite Z.mod_small by lia.
    destruct (Z.ltb_spec x 128); lia.
Qed.

Lemma pack_i8x4_byte0 : forall x0 x1 x2 x3,
  -128 <= x0 <= 127 ->
  sext8 (pack_i8x4 x0 x1 x2 x3) = x0.
Proof.
  intros x0 x1 x2 x3 H0.
  unfold pack_i8x4, sext8.
  replace (x0 mod 256 + x1 mod 256 * 256 + x2 mod 256 * 65536 + x3 mod 256 * 16777216)
    with (x0 mod 256 + (x1 mod 256 + x2 mod 256 * 256 + x3 mod 256 * 65536) * 256) by ring.
  rewrite Z.mod_add by lia.
  fold (sext8 (x0 mod 256)).
  apply sext8_mod_id; exact H0.
Qed.

Lemma pack_i8x4_byte1 : forall x0 x1 x2 x3,
  -128 <= x1 <= 127 ->
  sext8 (pack_i8x4 x0 x1 x2 x3 / 256) = x1.
Proof.
  intros x0 x1 x2 x3 H1.
  unfold pack_i8x4.
  pose proof (Z.mod_pos_bound x0 256 ltac:(lia)).
  replace (x0 mod 256 + x1 mod 256 * 256 + x2 mod 256 * 65536 + x3 mod 256 * 16777216)
    with (x0 mod 256 + (x1 mod 256 + x2 mod 256 * 256 + x3 mod 256 * 65536) * 256) by ring.
  rewrite Z.div_add by lia.
  rewrite Z.div_small by lia.
  rewrite Z.add_0_l.
  unfold sext8.
  replace (x1 mod 256 + x2 mod 256 * 256 + x3 mod 256 * 65536)
    with (x1 mod 256 + (x2 mod 256 + x3 mod 256 * 256) * 256) by ring.
  rewrite Z.mod_add by lia.
  fold (sext8 (x1 mod 256)).
  apply sext8_mod_id; exact H1.
Qed.

Lemma pack_i8x4_byte2 : forall x0 x1 x2 x3,
  -128 <= x2 <= 127 ->
  sext8 (pack_i8x4 x0 x1 x2 x3 / 65536) = x2.
Proof.
  intros x0 x1 x2 x3 H2.
  unfold pack_i8x4.
  pose proof (Z.mod_pos_bound x0 256 ltac:(lia)).
  pose proof (Z.mod_pos_bound x1 256 ltac:(lia)).
  replace (x0 mod 256 + x1 mod 256 * 256 + x2 mod 256 * 65536 + x3 mod 256 * 16777216)
    with ((x0 mod 256 + x1 mod 256 * 256) + (x2 mod 256 + x3 mod 256 * 256) * 65536) by ring.
  rewrite Z.div_add by lia.
  rewrite Z.div_small by lia.
  rewrite Z.add_0_l.
  unfold sext8.
  rewrite Z.mod_add by lia.
  fold (sext8 (x2 mod 256)).
  apply sext8_mod_id; exact H2.
Qed.

Lemma pack_i8x4_byte3 : forall x0 x1 x2 x3,
  -128 <= x3 <= 127 ->
  sext8 (pack_i8x4 x0 x1 x2 x3 / 16777216) = x3.
Proof.
  intros x0 x1 x2 x3 H3.
  unfold pack_i8x4.
  pose proof (Z.mod_pos_bound x0 256 ltac:(lia)).
  pose proof (Z.mod_pos_bound x1 256 ltac:(lia)).
  pose proof (Z.mod_pos_bound x2 256 ltac:(lia)).
  replace (x0 mod 256 + x1 mod 256 * 256 + x2 mod 256 * 65536 + x3 mod 256 * 16777216)
    with ((x0 mod 256 + x1 mod 256 * 256 + x2 mod 256 * 65536) + (x3 mod 256) * 16777216) by ring.
  rewrite Z.div_add by lia.
  rewrite Z.div_small by lia.
  rewrite Z.add_0_l.
  apply sext8_mod_id; exact H3.
Qed.

(* Portable 4-byte signed int8 dot product equals dp4a_step bit-for-bit *)
Theorem hip_dp4a_fallback_exact : forall a0 a1 a2 a3 b0 b1 b2 b3 acc,
  -128 <= a0 <= 127 -> -128 <= a1 <= 127 -> -128 <= a2 <= 127 -> -128 <= a3 <= 127 ->
  -128 <= b0 <= 127 -> -128 <= b1 <= 127 -> -128 <= b2 <= 127 -> -128 <= b3 <= 127 ->
  hip_dp4a_fallback (pack_i8x4 a0 a1 a2 a3) (pack_i8x4 b0 b1 b2 b3) acc =
  dp4a_step a0 a1 a2 a3 b0 b1 b2 b3 acc.
Proof.
  intros a0 a1 a2 a3 b0 b1 b2 b3 acc Ha0 Ha1 Ha2 Ha3 Hb0 Hb1 Hb2 Hb3.
  unfold hip_dp4a_fallback, dp4a_step.
  rewrite pack_i8x4_byte0 by exact Ha0.
  rewrite pack_i8x4_byte1 by exact Ha1.
  rewrite pack_i8x4_byte2 by exact Ha2.
  rewrite pack_i8x4_byte3 by exact Ha3.
  rewrite pack_i8x4_byte0 by exact Hb0.
  rewrite pack_i8x4_byte1 by exact Hb1.
  rewrite pack_i8x4_byte2 by exact Hb2.
  rewrite pack_i8x4_byte3 by exact Hb3.
  reflexivity.
Qed.
