(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_loader.v -- Custom PTLF16-on-disk -> m10 / m8..m2 loader policy. *)
(*                                                                       *)
(* Canonical storage & training format: GGML_TYPE_PTLF16.                *)
(* Inference working formats (mirrored + Hadamard linear mantissa):      *)
(*   - m10 (10-bit signed [-511..511], packed 3 per uint32_t) for all    *)
(*     sensitive tensors: 1D, 3D/4D, AltUp, MoE, Embed, LMHead, LoRA     *)
(*   - User-selected m8..m2 (B in {2..8}) for 2D standard linear weights.*)
(*   - Working activations along the transformer chain use m8 (0..255).  *)
(* ===================================================================== *)

From Stdlib Require Import List ZArith Bool Lia.
From PTLF Require Import ptlf_trib ptlf16 ptlf_mformats ptlf_quant ptlf_graph_ffn.
Import ListNotations.

Open Scope Z_scope.

Definition M10_BPW           : Z := 10.
Definition M10_WORDS_PER_BLK : Z := 11.
Definition M8_BPW            : Z := 8.

Inductive tensor_role : Type :=
  | RoleNorm1D
  | RoleTensor3D
  | RoleAltUp
  | RoleMoE
  | RoleEmbed
  | RoleLMHead
  | RoleLoRA
  | RoleLinear2D.

Definition is_important_role (r : tensor_role) : bool :=
  match r with
  | RoleLinear2D => false
  | _            => true
  end.

Definition clamp_bpw (B : Z) : Z :=
  if B <? 2 then 2 else if 8 <? B then 8 else B.

(* Select target m-format bit-width:
   - Any non-2D tensor (1D, 3D, 4D) or sensitive role -> M10_BPW (10, packed 3 in uint32)
   - Otherwise (2D standard linear weight) -> clamp_bpw B_user in [2..8]. *)
Definition select_tensor_bpw (B_user rank : Z) (role : tensor_role) : Z :=
  if orb (negb (rank =? 2)) (is_important_role role)
  then M10_BPW
  else clamp_bpw B_user.

Record ptlf_disk_tensor : Type := mk_ptlf_disk_tensor {
  td_role : tensor_role;
  td_rank : Z;
  td_data : list (list Z)
}.

Definition ptlf_load_tensor (B_user : Z) (dt : ptlf_disk_tensor) : ptlf_quant_tensor :=
  let B := select_tensor_bpw B_user (td_rank dt) (td_role dt) in
  ptlf_tensor_quant B (td_data dt).

Theorem important_roles_always_m10 : forall B_user dt,
  is_important_role (td_role dt) = true ->
  qten_bpw (ptlf_load_tensor B_user dt) = M10_BPW.
Proof.
  intros B_user dt Himp. unfold ptlf_load_tensor, select_tensor_bpw; simpl.
  rewrite Himp, Bool.orb_true_r. reflexivity.
Qed.

Theorem non_2d_always_m10 : forall B_user dt,
  td_rank dt <> 2 ->
  qten_bpw (ptlf_load_tensor B_user dt) = M10_BPW.
Proof.
  intros B_user dt Hrk. unfold ptlf_load_tensor, select_tensor_bpw; simpl.
  replace (td_rank dt =? 2) with false by (symmetry; apply Z.eqb_neq; exact Hrk).
  reflexivity.
Qed.

Theorem linear2d_uses_user_bpw : forall B_user dt,
  2 <= B_user <= 8 ->
  td_rank dt = 2 ->
  td_role dt = RoleLinear2D ->
  qten_bpw (ptlf_load_tensor B_user dt) = B_user.
Proof.
  intros B_user dt HB Hrk Hrole.
  unfold ptlf_load_tensor, select_tensor_bpw; simpl.
  rewrite Hrk, Hrole; simpl.
  unfold clamp_bpw.
  destruct (Z.ltb_spec B_user 2); [lia|].
  destruct (Z.ltb_spec 8 B_user); lia.
Qed.

(* 4-row-interleaved cache-aligned block index for q8-style GEMM tiles *)
Definition repack_blk_idx (n_rows4 nb r b : Z) : Z :=
  if r <? n_rows4
  then ((Z.shiftr r 2) * nb + b) * 4 + Z.land r 3
  else n_rows4 * nb + (r - n_rows4) * nb + b.

Definition select_corr_k (enable_corr : bool) (B : Z) : Z :=
  if enable_corr && (B <=? 3) then 4 else 0.

Theorem repack_blk_idx_bounds : forall n_rows nb r b,
  0 <= r < n_rows ->
  0 <= b < nb ->
  let n_rows4 := (n_rows / 4) * 4 in
  0 <= repack_blk_idx n_rows4 nb r b < n_rows * nb.
Proof.
  intros n_rows nb r b Hr Hb n_rows4.
  unfold repack_blk_idx, n_rows4.
  assert (Hn4 : 0 <= (n_rows / 4) * 4 <= n_rows).
  { split; [apply Z.mul_nonneg_nonneg; [apply Z.div_pos|]; lia|].
    rewrite Z.mul_comm. apply Z.mul_div_le; lia. }
  destruct (Z.ltb_spec r ((n_rows / 4) * 4)) as [Hlt|Hge].
  - rewrite Z.shiftr_div_pow2 by lia. change (2 ^ 2) with 4.
    replace 3 with (Z.ones 2) by reflexivity.
    rewrite Z.land_ones by lia. change (2 ^ 2) with 4.
    pose proof (Z.div_mod r 4 ltac:(lia)) as Hdm.
    pose proof (Z.mod_pos_bound r 4 ltac:(lia)) as Hrm.
    assert (Hq0 : 0 <= r / 4) by (apply Z.div_pos; lia).
    assert (Hq1 : r / 4 < n_rows / 4) by (apply Z.div_lt_upper_bound; lia).
    nia.
  - nia.
Qed.
