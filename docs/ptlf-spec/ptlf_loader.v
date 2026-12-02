(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_loader.v -- Custom PTLF16-on-disk -> m7 / mB loader policy.      *)
(*                                                                       *)
(* Canonical on-disk format: GGML_TYPE_PTLF16 (no f32 tensors on disk).  *)
(* On load, tensors are packed into rotated m32 format in memory:        *)
(*   - m7 (B = 7) is forced for all important tensors:                   *)
(*       1D (norms/biases), 3D/4D, AltUp, MoE, Embed, LMHead, LoRA       *)
(*   - User-selected B in {2..7} is used for all other 2D linear weights.*)
(* ===================================================================== *)

From Stdlib Require Import List ZArith Lia.
From PTLF Require Import ptlf_trib ptlf16 ptlf_mformats ptlf_quant ptlf_graph_ffn.
Import ListNotations.

Open Scope Z_scope.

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
  if B <? 2 then 2 else if 7 <? B then 7 else B.

(* Select target m-format bit-width:
   - Any non-2D tensor (1D, 3D, 4D) or important role -> M7_BPW (7)
   - Otherwise (2D standard linear weight) -> clamp_bpw B_user in [2..7]. *)
Definition select_tensor_bpw (B_user rank : Z) (role : tensor_role) : Z :=
  if orb (negb (rank =? 2)) (is_important_role role)
  then M7_BPW
  else clamp_bpw B_user.

(* Canonical on-disk PTLF16 tensor descriptor + payload. *)
Record ptlf_disk_tensor : Type := mk_ptlf_disk_tensor {
  td_role : tensor_role;
  td_rank : Z;
  td_data : list (list Z)
}.

(* Custom loader: packs canonical PTLF16 disk tensor into rotated m32. *)
Definition ptlf_load_tensor (B_user : Z) (dt : ptlf_disk_tensor) : ptlf_quant_tensor :=
  let B := select_tensor_bpw B_user (td_rank dt) (td_role dt) in
  ptlf_tensor_quant B (td_data dt).

(* --------------------------------------------------------------------- *)
(* Loader Policy Theorems                                                *)
(* --------------------------------------------------------------------- *)

Theorem important_roles_always_m7 : forall B_user dt,
  is_important_role (td_role dt) = true ->
  qten_bpw (ptlf_load_tensor B_user dt) = M7_BPW.
Proof.
  intros B_user dt Himp. unfold ptlf_load_tensor, select_tensor_bpw; simpl.
  rewrite Himp, Bool.orb_true_r. reflexivity.
Qed.

Theorem non_2d_always_m7 : forall B_user dt,
  td_rank dt <> 2 ->
  qten_bpw (ptlf_load_tensor B_user dt) = M7_BPW.
Proof.
  intros B_user dt Hrk. unfold ptlf_load_tensor, select_tensor_bpw; simpl.
  replace (td_rank dt =? 2) with false by (symmetry; apply Z.eqb_neq; exact Hrk).
  reflexivity.
Qed.

Theorem linear2d_uses_user_bpw : forall B_user dt,
  2 <= B_user <= 7 ->
  td_rank dt = 2 ->
  td_role dt = RoleLinear2D ->
  qten_bpw (ptlf_load_tensor B_user dt) = B_user.
Proof.
  intros B_user dt HB Hrk Hrole.
  unfold ptlf_load_tensor, select_tensor_bpw; simpl.
  rewrite Hrk, Hrole; simpl.
  unfold clamp_bpw.
  destruct (Z.ltb_spec B_user 2); [lia|].
  destruct (Z.ltb_spec 7 B_user); lia.
Qed.

Theorem ptlf_load_valid_bpw : forall B_user dt,
  valid_bpw (qten_bpw (ptlf_load_tensor B_user dt)).
Proof.
  intros B_user dt. unfold ptlf_load_tensor, select_tensor_bpw, valid_bpw, M7_BPW; simpl.
  destruct (orb (negb (td_rank dt =? 2)) (is_important_role (td_role dt))); [lia|].
  unfold clamp_bpw.
  destruct (Z.ltb_spec B_user 2); [lia|].
  destruct (Z.ltb_spec 7 B_user); lia.
Qed.

Theorem ptlf_load_roundtrip_shape : forall B_user dt,
  length (ptlf_tensor_dequant (ptlf_load_tensor B_user dt)) = length (td_data dt) /\
  map (@length Z) (ptlf_tensor_dequant (ptlf_load_tensor B_user dt))
  = map (@length Z) (td_data dt).
Proof.
  intros B_user dt. unfold ptlf_load_tensor.
  apply ptlf_tensor_roundtrip_shape.
Qed.
