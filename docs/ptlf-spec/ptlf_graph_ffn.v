(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_graph_ffn.v -- Feed-forward graph in PTLF integer ops only.      *)
(*                                                                       *)
(* The hidden state and every stored 1D tensor is an m7 vector:          *)
(* non-padded m32 blocks at B = 7 plus the shared B = 7 correction block *)
(* (ptlf_quant_act).  2D weights are ptlf_quant_tensor.                  *)
(*                                                                       *)
(* An m7 vector is never decoded: there is no inverse Hadamard.  It is   *)
(* read only by rotated-domain ops (add, scale, Parseval dot, mulmat).   *)
(* Elementwise ops run on the PTLF16 codes that mulmat gives, before the *)
(* result is packed to m7.                                               *)
(*                                                                       *)
(* Covers:                                                               *)
(*   1. m7 vector: pack, rotated-block shape                             *)
(*   2. Rotated-domain nodes: add, dot, RMS scale, mulmat                *)
(*   3. Shape theorems for the nodes                                     *)
(*   4. SwiGLU FFN graph                                                 *)
(* ===================================================================== *)

From Stdlib Require Import List ZArith Lia.
From PTLF Require Import ptlf_trib ptlf16 ptlf_hadamard ptlf_mformats ptlf_quant ptlf_ops.
Import ListNotations.

Open Scope Z_scope.

(* --------------------------------------------------------------------- *)
(* 1. m7 vector                                                          *)
(* --------------------------------------------------------------------- *)

Definition M7_BPW : Z := 7.

Definition m7_pack (v : list Z) : ptlf_quant_act :=
  ptlf_act_quant M7_BPW v.

(* Lengths of the rotated blocks. *)
Definition m7_shape (qa : ptlf_quant_act) : list nat :=
  map (@length Z) (p16_act_rot_coeffs qa).

Definition m7_len (qa : ptlf_quant_act) : nat :=
  fold_left Nat.add (m7_shape qa) 0%nat.

(* Same block layout as a packed vector of d values. *)
Definition m7_has_dim (d : nat) (qa : ptlf_quant_act) : Prop :=
  m7_shape qa = map (@length Z) (chunk32 (repeat 0 d)).

(* Quantize rotated blocks at B = 7 with the shared correction block. *)
Definition m7_of_rot (rots : list (list Z)) : ptlf_quant_act :=
  let q_blks := map (m32_quant_rot M7_BPW) rots in
  let rhat   := map (m32_dequant_rot M7_BPW) q_blks in
  let res    := map (fun '(a, b) => p16_vzip p16_sub a b) (combine rots rhat) in
  let n_cols := fold_left Nat.add (map (@length Z) rots) 0%nat in
  let corr   := m32_quant_rot CORR_BPW (mean_residual_vec n_cols res) in
  mk_ptlf_quant_act M7_BPW q_blks corr.

Definition rot_zip (f : Z -> Z -> Z) (rx ry : list (list Z)) : list (list Z) :=
  map (fun '(a, b) => p16_vzip f a b) (combine rx ry).

Definition rot_scale (c : Z) (rx : list (list Z)) : list (list Z) :=
  map (map (p16_mul c)) rx.

(* --------------------------------------------------------------------- *)
(* 2. Rotated-domain nodes                                               *)
(* --------------------------------------------------------------------- *)

Definition m7_add (x y : ptlf_quant_act) : ptlf_quant_act :=
  m32_rot_res_add M7_BPW x y.

(* <x, y> via Parseval on the rotated blocks. *)
Definition m7_dot (x y : ptlf_quant_act) : Z :=
  fold_left p16_add
    (map (fun '(a, b) => p16_parseval_block_dot a b)
         (combine (p16_act_rot_coeffs x) (p16_act_rot_coeffs y))) 0.

(* RMSNorm scale 1 / sqrt(mean(x^2) + eps) as one PTLF16 code.
   The norm gain is folded into the columns of the next weights. *)
Definition m7_rms_scale (eps : Z) (x : ptlf_quant_act) : Z :=
  let n := p16_of_pos_int (Z.of_nat (m7_len x)) in
  p16_rsqrt (p16_add (p16_div (m7_dot x x) n) eps).

(* s * (W x) as PTLF16 codes.  W (s x) = s (W x), so the normed vector
   is never built. *)
Definition p16_scaled_mulmat (s : Z) (W : ptlf_quant_tensor) (x : ptlf_quant_act) : list Z :=
  map (p16_mul s) (ptlf_mulmat W x).

Definition m7_mulmat (W : ptlf_quant_tensor) (x : ptlf_quant_act) : ptlf_quant_act :=
  m7_pack (ptlf_mulmat W x).

(* --------------------------------------------------------------------- *)
(* 3. Shape theorems                                                     *)
(* --------------------------------------------------------------------- *)

Lemma fold_add_ge_acc : forall l a, (a <= fold_left Nat.add l a)%nat.
Proof.
  induction l as [|n l IH]; intro a; cbn [fold_left]; [lia|].
  specialize (IH (a + n)%nat). lia.
Qed.

Lemma fold_add_ge_in : forall l a n,
  In n l -> (n <= fold_left Nat.add l a)%nat.
Proof.
  induction l as [|m l IH]; intros a n Hin; cbn [fold_left In] in *; [contradiction|].
  destruct Hin as [->|Hin].
  - pose proof (fold_add_ge_acc l (a + n)%nat). lia.
  - apply IH, Hin.
Qed.

Lemma chunk32_fuel_shape : forall fuel (u v : list Z),
  length u = length v ->
  map (@length Z) (chunk32_fuel fuel u) = map (@length Z) (chunk32_fuel fuel v).
Proof.
  induction fuel as [|f IH]; intros [|x u] [|y v] H;
    cbn [chunk32_fuel map]; cbn [length] in H; try discriminate; try reflexivity.
  f_equal.
  - rewrite !length_firstn. cbn [length]. lia.
  - apply IH. rewrite !length_skipn. cbn [length]. lia.
Qed.

(* The block layout depends on the length only. *)
Lemma chunk32_shape : forall u v : list Z,
  length u = length v ->
  map (@length Z) (chunk32 u) = map (@length Z) (chunk32 v).
Proof.
  intros u v H. unfold chunk32. rewrite H. apply chunk32_fuel_shape, H.
Qed.

Lemma chunk32_shape_le32 : forall v : list Z,
  Forall (fun n => (n <= 32)%nat) (map (@length Z) (chunk32 v)).
Proof.
  intro v. apply Forall_forall. intros n Hin.
  apply in_map_iff in Hin. destruct Hin as [b [<- Hin]].
  pose proof (chunk32_block_len v b Hin). lia.
Qed.

Lemma rot_zip_shape : forall f rx ry,
  map (@length Z) rx = map (@length Z) ry ->
  map (@length Z) (rot_zip f rx ry) = map (@length Z) rx.
Proof.
  intros f. unfold rot_zip.
  induction rx as [|a rx IH]; intros [|b ry] H; cbn [map combine] in *;
    try discriminate; [reflexivity|].
  injection H as H1 H2.
  f_equal; [apply p16_vzip_length, H1 | apply IH, H2].
Qed.

Lemma rot_scale_shape : forall c rx,
  map (@length Z) (rot_scale c rx) = map (@length Z) rx.
Proof.
  intros c rx. unfold rot_scale. rewrite map_map.
  apply map_ext. intro b. apply length_map.
Qed.

(* Blocks no longer than the correction block keep their length. *)
Lemma act_rot_shape : forall B rots corr,
  (forall b, In b rots -> (length b <= length (m32_qs corr))%nat) ->
  m7_shape (mk_ptlf_quant_act B (map (m32_quant_rot B) rots) corr)
  = map (@length Z) rots.
Proof.
  intros B rots corr H. unfold m7_shape, p16_act_rot_coeffs.
  cbv zeta. cbn [qact_bpw qact_blocks qact_corr].
  rewrite !map_map. apply map_ext_in. intros b Hin.
  rewrite add_rot_corr_length.
  - rewrite m32_dequant_rot_length, m32_quant_rot_length. reflexivity.
  - rewrite !m32_dequant_rot_length, m32_quant_rot_length. apply H, Hin.
Qed.

Theorem m7_pack_shape : forall v,
  m7_shape (m7_pack v) = map (@length Z) (chunk32 v).
Proof.
  intro v. unfold m7_pack, ptlf_act_quant. cbv zeta.
  rewrite act_rot_shape.
  - rewrite map_map. apply map_ext_in. intros b Hin.
    apply p16_block_rot_length.
    pose proof (chunk32_block_len v b Hin). lia.
  - intros b Hin. apply in_map_iff in Hin. destruct Hin as [blk [<- Hin]].
    rewrite m32_quant_rot_length, mean_residual_vec_len.
    pose proof (chunk32_block_len v blk Hin).
    pose proof (chunk32_fuel_ub_row (length v) v blk Hin).
    rewrite p16_block_rot_length by lia. unfold corr_len. lia.
Qed.

Theorem m7_of_rot_shape : forall rots,
  Forall (fun n => (n <= 32)%nat) (map (@length Z) rots) ->
  m7_shape (m7_of_rot rots) = map (@length Z) rots.
Proof.
  intros rots H. unfold m7_of_rot. cbv zeta.
  apply act_rot_shape. intros b Hin.
  rewrite m32_quant_rot_length, mean_residual_vec_len.
  assert (H32 : (length b <= 32)%nat).
  { rewrite Forall_forall in H. apply H, in_map, Hin. }
  pose proof (fold_add_ge_in (map (@length Z) rots) 0%nat (length b)
                (in_map _ _ _ Hin)).
  unfold corr_len. lia.
Qed.

Theorem m7_add_of_rot : forall x y,
  m7_add x y
  = m7_of_rot (rot_zip p16_add (p16_act_rot_coeffs x) (p16_act_rot_coeffs y)).
Proof. reflexivity. Qed.

Theorem m7_pack_has_dim : forall v, m7_has_dim (length v) (m7_pack v).
Proof.
  intro v. unfold m7_has_dim. rewrite m7_pack_shape.
  apply chunk32_shape. rewrite repeat_length. reflexivity.
Qed.

Theorem m7_of_rot_has_dim : forall d rots,
  map (@length Z) rots = map (@length Z) (chunk32 (repeat 0 d)) ->
  m7_has_dim d (m7_of_rot rots).
Proof.
  intros d rots H. unfold m7_has_dim.
  rewrite m7_of_rot_shape; [exact H|].
  rewrite H. apply chunk32_shape_le32.
Qed.

Theorem m7_add_has_dim : forall d x y,
  m7_has_dim d x -> m7_has_dim d y -> m7_has_dim d (m7_add x y).
Proof.
  intros d x y Hx Hy. rewrite m7_add_of_rot.
  apply m7_of_rot_has_dim.
  unfold m7_has_dim, m7_shape in *.
  rewrite rot_zip_shape; [exact Hx | rewrite Hx, Hy; reflexivity].
Qed.

Lemma fold_add_shape : forall bs : list (list Z),
  fold_left Nat.add (map (@length Z) bs) 0%nat = length (concat bs).
Proof.
  assert (G : forall (bs : list (list Z)) a,
            fold_left Nat.add (map (@length Z) bs) a = (a + length (concat bs))%nat).
  { induction bs as [|b bs IH]; intro a; cbn [map fold_left concat length]; [lia|].
    rewrite IH, length_app. lia. }
  intro bs. apply G.
Qed.

(* The element count is read from the block layout, with no decode. *)
Theorem m7_has_dim_len : forall d x, m7_has_dim d x -> m7_len x = d.
Proof.
  intros d x H. unfold m7_len. rewrite H.
  rewrite fold_add_shape, concat_chunk32. apply repeat_length.
Qed.

Theorem p16_scaled_mulmat_length : forall s W x,
  length (p16_scaled_mulmat s W x) = length (qten_rows W).
Proof.
  intros. unfold p16_scaled_mulmat. rewrite length_map. apply ptlf_mulmat_length.
Qed.

Theorem m7_mulmat_has_dim : forall W x,
  m7_has_dim (length (qten_rows W)) (m7_mulmat W x).
Proof.
  intros W x. unfold m7_mulmat.
  pose proof (m7_pack_has_dim (ptlf_mulmat W x)) as P.
  rewrite ptlf_mulmat_length in P. exact P.
Qed.

(* --------------------------------------------------------------------- *)
(* 4. FFN graph                                                          *)
(* --------------------------------------------------------------------- *)

Record ffn_params : Type := mk_ffn_params {
  ffn_eps  : Z;
  ffn_gate : ptlf_quant_tensor;
  ffn_up   : ptlf_quant_tensor;
  ffn_down : ptlf_quant_tensor
}.

(* x + W_down (silu(W_gate h) * (W_up h)), h = rmsnorm(x).
   SwiGLU runs on the mulmat output codes; x is never decoded. *)
Definition ffn_swiglu (p : ffn_params) (x : ptlf_quant_act) : ptlf_quant_act :=
  let s := m7_rms_scale (ffn_eps p) x in
  let g := p16_scaled_mulmat s (ffn_gate p) x in
  let u := p16_scaled_mulmat s (ffn_up p) x in
  let a := m7_pack (p16_vzip p16_swiglu g u) in
  m7_add x (m7_mulmat (ffn_down p) a).

Theorem ffn_swiglu_has_dim : forall d p x,
  m7_has_dim d x ->
  length (qten_rows (ffn_down p)) = d ->
  m7_has_dim d (ffn_swiglu p x).
Proof.
  intros d p x Hx Hd. unfold ffn_swiglu. cbv zeta.
  apply m7_add_has_dim; [exact Hx|].
  rewrite <- Hd. apply m7_mulmat_has_dim.
Qed.

(* VM check: 2-wide SwiGLU FFN with identity weights. *)
Example ffn_swiglu_exec :
  let I2 := ptlf_tensor_quant 7 [[ONE16; 0]; [0; ONE16]] in
  let x  := m7_pack [ONE16; SIGN16 + ONE16] in
  m7_shape (ffn_swiglu (mk_ffn_params 1 I2 I2 I2) x) = [2%nat].
Proof. vm_compute. reflexivity. Qed.

(* Fused single-pass Gate + Up + GLU (SwiGLU / GeGLU) over shared x_m7. *)
Definition ffn_glu_fused (f : Z -> Z -> Z) (s : Z)
    (Wg Wu : ptlf_quant_tensor) (x : ptlf_quant_act) : list Z :=
  map (fun '(rg, ru) =>
         f (p16_mul s (ptlf_mulmat_row (qten_bpw Wg) (qten_scale Wg) rg x))
           (p16_mul s (ptlf_mulmat_row (qten_bpw Wu) (qten_scale Wu) ru x)))
      (combine (qten_rows Wg) (qten_rows Wu)).

(* Bit-for-bit equivalence: fusing Gate, Up, and GLU into one pass over x_m7
   eliminates two intermediate tensors and two barriers with zero change to outputs. *)
Theorem ffn_glu_fused_eq : forall f s Wg Wu x,
  p16_vzip f (p16_scaled_mulmat s Wg x) (p16_scaled_mulmat s Wu x) =
  ffn_glu_fused f s Wg Wu x.
Proof.
  intros f s Wg Wu x.
  unfold p16_scaled_mulmat, ptlf_mulmat, ffn_glu_fused.
  generalize (qten_rows Wu). induction (qten_rows Wg) as [|rg rgs IH]; intros [|ru rus];
    simpl; try reflexivity.
  f_equal. apply IH.
Qed.

(* 4-row tiled FFN Gate+Up+GLU (handles arbitrary row counts including tails < 4) *)
Fixpoint ffn_glu_tile4_pairs (f : Z -> Z -> Z) (s bw_g sc_g bw_u sc_u : Z)
    (x : ptlf_quant_act) (pairs : list (ptlf_quant_row * ptlf_quant_row)) : list Z :=
  match pairs with
  | (rg0, ru0) :: (rg1, ru1) :: (rg2, ru2) :: (rg3, ru3) :: tl =>
      f (p16_mul s (ptlf_mulmat_row bw_g sc_g rg0 x)) (p16_mul s (ptlf_mulmat_row bw_u sc_u ru0 x)) ::
      f (p16_mul s (ptlf_mulmat_row bw_g sc_g rg1 x)) (p16_mul s (ptlf_mulmat_row bw_u sc_u ru1 x)) ::
      f (p16_mul s (ptlf_mulmat_row bw_g sc_g rg2 x)) (p16_mul s (ptlf_mulmat_row bw_u sc_u ru2 x)) ::
      f (p16_mul s (ptlf_mulmat_row bw_g sc_g rg3 x)) (p16_mul s (ptlf_mulmat_row bw_u sc_u ru3 x)) ::
      ffn_glu_tile4_pairs f s bw_g sc_g bw_u sc_u x tl
  | (rg0, ru0) :: tl =>
      f (p16_mul s (ptlf_mulmat_row bw_g sc_g rg0 x)) (p16_mul s (ptlf_mulmat_row bw_u sc_u ru0 x)) ::
      ffn_glu_tile4_pairs f s bw_g sc_g bw_u sc_u x tl
  | [] => []
  end.

Definition ffn_glu_fused_tile4 (f : Z -> Z -> Z) (s : Z)
    (Wg Wu : ptlf_quant_tensor) (x : ptlf_quant_act) : list Z :=
  ffn_glu_tile4_pairs f s (qten_bpw Wg) (qten_scale Wg) (qten_bpw Wu) (qten_scale Wu)
    x (combine (qten_rows Wg) (qten_rows Wu)).

Lemma ffn_glu_tile4_pairs_eq : forall f s bw_g sc_g bw_u sc_u x l,
  ffn_glu_tile4_pairs f s bw_g sc_g bw_u sc_u x l =
  map (fun '(rg, ru) =>
         f (p16_mul s (ptlf_mulmat_row bw_g sc_g rg x))
           (p16_mul s (ptlf_mulmat_row bw_u sc_u ru x))) l.
Proof.
  intros f s bw_g sc_g bw_u sc_u x.
  fix IH 1. intros [|[rg0 ru0] l1]; [reflexivity |].
  destruct l1 as [|[rg1 ru1] l2]; [reflexivity |].
  destruct l2 as [|[rg2 ru2] l3]; [reflexivity |].
  destruct l3 as [|[rg3 ru3] l4]; [reflexivity |].
  simpl. repeat f_equal. apply IH.
Qed.

Theorem ffn_glu_fused_tile4_eq : forall f s Wg Wu x,
  ffn_glu_fused_tile4 f s Wg Wu x = ffn_glu_fused f s Wg Wu x.
Proof.
  intros f s Wg Wu x.
  unfold ffn_glu_fused_tile4, ffn_glu_fused.
  apply ffn_glu_tile4_pairs_eq.
Qed.

(* Rule 2: Fused Gate + Up + SwiGLU/GeGLU + m7 pack (eliminates intermediate n_ff buffer) *)
Definition ffn_glu_pack_fused (f : Z -> Z -> Z) (s : Z)
    (Wg Wu : ptlf_quant_tensor) (x : ptlf_quant_act) : ptlf_quant_act :=
  m7_pack (ffn_glu_fused_tile4 f s Wg Wu x).

Theorem ffn_glu_pack_fused_eq : forall f s Wg Wu x,
  ffn_glu_pack_fused f s Wg Wu x =
  m7_pack (p16_vzip f (p16_scaled_mulmat s Wg x) (p16_scaled_mulmat s Wu x)).
Proof.
  intros f s Wg Wu x.
  unfold ffn_glu_pack_fused.
  rewrite ffn_glu_fused_tile4_eq, <- ffn_glu_fused_eq.
  reflexivity.
Qed.

(* Rule 3: Fused GEMM + rotated residual add (eliminates delta_p16 buffer write/read) *)
Definition gemm_res_add_fused (W : ptlf_quant_tensor) (x_in x_res : ptlf_quant_act) : ptlf_quant_act :=
  m7_add x_res (m7_pack (ptlf_mulmat W x_in)).

Theorem gemm_res_add_fused_has_dim : forall d W x_in x_res,
  m7_has_dim d x_res ->
  length (qten_rows W) = d ->
  m7_has_dim d (gemm_res_add_fused W x_in x_res).
Proof.
  intros d W x_in x_res Hres Hlen.
  unfold gemm_res_add_fused.
  apply m7_add_has_dim; [exact Hres |].
  rewrite <- Hlen.
  unfold ptlf_mulmat.
  rewrite <- (length_map (fun r => ptlf_mulmat_row (qten_bpw W) (qten_scale W) r x_in) (qten_rows W)).
  apply m7_pack_has_dim.
Qed.
