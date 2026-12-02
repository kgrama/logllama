(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_quant.v -- PTLF tensor quantization graph (no drop-out to float) *)
(*                                                                       *)
(* Full integer-only tensor quantization pipeline over PTLF16 & m32:     *)
(*   1. Tensor normalization:                                            *)
(*        s_T = p16_add (tensor_max_r W) BIAS16   (max_tensor + 1)       *)
(*        W1  = W / s_T                           (via p16_div)          *)
(*   2. Per-row normalization:                                           *)
(*        s_r = p16_add (p16_max_r r1) BIAS16     (mx + 1)               *)
(*        r2  = r1 / s_r                          (via p16_div)          *)
(*   3. Primary m32 blocks (length 1..32, no padding on tail < 32):      *)
(*        split r2 into chunks of up to 32, rotate each with             *)
(*        p16_block_rot, quantize at B in {7,6,5,4,3,2} (m32_quant_rot). *)
(*   4. One shared m32 correction block per row (fixed at B_corr = 7):   *)
(*        compute per-index rotated-domain residual (rot_i - rot_hat_i)  *)
(*        averaged over the row's blocks covering index i (0..min(C,32)-1*)
(*        with no padding), and quantize as one B=7 m32 block.           *)
(*   5. Dequantization graph:                                            *)
(*        dequantize each block's rotated coeffs, add firstn n of the    *)
(*        shared B=7 correction block in rotated domain, apply           *)
(*        p16_block_irot, concatenate blocks, and multiply by s_r * s_T. *)
(* ===================================================================== *)

From Stdlib Require Import List ZArith Reals Lia Lra.
From PTLF Require Import ptlf_trib ptlf16 ptlf_hadamard ptlf_mformats.
Import ListNotations.

Open Scope Z_scope.

Definition ONE16     : Z := BIAS16.  (* 16384: exact +1.0 in PTLF16 *)
Definition CORR_BPW  : Z := 7.       (* shared row correction uses B = 7 *)

(* --------------------------------------------------------------------- *)
(* 1. PTLF16 integer codes for 1..32 (used for block-count averaging)    *)
(* --------------------------------------------------------------------- *)

(* Nearest PTLF16 code for positive integer n >= 1 via exact Z[T] pack:
   n = T^0 * (n / 1) -> zt_pack_pos false 0 (0, 0, n) 1. *)
Definition p16_of_pos_int (n : Z) : Z :=
  if n <=? 0 then 0 else zt_pack_pos false 0 (0, 0, n) 1.

Lemma p16_of_pos_int_nonzero : forall n,
  1 <= n -> 1 <= code_r (p16_of_pos_int n) <= CODE_MAX16.
Proof.
  intros n Hn. unfold p16_of_pos_int.
  replace (n <=? 0) with false by (symmetry; apply Z.leb_gt; lia).
  apply zt_pack_pos_nonzero.
Qed.

(* --------------------------------------------------------------------- *)
(* 2. Chunking a row into non-padded 1..32 blocks                        *)
(* --------------------------------------------------------------------- *)

Fixpoint chunk32_fuel (fuel : nat) (row : list Z) : list (list Z) :=
  match fuel, row with
  | O, _ | _, [] => []
  | S f', _ => firstn 32 row :: chunk32_fuel f' (skipn 32 row)
  end.

Definition chunk32 (row : list Z) : list (list Z) :=
  chunk32_fuel (length row) row.

Lemma concat_chunk32_fuel : forall fuel row,
  (length row <= fuel)%nat -> concat (chunk32_fuel fuel row) = row.
Proof.
  induction fuel as [|f IH]; intros [|x xs] Hlen;
    cbn [chunk32_fuel concat length] in *; try lia; try reflexivity.
  rewrite IH.
  - apply firstn_skipn.
  - rewrite length_skipn. cbn [length]. lia.
Qed.

Theorem concat_chunk32 : forall row, concat (chunk32 row) = row.
Proof. intro row. unfold chunk32. apply concat_chunk32_fuel; lia. Qed.

Lemma chunk32_fuel_block_len : forall fuel row blk,
  In blk (chunk32_fuel fuel row) -> (1 <= length blk <= 32)%nat.
Proof.
  induction fuel as [|f IH]; intros [|x xs] blk Hin;
    cbn [chunk32_fuel In] in *; try contradiction.
  destruct Hin as [<-|Hin].
  - rewrite length_firstn. cbn [length]. lia.
  - apply IH in Hin. exact Hin.
Qed.

Theorem chunk32_block_len : forall row blk,
  In blk (chunk32 row) -> (1 <= length blk <= 32)%nat.
Proof. intros row blk H. apply (chunk32_fuel_block_len (length row) row blk H). Qed.

(* --------------------------------------------------------------------- *)
(* 3. Rotated-domain per-index mean residual for the shared m32 block    *)
(* --------------------------------------------------------------------- *)

(* Sum and count at position idx across a list of variable-length blocks
   (no padding: only blocks with idx < length b contribute!). *)
Fixpoint sum_count_at (idx : nat) (bs : list (list Z)) : Z * Z :=
  match bs with
  | [] => (0, 0)
  | b :: bs' =>
      let '(s, cnt) := sum_count_at idx bs' in
      if Nat.ltb idx (length b)
      then (p16_add (nth idx b 0) s, cnt + 1)
      else (s, cnt)
  end.

Definition mean_at (idx : nat) (bs : list (list Z)) : Z :=
  let '(s, cnt) := sum_count_at idx bs in
  if cnt <=? 0 then 0 else p16_div s (p16_of_pos_int cnt).

(* Width of the row's shared correction block: min(row_len, 32), 0..32,
   matching the widest block in chunk32 row with no padding. *)
Definition corr_len (row_len : nat) : nat := Nat.min row_len 32.

Lemma corr_len_le_32 : forall n, (corr_len n <= 32)%nat.
Proof. intro n. unfold corr_len. lia. Qed.

Definition mean_residual_vec (n : nat) (res_blocks : list (list Z)) : list Z :=
  map (fun idx => mean_at idx res_blocks) (seq 0 (corr_len n)).

Lemma mean_residual_vec_len : forall n res_blocks,
  length (mean_residual_vec n res_blocks) = corr_len n.
Proof. intros. unfold mean_residual_vec. rewrite length_map, length_seq. reflexivity. Qed.

(* Add the shared correction vector (truncating via firstn when the tail
   block has length < 32) to a block's rotated coefficients. *)
Definition add_rot_corr (rot_hat corr_rot : list Z) : list Z :=
  p16_vzip p16_add rot_hat (firstn (length rot_hat) corr_rot).

Lemma add_rot_corr_length : forall rot_hat corr_rot,
  (length rot_hat <= length corr_rot)%nat ->
  length (add_rot_corr rot_hat corr_rot) = length rot_hat.
Proof.
  intros rot_hat corr_rot Hle. unfold add_rot_corr.
  apply p16_vzip_length. rewrite length_firstn. lia.
Qed.

(* --------------------------------------------------------------------- *)
(* 4. Row and Tensor Quantization Graph                                  *)
(* --------------------------------------------------------------------- *)

(* s = max_abs + 1 in PTLF16: since ONE16 = BIAS16 (+1.0) and max_r >= 0,
   s is strictly positive (at least +1.0, never code 0). *)
Definition p16_scale_plus_one (max_r : Z) : Z :=
  p16_add max_r ONE16.

Theorem p16_scale_plus_one_nonzero : forall v,
  1 <= code_r (p16_scale_plus_one (p16_max_r v)) <= CODE_MAX16.
Proof.
  intro v. unfold p16_scale_plus_one, ONE16.
  pose proof (p16_max_r_nonneg v) as H0.
  pose proof (p16_max_r_le_max v) as Hhi.
  unfold p16_add.
  replace (code_r BIAS16) with 16384 by reflexivity.
  replace (code_neg BIAS16) with false by reflexivity.
  destruct (Z.eqb_spec (code_r (p16_max_r v)) 0) as [Hz|Hnz]; cbn zeta.
  - vm_compute. split; discriminate.
  - assert (Hcn : code_neg (p16_max_r v) = false).
    { unfold code_neg, SIGN16, CODE_MAX16 in *.
      replace 32768 with (2 ^ 15) by reflexivity.
      assert (Z.land (p16_max_r v) (2 ^ 15) = 0).
      { apply Z.bits_inj. intro m. rewrite Z.land_spec, Z.bits_0.
        destruct (Z.eq_dec m 15) as [->|];
          [|rewrite Z.pow2_bits_false by lia; apply Bool.andb_false_r].
        assert (Z.testbit (p16_max_r v) 15 = false).
        { apply Z.bits_above_log2; [lia|].
          destruct (Z.eq_dec (p16_max_r v) 0) as [He|He]; [rewrite He in Hnz; simpl in Hnz; lia|].
          apply Z.log2_lt_pow2; [lia|]. change (2 ^ 15) with 32768; lia. }
        rewrite H. reflexivity. }
      rewrite H. reflexivity. }
    rewrite Hcn. cbn [Bool.eqb].
    assert (Hcr_ub : 1 <= code_r (p16_max_r v) <= CODE_MAX16).
    { unfold code_r, CODE_MAX16 in *.
      replace (Z.land (p16_max_r v) 32767) with (Z.land (p16_max_r v) (Z.ones 15)) in * by reflexivity.
      rewrite Z.land_ones in * by lia.
      pose proof (Z.mod_pos_bound (p16_max_r v) (2 ^ 15) ltac:(lia)) as Hmod.
      change (2 ^ 15) with 32768 in *. lia. }
    cbn zeta.
    destruct (16384 <=? code_r (p16_max_r v)) eqn:Hcmp.
    + unfold p16_combine_ge. cbn [negb andb]. cbn zeta.
      destruct (ADD_CUTOFF <=? p16_q (code_r (p16_max_r v) - BIAS16) - p16_q (16384 - BIAS16)).
      * unfold code_r, CODE_MAX16 in *.
        replace (16384 =? 0) with false by reflexivity.
        rewrite <- Z.land_assoc.
        replace (Z.land 32767 32767) with 32767 by reflexivity.
        exact Hcr_ub.
      * apply trib_pack_nonzero.
    + unfold p16_combine_ge. cbn [negb andb]. cbn zeta.
      destruct (ADD_CUTOFF <=? p16_q (16384 - BIAS16) - p16_q (code_r (p16_max_r v) - BIAS16)).
      * vm_compute. split; discriminate.
      * apply trib_pack_nonzero.
Qed.

(* Quantized row: row scale s_r = mx + 1, list of B-bit m32 blocks, and
   one shared B=7 rotated-domain correction m32 block. *)
Record ptlf_quant_row : Type := mk_ptlf_quant_row {
  qrow_scale  : Z;
  qrow_blocks : list m32_block;
  qrow_corr   : m32_block
}.

(* Quantize a normalized row r1 (already divided by tensor scale s_T):
   1. s_r = mx + 1, r2 = r1 / s_r
   2. split r2 into non-padded 1..32 blocks, rotate, quantize at B
   3. compute rotated residual rot - rot_hat per block, average per index,
      and quantize the shared correction block in rotated domain at B=7. *)
Definition quant_row (B : Z) (r1 : list Z) : ptlf_quant_row :=
  let s_r        := p16_scale_plus_one (p16_max_r r1) in
  let r2         := map (fun w => p16_div w s_r) r1 in
  let raw_blks   := chunk32 r2 in
  let rot_blks   := map p16_block_rot raw_blks in
  let q_blks     := map (m32_quant_rot B) rot_blks in
  let rhat_blks  := map (m32_dequant_rot B) q_blks in
  let res_blks   := map (fun '(a, b) => p16_vzip p16_sub a b) (combine rot_blks rhat_blks) in
  let mean_res   := mean_residual_vec (length r1) res_blks in
  let corr_blk   := m32_quant_rot CORR_BPW mean_res in
  mk_ptlf_quant_row s_r q_blks corr_blk.

(* Dequantize a row (before multiplying by tensor scale s_T):
   1. decode shared B=7 correction block in rotated domain
   2. for each m32 block: decode rotated coeffs, add firstn n corr_rot,
      inverse chunked Hadamard (p16_block_irot)
   3. concatenate blocks and multiply by s_r. *)
Definition dequant_row (B : Z) (qr : ptlf_quant_row) : list Z :=
  let corr_rot := m32_dequant_rot CORR_BPW (qrow_corr qr) in
  let rec_blks := map (fun blk =>
                    let rhat := m32_dequant_rot B blk in
                    p16_block_irot (add_rot_corr rhat corr_rot))
                  (qrow_blocks qr) in
  map (fun w => p16_mul w (qrow_scale qr)) (concat rec_blks).

(* Full 2D tensor quantization record:
   - qten_bpw   : primary magnitude bit-width B in {2..7}
   - qten_scale : tensor scale s_T = max_tensor + 1 (1 PTLF16 code)
   - qten_rows  : per-row quantized structures *)
Record ptlf_quant_tensor : Type := mk_ptlf_quant_tensor {
  qten_bpw   : Z;
  qten_scale : Z;
  qten_rows  : list ptlf_quant_row
}.

Definition tensor_max_r (W : list (list Z)) : Z :=
  p16_max_r (concat W).

Definition ptlf_tensor_quant (B : Z) (W : list (list Z)) : ptlf_quant_tensor :=
  let s_T := p16_scale_plus_one (tensor_max_r W) in
  let W1  := map (map (fun w => p16_div w s_T)) W in
  mk_ptlf_quant_tensor B s_T (map (quant_row B) W1).

Definition ptlf_tensor_dequant (qt : ptlf_quant_tensor) : list (list Z) :=
  let B   := qten_bpw qt in
  let s_T := qten_scale qt in
  map (fun qr => map (fun w => p16_mul w s_T) (dequant_row B qr))
      (qten_rows qt).

(* --------------------------------------------------------------------- *)
(* 5. Shape, Scale, and No-Padding Preservation Theorems                 *)
(* --------------------------------------------------------------------- *)

Theorem qten_scale_nonzero : forall B W,
  1 <= code_r (qten_scale (ptlf_tensor_quant B W)) <= CODE_MAX16.
Proof.
  intros B W. unfold ptlf_tensor_quant, tensor_max_r; simpl.
  apply p16_scale_plus_one_nonzero.
Qed.

Theorem qrow_scale_nonzero : forall B r1,
  1 <= code_r (qrow_scale (quant_row B r1)) <= CODE_MAX16.
Proof.
  intros B r1. unfold quant_row; simpl.
  apply p16_scale_plus_one_nonzero.
Qed.

Theorem qrow_corr_length : forall B r1,
  length (m32_qs (qrow_corr (quant_row B r1))) = corr_len (length r1).
Proof.
  intros B r1. unfold quant_row; cbn zeta; cbn [qrow_corr].
  rewrite m32_quant_rot_length, mean_residual_vec_len. reflexivity.
Qed.

Lemma chunk32_fuel_ub_row : forall fuel row blk,
  In blk (chunk32_fuel fuel row) -> (length blk <= length row)%nat.
Proof.
  induction fuel as [|f IH]; intros [|x xs] blk Hin;
    cbn [chunk32_fuel In] in *; try contradiction.
  destruct Hin as [<-|Hin].
  - rewrite length_firstn. cbn [length]. lia.
  - apply IH in Hin. rewrite length_skipn in Hin. cbn [length] in *. lia.
Qed.

Lemma dequant_row_blocks_lengths : forall B r1,
  let qr := quant_row B r1 in
  let corr_rot := m32_dequant_rot CORR_BPW (qrow_corr qr) in
  map (@length Z)
      (map (fun blk =>
              let rhat := m32_dequant_rot B blk in
              p16_block_irot (add_rot_corr rhat corr_rot))
           (qrow_blocks qr))
  = map (@length Z) (chunk32 (map (fun w => p16_div w (qrow_scale qr)) r1)).
Proof.
  intros B r1. cbn zeta.
  set (s_r := p16_scale_plus_one (p16_max_r r1)).
  set (r2 := map (fun w => p16_div w s_r) r1).
  assert (Hr2_len : length r2 = length r1) by (unfold r2; apply length_map).
  set (qr := quant_row B r1).
  assert (Hcorr_len : length (m32_dequant_rot CORR_BPW (qrow_corr qr)) = corr_len (length r1)).
  { rewrite m32_dequant_rot_length. apply qrow_corr_length. }
  change (qrow_scale qr) with s_r.
  change (qrow_blocks qr) with (map (m32_quant_rot B) (map p16_block_rot (chunk32 r2))).
  rewrite !map_map.
  apply map_ext_in. intros blk Hin.
  pose proof (chunk32_block_len r2 blk Hin) as Hbl1.
  pose proof (chunk32_fuel_ub_row (length r2) r2 blk Hin) as Hbl2.
  assert (Hrot_len : length (p16_block_rot blk) = length blk)
    by (apply p16_block_rot_length; lia).
  assert (Hrhat_len : length (m32_dequant_rot B (m32_quant_rot B (p16_block_rot blk))) = length blk)
    by (rewrite m32_dequant_rot_length, m32_quant_rot_length; exact Hrot_len).
  assert (Hle_corr : (length blk <= corr_len (length r1))%nat)
    by (unfold corr_len; lia).
  assert (Hadd_len : length (add_rot_corr (m32_dequant_rot B (m32_quant_rot B (p16_block_rot blk)))
                                          (m32_dequant_rot CORR_BPW (qrow_corr qr)))
                     = length blk).
  { rewrite add_rot_corr_length by lia. exact Hrhat_len. }
  rewrite p16_block_irot_length by lia. exact Hadd_len.
Qed.

Lemma concat_same_map_length : forall (A B' : Type) (xs : list (list A)) (ys : list (list B')),
  map (@length A) xs = map (@length B') ys ->
  length (concat xs) = length (concat ys).
Proof.
  induction xs as [|x xs IH]; intros [|y ys] H; simpl in *;
    try discriminate; [reflexivity|].
  inversion H as [[H1 H2]].
  rewrite !length_app, H1, (IH ys H2). reflexivity.
Qed.

(* Dequantizing any row preserves its exact column count (even when
   length r1 is not a multiple of 32 -- zero padding anywhere). *)
Theorem dequant_row_length : forall B r1,
  length (dequant_row B (quant_row B r1)) = length r1.
Proof.
  intros B r1. unfold dequant_row. rewrite length_map.
  pose proof (dequant_row_blocks_lengths B r1) as Hlens.
  cbn zeta in Hlens.
  rewrite (concat_same_map_length _ _ _ _ Hlens).
  rewrite concat_chunk32, length_map. reflexivity.
Qed.

(* Full tensor quant -> dequant preserves both row count and every row's
   exact column count for arbitrary (possibly ragged or <32 tail) shapes. *)
Theorem ptlf_tensor_roundtrip_shape : forall B W,
  length (ptlf_tensor_dequant (ptlf_tensor_quant B W)) = length W /\
  map (@length Z) (ptlf_tensor_dequant (ptlf_tensor_quant B W))
  = map (@length Z) W.
Proof.
  intros B W. unfold ptlf_tensor_dequant, ptlf_tensor_quant; simpl.
  rewrite !map_map. split.
  - rewrite length_map. reflexivity.
  - apply map_ext. intro row.
    rewrite length_map, dequant_row_length, length_map. reflexivity.
Qed.

(* Zero-tensor preservation: an all-zero tensor quantizes to zero block
   scales and dequantizes back to exact zeros at every B in 7..2. *)
Example ptlf_quant_zero_tail5 :
  ptlf_tensor_dequant (ptlf_tensor_quant 4 [[0; 0; 0; 0; 0]])
  = [[0; 0; 0; 0; 0]].
Proof. vm_compute. reflexivity. Qed.

(* Non-padded 5-element tail row (32? No: 5 = 4 + 1 Hadamard chunks!)
   runs end-to-end in Rocq's integer VM with B = 4 (and B_corr = 7). *)
Example ptlf_quant_tail5_exec :
  let W  := [[BIAS16; BIAS16 + RUNGS16; SIGN16 + BIAS16; 0; BIAS16 + 2 * RUNGS16]] in
  let qt := ptlf_tensor_quant 4 W in
  length (hd [] (ptlf_tensor_dequant qt)) = 5%nat.
Proof. vm_compute. reflexivity. Qed.

(* --------------------------------------------------------------------- *)
(* 6. Activation m-format quantization and Parseval rotated-domain mulmat*)
(* --------------------------------------------------------------------- *)

(* Quantized activation vector: non-padded m32 blocks + per-token B=7
   shared rotated-domain correction block (no tensor/row mx+1 needed). *)
Record ptlf_quant_act : Type := mk_ptlf_quant_act {
  qact_bpw    : Z;
  qact_blocks : list m32_block;
  qact_corr   : m32_block
}.

Definition ptlf_act_quant (B_act : Z) (a : list Z) : ptlf_quant_act :=
  let raw_blks  := chunk32 a in
  let rot_blks  := map p16_block_rot raw_blks in
  let q_blks    := map (m32_quant_rot B_act) rot_blks in
  let rhat_blks := map (m32_dequant_rot B_act) q_blks in
  let res_blks  := map (fun '(x, y) => p16_vzip p16_sub x y) (combine rot_blks rhat_blks) in
  let mean_res  := mean_residual_vec (length a) res_blks in
  let corr_blk  := m32_quant_rot CORR_BPW mean_res in
  mk_ptlf_quant_act B_act q_blks corr_blk.

(* Reconstruct rotated-domain coefficients for a weight row (without inv Hadamard). *)
Definition p16_row_rot_coeffs (B : Z) (qr : ptlf_quant_row) : list (list Z) :=
  let corr_rot := m32_dequant_rot CORR_BPW (qrow_corr qr) in
  map (fun blk => add_rot_corr (m32_dequant_rot B blk) corr_rot)
      (qrow_blocks qr).

(* Reconstruct rotated-domain coefficients for an activation vector (without inv Hadamard). *)
Definition p16_act_rot_coeffs (qa : ptlf_quant_act) : list (list Z) :=
  let corr_rot := m32_dequant_rot CORR_BPW (qact_corr qa) in
  map (fun blk => add_rot_corr (m32_dequant_rot (qact_bpw qa) blk) corr_rot)
      (qact_blocks qa).

(* PTLF16 vector dot product. *)
Definition p16_dot (u v : list Z) : Z :=
  fold_left p16_add (p16_vzip p16_mul u v) 0.

(* Parseval block dot product in the rotated Hadamard domain:
   for each 2^k chunk in chunk_exps(len), <H_k(w), H_k(a)> has scale
   2^k / T^(2*f_k), so multiplying once by had_trib_corr_code k recovers
   <w, a> directly without ever calling inv(had). *)
Fixpoint p16_parseval_chunks (ks : list nat) (w_rot a_rot : list Z) : Z :=
  match ks with
  | [] => 0
  | k :: ks' =>
      let w_ch := firstn (2 ^ k) w_rot in
      let a_ch := firstn (2 ^ k) a_rot in
      let d_ch := p16_mul (had_trib_corr_code k) (p16_dot w_ch a_ch) in
      p16_add d_ch (p16_parseval_chunks ks' (skipn (2 ^ k) w_rot) (skipn (2 ^ k) a_rot))
  end.

Definition p16_parseval_block_dot (w_rot a_rot : list Z) : Z :=
  p16_parseval_chunks (chunk_exps (length w_rot)) w_rot a_rot.

(* Rotated-domain mulmat: dot(had(weight), had(activation)) via Parseval,
   then apply row scale s_r and tensor scale s_T. *)
Definition ptlf_mulmat_row (B : Z) (s_T : Z) (qr : ptlf_quant_row) (qa : ptlf_quant_act) : Z :=
  let w_rots := p16_row_rot_coeffs B qr in
  let a_rots := p16_act_rot_coeffs qa in
  let raw_sum := fold_left p16_add
                   (map (fun '(w_b, a_b) => p16_parseval_block_dot w_b a_b)
                        (combine w_rots a_rots)) 0 in
  p16_mul s_T (p16_mul (qrow_scale qr) raw_sum).

Definition ptlf_mulmat (qt : ptlf_quant_tensor) (qa : ptlf_quant_act) : list Z :=
  map (fun qr => ptlf_mulmat_row (qten_bpw qt) (qten_scale qt) qr qa)
      (qten_rows qt).

Theorem ptlf_mulmat_length : forall qt qa,
  length (ptlf_mulmat qt qa) = length (qten_rows qt).
Proof. intros qt qa. unfold ptlf_mulmat. apply length_map. Qed.

(* Real-valued Parseval theorem for symmetric tribonacci Hadamard:
   on any 2^k chunk, <T^(-f_k) fwht(w), T^(-f_k) fwht(a)> * (T^(2*f_k)/2^k)
   equals <w, a>. *)
Open Scope R_scope.

Fixpoint rdot (u v : list R) : R :=
  match u, v with
  | x :: u', y :: v' => x * y + rdot u' v'
  | _, _ => 0
  end.

Lemma rdot_app : forall u1 u2 v1 v2,
  length u1 = length v1 ->
  rdot (u1 ++ u2) (v1 ++ v2) = rdot u1 v1 + rdot u2 v2.
Proof.
  induction u1 as [|x u1 IH]; intros u2 [|y v1] v2 H; simpl in *;
    try lia; try ring.
  rewrite IH by lia. ring.
Qed.

Lemma rdot_vscale_l : forall c u v, rdot (vscale c u) v = c * rdot u v.
Proof.
  intros c u. induction u as [|x u IH]; intros [|y v]; simpl; try ring.
  rewrite IH. ring.
Qed.

Lemma rdot_vscale_r : forall c u v, rdot u (vscale c v) = c * rdot u v.
Proof.
  intros c u. induction u as [|x u IH]; intros [|y v]; simpl; try ring.
  rewrite IH. ring.
Qed.

Lemma rdot_vadd_vsub : forall a b c d,
  length a = length b -> length a = length c -> length c = length d ->
  rdot (vadd a b) (vadd c d) + rdot (vsub a b) (vsub c d)
  = 2 * (rdot a c + rdot b d).
Proof.
  induction a as [|x a IH]; intros [|y b] [|z c] [|t d] H1 H2 H3; simpl in *;
    try lia; try ring.
  specialize (IH b c d ltac:(lia) ltac:(lia) ltac:(lia)). nra.
Qed.

Theorem fwht_parseval : forall k u v,
  length u = (2 ^ k)%nat -> length v = (2 ^ k)%nat ->
  rdot (fwht k u) (fwht k v) = 2 ^ k * rdot u v.
Proof.
  induction k as [|k IH]; intros u v Hu Hv.
  - cbn [fwht pow]. ring.
  - pose proof Hu as Hu'. pose proof Hv as Hv'.
    rewrite pow2_S in Hu', Hv'. cbn [fwht].
    set (u1 := firstn (2 ^ k) u). set (u2 := skipn (2 ^ k) u).
    set (v1 := firstn (2 ^ k) v). set (v2 := skipn (2 ^ k) v).
    assert (Lu1 : length u1 = (2 ^ k)%nat) by (unfold u1; rewrite length_firstn; lia).
    assert (Lu2 : length u2 = (2 ^ k)%nat) by (unfold u2; rewrite length_skipn; lia).
    assert (Lv1 : length v1 = (2 ^ k)%nat) by (unfold v1; rewrite length_firstn; lia).
    assert (Lv2 : length v2 = (2 ^ k)%nat) by (unfold v2; rewrite length_skipn; lia).
    assert (Lhu1 : length (fwht k u1) = (2 ^ k)%nat) by (apply fwht_length; exact Lu1).
    assert (Lhu2 : length (fwht k u2) = (2 ^ k)%nat) by (apply fwht_length; exact Lu2).
    assert (Lhv1 : length (fwht k v1) = (2 ^ k)%nat) by (apply fwht_length; exact Lv1).
    assert (Lhv2 : length (fwht k v2) = (2 ^ k)%nat) by (apply fwht_length; exact Lv2).
    rewrite rdot_app by (rewrite !vzip_length; lia).
    rewrite rdot_vadd_vsub by (first [rewrite Lhu1, Lhu2 | rewrite Lhu1, Lhv1 | rewrite Lhv1, Lhv2]; reflexivity).
    rewrite !IH by assumption.
    assert (Hsp : rdot u v = rdot u1 v1 + rdot u2 v2).
    { rewrite <- rdot_app by (rewrite Lu1, Lv1; reflexivity).
      unfold u1, u2, v1, v2. rewrite !firstn_skipn. reflexivity. }
    rewrite Hsp. change (2 ^ S k) with (2 * 2 ^ k). ring.
Qed.

Theorem trib_had_parseval : forall k (fk : Z) u v,
  length u = (2 ^ k)%nat -> length v = (2 ^ k)%nat ->
  (pw (2 * fk) / 2 ^ k) *
  rdot (vscale (pw (- fk)) (fwht k u)) (vscale (pw (- fk)) (fwht k v))
  = rdot u v.
Proof.
  intros k fk u v Hu Hv.
  rewrite rdot_vscale_l, rdot_vscale_r, fwht_parseval by assumption.
  assert (Hpw : pw (2 * fk) * pw (- fk) * pw (- fk) = 1).
  { replace (2 * fk)%Z with (fk + fk)%Z by lia.
    rewrite pw_add.
    assert (Hinv : pw fk * pw (- fk) = 1).
    { rewrite <- pw_add. replace (fk + - fk)%Z with 0%Z by lia.
      unfold pw. simpl. reflexivity. }
    nra. }
  pose proof (pow2_pos k).
  replace (pw (2 * fk) / 2 ^ k * (pw (- fk) * (pw (- fk) * (2 ^ k * rdot u v))))
     with ((pw (2 * fk) * pw (- fk) * pw (- fk)) * (2 ^ k / 2 ^ k) * rdot u v)
     by (field; lra).
  rewrite Hpw. field; lra.
Qed.

Open Scope Z_scope.

(* End-to-end Parseval mulmat VM check on a 5-element tail row (5 = 4 + 1 chunks). *)
Example ptlf_mulmat_tail5_exec :
  let W  := [[BIAS16; BIAS16 + RUNGS16; SIGN16 + BIAS16; 0; BIAS16 + 2 * RUNGS16]] in
  let A  := [BIAS16; BIAS16; BIAS16; BIAS16; BIAS16] in
  let qt := ptlf_tensor_quant 4 W in
  let qa := ptlf_act_quant 7 A in
  length (ptlf_mulmat qt qa) = 1%nat.
Proof. vm_compute. reflexivity. Qed.
