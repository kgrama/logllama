(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_kernels.v -- Mixed-m vector kernels for GEMV, GEMM, and ops      *)
(*                   (branchless, gather/scatter/shuf-free, hoisted).    *)
(*                                                                       *)
(* Design principles:                                                    *)
(*   1. Branchless elementwise primitives (masking via Z.b2z, no data-   *)
(*      dependent branches in inner loops).                              *)
(*   2. Zero gather / scatter / shuffle: weights and activations are     *)
(*      consumed in contiguous rotated m32 block order (chunk_exps n).   *)
(*   3. Algebraic hoisting & cancellation:                               *)
(*      - Per-element product (s_Bw * T^-dw) * (s_Ba * T^-da) hoists     *)
(*        (s_Bw * s_Ba) outside the block loop; inner loop only adds     *)
(*        subcode deltas (dw + da) and xors signs (0 muls/element!).     *)
(*      - Chunk factor T^(2*f_k) / 2^k is hoisted to 1 mul per 2^k chunk.*)
(*      - Row norm s_r and tensor norm s_T are hoisted to 1 mul per row  *)
(*        (and pre-multiplied once per row in GEMM across all tokens).   *)
(*      - Positive row/tensor scales cancel algebraically in ReLU,       *)
(*        RMSNorm (eps=0), and LayerNorm (eps=0).                        *)
(* ===================================================================== *)

From Stdlib Require Import List ZArith Reals Lia Lra.
From PTLF Require Import ptlf_trib ptlf16 ptlf_hadamard ptlf_mformats ptlf_quant ptlf_ops.
Import ListNotations.

Open Scope Z_scope.

(* --------------------------------------------------------------------- *)
(* 1. Branchless masking and mixed-m element product (0 muls/element)    *)
(* --------------------------------------------------------------------- *)

(* Branchless 0/1 mask: 1 if x > 0, 0 otherwise. *)
Definition mask_pos (x : Z) : Z := Z.b2z (0 <? x).

(* Branchless select: m * a + (1 - m) * b for m in {0, 1}. *)
Definition bselect (m a b : Z) : Z := m * a + (1 - m) * b.

Lemma mask_pos_01 : forall x, mask_pos x = 0 \/ mask_pos x = 1.
Proof. intro x. unfold mask_pos. destruct (0 <? x); simpl; lia. Qed.

Lemma bselect_true : forall a b, bselect 1 a b = a.
Proof. intros. unfold bselect. lia. Qed.

Lemma bselect_false : forall a b, bselect 0 a b = b.
Proof. intros. unfold bselect. lia. Qed.

(* Mixed-m (B_w, B_a) relative element product in PTLF16 with block scales
   s_Bw, s_Ba hoisted out:
     rel_prod = (-1)^(s_w xor s_a) * T^(-(dw + da))
   where dw = (lvls_w - j_w) * stride_w, da = (lvls_a - j_a) * stride_a.
   Zero p16_mul calls!  Zero branches (masked by mask_pos j_w * mask_pos j_a). *)
Definition m32_mixed_rel_prod (B_w B_a : Z) (qw qa : m32_elem) : Z :=
  let jw := m32_mag qw in
  let ja := m32_mag qa in
  let nz := mask_pos jw * mask_pos ja in
  let dw := (m32_levels B_w - jw) * m32_stride B_w in
  let da := (m32_levels B_a - ja) * m32_stride B_a in
  let r_raw := BIAS16 - (dw + da) in
  let r     := bselect (Z.b2z (1 <=? r_raw)) r_raw 1 in
  let signed := bselect (Z.b2z (xorb (m32_neg qw) (m32_neg qa))) (Z.lor SIGN16 r) r in
  nz * signed.

Theorem m32_mixed_rel_prod_zero_l : forall B_w B_a s_w qa,
  m32_mixed_rel_prod B_w B_a (mk_m32_elem s_w 0) qa = 0.
Proof.
  intros. unfold m32_mixed_rel_prod, mask_pos; simpl. lia.
Qed.

Theorem m32_mixed_rel_prod_zero_r : forall B_w B_a qw s_a,
  m32_mixed_rel_prod B_w B_a qw (mk_m32_elem s_a 0) = 0.
Proof.
  intros. unfold m32_mixed_rel_prod, mask_pos; simpl.
  rewrite Z.mul_0_r, Z.mul_0_l. reflexivity.
Qed.

(* --------------------------------------------------------------------- *)
(* 2. Contiguous, shuf-free mixed-m block dot with hoisted scales        *)
(* --------------------------------------------------------------------- *)

(* Sum relative products over a contiguous 2^k chunk and apply
   had_trib_corr_code k ONCE per chunk. *)
Fixpoint m32_mixed_chunks (B_w B_a : Z) (ks : list nat)
                          (ws as_ : list m32_elem) : Z :=
  match ks with
  | [] => 0
  | k :: ks' =>
      let n    := (2 ^ k)%nat in
      let w_ch := firstn n ws in
      let a_ch := firstn n as_ in
      let rels := map (fun '(qw, qa) => m32_mixed_rel_prod B_w B_a qw qa)
                      (combine w_ch a_ch) in
      let sum_ch := fold_left p16_add rels 0 in
      let scaled := p16_mul (had_trib_corr_code k) sum_ch in
      p16_add scaled (m32_mixed_chunks B_w B_a ks' (skipn n ws) (skipn n as_))
  end.

(* Mixed-m block dot product:
   - Inner elements: pure contiguous zip + m32_mixed_rel_prod (0 muls/elem)
   - Per-chunk: 1 mul by had_trib_corr_code k
   - Per-block: 1 hoisted mul by (s_Bw * s_Ba)
   Zero gather, zero scatter, zero shuffle. *)
Definition m32_mixed_block_dot (B_w B_a : Z) (wb ab : m32_block) : Z :=
  let s_blk := p16_mul (m32_scale wb) (m32_scale ab) in
  let rel   := m32_mixed_chunks B_w B_a (chunk_exps (length (m32_qs wb)))
                                (m32_qs wb) (m32_qs ab) in
  p16_mul s_blk rel.

(* Correction cross-terms for one block pair, kept in contiguous rotated order
   without scatter/gather:
   - w_corr_rot, a_corr_rot are contiguous length<=32 PTLF16 vectors
   - <w_blk, a_corr> + <w_corr, a_blk> + <w_corr, a_corr> via Parseval. *)
Definition m32_block_corr_dot (B_w B_a : Z)
                              (wb ab : m32_block)
                              (w_corr_rot a_corr_rot : list Z) : Z :=
  let w_rot := m32_dequant_rot B_w wb in
  let a_rot := m32_dequant_rot B_a ab in
  let n     := length w_rot in
  let wc    := firstn n w_corr_rot in
  let ac    := firstn n a_corr_rot in
  let c1    := p16_parseval_block_dot w_rot ac in
  let c2    := p16_parseval_block_dot wc a_rot in
  let c3    := p16_parseval_block_dot wc ac in
  p16_add c1 (p16_add c2 c3).

(* Combined mixed-m block dot: hoisted primary dot + contiguous correction. *)
Definition m32_mixed_block_dot_corr (B_w B_a : Z)
                                    (wb ab : m32_block)
                                    (w_corr_rot a_corr_rot : list Z) : Z :=
  p16_add (m32_mixed_block_dot B_w B_a wb ab)
          (m32_block_corr_dot B_w B_a wb ab w_corr_rot a_corr_rot).

(* --------------------------------------------------------------------- *)
(* 3. Hoisted GEMV and GEMM kernels (row & tensor norms hoisted)         *)
(* --------------------------------------------------------------------- *)

(* GEMV row kernel:
   Accumulates block dots across the row, then multiplies ONCE by the
   pre-combined row+tensor norm scale `s_row_total = p16_mul s_T s_r`. *)
Definition vk_gemv_row (B_w B_a s_row_total : Z)
                       (qr : ptlf_quant_row) (qa : ptlf_quant_act) : Z :=
  let wc_rot := m32_dequant_rot CORR_BPW (qrow_corr qr) in
  let ac_rot := m32_dequant_rot CORR_BPW (qact_corr qa) in
  let bd_sum := fold_left p16_add
                  (map (fun '(wb, ab) =>
                          m32_mixed_block_dot_corr B_w B_a wb ab wc_rot ac_rot)
                       (combine (qrow_blocks qr) (qact_blocks qa))) 0 in
  p16_mul s_row_total bd_sum.

(* GEMV kernel: M rows x K cols -> M outputs.
   Hoists `s_T = qten_scale qt` and `s_r = qrow_scale qr` per row. *)
Definition vk_gemv (qt : ptlf_quant_tensor) (qa : ptlf_quant_act) : list Z :=
  let B_w := qten_bpw qt in
  let B_a := qact_bpw qa in
  let s_T := qten_scale qt in
  map (fun qr =>
         let s_row_total := p16_mul s_T (qrow_scale qr) in
         vk_gemv_row B_w B_a s_row_total qr qa)
      (qten_rows qt).

(* GEMM kernel: M rows x N tokens.
   Hoists `s_row_total = p16_mul s_T (qrow_scale qr)` ONCE per row across
   all N tokens (rather than N times per row). *)
Definition vk_gemm (qt : ptlf_quant_tensor) (qas : list ptlf_quant_act)
  : list (list Z) :=
  let B_w := qten_bpw qt in
  let s_T := qten_scale qt in
  map (fun qr =>
         let s_row_total := p16_mul s_T (qrow_scale qr) in
         map (fun qa => vk_gemv_row B_w (qact_bpw qa) s_row_total qr qa) qas)
      (qten_rows qt).

Theorem vk_gemv_length : forall qt qa,
  length (vk_gemv qt qa) = length (qten_rows qt).
Proof. intros. unfold vk_gemv. apply length_map. Qed.

Theorem vk_gemm_shape : forall qt qas,
  length (vk_gemm qt qas) = length (qten_rows qt) /\
  forall row, In row (vk_gemm qt qas) -> length row = length qas.
Proof.
  intros qt qas. unfold vk_gemm. split; [apply length_map|].
  intros row Hin. apply in_map_iff in Hin.
  destruct Hin as [qr [<- _]]. apply length_map.
Qed.

(* --------------------------------------------------------------------- *)
(* 4. Contiguous, branchless vector ops kernels (no gather/scatter/shuf) *)
(* --------------------------------------------------------------------- *)

Definition vk_res_add (x y : list Z) : list Z :=
  map (fun '(a, b) => p16_add a b) (combine x y).

(* Branchless ReLU: mask out negative codes via Z.b2z (negb (code_neg c)). *)
Definition vk_relu_elem (c : Z) : Z :=
  Z.b2z (negb (code_neg c)) * Z.land c 65535.

Definition vk_relu (x : list Z) : list Z :=
  map vk_relu_elem x.

Definition vk_silu (x : list Z) : list Z :=
  map p16_silu x.

Definition vk_rmsnorm (eps : Z) (gamma x : list Z) : list Z :=
  p16_rmsnorm eps gamma x.

Definition vk_layernorm (eps : Z) (gamma beta x : list Z) : list Z :=
  p16_layernorm eps gamma beta x.

Definition vk_rope (angles x : list Z) : list Z :=
  (* angles is flattened [c0, s0, c1, s1, ...] in contiguous memory *)
  let fix go (a v : list Z) : list Z :=
    match a, v with
    | c :: s :: a', x0 :: x1 :: v' =>
        let '(y0, y1) := p16_rope_pair (c, s) x0 x1 in
        y0 :: y1 :: go a' v'
    | _, _ => v
    end
  in go angles x.

Theorem vk_relu_eq_p16_relu : forall c, vk_relu_elem c = p16_relu c.
Proof.
  intro c. unfold vk_relu_elem, p16_relu.
  destruct (code_neg c); [reflexivity | cbn [negb Z.b2z]; ring].
Qed.

Theorem vk_res_add_length : forall x y,
  length x = length y -> length (vk_res_add x y) = length x.
Proof.
  intros x y H. unfold vk_res_add. rewrite length_map, length_combine, H. lia.
Qed.

Theorem vk_relu_length : forall x, length (vk_relu x) = length x.
Proof. intro x. unfold vk_relu. apply length_map. Qed.

Theorem vk_silu_length : forall x, length (vk_silu x) = length x.
Proof. intro x. unfold vk_silu. apply length_map. Qed.

Lemma vk_rope_length_aux : forall n angles x,
  (length angles <= n)%nat -> length (vk_rope angles x) = length x.
Proof.
  induction n as [n IH] using lt_wf_ind.
  intros [|c [|s a']] [|x0 [|x1 v']] Hlen; simpl in *; try reflexivity.
  destruct (p16_rope_pair (c, s) x0 x1) as [y0 y1]. simpl.
  rewrite (IH (length a') ltac:(lia) a' v' ltac:(lia)). reflexivity.
Qed.

Theorem vk_rope_length : forall angles x,
  length (vk_rope angles x) = length x.
Proof. intros. apply (vk_rope_length_aux (length angles)); lia. Qed.

(* --------------------------------------------------------------------- *)
(* 5. Algebraic Hoisting and Scale-Cancellation Proofs in R              *)
(* --------------------------------------------------------------------- *)

Open Scope R_scope.

(* Hoist 1: block scales (s_w * s_a) factor out of the inner dot product. *)
Theorem hoisted_block_scale_eq : forall s_w s_a u v,
  rdot (vscale s_w u) (vscale s_a v) = (s_w * s_a) * rdot u v.
Proof.
  intros s_w s_a u v.
  rewrite rdot_vscale_l, rdot_vscale_r. ring.
Qed.

(* Hoist 2: row and tensor norms (s_T * s_r) factor out of block sums. *)
Theorem hoisted_row_tensor_scale_eq : forall s_T s_r (ds : list R),
  s_T * (s_r * fold_right Rplus 0 ds) = (s_T * s_r) * fold_right Rplus 0 ds.
Proof. intros. ring. Qed.

(* Hoist 3: constant block-correction vectors (wc, ac) factor out of the
   M-block Parseval correction sum, collapsing 3*M block dot products to 3. *)
Fixpoint vsum_blocks (n : nat) (bs : list (list R)) : list R :=
  match bs with
  | [] => repeat 0%R n
  | b :: rest => vadd b (vsum_blocks n rest)
  end.

Lemma vadd_len_k : forall u v, length u = length v -> length (vadd u v) = length u.
Proof.
  induction u as [| a u' IH]; intros [| b v'] H; simpl in *; try lia.
  f_equal. apply IH. lia.
Qed.

Lemma vsum_blocks_length : forall n bs,
  Forall (fun b => length b = n) bs -> length (vsum_blocks n bs) = n.
Proof.
  intros n bs Hall. induction Hall as [| b rest Hb Hrest IH]; simpl.
  - apply repeat_length.
  - rewrite vadd_len_k; [exact Hb | congruence].
Qed.

Lemma rdot_repeat_zero_l : forall n v,
  length v = n -> rdot (repeat 0%R n) v = 0%R.
Proof.
  induction n as [| n IH]; intros [| v0 vs] Hv; simpl in *; try lia; [reflexivity |].
  rewrite IH by lia. ring.
Qed.

Lemma rdot_repeat_zero_r : forall n u,
  length u = n -> rdot u (repeat 0%R n) = 0%R.
Proof.
  induction n as [| n IH]; intros [| u0 us] Hu; simpl in *; try lia; [reflexivity |].
  rewrite IH by lia. ring.
Qed.

Lemma rdot_vadd_l : forall u1 u2 v,
  length u1 = length u2 -> length u2 = length v ->
  rdot (vadd u1 u2) v = rdot u1 v + rdot u2 v.
Proof.
  induction u1 as [| a1 t1 IH]; intros [| a2 t2] [| b tb] H1 H2; simpl in *; try lia; [ring |].
  rewrite IH by lia. ring.
Qed.

Lemma rdot_vadd_r : forall u v1 v2,
  length u = length v1 -> length v1 = length v2 ->
  rdot u (vadd v1 v2) = rdot u v1 + rdot u v2.
Proof.
  induction u as [| a ta IH]; intros [| b1 t1] [| b2 t2] H1 H2; simpl in *; try lia; [ring |].
  rewrite IH by lia. ring.
Qed.

Theorem hoisted_corr_dot_exact : forall n (ws as_ : list (list R)) (wc ac : list R),
  length ws = length as_ ->
  length wc = n -> length ac = n ->
  Forall (fun w => length w = n) ws ->
  Forall (fun a => length a = n) as_ ->
  fold_right Rplus 0%R
    (map (fun '(wb, ab) => rdot wb ac + rdot wc ab + rdot wc ac) (combine ws as_)) =
  rdot (vsum_blocks n ws) ac + rdot wc (vsum_blocks n as_) + INR (length ws) * rdot wc ac.
Proof.
  intros n ws. induction ws as [| w ws' IH]; intros [| a as'] wc ac Hlen Hwc Hac Hws Has;
    simpl in *; try lia.
  - rewrite rdot_repeat_zero_l, rdot_repeat_zero_r by assumption. ring.
  - inversion Hws as [| ? ? Hw Hws']; subst.
    inversion Has as [| ? ? Ha Has']; subst.
    rewrite IH by (try assumption; lia).
    rewrite rdot_vadd_l by (try rewrite vsum_blocks_length by auto; congruence).
    rewrite rdot_vadd_r by (try rewrite vsum_blocks_length by auto; congruence).
    destruct (length ws'); simpl; ring.
Qed.

(* Cancellation 2b: positive scale s > 0 cancels in RMSNorm with eps >= 0
   when eps is scaled to eps' = eps / s^2. *)
Theorem rmsnorm_scale_cancel_eps : forall s eps (x : list R),
  0 < s -> 0 <= eps -> 0 < sumsq x + INR (length x) * eps ->
  let rms_eps (e : R) (v : list R) := sqrt (sumsq v / INR (length v) + e) in
  forall xi,
    (s * xi) / rms_eps (s * s * eps) (vscale s x) = xi / rms_eps eps x.
Proof.
  intros s eps x Hs Heps Hpos rms_eps xi. unfold rms_eps.
  rewrite vscale_length, sumsq_vscale.
  destruct x as [| x0 xs]; [simpl in Hpos; lra |].
  assert (Hlen : 0 < INR (length (x0 :: xs))) by (apply lt_0_INR; simpl; lia).
  assert (Hrad : 0 < sumsq (x0 :: xs) / INR (length (x0 :: xs)) + eps).
  { apply (Rmult_lt_reg_r (INR (length (x0 :: xs)))); [exact Hlen |].
    replace ((sumsq (x0 :: xs) / INR (length (x0 :: xs)) + eps) * INR (length (x0 :: xs)))
      with (sumsq (x0 :: xs) + INR (length (x0 :: xs)) * eps) by (field; lra).
    lra. }
  replace (s * s * sumsq (x0 :: xs) / INR (length (x0 :: xs)) + s * s * eps)
    with ((s * s) * (sumsq (x0 :: xs) / INR (length (x0 :: xs)) + eps)) by (field; lra).
  rewrite sqrt_mult_alt by nra.
  rewrite sqrt_square by lra.
  assert (Hsq : 0 < sqrt (sumsq (x0 :: xs) / INR (length (x0 :: xs)) + eps))
    by (apply sqrt_lt_R0; exact Hrad).
  field; lra.
Qed.

(* Cancellation 1: positive row/tensor scale s > 0 commutes with ReLU. *)
Theorem relu_scale_cancel : forall s x,
  0 < s -> Rmax 0 (s * x) = s * Rmax 0 x.
Proof.
  intros s x Hs.
  destruct (Rle_lt_dec 0 x).
  - rewrite !Rmax_right by nra. reflexivity.
  - rewrite !Rmax_left by nra. ring.
Qed.

(* Cancellation 2: positive scale s > 0 cancels in RMSNorm (eps = 0). *)
Theorem rmsnorm_scale_cancel : forall s (x : list R),
  0 < s -> 0 < sumsq x ->
  let rms (v : list R) := sqrt (sumsq v / INR (length v)) in
  forall xi, (s * xi) / rms (vscale s x) = xi / rms x.
Proof.
  intros s x Hs Hsum rms xi. unfold rms.
  rewrite vscale_length, sumsq_vscale.
  destruct x as [|x0 xs]; [simpl in Hsum; lra|].
  assert (Hlen : 0 < INR (length (x0 :: xs))) by (apply lt_0_INR; simpl; lia).
  replace (s * s * sumsq (x0 :: xs) / INR (length (x0 :: xs)))
     with ((s * s) * (sumsq (x0 :: xs) / INR (length (x0 :: xs)))) by (field; lra).
  rewrite sqrt_mult_alt by nra.
  rewrite sqrt_square by lra.
  assert (Hpos : 0 < sqrt (sumsq (x0 :: xs) / INR (length (x0 :: xs)))).
  { apply sqrt_lt_R0, Rdiv_lt_0_compat; assumption. }
  field; lra.
Qed.

(* Cancellation 3: positive scale s > 0 cancels in LayerNorm (eps = 0). *)
Theorem layernorm_scale_cancel : forall s xi mu sig,
  0 < s -> 0 < sig ->
  (s * xi - s * mu) / (s * sig) = (xi - mu) / sig.
Proof. intros. field; lra. Qed.

Open Scope Z_scope.

(* --------------------------------------------------------------------- *)
(* 6. End-to-End Mixed-m GEMV, GEMM, and Vector Ops VM Smoke Tests       *)
(* --------------------------------------------------------------------- *)

Example vk_gemv_gemm_mixed_smoke :
  let W  := [[BIAS16; BIAS16 + RUNGS16; SIGN16 + BIAS16; 0; BIAS16 + 2 * RUNGS16];
             [BIAS16; 0; BIAS16; BIAS16; SIGN16 + BIAS16]] in
  let A1 := [BIAS16; BIAS16; BIAS16; BIAS16; BIAS16] in
  let A2 := [BIAS16 + RUNGS16; 0; BIAS16; SIGN16 + BIAS16; BIAS16] in
  let qt := ptlf_tensor_quant 4 W in
  let qa1 := ptlf_act_quant 7 A1 in
  let qa2 := ptlf_act_quant 5 A2 in
  length (vk_gemv qt qa1) = 2%nat /\
  length (vk_gemm qt [qa1; qa2]) = 2%nat /\
  map (@length Z) (vk_gemm qt [qa1; qa2]) = [2%nat; 2%nat].
Proof. vm_compute. repeat split; reflexivity. Qed.

Example vk_ops_smoke :
  let x := [BIAS16; SIGN16 + BIAS16; 0; BIAS16 + RUNGS16] in
  let g := [BIAS16; BIAS16; BIAS16; BIAS16] in
  let b := [0; 0; 0; 0] in
  length (vk_res_add x x) = 4%nat /\
  vk_relu x = [BIAS16; 0; 0; BIAS16 + RUNGS16] /\
  length (vk_silu x) = 4%nat /\
  length (vk_rmsnorm 1 x g) = 4%nat /\
  length (vk_layernorm 1 g b x) = 4%nat /\
  length (vk_rope [BIAS16; 0; BIAS16; 0] x) = 4%nat.
Proof. vm_compute. repeat split; reflexivity. Qed.
