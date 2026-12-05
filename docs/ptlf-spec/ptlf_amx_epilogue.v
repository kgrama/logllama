(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_amx_epilogue.v -- Weight-bearing proofs for gather-free,         *)
(*   shuffle-free, float-free 16-wide AVX-512 AMX epilogue:              *)
(*                                                                       *)
(*   1. Algebraic log-scale product is pure integer add:                 *)
(*        rs = clamp(1, 32767, wsc + xs - 16384)                         *)
(*   2. Gather-free degree-3 integer Horner polynomial for mant[k]       *)
(*      (|mant_poly3 k - mant_ref k| <= 1 for all 0 <= k < 256)          *)
(*   3. Gather-free 4-bit binary exponentiation for inv_q[d]             *)
(*      (|inv_q_binexp d - inv_q_ref d| <= 1 for all 0 <= d < 14)        *)
(*   4. Branchless 16-wide accumulator merge no-overflow and             *)
(*      2-step normalization invariant (|sum| < 2^20)                    *)
(* ===================================================================== *)

From Stdlib Require Import ZArith List Bool Lia.
Import ListNotations.

Open Scope Z_scope.

(* --------------------------------------------------------------------- *)
(* 1. Algebraic log-scale product (pure integer add + clamp)             *)
(* --------------------------------------------------------------------- *)

Definition PTLF_BIAS16_Z : Z := 16384.
Definition PTLF_CMAX16_Z : Z := 32767.
Definition PTLF_RUNGS16_Z : Z := 256.
Definition PTLF_CUTOFF_Z : Z := 14.

Definition p16_mul_r_z (r1 r2 : Z) : Z :=
  if (r1 =? 0) || (r2 =? 0) then 0
  else Z.min PTLF_CMAX16_Z (Z.max 1 (r1 + r2 - PTLF_BIAS16_Z)).

Lemma p16_mul_r_z_zero_l : forall r2, p16_mul_r_z 0 r2 = 0.
Proof. intro r2. reflexivity. Qed.

Lemma p16_mul_r_z_zero_r : forall r1, p16_mul_r_z r1 0 = 0.
Proof. intro r1. unfold p16_mul_r_z. rewrite orb_true_r. reflexivity. Qed.

Lemma p16_mul_r_z_bounds : forall r1 r2,
  0 <= r1 <= PTLF_CMAX16_Z ->
  0 <= r2 <= PTLF_CMAX16_Z ->
  0 <= p16_mul_r_z r1 r2 <= PTLF_CMAX16_Z.
Proof.
  intros r1 r2 H1 H2. unfold p16_mul_r_z, PTLF_CMAX16_Z, PTLF_BIAS16_Z in *.
  destruct ((r1 =? 0) || (r2 =? 0)); lia.
Qed.

Lemma p16_mul_r_z_split : forall rs,
  1 <= rs <= PTLF_CMAX16_Z ->
  rs = (rs / 256) * 256 + (rs mod 256) /\
  0 <= rs mod 256 < 256 /\
  -64 <= rs / 256 - 64 <= 63.
Proof.
  intros rs Hrs. unfold PTLF_CMAX16_Z in Hrs.
  repeat split.
  - pose proof (Z.div_mod rs 256 ltac:(lia)). lia.
  - apply Z.mod_pos_bound. lia.
  - apply Z.mod_pos_bound. lia.
  - assert (0 <= rs / 256) by (apply Z.div_pos; lia). lia.
  - assert (rs / 256 < 128) by (apply Z.div_lt_upper_bound; lia). lia.
Qed.

(* --------------------------------------------------------------------- *)
(* 2. Gather-free degree-3 integer Horner polynomial for mant[k]         *)
(* --------------------------------------------------------------------- *)

Definition mant_ref_list : list Z := [
  2048; 2053; 2058; 2063; 2068; 2073; 2077; 2082; 2087; 2092; 2097; 2102; 2107; 2112; 2117; 2122;
  2128; 2133; 2138; 2143; 2148; 2153; 2158; 2163; 2168; 2174; 2179; 2184; 2189; 2194; 2200; 2205;
  2210; 2215; 2221; 2226; 2231; 2237; 2242; 2247; 2253; 2258; 2263; 2269; 2274; 2280; 2285; 2290;
  2296; 2301; 2307; 2312; 2318; 2323; 2329; 2334; 2340; 2346; 2351; 2357; 2362; 2368; 2374; 2379;
  2385; 2391; 2396; 2402; 2408; 2414; 2419; 2425; 2431; 2437; 2442; 2448; 2454; 2460; 2466; 2472;
  2478; 2484; 2489; 2495; 2501; 2507; 2513; 2519; 2525; 2531; 2537; 2543; 2549; 2555; 2562; 2568;
  2574; 2580; 2586; 2592; 2598; 2605; 2611; 2617; 2623; 2630; 2636; 2642; 2648; 2655; 2661; 2667;
  2674; 2680; 2686; 2693; 2699; 2706; 2712; 2719; 2725; 2732; 2738; 2745; 2751; 2758; 2764; 2771;
  2778; 2784; 2791; 2797; 2804; 2811; 2817; 2824; 2831; 2838; 2844; 2851; 2858; 2865; 2872; 2878;
  2885; 2892; 2899; 2906; 2913; 2920; 2927; 2934; 2941; 2948; 2955; 2962; 2969; 2976; 2983; 2990;
  2997; 3004; 3012; 3019; 3026; 3033; 3040; 3048; 3055; 3062; 3070; 3077; 3084; 3092; 3099; 3106;
  3114; 3121; 3129; 3136; 3143; 3151; 3158; 3166; 3174; 3181; 3189; 3196; 3204; 3212; 3219; 3227;
  3235; 3242; 3250; 3258; 3266; 3273; 3281; 3289; 3297; 3305; 3312; 3320; 3328; 3336; 3344; 3352;
  3360; 3368; 3376; 3384; 3392; 3400; 3408; 3417; 3425; 3433; 3441; 3449; 3458; 3466; 3474; 3482;
  3491; 3499; 3507; 3516; 3524; 3532; 3541; 3549; 3558; 3566; 3575; 3583; 3592; 3600; 3609; 3617;
  3626; 3635; 3643; 3652; 3661; 3670; 3678; 3687; 3696; 3705; 3713; 3722; 3731; 3740; 3749; 3758
].

Definition mant_ref (k : Z) : Z := nth (Z.to_nat k) mant_ref_list 0.

Definition mant_poly3 (k : Z) : Z :=
  let t1 := (87 * k) / 256 + 388 in
  let t2 := (t1 * k) / 256 + 1244 in
  2048 + (t2 * k + 128) / 256.

Fixpoint check_mant_poly3 (n : nat) : bool :=
  match n with
  | O => true
  | S n' =>
      let k := Z.of_nat n' in
      let v := mant_poly3 k in
      let r := mant_ref k in
      (Z.abs (v - r) <=? 1) && (2048 <=? v) && (v <=? 3767) && check_mant_poly3 n'
  end.

Lemma check_mant_poly3_ok : check_mant_poly3 256 = true.
Proof. vm_compute. reflexivity. Qed.

Lemma check_mant_poly3_sound : forall n k,
  check_mant_poly3 n = true ->
  0 <= k < Z.of_nat n ->
  Z.abs (mant_poly3 k - mant_ref k) <= 1 /\ 2048 <= mant_poly3 k <= 3767.
Proof.
  induction n as [| n' IH]; intros k Hchk Hk.
  - lia.
  - simpl in Hchk.
    apply andb_prop in Hchk. destruct Hchk as [Hstep Hrest].
    apply andb_prop in Hstep. destruct Hstep as [Hstep1 Hhi].
    apply andb_prop in Hstep1. destruct Hstep1 as [Herr Hlo].
    destruct (Z.eq_dec k (Z.of_nat n')) as [-> | Hneq].
    + apply Z.leb_le in Herr. apply Z.leb_le in Hlo. apply Z.leb_le in Hhi. lia.
    + apply IH; [exact Hrest | lia].
Qed.

Theorem mant_poly3_exact_bound : forall k,
  0 <= k < 256 ->
  Z.abs (mant_poly3 k - mant_ref k) <= 1 /\ 2048 <= mant_poly3 k <= 3767.
Proof.
  intros k Hk.
  apply (check_mant_poly3_sound 256 k check_mant_poly3_ok). lia.
Qed.

Theorem mant_poly3_no_overflow : forall k,
  0 <= k < 256 ->
  0 <= 87 * k < 65536 /\
  0 <= ((87 * k) / 256 + 388) * k < 262144 /\
  0 <= ((((87 * k) / 256 + 388) * k) / 256 + 1244) * k + 128 < 1048576.
Proof.
  intros k Hk.
  assert (H1 : 0 <= (87 * k) / 256 <= 86).
  { split; [apply Z.div_pos; lia | assert ((87 * k) / 256 < 87) by (apply Z.div_lt_upper_bound; lia); lia]. }
  assert (H1m : 0 <= ((87 * k) / 256 + 388) * k <= 474 * 255) by nia.
  assert (H2 : 0 <= (((87 * k) / 256 + 388) * k) / 256 <= 474).
  { split; [apply Z.div_pos; lia | apply Z.div_le_upper_bound; lia]. }
  repeat split; nia.
Qed.

(* --------------------------------------------------------------------- *)
(* 3. Gather-free 4-bit binary exponentiation for inv_q[d]               *)
(* --------------------------------------------------------------------- *)

Definition inv_q_ref_list : list Z :=
  [2048; 1113; 605; 329; 179; 97; 53; 29; 16; 9; 5; 3; 1; 1].

Definition inv_q_ref (d : Z) : Z := nth (Z.to_nat d) inv_q_ref_list 0.

Definition scale_down_binexp (s d : Z) : Z :=
  if d <? 0 then s
  else if PTLF_CUTOFF_Z <=? d then 0
  else
    let s1 := if Z.testbit d 0 then Z.shiftr (s * 1113) 11 else s in
    let s2 := if Z.testbit d 1 then Z.shiftr (s1 * 605) 11 else s1 in
    let s3 := if Z.testbit d 2 then Z.shiftr (s2 * 179) 11 else s2 in
    if Z.testbit d 3 then Z.shiftr (s3 * 16) 11 else s3.

Definition inv_q_binexp (d : Z) : Z := scale_down_binexp 2048 d.

Lemma scale_down_binexp_0 : forall s, scale_down_binexp s 0 = s.
Proof. intro s. reflexivity. Qed.

Lemma scale_down_binexp_zero_s : forall d, scale_down_binexp 0 d = 0.
Proof.
  intro d. unfold scale_down_binexp, PTLF_CUTOFF_Z.
  destruct (d <? 0); [reflexivity|].
  destruct (14 <=? d); [reflexivity|].
  destruct (Z.testbit d 0); destruct (Z.testbit d 1);
  destruct (Z.testbit d 2); destruct (Z.testbit d 3); reflexivity.
Qed.

Lemma scale_down_binexp_cutoff : forall s d,
  PTLF_CUTOFF_Z <= d -> scale_down_binexp s d = 0.
Proof.
  intros s d Hd. unfold scale_down_binexp, PTLF_CUTOFF_Z in *.
  destruct (Z.ltb_spec d 0); [lia|].
  destruct (Z.leb_spec 14 d); [reflexivity | lia].
Qed.

Fixpoint check_inv_q_binexp (n : nat) : bool :=
  match n with
  | O => true
  | S n' =>
      let d := Z.of_nat n' in
      let v := inv_q_binexp d in
      let r := inv_q_ref d in
      (Z.abs (v - r) <=? 1) && (0 <=? v) && (v <=? 2048) && check_inv_q_binexp n'
  end.

Lemma check_inv_q_binexp_ok : check_inv_q_binexp 14 = true.
Proof. vm_compute. reflexivity. Qed.

Lemma check_inv_q_binexp_sound : forall n d,
  check_inv_q_binexp n = true ->
  0 <= d < Z.of_nat n ->
  Z.abs (inv_q_binexp d - inv_q_ref d) <= 1 /\ 0 <= inv_q_binexp d <= 2048.
Proof.
  induction n as [| n' IH]; intros d Hchk Hd.
  - lia.
  - simpl in Hchk.
    apply andb_prop in Hchk. destruct Hchk as [Hstep Hrest].
    apply andb_prop in Hstep. destruct Hstep as [Hstep1 Hhi].
    apply andb_prop in Hstep1. destruct Hstep1 as [Herr Hlo].
    destruct (Z.eq_dec d (Z.of_nat n')) as [-> | Hneq].
    + apply Z.leb_le in Herr. apply Z.leb_le in Hlo. apply Z.leb_le in Hhi. lia.
    + apply IH; [exact Hrest | lia].
Qed.

Theorem inv_q_binexp_exact_bound : forall d,
  0 <= d < 14 ->
  Z.abs (inv_q_binexp d - inv_q_ref d) <= 1 /\ 0 <= inv_q_binexp d <= 2048.
Proof.
  intros d Hd.
  apply (check_inv_q_binexp_sound 14 d check_inv_q_binexp_ok). lia.
Qed.

Lemma shiftr_11_abs_le : forall s c,
  0 <= c <= 2048 ->
  Z.abs s < 1048576 ->
  Z.abs (Z.shiftr (s * c) 11) < 1048576 /\
  -2147483648 <= s * c <= 2147483647.
Proof.
  intros s c Hc Hs.
  rewrite Z.shiftr_div_pow2 by lia.
  change (2 ^ 11) with 2048.
  split; [| nia].
  assert (Hbd : - (1048575 * 2048) <= s * c <= 1048575 * 2048) by nia.
  assert (Hlo : -1048575 <= (s * c) / 2048).
  { apply Z.div_le_lower_bound; lia. }
  assert (Hhi : (s * c) / 2048 <= 1048575).
  { apply Z.div_le_upper_bound; lia. }
  lia.
Qed.

Theorem scale_down_binexp_bound : forall s d,
  Z.abs s < 1048576 ->
  Z.abs (scale_down_binexp s d) < 1048576.
Proof.
  intros s d Hs. unfold scale_down_binexp, PTLF_CUTOFF_Z.
  destruct (d <? 0); [exact Hs|].
  destruct (14 <=? d); [simpl; lia|].
  assert (Hs1 : Z.abs (if Z.testbit d 0 then Z.shiftr (s * 1113) 11 else s) < 1048576).
  { destruct (Z.testbit d 0); [apply shiftr_11_abs_le; lia | exact Hs]. }
  set (s1 := if Z.testbit d 0 then Z.shiftr (s * 1113) 11 else s) in *.
  assert (Hs2 : Z.abs (if Z.testbit d 1 then Z.shiftr (s1 * 605) 11 else s1) < 1048576).
  { destruct (Z.testbit d 1); [apply shiftr_11_abs_le; lia | exact Hs1]. }
  set (s2 := if Z.testbit d 1 then Z.shiftr (s1 * 605) 11 else s1) in *.
  assert (Hs3 : Z.abs (if Z.testbit d 2 then Z.shiftr (s2 * 179) 11 else s2) < 1048576).
  { destruct (Z.testbit d 2); [apply shiftr_11_abs_le; lia | exact Hs2]. }
  set (s3 := if Z.testbit d 2 then Z.shiftr (s2 * 179) 11 else s2) in *.
  destruct (Z.testbit d 3); [apply shiftr_11_abs_le; lia | exact Hs3].
Qed.

(* --------------------------------------------------------------------- *)
(* 4. Branchless 16-wide accumulator merge + 2-step normalization        *)
(* --------------------------------------------------------------------- *)

Definition acc_norm1 (sum q : Z) : Z * Z :=
  if 1048576 <=? Z.abs sum then (Z.shiftr (Z.shiftr sum 1 * 1113) 10, q + 1)
  else (sum, q).

Definition acc_merge_vec_step (acc_sum acc_q cs cq : Z) : Z * Z :=
  if cs =? 0 then (acc_sum, acc_q)
  else if acc_sum =? 0 then acc_norm1 cs cq
  else
    let q_new := Z.max acc_q cq in
    let s_acc := scale_down_binexp acc_sum (q_new - acc_q) in
    let s_c   := scale_down_binexp cs (q_new - cq) in
    let sum1  := s_acc + s_c in
    let '(sum2, q2) := acc_norm1 sum1 q_new in
    acc_norm1 sum2 q2.

Lemma acc_norm1_reduces : forall sum q,
  Z.abs sum < 2097152 ->
  Z.abs (fst (acc_norm1 sum q)) < 1140000 /\
  -2147483648 <= Z.shiftr sum 1 * 1113 <= 2147483647.
Proof.
  intros sum q Hsum. unfold acc_norm1.
  rewrite !Z.shiftr_div_pow2 by lia. change (2 ^ 1) with 2. change (2 ^ 10) with 1024.
  assert (Hhalf : -1048576 <= sum / 2 <= 1048575).
  { split; [apply Z.div_le_lower_bound; lia | assert (sum / 2 < 1048576) by (apply Z.div_lt_upper_bound; lia); lia]. }
  split; [| nia].
  destruct (Z.leb_spec 1048576 (Z.abs sum)); simpl; [| lia].
  assert (Hlo : -1139999 <= (sum / 2 * 1113) / 1024) by (apply Z.div_le_lower_bound; nia).
  assert (Hhi : (sum / 2 * 1113) / 1024 <= 1139999) by (apply Z.div_le_upper_bound; nia).
  lia.
Qed.

Lemma acc_norm2_restores : forall sum q,
  Z.abs sum < 2097152 ->
  let '(s1, q1) := acc_norm1 sum q in
  Z.abs (fst (acc_norm1 s1 q1)) < 1048576.
Proof.
  intros sum q Hsum.
  pose proof (acc_norm1_reduces sum q Hsum) as [H1 _].
  destruct (acc_norm1 sum q) as [s1 q1] eqn:Heq. simpl in H1.
  unfold acc_norm1.
  destruct (Z.leb_spec 1048576 (Z.abs s1)); simpl; [| lia].
  rewrite !Z.shiftr_div_pow2 by lia. change (2 ^ 1) with 2. change (2 ^ 10) with 1024.
  assert (Hhalf : -570000 <= s1 / 2 <= 570000).
  { split; [apply Z.div_le_lower_bound; lia | apply Z.div_le_upper_bound; lia]. }
  assert (Hlo : -1048575 <= (s1 / 2 * 1113) / 1024) by (apply Z.div_le_lower_bound; nia).
  assert (Hhi : (s1 / 2 * 1113) / 1024 <= 1048575) by (apply Z.div_le_upper_bound; nia).
  lia.
Qed.

Theorem acc_merge_vec_step_invariant : forall acc_sum acc_q cs cq,
  Z.abs acc_sum < 1048576 ->
  Z.abs cs < 1048576 ->
  Z.abs (fst (acc_merge_vec_step acc_sum acc_q cs cq)) < 1048576.
Proof.
  intros acc_sum acc_q cs cq Hacc Hcs.
  unfold acc_merge_vec_step.
  destruct (Z.eqb_spec cs 0); [simpl; exact Hacc|].
  destruct (Z.eqb_spec acc_sum 0).
  - unfold acc_norm1. destruct (Z.leb_spec 1048576 (Z.abs cs)); simpl; lia.
  - pose proof (scale_down_binexp_bound acc_sum (Z.max acc_q cq - acc_q) Hacc) as Ha.
    pose proof (scale_down_binexp_bound cs (Z.max acc_q cq - cq) Hcs) as Hc.
    assert (Hsum : Z.abs (scale_down_binexp acc_sum (Z.max acc_q cq - acc_q) +
                          scale_down_binexp cs (Z.max acc_q cq - cq)) < 2097152) by lia.
    pose proof (acc_norm2_restores _ (Z.max acc_q cq) Hsum) as Hn.
    destruct (acc_norm1 _ _) as [s1 q1]. exact Hn.
Qed.

(* --------------------------------------------------------------------- *)
(* 5. Exact Z[T] rung-bucketed accumulator (blocks + hmodes)             *)
(* --------------------------------------------------------------------- *)

Theorem bucket_qi_bounds : forall rs,
  1 <= rs <= 32767 ->
  0 <= Z.shiftr rs 8 <= 127.
Proof.
  intros rs Hrs.
  rewrite Z.shiftr_div_pow2 by lia. change (2 ^ 8) with 256.
  assert (Hlo : 0 <= rs / 256) by (apply Z.div_le_lower_bound; lia).
  assert (Hhi : rs / 256 < 128) by (apply Z.div_lt_upper_bound; lia).
  lia.
Qed.

Theorem bucket_cs_no_overflow : forall dot m,
  Z.abs dot <= 32 * 127 * 127 ->
  2048 <= m <= 3758 ->
  -2147483648 <= dot * m <= 2147483647 /\
  Z.abs (Z.shiftr (dot * m) 13) <= 236769.
Proof.
  intros dot m Hdot Hm.
  rewrite Z.shiftr_div_pow2 by lia. change (2 ^ 13) with 8192.
  assert (Hprod : -1939609024 <= dot * m <= 1939609024) by nia.
  split; [lia |].
  assert (Hlo : -236769 <= (dot * m) / 8192) by (apply Z.div_le_lower_bound; lia).
  assert (Hhi : (dot * m) / 8192 < 236769) by (apply Z.div_lt_upper_bound; lia).
  lia.
Qed.

Theorem bucket_sum_no_overflow : forall n acc,
  0 <= n <= 8192 ->
  Z.abs acc <= n * 236769 ->
  -2147483648 <= acc <= 2147483647.
Proof.
  intros n acc Hn Hacc. nia.
Qed.

Fixpoint bucket_add_all (terms : list (Z * Z)) (q : Z) : Z :=
  match terms with
  | [] => 0
  | (cs, qi) :: tl => (if qi =? q then cs else 0) + bucket_add_all tl q
  end.

Fixpoint eval_terms (base : Z -> Z) (terms : list (Z * Z)) : Z :=
  match terms with
  | [] => 0
  | (cs, qi) :: tl => cs * base qi + eval_terms base tl
  end.

Fixpoint eval_buckets (base : Z -> Z) (qs : list Z) (b : Z -> Z) : Z :=
  match qs with
  | [] => 0
  | q :: tl => b q * base q + eval_buckets base tl b
  end.

Lemma eval_buckets_add : forall base qs f g,
  eval_buckets base qs (fun q => f q + g q) =
  eval_buckets base qs f + eval_buckets base qs g.
Proof.
  intros base qs f g. induction qs as [|q tl IH]; simpl; [lia |].
  rewrite IH. ring.
Qed.

Lemma eval_buckets_singleton : forall base qs cs qi,
  NoDup qs ->
  In qi qs ->
  eval_buckets base qs (fun q => if qi =? q then cs else 0) = cs * base qi.
Proof.
  intros base qs cs qi Hnd Hin.
  induction qs as [|q tl IH]; simpl in *; [contradiction |].
  inversion Hnd as [| ? ? Hnotin Hnd']; subst.
  destruct Hin as [-> | Hin'].
  - rewrite Z.eqb_refl.
    assert (Hz : eval_buckets base tl (fun q0 => if qi =? q0 then cs else 0) = 0).
    { clear IH Hnd Hnd'. revert Hnotin. induction tl as [|q1 tl1 IH1]; intros Hnotin; simpl; [reflexivity |].
      destruct (Z.eqb_spec qi q1) as [<- | Hne].
      - exfalso. apply Hnotin. left. reflexivity.
      - assert (Hni : ~ In qi tl1) by (intro Hc; apply Hnotin; right; exact Hc).
        rewrite (IH1 Hni). ring. }
    rewrite Hz. ring.
  - destruct (Z.eqb_spec qi q) as [-> | Hne].
    + exfalso. exact (Hnotin Hin').
    + rewrite IH by assumption. ring.
Qed.

Theorem bucket_distributive_exact : forall base qs terms,
  NoDup qs ->
  (forall cs qi, In (cs, qi) terms -> In qi qs) ->
  eval_buckets base qs (bucket_add_all terms) = eval_terms base terms.
Proof.
  intros base qs terms Hnd Hdom.
  induction terms as [|[cs qi] tl IH]; simpl.
  - clear Hnd Hdom. induction qs as [|q qtl IHq]; simpl; [reflexivity | rewrite IHq; ring].
  - rewrite eval_buckets_add.
    rewrite eval_buckets_singleton by (assumption || (apply Hdom with cs; left; reflexivity)).
    rewrite IH by (intros c0 q0 H0; apply Hdom with c0; right; exact H0).
    reflexivity.
Qed.

(* Exact power-of-2 rounding shift replaces division in m32_quant_elem for B in 2..7. *)
Theorem div_rnd_pow2_exact : forall delta s,
  0 <= delta -> 1 <= s ->
  (2 * delta + 2 ^ s) / (2 * 2 ^ s) = Z.shiftr (delta + 2 ^ (s - 1)) s.
Proof.
  intros delta s Hd Hs.
  rewrite Z.shiftr_div_pow2 by lia.
  replace (2 ^ s) with (2 * 2 ^ (s - 1)) at 1 by (rewrite <- Z.pow_succ_r by lia; f_equal; lia).
  replace (2 * delta + 2 * 2 ^ (s - 1)) with (2 * (delta + 2 ^ (s - 1))) by ring.
  rewrite Z.mul_comm, (Z.mul_comm 2 (2 ^ s)).
  apply Z.div_mul_cancel_r; [| lia].
  pose proof (Z.pow_pos_nonneg 2 s ltac:(lia) ltac:(lia)). lia.
Qed.

(* Non-negative block scales ws, xs in [0, 32767] need no sign masks or sign XOR. *)
Theorem scale_mul_nonneg_exact : forall ws xs,
  0 <= ws <= 32767 -> 0 <= xs <= 32767 ->
  Z.land ws 32767 = ws /\ Z.land xs 32767 = xs.
Proof.
  intros ws xs Hw Hx.
  split; change 32767 with (Z.ones 15); rewrite Z.land_ones by lia; apply Z.mod_small; lia.
Qed.

(* --------------------------------------------------------------------- *)
(* 6. 4x4 transpose-reduction for dot32_u8_i8_x4 (replaces 3x vphaddd)   *)
(* --------------------------------------------------------------------- *)

Definition transpose4x4_hsum
    (a0 a1 a2 a3 b0 b1 b2 b3 c0 c1 c2 c3 d0 d1 d2 d3 : Z) : Z * Z * Z * Z :=
  (* unpacklo_epi32 / unpackhi_epi32 *)
  let t0_0 := a0 in let t0_1 := b0 in let t0_2 := a1 in let t0_3 := b1 in
  let t1_0 := c0 in let t1_1 := d0 in let t1_2 := c1 in let t1_3 := d1 in
  let t2_0 := a2 in let t2_1 := b2 in let t2_2 := a3 in let t2_3 := b3 in
  let t3_0 := c2 in let t3_1 := d2 in let t3_2 := c3 in let t3_3 := d3 in
  (* unpacklo_epi64 / unpackhi_epi64 -> 4 columns across rows 0..3 *)
  let col0 := (t0_0, t0_1, t1_0, t1_1) in
  let col1 := (t0_2, t0_3, t1_2, t1_3) in
  let col2 := (t2_0, t2_1, t3_0, t3_1) in
  let col3 := (t2_2, t2_3, t3_2, t3_3) in
  (* 3 vector adds: (col0 + col1) + (col2 + col3) *)
  let '(x0, x1, x2, x3) := col0 in
  let '(y0, y1, y2, y3) := col1 in
  let '(z0, z1, z2, z3) := col2 in
  let '(w0, w1, w2, w3) := col3 in
  ((x0 + y0) + (z0 + w0),
   (x1 + y1) + (z1 + w1),
   (x2 + y2) + (z2 + w2),
   (x3 + y3) + (z3 + w3)).

Theorem transpose4x4_hsum_exact :
  forall a0 a1 a2 a3 b0 b1 b2 b3 c0 c1 c2 c3 d0 d1 d2 d3 : Z,
  transpose4x4_hsum a0 a1 a2 a3 b0 b1 b2 b3 c0 c1 c2 c3 d0 d1 d2 d3 =
  (a0 + a1 + a2 + a3,
   b0 + b1 + b2 + b3,
   c0 + c1 + c2 + c3,
   d0 + d1 + d2 + d3).
Proof.
  intros. unfold transpose4x4_hsum. cbv zeta iota.
  f_equal; [f_equal; [f_equal; ring | ring] | ring].
Qed.

Theorem transpose4x4_hsum_no_overflow :
  forall x0 x1 x2 x3 : Z,
  Z.abs x0 <= 8 * 127 * 127 ->
  Z.abs x1 <= 8 * 127 * 127 ->
  Z.abs x2 <= 8 * 127 * 127 ->
  Z.abs x3 <= 8 * 127 * 127 ->
  -2147483648 <= x0 + x1 <= 2147483647 /\
  -2147483648 <= x2 + x3 <= 2147483647 /\
  Z.abs ((x0 + x1) + (x2 + x3)) <= 32 * 127 * 127 /\
  -2147483648 <= (x0 + x1) + (x2 + x3) <= 2147483647.
Proof.
  intros x0 x1 x2 x3 H0 H1 H2 H3. lia.
Qed.

(* --------------------------------------------------------------------- *)
(* 7. Gather-free mant_poly3 term bounds & 4-wide register acc_merge     *)
(* --------------------------------------------------------------------- *)

Theorem mant_poly3_cs_no_overflow : forall dot k,
  Z.abs dot <= 32 * 127 * 127 ->
  0 <= k < 256 ->
  -2147483648 <= dot * mant_poly3 k <= 2147483647 /\
  Z.abs (Z.shiftr (dot * mant_poly3 k) 13) <= 237336 /\
  Z.abs (Z.shiftr (dot * mant_poly3 k) 13) < 1048576.
Proof.
  intros dot k Hdot Hk.
  pose proof (mant_poly3_exact_bound k Hk) as [_ Hm].
  rewrite Z.shiftr_div_pow2 by lia. change (2 ^ 13) with 8192.
  assert (Hprod : -1944254176 <= dot * mant_poly3 k <= 1944254176) by nia.
  assert (Hlo : -237336 <= (dot * mant_poly3 k) / 8192) by (apply Z.div_le_lower_bound; lia).
  assert (Hhi : (dot * mant_poly3 k) / 8192 <= 237336) by (apply Z.div_le_upper_bound; lia).
  lia.
Qed.

Theorem mant_poly3_term_err_bound : forall dot k,
  Z.abs dot <= 32 * 127 * 127 ->
  0 <= k < 256 ->
  Z.abs (Z.shiftr (dot * mant_poly3 k) 13 - Z.shiftr (dot * mant_ref k) 13) <= 64.
Proof.
  intros dot k Hdot Hk.
  pose proof (mant_poly3_exact_bound k Hk) as [Herr _].
  rewrite !Z.shiftr_div_pow2 by lia. change (2 ^ 13) with 8192.
  assert (Hdiff : Z.abs (dot * mant_poly3 k - dot * mant_ref k) <= 516128).
  { replace (dot * mant_poly3 k - dot * mant_ref k) with (dot * (mant_poly3 k - mant_ref k)) by ring.
    rewrite Z.abs_mul. nia. }
  set (a := dot * mant_poly3 k) in *.
  set (b := dot * mant_ref k) in *.
  pose proof (Z_div_mod_eq_full a 8192) as Ha.
  pose proof (Z_div_mod_eq_full b 8192) as Hb.
  pose proof (Z.mod_pos_bound a 8192 ltac:(lia)) as Hma.
  pose proof (Z.mod_pos_bound b 8192 ltac:(lia)) as Hmb.
  lia.
Qed.

(* 4-wide register-resident SIMD accumulator merge (AVX-512 / AVX2 / NEON / scalar) *)
Definition acc_merge_x4
    (s0 s1 s2 s3 q0 q1 q2 q3 c0 c1 c2 c3 cq0 cq1 cq2 cq3 : Z)
    : (Z * Z) * (Z * Z) * (Z * Z) * (Z * Z) :=
  (acc_merge_vec_step s0 q0 c0 cq0,
   acc_merge_vec_step s1 q1 c1 cq1,
   acc_merge_vec_step s2 q2 c2 cq2,
   acc_merge_vec_step s3 q3 c3 cq3).

Theorem acc_merge_x4_invariant :
  forall s0 s1 s2 s3 q0 q1 q2 q3 c0 c1 c2 c3 cq0 cq1 cq2 cq3 : Z,
  Z.abs s0 < 1048576 -> Z.abs s1 < 1048576 ->
  Z.abs s2 < 1048576 -> Z.abs s3 < 1048576 ->
  Z.abs c0 < 1048576 -> Z.abs c1 < 1048576 ->
  Z.abs c2 < 1048576 -> Z.abs c3 < 1048576 ->
  let '(r0, r1, r2, r3) := acc_merge_x4 s0 s1 s2 s3 q0 q1 q2 q3 c0 c1 c2 c3 cq0 cq1 cq2 cq3 in
  Z.abs (fst r0) < 1048576 /\ Z.abs (fst r1) < 1048576 /\
  Z.abs (fst r2) < 1048576 /\ Z.abs (fst r3) < 1048576.
Proof.
  intros. unfold acc_merge_x4.
  repeat split; apply acc_merge_vec_step_invariant; assumption.
Qed.

(* Attention V-accumulation term bound: |vq| <= 127, m127 = 127 * mant_poly3 k *)
Theorem v_acc_term_no_overflow : forall vq k,
  Z.abs vq <= 127 ->
  0 <= k < 256 ->
  0 <= 127 * mant_poly3 k <= 478409 /\
  -2147483648 <= vq * (127 * mant_poly3 k) <= 2147483647 /\
  Z.abs (Z.shiftr (vq * (127 * mant_poly3 k)) 13) <= 7417 /\
  Z.abs (Z.shiftr (vq * (127 * mant_poly3 k)) 13) < 1048576.
Proof.
  intros vq k Hvq Hk.
  pose proof (mant_poly3_exact_bound k Hk) as [_ Hm].
  rewrite Z.shiftr_div_pow2 by lia. change (2 ^ 13) with 8192.
  assert (Hm127 : 0 <= 127 * mant_poly3 k <= 478409) by nia.
  assert (Hprod : -60757943 <= vq * (127 * mant_poly3 k) <= 60757943) by nia.
  assert (Hlo : -7417 <= (vq * (127 * mant_poly3 k)) / 8192) by (apply Z.div_le_lower_bound; lia).
  assert (Hhi : (vq * (127 * mant_poly3 k)) / 8192 <= 7417) by (apply Z.div_le_upper_bound; lia).
  lia.
Qed.

(* --------------------------------------------------------------------- *)
(* 8. 8-wide AVX2 (__m256i) register-resident accumulator (acc_merge_x8) *)
(* --------------------------------------------------------------------- *)

Definition acc_merge_x8
    (s0 s1 s2 s3 s4 s5 s6 s7 q0 q1 q2 q3 q4 q5 q6 q7
     c0 c1 c2 c3 c4 c5 c6 c7 cq0 cq1 cq2 cq3 cq4 cq5 cq6 cq7 : Z) :=
  (acc_merge_x4 s0 s1 s2 s3 q0 q1 q2 q3 c0 c1 c2 c3 cq0 cq1 cq2 cq3,
   acc_merge_x4 s4 s5 s6 s7 q4 q5 q6 q7 c4 c5 c6 c7 cq4 cq5 cq6 cq7).

Theorem acc_merge_x8_invariant :
  forall s0 s1 s2 s3 s4 s5 s6 s7 q0 q1 q2 q3 q4 q5 q6 q7
         c0 c1 c2 c3 c4 c5 c6 c7 cq0 cq1 cq2 cq3 cq4 cq5 cq6 cq7 : Z,
  Z.abs s0 < 1048576 -> Z.abs s1 < 1048576 -> Z.abs s2 < 1048576 -> Z.abs s3 < 1048576 ->
  Z.abs s4 < 1048576 -> Z.abs s5 < 1048576 -> Z.abs s6 < 1048576 -> Z.abs s7 < 1048576 ->
  Z.abs c0 < 1048576 -> Z.abs c1 < 1048576 -> Z.abs c2 < 1048576 -> Z.abs c3 < 1048576 ->
  Z.abs c4 < 1048576 -> Z.abs c5 < 1048576 -> Z.abs c6 < 1048576 -> Z.abs c7 < 1048576 ->
  let '((r0, r1, r2, r3), (r4, r5, r6, r7)) :=
    acc_merge_x8 s0 s1 s2 s3 s4 s5 s6 s7 q0 q1 q2 q3 q4 q5 q6 q7
                 c0 c1 c2 c3 c4 c5 c6 c7 cq0 cq1 cq2 cq3 cq4 cq5 cq6 cq7 in
  Z.abs (fst r0) < 1048576 /\ Z.abs (fst r1) < 1048576 /\
  Z.abs (fst r2) < 1048576 /\ Z.abs (fst r3) < 1048576 /\
  Z.abs (fst r4) < 1048576 /\ Z.abs (fst r5) < 1048576 /\
  Z.abs (fst r6) < 1048576 /\ Z.abs (fst r7) < 1048576.
Proof.
  intros. unfold acc_merge_x8, acc_merge_x4.
  repeat split; apply acc_merge_vec_step_invariant; assumption.
Qed.

(* --------------------------------------------------------------------- *)
(* 9. Fused FWHT32 int32 -> signed int8 quantization (zero int32 OV)     *)
(* --------------------------------------------------------------------- *)

Definition rot32_quant_rec (max_abs : Z) : Z :=
  (127 * 32768 + Z.shiftr max_abs 1) / max_abs.

Definition rot32_quant_mag (abs_x rec : Z) : Z :=
  Z.min 127 (Z.shiftr (abs_x * rec + 16384) 15).

Theorem rot32_i32_quant_no_overflow : forall abs_x max_abs,
  1 <= max_abs <= 120544 ->
  0 <= abs_x <= max_abs ->
  let rec := rot32_quant_rec max_abs in
  0 <= rec <= 4161536 /\
  0 <= abs_x * rec <= 4221808 /\
  0 <= abs_x * rec + 16384 <= 4238192 /\
  0 <= rot32_quant_mag abs_x rec <= 127.
Proof.
  intros abs_x max_abs Hmax Hx. cbv zeta.
  unfold rot32_quant_rec, rot32_quant_mag.
  rewrite !Z.shiftr_div_pow2 by lia. change (2 ^ 1) with 2. change (2 ^ 15) with 32768.
  assert (Hhalf : 0 <= max_abs / 2 <= 60272).
  { split; [apply Z.div_le_lower_bound; lia | apply Z.div_le_upper_bound; lia]. }
  assert (Hrec_lo : 0 <= (127 * 32768 + max_abs / 2) / max_abs) by (apply Z.div_le_lower_bound; lia).
  assert (Hrec_hi : (127 * 32768 + max_abs / 2) / max_abs <= 4161536).
  { apply Z.div_le_upper_bound; [lia |].
    destruct (Z.eq_dec max_abs 1) as [-> | Hne]; [replace (1 / 2) with 0 by reflexivity; lia | lia]. }
  assert (Hmul_ub : max_abs * ((127 * 32768 + max_abs / 2) / max_abs) <= 127 * 32768 + max_abs / 2).
  { pose proof (Z_div_mod_eq_full (127 * 32768 + max_abs / 2) max_abs) as Hdm.
    pose proof (Z.mod_pos_bound (127 * 32768 + max_abs / 2) max_abs ltac:(lia)) as Hm.
    lia. }
  assert (Hprod : 0 <= abs_x * ((127 * 32768 + max_abs / 2) / max_abs) <= 4221808) by nia.
  assert (Hq_lo : 0 <= (abs_x * ((127 * 32768 + max_abs / 2) / max_abs) + 16384) / 32768)
    by (apply Z.div_le_lower_bound; lia).
  lia.
Qed.

(* --------------------------------------------------------------------- *)
(* 10. Hadamard-mode (hmodes) row-wise FWHT int32 bound & B>=4 gating    *)
(* --------------------------------------------------------------------- *)

(* For any nb_pow2 = 2^k with k <= 16 (n_embd <= 2^21), row-wise FWHT of
   |x_i| <= 3767 stays strictly inside signed int32: 2^16 * 3767 = 246874112. *)
Theorem hmodes_fwht_i32_no_overflow : forall k y,
  0 <= k <= 16 ->
  Z.abs y <= 2 ^ k * 3767 ->
  -2147483648 <= y <= 2147483647.
Proof.
  intros k y Hk Hy.
  assert (Hpow : 2 ^ k <= 2 ^ 16) by (apply Z.pow_le_mono_r; lia).
  change (2 ^ 16) with 65536 in Hpow.
  lia.
Qed.

(* When a quantized tensor has B >= 6 (m7/m9), corr_k = 0; m5 uses corr_k = 2; m3 uses corr_k = 4. *)
Definition hmodes_corr_k (B : Z) : Z :=
  if B <=? 3 then 4
  else if B <=? 5 then 2
  else 0.

Theorem hmodes_gate_b_ge_6_exact : forall B,
  6 <= B -> hmodes_corr_k B = 0.
Proof.
  intros B HB. unfold hmodes_corr_k.
  destruct (Z.leb_spec B 3); [lia|].
  destruct (Z.leb_spec B 5); [lia | reflexivity].
Qed.
