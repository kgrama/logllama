(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_pure_log.v -- Single pure-logarithmic PTLF16 specification.      *)
(*                                                                       *)
(* Unified encoding: decode(c) = (-1)^sign * T^((r - 16384) / 256).      *)
(* Extracted directly to OCaml and C99 via ptlf_extract.v + ocaml_to_c.  *)
(* ===================================================================== *)

From Stdlib Require Import List ZArith Bool Lia.
From PTLF Require Import ptlf16 ptlf_quant ptlf_ops ptlf_mformats.
Import ListNotations.

Open Scope Z_scope.

Definition p16_mant_vals : list Z := [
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

Definition p16_inv_q_vals : list Z :=
  [2048; 1113; 605; 329; 179; 97; 53; 29; 16; 9; 5; 3; 1; 1].

Definition p16_k_lut_vals : list Z := [
  0; 1; 2; 3; 4; 4; 5; 6; 7; 8; 9; 9; 10; 11; 12; 13;
  13; 14; 15; 16; 16; 17; 18; 19; 20; 20; 21; 22; 23; 24; 24; 25;
  26; 27; 27; 28; 29; 30; 30; 31; 32; 33; 33; 34; 35; 36; 37; 37;
  38; 39; 40; 40; 41; 42; 42; 43; 44; 45; 45; 46; 47; 48; 48; 49;
  50; 51; 51; 52; 53; 53; 54; 55; 56; 56; 57; 58; 58; 59; 60; 61;
  61; 62; 63; 63; 64; 65; 66; 66; 67; 68; 68; 69; 70; 70; 71; 72;
  73; 73; 74; 75; 75; 76; 77; 77; 78; 79; 79; 80; 81; 81; 82; 83;
  83; 84; 85; 85; 86; 87; 87; 88; 89; 89; 90; 91; 91; 92; 93; 93;
  94; 95; 95; 96; 97; 97; 98; 99; 99; 100; 101; 101; 102; 103; 103; 104;
  104; 105; 106; 106; 107; 108; 108; 109; 110; 110; 111; 111; 112; 113; 113; 114;
  115; 115; 116; 116; 117; 118; 118; 119; 120; 120; 121; 121; 122; 123; 123; 124;
  124; 125; 126; 126; 127; 127; 128; 129; 129; 130; 130; 131; 132; 132; 133; 133;
  134; 135; 135; 136; 136; 137; 138; 138; 139; 139; 140; 141; 141; 142; 142; 143;
  144; 144; 145; 145; 146; 146; 147; 148; 148; 149; 149; 150; 150; 151; 152; 152;
  153; 153; 154; 154; 155; 156; 156; 157; 157; 158; 158; 159; 160; 160; 161; 161;
  162; 162; 163; 163; 164; 165; 165; 166; 166; 167; 167; 168; 168; 169; 170; 170;
  171; 171; 172; 172; 173; 173; 174; 174; 175; 176; 176; 177; 177; 178; 178; 179;
  179; 180; 180; 181; 181; 182; 182; 183; 184; 184; 185; 185; 186; 186; 187; 187;
  188; 188; 189; 189; 190; 190; 191; 191; 192; 192; 193; 193; 194; 195; 195; 196;
  196; 197; 197; 198; 198; 199; 199; 200; 200; 201; 201; 202; 202; 203; 203; 204;
  204; 205; 205; 206; 206; 207; 207; 208; 208; 209; 209; 210; 210; 211; 211; 212;
  212; 213; 213; 214; 214; 215; 215; 216; 216; 217; 217; 218; 218; 219; 219; 220;
  220; 221; 221; 222; 222; 222; 223; 223; 224; 224; 225; 225; 226; 226; 227; 227;
  228; 228; 229; 229; 230; 230; 231; 231; 232; 232; 233; 233; 233; 234; 234; 235;
  235; 236; 236; 237; 237; 238; 238; 239; 239; 240; 240; 240; 241; 241; 242; 242;
  243; 243; 244; 244; 245; 245; 246; 246; 246; 247; 247; 248; 248; 249; 249; 250;
  250; 251; 251; 251; 252; 252; 253; 253; 254; 254; 255; 255; 255; 255
].

Definition mant_at (k : Z) : Z := nth (Z.to_nat k) p16_mant_vals 2048.
Definition inv_q_at (d : Z) : Z := nth (Z.to_nat d) p16_inv_q_vals 0.
Definition k_lut_at (i : Z) : Z := nth (Z.to_nat i) p16_k_lut_vals 0.

Fixpoint enc_hi_loop (fuel : nat) (q_out s : Z) : Z * Z :=
  match fuel with
  | O => (q_out, s)
  | S fuel' =>
      if s <? 7714527 then (q_out, s)
      else
        let s' := if 60000000 <=? s then Z.shiftr s 12 * 2227 else Z.shiftr (Z.shiftr s 6 * 2227) 6 in
        enc_hi_loop fuel' (q_out + 1) s'
  end.

Fixpoint enc_lo_loop (fuel : nat) (q_out s : Z) : Z * Z :=
  match fuel with
  | O => (q_out, s)
  | S fuel' =>
      if 4194304 <=? s then (q_out, s)
      else
        let s' := Z.shiftr (Z.shiftr s 5 * 3767) 6 in
        if s' <=? 0 then (q_out - 1, 0)
        else enc_lo_loop fuel' (q_out - 1) s'
  end.

Definition p16_encode_mant_z (neg : bool) (q_out s : Z) : Z :=
  if s <=? 0 then 0
  else
    let '(q1, s1) := enc_hi_loop 64 q_out s in
    let '(q2, s2) := enc_lo_loop 64 q1 s1 in
    if s2 <=? 0 then 0
    else
      let idx0 := Z.shiftr (Z.shiftr s2 11 - 2048) 2 in
      let idx := if idx0 <? 0 then 0 else if 429 <? idx0 then 429 else idx0 in
      let k := k_lut_at idx in
      let r_raw := q2 * RUNGS16 + k + BIAS16 in
      let r_out := if r_raw <? 1 then 1 else if CODE_MAX16 <? r_raw then CODE_MAX16 else r_raw in
      if neg then Z.lor SIGN16 r_out else r_out.

Definition p16_combine_ge_z (neg1 : bool) (r1 : Z) (same : bool) (r2 : Z) : Z :=
  let diff := r1 - r2 in
  if andb (negb same) (diff =? 0) then 0
  else if 2848 <=? diff then (if neg1 then Z.lor SIGN16 r1 else r1)
  else
    let e2 := - diff in
    let q2 := p16_q e2 in
    let k2 := p16_k e2 in
    let d  := - q2 in
    let v1 := 2048 * 2048 in
    let v2 := if d <? ADD_CUTOFF then mant_at k2 * inv_q_at d else 0 in
    if same then
      let c := p16_encode_mant_z false 0 (v1 + v2) in
      let dr := code_r c - BIAS16 in
      let delta := if 0 <? dr then dr else 0 in
      let r_out := if CODE_MAX16 <? r1 + delta then CODE_MAX16 else r1 + delta in
      if neg1 then Z.lor SIGN16 r_out else r_out
    else
      let s := v1 - v2 in
      let delta :=
        if s <=? 0 then CODE_MAX16
        else
          let c := p16_encode_mant_z false 0 s in
          let dr := BIAS16 - code_r c in
          if 0 <? dr then dr else 0 in
      let r_out := r1 - delta in
      if r_out <=? 0 then 0
      else if neg1 then Z.lor SIGN16 r_out else r_out.

Definition p16_add_z (c1 c2 : Z) : Z :=
  let r1 := code_r c1 in
  let r2 := code_r c2 in
  if r1 =? 0 then (if r2 =? 0 then 0 else c2)
  else if r2 =? 0 then c1
  else
    let n1 := code_neg c1 in
    let n2 := code_neg c2 in
    let same := Bool.eqb n1 n2 in
    if r2 <=? r1 then p16_combine_ge_z n1 r1 same r2
    else p16_combine_ge_z n2 r2 same r1.

Definition p16_sub_z (c1 c2 : Z) : Z := p16_add_z c1 (p16_neg c2).

Definition p16_mul_z (c1 c2 : Z) : Z :=
  let r1 := code_r c1 in
  let r2 := code_r c2 in
  if orb (r1 =? 0) (r2 =? 0) then 0
  else
    let neg := xorb (code_neg c1) (code_neg c2) in
    let r_raw := r1 + r2 - BIAS16 in
    let r := if r_raw <? 1 then 1 else if CODE_MAX16 <? r_raw then CODE_MAX16 else r_raw in
    if neg then Z.lor SIGN16 r else r.

Definition p16_div_z (c1 c2 : Z) : Z :=
  let r1 := code_r c1 in
  let r2 := code_r c2 in
  if orb (r1 =? 0) (r2 =? 0) then 0
  else
    let neg := xorb (code_neg c1) (code_neg c2) in
    let r_raw := r1 - r2 + BIAS16 in
    let r := if r_raw <? 1 then 1 else if CODE_MAX16 <? r_raw then CODE_MAX16 else r_raw in
    if neg then Z.lor SIGN16 r else r.

Fixpoint exp_mul_loop (n : nat) (mval : Z) : Z :=
  match n with
  | O => mval
  | S n' => exp_mul_loop n' (Z.shiftr (mval * 3767) 11)
  end.

Definition p16_exp_z (c : Z) : Z :=
  let r := code_r c in
  if r =? 0 then ONE16
  else
    let t := p16_mul_z c INV_LN_T16 in
    let rt := code_r t in
    if rt =? 0 then ONE16
    else
      let neg := code_neg t in
      let et := rt - BIAS16 in
      let qt := p16_q et in
      let kt := p16_k et in
      if 7 <=? qt then (if neg then 1 else CODE_MAX16)
      else if qt <? -13 then ONE16
      else
        let mval0 := mant_at kt in
        let mval :=
          if 0 <=? qt then exp_mul_loop (Z.to_nat qt) mval0
          else Z.shiftr (mval0 * inv_q_at (- qt)) 11 in
        let de := Z.shiftr (mval + 4) 3 in
        let rp := if neg then BIAS16 - de else BIAS16 + de in
        if rp <? 1 then 1 else if CODE_MAX16 <? rp then CODE_MAX16 else rp.

Definition p16_sig_z (c : Z) : Z :=
  p16_div_z ONE16 (p16_add_z ONE16 (p16_exp_z (p16_neg c))).

Definition p16_silu_z (c : Z) : Z := p16_mul_z c (p16_sig_z c).
Definition p16_swiglu_z (g u : Z) : Z := p16_mul_z (p16_silu_z g) u.

Fixpoint of_pos_s_loop (fuel : nat) (q s : Z) : Z * Z :=
  match fuel with
  | O => (q, s)
  | S fuel' =>
      if s <? 3767 then (q, s)
      else of_pos_s_loop fuel' (q + 1) (Z.shiftr (Z.shiftr s 4 * 2227 + 128) 8)
  end.

Definition p16_of_pos_int_z (n : Z) : Z :=
  if n <=? 0 then 0
  else if n =? 1 then ONE16
  else
    let '(q, s) := of_pos_s_loop 64 0 (Z.shiftl n 11) in
    p16_encode_mant_z false q (Z.shiftl s 11).

Definition p16_ln_z (c : Z) : Z :=
  let r := code_r c in
  if r =? 0 then Z.lor SIGN16 CODE_MAX16
  else
    let d := r - BIAS16 in
    if d =? 0 then 0
    else
      let abs_d := p16_of_pos_int_z (if d <? 0 then - d else d) in
      let res := p16_div_z abs_d 18922 in
      if d <? 0 then p16_neg res else res.

Definition p16_softplus_z (x : Z) : Z :=
  if code_r x =? 0 then p16_ln_z (p16_of_pos_int_z 2)
  else if negb (code_neg x) then p16_add_z x (p16_ln_z (p16_add_z ONE16 (p16_exp_z (p16_neg x))))
  else p16_ln_z (p16_add_z ONE16 (p16_exp_z x)).

Definition p16_inv_sqrt_dim_z (d : Z) : Z :=
  p16_rsqrt (p16_of_pos_int_z d).

Definition had_trib_corr_z (k : Z) : Z :=
  if k =? 0 then 16384 else if k =? 1 then 16605 else if k =? 2 then 16314
  else if k =? 3 then 16534 else if k =? 4 then 16243 else 16464.

Definition ptlf_select_bpw_z (b_user rank role : Z) : Z :=
  if orb (negb (rank =? 2)) (negb (role =? 7)) then 7
  else if b_user <? 2 then 2 else if 7 <? b_user then 7 else b_user.

(* Core algebraic proofs on pure-log PTLF16 *)
Theorem p16_add_z_comm : forall a b, p16_add_z a b = p16_add_z b a.
Proof.
  intros a b. unfold p16_add_z.
  destruct (code_r a =? 0) eqn:Ha; destruct (code_r b =? 0) eqn:Hb; try reflexivity.
  destruct (code_r b <=? code_r a) eqn:Hle; destruct (code_r a <=? code_r b) eqn:Hge;
    try (destruct (code_neg a), (code_neg b); reflexivity).
  - assert (Heq : code_r a = code_r b) by (apply Z.leb_le in Hle; apply Z.leb_le in Hge; lia).
    rewrite Heq. destruct (code_neg a), (code_neg b); simpl; try reflexivity;
      unfold p16_combine_ge_z; rewrite Z.sub_diag, Z.eqb_refl; reflexivity.
  - apply Z.leb_gt in Hle; apply Z.leb_gt in Hge; lia.
Qed.

Theorem p16_mul_z_comm : forall a b, p16_mul_z a b = p16_mul_z b a.
Proof.
  intros a b. unfold p16_mul_z.
  rewrite orb_comm, xorb_comm, Z.add_comm. reflexivity.
Qed.

Theorem p16_sub_z_self : forall a, p16_sub_z a a = 0.
Proof.
  intros a. unfold p16_sub_z, p16_add_z, p16_neg, p16_combine_ge_z.
  destruct (code_r a =? 0) eqn:Ha; [reflexivity|].
  assert (Hnz : code_r a <> 0) by (apply Z.eqb_neq; exact Ha).
  assert (Hra : code_r (Z.lxor (Z.land a 65535) SIGN16) = code_r a).
  { unfold code_r, CODE_MAX16, SIGN16. apply Z.bits_inj'; intros n Hn.
    rewrite !Z.land_spec, Z.lxor_spec, Z.land_spec.
    replace 32767 with (Z.ones 15) by reflexivity.
    replace 65535 with (Z.ones 16) by reflexivity.
    replace 32768 with (2 ^ 15) by reflexivity.
    destruct (Z.lt_ge_cases n 15) as [H15|H15].
    - rewrite !Z.ones_spec_low by lia.
      rewrite Z.pow2_bits_false by lia.
      rewrite Bool.xorb_false_r, !Bool.andb_true_r. reflexivity.
    - rewrite (Z.ones_spec_high 15 n) by lia.
      rewrite !Bool.andb_false_r. reflexivity. }
  rewrite Hra, Ha, Z.leb_refl, Z.sub_diag, Z.eqb_refl.
  assert (Hna : code_neg (Z.lxor (Z.land a 65535) SIGN16) = negb (code_neg a)).
  { unfold code_neg, SIGN16.
    assert (Hb : Z.testbit (Z.land (Z.lxor (Z.land a 65535) 32768) 32768) 15 = negb (Z.testbit (Z.land a 32768) 15)).
    { rewrite !Z.land_spec, Z.lxor_spec, Z.land_spec.
      assert (Ht1 : Z.testbit 32768 15 = true) by reflexivity.
      assert (Ht2 : Z.testbit 65535 15 = true) by reflexivity.
      rewrite Ht1, Ht2, !andb_true_r, xorb_true_r. reflexivity. }
    assert (Hiff : forall x, (Z.land x 32768 =? 0) = negb (Z.testbit (Z.land x 32768) 15)).
    { intro x. destruct (Z.eqb_spec (Z.land x 32768) 0) as [Hz|Hnz'].
      - rewrite Hz, Z.bits_0. reflexivity.
      - destruct (Z.testbit (Z.land x 32768) 15) eqn:Ht; [reflexivity|].
        exfalso. apply Hnz'. apply Z.bits_inj'; intros m Hm.
        rewrite Z.bits_0, Z.land_spec.
        destruct (Z.eq_dec m 15) as [->|Hne].
        + rewrite <- Z.land_spec. exact Ht.
        + replace 32768 with (2 ^ 15) by reflexivity.
          rewrite Z.pow2_bits_false by lia. apply andb_false_r. }
    rewrite !Hiff, Hb, !negb_involutive. reflexivity. }
  rewrite Hna. destruct (code_neg a); reflexivity.
Qed.
