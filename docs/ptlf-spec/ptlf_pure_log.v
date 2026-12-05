(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_pure_log.v -- Single pure-logarithmic PTLF16 specification.      *)
(*                                                                       *)
(* Unified encoding: decode(c) = (-1)^sign * T^((r - 16384) / 256).      *)
(* Extracted directly to OCaml and C99 via ptlf_extract.v + ocaml_to_c.  *)
(* ===================================================================== *)

From Stdlib Require Import List ZArith Bool Lia.
From PTLF Require Import ptlf16 ptlf_quant ptlf_ops ptlf_mformats ptlf_amx_epilogue.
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

(* Algebraic Tribonacci integer sequence (t_0=0, t_1=0, t_2=1, t_n = t_{n-1}+t_{n-2}+t_{n-3})
   at base M = 18 (t_18 = 10609, t_19 = 19513) + 33-entry Q2 sub-rung table (stride 8).
   All intermediates fit strictly within signed int32_t (max <= 9.01e8 < 2^31). *)
Definition trib_seq_vals : list Z := [
  0; 0; 1; 1; 2; 4; 7; 13; 24; 44; 81; 149; 274; 504; 927; 1705; 3136; 5768; 10609; 19513
].

Definition trib_sub_q2_vals : list Z := [
  42436; 43252; 44083; 44931; 45795; 46675; 47573; 48487;
  49419; 50369; 51338; 52325; 53331; 54356; 55401; 56466;
  57552; 58658; 59786; 60935; 62107; 63301; 64518; 65758;
  67023; 68311; 69625; 70963; 72327; 73718; 75135; 76580;
  78052
].

Definition TRIB_M18   : Z := 10609.
Definition TRIB_M19   : Z := 19513.
Definition TRIB_ONE_N : Z := 450203524. (* 10609 * 42436 *)
Definition TRIB_HI_N  : Z := 828053668. (* 10609 * 78052 *)

Definition trib_at (idx : Z) : Z :=
  if idx <? 0 then 0 else nth (Z.to_nat idx) trib_seq_vals 0.

Definition trib_mant_q2 (k : Z) : Z :=
  let idx := Z.shiftr k 3 in
  let rem := Z.land k 7 in
  let y0  := nth (Z.to_nat idx) trib_sub_q2_vals 42436 in
  let y1  := nth (Z.to_nat (idx + 1)) trib_sub_q2_vals 78052 in
  y0 + Z.shiftr ((y1 - y0) * rem + 4) 3.

Fixpoint trib_norm_down_loop (fuel : nat) (num q : Z) : Z * Z :=
  match fuel with
  | O => (num, q)
  | S fuel' =>
      if TRIB_ONE_N <=? num then (num, q)
      else
        let num' :=
          if num <=? 100000
          then (num * TRIB_M19 + Z.shiftr TRIB_M18 1) / TRIB_M18
          else ((num + Z.shiftr TRIB_M18 1) / TRIB_M18) * TRIB_M19 in
        trib_norm_down_loop fuel' num' (q - 1)
  end.

Definition trib_find_sub_idx (s : Z) : Z :=
  let i0 := if nth 16 trib_sub_q2_vals 0 <=? s then 16 else 0 in
  let i1 := if nth (Z.to_nat (i0 + 8)) trib_sub_q2_vals 0 <=? s then i0 + 8 else i0 in
  let i2 := if nth (Z.to_nat (i1 + 4)) trib_sub_q2_vals 0 <=? s then i1 + 4 else i1 in
  let i3 := if nth (Z.to_nat (i2 + 2)) trib_sub_q2_vals 0 <=? s then i2 + 2 else i2 in
  if nth (Z.to_nat (i3 + 1)) trib_sub_q2_vals 0 <=? s then i3 + 1 else i3.

Definition trib_encode_q2 (num q_base : Z) : Z :=
  let '(s_raw, q) :=
    if TRIB_HI_N <=? num
    then ((num + Z.shiftr TRIB_M19 1) / TRIB_M19, q_base + 1)
    else
      let '(num_n, q_n) := trib_norm_down_loop 20 num q_base in
      ((num_n + Z.shiftr TRIB_M18 1) / TRIB_M18, q_n) in
  let s := if 78052 <=? s_raw then 78051 else if s_raw <? 42436 then 42436 else s_raw in
  let lo := trib_find_sub_idx s in
  let y0 := nth (Z.to_nat lo) trib_sub_q2_vals 42436 in
  let y1 := nth (Z.to_nat (lo + 1)) trib_sub_q2_vals 78052 in
  let span := if y1 - y0 <=? 0 then 1 else y1 - y0 in
  let rem := ((s - y0) * 8 + Z.shiftr span 1) / span in
  q * 256 + lo * 8 + rem.

Definition trib_diff_num2 (diff : Z) : Z :=
  if diff <=? 0 then TRIB_ONE_N
  else
    let q := (diff + 255) / 256 in
    let k := q * 256 - diff in
    trib_at (18 - q) * trib_mant_q2 k.

Definition p16_log1p_part (diff : Z) : Z :=
  if 2848 <=? diff then 0
  else
    let dr := trib_encode_q2 (TRIB_ONE_N + trib_diff_num2 diff) 0 in
    if dr <? 0 then 0 else dr.

Definition p16_log1m_part (diff : Z) : Z :=
  if diff <=? 0 then CODE_MAX16
  else if 2848 <=? diff then 0
  else
    let rem_num := TRIB_ONE_N - trib_diff_num2 diff in
    if rem_num <=? 0 then CODE_MAX16
    else
      let dr := - trib_encode_q2 rem_num 0 in
      if dr <? 0 then 0 else dr.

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
  else if same then
    let delta := p16_log1p_part diff in
    let r_out := if CODE_MAX16 <? r1 + delta then CODE_MAX16 else r1 + delta in
    if neg1 then Z.lor SIGN16 r_out else r_out
  else
    let delta := p16_log1m_part diff in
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
  if orb (negb (rank =? 2)) (negb (role =? 7)) then 10
  else if b_user <? 2 then 2 else if 8 <? b_user then 8 else b_user.

(* Unified m-format system:
   - m10 (10-bit signed [-511..511], packed 3 per uint32_t) for sensitive tensors
   - m8..m2 (0..255 .. 0..3) for 2D linear weights; working activations use m8 *)
Definition m_lin_levels (B : Z) : Z :=
  if 10 <=? B then 511 else Z.shiftl 1 B - 1.

Definition m_quant_lin_mag (B max_abs abs_x : Z) : Z :=
  if max_abs <=? 0 then 0
  else
    let lvls := m_lin_levels B in
    let q := div_rnd (abs_x * lvls) max_abs in
    Z.min lvls q.

(* Q18 reciprocal quantizer for mN (B <= 10, max_abs <= 120256 -> prod < 2^30) *)
Definition m_quant_lin_rec (B max_abs : Z) : Z :=
  if max_abs <=? 0 then 0
  else div_rnd (Z.shiftl (m_lin_levels B) 18) max_abs.

Definition m_quant_lin_mag_rec (lvls abs_x rec : Z) : Z :=
  Z.min lvls (Z.shiftr (abs_x * rec + 131072) 18).

(* Normalize 32-lane (mB x m8) signed dot product for >> 13 accumulator merge *)
Definition m_dot_norm_shift (B dot : Z) : Z :=
  if B <? 6 then Z.shiftl dot (6 - B)
  else if B =? 6 then dot
  else Z.shiftr (dot + Z.shiftl 1 (B - 7)) (B - 6).

Definition m_dot_had5_scale (B : Z) : Z :=
  if B =? 2 then 16587
  else if B =? 3 then 16522
  else if B =? 4 then 16493
  else if B =? 5 then 16479
  else if B =? 6 then 16472
  else if B =? 7 then 16469
  else 16467.

Theorem m_dot_norm_bounds_m10 : forall dot,
  Z.abs dot <= 32 * 511 * 255 ->
  Z.abs (m_dot_norm_shift 10 dot) <= 260611.
Proof.
  intros dot Hdot. unfold m_dot_norm_shift. simpl.
  rewrite Z.shiftr_div_pow2 by lia. change (2 ^ 4) with 16.
  assert (Hlo : -4169760 <= dot) by lia.
  assert (Hhi : dot <= 4169760) by lia.
  assert (Hd1 : -260611 <= (dot + 8) / 16) by (apply Z.div_le_lower_bound; lia).
  assert (Hd2 : (dot + 8) / 16 <= 260611) by (apply Z.div_le_upper_bound; lia).
  lia.
Qed.

Theorem m_dot_norm_bounds_m8 : forall dot,
  Z.abs dot <= 32 * 255 * 255 ->
  Z.abs (m_dot_norm_shift 8 dot) <= 520201.
Proof.
  intros dot Hdot. unfold m_dot_norm_shift. simpl.
  rewrite Z.shiftr_div_pow2 by lia. change (2 ^ 2) with 4.
  assert (Hlo : -2080800 <= dot) by lia.
  assert (Hhi : dot <= 2080800) by lia.
  assert (Hd1 : -520201 <= (dot + 2) / 4) by (apply Z.div_le_lower_bound; lia).
  assert (Hd2 : (dot + 2) / 4 <= 520201) by (apply Z.div_le_upper_bound; lia).
  lia.
Qed.

(* Linear mB level -> signed int8 magnitude [0..127]: round(127 * mag / (2^B - 1)).
   Matches Gaussian post-Hadamard block distribution without log-spacing gaps. *)
Definition m32_lin_level_i8 (B mag : Z) : Z :=
  let lvls := m32_levels B in
  if mag <=? 0 then 0
  else if lvls <=? mag then 127
  else div_rnd (127 * mag) lvls.

Theorem m32_lin_level_i8_b7_id : forall mag,
  0 <= mag <= 127 -> m32_lin_level_i8 7 mag = mag.
Proof.
  intros mag Hmag. unfold m32_lin_level_i8, m32_levels, div_rnd.
  change (2 ^ 7 - 1) with 127.
  destruct (Z.leb_spec mag 0); [lia|].
  destruct (Z.leb_spec 127 mag); [lia|].
  replace (2 * (127 * mag) + 127) with (mag * (2 * 127) + 127) by ring.
  symmetry; apply Z.div_unique with 127; lia.
Qed.

Theorem m32_lin_level_i8_bounds : forall B mag,
  2 <= B <= 7 -> 0 <= m32_lin_level_i8 B mag <= 127.
Proof.
  intros B mag HB. unfold m32_lin_level_i8, div_rnd.
  pose proof (m32_levels_pos B HB) as Hlv.
  destruct (Z.leb_spec mag 0); [lia|].
  destruct (Z.leb_spec (m32_levels B) mag); [lia|].
  split.
  - apply Z.div_pos; lia.
  - apply Z.lt_succ_r, Z.div_lt_upper_bound; lia.
Qed.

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

(* Two-level pre-aligned scale and q8-style integer accumulator primitives *)

Definition m_lin_i8_from_m8 (mag : Z) : Z :=
  div_rnd (mag * 127) 255.

Definition m_lin_i8_fast (mag : Z) : Z :=
  Z.shiftr ((mag * 127 + 127) * 257 + 257) 16.

Fixpoint check_m_lin_i8_fast (n : nat) : bool :=
  match n with
  | O => true
  | S n' =>
      let m := Z.of_nat n' in
      (m_lin_i8_fast m =? m_lin_i8_from_m8 m) &&
      (0 <=? m_lin_i8_fast m) &&
      (m_lin_i8_fast m <=? 127) &&
      check_m_lin_i8_fast n'
  end.

Lemma check_m_lin_i8_fast_ok : check_m_lin_i8_fast 256 = true.
Proof. vm_compute. reflexivity. Qed.

Lemma check_m_lin_i8_fast_sound : forall n m,
  check_m_lin_i8_fast n = true ->
  0 <= m < Z.of_nat n ->
  m_lin_i8_fast m = m_lin_i8_from_m8 m /\ 0 <= m_lin_i8_fast m <= 127.
Proof.
  induction n as [| n' IH]; intros m Hchk Hm.
  - lia.
  - simpl in Hchk.
    apply andb_prop in Hchk. destruct Hchk as [Hs1 Hrest].
    apply andb_prop in Hs1. destruct Hs1 as [Hs2 Hhi].
    apply andb_prop in Hs2. destruct Hs2 as [Heq Hlo].
    destruct (Z.eq_dec m (Z.of_nat n')) as [-> | Hneq].
    + apply Z.eqb_eq in Heq. apply Z.leb_le in Hlo. apply Z.leb_le in Hhi. lia.
    + apply IH; [exact Hrest | lia].
Qed.

Theorem m_lin_i8_fast_equiv : forall mag,
  0 <= mag <= 255 ->
  m_lin_i8_fast mag = m_lin_i8_from_m8 mag /\ 0 <= m_lin_i8_fast mag <= 127.
Proof.
  intros mag Hmag.
  apply (check_m_lin_i8_fast_sound 256 mag check_m_lin_i8_fast_ok). lia.
Qed.

Definition m_rel_scale_q12 (q_max_u sc : Z) : Z :=
  let r := code_r sc in
  if r =? 0 then 0
  else Z.shiftl (scale_down_binexp (mant_poly3 (Z.land r 255)) (q_max_u - Z.shiftr r 8)) 1.

Definition m_mulhrs_s16 (a b : Z) : Z :=
  Z.shiftr (a * b + 16384) 15.

Definition m_q8_chunk_len (B : Z) : Z :=
  if B <=? 7 then 16
  else if B <=? 8 then 4
  else 2.

Definition m_q8_dot_shift (B : Z) : Z :=
  if B <=? 10 then 0 else B - 8.

Definition m_q8_chunk_shift (B nb : Z) : Z :=
  let clen := m_q8_chunk_len B in
  let n_chunks := (nb + clen - 1) / clen in
  if n_chunks <=? 1 then 0
  else if n_chunks <=? 4 then 2
  else if n_chunks <=? 16 then 4
  else if n_chunks <=? 64 then 6
  else 8.

Definition m_q8_had_r_off (B : Z) : Z :=
  if B =? 2 then -2417
  else if B =? 3 then -2772
  else if B =? 4 then -3093
  else if B =? 5 then -3398
  else if B =? 6 then -3696
  else if B =? 7 then -3990
  else if B =? 8 then -4576
  else -4868.

(* Pack/unpack 3 signed 10-bit m10 lanes [-511..511] in one 32-bit word [0 .. 2^30 - 1] *)
Definition m10_enc_lane (q : Z) : Z :=
  Z.land q 1023.

Definition m10_dec_lane (u : Z) : Z :=
  Z.lxor (Z.land u 1023) 512 - 512.

Definition m10_pack3_u32 (q0 q1 q2 : Z) : Z :=
  m10_enc_lane q0 + Z.shiftl (m10_enc_lane q1) 10 + Z.shiftl (m10_enc_lane q2) 20.

Definition m10_unpack0 (w : Z) : Z := Z.lxor (Z.land w 1023) 512 - 512.
Definition m10_unpack1 (w : Z) : Z := m10_dec_lane (Z.shiftr w 10).
Definition m10_unpack2 (w : Z) : Z := m10_dec_lane (Z.shiftr w 20).

Fixpoint check_m10_enc_dec (n : nat) : bool :=
  match n with
  | O => true
  | S n' =>
      let q := Z.of_nat n' - 511 in
      (m10_dec_lane (m10_enc_lane q) =? q) && check_m10_enc_dec n'
  end.

Lemma check_m10_enc_dec_ok : check_m10_enc_dec 1023 = true.
Proof. vm_compute. reflexivity. Qed.

Lemma check_m10_enc_dec_sound : forall n q,
  check_m10_enc_dec n = true ->
  -511 <= q < Z.of_nat n - 511 ->
  m10_dec_lane (m10_enc_lane q) = q.
Proof.
  induction n as [| n' IH]; intros q Hchk Hq.
  - lia.
  - simpl in Hchk. apply andb_prop in Hchk. destruct Hchk as [Heq Hrest].
    destruct (Z.eq_dec q (Z.of_nat n' - 511)) as [-> | Hneq].
    + apply Z.eqb_eq in Heq. exact Heq.
    + apply IH; [exact Hrest | lia].
Qed.

Theorem m10_enc_dec_roundtrip : forall q,
  -511 <= q <= 511 -> m10_dec_lane (m10_enc_lane q) = q.
Proof.
  intros q Hq.
  apply (check_m10_enc_dec_sound 1023 q check_m10_enc_dec_ok). lia.
Qed.

Lemma m10_enc_lane_bounds : forall q,
  0 <= m10_enc_lane q < 1024.
Proof.
  intro q. unfold m10_enc_lane.
  replace 1023 with (Z.ones 10) by reflexivity.
  rewrite Z.land_ones by lia. apply Z.mod_pos_bound. lia.
Qed.

Theorem m10_pack3_bounds : forall q0 q1 q2,
  0 <= m10_pack3_u32 q0 q1 q2 < 1073741824.
Proof.
  intros q0 q1 q2. unfold m10_pack3_u32.
  pose proof (m10_enc_lane_bounds q0).
  pose proof (m10_enc_lane_bounds q1).
  pose proof (m10_enc_lane_bounds q2).
  rewrite !Z.shiftl_mul_pow2 by lia.
  change (2 ^ 10) with 1024. change (2 ^ 20) with 1048576. lia.
Qed.

Lemma m10_dec_lane_land : forall x,
  m10_dec_lane x = m10_dec_lane (Z.land x 1023).
Proof.
  intro x. unfold m10_dec_lane. rewrite <- Z.land_assoc, Z.land_diag. reflexivity.
Qed.

Theorem m10_pack3_roundtrip : forall q0 q1 q2,
  -511 <= q0 <= 511 ->
  -511 <= q1 <= 511 ->
  -511 <= q2 <= 511 ->
  m10_unpack0 (m10_pack3_u32 q0 q1 q2) = q0 /\
  m10_unpack1 (m10_pack3_u32 q0 q1 q2) = q1 /\
  m10_unpack2 (m10_pack3_u32 q0 q1 q2) = q2.
Proof.
  intros q0 q1 q2 H0 H1 H2.
  unfold m10_unpack0, m10_unpack1, m10_unpack2, m10_pack3_u32.
  set (u0 := m10_enc_lane q0). set (u1 := m10_enc_lane q1). set (u2 := m10_enc_lane q2).
  pose proof (m10_enc_lane_bounds q0) as B0; fold u0 in B0.
  pose proof (m10_enc_lane_bounds q1) as B1; fold u1 in B1.
  pose proof (m10_enc_lane_bounds q2) as B2; fold u2 in B2.
  rewrite !Z.shiftl_mul_pow2 by lia.
  change (2 ^ 10) with 1024. change (2 ^ 20) with 1048576.
  set (w := u0 + u1 * 1024 + u2 * 1048576).
  assert (EL0 : Z.land w 1023 = u0).
  { replace 1023 with (Z.ones 10) by reflexivity. rewrite Z.land_ones by lia.
    change (2 ^ 10) with 1024. unfold w.
    replace (u0 + u1 * 1024 + u2 * 1048576) with (1024 * (u1 + u2 * 1024) + u0) by ring.
    symmetry. apply Z.mod_unique with (u1 + u2 * 1024); lia. }
  assert (ES1 : Z.shiftr w 10 = u1 + u2 * 1024).
  { rewrite Z.shiftr_div_pow2 by lia. change (2 ^ 10) with 1024. unfold w.
    replace (u0 + u1 * 1024 + u2 * 1048576) with (1024 * (u1 + u2 * 1024) + u0) by ring.
    symmetry. apply Z.div_unique with u0; lia. }
  assert (EL1 : Z.land (Z.shiftr w 10) 1023 = u1).
  { rewrite ES1. replace 1023 with (Z.ones 10) by reflexivity. rewrite Z.land_ones by lia.
    change (2 ^ 10) with 1024.
    replace (u1 + u2 * 1024) with (1024 * u2 + u1) by ring.
    symmetry. apply Z.mod_unique with u2; lia. }
  assert (ES2 : Z.shiftr w 20 = u2).
  { rewrite Z.shiftr_div_pow2 by lia. change (2 ^ 20) with 1048576. unfold w.
    replace (u0 + u1 * 1024 + u2 * 1048576) with (1048576 * u2 + (u0 + u1 * 1024)) by ring.
    symmetry. apply Z.div_unique with (u0 + u1 * 1024); lia. }
  assert (EL2 : Z.land (Z.shiftr w 20) 1023 = u2).
  { rewrite ES2. replace 1023 with (Z.ones 10) by reflexivity. rewrite Z.land_ones by lia.
    apply Z.mod_small. change (2 ^ 10) with 1024. lia. }
  fold (m10_dec_lane w).
  rewrite (m10_dec_lane_land w), EL0.
  rewrite (m10_dec_lane_land (Z.shiftr w 10)), EL1.
  rewrite (m10_dec_lane_land (Z.shiftr w 20)), EL2.
  unfold u0, u1, u2.
  rewrite (m10_enc_dec_roundtrip q0 H0), (m10_enc_dec_roundtrip q1 H1), (m10_enc_dec_roundtrip q2 H2).
  repeat split; reflexivity.
Qed.

Definition m_attn_v_r_bias (q_pv : Z) : Z :=
  q_pv * 256 - 2328.

Definition m_corr_r_off : Z := -1661.

Definition m_u4_to_lin_i8_vals : list Z :=
  [0; 1; 2; 3; 4; 5; 6; 7; 0; -1; -2; -3; -4; -5; -6; -7].

Definition m_u4_to_lin_i8 (nib : Z) : Z :=
  nth (Z.to_nat (Z.land nib 15)) m_u4_to_lin_i8_vals 0.

(* 5-step branchless integer MSB for 1 <= x < 2^31 *)
Definition m_msb32 (x : Z) : Z :=
  let '(n1, x1) := if 65536 <=? x then (16, Z.shiftr x 16) else (0, x) in
  let '(n2, x2) := if 256 <=? x1  then (n1 + 8, Z.shiftr x1 8) else (n1, x1) in
  let '(n3, x3) := if 16 <=? x2   then (n2 + 4, Z.shiftr x2 4) else (n2, x2) in
  let '(n4, x4) := if 4 <=? x3    then (n3 + 2, Z.shiftr x3 2) else (n3, x3) in
  if 2 <=? x4 then n4 + 1 else n4.

Definition m_q8_bexp_rungs (bexp : Z) : Z :=
  div_rnd (bexp * 298180) 1024.

(* Fast O(1) normalized mantissa encoder for s_norm in [2^22 .. 2^23 - 1] *)
Definition m_q8_encode_norm_r (neg : bool) (r_bias bexp s_norm : Z) : Z :=
  if s_norm <=? 0 then 0
  else
    let '(q_hi, s2) :=
      if s_norm <? 7714527 then (0, s_norm)
      else (1, Z.shiftr (Z.shiftr s_norm 6 * 2227) 6) in
    let idx0 := Z.shiftr (Z.shiftr s2 11 - 2048) 2 in
    let idx := if idx0 <? 0 then 0 else if 429 <? idx0 then 429 else idx0 in
    let k := k_lut_at idx in
    let r_raw := 16384 + r_bias + q_hi * 256 + k + m_q8_bexp_rungs bexp in
    let r_out := if r_raw <? 1 then 1 else if CODE_MAX16 <? r_raw then CODE_MAX16 else r_raw in
    if neg then Z.lor SIGN16 r_out else r_out.

(* Complete pure-integer O(1) int32 hsum -> PTLF16 epilogue *)
Definition m_q8_encode_hsum (hsum r_bias sh_tot : Z) : Z :=
  if (hsum =? 0) || (r_bias <=? -1000000000) then 0
  else if hsum <=? -2147483647 then
    m_q8_encode_norm_r true r_bias (30 + sh_tot - 9) 8388607
  else
    let neg := hsum <? 0 in
    let mag := if neg then -hsum else hsum in
    let e2 := m_msb32 mag in
    let s_norm :=
      if e2 <=? 22 then Z.shiftl mag (22 - e2)
      else Z.shiftr (mag + Z.shiftl 1 (e2 - 23)) (e2 - 22) in
    m_q8_encode_norm_r neg r_bias (e2 + sh_tot - 9) s_norm.

Theorem m_msb32_bounds : forall x,
  0 <= m_msb32 x <= 31.
Proof.
  intro x. unfold m_msb32.
  destruct (65536 <=? x);
  destruct (256 <=? _);
  destruct (16 <=? _);
  destruct (4 <=? _);
  destruct (2 <=? _); lia.
Qed.

Theorem m_q8_encode_norm_r_bounds : forall neg r_bias bexp s_norm,
  0 <= m_q8_encode_norm_r neg r_bias bexp s_norm <= 65535.
Proof.
  intros neg r_bias bexp s_norm. unfold m_q8_encode_norm_r.
  destruct (s_norm <=? 0); [lia|].
  set (qs := if s_norm <? 7714527 then (0, s_norm) else (1, Z.shiftr (Z.shiftr s_norm 6 * 2227) 6)).
  destruct qs as [q_hi s2].
  set (idx0 := Z.shiftr (Z.shiftr s2 11 - 2048) 2).
  set (idx := if idx0 <? 0 then 0 else if 429 <? idx0 then 429 else idx0).
  set (r_raw := 16384 + r_bias + q_hi * 256 + k_lut_at idx + m_q8_bexp_rungs bexp).
  set (r_out := if r_raw <? 1 then 1 else if CODE_MAX16 <? r_raw then CODE_MAX16 else r_raw).
  assert (Hr : 1 <= r_out <= 32767).
  { unfold r_out, CODE_MAX16.
    destruct (Z.ltb_spec r_raw 1); [lia|].
    destruct (Z.ltb_spec 32767 r_raw); lia. }
  destruct neg; [|lia].
  unfold SIGN16.
  split; [apply Z.lor_nonneg; split; lia|].
  assert (Hhi : Z.lor 32768 r_out < 2 ^ 16).
  { apply Z.log2_lt_cancel. rewrite Z.log2_lor by lia.
    assert (Z.log2 r_out < 16) by (apply Z.log2_lt_pow2; change (2 ^ 16) with 65536; lia).
    rewrite Z.log2_pow2 by lia. change (Z.log2 32768) with 15. lia. }
  change (2 ^ 16) with 65536 in Hhi. lia.
Qed.

Theorem m_q8_encode_hsum_bounds : forall hsum r_bias sh_tot,
  0 <= m_q8_encode_hsum hsum r_bias sh_tot <= 65535.
Proof.
  intros hsum r_bias sh_tot. unfold m_q8_encode_hsum.
  destruct ((hsum =? 0) || (r_bias <=? -1000000000)); [lia|].
  destruct (hsum <=? -2147483647); [apply m_q8_encode_norm_r_bounds|].
  apply m_q8_encode_norm_r_bounds.
Qed.

Lemma scale_down_nonneg_le : forall s d,
  0 <= s <= 3767 ->
  0 <= scale_down_binexp s d <= 3767.
Proof.
  intros s d Hs. unfold scale_down_binexp, PTLF_CUTOFF_Z.
  destruct (d <? 0); [lia|].
  destruct (14 <=? d); [lia|].
  assert (Hstep : forall x c, 0 <= x <= 3767 -> 0 <= c <= 1113 -> 0 <= Z.shiftr (x * c) 11 <= 3767).
  { intros x c Hx Hc. rewrite Z.shiftr_div_pow2 by lia. change (2 ^ 11) with 2048.
    split; [apply Z.div_pos; nia | apply Z.div_le_upper_bound; nia]. }
  set (s1 := if Z.testbit d 0 then Z.shiftr (s * 1113) 11 else s).
  assert (Hs1 : 0 <= s1 <= 3767) by (unfold s1; destruct (Z.testbit d 0); [apply Hstep; lia | lia]).
  set (s2 := if Z.testbit d 1 then Z.shiftr (s1 * 605) 11 else s1).
  assert (Hs2 : 0 <= s2 <= 3767) by (unfold s2; destruct (Z.testbit d 1); [apply Hstep; lia | lia]).
  set (s3 := if Z.testbit d 2 then Z.shiftr (s2 * 179) 11 else s2).
  assert (Hs3 : 0 <= s3 <= 3767) by (unfold s3; destruct (Z.testbit d 2); [apply Hstep; lia | lia]).
  destruct (Z.testbit d 3); [apply Hstep; lia | lia].
Qed.

Theorem m_rel_scale_q12_bounds : forall q_max_u sc,
  0 <= m_rel_scale_q12 q_max_u sc <= 7534.
Proof.
  intros q_max_u sc. unfold m_rel_scale_q12.
  destruct (code_r sc =? 0); [lia|].
  assert (Hk : 0 <= Z.land (code_r sc) 255 < 256).
  { replace 255 with (Z.ones 8) by reflexivity.
    rewrite Z.land_ones by lia. apply Z.mod_pos_bound. lia. }
  pose proof (mant_poly3_exact_bound (Z.land (code_r sc) 255) Hk) as [_ Hm].
  pose proof (scale_down_nonneg_le (mant_poly3 (Z.land (code_r sc) 255))
               (q_max_u - Z.shiftr (code_r sc) 8) ltac:(lia)) as Hsd.
  rewrite Z.shiftl_mul_pow2 by lia. change (2 ^ 1) with 2. lia.
Qed.

Theorem m_mulhrs_q12_bounds : forall a b,
  0 <= a <= 7534 ->
  0 <= b <= 7534 ->
  0 <= m_mulhrs_s16 a b <= 1732.
Proof.
  intros a b Ha Hb. unfold m_mulhrs_s16.
  rewrite Z.shiftr_div_pow2 by lia. change (2 ^ 15) with 32768.
  split.
  - apply Z.div_pos; nia.
  - apply Z.lt_succ_r, Z.div_lt_upper_bound; nia.
Qed.
