(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_pure_log.v -- Single pure-logarithmic PTLF16 specification.      *)
(*                                                                       *)
(* Unified encoding: decode(c) = (-1)^sign * T^((r - 16384) / 256).      *)
(* Extracted directly to OCaml and C99 via ptlf_extract.v + ocaml_to_c.  *)
(* ===================================================================== *)

From Stdlib Require Import List ZArith Bool Lia.
From PTLF Require Import ptlf16 ptlf_quant ptlf_ops ptlf_mformats ptlf_amx_epilogue ptlf_log_lut.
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

(* Q14 mantissa table round(16384 * T^(k/256)) + 18-entry Q10 scale table
   round(1024 * T^(qt + 0.082854/256)) for qt in [-11..6], absorbing the
   +0.082854 rung residual of 1/ln(T) into O(1) loop-free p16_exp_z. *)
Definition p16_mant_q14_vals : list Z := [
  16384; 16423; 16462; 16501; 16541; 16580; 16620; 16659; 16699; 16739; 16779; 16819; 16859; 16899; 16939; 16980;
  17020; 17061; 17101; 17142; 17183; 17224; 17265; 17306; 17347; 17389; 17430; 17472; 17513; 17555; 17597; 17639;
  17681; 17723; 17765; 17807; 17850; 17892; 17935; 17978; 18021; 18064; 18107; 18150; 18193; 18236; 18280; 18323;
  18367; 18411; 18455; 18499; 18543; 18587; 18631; 18676; 18720; 18765; 18810; 18854; 18899; 18944; 18990; 19035;
  19080; 19126; 19171; 19217; 19263; 19309; 19355; 19401; 19447; 19493; 19540; 19586; 19633; 19680; 19727; 19774;
  19821; 19868; 19915; 19963; 20011; 20058; 20106; 20154; 20202; 20250; 20298; 20347; 20395; 20444; 20493; 20541;
  20590; 20639; 20689; 20738; 20787; 20837; 20887; 20936; 20986; 21036; 21086; 21137; 21187; 21237; 21288; 21339;
  21390; 21441; 21492; 21543; 21594; 21646; 21697; 21749; 21801; 21853; 21905; 21957; 22009; 22062; 22114; 22167;
  22220; 22273; 22326; 22379; 22433; 22486; 22540; 22593; 22647; 22701; 22755; 22810; 22864; 22918; 22973; 23028;
  23083; 23138; 23193; 23248; 23303; 23359; 23415; 23470; 23526; 23582; 23639; 23695; 23751; 23808; 23865; 23922;
  23979; 24036; 24093; 24151; 24208; 24266; 24324; 24382; 24440; 24498; 24556; 24615; 24674; 24732; 24791; 24850;
  24910; 24969; 25028; 25088; 25148; 25208; 25268; 25328; 25388; 25449; 25510; 25570; 25631; 25692; 25754; 25815;
  25877; 25938; 26000; 26062; 26124; 26186; 26249; 26311; 26374; 26437; 26500; 26563; 26626; 26690; 26753; 26817;
  26881; 26945; 27009; 27074; 27138; 27203; 27268; 27333; 27398; 27463; 27529; 27594; 27660; 27726; 27792; 27858;
  27925; 27991; 28058; 28125; 28192; 28259; 28326; 28394; 28462; 28529; 28597; 28666; 28734; 28802; 28871; 28940;
  29009; 29078; 29147; 29217; 29286; 29356; 29426; 29496; 29566; 29637; 29708; 29778; 29849; 29920; 29992; 30063
].

Definition p16_exp_scale_q10_vals : list Z :=
  [1; 2; 4; 8; 14; 26; 49; 89; 165; 303; 557; 1024; 1884; 3465; 6373; 11722; 21559; 39654].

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
Definition mant_q14_at (k : Z) : Z := nth (Z.to_nat k) p16_mant_q14_vals 16384.
Definition exp_scale_q10_at (qt : Z) : Z := nth (Z.to_nat (qt + 11)) p16_exp_scale_q10_vals 0.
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

Definition p16_log1p_part_exact (diff : Z) : Z :=
  if 2848 <=? diff then 0
  else
    let dr := trib_encode_q2 (TRIB_ONE_N + trib_diff_num2 diff) 0 in
    if dr <? 0 then 0 else dr.

Definition p16_log1m_part_exact (diff : Z) : Z :=
  if diff <=? 0 then CODE_MAX16
  else if 2848 <=? diff then 0
  else
    let rem_num := TRIB_ONE_N - trib_diff_num2 diff in
    if rem_num <=? 0 then CODE_MAX16
    else
      let dr := - trib_encode_q2 rem_num 0 in
      if dr <? 0 then 0 else dr.

(* Division-free, loop-free O(1) LUT log1p/log1m proved bit-exact against trib_encode_q2 *)
Definition p16_log1p_part (diff : Z) : Z :=
  if P16_LOG1P_LUT_N <=? diff then 0
  else nth (Z.to_nat diff) p16_log1p_lut_vals 0.

Definition p16_log1m_part (diff : Z) : Z :=
  if diff <=? 0 then CODE_MAX16
  else if P16_LOG1M_LUT_N <=? diff then 0
  else nth (Z.to_nat diff) p16_log1m_lut_vals 0.

(* Verified range, monotonicity, and mirror-tail collapse of the exact nearest-rung LUTs:
   for all d in [1415..2825], log1m(d) - log1p(d) = log1m(2d) <= 1 rung. *)
Theorem p16_log1p_lut_valid :
  forallb (fun d => (0 <=? p16_log1p_part (Z.of_nat d)) &&
                    (p16_log1p_part (Z.of_nat d) <=? 291) &&
                    (p16_log1p_part (Z.of_nat (S d)) <=? p16_log1p_part (Z.of_nat d))) (seq 0 2826) = true.
Proof. vm_compute. reflexivity. Qed.

Theorem p16_log1m_lut_valid :
  forallb (fun d => (0 <=? p16_log1m_part (Z.of_nat d)) &&
                    (p16_log1m_part (Z.of_nat d) <=? CODE_MAX16) &&
                    (p16_log1m_part (Z.of_nat (S d)) <=? p16_log1m_part (Z.of_nat d))) (seq 0 2826) = true.
Proof. vm_compute. reflexivity. Qed.

Theorem p16_log_mirror_tail_collapse :
  forallb (fun d => Z.abs (p16_log1m_part (Z.of_nat d) - p16_log1p_part (Z.of_nat d)) <=? 1) (seq 1415 1411) = true.
Proof. vm_compute. reflexivity. Qed.

Fixpoint enc_hi_loop (fuel : nat) (q_out s : Z) : Z * Z :=
  match fuel with
  | O => (q_out, s)
  | S fuel' =>
      if s <? 7714527 then (q_out, s)
      else
        let s' := if 60000000 <=? s then Z.shiftr (s + 2048) 12 * 2227 else Z.shiftr (Z.shiftr (s + 32) 6 * 2227 + 32) 6 in
        enc_hi_loop fuel' (q_out + 1) s'
  end.

Fixpoint enc_lo_loop (fuel : nat) (q_out s : Z) : Z * Z :=
  match fuel with
  | O => (q_out, s)
  | S fuel' =>
      if 4194304 <=? s then (q_out, s)
      else
        let s' := Z.shiftr (Z.shiftr (s + 16) 5 * 3767 + 32) 6 in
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
      let idx0 := Z.shiftr (Z.shiftr (s2 + 1024) 11 - 2048 + 2) 2 in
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

(* O(1) loop-free pure-log exp via Q14 mantissa + 18-entry Q10 scale table
   with the +0.082854 rung residual of 1/ln(T) absorbed (max err <= 0.90 rungs). *)
Definition p16_exp_z (c : Z) : Z :=
  let r := code_r c in
  if r =? 0 then ONE16
  else
    let neg := code_neg c in
    let et := r - 16176 in
    if 1748 <=? et then (if neg then 1 else CODE_MAX16)
    else if et <? -2621 then ONE16
    else
      let qt := p16_q et in
      let kt := p16_k et in
      let de := Z.shiftr (mant_q14_at kt * exp_scale_q10_at qt + 32768) 16 in
      let rp := if neg then BIAS16 - de else BIAS16 + de in
      if rp <? 1 then 1 else if CODE_MAX16 <? rp then CODE_MAX16 else rp.

(* Direct log-domain sigmoid: avoids p16_add_z dispatch and p16_div_z.
   For c >= 0: 1 / (1 + e^(-c)) = BIAS16 - log1p(BIAS16 - r(e^(-c))).
   For c <  0: 1 / (1 + e^(-c)) = 2*BIAS16 - r(e^(-c)) - log1p(r(e^(-c)) - BIAS16). *)
Definition p16_sig_z (c : Z) : Z :=
  let r := code_r c in
  if r =? 0 then 16093
  else
    let e := p16_exp_z (p16_neg c) in
    let re := code_r e in
    if negb (code_neg c) then
      let r_out := BIAS16 - p16_log1p_part (BIAS16 - re) in
      if r_out <? 1 then 1 else r_out
    else
      let r_out := 2 * BIAS16 - re - p16_log1p_part (re - BIAS16) in
      if r_out <? 1 then 1 else if CODE_MAX16 <? r_out then CODE_MAX16 else r_out.

Definition p16_silu_z (c : Z) : Z := p16_mul_z c (p16_sig_z c).
Definition p16_swiglu_z (g u : Z) : Z := p16_mul_z (p16_silu_z g) u.

(* 5-step branchless integer MSB for 1 <= x < 2^31 *)
Definition m_msb32 (x : Z) : Z :=
  let '(n1, x1) := if 65536 <=? x then (16, Z.shiftr x 16) else (0, x) in
  let '(n2, x2) := if 256 <=? x1  then (n1 + 8, Z.shiftr x1 8) else (n1, x1) in
  let '(n3, x3) := if 16 <=? x2   then (n2 + 4, Z.shiftr x2 4) else (n2, x2) in
  let '(n4, x4) := if 4 <=? x3    then (n3 + 2, Z.shiftr x3 2) else (n3, x3) in
  if 2 <=? x4 then n4 + 1 else n4.

Definition m_q8_bexp_rungs (bexp : Z) : Z :=
  div_rnd (bexp * 298180) 1024.

(* Fast O(1) normalized mantissa encoder for s_norm in [2^22 .. 2^23 - 1]
   with half-ULP rounding offsets (+32, +1024, +2) eliminating truncation bias. *)
Definition m_q8_encode_norm_r (neg : bool) (r_bias bexp s_norm : Z) : Z :=
  if s_norm <=? 0 then 0
  else
    let '(q_hi, s2) :=
      if s_norm <? 7714527 then (0, s_norm)
      else (1, Z.shiftr (Z.shiftr (s_norm + 32) 6 * 2227 + 32) 6) in
    let idx0 := Z.shiftr (Z.shiftr (s2 + 1024) 11 - 2048 + 2) 2 in
    let idx := if idx0 <? 0 then 0 else if 429 <? idx0 then 429 else idx0 in
    let k := k_lut_at idx in
    let r_raw := 16384 + r_bias + q_hi * 256 + k + m_q8_bexp_rungs bexp in
    let r_out := if r_raw <? 1 then 1 else if CODE_MAX16 <? r_raw then CODE_MAX16 else r_raw in
    if neg then Z.lor SIGN16 r_out else r_out.

(* O(1) loop-free, int32-safe positive integer -> PTLF16 encoder for all 1 <= n < 2^31.
   Replaces the 64-fuel of_pos_s_loop + enc_hi_loop + enc_lo_loop and fixes n >= 2^20 overflow. *)
Definition p16_of_pos_int_z (n : Z) : Z :=
  if n <=? 0 then 0
  else if n =? 1 then ONE16
  else
    let e2 := m_msb32 n in
    let s_norm :=
      if e2 <=? 22 then Z.shiftl n (22 - e2)
      else
        let half := Z.shiftl 1 (e2 - 23) in
        if n <=? 2147483647 - half then Z.shiftr (n + half) (e2 - 22)
        else 8388607 in
    m_q8_encode_norm_r false 0 e2 s_norm.

(* O(1) pure-log ln(c): folds -2538 (-(18922 - 16384)) directly into r_bias,
   eliminating p16_div_z abs_d 18922. *)
Definition p16_ln_z (c : Z) : Z :=
  let r := code_r c in
  if r =? 0 then Z.lor SIGN16 CODE_MAX16
  else
    let d := r - BIAS16 in
    if d =? 0 then 0
    else
      let neg := d <? 0 in
      let mag := if neg then - d else d in
      let e2 := m_msb32 mag in
      let s_norm :=
        if e2 <=? 22 then Z.shiftl mag (22 - e2)
        else Z.shiftr (mag + Z.shiftl 1 (e2 - 23)) (e2 - 22) in
      m_q8_encode_norm_r neg (-2538) e2 s_norm.

(* Precomputed pure-log code for ln(2) = 16384 + round(256 * log_T(ln 2)) = 16230. *)
Definition P16_LN2 : Z := 16230.

Definition p16_softplus_z (x : Z) : Z :=
  if code_r x =? 0 then P16_LN2
  else if negb (code_neg x) then p16_add_z x (p16_ln_z (p16_add_z ONE16 (p16_exp_z (p16_neg x))))
  else p16_ln_z (p16_add_z ONE16 (p16_exp_z x)).

Definition p16_inv_sqrt_dim_z (d : Z) : Z :=
  p16_rsqrt (p16_of_pos_int_z d).

Definition had_trib_corr_z (k : Z) : Z :=
  if k =? 0 then 16384 else if k =? 1 then 16605 else if k =? 2 then 16314
  else if k =? 3 then 16534 else if k =? 4 then 16243 else 16464.

Definition clamp_odd_bpw (B : Z) : Z :=
  if B <=? 2 then 2
  else if B <=? 4 then 3
  else if B <=? 6 then 5
  else if B <=? 8 then 7
  else 9.

Definition ptlf_select_bpw_z (b_user rank role : Z) : Z :=
  if andb (rank =? 2) (role =? 5) then 7
  else if orb (negb (rank =? 2)) (negb (role =? 7)) then 9
  else clamp_odd_bpw b_user.

(* Unified odd-m format system (m = mantissa bits without sign):
   - m9 ([-511..511], R=1023, 3 per uint32_t) for sensitive tensors & i16 activations
   - m7/m5/m3 ([-127..127], [-31..31], [-7..7]) for 2D linear weights; m7 for i8 activations *)
Definition m_lin_levels (B : Z) : Z :=
  Z.shiftl 1 B - 1.

Definition m_quant_lin_mag (B max_abs abs_x : Z) : Z :=
  if max_abs <=? 0 then 0
  else
    let lvls := m_lin_levels B in
    let q := div_rnd (abs_x * lvls) max_abs in
    Z.min lvls q.

(* Fast Q18 reciprocal quantizer for runtime m9 activations (max_abs <= 120256) *)
Definition m_quant_lin_rec (B max_abs : Z) : Z :=
  if max_abs <=? 0 then 0
  else div_rnd (Z.shiftl (m_lin_levels B) 18) max_abs.

Definition m_quant_lin_mag_rec (lvls abs_x rec : Z) : Z :=
  Z.min lvls (Z.shiftr (abs_x * rec + 131072) 18).

(* Exact algebraic Z[T] decode (unit = t_16 * 2048 = 6422528) and exact 32-bit
   Euclidean rounded linear quantizer for weights (zero polynomial/shift/Q18 approx) *)
Definition m_rot_fx_exact (q_max_u c : Z) : Z :=
  let r := code_r c in
  if r =? 0 then 0
  else
    let d := q_max_u - Z.shiftr r 8 in
    if d <? 0 then 0
    else if 15 <=? d then 0
    else
      let mag := trib_at (16 - d) * mant_at (Z.land r 255) in
      if code_neg c then - mag else mag.

Definition m_mul_32_div_49 (x : Z) : Z :=
  (x / 49) * 32 + div_rnd ((x mod 49) * 32) 49.

Theorem m_mul_32_div_49_exact : forall x,
  0 <= x -> m_mul_32_div_49 x = div_rnd (x * 32) 49.
Proof.
  intros x Hx.
  unfold m_mul_32_div_49, div_rnd.
  pose proof (Z.div_mod x 49 ltac:(lia)) as Hdm.
  pose proof (Z.mod_pos_bound x 49 ltac:(lia)) as Hrm.
  set (q := x / 49) in *; set (r := x mod 49) in *.
  replace (2 * (x * 32) + 49) with ((2 * (r * 32) + 49) + (q * 32) * (2 * 49)) by nia.
  rewrite Z.div_add by lia.
  lia.
Qed.

Fixpoint horner_ones_divmod (n : nat) (a m q r : Z) : Z * Z :=
  match n with
  | O => (q, r)
  | S n' =>
      let s := 2 * r + a in
      if 2 * m <=? s then horner_ones_divmod n' a m (2 * q + 2) (s - 2 * m)
      else if m <=? s then horner_ones_divmod n' a m (2 * q + 1) (s - m)
      else horner_ones_divmod n' a m (2 * q) s
  end.

Definition m_quant_lin_exact (B abs_x max_abs : Z) : Z :=
  if max_abs <=? 0 then 0
  else
    let lvls := m_lin_levels B in
    if max_abs <=? abs_x then lvls
    else
      let '(q, r) := horner_ones_divmod (Z.to_nat B) abs_x max_abs 0 0 in
      let q_rnd := if max_abs <=? 2 * r then q + 1 else q in
      Z.min lvls q_rnd.

Definition m_recon_lin_exact (lvls qv max_abs : Z) : Z :=
  if lvls <=? 0 then 0
  else
    let aq := Z.abs qv in
    let mag := (max_abs / lvls) * aq + div_rnd ((max_abs mod lvls) * aq) lvls in
    if qv <? 0 then - mag else mag.

Lemma horner_ones_divmod_spec : forall n a m q r k,
  0 < m ->
  0 <= a < m ->
  0 <= r < m ->
  a * k = q * m + r ->
  let '(q', r') := horner_ones_divmod n a m q r in
  a * (k * 2 ^ Z.of_nat n + (2 ^ Z.of_nat n - 1)) = q' * m + r' /\ 0 <= r' < m.
Proof.
  induction n as [| n' IH]; intros a m q r k Hm Ha Hr Hinv.
  - simpl. replace (k * 1 + 0) with k by lia. split; lia.
  - cbn [horner_ones_divmod]; cbv zeta.
    rewrite Nat2Z.inj_succ, Z.pow_succ_r by lia.
    set (P := 2 ^ Z.of_nat n').
    replace (P * 2) with (2 * P) by ring.
    replace (k * (2 * P) + (2 * P - 1)) with ((2 * k + 1) * P + (P - 1)) by ring.
    destruct (Z.leb_spec (2 * m) (2 * r + a));
    [ apply (IH a m (2 * q + 2) (2 * r + a - 2 * m) (2 * k + 1)); nia |];
    destruct (Z.leb_spec m (2 * r + a));
    [ apply (IH a m (2 * q + 1) (2 * r + a - m) (2 * k + 1)); nia
    | apply (IH a m (2 * q) (2 * r + a) (2 * k + 1)); nia ].
Qed.

Theorem m_quant_lin_exact_eq : forall B max_abs abs_x,
  1 <= B ->
  0 <= abs_x ->
  m_quant_lin_exact B abs_x max_abs = m_quant_lin_mag B max_abs abs_x.
Proof.
  intros B m a HB Ha.
  unfold m_quant_lin_exact, m_quant_lin_mag.
  destruct (Z.leb_spec m 0); [reflexivity|].
  set (lv := m_lin_levels B).
  assert (Hlv : lv = 2 ^ B - 1) by (unfold lv, m_lin_levels; rewrite Z.shiftl_mul_pow2 by lia; lia).
  assert (Hlv_pos : 1 <= lv) by (rewrite Hlv; assert (2 ^ 1 <= 2 ^ B) by (apply Z.pow_le_mono_r; lia); simpl in *; lia).
  destruct (Z.leb_spec m a) as [Hge | Hlt].
  - unfold div_rnd.
    assert (Hlo : lv <= (2 * (a * lv) + m) / (2 * m)) by (apply Z.div_le_lower_bound; nia).
    lia.
  - pose proof (horner_ones_divmod_spec (Z.to_nat B) a m 0 0 0 ltac:(lia) ltac:(lia) ltac:(lia) ltac:(lia)) as Hsp.
    rewrite Z2Nat.id in Hsp by lia.
    destruct (horner_ones_divmod (Z.to_nat B) a m 0 0) as [q r].
    destruct Hsp as [Heq Hr].
    replace (0 * 2 ^ B + (2 ^ B - 1)) with lv in Heq by lia.
    unfold div_rnd.
    replace (2 * (a * lv) + m) with ((2 * r + m) + q * (2 * m)) by nia.
    rewrite Z.div_add by lia.
    destruct (Z.leb_spec m (2 * r)).
    + replace ((2 * r + m) / (2 * m)) with 1 by (apply Z.div_unique with (2 * r - m); lia).
      lia.
    + replace ((2 * r + m) / (2 * m)) with 0 by (apply Z.div_unique with (2 * r + m); lia).
      lia.
Qed.

(* Normalize 32-lane (mB x m9/m7) signed dot product *)
Definition m_dot_norm_shift (B dot : Z) : Z :=
  if B <? 5 then Z.shiftl dot (5 - B)
  else if B =? 5 then dot
  else Z.shiftr (dot + Z.shiftl 1 (B - 6)) (B - 5).

Definition m_dot_had5_scale (B : Z) : Z :=
  if B <=? 3 then 16522
  else if B <=? 5 then 16479
  else if B <=? 7 then 16469
  else 16467.

Theorem m_dot_norm_bounds_m9 : forall dot,
  Z.abs dot <= 32 * 511 * 511 ->
  Z.abs (m_dot_norm_shift 9 dot) <= 522242.
Proof.
  intros dot Hdot. unfold m_dot_norm_shift. simpl.
  rewrite Z.shiftr_div_pow2 by lia. change (2 ^ 4) with 16.
  assert (Hlo : -8355872 <= dot) by lia.
  assert (Hhi : dot <= 8355872) by lia.
  assert (Hd1 : -522242 <= (dot + 8) / 16) by (apply Z.div_le_lower_bound; lia).
  assert (Hd2 : (dot + 8) / 16 <= 522242) by (apply Z.lt_succ_r, Z.div_lt_upper_bound; lia).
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

Definition m_lin_i8_from_m9 (mag : Z) : Z :=
  div_rnd (mag * 127) 511.

Definition m_lin_i8_fast (mag : Z) : Z :=
  let w := mag * 127 + 255 in
  Z.shiftr (w + Z.shiftr w 9 + 1) 9.

Fixpoint check_m_lin_i8_fast (n : nat) : bool :=
  match n with
  | O => true
  | S n' =>
      let m := Z.of_nat n' in
      (m_lin_i8_fast m =? m_lin_i8_from_m9 m) &&
      (0 <=? m_lin_i8_fast m) &&
      (m_lin_i8_fast m <=? 127) &&
      check_m_lin_i8_fast n'
  end.

Lemma check_m_lin_i8_fast_ok : check_m_lin_i8_fast 512 = true.
Proof. vm_compute. reflexivity. Qed.

Lemma check_m_lin_i8_fast_sound : forall n m,
  check_m_lin_i8_fast n = true ->
  0 <= m < Z.of_nat n ->
  m_lin_i8_fast m = m_lin_i8_from_m9 m /\ 0 <= m_lin_i8_fast m <= 127.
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
  0 <= mag <= 511 ->
  m_lin_i8_fast mag = m_lin_i8_from_m9 mag /\ 0 <= m_lin_i8_fast mag <= 127.
Proof.
  intros mag Hmag.
  apply (check_m_lin_i8_fast_sound 512 mag check_m_lin_i8_fast_ok). lia.
Qed.

Definition m_rel_scale_q12 (q_max_u sc : Z) : Z :=
  let r := code_r sc in
  if r =? 0 then 0
  else Z.shiftl (scale_down_binexp (mant_poly3 (Z.land r 255)) (q_max_u - Z.shiftr r 8)) 1.

Definition m_rel_scale_q12_exact (q_max_u sc : Z) : Z :=
  let r := code_r sc in
  if r =? 0 then 0
  else
    let d := q_max_u - Z.shiftr r 8 in
    if d <? 0 then 0
    else if 15 <=? d then 0
    else div_rnd (2 * (trib_at (16 - d) * mant_at (Z.land r 255))) 3136.

Definition m_mulhrs_s16 (a b : Z) : Z :=
  Z.shiftr (a * b + 16384) 15.

Definition m_q8_chunk_len (B : Z) : Z :=
  if B <=? 7 then 16 else 2.

Definition m_q8_dot_shift (B : Z) : Z :=
  if B <=? 7 then 0 else 1.

Definition m_q8_chunk_shift (B nb : Z) : Z :=
  let clen := m_q8_chunk_len B in
  let n_chunks := (nb + clen - 1) / clen in
  if n_chunks <=? 1 then 0
  else if n_chunks <=? 4 then 2
  else if n_chunks <=? 16 then 4
  else if n_chunks <=? 64 then 6
  else 8.

Definition m_q8_had_r_off (B : Z) : Z :=
  if B <=? 2 then -2416
  else if B <=? 3 then -2772
  else if B <=? 5 then -3398
  else if B <=? 7 then -3990
  else -4869.

(* Exact 32-bit unsigned modular lane primitives for polynomial packing in uint32_t *)
Definition u32_mask : Z := Z.ones 32.
Definition u32_add  (a b : Z) : Z := Z.land (a + b) u32_mask.
Definition u32_sub  (a b : Z) : Z := Z.land (a - b) u32_mask.
Definition u32_mul  (a b : Z) : Z := Z.land (a * b) u32_mask.
Definition u32_shr  (a n : Z) : Z := Z.shiftr (Z.land a u32_mask) n.
Definition u32_div  (a b : Z) : Z := if b <=? 0 then 0 else (Z.land a u32_mask) / (Z.land b u32_mask).
Definition u32_mod  (a b : Z) : Z := if b <=? 0 then 0 else (Z.land a u32_mask) mod (Z.land b u32_mask).

Lemma u32_land_small : forall x, 0 <= x < 2 ^ 32 -> Z.land x u32_mask = x.
Proof.
  intros x Hx. unfold u32_mask. rewrite Z.land_ones by lia. apply Z.mod_small; lia.
Qed.

Lemma u32_add_small : forall a b, 0 <= a -> 0 <= b -> a + b < 2 ^ 32 -> u32_add a b = a + b.
Proof.
  intros a b Ha Hb Hab. unfold u32_add. apply u32_land_small; lia.
Qed.

Lemma u32_mul_small : forall a b, 0 <= a -> 0 <= b -> a * b < 2 ^ 32 -> u32_mul a b = a * b.
Proof.
  intros a b Ha Hb Hab. unfold u32_mul. apply u32_land_small; nia.
Qed.

Lemma u32_shr_small : forall a n, 0 <= a < 2 ^ 32 -> 0 <= n -> u32_shr a n = a / 2 ^ n.
Proof.
  intros a n Ha Hn. unfold u32_shr. rewrite u32_land_small by lia. apply Z.shiftr_div_pow2; lia.
Qed.

Lemma u32_div_small : forall a b, 0 <= a < 2 ^ 32 -> 0 < b < 2 ^ 32 -> u32_div a b = a / b.
Proof.
  intros a b Ha Hb. unfold u32_div.
  destruct (Z.leb_spec b 0); [lia|].
  rewrite !u32_land_small by lia. reflexivity.
Qed.

Lemma u32_mod_small : forall a b, 0 <= a < 2 ^ 32 -> 0 < b < 2 ^ 32 -> u32_mod a b = a mod b.
Proof.
  intros a b Ha Hb. unfold u32_mod.
  destruct (Z.leb_spec b 0); [lia|].
  rewrite !u32_land_small by lia. reflexivity.
Qed.

(* Unified Horner radix polynomial parameters for odd-m formats {m9, m7, m5, m3} in uint32_t:
   R_B = 2 * lvls_B + 1 = 2^(B+1) - 1 in {1023, 255, 63, 15} *)
Definition m_poly_width (B : Z) : Z :=
  B + 1.

Definition m_poly_radix (B : Z) : Z :=
  2 * m_lin_levels B + 1.

Definition m_poly_arity (B : Z) : Z :=
  if B <=? 3 then 8
  else if B <=? 5 then 5
  else if B <=? 7 then 4
  else 3.

Definition m_poly_words_per_blk (B : Z) : Z :=
  if B <=? 3 then 4
  else if B <=? 5 then 7
  else if B <=? 7 then 8
  else 11.

Definition m_poly_enc_coeff (lvls q : Z) : Z := q + lvls.
Definition m_poly_dec_coeff (lvls c : Z) : Z := c - lvls.

Definition m_poly_horner_step (R acc c : Z) : Z :=
  u32_add (u32_mul acc R) c.

Definition m_poly_pack3 (B q0 q1 q2 : Z) : Z :=
  let lv := m_lin_levels B in
  let R  := 2 * lv + 1 in
  let a1 := m_poly_horner_step R (q2 + lv) (q1 + lv) in
  m_poly_horner_step R a1 (q0 + lv).

Definition m_poly_pack4 (B q0 q1 q2 q3 : Z) : Z :=
  let lv := m_lin_levels B in
  let R  := 2 * lv + 1 in
  let a2 := m_poly_horner_step R (q3 + lv) (q2 + lv) in
  let a1 := m_poly_horner_step R a2 (q1 + lv) in
  m_poly_horner_step R a1 (q0 + lv).

Definition m_poly_pack5 (B q0 q1 q2 q3 q4 : Z) : Z :=
  let lv := m_lin_levels B in
  let R  := 2 * lv + 1 in
  let a3 := m_poly_horner_step R (q4 + lv) (q3 + lv) in
  let a2 := m_poly_horner_step R a3 (q2 + lv) in
  let a1 := m_poly_horner_step R a2 (q1 + lv) in
  m_poly_horner_step R a1 (q0 + lv).

Definition m_poly_pack8 (B q0 q1 q2 q3 q4 q5 q6 q7 : Z) : Z :=
  let lv := m_lin_levels B in
  let R  := 2 * lv + 1 in
  let a6 := m_poly_horner_step R (q7 + lv) (q6 + lv) in
  let a5 := m_poly_horner_step R a6 (q5 + lv) in
  let a4 := m_poly_horner_step R a5 (q4 + lv) in
  let a3 := m_poly_horner_step R a4 (q3 + lv) in
  let a2 := m_poly_horner_step R a3 (q2 + lv) in
  let a1 := m_poly_horner_step R a2 (q1 + lv) in
  m_poly_horner_step R a1 (q0 + lv).

Definition m_poly_peel_q (B w : Z) : Z :=
  u32_div w (m_poly_radix B).

Definition m_poly_peel_c (B w : Z) : Z :=
  u32_mod w (m_poly_radix B) - m_lin_levels B.

Fixpoint m_poly_shr_n (R : Z) (n : nat) (w : Z) : Z :=
  match n with
  | O => w
  | S n' => m_poly_shr_n R n' (u32_div w R)
  end.

Definition m_poly_coeff_at (B j w : Z) : Z :=
  let lv := m_lin_levels B in
  let R  := 2 * lv + 1 in
  u32_mod (m_poly_shr_n R (Z.to_nat j) w) R - lv.

(* Exact multiply-free Mersenne quotient & remainder on uint32_t for R = 2^W - 1, W in {4, 6, 8, 10} *)
Definition m_mdiv_d2 (W w : Z) : Z :=
  u32_shr (u32_add (u32_add w (u32_shr w W)) 1) W.

Definition m_mdiv_d3 (W w : Z) : Z :=
  let q1 := u32_shr (u32_add (u32_add w (u32_shr w W)) 1) W in
  u32_shr (u32_add (u32_add w q1) 1) W.

Definition m_mdiv_d4 (W w : Z) : Z :=
  let s  := u32_add (u32_shr w W) (u32_shr w (2 * W)) in
  let q1 := u32_shr (u32_add (u32_add w s) 1) W in
  u32_shr (u32_add (u32_add w q1) 1) W.

Definition m_mdiv_d6 (W w : Z) : Z :=
  let s0 := u32_add (u32_shr w W) (u32_shr w (2 * W)) in
  let s  := u32_add s0 (u32_shr s0 (2 * W)) in
  let q1 := u32_shr (u32_add (u32_add w s) 1) W in
  u32_shr (u32_add (u32_add w q1) 1) W.

Definition m_mdiv_d8 (W w : Z) : Z :=
  let s0 := u32_add (u32_shr w W) (u32_shr w (2 * W)) in
  let s1 := u32_add s0 (u32_shr s0 (2 * W)) in
  let s  := u32_add s1 (u32_shr s1 (4 * W)) in
  let q1 := u32_shr (u32_add (u32_add w s) 1) W in
  u32_shr (u32_add (u32_add w q1) 1) W.

Definition m_mrem_s (lvls R w q : Z) : Z :=
  Z.land (u32_add w q) R - lvls.

Theorem m_poly_table_spec : forall B,
  (B = 3 \/ B = 5 \/ B = 7 \/ B = 9) ->
  m_poly_radix B = Z.shiftl 1 (m_poly_width B) - 1 /\
  32 <= m_poly_arity B * m_poly_words_per_blk B /\
  (m_poly_radix B) ^ (m_poly_arity B) < 2 ^ 32.
Proof.
  intros B [->|[->|[->| ->]]];
    repeat split;
    try reflexivity;
    (apply Z.leb_le; vm_compute; reflexivity) || (apply Z.ltb_lt; vm_compute; reflexivity).
Qed.

Lemma mersenne_polish2 : forall W w q1,
  1 <= W <= 30 ->
  0 <= w ->
  0 <= q1 ->
  let P := 2 ^ W in
  let R := P - 1 in
  let q := w / R in
  w + q + 1 < 2 ^ 32 ->
  q - 1 <= q1 <= q ->
  u32_shr (u32_add (u32_add w q1) 1) W = q.
Proof.
  intros W w q1 HW Hw Hq1 P R q Hovf Hq.
  assert (HP : 2 <= P) by (unfold P; assert (2 ^ 1 <= 2 ^ W) by (apply Z.pow_le_mono_r; lia); simpl in *; lia).
  assert (HR : 1 <= R) by (unfold R; lia).
  pose proof (Z.div_mod w R ltac:(lia)) as Hdm; fold q in Hdm.
  pose proof (Z.mod_pos_bound w R ltac:(lia)) as Hrm.
  set (r := w mod R) in *.
  assert (Hq0 : 0 <= q) by (unfold q; apply Z.div_pos; lia).
  rewrite (u32_add_small w q1) by lia.
  rewrite (u32_add_small (w + q1) 1) by lia.
  rewrite u32_shr_small by lia. fold P.
  assert (Heq : w + q * (P - R) = q * P + r) by (unfold R in *; nia).
  assert (PR : P - R = 1) by (unfold R; lia).
  assert (Hlo : q * P <= w + q1 + 1) by nia.
  assert (Hhi : w + q1 + 1 < (q + 1) * P) by (unfold R in *; nia).
  assert (Hd1 : q <= (w + q1 + 1) / P) by (apply Z.div_le_lower_bound; lia).
  assert (Hd2 : (w + q1 + 1) / P < q + 1) by (apply Z.div_lt_upper_bound; lia).
  lia.
Qed.

Lemma mersenne_polish1 : forall W w s,
  1 <= W <= 30 ->
  0 <= w ->
  0 <= s ->
  let P := 2 ^ W in
  let R := P - 1 in
  let q := w / R in
  w + q + 1 < 2 ^ 32 ->
  q - R <= s <= q ->
  let q1 := u32_shr (u32_add (u32_add w s) 1) W in
  0 <= q1 /\ q - 1 <= q1 <= q.
Proof.
  intros W w s HW Hw Hs P R q Hovf Hsb q1.
  assert (HP : 2 <= P) by (unfold P; assert (2 ^ 1 <= 2 ^ W) by (apply Z.pow_le_mono_r; lia); simpl in *; lia).
  assert (HR : 1 <= R) by (unfold R; lia).
  pose proof (Z.div_mod w R ltac:(lia)) as Hdm; fold q in Hdm.
  pose proof (Z.mod_pos_bound w R ltac:(lia)) as Hrm.
  set (r := w mod R) in *.
  unfold q1.
  rewrite (u32_add_small w s) by lia.
  rewrite (u32_add_small (w + s) 1) by lia.
  rewrite u32_shr_small by lia. fold P.
  split; [apply Z.div_pos; lia|].
  assert (Hlo : (q - 1) * P <= w + s + 1) by (unfold R in *; nia).
  assert (Hhi : w + s + 1 < (q + 1) * P) by (unfold R in *; nia).
  split; [apply Z.div_le_lower_bound; lia | apply Z.lt_succ_r, Z.div_lt_upper_bound; lia].
Qed.

Theorem m_mrem_s_exact : forall W w,
  1 <= W <= 30 ->
  0 <= w ->
  let P := 2 ^ W in
  let R := P - 1 in
  let lvls := P / 2 - 1 in
  w + w / R < 2 ^ 32 ->
  m_mrem_s lvls R w (w / R) = w mod R - lvls.
Proof.
  intros W w HW Hw P R lvls Hovf.
  assert (HP : 2 <= P) by (unfold P; assert (2 ^ 1 <= 2 ^ W) by (apply Z.pow_le_mono_r; lia); simpl in *; lia).
  assert (HR : 1 <= R) by (unfold R; lia).
  set (q := w / R) in *. set (r := w mod R).
  pose proof (Z.div_mod w R ltac:(lia)) as Hdm; fold q r in Hdm.
  pose proof (Z.mod_pos_bound w R ltac:(lia)) as Hrm; fold r in Hrm.
  assert (Hq0 : 0 <= q) by (unfold q; apply Z.div_pos; lia).
  unfold m_mrem_s.
  rewrite u32_add_small by lia.
  replace R with (Z.ones W) by (unfold R, P; rewrite Z.ones_equiv; lia).
  rewrite Z.land_ones by lia. fold P.
  replace (w + q) with (r + q * P) by (clearbody q r; unfold R in Hdm; nia).
  rewrite Z.mod_add by lia.
  rewrite Z.mod_small by (clearbody r; unfold R in *; lia).
  reflexivity.
Qed.

Ltac norm_pow2 :=
  change (2 ^ 32) with 4294967296 in *;
  repeat match goal with
  | |- context [2 ^ ?k] =>
      let v := eval vm_compute in (2 ^ k) in change (2 ^ k) with v
  | H : context [2 ^ ?k] |- _ =>
      let v := eval vm_compute in (2 ^ k) in change (2 ^ k) with v in H
  | |- context [?a ^ ?k] =>
      let v := eval vm_compute in (a ^ k) in change (a ^ k) with v
  | H : context [?a ^ ?k] |- _ =>
      let v := eval vm_compute in (a ^ k) in change (a ^ k) with v in H
  | |- context [(?p - 1) ^ ?k] =>
      let v := eval vm_compute in ((p - 1) ^ k) in change ((p - 1) ^ k) with v
  | H : context [(?p - 1) ^ ?k] |- _ =>
      let v := eval vm_compute in ((p - 1) ^ k) in change ((p - 1) ^ k) with v in H
  end.

Ltac pose_divs :=
  repeat match goal with
  | |- context [?a / ?b] =>
      lazymatch goal with
      | _ : a = b * (a / b) + a mod b |- _ => fail
      | _ => pose proof (Z.div_mod a b ltac:(lia)); pose proof (Z.mod_pos_bound a b ltac:(lia))
      end
  end.

Ltac no_u32 x :=
  lazymatch x with
  | context [u32_add] => fail
  | context [u32_shr] => fail
  | _ => idtac
  end.

Ltac step_u32 :=
  cbv zeta;
  match goal with
  | |- context [u32_shr ?a ?n] =>
      no_u32 a; rewrite (u32_shr_small a n) by (norm_pow2; pose_divs; lia); norm_pow2; pose_divs
  | |- context [u32_add ?a ?b] =>
      no_u32 a; no_u32 b; rewrite (u32_add_small a b) by (norm_pow2; pose_divs; lia)
  end.

Theorem m_mdiv_d2_exact : forall W w,
  (W = 4 \/ W = 6 \/ W = 8 \/ W = 10) ->
  let P := 2 ^ W in
  let R := P - 1 in
  0 <= w < R ^ 2 ->
  m_mdiv_d2 W w = w / R.
Proof.
  intros W w HW P R Hw. unfold R, P, m_mdiv_d2 in *. clear R P.
  destruct HW as [->|[->|[->| ->]]]; norm_pow2; repeat step_u32; pose_divs; lia.
Qed.

Theorem m_mdiv_d3_exact : forall W w,
  (W = 4 \/ W = 6 \/ W = 8 \/ W = 10) ->
  let P := 2 ^ W in
  let R := P - 1 in
  0 <= w < R ^ 3 ->
  m_mdiv_d3 W w = w / R.
Proof.
  intros W w HW P R Hw. unfold R, P, m_mdiv_d3 in *. clear R P.
  destruct HW as [->|[->|[->| ->]]]; norm_pow2; repeat step_u32; pose_divs; lia.
Qed.

Theorem m_mdiv_d4_exact : forall W w,
  (W = 4 \/ W = 6 \/ W = 8) ->
  let P := 2 ^ W in
  let R := P - 1 in
  0 <= w < R ^ 4 ->
  m_mdiv_d4 W w = w / R.
Proof.
  intros W w HW P R Hw. unfold R, P, m_mdiv_d4 in *. clear R P.
  destruct HW as [->|[->| ->]]; norm_pow2; repeat step_u32; pose_divs; lia.
Qed.

Theorem m_mdiv_d6_exact : forall W w,
  let P := 2 ^ W in
  let R := P - 1 in
  ((W = 4 /\ 0 <= w < R ^ 6) \/ (W = 6 /\ 0 <= w < R ^ 5)) ->
  m_mdiv_d6 W w = w / R.
Proof.
  intros W w P R Hw. unfold R, P, m_mdiv_d6 in *. clear R P.
  destruct Hw as [[-> Hw] | [-> Hw]]; norm_pow2; repeat step_u32; pose_divs; lia.
Qed.

Theorem m_mdiv_d8_exact : forall w,
  0 <= w < 15 ^ 8 ->
  m_mdiv_d8 4 w = w / 15.
Proof.
  intros w Hw. unfold m_mdiv_d8. norm_pow2. repeat step_u32. pose_divs. lia.
Qed.

Lemma horner_step_peel : forall lv acc q,
  0 < lv <= 511 ->
  let R := 2 * lv + 1 in
  0 <= acc ->
  -lv <= q <= lv ->
  acc * R + (q + lv) < 2 ^ 32 ->
  let w := m_poly_horner_step R acc (q + lv) in
  w = acc * R + (q + lv) /\
  u32_div w R = acc /\
  u32_mod w R - lv = q.
Proof.
  intros lv acc q Hlv R Hacc Hq Hovf w.
  assert (HR32 : 0 < R < 2 ^ 32) by (unfold R; change (2 ^ 32) with 4294967296; lia).
  unfold w, m_poly_horner_step.
  rewrite u32_mul_small by nia.
  rewrite u32_add_small by nia.
  split; [reflexivity|].
  rewrite u32_div_small by nia.
  rewrite u32_mod_small by nia.
  replace (acc * R + (q + lv)) with ((q + lv) + acc * R) by ring.
  rewrite Z.div_add by lia.
  rewrite Z.div_small by (unfold R; lia).
  rewrite Z.mod_add by lia.
  rewrite Z.mod_small by (unfold R; lia).
  split; lia.
Qed.

Local Ltac solve_pack_rt B_c lv_c R_c pow_c :=
  unfold m_poly_pack3, m_poly_pack4, m_poly_pack5, m_poly_pack8, m_poly_coeff_at, m_poly_radix in *;
  cbv zeta in *;
  change (m_lin_levels B_c) with lv_c in *;
  change (2 * lv_c + 1) with R_c in *;
  change (R_c ^ _) with pow_c;
  try change (Z.to_nat 0) with 0%nat;
  try change (Z.to_nat 1) with 1%nat;
  try change (Z.to_nat 2) with 2%nat;
  try change (Z.to_nat 3) with 3%nat;
  try change (Z.to_nat 4) with 4%nat;
  try change (Z.to_nat 5) with 5%nat;
  try change (Z.to_nat 6) with 6%nat;
  try change (Z.to_nat 7) with 7%nat;
  simpl m_poly_shr_n;
  repeat match goal with
  | |- context [m_poly_horner_step R_c ?acc (?q + lv_c)] =>
    lazymatch acc with
    | context [m_poly_horner_step] => fail
    | _ =>
      let H := fresh "Hp" in
      let Hv := fresh "Hv" in
      let Hd := fresh "Hd" in
      let Hm := fresh "Hm" in
      let a := fresh "a" in
      let Ea := fresh "Ea" in
      assert (H := horner_step_peel lv_c acc q ltac:(lia) ltac:(lia) ltac:(lia)
                     ltac:(change (2 ^ 32) with 4294967296; lia));
      cbv zeta in H;
      change (2 * lv_c + 1) with R_c in H;
      remember (m_poly_horner_step R_c acc (q + lv_c)) as a eqn:Ea in *;
      clear Ea;
      destruct H as [Hv [Hd Hm]]
    end
  end;
  repeat match goal with
  | H : u32_div _ _ = _ |- _ => rewrite H; clear H
  | H : u32_mod _ _ - _ = _ |- _ => rewrite H; clear H
  end;
  rewrite u32_mod_small by (change (2 ^ 32) with 4294967296; lia);
  rewrite Z.mod_small by lia;
  repeat split; lia.

Theorem m_poly_pack3_roundtrip : forall q0 q1 q2,
  -511 <= q0 <= 511 -> -511 <= q1 <= 511 -> -511 <= q2 <= 511 ->
  let w := m_poly_pack3 9 q0 q1 q2 in
  0 <= w < 1023 ^ 3 /\
  m_poly_coeff_at 9 0 w = q0 /\
  m_poly_coeff_at 9 1 w = q1 /\
  m_poly_coeff_at 9 2 w = q2.
Proof.
  intros q0 q1 q2 H0 H1 H2 w; subst w.
  solve_pack_rt 9 511 1023 1070599167.
Qed.

Theorem m_poly_pack4_roundtrip : forall q0 q1 q2 q3,
  -127 <= q0 <= 127 -> -127 <= q1 <= 127 -> -127 <= q2 <= 127 -> -127 <= q3 <= 127 ->
  let w := m_poly_pack4 7 q0 q1 q2 q3 in
  0 <= w < 255 ^ 4 /\
  m_poly_coeff_at 7 0 w = q0 /\
  m_poly_coeff_at 7 1 w = q1 /\
  m_poly_coeff_at 7 2 w = q2 /\
  m_poly_coeff_at 7 3 w = q3.
Proof.
  intros q0 q1 q2 q3 H0 H1 H2 H3 w; subst w.
  solve_pack_rt 7 127 255 4228250625.
Qed.

Theorem m_poly_pack5_roundtrip : forall q0 q1 q2 q3 q4,
  -31 <= q0 <= 31 -> -31 <= q1 <= 31 -> -31 <= q2 <= 31 -> -31 <= q3 <= 31 -> -31 <= q4 <= 31 ->
  let w := m_poly_pack5 5 q0 q1 q2 q3 q4 in
  0 <= w < 63 ^ 5 /\
  m_poly_coeff_at 5 0 w = q0 /\ m_poly_coeff_at 5 1 w = q1 /\
  m_poly_coeff_at 5 2 w = q2 /\ m_poly_coeff_at 5 3 w = q3 /\ m_poly_coeff_at 5 4 w = q4.
Proof.
  intros q0 q1 q2 q3 q4 H0 H1 H2 H3 H4 w; subst w.
  solve_pack_rt 5 31 63 992436543.
Qed.

Theorem m_poly_pack8_roundtrip : forall q0 q1 q2 q3 q4 q5 q6 q7,
  -7 <= q0 <= 7 -> -7 <= q1 <= 7 -> -7 <= q2 <= 7 -> -7 <= q3 <= 7 ->
  -7 <= q4 <= 7 -> -7 <= q5 <= 7 -> -7 <= q6 <= 7 -> -7 <= q7 <= 7 ->
  let w := m_poly_pack8 3 q0 q1 q2 q3 q4 q5 q6 q7 in
  0 <= w < 15 ^ 8 /\
  m_poly_coeff_at 3 0 w = q0 /\ m_poly_coeff_at 3 1 w = q1 /\ m_poly_coeff_at 3 2 w = q2 /\ m_poly_coeff_at 3 3 w = q3 /\
  m_poly_coeff_at 3 4 w = q4 /\ m_poly_coeff_at 3 5 w = q5 /\ m_poly_coeff_at 3 6 w = q6 /\ m_poly_coeff_at 3 7 w = q7.
Proof.
  intros q0 q1 q2 q3 q4 q5 q6 q7 H0 H1 H2 H3 H4 H5 H6 H7 w; subst w.
  solve_pack_rt 3 7 15 2562890625.
Qed.

Definition m_attn_v_r_bias (q_pv : Z) : Z :=
  q_pv * 256 - 2620.

Definition m_corr_r_off : Z := -1953.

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
  set (qs := if s_norm <? 7714527 then (0, s_norm) else (1, Z.shiftr (Z.shiftr (s_norm + 32) 6 * 2227 + 32) 6)).
  destruct qs as [q_hi s2].
  set (idx0 := Z.shiftr (Z.shiftr (s2 + 1024) 11 - 2048 + 2) 2).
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

(* --------------------------------------------------------------------- *)
(* Per-layer RoPE dimension clamp, V-RMSNorm policy & Gemma-4 constants  *)
(* --------------------------------------------------------------------- *)

Definition P16_G4_TWO       : Z := 16675. (* 2.0 *)
Definition P16_G4_HALF      : Z := 16093. (* 0.5 *)
Definition P16_G4_SQRT_2_PI : Z := 16289. (* sqrt(2 / pi) *)
Definition P16_G4_GELU_C    : Z := 15079. (* 0.044715 *)

Theorem p16_g4_constants_valid :
  1 <= P16_G4_GELU_C < P16_G4_HALF /\
  P16_G4_HALF < P16_G4_SQRT_2_PI < BIAS16 /\
  BIAS16 < P16_G4_TWO <= CODE_MAX16.
Proof.
  unfold P16_G4_GELU_C, P16_G4_HALF, P16_G4_SQRT_2_PI, P16_G4_TWO, BIAS16, CODE_MAX16.
  lia.
Qed.

Definition ptlf_layer_rope_n_rot (n_rot head_dim : Z) : Z :=
  if (0 <? n_rot) && (n_rot <=? head_dim) then n_rot else head_dim.

Theorem ptlf_layer_rope_n_rot_bounds : forall n_rot head_dim,
  0 < head_dim ->
  0 < ptlf_layer_rope_n_rot n_rot head_dim <= head_dim.
Proof.
  intros n_rot hd Hhd. unfold ptlf_layer_rope_n_rot.
  destruct (0 <? n_rot) eqn:H1; destruct (n_rot <=? hd) eqn:H2; simpl; lia.
Qed.

Definition ptlf_attn_ctx_end (non_causal : bool) (pos seq_len : Z) : Z :=
  if non_causal then (if seq_len <=? 1 then 0 else seq_len - 1) else pos.

Theorem ptlf_attn_ctx_end_bounds : forall non_causal pos seq_len,
  0 <= pos < seq_len ->
  0 <= ptlf_attn_ctx_end non_causal pos seq_len < seq_len.
Proof.
  intros nc pos sl H. unfold ptlf_attn_ctx_end.
  destruct nc; [destruct (sl <=? 1) eqn:H1 | ]; lia.
Qed.

(* --------------------------------------------------------------------- *)
(* Pure-log Gemma-4 / general graph ops & layout helpers                 *)
(* --------------------------------------------------------------------- *)

Definition p16_tanh_z (x : Z) : Z :=
  p16_sub_z (p16_mul_z P16_G4_TWO (p16_sig_z (p16_mul_z P16_G4_TWO x))) ONE16.

Definition p16_gelu_tanh_z (x : Z) : Z :=
  let x3 := p16_mul_z x (p16_mul_z x x) in
  let inner := p16_mul_z P16_G4_SQRT_2_PI (p16_add_z x (p16_mul_z P16_G4_GELU_C x3)) in
  p16_mul_z P16_G4_HALF (p16_mul_z x (p16_add_z ONE16 (p16_tanh_z inner))).

Definition p16_geglu_z (gate up : Z) : Z :=
  p16_mul_z (p16_gelu_tanh_z gate) up.

Definition p16_softcap_z (cap x : Z) : Z :=
  p16_mul_z cap (p16_tanh_z (p16_div_z x cap)).

Theorem p16_tanh_z_zero : p16_tanh_z 0 = 0.
Proof.
  unfold p16_tanh_z.
  replace (p16_mul_z P16_G4_TWO 0) with 0 by reflexivity.
  replace (p16_sig_z 0) with P16_G4_HALF by reflexivity.
  replace (p16_mul_z P16_G4_TWO P16_G4_HALF) with ONE16 by reflexivity.
  apply p16_sub_z_self.
Qed.

Theorem p16_gelu_tanh_z_zero : p16_gelu_tanh_z 0 = 0.
Proof.
  unfold p16_gelu_tanh_z.
  replace (p16_mul_z 0 (p16_add_z ONE16 (p16_tanh_z (p16_mul_z P16_G4_SQRT_2_PI (p16_add_z 0 (p16_mul_z P16_G4_GELU_C (p16_mul_z 0 (p16_mul_z 0 0)))))))) with 0.
  - unfold p16_mul_z, code_r. reflexivity.
  - unfold p16_mul_z, code_r. reflexivity.
Qed.

Theorem p16_geglu_z_zero_gate : forall up, p16_geglu_z 0 up = 0.
Proof.
  intro up. unfold p16_geglu_z. rewrite p16_gelu_tanh_z_zero.
  unfold p16_mul_z, code_r. reflexivity.
Qed.

Theorem p16_geglu_z_zero_up : forall gate, p16_geglu_z gate 0 = 0.
Proof.
  intro gate. unfold p16_geglu_z, p16_mul_z, code_r.
  rewrite orb_true_r. reflexivity.
Qed.

Theorem p16_softcap_z_zero_x : forall cap, p16_softcap_z cap 0 = 0.
Proof.
  intro cap. unfold p16_softcap_z.
  assert (Hdiv : p16_div_z 0 cap = 0) by (unfold p16_div_z, code_r; reflexivity).
  rewrite Hdiv, p16_tanh_z_zero.
  unfold p16_mul_z, code_r. rewrite orb_true_r. reflexivity.
Qed.

Theorem p16_softcap_z_zero_cap : forall x, p16_softcap_z 0 x = 0.
Proof.
  intro x. unfold p16_softcap_z, p16_mul_z, code_r. reflexivity.
Qed.

Definition ptlf_attn_sh_v (n_ctx : Z) : Z :=
  if n_ctx <=? 64 then 0
  else if n_ctx <=? 1024 then 4
  else 8.

Theorem ptlf_attn_sh_v_bounds : forall n_ctx,
  0 <= ptlf_attn_sh_v n_ctx <= 8.
Proof.
  intro n_ctx. unfold ptlf_attn_sh_v.
  destruct (n_ctx <=? 64); [lia | destruct (n_ctx <=? 1024); lia].
Qed.

Theorem ptlf_attn_sh_v_mono : forall n1 n2,
  n1 <= n2 -> ptlf_attn_sh_v n1 <= ptlf_attn_sh_v n2.
Proof.
  intros n1 n2 Hle. unfold ptlf_attn_sh_v.
  destruct (Z.leb_spec n1 64); destruct (Z.leb_spec n2 64);
    try destruct (Z.leb_spec n1 1024); try destruct (Z.leb_spec n2 1024); lia.
Qed.

Definition ptlf_rope_is_split (rope_type : Z) : bool :=
  (rope_type =? 2) || (rope_type =? 8) || (rope_type =? 40).

Theorem ptlf_rope_is_split_spec : forall rt,
  ptlf_rope_is_split rt = true <-> (rt = 2 \/ rt = 8 \/ rt = 40).
Proof.
  intro rt. unfold ptlf_rope_is_split.
  rewrite !orb_true_iff, !Z.eqb_eq. tauto.
Qed.

Definition ptlf_altup_correct_elem (pr_s pr_act ac coef : Z) : Z :=
  p16_add_z pr_s (p16_mul_z (p16_sub_z ac pr_act) coef).

Theorem ptlf_altup_correct_elem_no_innov : forall pr_s x coef,
  code_r pr_s <> 0 ->
  ptlf_altup_correct_elem pr_s x x coef = pr_s.
Proof.
  intros pr_s x coef Hnz.
  unfold ptlf_altup_correct_elem.
  rewrite p16_sub_z_self.
  assert (Hm : p16_mul_z 0 coef = 0) by (unfold p16_mul_z, code_r; reflexivity).
  rewrite Hm. unfold p16_add_z.
  destruct (Z.eqb_spec (code_r pr_s) 0); [lia | reflexivity].
Qed.

Theorem ptlf_altup_correct_elem_zero_coef : forall pr_s pr_act ac,
  code_r pr_s <> 0 ->
  ptlf_altup_correct_elem pr_s pr_act ac 0 = pr_s.
Proof.
  intros pr_s pr_act ac Hnz.
  unfold ptlf_altup_correct_elem.
  assert (Hm : p16_mul_z (p16_sub_z ac pr_act) 0 = 0).
  { unfold p16_mul_z, code_r. rewrite orb_true_r. reflexivity. }
  rewrite Hm. unfold p16_add_z.
  destruct (Z.eqb_spec (code_r pr_s) 0); [lia | reflexivity].
Qed.
