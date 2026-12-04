(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_clemmas.v -- Typed C-AST for PTLF16/m32/ops/kernel library,      *)
(*                   purity + ceval_fn proofs, and VM test vectors.      *)
(*                                                                       *)
(* Outputs (via @@FILE markers):                                         *)
(*   ptlf_lemmas.h     -- standalone C99 header via print_header         *)
(*   ptlf_lemmas_tv.h  -- Rocq vm_compute test vectors for every lemma   *)
(* ===================================================================== *)

From Stdlib Require Import List ZArith Bool String Ascii Lia.
From PTLF Require Import ptlf_trib ptlf16 ptlf_hadamard ptlf_mformats
                         ptlf_quant ptlf_ops ptlf_kernels
                         ptlf_graph_ffn ptlf_graph_attn ptlf_loader
                         ptlf_cprint ptlf_cast.
Import ListNotations.

Open Scope Z_scope.
Open Scope string_scope.

(* --------------------------------------------------------------------- *)
(* 1. Typed C-AST helpers and lookup tables for ptlf_lemmas.h            *)
(* --------------------------------------------------------------------- *)

Local Definition cv := CE_Var.
Local Definition ci := CE_Int.
Local Definition cu := CE_UInt.
Local Definition cadd a b := CE_Bin CB_Add a b.
Local Definition csub a b := CE_Bin CB_Sub a b.
Local Definition cmul a b := CE_Bin CB_Mul a b.
Local Definition cdiv a b := CE_Bin CB_Div a b.
Local Definition cmod a b := CE_Bin CB_Mod a b.
Local Definition cshl a b := CE_Bin CB_Shl a b.
Local Definition cshr a b := CE_Bin CB_Shr a b.
Local Definition cand a b := CE_Bin CB_And a b.
Local Definition cor  a b := CE_Bin CB_Or  a b.
Local Definition cxor a b := CE_Bin CB_Xor a b.
Local Definition cland a b := CE_Bin CB_LAnd a b.
Local Definition clor  a b := CE_Bin CB_LOr  a b.
Local Definition ceq  a b := CE_Bin CB_Eq  a b.
Local Definition cne  a b := CE_Bin CB_Ne  a b.
Local Definition clt  a b := CE_Bin CB_Lt  a b.
Local Definition cle  a b := CE_Bin CB_Le  a b.
Local Definition cgt  a b := CE_Bin CB_Gt  a b.
Local Definition cge  a b := CE_Bin CB_Ge  a b.
Local Definition cneg a := CE_Un CU_Neg a.
Local Definition cnot a := CE_Un CU_Not a.
Local Definition caddr a := CE_Un CU_Addr a.
Local Definition cpreinc a := CE_Un CU_PreInc a.
Local Definition cpredec a := CE_Un CU_PreDec a.
Local Definition ctern := CE_Tern.
Local Definition ccast := CE_Cast.
Local Definition ccall := CE_Call.
Local Definition cidx := CE_Idx.
Local Definition cfield := CE_Field.
Local Definition carrow := CE_Arrow.
Local Definition clet ty name init := CS_Decl false false ty name (Some init).
Local Definition cclet ty name init := CS_Decl true false ty name (Some init).
Local Definition clet0 ty name := CS_Decl false false ty name None.
Local Definition cset l r := CS_Assign l CA_Eq r.
Local Definition cret e := CS_Return (Some e).
Local Definition cret0 := CS_Return None.
Local Definition cif c t := CS_If c t [].
Local Definition cifelse c t f := CS_If c t f.

Local Definition ct_elem := CT_Named "ptlf_m32_elem_t".
Local Definition ct_blk  := CT_Named "ptlf_m32_block_t".
Local Definition ct_blk4 := CT_Named "ptlf_m32_block4_t".
Local Definition ct_m7   := CT_Named "ptlf_m7_1blk_t".
Local Definition ct_kv   := CT_Named "ptlf_kv_entry_1blk_t".
Local Definition ct_role := CT_Named "ptlf_role_t".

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

(* --------------------------------------------------------------------- *)
(* 2. Pure-logarithmic Rocq VM evaluator & test vectors (ptlf_lemmas_tv) *)
(* --------------------------------------------------------------------- *)

Local Close Scope string_scope.
Local Open Scope Z_scope.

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

Definition p16_sum_kahan_z (xs : list Z) : Z :=
  fst (fold_left (fun '(sum, c) x =>
         let y := p16_sub_z x c in
         let t := p16_add_z sum y in
         (t, p16_sub_z (p16_sub_z t sum) y)) xs (0, 0)).

Definition p16_max_r_z (xs : list Z) : Z :=
  fold_left (fun mx x => let r := code_r x in if mx <? r then r else mx) xs 0.

Definition p16_sum_block_z (xs : list Z) : Z :=
  let r_max := p16_max_r_z xs in
  if r_max =? 0 then 0
  else
    let q_max := p16_q (r_max - BIAS16) in
    let sum :=
      fold_left (fun acc c =>
        let r := code_r c in
        if r =? 0 then acc
        else
          let e := r - BIAS16 in
          let q := p16_q e in
          let d := q_max - q in
          if ADD_CUTOFF <=? d then acc
          else
            let k := e - q * RUNGS16 in
            let val := mant_at k * inv_q_at d in
            acc + (if code_neg c then - val else val)) xs 0 in
    if sum =? 0 then 0
    else
      let neg := sum <? 0 in
      let s := if neg then - sum else sum in
      if s <? 16384 then p16_sum_kahan_z xs
      else p16_encode_mant_z neg q_max s.

Definition vk_rmsnorm_z (eps : Z) (g x : list Z) : list Z :=
  let n := Z.of_nat (List.length x) in
  let s := fold_left (fun acc xi => p16_add_z acc (p16_mul_z xi xi)) x 0 in
  let irms := p16_rsqrt (p16_add_z (if n =? 0 then 0 else p16_div_z s (p16_of_pos_int_z n)) eps) in
  map (fun '(gi, xi) => p16_mul_z gi (p16_mul_z xi irms)) (combine g x).

Definition vk_layernorm_z (eps : Z) (g b x : list Z) : list Z :=
  let n := Z.of_nat (List.length x) in
  let s := fold_left p16_add_z x 0 in
  let mu := if n =? 0 then 0 else p16_div_z s (p16_of_pos_int_z n) in
  let vs := fold_left (fun acc xi => let xc := p16_sub_z xi mu in p16_add_z acc (p16_mul_z xc xc)) x 0 in
  let istd := p16_rsqrt (p16_add_z (if n =? 0 then 0 else p16_div_z vs (p16_of_pos_int_z n)) eps) in
  map (fun '((gi, bi), xi) => p16_add_z bi (p16_mul_z gi (p16_mul_z (p16_sub_z xi mu) istd)))
      (combine (combine g b) x).

Definition vk_softmax_z (x : list Z) : list Z :=
  match x with
  | [] => []
  | x0 :: tl =>
      let m := fold_left (fun acc xi => if p16_le_signed acc xi then xi else acc) tl x0 in
      let ex := map (fun xi => p16_exp_z (p16_sub_z xi m)) x in
      let s := fold_left p16_add_z ex 0 in
      map (fun ei => p16_div_z ei s) ex
  end.

Fixpoint vk_rope_z (angles x : list Z) : list Z :=
  match angles, x with
  | c :: s :: atail, x0 :: x1 :: xtail =>
      p16_sub_z (p16_mul_z x0 c) (p16_mul_z x1 s) ::
      p16_add_z (p16_mul_z x0 s) (p16_mul_z x1 c) ::
      vk_rope_z atail xtail
  | _, [x0] => [x0]
  | _, _ => []
  end.

Fixpoint fwht_step_z_aux (fuel h : nat) (v : list Z) : list Z :=
  match fuel, v with
  | O, _ | _, [] => []
  | S fuel', _ =>
      let left := firstn h v in
      let rest := skipn h v in
      let right := firstn h rest in
      let tail := skipn h rest in
      map (fun '(a, b) => p16_add_z a b) (combine left right)
      ++ map (fun '(a, b) => p16_sub_z a b) (combine left right)
      ++ fwht_step_z_aux fuel' h tail
  end.

Definition fwht_step_z (h : nat) (v : list Z) : list Z :=
  fwht_step_z_aux (List.length v) h v.

Definition fwht_pow2_z (k : nat) (v : list Z) : list Z :=
  let fix go (st : nat) (h : nat) (cur : list Z) : list Z :=
    match st with
    | O => cur
    | S st' => go st' (2 * h)%nat (fwht_step_z h cur)
    end in
  go k 1%nat v.

Definition had_trib_exp_z (k : Z) : Z :=
  if k =? 0 then 0 else if k =? 1 then 1 else if k =? 2 then 1
  else if k =? 3 then 2 else if k =? 4 then 2 else 3.

Definition p16_block_rot_z (v : list Z) : list Z :=
  let n := Z.of_nat (List.length v) in
  let fix go (ks : list nat) (cur : list Z) : list Z :=
    match ks with
    | [] => []
    | k :: ks' =>
        if negb (Z.land (Z.shiftr n (Z.of_nat k)) 1 =? 0) then
          let len := Nat.pow 2 k in
          let fk := had_trib_exp_z (Z.of_nat k) in
          map (p16_shift_rung (- fk)) (fwht_pow2_z k (firstn len cur)) ++ go ks' (skipn len cur)
        else go ks' cur
    end in
  go [5%nat; 4%nat; 3%nat; 2%nat; 1%nat; 0%nat] v.

Definition had_trib_corr_z (k : Z) : Z :=
  if k =? 0 then 16384 else if k =? 1 then 16605 else if k =? 2 then 16314
  else if k =? 3 then 16534 else if k =? 4 then 16243 else 16464.

Definition parseval_dot_z (w a : list Z) : Z :=
  let n := Z.of_nat (List.length w) in
  let fix go (ks : list nat) (cw ca : list Z) (acc : Z) : Z :=
    match ks with
    | [] => acc
    | k :: ks' =>
        if negb (Z.land (Z.shiftr n (Z.of_nat k)) 1 =? 0) then
          let len := Nat.pow 2 k in
          let prods := map (fun '(wi, ai) => p16_mul_z wi ai) (combine (firstn len cw) (firstn len ca)) in
          let d := p16_sum_block_z prods in
          go ks' (skipn len cw) (skipn len ca) (p16_add_z acc (p16_mul_z (had_trib_corr_z (Z.of_nat k)) d))
        else go ks' cw ca acc
    end in
  go [5%nat; 4%nat; 3%nat; 2%nat; 1%nat; 0%nat] w a 0.

Definition quant_1blk_z (B : Z) (rot : list Z) : Z * list (bool * Z) * list Z :=
  let sc := p16_max_r_z rot in
  let stride := Z.shiftl 1 (11 - B) in
  let lvls := Z.shiftl 1 B - 1 in
  let q_elem (s_B x : Z) : bool * Z :=
    let r := code_r x in
    if orb (r =? 0) (s_B =? 0) then (false, 0)
    else
      let delta := if s_B <=? r then 0 else s_B - r in
      let idx := (2 * delta + stride) / (2 * stride) in
      if lvls <=? idx then (false, 0)
      else (code_neg x, lvls - idx) in
  let dq_elem (B' s_B : Z) (q : bool * Z) : Z :=
    let '(neg, mag) := q in
    if orb (mag =? 0) (s_B =? 0) then 0
    else
      let stride' := Z.shiftl 1 (11 - B') in
      let lvls' := Z.shiftl 1 B' - 1 in
      let r_raw := s_B - (lvls' - mag) * stride' in
      let r := if r_raw <? 1 then 1 else if CODE_MAX16 <? r_raw then CODE_MAX16 else r_raw in
      if neg then Z.lor SIGN16 r else r in
  let qs := map (q_elem sc) rot in
  let rhat := map (dq_elem B sc) qs in
  let res := map (fun '(a, b) => p16_sub_z a b) (combine rot rhat) in
  let cs := p16_max_r_z res in
  let cstride := Z.shiftl 1 (11 - CORR_BPW) in
  let clvls := Z.shiftl 1 CORR_BPW - 1 in
  let qc (x : Z) : bool * Z :=
    let r := code_r x in
    if orb (r =? 0) (cs =? 0) then (false, 0)
    else
      let delta := if cs <=? r then 0 else cs - r in
      let idx := (2 * delta + cstride) / (2 * cstride) in
      if clvls <=? idx then (false, 0)
      else (code_neg x, clvls - idx) in
  let corr := map (fun x => dq_elem CORR_BPW cs (qc x)) res in
  (sc, qs, corr).

Definition dequant_1blk_z (B sc : Z) (qs : list (bool * Z)) : list Z :=
  let stride := Z.shiftl 1 (11 - B) in
  let lvls := Z.shiftl 1 B - 1 in
  map (fun p : bool * Z =>
    let '(neg, mag) := p in
    if orb (mag =? 0) (sc =? 0) then 0
    else
      let r_raw := sc - (lvls - mag) * stride in
      let r := if r_raw <? 1 then 1 else if CODE_MAX16 <? r_raw then CODE_MAX16 else r_raw in
      if neg then Z.lor SIGN16 r else r) qs.

Definition m32_mixed_dot_corr_z (Bw Ba : Z) (wblk ablk : Z * list (bool * Z) * list Z) : Z :=
  let '(wsc, wqs, wc) := wblk in
  let '(asc, aqs, ac) := ablk in
  let n := Z.of_nat (List.length wqs) in
  let rel_prod (qw qa : bool * Z) : Z :=
    let '(nw, mw) := qw in
    let '(na, ma) := qa in
    if orb (mw =? 0) (ma =? 0) then 0
    else
      let sw := Z.shiftl 1 (11 - Bw) in
      let lw := Z.shiftl 1 Bw - 1 in
      let sa := Z.shiftl 1 (11 - Ba) in
      let la := Z.shiftl 1 Ba - 1 in
      let r_raw := BIAS16 - (lw - mw) * sw - (la - ma) * sa in
      let r := if r_raw <? 1 then 1 else if CODE_MAX16 <? r_raw then CODE_MAX16 else r_raw in
      if xorb nw na then Z.lor SIGN16 r else r in
  let fix go (ks : list nat) (cw ca : list (bool * Z)) (acc : Z) : Z :=
    match ks with
    | [] => acc
    | k :: ks' =>
        if negb (Z.land (Z.shiftr n (Z.of_nat k)) 1 =? 0) then
          let len := Nat.pow 2 k in
          let s := fold_left (fun a '(qw, qa) => p16_add_z a (rel_prod qw qa))
                     (combine (firstn len cw) (firstn len ca)) 0 in
          go ks' (skipn len cw) (skipn len ca) (p16_add_z acc (p16_mul_z (had_trib_corr_z (Z.of_nat k)) s))
        else go ks' cw ca acc
    end in
  let rel := go [5%nat; 4%nat; 3%nat; 2%nat; 1%nat; 0%nat] wqs aqs 0 in
  let prim := p16_mul_z (p16_mul_z wsc asc) rel in
  let wr := dequant_1blk_z Bw wsc wqs in
  let ar := dequant_1blk_z Ba asc aqs in
  let corr := p16_add_z (parseval_dot_z wr ac)
                (p16_add_z (parseval_dot_z wc ar) (parseval_dot_z wc ac)) in
  p16_add_z prim corr.

Definition run_mixed_gemv_z (Bw Ba : Z) (W : list (list Z)) (A : list Z) : list Z :=
  let s_T := p16_add_z (p16_max_r_z (List.concat W)) ONE16 in
  let ablk := quant_1blk_z Ba (p16_block_rot_z A) in
  map (fun row =>
    let r1 := map (fun x => p16_div_z x s_T) row in
    let s_r := p16_add_z (p16_max_r_z r1) ONE16 in
    let r2 := map (fun x => p16_div_z x s_r) r1 in
    let wblk := quant_1blk_z Bw (p16_block_rot_z r2) in
    p16_mul_z (p16_mul_z s_T s_r) (m32_mixed_dot_corr_z Bw Ba wblk ablk)) W.

Definition m7_rot_coeffs_z (blk : Z * list (bool * Z) * list Z) : list Z :=
  let '(sc, qs, corr) := blk in
  map (fun '(dq, c) => p16_add_z dq c) (combine (dequant_1blk_z 7 sc qs) corr).

Definition m7_pack_z (v : list Z) : Z * list (bool * Z) * list Z :=
  quant_1blk_z 7 (p16_block_rot_z v).

Definition m7_dot_z (x y : Z * list (bool * Z) * list Z) : Z :=
  parseval_dot_z (m7_rot_coeffs_z x) (m7_rot_coeffs_z y).

Definition m7_rms_scale_z (eps : Z) (x : Z * list (bool * Z) * list Z) : Z :=
  let '(_, qs, _) := x in
  p16_rsqrt (p16_add_z (p16_div_z (m7_dot_z x x) (p16_of_pos_int_z (Z.of_nat (List.length qs)))) eps).

Definition m7_add_z (x y : Z * list (bool * Z) * list Z) : Z * list (bool * Z) * list Z :=
  quant_1blk_z 7 (map (fun '(a, b) => p16_add_z a b) (combine (m7_rot_coeffs_z x) (m7_rot_coeffs_z y))).

Definition tv_pairs_a : list Z :=
  [0; 1; BIAS16; BIAS16 + RUNGS16; BIAS16 + 2 * RUNGS16;
   BIAS16 - RUNGS16; SIGN16 + BIAS16; SIGN16 + BIAS16 + RUNGS16;
   16500; 16200; 24576; 32767; 32768 + 16500; 32768 + 24576].

Definition tv_pairs_b : list Z :=
  [0; BIAS16; BIAS16 + RUNGS16; SIGN16 + BIAS16; 16385; 16640;
   16128; 32768 + 16385; 8192; 24575; 1; 32767; 16500; 32768 + 16500].

Definition tv_add_out : list Z :=
  map (fun '(a, b) => p16_add_z a b) (combine tv_pairs_a tv_pairs_b).

Definition tv_sub_out : list Z :=
  map (fun '(a, b) => p16_sub_z a b) (combine tv_pairs_a tv_pairs_b).

Definition tv_mul_out : list Z :=
  map (fun '(a, b) => p16_mul_z a b) (combine tv_pairs_a tv_pairs_b).

Definition tv_div_out : list Z :=
  map (fun '(a, b) => p16_div_z a b) (combine tv_pairs_a tv_pairs_b).

Definition tv_unary_in : list Z :=
  [0; 1; 8192; 16128; BIAS16 - RUNGS16; BIAS16; BIAS16 + 1;
   BIAS16 + RUNGS16; BIAS16 + 2 * RUNGS16; 20000; 32767;
   SIGN16; SIGN16 + 1; SIGN16 + BIAS16; SIGN16 + BIAS16 + RUNGS16; 65535].

Definition tv_exp_out  : list Z := map p16_exp_z tv_unary_in.
Definition tv_sig_out  : list Z := map p16_sig_z tv_unary_in.
Definition tv_silu_out : list Z := map p16_silu_z tv_unary_in.

Definition tv_W : list (list Z) :=
  [[BIAS16; BIAS16 + RUNGS16; SIGN16 + BIAS16; 0; BIAS16 + 2 * RUNGS16];
   [BIAS16; 0; BIAS16; BIAS16; SIGN16 + BIAS16]].

Definition tv_A1 : list Z :=
  [BIAS16; BIAS16; BIAS16; BIAS16; BIAS16].

Definition tv_A2 : list Z :=
  [BIAS16 + RUNGS16; 0; BIAS16; SIGN16 + BIAS16; BIAS16].

Definition tv_gemv_out : list Z := run_mixed_gemv_z 4 7 tv_W tv_A1.

Definition tv_gemm_out : list Z :=
  let g1 := run_mixed_gemv_z 4 7 tv_W tv_A1 in
  let g2 := run_mixed_gemv_z 4 5 tv_W tv_A2 in
  [nth 0 g1 0; nth 0 g2 0; nth 1 g1 0; nth 1 g2 0].

Definition tv_vec_x : list Z := [BIAS16; SIGN16 + BIAS16; 0; BIAS16 + RUNGS16].
Definition tv_vec_g : list Z := [BIAS16; BIAS16; BIAS16; BIAS16].
Definition tv_vec_b : list Z := [0; 0; 0; 0].

Definition tv_rmsnorm_out   : list Z := vk_rmsnorm_z 1 tv_vec_g tv_vec_x.
Definition tv_layernorm_out : list Z := vk_layernorm_z 1 tv_vec_g tv_vec_b tv_vec_x.
Definition tv_softmax_out   : list Z := vk_softmax_z tv_vec_x.
Definition tv_rope_out      : list Z := vk_rope_z [BIAS16; 0; BIAS16; 0] tv_vec_x.

Definition tv_m7_x_z : Z * list (bool * Z) * list Z := m7_pack_z [ONE16; SIGN16 + ONE16].

Definition tv_m7_dot_val : list Z :=
  [m7_dot_z tv_m7_x_z tv_m7_x_z; m7_rms_scale_z 1 tv_m7_x_z].

Definition tv_I2_rows_z : list (Z * (Z * list (bool * Z) * list Z)) :=
  let s_T := p16_add_z ONE16 ONE16 in
  map (fun row =>
    let r1 := map (fun x => p16_div_z x s_T) row in
    let s_r := p16_add_z (p16_max_r_z r1) ONE16 in
    let r2 := map (fun x => p16_div_z x s_r) r1 in
    (p16_mul_z s_T s_r, m7_pack_z r2)) [[ONE16; 0]; [0; ONE16]].

Definition tv_ffn_rot_out : list Z :=
  let s_ffn := m7_rms_scale_z 1 tv_m7_x_z in
  let sw := map (fun '(sr, wb) =>
    let mm := p16_mul_z s_ffn (p16_mul_z sr (m7_dot_z wb tv_m7_x_z)) in
    p16_swiglu_z mm mm) tv_I2_rows_z in
  let m7_a := m7_pack_z sw in
  let down_in := map (fun '(sr, wb) => p16_mul_z sr (m7_dot_z wb m7_a)) tv_I2_rows_z in
  m7_rot_coeffs_z (m7_add_z tv_m7_x_z (m7_pack_z down_in)).

Definition tv_attn_rot_out : list Z :=
  let s_ffn := m7_rms_scale_z 1 tv_m7_x_z in
  let v_raw := map (fun '(sr, wb) => p16_mul_z s_ffn (p16_mul_z sr (m7_dot_z wb tv_m7_x_z))) tv_I2_rows_z in
  let q_rp := vk_rope_z [ONE16; 0] v_raw in
  let m7_q := m7_pack_z q_rp in
  let m7_v := m7_pack_z v_raw in
  let sc := [p16_mul_z ONE16 (m7_dot_z m7_q m7_q)] in
  let sm := vk_softmax_z sc in
  let p0 := nth 0 sm 0 in
  let wv := map (fun c => p16_mul_z p0 c) (m7_rot_coeffs_z m7_v) in
  m7_rot_coeffs_z (quant_1blk_z 7 wv).

Definition tv_load_bpw : list Z :=
  [ select_tensor_bpw 4 1 RoleNorm1D;
    select_tensor_bpw 4 3 RoleTensor3D;
    select_tensor_bpw 4 2 RoleAltUp;
    select_tensor_bpw 4 2 RoleMoE;
    select_tensor_bpw 4 2 RoleEmbed;
    select_tensor_bpw 4 2 RoleLMHead;
    select_tensor_bpw 4 2 RoleLoRA;
    select_tensor_bpw 4 2 RoleLinear2D;
    select_tensor_bpw 2 2 RoleLinear2D;
    select_tensor_bpw 9 2 RoleLinear2D ].

Local Open Scope string_scope.

Definition c_u16_array (name : string) (xs : list Z) : list string :=
  [cat ["static const uint16_t "; name; "["; zstr (Z.of_nat (List.length xs)); "] = {"]]
  ++ rows xs ++ ["};"; ""].

Definition lemmas_tv_header : string :=
  lines (
    [ "// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0";
      "// Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF.";
      "// Generated by docs/ptlf-spec/ptlf_clemmas.v. Do not edit.";
      "// Expected outputs are evaluated inside Rocq's VM from proven pure-log lemmas.";
      "#pragma once";
      "";
      "#include <stdint.h>";
      "" ]
    ++ c_u16_array "ptlf_tv_pair_a" tv_pairs_a
    ++ c_u16_array "ptlf_tv_pair_b" tv_pairs_b
    ++ c_u16_array "ptlf_tv_add"    tv_add_out
    ++ c_u16_array "ptlf_tv_sub"    tv_sub_out
    ++ c_u16_array "ptlf_tv_mul"    tv_mul_out
    ++ c_u16_array "ptlf_tv_div"    tv_div_out
    ++ c_u16_array "ptlf_tv_u_in"   tv_unary_in
    ++ c_u16_array "ptlf_tv_exp"    tv_exp_out
    ++ c_u16_array "ptlf_tv_sig"    tv_sig_out
    ++ c_u16_array "ptlf_tv_silu"   tv_silu_out
    ++ c_u16_array "ptlf_tv_gemv"   tv_gemv_out
    ++ c_u16_array "ptlf_tv_gemm"   tv_gemm_out
    ++ c_u16_array "ptlf_tv_vec_x"  tv_vec_x
    ++ c_u16_array "ptlf_tv_vec_g"  tv_vec_g
    ++ c_u16_array "ptlf_tv_vec_b"  tv_vec_b
    ++ c_u16_array "ptlf_tv_rms"    tv_rmsnorm_out
    ++ c_u16_array "ptlf_tv_ln"     tv_layernorm_out
    ++ c_u16_array "ptlf_tv_smax"   tv_softmax_out
    ++ c_u16_array "ptlf_tv_rope"   tv_rope_out
    ++ c_u16_array "ptlf_tv_m7_s"   tv_m7_dot_val
    ++ c_u16_array "ptlf_tv_ffn_rot"  tv_ffn_rot_out
    ++ c_u16_array "ptlf_tv_attn_rot" tv_attn_rot_out
    ++ c_u16_array "ptlf_tv_load_bpw" tv_load_bpw
  ).

(* --------------------------------------------------------------------- *)
(* 3. Named function bodies for semantic verification via ceval_fn       *)
(* --------------------------------------------------------------------- *)

Definition body_p16_code_r : list cstmt := [
  cret (ccast CT_U16 (cand (cv "c") (cv "PTLF_CODE_MAX16")))
].

Definition body_p16_code_neg : list cstmt := [
  cret (cne (cand (cv "c") (cv "PTLF_SIGN16")) (ci 0))
].

Definition body_p16_neg : list cstmt := [
  cret (ctern (ceq (ccall "p16_code_r" [cv "c"]) (ci 0))
              (ci 0)
              (ccast CT_U16 (cxor (cv "c") (cv "PTLF_SIGN16"))))
].

Definition body_p16_mul : list cstmt := [
  clet CT_U16 "r1" (ccall "p16_code_r" [cv "c1"]);
  clet CT_U16 "r2" (ccall "p16_code_r" [cv "c2"]);
  cif (clor (ceq (cv "r1") (ci 0)) (ceq (cv "r2") (ci 0))) [cret (ci 0)];
  clet CT_Int "neg" (cxor (ccall "p16_code_neg" [cv "c1"]) (ccall "p16_code_neg" [cv "c2"]));
  clet CT_I32 "r_raw" (csub (cadd (ccast CT_I32 (cv "r1")) (ccast CT_I32 (cv "r2"))) (cv "PTLF_BIAS16"));
  clet CT_U16 "r" (ccast CT_U16 (ctern (clt (cv "r_raw") (ci 1))
                                        (ci 1)
                                        (ctern (cgt (cv "r_raw") (cv "PTLF_CODE_MAX16"))
                                               (cv "PTLF_CODE_MAX16")
                                               (cv "r_raw"))));
  cret (ctern (cv "neg") (ccast CT_U16 (cor (cv "PTLF_SIGN16") (cv "r"))) (cv "r"))
].

Definition body_p16_div : list cstmt := [
  clet CT_U16 "r1" (ccall "p16_code_r" [cv "c1"]);
  clet CT_U16 "r2" (ccall "p16_code_r" [cv "c2"]);
  cif (clor (ceq (cv "r1") (ci 0)) (ceq (cv "r2") (ci 0))) [cret (ci 0)];
  clet CT_Int "neg" (cxor (ccall "p16_code_neg" [cv "c1"]) (ccall "p16_code_neg" [cv "c2"]));
  clet CT_I32 "r_raw" (cadd (csub (ccast CT_I32 (cv "r1")) (ccast CT_I32 (cv "r2"))) (cv "PTLF_BIAS16"));
  clet CT_U16 "r" (ccast CT_U16 (ctern (clt (cv "r_raw") (ci 1))
                                        (ci 1)
                                        (ctern (cgt (cv "r_raw") (cv "PTLF_CODE_MAX16"))
                                               (cv "PTLF_CODE_MAX16")
                                               (cv "r_raw"))));
  cret (ctern (cv "neg") (ccast CT_U16 (cor (cv "PTLF_SIGN16") (cv "r"))) (cv "r"))
].

Definition body_p16_ln : list cstmt := [
  clet CT_U16 "r" (ccall "p16_code_r" [cv "c"]);
  cif (ceq (cv "r") (ci 0)) [cret (ccast CT_U16 (cor (cv "PTLF_SIGN16") (cv "PTLF_CODE_MAX16")))];
  clet CT_I32 "d" (csub (ccast CT_I32 (cv "r")) (cv "PTLF_BIAS16"));
  cif (ceq (cv "d") (ci 0)) [cret (ci 0)];
  clet CT_U16 "abs_d" (ccall "p16_of_pos_int" [ctern (clt (cv "d") (ci 0)) (cneg (cv "d")) (cv "d")]);
  clet CT_U16 "res" (ccall "p16_div" [cv "abs_d"; ci 18922]);
  cret (ctern (clt (cv "d") (ci 0)) (ccall "p16_neg" [cv "res"]) (cv "res"))
].

(* --------------------------------------------------------------------- *)
(* 4. Typed C-AST for ptlf_lemmas.h                                      *)
(* --------------------------------------------------------------------- *)

Definition ptlf_lemmas_ast : list cdecl := [
  CD_Comment "SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0";
  CD_Comment "Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF.";
  CD_Comment "Generated by docs/ptlf-spec/ptlf_clemmas.v. Do not edit.";
  CD_Comment "Integer-only PTLF16, m32 (B=2..7), Hadamard, Parseval GEMV/GEMM, and ops.";
  CD_PragmaOnce;
  CD_Include true "stdint.h";
  CD_Include true "stddef.h";
  CD_Include true "string.h";

  CD_Define "PTLF_RUNGS16"    (ci RUNGS16);
  CD_Define "PTLF_BIAS16"     (ci BIAS16);
  CD_Define "PTLF_SIGN16"     (ci SIGN16);
  CD_Define "PTLF_CODE_MAX16" (ci CODE_MAX16);
  CD_Define "PTLF_ONE16"      (ci ONE16);
  CD_Define "PTLF_CORR_BPW"   (ci CORR_BPW);
  CD_Define "PTLF_ADD_CUTOFF" (ci ADD_CUTOFF);
  CD_Define "PTLF_INV_LN_T16" (ci INV_LN_T16);

  CD_TypedefStruct "ptlf_m32_elem_t" [
    CF_Field CT_U8 "neg" None;
    CF_Field CT_U8 "mag" None
  ];
  CD_TypedefStruct "ptlf_m32_block_t" [
    CF_Field CT_U16 "scale" None;
    CF_Field CT_U8  "len"   None;
    CF_Field CT_U8  "qs"    (Some 32%nat)
  ];
  CD_TypedefStruct "ptlf_m32_block4_t" [
    CF_Field CT_U16 "scale" None;
    CF_Field CT_U8  "len"   None;
    CF_Field CT_U8  "qs"    (Some 16%nat)
  ];

  CD_StaticInlineFn ct_elem "m32_make_elem" [(CT_U8, "neg"); (CT_U8, "mag")] [
    clet ct_elem "e" (CE_InitList [cv "neg"; cv "mag"]);
    cret (cv "e")
  ];

  CD_StaticInlineFn CT_U8 "m32_pack_u8" [(ct_elem, "q")] [
    cret (ccast CT_U8 (cor (cshl (cand (cfield (cv "q") "neg") (ci 1)) (ci 7))
                           (cand (cfield (cv "q") "mag") (ci 127))))
  ];

  CD_StaticInlineFn ct_elem "m32_unpack_u8" [(CT_U8, "b")] [
    cret (ccall "m32_make_elem" [
      ccast CT_U8 (cshr (cv "b") (ci 7));
      ccast CT_U8 (cand (cv "b") (ci 127))
    ])
  ];

  CD_StaticInlineFn ct_elem "m32_get_u4" [(CT_Ptr true CT_U8, "qs4"); (CT_Size, "i")] [
    clet CT_U8 "b" (cidx (cv "qs4") (cshr (cv "i") (ci 1)));
    cret (ctern (cand (cv "i") (ci 1))
                (ccall "m32_make_elem" [
                  ccast CT_U8 (cand (cshr (cv "b") (ci 7)) (ci 1));
                  ccast CT_U8 (cand (cshr (cv "b") (ci 4)) (ci 7))
                ])
                (ccall "m32_make_elem" [
                  ccast CT_U8 (cand (cshr (cv "b") (ci 3)) (ci 1));
                  ccast CT_U8 (cand (cv "b") (ci 7))
                ]))
  ];

  CD_StaticInlineFn CT_Void "m32_set_u4" [(CT_Ptr false CT_U8, "qs4"); (CT_Size, "i"); (ct_elem, "q")] [
    clet CT_U8 "nib" (ccast CT_U8 (cor (cshl (cand (cfield (cv "q") "neg") (ci 1)) (ci 3))
                                        (cand (cfield (cv "q") "mag") (ci 7))));
    cifelse (cand (cv "i") (ci 1))
      [cset (cidx (cv "qs4") (cshr (cv "i") (ci 1)))
            (ccast CT_U8 (cor (cand (cidx (cv "qs4") (cshr (cv "i") (ci 1))) (ci 15))
                              (cshl (cv "nib") (ci 4))))]
      [cset (cidx (cv "qs4") (cshr (cv "i") (ci 1)))
            (ccast CT_U8 (cor (cand (cidx (cv "qs4") (cshr (cv "i") (ci 1))) (ci 240))
                              (cv "nib")))]
  ];

  CD_StaticInlineFn CT_U16 "p16_code_r"   [(CT_U16, "c")] body_p16_code_r;
  CD_StaticInlineFn CT_Int "p16_code_neg" [(CT_U16, "c")] body_p16_code_neg;

  CD_StaticInlineFn CT_I32 "p16_q" [(CT_I32, "e")] [
    cret (csub (cdiv (cadd (cv "e") (cv "PTLF_BIAS16")) (cv "PTLF_RUNGS16"))
               (cdiv (cv "PTLF_BIAS16") (cv "PTLF_RUNGS16")))
  ];

  CD_StaticInlineFn CT_I32 "p16_k" [(CT_I32, "e")] [
    cret (csub (cv "e") (cmul (ccall "p16_q" [cv "e"]) (cv "PTLF_RUNGS16")))
  ];

  CD_StaticInlineFn CT_I32 "p16_div_rnd" [(CT_I32, "num"); (CT_I32, "den")] [
    clet CT_I32 "a" (cadd (cmul (ci 2) (cv "num")) (cv "den"));
    clet CT_I32 "b" (cmul (ci 2) (cv "den"));
    clet CT_I32 "q" (cdiv (cv "a") (cv "b"));
    clet CT_I32 "r" (cmod (cv "a") (cv "b"));
    cif (clt (cv "r") (ci 0)) [CS_Assign (cv "q") CA_Sub (ci 1)];
    cret (cv "q")
  ];

  CD_StaticInlineFn (CT_Ptr true CT_I32) "p16_mant_table" [] [
    CS_DeclArr true true CT_I32 "mant" [256%nat] (Some (map ci p16_mant_vals));
    cret (cv "mant")
  ];

  CD_StaticInlineFn (CT_Ptr true CT_I32) "p16_inv_q_table" [] [
    CS_DeclArr true true CT_I32 "inv_q" [14%nat] (Some (map ci p16_inv_q_vals));
    cret (cv "inv_q")
  ];

  CD_StaticInlineFn CT_U16 "p16_encode_mant" [(CT_Int, "neg"); (CT_I32, "q_out"); (CT_I32, "s")] [
    cif (cle (cv "s") (ci 0)) [cret (ci 0)];
    CS_While (cge (cv "s") (ci 7714527)) [
      cset (cv "s") (ctern (cge (cv "s") (ci 60000000))
                           (ccast CT_I32 (cmul (cshr (ccast CT_U32 (cv "s")) (ci 12)) (cu 2227)))
                           (cshr (cmul (cshr (cv "s") (ci 6)) (ci 2227)) (ci 6)));
      CS_Expr (cpreinc (cv "q_out"))
    ];
    CS_While (clt (cv "s") (ci 4194304)) [
      cset (cv "s") (cshr (cmul (cshr (cv "s") (ci 5)) (ci 3767)) (ci 6));
      CS_Expr (cpredec (cv "q_out"));
      cif (cle (cv "s") (ci 0)) [cret (ci 0)]
    ];
    CS_DeclArr true true CT_U8 "k_lut" [430%nat] (Some (map ci p16_k_lut_vals));
    clet CT_I32 "idx" (cshr (csub (cshr (cv "s") (ci 11)) (ci 2048)) (ci 2));
    cif (clt (cv "idx") (ci 0)) [cset (cv "idx") (ci 0)];
    cif (cgt (cv "idx") (ci 429)) [cset (cv "idx") (ci 429)];
    clet CT_I32 "k" (cidx (cv "k_lut") (cv "idx"));
    clet CT_I32 "r_raw" (cadd (cadd (cmul (cv "q_out") (cv "PTLF_RUNGS16")) (cv "k")) (cv "PTLF_BIAS16"));
    clet CT_U16 "r_out" (ccast CT_U16 (ctern (clt (cv "r_raw") (ci 1))
                                              (ci 1)
                                              (ctern (cgt (cv "r_raw") (cv "PTLF_CODE_MAX16"))
                                                     (cv "PTLF_CODE_MAX16")
                                                     (cv "r_raw"))));
    cret (ctern (cv "neg") (ccast CT_U16 (cor (cv "PTLF_SIGN16") (cv "r_out"))) (cv "r_out"))
  ];

  CD_StaticInlineFn CT_U16 "p16_neg"  [(CT_U16, "c")] body_p16_neg;

  CD_StaticInlineFn CT_U16 "p16_relu" [(CT_U16, "c")] [
    cret (ccast CT_U16 (cmul (ccast CT_U16 (cnot (ccall "p16_code_neg" [cv "c"]))) (cv "c")))
  ];

  CD_Define "PTLF_LOG_ADD_CUTOFF" (ci 2848);

  CD_StaticInlineFn (CT_Ptr true CT_U16) "p16_log1p_table" [] [
    CS_DeclArr false true CT_U16 "tbl" [2848%nat] None;
    CS_Decl false true CT_Int "inited" (Some (ci 0));
    cif (cnot (cv "inited")) [
      clet (CT_Ptr true CT_I32) "mant" (ccall "p16_mant_table" []);
      clet (CT_Ptr true CT_I32) "inv_q" (ccall "p16_inv_q_table" []);
      cclet CT_I32 "v1" (cmul (cidx (cv "mant") (ci 0)) (ci 2048));
      CS_For (clet CT_I32 "diff" (ci 0))
             (clt (cv "diff") (cv "PTLF_LOG_ADD_CUTOFF"))
             (CS_Expr (cpreinc (cv "diff"))) [
        clet CT_I32 "e2" (cneg (cv "diff"));
        clet CT_I32 "q2" (ccall "p16_q" [cv "e2"]);
        clet CT_I32 "k2" (ccall "p16_k" [cv "e2"]);
        clet CT_I32 "d"  (cneg (cv "q2"));
        clet CT_I32 "v2" (ctern (clt (cv "d") (cv "PTLF_ADD_CUTOFF"))
                                 (cmul (cidx (cv "mant") (cv "k2")) (cidx (cv "inv_q") (cv "d")))
                                 (ci 0));
        clet CT_U16 "c" (ccall "p16_encode_mant" [ci 0; ci 0; cadd (cv "v1") (cv "v2")]);
        clet CT_I32 "r" (csub (ccast CT_I32 (ccall "p16_code_r" [cv "c"])) (cv "PTLF_BIAS16"));
        cset (cidx (cv "tbl") (cv "diff")) (ccast CT_U16 (ctern (cgt (cv "r") (ci 0)) (cv "r") (ci 0)))
      ];
      cset (cv "inited") (ci 1)
    ];
    cret (cv "tbl")
  ];

  CD_StaticInlineFn (CT_Ptr true CT_U16) "p16_log1m_table" [] [
    CS_DeclArr false true CT_U16 "tbl" [2848%nat] None;
    CS_Decl false true CT_Int "inited" (Some (ci 0));
    cif (cnot (cv "inited")) [
      clet (CT_Ptr true CT_I32) "mant" (ccall "p16_mant_table" []);
      clet (CT_Ptr true CT_I32) "inv_q" (ccall "p16_inv_q_table" []);
      cclet CT_I32 "v1" (cmul (cidx (cv "mant") (ci 0)) (ci 2048));
      cset (cidx (cv "tbl") (ci 0)) (ci 0);
      CS_For (clet CT_I32 "diff" (ci 1))
             (clt (cv "diff") (cv "PTLF_LOG_ADD_CUTOFF"))
             (CS_Expr (cpreinc (cv "diff"))) [
        clet CT_I32 "e2" (cneg (cv "diff"));
        clet CT_I32 "q2" (ccall "p16_q" [cv "e2"]);
        clet CT_I32 "k2" (ccall "p16_k" [cv "e2"]);
        clet CT_I32 "d"  (cneg (cv "q2"));
        clet CT_I32 "v2" (ctern (clt (cv "d") (cv "PTLF_ADD_CUTOFF"))
                                 (cmul (cidx (cv "mant") (cv "k2")) (cidx (cv "inv_q") (cv "d")))
                                 (ci 0));
        clet CT_I32 "s" (csub (cv "v1") (cv "v2"));
        cifelse (cle (cv "s") (ci 0))
          [cset (cidx (cv "tbl") (cv "diff")) (cv "PTLF_CODE_MAX16")]
          [clet CT_U16 "c" (ccall "p16_encode_mant" [ci 0; ci 0; cv "s"]);
           clet CT_I32 "r" (csub (cv "PTLF_BIAS16") (ccast CT_I32 (ccall "p16_code_r" [cv "c"])));
           cset (cidx (cv "tbl") (cv "diff")) (ccast CT_U16 (ctern (cgt (cv "r") (ci 0)) (cv "r") (ci 0)))]
      ];
      cset (cv "inited") (ci 1)
    ];
    cret (cv "tbl")
  ];

  CD_StaticInlineFn CT_U16 "p16_combine_ge"
    [(CT_Int, "neg1"); (CT_U16, "r1"); (CT_Int, "same_sign"); (CT_U16, "r2")] [
    clet CT_U16 "diff" (ccast CT_U16 (csub (cv "r1") (cv "r2")));
    cif (cland (cnot (cv "same_sign")) (ceq (cv "diff") (ci 0))) [cret (ci 0)];
    cif (cge (cv "diff") (cv "PTLF_LOG_ADD_CUTOFF")) [
      cret (ctern (cv "neg1") (ccast CT_U16 (cor (cv "PTLF_SIGN16") (cv "r1"))) (cv "r1"))
    ];
    clet0 CT_I32 "r_out";
    cifelse (cv "same_sign")
      [cset (cv "r_out") (cadd (ccast CT_I32 (cv "r1"))
                               (ccast CT_I32 (cidx (ccall "p16_log1p_table" []) (cv "diff"))));
       cif (cgt (cv "r_out") (cv "PTLF_CODE_MAX16")) [cset (cv "r_out") (cv "PTLF_CODE_MAX16")]]
      [cset (cv "r_out") (csub (ccast CT_I32 (cv "r1"))
                               (ccast CT_I32 (cidx (ccall "p16_log1m_table" []) (cv "diff"))));
       cif (cle (cv "r_out") (ci 0)) [cret (ci 0)]];
    cret (ctern (cv "neg1")
                (ccast CT_U16 (cor (cv "PTLF_SIGN16") (ccast CT_U16 (cv "r_out"))))
                (ccast CT_U16 (cv "r_out")))
  ];

  CD_StaticInlineFn CT_U16 "p16_add" [(CT_U16, "c1"); (CT_U16, "c2")] [
    clet CT_U16 "r1" (ccall "p16_code_r" [cv "c1"]);
    clet CT_U16 "r2" (ccall "p16_code_r" [cv "c2"]);
    cif (ceq (cv "r1") (ci 0)) [cret (ctern (ceq (cv "r2") (ci 0)) (ci 0) (cv "c2"))];
    cif (ceq (cv "r2") (ci 0)) [cret (cv "c1")];
    clet CT_Int "n1" (ccall "p16_code_neg" [cv "c1"]);
    clet CT_Int "n2" (ccall "p16_code_neg" [cv "c2"]);
    clet CT_Int "same" (ceq (cv "n1") (cv "n2"));
    cret (ctern (cle (cv "r2") (cv "r1"))
                (ccall "p16_combine_ge" [cv "n1"; cv "r1"; cv "same"; cv "r2"])
                (ccall "p16_combine_ge" [cv "n2"; cv "r2"; cv "same"; cv "r1"]))
  ];

  CD_StaticInlineFn CT_U16 "p16_sub" [(CT_U16, "c1"); (CT_U16, "c2")] [
    cret (ccall "p16_add" [cv "c1"; ccall "p16_neg" [cv "c2"]])
  ];

  CD_StaticInlineFn CT_U16 "p16_sum_kahan" [(CT_Ptr true CT_U16, "v"); (CT_Size, "n")] [
    clet CT_U16 "sum" (ci 0);
    clet CT_U16 "c"   (ci 0);
    CS_For (clet CT_Size "i" (ci 0)) (clt (cv "i") (cv "n")) (CS_Expr (cpreinc (cv "i"))) [
      clet CT_U16 "y" (ccall "p16_sub" [cidx (cv "v") (cv "i"); cv "c"]);
      clet CT_U16 "t" (ccall "p16_add" [cv "sum"; cv "y"]);
      cset (cv "c") (ccall "p16_sub" [ccall "p16_sub" [cv "t"; cv "sum"]; cv "y"]);
      cset (cv "sum") (cv "t")
    ];
    cret (cv "sum")
  ];

  CD_StaticInlineFn CT_U16 "p16_sum_block256" [(CT_Ptr true CT_U16, "v"); (CT_Size, "n")] [
    clet CT_U16 "r_max" (ci 0);
    CS_For (clet CT_Size "i" (ci 0)) (clt (cv "i") (cv "n")) (CS_Expr (cpreinc (cv "i"))) [
      clet CT_U16 "r" (ccast CT_U16 (cand (cidx (cv "v") (cv "i")) (cv "PTLF_CODE_MAX16")));
      cif (cgt (cv "r") (cv "r_max")) [cset (cv "r_max") (cv "r")]
    ];
    cif (ceq (cv "r_max") (ci 0)) [cret (ci 0)];
    clet (CT_Ptr true CT_I32) "mant" (ccall "p16_mant_table" []);
    clet (CT_Ptr true CT_I32) "inv_q" (ccall "p16_inv_q_table" []);
    clet CT_I32 "e_max" (csub (ccast CT_I32 (cv "r_max")) (cv "PTLF_BIAS16"));
    clet CT_I32 "q_max" (ccall "p16_q" [cv "e_max"]);
    clet CT_I32 "sum"   (ci 0);
    CS_For (clet CT_Size "i" (ci 0)) (clt (cv "i") (cv "n")) (CS_Expr (cpreinc (cv "i"))) [
      clet CT_U16 "c" (cidx (cv "v") (cv "i"));
      clet CT_U16 "r" (ccast CT_U16 (cand (cv "c") (cv "PTLF_CODE_MAX16")));
      cif (ceq (cv "r") (ci 0)) [CS_Continue];
      clet CT_I32 "e" (csub (ccast CT_I32 (cv "r")) (cv "PTLF_BIAS16"));
      clet CT_I32 "q" (ccall "p16_q" [cv "e"]);
      clet CT_I32 "d" (csub (cv "q_max") (cv "q"));
      cif (cge (cv "d") (cv "PTLF_ADD_CUTOFF")) [CS_Continue];
      clet CT_I32 "k" (csub (cv "e") (cmul (cv "q") (cv "PTLF_RUNGS16")));
      clet CT_I32 "val" (cmul (cidx (cv "mant") (cv "k")) (cidx (cv "inv_q") (cv "d")));
      CS_Assign (cv "sum") CA_Add (ctern (cand (cv "c") (cv "PTLF_SIGN16")) (cneg (cv "val")) (cv "val"))
    ];
    cif (ceq (cv "sum") (ci 0)) [cret (ci 0)];
    clet CT_Int "neg" (clt (cv "sum") (ci 0));
    clet CT_I32 "s" (ctern (cv "neg") (cneg (cv "sum")) (cv "sum"));
    cif (clt (cv "s") (ci 16384)) [cret (ccall "p16_sum_kahan" [cv "v"; cv "n"])];
    cret (ccall "p16_encode_mant" [cv "neg"; cv "q_max"; cv "s"])
  ];

  CD_StaticInlineFn CT_U16 "p16_sum_n" [(CT_Ptr true CT_U16, "v"); (CT_Size, "n")] [
    cif (cle (cv "n") (ci 256)) [cret (ccall "p16_sum_block256" [cv "v"; cv "n"])];
    CS_DeclArr false false CT_U16 "partials" [256%nat] None;
    clet CT_Size "np" (ci 0);
    CS_For (clet CT_Size "off" (ci 0))
           (cland (clt (cv "off") (cv "n")) (clt (cv "np") (ci 256)))
           (CS_Assign (cv "off") CA_Add (ci 256)) [
      clet CT_Size "len" (ctern (clt (csub (cv "n") (cv "off")) (ci 256)) (csub (cv "n") (cv "off")) (ci 256));
      cset (cidx (cv "partials") (CE_Post true (cv "np")))
           (ccall "p16_sum_block256" [cadd (cv "v") (cv "off"); cv "len"])
    ];
    cret (ccall "p16_sum_block256" [cv "partials"; cv "np"])
  ];

  CD_StaticInlineFn CT_U16 "p16_sum32" [(CT_Ptr true CT_U16, "v")] [
    cret (ccall "p16_sum_n" [cv "v"; ci 32])
  ];

  CD_StaticInlineFn CT_U16 "p16_mul" [(CT_U16, "c1"); (CT_U16, "c2")] body_p16_mul;
  CD_StaticInlineFn CT_U16 "p16_div" [(CT_U16, "c1"); (CT_U16, "c2")] body_p16_div;

  CD_StaticInlineFn CT_U16 "p16_shift_rung" [(CT_I32, "dq"); (CT_U16, "c")] [
    clet CT_U16 "r" (ccall "p16_code_r" [cv "c"]);
    cif (ceq (cv "r") (ci 0)) [cret (ci 0)];
    clet CT_I32 "r2" (cadd (ccast CT_I32 (cv "r")) (cmul (cv "dq") (cv "PTLF_RUNGS16")));
    clet CT_U16 "rc" (ccast CT_U16 (ctern (clt (cv "r2") (ci 1))
                                           (ci 1)
                                           (ctern (cgt (cv "r2") (cv "PTLF_CODE_MAX16"))
                                                  (cv "PTLF_CODE_MAX16")
                                                  (cv "r2"))));
    cret (ctern (ccall "p16_code_neg" [cv "c"])
                (ccast CT_U16 (cor (cv "PTLF_SIGN16") (cv "rc")))
                (cv "rc"))
  ];

  CD_StaticInlineFn CT_U16 "p16_sqrt" [(CT_U16, "c")] [
    clet CT_U16 "r" (ccall "p16_code_r" [cv "c"]);
    cif (clor (ceq (cv "r") (ci 0)) (ccall "p16_code_neg" [cv "c"])) [cret (ci 0)];
    clet CT_I32 "e" (csub (ccast CT_I32 (cv "r")) (cv "PTLF_BIAS16"));
    clet CT_I32 "q_fl" (ctern (cge (cv "e") (ci 0)) (cdiv (cv "e") (ci 2)) (cdiv (csub (cv "e") (ci 1)) (ci 2)));
    clet CT_I32 "rp" (cadd (cv "PTLF_BIAS16") (cv "q_fl"));
    cret (ccast CT_U16 (ctern (clt (cv "rp") (ci 1))
                              (ci 1)
                              (ctern (cgt (cv "rp") (cv "PTLF_CODE_MAX16"))
                                     (cv "PTLF_CODE_MAX16")
                                     (cv "rp"))))
  ];

  CD_StaticInlineFn CT_U16 "p16_rsqrt" [(CT_U16, "c")] [
    clet CT_U16 "r" (ccall "p16_code_r" [cv "c"]);
    cif (clor (ceq (cv "r") (ci 0)) (ccall "p16_code_neg" [cv "c"])) [cret (ci 0)];
    clet CT_I32 "e" (csub (ccast CT_I32 (cv "r")) (cv "PTLF_BIAS16"));
    clet CT_I32 "q_fl" (ctern (cge (cv "e") (ci 0)) (cdiv (cv "e") (ci 2)) (cdiv (csub (cv "e") (ci 1)) (ci 2)));
    clet CT_I32 "rp" (csub (cv "PTLF_BIAS16") (cv "q_fl"));
    cret (ccast CT_U16 (ctern (clt (cv "rp") (ci 1))
                              (ci 1)
                              (ctern (cgt (cv "rp") (cv "PTLF_CODE_MAX16"))
                                     (cv "PTLF_CODE_MAX16")
                                     (cv "rp"))))
  ];

  CD_StaticInlineFn CT_U16 "p16_exp" [(CT_U16, "c")] [
    clet CT_U16 "r" (ccall "p16_code_r" [cv "c"]);
    cif (ceq (cv "r") (ci 0)) [cret (cv "PTLF_ONE16")];
    clet CT_U16 "t" (ccall "p16_mul" [cv "c"; cv "PTLF_INV_LN_T16"]);
    clet CT_U16 "rt" (ccall "p16_code_r" [cv "t"]);
    cif (ceq (cv "rt") (ci 0)) [cret (cv "PTLF_ONE16")];
    clet CT_Int "neg" (ccall "p16_code_neg" [cv "t"]);
    clet CT_I32 "et" (csub (ccast CT_I32 (cv "rt")) (cv "PTLF_BIAS16"));
    clet CT_I32 "qt" (ccall "p16_q" [cv "et"]);
    clet CT_I32 "kt" (ccall "p16_k" [cv "et"]);
    cif (cge (cv "qt") (ci 7)) [cret (ctern (cv "neg") (ci 1) (cv "PTLF_CODE_MAX16"))];
    cif (clt (cv "qt") (ci (-13))) [cret (cv "PTLF_ONE16")];
    clet (CT_Ptr true CT_I32) "mant" (ccall "p16_mant_table" []);
    clet CT_I32 "mval" (cidx (cv "mant") (cv "kt"));
    cifelse (cge (cv "qt") (ci 0))
      [CS_For (clet CT_I32 "i" (ci 0)) (clt (cv "i") (cv "qt")) (CS_Expr (cpreinc (cv "i"))) [
         cset (cv "mval") (cshr (cmul (cv "mval") (ci 3767)) (ci 11))
       ]]
      [cset (cv "mval") (cshr (cmul (cv "mval") (cidx (ccall "p16_inv_q_table" []) (cneg (cv "qt")))) (ci 11))];
    clet CT_I32 "de" (cshr (cadd (cv "mval") (ci 4)) (ci 3));
    clet CT_I32 "rp" (ctern (cv "neg") (csub (cv "PTLF_BIAS16") (cv "de")) (cadd (cv "PTLF_BIAS16") (cv "de")));
    cret (ccast CT_U16 (ctern (clt (cv "rp") (ci 1))
                              (ci 1)
                              (ctern (cgt (cv "rp") (cv "PTLF_CODE_MAX16"))
                                     (cv "PTLF_CODE_MAX16")
                                     (cv "rp"))))
  ];

  CD_StaticInlineFn CT_U16 "p16_sigmoid" [(CT_U16, "c")] [
    cret (ccall "p16_div" [cv "PTLF_ONE16"; ccall "p16_add" [cv "PTLF_ONE16"; ccall "p16_exp" [ccall "p16_neg" [cv "c"]]]])
  ];

  CD_StaticInlineFn CT_U16 "p16_silu" [(CT_U16, "c")] [
    cret (ccall "p16_mul" [cv "c"; ccall "p16_sigmoid" [cv "c"]])
  ];

  CD_StaticInlineFn CT_U16 "p16_of_pos_int" [(CT_I32, "n")] [
    cif (cle (cv "n") (ci 0)) [cret (ci 0)];
    cif (ceq (cv "n") (ci 1)) [cret (cv "PTLF_ONE16")];
    clet CT_I32 "q" (ci 0);
    CS_While (cge (cv "n") (ci 8388608)) [
      cset (cv "n") (cmul (cshr (cv "n") (ci 12)) (ci 2227));
      CS_Expr (cpreinc (cv "q"))
    ];
    CS_While (cge (cv "n") (ci 32768)) [
      cset (cv "n") (cshr (cadd (cmul (cshr (cv "n") (ci 4)) (ci 2227)) (ci 128)) (ci 8));
      CS_Expr (cpreinc (cv "q"))
    ];
    CS_While (cge (cv "n") (ci 4096)) [
      cset (cv "n") (cshr (cadd (cmul (cv "n") (ci 2227)) (ci 2048)) (ci 12));
      CS_Expr (cpreinc (cv "q"))
    ];
    clet CT_I32 "s" (cshl (cv "n") (ci 11));
    CS_While (cge (cv "s") (ci 3767)) [
      cset (cv "s") (cshr (cadd (cmul (cshr (cv "s") (ci 4)) (ci 2227)) (ci 128)) (ci 8));
      CS_Expr (cpreinc (cv "q"))
    ];
    cret (ccall "p16_encode_mant" [ci 0; cv "q"; cshl (cv "s") (ci 11)])
  ];

  CD_Comment "Exact PTLF16 natural log: ln(T^((r - BIAS16)/256)) = (r - BIAS16) / (256 / ln(T)) (ptlf_deltanet.v)";
  CD_Comment "256 / ln(T) = 420.1006 -> PTLF16 code 18922";
  CD_StaticInlineFn CT_U16 "p16_ln" [(CT_U16, "c")] body_p16_ln;

  CD_Comment "Overflow-free pure-PTLF16 softplus (ptlf_deltanet.v: r_softplus_stable)";
  CD_StaticInlineFn CT_U16 "p16_softplus" [(CT_U16, "x")] [
    cif (ceq (ccall "p16_code_r" [cv "x"]) (ci 0)) [
      cret (ccall "p16_ln" [ccall "p16_of_pos_int" [ci 2]])
    ];
    cif (cnot (ccall "p16_code_neg" [cv "x"])) [
      cret (ccall "p16_add" [cv "x"; ccall "p16_ln" [ccall "p16_add" [cv "PTLF_ONE16"; ccall "p16_exp" [ccall "p16_neg" [cv "x"]]]]])
    ];
    cret (ccall "p16_ln" [ccall "p16_add" [cv "PTLF_ONE16"; ccall "p16_exp" [cv "x"]]])
  ];

  CD_StaticInlineFn CT_I32 "had_trib_exp_c" [(CT_Int, "k")] [
    CS_DeclArr true true CT_I32 "t" [6%nat] (Some (map ci [0; 1; 1; 2; 2; 3]));
    cret (cidx (cv "t") (ctern (clt (cv "k") (ci 5)) (cv "k") (ci 5)))
  ];

  CD_StaticInlineFn CT_U16 "had_trib_corr_c" [(CT_Int, "k")] [
    CS_DeclArr true true CT_U16 "t" [6%nat] (Some (map ci [16384; 16605; 16314; 16534; 16243; 16464]));
    cret (cidx (cv "t") (ctern (clt (cv "k") (ci 5)) (cv "k") (ci 5)))
  ];

  CD_StaticInlineFn CT_Void "p16_fwht" [(CT_Int, "k"); (CT_Ptr false CT_U16, "v")] [
    cif (ceq (cv "k") (ci 0)) [cret0];
    clet CT_Size "half" (cshl (ccast CT_Size (ci 1)) (csub (cv "k") (ci 1)));
    CS_Expr (ccall "p16_fwht" [csub (cv "k") (ci 1); cv "v"]);
    CS_Expr (ccall "p16_fwht" [csub (cv "k") (ci 1); cadd (cv "v") (cv "half")]);
    CS_For (clet CT_Size "i" (ci 0)) (clt (cv "i") (cv "half")) (CS_Expr (cpreinc (cv "i"))) [
      clet CT_U16 "a" (cidx (cv "v") (cv "i"));
      clet CT_U16 "b" (cidx (cv "v") (cadd (cv "i") (cv "half")));
      cset (cidx (cv "v") (cv "i")) (ccall "p16_add" [cv "a"; cv "b"]);
      cset (cidx (cv "v") (cadd (cv "i") (cv "half"))) (ccall "p16_sub" [cv "a"; cv "b"])
    ]
  ];

  CD_Comment "Balanced bent +/-1 sign diagonal D (ptlf_hadamard.v: had32_sign_mask)";
  CD_Define "PTLF_HAD32_SIGN_MASK" (cu 2272753800);

  CD_StaticInlineFn CT_Void "p16_pad_rot32"
    [(CT_Ptr false CT_U16, "rot32"); (CT_Ptr true CT_U16, "src"); (CT_Size, "len")] [
    cif (ceq (cv "len") (ci 32)) [
      CS_For (clet CT_Size "i" (ci 0)) (clt (cv "i") (ci 32)) (CS_Expr (cpreinc (cv "i"))) [
        cset (cidx (cv "rot32") (cv "i"))
             (ctern (cand (cshr (cv "PTLF_HAD32_SIGN_MASK") (cv "i")) (cu 1))
                    (ccall "p16_neg" [cidx (cv "src") (cv "i")])
                    (cidx (cv "src") (cv "i")))
      ];
      CS_Expr (ccall "p16_fwht" [ci 5; cv "rot32"]);
      CS_For (clet CT_Size "i" (ci 0)) (clt (cv "i") (ci 32)) (CS_Expr (cpreinc (cv "i"))) [
        cset (cidx (cv "rot32") (cv "i")) (ccall "p16_shift_rung" [ci (-3); cidx (cv "rot32") (cv "i")])
      ];
      cret0
    ];
    cif (ceq (cv "len") (ci 0)) [
      CS_Expr (ccall "memset" [cv "rot32"; ci 0; cmul (ci 32) (CE_Sizeof CT_U16)]);
      cret0
    ];
    clet CT_Size "period" (cmul (ci 2) (cv "len"));
    CS_For (clet CT_Size "i" (ci 0)) (clt (cv "i") (ci 32)) (CS_Expr (cpreinc (cv "i"))) [
      clet CT_Size "m" (cmod (cv "i") (cv "period"));
      clet CT_Size "si" (ctern (clt (cv "m") (cv "len")) (cv "m") (csub (csub (cv "period") (ci 1)) (cv "m")));
      cset (cidx (cv "rot32") (cv "i"))
           (ctern (cand (cshr (cv "PTLF_HAD32_SIGN_MASK") (cv "i")) (cu 1))
                  (ccall "p16_neg" [cidx (cv "src") (cv "si")])
                  (cidx (cv "src") (cv "si")))
    ];
    CS_Expr (ccall "p16_fwht" [ci 5; cv "rot32"]);
    clet CT_U16 "scale" (ccall "p16_sqrt" [ccall "p16_div" [ccall "p16_of_pos_int" [ccast CT_I32 (cv "len")];
                                                             ccall "p16_of_pos_int" [ci 32]]]);
    CS_For (clet CT_Size "i" (ci 0)) (clt (cv "i") (ci 32)) (CS_Expr (cpreinc (cv "i"))) [
      cset (cidx (cv "rot32") (cv "i"))
           (ccall "p16_mul" [ccall "p16_shift_rung" [ci (-3); cidx (cv "rot32") (cv "i")]; cv "scale"])
    ]
  ];

  CD_StaticInlineFn CT_Void "p16_block_rot" [(CT_Ptr false CT_U16, "v"); (CT_Size, "n")] [
    clet CT_Size "off" (ci 0);
    CS_For (clet CT_Int "k" (ci 5)) (cge (cv "k") (ci 0)) (CS_Expr (cpredec (cv "k"))) [
      cif (cand (cshr (cv "n") (cv "k")) (ci 1)) [
        clet CT_Size "len" (cshl (ccast CT_Size (ci 1)) (cv "k"));
        CS_Expr (ccall "p16_fwht" [cv "k"; cadd (cv "v") (cv "off")]);
        clet CT_I32 "fk" (ccall "had_trib_exp_c" [cv "k"]);
        CS_For (clet CT_Size "i" (ci 0)) (clt (cv "i") (cv "len")) (CS_Expr (cpreinc (cv "i"))) [
          cset (cidx (cv "v") (cadd (cv "off") (cv "i")))
               (ccall "p16_shift_rung" [cneg (cv "fk"); cidx (cv "v") (cadd (cv "off") (cv "i"))])
        ];
        CS_Assign (cv "off") CA_Add (cv "len")
      ]
    ]
  ];

  CD_StaticInlineFn ct_elem "m32_quant_elem" [(CT_Int, "B"); (CT_U16, "s_B"); (CT_U16, "c")] [
    clet CT_U16 "r" (ccall "p16_code_r" [cv "c"]);
    cif (clor (ceq (cv "s_B") (ci 0)) (ceq (cv "r") (ci 0))) [
      cret (ccall "m32_make_elem" [ci 0; ci 0])
    ];
    clet CT_I32 "delta" (ctern (cle (cv "s_B") (cv "r")) (ci 0) (ccast CT_I32 (csub (cv "s_B") (cv "r"))));
    clet CT_I32 "stride" (cmul (ci 16) (cshl (ci 1) (csub (ci 7) (cv "B"))));
    clet CT_I32 "lvls" (csub (cshl (ci 1) (cv "B")) (ci 1));
    clet CT_I32 "idx" (ccall "p16_div_rnd" [cv "delta"; cv "stride"]);
    cif (cge (cv "idx") (cv "lvls")) [cret (ccall "m32_make_elem" [ci 0; ci 0])];
    cret (ccall "m32_make_elem" [
      ccast CT_U8 (ccall "p16_code_neg" [cv "c"]);
      ccast CT_U8 (csub (cv "lvls") (cv "idx"))
    ])
  ];

  CD_StaticInlineFn CT_U16 "m32_dequant_elem" [(CT_Int, "B"); (CT_U16, "s_B"); (ct_elem, "q")] [
    cif (clor (ceq (cv "s_B") (ci 0)) (ceq (cfield (cv "q") "mag") (ci 0))) [cret (ci 0)];
    clet CT_I32 "stride" (cmul (ci 16) (cshl (ci 1) (csub (ci 7) (cv "B"))));
    clet CT_I32 "lvls" (csub (cshl (ci 1) (cv "B")) (ci 1));
    clet CT_I32 "j" (ctern (cgt (cfield (cv "q") "mag") (cv "lvls")) (cv "lvls") (cfield (cv "q") "mag"));
    clet CT_I32 "r2" (csub (ccast CT_I32 (cv "s_B")) (cmul (csub (cv "lvls") (cv "j")) (cv "stride")));
    clet CT_U16 "rc" (ccast CT_U16 (ctern (clt (cv "r2") (ci 1))
                                           (ci 1)
                                           (ctern (cgt (cv "r2") (cv "PTLF_CODE_MAX16"))
                                                  (cv "PTLF_CODE_MAX16")
                                                  (cv "r2"))));
    cret (ctern (cfield (cv "q") "neg") (ccast CT_U16 (cor (cv "PTLF_SIGN16") (cv "rc"))) (cv "rc"))
  ];

  CD_StaticInlineFn CT_U16 "m32_mixed_rel_prod"
    [(CT_Int, "Bw"); (CT_Int, "Ba"); (ct_elem, "qw"); (ct_elem, "qa")] [
    clet CT_I32 "nz" (cmul (cgt (cfield (cv "qw") "mag") (ci 0)) (cgt (cfield (cv "qa") "mag") (ci 0)));
    clet CT_I32 "dw" (cmul (csub (csub (cshl (ci 1) (cv "Bw")) (ci 1)) (cfield (cv "qw") "mag"))
                            (cmul (ci 16) (cshl (ci 1) (csub (ci 7) (cv "Bw")))));
    clet CT_I32 "da" (cmul (csub (csub (cshl (ci 1) (cv "Ba")) (ci 1)) (cfield (cv "qa") "mag"))
                            (cmul (ci 16) (cshl (ci 1) (csub (ci 7) (cv "Ba")))));
    clet CT_I32 "r_raw" (csub (cv "PTLF_BIAS16") (cadd (cv "dw") (cv "da")));
    clet CT_U16 "r" (ccast CT_U16 (ctern (cge (cv "r_raw") (ci 1)) (cv "r_raw") (ci 1)));
    clet CT_U16 "sg" (ctern (cxor (cfield (cv "qw") "neg") (cfield (cv "qa") "neg"))
                             (ccast CT_U16 (cor (cv "PTLF_SIGN16") (cv "r")))
                             (cv "r"));
    cret (ccast CT_U16 (cmul (cv "nz") (cv "sg")))
  ];

  CD_StaticInlineFn CT_U16 "p16_parseval_block_dot"
    [(CT_Ptr true CT_U16, "w"); (CT_Ptr true CT_U16, "a"); (CT_Size, "n")] [
    clet CT_U16 "acc" (ci 0);
    clet CT_Size "off" (ci 0);
    CS_For (clet CT_Int "k" (ci 5)) (cge (cv "k") (ci 0)) (CS_Expr (cpredec (cv "k"))) [
      cif (cand (cshr (cv "n") (cv "k")) (ci 1)) [
        clet CT_Size "len" (cshl (ccast CT_Size (ci 1)) (cv "k"));
        CS_DeclArr false false CT_U16 "prods" [32%nat] None;
        CS_For (clet CT_Size "i" (ci 0)) (clt (cv "i") (cv "len")) (CS_Expr (cpreinc (cv "i"))) [
          cset (cidx (cv "prods") (cv "i"))
               (ccall "p16_mul" [cidx (cv "w") (cadd (cv "off") (cv "i")); cidx (cv "a") (cadd (cv "off") (cv "i"))])
        ];
        clet CT_U16 "d" (ccall "p16_sum_n" [cv "prods"; cv "len"]);
        cset (cv "acc") (ccall "p16_add" [cv "acc"; ccall "p16_mul" [ccall "had_trib_corr_c" [cv "k"]; cv "d"]]);
        CS_Assign (cv "off") CA_Add (cv "len")
      ]
    ];
    cret (cv "acc")
  ];

  CD_StaticInlineFn CT_U16 "m32_mixed_block_dot_corr"
    [(CT_Int, "Bw"); (CT_Int, "Ba"); (CT_Ptr true ct_blk, "wb"); (CT_Ptr true ct_blk, "ab");
     (CT_Ptr true CT_U16, "wc"); (CT_Ptr true CT_U16, "ac")] [
    clet CT_Size "n" (carrow (cv "wb") "len");
    clet CT_Size "off" (ci 0);
    clet CT_U16 "rel" (ci 0);
    CS_For (clet CT_Int "k" (ci 5)) (cge (cv "k") (ci 0)) (CS_Expr (cpredec (cv "k"))) [
      cif (cand (cshr (cv "n") (cv "k")) (ci 1)) [
        clet CT_Size "len" (cshl (ccast CT_Size (ci 1)) (cv "k"));
        clet CT_U16 "s" (ci 0);
        CS_For (clet CT_Size "i" (ci 0)) (clt (cv "i") (cv "len")) (CS_Expr (cpreinc (cv "i"))) [
          cset (cv "s") (ccall "p16_add" [
            cv "s";
            ccall "m32_mixed_rel_prod" [
              cv "Bw"; cv "Ba";
              ccall "m32_unpack_u8" [cidx (carrow (cv "wb") "qs") (cadd (cv "off") (cv "i"))];
              ccall "m32_unpack_u8" [cidx (carrow (cv "ab") "qs") (cadd (cv "off") (cv "i"))]
            ]
          ])
        ];
        cset (cv "rel") (ccall "p16_add" [cv "rel"; ccall "p16_mul" [ccall "had_trib_corr_c" [cv "k"]; cv "s"]]);
        CS_Assign (cv "off") CA_Add (cv "len")
      ]
    ];
    clet CT_U16 "prim" (ccall "p16_mul" [ccall "p16_mul" [carrow (cv "wb") "scale"; carrow (cv "ab") "scale"]; cv "rel"]);
    CS_DeclArr false false CT_U16 "wr" [32%nat] None;
    CS_DeclArr false false CT_U16 "ar" [32%nat] None;
    CS_For (clet CT_Size "i" (ci 0)) (clt (cv "i") (cv "n")) (CS_Expr (cpreinc (cv "i"))) [
      cset (cidx (cv "wr") (cv "i"))
           (ccall "m32_dequant_elem" [cv "Bw"; carrow (cv "wb") "scale"; ccall "m32_unpack_u8" [cidx (carrow (cv "wb") "qs") (cv "i")]]);
      cset (cidx (cv "ar") (cv "i"))
           (ccall "m32_dequant_elem" [cv "Ba"; carrow (cv "ab") "scale"; ccall "m32_unpack_u8" [cidx (carrow (cv "ab") "qs") (cv "i")]])
    ];
    clet CT_U16 "corr" (ccall "p16_add" [
      ccall "p16_parseval_block_dot" [cv "wr"; cv "ac"; cv "n"];
      ccall "p16_add" [
        ccall "p16_parseval_block_dot" [cv "wc"; cv "ar"; cv "n"];
        ccall "p16_parseval_block_dot" [cv "wc"; cv "ac"; cv "n"]
      ]
    ]);
    cret (ccall "p16_add" [cv "prim"; cv "corr"])
  ];

  CD_StaticInlineFn CT_U16 "m32_mixed_block4_dot_corr"
    [(CT_Int, "Bw"); (CT_Int, "Ba"); (CT_Ptr true ct_blk4, "wb"); (CT_Ptr true ct_blk, "ab");
     (CT_Ptr true CT_U16, "wc"); (CT_Ptr true CT_U16, "ac")] [
    clet CT_Size "n" (carrow (cv "wb") "len");
    clet CT_Size "off" (ci 0);
    clet CT_U16 "rel" (ci 0);
    CS_For (clet CT_Int "k" (ci 5)) (cge (cv "k") (ci 0)) (CS_Expr (cpredec (cv "k"))) [
      cif (cand (cshr (cv "n") (cv "k")) (ci 1)) [
        clet CT_Size "len" (cshl (ccast CT_Size (ci 1)) (cv "k"));
        clet CT_U16 "s" (ci 0);
        CS_For (clet CT_Size "i" (ci 0)) (clt (cv "i") (cv "len")) (CS_Expr (cpreinc (cv "i"))) [
          cset (cv "s") (ccall "p16_add" [
            cv "s";
            ccall "m32_mixed_rel_prod" [
              cv "Bw"; cv "Ba";
              ccall "m32_get_u4" [carrow (cv "wb") "qs"; cadd (cv "off") (cv "i")];
              ccall "m32_unpack_u8" [cidx (carrow (cv "ab") "qs") (cadd (cv "off") (cv "i"))]
            ]
          ])
        ];
        cset (cv "rel") (ccall "p16_add" [cv "rel"; ccall "p16_mul" [ccall "had_trib_corr_c" [cv "k"]; cv "s"]]);
        CS_Assign (cv "off") CA_Add (cv "len")
      ]
    ];
    clet CT_U16 "prim" (ccall "p16_mul" [ccall "p16_mul" [carrow (cv "wb") "scale"; carrow (cv "ab") "scale"]; cv "rel"]);
    CS_DeclArr false false CT_U16 "wr" [32%nat] None;
    CS_DeclArr false false CT_U16 "ar" [32%nat] None;
    CS_For (clet CT_Size "i" (ci 0)) (clt (cv "i") (cv "n")) (CS_Expr (cpreinc (cv "i"))) [
      cset (cidx (cv "wr") (cv "i"))
           (ccall "m32_dequant_elem" [cv "Bw"; carrow (cv "wb") "scale"; ccall "m32_get_u4" [carrow (cv "wb") "qs"; cv "i"]]);
      cset (cidx (cv "ar") (cv "i"))
           (ccall "m32_dequant_elem" [cv "Ba"; carrow (cv "ab") "scale"; ccall "m32_unpack_u8" [cidx (carrow (cv "ab") "qs") (cv "i")]])
    ];
    clet CT_U16 "corr" (ccall "p16_add" [
      ccall "p16_parseval_block_dot" [cv "wr"; cv "ac"; cv "n"];
      ccall "p16_add" [
        ccall "p16_parseval_block_dot" [cv "wc"; cv "ar"; cv "n"];
        ccall "p16_parseval_block_dot" [cv "wc"; cv "ac"; cv "n"]
      ]
    ]);
    cret (ccall "p16_add" [cv "prim"; cv "corr"])
  ];

  CD_StaticInlineFn CT_Void "vk_rmsnorm"
    [(CT_Ptr false CT_U16, "dst"); (CT_U16, "eps"); (CT_Ptr true CT_U16, "gamma");
     (CT_Ptr true CT_U16, "x"); (CT_Size, "n")] [
    clet CT_U16 "s" (ci 0);
    CS_For (clet CT_Size "i" (ci 0)) (clt (cv "i") (cv "n")) (CS_Expr (cpreinc (cv "i"))) [
      cset (cv "s") (ccall "p16_add" [cv "s"; ccall "p16_mul" [cidx (cv "x") (cv "i"); cidx (cv "x") (cv "i")]])
    ];
    clet CT_U16 "irms" (ccall "p16_rsqrt" [ccall "p16_add" [
      ctern (cv "n") (ccall "p16_div" [cv "s"; ccall "p16_of_pos_int" [ccast CT_I32 (cv "n")]]) (ci 0);
      cv "eps"
    ]]);
    CS_For (clet CT_Size "i" (ci 0)) (clt (cv "i") (cv "n")) (CS_Expr (cpreinc (cv "i"))) [
      cset (cidx (cv "dst") (cv "i"))
           (ccall "p16_mul" [cidx (cv "gamma") (cv "i"); ccall "p16_mul" [cidx (cv "x") (cv "i"); cv "irms"]])
    ]
  ];

  CD_StaticInlineFn CT_Void "vk_layernorm"
    [(CT_Ptr false CT_U16, "dst"); (CT_U16, "eps"); (CT_Ptr true CT_U16, "gamma");
     (CT_Ptr true CT_U16, "beta"); (CT_Ptr true CT_U16, "x"); (CT_Size, "n")] [
    clet CT_U16 "s" (ci 0);
    CS_For (clet CT_Size "i" (ci 0)) (clt (cv "i") (cv "n")) (CS_Expr (cpreinc (cv "i"))) [
      cset (cv "s") (ccall "p16_add" [cv "s"; cidx (cv "x") (cv "i")])
    ];
    clet CT_U16 "mu" (ctern (cv "n") (ccall "p16_div" [cv "s"; ccall "p16_of_pos_int" [ccast CT_I32 (cv "n")]]) (ci 0));
    clet CT_U16 "vs" (ci 0);
    CS_For (clet CT_Size "i" (ci 0)) (clt (cv "i") (cv "n")) (CS_Expr (cpreinc (cv "i"))) [
      clet CT_U16 "xc" (ccall "p16_sub" [cidx (cv "x") (cv "i"); cv "mu"]);
      cset (cv "vs") (ccall "p16_add" [cv "vs"; ccall "p16_mul" [cv "xc"; cv "xc"]])
    ];
    clet CT_U16 "istd" (ccall "p16_rsqrt" [ccall "p16_add" [
      ctern (cv "n") (ccall "p16_div" [cv "vs"; ccall "p16_of_pos_int" [ccast CT_I32 (cv "n")]]) (ci 0);
      cv "eps"
    ]]);
    CS_For (clet CT_Size "i" (ci 0)) (clt (cv "i") (cv "n")) (CS_Expr (cpreinc (cv "i"))) [
      cset (cidx (cv "dst") (cv "i"))
           (ccall "p16_add" [cidx (cv "beta") (cv "i");
                             ccall "p16_mul" [cidx (cv "gamma") (cv "i");
                                              ccall "p16_mul" [ccall "p16_sub" [cidx (cv "x") (cv "i"); cv "mu"]; cv "istd"]]])
    ]
  ];

  CD_StaticInlineFn CT_Int "p16_le_signed" [(CT_U16, "a"); (CT_U16, "b")] [
    clet CT_U16 "ra" (ccall "p16_code_r" [cv "a"]);
    clet CT_U16 "rb" (ccall "p16_code_r" [cv "b"]);
    cif (ceq (cv "ra") (ci 0)) [cret (clor (cnot (ccall "p16_code_neg" [cv "b"])) (ceq (cv "rb") (ci 0)))];
    cif (ceq (cv "rb") (ci 0)) [cret (ccall "p16_code_neg" [cv "a"])];
    clet CT_Int "na" (ccall "p16_code_neg" [cv "a"]);
    clet CT_Int "nb" (ccall "p16_code_neg" [cv "b"]);
    cif (cne (cv "na") (cv "nb")) [cret (cv "na")];
    cret (ctern (cv "na") (cle (cv "rb") (cv "ra")) (cle (cv "ra") (cv "rb")))
  ];

  CD_StaticInlineFn CT_Void "vk_softmax"
    [(CT_Ptr false CT_U16, "dst"); (CT_Ptr true CT_U16, "x"); (CT_Size, "n")] [
    cif (ceq (cv "n") (ci 0)) [cret0];
    clet CT_U16 "m" (cidx (cv "x") (ci 0));
    CS_For (clet CT_Size "i" (ci 1)) (clt (cv "i") (cv "n")) (CS_Expr (cpreinc (cv "i"))) [
      cif (ccall "p16_le_signed" [cv "m"; cidx (cv "x") (cv "i")]) [cset (cv "m") (cidx (cv "x") (cv "i"))]
    ];
    clet CT_U16 "s" (ci 0);
    CS_For (clet CT_Size "i" (ci 0)) (clt (cv "i") (cv "n")) (CS_Expr (cpreinc (cv "i"))) [
      cset (cidx (cv "dst") (cv "i")) (ccall "p16_exp" [ccall "p16_sub" [cidx (cv "x") (cv "i"); cv "m"]]);
      cset (cv "s") (ccall "p16_add" [cv "s"; cidx (cv "dst") (cv "i")])
    ];
    CS_For (clet CT_Size "i" (ci 0)) (clt (cv "i") (cv "n")) (CS_Expr (cpreinc (cv "i"))) [
      cset (cidx (cv "dst") (cv "i")) (ccall "p16_div" [cidx (cv "dst") (cv "i"); cv "s"])
    ]
  ];

  CD_StaticInlineFn CT_Void "vk_rope"
    [(CT_Ptr false CT_U16, "dst"); (CT_Ptr true CT_U16, "angles");
     (CT_Ptr true CT_U16, "x"); (CT_Size, "n")] [
    CS_For (clet CT_Size "i" (ci 0))
           (clt (cadd (cv "i") (ci 1)) (cv "n"))
           (CS_Assign (cv "i") CA_Add (ci 2)) [
      clet CT_U16 "c"  (cidx (cv "angles") (cv "i"));
      clet CT_U16 "s"  (cidx (cv "angles") (cadd (cv "i") (ci 1)));
      clet CT_U16 "x0" (cidx (cv "x") (cv "i"));
      clet CT_U16 "x1" (cidx (cv "x") (cadd (cv "i") (ci 1)));
      cset (cidx (cv "dst") (cv "i"))
           (ccall "p16_sub" [ccall "p16_mul" [cv "x0"; cv "c"]; ccall "p16_mul" [cv "x1"; cv "s"]]);
      cset (cidx (cv "dst") (cadd (cv "i") (ci 1)))
           (ccall "p16_add" [ccall "p16_mul" [cv "x0"; cv "s"]; ccall "p16_mul" [cv "x1"; cv "c"]])
    ];
    cif (cand (cv "n") (ci 1)) [
      cset (cidx (cv "dst") (csub (cv "n") (ci 1))) (cidx (cv "x") (csub (cv "n") (ci 1)))
    ]
  ];

  CD_Comment "LLaMA graph m7 & attention/FFN primitives (aligned to ptlf_graph_ffn.v / ptlf_graph_attn.v)";
  CD_TypedefStruct "ptlf_m7_1blk_t" [
    CF_Field ct_blk "blk" None;
    CF_Field CT_U16 "corr_rot" (Some 32%nat)
  ];
  CD_TypedefStruct "ptlf_kv_entry_1blk_t" [
    CF_Field ct_m7 "k" None;
    CF_Field ct_m7 "v" None
  ];

  CD_StaticInlineFn CT_U16 "p16_swiglu" [(CT_U16, "gate"); (CT_U16, "up")] [
    cret (ccall "p16_mul" [ccall "p16_silu" [cv "gate"]; cv "up"])
  ];

  CD_StaticInlineFn CT_U16 "p16_inv_sqrt_dim" [(CT_I32, "d")] [
    cret (ccall "p16_rsqrt" [ccall "p16_of_pos_int" [cv "d"]])
  ];

  CD_StaticInlineFn CT_U16 "p16_max_r_vec" [(CT_Ptr true CT_U16, "v"); (CT_Size, "n")] [
    clet CT_U16 "mx" (ci 0);
    CS_For (clet CT_Size "i" (ci 0)) (clt (cv "i") (cv "n")) (CS_Expr (cpreinc (cv "i"))) [
      clet CT_U16 "r" (ccall "p16_code_r" [cidx (cv "v") (cv "i")]);
      cif (cgt (cv "r") (cv "mx")) [cset (cv "mx") (cv "r")]
    ];
    cret (cv "mx")
  ];

  CD_StaticInlineFn CT_Void "m7_of_rot_1blk"
    [(CT_Ptr false ct_m7, "out"); (CT_Ptr true CT_U16, "rot"); (CT_Size, "n")] [
    CS_DeclArr false false CT_U16 "rhat" [32%nat] None;
    CS_DeclArr false false CT_U16 "res"  [32%nat] None;
    cset (cfield (carrow (cv "out") "blk") "len") (ccast CT_U8 (cv "n"));
    cset (cfield (carrow (cv "out") "blk") "scale") (ccall "p16_max_r_vec" [cv "rot"; cv "n"]);
    CS_For (clet CT_Size "i" (ci 0)) (clt (cv "i") (cv "n")) (CS_Expr (cpreinc (cv "i"))) [
      clet ct_elem "q" (ccall "m32_quant_elem" [ci 7; cfield (carrow (cv "out") "blk") "scale"; cidx (cv "rot") (cv "i")]);
      cset (cidx (cfield (carrow (cv "out") "blk") "qs") (cv "i")) (ccall "m32_pack_u8" [cv "q"]);
      cset (cidx (cv "rhat") (cv "i")) (ccall "m32_dequant_elem" [ci 7; cfield (carrow (cv "out") "blk") "scale"; cv "q"]);
      cset (cidx (cv "res") (cv "i")) (ccall "p16_sub" [cidx (cv "rot") (cv "i"); cidx (cv "rhat") (cv "i")])
    ];
    clet CT_U16 "cs" (ccall "p16_max_r_vec" [cv "res"; cv "n"]);
    CS_For (clet CT_Size "i" (ci 0)) (clt (cv "i") (cv "n")) (CS_Expr (cpreinc (cv "i"))) [
      cset (cidx (carrow (cv "out") "corr_rot") (cv "i"))
           (ccall "m32_dequant_elem" [cv "PTLF_CORR_BPW"; cv "cs";
                                      ccall "m32_quant_elem" [cv "PTLF_CORR_BPW"; cv "cs"; cidx (cv "res") (cv "i")]])
    ]
  ];

  CD_StaticInlineFn CT_Void "m7_pack_1blk"
    [(CT_Ptr false ct_m7, "out"); (CT_Ptr true CT_U16, "v"); (CT_Size, "n")] [
    CS_DeclArr false false CT_U16 "rot" [32%nat] None;
    CS_For (clet CT_Size "i" (ci 0)) (clt (cv "i") (cv "n")) (CS_Expr (cpreinc (cv "i"))) [
      cset (cidx (cv "rot") (cv "i")) (cidx (cv "v") (cv "i"))
    ];
    CS_Expr (ccall "p16_block_rot" [cv "rot"; cv "n"]);
    CS_Expr (ccall "m7_of_rot_1blk" [cv "out"; cv "rot"; cv "n"])
  ];

  CD_StaticInlineFn CT_Void "m7_rot_coeffs_1blk"
    [(CT_Ptr false CT_U16, "dst"); (CT_Ptr true ct_m7, "x")] [
    CS_For (clet CT_Size "i" (ci 0))
           (clt (cv "i") (cfield (carrow (cv "x") "blk") "len"))
           (CS_Expr (cpreinc (cv "i"))) [
      cset (cidx (cv "dst") (cv "i"))
           (ccall "p16_add" [
             ccall "m32_dequant_elem" [
               ci 7;
               cfield (carrow (cv "x") "blk") "scale";
               ccall "m32_unpack_u8" [cidx (cfield (carrow (cv "x") "blk") "qs") (cv "i")]
             ];
             cidx (carrow (cv "x") "corr_rot") (cv "i")
           ])
    ]
  ];

  CD_StaticInlineFn CT_Void "m7_add_1blk"
    [(CT_Ptr false ct_m7, "dst"); (CT_Ptr true ct_m7, "x"); (CT_Ptr true ct_m7, "y")] [
    CS_DeclArr false false CT_U16 "rx" [32%nat] None;
    CS_DeclArr false false CT_U16 "ry" [32%nat] None;
    CS_DeclArr false false CT_U16 "rs" [32%nat] None;
    CS_Expr (ccall "m7_rot_coeffs_1blk" [cv "rx"; cv "x"]);
    CS_Expr (ccall "m7_rot_coeffs_1blk" [cv "ry"; cv "y"]);
    CS_For (clet CT_Size "i" (ci 0))
           (clt (cv "i") (cfield (carrow (cv "x") "blk") "len"))
           (CS_Expr (cpreinc (cv "i"))) [
      cset (cidx (cv "rs") (cv "i")) (ccall "p16_add" [cidx (cv "rx") (cv "i"); cidx (cv "ry") (cv "i")])
    ];
    CS_Expr (ccall "m7_of_rot_1blk" [cv "dst"; cv "rs"; cfield (carrow (cv "x") "blk") "len"])
  ];

  CD_StaticInlineFn CT_U16 "m7_dot_1blk"
    [(CT_Ptr true ct_m7, "x"); (CT_Ptr true ct_m7, "y")] [
    CS_DeclArr false false CT_U16 "rx" [32%nat] None;
    CS_DeclArr false false CT_U16 "ry" [32%nat] None;
    CS_Expr (ccall "m7_rot_coeffs_1blk" [cv "rx"; cv "x"]);
    CS_Expr (ccall "m7_rot_coeffs_1blk" [cv "ry"; cv "y"]);
    cret (ccall "p16_parseval_block_dot" [cv "rx"; cv "ry"; cfield (carrow (cv "x") "blk") "len"])
  ];

  CD_StaticInlineFn CT_U16 "m7_rms_scale_1blk"
    [(CT_U16, "eps"); (CT_Ptr true ct_m7, "x")] [
    cret (ccall "p16_rsqrt" [ccall "p16_add" [
      ccall "p16_div" [ccall "m7_dot_1blk" [cv "x"; cv "x"];
                       ccall "p16_of_pos_int" [ccast CT_I32 (cfield (carrow (cv "x") "blk") "len")]];
      cv "eps"
    ]])
  ];

  CD_StaticInlineFn CT_Void "m7_wsum_1blk"
    [(CT_Ptr false ct_m7, "dst"); (CT_Ptr true CT_U16, "ps");
     (CT_Ptr true ct_kv, "cache"); (CT_Size, "n_tok")] [
    cif (ceq (cv "n_tok") (ci 0)) [
      CS_Expr (ccall "m7_pack_1blk" [cv "dst"; cv "ps"; ci 0]);
      cret0
    ];
    clet CT_Size "d" (cfield (cfield (cfield (cidx (cv "cache") (ci 0)) "v") "blk") "len");
    CS_DeclArr false false CT_U16 "acc" [32%nat] None;
    CS_DeclArr false false CT_U16 "rv"  [32%nat] None;
    CS_Expr (ccall "m7_rot_coeffs_1blk" [cv "rv"; caddr (cfield (cidx (cv "cache") (ci 0)) "v")]);
    CS_For (clet CT_Size "i" (ci 0)) (clt (cv "i") (cv "d")) (CS_Expr (cpreinc (cv "i"))) [
      cset (cidx (cv "acc") (cv "i")) (ccall "p16_mul" [cidx (cv "ps") (ci 0); cidx (cv "rv") (cv "i")])
    ];
    CS_For (clet CT_Size "t" (ci 1)) (clt (cv "t") (cv "n_tok")) (CS_Expr (cpreinc (cv "t"))) [
      CS_Expr (ccall "m7_rot_coeffs_1blk" [cv "rv"; caddr (cfield (cidx (cv "cache") (cv "t")) "v")]);
      CS_For (clet CT_Size "i" (ci 0)) (clt (cv "i") (cv "d")) (CS_Expr (cpreinc (cv "i"))) [
        cset (cidx (cv "acc") (cv "i"))
             (ccall "p16_add" [cidx (cv "acc") (cv "i"); ccall "p16_mul" [cidx (cv "ps") (cv "t"); cidx (cv "rv") (cv "i")]])
      ]
    ];
    CS_Expr (ccall "m7_of_rot_1blk" [cv "dst"; cv "acc"; cv "d"])
  ];

  CD_Comment "Custom PTLF16-on-disk -> m7 / mB loader policy (aligned to ptlf_loader.v)";
  CD_TypedefEnum "ptlf_role_t" [
    ("PTLF_ROLE_NORM_1D",   Some 0);
    ("PTLF_ROLE_TENSOR_3D", Some 1);
    ("PTLF_ROLE_ALTUP",     Some 2);
    ("PTLF_ROLE_MOE",       Some 3);
    ("PTLF_ROLE_EMBED",     Some 4);
    ("PTLF_ROLE_LMHEAD",    Some 5);
    ("PTLF_ROLE_LORA",      Some 6);
    ("PTLF_ROLE_LINEAR_2D", Some 7)
  ];

  CD_StaticInlineFn CT_Int "ptlf_select_bpw"
    [(CT_Int, "B_user"); (CT_Int, "rank"); (ct_role, "role")] [
    cif (clor (cne (cv "rank") (ci 2)) (cne (cv "role") (cv "PTLF_ROLE_LINEAR_2D"))) [cret (ci 7)];
    cret (ctern (clt (cv "B_user") (ci 2)) (ci 2) (ctern (cgt (cv "B_user") (ci 7)) (ci 7) (cv "B_user")))
  ]
].

(* --------------------------------------------------------------------- *)
(* 5. Purity and semantic proofs over ptlf_lemmas_ast                    *)
(* --------------------------------------------------------------------- *)

Theorem ptlf_lemmas_pure_int : decls_pure_int ptlf_lemmas_ast = true.
Proof. vm_compute; reflexivity. Qed.

Definition lemmas_const_env : cenv := fun s =>
  if String.eqb s "PTLF_RUNGS16" then RUNGS16
  else if String.eqb s "PTLF_BIAS16" then BIAS16
  else if String.eqb s "PTLF_SIGN16" then SIGN16
  else if String.eqb s "PTLF_CODE_MAX16" then CODE_MAX16
  else if String.eqb s "PTLF_ONE16" then ONE16
  else if String.eqb s "PTLF_CORR_BPW" then CORR_BPW
  else if String.eqb s "PTLF_ADD_CUTOFF" then ADD_CUTOFF
  else if String.eqb s "PTLF_INV_LN_T16" then INV_LN_T16
  else if String.eqb s "PTLF_LOG_ADD_CUTOFF" then 2848
  else 0.

Definition fenv_empty : cfun_env := fun _ _ => 0.

Definition lemmas_fenv_base : cfun_env := fun fn args =>
  if String.eqb fn "p16_code_r" then
    match args with
    | [c] => ceval_fn 10 fenv_empty CT_U16 body_p16_code_r (env_upd lemmas_const_env "c" c)
    | _ => 0
    end
  else if String.eqb fn "p16_code_neg" then
    match args with
    | [c] => ceval_fn 10 fenv_empty CT_Int body_p16_code_neg (env_upd lemmas_const_env "c" c)
    | _ => 0
    end
  else 0.

Definition lemmas_fenv_with_pos (f_pos : Z -> Z) : cfun_env := fun fn args =>
  if String.eqb fn "p16_code_r" then lemmas_fenv_base fn args
  else if String.eqb fn "p16_code_neg" then lemmas_fenv_base fn args
  else if String.eqb fn "p16_neg" then
    match args with
    | [c] => ceval_fn 10 lemmas_fenv_base CT_U16 body_p16_neg (env_upd lemmas_const_env "c" c)
    | _ => 0
    end
  else if String.eqb fn "p16_div" then
    match args with
    | [c1; c2] => ceval_fn 20 lemmas_fenv_base CT_U16 body_p16_div
                    (env_upd (env_upd lemmas_const_env "c1" c1) "c2" c2)
    | _ => 0
    end
  else if String.eqb fn "p16_of_pos_int" then
    match args with
    | [n] => f_pos n
    | _ => 0
    end
  else 0.

Local Lemma eval_cast_u16_small : forall x,
  0 <= x < 65536 -> eval_cast_z CT_U16 x = x.
Proof.
  intros x Hx. unfold eval_cast_z. apply Z.mod_small. exact Hx.
Qed.

Local Lemma eval_cast_i32_small : forall x,
  -2147483648 <= x < 2147483648 -> eval_cast_z CT_I32 x = x.
Proof.
  intros x Hx. unfold eval_cast_z.
  destruct (Z_le_gt_dec 0 x) as [Hge | Hlt].
  - rewrite Z.mod_small by lia.
    destruct (Z.geb_spec x 2147483648); lia.
  - replace (x mod 4294967296) with ((x + 1 * 4294967296) mod 4294967296)
      by (rewrite Z_mod_plus_full; reflexivity).
    rewrite Z.mod_small by lia.
    destruct (Z.geb_spec (x + 1 * 4294967296) 2147483648); lia.
Qed.

Local Lemma code_r_bounds : forall c,
  0 <= c -> 0 <= code_r c < 32768.
Proof.
  intros c Hc. unfold code_r, CODE_MAX16.
  replace 32767 with (Z.ones 15) by reflexivity.
  rewrite Z.land_ones by lia.
  apply Z.mod_pos_bound. lia.
Qed.

Local Lemma bits_bound_16 : forall x,
  0 <= x ->
  (forall n, 16 <= n -> Z.testbit x n = false) ->
  0 <= x < 65536.
Proof.
  intros x Hx Hhi.
  assert (Hm : Z.land x (Z.ones 16) = x).
  { apply Z.bits_inj_iff. intro n.
    rewrite Z.land_spec.
    destruct (Z_lt_dec n 0).
    - rewrite !Z.testbit_neg_r by lia. reflexivity.
    - destruct (Z_lt_dec n 16).
      + rewrite Z.ones_spec_low by lia. apply andb_true_r.
      + rewrite Z.ones_spec_high by lia. rewrite Hhi by lia. apply andb_false_r. }
  rewrite Z.land_ones in Hm by lia.
  pose proof (Z.mod_pos_bound x (2 ^ 16) ltac:(lia)).
  change (2 ^ 16) with 65536 in *. lia.
Qed.

Local Lemma lor_sign16_bounds : forall r,
  0 <= r < 32768 -> 0 <= Z.lor SIGN16 r < 65536.
Proof.
  intros r Hr. unfold SIGN16.
  apply bits_bound_16.
  - apply Z.lor_nonneg. lia.
  - intros n Hn. rewrite Z.lor_spec.
    assert (H1 : Z.testbit 32768 n = false)
      by (apply Z.bits_above_log2; [lia | simpl; lia]).
    assert (H2 : Z.testbit r n = false).
    { destruct (Z.eq_dec r 0) as [-> | Hnz]; [apply Z.testbit_0_l |].
      apply Z.bits_above_log2; [lia |].
      assert (Z.log2 r < 15) by (apply Z.log2_lt_pow2; lia). lia. }
    rewrite H1, H2. reflexivity.
Qed.

Local Lemma lxor_sign16_bounds : forall c,
  0 <= c < 65536 -> 0 <= Z.lxor c SIGN16 < 65536.
Proof.
  intros c Hc. unfold SIGN16.
  apply bits_bound_16.
  - apply Z.lxor_nonneg. lia.
  - intros n Hn. rewrite Z.lxor_spec.
    assert (H1 : Z.testbit c n = false).
    { destruct (Z.eq_dec c 0) as [-> | Hnz]; [apply Z.testbit_0_l |].
      apply Z.bits_above_log2; [lia |].
      assert (Z.log2 c < 16) by (apply Z.log2_lt_pow2; lia). lia. }
    assert (H2 : Z.testbit 32768 n = false)
      by (apply Z.bits_above_log2; [lia | simpl; lia]).
    rewrite H1, H2. reflexivity.
Qed.

Local Open Scope Z_scope.

Local Ltac unfold_ast_helpers :=
  unfold cret, clet, cclet, cif, cifelse, ccast, ccall, ctern, cv, ci,
         cadd, csub, cand, cor, cxor, clor, ceq, cne, clt, cle, cgt, cge, cneg, cnot.

Theorem ceval_p16_code_r : forall c,
  0 <= c < 65536 ->
  ceval_fn 10 fenv_empty CT_U16 body_p16_code_r (env_upd lemmas_const_env "c" c) = code_r c.
Proof.
  intros c Hc.
  unfold ceval_fn, body_p16_code_r. unfold_ast_helpers.
  cbn [ceval_stmts ceval_expr eval_binop_z env_upd lemmas_const_env String.eqb Ascii.eqb Bool.eqb].
  change (Z.land c CODE_MAX16) with (code_r c).
  pose proof (code_r_bounds c (proj1 Hc)) as Hr.
  rewrite !(eval_cast_u16_small (code_r c)) by lia.
  reflexivity.
Qed.

Theorem ceval_p16_code_neg : forall c,
  ceval_fn 10 fenv_empty CT_Int body_p16_code_neg (env_upd lemmas_const_env "c" c) =
  z_of_bool (code_neg c).
Proof.
  intro c.
  unfold ceval_fn, body_p16_code_neg, code_neg, SIGN16. unfold_ast_helpers.
  cbn [ceval_stmts ceval_expr eval_binop_z env_upd lemmas_const_env String.eqb Ascii.eqb Bool.eqb].
  unfold SIGN16.
  destruct (Z.land c 32768 =? 0); reflexivity.
Qed.

Theorem ceval_p16_neg : forall c,
  0 <= c < 65536 ->
  ceval_fn 10 lemmas_fenv_base CT_U16 body_p16_neg (env_upd lemmas_const_env "c" c) =
  if code_r c =? 0 then 0 else Z.lxor c SIGN16.
Proof.
  intros c Hc.
  unfold ceval_fn, body_p16_neg. unfold_ast_helpers.
  cbn [ceval_stmts ceval_expr map eval_binop_z env_upd lemmas_const_env lemmas_fenv_base String.eqb Ascii.eqb Bool.eqb].
  rewrite ceval_p16_code_r by exact Hc.
  destruct (code_r c =? 0); [reflexivity |].
  cbn [z_of_bool Z.eqb].
  pose proof (lxor_sign16_bounds c Hc) as Hx.
  rewrite !(eval_cast_u16_small (Z.lxor c SIGN16)) by exact Hx.
  reflexivity.
Qed.

Definition p16_mul_c_spec (c1 c2 : Z) : Z :=
  let r1 := code_r c1 in
  let r2 := code_r c2 in
  if orb (r1 =? 0) (r2 =? 0) then 0
  else
    let neg := xorb (code_neg c1) (code_neg c2) in
    let r_raw := r1 + r2 - BIAS16 in
    let r := if r_raw <? 1 then 1 else if CODE_MAX16 <? r_raw then CODE_MAX16 else r_raw in
    if neg then Z.lor SIGN16 r else r.

Definition p16_div_c_spec (c1 c2 : Z) : Z :=
  let r1 := code_r c1 in
  let r2 := code_r c2 in
  if orb (r1 =? 0) (r2 =? 0) then 0
  else
    let neg := xorb (code_neg c1) (code_neg c2) in
    let r_raw := r1 - r2 + BIAS16 in
    let r := if r_raw <? 1 then 1 else if CODE_MAX16 <? r_raw then CODE_MAX16 else r_raw in
    if neg then Z.lor SIGN16 r else r.

Theorem ceval_p16_mul : forall c1 c2,
  0 <= c1 < 65536 -> 0 <= c2 < 65536 ->
  ceval_fn 20 lemmas_fenv_base CT_U16 body_p16_mul
    (env_upd (env_upd lemmas_const_env "c1" c1) "c2" c2) =
  p16_mul_c_spec c1 c2.
Proof.
  intros c1 c2 Hc1 Hc2.
  unfold ceval_fn, body_p16_mul, p16_mul_c_spec. unfold_ast_helpers.
  cbn [ceval_stmts ceval_expr map eval_binop_z env_upd lemmas_const_env lemmas_fenv_base String.eqb Ascii.eqb Bool.eqb].
  rewrite !ceval_p16_code_r by assumption.
  pose proof (code_r_bounds c1 (proj1 Hc1)) as Hr1.
  pose proof (code_r_bounds c2 (proj1 Hc2)) as Hr2.
  rewrite !eval_cast_u16_small by lia.
  destruct (code_r c1 =? 0) eqn:Ez1; [reflexivity |].
  destruct (code_r c2 =? 0) eqn:Ez2; [reflexivity |].
  cbn [ceval_stmts ceval_expr map eval_binop_z env_upd lemmas_const_env lemmas_fenv_base z_of_bool orb negb Z.eqb String.eqb Ascii.eqb Bool.eqb].
  rewrite !ceval_p16_code_neg.
  set (r_raw := code_r c1 + code_r c2 - BIAS16).
  set (r := if r_raw <? 1 then 1 else if CODE_MAX16 <? r_raw then CODE_MAX16 else r_raw).
  assert (Hr : 1 <= r <= CODE_MAX16).
  { subst r. unfold CODE_MAX16.
    destruct (Z.ltb_spec r_raw 1); [lia |].
    destruct (Z.ltb_spec 32767 r_raw); lia. }
  assert (Hr_u16 : eval_cast_z CT_U16 r = r)
    by (apply eval_cast_u16_small; unfold CODE_MAX16 in Hr; lia).
  assert (Hlor_u16 : eval_cast_z CT_U16 (Z.lor SIGN16 r) = Z.lor SIGN16 r)
    by (apply eval_cast_u16_small, lor_sign16_bounds; unfold CODE_MAX16 in Hr; lia).
  destruct (code_neg c1), (code_neg c2);
    cbn [z_of_bool xorb Z.lxor Pos.lxor Z.of_N];
    try change (eval_cast_z CT_Int 0) with 0;
    try change (eval_cast_z CT_Int 1) with 1;
    rewrite !(eval_cast_i32_small (code_r c1)) by lia;
    rewrite !(eval_cast_i32_small (code_r c2)) by lia;
    rewrite !eval_cast_i32_small by (unfold BIAS16; lia);
    fold r_raw;
    cbn [z_of_bool Z.eqb].
  all: destruct (Z.ltb_spec r_raw 1); [| destruct (Z.ltb_spec CODE_MAX16 r_raw)];
    cbn [z_of_bool Z.eqb];
    subst r;
    try (rewrite !(eval_cast_u16_small 1) by lia);
    try (rewrite !(eval_cast_u16_small CODE_MAX16) by (unfold CODE_MAX16; lia));
    try (rewrite !(eval_cast_u16_small r_raw) by (unfold CODE_MAX16 in *; lia));
    try (rewrite !(eval_cast_u16_small (Z.lor SIGN16 1)) by (apply lor_sign16_bounds; lia));
    try (rewrite !(eval_cast_u16_small (Z.lor SIGN16 CODE_MAX16)) by (apply lor_sign16_bounds; unfold CODE_MAX16; lia));
    try (rewrite !(eval_cast_u16_small (Z.lor SIGN16 r_raw)) by (apply lor_sign16_bounds; unfold CODE_MAX16 in *; lia));
    reflexivity.
Qed.

Theorem ceval_p16_div : forall c1 c2,
  0 <= c1 < 65536 -> 0 <= c2 < 65536 ->
  ceval_fn 20 lemmas_fenv_base CT_U16 body_p16_div
    (env_upd (env_upd lemmas_const_env "c1" c1) "c2" c2) =
  p16_div_c_spec c1 c2.
Proof.
  intros c1 c2 Hc1 Hc2.
  unfold ceval_fn, body_p16_div, p16_div_c_spec. unfold_ast_helpers.
  cbn [ceval_stmts ceval_expr map eval_binop_z env_upd lemmas_const_env lemmas_fenv_base String.eqb Ascii.eqb Bool.eqb].
  rewrite !ceval_p16_code_r by assumption.
  pose proof (code_r_bounds c1 (proj1 Hc1)) as Hr1.
  pose proof (code_r_bounds c2 (proj1 Hc2)) as Hr2.
  rewrite !eval_cast_u16_small by lia.
  destruct (code_r c1 =? 0) eqn:Ez1; [reflexivity |].
  destruct (code_r c2 =? 0) eqn:Ez2; [reflexivity |].
  cbn [ceval_stmts ceval_expr map eval_binop_z env_upd lemmas_const_env lemmas_fenv_base z_of_bool orb negb Z.eqb String.eqb Ascii.eqb Bool.eqb].
  rewrite !ceval_p16_code_neg.
  set (r_raw := code_r c1 - code_r c2 + BIAS16).
  set (r := if r_raw <? 1 then 1 else if CODE_MAX16 <? r_raw then CODE_MAX16 else r_raw).
  assert (Hr : 1 <= r <= CODE_MAX16).
  { subst r. unfold CODE_MAX16.
    destruct (Z.ltb_spec r_raw 1); [lia |].
    destruct (Z.ltb_spec 32767 r_raw); lia. }
  assert (Hr_u16 : eval_cast_z CT_U16 r = r)
    by (apply eval_cast_u16_small; unfold CODE_MAX16 in Hr; lia).
  assert (Hlor_u16 : eval_cast_z CT_U16 (Z.lor SIGN16 r) = Z.lor SIGN16 r)
    by (apply eval_cast_u16_small, lor_sign16_bounds; unfold CODE_MAX16 in Hr; lia).
  destruct (code_neg c1), (code_neg c2);
    cbn [z_of_bool xorb Z.lxor Pos.lxor Z.of_N];
    try change (eval_cast_z CT_Int 0) with 0;
    try change (eval_cast_z CT_Int 1) with 1;
    rewrite !(eval_cast_i32_small (code_r c1)) by lia;
    rewrite !(eval_cast_i32_small (code_r c2)) by lia;
    rewrite !eval_cast_i32_small by (unfold BIAS16; lia);
    fold r_raw;
    cbn [z_of_bool Z.eqb].
  all: destruct (Z.ltb_spec r_raw 1); [| destruct (Z.ltb_spec CODE_MAX16 r_raw)];
    cbn [z_of_bool Z.eqb];
    subst r;
    try (rewrite !(eval_cast_u16_small 1) by lia);
    try (rewrite !(eval_cast_u16_small CODE_MAX16) by (unfold CODE_MAX16; lia));
    try (rewrite !(eval_cast_u16_small r_raw) by (unfold CODE_MAX16 in *; lia));
    try (rewrite !(eval_cast_u16_small (Z.lor SIGN16 1)) by (apply lor_sign16_bounds; lia));
    try (rewrite !(eval_cast_u16_small (Z.lor SIGN16 CODE_MAX16)) by (apply lor_sign16_bounds; unfold CODE_MAX16; lia));
    try (rewrite !(eval_cast_u16_small (Z.lor SIGN16 r_raw)) by (apply lor_sign16_bounds; unfold CODE_MAX16 in *; lia));
    reflexivity.
Qed.

Local Lemma p16_div_c_spec_bounds : forall c1 c2,
  0 <= c1 < 65536 -> 0 <= c2 < 65536 ->
  0 <= p16_div_c_spec c1 c2 < 65536.
Proof.
  intros c1 c2 Hc1 Hc2.
  unfold p16_div_c_spec.
  destruct (orb (code_r c1 =? 0) (code_r c2 =? 0)); [lia |].
  set (r := if code_r c1 - code_r c2 + BIAS16 <? 1 then 1
            else if CODE_MAX16 <? code_r c1 - code_r c2 + BIAS16 then CODE_MAX16
            else code_r c1 - code_r c2 + BIAS16).
  assert (Hr : 1 <= r <= CODE_MAX16).
  { subst r. unfold CODE_MAX16.
    destruct (Z.ltb_spec (code_r c1 - code_r c2 + BIAS16) 1); [lia |].
    destruct (Z.ltb_spec 32767 (code_r c1 - code_r c2 + BIAS16)); lia. }
  destruct (xorb (code_neg c1) (code_neg c2)).
  - apply lor_sign16_bounds. unfold CODE_MAX16 in Hr. lia.
  - unfold CODE_MAX16 in Hr. lia.
Qed.

Theorem ceval_p16_ln : forall (f_pos : Z -> Z) c,
  (forall x, 0 <= f_pos x < 65536) ->
  0 <= c < 65536 ->
  ceval_fn 30 (lemmas_fenv_with_pos f_pos) CT_U16 body_p16_ln (env_upd lemmas_const_env "c" c) =
  if code_r c =? 0 then Z.lor SIGN16 CODE_MAX16
  else
    let d := code_r c - BIAS16 in
    if d =? 0 then 0
    else
      let res := p16_div_c_spec (f_pos (Z.abs d)) 18922 in
      if d <? 0 then (if code_r res =? 0 then 0 else Z.lxor res SIGN16) else res.
Proof.
  intros f_pos c Hfpos Hc.
  unfold ceval_fn, body_p16_ln. unfold_ast_helpers.
  cbn [ceval_stmts ceval_expr map eval_binop_z env_upd lemmas_const_env lemmas_fenv_with_pos lemmas_fenv_base String.eqb Ascii.eqb Bool.eqb].
  rewrite ceval_p16_code_r by exact Hc.
  pose proof (code_r_bounds c (proj1 Hc)) as Hr.
  rewrite eval_cast_u16_small by lia.
  destruct (code_r c =? 0) eqn:Ez; [reflexivity |].
  cbn [ceval_stmts ceval_expr map eval_binop_z env_upd lemmas_const_env lemmas_fenv_with_pos lemmas_fenv_base z_of_bool Z.eqb String.eqb Ascii.eqb Bool.eqb].
  rewrite !(eval_cast_i32_small (code_r c)) by lia.
  rewrite !eval_cast_i32_small by (unfold BIAS16; lia).
  set (d := code_r c - BIAS16).
  destruct (d =? 0) eqn:Ed0; [reflexivity |].
  cbn [ceval_stmts ceval_expr map eval_binop_z env_upd lemmas_const_env lemmas_fenv_with_pos lemmas_fenv_base z_of_bool Z.eqb String.eqb Ascii.eqb Bool.eqb].
  destruct (Z.ltb_spec d 0) as [Hdneg | Hdpos];
    cbn [z_of_bool Z.eqb];
    [rewrite <- (Z.abs_neq d) by lia | rewrite <- (Z.abs_eq d) by lia];
    rewrite !(eval_cast_u16_small (f_pos (Z.abs d))) by apply Hfpos;
    rewrite ceval_p16_div by (apply Hfpos || lia);
    set (res := p16_div_c_spec (f_pos (Z.abs d)) 18922);
    assert (Hres : 0 <= res < 65536) by (apply p16_div_c_spec_bounds; [apply Hfpos | lia]);
    rewrite !(eval_cast_u16_small res) by exact Hres.
  - rewrite ceval_p16_neg by exact Hres.
    destruct (code_r res =? 0); [reflexivity |].
    apply eval_cast_u16_small, lxor_sign16_bounds. exact Hres.
  - rewrite (Z.abs_eq (Z.abs d)) by apply Z.abs_nonneg. reflexivity.
Qed.

Theorem ptlf_inv_ln_t16_def :
  INV_LN_T16 = 16592 /\
  ceval_expr fenv_empty lemmas_const_env (cv "PTLF_INV_LN_T16") = 16592 /\
  In (CD_Define "PTLF_INV_LN_T16" (ci 16592)) ptlf_lemmas_ast.
Proof.
  repeat split; try reflexivity.
  unfold ptlf_lemmas_ast, INV_LN_T16.
  repeat (try (left; reflexivity); right).
Qed.

(* --------------------------------------------------------------------- *)
(* 6. Header emission                                                    *)
(* --------------------------------------------------------------------- *)

Local Open Scope string_scope.

Definition lemmas_c_header : string := print_header ptlf_lemmas_ast.

Definition ptlf_lemma_files : list (string * string) := [
  ("ptlf_lemmas.h",    lemmas_c_header);
  ("ptlf_lemmas_tv.h", lemmas_tv_header)
].

(* Emit via Ltac2, matching ptlf_emit.v *)
From Ltac2 Require Import Ltac2.

Ltac2 bit (b : constr) : int :=
  match! b with
  | true => 1
  | false => 0
  end.

Ltac2 ascii_code (a : constr) : int :=
  match! a with
  | Ascii ?b0 ?b1 ?b2 ?b3 ?b4 ?b5 ?b6 ?b7 =>
      Int.add (bit b0) (Int.mul 2 (
      Int.add (bit b1) (Int.mul 2 (
      Int.add (bit b2) (Int.mul 2 (
      Int.add (bit b3) (Int.mul 2 (
      Int.add (bit b4) (Int.mul 2 (
      Int.add (bit b5) (Int.mul 2 (
      Int.add (bit b6) (Int.mul 2 (bit b7))))))))))))))
  end.

Ltac2 rec str_len (s : constr) : int :=
  match! s with
  | EmptyString => 0
  | String _ ?r => Int.add 1 (str_len r)
  end.

Ltac2 rec str_fill (buf : string) (i : int) (s : constr) : unit :=
  match! s with
  | EmptyString => ()
  | String ?a ?r =>
      String.set buf i (Char.of_int (ascii_code a));
      str_fill buf (Int.add i 1) r
  end.

Ltac2 to_ltac2_string (s : constr) : string :=
  let buf := String.make (str_len s) (Char.of_int 32) in
  str_fill buf 0 s;
  buf.

Ltac2 rec emit_files (l : constr) : unit :=
  match! l with
  | nil => ()
  | (?path, ?text) :: ?r =>
      Message.print (Message.of_string
        (String.app "@@FILE " (to_ltac2_string path)));
      Message.print (Message.of_string (to_ltac2_string text));
      emit_files r
  end.

Goal True.
Proof.
  emit_files (Std.eval_vm None constr:(ptlf_lemma_files)).
  exact I.
Qed.
