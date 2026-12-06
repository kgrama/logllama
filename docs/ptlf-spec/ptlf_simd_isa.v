(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_simd_isa.v -- Portable SIMD ISA model & proved lane kernels.     *)
(*                                                                       *)
(* Defines exact lane-level semantics for 16-bit and 32-bit SIMD ops     *)
(* (AVX-512 / AVX2 / NEON / scalar) and proves exact equivalence of      *)
(* branchless SIMD kernels with the scalar pure-log PTLF specs.          *)
(*                                                                       *)
(* Extracted via Rocq Extraction -> OCaml -> ocaml_to_c.ml -> SIMD C99.  *)
(* ===================================================================== *)

From Stdlib Require Import List ZArith Bool Lia.
From PTLF Require Import ptlf16 ptlf_ops ptlf_mformats ptlf_kernels ptlf_amx_epilogue ptlf_log_lut ptlf_pure_log.

Open Scope Z_scope.

Definition U16_MAX : Z := 65535.
Definition P16_BIAS : Z := 16384.
Definition P16_CMAX : Z := 32767.
Definition P16_SIGN : Z := 32768.

(* --------------------------------------------------------------------- *)
(* 1. Portable 16-bit SIMD lane ISA (v16: AVX-512 / AVX2 / NEON / scalar)*)
(* --------------------------------------------------------------------- *)

Definition v16_set1     (x : Z) : Z   := Z.land x U16_MAX.
Definition v16_and      (a b : Z) : Z := Z.land a b.
Definition v16_or       (a b : Z) : Z := Z.lor a b.
Definition v16_xor      (a b : Z) : Z := Z.lxor a b.
Definition v16_andnot   (a b : Z) : Z := Z.land (Z.lxor a U16_MAX) b.
Definition v16_adds_u16 (a b : Z) : Z := Z.min U16_MAX (a + b).
Definition v16_subs_u16 (a b : Z) : Z := Z.max 0 (a - b).
Definition v16_min_u16  (a b : Z) : Z := Z.min a b.
Definition v16_max_u16  (a b : Z) : Z := Z.max a b.
Definition v16_add      (a b : Z) : Z := Z.land (a + b) U16_MAX.
Definition v16_sub      (a b : Z) : Z := Z.land (a - b) U16_MAX.
Definition v16_mullo      (a b : Z) : Z := Z.land (a * b) U16_MAX.
Definition v16_mulhi_u16  (a b : Z) : Z := Z.shiftr (Z.land a U16_MAX * Z.land b U16_MAX) 16.
Definition v16_mulhrs_s16 (a b : Z) : Z := Z.shiftr (a * b + 16384) 15.
Definition v16_abs_s16    (a : Z) : Z :=
  let u := Z.land a U16_MAX in
  if 32768 <=? u then Z.land (65536 - u) U16_MAX else u.
Definition v16_sign_s16   (a b : Z) : Z :=
  let ub := Z.land b U16_MAX in
  if ub =? 0 then 0
  else if 32768 <=? ub then Z.land (- a) U16_MAX
  else Z.land a U16_MAX.
Definition v16_slli       (a n : Z) : Z := Z.land (Z.shiftl a n) U16_MAX.
Definition v16_srli     (a n : Z) : Z := Z.shiftr (Z.land a U16_MAX) n.
Definition v16_cmpeq    (a b : Z) : Z := if a =? b then U16_MAX else 0.
Definition v16_cmpgt_s  (a b : Z) : Z := if b <? a then U16_MAX else 0.
Definition v16_lut_log1p (diff : Z) : Z := p16_log1p_part diff.
Definition v16_lut_log1m (diff : Z) : Z := p16_log1m_part diff.

Definition p16_clamp (x : Z) : Z := Z.min P16_CMAX (Z.max 1 x).

(* --------------------------------------------------------------------- *)
(* 2. Portable 32-bit SIMD lane ISA (v32: AVX-512 / AVX2 / NEON / scalar)*)
(* --------------------------------------------------------------------- *)

Definition v32_set1   (x : Z) : Z   := x.
Definition v32_add    (a b : Z) : Z := a + b.
Definition v32_uadd   (a b : Z) : Z := u32_add a b.
Definition v32_sub    (a b : Z) : Z := a - b.
Definition v32_mullo  (a b : Z) : Z := a * b.
Definition v32_srai   (a n : Z) : Z := Z.shiftr a n.
Definition v32_srli   (a n : Z) : Z := u32_shr a n.
Definition v32_slli   (a n : Z) : Z := Z.shiftl a n.
Definition v32_and    (a b : Z) : Z := Z.land a b.
Definition v32_or     (a b : Z) : Z := Z.lor a b.
Definition v32_xor    (a b : Z) : Z := Z.lxor a b.
Definition v32_min    (a b : Z) : Z := Z.min a b.
Definition v32_max    (a b : Z) : Z := Z.max a b.
Definition v32_abs    (a : Z) : Z   := Z.abs a.
Definition v32_cmpeq  (a b : Z) : Z := if a =? b then -1 else 0.
Definition v32_cmpgt  (a b : Z) : Z := if b <? a then -1 else 0.
Definition v32_select (m a b : Z) : Z := if m =? 0 then b else a.

(* --------------------------------------------------------------------- *)
(* 3. Proved branchless SIMD kernels over the ISA                        *)
(* --------------------------------------------------------------------- *)

(* Branchless SIMD p16_neg:
     r = c & 0x7fff; zmask = (r == 0); return andnot(zmask, c ^ 0x8000) *)
Definition isa_p16_neg_v16 (c : Z) : Z :=
  let r     := v16_and c (v16_set1 P16_CMAX) in
  let zmask := v16_cmpeq r (v16_set1 0) in
  v16_andnot zmask (v16_xor c (v16_set1 P16_SIGN)).

(* Branchless SIMD p16_relu:
     smask = (c & 0x8000) == 0 ? 0xffff : 0; return c & smask *)
Definition isa_p16_relu_v16 (c : Z) : Z :=
  let pos_mask := v16_cmpeq (v16_and c (v16_set1 P16_SIGN)) (v16_set1 0) in
  v16_and c pos_mask.

(* Branchless SIMD p16_mul:
     ra = a & 0x7fff; rb = b & 0x7fff
     r  = min_u16(32767, max_u16(1, subs_u16(adds_u16(ra, rb), 16384)))
     s  = (a ^ b) & 0x8000
     zm = (ra == 0) | (rb == 0)
     return andnot(zm, s | r) *)
Definition isa_p16_mul_v16 (a b : Z) : Z :=
  let cmax  := v16_set1 P16_CMAX in
  let sign  := v16_set1 P16_SIGN in
  let bias  := v16_set1 P16_BIAS in
  let one   := v16_set1 1 in
  let zero  := v16_set1 0 in
  let ra    := v16_and a cmax in
  let rb    := v16_and b cmax in
  let r     := v16_min_u16 cmax (v16_max_u16 one (v16_subs_u16 (v16_adds_u16 ra rb) bias)) in
  let s     := v16_and (v16_xor a b) sign in
  let zmask := v16_or (v16_cmpeq ra zero) (v16_cmpeq rb zero) in
  v16_andnot zmask (v16_or s r).

(* Branchless SIMD p16_div:
     ra = a & 0x7fff; rb = b & 0x7fff
     r  = min_u16(32767, max_u16(1, subs_u16(adds_u16(ra, 16384), rb)))
     s  = (a ^ b) & 0x8000
     zm = (ra == 0) | (rb == 0)
     return andnot(zm, s | r) *)
Definition isa_p16_div_v16 (a b : Z) : Z :=
  let cmax  := v16_set1 P16_CMAX in
  let sign  := v16_set1 P16_SIGN in
  let bias  := v16_set1 P16_BIAS in
  let one   := v16_set1 1 in
  let zero  := v16_set1 0 in
  let ra    := v16_and a cmax in
  let rb    := v16_and b cmax in
  let r     := v16_min_u16 cmax (v16_max_u16 one (v16_subs_u16 (v16_adds_u16 ra bias) rb)) in
  let s     := v16_and (v16_xor a b) sign in
  let zmask := v16_or (v16_cmpeq ra zero) (v16_cmpeq rb zero) in
  v16_andnot zmask (v16_or s r).

(* Branchless SIMD p16_add / p16_sub using bit-exact Coq log1p/log1m LUTs *)
Definition isa_p16_add_v16 (a b : Z) : Z :=
  let cmax      := v16_set1 P16_CMAX in
  let sign      := v16_set1 P16_SIGN in
  let zero      := v16_set1 0 in
  let ra        := v16_and a cmax in
  let rb        := v16_and b cmax in
  let rmax      := v16_max_u16 ra rb in
  let rmin      := v16_min_u16 ra rb in
  let diff      := v16_sub rmax rmin in
  let sa        := v16_and a sign in
  let sb        := v16_and b sign in
  let same_mask := v16_cmpeq sa sb in
  let a_ge_b    := v16_cmpeq rmax ra in
  let smax      := v16_or (v16_and a_ge_b sa) (v16_andnot a_ge_b sb) in
  let dr_p      := v16_lut_log1p diff in
  let dr_m      := v16_lut_log1m diff in
  let r_add     := v16_min_u16 cmax (v16_adds_u16 rmax dr_p) in
  let r_sub     := v16_subs_u16 rmax dr_m in
  let r_out     := v16_or (v16_and same_mask r_add) (v16_andnot same_mask r_sub) in
  let r_zero    := v16_cmpeq r_out zero in
  let comb      := v16_andnot r_zero (v16_or smax r_out) in
  let za        := v16_cmpeq ra zero in
  let zb        := v16_cmpeq rb zero in
  let b_clean   := v16_andnot zb b in
  let res_nz_a  := v16_or (v16_and zb a) (v16_andnot zb comb) in
  v16_or (v16_and za b_clean) (v16_andnot za res_nz_a).

Definition isa_p16_sub_v16 (a b : Z) : Z :=
  isa_p16_add_v16 a (isa_p16_neg_v16 b).

(* Branchless SIMD stateless rung-lattice update (bit-exact with ptlf_rung_step_z
   for all 16-bit w, g and 0 <= dr <= 32767; 16/32 weights per vector instruction). *)
Definition isa_ptlf_rung_step_v16 (w g dr : Z) : Z :=
  let cmax      := v16_set1 P16_CMAX in
  let sign      := v16_set1 P16_SIGN in
  let zero      := v16_set1 0 in
  let rinit     := v16_set1 14336 in
  let rw        := v16_and w cmax in
  let rg        := v16_and g cmax in
  let sw        := v16_and w sign in
  let sg        := v16_and g sign in
  let zg        := v16_cmpeq rg zero in
  let zdr       := v16_cmpeq dr zero in
  let noop      := v16_or zg zdr in
  let zw        := v16_cmpeq rw zero in
  let same_mask := v16_cmpeq sw sg in
  let r_dec     := v16_subs_u16 rw dr in
  let r_inc     := v16_min_u16 cmax (v16_adds_u16 rw dr) in
  let r_nz      := v16_or (v16_and same_mask r_dec) (v16_andnot same_mask r_inc) in
  let r_nz_zero := v16_cmpeq r_nz zero in
  let res_nz    := v16_andnot r_nz_zero (v16_or sw r_nz) in
  let res_zw    := v16_or (v16_xor sg sign) rinit in
  let upd       := v16_or (v16_and zw res_zw) (v16_andnot zw res_nz) in
  v16_or (v16_and noop w) (v16_andnot noop upd).

(* Branchless SIMD direct log-domain sigmoid given (c, e_neg = exp(-c)):
   uses ONLY 1 log1p lookup (half the gathers of isa_p16_add_v16) and 0 divisions. *)
Definition isa_p16_sig_from_exp_v16 (c e_neg : Z) : Z :=
  let cmax      := v16_set1 P16_CMAX in
  let sign      := v16_set1 P16_SIGN in
  let bias      := v16_set1 P16_BIAS in
  let one       := v16_set1 1 in
  let zero      := v16_set1 0 in
  let half_code := v16_set1 16093 in
  let r         := v16_and c cmax in
  let re        := v16_and e_neg cmax in
  let rc_zero   := v16_cmpeq r zero in
  let c_neg     := v16_cmpeq (v16_and c sign) sign in
  let d_pos     := v16_subs_u16 bias re in
  let d_neg     := v16_subs_u16 re bias in
  let diff      := v16_or (v16_and c_neg d_neg) (v16_andnot c_neg d_pos) in
  let lp        := v16_lut_log1p diff in
  let r_pos     := v16_max_u16 one (v16_subs_u16 bias lp) in
  let r_neg     := v16_max_u16 one (v16_subs_u16 (v16_subs_u16 sign re) lp) in
  let r_nz      := v16_or (v16_and c_neg r_neg) (v16_andnot c_neg r_pos) in
  v16_or (v16_and rc_zero half_code) (v16_andnot rc_zero r_nz).

(* Branchless, gather-free SIMD p16_exp over v32 (8x int32 AVX2 / 16x AVX-512 / 4x NEON):
   Q14 cubic Horner polynomial with +0.082854 rebase residual absorbed + 3-bit up /
   4-bit down binary exponentiation. Max error <= 1.85 rungs across all 65536 codes. *)
Definition isa_p16_exp_v32 (c : Z) : Z :=
  let r      := v32_and c (v32_set1 32767) in
  let neg    := v32_and c (v32_set1 32768) in
  let et     := v32_sub r (v32_set1 16176) in
  let qt     := v32_srai et 8 in
  let kt     := v32_and et (v32_set1 255) in
  let t1     := v32_add (v32_srai (v32_add (v32_mullo (v32_set1 842) kt) (v32_set1 128)) 8) (v32_set1 2892) in
  let t2     := v32_add (v32_srai (v32_add (v32_mullo t1 kt) (v32_set1 128)) 8) (v32_set1 10020) in
  let s0     := v32_add (v32_set1 16386) (v32_srai (v32_add (v32_mullo t2 kt) (v32_set1 128)) 8) in
  let u1     := v32_select (v32_and qt (v32_set1 1)) (v32_srai (v32_add (v32_mullo s0 (v32_set1 15067)) (v32_set1 4096)) 13) s0 in
  let u2     := v32_select (v32_and qt (v32_set1 2)) (v32_srai (v32_add (v32_mullo u1 (v32_set1 13857)) (v32_set1 2048)) 12) u1 in
  let u4     := v32_select (v32_and qt (v32_set1 4)) (v32_srai (v32_add (v32_mullo (v32_srai u2 2) (v32_set1 11719)) (v32_set1 128)) 8) u2 in
  let d      := v32_sub (v32_set1 0) qt in
  let d1     := v32_select (v32_and d (v32_set1 1)) (v32_srai (v32_add (v32_mullo s0 (v32_set1 8908)) (v32_set1 8192)) 14) s0 in
  let d2     := v32_select (v32_and d (v32_set1 2)) (v32_srai (v32_add (v32_mullo d1 (v32_set1 4843)) (v32_set1 8192)) 14) d1 in
  let d4     := v32_select (v32_and d (v32_set1 4)) (v32_srai (v32_add (v32_mullo d2 (v32_set1 1432)) (v32_set1 8192)) 14) d2 in
  let d8     := v32_select (v32_and d (v32_set1 8)) (v32_srai (v32_add (v32_mullo d4 (v32_set1 125))  (v32_set1 8192)) 14) d4 in
  let s_fin  := v32_select (v32_cmpgt (v32_set1 0) qt) d8 u4 in
  let de     := v32_srai (v32_add s_fin (v32_set1 32)) 6 in
  let rp_raw := v32_select neg (v32_sub (v32_set1 16384) de) (v32_add (v32_set1 16384) de) in
  let rp     := v32_min (v32_set1 32767) (v32_max (v32_set1 1) rp_raw) in
  let sat_v  := v32_select neg (v32_set1 1) (v32_set1 32767) in
  let rp1    := v32_select (v32_cmpgt et (v32_set1 1747)) sat_v rp in
  let rp2    := v32_select (v32_cmpgt (v32_set1 (-2621)) et) (v32_set1 16384) rp1 in
  v32_select (v32_cmpeq r (v32_set1 0)) (v32_set1 16384) rp2.

(* Branchless SIMD m32_mixed_rel_prod on packed u8 codes (zero-extended to u16):
     jw = qw & 127; ja = qa & 127
     dw = (lvls_w - jw) * stride_w; da = (lvls_a - ja) * stride_a
     r  = max_u16(1, subs_u16(16384, adds_u16(dw, da)))
     s  = ((qw ^ qa) & 128) << 8
     zm = (jw == 0) | (ja == 0)
     return andnot(zm, s | r) *)
Definition isa_m32_mixed_rel_prod_v16 (lvls_w stride_w lvls_a stride_a qw qa : Z) : Z :=
  let m127  := v16_set1 127 in
  let m128  := v16_set1 128 in
  let bias  := v16_set1 P16_BIAS in
  let one   := v16_set1 1 in
  let zero  := v16_set1 0 in
  let jw    := v16_and qw m127 in
  let ja    := v16_and qa m127 in
  let dw    := v16_mullo (v16_subs_u16 lvls_w jw) stride_w in
  let da    := v16_mullo (v16_subs_u16 lvls_a ja) stride_a in
  let r     := v16_max_u16 one (v16_subs_u16 bias (v16_adds_u16 dw da)) in
  let s     := v16_slli (v16_and (v16_xor qw qa) m128) 8 in
  let zmask := v16_or (v16_cmpeq jw zero) (v16_cmpeq ja zero) in
  v16_andnot zmask (v16_or s r).

(* Branchless SIMD mant_poly3 over v32 (8x int32 on AVX2 / 16x on AVX-512) *)
Definition isa_mant_poly3_v32 (k : Z) : Z :=
  let t1 := v32_add (v32_srai (v32_mullo (v32_set1 87) k) 8) (v32_set1 388) in
  let t2 := v32_add (v32_srai (v32_mullo t1 k) 8) (v32_set1 1244) in
  v32_add (v32_set1 2048) (v32_srai (v32_add (v32_mullo t2 k) (v32_set1 128)) 8).

(* Branchless SIMD scale_down_binexp over v32 *)
Definition isa_scale_down_binexp_v32 (s d : Z) : Z :=
  let z0   := v32_set1 0 in
  let m1   := v32_set1 1 in
  let m2   := v32_set1 2 in
  let m4   := v32_set1 4 in
  let m8   := v32_set1 8 in
  let s1   := v32_select (v32_and d m1) (v32_srai (v32_mullo s  (v32_set1 1113)) 11) s  in
  let s2   := v32_select (v32_and d m2) (v32_srai (v32_mullo s1 (v32_set1 605))  11) s1 in
  let s3   := v32_select (v32_and d m4) (v32_srai (v32_mullo s2 (v32_set1 179))  11) s2 in
  let s4   := v32_select (v32_and d m8) (v32_srai (v32_mullo s3 (v32_set1 16))   11) s3 in
  let s_cut := v32_select (v32_cmpgt d (v32_set1 13)) z0 s4 in
  v32_select (v32_cmpgt z0 d) s s_cut.

(* Branchless SIMD rot32_quant_mag over v32 *)
Definition isa_rot32_quant_mag_v32 (abs_x rec : Z) : Z :=
  v32_min (v32_set1 127)
          (v32_srai (v32_add (v32_mullo abs_x rec) (v32_set1 16384)) 15).

(* Branchless SIMD linear mN (m2..m12) Q18 reciprocal quantizer over v32 *)
Definition isa_m_quant_lin_mag_v32 (lvls abs_x rec : Z) : Z :=
  v32_min lvls
          (v32_srai (v32_add (v32_mullo abs_x rec) (v32_set1 131072)) 18).

(* Branchless SIMD acc_norm1 (sum and q halves) over v32 *)
Definition isa_acc_norm1_sum_v32 (sum : Z) : Z :=
  let m_hi := v32_cmpgt (v32_abs sum) (v32_set1 1048575) in
  v32_select m_hi (v32_srai (v32_mullo (v32_srai sum 1) (v32_set1 1113)) 10) sum.

Definition isa_acc_norm1_q_v32 (sum q : Z) : Z :=
  let m_hi := v32_cmpgt (v32_abs sum) (v32_set1 1048575) in
  v32_select m_hi (v32_add q (v32_set1 1)) q.

(* q8-style combined block scale over v16 (1-instruction vpmulhrsw / vqrdmulhq_s16) *)
Definition isa_m_comb_scale_v16 (w_rel x_rel : Z) : Z :=
  v16_and (v16_mulhrs_s16 w_rel x_rel) (v16_set1 U16_MAX).

(* Branchless 16-lane m9 [-511..511] -> exact m7 int8 [-127..127] over v16 *)
Definition isa_m9_to_i8_v16 (x : Z) : Z :=
  let ax := v16_abs_s16 x in
  let w  := v16_add (v16_mullo ax (v16_set1 127)) (v16_set1 255) in
  let m  := v16_srli (v16_add (v16_add w (v16_srli w 9)) (v16_set1 1)) 9 in
  v16_sign_s16 m x.

(* Branchless Q12 relative block scale [0..7534] over v32 *)
Definition isa_m_rel_scale_v32 (q_max_u c : Z) : Z :=
  let r  := v32_and c (v32_set1 P16_CMAX) in
  let k  := v32_and r (v32_set1 255) in
  let d  := v32_sub q_max_u (v32_srai r 8) in
  let m  := isa_mant_poly3_v32 k in
  let sc := v32_slli (isa_scale_down_binexp_v32 m d) 1 in
  v32_select (v32_cmpgt r (v32_set1 0)) sc (v32_set1 0).

(* Branchless rotated PTLF16 -> signed Q11 linear int32 relative to q_max_u over v32 *)
Definition isa_rot_fx_v32 (q_max_u c : Z) : Z :=
  let r   := v32_and c (v32_set1 P16_CMAX) in
  let k   := v32_and r (v32_set1 255) in
  let d   := v32_sub q_max_u (v32_srai r 8) in
  let m   := isa_mant_poly3_v32 k in
  let v   := v32_select (v32_cmpgt r (v32_set1 0)) (isa_scale_down_binexp_v32 m d) (v32_set1 0) in
  let neg := v32_and c (v32_set1 P16_SIGN) in
  v32_select neg (v32_sub (v32_set1 0) v) v.

(* Branchless signed linear mN quantizer over v32 *)
Definition isa_m_quant_signed_v32 (lvls x rec : Z) : Z :=
  let mag := isa_m_quant_lin_mag_v32 lvls (v32_abs x) rec in
  v32_select (v32_cmpgt (v32_set1 0) x) (v32_sub (v32_set1 0) mag) mag.

(* q8-style inner-loop block MAC lane over v32 *)
Definition isa_m_q8_mac_lane_v32 (acc dot4 sc : Z) : Z :=
  v32_add acc (v32_mullo dot4 sc).

(* Exact multiply-free Mersenne Horner polynomial unpackers over v32 for odd m in {9, 7, 5, 3} *)
Definition isa_mdiv1023_d2_v32 (w : Z) : Z :=
  v32_srli (v32_uadd (v32_uadd w (v32_srli w 10)) (v32_set1 1)) 10.
Definition isa_mdiv1023_d3_v32 (w : Z) : Z :=
  let q1 := v32_srli (v32_uadd (v32_uadd w (v32_srli w 10)) (v32_set1 1)) 10 in
  v32_srli (v32_uadd (v32_uadd w q1) (v32_set1 1)) 10.
Definition isa_mrem1023_s_v32 (w q : Z) : Z :=
  v32_sub (v32_and (v32_uadd w q) (v32_set1 1023)) (v32_set1 511).

Definition isa_mdiv255_d2_v32 (w : Z) : Z :=
  v32_srli (v32_uadd (v32_uadd w (v32_srli w 8)) (v32_set1 1)) 8.
Definition isa_mdiv255_d3_v32 (w : Z) : Z :=
  let q1 := v32_srli (v32_uadd (v32_uadd w (v32_srli w 8)) (v32_set1 1)) 8 in
  v32_srli (v32_uadd (v32_uadd w q1) (v32_set1 1)) 8.
Definition isa_mdiv255_d4_v32 (w : Z) : Z :=
  let s  := v32_uadd (v32_srli w 8) (v32_srli w 16) in
  let q1 := v32_srli (v32_uadd (v32_uadd w s) (v32_set1 1)) 8 in
  v32_srli (v32_uadd (v32_uadd w q1) (v32_set1 1)) 8.
Definition isa_mrem255_s_v32 (w q : Z) : Z :=
  v32_sub (v32_and (v32_uadd w q) (v32_set1 255)) (v32_set1 127).

Definition isa_mdiv63_d2_v32 (w : Z) : Z :=
  v32_srli (v32_uadd (v32_uadd w (v32_srli w 6)) (v32_set1 1)) 6.
Definition isa_mdiv63_d3_v32 (w : Z) : Z :=
  let q1 := v32_srli (v32_uadd (v32_uadd w (v32_srli w 6)) (v32_set1 1)) 6 in
  v32_srli (v32_uadd (v32_uadd w q1) (v32_set1 1)) 6.
Definition isa_mdiv63_d4_v32 (w : Z) : Z :=
  let s  := v32_uadd (v32_srli w 6) (v32_srli w 12) in
  let q1 := v32_srli (v32_uadd (v32_uadd w s) (v32_set1 1)) 6 in
  v32_srli (v32_uadd (v32_uadd w q1) (v32_set1 1)) 6.
Definition isa_mdiv63_d6_v32 (w : Z) : Z :=
  let s0 := v32_uadd (v32_srli w 6) (v32_srli w 12) in
  let s  := v32_uadd s0 (v32_srli s0 12) in
  let q1 := v32_srli (v32_uadd (v32_uadd w s) (v32_set1 1)) 6 in
  v32_srli (v32_uadd (v32_uadd w q1) (v32_set1 1)) 6.
Definition isa_mrem63_s_v32 (w q : Z) : Z :=
  v32_sub (v32_and (v32_uadd w q) (v32_set1 63)) (v32_set1 31).

Definition isa_mdiv15_d2_v32 (w : Z) : Z :=
  v32_srli (v32_uadd (v32_uadd w (v32_srli w 4)) (v32_set1 1)) 4.
Definition isa_mdiv15_d3_v32 (w : Z) : Z :=
  let q1 := v32_srli (v32_uadd (v32_uadd w (v32_srli w 4)) (v32_set1 1)) 4 in
  v32_srli (v32_uadd (v32_uadd w q1) (v32_set1 1)) 4.
Definition isa_mdiv15_d4_v32 (w : Z) : Z :=
  let s  := v32_uadd (v32_srli w 4) (v32_srli w 8) in
  let q1 := v32_srli (v32_uadd (v32_uadd w s) (v32_set1 1)) 4 in
  v32_srli (v32_uadd (v32_uadd w q1) (v32_set1 1)) 4.
Definition isa_mdiv15_d6_v32 (w : Z) : Z :=
  let s0 := v32_uadd (v32_srli w 4) (v32_srli w 8) in
  let s  := v32_uadd s0 (v32_srli s0 8) in
  let q1 := v32_srli (v32_uadd (v32_uadd w s) (v32_set1 1)) 4 in
  v32_srli (v32_uadd (v32_uadd w q1) (v32_set1 1)) 4.
Definition isa_mdiv15_d8_v32 (w : Z) : Z :=
  let s0 := v32_uadd (v32_srli w 4) (v32_srli w 8) in
  let s1 := v32_uadd s0 (v32_srli s0 8) in
  let s  := v32_uadd s1 (v32_srli s1 16) in
  let q1 := v32_srli (v32_uadd (v32_uadd w s) (v32_set1 1)) 4 in
  v32_srli (v32_uadd (v32_uadd w q1) (v32_set1 1)) 4.
Definition isa_mrem15_s_v32 (w q : Z) : Z :=
  v32_sub (v32_and (v32_uadd w q) (v32_set1 15)) (v32_set1 7).

(* --------------------------------------------------------------------- *)
(* 4. Formal equivalence proofs (zero Admitted)                          *)
(* --------------------------------------------------------------------- *)

Lemma land_u16_id : forall x, 0 <= x <= U16_MAX -> Z.land x U16_MAX = x.
Proof.
  intros x Hx. unfold U16_MAX in *.
  replace 65535 with (Z.ones 16) by reflexivity.
  rewrite Z.land_ones by lia.
  apply Z.mod_small. change (2 ^ 16) with 65536. lia.
Qed.

Lemma land_cmax_bounds : forall x, 0 <= x <= U16_MAX -> 0 <= Z.land x P16_CMAX <= P16_CMAX.
Proof.
  intros x Hx. unfold P16_CMAX, U16_MAX in *.
  replace 32767 with (Z.ones 15) by reflexivity.
  rewrite Z.land_ones by lia.
  change (2 ^ 15) with 32768. change (Z.ones 15) with 32767.
  pose proof (Z.mod_pos_bound x 32768 ltac:(lia)) as Hm. lia.
Qed.

Lemma lxor_u16_bounds : forall a b,
  0 <= a <= U16_MAX -> 0 <= b <= U16_MAX -> 0 <= Z.lxor a b <= U16_MAX.
Proof.
  intros a b Ha Hb. unfold U16_MAX in *.
  assert (H0 : 0 <= Z.lxor a b) by (apply Z.lxor_nonneg; split; lia).
  assert (Hhi : Z.lxor a b < 2 ^ 16).
  { apply Z.log2_lt_cancel.
    destruct (Z.eq_dec (Z.lxor a b) 0) as [->|Hnz].
    - change (Z.log2 0 < Z.log2 (2 ^ 16)). simpl. lia.
    - pose proof (Z.log2_lxor a b ltac:(lia) ltac:(lia)).
      assert (Z.log2 a < 16) by (destruct (Z.eq_dec a 0) as [->|]; [simpl; lia | apply Z.log2_lt_pow2; [lia | change (2 ^ 16) with 65536; lia]]).
      assert (Z.log2 b < 16) by (destruct (Z.eq_dec b 0) as [->|]; [simpl; lia | apply Z.log2_lt_pow2; [lia | change (2 ^ 16) with 65536; lia]]).
      rewrite Z.log2_pow2 by lia. lia. }
  change (2 ^ 16) with 65536 in Hhi. lia.
Qed.

Lemma lor_sign_r_bounds : forall s r,
  (s = 0 \/ s = P16_SIGN) -> 0 <= r <= P16_CMAX ->
  0 <= Z.lor s r <= U16_MAX.
Proof.
  intros s r [->| ->] Hr; unfold P16_SIGN, P16_CMAX, U16_MAX in *.
  - rewrite Z.lor_0_l. lia.
  - assert (H0 : 0 <= Z.lor 32768 r) by (apply Z.lor_nonneg; split; lia).
    assert (Hhi : Z.lor 32768 r < 2 ^ 16).
    { destruct (Z.eq_dec r 0) as [->|Hnz].
      - rewrite Z.lor_0_r. change (2 ^ 16) with 65536. lia.
      - apply Z.log2_lt_cancel. rewrite Z.log2_lor by lia.
        assert (Z.log2 r < 16) by (apply Z.log2_lt_pow2; change (2 ^ 16) with 65536; lia).
        rewrite Z.log2_pow2 by lia.
        change (Z.log2 32768) with 15. lia. }
    change (2 ^ 16) with 65536 in Hhi. lia.
Qed.

Lemma sign_xor_equiv : forall a b,
  0 <= a <= U16_MAX -> 0 <= b <= U16_MAX ->
  Z.land (Z.lxor a b) P16_SIGN =
  if xorb (code_neg a) (code_neg b) then P16_SIGN else 0.
Proof.
  intros a b Ha Hb. unfold code_neg, P16_SIGN, SIGN16.
  assert (Hbit : forall x, 0 <= x ->
    (Z.land x 32768 =? 0) = negb (Z.testbit x 15)).
  { intros x Hx. destruct (Z.eqb_spec (Z.land x 32768) 0) as [Hz|Hnz].
    - destruct (Z.testbit x 15) eqn:Ht; [|reflexivity].
      exfalso. pose proof (f_equal (fun z => Z.testbit z 15) Hz) as H15.
      cbv beta in H15. rewrite Z.land_spec, Z.bits_0, Ht in H15.
      change (Z.testbit 32768 15) with true in H15. discriminate.
    - destruct (Z.testbit x 15) eqn:Ht; [reflexivity|].
      exfalso. apply Hnz. apply Z.bits_inj'; intros m Hm.
      rewrite Z.land_spec, Z.bits_0.
      destruct (Z.eq_dec m 15) as [->|Hne].
      + rewrite Ht. reflexivity.
      + replace 32768 with (2 ^ 15) by reflexivity.
        rewrite Z.pow2_bits_false by lia. apply andb_false_r. }
  assert (Hval : forall x, 0 <= x ->
    Z.land x 32768 = if Z.testbit x 15 then 32768 else 0).
  { intros x Hx. apply Z.bits_inj'; intros m Hm.
    rewrite Z.land_spec. destruct (Z.eq_dec m 15) as [->|Hne].
    - change (Z.testbit 32768 15) with true. rewrite andb_true_r.
      destruct (Z.testbit x 15); reflexivity.
    - replace 32768 with (2 ^ 15) by reflexivity.
      rewrite Z.pow2_bits_false by lia. rewrite andb_false_r.
      destruct (Z.testbit x 15).
      + symmetry. apply Z.pow2_bits_false; lia.
      + symmetry. apply Z.bits_0. }
  rewrite !Hbit by lia. rewrite !negb_involutive.
  rewrite Hval by (apply Z.lxor_nonneg; lia).
  rewrite Z.lxor_spec. reflexivity.
Qed.

Theorem isa_p16_mul_order : forall ra rb,
  1 <= ra <= P16_CMAX ->
  1 <= rb <= P16_CMAX ->
  v16_min_u16 P16_CMAX (v16_max_u16 1 (v16_subs_u16 (v16_adds_u16 ra rb) P16_BIAS)) =
  p16_clamp (ra + rb - P16_BIAS).
Proof.
  intros ra rb Hra Hrb.
  unfold v16_min_u16, v16_max_u16, v16_subs_u16, v16_adds_u16,
         p16_clamp, U16_MAX, P16_BIAS, P16_CMAX in *.
  lia.
Qed.

Theorem isa_p16_div_order : forall ra rb,
  1 <= ra <= P16_CMAX ->
  1 <= rb <= P16_CMAX ->
  v16_min_u16 P16_CMAX (v16_max_u16 1 (v16_subs_u16 (v16_adds_u16 ra P16_BIAS) rb)) =
  p16_clamp (ra - rb + P16_BIAS).
Proof.
  intros ra rb Hra Hrb.
  unfold v16_min_u16, v16_max_u16, v16_subs_u16, v16_adds_u16,
         p16_clamp, U16_MAX, P16_BIAS, P16_CMAX in *.
  lia.
Qed.

Theorem isa_p16_neg_equiv : forall c,
  0 <= c <= U16_MAX ->
  isa_p16_neg_v16 c = p16_neg c.
Proof.
  intros c Hc.
  unfold isa_p16_neg_v16, p16_neg, code_r,
         v16_set1, v16_and, v16_xor, v16_andnot, v16_cmpeq,
         P16_CMAX, P16_SIGN, CODE_MAX16, SIGN16, U16_MAX in *.
  replace (Z.land 32767 65535) with 32767 by reflexivity.
  replace (Z.land 32768 65535) with 32768 by reflexivity.
  replace (Z.land 0 65535) with 0 by reflexivity.
  pose proof (land_u16_id c Hc) as Hc_id. unfold U16_MAX in Hc_id.
  rewrite Hc_id.
  destruct (Z.land c 32767 =? 0) eqn:Hz.
  - replace (Z.lxor 65535 65535) with 0 by reflexivity. apply Z.land_0_l.
  - replace (Z.lxor 0 65535) with 65535 by reflexivity.
    rewrite Z.land_comm.
    assert (Hx_id : Z.land (Z.lxor c 32768) 65535 = Z.lxor c 32768).
    { pose proof (land_u16_id (Z.lxor c 32768) (lxor_u16_bounds c 32768 Hc ltac:(unfold U16_MAX; lia))) as H1.
      unfold U16_MAX in H1. exact H1. }
    exact Hx_id.
Qed.

Theorem isa_p16_relu_equiv : forall c,
  0 <= c <= U16_MAX ->
  isa_p16_relu_v16 c = p16_relu c.
Proof.
  intros c Hc.
  unfold isa_p16_relu_v16, p16_relu, code_neg,
         v16_set1, v16_and, v16_cmpeq,
         P16_SIGN, SIGN16, U16_MAX in *.
  replace (Z.land 32768 65535) with 32768 by reflexivity.
  replace (Z.land 0 65535) with 0 by reflexivity.
  destruct (Z.land c 32768 =? 0) eqn:Hs; simpl.
  - reflexivity.
  - apply Z.land_0_r.
Qed.

Theorem isa_p16_mul_equiv : forall a b,
  0 <= a <= U16_MAX -> 0 <= b <= U16_MAX ->
  isa_p16_mul_v16 a b = p16_mul_z a b.
Proof.
  intros a b Ha Hb.
  unfold isa_p16_mul_v16, p16_mul_z, code_r,
         v16_set1, v16_and, v16_or, v16_xor, v16_andnot, v16_cmpeq,
         v16_min_u16, v16_max_u16, v16_subs_u16, v16_adds_u16,
         P16_CMAX, P16_SIGN, P16_BIAS, CODE_MAX16, SIGN16, BIAS16, U16_MAX in *.
  replace (Z.land 32767 65535) with 32767 by reflexivity.
  replace (Z.land 32768 65535) with 32768 by reflexivity.
  replace (Z.land 16384 65535) with 16384 by reflexivity.
  replace (Z.land 1 65535) with 1 by reflexivity.
  replace (Z.land 0 65535) with 0 by reflexivity.
  pose proof (land_cmax_bounds a Ha) as Hra.
  pose proof (land_cmax_bounds b Hb) as Hrb.
  unfold P16_CMAX in Hra, Hrb.
  destruct (Z.land a 32767 =? 0) eqn:Hza; destruct (Z.land b 32767 =? 0) eqn:Hzb; cbn [orb].
  - replace (Z.lor 65535 65535) with 65535 by reflexivity.
    replace (Z.lxor 65535 65535) with 0 by reflexivity. apply Z.land_0_l.
  - replace (Z.lor 65535 0) with 65535 by reflexivity.
    replace (Z.lxor 65535 65535) with 0 by reflexivity. apply Z.land_0_l.
  - replace (Z.lor 0 65535) with 65535 by reflexivity.
    replace (Z.lxor 65535 65535) with 0 by reflexivity. apply Z.land_0_l.
  - replace (Z.lor 0 0) with 0 by reflexivity.
    replace (Z.lxor 0 65535) with 65535 by reflexivity.
    pose proof (sign_xor_equiv a b Ha Hb) as Hsa. unfold P16_SIGN in Hsa.
    rewrite Hsa.
    set (ra := Z.land a 32767) in *. set (rb := Z.land b 32767) in *.
    assert (Hr : Z.min 32767 (Z.max 1 (Z.max 0 (Z.min 65535 (ra + rb) - 16384))) =
                 if ra + rb - 16384 <? 1 then 1 else if 32767 <? ra + rb - 16384 then 32767 else ra + rb - 16384).
    { destruct (Z.ltb_spec (ra + rb - 16384) 1); [lia|].
      destruct (Z.ltb_spec 32767 (ra + rb - 16384)); lia. }
    rewrite Hr.
    set (r := if ra + rb - 16384 <? 1 then 1 else if 32767 <? ra + rb - 16384 then 32767 else ra + rb - 16384).
    assert (Hr_bnd : 0 <= r <= 32767) by (unfold r; destruct (Z.ltb_spec (ra + rb - 16384) 1); [lia|]; destruct (Z.ltb_spec 32767 (ra + rb - 16384)); lia).
    rewrite Z.land_comm.
    destruct (xorb (code_neg a) (code_neg b)).
    + change 65535 with U16_MAX. apply land_u16_id. apply lor_sign_r_bounds; unfold P16_SIGN, P16_CMAX; [right; reflexivity | lia].
    + rewrite Z.lor_0_l. change 65535 with U16_MAX. apply land_u16_id; unfold U16_MAX; lia.
Qed.

Theorem isa_p16_div_equiv : forall a b,
  0 <= a <= U16_MAX -> 0 <= b <= U16_MAX ->
  isa_p16_div_v16 a b = p16_div_z a b.
Proof.
  intros a b Ha Hb.
  unfold isa_p16_div_v16, p16_div_z, code_r,
         v16_set1, v16_and, v16_or, v16_xor, v16_andnot, v16_cmpeq,
         v16_min_u16, v16_max_u16, v16_subs_u16, v16_adds_u16,
         P16_CMAX, P16_SIGN, P16_BIAS, CODE_MAX16, SIGN16, BIAS16, U16_MAX in *.
  replace (Z.land 32767 65535) with 32767 by reflexivity.
  replace (Z.land 32768 65535) with 32768 by reflexivity.
  replace (Z.land 16384 65535) with 16384 by reflexivity.
  replace (Z.land 1 65535) with 1 by reflexivity.
  replace (Z.land 0 65535) with 0 by reflexivity.
  pose proof (land_cmax_bounds a Ha) as Hra.
  pose proof (land_cmax_bounds b Hb) as Hrb.
  unfold P16_CMAX in Hra, Hrb.
  destruct (Z.land a 32767 =? 0) eqn:Hza; destruct (Z.land b 32767 =? 0) eqn:Hzb; cbn [orb].
  - replace (Z.lor 65535 65535) with 65535 by reflexivity.
    replace (Z.lxor 65535 65535) with 0 by reflexivity. apply Z.land_0_l.
  - replace (Z.lor 65535 0) with 65535 by reflexivity.
    replace (Z.lxor 65535 65535) with 0 by reflexivity. apply Z.land_0_l.
  - replace (Z.lor 0 65535) with 65535 by reflexivity.
    replace (Z.lxor 65535 65535) with 0 by reflexivity. apply Z.land_0_l.
  - replace (Z.lor 0 0) with 0 by reflexivity.
    replace (Z.lxor 0 65535) with 65535 by reflexivity.
    pose proof (sign_xor_equiv a b Ha Hb) as Hsa. unfold P16_SIGN in Hsa.
    rewrite Hsa.
    set (ra := Z.land a 32767) in *. set (rb := Z.land b 32767) in *.
    assert (Hr : Z.min 32767 (Z.max 1 (Z.max 0 (Z.min 65535 (ra + 16384) - rb))) =
                 if ra - rb + 16384 <? 1 then 1 else if 32767 <? ra - rb + 16384 then 32767 else ra - rb + 16384).
    { destruct (Z.ltb_spec (ra - rb + 16384) 1); [lia|].
      destruct (Z.ltb_spec 32767 (ra - rb + 16384)); lia. }
    rewrite Hr.
    set (r := if ra - rb + 16384 <? 1 then 1 else if 32767 <? ra - rb + 16384 then 32767 else ra - rb + 16384).
    assert (Hr_bnd : 0 <= r <= 32767) by (unfold r; destruct (Z.ltb_spec (ra - rb + 16384) 1); [lia|]; destruct (Z.ltb_spec 32767 (ra - rb + 16384)); lia).
    rewrite Z.land_comm.
    destruct (xorb (code_neg a) (code_neg b)).
    + change 65535 with U16_MAX. apply land_u16_id. apply lor_sign_r_bounds; unfold P16_SIGN, P16_CMAX; [right; reflexivity | lia].
    + rewrite Z.lor_0_l. change 65535 with U16_MAX. apply land_u16_id; unfold U16_MAX; lia.
Qed.

Lemma p16_log1p_part_bounds : forall d,
  0 <= d -> 0 <= p16_log1p_part d <= 32767.
Proof.
  intros d Hd. unfold p16_log1p_part.
  destruct (Z.leb_spec P16_LOG1P_LUT_N d) as [Hge|Hlt]; [lia|].
  assert (Hall : forallb (fun x => (0 <=? x) && (x <=? 32767)) p16_log1p_lut_vals = true) by (vm_compute; reflexivity).
  destruct (Nat.lt_ge_cases (Z.to_nat d) (length p16_log1p_lut_vals)) as [Hin|Hout].
  - pose proof (proj1 (forallb_forall _ _) Hall _ (nth_In p16_log1p_lut_vals 0 Hin)) as Hb.
    apply andb_prop in Hb. destruct Hb as [H0 H1]. apply Z.leb_le in H0; apply Z.leb_le in H1; lia.
  - rewrite nth_overflow by lia. lia.
Qed.

Lemma p16_log1m_part_bounds : forall d,
  0 <= d -> 0 <= p16_log1m_part d <= 32767.
Proof.
  intros d Hd. unfold p16_log1m_part.
  destruct (Z.leb_spec d 0) as [H0|Hpos]; [unfold CODE_MAX16; lia|].
  destruct (Z.leb_spec P16_LOG1M_LUT_N d) as [Hge|Hlt]; [lia|].
  assert (Hall : forallb (fun x => (0 <=? x) && (x <=? 32767)) p16_log1m_lut_vals = true) by (vm_compute; reflexivity).
  destruct (Nat.lt_ge_cases (Z.to_nat d) (length p16_log1m_lut_vals)) as [Hin|Hout].
  - pose proof (proj1 (forallb_forall _ _) Hall _ (nth_In p16_log1m_lut_vals 0 Hin)) as Hb.
    apply andb_prop in Hb. destruct Hb as [H0 H1]. apply Z.leb_le in H0; apply Z.leb_le in H1; lia.
  - rewrite nth_overflow by lia. lia.
Qed.

Lemma land_sign_cases : forall x,
  0 <= x <= U16_MAX ->
  Z.land x P16_SIGN = if code_neg x then P16_SIGN else 0.
Proof.
  intros x Hx. unfold code_neg, P16_SIGN, SIGN16.
  destruct (Z.eqb_spec (Z.land x 32768) 0) as [Hz|Hnz]; simpl.
  - exact Hz.
  - apply Z.bits_inj'; intros n Hn.
    rewrite Z.land_spec.
    destruct (Z.eq_dec n 15) as [->|Hne].
    + change (Z.testbit 32768 15) with true. rewrite andb_true_r.
      destruct (Z.testbit x 15) eqn:Ht; [reflexivity|].
      exfalso. apply Hnz. apply Z.bits_inj'; intros m Hm.
      rewrite Z.land_spec, Z.bits_0.
      destruct (Z.eq_dec m 15) as [->|Hne'].
      * rewrite Ht. reflexivity.
      * replace 32768 with (2 ^ 15) by reflexivity.
        rewrite Z.pow2_bits_false by lia. apply andb_false_r.
    + replace 32768 with (2 ^ 15) by reflexivity.
      rewrite Z.pow2_bits_false by lia. apply andb_false_r.
Qed.

Lemma land_65535_l : forall x, 0 <= x <= 65535 -> Z.land 65535 x = x.
Proof. intros x Hx. rewrite Z.land_comm. apply land_u16_id; unfold U16_MAX; lia. Qed.

Lemma land_65535_l3 : forall x, 0 <= x <= 65535 -> Z.land 65535 (Z.land 65535 (Z.land 65535 x)) = x.
Proof. intros x Hx. rewrite (land_65535_l x Hx), (land_65535_l x Hx), (land_65535_l x Hx). reflexivity. Qed.

Theorem isa_p16_add_equiv : forall a b,
  0 <= a <= U16_MAX -> 0 <= b <= U16_MAX ->
  isa_p16_add_v16 a b = p16_add_z a b.
Proof.
  intros a b Ha Hb.
  unfold isa_p16_add_v16, p16_add_z, p16_combine_ge_z, code_r,
         v16_set1, v16_and, v16_or, v16_xor, v16_andnot, v16_cmpeq,
         v16_min_u16, v16_max_u16, v16_sub, v16_adds_u16, v16_subs_u16,
         v16_lut_log1p, v16_lut_log1m,
         P16_CMAX, P16_SIGN, CODE_MAX16, SIGN16, U16_MAX in *.
  replace (Z.land 32767 65535) with 32767 by reflexivity.
  replace (Z.land 32768 65535) with 32768 by reflexivity.
  replace (Z.land 0 65535) with 0 by reflexivity.
  pose proof (land_cmax_bounds a Ha) as Hra.
  pose proof (land_cmax_bounds b Hb) as Hrb.
  pose proof (land_sign_cases a Ha) as Hsa.
  pose proof (land_sign_cases b Hb) as Hsb.
  unfold P16_CMAX, P16_SIGN, U16_MAX in Hra, Hrb, Hsa, Hsb.
  set (ra := Z.land a 32767) in *.
  set (rb := Z.land b 32767) in *.
  destruct (Z.eqb_spec ra 0) as [Hra0|Hran0].
  - destruct (Z.eqb_spec rb 0) as [Hrb0|Hrbn0].
    + replace (Z.lxor 65535 65535) with 0 by reflexivity.
      rewrite !Z.land_0_l, Z.lor_0_l. reflexivity.
    + replace (Z.lxor 65535 65535) with 0 by reflexivity.
      replace (Z.lxor 0 65535) with 65535 by reflexivity.
      rewrite Z.land_0_l, Z.lor_0_r.
      rewrite (land_65535_l b Hb).
      rewrite (land_65535_l b Hb). reflexivity.
  - destruct (Z.eqb_spec rb 0) as [Hrb0|Hrbn0].
    + replace (Z.lxor 0 65535) with 65535 by reflexivity.
      replace (Z.lxor 65535 65535) with 0 by reflexivity.
      rewrite !Z.land_0_l, Z.lor_0_l, Z.lor_0_r.
      rewrite (land_65535_l a Ha).
      rewrite (land_65535_l a Ha). reflexivity.
    + replace (Z.lxor 0 65535) with 65535 by reflexivity.
      rewrite !Z.land_0_l, !Z.lor_0_l.
      rewrite Hsa, Hsb.
      assert (Hdiff_id : Z.land (Z.max ra rb - Z.min ra rb) 65535 = Z.max ra rb - Z.min ra rb).
      { apply land_u16_id; unfold U16_MAX; lia. }
      rewrite Hdiff_id.
      destruct (Z.leb_spec rb ra) as [Hle|Hgt].
      * replace (Z.max ra rb) with ra by lia.
        replace (Z.min ra rb) with rb by lia.
        rewrite Z.eqb_refl.
        replace (Z.lxor 65535 65535) with 0 by reflexivity.
        rewrite Z.land_0_l, Z.lor_0_r.
        assert (Hsm : Z.land 65535 (if code_neg a then 32768 else 0) = if code_neg a then 32768 else 0).
        { destruct (code_neg a); reflexivity. }
        rewrite Hsm.
        pose proof (p16_log1p_part_bounds (ra - rb) ltac:(lia)) as Hdp.
        pose proof (p16_log1m_part_bounds (ra - rb) ltac:(lia)) as Hdm.
        destruct (code_neg a) eqn:Hna; destruct (code_neg b) eqn:Hnb; cbn [Bool.eqb negb andb];
          try (replace (32768 =? 32768) with true by reflexivity);
          try (replace (0 =? 0) with true by reflexivity);
          try (replace (32768 =? 0) with false by reflexivity);
          try (replace (0 =? 32768) with false by reflexivity);
          try (replace (Z.lxor 65535 65535) with 0 by reflexivity);
          try (replace (Z.lxor 0 65535) with 65535 by reflexivity);
          rewrite ?Z.land_0_l, ?Z.lor_0_l, ?Z.lor_0_r.
        -- (* true, true *)
           assert (Hr1 : Z.land 65535 (Z.min 32767 (Z.min 65535 (ra + p16_log1p_part (ra - rb)))) =
                         Z.min 32767 (ra + p16_log1p_part (ra - rb))).
           { rewrite Z.land_comm. replace (Z.min 65535 (ra + p16_log1p_part (ra - rb))) with (ra + p16_log1p_part (ra - rb)) by lia.
             apply land_u16_id; unfold U16_MAX; lia. }
           rewrite Hr1.
           destruct (Z.eqb_spec (Z.min 32767 (ra + p16_log1p_part (ra - rb))) 0); [lia|].
           replace (Z.lxor 0 65535) with 65535 by reflexivity.
           destruct (Z.leb_spec 2848 (ra - rb)) as [Hbig|Hsm'].
           ++ assert (H0 : p16_log1p_part (ra - rb) = 0) by (unfold p16_log1p_part, P16_LOG1P_LUT_N; destruct (Z.leb_spec 2826 (ra - rb)); lia).
              rewrite H0. replace (Z.min 32767 (ra + 0)) with ra by lia.
              pose proof (lor_sign_r_bounds 32768 ra ltac:(unfold P16_SIGN; right; reflexivity) ltac:(unfold P16_CMAX; lia)) as Hlor.
              unfold U16_MAX in Hlor. rewrite !(land_65535_l _ Hlor). reflexivity.
           ++ replace (Z.min 32767 (ra + p16_log1p_part (ra - rb))) with
                (if 32767 <? ra + p16_log1p_part (ra - rb) then 32767 else ra + p16_log1p_part (ra - rb)) by (destruct (Z.ltb_spec 32767 (ra + p16_log1p_part (ra - rb))); lia).
              set (ro := if 32767 <? ra + p16_log1p_part (ra - rb) then 32767 else ra + p16_log1p_part (ra - rb)).
              assert (Hro : 0 <= ro <= 32767) by (unfold ro; destruct (Z.ltb_spec 32767 (ra + p16_log1p_part (ra - rb))); lia).
              pose proof (lor_sign_r_bounds 32768 ro ltac:(unfold P16_SIGN; right; reflexivity) ltac:(unfold P16_CMAX; lia)) as Hlor.
              unfold U16_MAX in Hlor. rewrite !(land_65535_l _ Hlor). reflexivity.
        -- (* true, false *)
           assert (Hr1 : Z.land 65535 (Z.max 0 (ra - p16_log1m_part (ra - rb))) = Z.max 0 (ra - p16_log1m_part (ra - rb))).
           { rewrite Z.land_comm. apply land_u16_id; unfold U16_MAX; lia. }
           rewrite Hr1.
           destruct (Z.eqb_spec (ra - rb) 0) as [Hdeq|Hdneq].
           ++ rewrite Hdeq. change (p16_log1m_part 0) with 32767.
              replace (Z.max 0 (ra - 32767)) with 0 by lia.
              replace (0 =? 0) with true by reflexivity.
              replace (Z.lxor 65535 65535) with 0 by reflexivity.
              rewrite !Z.land_0_l, !Z.land_0_r. reflexivity.
           ++ destruct (Z.leb_spec 2848 (ra - rb)) as [Hbig|Hsm'].
              ** assert (H0 : p16_log1m_part (ra - rb) = 0) by (unfold p16_log1m_part, P16_LOG1M_LUT_N; destruct (Z.leb_spec (ra - rb) 0); [lia|]; destruct (Z.leb_spec 2826 (ra - rb)); lia).
                 rewrite H0. replace (Z.max 0 (ra - 0)) with ra by lia.
                 destruct (Z.eqb_spec ra 0); [lia|].
                 replace (Z.lxor 0 65535) with 65535 by reflexivity.
                 pose proof (lor_sign_r_bounds 32768 ra ltac:(unfold P16_SIGN; right; reflexivity) ltac:(unfold P16_CMAX; lia)) as Hlor.
                 unfold U16_MAX in Hlor. rewrite !(land_65535_l _ Hlor). reflexivity.
              ** destruct (Z.leb_spec (ra - p16_log1m_part (ra - rb)) 0) as [Hle0|Hgt0].
                 --- replace (Z.max 0 (ra - p16_log1m_part (ra - rb))) with 0 by lia.
                     replace (0 =? 0) with true by reflexivity.
                     replace (Z.lxor 65535 65535) with 0 by reflexivity.
                     rewrite !Z.land_0_l, !Z.land_0_r. reflexivity.
                 --- replace (Z.max 0 (ra - p16_log1m_part (ra - rb))) with (ra - p16_log1m_part (ra - rb)) by lia.
                     destruct (Z.eqb_spec (ra - p16_log1m_part (ra - rb)) 0); [lia|].
                     replace (Z.lxor 0 65535) with 65535 by reflexivity.
                     pose proof (lor_sign_r_bounds 32768 (ra - p16_log1m_part (ra - rb)) ltac:(unfold P16_SIGN; right; reflexivity) ltac:(unfold P16_CMAX; lia)) as Hlor.
                     unfold U16_MAX in Hlor. rewrite !(land_65535_l _ Hlor). reflexivity.
        -- (* false, true *)
           assert (Hr1 : Z.land 65535 (Z.max 0 (ra - p16_log1m_part (ra - rb))) = Z.max 0 (ra - p16_log1m_part (ra - rb))).
           { rewrite Z.land_comm. apply land_u16_id; unfold U16_MAX; lia. }
           rewrite Hr1, ?Z.lor_0_l.
           destruct (Z.eqb_spec (ra - rb) 0) as [Hdeq|Hdneq].
           ++ rewrite Hdeq. change (p16_log1m_part 0) with 32767.
              replace (Z.max 0 (ra - 32767)) with 0 by lia.
              replace (0 =? 0) with true by reflexivity.
              replace (Z.lxor 65535 65535) with 0 by reflexivity.
              rewrite !Z.land_0_l, !Z.land_0_r. reflexivity.
           ++ destruct (Z.leb_spec 2848 (ra - rb)) as [Hbig|Hsm'].
              ** assert (H0 : p16_log1m_part (ra - rb) = 0) by (unfold p16_log1m_part, P16_LOG1M_LUT_N; destruct (Z.leb_spec (ra - rb) 0); [lia|]; destruct (Z.leb_spec 2826 (ra - rb)); lia).
                 rewrite H0. replace (Z.max 0 (ra - 0)) with ra by lia.
                 destruct (Z.eqb_spec ra 0); [lia|].
                 replace (Z.lxor 0 65535) with 65535 by reflexivity.
                 apply land_65535_l3; lia.
              ** destruct (Z.leb_spec (ra - p16_log1m_part (ra - rb)) 0) as [Hle0|Hgt0].
                 --- replace (Z.max 0 (ra - p16_log1m_part (ra - rb))) with 0 by lia.
                     replace (0 =? 0) with true by reflexivity.
                     replace (Z.lxor 65535 65535) with 0 by reflexivity.
                     rewrite !Z.land_0_l, !Z.land_0_r. reflexivity.
                 --- replace (Z.max 0 (ra - p16_log1m_part (ra - rb))) with (ra - p16_log1m_part (ra - rb)) by lia.
                     destruct (Z.eqb_spec (ra - p16_log1m_part (ra - rb)) 0); [lia|].
                     replace (Z.lxor 0 65535) with 65535 by reflexivity.
                     apply land_65535_l3; lia.
        -- (* false, false *)
           assert (Hr1 : Z.land 65535 (Z.min 32767 (Z.min 65535 (ra + p16_log1p_part (ra - rb)))) =
                         Z.min 32767 (ra + p16_log1p_part (ra - rb))).
           { rewrite Z.land_comm. replace (Z.min 65535 (ra + p16_log1p_part (ra - rb))) with (ra + p16_log1p_part (ra - rb)) by lia.
             apply land_u16_id; unfold U16_MAX; lia. }
           rewrite Hr1, ?Z.lor_0_l.
           destruct (Z.eqb_spec (Z.min 32767 (ra + p16_log1p_part (ra - rb))) 0); [lia|].
           replace (Z.lxor 0 65535) with 65535 by reflexivity.
           destruct (Z.leb_spec 2848 (ra - rb)) as [Hbig|Hsm'].
           ++ assert (H0 : p16_log1p_part (ra - rb) = 0) by (unfold p16_log1p_part, P16_LOG1P_LUT_N; destruct (Z.leb_spec 2826 (ra - rb)); lia).
              rewrite H0. replace (Z.min 32767 (ra + 0)) with ra by lia.
              apply land_65535_l3; lia.
           ++ replace (Z.min 32767 (ra + p16_log1p_part (ra - rb))) with
                (if 32767 <? ra + p16_log1p_part (ra - rb) then 32767 else ra + p16_log1p_part (ra - rb)) by (destruct (Z.ltb_spec 32767 (ra + p16_log1p_part (ra - rb))); lia).
              set (ro := if 32767 <? ra + p16_log1p_part (ra - rb) then 32767 else ra + p16_log1p_part (ra - rb)).
              assert (Hro : 0 <= ro <= 65535) by (unfold ro; destruct (Z.ltb_spec 32767 (ra + p16_log1p_part (ra - rb))); lia).
              apply land_65535_l3; lia.
      * (* rb > ra *)
        replace (Z.max ra rb) with rb by lia.
        replace (Z.min ra rb) with ra by lia.
        destruct (Z.eqb_spec rb ra); [lia|].
        replace (Z.lxor 0 65535) with 65535 by reflexivity.
        rewrite Z.land_0_l, Z.lor_0_l.
        assert (Hsm : Z.land 65535 (if code_neg b then 32768 else 0) = if code_neg b then 32768 else 0).
        { destruct (code_neg b); reflexivity. }
        rewrite Hsm.
        pose proof (p16_log1p_part_bounds (rb - ra) ltac:(lia)) as Hdp.
        pose proof (p16_log1m_part_bounds (rb - ra) ltac:(lia)) as Hdm.
        destruct (code_neg a) eqn:Hna; destruct (code_neg b) eqn:Hnb; cbn [Bool.eqb negb andb];
          try (replace (32768 =? 32768) with true by reflexivity);
          try (replace (0 =? 0) with true by reflexivity);
          try (replace (32768 =? 0) with false by reflexivity);
          try (replace (0 =? 32768) with false by reflexivity);
          try (replace (Z.lxor 65535 65535) with 0 by reflexivity);
          try (replace (Z.lxor 0 65535) with 65535 by reflexivity);
          rewrite ?Z.land_0_l, ?Z.lor_0_l, ?Z.lor_0_r.
        -- (* true, true *)
           assert (Hr1 : Z.land 65535 (Z.min 32767 (Z.min 65535 (rb + p16_log1p_part (rb - ra)))) =
                         Z.min 32767 (rb + p16_log1p_part (rb - ra))).
           { rewrite Z.land_comm. replace (Z.min 65535 (rb + p16_log1p_part (rb - ra))) with (rb + p16_log1p_part (rb - ra)) by lia.
             apply land_u16_id; unfold U16_MAX; lia. }
           rewrite Hr1.
           destruct (Z.eqb_spec (Z.min 32767 (rb + p16_log1p_part (rb - ra))) 0); [lia|].
           replace (Z.lxor 0 65535) with 65535 by reflexivity.
           destruct (Z.leb_spec 2848 (rb - ra)) as [Hbig|Hsm'].
           ++ assert (H0 : p16_log1p_part (rb - ra) = 0) by (unfold p16_log1p_part, P16_LOG1P_LUT_N; destruct (Z.leb_spec 2826 (rb - ra)); lia).
              rewrite H0. replace (Z.min 32767 (rb + 0)) with rb by lia.
              pose proof (lor_sign_r_bounds 32768 rb ltac:(unfold P16_SIGN; right; reflexivity) ltac:(unfold P16_CMAX; lia)) as Hlor.
              unfold U16_MAX in Hlor. rewrite !(land_65535_l _ Hlor). reflexivity.
           ++ replace (Z.min 32767 (rb + p16_log1p_part (rb - ra))) with
                (if 32767 <? rb + p16_log1p_part (rb - ra) then 32767 else rb + p16_log1p_part (rb - ra)) by (destruct (Z.ltb_spec 32767 (rb + p16_log1p_part (rb - ra))); lia).
              set (ro := if 32767 <? rb + p16_log1p_part (rb - ra) then 32767 else rb + p16_log1p_part (rb - ra)).
              assert (Hro : 0 <= ro <= 32767) by (unfold ro; destruct (Z.ltb_spec 32767 (rb + p16_log1p_part (rb - ra))); lia).
              pose proof (lor_sign_r_bounds 32768 ro ltac:(unfold P16_SIGN; right; reflexivity) ltac:(unfold P16_CMAX; lia)) as Hlor.
              unfold U16_MAX in Hlor. rewrite !(land_65535_l _ Hlor). reflexivity.
        -- (* true, false *)
           assert (Hr1 : Z.land 65535 (Z.max 0 (rb - p16_log1m_part (rb - ra))) = Z.max 0 (rb - p16_log1m_part (rb - ra))).
           { rewrite Z.land_comm. apply land_u16_id; unfold U16_MAX; lia. }
           rewrite Hr1, ?Z.lor_0_l.
           destruct (Z.eqb_spec (rb - ra) 0); [lia|].
           destruct (Z.leb_spec 2848 (rb - ra)) as [Hbig|Hsm'].
           ++ assert (H0 : p16_log1m_part (rb - ra) = 0) by (unfold p16_log1m_part, P16_LOG1M_LUT_N; destruct (Z.leb_spec (rb - ra) 0); [lia|]; destruct (Z.leb_spec 2826 (rb - ra)); lia).
              rewrite H0. replace (Z.max 0 (rb - 0)) with rb by lia.
              destruct (Z.eqb_spec rb 0); [lia|].
              replace (Z.lxor 0 65535) with 65535 by reflexivity.
              apply land_65535_l3; lia.
           ++ destruct (Z.leb_spec (rb - p16_log1m_part (rb - ra)) 0) as [Hle0|Hgt0].
              ** replace (Z.max 0 (rb - p16_log1m_part (rb - ra))) with 0 by lia.
                 replace (0 =? 0) with true by reflexivity.
                 replace (Z.lxor 65535 65535) with 0 by reflexivity.
                 rewrite !Z.land_0_l, !Z.land_0_r. reflexivity.
              ** replace (Z.max 0 (rb - p16_log1m_part (rb - ra))) with (rb - p16_log1m_part (rb - ra)) by lia.
                 destruct (Z.eqb_spec (rb - p16_log1m_part (rb - ra)) 0); [lia|].
                 replace (Z.lxor 0 65535) with 65535 by reflexivity.
                 apply land_65535_l3; lia.
        -- (* false, true *)
           assert (Hr1 : Z.land 65535 (Z.max 0 (rb - p16_log1m_part (rb - ra))) = Z.max 0 (rb - p16_log1m_part (rb - ra))).
           { rewrite Z.land_comm. apply land_u16_id; unfold U16_MAX; lia. }
           rewrite Hr1.
           destruct (Z.eqb_spec (rb - ra) 0); [lia|].
           destruct (Z.leb_spec 2848 (rb - ra)) as [Hbig|Hsm'].
           ++ assert (H0 : p16_log1m_part (rb - ra) = 0) by (unfold p16_log1m_part, P16_LOG1M_LUT_N; destruct (Z.leb_spec (rb - ra) 0); [lia|]; destruct (Z.leb_spec 2826 (rb - ra)); lia).
              rewrite H0. replace (Z.max 0 (rb - 0)) with rb by lia.
              destruct (Z.eqb_spec rb 0); [lia|].
              replace (Z.lxor 0 65535) with 65535 by reflexivity.
              pose proof (lor_sign_r_bounds 32768 rb ltac:(unfold P16_SIGN; right; reflexivity) ltac:(unfold P16_CMAX; lia)) as Hlor.
              unfold U16_MAX in Hlor. rewrite !(land_65535_l _ Hlor). reflexivity.
           ++ destruct (Z.leb_spec (rb - p16_log1m_part (rb - ra)) 0) as [Hle0|Hgt0].
              ** replace (Z.max 0 (rb - p16_log1m_part (rb - ra))) with 0 by lia.
                 replace (0 =? 0) with true by reflexivity.
                 replace (Z.lxor 65535 65535) with 0 by reflexivity.
                 rewrite !Z.land_0_l, !Z.land_0_r. reflexivity.
              ** replace (Z.max 0 (rb - p16_log1m_part (rb - ra))) with (rb - p16_log1m_part (rb - ra)) by lia.
                 destruct (Z.eqb_spec (rb - p16_log1m_part (rb - ra)) 0); [lia|].
                 replace (Z.lxor 0 65535) with 65535 by reflexivity.
                 pose proof (lor_sign_r_bounds 32768 (rb - p16_log1m_part (rb - ra)) ltac:(unfold P16_SIGN; right; reflexivity) ltac:(unfold P16_CMAX; lia)) as Hlor.
                 unfold U16_MAX in Hlor. rewrite !(land_65535_l _ Hlor). reflexivity.
        -- (* false, false *)
           assert (Hr1 : Z.land 65535 (Z.min 32767 (Z.min 65535 (rb + p16_log1p_part (rb - ra)))) =
                         Z.min 32767 (rb + p16_log1p_part (rb - ra))).
           { rewrite Z.land_comm. replace (Z.min 65535 (rb + p16_log1p_part (rb - ra))) with (rb + p16_log1p_part (rb - ra)) by lia.
             apply land_u16_id; unfold U16_MAX; lia. }
           rewrite Hr1, ?Z.lor_0_l.
           destruct (Z.eqb_spec (Z.min 32767 (rb + p16_log1p_part (rb - ra))) 0); [lia|].
           replace (Z.lxor 0 65535) with 65535 by reflexivity.
           destruct (Z.leb_spec 2848 (rb - ra)) as [Hbig|Hsm'].
           ++ assert (H0 : p16_log1p_part (rb - ra) = 0) by (unfold p16_log1p_part, P16_LOG1P_LUT_N; destruct (Z.leb_spec 2826 (rb - ra)); lia).
              rewrite H0. replace (Z.min 32767 (rb + 0)) with rb by lia.
              apply land_65535_l3; lia.
           ++ replace (Z.min 32767 (rb + p16_log1p_part (rb - ra))) with
                (if 32767 <? rb + p16_log1p_part (rb - ra) then 32767 else rb + p16_log1p_part (rb - ra)) by (destruct (Z.ltb_spec 32767 (rb + p16_log1p_part (rb - ra))); lia).
              set (ro := if 32767 <? rb + p16_log1p_part (rb - ra) then 32767 else rb + p16_log1p_part (rb - ra)).
              assert (Hro : 0 <= ro <= 65535) by (unfold ro; destruct (Z.ltb_spec 32767 (rb + p16_log1p_part (rb - ra))); lia).
              apply land_65535_l3; lia.
Qed.

Theorem isa_p16_sub_equiv : forall a b,
  0 <= a <= U16_MAX -> 0 <= b <= U16_MAX ->
  isa_p16_sub_v16 a b = p16_sub_z a b.
Proof.
  intros a b Ha Hb. unfold isa_p16_sub_v16, p16_sub_z.
  rewrite isa_p16_neg_equiv by assumption.
  apply isa_p16_add_equiv; [assumption|].
  unfold p16_neg, code_r, SIGN16, CODE_MAX16 in *.
  destruct (Z.land b 32767 =? 0); [unfold U16_MAX; lia |].
  pose proof (land_u16_id b Hb) as Hbid. unfold U16_MAX in Hbid. rewrite Hbid.
  apply lxor_u16_bounds; [exact Hb | unfold U16_MAX; lia].
Qed.

Theorem isa_mant_poly3_equiv : forall k,
  0 <= k < 256 ->
  isa_mant_poly3_v32 k = mant_poly3 k.
Proof.
  intros k Hk.
  unfold isa_mant_poly3_v32, mant_poly3, v32_set1, v32_add, v32_mullo, v32_srai.
  rewrite !Z.shiftr_div_pow2 by lia.
  change (2 ^ 8) with 256. reflexivity.
Qed.

Theorem isa_scale_down_binexp_equiv : forall s d,
  isa_scale_down_binexp_v32 s d = scale_down_binexp s d.
Proof.
  intros s d.
  unfold isa_scale_down_binexp_v32, scale_down_binexp,
         v32_set1, v32_mullo, v32_srai, v32_and, v32_cmpgt, v32_select,
         PTLF_CUTOFF_Z.
  destruct (Z.ltb_spec d 0) as [Hneg|Hnn]; [reflexivity|].
  destruct (Z.leb_spec 14 d) as [Hhi|Hlo].
  - destruct (Z.ltb_spec 13 d); [reflexivity | lia].
  - destruct (Z.ltb_spec 13 d); [lia|].
    assert (Hb : forall n, 0 <= n -> ((Z.land d (2 ^ n) =? 0) = negb (Z.testbit d n))).
    { intros n Hn. destruct (Z.eqb_spec (Z.land d (2 ^ n)) 0) as [Hz|Hnz].
      - destruct (Z.testbit d n) eqn:Ht; [|reflexivity].
        exfalso. pose proof (f_equal (fun z => Z.testbit z n) Hz) as Hn'.
        cbv beta in Hn'. rewrite Z.land_spec, Z.bits_0, Ht, Z.pow2_bits_true in Hn' by lia. discriminate.
      - destruct (Z.testbit d n) eqn:Ht; [reflexivity|].
        exfalso. apply Hnz. apply Z.bits_inj'; intros m Hm.
        rewrite Z.land_spec, Z.bits_0.
        destruct (Z.eq_dec m n) as [->|Hne].
        + rewrite Ht. reflexivity.
        + rewrite Z.pow2_bits_false by lia. apply andb_false_r. }
    pose proof (Hb 0 ltac:(lia)) as Hb0. change (2 ^ 0) with 1 in Hb0.
    pose proof (Hb 1 ltac:(lia)) as Hb1. change (2 ^ 1) with 2 in Hb1.
    pose proof (Hb 2 ltac:(lia)) as Hb2. change (2 ^ 2) with 4 in Hb2.
    pose proof (Hb 3 ltac:(lia)) as Hb3. change (2 ^ 3) with 8 in Hb3.
    rewrite Hb0, Hb1, Hb2, Hb3.
    destruct (Z.testbit d 0), (Z.testbit d 1), (Z.testbit d 2), (Z.testbit d 3); reflexivity.
Qed.

Theorem isa_rot32_quant_mag_equiv : forall abs_x rec,
  isa_rot32_quant_mag_v32 abs_x rec = rot32_quant_mag abs_x rec.
Proof.
  intros abs_x rec.
  unfold isa_rot32_quant_mag_v32, rot32_quant_mag,
         v32_set1, v32_min, v32_srai, v32_add, v32_mullo.
  reflexivity.
Qed.

Theorem isa_acc_norm1_equiv : forall sum q,
  (isa_acc_norm1_sum_v32 sum, isa_acc_norm1_q_v32 sum q) = acc_norm1 sum q.
Proof.
  intros sum q.
  unfold isa_acc_norm1_sum_v32, isa_acc_norm1_q_v32, acc_norm1,
         v32_set1, v32_abs, v32_cmpgt, v32_select, v32_srai, v32_mullo, v32_add.
  destruct (Z.ltb_spec 1048575 (Z.abs sum)); destruct (Z.leb_spec 1048576 (Z.abs sum));
    try lia; reflexivity.
Qed.

Theorem isa_m32_mixed_rel_prod_equiv : forall Bw Ba (neg_w neg_a : bool) jw ja,
  2 <= Bw <= 7 -> 2 <= Ba <= 7 ->
  0 <= jw <= m32_levels Bw -> 0 <= ja <= m32_levels Ba ->
  let qw := (if neg_w then 128 else 0) + jw in
  let qa := (if neg_a then 128 else 0) + ja in
  isa_m32_mixed_rel_prod_v16
    (m32_levels Bw) (m32_stride Bw) (m32_levels Ba) (m32_stride Ba) qw qa =
  m32_mixed_rel_prod Bw Ba (mk_m32_elem neg_w jw) (mk_m32_elem neg_a ja).
Proof.
  intros Bw Ba neg_w neg_a jw ja HBw HBa Hjw Hja qw qa.
  assert (Hlw : 3 <= m32_levels Bw <= 127 /\ 16 <= m32_stride Bw <= 512 /\ m32_levels Bw * m32_stride Bw <= 2032).
  { unfold m32_levels, m32_stride, M32_T2_STEP.
    assert (Bw = 2 \/ Bw = 3 \/ Bw = 4 \/ Bw = 5 \/ Bw = 6 \/ Bw = 7) as Hc by lia.
    destruct Hc as [->|[->|[->|[->|[->| ->]]]]]; simpl; lia. }
  assert (Hla : 3 <= m32_levels Ba <= 127 /\ 16 <= m32_stride Ba <= 512 /\ m32_levels Ba * m32_stride Ba <= 2032).
  { unfold m32_levels, m32_stride, M32_T2_STEP.
    assert (Ba = 2 \/ Ba = 3 \/ Ba = 4 \/ Ba = 5 \/ Ba = 6 \/ Ba = 7) as Hc by lia.
    destruct Hc as [->|[->|[->|[->|[->| ->]]]]]; simpl; lia. }
  assert (Hjqw : Z.land qw 127 = jw).
  { unfold qw. replace 127 with (Z.ones 7) by reflexivity.
    rewrite Z.land_ones by lia. change (2 ^ 7) with 128.
    destruct neg_w; [rewrite Z.add_comm; replace (jw + 128) with (jw + 1 * 128) by lia; rewrite Z.mod_add by lia | rewrite Z.add_0_l];
      apply Z.mod_small; lia. }
  assert (Hjqa : Z.land qa 127 = ja).
  { unfold qa. replace 127 with (Z.ones 7) by reflexivity.
    rewrite Z.land_ones by lia. change (2 ^ 7) with 128.
    destruct neg_a; [rewrite Z.add_comm; replace (ja + 128) with (ja + 1 * 128) by lia; rewrite Z.mod_add by lia | rewrite Z.add_0_l];
      apply Z.mod_small; lia. }
  unfold isa_m32_mixed_rel_prod_v16, m32_mixed_rel_prod, mask_pos, bselect,
         v16_set1, v16_and, v16_or, v16_xor, v16_andnot, v16_cmpeq,
         v16_mullo, v16_subs_u16, v16_adds_u16, v16_max_u16, v16_slli,
         P16_BIAS, BIAS16, SIGN16, U16_MAX in *.
  simpl m32_mag; simpl m32_neg.
  replace (Z.land 127 65535) with 127 by reflexivity.
  replace (Z.land 128 65535) with 128 by reflexivity.
  replace (Z.land 16384 65535) with 16384 by reflexivity.
  replace (Z.land 1 65535) with 1 by reflexivity.
  replace (Z.land 0 65535) with 0 by reflexivity.
  rewrite Hjqw, Hjqa.
  destruct (Z.eqb_spec jw 0) as [->|Hjw_nz]; destruct (Z.eqb_spec ja 0) as [->|Hja_nz]; cbn [Z.b2z].
  - reflexivity.
  - reflexivity.
  - destruct (Z.ltb_spec 0 jw); [|lia]. cbn [Z.b2z]. rewrite Z.mul_0_r, Z.mul_0_l. reflexivity.
  - destruct (Z.ltb_spec 0 jw); [|lia]. destruct (Z.ltb_spec 0 ja); [|lia].
    cbn [Z.b2z].
    assert (Hdw : 0 <= (m32_levels Bw - jw) * m32_stride Bw <= 2032) by nia.
    assert (Hda : 0 <= (m32_levels Ba - ja) * m32_stride Ba <= 2032) by nia.
    replace (Z.max 0 (m32_levels Bw - jw)) with (m32_levels Bw - jw) by lia.
    replace (Z.max 0 (m32_levels Ba - ja)) with (m32_levels Ba - ja) by lia.
    pose proof (land_u16_id ((m32_levels Bw - jw) * m32_stride Bw) ltac:(unfold U16_MAX; lia)) as Hdw_u.
    pose proof (land_u16_id ((m32_levels Ba - ja) * m32_stride Ba) ltac:(unfold U16_MAX; lia)) as Hda_u.
    unfold U16_MAX in Hdw_u, Hda_u. rewrite Hdw_u, Hda_u.
    set (dw := (m32_levels Bw - jw) * m32_stride Bw) in *.
    set (da := (m32_levels Ba - ja) * m32_stride Ba) in *.
    replace (Z.min 65535 (dw + da)) with (dw + da) by lia.
    replace (Z.max 0 (16384 - (dw + da))) with (16384 - (dw + da)) by lia.
    replace (Z.max 1 (16384 - (dw + da))) with (16384 - (dw + da)) by lia.
    destruct (Z.leb_spec 1 (16384 - (dw + da))); [|lia].
    cbn [Z.b2z].
    assert (Hbit7 : forall (neg : bool) j, 0 <= j <= 127 -> Z.testbit ((if neg then 128 else 0) + j) 7 = neg).
    { intros neg j Hj.
      replace 7 with (0 + 7) by reflexivity. rewrite <- Z.shiftr_spec by lia.
      rewrite Z.shiftr_div_pow2 by lia. change (2 ^ 7) with 128.
      destruct neg.
      - replace ((128 + j) / 128) with 1 by (apply Z.div_unique with j; lia). reflexivity.
      - rewrite Z.add_0_l, Z.div_small by lia. reflexivity. }
    assert (Hs : Z.land (Z.shiftl (Z.land (Z.lxor qw qa) 128) 8) 65535 =
                 if xorb neg_w neg_a then 32768 else 0).
    { assert (Hl : Z.land (Z.lxor qw qa) 128 = if xorb neg_w neg_a then 128 else 0).
      { apply Z.bits_inj'; intros m Hm. rewrite Z.land_spec.
        destruct (Z.eq_dec m 7) as [->|Hne].
        - rewrite Z.lxor_spec. change (Z.testbit 128 7) with true. rewrite andb_true_r.
          unfold qw, qa. rewrite !Hbit7 by lia. destruct (xorb neg_w neg_a); reflexivity.
        - replace 128 with (2 ^ 7) by reflexivity. rewrite Z.pow2_bits_false by lia.
          rewrite andb_false_r. destruct (xorb neg_w neg_a).
          + symmetry. apply Z.pow2_bits_false; lia.
          + symmetry. apply Z.bits_0. }
      rewrite Hl. destruct (xorb neg_w neg_a); reflexivity. }
    rewrite Hs.
    replace (Z.lor 0 0) with 0 by reflexivity.
    replace (Z.lxor 0 65535) with 65535 by reflexivity.
    rewrite Z.land_comm.
    replace (1 * (16384 - (dw + da)) + (1 - 1) * 1) with (16384 - (dw + da)) by lia.
    destruct (xorb neg_w neg_a); cbn [Z.b2z].
    + change 65535 with U16_MAX.
      replace (1 * 1 * (1 * Z.lor 32768 (16384 - (dw + da)) + (1 - 1) * (16384 - (dw + da))))
        with (Z.lor 32768 (16384 - (dw + da))) by lia.
      apply land_u16_id. apply lor_sign_r_bounds; unfold P16_SIGN, P16_CMAX; [right; reflexivity | lia].
    + rewrite Z.lor_0_l. change 65535 with U16_MAX.
      replace (1 * 1 * (0 * Z.lor 32768 (16384 - (dw + da)) + (1 - 0) * (16384 - (dw + da))))
        with (16384 - (dw + da)) by lia.
      apply land_u16_id; unfold U16_MAX; lia.
Qed.

Theorem isa_m_quant_lin_mag_v32_equiv : forall lvls abs_x rec,
  isa_m_quant_lin_mag_v32 lvls abs_x rec = m_quant_lin_mag_rec lvls abs_x rec.
Proof.
  intros lvls abs_x rec. reflexivity.
Qed.

Theorem isa_m_comb_scale_v16_equiv : forall w_rel x_rel,
  0 <= w_rel <= 7534 -> 0 <= x_rel <= 7534 ->
  isa_m_comb_scale_v16 w_rel x_rel = m_mulhrs_s16 w_rel x_rel.
Proof.
  intros w_rel x_rel Hw Hx.
  pose proof (m_mulhrs_q12_bounds w_rel x_rel Hw Hx) as Hb.
  unfold isa_m_comb_scale_v16, v16_and, v16_set1, v16_mulhrs_s16, m_mulhrs_s16, U16_MAX in *.
  replace (Z.land 65535 65535) with U16_MAX by reflexivity.
  apply land_u16_id. unfold U16_MAX. lia.
Qed.

Theorem isa_m_rel_scale_v32_equiv : forall q_max_u c,
  0 <= c <= U16_MAX ->
  isa_m_rel_scale_v32 q_max_u c = m_rel_scale_q12 q_max_u c.
Proof.
  intros q_max_u c Hc.
  unfold isa_m_rel_scale_v32, m_rel_scale_q12, code_r, P16_CMAX, CODE_MAX16,
         v32_and, v32_set1, v32_sub, v32_srai, v32_slli, v32_select, v32_cmpgt.
  pose proof (land_cmax_bounds c Hc) as Hr. unfold P16_CMAX in Hr.
  set (r := Z.land c 32767) in *.
  assert (Hk : 0 <= Z.land r 255 < 256).
  { replace 255 with (Z.ones 8) by reflexivity.
    rewrite Z.land_ones by lia. apply Z.mod_pos_bound; lia. }
  rewrite isa_mant_poly3_equiv by exact Hk.
  rewrite isa_scale_down_binexp_equiv.
  destruct (Z.eq_dec r 0) as [->|Hnz].
  - reflexivity.
  - replace (r =? 0) with false by (symmetry; apply Z.eqb_neq; exact Hnz).
    replace (0 <? r) with true by (symmetry; apply Z.ltb_lt; lia).
    reflexivity.
Qed.

Fixpoint check_isa_m9_to_i8 (n : nat) : bool :=
  match n with
  | O => true
  | S n' =>
      let m := Z.of_nat n' in
      let pos_ok := (isa_m9_to_i8_v16 m =? m_lin_i8_from_m9 m) in
      let neg_in := Z.land (- m) U16_MAX in
      let neg_exp := Z.land (- m_lin_i8_from_m9 m) U16_MAX in
      let neg_ok := (isa_m9_to_i8_v16 neg_in =? neg_exp) in
      pos_ok && neg_ok && check_isa_m9_to_i8 n'
  end.

Lemma check_isa_m9_to_i8_ok : check_isa_m9_to_i8 512 = true.
Proof. vm_compute. reflexivity. Qed.

Lemma check_isa_m9_to_i8_sound : forall n m,
  check_isa_m9_to_i8 n = true ->
  0 <= m < Z.of_nat n ->
  isa_m9_to_i8_v16 m = m_lin_i8_from_m9 m /\
  isa_m9_to_i8_v16 (Z.land (- m) U16_MAX) = Z.land (- m_lin_i8_from_m9 m) U16_MAX.
Proof.
  induction n as [| n' IH]; intros m Hchk Hm; [lia|].
  simpl in Hchk.
  apply andb_prop in Hchk. destruct Hchk as [H1 Hrest].
  apply andb_prop in H1. destruct H1 as [Hpos Hneg].
  destruct (Z.eq_dec m (Z.of_nat n')) as [->|Hne].
  - apply Z.eqb_eq in Hpos. apply Z.eqb_eq in Hneg. split; assumption.
  - apply IH; [exact Hrest | lia].
Qed.

Theorem isa_m9_to_i8_v16_equiv : forall mag,
  0 <= mag <= 511 ->
  isa_m9_to_i8_v16 mag = m_lin_i8_from_m9 mag /\
  isa_m9_to_i8_v16 (Z.land (- mag) U16_MAX) = Z.land (- m_lin_i8_from_m9 mag) U16_MAX.
Proof.
  intros mag Hmag.
  apply (check_isa_m9_to_i8_sound 512 mag check_isa_m9_to_i8_ok). lia.
Qed.

Theorem isa_m_quant_signed_v32_equiv : forall lvls x rec,
  let mag := m_quant_lin_mag_rec lvls (Z.abs x) rec in
  isa_m_quant_signed_v32 lvls x rec = (if x <? 0 then - mag else mag).
Proof.
  intros lvls x rec mag.
  unfold isa_m_quant_signed_v32, mag, v32_abs, v32_select, v32_cmpgt, v32_sub, v32_set1.
  rewrite isa_m_quant_lin_mag_v32_equiv.
  destruct (x <? 0); simpl; lia.
Qed.

(* No int16 saturation in vpmaddubsw for m7/m5/m3 (127 x 127): 2 * 127 * 127 = 32258 <= 32767 *)
Theorem isa_m_q8_vpmaddubsw_no_sat : forall a0 a1 b0 b1,
  0 <= a0 <= 127 -> 0 <= a1 <= 127 ->
  -127 <= b0 <= 127 -> -127 <= b1 <= 127 ->
  -32768 <= a0 * b0 + a1 * b1 <= 32767.
Proof.
  intros a0 a1 b0 b1 Ha0 Ha1 Hb0 Hb1. nia.
Qed.

(* No int32 overflow across 16 blocks of m7/m5/m3 (512 columns) without inner-loop shifts *)
Theorem isa_m_q8_chunk16_no_overflow_i8 : forall k acc quad_sum sc,
  0 <= k < 16 ->
  Z.abs acc <= k * 111741712 ->
  Z.abs quad_sum <= 4 * 127 * 127 ->
  0 <= sc <= 1732 ->
  Z.abs (isa_m_q8_mac_lane_v32 acc quad_sum sc) <= (k + 1) * 111741712 /\
  (k + 1) * 111741712 <= 2147483647.
Proof.
  intros k acc quad_sum sc Hk Hacc Hq Hsc.
  unfold isa_m_q8_mac_lane_v32, v32_add, v32_mullo.
  assert (Hp : Z.abs (quad_sum * sc) <= 111741712) by nia.
  split; lia.
Qed.

(* Exact equivalence of SIMD Mersenne Horner polynomial unpackers across odd {m9, m7, m5, m3} *)
Theorem isa_mpoly_unpack_v32_equiv : forall w q,
  isa_mdiv1023_d2_v32 w = m_mdiv_d2 10 w /\
  isa_mdiv1023_d3_v32 w = m_mdiv_d3 10 w /\
  isa_mrem1023_s_v32 w q = m_mrem_s 511 1023 w q /\
  isa_mdiv255_d2_v32 w = m_mdiv_d2 8 w /\
  isa_mdiv255_d3_v32 w = m_mdiv_d3 8 w /\
  isa_mdiv255_d4_v32 w = m_mdiv_d4 8 w /\
  isa_mrem255_s_v32 w q = m_mrem_s 127 255 w q /\
  isa_mdiv63_d2_v32 w = m_mdiv_d2 6 w /\
  isa_mdiv63_d3_v32 w = m_mdiv_d3 6 w /\
  isa_mdiv63_d4_v32 w = m_mdiv_d4 6 w /\
  isa_mdiv63_d6_v32 w = m_mdiv_d6 6 w /\
  isa_mrem63_s_v32 w q = m_mrem_s 31 63 w q /\
  isa_mdiv15_d2_v32 w = m_mdiv_d2 4 w /\
  isa_mdiv15_d3_v32 w = m_mdiv_d3 4 w /\
  isa_mdiv15_d4_v32 w = m_mdiv_d4 4 w /\
  isa_mdiv15_d6_v32 w = m_mdiv_d6 4 w /\
  isa_mdiv15_d8_v32 w = m_mdiv_d8 4 w /\
  isa_mrem15_s_v32 w q = m_mrem_s 7 15 w q.
Proof.
  intros w q. repeat split; reflexivity.
Qed.

(* No int32 overflow across 2 blocks of m9 x m9 (quad >> 1 bounded by 2 * 511 * 511 = 522242) *)
Theorem isa_m_q8_chunk2_no_overflow_m9 : forall k acc quad_sum_shr1 sc,
  0 <= k < 2 ->
  Z.abs acc <= k * 904523144 ->
  Z.abs quad_sum_shr1 <= 2 * 511 * 511 ->
  0 <= sc <= 1732 ->
  Z.abs (isa_m_q8_mac_lane_v32 acc quad_sum_shr1 sc) <= (k + 1) * 904523144 /\
  (k + 1) * 904523144 <= 2147483647.
Proof.
  intros k acc quad_sum_shr1 sc Hk Hacc Hq Hsc.
  unfold isa_m_q8_mac_lane_v32, v32_add, v32_mullo.
  assert (Hp : Z.abs (quad_sum_shr1 * sc) <= 904523144) by nia.
  split; lia.
Qed.

(* --------------------------------------------------------------------- *)
(* 5. Static SIMD Instruction-Cost Model (Kernel & Chain Verification)   *)
(* --------------------------------------------------------------------- *)

Record simd_block_cost := mk_simd_cost {
  sc_loads    : Z;
  sc_alu_madd : Z;
  sc_hsums    : Z;
  sc_branches : Z;
  sc_spills   : Z
}.

Definition simd_total_insns (c : simd_block_cost) : Z :=
  sc_loads c + sc_alu_madd c + sc_hsums c + sc_branches c + sc_spills c.

(* Reference ggml_vec_dot_q8_0_q8_0 per 32-elem block per row (quants.c:1413-1421):
   2 loads (qx, qy) + 8 ALU/FMA (abs, sign, maddubs, madd, cvt, 2x scale, fmadd) *)
Definition cost_ggml_q8_0_block : simd_block_cost :=
  mk_simd_cost 2 8 0 0 0.

(* Previous PTLF dynamic-renorm per 32-elem block per row (4-row amortized):
   3 loads + 19 ALU/poly/2x-binexp + 5 hsum + 1 branch + 2 stack load/stores = 30 ops/row *)
Definition cost_ptlf_dyn_renorm_block : simd_block_cost :=
  mk_simd_cost 3 19 5 1 2.

(* New PTLF 4-row-repacked m7..m2 block MAC (vpmaddubsw + vpmaddwd(p16, vsc)):
   1 load (w_i8, x hoisted across 4 rows) + 5 ALU (sign, maddubs, maddwd-scale, add, bcast) *)
Definition cost_ptlf_m_q8_i8_block : simd_block_cost :=
  mk_simd_cost 1 5 0 0 0.

(* New PTLF 4-row-repacked m8/m12 block MAC (2x vpmaddwd + vpmulld + add):
   2 loads (w_lo, w_hi) + 5 ALU (2x maddwd, add, mullo, add) *)
Definition cost_ptlf_m_q8_i16_block : simd_block_cost :=
  mk_simd_cost 2 5 0 0 0.

Theorem ptlf_m_q8_matches_ggml_q8_0 :
  simd_total_insns cost_ptlf_m_q8_i8_block <= simd_total_insns cost_ggml_q8_0_block /\
  simd_total_insns cost_ptlf_m_q8_i16_block <= simd_total_insns cost_ggml_q8_0_block /\
  sc_branches cost_ptlf_m_q8_i8_block = 0 /\
  sc_spills   cost_ptlf_m_q8_i8_block = 0 /\
  sc_hsums    cost_ptlf_m_q8_i8_block = 0 /\
  sc_branches cost_ptlf_m_q8_i16_block = 0 /\
  sc_spills   cost_ptlf_m_q8_i16_block = 0 /\
  sc_hsums    cost_ptlf_m_q8_i16_block = 0.
Proof.
  unfold simd_total_insns, cost_ptlf_m_q8_i8_block, cost_ptlf_m_q8_i16_block, cost_ggml_q8_0_block.
  simpl. lia.
Qed.

Theorem ptlf_m_q8_strictly_beats_dyn_renorm :
  4 * simd_total_insns cost_ptlf_m_q8_i8_block < simd_total_insns cost_ptlf_dyn_renorm_block /\
  4 * simd_total_insns cost_ptlf_m_q8_i16_block < simd_total_insns cost_ptlf_dyn_renorm_block.
Proof.
  unfold simd_total_insns, cost_ptlf_m_q8_i8_block, cost_ptlf_m_q8_i16_block, cost_ptlf_dyn_renorm_block.
  simpl. lia.
Qed.

(* Full transformer layer SIMD op count per token over (nb_embd, nb_kv, nb_ff):
   QKV + Wo + Gate + Up + Down + 2x RMSNorm + 2x ResAdd *)
Definition cost_layer_chain_insns (blk_cost : simd_block_cost) (nb_embd nb_kv nb_ff : Z) : Z :=
  let c_blk := simd_total_insns blk_cost in
  let n_qkv_rows  := 32 * nb_embd + 64 * nb_kv in
  let n_wo_rows   := 32 * nb_embd in
  let n_ffn_rows  := 64 * nb_ff in
  let n_down_rows := 32 * nb_embd in
  (n_qkv_rows * nb_embd + n_wo_rows * nb_embd + n_ffn_rows * nb_embd + n_down_rows * nb_ff) * c_blk
  + 24 * (2 * nb_embd + nb_ff).

Theorem ptlf_layer_chain_matches_q8_0 : forall nb_embd nb_kv nb_ff,
  0 < nb_embd -> 0 <= nb_kv -> 0 < nb_ff ->
  cost_layer_chain_insns cost_ptlf_m_q8_i8_block nb_embd nb_kv nb_ff <=
  cost_layer_chain_insns cost_ggml_q8_0_block nb_embd nb_kv nb_ff /\
  cost_layer_chain_insns cost_ptlf_m_q8_i16_block nb_embd nb_kv nb_ff <=
  cost_layer_chain_insns cost_ggml_q8_0_block nb_embd nb_kv nb_ff.
Proof.
  intros nb_embd nb_kv nb_ff He Hkv Hff.
  unfold cost_layer_chain_insns.
  replace (simd_total_insns cost_ptlf_m_q8_i8_block) with 6 by reflexivity.
  replace (simd_total_insns cost_ptlf_m_q8_i16_block) with 7 by reflexivity.
  replace (simd_total_insns cost_ggml_q8_0_block) with 10 by reflexivity.
  cbv zeta.
  set (M := (32 * nb_embd + 64 * nb_kv) * nb_embd + 32 * nb_embd * nb_embd + 64 * nb_ff * nb_embd + 32 * nb_embd * nb_ff).
  assert (HM : 0 <= M) by (unfold M; nia).
  lia.
Qed.

(* --------------------------------------------------------------------- *)
(* 6. 32-Element Block-SIMD ISA (b8 / b16 / b32) & Proved Block Kernels  *)
(* --------------------------------------------------------------------- *)

Definition isa_p16_code_r_v16 (c : Z) : Z :=
  v16_and c (v16_set1 P16_CMAX).

Theorem isa_p16_code_r_v16_equiv : forall c,
  0 <= c <= U16_MAX -> isa_p16_code_r_v16 c = code_r c.
Proof.
  intros c Hc. reflexivity.
Qed.

Record b8_t := mk_b8 {
  b8_0 : Z; b8_1 : Z; b8_2 : Z; b8_3 : Z;
  b8_4 : Z; b8_5 : Z; b8_6 : Z; b8_7 : Z
}.

Record b16_t := mk_b16 { b16_lo : b8_t; b16_hi : b8_t }.
Record b32_t := mk_b32 { b32_lo : b16_t; b32_hi : b16_t }.
Record b32_i16_t := mk_b32_i16 { b32_i16_lo : b16_t; b32_i16_hi : b16_t }.
Record b32_i32_t := mk_b32_i32 {
  b32_i32_0 : b8_t; b32_i32_1 : b8_t; b32_i32_2 : b8_t; b32_i32_3 : b8_t
}.
Record b32_pair_t := mk_b32_pair { b32_p0 : b32_t; b32_p1 : b32_t }.

Definition b8_map1 (f : Z -> Z) (a : b8_t) : b8_t :=
  mk_b8 (f (b8_0 a)) (f (b8_1 a)) (f (b8_2 a)) (f (b8_3 a))
        (f (b8_4 a)) (f (b8_5 a)) (f (b8_6 a)) (f (b8_7 a)).

Definition b8_map2 (f : Z -> Z -> Z) (a b : b8_t) : b8_t :=
  mk_b8 (f (b8_0 a) (b8_0 b)) (f (b8_1 a) (b8_1 b)) (f (b8_2 a) (b8_2 b)) (f (b8_3 a) (b8_3 b))
        (f (b8_4 a) (b8_4 b)) (f (b8_5 a) (b8_5 b)) (f (b8_6 a) (b8_6 b)) (f (b8_7 a) (b8_7 b)).

Definition b8_map3 (f : Z -> Z -> Z -> Z) (m a b : b8_t) : b8_t :=
  mk_b8 (f (b8_0 m) (b8_0 a) (b8_0 b)) (f (b8_1 m) (b8_1 a) (b8_1 b))
        (f (b8_2 m) (b8_2 a) (b8_2 b)) (f (b8_3 m) (b8_3 a) (b8_3 b))
        (f (b8_4 m) (b8_4 a) (b8_4 b)) (f (b8_5 m) (b8_5 a) (b8_5 b))
        (f (b8_6 m) (b8_6 a) (b8_6 b)) (f (b8_7 m) (b8_7 a) (b8_7 b)).

Definition s16_sat (x : Z) : Z := Z.min 32767 (Z.max (-32768) x).
Definition s8_sat  (x : Z) : Z := Z.min 127 (Z.max (-128) x).

(* Leaf 8-lane int32 SIMD ISA instructions (Extraction NoInline) *)
Definition b8_set1    (x : Z) : b8_t       := mk_b8 x x x x x x x x.
Definition b8_add     (a b : b8_t) : b8_t  := b8_map2 Z.add a b.
Definition b8_uadd    (a b : b8_t) : b8_t  := b8_map2 u32_add a b.
Definition b8_sub     (a b : b8_t) : b8_t  := b8_map2 Z.sub a b.
Definition b8_mullo   (a b : b8_t) : b8_t  := b8_map2 Z.mul a b.
Definition b8_and     (a b : b8_t) : b8_t  := b8_map2 Z.land a b.
Definition b8_or      (a b : b8_t) : b8_t  := b8_map2 Z.lor a b.
Definition b8_xor     (a b : b8_t) : b8_t  := b8_map2 Z.lxor a b.
Definition b8_min     (a b : b8_t) : b8_t  := b8_map2 Z.min a b.
Definition b8_max     (a b : b8_t) : b8_t  := b8_map2 Z.max a b.
Definition b8_abs     (a : b8_t) : b8_t    := b8_map1 Z.abs a.
Definition b8_srai    (a : b8_t) (n : Z) : b8_t := b8_map1 (fun x => Z.shiftr x n) a.
Definition b8_srli    (a : b8_t) (n : Z) : b8_t := b8_map1 (fun x => u32_shr x n) a.
Definition b8_slli    (a : b8_t) (n : Z) : b8_t := b8_map1 (fun x => Z.shiftl x n) a.
Definition b8_sra_var (a : b8_t) (n : Z) : b8_t := b8_map1 (fun x => Z.shiftr x n) a.
Definition b8_cmpgt   (a b : b8_t) : b8_t  := b8_map2 v32_cmpgt a b.
Definition b8_select  (m a b : b8_t) : b8_t := b8_map3 v32_select m a b.

Definition b8_lut_trib (idx : b8_t) : b8_t :=
  b8_map1 (fun i => trib_at (Z.min 16 (Z.max 0 i))) idx.

Definition b8_lut_mant (idx : b8_t) : b8_t :=
  b8_map1 (fun i => mant_at (Z.land i 255)) idx.

Definition b8_bfly4 (x : b8_t) : b8_t :=
  mk_b8 (b8_0 x + b8_4 x) (b8_1 x + b8_5 x) (b8_2 x + b8_6 x) (b8_3 x + b8_7 x)
        (b8_0 x - b8_4 x) (b8_1 x - b8_5 x) (b8_2 x - b8_6 x) (b8_3 x - b8_7 x).

Definition b8_bfly2 (x : b8_t) : b8_t :=
  mk_b8 (b8_0 x + b8_2 x) (b8_1 x + b8_3 x) (b8_0 x - b8_2 x) (b8_1 x - b8_3 x)
        (b8_4 x + b8_6 x) (b8_5 x + b8_7 x) (b8_4 x - b8_6 x) (b8_5 x - b8_7 x).

Definition b8_bfly1 (x : b8_t) : b8_t :=
  mk_b8 (b8_0 x + b8_1 x) (b8_0 x - b8_1 x) (b8_2 x + b8_3 x) (b8_2 x - b8_3 x)
        (b8_4 x + b8_5 x) (b8_4 x - b8_5 x) (b8_6 x + b8_7 x) (b8_6 x - b8_7 x).

Definition b8_m9_tail (td0 td1 td2 : b8_t) : b8_t :=
  mk_b8 (b8_0 td0) (b8_1 td0) (b8_2 td0) (b8_0 td2)
        (b8_0 td1) (b8_1 td1) (b8_2 td1) (b8_3 td2).

Definition b8_set7_from0 (d s : b8_t) : b8_t :=
  mk_b8 (b8_0 d) (b8_1 d) (b8_2 d) (b8_3 d) (b8_4 d) (b8_5 d) (b8_6 d) (b8_0 s).
Definition b8_set7_from1 (d s : b8_t) : b8_t :=
  mk_b8 (b8_0 d) (b8_1 d) (b8_2 d) (b8_3 d) (b8_4 d) (b8_5 d) (b8_6 d) (b8_1 s).
Definition b8_set7_from2 (d s : b8_t) : b8_t :=
  mk_b8 (b8_0 d) (b8_1 d) (b8_2 d) (b8_3 d) (b8_4 d) (b8_5 d) (b8_6 d) (b8_2 s).
Definition b8_set7_from3 (d s : b8_t) : b8_t :=
  mk_b8 (b8_0 d) (b8_1 d) (b8_2 d) (b8_3 d) (b8_4 d) (b8_5 d) (b8_6 d) (b8_3 s).

Definition b8_hsum (x : b8_t) : Z :=
  b8_0 x + b8_1 x + b8_2 x + b8_3 x + b8_4 x + b8_5 x + b8_6 x + b8_7 x.

Definition b8_hmax (x : b8_t) : Z :=
  Z.max (Z.max (Z.max (b8_0 x) (b8_1 x)) (Z.max (b8_2 x) (b8_3 x)))
        (Z.max (Z.max (b8_4 x) (b8_5 x)) (Z.max (b8_6 x) (b8_7 x))).

(* Leaf 16-lane int16 and 32-lane int8 packing & dot instructions *)
Definition b16_pack_s32 (lo hi : b8_t) : b16_t :=
  mk_b16 (b8_map1 s16_sat lo) (b8_map1 s16_sat hi).

Definition b8_lo_s16 (v : b16_t) : b8_t := b16_lo v.
Definition b8_hi_s16 (v : b16_t) : b8_t := b16_hi v.

Definition m9_to_i8_signed_lane (v : Z) : Z :=
  let ax := Z.land (Z.abs v) U16_MAX in
  let w  := Z.land (ax * 127 + 255) U16_MAX in
  let m  := Z.shiftr (Z.land (Z.land (w + Z.shiftr w 9) U16_MAX + 1) U16_MAX) 9 in
  if v =? 0 then 0 else if v <? 0 then - m else m.

Definition b16_m9_to_i8 (x : b16_t) : b16_t :=
  mk_b16 (b8_map1 m9_to_i8_signed_lane (b16_lo x))
         (b8_map1 m9_to_i8_signed_lane (b16_hi x)).

Definition b32_pack_s16 (lo hi : b16_t) : b32_t :=
  mk_b32 (mk_b16 (b8_map1 s8_sat (b16_lo lo)) (b8_map1 s8_sat (b16_hi lo)))
         (mk_b16 (b8_map1 s8_sat (b16_lo hi)) (b8_map1 s8_sat (b16_hi hi))).

Definition b32_pack2_m3 (d0 d1 d2 d3 d4 d5 d6 d7 : b8_t) : b32_pair_t :=
  let lo4 (x : b8_t) (y : b8_t) :=
    mk_b8 (s8_sat (b8_0 x)) (s8_sat (b8_1 x)) (s8_sat (b8_2 x)) (s8_sat (b8_3 x))
          (s8_sat (b8_0 y)) (s8_sat (b8_1 y)) (s8_sat (b8_2 y)) (s8_sat (b8_3 y)) in
  let hi4 (x : b8_t) (y : b8_t) :=
    mk_b8 (s8_sat (b8_4 x)) (s8_sat (b8_5 x)) (s8_sat (b8_6 x)) (s8_sat (b8_7 x))
          (s8_sat (b8_4 y)) (s8_sat (b8_5 y)) (s8_sat (b8_6 y)) (s8_sat (b8_7 y)) in
  mk_b32_pair
    (mk_b32 (mk_b16 (lo4 d0 d1) (lo4 d2 d3)) (mk_b16 (lo4 d4 d5) (lo4 d6 d7)))
    (mk_b32 (mk_b16 (hi4 d0 d1) (hi4 d2 d3)) (mk_b16 (hi4 d4 d5) (hi4 d6 d7))).

Definition quad4_b8 (x w : b8_t) : Z * Z :=
  (b8_0 x * b8_0 w + b8_1 x * b8_1 w + b8_2 x * b8_2 w + b8_3 x * b8_3 w,
   b8_4 x * b8_4 w + b8_5 x * b8_5 w + b8_6 x * b8_6 w + b8_7 x * b8_7 w).

Definition b8_dot_i8_quads (vx w : b32_t) : b8_t :=
  let '(q0, q1) := quad4_b8 (b16_lo (b32_lo vx)) (b16_lo (b32_lo w)) in
  let '(q2, q3) := quad4_b8 (b16_hi (b32_lo vx)) (b16_hi (b32_lo w)) in
  let '(q4, q5) := quad4_b8 (b16_lo (b32_hi vx)) (b16_lo (b32_hi w)) in
  let '(q6, q7) := quad4_b8 (b16_hi (b32_hi vx)) (b16_hi (b32_hi w)) in
  mk_b8 q0 q1 q2 q3 q4 q5 q6 q7.

Definition b8_dot_i16_quads (x w : b32_i16_t) : b8_t :=
  let xl0 := b16_lo (b32_i16_lo x) in let xl1 := b16_hi (b32_i16_lo x) in
  let xh0 := b16_lo (b32_i16_hi x) in let xh1 := b16_hi (b32_i16_hi x) in
  let wl0 := b16_lo (b32_i16_lo w) in let wl1 := b16_hi (b32_i16_lo w) in
  let wh0 := b16_lo (b32_i16_hi w) in let wh1 := b16_hi (b32_i16_hi w) in
  mk_b8
    (b8_0 xl0 * b8_0 wl0 + b8_1 xl0 * b8_1 wl0 + b8_0 xh0 * b8_0 wh0 + b8_1 xh0 * b8_1 wh0)
    (b8_2 xl0 * b8_2 wl0 + b8_3 xl0 * b8_3 wl0 + b8_2 xh0 * b8_2 wh0 + b8_3 xh0 * b8_3 wh0)
    (b8_4 xl0 * b8_4 wl0 + b8_5 xl0 * b8_5 wl0 + b8_4 xh0 * b8_4 wh0 + b8_5 xh0 * b8_5 wh0)
    (b8_6 xl0 * b8_6 wl0 + b8_7 xl0 * b8_7 wl0 + b8_6 xh0 * b8_6 wh0 + b8_7 xh0 * b8_7 wh0)
    (b8_0 xl1 * b8_0 wl1 + b8_1 xl1 * b8_1 wl1 + b8_0 xh1 * b8_0 wh1 + b8_1 xh1 * b8_1 wh1)
    (b8_2 xl1 * b8_2 wl1 + b8_3 xl1 * b8_3 wl1 + b8_2 xh1 * b8_2 wh1 + b8_3 xh1 * b8_3 wh1)
    (b8_4 xl1 * b8_4 wl1 + b8_5 xl1 * b8_5 wl1 + b8_4 xh1 * b8_4 wh1 + b8_5 xh1 * b8_5 wh1)
    (b8_6 xl1 * b8_6 wl1 + b8_7 xl1 * b8_7 wl1 + b8_6 xh1 * b8_6 wh1 + b8_7 xh1 * b8_7 wh1).

Definition b8_mac_i8 (acc : b8_t) (vx w : b32_t) (sc : Z) : b8_t :=
  b8_add acc (b8_mullo (b8_dot_i8_quads vx w) (b8_set1 sc)).

Definition b8_mac_m9 (acc : b8_t) (x w : b32_i16_t) (sc : Z) : b8_t :=
  b8_add acc (b8_mullo (b8_srai (b8_dot_i16_quads x w) 1) (b8_set1 sc)).

Definition b8_dot_i16_i8 (x : b32_i16_t) (w : b32_t) : b8_t :=
  b8_dot_i16_quads x (mk_b32_i16 (b32_lo w) (b32_hi w)).

Definition b8_dot_i16 (x w : b32_i16_t) : b8_t :=
  b8_dot_i16_quads x w.

Definition dot32_q8_term (vx w : b32_t) (sc : Z) : Z :=
  Z.shiftr (b8_hsum (b8_dot_i8_quads vx w) * sc) 3.

Definition b8_mac2x2_i8 (acc : b32_i32_t) (vx0 vx1 wa wb : b32_t) (sc0a sc0b sc1a sc1b : Z) : b32_i32_t :=
  mk_b32_i32 (b8_mac_i8 (b32_i32_0 acc) vx0 wa sc0a)
             (b8_mac_i8 (b32_i32_1 acc) vx0 wb sc0b)
             (b8_mac_i8 (b32_i32_2 acc) vx1 wa sc1a)
             (b8_mac_i8 (b32_i32_3 acc) vx1 wb sc1b).

Definition b8_mac4x2_dot32 (acc : b8_t) (vx0 vx1 w0 w1 w2 w3 : b32_t) (sc0 sc1 : b8_t) : b8_t :=
  b8_add acc
    (mk_b8 (dot32_q8_term vx0 w0 (b8_0 sc0))
           (dot32_q8_term vx0 w1 (b8_1 sc0))
           (dot32_q8_term vx0 w2 (b8_2 sc0))
           (dot32_q8_term vx0 w3 (b8_3 sc0))
           (dot32_q8_term vx1 w0 (b8_0 sc1))
           (dot32_q8_term vx1 w1 (b8_1 sc1))
           (dot32_q8_term vx1 w2 (b8_2 sc1))
           (dot32_q8_term vx1 w3 (b8_3 sc1))).

(* --- Composed Proved Block-SIMD Kernels (emitted to ptlf_extracted_simd.h) --- *)

(* 1. Mersenne Horner b8 helpers & full 32-element polynomial unpackers *)
Definition isa_b8_mdiv1023_d2 (w : b8_t) : b8_t :=
  b8_srli (b8_uadd (b8_uadd w (b8_srli w 10)) (b8_set1 1)) 10.
Definition isa_b8_mdiv1023_d3 (w : b8_t) : b8_t :=
  let q1 := b8_srli (b8_uadd (b8_uadd w (b8_srli w 10)) (b8_set1 1)) 10 in
  b8_srli (b8_uadd (b8_uadd w q1) (b8_set1 1)) 10.
Definition isa_b8_mrem1023_s (w q : b8_t) : b8_t :=
  b8_sub (b8_and (b8_uadd w q) (b8_set1 1023)) (b8_set1 511).

Definition isa_b8_mdiv255_d2 (w : b8_t) : b8_t :=
  b8_srli (b8_uadd (b8_uadd w (b8_srli w 8)) (b8_set1 1)) 8.
Definition isa_b8_mdiv255_d3 (w : b8_t) : b8_t :=
  let q1 := b8_srli (b8_uadd (b8_uadd w (b8_srli w 8)) (b8_set1 1)) 8 in
  b8_srli (b8_uadd (b8_uadd w q1) (b8_set1 1)) 8.
Definition isa_b8_mdiv255_d4 (w : b8_t) : b8_t :=
  let s  := b8_uadd (b8_srli w 8) (b8_srli w 16) in
  let q1 := b8_srli (b8_uadd (b8_uadd w s) (b8_set1 1)) 8 in
  b8_srli (b8_uadd (b8_uadd w q1) (b8_set1 1)) 8.
Definition isa_b8_mrem255_s (w q : b8_t) : b8_t :=
  b8_sub (b8_and (b8_uadd w q) (b8_set1 255)) (b8_set1 127).

Definition isa_b8_mdiv63_d2 (w : b8_t) : b8_t :=
  b8_srli (b8_uadd (b8_uadd w (b8_srli w 6)) (b8_set1 1)) 6.
Definition isa_b8_mdiv63_d3 (w : b8_t) : b8_t :=
  let q1 := b8_srli (b8_uadd (b8_uadd w (b8_srli w 6)) (b8_set1 1)) 6 in
  b8_srli (b8_uadd (b8_uadd w q1) (b8_set1 1)) 6.
Definition isa_b8_mdiv63_d4 (w : b8_t) : b8_t :=
  let s  := b8_uadd (b8_srli w 6) (b8_srli w 12) in
  let q1 := b8_srli (b8_uadd (b8_uadd w s) (b8_set1 1)) 6 in
  b8_srli (b8_uadd (b8_uadd w q1) (b8_set1 1)) 6.
Definition isa_b8_mdiv63_d6 (w : b8_t) : b8_t :=
  let s0 := b8_uadd (b8_srli w 6) (b8_srli w 12) in
  let s  := b8_uadd s0 (b8_srli s0 12) in
  let q1 := b8_srli (b8_uadd (b8_uadd w s) (b8_set1 1)) 6 in
  b8_srli (b8_uadd (b8_uadd w q1) (b8_set1 1)) 6.
Definition isa_b8_mrem63_s (w q : b8_t) : b8_t :=
  b8_sub (b8_and (b8_uadd w q) (b8_set1 63)) (b8_set1 31).

Definition isa_b8_mdiv15_d2 (w : b8_t) : b8_t :=
  b8_srli (b8_uadd (b8_uadd w (b8_srli w 4)) (b8_set1 1)) 4.
Definition isa_b8_mdiv15_d3 (w : b8_t) : b8_t :=
  let q1 := b8_srli (b8_uadd (b8_uadd w (b8_srli w 4)) (b8_set1 1)) 4 in
  b8_srli (b8_uadd (b8_uadd w q1) (b8_set1 1)) 4.
Definition isa_b8_mdiv15_d4 (w : b8_t) : b8_t :=
  let s  := b8_uadd (b8_srli w 4) (b8_srli w 8) in
  let q1 := b8_srli (b8_uadd (b8_uadd w s) (b8_set1 1)) 4 in
  b8_srli (b8_uadd (b8_uadd w q1) (b8_set1 1)) 4.
Definition isa_b8_mdiv15_d6 (w : b8_t) : b8_t :=
  let s0 := b8_uadd (b8_srli w 4) (b8_srli w 8) in
  let s  := b8_uadd s0 (b8_srli s0 8) in
  let q1 := b8_srli (b8_uadd (b8_uadd w s) (b8_set1 1)) 4 in
  b8_srli (b8_uadd (b8_uadd w q1) (b8_set1 1)) 4.
Definition isa_b8_mdiv15_d8 (w : b8_t) : b8_t :=
  let s0 := b8_uadd (b8_srli w 4) (b8_srli w 8) in
  let s1 := b8_uadd s0 (b8_srli s0 8) in
  let s  := b8_uadd s1 (b8_srli s1 16) in
  let q1 := b8_srli (b8_uadd (b8_uadd w s) (b8_set1 1)) 4 in
  b8_srli (b8_uadd (b8_uadd w q1) (b8_set1 1)) 4.
Definition isa_b8_mrem15_s (w q : b8_t) : b8_t :=
  b8_sub (b8_and (b8_uadd w q) (b8_set1 15)) (b8_set1 7).

Definition isa_unpack_m9_i32_b32 (u07 u_tail : b8_t) : b32_i32_t :=
  let q1  := isa_b8_mdiv1023_d3 u07 in
  let g0  := isa_b8_mrem1023_s u07 q1 in
  let q2  := isa_b8_mdiv1023_d2 q1 in
  let g1  := isa_b8_mrem1023_s q1 q2 in
  let g2  := b8_sub q2 (b8_set1 511) in
  let tq1 := isa_b8_mdiv1023_d3 u_tail in
  let td0 := isa_b8_mrem1023_s u_tail tq1 in
  let tq2 := isa_b8_mdiv1023_d2 tq1 in
  let td1 := isa_b8_mrem1023_s tq1 tq2 in
  let td2 := b8_sub tq2 (b8_set1 511) in
  let g3  := b8_m9_tail td0 td1 td2 in
  {| b32_i32_0 := g0; b32_i32_1 := g1; b32_i32_2 := g2; b32_i32_3 := g3 |}.

Definition isa_unpack_m9_b32 (u07 u_tail : b8_t) : b32_i16_t :=
  let g := isa_unpack_m9_i32_b32 u07 u_tail in
  {| b32_i16_lo := b16_pack_s32 (b32_i32_0 g) (b32_i32_1 g);
     b32_i16_hi := b16_pack_s32 (b32_i32_2 g) (b32_i32_3 g) |}.

Definition isa_unpack_m7_b32 (u07 : b8_t) : b32_t :=
  let q1 := isa_b8_mdiv255_d4 u07 in
  let g0 := isa_b8_mrem255_s u07 q1 in
  let q2 := isa_b8_mdiv255_d3 q1 in
  let g1 := isa_b8_mrem255_s q1 q2 in
  let q3 := isa_b8_mdiv255_d2 q2 in
  let g2 := isa_b8_mrem255_s q2 q3 in
  let g3 := b8_sub q3 (b8_set1 127) in
  b32_pack_s16 (b16_pack_s32 g0 g1) (b16_pack_s32 g2 g3).

Definition isa_unpack_m5_b32 (u06 : b8_t) : b32_t :=
  let q1 := isa_b8_mdiv63_d6 u06 in
  let d0 := isa_b8_mrem63_s u06 q1 in
  let q2 := isa_b8_mdiv63_d4 q1 in
  let d1 := isa_b8_mrem63_s q1 q2 in
  let q3 := isa_b8_mdiv63_d3 q2 in
  let d2 := isa_b8_mrem63_s q2 q3 in
  let q4 := isa_b8_mdiv63_d2 q3 in
  let d3 := isa_b8_mrem63_s q3 q4 in
  let d4 := b8_sub q4 (b8_set1 31) in
  let g0 := b8_set7_from0 d0 d4 in
  let g1 := b8_set7_from1 d1 d4 in
  let g2 := b8_set7_from2 d2 d4 in
  let g3 := b8_set7_from3 d3 d4 in
  b32_pack_s16 (b16_pack_s32 g0 g1) (b16_pack_s32 g2 g3).

Definition isa_unpack2_m3_b32 (u_pair : b8_t) : b32_pair_t :=
  let q1 := isa_b8_mdiv15_d8 u_pair in
  let d0 := isa_b8_mrem15_s u_pair q1 in
  let q2 := isa_b8_mdiv15_d8 q1 in
  let d1 := isa_b8_mrem15_s q1 q2 in
  let q3 := isa_b8_mdiv15_d6 q2 in
  let d2 := isa_b8_mrem15_s q2 q3 in
  let q4 := isa_b8_mdiv15_d6 q3 in
  let d3 := isa_b8_mrem15_s q3 q4 in
  let q5 := isa_b8_mdiv15_d4 q4 in
  let d4 := isa_b8_mrem15_s q4 q5 in
  let q6 := isa_b8_mdiv15_d3 q5 in
  let d5 := isa_b8_mrem15_s q5 q6 in
  let q7 := isa_b8_mdiv15_d2 q6 in
  let d6 := isa_b8_mrem15_s q6 q7 in
  let d7 := b8_sub q7 (b8_set1 7) in
  b32_pack2_m3 d0 d1 d2 d3 d4 d5 d6 d7.

Definition isa_unpack_m3_b32 (u03 : b8_t) : b32_t :=
  b32_p0 (isa_unpack2_m3_b32 u03).

(* 2. 32-element int32 Fast Walsh-Hadamard Transform *)
Definition isa_fwht32_b32 (x : b32_i32_t) : b32_i32_t :=
  let r0 := b32_i32_0 x in let r1 := b32_i32_1 x in
  let r2 := b32_i32_2 x in let r3 := b32_i32_3 x in
  let t0 := b8_add r0 r2 in let t2 := b8_sub r0 r2 in
  let t1 := b8_add r1 r3 in let t3 := b8_sub r1 r3 in
  let u0 := b8_bfly1 (b8_bfly2 (b8_bfly4 (b8_add t0 t1))) in
  let u1 := b8_bfly1 (b8_bfly2 (b8_bfly4 (b8_sub t0 t1))) in
  let u2 := b8_bfly1 (b8_bfly2 (b8_bfly4 (b8_add t2 t3))) in
  let u3 := b8_bfly1 (b8_bfly2 (b8_bfly4 (b8_sub t2 t3))) in
  {| b32_i32_0 := u0; b32_i32_1 := u1; b32_i32_2 := u2; b32_i32_3 := u3 |}.

(* 3. Exact Z[T] Tribonacci decode & exact Horner Euclidean linear quantizer *)
Definition isa_rot_fx_exact_b8 (q_max_u c : b8_t) : b8_t :=
  let r   := b8_and c (b8_set1 P16_CMAX) in
  let d   := b8_sub q_max_u (b8_srai r 8) in
  let tr  := b8_lut_trib (b8_sub (b8_set1 16) d) in
  let mn  := b8_lut_mant r in
  let mag := b8_mullo tr mn in
  let ok1 := b8_cmpgt r (b8_set1 0) in
  let ok2 := b8_cmpgt d (b8_set1 (-1)) in
  let ok3 := b8_cmpgt (b8_set1 15) d in
  let ok  := b8_and ok1 (b8_and ok2 ok3) in
  let v   := b8_select ok mag (b8_set1 0) in
  let neg := b8_and c (b8_set1 P16_SIGN) in
  b8_select neg (b8_sub (b8_set1 0) v) v.

Definition isa_horner_step_b8 (a m two_m m1 m2_1 : b8_t) (qr : b8_t * b8_t) : b8_t * b8_t :=
  let '(q, r) := qr in
  let s   := b8_add (b8_add r r) a in
  let q2  := b8_add q q in
  let ge2 := b8_cmpgt s m2_1 in
  let ge1 := b8_cmpgt s m1 in
  let q'  := b8_select ge2 (b8_add q2 (b8_set1 2))
               (b8_select ge1 (b8_add q2 (b8_set1 1)) q2) in
  let r'  := b8_select ge2 (b8_sub s two_m)
               (b8_select ge1 (b8_sub s m) s) in
  (q', r').

Definition isa_quant_exact_finish_b8 (lvls : Z) (fx abs_x m m1 : b8_t) (qr : b8_t * b8_t) : b8_t :=
  let '(q, r) := qr in
  let vlv   := b8_set1 lvls in
  let q_rnd := b8_select (b8_cmpgt (b8_add r r) m1) (b8_add q (b8_set1 1)) q in
  let mag0  := b8_min vlv (b8_select (b8_cmpgt abs_x m1) vlv q_rnd) in
  let mag   := b8_select (b8_cmpgt m (b8_set1 0)) mag0 (b8_set1 0) in
  b8_select (b8_cmpgt (b8_set1 0) fx) (b8_sub (b8_set1 0) mag) mag.

Definition isa_quant_exact_b3_b8 (fx : b8_t) (max_abs : Z) : b8_t :=
  let m     := b8_set1 max_abs in
  let two_m := b8_add m m in
  let m1    := b8_sub m (b8_set1 1) in
  let m2_1  := b8_sub two_m (b8_set1 1) in
  let abs_x := b8_abs fx in
  let a     := b8_max (b8_set1 0) (b8_min abs_x m1) in
  let qr0   := (b8_set1 0, b8_set1 0) in
  let qr1   := isa_horner_step_b8 a m two_m m1 m2_1 qr0 in
  let qr2   := isa_horner_step_b8 a m two_m m1 m2_1 qr1 in
  let qr3   := isa_horner_step_b8 a m two_m m1 m2_1 qr2 in
  isa_quant_exact_finish_b8 7 fx abs_x m m1 qr3.

Definition isa_quant_exact_b5_b8 (fx : b8_t) (max_abs : Z) : b8_t :=
  let m     := b8_set1 max_abs in
  let two_m := b8_add m m in
  let m1    := b8_sub m (b8_set1 1) in
  let m2_1  := b8_sub two_m (b8_set1 1) in
  let abs_x := b8_abs fx in
  let a     := b8_max (b8_set1 0) (b8_min abs_x m1) in
  let qr0   := (b8_set1 0, b8_set1 0) in
  let qr1   := isa_horner_step_b8 a m two_m m1 m2_1 qr0 in
  let qr2   := isa_horner_step_b8 a m two_m m1 m2_1 qr1 in
  let qr3   := isa_horner_step_b8 a m two_m m1 m2_1 qr2 in
  let qr4   := isa_horner_step_b8 a m two_m m1 m2_1 qr3 in
  let qr5   := isa_horner_step_b8 a m two_m m1 m2_1 qr4 in
  isa_quant_exact_finish_b8 31 fx abs_x m m1 qr5.

Definition isa_quant_exact_b7_b8 (fx : b8_t) (max_abs : Z) : b8_t :=
  let m     := b8_set1 max_abs in
  let two_m := b8_add m m in
  let m1    := b8_sub m (b8_set1 1) in
  let m2_1  := b8_sub two_m (b8_set1 1) in
  let abs_x := b8_abs fx in
  let a     := b8_max (b8_set1 0) (b8_min abs_x m1) in
  let qr0   := (b8_set1 0, b8_set1 0) in
  let qr1   := isa_horner_step_b8 a m two_m m1 m2_1 qr0 in
  let qr2   := isa_horner_step_b8 a m two_m m1 m2_1 qr1 in
  let qr3   := isa_horner_step_b8 a m two_m m1 m2_1 qr2 in
  let qr4   := isa_horner_step_b8 a m two_m m1 m2_1 qr3 in
  let qr5   := isa_horner_step_b8 a m two_m m1 m2_1 qr4 in
  let qr6   := isa_horner_step_b8 a m two_m m1 m2_1 qr5 in
  let qr7   := isa_horner_step_b8 a m two_m m1 m2_1 qr6 in
  isa_quant_exact_finish_b8 127 fx abs_x m m1 qr7.

Definition isa_quant_exact_b9_b8 (fx : b8_t) (max_abs : Z) : b8_t :=
  let m     := b8_set1 max_abs in
  let two_m := b8_add m m in
  let m1    := b8_sub m (b8_set1 1) in
  let m2_1  := b8_sub two_m (b8_set1 1) in
  let abs_x := b8_abs fx in
  let a     := b8_max (b8_set1 0) (b8_min abs_x m1) in
  let qr0   := (b8_set1 0, b8_set1 0) in
  let qr1   := isa_horner_step_b8 a m two_m m1 m2_1 qr0 in
  let qr2   := isa_horner_step_b8 a m two_m m1 m2_1 qr1 in
  let qr3   := isa_horner_step_b8 a m two_m m1 m2_1 qr2 in
  let qr4   := isa_horner_step_b8 a m two_m m1 m2_1 qr3 in
  let qr5   := isa_horner_step_b8 a m two_m m1 m2_1 qr4 in
  let qr6   := isa_horner_step_b8 a m two_m m1 m2_1 qr5 in
  let qr7   := isa_horner_step_b8 a m two_m m1 m2_1 qr6 in
  let qr8   := isa_horner_step_b8 a m two_m m1 m2_1 qr7 in
  let qr9   := isa_horner_step_b8 a m two_m m1 m2_1 qr8 in
  isa_quant_exact_finish_b8 511 fx abs_x m m1 qr9.

(* 4. Runtime fast m9 activation quantize, m9->m7, block_add, hmodes, wsum_v, and GEMM MACs *)
Definition isa_quant_signed_b8 (lvls rec : Z) (x : b8_t) : b8_t :=
  let vlv  := b8_set1 lvls in
  let vrec := b8_set1 rec in
  let mag  := b8_min vlv (b8_srai (b8_add (b8_mullo (b8_abs x) vrec) (b8_set1 131072)) 18) in
  b8_select (b8_cmpgt (b8_set1 0) x) (b8_sub (b8_set1 0) mag) mag.

Definition isa_quant32_signed_b32 (fx : b32_i32_t) (lvls rec sh : Z) : b32_i32_t :=
  {| b32_i32_0 := isa_quant_signed_b8 lvls rec (b8_sra_var (b32_i32_0 fx) sh);
     b32_i32_1 := isa_quant_signed_b8 lvls rec (b8_sra_var (b32_i32_1 fx) sh);
     b32_i32_2 := isa_quant_signed_b8 lvls rec (b8_sra_var (b32_i32_2 fx) sh);
     b32_i32_3 := isa_quant_signed_b8 lvls rec (b8_sra_var (b32_i32_3 fx) sh) |}.

Definition isa_pack_i32_to_i16_b32 (q : b32_i32_t) : b32_i16_t :=
  {| b32_i16_lo := b16_pack_s32 (b32_i32_0 q) (b32_i32_1 q);
     b32_i16_hi := b16_pack_s32 (b32_i32_2 q) (b32_i32_3 q) |}.

Definition isa_m9_to_i8_b32 (x : b32_i16_t) : b32_t :=
  b32_pack_s16 (b16_m9_to_i8 (b32_i16_lo x)) (b16_m9_to_i8 (b32_i16_hi x)).

Definition isa_m9_add_scaled_b32 (ax bx : b32_i16_t) (wa wb : Z) : b32_i32_t :=
  let vwa := b8_set1 wa in let vwb := b8_set1 wb in
  let step a b := b8_add (b8_mullo a vwa) (b8_mullo b vwb) in
  {| b32_i32_0 := step (b8_lo_s16 (b32_i16_lo ax)) (b8_lo_s16 (b32_i16_lo bx));
     b32_i32_1 := step (b8_hi_s16 (b32_i16_lo ax)) (b8_hi_s16 (b32_i16_lo bx));
     b32_i32_2 := step (b8_lo_s16 (b32_i16_hi ax)) (b8_lo_s16 (b32_i16_hi bx));
     b32_i32_3 := step (b8_hi_s16 (b32_i16_hi ax)) (b8_hi_s16 (b32_i16_hi bx)) |}.

Definition isa_scale_i16_b32 (x : b32_i16_t) (wb : Z) : b32_i32_t :=
  let vwb := b8_set1 wb in
  {| b32_i32_0 := b8_mullo (b8_lo_s16 (b32_i16_lo x)) vwb;
     b32_i32_1 := b8_mullo (b8_hi_s16 (b32_i16_lo x)) vwb;
     b32_i32_2 := b8_mullo (b8_lo_s16 (b32_i16_hi x)) vwb;
     b32_i32_3 := b8_mullo (b8_hi_s16 (b32_i16_hi x)) vwb |}.

Definition isa_add_i32_b32 (a b : b32_i32_t) : b32_i32_t :=
  {| b32_i32_0 := b8_add (b32_i32_0 a) (b32_i32_0 b);
     b32_i32_1 := b8_add (b32_i32_1 a) (b32_i32_1 b);
     b32_i32_2 := b8_add (b32_i32_2 a) (b32_i32_2 b);
     b32_i32_3 := b8_add (b32_i32_3 a) (b32_i32_3 b) |}.

Definition isa_sub_i32_b32 (a b : b32_i32_t) : b32_i32_t :=
  {| b32_i32_0 := b8_sub (b32_i32_0 a) (b32_i32_0 b);
     b32_i32_1 := b8_sub (b32_i32_1 a) (b32_i32_1 b);
     b32_i32_2 := b8_sub (b32_i32_2 a) (b32_i32_2 b);
     b32_i32_3 := b8_sub (b32_i32_3 a) (b32_i32_3 b) |}.

Definition isa_max_abs_b32 (x : b32_i32_t) : Z :=
  b8_hmax (b8_max (b8_max (b8_abs (b32_i32_0 x)) (b8_abs (b32_i32_1 x)))
                  (b8_max (b8_abs (b32_i32_2 x)) (b8_abs (b32_i32_3 x)))).

Definition isa_wsum_v_m9_mac_b32 (acc : b32_i32_t) (u07 u_tail : b8_t) (pr : Z) : b32_i32_t :=
  let v   := isa_unpack_m9_i32_b32 u07 u_tail in
  let vpr := b8_set1 pr in
  {| b32_i32_0 := b8_add (b32_i32_0 acc) (b8_mullo (b32_i32_0 v) vpr);
     b32_i32_1 := b8_add (b32_i32_1 acc) (b8_mullo (b32_i32_1 v) vpr);
     b32_i32_2 := b8_add (b32_i32_2 acc) (b8_mullo (b32_i32_2 v) vpr);
     b32_i32_3 := b8_add (b32_i32_3 acc) (b8_mullo (b32_i32_3 v) vpr) |}.

Definition isa_wsum_v_i16_mac_b32 (acc : b32_i32_t) (v : b32_i16_t) (pr : Z) : b32_i32_t :=
  let vpr := b8_set1 pr in
  {| b32_i32_0 := b8_add (b32_i32_0 acc) (b8_mullo (b8_lo_s16 (b32_i16_lo v)) vpr);
     b32_i32_1 := b8_add (b32_i32_1 acc) (b8_mullo (b8_hi_s16 (b32_i16_lo v)) vpr);
     b32_i32_2 := b8_add (b32_i32_2 acc) (b8_mullo (b8_lo_s16 (b32_i16_hi v)) vpr);
     b32_i32_3 := b8_add (b32_i32_3 acc) (b8_mullo (b8_hi_s16 (b32_i16_hi v)) vpr) |}.

Definition isa_sra_add_b32 (tot acc : b32_i32_t) (sh : Z) : b32_i32_t :=
  {| b32_i32_0 := b8_add (b32_i32_0 tot) (b8_sra_var (b32_i32_0 acc) sh);
     b32_i32_1 := b8_add (b32_i32_1 tot) (b8_sra_var (b32_i32_1 acc) sh);
     b32_i32_2 := b8_add (b32_i32_2 tot) (b8_sra_var (b32_i32_2 acc) sh);
     b32_i32_3 := b8_add (b32_i32_3 tot) (b8_sra_var (b32_i32_3 acc) sh) |}.

Definition isa_mac_i8_b8 (acc : b8_t) (vx w : b32_t) (sc : Z) : b8_t :=
  b8_mac_i8 acc vx w sc.

Definition isa_mac_m9_b8 (acc : b8_t) (x w : b32_i16_t) (sc : Z) : b8_t :=
  b8_mac_m9 acc x w sc.

Definition isa_chunk_acc_b8 (tot c : b8_t) (sh : Z) : b8_t :=
  b8_add tot (b8_sra_var c sh).

Definition isa_hsum8_shr3_b8 (tot : b8_t) : Z :=
  b8_hsum (b8_srai tot 3).

Definition isa_dot32_i16_i8_b32 (x : b32_i16_t) (w : b32_t) : Z :=
  b8_hsum (b8_dot_i16_i8 x w).

Definition isa_dot32_i16_b32 (x w : b32_i16_t) : Z :=
  b8_hsum (b8_dot_i16 x w).

Definition isa_mac2x2_i8_b8 (acc : b32_i32_t) (vx0 vx1 wa wb : b32_t) (sc0a sc0b sc1a sc1b : Z) : b32_i32_t :=
  b8_mac2x2_i8 acc vx0 vx1 wa wb sc0a sc0b sc1a sc1b.

Definition isa_mac4x2_dot32_b8 (acc : b8_t) (vx0 vx1 w0 w1 w2 w3 : b32_t) (sc0 sc1 : b8_t) : b8_t :=
  b8_mac4x2_dot32 acc vx0 vx1 w0 w1 w2 w3 sc0 sc1.

(* --- Formal Equivalence & Safety Proofs for Block-SIMD Kernels --- *)

Lemma b8_0_set1    : forall x, b8_0 (b8_set1 x) = x. Proof. reflexivity. Qed.
Lemma b8_set1_map1 : forall f x, b8_map1 f (b8_set1 x) = b8_set1 (f x). Proof. reflexivity. Qed.
Lemma b8_set1_map2 : forall f x y, b8_map2 f (b8_set1 x) (b8_set1 y) = b8_set1 (f x y). Proof. reflexivity. Qed.
Lemma b8_set1_map3 : forall f x y z, b8_map3 f (b8_set1 x) (b8_set1 y) (b8_set1 z) = b8_set1 (f x y z). Proof. reflexivity. Qed.

Lemma isa_rot_fx_exact_lane_equiv : forall q_max_u c,
  0 <= c <= U16_MAX ->
  b8_0 (isa_rot_fx_exact_b8 (b8_set1 q_max_u) (b8_set1 c)) = m_rot_fx_exact q_max_u c.
Proof.
  intros q_max_u c Hc.
  Opaque mant_at trib_at b8_set1 b8_map1 b8_map2 b8_map3.
  unfold isa_rot_fx_exact_b8, m_rot_fx_exact, code_r, code_neg,
         P16_CMAX, P16_SIGN, CODE_MAX16, SIGN16,
         b8_and, b8_sub, b8_srai, b8_lut_trib, b8_lut_mant,
         b8_mullo, b8_cmpgt, b8_select; cbv zeta.
  repeat (rewrite b8_set1_map1 || rewrite b8_set1_map2 || rewrite b8_set1_map3).
  rewrite b8_0_set1.
  unfold v32_cmpgt, v32_select.
  pose proof (land_cmax_bounds c Hc) as Hr. unfold P16_CMAX in Hr.
  set (r := Z.land c 32767) in *.
  destruct (Z.eq_dec r 0) as [->|Hr_nz].
  - simpl. destruct (Z.land c 32768 =? 0); reflexivity.
  - replace (0 <? r) with true by (symmetry; apply Z.ltb_lt; lia).
    replace (r =? 0) with false by (symmetry; apply Z.eqb_neq; lia).
    set (d := q_max_u - Z.shiftr r 8).
    destruct (Z.ltb_spec d 0) as [Hd_neg|Hd_nn].
    + replace (-1 <? d) with false by (symmetry; apply Z.ltb_ge; lia).
      simpl. destruct (Z.land c 32768 =? 0); reflexivity.
    + replace (-1 <? d) with true by (symmetry; apply Z.ltb_lt; lia).
      destruct (Z.leb_spec 15 d) as [Hd_hi|Hd_lo].
      * replace (d <? 15) with false by (symmetry; apply Z.ltb_ge; lia).
        simpl. destruct (Z.land c 32768 =? 0); reflexivity.
      * replace (d <? 15) with true by (symmetry; apply Z.ltb_lt; lia).
        replace (Z.min 16 (Z.max 0 (16 - d))) with (16 - d) by lia.
        set (mag := trib_at (16 - d) * mant_at (Z.land r 255)).
        change (Z.land (-1) (Z.land (-1) (-1)) =? 0) with false.
        destruct (Z.land c 32768 =? 0); cbn [negb]; lia.
  Transparent mant_at trib_at b8_set1 b8_map1 b8_map2 b8_map3.
Qed.

Definition horner_step_one (a m : Z) (qr : Z * Z) : Z * Z :=
  let '(q, r) := qr in
  let s := 2 * r + a in
  if 2 * m <=? s then (2 * q + 2, s - 2 * m)
  else if m <=? s then (2 * q + 1, s - m)
  else (2 * q, s).

Lemma isa_horner_step_set1 : forall a m q r,
  isa_horner_step_b8 (b8_set1 a) (b8_set1 m) (b8_set1 (m + m))
    (b8_set1 (m - 1)) (b8_set1 (m + m - 1)) (b8_set1 q, b8_set1 r) =
  (b8_set1 (fst (horner_step_one a m (q, r))),
   b8_set1 (snd (horner_step_one a m (q, r)))).
Proof.
  intros a m q r.
  Opaque b8_set1 b8_map1 b8_map2 b8_map3.
  unfold isa_horner_step_b8, horner_step_one, b8_add, b8_sub, b8_cmpgt, b8_select; cbv zeta.
  repeat (rewrite b8_set1_map1 || rewrite b8_set1_map2 || rewrite b8_set1_map3).
  unfold v32_cmpgt, v32_select.
  replace (r + r) with (2 * r) by lia.
  replace (q + q) with (2 * q) by lia.
  replace (m + m) with (2 * m) by lia.
  destruct (Z.leb_spec (2 * m) (2 * r + a)) as [H2|H2].
  - replace (2 * m - 1 <? 2 * r + a) with true by (symmetry; apply Z.ltb_lt; lia).
    simpl. reflexivity.
  - replace (2 * m - 1 <? 2 * r + a) with false by (symmetry; apply Z.ltb_ge; lia).
    destruct (Z.leb_spec m (2 * r + a)) as [H1|H1].
    + replace (m - 1 <? 2 * r + a) with true by (symmetry; apply Z.ltb_lt; lia).
      simpl. reflexivity.
    + replace (m - 1 <? 2 * r + a) with false by (symmetry; apply Z.ltb_ge; lia).
      simpl. reflexivity.
  Transparent b8_set1 b8_map1 b8_map2 b8_map3.
Qed.

Lemma horner_ones_divmod_succ : forall n a m s,
  horner_ones_divmod (S n) a m (fst s) (snd s) =
  horner_ones_divmod n a m (fst (horner_step_one a m s)) (snd (horner_step_one a m s)).
Proof.
  intros n a m [q r]. cbn [fst snd horner_ones_divmod]; unfold horner_step_one; cbv zeta.
  destruct (2 * m <=? 2 * r + a); [reflexivity|].
  destruct (m <=? 2 * r + a); reflexivity.
Qed.

Definition b8_pair (s : Z * Z) : b8_t * b8_t := (b8_set1 (fst s), b8_set1 (snd s)).

Lemma isa_horner_step_b8_pair : forall a m s,
  isa_horner_step_b8 (b8_set1 a) (b8_set1 m) (b8_set1 (m + m))
    (b8_set1 (m - 1)) (b8_set1 (m + m - 1)) (b8_pair s) =
  b8_pair (horner_step_one a m s).
Proof.
  intros a m [q r]. unfold b8_pair; cbn [fst snd]. apply isa_horner_step_set1.
Qed.

Lemma isa_quant_exact_finish_set1 : forall lvls fx ax m m1v q r,
  b8_0 (isa_quant_exact_finish_b8 lvls (b8_set1 fx) (b8_set1 ax) (b8_set1 m) (b8_set1 m1v) (b8_set1 q, b8_set1 r)) =
  let q_rnd := v32_select (v32_cmpgt (r + r) m1v) (q + 1) q in
  let mag0  := Z.min lvls (v32_select (v32_cmpgt ax m1v) lvls q_rnd) in
  let mag   := v32_select (v32_cmpgt m 0) mag0 0 in
  v32_select (v32_cmpgt 0 fx) (0 - mag) mag.
Proof.
  intros lvls fx ax m m1v q r.
  Opaque b8_set1 b8_map1 b8_map2 b8_map3.
  unfold isa_quant_exact_finish_b8, b8_select, b8_cmpgt, b8_min, b8_add, b8_sub; cbv zeta.
  repeat (rewrite b8_set1_map1 || rewrite b8_set1_map2 || rewrite b8_set1_map3).
  rewrite b8_0_set1.
  reflexivity.
  Transparent b8_set1 b8_map1 b8_map2 b8_map3.
Qed.

Theorem isa_quant_exact_b9_lane_equiv : forall fx max_abs,
  let mag := m_quant_lin_exact 9 (Z.abs fx) max_abs in
  b8_0 (isa_quant_exact_b9_b8 (b8_set1 fx) max_abs) = (if fx <? 0 then - mag else mag).
Proof.
  intros fx m mag. unfold mag, m_quant_lin_exact.
  Opaque b8_set1 b8_map1 b8_map2 b8_map3 b8_pair isa_horner_step_b8 isa_quant_exact_finish_b8.
  cbv beta delta [isa_quant_exact_b9_b8] zeta.
  change (m_lin_levels 9) with 511. change (Z.to_nat 9) with 9%nat.
  unfold b8_abs, b8_max, b8_min, b8_add, b8_sub.
  repeat (rewrite b8_set1_map1 || rewrite b8_set1_map2).
  change (b8_set1 0, b8_set1 0) with (b8_pair (0, 0)).
  set (av := Z.max 0 (Z.min (Z.abs fx) (m - 1))).
  replace (m + m - 1) with (m + m - 1) by reflexivity.
  do 9 rewrite isa_horner_step_b8_pair.
  set (s9 := horner_step_one av m (horner_step_one av m (horner_step_one av m
              (horner_step_one av m (horner_step_one av m (horner_step_one av m
              (horner_step_one av m (horner_step_one av m (horner_step_one av m (0, 0)))))))))).
  Transparent b8_pair isa_quant_exact_finish_b8.
  unfold b8_pair; rewrite isa_quant_exact_finish_set1; cbv zeta; unfold v32_cmpgt, v32_select.
  destruct (Z.leb_spec m 0) as [Hm0|Hmp].
  - replace (0 <? m) with false by (symmetry; apply Z.ltb_ge; lia).
    cbn [Z.eqb]. destruct (fx <? 0); reflexivity.
  - replace (0 <? m) with true by (symmetry; apply Z.ltb_lt; lia).
    destruct (Z.leb_spec m (Z.abs fx)) as [Hge|Hlt].
    + replace (m - 1 <? Z.abs fx) with true by (symmetry; apply Z.ltb_lt; lia).
      cbn [Z.eqb]. replace (Z.min 511 511) with 511 by lia.
      destruct (Z.ltb_spec fx 0); cbn [Z.eqb]; lia.
    + replace (m - 1 <? Z.abs fx) with false by (symmetry; apply Z.ltb_ge; lia).
      assert (Hav : av = Z.abs fx) by (unfold av; lia).
      assert (Hs : horner_ones_divmod 9 (Z.abs fx) m 0 0 = s9).
      { unfold s9; rewrite <- Hav.
        change (horner_ones_divmod 9 av m 0 0) with (horner_ones_divmod 9 av m (fst (0, 0)) (snd (0, 0))).
        do 9 rewrite horner_ones_divmod_succ.
        destruct (horner_step_one av m _); reflexivity. }
      rewrite Hs. destruct s9 as [qf rf]. cbn [fst snd].
      replace (rf + rf) with (2 * rf) by lia.
      destruct (Z.leb_spec m (2 * rf)) as [Hr1|Hr0].
      * replace (m - 1 <? 2 * rf) with true by (symmetry; apply Z.ltb_lt; lia).
        cbn [Z.eqb]. destruct (Z.ltb_spec fx 0); cbn [Z.eqb]; lia.
      * replace (m - 1 <? 2 * rf) with false by (symmetry; apply Z.ltb_ge; lia).
        cbn [Z.eqb]. destruct (Z.ltb_spec fx 0); cbn [Z.eqb]; lia.
  Transparent b8_set1 b8_map1 b8_map2 b8_map3 isa_horner_step_b8.
Qed.

Theorem isa_dot32_i16_b32_comm_sum : forall x w,
  isa_dot32_i16_b32 x w =
  let xl0 := b16_lo (b32_i16_lo x) in let xl1 := b16_hi (b32_i16_lo x) in
  let xh0 := b16_lo (b32_i16_hi x) in let xh1 := b16_hi (b32_i16_hi x) in
  let wl0 := b16_lo (b32_i16_lo w) in let wl1 := b16_hi (b32_i16_lo w) in
  let wh0 := b16_lo (b32_i16_hi w) in let wh1 := b16_hi (b32_i16_hi w) in
  b8_hsum (b8_mullo xl0 wl0) + b8_hsum (b8_mullo xl1 wl1) +
  b8_hsum (b8_mullo xh0 wh0) + b8_hsum (b8_mullo xh1 wh1).
Proof.
  intros [[xl0 xl1] [xh0 xh1]] [[wl0 wl1] [wh0 wh1]].
  Opaque Z.mul.
  unfold isa_dot32_i16_b32, b8_dot_i16, b8_dot_i16_quads, b8_hsum, b8_mullo, b8_map2; cbv zeta.
  cbn [b8_0 b8_1 b8_2 b8_3 b8_4 b8_5 b8_6 b8_7 b32_i16_lo b32_i16_hi b16_lo b16_hi].
  lia.
  Transparent Z.mul.
Qed.

Definition b8_fwht8 (x : b8_t) : b8_t := b8_bfly1 (b8_bfly2 (b8_bfly4 x)).

Lemma b8_bfly4_add : forall a b, b8_bfly4 (b8_add a b) = b8_add (b8_bfly4 a) (b8_bfly4 b).
Proof. intros [] []; unfold b8_bfly4, b8_add, b8_map2; cbn [b8_0 b8_1 b8_2 b8_3 b8_4 b8_5 b8_6 b8_7]; f_equal; lia. Qed.
Lemma b8_bfly2_add : forall a b, b8_bfly2 (b8_add a b) = b8_add (b8_bfly2 a) (b8_bfly2 b).
Proof. intros [] []; unfold b8_bfly2, b8_add, b8_map2; cbn [b8_0 b8_1 b8_2 b8_3 b8_4 b8_5 b8_6 b8_7]; f_equal; lia. Qed.
Lemma b8_bfly1_add : forall a b, b8_bfly1 (b8_add a b) = b8_add (b8_bfly1 a) (b8_bfly1 b).
Proof. intros [] []; unfold b8_bfly1, b8_add, b8_map2; cbn [b8_0 b8_1 b8_2 b8_3 b8_4 b8_5 b8_6 b8_7]; f_equal; lia. Qed.
Lemma b8_bfly4_sub : forall a b, b8_bfly4 (b8_sub a b) = b8_sub (b8_bfly4 a) (b8_bfly4 b).
Proof. intros [] []; unfold b8_bfly4, b8_sub, b8_map2; cbn [b8_0 b8_1 b8_2 b8_3 b8_4 b8_5 b8_6 b8_7]; f_equal; lia. Qed.
Lemma b8_bfly2_sub : forall a b, b8_bfly2 (b8_sub a b) = b8_sub (b8_bfly2 a) (b8_bfly2 b).
Proof. intros [] []; unfold b8_bfly2, b8_sub, b8_map2; cbn [b8_0 b8_1 b8_2 b8_3 b8_4 b8_5 b8_6 b8_7]; f_equal; lia. Qed.
Lemma b8_bfly1_sub : forall a b, b8_bfly1 (b8_sub a b) = b8_sub (b8_bfly1 a) (b8_bfly1 b).
Proof. intros [] []; unfold b8_bfly1, b8_sub, b8_map2; cbn [b8_0 b8_1 b8_2 b8_3 b8_4 b8_5 b8_6 b8_7]; f_equal; lia. Qed.

Lemma b8_fwht8_add : forall a b, b8_fwht8 (b8_add a b) = b8_add (b8_fwht8 a) (b8_fwht8 b).
Proof.
  intros a b. Opaque b8_add b8_bfly1 b8_bfly2 b8_bfly4. unfold b8_fwht8.
  rewrite b8_bfly4_add, b8_bfly2_add, b8_bfly1_add. reflexivity.
  Transparent b8_add b8_bfly1 b8_bfly2 b8_bfly4.
Qed.

Lemma b8_fwht8_sub : forall a b, b8_fwht8 (b8_sub a b) = b8_sub (b8_fwht8 a) (b8_fwht8 b).
Proof.
  intros a b. Opaque b8_sub b8_bfly1 b8_bfly2 b8_bfly4. unfold b8_fwht8.
  rewrite b8_bfly4_sub, b8_bfly2_sub, b8_bfly1_sub. reflexivity.
  Transparent b8_sub b8_bfly1 b8_bfly2 b8_bfly4.
Qed.

Lemma b8_bfly4_1 : forall x, b8_bfly4 (b8_bfly1 x) = b8_bfly1 (b8_bfly4 x).
Proof. intros []; unfold b8_bfly4, b8_bfly1; cbn [b8_0 b8_1 b8_2 b8_3 b8_4 b8_5 b8_6 b8_7]; f_equal; lia. Qed.
Lemma b8_bfly4_2 : forall x, b8_bfly4 (b8_bfly2 x) = b8_bfly2 (b8_bfly4 x).
Proof. intros []; unfold b8_bfly4, b8_bfly2; cbn [b8_0 b8_1 b8_2 b8_3 b8_4 b8_5 b8_6 b8_7]; f_equal; lia. Qed.
Lemma b8_bfly2_1 : forall x, b8_bfly2 (b8_bfly1 x) = b8_bfly1 (b8_bfly2 x).
Proof. intros []; unfold b8_bfly2, b8_bfly1; cbn [b8_0 b8_1 b8_2 b8_3 b8_4 b8_5 b8_6 b8_7]; f_equal; lia. Qed.
Lemma b8_bfly4_inv : forall x, b8_bfly4 (b8_bfly4 x) = b8_mullo x (b8_set1 2).
Proof. intros []; unfold b8_bfly4, b8_mullo, b8_set1, b8_map2; cbn [b8_0 b8_1 b8_2 b8_3 b8_4 b8_5 b8_6 b8_7]; f_equal; lia. Qed.
Lemma b8_bfly2_inv : forall x, b8_bfly2 (b8_bfly2 x) = b8_mullo x (b8_set1 2).
Proof. intros []; unfold b8_bfly2, b8_mullo, b8_set1, b8_map2; cbn [b8_0 b8_1 b8_2 b8_3 b8_4 b8_5 b8_6 b8_7]; f_equal; lia. Qed.
Lemma b8_bfly1_inv : forall x, b8_bfly1 (b8_bfly1 x) = b8_mullo x (b8_set1 2).
Proof. intros []; unfold b8_bfly1, b8_mullo, b8_set1, b8_map2; cbn [b8_0 b8_1 b8_2 b8_3 b8_4 b8_5 b8_6 b8_7]; f_equal; lia. Qed.
Lemma b8_fwht8_inv : forall x, b8_fwht8 (b8_fwht8 x) = b8_mullo x (b8_set1 8).
Proof.
  intros x.
  Opaque b8_bfly1 b8_bfly2 b8_bfly4 b8_mullo b8_set1.
  unfold b8_fwht8.
  rewrite b8_bfly4_1, b8_bfly4_2, b8_bfly4_inv, b8_bfly2_1, b8_bfly2_inv, b8_bfly1_inv.
  Transparent b8_mullo b8_set1.
  destruct x; unfold b8_mullo, b8_set1, b8_map2; cbn [b8_0 b8_1 b8_2 b8_3 b8_4 b8_5 b8_6 b8_7]; f_equal; lia.
  Transparent b8_bfly1 b8_bfly2 b8_bfly4.
Qed.

Lemma isa_fwht32_step : forall r0 r1 r2 r3,
  isa_fwht32_b32 (mk_b32_i32 r0 r1 r2 r3) =
  let t0 := b8_add r0 r2 in let t2 := b8_sub r0 r2 in
  let t1 := b8_add r1 r3 in let t3 := b8_sub r1 r3 in
  mk_b32_i32 (b8_fwht8 (b8_add t0 t1)) (b8_fwht8 (b8_sub t0 t1))
             (b8_fwht8 (b8_add t2 t3)) (b8_fwht8 (b8_sub t2 t3)).
Proof.
  intros r0 r1 r2 r3.
  Opaque b8_add b8_sub b8_bfly1 b8_bfly2 b8_bfly4.
  unfold isa_fwht32_b32, b8_fwht8; reflexivity.
  Transparent b8_add b8_sub b8_bfly1 b8_bfly2 b8_bfly4.
Qed.

Lemma fwht4_z_0 : forall a b c d : Z,
  ((((a + c) + (b + d)) + ((a - c) + (b - d))) + (((a + c) - (b + d)) + ((a - c) - (b - d)))) * 8 = a * 32.
Proof. intros; lia. Qed.
Lemma fwht4_z_1 : forall a b c d : Z,
  ((((a + c) + (b + d)) + ((a - c) + (b - d))) - (((a + c) - (b + d)) + ((a - c) - (b - d)))) * 8 = b * 32.
Proof. intros; lia. Qed.
Lemma fwht4_z_2 : forall a b c d : Z,
  ((((a + c) + (b + d)) - ((a - c) + (b - d))) + (((a + c) - (b + d)) - ((a - c) - (b - d)))) * 8 = c * 32.
Proof. intros; lia. Qed.
Lemma fwht4_z_3 : forall a b c d : Z,
  ((((a + c) + (b + d)) - ((a - c) + (b - d))) - (((a + c) - (b + d)) - ((a - c) - (b - d)))) * 8 = d * 32.
Proof. intros; lia. Qed.

Lemma b8_fwht4_inv : forall r0 r1 r2 r3,
  let t0 := b8_add r0 r2 in let t2 := b8_sub r0 r2 in
  let t1 := b8_add r1 r3 in let t3 := b8_sub r1 r3 in
  let u0 := b8_add t0 t1 in let u1 := b8_sub t0 t1 in
  let u2 := b8_add t2 t3 in let u3 := b8_sub t2 t3 in
  let v0 := b8_add u0 u2 in let v2 := b8_sub u0 u2 in
  let v1 := b8_add u1 u3 in let v3 := b8_sub u1 u3 in
  b8_mullo (b8_add v0 v1) (b8_set1 8) = b8_mullo r0 (b8_set1 32) /\
  b8_mullo (b8_sub v0 v1) (b8_set1 8) = b8_mullo r1 (b8_set1 32) /\
  b8_mullo (b8_add v2 v3) (b8_set1 8) = b8_mullo r2 (b8_set1 32) /\
  b8_mullo (b8_sub v2 v3) (b8_set1 8) = b8_mullo r3 (b8_set1 32).
Proof.
  intros r0 r1 r2 r3; cbv zeta; unfold b8_add, b8_sub, b8_mullo, b8_set1, b8_map2;
    cbn [b8_0 b8_1 b8_2 b8_3 b8_4 b8_5 b8_6 b8_7].
  repeat split; f_equal;
    (apply fwht4_z_0 || apply fwht4_z_1 || apply fwht4_z_2 || apply fwht4_z_3).
Qed.

Theorem isa_fwht32_involutive_scaled : forall x,
  let y := isa_fwht32_b32 (isa_fwht32_b32 x) in
  b32_i32_0 y = b8_mullo (b32_i32_0 x) (b8_set1 32) /\
  b32_i32_1 y = b8_mullo (b32_i32_1 x) (b8_set1 32) /\
  b32_i32_2 y = b8_mullo (b32_i32_2 x) (b8_set1 32) /\
  b32_i32_3 y = b8_mullo (b32_i32_3 x) (b8_set1 32).
Proof.
  intros [r0 r1 r2 r3]; cbv zeta.
  Opaque b8_add b8_sub b8_mullo b8_set1 b8_fwht8.
  rewrite !isa_fwht32_step; cbv zeta; cbn [b32_i32_0 b32_i32_1 b32_i32_2 b32_i32_3].
  repeat (rewrite <- b8_fwht8_add || rewrite <- b8_fwht8_sub).
  rewrite !b8_fwht8_inv.
  Transparent b8_add b8_sub b8_mullo b8_set1 b8_fwht8.
  exact (b8_fwht4_inv r0 r1 r2 r3).
Qed.

Theorem dot32_q8_no_overflow : forall dot32 sc,
  -516128 <= dot32 <= 516128 ->
  0 <= sc <= 1732 ->
  -893933696 <= dot32 * sc <= 893933696 /\
  -111741712 <= Z.shiftr (dot32 * sc) 3 <= 111741712 /\
  16 * 111741712 <= 2147483647.
Proof.
  intros dot32 sc Hd Hsc.
  assert (Hp : -893933696 <= dot32 * sc <= 893933696) by nia.
  rewrite Z.shiftr_div_pow2 by lia. change (2 ^ 3) with 8.
  pose proof (Z.div_mod (dot32 * sc) 8 ltac:(lia)) as Hdm.
  pose proof (Z.mod_pos_bound (dot32 * sc) 8 ltac:(lia)) as Hrm.
  lia.
Qed.

Theorem b8_shr3_sum_vs_sum_shr3 : forall x : b8_t,
  0 <= Z.shiftr (b8_hsum x) 3 - b8_hsum (b8_srai x 3) <= 7.
Proof.
  intros [x0 x1 x2 x3 x4 x5 x6 x7].
  unfold b8_hsum, b8_srai, b8_map1; cbn [b8_0 b8_1 b8_2 b8_3 b8_4 b8_5 b8_6 b8_7].
  rewrite !Z.shiftr_div_pow2 by lia. change (2 ^ 3) with 8.
  pose proof (Z.div_mod x0 8 ltac:(lia)); pose proof (Z.mod_pos_bound x0 8 ltac:(lia)).
  pose proof (Z.div_mod x1 8 ltac:(lia)); pose proof (Z.mod_pos_bound x1 8 ltac:(lia)).
  pose proof (Z.div_mod x2 8 ltac:(lia)); pose proof (Z.mod_pos_bound x2 8 ltac:(lia)).
  pose proof (Z.div_mod x3 8 ltac:(lia)); pose proof (Z.mod_pos_bound x3 8 ltac:(lia)).
  pose proof (Z.div_mod x4 8 ltac:(lia)); pose proof (Z.mod_pos_bound x4 8 ltac:(lia)).
  pose proof (Z.div_mod x5 8 ltac:(lia)); pose proof (Z.mod_pos_bound x5 8 ltac:(lia)).
  pose proof (Z.div_mod x6 8 ltac:(lia)); pose proof (Z.mod_pos_bound x6 8 ltac:(lia)).
  pose proof (Z.div_mod x7 8 ltac:(lia)); pose proof (Z.mod_pos_bound x7 8 ltac:(lia)).
  pose proof (Z.div_mod (x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7) 8 ltac:(lia)).
  pose proof (Z.mod_pos_bound (x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7) 8 ltac:(lia)).
  lia.
Qed.

Corollary dot32_q8_vs_quad4_err_bound : forall vx w sc,
  0 <= dot32_q8_term vx w sc - b8_hsum (b8_srai (b8_mac_i8 (b8_set1 0) vx w sc) 3) <= 7.
Proof.
  intros vx w sc.
  unfold dot32_q8_term, b8_mac_i8.
  set (q := b8_dot_i8_quads vx w).
  assert (Hm : b8_add (b8_set1 0) (b8_mullo q (b8_set1 sc)) = b8_mullo q (b8_set1 sc)).
  { destruct q; unfold b8_add, b8_mullo, b8_set1, b8_map2;
      cbn [b8_0 b8_1 b8_2 b8_3 b8_4 b8_5 b8_6 b8_7]; f_equal; lia. }
  assert (Hs : b8_hsum q * sc = b8_hsum (b8_mullo q (b8_set1 sc))).
  { destruct q; unfold b8_hsum, b8_mullo, b8_set1, b8_map2;
      cbn [b8_0 b8_1 b8_2 b8_3 b8_4 b8_5 b8_6 b8_7]; nia. }
  rewrite Hm, Hs.
  apply b8_shr3_sum_vs_sum_shr3.
Qed.

