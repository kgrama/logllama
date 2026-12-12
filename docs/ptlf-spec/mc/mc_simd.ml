(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* mc_simd.ml -- Direct-MC MIR definitions for ptlf_simd runtime.        *)
(*                                                                       *)
(* Target-independent vectorized SIMD loops (automatically lowered to    *)
(* 16-lane AVX2, 32-lane AVX-512, or 8-lane AArch64 NEON ELF64 code).    *)
(* ===================================================================== *)

open Mir
open Mc_lemmas

let v16_lanes b = let r = vreg b TI64 in ins b (IV16Lanes r); r
let v16_loadu b p = let r = vreg b TV16 in ins b (IV16LoadU (r, p)); r
let v16_loadu_u8 b p = let r = vreg b TV16 in ins b (IV16LoadU8 (r, p)); r
let v16_storeu b p v = ins b (IV16StoreU (p, v))
let v16_set1 b s = let r = vreg b TV16 in ins b (IV16Op (r, V16Set1, [s])); r
let v16_max_u16 b x y = let r = vreg b TV16 in ins b (IV16Op (r, V16MaxU16, [x; y])); r
let v16_hmax_u16 b x = let r = vreg b TI32 in ins b (IV16HMaxU16 (r, x)); r

let while_cond b cond_fn body_fn =
  let lh = lbl b and lb = lbl b and le = lbl b in
  term b (TJmp lh);
  bind b lh;
  let c = cond_fn () in
  term b (TBr (c, lb, le));
  bind b lb;
  body_fn ();
  term b (TJmp lh);
  bind b le

(* Helper: vectorized u16 binary op loop + scalar tail *)
let def_u16_bin_vec name v16_fn s_fn =
  def_fn name [("dst", TPtr); ("a", TPtr); ("b", TPtr); ("n", TI64)] TVoid (fun b -> function [dst; pa; pb; n] ->
    let lanes = v16_lanes b in
    let i = vreg b TI64 in mov b i (c64 b 0);
    while_cond b
      (fun () -> bin64 b B64CmpULe (bin64 b B64Add i lanes) n)
      (fun () ->
        let va = v16_loadu b (ptr_idx2 b pa i) in
        let vb = v16_loadu b (ptr_idx2 b pb i) in
        let vr = call b TV16 v16_fn [va; vb] in
        v16_storeu b (ptr_idx2 b dst i) vr;
        mov b i (bin64 b B64Add i lanes));
    while_cond b
      (fun () -> bin64 b B64CmpULt i n)
      (fun () ->
        let sa = ld b WU16 (ptr_idx2 b pa i) 0 in
        let sb = ld b WU16 (ptr_idx2 b pb i) 0 in
        st b WU16 (ptr_idx2 b dst i) 0 (call b TI32 s_fn [sa; sb]);
        mov b i (bin64 b B64Add i (c64 b 1)));
    term b TRetVoid | _ -> assert false)

(* Helper: vectorized u16 unary op loop + scalar tail *)
let def_u16_un_vec name v16_fn s_fn =
  def_fn name [("dst", TPtr); ("src", TPtr); ("n", TI64)] TVoid (fun b -> function [dst; src; n] ->
    let lanes = v16_lanes b in
    let i = vreg b TI64 in mov b i (c64 b 0);
    while_cond b
      (fun () -> bin64 b B64CmpULe (bin64 b B64Add i lanes) n)
      (fun () ->
        let va = v16_loadu b (ptr_idx2 b src i) in
        let vr = call b TV16 v16_fn [va] in
        v16_storeu b (ptr_idx2 b dst i) vr;
        mov b i (bin64 b B64Add i lanes));
    while_cond b
      (fun () -> bin64 b B64CmpULt i n)
      (fun () ->
        let sa = ld b WU16 (ptr_idx2 b src i) 0 in
        st b WU16 (ptr_idx2 b dst i) 0 (call b TI32 s_fn [sa]);
        mov b i (bin64 b B64Add i (c64 b 1)));
    term b TRetVoid | _ -> assert false)

(* Helper: vectorized u16 scalar-broadcast op loop + scalar tail *)
let def_u16_scalar_vec name v16_fn s_fn =
  def_fn name [("dst", TPtr); ("a", TPtr); ("s", TI32); ("n", TI64)] TVoid (fun b -> function [dst; pa; s; n] ->
    let s16 = bin b BAnd s (c32 b 0xffff) in
    let vs = v16_set1 b s16 in
    let lanes = v16_lanes b in
    let i = vreg b TI64 in mov b i (c64 b 0);
    while_cond b
      (fun () -> bin64 b B64CmpULe (bin64 b B64Add i lanes) n)
      (fun () ->
        let va = v16_loadu b (ptr_idx2 b pa i) in
        let vr = call b TV16 v16_fn [va; vs] in
        v16_storeu b (ptr_idx2 b dst i) vr;
        mov b i (bin64 b B64Add i lanes));
    while_cond b
      (fun () -> bin64 b B64CmpULt i n)
      (fun () ->
        let sa = ld b WU16 (ptr_idx2 b pa i) 0 in
        st b WU16 (ptr_idx2 b dst i) 0 (call b TI32 s_fn [sa; s16]);
        mov b i (bin64 b B64Add i (c64 b 1)));
    term b TRetVoid | _ -> assert false)

let simd_funcs () : func list = [
  def_fn "ptlf_m32_mixed_rel_prod_vec"
    [("out", TPtr); ("Bw", TI32); ("Ba", TI32); ("ws", TPtr); ("as_", TPtr); ("n", TI64)] TVoid
    (fun b -> function [out; bw; ba; ws; as_; n] ->
      let v_lw = v16_set1 b (call b TI32 "ptlf_ext_m32_levels" [bw]) in
      let v_la = v16_set1 b (call b TI32 "ptlf_ext_m32_levels" [ba]) in
      let v_sw = v16_set1 b (call b TI32 "ptlf_ext_m32_stride" [bw]) in
      let v_sa = v16_set1 b (call b TI32 "ptlf_ext_m32_stride" [ba]) in
      let lanes = v16_lanes b in
      let i = vreg b TI64 in mov b i (c64 b 0);
      while_cond b
        (fun () -> bin64 b B64CmpULe (bin64 b B64Add i lanes) n)
        (fun () ->
          let vw = v16_loadu_u8 b (ptr_add b ws i) in
          let va = v16_loadu_u8 b (ptr_add b as_ i) in
          let vr = call b TV16 "ptlf_ext_isa_m32_mixed_rel_prod_v16" [v_lw; v_sw; v_la; v_sa; vw; va] in
          v16_storeu b (ptr_idx2 b out i) vr;
          mov b i (bin64 b B64Add i lanes));
      while_cond b
        (fun () -> bin64 b B64CmpULt i n)
        (fun () ->
          let qw = call b TI32 "m32_unpack_u8" [ld b WU8 (ptr_add b ws i) 0] in
          let qa = call b TI32 "m32_unpack_u8" [ld b WU8 (ptr_add b as_ i) 0] in
          st b WU16 (ptr_idx2 b out i) 0 (call b TI32 "m32_mixed_rel_prod" [bw; ba; qw; qa]);
          mov b i (bin64 b B64Add i (c64 b 1)));
      term b TRetVoid | _ -> assert false);

  def_u16_bin_vec "ptlf_p16_mul_vec" "ptlf_ext_isa_p16_mul_v16" "p16_mul";
  def_u16_bin_vec "ptlf_p16_div_vec" "ptlf_ext_isa_p16_div_v16" "p16_div";
  def_u16_scalar_vec "ptlf_p16_div_scalar_vec" "ptlf_ext_isa_p16_div_v16" "p16_div";
  def_u16_scalar_vec "ptlf_p16_mul_scalar_vec" "ptlf_ext_isa_p16_mul_v16" "p16_mul";
  def_u16_un_vec "ptlf_p16_relu_vec" "ptlf_ext_isa_p16_relu_v16" "p16_relu";
  def_u16_un_vec "ptlf_p16_neg_vec"  "ptlf_ext_isa_p16_neg_v16"  "p16_neg";
  def_u16_bin_vec "ptlf_p16_add_vec" "ptlf_ext_isa_p16_add_v16" "p16_add";
  def_u16_bin_vec "ptlf_p16_sub_vec" "ptlf_ext_isa_p16_sub_v16" "p16_sub";

  def_fn "ptlf_p16_exp_vec" [("dst", TPtr); ("src", TPtr); ("n", TI64)] TVoid (fun b -> function [dst; src; n] ->
    for_u64 b (c64 b 0) n (c64 b 1) (fun i ->
      st b WU16 (ptr_idx2 b dst i) 0 (call b TI32 "p16_exp" [ld b WU16 (ptr_idx2 b src i) 0]));
    term b TRetVoid | _ -> assert false);

  def_fn "ptlf_p16_silu_vec" [("dst", TPtr); ("src", TPtr); ("n", TI64)] TVoid (fun b -> function [dst; src; n] ->
    for_u64 b (c64 b 0) n (c64 b 1) (fun i ->
      st b WU16 (ptr_idx2 b dst i) 0 (call b TI32 "p16_silu" [ld b WU16 (ptr_idx2 b src i) 0]));
    term b TRetVoid | _ -> assert false);

  def_fn "ptlf_p16_swiglu_vec" [("dst", TPtr); ("gate", TPtr); ("up", TPtr); ("n", TI64)] TVoid (fun b -> function [dst; gate; up; n] ->
    callv b "ptlf_p16_silu_vec" [dst; gate; n];
    callv b "ptlf_p16_mul_vec" [dst; dst; up; n];
    term b TRetVoid | _ -> assert false);

  def_fn "ptlf_fwht32_vec" [("v", TPtr)] TVoid (fun b -> function [v] ->
    callv b "p16_fwht" [c32 b 5; v];
    for_u64 b (c64 b 0) (c64 b 32) (c64 b 1) (fun i ->
      let p = ptr_idx2 b v i in
      st b WU16 p 0 (call b TI32 "p16_shift_rung" [c32 b (-3); ld b WU16 p 0]));
    term b TRetVoid | _ -> assert false);

  def_fn "ptlf_p16_max_r_vec_simd" [("v", TPtr); ("n", TI64)] TI32 (fun b -> function [v; n] ->
    let lanes = v16_lanes b in
    let vmax = vreg b TV16 in mov b vmax (v16_set1 b (c32 b 0));
    let i = vreg b TI64 in mov b i (c64 b 0);
    while_cond b
      (fun () -> bin64 b B64CmpULe (bin64 b B64Add i lanes) n)
      (fun () ->
        let cr = call b TV16 "ptlf_ext_isa_p16_code_r_v16" [v16_loadu b (ptr_idx2 b v i)] in
        mov b vmax (v16_max_u16 b vmax cr);
        mov b i (bin64 b B64Add i lanes));
    let r_max = vreg b TI32 in mov b r_max (v16_hmax_u16 b vmax);
    while_cond b
      (fun () -> bin64 b B64CmpULt i n)
      (fun () ->
        let r = bin b BAnd (ld b WU16 (ptr_idx2 b v i) 0) (c32 b 32767) in
        if_then b (bin b BCmpGt r r_max) (fun () -> mov b r_max r);
        mov b i (bin64 b B64Add i (c64 b 1)));
    term b (TRet r_max) | _ -> assert false);

  def_fn "ptlf_p16_sum_block_acc" [("v", TPtr); ("n", TI64); ("r_max", TI32); ("out_q", TPtr)] TI32
    (fun b -> function [v; n; r_max_in; out_q] ->
      let r_max = bin b BAnd r_max_in (c32 b 0xffff) in
      let ret_v = vreg b TI32 in mov b ret_v (c32 b 0);
      if_else b (bin b BCmpEq r_max (c32 b 0))
        (fun () -> st b WI32 out_q 0 (c32 b 0))
        (fun () ->
          let mant = call b TPtr "p16_mant_table" [] in
          let inv_q = call b TPtr "p16_inv_q_table" [] in
          let q_max_u = bin b BU32Shr r_max (c32 b 8) in
          let q_max = bin b BSub q_max_u (c32 b 64) in
          let sum = vreg b TI32 in mov b sum (c32 b 0);
          for_u64 b (c64 b 0) n (c64 b 1) (fun i ->
            let cv = ld b WU16 (ptr_idx2 b v i) 0 in
            let r = bin b BAnd cv (c32 b 32767) in
            if_then b (bin b BCmpNe r (c32 b 0)) (fun () ->
              let d = bin b BSub q_max_u (bin b BU32Shr r (c32 b 8)) in
              if_then b (bin b BCmpLt d (c32 b 14)) (fun () ->
                let mk = ld b WI32 (ptr_idx4 b mant (i32_to_i64z b (bin b BAnd r (c32 b 255)))) 0 in
                let iq = ld b WI32 (ptr_idx4 b inv_q (i32_to_i64z b d)) 0 in
                let vl = bin b BMul mk iq in
                if_else b (bin b BAnd cv (c32 b 32768))
                  (fun () -> mov b sum (bin b BSub sum vl))
                  (fun () -> mov b sum (bin b BAdd sum vl)))));
          if_else b (bin b BCmpEq sum (c32 b 0))
            (fun () -> st b WI32 out_q 0 (c32 b 0))
            (fun () ->
              let s = call b TI32 "ptlf_ext_abs" [sum] in
              if_else b (bin b BCmpLt s (c32 b 16384))
                (fun () ->
                  let exact = call b TI32 "p16_sum_kahan" [v; n] in
                  let re = call b TI32 "p16_code_r" [exact] in
                  if_else b (bin b BCmpEq re (c32 b 0))
                    (fun () -> st b WI32 out_q 0 (c32 b 0))
                    (fun () ->
                      st b WI32 out_q 0 (bin b BSub (bin b BU32Shr re (c32 b 8)) (c32 b 64));
                      let vl = bin b BLsl (ld b WI32 (ptr_idx4 b mant (i32_to_i64z b (bin b BAnd re (c32 b 255)))) 0) (c32 b 1) in
                      if_else b (bin b BAnd exact (c32 b 32768))
                        (fun () -> mov b ret_v (unop b UNeg vl))
                        (fun () -> mov b ret_v vl)))
                (fun () ->
                  st b WI32 out_q 0 q_max;
                  mov b ret_v (bin b BAsr sum (c32 b 10)))));
      term b (TRet ret_v) | _ -> assert false);

  def_fn "ptlf_acc_merge" [("acc", TPtr); ("c_sum", TI32); ("c_q", TI32)] TVoid
    (fun b -> function [acc; c_sum; c_q] ->
      if_then b (bin b BCmpNe c_sum (c32 b 0)) (fun () ->
        let asum = ld b WI32 acc 0 in
        if_else b (bin b BCmpEq asum (c32 b 0))
          (fun () -> st b WI32 acc 0 c_sum; st b WI32 acc 4 c_q)
          (fun () ->
            let inv_q = call b TPtr "p16_inv_q_table" [] in
            let aq = ld b WI32 acc 4 in
            if_else b (bin b BCmpEq c_q aq)
              (fun () -> st b WI32 acc 0 (bin b BAdd asum c_sum))
              (fun () ->
                if_else b (bin b BCmpGt c_q aq)
                  (fun () ->
                    let d = bin b BSub c_q aq in
                    let sc = vreg b TI32 in mov b sc (c32 b 0);
                    if_then b (bin b BCmpLt d (c32 b 14)) (fun () ->
                      let iq = ld b WI32 (ptr_idx4 b inv_q (i32_to_i64z b d)) 0 in
                      mov b sc (bin b BAsr (bin b BMul asum iq) (c32 b 11)));
                    st b WI32 acc 0 (bin b BAdd c_sum sc);
                    st b WI32 acc 4 c_q)
                  (fun () ->
                    let d = bin b BSub aq c_q in
                    if_then b (bin b BCmpLt d (c32 b 14)) (fun () ->
                      let iq = ld b WI32 (ptr_idx4 b inv_q (i32_to_i64z b d)) 0 in
                      let sc = bin b BAsr (bin b BMul c_sum iq) (c32 b 11) in
                      st b WI32 acc 0 (bin b BAdd asum sc)))));
        while_cond b
          (fun () -> bin b BCmpGe (call b TI32 "ptlf_ext_abs" [ld b WI32 acc 0]) (c32 b 1048576))
          (fun () ->
            let norm = call b (TStruct "pair2") "ptlf_ext_acc_norm1" [ld b WI32 acc 0; ld b WI32 acc 4] in
            let ns = vreg b TI32 and nq = vreg b TI32 in
            ins b (IStructGet (ns, norm, "pair2", 0));
            ins b (IStructGet (nq, norm, "pair2", 1));
            st b WI32 acc 0 ns;
            st b WI32 acc 4 nq));
      term b TRetVoid | _ -> assert false);

  def_fn "ptlf_acc_finish" [("acc", TStruct "pair2")] TI32 (fun b -> function [acc] ->
    let asum = vreg b TI32 and aq = vreg b TI32 in
    ins b (IStructGet (asum, acc, "pair2", 0));
    ins b (IStructGet (aq, acc, "pair2", 1));
    let ret_v = vreg b TI32 in mov b ret_v (c32 b 0);
    if_then b (bin b BCmpNe asum (c32 b 0)) (fun () ->
      let neg = bin b BCmpLt asum (c32 b 0) in
      let s = vreg b TI32 in
      if_else b neg (fun () -> mov b s (unop b UNeg asum)) (fun () -> mov b s asum);
      while_cond b
        (fun () -> bin b BCmpGe s (c32 b 1048576))
        (fun () ->
          mov b s (bin b BAsr (bin b BMul s (c32 b 1113)) (c32 b 11));
          mov b aq (bin b BAdd aq (c32 b 1)));
      mov b ret_v (call b TI32 "p16_encode_mant" [neg; aq; bin b BLsl s (c32 b 10)]));
    term b (TRet ret_v) | _ -> assert false);

  def_fn "ptlf_p16_sum_block256_rmax_vec" [("v", TPtr); ("n", TI64); ("r_max", TI32)] TI32
    (fun b -> function [v; n; r_max_in] ->
      let r_max = bin b BAnd r_max_in (c32 b 0xffff) in
      let ret_v = vreg b TI32 in mov b ret_v (c32 b 0);
      if_then b (bin b BCmpNe r_max (c32 b 0)) (fun () ->
        let mant = call b TPtr "p16_mant_table" [] in
        let inv_q = call b TPtr "p16_inv_q_table" [] in
        let q_max_u = bin b BU32Shr r_max (c32 b 8) in
        let q_max = bin b BSub q_max_u (c32 b 64) in
        let sum = vreg b TI32 in mov b sum (c32 b 0);
        for_u64 b (c64 b 0) n (c64 b 1) (fun i ->
          let cv = ld b WU16 (ptr_idx2 b v i) 0 in
          let r = bin b BAnd cv (c32 b 32767) in
          if_then b (bin b BCmpNe r (c32 b 0)) (fun () ->
            let d = bin b BSub q_max_u (bin b BU32Shr r (c32 b 8)) in
            if_then b (bin b BCmpLt d (c32 b 14)) (fun () ->
              let mk = ld b WI32 (ptr_idx4 b mant (i32_to_i64z b (bin b BAnd r (c32 b 255)))) 0 in
              let iq = ld b WI32 (ptr_idx4 b inv_q (i32_to_i64z b d)) 0 in
              let vl = bin b BMul mk iq in
              if_else b (bin b BAnd cv (c32 b 32768))
                (fun () -> mov b sum (bin b BSub sum vl))
                (fun () -> mov b sum (bin b BAdd sum vl)))));
        if_then b (bin b BCmpNe sum (c32 b 0)) (fun () ->
          let neg = bin b BCmpLt sum (c32 b 0) in
          let s = vreg b TI32 in
          if_else b neg (fun () -> mov b s (unop b UNeg sum)) (fun () -> mov b s sum);
          if_else b (bin b BCmpLt s (c32 b 16384))
            (fun () -> mov b ret_v (call b TI32 "p16_sum_kahan" [v; n]))
            (fun () -> mov b ret_v (call b TI32 "p16_encode_mant" [neg; q_max; s]))));
      term b (TRet ret_v) | _ -> assert false);

  def_fn "ptlf_p16_sum_block256_vec" [("v", TPtr); ("n", TI64)] TI32 (fun b -> function [v; n] ->
    let rm = call b TI32 "ptlf_p16_max_r_vec_simd" [v; n] in
    term b (TRet (call b TI32 "ptlf_p16_sum_block256_rmax_vec" [v; n; rm])) | _ -> assert false);

  def_fn "ptlf_p16_sum32_vec" [("v", TPtr)] TI32 (fun b -> function [v] ->
    term b (TRet (call b TI32 "ptlf_p16_sum_block256_vec" [v; c64 b 32])) | _ -> assert false);

  def_fn "ptlf_p16_sum_n_vec" [("v", TPtr); ("n", TI64)] TI32 (fun b -> function [v; n] ->
    let ret_v = vreg b TI32 in
    if_else b (bin64 b B64CmpULe n (c64 b 256))
      (fun () -> mov b ret_v (call b TI32 "ptlf_p16_sum_block256_vec" [v; n]))
      (fun () ->
        let partials = alloca b 512 in
        let np = vreg b TI64 in mov b np (c64 b 0);
        let off = vreg b TI64 in mov b off (c64 b 0);
        while_cond b
          (fun () -> bin b BAnd (bin64 b B64CmpULt off n) (bin64 b B64CmpULt np (c64 b 256)))
          (fun () ->
            let rem = bin64 b B64Sub n off in
            let len = vreg b TI64 in
            if_else b (bin64 b B64CmpULt rem (c64 b 256))
              (fun () -> mov b len rem)
              (fun () -> mov b len (c64 b 256));
            let s = call b TI32 "ptlf_p16_sum_block256_vec" [ptr_idx2 b v off; len] in
            st b WU16 (ptr_idx2 b partials np) 0 s;
            mov b np (bin64 b B64Add np (c64 b 1));
            mov b off (bin64 b B64Add off (c64 b 256)));
        mov b ret_v (call b TI32 "ptlf_p16_sum_block256_vec" [partials; np]));
    term b (TRet ret_v) | _ -> assert false);

  def_fn "ptlf_p16_softmax_vec" [("dst", TPtr); ("x", TPtr); ("n", TI64)] TVoid (fun b -> function [dst; x; n] ->
    if_then b (bin64 b B64CmpNe n (c64 b 0)) (fun () ->
      let p16_key v =
        let r = bin b BAnd v (c32 b 0x7FFF) in
        let k = vreg b TI32 in
        if_else b (bin b BCmpNe (bin b BAnd v (c32 b 0x8000)) (c32 b 0))
          (fun () -> mov b k (unop b UNeg r))
          (fun () -> mov b k r);
        k
      in
      let mx = vreg b TI32 in mov b mx (ld b WU16 x 0);
      let mx_k = vreg b TI32 in mov b mx_k (p16_key mx);
      for_u64 b (c64 b 1) n (c64 b 1) (fun i ->
        let xi = ld b WU16 (ptr_idx2 b x i) 0 in
        let xk = p16_key xi in
        if_then b (bin b BCmpGe xk mx_k) (fun () -> mov b mx xi; mov b mx_k xk));
      let vmx = v16_set1 b mx in
      let lanes = v16_lanes b in
      let i = vreg b TI64 in mov b i (c64 b 0);
      while_cond b
        (fun () -> bin64 b B64CmpULe (bin64 b B64Add i lanes) n)
        (fun () ->
          let vr = call b TV16 "ptlf_ext_isa_p16_sub_v16" [v16_loadu b (ptr_idx2 b x i); vmx] in
          v16_storeu b (ptr_idx2 b dst i) vr;
          mov b i (bin64 b B64Add i lanes));
      while_cond b
        (fun () -> bin64 b B64CmpULt i n)
        (fun () ->
          st b WU16 (ptr_idx2 b dst i) 0 (call b TI32 "p16_sub" [ld b WU16 (ptr_idx2 b x i) 0; mx]);
          mov b i (bin64 b B64Add i (c64 b 1)));
      callv b "ptlf_p16_exp_vec" [dst; dst; n];
      let s = call b TI32 "ptlf_p16_sum_n_vec" [dst; n] in
      callv b "ptlf_p16_div_scalar_vec" [dst; dst; s; n]);
    term b TRetVoid | _ -> assert false);

  def_fn "ptlf_p16_dot_vec" [("w", TPtr); ("x", TPtr); ("n", TI64)] TI32 (fun b -> function [w; x; n] ->
    let acc_p = alloca b 16 in
    st b WI32 acc_p 0 (c32 b 0);
    st b WI32 acc_p 4 (c32 b 0);
    let prod = alloca b 512 in
    let cq_p = alloca b 16 in
    for_u64 b (c64 b 0) n (c64 b 256) (fun off ->
      let rem = bin64 b B64Sub n off in
      let len = vreg b TI64 in
      if_else b (bin64 b B64CmpULt rem (c64 b 256))
        (fun () -> mov b len rem)
        (fun () -> mov b len (c64 b 256));
      callv b "ptlf_p16_mul_vec" [prod; ptr_idx2 b w off; ptr_idx2 b x off; len];
      st b WI32 cq_p 0 (c32 b 0);
      let rm = call b TI32 "ptlf_p16_max_r_vec_simd" [prod; len] in
      let cs = call b TI32 "ptlf_p16_sum_block_acc" [prod; len; rm; cq_p] in
      callv b "ptlf_acc_merge" [acc_p; cs; ld b WI32 cq_p 0]);
    let acc_s = vreg b (TStruct "pair2") in
    ins b (IStructMake (acc_s, "pair2", [ld b WI32 acc_p 0; ld b WI32 acc_p 4]));
    term b (TRet (call b TI32 "ptlf_acc_finish" [acc_s])) | _ -> assert false);

  def_fn "ptlf_p16_gemv" [("dst", TPtr); ("W", TPtr); ("x", TPtr); ("n_rows", TI64); ("n_cols", TI64); ("r0", TI64); ("r1", TI64)] TVoid
    (fun b -> function [dst; w; x; _; n_cols; r0; r1] ->
      for_u64 b r0 r1 (c64 b 1) (fun r ->
        let row_p = ptr_idx2 b w (bin64 b B64Mul r n_cols) in
        st b WU16 (ptr_idx2 b dst r) 0 (call b TI32 "ptlf_p16_dot_vec" [row_p; x; n_cols]));
      term b TRetVoid | _ -> assert false);

  deleg1 "ptlf_mant_poly3_s32" "ptlf_ext_mant_poly3";
  deleg2 "ptlf_scale_down_binexp_s32" "ptlf_ext_scale_down_binexp";
  deleg3 "ptlf_m_q8_encode_hsum" "ptlf_ext_m_q8_encode_hsum";
]
