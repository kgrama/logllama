(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* mc_graph.ml -- Direct MIR implementations of pure-PTLF graph runtime  *)
(*   helpers (m7 vec pack/dot/rms/free, quant_tensor_free, m8 token      *)
(*   packing, 4/16-row thread partitioning, AMX activation packing,      *)
(*   softmax with sink, and pure-log Gemma 4 activations) -> ELF64 .o.   *)
(* ===================================================================== *)

open Mir
open Mc_lemmas
open Mc_simd
open Mc_simd_gemm
open Mc_simd_tiles
open Mc_loader

let off_m2_bp = 184

let off_hx b nb =
  let off_meta = bin64 b B64Mul nb (c64 b 100) in
  bin64 b B64And (bin64 b B64Add off_meta (c64 b 35)) (c64 b (-32))

let graph_funcs () : func list = [
  (* -1. ptlf_m9_block_add_simd *)
  def_fn "ptlf_m9_block_add_simd"
    [("dst_q", TPtr); ("dst_sc", TPtr); ("ax", TPtr); ("asc", TI32); ("bx", TPtr); ("bsc", TI32)] TVoid
    (fun b -> function [dst_q; dst_sc; ax; asc; bx; bsc] ->
      let ra = bin b BAnd asc (c32 b 32767) in
      let rb = bin b BAnd bsc (c32 b 32767) in
      if_else b (bin b BAnd (bin b BCmpEq ra (c32 b 0)) (bin b BCmpEq rb (c32 b 0)))
        (fun () ->
          ignore (call b TPtr "memset" [dst_q; c32 b 0; c64 b 64]);
          st b WI16 dst_sc 0 (c32 b 0))
        (fun () ->
          if_else b (bin b BCmpEq ra (c32 b 0))
            (fun () ->
              let neg_b = bin b BCmpNe (bin b BAnd bsc (c32 b 32768)) (c32 b 0) in
              for_u64 b (c64 b 0) (c64 b 32) (c64 b 1) (fun i ->
                let v = ld b WI16 (ptr_idx2 b bx i) 0 in
                let r = vreg b TI32 in
                if_else b neg_b (fun () -> mov b r (unop b UNeg v)) (fun () -> mov b r v);
                st b WI16 (ptr_idx2 b dst_q i) 0 r);
              st b WI16 dst_sc 0 rb)
            (fun () ->
              if_else b (bin b BCmpEq rb (c32 b 0))
                (fun () ->
                  let neg_a = bin b BCmpNe (bin b BAnd asc (c32 b 32768)) (c32 b 0) in
                  for_u64 b (c64 b 0) (c64 b 32) (c64 b 1) (fun i ->
                    let v = ld b WI16 (ptr_idx2 b ax i) 0 in
                    let r = vreg b TI32 in
                    if_else b neg_a (fun () -> mov b r (unop b UNeg v)) (fun () -> mov b r v);
                    st b WI16 (ptr_idx2 b dst_q i) 0 r);
                  st b WI16 dst_sc 0 ra)
                (fun () ->
                  let qa_u = bin b BU32Shr ra (c32 b 8) in
                  let qb_u = bin b BU32Shr rb (c32 b 8) in
                  let q_hi_u = vreg b TI32 in
                  if_else b (bin b BCmpGe qa_u qb_u) (fun () -> mov b q_hi_u qa_u) (fun () -> mov b q_hi_u qb_u);
                  let q_hi = bin b BSub q_hi_u (c32 b 64) in
                  let wa = vreg b TI32 in
                  mov b wa (call b TI32 "ptlf_scale_down_binexp_s32"
                    [call b TI32 "ptlf_mant_poly3_s32" [bin b BAnd ra (c32 b 255)]; bin b BSub q_hi_u qa_u]);
                  let wb = vreg b TI32 in
                  mov b wb (call b TI32 "ptlf_scale_down_binexp_s32"
                    [call b TI32 "ptlf_mant_poly3_s32" [bin b BAnd rb (c32 b 255)]; bin b BSub q_hi_u qb_u]);
                  if_then b (bin b BCmpNe (bin b BAnd asc (c32 b 32768)) (c32 b 0)) (fun () -> mov b wa (unop b UNeg wa));
                  if_then b (bin b BCmpNe (bin b BAnd bsc (c32 b 32768)) (c32 b 0)) (fun () -> mov b wb (unop b UNeg wb));
                  let vs = call b (TStruct "b32_i32_t") "ptlf_ext_isa_m9_add_scaled_b32"
                    [load_b32_i16 b ax; load_b32_i16 b bx; wa; wb] in
                  let max_s = call b TI32 "ptlf_ext_isa_max_abs_b32" [vs] in
                  if_else b (bin b BCmpEq max_s (c32 b 0))
                    (fun () ->
                      ignore (call b TPtr "memset" [dst_q; c32 b 0; c64 b 64]);
                      st b WI16 dst_sc 0 (c32 b 0))
                    (fun () ->
                      let s_enc = bin b BU32Div (bin b BAdd (bin b BLsl max_s (c32 b 8)) (c32 b 255)) (c32 b 511) in
                      st b WI16 dst_sc 0 (call b TI32 "p16_encode_mant" [c32 b 0; q_hi; bin b BLsl s_enc (c32 b 3)]);
                      let sh = vreg b TI32 in mov b sh (c32 b 0);
                      let m_sh = vreg b TI32 in mov b m_sh max_s;
                      let lmh = lbl b and lmb = lbl b and lme = lbl b in
                      term b (TJmp lmh);
                      bind b lmh;
                      term b (TBr (bin b BCmpGt m_sh (c32 b 120256), lmb, lme));
                      bind b lmb;
                      mov b m_sh (bin b BAsr m_sh (c32 b 1));
                      mov b sh (bin b BAdd sh (c32 b 1));
                      term b (TJmp lmh);
                      bind b lme;
                      let rec_v = call b TI32 "ptlf_ext_m_quant_lin_rec" [c32 b 9; m_sh] in
                      let qv = call b (TStruct "b32_i32_t") "ptlf_ext_isa_quant32_signed_b32" [vs; c32 b 511; rec_v; sh] in
                      store_b32_i16 b dst_q (call b (TStruct "b32_i16_t") "ptlf_ext_isa_pack_i32_to_i16_b32" [qv])))));
      term b TRetVoid | _ -> assert false);

  (* 0. ptlf_m9_pack_hmodes_from_m9_simd *)
  def_fn "ptlf_m9_pack_hmodes_from_m9_simd"
    [("hx_i16", TPtr); ("hx_scales", TPtr); ("x_i16", TPtr); ("x_sc", TPtr);
     ("nb", TI64); ("nb_pow2", TI64); ("k_pow2", TI32)] TVoid
    (fun b -> function [hx_i16; hx_scales; x_i16; x_sc; nb; nb_pow2; k_pow2] ->
      let ok = bin b BAnd (bin64 b B64CmpNe hx_i16 (c64 b 0))
                 (bin b BAnd (bin64 b B64CmpNe hx_scales (c64 b 0)) (bin64 b B64CmpNe nb (c64 b 0))) in
      if_then b ok (fun () ->
        let r_max = call b TI32 "ptlf_p16_max_r_vec_simd" [x_sc; nb] in
        if_else b (bin b BCmpEq r_max (c32 b 0))
          (fun () ->
            ignore (call b TPtr "memset" [hx_scales; c32 b 0; bin64 b B64Shl nb_pow2 (c64 b 1)]);
            ignore (call b TPtr "memset" [hx_i16; c32 b 0; bin64 b B64Shl nb_pow2 (c64 b 6)]))
          (fun () ->
            let q_max_u = bin b BU32Shr r_max (c32 b 8) in
            let q_max   = bin b BSub q_max_u (c32 b 64) in
            let inv_sq = vreg b TI32 in mov b inv_sq (c32 b ptlf_one16);
            if_then b (bin64 b B64CmpUGt nb_pow2 (c64 b 1)) (fun () ->
              mov b inv_sq (call b TI32 "p16_rsqrt" [call b TI32 "p16_of_pos_int" [i64_to_i32 b nb_pow2]]));
            let hbuf = call b TPtr "malloc" [bin64 b B64Shl nb_pow2 (c64 b 7)] in
            let pre_sh = vreg b TI32 in mov b pre_sh (c32 b 0);
            if_then b (bin64 b B64CmpUGt nb_pow2 (c64 b 128)) (fun () -> mov b pre_sh (c32 b 4));
            for_u64 b (c64 b 0) nb (c64 b 1) (fun bi ->
              let rs = bin b BAnd (ld b WU16 (ptr_idx2 b x_sc bi) 0) (c32 b 32767) in
              let dst = ptr_add b hbuf (bin64 b B64Shl bi (c64 b 7)) in
              if_else b (bin b BCmpEq rs (c32 b 0))
                (fun () -> ignore (call b TPtr "memset" [dst; c32 b 0; c64 b 128]))
                (fun () ->
                  let mp = call b TI32 "ptlf_mant_poly3_s32" [bin b BAnd rs (c32 b 255)] in
                  let sd = call b TI32 "ptlf_scale_down_binexp_s32" [mp; bin b BSub q_max_u (bin b BU32Shr rs (c32 b 8))] in
                  let wb = bin b BAsr sd pre_sh in
                  let vx = load_b32_i16 b (ptr_add b x_i16 (bin64 b B64Shl bi (c64 b 6))) in
                  store_b32_i32 b dst (call b (TStruct "b32_i32_t") "ptlf_ext_isa_scale_i16_b32" [vx; wb])));
            if_then b (bin64 b B64CmpULt nb nb_pow2) (fun () ->
              ignore (call b TPtr "memset"
                [ptr_add b hbuf (bin64 b B64Shl nb (c64 b 7)); c32 b 0;
                 bin64 b B64Shl (bin64 b B64Sub nb_pow2 nb) (c64 b 7)]));
            if_then b (bin b BCmpGt k_pow2 (c32 b 0)) (fun () ->
              let step = vreg b TI64 in mov b step (c64 b 1);
              let lh = lbl b and lb = lbl b and le = lbl b in
              term b (TJmp lh);
              bind b lh;
              term b (TBr (bin64 b B64CmpULt step nb_pow2, lb, le));
              bind b lb;
              let step2 = bin64 b B64Shl step (c64 b 1) in
              for_u64 b (c64 b 0) nb_pow2 step2 (fun base ->
                for_u64 b (c64 b 0) step (c64 b 1) (fun j ->
                  let ia = bin64 b B64Add base j in
                  let ib = bin64 b B64Add ia step in
                  let ra = ptr_add b hbuf (bin64 b B64Shl ia (c64 b 7)) in
                  let rb = ptr_add b hbuf (bin64 b B64Shl ib (c64 b 7)) in
                  let va = load_b32_i32 b ra and vb = load_b32_i32 b rb in
                  store_b32_i32 b ra (call b (TStruct "b32_i32_t") "ptlf_ext_isa_add_i32_b32" [va; vb]);
                  store_b32_i32 b rb (call b (TStruct "b32_i32_t") "ptlf_ext_isa_sub_i32_b32" [va; vb])));
              mov b step step2;
              term b (TJmp lh);
              bind b le);
            for_u64 b (c64 b 0) nb_pow2 (c64 b 1) (fun m ->
              let vrow = load_b32_i32 b (ptr_add b hbuf (bin64 b B64Shl m (c64 b 7))) in
              let dst_q = ptr_add b hx_i16 (bin64 b B64Shl m (c64 b 6)) in
              let max_abs = call b TI32 "ptlf_ext_isa_max_abs_b32" [vrow] in
              if_else b (bin b BCmpEq max_abs (c32 b 0))
                (fun () ->
                  st b WI16 (ptr_idx2 b hx_scales m) 0 (c32 b 0);
                  ignore (call b TPtr "memset" [dst_q; c32 b 0; c64 b 64]))
                (fun () ->
                  let s_enc = vreg b TI32 in mov b s_enc max_abs;
                  let q_m = vreg b TI32 in mov b q_m q_max;
                  let lsh = lbl b and lsb = lbl b and lse = lbl b in
                  term b (TJmp lsh);
                  bind b lsh;
                  term b (TBr (bin b BCmpGe s_enc (c32 b 4194304), lsb, lse));
                  bind b lsb;
                  mov b s_enc (bin b BAsr (bin b BMul (bin b BAsr s_enc (c32 b 4)) (c32 b 1113)) (c32 b 7));
                  mov b q_m (bin b BAdd q_m (c32 b 1));
                  term b (TJmp lsh);
                  bind b lse;
                  let mant_arg = vreg b TI32 in
                  if_else b (bin b BCmpGt pre_sh (c32 b 0))
                    (fun () ->
                      let se = bin b BU32Div (bin b BAdd (bin b BLsl s_enc pre_sh) (c32 b 255)) (c32 b 511) in
                      mov b mant_arg (bin b BLsl se (c32 b 11)))
                    (fun () ->
                      let se = bin b BU32Div (bin b BAdd (bin b BLsl s_enc (c32 b 8)) (c32 b 255)) (c32 b 511) in
                      mov b mant_arg (bin b BLsl se (c32 b 3)));
                  let sc = vreg b TI32 in mov b sc (call b TI32 "p16_encode_mant" [c32 b 0; q_m; mant_arg]);
                  if_then b (bin b BCmpGt k_pow2 (c32 b 0)) (fun () ->
                    mov b sc (call b TI32 "p16_mul" [sc; inv_sq]));
                  st b WI16 (ptr_idx2 b hx_scales m) 0 sc;
                  let sh = vreg b TI32 in mov b sh (c32 b 0);
                  let m_sh = vreg b TI32 in mov b m_sh max_abs;
                  let lmh = lbl b and lmb = lbl b and lme = lbl b in
                  term b (TJmp lmh);
                  bind b lmh;
                  term b (TBr (bin b BCmpGt m_sh (c32 b 120256), lmb, lme));
                  bind b lmb;
                  mov b m_sh (bin b BAsr m_sh (c32 b 1));
                  mov b sh (bin b BAdd sh (c32 b 1));
                  term b (TJmp lmh);
                  bind b lme;
                  let rec_v = call b TI32 "ptlf_ext_m_quant_lin_rec" [c32 b 9; m_sh] in
                  let qv = call b (TStruct "b32_i32_t") "ptlf_ext_isa_quant32_signed_b32" [vrow; c32 b 511; rec_v; sh] in
                  store_b32_i16 b dst_q (call b (TStruct "b32_i16_t") "ptlf_ext_isa_pack_i32_to_i16_b32" [qv])));
            callv b "free" [hbuf]));
      term b TRetVoid | _ -> assert false);

  (* 1. ptlf_m7_vec_free *)
  def_fn "ptlf_m7_vec_free" [("v", TPtr)] TVoid
    (fun b -> function [v] ->
      if_then b (bin64 b B64CmpNe v (c64 b 0)) (fun () ->
        callv b "free" [ld b WI64 v 32];
        st64 b v 32 (c64 b 0);
        st64 b v 24 (c64 b 0);
        st64 b v 16 (c64 b 0);
        st64 b v 0  (c64 b 0);
        st b WI16 v 10 (c32 b 0));
      term b TRetVoid | _ -> assert false);

  (* 2. ptlf_quant_tensor_free *)
  def_fn "ptlf_quant_tensor_free" [("t", TPtr)] TVoid
    (fun b -> function [t] ->
      if_then b (bin64 b B64CmpNe t (c64 b 0)) (fun () ->
        let free_field off =
          callv b "free" [ld b WI64 t off];
          st64 b t off (c64 b 0)
        in
        List.iter free_field [
          off_row_scales; off_row_r_bias; off_w_rel; off_q_u32;
          off_corr_modes; off_corr_i8; off_corr_scales;
          off_amx_b; off_amx_wsum128; off_amx_wrel;
          off_raw_i16; off_raw_i8; off_swar2_i16; off_swar2_i32; off_m2_bp
        ];
        st64 b t off_n_rows16 (c64 b 0));
      term b TRetVoid | _ -> assert false);

  (* 3. ptlf_m7_pack_vec *)
  def_fn "ptlf_m7_pack_vec" [("out", TPtr); ("v", TPtr); ("n", TI64)] TVoid
    (fun b -> function [out; v; n] ->
      let nb = bin64 b B64Shr (bin64 b B64Add n (c64 b 31)) (c64 b 5) in
      let nb_al = max1_u64 b nb in
      st64 b out 0 nb;
      let buf = call b TPtr "calloc" [bin64 b B64Mul nb_al (c64 b 34); c64 b 2] in
      let sc  = ptr_idx2 b buf (bin64 b B64Shl nb_al (c64 b 5)) in
      let rel = ptr_idx2 b buf (bin64 b B64Mul nb_al (c64 b 33)) in
      st64 b out 32 buf;
      st64 b out 24 sc;
      st64 b out 16 rel;
      for_u64 b (c64 b 0) nb (c64 b 1) (fun bi ->
        let off = bin64 b B64Shl bi (c64 b 5) in
        let len = min_u64 b (bin64 b B64Sub n off) (c64 b 32) in
        callv b "ptlf_rot32_to_m9_act_simd"
          [c64 b 0; ptr_idx2 b buf off; ptr_idx2 b sc bi; ptr_idx2 b v off; len]);
      callv b "ptlf_m9_compute_rel_scales_simd"
        [rel; ptr_add b out (c64 b 8); ptr_add b out (c64 b 10); sc; nb];
      term b TRetVoid | _ -> assert false);

  (* 4. ptlf_m7_dot_vec *)
  def_fn "ptlf_m7_dot_vec" [("x", TPtr); ("y", TPtr)] TI32
    (fun b -> function [x; y] ->
      let ret = vreg b TI32 in mov b ret (c32 b 0);
      let nb = min_u64 b (ld b WI64 x 0) (ld b WI64 y 0) in
      let xq = ld b WI64 x 32 and yq = ld b WI64 y 32 in
      let ok = bin b BAnd (bin64 b B64CmpNe xq (c64 b 0))
                 (bin b BAnd (bin64 b B64CmpNe yq (c64 b 0)) (bin64 b B64CmpUGt nb (c64 b 0))) in
      if_then b ok (fun () ->
        mov b ret (call b TI32 "ptlf_m9_dot_q8_simd"
          [xq; ld b WI64 x 16; ld b WI16 x 8; ld b WU16 x 10;
           yq; ld b WI64 y 16; ld b WI16 y 8; ld b WU16 y 10; nb]));
      term b (TRet ret) | _ -> assert false);

  (* 5. ptlf_m7_rms_scale_vec *)
  def_fn "ptlf_m7_rms_scale_vec" [("eps", TI32); ("x", TPtr)] TI32
    (fun b -> function [eps; x] ->
      let ret = vreg b TI32 in mov b ret (c32 b ptlf_one16);
      let n = bin64 b B64Shl (ld b WI64 x 0) (c64 b 5) in
      if_then b (bin64 b B64CmpNe n (c64 b 0)) (fun () ->
        let dot = call b TI32 "ptlf_m7_dot_vec" [x; x] in
        let mean = call b TI32 "p16_div" [dot; call b TI32 "p16_of_pos_int" [i64_to_i32 b n]] in
        mov b ret (call b TI32 "p16_rsqrt" [call b TI32 "p16_add" [mean; eps]]));
      term b (TRet ret) | _ -> assert false);

  (* 6. ptlf_m8_pack_tok_buf *)
  def_fn "ptlf_m8_pack_tok_buf"
    [("base", TPtr); ("v", TPtr); ("n", TI64); ("do_rot", TI32); ("need_hmodes", TI32)] TVoid
    (fun b -> function [base; v; n; do_rot; need_hmodes] ->
      let nb = bin64 b B64Shr (bin64 b B64Add n (c64 b 31)) (c64 b 5) in
      let k_slot = alloca b 4 in
      st b WI32 k_slot 0 (c32 b 0);
      let nb_pow2 = call b TI64 "ptlf_nb_pow2" [nb; k_slot] in
      let k_pow2 = ld b WI32 k_slot 0 in
      let x_i16 = base in
      let x_i8  = ptr_add b base (bin64 b B64Shl nb (c64 b 6)) in
      let x_rel = ptr_add b base (bin64 b B64Mul nb (c64 b 96)) in
      let x_sc  = ptr_add b base (bin64 b B64Mul nb (c64 b 98)) in
      let rot = alloca b 64 in
      for_u64 b (c64 b 0) nb (c64 b 1) (fun bi ->
        let off = bin64 b B64Shl bi (c64 b 5) in
        let len = min_u64 b (bin64 b B64Sub n off) (c64 b 32) in
        let dst16 = ptr_idx2 b x_i16 off in
        let sc_p  = ptr_idx2 b x_sc bi in
        let src_p = ptr_idx2 b v off in
        if_else b (bin b BCmpNe do_rot (c32 b 0))
          (fun () -> callv b "ptlf_rot32_to_m9_act_simd" [c64 b 0; dst16; sc_p; src_p; len])
          (fun () ->
            if_else b (bin64 b B64CmpEq len (c64 b 32))
              (fun () -> callv b "ptlf_already_rot32_to_m9_simd" [dst16; sc_p; src_p])
              (fun () ->
                ignore (call b TPtr "memcpy" [rot; src_p; bin64 b B64Shl len (c64 b 1)]);
                ignore (call b TPtr "memset" [ptr_idx2 b rot len; c32 b 0; bin64 b B64Shl (bin64 b B64Sub (c64 b 32) len) (c64 b 1)]);
                callv b "ptlf_already_rot32_to_m9_simd" [dst16; sc_p; rot]));
        callv b "ptlf_m9_to_i8_block_simd" [ptr_add b x_i8 off; dst16]);
      let tok_q_p  = ptr_add b base (bin64 b B64Mul nb (c64 b 100)) in
      let tok_nz_p = ptr_add b tok_q_p (c64 b 2) in
      callv b "ptlf_m9_compute_rel_scales_simd" [x_rel; tok_q_p; tok_nz_p; x_sc; nb];
      if_then b (bin b BAnd (bin b BCmpNe need_hmodes (c32 b 0)) (bin64 b B64CmpUGt nb (c64 b 0))) (fun () ->
        let hx_i16 = ptr_add b base (off_hx b nb) in
        let hx_sc  = ptr_add b hx_i16 (bin64 b B64Shl nb_pow2 (c64 b 6)) in
        callv b "ptlf_m9_pack_hmodes_from_m9_simd" [hx_i16; hx_sc; x_i16; x_sc; nb; nb_pow2; k_pow2]);
      term b TRetVoid | _ -> assert false);

  (* 7. ptlf_thread_row_bounds_4 *)
  def_fn "ptlf_thread_row_bounds_4"
    [("n_rows", TI64); ("ith", TI32); ("nth", TI32); ("out_r0", TPtr); ("out_r1", TPtr)] TVoid
    (fun b -> function [n_rows; ith; nth; out_r0; out_r1] ->
      let n_tiles = bin64 b B64Shr (bin64 b B64Add n_rows (c64 b 3)) (c64 b 2) in
      let i64 = i32_to_i64z b ith in
      let n64 = i32_to_i64z b nth in
      let r0 = min_u64 b (bin64 b B64Shl (bin64 b B64UDiv (bin64 b B64Mul n_tiles i64) n64) (c64 b 2)) n_rows in
      let r1 = min_u64 b (bin64 b B64Shl (bin64 b B64UDiv (bin64 b B64Mul n_tiles (bin64 b B64Add i64 (c64 b 1))) n64) (c64 b 2)) n_rows in
      st64 b out_r0 0 r0;
      st64 b out_r1 0 r1;
      term b TRetVoid | _ -> assert false);

  (* 8. ptlf_thread_row_bounds_16 *)
  def_fn "ptlf_thread_row_bounds_16"
    [("n_rows", TI64); ("ith", TI32); ("nth", TI32); ("r0", TPtr); ("r1", TPtr)] TVoid
    (fun b -> function [n_rows; ith; nth; out_r0; out_r1] ->
      let n16 = bin64 b B64Shr n_rows (c64 b 4) in
      if_else b (bin64 b B64CmpEq n16 (c64 b 0))
        (fun () -> callv b "ptlf_thread_row_bounds_4" [n_rows; ith; nth; out_r0; out_r1])
        (fun () ->
          let i64 = i32_to_i64z b ith in
          let n64 = i32_to_i64z b nth in
          let p0 = bin64 b B64UDiv (bin64 b B64Mul n16 i64) n64 in
          let p1 = bin64 b B64UDiv (bin64 b B64Mul n16 (bin64 b B64Add i64 (c64 b 1))) n64 in
          st64 b out_r0 0 (bin64 b B64Shl p0 (c64 b 4));
          if_else b (bin b BCmpEq ith (bin b BSub nth (c32 b 1)))
            (fun () -> st64 b out_r1 0 n_rows)
            (fun () -> st64 b out_r1 0 (bin64 b B64Shl p1 (c64 b 4))));
      term b TRetVoid | _ -> assert false);

  (* 9. ptlf_amx_pack_act16 *)
  def_fn "ptlf_amx_pack_act16"
    [("a_u8", TPtr); ("a_rel16", TPtr); ("t_nz", TPtr); ("t_q256", TPtr); ("t_rsm_off", TPtr);
     ("x_buf", TPtr); ("stride", TI64); ("s_rms", TPtr); ("has_srms", TI32); ("nb", TI64); ("t", TI64)] TVoid
    (fun b -> function [a_u8; a_rel16; t_nz; t_q256; t_rsm_off; x_buf; stride; s_rms; has_srms; nb; t] ->
      for_i32 b (c32 b 0) (c32 b 16) (c32 b 1) (fun m ->
        let m64 = i32_to_i64z b m in
        let tm = bin64 b B64Add t m64 in
        let base_m = ptr_add b x_buf (bin64 b B64Mul tm stride) in
        let rsm = vreg b TI32 in mov b rsm (c32 b ptlf_one16);
        if_then b (bin b BCmpNe has_srms (c32 b 0)) (fun () ->
          mov b rsm (call b TI32 "p16_code_r" [ld b WU16 (ptr_idx2 b s_rms tm) 0]));
        let tok_q_p  = ptr_add b base_m (bin64 b B64Mul nb (c64 b 100)) in
        let nz = vreg b TI32 in mov b nz (c32 b 0);
        if_then b (bin b BOr (bin b BCmpEq has_srms (c32 b 0)) (bin b BCmpNe rsm (c32 b 0))) (fun () ->
          mov b nz (ld b WU16 tok_q_p 2));
        st b WI16 (ptr_idx2 b t_nz m64) 0 nz;
        st b WI32 (ptr_idx4 b t_rsm_off m64) 0 (bin b BSub rsm (c32 b ptlf_bias16));
        st b WI32 (ptr_idx4 b t_q256 m64) 0 (bin b BLsl (ld b WI16 tok_q_p 0) (c32 b 8));
        let xm_i8  = ptr_add b base_m (bin64 b B64Shl nb (c64 b 6)) in
        let xm_rel = ptr_add b base_m (bin64 b B64Mul nb (c64 b 96)) in
        for_u64 b (c64 b 0) nb (c64 b 1) (fun bi ->
          callv b "ptlf_isa_amx_u8_bias128_b32"
            [ptr_add b a_u8 (bin64 b B64Add (bin64 b B64Shl bi (c64 b 9)) (bin64 b B64Shl m64 (c64 b 5)));
             ptr_add b xm_i8 (bin64 b B64Shl bi (c64 b 5))];
          let rv = vreg b TI32 in mov b rv (c32 b 0);
          if_then b (bin b BCmpNe nz (c32 b 0)) (fun () ->
            mov b rv (ld b WI16 (ptr_idx2 b xm_rel bi) 0));
          st b WI16 (ptr_idx2 b a_rel16 (bin64 b B64Add (bin64 b B64Shl bi (c64 b 4)) m64)) 0 rv));
      term b TRetVoid | _ -> assert false);

  (* 10. ptlf_amx_pack_act1 *)
  def_fn "ptlf_amx_pack_act1"
    [("a_u8", TPtr); ("a_rel", TPtr); ("out_nz", TPtr); ("out_q256", TPtr); ("out_rsm_off", TPtr);
     ("x_buf", TPtr); ("stride", TI64); ("s_rms", TPtr); ("has_srms", TI32); ("nb", TI64); ("t", TI64)] TVoid
    (fun b -> function [a_u8; a_rel; out_nz; out_q256; out_rsm_off; x_buf; stride; s_rms; has_srms; nb; t] ->
      let base = ptr_add b x_buf (bin64 b B64Mul t stride) in
      let rsm = vreg b TI32 in mov b rsm (c32 b ptlf_one16);
      if_then b (bin b BCmpNe has_srms (c32 b 0)) (fun () ->
        mov b rsm (call b TI32 "p16_code_r" [ld b WU16 (ptr_idx2 b s_rms t) 0]));
      let tok_q_p = ptr_add b base (bin64 b B64Mul nb (c64 b 100)) in
      let nz = vreg b TI32 in mov b nz (c32 b 0);
      if_then b (bin b BOr (bin b BCmpEq has_srms (c32 b 0)) (bin b BCmpNe rsm (c32 b 0))) (fun () ->
        mov b nz (ld b WU16 tok_q_p 2));
      st b WI16 out_nz 0 nz;
      st b WI32 out_rsm_off 0 (bin b BSub rsm (c32 b ptlf_bias16));
      st b WI32 out_q256 0 (bin b BLsl (ld b WI16 tok_q_p 0) (c32 b 8));
      let xi8  = ptr_add b base (bin64 b B64Shl nb (c64 b 6)) in
      let xrel = ptr_add b base (bin64 b B64Mul nb (c64 b 96)) in
      for_u64 b (c64 b 0) nb (c64 b 1) (fun bi ->
        callv b "ptlf_isa_amx_u8_bias128_b32"
          [ptr_add b a_u8 (bin64 b B64Shl bi (c64 b 5)); ptr_add b xi8 (bin64 b B64Shl bi (c64 b 5))];
        let rv = vreg b TI32 in mov b rv (c32 b 0);
        if_then b (bin b BCmpNe nz (c32 b 0)) (fun () -> mov b rv (ld b WI16 (ptr_idx2 b xrel bi) 0));
        st b WI16 (ptr_idx2 b a_rel bi) 0 rv);
      term b TRetVoid | _ -> assert false);

  (* 11. ptlf_softmax_with_sink *)
  def_fn "ptlf_softmax_with_sink" [("probs", TPtr); ("scores", TPtr); ("n", TI64); ("sink_logit", TI32)] TVoid
    (fun b -> function [probs; scores; n; sink_logit] ->
      let m = vreg b TI32 in mov b m sink_logit;
      for_u64 b (c64 b 0) n (c64 b 1) (fun i ->
        let si = ld b WU16 (ptr_idx2 b scores i) 0 in
        if_then b (bin b BCmpNe (call b TI32 "ptlf_p16_gt" [si; m]) (c32 b 0)) (fun () -> mov b m si));
      let ex = call b TPtr "malloc" [bin64 b B64Shl n (c64 b 1)] in
      for_u64 b (c64 b 0) n (c64 b 1) (fun i ->
        let si = ld b WU16 (ptr_idx2 b scores i) 0 in
        st b WI16 (ptr_idx2 b ex i) 0 (call b TI32 "p16_exp" [call b TI32 "p16_sub" [si; m]]));
      let e_sink = call b TI32 "p16_exp" [call b TI32 "p16_sub" [sink_logit; m]] in
      let denom = call b TI32 "p16_add" [call b TI32 "p16_sum_n" [ex; n]; e_sink] in
      for_u64 b (c64 b 0) n (c64 b 1) (fun i ->
        st b WI16 (ptr_idx2 b probs i) 0 (call b TI32 "p16_div" [ld b WU16 (ptr_idx2 b ex i) 0; denom]));
      callv b "free" [ex];
      term b TRetVoid | _ -> assert false);

  (* 12-15. Pure-log Gemma 4 activations *)
  def_fn "p16_tanh" [("x", TI32)] TI32
    (fun b -> function [x] -> term b (TRet (call b TI32 "ptlf_ext_p16_tanh_z" [x])) | _ -> assert false);
  def_fn "p16_gelu_tanh" [("x", TI32)] TI32
    (fun b -> function [x] -> term b (TRet (call b TI32 "ptlf_ext_p16_gelu_tanh_z" [x])) | _ -> assert false);
  def_fn "p16_geglu" [("gate", TI32); ("up", TI32)] TI32
    (fun b -> function [g; u] -> term b (TRet (call b TI32 "ptlf_ext_p16_geglu_z" [g; u])) | _ -> assert false);
  def_fn "p16_softcap" [("x", TI32); ("cap", TI32)] TI32
    (fun b -> function [x; cap] -> term b (TRet (call b TI32 "ptlf_ext_p16_softcap_z" [cap; x])) | _ -> assert false);
]
