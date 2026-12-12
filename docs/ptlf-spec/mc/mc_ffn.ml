(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* mc_ffn.ml -- Direct MIR implementations of the PTLF GEMM core, fused  *)
(*   FFN GLU (SwiGLU/GeGLU), residual add + m7/m8 repack, and element-   *)
(*   wise activation kernels -> ELF64 .o (register-allocated).           *)
(* ===================================================================== *)

open Mir
open Mc_lemmas
open Mc_simd
open Mc_simd_gemm
open Mc_simd_tiles
open Mc_loader
open Mc_graph

let m8_tok_i8 b base nb =
  ptr_add b base (bin64 b B64Shl nb (c64 b 6))

let m8_tok_rel b base nb =
  ptr_add b base (bin64 b B64Mul nb (c64 b 96))

let m8_tok_scales b base nb =
  ptr_add b base (bin64 b B64Mul nb (c64 b 98))

let m8_tok_q b base nb =
  ld b WI16 (ptr_add b base (bin64 b B64Mul nb (c64 b 100))) 0

let m8_tok_nz b base nb =
  ld b WU16 (ptr_add b base (bin64 b B64Mul nb (c64 b 100))) 2

let m8_tok_hxi16 b base nb =
  ptr_add b base (off_hx b nb)

let m8_tok_hxscales b base nb nb_pow2 =
  ptr_add b (m8_tok_hxi16 b base nb) (bin64 b B64Shl nb_pow2 (c64 b 6))

let p16_code_r_inline b code =
  bin b BAnd code (c32 b 32767)

let emit_glu_act b use_geglu gv uv =
  let res = vreg b TI32 in
  if_else b (bin b BCmpNe use_geglu (c32 b 0))
    (fun () -> mov b res (call b TI32 "p16_geglu" [gv; uv]))
    (fun () -> mov b res (call b TI32 "p16_swiglu" [gv; uv]));
  res

let ffn_funcs () : func list = [
  (* 1. ptlf_corr_row_p16 *)
  def_fn "ptlf_corr_row_p16"
    [("W", TPtr); ("rr", TI64); ("r_sT_off", TI32); ("r_srms_off", TI32);
     ("hxi16", TPtr); ("hxsc", TPtr)] TI32
    (fun b -> function [w; rr; r_sT_off; r_srms_off; hxi16; hxsc] ->
      let acc = vreg b TI32 in mov b acc (c32 b 0);
      let corr_i8 = ld b WI64 w off_corr_i8 in
      let ok = bin b BAnd (bin64 b B64CmpNe corr_i8 (c64 b 0))
                 (bin b BAnd (bin64 b B64CmpNe hxi16 (c64 b 0)) (bin64 b B64CmpNe hxsc (c64 b 0))) in
      if_then b ok (fun () ->
        let rsc_ptr = ld b WI64 w off_row_scales in
        let r_sr = p16_code_r_inline b (ld b WU16 (ptr_idx2 b rsc_ptr rr) 0) in
        if_then b (bin b BCmpNe r_sr (c32 b 0)) (fun () ->
          let r_sr_off = bin b BSub r_sr (c32 b ptlf_bias16) in
          let corr_off = call b TI32 "ptlf_ext_m_corr_r_off" [] in
          let ck_raw = ld b WI32 w off_corr_k in
          let ck = vreg b TI64 in
          if_else b (bin b BCmpGt ck_raw (c32 b 0))
            (fun () -> mov b ck (i32_to_i64z b ck_raw))
            (fun () -> mov b ck (c64 b 1));
          let corr_scales = ld b WI64 w off_corr_scales in
          let corr_modes = ld b WI64 w off_corr_modes in
          let base_bias = bin b BAdd (bin b BAdd r_sT_off r_srms_off) (bin b BAdd r_sr_off corr_off) in
          for_u64 b (c64 b 0) ck (c64 b 1) (fun cj ->
            let slot = bin64 b B64Add (bin64 b B64Mul rr ck) cj in
            let r_cs = p16_code_r_inline b (ld b WU16 (ptr_idx2 b corr_scales slot) 0) in
            if_then b (bin b BCmpNe r_cs (c32 b 0)) (fun () ->
              let cm = i32_to_i64z b (ld b WU16 (ptr_idx2 b corr_modes slot) 0) in
              let r_xs = p16_code_r_inline b (ld b WU16 (ptr_idx2 b hxsc cm) 0) in
              if_then b (bin b BCmpNe r_xs (c32 b 0)) (fun () ->
                let hx_p = ptr_add b hxi16 (bin64 b B64Shl cm (c64 b 6)) in
                let ci_p = ptr_add b corr_i8 (bin64 b B64Shl slot (c64 b 5)) in
                let raw_dot = call b TI32 "ptlf_dot32_i16_i8_raw_simd" [hx_p; ci_p] in
                if_then b (bin b BCmpNe raw_dot (c32 b 0)) (fun () ->
                  let r_bias_c = bin b BAdd base_bias
                    (bin b BAdd (bin b BSub r_cs (c32 b ptlf_bias16)) (bin b BSub r_xs (c32 b ptlf_bias16))) in
                  let term_v = call b TI32 "ptlf_m_q8_encode_hsum" [raw_dot; r_bias_c; c32 b 0] in
                  mov b acc (call b TI32 "p16_add" [acc; term_v])))))));
      term b (TRet acc) | _ -> assert false);

  (* 2. ptlf_gemm_row1_q8 *)
  def_fn "ptlf_gemm_row1_q8"
    [("W", TPtr); ("rr", TI64); ("sh_chunk", TI32);
     ("r_sT", TI32); ("r_sT_off", TI32);
     ("has_srms", TI32); ("r_srms", TI32); ("r_srms_off", TI32);
     ("base", TPtr); ("nb", TI64); ("nb_pow2", TI64)] TI32
    (fun b -> function [w; rr; sh_chunk; r_sT; r_sT_off; has_srms; r_srms; r_srms_off; base; nb; nb_pow2] ->
      let ret = vreg b TI32 in mov b ret (c32 b 0);
      let srms_ok = bin b BOr (bin b BCmpEq has_srms (c32 b 0)) (bin b BCmpNe r_srms (c32 b 0)) in
      let rsc = p16_code_r_inline b (ld b WU16 (ptr_idx2 b (ld b WI64 w off_row_scales) rr) 0) in
      let nz = m8_tok_nz b base nb in
      let ok = bin b BAnd (bin b BCmpNe r_sT (c32 b 0))
                 (bin b BAnd srms_ok (bin b BAnd (bin b BCmpNe rsc (c32 b 0)) (bin b BCmpNe nz (c32 b 0)))) in
      if_then b ok (fun () ->
        let tok_q = m8_tok_q b base nb in
        let xrel = m8_tok_rel b base nb in
        let bpw = ld b WI32 w off_bpw in
        let w_rel = ld b WI64 w off_w_rel in
        let q_u32 = ld b WI64 w off_q_u32 in
        let hsum = vreg b TI32 in mov b hsum (c32 b 0);
        if_else b (bin64 b B64CmpEq q_u32 (c64 b 0))
          (fun () ->
            let r0 = bin64 b B64And rr (c64 b (-4)) in
            let rdiv4 = bin64 b B64Shr r0 (c64 b 2) in
            let t_blk = bin64 b B64Mul r0 nb in
            let h4 = alloca b 16 in
            st b WI64 h4 0 (c64 b 0); st b WI64 h4 8 (c64 b 0);
            let sw16 = ld b WI64 w off_swar2_i16 in
            let sw32 = ld b WI64 w off_swar2_i32 in
            let ri8 = ld b WI64 w off_raw_i8 in
            let ri16 = ld b WI64 w off_raw_i16 in
            if_else b (bin64 b B64CmpNe sw16 (c64 b 0))
              (fun () ->
                let wp = ptr_add b sw16 (bin64 b B64Shl (bin64 b B64Mul rdiv4 nb) (c64 b 7)) in
                ignore (call b TVoid "ptlf_q8_tile4x1_swar2_i16_simd"
                  [h4; bpw; wp; ptr_idx2 b w_rel t_blk; m8_tok_i8 b base nb; xrel; nb; sh_chunk]))
              (fun () ->
                if_else b (bin64 b B64CmpNe sw32 (c64 b 0))
                  (fun () ->
                    let wp = ptr_add b sw32 (bin64 b B64Shl (bin64 b B64Mul rdiv4 nb) (c64 b 8)) in
                    ignore (call b TVoid "ptlf_q8_tile4x1_swar2_m5_simd"
                      [h4; wp; ptr_idx2 b w_rel t_blk; m8_tok_i8 b base nb; xrel; nb; sh_chunk]))
                  (fun () ->
                    if_else b (bin64 b B64CmpNe ri8 (c64 b 0))
                      (fun () ->
                        let wp = ptr_add b ri8 (bin64 b B64Shl (bin64 b B64Mul rdiv4 nb) (c64 b 7)) in
                        ignore (call b TVoid "ptlf_q8_tile4x1_raw_i8_simd"
                          [h4; wp; ptr_idx2 b w_rel t_blk; m8_tok_i8 b base nb; xrel; nb; sh_chunk]))
                      (fun () ->
                        if_then b (bin64 b B64CmpNe ri16 (c64 b 0)) (fun () ->
                          let wp = ptr_add b ri16 (bin64 b B64Shl (bin64 b B64Mul rdiv4 nb) (c64 b 8)) in
                          ignore (call b TVoid "ptlf_q8_tile4x1_raw_i16_simd"
                            [h4; bpw; wp; ptr_idx2 b w_rel t_blk; base; xrel; nb; sh_chunk])))));
            mov b hsum (ld b WI32 (ptr_idx4 b h4 (bin64 b B64And rr (c64 b 3))) 0))
          (fun () ->
            let nr4 = ld b WI64 w off_n_rows4 in
            let blk0 = vreg b TI64 in
            let bstr = vreg b TI64 in
            if_else b (bin64 b B64CmpULt rr nr4)
              (fun () ->
                let t = bin64 b B64Shl (bin64 b B64Mul (bin64 b B64Shr rr (c64 b 2)) nb) (c64 b 2) in
                mov b blk0 (bin64 b B64Add t (bin64 b B64And rr (c64 b 3)));
                mov b bstr (c64 b 4))
              (fun () ->
                mov b blk0 (bin64 b B64Mul rr nb);
                mov b bstr (c64 b 1));
            let wpb = i32_to_i64z b (call b TI32 "ptlf_ext_m_poly_words_per_blk" [bpw]) in
            let qp = ptr_idx4 b q_u32 (bin64 b B64Mul blk0 wpb) in
            let wrp = ptr_idx2 b w_rel blk0 in
            if_else b (bin b BCmpGe bpw (c32 b 9))
              (fun () -> mov b hsum (call b TI32 "ptlf_q8_row1_poly_i16_simd" [bpw; qp; wrp; bstr; base; xrel; nb; sh_chunk]))
              (fun () -> mov b hsum (call b TI32 "ptlf_q8_row1_poly_i8_simd" [bpw; qp; wrp; bstr; m8_tok_i8 b base nb; xrel; nb; sh_chunk])));
        let wrb = ld b WI32 (ptr_idx4 b (ld b WI64 w off_row_r_bias) rr) 0 in
        let r_bias = call b TI32 "ptlf_ext_ptlf_fwd_dot_r_bias" [wrb; r_sT_off; r_srms_off; tok_q] in
        let v = vreg b TI32 in
        mov b v (call b TI32 "ptlf_m_q8_encode_hsum" [hsum; r_bias; bin b BAdd sh_chunk (c32 b 3)]);
        if_then b (bin64 b B64CmpNe (ld b WI64 w off_corr_i8) (c64 b 0)) (fun () ->
          let cv = call b TI32 "ptlf_corr_row_p16" [w; rr; r_sT_off; r_srms_off; m8_tok_hxi16 b base nb; m8_tok_hxscales b base nb nb_pow2] in
          mov b v (call b TI32 "p16_add" [v; cv]));
        mov b ret v);
      term b (TRet ret) | _ -> assert false);

  (* 3. ptlf_gemm_tile4x1_q8 *)
  def_fn "ptlf_gemm_tile4x1_q8"
    [("out4", TPtr); ("W", TPtr); ("r", TI64); ("sh_chunk", TI32);
     ("r_sT", TI32); ("r_sT_off", TI32);
     ("has_srms", TI32); ("r_srms", TI32); ("r_srms_off", TI32);
     ("base", TPtr); ("nb", TI64); ("nb_pow2", TI64)] TVoid
    (fun b -> function [out4; w; r; sh_chunk; r_sT; r_sT_off; has_srms; r_srms; r_srms_off; base; nb; nb_pow2] ->
      let srms_ok = bin b BOr (bin b BCmpEq has_srms (c32 b 0)) (bin b BCmpNe r_srms (c32 b 0)) in
      let nz = m8_tok_nz b base nb in
      let ok = bin b BAnd (bin b BCmpNe r_sT (c32 b 0)) (bin b BAnd srms_ok (bin b BCmpNe nz (c32 b 0))) in
      if_else b ok
        (fun () ->
          let tok_q = m8_tok_q b base nb in
          let xrel = m8_tok_rel b base nb in
          let tile_blk = bin64 b B64Mul r nb in
          let rdiv4 = bin64 b B64Shr r (c64 b 2) in
          let bpw = ld b WI32 w off_bpw in
          let w_rel = ptr_idx2 b (ld b WI64 w off_w_rel) tile_blk in
          let hsum4 = alloca b 16 in
          let sw16 = ld b WI64 w off_swar2_i16 in
          let sw32 = ld b WI64 w off_swar2_i32 in
          let ri8 = ld b WI64 w off_raw_i8 in
          let ri16 = ld b WI64 w off_raw_i16 in
          if_else b (bin64 b B64CmpNe sw16 (c64 b 0))
            (fun () ->
              let wp = ptr_add b sw16 (bin64 b B64Shl (bin64 b B64Mul rdiv4 nb) (c64 b 7)) in
              ignore (call b TVoid "ptlf_q8_tile4x1_swar2_i16_simd" [hsum4; bpw; wp; w_rel; m8_tok_i8 b base nb; xrel; nb; sh_chunk]))
            (fun () ->
              if_else b (bin64 b B64CmpNe sw32 (c64 b 0))
                (fun () ->
                  let wp = ptr_add b sw32 (bin64 b B64Shl (bin64 b B64Mul rdiv4 nb) (c64 b 8)) in
                  ignore (call b TVoid "ptlf_q8_tile4x1_swar2_m5_simd" [hsum4; wp; w_rel; m8_tok_i8 b base nb; xrel; nb; sh_chunk]))
                (fun () ->
                  if_else b (bin64 b B64CmpNe ri8 (c64 b 0))
                    (fun () ->
                      let wp = ptr_add b ri8 (bin64 b B64Shl (bin64 b B64Mul rdiv4 nb) (c64 b 7)) in
                      ignore (call b TVoid "ptlf_q8_tile4x1_raw_i8_simd" [hsum4; wp; w_rel; m8_tok_i8 b base nb; xrel; nb; sh_chunk]))
                    (fun () ->
                      if_else b (bin64 b B64CmpNe ri16 (c64 b 0))
                        (fun () ->
                          let wp = ptr_add b ri16 (bin64 b B64Shl (bin64 b B64Mul rdiv4 nb) (c64 b 8)) in
                          ignore (call b TVoid "ptlf_q8_tile4x1_raw_i16_simd" [hsum4; bpw; wp; w_rel; base; xrel; nb; sh_chunk]))
                        (fun () ->
                          let wpb = i32_to_i64z b (call b TI32 "ptlf_ext_m_poly_words_per_blk" [bpw]) in
                          let qp = ptr_idx4 b (ld b WI64 w off_q_u32) (bin64 b B64Mul tile_blk wpb) in
                          if_else b (bin b BCmpGe bpw (c32 b 9))
                            (fun () -> ignore (call b TVoid "ptlf_q8_tile4x1_poly_i16_simd" [hsum4; bpw; qp; w_rel; base; xrel; nb; sh_chunk]))
                            (fun () -> ignore (call b TVoid "ptlf_q8_tile4x1_poly_i8_simd" [hsum4; bpw; qp; w_rel; m8_tok_i8 b base nb; xrel; nb; sh_chunk]))))));
          let base_off = bin b BAdd (bin b BAdd r_sT_off r_srms_off) (bin b BLsl tok_q (c32 b 8)) in
          let sh_tot = bin b BAdd sh_chunk (c32 b 3) in
          let rrb = ld b WI64 w off_row_r_bias in
          let has_corr = bin64 b B64CmpNe (ld b WI64 w off_corr_i8) (c64 b 0) in
          let hxi = m8_tok_hxi16 b base nb in
          let hxs = m8_tok_hxscales b base nb nb_pow2 in
          for_u64 b (c64 b 0) (c64 b 4) (c64 b 1) (fun ri ->
            let rr = bin64 b B64Add r ri in
            let v = vreg b TI32 in
            mov b v (call b TI32 "ptlf_m_q8_encode_hsum"
              [ld b WI32 (ptr_idx4 b hsum4 ri) 0; bin b BAdd (ld b WI32 (ptr_idx4 b rrb rr) 0) base_off; sh_tot]);
            if_then b has_corr (fun () ->
              let cv = call b TI32 "ptlf_corr_row_p16" [w; rr; r_sT_off; r_srms_off; hxi; hxs] in
              mov b v (call b TI32 "p16_add" [v; cv]));
            st b WI16 (ptr_idx2 b out4 ri) 0 v))
        (fun () ->
          st b WI64 out4 0 (c64 b 0));
      term b TRetVoid | _ -> assert false);

  (* 4. ptlf_gemm_tile4x2_q8 *)
  def_fn "ptlf_gemm_tile4x2_q8"
    [("out_pair", TPtr); ("W", TPtr); ("r", TI64); ("sh_chunk", TI32);
     ("r_sT", TI32); ("r_sT_off", TI32);
     ("has_srms", TI32); ("r_srms0", TI32); ("r_srms0_off", TI32);
     ("r_srms1", TI32); ("r_srms1_off", TI32);
     ("base0", TPtr); ("base1", TPtr); ("nb", TI64); ("nb_pow2", TI64)] TVoid
    (fun b -> function [out_pair; w; r; sh_chunk; r_sT; r_sT_off; has_srms; r_srms0; r_srms0_off; r_srms1; r_srms1_off; base0; base1; nb; nb_pow2] ->
      let out1 = ptr_add b out_pair (c64 b 8) in
      let ok0 = bin b BAnd (bin b BCmpNe r_sT (c32 b 0)) (bin b BOr (bin b BCmpEq has_srms (c32 b 0)) (bin b BCmpNe r_srms0 (c32 b 0))) in
      let ok1 = bin b BAnd (bin b BCmpNe r_sT (c32 b 0)) (bin b BOr (bin b BCmpEq has_srms (c32 b 0)) (bin b BCmpNe r_srms1 (c32 b 0))) in
      let nz0 = vreg b TI32 in mov b nz0 (c32 b 0);
      if_then b ok0 (fun () -> mov b nz0 (m8_tok_nz b base0 nb));
      let nz1 = vreg b TI32 in mov b nz1 (c32 b 0);
      if_then b ok1 (fun () -> mov b nz1 (m8_tok_nz b base1 nb));
      if_else b (bin b BAnd (bin b BCmpEq nz0 (c32 b 0)) (bin b BCmpEq nz1 (c32 b 0)))
        (fun () -> st b WI64 out_pair 0 (c64 b 0); st b WI64 out1 0 (c64 b 0))
        (fun () ->
          if_else b (bin b BCmpEq nz1 (c32 b 0))
            (fun () ->
              ignore (call b TVoid "ptlf_gemm_tile4x1_q8" [out_pair; w; r; sh_chunk; r_sT; r_sT_off; has_srms; r_srms0; r_srms0_off; base0; nb; nb_pow2]);
              st b WI64 out1 0 (c64 b 0))
            (fun () ->
              if_else b (bin b BCmpEq nz0 (c32 b 0))
                (fun () ->
                  st b WI64 out_pair 0 (c64 b 0);
                  ignore (call b TVoid "ptlf_gemm_tile4x1_q8" [out1; w; r; sh_chunk; r_sT; r_sT_off; has_srms; r_srms1; r_srms1_off; base1; nb; nb_pow2]))
                (fun () ->
                  let tile_blk = bin64 b B64Mul r nb in
                  let rdiv4 = bin64 b B64Shr r (c64 b 2) in
                  let bpw = ld b WI32 w off_bpw in
                  let w_rel = ptr_idx2 b (ld b WI64 w off_w_rel) tile_blk in
                  let hsum = alloca b 32 in
                  let xrel0 = m8_tok_rel b base0 nb in
                  let xrel1 = m8_tok_rel b base1 nb in
                  let sw16 = ld b WI64 w off_swar2_i16 in
                  let sw32 = ld b WI64 w off_swar2_i32 in
                  let ri8 = ld b WI64 w off_raw_i8 in
                  let ri16 = ld b WI64 w off_raw_i16 in
                  if_else b (bin64 b B64CmpNe sw16 (c64 b 0))
                    (fun () ->
                      let wp = ptr_add b sw16 (bin64 b B64Shl (bin64 b B64Mul rdiv4 nb) (c64 b 7)) in
                      ignore (call b TVoid "ptlf_q8_tile4x2_swar2_i16_simd"
                        [hsum; bpw; wp; w_rel; m8_tok_i8 b base0 nb; xrel0; m8_tok_i8 b base1 nb; xrel1; nb; sh_chunk]))
                    (fun () ->
                      if_else b (bin64 b B64CmpNe sw32 (c64 b 0))
                        (fun () ->
                          let wp = ptr_add b sw32 (bin64 b B64Shl (bin64 b B64Mul rdiv4 nb) (c64 b 8)) in
                          ignore (call b TVoid "ptlf_q8_tile4x2_swar2_m5_simd"
                            [hsum; wp; w_rel; m8_tok_i8 b base0 nb; xrel0; m8_tok_i8 b base1 nb; xrel1; nb; sh_chunk]))
                        (fun () ->
                          if_else b (bin64 b B64CmpNe ri8 (c64 b 0))
                            (fun () ->
                              let wp = ptr_add b ri8 (bin64 b B64Shl (bin64 b B64Mul rdiv4 nb) (c64 b 7)) in
                              ignore (call b TVoid "ptlf_q8_tile4x2_raw_i8_simd"
                                [hsum; wp; w_rel; m8_tok_i8 b base0 nb; xrel0; m8_tok_i8 b base1 nb; xrel1; nb; sh_chunk]))
                            (fun () ->
                              if_else b (bin64 b B64CmpNe ri16 (c64 b 0))
                                (fun () ->
                                  let wp = ptr_add b ri16 (bin64 b B64Shl (bin64 b B64Mul rdiv4 nb) (c64 b 8)) in
                                  ignore (call b TVoid "ptlf_q8_tile4x2_raw_i16_simd"
                                    [hsum; bpw; wp; w_rel; base0; xrel0; base1; xrel1; nb; sh_chunk]))
                                (fun () ->
                                  let wpb = i32_to_i64z b (call b TI32 "ptlf_ext_m_poly_words_per_blk" [bpw]) in
                                  let qp = ptr_idx4 b (ld b WI64 w off_q_u32) (bin64 b B64Mul tile_blk wpb) in
                                  if_else b (bin b BCmpGe bpw (c32 b 9))
                                    (fun () -> ignore (call b TVoid "ptlf_q8_tile4x2_poly_i16_simd"
                                      [hsum; bpw; qp; w_rel; base0; xrel0; base1; xrel1; nb; sh_chunk]))
                                    (fun () -> ignore (call b TVoid "ptlf_q8_tile4x2_poly_i8_simd"
                                      [hsum; bpw; qp; w_rel; m8_tok_i8 b base0 nb; xrel0; m8_tok_i8 b base1 nb; xrel1; nb; sh_chunk]))))));
                  let off0 = bin b BAdd (bin b BAdd r_sT_off r_srms0_off) (bin b BLsl (m8_tok_q b base0 nb) (c32 b 8)) in
                  let off1 = bin b BAdd (bin b BAdd r_sT_off r_srms1_off) (bin b BLsl (m8_tok_q b base1 nb) (c32 b 8)) in
                  let sh_tot = bin b BAdd sh_chunk (c32 b 3) in
                  let rrb = ld b WI64 w off_row_r_bias in
                  let has_corr = bin64 b B64CmpNe (ld b WI64 w off_corr_i8) (c64 b 0) in
                  let hxi0 = m8_tok_hxi16 b base0 nb in
                  let hxs0 = m8_tok_hxscales b base0 nb nb_pow2 in
                  let hxi1 = m8_tok_hxi16 b base1 nb in
                  let hxs1 = m8_tok_hxscales b base1 nb nb_pow2 in
                  let hsum1 = ptr_add b hsum (c64 b 16) in
                  for_u64 b (c64 b 0) (c64 b 4) (c64 b 1) (fun ri ->
                    let rr = bin64 b B64Add r ri in
                    let wrb = ld b WI32 (ptr_idx4 b rrb rr) 0 in
                    let v0 = vreg b TI32 in
                    mov b v0 (call b TI32 "ptlf_m_q8_encode_hsum" [ld b WI32 (ptr_idx4 b hsum ri) 0; bin b BAdd wrb off0; sh_tot]);
                    let v1 = vreg b TI32 in
                    mov b v1 (call b TI32 "ptlf_m_q8_encode_hsum" [ld b WI32 (ptr_idx4 b hsum1 ri) 0; bin b BAdd wrb off1; sh_tot]);
                    if_then b has_corr (fun () ->
                      mov b v0 (call b TI32 "p16_add" [v0; call b TI32 "ptlf_corr_row_p16" [w; rr; r_sT_off; r_srms0_off; hxi0; hxs0]]);
                      mov b v1 (call b TI32 "p16_add" [v1; call b TI32 "ptlf_corr_row_p16" [w; rr; r_sT_off; r_srms1_off; hxi1; hxs1]]));
                    st b WI16 (ptr_idx2 b out_pair ri) 0 v0;
                    st b WI16 (ptr_idx2 b out1 ri) 0 v1))));
      term b TRetVoid | _ -> assert false);

  (* 5. ptlf_gemm_tile4x1_raw_q8 *)
  def_fn "ptlf_gemm_tile4x1_raw_q8"
    [("out4", TPtr); ("W", TPtr); ("r", TI64); ("w_unp", TPtr); ("sh_chunk", TI32);
     ("r_sT", TI32); ("r_sT_off", TI32);
     ("has_srms", TI32); ("r_srms", TI32); ("r_srms_off", TI32);
     ("base", TPtr); ("nb", TI64); ("nb_pow2", TI64)] TVoid
    (fun b -> function [out4; w; r; w_unp; sh_chunk; r_sT; r_sT_off; has_srms; r_srms; r_srms_off; base; nb; nb_pow2] ->
      let srms_ok = bin b BOr (bin b BCmpEq has_srms (c32 b 0)) (bin b BCmpNe r_srms (c32 b 0)) in
      let nz = m8_tok_nz b base nb in
      let ok = bin b BAnd (bin b BCmpNe r_sT (c32 b 0)) (bin b BAnd srms_ok (bin b BCmpNe nz (c32 b 0))) in
      if_else b ok
        (fun () ->
          let tok_q = m8_tok_q b base nb in
          let xrel = m8_tok_rel b base nb in
          let w_rel = ptr_idx2 b (ld b WI64 w off_w_rel) (bin64 b B64Mul r nb) in
          let bpw = ld b WI32 w off_bpw in
          let hsum4 = alloca b 16 in
          if_else b (bin b BCmpGe bpw (c32 b 9))
            (fun () -> ignore (call b TVoid "ptlf_q8_tile4x1_raw_i16_simd" [hsum4; bpw; w_unp; w_rel; base; xrel; nb; sh_chunk]))
            (fun () -> ignore (call b TVoid "ptlf_q8_tile4x1_raw_i8_simd" [hsum4; w_unp; w_rel; m8_tok_i8 b base nb; xrel; nb; sh_chunk]));
          let base_off = bin b BAdd (bin b BAdd r_sT_off r_srms_off) (bin b BLsl tok_q (c32 b 8)) in
          let sh_tot = bin b BAdd sh_chunk (c32 b 3) in
          let rrb = ld b WI64 w off_row_r_bias in
          let has_corr = bin64 b B64CmpNe (ld b WI64 w off_corr_i8) (c64 b 0) in
          let hxi = m8_tok_hxi16 b base nb in
          let hxs = m8_tok_hxscales b base nb nb_pow2 in
          for_u64 b (c64 b 0) (c64 b 4) (c64 b 1) (fun ri ->
            let rr = bin64 b B64Add r ri in
            let v = vreg b TI32 in
            mov b v (call b TI32 "ptlf_m_q8_encode_hsum"
              [ld b WI32 (ptr_idx4 b hsum4 ri) 0; bin b BAdd (ld b WI32 (ptr_idx4 b rrb rr) 0) base_off; sh_tot]);
            if_then b has_corr (fun () ->
              mov b v (call b TI32 "p16_add" [v; call b TI32 "ptlf_corr_row_p16" [w; rr; r_sT_off; r_srms_off; hxi; hxs]]));
            st b WI16 (ptr_idx2 b out4 ri) 0 v))
        (fun () -> st b WI64 out4 0 (c64 b 0));
      term b TRetVoid | _ -> assert false);

  (* 6. ptlf_gemm_tile4x2_raw_q8 *)
  def_fn "ptlf_gemm_tile4x2_raw_q8"
    [("out_pair", TPtr); ("W", TPtr); ("r", TI64); ("w_unp", TPtr); ("sh_chunk", TI32);
     ("r_sT", TI32); ("r_sT_off", TI32);
     ("has_srms", TI32); ("r_srms0", TI32); ("r_srms0_off", TI32);
     ("r_srms1", TI32); ("r_srms1_off", TI32);
     ("base0", TPtr); ("base1", TPtr); ("nb", TI64); ("nb_pow2", TI64)] TVoid
    (fun b -> function [out_pair; w; r; w_unp; sh_chunk; r_sT; r_sT_off; has_srms; r_srms0; r_srms0_off; r_srms1; r_srms1_off; base0; base1; nb; nb_pow2] ->
      let out1 = ptr_add b out_pair (c64 b 8) in
      let ok0 = bin b BAnd (bin b BCmpNe r_sT (c32 b 0)) (bin b BOr (bin b BCmpEq has_srms (c32 b 0)) (bin b BCmpNe r_srms0 (c32 b 0))) in
      let ok1 = bin b BAnd (bin b BCmpNe r_sT (c32 b 0)) (bin b BOr (bin b BCmpEq has_srms (c32 b 0)) (bin b BCmpNe r_srms1 (c32 b 0))) in
      let nz0 = vreg b TI32 in mov b nz0 (c32 b 0);
      if_then b ok0 (fun () -> mov b nz0 (m8_tok_nz b base0 nb));
      let nz1 = vreg b TI32 in mov b nz1 (c32 b 0);
      if_then b ok1 (fun () -> mov b nz1 (m8_tok_nz b base1 nb));
      if_else b (bin b BAnd (bin b BCmpEq nz0 (c32 b 0)) (bin b BCmpEq nz1 (c32 b 0)))
        (fun () -> st b WI64 out_pair 0 (c64 b 0); st b WI64 out1 0 (c64 b 0))
        (fun () ->
          if_else b (bin b BCmpEq nz1 (c32 b 0))
            (fun () ->
              ignore (call b TVoid "ptlf_gemm_tile4x1_raw_q8" [out_pair; w; r; w_unp; sh_chunk; r_sT; r_sT_off; has_srms; r_srms0; r_srms0_off; base0; nb; nb_pow2]);
              st b WI64 out1 0 (c64 b 0))
            (fun () ->
              if_else b (bin b BCmpEq nz0 (c32 b 0))
                (fun () ->
                  st b WI64 out_pair 0 (c64 b 0);
                  ignore (call b TVoid "ptlf_gemm_tile4x1_raw_q8" [out1; w; r; w_unp; sh_chunk; r_sT; r_sT_off; has_srms; r_srms1; r_srms1_off; base1; nb; nb_pow2]))
                (fun () ->
                  let w_rel = ptr_idx2 b (ld b WI64 w off_w_rel) (bin64 b B64Mul r nb) in
                  let bpw = ld b WI32 w off_bpw in
                  let hsum = alloca b 32 in
                  let xrel0 = m8_tok_rel b base0 nb in
                  let xrel1 = m8_tok_rel b base1 nb in
                  if_else b (bin b BCmpGe bpw (c32 b 9))
                    (fun () -> ignore (call b TVoid "ptlf_q8_tile4x2_raw_i16_simd" [hsum; bpw; w_unp; w_rel; base0; xrel0; base1; xrel1; nb; sh_chunk]))
                    (fun () -> ignore (call b TVoid "ptlf_q8_tile4x2_raw_i8_simd" [hsum; w_unp; w_rel; m8_tok_i8 b base0 nb; xrel0; m8_tok_i8 b base1 nb; xrel1; nb; sh_chunk]));
                  let off0 = bin b BAdd (bin b BAdd r_sT_off r_srms0_off) (bin b BLsl (m8_tok_q b base0 nb) (c32 b 8)) in
                  let off1 = bin b BAdd (bin b BAdd r_sT_off r_srms1_off) (bin b BLsl (m8_tok_q b base1 nb) (c32 b 8)) in
                  let sh_tot = bin b BAdd sh_chunk (c32 b 3) in
                  let rrb = ld b WI64 w off_row_r_bias in
                  let has_corr = bin64 b B64CmpNe (ld b WI64 w off_corr_i8) (c64 b 0) in
                  let hxi0 = m8_tok_hxi16 b base0 nb in
                  let hxs0 = m8_tok_hxscales b base0 nb nb_pow2 in
                  let hxi1 = m8_tok_hxi16 b base1 nb in
                  let hxs1 = m8_tok_hxscales b base1 nb nb_pow2 in
                  let hsum1 = ptr_add b hsum (c64 b 16) in
                  for_u64 b (c64 b 0) (c64 b 4) (c64 b 1) (fun ri ->
                    let rr = bin64 b B64Add r ri in
                    let wrb = ld b WI32 (ptr_idx4 b rrb rr) 0 in
                    let v0 = vreg b TI32 in
                    mov b v0 (call b TI32 "ptlf_m_q8_encode_hsum" [ld b WI32 (ptr_idx4 b hsum ri) 0; bin b BAdd wrb off0; sh_tot]);
                    let v1 = vreg b TI32 in
                    mov b v1 (call b TI32 "ptlf_m_q8_encode_hsum" [ld b WI32 (ptr_idx4 b hsum1 ri) 0; bin b BAdd wrb off1; sh_tot]);
                    if_then b has_corr (fun () ->
                      mov b v0 (call b TI32 "p16_add" [v0; call b TI32 "ptlf_corr_row_p16" [w; rr; r_sT_off; r_srms0_off; hxi0; hxs0]]);
                      mov b v1 (call b TI32 "p16_add" [v1; call b TI32 "ptlf_corr_row_p16" [w; rr; r_sT_off; r_srms1_off; hxi1; hxs1]]));
                    st b WI16 (ptr_idx2 b out_pair ri) 0 v0;
                    st b WI16 (ptr_idx2 b out1 ri) 0 v1))));
      term b TRetVoid | _ -> assert false);

  (* 6b. ptlf_gemm_tile4x6_q8: tokens t..t+5 x rows r..r+3 from raw_i8 tiles.
     out24[ti * 4 + ri] gets the same p16 as ptlf_gemm_tile4x2_q8 for that (token, row).
     Caller checks r_sT <> 0, raw_i8 present, no swar2 tiles. *)
  def_fn "ptlf_gemm_tile4x6_q8"
    [("out24", TPtr); ("W", TPtr); ("r", TI64); ("sh_chunk", TI32); ("r_sT_off", TI32);
     ("s_rms", TPtr); ("x_buf", TPtr); ("stride", TI64); ("t", TI64); ("nb", TI64); ("nb_pow2", TI64)] TVoid
    (fun b -> function [out24; w; r; sh_chunk; r_sT_off; s_rms; x_buf; stride; t; nb; nb_pow2] ->
      let has_srms = bin64 b B64CmpNe s_rms (c64 b 0) in
      let hsum24 = alloca b 96 in
      let rdiv4 = bin64 b B64Shr r (c64 b 2) in
      let wp = ptr_add b (ld b WI64 w off_raw_i8) (bin64 b B64Shl (bin64 b B64Mul rdiv4 nb) (c64 b 7)) in
      let wrp = ptr_idx2 b (ld b WI64 w off_w_rel) (bin64 b B64Mul r nb) in
      let rrb = ld b WI64 w off_row_r_bias in
      let has_corr = bin64 b B64CmpNe (ld b WI64 w off_corr_i8) (c64 b 0) in
      let sh_tot = bin b BAdd sh_chunk (c32 b 3) in
      ignore (call b TVoid "ptlf_q8_tile4x6_raw_i8_simd" [hsum24; wp; wrp; x_buf; stride; t; nb; sh_chunk]);
      for_u64 b (c64 b 0) (c64 b 6) (c64 b 1) (fun ti ->
        let tm = bin64 b B64Add t ti in
        let base_m = ptr_add b x_buf (bin64 b B64Mul tm stride) in
        let rs_m = vreg b TI32 in
        if_else b has_srms
          (fun () -> mov b rs_m (p16_code_r_inline b (ld b WU16 (ptr_idx2 b s_rms tm) 0)))
          (fun () -> mov b rs_m (c32 b ptlf_one16));
        let dst_m = ptr_add b out24 (bin64 b B64Shl ti (c64 b 3)) in
        let srms_ok = bin b BOr (bin b BCmpEq has_srms (c32 b 0)) (bin b BCmpNe rs_m (c32 b 0)) in
        let nz_m = m8_tok_nz b base_m nb in
        if_else b (bin b BAnd srms_ok (bin b BCmpNe nz_m (c32 b 0)))
          (fun () ->
            let rsm_off = bin b BSub rs_m (c32 b ptlf_bias16) in
            let off_m = bin b BAdd (bin b BAdd r_sT_off rsm_off) (bin b BLsl (m8_tok_q b base_m nb) (c32 b 8)) in
            let hxi = m8_tok_hxi16 b base_m nb in
            let hxs = m8_tok_hxscales b base_m nb nb_pow2 in
            let hrow = ptr_add b hsum24 (bin64 b B64Shl ti (c64 b 4)) in
            for_u64 b (c64 b 0) (c64 b 4) (c64 b 1) (fun ri ->
              let r_row = bin64 b B64Add r ri in
              let wrb = ld b WI32 (ptr_idx4 b rrb r_row) 0 in
              let v = vreg b TI32 in
              mov b v (call b TI32 "ptlf_m_q8_encode_hsum" [ld b WI32 (ptr_idx4 b hrow ri) 0; bin b BAdd wrb off_m; sh_tot]);
              if_then b has_corr (fun () ->
                mov b v (call b TI32 "p16_add" [v; call b TI32 "ptlf_corr_row_p16" [w; r_row; r_sT_off; rsm_off; hxi; hxs]]));
              st b WI16 (ptr_idx2 b dst_m ri) 0 v))
          (fun () -> st b WI64 dst_m 0 (c64 b 0)));
      term b TRetVoid | _ -> assert false);

  (* 7a. ptlf_gemm_raw_buf_range *)
  def_fn "ptlf_gemm_raw_buf_range"
    [("dst_p16", TPtr); ("W", TPtr); ("x_buf", TPtr); ("stride", TI64);
     ("s_rms", TPtr); ("n_tokens", TI64); ("r0_in", TI64); ("r1", TI64)] TVoid
    (fun b -> function [dst_p16; w; x_buf; stride; s_rms; n_tokens; r0_in; r1] ->
      let n_rows = ld b WI64 w off_n_rows in
      let nb = ld b WI64 w off_n_blocks_per_row in
      let nb_pow2_raw = ld b WI64 w off_nb_pow2 in
      let nb_pow2 = vreg b TI64 in
      if_else b (bin64 b B64CmpNe nb_pow2_raw (c64 b 0))
        (fun () -> mov b nb_pow2 nb_pow2_raw)
        (fun () -> mov b nb_pow2 (call b TI64 "ptlf_nb_pow2" [nb; c64 b 0]));
      let bpw = ld b WI32 w off_bpw in
      let sh_chunk = call b TI32 "ptlf_ext_m_q8_chunk_shift" [bpw; i64_to_i32 b nb] in
      let r_sT = p16_code_r_inline b (ld b WU16 w off_s_T) in
      let r_sT_off = bin b BSub r_sT (c32 b ptlf_bias16) in
      let has_srms = bin64 b B64CmpNe s_rms (c64 b 0) in
      let isa_id = call b TI32 "ptlf_mc_isa_active_id" [] in
      let blk_m = i32_to_i64z b (call b TI32 "ptlf_ext_ptlf_infer_block_m" [bpw; isa_id]) in
      let blk_n = i32_to_i64z b (call b TI32 "ptlf_ext_ptlf_infer_block_n" [bpw; isa_id]) in
      let amx_b = ld b WI64 w off_amx_b in
      let m2_bp = ld b WI64 w off_m2_bp in
      let use_m2 = bin b BAnd (bin b BCmpEq bpw (c32 b 2))
                     (bin b BAnd (bin64 b B64CmpNe m2_bp (c64 b 0)) (bin64 b B64CmpULt n_tokens (c64 b 16))) in
      let has_amx_hw0 = bin b BAnd (bin b BCmpEq isa_id (c32 b 4)) (bin64 b B64CmpUGe n_tokens (c64 b 16)) in
      let use_amx_bounds = bin b BAnd (bin b BCmpEq use_m2 (c32 b 0))
                             (bin b BAnd has_amx_hw0 (bin64 b B64CmpNe amx_b (c64 b 0))) in
      let r = vreg b TI64 in mov b r r0_in;
      let nr4 = ld b WI64 w off_n_rows4 in
      let nr16 = ld b WI64 w off_n_rows16 in
      let load_rs t =
        let rs = vreg b TI32 in
        if_else b has_srms
          (fun () -> mov b rs (p16_code_r_inline b (ld b WU16 (ptr_idx2 b s_rms t) 0)))
          (fun () -> mov b rs (c32 b ptlf_one16));
        rs
      in
      (* Leading unaligned rows *)
      let lpre_h = lbl b and lpre_b = lbl b and lpre_e = lbl b in
      term b (TJmp lpre_h);
      bind b lpre_h;
      let pre_c = bin b BAnd (bin64 b B64CmpULt r r1) (bin64 b B64CmpNe (bin64 b B64And r (c64 b 3)) (c64 b 0)) in
      term b (TBr (pre_c, lpre_b, lpre_e));
      bind b lpre_b;
      for_u64 b (c64 b 0) n_tokens (c64 b 1) (fun t ->
        let rs0 = load_rs t in
        let v = call b TI32 "ptlf_gemm_row1_q8"
          [w; r; sh_chunk; r_sT; r_sT_off; has_srms; rs0; bin b BSub rs0 (c32 b ptlf_bias16);
           ptr_add b x_buf (bin64 b B64Mul t stride); nb; nb_pow2] in
        st b WI16 (ptr_idx2 b dst_p16 (bin64 b B64Add (bin64 b B64Mul t n_rows) r)) 0 v);
      mov b r (bin64 b B64Add r (c64 b 1));
      term b (TJmp lpre_h);
      bind b lpre_e;
      (* Path A: m2 bitnet tg *)
      let r4_lim = vreg b TI64 in
      if_else b (bin64 b B64CmpULt r1 nr4) (fun () -> mov b r4_lim r1) (fun () -> mov b r4_lim nr4);
      if_then b (bin b BAnd use_m2 (bin64 b B64CmpULe (bin64 b B64Add r (c64 b 4)) r4_lim)) (fun () ->
        let sh_tot = bin b BAdd sh_chunk (c32 b 3) in
        let w_rel_base = ld b WI64 w off_w_rel in
        let rrb = ld b WI64 w off_row_r_bias in
        let has_corr = bin64 b B64CmpNe (ld b WI64 w off_corr_i8) (c64 b 0) in
        let hsum4 = alloca b 16 in
        let lm2h = lbl b and lm2b = lbl b and lm2e = lbl b in
        term b (TJmp lm2h);
        bind b lm2h;
        term b (TBr (bin64 b B64CmpULe (bin64 b B64Add r (c64 b 4)) r4_lim, lm2b, lm2e));
        bind b lm2b;
        let bp_tile = ptr_idx4 b m2_bp (bin64 b B64Mul (bin64 b B64Mul (bin64 b B64Shr r (c64 b 2)) nb) (c64 b 12)) in
        let wrel_tile = ptr_idx2 b w_rel_base (bin64 b B64Mul r nb) in
        for_u64 b (c64 b 0) n_tokens (c64 b 1) (fun t ->
          let base = ptr_add b x_buf (bin64 b B64Mul t stride) in
          let rs0 = load_rs t in
          let dst_m = ptr_idx2 b dst_p16 (bin64 b B64Add (bin64 b B64Mul t n_rows) r) in
          let srms_ok = bin b BOr (bin b BCmpEq has_srms (c32 b 0)) (bin b BCmpNe rs0 (c32 b 0)) in
          let nz = m8_tok_nz b base nb in
          if_else b (bin b BAnd (bin b BCmpNe r_sT (c32 b 0)) (bin b BAnd srms_ok (bin b BCmpNe nz (c32 b 0))))
            (fun () ->
              let rsm_off = bin b BSub rs0 (c32 b ptlf_bias16) in
              let base_off = bin b BAdd (bin b BAdd r_sT_off rsm_off) (bin b BLsl (m8_tok_q b base nb) (c32 b 8)) in
              ignore (call b TVoid "ptlf_isa_m2_bitnet_gemv_4x1_fallback" [hsum4; bp_tile; wrel_tile; m8_tok_i8 b base nb; m8_tok_rel b base nb; nb; sh_chunk]);
              let hxi = m8_tok_hxi16 b base nb in
              let hxs = m8_tok_hxscales b base nb nb_pow2 in
              for_u64 b (c64 b 0) (c64 b 4) (c64 b 1) (fun ri ->
                let rr = bin64 b B64Add r ri in
                let v = vreg b TI32 in
                mov b v (call b TI32 "ptlf_m_q8_encode_hsum"
                  [ld b WI32 (ptr_idx4 b hsum4 ri) 0; bin b BAdd (ld b WI32 (ptr_idx4 b rrb rr) 0) base_off; sh_tot]);
                if_then b has_corr (fun () ->
                  mov b v (call b TI32 "p16_add" [v; call b TI32 "ptlf_corr_row_p16" [w; rr; r_sT_off; rsm_off; hxi; hxs]]));
                st b WI16 (ptr_idx2 b dst_m ri) 0 v))
            (fun () -> st b WI64 dst_m 0 (c64 b 0)));
        mov b r (bin64 b B64Add r (c64 b 4));
        term b (TJmp lm2h);
        bind b lm2e);
      (* Path B: AMX / AVX-512 VNNI 16x16 + 16x1 *)
      if_then b (bin b BAnd use_amx_bounds (bin64 b B64CmpEq (bin64 b B64And r (c64 b 15)) (c64 b 0))) (fun () ->
        let r_amx_raw = vreg b TI64 in
        if_else b (bin64 b B64CmpULt r1 nr16) (fun () -> mov b r_amx_raw r1) (fun () -> mov b r_amx_raw nr16);
        let r_amx_end = bin64 b B64And r_amx_raw (c64 b (-16)) in
        if_then b (bin64 b B64CmpULe (bin64 b B64Add r (c64 b 16)) r_amx_end) (fun () ->
          let sh_tot = bin b BAdd sh_chunk (c32 b 3) in
          let rrb = ld b WI64 w off_row_r_bias in
          let has_corr = bin64 b B64CmpNe (ld b WI64 w off_corr_i8) (c64 b 0) in
          let amx_ws = ld b WI64 w off_amx_wsum128 in
          let amx_wr = ld b WI64 w off_amx_wrel in
          let t_amx_end = vreg b TI64 in mov b t_amx_end (c64 b 0);
          let has_amx_hw = call b TI32 "ptlf_mc_has_amx_or_vnni" [] in
          if_then b (bin b BAnd (bin b BCmpNe has_amx_hw (c32 b 0)) (bin64 b B64CmpUGe n_tokens (c64 b 16))) (fun () ->
            mov b t_amx_end (bin64 b B64And n_tokens (c64 b (-16))));
          let ok_amx = vreg b TI32 in mov b ok_amx (c32 b 1);
          if_then b (bin64 b B64CmpUGt t_amx_end (c64 b 0)) (fun () ->
            let amx_blk_m = vreg b TI64 in
            if_else b (bin64 b B64CmpUGe blk_m (c64 b 16))
              (fun () -> mov b amx_blk_m (bin64 b B64And blk_m (c64 b (-16))))
              (fun () -> mov b amx_blk_m (c64 b 16));
            let max_mp = bin64 b B64Shr amx_blk_m (c64 b 4) in
            let a_u8 = call b TPtr "malloc" [bin64 b B64Shl (bin64 b B64Mul max_mp nb) (c64 b 9)] in
            let a_rel16 = call b TPtr "malloc" [bin64 b B64Shl (bin64 b B64Mul max_mp nb) (c64 b 5)] in
            let t_nz_all = call b TPtr "malloc" [bin64 b B64Shl max_mp (c64 b 5)] in
            let t_q256_all = call b TPtr "malloc" [bin64 b B64Shl max_mp (c64 b 6)] in
            let t_rsm_all = call b TPtr "malloc" [bin64 b B64Shl max_mp (c64 b 6)] in
            let alloc_ok = bin b BAnd (bin64 b B64CmpNe a_u8 (c64 b 0))
                             (bin b BAnd (bin64 b B64CmpNe a_rel16 (c64 b 0))
                               (bin b BAnd (bin64 b B64CmpNe t_nz_all (c64 b 0))
                                 (bin b BAnd (bin64 b B64CmpNe t_q256_all (c64 b 0)) (bin64 b B64CmpNe t_rsm_all (c64 b 0))))) in
            if_else b alloc_ok
              (fun () ->
                ignore (call b TVoid "ptlf_amx_cfg_16x16" []);
                let hsum16 = alloca b 1024 in
                let t_blk = vreg b TI64 in mov b t_blk (c64 b 0);
                let ltb_h = lbl b and ltb_b = lbl b and ltb_e = lbl b in
                term b (TJmp ltb_h);
                bind b ltb_h;
                term b (TBr (bin64 b B64CmpULt t_blk t_amx_end, ltb_b, ltb_e));
                bind b ltb_b;
                let t_end = vreg b TI64 in
                let t_nxt = bin64 b B64Add t_blk amx_blk_m in
                if_else b (bin64 b B64CmpULt t_nxt t_amx_end) (fun () -> mov b t_end t_nxt) (fun () -> mov b t_end t_amx_end);
                let n_mp = bin64 b B64Shr (bin64 b B64Sub t_end t_blk) (c64 b 4) in
                for_u64 b (c64 b 0) n_mp (c64 b 1) (fun mp ->
                  ignore (call b TVoid "ptlf_amx_pack_act16"
                    [ptr_add b a_u8 (bin64 b B64Shl (bin64 b B64Mul mp nb) (c64 b 9));
                     ptr_add b a_rel16 (bin64 b B64Shl (bin64 b B64Mul mp nb) (c64 b 5));
                     ptr_add b t_nz_all (bin64 b B64Shl mp (c64 b 5));
                     ptr_add b t_q256_all (bin64 b B64Shl mp (c64 b 6));
                     ptr_add b t_rsm_all (bin64 b B64Shl mp (c64 b 6));
                     x_buf; stride; s_rms; has_srms; nb; bin64 b B64Add t_blk (bin64 b B64Shl mp (c64 b 4))]));
                for_u64 b r r_amx_end (c64 b 16) (fun rr ->
                  let p = bin64 b B64Shr rr (c64 b 4) in
                  let pnb = bin64 b B64Mul p nb in
                  let wb = ptr_add b amx_b (bin64 b B64Shl pnb (c64 b 9)) in
                  let ws = ptr_add b amx_ws (bin64 b B64Shl pnb (c64 b 6)) in
                  let wr = ptr_add b amx_wr (bin64 b B64Shl pnb (c64 b 5)) in
                  for_u64 b (c64 b 0) n_mp (c64 b 1) (fun mp ->
                    let t = bin64 b B64Add t_blk (bin64 b B64Shl mp (c64 b 4)) in
                    let t_nz = ptr_add b t_nz_all (bin64 b B64Shl mp (c64 b 5)) in
                    let t_q256 = ptr_add b t_q256_all (bin64 b B64Shl mp (c64 b 6)) in
                    let t_rsm = ptr_add b t_rsm_all (bin64 b B64Shl mp (c64 b 6)) in
                    ignore (call b TVoid "ptlf_isa_amx_gemm_16x16_cfgd"
                      [hsum16; ptr_add b a_u8 (bin64 b B64Shl (bin64 b B64Mul mp nb) (c64 b 9));
                       ptr_add b a_rel16 (bin64 b B64Shl (bin64 b B64Mul mp nb) (c64 b 5)); wb; ws; wr; nb; sh_chunk]);
                    for_u64 b (c64 b 0) (c64 b 16) (c64 b 1) (fun m ->
                      let tm = bin64 b B64Add t m in
                      let dst_m = ptr_idx2 b dst_p16 (bin64 b B64Add (bin64 b B64Mul tm n_rows) rr) in
                      let m_nz = ld b WU16 (ptr_idx2 b t_nz m) 0 in
                      if_else b (bin b BAnd (bin b BCmpNe m_nz (c32 b 0)) (bin b BCmpNe r_sT (c32 b 0)))
                        (fun () ->
                          let base_m = ptr_add b x_buf (bin64 b B64Mul tm stride) in
                          let rsm_off = ld b WI32 (ptr_idx4 b t_rsm m) 0 in
                          let q256 = ld b WI32 (ptr_idx4 b t_q256 m) 0 in
                          let boff = bin b BAdd q256 (bin b BAdd r_sT_off rsm_off) in
                          let hxi = m8_tok_hxi16 b base_m nb in
                          let hxs = m8_tok_hxscales b base_m nb nb_pow2 in
                          let hrow = ptr_add b hsum16 (bin64 b B64Shl m (c64 b 6)) in
                          for_u64 b (c64 b 0) (c64 b 16) (c64 b 1) (fun n ->
                            let r_row = bin64 b B64Add rr n in
                            let v = vreg b TI32 in
                            mov b v (call b TI32 "ptlf_m_q8_encode_hsum"
                              [ld b WI32 (ptr_idx4 b hrow n) 0; bin b BAdd (ld b WI32 (ptr_idx4 b rrb r_row) 0) boff; sh_tot]);
                            if_then b has_corr (fun () ->
                              mov b v (call b TI32 "p16_add" [v; call b TI32 "ptlf_corr_row_p16" [w; r_row; r_sT_off; rsm_off; hxi; hxs]]));
                            st b WI16 (ptr_idx2 b dst_m n) 0 v))
                        (fun () -> ignore (call b TPtr "memset" [dst_m; c32 b 0; c64 b 32])))));
                mov b t_blk t_nxt;
                term b (TJmp ltb_h);
                bind b ltb_e;
                ignore (call b TVoid "ptlf_mc_amx_tilerelease" []))
              (fun () -> mov b ok_amx (c32 b 0));
            ignore (call b TVoid "free" [t_rsm_all]);
            ignore (call b TVoid "free" [t_q256_all]);
            ignore (call b TVoid "free" [t_nz_all]);
            ignore (call b TVoid "free" [a_rel16]);
            ignore (call b TVoid "free" [a_u8]));
          if_then b (bin b BAnd (bin b BCmpNe ok_amx (c32 b 0)) (bin64 b B64CmpULt t_amx_end n_tokens)) (fun () ->
            let a1_u8_stk = alloca b 8192 and a1_rel_stk = alloca b 512 in
            let a1_u8 = vreg b TPtr and a1_rel = vreg b TPtr in
            let use_a1_heap = bin64 b B64CmpUGt nb (c64 b 256) in
            if_else b use_a1_heap
              (fun () ->
                mov b a1_u8  (call b TPtr "malloc" [bin64 b B64Shl nb (c64 b 5)]);
                mov b a1_rel (call b TPtr "malloc" [bin64 b B64Shl nb (c64 b 1)]))
              (fun () -> mov b a1_u8 a1_u8_stk; mov b a1_rel a1_rel_stk);
            if_else b (bin b BAnd (bin64 b B64CmpNe a1_u8 (c64 b 0)) (bin64 b B64CmpNe a1_rel (c64 b 0)))
              (fun () ->
                let nz_p = alloca b 4 in
                let q256_p = alloca b 4 in
                let rsm_p = alloca b 4 in
                let hsum16 = alloca b 64 in
                for_u64 b t_amx_end n_tokens (c64 b 1) (fun tt ->
                  ignore (call b TVoid "ptlf_amx_pack_act1"
                    [a1_u8; a1_rel; nz_p; q256_p; rsm_p; x_buf; stride; s_rms; has_srms; nb; tt]);
                  let nz = ld b WU16 nz_p 0 in
                  if_else b (bin b BAnd (bin b BCmpNe nz (c32 b 0)) (bin b BCmpNe r_sT (c32 b 0)))
                    (fun () ->
                      let base_m = ptr_add b x_buf (bin64 b B64Mul tt stride) in
                      let q256 = ld b WI32 q256_p 0 in
                      let rsm_off = ld b WI32 rsm_p 0 in
                      let boff = bin b BAdd q256 (bin b BAdd r_sT_off rsm_off) in
                      let hxi = m8_tok_hxi16 b base_m nb in
                      let hxs = m8_tok_hxscales b base_m nb nb_pow2 in
                      for_u64 b r r_amx_end (c64 b 16) (fun rr ->
                        let p = bin64 b B64Shr rr (c64 b 4) in
                        let pnb = bin64 b B64Mul p nb in
                        ignore (call b TVoid "ptlf_isa_amx_gemv_16x1_fallback"
                          [hsum16; a1_u8; a1_rel;
                           ptr_add b amx_b (bin64 b B64Shl pnb (c64 b 9));
                           ptr_add b amx_ws (bin64 b B64Shl pnb (c64 b 6));
                           ptr_add b amx_wr (bin64 b B64Shl pnb (c64 b 5)); nb; sh_chunk]);
                        let dst_m = ptr_idx2 b dst_p16 (bin64 b B64Add (bin64 b B64Mul tt n_rows) rr) in
                        for_u64 b (c64 b 0) (c64 b 16) (c64 b 1) (fun n ->
                          let r_row = bin64 b B64Add rr n in
                          let v = vreg b TI32 in
                          mov b v (call b TI32 "ptlf_m_q8_encode_hsum"
                            [ld b WI32 (ptr_idx4 b hsum16 n) 0; bin b BAdd (ld b WI32 (ptr_idx4 b rrb r_row) 0) boff; sh_tot]);
                          if_then b has_corr (fun () ->
                            mov b v (call b TI32 "p16_add" [v; call b TI32 "ptlf_corr_row_p16" [w; r_row; r_sT_off; rsm_off; hxi; hxs]]));
                          st b WI16 (ptr_idx2 b dst_m n) 0 v)))
                    (fun () ->
                      ignore (call b TPtr "memset"
                        [ptr_idx2 b dst_p16 (bin64 b B64Add (bin64 b B64Mul tt n_rows) r); c32 b 0;
                         bin64 b B64Shl (bin64 b B64Sub r_amx_end r) (c64 b 1)]))))
              (fun () -> mov b ok_amx (c32 b 0));
            if_then b use_a1_heap (fun () ->
              ignore (call b TVoid "free" [a1_rel]);
              ignore (call b TVoid "free" [a1_u8])));
          if_then b (bin b BCmpNe ok_amx (c32 b 0)) (fun () -> mov b r r_amx_end)));
      (* Path C: 4-row blocked tile4x2 / tile4x1 *)
      let out_pair = alloca b 16 in
      let out_pair1 = ptr_add b out_pair (c64 b 8) in
      let ri16 = ld b WI64 w off_raw_i16 in
      let q_u32 = ld b WI64 w off_q_u32 in
      let is_raw16 = bin b BAnd (bin b BCmpGe bpw (c32 b 9)) (bin64 b B64CmpNe ri16 (c64 b 0)) in
      let is_poly_unp = bin b BAnd (bin64 b B64CmpNe q_u32 (c64 b 0)) (bin64 b B64CmpUGt n_tokens (c64 b 2)) in
      if_else b (bin b BAnd is_raw16 (bin64 b B64CmpULe (bin64 b B64Add r (c64 b 4)) r4_lim))
        (fun () ->
          let lwh = lbl b and lwb = lbl b and lwe = lbl b in
          term b (TJmp lwh);
          bind b lwh;
          term b (TBr (bin64 b B64CmpULe (bin64 b B64Add r (c64 b 4)) r4_lim, lwb, lwe));
          bind b lwb;
          let rem_r = bin64 b B64And (bin64 b B64Sub r4_lim r) (c64 b (-4)) in
          let step_r = vreg b TI64 in
          if_else b (bin64 b B64CmpULt blk_n rem_r) (fun () -> mov b step_r blk_n) (fun () -> mov b step_r rem_r);
          let r_blk_end = bin64 b B64Add r step_r in
          let t_blk = vreg b TI64 in mov b t_blk (c64 b 0);
          let lth = lbl b and ltb = lbl b and lte = lbl b in
          term b (TJmp lth);
          bind b lth;
          term b (TBr (bin64 b B64CmpULt t_blk n_tokens, ltb, lte));
          bind b ltb;
          let t_nxt = bin64 b B64Add t_blk blk_m in
          let t_end = vreg b TI64 in
          if_else b (bin64 b B64CmpULt t_nxt n_tokens) (fun () -> mov b t_end t_nxt) (fun () -> mov b t_end n_tokens);
          for_u64 b r r_blk_end (c64 b 4) (fun rr ->
            let w_unp = ptr_add b ri16 (bin64 b B64Shl (bin64 b B64Mul (bin64 b B64Shr rr (c64 b 2)) nb) (c64 b 8)) in
            let t = vreg b TI64 in mov b t t_blk;
            let lt2h = lbl b and lt2b = lbl b and lt2e = lbl b in
            term b (TJmp lt2h);
            bind b lt2h;
            term b (TBr (bin64 b B64CmpULe (bin64 b B64Add t (c64 b 2)) t_end, lt2b, lt2e));
            bind b lt2b;
            let rs0 = load_rs t in
            let t1 = bin64 b B64Add t (c64 b 1) in
            let rs1 = load_rs t1 in
            ignore (call b TVoid "ptlf_gemm_tile4x2_raw_q8"
              [out_pair; w; rr; w_unp; sh_chunk; r_sT; r_sT_off;
               has_srms; rs0; bin b BSub rs0 (c32 b ptlf_bias16);
               rs1; bin b BSub rs1 (c32 b ptlf_bias16);
               ptr_add b x_buf (bin64 b B64Mul t stride); ptr_add b x_buf (bin64 b B64Mul t1 stride); nb; nb_pow2]);
            st b WI64 (ptr_idx2 b dst_p16 (bin64 b B64Add (bin64 b B64Mul t n_rows) rr)) 0 (ld b WI64 out_pair 0);
            st b WI64 (ptr_idx2 b dst_p16 (bin64 b B64Add (bin64 b B64Mul t1 n_rows) rr)) 0 (ld b WI64 out_pair1 0);
            mov b t (bin64 b B64Add t (c64 b 2));
            term b (TJmp lt2h);
            bind b lt2e;
            if_then b (bin64 b B64CmpULt t t_end) (fun () ->
              let rs0 = load_rs t in
              ignore (call b TVoid "ptlf_gemm_tile4x1_raw_q8"
                [out_pair; w; rr; w_unp; sh_chunk; r_sT; r_sT_off;
                 has_srms; rs0; bin b BSub rs0 (c32 b ptlf_bias16);
                 ptr_add b x_buf (bin64 b B64Mul t stride); nb; nb_pow2]);
              st b WI64 (ptr_idx2 b dst_p16 (bin64 b B64Add (bin64 b B64Mul t n_rows) rr)) 0 (ld b WI64 out_pair 0)));
          mov b t_blk t_nxt;
          term b (TJmp lth);
          bind b lte;
          mov b r r_blk_end;
          term b (TJmp lwh);
          bind b lwe)
        (fun () ->
          if_else b (bin b BAnd is_poly_unp (bin64 b B64CmpULe (bin64 b B64Add r (c64 b 4)) r4_lim))
            (fun () ->
              let elem_sh = vreg b TI64 in
              if_else b (bin b BCmpGe bpw (c32 b 9)) (fun () -> mov b elem_sh (c64 b 8)) (fun () -> mov b elem_sh (c64 b 7));
              let w_unp = call b TPtr "malloc" [bin64 b B64Shl nb elem_sh] in
              let wpb = i32_to_i64z b (call b TI32 "ptlf_ext_m_poly_words_per_blk" [bpw]) in
              let lph = lbl b and lpb = lbl b and lpe = lbl b in
              term b (TJmp lph);
              bind b lph;
              term b (TBr (bin64 b B64CmpULe (bin64 b B64Add r (c64 b 4)) r4_lim, lpb, lpe));
              bind b lpb;
              let qp = ptr_idx4 b q_u32 (bin64 b B64Mul (bin64 b B64Mul r nb) wpb) in
              if_else b (bin b BCmpGe bpw (c32 b 9))
                (fun () -> ignore (call b TVoid "ptlf_unpack_tile4_poly_m9_i16" [w_unp; qp; nb]))
                (fun () -> ignore (call b TVoid "ptlf_unpack_tile4_poly_i8" [w_unp; qp; nb; bpw]));
              let t = vreg b TI64 in mov b t (c64 b 0);
              let lt2h = lbl b and lt2b = lbl b and lt2e = lbl b in
              term b (TJmp lt2h);
              bind b lt2h;
              term b (TBr (bin64 b B64CmpULe (bin64 b B64Add t (c64 b 2)) n_tokens, lt2b, lt2e));
              bind b lt2b;
              let rs0 = load_rs t in
              let t1 = bin64 b B64Add t (c64 b 1) in
              let rs1 = load_rs t1 in
              ignore (call b TVoid "ptlf_gemm_tile4x2_raw_q8"
                [out_pair; w; r; w_unp; sh_chunk; r_sT; r_sT_off;
                 has_srms; rs0; bin b BSub rs0 (c32 b ptlf_bias16);
                 rs1; bin b BSub rs1 (c32 b ptlf_bias16);
                 ptr_add b x_buf (bin64 b B64Mul t stride); ptr_add b x_buf (bin64 b B64Mul t1 stride); nb; nb_pow2]);
              st b WI64 (ptr_idx2 b dst_p16 (bin64 b B64Add (bin64 b B64Mul t n_rows) r)) 0 (ld b WI64 out_pair 0);
              st b WI64 (ptr_idx2 b dst_p16 (bin64 b B64Add (bin64 b B64Mul t1 n_rows) r)) 0 (ld b WI64 out_pair1 0);
              mov b t (bin64 b B64Add t (c64 b 2));
              term b (TJmp lt2h);
              bind b lt2e;
              if_then b (bin64 b B64CmpULt t n_tokens) (fun () ->
                let rs0 = load_rs t in
                ignore (call b TVoid "ptlf_gemm_tile4x1_raw_q8"
                  [out_pair; w; r; w_unp; sh_chunk; r_sT; r_sT_off;
                   has_srms; rs0; bin b BSub rs0 (c32 b ptlf_bias16);
                   ptr_add b x_buf (bin64 b B64Mul t stride); nb; nb_pow2]);
                st b WI64 (ptr_idx2 b dst_p16 (bin64 b B64Add (bin64 b B64Mul t n_rows) r)) 0 (ld b WI64 out_pair 0));
              mov b r (bin64 b B64Add r (c64 b 4));
              term b (TJmp lph);
              bind b lpe;
              ignore (call b TVoid "free" [w_unp]))
            (fun () ->
              let lwh = lbl b and lwb = lbl b and lwe = lbl b in
              term b (TJmp lwh);
              bind b lwh;
              term b (TBr (bin64 b B64CmpULe (bin64 b B64Add r (c64 b 4)) r4_lim, lwb, lwe));
              bind b lwb;
              let rem_r = bin64 b B64And (bin64 b B64Sub r4_lim r) (c64 b (-4)) in
              let step_r = vreg b TI64 in
              if_else b (bin64 b B64CmpULt blk_n rem_r) (fun () -> mov b step_r blk_n) (fun () -> mov b step_r rem_r);
              let r_blk_end = bin64 b B64Add r step_r in
              let t_blk = vreg b TI64 in mov b t_blk (c64 b 0);
              let lth = lbl b and ltb = lbl b and lte = lbl b in
              term b (TJmp lth);
              bind b lth;
              term b (TBr (bin64 b B64CmpULt t_blk n_tokens, ltb, lte));
              bind b ltb;
              let t_nxt = bin64 b B64Add t_blk blk_m in
              let t_end = vreg b TI64 in
              if_else b (bin64 b B64CmpULt t_nxt n_tokens) (fun () -> mov b t_end t_nxt) (fun () -> mov b t_end n_tokens);
              let ri8_base = ld b WI64 w off_raw_i8 in
              let sw16_base = ld b WI64 w off_swar2_i16 in
              let sw32_base = ld b WI64 w off_swar2_i32 in
              let use_tile4x6 = bin b BAnd (bin b BCmpNe r_sT (c32 b 0))
                                  (bin b BAnd (bin64 b B64CmpNe ri8_base (c64 b 0))
                                    (bin b BAnd (bin64 b B64CmpEq sw16_base (c64 b 0))
                                      (bin64 b B64CmpEq sw32_base (c64 b 0)))) in
              let out24 = alloca b 48 in
              for_u64 b r r_blk_end (c64 b 4) (fun rr ->
                let t = vreg b TI64 in mov b t t_blk;
                if_then b use_tile4x6 (fun () ->
                  let lt6h = lbl b and lt6b = lbl b and lt6e = lbl b in
                  term b (TJmp lt6h);
                  bind b lt6h;
                  term b (TBr (bin64 b B64CmpULe (bin64 b B64Add t (c64 b 6)) t_end, lt6b, lt6e));
                  bind b lt6b;
                  ignore (call b TVoid "ptlf_gemm_tile4x6_q8"
                    [out24; w; rr; sh_chunk; r_sT_off; s_rms; x_buf; stride; t; nb; nb_pow2]);
                  for_u64 b (c64 b 0) (c64 b 6) (c64 b 1) (fun ti ->
                    let tm = bin64 b B64Add t ti in
                    let dst_m = ptr_idx2 b dst_p16 (bin64 b B64Add (bin64 b B64Mul tm n_rows) rr) in
                    st b WI64 dst_m 0 (ld b WI64 (ptr_add b out24 (bin64 b B64Shl ti (c64 b 3))) 0));
                  mov b t (bin64 b B64Add t (c64 b 6));
                  term b (TJmp lt6h);
                  bind b lt6e);
                let lt2h = lbl b and lt2b = lbl b and lt2e = lbl b in
                term b (TJmp lt2h);
                bind b lt2h;
                term b (TBr (bin64 b B64CmpULe (bin64 b B64Add t (c64 b 2)) t_end, lt2b, lt2e));
                bind b lt2b;
                let rs0 = load_rs t in
                let t1 = bin64 b B64Add t (c64 b 1) in
                let rs1 = load_rs t1 in
                ignore (call b TVoid "ptlf_gemm_tile4x2_q8"
                  [out_pair; w; rr; sh_chunk; r_sT; r_sT_off;
                   has_srms; rs0; bin b BSub rs0 (c32 b ptlf_bias16);
                   rs1; bin b BSub rs1 (c32 b ptlf_bias16);
                   ptr_add b x_buf (bin64 b B64Mul t stride); ptr_add b x_buf (bin64 b B64Mul t1 stride); nb; nb_pow2]);
                st b WI64 (ptr_idx2 b dst_p16 (bin64 b B64Add (bin64 b B64Mul t n_rows) rr)) 0 (ld b WI64 out_pair 0);
                st b WI64 (ptr_idx2 b dst_p16 (bin64 b B64Add (bin64 b B64Mul t1 n_rows) rr)) 0 (ld b WI64 out_pair1 0);
                mov b t (bin64 b B64Add t (c64 b 2));
                term b (TJmp lt2h);
                bind b lt2e;
                if_then b (bin64 b B64CmpULt t t_end) (fun () ->
                  let rs0 = load_rs t in
                  ignore (call b TVoid "ptlf_gemm_tile4x1_q8"
                    [out_pair; w; rr; sh_chunk; r_sT; r_sT_off;
                     has_srms; rs0; bin b BSub rs0 (c32 b ptlf_bias16);
                     ptr_add b x_buf (bin64 b B64Mul t stride); nb; nb_pow2]);
                  st b WI64 (ptr_idx2 b dst_p16 (bin64 b B64Add (bin64 b B64Mul t n_rows) rr)) 0 (ld b WI64 out_pair 0)));
              mov b t_blk t_nxt;
              term b (TJmp lth);
              bind b lte;
              mov b r r_blk_end;
              term b (TJmp lwh);
              bind b lwe));
      (* Tail rows *)
      for_u64 b r r1 (c64 b 1) (fun rr ->
        for_u64 b (c64 b 0) n_tokens (c64 b 1) (fun t ->
          let rs0 = load_rs t in
          let v = call b TI32 "ptlf_gemm_row1_q8"
            [w; rr; sh_chunk; r_sT; r_sT_off; has_srms; rs0; bin b BSub rs0 (c32 b ptlf_bias16);
             ptr_add b x_buf (bin64 b B64Mul t stride); nb; nb_pow2] in
          st b WI16 (ptr_idx2 b dst_p16 (bin64 b B64Add (bin64 b B64Mul t n_rows) rr)) 0 v));
      term b TRetVoid | _ -> assert false);

  (* 7b. ptlf_gemm_raw_buf_core *)
  def_fn "ptlf_gemm_raw_buf_core"
    [("dst_p16", TPtr); ("W", TPtr); ("x_buf", TPtr); ("stride", TI64);
     ("s_rms", TPtr); ("n_tokens", TI64); ("ith", TI32); ("nth", TI32)] TVoid
    (fun b -> function [dst_p16; w; x_buf; stride; s_rms; n_tokens; ith; nth] ->
      let n_rows = ld b WI64 w off_n_rows in
      let bpw = ld b WI32 w off_bpw in
      let amx_b = ld b WI64 w off_amx_b in
      let m2_bp = ld b WI64 w off_m2_bp in
      let use_m2 = bin b BAnd (bin b BCmpEq bpw (c32 b 2))
                     (bin b BAnd (bin64 b B64CmpNe m2_bp (c64 b 0)) (bin64 b B64CmpULt n_tokens (c64 b 16))) in
      let has_amx_hw = bin b BAnd (bin b BCmpEq (call b TI32 "ptlf_mc_isa_active_id" []) (c32 b 4)) (bin64 b B64CmpUGe n_tokens (c64 b 16)) in
      let use_amx = bin b BAnd (bin b BCmpEq use_m2 (c32 b 0))
                      (bin b BAnd has_amx_hw (bin64 b B64CmpNe amx_b (c64 b 0))) in
      let r0_p = alloca b 8 and r1_p = alloca b 8 in
      st b WI64 r0_p 0 (c64 b 0); st b WI64 r1_p 0 (c64 b 0);
      if_else b use_amx
        (fun () -> ignore (call b TVoid "ptlf_thread_row_bounds_16" [n_rows; ith; nth; r0_p; r1_p]))
        (fun () -> ignore (call b TVoid "ptlf_thread_row_bounds_4" [n_rows; ith; nth; r0_p; r1_p]));
      ignore (call b TVoid "ptlf_gemm_raw_buf_range" [dst_p16; w; x_buf; stride; s_rms; n_tokens; ld b WI64 r0_p 0; ld b WI64 r1_p 0]);
      term b TRetVoid | _ -> assert false);

  (* 8. ptlf_ffn_glu_fused_core *)
  def_fn "ptlf_ffn_glu_fused_core"
    [("dst_p16", TPtr); ("Wg", TPtr); ("Wu", TPtr); ("use_geglu", TI32);
     ("x_buf", TPtr); ("stride", TI64); ("s_rms", TPtr);
     ("n_tokens", TI64); ("ith", TI32); ("nth", TI32)] TVoid
    (fun b -> function [dst_p16; wg; wu; use_geglu; x_buf; stride; s_rms; n_tokens; ith; nth] ->
      let n_rows = ld b WI64 wg off_n_rows in
      let nb = ld b WI64 wg off_n_blocks_per_row in
      let nb_pow2_raw = ld b WI64 wg off_nb_pow2 in
      let nb_pow2 = vreg b TI64 in
      if_else b (bin64 b B64CmpNe nb_pow2_raw (c64 b 0))
        (fun () -> mov b nb_pow2 nb_pow2_raw)
        (fun () -> mov b nb_pow2 (call b TI64 "ptlf_nb_pow2" [nb; c64 b 0]));
      let bpw_g = ld b WI32 wg off_bpw in
      let bpw_u = ld b WI32 wu off_bpw in
      let sh_g = call b TI32 "ptlf_ext_m_q8_chunk_shift" [bpw_g; i64_to_i32 b nb] in
      let sh_u = call b TI32 "ptlf_ext_m_q8_chunk_shift" [bpw_u; i64_to_i32 b nb] in
      let r_sTg = p16_code_r_inline b (ld b WU16 wg off_s_T) in
      let r_sTu = p16_code_r_inline b (ld b WU16 wu off_s_T) in
      let off_sTg = bin b BSub r_sTg (c32 b ptlf_bias16) in
      let off_sTu = bin b BSub r_sTu (c32 b ptlf_bias16) in
      let has_srms = bin64 b B64CmpNe s_rms (c64 b 0) in
      let r0_p = alloca b 8 and r1_p = alloca b 8 in
      st b WI64 r0_p 0 (c64 b 0); st b WI64 r1_p 0 (c64 b 0);
      let amx_g = ld b WI64 wg off_amx_b and amx_u = ld b WI64 wu off_amx_b in
      let m2_g = ld b WI64 wg off_m2_bp and m2_u = ld b WI64 wu off_m2_bp in
      let use_m2 = bin b BAnd (bin b BCmpEq bpw_g (c32 b 2))
                     (bin b BAnd (bin b BCmpEq bpw_u (c32 b 2))
                       (bin b BAnd (bin64 b B64CmpNe m2_g (c64 b 0))
                         (bin b BAnd (bin64 b B64CmpNe m2_u (c64 b 0)) (bin64 b B64CmpULt n_tokens (c64 b 16))))) in
      let has_amx_hw = bin b BAnd (bin b BCmpEq (call b TI32 "ptlf_mc_isa_active_id" []) (c32 b 4)) (bin64 b B64CmpUGe n_tokens (c64 b 16)) in
      let both_amx = bin b BAnd (bin b BCmpEq use_m2 (c32 b 0))
                       (bin b BAnd has_amx_hw
                         (bin b BAnd (bin64 b B64CmpNe amx_g (c64 b 0)) (bin64 b B64CmpNe amx_u (c64 b 0)))) in
      if_else b both_amx
        (fun () -> ignore (call b TVoid "ptlf_thread_row_bounds_16" [n_rows; ith; nth; r0_p; r1_p]))
        (fun () -> ignore (call b TVoid "ptlf_thread_row_bounds_4" [n_rows; ith; nth; r0_p; r1_p]));
      let r = vreg b TI64 in mov b r (ld b WI64 r0_p 0);
      let r1 = ld b WI64 r1_p 0 in
      let nr4_g = ld b WI64 wg off_n_rows4 and nr4_u = ld b WI64 wu off_n_rows4 in
      let r4_lim = vreg b TI64 in mov b r4_lim r1;
      if_then b (bin64 b B64CmpULt nr4_g r4_lim) (fun () -> mov b r4_lim nr4_g);
      if_then b (bin64 b B64CmpULt nr4_u r4_lim) (fun () -> mov b r4_lim nr4_u);
      let load_rs t =
        let rs = vreg b TI32 in
        if_else b has_srms
          (fun () -> mov b rs (p16_code_r_inline b (ld b WU16 (ptr_idx2 b s_rms t) 0)))
          (fun () -> mov b rs (c32 b ptlf_one16));
        rs
      in
      (* AMX/VNNI 16x16 + 16x1 fast path *)
      if_then b (bin b BAnd both_amx (bin64 b B64CmpEq (bin64 b B64And r (c64 b 15)) (c64 b 0))) (fun () ->
        let nr16_g = ld b WI64 wg off_n_rows16 and nr16_u = ld b WI64 wu off_n_rows16 in
        let r_amx_raw = vreg b TI64 in mov b r_amx_raw r1;
        if_then b (bin64 b B64CmpULt nr16_g r_amx_raw) (fun () -> mov b r_amx_raw nr16_g);
        if_then b (bin64 b B64CmpULt nr16_u r_amx_raw) (fun () -> mov b r_amx_raw nr16_u);
        let r_amx_end = bin64 b B64And r_amx_raw (c64 b (-16)) in
        if_then b (bin64 b B64CmpULe (bin64 b B64Add r (c64 b 16)) r_amx_end) (fun () ->
          let sh_tot_g = bin b BAdd sh_g (c32 b 3) and sh_tot_u = bin b BAdd sh_u (c32 b 3) in
          let rrb_g = ld b WI64 wg off_row_r_bias and rrb_u = ld b WI64 wu off_row_r_bias in
          let has_cg = bin64 b B64CmpNe (ld b WI64 wg off_corr_i8) (c64 b 0) in
          let has_cu = bin64 b B64CmpNe (ld b WI64 wu off_corr_i8) (c64 b 0) in
          let t_amx_end = vreg b TI64 in mov b t_amx_end (c64 b 0);
          if_then b (bin b BAnd (bin b BCmpNe (call b TI32 "ptlf_mc_has_amx_or_vnni" []) (c32 b 0)) (bin64 b B64CmpUGe n_tokens (c64 b 16))) (fun () ->
            mov b t_amx_end (bin64 b B64And n_tokens (c64 b (-16))));
          let ok_amx = vreg b TI32 in mov b ok_amx (c32 b 1);
          if_then b (bin64 b B64CmpUGt t_amx_end (c64 b 0)) (fun () ->
            let a_u8 = call b TPtr "malloc" [bin64 b B64Shl nb (c64 b 9)] in
            let a_rel16 = call b TPtr "malloc" [bin64 b B64Shl nb (c64 b 5)] in
            if_else b (bin b BAnd (bin64 b B64CmpNe a_u8 (c64 b 0)) (bin64 b B64CmpNe a_rel16 (c64 b 0)))
              (fun () ->
                ignore (call b TVoid "ptlf_amx_cfg_16x16" []);
                let t_nz = alloca b 32 and t_q256 = alloca b 64 and t_rsm = alloca b 64 in
                let hg = alloca b 1024 and hu = alloca b 1024 in
                let g16 = alloca b 32 and u16 = alloca b 32 in
                for_u64 b (c64 b 0) t_amx_end (c64 b 16) (fun t ->
                  ignore (call b TVoid "ptlf_amx_pack_act16" [a_u8; a_rel16; t_nz; t_q256; t_rsm; x_buf; stride; s_rms; has_srms; nb; t]);
                  for_u64 b r r_amx_end (c64 b 16) (fun rr ->
                    let pnb = bin64 b B64Mul (bin64 b B64Shr rr (c64 b 4)) nb in
                    ignore (call b TVoid "ptlf_isa_amx_gemm_16x16_cfgd"
                      [hg; a_u8; a_rel16; ptr_add b amx_g (bin64 b B64Shl pnb (c64 b 9));
                       ptr_add b (ld b WI64 wg off_amx_wsum128) (bin64 b B64Shl pnb (c64 b 6));
                       ptr_add b (ld b WI64 wg off_amx_wrel) (bin64 b B64Shl pnb (c64 b 5)); nb; sh_g]);
                    ignore (call b TVoid "ptlf_isa_amx_gemm_16x16_cfgd"
                      [hu; a_u8; a_rel16; ptr_add b amx_u (bin64 b B64Shl pnb (c64 b 9));
                       ptr_add b (ld b WI64 wu off_amx_wsum128) (bin64 b B64Shl pnb (c64 b 6));
                       ptr_add b (ld b WI64 wu off_amx_wrel) (bin64 b B64Shl pnb (c64 b 5)); nb; sh_u]);
                    for_u64 b (c64 b 0) (c64 b 16) (c64 b 1) (fun m ->
                      let tm = bin64 b B64Add t m in
                      let dst_m = ptr_idx2 b dst_p16 (bin64 b B64Add (bin64 b B64Mul tm n_rows) rr) in
                      if_else b (bin b BCmpNe (ld b WU16 (ptr_idx2 b t_nz m) 0) (c32 b 0))
                        (fun () ->
                          let base_m = ptr_add b x_buf (bin64 b B64Mul tm stride) in
                          let rsm_off = ld b WI32 (ptr_idx4 b t_rsm m) 0 in
                          let q256 = ld b WI32 (ptr_idx4 b t_q256 m) 0 in
                          let bg = bin b BAdd q256 (bin b BAdd off_sTg rsm_off) in
                          let bu = bin b BAdd q256 (bin b BAdd off_sTu rsm_off) in
                          let hxi = m8_tok_hxi16 b base_m nb and hxs = m8_tok_hxscales b base_m nb nb_pow2 in
                          let hgr = ptr_add b hg (bin64 b B64Shl m (c64 b 6)) in
                          let hur = ptr_add b hu (bin64 b B64Shl m (c64 b 6)) in
                          for_u64 b (c64 b 0) (c64 b 16) (c64 b 1) (fun n ->
                            let r_row = bin64 b B64Add rr n in
                            let gv = vreg b TI32 in mov b gv (c32 b 0);
                            if_then b (bin b BCmpNe r_sTg (c32 b 0)) (fun () ->
                              mov b gv (call b TI32 "ptlf_m_q8_encode_hsum" [ld b WI32 (ptr_idx4 b hgr n) 0; bin b BAdd (ld b WI32 (ptr_idx4 b rrb_g r_row) 0) bg; sh_tot_g]);
                              if_then b has_cg (fun () -> mov b gv (call b TI32 "p16_add" [gv; call b TI32 "ptlf_corr_row_p16" [wg; r_row; off_sTg; rsm_off; hxi; hxs]])));
                            let uv = vreg b TI32 in mov b uv (c32 b 0);
                            if_then b (bin b BCmpNe r_sTu (c32 b 0)) (fun () ->
                              mov b uv (call b TI32 "ptlf_m_q8_encode_hsum" [ld b WI32 (ptr_idx4 b hur n) 0; bin b BAdd (ld b WI32 (ptr_idx4 b rrb_u r_row) 0) bu; sh_tot_u]);
                              if_then b has_cu (fun () -> mov b uv (call b TI32 "p16_add" [uv; call b TI32 "ptlf_corr_row_p16" [wu; r_row; off_sTu; rsm_off; hxi; hxs]])));
                            st b WI16 (ptr_idx2 b g16 n) 0 gv;
                            st b WI16 (ptr_idx2 b u16 n) 0 uv);
                          if_else b (bin b BCmpNe use_geglu (c32 b 0))
                            (fun () ->
                              for_u64 b (c64 b 0) (c64 b 16) (c64 b 1) (fun n ->
                                st b WI16 (ptr_idx2 b dst_m n) 0 (call b TI32 "p16_geglu" [ld b WU16 (ptr_idx2 b g16 n) 0; ld b WU16 (ptr_idx2 b u16 n) 0])))
                            (fun () ->
                              callv b "ptlf_p16_swiglu_vec" [dst_m; g16; u16; c64 b 16]))
                        (fun () ->
                          let zv = emit_glu_act b use_geglu (c32 b 0) (c32 b 0) in
                          for_u64 b (c64 b 0) (c64 b 16) (c64 b 1) (fun n -> st b WI16 (ptr_idx2 b dst_m n) 0 zv)))));
                ignore (call b TVoid "ptlf_mc_amx_tilerelease" []))
              (fun () -> mov b ok_amx (c32 b 0));
            ignore (call b TVoid "free" [a_rel16]);
            ignore (call b TVoid "free" [a_u8]));
          if_then b (bin b BAnd (bin b BCmpNe ok_amx (c32 b 0)) (bin64 b B64CmpULt t_amx_end n_tokens)) (fun () ->
            let a1_u8_stk = alloca b 8192 and a1_rel_stk = alloca b 512 in
            let a1_u8 = vreg b TPtr and a1_rel = vreg b TPtr in
            let use_a1_heap = bin64 b B64CmpUGt nb (c64 b 256) in
            if_else b use_a1_heap
              (fun () ->
                mov b a1_u8  (call b TPtr "malloc" [bin64 b B64Shl nb (c64 b 5)]);
                mov b a1_rel (call b TPtr "malloc" [bin64 b B64Shl nb (c64 b 1)]))
              (fun () -> mov b a1_u8 a1_u8_stk; mov b a1_rel a1_rel_stk);
            if_else b (bin b BAnd (bin64 b B64CmpNe a1_u8 (c64 b 0)) (bin64 b B64CmpNe a1_rel (c64 b 0)))
              (fun () ->
                let nz_p = alloca b 4 and q256_p = alloca b 4 and rsm_p = alloca b 4 in
                let hg = alloca b 64 and hu = alloca b 64 in
                let g16 = alloca b 32 and u16 = alloca b 32 in
                for_u64 b t_amx_end n_tokens (c64 b 1) (fun tt ->
                  ignore (call b TVoid "ptlf_amx_pack_act1" [a1_u8; a1_rel; nz_p; q256_p; rsm_p; x_buf; stride; s_rms; has_srms; nb; tt]);
                  if_else b (bin b BCmpNe (ld b WU16 nz_p 0) (c32 b 0))
                    (fun () ->
                      let base_m = ptr_add b x_buf (bin64 b B64Mul tt stride) in
                      let q256 = ld b WI32 q256_p 0 and rsm_off = ld b WI32 rsm_p 0 in
                      let bg = bin b BAdd q256 (bin b BAdd off_sTg rsm_off) in
                      let bu = bin b BAdd q256 (bin b BAdd off_sTu rsm_off) in
                      let hxi = m8_tok_hxi16 b base_m nb and hxs = m8_tok_hxscales b base_m nb nb_pow2 in
                      for_u64 b r r_amx_end (c64 b 16) (fun rr ->
                        let pnb = bin64 b B64Mul (bin64 b B64Shr rr (c64 b 4)) nb in
                        ignore (call b TVoid "ptlf_isa_amx_gemv_16x1_fallback"
                          [hg; a1_u8; a1_rel; ptr_add b amx_g (bin64 b B64Shl pnb (c64 b 9));
                           ptr_add b (ld b WI64 wg off_amx_wsum128) (bin64 b B64Shl pnb (c64 b 6));
                           ptr_add b (ld b WI64 wg off_amx_wrel) (bin64 b B64Shl pnb (c64 b 5)); nb; sh_g]);
                        ignore (call b TVoid "ptlf_isa_amx_gemv_16x1_fallback"
                          [hu; a1_u8; a1_rel; ptr_add b amx_u (bin64 b B64Shl pnb (c64 b 9));
                           ptr_add b (ld b WI64 wu off_amx_wsum128) (bin64 b B64Shl pnb (c64 b 6));
                           ptr_add b (ld b WI64 wu off_amx_wrel) (bin64 b B64Shl pnb (c64 b 5)); nb; sh_u]);
                        let dst_m = ptr_idx2 b dst_p16 (bin64 b B64Add (bin64 b B64Mul tt n_rows) rr) in
                        for_u64 b (c64 b 0) (c64 b 16) (c64 b 1) (fun n ->
                          let r_row = bin64 b B64Add rr n in
                          let gv = vreg b TI32 in mov b gv (c32 b 0);
                          if_then b (bin b BCmpNe r_sTg (c32 b 0)) (fun () ->
                            mov b gv (call b TI32 "ptlf_m_q8_encode_hsum" [ld b WI32 (ptr_idx4 b hg n) 0; bin b BAdd (ld b WI32 (ptr_idx4 b rrb_g r_row) 0) bg; sh_tot_g]);
                            if_then b has_cg (fun () -> mov b gv (call b TI32 "p16_add" [gv; call b TI32 "ptlf_corr_row_p16" [wg; r_row; off_sTg; rsm_off; hxi; hxs]])));
                          let uv = vreg b TI32 in mov b uv (c32 b 0);
                          if_then b (bin b BCmpNe r_sTu (c32 b 0)) (fun () ->
                            mov b uv (call b TI32 "ptlf_m_q8_encode_hsum" [ld b WI32 (ptr_idx4 b hu n) 0; bin b BAdd (ld b WI32 (ptr_idx4 b rrb_u r_row) 0) bu; sh_tot_u]);
                            if_then b has_cu (fun () -> mov b uv (call b TI32 "p16_add" [uv; call b TI32 "ptlf_corr_row_p16" [wu; r_row; off_sTu; rsm_off; hxi; hxs]])));
                          st b WI16 (ptr_idx2 b g16 n) 0 gv;
                          st b WI16 (ptr_idx2 b u16 n) 0 uv);
                        if_else b (bin b BCmpNe use_geglu (c32 b 0))
                          (fun () ->
                            for_u64 b (c64 b 0) (c64 b 16) (c64 b 1) (fun n ->
                              st b WI16 (ptr_idx2 b dst_m n) 0 (call b TI32 "p16_geglu" [ld b WU16 (ptr_idx2 b g16 n) 0; ld b WU16 (ptr_idx2 b u16 n) 0])))
                          (fun () ->
                            callv b "ptlf_p16_swiglu_vec" [dst_m; g16; u16; c64 b 16])))
                    (fun () ->
                      let zv = emit_glu_act b use_geglu (c32 b 0) (c32 b 0) in
                      let dst_m = ptr_idx2 b dst_p16 (bin64 b B64Add (bin64 b B64Mul tt n_rows) r) in
                      for_u64 b (c64 b 0) (bin64 b B64Sub r_amx_end r) (c64 b 1) (fun k -> st b WI16 (ptr_idx2 b dst_m k) 0 zv))))
              (fun () -> mov b ok_amx (c32 b 0));
            if_then b use_a1_heap (fun () ->
              ignore (call b TVoid "free" [a1_rel]);
              ignore (call b TVoid "free" [a1_u8])));
          if_then b (bin b BCmpNe ok_amx (c32 b 0)) (fun () -> mov b r r_amx_end)));
      (* 4-row tile4x6 / tile4x2 / tile4x1 path *)
      let raw_i8_only wm =
        bin b BAnd (bin64 b B64CmpNe (ld b WI64 wm off_raw_i8) (c64 b 0))
          (bin b BAnd (bin64 b B64CmpEq (ld b WI64 wm off_swar2_i16) (c64 b 0))
            (bin64 b B64CmpEq (ld b WI64 wm off_swar2_i32) (c64 b 0))) in
      let both_tile4x6 =
        bin b BAnd (bin b BAnd (bin b BCmpNe r_sTg (c32 b 0)) (bin b BCmpNe r_sTu (c32 b 0)))
          (bin b BAnd (raw_i8_only wg) (raw_i8_only wu)) in
      let g24 = alloca b 48 and u24 = alloca b 48 in
      let gp = alloca b 16 and up = alloca b 16 in
      let gp1 = ptr_add b gp (c64 b 8) and up1 = ptr_add b up (c64 b 8) in
      let l4h = lbl b and l4b = lbl b and l4e = lbl b in
      term b (TJmp l4h);
      bind b l4h;
      term b (TBr (bin64 b B64CmpULe (bin64 b B64Add r (c64 b 4)) r4_lim, l4b, l4e));
      bind b l4b;
      let t = vreg b TI64 in mov b t (c64 b 0);
      if_then b both_tile4x6 (fun () ->
        let lt6h = lbl b and lt6b = lbl b and lt6e = lbl b in
        term b (TJmp lt6h);
        bind b lt6h;
        term b (TBr (bin64 b B64CmpULe (bin64 b B64Add t (c64 b 6)) n_tokens, lt6b, lt6e));
        bind b lt6b;
        ignore (call b TVoid "ptlf_gemm_tile4x6_q8" [g24; wg; r; sh_g; off_sTg; s_rms; x_buf; stride; t; nb; nb_pow2]);
        ignore (call b TVoid "ptlf_gemm_tile4x6_q8" [u24; wu; r; sh_u; off_sTu; s_rms; x_buf; stride; t; nb; nb_pow2]);
        for_u64 b (c64 b 0) (c64 b 6) (c64 b 1) (fun ti ->
          let dm = ptr_idx2 b dst_p16 (bin64 b B64Add (bin64 b B64Mul (bin64 b B64Add t ti) n_rows) r) in
          let gm = ptr_add b g24 (bin64 b B64Shl ti (c64 b 3)) and um = ptr_add b u24 (bin64 b B64Shl ti (c64 b 3)) in
          for_u64 b (c64 b 0) (c64 b 4) (c64 b 1) (fun ri ->
            st b WI16 (ptr_idx2 b dm ri) 0 (emit_glu_act b use_geglu (ld b WU16 (ptr_idx2 b gm ri) 0) (ld b WU16 (ptr_idx2 b um ri) 0))));
        mov b t (bin64 b B64Add t (c64 b 6));
        term b (TJmp lt6h);
        bind b lt6e);
      let lt2h = lbl b and lt2b = lbl b and lt2e = lbl b in
      term b (TJmp lt2h);
      bind b lt2h;
      term b (TBr (bin64 b B64CmpULe (bin64 b B64Add t (c64 b 2)) n_tokens, lt2b, lt2e));
      bind b lt2b;
      let rs0 = load_rs t in
      let t1 = bin64 b B64Add t (c64 b 1) in
      let rs1 = load_rs t1 in
      let roff0 = bin b BSub rs0 (c32 b ptlf_bias16) and roff1 = bin b BSub rs1 (c32 b ptlf_bias16) in
      let b0 = ptr_add b x_buf (bin64 b B64Mul t stride) and b1 = ptr_add b x_buf (bin64 b B64Mul t1 stride) in
      ignore (call b TVoid "ptlf_gemm_tile4x2_q8" [gp; wg; r; sh_g; r_sTg; off_sTg; has_srms; rs0; roff0; rs1; roff1; b0; b1; nb; nb_pow2]);
      ignore (call b TVoid "ptlf_gemm_tile4x2_q8" [up; wu; r; sh_u; r_sTu; off_sTu; has_srms; rs0; roff0; rs1; roff1; b0; b1; nb; nb_pow2]);
      let d0 = ptr_idx2 b dst_p16 (bin64 b B64Add (bin64 b B64Mul t n_rows) r) in
      let d1 = ptr_idx2 b dst_p16 (bin64 b B64Add (bin64 b B64Mul t1 n_rows) r) in
      for_u64 b (c64 b 0) (c64 b 4) (c64 b 1) (fun ri ->
        st b WI16 (ptr_idx2 b d0 ri) 0 (emit_glu_act b use_geglu (ld b WU16 (ptr_idx2 b gp ri) 0) (ld b WU16 (ptr_idx2 b up ri) 0));
        st b WI16 (ptr_idx2 b d1 ri) 0 (emit_glu_act b use_geglu (ld b WU16 (ptr_idx2 b gp1 ri) 0) (ld b WU16 (ptr_idx2 b up1 ri) 0)));
      mov b t (bin64 b B64Add t (c64 b 2));
      term b (TJmp lt2h);
      bind b lt2e;
      if_then b (bin64 b B64CmpULt t n_tokens) (fun () ->
        let rs0 = load_rs t in
        let roff0 = bin b BSub rs0 (c32 b ptlf_bias16) in
        let b0 = ptr_add b x_buf (bin64 b B64Mul t stride) in
        ignore (call b TVoid "ptlf_gemm_tile4x1_q8" [gp; wg; r; sh_g; r_sTg; off_sTg; has_srms; rs0; roff0; b0; nb; nb_pow2]);
        ignore (call b TVoid "ptlf_gemm_tile4x1_q8" [up; wu; r; sh_u; r_sTu; off_sTu; has_srms; rs0; roff0; b0; nb; nb_pow2]);
        let d0 = ptr_idx2 b dst_p16 (bin64 b B64Add (bin64 b B64Mul t n_rows) r) in
        for_u64 b (c64 b 0) (c64 b 4) (c64 b 1) (fun ri ->
          st b WI16 (ptr_idx2 b d0 ri) 0 (emit_glu_act b use_geglu (ld b WU16 (ptr_idx2 b gp ri) 0) (ld b WU16 (ptr_idx2 b up ri) 0))));
      mov b r (bin64 b B64Add r (c64 b 4));
      term b (TJmp l4h);
      bind b l4e;
      (* Tail rows *)
      for_u64 b r r1 (c64 b 1) (fun rr ->
        for_u64 b (c64 b 0) n_tokens (c64 b 1) (fun t ->
          let rs0 = load_rs t in
          let roff0 = bin b BSub rs0 (c32 b ptlf_bias16) in
          let b0 = ptr_add b x_buf (bin64 b B64Mul t stride) in
          let gv = call b TI32 "ptlf_gemm_row1_q8" [wg; rr; sh_g; r_sTg; off_sTg; has_srms; rs0; roff0; b0; nb; nb_pow2] in
          let uv = call b TI32 "ptlf_gemm_row1_q8" [wu; rr; sh_u; r_sTu; off_sTu; has_srms; rs0; roff0; b0; nb; nb_pow2] in
          st b WI16 (ptr_idx2 b dst_p16 (bin64 b B64Add (bin64 b B64Mul t n_rows) rr)) 0 (emit_glu_act b use_geglu gv uv)));
      term b TRetVoid | _ -> assert false);

  (* 9. ptlf_res_add_m7_core *)
  def_fn "ptlf_res_add_m7_core"
    [("dst_buf", TPtr); ("x_buf", TPtr); ("delta_p16", TPtr);
     ("n_cols", TI64); ("nb", TI64); ("nb_pow2", TI64); ("stride", TI64);
     ("n_tokens", TI64); ("do_rot", TI32); ("need_hmodes", TI32);
     ("ith", TI32); ("nth", TI32)] TVoid
    (fun b -> function [dst_buf; x_buf; delta_p16; n_cols; nb; nb_pow2; stride; n_tokens; do_rot; need_hmodes; ith; nth] ->
      let nth64 = i32_to_i64z b nth in
      let ith64 = i32_to_i64z b ith in
      let t0 = bin64 b B64UDiv (bin64 b B64Mul n_tokens ith64) nth64 in
      let t1 = bin64 b B64UDiv (bin64 b B64Mul n_tokens (bin64 b B64Add ith64 (c64 b 1))) nth64 in
      let k_pow2_p = alloca b 4 in
      st b WI32 k_pow2_p 0 (c32 b 0);
      ignore (call b TI64 "ptlf_nb_pow2" [nb; k_pow2_p]);
      let k_pow2 = ld b WI32 k_pow2_p 0 in
      let dq = alloca b 64 in
      let dsc_p = alloca b 4 in
      for_u64 b t0 t1 (c64 b 1) (fun t ->
        let db = ptr_add b dst_buf (bin64 b B64Mul t stride) in
        let xb = ptr_add b x_buf (bin64 b B64Mul t stride) in
        let dp = ptr_idx2 b delta_p16 (bin64 b B64Mul t n_cols) in
        let d_i8 = m8_tok_i8 b db nb in
        let d_rel = m8_tok_rel b db nb in
        let d_sc = m8_tok_scales b db nb in
        let x_sc = m8_tok_scales b xb nb in
        for_u64 b (c64 b 0) nb (c64 b 1) (fun bi ->
          let off = bin64 b B64Shl bi (c64 b 5) in
          let rem = bin64 b B64Sub n_cols off in
          let blen = vreg b TI64 in
          if_else b (bin64 b B64CmpULt rem (c64 b 32)) (fun () -> mov b blen rem) (fun () -> mov b blen (c64 b 32));
          if_else b (bin b BCmpNe do_rot (c32 b 0))
            (fun () -> ignore (call b TVoid "ptlf_rot32_to_m9_act_simd" [c64 b 0; dq; dsc_p; ptr_idx2 b dp off; blen]))
            (fun () -> ignore (call b TVoid "ptlf_already_rot32_to_m9_simd" [dq; dsc_p; ptr_idx2 b dp off]));
          let x_blk = ptr_add b xb (bin64 b B64Shl bi (c64 b 6)) in
          let d_blk = ptr_add b db (bin64 b B64Shl bi (c64 b 6)) in
          let x_s = ld b WU16 (ptr_idx2 b x_sc bi) 0 in
          let d_s = ld b WU16 dsc_p 0 in
          ignore (call b TVoid "ptlf_m9_block_add_simd" [d_blk; ptr_idx2 b d_sc bi; x_blk; x_s; dq; d_s]);
          ignore (call b TVoid "ptlf_m9_to_i8_block_simd" [ptr_add b d_i8 (bin64 b B64Shl bi (c64 b 5)); d_blk]));
        let tok_q_p = ptr_add b db (bin64 b B64Mul nb (c64 b 100)) in
        let tok_nz_p = ptr_add b tok_q_p (c64 b 2) in
        ignore (call b TVoid "ptlf_m9_compute_rel_scales_simd" [d_rel; tok_q_p; tok_nz_p; d_sc; nb]);
        if_then b (bin b BCmpNe need_hmodes (c32 b 0)) (fun () ->
          ignore (call b TVoid "ptlf_m9_pack_hmodes_from_m9_simd"
            [m8_tok_hxi16 b db nb; m8_tok_hxscales b db nb nb_pow2; db; d_sc; nb; nb_pow2; k_pow2])));
      term b TRetVoid | _ -> assert false);

  (* 10. Elementwise activation & vector kernels *)
  def_fn "ptlf_vec_swiglu_p16" [("dst", TPtr); ("gate", TPtr); ("up", TPtr); ("n", TI64)] TVoid
    (fun b -> function [dst; gate; up; n] ->
      callv b "ptlf_p16_swiglu_vec" [dst; gate; up; n];
      term b TRetVoid | _ -> assert false);

  def_fn "ptlf_vec_geglu_p16" [("dst", TPtr); ("gate", TPtr); ("up", TPtr); ("n", TI64)] TVoid
    (fun b -> function [dst; gate; up; n] ->
      for_u64 b (c64 b 0) n (c64 b 1) (fun i ->
        let v = call b TI32 "p16_geglu" [ld b WU16 (ptr_idx2 b gate i) 0; ld b WU16 (ptr_idx2 b up i) 0] in
        st b WI16 (ptr_idx2 b dst i) 0 v);
      term b TRetVoid | _ -> assert false);

  def_fn "ptlf_vec_reglu_p16" [("dst", TPtr); ("gate", TPtr); ("up", TPtr); ("n", TI64)] TVoid
    (fun b -> function [dst; gate; up; n] ->
      for_u64 b (c64 b 0) n (c64 b 1) (fun i ->
        let g = call b TI32 "p16_relu" [ld b WU16 (ptr_idx2 b gate i) 0] in
        let v = call b TI32 "p16_mul" [g; ld b WU16 (ptr_idx2 b up i) 0] in
        st b WI16 (ptr_idx2 b dst i) 0 v);
      term b TRetVoid | _ -> assert false);

  def_fn "ptlf_vec_silu_p16" [("dst", TPtr); ("x", TPtr); ("n", TI64)] TVoid
    (fun b -> function [dst; x; n] ->
      for_u64 b (c64 b 0) n (c64 b 1) (fun i ->
        st b WI16 (ptr_idx2 b dst i) 0 (call b TI32 "p16_silu" [ld b WU16 (ptr_idx2 b x i) 0]));
      term b TRetVoid | _ -> assert false);

  def_fn "ptlf_vec_gelu_p16" [("dst", TPtr); ("x", TPtr); ("n", TI64)] TVoid
    (fun b -> function [dst; x; n] ->
      for_u64 b (c64 b 0) n (c64 b 1) (fun i ->
        st b WI16 (ptr_idx2 b dst i) 0 (call b TI32 "p16_gelu_tanh" [ld b WU16 (ptr_idx2 b x i) 0]));
      term b TRetVoid | _ -> assert false);

  def_fn "ptlf_vec_tanh_p16" [("dst", TPtr); ("x", TPtr); ("n", TI64)] TVoid
    (fun b -> function [dst; x; n] ->
      for_u64 b (c64 b 0) n (c64 b 1) (fun i ->
        st b WI16 (ptr_idx2 b dst i) 0 (call b TI32 "p16_tanh" [ld b WU16 (ptr_idx2 b x i) 0]));
      term b TRetVoid | _ -> assert false);

  def_fn "ptlf_vec_softcap_p16" [("dst", TPtr); ("x", TPtr); ("cap", TI32); ("n", TI64)] TVoid
    (fun b -> function [dst; x; cap; n] ->
      for_u64 b (c64 b 0) n (c64 b 1) (fun i ->
        let q = call b TI32 "p16_div" [ld b WU16 (ptr_idx2 b x i) 0; cap] in
        let t = call b TI32 "p16_tanh" [q] in
        st b WI16 (ptr_idx2 b dst i) 0 (call b TI32 "p16_mul" [cap; t]));
      term b TRetVoid | _ -> assert false);

  def_fn "ptlf_vec_scale_p16" [("dst", TPtr); ("x", TPtr); ("scale", TI32); ("n", TI64)] TVoid
    (fun b -> function [dst; x; scale; n] ->
      for_u64 b (c64 b 0) n (c64 b 1) (fun i ->
        st b WI16 (ptr_idx2 b dst i) 0 (call b TI32 "p16_mul" [ld b WU16 (ptr_idx2 b x i) 0; scale]));
      term b TRetVoid | _ -> assert false);

  def_fn "ptlf_vec_add_one_p16" [("dst", TPtr); ("x", TPtr); ("n", TI64)] TVoid
    (fun b -> function [dst; x; n] ->
      for_u64 b (c64 b 0) n (c64 b 1) (fun i ->
        st b WI16 (ptr_idx2 b dst i) 0 (call b TI32 "p16_add" [ld b WU16 (ptr_idx2 b x i) 0; c32 b ptlf_one16]));
      term b TRetVoid | _ -> assert false);

  def_fn "ptlf_vec_mul_sigmoid_p16" [("dst", TPtr); ("a", TPtr); ("b_in", TPtr); ("n", TI64)] TVoid
    (fun b -> function [dst; a; b_in; n] ->
      for_u64 b (c64 b 0) n (c64 b 1) (fun i ->
        let s = call b TI32 "p16_sigmoid" [ld b WU16 (ptr_idx2 b b_in i) 0] in
        st b WI16 (ptr_idx2 b dst i) 0 (call b TI32 "p16_mul" [ld b WU16 (ptr_idx2 b a i) 0; s]));
      term b TRetVoid | _ -> assert false);

  def_fn "ptlf_vec_bias_add_rows_p16"
    [("dst", TPtr); ("x", TPtr); ("bias", TPtr); ("n_cols", TI64); ("i0", TI64); ("i1", TI64)] TVoid
    (fun b -> function [dst; x; bias; n_cols; i0; i1] ->
      for_u64 b i0 i1 (c64 b 1) (fun i ->
        let col = bin64 b B64URem i n_cols in
        let v = call b TI32 "p16_add" [ld b WU16 (ptr_idx2 b x i) 0; ld b WU16 (ptr_idx2 b bias col) 0] in
        st b WI16 (ptr_idx2 b dst i) 0 v);
      term b TRetVoid | _ -> assert false);

  def_fn "ptlf_vec_mul_row_p16"
    [("dst", TPtr); ("x", TPtr); ("vec", TPtr); ("n_cols", TI64); ("i0", TI64); ("i1", TI64)] TVoid
    (fun b -> function [dst; x; vec; n_cols; i0; i1] ->
      for_u64 b i0 i1 (c64 b 1) (fun i ->
        let col = bin64 b B64URem i n_cols in
        let v = call b TI32 "p16_mul" [ld b WU16 (ptr_idx2 b x i) 0; ld b WU16 (ptr_idx2 b vec col) 0] in
        st b WI16 (ptr_idx2 b dst i) 0 v);
      term b TRetVoid | _ -> assert false);
]
