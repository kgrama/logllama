(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* mc_graph_fused.ml -- MIR cores for the fused graph ops                *)
(*   ptlf_graph_ffn_glu_pack_fused_op (Gate + Up + GLU + m7 pack) and    *)
(*   ptlf_graph_gemm_res_add_m7_op (GEMM + rotated residual add).        *)
(*   Per 32-row block: 6-token raw_i8 tiles, then token pairs, then one  *)
(*   token. Each (token, row) value equals the tile4x2/tile4x1 value.    *)
(* ===================================================================== *)

open Mir
open Mc_lemmas
open Mc_simd_gemm
open Mc_simd_tiles
open Mc_loader
open Mc_ffn

let tok_i16 b base off = ptr_add b base (bin64 b B64Shl off (c64 b 1))
let tok_i8 b base nb off = ptr_add b (m8_tok_i8 b base nb) off
let tok_scale_p b base nb blk = ptr_idx2 b (m8_tok_scales b base nb) blk

(* r_sT <> 0, raw_i8 tiles present, no swar2 tiles: ptlf_gemm_tile4x6_q8 applies *)
let tile4x6_ok b w r_sT =
  bin b BAnd (bin b BCmpNe r_sT (c32 b 0))
    (bin b BAnd (bin64 b B64CmpNe (ld b WI64 w off_raw_i8) (c64 b 0))
      (bin b BAnd (bin64 b B64CmpEq (ld b WI64 w off_swar2_i16) (c64 b 0))
        (bin64 b B64CmpEq (ld b WI64 w off_swar2_i32) (c64 b 0))))

type gemm_w = {
  w : vreg; sh : vreg; r_sT : vreg; r_sT_off : vreg;
}

type gemm_x = {
  x_buf : vreg; stride : vreg; s_rms : vreg; has_srms : vreg; nb : vreg; nb_pow2 : vreg;
}

(* hbuf[ti * 32 + k + ri] := p16 of row off+k+ri for token t+ti, ti < g, k < len.
   g = 6 uses ptlf_gemm_tile4x6_q8; g = 2 / 1 use ptlf_gemm_tile4x2_q8 / tile4x1_q8. *)
let gemm_block_rows b (gw : gemm_w) (gx : gemm_x) ~g ~off ~len ~t ~hbuf ~tmp24 =
  let load_rs tt =
    let rs = vreg b TI32 in
    if_else b gx.has_srms
      (fun () -> mov b rs (p16_code_r_inline b (ld b WU16 (ptr_idx2 b gx.s_rms tt) 0)))
      (fun () -> mov b rs (c32 b ptlf_one16));
    rs
  in
  let base tt = ptr_add b gx.x_buf (bin64 b B64Mul tt gx.stride) in
  let rs = Array.init (if g = 6 then 0 else g) (fun ti -> load_rs (bin64 b B64Add t (c64 b ti))) in
  let roff = Array.map (fun r -> bin b BSub r (c32 b ptlf_bias16)) rs in
  for_u64 b (c64 b 0) len (c64 b 4) (fun k ->
    let row = bin64 b B64Add off k in
    (match g with
     | 6 -> callv b "ptlf_gemm_tile4x6_q8"
              [tmp24; gw.w; row; gw.sh; gw.r_sT_off; gx.s_rms; gx.x_buf; gx.stride; t; gx.nb; gx.nb_pow2]
     | 2 -> callv b "ptlf_gemm_tile4x2_q8"
              [tmp24; gw.w; row; gw.sh; gw.r_sT; gw.r_sT_off; gx.has_srms; rs.(0); roff.(0); rs.(1); roff.(1);
               base t; base (bin64 b B64Add t (c64 b 1)); gx.nb; gx.nb_pow2]
     | _ -> callv b "ptlf_gemm_tile4x1_q8"
              [tmp24; gw.w; row; gw.sh; gw.r_sT; gw.r_sT_off; gx.has_srms; rs.(0); roff.(0); base t; gx.nb; gx.nb_pow2]);
    let rem = bin64 b B64Sub len k in
    let nc = vreg b TI64 in
    if_else b (bin64 b B64CmpULt rem (c64 b 4)) (fun () -> mov b nc rem) (fun () -> mov b nc (c64 b 4));
    for ti = 0 to g - 1 do
      for_u64 b (c64 b 0) nc (c64 b 1) (fun ri ->
        st b WI16 (ptr_idx2 b hbuf (bin64 b B64Add (c64 b (ti * 32)) (bin64 b B64Add k ri))) 0
          (ld b WU16 (ptr_idx2 b tmp24 (bin64 b B64Add (c64 b (ti * 4)) ri)) 0))
    done)

(* while t + g <= t1 do body t; t += g *)
let token_groups b ~t ~t1 ~g body =
  let lh = lbl b and lb = lbl b and le = lbl b in
  term b (TJmp lh);
  bind b lh;
  term b (TBr (bin64 b B64CmpULe (bin64 b B64Add t (c64 b g)) t1, lb, le));
  bind b lb;
  body ();
  mov b t (bin64 b B64Add t (c64 b g));
  term b (TJmp lh);
  bind b le

let thread_tokens b n_tokens ith nth =
  let ith64 = i32_to_i64z b ith and nth64 = i32_to_i64z b nth in
  let t0 = bin64 b B64UDiv (bin64 b B64Mul n_tokens ith64) nth64 in
  let t1 = bin64 b B64UDiv (bin64 b B64Mul n_tokens (bin64 b B64Add ith64 (c64 b 1))) nth64 in
  (t0, t1)

let finish_tokens b ~dst ~out_stride ~t0 ~t1 ~nb_out ~nb_out_pow2 ~k_pow2 ~need_hmodes =
  for_u64 b t0 t1 (c64 b 1) (fun t ->
    let ob = ptr_add b dst (bin64 b B64Mul t out_stride) in
    let osc = m8_tok_scales b ob nb_out in
    let qp = ptr_add b ob (bin64 b B64Mul nb_out (c64 b 100)) in
    callv b "ptlf_m9_compute_rel_scales_simd" [m8_tok_rel b ob nb_out; qp; ptr_add b qp (c64 b 2); osc; nb_out];
    if_then b (bin b BAnd (bin b BCmpNe need_hmodes (c32 b 0)) (bin64 b B64CmpNe nb_out (c64 b 0))) (fun () ->
      callv b "ptlf_m9_pack_hmodes_from_m9_simd"
        [m8_tok_hxi16 b ob nb_out; m8_tok_hxscales b ob nb_out nb_out_pow2; ob; osc; nb_out; nb_out_pow2; k_pow2]))

let graph_fused_funcs () : func list = [
  (* ptlf_ffn_glu_pack_fused_core: body of ptlf_graph_ffn_glu_pack_fused_op *)
  def_fn "ptlf_ffn_glu_pack_fused_core"
    [("dst", TPtr); ("Wg", TPtr); ("Wu", TPtr); ("use_geglu", TI32); ("need_hmodes", TI32);
     ("x_buf", TPtr); ("in_stride", TI64); ("out_stride", TI64); ("s_rms", TPtr);
     ("n_tokens", TI64); ("ith", TI32); ("nth", TI32)] TVoid
    (fun b -> function [dst; wg; wu; use_geglu; need_hmodes; x_buf; in_stride; out_stride; s_rms; n_tokens; ith; nth] ->
      let n_ff = ld b WI64 wg off_n_rows in
      let nb_in = ld b WI64 wg off_n_blocks_per_row in
      let gx = { x_buf; stride = in_stride; s_rms; has_srms = bin64 b B64CmpNe s_rms (c64 b 0);
                 nb = nb_in; nb_pow2 = ld b WI64 wg off_nb_pow2 } in
      let mk w =
        let r_sT = p16_code_r_inline b (ld b WU16 w off_s_T) in
        { w; sh = call b TI32 "ptlf_ext_m_q8_chunk_shift" [ld b WI32 w off_bpw; i64_to_i32 b nb_in];
          r_sT; r_sT_off = bin b BSub r_sT (c32 b ptlf_bias16) } in
      let gg = mk wg and gu = mk wu in
      let nb_ff = bin64 b B64Shr (bin64 b B64Add n_ff (c64 b 31)) (c64 b 5) in
      let k_pow2_p = alloca b 4 in
      st b WI32 k_pow2_p 0 (c32 b 0);
      let nb_ff_pow2 = call b TI64 "ptlf_nb_pow2" [nb_ff; k_pow2_p] in
      let k_pow2 = ld b WI32 k_pow2_p 0 in
      let t0, t1 = thread_tokens b n_tokens ith nth in
      let use6 = bin b BAnd (tile4x6_ok b wg gg.r_sT) (tile4x6_ok b wu gu.r_sT) in
      let gbuf = alloca b 384 and ubuf = alloca b 384 and hbuf = alloca b 384 in
      let tmp_g = alloca b 48 and tmp_u = alloca b 48 in
      for_u64 b (c64 b 0) nb_ff (c64 b 1) (fun blk ->
        let off = bin64 b B64Shl blk (c64 b 5) in
        let t = vreg b TI64 in mov b t t0;
        let group g =
          gemm_block_rows b gg gx ~g ~off ~len:(c64 b 32) ~t ~hbuf:gbuf ~tmp24:tmp_g;
          gemm_block_rows b gu gx ~g ~off ~len:(c64 b 32) ~t ~hbuf:ubuf ~tmp24:tmp_u;
          for_u64 b (c64 b 0) (c64 b (g * 32)) (c64 b 1) (fun i ->
            st b WI16 (ptr_idx2 b hbuf i) 0
              (emit_glu_act b use_geglu (ld b WU16 (ptr_idx2 b gbuf i) 0) (ld b WU16 (ptr_idx2 b ubuf i) 0)));
          for ti = 0 to g - 1 do
            let ob = ptr_add b dst (bin64 b B64Mul (bin64 b B64Add t (c64 b ti)) out_stride) in
            callv b "ptlf_rot32_to_m9_act_simd"
              [c64 b 0; tok_i16 b ob off; tok_scale_p b ob nb_ff blk; ptr_add b hbuf (c64 b (ti * 64)); c64 b 32];
            callv b "ptlf_m9_to_i8_block_simd" [tok_i8 b ob nb_ff off; tok_i16 b ob off]
          done
        in
        if_then b use6 (fun () -> token_groups b ~t ~t1 ~g:6 (fun () -> group 6));
        token_groups b ~t ~t1 ~g:2 (fun () -> group 2);
        token_groups b ~t ~t1 ~g:1 (fun () -> group 1));
      finish_tokens b ~dst ~out_stride ~t0 ~t1 ~nb_out:nb_ff ~nb_out_pow2:nb_ff_pow2 ~k_pow2 ~need_hmodes;
      term b TRetVoid | _ -> assert false);

  (* ptlf_gemm_res_add_m7_core: body of ptlf_graph_gemm_res_add_m7_op *)
  def_fn "ptlf_gemm_res_add_m7_core"
    [("dst", TPtr); ("x_res", TPtr); ("x_in", TPtr); ("W", TPtr); ("do_rot", TI32); ("need_hmodes", TI32);
     ("in_stride", TI64); ("out_stride", TI64); ("n_tokens", TI64); ("ith", TI32); ("nth", TI32)] TVoid
    (fun b -> function [dst; x_res; x_in; w; do_rot; need_hmodes; in_stride; out_stride; n_tokens; ith; nth] ->
      let n_out = ld b WI64 w off_n_rows in
      let nb_in = ld b WI64 w off_n_blocks_per_row in
      let gx = { x_buf = x_in; stride = in_stride; s_rms = c64 b 0; has_srms = c32 b 0;
                 nb = nb_in; nb_pow2 = ld b WI64 w off_nb_pow2 } in
      let r_sT = p16_code_r_inline b (ld b WU16 w off_s_T) in
      let gw = { w; sh = call b TI32 "ptlf_ext_m_q8_chunk_shift" [ld b WI32 w off_bpw; i64_to_i32 b nb_in];
                 r_sT; r_sT_off = bin b BSub r_sT (c32 b ptlf_bias16) } in
      let nb_out = bin64 b B64Shr (bin64 b B64Add n_out (c64 b 31)) (c64 b 5) in
      let k_pow2_p = alloca b 4 in
      st b WI32 k_pow2_p 0 (c32 b 0);
      let nb_out_pow2 = call b TI64 "ptlf_nb_pow2" [nb_out; k_pow2_p] in
      let k_pow2 = ld b WI32 k_pow2_p 0 in
      let t0, t1 = thread_tokens b n_tokens ith nth in
      let use6 = tile4x6_ok b w r_sT in
      let dbuf = alloca b 384 and dq = alloca b 64 and dsc = alloca b 4 in
      let tmp = alloca b 48 in
      for_u64 b (c64 b 0) nb_out (c64 b 1) (fun blk ->
        let off = bin64 b B64Shl blk (c64 b 5) in
        let len = vreg b TI64 in
        let rem = bin64 b B64Sub n_out off in
        if_else b (bin64 b B64CmpULt rem (c64 b 32)) (fun () -> mov b len rem) (fun () -> mov b len (c64 b 32));
        let t = vreg b TI64 in mov b t t0;
        let group g =
          gemm_block_rows b gw gx ~g ~off ~len ~t ~hbuf:dbuf ~tmp24:tmp;
          for ti = 0 to g - 1 do
            let d = ptr_add b dbuf (c64 b (ti * 64)) in
            for_u64 b len (c64 b 32) (c64 b 1) (fun i -> st b WI16 (ptr_idx2 b d i) 0 (c32 b 0));
            st b WI16 dsc 0 (c32 b 0);
            if_else b (bin b BCmpNe do_rot (c32 b 0))
              (fun () -> callv b "ptlf_rot32_to_m9_act_simd" [c64 b 0; dq; dsc; d; len])
              (fun () -> callv b "ptlf_already_rot32_to_m9_simd" [dq; dsc; d]);
            let tt = bin64 b B64Add t (c64 b ti) in
            let ob = ptr_add b dst (bin64 b B64Mul tt out_stride) in
            let xr = ptr_add b x_res (bin64 b B64Mul tt out_stride) in
            callv b "ptlf_m9_block_add_simd"
              [tok_i16 b ob off; tok_scale_p b ob nb_out blk; tok_i16 b xr off;
               ld b WU16 (tok_scale_p b xr nb_out blk) 0; dq; ld b WU16 dsc 0];
            callv b "ptlf_m9_to_i8_block_simd" [tok_i8 b ob nb_out off; tok_i16 b ob off]
          done
        in
        if_then b use6 (fun () -> token_groups b ~t ~t1 ~g:6 (fun () -> group 6));
        token_groups b ~t ~t1 ~g:2 (fun () -> group 2);
        token_groups b ~t ~t1 ~g:1 (fun () -> group 1));
      finish_tokens b ~dst ~out_stride ~t0 ~t1 ~nb_out ~nb_out_pow2 ~k_pow2 ~need_hmodes;
      term b TRetVoid | _ -> assert false);
]
