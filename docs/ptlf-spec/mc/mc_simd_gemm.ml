(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* mc_simd_gemm.ml -- Direct MIR implementations of remaining ptlf_simd  *)
(*   kernels (p16 GEMM/GEMV, tile4 unpackers, q8 row1, m9 dot/rms/wsum,  *)
(*   and training helpers) -> raw ELF64 machine code (zero C).           *)
(* ===================================================================== *)

open Mir
open Mc_lemmas
open Mc_simd

let b256_load b p = let r = vreg b TB256 in ins b (IB256LoadU (r, p)); r
let b256_store b p v = ins b (IB256StoreU (p, v))

let load_b32_i32 b p =
  let v0 = b256_load b p in
  let v1 = b256_load b (ptr_add b p (c64 b 32)) in
  let v2 = b256_load b (ptr_add b p (c64 b 64)) in
  let v3 = b256_load b (ptr_add b p (c64 b 96)) in
  let r = vreg b (TStruct "b32_i32_t") in
  ins b (IStructMake (r, "b32_i32_t", [v0; v1; v2; v3]));
  r

let store_b32_i32 b p s =
  for k = 0 to 3 do
    let vk = vreg b TB256 in
    ins b (IStructGet (vk, s, "b32_i32_t", k));
    b256_store b (ptr_add b p (c64 b (k * 32))) vk
  done

let load_b32_i16 b p =
  let v0 = b256_load b p in
  let v1 = b256_load b (ptr_add b p (c64 b 32)) in
  let r = vreg b (TStruct "b32_i16_t") in
  ins b (IStructMake (r, "b32_i16_t", [v0; v1]));
  r

let store_b32_i16 b p s =
  let v0 = vreg b TB256 and v1 = vreg b TB256 in
  ins b (IStructGet (v0, s, "b32_i16_t", 0));
  ins b (IStructGet (v1, s, "b32_i16_t", 1));
  b256_store b p v0;
  b256_store b (ptr_add b p (c64 b 32)) v1

let load_b8_m9_tail b u =
  let tmp = alloca b 32 in
  st b WI32 tmp 0  (ld b WI32 u 32);
  st b WI32 tmp 4  (ld b WI32 u 36);
  st b WI32 tmp 8  (ld b WI32 u 40);
  st b WI32 tmp 12 (ld b WI32 u 36);
  for i = 4 to 7 do st b WI32 tmp (i * 4) (c32 b 0) done;
  b256_load b tmp

let load_b8_m5 b u =
  let tmp = alloca b 32 in
  for i = 0 to 6 do st b WI32 tmp (i * 4) (ld b WI32 u (i * 4)) done;
  st b WI32 tmp 28 (c32 b 0);
  b256_load b tmp

let load_b8_4u32 b u =
  let tmp = alloca b 32 in
  for i = 0 to 3 do st b WI32 tmp (i * 4) (ld b WI32 u (i * 4)) done;
  for i = 4 to 7 do st b WI32 tmp (i * 4) (c32 b 0) done;
  b256_load b tmp

let zero_mem b p n_bytes =
  for_u64 b (c64 b 0) n_bytes (c64 b 1) (fun i -> st b WU8 (ptr_add b p i) 0 (c32 b 0))

let simd_gemm_funcs () : func list = [
  (* 1. ptlf_p16_block32_to_i16 *)
  def_fn "ptlf_p16_block32_to_i16" [("dst32", TPtr); ("src", TPtr); ("len", TI64); ("out_q", TPtr)] TI32
    (fun b -> function [dst32; src; len; out_q] ->
      let ret = vreg b TI32 in mov b ret (c32 b 0);
      let r_max = call b TI32 "ptlf_p16_max_r_vec_simd" [src; len] in
      if_else b (bin b BCmpEq r_max (c32 b 0))
        (fun () ->
          st b WI32 out_q 0 (c32 b 0);
          zero_mem b dst32 (c64 b 64))
        (fun () ->
          let mant = call b TPtr "p16_mant_table" [] in
          let inv_q = call b TPtr "p16_inv_q_table" [] in
          let q_max_u = bin b BU32Shr r_max (c32 b 8) in
          st b WI32 out_q 0 (bin b BSub q_max_u (c32 b 64));
          for_u64 b (c64 b 0) len (c64 b 1) (fun i ->
            let c = ld b WU16 (ptr_idx2 b src i) 0 in
            let r = bin b BAnd c (c32 b 32767) in
            let out_v = vreg b TI32 in mov b out_v (c32 b 0);
            if_then b (bin b BCmpNe r (c32 b 0)) (fun () ->
              let d = bin b BSub q_max_u (bin b BU32Shr r (c32 b 8)) in
              if_then b (bin b BCmpLt d (c32 b 14)) (fun () ->
                let mk = ld b WI32 (ptr_idx4 b mant (i32_to_i64z b (bin b BAnd r (c32 b 255)))) 0 in
                let iq = ld b WI32 (ptr_idx4 b inv_q (i32_to_i64z b d)) 0 in
                let v = bin b BAsr (bin b BMul mk iq) (c32 b 10) in
                if_else b (bin b BAnd c (c32 b 32768))
                  (fun () -> mov b out_v (unop b UNeg v))
                  (fun () -> mov b out_v v)));
            st b WI16 (ptr_idx2 b dst32 i) 0 out_v);
          for_u64 b len (c64 b 32) (c64 b 1) (fun i ->
            st b WI16 (ptr_idx2 b dst32 i) 0 (c32 b 0));
          mov b ret (c32 b 1));
      term b (TRet ret) | _ -> assert false);

  (* 2. ptlf_dot32_i16_vec *)
  def_fn "ptlf_dot32_i16_vec" [("a", TPtr); ("b", TPtr)] TI32
    (fun b -> function [pa; pb] ->
      term b (TRet (call b TI32 "ptlf_ext_isa_dot32_i16_b32" [load_b32_i16 b pa; load_b32_i16 b pb]))
      | _ -> assert false);

  (* 3. ptlf_p16_gemm_blas *)
  def_fn "ptlf_p16_gemm_blas"
    [("dst", TPtr); ("W", TPtr); ("X", TPtr); ("n_rows", TI64); ("n_cols", TI64); ("n_tokens", TI64); ("r0", TI64); ("r1", TI64)] TVoid
    (fun b -> function [dst; w; x; n_rows; n_cols; n_tokens; r0; r1] ->
      let ok = bin b BAnd (bin64 b B64CmpULt r0 r1)
                 (bin b BAnd (bin64 b B64CmpNe n_tokens (c64 b 0)) (bin64 b B64CmpNe n_cols (c64 b 0))) in
      if_then b ok (fun () ->
        if_else b (bin64 b B64CmpEq n_tokens (c64 b 1))
          (fun () -> callv b "ptlf_p16_gemv" [dst; w; x; n_rows; n_cols; r0; r1])
          (fun () ->
            let nb = bin64 b B64Shr (bin64 b B64Add n_cols (c64 b 31)) (c64 b 5) in
            let nt_nb = bin64 b B64Mul n_tokens nb in
            let x_i16 = call b TPtr "malloc" [bin64 b B64Shl nt_nb (c64 b 6)] in
            let x_q   = call b TPtr "malloc" [bin64 b B64Shl nt_nb (c64 b 2)] in
            let x_nz  = call b TPtr "malloc" [nt_nb] in
            for_u64 b (c64 b 0) n_tokens (c64 b 1) (fun t ->
              let xt = ptr_idx2 b x (bin64 b B64Mul t n_cols) in
              for_u64 b (c64 b 0) nb (c64 b 1) (fun bi ->
                let off = bin64 b B64Shl bi (c64 b 5) in
                let rem = bin64 b B64Sub n_cols off in
                let len = vreg b TI64 in
                if_else b (bin64 b B64CmpULt rem (c64 b 32))
                  (fun () -> mov b len rem) (fun () -> mov b len (c64 b 32));
                let idx = bin64 b B64Add (bin64 b B64Mul bi n_tokens) t in
                let nz = call b TI32 "ptlf_p16_block32_to_i16"
                  [ptr_idx2 b x_i16 (bin64 b B64Shl idx (c64 b 5));
                   ptr_idx2 b xt off; len; ptr_idx4 b x_q idx] in
                st b WU8 (ptr_add b x_nz idx) 0 nz));
            let acc_bytes = bin64 b B64Shl n_tokens (c64 b 5) in (* 4 * n_tokens * 8 *)
            let acc = call b TPtr "malloc" [acc_bytes] in
            let w_i16 = alloca b 256 in (* 4 * 32 * 2 *)
            let w_q   = alloca b 16 in  (* 4 * 4 *)
            let w_nz  = alloca b 16 in  (* 4 * 4 *)
            let r = vreg b TI64 in mov b r r0;
            while_cond b
              (fun () -> bin64 b B64CmpULe (bin64 b B64Add r (c64 b 4)) r1)
              (fun () ->
                callv b "memset" [acc; c32 b 0; acc_bytes];
                for_u64 b (c64 b 0) nb (c64 b 1) (fun bi ->
                  let off = bin64 b B64Shl bi (c64 b 5) in
                  let rem = bin64 b B64Sub n_cols off in
                  let len = vreg b TI64 in
                  if_else b (bin64 b B64CmpULt rem (c64 b 32))
                    (fun () -> mov b len rem) (fun () -> mov b len (c64 b 32));
                  for ri = 0 to 3 do
                    let wr_off = bin64 b B64Add (bin64 b B64Mul (bin64 b B64Add r (c64 b ri)) n_cols) off in
                    let nz = call b TI32 "ptlf_p16_block32_to_i16"
                      [ptr_add b w_i16 (c64 b (ri * 64)); ptr_idx2 b w wr_off; len; ptr_add b w_q (c64 b (ri * 4))] in
                    st b WI32 w_nz (ri * 4) nz
                  done;
                  let b_nt = bin64 b B64Mul bi n_tokens in
                  let xb_i16 = ptr_idx2 b x_i16 (bin64 b B64Shl b_nt (c64 b 5)) in
                  let xb_q   = ptr_idx4 b x_q b_nt in
                  let xb_nz  = ptr_add b x_nz b_nt in
                  for_u64 b (c64 b 0) n_tokens (c64 b 1) (fun t ->
                    if_then b (bin b BCmpNe (ld b WU8 (ptr_add b xb_nz t) 0) (c32 b 0)) (fun () ->
                      let xt_i16 = ptr_idx2 b xb_i16 (bin64 b B64Shl t (c64 b 5)) in
                      let xt_q = ld b WI32 (ptr_idx4 b xb_q t) 0 in
                      for ri = 0 to 3 do
                        if_then b (bin b BCmpNe (ld b WI32 w_nz (ri * 4)) (c32 b 0)) (fun () ->
                          let dot = call b TI32 "ptlf_dot32_i16_vec" [ptr_add b w_i16 (c64 b (ri * 64)); xt_i16] in
                          let cs = bin b BAsr dot (c32 b 12) in
                          if_then b (bin b BCmpNe cs (c32 b 0)) (fun () ->
                            let a_idx = bin64 b B64Add (bin64 b B64Mul (c64 b ri) n_tokens) t in
                            let ap = ptr_add b acc (bin64 b B64Shl a_idx (c64 b 3)) in
                            callv b "ptlf_acc_merge" [ap; cs; bin b BAdd (ld b WI32 w_q (ri * 4)) xt_q]))
                      done)));
                for ri = 0 to 3 do
                  for_u64 b (c64 b 0) n_tokens (c64 b 1) (fun t ->
                    let a_idx = bin64 b B64Add (bin64 b B64Mul (c64 b ri) n_tokens) t in
                    let ap = ptr_add b acc (bin64 b B64Shl a_idx (c64 b 3)) in
                    let s = vreg b (TStruct "pair2") in
                    ins b (IStructMake (s, "pair2", [ld b WI32 ap 0; ld b WI32 ap 4]));
                    let out_idx = bin64 b B64Add (bin64 b B64Mul t n_rows) (bin64 b B64Add r (c64 b ri)) in
                    st b WU16 (ptr_idx2 b dst out_idx) 0 (call b TI32 "ptlf_acc_finish" [s]))
                done;
                mov b r (bin64 b B64Add r (c64 b 4)));
            while_cond b
              (fun () -> bin64 b B64CmpULt r r1)
              (fun () ->
                callv b "memset" [acc; c32 b 0; bin64 b B64Shl n_tokens (c64 b 3)];
                for_u64 b (c64 b 0) nb (c64 b 1) (fun bi ->
                  let off = bin64 b B64Shl bi (c64 b 5) in
                  let rem = bin64 b B64Sub n_cols off in
                  let len = vreg b TI64 in
                  if_else b (bin64 b B64CmpULt rem (c64 b 32))
                    (fun () -> mov b len rem) (fun () -> mov b len (c64 b 32));
                  let wr_off = bin64 b B64Add (bin64 b B64Mul r n_cols) off in
                  let nz = call b TI32 "ptlf_p16_block32_to_i16" [w_i16; ptr_idx2 b w wr_off; len; w_q] in
                  if_then b (bin b BCmpNe nz (c32 b 0)) (fun () ->
                    let b_nt = bin64 b B64Mul bi n_tokens in
                    let xb_i16 = ptr_idx2 b x_i16 (bin64 b B64Shl b_nt (c64 b 5)) in
                    let xb_q   = ptr_idx4 b x_q b_nt in
                    let xb_nz  = ptr_add b x_nz b_nt in
                    let wq0 = ld b WI32 w_q 0 in
                    for_u64 b (c64 b 0) n_tokens (c64 b 1) (fun t ->
                      if_then b (bin b BCmpNe (ld b WU8 (ptr_add b xb_nz t) 0) (c32 b 0)) (fun () ->
                        let dot = call b TI32 "ptlf_dot32_i16_vec" [w_i16; ptr_idx2 b xb_i16 (bin64 b B64Shl t (c64 b 5))] in
                        let cs = bin b BAsr dot (c32 b 12) in
                        if_then b (bin b BCmpNe cs (c32 b 0)) (fun () ->
                          let ap = ptr_add b acc (bin64 b B64Shl t (c64 b 3)) in
                          callv b "ptlf_acc_merge" [ap; cs; bin b BAdd wq0 (ld b WI32 (ptr_idx4 b xb_q t) 0)])))));
                for_u64 b (c64 b 0) n_tokens (c64 b 1) (fun t ->
                  let ap = ptr_add b acc (bin64 b B64Shl t (c64 b 3)) in
                  let s = vreg b (TStruct "pair2") in
                  ins b (IStructMake (s, "pair2", [ld b WI32 ap 0; ld b WI32 ap 4]));
                  let out_idx = bin64 b B64Add (bin64 b B64Mul t n_rows) r in
                  st b WU16 (ptr_idx2 b dst out_idx) 0 (call b TI32 "ptlf_acc_finish" [s]));
                mov b r (bin64 b B64Add r (c64 b 1)));
            callv b "free" [acc];
            callv b "free" [x_nz];
            callv b "free" [x_q];
            callv b "free" [x_i16]));
      term b TRetVoid | _ -> assert false);

  (* 4. ptlf_p16_gemm *)
  def_fn "ptlf_p16_gemm"
    [("dst", TPtr); ("W", TPtr); ("X", TPtr); ("n_rows", TI64); ("n_cols", TI64); ("n_tokens", TI64); ("r0", TI64); ("r1", TI64)] TVoid
    (fun b -> function args ->
      callv b "ptlf_p16_gemm_blas" args;
      term b TRetVoid);

  (* 7. ptlf_dot32_i16_i8_raw_simd *)
  def_fn "ptlf_dot32_i16_i8_raw_simd" [("x_i16", TPtr); ("w_i8", TPtr)] TI32
    (fun b -> function [xi16; wi8] ->
      term b (TRet (call b TI32 "ptlf_ext_isa_dot32_i16_i8_b32" [load_b32_i16 b xi16; b256_load b wi8]))
      | _ -> assert false);

  (* 8. ptlf_q8_row1_i16_simd *)
  def_fn "ptlf_q8_row1_i16_simd"
    [("wi16_base", TPtr); ("wrel_base", TPtr); ("blk_stride", TI64); ("xi16", TPtr); ("xrel", TPtr); ("nb", TI64); ("sh_chunk", TI32)] TI32
    (fun b -> function [wi16; wrel; stride; xi16; xrel; nb; sh_chunk] ->
      let tot = vreg b TB256 in mov b tot (call b TB256 "ptlf_isa_b8_set1" [c32 b 0]);
      for_u64 b (c64 b 0) nb (c64 b 2) (fun b0 ->
        let bend = vreg b TI64 in
        let b2 = bin64 b B64Add b0 (c64 b 2) in
        if_else b (bin64 b B64CmpULt b2 nb) (fun () -> mov b bend b2) (fun () -> mov b bend nb);
        let c = vreg b TB256 in mov b c (call b TB256 "ptlf_isa_b8_set1" [c32 b 0]);
        for_u64 b b0 bend (c64 b 1) (fun bi ->
          let bs = bin64 b B64Mul bi stride in
          let sc = call b TI32 "ptlf_ext_m_mulhrs_s16"
            [ld b WI16 (ptr_idx2 b wrel bs) 0; ld b WI16 (ptr_idx2 b xrel bi) 0] in
          let vx = load_b32_i16 b (ptr_idx2 b xi16 (bin64 b B64Shl bi (c64 b 5))) in
          let vw = load_b32_i16 b (ptr_idx2 b wi16 (bin64 b B64Shl bs (c64 b 5))) in
          mov b c (call b TB256 "ptlf_ext_isa_mac_m9_b8" [c; vx; vw; sc]));
        mov b tot (call b TB256 "ptlf_ext_isa_chunk_acc_b8" [tot; c; sh_chunk]));
      term b (TRet (call b TI32 "ptlf_ext_isa_hsum8_shr3_b8" [tot])) | _ -> assert false);

  (* 9. ptlf_q8_row1_i8_simd *)
  def_fn "ptlf_q8_row1_i8_simd"
    [("wi8_base", TPtr); ("wrel_base", TPtr); ("blk_stride", TI64); ("xi8", TPtr); ("xrel", TPtr); ("nb", TI64); ("sh_chunk", TI32)] TI32
    (fun b -> function [wi8; wrel; stride; xi8; xrel; nb; sh_chunk] ->
      let tot = vreg b TB256 in mov b tot (call b TB256 "ptlf_isa_b8_set1" [c32 b 0]);
      for_u64 b (c64 b 0) nb (c64 b 16) (fun b0 ->
        let bend = vreg b TI64 in
        let b16 = bin64 b B64Add b0 (c64 b 16) in
        if_else b (bin64 b B64CmpULt b16 nb) (fun () -> mov b bend b16) (fun () -> mov b bend nb);
        let c = vreg b TB256 in mov b c (call b TB256 "ptlf_isa_b8_set1" [c32 b 0]);
        for_u64 b b0 bend (c64 b 1) (fun bi ->
          let bs = bin64 b B64Mul bi stride in
          let sc = call b TI32 "ptlf_ext_m_mulhrs_s16"
            [ld b WI16 (ptr_idx2 b wrel bs) 0; ld b WI16 (ptr_idx2 b xrel bi) 0] in
          let vx = b256_load b (ptr_add b xi8 (bin64 b B64Shl bi (c64 b 5))) in
          let vw = b256_load b (ptr_add b wi8 (bin64 b B64Shl bs (c64 b 5))) in
          mov b c (call b TB256 "ptlf_ext_isa_mac_i8_b8" [c; vx; vw; sc]));
        mov b tot (call b TB256 "ptlf_ext_isa_chunk_acc_b8" [tot; c; sh_chunk]));
      term b (TRet (call b TI32 "ptlf_ext_isa_hsum8_shr3_b8" [tot])) | _ -> assert false);

  (* 10. ptlf_q8_row1_poly_i16_simd *)
  def_fn "ptlf_q8_row1_poly_i16_simd"
    [("B", TI32); ("wu32_base", TPtr); ("wrel_base", TPtr); ("blk_stride", TI64); ("xi16", TPtr); ("xrel", TPtr); ("nb", TI64); ("sh_chunk", TI32)] TI32
    (fun b -> function [_; wu32; wrel; stride; xi16; xrel; nb; sh_chunk] ->
      let tot = vreg b TB256 in mov b tot (call b TB256 "ptlf_isa_b8_set1" [c32 b 0]);
      for_u64 b (c64 b 0) nb (c64 b 2) (fun b0 ->
        let bend = vreg b TI64 in
        let b2 = bin64 b B64Add b0 (c64 b 2) in
        if_else b (bin64 b B64CmpULt b2 nb) (fun () -> mov b bend b2) (fun () -> mov b bend nb);
        let c = vreg b TB256 in mov b c (call b TB256 "ptlf_isa_b8_set1" [c32 b 0]);
        for_u64 b b0 bend (c64 b 1) (fun bi ->
          let bs = bin64 b B64Mul bi stride in
          let sc = call b TI32 "ptlf_ext_m_mulhrs_s16"
            [ld b WI16 (ptr_idx2 b wrel bs) 0; ld b WI16 (ptr_idx2 b xrel bi) 0] in
          let wp = ptr_idx4 b wu32 (bin64 b B64Mul bs (c64 b 11)) in
          let vw = call b (TStruct "b32_i16_t") "ptlf_ext_isa_unpack_m9_b32" [b256_load b wp; load_b8_m9_tail b wp] in
          let vx = load_b32_i16 b (ptr_idx2 b xi16 (bin64 b B64Shl bi (c64 b 5))) in
          mov b c (call b TB256 "ptlf_ext_isa_mac_m9_b8" [c; vx; vw; sc]));
        mov b tot (call b TB256 "ptlf_ext_isa_chunk_acc_b8" [tot; c; sh_chunk]));
      term b (TRet (call b TI32 "ptlf_ext_isa_hsum8_shr3_b8" [tot])) | _ -> assert false);

  (* 11. ptlf_q8_row1_poly_i8_simd *)
  def_fn "ptlf_q8_row1_poly_i8_simd"
    [("B", TI32); ("wu32_base", TPtr); ("wrel_base", TPtr); ("blk_stride", TI64); ("xi8", TPtr); ("xrel", TPtr); ("nb", TI64); ("sh_chunk", TI32)] TI32
    (fun b -> function [bpw; wu32; wrel; stride; xi8; xrel; nb; sh_chunk] ->
      let wpb = i32_to_i64z b (call b TI32 "ptlf_ext_m_poly_words_per_blk" [bpw]) in
      let tot = vreg b TB256 in mov b tot (call b TB256 "ptlf_isa_b8_set1" [c32 b 0]);
      for_u64 b (c64 b 0) nb (c64 b 16) (fun b0 ->
        let bend = vreg b TI64 in
        let b16 = bin64 b B64Add b0 (c64 b 16) in
        if_else b (bin64 b B64CmpULt b16 nb) (fun () -> mov b bend b16) (fun () -> mov b bend nb);
        let c = vreg b TB256 in mov b c (call b TB256 "ptlf_isa_b8_set1" [c32 b 0]);
        for_u64 b b0 bend (c64 b 1) (fun bi ->
          let bs = bin64 b B64Mul bi stride in
          let sc = call b TI32 "ptlf_ext_m_mulhrs_s16"
            [ld b WI16 (ptr_idx2 b wrel bs) 0; ld b WI16 (ptr_idx2 b xrel bi) 0] in
          let wp = ptr_idx4 b wu32 (bin64 b B64Mul bs wpb) in
          let vw = vreg b TB256 in
          if_else b (bin b BCmpGe bpw (c32 b 7))
            (fun () -> mov b vw (call b TB256 "ptlf_ext_isa_unpack_m7_b32" [b256_load b wp]))
            (fun () ->
              if_else b (bin b BCmpGe bpw (c32 b 5))
                (fun () -> mov b vw (call b TB256 "ptlf_ext_isa_unpack_m5_b32" [load_b8_m5 b wp]))
                (fun () -> mov b vw (call b TB256 "ptlf_ext_isa_unpack_m3_b32" [load_b8_4u32 b wp])));
          let vx = b256_load b (ptr_add b xi8 (bin64 b B64Shl bi (c64 b 5))) in
          mov b c (call b TB256 "ptlf_ext_isa_mac_i8_b8" [c; vx; vw; sc]));
        mov b tot (call b TB256 "ptlf_ext_isa_chunk_acc_b8" [tot; c; sh_chunk]));
      term b (TRet (call b TI32 "ptlf_ext_isa_hsum8_shr3_b8" [tot])) | _ -> assert false);

  (* 12. ptlf_m9_dot_q8_simd *)
  def_fn "ptlf_m9_dot_q8_simd"
    [("ax_i16", TPtr); ("a_rel", TPtr); ("a_q", TI32); ("a_nz", TI32);
     ("bx_i16", TPtr); ("b_rel", TPtr); ("b_q", TI32); ("b_nz", TI32); ("nb", TI64)] TI32
    (fun b -> function [ax; ar; aq; anz; bx; br; bq; bnz; nb] ->
      let ret = vreg b TI32 in mov b ret (c32 b 0);
      let ok = bin b BAnd (bin b BCmpNe (bin b BAnd anz (c32 b 0xffff)) (c32 b 0))
                 (bin b BAnd (bin b BCmpNe (bin b BAnd bnz (c32 b 0xffff)) (c32 b 0))
                             (bin64 b B64CmpNe nb (c64 b 0))) in
      if_then b ok (fun () ->
        let aq_s = bin b BAsr (bin b BLsl aq (c32 b 16)) (c32 b 16) in
        let bq_s = bin b BAsr (bin b BLsl bq (c32 b 16)) (c32 b 16) in
        let sh = call b TI32 "ptlf_ext_m_q8_chunk_shift" [c32 b 9; i64_to_i32 b nb] in
        let hsum = call b TI32 "ptlf_q8_row1_i16_simd" [ax; ar; c64 b 1; bx; br; nb; sh] in
        let r_bias = bin b BAdd (bin b BLsl (bin b BAdd aq_s bq_s) (c32 b 8))
                       (call b TI32 "ptlf_ext_m_q8_had_r_off" [c32 b 9]) in
        mov b ret (call b TI32 "ptlf_m_q8_encode_hsum" [hsum; r_bias; bin b BAdd sh (c32 b 3)]));
      term b (TRet ret) | _ -> assert false);

  (* 13. ptlf_m9_dot_poly_q8_simd *)
  def_fn "ptlf_m9_dot_poly_q8_simd"
    [("ku32", TPtr); ("k_rel", TPtr); ("k_q", TI32); ("k_nz", TI32);
     ("qi16", TPtr); ("q_rel", TPtr); ("q_q", TI32); ("q_nz", TI32); ("nb", TI64)] TI32
    (fun b -> function [ku; kr; kq; knz; qi; qr; qq; qnz; nb] ->
      let ret = vreg b TI32 in mov b ret (c32 b 0);
      let ok = bin b BAnd (bin b BCmpNe (bin b BAnd knz (c32 b 0xffff)) (c32 b 0))
                 (bin b BAnd (bin b BCmpNe (bin b BAnd qnz (c32 b 0xffff)) (c32 b 0))
                             (bin64 b B64CmpNe nb (c64 b 0))) in
      if_then b ok (fun () ->
        let kq_s = bin b BAsr (bin b BLsl kq (c32 b 16)) (c32 b 16) in
        let qq_s = bin b BAsr (bin b BLsl qq (c32 b 16)) (c32 b 16) in
        let sh = call b TI32 "ptlf_ext_m_q8_chunk_shift" [c32 b 9; i64_to_i32 b nb] in
        let hsum = call b TI32 "ptlf_q8_row1_poly_i16_simd" [c32 b 9; ku; kr; c64 b 1; qi; qr; nb; sh] in
        let r_bias = bin b BAdd (bin b BLsl (bin b BAdd kq_s qq_s) (c32 b 8))
                       (call b TI32 "ptlf_ext_m_q8_had_r_off" [c32 b 9]) in
        mov b ret (call b TI32 "ptlf_m_q8_encode_hsum" [hsum; r_bias; bin b BAdd sh (c32 b 3)]));
      term b (TRet ret) | _ -> assert false);

  (* 14. ptlf_m9_rms_scale_q8_simd *)
  def_fn "ptlf_m9_rms_scale_q8_simd"
    [("eps", TI32); ("x_i16", TPtr); ("x_rel", TPtr); ("tok_q", TI32); ("tok_nz", TI32); ("nb", TI64); ("n_elems", TI64)] TI32
    (fun b -> function [eps; xi16; xrel; tq; tnz; nb; n_elems] ->
      let eps16 = bin b BAnd eps (c32 b 0xffff) in
      let ret = vreg b TI32 in
      let ok = bin b BAnd (bin64 b B64CmpNe xi16 (c64 b 0))
                 (bin b BAnd (bin64 b B64CmpNe xrel (c64 b 0))
                   (bin b BAnd (bin b BCmpNe (bin b BAnd tnz (c32 b 0xffff)) (c32 b 0))
                     (bin b BAnd (bin64 b B64CmpNe nb (c64 b 0)) (bin64 b B64CmpNe n_elems (c64 b 0))))) in
      if_else b ok
        (fun () ->
          let sq = call b TI32 "ptlf_m9_dot_q8_simd" [xi16; xrel; tq; tnz; xi16; xrel; tq; tnz; nb] in
          let ms = call b TI32 "p16_div" [sq; call b TI32 "p16_of_pos_int" [i64_to_i32 b n_elems]] in
          mov b ret (call b TI32 "p16_rsqrt" [call b TI32 "p16_add" [ms; eps16]]))
        (fun () -> mov b ret (call b TI32 "p16_rsqrt" [eps16]));
      term b (TRet ret) | _ -> assert false);

  (* 15. ptlf_m9_wsum_v_poly_chunk_simd *)
  def_fn "ptlf_m9_wsum_v_poly_chunk_simd"
    [("va_tot", TPtr); ("v_ptrs", TPtr); ("pv_rel", TPtr); ("n_ctx", TI64); ("sh_v", TI32)] TVoid
    (fun b -> function [va_tot; v_ptrs; pv_rel; n_ctx; sh_v] ->
      let tot = vreg b (TStruct "b32_i32_t") in mov b tot (load_b32_i32 b va_tot);
      let z0 = call b TB256 "ptlf_isa_b8_set1" [c32 b 0] in
      let zacc = vreg b (TStruct "b32_i32_t") in
      ins b (IStructMake (zacc, "b32_i32_t", [z0; z0; z0; z0]));
      for_u64 b (c64 b 0) n_ctx (c64 b 16) (fun c0 ->
        let cend = vreg b TI64 in
        let c16 = bin64 b B64Add c0 (c64 b 16) in
        if_else b (bin64 b B64CmpULt c16 n_ctx) (fun () -> mov b cend c16) (fun () -> mov b cend n_ctx);
        let acc = vreg b (TStruct "b32_i32_t") in mov b acc zacc;
        for_u64 b c0 cend (c64 b 1) (fun ci ->
          let pr = ld b WI16 (ptr_idx2 b pv_rel ci) 0 in
          let vp = ld b WI64 (ptr_add b v_ptrs (bin64 b B64Shl ci (c64 b 3))) 0 in
          if_then b (bin b BAnd (bin64 b B64CmpNe vp (c64 b 0)) (bin b BCmpNe pr (c32 b 0))) (fun () ->
            mov b acc (call b (TStruct "b32_i32_t") "ptlf_ext_isa_wsum_v_m9_mac_b32"
              [acc; b256_load b vp; load_b8_m9_tail b vp; pr])));
        mov b tot (call b (TStruct "b32_i32_t") "ptlf_ext_isa_sra_add_b32" [tot; acc; sh_v]));
      store_b32_i32 b va_tot tot;
      term b TRetVoid | _ -> assert false);

  (* 16. ptlf_m9_wsum_v_i16_chunk_simd *)
  def_fn "ptlf_m9_wsum_v_i16_chunk_simd"
    [("va_tot", TPtr); ("v_ptrs", TPtr); ("pv_rel", TPtr); ("n_ctx", TI64); ("sh_v", TI32)] TVoid
    (fun b -> function [va_tot; v_ptrs; pv_rel; n_ctx; sh_v] ->
      let tot = vreg b (TStruct "b32_i32_t") in mov b tot (load_b32_i32 b va_tot);
      let z0 = call b TB256 "ptlf_isa_b8_set1" [c32 b 0] in
      let zacc = vreg b (TStruct "b32_i32_t") in
      ins b (IStructMake (zacc, "b32_i32_t", [z0; z0; z0; z0]));
      for_u64 b (c64 b 0) n_ctx (c64 b 16) (fun c0 ->
        let cend = vreg b TI64 in
        let c16 = bin64 b B64Add c0 (c64 b 16) in
        if_else b (bin64 b B64CmpULt c16 n_ctx) (fun () -> mov b cend c16) (fun () -> mov b cend n_ctx);
        let acc = vreg b (TStruct "b32_i32_t") in mov b acc zacc;
        for_u64 b c0 cend (c64 b 1) (fun ci ->
          let pr = ld b WI16 (ptr_idx2 b pv_rel ci) 0 in
          let vp = ld b WI64 (ptr_add b v_ptrs (bin64 b B64Shl ci (c64 b 3))) 0 in
          if_then b (bin b BAnd (bin64 b B64CmpNe vp (c64 b 0)) (bin b BCmpNe pr (c32 b 0))) (fun () ->
            mov b acc (call b (TStruct "b32_i32_t") "ptlf_ext_isa_wsum_v_i16_mac_b32"
              [acc; load_b32_i16 b vp; pr])));
        mov b tot (call b (TStruct "b32_i32_t") "ptlf_ext_isa_sra_add_b32" [tot; acc; sh_v]));
      store_b32_i32 b va_tot tot;
      term b TRetVoid | _ -> assert false);

  (* 17. ptlf_zpad_rot32_to_m9_simd *)
  def_fn "ptlf_zpad_rot32_to_m9_simd"
    [("dst_i16", TPtr); ("out_sc", TPtr); ("src", TPtr); ("len", TI64)] TVoid
    (fun b -> function [dst; out_sc; src; len] ->
      let zero_out () = zero_mem b dst (c64 b 64); st b WU16 out_sc 0 (c32 b 0) in
      if_else b (bin64 b B64CmpEq len (c64 b 0)) zero_out (fun () ->
        let tmp = alloca b 64 in
        let n = vreg b TI64 in
        if_else b (bin64 b B64CmpULt len (c64 b 32)) (fun () -> mov b n len) (fun () -> mov b n (c64 b 32));
        let smask = c32 b (-2022213496) in (* 2272753800u = PTLF_HAD32_SIGN_MASK *)
        for_u64 b (c64 b 0) n (c64 b 1) (fun i ->
          let c = ld b WU16 (ptr_idx2 b src i) 0 in
          let r = bin b BAnd c (c32 b 32767) in
          let v = vreg b TI32 in mov b v (c32 b 0);
          if_then b (bin b BCmpNe r (c32 b 0)) (fun () ->
            let bit = bin b BAnd (bin b BU32Shr smask (i64_to_i32 b i)) (c32 b 1) in
            if_else b (bin b BCmpNe bit (c32 b 0))
              (fun () -> mov b v (bin b BXor c (c32 b 32768)))
              (fun () -> mov b v c));
          st b WU16 (ptr_idx2 b tmp i) 0 v);
        for_u64 b n (c64 b 32) (c64 b 1) (fun i -> st b WU16 (ptr_idx2 b tmp i) 0 (c32 b 0));
        let r_max = call b TI32 "ptlf_p16_max_r_vec_simd" [tmp; n] in
        if_else b (bin b BCmpEq r_max (c32 b 0)) zero_out (fun () ->
          let q_max_u = bin b BU32Shr r_max (c32 b 8) in
          let q_max = bin b BSub q_max_u (c32 b 64) in
          let fx = alloca b 128 in
          callv b "ptlf_decode_rot_fx_vec_simd" [fx; tmp; c64 b 32; q_max_u];
          let vfx = call b (TStruct "b32_i32_t") "ptlf_ext_isa_fwht32_b32" [load_b32_i32 b fx] in
          let max_abs = call b TI32 "ptlf_ext_isa_max_abs_b32" [vfx] in
          if_else b (bin b BCmpEq max_abs (c32 b 0)) zero_out (fun () ->
            st b WU16 out_sc 0 (call b TI32 "p16_encode_mant" [c32 b 0; bin b BSub q_max (c32 b 3); bin b BLsl max_abs (c32 b 11)]);
            let rec_v = call b TI32 "ptlf_ext_m_quant_lin_rec" [c32 b 9; max_abs] in
            let vq = call b (TStruct "b32_i32_t") "ptlf_ext_isa_quant32_signed_b32" [vfx; c32 b 511; rec_v; c32 b 0] in
            store_b32_i16 b dst (call b (TStruct "b32_i16_t") "ptlf_ext_isa_pack_i32_to_i16_b32" [vq]))));
      term b TRetVoid | _ -> assert false);

  (* 18. ptlf_had32_fwd32_exact_simd *)
  def_fn "ptlf_had32_fwd32_exact_simd" [("dst32", TPtr); ("src32", TPtr); ("c5", TI32)] TVoid
    (fun b -> function [dst; src; c5] ->
      let tmp = alloca b 64 in
      let c5_16 = bin b BAnd c5 (c32 b 0xffff) in
      callv b "ptlf_pad_rot32_exact" [tmp; src; c64 b 32];
      for_u64 b (c64 b 0) (c64 b 32) (c64 b 1) (fun i ->
        st b WU16 (ptr_idx2 b dst i) 0 (call b TI32 "p16_mul" [ld b WU16 (ptr_idx2 b tmp i) 0; c5_16]));
      term b TRetVoid | _ -> assert false);

  (* 19. ptlf_had32_inv32_exact_simd *)
  def_fn "ptlf_had32_inv32_exact_simd" [("dst32", TPtr); ("rot32", TPtr); ("c5", TI32)] TVoid
    (fun b -> function [dst; rot32; c5] ->
      let c5_16 = bin b BAnd c5 (c32 b 0xffff) in
      let r_max = call b TI32 "ptlf_p16_max_r_vec_simd" [rot32; c64 b 32] in
      if_else b (bin b BCmpEq r_max (c32 b 0))
        (fun () -> zero_mem b dst (c64 b 64))
        (fun () ->
          let q_max_u = bin b BU32Shr r_max (c32 b 8) in
          let q_out = bin b BSub (bin b BSub q_max_u (c32 b 64)) (c32 b 3) in
          let fx = alloca b 128 in
          callv b "ptlf_decode_rot_fx_exact_vec_simd" [fx; rot32; c64 b 32; q_max_u; c32 b 0];
          callv b "ptlf_fwht32_i32_simd" [fx];
          let smask = c32 b (-2022213496) in
          for_u64 b (c64 b 0) (c64 b 32) (c64 b 1) (fun i ->
            let v = ld b WI32 (ptr_idx4 b fx i) 0 in
            if_else b (bin b BCmpEq v (c32 b 0))
              (fun () -> st b WU16 (ptr_idx2 b dst i) 0 (c32 b 0))
              (fun () ->
                let sbit = bin b BAnd (bin b BU32Shr smask (i64_to_i32 b i)) (c32 b 1) in
                let is_neg = bin b BXor (bin b BCmpLt v (c32 b 0)) sbit in
                let mag = unop b UAbs v in
                let code = call b TI32 "p16_encode_mant" [is_neg; q_out; call b TI32 "ptlf_ext_m_mul_32_div_49" [mag]] in
                st b WU16 (ptr_idx2 b dst i) 0 (call b TI32 "p16_mul" [code; c5_16]))));
      term b TRetVoid | _ -> assert false);

  (* 20. ptlf_opt_m7_unpack32_simd *)
  def_fn "ptlf_opt_m7_unpack32_simd" [("dst32", TPtr); ("qu32", TPtr)] TVoid
    (fun b -> function [dst; qu32] ->
      b256_store b dst (call b TB256 "ptlf_ext_isa_unpack_m7_b32" [b256_load b qu32]);
      term b TRetVoid | _ -> assert false);

  (* 21. ptlf_opt_m7_pack32_simd *)
  def_fn "ptlf_opt_m7_pack32_simd" [("qu32", TPtr); ("qv", TPtr)] TVoid
    (fun b -> function [qu32; qv] ->
      callv b "ptlf_pack_poly_blk_u32" [qu32; qv; c32 b 7];
      term b TRetVoid | _ -> assert false);
]
