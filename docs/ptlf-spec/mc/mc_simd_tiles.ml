(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* mc_simd_tiles.ml -- Direct MIR implementations of remaining tile4x1,  *)
(*   tile4x2 (raw i16/i8, poly i16/i8, m7/m5/m3, AMX 16x16/16x1,         *)
(*   BitNet m2, SWAR2 i16/m5) kernels -> raw ELF64 machine code.         *)
(* ===================================================================== *)

open Mir
open Mc_lemmas
open Mc_simd
open Mc_simd_gemm

let b8_zero b = call b TB256 "ptlf_isa_b8_set1" [c32 b 0]

let b8_pair_zero b =
  let z0 = b8_zero b and z1 = b8_zero b in
  let r = vreg b (TStruct "b8_pair_t") in
  ins b (IStructMake (r, "b8_pair_t", [z0; z1]));
  r

let b32_i32_zero b =
  let z0 = b8_zero b and z1 = b8_zero b and z2 = b8_zero b and z3 = b8_zero b in
  let r = vreg b (TStruct "b32_i32_t") in
  ins b (IStructMake (r, "b32_i32_t", [z0; z1; z2; z3]));
  r

let load_b32_i16_from_i8 b p =
  let buf = alloca b 64 in
  for i = 0 to 31 do
    st b WI16 buf (i * 2) (ld b WI8 p i)
  done;
  load_b32_i16 b buf

let mulhrs4 b wrel_p xrel =
  let s0 = call b TI32 "ptlf_ext_m_mulhrs_s16" [ld b WI16 wrel_p 0; xrel] in
  let s1 = call b TI32 "ptlf_ext_m_mulhrs_s16" [ld b WI16 wrel_p 2; xrel] in
  let s2 = call b TI32 "ptlf_ext_m_mulhrs_s16" [ld b WI16 wrel_p 4; xrel] in
  let s3 = call b TI32 "ptlf_ext_m_mulhrs_s16" [ld b WI16 wrel_p 6; xrel] in
  (s0, s1, s2, s3)

let min_u64 b a c =
  let r = vreg b TI64 in
  if_else b (bin64 b B64CmpULt a c)
    (fun () -> mov b r a)
    (fun () -> mov b r c);
  r

let for_i32 b start_v end_v step_v body =
  let i = vreg b TI32 in
  mov b i start_v;
  let lh = lbl b and lb = lbl b and le = lbl b in
  term b (TJmp lh);
  bind b lh;
  let cond = bin b BCmpLt i end_v in
  term b (TBr (cond, lb, le));
  bind b lb;
  body i;
  mov b i (bin b BAdd i step_v);
  term b (TJmp lh);
  bind b le

let emit_tile4x2_poly_i8 fname wpb4 load4_fn =
  def_fn fname
    [("out_hsum", TPtr); ("wu32_tile", TPtr); ("wrel_tile", TPtr);
     ("xi8_0", TPtr); ("xrel_0", TPtr); ("xi8_1", TPtr); ("xrel_1", TPtr);
     ("nb", TI64); ("sh_chunk", TI32)] TVoid
    (fun b -> function [out_hsum; wu32_tile; wrel_tile; xi8_0; xrel_0; xi8_1; xrel_1; nb; sh_chunk] ->
      let tot = alloca b 256 in
      zero_mem b tot (c64 b 256);
      for_u64 b (c64 b 0) nb (c64 b 16) (fun b0 ->
        let bend = min_u64 b (bin64 b B64Add b0 (c64 b 16)) nb in
        let c01 = vreg b (TStruct "b32_i32_t") in mov b c01 (b32_i32_zero b);
        let c23 = vreg b (TStruct "b32_i32_t") in mov b c23 (b32_i32_zero b);
        for_u64 b b0 bend (c64 b 1) (fun bi ->
          let wrp = ptr_add b wrel_tile (bin64 b B64Shl bi (c64 b 3)) in
          let xr0 = ld b WI16 (ptr_idx2 b xrel_0 bi) 0 in
          let xr1 = ld b WI16 (ptr_idx2 b xrel_1 bi) 0 in
          let s00, s01, s02, s03 = mulhrs4 b wrp xr0 in
          let s10, s11, s12, s13 = mulhrs4 b wrp xr1 in
          let wp = ptr_add b wu32_tile (bin64 b B64Mul bi (c64 b (wpb4 * 4))) in
          let wv0, wv1, wv2, wv3 = load4_fn b wp in
          let vx0 = b256_load b (ptr_add b xi8_0 (bin64 b B64Shl bi (c64 b 5))) in
          let vx1 = b256_load b (ptr_add b xi8_1 (bin64 b B64Shl bi (c64 b 5))) in
          mov b c01 (call b (TStruct "b32_i32_t") "ptlf_ext_isa_mac2x2_i8_b8"
            [c01; vx0; vx1; wv0; wv1; s00; s01; s10; s11]);
          mov b c23 (call b (TStruct "b32_i32_t") "ptlf_ext_isa_mac2x2_i8_b8"
            [c23; vx0; vx1; wv2; wv3; s02; s03; s12; s13]));
        let acc_slot slot_idx src field_idx =
          let p = ptr_add b tot (c64 b (slot_idx * 32)) in
          let f = vreg b TB256 in
          ins b (IStructGet (f, src, "b32_i32_t", field_idx));
          let cur = b256_load b p in
          b256_store b p (call b TB256 "ptlf_ext_isa_chunk_acc_b8" [cur; f; sh_chunk])
        in
        acc_slot 0 c01 0; acc_slot 1 c01 1; acc_slot 2 c23 0; acc_slot 3 c23 1;
        acc_slot 4 c01 2; acc_slot 5 c01 3; acc_slot 6 c23 2; acc_slot 7 c23 3);
      for i = 0 to 7 do
        let v = b256_load b (ptr_add b tot (c64 b (i * 32))) in
        st b WI32 out_hsum (i * 4) (call b TI32 "ptlf_ext_isa_hsum8_shr3_b8" [v])
      done;
      term b TRetVoid | _ -> assert false)

let emit_tile4x1_poly_i8 fname wpb4 load4_fn =
  def_fn fname
    [("out_hsum", TPtr); ("wu32_tile", TPtr); ("wrel_tile", TPtr);
     ("xi8", TPtr); ("xrel", TPtr); ("nb", TI64); ("sh_chunk", TI32)] TVoid
    (fun b -> function [out_hsum; wu32_tile; wrel_tile; xi8; xrel; nb; sh_chunk] ->
      let tot0 = vreg b TB256 in mov b tot0 (b8_zero b);
      let tot1 = vreg b TB256 in mov b tot1 (b8_zero b);
      let tot2 = vreg b TB256 in mov b tot2 (b8_zero b);
      let tot3 = vreg b TB256 in mov b tot3 (b8_zero b);
      for_u64 b (c64 b 0) nb (c64 b 16) (fun b0 ->
        let bend = min_u64 b (bin64 b B64Add b0 (c64 b 16)) nb in
        let c0 = vreg b TB256 in mov b c0 (b8_zero b);
        let c1 = vreg b TB256 in mov b c1 (b8_zero b);
        let c2 = vreg b TB256 in mov b c2 (b8_zero b);
        let c3 = vreg b TB256 in mov b c3 (b8_zero b);
        for_u64 b b0 bend (c64 b 1) (fun bi ->
          let wrp = ptr_add b wrel_tile (bin64 b B64Shl bi (c64 b 3)) in
          let xr = ld b WI16 (ptr_idx2 b xrel bi) 0 in
          let s0, s1, s2, s3 = mulhrs4 b wrp xr in
          let wp = ptr_add b wu32_tile (bin64 b B64Mul bi (c64 b (wpb4 * 4))) in
          let wv0, wv1, wv2, wv3 = load4_fn b wp in
          let vx = b256_load b (ptr_add b xi8 (bin64 b B64Shl bi (c64 b 5))) in
          mov b c0 (call b TB256 "ptlf_ext_isa_mac_i8_b8" [c0; vx; wv0; s0]);
          mov b c1 (call b TB256 "ptlf_ext_isa_mac_i8_b8" [c1; vx; wv1; s1]);
          mov b c2 (call b TB256 "ptlf_ext_isa_mac_i8_b8" [c2; vx; wv2; s2]);
          mov b c3 (call b TB256 "ptlf_ext_isa_mac_i8_b8" [c3; vx; wv3; s3]));
        mov b tot0 (call b TB256 "ptlf_ext_isa_chunk_acc_b8" [tot0; c0; sh_chunk]);
        mov b tot1 (call b TB256 "ptlf_ext_isa_chunk_acc_b8" [tot1; c1; sh_chunk]);
        mov b tot2 (call b TB256 "ptlf_ext_isa_chunk_acc_b8" [tot2; c2; sh_chunk]);
        mov b tot3 (call b TB256 "ptlf_ext_isa_chunk_acc_b8" [tot3; c3; sh_chunk]));
      st b WI32 out_hsum 0  (call b TI32 "ptlf_ext_isa_hsum8_shr3_b8" [tot0]);
      st b WI32 out_hsum 4  (call b TI32 "ptlf_ext_isa_hsum8_shr3_b8" [tot1]);
      st b WI32 out_hsum 8  (call b TI32 "ptlf_ext_isa_hsum8_shr3_b8" [tot2]);
      st b WI32 out_hsum 12 (call b TI32 "ptlf_ext_isa_hsum8_shr3_b8" [tot3]);
      term b TRetVoid | _ -> assert false)

let load4_m7 b wp =
  let w0 = call b TB256 "ptlf_ext_isa_unpack_m7_b32" [b256_load b wp] in
  let w1 = call b TB256 "ptlf_ext_isa_unpack_m7_b32" [b256_load b (ptr_add b wp (c64 b 32))] in
  let w2 = call b TB256 "ptlf_ext_isa_unpack_m7_b32" [b256_load b (ptr_add b wp (c64 b 64))] in
  let w3 = call b TB256 "ptlf_ext_isa_unpack_m7_b32" [b256_load b (ptr_add b wp (c64 b 96))] in
  (w0, w1, w2, w3)

let load4_m5 b wp =
  let w0 = call b TB256 "ptlf_ext_isa_unpack_m5_b32" [load_b8_m5 b wp] in
  let w1 = call b TB256 "ptlf_ext_isa_unpack_m5_b32" [load_b8_m5 b (ptr_add b wp (c64 b 28))] in
  let w2 = call b TB256 "ptlf_ext_isa_unpack_m5_b32" [load_b8_m5 b (ptr_add b wp (c64 b 56))] in
  let w3 = call b TB256 "ptlf_ext_isa_unpack_m5_b32" [load_b8_m5 b (ptr_add b wp (c64 b 84))] in
  (w0, w1, w2, w3)

let load4_m3 b wp =
  let p01 = call b (TStruct "b32_pair_t") "ptlf_ext_isa_unpack2_m3_b32" [b256_load b wp] in
  let p23 = call b (TStruct "b32_pair_t") "ptlf_ext_isa_unpack2_m3_b32" [b256_load b (ptr_add b wp (c64 b 32))] in
  let w0 = vreg b TB256 and w1 = vreg b TB256 and w2 = vreg b TB256 and w3 = vreg b TB256 in
  ins b (IStructGet (w0, p01, "b32_pair_t", 0));
  ins b (IStructGet (w1, p01, "b32_pair_t", 1));
  ins b (IStructGet (w2, p23, "b32_pair_t", 0));
  ins b (IStructGet (w3, p23, "b32_pair_t", 1));
  (w0, w1, w2, w3)

let simd_tiles_funcs () : func list = [
  (* 1. ptlf_q8_tile4x2_raw_i16_simd *)
  def_fn "ptlf_q8_tile4x2_raw_i16_simd"
    [("out_hsum", TPtr); ("B", TI32); ("wi16_tile", TPtr); ("wrel_tile", TPtr);
     ("xi16_0", TPtr); ("xrel_0", TPtr); ("xi16_1", TPtr); ("xrel_1", TPtr);
     ("nb", TI64); ("sh_chunk", TI32)] TVoid
    (fun b -> function [out_hsum; _bb; wi16_tile; wrel_tile; xi16_0; xrel_0; xi16_1; xrel_1; nb; sh_chunk] ->
      let tot = alloca b 256 in
      zero_mem b tot (c64 b 256);
      for_u64 b (c64 b 0) nb (c64 b 2) (fun b0 ->
        let bend = min_u64 b (bin64 b B64Add b0 (c64 b 2)) nb in
        let c00 = vreg b TB256 in mov b c00 (b8_zero b);
        let c01 = vreg b TB256 in mov b c01 (b8_zero b);
        let c02 = vreg b TB256 in mov b c02 (b8_zero b);
        let c03 = vreg b TB256 in mov b c03 (b8_zero b);
        let c10 = vreg b TB256 in mov b c10 (b8_zero b);
        let c11 = vreg b TB256 in mov b c11 (b8_zero b);
        let c12 = vreg b TB256 in mov b c12 (b8_zero b);
        let c13 = vreg b TB256 in mov b c13 (b8_zero b);
        for_u64 b b0 bend (c64 b 1) (fun bi ->
          let wrp = ptr_add b wrel_tile (bin64 b B64Shl bi (c64 b 3)) in
          let xr0 = ld b WI16 (ptr_idx2 b xrel_0 bi) 0 in
          let xr1 = ld b WI16 (ptr_idx2 b xrel_1 bi) 0 in
          let s00, s01, s02, s03 = mulhrs4 b wrp xr0 in
          let s10, s11, s12, s13 = mulhrs4 b wrp xr1 in
          let wp = ptr_add b wi16_tile (bin64 b B64Shl bi (c64 b 8)) in
          let vx0 = load_b32_i16 b (ptr_add b xi16_0 (bin64 b B64Shl bi (c64 b 6))) in
          let vx1 = load_b32_i16 b (ptr_add b xi16_1 (bin64 b B64Shl bi (c64 b 6))) in
          let vw0 = load_b32_i16 b wp in
          mov b c00 (call b TB256 "ptlf_ext_isa_mac_m9_b8" [c00; vx0; vw0; s00]);
          mov b c10 (call b TB256 "ptlf_ext_isa_mac_m9_b8" [c10; vx1; vw0; s10]);
          let vw1 = load_b32_i16 b (ptr_add b wp (c64 b 64)) in
          mov b c01 (call b TB256 "ptlf_ext_isa_mac_m9_b8" [c01; vx0; vw1; s01]);
          mov b c11 (call b TB256 "ptlf_ext_isa_mac_m9_b8" [c11; vx1; vw1; s11]);
          let vw2 = load_b32_i16 b (ptr_add b wp (c64 b 128)) in
          mov b c02 (call b TB256 "ptlf_ext_isa_mac_m9_b8" [c02; vx0; vw2; s02]);
          mov b c12 (call b TB256 "ptlf_ext_isa_mac_m9_b8" [c12; vx1; vw2; s12]);
          let vw3 = load_b32_i16 b (ptr_add b wp (c64 b 192)) in
          mov b c03 (call b TB256 "ptlf_ext_isa_mac_m9_b8" [c03; vx0; vw3; s03]);
          mov b c13 (call b TB256 "ptlf_ext_isa_mac_m9_b8" [c13; vx1; vw3; s13]));
        let acc idx cv =
          let p = ptr_add b tot (c64 b (idx * 32)) in
          b256_store b p (call b TB256 "ptlf_ext_isa_chunk_acc_b8" [b256_load b p; cv; sh_chunk])
        in
        acc 0 c00; acc 1 c01; acc 2 c02; acc 3 c03;
        acc 4 c10; acc 5 c11; acc 6 c12; acc 7 c13);
      for i = 0 to 7 do
        st b WI32 out_hsum (i * 4) (call b TI32 "ptlf_ext_isa_hsum8_shr3_b8" [b256_load b (ptr_add b tot (c64 b (i * 32)))])
      done;
      term b TRetVoid | _ -> assert false);

  (* 2. ptlf_q8_tile4x1_raw_i16_simd *)
  def_fn "ptlf_q8_tile4x1_raw_i16_simd"
    [("out_hsum", TPtr); ("B", TI32); ("wi16_tile", TPtr); ("wrel_tile", TPtr);
     ("xi16", TPtr); ("xrel", TPtr); ("nb", TI64); ("sh_chunk", TI32)] TVoid
    (fun b -> function [out_hsum; _bb; wi16_tile; wrel_tile; xi16; xrel; nb; sh_chunk] ->
      let tot0 = vreg b TB256 in mov b tot0 (b8_zero b);
      let tot1 = vreg b TB256 in mov b tot1 (b8_zero b);
      let tot2 = vreg b TB256 in mov b tot2 (b8_zero b);
      let tot3 = vreg b TB256 in mov b tot3 (b8_zero b);
      for_u64 b (c64 b 0) nb (c64 b 2) (fun b0 ->
        let bend = min_u64 b (bin64 b B64Add b0 (c64 b 2)) nb in
        let c0 = vreg b TB256 in mov b c0 (b8_zero b);
        let c1 = vreg b TB256 in mov b c1 (b8_zero b);
        let c2 = vreg b TB256 in mov b c2 (b8_zero b);
        let c3 = vreg b TB256 in mov b c3 (b8_zero b);
        for_u64 b b0 bend (c64 b 1) (fun bi ->
          let wrp = ptr_add b wrel_tile (bin64 b B64Shl bi (c64 b 3)) in
          let xr = ld b WI16 (ptr_idx2 b xrel bi) 0 in
          let s0, s1, s2, s3 = mulhrs4 b wrp xr in
          let wp = ptr_add b wi16_tile (bin64 b B64Shl bi (c64 b 8)) in
          let vx = load_b32_i16 b (ptr_add b xi16 (bin64 b B64Shl bi (c64 b 6))) in
          mov b c0 (call b TB256 "ptlf_ext_isa_mac_m9_b8" [c0; vx; load_b32_i16 b wp; s0]);
          mov b c1 (call b TB256 "ptlf_ext_isa_mac_m9_b8" [c1; vx; load_b32_i16 b (ptr_add b wp (c64 b 64)); s1]);
          mov b c2 (call b TB256 "ptlf_ext_isa_mac_m9_b8" [c2; vx; load_b32_i16 b (ptr_add b wp (c64 b 128)); s2]);
          mov b c3 (call b TB256 "ptlf_ext_isa_mac_m9_b8" [c3; vx; load_b32_i16 b (ptr_add b wp (c64 b 192)); s3]));
        mov b tot0 (call b TB256 "ptlf_ext_isa_chunk_acc_b8" [tot0; c0; sh_chunk]);
        mov b tot1 (call b TB256 "ptlf_ext_isa_chunk_acc_b8" [tot1; c1; sh_chunk]);
        mov b tot2 (call b TB256 "ptlf_ext_isa_chunk_acc_b8" [tot2; c2; sh_chunk]);
        mov b tot3 (call b TB256 "ptlf_ext_isa_chunk_acc_b8" [tot3; c3; sh_chunk]));
      st b WI32 out_hsum 0  (call b TI32 "ptlf_ext_isa_hsum8_shr3_b8" [tot0]);
      st b WI32 out_hsum 4  (call b TI32 "ptlf_ext_isa_hsum8_shr3_b8" [tot1]);
      st b WI32 out_hsum 8  (call b TI32 "ptlf_ext_isa_hsum8_shr3_b8" [tot2]);
      st b WI32 out_hsum 12 (call b TI32 "ptlf_ext_isa_hsum8_shr3_b8" [tot3]);
      term b TRetVoid | _ -> assert false);

  (* 3. ptlf_q8_tile4x2_raw_i8_simd (intercepted by hand-coded AVX2/VNNI on x86-64) *)
  def_fn "ptlf_q8_tile4x2_raw_i8_simd"
    [("out_hsum", TPtr); ("wi8_tile", TPtr); ("wrel_tile", TPtr);
     ("xi8_0", TPtr); ("xrel_0", TPtr); ("xi8_1", TPtr); ("xrel_1", TPtr);
     ("nb", TI64); ("sh_chunk", TI32)] TVoid
    (fun b -> function [out_hsum; wi8_tile; wrel_tile; xi8_0; xrel_0; xi8_1; xrel_1; nb; sh_chunk] ->
      let tot = alloca b 256 in
      zero_mem b tot (c64 b 256);
      for_u64 b (c64 b 0) nb (c64 b 16) (fun b0 ->
        let bend = min_u64 b (bin64 b B64Add b0 (c64 b 16)) nb in
        let c01 = vreg b (TStruct "b32_i32_t") in mov b c01 (b32_i32_zero b);
        let c23 = vreg b (TStruct "b32_i32_t") in mov b c23 (b32_i32_zero b);
        for_u64 b b0 bend (c64 b 1) (fun bi ->
          let wrp = ptr_add b wrel_tile (bin64 b B64Shl bi (c64 b 3)) in
          let xr0 = ld b WI16 (ptr_idx2 b xrel_0 bi) 0 in
          let xr1 = ld b WI16 (ptr_idx2 b xrel_1 bi) 0 in
          let s00, s01, s02, s03 = mulhrs4 b wrp xr0 in
          let s10, s11, s12, s13 = mulhrs4 b wrp xr1 in
          let wp = ptr_add b wi8_tile (bin64 b B64Shl bi (c64 b 7)) in
          let vx0 = b256_load b (ptr_add b xi8_0 (bin64 b B64Shl bi (c64 b 5))) in
          let vx1 = b256_load b (ptr_add b xi8_1 (bin64 b B64Shl bi (c64 b 5))) in
          mov b c01 (call b (TStruct "b32_i32_t") "ptlf_ext_isa_mac2x2_i8_b8"
            [c01; vx0; vx1; b256_load b wp; b256_load b (ptr_add b wp (c64 b 32)); s00; s01; s10; s11]);
          mov b c23 (call b (TStruct "b32_i32_t") "ptlf_ext_isa_mac2x2_i8_b8"
            [c23; vx0; vx1; b256_load b (ptr_add b wp (c64 b 64)); b256_load b (ptr_add b wp (c64 b 96)); s02; s03; s12; s13]));
        let acc_slot slot_idx src field_idx =
          let p = ptr_add b tot (c64 b (slot_idx * 32)) in
          let f = vreg b TB256 in
          ins b (IStructGet (f, src, "b32_i32_t", field_idx));
          b256_store b p (call b TB256 "ptlf_ext_isa_chunk_acc_b8" [b256_load b p; f; sh_chunk])
        in
        acc_slot 0 c01 0; acc_slot 1 c01 1; acc_slot 2 c23 0; acc_slot 3 c23 1;
        acc_slot 4 c01 2; acc_slot 5 c01 3; acc_slot 6 c23 2; acc_slot 7 c23 3);
      for i = 0 to 7 do
        st b WI32 out_hsum (i * 4) (call b TI32 "ptlf_ext_isa_hsum8_shr3_b8" [b256_load b (ptr_add b tot (c64 b (i * 32)))])
      done;
      term b TRetVoid | _ -> assert false);

  (* 3b. ptlf_q8_tile4x6_raw_i8_simd (P1/P2: 3x weight reuse across 6 tokens per 4-row weight load) *)
  def_fn "ptlf_q8_tile4x6_raw_i8_simd"
    [("out_hsum", TPtr); ("wi8_tile", TPtr); ("wrel_tile", TPtr);
     ("x_buf", TPtr); ("stride", TI64); ("t0", TI64);
     ("nb", TI64); ("sh_chunk", TI32)] TVoid
    (fun b -> function [out_hsum; wi8_tile; wrel_tile; x_buf; stride; t0; nb; sh_chunk] ->
      let tot = alloca b 768 in
      zero_mem b tot (c64 b 768);
      let off_i8 = bin64 b B64Shl nb (c64 b 6) in
      let off_rel = bin64 b B64Add off_i8 (bin64 b B64Shl nb (c64 b 5)) in
      let b0_p = ptr_add b x_buf (bin64 b B64Mul t0 stride) in
      let b1_p = ptr_add b b0_p stride in
      let b2_p = ptr_add b b1_p stride in
      let b3_p = ptr_add b b2_p stride in
      let b4_p = ptr_add b b3_p stride in
      let b5_p = ptr_add b b4_p stride in
      let xi = [| ptr_add b b0_p off_i8; ptr_add b b1_p off_i8; ptr_add b b2_p off_i8;
                  ptr_add b b3_p off_i8; ptr_add b b4_p off_i8; ptr_add b b5_p off_i8 |] in
      let xr = [| ptr_add b b0_p off_rel; ptr_add b b1_p off_rel; ptr_add b b2_p off_rel;
                  ptr_add b b3_p off_rel; ptr_add b b4_p off_rel; ptr_add b b5_p off_rel |] in
      for_u64 b (c64 b 0) nb (c64 b 16) (fun b0 ->
        let bend = min_u64 b (bin64 b B64Add b0 (c64 b 16)) nb in
        let c01_0 = vreg b (TStruct "b32_i32_t") in mov b c01_0 (b32_i32_zero b);
        let c23_0 = vreg b (TStruct "b32_i32_t") in mov b c23_0 (b32_i32_zero b);
        let c01_1 = vreg b (TStruct "b32_i32_t") in mov b c01_1 (b32_i32_zero b);
        let c23_1 = vreg b (TStruct "b32_i32_t") in mov b c23_1 (b32_i32_zero b);
        let c01_2 = vreg b (TStruct "b32_i32_t") in mov b c01_2 (b32_i32_zero b);
        let c23_2 = vreg b (TStruct "b32_i32_t") in mov b c23_2 (b32_i32_zero b);
        for_u64 b b0 bend (c64 b 1) (fun bi ->
          let wrp = ptr_add b wrel_tile (bin64 b B64Shl bi (c64 b 3)) in
          let wp = ptr_add b wi8_tile (bin64 b B64Shl bi (c64 b 7)) in
          let w0 = b256_load b wp in
          let w1 = b256_load b (ptr_add b wp (c64 b 32)) in
          let w2 = b256_load b (ptr_add b wp (c64 b 64)) in
          let w3 = b256_load b (ptr_add b wp (c64 b 96)) in
          let bi32 = bin64 b B64Shl bi (c64 b 5) in
          let step_pair p c01 c23 =
            let r0 = ld b WI16 (ptr_idx2 b xr.(p * 2) bi) 0 in
            let r1 = ld b WI16 (ptr_idx2 b xr.(p * 2 + 1) bi) 0 in
            let s00, s01, s02, s03 = mulhrs4 b wrp r0 in
            let s10, s11, s12, s13 = mulhrs4 b wrp r1 in
            let vx0 = b256_load b (ptr_add b xi.(p * 2) bi32) in
            let vx1 = b256_load b (ptr_add b xi.(p * 2 + 1) bi32) in
            mov b c01 (call b (TStruct "b32_i32_t") "ptlf_ext_isa_mac2x2_i8_b8"
              [c01; vx0; vx1; w0; w1; s00; s01; s10; s11]);
            mov b c23 (call b (TStruct "b32_i32_t") "ptlf_ext_isa_mac2x2_i8_b8"
              [c23; vx0; vx1; w2; w3; s02; s03; s12; s13])
          in
          step_pair 0 c01_0 c23_0;
          step_pair 1 c01_1 c23_1;
          step_pair 2 c01_2 c23_2);
        let acc_pair p c01 c23 =
          let acc_slot slot_idx src field_idx =
            let ptr = ptr_add b tot (c64 b (slot_idx * 32)) in
            let f = vreg b TB256 in
            ins b (IStructGet (f, src, "b32_i32_t", field_idx));
            b256_store b ptr (call b TB256 "ptlf_ext_isa_chunk_acc_b8" [b256_load b ptr; f; sh_chunk])
          in
          let base = p * 8 in
          acc_slot (base + 0) c01 0; acc_slot (base + 1) c01 1;
          acc_slot (base + 2) c23 0; acc_slot (base + 3) c23 1;
          acc_slot (base + 4) c01 2; acc_slot (base + 5) c01 3;
          acc_slot (base + 6) c23 2; acc_slot (base + 7) c23 3
        in
        acc_pair 0 c01_0 c23_0;
        acc_pair 1 c01_1 c23_1;
        acc_pair 2 c01_2 c23_2);
      for i = 0 to 23 do
        st b WI32 out_hsum (i * 4) (call b TI32 "ptlf_ext_isa_hsum8_shr3_b8" [b256_load b (ptr_add b tot (c64 b (i * 32)))])
      done;
      term b TRetVoid | _ -> assert false);

  (* 4. ptlf_q8_tile4x1_raw_i8_simd (intercepted by hand-coded AVX2/VNNI on x86-64) *)
  def_fn "ptlf_q8_tile4x1_raw_i8_simd"
    [("out_hsum", TPtr); ("wi8_tile", TPtr); ("wrel_tile", TPtr);
     ("xi8", TPtr); ("xrel", TPtr); ("nb", TI64); ("sh_chunk", TI32)] TVoid
    (fun b -> function [out_hsum; wi8_tile; wrel_tile; xi8; xrel; nb; sh_chunk] ->
      let tot0 = vreg b TB256 in mov b tot0 (b8_zero b);
      let tot1 = vreg b TB256 in mov b tot1 (b8_zero b);
      let tot2 = vreg b TB256 in mov b tot2 (b8_zero b);
      let tot3 = vreg b TB256 in mov b tot3 (b8_zero b);
      for_u64 b (c64 b 0) nb (c64 b 16) (fun b0 ->
        let bend = min_u64 b (bin64 b B64Add b0 (c64 b 16)) nb in
        let c0 = vreg b TB256 in mov b c0 (b8_zero b);
        let c1 = vreg b TB256 in mov b c1 (b8_zero b);
        let c2 = vreg b TB256 in mov b c2 (b8_zero b);
        let c3 = vreg b TB256 in mov b c3 (b8_zero b);
        for_u64 b b0 bend (c64 b 1) (fun bi ->
          let wrp = ptr_add b wrel_tile (bin64 b B64Shl bi (c64 b 3)) in
          let xr = ld b WI16 (ptr_idx2 b xrel bi) 0 in
          let s0, s1, s2, s3 = mulhrs4 b wrp xr in
          let wp = ptr_add b wi8_tile (bin64 b B64Shl bi (c64 b 7)) in
          let vx = b256_load b (ptr_add b xi8 (bin64 b B64Shl bi (c64 b 5))) in
          mov b c0 (call b TB256 "ptlf_ext_isa_mac_i8_b8" [c0; vx; b256_load b wp; s0]);
          mov b c1 (call b TB256 "ptlf_ext_isa_mac_i8_b8" [c1; vx; b256_load b (ptr_add b wp (c64 b 32)); s1]);
          mov b c2 (call b TB256 "ptlf_ext_isa_mac_i8_b8" [c2; vx; b256_load b (ptr_add b wp (c64 b 64)); s2]);
          mov b c3 (call b TB256 "ptlf_ext_isa_mac_i8_b8" [c3; vx; b256_load b (ptr_add b wp (c64 b 96)); s3]));
        mov b tot0 (call b TB256 "ptlf_ext_isa_chunk_acc_b8" [tot0; c0; sh_chunk]);
        mov b tot1 (call b TB256 "ptlf_ext_isa_chunk_acc_b8" [tot1; c1; sh_chunk]);
        mov b tot2 (call b TB256 "ptlf_ext_isa_chunk_acc_b8" [tot2; c2; sh_chunk]);
        mov b tot3 (call b TB256 "ptlf_ext_isa_chunk_acc_b8" [tot3; c3; sh_chunk]));
      st b WI32 out_hsum 0  (call b TI32 "ptlf_ext_isa_hsum8_shr3_b8" [tot0]);
      st b WI32 out_hsum 4  (call b TI32 "ptlf_ext_isa_hsum8_shr3_b8" [tot1]);
      st b WI32 out_hsum 8  (call b TI32 "ptlf_ext_isa_hsum8_shr3_b8" [tot2]);
      st b WI32 out_hsum 12 (call b TI32 "ptlf_ext_isa_hsum8_shr3_b8" [tot3]);
      term b TRetVoid | _ -> assert false);

  (* 5. ptlf_q8_tile4x2_poly_i16_simd *)
  def_fn "ptlf_q8_tile4x2_poly_i16_simd"
    [("out_hsum", TPtr); ("B", TI32); ("wu32_tile", TPtr); ("wrel_tile", TPtr);
     ("xi16_0", TPtr); ("xrel_0", TPtr); ("xi16_1", TPtr); ("xrel_1", TPtr);
     ("nb", TI64); ("sh_chunk", TI32)] TVoid
    (fun b -> function [out_hsum; _bb; wu32_tile; wrel_tile; xi16_0; xrel_0; xi16_1; xrel_1; nb; sh_chunk] ->
      let tot = alloca b 256 in
      zero_mem b tot (c64 b 256);
      for_u64 b (c64 b 0) nb (c64 b 2) (fun b0 ->
        let bend = min_u64 b (bin64 b B64Add b0 (c64 b 2)) nb in
        let c00 = vreg b TB256 in mov b c00 (b8_zero b);
        let c01 = vreg b TB256 in mov b c01 (b8_zero b);
        let c02 = vreg b TB256 in mov b c02 (b8_zero b);
        let c03 = vreg b TB256 in mov b c03 (b8_zero b);
        let c10 = vreg b TB256 in mov b c10 (b8_zero b);
        let c11 = vreg b TB256 in mov b c11 (b8_zero b);
        let c12 = vreg b TB256 in mov b c12 (b8_zero b);
        let c13 = vreg b TB256 in mov b c13 (b8_zero b);
        for_u64 b b0 bend (c64 b 1) (fun bi ->
          let wrp = ptr_add b wrel_tile (bin64 b B64Shl bi (c64 b 3)) in
          let xr0 = ld b WI16 (ptr_idx2 b xrel_0 bi) 0 in
          let xr1 = ld b WI16 (ptr_idx2 b xrel_1 bi) 0 in
          let s00, s01, s02, s03 = mulhrs4 b wrp xr0 in
          let s10, s11, s12, s13 = mulhrs4 b wrp xr1 in
          let wp = ptr_add b wu32_tile (bin64 b B64Mul bi (c64 b 176)) in
          let vx0 = load_b32_i16 b (ptr_add b xi16_0 (bin64 b B64Shl bi (c64 b 6))) in
          let vx1 = load_b32_i16 b (ptr_add b xi16_1 (bin64 b B64Shl bi (c64 b 6))) in
          let unpack_row off =
            let rp = ptr_add b wp (c64 b off) in
            call b (TStruct "b32_i16_t") "ptlf_ext_isa_unpack_m9_b32" [b256_load b rp; load_b8_m9_tail b rp]
          in
          let vw0 = unpack_row 0 in
          mov b c00 (call b TB256 "ptlf_ext_isa_mac_m9_b8" [c00; vx0; vw0; s00]);
          mov b c10 (call b TB256 "ptlf_ext_isa_mac_m9_b8" [c10; vx1; vw0; s10]);
          let vw1 = unpack_row 44 in
          mov b c01 (call b TB256 "ptlf_ext_isa_mac_m9_b8" [c01; vx0; vw1; s01]);
          mov b c11 (call b TB256 "ptlf_ext_isa_mac_m9_b8" [c11; vx1; vw1; s11]);
          let vw2 = unpack_row 88 in
          mov b c02 (call b TB256 "ptlf_ext_isa_mac_m9_b8" [c02; vx0; vw2; s02]);
          mov b c12 (call b TB256 "ptlf_ext_isa_mac_m9_b8" [c12; vx1; vw2; s12]);
          let vw3 = unpack_row 132 in
          mov b c03 (call b TB256 "ptlf_ext_isa_mac_m9_b8" [c03; vx0; vw3; s03]);
          mov b c13 (call b TB256 "ptlf_ext_isa_mac_m9_b8" [c13; vx1; vw3; s13]));
        let acc idx cv =
          let p = ptr_add b tot (c64 b (idx * 32)) in
          b256_store b p (call b TB256 "ptlf_ext_isa_chunk_acc_b8" [b256_load b p; cv; sh_chunk])
        in
        acc 0 c00; acc 1 c01; acc 2 c02; acc 3 c03;
        acc 4 c10; acc 5 c11; acc 6 c12; acc 7 c13);
      for i = 0 to 7 do
        st b WI32 out_hsum (i * 4) (call b TI32 "ptlf_ext_isa_hsum8_shr3_b8" [b256_load b (ptr_add b tot (c64 b (i * 32)))])
      done;
      term b TRetVoid | _ -> assert false);

  (* 6. ptlf_q8_tile4x1_poly_i16_simd *)
  def_fn "ptlf_q8_tile4x1_poly_i16_simd"
    [("out_hsum", TPtr); ("B", TI32); ("wu32_tile", TPtr); ("wrel_tile", TPtr);
     ("xi16", TPtr); ("xrel", TPtr); ("nb", TI64); ("sh_chunk", TI32)] TVoid
    (fun b -> function [out_hsum; _bb; wu32_tile; wrel_tile; xi16; xrel; nb; sh_chunk] ->
      let tot0 = vreg b TB256 in mov b tot0 (b8_zero b);
      let tot1 = vreg b TB256 in mov b tot1 (b8_zero b);
      let tot2 = vreg b TB256 in mov b tot2 (b8_zero b);
      let tot3 = vreg b TB256 in mov b tot3 (b8_zero b);
      for_u64 b (c64 b 0) nb (c64 b 2) (fun b0 ->
        let bend = min_u64 b (bin64 b B64Add b0 (c64 b 2)) nb in
        let c0 = vreg b TB256 in mov b c0 (b8_zero b);
        let c1 = vreg b TB256 in mov b c1 (b8_zero b);
        let c2 = vreg b TB256 in mov b c2 (b8_zero b);
        let c3 = vreg b TB256 in mov b c3 (b8_zero b);
        for_u64 b b0 bend (c64 b 1) (fun bi ->
          let wrp = ptr_add b wrel_tile (bin64 b B64Shl bi (c64 b 3)) in
          let xr = ld b WI16 (ptr_idx2 b xrel bi) 0 in
          let s0, s1, s2, s3 = mulhrs4 b wrp xr in
          let wp = ptr_add b wu32_tile (bin64 b B64Mul bi (c64 b 176)) in
          let vx = load_b32_i16 b (ptr_add b xi16 (bin64 b B64Shl bi (c64 b 6))) in
          let unpack_row off =
            let rp = ptr_add b wp (c64 b off) in
            call b (TStruct "b32_i16_t") "ptlf_ext_isa_unpack_m9_b32" [b256_load b rp; load_b8_m9_tail b rp]
          in
          mov b c0 (call b TB256 "ptlf_ext_isa_mac_m9_b8" [c0; vx; unpack_row 0; s0]);
          mov b c1 (call b TB256 "ptlf_ext_isa_mac_m9_b8" [c1; vx; unpack_row 44; s1]);
          mov b c2 (call b TB256 "ptlf_ext_isa_mac_m9_b8" [c2; vx; unpack_row 88; s2]);
          mov b c3 (call b TB256 "ptlf_ext_isa_mac_m9_b8" [c3; vx; unpack_row 132; s3]));
        mov b tot0 (call b TB256 "ptlf_ext_isa_chunk_acc_b8" [tot0; c0; sh_chunk]);
        mov b tot1 (call b TB256 "ptlf_ext_isa_chunk_acc_b8" [tot1; c1; sh_chunk]);
        mov b tot2 (call b TB256 "ptlf_ext_isa_chunk_acc_b8" [tot2; c2; sh_chunk]);
        mov b tot3 (call b TB256 "ptlf_ext_isa_chunk_acc_b8" [tot3; c3; sh_chunk]));
      st b WI32 out_hsum 0  (call b TI32 "ptlf_ext_isa_hsum8_shr3_b8" [tot0]);
      st b WI32 out_hsum 4  (call b TI32 "ptlf_ext_isa_hsum8_shr3_b8" [tot1]);
      st b WI32 out_hsum 8  (call b TI32 "ptlf_ext_isa_hsum8_shr3_b8" [tot2]);
      st b WI32 out_hsum 12 (call b TI32 "ptlf_ext_isa_hsum8_shr3_b8" [tot3]);
      term b TRetVoid | _ -> assert false);

  (* 7-12. ptlf_isa_tile4x{2,1}_{m7,m5,m3} *)
  emit_tile4x2_poly_i8 "ptlf_isa_tile4x2_m7" 32 load4_m7;
  emit_tile4x2_poly_i8 "ptlf_isa_tile4x2_m5" 28 load4_m5;
  emit_tile4x2_poly_i8 "ptlf_isa_tile4x2_m3" 16 load4_m3;
  emit_tile4x1_poly_i8 "ptlf_isa_tile4x1_m7" 32 load4_m7;
  emit_tile4x1_poly_i8 "ptlf_isa_tile4x1_m5" 28 load4_m5;
  emit_tile4x1_poly_i8 "ptlf_isa_tile4x1_m3" 16 load4_m3;

  (* 13. ptlf_q8_tile4x2_poly_i8_simd *)
  def_fn "ptlf_q8_tile4x2_poly_i8_simd"
    [("out_hsum", TPtr); ("B", TI32); ("wu32_tile", TPtr); ("wrel_tile", TPtr);
     ("xi8_0", TPtr); ("xrel_0", TPtr); ("xi8_1", TPtr); ("xrel_1", TPtr);
     ("nb", TI64); ("sh_chunk", TI32)] TVoid
    (fun b -> function [out_hsum; bb; wu32_tile; wrel_tile; xi8_0; xrel_0; xi8_1; xrel_1; nb; sh_chunk] ->
      let args = [out_hsum; wu32_tile; wrel_tile; xi8_0; xrel_0; xi8_1; xrel_1; nb; sh_chunk] in
      if_else b (bin b BCmpGe bb (c32 b 7))
        (fun () -> callv b "ptlf_isa_tile4x2_m7" args)
        (fun () ->
          if_else b (bin b BCmpGe bb (c32 b 5))
            (fun () -> callv b "ptlf_isa_tile4x2_m5" args)
            (fun () -> callv b "ptlf_isa_tile4x2_m3" args));
      term b TRetVoid | _ -> assert false);

  (* 14. ptlf_q8_tile4x1_poly_i8_simd *)
  def_fn "ptlf_q8_tile4x1_poly_i8_simd"
    [("out_hsum", TPtr); ("B", TI32); ("wu32_tile", TPtr); ("wrel_tile", TPtr);
     ("xi8", TPtr); ("xrel", TPtr); ("nb", TI64); ("sh_chunk", TI32)] TVoid
    (fun b -> function [out_hsum; bb; wu32_tile; wrel_tile; xi8; xrel; nb; sh_chunk] ->
      let args = [out_hsum; wu32_tile; wrel_tile; xi8; xrel; nb; sh_chunk] in
      if_else b (bin b BCmpGe bb (c32 b 7))
        (fun () -> callv b "ptlf_isa_tile4x1_m7" args)
        (fun () ->
          if_else b (bin b BCmpGe bb (c32 b 5))
            (fun () -> callv b "ptlf_isa_tile4x1_m5" args)
            (fun () -> callv b "ptlf_isa_tile4x1_m3" args));
      term b TRetVoid | _ -> assert false);

  (* 15. ptlf_isa_amx_u8_bias128_b32 *)
  def_fn "ptlf_isa_amx_u8_bias128_b32" [("dst32", TPtr); ("src32", TPtr)] TVoid
    (fun b -> function [dst32; src32] ->
      let v = call b TB256 "ptlf_ext_isa_amx_u8_bias_b32" [b256_load b src32] in
      b256_store b dst32 v;
      term b TRetVoid | _ -> assert false);

  (* 16. ptlf_isa_amx_pack_b16_k32 *)
  def_fn "ptlf_isa_amx_pack_b16_k32"
    [("dst512", TPtr); ("wsum128", TPtr); ("r0_3", TPtr); ("r4_7", TPtr); ("r8_11", TPtr); ("r12_15", TPtr)] TVoid
    (fun b -> function [dst512; wsum128; r0_3; r4_7; r8_11; r12_15] ->
      let grps = [r0_3; r4_7; r8_11; r12_15] in
      List.iteri (fun g rg ->
        for ri = 0 to 3 do
          let n = g * 4 + ri in
          let row = ptr_add b rg (c64 b (ri * 32)) in
          let ws = call b TI32 "ptlf_ext_isa_amx_wsum128_b32" [b256_load b row] in
          st b WI32 wsum128 (n * 4) ws;
          for_i32 b (c32 b 0) (c32 b 8) (c32 b 1) (fun kd ->
            for j = 0 to 3 do
              let off = call b TI32 "ptlf_ext_amx_vnni_off" [kd; c32 b n; c32 b j] in
              let src_off = bin b BAdd (bin b BLsl kd (c32 b 2)) (c32 b j) in
              let byte_v = ld b WI8 (ptr_add b row (i32_to_i64z b src_off)) 0 in
              st b WU8 (ptr_add b dst512 (i32_to_i64z b off)) 0 byte_v
            done)
        done) grps;
      term b TRetVoid | _ -> assert false);

  (* 17a. ptlf_amx_cfg_16x16 (loads palette-1 tilecfg once per GEMM/FFN) *)
  def_fn "ptlf_amx_cfg_16x16" [] TVoid (fun b _ ->
    let cfg = alloca b 64 in
    zero_mem b cfg (c64 b 64);
    st b WU8 cfg 0 (c32 b 1);
    st b WI16 cfg 16 (c32 b 64);
    st b WI16 cfg 18 (c32 b 32);
    st b WI16 cfg 20 (c32 b 64);
    st b WU8 cfg 48 (c32 b 16);
    st b WU8 cfg 49 (c32 b 16);
    st b WU8 cfg 50 (c32 b 8);
    ignore (call b TVoid "ptlf_mc_amx_ldtilecfg" [cfg]);
    term b TRetVoid);

  (* 17b. ptlf_isa_amx_gemm_16x16_cfgd (assumes ldtilecfg already loaded when isa_active_id == 4) *)
  def_fn "ptlf_isa_amx_gemm_16x16_cfgd"
    [("out_hsum", TPtr); ("a_u8_panel", TPtr); ("a_rel_panel", TPtr);
     ("b_amx_panel", TPtr); ("b_wsum128_panel", TPtr); ("b_rel_panel", TPtr);
     ("nb", TI64); ("sh_chunk", TI32)] TVoid
    (fun b -> function [out_hsum; a_u8_panel; a_rel_panel; b_amx_panel; b_wsum128_panel; b_rel_panel; nb; sh_chunk] ->
      let tot = alloca b 1024 in
      zero_mem b tot (c64 b 1024);
      let c_buf = alloca b 1024 in
      let dot_mat = alloca b 1024 in
      let dot16 = alloca b 64 in
      let use_hw_amx = bin b BCmpEq (call b TI32 "ptlf_mc_isa_active_id" []) (c32 b 4) in
      for_u64 b (c64 b 0) nb (c64 b 16) (fun b0 ->
        let bend = min_u64 b (bin64 b B64Add b0 (c64 b 16)) nb in
        zero_mem b c_buf (c64 b 1024);
        for_u64 b b0 bend (c64 b 1) (fun bi ->
          let ablk = ptr_add b a_u8_panel (bin64 b B64Shl bi (c64 b 9)) in
          let bblk = ptr_add b b_amx_panel (bin64 b B64Shl bi (c64 b 9)) in
          let wsp = ptr_add b b_wsum128_panel (bin64 b B64Shl bi (c64 b 6)) in
          let ws_lo = b256_load b wsp in
          let ws_hi = b256_load b (ptr_add b wsp (c64 b 32)) in
          let wrel = ptr_add b b_rel_panel (bin64 b B64Shl bi (c64 b 5)) in
          let wrel_v = b256_load b wrel in
          let arel = ptr_add b a_rel_panel (bin64 b B64Shl bi (c64 b 5)) in
          if_then b use_hw_amx (fun () ->
            ignore (call b TVoid "ptlf_mc_amx_gemm_16x16" [dot_mat; c64 b 64; ablk; c64 b 32; bblk; c64 b 64]));
          for_i32 b (c32 b 0) (c32 b 16) (c32 b 1) (fun m ->
            let dot_row = vreg b TPtr in
            if_else b use_hw_amx
              (fun () -> mov b dot_row (ptr_add b dot_mat (i32_to_i64z b (bin b BLsl m (c32 b 6)))))
              (fun () ->
                let am = ptr_add b ablk (i32_to_i64z b (bin b BLsl m (c32 b 5))) in
                for_i32 b (c32 b 0) (c32 b 16) (c32 b 1) (fun n ->
                  let ud = vreg b TI32 in mov b ud (c32 b 0);
                  for_i32 b (c32 b 0) (c32 b 8) (c32 b 1) (fun kd ->
                    for j = 0 to 3 do
                      let a_off = bin b BAdd (bin b BLsl kd (c32 b 2)) (c32 b j) in
                      let b_off = call b TI32 "ptlf_ext_amx_vnni_off" [kd; n; c32 b j] in
                      let av = ld b WU8 (ptr_add b am (i32_to_i64z b a_off)) 0 in
                      let bv = ld b WI8 (ptr_add b bblk (i32_to_i64z b b_off)) 0 in
                      mov b ud (bin b BAdd ud (bin b BMul av bv))
                    done);
                  st b WI32 (ptr_idx4 b dot16 (i32_to_i64z b n)) 0 ud);
                mov b dot_row dot16);
            let arm = ld b WI16 (ptr_idx2 b arel (i32_to_i64z b m)) 0 in
            let sc16_v = call b TB256 "ptlf_isa_b16_mulhrs_bcast" [wrel_v; arm] in
            let sc_lo = call b TB256 "ptlf_isa_b8_lo_s16" [sc16_v] in
            let sc_hi = call b TB256 "ptlf_isa_b8_hi_s16" [sc16_v] in
            let cm_p = ptr_add b c_buf (i32_to_i64z b (bin b BLsl m (c32 b 6))) in
            let cm_lo = call b TB256 "ptlf_ext_isa_amx_epilogue_b8"
              [b256_load b cm_p; b256_load b dot_row; ws_lo; sc_lo] in
            let cm_hi = call b TB256 "ptlf_ext_isa_amx_epilogue_b8"
              [b256_load b (ptr_add b cm_p (c64 b 32)); b256_load b (ptr_add b dot_row (c64 b 32));
               ws_hi; sc_hi] in
            b256_store b cm_p cm_lo;
            b256_store b (ptr_add b cm_p (c64 b 32)) cm_hi));
        for_i32 b (c32 b 0) (c32 b 32) (c32 b 1) (fun s ->
          let off = i32_to_i64z b (bin b BLsl s (c32 b 5)) in
          let tp = ptr_add b tot off in
          let cp = ptr_add b c_buf off in
          b256_store b tp (call b TB256 "ptlf_ext_isa_chunk_acc_b8" [b256_load b tp; b256_load b cp; sh_chunk])));
      for_i32 b (c32 b 0) (c32 b 32) (c32 b 1) (fun s ->
        let off = i32_to_i64z b (bin b BLsl s (c32 b 5)) in
        b256_store b (ptr_add b out_hsum off) (b256_load b (ptr_add b tot off)));
      term b TRetVoid | _ -> assert false);

  (* 17. ptlf_isa_amx_gemm_16x16_fallback (standalone entry: configures & releases AMX tiles) *)
  def_fn "ptlf_isa_amx_gemm_16x16_fallback"
    [("out_hsum", TPtr); ("a_u8_panel", TPtr); ("a_rel_panel", TPtr);
     ("b_amx_panel", TPtr); ("b_wsum128_panel", TPtr); ("b_rel_panel", TPtr);
     ("nb", TI64); ("sh_chunk", TI32)] TVoid
    (fun b -> function [out_hsum; a_u8_panel; a_rel_panel; b_amx_panel; b_wsum128_panel; b_rel_panel; nb; sh_chunk] ->
      let use_hw_amx = bin b BCmpEq (call b TI32 "ptlf_mc_isa_active_id" []) (c32 b 4) in
      if_then b use_hw_amx (fun () -> ignore (call b TVoid "ptlf_amx_cfg_16x16" []));
      ignore (call b TVoid "ptlf_isa_amx_gemm_16x16_cfgd"
        [out_hsum; a_u8_panel; a_rel_panel; b_amx_panel; b_wsum128_panel; b_rel_panel; nb; sh_chunk]);
      if_then b use_hw_amx (fun () -> ignore (call b TVoid "ptlf_mc_amx_tilerelease" []));
      term b TRetVoid | _ -> assert false);

  (* 18. ptlf_isa_amx_gemv_16x1_fallback *)
  def_fn "ptlf_isa_amx_gemv_16x1_fallback"
    [("out_hsum", TPtr); ("a_u8", TPtr); ("a_rel", TPtr);
     ("b_amx_panel", TPtr); ("b_wsum128_panel", TPtr); ("b_rel_panel", TPtr);
     ("nb", TI64); ("sh_chunk", TI32)] TVoid
    (fun b -> function [out_hsum; a_u8; a_rel; b_amx_panel; b_wsum128_panel; b_rel_panel; nb; sh_chunk] ->
      let tot_lo = vreg b TB256 in mov b tot_lo (b8_zero b);
      let tot_hi = vreg b TB256 in mov b tot_hi (b8_zero b);
      let dot16 = alloca b 64 in
      let sc16 = alloca b 64 in
      for_u64 b (c64 b 0) nb (c64 b 16) (fun b0 ->
        let bend = min_u64 b (bin64 b B64Add b0 (c64 b 16)) nb in
        let c_lo = vreg b TB256 in mov b c_lo (b8_zero b);
        let c_hi = vreg b TB256 in mov b c_hi (b8_zero b);
        for_u64 b b0 bend (c64 b 1) (fun bi ->
          let ablk = ptr_add b a_u8 (bin64 b B64Shl bi (c64 b 5)) in
          let bblk = ptr_add b b_amx_panel (bin64 b B64Shl bi (c64 b 9)) in
          for_i32 b (c32 b 0) (c32 b 16) (c32 b 1) (fun n ->
            let ud = vreg b TI32 in mov b ud (c32 b 0);
            for_i32 b (c32 b 0) (c32 b 8) (c32 b 1) (fun kd ->
              for j = 0 to 3 do
                let a_off = bin b BAdd (bin b BLsl kd (c32 b 2)) (c32 b j) in
                let b_off = call b TI32 "ptlf_ext_amx_vnni_off" [kd; n; c32 b j] in
                let av = ld b WU8 (ptr_add b ablk (i32_to_i64z b a_off)) 0 in
                let bv = ld b WI8 (ptr_add b bblk (i32_to_i64z b b_off)) 0 in
                mov b ud (bin b BAdd ud (bin b BMul av bv))
              done);
            st b WI32 (ptr_idx4 b dot16 (i32_to_i64z b n)) 0 ud);
          let wsp = ptr_add b b_wsum128_panel (bin64 b B64Shl bi (c64 b 6)) in
          let ws_lo = b256_load b wsp in
          let ws_hi = b256_load b (ptr_add b wsp (c64 b 32)) in
          let brel = ptr_add b b_rel_panel (bin64 b B64Shl bi (c64 b 5)) in
          let ar = ld b WI16 (ptr_idx2 b a_rel bi) 0 in
          for_i32 b (c32 b 0) (c32 b 16) (c32 b 1) (fun n ->
            let br = ld b WI16 (ptr_idx2 b brel (i32_to_i64z b n)) 0 in
            st b WI32 (ptr_idx4 b sc16 (i32_to_i64z b n)) 0 (call b TI32 "ptlf_ext_m_mulhrs_s16" [br; ar]));
          mov b c_lo (call b TB256 "ptlf_ext_isa_amx_epilogue_b8"
            [c_lo; b256_load b dot16; ws_lo; b256_load b sc16]);
          mov b c_hi (call b TB256 "ptlf_ext_isa_amx_epilogue_b8"
            [c_hi; b256_load b (ptr_add b dot16 (c64 b 32)); ws_hi; b256_load b (ptr_add b sc16 (c64 b 32))]));
        mov b tot_lo (call b TB256 "ptlf_ext_isa_chunk_acc_b8" [tot_lo; c_lo; sh_chunk]);
        mov b tot_hi (call b TB256 "ptlf_ext_isa_chunk_acc_b8" [tot_hi; c_hi; sh_chunk]));
      b256_store b out_hsum tot_lo;
      b256_store b (ptr_add b out_hsum (c64 b 32)) tot_hi;
      term b TRetVoid | _ -> assert false);

  (* 19. ptlf_isa_m2_bitnet_pack_tile4 *)
  def_fn "ptlf_isa_m2_bitnet_pack_tile4" [("bp_tile", TPtr); ("w_tile4", TPtr); ("nb", TI64)] TVoid
    (fun b -> function [bp_tile; w_tile4; nb] ->
      for_u64 b (c64 b 0) nb (c64 b 1) (fun bi ->
        let wp = ptr_add b w_tile4 (bin64 b B64Shl bi (c64 b 7)) in
        let dst = ptr_add b bp_tile (bin64 b B64Mul bi (c64 b 48)) in
        for ri = 0 to 3 do
          let row = ptr_add b wp (c64 b (ri * 32)) in
          let ms = vreg b TI32 in mov b ms (c32 b 0);
          let m1 = vreg b TI32 in mov b m1 (c32 b 0);
          let m0 = vreg b TI32 in mov b m0 (c32 b 0);
          for_i32 b (c32 b 0) (c32 b 32) (c32 b 1) (fun i ->
            let w = ld b WI8 (ptr_add b row (i32_to_i64z b i)) 0 in
            let bit = bin b BLsl (c32 b 1) i in
            if_then b (bin b BCmpNe (call b TI32 "ptlf_ext_m2_bitnet_sign_bit" [w]) (c32 b 0)) (fun () ->
              mov b ms (bin b BOr ms bit));
            if_then b (bin b BCmpNe (call b TI32 "ptlf_ext_m2_bitnet_b1_bit" [w]) (c32 b 0)) (fun () ->
              mov b m1 (bin b BOr m1 bit));
            if_then b (bin b BCmpNe (call b TI32 "ptlf_ext_m2_bitnet_b0_bit" [w]) (c32 b 0)) (fun () ->
              mov b m0 (bin b BOr m0 bit)));
          st b WI32 dst ((ri * 3 + 0) * 4) ms;
          st b WI32 dst ((ri * 3 + 1) * 4) m1;
          st b WI32 dst ((ri * 3 + 2) * 4) m0
        done);
      term b TRetVoid | _ -> assert false);

  (* 20. ptlf_isa_m2_bitnet_gemv_4x1_fallback *)
  def_fn "ptlf_isa_m2_bitnet_gemv_4x1_fallback"
    [("out_hsum", TPtr); ("bp_tile", TPtr); ("wrel_tile", TPtr);
     ("xi8", TPtr); ("xrel", TPtr); ("nb", TI64); ("sh_chunk", TI32)] TVoid
    (fun b -> function [out_hsum; bp_tile; wrel_tile; xi8; xrel; nb; sh_chunk] ->
      let tot = alloca b 16 in
      for ri = 0 to 3 do st b WI32 tot (ri * 4) (c32 b 0) done;
      let sh = vreg b TI32 in mov b sh sh_chunk;
      if_then b (bin b BCmpLe sh (c32 b 0)) (fun () -> mov b sh (c32 b 0));
      if_then b (bin b BCmpGe sh (c32 b 31)) (fun () -> mov b sh (c32 b 31));
      let cv = alloca b 16 in
      for_u64 b (c64 b 0) nb (c64 b 16) (fun b0 ->
        let bend = min_u64 b (bin64 b B64Add b0 (c64 b 16)) nb in
        for ri = 0 to 3 do st b WI32 cv (ri * 4) (c32 b 0) done;
        for_u64 b b0 bend (c64 b 1) (fun bi ->
          let xb = ptr_add b xi8 (bin64 b B64Shl bi (c64 b 5)) in
          let bp = ptr_add b bp_tile (bin64 b B64Mul bi (c64 b 48)) in
          let wrp = ptr_add b wrel_tile (bin64 b B64Shl bi (c64 b 3)) in
          let xr = ld b WI16 (ptr_idx2 b xrel bi) 0 in
          let s0, s1, s2, s3 = mulhrs4 b wrp xr in
          let scs = [s0; s1; s2; s3] in
          List.iteri (fun ri sci ->
            let ms = ld b WI32 bp ((ri * 3 + 0) * 4) in
            let m1 = ld b WI32 bp ((ri * 3 + 1) * 4) in
            let m0 = ld b WI32 bp ((ri * 3 + 2) * 4) in
            let sum1 = vreg b TI32 in mov b sum1 (c32 b 0);
            let sum0 = vreg b TI32 in mov b sum0 (c32 b 0);
            for_i32 b (c32 b 0) (c32 b 32) (c32 b 1) (fun i ->
              let xv = ld b WI8 (ptr_add b xb (i32_to_i64z b i)) 0 in
              let sx = vreg b TI32 in
              if_else b (bin b BAnd (bin b BU32Shr ms i) (c32 b 1))
                (fun () -> mov b sx (unop b UNeg xv))
                (fun () -> mov b sx xv);
              if_then b (bin b BAnd (bin b BU32Shr m1 i) (c32 b 1)) (fun () ->
                mov b sum1 (bin b BAdd sum1 sx));
              if_then b (bin b BAnd (bin b BU32Shr m0 i) (c32 b 1)) (fun () ->
                mov b sum0 (bin b BAdd sum0 sx)));
            let dot = bin b BAdd (bin b BLsl sum1 (c32 b 1)) sum0 in
            let cur = ld b WI32 cv (ri * 4) in
            st b WI32 cv (ri * 4) (call b TI32 "ptlf_ext_m2_bitnet_epilogue" [cur; dot; sci])) scs);
        for ri = 0 to 3 do
          let t = ld b WI32 tot (ri * 4) in
          let c_r = ld b WI32 cv (ri * 4) in
          st b WI32 tot (ri * 4) (bin b BAdd t (bin b BAsr c_r sh))
        done);
      for ri = 0 to 3 do
        st b WI32 out_hsum (ri * 4) (ld b WI32 tot (ri * 4))
      done;
      term b TRetVoid | _ -> assert false);

  (* 21. ptlf_isa_swar2_pack_tile4_i16 *)
  def_fn "ptlf_isa_swar2_pack_tile4_i16"
    [("dst_tile", TPtr); ("w_tile4", TPtr); ("nb", TI64); ("g", TI32)] TVoid
    (fun b -> function [dst_tile; w_tile4; nb; g] ->
      for_u64 b (c64 b 0) nb (c64 b 1) (fun bi ->
        let wb = ptr_add b w_tile4 (bin64 b B64Shl bi (c64 b 7)) in
        let db = ptr_add b dst_tile (bin64 b B64Shl bi (c64 b 7)) in
        for_u64 b (c64 b 0) (c64 b 32) (c64 b 1) (fun i ->
          let w0 = ld b WI8 (ptr_add b wb i) 0 in
          let w1 = ld b WI8 (ptr_add b wb (bin64 b B64Add i (c64 b 32))) 0 in
          let w2 = ld b WI8 (ptr_add b wb (bin64 b B64Add i (c64 b 64))) 0 in
          let w3 = ld b WI8 (ptr_add b wb (bin64 b B64Add i (c64 b 96))) 0 in
          st b WI16 (ptr_idx2 b db i) 0 (call b TI32 "ptlf_ext_swar2_row_pack" [g; w0; w1]);
          st b WI16 (ptr_idx2 b db (bin64 b B64Add i (c64 b 32))) 0 (call b TI32 "ptlf_ext_swar2_row_pack" [g; w2; w3])));
      term b TRetVoid | _ -> assert false);

  (* 22. ptlf_isa_swar2_pack_tile4_i32 *)
  def_fn "ptlf_isa_swar2_pack_tile4_i32"
    [("dst_tile", TPtr); ("w_tile4", TPtr); ("nb", TI64)] TVoid
    (fun b -> function [dst_tile; w_tile4; nb] ->
      for_u64 b (c64 b 0) nb (c64 b 1) (fun bi ->
        let wb = ptr_add b w_tile4 (bin64 b B64Shl bi (c64 b 7)) in
        let db = ptr_add b dst_tile (bin64 b B64Shl bi (c64 b 8)) in
        for_u64 b (c64 b 0) (c64 b 32) (c64 b 1) (fun i ->
          let w0 = ld b WI8 (ptr_add b wb i) 0 in
          let w1 = ld b WI8 (ptr_add b wb (bin64 b B64Add i (c64 b 32))) 0 in
          let w2 = ld b WI8 (ptr_add b wb (bin64 b B64Add i (c64 b 64))) 0 in
          let w3 = ld b WI8 (ptr_add b wb (bin64 b B64Add i (c64 b 96))) 0 in
          st b WI32 (ptr_idx4 b db i) 0 (call b TI32 "ptlf_ext_swar2_row_pack" [c32 b 14; w0; w1]);
          st b WI32 (ptr_idx4 b db (bin64 b B64Add i (c64 b 32))) 0 (call b TI32 "ptlf_ext_swar2_row_pack" [c32 b 14; w2; w3])));
      term b TRetVoid | _ -> assert false);

  (* 23. ptlf_q8_tile4x1_swar2_i16_simd *)
  def_fn "ptlf_q8_tile4x1_swar2_i16_simd"
    [("out_hsum", TPtr); ("B", TI32); ("swar2_tile", TPtr); ("wrel_tile", TPtr);
     ("xi8", TPtr); ("xrel", TPtr); ("nb", TI64); ("sh_chunk", TI32)] TVoid
    (fun b -> function [out_hsum; bb; swar2_tile; wrel_tile; xi8; xrel; nb; sh_chunk] ->
      let tot0 = vreg b TB256 in mov b tot0 (b8_zero b);
      let tot1 = vreg b TB256 in mov b tot1 (b8_zero b);
      let tot2 = vreg b TB256 in mov b tot2 (b8_zero b);
      let tot3 = vreg b TB256 in mov b tot3 (b8_zero b);
      let is_m2 = bin b BCmpLe bb (c32 b 2) in
      for_u64 b (c64 b 0) nb (c64 b 16) (fun b0 ->
        let bend = min_u64 b (bin64 b B64Add b0 (c64 b 16)) nb in
        let c01 = vreg b (TStruct "b8_pair_t") in mov b c01 (b8_pair_zero b);
        let c23 = vreg b (TStruct "b8_pair_t") in mov b c23 (b8_pair_zero b);
        for_u64 b b0 bend (c64 b 1) (fun bi ->
          let wrp = ptr_add b wrel_tile (bin64 b B64Shl bi (c64 b 3)) in
          let xr = ld b WI16 (ptr_idx2 b xrel bi) 0 in
          let s0, s1, s2, s3 = mulhrs4 b wrp xr in
          let vx = load_b32_i16_from_i8 b (ptr_add b xi8 (bin64 b B64Shl bi (c64 b 5))) in
          let wp = ptr_add b swar2_tile (bin64 b B64Shl bi (c64 b 7)) in
          let w01 = load_b32_i16 b wp in
          let w23 = load_b32_i16 b (ptr_add b wp (c64 b 64)) in
          if_else b is_m2
            (fun () ->
              mov b c01 (call b (TStruct "b8_pair_t") "ptlf_ext_isa_swar2_mac2_m2_b8" [c01; vx; w01; s0; s1]);
              mov b c23 (call b (TStruct "b8_pair_t") "ptlf_ext_isa_swar2_mac2_m2_b8" [c23; vx; w23; s2; s3]))
            (fun () ->
              mov b c01 (call b (TStruct "b8_pair_t") "ptlf_ext_isa_swar2_mac2_m3_b8" [c01; vx; w01; s0; s1]);
              mov b c23 (call b (TStruct "b8_pair_t") "ptlf_ext_isa_swar2_mac2_m3_b8" [c23; vx; w23; s2; s3])));
        let f0 = vreg b TB256 and f1 = vreg b TB256 and f2 = vreg b TB256 and f3 = vreg b TB256 in
        ins b (IStructGet (f0, c01, "b8_pair_t", 0));
        ins b (IStructGet (f1, c01, "b8_pair_t", 1));
        ins b (IStructGet (f2, c23, "b8_pair_t", 0));
        ins b (IStructGet (f3, c23, "b8_pair_t", 1));
        mov b tot0 (call b TB256 "ptlf_ext_isa_chunk_acc_b8" [tot0; f0; sh_chunk]);
        mov b tot1 (call b TB256 "ptlf_ext_isa_chunk_acc_b8" [tot1; f1; sh_chunk]);
        mov b tot2 (call b TB256 "ptlf_ext_isa_chunk_acc_b8" [tot2; f2; sh_chunk]);
        mov b tot3 (call b TB256 "ptlf_ext_isa_chunk_acc_b8" [tot3; f3; sh_chunk]));
      st b WI32 out_hsum 0  (call b TI32 "ptlf_ext_isa_hsum8_shr3_b8" [tot0]);
      st b WI32 out_hsum 4  (call b TI32 "ptlf_ext_isa_hsum8_shr3_b8" [tot1]);
      st b WI32 out_hsum 8  (call b TI32 "ptlf_ext_isa_hsum8_shr3_b8" [tot2]);
      st b WI32 out_hsum 12 (call b TI32 "ptlf_ext_isa_hsum8_shr3_b8" [tot3]);
      term b TRetVoid | _ -> assert false);

  (* 24. ptlf_q8_tile4x2_swar2_i16_simd *)
  def_fn "ptlf_q8_tile4x2_swar2_i16_simd"
    [("out_hsum", TPtr); ("B", TI32); ("swar2_tile", TPtr); ("wrel_tile", TPtr);
     ("xi8_0", TPtr); ("xrel_0", TPtr); ("xi8_1", TPtr); ("xrel_1", TPtr);
     ("nb", TI64); ("sh_chunk", TI32)] TVoid
    (fun b -> function [out_hsum; bb; swar2_tile; wrel_tile; xi8_0; xrel_0; xi8_1; xrel_1; nb; sh_chunk] ->
      let tot = alloca b 256 in
      zero_mem b tot (c64 b 256);
      let is_m2 = bin b BCmpLe bb (c32 b 2) in
      for_u64 b (c64 b 0) nb (c64 b 16) (fun b0 ->
        let bend = min_u64 b (bin64 b B64Add b0 (c64 b 16)) nb in
        let c0_01 = vreg b (TStruct "b8_pair_t") in mov b c0_01 (b8_pair_zero b);
        let c0_23 = vreg b (TStruct "b8_pair_t") in mov b c0_23 (b8_pair_zero b);
        let c1_01 = vreg b (TStruct "b8_pair_t") in mov b c1_01 (b8_pair_zero b);
        let c1_23 = vreg b (TStruct "b8_pair_t") in mov b c1_23 (b8_pair_zero b);
        for_u64 b b0 bend (c64 b 1) (fun bi ->
          let wrp = ptr_add b wrel_tile (bin64 b B64Shl bi (c64 b 3)) in
          let xr0 = ld b WI16 (ptr_idx2 b xrel_0 bi) 0 in
          let xr1 = ld b WI16 (ptr_idx2 b xrel_1 bi) 0 in
          let s00, s01, s02, s03 = mulhrs4 b wrp xr0 in
          let s10, s11, s12, s13 = mulhrs4 b wrp xr1 in
          let vx0 = load_b32_i16_from_i8 b (ptr_add b xi8_0 (bin64 b B64Shl bi (c64 b 5))) in
          let vx1 = load_b32_i16_from_i8 b (ptr_add b xi8_1 (bin64 b B64Shl bi (c64 b 5))) in
          let wp = ptr_add b swar2_tile (bin64 b B64Shl bi (c64 b 7)) in
          let w01 = load_b32_i16 b wp in
          let w23 = load_b32_i16 b (ptr_add b wp (c64 b 64)) in
          if_else b is_m2
            (fun () ->
              mov b c0_01 (call b (TStruct "b8_pair_t") "ptlf_ext_isa_swar2_mac2_m2_b8" [c0_01; vx0; w01; s00; s01]);
              mov b c1_01 (call b (TStruct "b8_pair_t") "ptlf_ext_isa_swar2_mac2_m2_b8" [c1_01; vx1; w01; s10; s11]);
              mov b c0_23 (call b (TStruct "b8_pair_t") "ptlf_ext_isa_swar2_mac2_m2_b8" [c0_23; vx0; w23; s02; s03]);
              mov b c1_23 (call b (TStruct "b8_pair_t") "ptlf_ext_isa_swar2_mac2_m2_b8" [c1_23; vx1; w23; s12; s13]))
            (fun () ->
              mov b c0_01 (call b (TStruct "b8_pair_t") "ptlf_ext_isa_swar2_mac2_m3_b8" [c0_01; vx0; w01; s00; s01]);
              mov b c1_01 (call b (TStruct "b8_pair_t") "ptlf_ext_isa_swar2_mac2_m3_b8" [c1_01; vx1; w01; s10; s11]);
              mov b c0_23 (call b (TStruct "b8_pair_t") "ptlf_ext_isa_swar2_mac2_m3_b8" [c0_23; vx0; w23; s02; s03]);
              mov b c1_23 (call b (TStruct "b8_pair_t") "ptlf_ext_isa_swar2_mac2_m3_b8" [c1_23; vx1; w23; s12; s13])));
        let acc_pair base_idx pr =
          let f0 = vreg b TB256 and f1 = vreg b TB256 in
          ins b (IStructGet (f0, pr, "b8_pair_t", 0));
          ins b (IStructGet (f1, pr, "b8_pair_t", 1));
          let p0 = ptr_add b tot (c64 b (base_idx * 32)) in
          let p1 = ptr_add b tot (c64 b ((base_idx + 1) * 32)) in
          b256_store b p0 (call b TB256 "ptlf_ext_isa_chunk_acc_b8" [b256_load b p0; f0; sh_chunk]);
          b256_store b p1 (call b TB256 "ptlf_ext_isa_chunk_acc_b8" [b256_load b p1; f1; sh_chunk])
        in
        acc_pair 0 c0_01; acc_pair 2 c0_23; acc_pair 4 c1_01; acc_pair 6 c1_23);
      for i = 0 to 7 do
        st b WI32 out_hsum (i * 4) (call b TI32 "ptlf_ext_isa_hsum8_shr3_b8" [b256_load b (ptr_add b tot (c64 b (i * 32)))])
      done;
      term b TRetVoid | _ -> assert false);

  (* 25. ptlf_q8_tile4x1_swar2_m5_simd *)
  def_fn "ptlf_q8_tile4x1_swar2_m5_simd"
    [("out_hsum", TPtr); ("swar2_tile", TPtr); ("wrel_tile", TPtr);
     ("xi8", TPtr); ("xrel", TPtr); ("nb", TI64); ("sh_chunk", TI32)] TVoid
    (fun b -> function [out_hsum; swar2_tile; wrel_tile; xi8; xrel; nb; sh_chunk] ->
      let tot0 = vreg b TB256 in mov b tot0 (b8_zero b);
      let tot1 = vreg b TB256 in mov b tot1 (b8_zero b);
      let tot2 = vreg b TB256 in mov b tot2 (b8_zero b);
      let tot3 = vreg b TB256 in mov b tot3 (b8_zero b);
      for_u64 b (c64 b 0) nb (c64 b 16) (fun b0 ->
        let bend = min_u64 b (bin64 b B64Add b0 (c64 b 16)) nb in
        let c01 = vreg b (TStruct "b8_pair_t") in mov b c01 (b8_pair_zero b);
        let c23 = vreg b (TStruct "b8_pair_t") in mov b c23 (b8_pair_zero b);
        for_u64 b b0 bend (c64 b 1) (fun bi ->
          let wrp = ptr_add b wrel_tile (bin64 b B64Shl bi (c64 b 3)) in
          let xr = ld b WI16 (ptr_idx2 b xrel bi) 0 in
          let s0, s1, s2, s3 = mulhrs4 b wrp xr in
          let vx = load_b32_i16_from_i8 b (ptr_add b xi8 (bin64 b B64Shl bi (c64 b 5))) in
          let wp = ptr_add b swar2_tile (bin64 b B64Shl bi (c64 b 8)) in
          let w01 = load_b32_i32 b wp in
          let w23 = load_b32_i32 b (ptr_add b wp (c64 b 128)) in
          mov b c01 (call b (TStruct "b8_pair_t") "ptlf_ext_isa_swar2_mac2_m5_b8" [c01; vx; w01; s0; s1]);
          mov b c23 (call b (TStruct "b8_pair_t") "ptlf_ext_isa_swar2_mac2_m5_b8" [c23; vx; w23; s2; s3]));
        let f0 = vreg b TB256 and f1 = vreg b TB256 and f2 = vreg b TB256 and f3 = vreg b TB256 in
        ins b (IStructGet (f0, c01, "b8_pair_t", 0));
        ins b (IStructGet (f1, c01, "b8_pair_t", 1));
        ins b (IStructGet (f2, c23, "b8_pair_t", 0));
        ins b (IStructGet (f3, c23, "b8_pair_t", 1));
        mov b tot0 (call b TB256 "ptlf_ext_isa_chunk_acc_b8" [tot0; f0; sh_chunk]);
        mov b tot1 (call b TB256 "ptlf_ext_isa_chunk_acc_b8" [tot1; f1; sh_chunk]);
        mov b tot2 (call b TB256 "ptlf_ext_isa_chunk_acc_b8" [tot2; f2; sh_chunk]);
        mov b tot3 (call b TB256 "ptlf_ext_isa_chunk_acc_b8" [tot3; f3; sh_chunk]));
      st b WI32 out_hsum 0  (call b TI32 "ptlf_ext_isa_hsum8_shr3_b8" [tot0]);
      st b WI32 out_hsum 4  (call b TI32 "ptlf_ext_isa_hsum8_shr3_b8" [tot1]);
      st b WI32 out_hsum 8  (call b TI32 "ptlf_ext_isa_hsum8_shr3_b8" [tot2]);
      st b WI32 out_hsum 12 (call b TI32 "ptlf_ext_isa_hsum8_shr3_b8" [tot3]);
      term b TRetVoid | _ -> assert false);

  (* 26. ptlf_q8_tile4x2_swar2_m5_simd *)
  def_fn "ptlf_q8_tile4x2_swar2_m5_simd"
    [("out_hsum", TPtr); ("swar2_tile", TPtr); ("wrel_tile", TPtr);
     ("xi8_0", TPtr); ("xrel_0", TPtr); ("xi8_1", TPtr); ("xrel_1", TPtr);
     ("nb", TI64); ("sh_chunk", TI32)] TVoid
    (fun b -> function [out_hsum; swar2_tile; wrel_tile; xi8_0; xrel_0; xi8_1; xrel_1; nb; sh_chunk] ->
      let tot = alloca b 256 in
      zero_mem b tot (c64 b 256);
      for_u64 b (c64 b 0) nb (c64 b 16) (fun b0 ->
        let bend = min_u64 b (bin64 b B64Add b0 (c64 b 16)) nb in
        let c0_01 = vreg b (TStruct "b8_pair_t") in mov b c0_01 (b8_pair_zero b);
        let c0_23 = vreg b (TStruct "b8_pair_t") in mov b c0_23 (b8_pair_zero b);
        let c1_01 = vreg b (TStruct "b8_pair_t") in mov b c1_01 (b8_pair_zero b);
        let c1_23 = vreg b (TStruct "b8_pair_t") in mov b c1_23 (b8_pair_zero b);
        for_u64 b b0 bend (c64 b 1) (fun bi ->
          let wrp = ptr_add b wrel_tile (bin64 b B64Shl bi (c64 b 3)) in
          let xr0 = ld b WI16 (ptr_idx2 b xrel_0 bi) 0 in
          let xr1 = ld b WI16 (ptr_idx2 b xrel_1 bi) 0 in
          let s00, s01, s02, s03 = mulhrs4 b wrp xr0 in
          let s10, s11, s12, s13 = mulhrs4 b wrp xr1 in
          let vx0 = load_b32_i16_from_i8 b (ptr_add b xi8_0 (bin64 b B64Shl bi (c64 b 5))) in
          let vx1 = load_b32_i16_from_i8 b (ptr_add b xi8_1 (bin64 b B64Shl bi (c64 b 5))) in
          let wp = ptr_add b swar2_tile (bin64 b B64Shl bi (c64 b 8)) in
          let w01 = load_b32_i32 b wp in
          let w23 = load_b32_i32 b (ptr_add b wp (c64 b 128)) in
          mov b c0_01 (call b (TStruct "b8_pair_t") "ptlf_ext_isa_swar2_mac2_m5_b8" [c0_01; vx0; w01; s00; s01]);
          mov b c1_01 (call b (TStruct "b8_pair_t") "ptlf_ext_isa_swar2_mac2_m5_b8" [c1_01; vx1; w01; s10; s11]);
          mov b c0_23 (call b (TStruct "b8_pair_t") "ptlf_ext_isa_swar2_mac2_m5_b8" [c0_23; vx0; w23; s02; s03]);
          mov b c1_23 (call b (TStruct "b8_pair_t") "ptlf_ext_isa_swar2_mac2_m5_b8" [c1_23; vx1; w23; s12; s13]));
        let acc_pair base_idx pr =
          let f0 = vreg b TB256 and f1 = vreg b TB256 in
          ins b (IStructGet (f0, pr, "b8_pair_t", 0));
          ins b (IStructGet (f1, pr, "b8_pair_t", 1));
          let p0 = ptr_add b tot (c64 b (base_idx * 32)) in
          let p1 = ptr_add b tot (c64 b ((base_idx + 1) * 32)) in
          b256_store b p0 (call b TB256 "ptlf_ext_isa_chunk_acc_b8" [b256_load b p0; f0; sh_chunk]);
          b256_store b p1 (call b TB256 "ptlf_ext_isa_chunk_acc_b8" [b256_load b p1; f1; sh_chunk])
        in
        acc_pair 0 c0_01; acc_pair 2 c0_23; acc_pair 4 c1_01; acc_pair 6 c1_23);
      for i = 0 to 7 do
        st b WI32 out_hsum (i * 4) (call b TI32 "ptlf_ext_isa_hsum8_shr3_b8" [b256_load b (ptr_add b tot (c64 b (i * 32)))])
      done;
      term b TRetVoid | _ -> assert false);
]
