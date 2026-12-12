(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* mc_block_isa.ml -- Direct-MC MIR leaf primitives for 32-element       *)
(*                    Block-SIMD ISA (b8_t / b16_t / b32_t).             *)
(*                                                                       *)
(* Backs all 67 Rocq-extracted isa_*_b8 / isa_*_b32 kernels directly     *)
(* in raw ELF64 .o across x86_64 (AVX2/AVX-512) and AArch64 (NEON/i8mm). *)
(* ===================================================================== *)

open Mir
open Mc_lemmas

let b256_store b p v = ins b (IB256StoreU (p, v))
let b256_load b p = let r = vreg b TB256 in ins b (IB256LoadU (r, p)); r

let spill_b256 b v =
  let p = alloca b 32 in
  b256_store b p v;
  p

let s16_sat b x =
  let r = vreg b TI32 in mov b r x;
  if_then b (bin b BCmpLt r (c32 b (-32768))) (fun () -> mov b r (c32 b (-32768)));
  if_then b (bin b BCmpGt r (c32 b 32767))    (fun () -> mov b r (c32 b 32767));
  r

let s8_sat b x =
  let r = vreg b TI32 in mov b r x;
  if_then b (bin b BCmpLt r (c32 b (-128))) (fun () -> mov b r (c32 b (-128)));
  if_then b (bin b BCmpGt r (c32 b 127))    (fun () -> mov b r (c32 b 127));
  r

let mac_i8_body b vacc vx vw sc =
  let pa = spill_b256 b vacc and px = spill_b256 b vx and pw = spill_b256 b vw in
  for_u64 b (c64 b 0) (c64 b 8) (c64 b 1) (fun k ->
    let base = bin64 b B64Shl k (c64 b 2) in
    let q = vreg b TI32 in mov b q (c32 b 0);
    for j = 0 to 3 do
      let idx = bin64 b B64Add base (c64 b j) in
      let p = bin b BMul (ld b WI8 (ptr_add b px idx) 0) (ld b WI8 (ptr_add b pw idx) 0) in
      mov b q (bin b BAdd q p)
    done;
    let ap = ptr_idx4 b pa k in
    st b WI32 ap 0 (bin b BAdd (ld b WI32 ap 0) (bin b BMul q sc)));
  term b (TRet (b256_load b pa))

let def_b8_bin name op =
  def_fn name [("a", TB256); ("b", TB256)] TB256 (fun b -> function [va; vb] ->
    let pa = spill_b256 b va and pb = spill_b256 b vb and pr = alloca b 32 in
    for_u64 b (c64 b 0) (c64 b 8) (c64 b 1) (fun i ->
      let xa = ld b WI32 (ptr_idx4 b pa i) 0 in
      let xb = ld b WI32 (ptr_idx4 b pb i) 0 in
      st b WI32 (ptr_idx4 b pr i) 0 (bin b op xa xb));
    term b (TRet (b256_load b pr)) | _ -> assert false)

let block_isa_funcs () : func list = [
  def_fn "ptlf_isa_b8_set1" [("x", TI32)] TB256 (fun b -> function [x] ->
    let pr = alloca b 32 in
    for_u64 b (c64 b 0) (c64 b 8) (c64 b 1) (fun i -> st b WI32 (ptr_idx4 b pr i) 0 x);
    term b (TRet (b256_load b pr)) | _ -> assert false);

  def_b8_bin "ptlf_isa_b8_add"   BU32Add;
  def_b8_bin "ptlf_isa_b8_uadd"  BU32Add;
  def_b8_bin "ptlf_isa_b8_sub"   BU32Sub;
  def_b8_bin "ptlf_isa_b8_mullo" BU32Mul;
  def_b8_bin "ptlf_isa_b8_and"   BAnd;
  def_b8_bin "ptlf_isa_b8_or"    BOr;
  def_b8_bin "ptlf_isa_b8_xor"   BXor;
  def_b8_bin "ptlf_isa_b8_min"   BMin;
  def_b8_bin "ptlf_isa_b8_max"   BMax;

  def_fn "ptlf_isa_b8_abs" [("a", TB256)] TB256 (fun b -> function [va] ->
    let pa = spill_b256 b va and pr = alloca b 32 in
    for_u64 b (c64 b 0) (c64 b 8) (c64 b 1) (fun i ->
      let x = ld b WI32 (ptr_idx4 b pa i) 0 in
      st b WI32 (ptr_idx4 b pr i) 0 (unop b UAbs x));
    term b (TRet (b256_load b pr)) | _ -> assert false);

  def_fn "ptlf_isa_b8_sra_var" [("a", TB256); ("n", TI32)] TB256 (fun b -> function [va; n] ->
    let pa = spill_b256 b va and pr = alloca b 32 in
    let sh = bin b BMax n (c32 b 0) in
    for_u64 b (c64 b 0) (c64 b 8) (c64 b 1) (fun i ->
      let x = ld b WI32 (ptr_idx4 b pa i) 0 in
      st b WI32 (ptr_idx4 b pr i) 0 (bin b BAsr x sh));
    term b (TRet (b256_load b pr)) | _ -> assert false);

  def_fn "ptlf_isa_b8_cmpgt" [("a", TB256); ("b", TB256)] TB256 (fun b -> function [va; vb] ->
    let pa = spill_b256 b va and pb = spill_b256 b vb and pr = alloca b 32 in
    for_u64 b (c64 b 0) (c64 b 8) (c64 b 1) (fun i ->
      let xa = ld b WI32 (ptr_idx4 b pa i) 0 and xb = ld b WI32 (ptr_idx4 b pb i) 0 in
      let r = vreg b TI32 in
      if_else b (bin b BCmpGt xa xb) (fun () -> mov b r (c32 b (-1))) (fun () -> mov b r (c32 b 0));
      st b WI32 (ptr_idx4 b pr i) 0 r);
    term b (TRet (b256_load b pr)) | _ -> assert false);

  def_fn "ptlf_isa_b8_select" [("m", TB256); ("a", TB256); ("b", TB256)] TB256 (fun b -> function [vm; va; vb] ->
    let pm = spill_b256 b vm and pa = spill_b256 b va and pb = spill_b256 b vb and pr = alloca b 32 in
    for_u64 b (c64 b 0) (c64 b 8) (c64 b 1) (fun i ->
      let xm = ld b WI32 (ptr_idx4 b pm i) 0 in
      let r = vreg b TI32 in
      if_else b (bin b BCmpEq xm (c32 b 0))
        (fun () -> mov b r (ld b WI32 (ptr_idx4 b pb i) 0))
        (fun () -> mov b r (ld b WI32 (ptr_idx4 b pa i) 0));
      st b WI32 (ptr_idx4 b pr i) 0 r);
    term b (TRet (b256_load b pr)) | _ -> assert false);

  def_fn "ptlf_isa_b8_lut_trib" [("idx", TB256)] TB256 (fun b -> function [vidx] ->
    let pi = spill_b256 b vidx and pr = alloca b 32 in
    let tbl = call b TPtr "ptlf_ext_trib_seq_vals" [] in
    for_u64 b (c64 b 0) (c64 b 8) (c64 b 1) (fun i ->
      let c = bin b BMin (bin b BMax (ld b WI32 (ptr_idx4 b pi i) 0) (c32 b 0)) (c32 b 16) in
      st b WI32 (ptr_idx4 b pr i) 0 (ld b WI32 (ptr_idx4 b tbl (i32_to_i64z b c)) 0));
    term b (TRet (b256_load b pr)) | _ -> assert false);

  def_fn "ptlf_isa_b8_lut_mant" [("idx", TB256)] TB256 (fun b -> function [vidx] ->
    let pi = spill_b256 b vidx and pr = alloca b 32 in
    let tbl = call b TPtr "ptlf_ext_p16_mant_vals" [] in
    for_u64 b (c64 b 0) (c64 b 8) (c64 b 1) (fun i ->
      let c = bin b BAnd (ld b WI32 (ptr_idx4 b pi i) 0) (c32 b 255) in
      st b WI32 (ptr_idx4 b pr i) 0 (ld b WI32 (ptr_idx4 b tbl (i32_to_i64z b c)) 0));
    term b (TRet (b256_load b pr)) | _ -> assert false);

  def_fn "ptlf_isa_b8_bfly4" [("x", TB256)] TB256 (fun b -> function [vx] ->
    let px = spill_b256 b vx and pr = alloca b 32 in
    for i = 0 to 3 do
      let a = ld b WI32 px (i * 4) and c = ld b WI32 px ((i + 4) * 4) in
      st b WI32 pr (i * 4) (bin b BAdd a c);
      st b WI32 pr ((i + 4) * 4) (bin b BSub a c)
    done;
    term b (TRet (b256_load b pr)) | _ -> assert false);

  def_fn "ptlf_isa_b8_bfly2" [("x", TB256)] TB256 (fun b -> function [vx] ->
    let px = spill_b256 b vx and pr = alloca b 32 in
    List.iter (fun base ->
      for j = 0 to 1 do
        let a = ld b WI32 px ((base + j) * 4) and c = ld b WI32 px ((base + j + 2) * 4) in
        st b WI32 pr ((base + j) * 4) (bin b BAdd a c);
        st b WI32 pr ((base + j + 2) * 4) (bin b BSub a c)
      done
    ) [0; 4];
    term b (TRet (b256_load b pr)) | _ -> assert false);

  def_fn "ptlf_isa_b8_bfly1" [("x", TB256)] TB256 (fun b -> function [vx] ->
    let px = spill_b256 b vx and pr = alloca b 32 in
    List.iter (fun base ->
      let a = ld b WI32 px (base * 4) and c = ld b WI32 px ((base + 1) * 4) in
      st b WI32 pr (base * 4) (bin b BAdd a c);
      st b WI32 pr ((base + 1) * 4) (bin b BSub a c)
    ) [0; 2; 4; 6];
    term b (TRet (b256_load b pr)) | _ -> assert false);

  def_fn "ptlf_isa_b8_m9_tail" [("td0", TB256); ("td1", TB256); ("td2", TB256)] TB256 (fun b -> function [t0; t1; t2] ->
    let p0 = spill_b256 b t0 and p1 = spill_b256 b t1 and p2 = spill_b256 b t2 and pr = alloca b 32 in
    st b WI32 pr 0  (ld b WI32 p0 0);
    st b WI32 pr 4  (ld b WI32 p0 4);
    st b WI32 pr 8  (ld b WI32 p0 8);
    st b WI32 pr 12 (ld b WI32 p2 0);
    st b WI32 pr 16 (ld b WI32 p1 0);
    st b WI32 pr 20 (ld b WI32 p1 4);
    st b WI32 pr 24 (ld b WI32 p1 8);
    st b WI32 pr 28 (ld b WI32 p2 12);
    term b (TRet (b256_load b pr)) | _ -> assert false);

  def_fn "ptlf_isa_b8_set7_from0" [("d", TB256); ("s", TB256)] TB256 (fun b -> function [vd; vs] ->
    let pd = spill_b256 b vd and ps = spill_b256 b vs in
    st b WI32 pd 28 (ld b WI32 ps 0); term b (TRet (b256_load b pd)) | _ -> assert false);
  def_fn "ptlf_isa_b8_set7_from1" [("d", TB256); ("s", TB256)] TB256 (fun b -> function [vd; vs] ->
    let pd = spill_b256 b vd and ps = spill_b256 b vs in
    st b WI32 pd 28 (ld b WI32 ps 4); term b (TRet (b256_load b pd)) | _ -> assert false);
  def_fn "ptlf_isa_b8_set7_from2" [("d", TB256); ("s", TB256)] TB256 (fun b -> function [vd; vs] ->
    let pd = spill_b256 b vd and ps = spill_b256 b vs in
    st b WI32 pd 28 (ld b WI32 ps 8); term b (TRet (b256_load b pd)) | _ -> assert false);
  def_fn "ptlf_isa_b8_set7_from3" [("d", TB256); ("s", TB256)] TB256 (fun b -> function [vd; vs] ->
    let pd = spill_b256 b vd and ps = spill_b256 b vs in
    st b WI32 pd 28 (ld b WI32 ps 12); term b (TRet (b256_load b pd)) | _ -> assert false);

  def_fn "ptlf_isa_b8_hsum" [("a", TB256)] TI32 (fun b -> function [va] ->
    let pa = spill_b256 b va in
    let s = vreg b TI32 in mov b s (c32 b 0);
    for_u64 b (c64 b 0) (c64 b 8) (c64 b 1) (fun i ->
      mov b s (bin b BAdd s (ld b WI32 (ptr_idx4 b pa i) 0)));
    term b (TRet s) | _ -> assert false);

  def_fn "ptlf_isa_b8_hmax" [("a", TB256)] TI32 (fun b -> function [va] ->
    let pa = spill_b256 b va in
    let m = vreg b TI32 in mov b m (ld b WI32 pa 0);
    for_u64 b (c64 b 1) (c64 b 8) (c64 b 1) (fun i ->
      mov b m (bin b BMax m (ld b WI32 (ptr_idx4 b pa i) 0)));
    term b (TRet m) | _ -> assert false);

  def_fn "ptlf_isa_b16_pack_s32" [("lo", TB256); ("hi", TB256)] TB256 (fun b -> function [vlo; vhi] ->
    let plo = spill_b256 b vlo and phi = spill_b256 b vhi and pr = alloca b 32 in
    for_u64 b (c64 b 0) (c64 b 8) (c64 b 1) (fun i ->
      st b WI16 (ptr_idx2 b pr i) 0 (s16_sat b (ld b WI32 (ptr_idx4 b plo i) 0));
      st b WI16 (ptr_idx2 b pr (bin64 b B64Add i (c64 b 8))) 0 (s16_sat b (ld b WI32 (ptr_idx4 b phi i) 0)));
    term b (TRet (b256_load b pr)) | _ -> assert false);

  def_fn "ptlf_isa_b8_lo_s16" [("v", TB256)] TB256 (fun b -> function [vv] ->
    let pv = spill_b256 b vv and pr = alloca b 32 in
    for_u64 b (c64 b 0) (c64 b 8) (c64 b 1) (fun i ->
      st b WI32 (ptr_idx4 b pr i) 0 (ld b WI16 (ptr_idx2 b pv i) 0));
    term b (TRet (b256_load b pr)) | _ -> assert false);

  def_fn "ptlf_isa_b8_hi_s16" [("v", TB256)] TB256 (fun b -> function [vv] ->
    let pv = spill_b256 b vv and pr = alloca b 32 in
    for_u64 b (c64 b 0) (c64 b 8) (c64 b 1) (fun i ->
      st b WI32 (ptr_idx4 b pr i) 0 (ld b WI16 (ptr_idx2 b pv (bin64 b B64Add i (c64 b 8))) 0));
    term b (TRet (b256_load b pr)) | _ -> assert false);

  def_fn "ptlf_isa_b16_m9_to_i8" [("x", TB256)] TB256 (fun b -> function [vx] ->
    let px = spill_b256 b vx and pr = alloca b 32 in
    for_u64 b (c64 b 0) (c64 b 16) (c64 b 1) (fun i ->
      let v = ld b WI16 (ptr_idx2 b px i) 0 in
      let m = call b TI32 "ptlf_ext_m_lin_i8_fast" [unop b UAbs v] in
      let r = vreg b TI32 in mov b r (c32 b 0);
      if_then b (bin b BCmpNe v (c32 b 0)) (fun () ->
        if_else b (bin b BCmpLt v (c32 b 0)) (fun () -> mov b r (unop b UNeg m)) (fun () -> mov b r m));
      st b WI16 (ptr_idx2 b pr i) 0 r);
    term b (TRet (b256_load b pr)) | _ -> assert false);

  def_fn "ptlf_isa_b32_pack_s16" [("lo", TB256); ("hi", TB256)] TB256 (fun b -> function [vlo; vhi] ->
    let plo = spill_b256 b vlo and phi = spill_b256 b vhi and pr = alloca b 32 in
    for_u64 b (c64 b 0) (c64 b 16) (c64 b 1) (fun i ->
      st b WI8 (ptr_add b pr i) 0 (s8_sat b (ld b WI16 (ptr_idx2 b plo i) 0));
      st b WI8 (ptr_add b pr (bin64 b B64Add i (c64 b 16))) 0 (s8_sat b (ld b WI16 (ptr_idx2 b phi i) 0)));
    term b (TRet (b256_load b pr)) | _ -> assert false);

  def_fn "ptlf_isa_b32_pack2_m3"
    [("d0", TB256); ("d1", TB256); ("d2", TB256); ("d3", TB256);
     ("d4", TB256); ("d5", TB256); ("d6", TB256); ("d7", TB256)]
    (TStruct "b32_pair_t")
    (fun b -> function [d0; d1; d2; d3; d4; d5; d6; d7] ->
      let p0 = alloca b 32 and p1 = alloca b 32 in
      List.iteri (fun g dg ->
        let pd = spill_b256 b dg in
        for k = 0 to 3 do
          st b WI8 p0 (g * 4 + k) (s8_sat b (ld b WI32 pd (k * 4)));
          st b WI8 p1 (g * 4 + k) (s8_sat b (ld b WI32 pd ((k + 4) * 4)))
        done
      ) [d0; d1; d2; d3; d4; d5; d6; d7];
      let r = vreg b (TStruct "b32_pair_t") in
      ins b (IStructMake (r, "b32_pair_t", [b256_load b p0; b256_load b p1]));
      term b (TRet r) | _ -> assert false);

  def_fn "ptlf_isa_b8_mac_i8" [("acc", TB256); ("vx", TB256); ("w", TB256); ("sc", TI32)] TB256
    (fun b -> function [vacc; vx; vw; sc] -> mac_i8_body b vacc vx vw sc | _ -> assert false);

  def_fn "ptlf_isa_b32_abs_i8" [("vx", TB256)] TB256
    (fun b -> function [vx] ->
      let px = spill_b256 b vx in
      for_u64 b (c64 b 0) (c64 b 32) (c64 b 1) (fun i ->
        let p = ptr_add b px i in
        let v = ld b WI8 p 0 in
        if_then b (bin b BCmpLt v (c32 b 0)) (fun () -> st b WI8 p 0 (bin b BSub (c32 b 0) v)));
      term b (TRet (b256_load b px)) | _ -> assert false);

  (* ax = |vx| is unused here; the x86 lowering uses it *)
  def_fn "ptlf_isa_b8_mac_i8_tab" [("acc", TB256); ("vx", TB256); ("ax", TB256); ("w", TB256); ("sp", TPtr)] TB256
    (fun b -> function [vacc; vx; _ax; vw; sp] -> mac_i8_body b vacc vx vw (ld b WI16 sp 0) | _ -> assert false);

  (* dst[k] = m_mulhrs_s16 wrel[k] xrel[k / 4] as i16, k < 16; returns 1 if some value is 32768 *)
  def_fn "ptlf_isa_b16_mulhrs_tab4" [("dst", TPtr); ("wrel", TPtr); ("xrel", TPtr)] TI32
    (fun b -> function [dst; wrel; xrel] ->
      let flag = vreg b TI32 in mov b flag (c32 b 0);
      for k = 0 to 15 do
        let s = call b TI32 "ptlf_ext_m_mulhrs_s16" [ld b WI16 wrel (k * 2); ld b WI16 xrel ((k / 4) * 2)] in
        st b WI16 dst (k * 2) s;
        mov b flag (bin b BOr flag (bin b BCmpEq s (c32 b 32768)))
      done;
      term b (TRet flag) | _ -> assert false);

  def_fn "ptlf_isa_b8_mac2x2_i8"
    [("acc", TStruct "b32_i32_t"); ("vx0", TB256); ("vx1", TB256);
     ("wa", TB256); ("wb", TB256); ("sc0a", TI32); ("sc0b", TI32); ("sc1a", TI32); ("sc1b", TI32)]
    (TStruct "b32_i32_t")
    (fun b -> function [acc; vx0; vx1; wa; wb; sc0a; sc0b; sc1a; sc1b] ->
      let a0 = vreg b TB256 and a1 = vreg b TB256 and a2 = vreg b TB256 and a3 = vreg b TB256 in
      ins b (IStructGet (a0, acc, "b32_i32_t", 0));
      ins b (IStructGet (a1, acc, "b32_i32_t", 1));
      ins b (IStructGet (a2, acc, "b32_i32_t", 2));
      ins b (IStructGet (a3, acc, "b32_i32_t", 3));
      let r0 = call b TB256 "ptlf_isa_b8_mac_i8" [a0; vx0; wa; sc0a] in
      let r1 = call b TB256 "ptlf_isa_b8_mac_i8" [a1; vx0; wb; sc0b] in
      let r2 = call b TB256 "ptlf_isa_b8_mac_i8" [a2; vx1; wa; sc1a] in
      let r3 = call b TB256 "ptlf_isa_b8_mac_i8" [a3; vx1; wb; sc1b] in
      let r = vreg b (TStruct "b32_i32_t") in
      ins b (IStructMake (r, "b32_i32_t", [r0; r1; r2; r3]));
      term b (TRet r) | _ -> assert false);

  def_fn "ptlf_isa_b8_mac4x2_dot32"
    [("acc", TB256); ("vx0", TB256); ("vx1", TB256);
     ("w0", TB256); ("w1", TB256); ("w2", TB256); ("w3", TB256);
     ("sc0", TB256); ("sc1", TB256)] TB256
    (fun b -> function [vacc; vx0; vx1; w0; w1; w2; w3; sc0; sc1] ->
      let pa = spill_b256 b vacc and px0 = spill_b256 b vx0 and px1 = spill_b256 b vx1 in
      let ps0 = spill_b256 b sc0 and ps1 = spill_b256 b sc1 in
      let dot32 px pw =
        let s = vreg b TI32 in mov b s (c32 b 0);
        for_u64 b (c64 b 0) (c64 b 32) (c64 b 1) (fun i ->
          mov b s (bin b BAdd s (bin b BMul (ld b WI8 (ptr_add b px i) 0) (ld b WI8 (ptr_add b pw i) 0))));
        s
      in
      List.iteri (fun r wr ->
        let pw = spill_b256 b wr in
        let d0 = bin b BAsr (bin b BMul (dot32 px0 pw) (ld b WI32 ps0 (r * 4))) (c32 b 3) in
        let d1 = bin b BAsr (bin b BMul (dot32 px1 pw) (ld b WI32 ps1 (r * 4))) (c32 b 3) in
        st b WI32 pa (r * 4)       (bin b BAdd (ld b WI32 pa (r * 4)) d0);
        st b WI32 pa ((r + 4) * 4) (bin b BAdd (ld b WI32 pa ((r + 4) * 4)) d1)
      ) [w0; w1; w2; w3];
      term b (TRet (b256_load b pa)) | _ -> assert false);

  def_fn "ptlf_isa_b8_dot_i16" [("x", TStruct "b32_i16_t"); ("w", TStruct "b32_i16_t")] TB256
    (fun b -> function [vx; vw] ->
      let xl = vreg b TB256 and xh = vreg b TB256 and wl = vreg b TB256 and wh = vreg b TB256 in
      ins b (IStructGet (xl, vx, "b32_i16_t", 0)); ins b (IStructGet (xh, vx, "b32_i16_t", 1));
      ins b (IStructGet (wl, vw, "b32_i16_t", 0)); ins b (IStructGet (wh, vw, "b32_i16_t", 1));
      let pxl = spill_b256 b xl and pxh = spill_b256 b xh and pwl = spill_b256 b wl and pwh = spill_b256 b wh in
      let pr = alloca b 32 in
      for_u64 b (c64 b 0) (c64 b 8) (c64 b 1) (fun k ->
        let i0 = bin64 b B64Shl k (c64 b 1) and i1 = bin64 b B64Add (bin64 b B64Shl k (c64 b 1)) (c64 b 1) in
        let s0 = bin b BMul (ld b WI16 (ptr_idx2 b pxl i0) 0) (ld b WI16 (ptr_idx2 b pwl i0) 0) in
        let s1 = bin b BMul (ld b WI16 (ptr_idx2 b pxl i1) 0) (ld b WI16 (ptr_idx2 b pwl i1) 0) in
        let s2 = bin b BMul (ld b WI16 (ptr_idx2 b pxh i0) 0) (ld b WI16 (ptr_idx2 b pwh i0) 0) in
        let s3 = bin b BMul (ld b WI16 (ptr_idx2 b pxh i1) 0) (ld b WI16 (ptr_idx2 b pwh i1) 0) in
        st b WI32 (ptr_idx4 b pr k) 0 (bin b BAdd (bin b BAdd s0 s1) (bin b BAdd s2 s3)));
      term b (TRet (b256_load b pr)) | _ -> assert false);

  def_fn "ptlf_isa_b8_mac_m9" [("acc", TB256); ("x", TStruct "b32_i16_t"); ("w", TStruct "b32_i16_t"); ("sc", TI32)] TB256
    (fun b -> function [vacc; vx; vw; sc] ->
      let q = call b TB256 "ptlf_isa_b8_dot_i16" [vx; vw] in
      let pa = spill_b256 b vacc and pq = spill_b256 b q in
      for_u64 b (c64 b 0) (c64 b 8) (c64 b 1) (fun k ->
        let ap = ptr_idx4 b pa k in
        let qk = bin b BMul (bin b BAsr (ld b WI32 (ptr_idx4 b pq k) 0) (c32 b 1)) sc in
        st b WI32 ap 0 (bin b BAdd (ld b WI32 ap 0) qk));
      term b (TRet (b256_load b pa)) | _ -> assert false);

  def_fn "ptlf_isa_b8_swar2_mac_m7" [("acc", TB256); ("vx", TB256); ("w", TB256); ("sc", TI32)] TB256
    (fun b -> function [a; x; w; s] -> term b (TRet (call b TB256 "ptlf_isa_b8_mac_i8" [a; x; w; s])) | _ -> assert false);

  def_fn "ptlf_isa_b8_swar2_mac_m9" [("acc", TB256); ("x", TStruct "b32_i16_t"); ("w", TStruct "b32_i16_t"); ("sc", TI32)] TB256
    (fun b -> function [a; x; w; s] -> term b (TRet (call b TB256 "ptlf_isa_b8_mac_m9" [a; x; w; s])) | _ -> assert false);

  def_fn "ptlf_isa_b8_swar2_mac2_i16_g"
    [("acc", TStruct "b8_pair_t"); ("x", TStruct "b32_i16_t"); ("w_ab", TStruct "b32_i16_t"); ("g", TI32); ("sca", TI32); ("scb", TI32)]
    (TStruct "b8_pair_t")
    (fun b -> function [acc; vx; vw; g; sca; scb] ->
      let af = vreg b TB256 and as_ = vreg b TB256 in
      ins b (IStructGet (af, acc, "b8_pair_t", 0)); ins b (IStructGet (as_, acc, "b8_pair_t", 1));
      let xl = vreg b TB256 and xh = vreg b TB256 and wl = vreg b TB256 and wh = vreg b TB256 in
      ins b (IStructGet (xl, vx, "b32_i16_t", 0)); ins b (IStructGet (xh, vx, "b32_i16_t", 1));
      ins b (IStructGet (wl, vw, "b32_i16_t", 0)); ins b (IStructGet (wh, vw, "b32_i16_t", 1));
      let paf = spill_b256 b af and pas = spill_b256 b as_ in
      let pxl = spill_b256 b xl and pxh = spill_b256 b xh and pwl = spill_b256 b wl and pwh = spill_b256 b wh in
      let bias = bin b BLsl (c32 b 1) (bin b BSub g (c32 b 1)) in
      for_u64 b (c64 b 0) (c64 b 8) (c64 b 1) (fun k ->
        let i0 = bin64 b B64Shl k (c64 b 1) and i1 = bin64 b B64Add (bin64 b B64Shl k (c64 b 1)) (c64 b 1) in
        let pl = bin b BAdd (bin b BMul (ld b WI16 (ptr_idx2 b pxl i0) 0) (ld b WI16 (ptr_idx2 b pwl i0) 0))
                            (bin b BMul (ld b WI16 (ptr_idx2 b pxl i1) 0) (ld b WI16 (ptr_idx2 b pwl i1) 0)) in
        let ph = bin b BAdd (bin b BMul (ld b WI16 (ptr_idx2 b pxh i0) 0) (ld b WI16 (ptr_idx2 b pwh i0) 0))
                            (bin b BMul (ld b WI16 (ptr_idx2 b pxh i1) 0) (ld b WI16 (ptr_idx2 b pwh i1) 0)) in
        let bl = bin b BAsr (bin b BAdd pl bias) g in
        let al = bin b BSub pl (bin b BLsl bl g) in
        let bh = bin b BAsr (bin b BAdd ph bias) g in
        let ah = bin b BSub ph (bin b BLsl bh g) in
        let fp = ptr_idx4 b paf k and sp = ptr_idx4 b pas k in
        st b WI32 fp 0 (bin b BAdd (ld b WI32 fp 0) (bin b BMul (bin b BAdd al ah) sca));
        st b WI32 sp 0 (bin b BAdd (ld b WI32 sp 0) (bin b BMul (bin b BAdd bl bh) scb)));
      let r = vreg b (TStruct "b8_pair_t") in
      ins b (IStructMake (r, "b8_pair_t", [b256_load b paf; b256_load b pas]));
      term b (TRet r) | _ -> assert false);

  def_fn "ptlf_isa_b8_swar2_mac2_m2"
    [("acc", TStruct "b8_pair_t"); ("x", TStruct "b32_i16_t"); ("w_ab", TStruct "b32_i16_t"); ("sca", TI32); ("scb", TI32)]
    (TStruct "b8_pair_t")
    (fun b -> function [acc; x; w; sca; scb] ->
      term b (TRet (call b (TStruct "b8_pair_t") "ptlf_isa_b8_swar2_mac2_i16_g" [acc; x; w; c32 b 11; sca; scb])) | _ -> assert false);

  def_fn "ptlf_isa_b8_swar2_mac2_m3"
    [("acc", TStruct "b8_pair_t"); ("x", TStruct "b32_i16_t"); ("w_ab", TStruct "b32_i16_t"); ("sca", TI32); ("scb", TI32)]
    (TStruct "b8_pair_t")
    (fun b -> function [acc; x; w; sca; scb] ->
      term b (TRet (call b (TStruct "b8_pair_t") "ptlf_isa_b8_swar2_mac2_i16_g" [acc; x; w; c32 b 12; sca; scb])) | _ -> assert false);

  def_fn "ptlf_isa_b8_swar2_mac2_m5"
    [("acc", TStruct "b8_pair_t"); ("x", TStruct "b32_i16_t"); ("w_ab", TStruct "b32_i32_t"); ("sca", TI32); ("scb", TI32)]
    (TStruct "b8_pair_t")
    (fun b -> function [acc; vx; vw; sca; scb] ->
      let af = vreg b TB256 and as_ = vreg b TB256 in
      ins b (IStructGet (af, acc, "b8_pair_t", 0)); ins b (IStructGet (as_, acc, "b8_pair_t", 1));
      let xl = vreg b TB256 and xh = vreg b TB256 in
      ins b (IStructGet (xl, vx, "b32_i16_t", 0)); ins b (IStructGet (xh, vx, "b32_i16_t", 1));
      let w0 = vreg b TB256 and w1 = vreg b TB256 and w2 = vreg b TB256 and w3 = vreg b TB256 in
      ins b (IStructGet (w0, vw, "b32_i32_t", 0)); ins b (IStructGet (w1, vw, "b32_i32_t", 1));
      ins b (IStructGet (w2, vw, "b32_i32_t", 2)); ins b (IStructGet (w3, vw, "b32_i32_t", 3));
      let paf = spill_b256 b af and pas = spill_b256 b as_ in
      let pxl = spill_b256 b xl and pxh = spill_b256 b xh in
      let pw = alloca b 128 in
      b256_store b pw w0; b256_store b (ptr_add b pw (c64 b 32)) w1;
      b256_store b (ptr_add b pw (c64 b 64)) w2; b256_store b (ptr_add b pw (c64 b 96)) w3;
      let pwh = ptr_add b pw (c64 b 64) in
      for_u64 b (c64 b 0) (c64 b 8) (c64 b 1) (fun k ->
        let i0 = bin64 b B64Shl k (c64 b 1) and i1 = bin64 b B64Add (bin64 b B64Shl k (c64 b 1)) (c64 b 1) in
        let pl = bin b BAdd (bin b BMul (ld b WI16 (ptr_idx2 b pxl i0) 0) (ld b WI32 (ptr_idx4 b pw i0) 0))
                            (bin b BMul (ld b WI16 (ptr_idx2 b pxl i1) 0) (ld b WI32 (ptr_idx4 b pw i1) 0)) in
        let ph = bin b BAdd (bin b BMul (ld b WI16 (ptr_idx2 b pxh i0) 0) (ld b WI32 (ptr_idx4 b pwh i0) 0))
                            (bin b BMul (ld b WI16 (ptr_idx2 b pxh i1) 0) (ld b WI32 (ptr_idx4 b pwh i1) 0)) in
        let bl = bin b BAsr (bin b BAdd pl (c32 b 8192)) (c32 b 14) in
        let al = bin b BSub pl (bin b BLsl bl (c32 b 14)) in
        let bh = bin b BAsr (bin b BAdd ph (c32 b 8192)) (c32 b 14) in
        let ah = bin b BSub ph (bin b BLsl bh (c32 b 14)) in
        let fp = ptr_idx4 b paf k and sp = ptr_idx4 b pas k in
        st b WI32 fp 0 (bin b BAdd (ld b WI32 fp 0) (bin b BMul (bin b BAdd al ah) sca));
        st b WI32 sp 0 (bin b BAdd (ld b WI32 sp 0) (bin b BMul (bin b BAdd bl bh) scb)));
      let r = vreg b (TStruct "b8_pair_t") in
      ins b (IStructMake (r, "b8_pair_t", [b256_load b paf; b256_load b pas]));
      term b (TRet r) | _ -> assert false);

  def_fn "ptlf_isa_b8_dot_i16_i8" [("x", TStruct "b32_i16_t"); ("w", TB256)] TB256
    (fun b -> function [vx; vw] ->
      let pw = spill_b256 b vw and pl = alloca b 32 and ph = alloca b 32 in
      for_u64 b (c64 b 0) (c64 b 16) (c64 b 1) (fun i ->
        st b WI16 (ptr_idx2 b pl i) 0 (ld b WI8 (ptr_add b pw i) 0);
        st b WI16 (ptr_idx2 b ph i) 0 (ld b WI8 (ptr_add b pw (bin64 b B64Add i (c64 b 16))) 0));
      let w16 = vreg b (TStruct "b32_i16_t") in
      ins b (IStructMake (w16, "b32_i16_t", [b256_load b pl; b256_load b ph]));
      term b (TRet (call b TB256 "ptlf_isa_b8_dot_i16" [vx; w16])) | _ -> assert false);

  def_fn "ptlf_isa_b32_set1_i8" [("v", TI32)] TB256 (fun b -> function [v] ->
    let pr = alloca b 32 in
    for_u64 b (c64 b 0) (c64 b 32) (c64 b 1) (fun i -> st b WU8 (ptr_add b pr i) 0 v);
    term b (TRet (b256_load b pr)) | _ -> assert false);

  def_fn "ptlf_isa_b32_u8_bias128" [("x", TB256)] TB256 (fun b -> function [vx] ->
    let px = spill_b256 b vx and pr = alloca b 32 in
    for_u64 b (c64 b 0) (c64 b 32) (c64 b 1) (fun i ->
      st b WU8 (ptr_add b pr i) 0 (bin b BXor (ld b WU8 (ptr_add b px i) 0) (c32 b 128)));
    term b (TRet (b256_load b pr)) | _ -> assert false);

  def_fn "ptlf_isa_b32_sad_u8" [("u", TB256)] TI32 (fun b -> function [vu] ->
    let pu = spill_b256 b vu in
    let s = vreg b TI32 in mov b s (c32 b 0);
    for_u64 b (c64 b 0) (c64 b 32) (c64 b 1) (fun i ->
      mov b s (bin b BAdd s (ld b WU8 (ptr_add b pu i) 0)));
    term b (TRet s) | _ -> assert false);

  def_fn "ptlf_isa_b8_dpbusd" [("acc", TB256); ("u", TB256); ("w", TB256)] TB256
    (fun b -> function [vacc; vu; vw] ->
      let pa = spill_b256 b vacc and pu = spill_b256 b vu and pw = spill_b256 b vw in
      for_u64 b (c64 b 0) (c64 b 8) (c64 b 1) (fun k ->
        let base = bin64 b B64Shl k (c64 b 2) in
        let s = vreg b TI32 in mov b s (ld b WI32 (ptr_idx4 b pa k) 0);
        for j = 0 to 3 do
          let idx = bin64 b B64Add base (c64 b j) in
          mov b s (bin b BAdd s (bin b BMul (ld b WU8 (ptr_add b pu idx) 0) (ld b WI8 (ptr_add b pw idx) 0)))
        done;
        st b WI32 (ptr_idx4 b pa k) 0 s);
      term b (TRet (b256_load b pa)) | _ -> assert false);

  def_fn "ptlf_isa_b8_dpbusd_pair" [("acc0", TB256); ("acc1", TB256); ("u", TB256); ("wa", TB256); ("wb", TB256)] (TStruct "b8_pair_t")
    (fun b -> function [a0; a1; u; wa; wb] ->
      let r0 = call b TB256 "ptlf_isa_b8_dpbusd" [a0; u; wa] in
      let r1 = call b TB256 "ptlf_isa_b8_dpbusd" [a1; u; wb] in
      let r = vreg b (TStruct "b8_pair_t") in
      ins b (IStructMake (r, "b8_pair_t", [r0; r1]));
      term b (TRet r) | _ -> assert false);

  def_fn "ptlf_isa_b8_dpwssd" [("acc", TB256); ("x", TB256); ("w", TB256)] TB256
    (fun b -> function [vacc; vx; vw] ->
      let pa = spill_b256 b vacc and px = spill_b256 b vx and pw = spill_b256 b vw in
      for_u64 b (c64 b 0) (c64 b 8) (c64 b 1) (fun k ->
        let i0 = bin64 b B64Shl k (c64 b 1) and i1 = bin64 b B64Add (bin64 b B64Shl k (c64 b 1)) (c64 b 1) in
        let d = bin b BAdd (bin b BMul (ld b WI16 (ptr_idx2 b px i0) 0) (ld b WI16 (ptr_idx2 b pw i0) 0))
                           (bin b BMul (ld b WI16 (ptr_idx2 b px i1) 0) (ld b WI16 (ptr_idx2 b pw i1) 0)) in
        let ap = ptr_idx4 b pa k in
        st b WI32 ap 0 (bin b BAdd (ld b WI32 ap 0) d));
      term b (TRet (b256_load b pa)) | _ -> assert false);

  def_fn "ptlf_isa_b32_zip_lo_i8" [("a", TB256); ("b", TB256)] TB256 (fun b -> function [va; vb] ->
    let pa = spill_b256 b va and pb = spill_b256 b vb and pr = alloca b 32 in
    st b WI64 pr 0  (ld b WI64 pa 0);
    st b WI64 pr 8  (ld b WI64 pb 0);
    st b WI64 pr 16 (ld b WI64 pa 8);
    st b WI64 pr 24 (ld b WI64 pb 8);
    term b (TRet (b256_load b pr)) | _ -> assert false);

  def_fn "ptlf_isa_b32_zip_hi_i8" [("a", TB256); ("b", TB256)] TB256 (fun b -> function [va; vb] ->
    let pa = spill_b256 b va and pb = spill_b256 b vb and pr = alloca b 32 in
    st b WI64 pr 0  (ld b WI64 pa 16);
    st b WI64 pr 8  (ld b WI64 pb 16);
    st b WI64 pr 16 (ld b WI64 pa 24);
    st b WI64 pr 24 (ld b WI64 pb 24);
    term b (TRet (b256_load b pr)) | _ -> assert false);

  def_fn "ptlf_isa_b8_smmla2" [("acc", TB256); ("xp", TB256); ("wap", TB256); ("wbp", TB256)] TB256
    (fun b -> function [vacc; vxp; vwap; vwbp] ->
      let pa = spill_b256 b vacc and px = spill_b256 b vxp and pwa = spill_b256 b vwap and pwb = spill_b256 b vwbp in
      let dot8 p1 o1 p2 o2 =
        let s = vreg b TI32 in mov b s (c32 b 0);
        for_u64 b (c64 b 0) (c64 b 8) (c64 b 1) (fun k ->
          let x1 = ld b WI8 (ptr_add b p1 (bin64 b B64Add (c64 b o1) k)) 0 in
          let x2 = ld b WI8 (ptr_add b p2 (bin64 b B64Add (c64 b o2) k)) 0 in
          mov b s (bin b BAdd s (bin b BMul x1 x2)));
        s
      in
      for i = 0 to 1 do
        for j = 0 to 1 do
          let da = bin b BAdd (dot8 px (8 * i) pwa (8 * j)) (dot8 px (16 + 8 * i) pwa (16 + 8 * j)) in
          let db = bin b BAdd (dot8 px (8 * i) pwb (8 * j)) (dot8 px (16 + 8 * i) pwb (16 + 8 * j)) in
          let ia = (2 * i + j) * 4 and ib = (4 + 2 * i + j) * 4 in
          st b WI32 pa ia (bin b BAdd (ld b WI32 pa ia) da);
          st b WI32 pa ib (bin b BAdd (ld b WI32 pa ib) db)
        done
      done;
      term b (TRet (b256_load b pa)) | _ -> assert false);

  def_fn "ptlf_isa_b8_zip64_2x2" [("m", TB256)] TB256 (fun b -> function [vm] ->
    let pm = spill_b256 b vm and pr = alloca b 32 in
    st b WI64 pr 0  (ld b WI64 pm 0);
    st b WI64 pr 8  (ld b WI64 pm 16);
    st b WI64 pr 16 (ld b WI64 pm 8);
    st b WI64 pr 24 (ld b WI64 pm 24);
    term b (TRet (b256_load b pr)) | _ -> assert false);

  def_fn "ptlf_isa_b8_combine_lo4" [("sc0", TB256); ("sc1", TB256)] TB256 (fun b -> function [s0; s1] ->
    let p0 = spill_b256 b s0 and p1 = spill_b256 b s1 and pr = alloca b 32 in
    st b WI64 pr 0  (ld b WI64 p0 0);
    st b WI64 pr 8  (ld b WI64 p0 8);
    st b WI64 pr 16 (ld b WI64 p1 0);
    st b WI64 pr 24 (ld b WI64 p1 8);
    term b (TRet (b256_load b pr)) | _ -> assert false);

  def_fn "ptlf_isa_b8_sdot_i8" [("acc", TB256); ("vx", TB256); ("w", TB256)] TB256
    (fun b -> function [acc; vx; w] ->
      term b (TRet (call b TB256 "ptlf_isa_b8_mac_i8" [acc; vx; w; c32 b 1])) | _ -> assert false);

  def_fn "ptlf_isa_b32_oracle_dot_i8" [("sign", TI32); ("keep", TI32); ("a", TB256)] TI32
    (fun b -> function [sign; keep; va] ->
      let pa = spill_b256 b va in
      let acc = vreg b TI32 in mov b acc (c32 b 0);
      for_u64 b (c64 b 0) (c64 b 32) (c64 b 1) (fun p ->
        let p32 = i64_to_i32 b p in
        let kbit = bin b BAnd (bin b BU32Shr keep p32) (c32 b 1) in
        if_then b kbit (fun () ->
          let av = ld b WI8 (ptr_add b pa p) 0 in
          let sbit = bin b BAnd (bin b BU32Shr sign p32) (c32 b 1) in
          if_else b sbit
            (fun () -> mov b acc (bin b BSub acc av))
            (fun () -> mov b acc (bin b BAdd acc av))));
      term b (TRet acc) | _ -> assert false);

  def_fn "ptlf_isa_b32_oracle_bit_mask" [] TB256 (fun b _ ->
    term b (TRet (call b TB256 "ptlf_isa_b8_set1" [c32 b 0])));

  def_fn "ptlf_isa_b32_oracle_shuf_mask" [] TB256 (fun b _ ->
    term b (TRet (call b TB256 "ptlf_isa_b8_set1" [c32 b 0])));

  def_fn "ptlf_isa_b32_oracle_dot_i8_pre"
    [("sign", TI32); ("keep", TI32); ("a", TB256); ("bit_mask", TB256); ("shuf_mask", TB256)] TI32
    (fun b -> function [sign; keep; va; _; _] ->
      term b (TRet (call b TI32 "ptlf_isa_b32_oracle_dot_i8" [sign; keep; va])) | _ -> assert false);

  def_fn "ptlf_isa_b16_mulhrs_bcast" [("wrel", TB256); ("arm", TI32)] TB256
    (fun b -> function [vwrel; varm] ->
      let pw = spill_b256 b vwrel and pr = alloca b 32 in
      for_u64 b (c64 b 0) (c64 b 16) (c64 b 1) (fun i ->
        let w = ld b WI16 (ptr_idx2 b pw i) 0 in
        st b WI16 (ptr_idx2 b pr i) 0 (call b TI32 "ptlf_ext_m_mulhrs_s16" [w; varm]));
      term b (TRet (b256_load b pr)) | _ -> assert false);
]
