(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* mc_simd_quant.ml -- Direct-MC MIR definitions for ptlf_simd quant,    *)
(*                     Hadamard, and polynomial pack/unpack kernels.     *)
(* ===================================================================== *)

open Mir
open Mc_lemmas
open Mc_simd
open Mc_block_isa

let v32_lanes b = let r = vreg b TI64 in ins b (IV32Lanes r); r
let v32_loadu b p = let r = vreg b TV32 in ins b (IV32LoadU (r, p)); r
let v32_storeu b p v = ins b (IV32StoreU (p, v))
let v32_set1 b s = let r = vreg b TV32 in ins b (IV32Op (r, V32Set1, [s])); r

let load_b32_i32 b p =
  let v0 = b256_load b p in
  let v1 = b256_load b (ptr_add b p (c64 b 32)) in
  let v2 = b256_load b (ptr_add b p (c64 b 64)) in
  let v3 = b256_load b (ptr_add b p (c64 b 96)) in
  let r = vreg b (TStruct "b32_i32_t") in
  ins b (IStructMake (r, "b32_i32_t", [v0; v1; v2; v3]));
  r

let store_b32_i32 b p v =
  for i = 0 to 3 do
    let vi = vreg b TB256 in
    ins b (IStructGet (vi, v, "b32_i32_t", i));
    b256_store b (ptr_add b p (c64 b (i * 32))) vi
  done

let load_b32_i16 b p =
  let v0 = b256_load b p in
  let v1 = b256_load b (ptr_add b p (c64 b 32)) in
  let r = vreg b (TStruct "b32_i16_t") in
  ins b (IStructMake (r, "b32_i16_t", [v0; v1]));
  r

let store_b32_i16 b p v =
  let v0 = vreg b TB256 and v1 = vreg b TB256 in
  ins b (IStructGet (v0, v, "b32_i16_t", 0));
  ins b (IStructGet (v1, v, "b32_i16_t", 1));
  b256_store b p v0;
  b256_store b (ptr_add b p (c64 b 32)) v1

let load_b8_u16_zext b p =
  let tmp = alloca b 32 in
  for i = 0 to 7 do
    st b WI32 tmp (i * 4) (ld b WU16 p (i * 2))
  done;
  b256_load b tmp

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

let simd_quant_funcs () : func list = [
  def_fn "ptlf_fwht32_i32_simd" [("v", TPtr)] TVoid (fun b -> function [v] ->
    let res = call b (TStruct "b32_i32_t") "ptlf_ext_isa_fwht32_b32" [load_b32_i32 b v] in
    store_b32_i32 b v res;
    term b TRetVoid | _ -> assert false);

  def_fn "ptlf_decode_rot_fx_vec_simd" [("dst_fx", TPtr); ("src_p16", TPtr); ("n", TI64); ("q_max_u", TI32)] TVoid
    (fun b -> function [dst; src; n; q_max_u] ->
      let vq = v32_set1 b q_max_u in
      let lanes = v32_lanes b in
      let z = alloca b 64 in
      let i = vreg b TI64 in mov b i (c64 b 0);
      while_cond b
        (fun () -> bin64 b B64CmpULe (bin64 b B64Add i lanes) n)
        (fun () ->
          for_u64 b (c64 b 0) lanes (c64 b 1) (fun k ->
            st b WI32 (ptr_idx4 b z k) 0 (ld b WU16 (ptr_idx2 b src (bin64 b B64Add i k)) 0));
          let vr = call b TV32 "ptlf_ext_isa_rot_fx_v32" [vq; v32_loadu b z] in
          v32_storeu b (ptr_idx4 b dst i) vr;
          mov b i (bin64 b B64Add i lanes));
      while_cond b
        (fun () -> bin64 b B64CmpULt i n)
        (fun () ->
          let cv = ld b WU16 (ptr_idx2 b src i) 0 in
          let r = bin b BAnd cv (c32 b 32767) in
          let out_v = vreg b TI32 in mov b out_v (c32 b 0);
          if_then b (bin b BCmpNe r (c32 b 0)) (fun () ->
            let m = call b TI32 "ptlf_ext_mant_poly3" [bin b BAnd r (c32 b 255)] in
            let d = bin b BSub q_max_u (bin b BU32Shr r (c32 b 8)) in
            let v = call b TI32 "ptlf_ext_scale_down_binexp" [m; d] in
            if_else b (bin b BAnd cv (c32 b 32768))
              (fun () -> mov b out_v (unop b UNeg v))
              (fun () -> mov b out_v v));
          st b WI32 (ptr_idx4 b dst i) 0 out_v;
          mov b i (bin64 b B64Add i (c64 b 1)));
      term b TRetVoid | _ -> assert false);

  def_fn "ptlf_decode_rot_fx_exact_vec_simd" [("dst_fx", TPtr); ("src_p16", TPtr); ("n", TI64); ("q_max_u", TI32); ("pre_sh", TI32)] TVoid
    (fun b -> function [dst; src; n; q_max_u; pre_sh] ->
      let vq = call b TB256 "ptlf_isa_b8_set1" [q_max_u] in
      let i = vreg b TI64 in mov b i (c64 b 0);
      while_cond b
        (fun () -> bin64 b B64CmpULe (bin64 b B64Add i (c64 b 8)) n)
        (fun () ->
          let v = vreg b TB256 in
          mov b v (call b TB256 "ptlf_ext_isa_rot_fx_exact_b8" [vq; load_b8_u16_zext b (ptr_idx2 b src i)]);
          if_then b (bin b BCmpGt pre_sh (c32 b 0)) (fun () ->
            mov b v (call b TB256 "ptlf_isa_b8_sra_var" [v; pre_sh]));
          b256_store b (ptr_idx4 b dst i) v;
          mov b i (bin64 b B64Add i (c64 b 8)));
      while_cond b
        (fun () -> bin64 b B64CmpULt i n)
        (fun () ->
          let v = vreg b TI32 in
          mov b v (call b TI32 "ptlf_ext_m_rot_fx_exact" [q_max_u; ld b WU16 (ptr_idx2 b src i) 0]);
          if_then b (bin b BCmpGt pre_sh (c32 b 0)) (fun () -> mov b v (bin b BAsr v pre_sh));
          st b WI32 (ptr_idx4 b dst i) 0 v;
          mov b i (bin64 b B64Add i (c64 b 1)));
      term b TRetVoid | _ -> assert false);

  def_fn "ptlf_mirror_sign32_p16" [("tmp", TPtr); ("src", TPtr); ("len", TI64)] TVoid
    (fun b -> function [tmp; src; len] ->
      let mask = c64L b 2272753800L in
      if_else b (bin64 b B64CmpEq len (c64 b 32))
        (fun () ->
          for_u64 b (c64 b 0) (c64 b 32) (c64 b 1) (fun i ->
            let cv = ld b WU16 (ptr_idx2 b src i) 0 in
            let bit = i64_to_i32 b (bin64 b B64And (bin64 b B64Shr mask i) (c64 b 1)) in
            let ov = vreg b TI32 in
            if_else b bit (fun () -> mov b ov (call b TI32 "p16_neg" [cv])) (fun () -> mov b ov cv);
            st b WU16 (ptr_idx2 b tmp i) 0 ov))
        (fun () ->
          let period = bin64 b B64Shl len (c64 b 1) in
          for_u64 b (c64 b 0) (c64 b 32) (c64 b 1) (fun i ->
            let m = bin64 b B64URem i period in
            let si = vreg b TI64 in
            if_else b (bin64 b B64CmpULt m len)
              (fun () -> mov b si m)
              (fun () -> mov b si (bin64 b B64Sub (bin64 b B64Sub period (c64 b 1)) m));
            let cv = ld b WU16 (ptr_idx2 b src si) 0 in
            let bit = i64_to_i32 b (bin64 b B64And (bin64 b B64Shr mask i) (c64 b 1)) in
            let ov = vreg b TI32 in
            if_else b bit (fun () -> mov b ov (call b TI32 "p16_neg" [cv])) (fun () -> mov b ov cv);
            st b WU16 (ptr_idx2 b tmp i) 0 ov));
      term b TRetVoid | _ -> assert false);

  def_fn "ptlf_pad_rot32_simd" [("rot32", TPtr); ("src", TPtr); ("len", TI64)] TVoid
    (fun b -> function [rot32; src; len] ->
      if_else b (bin64 b B64CmpEq len (c64 b 0))
        (fun () -> zero_mem b rot32 (c64 b 64))
        (fun () ->
          let tmp = alloca b 64 in
          callv b "ptlf_mirror_sign32_p16" [tmp; src; len];
          let r_max = call b TI32 "ptlf_p16_max_r_vec_simd" [tmp; c64 b 32] in
          if_else b (bin b BCmpEq r_max (c32 b 0))
            (fun () -> zero_mem b rot32 (c64 b 64))
            (fun () ->
              let q_max_u = bin b BU32Shr r_max (c32 b 8) in
              let q_out = bin b BSub (bin b BSub q_max_u (c32 b 64)) (c32 b 3) in
              let fx = alloca b 128 in
              callv b "ptlf_decode_rot_fx_vec_simd" [fx; tmp; c64 b 32; q_max_u];
              callv b "ptlf_fwht32_i32_simd" [fx];
              let sc = vreg b TI32 in mov b sc (c32 b 16384);
              if_then b (bin64 b B64CmpULt len (c64 b 32)) (fun () ->
                let n16 = call b TI32 "p16_of_pos_int" [i64_to_i32 b len] in
                let d32 = call b TI32 "p16_of_pos_int" [c32 b 32] in
                mov b sc (call b TI32 "p16_sqrt" [call b TI32 "p16_div" [n16; d32]]));
              for_u64 b (c64 b 0) (c64 b 32) (c64 b 1) (fun i ->
                let v = ld b WI32 (ptr_idx4 b fx i) 0 in
                if_else b (bin b BCmpEq v (c32 b 0))
                  (fun () -> st b WU16 (ptr_idx2 b rot32 i) 0 (c32 b 0))
                  (fun () ->
                    let neg = bin b BCmpLt v (c32 b 0) in
                    let mag = unop b UAbs v in
                    let code = vreg b TI32 in
                    mov b code (call b TI32 "p16_encode_mant" [neg; q_out; bin b BLsl mag (c32 b 11)]);
                    if_then b (bin b BCmpNe sc (c32 b 16384)) (fun () -> mov b code (call b TI32 "p16_mul" [code; sc]));
                    st b WU16 (ptr_idx2 b rot32 i) 0 code))));
      term b TRetVoid | _ -> assert false);

  (* Binary block-diagonal Hadamard on fx[0..len-1] for 0 < len < 32 (ptlf_hadamard.v):
     splits len into disjoint power-of-2 blocks (16, 8, 4, 2, 1), scales each H_{2^k}
     by sqrt(32 / 2^k) so T^T T = 32*I_len, and leaves fx[len..31] strictly 0. *)
  def_fn "ptlf_fwht_block_diag_i32" [("fx", TPtr); ("len", TI64)] TVoid
    (fun b -> function [fx; len] ->
      let fwht_sub off m =
        let rec stage s =
          if s < m then begin
            let step = s * 2 in
            for_u64 b (c64 b 0) (c64 b m) (c64 b step) (fun i ->
              for_u64 b (c64 b 0) (c64 b s) (c64 b 1) (fun j ->
                let p0 = ptr_idx4 b fx (bin64 b B64Add off (bin64 b B64Add i j)) in
                let p1 = ptr_idx4 b fx (bin64 b B64Add off (bin64 b B64Add (bin64 b B64Add i j) (c64 b s))) in
                let va = ld b WI32 p0 0 in
                let vb = ld b WI32 p1 0 in
                st b WI32 p0 0 (bin b BAdd va vb);
                st b WI32 p1 0 (bin b BSub va vb)));
            stage step
          end
        in
        stage 1
      in
      let scale_sqrt2_sh v sh half_i =
        let neg = bin b BCmpLt v (c32 b 0) in
        let av = i32_to_i64z b (unop b UAbs v) in
        let prod = bin64 b B64Add (bin64 b B64Mul av (c64 b 46341)) (c64 b half_i) in
        let q = i64_to_i32 b (bin64 b B64Shr prod (c64 b sh)) in
        let out = vreg b TI32 in
        if_else b neg (fun () -> mov b out (unop b UNeg q)) (fun () -> mov b out q);
        out
      in
      let off = vreg b TI64 in mov b off (c64 b 0);
      (* Bit 4: m = 16, scale = sqrt(2) = 46341 / 32768 *)
      if_then b (bin64 b B64CmpNe (bin64 b B64And len (c64 b 16)) (c64 b 0)) (fun () ->
        fwht_sub off 16;
        for_u64 b (c64 b 0) (c64 b 16) (c64 b 1) (fun i ->
          let p = ptr_idx4 b fx (bin64 b B64Add off i) in
          st b WI32 p 0 (scale_sqrt2_sh (ld b WI32 p 0) 15 16384));
        mov b off (bin64 b B64Add off (c64 b 16)));
      (* Bit 3: m = 8, scale = 2 (exact << 1) *)
      if_then b (bin64 b B64CmpNe (bin64 b B64And len (c64 b 8)) (c64 b 0)) (fun () ->
        fwht_sub off 8;
        for_u64 b (c64 b 0) (c64 b 8) (c64 b 1) (fun i ->
          let p = ptr_idx4 b fx (bin64 b B64Add off i) in
          st b WI32 p 0 (bin b BLsl (ld b WI32 p 0) (c32 b 1)));
        mov b off (bin64 b B64Add off (c64 b 8)));
      (* Bit 2: m = 4, scale = 2*sqrt(2) = 46341 / 16384 *)
      if_then b (bin64 b B64CmpNe (bin64 b B64And len (c64 b 4)) (c64 b 0)) (fun () ->
        fwht_sub off 4;
        for_u64 b (c64 b 0) (c64 b 4) (c64 b 1) (fun i ->
          let p = ptr_idx4 b fx (bin64 b B64Add off i) in
          st b WI32 p 0 (scale_sqrt2_sh (ld b WI32 p 0) 14 8192));
        mov b off (bin64 b B64Add off (c64 b 4)));
      (* Bit 1: m = 2, scale = 4 (exact << 2) *)
      if_then b (bin64 b B64CmpNe (bin64 b B64And len (c64 b 2)) (c64 b 0)) (fun () ->
        fwht_sub off 2;
        for_u64 b (c64 b 0) (c64 b 2) (c64 b 1) (fun i ->
          let p = ptr_idx4 b fx (bin64 b B64Add off i) in
          st b WI32 p 0 (bin b BLsl (ld b WI32 p 0) (c32 b 2)));
        mov b off (bin64 b B64Add off (c64 b 2)));
      (* Bit 0: m = 1, scale = 4*sqrt(2) = 46341 / 8192 *)
      if_then b (bin64 b B64CmpNe (bin64 b B64And len (c64 b 1)) (c64 b 0)) (fun () ->
        let p = ptr_idx4 b fx off in
        st b WI32 p 0 (scale_sqrt2_sh (ld b WI32 p 0) 13 4096));
      term b TRetVoid | _ -> assert false);

  def_fn "ptlf_pad_rot32_exact" [("rot32", TPtr); ("src", TPtr); ("len", TI64)] TVoid
    (fun b -> function [rot32; src; len] ->
      if_else b (bin64 b B64CmpEq len (c64 b 0))
        (fun () -> zero_mem b rot32 (c64 b 64))
        (fun () ->
          let tmp = alloca b 64 in
          let is_tail = bin64 b B64CmpULt len (c64 b 32) in
          if_else b is_tail
            (fun () ->
              zero_mem b tmp (c64 b 64);
              for_u64 b (c64 b 0) len (c64 b 1) (fun i ->
                st b WU16 (ptr_idx2 b tmp i) 0 (ld b WU16 (ptr_idx2 b src i) 0)))
            (fun () -> callv b "ptlf_mirror_sign32_p16" [tmp; src; c64 b 32]);
          let r_max = call b TI32 "ptlf_p16_max_r_vec_simd" [tmp; c64 b 32] in
          if_else b (bin b BCmpEq r_max (c32 b 0))
            (fun () -> zero_mem b rot32 (c64 b 64))
            (fun () ->
              let q_max_u = bin b BU32Shr r_max (c32 b 8) in
              let q_out = bin b BSub (bin b BSub q_max_u (c32 b 64)) (c32 b 3) in
              let fx = alloca b 128 in
              callv b "ptlf_decode_rot_fx_exact_vec_simd" [fx; tmp; c64 b 32; q_max_u; c32 b 0];
              if_else b is_tail
                (fun () -> callv b "ptlf_fwht_block_diag_i32" [fx; len])
                (fun () -> callv b "ptlf_fwht32_i32_simd" [fx]);
              for_u64 b (c64 b 0) (c64 b 32) (c64 b 1) (fun i ->
                let v = ld b WI32 (ptr_idx4 b fx i) 0 in
                if_else b (bin b BCmpEq v (c32 b 0))
                  (fun () -> st b WU16 (ptr_idx2 b rot32 i) 0 (c32 b 0))
                  (fun () ->
                    let neg = bin b BCmpLt v (c32 b 0) in
                    let mag = unop b UAbs v in
                    let code = call b TI32 "p16_encode_mant" [neg; q_out; call b TI32 "ptlf_ext_m_mul_32_div_49" [mag]] in
                    st b WU16 (ptr_idx2 b rot32 i) 0 code))));
      term b TRetVoid | _ -> assert false);

  def_fn "ptlf_pack_poly_blk_u32" [("dst_u32", TPtr); ("qv", TPtr); ("B", TI32)] TVoid
    (fun b -> function [dst; qv; bpw] ->
      let lv = call b TI32 "ptlf_ext_m_lin_levels" [bpw] in
      let nlv = unop b UNeg lv in
      let q i = ld b WI32 qv (i * 4) in
      if_else b (bin b BCmpGe bpw (c32 b 9))
        (fun () ->
          for i = 0 to 7 do
            st b WI32 dst (i * 4) (call b TI32 "ptlf_ext_m_poly_pack3" [c32 b 9; q i; q (i + 8); q (i + 16)])
          done;
          st b WI32 dst 32 (call b TI32 "ptlf_ext_m_poly_pack3" [c32 b 9; q 24; q 28; q 27]);
          st b WI32 dst 36 (call b TI32 "ptlf_ext_m_poly_pack3" [c32 b 9; q 25; q 29; q 31]);
          st b WI32 dst 40 (call b TI32 "ptlf_ext_m_poly_pack3" [c32 b 9; q 26; q 30; nlv]))
        (fun () ->
          if_else b (bin b BCmpGe bpw (c32 b 7))
            (fun () ->
              for i = 0 to 7 do
                st b WI32 dst (i * 4) (call b TI32 "ptlf_ext_m_poly_pack4" [c32 b 7; q i; q (i + 8); q (i + 16); q (i + 24)])
              done)
            (fun () ->
              if_else b (bin b BCmpGe bpw (c32 b 5))
                (fun () ->
                  for i = 0 to 3 do
                    st b WI32 dst (i * 4) (call b TI32 "ptlf_ext_m_poly_pack5" [c32 b 5; q i; q (i + 8); q (i + 16); q (i + 24); q (i * 8 + 7)])
                  done;
                  for i = 4 to 6 do
                    st b WI32 dst (i * 4) (call b TI32 "ptlf_ext_m_poly_pack5" [c32 b 5; q i; q (i + 8); q (i + 16); q (i + 24); nlv])
                  done)
                (fun () ->
                  for i = 0 to 3 do
                    st b WI32 dst (i * 4) (call b TI32 "ptlf_ext_m_poly_pack8"
                      [c32 b 3; q i; q (i + 4); q (i + 8); q (i + 12); q (i + 16); q (i + 20); q (i + 24); q (i + 28)])
                  done)));
      term b TRetVoid | _ -> assert false);

  def_fn "ptlf_rot32_to_m9_act_tail" [("dst_u32", TPtr); ("dst_i16", TPtr); ("out_sc", TPtr); ("src", TPtr); ("len", TI64)] TVoid
    (fun b -> function [dst_u32; dst_i16; out_sc; src; len] ->
      let zero_out () =
        if_then b (bin64 b B64CmpNe dst_u32 (c64 b 0)) (fun () ->
          let zqv = alloca b 128 in zero_mem b zqv (c64 b 128);
          callv b "ptlf_pack_poly_blk_u32" [dst_u32; zqv; c32 b 9]);
        if_then b (bin64 b B64CmpNe dst_i16 (c64 b 0)) (fun () -> zero_mem b dst_i16 (c64 b 64));
        st b WU16 out_sc 0 (c32 b 0)
      in
      if_else b (bin64 b B64CmpEq len (c64 b 0)) zero_out (fun () ->
        let tmp = alloca b 64 in
        zero_mem b tmp (c64 b 64);
        for_u64 b (c64 b 0) len (c64 b 1) (fun i ->
          st b WU16 (ptr_idx2 b tmp i) 0 (ld b WU16 (ptr_idx2 b src i) 0));
        let r_max = call b TI32 "ptlf_p16_max_r_vec_simd" [tmp; c64 b 32] in
        if_else b (bin b BCmpEq r_max (c32 b 0)) zero_out (fun () ->
          let q_max_u = bin b BU32Shr r_max (c32 b 8) in
          let q_max = bin b BSub q_max_u (c32 b 64) in
          let fx = alloca b 128 in
          callv b "ptlf_decode_rot_fx_vec_simd" [fx; tmp; c64 b 32; q_max_u];
          callv b "ptlf_fwht_block_diag_i32" [fx; len];
          let vfx = load_b32_i32 b fx in
          let max_abs = call b TI32 "ptlf_ext_isa_max_abs_b32" [vfx] in
          if_else b (bin b BCmpEq max_abs (c32 b 0)) zero_out (fun () ->
            let sc = call b TI32 "p16_encode_mant" [c32 b 0; bin b BSub q_max (c32 b 3); bin b BLsl max_abs (c32 b 11)] in
            st b WU16 out_sc 0 sc;
            let rec_v = call b TI32 "ptlf_ext_m_quant_lin_rec" [c32 b 9; max_abs] in
            let vq = call b (TStruct "b32_i32_t") "ptlf_ext_isa_quant32_signed_b32" [vfx; c32 b 511; rec_v; c32 b 0] in
            if_then b (bin64 b B64CmpNe dst_i16 (c64 b 0)) (fun () ->
              store_b32_i16 b dst_i16 (call b (TStruct "b32_i16_t") "ptlf_ext_isa_pack_i32_to_i16_b32" [vq]));
            if_then b (bin64 b B64CmpNe dst_u32 (c64 b 0)) (fun () ->
              let qv = alloca b 128 in
              store_b32_i32 b qv vq;
              callv b "ptlf_pack_poly_blk_u32" [dst_u32; qv; c32 b 9]))));
      term b TRetVoid | _ -> assert false);

  def_fn "ptlf_rot32_to_m9_act_simd" [("dst_u32", TPtr); ("dst_i16", TPtr); ("out_sc", TPtr); ("src", TPtr); ("len", TI64)] TVoid
    (fun b -> function [dst_u32; dst_i16; out_sc; src; len] ->
      if_else b (bin64 b B64CmpULt len (c64 b 32))
        (fun () -> callv b "ptlf_rot32_to_m9_act_tail" [dst_u32; dst_i16; out_sc; src; len])
        (fun () ->
          let zero_out () =
            if_then b (bin64 b B64CmpNe dst_u32 (c64 b 0)) (fun () ->
              let zqv = alloca b 128 in zero_mem b zqv (c64 b 128);
              callv b "ptlf_pack_poly_blk_u32" [dst_u32; zqv; c32 b 9]);
            if_then b (bin64 b B64CmpNe dst_i16 (c64 b 0)) (fun () -> zero_mem b dst_i16 (c64 b 64));
            st b WU16 out_sc 0 (c32 b 0)
          in
          let tmp = alloca b 64 in
          callv b "ptlf_mirror_sign32_p16" [tmp; src; c64 b 32];
          let r_max = call b TI32 "ptlf_p16_max_r_vec_simd" [tmp; c64 b 32] in
          if_else b (bin b BCmpEq r_max (c32 b 0)) zero_out (fun () ->
            let q_max_u = bin b BU32Shr r_max (c32 b 8) in
            let q_max = bin b BSub q_max_u (c32 b 64) in
            let fx = alloca b 128 in
            callv b "ptlf_decode_rot_fx_vec_simd" [fx; tmp; c64 b 32; q_max_u];
            let vfx = call b (TStruct "b32_i32_t") "ptlf_ext_isa_fwht32_b32" [load_b32_i32 b fx] in
            let max_abs = call b TI32 "ptlf_ext_isa_max_abs_b32" [vfx] in
            if_else b (bin b BCmpEq max_abs (c32 b 0)) zero_out (fun () ->
              let sc = call b TI32 "p16_encode_mant" [c32 b 0; bin b BSub q_max (c32 b 3); bin b BLsl max_abs (c32 b 11)] in
              st b WU16 out_sc 0 sc;
              let rec_v = call b TI32 "ptlf_ext_m_quant_lin_rec" [c32 b 9; max_abs] in
              let vq = call b (TStruct "b32_i32_t") "ptlf_ext_isa_quant32_signed_b32" [vfx; c32 b 511; rec_v; c32 b 0] in
              if_then b (bin64 b B64CmpNe dst_i16 (c64 b 0)) (fun () ->
                store_b32_i16 b dst_i16 (call b (TStruct "b32_i16_t") "ptlf_ext_isa_pack_i32_to_i16_b32" [vq]));
              if_then b (bin64 b B64CmpNe dst_u32 (c64 b 0)) (fun () ->
                let qv = alloca b 128 in
                store_b32_i32 b qv vq;
                callv b "ptlf_pack_poly_blk_u32" [dst_u32; qv; c32 b 9]))));
      term b TRetVoid | _ -> assert false);

  def_fn "ptlf_quant32_exact_b8_all" [("qv", TPtr); ("fx", TPtr); ("max_abs", TI32); ("B", TI32)] TVoid
    (fun b -> function [qv; fx; max_abs; bpw] ->
      let run_b8 fn =
        for k = 0 to 3 do
          let off = c64 b (k * 32) in
          let r = call b TB256 fn [b256_load b (ptr_add b fx off); max_abs] in
          b256_store b (ptr_add b qv off) r
        done
      in
      if_else b (bin b BCmpGe bpw (c32 b 9)) (fun () -> run_b8 "ptlf_ext_isa_quant_exact_b9_b8") (fun () ->
        if_else b (bin b BCmpGe bpw (c32 b 7)) (fun () -> run_b8 "ptlf_ext_isa_quant_exact_b7_b8") (fun () ->
          if_else b (bin b BCmpGe bpw (c32 b 5)) (fun () -> run_b8 "ptlf_ext_isa_quant_exact_b5_b8") (fun () ->
            if_else b (bin b BCmpGe bpw (c32 b 3)) (fun () -> run_b8 "ptlf_ext_isa_quant_exact_b3_b8") (fun () ->
              for_u64 b (c64 b 0) (c64 b 32) (c64 b 1) (fun k ->
                let v = call b TI32 "ptlf_ext_m_quant_lin_exact" [c32 b 2; max_abs; ld b WI32 (ptr_idx4 b fx k) 0] in
                st b WI32 (ptr_idx4 b qv k) 0 v)))));
      term b TRetVoid | _ -> assert false);

  def_fn "ptlf_rot32_to_m_exact" [("dst_u32", TPtr); ("out_sc", TPtr); ("out_res_p16", TPtr); ("src", TPtr); ("len", TI64); ("B", TI32)] TVoid
    (fun b -> function [dst_u32; out_sc; out_res; src; len; bpw] ->
      let b_poly = vreg b TI32 in
      if_else b (bin b BCmpLe bpw (c32 b 2)) (fun () -> mov b b_poly (c32 b 3)) (fun () -> mov b b_poly bpw);
      let zero_out () =
        if_then b (bin64 b B64CmpNe dst_u32 (c64 b 0)) (fun () ->
          let zqv = alloca b 128 in zero_mem b zqv (c64 b 128);
          callv b "ptlf_pack_poly_blk_u32" [dst_u32; zqv; b_poly]);
        if_then b (bin64 b B64CmpNe out_res (c64 b 0)) (fun () -> zero_mem b out_res (c64 b 64));
        st b WU16 out_sc 0 (c32 b 0)
      in
      if_else b (bin64 b B64CmpEq len (c64 b 0)) zero_out (fun () ->
        let tmp = alloca b 64 in
        let is_tail = bin64 b B64CmpULt len (c64 b 32) in
        if_else b is_tail
          (fun () ->
            zero_mem b tmp (c64 b 64);
            for_u64 b (c64 b 0) len (c64 b 1) (fun i ->
              st b WU16 (ptr_idx2 b tmp i) 0 (ld b WU16 (ptr_idx2 b src i) 0)))
          (fun () -> callv b "ptlf_mirror_sign32_p16" [tmp; src; c64 b 32]);
        let r_max = call b TI32 "ptlf_p16_max_r_vec_simd" [tmp; c64 b 32] in
        if_else b (bin b BCmpEq r_max (c32 b 0)) zero_out (fun () ->
          let q_max_u = bin b BU32Shr r_max (c32 b 8) in
          let q_max = bin b BSub q_max_u (c32 b 64) in
          let fx = alloca b 128 in
          callv b "ptlf_decode_rot_fx_exact_vec_simd" [fx; tmp; c64 b 32; q_max_u; c32 b 0];
          if_else b is_tail
            (fun () -> callv b "ptlf_fwht_block_diag_i32" [fx; len])
            (fun () -> callv b "ptlf_fwht32_i32_simd" [fx]);
          let max_abs = call b TI32 "ptlf_ext_isa_max_abs_b32" [load_b32_i32 b fx] in
          if_else b (bin b BCmpEq max_abs (c32 b 0)) zero_out (fun () ->
            let sc = call b TI32 "p16_encode_mant" [c32 b 0; bin b BSub q_max (c32 b 3); call b TI32 "ptlf_ext_m_mul_32_div_49" [max_abs]] in
            st b WU16 out_sc 0 sc;
            let qv = alloca b 128 in
            callv b "ptlf_quant32_exact_b8_all" [qv; fx; max_abs; bpw];
            if_then b (bin64 b B64CmpNe dst_u32 (c64 b 0)) (fun () ->
              callv b "ptlf_pack_poly_blk_u32" [dst_u32; qv; b_poly]);
            if_then b (bin64 b B64CmpNe out_res (c64 b 0)) (fun () ->
              let lvls = call b TI32 "ptlf_ext_m32_levels" [bpw] in
              for_u64 b (c64 b 0) (c64 b 32) (c64 b 1) (fun i ->
                let recon = call b TI32 "ptlf_ext_m_recon_lin_exact" [lvls; ld b WI32 (ptr_idx4 b qv i) 0; max_abs] in
                let rfx = bin b BSub (ld b WI32 (ptr_idx4 b fx i) 0) recon in
                if_else b (bin b BCmpEq rfx (c32 b 0))
                  (fun () -> st b WU16 (ptr_idx2 b out_res i) 0 (c32 b 0))
                  (fun () ->
                    let neg = bin b BCmpLt rfx (c32 b 0) in
                    let rmag = unop b UAbs rfx in
                    let rc = call b TI32 "p16_encode_mant" [neg; bin b BSub q_max (c32 b 3); call b TI32 "ptlf_ext_m_mul_32_div_49" [rmag]] in
                    st b WU16 (ptr_idx2 b out_res i) 0 rc))))));
      term b TRetVoid | _ -> assert false);

  def_fn "ptlf_quant32_exact_m7_i8_simd" [("dst_i8", TPtr); ("hm", TPtr); ("max_abs", TI32)] TVoid
    (fun b -> function [dst; hm; max_abs] ->
      let q0 = call b TB256 "ptlf_ext_isa_quant_exact_b7_b8" [b256_load b hm; max_abs] in
      let q1 = call b TB256 "ptlf_ext_isa_quant_exact_b7_b8" [b256_load b (ptr_add b hm (c64 b 32)); max_abs] in
      let q2 = call b TB256 "ptlf_ext_isa_quant_exact_b7_b8" [b256_load b (ptr_add b hm (c64 b 64)); max_abs] in
      let q3 = call b TB256 "ptlf_ext_isa_quant_exact_b7_b8" [b256_load b (ptr_add b hm (c64 b 96)); max_abs] in
      let p01 = call b TB256 "ptlf_isa_b16_pack_s32" [q0; q1] in
      let p23 = call b TB256 "ptlf_isa_b16_pack_s32" [q2; q3] in
      b256_store b dst (call b TB256 "ptlf_isa_b32_pack_s16" [p01; p23]);
      term b TRetVoid | _ -> assert false);

  def_fn "ptlf_already_rot32_to_m9_simd" [("dst_i16", TPtr); ("out_sc", TPtr); ("rot32", TPtr)] TVoid
    (fun b -> function [dst; out_sc; rot32] ->
      let r_max = call b TI32 "ptlf_p16_max_r_vec_simd" [rot32; c64 b 32] in
      if_else b (bin b BCmpEq r_max (c32 b 0))
        (fun () -> zero_mem b dst (c64 b 64); st b WU16 out_sc 0 (c32 b 0))
        (fun () ->
          let q_max_u = bin b BU32Shr r_max (c32 b 8) in
          let q_max = bin b BSub q_max_u (c32 b 64) in
          let fx = alloca b 128 in
          callv b "ptlf_decode_rot_fx_vec_simd" [fx; rot32; c64 b 32; q_max_u];
          let vfx = load_b32_i32 b fx in
          let max_abs = call b TI32 "ptlf_ext_isa_max_abs_b32" [vfx] in
          if_else b (bin b BCmpEq max_abs (c32 b 0))
            (fun () -> zero_mem b dst (c64 b 64); st b WU16 out_sc 0 (c32 b 0))
            (fun () ->
              st b WU16 out_sc 0 (call b TI32 "p16_encode_mant" [c32 b 0; q_max; bin b BLsl max_abs (c32 b 11)]);
              let rec_v = call b TI32 "ptlf_ext_m_quant_lin_rec" [c32 b 9; max_abs] in
              let vq = call b (TStruct "b32_i32_t") "ptlf_ext_isa_quant32_signed_b32" [vfx; c32 b 511; rec_v; c32 b 0] in
              store_b32_i16 b dst (call b (TStruct "b32_i16_t") "ptlf_ext_isa_pack_i32_to_i16_b32" [vq])));
      term b TRetVoid | _ -> assert false);

  def_fn "ptlf_m9_dequant_block_p16" [("dst", TPtr); ("xq", TPtr); ("xsc", TI32); ("len", TI64)] TVoid
    (fun b -> function [dst; xq; xsc; len] ->
      if_then b (bin64 b B64CmpNe len (c64 b 0)) (fun () ->
        let r_sc = vreg b TI32 in mov b r_sc (bin b BAnd xsc (c32 b 32767));
        if_else b (bin b BCmpEq r_sc (c32 b 0))
          (fun () -> zero_mem b dst (bin64 b B64Shl len (c64 b 1)))
          (fun () ->
            let sc_neg = bin b BCmpNe (bin b BAnd xsc (c32 b 32768)) (c32 b 0) in
            if_then b (bin64 b B64CmpULt len (c64 b 32)) (fun () ->
              let inv_pad = call b TI32 "p16_sqrt" [call b TI32 "p16_div" [call b TI32 "p16_of_pos_int" [c32 b 32]; call b TI32 "p16_of_pos_int" [i64_to_i32 b len]]] in
              mov b r_sc (call b TI32 "p16_code_r" [call b TI32 "p16_mul" [r_sc; inv_pad]]));
            let q_sc = bin b BSub (bin b BU32Shr r_sc (c32 b 8)) (c32 b 64) in
            let m_sc = call b TI32 "ptlf_mant_poly3_s32" [bin b BAnd r_sc (c32 b 255)] in
            let scaled = call b (TStruct "b32_i32_t") "ptlf_ext_isa_scale_i16_b32" [load_b32_i16 b xq; m_sc] in
            let fx = alloca b 128 in
            store_b32_i32 b fx (call b (TStruct "b32_i32_t") "ptlf_ext_isa_fwht32_b32" [scaled]);
            let mask = c64L b 2272753800L in
            for_u64 b (c64 b 0) len (c64 b 1) (fun i ->
              let v = ld b WI32 (ptr_idx4 b fx i) 0 in
              if_else b (bin b BCmpEq v (c32 b 0))
                (fun () -> st b WU16 (ptr_idx2 b dst i) 0 (c32 b 0))
                (fun () ->
                  let mbit = i64_to_i32 b (bin64 b B64And (bin64 b B64Shr mask i) (c64 b 1)) in
                  let neg = bin b BXor (bin b BXor (bin b BCmpLt v (c32 b 0)) sc_neg) mbit in
                  let av = unop b UAbs v in
                  let s_enc = bin b BZDiv (bin b BAdd (bin b BLsl av (c32 b 3)) (c32 b 255)) (c32 b 511) in
                  st b WU16 (ptr_idx2 b dst i) 0 (call b TI32 "p16_encode_mant" [neg; bin b BAdd q_sc (c32 b 3); bin b BLsl s_enc (c32 b 3)])))));
      term b TRetVoid | _ -> assert false);

  def_fn "ptlf_unrot32_p16_simd" [("dst", TPtr); ("rot32", TPtr)] TVoid (fun b -> function [dst; rot32] ->
    let q = alloca b 64 and sc = alloca b 16 in
    st b WU16 sc 0 (c32 b 0);
    callv b "ptlf_already_rot32_to_m9_simd" [q; sc; rot32];
    callv b "ptlf_m9_dequant_block_p16" [dst; q; ld b WU16 sc 0; c64 b 32];
    term b TRetVoid | _ -> assert false);

  def_fn "ptlf_m9_to_i8_block_simd" [("dst_i8", TPtr); ("src_i16", TPtr)] TVoid (fun b -> function [dst; src] ->
    b256_store b dst (call b TB256 "ptlf_ext_isa_m9_to_i8_b32" [load_b32_i16 b src]);
    term b TRetVoid | _ -> assert false);

  def_fn "ptlf_m9_compute_rel_scales_simd" [("x_rel", TPtr); ("out_tok_q", TPtr); ("out_tok_nz", TPtr); ("x_sc", TPtr); ("nb", TI64)] TVoid
    (fun b -> function [x_rel; out_q; out_nz; x_sc; nb] ->
      let rx_max = call b TI32 "ptlf_p16_max_r_vec_simd" [x_sc; nb] in
      if_else b (bin b BCmpEq rx_max (c32 b 0))
        (fun () ->
          st b WI16 out_q 0 (c32 b 0);
          st b WU16 out_nz 0 (c32 b 0);
          if_then b (bin64 b B64CmpUGt nb (c64 b 0)) (fun () -> zero_mem b x_rel (bin64 b B64Shl nb (c64 b 1))))
        (fun () ->
          let q_max_u = bin b BU32Shr rx_max (c32 b 8) in
          st b WI16 out_q 0 (bin b BSub q_max_u (c32 b 64));
          st b WU16 out_nz 0 (c32 b 1);
          let vq = v32_set1 b q_max_u in
          let lanes = v32_lanes b in
          let z = alloca b 64 and r = alloca b 64 in
          let bi = vreg b TI64 in mov b bi (c64 b 0);
          while_cond b
            (fun () -> bin64 b B64CmpULe (bin64 b B64Add bi lanes) nb)
            (fun () ->
              for_u64 b (c64 b 0) lanes (c64 b 1) (fun k ->
                st b WI32 (ptr_idx4 b z k) 0 (ld b WU16 (ptr_idx2 b x_sc (bin64 b B64Add bi k)) 0));
              v32_storeu b r (call b TV32 "ptlf_ext_isa_m_rel_scale_v32" [vq; v32_loadu b z]);
              for_u64 b (c64 b 0) lanes (c64 b 1) (fun k ->
                st b WI16 (ptr_idx2 b x_rel (bin64 b B64Add bi k)) 0 (ld b WI32 (ptr_idx4 b r k) 0));
              mov b bi (bin64 b B64Add bi lanes));
          while_cond b
            (fun () -> bin64 b B64CmpULt bi nb)
            (fun () ->
              let rv = call b TI32 "ptlf_ext_m_rel_scale_q12" [q_max_u; ld b WU16 (ptr_idx2 b x_sc bi) 0] in
              st b WI16 (ptr_idx2 b x_rel bi) 0 rv;
              mov b bi (bin64 b B64Add bi (c64 b 1))));
      term b TRetVoid | _ -> assert false);

  def_fn "ptlf_unpack_poly_m9_i16_simd" [("dst32", TPtr); ("u", TPtr)] TVoid (fun b -> function [dst; u] ->
    let r = call b (TStruct "b32_i16_t") "ptlf_ext_isa_unpack_m9_b32" [b256_load b u; load_b8_m9_tail b u] in
    store_b32_i16 b dst r;
    term b TRetVoid | _ -> assert false);

  def_fn "ptlf_unpack_poly_i8_simd" [("dst32", TPtr); ("u", TPtr); ("B", TI32)] TVoid (fun b -> function [dst; u; bpw] ->
    let wv = vreg b TB256 in
    if_else b (bin b BCmpGe bpw (c32 b 7))
      (fun () -> mov b wv (call b TB256 "ptlf_ext_isa_unpack_m7_b32" [b256_load b u]))
      (fun () ->
        if_else b (bin b BCmpGe bpw (c32 b 5))
          (fun () -> mov b wv (call b TB256 "ptlf_ext_isa_unpack_m5_b32" [load_b8_m5 b u]))
          (fun () -> mov b wv (call b TB256 "ptlf_ext_isa_unpack_m3_b32" [load_b8_4u32 b u])));
    b256_store b dst wv;
    term b TRetVoid | _ -> assert false);

  def_fn "ptlf_unpack_tile4_poly_m9_i16" [("dst_tile", TPtr); ("wu32_tile", TPtr); ("nb", TI64)] TVoid
    (fun b -> function [dst; wu; nb] ->
      for_u64 b (c64 b 0) nb (c64 b 1) (fun bi ->
        let wp = ptr_idx4 b wu (bin64 b B64Mul bi (c64 b 44)) in
        let dp = ptr_idx2 b dst (bin64 b B64Mul bi (c64 b 128)) in
        callv b "ptlf_unpack_poly_m9_i16_simd" [dp; wp];
        callv b "ptlf_unpack_poly_m9_i16_simd" [ptr_add b dp (c64 b 64);  ptr_add b wp (c64 b 44)];
        callv b "ptlf_unpack_poly_m9_i16_simd" [ptr_add b dp (c64 b 128); ptr_add b wp (c64 b 88)];
        callv b "ptlf_unpack_poly_m9_i16_simd" [ptr_add b dp (c64 b 192); ptr_add b wp (c64 b 132)]);
      term b TRetVoid | _ -> assert false);

  def_fn "ptlf_unpack_tile4_poly_i8" [("dst_tile", TPtr); ("wu32_tile", TPtr); ("nb", TI64); ("B", TI32)] TVoid
    (fun b -> function [dst; wu; nb; bpw] ->
      if_else b (bin b BCmpGe bpw (c32 b 7))
        (fun () ->
          for_u64 b (c64 b 0) nb (c64 b 1) (fun bi ->
            let wp = ptr_idx4 b wu (bin64 b B64Mul bi (c64 b 32)) in
            let dp = ptr_add b dst (bin64 b B64Mul bi (c64 b 128)) in
            for r = 0 to 3 do
              b256_store b (ptr_add b dp (c64 b (r * 32))) (call b TB256 "ptlf_ext_isa_unpack_m7_b32" [b256_load b (ptr_add b wp (c64 b (r * 32)))])
            done))
        (fun () ->
          if_else b (bin b BCmpGe bpw (c32 b 5))
            (fun () ->
              for_u64 b (c64 b 0) nb (c64 b 1) (fun bi ->
                let wp = ptr_idx4 b wu (bin64 b B64Mul bi (c64 b 28)) in
                let dp = ptr_add b dst (bin64 b B64Mul bi (c64 b 128)) in
                for r = 0 to 3 do
                  b256_store b (ptr_add b dp (c64 b (r * 32))) (call b TB256 "ptlf_ext_isa_unpack_m5_b32" [load_b8_m5 b (ptr_add b wp (c64 b (r * 28)))])
                done))
            (fun () ->
              for_u64 b (c64 b 0) nb (c64 b 1) (fun bi ->
                let wp = ptr_idx4 b wu (bin64 b B64Mul bi (c64 b 16)) in
                let dp = ptr_add b dst (bin64 b B64Mul bi (c64 b 128)) in
                let p01 = call b (TStruct "b32_pair_t") "ptlf_ext_isa_unpack2_m3_b32" [b256_load b wp] in
                let p23 = call b (TStruct "b32_pair_t") "ptlf_ext_isa_unpack2_m3_b32" [b256_load b (ptr_add b wp (c64 b 32))] in
                let v0 = vreg b TB256 and v1 = vreg b TB256 and v2 = vreg b TB256 and v3 = vreg b TB256 in
                ins b (IStructGet (v0, p01, "b32_pair_t", 0)); ins b (IStructGet (v1, p01, "b32_pair_t", 1));
                ins b (IStructGet (v2, p23, "b32_pair_t", 0)); ins b (IStructGet (v3, p23, "b32_pair_t", 1));
                b256_store b dp v0;
                b256_store b (ptr_add b dp (c64 b 32)) v1;
                b256_store b (ptr_add b dp (c64 b 64)) v2;
                b256_store b (ptr_add b dp (c64 b 96)) v3)));
      term b TRetVoid | _ -> assert false);
]
