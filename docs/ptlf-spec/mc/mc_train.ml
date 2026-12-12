(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* mc_train.ml -- Direct MIR implementations of pure-PTLF16 training     *)
(*   kernels (trig/RoPE, cross-entropy, RMSNorm fwd/bwd, SwiGLU bwd,     *)
(*   clamped SwiGLU, MoE routing, DeltaNet conv/rec fwd+bwd, Hadamard    *)
(*   H*D row/mat transforms, SGD-m7, AdamW-m7, stateless rung-step)      *)
(*   -> raw ELF64 machine code (zero C).                                 *)
(* ===================================================================== *)

open Mir
open Mc_lemmas
open Mc_simd
open Mc_simd_gemm
open Mc_simd_tiles

let ptlf_one16 = 16384

let sdiv_pos b x d =
  let r = vreg b TI32 in
  if_else b (bin b BCmpLt x (c32 b 0))
    (fun () -> mov b r (unop b UNeg (bin b BU32Div (unop b UNeg x) (c32 b d))))
    (fun () -> mov b r (bin b BU32Div x (c32 b d)));
  r

let train_funcs () : func list = [
  (* Helper: ptlf_p16_gt *)
  def_fn "ptlf_p16_gt" [("a", TI32); ("b", TI32)] TI32
    (fun b -> function [va; vb] ->
      term b (TRet (call b TI32 "ptlf_ext_p16_gt_signed_z" [va; vb])) | _ -> assert false);

  (* Helper: ptlf_bam_sincos_p16 *)
  def_fn "ptlf_bam_sincos_p16" [("ang", TI32); ("sin_qtr", TPtr); ("out_c", TPtr); ("out_s", TPtr)] TVoid
    (fun b -> function [ang; sin_qtr; out_c; out_s] ->
      let quad = bin b BU32Shr ang (c32 b 30) in
      let idx = bin b BAnd (bin b BU32Shr ang (c32 b 20)) (c32 b 1023) in
      let s0 = ld b WU16 (ptr_idx2 b sin_qtr (i32_to_i64z b idx)) 0 in
      let c0 = ld b WU16 (ptr_idx2 b sin_qtr (i32_to_i64z b (bin b BSub (c32 b 1024) idx))) 0 in
      if_else b (bin b BCmpEq quad (c32 b 0))
        (fun () -> st b WI16 out_c 0 c0; st b WI16 out_s 0 s0)
        (fun () ->
          if_else b (bin b BCmpEq quad (c32 b 1))
            (fun () -> st b WI16 out_c 0 (call b TI32 "p16_neg" [s0]); st b WI16 out_s 0 c0)
            (fun () ->
              if_else b (bin b BCmpEq quad (c32 b 2))
                (fun () -> st b WI16 out_c 0 (call b TI32 "p16_neg" [c0]); st b WI16 out_s 0 (call b TI32 "p16_neg" [s0]))
                (fun () -> st b WI16 out_c 0 s0; st b WI16 out_s 0 (call b TI32 "p16_neg" [c0]))));
      term b TRetVoid | _ -> assert false);

  (* 1. p16_angle_abs_q16_mod2pi *)
  def_fn "p16_angle_abs_q16_mod2pi" [("theta", TI32)] TI32
    (fun b -> function [theta] ->
      let ret = vreg b TI32 in mov b ret (c32 b 0);
      let r = call b TI32 "p16_code_r" [theta] in
      if_then b (bin b BCmpNe r (c32 b 0)) (fun () ->
        let q = bin b BSub (bin b BU32Shr r (c32 b 8)) (c32 b 64) in
        let k = bin b BAnd r (c32 b 255) in
        let mant = call b TPtr "p16_mant_table" [] in
        let rem = vreg b TI32 in
        mov b rem (bin b BLsl (ld b WI32 (ptr_idx4 b mant (i32_to_i64z b k)) 0) (c32 b 5));
        if_else b (bin b BCmpLt q (c32 b 0))
          (fun () ->
            let steps = unop b UNeg q in
            for_i32 b (c32 b 0) steps (c32 b 1) (fun _ ->
              if_then b (bin b BCmpNe rem (c32 b 0)) (fun () ->
                let va = bin b BU32Shr rem (c32 b 16) in
                let vb = bin b BAnd rem (c32 b 65535) in
                let t1 = bin b BU32Mul va (c32 b 35631) in
                let t2 = bin b BU32Shr (bin b BU32Add (bin b BU32Mul vb (c32 b 35631)) (c32 b 32768)) (c32 b 16) in
                mov b rem (bin b BU32Add t1 t2))))
          (fun () ->
            for_i32 b (c32 b 0) q (c32 b 1) (fun _ ->
              if_then b (bin b BCmpLt rem (c32 b 0)) (fun () ->
                mov b rem (bin b BU32Mod rem (c32 b 411775)));
              let va = bin b BU32Shr rem (c32 b 16) in
              let vb = bin b BAnd rem (c32 b 65535) in
              let t1 = bin b BU32Mul va (c32 b 55003) in
              let t2 = bin b BU32Shr (bin b BU32Add (bin b BU32Mul vb (c32 b 55003)) (c32 b 32768)) (c32 b 16) in
              let t3 = bin b BU32Shr (bin b BU32Mul va (c32 b 32550)) (c32 b 16) in
              mov b rem (bin b BU32Add (bin b BU32Add (bin b BU32Add rem t1) t2) t3)));
        mov b ret (bin b BU32Mod rem (c32 b 411775)));
      term b (TRet ret) | _ -> assert false);

  (* 2. p16_from_q15 *)
  def_fn "p16_from_q15" [("val", TI32)] TI32
    (fun b -> function [v] ->
      let ret = vreg b TI32 in mov b ret (c32 b 0);
      if_then b (bin b BCmpNe v (c32 b 0)) (fun () ->
        let neg = bin b BCmpLt v (c32 b 0) in
        let av = vreg b TI32 in
        if_else b neg (fun () -> mov b av (unop b UNeg v)) (fun () -> mov b av v);
        let mag = vreg b TI32 in
        if_else b (bin b BCmpGe av (c32 b 32768))
          (fun () -> mov b mag (c32 b ptlf_one16))
          (fun () -> mov b mag (call b TI32 "p16_div" [call b TI32 "p16_of_pos_int" [av]; c32 b 20753]));
        if_else b neg (fun () -> mov b ret (call b TI32 "p16_neg" [mag])) (fun () -> mov b ret mag));
      term b (TRet ret) | _ -> assert false);

  (* 3. p16_reduce_angle *)
  def_fn "p16_reduce_angle" [("theta", TI32)] TI32
    (fun b -> function [theta] ->
      let rem = call b TI32 "p16_angle_abs_q16_mod2pi" [theta] in
      let srem = vreg b TI32 in
      if_else b (bin b BCmpGt rem (c32 b 205887))
        (fun () -> mov b srem (bin b BSub rem (c32 b 411775)))
        (fun () -> mov b srem rem);
      if_then b (bin b BCmpNe (call b TI32 "p16_code_neg" [theta]) (c32 b 0)) (fun () ->
        mov b srem (unop b UNeg srem));
      let ret = vreg b TI32 in mov b ret (c32 b 0);
      if_then b (bin b BCmpNe srem (c32 b 0)) (fun () ->
        let neg = bin b BCmpLt srem (c32 b 0) in
        let av = vreg b TI32 in
        if_else b neg (fun () -> mov b av (unop b UNeg srem)) (fun () -> mov b av srem);
        let mag = call b TI32 "p16_div" [call b TI32 "p16_of_pos_int" [av]; c32 b 21044] in
        if_else b neg (fun () -> mov b ret (call b TI32 "p16_neg" [mag])) (fun () -> mov b ret mag));
      term b (TRet ret) | _ -> assert false);

  (* 4. p16_sincos *)
  def_fn "p16_sincos" [("theta", TI32); ("out_sin", TPtr); ("out_cos", TPtr)] TVoid
    (fun b -> function [theta; out_sin; out_cos] ->
      if_else b (bin b BCmpEq (call b TI32 "p16_code_r" [theta]) (c32 b 0))
        (fun () ->
          st b WI16 out_sin 0 (c32 b 0);
          st b WI16 out_cos 0 (c32 b ptlf_one16))
        (fun () ->
          let neg = call b TI32 "p16_code_neg" [theta] in
          let rem = call b TI32 "p16_angle_abs_q16_mod2pi" [theta] in
          let quad_u = bin b BU32Div (bin b BU32Add rem (c32 b 51472)) (c32 b 102944) in
          let u_q16 = bin b BSub rem (bin b BU32Mul quad_u (c32 b 102944)) in
          let u = bin b BAsr u_q16 (c32 b 1) in
          let quad = bin b BAnd quad_u (c32 b 3) in
          let u2 = bin b BAsr (bin b BMul u u) (c32 b 15) in
          let u4 = bin b BAsr (bin b BMul u2 u2) (c32 b 15) in
          let c_q15 = bin b BAdd (bin b BSub (c32 b 32768) (bin b BAsr u2 (c32 b 1))) (sdiv_pos b u4 24) in
          let u3 = bin b BAsr (bin b BMul u u2) (c32 b 15) in
          let u5 = bin b BAsr (bin b BMul u u4) (c32 b 15) in
          let s_q15 = bin b BAdd (bin b BSub u (sdiv_pos b u3 6)) (sdiv_pos b u5 120) in
          let sn = vreg b TI32 in mov b sn (c32 b 0);
          let cs = vreg b TI32 in mov b cs (c32 b 32768);
          if_else b (bin b BCmpEq quad (c32 b 0))
            (fun () -> mov b sn s_q15; mov b cs c_q15)
            (fun () ->
              if_else b (bin b BCmpEq quad (c32 b 1))
                (fun () -> mov b sn c_q15; mov b cs (unop b UNeg s_q15))
                (fun () ->
                  if_else b (bin b BCmpEq quad (c32 b 2))
                    (fun () -> mov b sn (unop b UNeg s_q15); mov b cs (unop b UNeg c_q15))
                    (fun () -> mov b sn (unop b UNeg c_q15); mov b cs s_q15)));
          if_then b (bin b BCmpNe neg (c32 b 0)) (fun () -> mov b sn (unop b UNeg sn));
          st b WI16 out_sin 0 (call b TI32 "p16_from_q15" [sn]);
          st b WI16 out_cos 0 (call b TI32 "p16_from_q15" [cs]));
      term b TRetVoid | _ -> assert false);

  (* 5. ptlf_p16_cross_entropy_grad *)
  def_fn "ptlf_p16_cross_entropy_grad"
    [("dlogits", TPtr); ("logits", TPtr); ("targets", TPtr); ("n_tokens", TI64); ("n_vocab", TI64)] TI32
    (fun b -> function [dlogits; logits; targets; n_tokens; n_vocab] ->
      let ret = vreg b TI32 in mov b ret (c32 b 0);
      if_then b (bin b BAnd (bin64 b B64CmpNe n_tokens (c64 b 0)) (bin64 b B64CmpNe n_vocab (c64 b 0))) (fun () ->
        let inv_nt = call b TI32 "p16_div" [c32 b ptlf_one16; call b TI32 "p16_of_pos_int" [i64_to_i32 b n_tokens]] in
        let losses = call b TPtr "calloc" [n_tokens; c64 b 2] in
        for_u64 b (c64 b 0) n_tokens (c64 b 1) (fun t ->
          let off_t = bin64 b B64Mul t n_vocab in
          let z = ptr_idx2 b logits off_t in
          let dz = ptr_idx2 b dlogits off_t in
          let m = vreg b TI32 in mov b m (ld b WU16 z 0);
          for_u64 b (c64 b 1) n_vocab (c64 b 1) (fun v ->
            let zv = ld b WU16 (ptr_idx2 b z v) 0 in
            if_then b (bin b BCmpNe (call b TI32 "p16_le_signed" [m; zv]) (c32 b 0)) (fun () -> mov b m zv));
          for_u64 b (c64 b 0) n_vocab (c64 b 1) (fun v ->
            let zv = ld b WU16 (ptr_idx2 b z v) 0 in
            st b WI16 (ptr_idx2 b dz v) 0 (call b TI32 "p16_exp" [call b TI32 "p16_sub" [zv; m]]));
          let sv = vreg b TI32 in mov b sv (c32 b 0);
          for_u64 b (c64 b 0) n_vocab (c64 b 65536) (fun off ->
            let len = min_u64 b (bin64 b B64Sub n_vocab off) (c64 b 65536) in
            mov b sv (call b TI32 "p16_add" [sv; call b TI32 "ptlf_p16_sum_n_vec" [ptr_idx2 b dz off; len]]));
          for_u64 b (c64 b 0) n_vocab (c64 b 1) (fun v ->
            let p = ptr_idx2 b dz v in
            st b WI16 p 0 (call b TI32 "p16_div" [ld b WU16 p 0; sv]));
          let y = ld b WI32 (ptr_idx4 b targets t) 0 in
          if_then b (bin b BAnd (bin b BCmpGe y (c32 b 0)) (bin64 b B64CmpULt (i32_to_i64z b y) n_vocab)) (fun () ->
            let y64 = i32_to_i64z b y in
            let loss_t = call b TI32 "p16_sub" [call b TI32 "p16_ln" [sv]; call b TI32 "p16_sub" [ld b WU16 (ptr_idx2 b z y64) 0; m]] in
            st b WI16 (ptr_idx2 b losses t) 0 loss_t;
            let py = ptr_idx2 b dz y64 in
            st b WI16 py 0 (call b TI32 "p16_sub" [ld b WU16 py 0; c32 b ptlf_one16]));
          for_u64 b (c64 b 0) n_vocab (c64 b 1) (fun v ->
            let p = ptr_idx2 b dz v in
            st b WI16 p 0 (call b TI32 "p16_mul" [ld b WU16 p 0; inv_nt])));
        let total_loss = call b TI32 "p16_sum_n" [losses; n_tokens] in
        callv b "free" [losses];
        mov b ret (call b TI32 "p16_mul" [total_loss; inv_nt]));
      term b (TRet ret) | _ -> assert false);

  (* 6. ptlf_p16_rmsnorm_fwd_save *)
  def_fn "ptlf_p16_rmsnorm_fwd_save"
    [("dst", TPtr); ("irms_out", TPtr); ("x", TPtr); ("gamma", TPtr);
     ("eps", TI32); ("n_tokens", TI64); ("n_cols", TI64)] TVoid
    (fun b -> function [dst; irms_out; x; gamma; eps; n_tokens; n_cols] ->
      let n_p16 = call b TI32 "p16_of_pos_int" [i64_to_i32 b n_cols] in
      let sq = call b TPtr "malloc" [bin64 b B64Shl n_cols (c64 b 1)] in
      for_u64 b (c64 b 0) n_tokens (c64 b 1) (fun t ->
        let px = ptr_idx2 b x (bin64 b B64Mul t n_cols) in
        let pd = ptr_idx2 b dst (bin64 b B64Mul t n_cols) in
        callv b "ptlf_p16_mul_vec" [sq; px; px; n_cols];
        let mean_sq = call b TI32 "p16_div" [call b TI32 "ptlf_p16_sum_n_vec" [sq; n_cols]; n_p16] in
        let irms = call b TI32 "p16_rsqrt" [call b TI32 "p16_add" [mean_sq; eps]] in
        st b WI16 (ptr_idx2 b irms_out t) 0 irms;
        callv b "ptlf_p16_mul_scalar_vec" [pd; px; irms; n_cols];
        if_then b (bin64 b B64CmpNe gamma (c64 b 0)) (fun () ->
          callv b "ptlf_p16_mul_vec" [pd; pd; gamma; n_cols]));
      callv b "free" [sq];
      term b TRetVoid | _ -> assert false);

  (* 7. ptlf_p16_rmsnorm_bwd *)
  def_fn "ptlf_p16_rmsnorm_bwd"
    [("dx", TPtr); ("dgamma", TPtr); ("dy", TPtr); ("x", TPtr);
     ("gamma", TPtr); ("irms", TPtr); ("n_tokens", TI64); ("n_cols", TI64)] TVoid
    (fun b -> function [dx; dgamma; dy; x; gamma; irms; n_tokens; n_cols] ->
      let n_p16 = call b TI32 "p16_of_pos_int" [i64_to_i32 b n_cols] in
      if_then b (bin64 b B64CmpNe dgamma (c64 b 0)) (fun () ->
        ignore (call b TPtr "memset" [dgamma; c32 b 0; bin64 b B64Shl n_cols (c64 b 1)]));
      let u = call b TPtr "malloc" [bin64 b B64Shl n_cols (c64 b 1)] in
      let g = call b TPtr "malloc" [bin64 b B64Shl n_cols (c64 b 1)] in
      let gu = call b TPtr "malloc" [bin64 b B64Shl n_cols (c64 b 1)] in
      for_u64 b (c64 b 0) n_tokens (c64 b 1) (fun t ->
        let off = bin64 b B64Mul t n_cols in
        let px = ptr_idx2 b x off in
        let pdy = ptr_idx2 b dy off in
        let pdx = ptr_idx2 b dx off in
        let ir = ld b WU16 (ptr_idx2 b irms t) 0 in
        for_u64 b (c64 b 0) n_cols (c64 b 1) (fun i ->
          let ui = call b TI32 "p16_mul" [ld b WU16 (ptr_idx2 b px i) 0; ir] in
          st b WI16 (ptr_idx2 b u i) 0 ui;
          let dyi = ld b WU16 (ptr_idx2 b pdy i) 0 in
          if_then b (bin64 b B64CmpNe dgamma (c64 b 0)) (fun () ->
            let dg_p = ptr_idx2 b dgamma i in
            st b WI16 dg_p 0 (call b TI32 "p16_add" [ld b WU16 dg_p 0; call b TI32 "p16_mul" [dyi; ui]]));
          let gi = vreg b TI32 in
          if_else b (bin64 b B64CmpNe gamma (c64 b 0))
            (fun () -> mov b gi (call b TI32 "p16_mul" [dyi; ld b WU16 (ptr_idx2 b gamma i) 0]))
            (fun () -> mov b gi dyi);
          st b WI16 (ptr_idx2 b g i) 0 gi;
          st b WI16 (ptr_idx2 b gu i) 0 (call b TI32 "p16_mul" [gi; ui]));
        let dot_gu = call b TI32 "p16_div" [call b TI32 "ptlf_p16_sum_n_vec" [gu; n_cols]; n_p16] in
        for_u64 b (c64 b 0) n_cols (c64 b 1) (fun i ->
          let gi = ld b WU16 (ptr_idx2 b g i) 0 in
          let ui = ld b WU16 (ptr_idx2 b u i) 0 in
          st b WI16 (ptr_idx2 b pdx i) 0
            (call b TI32 "p16_mul" [ir; call b TI32 "p16_sub" [gi; call b TI32 "p16_mul" [ui; dot_gu]]])));
      callv b "free" [u]; callv b "free" [g]; callv b "free" [gu];
      term b TRetVoid | _ -> assert false);

  (* 8. ptlf_p16_rmsnorm_head_fwd_save *)
  def_fn "ptlf_p16_rmsnorm_head_fwd_save"
    [("dst", TPtr); ("irms_out", TPtr); ("x", TPtr); ("gamma", TPtr);
     ("eps", TI32); ("n_tokens", TI64); ("n_head", TI64); ("head_dim", TI64)] TVoid
    (fun b -> function [dst; irms_out; x; gamma; eps; n_tokens; n_head; head_dim] ->
      callv b "ptlf_p16_rmsnorm_fwd_save" [dst; irms_out; x; gamma; eps; bin64 b B64Mul n_tokens n_head; head_dim];
      term b TRetVoid | _ -> assert false);

  (* 9. ptlf_p16_rmsnorm_head_bwd *)
  def_fn "ptlf_p16_rmsnorm_head_bwd"
    [("dx", TPtr); ("dgamma", TPtr); ("dy", TPtr); ("x", TPtr);
     ("gamma", TPtr); ("irms", TPtr); ("n_tokens", TI64); ("n_head", TI64); ("head_dim", TI64)] TVoid
    (fun b -> function [dx; dgamma; dy; x; gamma; irms; n_tokens; n_head; head_dim] ->
      callv b "ptlf_p16_rmsnorm_bwd" [dx; dgamma; dy; x; gamma; irms; bin64 b B64Mul n_tokens n_head; head_dim];
      term b TRetVoid | _ -> assert false);

  (* 10. ptlf_train_fill_rope_angles *)
  def_fn "ptlf_train_fill_rope_angles"
    [("angles", TPtr); ("pos", TI32); ("head_dim", TI32); ("freq_base_p16", TI32)] TVoid
    (fun b -> function [angles; pos; head_dim; freq_base_p16] ->
      let ln_base = call b TI32 "p16_ln" [freq_base_p16] in
      let hd_p16 = call b TI32 "p16_of_pos_int" [head_dim] in
      let pos_p16 = vreg b TI32 in mov b pos_p16 (c32 b 0);
      if_then b (bin b BCmpNe pos (c32 b 0)) (fun () -> mov b pos_p16 (call b TI32 "p16_of_pos_int" [pos]));
      let s_slot = alloca b 4 and c_slot = alloca b 4 in
      for_i32 b (c32 b 0) head_dim (c32 b 2) (fun i ->
        let inv_freq = vreg b TI32 in mov b inv_freq (c32 b ptlf_one16);
        if_then b (bin b BCmpNe i (c32 b 0)) (fun () ->
          let exp_arg = call b TI32 "p16_neg"
            [call b TI32 "p16_mul" [ln_base; call b TI32 "p16_div" [call b TI32 "p16_of_pos_int" [i]; hd_p16]]] in
          mov b inv_freq (call b TI32 "p16_exp" [exp_arg]));
        let theta = call b TI32 "p16_mul" [pos_p16; inv_freq] in
        st b WI16 s_slot 0 (c32 b 0);
        st b WI16 c_slot 0 (c32 b ptlf_one16);
        callv b "p16_sincos" [theta; s_slot; c_slot];
        let i64 = i32_to_i64z b i in
        st b WI16 (ptr_idx2 b angles i64) 0 (ld b WU16 c_slot 0);
        st b WI16 (ptr_idx2 b angles (bin64 b B64Add i64 (c64 b 1))) 0 (ld b WU16 s_slot 0));
      term b TRetVoid | _ -> assert false);

  (* 11. ptlf_train_fill_rope_angles_ex *)
  def_fn "ptlf_train_fill_rope_angles_ex"
    [("angles", TPtr); ("pos", TI32); ("head_dim", TI32); ("freq_base_p16", TI32);
     ("rope_step", TPtr); ("sin_qtr", TPtr)] TVoid
    (fun b -> function [angles; pos; head_dim; freq_base_p16; rope_step; sin_qtr] ->
      if_else b (bin b BAnd (bin64 b B64CmpNe rope_step (c64 b 0)) (bin64 b B64CmpNe sin_qtr (c64 b 0)))
        (fun () ->
          let half = bin b BAsr head_dim (c32 b 1) in
          for_i32 b (c32 b 0) half (c32 b 1) (fun j ->
            let j64 = i32_to_i64z b j in
            let ang = bin b BU32Mul pos (ld b WI32 (ptr_idx4 b rope_step j64) 0) in
            let j2 = bin64 b B64Shl j64 (c64 b 1) in
            callv b "ptlf_bam_sincos_p16" [ang; sin_qtr; ptr_idx2 b angles j2; ptr_idx2 b angles (bin64 b B64Add j2 (c64 b 1))]))
        (fun () -> callv b "ptlf_train_fill_rope_angles" [angles; pos; head_dim; freq_base_p16]);
      term b TRetVoid | _ -> assert false);

  (* 12. ptlf_p16_rope_fwd_ex *)
  def_fn "ptlf_p16_rope_fwd_ex"
    [("dst", TPtr); ("x", TPtr); ("pos", TPtr); ("head_dim", TI32); ("n_heads", TI32);
     ("freq_base_p16", TI32); ("rope_type", TI32); ("n_tokens", TI64);
     ("rope_step", TPtr); ("sin_qtr", TPtr)] TVoid
    (fun b -> function [dst; x; pos; head_dim; n_heads; freq_base_p16; rope_type; n_tokens; rope_step; sin_qtr] ->
      let hd64 = i32_to_i64z b head_dim in
      let nh64 = i32_to_i64z b n_heads in
      let angles = call b TPtr "malloc" [bin64 b B64Shl hd64 (c64 b 1)] in
      for_u64 b (c64 b 0) n_tokens (c64 b 1) (fun t ->
        callv b "ptlf_train_fill_rope_angles_ex"
          [angles; ld b WI32 (ptr_idx4 b pos t) 0; head_dim; freq_base_p16; rope_step; sin_qtr];
        for_u64 b (c64 b 0) nh64 (c64 b 1) (fun h ->
          let off = bin64 b B64Mul (bin64 b B64Add (bin64 b B64Mul t nh64) h) hd64 in
          let xh = ptr_idx2 b x off and dh = ptr_idx2 b dst off in
          if_else b (bin b BCmpEq rope_type (c32 b 2))
            (fun () ->
              let half = bin64 b B64Shr hd64 (c64 b 1) in
              for_u64 b (c64 b 0) half (c64 b 1) (fun i ->
                let c = ld b WU16 (ptr_idx2 b angles (bin64 b B64Shl i (c64 b 1))) 0 in
                let s = ld b WU16 (ptr_idx2 b angles (bin64 b B64Add (bin64 b B64Shl i (c64 b 1)) (c64 b 1))) 0 in
                let x0 = ld b WU16 (ptr_idx2 b xh i) 0 in
                let x1 = ld b WU16 (ptr_idx2 b xh (bin64 b B64Add i half)) 0 in
                st b WI16 (ptr_idx2 b dh i) 0
                  (call b TI32 "p16_sub" [call b TI32 "p16_mul" [x0; c]; call b TI32 "p16_mul" [x1; s]]);
                st b WI16 (ptr_idx2 b dh (bin64 b B64Add i half)) 0
                  (call b TI32 "p16_add" [call b TI32 "p16_mul" [x0; s]; call b TI32 "p16_mul" [x1; c]])))
            (fun () -> callv b "vk_rope" [dh; angles; xh; hd64])));
      callv b "free" [angles];
      term b TRetVoid | _ -> assert false);

  (* 13. ptlf_p16_rope_bwd_ex *)
  def_fn "ptlf_p16_rope_bwd_ex"
    [("dx", TPtr); ("dy", TPtr); ("pos", TPtr); ("head_dim", TI32); ("n_heads", TI32);
     ("freq_base_p16", TI32); ("rope_type", TI32); ("n_tokens", TI64);
     ("rope_step", TPtr); ("sin_qtr", TPtr)] TVoid
    (fun b -> function [dx; dy; pos; head_dim; n_heads; freq_base_p16; rope_type; n_tokens; rope_step; sin_qtr] ->
      let hd64 = i32_to_i64z b head_dim in
      let nh64 = i32_to_i64z b n_heads in
      let half = bin64 b B64Shr hd64 (c64 b 1) in
      let angles = call b TPtr "malloc" [bin64 b B64Shl hd64 (c64 b 1)] in
      for_u64 b (c64 b 0) n_tokens (c64 b 1) (fun t ->
        callv b "ptlf_train_fill_rope_angles_ex"
          [angles; ld b WI32 (ptr_idx4 b pos t) 0; head_dim; freq_base_p16; rope_step; sin_qtr];
        for_u64 b (c64 b 0) nh64 (c64 b 1) (fun h ->
          let off = bin64 b B64Mul (bin64 b B64Add (bin64 b B64Mul t nh64) h) hd64 in
          let yh = ptr_idx2 b dy off and xh = ptr_idx2 b dx off in
          if_else b (bin b BCmpEq rope_type (c32 b 2))
            (fun () ->
              for_u64 b (c64 b 0) half (c64 b 1) (fun i ->
                let c = ld b WU16 (ptr_idx2 b angles (bin64 b B64Shl i (c64 b 1))) 0 in
                let s = ld b WU16 (ptr_idx2 b angles (bin64 b B64Add (bin64 b B64Shl i (c64 b 1)) (c64 b 1))) 0 in
                let y0 = ld b WU16 (ptr_idx2 b yh i) 0 in
                let y1 = ld b WU16 (ptr_idx2 b yh (bin64 b B64Add i half)) 0 in
                st b WI16 (ptr_idx2 b xh i) 0
                  (call b TI32 "p16_add" [call b TI32 "p16_mul" [y0; c]; call b TI32 "p16_mul" [y1; s]]);
                st b WI16 (ptr_idx2 b xh (bin64 b B64Add i half)) 0
                  (call b TI32 "p16_sub" [call b TI32 "p16_mul" [y1; c]; call b TI32 "p16_mul" [y0; s]])))
            (fun () ->
              for_u64 b (c64 b 0) half (c64 b 1) (fun i ->
                let i2 = bin64 b B64Shl i (c64 b 1) in
                let i2p1 = bin64 b B64Add i2 (c64 b 1) in
                let c = ld b WU16 (ptr_idx2 b angles i2) 0 in
                let s = ld b WU16 (ptr_idx2 b angles i2p1) 0 in
                let y0 = ld b WU16 (ptr_idx2 b yh i2) 0 in
                let y1 = ld b WU16 (ptr_idx2 b yh i2p1) 0 in
                st b WI16 (ptr_idx2 b xh i2) 0
                  (call b TI32 "p16_add" [call b TI32 "p16_mul" [y0; c]; call b TI32 "p16_mul" [y1; s]]);
                st b WI16 (ptr_idx2 b xh i2p1) 0
                  (call b TI32 "p16_sub" [call b TI32 "p16_mul" [y1; c]; call b TI32 "p16_mul" [y0; s]])))));
      callv b "free" [angles];
      term b TRetVoid | _ -> assert false);

  (* 14. ptlf_p16_rope_fwd *)
  def_fn "ptlf_p16_rope_fwd"
    [("dst", TPtr); ("x", TPtr); ("pos", TPtr); ("head_dim", TI32); ("n_heads", TI32);
     ("freq_base_p16", TI32); ("rope_type", TI32); ("n_tokens", TI64)] TVoid
    (fun b -> function [dst; x; pos; head_dim; n_heads; freq_base_p16; rope_type; n_tokens] ->
      callv b "ptlf_p16_rope_fwd_ex" [dst; x; pos; head_dim; n_heads; freq_base_p16; rope_type; n_tokens; c64 b 0; c64 b 0];
      term b TRetVoid | _ -> assert false);

  (* 15. ptlf_p16_rope_bwd *)
  def_fn "ptlf_p16_rope_bwd"
    [("dx", TPtr); ("dy", TPtr); ("pos", TPtr); ("head_dim", TI32); ("n_heads", TI32);
     ("freq_base_p16", TI32); ("rope_type", TI32); ("n_tokens", TI64)] TVoid
    (fun b -> function [dx; dy; pos; head_dim; n_heads; freq_base_p16; rope_type; n_tokens] ->
      callv b "ptlf_p16_rope_bwd_ex" [dx; dy; pos; head_dim; n_heads; freq_base_p16; rope_type; n_tokens; c64 b 0; c64 b 0];
      term b TRetVoid | _ -> assert false);

  (* 16. ptlf_p16_swiglu_bwd *)
  def_fn "ptlf_p16_swiglu_bwd"
    [("dgate", TPtr); ("dup", TPtr); ("dh", TPtr); ("gate", TPtr); ("up", TPtr); ("n", TI64)] TVoid
    (fun b -> function [dgate; dup; dh; gate; up; n] ->
      for_u64 b (c64 b 0) n (c64 b 1) (fun i ->
        let g = ld b WU16 (ptr_idx2 b gate i) 0 in
        let u = ld b WU16 (ptr_idx2 b up i) 0 in
        let d = ld b WU16 (ptr_idx2 b dh i) 0 in
        let sig_ = call b TI32 "p16_sigmoid" [g] in
        let sil = call b TI32 "p16_mul" [g; sig_] in
        let dsil = call b TI32 "p16_mul" [sig_; call b TI32 "p16_add" [c32 b ptlf_one16; call b TI32 "p16_mul" [g; call b TI32 "p16_sub" [c32 b ptlf_one16; sig_]]]] in
        st b WI16 (ptr_idx2 b dup i) 0 (call b TI32 "p16_mul" [d; sil]);
        st b WI16 (ptr_idx2 b dgate i) 0 (call b TI32 "p16_mul" [d; call b TI32 "p16_mul" [u; dsil]]));
      term b TRetVoid | _ -> assert false);

  (* 17. ptlf_p16_bias_bwd *)
  def_fn "ptlf_p16_bias_bwd" [("dbias", TPtr); ("dy", TPtr); ("n_tokens", TI64); ("n_cols", TI64)] TVoid
    (fun b -> function [dbias; dy; n_tokens; n_cols] ->
      if_then b (bin64 b B64CmpNe dbias (c64 b 0)) (fun () ->
        for_u64 b (c64 b 0) n_cols (c64 b 1) (fun c ->
          let acc = vreg b TI32 in mov b acc (c32 b 0);
          for_u64 b (c64 b 0) n_tokens (c64 b 1) (fun t ->
            mov b acc (call b TI32 "p16_add" [acc; ld b WU16 (ptr_idx2 b dy (bin64 b B64Add (bin64 b B64Mul t n_cols) c)) 0]));
          st b WI16 (ptr_idx2 b dbias c) 0 acc));
      term b TRetVoid | _ -> assert false);

  (* 18. ptlf_p16_swiglu_clamped_fwd *)
  def_fn "ptlf_p16_swiglu_clamped_fwd"
    [("dst", TPtr); ("gate", TPtr); ("up", TPtr); ("alpha", TI32); ("limit", TI32); ("n", TI64)] TVoid
    (fun b -> function [dst; gate; up; alpha; limit; n] ->
      let neg_lim = call b TI32 "p16_neg" [limit] in
      for_u64 b (c64 b 0) n (c64 b 1) (fun i ->
        let gi = ld b WU16 (ptr_idx2 b gate i) 0 in
        let ui = ld b WU16 (ptr_idx2 b up i) 0 in
        let gx = vreg b TI32 in
        if_else b (bin b BCmpNe (call b TI32 "ptlf_p16_gt" [gi; limit]) (c32 b 0))
          (fun () -> mov b gx limit) (fun () -> mov b gx gi);
        let uy = vreg b TI32 in
        if_else b (bin b BCmpNe (call b TI32 "ptlf_p16_gt" [ui; limit]) (c32 b 0))
          (fun () -> mov b uy limit)
          (fun () ->
            if_else b (bin b BCmpNe (call b TI32 "ptlf_p16_gt" [neg_lim; ui]) (c32 b 0))
              (fun () -> mov b uy neg_lim) (fun () -> mov b uy ui));
        let glu = call b TI32 "p16_mul" [gx; call b TI32 "p16_sigmoid" [call b TI32 "p16_mul" [alpha; gx]]] in
        st b WI16 (ptr_idx2 b dst i) 0 (call b TI32 "p16_mul" [glu; call b TI32 "p16_add" [uy; c32 b ptlf_one16]]));
      term b TRetVoid | _ -> assert false);

  (* 19. ptlf_p16_swiglu_clamped_bwd *)
  def_fn "ptlf_p16_swiglu_clamped_bwd"
    [("dgate", TPtr); ("dup", TPtr); ("dh", TPtr); ("gate", TPtr); ("up", TPtr);
     ("alpha", TI32); ("limit", TI32); ("n", TI64)] TVoid
    (fun b -> function [dgate; dup; dh; gate; up; alpha; limit; n] ->
      let neg_lim = call b TI32 "p16_neg" [limit] in
      for_u64 b (c64 b 0) n (c64 b 1) (fun i ->
        let g = ld b WU16 (ptr_idx2 b gate i) 0 in
        let u = ld b WU16 (ptr_idx2 b up i) 0 in
        let d = ld b WU16 (ptr_idx2 b dh i) 0 in
        let g_hi = call b TI32 "ptlf_p16_gt" [g; limit] in
        let u_hi = call b TI32 "ptlf_p16_gt" [u; limit] in
        let u_lo = call b TI32 "ptlf_p16_gt" [neg_lim; u] in
        let gx = vreg b TI32 in
        if_else b (bin b BCmpNe g_hi (c32 b 0)) (fun () -> mov b gx limit) (fun () -> mov b gx g);
        let uy = vreg b TI32 in
        if_else b (bin b BCmpNe u_hi (c32 b 0)) (fun () -> mov b uy limit)
          (fun () -> if_else b (bin b BCmpNe u_lo (c32 b 0)) (fun () -> mov b uy neg_lim) (fun () -> mov b uy u));
        let ag = call b TI32 "p16_mul" [alpha; gx] in
        let sig_ = call b TI32 "p16_sigmoid" [ag] in
        let glu = call b TI32 "p16_mul" [gx; sig_] in
        let dglu = call b TI32 "p16_mul" [sig_; call b TI32 "p16_add" [c32 b ptlf_one16; call b TI32 "p16_mul" [ag; call b TI32 "p16_sub" [c32 b ptlf_one16; sig_]]]] in
        if_else b (bin b BOr (bin b BCmpNe u_hi (c32 b 0)) (bin b BCmpNe u_lo (c32 b 0)))
          (fun () -> st b WI16 (ptr_idx2 b dup i) 0 (c32 b 0))
          (fun () -> st b WI16 (ptr_idx2 b dup i) 0 (call b TI32 "p16_mul" [d; glu]));
        if_else b (bin b BCmpNe g_hi (c32 b 0))
          (fun () -> st b WI16 (ptr_idx2 b dgate i) 0 (c32 b 0))
          (fun () -> st b WI16 (ptr_idx2 b dgate i) 0
            (call b TI32 "p16_mul" [d; call b TI32 "p16_mul" [call b TI32 "p16_add" [uy; c32 b ptlf_one16]; dglu]])));
      term b TRetVoid | _ -> assert false);

  (* 20. ptlf_moe_route_fwd *)
  def_fn "ptlf_moe_route_fwd"
    [("ids_out", TPtr); ("probs_out", TPtr); ("w_out", TPtr); ("w_sum_out", TPtr);
     ("logits", TPtr); ("n_tokens", TI64); ("n_exp", TI64); ("topk", TI64); ("norm_weights", TI32)] TVoid
    (fun b -> function [ids_out; probs_out; w_out; w_sum_out; logits; n_tokens; n_exp; topk; norm_weights] ->
      for_u64 b (c64 b 0) n_tokens (c64 b 1) (fun t ->
        let pt = ptr_idx2 b probs_out (bin64 b B64Mul t n_exp) in
        callv b "vk_softmax" [pt; ptr_idx2 b logits (bin64 b B64Mul t n_exp); n_exp];
        let id_t = ptr_idx4 b ids_out (bin64 b B64Mul t topk) in
        let w_t = ptr_idx2 b w_out (bin64 b B64Mul t topk) in
        for_u64 b (c64 b 0) topk (c64 b 1) (fun k ->
          let best_e = vreg b TI64 in mov b best_e (c64 b 0);
          let have = vreg b TI32 in mov b have (c32 b 0);
          for_u64 b (c64 b 0) n_exp (c64 b 1) (fun e ->
            let used = vreg b TI32 in mov b used (c32 b 0);
            let e32 = i64_to_i32 b e in
            for_u64 b (c64 b 0) k (c64 b 1) (fun j ->
              if_then b (bin b BCmpEq (ld b WI32 (ptr_idx4 b id_t j) 0) e32) (fun () -> mov b used (c32 b 1)));
            if_then b (bin b BCmpEq used (c32 b 0)) (fun () ->
              let take = vreg b TI32 in mov b take (c32 b 0);
              if_else b (bin b BCmpEq have (c32 b 0))
                (fun () -> mov b take (c32 b 1))
                (fun () ->
                  let pe = ld b WU16 (ptr_idx2 b pt e) 0 in
                  let pb = ld b WU16 (ptr_idx2 b pt best_e) 0 in
                  if_then b (bin b BCmpNe (call b TI32 "ptlf_p16_gt" [pe; pb]) (c32 b 0)) (fun () -> mov b take (c32 b 1)));
              if_then b (bin b BCmpNe take (c32 b 0)) (fun () -> mov b best_e e; mov b have (c32 b 1))));
          st b WI32 (ptr_idx4 b id_t k) 0 (i64_to_i32 b best_e);
          st b WI16 (ptr_idx2 b w_t k) 0 (ld b WU16 (ptr_idx2 b pt best_e) 0));
        let w_sum = call b TI32 "p16_sum_n" [w_t; topk] in
        st b WI16 (ptr_idx2 b w_sum_out t) 0 w_sum;
        if_then b (bin b BAnd (bin b BCmpNe norm_weights (c32 b 0)) (bin b BCmpNe w_sum (c32 b 0))) (fun () ->
          for_u64 b (c64 b 0) topk (c64 b 1) (fun k ->
            let p = ptr_idx2 b w_t k in
            st b WI16 p 0 (call b TI32 "p16_div" [ld b WU16 p 0; w_sum]))));
      term b TRetVoid | _ -> assert false);

  (* 21. ptlf_dn_conv_fwd *)
  def_fn "ptlf_dn_conv_fwd"
    [("conv_pre", TPtr); ("conv_qkv", TPtr); ("qkv_in", TPtr); ("conv1d_w", TPtr);
     ("n_tokens", TI64); ("conv_ch", TI64); ("d_conv", TI32)] TVoid
    (fun b -> function [conv_pre; conv_qkv; qkv_in; conv1d_w; n_tokens; conv_ch; d_conv] ->
      let dc64 = i32_to_i64z b d_conv in
      for_u64 b (c64 b 0) conv_ch (c64 b 1) (fun c ->
        let kw = ptr_idx2 b conv1d_w (bin64 b B64Mul c dc64) in
        for_u64 b (c64 b 0) n_tokens (c64 b 1) (fun t ->
          let acc = vreg b TI32 in mov b acc (c32 b 0);
          let t32 = i64_to_i32 b t in
          for_i32 b (c32 b 0) d_conv (c32 b 1) (fun j ->
            let ts = bin b BSub t32 (bin b BSub (bin b BSub d_conv (c32 b 1)) j) in
            if_then b (bin b BCmpGe ts (c32 b 0)) (fun () ->
              let qv = ld b WU16 (ptr_idx2 b qkv_in (bin64 b B64Add (bin64 b B64Mul (i32_to_i64z b ts) conv_ch) c)) 0 in
              let wv = ld b WU16 (ptr_idx2 b kw (i32_to_i64z b j)) 0 in
              mov b acc (call b TI32 "p16_add" [acc; call b TI32 "p16_mul" [qv; wv]])));
          let idx = bin64 b B64Add (bin64 b B64Mul t conv_ch) c in
          st b WI16 (ptr_idx2 b conv_pre idx) 0 acc;
          st b WI16 (ptr_idx2 b conv_qkv idx) 0 (call b TI32 "p16_silu" [acc])));
      term b TRetVoid | _ -> assert false);

  (* 22. ptlf_dn_conv_bwd *)
  def_fn "ptlf_dn_conv_bwd"
    [("d_qkv_in", TPtr); ("d_conv1d_w", TPtr); ("d_conv_qkv", TPtr); ("conv_pre", TPtr);
     ("qkv_in", TPtr); ("conv1d_w", TPtr); ("n_tokens", TI64); ("conv_ch", TI64); ("d_conv", TI32)] TVoid
    (fun b -> function [d_qkv_in; d_conv1d_w; d_conv_qkv; conv_pre; qkv_in; conv1d_w; n_tokens; conv_ch; d_conv] ->
      let dc64 = i32_to_i64z b d_conv in
      ignore (call b TPtr "memset" [d_qkv_in; c32 b 0; bin64 b B64Shl (bin64 b B64Mul n_tokens conv_ch) (c64 b 1)]);
      ignore (call b TPtr "memset" [d_conv1d_w; c32 b 0; bin64 b B64Shl (bin64 b B64Mul conv_ch dc64) (c64 b 1)]);
      for_u64 b (c64 b 0) conv_ch (c64 b 1) (fun c ->
        let kw = ptr_idx2 b conv1d_w (bin64 b B64Mul c dc64) in
        let dkw = ptr_idx2 b d_conv1d_w (bin64 b B64Mul c dc64) in
        for_u64 b (c64 b 0) n_tokens (c64 b 1) (fun t ->
          let idx = bin64 b B64Add (bin64 b B64Mul t conv_ch) c in
          let pre = ld b WU16 (ptr_idx2 b conv_pre idx) 0 in
          let sig_ = call b TI32 "p16_sigmoid" [pre] in
          let dsil = call b TI32 "p16_mul" [sig_; call b TI32 "p16_add" [c32 b ptlf_one16; call b TI32 "p16_mul" [pre; call b TI32 "p16_sub" [c32 b ptlf_one16; sig_]]]] in
          let dpre = call b TI32 "p16_mul" [ld b WU16 (ptr_idx2 b d_conv_qkv idx) 0; dsil] in
          let t32 = i64_to_i32 b t in
          for_i32 b (c32 b 0) d_conv (c32 b 1) (fun j ->
            let ts = bin b BSub t32 (bin b BSub (bin b BSub d_conv (c32 b 1)) j) in
            if_then b (bin b BCmpGe ts (c32 b 0)) (fun () ->
              let idx_ts = bin64 b B64Add (bin64 b B64Mul (i32_to_i64z b ts) conv_ch) c in
              let j64 = i32_to_i64z b j in
              let dkw_p = ptr_idx2 b dkw j64 in
              st b WI16 dkw_p 0 (call b TI32 "p16_add" [ld b WU16 dkw_p 0; call b TI32 "p16_mul" [dpre; ld b WU16 (ptr_idx2 b qkv_in idx_ts) 0]]);
              let dq_p = ptr_idx2 b d_qkv_in idx_ts in
              st b WI16 dq_p 0 (call b TI32 "p16_add" [ld b WU16 dq_p 0; call b TI32 "p16_mul" [dpre; ld b WU16 (ptr_idx2 b kw j64) 0]])))));
      term b TRetVoid | _ -> assert false);

  (* 23. ptlf_had32_fwd_row *)
  def_fn "ptlf_had32_fwd_row" [("dst", TPtr); ("src", TPtr); ("n_cols", TI64)] TVoid
    (fun b -> function [dst; src; n_cols] ->
      let c5 = call b TI32 "p16_sqrt" [call b TI32 "had_trib_corr_c" [c32 b 5]] in
      let off = vreg b TI64 in mov b off (c64 b 0);
      let lh = lbl b and lb = lbl b and le = lbl b in
      term b (TJmp lh);
      bind b lh;
      term b (TBr (bin64 b B64CmpULe (bin64 b B64Add off (c64 b 32)) n_cols, lb, le));
      bind b lb;
      callv b "ptlf_had32_fwd32_exact_simd" [ptr_idx2 b dst off; ptr_idx2 b src off; c5];
      mov b off (bin64 b B64Add off (c64 b 32));
      term b (TJmp lh);
      bind b le;
      if_then b (bin b BAnd (bin64 b B64CmpULt off n_cols) (bin64 b B64CmpNe dst src)) (fun () ->
        ignore (call b TPtr "memcpy" [ptr_idx2 b dst off; ptr_idx2 b src off; bin64 b B64Shl (bin64 b B64Sub n_cols off) (c64 b 1)]));
      term b TRetVoid | _ -> assert false);

  (* 24. ptlf_had32_inv_row *)
  def_fn "ptlf_had32_inv_row" [("dst", TPtr); ("src", TPtr); ("n_cols", TI64)] TVoid
    (fun b -> function [dst; src; n_cols] ->
      let c5 = call b TI32 "p16_sqrt" [call b TI32 "had_trib_corr_c" [c32 b 5]] in
      let off = vreg b TI64 in mov b off (c64 b 0);
      let lh = lbl b and lb = lbl b and le = lbl b in
      term b (TJmp lh);
      bind b lh;
      term b (TBr (bin64 b B64CmpULe (bin64 b B64Add off (c64 b 32)) n_cols, lb, le));
      bind b lb;
      callv b "ptlf_had32_inv32_exact_simd" [ptr_idx2 b dst off; ptr_idx2 b src off; c5];
      mov b off (bin64 b B64Add off (c64 b 32));
      term b (TJmp lh);
      bind b le;
      if_then b (bin b BAnd (bin64 b B64CmpULt off n_cols) (bin64 b B64CmpNe dst src)) (fun () ->
        ignore (call b TPtr "memcpy" [ptr_idx2 b dst off; ptr_idx2 b src off; bin64 b B64Shl (bin64 b B64Sub n_cols off) (c64 b 1)]));
      term b TRetVoid | _ -> assert false);

  (* 25. ptlf_had32_fwd_mat_inplace *)
  def_fn "ptlf_had32_fwd_mat_inplace" [("mat", TPtr); ("n_rows", TI64); ("n_cols", TI64)] TVoid
    (fun b -> function [mat; n_rows; n_cols] ->
      for_u64 b (c64 b 0) n_rows (c64 b 1) (fun r ->
        let p = ptr_idx2 b mat (bin64 b B64Mul r n_cols) in
        callv b "ptlf_had32_fwd_row" [p; p; n_cols]);
      term b TRetVoid | _ -> assert false);

  (* 26. ptlf_had32_inv_mat_inplace *)
  def_fn "ptlf_had32_inv_mat_inplace" [("mat", TPtr); ("n_rows", TI64); ("n_cols", TI64)] TVoid
    (fun b -> function [mat; n_rows; n_cols] ->
      for_u64 b (c64 b 0) n_rows (c64 b 1) (fun r ->
        let p = ptr_idx2 b mat (bin64 b B64Mul r n_cols) in
        callv b "ptlf_had32_inv_row" [p; p; n_cols]);
      term b TRetVoid | _ -> assert false);

  (* 27. ptlf_p16_sgd_step_m7 *)
  def_fn "ptlf_p16_sgd_step_m7"
    [("w", TPtr); ("m_m7", TPtr); ("g", TPtr); ("lr", TI32); ("beta", TI32); ("wd", TI32);
     ("n", TI64); ("n_blocks", TI64)] TVoid
    (fun b -> function [w; m_m7; g; lr; beta; wd; n; n_blocks] ->
      let mq_prev = alloca b 32 in
      let mb = alloca b 64 in
      let qv = alloca b 128 in
      for_u64 b (c64 b 0) n_blocks (c64 b 1) (fun bi ->
        let off = bin64 b B64Shl bi (c64 b 5) in
        let len = min_u64 b (bin64 b B64Sub n off) (c64 b 32) in
        let mb_ptr = ptr_add b m_m7 (bin64 b B64Mul bi (c64 b 36)) in
        let ms_in = vreg b TI32 in mov b ms_in (c32 b 0);
        if_then b (bin64 b B64CmpNe m_m7 (c64 b 0)) (fun () ->
          mov b ms_in (ld b WU16 mb_ptr 32));
        let skip = bin b BAnd (bin b BAnd (bin b BCmpEq ms_in (c32 b 0)) (bin b BCmpEq wd (c32 b 0)))
                     (bin b BCmpEq (call b TI32 "ptlf_p16_max_r_vec_simd" [ptr_idx2 b g off; len]) (c32 b 0)) in
        if_then b (bin b BCmpEq skip (c32 b 0)) (fun () ->
          let has_m = bin b BAnd (bin64 b B64CmpNe m_m7 (c64 b 0)) (bin b BCmpNe ms_in (c32 b 0)) in
          if_then b has_m (fun () -> callv b "ptlf_opt_m7_unpack32_simd" [mq_prev; mb_ptr]);
          for_u64 b (c64 b 0) len (c64 b 1) (fun i ->
            let idx = bin64 b B64Add off i in
            let gi = ld b WU16 (ptr_idx2 b g idx) 0 in
            let mi_prev = vreg b TI32 in mov b mi_prev (c32 b 0);
            if_then b has_m (fun () ->
              mov b mi_prev (call b TI32 "ptlf_ext_m7_opt_dequant_signed" [ms_in; ld b WI8 (ptr_add b mq_prev i) 0]));
            let mi = vreg b TI32 in
            if_else b (bin64 b B64CmpNe m_m7 (c64 b 0))
              (fun () -> mov b mi (call b TI32 "p16_add" [call b TI32 "p16_mul" [beta; mi_prev]; gi]))
              (fun () -> mov b mi gi);
            st b WI16 (ptr_idx2 b mb i) 0 mi;
            let wp = ptr_idx2 b w idx in
            let wi = ld b WU16 wp 0 in
            let upd = vreg b TI32 in
            if_else b (bin b BCmpNe wd (c32 b 0))
              (fun () -> mov b upd (call b TI32 "p16_add" [mi; call b TI32 "p16_mul" [wd; wi]]))
              (fun () -> mov b upd mi);
            st b WI16 wp 0 (call b TI32 "p16_sub" [wi; call b TI32 "p16_mul" [lr; upd]]));
          if_then b (bin64 b B64CmpNe m_m7 (c64 b 0)) (fun () ->
            let ms_out = call b TI32 "ptlf_p16_max_r_vec_simd" [mb; len] in
            st b WI16 mb_ptr 32 ms_out;
            if_then b (bin b BCmpNe ms_out (c32 b 0)) (fun () ->
              zero_mem b qv (c64 b 128);
              for_u64 b (c64 b 0) len (c64 b 1) (fun i ->
                st b WI32 (ptr_idx4 b qv i) 0
                  (call b TI32 "ptlf_ext_m7_opt_quant_signed" [ms_out; ld b WU16 (ptr_idx2 b mb i) 0]));
              callv b "ptlf_opt_m7_pack32_simd" [mb_ptr; qv]))));
      term b TRetVoid | _ -> assert false);

  (* 28. ptlf_p16_adamw_step_m7 *)
  def_fn "ptlf_p16_adamw_step_m7"
    [("w", TPtr); ("m_m7", TPtr); ("v_m7", TPtr); ("g", TPtr);
     ("lr", TI32); ("b1", TI32); ("b2", TI32); ("inv_1mb1t", TI32); ("inv_1mb2t", TI32);
     ("eps", TI32); ("wd", TI32); ("n", TI64); ("n_blocks", TI64)] TVoid
    (fun b -> function [w; m_m7; v_m7; g; lr; b1; b2; inv_1mb1t; inv_1mb2t; eps; wd; n; n_blocks] ->
      let omb1 = call b TI32 "p16_sub" [c32 b ptlf_one16; b1] in
      let omb2 = call b TI32 "p16_sub" [c32 b ptlf_one16; b2] in
      let mq_prev = alloca b 32 and vq_prev = alloca b 32 in
      let mb = alloca b 64 and vb = alloca b 64 in
      let mq = alloca b 128 and vq = alloca b 128 in
      for_u64 b (c64 b 0) n_blocks (c64 b 1) (fun bi ->
        let off = bin64 b B64Shl bi (c64 b 5) in
        let len = min_u64 b (bin64 b B64Sub n off) (c64 b 32) in
        let b_off = bin64 b B64Mul bi (c64 b 36) in
        let mp = ptr_add b m_m7 b_off and vp = ptr_add b v_m7 b_off in
        let ms_in = ld b WU16 mp 32 and vs_in = ld b WU16 vp 32 in
        let skip = bin b BAnd (bin b BAnd (bin b BCmpEq ms_in (c32 b 0)) (bin b BCmpEq vs_in (c32 b 0)))
                     (bin b BAnd (bin b BCmpEq wd (c32 b 0))
                        (bin b BCmpEq (call b TI32 "ptlf_p16_max_r_vec_simd" [ptr_idx2 b g off; len]) (c32 b 0))) in
        if_then b (bin b BCmpEq skip (c32 b 0)) (fun () ->
          if_then b (bin b BCmpNe ms_in (c32 b 0)) (fun () -> callv b "ptlf_opt_m7_unpack32_simd" [mq_prev; mp]);
          if_then b (bin b BCmpNe vs_in (c32 b 0)) (fun () -> callv b "ptlf_opt_m7_unpack32_simd" [vq_prev; vp]);
          for_u64 b (c64 b 0) len (c64 b 1) (fun i ->
            let idx = bin64 b B64Add off i in
            let mi_prev = vreg b TI32 in mov b mi_prev (c32 b 0);
            if_then b (bin b BCmpNe ms_in (c32 b 0)) (fun () ->
              mov b mi_prev (call b TI32 "ptlf_ext_m7_opt_dequant_signed" [ms_in; ld b WI8 (ptr_add b mq_prev i) 0]));
            let vi_prev = vreg b TI32 in mov b vi_prev (c32 b 0);
            if_then b (bin b BCmpNe vs_in (c32 b 0)) (fun () ->
              mov b vi_prev (call b TI32 "ptlf_ext_m7_opt_dequant_signed" [vs_in; ld b WI8 (ptr_add b vq_prev i) 0]));
            let gi = ld b WU16 (ptr_idx2 b g idx) 0 in
            let mi = call b TI32 "p16_add" [call b TI32 "p16_mul" [b1; mi_prev]; call b TI32 "p16_mul" [omb1; gi]] in
            let g2 = call b TI32 "ptlf_ext_p16_sq_prim_z" [gi] in
            let vi = call b TI32 "p16_add" [call b TI32 "p16_mul" [b2; vi_prev]; call b TI32 "p16_mul" [omb2; g2]] in
            st b WI16 (ptr_idx2 b mb i) 0 mi;
            st b WI16 (ptr_idx2 b vb i) 0 vi;
            let m_hat = call b TI32 "p16_mul" [mi; inv_1mb1t] in
            let v_hat = call b TI32 "p16_mul" [vi; inv_1mb2t] in
            let upd = vreg b TI32 in
            mov b upd (call b TI32 "p16_mul" [m_hat; call b TI32 "p16_rsqrt" [call b TI32 "p16_add" [v_hat; eps]]]);
            let wp = ptr_idx2 b w idx in
            let wi = ld b WU16 wp 0 in
            if_then b (bin b BCmpNe wd (c32 b 0)) (fun () ->
              mov b upd (call b TI32 "p16_add" [upd; call b TI32 "p16_mul" [wd; wi]]));
            st b WI16 wp 0 (call b TI32 "p16_sub" [wi; call b TI32 "p16_mul" [lr; upd]]));
          let ms_out = call b TI32 "ptlf_p16_max_r_vec_simd" [mb; len] in
          let vs_out = call b TI32 "ptlf_p16_max_r_vec_simd" [vb; len] in
          st b WI16 mp 32 ms_out;
          st b WI16 vp 32 vs_out;
          if_then b (bin b BCmpNe ms_out (c32 b 0)) (fun () ->
            zero_mem b mq (c64 b 128);
            for_u64 b (c64 b 0) len (c64 b 1) (fun i ->
              st b WI32 (ptr_idx4 b mq i) 0 (call b TI32 "ptlf_ext_m7_opt_quant_signed" [ms_out; ld b WU16 (ptr_idx2 b mb i) 0]));
            callv b "ptlf_opt_m7_pack32_simd" [mp; mq]);
          if_then b (bin b BCmpNe vs_out (c32 b 0)) (fun () ->
            zero_mem b vq (c64 b 128);
            for_u64 b (c64 b 0) len (c64 b 1) (fun i ->
              st b WI32 (ptr_idx4 b vq i) 0 (call b TI32 "ptlf_ext_m7_opt_quant_signed" [vs_out; ld b WU16 (ptr_idx2 b vb i) 0]));
            callv b "ptlf_opt_m7_pack32_simd" [vp; vq])));
      term b TRetVoid | _ -> assert false);

  (* 29. ptlf_p16_rung_step_stateless *)
  def_fn "ptlf_p16_rung_step_stateless" [("w", TPtr); ("g", TPtr); ("delta_r", TI32); ("n", TI64)] TVoid
    (fun b -> function [w; g; delta_r; n] ->
      if_then b (bin b BAnd (bin b BCmpGt delta_r (c32 b 0)) (bin64 b B64CmpNe n (c64 b 0))) (fun () ->
        let dr_c = vreg b TI32 in mov b dr_c delta_r;
        if_then b (bin b BCmpGt dr_c (c32 b 32767)) (fun () -> mov b dr_c (c32 b 32767));
        for_u64 b (c64 b 0) n (c64 b 1) (fun i ->
          let wp = ptr_idx2 b w i in
          let wi = ld b WU16 wp 0 in
          let gi = ld b WU16 (ptr_idx2 b g i) 0 in
          st b WI16 wp 0 (call b TI32 "ptlf_ext_ptlf_rung_step_z" [wi; gi; dr_c])));
      term b TRetVoid | _ -> assert false);
]
