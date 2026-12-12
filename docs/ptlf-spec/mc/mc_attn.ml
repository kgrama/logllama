(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* mc_attn.ml -- Direct MIR implementations of PTLF QKV fused, RoPE      *)
(*   (head/pos/qk), radix prefix KV push, multi-head causal/non-causal   *)
(*   attention, and RMSNorm kernels -> ELF64 .o (register-allocated).    *)
(* ===================================================================== *)

open Mir
open Mc_lemmas
open Mc_simd
open Mc_loader
open Mc_graph
open Mc_diffusion
open Mc_ffn

(* ptlf_rope_args_t LP64 offsets (sizeof = 40) *)
let off_ra_head_dim      = 0
let off_ra_n_rot         = 4
let off_ra_rope_type     = 8
let off_ra_rope_step     = 16
let off_ra_sin_qtr       = 24
let off_ra_pos_delta_ptr = 32

(* ptlf_m7_vec_t LP64 offsets (sizeof = 40) *)
let off_mv_n_blocks = 0
let off_mv_vec_q    = 8
let off_mv_vec_nz   = 10
let off_mv_rel      = 16
let off_mv_sc       = 24
let off_mv_qi16     = 32

(* ptlf_radix_m7_seq_t LP64 offsets (sizeof = 24) *)
let off_rms_seq = 0
let off_rms_len = 8
let off_rms_cap = 16

(* ptlf_radix_m7_head_t LP64 offsets (sizeof = 80) *)
let off_rmh_root        = 0
let off_rmh_batch_start = 32
let off_rmh_batch_pos   = 40
let off_rmh_batch_seq   = 48
let off_rmh_batch_cap   = 56
let off_rmh_slots       = 64
let off_rmh_n_slots     = 72

let attn_funcs () : func list = [
  (* 1. ptlf_rope_apply_head_simd *)
  def_fn "ptlf_rope_apply_head_simd"
    [("phd", TPtr); ("phx", TPtr); ("angles", TPtr); ("ang_c", TPtr); ("ang_s", TPtr);
     ("hd", TI32); ("n_rot", TI32); ("half", TI32); ("is_split", TI32)] TVoid
    (fun b -> function [phd; phx; angles; ang_c; ang_s; hd; n_rot; half; is_split] ->
      let half64 = i32_to_i64z b half in
      let n_rot64 = i32_to_i64z b n_rot in
      let hd64 = i32_to_i64z b hd in
      if_else b (bin b BCmpNe is_split (c32 b 0))
        (fun () ->
          if_else b (bin b BCmpLe half (c32 b 128))
            (fun () ->
              let xc = alloca b 256 and xs = alloca b 256 in
              let yc = alloca b 256 and ys = alloca b 256 in
              let phx_h = ptr_idx2 b phx half64 in
              ignore (call b TVoid "ptlf_p16_mul_vec" [xc; phx; ang_c; half64]);
              ignore (call b TVoid "ptlf_p16_mul_vec" [ys; phx_h; ang_s; half64]);
              ignore (call b TVoid "ptlf_p16_mul_vec" [xs; phx; ang_s; half64]);
              ignore (call b TVoid "ptlf_p16_mul_vec" [yc; phx_h; ang_c; half64]);
              ignore (call b TVoid "ptlf_p16_sub_vec" [phd; xc; ys; half64]);
              ignore (call b TVoid "ptlf_p16_add_vec" [ptr_idx2 b phd half64; xs; yc; half64]))
            (fun () ->
              for_u64 b (c64 b 0) half64 (c64 b 1) (fun j ->
                let c = ld b WU16 (ptr_idx2 b ang_c j) 0 in
                let s = ld b WU16 (ptr_idx2 b ang_s j) 0 in
                let x0 = ld b WU16 (ptr_idx2 b phx j) 0 in
                let jh = bin64 b B64Add j half64 in
                let x1 = ld b WU16 (ptr_idx2 b phx jh) 0 in
                let r0 = call b TI32 "p16_sub" [call b TI32 "p16_mul" [x0; c]; call b TI32 "p16_mul" [x1; s]] in
                let r1 = call b TI32 "p16_add" [call b TI32 "p16_mul" [x0; s]; call b TI32 "p16_mul" [x1; c]] in
                st b WI16 (ptr_idx2 b phd j) 0 r0;
                st b WI16 (ptr_idx2 b phd jh) 0 r1)))
        (fun () ->
          if_else b (bin b BCmpLe half (c32 b 128))
            (fun () ->
              let xe = alloca b 256 and xo = alloca b 256 in
              let xc = alloca b 256 and xs = alloca b 256 in
              let yc = alloca b 256 and ys = alloca b 256 in
              let re = alloca b 256 and ro = alloca b 256 in
              for_u64 b (c64 b 0) half64 (c64 b 1) (fun j ->
                let j2 = bin64 b B64Shl j (c64 b 1) in
                st b WI16 (ptr_idx2 b xe j) 0 (ld b WU16 (ptr_idx2 b phx j2) 0);
                st b WI16 (ptr_idx2 b xo j) 0 (ld b WU16 (ptr_idx2 b phx (bin64 b B64Add j2 (c64 b 1))) 0));
              ignore (call b TVoid "ptlf_p16_mul_vec" [xc; xe; ang_c; half64]);
              ignore (call b TVoid "ptlf_p16_mul_vec" [ys; xo; ang_s; half64]);
              ignore (call b TVoid "ptlf_p16_mul_vec" [xs; xe; ang_s; half64]);
              ignore (call b TVoid "ptlf_p16_mul_vec" [yc; xo; ang_c; half64]);
              ignore (call b TVoid "ptlf_p16_sub_vec" [re; xc; ys; half64]);
              ignore (call b TVoid "ptlf_p16_add_vec" [ro; xs; yc; half64]);
              for_u64 b (c64 b 0) half64 (c64 b 1) (fun j ->
                let j2 = bin64 b B64Shl j (c64 b 1) in
                st b WI16 (ptr_idx2 b phd j2) 0 (ld b WU16 (ptr_idx2 b re j) 0);
                st b WI16 (ptr_idx2 b phd (bin64 b B64Add j2 (c64 b 1))) 0 (ld b WU16 (ptr_idx2 b ro j) 0));
              if_then b (bin b BCmpNe (bin b BAnd n_rot (c32 b 1)) (c32 b 0)) (fun () ->
                let last = bin64 b B64Sub n_rot64 (c64 b 1) in
                st b WI16 (ptr_idx2 b phd last) 0 (ld b WU16 (ptr_idx2 b phx last) 0)))
            (fun () ->
              ignore (call b TVoid "vk_rope" [phd; angles; phx; n_rot64])));
      if_then b (bin b BCmpLt n_rot hd) (fun () ->
        let tail = bin64 b B64Shl (bin64 b B64Sub hd64 n_rot64) (c64 b 1) in
        ignore (call b TPtr "memcpy" [ptr_idx2 b phd n_rot64; ptr_idx2 b phx n_rot64; tail]));
      term b TRetVoid | _ -> assert false);

  (* 2. ptlf_rope_pos_core *)
  def_fn "ptlf_rope_pos_core"
    [("dst", TPtr); ("x", TPtr); ("poss", TPtr); ("ne0", TI64);
     ("n_tokens", TI64); ("args", TPtr); ("ith", TI32); ("nth", TI32)] TVoid
    (fun b -> function [dst; x; poss; ne0; n_tokens; args; ith; nth] ->
      let hd = ld b WI32 args off_ra_head_dim in
      let n_rot = call b TI32 "ptlf_ext_ptlf_layer_rope_n_rot" [ld b WI32 args off_ra_n_rot; hd] in
      let half = bin b BAsr n_rot (c32 b 1) in
      let is_split = call b TI32 "ptlf_ext_ptlf_rope_is_split" [ld b WI32 args off_ra_rope_type] in
      let hd64 = i32_to_i64z b hd in
      let n_heads64 = bin64 b B64UDiv ne0 hd64 in
      let n_heads = i64_to_i32 b n_heads64 in
      let pd_ptr = ld b WI64 args off_ra_pos_delta_ptr in
      let pos_delta = vreg b TI32 in mov b pos_delta (c32 b 0);
      if_then b (bin64 b B64CmpNe pd_ptr (c64 b 0)) (fun () -> mov b pos_delta (ld b WI32 pd_ptr 0));
      let total_th = bin64 b B64Mul n_tokens n_heads64 in
      let nth64 = i32_to_i64z b nth in
      let ith64 = i32_to_i64z b ith in
      let th0 = bin64 b B64UDiv (bin64 b B64Mul total_th ith64) nth64 in
      let th1 = bin64 b B64UDiv (bin64 b B64Mul total_th (bin64 b B64Add ith64 (c64 b 1))) nth64 in
      let n_rot64 = i32_to_i64z b n_rot in
      let half64 = i32_to_i64z b half in
      let ang_stk = alloca b 512 and ac_stk = alloca b 256 and as_stk = alloca b 256 in
      let angles = vreg b TPtr and ang_c = vreg b TPtr and ang_s = vreg b TPtr in
      let use_heap = bin64 b B64CmpUGt n_rot64 (c64 b 256) in
      if_else b use_heap
        (fun () ->
          mov b angles (call b TPtr "malloc" [bin64 b B64Shl n_rot64 (c64 b 1)]);
          mov b ang_c  (call b TPtr "malloc" [bin64 b B64Shl half64 (c64 b 1)]);
          mov b ang_s  (call b TPtr "malloc" [bin64 b B64Shl half64 (c64 b 1)]))
        (fun () -> mov b angles ang_stk; mov b ang_c ac_stk; mov b ang_s as_stk);
      let rope_step = ld b WI64 args off_ra_rope_step in
      let sin_qtr = ld b WI64 args off_ra_sin_qtr in
      let cv_p = alloca b 4 and sv_p = alloca b 4 in
      let last_t = vreg b TI64 in mov b last_t (c64 b (-1));
      for_u64 b th0 th1 (c64 b 1) (fun th ->
        let th32 = i64_to_i32 b th in
        let t = i32_to_i64z b (call b TI32 "ptlf_ext_ptlf_rope_tok_idx" [th32; n_heads]) in
        let h = i32_to_i64z b (call b TI32 "ptlf_ext_ptlf_rope_head_idx" [th32; n_heads]) in
        if_then b (bin64 b B64CmpNe t last_t) (fun () ->
          let eff_pos = call b TI32 "ptlf_ext_tg_effective_pos" [ld b WI32 (ptr_idx4 b poss t) 0; pos_delta] in
          for_u64 b (c64 b 0) half64 (c64 b 1) (fun j ->
            let ang = bin b BMul eff_pos (ld b WI32 (ptr_idx4 b rope_step j) 0) in
            ignore (call b TVoid "ptlf_bam_sincos_p16" [ang; sin_qtr; cv_p; sv_p]);
            let cv = ld b WU16 cv_p 0 and sv = ld b WU16 sv_p 0 in
            let j2 = bin64 b B64Shl j (c64 b 1) in
            st b WI16 (ptr_idx2 b angles j2) 0 cv;
            st b WI16 (ptr_idx2 b angles (bin64 b B64Add j2 (c64 b 1))) 0 sv;
            st b WI16 (ptr_idx2 b ang_c j) 0 cv;
            st b WI16 (ptr_idx2 b ang_s j) 0 sv);
          mov b last_t t);
        let off = bin64 b B64Add (bin64 b B64Mul t ne0) (bin64 b B64Mul h hd64) in
        ignore (call b TVoid "ptlf_rope_apply_head_simd"
          [ptr_idx2 b dst off; ptr_idx2 b x off; angles; ang_c; ang_s; hd; n_rot; half; is_split]));
      if_then b use_heap (fun () ->
        ignore (call b TVoid "free" [angles]);
        ignore (call b TVoid "free" [ang_c]);
        ignore (call b TVoid "free" [ang_s]));
      term b TRetVoid | _ -> assert false);

  (* 3. ptlf_rope_qk_pos_core *)
  def_fn "ptlf_rope_qk_pos_core"
    [("dst", TPtr); ("qkv_flat", TPtr); ("poss", TPtr);
     ("nq", TI64); ("nk", TI64); ("n_tokens", TI64);
     ("args", TPtr); ("ith", TI32); ("nth", TI32)] TVoid
    (fun b -> function [dst; qkv_flat; poss; nq; nk; n_tokens; args; ith; nth] ->
      let hd = ld b WI32 args off_ra_head_dim in
      let n_rot = call b TI32 "ptlf_ext_ptlf_layer_rope_n_rot" [ld b WI32 args off_ra_n_rot; hd] in
      let half = bin b BAsr n_rot (c32 b 1) in
      let is_split = call b TI32 "ptlf_ext_ptlf_rope_is_split" [ld b WI32 args off_ra_rope_type] in
      let hd64 = i32_to_i64z b hd in
      let nh_q64 = bin64 b B64UDiv nq hd64 in
      let nh_k64 = bin64 b B64UDiv nk hd64 in
      let nh_tot64 = bin64 b B64Add nh_q64 nh_k64 in
      let nh_q = i64_to_i32 b nh_q64 in
      let nh_tot = i64_to_i32 b nh_tot64 in
      let pd_ptr = ld b WI64 args off_ra_pos_delta_ptr in
      let pos_delta = vreg b TI32 in mov b pos_delta (c32 b 0);
      if_then b (bin64 b B64CmpNe pd_ptr (c64 b 0)) (fun () -> mov b pos_delta (ld b WI32 pd_ptr 0));
      let total_th = bin64 b B64Mul n_tokens nh_tot64 in
      let nth64 = i32_to_i64z b nth and ith64 = i32_to_i64z b ith in
      let th0 = bin64 b B64UDiv (bin64 b B64Mul total_th ith64) nth64 in
      let th1 = bin64 b B64UDiv (bin64 b B64Mul total_th (bin64 b B64Add ith64 (c64 b 1))) nth64 in
      let n_rot64 = i32_to_i64z b n_rot and half64 = i32_to_i64z b half in
      let ang_stk = alloca b 512 and ac_stk = alloca b 256 and as_stk = alloca b 256 in
      let angles = vreg b TPtr and ang_c = vreg b TPtr and ang_s = vreg b TPtr in
      let use_heap = bin64 b B64CmpUGt n_rot64 (c64 b 256) in
      if_else b use_heap
        (fun () ->
          mov b angles (call b TPtr "malloc" [bin64 b B64Shl n_rot64 (c64 b 1)]);
          mov b ang_c  (call b TPtr "malloc" [bin64 b B64Shl half64 (c64 b 1)]);
          mov b ang_s  (call b TPtr "malloc" [bin64 b B64Shl half64 (c64 b 1)]))
        (fun () -> mov b angles ang_stk; mov b ang_c ac_stk; mov b ang_s as_stk);
      let rope_step = ld b WI64 args off_ra_rope_step in
      let sin_qtr = ld b WI64 args off_ra_sin_qtr in
      let q_elems = bin64 b B64Mul nq n_tokens in
      let src_k = ptr_idx2 b qkv_flat q_elems in
      let dst_k = ptr_idx2 b dst q_elems in
      let cv_p = alloca b 4 and sv_p = alloca b 4 in
      let last_t = vreg b TI64 in mov b last_t (c64 b (-1));
      for_u64 b th0 th1 (c64 b 1) (fun th ->
        let th32 = i64_to_i32 b th in
        let t = i32_to_i64z b (call b TI32 "ptlf_ext_ptlf_rope_tok_idx" [th32; nh_tot]) in
        let h32 = call b TI32 "ptlf_ext_ptlf_rope_head_idx" [th32; nh_tot] in
        if_then b (bin64 b B64CmpNe t last_t) (fun () ->
          let eff_pos = call b TI32 "ptlf_ext_tg_effective_pos" [ld b WI32 (ptr_idx4 b poss t) 0; pos_delta] in
          for_u64 b (c64 b 0) half64 (c64 b 1) (fun j ->
            let ang = bin b BMul eff_pos (ld b WI32 (ptr_idx4 b rope_step j) 0) in
            ignore (call b TVoid "ptlf_bam_sincos_p16" [ang; sin_qtr; cv_p; sv_p]);
            let cv = ld b WU16 cv_p 0 and sv = ld b WU16 sv_p 0 in
            let j2 = bin64 b B64Shl j (c64 b 1) in
            st b WI16 (ptr_idx2 b angles j2) 0 cv;
            st b WI16 (ptr_idx2 b angles (bin64 b B64Add j2 (c64 b 1))) 0 sv;
            st b WI16 (ptr_idx2 b ang_c j) 0 cv;
            st b WI16 (ptr_idx2 b ang_s j) 0 sv);
          mov b last_t t);
        if_else b (bin b BCmpLt h32 nh_q)
          (fun () ->
            let off = bin64 b B64Add (bin64 b B64Mul t nq) (bin64 b B64Mul (i32_to_i64z b h32) hd64) in
            ignore (call b TVoid "ptlf_rope_apply_head_simd"
              [ptr_idx2 b dst off; ptr_idx2 b qkv_flat off; angles; ang_c; ang_s; hd; n_rot; half; is_split]))
          (fun () ->
            let hk = i32_to_i64z b (bin b BSub h32 nh_q) in
            let off = bin64 b B64Add (bin64 b B64Mul t nk) (bin64 b B64Mul hk hd64) in
            ignore (call b TVoid "ptlf_rope_apply_head_simd"
              [ptr_idx2 b dst_k off; ptr_idx2 b src_k off; angles; ang_c; ang_s; hd; n_rot; half; is_split])));
      if_then b use_heap (fun () ->
        ignore (call b TVoid "free" [angles]);
        ignore (call b TVoid "free" [ang_c]);
        ignore (call b TVoid "free" [ang_s]));
      term b TRetVoid | _ -> assert false);

  (* 4. ptlf_radix_kv_push_core *)
  def_fn "ptlf_radix_kv_push_core"
    [("k_rope", TPtr); ("v", TPtr); ("toks", TPtr); ("poss", TPtr);
     ("pos_delta", TI32); ("sids", TPtr); ("n_tokens", TI64); ("kv_dim", TI64);
     ("hd", TI32); ("n_kv", TI32); ("kv_heads", TPtr);
     ("ith", TI32); ("nth", TI32)] TVoid
    (fun b -> function [k_rope; v; toks; poss; pos_delta; sids; n_tokens; kv_dim; hd; n_kv; kv_heads; ith; nth] ->
      let hd64 = i32_to_i64z b hd in
      let h0 = i32_to_i64z b (bin b BZDiv (bin b BMul n_kv ith) nth) in
      let h1 = i32_to_i64z b (bin b BZDiv (bin b BMul n_kv (bin b BAdd ith (c32 b 1))) nth) in
      for_u64 b h0 h1 (c64 b 1) (fun h ->
        let kh = ptr_add b kv_heads (bin64 b B64Mul h (c64 b 80)) in
        if_then b (bin64 b B64CmpEq (ld b WI64 kh off_rmh_root) (c64 b 0)) (fun () ->
          st b WI64 kh off_rmh_root (call b TPtr "ptlf_radix_m7_new" []));
        let bcap = ld b WI64 kh off_rmh_batch_cap in
        if_then b (bin64 b B64CmpUGt n_tokens bcap) (fun () ->
          st b WI64 kh off_rmh_batch_start (call b TPtr "realloc" [ld b WI64 kh off_rmh_batch_start; bin64 b B64Shl n_tokens (c64 b 3)]);
          st b WI64 kh off_rmh_batch_pos (call b TPtr "realloc" [ld b WI64 kh off_rmh_batch_pos; bin64 b B64Shl n_tokens (c64 b 3)]);
          st b WI64 kh off_rmh_batch_seq (call b TPtr "realloc" [ld b WI64 kh off_rmh_batch_seq; bin64 b B64Shl n_tokens (c64 b 2)]);
          st b WI64 kh off_rmh_batch_cap n_tokens);
        for_u64 b (c64 b 0) n_tokens (c64 b 1) (fun t ->
          let sid = vreg b TI32 in mov b sid (c32 b 0);
          if_then b (bin64 b B64CmpNe sids (c64 b 0)) (fun () -> mov b sid (ld b WI32 (ptr_idx4 b sids t) 0));
          if_then b (bin b BCmpLt sid (c32 b 0)) (fun () -> mov b sid (c32 b 0));
          let sid64 = i32_to_i64z b sid in
          let n_slots = ld b WI64 kh off_rmh_n_slots in
          if_then b (bin64 b B64CmpUGe sid64 n_slots) (fun () ->
            let new_n = bin64 b B64Add sid64 (c64 b 1) in
            let slots_new = call b TPtr "realloc" [ld b WI64 kh off_rmh_slots; bin64 b B64Mul new_n (c64 b 24)] in
            let diff = bin64 b B64Sub new_n n_slots in
            ignore (call b TPtr "memset" [ptr_add b slots_new (bin64 b B64Mul n_slots (c64 b 24)); c32 b 0; bin64 b B64Mul diff (c64 b 24)]);
            st b WI64 kh off_rmh_slots slots_new;
            st b WI64 kh off_rmh_n_slots new_n);
          let sl = ptr_add b (ld b WI64 kh off_rmh_slots) (bin64 b B64Mul sid64 (c64 b 24)) in
          if_then b (bin64 b B64CmpNe poss (c64 b 0)) (fun () ->
            let eff_p = call b TI32 "ptlf_ext_tg_effective_pos" [ld b WI32 (ptr_idx4 b poss t) 0; pos_delta] in
            let cl = call b TI32 "ptlf_ext_tg_radix_clamp_len" [eff_p; i64_to_i32 b (ld b WI64 sl off_rms_len)] in
            st b WI64 sl off_rms_len (i32_to_i64z b cl));
          let sl_len = ld b WI64 sl off_rms_len in
          let sl_cap = ld b WI64 sl off_rms_cap in
          if_then b (bin64 b B64CmpUGt (bin64 b B64Add sl_len (c64 b 1)) sl_cap) (fun () ->
            let nc = vreg b TI64 in
            if_else b (bin64 b B64CmpEq sl_cap (c64 b 0))
              (fun () -> mov b nc (c64 b 512))
              (fun () -> mov b nc (bin64 b B64Shl sl_cap (c64 b 1)));
            st b WI64 sl off_rms_seq (call b TPtr "realloc" [ld b WI64 sl off_rms_seq; bin64 b B64Shl nc (c64 b 3)]);
            st b WI64 sl off_rms_cap nc);
          let seq_arr = ld b WI64 sl off_rms_seq in
          let cur = vreg b TPtr in
          if_else b (bin64 b B64CmpEq sl_len (c64 b 0))
            (fun () -> mov b cur (ld b WI64 kh off_rmh_root))
            (fun () -> mov b cur (ld b WI64 (ptr_add b seq_arr (bin64 b B64Shl (bin64 b B64Sub sl_len (c64 b 1)) (c64 b 3))) 0));
          let cur2 = call b TPtr "ptlf_radix_m7_get_or_add" [cur; ld b WI32 (ptr_idx4 b toks t) 0] in
          if_then b (bin b BCmpEq (ld b WI32 cur2 off_rm7_has_val) (c32 b 0)) (fun () ->
            let kv_off = bin64 b B64Add (bin64 b B64Mul t kv_dim) (bin64 b B64Mul h hd64) in
            ignore (call b TVoid "ptlf_m7_pack_vec" [ptr_add b cur2 (c64 b off_rm7_k); ptr_idx2 b k_rope kv_off; hd64]);
            ignore (call b TVoid "ptlf_m7_pack_vec" [ptr_add b cur2 (c64 b off_rm7_v); ptr_idx2 b v kv_off; hd64]);
            st b WI32 cur2 off_rm7_has_val (c32 b 1));
          st b WI32 (ptr_idx4 b (ld b WI64 kh off_rmh_batch_seq) t) 0 sid;
          st b WI64 (ptr_add b (ld b WI64 kh off_rmh_batch_start) (bin64 b B64Shl t (c64 b 3))) 0 (c64 b 0);
          st b WI64 (ptr_add b (ld b WI64 kh off_rmh_batch_pos) (bin64 b B64Shl t (c64 b 3))) 0 sl_len;
          st b WI64 (ptr_add b seq_arr (bin64 b B64Shl sl_len (c64 b 3))) 0 cur2;
          st b WI64 sl off_rms_len (bin64 b B64Add sl_len (c64 b 1))));
      term b TRetVoid | _ -> assert false);

  (* 5. ptlf_radix_attn_core *)
  def_fn "ptlf_radix_attn_core"
    [("dst", TPtr); ("q_rope", TPtr); ("q_dim", TI64); ("n_tokens", TI64);
     ("n_head", TI32); ("n_head_kv", TI32); ("hd", TI32); ("sc_attn", TI32);
     ("non_causal", TI32); ("attn_sinks", TPtr); ("kv_heads", TPtr);
     ("ith", TI32); ("nth", TI32)] TVoid
    (fun b -> function [dst; q_rope; q_dim; n_tokens; n_head; n_head_kv; hd; sc_attn; non_causal; attn_sinks; kv_heads; ith; nth] ->
      let n_head64 = i32_to_i64z b n_head in
      let hd64 = i32_to_i64z b hd in
      let total = bin64 b B64Mul n_tokens n_head64 in
      let nb_hd = i32_to_i64z b (call b TI32 "ptlf_ext_loader_nb" [hd]) in
      let j_init = i32_to_i64z b (call b TI32 "ptlf_ext_ptlf_attn_sched_init" [ith]) in
      let j_step = i32_to_i64z b (call b TI32 "ptlf_ext_ptlf_attn_sched_step" [nth]) in
      let qi16_stk = alloca b 1024 and qsc_stk = alloca b 32 and qrel_stk = alloca b 32 in
      let qi16 = vreg b TPtr and qsc = vreg b TPtr and qrel = vreg b TPtr in
      let use_q_heap = bin64 b B64CmpUGt nb_hd (c64 b 16) in
      if_else b use_q_heap
        (fun () ->
          mov b qi16 (call b TPtr "malloc" [bin64 b B64Shl nb_hd (c64 b 6)]);
          mov b qsc  (call b TPtr "malloc" [bin64 b B64Shl nb_hd (c64 b 1)]);
          mov b qrel (call b TPtr "malloc" [bin64 b B64Shl nb_hd (c64 b 1)]))
        (fun () -> mov b qi16 qi16_stk; mov b qsc qsc_stk; mov b qrel qrel_stk);
      let scores_stk = alloca b 1024 and probs_stk = alloca b 1024 and pv_sc_stk = alloca b 1024 in
      let v_sc_stk = alloca b 1024 and pv_rel_stk = alloca b 1024 and v_ptrs_stk = alloca b 4096 in
      let q_q_p = alloca b 4 and q_nz_p = alloca b 4 in
      let q_pv_p = alloca b 4 and nz_pv_p = alloca b 4 in
      let rot_blk = alloca b 64 and va_tot = alloca b 128 in
      let vq_tmp = alloca b 64 and vsc_tmp = alloca b 4 in
      let j = vreg b TI64 in mov b j j_init;
      let ljh = lbl b and ljb = lbl b and lje = lbl b in
      term b (TJmp ljh);
      bind b ljh;
      term b (TBr (bin64 b B64CmpULt j total, ljb, lje));
      bind b ljb;
      let t = bin64 b B64UDiv j n_head64 in
      let h64 = bin64 b B64URem j n_head64 in
      let h32 = i64_to_i32 b h64 in
      let kh_idx = i32_to_i64z b (call b TI32 "ptlf_ext_ptlf_fwd_gqa_kv_head" [h32; n_head; n_head_kv]) in
      let kh = ptr_add b kv_heads (bin64 b B64Mul kh_idx (c64 b 80)) in
      let bseq = i32_to_i64z b (ld b WI32 (ptr_idx4 b (ld b WI64 kh off_rmh_batch_seq) t) 0) in
      let sl = ptr_add b (ld b WI64 kh off_rmh_slots) (bin64 b B64Mul bseq (c64 b 24)) in
      let c_start = vreg b TI64 in mov b c_start (c64 b 0);
      if_then b (bin b BCmpEq non_causal (c32 b 0)) (fun () ->
        mov b c_start (ld b WI64 (ptr_add b (ld b WI64 kh off_rmh_batch_start) (bin64 b B64Shl t (c64 b 3))) 0));
      let bpos = ld b WI64 (ptr_add b (ld b WI64 kh off_rmh_batch_pos) (bin64 b B64Shl t (c64 b 3))) 0 in
      let sl_len = ld b WI64 sl off_rms_len in
      let c_end = i32_to_i64z b (call b TI32 "ptlf_ext_ptlf_attn_ctx_end" [bin b BCmpNe non_causal (c32 b 0); i64_to_i32 b bpos; i64_to_i32 b sl_len]) in
      let n_ctx = vreg b TI64 in mov b n_ctx (c64 b 1);
      if_then b (bin64 b B64CmpUGe c_end c_start) (fun () ->
        mov b n_ctx (bin64 b B64Add (bin64 b B64Sub c_end c_start) (c64 b 1)));
      let q_off = bin64 b B64Add (bin64 b B64Mul t q_dim) (bin64 b B64Mul h64 hd64) in
      let q_ptr = ptr_idx2 b q_rope q_off in
      for_u64 b (c64 b 0) nb_hd (c64 b 1) (fun bi ->
        let off = bin64 b B64Shl bi (c64 b 5) in
        let rem = bin64 b B64Sub hd64 off in
        let blen = vreg b TI64 in
        if_else b (bin64 b B64CmpULt rem (c64 b 32)) (fun () -> mov b blen rem) (fun () -> mov b blen (c64 b 32));
        ignore (call b TVoid "ptlf_rot32_to_m9_act_simd" [c64 b 0; ptr_idx2 b qi16 off; ptr_idx2 b qsc bi; ptr_idx2 b q_ptr off; blen]));
      st b WI16 q_q_p 0 (c32 b 0); st b WI16 q_nz_p 0 (c32 b 0);
      ignore (call b TVoid "ptlf_m9_compute_rel_scales_simd" [qrel; q_q_p; q_nz_p; qsc; nb_hd]);
      let q_q = ld b WI16 q_q_p 0 and q_nz = ld b WU16 q_nz_p 0 in
      let scores = vreg b TPtr and probs = vreg b TPtr and pv_sc = vreg b TPtr in
      let v_sc = vreg b TPtr and pv_rel = vreg b TPtr and v_ptrs = vreg b TPtr in
      let use_ctx_heap = bin64 b B64CmpUGt n_ctx (c64 b 512) in
      if_else b use_ctx_heap
        (fun () ->
          mov b scores (call b TPtr "malloc" [bin64 b B64Shl n_ctx (c64 b 1)]);
          mov b probs  (call b TPtr "malloc" [bin64 b B64Shl n_ctx (c64 b 1)]);
          mov b pv_sc  (call b TPtr "malloc" [bin64 b B64Shl n_ctx (c64 b 1)]);
          mov b v_sc   (call b TPtr "malloc" [bin64 b B64Shl n_ctx (c64 b 1)]);
          mov b pv_rel (call b TPtr "malloc" [bin64 b B64Shl n_ctx (c64 b 1)]);
          mov b v_ptrs (call b TPtr "malloc" [bin64 b B64Shl n_ctx (c64 b 3)]))
        (fun () ->
          mov b scores scores_stk; mov b probs probs_stk; mov b pv_sc pv_sc_stk;
          mov b v_sc v_sc_stk; mov b pv_rel pv_rel_stk; mov b v_ptrs v_ptrs_stk);
      let seq_arr = ld b WI64 sl off_rms_seq in
      for_u64 b (c64 b 0) n_ctx (c64 b 1) (fun c ->
        let node = ld b WI64 (ptr_add b seq_arr (bin64 b B64Shl (bin64 b B64Add c_start c) (c64 b 3))) 0 in
        let kn = ptr_add b node (c64 b off_rm7_k) in
        let raw_qk = call b TI32 "ptlf_m9_dot_q8_simd"
          [ld b WI64 kn off_mv_qi16; ld b WI64 kn off_mv_rel;
           ld b WI16 kn off_mv_vec_q; ld b WU16 kn off_mv_vec_nz;
           qi16; qrel; q_q; q_nz; nb_hd] in
        let sc = vreg b TI32 in
        if_else b (bin b BCmpEq sc_attn (c32 b ptlf_one16))
          (fun () -> mov b sc raw_qk)
          (fun () -> mov b sc (call b TI32 "p16_mul" [sc_attn; raw_qk]));
        st b WI16 (ptr_idx2 b scores c) 0 sc);
      if_else b (bin64 b B64CmpNe attn_sinks (c64 b 0))
        (fun () -> ignore (call b TVoid "ptlf_softmax_with_sink" [probs; scores; n_ctx; ld b WU16 (ptr_idx2 b attn_sinks h64) 0]))
        (fun () -> ignore (call b TVoid "ptlf_p16_softmax_vec" [probs; scores; n_ctx]));
      let sh_v = call b TI32 "ptlf_ext_ptlf_attn_sh_v" [i64_to_i32 b n_ctx] in
      let out_h = ptr_idx2 b dst q_off in
      let hd_aligned = bin64 b B64CmpEq (bin64 b B64And hd64 (c64 b 31)) (c64 b 0) in
      for_u64 b (c64 b 0) nb_hd (c64 b 1) (fun bi ->
        let off = bin64 b B64Shl bi (c64 b 5) in
        let rem = bin64 b B64Sub hd64 off in
        let blen = vreg b TI64 in
        if_else b (bin64 b B64CmpULt rem (c64 b 32)) (fun () -> mov b blen rem) (fun () -> mov b blen (c64 b 32));
        for_u64 b (c64 b 0) n_ctx (c64 b 1) (fun c ->
          let node = ld b WI64 (ptr_add b seq_arr (bin64 b B64Shl (bin64 b B64Add c_start c) (c64 b 3))) 0 in
          let vn = ptr_add b node (c64 b off_rm7_v) in
          st b WI16 (ptr_idx2 b v_sc c) 0 (ld b WU16 (ptr_idx2 b (ld b WI64 vn off_mv_sc) bi) 0);
          st b WI64 (ptr_add b v_ptrs (bin64 b B64Shl c (c64 b 3))) 0 (ptr_idx2 b (ld b WI64 vn off_mv_qi16) off));
        ignore (call b TVoid "ptlf_p16_mul_vec" [pv_sc; probs; v_sc; n_ctx]);
        st b WI16 q_pv_p 0 (c32 b 0); st b WI16 nz_pv_p 0 (c32 b 0);
        ignore (call b TVoid "ptlf_m9_compute_rel_scales_simd" [pv_rel; q_pv_p; nz_pv_p; pv_sc; n_ctx]);
        if_else b (bin b BCmpEq (ld b WU16 nz_pv_p 0) (c32 b 0))
          (fun () -> ignore (call b TPtr "memset" [rot_blk; c32 b 0; c64 b 64]))
          (fun () ->
            ignore (call b TPtr "memset" [va_tot; c32 b 0; c64 b 128]);
            ignore (call b TVoid "ptlf_m9_wsum_v_i16_chunk_simd" [va_tot; v_ptrs; pv_rel; n_ctx; sh_v]);
            let r_bias_v = call b TI32 "ptlf_ext_m_attn_v_r_bias" [ld b WI16 q_pv_p 0] in
            let sh_m3 = bin b BSub sh_v (c32 b 3) in
            for_u64 b (c64 b 0) (c64 b 32) (c64 b 1) (fun i ->
              let enc = call b TI32 "ptlf_m_q8_encode_hsum" [ld b WI32 (ptr_idx4 b va_tot i) 0; r_bias_v; sh_m3] in
              st b WI16 (ptr_idx2 b rot_blk i) 0 enc));
        if_else b hd_aligned
          (fun () -> ignore (call b TPtr "memcpy" [ptr_idx2 b out_h off; rot_blk; c64 b 64]))
          (fun () ->
            st b WI16 vsc_tmp 0 (c32 b 0);
            ignore (call b TVoid "ptlf_already_rot32_to_m9_simd" [vq_tmp; vsc_tmp; rot_blk]);
            ignore (call b TVoid "ptlf_m9_dequant_block_p16" [ptr_idx2 b out_h off; vq_tmp; ld b WU16 vsc_tmp 0; blen])));
      if_then b use_ctx_heap (fun () ->
        ignore (call b TVoid "free" [scores]);
        ignore (call b TVoid "free" [probs]);
        ignore (call b TVoid "free" [pv_sc]);
        ignore (call b TVoid "free" [v_sc]);
        ignore (call b TVoid "free" [pv_rel]);
        ignore (call b TVoid "free" [v_ptrs]));
      mov b j (bin64 b B64Add j j_step);
      term b (TJmp ljh);
      bind b lje;
      if_then b use_q_heap (fun () ->
        ignore (call b TVoid "free" [qi16]);
        ignore (call b TVoid "free" [qsc]);
        ignore (call b TVoid "free" [qrel]));
      term b TRetVoid | _ -> assert false);

  (* 6. ptlf_qkv_fused_core *)
  def_fn "ptlf_qkv_fused_core"
    [("dst_qkv", TPtr); ("Wq", TPtr); ("Wk", TPtr); ("Wv", TPtr);
     ("bq", TPtr); ("bk", TPtr); ("bv", TPtr);
     ("x_buf", TPtr); ("stride", TI64); ("s_rms", TPtr);
     ("n_tokens", TI64); ("ith", TI32); ("nth", TI32)] TVoid
    (fun b -> function [dst_qkv; wq; wk; wv; bq; bk; bv; x_buf; stride; s_rms; n_tokens; ith; nth] ->
      let nq = ld b WI64 wq off_n_rows in
      let nk = ld b WI64 wk off_n_rows in
      let nv = ld b WI64 wv off_n_rows in
      let nqk = bin64 b B64Add nq nk in
      let n_tot = bin64 b B64Add nqk nv in
      let r0_p = alloca b 8 and r1_p = alloca b 8 in
      st b WI64 r0_p 0 (c64 b 0); st b WI64 r1_p 0 (c64 b 0);
      let all_amx = bin b BAnd (bin64 b B64CmpNe (ld b WI64 wq off_amx_b) (c64 b 0))
                      (bin b BAnd (bin64 b B64CmpNe (ld b WI64 wk off_amx_b) (c64 b 0))
                        (bin64 b B64CmpNe (ld b WI64 wv off_amx_b) (c64 b 0))) in
      if_else b all_amx
        (fun () -> ignore (call b TVoid "ptlf_thread_row_bounds_16" [n_tot; ith; nth; r0_p; r1_p]))
        (fun () -> ignore (call b TVoid "ptlf_thread_row_bounds_4" [n_tot; ith; nth; r0_p; r1_p]));
      let r0 = ld b WI64 r0_p 0 and r1 = ld b WI64 r1_p 0 in
      let dst_k = ptr_idx2 b dst_qkv (bin64 b B64Mul nq n_tokens) in
      let dst_v = ptr_idx2 b dst_k (bin64 b B64Mul nk n_tokens) in
      let add_bias_range dst_base n_rows bias_p rs re =
        if_then b (bin64 b B64CmpNe bias_p (c64 b 0)) (fun () ->
          for_u64 b (c64 b 0) n_tokens (c64 b 1) (fun t ->
            let row = ptr_idx2 b dst_base (bin64 b B64Mul t n_rows) in
            for_u64 b rs re (c64 b 1) (fun rr ->
              let cur = ld b WU16 (ptr_idx2 b row rr) 0 in
              let bv_v = ld b WU16 (ptr_idx2 b bias_p rr) 0 in
              st b WI16 (ptr_idx2 b row rr) 0 (call b TI32 "p16_add" [cur; bv_v]))))
      in
      (* Q segment: [r0, min(r1, nq)) *)
      if_then b (bin64 b B64CmpULt r0 nq) (fun () ->
        let qe = vreg b TI64 in
        if_else b (bin64 b B64CmpULt r1 nq) (fun () -> mov b qe r1) (fun () -> mov b qe nq);
        ignore (call b TVoid "ptlf_gemm_raw_buf_range" [dst_qkv; wq; x_buf; stride; s_rms; n_tokens; r0; qe]);
        add_bias_range dst_qkv nq bq r0 qe);
      (* K segment: [max(r0, nq) - nq, min(r1, nqk) - nq) *)
      if_then b (bin b BAnd (bin64 b B64CmpULt r0 nqk) (bin64 b B64CmpUGt r1 nq)) (fun () ->
        let ks = vreg b TI64 and ke = vreg b TI64 in
        if_else b (bin64 b B64CmpUGt r0 nq) (fun () -> mov b ks (bin64 b B64Sub r0 nq)) (fun () -> mov b ks (c64 b 0));
        if_else b (bin64 b B64CmpULt r1 nqk) (fun () -> mov b ke (bin64 b B64Sub r1 nq)) (fun () -> mov b ke nk);
        ignore (call b TVoid "ptlf_gemm_raw_buf_range" [dst_k; wk; x_buf; stride; s_rms; n_tokens; ks; ke]);
        add_bias_range dst_k nk bk ks ke);
      (* V segment: [max(r0, nqk) - nqk, r1 - nqk) *)
      if_then b (bin64 b B64CmpUGt r1 nqk) (fun () ->
        let vs = vreg b TI64 in
        if_else b (bin64 b B64CmpUGt r0 nqk) (fun () -> mov b vs (bin64 b B64Sub r0 nqk)) (fun () -> mov b vs (c64 b 0));
        let ve = bin64 b B64Sub r1 nqk in
        ignore (call b TVoid "ptlf_gemm_raw_buf_range" [dst_v; wv; x_buf; stride; s_rms; n_tokens; vs; ve]);
        add_bias_range dst_v nv bv vs ve);
      term b TRetVoid | _ -> assert false);

  (* 7. ptlf_rmsnorm_rows_p16_core *)
  def_fn "ptlf_rmsnorm_rows_p16_core"
    [("dst", TPtr); ("x", TPtr); ("dim", TI64); ("total_rows", TI64);
     ("eps", TI32); ("gamma", TPtr); ("ith", TI32); ("nth", TI32)] TVoid
    (fun b -> function [dst; x; dim; total_rows; eps; gamma; ith; nth] ->
      let n_p16 = call b TI32 "p16_of_pos_int" [i64_to_i32 b dim] in
      let nth64 = i32_to_i64z b nth and ith64 = i32_to_i64z b ith in
      let h0 = bin64 b B64UDiv (bin64 b B64Mul total_rows ith64) nth64 in
      let h1 = bin64 b B64UDiv (bin64 b B64Mul total_rows (bin64 b B64Add ith64 (c64 b 1))) nth64 in
      let sq = call b TPtr "malloc" [bin64 b B64Shl dim (c64 b 1)] in
      let has_g = bin64 b B64CmpNe gamma (c64 b 0) in
      for_u64 b h0 h1 (c64 b 1) (fun idx ->
        let off = bin64 b B64Mul idx dim in
        let px = ptr_idx2 b x off in
        let pd = ptr_idx2 b dst off in
        ignore (call b TVoid "ptlf_p16_mul_vec" [sq; px; px; dim]);
        let sum_sq = call b TI32 "p16_sum_n" [sq; dim] in
        let mean_sq = call b TI32 "p16_div" [sum_sq; n_p16] in
        let irms = call b TI32 "p16_rsqrt" [call b TI32 "p16_add" [mean_sq; eps]] in
        for_u64 b (c64 b 0) dim (c64 b 1) (fun i ->
          st b WI16 (ptr_idx2 b pd i) 0 (call b TI32 "p16_mul" [ld b WU16 (ptr_idx2 b px i) 0; irms]));
        if_then b has_g (fun () ->
          ignore (call b TVoid "ptlf_p16_mul_vec" [pd; pd; gamma; dim])));
      ignore (call b TVoid "free" [sq]);
      term b TRetVoid | _ -> assert false);

  (* 8. ptlf_rms_scale_m7_core *)
  def_fn "ptlf_rms_scale_m7_core"
    [("dst", TPtr); ("x_buf", TPtr); ("stride", TI64); ("n_cols", TI64);
     ("eps", TI32); ("n_tokens", TI64); ("ith", TI32); ("nth", TI32)] TVoid
    (fun b -> function [dst; x_buf; stride; n_cols; eps; n_tokens; ith; nth] ->
      let nb = i32_to_i64z b (call b TI32 "ptlf_ext_loader_nb" [i64_to_i32 b n_cols]) in
      let nth64 = i32_to_i64z b nth and ith64 = i32_to_i64z b ith in
      let t0 = bin64 b B64UDiv (bin64 b B64Mul n_tokens ith64) nth64 in
      let t1 = bin64 b B64UDiv (bin64 b B64Mul n_tokens (bin64 b B64Add ith64 (c64 b 1))) nth64 in
      for_u64 b t0 t1 (c64 b 1) (fun t ->
        let base = ptr_add b x_buf (bin64 b B64Mul t stride) in
        let sc = call b TI32 "ptlf_m9_rms_scale_q8_simd"
          [eps; base; m8_tok_rel b base nb; m8_tok_q b base nb; m8_tok_nz b base nb; nb; n_cols] in
        st b WI16 (ptr_idx2 b dst t) 0 sc);
      term b TRetVoid | _ -> assert false);

  (* 9. ptlf_embed_m7_core *)
  def_fn "ptlf_embed_m7_core"
    [("dst", TPtr); ("tok_embd", TPtr); ("toks", TPtr); ("n_tokens", TI64);
     ("n_cols", TI64); ("stride", TI64); ("bpw_user", TI32); ("embd_scale_p16", TI32);
     ("ith", TI32); ("nth", TI32)] TVoid
    (fun b -> function [dst; tok_embd; toks; n_tokens; n_cols; stride; bpw_user; embd_scale_p16; ith; nth] ->
      let nth64 = i32_to_i64z b nth and ith64 = i32_to_i64z b ith in
      let t0 = bin64 b B64UDiv (bin64 b B64Mul n_tokens ith64) nth64 in
      let t1 = bin64 b B64UDiv (bin64 b B64Mul n_tokens (bin64 b B64Add ith64 (c64 b 1))) nth64 in
      let need_hmodes = call b TI32 "ptlf_ext_ptlf_fwd_embed_need_hmodes" [bpw_user] in
      let scale16 = bin b BAnd embd_scale_p16 (c32 b 0xffff) in
      let scaled_stk = alloca b 8192 in
      let scaled_heap = vreg b TPtr in mov b scaled_heap (c64 b 0);
      let scaled_buf = vreg b TPtr in mov b scaled_buf scaled_stk;
      if_then b (bin b BAnd (bin b BCmpNe scale16 (c32 b 0)) (bin64 b B64CmpULt t0 t1)) (fun () ->
        if_then b (bin64 b B64CmpUGt n_cols (c64 b 4096)) (fun () ->
          mov b scaled_heap (call b TPtr "malloc" [bin64 b B64Shl n_cols (c64 b 1)]);
          mov b scaled_buf scaled_heap));
      for_u64 b t0 t1 (c64 b 1) (fun t ->
        let base = ptr_add b dst (bin64 b B64Mul t stride) in
        let tok_id = i32_to_i64z b (ld b WI32 (ptr_idx4 b toks t) 0) in
        let raw_row = ptr_idx2 b tok_embd (bin64 b B64Mul tok_id n_cols) in
        let src_row = vreg b TPtr in mov b src_row raw_row;
        if_then b (bin b BCmpNe scale16 (c32 b 0)) (fun () ->
          for_u64 b (c64 b 0) n_cols (c64 b 1) (fun c ->
            let v = ld b WI16 (ptr_idx2 b raw_row c) 0 in
            let sv = call b TI32 "ptlf_ext_ptlf_fwd_embed_scale_elem" [v; scale16] in
            st b WI16 (ptr_idx2 b scaled_buf c) 0 sv);
          mov b src_row scaled_buf);
        ignore (call b TVoid "ptlf_m8_pack_tok_buf" [base; src_row; n_cols; c32 b 1; need_hmodes]));
      if_then b (bin64 b B64CmpNe scaled_heap (c64 b 0)) (fun () ->
        ignore (call b TVoid "free" [scaled_heap]));
      term b TRetVoid | _ -> assert false);
]
