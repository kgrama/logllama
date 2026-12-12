(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* mc_diffusion.ml -- Direct MIR implementations of the PTLF causal      *)
(*   block-diffusion state machine, lookahead verification cache, and    *)
(*   radix prefix KV tree helpers -> ELF64 .o.                           *)
(* ===================================================================== *)

open Mir
open Mc_lemmas
open Mc_block_isa

(* ptlf_diff_block_state_t LP64 byte offsets (sizeof = 336) *)
let off_dbs_block_len    = 0
let off_dbs_max_steps    = 4
let off_dbs_cur_step     = 8
let off_dbs_n_committed  = 12
let off_dbs_draft_tokens = 16
let off_dbs_committed    = 272

(* ptlf_diff_causal_cache_t LP64 byte offsets (sizeof = 304) *)
let off_dcc_block_len    = 0
let off_dcc_base_pos     = 4
let off_dcc_n_valid      = 8
let off_dcc_cursor       = 12
let off_dcc_n_vocab      = 16
let off_dcc_draft_tokens = 20
let off_dcc_cached_p16   = 280
let off_dcc_hits         = 288
let off_dcc_misses       = 292
let off_dcc_rollbacks    = 296

(* ptlf_radix_m7_node_t LP64 byte offsets (sizeof = 112) *)
let off_rm7_tok          = 0
let off_rm7_has_val      = 4
let off_rm7_k            = 8
let off_rm7_v            = 48
let off_rm7_children     = 88
let off_rm7_n_children   = 96
let off_rm7_cap_children = 104

(* ptlf_radix_p16_node_t LP64 byte offsets (sizeof = 48) *)
let off_rp16_tok          = 0
let off_rp16_children     = 24
let off_rp16_n_children   = 32
let off_rp16_cap_children = 40

let diffusion_funcs () : func list = [
  (* 1. ptlf_diff_block_init *)
  def_fn "ptlf_diff_block_init"
    [("st", TPtr); ("block_len", TI32); ("init_tok", TI32)] TVoid
    (fun b -> function [st_p; block_len; init_tok] ->
      let bl = call b TI32 "ptlf_ext_ptlf_diff_clamp_block_len" [block_len] in
      st b WI32 st_p off_dbs_block_len bl;
      st b WI32 st_p off_dbs_max_steps bl;
      st b WI32 st_p off_dbs_cur_step (c32 b 0);
      st b WI32 st_p off_dbs_n_committed (c32 b 0);
      let bl64 = i32_to_i64z b bl in
      let dt_base = ptr_add b st_p (c64 b off_dbs_draft_tokens) in
      let cm_base = ptr_add b st_p (c64 b off_dbs_committed) in
      for_u64 b (c64 b 0) bl64 (c64 b 1) (fun i ->
        st b WI32 (ptr_idx4 b dt_base i) 0 init_tok;
        st b WI8 (ptr_add b cm_base i) 0 (c32 b 0));
      term b TRetVoid | _ -> assert false);

  (* 2. ptlf_diff_block_step_verify *)
  def_fn "ptlf_diff_block_step_verify"
    [("st", TPtr); ("pred_tokens", TPtr); ("n_pred", TI32)] TI32
    (fun b -> function [st_p; pred_tokens; n_pred] ->
      let bl = ld b WI32 st_p off_dbs_block_len in
      let base = ld b WI32 st_p off_dbs_n_committed in
      let rem = call b TI32 "ptlf_ext_ptlf_diff_rem_budget" [bl; base; n_pred] in
      let ret = vreg b TI32 in
      mov b ret (c32 b 0);
      if_then b (bin b BCmpGt rem (c32 b 0)) (fun () ->
        let dt_base = ptr_add b st_p (c64 b off_dbs_draft_tokens) in
        let cm_base = ptr_add b st_p (c64 b off_dbs_committed) in
        let base64 = i32_to_i64z b base in
        let old_draft = vreg b TI32 in
        mov b old_draft (ld b WI32 (ptr_idx4 b dt_base base64) 0);
        let p0 = ld b WI32 pred_tokens 0 in
        st b WI32 (ptr_idx4 b dt_base base64) 0 p0;
        st b WI8 (ptr_add b cm_base base64) 0 (c32 b 1);
        let newly = vreg b TI32 in
        mov b newly (c32 b 1);
        let i = vreg b TI32 in
        mov b i (c32 b 1);
        let lh = lbl b and lb = lbl b and le = lbl b in
        term b (TJmp lh);
        bind b lh;
        term b (TBr (bin b BCmpLt i rem, lb, le));
        bind b lb;
        let im1_64 = i32_to_i64z b (bin b BSub i (c32 b 1)) in
        let prev_exact = ld b WI32 (ptr_idx4 b pred_tokens im1_64) 0 in
        let vok = call b TI32 "ptlf_ext_ptlf_diff_verify_tok" [old_draft; prev_exact] in
        let lmatch = lbl b and lmis = lbl b in
        term b (TBr (bin b BCmpNe vok (c32 b 0), lmatch, lmis));
        bind b lmatch;
        let idx64 = i32_to_i64z b (bin b BAdd base i) in
        let i64 = i32_to_i64z b i in
        mov b old_draft (ld b WI32 (ptr_idx4 b dt_base idx64) 0);
        st b WI32 (ptr_idx4 b dt_base idx64) 0 (ld b WI32 (ptr_idx4 b pred_tokens i64) 0);
        st b WI8 (ptr_add b cm_base idx64) 0 (c32 b 1);
        mov b newly (bin b BAdd newly (c32 b 1));
        mov b i (bin b BAdd i (c32 b 1));
        term b (TJmp lh);
        bind b lmis;
        let j = vreg b TI32 in
        mov b j i;
        let ljh = lbl b and ljb = lbl b and lje = lbl b in
        term b (TJmp ljh);
        bind b ljh;
        term b (TBr (bin b BCmpLt j rem, ljb, lje));
        bind b ljb;
        let bj64 = i32_to_i64z b (bin b BAdd base j) in
        let j64 = i32_to_i64z b j in
        st b WI32 (ptr_idx4 b dt_base bj64) 0 (ld b WI32 (ptr_idx4 b pred_tokens j64) 0);
        mov b j (bin b BAdd j (c32 b 1));
        term b (TJmp ljh);
        bind b lje;
        term b (TJmp le);
        bind b le;
        let new_comm = call b TI32 "ptlf_ext_ptlf_diff_advance" [base; newly] in
        st b WI32 st_p off_dbs_n_committed new_comm;
        st b WI32 st_p off_dbs_cur_step (bin b BAdd (ld b WI32 st_p off_dbs_cur_step) (c32 b 1));
        mov b ret newly);
      term b (TRet ret) | _ -> assert false);

  (* 3. ptlf_diff_causal_cache_init *)
  def_fn "ptlf_diff_causal_cache_init"
    [("c", TPtr); ("block_len", TI32); ("n_vocab", TI32)] TVoid
    (fun b -> function [c_p; block_len; n_vocab] ->
      ignore (call b TPtr "memset" [c_p; c32 b 0; c64 b 304]);
      st b WI32 c_p off_dcc_block_len block_len;
      st b WI32 c_p off_dcc_n_vocab n_vocab;
      let ok = bin b BAnd (bin b BCmpGt block_len (c32 b 0)) (bin b BCmpGt n_vocab (c32 b 0)) in
      if_then b ok (fun () ->
        let cnt = bin64 b B64Mul (i32_to_i64z b block_len) (i32_to_i64z b n_vocab) in
        let buf = call b TPtr "calloc" [cnt; c64 b 2] in
        st b WI64 c_p off_dcc_cached_p16 buf);
      term b TRetVoid | _ -> assert false);

  (* 4. ptlf_diff_causal_cache_reset *)
  def_fn "ptlf_diff_causal_cache_reset" [("c", TPtr)] TVoid
    (fun b -> function [c_p] ->
      if_then b (bin64 b B64CmpNe c_p (c64 b 0)) (fun () ->
        st b WI32 c_p off_dcc_n_valid (c32 b 0);
        st b WI32 c_p off_dcc_cursor (c32 b 0));
      term b TRetVoid | _ -> assert false);

  (* 5. ptlf_diff_causal_cache_free *)
  def_fn "ptlf_diff_causal_cache_free" [("c", TPtr)] TVoid
    (fun b -> function [c_p] ->
      if_then b (bin64 b B64CmpNe c_p (c64 b 0)) (fun () ->
        ignore (call b TVoid "free" [ld b WI64 c_p off_dcc_cached_p16]);
        ignore (call b TPtr "memset" [c_p; c32 b 0; c64 b 304]));
      term b TRetVoid | _ -> assert false);

  (* 6. ptlf_diff_causal_cache_try_hit *)
  def_fn "ptlf_diff_causal_cache_try_hit"
    [("c", TPtr); ("pos", TI32); ("tok", TI32); ("out_p16", TPtr)] TI32
    (fun b -> function [c_p; pos; tok; out_p16] ->
      let ret = vreg b TI32 in
      mov b ret (c32 b 0);
      if_then b (bin64 b B64CmpNe c_p (c64 b 0)) (fun () ->
        let bl = ld b WI32 c_p off_dcc_block_len in
        let cur = ld b WI32 c_p off_dcc_cursor in
        let nv = ld b WI32 c_p off_dcc_n_valid in
        let cached = ld b WI64 c_p off_dcc_cached_p16 in
        let can = call b TI32 "ptlf_ext_ptlf_diff_cache_can_serve" [bl; cur; nv] in
        let ready = bin b BAnd (bin b BCmpNe can (c32 b 0)) (bin64 b B64CmpNe cached (c64 b 0)) in
        if_else b ready
          (fun () ->
            let exp_pos = bin b BAdd (ld b WI32 c_p off_dcc_base_pos) cur in
            let dt_base = ptr_add b c_p (c64 b off_dcc_draft_tokens) in
            let exp_tok = ld b WI32 (ptr_idx4 b dt_base (i32_to_i64z b cur)) 0 in
            let hit = call b TI32 "ptlf_ext_ptlf_diff_cache_hit_check" [pos; exp_pos; tok; exp_tok] in
            if_else b (bin b BCmpNe hit (c32 b 0))
              (fun () ->
                if_then b (bin64 b B64CmpNe out_p16 (c64 b 0)) (fun () ->
                  let nvoc = i32_to_i64z b (ld b WI32 c_p off_dcc_n_vocab) in
                  let src = ptr_idx2 b cached (bin64 b B64Mul (i32_to_i64z b cur) nvoc) in
                  ignore (call b TPtr "memcpy" [out_p16; src; bin64 b B64Shl nvoc (c64 b 1)]));
                st b WI32 c_p off_dcc_cursor (bin b BAdd cur (c32 b 1));
                st b WI32 c_p off_dcc_hits (bin b BAdd (ld b WI32 c_p off_dcc_hits) (c32 b 1));
                mov b ret (c32 b 1))
              (fun () ->
                st b WI32 c_p off_dcc_n_valid (c32 b 0);
                st b WI32 c_p off_dcc_cursor (c32 b 0);
                st b WI32 c_p off_dcc_rollbacks (bin b BAdd (ld b WI32 c_p off_dcc_rollbacks) (c32 b 1));
                st b WI32 c_p off_dcc_misses (bin b BAdd (ld b WI32 c_p off_dcc_misses) (c32 b 1))))
          (fun () ->
            if_then b (bin b BCmpGt bl (c32 b 0)) (fun () ->
              st b WI32 c_p off_dcc_misses (bin b BAdd (ld b WI32 c_p off_dcc_misses) (c32 b 1)))));
      term b (TRet ret) | _ -> assert false);

  (* 7. ptlf_diff_causal_cache_store *)
  def_fn "ptlf_diff_causal_cache_store"
    [("c", TPtr); ("base_pos", TI32); ("tokens", TPtr); ("logits_p16", TPtr); ("count", TI32)] TVoid
    (fun b -> function [c_p; base_pos; tokens; logits_p16; count] ->
      if_then b (bin64 b B64CmpNe c_p (c64 b 0)) (fun () ->
        let cached = ld b WI64 c_p off_dcc_cached_p16 in
        if_then b (bin64 b B64CmpNe cached (c64 b 0)) (fun () ->
          let bl = ld b WI32 c_p off_dcc_block_len in
          let cnt = call b TI32 "ptlf_ext_ptlf_diff_cache_store_count" [bl; count] in
          if_then b (bin b BCmpGt cnt (c32 b 0)) (fun () ->
            st b WI32 c_p off_dcc_base_pos base_pos;
            st b WI32 c_p off_dcc_n_valid cnt;
            st b WI32 c_p off_dcc_cursor (c32 b 0);
            let cnt64 = i32_to_i64z b cnt in
            let dt_base = ptr_add b c_p (c64 b off_dcc_draft_tokens) in
            for_u64 b (c64 b 0) cnt64 (c64 b 1) (fun i ->
              st b WI32 (ptr_idx4 b dt_base i) 0 (ld b WI32 (ptr_idx4 b tokens i) 0));
            if_then b (bin64 b B64CmpNe logits_p16 (c64 b 0)) (fun () ->
              let nvoc = i32_to_i64z b (ld b WI32 c_p off_dcc_n_vocab) in
              let nbytes = bin64 b B64Shl (bin64 b B64Mul cnt64 nvoc) (c64 b 1) in
              ignore (call b TPtr "memcpy" [cached; logits_p16; nbytes])))));
      term b TRetVoid | _ -> assert false);

  (* 8. ptlf_radix_m7_new *)
  def_fn "ptlf_radix_m7_new" [] TPtr
    (fun b -> function [] ->
      term b (TRet (call b TPtr "calloc" [c64 b 1; c64 b 112])) | _ -> assert false);

  (* 9. ptlf_radix_m7_free_node *)
  def_fn "ptlf_radix_m7_free_node" [("node", TPtr)] TVoid
    (fun b -> function [node] ->
      if_then b (bin64 b B64CmpNe node (c64 b 0)) (fun () ->
        let nch = ld b WI64 node off_rm7_n_children in
        let ch = ld b WI64 node off_rm7_children in
        for_u64 b (c64 b 0) nch (c64 b 1) (fun i ->
          let child = ld b WI64 (ptr_add b ch (bin64 b B64Shl i (c64 b 3))) 0 in
          ignore (call b TVoid "ptlf_radix_m7_free_node" [child]);
          ignore (call b TVoid "free" [child]));
        ignore (call b TVoid "ptlf_m7_vec_free" [ptr_add b node (c64 b off_rm7_k)]);
        ignore (call b TVoid "ptlf_m7_vec_free" [ptr_add b node (c64 b off_rm7_v)]);
        ignore (call b TVoid "free" [ch]);
        st b WI64 node off_rm7_children (c64 b 0);
        st b WI64 node off_rm7_n_children (c64 b 0);
        st b WI64 node off_rm7_cap_children (c64 b 0));
      term b TRetVoid | _ -> assert false);

  (* 10. ptlf_radix_m7_get_or_add *)
  def_fn "ptlf_radix_m7_get_or_add" [("node", TPtr); ("tok", TI32)] TPtr
    (fun b -> function [node; tok] ->
      let nch = ld b WI64 node off_rm7_n_children in
      let ch = ld b WI64 node off_rm7_children in
      let found = vreg b TPtr in
      mov b found (c64 b 0);
      let i = vreg b TI64 in mov b i (c64 b 0);
      let lh = lbl b and lb = lbl b and le = lbl b in
      term b (TJmp lh);
      bind b lh;
      term b (TBr (bin64 b B64CmpULt i nch, lb, le));
      bind b lb;
      let child = ld b WI64 (ptr_add b ch (bin64 b B64Shl i (c64 b 3))) 0 in
      let lhit = lbl b and lnext = lbl b in
      term b (TBr (bin b BCmpEq (ld b WI32 child off_rm7_tok) tok, lhit, lnext));
      bind b lhit;
      mov b found child;
      term b (TJmp le);
      bind b lnext;
      mov b i (bin64 b B64Add i (c64 b 1));
      term b (TJmp lh);
      bind b le;
      if_then b (bin64 b B64CmpEq found (c64 b 0)) (fun () ->
        let cap = ld b WI64 node off_rm7_cap_children in
        let ok_cap = vreg b TI32 in mov b ok_cap (c32 b 1);
        if_then b (bin64 b B64CmpEq nch cap) (fun () ->
          let new_cap = vreg b TI64 in
          if_else b (bin64 b B64CmpNe cap (c64 b 0))
            (fun () -> mov b new_cap (bin64 b B64Shl cap (c64 b 1)))
            (fun () -> mov b new_cap (c64 b 4));
          let grown = call b TPtr "realloc" [ch; bin64 b B64Shl new_cap (c64 b 3)] in
          if_else b (bin64 b B64CmpNe grown (c64 b 0))
            (fun () ->
              st b WI64 node off_rm7_children grown;
              st b WI64 node off_rm7_cap_children new_cap)
            (fun () -> mov b ok_cap (c32 b 0)));
        if_then b (bin b BCmpNe ok_cap (c32 b 0)) (fun () ->
          let c = call b TPtr "ptlf_radix_m7_new" [] in
          if_then b (bin64 b B64CmpNe c (c64 b 0)) (fun () ->
            st b WI32 c off_rm7_tok tok;
            let ch2 = ld b WI64 node off_rm7_children in
            st b WI64 (ptr_add b ch2 (bin64 b B64Shl nch (c64 b 3))) 0 c;
            st b WI64 node off_rm7_n_children (bin64 b B64Add nch (c64 b 1));
            mov b found c)));
      term b (TRet found) | _ -> assert false);

  (* 11. ptlf_radix_p16_new *)
  def_fn "ptlf_radix_p16_new" [] TPtr
    (fun b -> function [] ->
      term b (TRet (call b TPtr "calloc" [c64 b 1; c64 b 48])) | _ -> assert false);

  (* 12. ptlf_radix_p16_get_or_add *)
  def_fn "ptlf_radix_p16_get_or_add" [("node", TPtr); ("tok", TI32)] TPtr
    (fun b -> function [node; tok] ->
      let nch = ld b WI64 node off_rp16_n_children in
      let ch = ld b WI64 node off_rp16_children in
      let found = vreg b TPtr in
      mov b found (c64 b 0);
      let i = vreg b TI64 in mov b i (c64 b 0);
      let lh = lbl b and lb = lbl b and le = lbl b in
      term b (TJmp lh);
      bind b lh;
      term b (TBr (bin64 b B64CmpULt i nch, lb, le));
      bind b lb;
      let child = ld b WI64 (ptr_add b ch (bin64 b B64Shl i (c64 b 3))) 0 in
      let lhit = lbl b and lnext = lbl b in
      term b (TBr (bin b BCmpEq (ld b WI32 child off_rp16_tok) tok, lhit, lnext));
      bind b lhit;
      mov b found child;
      term b (TJmp le);
      bind b lnext;
      mov b i (bin64 b B64Add i (c64 b 1));
      term b (TJmp lh);
      bind b le;
      if_then b (bin64 b B64CmpEq found (c64 b 0)) (fun () ->
        let cap = ld b WI64 node off_rp16_cap_children in
        let ok_cap = vreg b TI32 in mov b ok_cap (c32 b 1);
        if_then b (bin64 b B64CmpEq nch cap) (fun () ->
          let new_cap = vreg b TI64 in
          if_else b (bin64 b B64CmpNe cap (c64 b 0))
            (fun () -> mov b new_cap (bin64 b B64Shl cap (c64 b 1)))
            (fun () -> mov b new_cap (c64 b 4));
          let grown = call b TPtr "realloc" [ch; bin64 b B64Shl new_cap (c64 b 3)] in
          if_else b (bin64 b B64CmpNe grown (c64 b 0))
            (fun () ->
              st b WI64 node off_rp16_children grown;
              st b WI64 node off_rp16_cap_children new_cap)
            (fun () -> mov b ok_cap (c32 b 0)));
        if_then b (bin b BCmpNe ok_cap (c32 b 0)) (fun () ->
          let c = call b TPtr "ptlf_radix_p16_new" [] in
          if_then b (bin64 b B64CmpNe c (c64 b 0)) (fun () ->
            st b WI32 c off_rp16_tok tok;
            let ch2 = ld b WI64 node off_rp16_children in
            st b WI64 (ptr_add b ch2 (bin64 b B64Shl nch (c64 b 3))) 0 c;
            st b WI64 node off_rp16_n_children (bin64 b B64Add nch (c64 b 1));
            mov b found c)));
      term b (TRet found) | _ -> assert false);
]
