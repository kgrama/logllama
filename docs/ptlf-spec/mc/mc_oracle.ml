(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* mc_oracle.ml -- Direct MIR implementations of the 32-lane ternary-    *)
(*   peel sign oracle (pack, quant, binary min-heap, Phase A dot, top-K  *)
(*   surfacing, and in-place tile4 heapsort dedup) -> ELF64 .o.          *)
(* ===================================================================== *)

open Mir
open Mc_lemmas
open Mc_block_isa

(* ptlf_oracle_blk_t LP64 offsets (sizeof = 12) *)
let off_ob_sign    = 0
let off_ob_keep    = 4
let off_ob_scale_r = 8
let off_ob_c255    = 10
let off_ob_pad     = 11

(* ptlf_oracle_tensor_t LP64 offsets (sizeof = 48) *)
let off_ot_blks          = 0
let off_ot_row_scale_q12 = 8
let off_ot_n_rows        = 16
let off_ot_n_cols        = 24
let off_ot_nb            = 32
let off_ot_role_id       = 40

(* ptlf_oracle_cache_t LP64 offsets (sizeof = 40) *)
let off_oc_refresh_period = 0
let off_oc_step_idx       = 4
let off_oc_k_budget       = 8
let off_oc_k_valid        = 16
let off_oc_floor_score    = 24
let off_oc_cand_idx       = 32

(* ptlf_oracle_batch_cache_t LP64 offsets (sizeof = 48) *)
let off_obc_refresh_period = 0
let off_obc_max_slots      = 8
let off_obc_k_budget       = 16
let off_obc_step_idx       = 24
let off_obc_k_valid        = 32
let off_obc_cand_idx       = 40

let ptr_idx12 b base idx =
  ptr_add b base (bin64 b B64Mul idx (c64 b 12))

let oracle_funcs () : func list = [
  (* 1. ptlf_oracle_is_enabled_role *)
  def_fn "ptlf_oracle_is_enabled_role" [("role_id", TI32)] TI32
    (fun b -> function [role_id] ->
      let r = call b TI32 "ptlf_ext_oracle_role_enabled" [role_id] in
      term b (TRet (bin b BCmpNe r (c32 b 0))) | _ -> assert false);

  (* 2. ptlf_oracle_tensor_free *)
  def_fn "ptlf_oracle_tensor_free" [("ot", TPtr)] TVoid
    (fun b -> function [ot] ->
      if_then b (bin64 b B64CmpNe ot (c64 b 0)) (fun () ->
        ignore (call b TVoid "free" [ld b WI64 ot off_ot_blks]);
        ignore (call b TVoid "free" [ld b WI64 ot off_ot_row_scale_q12]);
        ignore (call b TPtr "memset" [ot; c32 b 0; c64 b 48]));
      term b TRetVoid | _ -> assert false);

  (* 3. ptlf_oracle_cache_init_kfrac *)
  def_fn "ptlf_oracle_cache_init_kfrac"
    [("c", TPtr); ("n_rows", TI64); ("refresh_period", TI32); ("kfrac_q8", TI32)] TVoid
    (fun b -> function [c_p; n_rows; refresh_period; kfrac_q8] ->
      ignore (call b TPtr "memset" [c_p; c32 b 0; c64 b 40]);
      st b WI32 c_p off_oc_refresh_period refresh_period;
      st b WI32 c_p off_oc_step_idx (c32 b 0);
      let kb32 = call b TI32 "ptlf_ext_oracle_select_k" [i64_to_i32 b n_rows; kfrac_q8; c32 b 64; c32 b 16384] in
      let kb = i32_to_i64z b kb32 in
      st b WI64 c_p off_oc_k_budget kb;
      if_then b (bin64 b B64CmpUGt kb (c64 b 0)) (fun () ->
        st b WI64 c_p off_oc_cand_idx (call b TPtr "calloc" [kb; c64 b 4]));
      term b TRetVoid | _ -> assert false);

  (* 4. ptlf_oracle_cache_free *)
  def_fn "ptlf_oracle_cache_free" [("c", TPtr)] TVoid
    (fun b -> function [c_p] ->
      if_then b (bin64 b B64CmpNe c_p (c64 b 0)) (fun () ->
        ignore (call b TVoid "free" [ld b WI64 c_p off_oc_cand_idx]);
        ignore (call b TPtr "memset" [c_p; c32 b 0; c64 b 40]));
      term b TRetVoid | _ -> assert false);

  (* 5. ptlf_oracle_batch_cache_init_kfrac *)
  def_fn "ptlf_oracle_batch_cache_init_kfrac"
    [("bc", TPtr); ("max_slots", TI64); ("n_rows", TI64); ("refresh_period", TI32); ("kfrac_q8", TI32)] TVoid
    (fun b -> function [bc; max_slots; n_rows; refresh_period; kfrac_q8] ->
      ignore (call b TPtr "memset" [bc; c32 b 0; c64 b 48]);
      st b WI32 bc off_obc_refresh_period refresh_period;
      st b WI64 bc off_obc_max_slots max_slots;
      let kb32 = call b TI32 "ptlf_ext_oracle_select_k" [i64_to_i32 b n_rows; kfrac_q8; c32 b 64; c32 b 16384] in
      let kb = i32_to_i64z b kb32 in
      st b WI64 bc off_obc_k_budget kb;
      let ok = bin b BAnd (bin64 b B64CmpUGt max_slots (c64 b 0)) (bin64 b B64CmpUGt kb (c64 b 0)) in
      if_then b ok (fun () ->
        st b WI64 bc off_obc_step_idx (call b TPtr "calloc" [max_slots; c64 b 4]);
        st b WI64 bc off_obc_k_valid (call b TPtr "calloc" [max_slots; c64 b 8]);
        st b WI64 bc off_obc_cand_idx (call b TPtr "calloc" [bin64 b B64Mul max_slots kb; c64 b 4]));
      term b TRetVoid | _ -> assert false);

  (* 6. ptlf_oracle_batch_cache_free *)
  def_fn "ptlf_oracle_batch_cache_free" [("bc", TPtr)] TVoid
    (fun b -> function [bc] ->
      if_then b (bin64 b B64CmpNe bc (c64 b 0)) (fun () ->
        ignore (call b TVoid "free" [ld b WI64 bc off_obc_step_idx]);
        ignore (call b TVoid "free" [ld b WI64 bc off_obc_k_valid]);
        ignore (call b TVoid "free" [ld b WI64 bc off_obc_cand_idx]);
        ignore (call b TPtr "memset" [bc; c32 b 0; c64 b 48]));
      term b TRetVoid | _ -> assert false);

  (* 7. ptlf_oracle_quant_act_p16_to_i8 *)
  def_fn "ptlf_oracle_quant_act_p16_to_i8"
    [("act_p16", TPtr); ("n_cols", TI64); ("out_i8", TPtr)] TVoid
    (fun b -> function [act_p16; n_cols; out_i8] ->
      let max_r = vreg b TI32 in mov b max_r (c32 b 0);
      for_u64 b (c64 b 0) n_cols (c64 b 1) (fun i ->
        let c = ld b WU16 (ptr_idx2 b act_p16 i) 0 in
        let cr = call b TI32 "ptlf_ext_code_r" [c] in
        if_then b (bin b BCmpGt cr max_r) (fun () -> mov b max_r cr));
      for_u64 b (c64 b 0) n_cols (c64 b 1) (fun i ->
        let c = ld b WU16 (ptr_idx2 b act_p16 i) 0 in
        let q = call b TI32 "ptlf_ext_oracle_quant_act_p16_elem" [c; max_r] in
        st b WI8 (ptr_add b out_i8 i) 0 q);
      term b TRetVoid | _ -> assert false);

  (* 8. ptlf_oracle_heap_sift_up *)
  def_fn "ptlf_oracle_heap_sift_up"
    [("vals", TPtr); ("idxs", TPtr); ("idx", TI64)] TVoid
    (fun b -> function [vals; idxs; idx] ->
      let cur = vreg b TI32 in mov b cur (i64_to_i32 b idx);
      let v = ld b WI32 (ptr_idx4 b vals idx) 0 in
      let r = ld b WI32 (ptr_idx4 b idxs idx) 0 in
      let lh = lbl b and lb = lbl b and le = lbl b in
      term b (TJmp lh);
      bind b lh;
      term b (TBr (bin b BCmpGt cur (c32 b 0), lb, le));
      bind b lb;
      let par = call b TI32 "ptlf_ext_oracle_heap_parent" [cur] in
      let par64 = i32_to_i64z b par in
      let vp = ld b WI32 (ptr_idx4 b vals par64) 0 in
      let lmv = lbl b in
      term b (TBr (bin b BCmpLt v vp, lmv, le));
      bind b lmv;
      let cur64 = i32_to_i64z b cur in
      st b WI32 (ptr_idx4 b vals cur64) 0 vp;
      st b WI32 (ptr_idx4 b idxs cur64) 0 (ld b WI32 (ptr_idx4 b idxs par64) 0);
      mov b cur par;
      term b (TJmp lh);
      bind b le;
      let cur64 = i32_to_i64z b cur in
      st b WI32 (ptr_idx4 b vals cur64) 0 v;
      st b WI32 (ptr_idx4 b idxs cur64) 0 r;
      term b TRetVoid | _ -> assert false);

  (* 9. ptlf_oracle_heap_sift_down *)
  def_fn "ptlf_oracle_heap_sift_down"
    [("vals", TPtr); ("idxs", TPtr); ("k", TI64)] TVoid
    (fun b -> function [vals; idxs; k] ->
      let cur = vreg b TI32 in mov b cur (c32 b 0);
      let n = i64_to_i32 b k in
      let v = ld b WI32 vals 0 in
      let r = ld b WI32 idxs 0 in
      let lh = lbl b and lcont = lbl b and le = lbl b in
      term b (TJmp lh);
      bind b lh;
      let l = call b TI32 "ptlf_ext_oracle_heap_left" [cur] in
      term b (TBr (bin b BCmpLt l n, lcont, le));
      bind b lcont;
      let ri = call b TI32 "ptlf_ext_oracle_heap_right" [cur] in
      let sm = vreg b TI32 in mov b sm l;
      if_then b (bin b BCmpLt ri n) (fun () ->
        let vri = ld b WI32 (ptr_idx4 b vals (i32_to_i64z b ri)) 0 in
        let vl = ld b WI32 (ptr_idx4 b vals (i32_to_i64z b l)) 0 in
        if_then b (bin b BCmpLt vri vl) (fun () -> mov b sm ri));
      let sm64 = i32_to_i64z b sm in
      let vsm = ld b WI32 (ptr_idx4 b vals sm64) 0 in
      let lmv = lbl b in
      term b (TBr (bin b BCmpLt vsm v, lmv, le));
      bind b lmv;
      let cur64 = i32_to_i64z b cur in
      st b WI32 (ptr_idx4 b vals cur64) 0 vsm;
      st b WI32 (ptr_idx4 b idxs cur64) 0 (ld b WI32 (ptr_idx4 b idxs sm64) 0);
      mov b cur sm;
      term b (TJmp lh);
      bind b le;
      let cur64 = i32_to_i64z b cur in
      st b WI32 (ptr_idx4 b vals cur64) 0 v;
      st b WI32 (ptr_idx4 b idxs cur64) 0 r;
      term b TRetVoid | _ -> assert false);

  (* 10. ptlf_oracle_phase_a_row *)
  def_fn "ptlf_oracle_phase_a_row"
    [("row_blks", TPtr); ("nb", TI64); ("act_i8", TPtr); ("n_cols", TI64)] TI32
    (fun b -> function [row_blks; nb; act_i8; n_cols] ->
      let total = vreg b TI32 in mov b total (c32 b 0);
      let tail = alloca b 32 in
      for_u64 b (c64 b 0) nb (c64 b 1) (fun bi ->
        let bp = ptr_idx12 b row_blks bi in
        let km = ld b WI32 bp off_ob_keep in
        if_then b (bin b BCmpNe km (c32 b 0)) (fun () ->
          let c0 = bin64 b B64Shl bi (c64 b 5) in
          let va = vreg b TB256 in
          if_else b (bin64 b B64CmpULe (bin64 b B64Add c0 (c64 b 32)) n_cols)
            (fun () -> mov b va (b256_load b (ptr_add b act_i8 c0)))
            (fun () ->
              let cnt = bin64 b B64Sub n_cols c0 in
              ignore (call b TPtr "memset" [tail; c32 b 0; c64 b 32]);
              ignore (call b TPtr "memcpy" [tail; ptr_add b act_i8 c0; cnt]);
              mov b va (b256_load b tail));
          let sg = ld b WI32 bp off_ob_sign in
          let bdot = call b TI32 "ptlf_isa_b32_oracle_dot_i8" [sg; km; va] in
          let c255 = ld b WU8 bp off_ob_c255 in
          mov b total (call b TI32 "ptlf_ext_oracle_phase_a_p16_accum" [total; bdot; c255])));
      term b (TRet total) | _ -> assert false);

  (* 11. ptlf_oracle_phase_a_m7_row *)
  def_fn "ptlf_oracle_phase_a_m7_row"
    [("row_blks", TPtr); ("nb", TI64); ("act_i8", TPtr); ("xrel", TPtr)] TI32
    (fun b -> function [row_blks; nb; act_i8; xrel] ->
      let total = vreg b TI32 in mov b total (c32 b 0);
      let bm = call b TB256 "ptlf_isa_b32_oracle_bit_mask" [] in
      let sm = call b TB256 "ptlf_isa_b32_oracle_shuf_mask" [] in
      for_u64 b (c64 b 0) nb (c64 b 1) (fun bi ->
        let bp = ptr_idx12 b row_blks bi in
        let km = ld b WI32 bp off_ob_keep in
        if_then b (bin b BCmpNe km (c32 b 0)) (fun () ->
          let sr = ld b WI16 bp off_ob_scale_r in
          let xr = ld b WI16 (ptr_idx2 b xrel bi) 0 in
          let sc_blk = call b TI32 "ptlf_ext_oracle_block_scale_q16" [sr; xr] in
          if_then b (bin b BCmpNe sc_blk (c32 b 0)) (fun () ->
            let va = b256_load b (ptr_add b act_i8 (bin64 b B64Shl bi (c64 b 5))) in
            let sg = ld b WI32 bp off_ob_sign in
            let bdot = call b TI32 "ptlf_isa_b32_oracle_dot_i8_pre" [sg; km; va; bm; sm] in
            mov b total (call b TI32 "ptlf_ext_oracle_block_accum" [total; bdot; sc_blk]))));
      term b (TRet total) | _ -> assert false);

  (* 12. ptlf_oracle_pack_p16 *)
  def_fn "ptlf_oracle_pack_p16"
    [("p16_data", TPtr); ("n_rows", TI64); ("n_cols", TI64); ("role_id", TI32); ("out", TPtr)] TI32
    (fun b -> function [p16_data; n_rows; n_cols; role_id; out] ->
      ignore (call b TPtr "memset" [out; c32 b 0; c64 b 48]);
      let ret = vreg b TI32 in mov b ret (c32 b 0);
      let en = call b TI32 "ptlf_oracle_is_enabled_role" [role_id] in
      let ok = bin b BAnd (bin64 b B64CmpNe p16_data (c64 b 0))
                 (bin b BAnd (bin64 b B64CmpUGt n_rows (c64 b 0))
                   (bin b BAnd (bin64 b B64CmpUGt n_cols (c64 b 0)) (bin b BCmpNe en (c32 b 0)))) in
      if_then b ok (fun () ->
        let nb = bin64 b B64Shr (bin64 b B64Add n_cols (c64 b 31)) (c64 b 5) in
        let blks = call b TPtr "calloc" [bin64 b B64Mul n_rows nb; c64 b 12] in
        if_then b (bin64 b B64CmpNe blks (c64 b 0)) (fun () ->
          for_u64 b (c64 b 0) n_rows (c64 b 1) (fun r ->
            let row = ptr_idx2 b p16_data (bin64 b B64Mul r n_cols) in
            let dst_row = ptr_idx12 b blks (bin64 b B64Mul r nb) in
            for_u64 b (c64 b 0) nb (c64 b 1) (fun bi ->
              let c0 = bin64 b B64Shl bi (c64 b 5) in
              let cnt = vreg b TI64 in
              if_else b (bin64 b B64CmpULe (bin64 b B64Add c0 (c64 b 32)) n_cols)
                (fun () -> mov b cnt (c64 b 32))
                (fun () -> mov b cnt (bin64 b B64Sub n_cols c0));
              let max_r = vreg b TI32 in mov b max_r (c32 b 0);
              for_u64 b (c64 b 0) cnt (c64 b 1) (fun p ->
                let cr = call b TI32 "ptlf_ext_code_r" [ld b WU16 (ptr_idx2 b row (bin64 b B64Add c0 p)) 0] in
                if_then b (bin b BCmpGt cr max_r) (fun () -> mov b max_r cr));
              let sign_w = vreg b TI32 in mov b sign_w (c32 b 0);
              let keep_w = vreg b TI32 in mov b keep_w (c32 b 0);
              let kept_sum = vreg b TI32 in mov b kept_sum (c32 b 0);
              let kept_cnt = vreg b TI32 in mov b kept_cnt (c32 b 0);
              for_u64 b (c64 b 0) cnt (c64 b 1) (fun p ->
                let code = ld b WU16 (ptr_idx2 b row (bin64 b B64Add c0 p)) 0 in
                let kp = call b TI32 "ptlf_ext_oracle_keep_p16" [code; max_r; c32 b 256] in
                if_then b (bin b BCmpNe kp (c32 b 0)) (fun () ->
                  let bp = call b TI32 "ptlf_ext_oracle_bitpos_id" [i64_to_i32 b p] in
                  let bit = bin b BLsl (c32 b 1) bp in
                  mov b keep_w (bin b BOr keep_w bit);
                  let sg = call b TI32 "ptlf_ext_oracle_sign_p16" [code] in
                  if_then b (bin b BCmpNe sg (c32 b 0)) (fun () -> mov b sign_w (bin b BOr sign_w bit));
                  let delta = bin b BSub max_r (call b TI32 "ptlf_ext_code_r" [code]) in
                  mov b kept_sum (bin b BAdd kept_sum (call b TI32 "ptlf_ext_oracle_pack_p16_cal_elem" [delta]));
                  mov b kept_cnt (bin b BAdd kept_cnt (c32 b 1))));
              let dp = ptr_idx12 b dst_row bi in
              st b WI32 dp off_ob_sign sign_w;
              st b WI32 dp off_ob_keep keep_w;
              st b WI16 dp off_ob_scale_r max_r;
              let c255 = vreg b TI32 in mov b c255 (c32 b 0);
              if_then b (bin b BCmpGt kept_cnt (c32 b 0)) (fun () ->
                mov b c255 (call b TI32 "ptlf_ext_oracle_c255_clamp" [bin b BZDiv kept_sum kept_cnt]));
              st b WI8 dp off_ob_c255 c255;
              st b WI8 dp off_ob_pad (c32 b 0)));
          st b WI64 out off_ot_blks blks;
          st b WI64 out off_ot_row_scale_q12 (c64 b 0);
          st b WI64 out off_ot_n_rows n_rows;
          st b WI64 out off_ot_n_cols n_cols;
          st b WI64 out off_ot_nb nb;
          st b WI32 out off_ot_role_id role_id;
          mov b ret (c32 b 1)));
      term b (TRet ret) | _ -> assert false);

  (* 13. ptlf_oracle_pack_m7_i8_ex *)
  def_fn "ptlf_oracle_pack_m7_i8_ex"
    [("raw_i8", TPtr); ("w_rel", TPtr); ("row_r_bias", TPtr);
     ("n_rows", TI64); ("n_rows4", TI64); ("n_cols", TI64);
     ("role_id", TI32); ("out", TPtr)] TI32
    (fun b -> function [raw_i8; w_rel; row_r_bias; n_rows; n_rows4; n_cols; role_id; out] ->
      ignore (call b TPtr "memset" [out; c32 b 0; c64 b 48]);
      let ret = vreg b TI32 in mov b ret (c32 b 0);
      let en = call b TI32 "ptlf_oracle_is_enabled_role" [role_id] in
      let ok = bin b BAnd (bin64 b B64CmpNe raw_i8 (c64 b 0))
                 (bin b BAnd (bin64 b B64CmpNe w_rel (c64 b 0))
                   (bin b BAnd (bin64 b B64CmpUGt n_rows (c64 b 0))
                     (bin b BAnd (bin64 b B64CmpUGt n_cols (c64 b 0)) (bin b BCmpNe en (c32 b 0))))) in
      if_then b ok (fun () ->
        let nb = bin64 b B64Shr (bin64 b B64Add n_cols (c64 b 31)) (c64 b 5) in
        let blks = call b TPtr "calloc" [bin64 b B64Mul n_rows nb; c64 b 12] in
        if_then b (bin64 b B64CmpNe blks (c64 b 0)) (fun () ->
          let rsc = vreg b TPtr in mov b rsc (c64 b 0);
          if_then b (bin64 b B64CmpNe row_r_bias (c64 b 0)) (fun () ->
            mov b rsc (call b TPtr "calloc" [n_rows; c64 b 2]);
            if_then b (bin64 b B64CmpNe rsc (c64 b 0)) (fun () ->
              let max_rb = vreg b TI32 in mov b max_rb (c32 b (-1000000000));
              for_u64 b (c64 b 0) n_rows (c64 b 1) (fun r ->
                let rb = ld b WI32 (ptr_idx4 b row_r_bias r) 0 in
                if_then b (bin b BCmpGt rb max_rb) (fun () -> mov b max_rb rb));
              for_u64 b (c64 b 0) n_rows (c64 b 1) (fun r ->
                let rb = ld b WI32 (ptr_idx4 b row_r_bias r) 0 in
                st b WI16 (ptr_idx2 b rsc r) 0 (call b TI32 "ptlf_ext_oracle_row_scale_q12" [max_rb; rb]))));
          let nr4_32 = i64_to_i32 b n_rows4 in
          let nb_32 = i64_to_i32 b nb in
          for_u64 b (c64 b 0) n_rows (c64 b 1) (fun r ->
            let dst_row = ptr_idx12 b blks (bin64 b B64Mul r nb) in
            let r32 = i64_to_i32 b r in
            for_u64 b (c64 b 0) nb (c64 b 1) (fun bi ->
              let blk_idx = i32_to_i64z b (call b TI32 "ptlf_ext_repack_blk_idx" [nr4_32; nb_32; r32; i64_to_i32 b bi]) in
              let w32 = ptr_add b raw_i8 (bin64 b B64Shl blk_idx (c64 b 5)) in
              let max_abs = vreg b TI32 in mov b max_abs (c32 b 0);
              for_u64 b (c64 b 0) (c64 b 32) (c64 b 1) (fun p ->
                let wi = ld b WI8 (ptr_add b w32 p) 0 in
                let aw = vreg b TI32 in
                if_else b (bin b BCmpLt wi (c32 b 0)) (fun () -> mov b aw (unop b UNeg wi)) (fun () -> mov b aw wi);
                if_then b (bin b BCmpGt aw max_abs) (fun () -> mov b max_abs aw));
              let sign_w = vreg b TI32 in mov b sign_w (c32 b 0);
              let keep_w = vreg b TI32 in mov b keep_w (c32 b 0);
              let kept_sum = vreg b TI32 in mov b kept_sum (c32 b 0);
              let kept_cnt = vreg b TI32 in mov b kept_cnt (c32 b 0);
              for_u64 b (c64 b 0) (c64 b 32) (c64 b 1) (fun p ->
                let wi = ld b WI8 (ptr_add b w32 p) 0 in
                let kp = call b TI32 "ptlf_ext_oracle_keep_i8" [wi; max_abs] in
                if_then b (bin b BCmpNe kp (c32 b 0)) (fun () ->
                  let bp = call b TI32 "ptlf_ext_oracle_bitpos_id" [i64_to_i32 b p] in
                  let bit = bin b BLsl (c32 b 1) bp in
                  mov b keep_w (bin b BOr keep_w bit);
                  let sg = call b TI32 "ptlf_ext_oracle_sign_i8" [wi] in
                  if_then b (bin b BCmpNe sg (c32 b 0)) (fun () -> mov b sign_w (bin b BOr sign_w bit));
                  let aw = vreg b TI32 in
                  if_else b (bin b BCmpLt wi (c32 b 0)) (fun () -> mov b aw (unop b UNeg wi)) (fun () -> mov b aw wi);
                  mov b kept_sum (bin b BAdd kept_sum aw);
                  mov b kept_cnt (bin b BAdd kept_cnt (c32 b 1))));
              let dp = ptr_idx12 b dst_row bi in
              st b WI32 dp off_ob_sign sign_w;
              st b WI32 dp off_ob_keep keep_w;
              st b WI16 dp off_ob_scale_r (ld b WI16 (ptr_idx2 b w_rel blk_idx) 0);
              st b WI8 dp off_ob_c255 (call b TI32 "ptlf_ext_oracle_c255_from_kept" [kept_sum; kept_cnt]);
              st b WI8 dp off_ob_pad (c32 b 0)));
          st b WI64 out off_ot_blks blks;
          st b WI64 out off_ot_row_scale_q12 rsc;
          st b WI64 out off_ot_n_rows n_rows;
          st b WI64 out off_ot_n_cols n_cols;
          st b WI64 out off_ot_nb nb;
          st b WI32 out off_ot_role_id role_id;
          mov b ret (c32 b 1)));
      term b (TRet ret) | _ -> assert false);

  (* 14. ptlf_oracle_pack_m7_i8 *)
  def_fn "ptlf_oracle_pack_m7_i8"
    [("raw_i8", TPtr); ("w_rel", TPtr); ("n_rows", TI64); ("n_rows4", TI64);
     ("n_cols", TI64); ("role_id", TI32); ("out", TPtr)] TI32
    (fun b -> function [raw_i8; w_rel; n_rows; n_rows4; n_cols; role_id; out] ->
      term b (TRet (call b TI32 "ptlf_oracle_pack_m7_i8_ex" [raw_i8; w_rel; c64 b 0; n_rows; n_rows4; n_cols; role_id; out]))
      | _ -> assert false);

  (* 15. ptlf_oracle_surface_topk *)
  def_fn "ptlf_oracle_surface_topk"
    [("ot", TPtr); ("act_i8", TPtr); ("cache", TPtr); ("out_scores", TPtr)] TI64
    (fun b -> function [ot; act_i8; cache; out_scores] ->
      let ret = vreg b TI64 in mov b ret (c64 b 0);
      let ok = bin b BAnd (bin64 b B64CmpNe ot (c64 b 0))
                 (bin b BAnd (bin64 b B64CmpNe act_i8 (c64 b 0)) (bin64 b B64CmpNe cache (c64 b 0))) in
      if_then b ok (fun () ->
        let blks = ld b WI64 ot off_ot_blks in
        let cidx = ld b WI64 cache off_oc_cand_idx in
        let kbud = ld b WI64 cache off_oc_k_budget in
        let ok2 = bin b BAnd (bin64 b B64CmpNe blks (c64 b 0))
                    (bin b BAnd (bin64 b B64CmpNe cidx (c64 b 0)) (bin64 b B64CmpUGt kbud (c64 b 0))) in
        if_then b ok2 (fun () ->
          let kval = ld b WI64 cache off_oc_k_valid in
          let rper = ld b WI32 cache off_oc_refresh_period in
          let sidx = ld b WI32 cache off_oc_step_idx in
          let refr = call b TI32 "ptlf_ext_oracle_should_refresh" [rper; sidx] in
          st b WI32 cache off_oc_step_idx (bin b BAdd sidx (c32 b 1));
          let do_ref = bin b BOr (bin64 b B64CmpEq kval (c64 b 0)) (bin b BCmpNe refr (c32 b 0)) in
          let n_rows = ld b WI64 ot off_ot_n_rows in
          if_else b do_ref
            (fun () ->
              let k = vreg b TI64 in
              if_else b (bin64 b B64CmpULt kbud n_rows) (fun () -> mov b k kbud) (fun () -> mov b k n_rows);
              let top_vals = call b TPtr "calloc" [k; c64 b 4] in
              if_then b (bin64 b B64CmpNe top_vals (c64 b 0)) (fun () ->
                let nb = ld b WI64 ot off_ot_nb in
                let n_cols = ld b WI64 ot off_ot_n_cols in
                let count = vreg b TI64 in mov b count (c64 b 0);
                for_u64 b (c64 b 0) n_rows (c64 b 1) (fun r ->
                  let sc = call b TI32 "ptlf_oracle_phase_a_row" [ptr_idx12 b blks (bin64 b B64Mul r nb); nb; act_i8; n_cols] in
                  if_then b (bin64 b B64CmpNe out_scores (c64 b 0)) (fun () ->
                    st b WI32 (ptr_idx4 b out_scores r) 0 sc);
                  if_else b (bin64 b B64CmpULt count k)
                    (fun () ->
                      st b WI32 (ptr_idx4 b cidx count) 0 (i64_to_i32 b r);
                      st b WI32 (ptr_idx4 b top_vals count) 0 sc;
                      ignore (call b TVoid "ptlf_oracle_heap_sift_up" [top_vals; cidx; count]);
                      mov b count (bin64 b B64Add count (c64 b 1)))
                    (fun () ->
                      let rep = call b TI32 "ptlf_ext_oracle_should_replace_min" [sc; ld b WI32 top_vals 0] in
                      if_then b (bin b BCmpNe rep (c32 b 0)) (fun () ->
                        st b WI32 cidx 0 (i64_to_i32 b r);
                        st b WI32 top_vals 0 sc;
                        ignore (call b TVoid "ptlf_oracle_heap_sift_down" [top_vals; cidx; k]))));
                let fv = vreg b TI32 in mov b fv (c32 b 0);
                if_then b (bin64 b B64CmpUGt count (c64 b 0)) (fun () -> mov b fv (ld b WI32 top_vals 0));
                ignore (call b TVoid "free" [top_vals]);
                st b WI64 cache off_oc_k_valid count;
                st b WI32 cache off_oc_floor_score fv;
                mov b ret count))
            (fun () ->
              if_then b (bin64 b B64CmpNe out_scores (c64 b 0)) (fun () ->
                let fs = ld b WI32 cache off_oc_floor_score in
                for_u64 b (c64 b 0) n_rows (c64 b 1) (fun r ->
                  st b WI32 (ptr_idx4 b out_scores r) 0 fs));
              mov b ret kval)));
      term b (TRet ret) | _ -> assert false);

  (* 16. ptlf_oracle_surface_m7_range *)
  def_fn "ptlf_oracle_surface_m7_range"
    [("ot", TPtr); ("act_i8", TPtr); ("xrel", TPtr);
     ("r0", TI64); ("r1", TI64); ("out_cands", TPtr); ("k_out", TI64)] TI64
    (fun b -> function [ot; act_i8; xrel; r0; r1; out_cands; k_out] ->
      let ret = vreg b TI64 in mov b ret (c64 b 0);
      let ok = bin b BAnd (bin64 b B64CmpNe ot (c64 b 0))
                 (bin b BAnd (bin64 b B64CmpNe act_i8 (c64 b 0))
                   (bin b BAnd (bin64 b B64CmpNe xrel (c64 b 0))
                     (bin b BAnd (bin64 b B64CmpNe out_cands (c64 b 0))
                       (bin b BAnd (bin64 b B64CmpUGt k_out (c64 b 0)) (bin64 b B64CmpULt r0 r1))))) in
      if_then b ok (fun () ->
        let blks = ld b WI64 ot off_ot_blks in
        if_then b (bin64 b B64CmpNe blks (c64 b 0)) (fun () ->
          let n_range = bin64 b B64Sub r1 r0 in
          let k = vreg b TI64 in
          if_else b (bin64 b B64CmpULt k_out n_range) (fun () -> mov b k k_out) (fun () -> mov b k n_range);
          let top_vals = call b TPtr "calloc" [k; c64 b 4] in
          if_then b (bin64 b B64CmpNe top_vals (c64 b 0)) (fun () ->
            let nb = ld b WI64 ot off_ot_nb in
            let rsc = ld b WI64 ot off_ot_row_scale_q12 in
            let has_rsc = bin64 b B64CmpNe rsc (c64 b 0) in
            let count = vreg b TI64 in mov b count (c64 b 0);
            for_u64 b r0 r1 (c64 b 1) (fun r ->
              let sc = vreg b TI32 in
              mov b sc (call b TI32 "ptlf_oracle_phase_a_m7_row" [ptr_idx12 b blks (bin64 b B64Mul r nb); nb; act_i8; xrel]);
              if_then b has_rsc (fun () ->
                mov b sc (call b TI32 "ptlf_ext_oracle_phase_a_scale_score" [sc; ld b WI16 (ptr_idx2 b rsc r) 0]));
              if_else b (bin64 b B64CmpULt count k)
                (fun () ->
                  st b WI32 (ptr_idx4 b out_cands count) 0 (i64_to_i32 b r);
                  st b WI32 (ptr_idx4 b top_vals count) 0 sc;
                  ignore (call b TVoid "ptlf_oracle_heap_sift_up" [top_vals; out_cands; count]);
                  mov b count (bin64 b B64Add count (c64 b 1)))
                (fun () ->
                  let rep = call b TI32 "ptlf_ext_oracle_should_replace_min" [sc; ld b WI32 top_vals 0] in
                  if_then b (bin b BCmpNe rep (c32 b 0)) (fun () ->
                    st b WI32 out_cands 0 (i64_to_i32 b r);
                    st b WI32 top_vals 0 sc;
                    ignore (call b TVoid "ptlf_oracle_heap_sift_down" [top_vals; out_cands; k]))));
            ignore (call b TVoid "free" [top_vals]);
            mov b ret count)));
      term b (TRet ret) | _ -> assert false);

  (* 17. ptlf_oracle_dedup_tiles4 (in-place heapsort + unique) *)
  def_fn "ptlf_oracle_dedup_tiles4" [("cands", TPtr); ("count", TI64)] TI64
    (fun b -> function [cands; count] ->
      let ret = vreg b TI64 in mov b ret (c64 b 0);
      let ok = bin b BAnd (bin64 b B64CmpNe cands (c64 b 0)) (bin64 b B64CmpUGt count (c64 b 0)) in
      if_then b ok (fun () ->
        for_u64 b (c64 b 0) count (c64 b 1) (fun i ->
          let tid = call b TI32 "ptlf_ext_oracle_tile4_id" [ld b WI32 (ptr_idx4 b cands i) 0] in
          st b WI32 (ptr_idx4 b cands i) 0 (call b TI32 "ptlf_ext_oracle_tile4_base" [tid]));
        (* In-place max-heapsort on uint32 cands[0..count-1] *)
        let sift_max start_v len_v =
          let cur = vreg b TI64 in mov b cur start_v;
          let lh = lbl b and lbody = lbl b and le = lbl b in
          term b (TJmp lh);
          bind b lh;
          let left = bin64 b B64Add (bin64 b B64Shl cur (c64 b 1)) (c64 b 1) in
          term b (TBr (bin64 b B64CmpULt left len_v, lbody, le));
          bind b lbody;
          let best = vreg b TI64 in mov b best cur;
          let vbest = vreg b TI32 in mov b vbest (ld b WI32 (ptr_idx4 b cands cur) 0);
          let vl = ld b WI32 (ptr_idx4 b cands left) 0 in
          if_then b (bin b BCmpGt vl vbest) (fun () -> mov b best left; mov b vbest vl);
          let right = bin64 b B64Add left (c64 b 1) in
          if_then b (bin64 b B64CmpULt right len_v) (fun () ->
            let vr = ld b WI32 (ptr_idx4 b cands right) 0 in
            if_then b (bin b BCmpGt vr vbest) (fun () -> mov b best right; mov b vbest vr));
          let lswap = lbl b in
          term b (TBr (bin64 b B64CmpNe best cur, lswap, le));
          bind b lswap;
          let vcur = ld b WI32 (ptr_idx4 b cands cur) 0 in
          st b WI32 (ptr_idx4 b cands cur) 0 vbest;
          st b WI32 (ptr_idx4 b cands best) 0 vcur;
          mov b cur best;
          term b (TJmp lh);
          bind b le
        in
        if_then b (bin64 b B64CmpUGt count (c64 b 1)) (fun () ->
          let st_i = vreg b TI64 in mov b st_i (bin64 b B64Shr count (c64 b 1));
          let lbh = lbl b and lbb = lbl b and lbe = lbl b in
          term b (TJmp lbh);
          bind b lbh;
          term b (TBr (bin64 b B64CmpUGt st_i (c64 b 0), lbb, lbe));
          bind b lbb;
          mov b st_i (bin64 b B64Sub st_i (c64 b 1));
          sift_max st_i count;
          term b (TJmp lbh);
          bind b lbe;
          let en_i = vreg b TI64 in mov b en_i (bin64 b B64Sub count (c64 b 1));
          let leh = lbl b and leb = lbl b and lee = lbl b in
          term b (TJmp leh);
          bind b leh;
          term b (TBr (bin64 b B64CmpUGt en_i (c64 b 0), leb, lee));
          bind b leb;
          let v0 = ld b WI32 cands 0 in
          let ve = ld b WI32 (ptr_idx4 b cands en_i) 0 in
          st b WI32 cands 0 ve;
          st b WI32 (ptr_idx4 b cands en_i) 0 v0;
          sift_max (c64 b 0) en_i;
          mov b en_i (bin64 b B64Sub en_i (c64 b 1));
          term b (TJmp leh);
          bind b lee);
        let w = vreg b TI64 in mov b w (c64 b 1);
        for_u64 b (c64 b 1) count (c64 b 1) (fun i ->
          let ci = ld b WI32 (ptr_idx4 b cands i) 0 in
          let prev = ld b WI32 (ptr_idx4 b cands (bin64 b B64Sub w (c64 b 1))) 0 in
          if_then b (bin b BCmpNe ci prev) (fun () ->
            st b WI32 (ptr_idx4 b cands w) 0 ci;
            mov b w (bin64 b B64Add w (c64 b 1))));
        mov b ret w);
      term b (TRet ret) | _ -> assert false);

  (* 18. ptlf_oracle_surface_m7_slot *)
  def_fn "ptlf_oracle_surface_m7_slot"
    [("ot", TPtr); ("act_i8", TPtr); ("xrel", TPtr); ("bc", TPtr); ("slot", TI64)] TI64
    (fun b -> function [ot; act_i8; xrel; bc; slot] ->
      let ret = vreg b TI64 in mov b ret (c64 b 0);
      let ok = bin b BAnd (bin64 b B64CmpNe ot (c64 b 0))
                 (bin b BAnd (bin64 b B64CmpNe act_i8 (c64 b 0))
                   (bin b BAnd (bin64 b B64CmpNe xrel (c64 b 0)) (bin64 b B64CmpNe bc (c64 b 0)))) in
      if_then b ok (fun () ->
        let blks = ld b WI64 ot off_ot_blks in
        let cidx = ld b WI64 bc off_obc_cand_idx in
        let msl = ld b WI64 bc off_obc_max_slots in
        let ok2 = bin b BAnd (bin64 b B64CmpNe blks (c64 b 0))
                    (bin b BAnd (bin64 b B64CmpNe cidx (c64 b 0)) (bin64 b B64CmpULt slot msl)) in
        if_then b ok2 (fun () ->
          let kv_arr = ld b WI64 bc off_obc_k_valid in
          let si_arr = ld b WI64 bc off_obc_step_idx in
          let kval = ld b WI64 (ptr_add b kv_arr (bin64 b B64Shl slot (c64 b 3))) 0 in
          let sidx = ld b WI32 (ptr_idx4 b si_arr slot) 0 in
          let rper = ld b WI32 bc off_obc_refresh_period in
          let refr = call b TI32 "ptlf_ext_oracle_should_refresh" [rper; sidx] in
          st b WI32 (ptr_idx4 b si_arr slot) 0 (bin b BAdd sidx (c32 b 1));
          let do_ref = bin b BOr (bin64 b B64CmpEq kval (c64 b 0)) (bin b BCmpNe refr (c32 b 0)) in
          if_else b do_ref
            (fun () ->
              let kbud = ld b WI64 bc off_obc_k_budget in
              let n_rows = ld b WI64 ot off_ot_n_rows in
              let k = vreg b TI64 in
              if_else b (bin64 b B64CmpULt kbud n_rows) (fun () -> mov b k kbud) (fun () -> mov b k n_rows);
              let cands = ptr_idx4 b cidx (bin64 b B64Mul slot kbud) in
              let raw_cnt = call b TI64 "ptlf_oracle_surface_m7_range" [ot; act_i8; xrel; c64 b 0; n_rows; cands; k] in
              let cnt = call b TI64 "ptlf_oracle_dedup_tiles4" [cands; raw_cnt] in
              st b WI64 (ptr_add b kv_arr (bin64 b B64Shl slot (c64 b 3))) 0 cnt;
              mov b ret cnt)
            (fun () -> mov b ret kval)));
      term b (TRet ret) | _ -> assert false);
]
