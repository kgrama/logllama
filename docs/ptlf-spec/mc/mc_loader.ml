(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* mc_loader.ml -- Direct-MC MIR definitions for ptlf_loader runtime:    *)
(*   ptlf_classify_tensor_role, ptlf_nb_pow2,                            *)
(*   ptlf_pack_tensor_from_ptlf16_gamma_explicit,                        *)
(*   ptlf_pack_tensor_from_ptlf16_gamma,                                 *)
(*   ptlf_pack_tensor_from_ptlf16,                                       *)
(*   ptlf_pack_tensor_from_ptlf16_left_rot.                              *)
(* ===================================================================== *)

open Mir
open Mc_lemmas
open Mc_simd
open Mc_simd_gemm
open Mc_simd_tiles

let loader_strings : rodata_string list = [
  { rs_name = "str_norm";         rs_val = "norm" };
  { rs_name = "str_bias";         rs_val = "bias" };
  { rs_name = "str_altup";        rs_val = "altup" };
  { rs_name = "str_per_layer";    rs_val = "per_layer" };
  { rs_name = "str_ple";          rs_val = "ple" };
  { rs_name = "str_moe";          rs_val = "moe" };
  { rs_name = "str_exp";          rs_val = "exp" };
  { rs_name = "str_ffn_gate_inp"; rs_val = "ffn_gate_inp" };
  { rs_name = "str_token_embd";   rs_val = "token_embd" };
  { rs_name = "str_embd";         rs_val = "embd" };
  { rs_name = "str_output";       rs_val = "output" };
  { rs_name = "str_lm_head";      rs_val = "lm_head" };
  { rs_name = "str_lora";         rs_val = "lora" };
  { rs_name = "str_laurel";       rs_val = "laurel" };
]

let lea_str b sym =
  let r = vreg b TPtr in
  ins b (ILeaSym (r, sym));
  r

let st64 b p off v = st b WI64 p off v

(* ptlf_quant_tensor_t LP64 byte offsets (sizeof = 192) *)
let off_bpw              = 0
let off_left_rot         = 4
let off_s_T              = 8
let off_n_rows           = 16
let off_n_rows4          = 24
let off_n_cols           = 32
let off_n_blocks_per_row = 40
let off_nb_pow2          = 48
let off_row_scales       = 56
let off_row_r_bias       = 64
let off_w_rel            = 72
let off_q_u32            = 80
let off_corr_modes       = 88
let off_corr_i8          = 96
let off_corr_scales      = 104
let off_corr_k           = 112
let off_n_rows16         = 120
let off_amx_b            = 128
let off_amx_wsum128      = 136
let off_amx_wrel         = 144
let off_raw_i16          = 152
let off_raw_i8           = 160
let off_swar2_i16        = 168
let off_swar2_i32        = 176
let sizeof_quant_tensor  = 192

let ptlf_one16 = 16384
let ptlf_bias16 = 16384

let max1_u64 b x =
  let r = vreg b TI64 in
  if_else b (bin64 b B64CmpNe x (c64 b 0))
    (fun () -> mov b r x)
    (fun () -> mov b r (c64 b 1));
  r

let loader_funcs () : func list = [
  (* 1. ptlf_classify_tensor_role *)
  def_fn "ptlf_classify_tensor_role" [("name", TPtr); ("n_dims", TI32)] TI32 (fun b -> function [name; n_dims] ->
    let mask = vreg b TI32 in mov b mask (c32 b 0);
    let check_sub sym bit =
      let p = call b TPtr "strstr" [name; lea_str b sym] in
      if_then b (bin64 b B64CmpNe p (c64 b 0)) (fun () -> mov b mask (bin b BOr mask (c32 b bit)))
    in
    if_then b (bin64 b B64CmpNe name (c64 b 0)) (fun () ->
      check_sub "str_norm" 1;
      check_sub "str_bias" 1;
      check_sub "str_altup" 2;
      check_sub "str_per_layer" 2;
      check_sub "str_ple" 2;
      check_sub "str_moe" 4;
      check_sub "str_exp" 4;
      check_sub "str_ffn_gate_inp" 4;
      check_sub "str_token_embd" 8;
      check_sub "str_embd" 8;
      let cmp_out = call b TI32 "strncmp" [name; lea_str b "str_output"; c64 b 6] in
      if_then b (bin b BCmpEq cmp_out (c32 b 0)) (fun () -> mov b mask (bin b BOr mask (c32 b 16)));
      check_sub "str_lm_head" 16;
      check_sub "str_lora" 32;
      check_sub "str_laurel" 32);
    let res = call b TI32 "ptlf_ext_loader_classify_role" [n_dims; mask] in
    term b (TRet res) | _ -> assert false);

  (* 2. ptlf_nb_pow2 *)
  def_fn "ptlf_nb_pow2" [("nb", TI64); ("out_k", TPtr)] TI64 (fun b -> function [nb; out_k] ->
    let m = vreg b TI64 in mov b m (c64 b 1);
    let k = vreg b TI32 in mov b k (c32 b 0);
    let lh = lbl b and lb = lbl b and le = lbl b in
    term b (TJmp lh);
    bind b lh;
    term b (TBr (bin64 b B64CmpULt m nb, lb, le));
    bind b lb;
    mov b m (bin64 b B64Shl m (c64 b 1));
    mov b k (bin b BAdd k (c32 b 1));
    term b (TJmp lh);
    bind b le;
    if_then b (bin64 b B64CmpNe out_k (c64 b 0)) (fun () ->
      st b WI32 out_k 0 k);
    term b (TRet m) | _ -> assert false);

  (* 3. ptlf_pack_tensor_from_ptlf16_gamma_explicit *)
  def_fn "ptlf_pack_tensor_from_ptlf16_gamma_explicit"
    [("B", TI32); ("enable_corr", TI32); ("data", TPtr); ("gamma", TPtr);
     ("n_rows", TI64); ("n_cols", TI64); ("out", TPtr)] TVoid
    (fun b -> function [bb; enable_corr; data; gamma; n_rows; n_cols; out] ->
      let nb = bin64 b B64Shr (bin64 b B64Add n_cols (c64 b 31)) (c64 b 5) in
      let n_rows4 = bin64 b B64Shl (bin64 b B64Shr (bin64 b B64Add n_rows (c64 b 3)) (c64 b 2)) (c64 b 2) in
      let k_pow2_slot = alloca b 4 in
      st b WI32 k_pow2_slot 0 (c32 b 0);
      let nb_pow2 = call b TI64 "ptlf_nb_pow2" [nb; k_pow2_slot] in
      let k_pow2 = ld b WI32 k_pow2_slot 0 in

      ignore (call b TPtr "memset" [out; c32 b 0; c64 b sizeof_quant_tensor]);
      st b WI32 out off_bpw bb;
      st b WI32 out off_left_rot (c32 b 0);
      st64 b out off_n_rows n_rows;
      st64 b out off_n_rows4 n_rows4;
      st64 b out off_n_cols n_cols;
      st64 b out off_n_blocks_per_row nb;
      st64 b out off_nb_pow2 nb_pow2;

      let max_d = call b TI32 "ptlf_p16_max_r_vec_simd" [data; bin64 b B64Mul n_rows n_cols] in
      let max_g = vreg b TI32 in mov b max_g (c32 b ptlf_one16);
      if_then b (bin64 b B64CmpNe gamma (c64 b 0)) (fun () ->
        mov b max_g (call b TI32 "ptlf_p16_max_r_vec_simd" [gamma; n_cols]));
      let s_T = call b TI32 "p16_add" [call b TI32 "p16_mul" [max_d; max_g]; c32 b ptlf_one16] in
      st b WI16 out off_s_T s_T;

      let b_poly = vreg b TI32 in mov b b_poly bb;
      if_then b (bin b BCmpLe bb (c32 b 2)) (fun () -> mov b b_poly (c32 b 3));
      let wpb = i32_to_i64z b (call b TI32 "ptlf_ext_m_poly_words_per_blk" [b_poly]) in
      let ec_bool = bin b BCmpNe enable_corr (c32 b 0) in
      let corr_k = call b TI32 "ptlf_ext_select_corr_k" [ec_bool; bb] in
      let total_blks = vreg b TI64 in mov b total_blks (c64 b 1);
      if_then b (bin b BAnd (bin64 b B64CmpNe n_rows4 (c64 b 0)) (bin64 b B64CmpNe nb (c64 b 0))) (fun () ->
        mov b total_blks (bin64 b B64Mul n_rows4 nb));

      let has_amx_or_vnni = call b TI32 "ptlf_mc_has_amx_or_vnni" [] in
      let pack_mode = call b TI32 "ptlf_ext_loader_pack_mode"
        [bb; corr_k; has_amx_or_vnni; i64_to_i32 b n_rows; i64_to_i32 b nb] in
      let use_amx_m7  = bin b BCmpEq pack_mode (c32 b 3) in
      let direct_m9   = bin b BCmpEq pack_mode (c32 b 1) in
      let direct_m7   = bin b BOr (bin b BCmpEq pack_mode (c32 b 2)) use_amx_m7 in
      let direct_fast = bin b BOr direct_m9 direct_m7 in

      let nr4_al = max1_u64 b n_rows4 in
      let row_scales = call b TPtr "calloc" [nr4_al; c64 b 2] in
      let row_r_bias = call b TPtr "calloc" [nr4_al; c64 b 4] in
      let w_rel      = call b TPtr "calloc" [total_blks; c64 b 2] in
      st64 b out off_row_scales row_scales;
      st64 b out off_row_r_bias row_r_bias;
      st64 b out off_w_rel w_rel;

      let q_u32 = vreg b TPtr in mov b q_u32 (c64 b 0);
      if_then b (bin b BCmpEq direct_fast (c32 b 0)) (fun () ->
        mov b q_u32 (call b TPtr "calloc" [bin64 b B64Mul total_blks wpb; c64 b 4]));
      st64 b out off_q_u32 q_u32;

      let n_tiles4 = bin64 b B64Shr n_rows4 (c64 b 2) in
      let raw_i16 = vreg b TPtr in mov b raw_i16 (c64 b 0);
      let raw_i8  = vreg b TPtr in mov b raw_i8 (c64 b 0);
      if_else b direct_m9
        (fun () ->
          mov b raw_i16 (call b TPtr "calloc" [bin64 b B64Mul (bin64 b B64Mul n_tiles4 nb) (c64 b 128); c64 b 2]);
          st64 b out off_raw_i16 raw_i16)
        (fun () ->
          if_then b direct_m7 (fun () ->
            mov b raw_i8 (call b TPtr "calloc" [bin64 b B64Mul (bin64 b B64Mul n_tiles4 nb) (c64 b 128); c64 b 1]);
            st64 b out off_raw_i8 raw_i8));

      st b WI32 out off_corr_k corr_k;
      let corr_modes  = vreg b TPtr in mov b corr_modes (c64 b 0);
      let corr_i8     = vreg b TPtr in mov b corr_i8 (c64 b 0);
      let corr_scales = vreg b TPtr in mov b corr_scales (c64 b 0);
      let do_corr = bin b BAnd (bin b BCmpGt corr_k (c32 b 0))
                      (bin b BAnd (bin64 b B64CmpNe n_rows (c64 b 0)) (bin64 b B64CmpNe nb (c64 b 0))) in
      let corr_k64 = i32_to_i64z b corr_k in
      if_then b do_corr (fun () ->
        let nr_ck = bin64 b B64Mul n_rows corr_k64 in
        mov b corr_modes  (call b TPtr "calloc" [nr_ck; c64 b 2]);
        mov b corr_i8     (call b TPtr "calloc" [bin64 b B64Shl nr_ck (c64 b 5); c64 b 1]);
        mov b corr_scales (call b TPtr "calloc" [nr_ck; c64 b 2]));
      st64 b out off_corr_modes corr_modes;
      st64 b out off_corr_i8 corr_i8;
      st64 b out off_corr_scales corr_scales;

      let had_r_off = call b TI32 "ptlf_ext_m_q8_had_r_off" [bb] in
      let inv_sq = vreg b TI32 in mov b inv_sq (c32 b ptlf_one16);
      if_then b (bin64 b B64CmpUGt nb_pow2 (c64 b 1)) (fun () ->
        mov b inv_sq (call b TI32 "p16_rsqrt" [call b TI32 "p16_of_pos_int" [i64_to_i32 b nb_pow2]]));

      let nc_al = max1_u64 b n_cols in
      let nb_al = max1_u64 b nb in
      let r1     = call b TPtr "calloc" [nc_al; c64 b 2] in
      let r2     = call b TPtr "calloc" [nc_al; c64 b 2] in
      let row_sc = call b TPtr "calloc" [nb_al; c64 b 2] in
      let res_all = vreg b TPtr in mov b res_all (c64 b 0);
      let hbuf    = vreg b TPtr in mov b hbuf (c64 b 0);
      let mode_e  = vreg b TPtr in mov b mode_e (c64 b 0);
      if_then b (bin b BCmpGt corr_k (c32 b 0)) (fun () ->
        mov b res_all (call b TPtr "calloc" [bin64 b B64Shl nb_al (c64 b 5); c64 b 2]);
        mov b hbuf    (call b TPtr "calloc" [bin64 b B64Shl nb_pow2 (c64 b 5); c64 b 4]);
        mov b mode_e  (call b TPtr "calloc" [nb_pow2; c64 b 4]));

      let sc_slot = alloca b 4 in
      let tmp16 = alloca b 64 in

      for_u64 b (c64 b 0) n_rows (c64 b 1) (fun r ->
        let row_in = ptr_idx2 b data (bin64 b B64Mul r n_cols) in
        if_else b (bin64 b B64CmpNe gamma (c64 b 0))
          (fun () ->
            callv b "ptlf_p16_mul_vec" [r1; row_in; gamma; n_cols];
            callv b "ptlf_p16_div_scalar_vec" [r1; r1; s_T; n_cols])
          (fun () ->
            callv b "ptlf_p16_div_scalar_vec" [r1; row_in; s_T; n_cols]);
        let s_r = call b TI32 "p16_add" [call b TI32 "ptlf_p16_max_r_vec_simd" [r1; n_cols]; c32 b ptlf_one16] in
        st b WI16 (ptr_idx2 b row_scales r) 0 s_r;
        callv b "ptlf_p16_div_scalar_vec" [r2; r1; s_r; n_cols];

        for_u64 b (c64 b 0) nb (c64 b 1) (fun bi ->
          let off = bin64 b B64Shl bi (c64 b 5) in
          let rem = bin64 b B64Sub n_cols off in
          let len = min_u64 b rem (c64 b 32) in
          let blk_idx = i32_to_i64z b (call b TI32 "ptlf_ext_repack_blk_idx"
            [i64_to_i32 b n_rows4; i64_to_i32 b nb; i64_to_i32 b r; i64_to_i32 b bi]) in
          st b WI16 sc_slot 0 (c32 b 0);
          let r2_p = ptr_idx2 b r2 off in
          if_else b direct_m9
            (fun () ->
              callv b "ptlf_rot32_to_m9_act_simd"
                [c64 b 0; ptr_idx2 b raw_i16 (bin64 b B64Shl blk_idx (c64 b 5)); sc_slot; r2_p; len])
            (fun () ->
              if_else b direct_m7
                (fun () ->
                  callv b "ptlf_rot32_to_m9_act_simd" [c64 b 0; tmp16; sc_slot; r2_p; len];
                  callv b "ptlf_m9_to_i8_block_simd"
                    [ptr_add b raw_i8 (bin64 b B64Shl blk_idx (c64 b 5)); tmp16])
                (fun () ->
                  let res_p = vreg b TPtr in mov b res_p (c64 b 0);
                  if_then b (bin64 b B64CmpNe res_all (c64 b 0)) (fun () ->
                    mov b res_p (ptr_idx2 b res_all off));
                  callv b "ptlf_rot32_to_m_exact"
                    [ptr_idx4 b q_u32 (bin64 b B64Mul blk_idx wpb); sc_slot; res_p; r2_p; len; bb]));
          st b WI16 (ptr_idx2 b row_sc bi) 0 (ld b WU16 sc_slot 0));

        let rw_max = call b TI32 "ptlf_p16_max_r_vec_simd" [row_sc; nb] in
        let sr_r = call b TI32 "p16_code_r" [s_r] in
        if_else b (bin b BOr (bin b BCmpEq rw_max (c32 b 0)) (bin b BCmpEq sr_r (c32 b 0)))
          (fun () ->
            st b WI16 (ptr_idx2 b row_scales r) 0 (c32 b 0);
            st b WI32 (ptr_idx4 b row_r_bias r) 0 (c32 b (-1000000001));
            for_u64 b (c64 b 0) nb (c64 b 1) (fun bi ->
              let blk_idx = i32_to_i64z b (call b TI32 "ptlf_ext_repack_blk_idx"
                [i64_to_i32 b n_rows4; i64_to_i32 b nb; i64_to_i32 b r; i64_to_i32 b bi]) in
              st b WI16 (ptr_idx2 b w_rel blk_idx) 0 (c32 b 0)))
          (fun () ->
            let qw_max_u = bin b BU32Shr rw_max (c32 b 8) in
            let qw_max   = bin b BSub qw_max_u (c32 b 64) in
            let rbias = bin b BAdd (bin b BAdd (bin b BSub sr_r (c32 b ptlf_bias16)) (bin b BLsl qw_max (c32 b 8))) had_r_off in
            st b WI32 (ptr_idx4 b row_r_bias r) 0 rbias;
            for_u64 b (c64 b 0) nb (c64 b 1) (fun bi ->
              let blk_idx = i32_to_i64z b (call b TI32 "ptlf_ext_repack_blk_idx"
                [i64_to_i32 b n_rows4; i64_to_i32 b nb; i64_to_i32 b r; i64_to_i32 b bi]) in
              let sc_b = ld b WU16 (ptr_idx2 b row_sc bi) 0 in
              let rel = call b TI32 "ptlf_ext_m_rel_scale_q12_exact" [qw_max_u; sc_b] in
              st b WI16 (ptr_idx2 b w_rel blk_idx) 0 rel));

        if_then b (bin b BAnd (bin64 b B64CmpNe corr_i8 (c64 b 0)) (bin64 b B64CmpUGt nb (c64 b 0))) (fun () ->
          let nb32 = bin64 b B64Shl nb (c64 b 5) in
          let r_max_res = call b TI32 "ptlf_p16_max_r_vec_simd" [res_all; nb32] in
          if_then b (bin b BCmpGt r_max_res (c32 b 0)) (fun () ->
            let q_max_u = bin b BU32Shr r_max_res (c32 b 8) in
            let q_max   = bin b BSub q_max_u (c32 b 64) in
            let pre_sh  = call b TI32 "ptlf_ext_loader_corr_pre_sh" [i64_to_i32 b nb_pow2] in
            let pre_sc = vreg b TI32 in mov b pre_sc (c32 b ptlf_one16);
            if_then b (bin b BCmpGt pre_sh (c32 b 0)) (fun () ->
              mov b pre_sc (call b TI32 "p16_of_pos_int" [bin b BLsl (c32 b 1) pre_sh]));
            callv b "ptlf_decode_rot_fx_exact_vec_simd" [hbuf; res_all; nb32; q_max_u; pre_sh];
            if_then b (bin64 b B64CmpULt nb nb_pow2) (fun () ->
              let zlen = bin64 b B64Shl (bin64 b B64Sub nb_pow2 nb) (c64 b 7) in
              ignore (call b TPtr "memset" [ptr_idx4 b hbuf nb32; c32 b 0; zlen]));
            if_then b (bin b BCmpGt k_pow2 (c32 b 0)) (fun () ->
              let step = vreg b TI64 in mov b step (c64 b 1);
              let lh = lbl b and lb = lbl b and le = lbl b in
              term b (TJmp lh);
              bind b lh;
              term b (TBr (bin64 b B64CmpULt step nb_pow2, lb, le));
              bind b lb;
              let step2 = bin64 b B64Shl step (c64 b 1) in
              for_u64 b (c64 b 0) nb_pow2 step2 (fun base ->
                for_u64 b (c64 b 0) step (c64 b 1) (fun j ->
                  let ia = bin64 b B64Add base j in
                  let ib = bin64 b B64Add ia step in
                  let ra = ptr_add b hbuf (bin64 b B64Shl ia (c64 b 7)) in
                  let rb = ptr_add b hbuf (bin64 b B64Shl ib (c64 b 7)) in
                  let va = load_b32_i32 b ra in
                  let vb = load_b32_i32 b rb in
                  store_b32_i32 b ra (call b (TStruct "b32_i32_t") "ptlf_ext_isa_add_i32_b32" [va; vb]);
                  store_b32_i32 b rb (call b (TStruct "b32_i32_t") "ptlf_ext_isa_sub_i32_b32" [va; vb])));
              mov b step step2;
              term b (TJmp lh);
              bind b le);
            let global_max = vreg b TI32 in mov b global_max (c32 b 0);
            for_u64 b (c64 b 0) nb_pow2 (c64 b 1) (fun m ->
              let a = call b TI32 "ptlf_ext_isa_max_abs_b32" [load_b32_i32 b (ptr_add b hbuf (bin64 b B64Shl m (c64 b 7)))] in
              if_then b (bin b BCmpGt a global_max) (fun () -> mov b global_max a));
            let sh_e = vreg b TI32 in mov b sh_e (c32 b 0);
            let gm = vreg b TI32 in mov b gm global_max;
            let lgh = lbl b and lgb = lbl b and lge = lbl b in
            term b (TJmp lgh);
            bind b lgh;
            term b (TBr (bin b BCmpGt gm (c32 b 4096), lgb, lge));
            bind b lgb;
            mov b gm (bin b BAsr gm (c32 b 1));
            mov b sh_e (bin b BAdd sh_e (c32 b 1));
            term b (TJmp lgh);
            bind b lge;
            for_u64 b (c64 b 0) nb_pow2 (c64 b 1) (fun m ->
              let hm = ptr_add b hbuf (bin64 b B64Shl m (c64 b 7)) in
              let e_sum = vreg b TI32 in mov b e_sum (c32 b 0);
              for_u64 b (c64 b 0) (c64 b 32) (c64 b 1) (fun i ->
                let vs = bin b BAsr (ld b WI32 (ptr_idx4 b hm i) 0) sh_e in
                mov b e_sum (bin b BAdd e_sum (bin b BMul vs vs)));
              st b WI32 (ptr_idx4 b mode_e m) 0 e_sum);
            let n_pick = i64_to_i32 b (min_u64 b corr_k64 nb_pow2) in
            for_i32 b (c32 b 0) n_pick (c32 b 1) (fun cj ->
              let best_m = vreg b TI64 in mov b best_m (c64 b 0);
              let best_e = vreg b TI32 in mov b best_e (c32 b (-1));
              for_u64 b (c64 b 0) nb_pow2 (c64 b 1) (fun m ->
                let em = ld b WI32 (ptr_idx4 b mode_e m) 0 in
                if_then b (bin b BCmpGt em best_e) (fun () ->
                  mov b best_e em; mov b best_m m));
              st b WI32 (ptr_idx4 b mode_e best_m) 0 (c32 b (-1));
              let slot = bin64 b B64Add (bin64 b B64Mul r corr_k64) (i32_to_i64z b cj) in
              st b WI16 (ptr_idx2 b corr_modes slot) 0 (i64_to_i32 b best_m);
              let hm = ptr_add b hbuf (bin64 b B64Shl best_m (c64 b 7)) in
              let max_abs = call b TI32 "ptlf_ext_isa_max_abs_b32" [load_b32_i32 b hm] in
              if_else b (bin b BCmpEq max_abs (c32 b 0))
                (fun () -> st b WI16 (ptr_idx2 b corr_scales slot) 0 (c32 b 0))
                (fun () ->
                  let csc = vreg b TI32 in
                  mov b csc (call b TI32 "p16_encode_mant"
                    [c32 b 0; q_max; call b TI32 "ptlf_ext_m_mul_32_div_49" [max_abs]]);
                  if_then b (bin b BCmpGt pre_sh (c32 b 0)) (fun () ->
                    mov b csc (call b TI32 "p16_mul" [csc; pre_sc]));
                  if_then b (bin b BCmpGt k_pow2 (c32 b 0)) (fun () ->
                    mov b csc (call b TI32 "p16_mul" [csc; inv_sq]));
                  st b WI16 (ptr_idx2 b corr_scales slot) 0 csc;
                  callv b "ptlf_quant32_exact_m7_i8_simd"
                    [ptr_add b corr_i8 (bin64 b B64Shl slot (c64 b 5)); hm; max_abs])))));

      callv b "free" [mode_e];
      callv b "free" [hbuf];
      callv b "free" [res_all];
      callv b "free" [row_sc];
      callv b "free" [r1];
      callv b "free" [r2];

      let packed_ok = vreg b TI32 in
      if_else b direct_fast (fun () -> mov b packed_ok (c32 b 1)) (fun () -> mov b packed_ok (c32 b 0));
      let has_work = bin b BAnd (bin64 b B64CmpUGt n_rows4 (c64 b 0)) (bin64 b B64CmpUGt nb (c64 b 0)) in

      (* Direct m7 -> AMX/VNNI 16x32 panel packing straight from raw_i8 (zero q_u32 round-trip) *)
      if_then b (bin b BAnd use_amx_m7 (bin b BAnd has_work (bin64 b B64CmpNe raw_i8 (c64 b 0)))) (fun () ->
        let n_panels16 = bin64 b B64Shr n_rows (c64 b 4) in
        st64 b out off_n_rows16 (bin64 b B64Shl n_panels16 (c64 b 4));
        let ab = call b TPtr "malloc" [bin64 b B64Shl (bin64 b B64Mul n_panels16 nb) (c64 b 9)] in
        let aw = call b TPtr "malloc" [bin64 b B64Shl (bin64 b B64Mul n_panels16 nb) (c64 b 6)] in
        let ar = call b TPtr "malloc" [bin64 b B64Shl (bin64 b B64Mul n_panels16 nb) (c64 b 5)] in
        st64 b out off_amx_b ab;
        st64 b out off_amx_wsum128 aw;
        st64 b out off_amx_wrel ar;
        let ok3 = bin b BAnd (bin64 b B64CmpNe ab (c64 b 0))
                    (bin b BAnd (bin64 b B64CmpNe aw (c64 b 0)) (bin64 b B64CmpNe ar (c64 b 0))) in
        if_else b ok3
          (fun () ->
            let nb128 = bin64 b B64Shl nb (c64 b 7) in
            for_u64 b (c64 b 0) n_panels16 (c64 b 1) (fun p ->
              let r = bin64 b B64Shl p (c64 b 4) in
              let p_raw = ptr_add b raw_i8 (bin64 b B64Shl (bin64 b B64Mul p nb) (c64 b 9)) in
              let b_dst  = ptr_add b ab (bin64 b B64Shl (bin64 b B64Mul p nb) (c64 b 9)) in
              let ws_dst = ptr_add b aw (bin64 b B64Shl (bin64 b B64Mul p nb) (c64 b 6)) in
              let wr_dst = ptr_add b ar (bin64 b B64Shl (bin64 b B64Mul p nb) (c64 b 5)) in
              for_u64 b (c64 b 0) nb (c64 b 1) (fun bi ->
                let b128 = bin64 b B64Shl bi (c64 b 7) in
                callv b "ptlf_isa_amx_pack_b16_k32"
                  [ptr_add b b_dst  (bin64 b B64Shl bi (c64 b 9));
                   ptr_add b ws_dst (bin64 b B64Shl bi (c64 b 6));
                   ptr_add b p_raw b128;
                   ptr_add b p_raw (bin64 b B64Add nb128 b128);
                   ptr_add b p_raw (bin64 b B64Add (bin64 b B64Shl nb128 (c64 b 1)) b128);
                   ptr_add b p_raw (bin64 b B64Add (bin64 b B64Mul nb128 (c64 b 3)) b128)];
                for tg = 0 to 3 do
                  let rr = bin64 b B64Add r (c64 b (tg * 4)) in
                  ignore (call b TPtr "memcpy"
                    [ptr_add b wr_dst (bin64 b B64Add (bin64 b B64Shl bi (c64 b 5)) (c64 b (tg * 8)));
                     ptr_idx2 b w_rel (bin64 b B64Add (bin64 b B64Mul rr nb) (bin64 b B64Shl bi (c64 b 2)));
                     c64 b 8])
                done)))
          (fun () ->
            callv b "free" [ab]; st64 b out off_amx_b (c64 b 0);
            callv b "free" [aw]; st64 b out off_amx_wsum128 (c64 b 0);
            callv b "free" [ar]; st64 b out off_amx_wrel (c64 b 0);
            st64 b out off_n_rows16 (c64 b 0)));

      if_then b (bin b BAnd (bin b BCmpEq direct_fast (c32 b 0)) has_work) (fun () ->
        if_else b (bin b BCmpLe bb (c32 b 3))
          (fun () ->
            let g_swar = call b TI32 "ptlf_ext_loader_swar2_guard" [bb] in
            let sw = call b TPtr "malloc" [bin64 b B64Shl (bin64 b B64Mul n_tiles4 nb) (c64 b 7)] in
            st64 b out off_swar2_i16 sw;
            if_then b (bin64 b B64CmpNe sw (c64 b 0)) (fun () ->
              let w_tile = call b TPtr "malloc" [bin64 b B64Shl nb (c64 b 7)] in
              if_then b (bin64 b B64CmpNe w_tile (c64 b 0)) (fun () ->
                for_u64 b (c64 b 0) n_tiles4 (c64 b 1) (fun tg ->
                  let r = bin64 b B64Shl tg (c64 b 2) in
                  callv b "ptlf_unpack_tile4_poly_i8"
                    [w_tile; ptr_idx4 b q_u32 (bin64 b B64Mul (bin64 b B64Mul r nb) wpb); nb; b_poly];
                  for ri = 0 to 3 do
                    if_then b (bin64 b B64CmpUGe (bin64 b B64Add r (c64 b ri)) n_rows) (fun () ->
                      for_u64 b (c64 b 0) nb (c64 b 1) (fun bi ->
                        ignore (call b TPtr "memset"
                          [ptr_add b w_tile (bin64 b B64Add (bin64 b B64Shl bi (c64 b 7)) (c64 b (ri * 32)));
                           c32 b 0; c64 b 32])))
                  done;
                  callv b "ptlf_isa_swar2_pack_tile4_i16"
                    [ptr_add b sw (bin64 b B64Shl (bin64 b B64Mul tg nb) (c64 b 7)); w_tile; nb; g_swar]);
                callv b "free" [w_tile]);
              mov b packed_ok (c32 b 1)))
          (fun () ->
            if_else b (bin b BCmpEq bb (c32 b 5))
              (fun () ->
                let sw = call b TPtr "malloc" [bin64 b B64Shl (bin64 b B64Mul n_tiles4 nb) (c64 b 8)] in
                st64 b out off_swar2_i32 sw;
                if_then b (bin64 b B64CmpNe sw (c64 b 0)) (fun () ->
                  let w_tile = call b TPtr "malloc" [bin64 b B64Shl nb (c64 b 7)] in
                  if_then b (bin64 b B64CmpNe w_tile (c64 b 0)) (fun () ->
                    for_u64 b (c64 b 0) n_tiles4 (c64 b 1) (fun tg ->
                      let r = bin64 b B64Shl tg (c64 b 2) in
                      callv b "ptlf_unpack_tile4_poly_i8"
                        [w_tile; ptr_idx4 b q_u32 (bin64 b B64Mul (bin64 b B64Mul r nb) wpb); nb; b_poly];
                      for ri = 0 to 3 do
                        if_then b (bin64 b B64CmpUGe (bin64 b B64Add r (c64 b ri)) n_rows) (fun () ->
                          for_u64 b (c64 b 0) nb (c64 b 1) (fun bi ->
                            ignore (call b TPtr "memset"
                              [ptr_add b w_tile (bin64 b B64Add (bin64 b B64Shl bi (c64 b 7)) (c64 b (ri * 32)));
                               c32 b 0; c64 b 32])))
                      done;
                      callv b "ptlf_isa_swar2_pack_tile4_i32"
                        [ptr_add b sw (bin64 b B64Shl (bin64 b B64Mul tg nb) (c64 b 8)); w_tile; nb]);
                    callv b "free" [w_tile]);
                  mov b packed_ok (c32 b 1)))
              (fun () ->
                if_else b (bin b BCmpEq bb (c32 b 7))
                  (fun () ->
                    if_then b use_amx_m7 (fun () ->
                      let n_panels16 = bin64 b B64Shr n_rows (c64 b 4) in
                      st64 b out off_n_rows16 (bin64 b B64Shl n_panels16 (c64 b 4));
                      let ab = call b TPtr "malloc" [bin64 b B64Shl (bin64 b B64Mul n_panels16 nb) (c64 b 9)] in
                      let aw = call b TPtr "malloc" [bin64 b B64Shl (bin64 b B64Mul n_panels16 nb) (c64 b 6)] in
                      let ar = call b TPtr "malloc" [bin64 b B64Shl (bin64 b B64Mul n_panels16 nb) (c64 b 5)] in
                      st64 b out off_amx_b ab;
                      st64 b out off_amx_wsum128 aw;
                      st64 b out off_amx_wrel ar;
                      let ok3 = bin b BAnd (bin64 b B64CmpNe ab (c64 b 0))
                                  (bin b BAnd (bin64 b B64CmpNe aw (c64 b 0)) (bin64 b B64CmpNe ar (c64 b 0))) in
                      if_else b ok3
                        (fun () ->
                          let w_tiles = call b TPtr "malloc" [bin64 b B64Shl nb (c64 b 9)] in
                          if_then b (bin64 b B64CmpNe w_tiles (c64 b 0)) (fun () ->
                            for_u64 b (c64 b 0) n_panels16 (c64 b 1) (fun p ->
                              let r = bin64 b B64Shl p (c64 b 4) in
                              for tg = 0 to 3 do
                                let rr = bin64 b B64Add r (c64 b (tg * 4)) in
                                callv b "ptlf_unpack_tile4_poly_i8"
                                  [ptr_add b w_tiles (bin64 b B64Mul (c64 b tg) (bin64 b B64Shl nb (c64 b 7)));
                                   ptr_idx4 b q_u32 (bin64 b B64Mul (bin64 b B64Mul rr nb) wpb); nb; b_poly]
                              done;
                              let b_dst  = ptr_add b ab (bin64 b B64Shl (bin64 b B64Mul p nb) (c64 b 9)) in
                              let ws_dst = ptr_add b aw (bin64 b B64Shl (bin64 b B64Mul p nb) (c64 b 6)) in
                              let wr_dst = ptr_add b ar (bin64 b B64Shl (bin64 b B64Mul p nb) (c64 b 5)) in
                              let nb128 = bin64 b B64Shl nb (c64 b 7) in
                              for_u64 b (c64 b 0) nb (c64 b 1) (fun bi ->
                                let b128 = bin64 b B64Shl bi (c64 b 7) in
                                callv b "ptlf_isa_amx_pack_b16_k32"
                                  [ptr_add b b_dst  (bin64 b B64Shl bi (c64 b 9));
                                   ptr_add b ws_dst (bin64 b B64Shl bi (c64 b 6));
                                   ptr_add b w_tiles b128;
                                   ptr_add b w_tiles (bin64 b B64Add nb128 b128);
                                   ptr_add b w_tiles (bin64 b B64Add (bin64 b B64Shl nb128 (c64 b 1)) b128);
                                   ptr_add b w_tiles (bin64 b B64Add (bin64 b B64Mul nb128 (c64 b 3)) b128)];
                                for tg = 0 to 3 do
                                  let rr = bin64 b B64Add r (c64 b (tg * 4)) in
                                  ignore (call b TPtr "memcpy"
                                    [ptr_add b wr_dst (bin64 b B64Add (bin64 b B64Shl bi (c64 b 5)) (c64 b (tg * 8)));
                                     ptr_idx2 b w_rel (bin64 b B64Add (bin64 b B64Mul rr nb) (bin64 b B64Shl bi (c64 b 2)));
                                     c64 b 8])
                                done));
                            callv b "free" [w_tiles]);
                          mov b packed_ok (c32 b 1))
                        (fun () ->
                          callv b "free" [ab]; st64 b out off_amx_b (c64 b 0);
                          callv b "free" [aw]; st64 b out off_amx_wsum128 (c64 b 0);
                          callv b "free" [ar]; st64 b out off_amx_wrel (c64 b 0);
                          st64 b out off_n_rows16 (c64 b 0)));
                    if_then b (bin b BCmpEq packed_ok (c32 b 0)) (fun () ->
                      let ri8 = call b TPtr "malloc" [bin64 b B64Shl (bin64 b B64Mul n_tiles4 nb) (c64 b 7)] in
                      st64 b out off_raw_i8 ri8;
                      if_then b (bin64 b B64CmpNe ri8 (c64 b 0)) (fun () ->
                        for_u64 b (c64 b 0) n_tiles4 (c64 b 1) (fun tg ->
                          let r = bin64 b B64Shl tg (c64 b 2) in
                          let dst = ptr_add b ri8 (bin64 b B64Shl (bin64 b B64Mul tg nb) (c64 b 7)) in
                          callv b "ptlf_unpack_tile4_poly_i8"
                            [dst; ptr_idx4 b q_u32 (bin64 b B64Mul (bin64 b B64Mul r nb) wpb); nb; b_poly];
                          for ri = 0 to 3 do
                            if_then b (bin64 b B64CmpUGe (bin64 b B64Add r (c64 b ri)) n_rows) (fun () ->
                              for_u64 b (c64 b 0) nb (c64 b 1) (fun bi ->
                                ignore (call b TPtr "memset"
                                  [ptr_add b dst (bin64 b B64Add (bin64 b B64Shl bi (c64 b 7)) (c64 b (ri * 32)));
                                   c32 b 0; c64 b 32])))
                          done);
                        mov b packed_ok (c32 b 1))))
                  (fun () ->
                    if_then b (bin b BCmpGe bb (c32 b 9)) (fun () ->
                      let ri16 = call b TPtr "malloc" [bin64 b B64Shl (bin64 b B64Mul n_tiles4 nb) (c64 b 8)] in
                      st64 b out off_raw_i16 ri16;
                      if_then b (bin64 b B64CmpNe ri16 (c64 b 0)) (fun () ->
                        for_u64 b (c64 b 0) n_tiles4 (c64 b 1) (fun tg ->
                          let r = bin64 b B64Shl tg (c64 b 2) in
                          let dst = ptr_add b ri16 (bin64 b B64Shl (bin64 b B64Mul tg nb) (c64 b 8)) in
                          callv b "ptlf_unpack_tile4_poly_m9_i16"
                            [dst; ptr_idx4 b q_u32 (bin64 b B64Mul (bin64 b B64Mul r nb) wpb); nb];
                          for ri = 0 to 3 do
                            if_then b (bin64 b B64CmpUGe (bin64 b B64Add r (c64 b ri)) n_rows) (fun () ->
                              for_u64 b (c64 b 0) nb (c64 b 1) (fun bi ->
                                ignore (call b TPtr "memset"
                                  [ptr_add b dst (bin64 b B64Add (bin64 b B64Shl bi (c64 b 8)) (c64 b (ri * 64)));
                                   c32 b 0; c64 b 64])))
                          done);
                        mov b packed_ok (c32 b 1)))))));

      if_then b (bin b BCmpNe packed_ok (c32 b 0)) (fun () ->
        callv b "free" [q_u32];
        st64 b out off_q_u32 (c64 b 0));
      term b TRetVoid | _ -> assert false);

  (* 4. ptlf_pack_tensor_from_ptlf16_gamma *)
  def_fn "ptlf_pack_tensor_from_ptlf16_gamma"
    [("B_user", TI32); ("rank", TI32); ("name", TPtr);
     ("data", TPtr); ("gamma", TPtr); ("n_rows", TI64); ("n_cols", TI64); ("out", TPtr)] TVoid
    (fun b -> function [b_user; rank; name; data; gamma; n_rows; n_cols; out] ->
      let role = call b TI32 "ptlf_classify_tensor_role" [name; rank] in
      let bb = call b TI32 "ptlf_select_bpw" [b_user; rank; role] in
      callv b "ptlf_pack_tensor_from_ptlf16_gamma_explicit" [bb; c32 b 1; data; gamma; n_rows; n_cols; out];
      term b TRetVoid | _ -> assert false);

  (* 5. ptlf_pack_tensor_from_ptlf16 *)
  def_fn "ptlf_pack_tensor_from_ptlf16"
    [("B_user", TI32); ("rank", TI32); ("name", TPtr);
     ("data", TPtr); ("n_rows", TI64); ("n_cols", TI64); ("out", TPtr)] TVoid
    (fun b -> function [b_user; rank; name; data; n_rows; n_cols; out] ->
      callv b "ptlf_pack_tensor_from_ptlf16_gamma" [b_user; rank; name; data; c64 b 0; n_rows; n_cols; out];
      st b WI32 out off_left_rot (c32 b 0);
      term b TRetVoid | _ -> assert false);

  (* 6. ptlf_pack_tensor_from_ptlf16_left_rot *)
  def_fn "ptlf_pack_tensor_from_ptlf16_left_rot"
    [("B_user", TI32); ("rank", TI32); ("name", TPtr);
     ("data", TPtr); ("n_rows", TI64); ("n_cols", TI64); ("out", TPtr)] TVoid
    (fun b -> function [b_user; rank; name; data; n_rows; n_cols; out] ->
      let bad = bin b BOr (bin b BOr (bin64 b B64CmpEq n_rows (c64 b 0)) (bin64 b B64CmpEq n_cols (c64 b 0)))
                  (bin64 b B64CmpNe (bin64 b B64And n_rows (c64 b 31)) (c64 b 0)) in
      if_else b bad
        (fun () -> callv b "ptlf_pack_tensor_from_ptlf16" [b_user; rank; name; data; n_rows; n_cols; out])
        (fun () ->
          let rot_w = call b TPtr "malloc" [bin64 b B64Shl (bin64 b B64Mul n_rows n_cols) (c64 b 1)] in
          if_else b (bin64 b B64CmpEq rot_w (c64 b 0))
            (fun () -> callv b "ptlf_pack_tensor_from_ptlf16" [b_user; rank; name; data; n_rows; n_cols; out])
            (fun () ->
              let n_rblk = bin64 b B64Shr n_rows (c64 b 5) in
              let col = alloca b 64 in
              let rcol = alloca b 64 in
              for_u64 b (c64 b 0) n_rblk (c64 b 1) (fun rb ->
                let rbase = bin64 b B64Shl rb (c64 b 5) in
                for_u64 b (c64 b 0) n_cols (c64 b 1) (fun c ->
                  for_u64 b (c64 b 0) (c64 b 32) (c64 b 1) (fun i ->
                    let idx = bin64 b B64Add (bin64 b B64Mul (bin64 b B64Add rbase i) n_cols) c in
                    st b WI16 (ptr_idx2 b col i) 0 (ld b WU16 (ptr_idx2 b data idx) 0));
                  callv b "ptlf_pad_rot32_exact" [rcol; col; c64 b 32];
                  for_u64 b (c64 b 0) (c64 b 32) (c64 b 1) (fun i ->
                    let idx = bin64 b B64Add (bin64 b B64Mul (bin64 b B64Add rbase i) n_cols) c in
                    st b WI16 (ptr_idx2 b rot_w idx) 0 (ld b WU16 (ptr_idx2 b rcol i) 0))));
              callv b "ptlf_pack_tensor_from_ptlf16" [b_user; rank; name; rot_w; n_rows; n_cols; out];
              st b WI32 out off_left_rot (c32 b 1);
              callv b "free" [rot_w]));
      term b TRetVoid | _ -> assert false);

  (* 7. ptlf_opt_settings_for_causal *)
  def_fn "ptlf_opt_settings_for_causal" [("non_causal", TI32); ("out_opt", TPtr)] TVoid
    (fun b -> function [non_causal; out_opt] ->
      st b WI32 out_opt 0 (c32 b 7);
      st b WI32 out_opt 12 (c32 b 16);
      if_else b (bin b BCmpNe non_causal (c32 b 0))
        (fun () ->
          st b WI32 out_opt 4 (c32 b 0);
          st b WI32 out_opt 8 (c32 b 0);
          st b WI32 out_opt 16 (c32 b 0))
        (fun () ->
          st b WI32 out_opt 4 (c32 b 8);
          st b WI32 out_opt 8 (call b TI32 "ptlf_ext_oracle_default_refresh" []);
          let stg = call b TI32 "ptlf_ext_ptlf_tg_enable_m3_stage" [] in
          st b WI32 out_opt 16 (bin b BCmpNe stg (c32 b 0)));
      term b TRetVoid | _ -> assert false);
]
