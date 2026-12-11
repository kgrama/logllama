(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* mc_lemmas.ml -- Direct-MC MIR definitions for ptlf_lemmas runtime.    *)
(*                                                                       *)
(* Replaces all C function bodies in ptlf_lemmas.h with direct ELF64     *)
(* machine code across x86_64 (AVX2/AVX-512) and AArch64 (NEON/i8mm).    *)
(* ===================================================================== *)

open Mir

(* Concise imperative MIR builder DSL *)
type bld = {
  vregs    : (vreg, ty) Hashtbl.t;
  next_v   : int ref;
  next_l   : int ref;
  cur_l    : label ref;
  cur_ins  : instr list ref;
  blocks   : block list ref;
}

let mk_bld () =
  { vregs = Hashtbl.create 64; next_v = ref 0; next_l = ref 1;
    cur_l = ref 0; cur_ins = ref []; blocks = ref [] }

let vreg b t = let r = !(b.next_v) in incr b.next_v; Hashtbl.add b.vregs r t; r
let lbl b = let l = !(b.next_l) in incr b.next_l; l
let ins b i = b.cur_ins := i :: !(b.cur_ins)
let term b t =
  b.blocks := { b_label = !(b.cur_l); b_instrs = List.rev !(b.cur_ins); b_term = t } :: !(b.blocks);
  b.cur_ins := []
let bind b l = b.cur_l := l; b.cur_ins := []

let c32 b n = let r = vreg b TI32 in ins b (IConstI32 (r, n)); r
let c64 b n = let r = vreg b TI64 in ins b (IConstI64 (r, Int64.of_int n)); r
let c64L b n = let r = vreg b TI64 in ins b (IConstI64 (r, n)); r
let mov b d s = ins b (IMov (d, s))
let i32_to_i64z b x = let r = vreg b TI64 in ins b (II32ToI64Z (r, x)); r
let i64_to_i32 b x = let r = vreg b TI32 in ins b (II64ToI32 (r, x)); r
let unop b op x = let r = vreg b TI32 in ins b (IUnop (r, op, x)); r
let bin b op x y = let r = vreg b TI32 in ins b (IBinop (r, op, x, y)); r
let bin64 b op x y =
  let rt = match op with
    | B64CmpEq | B64CmpNe | B64CmpULt | B64CmpULe | B64CmpUGt | B64CmpUGe -> TI32
    | _ -> TI64
  in
  let r = vreg b rt in ins b (IBinop64 (r, op, x, y)); r
let ptr_add b p off = let r = vreg b TPtr in ins b (IPtrAdd (r, p, off)); r
let ptr_idx2 b p idx = ptr_add b p (bin64 b B64Shl idx (c64 b 1))
let ptr_idx4 b p idx = ptr_add b p (bin64 b B64Shl idx (c64 b 2))
let alloca b sz = let r = vreg b TPtr in ins b (IAlloca (r, sz)); r
let ld b w p disp = let r = vreg b (if w = WI64 then TI64 else TI32) in ins b (ILoad (r, w, p, disp)); r
let st b w p disp v = ins b (IStore (w, p, disp, v))
let call b rt fn args = let r = vreg b rt in ins b (ICall (r, fn, args)); r
let callv b fn args = ins b (ICallVoid (fn, args))

let if_then b cond f_then =
  let lt = lbl b and lj = lbl b in
  term b (TBr (cond, lt, lj));
  bind b lt; f_then (); term b (TJmp lj);
  bind b lj

let if_else b cond f_then f_else =
  let lt = lbl b and le = lbl b and lj = lbl b in
  term b (TBr (cond, lt, le));
  bind b lt; f_then (); term b (TJmp lj);
  bind b le; f_else (); term b (TJmp lj);
  bind b lj

let for_u64 b init limit step body =
  let i = vreg b TI64 in mov b i init;
  let lh = lbl b and lb = lbl b and le = lbl b in
  term b (TJmp lh);
  bind b lh;
  let cond = bin64 b B64CmpULt i limit in
  term b (TBr (cond, lb, le));
  bind b lb;
  body i;
  let nxt = bin64 b B64Add i step in
  mov b i nxt;
  term b (TJmp lh);
  bind b le

let def_fn name params ret body =
  let b = mk_bld () in
  let pvs = List.map (fun (_, t) -> vreg b t) params in
  body b pvs;
  { fn_name = name; fn_params = params; fn_ret = ret;
    fn_vregs = b.vregs; fn_blocks = List.rev !(b.blocks) }

(* Helpers to delegate 1/2/3/4-arg scalar wrappers *)
let deleg1 name ext =
  def_fn name [("a", TI32)] TI32 (fun b -> function [a] ->
    let r = call b TI32 ext [a] in term b (TRet r) | _ -> assert false)

let deleg2 name ext =
  def_fn name [("a", TI32); ("b", TI32)] TI32 (fun b -> function [a; x] ->
    let r = call b TI32 ext [a; x] in term b (TRet r) | _ -> assert false)

let deleg3 name ext =
  def_fn name [("a", TI32); ("b", TI32); ("c", TI32)] TI32 (fun b -> function [a; x; c] ->
    let r = call b TI32 ext [a; x; c] in term b (TRet r) | _ -> assert false)

let deleg4 name ext =
  def_fn name [("a", TI32); ("b", TI32); ("c", TI32); ("d", TI32)] TI32 (fun b -> function [a; x; c; d] ->
    let r = call b TI32 ext [a; x; c; d] in term b (TRet r) | _ -> assert false)

let deleg_u16_1 name ext =
  def_fn name [("c", TI32)] TI32 (fun b -> function [c] ->
    let u = bin b BAnd c (c32 b 0xffff) in
    let r = call b TI32 ext [u] in term b (TRet r) | _ -> assert false)

let deleg_u16_2 name ext =
  def_fn name [("c1", TI32); ("c2", TI32)] TI32 (fun b -> function [c1; c2] ->
    let u1 = bin b BAnd c1 (c32 b 0xffff) in
    let u2 = bin b BAnd c2 (c32 b 0xffff) in
    let r = call b TI32 ext [u1; u2] in term b (TRet r) | _ -> assert false)

let lemmas_funcs () : func list =
  let pack_m32_elem b neg mag =
    let n = bin b BAnd neg (c32 b 0xff) in
    let m = bin b BLsl (bin b BAnd mag (c32 b 0xff)) (c32 b 8) in
    bin b BOr n m
  in
  let unpack_m32_to_ext b q =
    let neg = bin b BAnd q (c32 b 0xff) in
    let mag = bin b BAnd (bin b BU32Shr q (c32 b 8)) (c32 b 0xff) in
    let r = vreg b (TStruct "m32_elem") in
    ins b (IStructMake (r, "m32_elem", [neg; mag]));
    r
  in
  [
    (* m32_elem helpers *)
    def_fn "m32_make_elem" [("neg", TI32); ("mag", TI32)] TI32 (fun b -> function [neg; mag] ->
      term b (TRet (pack_m32_elem b neg mag)) | _ -> assert false);

    def_fn "m32_pack_u8" [("q", TI32)] TI32 (fun b -> function [q] ->
      let neg = bin b BAnd q (c32 b 0xff) in
      let mag = bin b BAnd (bin b BU32Shr q (c32 b 8)) (c32 b 127) in
      let sbit = vreg b TI32 in mov b sbit (c32 b 0);
      if_then b (bin b BCmpNe neg (c32 b 0)) (fun () -> mov b sbit (c32 b 128));
      term b (TRet (bin b BOr sbit mag)) | _ -> assert false);

    def_fn "m32_unpack_u8" [("bv", TI32)] TI32 (fun b -> function [bv] ->
      let u = bin b BAnd bv (c32 b 0xff) in
      let neg = bin b BAnd (bin b BU32Shr u (c32 b 7)) (c32 b 1) in
      let mag = bin b BAnd u (c32 b 127) in
      term b (TRet (pack_m32_elem b neg mag)) | _ -> assert false);

    def_fn "m32_get_u4" [("qs4", TPtr); ("i", TI64)] TI32 (fun b -> function [qs4; i] ->
      let byte_p = ptr_add b qs4 (bin64 b B64Shr i (c64 b 1)) in
      let bv = ld b WU8 byte_p 0 in
      let nib = vreg b TI32 in
      let odd = i64_to_i32 b (bin64 b B64And i (c64 b 1)) in
      if_else b odd
        (fun () -> mov b nib (bin b BAnd (bin b BU32Shr bv (c32 b 4)) (c32 b 15)))
        (fun () -> mov b nib (bin b BAnd bv (c32 b 15)));
      let neg = bin b BAnd (bin b BU32Shr nib (c32 b 3)) (c32 b 1) in
      let mag = bin b BAnd nib (c32 b 7) in
      term b (TRet (pack_m32_elem b neg mag)) | _ -> assert false);

    def_fn "m32_set_u4" [("qs4", TPtr); ("i", TI64); ("q", TI32)] TVoid (fun b -> function [qs4; i; q] ->
      let neg = bin b BAnd q (c32 b 0xff) in
      let mag = bin b BAnd (bin b BU32Shr q (c32 b 8)) (c32 b 7) in
      let sbit = vreg b TI32 in mov b sbit (c32 b 0);
      if_then b (bin b BCmpNe neg (c32 b 0)) (fun () -> mov b sbit (c32 b 8));
      let nib = bin b BOr sbit mag in
      let byte_p = ptr_add b qs4 (bin64 b B64Shr i (c64 b 1)) in
      let cur = ld b WU8 byte_p 0 in
      let odd = i64_to_i32 b (bin64 b B64And i (c64 b 1)) in
      let nv = vreg b TI32 in
      if_else b odd
        (fun () -> mov b nv (bin b BOr (bin b BAnd cur (c32 b 15)) (bin b BLsl nib (c32 b 4))))
        (fun () -> mov b nv (bin b BOr (bin b BAnd cur (c32 b 240)) nib));
      st b WU8 byte_p 0 nv;
      term b TRetVoid | _ -> assert false);

    (* Direct scalar delegations *)
    deleg_u16_1 "p16_code_r" "ptlf_ext_code_r";
    deleg_u16_1 "p16_code_neg" "ptlf_ext_code_neg";
    deleg1 "p16_q" "ptlf_ext_p16_q";
    deleg1 "p16_k" "ptlf_ext_p16_k";
    deleg2 "p16_div_rnd" "ptlf_ext_div_rnd";
    def_fn "p16_mant_table" [] TPtr (fun b _ -> term b (TRet (call b TPtr "ptlf_ext_p16_mant_vals" [])));
    def_fn "p16_inv_q_table" [] TPtr (fun b _ -> term b (TRet (call b TPtr "ptlf_ext_p16_inv_q_vals" [])));
    deleg3 "p16_encode_mant" "ptlf_ext_p16_encode_mant_z";
    deleg_u16_1 "p16_neg" "ptlf_ext_p16_neg";
    deleg_u16_1 "p16_relu" "ptlf_ext_p16_relu";
    def_fn "p16_combine_ge" [("neg1", TI32); ("r1", TI32); ("same", TI32); ("r2", TI32)] TI32 (fun b -> function [n1; r1; sm; r2] ->
      let r = call b TI32 "ptlf_ext_p16_combine_ge_z" [n1; bin b BAnd r1 (c32 b 0xffff); sm; bin b BAnd r2 (c32 b 0xffff)] in
      term b (TRet r) | _ -> assert false);
    deleg_u16_2 "p16_add" "ptlf_ext_p16_add_z";
    deleg_u16_2 "p16_sub" "ptlf_ext_p16_sub_z";
    deleg_u16_2 "p16_mul" "ptlf_ext_p16_mul_z";
    deleg_u16_2 "p16_div" "ptlf_ext_p16_div_z";
    def_fn "p16_shift_rung" [("dq", TI32); ("c", TI32)] TI32 (fun b -> function [dq; c] ->
      let r = call b TI32 "ptlf_ext_p16_shift_rung" [dq; bin b BAnd c (c32 b 0xffff)] in
      term b (TRet r) | _ -> assert false);
    deleg_u16_1 "p16_sqrt" "ptlf_ext_p16_sqrt";
    deleg_u16_1 "p16_rsqrt" "ptlf_ext_p16_rsqrt";
    deleg_u16_1 "p16_exp" "ptlf_ext_p16_exp_z";
    deleg_u16_1 "p16_sigmoid" "ptlf_ext_p16_sig_z";
    deleg_u16_1 "p16_silu" "ptlf_ext_p16_silu_z";
    deleg_u16_2 "p16_swiglu" "ptlf_ext_p16_swiglu_z";
    deleg1 "p16_of_pos_int" "ptlf_ext_p16_of_pos_int_z";
    deleg_u16_1 "p16_ln" "ptlf_ext_p16_ln_z";
    deleg_u16_1 "p16_softplus" "ptlf_ext_p16_softplus_z";
    deleg1 "p16_inv_sqrt_dim" "ptlf_ext_p16_inv_sqrt_dim_z";
    deleg_u16_2 "p16_le_signed" "ptlf_ext_p16_le_signed";
    deleg1 "had_trib_exp_c" "ptlf_ext_had_trib_exp";
    deleg1 "had_trib_corr_c" "ptlf_ext_had_trib_corr_z";

    def_fn "m32_quant_elem" [("B", TI32); ("s_B", TI32); ("c", TI32)] TI32 (fun b -> function [bpw; sb; c] ->
      let q = call b (TStruct "m32_elem") "ptlf_ext_m32_quant_elem"
                [bpw; bin b BAnd sb (c32 b 0xffff); bin b BAnd c (c32 b 0xffff)] in
      let neg = vreg b TI32 and mag = vreg b TI32 in
      ins b (IStructGet (neg, q, "m32_elem", 0));
      ins b (IStructGet (mag, q, "m32_elem", 1));
      term b (TRet (pack_m32_elem b neg mag)) | _ -> assert false);

    def_fn "m32_dequant_elem" [("B", TI32); ("s_B", TI32); ("q", TI32)] TI32 (fun b -> function [bpw; sb; q] ->
      let eq = unpack_m32_to_ext b q in
      let r = call b TI32 "ptlf_ext_m32_dequant_elem" [bpw; bin b BAnd sb (c32 b 0xffff); eq] in
      term b (TRet r) | _ -> assert false);

    def_fn "m32_mixed_rel_prod" [("Bw", TI32); ("Ba", TI32); ("qw", TI32); ("qa", TI32)] TI32 (fun b -> function [bw; ba; qw; qa] ->
      let eqw = unpack_m32_to_ext b qw in
      let eqa = unpack_m32_to_ext b qa in
      let r = call b TI32 "ptlf_ext_m32_mixed_rel_prod" [bw; ba; eqw; eqa] in
      term b (TRet r) | _ -> assert false);

    def_fn "ptlf_rung_delta" [("dq", TI32)] TI32 (fun b -> function [dq] -> term b (TRet dq) | _ -> assert false);
    deleg3 "ptlf_select_bpw" "ptlf_ext_ptlf_select_bpw_z";

    (* Vector / block functions *)
    def_fn "ptlf_sqrt" [("dst", TPtr); ("src", TPtr); ("n", TI64)] TVoid (fun b -> function [dst; src; n] ->
      for_u64 b (c64 b 0) n (c64 b 1) (fun i ->
        let v = ld b WU16 (ptr_idx2 b src i) 0 in
        let r = call b TI32 "p16_sqrt" [v] in
        st b WU16 (ptr_idx2 b dst i) 0 r);
      term b TRetVoid | _ -> assert false);

    def_fn "ptlf_rsqrt" [("dst", TPtr); ("src", TPtr); ("n", TI64)] TVoid (fun b -> function [dst; src; n] ->
      for_u64 b (c64 b 0) n (c64 b 1) (fun i ->
        let v = ld b WU16 (ptr_idx2 b src i) 0 in
        let r = call b TI32 "p16_rsqrt" [v] in
        st b WU16 (ptr_idx2 b dst i) 0 r);
      term b TRetVoid | _ -> assert false);

    def_fn "ptlf_shift_rung" [("dst", TPtr); ("src", TPtr); ("n", TI64); ("dq", TI32)] TVoid (fun b -> function [dst; src; n; dq] ->
      for_u64 b (c64 b 0) n (c64 b 1) (fun i ->
        let v = ld b WU16 (ptr_idx2 b src i) 0 in
        let r = call b TI32 "p16_shift_rung" [dq; v] in
        st b WU16 (ptr_idx2 b dst i) 0 r);
      term b TRetVoid | _ -> assert false);

    def_fn "p16_sum_kahan" [("v", TPtr); ("n", TI64)] TI32 (fun b -> function [v; n] ->
      let sum = vreg b TI32 and c = vreg b TI32 in
      mov b sum (c32 b 0); mov b c (c32 b 0);
      for_u64 b (c64 b 0) n (c64 b 1) (fun i ->
        let vi = ld b WU16 (ptr_idx2 b v i) 0 in
        let y = call b TI32 "p16_sub" [vi; c] in
        let t = call b TI32 "p16_add" [sum; y] in
        let ts = call b TI32 "p16_sub" [t; sum] in
        mov b c (call b TI32 "p16_sub" [ts; y]);
        mov b sum t);
      term b (TRet sum) | _ -> assert false);

    def_fn "p16_max_r_vec" [("v", TPtr); ("n", TI64)] TI32 (fun b -> function [v; n] ->
      let mx = vreg b TI32 in mov b mx (c32 b 0);
      for_u64 b (c64 b 0) n (c64 b 1) (fun i ->
        let r = call b TI32 "p16_code_r" [ld b WU16 (ptr_idx2 b v i) 0] in
        if_then b (bin b BCmpGt r mx) (fun () -> mov b mx r));
      term b (TRet mx) | _ -> assert false);

    def_fn "p16_sum_block256" [("v", TPtr); ("n", TI64)] TI32 (fun b -> function [v; n] ->
      let r_max = call b TI32 "p16_max_r_vec" [v; n] in
      let ret_v = vreg b TI32 in mov b ret_v (c32 b 0);
      if_then b (bin b BCmpNe r_max (c32 b 0)) (fun () ->
        let mant = call b TPtr "p16_mant_table" [] in
        let inv_q = call b TPtr "p16_inv_q_table" [] in
        let e_max = bin b BSub r_max (c32 b 16384) in
        let q_max = call b TI32 "p16_q" [e_max] in
        let sum = vreg b TI32 in mov b sum (c32 b 0);
        for_u64 b (c64 b 0) n (c64 b 1) (fun i ->
          let cv = ld b WU16 (ptr_idx2 b v i) 0 in
          let r = call b TI32 "p16_code_r" [cv] in
          if_then b (bin b BCmpNe r (c32 b 0)) (fun () ->
            let e = bin b BSub r (c32 b 16384) in
            let q = call b TI32 "p16_q" [e] in
            let d = bin b BSub q_max q in
            if_then b (bin b BCmpLt d (c32 b 14)) (fun () ->
              let k = bin b BSub e (bin b BMul q (c32 b 256)) in
              let mk = ld b WI32 (ptr_idx4 b mant (i32_to_i64z b k)) 0 in
              let iq = ld b WI32 (ptr_idx4 b inv_q (i32_to_i64z b d)) 0 in
              let vl = bin b BMul mk iq in
              let is_neg = call b TI32 "p16_code_neg" [cv] in
              if_else b is_neg
                (fun () -> mov b sum (bin b BSub sum vl))
                (fun () -> mov b sum (bin b BAdd sum vl)))));
        if_then b (bin b BCmpNe sum (c32 b 0)) (fun () ->
          let neg = bin b BCmpLt sum (c32 b 0) in
          let s = vreg b TI32 in
          if_else b neg (fun () -> mov b s (unop b UNeg sum)) (fun () -> mov b s sum);
          if_else b (bin b BCmpLt s (c32 b 16384))
            (fun () -> mov b ret_v (call b TI32 "p16_sum_kahan" [v; n]))
            (fun () -> mov b ret_v (call b TI32 "p16_encode_mant" [neg; q_max; s]))));
      term b (TRet ret_v) | _ -> assert false);

    def_fn "p16_sum_n" [("v", TPtr); ("n", TI64)] TI32 (fun b -> function [v; n] ->
      let ret_v = vreg b TI32 in
      if_else b (bin64 b B64CmpULe n (c64 b 256))
        (fun () -> mov b ret_v (call b TI32 "p16_sum_block256" [v; n]))
        (fun () ->
          let partials = alloca b 512 in
          let np = vreg b TI64 in mov b np (c64 b 0);
          for_u64 b (c64 b 0) n (c64 b 256) (fun off ->
            let rem = bin64 b B64Sub n off in
            let chunk = vreg b TI64 in
            if_else b (bin64 b B64CmpUGt rem (c64 b 256))
              (fun () -> mov b chunk (c64 b 256))
              (fun () -> mov b chunk rem);
            let s = call b TI32 "p16_sum_block256" [ptr_idx2 b v off; chunk] in
            st b WU16 (ptr_idx2 b partials np) 0 s;
            mov b np (bin64 b B64Add np (c64 b 1));
            if_then b (bin64 b B64CmpEq np (c64 b 256)) (fun () ->
              let p0 = call b TI32 "p16_sum_block256" [partials; c64 b 256] in
              st b WU16 partials 0 p0;
              mov b np (c64 b 1)));
          mov b ret_v (call b TI32 "p16_sum_block256" [partials; np]));
      term b (TRet ret_v) | _ -> assert false);

    def_fn "p16_sum32" [("v", TPtr)] TI32 (fun b -> function [v] ->
      term b (TRet (call b TI32 "p16_sum_block256" [v; c64 b 32])) | _ -> assert false);

    def_fn "p16_fwht" [("k", TI32); ("v", TPtr)] TVoid (fun b -> function [k; v] ->
      if_then b (bin b BCmpNe k (c32 b 0)) (fun () ->
        let n = bin64 b B64Shl (c64 b 1) (i32_to_i64z b k) in
        let h = vreg b TI64 in mov b h (c64 b 1);
        let lh = lbl b and lb = lbl b and le = lbl b in
        term b (TJmp lh);
        bind b lh;
        term b (TBr (bin64 b B64CmpULt h n, lb, le));
        bind b lb;
        let step = bin64 b B64Shl h (c64 b 1) in
        for_u64 b (c64 b 0) n step (fun i ->
          for_u64 b (c64 b 0) h (c64 b 1) (fun j ->
            let p1 = ptr_idx2 b v (bin64 b B64Add i j) in
            let p2 = ptr_idx2 b v (bin64 b B64Add (bin64 b B64Add i j) h) in
            let va = ld b WU16 p1 0 in
            let vb = ld b WU16 p2 0 in
            st b WU16 p1 0 (call b TI32 "p16_add" [va; vb]);
            st b WU16 p2 0 (call b TI32 "p16_sub" [va; vb])));
        mov b h step;
        term b (TJmp lh);
        bind b le);
      term b TRetVoid | _ -> assert false);

    def_fn "p16_pad_rot32" [("rot32", TPtr); ("src", TPtr); ("len", TI64)] TVoid (fun b -> function [rot32; src; len] ->
      if_else b (bin64 b B64CmpEq len (c64 b 0))
        (fun () ->
          for_u64 b (c64 b 0) (c64 b 32) (c64 b 1) (fun i -> st b WU16 (ptr_idx2 b rot32 i) 0 (c32 b 0)))
        (fun () ->
          let period = bin64 b B64Shl len (c64 b 1) in
          let mask = c64L b 2272753800L in
          for_u64 b (c64 b 0) (c64 b 32) (c64 b 1) (fun i ->
            let m = bin64 b B64URem i period in
            let si = vreg b TI64 in
            if_else b (bin64 b B64CmpULt m len)
              (fun () -> mov b si m)
              (fun () -> mov b si (bin64 b B64Sub (bin64 b B64Sub period (c64 b 1)) m));
            let cv = ld b WU16 (ptr_idx2 b src si) 0 in
            let bit = i64_to_i32 b (bin64 b B64And (bin64 b B64Shr mask i) (c64 b 1)) in
            let ov = vreg b TI32 in
            if_else b bit
              (fun () -> mov b ov (call b TI32 "p16_neg" [cv]))
              (fun () -> mov b ov cv);
            st b WU16 (ptr_idx2 b rot32 i) 0 ov);
          callv b "p16_fwht" [c32 b 5; rot32];
          for_u64 b (c64 b 0) (c64 b 32) (c64 b 1) (fun i ->
            let p = ptr_idx2 b rot32 i in
            st b WU16 p 0 (call b TI32 "p16_shift_rung" [c32 b (-3); ld b WU16 p 0])));
      term b TRetVoid | _ -> assert false);

    def_fn "p16_block_rot" [("v", TPtr); ("n", TI64)] TVoid (fun b -> function [v; n] ->
      let off = vreg b TI64 in mov b off (c64 b 0);
      for k = 5 downto 0 do
        let bit = i64_to_i32 b (bin64 b B64And (bin64 b B64Shr n (c64 b k)) (c64 b 1)) in
        if_then b bit (fun () ->
          let len = c64 b (1 lsl k) in
          let vo = ptr_idx2 b v off in
          callv b "p16_fwht" [c32 b k; vo];
          let fk = unop b UNeg (call b TI32 "had_trib_exp_c" [c32 b k]) in
          for_u64 b (c64 b 0) len (c64 b 1) (fun i ->
            let p = ptr_idx2 b vo i in
            st b WU16 p 0 (call b TI32 "p16_shift_rung" [fk; ld b WU16 p 0]));
          mov b off (bin64 b B64Add off len))
      done;
      term b TRetVoid | _ -> assert false);

    def_fn "p16_parseval_block_dot" [("w", TPtr); ("a", TPtr); ("n", TI64)] TI32 (fun b -> function [w; a; n] ->
      let acc = vreg b TI32 in mov b acc (c32 b 0);
      let off = vreg b TI64 in mov b off (c64 b 0);
      let buf = alloca b 64 in
      for k = 5 downto 0 do
        let bit = i64_to_i32 b (bin64 b B64And (bin64 b B64Shr n (c64 b k)) (c64 b 1)) in
        if_then b bit (fun () ->
          let len = c64 b (1 lsl k) in
          for_u64 b (c64 b 0) len (c64 b 1) (fun i ->
            let idx = bin64 b B64Add off i in
            let pr = call b TI32 "p16_mul" [ld b WU16 (ptr_idx2 b w idx) 0; ld b WU16 (ptr_idx2 b a idx) 0] in
            st b WU16 (ptr_idx2 b buf i) 0 pr);
          let d = call b TI32 "p16_sum_block256" [buf; len] in
          let c = call b TI32 "had_trib_corr_c" [c32 b k] in
          mov b acc (call b TI32 "p16_add" [acc; call b TI32 "p16_mul" [c; d]]);
          mov b off (bin64 b B64Add off len))
      done;
      term b (TRet acc) | _ -> assert false);

    def_fn "m32_mixed_block_dot_corr" [("Bw", TI32); ("Ba", TI32); ("wb", TPtr); ("ab", TPtr); ("wc", TPtr); ("ac", TPtr)] TI32
      (fun b -> function [bw; ba; wb; ab; wc; ac] ->
        let rel = vreg b TI32 in mov b rel (c32 b 0);
        let off = vreg b TI64 in mov b off (c64 b 0);
        let n = i32_to_i64z b (ld b WU8 wb 2) in
        let buf = alloca b 64 in
        let wb_qs = ptr_add b wb (c64 b 3) in
        let ab_qs = ptr_add b ab (c64 b 3) in
        for k = 5 downto 0 do
          let bit = i64_to_i32 b (bin64 b B64And (bin64 b B64Shr n (c64 b k)) (c64 b 1)) in
          if_then b bit (fun () ->
            let len = c64 b (1 lsl k) in
            for_u64 b (c64 b 0) len (c64 b 1) (fun i ->
              let idx = bin64 b B64Add off i in
              let qw = call b TI32 "m32_unpack_u8" [ld b WU8 (ptr_add b wb_qs idx) 0] in
              let qa = call b TI32 "m32_unpack_u8" [ld b WU8 (ptr_add b ab_qs idx) 0] in
              st b WU16 (ptr_idx2 b buf i) 0 (call b TI32 "m32_mixed_rel_prod" [bw; ba; qw; qa]));
            let s = call b TI32 "p16_sum_block256" [buf; len] in
            let c = call b TI32 "had_trib_corr_c" [c32 b k] in
            mov b rel (call b TI32 "p16_add" [rel; call b TI32 "p16_mul" [c; s]]);
            mov b off (bin64 b B64Add off len))
        done;
        let wsc = ld b WU16 wb 0 in
        let asc = ld b WU16 ab 0 in
        let main_d = call b TI32 "p16_mul" [call b TI32 "p16_mul" [wsc; asc]; rel] in
        let wh = alloca b 64 and ah = alloca b 64 in
        for_u64 b (c64 b 0) n (c64 b 1) (fun i ->
          let qw = call b TI32 "m32_unpack_u8" [ld b WU8 (ptr_add b wb_qs i) 0] in
          let qa = call b TI32 "m32_unpack_u8" [ld b WU8 (ptr_add b ab_qs i) 0] in
          st b WU16 (ptr_idx2 b wh i) 0 (call b TI32 "m32_dequant_elem" [bw; wsc; qw]);
          st b WU16 (ptr_idx2 b ah i) 0 (call b TI32 "m32_dequant_elem" [ba; asc; qa]));
        let c1 = call b TI32 "p16_parseval_block_dot" [wh; ac; n] in
        let c2 = call b TI32 "p16_parseval_block_dot" [wc; ah; n] in
        let c3 = call b TI32 "p16_parseval_block_dot" [wc; ac; n] in
        let c123 = call b TI32 "p16_add" [call b TI32 "p16_add" [c1; c2]; c3] in
        term b (TRet (call b TI32 "p16_add" [main_d; c123])) | _ -> assert false);

    def_fn "m32_mixed_block4_dot_corr" [("Bw", TI32); ("Ba", TI32); ("wb", TPtr); ("ab", TPtr); ("wc", TPtr); ("ac", TPtr)] TI32
      (fun b -> function [bw; ba; wb; ab; wc; ac] ->
        let rel = vreg b TI32 in mov b rel (c32 b 0);
        let off = vreg b TI64 in mov b off (c64 b 0);
        let n = i32_to_i64z b (ld b WU8 wb 2) in
        let buf = alloca b 64 in
        let wb_qs = ptr_add b wb (c64 b 3) in
        let ab_qs = ptr_add b ab (c64 b 3) in
        for k = 5 downto 0 do
          let bit = i64_to_i32 b (bin64 b B64And (bin64 b B64Shr n (c64 b k)) (c64 b 1)) in
          if_then b bit (fun () ->
            let len = c64 b (1 lsl k) in
            for_u64 b (c64 b 0) len (c64 b 1) (fun i ->
              let idx = bin64 b B64Add off i in
              let qw = call b TI32 "m32_get_u4" [wb_qs; idx] in
              let qa = call b TI32 "m32_unpack_u8" [ld b WU8 (ptr_add b ab_qs idx) 0] in
              st b WU16 (ptr_idx2 b buf i) 0 (call b TI32 "m32_mixed_rel_prod" [bw; ba; qw; qa]));
            let s = call b TI32 "p16_sum_block256" [buf; len] in
            let c = call b TI32 "had_trib_corr_c" [c32 b k] in
            mov b rel (call b TI32 "p16_add" [rel; call b TI32 "p16_mul" [c; s]]);
            mov b off (bin64 b B64Add off len))
        done;
        let wsc = ld b WU16 wb 0 in
        let asc = ld b WU16 ab 0 in
        let main_d = call b TI32 "p16_mul" [call b TI32 "p16_mul" [wsc; asc]; rel] in
        let wh = alloca b 64 and ah = alloca b 64 in
        for_u64 b (c64 b 0) n (c64 b 1) (fun i ->
          let qw = call b TI32 "m32_get_u4" [wb_qs; i] in
          let qa = call b TI32 "m32_unpack_u8" [ld b WU8 (ptr_add b ab_qs i) 0] in
          st b WU16 (ptr_idx2 b wh i) 0 (call b TI32 "m32_dequant_elem" [bw; wsc; qw]);
          st b WU16 (ptr_idx2 b ah i) 0 (call b TI32 "m32_dequant_elem" [ba; asc; qa]));
        let c1 = call b TI32 "p16_parseval_block_dot" [wh; ac; n] in
        let c2 = call b TI32 "p16_parseval_block_dot" [wc; ah; n] in
        let c3 = call b TI32 "p16_parseval_block_dot" [wc; ac; n] in
        let c123 = call b TI32 "p16_add" [call b TI32 "p16_add" [c1; c2]; c3] in
        term b (TRet (call b TI32 "p16_add" [main_d; c123])) | _ -> assert false);

    def_fn "vk_rmsnorm" [("dst", TPtr); ("eps", TI32); ("gamma", TPtr); ("x", TPtr); ("n", TI64)] TVoid
      (fun b -> function [dst; eps; gamma; x; n] ->
        let s = vreg b TI32 in mov b s (c32 b 0);
        for_u64 b (c64 b 0) n (c64 b 1) (fun i ->
          let xi = ld b WU16 (ptr_idx2 b x i) 0 in
          mov b s (call b TI32 "p16_add" [s; call b TI32 "p16_mul" [xi; xi]]));
        let mean = vreg b TI32 in mov b mean (c32 b 0);
        if_then b (bin64 b B64CmpNe n (c64 b 0)) (fun () ->
          mov b mean (call b TI32 "p16_div" [s; call b TI32 "p16_of_pos_int" [i64_to_i32 b n]]));
        let irms = call b TI32 "p16_rsqrt" [call b TI32 "p16_add" [mean; bin b BAnd eps (c32 b 0xffff)]] in
        for_u64 b (c64 b 0) n (c64 b 1) (fun i ->
          let xi = ld b WU16 (ptr_idx2 b x i) 0 in
          let gi = ld b WU16 (ptr_idx2 b gamma i) 0 in
          st b WU16 (ptr_idx2 b dst i) 0 (call b TI32 "p16_mul" [gi; call b TI32 "p16_mul" [xi; irms]]));
        term b TRetVoid | _ -> assert false);

    def_fn "vk_layernorm" [("dst", TPtr); ("eps", TI32); ("gamma", TPtr); ("beta", TPtr); ("x", TPtr); ("n", TI64)] TVoid
      (fun b -> function [dst; eps; gamma; beta; x; n] ->
        let s = vreg b TI32 in mov b s (c32 b 0);
        for_u64 b (c64 b 0) n (c64 b 1) (fun i ->
          mov b s (call b TI32 "p16_add" [s; ld b WU16 (ptr_idx2 b x i) 0]));
        let mu = vreg b TI32 in mov b mu (c32 b 0);
        if_then b (bin64 b B64CmpNe n (c64 b 0)) (fun () ->
          mov b mu (call b TI32 "p16_div" [s; call b TI32 "p16_of_pos_int" [i64_to_i32 b n]]));
        let vs = vreg b TI32 in mov b vs (c32 b 0);
        for_u64 b (c64 b 0) n (c64 b 1) (fun i ->
          let xc = call b TI32 "p16_sub" [ld b WU16 (ptr_idx2 b x i) 0; mu] in
          mov b vs (call b TI32 "p16_add" [vs; call b TI32 "p16_mul" [xc; xc]]));
        let vmean = vreg b TI32 in mov b vmean (c32 b 0);
        if_then b (bin64 b B64CmpNe n (c64 b 0)) (fun () ->
          mov b vmean (call b TI32 "p16_div" [vs; call b TI32 "p16_of_pos_int" [i64_to_i32 b n]]));
        let istd = call b TI32 "p16_rsqrt" [call b TI32 "p16_add" [vmean; bin b BAnd eps (c32 b 0xffff)]] in
        for_u64 b (c64 b 0) n (c64 b 1) (fun i ->
          let xc = call b TI32 "p16_sub" [ld b WU16 (ptr_idx2 b x i) 0; mu] in
          let gi = ld b WU16 (ptr_idx2 b gamma i) 0 in
          let bi = ld b WU16 (ptr_idx2 b beta i) 0 in
          st b WU16 (ptr_idx2 b dst i) 0 (call b TI32 "p16_add" [bi; call b TI32 "p16_mul" [gi; call b TI32 "p16_mul" [xc; istd]]]));
        term b TRetVoid | _ -> assert false);

    def_fn "vk_softmax" [("dst", TPtr); ("x", TPtr); ("n", TI64)] TVoid (fun b -> function [dst; x; n] ->
      if_then b (bin64 b B64CmpNe n (c64 b 0)) (fun () ->
        let mx = vreg b TI32 in mov b mx (ld b WU16 x 0);
        for_u64 b (c64 b 1) n (c64 b 1) (fun i ->
          let xi = ld b WU16 (ptr_idx2 b x i) 0 in
          if_then b (call b TI32 "p16_le_signed" [mx; xi]) (fun () -> mov b mx xi));
        let s = vreg b TI32 in mov b s (c32 b 0);
        for_u64 b (c64 b 0) n (c64 b 1) (fun i ->
          let xi = ld b WU16 (ptr_idx2 b x i) 0 in
          let ex = call b TI32 "p16_exp" [call b TI32 "p16_sub" [xi; mx]] in
          st b WU16 (ptr_idx2 b dst i) 0 ex;
          mov b s (call b TI32 "p16_add" [s; ex]));
        for_u64 b (c64 b 0) n (c64 b 1) (fun i ->
          let p = ptr_idx2 b dst i in
          st b WU16 p 0 (call b TI32 "p16_div" [ld b WU16 p 0; s])));
      term b TRetVoid | _ -> assert false);

    def_fn "vk_rope" [("dst", TPtr); ("angles", TPtr); ("x", TPtr); ("n", TI64)] TVoid (fun b -> function [dst; angles; x; n] ->
      let i = vreg b TI64 in mov b i (c64 b 0);
      let lh = lbl b and lb = lbl b and le = lbl b in
      term b (TJmp lh);
      bind b lh;
      let i1 = bin64 b B64Add i (c64 b 1) in
      term b (TBr (bin64 b B64CmpULt i1 n, lb, le));
      bind b lb;
      let c  = ld b WU16 (ptr_idx2 b angles i) 0 in
      let s  = ld b WU16 (ptr_idx2 b angles i1) 0 in
      let x0 = ld b WU16 (ptr_idx2 b x i) 0 in
      let x1 = ld b WU16 (ptr_idx2 b x i1) 0 in
      st b WU16 (ptr_idx2 b dst i)  0 (call b TI32 "p16_sub" [call b TI32 "p16_mul" [x0; c]; call b TI32 "p16_mul" [x1; s]]);
      st b WU16 (ptr_idx2 b dst i1) 0 (call b TI32 "p16_add" [call b TI32 "p16_mul" [x0; s]; call b TI32 "p16_mul" [x1; c]]);
      mov b i (bin64 b B64Add i (c64 b 2));
      term b (TJmp lh);
      bind b le;
      if_then b (bin64 b B64CmpULt i n) (fun () ->
        st b WU16 (ptr_idx2 b dst i) 0 (ld b WU16 (ptr_idx2 b x i) 0));
      term b TRetVoid | _ -> assert false);

    def_fn "m7_of_rot_1blk" [("out", TPtr); ("rot", TPtr); ("n", TI64)] TVoid (fun b -> function [out; rot; n] ->
      let res = alloca b 64 in
      st b WU8 out 2 (i64_to_i32 b n);
      let sc = call b TI32 "p16_max_r_vec" [rot; n] in
      st b WU16 out 0 sc;
      let out_qs = ptr_add b out (c64 b 3) in
      for_u64 b (c64 b 0) n (c64 b 1) (fun i ->
        let ri = ld b WU16 (ptr_idx2 b rot i) 0 in
        let q = call b TI32 "m32_quant_elem" [c32 b 7; sc; ri] in
        st b WU8 (ptr_add b out_qs i) 0 (call b TI32 "m32_pack_u8" [q]);
        let dq = call b TI32 "m32_dequant_elem" [c32 b 7; sc; q] in
        st b WU16 (ptr_idx2 b res i) 0 (call b TI32 "p16_sub" [ri; dq]));
      let cs = call b TI32 "p16_max_r_vec" [res; n] in
      let out_corr = ptr_add b out (c64 b 36) in
      for_u64 b (c64 b 0) n (c64 b 1) (fun i ->
        let ri = ld b WU16 (ptr_idx2 b res i) 0 in
        let q = call b TI32 "m32_quant_elem" [c32 b 7; cs; ri] in
        st b WU16 (ptr_idx2 b out_corr i) 0 (call b TI32 "m32_dequant_elem" [c32 b 7; cs; q]));
      term b TRetVoid | _ -> assert false);

    def_fn "m7_pack_1blk" [("out", TPtr); ("v", TPtr); ("n", TI64)] TVoid (fun b -> function [out; v; n] ->
      let rot = alloca b 64 in
      for_u64 b (c64 b 0) n (c64 b 1) (fun i ->
        st b WU16 (ptr_idx2 b rot i) 0 (ld b WU16 (ptr_idx2 b v i) 0));
      callv b "p16_block_rot" [rot; n];
      callv b "m7_of_rot_1blk" [out; rot; n];
      term b TRetVoid | _ -> assert false);

    def_fn "m7_rot_coeffs_1blk" [("dst", TPtr); ("x", TPtr)] TVoid (fun b -> function [dst; x] ->
      let n = i32_to_i64z b (ld b WU8 x 2) in
      let sc = ld b WU16 x 0 in
      let x_qs = ptr_add b x (c64 b 3) in
      let x_corr = ptr_add b x (c64 b 36) in
      for_u64 b (c64 b 0) n (c64 b 1) (fun i ->
        let q = call b TI32 "m32_unpack_u8" [ld b WU8 (ptr_add b x_qs i) 0] in
        let dq = call b TI32 "m32_dequant_elem" [c32 b 7; sc; q] in
        let cr = ld b WU16 (ptr_idx2 b x_corr i) 0 in
        st b WU16 (ptr_idx2 b dst i) 0 (call b TI32 "p16_add" [dq; cr]));
      term b TRetVoid | _ -> assert false);

    def_fn "m7_add_1blk" [("dst", TPtr); ("x", TPtr); ("y", TPtr)] TVoid (fun b -> function [dst; x; y] ->
      let rx = alloca b 64 and ry = alloca b 64 and s = alloca b 64 in
      let n = i32_to_i64z b (ld b WU8 x 2) in
      callv b "m7_rot_coeffs_1blk" [rx; x];
      callv b "m7_rot_coeffs_1blk" [ry; y];
      for_u64 b (c64 b 0) n (c64 b 1) (fun i ->
        st b WU16 (ptr_idx2 b s i) 0 (call b TI32 "p16_add" [ld b WU16 (ptr_idx2 b rx i) 0; ld b WU16 (ptr_idx2 b ry i) 0]));
      callv b "m7_of_rot_1blk" [dst; s; n];
      term b TRetVoid | _ -> assert false);

    def_fn "m7_dot_1blk" [("x", TPtr); ("y", TPtr)] TI32 (fun b -> function [x; y] ->
      let r = call b TI32 "m32_mixed_block_dot_corr"
                [c32 b 7; c32 b 7; x; y; ptr_add b x (c64 b 36); ptr_add b y (c64 b 36)] in
      term b (TRet r) | _ -> assert false);

    def_fn "m7_rms_scale_1blk" [("eps", TI32); ("x", TPtr)] TI32 (fun b -> function [eps; x] ->
      let d = call b TI32 "m7_dot_1blk" [x; x] in
      let len = ld b WU8 x 2 in
      let n16 = call b TI32 "p16_of_pos_int" [len] in
      let r = call b TI32 "p16_rsqrt" [call b TI32 "p16_add" [call b TI32 "p16_div" [d; n16]; bin b BAnd eps (c32 b 0xffff)]] in
      term b (TRet r) | _ -> assert false);

    def_fn "m7_wsum_1blk" [("dst", TPtr); ("ps", TPtr); ("cache", TPtr); ("n_tok", TI64)] TVoid (fun b -> function [dst; ps; cache; n_tok] ->
      if_else b (bin64 b B64CmpEq n_tok (c64 b 0))
        (fun () -> st b WU8 dst 2 (c32 b 0); st b WU16 dst 0 (c32 b 0))
        (fun () ->
          let n = i32_to_i64z b (ld b WU8 cache 102) in (* cache[0].v.blk.len: 100 + 2 *)
          let acc = alloca b 64 and rv = alloca b 64 in
          for_u64 b (c64 b 0) n (c64 b 1) (fun i -> st b WU16 (ptr_idx2 b acc i) 0 (c32 b 0));
          for_u64 b (c64 b 0) n_tok (c64 b 1) (fun t ->
            let v_ptr = ptr_add b cache (bin64 b B64Add (bin64 b B64Mul t (c64 b 200)) (c64 b 100)) in
            callv b "m7_rot_coeffs_1blk" [rv; v_ptr];
            let pt = ld b WU16 (ptr_idx2 b ps t) 0 in
            for_u64 b (c64 b 0) n (c64 b 1) (fun i ->
              let ap = ptr_idx2 b acc i in
              let cur = ld b WU16 ap 0 in
              let prod = call b TI32 "p16_mul" [pt; ld b WU16 (ptr_idx2 b rv i) 0] in
              st b WU16 ap 0 (call b TI32 "p16_add" [cur; prod])));
          callv b "m7_of_rot_1blk" [dst; acc; n]);
      term b TRetVoid | _ -> assert false);
  ]
