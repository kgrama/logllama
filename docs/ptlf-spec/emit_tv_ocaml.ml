(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* emit_tv_ocaml.ml -- Generate ggml/src/ptlf/ptlf_lemmas_tv.h by        *)
(*                     executing Rocq-extracted OCaml (Ptlf_extracted).  *)
(* ===================================================================== *)

open Ptlf_extracted

let one16 = 16384
let t1 = 16384 + 256
let t2 = 16384 + 512
let sign16 = 32768

let max_r_arr a =
  Array.fold_left (fun mx x -> let r = code_r x in if r > mx then r else mx) 0 a

let sum_kahan a =
  let sum = ref 0 in
  let c = ref 0 in
  Array.iter (fun x ->
    let y = p16_sub_z x !c in
    let t = p16_add_z !sum y in
    c := p16_sub_z (p16_sub_z t !sum) y;
    sum := t
  ) a;
  !sum

let sum_block a =
  let r_max = max_r_arr a in
  if r_max = 0 then 0
  else
    let q_max = p16_q (r_max - 16384) in
    let sum = ref 0 in
    Array.iter (fun c ->
      let r = code_r c in
      if r <> 0 then begin
        let e = r - 16384 in
        let q = p16_q e in
        let d = q_max - q in
        if d < 14 then begin
          let k = e - q * 256 in
          let m = Option.value (List.nth_opt p16_mant_vals k) ~default:2048 in
          let iq = Option.value (List.nth_opt p16_inv_q_vals d) ~default:0 in
          let v = m * iq in
          sum := !sum + (if code_neg c then -v else v)
        end
      end
    ) a;
    if !sum = 0 then 0
    else
      let neg = !sum < 0 in
      let s = if neg then - !sum else !sum in
      if s < 16384 then sum_kahan a
      else p16_encode_mant_z neg q_max s

let fwht k v off =
  if k > 0 then begin
    let n = 1 lsl k in
    let h = ref 1 in
    while !h < n do
      let i = ref 0 in
      while !i < n do
        for j = 0 to !h - 1 do
          let a = v.(off + !i + j) in
          let b = v.(off + !i + j + !h) in
          v.(off + !i + j) <- p16_add_z a b;
          v.(off + !i + j + !h) <- p16_sub_z a b
        done;
        i := !i + (!h lsl 1)
      done;
      h := !h lsl 1
    done
  end

let block_rot v =
  let n = Array.length v in
  let out = Array.copy v in
  let off = ref 0 in
  for k = 5 downto 0 do
    if (n lsr k) land 1 <> 0 then begin
      let len = 1 lsl k in
      fwht k out !off;
      let fk = had_trib_exp k in
      for i = 0 to len - 1 do
        out.(!off + i) <- p16_shift_rung (-fk) out.(!off + i)
      done;
      off := !off + len
    end
  done;
  out

let parseval_dot w a =
  let n = Array.length w in
  let acc = ref 0 in
  let off = ref 0 in
  for k = 5 downto 0 do
    if (n lsr k) land 1 <> 0 then begin
      let len = 1 lsl k in
      let buf = Array.init len (fun i -> p16_mul_z w.(!off + i) a.(!off + i)) in
      let d = sum_block buf in
      acc := p16_add_z !acc (p16_mul_z (had_trib_corr_z k) d);
      off := !off + len
    end
  done;
  !acc

type qblk = { scale : int; qs : m32_elem array; corr : int array }

let quant_rot b rot =
  let n = Array.length rot in
  let scale = max_r_arr rot in
  let qs = Array.init n (fun i -> m32_quant_elem b scale rot.(i)) in
  let res = Array.init n (fun i -> p16_sub_z rot.(i) (m32_dequant_elem b scale qs.(i))) in
  let cs = max_r_arr res in
  let corr = Array.init n (fun i -> m32_dequant_elem 7 cs (m32_quant_elem 7 cs res.(i))) in
  { scale; qs; corr }

let pack_act b a = quant_rot b (block_rot a)

let mixed_dot bw ba wb ab =
  let n = Array.length wb.qs in
  let rel = ref 0 in
  let off = ref 0 in
  for k = 5 downto 0 do
    if (n lsr k) land 1 <> 0 then begin
      let len = 1 lsl k in
      let buf = Array.init len (fun i -> m32_mixed_rel_prod bw ba wb.qs.(!off + i) ab.qs.(!off + i)) in
      let s = sum_block buf in
      rel := p16_add_z !rel (p16_mul_z (had_trib_corr_z k) s);
      off := !off + len
    end
  done;
  let main_d = p16_mul_z (p16_mul_z wb.scale ab.scale) !rel in
  let wh = Array.init n (fun i -> m32_dequant_elem bw wb.scale wb.qs.(i)) in
  let ah = Array.init n (fun i -> m32_dequant_elem ba ab.scale ab.qs.(i)) in
  let c1 = parseval_dot wh ab.corr in
  let c2 = parseval_dot wb.corr ah in
  let c3 = parseval_dot wb.corr ab.corr in
  p16_add_z main_d (p16_add_z (p16_add_z c1 c2) c3)

let rot_coeffs b q =
  Array.init (Array.length q.qs) (fun i ->
    p16_add_z (m32_dequant_elem b q.scale q.qs.(i)) q.corr.(i))

let vk_rmsnorm eps g x =
  let n = Array.length x in
  let s = Array.fold_left (fun acc xi -> p16_add_z acc (p16_mul_z xi xi)) 0 x in
  let irms = p16_rsqrt (p16_add_z (if n = 0 then 0 else p16_div_z s (p16_of_pos_int_z n)) eps) in
  Array.init n (fun i -> p16_mul_z g.(i) (p16_mul_z x.(i) irms))

let vk_layernorm eps g b x =
  let n = Array.length x in
  let s = Array.fold_left p16_add_z 0 x in
  let mu = if n = 0 then 0 else p16_div_z s (p16_of_pos_int_z n) in
  let vs = Array.fold_left (fun acc xi -> let xc = p16_sub_z xi mu in p16_add_z acc (p16_mul_z xc xc)) 0 x in
  let istd = p16_rsqrt (p16_add_z (if n = 0 then 0 else p16_div_z vs (p16_of_pos_int_z n)) eps) in
  Array.init n (fun i -> p16_add_z b.(i) (p16_mul_z g.(i) (p16_mul_z (p16_sub_z x.(i) mu) istd)))

let vk_softmax x =
  let n = Array.length x in
  let mx = ref x.(0) in
  for i = 1 to n - 1 do
    if p16_le_signed !mx x.(i) then mx := x.(i)
  done;
  let ex = Array.map (fun xi -> p16_exp_z (p16_sub_z xi !mx)) x in
  let s = Array.fold_left p16_add_z 0 ex in
  Array.map (fun ei -> p16_div_z ei s) ex

let vk_rope angles x =
  let n = Array.length x in
  let out = Array.copy x in
  let i = ref 0 in
  while !i + 1 < n do
    let c = angles.(!i) and s = angles.(!i + 1) in
    let x0 = x.(!i) and x1 = x.(!i + 1) in
    out.(!i) <- p16_sub_z (p16_mul_z x0 c) (p16_mul_z x1 s);
    out.(!i + 1) <- p16_add_z (p16_mul_z x0 s) (p16_mul_z x1 c);
    i := !i + 2
  done;
  out

let run_mixed_gemv bw ba w a =
  let flat = Array.concat (Array.to_list w) in
  let s_t = p16_add_z (max_r_arr flat) one16 in
  let ab = pack_act ba a in
  Array.map (fun row ->
    let r1 = Array.map (fun x -> p16_div_z x s_t) row in
    let s_r = p16_add_z (max_r_arr r1) one16 in
    let r2 = Array.map (fun x -> p16_div_z x s_r) r1 in
    let wb = pack_act bw r2 in
    p16_mul_z (p16_mul_z s_t s_r) (mixed_dot bw ba wb ab)
  ) w

let emit_u16_arr oc name arr =
  Printf.fprintf oc "static const uint16_t %s[%d] = {\n    " name (Array.length arr);
  Array.iteri (fun i v ->
    if i > 0 then begin
      if i mod 12 = 0 then output_string oc ",\n    "
      else output_string oc ", "
    end;
    Printf.fprintf oc "%d" v
  ) arr;
  output_string oc ",\n};\n\n"

let () =
  if Array.length Sys.argv <> 2 then begin
    Printf.eprintf "Usage: %s <output_tv.h>\n" Sys.argv.(0);
    exit 2
  end;
  let oc = open_out Sys.argv.(1) in
  output_string oc
"// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF.
// AUTO-GENERATED by docs/ptlf-spec/emit_ocaml_c.sh via native OCaml Ptlf_extracted. Do not edit.
#pragma once

#include <stdint.h>

";
  let pair_a = [| 0; 1; 16384; 16640; 16896; 16128; 49152; 49408; 16500; 16200; 24576; 32767; 49268; 57344 |] in
  let pair_b = [| 0; 16384; 16640; 49152; 16385; 16640; 16128; 49153; 8192; 24575; 1; 32767; 16500; 49268 |] in
  emit_u16_arr oc "ptlf_tv_pair_a" pair_a;
  emit_u16_arr oc "ptlf_tv_pair_b" pair_b;
  emit_u16_arr oc "ptlf_tv_add" (Array.map2 p16_add_z pair_a pair_b);
  emit_u16_arr oc "ptlf_tv_sub" (Array.map2 p16_sub_z pair_a pair_b);
  emit_u16_arr oc "ptlf_tv_mul" (Array.map2 p16_mul_z pair_a pair_b);
  emit_u16_arr oc "ptlf_tv_div" (Array.map2 p16_div_z pair_a pair_b);

  let u_in = [| 0; 1; 8192; 16128; 16128; 16384; 16385; 16640; 16896; 20000; 32767; 32768; 32769; 49152; 49408; 65535 |] in
  emit_u16_arr oc "ptlf_tv_u_in" u_in;
  emit_u16_arr oc "ptlf_tv_exp" (Array.map p16_exp_z u_in);
  emit_u16_arr oc "ptlf_tv_sig" (Array.map p16_sig_z u_in);
  emit_u16_arr oc "ptlf_tv_silu" (Array.map p16_silu_z u_in);

  let w = [|
    [| one16; t1; sign16 + one16; 0; t2 |];
    [| one16; 0; one16; one16; sign16 + one16 |]
  |] in
  let a1 = [| one16; one16; one16; one16; one16 |] in
  let a2 = [| t1; 0; one16; sign16 + one16; one16 |] in
  let gemv1 = run_mixed_gemv 4 7 w a1 in
  let gemv2 = run_mixed_gemv 4 5 w a2 in
  emit_u16_arr oc "ptlf_tv_gemv" gemv1;
  emit_u16_arr oc "ptlf_tv_gemm" [| gemv1.(0); gemv2.(0); gemv1.(1); gemv2.(1) |];

  let vec_x = [| 16384; 49152; 0; 16640 |] in
  let vec_g = [| 16384; 16384; 16384; 16384 |] in
  let vec_b = [| 0; 0; 0; 0 |] in
  emit_u16_arr oc "ptlf_tv_vec_x" vec_x;
  emit_u16_arr oc "ptlf_tv_vec_g" vec_g;
  emit_u16_arr oc "ptlf_tv_vec_b" vec_b;
  emit_u16_arr oc "ptlf_tv_rms" (vk_rmsnorm 1 vec_g vec_x);
  emit_u16_arr oc "ptlf_tv_ln" (vk_layernorm 1 vec_g vec_b vec_x);
  emit_u16_arr oc "ptlf_tv_smax" (vk_softmax vec_x);
  emit_u16_arr oc "ptlf_tv_rope" (vk_rope [| one16; 0; one16; 0 |] vec_x);

  let m7_x = pack_act 7 [| one16; sign16 + one16 |] in
  let m7_d = mixed_dot 7 7 m7_x m7_x in
  let m7_rms = p16_rsqrt (p16_add_z (p16_div_z m7_d (p16_of_pos_int_z 2)) 1) in
  emit_u16_arr oc "ptlf_tv_m7_s" [| m7_d; m7_rms |];

  let i2_raw = [| [| one16; 0 |]; [| 0; one16 |] |] in
  let s_t_i2 = p16_add_z one16 one16 in
  let w_i2 = Array.map (fun row ->
    let r1 = Array.map (fun x -> p16_div_z x s_t_i2) row in
    let s_r = p16_add_z (max_r_arr r1) one16 in
    let r2 = Array.map (fun x -> p16_div_z x s_r) r1 in
    (pack_act 7 r2, p16_mul_z s_t_i2 s_r)
  ) i2_raw in
  let sw_ffn = Array.init 2 (fun r ->
    let (wb, sr) = w_i2.(r) in
    let mm = p16_mul_z m7_rms (p16_mul_z sr (mixed_dot 7 7 wb m7_x)) in
    p16_swiglu_z mm mm
  ) in
  let m7_a = pack_act 7 sw_ffn in
  let down_in = Array.init 2 (fun r ->
    let (wb, sr) = w_i2.(r) in
    p16_mul_z sr (mixed_dot 7 7 wb m7_a)
  ) in
  let m7_down = pack_act 7 down_in in
  let rx = rot_coeffs 7 m7_x and ry = rot_coeffs 7 m7_down in
  let m7_ffn_out = quant_rot 7 (Array.map2 p16_add_z rx ry) in
  emit_u16_arr oc "ptlf_tv_ffn_rot" (rot_coeffs 7 m7_ffn_out);

  let qkv_raw = Array.init 2 (fun r ->
    let (wb, sr) = w_i2.(r) in
    p16_mul_z m7_rms (p16_mul_z sr (mixed_dot 7 7 wb m7_x))
  ) in
  let q_rp = vk_rope [| one16; 0 |] qkv_raw in
  let m7_q = pack_act 7 q_rp in
  let m7_k = pack_act 7 q_rp in
  let m7_v = pack_act 7 qkv_raw in
  let sm = vk_softmax [| p16_mul_z one16 (mixed_dot 7 7 m7_q m7_k) |] in
  let rv = rot_coeffs 7 m7_v in
  let m7_attn_out = quant_rot 7 (Array.map (fun x -> p16_mul_z sm.(0) x) rv) in
  emit_u16_arr oc "ptlf_tv_attn_rot" (rot_coeffs 7 m7_attn_out);

  let bpw = [|
    ptlf_select_bpw_z 5 1 0;
    ptlf_select_bpw_z 5 3 1;
    ptlf_select_bpw_z 5 2 2;
    ptlf_select_bpw_z 5 2 3;
    ptlf_select_bpw_z 5 2 4;
    ptlf_select_bpw_z 5 2 5;
    ptlf_select_bpw_z 5 2 6;
    ptlf_select_bpw_z 5 2 7;
    ptlf_select_bpw_z 3 2 7;
    ptlf_select_bpw_z 9 2 7;
  |] in
  emit_u16_arr oc "ptlf_tv_load_bpw" bpw;
  close_out oc;
  Printf.printf "emit_tv_ocaml: emitted %s from native Ptlf_extracted\n" Sys.argv.(1)
