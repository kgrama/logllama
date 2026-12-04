(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_extract.v -- Extract proved PTLF integer functions to OCaml.     *)
(*                                                                       *)
(* Zero hand-written C-AST: every emitted function comes directly from   *)
(* its formally proved Rocq definition via Stdlib Extraction.            *)
(* ===================================================================== *)

From Stdlib Require Import ZArith Extraction ExtrOcamlBasic ExtrOcamlNatInt ExtrOcamlZInt.
From PTLF Require Import ptlf_amx_epilogue ptlf16 ptlf_ops ptlf_mformats ptlf_kernels.

Extraction Language OCaml.

(* Map Z bitwise/shift ops directly to OCaml int ops (exact for proved int32 bounds). *)
Extract Inlined Constant Z.shiftr => "(asr)".
Extract Inlined Constant Z.shiftl => "(lsl)".
Extract Inlined Constant Z.land   => "(land)".
Extract Inlined Constant Z.lor    => "(lor)".
Extract Inlined Constant Z.lxor   => "(lxor)".
Extract Inlined Constant Z.abs    => "abs".
Extract Inlined Constant Z.max    => "max".
Extract Inlined Constant Z.min    => "min".
Extract Inlined Constant Z.eqb    => "(=)".
Extract Inlined Constant Z.ltb    => "(<)".
Extract Inlined Constant Z.leb    => "(<=)".
Extract Inlined Constant Z.gtb    => "(>)".
Extract Inlined Constant Z.geb    => "(>=)".
Extract Inlined Constant Z.add    => "(+)".
Extract Inlined Constant Z.sub    => "(-)".
Extract Inlined Constant Z.mul    => "( * )".
Extract Inlined Constant Z.opp    => "(~-)".
Extract Inlined Constant Z.b2z    => "(fun b -> if b then 1 else 0)".
Extract Inlined Constant Z.to_nat => "(fun z -> if z <= 0 then 0 else z)".
Extract Inlined Constant Bool.eqb => "(=)".
Extract Inlined Constant xorb     => "(<>)".
Extract Constant Z.div => "fun a b -> if b = 0 then 0 else let q = a / b in if (a < 0) <> (b < 0) && a mod b <> 0 then q - 1 else q".
Extract Constant Z.modulo => "fun a b -> if b = 0 then 0 else let r = a mod b in if r <> 0 && (r < 0) <> (b < 0) then r + b else r".
Extract Inlined Constant Z.testbit => "(fun a n -> ((a asr n) land 1) <> 0)".
Extract Constant Z.pow => "fun b e -> if e < 0 then 0 else let rec go acc x n = if n = 0 then acc else go (if n land 1 <> 0 then acc * x else acc) (x * x) (n lsr 1) in go 1 b e".

Extraction "ptlf_extracted.ml"
  (* Core PTLF16 proved integer primitives *)
  code_r
  code_neg
  p16_q
  p16_k
  p16_neg
  p16_relu
  p16_le_signed
  p16_max_signed
  p16_shift_rung
  p16_add
  p16_sub
  (* Exact log-domain M-format quant/dequant/mixed-product & Hadamard corr *)
  m32_levels
  m32_stride
  m32_t2_pow
  m32_quant_elem
  m32_dequant_elem
  m32_mixed_rel_prod
  had_trib_exp
  had_trib_corr_code
  (* Proved gather-free epilogue & accumulator primitives *)
  p16_mul_r_z
  mant_poly3
  scale_down_binexp
  inv_q_binexp
  acc_norm1
  acc_merge_vec_step
  transpose4x4_hsum
  rot32_quant_rec
  rot32_quant_mag
  hmodes_corr_k.
