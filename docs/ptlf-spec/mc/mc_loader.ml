(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* mc_loader.ml -- Direct-MC MIR definitions for ptlf_loader runtime.    *)
(* ===================================================================== *)

open Mir
open Mc_lemmas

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

let loader_funcs () : func list = [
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
]
