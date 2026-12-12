(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_mc.ml -- Direct Rocq-extracted OCaml -> ELF64 machine code CLI.  *)
(*                                                                       *)
(* Targets:                                                              *)
(*   x86_64-avx2       : SysV AMD64 scalar + AVX2                        *)
(*   x86_64-avx512-amx : SysV AMD64 scalar + AVX-512F/BW/VL + VNNI + AMX *)
(*   aarch64-neon      : AAPCS64 scalar + NEON                           *)
(*   aarch64-i8mm      : AAPCS64 scalar + NEON + dotprod + i8mm          *)
(* ===================================================================== *)

let () =
  if Array.length Sys.argv < 5 then begin
    Printf.eprintf "Usage: %s <target:x86_64-avx2|x86_64-avx512-amx|aarch64-neon|aarch64-i8mm> <input.mli> <input.ml> <out.o> [out_abi.h]\n" Sys.argv.(0);
    exit 2
  end;
  let target   = Sys.argv.(1) in
  let mli_path = Sys.argv.(2) in
  let ml_path  = Sys.argv.(3) in
  let out_obj  = Sys.argv.(4) in
  let out_hdr  = if Array.length Sys.argv >= 6 then Some Sys.argv.(5) else None in
  let out_lem  = if Array.length Sys.argv >= 7 then Some Sys.argv.(6) else None in

  let base_prog = Frontend_ast.parse_program ~mli_path ~ml_path in
  let prog = Opt_mir.optimize_program {
    base_prog with
    p_strings = base_prog.p_strings @ Mc_loader.loader_strings;
    p_funcs   = base_prog.p_funcs @ Mc_block_isa.block_isa_funcs () @ Mc_lemmas.lemmas_funcs () @ Mc_loader.loader_funcs () @ Mc_simd.simd_funcs () @ Mc_simd_quant.simd_quant_funcs () @ Mc_simd_gemm.simd_gemm_funcs () @ Mc_simd_tiles.simd_tiles_funcs () @ Mc_train.train_funcs () @ Mc_graph.graph_funcs () @ Mc_diffusion.diffusion_funcs () @ Mc_oracle.oracle_funcs () @ Mc_ffn.ffn_funcs () @ Mc_graph_fused.graph_fused_funcs () @ Mc_attn.attn_funcs ();
  } in
  let n_funcs =
    match target with
    | "x86_64-avx2"       -> Enc_x86_64.compile_program ~isa:AVX2 prog out_obj
    | "x86_64-avx512-amx" -> Enc_x86_64.compile_program ~isa:AVX512_AMX prog out_obj
    | "aarch64-neon"      -> Enc_aarch64.compile_program ~isa:NEON prog out_obj
    | "aarch64-i8mm"      -> Enc_aarch64.compile_program ~isa:NEON_I8MM prog out_obj
    | _ -> failwith ("unknown target: " ^ target)
  in
  Printf.printf "ptlf_mc [%s]: emitted %d functions + %d rodata tables directly to %s\n"
    target n_funcs (List.length prog.p_tables) out_obj;
  (match out_hdr with
   | Some h ->
     Abi_header.emit_extracted_abi_header base_prog h;
     Printf.printf "ptlf_mc: emitted declaration-only ABI header %s\n" h
   | None -> ());
  (match out_lem with
   | Some h ->
     Abi_header.emit_lemmas_abi_header h;
     Printf.printf "ptlf_mc: emitted declaration-only lemmas ABI header %s\n" h
   | None -> ())
