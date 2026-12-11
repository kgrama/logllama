(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* mir.ml -- Typed Machine Intermediate Representation for PTLF.         *)
(*                                                                       *)
(* Target-independent 3-address SSA/CFG IR shared across x86_64          *)
(* (scalar/AVX2/AVX-512/AMX) and AArch64 (NEON/dotprod/i8mm) backends.   *)
(* ===================================================================== *)

type ty =
  | TVoid
  | TI32
  | TI64
  | TPtr
  | TStruct of string
  | TV16
  | TV32
  | TB256

type struct_def = {
  sd_name   : string;
  sd_fields : (string * ty) list;
}

type unop =
  | UNeg
  | UNotBool
  | UAbs
  | UZToNat

type binop =
  | BAdd
  | BSub
  | BMul
  | BZDiv
  | BZMod
  | BZPow
  | BMin
  | BMax
  | BAnd
  | BOr
  | BXor
  | BAsr
  | BLsl
  | BTestBit
  | BU32Add
  | BU32Sub
  | BU32Mul
  | BU32Shr
  | BU32Div
  | BU32Mod
  | BCmpEq
  | BCmpNe
  | BCmpLt
  | BCmpLe
  | BCmpGt
  | BCmpGe

type v16_op =
  | V16Set1
  | V16And | V16Or | V16Xor | V16AndNot
  | V16AddsU16 | V16SubsU16 | V16MinU16 | V16MaxU16
  | V16Add | V16Sub | V16MulLo | V16MulHiU16 | V16MulHrsS16
  | V16AbsS16 | V16SignS16
  | V16CmpEq | V16CmpGtS
  | V16LutLog1p | V16LutLog1m

type v16_imm_op =
  | V16Slli
  | V16Srli

type v32_op =
  | V32Set1
  | V32Add | V32UAdd | V32Sub | V32MulLo
  | V32And | V32Or | V32Xor
  | V32Min | V32Max | V32Abs
  | V32CmpEq | V32CmpGt
  | V32Select

type v32_imm_op =
  | V32Srai
  | V32Srli
  | V32Slli

type vreg = int
type label = int

type binop64 =
  | B64Add | B64Sub | B64Mul | B64UDiv | B64URem
  | B64And | B64Or  | B64Xor | B64Shl  | B64Shr
  | B64CmpEq | B64CmpNe | B64CmpULt | B64CmpULe | B64CmpUGt | B64CmpUGe

type mem_width =
  | WU8 | WI8 | WU16 | WI16 | WI32 | WI64

type instr =
  | IConstI32   of vreg * int
  | IConstI64   of vreg * int64
  | ILeaSym     of vreg * string
  | IAlloca     of vreg * int
  | IMov        of vreg * vreg
  | II32ToI64S  of vreg * vreg
  | II32ToI64Z  of vreg * vreg
  | II64ToI32   of vreg * vreg
  | IUnop       of vreg * unop * vreg
  | IBinop      of vreg * binop * vreg * vreg
  | IBinop64    of vreg * binop64 * vreg * vreg
  | IPtrAdd     of vreg * vreg * vreg
  | ILoad       of vreg * mem_width * vreg * int
  | IStore      of mem_width * vreg * int * vreg
  | INth        of vreg * vreg * string * int * vreg
  | IStructMake of vreg * string * vreg list
  | IStructGet  of vreg * vreg * string * int
  | ICall       of vreg * string * vreg list
  | ICallVoid   of string * vreg list
  | IV16Op      of vreg * v16_op * vreg list
  | IV16Imm     of vreg * v16_imm_op * vreg * int
  | IV16Lanes   of vreg
  | IV16LoadU   of vreg * vreg
  | IV16LoadU8  of vreg * vreg
  | IV16StoreU  of vreg * vreg
  | IV16HMaxU16 of vreg * vreg
  | IV32Op      of vreg * v32_op * vreg list
  | IV32Imm     of vreg * v32_imm_op * vreg * int
  | IV32Lanes   of vreg
  | IV32LoadU   of vreg * vreg
  | IV32StoreU  of vreg * vreg
  | IB8ShiftImm of vreg * v32_imm_op * vreg * int
  | IB256LoadU  of vreg * vreg
  | IB256StoreU of vreg * vreg

type term =
  | TRet of vreg
  | TRetVoid
  | TJmp of label
  | TBr  of vreg * label * label

type block = {
  b_label  : label;
  b_instrs : instr list;
  b_term   : term;
}

type func = {
  fn_name   : string;
  fn_params : (string * ty) list;
  fn_ret    : ty;
  fn_vregs  : (vreg, ty) Hashtbl.t;
  fn_blocks : block list;
}

type rodata_table = {
  rt_name : string;
  rt_vals : int list;
}

type rodata_string = {
  rs_name : string;
  rs_val  : string;
}

type program = {
  p_structs : struct_def list;
  p_tables  : rodata_table list;
  p_strings : rodata_string list;
  p_funcs   : func list;
}

(* Recursive struct size in bytes (all fields are 4-byte aligned TI32 or nested structs) *)
let rec ty_size (structs : (string, struct_def) Hashtbl.t) = function
  | TVoid -> 0
  | TI32 -> 4
  | TI64 -> 8
  | TPtr -> 8
  | TV16 -> 32 (* AVX2 default; backend overrides for AVX-512 / NEON *)
  | TV32 -> 32
  | TB256 -> 32
  | TStruct name ->
    let sd = match Hashtbl.find_opt structs name with
      | Some s -> s
      | None -> failwith ("ty_size: unknown struct: " ^ name)
    in
    List.fold_left (fun acc (_, ft) -> acc + ty_size structs ft) 0 sd.sd_fields

let field_offset (structs : (string, struct_def) Hashtbl.t) (sname : string) (fidx : int) : int =
  let sd = Hashtbl.find structs sname in
  let rec go i off = function
    | [] -> failwith ("field_offset out of range for " ^ sname)
    | (_, ft) :: rest ->
      if i = fidx then off
      else go (i + 1) (off + ty_size structs ft) rest
  in
  go 0 0 sd.sd_fields
