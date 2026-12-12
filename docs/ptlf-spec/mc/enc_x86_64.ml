(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* enc_x86_64.ml -- Direct x86-64 scalar + AVX2 binary encoder.          *)
(*                                                                       *)
(* Emits raw machine code bytes + ELF64 relocations directly from MIR    *)
(* (SysV AMD64 ABI, zero C compiler, zero assembler).                    *)
(* ===================================================================== *)

open Mir
open Elf64

type x86_isa =
  | AVX2
  | AVX512_AMX

(* x86-64 GPR indices *)
let rax = 0 and rcx = 1 and rdx = 2 and rbx = 3
let rsp = 4 and rbp = 5 and rsi = 6 and rdi = 7
let r8 = 8 and r9 = 9 and r10 = 10 and r11 = 11

let arg_gprs = [| rdi; rsi; rdx; rcx; r8; r9 |]

(* Assembler buffer with local labels & branch patching *)
type patch = {
  p_off : int;
  p_lbl : int;
}

type asm = {
  code   : Buffer.t;
  relocs : reloc list ref;
  labels : (int, int) Hashtbl.t;
  patches: patch list ref;
  next_l : int ref;
}

let create_asm () =
  { code = Buffer.create 4096;
    relocs = ref [];
    labels = Hashtbl.create 64;
    patches = ref [];
    next_l = ref 100000 }

let cur_off a = Buffer.length a.code
let fresh_lbl a = let l = !(a.next_l) in incr a.next_l; l
let bind_lbl a l = Hashtbl.replace a.labels l (cur_off a)

let emit_u8 a b = Buffer.add_char a.code (Char.chr (b land 0xff))
let emit_u32 a v =
  emit_u8 a v;
  emit_u8 a (v lsr 8);
  emit_u8 a (v lsr 16);
  emit_u8 a (v lsr 24)

let emit_i32 a v = emit_u32 a v

let rex a ~w ~r ~x ~b =
  let v = 0x40 lor ((w land 1) lsl 3) lor ((r land 1) lsl 2) lor ((x land 1) lsl 1) lor (b land 1) in
  if v <> 0x40 then emit_u8 a v

let modrm a ~md ~reg ~rm =
  emit_u8 a (((md land 3) lsl 6) lor ((reg land 7) lsl 3) lor (rm land 7))

let sib a ~scale ~index ~base =
  emit_u8 a (((scale land 3) lsl 6) lor ((index land 7) lsl 3) lor (base land 7))

(* Emit [base + disp32] ModRM (+ SIB if base = rsp/r12) *)
let emit_mem_disp32 a ~reg ~base ~disp =
  if (base land 7) = 4 then begin
    modrm a ~md:2 ~reg ~rm:4;
    sib a ~scale:0 ~index:4 ~base
  end else begin
    modrm a ~md:2 ~reg ~rm:base
  end;
  emit_i32 a disp

(* Emit [rbp + disp32] *)
let emit_rbp_mem a ~reg ~disp = emit_mem_disp32 a ~reg ~base:rbp ~disp

(* ---- Core x86-64 scalar instructions ---- *)

let push_r64 a r =
  if r >= 8 then rex a ~w:0 ~r:0 ~x:0 ~b:1;
  emit_u8 a (0x50 + (r land 7))

let pop_r64 a r =
  if r >= 8 then rex a ~w:0 ~r:0 ~x:0 ~b:1;
  emit_u8 a (0x58 + (r land 7))

let ret a = emit_u8 a 0xC3

let mov_r64_r64 a dst src =
  rex a ~w:1 ~r:(src lsr 3) ~x:0 ~b:(dst lsr 3);
  emit_u8 a 0x89;
  modrm a ~md:3 ~reg:src ~rm:dst

let mov_r32_r32 a dst src =
  rex a ~w:0 ~r:(src lsr 3) ~x:0 ~b:(dst lsr 3);
  emit_u8 a 0x89;
  modrm a ~md:3 ~reg:src ~rm:dst

let mov_r64_imm64 a dst (imm : int64) =
  rex a ~w:1 ~r:0 ~x:0 ~b:(dst lsr 3);
  emit_u8 a (0xB8 + (dst land 7));
  for i = 0 to 7 do
    emit_u8 a (Int64.to_int (Int64.logand (Int64.shift_right_logical imm (i * 8)) 0xffL))
  done

let movzx_r32_m8 a dst ~base ~disp =
  rex a ~w:0 ~r:(dst lsr 3) ~x:0 ~b:(base lsr 3);
  emit_u8 a 0x0F; emit_u8 a 0xB6;
  emit_mem_disp32 a ~reg:dst ~base ~disp

let movsx_r32_m8 a dst ~base ~disp =
  rex a ~w:0 ~r:(dst lsr 3) ~x:0 ~b:(base lsr 3);
  emit_u8 a 0x0F; emit_u8 a 0xBE;
  emit_mem_disp32 a ~reg:dst ~base ~disp

let movzx_r32_m16 a dst ~base ~disp =
  rex a ~w:0 ~r:(dst lsr 3) ~x:0 ~b:(base lsr 3);
  emit_u8 a 0x0F; emit_u8 a 0xB7;
  emit_mem_disp32 a ~reg:dst ~base ~disp

let movsx_r32_m16 a dst ~base ~disp =
  rex a ~w:0 ~r:(dst lsr 3) ~x:0 ~b:(base lsr 3);
  emit_u8 a 0x0F; emit_u8 a 0xBF;
  emit_mem_disp32 a ~reg:dst ~base ~disp
let mov_mem_r16 a ~base ~disp src =
  emit_u8 a 0x66;
  if src >= 8 || base >= 8 then rex a ~w:0 ~r:(src lsr 3) ~x:0 ~b:(base lsr 3);
  emit_u8 a 0x89;
  emit_mem_disp32 a ~reg:src ~base ~disp
let test_r32_imm32 a dst imm =
  if dst >= 8 then rex a ~w:0 ~r:0 ~x:0 ~b:(dst lsr 3);
  emit_u8 a 0xF7;
  modrm a ~md:3 ~reg:0 ~rm:dst;
  emit_i32 a imm
let test_r64_r64 a d s =
  rex a ~w:1 ~r:(s lsr 3) ~x:0 ~b:(d lsr 3);
  emit_u8 a 0x85;
  modrm a ~md:3 ~reg:s ~rm:d

let mov_m8_r8 a ~base ~disp src =
  let v = 0x40 lor (((src lsr 3) land 1) lsl 2) lor ((base lsr 3) land 1) in
  if v <> 0x40 || src >= 4 then emit_u8 a v;
  emit_u8 a 0x88;
  emit_mem_disp32 a ~reg:src ~base ~disp

let mov_m16_r16 a ~base ~disp src =
  emit_u8 a 0x66;
  rex a ~w:0 ~r:(src lsr 3) ~x:0 ~b:(base lsr 3);
  emit_u8 a 0x89;
  emit_mem_disp32 a ~reg:src ~base ~disp

let alu_r64_r64 a opcode dst src =
  rex a ~w:1 ~r:(src lsr 3) ~x:0 ~b:(dst lsr 3);
  emit_u8 a opcode;
  modrm a ~md:3 ~reg:src ~rm:dst

let add_r64_r64 a d s = alu_r64_r64 a 0x01 d s
let sub_r64_r64 a d s = alu_r64_r64 a 0x29 d s
let and_r64_r64 a d s = alu_r64_r64 a 0x21 d s
let xor_r64_r64 a d s = alu_r64_r64 a 0x31 d s
let cmp_r64_r64 a d s = alu_r64_r64 a 0x39 d s

let imul_r64_r64 a dst src =
  rex a ~w:1 ~r:(dst lsr 3) ~x:0 ~b:(src lsr 3);
  emit_u8 a 0x0F; emit_u8 a 0xAF;
  modrm a ~md:3 ~reg:dst ~rm:src

let div_r64 a src =
  rex a ~w:1 ~r:0 ~x:0 ~b:(src lsr 3);
  emit_u8 a 0xF7;
  modrm a ~md:3 ~reg:6 ~rm:src

let shl_r64_cl a dst =
  rex a ~w:1 ~r:0 ~x:0 ~b:(dst lsr 3);
  emit_u8 a 0xD3; modrm a ~md:3 ~reg:4 ~rm:dst

let shr_r64_cl a dst =
  rex a ~w:1 ~r:0 ~x:0 ~b:(dst lsr 3);
  emit_u8 a 0xD3; modrm a ~md:3 ~reg:5 ~rm:dst

let mov_r32_imm32 a dst imm =
  if dst >= 8 then rex a ~w:0 ~r:0 ~x:0 ~b:1;
  emit_u8 a (0xB8 + (dst land 7));
  emit_i32 a imm

let mov_r32_mem a dst ~base ~disp =
  rex a ~w:0 ~r:(dst lsr 3) ~x:0 ~b:(base lsr 3);
  emit_u8 a 0x8B;
  emit_mem_disp32 a ~reg:dst ~base ~disp

let mov_mem_r32 a ~base ~disp src =
  rex a ~w:0 ~r:(src lsr 3) ~x:0 ~b:(base lsr 3);
  emit_u8 a 0x89;
  emit_mem_disp32 a ~reg:src ~base ~disp

let mov_r64_mem a dst ~base ~disp =
  rex a ~w:1 ~r:(dst lsr 3) ~x:0 ~b:(base lsr 3);
  emit_u8 a 0x8B;
  emit_mem_disp32 a ~reg:dst ~base ~disp

let mov_mem_r64 a ~base ~disp src =
  rex a ~w:1 ~r:(src lsr 3) ~x:0 ~b:(base lsr 3);
  emit_u8 a 0x89;
  emit_mem_disp32 a ~reg:src ~base ~disp

let lea_r64_mem a dst ~base ~disp =
  rex a ~w:1 ~r:(dst lsr 3) ~x:0 ~b:(base lsr 3);
  emit_u8 a 0x8D;
  emit_mem_disp32 a ~reg:dst ~base ~disp

(* lea dst, [rip + sym] *)
let lea_r64_sym a dst sym =
  rex a ~w:1 ~r:(dst lsr 3) ~x:0 ~b:0;
  emit_u8 a 0x8D;
  modrm a ~md:0 ~reg:dst ~rm:5;
  let off = cur_off a in
  emit_i32 a 0;
  a.relocs := { r_offset = off; r_sym = sym; r_kind = R_X86_64_PC32; r_addend = -4 } :: !(a.relocs)

(* mov dst32, [base64 + idx64*4] *)
let mov_r32_indexed4 a dst ~base ~idx =
  rex a ~w:0 ~r:(dst lsr 3) ~x:(idx lsr 3) ~b:(base lsr 3);
  emit_u8 a 0x8B;
  if (base land 7) = 5 then begin
    modrm a ~md:1 ~reg:dst ~rm:4;
    sib a ~scale:2 ~index:idx ~base;
    emit_u8 a 0
  end else begin
    modrm a ~md:0 ~reg:dst ~rm:4;
    sib a ~scale:2 ~index:idx ~base
  end

let movsxd_r64_r32 a dst src =
  rex a ~w:1 ~r:(dst lsr 3) ~x:0 ~b:(src lsr 3);
  emit_u8 a 0x63;
  modrm a ~md:3 ~reg:dst ~rm:src

let sub_r64_imm32 a dst imm =
  rex a ~w:1 ~r:0 ~x:0 ~b:(dst lsr 3);
  emit_u8 a 0x81;
  modrm a ~md:3 ~reg:5 ~rm:dst;
  emit_i32 a imm

let add_r64_imm32 a dst imm =
  rex a ~w:1 ~r:0 ~x:0 ~b:(dst lsr 3);
  emit_u8 a 0x81;
  modrm a ~md:3 ~reg:0 ~rm:dst;
  emit_i32 a imm

let alu_r32_r32 a opcode dst src =
  rex a ~w:0 ~r:(src lsr 3) ~x:0 ~b:(dst lsr 3);
  emit_u8 a opcode;
  modrm a ~md:3 ~reg:src ~rm:dst

let add_r32_r32 a d s = alu_r32_r32 a 0x01 d s
let sub_r32_r32 a d s = alu_r32_r32 a 0x29 d s
let and_r32_r32 a d s = alu_r32_r32 a 0x21 d s
let or_r32_r32  a d s = alu_r32_r32 a 0x09 d s
let xor_r32_r32 a d s = alu_r32_r32 a 0x31 d s
let cmp_r32_r32 a d s = alu_r32_r32 a 0x39 d s
let test_r32_r32 a d s = alu_r32_r32 a 0x85 d s

let imul_r32_r32 a dst src =
  rex a ~w:0 ~r:(dst lsr 3) ~x:0 ~b:(src lsr 3);
  emit_u8 a 0x0F; emit_u8 a 0xAF;
  modrm a ~md:3 ~reg:dst ~rm:src

let neg_r32 a dst =
  rex a ~w:0 ~r:0 ~x:0 ~b:(dst lsr 3);
  emit_u8 a 0xF7;
  modrm a ~md:3 ~reg:3 ~rm:dst

let not_r32 a dst =
  rex a ~w:0 ~r:0 ~x:0 ~b:(dst lsr 3);
  emit_u8 a 0xF7;
  modrm a ~md:3 ~reg:2 ~rm:dst

let cdq a = emit_u8 a 0x99

let idiv_r32 a src =
  rex a ~w:0 ~r:0 ~x:0 ~b:(src lsr 3);
  emit_u8 a 0xF7;
  modrm a ~md:3 ~reg:7 ~rm:src

let div_r32 a src =
  rex a ~w:0 ~r:0 ~x:0 ~b:(src lsr 3);
  emit_u8 a 0xF7;
  modrm a ~md:3 ~reg:6 ~rm:src

let cmp_r32_imm32 a dst imm =
  rex a ~w:0 ~r:0 ~x:0 ~b:(dst lsr 3);
  emit_u8 a 0x81;
  modrm a ~md:3 ~reg:7 ~rm:dst;
  emit_i32 a imm

let and_r32_imm32 a dst imm =
  rex a ~w:0 ~r:0 ~x:0 ~b:(dst lsr 3);
  emit_u8 a 0x81;
  modrm a ~md:3 ~reg:4 ~rm:dst;
  emit_i32 a imm

let add_r32_imm32 a dst imm =
  rex a ~w:0 ~r:0 ~x:0 ~b:(dst lsr 3);
  emit_u8 a 0x81;
  modrm a ~md:3 ~reg:0 ~rm:dst;
  emit_i32 a imm

let sub_r32_imm32 a dst imm =
  rex a ~w:0 ~r:0 ~x:0 ~b:(dst lsr 3);
  emit_u8 a 0x81;
  modrm a ~md:3 ~reg:5 ~rm:dst;
  emit_i32 a imm

let shl_r32_cl a dst =
  rex a ~w:0 ~r:0 ~x:0 ~b:(dst lsr 3);
  emit_u8 a 0xD3; modrm a ~md:3 ~reg:4 ~rm:dst

let shr_r32_cl a dst =
  rex a ~w:0 ~r:0 ~x:0 ~b:(dst lsr 3);
  emit_u8 a 0xD3; modrm a ~md:3 ~reg:5 ~rm:dst

let sar_r32_cl a dst =
  rex a ~w:0 ~r:0 ~x:0 ~b:(dst lsr 3);
  emit_u8 a 0xD3; modrm a ~md:3 ~reg:7 ~rm:dst

let shr_r32_imm8 a dst imm =
  rex a ~w:0 ~r:0 ~x:0 ~b:(dst lsr 3);
  emit_u8 a 0xC1; modrm a ~md:3 ~reg:5 ~rm:dst; emit_u8 a imm

let sar_r32_imm8 a dst imm =
  rex a ~w:0 ~r:0 ~x:0 ~b:(dst lsr 3);
  emit_u8 a 0xC1; modrm a ~md:3 ~reg:7 ~rm:dst; emit_u8 a imm

let shl_r32_imm8 a dst imm =
  rex a ~w:0 ~r:0 ~x:0 ~b:(dst lsr 3);
  emit_u8 a 0xC1; modrm a ~md:3 ~reg:4 ~rm:dst; emit_u8 a imm

let cmp_r64_imm32 a dst imm =
  rex a ~w:1 ~r:0 ~x:0 ~b:(dst lsr 3);
  emit_u8 a 0x81; modrm a ~md:3 ~reg:7 ~rm:dst; emit_i32 a imm

let shl_r64_imm8 a dst imm =
  rex a ~w:1 ~r:0 ~x:0 ~b:(dst lsr 3);
  emit_u8 a 0xC1; modrm a ~md:3 ~reg:4 ~rm:dst; emit_u8 a imm

let shr_r64_imm8 a dst imm =
  rex a ~w:1 ~r:0 ~x:0 ~b:(dst lsr 3);
  emit_u8 a 0xC1; modrm a ~md:3 ~reg:5 ~rm:dst; emit_u8 a imm

let movsx_r32_r16 a dst src =
  rex a ~w:0 ~r:(dst lsr 3) ~x:0 ~b:(src lsr 3);
  emit_u8 a 0x0F; emit_u8 a 0xBF; modrm a ~md:3 ~reg:dst ~rm:src

let and_r64_imm32 a dst imm =
  rex a ~w:1 ~r:0 ~x:0 ~b:(dst lsr 3);
  emit_u8 a 0x81; modrm a ~md:3 ~reg:4 ~rm:dst; emit_i32 a imm

let imul_r32_imm32 a dst src imm =
  rex a ~w:0 ~r:(dst lsr 3) ~x:0 ~b:(src lsr 3);
  emit_u8 a 0x69; modrm a ~md:3 ~reg:dst ~rm:src; emit_i32 a imm

let imul_r64_imm32 a dst src imm =
  rex a ~w:1 ~r:(dst lsr 3) ~x:0 ~b:(src lsr 3);
  emit_u8 a 0x69; modrm a ~md:3 ~reg:dst ~rm:src; emit_i32 a imm

let or_r64_r64 a dst src =
  rex a ~w:1 ~r:(src lsr 3) ~x:0 ~b:(dst lsr 3);
  emit_u8 a 0x09; modrm a ~md:3 ~reg:src ~rm:dst

(* setcc al (cc: 0x94=e, 0x95=ne, 0x9C=l, 0x9E=le, 0x9F=g, 0x9D=ge, 0x92=b, 0x93=ae) *)
let setcc_al a cc =
  emit_u8 a 0x0F; emit_u8 a cc; modrm a ~md:3 ~reg:0 ~rm:rax

let movzx_r32_al a dst =
  rex a ~w:0 ~r:(dst lsr 3) ~x:0 ~b:0;
  emit_u8 a 0x0F; emit_u8 a 0xB6; modrm a ~md:3 ~reg:dst ~rm:rax

(* cmovcc r32, r32 (cc: 0x44=e, 0x45=ne, 0x4C=l, 0x4E=le, 0x4F=g, 0x4D=ge) *)
let cmovcc_r32 a cc dst src =
  rex a ~w:0 ~r:(dst lsr 3) ~x:0 ~b:(src lsr 3);
  emit_u8 a 0x0F; emit_u8 a cc; modrm a ~md:3 ~reg:dst ~rm:src

(* Jumps & calls *)
let jmp_lbl a l =
  emit_u8 a 0xE9;
  let off = cur_off a in
  emit_i32 a 0;
  a.patches := { p_off = off; p_lbl = l } :: !(a.patches)

(* jcc rel32 (cc: 0x84=je, 0x85=jne, 0x8C=jl, 0x8E=jle, 0x8F=jg, 0x8D=jge, 0x82=jb, 0x83=jae) *)
let jcc_lbl a cc l =
  emit_u8 a 0x0F; emit_u8 a cc;
  let off = cur_off a in
  emit_i32 a 0;
  a.patches := { p_off = off; p_lbl = l } :: !(a.patches)

let call_sym a sym =
  emit_u8 a 0xE8;
  let off = cur_off a in
  emit_i32 a 0;
  a.relocs := { r_offset = off; r_sym = sym; r_kind = R_X86_64_PLT32; r_addend = -4 } :: !(a.relocs)

let jmp_sym a sym =
  emit_u8 a 0xE9;
  let off = cur_off a in
  emit_i32 a 0;
  a.relocs := { r_offset = off; r_sym = sym; r_kind = R_X86_64_PLT32; r_addend = -4 } :: !(a.relocs)

(* ---- VEX 3-byte AVX2 instruction encoder ---- *)
(* mmmmm: 1=0F, 2=0F38, 3=0F3A; pp: 0=none, 1=66, 2=F3, 3=F2 *)
let vex3 a ~r ~x ~b ~mmmmm ~w ~vvvv ~l ~pp =
  emit_u8 a 0xC4;
  let b1 = (((lnot r) land 1) lsl 7) lor (((lnot x) land 1) lsl 6)
           lor (((lnot b) land 1) lsl 5) lor (mmmmm land 0x1f) in
  let b2 = ((w land 1) lsl 7) lor (((lnot vvvv) land 0xf) lsl 3)
           lor ((l land 1) lsl 2) lor (pp land 3) in
  emit_u8 a b1; emit_u8 a b2

let vex_rrr a ~mmmmm ~pp ~w ~l ~op ~dst ~src1 ~src2 =
  vex3 a ~r:(dst lsr 3) ~x:0 ~b:(src2 lsr 3) ~mmmmm ~w ~vvvv:src1 ~l ~pp;
  emit_u8 a op;
  modrm a ~md:3 ~reg:dst ~rm:src2

let vmovdqu_load a ymm ~base ~disp =
  vex3 a ~r:(ymm lsr 3) ~x:0 ~b:(base lsr 3) ~mmmmm:1 ~w:0 ~vvvv:0 ~l:1 ~pp:2;
  emit_u8 a 0x6F;
  emit_mem_disp32 a ~reg:ymm ~base ~disp

let vmovdqu_store a ~base ~disp ymm =
  vex3 a ~r:(ymm lsr 3) ~x:0 ~b:(base lsr 3) ~mmmmm:1 ~w:0 ~vvvv:0 ~l:1 ~pp:2;
  emit_u8 a 0x7F;
  emit_mem_disp32 a ~reg:ymm ~base ~disp

let vmovdqu_store_128 a ~base ~disp xmm =
  vex3 a ~r:(xmm lsr 3) ~x:0 ~b:(base lsr 3) ~mmmmm:1 ~w:0 ~vvvv:0 ~l:0 ~pp:2;
  emit_u8 a 0x7F;
  emit_mem_disp32 a ~reg:xmm ~base ~disp

let vmovq_load_xmm a xmm ~base ~disp =
  vex3 a ~r:(xmm lsr 3) ~x:0 ~b:(base lsr 3) ~mmmmm:1 ~w:0 ~vvvv:0 ~l:0 ~pp:2;
  emit_u8 a 0x7E;
  emit_mem_disp32 a ~reg:xmm ~base ~disp

let vmovd_xmm_r32 a xmm r32 =
  vex3 a ~r:(xmm lsr 3) ~x:0 ~b:(r32 lsr 3) ~mmmmm:1 ~w:0 ~vvvv:0 ~l:0 ~pp:1;
  emit_u8 a 0x6E;
  modrm a ~md:3 ~reg:xmm ~rm:r32

let vpbroadcastw a dst src = vex_rrr a ~mmmmm:2 ~pp:1 ~w:0 ~l:1 ~op:0x79 ~dst ~src1:0 ~src2:src
let vpbroadcastw_128 a dst src = vex_rrr a ~mmmmm:2 ~pp:1 ~w:0 ~l:0 ~op:0x79 ~dst ~src1:0 ~src2:src
let vpbroadcastw_mem_256 a ymm ~base ~disp =
  vex3 a ~r:(ymm lsr 3) ~x:0 ~b:(base lsr 3) ~mmmmm:2 ~w:0 ~vvvv:0 ~l:1 ~pp:1;
  emit_u8 a 0x79;
  emit_mem_disp32 a ~reg:ymm ~base ~disp
let vpbroadcastd a dst src = vex_rrr a ~mmmmm:2 ~pp:1 ~w:0 ~l:1 ~op:0x58 ~dst ~src1:0 ~src2:src
let vpmulhrsw_128 a d s1 s2 = vex_rrr a ~mmmmm:2 ~pp:1 ~w:0 ~l:0 ~op:0x0B ~dst:d ~src1:s1 ~src2:s2
let vpmovsxwd_128 a d s = vex_rrr a ~mmmmm:2 ~pp:1 ~w:0 ~l:0 ~op:0x23 ~dst:d ~src1:0 ~src2:s

let vpand     a d s1 s2 = vex_rrr a ~mmmmm:1 ~pp:1 ~w:0 ~l:1 ~op:0xDB ~dst:d ~src1:s1 ~src2:s2
let vpor      a d s1 s2 = vex_rrr a ~mmmmm:1 ~pp:1 ~w:0 ~l:1 ~op:0xEB ~dst:d ~src1:s1 ~src2:s2
let vpxor     a d s1 s2 = vex_rrr a ~mmmmm:1 ~pp:1 ~w:0 ~l:1 ~op:0xEF ~dst:d ~src1:s1 ~src2:s2
let vpandn    a d s1 s2 = vex_rrr a ~mmmmm:1 ~pp:1 ~w:0 ~l:1 ~op:0xDF ~dst:d ~src1:s1 ~src2:s2
let vpaddusw  a d s1 s2 = vex_rrr a ~mmmmm:1 ~pp:1 ~w:0 ~l:1 ~op:0xDD ~dst:d ~src1:s1 ~src2:s2
let vpsubusw  a d s1 s2 = vex_rrr a ~mmmmm:1 ~pp:1 ~w:0 ~l:1 ~op:0xD9 ~dst:d ~src1:s1 ~src2:s2
let vpminuw   a d s1 s2 = vex_rrr a ~mmmmm:2 ~pp:1 ~w:0 ~l:1 ~op:0x3A ~dst:d ~src1:s1 ~src2:s2
let vpmaxuw   a d s1 s2 = vex_rrr a ~mmmmm:2 ~pp:1 ~w:0 ~l:1 ~op:0x3E ~dst:d ~src1:s1 ~src2:s2
let vpaddw    a d s1 s2 = vex_rrr a ~mmmmm:1 ~pp:1 ~w:0 ~l:1 ~op:0xFD ~dst:d ~src1:s1 ~src2:s2
let vpsubw    a d s1 s2 = vex_rrr a ~mmmmm:1 ~pp:1 ~w:0 ~l:1 ~op:0xF9 ~dst:d ~src1:s1 ~src2:s2
let vpmullw   a d s1 s2 = vex_rrr a ~mmmmm:1 ~pp:1 ~w:0 ~l:1 ~op:0xD5 ~dst:d ~src1:s1 ~src2:s2
let vpmulhuw  a d s1 s2 = vex_rrr a ~mmmmm:1 ~pp:1 ~w:0 ~l:1 ~op:0xE4 ~dst:d ~src1:s1 ~src2:s2
let vpmulhrsw a d s1 s2 = vex_rrr a ~mmmmm:2 ~pp:1 ~w:0 ~l:1 ~op:0x0B ~dst:d ~src1:s1 ~src2:s2
let vpabsw    a d s     = vex_rrr a ~mmmmm:2 ~pp:1 ~w:0 ~l:1 ~op:0x1D ~dst:d ~src1:0 ~src2:s
let vpsignw   a d s1 s2 = vex_rrr a ~mmmmm:2 ~pp:1 ~w:0 ~l:1 ~op:0x09 ~dst:d ~src1:s1 ~src2:s2
let vpabsb    a d s     = vex_rrr a ~mmmmm:2 ~pp:1 ~w:0 ~l:1 ~op:0x1C ~dst:d ~src1:0 ~src2:s
let vpsignb   a d s1 s2 = vex_rrr a ~mmmmm:2 ~pp:1 ~w:0 ~l:1 ~op:0x08 ~dst:d ~src1:s1 ~src2:s2
let vpmaddubsw a d s1 s2 = vex_rrr a ~mmmmm:2 ~pp:1 ~w:0 ~l:1 ~op:0x04 ~dst:d ~src1:s1 ~src2:s2
let vpmaddwd  a d s1 s2 = vex_rrr a ~mmmmm:1 ~pp:1 ~w:0 ~l:1 ~op:0xF5 ~dst:d ~src1:s1 ~src2:s2
let vpsrad_xmm a d s1 cnt = vex_rrr a ~mmmmm:1 ~pp:1 ~w:0 ~l:1 ~op:0xE2 ~dst:d ~src1:s1 ~src2:cnt
let vpaddd_128 a d s1 s2 = vex_rrr a ~mmmmm:1 ~pp:1 ~w:0 ~l:0 ~op:0xFE ~dst:d ~src1:s1 ~src2:s2
let vpshufd_128 a d s imm =
  vex_rrr a ~mmmmm:1 ~pp:1 ~w:0 ~l:0 ~op:0x70 ~dst:d ~src1:0 ~src2:s;
  emit_u8 a imm
let vmovd_r32_xmm a dst src =
  vex3 a ~r:(src lsr 3) ~x:0 ~b:(dst lsr 3) ~mmmmm:1 ~w:0 ~vvvv:0 ~l:0 ~pp:1;
  emit_u8 a 0x7E;
  modrm a ~md:3 ~reg:src ~rm:dst
let vpcmpeqw  a d s1 s2 = vex_rrr a ~mmmmm:1 ~pp:1 ~w:0 ~l:1 ~op:0x75 ~dst:d ~src1:s1 ~src2:s2
let vpcmpgtw  a d s1 s2 = vex_rrr a ~mmmmm:1 ~pp:1 ~w:0 ~l:1 ~op:0x65 ~dst:d ~src1:s1 ~src2:s2

let vpaddd    a d s1 s2 = vex_rrr a ~mmmmm:1 ~pp:1 ~w:0 ~l:1 ~op:0xFE ~dst:d ~src1:s1 ~src2:s2
let vpsubd    a d s1 s2 = vex_rrr a ~mmmmm:1 ~pp:1 ~w:0 ~l:1 ~op:0xFA ~dst:d ~src1:s1 ~src2:s2
let vpmulld   a d s1 s2 = vex_rrr a ~mmmmm:2 ~pp:1 ~w:0 ~l:1 ~op:0x40 ~dst:d ~src1:s1 ~src2:s2
let vpminsd   a d s1 s2 = vex_rrr a ~mmmmm:2 ~pp:1 ~w:0 ~l:1 ~op:0x39 ~dst:d ~src1:s1 ~src2:s2
let vpmaxsd   a d s1 s2 = vex_rrr a ~mmmmm:2 ~pp:1 ~w:0 ~l:1 ~op:0x3D ~dst:d ~src1:s1 ~src2:s2
let vpabsd    a d s     = vex_rrr a ~mmmmm:2 ~pp:1 ~w:0 ~l:1 ~op:0x1E ~dst:d ~src1:0 ~src2:s
let vpcmpeqd  a d s1 s2 = vex_rrr a ~mmmmm:1 ~pp:1 ~w:0 ~l:1 ~op:0x76 ~dst:d ~src1:s1 ~src2:s2
let vpcmpgtd  a d s1 s2 = vex_rrr a ~mmmmm:1 ~pp:1 ~w:0 ~l:1 ~op:0x66 ~dst:d ~src1:s1 ~src2:s2

let vpblendvb a d s_false s_true mask =
  vex3 a ~r:(d lsr 3) ~x:0 ~b:(s_true lsr 3) ~mmmmm:3 ~w:0 ~vvvv:s_false ~l:1 ~pp:1;
  emit_u8 a 0x4C;
  modrm a ~md:3 ~reg:d ~rm:s_true;
  emit_u8 a ((mask land 0xf) lsl 4)

let vshift_imm a ~op ~ext dst src imm =
  vex3 a ~r:0 ~x:0 ~b:(src lsr 3) ~mmmmm:1 ~w:0 ~vvvv:dst ~l:1 ~pp:1;
  emit_u8 a op;
  modrm a ~md:3 ~reg:ext ~rm:src;
  emit_u8 a (imm land 0xff)

let vpsllw_imm a d s i = vshift_imm a ~op:0x71 ~ext:6 d s i
let vpsrlw_imm a d s i = vshift_imm a ~op:0x71 ~ext:2 d s i
let vpsrad_imm a d s i = vshift_imm a ~op:0x72 ~ext:4 d s i
let vpsrld_imm a d s i = vshift_imm a ~op:0x72 ~ext:2 d s i
let vpslld_imm a d s i = vshift_imm a ~op:0x72 ~ext:6 d s i

let vpmovzxbw_mem a dst ~base =
  vex3 a ~r:(dst lsr 3) ~x:0 ~b:(base lsr 3) ~mmmmm:2 ~w:0 ~vvvv:0 ~l:1 ~pp:1;
  emit_u8 a 0x30;
  emit_mem_disp32 a ~reg:dst ~base ~disp:0

let vpmovzxwd a dst src_xmm =
  vex_rrr a ~mmmmm:2 ~pp:1 ~w:0 ~l:1 ~op:0x33 ~dst ~src1:0 ~src2:src_xmm

let vextracti128 a dst_xmm src_ymm imm =
  vex3 a ~r:(src_ymm lsr 3) ~x:0 ~b:(dst_xmm lsr 3) ~mmmmm:3 ~w:0 ~vvvv:0 ~l:1 ~pp:1;
  emit_u8 a 0x39;
  modrm a ~md:3 ~reg:src_ymm ~rm:dst_xmm;
  emit_u8 a (imm land 1)

(* vpgatherdd dst, [base + idx*4], mask  (VEX.256.66.0F38.W0 90 /r) *)
let vpgatherdd a ~dst ~base ~idx ~mask =
  vex3 a ~r:(dst lsr 3) ~x:(idx lsr 3) ~b:(base lsr 3) ~mmmmm:2 ~w:0 ~vvvv:mask ~l:1 ~pp:1;
  emit_u8 a 0x90;
  if (base land 7) = 5 then begin
    modrm a ~md:1 ~reg:dst ~rm:4;
    sib a ~scale:2 ~index:idx ~base;
    emit_u8 a 0
  end else begin
    modrm a ~md:0 ~reg:dst ~rm:4;
    sib a ~scale:2 ~index:idx ~base
  end

let vpackusdw a d s1 s2 = vex_rrr a ~mmmmm:2 ~pp:1 ~w:0 ~l:1 ~op:0x2B ~dst:d ~src1:s1 ~src2:s2
let vpacksswb a d s1 s2 = vex_rrr a ~mmmmm:1 ~pp:1 ~w:0 ~l:1 ~op:0x63 ~dst:d ~src1:s1 ~src2:s2
let vpackssdw a d s1 s2 = vex_rrr a ~mmmmm:1 ~pp:1 ~w:0 ~l:1 ~op:0x6B ~dst:d ~src1:s1 ~src2:s2
let vpshufb   a d s1 s2 = vex_rrr a ~mmmmm:2 ~pp:1 ~w:0 ~l:1 ~op:0x00 ~dst:d ~src1:s1 ~src2:s2
let vpcmpeqb  a d s1 s2 = vex_rrr a ~mmmmm:1 ~pp:1 ~w:0 ~l:1 ~op:0x74 ~dst:d ~src1:s1 ~src2:s2
let vpmovsxwd a d s     = vex_rrr a ~mmmmm:2 ~pp:1 ~w:0 ~l:1 ~op:0x23 ~dst:d ~src1:0 ~src2:s
let vpmovsxbw a d s     = vex_rrr a ~mmmmm:2 ~pp:1 ~w:0 ~l:1 ~op:0x20 ~dst:d ~src1:0 ~src2:s
let vpmovzxbw a d s     = vex_rrr a ~mmmmm:2 ~pp:1 ~w:0 ~l:1 ~op:0x30 ~dst:d ~src1:0 ~src2:s
let vpbroadcastb a d s  = vex_rrr a ~mmmmm:2 ~pp:1 ~w:0 ~l:1 ~op:0x78 ~dst:d ~src1:0 ~src2:s
let vphaddd   a d s1 s2 = vex_rrr a ~mmmmm:2 ~pp:1 ~w:0 ~l:1 ~op:0x02 ~dst:d ~src1:s1 ~src2:s2
let vpsadbw   a d s1 s2 = vex_rrr a ~mmmmm:1 ~pp:1 ~w:0 ~l:1 ~op:0xF6 ~dst:d ~src1:s1 ~src2:s2
let vpaddq_128 a d s1 s2 = vex_rrr a ~mmmmm:1 ~pp:1 ~w:0 ~l:0 ~op:0xD4 ~dst:d ~src1:s1 ~src2:s2
let vpunpcklqdq_128 a d s1 s2 = vex_rrr a ~mmmmm:1 ~pp:1 ~w:0 ~l:0 ~op:0x6C ~dst:d ~src1:s1 ~src2:s2
let vpsrldq_128 a d s imm =
  vex3 a ~r:0 ~x:0 ~b:(s lsr 3) ~mmmmm:1 ~w:0 ~vvvv:d ~l:0 ~pp:1;
  emit_u8 a 0x73;
  modrm a ~md:3 ~reg:3 ~rm:s;
  emit_u8 a (imm land 0xff)
let vpsignd   a d s1 s2 = vex_rrr a ~mmmmm:2 ~pp:1 ~w:0 ~l:1 ~op:0x0A ~dst:d ~src1:s1 ~src2:s2
let vpmaxsd_128 a d s1 s2 = vex_rrr a ~mmmmm:2 ~pp:1 ~w:0 ~l:0 ~op:0x3D ~dst:d ~src1:s1 ~src2:s2
let vpbroadcastq a dst src = vex_rrr a ~mmmmm:2 ~pp:1 ~w:0 ~l:1 ~op:0x59 ~dst ~src1:0 ~src2:src
let vmovq_xmm_r64 a xmm r64 =
  vex3 a ~r:(xmm lsr 3) ~x:0 ~b:(r64 lsr 3) ~mmmmm:1 ~w:1 ~vvvv:0 ~l:0 ~pp:1;
  emit_u8 a 0x6E;
  modrm a ~md:3 ~reg:xmm ~rm:r64
let vmovdqu_load_128 a xmm ~base ~disp =
  vex3 a ~r:(xmm lsr 3) ~x:0 ~b:(base lsr 3) ~mmmmm:1 ~w:0 ~vvvv:0 ~l:0 ~pp:2;
  emit_u8 a 0x6F;
  emit_mem_disp32 a ~reg:xmm ~base ~disp
let vpshufd a d s imm =
  vex_rrr a ~mmmmm:1 ~pp:1 ~w:0 ~l:1 ~op:0x70 ~dst:d ~src1:0 ~src2:s;
  emit_u8 a (imm land 0xff)
let vpshuflw a d s imm =
  vex_rrr a ~mmmmm:1 ~pp:3 ~w:0 ~l:1 ~op:0x70 ~dst:d ~src1:0 ~src2:s;
  emit_u8 a (imm land 0xff)
let vpshufhw a d s imm =
  vex_rrr a ~mmmmm:1 ~pp:2 ~w:0 ~l:1 ~op:0x70 ~dst:d ~src1:0 ~src2:s;
  emit_u8 a (imm land 0xff)
let vptest a s1 s2 = vex_rrr a ~mmmmm:2 ~pp:1 ~w:0 ~l:1 ~op:0x17 ~dst:s1 ~src1:0 ~src2:s2
let vpbroadcastq_mem_256 a ymm ~base ~disp =
  vex3 a ~r:(ymm lsr 3) ~x:0 ~b:(base lsr 3) ~mmmmm:2 ~w:0 ~vvvv:0 ~l:1 ~pp:1;
  emit_u8 a 0x59;
  emit_mem_disp32 a ~reg:ymm ~base ~disp
let vpblendd a d s1 s2 imm =
  vex_rrr a ~mmmmm:3 ~pp:1 ~w:0 ~l:1 ~op:0x02 ~dst:d ~src1:s1 ~src2:s2;
  emit_u8 a (imm land 0xff)
let vperm2i128 a d s1 s2 imm =
  vex_rrr a ~mmmmm:3 ~pp:1 ~w:0 ~l:1 ~op:0x46 ~dst:d ~src1:s1 ~src2:s2;
  emit_u8 a (imm land 0xff)
let movsx_r32_m16 a dst ~base ~disp =
  rex a ~w:0 ~r:(dst lsr 3) ~x:0 ~b:(base lsr 3);
  emit_u8 a 0x0F; emit_u8 a 0xBF;
  emit_mem_disp32 a ~reg:dst ~base ~disp
let mov_mem_r16 a ~base ~disp src =
  emit_u8 a 0x66;
  if src >= 8 || base >= 8 then rex a ~w:0 ~r:(src lsr 3) ~x:0 ~b:(base lsr 3);
  emit_u8 a 0x89;
  emit_mem_disp32 a ~reg:src ~base ~disp
let test_r32_imm32 a dst imm =
  if dst >= 8 then rex a ~w:0 ~r:0 ~x:0 ~b:(dst lsr 3);
  emit_u8 a 0xF7;
  modrm a ~md:3 ~reg:0 ~rm:dst;
  emit_i32 a imm
let test_r64_r64 a d s =
  rex a ~w:1 ~r:(s lsr 3) ~x:0 ~b:(d lsr 3);
  emit_u8 a 0x85;
  modrm a ~md:3 ~reg:s ~rm:d

let vpermq a d s imm =
  vex3 a ~r:(d lsr 3) ~x:0 ~b:(s lsr 3) ~mmmmm:3 ~w:1 ~vvvv:0 ~l:1 ~pp:1;
  emit_u8 a 0x00;
  modrm a ~md:3 ~reg:d ~rm:s;
  emit_u8 a (imm land 0xff)

(* ---- EVEX 4-byte AVX-512F/BW/VL + VNNI + AMX encoders ---- *)
let evex a ~r ~x ~b ~rp ~mm ~w ~vvvv ~pp ~z ~ll ~bcast ~vp ~aaa =
  emit_u8 a 0x62;
  let p0 = (((lnot r) land 1) lsl 7) lor (((lnot x) land 1) lsl 6)
           lor (((lnot b) land 1) lsl 5) lor (((lnot rp) land 1) lsl 4)
           lor (mm land 3) in
  let p1 = ((w land 1) lsl 7) lor (((lnot vvvv) land 0xf) lsl 3)
           lor 4 lor (pp land 3) in
  let p2 = ((z land 1) lsl 7) lor ((ll land 3) lsl 5)
           lor ((bcast land 1) lsl 4) lor (((lnot vp) land 1) lsl 3)
           lor (aaa land 7) in
  emit_u8 a p0; emit_u8 a p1; emit_u8 a p2

let evex512_rrr a ~mm ~pp ~w ~op ~dst ~src1 ~src2 ?(aaa=0) ?(z=0) () =
  evex a ~r:((dst lsr 3) land 1) ~x:((src2 lsr 4) land 1) ~b:((src2 lsr 3) land 1)
       ~rp:((dst lsr 4) land 1) ~mm ~w ~vvvv:(src1 land 0xf) ~pp
       ~z ~ll:2 ~bcast:0 ~vp:((src1 lsr 4) land 1) ~aaa;
  emit_u8 a op;
  modrm a ~md:3 ~reg:dst ~rm:src2

let z_vmovdqu32_load a zmm ~base ~disp =
  evex a ~r:((zmm lsr 3) land 1) ~x:0 ~b:((base lsr 3) land 1) ~rp:((zmm lsr 4) land 1)
       ~mm:1 ~w:0 ~vvvv:0 ~pp:2 ~z:0 ~ll:2 ~bcast:0 ~vp:0 ~aaa:0;
  emit_u8 a 0x6F;
  emit_mem_disp32 a ~reg:zmm ~base ~disp

let z_vmovdqu32_store a ~base ~disp zmm =
  evex a ~r:((zmm lsr 3) land 1) ~x:0 ~b:((base lsr 3) land 1) ~rp:((zmm lsr 4) land 1)
       ~mm:1 ~w:0 ~vvvv:0 ~pp:2 ~z:0 ~ll:2 ~bcast:0 ~vp:0 ~aaa:0;
  emit_u8 a 0x7F;
  emit_mem_disp32 a ~reg:zmm ~base ~disp

let z_vmovdqu32_reg_mask a dst src k =
  evex512_rrr a ~mm:1 ~pp:2 ~w:0 ~op:0x6F ~dst ~src1:0 ~src2:src ~aaa:k ()

let z_vmovdqu16_reg_mask a dst src k =
  evex512_rrr a ~mm:1 ~pp:3 ~w:1 ~op:0x6F ~dst ~src1:0 ~src2:src ~aaa:k ()

let z_vpbroadcastw a d s = evex512_rrr a ~mm:2 ~pp:1 ~w:0 ~op:0x79 ~dst:d ~src1:0 ~src2:s ()
let z_vpbroadcastd a d s = evex512_rrr a ~mm:2 ~pp:1 ~w:0 ~op:0x58 ~dst:d ~src1:0 ~src2:s ()
let z_vpbroadcastd_mem a zmm ~base ~disp =
  evex a ~r:((zmm lsr 3) land 1) ~x:0 ~b:((base lsr 3) land 1) ~rp:((zmm lsr 4) land 1)
       ~mm:2 ~w:0 ~vvvv:0 ~pp:1 ~z:0 ~ll:2 ~bcast:0 ~vp:0 ~aaa:0;
  emit_u8 a 0x58;
  emit_mem_disp32 a ~reg:zmm ~base ~disp
let z_vpdpbusd_mem a dst src1 ~base ~disp =
  evex a ~r:((dst lsr 3) land 1) ~x:0 ~b:((base lsr 3) land 1) ~rp:((dst lsr 4) land 1)
       ~mm:2 ~w:0 ~vvvv:(src1 land 0xf) ~pp:1 ~z:0 ~ll:2 ~bcast:0 ~vp:((src1 lsr 4) land 1) ~aaa:0;
  emit_u8 a 0x50;
  emit_mem_disp32 a ~reg:dst ~base ~disp
let y_vpdpbusd a d s1 s2 =
  evex a ~r:((d lsr 3) land 1) ~x:((s2 lsr 4) land 1) ~b:((s2 lsr 3) land 1)
       ~rp:((d lsr 4) land 1) ~mm:2 ~w:0 ~vvvv:(s1 land 0xf) ~pp:1
       ~z:0 ~ll:1 ~bcast:0 ~vp:((s1 lsr 4) land 1) ~aaa:0;
  emit_u8 a 0x50;
  modrm a ~md:3 ~reg:d ~rm:s2
let z_vpandd    a d s1 s2 = evex512_rrr a ~mm:1 ~pp:1 ~w:0 ~op:0xDB ~dst:d ~src1:s1 ~src2:s2 ()
let z_vpord     a d s1 s2 = evex512_rrr a ~mm:1 ~pp:1 ~w:0 ~op:0xEB ~dst:d ~src1:s1 ~src2:s2 ()
let z_vpxord    a d s1 s2 = evex512_rrr a ~mm:1 ~pp:1 ~w:0 ~op:0xEF ~dst:d ~src1:s1 ~src2:s2 ()
let z_vpandnd   a d s1 s2 = evex512_rrr a ~mm:1 ~pp:1 ~w:0 ~op:0xDF ~dst:d ~src1:s1 ~src2:s2 ()
let z_vpaddusw  a d s1 s2 = evex512_rrr a ~mm:1 ~pp:1 ~w:0 ~op:0xDD ~dst:d ~src1:s1 ~src2:s2 ()
let z_vpsubusw  a d s1 s2 = evex512_rrr a ~mm:1 ~pp:1 ~w:0 ~op:0xD9 ~dst:d ~src1:s1 ~src2:s2 ()
let z_vpminuw   a d s1 s2 = evex512_rrr a ~mm:2 ~pp:1 ~w:0 ~op:0x3A ~dst:d ~src1:s1 ~src2:s2 ()
let z_vpmaxuw   a d s1 s2 = evex512_rrr a ~mm:2 ~pp:1 ~w:0 ~op:0x3E ~dst:d ~src1:s1 ~src2:s2 ()
let z_vpaddw    a d s1 s2 = evex512_rrr a ~mm:1 ~pp:1 ~w:0 ~op:0xFD ~dst:d ~src1:s1 ~src2:s2 ()
let z_vpsubw    a ?(aaa=0) d s1 s2 = evex512_rrr a ~mm:1 ~pp:1 ~w:0 ~op:0xF9 ~dst:d ~src1:s1 ~src2:s2 ~aaa ()
let z_vpmullw   a d s1 s2 = evex512_rrr a ~mm:1 ~pp:1 ~w:0 ~op:0xD5 ~dst:d ~src1:s1 ~src2:s2 ()
let z_vpmulhuw  a d s1 s2 = evex512_rrr a ~mm:1 ~pp:1 ~w:0 ~op:0xE4 ~dst:d ~src1:s1 ~src2:s2 ()
let z_vpmulhrsw a d s1 s2 = evex512_rrr a ~mm:2 ~pp:1 ~w:0 ~op:0x0B ~dst:d ~src1:s1 ~src2:s2 ()
let z_vpabsw    a d s     = evex512_rrr a ~mm:2 ~pp:1 ~w:0 ~op:0x1D ~dst:d ~src1:0 ~src2:s ()
let z_vpcmpeqw_k a k s1 s2 = evex512_rrr a ~mm:1 ~pp:1 ~w:0 ~op:0x75 ~dst:k ~src1:s1 ~src2:s2 ()
let z_vpcmpgtw_k a k s1 s2 = evex512_rrr a ~mm:1 ~pp:1 ~w:0 ~op:0x65 ~dst:k ~src1:s1 ~src2:s2 ()
let z_vpmovm2w   a d k     = evex512_rrr a ~mm:2 ~pp:2 ~w:1 ~op:0x28 ~dst:d ~src1:0 ~src2:k ()
let z_vpaddd    a d s1 s2 = evex512_rrr a ~mm:1 ~pp:1 ~w:0 ~op:0xFE ~dst:d ~src1:s1 ~src2:s2 ()
let z_vpsubd    a d s1 s2 = evex512_rrr a ~mm:1 ~pp:1 ~w:0 ~op:0xFA ~dst:d ~src1:s1 ~src2:s2 ()
let z_vpmulld   a d s1 s2 = evex512_rrr a ~mm:2 ~pp:1 ~w:0 ~op:0x40 ~dst:d ~src1:s1 ~src2:s2 ()
let z_vpminsd   a d s1 s2 = evex512_rrr a ~mm:2 ~pp:1 ~w:0 ~op:0x39 ~dst:d ~src1:s1 ~src2:s2 ()
let z_vpmaxsd   a d s1 s2 = evex512_rrr a ~mm:2 ~pp:1 ~w:0 ~op:0x3D ~dst:d ~src1:s1 ~src2:s2 ()
let z_vpabsd    a d s     = evex512_rrr a ~mm:2 ~pp:1 ~w:0 ~op:0x1E ~dst:d ~src1:0 ~src2:s ()
let z_vpcmpeqd_k a k s1 s2 = evex512_rrr a ~mm:1 ~pp:1 ~w:0 ~op:0x76 ~dst:k ~src1:s1 ~src2:s2 ()
let z_vpcmpgtd_k a k s1 s2 = evex512_rrr a ~mm:1 ~pp:1 ~w:0 ~op:0x66 ~dst:k ~src1:s1 ~src2:s2 ()
let z_vpmovm2d   a d k     = evex512_rrr a ~mm:2 ~pp:2 ~w:0 ~op:0x38 ~dst:d ~src1:0 ~src2:k ()

let z_vpcmpd_k a k s1 s2 imm =
  evex512_rrr a ~mm:3 ~pp:1 ~w:0 ~op:0x1F ~dst:k ~src1:s1 ~src2:s2 ();
  emit_u8 a (imm land 7)

let z_vshift_imm a ~op ~ext dst src imm =
  evex a ~r:0 ~x:((src lsr 4) land 1) ~b:((src lsr 3) land 1) ~rp:0
       ~mm:1 ~w:0 ~vvvv:(dst land 0xf) ~pp:1 ~z:0 ~ll:2 ~bcast:0 ~vp:((dst lsr 4) land 1) ~aaa:0;
  emit_u8 a op;
  modrm a ~md:3 ~reg:ext ~rm:src;
  emit_u8 a (imm land 0xff)

let z_vpsllw_imm a d s i = z_vshift_imm a ~op:0x71 ~ext:6 d s i
let z_vpsrlw_imm a d s i = z_vshift_imm a ~op:0x71 ~ext:2 d s i
let z_vpsrad_imm a d s i = z_vshift_imm a ~op:0x72 ~ext:4 d s i
let z_vpsrld_imm a d s i = z_vshift_imm a ~op:0x72 ~ext:2 d s i
let z_vpslld_imm a d s i = z_vshift_imm a ~op:0x72 ~ext:6 d s i

let z_vpmovzxbw_mem a dst ~base =
  evex a ~r:((dst lsr 3) land 1) ~x:0 ~b:((base lsr 3) land 1) ~rp:((dst lsr 4) land 1)
       ~mm:2 ~w:0 ~vvvv:0 ~pp:1 ~z:0 ~ll:2 ~bcast:0 ~vp:0 ~aaa:0;
  emit_u8 a 0x30;
  emit_mem_disp32 a ~reg:dst ~base ~disp:0

let z_vpmovzxwd a dst src_ymm = evex512_rrr a ~mm:2 ~pp:1 ~w:0 ~op:0x33 ~dst ~src1:0 ~src2:src_ymm ()
let z_vpmovsxwd a dst src_ymm = evex512_rrr a ~mm:2 ~pp:1 ~w:0 ~op:0x23 ~dst ~src1:0 ~src2:src_ymm ()
let z_vpsrad_xmm a d s1 s2 = evex512_rrr a ~mm:1 ~pp:1 ~w:0 ~op:0xE2 ~dst:d ~src1:s1 ~src2:s2 ()
let cpuid a = emit_u8 a 0x0F; emit_u8 a 0xA2
let z_vpmovdw a dst_ymm src_zmm = evex512_rrr a ~mm:2 ~pp:2 ~w:0 ~op:0x33 ~dst:src_zmm ~src1:0 ~src2:dst_ymm ()

let z_vextracti64x4 a dst_ymm src_zmm imm =
  evex512_rrr a ~mm:3 ~pp:1 ~w:1 ~op:0x3B ~dst:src_zmm ~src1:0 ~src2:dst_ymm ();
  emit_u8 a (imm land 1)

let z_vinserti64x4 a dst src1 src2_ymm imm =
  evex512_rrr a ~mm:3 ~pp:1 ~w:1 ~op:0x3A ~dst ~src1 ~src2:src2_ymm ();
  emit_u8 a (imm land 1)

let kxnorw a dst s1 s2 =
  vex3 a ~r:0 ~x:0 ~b:0 ~mmmmm:1 ~w:0 ~vvvv:s1 ~l:1 ~pp:0;
  emit_u8 a 0x46;
  modrm a ~md:3 ~reg:dst ~rm:s2

let z_vpgatherdd a ~dst ~base ~idx ~k =
  evex a ~r:((dst lsr 3) land 1) ~x:((idx lsr 3) land 1) ~b:((base lsr 3) land 1)
       ~rp:((dst lsr 4) land 1) ~mm:2 ~w:0 ~vvvv:0 ~pp:1 ~z:0 ~ll:2 ~bcast:0
       ~vp:((idx lsr 4) land 1) ~aaa:k;
  emit_u8 a 0x90;
  if (base land 7) = 5 then begin
    modrm a ~md:1 ~reg:dst ~rm:4;
    sib a ~scale:2 ~index:idx ~base;
    emit_u8 a 0
  end else begin
    modrm a ~md:0 ~reg:dst ~rm:4;
    sib a ~scale:2 ~index:idx ~base
  end

(* AVX-512 VNNI *)
let z_vpdpbusd a d s1 s2 = evex512_rrr a ~mm:2 ~pp:1 ~w:0 ~op:0x50 ~dst:d ~src1:s1 ~src2:s2 ()
let z_vpdpwssd a d s1 s2 = evex512_rrr a ~mm:2 ~pp:1 ~w:0 ~op:0x52 ~dst:d ~src1:s1 ~src2:s2 ()

(* AMX-TILE / AMX-INT8 *)
let amx_ldtilecfg_rdi a =
  vex3 a ~r:0 ~x:0 ~b:0 ~mmmmm:2 ~w:0 ~vvvv:0 ~l:0 ~pp:0;
  emit_u8 a 0x49; modrm a ~md:0 ~reg:0 ~rm:rdi

let amx_tilerelease a =
  vex3 a ~r:0 ~x:0 ~b:0 ~mmmmm:2 ~w:0 ~vvvv:0 ~l:0 ~pp:0;
  emit_u8 a 0x49; emit_u8 a 0xC0

let amx_tilezero a tmm =
  vex3 a ~r:0 ~x:0 ~b:0 ~mmmmm:2 ~w:0 ~vvvv:0 ~l:0 ~pp:3;
  emit_u8 a 0x49;
  modrm a ~md:3 ~reg:tmm ~rm:0

let amx_tileloadd a tmm ~base ~stride =
  vex3 a ~r:0 ~x:(stride lsr 3) ~b:(base lsr 3) ~mmmmm:2 ~w:0 ~vvvv:0 ~l:0 ~pp:3;
  emit_u8 a 0x4B;
  modrm a ~md:0 ~reg:tmm ~rm:4;
  sib a ~scale:0 ~index:stride ~base

let amx_tilestored a ~base ~stride tmm =
  vex3 a ~r:0 ~x:(stride lsr 3) ~b:(base lsr 3) ~mmmmm:2 ~w:0 ~vvvv:0 ~l:0 ~pp:2;
  emit_u8 a 0x4B;
  modrm a ~md:0 ~reg:tmm ~rm:4;
  sib a ~scale:0 ~index:stride ~base

let amx_tdpbusd a dst src1 src2 =
  vex3 a ~r:0 ~x:0 ~b:0 ~mmmmm:2 ~w:0 ~vvvv:src2 ~l:0 ~pp:1;
  emit_u8 a 0x5E;
  modrm a ~md:3 ~reg:dst ~rm:src1

(* ---- Emit runtime helper functions directly in .text ---- *)

let emit_runtime_helpers (isa : x86_isa) (a : asm) (syms : sym list ref) =
  let def_fn name body =
    let off = cur_off a in
    body ();
    let sz = cur_off a - off in
    syms := { s_name = name; s_sec = SecText; s_bind = BindGlobal; s_type = TypeFunc; s_value = off; s_size = sz } :: !syms
  in
  (* int32_t ptlf_ext_abs(int32_t a) *)
  def_fn "ptlf_ext_abs" (fun () ->
    mov_r32_r32 a rax rdi;
    neg_r32 a rax;
    test_r32_r32 a rdi rdi;
    cmovcc_r32 a 0x4D rax rdi; (* cmovge rax, rdi *)
    ret a
  );
  (* int32_t ptlf_ext_min(int32_t a, int32_t b) *)
  def_fn "ptlf_ext_min" (fun () ->
    mov_r32_r32 a rax rdi;
    cmp_r32_r32 a rdi rsi;
    cmovcc_r32 a 0x4F rax rsi; (* cmovg rax, rsi *)
    ret a
  );
  (* int32_t ptlf_ext_max(int32_t a, int32_t b) *)
  def_fn "ptlf_ext_max" (fun () ->
    mov_r32_r32 a rax rdi;
    cmp_r32_r32 a rdi rsi;
    cmovcc_r32 a 0x4C rax rsi; (* cmovl rax, rsi *)
    ret a
  );
  (* int32_t ptlf_ext_z_to_nat(int32_t z) *)
  def_fn "ptlf_ext_z_to_nat" (fun () ->
    xor_r32_r32 a rax rax;
    test_r32_r32 a rdi rdi;
    cmovcc_r32 a 0x4F rax rdi; (* cmovg rax, rdi *)
    ret a
  );
  (* int32_t ptlf_ext_zdiv(int32_t a, int32_t b): floor div, 0 if b==0 *)
  def_fn "ptlf_ext_zdiv" (fun () ->
    let l_zero = fresh_lbl a and l_done = fresh_lbl a in
    test_r32_r32 a rsi rsi;
    jcc_lbl a 0x84 l_zero;
    mov_r32_r32 a rax rdi;
    cdq a;
    idiv_r32 a rsi; (* eax = q, edx = r *)
    test_r32_r32 a rdx rdx;
    jcc_lbl a 0x84 l_done;
    mov_r32_r32 a rcx rdi;
    xor_r32_r32 a rcx rsi;
    test_r32_r32 a rcx rcx;
    jcc_lbl a 0x8D l_done; (* jge -> same sign *)
    sub_r32_imm32 a rax 1;
    bind_lbl a l_done;
    ret a;
    bind_lbl a l_zero;
    xor_r32_r32 a rax rax;
    ret a
  );
  (* int32_t ptlf_ext_zmod(int32_t a, int32_t b): floor mod, 0 if b==0 *)
  def_fn "ptlf_ext_zmod" (fun () ->
    let l_zero = fresh_lbl a and l_done = fresh_lbl a in
    test_r32_r32 a rsi rsi;
    jcc_lbl a 0x84 l_zero;
    mov_r32_r32 a rax rdi;
    cdq a;
    idiv_r32 a rsi; (* edx = r *)
    mov_r32_r32 a rax rdx;
    test_r32_r32 a rax rax;
    jcc_lbl a 0x84 l_done;
    mov_r32_r32 a rcx rax;
    xor_r32_r32 a rcx rsi;
    test_r32_r32 a rcx rcx;
    jcc_lbl a 0x8D l_done;
    add_r32_r32 a rax rsi;
    bind_lbl a l_done;
    ret a;
    bind_lbl a l_zero;
    xor_r32_r32 a rax rax;
    ret a
  );
  (* int32_t ptlf_ext_zpow(int32_t b, int32_t e) *)
  def_fn "ptlf_ext_zpow" (fun () ->
    let l_neg = fresh_lbl a and l_loop = fresh_lbl a and l_skip = fresh_lbl a and l_done = fresh_lbl a in
    test_r32_r32 a rsi rsi;
    jcc_lbl a 0x8C l_neg; (* jl *)
    mov_r32_imm32 a rax 1; (* acc = 1 *)
    mov_r32_r32 a rcx rdi; (* x = b *)
    mov_r32_r32 a rdx rsi; (* n = e *)
    bind_lbl a l_loop;
    test_r32_r32 a rdx rdx;
    jcc_lbl a 0x84 l_done;
    mov_r32_r32 a r8 rdx;
    and_r32_imm32 a r8 1;
    jcc_lbl a 0x84 l_skip;
    imul_r32_r32 a rax rcx;
    bind_lbl a l_skip;
    imul_r32_r32 a rcx rcx;
    shr_r32_imm8 a rdx 1;
    jmp_lbl a l_loop;
    bind_lbl a l_done;
    ret a;
    bind_lbl a l_neg;
    xor_r32_r32 a rax rax;
    ret a
  );
  (* int32_t ptlf_ext_asr(int32_t a, int32_t n) *)
  def_fn "ptlf_ext_asr" (fun () ->
    let l_le0 = fresh_lbl a and l_ge31 = fresh_lbl a in
    test_r32_r32 a rsi rsi;
    jcc_lbl a 0x8E l_le0; (* jle *)
    cmp_r32_imm32 a rsi 31;
    jcc_lbl a 0x8D l_ge31; (* jge *)
    mov_r32_r32 a rax rdi;
    mov_r32_r32 a rcx rsi;
    sar_r32_cl a rax;
    ret a;
    bind_lbl a l_ge31;
    mov_r32_r32 a rax rdi;
    mov_r32_imm32 a rcx 31;
    sar_r32_cl a rax;
    ret a;
    bind_lbl a l_le0;
    mov_r32_r32 a rax rdi;
    ret a
  );
  (* int32_t ptlf_ext_lsl(int32_t a, int32_t n) *)
  def_fn "ptlf_ext_lsl" (fun () ->
    let l_le0 = fresh_lbl a and l_ge32 = fresh_lbl a in
    test_r32_r32 a rsi rsi;
    jcc_lbl a 0x8E l_le0;
    cmp_r32_imm32 a rsi 32;
    jcc_lbl a 0x8D l_ge32;
    mov_r32_r32 a rax rdi;
    mov_r32_r32 a rcx rsi;
    shl_r32_cl a rax;
    ret a;
    bind_lbl a l_ge32;
    xor_r32_r32 a rax rax;
    ret a;
    bind_lbl a l_le0;
    mov_r32_r32 a rax rdi;
    ret a
  );
  (* int ptlf_ext_testbit(int32_t a, int32_t n) *)
  def_fn "ptlf_ext_testbit" (fun () ->
    let l_neg = fresh_lbl a in
    test_r32_r32 a rsi rsi;
    jcc_lbl a 0x8C l_neg;
    call_sym a "ptlf_ext_asr";
    and_r32_imm32 a rax 1;
    ret a;
    bind_lbl a l_neg;
    xor_r32_r32 a rax rax;
    ret a
  );
  (* int32_t ptlf_ext_nth(int32_t idx, const int32_t * tbl, int32_t len, int32_t def) *)
  def_fn "ptlf_ext_nth" (fun () ->
    let l_def = fresh_lbl a in
    test_r32_r32 a rdi rdi;
    jcc_lbl a 0x8C l_def; (* idx < 0 *)
    cmp_r32_r32 a rdi rdx;
    jcc_lbl a 0x8D l_def; (* idx >= len *)
    movsxd_r64_r32 a rax rdi;
    mov_r32_indexed4 a rax ~base:rsi ~idx:rax;
    ret a;
    bind_lbl a l_def;
    mov_r32_r32 a rax rcx;
    ret a
  );
  (* u32 helpers *)
  def_fn "ptlf_ext_u32_add" (fun () -> mov_r32_r32 a rax rdi; add_r32_r32 a rax rsi; ret a);
  def_fn "ptlf_ext_u32_sub" (fun () -> mov_r32_r32 a rax rdi; sub_r32_r32 a rax rsi; ret a);
  def_fn "ptlf_ext_u32_mul" (fun () -> mov_r32_r32 a rax rdi; imul_r32_r32 a rax rsi; ret a);
  def_fn "ptlf_ext_u32_shr" (fun () ->
    let l_le0 = fresh_lbl a and l_ge32 = fresh_lbl a in
    test_r32_r32 a rsi rsi;
    jcc_lbl a 0x8E l_le0;
    cmp_r32_imm32 a rsi 32;
    jcc_lbl a 0x8D l_ge32;
    mov_r32_r32 a rax rdi;
    mov_r32_r32 a rcx rsi;
    shr_r32_cl a rax;
    ret a;
    bind_lbl a l_ge32; xor_r32_r32 a rax rax; ret a;
    bind_lbl a l_le0; mov_r32_r32 a rax rdi; ret a
  );
  def_fn "ptlf_ext_u32_div" (fun () ->
    let l_zero = fresh_lbl a in
    test_r32_r32 a rsi rsi;
    jcc_lbl a 0x8E l_zero;
    mov_r32_r32 a rax rdi;
    xor_r32_r32 a rdx rdx;
    div_r32 a rsi;
    ret a;
    bind_lbl a l_zero; xor_r32_r32 a rax rax; ret a
  );
  def_fn "ptlf_ext_u32_mod" (fun () ->
    let l_zero = fresh_lbl a in
    test_r32_r32 a rsi rsi;
    jcc_lbl a 0x8E l_zero;
    mov_r32_r32 a rax rdi;
    xor_r32_r32 a rdx rdx;
    div_r32 a rsi;
    mov_r32_r32 a rax rdx;
    ret a;
    bind_lbl a l_zero; xor_r32_r32 a rax rax; ret a
  );
  (* Horizontal max u16 across v16 register (ymm0 on AVX2, zmm0 on AVX-512) *)
  def_fn "ptlf_mc_v16_hmax_u16" (fun () ->
    let lanes = match isa with AVX2 -> 16 | AVX512_AMX -> 32 in
    push_r64 a rbp;
    mov_r64_r64 a rbp rsp;
    sub_r64_imm32 a rsp 64;
    (match isa with
     | AVX2 -> vmovdqu_store a ~base:rbp ~disp:(-64) 0
     | AVX512_AMX -> z_vmovdqu32_store a ~base:rbp ~disp:(-64) 0);
    xor_r32_r32 a rax rax;
    for i = 0 to lanes - 1 do
      movzx_r32_m16 a rcx ~base:rbp ~disp:(-64 + i * 2);
      cmp_r32_r32 a rax rcx;
      cmovcc_r32 a 0x42 rax rcx (* cmovb: unsigned rax < rcx *)
    done;
    mov_r64_r64 a rsp rbp;
    pop_r64 a rbp;
    ret a
  );
  (* v16 LUT gather helper: reg0 = ptlf_mc_v16_lut_tbl(reg0 = diff, rdi = tbl_ptr) *)
  (match isa with
   | AVX2 ->
     def_fn "ptlf_mc_v16_lut_tbl" (fun () ->
       mov_r32_imm32 a rax 2825;
       vmovd_xmm_r32 a 1 rax;
       vpbroadcastw a 1 1;
       vpminuw a 0 0 1;
       vpmovzxwd a 1 0;
       vextracti128 a 2 0 1;
       vpmovzxwd a 2 2;
       vpcmpeqd a 3 3 3;
       vpcmpeqd a 4 4 4;
       vpgatherdd a ~dst:5 ~base:rdi ~idx:1 ~mask:3;
       vpgatherdd a ~dst:0 ~base:rdi ~idx:2 ~mask:4;
       vpackusdw a 0 5 0;
       vpermq a 0 0 216;
       ret a
     );
     def_fn "ptlf_mc_has_amx_or_vnni" (fun () -> xor_r32_r32 a rax rax; ret a);
     def_fn "ptlf_mc_isa_active_id" (fun () -> mov_r32_imm32 a rax 1; ret a);
     def_fn "ptlf_mc_amx_ldtilecfg" (fun () -> ret a);
     def_fn "ptlf_mc_amx_gemm_16x16" (fun () -> ret a);
     def_fn "ptlf_mc_amx_tilerelease" (fun () -> ret a)
   | AVX512_AMX ->
     def_fn "ptlf_mc_v16_lut_tbl" (fun () ->
       mov_r32_imm32 a rax 2825;
       vmovd_xmm_r32 a 1 rax;
       z_vpbroadcastw a 1 1;
       z_vpminuw a 0 0 1;
       z_vpmovzxwd a 1 0;
       z_vextracti64x4 a 2 0 1;
       z_vpmovzxwd a 2 2;
       kxnorw a 1 1 1;
       kxnorw a 2 2 2;
       z_vpgatherdd a ~dst:5 ~base:rdi ~idx:1 ~k:1;
       z_vpgatherdd a ~dst:0 ~base:rdi ~idx:2 ~k:2;
       z_vpmovdw a 5 5;
       z_vpmovdw a 0 0;
       z_vinserti64x4 a 0 5 0 1;
       ret a
     );
     (* AVX-512 VNNI & AMX-INT8 kernel helpers *)
     def_fn "ptlf_mc_vnni_dpbusd_zmm" (fun () -> z_vpdpbusd a 0 1 2; ret a);
     def_fn "ptlf_mc_vnni_dpwssd_zmm" (fun () -> z_vpdpwssd a 0 1 2; ret a);
     def_fn "ptlf_mc_amx_ldtilecfg" (fun () -> amx_ldtilecfg_rdi a; ret a);
     def_fn "ptlf_mc_amx_tilerelease" (fun () -> amx_tilerelease a; ret a);
     (* Runtime CPUID + OSXSAVE/XGETBV feature check (cached in .bss after first call):
        bit 0 = AVX512_VNNI (leaf 7.0 ECX[11]),
        bit 1 = AMX-TILE & AMX-INT8 (leaf 7.0 EDX[24..25]) AND OSXSAVE (leaf 1 ECX[27]) AND XCR0[18:17]=0b11. *)
     def_fn "ptlf_mc_x86_caps" (fun () ->
       let r12 = 12 in
       (* Fast cached path: mov eax, [rip + .L_ptlf_mc_x86_caps_cache] *)
       emit_u8 a 0x8B; emit_u8 a 0x05;
       a.relocs := { r_offset = cur_off a; r_sym = ".L_ptlf_mc_x86_caps_cache"; r_kind = R_X86_64_PC32; r_addend = -4 } :: !(a.relocs);
       emit_i32 a 0;
       let l_miss = fresh_lbl a in
       test_r32_imm32 a rax 0x100;
       jcc_lbl a 0x84 l_miss;
       and_r32_imm32 a rax 0xFF;
       ret a;
       bind_lbl a l_miss;
       push_r64 a rbx;
       push_r64 a r12;
       xor_r32_r32 a r12 r12;
       (* Leaf 7.0 *)
       mov_r32_imm32 a rax 7;
       xor_r32_r32 a rcx rcx;
       cpuid a;
       (* ECX bit 11 = AVX512_VNNI *)
       mov_r32_imm32 a rsi (1 lsl 11);
       and_r32_r32 a rsi rcx;
       let l_no_vnni = fresh_lbl a in
       test_r32_r32 a rsi rsi;
       jcc_lbl a 0x84 l_no_vnni;
       mov_r32_imm32 a r12 1;
       bind_lbl a l_no_vnni;
       (* EDX bits 24 & 25 = AMX-TILE & AMX-INT8 *)
       mov_r32_imm32 a rsi ((1 lsl 24) lor (1 lsl 25));
       mov_r32_r32 a rdi rdx;
       and_r32_r32 a rdi rsi;
       let l_no_amx = fresh_lbl a in
       cmp_r32_r32 a rdi rsi;
       jcc_lbl a 0x85 l_no_amx;
       (* Leaf 1: check ECX bit 27 = OSXSAVE *)
       mov_r32_imm32 a rax 1;
       xor_r32_r32 a rcx rcx;
       cpuid a;
       mov_r32_imm32 a rsi (1 lsl 27);
       and_r32_r32 a rcx rsi;
       test_r32_r32 a rcx rcx;
       jcc_lbl a 0x84 l_no_amx;
       (* XGETBV(0): verify XCR0 bits 17 & 18 (XTILECFG & XTILEDATA) *)
       xor_r32_r32 a rcx rcx;
       emit_u8 a 0x0F; emit_u8 a 0x01; emit_u8 a 0xD0; (* xgetbv *)
       mov_r32_imm32 a rsi 0x60000;
       and_r32_r32 a rax rsi;
       cmp_r32_r32 a rax rsi;
       jcc_lbl a 0x85 l_no_amx;
       (* Linux arch_prctl(ARCH_REQ_XCOMP_PERM=0x1023, XFEATURE_XTILEDATA=18):
          request process AMX tile permission (syscall 158; clobbers rcx, r11) *)
       mov_r32_imm32 a rax 158;
       mov_r32_imm32 a rdi 0x1023;
       mov_r32_imm32 a rsi 18;
       emit_u8 a 0x0F; emit_u8 a 0x05; (* syscall *)
       test_r32_r32 a rax rax;
       jcc_lbl a 0x85 l_no_amx;
       mov_r32_imm32 a rsi 2;
       or_r32_r32 a r12 rsi;
       bind_lbl a l_no_amx;
       mov_r32_r32 a rax r12;
       mov_r32_imm32 a rsi 0x100;
       or_r32_r32 a rax rsi;
       (* Store cached caps: mov [rip + .L_ptlf_mc_x86_caps_cache], eax *)
       emit_u8 a 0x89; emit_u8 a 0x05;
       a.relocs := { r_offset = cur_off a; r_sym = ".L_ptlf_mc_x86_caps_cache"; r_kind = R_X86_64_PC32; r_addend = -4 } :: !(a.relocs);
       emit_i32 a 0;
       mov_r32_r32 a rax r12;
       pop_r64 a r12;
       pop_r64 a rbx;
       ret a);
     def_fn "ptlf_mc_has_amx_or_vnni" (fun () ->
       call_sym a "ptlf_mc_x86_caps";
       mov_r32_imm32 a rsi 1;
       and_r32_r32 a rax rsi;
       ret a);
     def_fn "ptlf_mc_isa_active_id" (fun () ->
       call_sym a "ptlf_mc_x86_caps";
       mov_r32_r32 a rdx rax;
       mov_r32_imm32 a rax 4;
       mov_r32_imm32 a rsi 2;
       test_r32_r32 a rdx rsi;
       let l_done = fresh_lbl a in
       jcc_lbl a 0x85 l_done;
       mov_r32_imm32 a rax 3;
       mov_r32_imm32 a rsi 1;
       test_r32_r32 a rdx rsi;
       jcc_lbl a 0x85 l_done;
       mov_r32_imm32 a rax 2;
       bind_lbl a l_done;
       ret a);
     def_fn "ptlf_mc_amx_gemm_16x16" (fun () ->
       (* rdi=C_ptr, rsi=C_stride, rdx=A_ptr, rcx=A_stride, r8=B_ptr, r9=B_stride *)
       amx_tilezero a 0;
       amx_tileloadd a 1 ~base:rdx ~stride:rcx;
       amx_tileloadd a 2 ~base:r8  ~stride:r9;
       amx_tdpbusd a 0 1 2;
       amx_tilestored a ~base:rdi ~stride:rsi 0;
       ret a
     ));
  (* Whole-tile 4x1 raw_i8 GEMV kernel: zero calls, zero spills, all 16 YMMs live.
     void ptlf_mc_q8_tile4x1_raw_i8(int32_t out[4] [rdi], const int8_t * wi8 [rsi],
       const int16_t * wrel [rdx], const int8_t * xi8 [rcx], const int16_t * xrel [r8],
       size_t nb [r9], int sh_chunk [[rsp+8]]) *)
  def_fn "ptlf_mc_q8_tile4x1_raw_i8" (fun () ->
    let l_outer = fresh_lbl a in
    let l_ge16  = fresh_lbl a in
    let l_inner = fresh_lbl a in
    let l_epi   = fresh_lbl a in
    vpxor a 0 0 0; vpxor a 1 1 1; vpxor a 2 2 2; vpxor a 3 3 3;
    mov_r32_imm32 a rax 1;
    vmovd_xmm_r32 a 10 rax;
    vpbroadcastw a 10 10; (* ymm10 = ones_w *)
    mov_r32_mem a rax ~base:rsp ~disp:8; (* eax = sh_chunk *)
    xor_r32_r32 a r11 r11;
    test_r32_r32 a rax rax;
    cmovcc_r32 a 0x48 rax r11; (* clamp <0 to 0 *)
    vmovd_xmm_r32 a 15 rax;    (* xmm15 = sh_chunk *)
    bind_lbl a l_outer;
    cmp_r64_imm32 a r9 0;
    jcc_lbl a 0x84 l_epi;
    mov_r64_imm64 a r10 16L;
    cmp_r64_r64 a r9 r10;
    jcc_lbl a 0x83 l_ge16; (* jae *)
    mov_r64_r64 a r10 r9;
    bind_lbl a l_ge16;
    sub_r64_r64 a r9 r10;
    vpxor a 4 4 4; vpxor a 5 5 5; vpxor a 6 6 6; vpxor a 7 7 7;
    bind_lbl a l_inner;
    vmovq_load_xmm a 13 ~base:rdx ~disp:0;
    movzx_r32_m16 a rax ~base:r8 ~disp:0;
    vmovd_xmm_r32 a 14 rax;
    vpbroadcastw_128 a 14 14;
    vpmulhrsw_128 a 13 13 14;
    vpmovsxwd_128 a 13 13; (* xmm13 = [sc0, sc1, sc2, sc3] *)
    vmovdqu_load a 8 ~base:rcx ~disp:0;
    vpabsb a 9 8;
    for ri = 0 to 3 do
      vmovdqu_load a 11 ~base:rsi ~disp:(ri * 32);
      vpsignb a 11 11 8;
      vpmaddubsw a 11 9 11;
      vpmaddwd a 11 11 10;
      (match ri with
       | 0 -> vpbroadcastd a 12 13
       | 1 -> vpshufd_128 a 12 13 0x55; vpbroadcastd a 12 12
       | 2 -> vpshufd_128 a 12 13 0xAA; vpbroadcastd a 12 12
       | _ -> vpshufd_128 a 12 13 0xFF; vpbroadcastd a 12 12);
      vpmulld a 11 11 12;
      vpaddd a (4 + ri) (4 + ri) 11
    done;
    add_r64_imm32 a rsi 128;
    add_r64_imm32 a rdx 8;
    add_r64_imm32 a rcx 32;
    add_r64_imm32 a r8  2;
    sub_r64_imm32 a r10 1;
    jcc_lbl a 0x85 l_inner; (* jne *)
    for ri = 0 to 3 do
      vpsrad_xmm a (4 + ri) (4 + ri) 15;
      vpaddd a ri ri (4 + ri)
    done;
    jmp_lbl a l_outer;
    bind_lbl a l_epi;
    for ri = 0 to 3 do
      vpsrad_imm a ri ri 3;
      vextracti128 a 11 ri 1;
      vpaddd_128 a ri ri 11;
      vpshufd_128 a 11 ri 78;
      vpaddd_128 a ri ri 11;
      vpshufd_128 a 11 ri 177;
      vpaddd_128 a ri ri 11;
      vmovd_r32_xmm a rax ri;
      mov_mem_r32 a ~base:rdi ~disp:(ri * 4) rax
    done;
    ret a
  );
  (* Whole-tile 4x2 raw_i8 GEMM kernel: zero calls, zero inner spills, c00..c13 in ymm0..7.
     void ptlf_mc_q8_tile4x2_raw_i8(int32_t out[2][4] [rdi], const int8_t * wi8 [rsi],
       const int16_t * wrel [rdx], const int8_t * xi8_0 [rcx], const int16_t * xrel_0 [r8],
       const int8_t * xi8_1 [r9], const int16_t * xrel_1 [[rsp+8]],
       size_t nb [[rsp+16]], int sh_chunk [[rsp+24]]) *)
  def_fn "ptlf_mc_q8_tile4x2_raw_i8" (fun () ->
    let r12 = 12 in
    let l_outer = fresh_lbl a in
    let l_ge16  = fresh_lbl a in
    let l_inner = fresh_lbl a in
    let l_epi   = fresh_lbl a in
    push_r64 a rbx;
    push_r64 a r12;
    sub_r64_imm32 a rsp 312; (* 2 pushes (16B) + ret (8B) + 312B = 336B (16B aligned); entry rsp = rsp + 328 *)
    mov_r64_mem a r10 ~base:rsp ~disp:336; (* xrel_1 = [entry+8] *)
    mov_r64_mem a r11 ~base:rsp ~disp:344; (* nb     = [entry+16] *)
    mov_r32_mem a r12 ~base:rsp ~disp:352; (* sh_chunk = [entry+24] *)
    xor_r32_r32 a rax rax;
    test_r32_r32 a r12 r12;
    cmovcc_r32 a 0x48 r12 rax;
    (* Zero tot[0..7] at [rsp+0..255] *)
    vpxor a 0 0 0;
    for k = 0 to 7 do
      vmovdqu_store a ~base:rsp ~disp:(k * 32) 0
    done;
    mov_r32_imm32 a rax 1;
    vmovd_xmm_r32 a 12 rax;
    vpbroadcastw a 12 12; (* ymm12 = ones_w *)
    bind_lbl a l_outer;
    cmp_r64_imm32 a r11 0;
    jcc_lbl a 0x84 l_epi;
    mov_r64_imm64 a rbx 16L;
    cmp_r64_r64 a r11 rbx;
    jcc_lbl a 0x83 l_ge16;
    mov_r64_r64 a rbx r11;
    bind_lbl a l_ge16;
    sub_r64_r64 a r11 rbx;
    for k = 0 to 7 do vpxor a k k k done;
    bind_lbl a l_inner;
    (* Compute sc0[0..3] -> [rsp+256], sc1[0..3] -> [rsp+272] *)
    vmovq_load_xmm a 13 ~base:rdx ~disp:0;
    movzx_r32_m16 a rax ~base:r8 ~disp:0;
    vmovd_xmm_r32 a 14 rax;
    vpbroadcastw_128 a 14 14;
    vpmulhrsw_128 a 14 13 14;
    vpmovsxwd_128 a 14 14;
    vmovdqu_store_128 a ~base:rsp ~disp:256 14;
    movzx_r32_m16 a rax ~base:r10 ~disp:0;
    vmovd_xmm_r32 a 14 rax;
    vpbroadcastw_128 a 14 14;
    vpmulhrsw_128 a 14 13 14;
    vpmovsxwd_128 a 14 14;
    vmovdqu_store_128 a ~base:rsp ~disp:272 14;
    (* Load vx0, abs(vx0), vx1, abs(vx1) *)
    vmovdqu_load a 8  ~base:rcx ~disp:0;
    vpabsb a 9 8;
    vmovdqu_load a 10 ~base:r9  ~disp:0;
    vpabsb a 11 10;
    for ri = 0 to 3 do
      vmovdqu_load a 13 ~base:rsi ~disp:(ri * 32);
      (* token 0 *)
      vpsignb a 14 13 8;
      vpmaddubsw a 14 9 14;
      vpmaddwd a 14 14 12;
      mov_r32_mem a rax ~base:rsp ~disp:(256 + ri * 4);
      vmovd_xmm_r32 a 15 rax;
      vpbroadcastd a 15 15;
      vpmulld a 14 14 15;
      vpaddd a ri ri 14;
      (* token 1 *)
      vpsignb a 14 13 10;
      vpmaddubsw a 14 11 14;
      vpmaddwd a 14 14 12;
      mov_r32_mem a rax ~base:rsp ~disp:(272 + ri * 4);
      vmovd_xmm_r32 a 15 rax;
      vpbroadcastd a 15 15;
      vpmulld a 14 14 15;
      vpaddd a (4 + ri) (4 + ri) 14
    done;
    add_r64_imm32 a rsi 128;
    add_r64_imm32 a rdx 8;
    add_r64_imm32 a rcx 32;
    add_r64_imm32 a r8  2;
    add_r64_imm32 a r9  32;
    add_r64_imm32 a r10 2;
    sub_r64_imm32 a rbx 1;
    jcc_lbl a 0x85 l_inner;
    (* Accumulate chunk c[0..7] >> sh_chunk into tot[0..7] *)
    vmovd_xmm_r32 a 15 r12;
    for k = 0 to 7 do
      vpsrad_xmm a k k 15;
      vmovdqu_load a 14 ~base:rsp ~disp:(k * 32);
      vpaddd a 14 14 k;
      vmovdqu_store a ~base:rsp ~disp:(k * 32) 14
    done;
    jmp_lbl a l_outer;
    bind_lbl a l_epi;
    for k = 0 to 7 do
      vmovdqu_load a 0 ~base:rsp ~disp:(k * 32);
      vpsrad_imm a 0 0 3;
      vextracti128 a 1 0 1;
      vpaddd_128 a 0 0 1;
      vpshufd_128 a 1 0 78;
      vpaddd_128 a 0 0 1;
      vpshufd_128 a 1 0 177;
      vpaddd_128 a 0 0 1;
      vmovd_r32_xmm a rax 0;
      mov_mem_r32 a ~base:rdi ~disp:(k * 4) rax
    done;
    add_r64_imm32 a rsp 312;
    pop_r64 a r12;
    pop_r64 a rbx;
    ret a
  );
  (* Whole-tile 4x1 raw_i16 (m9) GEMV kernel: zero calls, zero spills.
     void ptlf_mc_q8_tile4x1_raw_i16(int32_t out[4] [rdi], const int16_t * wi16 [rsi],
       const int16_t * wrel [rdx], const int16_t * xi16 [rcx], const int16_t * xrel [r8],
       size_t nb [r9], int sh_chunk [[rsp+8]]) *)
  def_fn "ptlf_mc_q8_tile4x1_raw_i16" (fun () ->
    let l_outer = fresh_lbl a in
    let l_ge2   = fresh_lbl a in
    let l_inner = fresh_lbl a in
    let l_epi   = fresh_lbl a in
    vpxor a 0 0 0; vpxor a 1 1 1; vpxor a 2 2 2; vpxor a 3 3 3;
    mov_r32_mem a rax ~base:rsp ~disp:8;
    xor_r32_r32 a r11 r11;
    test_r32_r32 a rax rax;
    cmovcc_r32 a 0x48 rax r11;
    vmovd_xmm_r32 a 15 rax; (* xmm15 = sh_chunk *)
    bind_lbl a l_outer;
    cmp_r64_imm32 a r9 0;
    jcc_lbl a 0x84 l_epi;
    mov_r64_imm64 a r10 2L;
    cmp_r64_r64 a r9 r10;
    jcc_lbl a 0x83 l_ge2;
    mov_r64_r64 a r10 r9;
    bind_lbl a l_ge2;
    sub_r64_r64 a r9 r10;
    vpxor a 4 4 4; vpxor a 5 5 5; vpxor a 6 6 6; vpxor a 7 7 7;
    bind_lbl a l_inner;
    vmovq_load_xmm a 13 ~base:rdx ~disp:0;
    movzx_r32_m16 a rax ~base:r8 ~disp:0;
    vmovd_xmm_r32 a 14 rax;
    vpbroadcastw_128 a 14 14;
    vpmulhrsw_128 a 13 13 14;
    vpmovsxwd_128 a 13 13;
    vmovdqu_load a 8 ~base:rcx ~disp:0;  (* vx_lo *)
    vmovdqu_load a 9 ~base:rcx ~disp:32; (* vx_hi *)
    for ri = 0 to 3 do
      vmovdqu_load a 10 ~base:rsi ~disp:(ri * 64);
      vmovdqu_load a 11 ~base:rsi ~disp:(ri * 64 + 32);
      vpmaddwd a 10 8 10;
      vpmaddwd a 11 9 11;
      vpaddd a 10 10 11;
      vpsrad_imm a 10 10 1;
      (match ri with
       | 0 -> vpbroadcastd a 12 13
       | 1 -> vpshufd_128 a 12 13 0x55; vpbroadcastd a 12 12
       | 2 -> vpshufd_128 a 12 13 0xAA; vpbroadcastd a 12 12
       | _ -> vpshufd_128 a 12 13 0xFF; vpbroadcastd a 12 12);
      vpmulld a 10 10 12;
      vpaddd a (4 + ri) (4 + ri) 10
    done;
    add_r64_imm32 a rsi 256;
    add_r64_imm32 a rdx 8;
    add_r64_imm32 a rcx 64;
    add_r64_imm32 a r8  2;
    sub_r64_imm32 a r10 1;
    jcc_lbl a 0x85 l_inner;
    for ri = 0 to 3 do
      vpsrad_xmm a (4 + ri) (4 + ri) 15;
      vpaddd a ri ri (4 + ri)
    done;
    jmp_lbl a l_outer;
    bind_lbl a l_epi;
    for ri = 0 to 3 do
      vpsrad_imm a ri ri 3;
      vextracti128 a 11 ri 1;
      vpaddd_128 a ri ri 11;
      vpshufd_128 a 11 ri 78;
      vpaddd_128 a ri ri 11;
      vpshufd_128 a 11 ri 177;
      vpaddd_128 a ri ri 11;
      vmovd_r32_xmm a rax ri;
      mov_mem_r32 a ~base:rdi ~disp:(ri * 4) rax
    done;
    ret a
  );
  (* Whole-tile 4x2 raw_i16 (m9) GEMM kernel: zero calls, zero inner spills.
     void ptlf_mc_q8_tile4x2_raw_i16(int32_t out[2][4] [rdi], const int16_t * wi16 [rsi],
       const int16_t * wrel [rdx], const int16_t * xi16_0 [rcx], const int16_t * xrel_0 [r8],
       const int16_t * xi16_1 [r9], const int16_t * xrel_1 [[rsp+8]],
       size_t nb [[rsp+16]], int sh_chunk [[rsp+24]]) *)
  def_fn "ptlf_mc_q8_tile4x2_raw_i16" (fun () ->
    let r12 = 12 in
    let l_outer = fresh_lbl a in
    let l_ge2   = fresh_lbl a in
    let l_inner = fresh_lbl a in
    let l_epi   = fresh_lbl a in
    push_r64 a rbx;
    push_r64 a r12;
    sub_r64_imm32 a rsp 312;
    mov_r64_mem a r10 ~base:rsp ~disp:336; (* xrel_1 *)
    mov_r64_mem a r11 ~base:rsp ~disp:344; (* nb *)
    mov_r32_mem a r12 ~base:rsp ~disp:352; (* sh_chunk *)
    xor_r32_r32 a rax rax;
    test_r32_r32 a r12 r12;
    cmovcc_r32 a 0x48 r12 rax;
    vpxor a 0 0 0;
    for k = 0 to 7 do vmovdqu_store a ~base:rsp ~disp:(k * 32) 0 done;
    bind_lbl a l_outer;
    cmp_r64_imm32 a r11 0;
    jcc_lbl a 0x84 l_epi;
    mov_r64_imm64 a rbx 2L;
    cmp_r64_r64 a r11 rbx;
    jcc_lbl a 0x83 l_ge2;
    mov_r64_r64 a rbx r11;
    bind_lbl a l_ge2;
    sub_r64_r64 a r11 rbx;
    for k = 0 to 7 do vpxor a k k k done;
    bind_lbl a l_inner;
    vmovq_load_xmm a 13 ~base:rdx ~disp:0;
    movzx_r32_m16 a rax ~base:r8 ~disp:0;
    vmovd_xmm_r32 a 14 rax;
    vpbroadcastw_128 a 14 14;
    vpmulhrsw_128 a 14 13 14;
    vpmovsxwd_128 a 14 14;
    vmovdqu_store_128 a ~base:rsp ~disp:256 14;
    movzx_r32_m16 a rax ~base:r10 ~disp:0;
    vmovd_xmm_r32 a 14 rax;
    vpbroadcastw_128 a 14 14;
    vpmulhrsw_128 a 14 13 14;
    vpmovsxwd_128 a 14 14;
    vmovdqu_store_128 a ~base:rsp ~disp:272 14;
    vmovdqu_load a 8  ~base:rcx ~disp:0;  (* vx0_lo *)
    vmovdqu_load a 9  ~base:rcx ~disp:32; (* vx0_hi *)
    vmovdqu_load a 10 ~base:r9  ~disp:0;  (* vx1_lo *)
    vmovdqu_load a 11 ~base:r9  ~disp:32; (* vx1_hi *)
    for ri = 0 to 3 do
      vmovdqu_load a 12 ~base:rsi ~disp:(ri * 64);      (* w_lo *)
      vmovdqu_load a 13 ~base:rsi ~disp:(ri * 64 + 32); (* w_hi *)
      (* token 0 *)
      vpmaddwd a 14 8 12;
      vpmaddwd a 15 9 13;
      vpaddd a 14 14 15;
      vpsrad_imm a 14 14 1;
      mov_r32_mem a rax ~base:rsp ~disp:(256 + ri * 4);
      vmovd_xmm_r32 a 15 rax;
      vpbroadcastd a 15 15;
      vpmulld a 14 14 15;
      vpaddd a ri ri 14;
      (* token 1 *)
      vpmaddwd a 14 10 12;
      vpmaddwd a 15 11 13;
      vpaddd a 14 14 15;
      vpsrad_imm a 14 14 1;
      mov_r32_mem a rax ~base:rsp ~disp:(272 + ri * 4);
      vmovd_xmm_r32 a 15 rax;
      vpbroadcastd a 15 15;
      vpmulld a 14 14 15;
      vpaddd a (4 + ri) (4 + ri) 14
    done;
    add_r64_imm32 a rsi 256;
    add_r64_imm32 a rdx 8;
    add_r64_imm32 a rcx 64;
    add_r64_imm32 a r8  2;
    add_r64_imm32 a r9  64;
    add_r64_imm32 a r10 2;
    sub_r64_imm32 a rbx 1;
    jcc_lbl a 0x85 l_inner;
    vmovd_xmm_r32 a 15 r12;
    for k = 0 to 7 do
      vpsrad_xmm a k k 15;
      vmovdqu_load a 14 ~base:rsp ~disp:(k * 32);
      vpaddd a 14 14 k;
      vmovdqu_store a ~base:rsp ~disp:(k * 32) 14
    done;
    jmp_lbl a l_outer;
    bind_lbl a l_epi;
    for k = 0 to 7 do
      vmovdqu_load a 0 ~base:rsp ~disp:(k * 32);
      vpsrad_imm a 0 0 3;
      vextracti128 a 1 0 1;
      vpaddd_128 a 0 0 1;
      vpshufd_128 a 1 0 78;
      vpaddd_128 a 0 0 1;
      vpshufd_128 a 1 0 177;
      vpaddd_128 a 0 0 1;
      vmovd_r32_xmm a rax 0;
      mov_mem_r32 a ~base:rdi ~disp:(k * 4) rax
    done;
    add_r64_imm32 a rsp 312;
    pop_r64 a r12;
    pop_r64 a rbx;
    ret a
  )

(* Callees lowered inline by compile_func (ICall match below).
   Each lowering may only clobber rax, rcx, rdx and vector regs 0..8, so the
   register allocator does not treat them as calls. compile_func fails if a
   listed callee is not lowered inline. *)
let x86_inline_callees = [
  "ptlf_isa_b8_set1"; "ptlf_isa_b8_add"; "ptlf_isa_b8_uadd"; "ptlf_isa_b8_sub";
  "ptlf_isa_b8_mullo"; "ptlf_isa_b8_and"; "ptlf_isa_b8_or"; "ptlf_isa_b8_xor";
  "ptlf_isa_b8_min"; "ptlf_isa_b8_max"; "ptlf_isa_b8_abs"; "ptlf_isa_b8_cmpgt";
  "ptlf_isa_b8_select"; "ptlf_isa_b8_sra_var"; "ptlf_isa_b8_lo_s16"; "ptlf_isa_b8_hi_s16";
  "ptlf_isa_b8_hmax"; "ptlf_isa_b8_hsum"; "ptlf_isa_b32_set1_i8"; "ptlf_isa_b32_u8_bias128";
  "ptlf_isa_b32_sad_u8"; "ptlf_isa_b16_pack_s32"; "ptlf_isa_b32_pack_s16";
  "ptlf_isa_b8_dpwssd"; "ptlf_isa_b8_dpbusd";
  "ptlf_isa_b8_mac_i8"; "ptlf_ext_isa_mac_i8_b8"; "ptlf_ext_m_mulhrs_s16";
  "ptlf_ext_oracle_block_scale_q16"; "ptlf_ext_oracle_block_accum";
  "ptlf_ext_isa_chunk_acc_b8"; "ptlf_ext_isa_hsum8_shr3_b8"; "ptlf_ext_isa_dot32_i16_b32";
  "ptlf_isa_b8_lut_trib"; "ptlf_isa_b8_lut_mant"; "ptlf_isa_b8_dot_i16";
  "ptlf_isa_b8_mac_m9"; "ptlf_ext_isa_mac_m9_b8"; "ptlf_isa_b8_dot_i16_i8";
  "ptlf_isa_b8_bfly4"; "ptlf_isa_b8_bfly2"; "ptlf_isa_b8_bfly1";
  "ptlf_isa_b8_sdot_i8"; "ptlf_isa_b8_dpbusd_pair";
  "ptlf_isa_b8_mac2x2_i8"; "ptlf_ext_isa_mac2x2_i8_b8";
  "ptlf_isa_b32_oracle_dot_i8"; "ptlf_isa_b32_oracle_bit_mask"; "ptlf_isa_b32_oracle_shuf_mask";
  "ptlf_isa_b32_oracle_dot_i8_pre"; "ptlf_ext_isa_wsum_v_i16_mac_b32"; "ptlf_ext_isa_sra_add_b32";
  "ptlf_ext_isa_amx_epilogue_b8"; "ptlf_isa_b16_mulhrs_bcast";
  "ptlf_isa_b32_abs_i8"; "ptlf_isa_b8_mac_i8_tab"; "ptlf_isa_b16_mulhrs_tab4";
]

let x86_inline_callee_tbl =
  let t = Hashtbl.create 64 in
  List.iter (fun n -> Hashtbl.replace t n ()) x86_inline_callees;
  t

let x86_is_inline_callee name = Hashtbl.mem x86_inline_callee_tbl name

(* inline lowerings that write only ymm0..ymm4 and GPR scratch *)
let x86_low_vec_scratch_callees = [
  "ptlf_isa_b8_set1"; "ptlf_isa_b8_mac_i8"; "ptlf_ext_isa_mac_i8_b8";
  "ptlf_ext_m_mulhrs_s16"; "ptlf_ext_isa_chunk_acc_b8"; "ptlf_ext_isa_hsum8_shr3_b8"; "ptlf_isa_b8_hsum";
  "ptlf_isa_b32_abs_i8"; "ptlf_isa_b8_mac_i8_tab"; "ptlf_isa_b16_mulhrs_tab4";
]

(* ---- Compile a single MIR function to x86-64 machine code ---- *)

let compile_func (isa : x86_isa) (a : asm) (structs : (string, struct_def) Hashtbl.t) (fn : func) : sym =
  let vec_bytes = match isa with AVX2 -> 32 | AVX512_AMX -> 64 in
  let vec_load reg ~base ~disp =
    match isa with
    | AVX2 -> vmovdqu_load a reg ~base ~disp
    | AVX512_AMX -> z_vmovdqu32_load a reg ~base ~disp
  in
  let vec_store ~base ~disp reg =
    match isa with
    | AVX2 -> vmovdqu_store a ~base ~disp reg
    | AVX512_AMX -> z_vmovdqu32_store a ~base ~disp reg
  in
  let start_off = cur_off a in
  let ret_sz = ty_size structs fn.fn_ret in
  let has_sret = match fn.fn_ret with TStruct _ when ret_sz > 16 -> true | _ -> false in

  (* Assign negative rbp offsets to every vreg + sret slot *)
  let slots = Hashtbl.create (Hashtbl.length fn.fn_vregs + 4) in
  let cur_sp = ref 0 in
  let alloc_slot sz align =
    let s = (!cur_sp + sz + align - 1) land (lnot (align - 1)) in
    cur_sp := s;
    -s
  in
  let sret_slot = if has_sret then alloc_slot 8 8 else 0 in
  let n_vregs = Hashtbl.length fn.fn_vregs in
  for v = 0 to n_vregs - 1 do
    match Hashtbl.find_opt fn.fn_vregs v with
    | None -> ()
    | Some t ->
      let sz = match t with TV16 | TV32 -> vec_bytes | _ -> ty_size structs t in
      let al = if sz >= 32 then 16 else if sz >= 8 then 8 else 4 in
      Hashtbl.add slots v (alloc_slot sz al)
  done;

  (* Allocate stack space for IAlloca buffers *)
  let alloca_slots = Hashtbl.create 8 in
  List.iter (fun blk ->
    List.iter (function
      | IAlloca (dst, sz) ->
        Hashtbl.add alloca_slots dst (alloc_slot sz 16)
      | _ -> ()
    ) blk.b_instrs
  ) fn.fn_blocks;

  (* Extra outgoing stack space for calls with >6 int args or >16B struct args *)
  let max_out_stack = ref 0 in
  List.iter (fun blk ->
    List.iter (function
      | ICall (_, _, args) | ICallVoid (_, args) ->
        let need = List.fold_left (fun acc av ->
          let sz = match Hashtbl.find_opt fn.fn_vregs av with
            | Some t -> max vec_bytes ((ty_size structs t + 7) land (lnot 7))
            | None -> vec_bytes
          in
          acc + sz
        ) 0 args in
        if need > !max_out_stack then max_out_stack := need
      | _ -> ()
    ) blk.b_instrs
  ) fn.fn_blocks;

  (* Run graph-coloring register allocator (GPR + vector, coalescing + call-site splitting) *)
  (* ymm5..ymm8 are free when every lowering in fn uses only ymm0..ymm4 as scratch *)
  let low_vec_scratch =
    isa = AVX2 &&
    List.for_all (fun blk ->
      List.for_all (function
        | IConstI32 _ | IConstI64 _ | ILeaSym _ | IAlloca _ | IMov _
        | II32ToI64S _ | II32ToI64Z _ | II64ToI32 _ | IUnop _ | IBinop _ | IBinop64 _
        | IPtrAdd _ | ILoad _ | IStore _ | IB256LoadU _ | IB256StoreU _ | IB8ShiftImm _ -> true
        | ICall (_, callee, _) -> List.mem callee x86_low_vec_scratch_callees
        | _ -> false
      ) blk.b_instrs
    ) fn.fn_blocks
  in
  let tregs : Regalloc.target_regs = {
    gpr_callee = [3; 12; 13; 14; 15]; (* rbx, r12..r15 *)
    gpr_caller = [10; 11];            (* r10, r11 *)
    vec_caller = (if low_vec_scratch then [5; 6; 7; 8] else []) @ [9; 10; 11; 12; 13; 14; 15];
    allow_b256 = true;
    inline_callee = x86_is_inline_callee;
    inline_shifts = true;
  } in
  let ra = Regalloc.allocate tregs fn in
  let callee_slots = List.map (fun r -> (r, alloc_slot 8 8)) ra.used_gpr_callee in

  (* vregs with exactly one def that is a constant; such operands become immediates *)
  let n_defs = Hashtbl.create 64 in
  let k32_tbl = Hashtbl.create 32 and k64_tbl = Hashtbl.create 32 in
  let bump v = Hashtbl.replace n_defs v (1 + Option.value ~default:0 (Hashtbl.find_opt n_defs v)) in
  List.iteri (fun i _ -> bump i) fn.fn_params;
  List.iter (fun blk ->
    List.iter (fun ins ->
      let defs, _, _, _ = Regalloc.instr_def_use tregs ins in
      List.iter bump defs;
      match ins with
      | IConstI32 (d, k) -> Hashtbl.replace k32_tbl d k
      | IConstI64 (d, k) -> Hashtbl.replace k64_tbl d k
      | _ -> ()
    ) blk.b_instrs
  ) fn.fn_blocks;
  let single_def v = Hashtbl.find_opt n_defs v = Some 1 in
  (* signed 32-bit value of an i32 constant operand *)
  let const_i32 v =
    if single_def v then Option.map (fun k -> Int32.to_int (Int32.of_int k)) (Hashtbl.find_opt k32_tbl v)
    else None
  in
  (* i64 constant operand that fits a sign-extended imm32 *)
  let const_i64_imm32 v =
    if not (single_def v) then None
    else match Hashtbl.find_opt k64_tbl v with
      | Some k when Int64.compare k (-2147483648L) >= 0 && Int64.compare k 2147483647L <= 0 -> Some (Int64.to_int k)
      | _ -> None
  in
  let fold32_op = function
    | BAdd | BU32Add | BSub | BU32Sub | BMul | BU32Mul | BAnd | BAsr | BLsl | BU32Shr
    | BCmpEq | BCmpNe | BCmpLt | BCmpLe | BCmpGt | BCmpGe -> true
    | _ -> false
  in
  let fold64_op = function B64UDiv | B64URem | B64Or | B64Xor -> false | _ -> true in
  (* uses that still read the vreg after immediate folding; a constant with none is not materialised *)
  let live_uses = Hashtbl.create 64 in
  let add_use v = Hashtbl.replace live_uses v (1 + Option.value ~default:0 (Hashtbl.find_opt live_uses v)) in
  List.iter (fun blk ->
    List.iter (fun ins ->
      let _, uses, _, _ = Regalloc.instr_def_use tregs ins in
      let folded = match ins with
        | IBinop (_, op, _, vb) when fold32_op op && const_i32 vb <> None -> Some vb
        | IBinop64 (_, op, _, vb) when fold64_op op && const_i64_imm32 vb <> None -> Some vb
        | IPtrAdd (_, _, off) when const_i64_imm32 off <> None -> Some off
        | _ -> None
      in
      let rec drop_one = function
        | [] -> []
        | u :: rest -> if Some u = folded then rest else u :: drop_one rest
      in
      List.iter add_use (List.rev (drop_one (List.rev uses)))
    ) blk.b_instrs;
    let tuses, _ = Regalloc.term_uses_succs blk.b_term in
    List.iter add_use tuses
  ) fn.fn_blocks;
  let const_unused v = single_def v && not (Hashtbl.mem live_uses v) in

  let frame_size = ((!cur_sp + !max_out_stack + 15) land (lnot 15)) in

  (* Prologue *)
  push_r64 a rbp;
  mov_r64_r64 a rbp rsp;
  if frame_size > 0 then sub_r64_imm32 a rsp frame_size;
  List.iter (fun (r, disp) -> mov_mem_r64 a ~base:rbp ~disp r) callee_slots;

  let slot v = Hashtbl.find slots v in
  let vty v = Hashtbl.find fn.fn_vregs v in
  let vec_mov d s =
    if d <> s then
      match isa with
      | AVX2 -> vpor a d s s
      | AVX512_AMX -> z_vpord a d s s
  in
  let load_i32 reg v =
    match Hashtbl.find_opt ra.gpr_reg v with
    | Some r -> if reg <> r then mov_r32_r32 a reg r
    | None -> mov_r32_mem a reg ~base:rbp ~disp:(slot v)
  in
  let store_i32 v reg =
    match Hashtbl.find_opt ra.gpr_reg v with
    | Some r -> if r <> reg then mov_r32_r32 a r reg
    | None -> mov_mem_r32 a ~base:rbp ~disp:(slot v) reg
  in
  let load_i64 reg v =
    match Hashtbl.find_opt ra.gpr_reg v with
    | Some r -> if reg <> r then mov_r64_r64 a reg r
    | None -> mov_r64_mem a reg ~base:rbp ~disp:(slot v)
  in
  let store_i64 v reg =
    match Hashtbl.find_opt ra.gpr_reg v with
    | Some r -> if r <> reg then mov_r64_r64 a r reg
    | None -> mov_mem_r64 a ~base:rbp ~disp:(slot v) reg
  in
  let load_v reg v =
    match Hashtbl.find_opt ra.vec_reg v with
    | Some r -> vec_mov reg r
    | None -> vec_load reg ~base:rbp ~disp:(slot v)
  in
  let store_v v reg =
    match Hashtbl.find_opt ra.vec_reg v with
    | Some r -> vec_mov r reg
    | None -> vec_store ~base:rbp ~disp:(slot v) reg
  in
  let load_b256 reg v =
    match Hashtbl.find_opt ra.vec_reg v with
    | Some r -> if reg <> r then vpor a reg r r
    | None -> vmovdqu_load a reg ~base:rbp ~disp:(slot v)
  in
  let store_b256 v reg =
    match Hashtbl.find_opt ra.vec_reg v with
    | Some r -> if r <> reg then vpor a r reg reg
    | None -> vmovdqu_store a ~base:rbp ~disp:(slot v) reg
  in
  (* register that holds TB256 [v]; a spilled [v] is loaded into [scratch] *)
  let vsrc scratch v =
    match Hashtbl.find_opt ra.vec_reg v with
    | Some r -> r
    | None -> vmovdqu_load a scratch ~base:rbp ~disp:(slot v); scratch
  in
  (* lanes[i] = (p0 + p1) * sc for vpmaddubsw pairs in [p] (ptlf_simd_maddwd_scale_mac_lane).
     sc in i16 range: one vpmaddwd with broadcast sc; else vpmaddwd(1) + vpmulld.
     Clobbers rax, rcx and [tmp]. *)
  let emit_pairs_times_scale ~p ~tmp vsc =
    let l_slow = fresh_lbl a and l_done = fresh_lbl a in
    load_i32 rax vsc;
    movsx_r32_r16 a rcx rax;
    cmp_r32_r32 a rcx rax;
    jcc_lbl a 0x85 l_slow;
    vmovd_xmm_r32 a tmp rax; vpbroadcastw a tmp tmp;
    vpmaddwd a p p tmp;
    jmp_lbl a l_done;
    bind_lbl a l_slow;
    vpcmpeqw a tmp tmp tmp; vpsrlw_imm a tmp tmp 15;
    vpmaddwd a p p tmp;
    vmovd_xmm_r32 a tmp rax; vpbroadcastd a tmp tmp;
    vpmulld a p p tmp;
    bind_lbl a l_done
  in

  (* Save incoming ABI parameters into their assigned regs or stack slots *)
  let gpr_idx = ref 0 in
  let xmm_idx = ref 0 in
  let stack_arg_off = ref 16 in (* [rbp + 16] is first stack arg *)
  if has_sret then begin
    mov_mem_r64 a ~base:rbp ~disp:sret_slot arg_gprs.(!gpr_idx);
    incr gpr_idx
  end;
  List.iteri (fun i (_, pt) ->
    let disp = Hashtbl.find slots i in
    match pt with
    | TI32 ->
      if !gpr_idx < 6 then begin
        store_i32 i arg_gprs.(!gpr_idx);
        incr gpr_idx
      end else begin
        mov_r32_mem a rax ~base:rbp ~disp:!stack_arg_off;
        store_i32 i rax;
        stack_arg_off := !stack_arg_off + 8
      end
    | TI64 | TPtr ->
      if !gpr_idx < 6 then begin
        store_i64 i arg_gprs.(!gpr_idx);
        incr gpr_idx
      end else begin
        mov_r64_mem a rax ~base:rbp ~disp:!stack_arg_off;
        store_i64 i rax;
        stack_arg_off := !stack_arg_off + 8
      end
    | TVoid -> ()
    | TB256 ->
      if !xmm_idx < 8 then begin
        store_b256 i !xmm_idx;
        incr xmm_idx
      end else begin
        vmovdqu_load a 0 ~base:rbp ~disp:!stack_arg_off;
        store_b256 i 0;
        stack_arg_off := !stack_arg_off + 32
      end
    | TV16 | TV32 ->
      if !xmm_idx < 8 then begin
        store_v i !xmm_idx;
        incr xmm_idx
      end else begin
        vec_load 0 ~base:rbp ~disp:!stack_arg_off;
        store_v i 0;
        stack_arg_off := !stack_arg_off + vec_bytes
      end
    | TStruct _ ->
      let sz = ty_size structs pt in
      if sz <= 8 && !gpr_idx < 6 then begin
        mov_mem_r64 a ~base:rbp ~disp arg_gprs.(!gpr_idx);
        incr gpr_idx
      end else if sz > 8 && sz <= 16 && !gpr_idx + 1 < 6 then begin
        mov_mem_r64 a ~base:rbp ~disp arg_gprs.(!gpr_idx);
        mov_mem_r64 a ~base:rbp ~disp:(disp + 8) arg_gprs.(!gpr_idx + 1);
        gpr_idx := !gpr_idx + 2
      end else begin
        (* MEMORY class: copy from caller stack [rbp + stack_arg_off] *)
        let n_dwords = (sz + 3) / 4 in
        for k = 0 to n_dwords - 1 do
          mov_r32_mem a rax ~base:rbp ~disp:(!stack_arg_off + k * 4);
          mov_mem_r32 a ~base:rbp ~disp:(disp + k * 4) rax
        done;
        stack_arg_off := !stack_arg_off + ((sz + 7) land (lnot 7))
      end
  ) fn.fn_params;

  let copy_mem ~dst_base ~dst_disp ~src_base ~src_disp sz =
    let off = ref 0 in
    while !off + 8 <= sz do
      mov_r64_mem a rax ~base:src_base ~disp:(src_disp + !off);
      mov_mem_r64 a ~base:dst_base ~disp:(dst_disp + !off) rax;
      off := !off + 8
    done;
    while !off + 4 <= sz do
      mov_r32_mem a rax ~base:src_base ~disp:(src_disp + !off);
      mov_mem_r32 a ~base:dst_base ~disp:(dst_disp + !off) rax;
      off := !off + 4
    done
  in

  (* Map MIR block labels to unique asm labels *)
  let blk_lbls = Hashtbl.create (List.length fn.fn_blocks + 2) in
  List.iter (fun b -> Hashtbl.add blk_lbls b.b_label (fresh_lbl a)) fn.fn_blocks;

  let emit_instr = function
    | IConstI32 (dst, _) | IConstI64 (dst, _) when const_unused dst -> ()
    | IConstI32 (dst, imm) ->
      mov_r32_imm32 a rax imm;
      store_i32 dst rax
    | IConstI64 (dst, imm) ->
      mov_r64_imm64 a rax imm;
      store_i64 dst rax
    | ILeaSym (dst, sym) ->
      lea_r64_sym a rax (".L_" ^ sym);
      store_i64 dst rax
    | IAlloca (dst, _) ->
      lea_r64_mem a rax ~base:rbp ~disp:(Hashtbl.find alloca_slots dst);
      store_i64 dst rax
    | IMov (dst, src) ->
      let t = vty dst in
      (match t with
       | TVoid -> ()
       | TI32 ->
         (match Hashtbl.find_opt ra.gpr_reg dst, Hashtbl.find_opt ra.gpr_reg src with
          | Some rd, Some rs -> if rd <> rs then mov_r32_r32 a rd rs
          | Some rd, None -> load_i32 rd src
          | None, Some rs -> store_i32 dst rs
          | None, None -> load_i32 rax src; store_i32 dst rax)
       | TI64 | TPtr ->
         (match Hashtbl.find_opt ra.gpr_reg dst, Hashtbl.find_opt ra.gpr_reg src with
          | Some rd, Some rs -> if rd <> rs then mov_r64_r64 a rd rs
          | Some rd, None -> load_i64 rd src
          | None, Some rs -> store_i64 dst rs
          | None, None -> load_i64 rax src; store_i64 dst rax)
       | TV16 | TV32 ->
         (match Hashtbl.find_opt ra.vec_reg dst, Hashtbl.find_opt ra.vec_reg src with
          | Some rd, Some rs -> vec_mov rd rs
          | Some rd, None -> load_v rd src
          | None, Some rs -> store_v dst rs
          | None, None -> load_v 0 src; store_v dst 0)
       | TB256 ->
         (match Hashtbl.find_opt ra.vec_reg dst, Hashtbl.find_opt ra.vec_reg src with
          | Some rd, Some rs -> if rd <> rs then vpor a rd rs rs
          | Some rd, None -> load_b256 rd src
          | None, Some rs -> store_b256 dst rs
          | None, None -> load_b256 0 src; store_b256 dst 0)
       | TStruct _ ->
         copy_mem ~dst_base:rbp ~dst_disp:(slot dst) ~src_base:rbp ~src_disp:(slot src) (ty_size structs t))
    | II32ToI64S (dst, src) ->
      load_i32 rax src; movsxd_r64_r32 a rax rax;
      store_i64 dst rax
    | II32ToI64Z (dst, src) ->
      load_i32 rax src;
      store_i64 dst rax
    | II64ToI32 (dst, src) ->
      load_i32 rax src;
      store_i32 dst rax
    | IBinop64 (dst, op, va, vb) when fold64_op op && const_i64_imm32 vb <> None ->
      let k = Option.get (const_i64_imm32 vb) in
      let cmp_set cc = load_i64 rdi va; cmp_r64_imm32 a rdi k; setcc_al a cc; movzx_r32_al a rax; store_i32 dst rax in
      let tr = match Hashtbl.find_opt ra.gpr_reg dst with Some r -> r | None -> rax in
      (match op with
       | B64Add -> load_i64 tr va; if k <> 0 then add_r64_imm32 a tr k; store_i64 dst tr
       | B64Sub -> load_i64 tr va; if k <> 0 then sub_r64_imm32 a tr k; store_i64 dst tr
       | B64Mul -> load_i64 tr va; imul_r64_imm32 a tr tr k; store_i64 dst tr
       | B64And -> load_i64 tr va; and_r64_imm32 a tr k; store_i64 dst tr
       | B64Shl -> load_i64 tr va; if k land 63 <> 0 then shl_r64_imm8 a tr (k land 63); store_i64 dst tr
       | B64Shr -> load_i64 tr va; if k land 63 <> 0 then shr_r64_imm8 a tr (k land 63); store_i64 dst tr
       | B64CmpEq  -> cmp_set 0x94
       | B64CmpNe  -> cmp_set 0x95
       | B64CmpULt -> cmp_set 0x92
       | B64CmpULe -> cmp_set 0x96
       | B64CmpUGt -> cmp_set 0x97
       | B64CmpUGe -> cmp_set 0x93
       | B64UDiv | B64URem | B64Or | B64Xor -> assert false)
    | IBinop64 (dst, op, va, vb) ->
      load_i64 rdi va;
      load_i64 rsi vb;
      (match op with
       | B64Add -> mov_r64_r64 a rax rdi; add_r64_r64 a rax rsi; store_i64 dst rax
       | B64Sub -> mov_r64_r64 a rax rdi; sub_r64_r64 a rax rsi; store_i64 dst rax
       | B64Mul -> mov_r64_r64 a rax rdi; imul_r64_r64 a rax rsi; store_i64 dst rax
       | B64And -> mov_r64_r64 a rax rdi; and_r64_r64 a rax rsi; store_i64 dst rax
       | B64Or  -> mov_r64_r64 a rax rdi; or_r64_r64 a rax rsi; store_i64 dst rax
       | B64Xor -> mov_r64_r64 a rax rdi; xor_r64_r64 a rax rsi; store_i64 dst rax
       | B64Shl -> mov_r64_r64 a rax rdi; mov_r64_r64 a rcx rsi; shl_r64_cl a rax; store_i64 dst rax
       | B64Shr -> mov_r64_r64 a rax rdi; mov_r64_r64 a rcx rsi; shr_r64_cl a rax; store_i64 dst rax
       | B64UDiv -> mov_r64_r64 a rax rdi; xor_r32_r32 a rdx rdx; div_r64 a rsi; store_i64 dst rax
       | B64URem -> mov_r64_r64 a rax rdi; xor_r32_r32 a rdx rdx; div_r64 a rsi; store_i64 dst rdx
       | B64CmpEq  -> cmp_r64_r64 a rdi rsi; setcc_al a 0x94; movzx_r32_al a rax; store_i32 dst rax
       | B64CmpNe  -> cmp_r64_r64 a rdi rsi; setcc_al a 0x95; movzx_r32_al a rax; store_i32 dst rax
       | B64CmpULt -> cmp_r64_r64 a rdi rsi; setcc_al a 0x92; movzx_r32_al a rax; store_i32 dst rax
       | B64CmpULe -> cmp_r64_r64 a rdi rsi; setcc_al a 0x96; movzx_r32_al a rax; store_i32 dst rax
       | B64CmpUGt -> cmp_r64_r64 a rdi rsi; setcc_al a 0x97; movzx_r32_al a rax; store_i32 dst rax
       | B64CmpUGe -> cmp_r64_r64 a rdi rsi; setcc_al a 0x93; movzx_r32_al a rax; store_i32 dst rax)
    | IPtrAdd (dst, bp, off) ->
      let tr = match Hashtbl.find_opt ra.gpr_reg dst with Some r -> r | None -> rax in
      (match const_i64_imm32 off with
       | Some k -> load_i64 tr bp; if k <> 0 then add_r64_imm32 a tr k
       | None -> load_i64 rcx off; load_i64 tr bp; add_r64_r64 a tr rcx);
      store_i64 dst tr
    | ILoad (dst, w, ptr, disp) ->
      let base = match Hashtbl.find_opt ra.gpr_reg ptr with
        | Some r -> r
        | None -> load_i64 rcx ptr; rcx
      in
      let tr = match Hashtbl.find_opt ra.gpr_reg dst with Some r -> r | None -> rax in
      (match w with
       | WU8  -> movzx_r32_m8 a tr ~base ~disp; store_i32 dst tr
       | WI8  -> movsx_r32_m8 a tr ~base ~disp; store_i32 dst tr
       | WU16 -> movzx_r32_m16 a tr ~base ~disp; store_i32 dst tr
       | WI16 -> movsx_r32_m16 a tr ~base ~disp; store_i32 dst tr
       | WI32 -> mov_r32_mem a tr ~base ~disp; store_i32 dst tr
       | WI64 -> mov_r64_mem a tr ~base ~disp; store_i64 dst tr)
    | IStore (w, ptr, disp, v) ->
      let base = match Hashtbl.find_opt ra.gpr_reg ptr with
        | Some r -> r
        | None -> load_i64 rcx ptr; rcx
      in
      let vr = match Hashtbl.find_opt ra.gpr_reg v with
        | Some r -> r
        | None -> (match w with WI64 -> load_i64 rax v | _ -> load_i32 rax v); rax
      in
      (match w with
       | WU8 | WI8   -> mov_m8_r8 a ~base ~disp vr
       | WU16 | WI16 -> mov_m16_r16 a ~base ~disp vr
       | WI32        -> mov_mem_r32 a ~base ~disp vr
       | WI64        -> mov_mem_r64 a ~base ~disp vr)
    | IUnop (dst, op, src) ->
      load_i32 rdi src;
      (match op with
       | UNeg -> mov_r32_r32 a rax rdi; neg_r32 a rax
       | UNotBool -> xor_r32_r32 a rax rax; test_r32_r32 a rdi rdi; setcc_al a 0x94; movzx_r32_al a rax
       | UAbs -> call_sym a "ptlf_ext_abs"
       | UZToNat -> call_sym a "ptlf_ext_z_to_nat");
      store_i32 dst rax
    | IBinop (dst, op, va, vb) when fold32_op op && const_i32 vb <> None ->
      let k = Option.get (const_i32 vb) in
      let tr = match Hashtbl.find_opt ra.gpr_reg dst with Some r -> r | None -> rax in
      let cmp_set cc = load_i32 rdi va; cmp_r32_imm32 a rdi k; setcc_al a cc; movzx_r32_al a rax; store_i32 dst rax in
      let arith f = load_i32 tr va; f (); store_i32 dst tr in
      (match op with
       | BAdd | BU32Add -> arith (fun () -> if k <> 0 then add_r32_imm32 a tr k)
       | BSub | BU32Sub -> arith (fun () -> if k <> 0 then sub_r32_imm32 a tr k)
       | BMul | BU32Mul -> arith (fun () -> imul_r32_imm32 a tr tr k)
       | BAnd -> arith (fun () -> and_r32_imm32 a tr k)
       (* shift counts are clamped at compile time exactly as in ptlf_ext_asr / _lsl / _u32_shr *)
       | BAsr -> arith (fun () -> if k > 0 then sar_r32_imm8 a tr (min k 31))
       | BLsl -> arith (fun () -> if k >= 32 then xor_r32_r32 a tr tr else if k > 0 then shl_r32_imm8 a tr k)
       | BU32Shr -> arith (fun () -> if k >= 32 then xor_r32_r32 a tr tr else if k > 0 then shr_r32_imm8 a tr k)
       | BCmpEq -> cmp_set 0x94
       | BCmpNe -> cmp_set 0x95
       | BCmpLt -> cmp_set 0x9C
       | BCmpLe -> cmp_set 0x9E
       | BCmpGt -> cmp_set 0x9F
       | BCmpGe -> cmp_set 0x9D
       | _ -> assert false)
    | IBinop (dst, op, va, vb) ->
      load_i32 rdi va;
      load_i32 rsi vb;
      (match op with
       | BAdd | BU32Add -> mov_r32_r32 a rax rdi; add_r32_r32 a rax rsi
       | BSub | BU32Sub -> mov_r32_r32 a rax rdi; sub_r32_r32 a rax rsi
       | BMul | BU32Mul -> mov_r32_r32 a rax rdi; imul_r32_r32 a rax rsi
       | BAnd -> mov_r32_r32 a rax rdi; and_r32_r32 a rax rsi
       | BOr  -> mov_r32_r32 a rax rdi; or_r32_r32 a rax rsi
       | BXor -> mov_r32_r32 a rax rdi; xor_r32_r32 a rax rsi
       | BMin -> mov_r32_r32 a rax rdi; cmp_r32_r32 a rdi rsi; cmovcc_r32 a 0x4F rax rsi
       | BMax -> mov_r32_r32 a rax rdi; cmp_r32_r32 a rdi rsi; cmovcc_r32 a 0x4C rax rsi
       | BCmpEq -> cmp_r32_r32 a rdi rsi; setcc_al a 0x94; movzx_r32_al a rax
       | BCmpNe -> cmp_r32_r32 a rdi rsi; setcc_al a 0x95; movzx_r32_al a rax
       | BCmpLt -> cmp_r32_r32 a rdi rsi; setcc_al a 0x9C; movzx_r32_al a rax
       | BCmpLe -> cmp_r32_r32 a rdi rsi; setcc_al a 0x9E; movzx_r32_al a rax
       | BCmpGt -> cmp_r32_r32 a rdi rsi; setcc_al a 0x9F; movzx_r32_al a rax
       | BCmpGe -> cmp_r32_r32 a rdi rsi; setcc_al a 0x9D; movzx_r32_al a rax
       | BZDiv    -> call_sym a "ptlf_ext_zdiv"
       | BZMod    -> call_sym a "ptlf_ext_zmod"
       | BZPow    -> call_sym a "ptlf_ext_zpow"
       | BAsr ->
         (* same result as ptlf_ext_asr: shift count clamped to [0, 31] *)
         mov_r32_r32 a rcx rsi;
         xor_r32_r32 a rdx rdx;
         test_r32_r32 a rcx rcx;
         cmovcc_r32 a 0x4C rcx rdx; (* cmovl *)
         mov_r32_imm32 a rdx 31;
         cmp_r32_r32 a rcx rdx;
         cmovcc_r32 a 0x4F rcx rdx; (* cmovg *)
         mov_r32_r32 a rax rdi;
         sar_r32_cl a rax
       | BLsl ->
         (* same result as ptlf_ext_lsl: n <= 0 -> a, n >= 32 -> 0 *)
         mov_r32_r32 a rcx rsi;
         xor_r32_r32 a rdx rdx;
         test_r32_r32 a rcx rcx;
         cmovcc_r32 a 0x4C rcx rdx; (* cmovl *)
         mov_r32_r32 a rax rdi;
         shl_r32_cl a rax;
         cmp_r32_imm32 a rsi 32;
         cmovcc_r32 a 0x4D rax rdx (* cmovge *)
       | BTestBit -> call_sym a "ptlf_ext_testbit"
       | BU32Shr ->
         (* same result as ptlf_ext_u32_shr: n <= 0 -> a, n >= 32 -> 0 *)
         mov_r32_r32 a rcx rsi;
         xor_r32_r32 a rdx rdx;
         test_r32_r32 a rcx rcx;
         cmovcc_r32 a 0x4C rcx rdx; (* cmovl *)
         mov_r32_r32 a rax rdi;
         shr_r32_cl a rax;
         cmp_r32_imm32 a rsi 32;
         cmovcc_r32 a 0x4D rax rdx (* cmovge *)
       | BU32Div  -> call_sym a "ptlf_ext_u32_div"
       | BU32Mod  -> call_sym a "ptlf_ext_u32_mod");
      store_i32 dst rax
    | INth (dst, idx, sym, len, def) ->
      load_i32 rdi idx;
      lea_r64_sym a rsi (".L_" ^ sym);
      mov_r32_imm32 a rdx len;
      load_i32 rcx def;
      call_sym a "ptlf_ext_nth";
      store_i32 dst rax
    | IStructMake (dst, sname, fvals) ->
      let sd = Hashtbl.find structs sname in
      let dst_disp = slot dst in
      List.iteri (fun i fv ->
        let (_, ft) = List.nth sd.sd_fields i in
        let foff = field_offset structs sname i in
        match ft with
        | TI32 -> load_i32 rax fv; mov_mem_r32 a ~base:rbp ~disp:(dst_disp + foff) rax
        | TI64 | TPtr -> load_i64 rax fv; mov_mem_r64 a ~base:rbp ~disp:(dst_disp + foff) rax
        | TB256 -> load_b256 0 fv; vmovdqu_store a ~base:rbp ~disp:(dst_disp + foff) 0
        | TV16 | TV32 -> load_v 0 fv; vec_store ~base:rbp ~disp:(dst_disp + foff) 0
        | _ -> copy_mem ~dst_base:rbp ~dst_disp:(dst_disp + foff) ~src_base:rbp ~src_disp:(slot fv) (ty_size structs ft)
      ) fvals
    | IStructGet (dst, src, sname, fidx) ->
      let sd = Hashtbl.find structs sname in
      let (_, ft) = List.nth sd.sd_fields fidx in
      let foff = field_offset structs sname fidx in
      (match ft with
       | TI32 -> mov_r32_mem a rax ~base:rbp ~disp:(slot src + foff); store_i32 dst rax
       | TI64 | TPtr -> mov_r64_mem a rax ~base:rbp ~disp:(slot src + foff); store_i64 dst rax
       | TB256 -> vmovdqu_load a 0 ~base:rbp ~disp:(slot src + foff); store_b256 dst 0
       | TV16 | TV32 -> vec_load 0 ~base:rbp ~disp:(slot src + foff); store_v dst 0
       | _ -> copy_mem ~dst_base:rbp ~dst_disp:(slot dst) ~src_base:rbp ~src_disp:(slot src + foff) (ty_size structs ft))
    | ICall (dst, callee, args) ->
      let inline_b8_handled =
        match callee, args with
        | "ptlf_isa_b8_set1", [vx] ->
          load_i32 rax vx; vmovd_xmm_r32 a 0 rax; vpbroadcastd a 0 0; store_b256 dst 0; true
        | ("ptlf_isa_b8_add" | "ptlf_isa_b8_uadd"), [va; vb] ->
          load_b256 0 va; load_b256 1 vb; vpaddd a 0 0 1; store_b256 dst 0; true
        | "ptlf_isa_b8_sub", [va; vb] ->
          load_b256 0 va; load_b256 1 vb; vpsubd a 0 0 1; store_b256 dst 0; true
        | "ptlf_isa_b8_mullo", [va; vb] ->
          load_b256 0 va; load_b256 1 vb; vpmulld a 0 0 1; store_b256 dst 0; true
        | "ptlf_isa_b8_and", [va; vb] ->
          load_b256 0 va; load_b256 1 vb; vpand a 0 0 1; store_b256 dst 0; true
        | "ptlf_isa_b8_or", [va; vb] ->
          load_b256 0 va; load_b256 1 vb; vpor a 0 0 1; store_b256 dst 0; true
        | "ptlf_isa_b8_xor", [va; vb] ->
          load_b256 0 va; load_b256 1 vb; vpxor a 0 0 1; store_b256 dst 0; true
        | "ptlf_isa_b8_min", [va; vb] ->
          load_b256 0 va; load_b256 1 vb; vpminsd a 0 0 1; store_b256 dst 0; true
        | "ptlf_isa_b8_max", [va; vb] ->
          load_b256 0 va; load_b256 1 vb; vpmaxsd a 0 0 1; store_b256 dst 0; true
        | "ptlf_isa_b8_abs", [va] ->
          load_b256 0 va; vpabsd a 0 0; store_b256 dst 0; true
        | "ptlf_isa_b8_cmpgt", [va; vb] ->
          load_b256 0 va; load_b256 1 vb; vpcmpgtd a 0 0 1; store_b256 dst 0; true
        | "ptlf_isa_b8_select", [vm; va; vb] ->
          load_b256 0 vm; load_b256 1 va; load_b256 2 vb;
          vpxor a 3 3 3;
          vpcmpeqd a 0 0 3;
          vpand a 2 2 0;
          vpandn a 1 0 1;
          vpor a 0 1 2;
          store_b256 dst 0; true
        | "ptlf_isa_b8_sra_var", [va; vn] ->
          load_b256 0 va;
          load_i32 rax vn;
          xor_r32_r32 a rdx rdx;
          test_r32_r32 a rax rax;
          cmovcc_r32 a 0x48 rax rdx; (* cmovs: clamp < 0 to 0 *)
          vmovd_xmm_r32 a 1 rax;
          vpsrad_xmm a 0 0 1;
          store_b256 dst 0; true
        | "ptlf_isa_b8_lo_s16", [vv] ->
          load_b256 0 vv; vpmovsxwd a 0 0; store_b256 dst 0; true
        | "ptlf_isa_b8_hi_s16", [vv] ->
          load_b256 0 vv; vextracti128 a 0 0 1; vpmovsxwd a 0 0; store_b256 dst 0; true
        | "ptlf_isa_b8_hmax", [va] ->
          load_b256 0 va;
          vextracti128 a 1 0 1; vpmaxsd_128 a 0 0 1;
          vpshufd_128 a 1 0 78; vpmaxsd_128 a 0 0 1;
          vpshufd_128 a 1 0 177; vpmaxsd_128 a 0 0 1;
          vmovd_r32_xmm a rax 0; store_i32 dst rax; true
        | "ptlf_isa_b8_hsum", [va] ->
          load_b256 0 va;
          vextracti128 a 1 0 1; vpaddd_128 a 0 0 1;
          vpshufd_128 a 1 0 78; vpaddd_128 a 0 0 1;
          vpshufd_128 a 1 0 177; vpaddd_128 a 0 0 1;
          vmovd_r32_xmm a rax 0; store_i32 dst rax; true
        | "ptlf_isa_b32_set1_i8", [vv] ->
          load_i32 rax vv; vmovd_xmm_r32 a 0 rax; vpbroadcastb a 0 0; store_b256 dst 0; true
        | "ptlf_isa_b32_u8_bias128", [vx] ->
          load_b256 0 vx;
          mov_r32_imm32 a rax 0x80808080;
          vmovd_xmm_r32 a 1 rax; vpbroadcastd a 1 1;
          vpxor a 0 0 1; store_b256 dst 0; true
        | "ptlf_isa_b32_sad_u8", [vu] ->
          load_b256 0 vu; vpxor a 1 1 1; vpsadbw a 0 0 1;
          vextracti128 a 1 0 1; vpaddq_128 a 0 0 1;
          vpsrldq_128 a 1 0 8; vpaddq_128 a 0 0 1;
          vmovd_r32_xmm a rax 0; store_i32 dst rax; true
        | "ptlf_isa_b16_pack_s32", [vlo; vhi] ->
          load_b256 0 vlo; load_b256 1 vhi;
          vpackssdw a 0 0 1; vpermq a 0 0 0xD8; store_b256 dst 0; true
        | "ptlf_isa_b32_pack_s16", [vlo; vhi] ->
          load_b256 0 vlo; load_b256 1 vhi;
          vpacksswb a 0 0 1; vpermq a 0 0 0xD8; store_b256 dst 0; true
        | "ptlf_isa_b8_dpwssd", [vacc; vx; vw] ->
          load_b256 0 vacc; load_b256 1 vx; load_b256 2 vw;
          vpmaddwd a 1 1 2; vpaddd a 0 0 1; store_b256 dst 0; true
        | "ptlf_isa_b8_dpbusd", [vacc; vu; vw] ->
          load_b256 0 vacc; load_b256 1 vu; load_b256 2 vw;
          if vec_bytes = 64 then begin
            y_vpdpbusd a 0 1 2
          end else begin
            vpmovzxbw a 3 1; vpmovsxbw a 4 2; vpmaddwd a 3 3 4;
            vextracti128 a 5 1 1; vextracti128 a 6 2 1;
            vpmovzxbw a 5 5; vpmovsxbw a 6 6; vpmaddwd a 5 5 6;
            vphaddd a 3 3 5; vpermq a 3 3 0xD8;
            vpaddd a 0 0 3
          end;
          store_b256 dst 0; true
        | ("ptlf_isa_b8_mac_i8" | "ptlf_ext_isa_mac_i8_b8"), [vacc; vx; vw; vsc] ->
          (* T1 (ptlf_simd_maddubsw_abs_sign_no_sat) + T5 (ptlf_simd_maddwd_scale_mac_lane) *)
          let rx = vsrc 1 vx in
          let rw = vsrc 2 vw in
          vpsignb a 4 rw rx; vpabsb a 3 rx; vpmaddubsw a 3 3 4;
          emit_pairs_times_scale ~p:3 ~tmp:4 vsc;
          let racc = vsrc 0 vacc in
          (match Hashtbl.find_opt ra.vec_reg dst with
           | Some rd -> vpaddd a rd racc 3
           | None -> vpaddd a 0 racc 3; store_b256 dst 0);
          true
        | "ptlf_isa_b32_abs_i8", [vx] ->
          let rx = vsrc 1 vx in
          (match Hashtbl.find_opt ra.vec_reg dst with
           | Some rd -> vpabsb a rd rx
           | None -> vpabsb a 0 rx; store_b256 dst 0);
          true
        | "ptlf_isa_b8_mac_i8_tab", [vacc; vx; vax; vw; vsp] ->
          (* T1 + T5 with the scale read from a T6 table entry (ax = |vx|) *)
          let rx = vsrc 1 vx in
          let rw = vsrc 3 vw in
          vpsignb a 3 rw rx;
          let rax_ = vsrc 2 vax in
          vpmaddubsw a 3 rax_ 3;
          let sp = match Hashtbl.find_opt ra.gpr_reg vsp with Some r -> r | None -> load_i64 rcx vsp; rcx in
          vpbroadcastw_mem_256 a 4 ~base:sp ~disp:0;
          vpmaddwd a 3 3 4;
          let racc = vsrc 0 vacc in
          (match Hashtbl.find_opt ra.vec_reg dst with
           | Some rd -> vpaddd a rd racc 3
           | None -> vpaddd a 0 racc 3; store_b256 dst 0);
          true
        | "ptlf_isa_b16_mulhrs_tab4", [vdst; vwrel; vxrel] ->
          (* T6 (ptlf_simd_vpmulhrsw_exact, ptlf_simd_xexp_sel_exact): 16 scales, flag = any lane with both -32768 *)
          let gp v r = match Hashtbl.find_opt ra.gpr_reg v with Some x -> x | None -> load_i64 r v; r in
          let pw = gp vwrel r8 in
          let px = gp vxrel r9 in
          let pd = gp vdst rsi in
          vmovdqu_load a 0 ~base:pw ~disp:0;
          vpbroadcastq_mem_256 a 1 ~base:px ~disp:0;
          vpshuflw a 2 1 0x00; vpshufhw a 2 2 0x55;
          vpshuflw a 3 1 0xAA; vpshufhw a 3 3 0xFF;
          vpblendd a 1 2 3 0xF0;
          vpcmpeqw a 2 2 2; vpsllw_imm a 2 2 15;
          vpcmpeqw a 3 0 2; vpcmpeqw a 2 1 2; vpand a 3 3 2;
          vpmulhrsw a 0 0 1;
          vmovdqu_store a ~base:pd ~disp:0 0;
          xor_r32_r32 a rax rax;
          vptest a 3 3; setcc_al a 0x95; movzx_r32_al a rax;
          store_i32 dst rax; true
        | "ptlf_ext_m_mulhrs_s16", [va; vb] ->
          load_i32 rax va; load_i32 rcx vb;
          imul_r32_r32 a rax rcx;
          add_r32_imm32 a rax 16384;
          sar_r32_imm8 a rax 15;
          store_i32 dst rax; true
        | "ptlf_ext_oracle_block_scale_q16", [vw; vx] ->
          load_i32 rax vw; load_i32 rcx vx;
          imul_r32_r32 a rax rcx;
          sar_r32_imm8 a rax 16;
          store_i32 dst rax; true
        | "ptlf_ext_oracle_block_accum", [vtot; vbdot; vsc] ->
          load_i32 rax vbdot; load_i32 rcx vsc;
          imul_r32_r32 a rax rcx;
          sar_r32_imm8 a rax 6;
          load_i32 rcx vtot;
          add_r32_r32 a rax rcx;
          store_i32 dst rax; true
        | "ptlf_ext_isa_chunk_acc_b8", [vtot; vc; vsh] ->
          load_b256 0 vtot; load_b256 1 vc;
          load_i32 rax vsh;
          xor_r32_r32 a rdx rdx; test_r32_r32 a rax rax; cmovcc_r32 a 0x48 rax rdx;
          vmovd_xmm_r32 a 2 rax; vpsrad_xmm a 1 1 2;
          vpaddd a 0 0 1; store_b256 dst 0; true
        | "ptlf_ext_isa_hsum8_shr3_b8", [vtot] ->
          load_b256 0 vtot; vpsrad_imm a 0 0 3;
          vextracti128 a 1 0 1; vpaddd_128 a 0 0 1;
          vpshufd_128 a 1 0 78; vpaddd_128 a 0 0 1;
          vpshufd_128 a 1 0 177; vpaddd_128 a 0 0 1;
          vmovd_r32_xmm a rax 0; store_i32 dst rax; true
        | "ptlf_ext_isa_dot32_i16_b32", [vx; vw] ->
          vmovdqu_load a 0 ~base:rbp ~disp:(slot vx);
          vmovdqu_load a 1 ~base:rbp ~disp:(slot vw);
          vpmaddwd a 0 0 1;
          vmovdqu_load a 2 ~base:rbp ~disp:(slot vx + 32);
          vmovdqu_load a 3 ~base:rbp ~disp:(slot vw + 32);
          vpmaddwd a 2 2 3;
          vpaddd a 0 0 2;
          vextracti128 a 1 0 1; vpaddd_128 a 0 0 1;
          vpshufd_128 a 1 0 78; vpaddd_128 a 0 0 1;
          vpshufd_128 a 1 0 177; vpaddd_128 a 0 0 1;
          vmovd_r32_xmm a rax 0; store_i32 dst rax; true
        | "ptlf_isa_b8_lut_trib", [vidx] ->
          (* T2 (ptlf_simd_lut_trib_idx_bounds): 8-lane vpgatherdd on clamped [0..16] *)
          load_b256 1 vidx;
          vpxor a 2 2 2; vpmaxsd a 1 1 2;
          mov_r32_imm32 a rax 16; vmovd_xmm_r32 a 2 rax; vpbroadcastd a 2 2; vpminsd a 1 1 2;
          vpcmpeqd a 2 2 2;
          lea_r64_sym a rax ".L_ptlf_ext_tbl_trib_seq_vals";
          vpgatherdd a ~dst:0 ~base:rax ~idx:1 ~mask:2;
          store_b256 dst 0; true
        | "ptlf_isa_b8_lut_mant", [vidx] ->
          (* T2 (ptlf_simd_lut_mant_idx_bounds): 8-lane vpgatherdd on masked [0..255] *)
          load_b256 1 vidx;
          mov_r32_imm32 a rax 255; vmovd_xmm_r32 a 2 rax; vpbroadcastd a 2 2; vpand a 1 1 2;
          vpcmpeqd a 2 2 2;
          lea_r64_sym a rax ".L_ptlf_ext_tbl_p16_mant_vals";
          vpgatherdd a ~dst:0 ~base:rax ~idx:1 ~mask:2;
          store_b256 dst 0; true
        | "ptlf_isa_b8_dot_i16", [vx; vw] ->
          vmovdqu_load a 0 ~base:rbp ~disp:(slot vx);
          vmovdqu_load a 1 ~base:rbp ~disp:(slot vw);
          vpmaddwd a 0 0 1;
          vmovdqu_load a 2 ~base:rbp ~disp:(slot vx + 32);
          vmovdqu_load a 3 ~base:rbp ~disp:(slot vw + 32);
          vpmaddwd a 2 2 3;
          vpaddd a 0 0 2; store_b256 dst 0; true
        | ("ptlf_isa_b8_mac_m9" | "ptlf_ext_isa_mac_m9_b8"), [vacc; vx; vw; vsc] ->
          load_b256 0 vacc;
          vmovdqu_load a 1 ~base:rbp ~disp:(slot vx);
          vmovdqu_load a 2 ~base:rbp ~disp:(slot vw);
          vpmaddwd a 1 1 2;
          vmovdqu_load a 3 ~base:rbp ~disp:(slot vx + 32);
          vmovdqu_load a 4 ~base:rbp ~disp:(slot vw + 32);
          vpmaddwd a 3 3 4;
          vpaddd a 1 1 3; vpsrad_imm a 1 1 1;
          load_i32 rax vsc; vmovd_xmm_r32 a 2 rax; vpbroadcastd a 2 2;
          vpmulld a 1 1 2; vpaddd a 0 0 1; store_b256 dst 0; true
        | "ptlf_isa_b8_dot_i16_i8", [vx; vw] ->
          load_b256 2 vw;
          vpmovsxbw a 1 2;
          vmovdqu_load a 0 ~base:rbp ~disp:(slot vx);
          vpmaddwd a 0 0 1;
          vextracti128 a 3 2 1; vpmovsxbw a 3 3;
          vmovdqu_load a 4 ~base:rbp ~disp:(slot vx + 32);
          vpmaddwd a 3 4 3;
          vpaddd a 0 0 3; store_b256 dst 0; true
        | "ptlf_isa_b8_bfly4", [vx] ->
          load_b256 0 vx; vperm2i128 a 1 0 0 0x01;
          vpaddd a 2 0 1; vpsubd a 3 1 0;
          vpblendd a 0 2 3 0xF0; store_b256 dst 0; true
        | "ptlf_isa_b8_bfly2", [vx] ->
          load_b256 0 vx; vpshufd a 1 0 0x4E;
          vpaddd a 2 0 1; vpsubd a 3 1 0;
          vpblendd a 0 2 3 0xCC; store_b256 dst 0; true
        | "ptlf_isa_b8_bfly1", [vx] ->
          load_b256 0 vx; vpshufd a 1 0 0xB1;
          vpaddd a 2 0 1; vpsubd a 3 1 0;
          vpblendd a 0 2 3 0xAA; store_b256 dst 0; true
        | "ptlf_isa_b8_sdot_i8", [vacc; vx; vw] ->
          load_b256 0 vacc; load_b256 1 vx; load_b256 2 vw;
          vpabsb a 3 1; vpsignb a 5 2 1; vpmaddubsw a 3 3 5;
          mov_r32_imm32 a rax 0x00010001; vmovd_xmm_r32 a 4 rax; vpbroadcastd a 4 4;
          vpmaddwd a 3 3 4; vpaddd a 0 0 3; store_b256 dst 0; true
        | "ptlf_isa_b8_dpbusd_pair", [a0; a1; vu; wa; wb] ->
          if vec_bytes = 64 then begin
            load_b256 0 a0; load_b256 1 a1; load_b256 2 vu; load_b256 3 wa; load_b256 4 wb;
            y_vpdpbusd a 0 2 3; y_vpdpbusd a 1 2 4;
            vmovdqu_store a ~base:rbp ~disp:(slot dst) 0;
            vmovdqu_store a ~base:rbp ~disp:(slot dst + 32) 1
          end else begin
            load_b256 0 vu;
            vpmovzxbw a 1 0;
            vextracti128 a 2 0 1; vpmovzxbw a 2 2;
            load_b256 7 a0; load_b256 4 wa;
            vpmovsxbw a 5 4; vpmaddwd a 5 1 5;
            vextracti128 a 6 4 1; vpmovsxbw a 6 6; vpmaddwd a 6 2 6;
            vphaddd a 5 5 6; vpermq a 5 5 0xD8; vpaddd a 7 7 5;
            load_b256 3 a1; load_b256 4 wb;
            vpmovsxbw a 5 4; vpmaddwd a 5 1 5;
            vextracti128 a 6 4 1; vpmovsxbw a 6 6; vpmaddwd a 6 2 6;
            vphaddd a 5 5 6; vpermq a 5 5 0xD8; vpaddd a 3 3 5;
            vmovdqu_store a ~base:rbp ~disp:(slot dst) 7;
            vmovdqu_store a ~base:rbp ~disp:(slot dst + 32) 3
          end;
          true
        | ("ptlf_isa_b8_mac2x2_i8" | "ptlf_ext_isa_mac2x2_i8_b8"), [acc; vx0; vx1; wa; wb; sc0a; sc0b; sc1a; sc1b] ->
          (* T1 (ptlf_simd_maddubsw_abs_sign_no_sat) + T5 (ptlf_simd_maddwd_scale_mac_lane) across 2x2 tile *)
          let rx0 = vsrc 1 vx0 in vpabsb a 2 rx0;
          let rx1 = vsrc 3 vx1 in vpabsb a 4 rx1;
          let rwa = vsrc 5 wa in
          let rwb = vsrc 6 wb in
          let emit_mac_ubsw ~acc_off ~dst_off ~x_reg ~ax_reg ~w_reg ~sc_v =
            vpsignb a 7 w_reg x_reg;
            vpmaddubsw a 7 ax_reg 7;
            emit_pairs_times_scale ~p:7 ~tmp:8 sc_v;
            vmovdqu_load a 8 ~base:rbp ~disp:(slot acc + acc_off);
            vpaddd a 7 8 7;
            vmovdqu_store a ~base:rbp ~disp:(slot dst + dst_off) 7
          in
          emit_mac_ubsw ~acc_off:0  ~dst_off:0  ~x_reg:rx0 ~ax_reg:2 ~w_reg:rwa ~sc_v:sc0a;
          emit_mac_ubsw ~acc_off:32 ~dst_off:32 ~x_reg:rx0 ~ax_reg:2 ~w_reg:rwb ~sc_v:sc0b;
          emit_mac_ubsw ~acc_off:64 ~dst_off:64 ~x_reg:rx1 ~ax_reg:4 ~w_reg:rwa ~sc_v:sc1a;
          emit_mac_ubsw ~acc_off:96 ~dst_off:96 ~x_reg:rx1 ~ax_reg:4 ~w_reg:rwb ~sc_v:sc1b;
          true
        | "ptlf_isa_b32_oracle_dot_i8", [vsign; vkeep; va] ->
          mov_r64_imm64 a rax 0x8040201008040201L;
          vmovq_xmm_r64 a 5 rax; vpbroadcastq a 5 5;
          mov_r64_imm64 a rax 0x0101010101010101L;
          vmovq_xmm_r64 a 6 rax; vpshufd_128 a 6 6 0x4E;
          mov_r64_imm64 a rax 0x0202020202020202L; vmovq_xmm_r64 a 7 rax;
          mov_r64_imm64 a rax 0x0303030303030303L; vmovq_xmm_r64 a 8 rax;
          vpunpcklqdq_128 a 7 7 8; vperm2i128 a 6 6 7 0x20;
          load_i32 rax vkeep; vmovd_xmm_r32 a 1 rax; vpbroadcastd a 1 1;
          vpshufb a 1 1 6; vpand a 1 1 5; vpcmpeqb a 1 1 5;
          load_i32 rax vsign; vmovd_xmm_r32 a 2 rax; vpbroadcastd a 2 2;
          vpshufb a 2 2 6; vpand a 2 2 5; vpcmpeqb a 2 2 5;
          mov_r32_imm32 a rax 0x01010101; vmovd_xmm_r32 a 3 rax; vpbroadcastd a 3 3;
          vpand a 1 1 3; vpor a 2 2 3; vpsignb a 1 1 2;
          load_b256 0 va;
          vpsignb a 0 0 1;
          vpmaddubsw a 0 3 0;
          mov_r32_imm32 a rax 0x00010001; vmovd_xmm_r32 a 2 rax; vpbroadcastd a 2 2;
          vpmaddwd a 0 0 2;
          vextracti128 a 1 0 1; vpaddd_128 a 0 0 1;
          vpshufd_128 a 1 0 78; vpaddd_128 a 0 0 1;
          vpshufd_128 a 1 0 177; vpaddd_128 a 0 0 1;
          vmovd_r32_xmm a rax 0; store_i32 dst rax; true
        | "ptlf_isa_b32_oracle_bit_mask", [] ->
          mov_r64_imm64 a rax 0x8040201008040201L;
          vmovq_xmm_r64 a 0 rax; vpbroadcastq a 0 0;
          store_b256 dst 0; true
        | "ptlf_isa_b32_oracle_shuf_mask", [] ->
          mov_r64_imm64 a rax 0x0101010101010101L;
          vmovq_xmm_r64 a 0 rax; vpshufd_128 a 0 0 0x4E;
          mov_r64_imm64 a rax 0x0202020202020202L; vmovq_xmm_r64 a 1 rax;
          mov_r64_imm64 a rax 0x0303030303030303L; vmovq_xmm_r64 a 2 rax;
          vpunpcklqdq_128 a 1 1 2; vperm2i128 a 0 0 1 0x20;
          store_b256 dst 0; true
        | "ptlf_isa_b32_oracle_dot_i8_pre", [vsign; vkeep; va; vbm; vsm] ->
          load_b256 5 vbm; load_b256 6 vsm;
          load_i32 rax vkeep; vmovd_xmm_r32 a 1 rax; vpbroadcastd a 1 1;
          vpshufb a 1 1 6; vpand a 1 1 5; vpcmpeqb a 1 1 5;
          load_i32 rax vsign; vmovd_xmm_r32 a 2 rax; vpbroadcastd a 2 2;
          vpshufb a 2 2 6; vpand a 2 2 5; vpcmpeqb a 2 2 5;
          mov_r32_imm32 a rax 0x01010101; vmovd_xmm_r32 a 3 rax; vpbroadcastd a 3 3;
          vpand a 1 1 3; vpor a 2 2 3; vpsignb a 1 1 2;
          load_b256 0 va;
          vpsignb a 0 0 1;
          vpmaddubsw a 0 3 0;
          mov_r32_imm32 a rax 0x00010001; vmovd_xmm_r32 a 2 rax; vpbroadcastd a 2 2;
          vpmaddwd a 0 0 2;
          vextracti128 a 1 0 1; vpaddd_128 a 0 0 1;
          vpshufd_128 a 1 0 78; vpaddd_128 a 0 0 1;
          vpshufd_128 a 1 0 177; vpaddd_128 a 0 0 1;
          vmovd_r32_xmm a rax 0; store_i32 dst rax; true
        | "ptlf_ext_isa_wsum_v_i16_mac_b32", [vacc; vv; vpr] ->
          load_i32 rax vpr; vmovd_xmm_r32 a 0 rax; vpbroadcastd a 0 0;
          vmovdqu_load a 1 ~base:rbp ~disp:(slot vv);
          vpmovsxwd a 2 1; vpmulld a 2 2 0;
          vmovdqu_load a 3 ~base:rbp ~disp:(slot vacc);
          vpaddd a 2 3 2; vmovdqu_store a ~base:rbp ~disp:(slot dst) 2;
          vextracti128 a 2 1 1; vpmovsxwd a 2 2; vpmulld a 2 2 0;
          vmovdqu_load a 3 ~base:rbp ~disp:(slot vacc + 32);
          vpaddd a 2 3 2; vmovdqu_store a ~base:rbp ~disp:(slot dst + 32) 2;
          vmovdqu_load a 1 ~base:rbp ~disp:(slot vv + 32);
          vpmovsxwd a 2 1; vpmulld a 2 2 0;
          vmovdqu_load a 3 ~base:rbp ~disp:(slot vacc + 64);
          vpaddd a 2 3 2; vmovdqu_store a ~base:rbp ~disp:(slot dst + 64) 2;
          vextracti128 a 2 1 1; vpmovsxwd a 2 2; vpmulld a 2 2 0;
          vmovdqu_load a 3 ~base:rbp ~disp:(slot vacc + 96);
          vpaddd a 2 3 2; vmovdqu_store a ~base:rbp ~disp:(slot dst + 96) 2;
          true
        | "ptlf_ext_isa_sra_add_b32", [vtot; vacc; vsh] ->
          load_i32 rax vsh;
          xor_r32_r32 a rdx rdx; test_r32_r32 a rax rax; cmovcc_r32 a 0x48 rax rdx;
          vmovd_xmm_r32 a 0 rax;
          for k = 0 to 3 do
            let off = k * 32 in
            vmovdqu_load a 1 ~base:rbp ~disp:(slot vtot + off);
            vmovdqu_load a 2 ~base:rbp ~disp:(slot vacc + off);
            vpsrad_xmm a 2 2 0;
            vpaddd a 1 1 2;
            vmovdqu_store a ~base:rbp ~disp:(slot dst + off) 1
          done;
          true
        | "ptlf_ext_isa_amx_epilogue_b8", [vacc; vdot; vws; vsc] ->
          load_b256 0 vacc; load_b256 1 vdot; load_b256 2 vws; load_b256 3 vsc;
          vpsubd a 1 1 2; vpmulld a 1 1 3; vpsrad_imm a 1 1 3; vpaddd a 0 0 1;
          store_b256 dst 0; true
        | "ptlf_isa_b16_mulhrs_bcast", [vwrel; varm] ->
          load_b256 0 vwrel;
          load_i32 rax varm; vmovd_xmm_r32 a 1 rax; vpbroadcastw a 1 1;
          vpmulhrsw a 0 0 1;
          store_b256 dst 0; true
        | _ -> false
      in
      if not inline_b8_handled && x86_is_inline_callee callee then
        failwith (Printf.sprintf "%s: %s is listed in x86_inline_callees but not lowered inline" fn.fn_name callee);
      if not inline_b8_handled then begin
      let dst_t = vty dst in
      let dst_sz = ty_size structs dst_t in
      let call_sret = match dst_t with TStruct _ when dst_sz > 16 -> true | _ -> false in
      let g = ref 0 and x = ref 0 and st = ref 0 in
      if call_sret then begin
        lea_r64_mem a arg_gprs.(!g) ~base:rbp ~disp:(slot dst);
        incr g
      end;
      List.iter (fun av ->
        let at = vty av in
        match at with
        | TI32 ->
          if !g < 6 then begin load_i32 arg_gprs.(!g) av; incr g end
          else begin load_i32 rax av; mov_mem_r32 a ~base:rsp ~disp:!st rax; st := !st + 8 end
        | TI64 | TPtr ->
          if !g < 6 then begin load_i64 arg_gprs.(!g) av; incr g end
          else begin load_i64 rax av; mov_mem_r64 a ~base:rsp ~disp:!st rax; st := !st + 8 end
        | TVoid -> ()
        | TB256 ->
          if !x < 8 then begin load_b256 !x av; incr x end
          else begin load_b256 8 av; vmovdqu_store a ~base:rsp ~disp:!st 8; st := !st + 32 end
        | TV16 | TV32 ->
          if !x < 8 then begin load_v !x av; incr x end
          else begin load_v 8 av; vec_store ~base:rsp ~disp:!st 8; st := !st + vec_bytes end
        | TStruct _ ->
          let asz = ty_size structs at in
          if asz <= 8 && !g < 6 then begin
            mov_r64_mem a arg_gprs.(!g) ~base:rbp ~disp:(slot av); incr g
          end else if asz > 8 && asz <= 16 && !g + 1 < 6 then begin
            mov_r64_mem a arg_gprs.(!g) ~base:rbp ~disp:(slot av);
            mov_r64_mem a arg_gprs.(!g + 1) ~base:rbp ~disp:(slot av + 8);
            g := !g + 2
          end else begin
            copy_mem ~dst_base:rsp ~dst_disp:!st ~src_base:rbp ~src_disp:(slot av) asz;
            st := !st + ((asz + 7) land (lnot 7))
          end
      ) args;
      call_sym a callee;
      (match dst_t with
       | TVoid -> ()
       | TI32 -> store_i32 dst rax
       | TI64 | TPtr -> store_i64 dst rax
       | TV16 | TV32 -> store_v dst 0
       | TB256 -> store_b256 dst 0
       | TStruct _ ->
         if call_sret then ()
         else if dst_sz <= 8 then mov_mem_r64 a ~base:rbp ~disp:(slot dst) rax
         else begin
           mov_mem_r64 a ~base:rbp ~disp:(slot dst) rax;
           mov_mem_r64 a ~base:rbp ~disp:(slot dst + 8) rdx
         end)
      end
    | ICallVoid (callee, args) ->
      let g = ref 0 and x = ref 0 and st = ref 0 in
      List.iter (fun av ->
        let at = vty av in
        match at with
        | TVoid -> ()
        | TI32 ->
          if !g < 6 then begin load_i32 arg_gprs.(!g) av; incr g end
          else begin load_i32 rax av; mov_mem_r32 a ~base:rsp ~disp:!st rax; st := !st + 8 end
        | TI64 | TPtr ->
          if !g < 6 then begin load_i64 arg_gprs.(!g) av; incr g end
          else begin load_i64 rax av; mov_mem_r64 a ~base:rsp ~disp:!st rax; st := !st + 8 end
        | TB256 ->
          if !x < 8 then begin load_b256 !x av; incr x end
          else begin load_b256 8 av; vmovdqu_store a ~base:rsp ~disp:!st 8; st := !st + 32 end
        | TV16 | TV32 ->
          if !x < 8 then begin load_v !x av; incr x end
          else begin load_v 8 av; vec_store ~base:rsp ~disp:!st 8; st := !st + vec_bytes end
        | TStruct _ ->
          let asz = ty_size structs at in
          if asz <= 8 && !g < 6 then begin
            mov_r64_mem a arg_gprs.(!g) ~base:rbp ~disp:(slot av); incr g
          end else if asz > 8 && asz <= 16 && !g + 1 < 6 then begin
            mov_r64_mem a arg_gprs.(!g) ~base:rbp ~disp:(slot av);
            mov_r64_mem a arg_gprs.(!g + 1) ~base:rbp ~disp:(slot av + 8);
            g := !g + 2
          end else begin
            copy_mem ~dst_base:rsp ~dst_disp:!st ~src_base:rbp ~src_disp:(slot av) asz;
            st := !st + ((asz + 7) land (lnot 7))
          end
      ) args;
      call_sym a callee
    | IV16Op (dst, op, args) ->
      (match op, args with
       | V16Set1, [s] ->
         load_i32 rax s; vmovd_xmm_r32 a 0 rax;
         (match isa with AVX2 -> vpbroadcastw a 0 0 | AVX512_AMX -> z_vpbroadcastw a 0 0);
         store_v dst 0
       | V16AbsS16, [x] ->
         load_v 0 x;
         (match isa with AVX2 -> vpabsw a 0 0 | AVX512_AMX -> z_vpabsw a 0 0);
         store_v dst 0
       | V16LutLog1p, [x] ->
         load_v 0 x; lea_r64_sym a rdi ".L_ptlf_ext_tbl_p16_log1p_lut_vals";
         call_sym a "ptlf_mc_v16_lut_tbl"; store_v dst 0
       | V16LutLog1m, [x] ->
         load_v 0 x; lea_r64_sym a rdi ".L_ptlf_ext_tbl_p16_log1m_lut_vals";
         call_sym a "ptlf_mc_v16_lut_tbl"; store_v dst 0
       | _, [x; y] ->
         load_v 0 x; load_v 1 y;
         (match isa, op with
          | AVX2, V16And       -> vpand a 0 0 1
          | AVX2, V16Or        -> vpor a 0 0 1
          | AVX2, V16Xor       -> vpxor a 0 0 1
          | AVX2, V16AndNot    -> vpandn a 0 0 1
          | AVX2, V16AddsU16   -> vpaddusw a 0 0 1
          | AVX2, V16SubsU16   -> vpsubusw a 0 0 1
          | AVX2, V16MinU16    -> vpminuw a 0 0 1
          | AVX2, V16MaxU16    -> vpmaxuw a 0 0 1
          | AVX2, V16Add       -> vpaddw a 0 0 1
          | AVX2, V16Sub       -> vpsubw a 0 0 1
          | AVX2, V16MulLo     -> vpmullw a 0 0 1
          | AVX2, V16MulHiU16  -> vpmulhuw a 0 0 1
          | AVX2, V16MulHrsS16 -> vpmulhrsw a 0 0 1
          | AVX2, V16SignS16   -> vpsignw a 0 0 1
          | AVX2, V16CmpEq     -> vpcmpeqw a 0 0 1
          | AVX2, V16CmpGtS    -> vpcmpgtw a 0 0 1
          | AVX512_AMX, V16And       -> z_vpandd a 0 0 1
          | AVX512_AMX, V16Or        -> z_vpord a 0 0 1
          | AVX512_AMX, V16Xor       -> z_vpxord a 0 0 1
          | AVX512_AMX, V16AndNot    -> z_vpandnd a 0 0 1
          | AVX512_AMX, V16AddsU16   -> z_vpaddusw a 0 0 1
          | AVX512_AMX, V16SubsU16   -> z_vpsubusw a 0 0 1
          | AVX512_AMX, V16MinU16    -> z_vpminuw a 0 0 1
          | AVX512_AMX, V16MaxU16    -> z_vpmaxuw a 0 0 1
          | AVX512_AMX, V16Add       -> z_vpaddw a 0 0 1
          | AVX512_AMX, V16Sub       -> z_vpsubw a 0 0 1
          | AVX512_AMX, V16MulLo     -> z_vpmullw a 0 0 1
          | AVX512_AMX, V16MulHiU16  -> z_vpmulhuw a 0 0 1
          | AVX512_AMX, V16MulHrsS16 -> z_vpmulhrsw a 0 0 1
          | AVX512_AMX, V16SignS16   ->
            z_vpxord a 2 2 2;
            z_vpcmpeqw_k a 1 1 2;       (* k1 = (b == 0) *)
            z_vpcmpgtw_k a 2 2 1;       (* k2 = (0 > b) = (b < 0) *)
            z_vpsubw a ~aaa:2 0 2 0;    (* where b < 0: 0 - a *)
            z_vmovdqu16_reg_mask a 0 2 1 (* where b == 0: 0 *)
          | AVX512_AMX, V16CmpEq     -> z_vpcmpeqw_k a 1 0 1; z_vpmovm2w a 0 1
          | AVX512_AMX, V16CmpGtS    -> z_vpcmpgtw_k a 1 0 1; z_vpmovm2w a 0 1
          | _ -> assert false);
         store_v dst 0
       | _ -> failwith "bad IV16Op arity")
    | IV16Imm (dst, op, x, imm) ->
      load_v 0 x;
      (match isa, op with
       | AVX2, V16Slli -> vpsllw_imm a 0 0 imm
       | AVX2, V16Srli -> vpsrlw_imm a 0 0 imm
       | AVX512_AMX, V16Slli -> z_vpsllw_imm a 0 0 imm
       | AVX512_AMX, V16Srli -> z_vpsrlw_imm a 0 0 imm);
      store_v dst 0
    | IV16Lanes dst ->
      let n = match isa with AVX2 -> 16L | AVX512_AMX -> 32L in
      mov_r64_imm64 a rax n;
      store_i64 dst rax
    | IV16LoadU (dst, ptr) ->
      load_i64 rcx ptr;
      vec_load 0 ~base:rcx ~disp:0;
      store_v dst 0
    | IV16LoadU8 (dst, ptr) ->
      load_i64 rcx ptr;
      (match isa with AVX2 -> vpmovzxbw_mem a 0 ~base:rcx | AVX512_AMX -> z_vpmovzxbw_mem a 0 ~base:rcx);
      store_v dst 0
    | IV16StoreU (ptr, src) ->
      load_i64 rcx ptr;
      load_v 0 src;
      vec_store ~base:rcx ~disp:0 0
    | IV16HMaxU16 (dst, src) ->
      load_v 0 src;
      call_sym a "ptlf_mc_v16_hmax_u16";
      store_i32 dst rax
    | IV32Op (dst, op, args) ->
      (match op, args with
       | V32Set1, [s] ->
         load_i32 rax s; vmovd_xmm_r32 a 0 rax;
         (match isa with AVX2 -> vpbroadcastd a 0 0 | AVX512_AMX -> z_vpbroadcastd a 0 0);
         store_v dst 0
       | V32Abs, [x] ->
         load_v 0 x;
         (match isa with AVX2 -> vpabsd a 0 0 | AVX512_AMX -> z_vpabsd a 0 0);
         store_v dst 0
       | V32Select, [m; x; y] ->
         load_v 2 m; load_v 1 x; load_v 0 y;
         (match isa with
          | AVX2 ->
            vpxor a 3 3 3;
            vpcmpeqd a 2 2 3;
            vpand a 0 2 0;
            vpandn a 1 2 1;
            vpor a 0 0 1
          | AVX512_AMX ->
            z_vpxord a 3 3 3;
            z_vpcmpd_k a 1 2 3 4; (* k1 = (m != 0) *)
            z_vmovdqu32_reg_mask a 0 1 1);
         store_v dst 0
       | _, [x; y] ->
         load_v 0 x; load_v 1 y;
         (match isa, op with
          | AVX2, (V32Add | V32UAdd) -> vpaddd a 0 0 1
          | AVX2, V32Sub   -> vpsubd a 0 0 1
          | AVX2, V32MulLo -> vpmulld a 0 0 1
          | AVX2, V32And   -> vpand a 0 0 1
          | AVX2, V32Or    -> vpor a 0 0 1
          | AVX2, V32Xor   -> vpxor a 0 0 1
          | AVX2, V32Min   -> vpminsd a 0 0 1
          | AVX2, V32Max   -> vpmaxsd a 0 0 1
          | AVX2, V32CmpEq -> vpcmpeqd a 0 0 1
          | AVX2, V32CmpGt -> vpcmpgtd a 0 0 1
          | AVX512_AMX, (V32Add | V32UAdd) -> z_vpaddd a 0 0 1
          | AVX512_AMX, V32Sub   -> z_vpsubd a 0 0 1
          | AVX512_AMX, V32MulLo -> z_vpmulld a 0 0 1
          | AVX512_AMX, V32And   -> z_vpandd a 0 0 1
          | AVX512_AMX, V32Or    -> z_vpord a 0 0 1
          | AVX512_AMX, V32Xor   -> z_vpxord a 0 0 1
          | AVX512_AMX, V32Min   -> z_vpminsd a 0 0 1
          | AVX512_AMX, V32Max   -> z_vpmaxsd a 0 0 1
          | AVX512_AMX, V32CmpEq -> z_vpcmpeqd_k a 1 0 1; z_vpmovm2d a 0 1
          | AVX512_AMX, V32CmpGt -> z_vpcmpgtd_k a 1 0 1; z_vpmovm2d a 0 1
          | _ -> assert false);
         store_v dst 0
       | _ -> failwith "bad IV32Op arity")
    | IV32Imm (dst, op, x, imm) ->
      load_v 0 x;
      (match isa, op with
       | AVX2, V32Srai -> vpsrad_imm a 0 0 imm
       | AVX2, V32Srli -> vpsrld_imm a 0 0 imm
       | AVX2, V32Slli -> vpslld_imm a 0 0 imm
       | AVX512_AMX, V32Srai -> z_vpsrad_imm a 0 0 imm
       | AVX512_AMX, V32Srli -> z_vpsrld_imm a 0 0 imm
       | AVX512_AMX, V32Slli -> z_vpslld_imm a 0 0 imm);
      store_v dst 0
    | IV32Lanes dst ->
      let n = match isa with AVX2 -> 8L | AVX512_AMX -> 16L in
      mov_r64_imm64 a rax n;
      store_i64 dst rax
    | IV32LoadU (dst, ptr) ->
      load_i64 rcx ptr;
      vec_load 0 ~base:rcx ~disp:0;
      store_v dst 0
    | IV32StoreU (ptr, src) ->
      load_i64 rcx ptr;
      load_v 0 src;
      vec_store ~base:rcx ~disp:0 0
    | IB8ShiftImm (dst, op, x, imm) ->
      load_b256 0 x;
      (match op with
       | V32Srai -> vpsrad_imm a 0 0 imm
       | V32Srli -> vpsrld_imm a 0 0 imm
       | V32Slli -> vpslld_imm a 0 0 imm);
      store_b256 dst 0
    | IB256LoadU (dst, ptr) ->
      let base = match Hashtbl.find_opt ra.gpr_reg ptr with
        | Some r -> r
        | None -> load_i64 rcx ptr; rcx
      in
      (match Hashtbl.find_opt ra.vec_reg dst with
       | Some rd -> vmovdqu_load a rd ~base ~disp:0
       | None -> vmovdqu_load a 0 ~base ~disp:0; store_b256 dst 0)
    | IB256StoreU (ptr, src) ->
      let base = match Hashtbl.find_opt ra.gpr_reg ptr with
        | Some r -> r
        | None -> load_i64 rcx ptr; rcx
      in
      vmovdqu_store a ~base ~disp:0 (vsrc 0 src)
  in

  let emit_epilogue () =
    List.iter (fun (r, disp) -> mov_r64_mem a r ~base:rbp ~disp) callee_slots;
    mov_r64_r64 a rsp rbp;
    pop_r64 a rbp;
    ret a
  in

  List.iteri (fun bi blk ->
    bind_lbl a (Hashtbl.find blk_lbls blk.b_label);
    List.iteri (fun ii ins ->
      let g_saves = match Hashtbl.find_opt ra.call_save_gpr (bi, ii) with Some l -> l | None -> [] in
      let v_saves = match Hashtbl.find_opt ra.call_save_vec (bi, ii) with Some l -> l | None -> [] in
      List.iter (fun (v, r) ->
        match vty v with
        | TI32 -> mov_mem_r32 a ~base:rbp ~disp:(slot v) r
        | _ -> mov_mem_r64 a ~base:rbp ~disp:(slot v) r
      ) g_saves;
      List.iter (fun (v, r) ->
        match vty v with
        | TB256 -> vmovdqu_store a ~base:rbp ~disp:(slot v) r
        | _ -> vec_store ~base:rbp ~disp:(slot v) r
      ) v_saves;
      emit_instr ins;
      List.iter (fun (v, r) ->
        match vty v with
        | TI32 -> mov_r32_mem a r ~base:rbp ~disp:(slot v)
        | _ -> mov_r64_mem a r ~base:rbp ~disp:(slot v)
      ) g_saves;
      List.iter (fun (v, r) ->
        match vty v with
        | TB256 -> vmovdqu_load a r ~base:rbp ~disp:(slot v)
        | _ -> vec_load r ~base:rbp ~disp:(slot v)
      ) v_saves
    ) blk.b_instrs;
    match blk.b_term with
    | TJmp l -> jmp_lbl a (Hashtbl.find blk_lbls l)
    | TBr (cond, lt, lf) ->
      load_i32 rax cond;
      test_r32_r32 a rax rax;
      jcc_lbl a 0x85 (Hashtbl.find blk_lbls lt); (* jne -> then *)
      jmp_lbl a (Hashtbl.find blk_lbls lf)
    | TRetVoid ->
      emit_epilogue ()
    | TRet rv ->
      (match fn.fn_ret with
       | TVoid -> ()
       | TI32 -> load_i32 rax rv
       | TI64 | TPtr -> load_i64 rax rv
       | TV16 | TV32 -> load_v 0 rv
       | TB256 -> load_b256 0 rv
       | TStruct _ ->
         if has_sret then begin
           mov_r64_mem a rdi ~base:rbp ~disp:sret_slot;
           copy_mem ~dst_base:rdi ~dst_disp:0 ~src_base:rbp ~src_disp:(slot rv) ret_sz;
           mov_r64_r64 a rax rdi
         end else if ret_sz <= 8 then begin
           mov_r64_mem a rax ~base:rbp ~disp:(slot rv)
         end else begin
           mov_r64_mem a rax ~base:rbp ~disp:(slot rv);
           mov_r64_mem a rdx ~base:rbp ~disp:(slot rv + 8)
         end);
      emit_epilogue ()
  ) fn.fn_blocks;

  let end_off = cur_off a in
  { s_name = fn.fn_name; s_sec = SecText; s_bind = BindGlobal;
    s_type = TypeFunc; s_value = start_off; s_size = end_off - start_off }

(* ---- Fast zero-spill register-allocated x86-64 hot kernels (AVX2 + AVX-512) ---- *)

let emit_fast_hot_fn (_isa : x86_isa) (_a : asm) (_name : string) : sym option = None

let compile_program ~(isa : x86_isa) (prog : Mir.program) (out_obj : string) : int =
  let structs = Hashtbl.create 16 in
  List.iter (fun sd -> Hashtbl.replace structs sd.sd_name sd) prog.p_structs;

  (* Build .rodata section with 64-byte aligned int32_t tables *)
  let rodata = Buffer.create 32768 in
  let syms = ref [] in
  List.iter (fun rt ->
    let off = align_up (Buffer.length rodata) 16 in
    pad_buf rodata off;
    List.iter (fun v -> put_i32 rodata v) rt.rt_vals;
    let sz = List.length rt.rt_vals * 4 in
    syms := { s_name = rt.rt_name; s_sec = SecRodata; s_bind = BindGlobal;
              s_type = TypeObject; s_value = off; s_size = sz }
         :: { s_name = ".L_" ^ rt.rt_name; s_sec = SecRodata; s_bind = BindLocal;
              s_type = TypeObject; s_value = off; s_size = sz } :: !syms
  ) prog.p_tables;
  List.iter (fun rs ->
    let off = Buffer.length rodata in
    Buffer.add_string rodata rs.rs_val;
    put_u8 rodata 0;
    let sz = String.length rs.rs_val + 1 in
    syms := { s_name = ".L_" ^ rs.rs_name; s_sec = SecRodata; s_bind = BindLocal;
              s_type = TypeObject; s_value = off; s_size = sz } :: !syms
  ) prog.p_strings;

  (* Build .text section *)
  let a = create_asm () in
  emit_runtime_helpers isa a syms;
  let n_funcs = ref 0 in
  List.iter (fun fn ->
    (* Align each function to 16 bytes with NOP (0x90) *)
    while cur_off a land 15 <> 0 do emit_u8 a 0x90 done;
    let s =
      match emit_fast_hot_fn isa a fn.fn_name with
      | Some fast_sym -> fast_sym
      | None -> compile_func isa a structs fn
    in
    syms := s :: !syms;
    incr n_funcs
  ) prog.p_funcs;

  (* Patch all local branch offsets *)
  let text_bytes = Buffer.to_bytes a.code in
  List.iter (fun p ->
    let target = Hashtbl.find a.labels p.p_lbl in
    let rel = target - (p.p_off + 4) in
    Bytes.set text_bytes p.p_off       (Char.chr (rel land 0xff));
    Bytes.set text_bytes (p.p_off + 1) (Char.chr ((rel lsr 8) land 0xff));
    Bytes.set text_bytes (p.p_off + 2) (Char.chr ((rel lsr 16) land 0xff));
    Bytes.set text_bytes (p.p_off + 3) (Char.chr ((rel lsr 24) land 0xff))
  ) !(a.patches);

  (* Reserve 16-byte .bss for cached CPUID/XGETBV flags *)
  syms := { s_name = ".L_ptlf_mc_x86_caps_cache"; s_sec = SecBss; s_bind = BindLocal;
            s_type = TypeObject; s_value = 0; s_size = 4 } :: !syms;

  emit_elf64
    ~arch:X86_64
    ~text:text_bytes
    ~rodata:(Buffer.to_bytes rodata)
    ~bss_size:16
    ~syms:(List.rev !syms)
    ~relocs:(List.rev !(a.relocs))
    out_obj;
  !n_funcs
