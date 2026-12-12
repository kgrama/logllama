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
     def_fn "ptlf_mc_isa_active_id" (fun () -> mov_r32_imm32 a rax 1; ret a)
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
       amx_tileloadd a 0 ~base:rdi ~stride:rsi;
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
  let tregs : Regalloc.target_regs = {
    gpr_callee = [3; 12; 13; 14; 15]; (* rbx, r12..r15 *)
    gpr_caller = [10; 11];            (* r10, r11 *)
    vec_caller = [9; 10; 11; 12; 13; 14; 15]; (* ymm9..ymm15 *)
    allow_b256 = true;
  } in
  let ra = Regalloc.allocate tregs fn in
  let callee_slots = List.map (fun r -> (r, alloc_slot 8 8)) ra.used_gpr_callee in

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
      load_i64 rax bp;
      load_i64 rcx off;
      add_r64_r64 a rax rcx;
      store_i64 dst rax
    | ILoad (dst, w, ptr, disp) ->
      load_i64 rcx ptr;
      (match w with
       | WU8  -> movzx_r32_m8 a rax ~base:rcx ~disp; store_i32 dst rax
       | WI8  -> movsx_r32_m8 a rax ~base:rcx ~disp; store_i32 dst rax
       | WU16 -> movzx_r32_m16 a rax ~base:rcx ~disp; store_i32 dst rax
       | WI16 -> movsx_r32_m16 a rax ~base:rcx ~disp; store_i32 dst rax
       | WI32 -> mov_r32_mem a rax ~base:rcx ~disp; store_i32 dst rax
       | WI64 -> mov_r64_mem a rax ~base:rcx ~disp; store_i64 dst rax)
    | IStore (w, ptr, disp, v) ->
      load_i64 rcx ptr;
      (match w with
       | WU8 | WI8   -> load_i32 rax v; mov_m8_r8 a ~base:rcx ~disp rax
       | WU16 | WI16 -> load_i32 rax v; mov_m16_r16 a ~base:rcx ~disp rax
       | WI32        -> load_i32 rax v; mov_mem_r32 a ~base:rcx ~disp rax
       | WI64        -> load_i64 rax v; mov_mem_r64 a ~base:rcx ~disp rax)
    | IUnop (dst, op, src) ->
      load_i32 rdi src;
      (match op with
       | UNeg -> mov_r32_r32 a rax rdi; neg_r32 a rax
       | UNotBool -> xor_r32_r32 a rax rax; test_r32_r32 a rdi rdi; setcc_al a 0x94; movzx_r32_al a rax
       | UAbs -> call_sym a "ptlf_ext_abs"
       | UZToNat -> call_sym a "ptlf_ext_z_to_nat");
      store_i32 dst rax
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
       | BAsr     -> call_sym a "ptlf_ext_asr"
       | BLsl     -> call_sym a "ptlf_ext_lsl"
       | BTestBit -> call_sym a "ptlf_ext_testbit"
       | BU32Shr  -> call_sym a "ptlf_ext_u32_shr"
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
        | _ -> false
      in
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
      load_i64 rcx ptr;
      vmovdqu_load a 0 ~base:rcx ~disp:0;
      store_b256 dst 0
    | IB256StoreU (ptr, src) ->
      load_i64 rcx ptr;
      load_b256 0 src;
      vmovdqu_store a ~base:rcx ~disp:0 0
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

let emit_fast_hot_fn (isa : x86_isa) (a : asm) (name : string) : sym option =
  let r12 = 12 and r13 = 13 and r14 = 14 and r15 = 15 in
  let lanes = match isa with AVX2 -> 16 | AVX512_AMX -> 32 in
  let vbytes = lanes * 2 in
  let vload d base =
    match isa with
    | AVX2 -> vmovdqu_load a d ~base ~disp:0
    | AVX512_AMX -> z_vmovdqu32_load a d ~base ~disp:0
  in
  let vstore base s =
    match isa with
    | AVX2 -> vmovdqu_store a ~base ~disp:0 s
    | AVX512_AMX -> z_vmovdqu32_store a ~base ~disp:0 s
  in
  let vbcast16 reg imm =
    mov_r32_imm32 a rax imm;
    vmovd_xmm_r32 a reg rax;
    match isa with
    | AVX2 -> vpbroadcastw a reg reg
    | AVX512_AMX -> z_vpbroadcastw a reg reg
  in
  let vand d s1 s2 = match isa with AVX2 -> vpand a d s1 s2 | AVX512_AMX -> z_vpandd a d s1 s2 in
  let vor  d s1 s2 = match isa with AVX2 -> vpor  a d s1 s2 | AVX512_AMX -> z_vpord  a d s1 s2 in
  let vxor d s1 s2 = match isa with AVX2 -> vpxor a d s1 s2 | AVX512_AMX -> z_vpxord a d s1 s2 in
  let vandn d s1 s2 = match isa with AVX2 -> vpandn a d s1 s2 | AVX512_AMX -> z_vpandnd a d s1 s2 in
  let vadds d s1 s2 = match isa with AVX2 -> vpaddusw a d s1 s2 | AVX512_AMX -> z_vpaddusw a d s1 s2 in
  let vsubs d s1 s2 = match isa with AVX2 -> vpsubusw a d s1 s2 | AVX512_AMX -> z_vpsubusw a d s1 s2 in
  let vminu d s1 s2 = match isa with AVX2 -> vpminuw a d s1 s2 | AVX512_AMX -> z_vpminuw a d s1 s2 in
  let vmaxu d s1 s2 = match isa with AVX2 -> vpmaxuw a d s1 s2 | AVX512_AMX -> z_vpmaxuw a d s1 s2 in
  let vcmpeq16 d s1 s2 =
    match isa with
    | AVX2 -> vpcmpeqw a d s1 s2
    | AVX512_AMX -> z_vpcmpeqw_k a 1 s1 s2; z_vpmovm2w a d 1
  in
  let finish start_off =
    let end_off = cur_off a in
    Some { s_name = name; s_sec = SecText; s_bind = BindGlobal;
           s_type = TypeFunc; s_value = start_off; s_size = end_off - start_off }
  in
  match name with
  | "ptlf_p16_max_r_vec_simd" ->
    (* uint16_t ptlf_p16_max_r_vec_simd(const uint16_t * v [rdi], size_t n [rsi]) *)
    let start_off = cur_off a in
    let l_vloop = fresh_lbl a in
    let l_vdone = fresh_lbl a in
    let l_sloop = fresh_lbl a in
    let l_sdone = fresh_lbl a in
    vxor 0 0 0;
    vbcast16 1 32767;
    bind_lbl a l_vloop;
    cmp_r64_imm32 a rsi lanes;
    jcc_lbl a 0x82 l_vdone; (* jb *)
    vload 2 rdi;
    vand 2 2 1;
    vmaxu 0 0 2;
    add_r64_imm32 a rdi vbytes;
    sub_r64_imm32 a rsi lanes;
    jmp_lbl a l_vloop;
    bind_lbl a l_vdone;
    (* Preserve rdi/rsi across hmax call? hmax only touches rax, rcx, rbp, rsp! *)
    call_sym a "ptlf_mc_v16_hmax_u16";
    bind_lbl a l_sloop;
    cmp_r64_imm32 a rsi 0;
    jcc_lbl a 0x84 l_sdone; (* je *)
    movzx_r32_m16 a rcx ~base:rdi ~disp:0;
    and_r32_imm32 a rcx 32767;
    cmp_r32_r32 a rax rcx;
    cmovcc_r32 a 0x42 rax rcx; (* cmovb *)
    add_r64_imm32 a rdi 2;
    sub_r64_imm32 a rsi 1;
    jmp_lbl a l_sloop;
    bind_lbl a l_sdone;
    ret a;
    finish start_off

  | "ptlf_p16_mul_vec" ->
    (* void ptlf_p16_mul_vec(uint16_t * dst [rdi], const uint16_t * a [rsi], const uint16_t * b [rdx], size_t n [rcx]) *)
    let start_off = cur_off a in
    let l_vloop = fresh_lbl a in
    let l_vdone = fresh_lbl a in
    let l_sloop = fresh_lbl a in
    let l_sdone = fresh_lbl a in
    vbcast16 10 32767;
    vbcast16 11 32768;
    vbcast16 12 16384;
    vbcast16 13 1;
    vxor 14 14 14;
    bind_lbl a l_vloop;
    cmp_r64_imm32 a rcx lanes;
    jcc_lbl a 0x82 l_vdone; (* jb *)
    vload 0 rsi;
    vload 1 rdx;
    vand 2 0 10;        (* ra *)
    vand 3 1 10;        (* rb *)
    vadds 4 2 3;        (* adds_u16(ra, rb) *)
    vsubs 4 4 12;       (* subs_u16(..., bias) *)
    vmaxu 4 4 13;       (* max_u16(1, ...) *)
    vminu 4 4 10;       (* min_u16(32767, ...) *)
    vxor 5 0 1;
    vand 5 5 11;        (* s = (a ^ b) & 0x8000 *)
    vor  4 4 5;         (* s | r *)
    vcmpeq16 6 2 14;    (* ra == 0 *)
    vcmpeq16 7 3 14;    (* rb == 0 *)
    vor  6 6 7;         (* zmask *)
    vandn 0 6 4;        (* andnot(zmask, s | r) *)
    vstore rdi 0;
    add_r64_imm32 a rdi vbytes;
    add_r64_imm32 a rsi vbytes;
    add_r64_imm32 a rdx vbytes;
    sub_r64_imm32 a rcx lanes;
    jmp_lbl a l_vloop;
    bind_lbl a l_vdone;
    cmp_r64_imm32 a rcx 0;
    jcc_lbl a 0x84 l_sdone; (* fast exit when n is a multiple of lanes *)
    push_r64 a rbx; push_r64 a r12; push_r64 a r13; push_r64 a r14; push_r64 a r15;
    mov_r64_r64 a r12 rdi;
    mov_r64_r64 a r13 rsi;
    mov_r64_r64 a r14 rdx;
    mov_r64_r64 a r15 rcx;
    bind_lbl a l_sloop;
    movzx_r32_m16 a rdi ~base:r13 ~disp:0;
    movzx_r32_m16 a rsi ~base:r14 ~disp:0;
    call_sym a "p16_mul";
    mov_m16_r16 a ~base:r12 ~disp:0 rax;
    add_r64_imm32 a r12 2;
    add_r64_imm32 a r13 2;
    add_r64_imm32 a r14 2;
    sub_r64_imm32 a r15 1;
    cmp_r64_imm32 a r15 0;
    jcc_lbl a 0x85 l_sloop; (* jne *)
    pop_r64 a r15; pop_r64 a r14; pop_r64 a r13; pop_r64 a r12; pop_r64 a rbx;
    bind_lbl a l_sdone;
    ret a;
    finish start_off

  | "p16_mul" | "ptlf_ext_p16_mul_z" ->
    (* uint16_t/int32_t (c1 [edi], c2 [esi]) -> eax *)
    let start_off = cur_off a in
    let l_zero = fresh_lbl a in
    mov_r32_r32 a rax rdi;
    and_r32_imm32 a rax 32767;
    test_r32_r32 a rax rax;
    jcc_lbl a 0x84 l_zero;
    mov_r32_r32 a rcx rsi;
    and_r32_imm32 a rcx 32767;
    test_r32_r32 a rcx rcx;
    jcc_lbl a 0x84 l_zero;
    add_r32_r32 a rax rcx;
    sub_r32_imm32 a rax 16384;
    mov_r32_imm32 a rdx 1;
    cmp_r32_imm32 a rax 1;
    cmovcc_r32 a 0x4C rax rdx;
    mov_r32_imm32 a rdx 32767;
    cmp_r32_imm32 a rax 32767;
    cmovcc_r32 a 0x4F rax rdx;
    mov_r32_r32 a rcx rdi;
    xor_r32_r32 a rcx rsi;
    and_r32_imm32 a rcx 32768;
    or_r32_r32 a rax rcx;
    ret a;
    bind_lbl a l_zero;
    xor_r32_r32 a rax rax;
    ret a;
    finish start_off

  | "ptlf_p16_mul_scalar_vec" ->
    (* void ptlf_p16_mul_scalar_vec(uint16_t * dst [rdi], const uint16_t * a [rsi], uint16_t s [edx], size_t n [rcx]) *)
    let start_off = cur_off a in
    let l_vloop = fresh_lbl a in
    let l_vdone = fresh_lbl a in
    let l_sloop = fresh_lbl a in
    let l_sdone = fresh_lbl a in
    vmovd_xmm_r32 a 1 rdx;
    (match isa with
     | AVX2 -> vpbroadcastw a 1 1
     | AVX512_AMX -> z_vpbroadcastw a 1 1);
    vbcast16 10 32767;
    vbcast16 11 32768;
    vbcast16 12 16384;
    vbcast16 13 1;
    vxor 14 14 14;
    vand 3 1 10;     (* rb = s & 0x7fff *)
    vcmpeq16 7 3 14; (* rb == 0 *)
    bind_lbl a l_vloop;
    cmp_r64_imm32 a rcx lanes;
    jcc_lbl a 0x82 l_vdone;
    vload 0 rsi;
    vand 2 0 10;     (* ra *)
    vadds 4 2 3;
    vsubs 4 4 12;
    vmaxu 4 4 13;
    vminu 4 4 10;
    vxor 5 0 1;
    vand 5 5 11;
    vor  4 4 5;
    vcmpeq16 6 2 14; (* ra == 0 *)
    vor  6 6 7;      (* zmask *)
    vandn 0 6 4;
    vstore rdi 0;
    add_r64_imm32 a rdi vbytes;
    add_r64_imm32 a rsi vbytes;
    sub_r64_imm32 a rcx lanes;
    jmp_lbl a l_vloop;
    bind_lbl a l_vdone;
    cmp_r64_imm32 a rcx 0;
    jcc_lbl a 0x84 l_sdone;
    push_r64 a rbx; push_r64 a r12; push_r64 a r13; push_r64 a r14; push_r64 a r15;
    mov_r64_r64 a r12 rdi;
    mov_r64_r64 a r13 rsi;
    mov_r32_r32 a r14 rdx;
    and_r32_imm32 a r14 0xffff;
    mov_r64_r64 a r15 rcx;
    bind_lbl a l_sloop;
    movzx_r32_m16 a rdi ~base:r13 ~disp:0;
    mov_r32_r32 a rsi r14;
    call_sym a "p16_mul";
    mov_m16_r16 a ~base:r12 ~disp:0 rax;
    add_r64_imm32 a r12 2;
    add_r64_imm32 a r13 2;
    sub_r64_imm32 a r15 1;
    cmp_r64_imm32 a r15 0;
    jcc_lbl a 0x85 l_sloop;
    pop_r64 a r15; pop_r64 a r14; pop_r64 a r13; pop_r64 a r12; pop_r64 a rbx;
    bind_lbl a l_sdone;
    ret a;
    finish start_off

  | "p16_div" | "ptlf_ext_p16_div_z" ->
    (* uint16_t/int32_t (c1 [edi], c2 [esi]) -> eax *)
    let start_off = cur_off a in
    let l_zero = fresh_lbl a in
    mov_r32_r32 a rax rdi;
    and_r32_imm32 a rax 32767;
    test_r32_r32 a rax rax;
    jcc_lbl a 0x84 l_zero;
    mov_r32_r32 a rcx rsi;
    and_r32_imm32 a rcx 32767;
    test_r32_r32 a rcx rcx;
    jcc_lbl a 0x84 l_zero;
    add_r32_imm32 a rax 16384;
    sub_r32_r32 a rax rcx;
    mov_r32_imm32 a rdx 1;
    cmp_r32_imm32 a rax 1;
    cmovcc_r32 a 0x4C rax rdx;
    mov_r32_imm32 a rdx 32767;
    cmp_r32_imm32 a rax 32767;
    cmovcc_r32 a 0x4F rax rdx;
    mov_r32_r32 a rcx rdi;
    xor_r32_r32 a rcx rsi;
    and_r32_imm32 a rcx 32768;
    or_r32_r32 a rax rcx;
    ret a;
    bind_lbl a l_zero;
    xor_r32_r32 a rax rax;
    ret a;
    finish start_off

  | "ptlf_p16_div_scalar_vec" ->
    (* void ptlf_p16_div_scalar_vec(uint16_t * dst [rdi], const uint16_t * a [rsi], uint16_t s [edx], size_t n [rcx]) *)
    let start_off = cur_off a in
    let l_vloop = fresh_lbl a in
    let l_vdone = fresh_lbl a in
    let l_sloop = fresh_lbl a in
    let l_sdone = fresh_lbl a in
    vmovd_xmm_r32 a 1 rdx;
    (match isa with
     | AVX2 -> vpbroadcastw a 1 1
     | AVX512_AMX -> z_vpbroadcastw a 1 1);
    vbcast16 10 32767;
    vbcast16 11 32768;
    vbcast16 12 16384;
    vbcast16 13 1;
    vxor 14 14 14;
    vand 3 1 10;     (* rb = s & 0x7fff *)
    vcmpeq16 7 3 14; (* rb == 0 *)
    bind_lbl a l_vloop;
    cmp_r64_imm32 a rcx lanes;
    jcc_lbl a 0x82 l_vdone;
    vload 0 rsi;
    vand 2 0 10;     (* ra *)
    vadds 4 2 12;    (* ra + 16384 *)
    vsubs 4 4 3;     (* subs_u16(ra + 16384, rb) *)
    vmaxu 4 4 13;
    vminu 4 4 10;
    vxor 5 0 1;
    vand 5 5 11;
    vor  4 4 5;
    vcmpeq16 6 2 14;
    vor  6 6 7;
    vandn 0 6 4;
    vstore rdi 0;
    add_r64_imm32 a rdi vbytes;
    add_r64_imm32 a rsi vbytes;
    sub_r64_imm32 a rcx lanes;
    jmp_lbl a l_vloop;
    bind_lbl a l_vdone;
    cmp_r64_imm32 a rcx 0;
    jcc_lbl a 0x84 l_sdone;
    push_r64 a rbx; push_r64 a r12; push_r64 a r13; push_r64 a r14; push_r64 a r15;
    mov_r64_r64 a r12 rdi;
    mov_r64_r64 a r13 rsi;
    mov_r32_r32 a r14 rdx;
    and_r32_imm32 a r14 0xffff;
    mov_r64_r64 a r15 rcx;
    bind_lbl a l_sloop;
    movzx_r32_m16 a rdi ~base:r13 ~disp:0;
    mov_r32_r32 a rsi r14;
    call_sym a "p16_div";
    mov_m16_r16 a ~base:r12 ~disp:0 rax;
    add_r64_imm32 a r12 2;
    add_r64_imm32 a r13 2;
    sub_r64_imm32 a r15 1;
    cmp_r64_imm32 a r15 0;
    jcc_lbl a 0x85 l_sloop;
    pop_r64 a r15; pop_r64 a r14; pop_r64 a r13; pop_r64 a r12; pop_r64 a rbx;
    bind_lbl a l_sdone;
    ret a;
    finish start_off

  | "p16_sum_n" ->
    let start_off = cur_off a in
    sub_r64_imm32 a rsp 8;
    call_sym a "ptlf_p16_sum_n_vec";
    add_r64_imm32 a rsp 8;
    ret a;
    finish start_off

  | "p16_sum_block256" ->
    let start_off = cur_off a in
    sub_r64_imm32 a rsp 8;
    call_sym a "ptlf_p16_sum_block256_vec";
    add_r64_imm32 a rsp 8;
    ret a;
    finish start_off

  | "ptlf_p16_sum_block_acc" ->
    (* int32_t ptlf_p16_sum_block_acc(const uint16_t * v [rdi], size_t n [rsi], uint16_t r_max [edx], int32_t * out_q [rcx]) *)
    let start_off = cur_off a in
    let l_zero = fresh_lbl a in
    let l_loop = fresh_lbl a in
    let l_next = fresh_lbl a in
    let l_pos = fresh_lbl a in
    let l_done = fresh_lbl a in
    let l_kahan = fresh_lbl a in
    let l_ret = fresh_lbl a in
    let l_nz = fresh_lbl a in
    let l_knz = fresh_lbl a in
    and_r32_imm32 a rdx 0xffff;
    test_r32_r32 a rdx rdx;
    jcc_lbl a 0x84 l_zero; (* je *)
    push_r64 a rbx; push_r64 a r12; push_r64 a r13; push_r64 a r14; push_r64 a r15;
    mov_r64_r64 a r12 rdi; (* v *)
    mov_r64_r64 a r13 rsi; (* n *)
    mov_r64_r64 a r14 rcx; (* out_q *)
    mov_r32_r32 a r10 rdx;
    shr_r32_imm8 a r10 8;  (* r10d = q_max_u *)
    lea_r64_sym a r8 ".L_ptlf_ext_tbl_p16_mant_vals";
    lea_r64_sym a r9 ".L_ptlf_ext_tbl_p16_inv_q_vals";
    xor_r32_r32 a r11 r11; (* r11d = sum *)
    xor_r64_r64 a rbx rbx; (* rbx = i *)
    bind_lbl a l_loop;
    cmp_r64_r64 a rbx r13;
    jcc_lbl a 0x83 l_done; (* jae *)
    (* movzx eax, word [r12 + rbx*2] *)
    rex a ~w:0 ~r:0 ~x:(rbx lsr 3) ~b:(r12 lsr 3);
    emit_u8 a 0x0F; emit_u8 a 0xB7;
    modrm a ~md:0 ~reg:rax ~rm:4;
    sib a ~scale:1 ~index:rbx ~base:r12;
    mov_r32_r32 a rcx rax;
    and_r32_imm32 a rcx 32767; (* ecx = r *)
    test_r32_r32 a rcx rcx;
    jcc_lbl a 0x84 l_next; (* je *)
    mov_r32_r32 a rdx rcx;
    shr_r32_imm8 a rdx 8;      (* edx = r >> 8 *)
    mov_r32_r32 a r15 r10;
    sub_r32_r32 a r15 rdx;     (* r15d = d = q_max_u - (r >> 8) *)
    cmp_r32_imm32 a r15 14;
    jcc_lbl a 0x8D l_next;         (* jge 14 *)
    and_r32_imm32 a rcx 255;   (* ecx = k *)
    mov_r32_indexed4 a rdx ~base:r8 ~idx:rcx; (* edx = mant[k] *)
    mov_r32_indexed4 a rcx ~base:r9 ~idx:r15; (* ecx = inv_q[d] *)
    imul_r32_r32 a rdx rcx;    (* edx = vl *)
    and_r32_imm32 a rax 32768;
    test_r32_r32 a rax rax;
    jcc_lbl a 0x84 l_pos;          (* je -> positive *)
    sub_r32_r32 a r11 rdx;
    jmp_lbl a l_next;
    bind_lbl a l_pos;
    add_r32_r32 a r11 rdx;
    bind_lbl a l_next;
    add_r64_imm32 a rbx 1;
    jmp_lbl a l_loop;
    bind_lbl a l_done;
    test_r32_r32 a r11 r11;
    jcc_lbl a 0x85 l_nz;
    xor_r32_r32 a rax rax;
    mov_mem_r32 a ~base:r14 ~disp:0 rax;
    jmp_lbl a l_ret;
    bind_lbl a l_nz;
    (* s = abs(sum) *)
    mov_r32_r32 a rax r11;
    mov_r32_r32 a rdx r11;
    neg_r32 a rdx;
    test_r32_r32 a rax rax;
    cmovcc_r32 a 0x48 rax rdx; (* cmovs: if sum < 0, rax = -sum *)
    cmp_r32_imm32 a rax 16384;
    jcc_lbl a 0x8C l_kahan;        (* jl 16384 *)
    sub_r32_imm32 a r10 64;    (* q_max = q_max_u - 64 *)
    mov_mem_r32 a ~base:r14 ~disp:0 r10;
    mov_r32_r32 a rax r11;
    sar_r32_imm8 a rax 10;
    jmp_lbl a l_ret;
    bind_lbl a l_kahan;
    (* Rare cancellation fallback: exact = p16_sum_kahan(v, n) *)
    mov_r64_r64 a rdi r12;
    mov_r64_r64 a rsi r13;
    call_sym a "p16_sum_kahan";
    mov_r32_r32 a r15 rax;     (* exact *)
    mov_r32_r32 a rcx rax;
    and_r32_imm32 a rcx 32767; (* re *)
    test_r32_r32 a rcx rcx;
    jcc_lbl a 0x85 l_knz;
    xor_r32_r32 a rax rax;
    mov_mem_r32 a ~base:r14 ~disp:0 rax;
    jmp_lbl a l_ret;
    bind_lbl a l_knz;
    mov_r32_r32 a rdx rcx;
    shr_r32_imm8 a rdx 8;
    sub_r32_imm32 a rdx 64;
    mov_mem_r32 a ~base:r14 ~disp:0 rdx;
    and_r32_imm32 a rcx 255;
    lea_r64_sym a r8 ".L_ptlf_ext_tbl_p16_mant_vals";
    mov_r32_indexed4 a rax ~base:r8 ~idx:rcx;
    shl_r32_imm8 a rax 1;
    mov_r32_r32 a rdx rax;
    neg_r32 a rdx;
    and_r32_imm32 a r15 32768;
    test_r32_r32 a r15 r15;
    cmovcc_r32 a 0x45 rax rdx; (* cmovne -> neg *)
    bind_lbl a l_ret;
    pop_r64 a r15; pop_r64 a r14; pop_r64 a r13; pop_r64 a r12; pop_r64 a rbx;
    ret a;
    bind_lbl a l_zero;
    xor_r32_r32 a rax rax;
    mov_mem_r32 a ~base:rcx ~disp:0 rax;
    ret a;
    finish start_off

  | "ptlf_isa_b8_mac_i8" | "ptlf_ext_isa_mac_i8_b8"
  | "ptlf_ext_isa_vnni_mac_i8_b8"
  | "ptlf_isa_b8_swar2_mac_m7" | "ptlf_ext_isa_swar2_mac_m7_b8" ->
    (* b8_t(acc=ymm0, vx=ymm1, w=ymm2, sc=edi) -> ymm0: acc[k] += dot4(vx, w) * sc *)
    let start_off = cur_off a in
    vpabsb a 3 1;
    vpsignb a 4 2 1;
    vpmaddubsw a 3 3 4;
    mov_r32_imm32 a rax 1;
    vmovd_xmm_r32 a 4 rax;
    vpbroadcastw a 4 4;
    vpmaddwd a 3 3 4;
    vmovd_xmm_r32 a 4 rdi;
    vpbroadcastd a 4 4;
    vpmulld a 3 3 4;
    vpaddd a 0 0 3;
    ret a;
    finish start_off

  | "ptlf_isa_b8_mac2x2_i8" | "ptlf_ext_isa_mac2x2_i8_b8"
  | "ptlf_ext_isa_vnni_mac2x2_i8_b8" ->
    (* sret rdi -> b32_i32_t; acc=[rsp+8..135]; vx0=ymm0, vx1=ymm1, wa=ymm2, wb=ymm3;
       sc0a=esi, sc0b=edx, sc1a=ecx, sc1b=r8d; returns rax=rdi *)
    let start_off = cur_off a in
    vpabsb a 4 0;
    vpabsb a 5 1;
    mov_r32_imm32 a rax 1;
    vmovd_xmm_r32 a 6 rax;
    vpbroadcastw a 6 6;
    let mac_one ~abs_x ~x ~w ~sc_reg ~off =
      vpsignb a 7 w x;
      vpmaddubsw a 7 abs_x 7;
      vpmaddwd a 7 7 6;
      vmovd_xmm_r32 a 8 sc_reg;
      vpbroadcastd a 8 8;
      vpmulld a 7 7 8;
      vmovdqu_load a 8 ~base:rsp ~disp:(8 + off);
      vpaddd a 7 8 7;
      vmovdqu_store a ~base:rdi ~disp:off 7
    in
    mac_one ~abs_x:4 ~x:0 ~w:2 ~sc_reg:rsi ~off:0;
    mac_one ~abs_x:4 ~x:0 ~w:3 ~sc_reg:rdx ~off:32;
    mac_one ~abs_x:5 ~x:1 ~w:2 ~sc_reg:rcx ~off:64;
    mac_one ~abs_x:5 ~x:1 ~w:3 ~sc_reg:r8  ~off:96;
    mov_r64_r64 a rax rdi;
    ret a;
    finish start_off

  | "ptlf_isa_b8_hsum" ->
    (* int32_t(v=ymm0) -> eax: sum_{k=0..7} v[k] *)
    let start_off = cur_off a in
    vextracti128 a 1 0 1;
    vpaddd_128 a 0 0 1;
    vpshufd_128 a 1 0 78;
    vpaddd_128 a 0 0 1;
    vpshufd_128 a 1 0 177;
    vpaddd_128 a 0 0 1;
    vmovd_r32_xmm a rax 0;
    ret a;
    finish start_off

  | "ptlf_ext_m_msb32" ->
    (* int32_t ptlf_ext_m_msb32(int32_t x [edi]) -> eax *)
    let start_off = cur_off a in
    let l_done = fresh_lbl a in
    xor_r32_r32 a rax rax;
    test_r32_r32 a rdi rdi;
    jcc_lbl a 0x8E l_done; (* jle *)
    emit_u8 a 0x0F; emit_u8 a 0xBD; emit_u8 a 0xC7; (* bsr eax, edi *)
    bind_lbl a l_done;
    ret a;
    finish start_off

  | "ptlf_ext_m_q8_encode_norm_r" ->
    (* int32_t(neg=edi, r_bias=esi, bexp=edx, s_norm=ecx) -> eax *)
    let start_off = cur_off a in
    let l_zero = fresh_lbl a in
    let l_lo = fresh_lbl a in
    let l_idx_ok = fresh_lbl a in
    let l_pos = fresh_lbl a in
    test_r32_r32 a rcx rcx;
    jcc_lbl a 0x8E l_zero; (* s_norm <= 0 -> 0 *)
    xor_r32_r32 a r8 r8;   (* r8d = q_hi_256 = 0 *)
    cmp_r32_imm32 a rcx 7714527;
    jcc_lbl a 0x8C l_lo;   (* jl -> q_hi=0, s2=s_norm *)
    mov_r32_imm32 a r8 256;
    add_r32_imm32 a rcx 32;
    sar_r32_imm8 a rcx 6;
    mov_r32_imm32 a r9 2227;
    imul_r32_r32 a rcx r9;
    add_r32_imm32 a rcx 32;
    sar_r32_imm8 a rcx 6;
    bind_lbl a l_lo;
    (* idx0 = (((s2 + 1024) >> 11) - 2046) >> 2 *)
    add_r32_imm32 a rcx 1024;
    sar_r32_imm8 a rcx 11;
    sub_r32_imm32 a rcx 2046;
    sar_r32_imm8 a rcx 2;
    xor_r32_r32 a r9 r9;
    test_r32_r32 a rcx rcx;
    cmovcc_r32 a 0x48 rcx r9; (* cmovs: if idx0 < 0 then 0 *)
    mov_r32_imm32 a r9 429;
    cmp_r32_imm32 a rcx 429;
    cmovcc_r32 a 0x4F rcx r9; (* cmovg: if idx > 429 then 429 *)
    bind_lbl a l_idx_ok;
    lea_r64_sym a r10 ".L_ptlf_ext_tbl_p16_k_lut_vals";
    mov_r32_indexed4 a rax ~base:r10 ~idx:rcx; (* eax = k *)
    (* bexp_rungs = (bexp * 298180 + 512) >> 10 *)
    mov_r32_imm32 a r9 298180;
    imul_r32_r32 a rdx r9;
    add_r32_imm32 a rdx 512;
    sar_r32_imm8 a rdx 10;
    (* r_raw = 16384 + r_bias + q_hi*256 + k + bexp_rungs *)
    add_r32_r32 a rax rsi;
    add_r32_r32 a rax r8;
    add_r32_r32 a rax rdx;
    add_r32_imm32 a rax 16384;
    mov_r32_imm32 a r9 1;
    cmp_r32_imm32 a rax 1;
    cmovcc_r32 a 0x4C rax r9; (* cmovl -> 1 *)
    mov_r32_imm32 a r9 32767;
    cmp_r32_imm32 a rax 32767;
    cmovcc_r32 a 0x4F rax r9; (* cmovg -> 32767 *)
    test_r32_r32 a rdi rdi;
    jcc_lbl a 0x84 l_pos;
    mov_r32_imm32 a r9 32768;
    or_r32_r32 a rax r9;
    bind_lbl a l_pos;
    ret a;
    bind_lbl a l_zero;
    xor_r32_r32 a rax rax;
    ret a;
    finish start_off

  | "ptlf_m_q8_encode_hsum" | "ptlf_ext_m_q8_encode_hsum" ->
    (* int32_t/uint16_t(hsum=edi, r_bias=esi, sh_tot=edx) -> eax *)
    let start_off = cur_off a in
    let l_zero = fresh_lbl a in
    let l_min = fresh_lbl a in
    let l_gt22 = fresh_lbl a in
    let l_call = fresh_lbl a in
    test_r32_r32 a rdi rdi;
    jcc_lbl a 0x84 l_zero;
    cmp_r32_imm32 a rsi (-1000000000);
    jcc_lbl a 0x8E l_zero;
    cmp_r32_imm32 a rdi (-2147483647);
    jcc_lbl a 0x8E l_min;
    (* neg = (hsum < 0), mag = abs(hsum) *)
    mov_r32_r32 a r8 rdi;  (* r8d = hsum *)
    mov_r32_r32 a r9 rdi;
    neg_r32 a r9;
    xor_r32_r32 a rdi rdi; (* edi = neg = 0 *)
    test_r32_r32 a r8 r8;
    mov_r32_imm32 a r10 1;
    cmovcc_r32 a 0x48 rdi r10; (* cmovs -> neg = 1 *)
    cmovcc_r32 a 0x48 r8 r9;   (* cmovs -> mag = -hsum *)
    (* e2 = bsr(mag) *)
    (* bsr r9d, r8d: REX(R=1,B=1) 0F BD C8 *)
    rex a ~w:0 ~r:1 ~x:0 ~b:1;
    emit_u8 a 0x0F; emit_u8 a 0xBD; modrm a ~md:3 ~reg:r9 ~rm:r8;
    (* bexp = e2 + sh_tot - 9 -> edx *)
    add_r32_r32 a rdx r9;
    sub_r32_imm32 a rdx 9;
    (* s_norm -> ecx *)
    cmp_r32_imm32 a r9 22;
    jcc_lbl a 0x8F l_gt22; (* jg *)
    mov_r32_imm32 a rcx 22;
    sub_r32_r32 a rcx r9;  (* ecx = 22 - e2 *)
    shl_r32_cl a r8;
    mov_r32_r32 a rcx r8;
    jmp_lbl a l_call;
    bind_lbl a l_gt22;
    mov_r32_r32 a rcx r9;
    sub_r32_imm32 a rcx 23; (* ecx = e2 - 23 *)
    mov_r32_imm32 a r10 1;
    shl_r32_cl a r10;       (* r10d = 1 << (e2 - 23) *)
    add_r32_r32 a r8 r10;   (* r8d = mag + half *)
    add_r32_imm32 a rcx 1;  (* ecx = e2 - 22 *)
    sar_r32_cl a r8;
    mov_r32_r32 a rcx r8;
    jmp_lbl a l_call;
    bind_lbl a l_min;
    mov_r32_imm32 a rdi 1;
    add_r32_imm32 a rdx 21; (* 30 + sh_tot - 9 *)
    mov_r32_imm32 a rcx 8388607;
    bind_lbl a l_call;
    (* Inlined ptlf_ext_m_q8_encode_norm_r(neg=edi, r_bias=esi, bexp=edx, s_norm=ecx) -> eax *)
    let l_lo = fresh_lbl a in
    let l_pos = fresh_lbl a in
    test_r32_r32 a rcx rcx;
    jcc_lbl a 0x8E l_zero;
    xor_r32_r32 a r8 r8;
    cmp_r32_imm32 a rcx 7714527;
    jcc_lbl a 0x8C l_lo;
    mov_r32_imm32 a r8 256;
    add_r32_imm32 a rcx 32;
    sar_r32_imm8 a rcx 6;
    mov_r32_imm32 a r9 2227;
    imul_r32_r32 a rcx r9;
    add_r32_imm32 a rcx 32;
    sar_r32_imm8 a rcx 6;
    bind_lbl a l_lo;
    add_r32_imm32 a rcx 1024;
    sar_r32_imm8 a rcx 11;
    sub_r32_imm32 a rcx 2046;
    sar_r32_imm8 a rcx 2;
    xor_r32_r32 a r9 r9;
    test_r32_r32 a rcx rcx;
    cmovcc_r32 a 0x48 rcx r9;
    mov_r32_imm32 a r9 429;
    cmp_r32_imm32 a rcx 429;
    cmovcc_r32 a 0x4F rcx r9;
    lea_r64_sym a r10 ".L_ptlf_ext_tbl_p16_k_lut_vals";
    mov_r32_indexed4 a rax ~base:r10 ~idx:rcx;
    mov_r32_imm32 a r9 298180;
    imul_r32_r32 a rdx r9;
    add_r32_imm32 a rdx 512;
    sar_r32_imm8 a rdx 10;
    add_r32_r32 a rax rsi;
    add_r32_r32 a rax r8;
    add_r32_r32 a rax rdx;
    add_r32_imm32 a rax 16384;
    mov_r32_imm32 a r9 1;
    cmp_r32_imm32 a rax 1;
    cmovcc_r32 a 0x4C rax r9;
    mov_r32_imm32 a r9 32767;
    cmp_r32_imm32 a rax 32767;
    cmovcc_r32 a 0x4F rax r9;
    test_r32_r32 a rdi rdi;
    jcc_lbl a 0x84 l_pos;
    mov_r32_imm32 a r9 32768;
    or_r32_r32 a rax r9;
    bind_lbl a l_pos;
    ret a;
    bind_lbl a l_zero;
    xor_r32_r32 a rax rax;
    ret a;
    finish start_off

  | "ptlf_isa_b8_mac_m9" | "ptlf_ext_isa_mac_m9_b8"
  | "ptlf_isa_b8_swar2_mac_m9" | "ptlf_ext_isa_swar2_mac_m9_b8" ->
    (* b8_t(acc=ymm0, x=[rsp+8], w=[rsp+72], sc=edi) -> ymm0: acc[k] += (dot4_i16(x, w) >> 1) * sc *)
    let start_off = cur_off a in
    vmovdqu_load a 1 ~base:rsp ~disp:8;
    vmovdqu_load a 2 ~base:rsp ~disp:40;
    vmovdqu_load a 3 ~base:rsp ~disp:72;
    vmovdqu_load a 4 ~base:rsp ~disp:104;
    vpmaddwd a 1 1 3;
    vpmaddwd a 2 2 4;
    vpaddd a 1 1 2;
    vpsrad_imm a 1 1 1;
    vmovd_xmm_r32 a 3 rdi;
    vpbroadcastd a 3 3;
    vpmulld a 1 1 3;
    vpaddd a 0 0 1;
    ret a;
    finish start_off

  | "ptlf_ext_isa_chunk_acc_b8" ->
    (* b8_t(tot=ymm0, c=ymm1, sh=edi) -> ymm0: tot + (c >> sh) *)
    let start_off = cur_off a in
    vmovd_xmm_r32 a 2 rdi;
    vpsrad_xmm a 1 1 2;
    vpaddd a 0 0 1;
    ret a;
    finish start_off

  | "ptlf_ext_isa_hsum8_shr3_b8" ->
    (* int32_t(v=ymm0) -> eax: sum_{k=0..7} (v[k] >> 3) -- exact match to Coq b8_hsum (b8_srai tot 3) *)
    let start_off = cur_off a in
    vpsrad_imm a 0 0 3;
    vextracti128 a 1 0 1;
    vpaddd_128 a 0 0 1;
    vpshufd_128 a 1 0 78;
    vpaddd_128 a 0 0 1;
    vpshufd_128 a 1 0 177;
    vpaddd_128 a 0 0 1;
    vmovd_r32_xmm a rax 0;
    ret a;
    finish start_off

  | "ptlf_isa_b8_dot_i16" | "ptlf_ext_isa_vnni_dot_i16_b8" ->
    (* b8_t(x=[rsp+8], w=[rsp+72]) -> ymm0: 8 int32 lanes of pair-summed i16*i16 *)
    let start_off = cur_off a in
    vmovdqu_load a 0 ~base:rsp ~disp:8;
    vmovdqu_load a 1 ~base:rsp ~disp:40;
    vmovdqu_load a 2 ~base:rsp ~disp:72;
    vmovdqu_load a 3 ~base:rsp ~disp:104;
    vpmaddwd a 0 0 2;
    vpmaddwd a 1 1 3;
    vpaddd a 0 0 1;
    ret a;
    finish start_off

  | "ptlf_ext_isa_dot32_i16_b32" ->
    (* int32_t(x=[rsp+8], w=[rsp+72]) -> eax: scalar sum of 32 i16*i16 products *)
    let start_off = cur_off a in
    vmovdqu_load a 0 ~base:rsp ~disp:8;
    vmovdqu_load a 1 ~base:rsp ~disp:40;
    vmovdqu_load a 2 ~base:rsp ~disp:72;
    vmovdqu_load a 3 ~base:rsp ~disp:104;
    vpmaddwd a 0 0 2;
    vpmaddwd a 1 1 3;
    vpaddd a 0 0 1;
    vextracti128 a 1 0 1;
    vpaddd_128 a 0 0 1;
    vpshufd_128 a 1 0 78;
    vpaddd_128 a 0 0 1;
    vpshufd_128 a 1 0 177;
    vpaddd_128 a 0 0 1;
    vmovd_r32_xmm a rax 0;
    ret a;
    finish start_off

  | "ptlf_acc_merge" ->
    (* void ptlf_acc_merge(ptlf_acc_t * acc [rdi], int32_t c_sum [esi], int32_t c_q [edx]) *)
    let start_off = cur_off a in
    let l_ret = fresh_lbl a in
    let l_init = fresh_lbl a in
    let l_eq = fresh_lbl a in
    let l_gt = fresh_lbl a in
    let l_lt = fresh_lbl a in
    let l_norm = fresh_lbl a in
    let l_store = fresh_lbl a in
    let l_gt14 = fresh_lbl a in
    test_r32_r32 a rsi rsi;
    jcc_lbl a 0x84 l_ret;  (* c_sum == 0 -> return *)
    mov_r32_mem a rax ~base:rdi ~disp:0;  (* eax = asum *)
    test_r32_r32 a rax rax;
    jcc_lbl a 0x84 l_init; (* asum == 0 -> store (c_sum, c_q) *)
    mov_r32_mem a r8 ~base:rdi ~disp:4;   (* r8d = aq *)
    cmp_r32_r32 a rdx r8;
    jcc_lbl a 0x84 l_eq;   (* c_q == aq *)
    jcc_lbl a 0x8F l_gt;   (* c_q > aq (jg) *)
    (* c_q < aq: d = aq - c_q *)
    bind_lbl a l_lt;
    mov_r32_r32 a rcx r8;
    sub_r32_r32 a rcx rdx; (* ecx = d *)
    cmp_r32_imm32 a rcx 14;
    jcc_lbl a 0x8D l_norm; (* d >= 14 -> asum unchanged *)
    lea_r64_sym a r9 ".L_ptlf_ext_tbl_p16_inv_q_vals";
    mov_r32_indexed4 a r10 ~base:r9 ~idx:rcx;
    imul_r32_r32 a rsi r10;
    sar_r32_imm8 a rsi 11;
    add_r32_r32 a rax rsi; (* eax = asum + sc *)
    jmp_lbl a l_norm;
    (* c_q > aq: d = c_q - aq *)
    bind_lbl a l_gt;
    mov_r32_r32 a rcx rdx;
    sub_r32_r32 a rcx r8;  (* ecx = d *)
    mov_r32_r32 a r8 rdx;  (* new aq = c_q *)
    cmp_r32_imm32 a rcx 14;
    jcc_lbl a 0x8C l_gt14;
    mov_r32_r32 a rax rsi; (* sc = 0 -> new asum = c_sum *)
    jmp_lbl a l_norm;
    bind_lbl a l_gt14;
    lea_r64_sym a r9 ".L_ptlf_ext_tbl_p16_inv_q_vals";
    mov_r32_indexed4 a r10 ~base:r9 ~idx:rcx;
    imul_r32_r32 a rax r10;
    sar_r32_imm8 a rax 11;
    add_r32_r32 a rax rsi; (* new asum = c_sum + ((asum * iq) >> 11) *)
    jmp_lbl a l_norm;
    (* c_q == aq *)
    bind_lbl a l_eq;
    add_r32_r32 a rax rsi;
    jmp_lbl a l_norm;
    (* asum == 0 *)
    bind_lbl a l_init;
    mov_r32_r32 a rax rsi;
    mov_r32_r32 a r8 rdx;
    (* Normalize while |eax| >= 1048576: eax = ((eax >> 1) * 1113) >> 10; r8d += 1 *)
    bind_lbl a l_norm;
    mov_r32_r32 a rcx rax;
    mov_r32_r32 a r10 rax;
    neg_r32 a r10;
    test_r32_r32 a rcx rcx;
    cmovcc_r32 a 0x48 rcx r10; (* ecx = abs(eax) *)
    cmp_r32_imm32 a rcx 1048576;
    jcc_lbl a 0x8C l_store;    (* jl 1048576 -> done *)
    sar_r32_imm8 a rax 1;
    mov_r32_imm32 a r10 1113;
    imul_r32_r32 a rax r10;
    sar_r32_imm8 a rax 10;
    add_r32_imm32 a r8 1;
    jmp_lbl a l_norm;
    bind_lbl a l_store;
    mov_mem_r32 a ~base:rdi ~disp:0 rax;
    mov_mem_r32 a ~base:rdi ~disp:4 r8;
    bind_lbl a l_ret;
    ret a;
    finish start_off

  | "ptlf_q8_tile4x1_raw_i8_simd" ->
    let start_off = cur_off a in
    jmp_sym a "ptlf_mc_q8_tile4x1_raw_i8";
    finish start_off

  | "ptlf_q8_tile4x2_raw_i8_simd" ->
    let start_off = cur_off a in
    jmp_sym a "ptlf_mc_q8_tile4x2_raw_i8";
    finish start_off

  | "ptlf_q8_tile4x1_raw_i16_simd" ->
    let start_off = cur_off a in
    mov_r64_r64 a rsi rdx;
    mov_r64_r64 a rdx rcx;
    mov_r64_r64 a rcx r8;
    mov_r64_r64 a r8  r9;
    mov_r64_mem a r9  ~base:rsp ~disp:8;
    mov_r64_mem a rax ~base:rsp ~disp:16;
    push_r64 a rax;
    call_sym a "ptlf_mc_q8_tile4x1_raw_i16";
    add_r64_imm32 a rsp 8;
    ret a;
    finish start_off

  | "ptlf_q8_tile4x2_raw_i16_simd" ->
    let start_off = cur_off a in
    mov_r64_r64 a rsi rdx;
    mov_r64_r64 a rdx rcx;
    mov_r64_r64 a rcx r8;
    mov_r64_r64 a r8  r9;
    mov_r64_mem a r9  ~base:rsp ~disp:8;
    mov_r64_mem a rax ~base:rsp ~disp:32;
    push_r64 a rax;
    mov_r64_mem a rax ~base:rsp ~disp:32;
    push_r64 a rax;
    mov_r64_mem a rax ~base:rsp ~disp:32;
    push_r64 a rax;
    call_sym a "ptlf_mc_q8_tile4x2_raw_i16";
    add_r64_imm32 a rsp 24;
    ret a;
    finish start_off

  | ("ptlf_isa_amx_gemv_16x1" | "ptlf_isa_amx_gemv_16x1_fallback") when isa = AVX512_AMX ->
    (* void ptlf_isa_amx_gemv_16x1(out[rdi], a_u8[rsi], a_rel[rdx], b_amx[rcx],
       b_wsum[r8], b_rel[r9], nb[[rbp+16]], sh_chunk[[rbp+24]]) *)
    let start_off = cur_off a in
    push_r64 a rbp;
    mov_r64_r64 a rbp rsp;
    push_r64 a rbx;
    push_r64 a r12;
    push_r64 a r13;
    push_r64 a r14;
    push_r64 a r15;
    mov_r64_mem a r10 ~base:rbp ~disp:16; (* r10 = nb *)
    mov_r32_mem a rax ~base:rbp ~disp:24; (* eax = sh_chunk *)
    let l_sh_ge0 = fresh_lbl a and l_sh_le31 = fresh_lbl a in
    test_r32_r32 a rax rax;
    jcc_lbl a 0x8D l_sh_ge0; (* jge *)
    xor_r32_r32 a rax rax;
    bind_lbl a l_sh_ge0;
    mov_r32_imm32 a r11 31;
    cmp_r32_r32 a rax r11;
    jcc_lbl a 0x8E l_sh_le31; (* jle *)
    mov_r32_r32 a rax r11;
    bind_lbl a l_sh_le31;
    vmovd_xmm_r32 a 15 rax; (* xmm15 = clamped sh_chunk *)
    z_vpxord a 14 14 14;    (* zmm14 = tot *)
    xor_r32_r32 a r11 r11;  (* r11 = b0 = 0 *)
    let l_outer = fresh_lbl a and l_outer_done = fresh_lbl a in
    bind_lbl a l_outer;
    cmp_r64_r64 a r11 r10;
    jcc_lbl a 0x83 l_outer_done; (* jae *)
    mov_r64_r64 a r12 r11;
    add_r64_imm32 a r12 16;
    let l_bend_ok = fresh_lbl a in
    cmp_r64_r64 a r12 r10;
    jcc_lbl a 0x82 l_bend_ok; (* jb *)
    mov_r64_r64 a r12 r10;
    bind_lbl a l_bend_ok;
    z_vpxord a 13 13 13;    (* zmm13 = c *)
    mov_r64_r64 a r13 r11;  (* r13 = b = b0 *)
    let l_inner = fresh_lbl a and l_inner_done = fresh_lbl a in
    bind_lbl a l_inner;
    cmp_r64_r64 a r13 r12;
    jcc_lbl a 0x83 l_inner_done; (* jae *)
    z_vpxord a 0 0 0; z_vpxord a 4 4 4; z_vpxord a 5 5 5; z_vpxord a 6 6 6;
    for kd = 0 to 7 do
      let acc = match kd land 3 with 0 -> 0 | 1 -> 4 | 2 -> 5 | _ -> 6 in
      z_vpbroadcastd_mem a 1 ~base:rsi ~disp:(kd * 4);
      z_vpdpbusd_mem a acc 1 ~base:rcx ~disp:(kd * 64)
    done;
    z_vpaddd a 0 0 4;
    z_vpaddd a 5 5 6;
    z_vpaddd a 0 0 5;
    z_vmovdqu32_load a 1 ~base:r8 ~disp:0;
    z_vpsubd a 0 0 1;
    vmovdqu_load a 2 ~base:r9 ~disp:0;
    vpbroadcastw_mem_256 a 3 ~base:rdx ~disp:0;
    vpmulhrsw a 2 2 3;
    z_vpmovsxwd a 2 2;
    z_vpmulld a 0 0 2;
    z_vpsrad_imm a 0 0 3;
    z_vpaddd a 13 13 0;
    add_r64_imm32 a rsi 32;
    add_r64_imm32 a rdx 2;
    add_r64_imm32 a rcx 512;
    add_r64_imm32 a r8 64;
    add_r64_imm32 a r9 32;
    add_r64_imm32 a r13 1;
    jmp_lbl a l_inner;
    bind_lbl a l_inner_done;
    z_vpsrad_xmm a 13 13 15;
    z_vpaddd a 14 14 13;
    add_r64_imm32 a r11 16;
    jmp_lbl a l_outer;
    bind_lbl a l_outer_done;
    z_vmovdqu32_store a ~base:rdi ~disp:0 14;
    pop_r64 a r15;
    pop_r64 a r14;
    pop_r64 a r13;
    pop_r64 a r12;
    pop_r64 a rbx;
    mov_r64_r64 a rsp rbp;
    pop_r64 a rbp;
    ret a;
    finish start_off

  | ("ptlf_isa_amx_gemm_16x16" | "ptlf_isa_amx_gemm_16x16_fallback") when isa = AVX512_AMX ->
    (* void ptlf_isa_amx_gemm_16x16(out[rdi], a_u8[rsi], a_rel[rdx], b_amx[rcx],
       b_wsum[r8], b_rel[r9], nb[[rbp+16]], sh_chunk[[rbp+24]])
       Runtime dispatches to hardware AMX-INT8 (tdpbusd) when CPUID+XCR0 bit 1 is set,
       otherwise runs hardware AVX-512 VNNI (vpdpbusd). *)
    let start_off = cur_off a in
    push_r64 a rbp;
    mov_r64_r64 a rbp rsp;
    push_r64 a rbx;
    push_r64 a r12;
    push_r64 a r13;
    push_r64 a r14;
    push_r64 a r15;
    (* [rsp+0..1023]=c[16][16], [rsp+1024..2047]=amx_dot[16][16], [rsp+2048..2111]=tilecfg(64B),
       [rsp+2112..2159]=saved args during caps call; total 2168B (5 pushes+rbp+ret+2168 = 2224, 16B aligned) *)
    sub_r64_imm32 a rsp 2168;
    mov_mem_r64 a ~base:rsp ~disp:2112 rdi;
    mov_mem_r64 a ~base:rsp ~disp:2120 rsi;
    mov_mem_r64 a ~base:rsp ~disp:2128 rdx;
    mov_mem_r64 a ~base:rsp ~disp:2136 rcx;
    mov_mem_r64 a ~base:rsp ~disp:2144 r8;
    mov_mem_r64 a ~base:rsp ~disp:2152 r9;
    call_sym a "ptlf_mc_x86_caps";
    and_r32_imm32 a rax 2;
    mov_r32_r32 a r14 rax; (* r14d != 0 iff hardware AMX-INT8 enabled AND nb >= 8 *)
    mov_r64_mem a r10 ~base:rbp ~disp:16; (* r10 = nb *)
    cmp_r64_imm32 a r10 8;
    let l_amx_nb_ok = fresh_lbl a in
    jcc_lbl a 0x83 l_amx_nb_ok; (* jae *)
    xor_r32_r32 a r14 r14;
    bind_lbl a l_amx_nb_ok;
    mov_r64_mem a rdi ~base:rsp ~disp:2112;
    mov_r64_mem a rsi ~base:rsp ~disp:2120;
    mov_r64_mem a rdx ~base:rsp ~disp:2128;
    mov_r64_mem a rcx ~base:rsp ~disp:2136;
    mov_r64_mem a r8  ~base:rsp ~disp:2144;
    mov_r64_mem a r9  ~base:rsp ~disp:2152;
    let l_skip_cfg = fresh_lbl a in
    test_r32_r32 a r14 r14;
    jcc_lbl a 0x84 l_skip_cfg;
    (* Build 64-byte AMX tilecfg at [rsp+2048]: palette=1, tmm0=16x64B, tmm1=16x32B, tmm2=8x64B *)
    z_vpxord a 0 0 0;
    z_vmovdqu32_store a ~base:rsp ~disp:2048 0;
    mov_r32_imm32 a rax 1;    mov_mem_r16 a ~base:rsp ~disp:2048 rax; (* palette_id=1, start_row=0 *)
    mov_r32_imm32 a rax 64;   mov_mem_r16 a ~base:rsp ~disp:2064 rax; (* colsb[0]=64 *)
    mov_r32_imm32 a rax 32;   mov_mem_r16 a ~base:rsp ~disp:2066 rax; (* colsb[1]=32 *)
    mov_r32_imm32 a rax 64;   mov_mem_r16 a ~base:rsp ~disp:2068 rax; (* colsb[2]=64 *)
    mov_r32_imm32 a rax 0x1010; mov_mem_r16 a ~base:rsp ~disp:2096 rax; (* rows[0]=16, rows[1]=16 *)
    mov_r32_imm32 a rax 8;    mov_mem_r16 a ~base:rsp ~disp:2098 rax; (* rows[2]=8 *)
    mov_r64_r64 a rax rdi;
    lea_r64_mem a rdi ~base:rsp ~disp:2048;
    amx_ldtilecfg_rdi a;
    mov_r64_r64 a rdi rax;
    mov_r64_imm64 a r15 32L; (* A stride = 32B *)
    mov_r64_imm64 a rbx 64L; (* B/C stride = 64B *)
    bind_lbl a l_skip_cfg;
    mov_r64_mem a r10 ~base:rbp ~disp:16; (* r10 = nb *)
    mov_r32_mem a rax ~base:rbp ~disp:24; (* eax = sh_chunk *)
    let l_sh_ge0 = fresh_lbl a and l_sh_le31 = fresh_lbl a in
    test_r32_r32 a rax rax;
    jcc_lbl a 0x8D l_sh_ge0;
    xor_r32_r32 a rax rax;
    bind_lbl a l_sh_ge0;
    mov_r32_imm32 a r11 31;
    cmp_r32_r32 a rax r11;
    jcc_lbl a 0x8E l_sh_le31;
    mov_r32_r32 a rax r11;
    bind_lbl a l_sh_le31;
    vmovd_xmm_r32 a 15 rax; (* xmm15 = sh_chunk *)
    for m = 0 to 15 do z_vpxord a (16 + m) (16 + m) (16 + m) done; (* zmm16..31 = tot[0..15] *)
    xor_r32_r32 a r11 r11; (* b0 = 0 *)
    let l_outer = fresh_lbl a and l_outer_done = fresh_lbl a in
    bind_lbl a l_outer;
    cmp_r64_r64 a r11 r10;
    jcc_lbl a 0x83 l_outer_done;
    mov_r64_r64 a r12 r11;
    add_r64_imm32 a r12 16;
    let l_bend_ok = fresh_lbl a in
    cmp_r64_r64 a r12 r10;
    jcc_lbl a 0x82 l_bend_ok;
    mov_r64_r64 a r12 r10;
    bind_lbl a l_bend_ok;
    z_vpxord a 0 0 0;
    for m = 0 to 15 do z_vmovdqu32_store a ~base:rsp ~disp:(m * 64) 0 done;
    mov_r64_r64 a r13 r11; (* b = b0 *)
    let l_inner = fresh_lbl a and l_inner_done = fresh_lbl a in
    bind_lbl a l_inner;
    cmp_r64_r64 a r13 r12;
    jcc_lbl a 0x83 l_inner_done;
    z_vmovdqu32_load a 12 ~base:r8 ~disp:0; (* zmm12 = b_wsum *)
    vmovdqu_load a 13 ~base:r9 ~disp:0;     (* ymm13 = b_rel *)
    let l_use_vnni = fresh_lbl a and l_block_done = fresh_lbl a in
    test_r32_r32 a r14 r14;
    jcc_lbl a 0x84 l_use_vnni;
    (* Hardware AMX-INT8 path: tilezero + 2x tileloadd + tdpbusd + tilestored *)
    emit_u8 a 0xC4; emit_u8 a 0xE2; emit_u8 a 0x7B; emit_u8 a 0x49; emit_u8 a 0xC0; (* tilezero tmm0 *)
    amx_tileloadd a 1 ~base:rsi ~stride:r15;
    amx_tileloadd a 2 ~base:rcx ~stride:rbx;
    amx_tdpbusd a 0 1 2;
    lea_r64_mem a rax ~base:rsp ~disp:1024;
    amx_tilestored a ~base:rax ~stride:rbx 0;
    for m = 0 to 15 do
      z_vmovdqu32_load a 0 ~base:rsp ~disp:(1024 + m * 64);
      z_vpsubd a 0 0 12;
      vpbroadcastw_mem_256 a 3 ~base:rdx ~disp:(m * 2);
      vpmulhrsw a 2 13 3;
      z_vpmovsxwd a 2 2;
      z_vpmulld a 0 0 2;
      z_vpsrad_imm a 0 0 3;
      z_vmovdqu32_load a 4 ~base:rsp ~disp:(m * 64);
      z_vpaddd a 4 4 0;
      z_vmovdqu32_store a ~base:rsp ~disp:(m * 64) 4
    done;
    jmp_lbl a l_block_done;
    bind_lbl a l_use_vnni;
    (* 8-row register-blocked AVX-512 VNNI: loads each 64B b_amx slice once per 8 rows *)
    for mb = 0 to 1 do
      let m0 = mb * 8 in
      for ri = 0 to 7 do z_vpxord a ri ri ri done;
      for kd = 0 to 7 do
        z_vmovdqu32_load a 8 ~base:rcx ~disp:(kd * 64);
        for ri = 0 to 7 do
          z_vpbroadcastd_mem a 9 ~base:rsi ~disp:((m0 + ri) * 32 + kd * 4);
          z_vpdpbusd a ri 9 8
        done
      done;
      for ri = 0 to 7 do
        let m = m0 + ri in
        z_vpsubd a ri ri 12;
        vpbroadcastw_mem_256 a 10 ~base:rdx ~disp:(m * 2);
        vpmulhrsw a 9 13 10;
        z_vpmovsxwd a 9 9;
        z_vpmulld a ri ri 9;
        z_vpsrad_imm a ri ri 3;
        z_vmovdqu32_load a 10 ~base:rsp ~disp:(m * 64);
        z_vpaddd a 10 10 ri;
        z_vmovdqu32_store a ~base:rsp ~disp:(m * 64) 10
      done
    done;
    bind_lbl a l_block_done;
    add_r64_imm32 a rsi 512;
    add_r64_imm32 a rdx 32;
    add_r64_imm32 a rcx 512;
    add_r64_imm32 a r8 64;
    add_r64_imm32 a r9 32;
    add_r64_imm32 a r13 1;
    jmp_lbl a l_inner;
    bind_lbl a l_inner_done;
    for m = 0 to 15 do
      z_vmovdqu32_load a 0 ~base:rsp ~disp:(m * 64);
      z_vpsrad_xmm a 0 0 15;
      z_vpaddd a (16 + m) (16 + m) 0
    done;
    add_r64_imm32 a r11 16;
    jmp_lbl a l_outer;
    bind_lbl a l_outer_done;
    let l_skip_rel = fresh_lbl a in
    test_r32_r32 a r14 r14;
    jcc_lbl a 0x84 l_skip_rel;
    amx_tilerelease a;
    bind_lbl a l_skip_rel;
    for m = 0 to 15 do
      z_vmovdqu32_store a ~base:rdi ~disp:(m * 64) (16 + m)
    done;
    add_r64_imm32 a rsp 2168;
    pop_r64 a r15;
    pop_r64 a r14;
    pop_r64 a r13;
    pop_r64 a r12;
    pop_r64 a rbx;
    mov_r64_r64 a rsp rbp;
    pop_r64 a rbp;
    ret a;
    finish start_off

  | "ptlf_isa_b32_oracle_dot_i8" ->
    (* int32_t ptlf_isa_b32_oracle_dot_i8(int32_t sign [edi], int32_t keep [esi], b32_t va [ymm0]) *)
    let start_off = cur_off a in
    sub_r64_imm32 a rsp 32;
    xor_r64_r64 a rax rax;
    mov_mem_r64 a ~base:rsp ~disp:0 rax;
    mov_r64_imm64 a rax 0x0101010101010101L;
    mov_mem_r64 a ~base:rsp ~disp:8 rax;
    mov_r64_imm64 a rax 0x0202020202020202L;
    mov_mem_r64 a ~base:rsp ~disp:16 rax;
    mov_r64_imm64 a rax 0x0303030303030303L;
    mov_mem_r64 a ~base:rsp ~disp:24 rax;
    vmovdqu_load a 3 ~base:rsp ~disp:0; (* ymm3 = shuf *)
    add_r64_imm32 a rsp 32;
    mov_r64_imm64 a rax 0x8040201008040201L;
    vmovq_xmm_r64 a 4 rax;
    vpbroadcastq a 4 4; (* ymm4 = bits *)
    mov_r32_imm32 a rax 0x01010101;
    vmovd_xmm_r32 a 5 rax;
    vpbroadcastd a 5 5; (* ymm5 = ones_b *)
    mov_r32_imm32 a rax 0x00010001;
    vmovd_xmm_r32 a 6 rax;
    vpbroadcastd a 6 6; (* ymm6 = ones_w *)
    (* keep mask -> ymm1 *)
    vmovd_xmm_r32 a 1 rsi;
    vpbroadcastd a 1 1;
    vpshufb a 1 1 3;
    vpand a 1 1 4;
    vpcmpeqb a 1 1 4;
    (* sign mask -> ymm2 *)
    vmovd_xmm_r32 a 2 rdi;
    vpbroadcastd a 2 2;
    vpshufb a 2 2 3;
    vpand a 2 2 4;
    vpcmpeqb a 2 2 4;
    (* apply keep & sign to va (ymm0) *)
    vpand a 0 0 1;
    vpor a 2 2 5;
    vpsignb a 0 0 2;
    vpmaddubsw a 0 5 0;
    vpmaddwd a 0 0 6;
    vextracti128 a 1 0 1;
    vpaddd_128 a 0 0 1;
    vpshufd_128 a 1 0 78;
    vpaddd_128 a 0 0 1;
    vpshufd_128 a 1 0 177;
    vpaddd_128 a 0 0 1;
    vmovd_r32_xmm a rax 0;
    ret a;
    finish start_off

  | "ptlf_oracle_phase_a_m7_row" ->
    (* int32_t ptlf_oracle_phase_a_m7_row(const ptlf_oracle_blk_t * row_blks [rdi],
       size_t nb [rsi], const int8_t * act_i8 [rdx], const int16_t * xrel [rcx]) *)
    let start_off = cur_off a in
    let l_loop = fresh_lbl a in
    let l_next = fresh_lbl a in
    let l_done = fresh_lbl a in
    sub_r64_imm32 a rsp 32;
    xor_r64_r64 a rax rax;
    mov_mem_r64 a ~base:rsp ~disp:0 rax;
    mov_r64_imm64 a rax 0x0101010101010101L;
    mov_mem_r64 a ~base:rsp ~disp:8 rax;
    mov_r64_imm64 a rax 0x0202020202020202L;
    mov_mem_r64 a ~base:rsp ~disp:16 rax;
    mov_r64_imm64 a rax 0x0303030303030303L;
    mov_mem_r64 a ~base:rsp ~disp:24 rax;
    vmovdqu_load a 12 ~base:rsp ~disp:0; (* ymm12 = shuf *)
    add_r64_imm32 a rsp 32;
    mov_r64_imm64 a rax 0x8040201008040201L;
    vmovq_xmm_r64 a 13 rax;
    vpbroadcastq a 13 13; (* ymm13 = bits *)
    mov_r32_imm32 a rax 0x01010101;
    vmovd_xmm_r32 a 14 rax;
    vpbroadcastd a 14 14; (* ymm14 = ones_b *)
    mov_r32_imm32 a rax 0x00010001;
    vmovd_xmm_r32 a 15 rax;
    vpbroadcastd a 15 15; (* ymm15 = ones_w *)
    xor_r32_r32 a r8 r8; (* r8d = total *)
    test_r64_r64 a rsi rsi;
    jcc_lbl a 0x84 l_done;
    bind_lbl a l_loop;
    mov_r32_mem a r9 ~base:rdi ~disp:4; (* r9d = keep *)
    test_r32_r32 a r9 r9;
    jcc_lbl a 0x84 l_next;
    movsx_r32_m16 a r10 ~base:rdi ~disp:8; (* r10d = scale_r *)
    movsx_r32_m16 a r11 ~base:rcx ~disp:0; (* r11d = xrel[b] *)
    imul_r32_r32 a r10 r11;
    sar_r32_imm8 a r10 16; (* r10d = sc_blk *)
    test_r32_r32 a r10 r10;
    jcc_lbl a 0x84 l_next;
    (* keep mask -> ymm1 *)
    vmovd_xmm_r32 a 1 r9;
    vpbroadcastd a 1 1;
    vpshufb a 1 1 12;
    vpand a 1 1 13;
    vpcmpeqb a 1 1 13;
    (* sign mask -> ymm2 *)
    mov_r32_mem a rax ~base:rdi ~disp:0;
    vmovd_xmm_r32 a 2 rax;
    vpbroadcastd a 2 2;
    vpshufb a 2 2 12;
    vpand a 2 2 13;
    vpcmpeqb a 2 2 13;
    (* load act_i8 -> ymm0, apply keep & sign, horizontal sum *)
    vmovdqu_load a 0 ~base:rdx ~disp:0;
    vpand a 0 0 1;
    vpor a 2 2 14;
    vpsignb a 0 0 2;
    vpmaddubsw a 0 14 0;
    vpmaddwd a 0 0 15;
    vextracti128 a 1 0 1;
    vpaddd_128 a 0 0 1;
    vpshufd_128 a 1 0 78;
    vpaddd_128 a 0 0 1;
    vpshufd_128 a 1 0 177;
    vpaddd_128 a 0 0 1;
    vmovd_r32_xmm a rax 0; (* rax = bdot *)
    imul_r32_r32 a rax r10;
    sar_r32_imm8 a rax 6;
    add_r32_r32 a r8 rax;
    bind_lbl a l_next;
    add_r64_imm32 a rdi 12;
    add_r64_imm32 a rdx 32;
    add_r64_imm32 a rcx 2;
    sub_r64_imm32 a rsi 1;
    jcc_lbl a 0x85 l_loop;
    bind_lbl a l_done;
    mov_r32_r32 a rax r8;
    ret a;
    finish start_off

  | "ptlf_m9_to_i8_block_simd" ->
    (* void ptlf_m9_to_i8_block_simd(int8_t * dst_i8 [rdi], const int16_t * src_i16 [rsi]) *)
    let start_off = cur_off a in
    mov_r32_imm32 a rax 127;
    vmovd_xmm_r32 a 6 rax; vpbroadcastw a 6 6; (* ymm6 = 127 *)
    mov_r32_imm32 a rax 255;
    vmovd_xmm_r32 a 7 rax; vpbroadcastw a 7 7; (* ymm7 = 255 *)
    mov_r32_imm32 a rax 1;
    vmovd_xmm_r32 a 8 rax; vpbroadcastw a 8 8; (* ymm8 = 1 *)
    (* lo 16 i16 -> ymm0 *)
    vmovdqu_load a 0 ~base:rsi ~disp:0;
    vpabsw a 2 0;
    vpmullw a 2 2 6;
    vpaddw a 2 2 7;
    vpsrlw_imm a 3 2 9;
    vpaddw a 2 2 3;
    vpaddw a 2 2 8;
    vpsrlw_imm a 2 2 9;
    vpsignw a 0 2 0;
    (* hi 16 i16 -> ymm1 *)
    vmovdqu_load a 1 ~base:rsi ~disp:32;
    vpabsw a 2 1;
    vpmullw a 2 2 6;
    vpaddw a 2 2 7;
    vpsrlw_imm a 3 2 9;
    vpaddw a 2 2 3;
    vpaddw a 2 2 8;
    vpsrlw_imm a 2 2 9;
    vpsignw a 1 2 1;
    (* pack 32x i16 -> 32x i8 in-order *)
    vpacksswb a 0 0 1;
    vpermq a 0 0 0xD8;
    vmovdqu_store a ~base:rdi ~disp:0 0;
    ret a;
    finish start_off

  | "ptlf_m9_block_add_simd" ->
    (* void ptlf_m9_block_add_simd(int16_t * dst_q [rdi], uint16_t * dst_sc [rsi],
       const int16_t * ax [rdx], uint16_t asc [ecx], const int16_t * bx [r8], uint16_t bsc [r9d]) *)
    let start_off = cur_off a in
    push_r64 a rbp;
    mov_r64_r64 a rbp rsp;
    push_r64 a rbx;
    push_r64 a r12;
    push_r64 a r13;
    push_r64 a r14;
    push_r64 a r15;
    sub_r64_imm32 a rsp 152; (* 5 pushes(40)+rbp(8)+ret(8)+152=208 (16B aligned) *)
    (* Save args: r12=dst_q, r13=dst_sc, r14=ax, r15=bx, [rsp+128]=asc, [rsp+132]=bsc *)
    mov_r64_r64 a r12 rdi;
    mov_r64_r64 a r13 rsi;
    mov_r64_r64 a r14 rdx;
    mov_r64_r64 a r15 r8;
    mov_mem_r32 a ~base:rsp ~disp:128 rcx;
    mov_mem_r32 a ~base:rsp ~disp:132 r9;
    let l_ret = fresh_lbl a in
    let l_check_a = fresh_lbl a in
    let l_check_b = fresh_lbl a in
    let l_both = fresh_lbl a in
    mov_r32_r32 a rax rcx; and_r32_imm32 a rax 0x7fff; (* ra *)
    mov_r32_r32 a rbx r9;  and_r32_imm32 a rbx 0x7fff; (* rb *)
    mov_r32_r32 a rdx rax; or_r32_r32 a rdx rbx;
    test_r32_r32 a rdx rdx;
    jcc_lbl a 0x85 l_check_a;
    (* Both zero *)
    vpxor a 0 0 0;
    vmovdqu_store a ~base:r12 ~disp:0 0;
    vmovdqu_store a ~base:r12 ~disp:32 0;
    xor_r32_r32 a rax rax;
    mov_mem_r16 a ~base:r13 ~disp:0 rax;
    jmp_lbl a l_ret;
    bind_lbl a l_check_a;
    test_r32_r32 a rax rax;
    jcc_lbl a 0x85 l_check_b;
    (* ra == 0: copy/negate bx, dst_sc = rb *)
    vmovdqu_load a 0 ~base:r15 ~disp:0;
    vmovdqu_load a 1 ~base:r15 ~disp:32;
    mov_r32_mem a rdx ~base:rsp ~disp:132;
    test_r32_imm32 a rdx 0x8000;
    let l_stb = fresh_lbl a in
    jcc_lbl a 0x84 l_stb;
    vpxor a 2 2 2;
    vpsubw a 0 2 0;
    vpsubw a 1 2 1;
    bind_lbl a l_stb;
    vmovdqu_store a ~base:r12 ~disp:0 0;
    vmovdqu_store a ~base:r12 ~disp:32 1;
    mov_mem_r16 a ~base:r13 ~disp:0 rbx;
    jmp_lbl a l_ret;
    bind_lbl a l_check_b;
    test_r32_r32 a rbx rbx;
    jcc_lbl a 0x85 l_both;
    (* rb == 0: copy/negate ax, dst_sc = ra *)
    vmovdqu_load a 0 ~base:r14 ~disp:0;
    vmovdqu_load a 1 ~base:r14 ~disp:32;
    mov_r32_mem a rdx ~base:rsp ~disp:128;
    test_r32_imm32 a rdx 0x8000;
    let l_sta = fresh_lbl a in
    jcc_lbl a 0x84 l_sta;
    vpxor a 2 2 2;
    vpsubw a 0 2 0;
    vpsubw a 1 2 1;
    bind_lbl a l_sta;
    vmovdqu_store a ~base:r12 ~disp:0 0;
    vmovdqu_store a ~base:r12 ~disp:32 1;
    mov_mem_r16 a ~base:r13 ~disp:0 rax;
    jmp_lbl a l_ret;
    bind_lbl a l_both;
    (* Both nonzero: compute q_hi_u, wa, wb *)
    mov_mem_r32 a ~base:rsp ~disp:136 rax; (* ra *)
    mov_mem_r32 a ~base:rsp ~disp:140 rbx; (* rb *)
    shr_r32_imm8 a rax 8; (* qa_u *)
    shr_r32_imm8 a rbx 8; (* qb_u *)
    mov_r32_r32 a rdx rax;
    cmp_r32_r32 a rbx rdx;
    cmovcc_r32 a 0x4F rdx rbx; (* cmovg: rdx = q_hi_u *)
    mov_mem_r32 a ~base:rsp ~disp:144 rdx; (* q_hi_u *)
    (* wa = ptlf_scale_down_binexp_s32(ptlf_mant_poly3_s32(ra & 255), q_hi_u - qa_u) *)
    mov_r32_mem a rdi ~base:rsp ~disp:136;
    and_r32_imm32 a rdi 255;
    call_sym a "ptlf_mant_poly3_s32";
    mov_r32_r32 a rdi rax;
    mov_r32_mem a rsi ~base:rsp ~disp:144;
    mov_r32_mem a rdx ~base:rsp ~disp:136;
    shr_r32_imm8 a rdx 8;
    sub_r32_r32 a rsi rdx;
    call_sym a "ptlf_scale_down_binexp_s32";
    mov_r32_mem a rdx ~base:rsp ~disp:128;
    test_r32_imm32 a rdx 0x8000;
    let l_wa_pos = fresh_lbl a in
    jcc_lbl a 0x84 l_wa_pos;
    neg_r32 a rax;
    bind_lbl a l_wa_pos;
    mov_r32_r32 a rbx rax; (* rbx = wa *)
    (* wb = ptlf_scale_down_binexp_s32(ptlf_mant_poly3_s32(rb & 255), q_hi_u - qb_u) *)
    mov_r32_mem a rdi ~base:rsp ~disp:140;
    and_r32_imm32 a rdi 255;
    call_sym a "ptlf_mant_poly3_s32";
    mov_r32_r32 a rdi rax;
    mov_r32_mem a rsi ~base:rsp ~disp:144;
    mov_r32_mem a rdx ~base:rsp ~disp:140;
    shr_r32_imm8 a rdx 8;
    sub_r32_r32 a rsi rdx;
    call_sym a "ptlf_scale_down_binexp_s32";
    mov_r32_mem a rdx ~base:rsp ~disp:132;
    test_r32_imm32 a rdx 0x8000;
    let l_wb_pos = fresh_lbl a in
    jcc_lbl a 0x84 l_wb_pos;
    neg_r32 a rax;
    bind_lbl a l_wb_pos;
    (* Compute 32x i32 vs[0..3] = ax*wa + bx*wb in ymm0..3 and max_abs in rax *)
    vmovd_xmm_r32 a 8 rbx; vpbroadcastd a 8 8; (* ymm8 = wa *)
    vmovd_xmm_r32 a 9 rax; vpbroadcastd a 9 9; (* ymm9 = wb *)
    for k = 0 to 3 do
      vmovdqu_load_128 a 10 ~base:r14 ~disp:(k * 16);
      vpmovsxwd a 10 10;
      vpmulld a 10 10 8;
      vmovdqu_load_128 a 11 ~base:r15 ~disp:(k * 16);
      vpmovsxwd a 11 11;
      vpmulld a 11 11 9;
      vpaddd a k 10 11;
      vmovdqu_store a ~base:rsp ~disp:(k * 32) k
    done;
    vpabsd a 4 0; vpabsd a 5 1; vpmaxsd a 4 4 5;
    vpabsd a 5 2; vpmaxsd a 4 4 5;
    vpabsd a 5 3; vpmaxsd a 4 4 5;
    vextracti128 a 5 4 1;
    vpmaxsd_128 a 4 4 5;
    vpshufd_128 a 5 4 78;
    vpmaxsd_128 a 4 4 5;
    vpshufd_128 a 5 4 177;
    vpmaxsd_128 a 4 4 5;
    vmovd_r32_xmm a rax 4; (* rax = max_s *)
    test_r32_r32 a rax rax;
    let l_nz = fresh_lbl a in
    jcc_lbl a 0x85 l_nz;
    vpxor a 0 0 0;
    vmovdqu_store a ~base:r12 ~disp:0 0;
    vmovdqu_store a ~base:r12 ~disp:32 0;
    xor_r32_r32 a rax rax;
    mov_mem_r16 a ~base:r13 ~disp:0 rax;
    jmp_lbl a l_ret;
    bind_lbl a l_nz;
    mov_r32_r32 a rbx rax; (* rbx = max_s *)
    (* s_enc = ((max_s << 8) + 255) / 511u *)
    shl_r32_imm8 a rax 8;
    add_r32_imm32 a rax 255;
    xor_r32_r32 a rdx rdx;
    mov_r32_imm32 a rcx 511;
    emit_u8 a 0xF7; modrm a ~md:3 ~reg:6 ~rm:rcx; (* div rcx *)
    shl_r32_imm8 a rax 3;
    mov_r32_r32 a rdx rax;
    xor_r32_r32 a rdi rdi;
    mov_r32_mem a rsi ~base:rsp ~disp:144;
    sub_r32_imm32 a rsi 64; (* q_hi *)
    call_sym a "p16_encode_mant";
    mov_mem_r16 a ~base:r13 ~disp:0 rax;
    (* sh loop while m_sh > 120256 *)
    xor_r32_r32 a r14 r14; (* r14d = sh *)
    let l_sh = fresh_lbl a and l_sh_done = fresh_lbl a in
    bind_lbl a l_sh;
    cmp_r32_imm32 a rbx 120256;
    jcc_lbl a 0x8E l_sh_done; (* jle *)
    sar_r32_imm8 a rbx 1;
    add_r32_imm32 a r14 1;
    jmp_lbl a l_sh;
    bind_lbl a l_sh_done;
    mov_r32_imm32 a rdi 9;
    mov_r32_r32 a rsi rbx;
    call_sym a "ptlf_ext_m_quant_lin_rec";
    (* Vectorized quant32_signed(vs[0..3], 511, rec_v[eax], sh[r14d]) + pack_i32_to_i16 *)
    vmovd_xmm_r32 a 8 rax; vpbroadcastd a 8 8; (* ymm8 = rec_v *)
    mov_r32_imm32 a rax 511;
    vmovd_xmm_r32 a 9 rax; vpbroadcastd a 9 9; (* ymm9 = 511 *)
    mov_r32_imm32 a rax 131072;
    vmovd_xmm_r32 a 10 rax; vpbroadcastd a 10 10; (* ymm10 = 131072 *)
    vmovd_xmm_r32 a 11 r14; (* xmm11 = sh *)
    for k = 0 to 3 do
      vmovdqu_load a k ~base:rsp ~disp:(k * 32);
      vpsrad_xmm a k k 11;
      vpabsd a 5 k;
      vpmulld a 5 5 8;
      vpaddd a 5 5 10;
      vpsrad_imm a 5 5 18;
      vpminsd a 5 5 9;
      vpsignd a k 5 k
    done;
    vpackssdw a 0 0 1; vpermq a 0 0 0xD8;
    vpackssdw a 2 2 3; vpermq a 2 2 0xD8;
    vmovdqu_store a ~base:r12 ~disp:0 0;
    vmovdqu_store a ~base:r12 ~disp:32 2;
    bind_lbl a l_ret;
    add_r64_imm32 a rsp 152;
    pop_r64 a r15;
    pop_r64 a r14;
    pop_r64 a r13;
    pop_r64 a r12;
    pop_r64 a rbx;
    mov_r64_r64 a rsp rbp;
    pop_r64 a rbp;
    ret a;
    finish start_off

  | "ptlf_rot32_to_m9_act_simd" ->
    (* void ptlf_rot32_to_m9_act_simd(uint32_t * dst_u32 [rdi], int16_t * dst_i16 [rsi],
       uint16_t * out_sc [rdx], const uint16_t * src [rcx], size_t len [r8]) *)
    let start_off = cur_off a in
    push_r64 a rbp;
    mov_r64_r64 a rbp rsp;
    push_r64 a rbx;
    push_r64 a r12;
    push_r64 a r13;
    push_r64 a r14;
    push_r64 a r15;
    sub_r64_imm32 a rsp 216; (* 5 pushes(40)+rbp(8)+ret(8)+216=272 (16B aligned) *)
    (* [rsp+0..63]=tmp[32], [rsp+64..191]=fx[32], [rsp+192]=q_max_u, [rsp+196]=max_abs, [rsp+200]=src *)
    mov_r64_r64 a r12 rdi; (* dst_u32 *)
    mov_r64_r64 a r13 rsi; (* dst_i16 *)
    mov_r64_r64 a r14 rdx; (* out_sc *)
    mov_r64_r64 a r15 r8;  (* len *)
    mov_mem_r64 a ~base:rsp ~disp:200 rcx;
    let l_zero = fresh_lbl a in
    let l_ret = fresh_lbl a in
    let l_len_lt32 = fresh_lbl a in
    let l_after_mirror = fresh_lbl a in
    test_r64_r64 a r15 r15;
    jcc_lbl a 0x84 l_zero;
    cmp_r64_imm32 a r15 32;
    jcc_lbl a 0x85 l_len_lt32;
    (* Fast AVX2 mirror_sign32_p16 for len == 32: XOR 0x8000 where mask bit=1 and (c & 0x7FFF) != 0 *)
    (* mask = 2272753800 = 0x87777888: lo16 = 0x7888, hi16 = 0x8777 *)
    vmovdqu_load a 0 ~base:rcx ~disp:0;
    vmovdqu_load a 1 ~base:rcx ~disp:32;
    mov_r32_imm32 a rax 0x7fff7fff;
    vmovd_xmm_r32 a 4 rax; vpbroadcastd a 4 4; (* ymm4 = 0x7FFF *)
    vpxor a 5 5 5;
    let mk_word_mask m16 disp =
      let w0 = ref 0L and w1 = ref 0L and w2 = ref 0L and w3 = ref 0L in
      for i = 0 to 15 do
        if (m16 lsr i) land 1 <> 0 then begin
          let v = Int64.shift_left 0x8000L ((i land 3) * 16) in
          match i lsr 2 with
          | 0 -> w0 := Int64.logor !w0 v
          | 1 -> w1 := Int64.logor !w1 v
          | 2 -> w2 := Int64.logor !w2 v
          | _ -> w3 := Int64.logor !w3 v
        end
      done;
      mov_r64_imm64 a rax !w0; mov_mem_r64 a ~base:rsp ~disp:(disp + 0) rax;
      mov_r64_imm64 a rax !w1; mov_mem_r64 a ~base:rsp ~disp:(disp + 8) rax;
      mov_r64_imm64 a rax !w2; mov_mem_r64 a ~base:rsp ~disp:(disp + 16) rax;
      mov_r64_imm64 a rax !w3; mov_mem_r64 a ~base:rsp ~disp:(disp + 24) rax
    in
    mk_word_mask 0x7888 64;
    mk_word_mask 0x8777 96;
    vmovdqu_load a 2 ~base:rsp ~disp:64;
    vmovdqu_load a 3 ~base:rsp ~disp:96;
    (* mask out zeros: nz = ~((v & 0x7FFF) == 0) *)
    vpand a 6 0 4; vpcmpeqw a 6 6 5; vpandn a 2 6 2; vpxor a 0 0 2;
    vpand a 6 1 4; vpcmpeqw a 6 6 5; vpandn a 3 6 3; vpxor a 1 1 3;
    vmovdqu_store a ~base:rsp ~disp:0 0;
    vmovdqu_store a ~base:rsp ~disp:32 1;
    jmp_lbl a l_after_mirror;
    bind_lbl a l_len_lt32;
    mov_r64_r64 a rdi r12;
    mov_r64_r64 a rsi r13;
    mov_r64_r64 a rdx r14;
    mov_r64_mem a rcx ~base:rsp ~disp:200;
    mov_r64_r64 a r8  r15;
    call_sym a "ptlf_rot32_to_m9_act_tail";
    jmp_lbl a l_ret;
    bind_lbl a l_after_mirror;
    (* r_max = ptlf_p16_max_r_vec_simd(tmp, 32) *)
    mov_r64_r64 a rdi rsp;
    mov_r64_imm64 a rsi 32L;
    call_sym a "ptlf_p16_max_r_vec_simd";
    test_r32_r32 a rax rax;
    jcc_lbl a 0x84 l_zero;
    shr_r32_imm8 a rax 8;
    mov_mem_r32 a ~base:rsp ~disp:192 rax; (* q_max_u *)
    (* decode_rot_fx_vec_simd(fx[rsp+64], tmp[rsp+0], 32, q_max_u) *)
    lea_r64_mem a rdi ~base:rsp ~disp:64;
    mov_r64_r64 a rsi rsp;
    mov_r64_imm64 a rdx 32L;
    mov_r32_r32 a rcx rax;
    call_sym a "ptlf_decode_rot_fx_vec_simd";
    (* 5-stage 4-YMM FWHT32 in ymm0..ymm3 *)
    for k = 0 to 3 do vmovdqu_load a k ~base:rsp ~disp:(64 + k * 32) done;
    (* Stage 1 (stride 1) *)
    for k = 0 to 3 do
      vpshufd a 4 k 0xB1;
      vpaddd a 5 k 4;
      vpsubd a 6 4 k;
      vpblendd a k 5 6 0xAA
    done;
    (* Stage 2 (stride 2) *)
    for k = 0 to 3 do
      vpshufd a 4 k 0x4E;
      vpaddd a 5 k 4;
      vpsubd a 6 4 k;
      vpblendd a k 5 6 0xCC
    done;
    (* Stage 3 (stride 4) *)
    for k = 0 to 3 do
      vperm2i128 a 4 k k 0x01;
      vpaddd a 5 k 4;
      vpsubd a 6 4 k;
      vpblendd a k 5 6 0xF0
    done;
    (* Stage 4 (stride 8) *)
    vpaddd a 4 0 1; vpsubd a 1 0 1; vpor a 0 4 4;
    vpaddd a 4 2 3; vpsubd a 3 2 3; vpor a 2 4 4;
    (* Stage 5 (stride 16) *)
    vpaddd a 4 0 2; vpsubd a 2 0 2; vpor a 0 4 4;
    vpaddd a 4 1 3; vpsubd a 3 1 3; vpor a 1 4 4;
    for k = 0 to 3 do vmovdqu_store a ~base:rsp ~disp:(64 + k * 32) k done;
    (* max_abs across ymm0..3 *)
    vpabsd a 4 0; vpabsd a 5 1; vpmaxsd a 4 4 5;
    vpabsd a 5 2; vpmaxsd a 4 4 5;
    vpabsd a 5 3; vpmaxsd a 4 4 5;
    vextracti128 a 5 4 1;
    vpmaxsd_128 a 4 4 5;
    vpshufd_128 a 5 4 78;
    vpmaxsd_128 a 4 4 5;
    vpshufd_128 a 5 4 177;
    vpmaxsd_128 a 4 4 5;
    vmovd_r32_xmm a rax 4; (* max_abs *)
    test_r32_r32 a rax rax;
    jcc_lbl a 0x84 l_zero;
    mov_mem_r32 a ~base:rsp ~disp:196 rax; (* max_abs *)
    (* sc = p16_encode_mant(0, q_max - 3, max_abs << 11) *)
    mov_r32_r32 a rdx rax;
    shl_r32_imm8 a rdx 11;
    mov_r32_mem a rsi ~base:rsp ~disp:192;
    sub_r32_imm32 a rsi 67; (* q_max - 3 = q_max_u - 67 *)
    xor_r32_r32 a rdi rdi;
    call_sym a "p16_encode_mant";
    mov_r32_r32 a rbx rax; (* rbx = sc *)
    cmp_r64_imm32 a r15 32;
    let l_sc_store = fresh_lbl a in
    jcc_lbl a 0x83 l_sc_store; (* jae *)
    mov_r32_r32 a rdi r15;
    call_sym a "p16_of_pos_int";
    mov_r32_r32 a r15 rax; (* reuse r15d as p16(len) *)
    mov_r32_imm32 a rdi 32;
    call_sym a "p16_of_pos_int";
    mov_r32_r32 a rdi r15;
    mov_r32_r32 a rsi rax;
    call_sym a "p16_div";
    mov_r32_r32 a rdi rax;
    call_sym a "p16_sqrt";
    mov_r32_r32 a rdi rbx;
    mov_r32_r32 a rsi rax;
    call_sym a "p16_mul";
    mov_r32_r32 a rbx rax;
    bind_lbl a l_sc_store;
    mov_mem_r16 a ~base:r14 ~disp:0 rbx;
    (* rec_v = ptlf_ext_m_quant_lin_rec(9, max_abs) *)
    mov_r32_imm32 a rdi 9;
    mov_r32_mem a rsi ~base:rsp ~disp:196;
    call_sym a "ptlf_ext_m_quant_lin_rec";
    (* Vectorized quant32_signed(fx[0..3], 511, rec_v, 0) *)
    vmovd_xmm_r32 a 8 rax; vpbroadcastd a 8 8;
    mov_r32_imm32 a rax 511;
    vmovd_xmm_r32 a 9 rax; vpbroadcastd a 9 9;
    mov_r32_imm32 a rax 131072;
    vmovd_xmm_r32 a 10 rax; vpbroadcastd a 10 10;
    for k = 0 to 3 do
      vmovdqu_load a k ~base:rsp ~disp:(64 + k * 32);
      vpabsd a 5 k;
      vpmulld a 5 5 8;
      vpaddd a 5 5 10;
      vpsrad_imm a 5 5 18;
      vpminsd a 5 5 9;
      vpsignd a k 5 k
    done;
    test_r64_r64 a r13 r13;
    let l_chk_u32 = fresh_lbl a in
    jcc_lbl a 0x84 l_chk_u32;
    vpackssdw a 4 0 1; vpermq a 4 4 0xD8;
    vpackssdw a 5 2 3; vpermq a 5 5 0xD8;
    vmovdqu_store a ~base:r13 ~disp:0 4;
    vmovdqu_store a ~base:r13 ~disp:32 5;
    bind_lbl a l_chk_u32;
    test_r64_r64 a r12 r12;
    jcc_lbl a 0x84 l_ret;
    for k = 0 to 3 do vmovdqu_store a ~base:rsp ~disp:(64 + k * 32) k done;
    mov_r64_r64 a rdi r12;
    lea_r64_mem a rsi ~base:rsp ~disp:64;
    mov_r32_imm32 a rdx 9;
    call_sym a "ptlf_pack_poly_blk_u32";
    jmp_lbl a l_ret;
    bind_lbl a l_zero;
    test_r64_r64 a r13 r13;
    let l_z_u32 = fresh_lbl a in
    jcc_lbl a 0x84 l_z_u32;
    vpxor a 0 0 0;
    vmovdqu_store a ~base:r13 ~disp:0 0;
    vmovdqu_store a ~base:r13 ~disp:32 0;
    bind_lbl a l_z_u32;
    test_r64_r64 a r12 r12;
    let l_z_sc = fresh_lbl a in
    jcc_lbl a 0x84 l_z_sc;
    vpxor a 0 0 0;
    for k = 0 to 3 do vmovdqu_store a ~base:rsp ~disp:(64 + k * 32) 0 done;
    mov_r64_r64 a rdi r12;
    lea_r64_mem a rsi ~base:rsp ~disp:64;
    mov_r32_imm32 a rdx 9;
    call_sym a "ptlf_pack_poly_blk_u32";
    bind_lbl a l_z_sc;
    xor_r32_r32 a rax rax;
    mov_mem_r16 a ~base:r14 ~disp:0 rax;
    bind_lbl a l_ret;
    add_r64_imm32 a rsp 216;
    pop_r64 a r15;
    pop_r64 a r14;
    pop_r64 a r13;
    pop_r64 a r12;
    pop_r64 a rbx;
    mov_r64_r64 a rsp rbp;
    pop_r64 a rbp;
    ret a;
    finish start_off

  | "ptlf_q8_row1_i16_simd" ->
    (* int32_t ptlf_q8_row1_i16_simd(const int16_t * wi16 [rdi], const int16_t * wrel [rsi],
       size_t blk_stride [rdx], const int16_t * xi16 [rcx], const int16_t * xrel [r8],
       size_t nb [r9], int sh_chunk [[rsp+8]]) *)
    let start_off = cur_off a in
    let l_outer = fresh_lbl a and l_ge2 = fresh_lbl a and l_inner = fresh_lbl a and l_epi = fresh_lbl a in
    vpxor a 0 0 0; (* ymm0 = tot *)
    mov_r32_mem a rax ~base:rsp ~disp:8; (* eax = sh_chunk *)
    xor_r32_r32 a r10 r10;
    test_r32_r32 a rax rax;
    cmovcc_r32 a 0x48 rax r10; (* clamp <0 to 0 *)
    vmovd_xmm_r32 a 7 rax; (* xmm7 = sh_chunk *)
    (* w_step_bytes = blk_stride * 64 (r10), wrel_step_bytes = blk_stride * 2 (r11) *)
    mov_r64_r64 a r10 rdx; shl_r64_imm8 a r10 6;
    mov_r64_r64 a r11 rdx; shl_r64_imm8 a r11 1;
    bind_lbl a l_outer;
    cmp_r64_imm32 a r9 0;
    jcc_lbl a 0x84 l_epi;
    mov_r64_imm64 a rdx 2L;
    cmp_r64_r64 a r9 rdx;
    jcc_lbl a 0x83 l_ge2;
    mov_r64_r64 a rdx r9;
    bind_lbl a l_ge2;
    sub_r64_r64 a r9 rdx;
    vpxor a 1 1 1; (* ymm1 = c *)
    bind_lbl a l_inner;
    (* sc = mulhrs_s16(wrel[0], xrel[0]) via vpmulhrsw_128 *)
    movzx_r32_m16 a rax ~base:rsi ~disp:0; vmovd_xmm_r32 a 2 rax;
    movzx_r32_m16 a rax ~base:r8  ~disp:0; vmovd_xmm_r32 a 3 rax;
    vpmulhrsw_128 a 2 2 3;
    vpmovsxwd_128 a 2 2;
    vpbroadcastd a 2 2; (* ymm2 = sc *)
    vmovdqu_load a 3 ~base:rcx ~disp:0;
    vmovdqu_load a 4 ~base:rcx ~disp:32;
    vmovdqu_load a 5 ~base:rdi ~disp:0;
    vmovdqu_load a 6 ~base:rdi ~disp:32;
    vpmaddwd a 3 3 5;
    vpmaddwd a 4 4 6;
    vpaddd a 3 3 4;
    vpsrad_imm a 3 3 1;
    vpmulld a 3 3 2;
    vpaddd a 1 1 3;
    add_r64_r64 a rdi r10;
    add_r64_r64 a rsi r11;
    add_r64_imm32 a rcx 64;
    add_r64_imm32 a r8 2;
    sub_r64_imm32 a rdx 1;
    jcc_lbl a 0x85 l_inner;
    vpsrad_xmm a 1 1 7;
    vpaddd a 0 0 1;
    jmp_lbl a l_outer;
    bind_lbl a l_epi;
    vpsrad_imm a 0 0 3;
    vextracti128 a 1 0 1;
    vpaddd_128 a 0 0 1;
    vpshufd_128 a 1 0 78;
    vpaddd_128 a 0 0 1;
    vpshufd_128 a 1 0 177;
    vpaddd_128 a 0 0 1;
    vmovd_r32_xmm a rax 0;
    ret a;
    finish start_off

  | "ptlf_m9_wsum_v_i16_chunk_simd" ->
    (* void ptlf_m9_wsum_v_i16_chunk_simd(int32_t va_tot[32] [rdi], const int16_t * const * v_ptrs [rsi],
       const int16_t * pv_rel [rdx], size_t n_ctx [rcx], int sh_v [r8d]) *)
    let start_off = cur_off a in
    let l_outer = fresh_lbl a and l_ge16 = fresh_lbl a and l_inner = fresh_lbl a
    and l_skip = fresh_lbl a and l_epi = fresh_lbl a in
    for k = 0 to 3 do vmovdqu_load a k ~base:rdi ~disp:(k * 32) done; (* ymm0..3 = tot *)
    xor_r32_r32 a rax rax;
    test_r32_r32 a r8 r8;
    cmovcc_r32 a 0x48 r8 rax;
    vmovd_xmm_r32 a 15 r8; (* xmm15 = sh_v *)
    bind_lbl a l_outer;
    cmp_r64_imm32 a rcx 0;
    jcc_lbl a 0x84 l_epi;
    mov_r64_imm64 a r9 16L;
    cmp_r64_r64 a rcx r9;
    jcc_lbl a 0x83 l_ge16;
    mov_r64_r64 a r9 rcx;
    bind_lbl a l_ge16;
    sub_r64_r64 a rcx r9;
    vpxor a 4 4 4; vpxor a 5 5 5; vpxor a 6 6 6; vpxor a 7 7 7; (* ymm4..7 = acc *)
    bind_lbl a l_inner;
    movsx_r32_m16 a rax ~base:rdx ~disp:0; (* eax = pr *)
    test_r32_r32 a rax rax;
    jcc_lbl a 0x84 l_skip;
    mov_r64_mem a r10 ~base:rsi ~disp:0; (* r10 = vp *)
    test_r64_r64 a r10 r10;
    jcc_lbl a 0x84 l_skip;
    vmovd_xmm_r32 a 8 rax;
    vpbroadcastd a 8 8; (* ymm8 = pr *)
    for k = 0 to 3 do
      vmovdqu_load_128 a 9 ~base:r10 ~disp:(k * 16);
      vpmovsxwd a 9 9;
      vpmulld a 9 9 8;
      vpaddd a (4 + k) (4 + k) 9
    done;
    bind_lbl a l_skip;
    add_r64_imm32 a rsi 8;
    add_r64_imm32 a rdx 2;
    sub_r64_imm32 a r9 1;
    jcc_lbl a 0x85 l_inner;
    for k = 0 to 3 do
      vpsrad_xmm a (4 + k) (4 + k) 15;
      vpaddd a k k (4 + k)
    done;
    jmp_lbl a l_outer;
    bind_lbl a l_epi;
    for k = 0 to 3 do vmovdqu_store a ~base:rdi ~disp:(k * 32) k done;
    ret a;
    finish start_off

  | _ -> None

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
