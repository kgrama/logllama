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

let vmovd_xmm_r32 a xmm r32 =
  vex3 a ~r:(xmm lsr 3) ~x:0 ~b:(r32 lsr 3) ~mmmmm:1 ~w:0 ~vvvv:0 ~l:0 ~pp:1;
  emit_u8 a 0x6E;
  modrm a ~md:3 ~reg:xmm ~rm:r32

let vpbroadcastw a dst src = vex_rrr a ~mmmmm:2 ~pp:1 ~w:0 ~l:1 ~op:0x79 ~dst ~src1:0 ~src2:src
let vpbroadcastd a dst src = vex_rrr a ~mmmmm:2 ~pp:1 ~w:0 ~l:1 ~op:0x58 ~dst ~src1:0 ~src2:src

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
let z_vpmovm2w   a d k     = evex512_rrr a ~mm:2 ~pp:2 ~w:0 ~op:0x28 ~dst:d ~src1:0 ~src2:k ()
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
     )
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
     def_fn "ptlf_mc_amx_gemm_16x16" (fun () ->
       (* rdi=C_ptr, rsi=C_stride, rdx=A_ptr, rcx=A_stride, r8=B_ptr, r9=B_stride *)
       amx_tileloadd a 0 ~base:rdi ~stride:rsi;
       amx_tileloadd a 1 ~base:rdx ~stride:rcx;
       amx_tileloadd a 2 ~base:r8  ~stride:r9;
       amx_tdpbusd a 0 1 2;
       amx_tilestored a ~base:rdi ~stride:rsi 0;
       ret a
     ))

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
        let need = List.length args * vec_bytes in
        if need > !max_out_stack then max_out_stack := need
      | _ -> ()
    ) blk.b_instrs
  ) fn.fn_blocks;

  let frame_size = ((!cur_sp + !max_out_stack + 15) land (lnot 15)) in

  (* Prologue *)
  push_r64 a rbp;
  mov_r64_r64 a rbp rsp;
  if frame_size > 0 then sub_r64_imm32 a rsp frame_size;

  (* Save incoming ABI parameters into their vreg stack slots *)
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
        mov_mem_r32 a ~base:rbp ~disp arg_gprs.(!gpr_idx);
        incr gpr_idx
      end else begin
        mov_r32_mem a rax ~base:rbp ~disp:!stack_arg_off;
        mov_mem_r32 a ~base:rbp ~disp rax;
        stack_arg_off := !stack_arg_off + 8
      end
    | TI64 | TPtr ->
      if !gpr_idx < 6 then begin
        mov_mem_r64 a ~base:rbp ~disp arg_gprs.(!gpr_idx);
        incr gpr_idx
      end else begin
        mov_r64_mem a rax ~base:rbp ~disp:!stack_arg_off;
        mov_mem_r64 a ~base:rbp ~disp rax;
        stack_arg_off := !stack_arg_off + 8
      end
    | TVoid -> ()
    | TB256 ->
      if !xmm_idx < 8 then begin
        vmovdqu_store a ~base:rbp ~disp !xmm_idx;
        incr xmm_idx
      end else begin
        vmovdqu_load a 0 ~base:rbp ~disp:!stack_arg_off;
        vmovdqu_store a ~base:rbp ~disp 0;
        stack_arg_off := !stack_arg_off + 32
      end
    | TV16 | TV32 ->
      if !xmm_idx < 8 then begin
        vec_store ~base:rbp ~disp !xmm_idx;
        incr xmm_idx
      end else begin
        vec_load 0 ~base:rbp ~disp:!stack_arg_off;
        vec_store ~base:rbp ~disp 0;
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

  let slot v = Hashtbl.find slots v in
  let vty v = Hashtbl.find fn.fn_vregs v in

  let load_i32 reg v = mov_r32_mem a reg ~base:rbp ~disp:(slot v) in
  let store_i32 v reg = mov_mem_r32 a ~base:rbp ~disp:(slot v) reg in
  let load_v reg v = vec_load reg ~base:rbp ~disp:(slot v) in
  let store_v v reg = vec_store ~base:rbp ~disp:(slot v) reg in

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
      mov_mem_r64 a ~base:rbp ~disp:(slot dst) rax
    | ILeaSym (dst, sym) ->
      lea_r64_sym a rax (".L_" ^ sym);
      mov_mem_r64 a ~base:rbp ~disp:(slot dst) rax
    | IAlloca (dst, _) ->
      lea_r64_mem a rax ~base:rbp ~disp:(Hashtbl.find alloca_slots dst);
      mov_mem_r64 a ~base:rbp ~disp:(slot dst) rax
    | IMov (dst, src) ->
      let t = vty dst in
      (match t with
       | TVoid -> ()
       | TI32 -> load_i32 rax src; store_i32 dst rax
       | TI64 | TPtr -> mov_r64_mem a rax ~base:rbp ~disp:(slot src); mov_mem_r64 a ~base:rbp ~disp:(slot dst) rax
       | TV16 | TV32 -> load_v 0 src; store_v dst 0
       | TB256 -> vmovdqu_load a 0 ~base:rbp ~disp:(slot src); vmovdqu_store a ~base:rbp ~disp:(slot dst) 0
       | TStruct _ ->
         copy_mem ~dst_base:rbp ~dst_disp:(slot dst) ~src_base:rbp ~src_disp:(slot src) (ty_size structs t))
    | II32ToI64S (dst, src) ->
      load_i32 rax src; movsxd_r64_r32 a rax rax;
      mov_mem_r64 a ~base:rbp ~disp:(slot dst) rax
    | II32ToI64Z (dst, src) ->
      load_i32 rax src; (* 32-bit mov zero-extends into 64-bit rax *)
      mov_mem_r64 a ~base:rbp ~disp:(slot dst) rax
    | II64ToI32 (dst, src) ->
      mov_r32_mem a rax ~base:rbp ~disp:(slot src);
      store_i32 dst rax
    | IBinop64 (dst, op, va, vb) ->
      mov_r64_mem a rdi ~base:rbp ~disp:(slot va);
      mov_r64_mem a rsi ~base:rbp ~disp:(slot vb);
      (match op with
       | B64Add -> mov_r64_r64 a rax rdi; add_r64_r64 a rax rsi; mov_mem_r64 a ~base:rbp ~disp:(slot dst) rax
       | B64Sub -> mov_r64_r64 a rax rdi; sub_r64_r64 a rax rsi; mov_mem_r64 a ~base:rbp ~disp:(slot dst) rax
       | B64Mul -> mov_r64_r64 a rax rdi; imul_r64_r64 a rax rsi; mov_mem_r64 a ~base:rbp ~disp:(slot dst) rax
       | B64And -> mov_r64_r64 a rax rdi; and_r64_r64 a rax rsi; mov_mem_r64 a ~base:rbp ~disp:(slot dst) rax
       | B64Or  -> mov_r64_r64 a rax rdi; or_r64_r64 a rax rsi; mov_mem_r64 a ~base:rbp ~disp:(slot dst) rax
       | B64Xor -> mov_r64_r64 a rax rdi; xor_r64_r64 a rax rsi; mov_mem_r64 a ~base:rbp ~disp:(slot dst) rax
       | B64Shl -> mov_r64_r64 a rax rdi; mov_r64_r64 a rcx rsi; shl_r64_cl a rax; mov_mem_r64 a ~base:rbp ~disp:(slot dst) rax
       | B64Shr -> mov_r64_r64 a rax rdi; mov_r64_r64 a rcx rsi; shr_r64_cl a rax; mov_mem_r64 a ~base:rbp ~disp:(slot dst) rax
       | B64UDiv -> mov_r64_r64 a rax rdi; xor_r32_r32 a rdx rdx; div_r64 a rsi; mov_mem_r64 a ~base:rbp ~disp:(slot dst) rax
       | B64URem -> mov_r64_r64 a rax rdi; xor_r32_r32 a rdx rdx; div_r64 a rsi; mov_mem_r64 a ~base:rbp ~disp:(slot dst) rdx
       | B64CmpEq  -> cmp_r64_r64 a rdi rsi; setcc_al a 0x94; movzx_r32_al a rax; store_i32 dst rax
       | B64CmpNe  -> cmp_r64_r64 a rdi rsi; setcc_al a 0x95; movzx_r32_al a rax; store_i32 dst rax
       | B64CmpULt -> cmp_r64_r64 a rdi rsi; setcc_al a 0x92; movzx_r32_al a rax; store_i32 dst rax
       | B64CmpULe -> cmp_r64_r64 a rdi rsi; setcc_al a 0x96; movzx_r32_al a rax; store_i32 dst rax
       | B64CmpUGt -> cmp_r64_r64 a rdi rsi; setcc_al a 0x97; movzx_r32_al a rax; store_i32 dst rax
       | B64CmpUGe -> cmp_r64_r64 a rdi rsi; setcc_al a 0x93; movzx_r32_al a rax; store_i32 dst rax)
    | IPtrAdd (dst, bp, off) ->
      mov_r64_mem a rax ~base:rbp ~disp:(slot bp);
      mov_r64_mem a rcx ~base:rbp ~disp:(slot off);
      add_r64_r64 a rax rcx;
      mov_mem_r64 a ~base:rbp ~disp:(slot dst) rax
    | ILoad (dst, w, ptr, disp) ->
      mov_r64_mem a rcx ~base:rbp ~disp:(slot ptr);
      (match w with
       | WU8  -> movzx_r32_m8 a rax ~base:rcx ~disp; store_i32 dst rax
       | WI8  -> movsx_r32_m8 a rax ~base:rcx ~disp; store_i32 dst rax
       | WU16 -> movzx_r32_m16 a rax ~base:rcx ~disp; store_i32 dst rax
       | WI16 -> movsx_r32_m16 a rax ~base:rcx ~disp; store_i32 dst rax
       | WI32 -> mov_r32_mem a rax ~base:rcx ~disp; store_i32 dst rax
       | WI64 -> mov_r64_mem a rax ~base:rcx ~disp; mov_mem_r64 a ~base:rbp ~disp:(slot dst) rax)
    | IStore (w, ptr, disp, v) ->
      mov_r64_mem a rcx ~base:rbp ~disp:(slot ptr);
      (match w with
       | WU8 | WI8   -> load_i32 rax v; mov_m8_r8 a ~base:rcx ~disp rax
       | WU16 | WI16 -> load_i32 rax v; mov_m16_r16 a ~base:rcx ~disp rax
       | WI32        -> load_i32 rax v; mov_mem_r32 a ~base:rcx ~disp rax
       | WI64        -> mov_r64_mem a rax ~base:rbp ~disp:(slot v); mov_mem_r64 a ~base:rcx ~disp rax)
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
        copy_mem ~dst_base:rbp ~dst_disp:(dst_disp + foff) ~src_base:rbp ~src_disp:(slot fv) (ty_size structs ft)
      ) fvals
    | IStructGet (dst, src, sname, fidx) ->
      let sd = Hashtbl.find structs sname in
      let (_, ft) = List.nth sd.sd_fields fidx in
      let foff = field_offset structs sname fidx in
      copy_mem ~dst_base:rbp ~dst_disp:(slot dst) ~src_base:rbp ~src_disp:(slot src + foff) (ty_size structs ft)
    | ICall (dst, callee, args) ->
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
          if !g < 6 then begin mov_r64_mem a arg_gprs.(!g) ~base:rbp ~disp:(slot av); incr g end
          else begin mov_r64_mem a rax ~base:rbp ~disp:(slot av); mov_mem_r64 a ~base:rsp ~disp:!st rax; st := !st + 8 end
        | TVoid -> ()
        | TB256 ->
          if !x < 8 then begin vmovdqu_load a !x ~base:rbp ~disp:(slot av); incr x end
          else begin vmovdqu_load a 8 ~base:rbp ~disp:(slot av); vmovdqu_store a ~base:rsp ~disp:!st 8; st := !st + 32 end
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
       | TI64 | TPtr -> mov_mem_r64 a ~base:rbp ~disp:(slot dst) rax
       | TV16 | TV32 -> store_v dst 0
       | TB256 -> vmovdqu_store a ~base:rbp ~disp:(slot dst) 0
       | TStruct _ ->
         if call_sret then ()
         else if dst_sz <= 8 then mov_mem_r64 a ~base:rbp ~disp:(slot dst) rax
         else begin
           mov_mem_r64 a ~base:rbp ~disp:(slot dst) rax;
           mov_mem_r64 a ~base:rbp ~disp:(slot dst + 8) rdx
         end)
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
          if !g < 6 then begin mov_r64_mem a arg_gprs.(!g) ~base:rbp ~disp:(slot av); incr g end
          else begin mov_r64_mem a rax ~base:rbp ~disp:(slot av); mov_mem_r64 a ~base:rsp ~disp:!st rax; st := !st + 8 end
        | TB256 ->
          if !x < 8 then begin vmovdqu_load a !x ~base:rbp ~disp:(slot av); incr x end
          else begin vmovdqu_load a 8 ~base:rbp ~disp:(slot av); vmovdqu_store a ~base:rsp ~disp:!st 8; st := !st + 32 end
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
      mov_mem_r64 a ~base:rbp ~disp:(slot dst) rax
    | IV16LoadU (dst, ptr) ->
      mov_r64_mem a rcx ~base:rbp ~disp:(slot ptr);
      vec_load 0 ~base:rcx ~disp:0;
      store_v dst 0
    | IV16LoadU8 (dst, ptr) ->
      mov_r64_mem a rcx ~base:rbp ~disp:(slot ptr);
      (match isa with AVX2 -> vpmovzxbw_mem a 0 ~base:rcx | AVX512_AMX -> z_vpmovzxbw_mem a 0 ~base:rcx);
      store_v dst 0
    | IV16StoreU (ptr, src) ->
      mov_r64_mem a rcx ~base:rbp ~disp:(slot ptr);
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
      mov_mem_r64 a ~base:rbp ~disp:(slot dst) rax
    | IV32LoadU (dst, ptr) ->
      mov_r64_mem a rcx ~base:rbp ~disp:(slot ptr);
      vec_load 0 ~base:rcx ~disp:0;
      store_v dst 0
    | IV32StoreU (ptr, src) ->
      mov_r64_mem a rcx ~base:rbp ~disp:(slot ptr);
      load_v 0 src;
      vec_store ~base:rcx ~disp:0 0
    | IB8ShiftImm (dst, op, x, imm) ->
      vmovdqu_load a 0 ~base:rbp ~disp:(slot x);
      (match op with
       | V32Srai -> vpsrad_imm a 0 0 imm
       | V32Srli -> vpsrld_imm a 0 0 imm
       | V32Slli -> vpslld_imm a 0 0 imm);
      vmovdqu_store a ~base:rbp ~disp:(slot dst) 0
    | IB256LoadU (dst, ptr) ->
      mov_r64_mem a rcx ~base:rbp ~disp:(slot ptr);
      vmovdqu_load a 0 ~base:rcx ~disp:0;
      vmovdqu_store a ~base:rbp ~disp:(slot dst) 0
    | IB256StoreU (ptr, src) ->
      mov_r64_mem a rcx ~base:rbp ~disp:(slot ptr);
      vmovdqu_load a 0 ~base:rbp ~disp:(slot src);
      vmovdqu_store a ~base:rcx ~disp:0 0
  in

  List.iter (fun blk ->
    bind_lbl a (Hashtbl.find blk_lbls blk.b_label);
    List.iter emit_instr blk.b_instrs;
    match blk.b_term with
    | TJmp l -> jmp_lbl a (Hashtbl.find blk_lbls l)
    | TBr (cond, lt, lf) ->
      load_i32 rax cond;
      test_r32_r32 a rax rax;
      jcc_lbl a 0x85 (Hashtbl.find blk_lbls lt); (* jne -> then *)
      jmp_lbl a (Hashtbl.find blk_lbls lf)
    | TRetVoid ->
      mov_r64_r64 a rsp rbp;
      pop_r64 a rbp;
      ret a
    | TRet rv ->
      (match fn.fn_ret with
       | TVoid -> ()
       | TI32 -> load_i32 rax rv
       | TI64 | TPtr -> mov_r64_mem a rax ~base:rbp ~disp:(slot rv)
       | TV16 | TV32 -> load_v 0 rv
       | TB256 -> vmovdqu_load a 0 ~base:rbp ~disp:(slot rv)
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
      mov_r64_r64 a rsp rbp;
      pop_r64 a rbp;
      ret a
  ) fn.fn_blocks;

  let end_off = cur_off a in
  { s_name = fn.fn_name; s_sec = SecText; s_bind = BindGlobal;
    s_type = TypeFunc; s_value = start_off; s_size = end_off - start_off }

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
    let s = compile_func isa a structs fn in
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

  emit_elf64
    ~arch:X86_64
    ~text:text_bytes
    ~rodata:(Buffer.to_bytes rodata)
    ~syms:(List.rev !syms)
    ~relocs:(List.rev !(a.relocs))
    out_obj;
  !n_funcs
