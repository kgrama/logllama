(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* enc_aarch64.ml -- Direct AArch64 (NEON / dotprod / i8mm) encoder.     *)
(*                                                                       *)
(* Emits raw 32-bit AArch64 machine code + ELF64 relocations directly    *)
(* from MIR (AAPCS64 ABI, zero C compiler, zero assembler).              *)
(* ===================================================================== *)

open Mir
open Elf64

type aarch64_isa =
  | NEON
  | NEON_I8MM

let x0 = 0 and x1 = 1 and x2 = 2 and x3 = 3 and x4 = 4
let x8 = 8 and x9 = 9 and x10 = 10 and x11 = 11 and x12 = 12
let x29 = 29 and x30 = 30 and sp = 31 and xzr = 31

type patch = {
  p_off  : int;
  p_lbl  : int;
  p_kind : [ `B | `BCond of int ];
}

type asm = {
  code    : Buffer.t;
  relocs  : reloc list ref;
  labels  : (int, int) Hashtbl.t;
  patches : patch list ref;
  next_l  : int ref;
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

let emit_u32 a (w : int) =
  Buffer.add_char a.code (Char.chr (w land 0xff));
  Buffer.add_char a.code (Char.chr ((w lsr 8) land 0xff));
  Buffer.add_char a.code (Char.chr ((w lsr 16) land 0xff));
  Buffer.add_char a.code (Char.chr ((w lsr 24) land 0xff))

(* ---- Core AArch64 scalar instructions ---- *)

let ret a = emit_u32 a 0xD65F03C0

let mov_x a rd rm = emit_u32 a (0xAA0003E0 lor ((rm land 31) lsl 16) lor (rd land 31))
let mov_w a rd rm = emit_u32 a (0x2A0003E0 lor ((rm land 31) lsl 16) lor (rd land 31))
let mov_sp_x a rd rn = emit_u32 a (0x91000000 lor ((rn land 31) lsl 5) lor (rd land 31)) (* ADD Xd, Xn, #0 *)

(* MOVZ / MOVK for 32-bit immediate *)
let movz_w a rd imm16 hw = emit_u32 a (0x52800000 lor ((hw land 1) lsl 21) lor ((imm16 land 0xffff) lsl 5) lor (rd land 31))
let movk_w a rd imm16 hw = emit_u32 a (0x72800000 lor ((hw land 1) lsl 21) lor ((imm16 land 0xffff) lsl 5) lor (rd land 31))

let mov_w_imm32 a rd imm =
  let lo = imm land 0xffff in
  let hi = (imm lsr 16) land 0xffff in
  movz_w a rd lo 0;
  if hi <> 0 then movk_w a rd hi 1

let movz_x a rd imm16 hw = emit_u32 a (0xD2800000 lor ((hw land 3) lsl 21) lor ((imm16 land 0xffff) lsl 5) lor (rd land 31))
let movk_x a rd imm16 hw = emit_u32 a (0xF2800000 lor ((hw land 3) lsl 21) lor ((imm16 land 0xffff) lsl 5) lor (rd land 31))

let mov_x_imm32 a rd imm =
  let lo = imm land 0xffff in
  let hi = (imm lsr 16) land 0xffff in
  movz_x a rd lo 0;
  if hi <> 0 then movk_x a rd hi 1

(* STP/LDP x29, x30 *)
let stp_x29_x30_pre a = emit_u32 a 0xA9BF7BFD  (* stp x29, x30, [sp, #-16]! *)
let ldp_x29_x30_post a = emit_u32 a 0xA8C17BFD (* ldp x29, x30, [sp], #16 *)

(* ADD/SUB Xd, Xn, Xm (extended/register) *)
let add_x_x a rd rn rm = emit_u32 a (0x8B000000 lor ((rm land 31) lsl 16) lor ((rn land 31) lsl 5) lor (rd land 31))
let sub_x_x a rd rn rm = emit_u32 a (0xCB000000 lor ((rm land 31) lsl 16) lor ((rn land 31) lsl 5) lor (rd land 31))
let sub_sp_x a rm = emit_u32 a (0xCB2063FF lor ((rm land 31) lsl 16)) (* SUB sp, sp, Xm, UXTX *)
let add_sp_imm12 a imm = emit_u32 a (0x910003FF lor ((imm land 0xfff) lsl 10))
let sub_sp_imm12 a imm = emit_u32 a (0xD10003FF lor ((imm land 0xfff) lsl 10))

let sub_sp_any a bytes =
  if bytes = 0 then ()
  else if bytes < 4096 then sub_sp_imm12 a bytes
  else begin mov_x_imm32 a x9 bytes; sub_sp_x a x9 end

(* Compute address: x_tmp = base + signed_disp *)
let lea_base_disp a rd base disp =
  if disp = 0 then mov_sp_x a rd base
  else if disp > 0 && disp < 4096 then
    emit_u32 a (0x91000000 lor ((disp land 0xfff) lsl 10) lor ((base land 31) lsl 5) lor (rd land 31))
  else if disp < 0 && (-disp) < 4096 then
    emit_u32 a (0xD1000000 lor (((-disp) land 0xfff) lsl 10) lor ((base land 31) lsl 5) lor (rd land 31))
  else if disp > 0 then begin
    mov_x_imm32 a x12 disp;
    if base = sp then emit_u32 a (0x8B2063E0 lor (x12 lsl 16) lor (rd land 31))
    else add_x_x a rd base x12
  end else begin
    mov_x_imm32 a x12 (-disp);
    if base = sp then emit_u32 a (0xCB2063E0 lor (x12 lsl 16) lor (rd land 31))
    else sub_x_x a rd base x12
  end

(* Unsigned offset loads/stores [rn, #0] *)
let ldrb_w_0 a rt rn  = emit_u32 a (0x39400000 lor ((rn land 31) lsl 5) lor (rt land 31))
let ldrsb_w_0 a rt rn = emit_u32 a (0x39C00000 lor ((rn land 31) lsl 5) lor (rt land 31))
let ldrh_w_0 a rt rn  = emit_u32 a (0x79400000 lor ((rn land 31) lsl 5) lor (rt land 31))
let ldrsh_w_0 a rt rn = emit_u32 a (0x79C00000 lor ((rn land 31) lsl 5) lor (rt land 31))
let strb_w_0 a rt rn  = emit_u32 a (0x39000000 lor ((rn land 31) lsl 5) lor (rt land 31))
let strh_w_0 a rt rn  = emit_u32 a (0x79000000 lor ((rn land 31) lsl 5) lor (rt land 31))

let mov_x_imm64 a rd (imm : int64) =
  let h0 = Int64.to_int (Int64.logand imm 0xffffL) in
  let h1 = Int64.to_int (Int64.logand (Int64.shift_right_logical imm 16) 0xffffL) in
  let h2 = Int64.to_int (Int64.logand (Int64.shift_right_logical imm 32) 0xffffL) in
  let h3 = Int64.to_int (Int64.logand (Int64.shift_right_logical imm 48) 0xffffL) in
  movz_x a rd h0 0;
  if h1 <> 0 then movk_x a rd h1 1;
  if h2 <> 0 then movk_x a rd h2 2;
  if h3 <> 0 then movk_x a rd h3 3

let mul_x a rd rn rm  = emit_u32 a (0x9B007C00 lor ((rm land 31) lsl 16) lor ((rn land 31) lsl 5) lor (rd land 31))
let udiv_x a rd rn rm = emit_u32 a (0x9AC00800 lor ((rm land 31) lsl 16) lor ((rn land 31) lsl 5) lor (rd land 31))
let msub_x a rd rn rm ra = emit_u32 a (0x9B008000 lor ((rm land 31) lsl 16) lor ((ra land 31) lsl 10) lor ((rn land 31) lsl 5) lor (rd land 31))
let and_x a rd rn rm  = emit_u32 a (0x8A000000 lor ((rm land 31) lsl 16) lor ((rn land 31) lsl 5) lor (rd land 31))
let orr_x a rd rn rm  = emit_u32 a (0xAA000000 lor ((rm land 31) lsl 16) lor ((rn land 31) lsl 5) lor (rd land 31))
let eor_x a rd rn rm  = emit_u32 a (0xCA000000 lor ((rm land 31) lsl 16) lor ((rn land 31) lsl 5) lor (rd land 31))
let lslv_x a rd rn rm = emit_u32 a (0x9AC02000 lor ((rm land 31) lsl 16) lor ((rn land 31) lsl 5) lor (rd land 31))
let lsrv_x a rd rn rm = emit_u32 a (0x9AC02400 lor ((rm land 31) lsl 16) lor ((rn land 31) lsl 5) lor (rd land 31))
let cmp_x a rn rm     = emit_u32 a (0xEB00001F lor ((rm land 31) lsl 16) lor ((rn land 31) lsl 5))
let cmp_x_imm a rn imm12 = emit_u32 a (0xF100001F lor ((imm12 land 0xfff) lsl 10) lor ((rn land 31) lsl 5))
let add_x_imm a rd rn imm12 = emit_u32 a (0x91000000 lor ((imm12 land 0xfff) lsl 10) lor ((rn land 31) lsl 5) lor (rd land 31))
let sub_x_imm a rd rn imm12 = emit_u32 a (0xD1000000 lor ((imm12 land 0xfff) lsl 10) lor ((rn land 31) lsl 5) lor (rd land 31))
let clz_w a rd rn = emit_u32 a (0x5AC01000 lor ((rn land 31) lsl 5) lor (rd land 31))

let ldr_w_0 a rt rn = emit_u32 a (0xB9400000 lor ((rn land 31) lsl 5) lor (rt land 31))
let str_w_0 a rt rn = emit_u32 a (0xB9000000 lor ((rn land 31) lsl 5) lor (rt land 31))
let ldr_x_0 a rt rn = emit_u32 a (0xF9400000 lor ((rn land 31) lsl 5) lor (rt land 31))
let str_x_0 a rt rn = emit_u32 a (0xF9000000 lor ((rn land 31) lsl 5) lor (rt land 31))
let ldr_q_0 a vt rn = emit_u32 a (0x3DC00000 lor ((rn land 31) lsl 5) lor (vt land 31))
let str_q_0 a vt rn = emit_u32 a (0x3D800000 lor ((rn land 31) lsl 5) lor (vt land 31))

(* LDR Wt, [Xn, Xm, LSL #2] *)
let ldr_w_idx4 a rt rn rm =
  emit_u32 a (0xB8607800 lor ((rm land 31) lsl 16) lor ((rn land 31) lsl 5) lor (rt land 31))

let sxtw a rd rn = emit_u32 a (0x93407C00 lor ((rn land 31) lsl 5) lor (rd land 31))

(* PC-relative ADRP + ADD :lo12: *)
let adrp_add_sym a rd sym =
  let off1 = cur_off a in
  emit_u32 a (0x90000000 lor (rd land 31));
  a.relocs := { r_offset = off1; r_sym = sym; r_kind = R_AARCH64_ADR_PREL_PG_HI21; r_addend = 0 } :: !(a.relocs);
  let off2 = cur_off a in
  emit_u32 a (0x91000000 lor ((rd land 31) lsl 5) lor (rd land 31));
  a.relocs := { r_offset = off2; r_sym = sym; r_kind = R_AARCH64_ADD_ABS_LO12_NC; r_addend = 0 } :: !(a.relocs)

(* 32-bit ALU *)
let add_w a rd rn rm = emit_u32 a (0x0B000000 lor ((rm land 31) lsl 16) lor ((rn land 31) lsl 5) lor (rd land 31))
let sub_w a rd rn rm = emit_u32 a (0x4B000000 lor ((rm land 31) lsl 16) lor ((rn land 31) lsl 5) lor (rd land 31))
let neg_w a rd rm    = sub_w a rd xzr rm
let mul_w a rd rn rm = emit_u32 a (0x1B007C00 lor ((rm land 31) lsl 16) lor ((rn land 31) lsl 5) lor (rd land 31))
let sdiv_w a rd rn rm = emit_u32 a (0x1AC00C00 lor ((rm land 31) lsl 16) lor ((rn land 31) lsl 5) lor (rd land 31))
let udiv_w a rd rn rm = emit_u32 a (0x1AC00800 lor ((rm land 31) lsl 16) lor ((rn land 31) lsl 5) lor (rd land 31))
let msub_w a rd rn rm ra = emit_u32 a (0x1B008000 lor ((rm land 31) lsl 16) lor ((ra land 31) lsl 10) lor ((rn land 31) lsl 5) lor (rd land 31))
let and_w a rd rn rm = emit_u32 a (0x0A000000 lor ((rm land 31) lsl 16) lor ((rn land 31) lsl 5) lor (rd land 31))
let orr_w a rd rn rm = emit_u32 a (0x2A000000 lor ((rm land 31) lsl 16) lor ((rn land 31) lsl 5) lor (rd land 31))
let eor_w a rd rn rm = emit_u32 a (0x4A000000 lor ((rm land 31) lsl 16) lor ((rn land 31) lsl 5) lor (rd land 31))
let lslv_w a rd rn rm = emit_u32 a (0x1AC02000 lor ((rm land 31) lsl 16) lor ((rn land 31) lsl 5) lor (rd land 31))
let lsrv_w a rd rn rm = emit_u32 a (0x1AC02400 lor ((rm land 31) lsl 16) lor ((rn land 31) lsl 5) lor (rd land 31))
let asrv_w a rd rn rm = emit_u32 a (0x1AC02800 lor ((rm land 31) lsl 16) lor ((rn land 31) lsl 5) lor (rd land 31))
let cmp_w a rn rm    = emit_u32 a (0x6B00001F lor ((rm land 31) lsl 16) lor ((rn land 31) lsl 5))
let cmp_w_imm a rn imm12 = emit_u32 a (0x7100001F lor ((imm12 land 0xfff) lsl 10) lor ((rn land 31) lsl 5))
let sub_w_imm a rd rn imm12 = emit_u32 a (0x51000000 lor ((imm12 land 0xfff) lsl 10) lor ((rn land 31) lsl 5) lor (rd land 31))

(* CSET Wd, cond (cond: 0=EQ, 1=NE, 10=GE, 11=LT, 12=GT, 13=LE) -> CSINC Wd, WZR, WZR, invert(cond) *)
let cset_w a rd cond =
  let inv = cond lxor 1 in
  emit_u32 a (0x1A9F07E0 lor ((inv land 15) lsl 12) lor (rd land 31))

(* CSEL Wd, Wn, Wm, cond *)
let csel_w a rd rn rm cond =
  emit_u32 a (0x1A800000 lor ((rm land 31) lsl 16) lor ((cond land 15) lsl 12) lor ((rn land 31) lsl 5) lor (rd land 31))

(* Branches & calls *)
let b_lbl a l =
  let off = cur_off a in
  emit_u32 a 0x14000000;
  a.patches := { p_off = off; p_lbl = l; p_kind = `B } :: !(a.patches)

let bcond_lbl a cond l =
  let off = cur_off a in
  emit_u32 a (0x54000000 lor (cond land 15));
  a.patches := { p_off = off; p_lbl = l; p_kind = `BCond cond } :: !(a.patches)

let bl_sym a sym =
  let off = cur_off a in
  emit_u32 a 0x94000000;
  a.relocs := { r_offset = off; r_sym = sym; r_kind = R_AARCH64_CALL26; r_addend = 0 } :: !(a.relocs)

(* ---- ASIMD / NEON + dotprod + i8mm instructions ---- *)
let neon_rrr a base vd vn vm =
  emit_u32 a (base lor ((vm land 31) lsl 16) lor ((vn land 31) lsl 5) lor (vd land 31))

let neon_rr a base vd vn =
  emit_u32 a (base lor ((vn land 31) lsl 5) lor (vd land 31))

let dup_8h_w a vd rn = neon_rr a 0x4E020C00 vd rn
let dup_4s_w a vd rn = neon_rr a 0x4E040C00 vd rn
let and_16b  a d n m = neon_rrr a 0x4E201C00 d n m
let orr_16b  a d n m = neon_rrr a 0x4EA01C00 d n m
let eor_16b  a d n m = neon_rrr a 0x6E201C00 d n m
let bic_16b  a d n m = neon_rrr a 0x4E601C00 d n m (* vn & ~vm *)
let bsl_16b  a d n m = neon_rrr a 0x6E601C00 d n m (* bitwise select: d = (d & n) | (~d & m) *)
let uqadd_8h a d n m = neon_rrr a 0x6E600C00 d n m
let uqsub_8h a d n m = neon_rrr a 0x6E602C00 d n m
let umin_8h  a d n m = neon_rrr a 0x6E606C00 d n m
let umax_8h  a d n m = neon_rrr a 0x6E606400 d n m
let add_8h   a d n m = neon_rrr a 0x4E608400 d n m
let sub_8h   a d n m = neon_rrr a 0x6E608400 d n m
let mul_8h   a d n m = neon_rrr a 0x4E609C00 d n m
let sqrdmulh_8h a d n m = neon_rrr a 0x6E60B400 d n m
let abs_8h   a d n   = neon_rr  a 0x4E60B800 d n
let neg_8h   a d n   = neon_rr  a 0x6E60B800 d n
let cmeq_8h  a d n m = neon_rrr a 0x6E608C00 d n m
let cmgt_8h  a d n m = neon_rrr a 0x4E603400 d n m
let cmeq_8h_z a d n  = neon_rr  a 0x4E609800 d n
let cmlt_8h_z a d n  = neon_rr  a 0x4E60A800 d n

let shl_8h_imm a d n imm =
  let immh_b = (0x10 lor (imm land 15)) lsl 16 in
  emit_u32 a (0x4F005400 lor immh_b lor ((n land 31) lsl 5) lor (d land 31))

let ushr_8h_imm a d n imm =
  let immh_b = (0x10 lor ((16 - (imm land 15)) land 15)) lsl 16 in
  emit_u32 a (0x6F000400 lor immh_b lor ((n land 31) lsl 5) lor (d land 31))

let add_4s   a d n m = neon_rrr a 0x4EA08400 d n m
let sub_4s   a d n m = neon_rrr a 0x6EA08400 d n m
let mul_4s   a d n m = neon_rrr a 0x4EA09C00 d n m
let smin_4s  a d n m = neon_rrr a 0x4EA06C00 d n m
let smax_4s  a d n m = neon_rrr a 0x4EA06400 d n m
let abs_4s   a d n   = neon_rr  a 0x4EA0B800 d n
let cmeq_4s  a d n m = neon_rrr a 0x6EA08C00 d n m
let cmgt_4s  a d n m = neon_rrr a 0x4EA03400 d n m
let cmeq_4s_z a d n  = neon_rr  a 0x4EA09800 d n
let not_16b  a d n   = neon_rr  a 0x6E205800 d n

let sshr_4s_imm a d n imm =
  let immh_b = (0x20 lor ((32 - (imm land 31)) land 31)) lsl 16 in
  emit_u32 a (0x4F000400 lor immh_b lor ((n land 31) lsl 5) lor (d land 31))

let ushr_4s_imm a d n imm =
  let immh_b = (0x20 lor ((32 - (imm land 31)) land 31)) lsl 16 in
  emit_u32 a (0x6F000400 lor immh_b lor ((n land 31) lsl 5) lor (d land 31))

let shl_4s_imm a d n imm =
  let immh_b = (0x20 lor (imm land 31)) lsl 16 in
  emit_u32 a (0x4F005400 lor immh_b lor ((n land 31) lsl 5) lor (d land 31))

(* UMULH equivalent for 8x u16 via UMULL + UMULL2 + UZP2 *)
let umull_4s  a d n m = neon_rrr a 0x2E60C000 d n m
let umull2_4s a d n m = neon_rrr a 0x6E60C000 d n m
let uzp2_8h   a d n m = neon_rrr a 0x4E405800 d n m

(* UMOV Wd, Vn.H[idx] / INS Vd.H[idx], Wn *)
let umov_w_h a rd vn idx =
  let imm5 = ((idx land 7) lsl 2) lor 2 in
  emit_u32 a (0x0E003C00 lor (imm5 lsl 16) lor ((vn land 31) lsl 5) lor (rd land 31))

let ins_h_w a vd idx rn =
  let imm5 = ((idx land 7) lsl 2) lor 2 in
  emit_u32 a (0x4E001C00 lor (imm5 lsl 16) lor ((rn land 31) lsl 5) lor (vd land 31))

let ldr_d_0 a vt rn = emit_u32 a (0xFD400000 lor ((rn land 31) lsl 5) lor (vt land 31))
let uxtl_8h_8b a vd vn = neon_rr a 0x2F08A400 vd vn
let umaxv_h_8h a vd vn = neon_rr a 0x6E70A800 vd vn

(* ARMv8.2-A dotprod & ARMv8.6-A i8mm *)
let sdot_4s  a d n m = neon_rrr a 0x4E809400 d n m
let smmla_4s a d n m = neon_rrr a 0x4E80A400 d n m

(* Additional NEON SIMD helpers for GEMM, m9_to_i8, and oracle Phase A *)
let smull_8h     a d n m = neon_rrr a 0x0E20C000 d n m
let smlal2_8h    a d n m = neon_rrr a 0x4E208000 d n m
let saddlp_4s_8h a d n   = neon_rr  a 0x4E602800 d n
let saddlp_8h_16b a d n  = neon_rr  a 0x4E202800 d n
let addv_s_4s    a d n   = neon_rr  a 0x4EB1B800 d n
let sqxtn_8b_8h  a d n   = neon_rr  a 0x0E214800 d n
let sqxtn2_16b_8h a d n  = neon_rr  a 0x4E214800 d n
let sxtl_4s_4h   a d n   = neon_rr  a 0x0F10A400 d n
let sshl_4s      a d n m = neon_rrr a 0x4EA04400 d n m
let neg_16b      a d n   = neon_rr  a 0x6E20B800 d n
let cmeq_16b     a d n m = neon_rrr a 0x6E208C00 d n m
let tbl_16b      a d n m = neon_rrr a 0x4E000000 d n m
let mov_v16b     a d n   = orr_16b a d n n
let dup_2d_x     a vd rn = neon_rr a 0x4E080C00 vd rn
let dup_4s_elem  a vd vn idx =
  let imm5 = ((idx land 3) lsl 3) lor 4 in
  emit_u32 a (0x4E000400 lor (imm5 lsl 16) lor ((vn land 31) lsl 5) lor (vd land 31))
let umov_w_s     a rd vn idx =
  let imm5 = ((idx land 3) lsl 3) lor 4 in
  emit_u32 a (0x0E003C00 lor (imm5 lsl 16) lor ((vn land 31) lsl 5) lor (rd land 31))
let ldr_q_imm    a vt rn imm12 = emit_u32 a (0x3DC00000 lor ((imm12 land 0xfff) lsl 10) lor ((rn land 31) lsl 5) lor (vt land 31))
let str_q_imm    a vt rn imm12 = emit_u32 a (0x3D800000 lor ((imm12 land 0xfff) lsl 10) lor ((rn land 31) lsl 5) lor (vt land 31))
let ldr_w_imm    a rt rn imm12 = emit_u32 a (0xB9400000 lor ((imm12 land 0xfff) lsl 10) lor ((rn land 31) lsl 5) lor (rt land 31))
let str_w_imm    a rt rn imm12 = emit_u32 a (0xB9000000 lor ((imm12 land 0xfff) lsl 10) lor ((rn land 31) lsl 5) lor (rt land 31))
let ldrsh_w_imm  a rt rn imm12 = emit_u32 a (0x79C00000 lor ((imm12 land 0xfff) lsl 10) lor ((rn land 31) lsl 5) lor (rt land 31))
let asr_w_imm    a rd rn imm = emit_u32 a (0x13007C00 lor ((imm land 31) lsl 16) lor ((rn land 31) lsl 5) lor (rd land 31))
let lsr_w_imm    a rd rn imm = emit_u32 a (0x53007C00 lor ((imm land 31) lsl 16) lor ((rn land 31) lsl 5) lor (rd land 31))
let lsl_w_imm    a rd rn imm =
  let immr = (32 - imm) land 31 and imms = (31 - imm) land 31 in
  emit_u32 a (0x53000000 lor (immr lsl 16) lor (imms lsl 10) lor ((rn land 31) lsl 5) lor (rd land 31))
let sxtl2_4s_8h  a d n   = neon_rr  a 0x4F10A400 d n
let smaxv_s_4s   a d n   = neon_rr  a 0x4EB0A800 d n
let neg_4s       a d n   = neon_rr  a 0x6EA0B800 d n
let cmlt_4s_z    a d n   = neon_rr  a 0x4EA0A800 d n
let sqxtn_4h_4s  a d n   = neon_rr  a 0x0E614800 d n
let sqxtn2_8h_4s a d n   = neon_rr  a 0x4E614800 d n
let rev64_4s     a d n   = neon_rr  a 0x4EA00800 d n
let ext_16b      a d n m imm4 = neon_rrr a (0x6E000000 lor ((imm4 land 15) lsl 11)) d n m
let trn1_4s      a d n m = neon_rrr a 0x4E802800 d n m
let trn1_2d      a d n m = neon_rrr a 0x4EC02800 d n m
let stp_x_pre    a rt1 rt2 = emit_u32 a (0xA9BF03E0 lor ((rt2 land 31) lsl 10) lor (rt1 land 31))
let ldp_x_post   a rt1 rt2 = emit_u32 a (0xA8C103E0 lor ((rt2 land 31) lsl 10) lor (rt1 land 31))

(* ---- Runtime helpers in AArch64 machine code ---- *)
let emit_runtime_helpers (isa : aarch64_isa) (a : asm) (syms : sym list ref) =
  let def_fn name body =
    let off = cur_off a in
    body ();
    let sz = cur_off a - off in
    syms := { s_name = name; s_sec = SecText; s_bind = BindGlobal; s_type = TypeFunc; s_value = off; s_size = sz } :: !syms
  in
  def_fn "ptlf_ext_abs" (fun () ->
    neg_w a x1 x0; cmp_w a x0 xzr; csel_w a x0 x0 x1 10; ret a
  );
  def_fn "ptlf_ext_min" (fun () ->
    cmp_w a x0 x1; csel_w a x0 x0 x1 11; ret a
  );
  def_fn "ptlf_ext_max" (fun () ->
    cmp_w a x0 x1; csel_w a x0 x0 x1 12; ret a
  );
  def_fn "ptlf_ext_z_to_nat" (fun () ->
    cmp_w a x0 xzr; csel_w a x0 x0 xzr 12; ret a
  );
  def_fn "ptlf_ext_zdiv" (fun () ->
    let l_zero = fresh_lbl a and l_done = fresh_lbl a in
    cmp_w a x1 xzr; bcond_lbl a 0 l_zero;
    sdiv_w a x2 x0 x1;
    msub_w a x3 x2 x1 x0; (* r = a - q*b *)
    cmp_w a x3 xzr; bcond_lbl a 0 l_done;
    eor_w a x4 x0 x1;
    cmp_w a x4 xzr; bcond_lbl a 10 l_done; (* b.ge -> same sign *)
    sub_w_imm a x2 x2 1;
    bind_lbl a l_done; mov_w a x0 x2; ret a;
    bind_lbl a l_zero; mov_w a x0 xzr; ret a
  );
  def_fn "ptlf_ext_zmod" (fun () ->
    let l_zero = fresh_lbl a and l_done = fresh_lbl a in
    cmp_w a x1 xzr; bcond_lbl a 0 l_zero;
    sdiv_w a x2 x0 x1;
    msub_w a x0 x2 x1 x0; (* r *)
    cmp_w a x0 xzr; bcond_lbl a 0 l_done;
    eor_w a x4 x0 x1;
    cmp_w a x4 xzr; bcond_lbl a 10 l_done;
    add_w a x0 x0 x1;
    bind_lbl a l_done; ret a;
    bind_lbl a l_zero; mov_w a x0 xzr; ret a
  );
  def_fn "ptlf_ext_zpow" (fun () ->
    let l_neg = fresh_lbl a and l_loop = fresh_lbl a and l_skip = fresh_lbl a and l_done = fresh_lbl a in
    cmp_w a x1 xzr; bcond_lbl a 11 l_neg;
    mov_w_imm32 a x2 1; (* acc *)
    mov_w a x3 x0;      (* x *)
    mov_w a x4 x1;      (* n *)
    mov_w_imm32 a x9 1;
    bind_lbl a l_loop;
    cmp_w a x4 xzr; bcond_lbl a 0 l_done;
    and_w a x10 x4 x9;
    cmp_w a x10 xzr; bcond_lbl a 0 l_skip;
    mul_w a x2 x2 x3;
    bind_lbl a l_skip;
    mul_w a x3 x3 x3;
    lsrv_w a x4 x4 x9;
    b_lbl a l_loop;
    bind_lbl a l_done; mov_w a x0 x2; ret a;
    bind_lbl a l_neg; mov_w a x0 xzr; ret a
  );
  def_fn "ptlf_ext_asr" (fun () ->
    let l_le0 = fresh_lbl a and l_ge31 = fresh_lbl a in
    cmp_w a x1 xzr; bcond_lbl a 13 l_le0;
    cmp_w_imm a x1 31; bcond_lbl a 10 l_ge31;
    asrv_w a x0 x0 x1; ret a;
    bind_lbl a l_ge31; mov_w_imm32 a x1 31; asrv_w a x0 x0 x1; ret a;
    bind_lbl a l_le0; ret a
  );
  def_fn "ptlf_ext_lsl" (fun () ->
    let l_le0 = fresh_lbl a and l_ge32 = fresh_lbl a in
    cmp_w a x1 xzr; bcond_lbl a 13 l_le0;
    cmp_w_imm a x1 32; bcond_lbl a 10 l_ge32;
    lslv_w a x0 x0 x1; ret a;
    bind_lbl a l_ge32; mov_w a x0 xzr; ret a;
    bind_lbl a l_le0; ret a
  );
  def_fn "ptlf_ext_testbit" (fun () ->
    let l_neg = fresh_lbl a in
    cmp_w a x1 xzr; bcond_lbl a 11 l_neg;
    stp_x29_x30_pre a;
    bl_sym a "ptlf_ext_asr";
    mov_w_imm32 a x1 1;
    and_w a x0 x0 x1;
    ldp_x29_x30_post a;
    ret a;
    bind_lbl a l_neg; mov_w a x0 xzr; ret a
  );
  def_fn "ptlf_ext_nth" (fun () ->
    let l_def = fresh_lbl a in
    cmp_w a x0 xzr; bcond_lbl a 11 l_def;
    cmp_w a x0 x2; bcond_lbl a 10 l_def;
    sxtw a x0 x0;
    ldr_w_idx4 a x0 x1 x0;
    ret a;
    bind_lbl a l_def; mov_w a x0 x3; ret a
  );
  def_fn "ptlf_ext_u32_add" (fun () -> add_w a x0 x0 x1; ret a);
  def_fn "ptlf_ext_u32_sub" (fun () -> sub_w a x0 x0 x1; ret a);
  def_fn "ptlf_ext_u32_mul" (fun () -> mul_w a x0 x0 x1; ret a);
  def_fn "ptlf_ext_u32_shr" (fun () ->
    let l_le0 = fresh_lbl a and l_ge32 = fresh_lbl a in
    cmp_w a x1 xzr; bcond_lbl a 13 l_le0;
    cmp_w_imm a x1 32; bcond_lbl a 10 l_ge32;
    lsrv_w a x0 x0 x1; ret a;
    bind_lbl a l_ge32; mov_w a x0 xzr; ret a;
    bind_lbl a l_le0; ret a
  );
  def_fn "ptlf_ext_u32_div" (fun () ->
    let l_z = fresh_lbl a in
    cmp_w a x1 xzr; bcond_lbl a 13 l_z;
    udiv_w a x0 x0 x1; ret a;
    bind_lbl a l_z; mov_w a x0 xzr; ret a
  );
  def_fn "ptlf_ext_u32_mod" (fun () ->
    let l_z = fresh_lbl a in
    cmp_w a x1 xzr; bcond_lbl a 13 l_z;
    udiv_w a x2 x0 x1; msub_w a x0 x2 x1 x0; ret a;
    bind_lbl a l_z; mov_w a x0 xzr; ret a
  );
  (* NEON v16 LUT lookup: v0 = ptlf_mc_v16_lut_tbl(v0 = diff, x0 = tbl) *)
  def_fn "ptlf_mc_v16_lut_tbl" (fun () ->
    mov_w_imm32 a x9 2825;
    dup_8h_w a 1 x9;
    umin_8h a 0 0 1; (* cl = min_u16(diff, 2825) *)
    for lane = 0 to 7 do
      umov_w_h a x9 0 lane;
      sxtw a x9 x9;
      ldr_w_idx4 a x10 x0 x9;
      ins_h_w a 2 lane x10
    done;
    orr_16b a 0 2 2;
    ret a
  );
  (* ARMv8.2-A dotprod & ARMv8.6-A i8mm helpers *)
  def_fn "ptlf_mc_has_amx_or_vnni" (fun () -> movz_w a x0 0 0; ret a);
  (match isa with
   | NEON ->
     def_fn "ptlf_mc_isa_active_id" (fun () -> movz_w a x0 5 0; ret a)
   | NEON_I8MM ->
     def_fn "ptlf_mc_isa_active_id" (fun () -> movz_w a x0 6 0; ret a);
     def_fn "ptlf_mc_neon_sdot_4s" (fun () -> sdot_4s a 0 1 2; ret a);
     def_fn "ptlf_mc_neon_smmla_4s" (fun () -> smmla_4s a 0 1 2; ret a))

(* ---- Compile a single MIR function to AArch64 machine code ---- *)
let compile_func (a : asm) (structs : (string, struct_def) Hashtbl.t) (fn : func) : sym =
  let start_off = cur_off a in
  let ret_sz = ty_size structs fn.fn_ret in
  let has_sret = match fn.fn_ret with TStruct _ when ret_sz > 16 -> true | _ -> false in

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
      let sz = match t with TV16 | TV32 -> 16 | _ -> ty_size structs t in
      let al = if sz >= 16 then 16 else if sz >= 8 then 8 else 4 in
      Hashtbl.add slots v (alloc_slot sz al)
  done;

  let alloca_slots = Hashtbl.create 8 in
  List.iter (fun blk ->
    List.iter (function
      | IAlloca (dst, sz) -> Hashtbl.add alloca_slots dst (alloc_slot sz 16)
      | _ -> ()
    ) blk.b_instrs
  ) fn.fn_blocks;

  let max_out_stack = ref 0 in
  List.iter (fun blk ->
    List.iter (function
      | ICall (_, _, args) | ICallVoid (_, args) ->
        let need = List.fold_left (fun acc av ->
          let sz = match Hashtbl.find_opt fn.fn_vregs av with
            | Some t -> max 32 ((ty_size structs t + 15) land (lnot 15))
            | None -> 32
          in
          acc + sz
        ) 0 args in
        if need > !max_out_stack then max_out_stack := need
      | _ -> ()
    ) blk.b_instrs
  ) fn.fn_blocks;

  (* Run graph-coloring register allocator (14 GPRs + 16 NEON Q regs, coalescing + call-site splitting) *)
  let tregs : Regalloc.target_regs = {
    gpr_callee = [19; 20; 21; 22; 23; 24; 25; 26; 27; 28]; (* x19..x28 *)
    gpr_caller = [12; 13; 14; 15];                         (* x12..x15 *)
    vec_caller = [16; 17; 18; 19; 20; 21; 22; 23; 24; 25; 26; 27; 28; 29; 30; 31]; (* v16..v31 *)
    allow_b256 = false;
  } in
  let ra = Regalloc.allocate tregs fn in
  let callee_slots = List.map (fun r -> (r, alloc_slot 8 8)) ra.used_gpr_callee in

  let frame_size = (!cur_sp + !max_out_stack + 15) land (lnot 15) in

  (* Prologue *)
  stp_x29_x30_pre a;
  mov_sp_x a x29 sp;
  sub_sp_any a frame_size;
  List.iter (fun (r, disp) -> lea_base_disp a x11 x29 disp; str_x_0 a r x11) callee_slots;

  let slot v = Hashtbl.find slots v in
  let vty v = Hashtbl.find fn.fn_vregs v in

  let load_w rt v =
    match Hashtbl.find_opt ra.gpr_reg v with
    | Some r -> if rt <> r then mov_w a rt r
    | None -> lea_base_disp a x11 x29 (slot v); ldr_w_0 a rt x11
  in
  let store_w v rt =
    match Hashtbl.find_opt ra.gpr_reg v with
    | Some r -> if r <> rt then mov_w a r rt
    | None -> lea_base_disp a x11 x29 (slot v); str_w_0 a rt x11
  in
  let load_x rt v =
    match Hashtbl.find_opt ra.gpr_reg v with
    | Some r -> if rt <> r then mov_x a rt r
    | None -> lea_base_disp a x11 x29 (slot v); ldr_x_0 a rt x11
  in
  let store_x v rt =
    match Hashtbl.find_opt ra.gpr_reg v with
    | Some r -> if r <> rt then mov_x a r rt
    | None -> lea_base_disp a x11 x29 (slot v); str_x_0 a rt x11
  in
  let load_q vt v =
    match Hashtbl.find_opt ra.vec_reg v with
    | Some r -> if vt <> r then orr_16b a vt r r
    | None -> lea_base_disp a x11 x29 (slot v); ldr_q_0 a vt x11
  in
  let store_q v vt =
    match Hashtbl.find_opt ra.vec_reg v with
    | Some r -> if r <> vt then orr_16b a r vt vt
    | None -> lea_base_disp a x11 x29 (slot v); str_q_0 a vt x11
  in

  let copy_mem ~dst_base ~dst_disp ~src_base ~src_disp sz =
    let off = ref 0 in
    while !off + 8 <= sz do
      lea_base_disp a x10 src_base (src_disp + !off); ldr_x_0 a x9 x10;
      lea_base_disp a x10 dst_base (dst_disp + !off); str_x_0 a x9 x10;
      off := !off + 8
    done;
    while !off + 4 <= sz do
      lea_base_disp a x10 src_base (src_disp + !off); ldr_w_0 a x9 x10;
      lea_base_disp a x10 dst_base (dst_disp + !off); str_w_0 a x9 x10;
      off := !off + 4
    done
  in

  (* Save AAPCS64 incoming args *)
  if has_sret then begin
    lea_base_disp a x11 x29 sret_slot; str_x_0 a x8 x11
  end;
  let gpr_idx = ref 0 in
  let vec_idx = ref 0 in
  let stack_arg_off = ref 16 in
  List.iteri (fun i (_, pt) ->
    let disp = slot i in
    match pt with
    | TI32 ->
      if !gpr_idx < 8 then begin
        store_w i !gpr_idx; incr gpr_idx
      end else begin
        lea_base_disp a x11 x29 !stack_arg_off; ldr_w_0 a x9 x11;
        store_w i x9;
        stack_arg_off := !stack_arg_off + 8
      end
    | TI64 | TPtr ->
      if !gpr_idx < 8 then begin
        store_x i !gpr_idx; incr gpr_idx
      end else begin
        lea_base_disp a x11 x29 !stack_arg_off; ldr_x_0 a x9 x11;
        store_x i x9;
        stack_arg_off := !stack_arg_off + 8
      end
    | TVoid -> ()
    | TB256 ->
      if !vec_idx + 1 < 8 then begin
        lea_base_disp a x11 x29 disp; str_q_0 a !vec_idx x11;
        lea_base_disp a x11 x29 (disp + 16); str_q_0 a (!vec_idx + 1) x11;
        vec_idx := !vec_idx + 2
      end else begin
        copy_mem ~dst_base:x29 ~dst_disp:disp ~src_base:x29 ~src_disp:!stack_arg_off 32;
        stack_arg_off := !stack_arg_off + 32
      end
    | TV16 | TV32 ->
      if !vec_idx < 8 then begin
        store_q i !vec_idx; incr vec_idx
      end else begin
        lea_base_disp a x11 x29 !stack_arg_off; ldr_q_0 a 0 x11;
        store_q i 0;
        stack_arg_off := !stack_arg_off + 16
      end
    | TStruct _ ->
      let sz = ty_size structs pt in
      if sz <= 8 && !gpr_idx < 8 then begin
        lea_base_disp a x11 x29 disp; str_x_0 a !gpr_idx x11; incr gpr_idx
      end else if sz > 8 && sz <= 16 && !gpr_idx + 1 < 8 then begin
        lea_base_disp a x11 x29 disp; str_x_0 a !gpr_idx x11;
        lea_base_disp a x11 x29 (disp + 8); str_x_0 a (!gpr_idx + 1) x11;
        gpr_idx := !gpr_idx + 2
      end else begin
        (* AAPCS64: >16B composite passed by pointer in GPR or on stack *)
        if !gpr_idx < 8 then begin
          copy_mem ~dst_base:x29 ~dst_disp:disp ~src_base:!gpr_idx ~src_disp:0 sz;
          incr gpr_idx
        end else begin
          lea_base_disp a x11 x29 !stack_arg_off; ldr_x_0 a x11 x11;
          copy_mem ~dst_base:x29 ~dst_disp:disp ~src_base:x11 ~src_disp:0 sz;
          stack_arg_off := !stack_arg_off + 8
        end
      end
  ) fn.fn_params;

  let blk_lbls = Hashtbl.create (List.length fn.fn_blocks + 2) in
  List.iter (fun b -> Hashtbl.add blk_lbls b.b_label (fresh_lbl a)) fn.fn_blocks;

  let emit_instr = function
    | IConstI32 (dst, imm) -> mov_w_imm32 a x0 imm; store_w dst x0
    | IConstI64 (dst, imm) -> mov_x_imm64 a x0 imm; store_x dst x0
    | ILeaSym (dst, sym) -> adrp_add_sym a x0 (".L_" ^ sym); store_x dst x0
    | IAlloca (dst, _) -> lea_base_disp a x0 x29 (Hashtbl.find alloca_slots dst); store_x dst x0
    | IMov (dst, src) ->
      let t = vty dst in
      (match t with
       | TVoid -> ()
       | TI32 ->
         (match Hashtbl.find_opt ra.gpr_reg dst, Hashtbl.find_opt ra.gpr_reg src with
          | Some rd, Some rs -> if rd <> rs then mov_w a rd rs
          | Some rd, None -> load_w rd src
          | None, Some rs -> store_w dst rs
          | None, None -> load_w x0 src; store_w dst x0)
       | TI64 | TPtr ->
         (match Hashtbl.find_opt ra.gpr_reg dst, Hashtbl.find_opt ra.gpr_reg src with
          | Some rd, Some rs -> if rd <> rs then mov_x a rd rs
          | Some rd, None -> load_x rd src
          | None, Some rs -> store_x dst rs
          | None, None -> load_x x0 src; store_x dst x0)
       | TV16 | TV32 ->
         (match Hashtbl.find_opt ra.vec_reg dst, Hashtbl.find_opt ra.vec_reg src with
          | Some rd, Some rs -> if rd <> rs then orr_16b a rd rs rs
          | Some rd, None -> load_q rd src
          | None, Some rs -> store_q dst rs
          | None, None -> load_q 0 src; store_q dst 0)
       | TB256 -> copy_mem ~dst_base:x29 ~dst_disp:(slot dst) ~src_base:x29 ~src_disp:(slot src) 32
       | TStruct _ -> copy_mem ~dst_base:x29 ~dst_disp:(slot dst) ~src_base:x29 ~src_disp:(slot src) (ty_size structs t))
    | II32ToI64S (dst, src) -> load_w x0 src; sxtw a x0 x0; store_x dst x0
    | II32ToI64Z (dst, src) -> load_w x0 src; store_x dst x0
    | II64ToI32 (dst, src) -> load_w x0 src; store_w dst x0
    | IBinop64 (dst, op, va, vb) ->
      load_x x0 va; load_x x1 vb;
      (match op with
       | B64Add  -> add_x_x a x0 x0 x1; store_x dst x0
       | B64Sub  -> sub_x_x a x0 x0 x1; store_x dst x0
       | B64Mul  -> mul_x a x0 x0 x1; store_x dst x0
       | B64And  -> and_x a x0 x0 x1; store_x dst x0
       | B64Or   -> orr_x a x0 x0 x1; store_x dst x0
       | B64Xor  -> eor_x a x0 x0 x1; store_x dst x0
       | B64Shl  -> lslv_x a x0 x0 x1; store_x dst x0
       | B64Shr  -> lsrv_x a x0 x0 x1; store_x dst x0
       | B64UDiv -> udiv_x a x0 x0 x1; store_x dst x0
       | B64URem -> udiv_x a x2 x0 x1; msub_x a x0 x2 x1 x0; store_x dst x0
       | B64CmpEq  -> cmp_x a x0 x1; cset_w a x0 0; store_w dst x0
       | B64CmpNe  -> cmp_x a x0 x1; cset_w a x0 1; store_w dst x0
       | B64CmpULt -> cmp_x a x0 x1; cset_w a x0 3; store_w dst x0
       | B64CmpULe -> cmp_x a x0 x1; cset_w a x0 9; store_w dst x0
       | B64CmpUGt -> cmp_x a x0 x1; cset_w a x0 8; store_w dst x0
       | B64CmpUGe -> cmp_x a x0 x1; cset_w a x0 2; store_w dst x0)
    | IPtrAdd (dst, bp, off) -> load_x x0 bp; load_x x1 off; add_x_x a x0 x0 x1; store_x dst x0
    | ILoad (dst, w, ptr, disp) ->
      load_x x9 ptr; lea_base_disp a x9 x9 disp;
      (match w with
       | WU8  -> ldrb_w_0 a x0 x9; store_w dst x0
       | WI8  -> ldrsb_w_0 a x0 x9; store_w dst x0
       | WU16 -> ldrh_w_0 a x0 x9; store_w dst x0
       | WI16 -> ldrsh_w_0 a x0 x9; store_w dst x0
       | WI32 -> ldr_w_0 a x0 x9; store_w dst x0
       | WI64 -> ldr_x_0 a x0 x9; store_x dst x0)
    | IStore (w, ptr, disp, v) ->
      load_x x9 ptr; lea_base_disp a x9 x9 disp;
      (match w with
       | WU8 | WI8   -> load_w x0 v; strb_w_0 a x0 x9
       | WU16 | WI16 -> load_w x0 v; strh_w_0 a x0 x9
       | WI32        -> load_w x0 v; str_w_0 a x0 x9
       | WI64        -> load_x x0 v; str_x_0 a x0 x9)
    | IUnop (dst, op, src) ->
      load_w x0 src;
      (match op with
       | UNeg -> neg_w a x0 x0
       | UNotBool -> cmp_w a x0 xzr; cset_w a x0 0
       | UAbs -> bl_sym a "ptlf_ext_abs"
       | UZToNat -> bl_sym a "ptlf_ext_z_to_nat");
      store_w dst x0
    | IBinop (dst, op, va, vb) ->
      load_w x0 va; load_w x1 vb;
      (match op with
       | BAdd | BU32Add -> add_w a x0 x0 x1
       | BSub | BU32Sub -> sub_w a x0 x0 x1
       | BMul | BU32Mul -> mul_w a x0 x0 x1
       | BAnd -> and_w a x0 x0 x1
       | BOr  -> orr_w a x0 x0 x1
       | BXor -> eor_w a x0 x0 x1
       | BMin -> cmp_w a x0 x1; csel_w a x0 x0 x1 11
       | BMax -> cmp_w a x0 x1; csel_w a x0 x0 x1 12
       | BCmpEq -> cmp_w a x0 x1; cset_w a x0 0
       | BCmpNe -> cmp_w a x0 x1; cset_w a x0 1
       | BCmpLt -> cmp_w a x0 x1; cset_w a x0 11
       | BCmpLe -> cmp_w a x0 x1; cset_w a x0 13
       | BCmpGt -> cmp_w a x0 x1; cset_w a x0 12
       | BCmpGe -> cmp_w a x0 x1; cset_w a x0 10
       | BZDiv    -> bl_sym a "ptlf_ext_zdiv"
       | BZMod    -> bl_sym a "ptlf_ext_zmod"
       | BZPow    -> bl_sym a "ptlf_ext_zpow"
       | BAsr     -> bl_sym a "ptlf_ext_asr"
       | BLsl     -> bl_sym a "ptlf_ext_lsl"
       | BTestBit -> bl_sym a "ptlf_ext_testbit"
       | BU32Shr  -> bl_sym a "ptlf_ext_u32_shr"
       | BU32Div  -> bl_sym a "ptlf_ext_u32_div"
       | BU32Mod  -> bl_sym a "ptlf_ext_u32_mod");
      store_w dst x0
    | INth (dst, idx, sym, len, def) ->
      load_w x0 idx; adrp_add_sym a x1 (".L_" ^ sym); mov_w_imm32 a x2 len; load_w x3 def;
      bl_sym a "ptlf_ext_nth"; store_w dst x0
    | IStructMake (dst, sname, fvals) ->
      let sd = Hashtbl.find structs sname in
      let dst_disp = slot dst in
      List.iteri (fun i fv ->
        let (_, ft) = List.nth sd.sd_fields i in
        let foff = field_offset structs sname i in
        match ft with
        | TI32 -> load_w x0 fv; lea_base_disp a x11 x29 (dst_disp + foff); str_w_0 a x0 x11
        | TI64 | TPtr -> load_x x0 fv; lea_base_disp a x11 x29 (dst_disp + foff); str_x_0 a x0 x11
        | TV16 | TV32 -> load_q 0 fv; lea_base_disp a x11 x29 (dst_disp + foff); str_q_0 a 0 x11
        | _ -> copy_mem ~dst_base:x29 ~dst_disp:(dst_disp + foff) ~src_base:x29 ~src_disp:(slot fv) (ty_size structs ft)
      ) fvals
    | IStructGet (dst, src, sname, fidx) ->
      let sd = Hashtbl.find structs sname in
      let (_, ft) = List.nth sd.sd_fields fidx in
      let foff = field_offset structs sname fidx in
      (match ft with
       | TI32 -> lea_base_disp a x11 x29 (slot src + foff); ldr_w_0 a x0 x11; store_w dst x0
       | TI64 | TPtr -> lea_base_disp a x11 x29 (slot src + foff); ldr_x_0 a x0 x11; store_x dst x0
       | TV16 | TV32 -> lea_base_disp a x11 x29 (slot src + foff); ldr_q_0 a 0 x11; store_q dst 0
       | _ -> copy_mem ~dst_base:x29 ~dst_disp:(slot dst) ~src_base:x29 ~src_disp:(slot src + foff) (ty_size structs ft))
    | ICall (dst, callee, args) ->
      let dst_t = vty dst in
      let dst_sz = ty_size structs dst_t in
      let call_sret = match dst_t with TStruct _ when dst_sz > 16 -> true | _ -> false in
      if call_sret then lea_base_disp a x8 x29 (slot dst);
      let g = ref 0 and v = ref 0 and st = ref 0 in
      List.iter (fun av ->
        let at = vty av in
        match at with
        | TI32 ->
          if !g < 8 then begin load_w !g av; incr g end
          else begin load_w x9 av; lea_base_disp a x10 sp !st; str_w_0 a x9 x10; st := !st + 8 end
        | TI64 | TPtr ->
          if !g < 8 then begin load_x !g av; incr g end
          else begin load_x x9 av; lea_base_disp a x10 sp !st; str_x_0 a x9 x10; st := !st + 8 end
        | TVoid -> ()
        | TB256 ->
          if !v + 1 < 8 then begin
            lea_base_disp a x11 x29 (slot av); ldr_q_0 a !v x11;
            lea_base_disp a x11 x29 (slot av + 16); ldr_q_0 a (!v + 1) x11;
            v := !v + 2
          end else begin
            copy_mem ~dst_base:sp ~dst_disp:!st ~src_base:x29 ~src_disp:(slot av) 32;
            st := !st + 32
          end
        | TV16 | TV32 ->
          if !v < 8 then begin load_q !v av; incr v end
          else begin load_q 8 av; lea_base_disp a x10 sp !st; str_q_0 a 8 x10; st := !st + 16 end
        | TStruct _ ->
          let asz = ty_size structs at in
          if asz <= 8 && !g < 8 then begin
            load_x !g av; incr g
          end else if asz > 8 && asz <= 16 && !g + 1 < 8 then begin
            lea_base_disp a x11 x29 (slot av); ldr_x_0 a !g x11;
            lea_base_disp a x11 x29 (slot av + 8); ldr_x_0 a (!g + 1) x11;
            g := !g + 2
          end else begin
            lea_base_disp a x9 x29 (slot av);
            if !g < 8 then begin mov_x a !g x9; incr g end
            else begin lea_base_disp a x10 sp !st; str_x_0 a x9 x10; st := !st + 8 end
          end
      ) args;
      bl_sym a callee;
      (match dst_t with
       | TVoid -> ()
       | TI32 -> store_w dst x0
       | TI64 | TPtr -> store_x dst x0
       | TV16 | TV32 -> store_q dst 0
       | TB256 ->
         lea_base_disp a x11 x29 (slot dst); str_q_0 a 0 x11;
         lea_base_disp a x11 x29 (slot dst + 16); str_q_0 a 1 x11
       | TStruct _ ->
         if call_sret then ()
         else if dst_sz <= 8 then store_x dst x0
         else begin
           lea_base_disp a x11 x29 (slot dst); str_x_0 a x0 x11;
           lea_base_disp a x11 x29 (slot dst + 8); str_x_0 a x1 x11
         end)
    | ICallVoid (callee, args) ->
      let g = ref 0 and v = ref 0 and st = ref 0 in
      List.iter (fun av ->
        let at = vty av in
        match at with
        | TVoid -> ()
        | TI32 ->
          if !g < 8 then begin load_w !g av; incr g end
          else begin load_w x9 av; lea_base_disp a x10 sp !st; str_w_0 a x9 x10; st := !st + 8 end
        | TI64 | TPtr ->
          if !g < 8 then begin load_x !g av; incr g end
          else begin load_x x9 av; lea_base_disp a x10 sp !st; str_x_0 a x9 x10; st := !st + 8 end
        | TB256 ->
          if !v + 1 < 8 then begin
            lea_base_disp a x11 x29 (slot av); ldr_q_0 a !v x11;
            lea_base_disp a x11 x29 (slot av + 16); ldr_q_0 a (!v + 1) x11;
            v := !v + 2
          end else begin
            copy_mem ~dst_base:sp ~dst_disp:!st ~src_base:x29 ~src_disp:(slot av) 32;
            st := !st + 32
          end
        | TV16 | TV32 ->
          if !v < 8 then begin load_q !v av; incr v end
          else begin load_q 8 av; lea_base_disp a x10 sp !st; str_q_0 a 8 x10; st := !st + 16 end
        | TStruct _ ->
          let asz = ty_size structs at in
          if asz <= 8 && !g < 8 then begin load_x !g av; incr g end
          else if asz > 8 && asz <= 16 && !g + 1 < 8 then begin
            lea_base_disp a x11 x29 (slot av); ldr_x_0 a !g x11;
            lea_base_disp a x11 x29 (slot av + 8); ldr_x_0 a (!g + 1) x11;
            g := !g + 2
          end else begin
            lea_base_disp a x9 x29 (slot av);
            if !g < 8 then begin mov_x a !g x9; incr g end
            else begin lea_base_disp a x10 sp !st; str_x_0 a x9 x10; st := !st + 8 end
          end
      ) args;
      bl_sym a callee
    | IV16Op (dst, op, args) ->
      (match op, args with
       | V16Set1, [s] -> load_w x0 s; dup_8h_w a 0 x0; store_q dst 0
       | V16AbsS16, [x] -> load_q 0 x; abs_8h a 0 0; store_q dst 0
       | V16LutLog1p, [x] ->
         load_q 0 x; adrp_add_sym a x0 ".L_ptlf_ext_tbl_p16_log1p_lut_vals";
         bl_sym a "ptlf_mc_v16_lut_tbl"; store_q dst 0
       | V16LutLog1m, [x] ->
         load_q 0 x; adrp_add_sym a x0 ".L_ptlf_ext_tbl_p16_log1m_lut_vals";
         bl_sym a "ptlf_mc_v16_lut_tbl"; store_q dst 0
       | _, [x; y] ->
         load_q 0 x; load_q 1 y;
         (match op with
          | V16And       -> and_16b a 0 0 1
          | V16Or        -> orr_16b a 0 0 1
          | V16Xor       -> eor_16b a 0 0 1
          | V16AndNot    -> bic_16b a 0 1 0 (* ~a & b *)
          | V16AddsU16   -> uqadd_8h a 0 0 1
          | V16SubsU16   -> uqsub_8h a 0 0 1
          | V16MinU16    -> umin_8h a 0 0 1
          | V16MaxU16    -> umax_8h a 0 0 1
          | V16Add       -> add_8h a 0 0 1
          | V16Sub       -> sub_8h a 0 0 1
          | V16MulLo     -> mul_8h a 0 0 1
          | V16MulHiU16  -> umull_4s a 2 0 1; umull2_4s a 3 0 1; uzp2_8h a 0 2 3
          | V16MulHrsS16 -> sqrdmulh_8h a 0 0 1
          | V16SignS16   ->
            cmeq_8h_z a 2 1;  (* v2 = (b == 0) *)
            cmlt_8h_z a 3 1;  (* v3 = (b < 0) *)
            neg_8h a 4 0;     (* v4 = -a *)
            bsl_16b a 3 4 0;  (* v3 = (b < 0) ? -a : a *)
            bic_16b a 0 3 2   (* v0 = (b == 0) ? 0 : v3 *)
          | V16CmpEq     -> cmeq_8h a 0 0 1
          | V16CmpGtS    -> cmgt_8h a 0 0 1
          | _ -> assert false);
         store_q dst 0
       | _ -> failwith "bad IV16Op arity")
    | IV16Imm (dst, op, x, imm) ->
      load_q 0 x;
      (match op with V16Slli -> shl_8h_imm a 0 0 imm | V16Srli -> ushr_8h_imm a 0 0 imm);
      store_q dst 0
    | IV16Lanes dst -> mov_x_imm64 a x0 8L; store_x dst x0
    | IV16LoadU (dst, ptr) -> load_x x9 ptr; ldr_q_0 a 0 x9; store_q dst 0
    | IV16LoadU8 (dst, ptr) -> load_x x9 ptr; ldr_d_0 a 0 x9; uxtl_8h_8b a 0 0; store_q dst 0
    | IV16StoreU (ptr, src) -> load_x x9 ptr; load_q 0 src; str_q_0 a 0 x9
    | IV16HMaxU16 (dst, src) -> load_q 0 src; umaxv_h_8h a 0 0; umov_w_h a x0 0 0; store_w dst x0
    | IV32Op (dst, op, args) ->
      (match op, args with
       | V32Set1, [s] -> load_w x0 s; dup_4s_w a 0 x0; store_q dst 0
       | V32Abs, [x] -> load_q 0 x; abs_4s a 0 0; store_q dst 0
       | V32Select, [m; x; y] ->
         load_q 2 m; load_q 1 x; load_q 0 y;
         cmeq_4s_z a 2 2;
         not_16b a 2 2; (* nz = (m != 0) *)
         bsl_16b a 2 1 0;
         store_q dst 2
       | _, [x; y] ->
         load_q 0 x; load_q 1 y;
         (match op with
          | V32Add | V32UAdd -> add_4s a 0 0 1
          | V32Sub   -> sub_4s a 0 0 1
          | V32MulLo -> mul_4s a 0 0 1
          | V32And   -> and_16b a 0 0 1
          | V32Or    -> orr_16b a 0 0 1
          | V32Xor   -> eor_16b a 0 0 1
          | V32Min   -> smin_4s a 0 0 1
          | V32Max   -> smax_4s a 0 0 1
          | V32CmpEq -> cmeq_4s a 0 0 1
          | V32CmpGt -> cmgt_4s a 0 0 1
          | _ -> assert false);
         store_q dst 0
       | _ -> failwith "bad IV32Op arity")
    | IV32Imm (dst, op, x, imm) ->
      load_q 0 x;
      (match op with
       | V32Srai -> sshr_4s_imm a 0 0 imm
       | V32Srli -> ushr_4s_imm a 0 0 imm
       | V32Slli -> shl_4s_imm a 0 0 imm);
      store_q dst 0
    | IV32Lanes dst -> mov_x_imm64 a x0 4L; store_x dst x0
    | IV32LoadU (dst, ptr) -> load_x x9 ptr; ldr_q_0 a 0 x9; store_q dst 0
    | IV32StoreU (ptr, src) -> load_x x9 ptr; load_q 0 src; str_q_0 a 0 x9
    | IB8ShiftImm (dst, op, x, imm) ->
      lea_base_disp a x11 x29 (slot x); ldr_q_0 a 0 x11;
      lea_base_disp a x11 x29 (slot x + 16); ldr_q_0 a 1 x11;
      (match op with
       | V32Srai -> sshr_4s_imm a 0 0 imm; sshr_4s_imm a 1 1 imm
       | V32Srli -> ushr_4s_imm a 0 0 imm; ushr_4s_imm a 1 1 imm
       | V32Slli -> shl_4s_imm a 0 0 imm; shl_4s_imm a 1 1 imm);
      lea_base_disp a x11 x29 (slot dst); str_q_0 a 0 x11;
      lea_base_disp a x11 x29 (slot dst + 16); str_q_0 a 1 x11
    | IB256LoadU (dst, ptr) ->
      load_x x9 ptr; ldr_q_0 a 0 x9; lea_base_disp a x9 x9 16; ldr_q_0 a 1 x9;
      lea_base_disp a x11 x29 (slot dst); str_q_0 a 0 x11;
      lea_base_disp a x11 x29 (slot dst + 16); str_q_0 a 1 x11
    | IB256StoreU (ptr, src) ->
      lea_base_disp a x11 x29 (slot src); ldr_q_0 a 0 x11;
      lea_base_disp a x11 x29 (slot src + 16); ldr_q_0 a 1 x11;
      load_x x9 ptr; str_q_0 a 0 x9; lea_base_disp a x9 x9 16; str_q_0 a 1 x9
  in

  let emit_epilogue () =
    List.iter (fun (r, disp) -> lea_base_disp a x11 x29 disp; ldr_x_0 a r x11) callee_slots;
    mov_sp_x a sp x29;
    ldp_x29_x30_post a;
    ret a
  in

  List.iteri (fun bi blk ->
    bind_lbl a (Hashtbl.find blk_lbls blk.b_label);
    List.iteri (fun ii ins ->
      let g_saves = match Hashtbl.find_opt ra.call_save_gpr (bi, ii) with Some l -> l | None -> [] in
      let v_saves = match Hashtbl.find_opt ra.call_save_vec (bi, ii) with Some l -> l | None -> [] in
      List.iter (fun (v, r) ->
        lea_base_disp a x11 x29 (slot v);
        match vty v with
        | TI32 -> str_w_0 a r x11
        | _ -> str_x_0 a r x11
      ) g_saves;
      List.iter (fun (v, r) -> lea_base_disp a x11 x29 (slot v); str_q_0 a r x11) v_saves;
      emit_instr ins;
      List.iter (fun (v, r) ->
        lea_base_disp a x11 x29 (slot v);
        match vty v with
        | TI32 -> ldr_w_0 a r x11
        | _ -> ldr_x_0 a r x11
      ) g_saves;
      List.iter (fun (v, r) -> lea_base_disp a x11 x29 (slot v); ldr_q_0 a r x11) v_saves
    ) blk.b_instrs;
    match blk.b_term with
    | TJmp l -> b_lbl a (Hashtbl.find blk_lbls l)
    | TBr (cond, lt, lf) ->
      load_w x0 cond;
      cmp_w a x0 xzr;
      bcond_lbl a 1 (Hashtbl.find blk_lbls lt); (* b.ne -> then *)
      b_lbl a (Hashtbl.find blk_lbls lf)
    | TRetVoid ->
      emit_epilogue ()
    | TRet rv ->
      (match fn.fn_ret with
       | TVoid -> ()
       | TI32 -> load_w x0 rv
       | TI64 | TPtr -> load_x x0 rv
       | TV16 | TV32 -> load_q 0 rv
       | TB256 ->
         lea_base_disp a x11 x29 (slot rv); ldr_q_0 a 0 x11;
         lea_base_disp a x11 x29 (slot rv + 16); ldr_q_0 a 1 x11
       | TStruct _ ->
         if has_sret then begin
           lea_base_disp a x11 x29 sret_slot; ldr_x_0 a x8 x11;
           copy_mem ~dst_base:x8 ~dst_disp:0 ~src_base:x29 ~src_disp:(slot rv) ret_sz
         end else if ret_sz <= 8 then begin
           load_x x0 rv
         end else begin
           lea_base_disp a x11 x29 (slot rv); ldr_x_0 a x0 x11;
           lea_base_disp a x11 x29 (slot rv + 8); ldr_x_0 a x1 x11
         end);
      emit_epilogue ()
  ) fn.fn_blocks;

  let end_off = cur_off a in
  { s_name = fn.fn_name; s_sec = SecText; s_bind = BindGlobal;
    s_type = TypeFunc; s_value = start_off; s_size = end_off - start_off }

(* ---- Fast zero-spill register-allocated AArch64 NEON hot kernels ---- *)
(* Only caller-saved SIMD regs v0..v7 and v16..v23 are used (v8..v15 untouched). *)
let emit_fast_hot_fn (isa : aarch64_isa) (a : asm) (name : string) : sym option =
  let x13 = 13 and x14 = 14 and x15 = 15 in
  let finish start_off =
    let end_off = cur_off a in
    Some { s_name = name; s_sec = SecText; s_bind = BindGlobal;
           s_type = TypeFunc; s_value = start_off; s_size = end_off - start_off }
  in
  let emit_scalar_p16_mul ~dst ~r1 ~r2 =
    let l_zero = fresh_lbl a and l_done = fresh_lbl a in
    mov_w_imm32 a x12 32767;
    and_w a x9 r1 x12;
    cmp_w_imm a x9 0;
    bcond_lbl a 0 l_zero;
    and_w a x10 r2 x12;
    cmp_w_imm a x10 0;
    bcond_lbl a 0 l_zero;
    add_w a x9 x9 x10;
    mov_w_imm32 a x11 16384;
    sub_w a x9 x9 x11;
    mov_w_imm32 a x11 1;
    cmp_w a x9 x11;
    csel_w a x9 x11 x9 11; (* LT -> 1 *)
    cmp_w a x9 x12;
    csel_w a x9 x12 x9 12; (* GT -> 32767 *)
    eor_w a x10 r1 r2;
    mov_w_imm32 a x11 32768;
    and_w a x10 x10 x11;
    orr_w a dst x9 x10;
    b_lbl a l_done;
    bind_lbl a l_zero;
    mov_w_imm32 a dst 0;
    bind_lbl a l_done
  in
  match name with
  | "p16_mul" | "ptlf_ext_p16_mul_z" ->
    let start_off = cur_off a in
    emit_scalar_p16_mul ~dst:x0 ~r1:x0 ~r2:x1;
    ret a;
    finish start_off

  | "ptlf_ext_m_msb32" ->
    let start_off = cur_off a in
    let l_zero = fresh_lbl a in
    cmp_w_imm a x0 0;
    bcond_lbl a 13 l_zero; (* LE *)
    clz_w a x9 x0;
    mov_w_imm32 a x10 31;
    sub_w a x0 x10 x9;
    ret a;
    bind_lbl a l_zero;
    mov_w_imm32 a x0 0;
    ret a;
    finish start_off

  | "p16_sum_n" ->
    let start_off = cur_off a in
    stp_x29_x30_pre a;
    bl_sym a "ptlf_p16_sum_n_vec";
    ldp_x29_x30_post a;
    ret a;
    finish start_off

  | "p16_sum_block256" ->
    let start_off = cur_off a in
    stp_x29_x30_pre a;
    bl_sym a "ptlf_p16_sum_block256_vec";
    ldp_x29_x30_post a;
    ret a;
    finish start_off

  | "ptlf_p16_max_r_vec_simd" ->
    (* uint16_t ptlf_p16_max_r_vec_simd(const uint16_t * v [x0], size_t n [x1]) *)
    let start_off = cur_off a in
    let l_vloop = fresh_lbl a and l_vdone = fresh_lbl a
    and l_sloop = fresh_lbl a and l_sdone = fresh_lbl a in
    mov_w_imm32 a x9 0;
    dup_8h_w a 0 x9;     (* v0 = 0 *)
    mov_w_imm32 a x10 32767;
    dup_8h_w a 1 x10;    (* v1 = 0x7fff *)
    bind_lbl a l_vloop;
    cmp_x_imm a x1 8;
    bcond_lbl a 3 l_vdone; (* CC/LO: unsigned < 8 *)
    ldr_q_0 a 2 x0;
    and_16b a 2 2 1;
    umax_8h a 0 0 2;
    add_x_imm a x0 x0 16;
    sub_x_imm a x1 x1 8;
    b_lbl a l_vloop;
    bind_lbl a l_vdone;
    umaxv_h_8h a 0 0;
    umov_w_h a x9 0 0; (* w9 = hmax *)
    bind_lbl a l_sloop;
    cmp_x_imm a x1 0;
    bcond_lbl a 0 l_sdone;
    ldrh_w_0 a x11 x0;
    and_w a x11 x11 x10;
    cmp_w a x9 x11;
    csel_w a x9 x11 x9 3; (* LO: w9 < w11 -> w11 *)
    add_x_imm a x0 x0 2;
    sub_x_imm a x1 x1 1;
    b_lbl a l_sloop;
    bind_lbl a l_sdone;
    mov_w a x0 x9;
    ret a;
    finish start_off

  | "ptlf_p16_mul_vec" ->
    (* void ptlf_p16_mul_vec(uint16_t * dst [x0], const uint16_t * a [x1], const uint16_t * b [x2], size_t n [x3]) *)
    let start_off = cur_off a in
    let l_vloop = fresh_lbl a and l_vdone = fresh_lbl a
    and l_sloop = fresh_lbl a and l_sdone = fresh_lbl a in
    mov_w_imm32 a x9 32767; dup_8h_w a 16 x9; (* v16 = 0x7fff *)
    mov_w_imm32 a x9 32768; dup_8h_w a 17 x9; (* v17 = 0x8000 *)
    mov_w_imm32 a x9 16384; dup_8h_w a 18 x9; (* v18 = 16384 *)
    mov_w_imm32 a x9 1;     dup_8h_w a 19 x9; (* v19 = 1 *)
    bind_lbl a l_vloop;
    cmp_x_imm a x3 8;
    bcond_lbl a 3 l_vdone;
    ldr_q_0 a 0 x1;
    ldr_q_0 a 1 x2;
    and_16b a 2 0 16;   (* ra *)
    and_16b a 3 1 16;   (* rb *)
    uqadd_8h a 4 2 3;
    uqsub_8h a 4 4 18;
    umax_8h a 4 4 19;
    umin_8h a 4 4 16;
    eor_16b a 5 0 1;
    and_16b a 5 5 17;   (* s *)
    orr_16b a 4 4 5;
    cmeq_8h_z a 6 2;
    cmeq_8h_z a 7 3;
    orr_16b a 6 6 7;
    bic_16b a 0 4 6;
    str_q_0 a 0 x0;
    add_x_imm a x0 x0 16;
    add_x_imm a x1 x1 16;
    add_x_imm a x2 x2 16;
    sub_x_imm a x3 x3 8;
    b_lbl a l_vloop;
    bind_lbl a l_vdone;
    bind_lbl a l_sloop;
    cmp_x_imm a x3 0;
    bcond_lbl a 0 l_sdone;
    ldrh_w_0 a x13 x1;
    ldrh_w_0 a x14 x2;
    emit_scalar_p16_mul ~dst:x15 ~r1:x13 ~r2:x14;
    strh_w_0 a x15 x0;
    add_x_imm a x0 x0 2;
    add_x_imm a x1 x1 2;
    add_x_imm a x2 x2 2;
    sub_x_imm a x3 x3 1;
    b_lbl a l_sloop;
    bind_lbl a l_sdone;
    ret a;
    finish start_off

  | "ptlf_p16_mul_scalar_vec" ->
    (* void ptlf_p16_mul_scalar_vec(uint16_t * dst [x0], const uint16_t * a [x1], uint16_t s [w2], size_t n [x3]) *)
    let start_off = cur_off a in
    let l_vloop = fresh_lbl a and l_vdone = fresh_lbl a
    and l_sloop = fresh_lbl a and l_sdone = fresh_lbl a in
    dup_8h_w a 1 x2;                          (* v1 = s *)
    mov_w_imm32 a x9 32767; dup_8h_w a 16 x9; (* v16 = 0x7fff *)
    mov_w_imm32 a x9 32768; dup_8h_w a 17 x9; (* v17 = 0x8000 *)
    mov_w_imm32 a x9 16384; dup_8h_w a 18 x9; (* v18 = 16384 *)
    mov_w_imm32 a x9 1;     dup_8h_w a 19 x9; (* v19 = 1 *)
    and_16b a 3 1 16;                         (* v3 = rb *)
    cmeq_8h_z a 7 3;                          (* v7 = (rb == 0) *)
    bind_lbl a l_vloop;
    cmp_x_imm a x3 8;
    bcond_lbl a 3 l_vdone;
    ldr_q_0 a 0 x1;
    and_16b a 2 0 16;   (* ra *)
    uqadd_8h a 4 2 3;
    uqsub_8h a 4 4 18;
    umax_8h a 4 4 19;
    umin_8h a 4 4 16;
    eor_16b a 5 0 1;
    and_16b a 5 5 17;
    orr_16b a 4 4 5;
    cmeq_8h_z a 6 2;
    orr_16b a 6 6 7;
    bic_16b a 0 4 6;
    str_q_0 a 0 x0;
    add_x_imm a x0 x0 16;
    add_x_imm a x1 x1 16;
    sub_x_imm a x3 x3 8;
    b_lbl a l_vloop;
    bind_lbl a l_vdone;
    bind_lbl a l_sloop;
    cmp_x_imm a x3 0;
    bcond_lbl a 0 l_sdone;
    ldrh_w_0 a x13 x1;
    mov_w a x14 x2;
    emit_scalar_p16_mul ~dst:x15 ~r1:x13 ~r2:x14;
    strh_w_0 a x15 x0;
    add_x_imm a x0 x0 2;
    add_x_imm a x1 x1 2;
    sub_x_imm a x3 x3 1;
    b_lbl a l_sloop;
    bind_lbl a l_sdone;
    ret a;
    finish start_off

  | "ptlf_m9_to_i8_block_simd" ->
    (* void ptlf_m9_to_i8_block_simd(int8_t * dst [x0], const int16_t * src [x1]) *)
    let start_off = cur_off a in
    movz_w a x9 127 0; dup_8h_w a 16 x9;
    movz_w a x9 255 0; dup_8h_w a 17 x9;
    movz_w a x9 1 0;   dup_8h_w a 18 x9;
    let conv_half v_dst v_src =
      abs_8h a 19 v_src;
      mul_8h a 19 19 16;
      add_8h a 19 19 17;
      ushr_8h_imm a 20 19 9;
      add_8h a 19 19 20;
      add_8h a 19 19 18;
      ushr_8h_imm a 19 19 9;
      neg_8h a 20 19;
      cmlt_8h_z a 21 v_src;
      mov_v16b a v_dst 21;
      bsl_16b a v_dst 20 19
    in
    ldr_q_imm a 0 x1 0;  conv_half 0 0;
    ldr_q_imm a 1 x1 1;  conv_half 1 1;
    sqxtn_8b_8h a 0 0;
    sqxtn2_16b_8h a 0 1;
    str_q_imm a 0 x0 0;
    ldr_q_imm a 2 x1 2;  conv_half 2 2;
    ldr_q_imm a 3 x1 3;  conv_half 3 3;
    sqxtn_8b_8h a 2 2;
    sqxtn2_16b_8h a 2 3;
    str_q_imm a 2 x0 1;
    ret a;
    finish start_off

  | "ptlf_q8_tile4x1_raw_i8_simd" ->
    (* void ptlf_q8_tile4x1_raw_i8_simd(int32_t out[4] [x0], const int8_t * wi8 [x1],
       const int16_t * wrel [x2], const int8_t * xi8 [x3], const int16_t * xrel [x4],
       size_t nb [x5], int sh_chunk [w6]) *)
    let start_off = cur_off a in
    let l_outer = fresh_lbl a and l_ge16 = fresh_lbl a and l_inner = fresh_lbl a and l_epi = fresh_lbl a in
    eor_16b a 0 0 0; eor_16b a 1 1 1; eor_16b a 2 2 2; eor_16b a 3 3 3;
    cmp_w_imm a 6 0;
    csel_w a 6 6 xzr 12;
    neg_w a 6 6;
    dup_4s_w a 20 6;
    bind_lbl a l_outer;
    cmp_x_imm a 5 0;
    bcond_lbl a 0 l_epi;
    movz_x a x9 16 0;
    cmp_x a 5 x9;
    bcond_lbl a 2 l_ge16;
    mov_x a x9 5;
    bind_lbl a l_ge16;
    sub_x_x a 5 5 x9;
    eor_16b a 16 16 16; eor_16b a 17 17 17; eor_16b a 18 18 18; eor_16b a 19 19 19;
    bind_lbl a l_inner;
    ldr_d_0 a 21 x2;
    ldrh_w_0 a x10 x4;
    dup_8h_w a 22 x10;
    sqrdmulh_8h a 21 21 22;
    sxtl_4s_4h a 21 21;
    ldr_q_imm a 22 x3 0;
    ldr_q_imm a 23 x3 1;
    for ri = 0 to 3 do
      ldr_q_imm a 24 x1 (ri * 2);
      ldr_q_imm a 25 x1 (ri * 2 + 1);
      (match isa with
       | NEON_I8MM ->
         eor_16b a 26 26 26;
         sdot_4s a 26 24 22;
         sdot_4s a 26 25 23
       | NEON ->
         smull_8h a 27 24 22;
         smlal2_8h a 27 24 22;
         saddlp_4s_8h a 26 27;
         smull_8h a 27 25 23;
         smlal2_8h a 27 25 23;
         saddlp_4s_8h a 27 27;
         add_4s a 26 26 27);
      dup_4s_elem a 27 21 ri;
      mul_4s a 26 26 27;
      add_4s a (16 + ri) (16 + ri) 26
    done;
    add_x_imm a x1 x1 128;
    add_x_imm a x2 x2 8;
    add_x_imm a x3 x3 32;
    add_x_imm a x4 x4 2;
    sub_x_imm a x9 x9 1;
    cmp_x_imm a x9 0;
    bcond_lbl a 1 l_inner;
    for ri = 0 to 3 do
      sshl_4s a (16 + ri) (16 + ri) 20;
      add_4s a ri ri (16 + ri)
    done;
    b_lbl a l_outer;
    bind_lbl a l_epi;
    for ri = 0 to 3 do
      sshr_4s_imm a ri ri 3;
      addv_s_4s a ri ri;
      umov_w_s a x10 ri 0;
      str_w_imm a x10 x0 ri
    done;
    ret a;
    finish start_off

  | "ptlf_q8_tile4x2_raw_i8_simd" ->
    (* void ptlf_q8_tile4x2_raw_i8_simd(int32_t out[2][4] [x0], const int8_t * wi8 [x1],
       const int16_t * wrel [x2], const int8_t * xi8_0 [x3], const int16_t * xrel_0 [x4],
       const int8_t * xi8_1 [x5], const int16_t * xrel_1 [x6], size_t nb [x7],
       int sh_chunk [[sp+0]]) *)
    let start_off = cur_off a in
    let l_outer = fresh_lbl a and l_ge16 = fresh_lbl a and l_inner = fresh_lbl a and l_epi = fresh_lbl a in
    for k = 0 to 7 do eor_16b a k k k done;
    ldr_w_0 a x10 sp;
    cmp_w_imm a x10 0;
    csel_w a x10 x10 xzr 12;
    neg_w a x10 x10;
    dup_4s_w a 31 x10;
    bind_lbl a l_outer;
    cmp_x_imm a 7 0;
    bcond_lbl a 0 l_epi;
    movz_x a x9 16 0;
    cmp_x a 7 x9;
    bcond_lbl a 2 l_ge16;
    mov_x a x9 7;
    bind_lbl a l_ge16;
    sub_x_x a 7 7 x9;
    for k = 0 to 7 do eor_16b a (16 + k) (16 + k) (16 + k) done;
    bind_lbl a l_inner;
    ldr_d_0 a 26 x2;
    ldrh_w_0 a x10 x4; dup_8h_w a 24 x10; sqrdmulh_8h a 24 26 24; sxtl_4s_4h a 24 24;
    ldrh_w_0 a x10 6;  dup_8h_w a 25 x10; sqrdmulh_8h a 25 26 25; sxtl_4s_4h a 25 25;
    ldr_q_imm a 26 x3 0; ldr_q_imm a 27 x3 1;
    for ri = 0 to 3 do
      (match isa with
       | NEON_I8MM ->
         ldr_q_imm a 30 x1 (ri * 2);
         eor_16b a 28 28 28;
         sdot_4s a 28 30 26;
         ldr_q_imm a 29 x1 (ri * 2 + 1);
         sdot_4s a 28 29 27;
         dup_4s_elem a 30 24 ri;
         mul_4s a 28 28 30;
         add_4s a (16 + ri) (16 + ri) 28
       | NEON ->
         ldr_q_imm a 30 x1 (ri * 2);
         smull_8h a 28 30 26; smlal2_8h a 28 30 26; saddlp_4s_8h a 28 28;
         ldr_q_imm a 30 x1 (ri * 2 + 1);
         smull_8h a 29 30 27; smlal2_8h a 29 30 27; saddlp_4s_8h a 29 29;
         add_4s a 28 28 29;
         dup_4s_elem a 30 24 ri;
         mul_4s a 28 28 30;
         add_4s a (16 + ri) (16 + ri) 28)
    done;
    ldr_q_imm a 26 5 0; ldr_q_imm a 27 5 1;
    for ri = 0 to 3 do
      (match isa with
       | NEON_I8MM ->
         ldr_q_imm a 30 x1 (ri * 2);
         eor_16b a 28 28 28;
         sdot_4s a 28 30 26;
         ldr_q_imm a 29 x1 (ri * 2 + 1);
         sdot_4s a 28 29 27;
         dup_4s_elem a 30 25 ri;
         mul_4s a 28 28 30;
         add_4s a (20 + ri) (20 + ri) 28
       | NEON ->
         ldr_q_imm a 30 x1 (ri * 2);
         smull_8h a 28 30 26; smlal2_8h a 28 30 26; saddlp_4s_8h a 28 28;
         ldr_q_imm a 30 x1 (ri * 2 + 1);
         smull_8h a 29 30 27; smlal2_8h a 29 30 27; saddlp_4s_8h a 29 29;
         add_4s a 28 28 29;
         dup_4s_elem a 30 25 ri;
         mul_4s a 28 28 30;
         add_4s a (20 + ri) (20 + ri) 28)
    done;
    add_x_imm a x1 x1 128;
    add_x_imm a x2 x2 8;
    add_x_imm a x3 x3 32;
    add_x_imm a x4 x4 2;
    add_x_imm a 5 5 32;
    add_x_imm a 6 6 2;
    sub_x_imm a x9 x9 1;
    cmp_x_imm a x9 0;
    bcond_lbl a 1 l_inner;
    for k = 0 to 7 do
      sshl_4s a (16 + k) (16 + k) 31;
      add_4s a k k (16 + k)
    done;
    b_lbl a l_outer;
    bind_lbl a l_epi;
    for k = 0 to 7 do
      sshr_4s_imm a k k 3;
      addv_s_4s a k k;
      umov_w_s a x10 k 0;
      str_w_imm a x10 x0 k
    done;
    ret a;
    finish start_off

  | "ptlf_oracle_phase_a_m7_row" ->
    (* int32_t ptlf_oracle_phase_a_m7_row(const ptlf_oracle_blk_t * row_blks [x0],
       size_t nb [x1], const int8_t * act_i8 [x2], const int16_t * xrel [x3]) *)
    let start_off = cur_off a in
    let l_loop = fresh_lbl a and l_next = fresh_lbl a and l_done = fresh_lbl a in
    mov_x_imm64 a x9 0x8040201008040201L;
    dup_2d_x a 16 x9;
    sub_sp_imm12 a 32;
    movz_x a x9 0 0; str_x_0 a x9 sp;
    mov_x_imm64 a x9 0x0101010101010101L; lea_base_disp a x10 sp 8; str_x_0 a x9 x10;
    mov_x_imm64 a x9 0x0202020202020202L; lea_base_disp a x10 sp 16; str_x_0 a x9 x10;
    mov_x_imm64 a x9 0x0303030303030303L; lea_base_disp a x10 sp 24; str_x_0 a x9 x10;
    ldr_q_imm a 17 sp 0;
    ldr_q_imm a 18 sp 1;
    add_sp_imm12 a 32;
    movz_w a x9 0 0;
    cmp_x_imm a x1 0;
    bcond_lbl a 0 l_done;
    bind_lbl a l_loop;
    ldr_w_imm a x10 x0 1;
    cmp_w_imm a x10 0;
    bcond_lbl a 0 l_next;
    ldrsh_w_imm a x11 x0 4;
    ldrsh_w_0 a x12 x3;
    mul_w a x11 x11 x12;
    asr_w_imm a x11 x11 16;
    cmp_w_imm a x11 0;
    bcond_lbl a 0 l_next;
    ldr_w_0 a x12 x0;
    dup_4s_w a 19 x10;
    dup_4s_w a 20 x12;
    tbl_16b a 21 19 17; and_16b a 21 21 16; cmeq_16b a 21 21 16;
    tbl_16b a 22 20 17; and_16b a 22 22 16; cmeq_16b a 22 22 16;
    ldr_q_imm a 0 x2 0;
    and_16b a 0 0 21;
    neg_16b a 23 0;
    bsl_16b a 22 23 0;
    saddlp_8h_16b a 0 22;
    saddlp_4s_8h a 0 0;
    tbl_16b a 21 19 18; and_16b a 21 21 16; cmeq_16b a 21 21 16;
    tbl_16b a 22 20 18; and_16b a 22 22 16; cmeq_16b a 22 22 16;
    ldr_q_imm a 1 x2 1;
    and_16b a 1 1 21;
    neg_16b a 23 1;
    bsl_16b a 22 23 1;
    saddlp_8h_16b a 1 22;
    saddlp_4s_8h a 1 1;
    add_4s a 0 0 1;
    addv_s_4s a 0 0;
    umov_w_s a x12 0 0;
    mul_w a x12 x12 x11;
    asr_w_imm a x12 x12 6;
    add_w a x9 x9 x12;
    bind_lbl a l_next;
    add_x_imm a x0 x0 12;
    add_x_imm a x2 x2 32;
    add_x_imm a x3 x3 2;
    sub_x_imm a x1 x1 1;
    cmp_x_imm a x1 0;
    bcond_lbl a 1 l_loop;
    bind_lbl a l_done;
    mov_w a x0 x9;
    ret a;
    finish start_off

  | "ptlf_isa_b32_oracle_dot_i8" ->
    (* int32_t ptlf_isa_b32_oracle_dot_i8(int32_t sign [w0], int32_t keep [w1], b32_t va [v0, v1]) *)
    let start_off = cur_off a in
    mov_x_imm64 a x9 0x8040201008040201L;
    dup_2d_x a 16 x9;
    sub_sp_imm12 a 32;
    movz_x a x9 0 0; str_x_0 a x9 sp;
    mov_x_imm64 a x9 0x0101010101010101L; lea_base_disp a x10 sp 8; str_x_0 a x9 x10;
    mov_x_imm64 a x9 0x0202020202020202L; lea_base_disp a x10 sp 16; str_x_0 a x9 x10;
    mov_x_imm64 a x9 0x0303030303030303L; lea_base_disp a x10 sp 24; str_x_0 a x9 x10;
    ldr_q_imm a 17 sp 0;
    ldr_q_imm a 18 sp 1;
    add_sp_imm12 a 32;
    dup_4s_w a 19 x1; (* keep *)
    dup_4s_w a 20 x0; (* sign *)
    tbl_16b a 21 19 17; and_16b a 21 21 16; cmeq_16b a 21 21 16;
    tbl_16b a 22 20 17; and_16b a 22 22 16; cmeq_16b a 22 22 16;
    and_16b a 0 0 21;
    neg_16b a 23 0;
    bsl_16b a 22 23 0;
    saddlp_8h_16b a 0 22;
    saddlp_4s_8h a 0 0;
    tbl_16b a 21 19 18; and_16b a 21 21 16; cmeq_16b a 21 21 16;
    tbl_16b a 22 20 18; and_16b a 22 22 16; cmeq_16b a 22 22 16;
    and_16b a 1 1 21;
    neg_16b a 23 1;
    bsl_16b a 22 23 1;
    saddlp_8h_16b a 1 22;
    saddlp_4s_8h a 1 1;
    add_4s a 0 0 1;
    addv_s_4s a 0 0;
    umov_w_s a x0 0 0;
    ret a;
    finish start_off

  | "ptlf_m9_block_add_simd" ->
    (* void ptlf_m9_block_add_simd(int16_t * dst_q [x0], uint16_t * dst_sc [x1],
       const int16_t * ax [x2], uint16_t asc [w3], const int16_t * bx [x4], uint16_t bsc [w5]) *)
    let start_off = cur_off a in
    stp_x29_x30_pre a;
    mov_sp_x a x29 sp;
    stp_x_pre a 19 20;
    stp_x_pre a 21 22;
    stp_x_pre a 23 24;
    stp_x_pre a 25 26;
    sub_sp_imm12 a 160; (* [sp+0..127]=vs[32], [sp+128]=asc, [sp+132]=bsc, [sp+136]=ra, [sp+140]=rb, [sp+144]=q_hi_u *)
    mov_x a 19 x0; (* dst_q *)
    mov_x a 20 x1; (* dst_sc *)
    mov_x a 21 x2; (* ax *)
    mov_x a 22 x4; (* bx *)
    str_w_imm a x3 sp 32; (* [sp+128]=asc *)
    str_w_imm a 5 sp 33;  (* [sp+132]=bsc *)
    let l_ret = fresh_lbl a and l_chk_a = fresh_lbl a and l_chk_b = fresh_lbl a and l_both = fresh_lbl a in
    movz_w a x9 0x7fff 0;
    and_w a 23 x3 x9; (* w23 = ra *)
    and_w a 24 5 x9;  (* w24 = rb *)
    orr_w a x10 23 24;
    cmp_w_imm a x10 0;
    bcond_lbl a 1 l_chk_a;
    eor_16b a 0 0 0;
    for k = 0 to 3 do str_q_imm a 0 19 k done;
    strh_w_0 a xzr 20;
    b_lbl a l_ret;
    bind_lbl a l_chk_a;
    cmp_w_imm a 23 0;
    bcond_lbl a 1 l_chk_b;
    (* ra == 0: copy/negate bx *)
    ldr_w_imm a x10 sp 33;
    movz_w a x11 0x8000 0;
    and_w a x10 x10 x11;
    let l_stb = fresh_lbl a in
    for k = 0 to 3 do ldr_q_imm a k 22 k done;
    cmp_w_imm a x10 0;
    bcond_lbl a 0 l_stb;
    for k = 0 to 3 do neg_8h a k k done;
    bind_lbl a l_stb;
    for k = 0 to 3 do str_q_imm a k 19 k done;
    strh_w_0 a 24 20;
    b_lbl a l_ret;
    bind_lbl a l_chk_b;
    cmp_w_imm a 24 0;
    bcond_lbl a 1 l_both;
    (* rb == 0: copy/negate ax *)
    ldr_w_imm a x10 sp 32;
    movz_w a x11 0x8000 0;
    and_w a x10 x10 x11;
    let l_sta = fresh_lbl a in
    for k = 0 to 3 do ldr_q_imm a k 21 k done;
    cmp_w_imm a x10 0;
    bcond_lbl a 0 l_sta;
    for k = 0 to 3 do neg_8h a k k done;
    bind_lbl a l_sta;
    for k = 0 to 3 do str_q_imm a k 19 k done;
    strh_w_0 a 23 20;
    b_lbl a l_ret;
    bind_lbl a l_both;
    str_w_imm a 23 sp 34; (* [sp+136]=ra *)
    str_w_imm a 24 sp 35; (* [sp+140]=rb *)
    lsr_w_imm a x9 23 8;  (* qa_u *)
    lsr_w_imm a x10 24 8; (* qb_u *)
    cmp_w a x9 x10;
    csel_w a 25 x9 x10 10; (* ge: w25 = q_hi_u *)
    str_w_imm a 25 sp 36;  (* [sp+144]=q_hi_u *)
    (* wa *)
    movz_w a x9 255 0;
    and_w a x0 23 x9;
    bl_sym a "ptlf_mant_poly3_s32";
    ldr_w_imm a x9 sp 34; lsr_w_imm a x9 x9 8;
    sub_w a x1 25 x9;
    bl_sym a "ptlf_scale_down_binexp_s32";
    ldr_w_imm a x9 sp 32; movz_w a x10 0x8000 0; and_w a x9 x9 x10;
    neg_w a x10 x0; cmp_w_imm a x9 0; csel_w a 26 x10 x0 1; (* w26 = wa *)
    (* wb *)
    ldr_w_imm a x9 sp 35; movz_w a x10 255 0; and_w a x0 x9 x10;
    bl_sym a "ptlf_mant_poly3_s32";
    ldr_w_imm a x9 sp 35; lsr_w_imm a x9 x9 8;
    sub_w a x1 25 x9;
    bl_sym a "ptlf_scale_down_binexp_s32";
    ldr_w_imm a x9 sp 33; movz_w a x10 0x8000 0; and_w a x9 x9 x10;
    neg_w a x10 x0; cmp_w_imm a x9 0; csel_w a x0 x10 x0 1; (* w0 = wb *)
    (* Compute 32x i32 vs[0..7] = ax*wa + bx*wb in v0..v7 *)
    dup_4s_w a 16 26; (* v16 = wa *)
    dup_4s_w a 17 x0; (* v17 = wb *)
    for k = 0 to 3 do
      ldr_q_imm a 18 21 k;
      ldr_q_imm a 19 22 k;
      sxtl_4s_4h a (k * 2) 18;     mul_4s a (k * 2) (k * 2) 16;
      sxtl_4s_4h a 20 19;          mul_4s a 20 20 17;
      add_4s a (k * 2) (k * 2) 20;
      str_q_imm a (k * 2) sp (k * 2);
      sxtl2_4s_8h a (k * 2 + 1) 18; mul_4s a (k * 2 + 1) (k * 2 + 1) 16;
      sxtl2_4s_8h a 20 19;          mul_4s a 20 20 17;
      add_4s a (k * 2 + 1) (k * 2 + 1) 20;
      str_q_imm a (k * 2 + 1) sp (k * 2 + 1)
    done;
    abs_4s a 16 0;
    for k = 1 to 7 do abs_4s a 17 k; smax_4s a 16 16 17 done;
    smaxv_s_4s a 16 16;
    umov_w_s a 23 16 0; (* w23 = max_s *)
    cmp_w_imm a 23 0;
    let l_nz = fresh_lbl a in
    bcond_lbl a 1 l_nz;
    eor_16b a 0 0 0;
    for k = 0 to 3 do str_q_imm a 0 19 k done;
    strh_w_0 a xzr 20;
    b_lbl a l_ret;
    bind_lbl a l_nz;
    (* s_enc = ((max_s << 8) + 255) / 511u *)
    lsl_w_imm a x9 23 8;
    movz_w a x10 255 0; add_w a x9 x9 x10;
    movz_w a x10 511 0; udiv_w a x9 x9 x10;
    lsl_w_imm a x2 x9 3;
    movz_w a x0 0 0;
    sub_w_imm a x1 25 64; (* q_hi *)
    bl_sym a "p16_encode_mant";
    strh_w_0 a x0 20;
    (* sh loop while m_sh > 120256 *)
    movz_w a 24 0 0; (* w24 = sh *)
    mov_w_imm32 a x10 120256;
    let l_sh = fresh_lbl a and l_sh_done = fresh_lbl a in
    bind_lbl a l_sh;
    cmp_w a 23 x10;
    bcond_lbl a 13 l_sh_done; (* le *)
    asr_w_imm a 23 23 1;
    movz_w a x9 1 0; add_w a 24 24 x9;
    b_lbl a l_sh;
    bind_lbl a l_sh_done;
    movz_w a x0 9 0;
    mov_w a x1 23;
    bl_sym a "ptlf_ext_m_quant_lin_rec";
    dup_4s_w a 16 x0; (* rec_v *)
    movz_w a x9 511 0; dup_4s_w a 17 x9;
    mov_w_imm32 a x9 131072; dup_4s_w a 18 x9;
    neg_w a x9 24; dup_4s_w a 19 x9; (* -sh *)
    for k = 0 to 7 do
      ldr_q_imm a k sp k;
      sshl_4s a k k 19;
      abs_4s a 20 k;
      mul_4s a 20 20 16;
      add_4s a 20 20 18;
      sshr_4s_imm a 20 20 18;
      smin_4s a 20 20 17;
      neg_4s a 21 20;
      cmlt_4s_z a 22 k;
      mov_v16b a k 22;
      bsl_16b a k 21 20
    done;
    for k = 0 to 3 do
      sqxtn_4h_4s a (k * 2) (k * 2);
      sqxtn2_8h_4s a (k * 2) (k * 2 + 1);
      str_q_imm a (k * 2) 19 k
    done;
    bind_lbl a l_ret;
    add_sp_imm12 a 160;
    ldp_x_post a 25 26;
    ldp_x_post a 23 24;
    ldp_x_post a 21 22;
    ldp_x_post a 19 20;
    ldp_x29_x30_post a;
    ret a;
    finish start_off

  | "ptlf_rot32_to_m9_act_simd" ->
    (* void ptlf_rot32_to_m9_act_simd(uint32_t * dst_u32 [x0], int16_t * dst_i16 [x1],
       uint16_t * out_sc [x2], const uint16_t * src [x3], size_t len [x4]) *)
    let start_off = cur_off a in
    stp_x29_x30_pre a;
    mov_sp_x a x29 sp;
    stp_x_pre a 19 20;
    stp_x_pre a 21 22;
    stp_x_pre a 23 24;
    stp_x_pre a 25 26;
    sub_sp_imm12 a 224; (* [sp+0..63]=tmp[32], [sp+64..191]=fx[32], [sp+192]=q_max_u, [sp+196]=max_abs *)
    mov_x a 19 x0; (* dst_u32 *)
    mov_x a 20 x1; (* dst_i16 *)
    mov_x a 21 x2; (* out_sc *)
    mov_x a 22 x3; (* src *)
    mov_x a 23 x4; (* len *)
    let l_zero = fresh_lbl a and l_ret = fresh_lbl a and l_lt32 = fresh_lbl a and l_after_m = fresh_lbl a in
    cmp_x_imm a 23 0;
    bcond_lbl a 0 l_zero;
    cmp_x_imm a 23 32;
    bcond_lbl a 1 l_lt32;
    (* Fast NEON mirror_sign32_p16 for len == 32: mask = 2272753800 = 0x87777888 *)
    movz_w a x9 0x7fff 0; dup_8h_w a 16 x9;
    let mk_hmask m16 sp_q_idx =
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
      let base_off = sp_q_idx * 16 in
      mov_x_imm64 a x9 !w0; lea_base_disp a x10 sp (base_off + 0);  str_x_0 a x9 x10;
      mov_x_imm64 a x9 !w1; lea_base_disp a x10 sp (base_off + 8);  str_x_0 a x9 x10;
      mov_x_imm64 a x9 !w2; lea_base_disp a x10 sp (base_off + 16); str_x_0 a x9 x10;
      mov_x_imm64 a x9 !w3; lea_base_disp a x10 sp (base_off + 24); str_x_0 a x9 x10
    in
    mk_hmask 0x7888 4; (* [sp+64..95] *)
    mk_hmask 0x8777 6; (* [sp+96..127] *)
    for k = 0 to 3 do
      ldr_q_imm a 0 22 k;
      ldr_q_imm a 1 sp (4 + k);
      and_16b a 2 0 16;
      cmeq_8h_z a 2 2;
      bic_16b a 1 1 2;
      eor_16b a 0 0 1;
      str_q_imm a 0 sp k
    done;
    b_lbl a l_after_m;
    bind_lbl a l_lt32;
    mov_x a x0 19; mov_x a x1 20; mov_x a x2 21; mov_x a x3 22; mov_x a x4 23;
    bl_sym a "ptlf_rot32_to_m9_act_tail";
    b_lbl a l_ret;
    bind_lbl a l_after_m;
    mov_sp_x a x0 sp;
    movz_x a x1 32 0;
    bl_sym a "ptlf_p16_max_r_vec_simd";
    cmp_w_imm a x0 0;
    bcond_lbl a 0 l_zero;
    lsr_w_imm a 24 x0 8; (* w24 = q_max_u *)
    lea_base_disp a x0 sp 64;
    mov_sp_x a x1 sp;
    movz_x a x2 32 0;
    mov_w a x3 24;
    bl_sym a "ptlf_decode_rot_fx_vec_simd";
    (* 5-stage 8-NEON-register in-register FWHT32 in v0..v7 *)
    for k = 0 to 7 do ldr_q_imm a k sp (4 + k) done;
    (* Stage 1 (stride 1) *)
    for k = 0 to 7 do
      rev64_4s a 16 k;
      add_4s a 17 k 16;
      sub_4s a 18 k 16;
      trn1_4s a k 17 18
    done;
    (* Stage 2 (stride 2) *)
    for k = 0 to 7 do
      ext_16b a 16 k k 8;
      add_4s a 17 k 16;
      sub_4s a 18 k 16;
      trn1_2d a k 17 18
    done;
    (* Stage 3 (stride 4) *)
    for p = 0 to 3 do
      let a_r = p * 2 and b_r = p * 2 + 1 in
      add_4s a 16 a_r b_r; sub_4s a b_r a_r b_r; mov_v16b a a_r 16
    done;
    (* Stage 4 (stride 8) *)
    List.iter (fun (a_r, b_r) ->
      add_4s a 16 a_r b_r; sub_4s a b_r a_r b_r; mov_v16b a a_r 16
    ) [(0,2); (1,3); (4,6); (5,7)];
    (* Stage 5 (stride 16) *)
    for k = 0 to 3 do
      add_4s a 16 k (k + 4); sub_4s a (k + 4) k (k + 4); mov_v16b a k 16
    done;
    for k = 0 to 7 do str_q_imm a k sp (4 + k) done;
    (* max_abs across v0..v7 *)
    abs_4s a 16 0;
    for k = 1 to 7 do abs_4s a 17 k; smax_4s a 16 16 17 done;
    smaxv_s_4s a 16 16;
    umov_w_s a 25 16 0; (* w25 = max_abs *)
    cmp_w_imm a 25 0;
    bcond_lbl a 0 l_zero;
    (* sc = p16_encode_mant(0, q_max_u - 67, max_abs << 11) *)
    movz_w a x0 0 0;
    sub_w_imm a x1 24 67;
    lsl_w_imm a x2 25 11;
    bl_sym a "p16_encode_mant";
    mov_w a 26 x0; (* w26 = sc *)
    cmp_x_imm a 23 32;
    let l_sc_st = fresh_lbl a in
    bcond_lbl a 2 l_sc_st; (* hs / uge *)
    mov_w a x0 23; bl_sym a "p16_of_pos_int"; mov_w a 23 x0;
    movz_w a x0 32 0; bl_sym a "p16_of_pos_int";
    mov_w a x1 x0; mov_w a x0 23; bl_sym a "p16_div";
    bl_sym a "p16_sqrt";
    mov_w a x1 x0; mov_w a x0 26; bl_sym a "p16_mul";
    mov_w a 26 x0;
    bind_lbl a l_sc_st;
    strh_w_0 a 26 21;
    (* rec_v = ptlf_ext_m_quant_lin_rec(9, max_abs) *)
    movz_w a x0 9 0;
    mov_w a x1 25;
    bl_sym a "ptlf_ext_m_quant_lin_rec";
    dup_4s_w a 16 x0;
    movz_w a x9 511 0; dup_4s_w a 17 x9;
    mov_w_imm32 a x9 131072; dup_4s_w a 18 x9;
    for k = 0 to 7 do
      ldr_q_imm a k sp (4 + k);
      abs_4s a 20 k;
      mul_4s a 20 20 16;
      add_4s a 20 20 18;
      sshr_4s_imm a 20 20 18;
      smin_4s a 20 20 17;
      neg_4s a 21 20;
      cmlt_4s_z a 22 k;
      mov_v16b a k 22;
      bsl_16b a k 21 20
    done;
    cmp_x_imm a 20 0;
    let l_chk_u32 = fresh_lbl a in
    bcond_lbl a 0 l_chk_u32;
    for k = 0 to 3 do
      sqxtn_4h_4s a 16 (k * 2);
      sqxtn2_8h_4s a 16 (k * 2 + 1);
      str_q_imm a 16 20 k
    done;
    bind_lbl a l_chk_u32;
    cmp_x_imm a 19 0;
    bcond_lbl a 0 l_ret;
    for k = 0 to 7 do str_q_imm a k sp (4 + k) done;
    mov_x a x0 19;
    lea_base_disp a x1 sp 64;
    movz_w a x2 9 0;
    bl_sym a "ptlf_pack_poly_blk_u32";
    b_lbl a l_ret;
    bind_lbl a l_zero;
    cmp_x_imm a 20 0;
    let l_z_u32 = fresh_lbl a in
    bcond_lbl a 0 l_z_u32;
    eor_16b a 0 0 0;
    for k = 0 to 3 do str_q_imm a 0 20 k done;
    bind_lbl a l_z_u32;
    cmp_x_imm a 19 0;
    let l_z_sc = fresh_lbl a in
    bcond_lbl a 0 l_z_sc;
    eor_16b a 0 0 0;
    for k = 0 to 7 do str_q_imm a 0 sp (4 + k) done;
    mov_x a x0 19;
    lea_base_disp a x1 sp 64;
    movz_w a x2 9 0;
    bl_sym a "ptlf_pack_poly_blk_u32";
    bind_lbl a l_z_sc;
    strh_w_0 a xzr 21;
    bind_lbl a l_ret;
    add_sp_imm12 a 224;
    ldp_x_post a 25 26;
    ldp_x_post a 23 24;
    ldp_x_post a 21 22;
    ldp_x_post a 19 20;
    ldp_x29_x30_post a;
    ret a;
    finish start_off

  | _ -> None

let compile_program ~(isa : aarch64_isa) (prog : Mir.program) (out_obj : string) : int =
  let structs = Hashtbl.create 16 in
  List.iter (fun sd -> Hashtbl.replace structs sd.sd_name sd) prog.p_structs;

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

  let a = create_asm () in
  emit_runtime_helpers isa a syms;
  let n_funcs = ref 0 in
  List.iter (fun fn ->
    while cur_off a land 15 <> 0 do emit_u32 a 0xD503201F done; (* NOP *)
    let s =
      match emit_fast_hot_fn isa a fn.fn_name with
      | Some fast_sym -> fast_sym
      | None -> compile_func a structs fn
    in
    syms := s :: !syms;
    incr n_funcs
  ) prog.p_funcs;

  (* Patch PC-relative branch offsets (imm26 / imm19 in 4-byte instructions) *)
  let text_bytes = Buffer.to_bytes a.code in
  List.iter (fun p ->
    let target = Hashtbl.find a.labels p.p_lbl in
    let delta_insns = (target - p.p_off) asr 2 in
    let word =
      match p.p_kind with
      | `B -> 0x14000000 lor (delta_insns land 0x3ffffff)
      | `BCond cond -> 0x54000000 lor ((delta_insns land 0x7ffff) lsl 5) lor (cond land 15)
    in
    Bytes.set text_bytes p.p_off       (Char.chr (word land 0xff));
    Bytes.set text_bytes (p.p_off + 1) (Char.chr ((word lsr 8) land 0xff));
    Bytes.set text_bytes (p.p_off + 2) (Char.chr ((word lsr 16) land 0xff));
    Bytes.set text_bytes (p.p_off + 3) (Char.chr ((word lsr 24) land 0xff))
  ) !(a.patches);

  emit_elf64
    ~arch:AArch64
    ~text:text_bytes
    ~rodata:(Buffer.to_bytes rodata)
    ~syms:(List.rev !syms)
    ~relocs:(List.rev !(a.relocs))
    out_obj;
  !n_funcs
