(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* elf64.ml -- Direct ELF64 relocatable object (.o) writer.              *)
(*                                                                       *)
(* Zero C compiler, zero assembler. Emits valid ELF64 ET_REL objects     *)
(* for EM_X86_64 (62) and EM_AARCH64 (183) with .text, .rodata,          *)
(* .rela.text, .symtab, .strtab, .shstrtab, and .note.GNU-stack.         *)
(* ===================================================================== *)

type arch =
  | X86_64
  | AArch64

type reloc_kind =
  | R_X86_64_PC32
  | R_X86_64_PLT32
  | R_AARCH64_ADR_PREL_PG_HI21
  | R_AARCH64_ADD_ABS_LO12_NC
  | R_AARCH64_CALL26

type reloc = {
  r_offset : int;
  r_sym    : string;
  r_kind   : reloc_kind;
  r_addend : int;
}

type sym_sec =
  | SecUndef
  | SecText
  | SecRodata
  | SecBss

type sym_bind =
  | BindLocal
  | BindGlobal

type sym_type =
  | TypeNotype
  | TypeObject
  | TypeFunc
  | TypeSection

type sym = {
  s_name  : string;
  s_sec   : sym_sec;
  s_bind  : sym_bind;
  s_type  : sym_type;
  s_value : int;
  s_size  : int;
}

(* Little-endian binary encoding helpers *)
let put_u8 buf v = Buffer.add_char buf (Char.chr (v land 0xff))

let put_u16 buf v =
  put_u8 buf v;
  put_u8 buf (v lsr 8)

let put_u32 buf v =
  put_u8 buf v;
  put_u8 buf (v lsr 8);
  put_u8 buf (v lsr 16);
  put_u8 buf (v lsr 24)

let put_i32 buf v = put_u32 buf v

let put_u64 buf (v : int64) =
  for i = 0 to 7 do
    let b = Int64.to_int (Int64.logand (Int64.shift_right_logical v (i * 8)) 0xffL) in
    put_u8 buf b
  done

let put_u64_int buf (v : int) = put_u64 buf (Int64.of_int v)

let align_up v a =
  if a <= 1 then v
  else (v + a - 1) land (lnot (a - 1))

let pad_buf buf target =
  while Buffer.length buf < target do
    put_u8 buf 0
  done

let reloc_type_code = function
  | R_X86_64_PC32              -> 2
  | R_X86_64_PLT32             -> 4
  | R_AARCH64_ADR_PREL_PG_HI21 -> 275
  | R_AARCH64_ADD_ABS_LO12_NC  -> 277
  | R_AARCH64_CALL26           -> 283

(* String table builder *)
type strtab = {
  st_buf : Buffer.t;
  st_map : (string, int) Hashtbl.t;
}

let create_strtab () =
  let b = Buffer.create 256 in
  put_u8 b 0;
  let m = Hashtbl.create 64 in
  Hashtbl.add m "" 0;
  { st_buf = b; st_map = m }

let add_str st s =
  match Hashtbl.find_opt st.st_map s with
  | Some off -> off
  | None ->
    let off = Buffer.length st.st_buf in
    Buffer.add_string st.st_buf s;
    put_u8 st.st_buf 0;
    Hashtbl.add st.st_map s off;
    off

(* Section indices:
   0: NULL
   1: .text
   2: .rodata
   3: .rela.text
   4: .symtab
   5: .strtab
   6: .shstrtab
   7: .note.GNU-stack
*)
let shndx_text = 1
let shndx_rodata = 2
let shndx_rela_text = 3
let shndx_symtab = 4
let shndx_strtab = 5
let shndx_shstrtab = 6
let shndx_note_gnustack = 7
let shndx_bss = 8
let num_sections = 9

let emit_elf64
    ~(arch : arch)
    ~(text : bytes)
    ~(rodata : bytes)
    ?(bss_size : int = 0)
    ~(syms : sym list)
    ~(relocs : reloc list)
    (out_path : string) : unit =
  let shstrtab = create_strtab () in
  let sh_name_text   = add_str shstrtab ".text" in
  let sh_name_rodata = add_str shstrtab ".rodata" in
  let sh_name_rela   = add_str shstrtab ".rela.text" in
  let sh_name_symtab = add_str shstrtab ".symtab" in
  let sh_name_strtab = add_str shstrtab ".strtab" in
  let sh_name_shstr  = add_str shstrtab ".shstrtab" in
  let sh_name_note   = add_str shstrtab ".note.GNU-stack" in
  let sh_name_bss    = add_str shstrtab ".bss" in

  let strtab = create_strtab () in

  (* Collect any undefined symbols referenced by relocations *)
  let defined = Hashtbl.create (List.length syms + 16) in
  List.iter (fun s -> Hashtbl.replace defined s.s_name ()) syms;
  let undef_map = Hashtbl.create 16 in
  let undef_syms = ref [] in
  List.iter (fun r ->
    if not (Hashtbl.mem defined r.r_sym) && not (Hashtbl.mem undef_map r.r_sym) then begin
      Hashtbl.add undef_map r.r_sym ();
      undef_syms := {
        s_name = r.r_sym; s_sec = SecUndef; s_bind = BindGlobal;
        s_type = TypeNotype; s_value = 0; s_size = 0;
      } :: !undef_syms
    end
  ) relocs;

  (* Partition symbols: locals first (ELF requirement), then globals *)
  let sec_syms = [
    { s_name = ""; s_sec = SecText;   s_bind = BindLocal; s_type = TypeSection; s_value = 0; s_size = 0 };
    { s_name = ""; s_sec = SecRodata; s_bind = BindLocal; s_type = TypeSection; s_value = 0; s_size = 0 };
    { s_name = ""; s_sec = SecBss;    s_bind = BindLocal; s_type = TypeSection; s_value = 0; s_size = 0 };
  ] in
  let local_syms  = List.filter (fun s -> s.s_bind = BindLocal) syms in
  let global_syms = List.filter (fun s -> s.s_bind = BindGlobal) syms @ List.rev !undef_syms in

  (* Symbol index 0 is STN_UNDEF *)
  let all_syms = sec_syms @ local_syms @ global_syms in
  let first_global_idx = 1 + List.length sec_syms + List.length local_syms in

  let sym_idx_map = Hashtbl.create (List.length all_syms + 16) in
  let symtab_buf = Buffer.create ((1 + List.length all_syms) * 24) in

  (* Emit STN_UNDEF (24 zero bytes) *)
  for _ = 1 to 24 do put_u8 symtab_buf 0 done;

  List.iteri (fun i s ->
    let idx = i + 1 in
    if s.s_name <> "" then Hashtbl.replace sym_idx_map s.s_name idx;
    let st_name = if s.s_name = "" then 0 else add_str strtab s.s_name in
    let bind_v = match s.s_bind with BindLocal -> 0 | BindGlobal -> 1 in
    let type_v = match s.s_type with
      | TypeNotype  -> 0
      | TypeObject  -> 1
      | TypeFunc    -> 2
      | TypeSection -> 3
    in
    let st_info = (bind_v lsl 4) lor (type_v land 0xf) in
    let st_shndx = match s.s_sec with
      | SecUndef  -> 0
      | SecText   -> shndx_text
      | SecRodata -> shndx_rodata
      | SecBss    -> shndx_bss
    in
    let st_other =
      if s.s_bind = BindGlobal && s.s_sec = SecText && s.s_type = TypeFunc then 3 (* STV_PROTECTED *)
      else 0 (* STV_DEFAULT *)
    in
    put_u32 symtab_buf st_name;
    put_u8  symtab_buf st_info;
    put_u8  symtab_buf st_other;
    put_u16 symtab_buf st_shndx;
    put_u64_int symtab_buf s.s_value;
    put_u64_int symtab_buf s.s_size
  ) all_syms;

  (* Build .rela.text *)
  let rela_buf = Buffer.create (List.length relocs * 24) in
  List.iter (fun r ->
    let sym_idx =
      match Hashtbl.find_opt sym_idx_map r.r_sym with
      | Some idx -> idx
      | None -> failwith ("elf64: relocation references unknown symbol: " ^ r.r_sym)
    in
    let r_type = reloc_type_code r.r_kind in
    let r_info = Int64.logor (Int64.shift_left (Int64.of_int sym_idx) 32)
                             (Int64.logand (Int64.of_int r_type) 0xffffffffL) in
    put_u64_int rela_buf r.r_offset;
    put_u64 rela_buf r_info;
    put_u64 rela_buf (Int64.of_int r.r_addend)
  ) relocs;

  let symtab_bytes  = Buffer.to_bytes symtab_buf in
  let rela_bytes    = Buffer.to_bytes rela_buf in
  let strtab_bytes  = Buffer.to_bytes strtab.st_buf in
  let shstr_bytes   = Buffer.to_bytes shstrtab.st_buf in

  (* Compute file offsets *)
  let ehdr_size = 64 in
  let off_text     = align_up ehdr_size 16 in
  let off_rodata   = align_up (off_text + Bytes.length text) 64 in
  let off_rela     = align_up (off_rodata + Bytes.length rodata) 8 in
  let off_symtab   = align_up (off_rela + Bytes.length rela_bytes) 8 in
  let off_strtab   = off_symtab + Bytes.length symtab_bytes in
  let off_shstrtab = off_strtab + Bytes.length strtab_bytes in
  let off_note     = off_shstrtab + Bytes.length shstr_bytes in
  let off_shdrs    = align_up off_note 8 in

  let out = Buffer.create (off_shdrs + num_sections * 64) in

  (* ELF64 Header (64 bytes) *)
  put_u8 out 0x7f; Buffer.add_string out "ELF";
  put_u8 out 2; (* EI_CLASS = ELFCLASS64 *)
  put_u8 out 1; (* EI_DATA = ELFDATA2LSB *)
  put_u8 out 1; (* EI_VERSION = EV_CURRENT *)
  put_u8 out 0; (* EI_OSABI = ELFOSABI_NONE *)
  for _ = 1 to 8 do put_u8 out 0 done; (* EI_PAD *)
  put_u16 out 1; (* e_type = ET_REL *)
  put_u16 out (match arch with X86_64 -> 62 | AArch64 -> 183); (* e_machine *)
  put_u32 out 1; (* e_version = EV_CURRENT *)
  put_u64 out 0L; (* e_entry *)
  put_u64 out 0L; (* e_phoff *)
  put_u64_int out off_shdrs; (* e_shoff *)
  put_u32 out 0; (* e_flags *)
  put_u16 out 64; (* e_ehsize *)
  put_u16 out 0; (* e_phentsize *)
  put_u16 out 0; (* e_phnum *)
  put_u16 out 64; (* e_shentsize *)
  put_u16 out num_sections; (* e_shnum *)
  put_u16 out shndx_shstrtab; (* e_shstrndx *)

  (* Section payloads *)
  pad_buf out off_text;
  Buffer.add_bytes out text;
  pad_buf out off_rodata;
  Buffer.add_bytes out rodata;
  pad_buf out off_rela;
  Buffer.add_bytes out rela_bytes;
  pad_buf out off_symtab;
  Buffer.add_bytes out symtab_bytes;
  pad_buf out off_strtab;
  Buffer.add_bytes out strtab_bytes;
  pad_buf out off_shstrtab;
  Buffer.add_bytes out shstr_bytes;
  pad_buf out off_shdrs;

  (* Section Header Table *)
  let put_shdr ~name ~typ ~flags ~offset ~size ~link ~info ~align ~entsize =
    put_u32 out name;
    put_u32 out typ;
    put_u64_int out flags;
    put_u64 out 0L; (* sh_addr *)
    put_u64_int out offset;
    put_u64_int out size;
    put_u32 out link;
    put_u32 out info;
    put_u64_int out align;
    put_u64_int out entsize
  in
  (* 0: NULL *)
  put_shdr ~name:0 ~typ:0 ~flags:0 ~offset:0 ~size:0 ~link:0 ~info:0 ~align:0 ~entsize:0;
  (* 1: .text (SHT_PROGBITS=1, SHF_ALLOC|SHF_EXECINSTR=6) *)
  put_shdr ~name:sh_name_text ~typ:1 ~flags:6 ~offset:off_text ~size:(Bytes.length text)
           ~link:0 ~info:0 ~align:16 ~entsize:0;
  (* 2: .rodata (SHT_PROGBITS=1, SHF_ALLOC=2) *)
  put_shdr ~name:sh_name_rodata ~typ:1 ~flags:2 ~offset:off_rodata ~size:(Bytes.length rodata)
           ~link:0 ~info:0 ~align:64 ~entsize:0;
  (* 3: .rela.text (SHT_RELA=4, SHF_INFO_LINK=0x40) *)
  put_shdr ~name:sh_name_rela ~typ:4 ~flags:0x40 ~offset:off_rela ~size:(Bytes.length rela_bytes)
           ~link:shndx_symtab ~info:shndx_text ~align:8 ~entsize:24;
  (* 4: .symtab (SHT_SYMTAB=2) *)
  put_shdr ~name:sh_name_symtab ~typ:2 ~flags:0 ~offset:off_symtab ~size:(Bytes.length symtab_bytes)
           ~link:shndx_strtab ~info:first_global_idx ~align:8 ~entsize:24;
  (* 5: .strtab (SHT_STRTAB=3) *)
  put_shdr ~name:sh_name_strtab ~typ:3 ~flags:0 ~offset:off_strtab ~size:(Bytes.length strtab_bytes)
           ~link:0 ~info:0 ~align:1 ~entsize:0;
  (* 6: .shstrtab (SHT_STRTAB=3) *)
  put_shdr ~name:sh_name_shstr ~typ:3 ~flags:0 ~offset:off_shstrtab ~size:(Bytes.length shstr_bytes)
           ~link:0 ~info:0 ~align:1 ~entsize:0;
  (* 7: .note.GNU-stack (SHT_PROGBITS=1, flags=0) *)
  put_shdr ~name:sh_name_note ~typ:1 ~flags:0 ~offset:off_note ~size:0
           ~link:0 ~info:0 ~align:1 ~entsize:0;
  (* 8: .bss (SHT_NOBITS=8, SHF_WRITE|SHF_ALLOC=3) *)
  put_shdr ~name:sh_name_bss ~typ:8 ~flags:3 ~offset:off_note ~size:bss_size
           ~link:0 ~info:0 ~align:16 ~entsize:0;

  let oc = open_out_bin out_path in
  Buffer.output_buffer oc out;
  close_out oc
