(* ===================================================================== *)
(* ptlf_cprint.v -- C printer for the lane kernels of ptlf_kernel.v.     *)
(*                                                                       *)
(* Prints each kernel expression as C for scalar, AVX2, AVX-512BW, and   *)
(* NEON, one header per ISA, plus a dispatch header and a header of      *)
(* test vectors.  The test vector outputs come from the spec ops, not    *)
(* from the kernels.  ptlf_emit.v writes the text out.                   *)
(*                                                                       *)
(* Covers:                                                               *)
(*   1. Strings and numbers                                              *)
(*   2. Kernel table and its correctness                                 *)
(*   3. Expression printer per ISA                                       *)
(*   4. Kernel, dispatch, and test vector headers                        *)
(* ===================================================================== *)

From Stdlib Require Import List ZArith String Ascii.
From PTLF Require Import ptlf_trib ptlf16 ptlf_mformats ptlf_ops ptlf_kernel.
Import ListNotations.

Open Scope string_scope.
Open Scope Z_scope.

(* --------------------------------------------------------------------- *)
(* 1. Strings and numbers                                                *)
(* --------------------------------------------------------------------- *)

Definition nl : string := String (ascii_of_nat 10) EmptyString.

Definition cat (l : list string) : string := String.concat "" l.

Definition lines (l : list string) : string :=
  cat (map (fun s => cat [s; nl]) l).

Definition digit (d : Z) : ascii := ascii_of_nat (48 + Z.to_nat d).

Fixpoint upos_str (fuel : nat) (z : Z) (acc : string) : string :=
  match fuel with
  | O => acc
  | S fuel' =>
      let acc' := String (digit (z mod 10)) acc in
      if z / 10 =? 0 then acc' else upos_str fuel' (z / 10) acc'
  end.

Definition zstr (z : Z) : string :=
  if z <? 0 then cat ["-"; upos_str 20 (- z) ""] else upos_str 20 z "".

Definition call (f : string) (args : list string) : string :=
  cat [f; "("; String.concat ", " args; ")"].

(* --------------------------------------------------------------------- *)
(* 2. Kernel table                                                       *)
(* --------------------------------------------------------------------- *)

(* k_spec takes the raw parameter and one code.  k_pmap turns the raw
   parameter into the lane parameter KP. *)
Record kernel : Type := mk_kernel {
  k_name      : string;
  k_param     : bool;
  k_body      : kexpr;
  k_spec      : Z -> Z -> Z;
  k_pmap      : Z -> Z;
  k_tv_params : list Z
}.

Definition kernels : list kernel := [
  mk_kernel "relu"  false k_relu  (fun _ => p16_relu)  (fun _ => 0) [0];
  mk_kernel "neg"   false k_neg   (fun _ => p16_neg)   (fun _ => 0) [0];
  mk_kernel "sqrt"  false k_sqrt  (fun _ => p16_sqrt)  (fun _ => 0) [0];
  mk_kernel "rsqrt" false k_rsqrt (fun _ => p16_rsqrt) (fun _ => 0) [0];
  mk_kernel "shift_rung" true k_shift_rung p16_shift_rung rung_delta
            [-300; -128; -64; -3; -1; 0; 1; 2; 64; 127; 128; 300]
].

(* Every printed kernel equals its spec op on every 16-bit code. *)
Theorem kernels_ok :
  Forall (fun k => forall p c, 0 <= c < W16 ->
                   keval (k_body k) c (k_pmap k p) = k_spec k p c) kernels.
Proof.
  unfold kernels.
  apply Forall_cons; [intros p c; cbn [k_body k_pmap k_spec]; exact (k_relu_ok c)|].
  apply Forall_cons; [intros p c; cbn [k_body k_pmap k_spec]; exact (k_neg_ok c)|].
  apply Forall_cons; [intros p c; cbn [k_body k_pmap k_spec]; exact (k_sqrt_ok c)|].
  apply Forall_cons; [intros p c; cbn [k_body k_pmap k_spec]; exact (k_rsqrt_ok c)|].
  apply Forall_cons; [intros p c; cbn [k_body k_pmap k_spec]; exact (k_shift_rung_ok p c)|].
  apply Forall_nil.
Qed.

(* --------------------------------------------------------------------- *)
(* 3. Expression printer                                                 *)
(* --------------------------------------------------------------------- *)

Inductive isa : Type := IScalar | IAvx2 | IAvx512 | INeon.

Definition isa_name (i : isa) : string :=
  match i with
  | IScalar => "scalar" | IAvx2 => "avx2" | IAvx512 => "avx512" | INeon => "neon"
  end.

Definition isa_vec (i : isa) : string :=
  match i with
  | IScalar => "uint16_t" | IAvx2 => "__m256i" | IAvx512 => "__m512i"
  | INeon => "uint16x8_t"
  end.

Definition isa_lanes (i : isa) : Z :=
  match i with IScalar => 1 | IAvx2 => 16 | IAvx512 => 32 | INeon => 8 end.

Definition isa_include (i : isa) : string :=
  match i with
  | IScalar => "" | IAvx2 | IAvx512 => "<immintrin.h>" | INeon => "<arm_neon.h>"
  end.

Definition isa_guard (i : isa) : string :=
  match i with
  | IScalar => "1"
  | IAvx2   => "defined(__AVX2__)"
  | IAvx512 => "defined(__AVX512F__) && defined(__AVX512BW__)"
  | INeon   => "defined(__ARM_NEON)"
  end.

Inductive kop : Type :=
  OAnd | OOr | OXor | OAndNot | OAdd | OSub | OAddSat | OMaxS | OCmpEq.

Definition scalar_op (o : kop) : string :=
  match o with
  | OAnd => "ptlf_and16" | OOr => "ptlf_or16" | OXor => "ptlf_xor16"
  | OAndNot => "ptlf_andnot16" | OAdd => "ptlf_add16" | OSub => "ptlf_sub16"
  | OAddSat => "ptlf_adds16" | OMaxS => "ptlf_maxs16" | OCmpEq => "ptlf_cmpeq16"
  end.

Definition avx2_op (o : kop) : string :=
  match o with
  | OAnd => "_mm256_and_si256" | OOr => "_mm256_or_si256"
  | OXor => "_mm256_xor_si256" | OAndNot => "_mm256_andnot_si256"
  | OAdd => "_mm256_add_epi16" | OSub => "_mm256_sub_epi16"
  | OAddSat => "_mm256_adds_epi16" | OMaxS => "_mm256_max_epi16"
  | OCmpEq => "_mm256_cmpeq_epi16"
  end.

Definition avx512_op (o : kop) : string :=
  match o with
  | OAnd => "_mm512_and_si512" | OOr => "_mm512_or_si512"
  | OXor => "_mm512_xor_si512" | OAndNot => "_mm512_andnot_si512"
  | OAdd => "_mm512_add_epi16" | OSub => "_mm512_sub_epi16"
  | OAddSat => "_mm512_adds_epi16" | OMaxS => "_mm512_max_epi16"
  | OCmpEq => "_mm512_cmpeq_epi16_mask"
  end.

Definition neon_op (o : kop) : string :=
  match o with
  | OAnd => "vandq_u16" | OOr => "vorrq_u16" | OXor => "veorq_u16"
  | OAndNot => "vbicq_u16" | OAdd => "vaddq_u16" | OSub => "vsubq_u16"
  | OAddSat => "vqaddq_s16" | OMaxS => "vmaxq_s16" | OCmpEq => "vceqq_u16"
  end.

(* NEON signed op on unsigned lanes. *)
Definition neon_signed (f : string) (args : list string) : string :=
  call "vreinterpretq_u16_s16"
       [call f (map (fun a => call "vreinterpretq_s16_u16" [a]) args)].

Definition pr_bin (i : isa) (o : kop) (a b : string) : string :=
  match i with
  | IScalar => call (scalar_op o) [a; b]
  | IAvx2   => call (avx2_op o) [a; b]
  | IAvx512 =>
      match o with
      | OCmpEq => call "_mm512_movm_epi16" [call (avx512_op o) [a; b]]
      | _ => call (avx512_op o) [a; b]
      end
  | INeon =>
      match o with
      | OAndNot => call (neon_op o) [b; a]
      | OAddSat | OMaxS => neon_signed (neon_op o) [a; b]
      | _ => call (neon_op o) [a; b]
      end
  end.

Definition pr_sra (i : isa) (n : Z) (a : string) : string :=
  match i with
  | IScalar => call "ptlf_sra16" [a; zstr n]
  | IAvx2   => call "_mm256_srai_epi16" [a; zstr n]
  | IAvx512 => call "_mm512_srai_epi16" [a; zstr n]
  | INeon   => call "vreinterpretq_u16_s16"
                    [call "vshrq_n_s16" [call "vreinterpretq_s16_u16" [a]; zstr n]]
  end.

Definition pr_const (i : isa) (z : Z) : string :=
  match i with
  | IScalar => cat ["(uint16_t)"; zstr (u16 z)]
  | IAvx2   => call "_mm256_set1_epi16" [zstr (s16 (u16 z))]
  | IAvx512 => call "_mm512_set1_epi16" [zstr (s16 (u16 z))]
  | INeon   => call "vdupq_n_u16" [zstr (u16 z)]
  end.

Fixpoint pr (i : isa) (e : kexpr) : string :=
  match e with
  | KX          => "x"
  | KP          => "p"
  | KConst z    => pr_const i z
  | KAnd a b    => pr_bin i OAnd (pr i a) (pr i b)
  | KOr a b     => pr_bin i OOr (pr i a) (pr i b)
  | KXor a b    => pr_bin i OXor (pr i a) (pr i b)
  | KAndNot a b => pr_bin i OAndNot (pr i a) (pr i b)
  | KAdd a b    => pr_bin i OAdd (pr i a) (pr i b)
  | KSub a b    => pr_bin i OSub (pr i a) (pr i b)
  | KAddSat a b => pr_bin i OAddSat (pr i a) (pr i b)
  | KMaxS a b   => pr_bin i OMaxS (pr i a) (pr i b)
  | KSra n a    => pr_sra i n (pr i a)
  | KCmpEq a b  => pr_bin i OCmpEq (pr i a) (pr i b)
  end.

(* --------------------------------------------------------------------- *)
(* 4. Headers                                                            *)
(* --------------------------------------------------------------------- *)

Definition pr_load (i : isa) : string :=
  match i with
  | IScalar => "src[i]"
  | IAvx2   => "_mm256_loadu_si256((const __m256i *)(src + i))"
  | IAvx512 => "_mm512_loadu_si512((const void *)(src + i))"
  | INeon   => "vld1q_u16(src + i)"
  end.

Definition pr_store (i : isa) (v : string) : string :=
  match i with
  | IScalar => cat ["dst[i] = "; v]
  | IAvx2   => cat ["_mm256_storeu_si256((__m256i *)(dst + i), "; v; ")"]
  | IAvx512 => cat ["_mm512_storeu_si512((void *)(dst + i), "; v; ")"]
  | INeon   => cat ["vst1q_u16(dst + i, "; v; ")"]
  end.

Definition pr_set1 (i : isa) (s : string) : string :=
  match i with
  | IScalar => s
  | IAvx2   => cat ["_mm256_set1_epi16((short)"; s; ")"]
  | IAvx512 => cat ["_mm512_set1_epi16((short)"; s; ")"]
  | INeon   => cat ["vdupq_n_u16("; s; ")"]
  end.

Definition fname (k : kernel) (suffix : string) : string :=
  cat ["ptlf_"; k_name k; "_"; suffix].

Definition sig_tail (k : kernel) (p : string) : string :=
  if k_param k then cat [", uint16_t "; p] else "".

Definition arg_tail (k : kernel) (p : string) : string :=
  if k_param k then cat [", "; p] else "".

Definition array_sig (k : kernel) (name p : string) : string :=
  cat ["static inline void "; name;
       "(uint16_t * dst, const uint16_t * src, size_t n"; sig_tail k p; ") {"].

Definition pr_kernel_scalar (k : kernel) : string :=
  lines [
    cat ["static inline uint16_t "; fname k "1"; "(uint16_t x"; sig_tail k "p"; ") {"];
    cat ["    return "; pr IScalar (k_body k); ";"];
    "}";
    "";
    array_sig k (fname k "scalar") "p";
    "    for (size_t i = 0; i < n; i++) {";
    cat ["        dst[i] = "; fname k "1"; "(src[i]"; arg_tail k "p"; ");"];
    "    }";
    "}";
    ""
  ].

Definition pr_kernel_vec (i : isa) (k : kernel) : string :=
  let w := zstr (isa_lanes i) in
  lines (app
    [array_sig k (fname k (isa_name i)) "p0"]
    (app
      (if k_param k
       then [cat ["    const "; isa_vec i; " p = "; pr_set1 i "p0"; ";"]]
       else [])
      [ "    size_t i = 0;";
        cat ["    for (; i + "; w; " <= n; i += "; w; ") {"];
        cat ["        const "; isa_vec i; " x = "; pr_load i; ";"];
        cat ["        "; pr_store i (pr i (k_body k)); ";"];
        "    }";
        "    for (; i < n; i++) {";
        cat ["        dst[i] = "; fname k "1"; "(src[i]"; arg_tail k "p0"; ");"];
        "    }";
        "}";
        "" ])).

Definition banner : list string := [
  "// Generated by docs/ptlf-spec/ptlf_emit.v from ptlf_kernel.v. Do not edit.";
  "// Each kernel is proved equal to its spec op on every 16-bit code.";
  "#pragma once";
  ""
].

Definition scalar_prelude : list string := [
  "#include <stddef.h>";
  "#include <stdint.h>";
  "";
  "static inline uint16_t ptlf_and16(uint16_t a, uint16_t b) { return (uint16_t)(a & b); }";
  "static inline uint16_t ptlf_or16(uint16_t a, uint16_t b) { return (uint16_t)(a | b); }";
  "static inline uint16_t ptlf_xor16(uint16_t a, uint16_t b) { return (uint16_t)(a ^ b); }";
  "static inline uint16_t ptlf_andnot16(uint16_t a, uint16_t b) { return (uint16_t)(~a & b); }";
  "static inline uint16_t ptlf_add16(uint16_t a, uint16_t b) { return (uint16_t)(a + b); }";
  "static inline uint16_t ptlf_sub16(uint16_t a, uint16_t b) { return (uint16_t)(a - b); }";
  "static inline uint16_t ptlf_cmpeq16(uint16_t a, uint16_t b) { return (uint16_t)(a == b ? 65535 : 0); }";
  "static inline uint16_t ptlf_maxs16(uint16_t a, uint16_t b) { return (int16_t)a > (int16_t)b ? a : b; }";
  "static inline uint16_t ptlf_sra16(uint16_t a, int n) { return (uint16_t)((int32_t)(int16_t)a >> n); }";
  "";
  "static inline uint16_t ptlf_adds16(uint16_t a, uint16_t b) {";
  "    int32_t s = (int32_t)(int16_t)a + (int32_t)(int16_t)b;";
  "    if (s > 32767) { s = 32767; }";
  "    if (s < -32768) { s = -32768; }";
  "    return (uint16_t)s;";
  "}";
  ""
].

Definition header (i : isa) : string :=
  match i with
  | IScalar =>
      cat [lines (app banner scalar_prelude); cat (map pr_kernel_scalar kernels)]
  | _ =>
      cat [lines (app banner [
             cat ["#include "; isa_include i];
             "";
             "#include ""../scalar/ptlf_kernels.h""";
             "" ]);
           cat (map (pr_kernel_vec i) kernels)]
  end.

Definition dispatch_case (kw : string) (i : isa) : list string := [
  cat [kw; " "; isa_guard i];
  cat ["#include """; isa_name i; "/ptlf_kernels.h"""];
  cat ["#define PTLF_ISA """; isa_name i; """"];
  cat ["#define PTLF_KERNEL(name) ptlf_##name##_"; isa_name i]
].

Definition pr_wrapper (k : kernel) : string :=
  lines [
    array_sig k (cat ["ptlf_"; k_name k]) "p";
    cat ["    PTLF_KERNEL("; k_name k; ")(dst, src, n"; arg_tail k "p"; ");"];
    "}";
    ""
  ].

Definition dispatch_header : string :=
  cat [
    lines (app banner (app
      ["#include ""scalar/ptlf_kernels.h"""; ""]
      (app (dispatch_case "#if" IAvx512)
      (app (dispatch_case "#elif" IAvx2)
      (app (dispatch_case "#elif" INeon)
      [ "#else";
        "#define PTLF_ISA ""scalar""";
        "#define PTLF_KERNEL(name) ptlf_##name##_scalar";
        "#endif";
        "";
        "// Lane parameter of ptlf_shift_rung for a shift of dq rungs.";
        "static inline uint16_t ptlf_rung_delta(int dq) {";
        cat ["    if (dq < "; zstr (- RUNG_SAT); ") { dq = "; zstr (- RUNG_SAT); "; }"];
        cat ["    if (dq > "; zstr RUNG_SAT; ") { dq = "; zstr RUNG_SAT; "; }"];
        cat ["    int d = dq * "; zstr RUNGS16; ";"];
        "    if (d > 32767) { d = 32767; }";
        "    return (uint16_t)d;";
        "}";
        "" ])))));
    cat (map pr_wrapper kernels)
  ].

(* Edge codes, then 180 codes from a 31-bit LCG. *)
Definition tv_edges : list Z := [
  0; 1; 2; 255; 256; 257; 8191; 8192; 16383; 16384; 16385; 16640; 24575;
  24576; 32766; 32767; 32768; 32769; 32770; 49152; 49153; 65534; 65535
].

Fixpoint lcg (n : nat) (s : Z) : list Z :=
  match n with
  | O => []
  | S n' =>
      let s' := (s * 1103515245 + 12345) mod 2147483648 in
      (s' / 32768) mod 65536 :: lcg n' s'
  end.

Definition tv_in : list Z := app tv_edges (lcg 180 20261201).

Fixpoint num_rows (fuel : nat) (l : list Z) : list string :=
  match fuel, l with
  | O, _ | _, [] => []
  | S fuel', _ =>
      cat ["    "; String.concat ", " (map zstr (firstn 12 l)); ","]
        :: num_rows fuel' (skipn 12 l)
  end.

Definition rows (l : list Z) : list string := num_rows (List.length l) l.

Definition tv_kernel (k : kernel) : list string :=
  if k_param k then
    app
      [cat ["static const int ptlf_tv_"; k_name k; "_p[] = {"]]
    (app (rows (k_tv_params k))
    (app
      ["};"; "";
       cat ["static const uint16_t ptlf_tv_"; k_name k; "[][PTLF_TV_N] = {"]]
    (app
      (List.concat (map (fun p => app ["    {"]
                             (app (rows (map (k_spec k p) tv_in)) ["    },"]))
                   (k_tv_params k)))
      ["};"; ""])))
  else
    app
      [cat ["static const uint16_t ptlf_tv_"; k_name k; "[PTLF_TV_N] = {"]]
    (app (rows (map (k_spec k 0) tv_in)) ["};"; ""]).

Definition tv_header : string :=
  lines (app
    [ "// Generated by docs/ptlf-spec/ptlf_emit.v. Do not edit.";
      "// Outputs are computed by the spec ops of ptlf_ops.v and ptlf_mformats.v.";
      "#pragma once";
      "";
      "#include <stdint.h>";
      "";
      cat ["#define PTLF_TV_N "; zstr (Z.of_nat (List.length tv_in))];
      "";
      "static const uint16_t ptlf_tv_in[PTLF_TV_N] = {" ]
    (app (rows tv_in)
    (app ["};"; ""] (List.concat (map tv_kernel kernels))))).

(* Path under ggml/src/ptlf, and the file text. *)
Definition ptlf_files : list (string * string) := [
  ("scalar/ptlf_kernels.h", header IScalar);
  ("avx2/ptlf_kernels.h",   header IAvx2);
  ("avx512/ptlf_kernels.h", header IAvx512);
  ("neon/ptlf_kernels.h",   header INeon);
  ("ptlf.h",                dispatch_header);
  ("ptlf_test_vectors.h",   tv_header)
].
