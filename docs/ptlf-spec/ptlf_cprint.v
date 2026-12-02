(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_cprint.v -- C printer for the lane kernels of ptlf_kernel.v.     *)
(*                                                                       *)
(* Prints each kernel expression as plain C with no intrinsics, one      *)
(* lane function and one loop per kernel, plus a header of test vectors. *)
(* The test vector outputs come from the spec ops, not from the kernels. *)
(* ptlf_emit.v writes the text out.                                      *)
(*                                                                       *)
(* Covers:                                                               *)
(*   1. Strings and numbers                                              *)
(*   2. Kernel table and its correctness                                 *)
(*   3. Expression printer                                               *)
(*   4. Kernel and test vector headers                                   *)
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

Definition pr_bin (f a b : string) : string := call f [a; b].

Fixpoint pr (e : kexpr) : string :=
  match e with
  | KX          => "x"
  | KP          => "p"
  | KConst z    => cat ["(uint16_t)"; zstr (u16 z)]
  | KAnd a b    => pr_bin "ptlf_and16" (pr a) (pr b)
  | KOr a b     => pr_bin "ptlf_or16" (pr a) (pr b)
  | KXor a b    => pr_bin "ptlf_xor16" (pr a) (pr b)
  | KAndNot a b => pr_bin "ptlf_andnot16" (pr a) (pr b)
  | KAdd a b    => pr_bin "ptlf_add16" (pr a) (pr b)
  | KSub a b    => pr_bin "ptlf_sub16" (pr a) (pr b)
  | KAddSat a b => pr_bin "ptlf_adds16" (pr a) (pr b)
  | KMaxS a b   => pr_bin "ptlf_maxs16" (pr a) (pr b)
  | KSra n a    => call "ptlf_sra16" [pr a; zstr n]
  | KCmpEq a b  => pr_bin "ptlf_cmpeq16" (pr a) (pr b)
  end.

(* --------------------------------------------------------------------- *)
(* 4. Headers                                                            *)
(* --------------------------------------------------------------------- *)

Definition fname (k : kernel) (suffix : string) : string :=
  cat ["ptlf_"; k_name k; "_"; suffix].

Definition sig_tail (k : kernel) (p : string) : string :=
  if k_param k then cat [", uint16_t "; p] else "".

Definition arg_tail (k : kernel) (p : string) : string :=
  if k_param k then cat [", "; p] else "".

Definition array_sig (k : kernel) (name p : string) : string :=
  cat ["static inline void "; name;
       "(uint16_t * dst, const uint16_t * src, size_t n"; sig_tail k p; ") {"].

(* One lane function and one plain loop per kernel, no intrinsics. *)
Definition pr_kernel (k : kernel) : string :=
  lines [
    cat ["static inline uint16_t "; fname k "1"; "(uint16_t x"; sig_tail k "p"; ") {"];
    cat ["    return "; pr (k_body k); ";"];
    "}";
    "";
    array_sig k (cat ["ptlf_"; k_name k]) "p";
    "    for (size_t i = 0; i < n; i++) {";
    cat ["        dst[i] = "; fname k "1"; "(src[i]"; arg_tail k "p"; ");"];
    "    }";
    "}";
    ""
  ].

Definition banner : list string := [
  "// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0";
  "// Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF.";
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

Definition rung_delta_lines : list string := [
  "// Lane parameter of ptlf_shift_rung for a shift of dq rungs.";
  "static inline uint16_t ptlf_rung_delta(int dq) {";
  cat ["    if (dq < "; zstr (- RUNG_SAT); ") { dq = "; zstr (- RUNG_SAT); "; }"];
  cat ["    if (dq > "; zstr RUNG_SAT; ") { dq = "; zstr RUNG_SAT; "; }"];
  cat ["    int d = dq * "; zstr RUNGS16; ";"];
  "    if (d > 32767) { d = 32767; }";
  "    return (uint16_t)d;";
  "}";
  ""
].

Definition header : string :=
  cat [lines (app banner (app scalar_prelude rung_delta_lines));
       cat (map pr_kernel kernels)].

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
    [ "// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0";
      "// Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF.";
      "// Generated by docs/ptlf-spec/ptlf_emit.v. Do not edit.";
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
  ("ptlf.h",              header);
  ("ptlf_test_vectors.h", tv_header)
].
