(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_emit.v -- Writes the files of ptlf_cprint.v to standard output.  *)
(*                                                                       *)
(* Each file is one line "@@FILE <path>" and then the file text.         *)
(* emit_kernels.sh splits the stream into ggml/src/ptlf.                 *)
(* ===================================================================== *)

From Stdlib Require Import List String Ascii.
From PTLF Require Import ptlf_cprint.
From Ltac2 Require Import Ltac2.

Ltac2 bit (b : constr) : int :=
  match! b with
  | true => 1
  | false => 0
  end.

Ltac2 ascii_code (a : constr) : int :=
  match! a with
  | Ascii ?b0 ?b1 ?b2 ?b3 ?b4 ?b5 ?b6 ?b7 =>
      Int.add (bit b0) (Int.mul 2 (
      Int.add (bit b1) (Int.mul 2 (
      Int.add (bit b2) (Int.mul 2 (
      Int.add (bit b3) (Int.mul 2 (
      Int.add (bit b4) (Int.mul 2 (
      Int.add (bit b5) (Int.mul 2 (
      Int.add (bit b6) (Int.mul 2 (bit b7))))))))))))))
  end.

Ltac2 rec str_len (s : constr) : int :=
  match! s with
  | EmptyString => 0
  | String _ ?r => Int.add 1 (str_len r)
  end.

Ltac2 rec str_fill (buf : string) (i : int) (s : constr) : unit :=
  match! s with
  | EmptyString => ()
  | String ?a ?r =>
      String.set buf i (Char.of_int (ascii_code a));
      str_fill buf (Int.add i 1) r
  end.

(* s must be a normal form. *)
Ltac2 to_ltac2_string (s : constr) : string :=
  let buf := String.make (str_len s) (Char.of_int 32) in
  str_fill buf 0 s;
  buf.

Ltac2 rec emit_files (l : constr) : unit :=
  match! l with
  | nil => ()
  | (?path, ?text) :: ?r =>
      Message.print (Message.of_string
        (String.app "@@FILE " (to_ltac2_string path)));
      Message.print (Message.of_string (to_ltac2_string text));
      emit_files r
  end.

Goal True.
Proof.
  emit_files (Std.eval_vm None constr:(ptlf_files)).
  exact I.
Qed.
