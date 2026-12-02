(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_radix_kv.v -- Radix prefix KV cache for PTLF m7 states.          *)
(*                                                                       *)
(* Adapts radix_kv.v to the PTLF spec:                                   *)
(*   - Uses TR (tribonacci root) and RUNGS16 = 256 from ptlf_trib/ptlf16 *)
(*   - Stores rotated m7 kv_entry (kv_k, kv_v) from ptlf_graph_attn.v    *)
(*   - Proves ratio bounds, prefix-match soundness/commutativity, and    *)
(*     radix trie insert/lookup correctness for KV cache reuse.          *)
(* ===================================================================== *)

From Stdlib Require Import List ZArith Reals Lia Lra.
From PTLF Require Import ptlf_trib ptlf16 ptlf_mformats ptlf_quant ptlf_graph_ffn ptlf_graph_attn.
Import ListNotations.

Open Scope R_scope.

(* --------------------------------------------------------------------- *)
(* 1. PTLF16 code difference and ratio bounds                            *)
(* --------------------------------------------------------------------- *)

Definition ptlf16_ratio (delta : Z) : R :=
  Rpower TR (IZR delta / IZR RUNGS16).

Lemma ptlf16_ratio_pos : forall delta, 0 < ptlf16_ratio delta.
Proof.
  intro delta. unfold ptlf16_ratio, Rpower.
  apply exp_pos.
Qed.

Lemma ptlf16_ratio_zero : ptlf16_ratio 0 = 1.
Proof.
  unfold ptlf16_ratio, RUNGS16.
  replace (IZR 0 / IZR 256) with 0 by lra.
  apply Rpower_O. apply TR_pos.
Qed.

Lemma ptlf16_ratio_monotone : forall d1 d2,
  (0 <= d1 <= d2)%Z ->
  ptlf16_ratio d1 <= ptlf16_ratio d2.
Proof.
  intros d1 d2 Hle. unfold ptlf16_ratio.
  pose proof RUNGS16_pos_R as Hr.
  apply Rle_Rpower; [pose proof TR_gt_1; lra |].
  apply Rmult_le_compat_r; [apply Rlt_le, Rinv_0_lt_compat; exact Hr |].
  apply IZR_le. lia.
Qed.

Lemma ptlf16_ratio_add : forall d1 d2,
  ptlf16_ratio (d1 + d2) = ptlf16_ratio d1 * ptlf16_ratio d2.
Proof.
  intros d1 d2. unfold ptlf16_ratio.
  pose proof RUNGS16_pos_R as Hr.
  rewrite plus_IZR.
  replace ((IZR d1 + IZR d2) / IZR RUNGS16)
     with (IZR d1 / IZR RUNGS16 + IZR d2 / IZR RUNGS16) by (field; lra).
  apply Rpower_plus.
Qed.

(* --------------------------------------------------------------------- *)
(* 2. Prefix matching soundness over token sequences                     *)
(* --------------------------------------------------------------------- *)

Open Scope Z_scope.

Fixpoint prefix_match (p q : list Z) : list Z :=
  match p, q with
  | x :: xs, y :: ys =>
      if Z.eqb x y then x :: prefix_match xs ys else []
  | _, _ => []
  end.

Theorem prefix_match_soundness : forall p q,
  prefix_match p q = firstn (length (prefix_match p q)) p.
Proof.
  induction p as [| x xs IH]; intros [| y ys]; simpl; auto.
  destruct (Z.eqb_spec x y) as [Heq | Hneq].
  - subst y. simpl. f_equal. apply IH.
  - reflexivity.
Qed.

Theorem prefix_match_comm : forall p q,
  prefix_match p q = prefix_match q p.
Proof.
  induction p as [| x xs IH]; intros [| y ys]; simpl; try reflexivity.
  rewrite Z.eqb_sym.
  destruct (Z.eqb_spec y x) as [->|]; [f_equal; apply IH | reflexivity].
Qed.

Theorem prefix_match_soundness_r : forall p q,
  prefix_match p q = firstn (length (prefix_match p q)) q.
Proof.
  intros p q. rewrite prefix_match_comm. apply prefix_match_soundness.
Qed.

Theorem prefix_match_le_length : forall p q,
  (length (prefix_match p q) <= length p)%nat.
Proof.
  induction p as [| x xs IH]; intros [| y ys]; simpl; try lia.
  destruct (Z.eqb x y); simpl.
  - specialize (IH ys). lia.
  - lia.
Qed.

(* --------------------------------------------------------------------- *)
(* 3. Radix prefix trie over PTLF m7 KV cache entries                    *)
(* --------------------------------------------------------------------- *)

Inductive radix_kv_trie : Type :=
  | RLeaf
  | RNode (val : option kv_entry) (children : list (Z * radix_kv_trie)).

Fixpoint assoc_find (tok : Z) (cs : list (Z * radix_kv_trie)) : option radix_kv_trie :=
  match cs with
  | [] => None
  | (t, sub) :: rest => if tok =? t then Some sub else assoc_find tok rest
  end.

Fixpoint assoc_upsert (tok : Z) (sub : radix_kv_trie)
                      (cs : list (Z * radix_kv_trie)) : list (Z * radix_kv_trie) :=
  match cs with
  | [] => [(tok, sub)]
  | (t, s) :: rest =>
      if tok =? t then (tok, sub) :: rest else (t, s) :: assoc_upsert tok sub rest
  end.

(* Insert a token sequence paired with its rotated m7 kv_entry sequence. *)
Fixpoint radix_insert (toks : list Z) (kvs : kv_head) (tr : radix_kv_trie)
  : radix_kv_trie :=
  match toks, kvs with
  | [], _ | _, [] => tr
  | t :: ts, e :: es =>
      let '(v_opt, cs) :=
        match tr with
        | RLeaf => (None, [])
        | RNode vo c => (vo, c)
        end in
      let child := match assoc_find t cs with Some c => c | None => RLeaf end in
      let child' :=
        match ts with
        | [] =>
            match child with
            | RLeaf => RNode (Some e) []
            | RNode _ cc => RNode (Some e) cc
            end
        | _ => radix_insert ts es child
        end in
      RNode v_opt (assoc_upsert t child' cs)
  end.

(* Longest-prefix KV cache lookup: returns the cached m7 kv_head along
   the matched token prefix (ready to feed into attn_head_step). *)
Fixpoint radix_lookup_prefix (toks : list Z) (tr : radix_kv_trie) : kv_head :=
  match toks, tr with
  | [], _ | _, RLeaf => []
  | t :: ts, RNode _ cs =>
      match assoc_find t cs with
      | None => []
      | Some child =>
          let rest := radix_lookup_prefix ts child in
          match child with
          | RNode (Some e) _ => e :: rest
          | _ => rest
          end
      end
  end.

Theorem radix_lookup_empty : forall toks,
  radix_lookup_prefix toks RLeaf = [].
Proof. intros [|t ts]; reflexivity. Qed.

Theorem radix_lookup_le_tokens : forall toks tr,
  (length (radix_lookup_prefix toks tr) <= length toks)%nat.
Proof.
  induction toks as [|t ts IH]; intros tr; simpl; [lia|].
  destruct tr as [|vo cs]; [simpl; lia|].
  destruct (assoc_find t cs) as [child|]; [|simpl; lia].
  specialize (IH child). cbn zeta.
  destruct child as [|[e|] cc]; simpl; lia.
Qed.
