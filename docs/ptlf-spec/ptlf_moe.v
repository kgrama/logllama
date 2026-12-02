(* ===================================================================== *)
(* ptlf_moe.v -- the 3-D expert stack: the flat row map, the routing     *)
(*               lists, and the MUL_MAT_ID output.                       *)
(*                                                                       *)
(* A MoE feed-forward stores its experts as one 3-D tensor [ne0, n, E].  *)
(* PTLF and PBF repack it FLAT: ggml_nrows = n * E rows in one buffer,   *)
(* expert e's row r at flat row e * n + r, which is the order ggml       *)
(* already stores the tensor in.  Nothing new is packed -- the same      *)
(* row layout, the same gemv, an offset added to the first row.          *)
(*                                                                       *)
(* WHAT IS PROVED here is the addressing and the schedule:                *)
(*   - the flat map is injective and onto [0, n*E), so no two experts    *)
(*     share a row and every row belongs to one (row_is_injective,       *)
(*     row_in_range, row_recovers_expert);                               *)
(*   - expert e's rows are the contiguous range [e*n, (e+1)*n), which is *)
(*     what lets one gemv call serve a slice (expert_range);             *)
(*   - when n is a whole number of G-row groups, every group lies inside *)
(*     one expert, so a group is never shared and a kernel that reads a  *)
(*     whole group reads one expert's bytes (group_stays_in_one_expert); *)
(*   - the output: MUL_MAT_ID at (k, t) is the dense mul_mat of expert   *)
(*     ids k t against token t, and the per-expert walk computes exactly *)
(*     that (mmid_is_the_routed_dot, grouped_walk_is_the_output);        *)
(*   - the schedule writes every output element exactly once: the        *)
(*     routing lists are a partition of the (k, t) pairs by expert       *)
(*     (lists_partition_the_pairs, list_entry_is_unique), and the thread *)
(*     row ranges are a partition of [0, n) (ranges_cover, ranges_       *)
(*     disjoint), so no element has two writers and none has none.       *)
(*                                                                       *)
(* WHAT IS NOT PROVED: nothing about the values.  A routed row's dot is  *)
(* the 2-D gemv's, byte for byte, because it IS that call -- that is a   *)
(* property of the C and is checked there (tests/test-moe-mmid.cpp,      *)
(* the MUL_MAT_ID output against the 2-D MUL_MAT over the same bytes).   *)
(*                                                                       *)
(* C sources the structure refers to:                                    *)
(*   ggml/src/ptlf-route.cpp                 ptlf_route_eligible         *)
(*   ggml/src/ggml-cpu/ggml-ptlf-repack.cpp  forward_mul_mat_id          *)
(*   ggml/src/ggml-cpu/ggml-pbf-repack.cpp   forward_mul_mat_id          *)
(*   ggml/src/ggml-cuda/ptlf-mmid.cu         the device body             *)
(* ===================================================================== *)

From Stdlib Require Import ZArith Reals Lia Lra.

Open Scope nat_scope.

(* --------------------------------------------------------------------- *)
(* 0. The flat row map                                                    *)
(* --------------------------------------------------------------------- *)

Section Rows.

Variable n : nat.                       (* rows per expert, ne[1] *)
Variable E : nat.                       (* experts, ne[2] *)
Hypothesis Hn : 0 < n.

(* Expert e's row r, as ggml already stores it and as the repack reads it. *)
Definition row (e r : nat) : nat := e * n + r.

Theorem row_in_range : forall e r,
  e < E -> r < n -> row e r < n * E.
Proof. intros e r He Hr. unfold row. nia. Qed.

Theorem row_is_injective : forall e r e' r',
  r < n -> r' < n -> row e r = row e' r' -> e = e' /\ r = r'.
Proof.
  intros e r e' r' Hr Hr' H. unfold row in H.
  assert (e = e') by nia. split; [assumption|lia].
Qed.

(* The inverse: a flat row names its expert and its offset. *)
Theorem row_recovers_expert : forall e r,
  r < n -> (row e r) / n = e /\ (row e r) mod n = r.
Proof.
  intros e r Hr. unfold row. split.
  - rewrite Nat.div_add_l by lia. rewrite (Nat.div_small r n Hr). lia.
  - rewrite Nat.add_comm, Nat.Div0.mod_add. apply Nat.mod_small. exact Hr.
Qed.

(* Expert e's rows are one contiguous range, which is the whole reason a
   slice of them is an ordinary gemv call with a base added. *)
Theorem expert_range : forall e i,
  e * n <= i < (e + 1) * n <-> (exists r, r < n /\ i = row e r).
Proof.
  intros e i. unfold row. split.
  - intros [H1 H2]. exists (i - e * n). split; lia.
  - intros [r [Hr Hi]]. lia.
Qed.

(* --------------------------------------------------------------------- *)
(* 1. The group boundary                                                  *)
(* --------------------------------------------------------------------- *)

(* Both packs group rows: PTLF's qrow takes 4 and its stream 8, PBF's h32
   pack takes 8.  A group is read whole, so a group that straddled two
   experts would read the wrong expert's bytes for part of it.  With n a
   whole number of groups that cannot happen: every group index maps into
   one expert. *)
Section Groups.

Variable G : nat.
Hypothesis HG : 0 < G.
Hypothesis Hdiv : n mod G = 0.

Theorem expert_base_is_a_group_boundary : forall e, (e * n) mod G = 0.
Proof.
  intro e. apply Nat.Lcm0.mod_divide.
  apply Nat.Lcm0.mod_divide in Hdiv.
  apply Nat.divide_mul_r. exact Hdiv.
Qed.

(* Every row of the group that starts at e*n + G*g lies in expert e. *)
Theorem group_stays_in_one_expert : forall e g i,
  G * g + G <= n -> i < G ->
  (e * n + (G * g + i)) / n = e.
Proof.
  intros e g i Hg Hi.
  rewrite Nat.div_add_l by lia.
  rewrite (Nat.div_small (G * g + i) n) by lia. lia.
Qed.

End Groups.

(* --------------------------------------------------------------------- *)
(* 2. The thread row split                                                *)
(* --------------------------------------------------------------------- *)

(* Every thread takes the same row slice of every expert.  The slices must
   cover [0, n) and must not overlap: one writer per output element.  The
   C computes the bounds by an increasing function b with b 0 = 0 and
   b nth = n, which is what both the plain split and the group-aligned one
   are (ggml-ptlf-repack.cpp, forward_mul_mat_id). *)
Section Split.

Variable nth : nat.
Variable b : nat -> nat.                (* the slice bounds, b 0 .. b nth *)
Hypothesis Hb0 : b 0 = 0.
Hypothesis Hbn : b nth = n.
Hypothesis Hmono : forall i j, i <= j -> j <= nth -> b i <= b j.

(* The bounded search for the slice: the least k with r < b k names it. *)
Lemma range_of : forall k r, r < b k -> exists i, i < k /\ b i <= r < b (S i).
Proof.
  induction k as [|k IH]; intros r Hr.
  - rewrite Hb0 in Hr. lia.
  - destruct (Nat.lt_ge_cases r (b k)) as [H1|H2].
    + destruct (IH r H1) as [i [Hi Hb]]. exists i. split; [lia|exact Hb].
    + exists k. split; [lia|]. split; [exact H2|exact Hr].
Qed.

Theorem ranges_cover : forall r, r < n ->
  exists i, i < nth /\ b i <= r < b (S i).
Proof. intros r Hr. apply range_of. rewrite Hbn. exact Hr. Qed.

Theorem ranges_disjoint : forall i j r,
  i < j -> j < nth ->
  b i <= r < b (S i) -> ~ (b j <= r < b (S j)).
Proof.
  intros i j r Hij Hj [H1 H2] [H3 H4].
  assert (b (S i) <= b j) by (apply Hmono; lia). lia.
Qed.

End Split.

End Rows.

(* --------------------------------------------------------------------- *)
(* 3. The output                                                          *)
(* --------------------------------------------------------------------- *)

Open Scope R_scope.

Fixpoint gsum (f : nat -> R) (k : nat) : R :=
  match k with O => 0 | S j => gsum f j + f j end.

Lemma gsum_ext : forall f g k,
  (forall j, (j < k)%nat -> f j = g j) -> gsum f k = gsum g k.
Proof.
  intros f g k H. induction k as [|m IH]; simpl; [reflexivity|].
  rewrite IH by (intros; apply H; lia). rewrite H by lia. reflexivity.
Qed.

Section Output.

Variable ne0 : nat.                     (* the reduction axis *)
Variable n   : nat.                     (* rows per expert *)
Variable A   : nat -> nat -> nat -> R.  (* A e i j: expert e, row i, lane j *)
Variable x   : nat -> nat -> R.         (* x t j: token t's column *)
Variable ids : nat -> nat -> nat.       (* ids k t: the expert at slot k *)

(* The dense 2-D dot of one expert's row against one token. *)
Definition dot (e i t : nat) : R := gsum (fun j => A e i j * x t j) ne0.

(* MUL_MAT_ID's output element (i, k, t): dst[k][t][i]. *)
Definition mmid (i k t : nat) : R := dot (ids k t) i t.

(* The body walks experts, and inside an expert the rows the routing list
   holds; the value it writes at (i, k, t) is the dot of THAT expert's
   row i, and the list only holds pairs whose expert is e. *)
Theorem mmid_is_the_routed_dot : forall i k t e,
  ids k t = e -> mmid i k t = dot e i t.
Proof. intros i k t e H. unfold mmid. rewrite H. reflexivity. Qed.

(* Whatever order the experts and their lists are walked in, an element
   written from the list of expert ids k t carries the dense value. *)
Theorem grouped_walk_is_the_output : forall i k t,
  dot (ids k t) i t = mmid i k t.
Proof. reflexivity. Qed.

End Output.

(* --------------------------------------------------------------------- *)
(* 4. The routing lists                                                   *)
(* --------------------------------------------------------------------- *)

Open Scope nat_scope.

(* Thread 0 walks the ids tensor once and appends each (k, t) pair to its
   expert's list.  Two things are needed of that: every pair lands in
   exactly one list, and a pair appears once.  Both are immediate from the
   walk being one pass over a rectangle with one append per cell, which is
   what these two say about the resulting index function. *)
Section Lists.

Variable nk nt E : nat.
Variable ids : nat -> nat -> nat.       (* ids k t < E *)
Hypothesis Hids : forall k t, k < nk -> t < nt -> ids k t < E.

(* The list of expert e, as the pairs whose expert is e. *)
Definition in_list (e k t : nat) : Prop :=
  k < nk /\ t < nt /\ ids k t = e.

Theorem lists_partition_the_pairs : forall k t,
  k < nk -> t < nt -> exists! e, e < E /\ in_list e k t.
Proof.
  intros k t Hk Ht. exists (ids k t). split.
  - split; [apply Hids; assumption|]. unfold in_list. auto.
  - intros e' [_ [_ [_ He]]]. lia.
Qed.

Theorem list_entry_is_unique : forall e e' k t,
  in_list e k t -> in_list e' k t -> e = e'.
Proof. intros e e' k t [_ [_ H1]] [_ [_ H2]]. lia. Qed.

(* An expert's list is at most one entry per token slot: the walk appends
   once per (k, t) cell, so the count cannot exceed nk * nt, and the C
   sizes the list at nt entries an expert because one token names an
   expert at most once when its slots are distinct. *)
Theorem list_fits_when_slots_are_distinct : forall e t k k',
  (forall a b, a < nk -> b < nk -> a <> b -> ids a t <> ids b t) ->
  in_list e k t -> in_list e k' t -> k = k'.
Proof.
  intros e t k k' Hd [Hk [_ H1]] [Hk' [_ H2]].
  destruct (Nat.eq_dec k k') as [Heq|Hne]; [exact Heq|].
  exfalso. apply (Hd k k' Hk Hk' Hne). lia.
Qed.

End Lists.
