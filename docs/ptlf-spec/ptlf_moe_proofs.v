(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_moe_proofs.v -- Formal proofs for the C MoE graph ops emitted    *)
(*                      by ptlf_cgraph.v (lines 1042-1255):              *)
(*                                                                       *)
(*   1. ptlf_p16_gt: sign-magnitude integer comparison on PTLF16 codes   *)
(*      matches the strict real order on decode (ptlf16.v), giving a     *)
(*      strict weak order (total up to signed-zero equivalence).         *)
(*   2. ptlf_graph_moe_route_ids_op & ptlf_graph_moe_route_w_op:         *)
(*      greedy top-k expert selection produces nk distinct experts in    *)
(*      [0, E), sorted non-increasing by decoded logit, optimal against  *)
(*      all unselected experts; weight normalization preserves           *)
(*      non-negativity, guards zero sum, and normalizes exact weights    *)
(*      to sum to 1 in [0, 1].                                           *)
(*   3. ptlf_graph_moe_mmid_native_op & ptlf_graph_moe_mmid_m32_op:      *)
(*      - CSR prefix-sum routing lists (counts / offs / cursor / pairs)  *)
(*        implement the exact partition of (k, t) pairs from ptlf_moe.v  *)
(*        (lists_partition_the_pairs, list_entry_is_unique);             *)
(*      - thread row slice r0 = n*ith/nth, r1 = n*(ith+1)/nth satisfies  *)
(*        Hb0, Hbn, Hmono of ptlf_moe.ranges_cover / ranges_disjoint;    *)
(*      - flat row index e*n + r satisfies row_in_range / expert_range;  *)
(*      - combined unique-writer theorem: every output cell (t, k, r)    *)
(*        is written by a unique (ith, e, p).                            *)
(* ===================================================================== *)

From Stdlib Require Import List Bool Arith ZArith Reals Lia Lra.
From PTLF Require Import ptlf_trib ptlf16 ptlf_hadamard ptlf_moe.
Import ListNotations.

(* ===================================================================== *)
(* 1. ptlf_p16_gt: sign-magnitude order on PTLF16 codes                  *)
(* ===================================================================== *)

Section P16Order.

Open Scope Z_scope.

(* Exact Coq transcription of ptlf_p16_gt in ptlf_cgraph.v. *)
Definition p16_sign (c : Z) : Z :=
  if code_r c =? 0 then 0 else if code_neg c then -1 else 1.

Definition ptlf_p16_gt (a b : Z) : bool :=
  let ra := code_r a in
  let rb := code_r b in
  let sa := p16_sign a in
  let sb := p16_sign b in
  if negb (sa =? sb) then (sb <? sa)
  else if 0 <? sa then (rb <? ra)
  else if sa <? 0 then (ra <? rb)
  else false.

(* Exact Coq transcription of p16_le_signed in ptlf_clemmas.v. *)
Definition p16_le_signed (a b : Z) : bool :=
  let ra := code_r a in
  let rb := code_r b in
  if ra =? 0 then orb (negb (code_neg b)) (rb =? 0)
  else if rb =? 0 then code_neg a
  else let na := code_neg a in
       let nb := code_neg b in
       if negb (Bool.eqb na nb) then na
       else if na then (rb <=? ra) else (ra <=? rb).

(* Strict monotonicity of p16_mag (strengthening ptlf16.p16_mag_mono). *)
Theorem p16_mag_strict : forall d e,
  (d < e)%Z -> (p16_mag d < p16_mag e)%R.
Proof.
  intros d e H. unfold p16_mag.
  pose proof (p16_k_range d) as Hkd.
  pose proof (p16_k_range e) as Hke.
  pose proof (pw_pos (p16_q d)) as Hpd.
  pose proof (pw_pos (p16_q e)) as Hpe.
  pose proof (frac16_ge_1 (p16_k d) (proj1 Hkd)) as Hfd.
  pose proof (frac16_ge_1 (p16_k e) (proj1 Hke)) as Hfe.
  assert (Hq : (p16_q d <= p16_q e)%Z).
  { rewrite !p16_q_is_floor. apply Z.div_le_mono; [unfold RUNGS16; lia | lia]. }
  destruct (Z.eq_dec (p16_q d) (p16_q e)) as [Heq|Hne].
  - assert (Hk : (p16_k d < p16_k e)%Z).
    { pose proof (p16_split d). pose proof (p16_split e). rewrite Heq in *. lia. }
    rewrite Heq. apply Rmult_lt_compat_l; [lra|].
    unfold frac16. apply IZR_lt in Hk. pose proof step16_pos. nra.
  - assert (Hlt : (p16_q d + 1 <= p16_q e)%Z) by lia.
    apply Rlt_le_trans with (pw (p16_q d + 1)).
    + rewrite pw_succ. apply Rmult_lt_compat_l; [lra|].
      apply frac16_lt_T. exact (proj2 Hkd).
    + apply Rle_trans with (pw (p16_q e)); [apply pw_mono; exact Hlt|].
      nra.
Qed.

Lemma p16_mag_lt_iff : forall d e,
  (d < e)%Z <-> (p16_mag d < p16_mag e)%R.
Proof.
  intros d e. split; [apply p16_mag_strict|].
  intro Hlt.
  destruct (Z_lt_ge_dec d e) as [H|H]; [exact H|].
  assert (Hle : (e <= d)%Z) by lia.
  pose proof (p16_mag_mono e d Hle). lra.
Qed.

Lemma p16_sign_spec : forall c,
  (p16_sign c = 0 -> decode c = 0%R) /\
  (p16_sign c = 1 -> (0 < decode c)%R) /\
  (p16_sign c = -1 -> (decode c < 0)%R).
Proof.
  intro c. unfold p16_sign, decode.
  destruct (code_r c =? 0) eqn:Hr.
  - split; [intro; reflexivity | split; intro; lia].
  - destruct (code_neg c) eqn:Hn;
      pose proof (p16_mag_pos (code_r c - BIAS16));
      repeat split; intro; try lia; lra.
Qed.

(* Main correctness theorem: ptlf_p16_gt matches real decoded order. *)
Theorem ptlf_p16_gt_spec : forall a b,
  ptlf_p16_gt a b = true <-> (decode b < decode a)%R.
Proof.
  intros a b. unfold ptlf_p16_gt, p16_sign, decode.
  destruct (code_r a =? 0) eqn:Hra; destruct (code_r b =? 0) eqn:Hrb;
  destruct (code_neg a) eqn:Hna; destruct (code_neg b) eqn:Hnb;
  cbn -[Z.ltb Z.eqb p16_mag BIAS16];
  pose proof (p16_mag_pos (code_r a - BIAS16)) as Hpa;
  pose proof (p16_mag_pos (code_r b - BIAS16)) as Hpb;
  try (split; intro Hgt; [discriminate || lra | reflexivity || lra]).
  - (* both negative: decode b < decode a <-> -mag b < -mag a <-> mag a < mag b <-> ra < rb *)
    destruct (Z.ltb_spec (code_r a) (code_r b)); split; intro Hgt; try discriminate.
    + assert (Hm : (p16_mag (code_r a - BIAS16) < p16_mag (code_r b - BIAS16))%R)
        by (apply p16_mag_strict; lia).
      lra.
    + reflexivity.
    + assert (Hm : (p16_mag (code_r a - BIAS16) < p16_mag (code_r b - BIAS16))%R) by lra.
      apply p16_mag_lt_iff in Hm. lia.
  - (* both positive: decode b < decode a <-> mag b < mag a <-> rb < ra *)
    destruct (Z.ltb_spec (code_r b) (code_r a)); split; intro Hgt; try discriminate.
    + apply p16_mag_strict. lia.
    + reflexivity.
    + apply p16_mag_lt_iff in Hgt. lia.
Qed.

Theorem ptlf_p16_gt_false_iff : forall a b,
  ptlf_p16_gt a b = false <-> (decode a <= decode b)%R.
Proof.
  intros a b. split; intro H.
  - destruct (Rle_lt_dec (decode a) (decode b)) as [Hle|Hlt]; [exact Hle|].
    apply ptlf_p16_gt_spec in Hlt. rewrite H in Hlt. discriminate.
  - destruct (ptlf_p16_gt a b) eqn:Hgt; [|reflexivity].
    apply ptlf_p16_gt_spec in Hgt. lra.
Qed.

Theorem ptlf_p16_gt_irrefl : forall a, ptlf_p16_gt a a = false.
Proof. intro a. apply ptlf_p16_gt_false_iff. lra. Qed.

Theorem ptlf_p16_gt_asym : forall a b,
  ptlf_p16_gt a b = true -> ptlf_p16_gt b a = false.
Proof.
  intros a b H. apply ptlf_p16_gt_spec in H.
  apply ptlf_p16_gt_false_iff. lra.
Qed.

Theorem ptlf_p16_gt_trans : forall a b c,
  ptlf_p16_gt a b = true -> ptlf_p16_gt b c = true -> ptlf_p16_gt a c = true.
Proof.
  intros a b c Hab Hbc.
  apply ptlf_p16_gt_spec in Hab. apply ptlf_p16_gt_spec in Hbc.
  apply ptlf_p16_gt_spec. lra.
Qed.

Theorem ptlf_p16_gt_trichotomy : forall a b,
  ptlf_p16_gt a b = true \/ ptlf_p16_gt b a = true \/ decode a = decode b.
Proof.
  intros a b.
  destruct (Rtotal_order (decode b) (decode a)) as [H|[H|H]].
  - left. apply ptlf_p16_gt_spec. exact H.
  - right; right. symmetry; exact H.
  - right; left. apply ptlf_p16_gt_spec. exact H.
Qed.

Theorem ptlf_p16_gt_signed_zero :
  ptlf_p16_gt 0 SIGN16 = false /\ ptlf_p16_gt SIGN16 0 = false.
Proof. split; reflexivity. Qed.

Theorem ptlf_p16_gt_eq_negb_le : forall a b,
  ptlf_p16_gt a b = negb (p16_le_signed a b).
Proof.
  intros a b. unfold ptlf_p16_gt, p16_sign, p16_le_signed.
  destruct (code_r a =? 0) eqn:Hra; destruct (code_r b =? 0) eqn:Hrb;
  destruct (code_neg a) eqn:Hna; destruct (code_neg b) eqn:Hnb;
  cbn -[Z.ltb Z.leb]; try reflexivity;
  [destruct (Z.ltb_spec (code_r a) (code_r b)); destruct (Z.leb_spec (code_r b) (code_r a)); try reflexivity; lia
  |destruct (Z.ltb_spec (code_r b) (code_r a)); destruct (Z.leb_spec (code_r a) (code_r b)); try reflexivity; lia].
Qed.

End P16Order.

(* ===================================================================== *)
(* 2. MoE Router: top-k expert selection and weight normalization        *)
(* ===================================================================== *)

Section MoERouter.

Open Scope nat_scope.

(* Exact transcription of the inner argmax loop in ptlf_graph_moe_route_ids_op:
   scans e = 0 .. E-1, picking the first unused expert with maximal logit. *)
Fixpoint pick_best (lt : nat -> Z) (used : nat -> bool) (E : nat) : option nat :=
  match E with
  | 0 => None
  | S e =>
      let prev := pick_best lt used e in
      if used e then prev
      else match prev with
           | None => Some e
           | Some b => if ptlf_p16_gt (lt e) (lt b) then Some e else Some b
           end
  end.

Lemma pick_best_none : forall lt used E,
  pick_best lt used E = None -> forall e, e < E -> used e = true.
Proof.
  intros lt used E. induction E as [|E IH]; intros H e He; [lia|].
  simpl in H. destruct (used E) eqn:Hu.
  - destruct (Nat.eq_dec e E) as [->|Hne]; [exact Hu | apply IH; [exact H | lia]].
  - destruct (pick_best lt used E) as [b|]; [destruct (ptlf_p16_gt (lt E) (lt b))|]; discriminate.
Qed.

Lemma pick_best_some : forall lt used E b,
  pick_best lt used E = Some b ->
  b < E /\
  used b = false /\
  (forall e, e < E -> used e = false -> (decode (lt e) <= decode (lt b))%R) /\
  (forall e, e < b -> used e = false -> (decode (lt e) < decode (lt b))%R).
Proof.
  intros lt used E. induction E as [|E IH]; intros b Hb; [simpl in Hb; discriminate|].
  simpl in Hb. destruct (used E) eqn:Hu.
  - destruct (IH b Hb) as [Hlt [Hnb [Hmax Htie]]].
    repeat split; try lia; try exact Hnb; try exact Htie.
    intros e He Hne. destruct (Nat.eq_dec e E) as [->|Hneq].
    + rewrite Hu in Hne; discriminate.
    + apply Hmax; [lia | exact Hne].
  - destruct (pick_best lt used E) as [b0|] eqn:Hprev.
    + destruct (IH b0 eq_refl) as [Hlt0 [Hnb0 [Hmax0 Htie0]]].
      destruct (ptlf_p16_gt (lt E) (lt b0)) eqn:Hgt; inversion Hb; subst b.
      * apply ptlf_p16_gt_spec in Hgt.
        repeat split; try lia; try exact Hu.
        -- intros e He Hne. destruct (Nat.eq_dec e E) as [->|Hneq]; [lra|].
           pose proof (Hmax0 e ltac:(lia) Hne). lra.
        -- intros e He Hne.
           pose proof (Hmax0 e ltac:(lia) Hne). lra.
      * apply ptlf_p16_gt_false_iff in Hgt.
        repeat split; try lia; try exact Hnb0; try exact Htie0.
        intros e He Hne. destruct (Nat.eq_dec e E) as [->|Hneq]; [exact Hgt|].
        apply Hmax0; [lia | exact Hne].
    + inversion Hb; subst b.
      pose proof (pick_best_none lt used E Hprev) as Hall.
      repeat split; try lia; try exact Hu.
      * intros e He Hne. destruct (Nat.eq_dec e E) as [->|Hneq]; [lra|].
        rewrite (Hall e ltac:(lia)) in Hne; discriminate.
      * intros e He Hne.
        rewrite (Hall e ltac:(lia)) in Hne; discriminate.
Qed.

Lemma pick_best_exists : forall lt used E,
  (exists e, e < E /\ used e = false) ->
  exists b, pick_best lt used E = Some b.
Proof.
  intros lt used E [e [He Hne]].
  destruct (pick_best lt used E) as [b|] eqn:Hp; [exists b; reflexivity|].
  pose proof (pick_best_none lt used E Hp e He). rewrite H in Hne. discriminate.
Qed.

(* Count unused experts in [0, E). *)
Fixpoint count_unused (used : nat -> bool) (E : nat) : nat :=
  match E with
  | 0 => 0
  | S e => count_unused used e + (if used e then 0 else 1)
  end.

Lemma count_unused_all_false : forall E,
  count_unused (fun _ => false) E = E.
Proof. induction E as [|E IH]; simpl; lia. Qed.

Lemma count_unused_pos_exists : forall used E,
  0 < count_unused used E -> exists e, e < E /\ used e = false.
Proof.
  intros used E. induction E as [|E IH]; simpl; intro H; [lia|].
  destruct (used E) eqn:Hu.
  - destruct (IH ltac:(lia)) as [e [He Hne]]. exists e; split; [lia | exact Hne].
  - exists E; split; [lia | exact Hu].
Qed.

Lemma count_unused_mark : forall used E b,
  b < E -> used b = false ->
  count_unused (fun e => if Nat.eqb e b then true else used e) E + 1 =
  count_unused used E.
Proof.
  intros used E b. induction E as [|E IH]; intros Hb Hnb; [lia|].
  simpl. destruct (Nat.eqb_spec E b) as [->|Hne].
  - rewrite Hnb.
    assert (Hext : count_unused (fun e => if Nat.eqb e b then true else used e) b =
                   count_unused used b).
    { clear Hnb. induction b as [|m IHm]; simpl; [reflexivity|].
      assert (Hsub : forall n, n <= m ->
        count_unused (fun e => if Nat.eqb e (S m) then true else used e) n =
        count_unused used n).
      { induction n as [|n IHn]; intros Hnm; simpl; [reflexivity|].
        rewrite IHn by lia. destruct (Nat.eqb_spec n (S m)); [lia | reflexivity]. }
      rewrite Hsub by lia. destruct (Nat.eqb_spec m (S m)); [lia | reflexivity]. }
    lia.
  - specialize (IH ltac:(lia) Hnb). destruct (used E); lia.
Qed.

(* Exact transcription of the outer k = 0 .. nk-1 loop in ptlf_graph_moe_route_ids_op. *)
Fixpoint route_ids_aux (lt : nat -> Z) (E k : nat) (used : nat -> bool) : list nat :=
  match k with
  | 0 => []
  | S k' =>
      let b := match pick_best lt used E with Some x => x | None => 0 end in
      let used' := fun e => if Nat.eqb e b then true else used e in
      b :: route_ids_aux lt E k' used'
  end.

Definition route_ids (lt : nat -> Z) (E nk : nat) : list nat :=
  route_ids_aux lt E nk (fun _ => false).

Lemma route_ids_aux_length : forall lt E k used,
  length (route_ids_aux lt E k used) = k.
Proof.
  intros lt E k. induction k as [|k IH]; intro used; simpl; [reflexivity|].
  f_equal. apply IH.
Qed.

Theorem route_ids_length : forall lt E nk,
  length (route_ids lt E nk) = nk.
Proof. intros. apply route_ids_aux_length. Qed.

Lemma route_ids_aux_in_valid : forall lt E k used,
  k <= count_unused used E ->
  forall x, In x (route_ids_aux lt E k used) -> x < E /\ used x = false.
Proof.
  intros lt E k. induction k as [|k IH]; intros used Hcnt x Hin; [inversion Hin|].
  simpl in Hin.
  destruct (pick_best_exists lt used E (count_unused_pos_exists used E ltac:(lia))) as [b Hb].
  rewrite Hb in Hin.
  destruct (pick_best_some lt used E b Hb) as [HbE [Hub _]].
  destruct Hin as [<-|Hin'].
  - split; assumption.
  - set (used' := fun e => if Nat.eqb e b then true else used e).
    assert (Hcnt' : k <= count_unused used' E).
    { pose proof (count_unused_mark used E b HbE Hub). fold used' in H. lia. }
    destruct (IH used' Hcnt' x Hin') as [HxE Hux'].
    split; [exact HxE|].
    unfold used' in Hux'. destruct (Nat.eqb_spec x b); [discriminate | exact Hux'].
Qed.

Lemma route_ids_aux_nodup : forall lt E k used,
  k <= count_unused used E ->
  NoDup (route_ids_aux lt E k used).
Proof.
  intros lt E k. induction k as [|k IH]; intros used Hcnt; [constructor|].
  simpl.
  destruct (pick_best_exists lt used E (count_unused_pos_exists used E ltac:(lia))) as [b Hb].
  rewrite Hb.
  destruct (pick_best_some lt used E b Hb) as [HbE [Hub _]].
  set (used' := fun e => if Nat.eqb e b then true else used e).
  assert (Hcnt' : k <= count_unused used' E).
  { pose proof (count_unused_mark used E b HbE Hub). fold used' in H. lia. }
  constructor.
  - intro Hin.
    destruct (route_ids_aux_in_valid lt E k used' Hcnt' b Hin) as [_ Hcontr].
    unfold used' in Hcontr. rewrite Nat.eqb_refl in Hcontr. discriminate.
  - apply IH. exact Hcnt'.
Qed.

Lemma route_ids_aux_head_ge_tail : forall lt E k used,
  k <= count_unused used E ->
  match route_ids_aux lt E k used with
  | [] => True
  | b :: rest => forall x, In x rest -> (decode (lt x) <= decode (lt b))%R
  end.
Proof.
  intros lt E k used Hcnt. destruct k as [|k']; simpl; [exact I|].
  destruct (pick_best_exists lt used E (count_unused_pos_exists used E ltac:(lia))) as [b Hb].
  rewrite Hb.
  destruct (pick_best_some lt used E b Hb) as [HbE [Hub [Hmax _]]].
  set (used' := fun e => if Nat.eqb e b then true else used e).
  assert (Hcnt' : k' <= count_unused used' E).
  { pose proof (count_unused_mark used E b HbE Hub). fold used' in H. lia. }
  intros x Hx.
  destruct (route_ids_aux_in_valid lt E k' used' Hcnt' x Hx) as [HxE Hux'].
  unfold used' in Hux'. destruct (Nat.eqb_spec x b); [discriminate|].
  apply Hmax; assumption.
Qed.

Lemma route_ids_aux_sorted : forall lt E k used,
  k <= count_unused used E ->
  forall i j, i < j -> j < k ->
  (decode (lt (nth j (route_ids_aux lt E k used) 0%nat)) <=
   decode (lt (nth i (route_ids_aux lt E k used) 0%nat)))%R.
Proof.
  intros lt E k. induction k as [|k IH]; intros used Hcnt i j Hij Hj; [lia|].
  simpl.
  destruct (pick_best_exists lt used E (count_unused_pos_exists used E ltac:(lia))) as [b Hb].
  rewrite Hb.
  destruct (pick_best_some lt used E b Hb) as [HbE [Hub [Hmax _]]].
  set (used' := fun e => if Nat.eqb e b then true else used e).
  assert (Hcnt' : k <= count_unused used' E).
  { pose proof (count_unused_mark used E b HbE Hub). fold used' in H. lia. }
  destruct i as [|i']; destruct j as [|j']; try lia.
  - simpl.
    set (x := nth j' (route_ids_aux lt E k used') 0).
    assert (Hin : In x (route_ids_aux lt E k used')).
    { unfold x. apply nth_In. rewrite route_ids_aux_length. lia. }
    destruct (route_ids_aux_in_valid lt E k used' Hcnt' x Hin) as [HxE Hux'].
    unfold used' in Hux'. destruct (Nat.eqb_spec x b); [discriminate|].
    apply Hmax; assumption.
  - simpl. apply IH; [exact Hcnt' | lia | lia].
Qed.

Lemma route_ids_aux_top_k : forall lt E k used,
  k <= count_unused used E ->
  forall e_in e_out,
    In e_in (route_ids_aux lt E k used) ->
    e_out < E -> used e_out = false ->
    ~ In e_out (route_ids_aux lt E k used) ->
    (decode (lt e_out) <= decode (lt e_in))%R.
Proof.
  intros lt E k. induction k as [|k IH]; intros used Hcnt e_in e_out Hin He Hue Hout;
    [inversion Hin|].
  simpl in Hin, Hout.
  destruct (pick_best_exists lt used E (count_unused_pos_exists used E ltac:(lia))) as [b Hb].
  rewrite Hb in Hin, Hout.
  destruct (pick_best_some lt used E b Hb) as [HbE [Hub [Hmax _]]].
  set (used' := fun e => if Nat.eqb e b then true else used e).
  assert (Hcnt' : k <= count_unused used' E).
  { pose proof (count_unused_mark used E b HbE Hub). fold used' in H. lia. }
  destruct Hin as [<-|Hin'].
  - apply Hmax; assumption.
  - apply (IH used' Hcnt' e_in e_out Hin' He).
    + unfold used'. destruct (Nat.eqb_spec e_out b) as [->|]; [exfalso; apply Hout; left; reflexivity | exact Hue].
    + intro Hc. apply Hout. right; exact Hc.
Qed.

(* Main theorems for ptlf_graph_moe_route_ids_op (precondition: nk <= E). *)
Theorem route_ids_in_range : forall lt E nk,
  nk <= E ->
  forall k, k < nk -> nth k (route_ids lt E nk) 0 < E.
Proof.
  intros lt E nk Hnk k Hk.
  unfold route_ids.
  assert (Hin : In (nth k (route_ids_aux lt E nk (fun _ => false)) 0)
                   (route_ids_aux lt E nk (fun _ => false))).
  { apply nth_In. rewrite route_ids_aux_length. exact Hk. }
  eapply route_ids_aux_in_valid; [rewrite count_unused_all_false; exact Hnk | exact Hin].
Qed.

Theorem route_ids_nodup : forall lt E nk,
  nk <= E -> NoDup (route_ids lt E nk).
Proof.
  intros lt E nk Hnk. unfold route_ids.
  apply route_ids_aux_nodup. rewrite count_unused_all_false. exact Hnk.
Qed.

Theorem route_ids_distinct : forall lt E nk,
  nk <= E ->
  forall k1 k2, k1 < nk -> k2 < nk -> k1 <> k2 ->
  nth k1 (route_ids lt E nk) 0 <> nth k2 (route_ids lt E nk) 0.
Proof.
  intros lt E nk Hnk k1 k2 H1 H2 Hne Heq.
  pose proof (route_ids_nodup lt E nk Hnk) as Hnd.
  rewrite (NoDup_nth _ 0) in Hnd.
  apply Hne. apply Hnd; rewrite ?route_ids_length; assumption.
Qed.

Theorem route_ids_sorted : forall lt E nk,
  nk <= E ->
  forall k1 k2, k1 < k2 -> k2 < nk ->
  (decode (lt (nth k2 (route_ids lt E nk) 0%nat)) <=
   decode (lt (nth k1 (route_ids lt E nk) 0%nat)))%R.
Proof.
  intros lt E nk Hnk k1 k2 H12 H2. unfold route_ids.
  apply route_ids_aux_sorted; [rewrite count_unused_all_false; exact Hnk | exact H12 | exact H2].
Qed.

Theorem route_ids_top_k_optimal : forall lt E nk,
  nk <= E ->
  forall e_in e_out,
    In e_in (route_ids lt E nk) ->
    e_out < E -> ~ In e_out (route_ids lt E nk) ->
    (decode (lt e_out) <= decode (lt e_in))%R.
Proof.
  intros lt E nk Hnk e_in e_out Hin He Hout. unfold route_ids in *.
  apply (route_ids_aux_top_k lt E nk (fun _ => false));
    [rewrite count_unused_all_false; exact Hnk | exact Hin | exact He | reflexivity | exact Hout].
Qed.

(* Weight normalization properties for ptlf_graph_moe_route_w_op. *)
Section WeightNorm.

Open Scope R_scope.

Lemma gsum_nonneg : forall (w : nat -> R) nk,
  (forall k, (k < nk)%nat -> 0 <= w k) -> 0 <= gsum w nk.
Proof.
  intros w nk. induction nk as [|m IH]; intro H; simpl; [lra|].
  assert (Hm : 0 <= gsum w m) by (apply IH; intros; apply H; lia).
  assert (Hw : 0 <= w m) by (apply H; lia).
  lra.
Qed.

Lemma gsum_le_elem : forall (w : nat -> R) nk k,
  (forall j, (j < nk)%nat -> 0 <= w j) -> (k < nk)%nat -> w k <= gsum w nk.
Proof.
  intros w nk. induction nk as [|m IH]; intros k Hw Hk; [lia|].
  simpl. destruct (Nat.eq_dec k m) as [->|Hne].
  - pose proof (gsum_nonneg w m (fun j Hj => Hw j ltac:(lia))). lra.
  - pose proof (IH k (fun j Hj => Hw j ltac:(lia)) ltac:(lia)).
    pose proof (Hw m ltac:(lia)). lra.
Qed.

Lemma gsum_scale : forall (w : nat -> R) nk c,
  gsum (fun k => w k / c) nk = gsum w nk / c.
Proof.
  intros w nk c. induction nk as [|m IH]; simpl; [unfold Rdiv; lra|].
  rewrite IH. unfold Rdiv. ring.
Qed.

(* Exact real weight normalization: normalized weights lie in [0, 1] and sum to 1. *)
Theorem route_w_norm_bounds : forall (w : nat -> R) nk k,
  (forall j, (j < nk)%nat -> 0 <= w j) ->
  0 < gsum w nk ->
  (k < nk)%nat ->
  0 <= w k / gsum w nk <= 1.
Proof.
  intros w nk k Hw Hs Hk.
  pose proof (Hw k Hk).
  pose proof (gsum_le_elem w nk k Hw Hk).
  split.
  - unfold Rdiv. apply Rmult_le_pos; [lra | left; apply Rinv_0_lt_compat; lra].
  - apply Rmult_le_reg_r with (gsum w nk); [lra|].
    unfold Rdiv. rewrite Rmult_assoc, Rinv_l by lra. lra.
Qed.

Theorem route_w_norm_sum_one : forall (w : nat -> R) nk,
  0 < gsum w nk ->
  gsum (fun k => w k / gsum w nk) nk = 1.
Proof.
  intros w nk Hs. rewrite gsum_scale. field. lra.
Qed.

Open Scope Z_scope.

(* Exact Coq transcription of C p16_div in ptlf_clemmas.v. *)
Definition p16_div_c (c1 c2 : Z) : Z :=
  let r1 := code_r c1 in
  let r2 := code_r c2 in
  if orb (r1 =? 0) (r2 =? 0) then 0
  else
    let neg := xorb (code_neg c1) (code_neg c2) in
    let r_raw := r1 - r2 + BIAS16 in
    let r := if r_raw <? 1 then 1 else if CODE_MAX16 <? r_raw then CODE_MAX16 else r_raw in
    if neg then Z.lor SIGN16 r else r.

(* C p16_div preserves non-negativity (both numerator and denominator non-negative). *)
Theorem p16_div_c_nonneg : forall a b,
  code_neg a = false -> code_neg b = false ->
  (0 <= decode (p16_div_c a b))%R.
Proof.
  intros a b Ha Hb. unfold p16_div_c.
  destruct (code_r a =? 0) eqn:Hra; [cbn; lra|].
  destruct (code_r b =? 0) eqn:Hrb; [cbn; lra|].
  rewrite Ha, Hb. simpl.
  unfold decode.
  set (r_raw := code_r a - code_r b + BIAS16).
  set (r := if r_raw <? 1 then 1 else if CODE_MAX16 <? r_raw then CODE_MAX16 else r_raw).
  assert (Hr_bounds : 1 <= r <= CODE_MAX16).
  { unfold r, CODE_MAX16.
    destruct (Z.ltb_spec r_raw 1); [lia|].
    destruct (Z.ltb_spec 32767 r_raw); lia. }
  assert (Hcr : code_r r = r).
  { unfold code_r, CODE_MAX16.
    replace 32767 with (Z.ones 15) by reflexivity.
    rewrite Z.land_ones by lia.
    apply Z.mod_small. unfold CODE_MAX16 in Hr_bounds. lia. }
  assert (Hcn : code_neg r = false).
  { unfold code_neg, SIGN16.
    assert (Hland : Z.land r 32768 = 0).
    { apply Z.bits_inj_0. intro n. rewrite Z.land_spec.
      destruct (Z_lt_ge_dec n 0) as [Hn|Hn]; [rewrite Z.testbit_neg_r; [reflexivity | lia]|].
      destruct (Z.eq_dec n 15) as [->|Hne].
      - rewrite Z.bits_above_log2; [reflexivity | lia|].
        apply Z.log2_lt_pow2; [lia | unfold CODE_MAX16 in Hr_bounds; lia].
      - assert (Hb15 : Z.testbit 32768 n = false).
        { replace 32768 with (2 ^ 15) by reflexivity.
          rewrite Z.pow2_bits_false; [reflexivity | lia]. }
        rewrite Hb15. apply andb_false_r. }
    rewrite Hland. reflexivity. }
  rewrite Hcr, Hcn.
  destruct (Z.eqb_spec r 0); [lia|].
  pose proof (p16_mag_pos (r - BIAS16)). lra.
Qed.

(* Single-expert normalization (nk = 1): p16_div_c w w = BIAS16, which decodes to 1.0. *)
Theorem p16_div_c_self_one : forall a,
  1 <= code_r a <= CODE_MAX16 -> code_neg a = false ->
  p16_div_c a a = BIAS16 /\ decode (p16_div_c a a) = 1%R.
Proof.
  intros a Hr Hna.
  assert (Heq : p16_div_c a a = BIAS16).
  { unfold p16_div_c.
    destruct (Z.eqb_spec (code_r a) 0); [lia|].
    rewrite Hna. simpl.
    replace (code_r a - code_r a + BIAS16) with BIAS16 by lia.
    unfold BIAS16, CODE_MAX16. reflexivity. }
  split; [exact Heq|].
  rewrite Heq. unfold decode, code_r, code_neg, BIAS16, CODE_MAX16, SIGN16.
  simpl. unfold p16_mag, p16_q, p16_k, frac16, BIAS16, RUNGS16.
  replace (0 + 16384) with 16384 by lia.
  replace (16384 / 256) with 64 by reflexivity.
  replace (64 - 64) with 0 by lia.
  replace (0 - 0 * 256) with 0 by lia.
  unfold pw. simpl. ring.
Qed.

End WeightNorm.

End MoERouter.

(* ===================================================================== *)
(* 3. MUL_MAT_ID: thread row split, flat row map, and CSR routing lists  *)
(* ===================================================================== *)

Section MoEMMID.

Open Scope nat_scope.

(* --------------------------------------------------------------------- *)
(* 3a. Thread row slice: r0 = n * ith / nth, r1 = n * (ith + 1) / nth    *)
(* --------------------------------------------------------------------- *)

Definition slice_bound (n nth i : nat) : nat := n * i / nth.

Lemma slice_bound_0 : forall n nth, slice_bound n nth 0 = 0.
Proof. intros n nth. unfold slice_bound. rewrite Nat.mul_0_r. apply Nat.Div0.div_0_l. Qed.

Lemma slice_bound_nth : forall n nth, 0 < nth -> slice_bound n nth nth = n.
Proof. intros n nth Hnth. unfold slice_bound. apply Nat.div_mul. lia. Qed.

Lemma slice_bound_mono : forall n nth i j,
  0 < nth -> i <= j -> j <= nth -> slice_bound n nth i <= slice_bound n nth j.
Proof.
  intros n nth i j Hnth Hij _. unfold slice_bound.
  apply Nat.Div0.div_le_mono; nia.
Qed.

(* Directly instantiates ptlf_moe.ranges_cover and ptlf_moe.ranges_disjoint. *)
Theorem mmid_row_slices_cover : forall n nth r,
  0 < nth -> r < n ->
  exists ith, ith < nth /\ slice_bound n nth ith <= r < slice_bound n nth (S ith).
Proof.
  intros n nth r Hnth Hr.
  apply (ranges_cover n ltac:(lia) nth (slice_bound n nth)).
  - apply slice_bound_0.
  - apply slice_bound_nth; exact Hnth.
  - exact Hr.
Qed.

Theorem mmid_row_slices_disjoint : forall n nth i j r,
  0 < nth -> i < j -> j < nth ->
  slice_bound n nth i <= r < slice_bound n nth (S i) ->
  ~ (slice_bound n nth j <= r < slice_bound n nth (S j)).
Proof.
  intros n nth i j r Hnth Hij Hj.
  destruct n as [|n'].
  - unfold slice_bound. simpl. intros [H1 H2]. lia.
  - apply (ranges_disjoint (S n') ltac:(lia) nth (slice_bound (S n') nth)
             (slice_bound_0 (S n') nth) (slice_bound_nth (S n') nth Hnth)
             (fun a b Hab Hb => slice_bound_mono (S n') nth a b Hnth Hab Hb) i j r Hij Hj).
Qed.

(* Early-return guard `if (r0 >= r1) return;` skips only empty intervals. *)
Theorem mmid_empty_slice_has_no_rows : forall n nth ith r,
  slice_bound n nth ith >= slice_bound n nth (S ith) ->
  ~ (slice_bound n nth ith <= r < slice_bound n nth (S ith)).
Proof. intros n nth ith r Hge [H1 H2]. lia. Qed.

(* --------------------------------------------------------------------- *)
(* 3b. Flat row addressing: fr = e * n + r                               *)
(* --------------------------------------------------------------------- *)

Theorem mmid_flat_row_in_range : forall n E e r,
  e < E -> r < n -> row n e r < n * E.
Proof. intros n E e r He Hr. apply (row_in_range n E ltac:(lia)); assumption. Qed.

Theorem mmid_flat_row_expert_range : forall n e i,
  e * n <= i < (e + 1) * n <-> (exists r, r < n /\ i = row n e r).
Proof.
  intros n e i. destruct n as [|n'].
  - split; [intros [H1 H2]; lia | intros [r [Hr _]]; lia].
  - apply (expert_range (S n') ltac:(lia)).
Qed.

Theorem mmid_flat_row_injective : forall n e r e' r',
  r < n -> r' < n -> row n e r = row n e' r' -> e = e' /\ r = r'.
Proof. intros n e r e' r' Hr Hr' H. apply (row_is_injective n ltac:(lia)); assumption. Qed.

(* --------------------------------------------------------------------- *)
(* 3c. Slot encoding: slot = t * nk + k, t = slot / nk, k = slot mod nk  *)
(* --------------------------------------------------------------------- *)

Lemma slot_encode_decode : forall nk t k,
  k < nk -> (t * nk + k) / nk = t /\ (t * nk + k) mod nk = k.
Proof.
  intros nk t k Hk. split.
  - rewrite Nat.div_add_l by lia. rewrite (Nat.div_small k nk Hk). lia.
  - rewrite Nat.add_comm, Nat.Div0.mod_add. apply Nat.mod_small. exact Hk.
Qed.

Lemma slot_decode_encode : forall nk slot,
  0 < nk -> (slot / nk) * nk + (slot mod nk) = slot.
Proof.
  intros nk slot Hnk.
  pose proof (Nat.div_mod slot nk ltac:(lia)). lia.
Qed.

Lemma slot_in_range : forall nk nt t k,
  t < nt -> k < nk -> t * nk + k < nk * nt.
Proof. intros nk nt t k Ht Hk. nia. Qed.

Lemma slot_decode_bounds : forall nk nt slot,
  0 < nk -> slot < nk * nt -> slot / nk < nt /\ slot mod nk < nk.
Proof.
  intros nk nt slot Hnk Hs. split.
  - apply Nat.Div0.div_lt_upper_bound; lia.
  - apply Nat.mod_upper_bound; lia.
Qed.

(* --------------------------------------------------------------------- *)
(* 3d. CSR prefix-sum routing lists: counts / offs / cursor / pairs      *)
(* --------------------------------------------------------------------- *)

Section CSR.

Variable nk nt E : nat.
Variable ids : nat -> nat -> nat.       (* ids k t = expert id for token t, slot k *)
Hypothesis Hnk : 0 < nk.
Hypothesis Hids : forall k t, k < nk -> t < nt -> ids k t < E.

Definition N : nat := nk * nt.

(* Flat id lookup matching id_ptr[t * nk + k] with t = s / nk, k = s mod nk. *)
Definition id_flat (s : nat) : nat := ids (s mod nk) (s / nk).

Lemma id_flat_tk : forall t k,
  k < nk -> id_flat (t * nk + k) = ids k t.
Proof.
  intros t k Hk. unfold id_flat.
  destruct (slot_encode_decode nk t k Hk) as [Hd Hm].
  rewrite Hd, Hm. reflexivity.
Qed.

Lemma id_flat_lt_E : forall s, s < N -> id_flat s < E.
Proof.
  intros s Hs. unfold id_flat.
  destruct (slot_decode_bounds nk nt s Hnk Hs) as [Ht Hk].
  apply Hids; assumption.
Qed.

(* Pass 1: counts[e] = number of slots s < m with id_flat s = e. *)
Fixpoint csr_count (e m : nat) : nat :=
  match m with
  | 0 => 0
  | S m' => csr_count e m' + (if Nat.eqb (id_flat m') e then 1 else 0)
  end.

Definition csr_counts (e : nat) : nat := csr_count e N.

(* Pass 2: prefix sum offs[0] = 0, offs[e+1] = offs[e] + counts[e]. *)
Fixpoint csr_offs (e : nat) : nat :=
  match e with
  | 0 => 0
  | S e' => csr_offs e' + csr_counts e'
  end.

Lemma csr_count_mono : forall e m1 m2,
  m1 <= m2 -> csr_count e m1 <= csr_count e m2.
Proof.
  intros e m1 m2. induction m2 as [|m2 IH]; intro H; [assert (m1 = 0) by lia; subst; lia|].
  destruct (Nat.eq_dec m1 (S m2)) as [->|Hne]; [lia|].
  simpl. specialize (IH ltac:(lia)). lia.
Qed.

Lemma csr_count_lt_when_match : forall e s m,
  s < m -> id_flat s = e -> csr_count e s < csr_count e m.
Proof.
  intros e s m Hsm He.
  assert (Hstep : csr_count e (S s) = csr_count e s + 1).
  { simpl. rewrite He, Nat.eqb_refl. lia. }
  pose proof (csr_count_mono e (S s) m ltac:(lia)). lia.
Qed.

Lemma csr_offs_mono : forall e1 e2,
  e1 <= e2 -> csr_offs e1 <= csr_offs e2.
Proof.
  intros e1 e2. induction e2 as [|e2 IH]; intro H; [assert (e1 = 0) by lia; subst; lia|].
  destruct (Nat.eq_dec e1 (S e2)) as [->|Hne]; [lia|].
  simpl. specialize (IH ltac:(lia)). lia.
Qed.

(* Sum of csr_count e m over e < B equals count of s < m with id_flat s < B. *)
Fixpoint sum_counts (B m : nat) : nat :=
  match B with
  | 0 => 0
  | S B' => sum_counts B' m + csr_count B' m
  end.

Lemma sum_counts_offs : forall B, sum_counts B N = csr_offs B.
Proof.
  induction B as [|B IH]; simpl; [reflexivity|].
  rewrite IH. reflexivity.
Qed.

Lemma sum_counts_step : forall B m,
  sum_counts B (S m) = sum_counts B m + (if Nat.ltb (id_flat m) B then 1 else 0).
Proof.
  induction B as [|B IH]; intro m; simpl; [lia|].
  rewrite IH.
  destruct (Nat.ltb_spec (id_flat m) B);
  destruct (Nat.ltb_spec (id_flat m) (S B));
  destruct (Nat.eqb_spec (id_flat m) B); lia.
Qed.

Lemma sum_counts_zero : forall B, sum_counts B 0 = 0.
Proof. induction B as [|B IH]; simpl; lia. Qed.

Lemma sum_counts_all_E : forall m, m <= N -> sum_counts E m = m.
Proof.
  induction m as [|m IH]; intro Hm.
  - apply sum_counts_zero.
  - rewrite sum_counts_step, IH by lia.
    destruct (Nat.ltb_spec (id_flat m) E) as [_|Hge]; [lia|].
    pose proof (id_flat_lt_E m ltac:(lia)). lia.
Qed.

Theorem csr_offs_total : csr_offs E = N.
Proof. rewrite <- sum_counts_offs. apply sum_counts_all_E. lia. Qed.

(* Pass 3: exact imperative simulation of cursor[] and pairs[] update. *)
Definition csr_pos (s : nat) : nat :=
  csr_offs (id_flat s) + csr_count (id_flat s) s.

Fixpoint csr_fill (m : nat) : (nat -> nat) * (nat -> nat) :=
  match m with
  | 0 => (csr_offs, fun _ => 0)
  | S m' =>
      let '(cur, prs) := csr_fill m' in
      let e := id_flat m' in
      let p := cur e in
      (fun e' => if Nat.eqb e' e then S p else cur e',
       fun p' => if Nat.eqb p' p then m' else prs p')
  end.

Definition csr_cursor : nat -> nat := fst (csr_fill N).
Definition csr_pairs  : nat -> nat := snd (csr_fill N).

Lemma csr_pos_in_slice : forall s,
  s < N ->
  csr_offs (id_flat s) <= csr_pos s < csr_offs (S (id_flat s)).
Proof.
  intros s Hs. unfold csr_pos. simpl. unfold csr_counts.
  pose proof (csr_count_lt_when_match (id_flat s) s N Hs eq_refl). lia.
Qed.

Lemma csr_pos_injective : forall s1 s2,
  s1 < N -> s2 < N -> csr_pos s1 = csr_pos s2 -> s1 = s2.
Proof.
  intros s1 s2 H1 H2 Hpeq.
  destruct (Nat.eq_dec (id_flat s1) (id_flat s2)) as [He|Hne].
  - unfold csr_pos in Hpeq. rewrite He in Hpeq.
    assert (Hc : csr_count (id_flat s2) s1 = csr_count (id_flat s2) s2) by lia.
    destruct (Nat.lt_trichotomy s1 s2) as [Hlt|[Heq|Hgt]].
    + pose proof (csr_count_lt_when_match (id_flat s2) s1 s2 Hlt He). lia.
    + exact Heq.
    + pose proof (csr_count_lt_when_match (id_flat s2) s2 s1 Hgt eq_refl). lia.
  - pose proof (csr_pos_in_slice s1 H1) as [A1 B1].
    pose proof (csr_pos_in_slice s2 H2) as [A2 B2].
    destruct (Nat.lt_ge_cases (id_flat s1) (id_flat s2)) as [Hlt|Hge].
    + pose proof (csr_offs_mono (S (id_flat s1)) (id_flat s2) ltac:(lia)). lia.
    + pose proof (csr_offs_mono (S (id_flat s2)) (id_flat s1) ltac:(lia)). lia.
Qed.

(* Loop invariant of Pass 3: cursor[e] = offs[e] + csr_count e m,
   and pairs[csr_pos s] = s for every s < m. *)
Lemma csr_fill_invariant : forall m,
  m <= N ->
  (forall e, fst (csr_fill m) e = csr_offs e + csr_count e m) /\
  (forall s, s < m -> snd (csr_fill m) (csr_pos s) = s).
Proof.
  induction m as [|m IH]; intro Hm.
  - split; [intro e; simpl; lia | intros s Hs; lia].
  - destruct (IH ltac:(lia)) as [Hcur Hprs].
    simpl. destruct (csr_fill m) as [cur prs] eqn:Hf.
    simpl in *.
    split.
    + intro e. destruct (Nat.eqb_spec e (id_flat m)) as [->|Hne].
      * rewrite Hcur, Nat.eqb_refl. lia.
      * rewrite Hcur.
        destruct (Nat.eqb_spec (id_flat m) e); [lia | lia].
    + intros s Hs.
      assert (Hp : cur (id_flat m) = csr_pos m).
      { unfold csr_pos. apply Hcur. }
      rewrite Hp.
      destruct (Nat.eq_dec s m) as [->|Hne].
      * rewrite Nat.eqb_refl. reflexivity.
      * destruct (Nat.eqb_spec (csr_pos s) (csr_pos m)) as [Heq|Hneq].
        -- exfalso. apply Hne. apply csr_pos_injective; lia.
        -- apply Hprs. lia.
Qed.

Theorem csr_cursor_end : forall e, csr_cursor e = csr_offs (S e).
Proof.
  intro e. unfold csr_cursor.
  destruct (csr_fill_invariant N (Nat.le_refl N)) as [Hcur _].
  rewrite Hcur. simpl. unfold csr_counts. lia.
Qed.

Theorem csr_pairs_at_pos : forall s,
  s < N -> csr_pairs (csr_pos s) = s.
Proof.
  intros s Hs. unfold csr_pairs.
  destruct (csr_fill_invariant N (Nat.le_refl N)) as [_ Hprs].
  apply Hprs; exact Hs.
Qed.

(* Discrete IVT on csr_count e: every offset j < csr_count e m is hit
   by a unique slot s < m with id_flat s = e. *)
Lemma csr_count_surj : forall e m j,
  j < csr_count e m ->
  exists s, s < m /\ id_flat s = e /\ csr_count e s = j.
Proof.
  intros e m. induction m as [|m IH]; intros j Hj; [simpl in Hj; lia|].
  simpl in Hj. destruct (Nat.eqb_spec (id_flat m) e) as [He|Hne].
  - destruct (Nat.eq_dec j (csr_count e m)) as [->|Hneq].
    + exists m. split; [lia | split; [exact He | reflexivity]].
    + destruct (IH j ltac:(lia)) as [s [Hsm [Hse Hsj]]].
      exists s. split; [lia | split; [exact Hse | exact Hsj]].
  - destruct (IH j ltac:(lia)) as [s [Hsm [Hse Hsj]]].
    exists s. split; [lia | split; [exact Hse | exact Hsj]].
Qed.

(* Every index p in [offs[e], offs[e+1]) holds a slot s < N with id_flat s = e. *)
Lemma csr_slice_surj : forall e p,
  csr_offs e <= p < csr_offs (S e) ->
  exists s, s < N /\ id_flat s = e /\ csr_pos s = p /\ csr_pairs p = s.
Proof.
  intros e p [Hlo Hhi]. simpl in Hhi. unfold csr_counts in Hhi.
  destruct (csr_count_surj e N (p - csr_offs e) ltac:(lia)) as [s [HsN [Hse Hsc]]].
  exists s.
  assert (Hpos : csr_pos s = p).
  { unfold csr_pos. rewrite Hse, Hsc. lia. }
  split; [exact HsN | split; [exact Hse | split; [exact Hpos|]]].
  rewrite <- Hpos. apply csr_pairs_at_pos. exact HsN.
Qed.

(* Bridge to ptlf_moe.v: membership in CSR slice [offs[e], offs[e+1])
   is equivalent to ptlf_moe.in_list nk nt ids e k t. *)
Theorem csr_slice_iff_in_list : forall e k t,
  k < nk -> t < nt ->
  (exists p, csr_offs e <= p < csr_offs (S e) /\ csr_pairs p = t * nk + k) <->
  in_list nk nt ids e k t.
Proof.
  intros e k t Hk Ht. unfold in_list. split.
  - intros [p [Hp Hval]].
    destruct (csr_slice_surj e p Hp) as [s [HsN [Hse [_ Hps]]]].
    rewrite Hps in Hval. subst s.
    rewrite id_flat_tk in Hse by exact Hk.
    auto.
  - intros [_ [_ He]].
    set (s := t * nk + k).
    assert (HsN : s < N) by (unfold s, N; apply slot_in_range; assumption).
    assert (Hse : id_flat s = e) by (unfold s; rewrite id_flat_tk; assumption).
    exists (csr_pos s). split.
    + pose proof (csr_pos_in_slice s HsN). rewrite Hse in H. exact H.
    + apply csr_pairs_at_pos. exact HsN.
Qed.

(* Uniqueness within a CSR slice: no slot appears twice in [offs[e], offs[e+1]). *)
Theorem csr_pairs_unique_in_slice : forall e p1 p2,
  csr_offs e <= p1 < csr_offs (S e) ->
  csr_offs e <= p2 < csr_offs (S e) ->
  csr_pairs p1 = csr_pairs p2 -> p1 = p2.
Proof.
  intros e p1 p2 Hp1 Hp2 Heq.
  destruct (csr_slice_surj e p1 Hp1) as [s1 [Hs1 [_ [Hpos1 Hval1]]]].
  destruct (csr_slice_surj e p2 Hp2) as [s2 [Hs2 [_ [Hpos2 Hval2]]]].
  rewrite Hval1, Hval2 in Heq. subst s2. congruence.
Qed.

(* Full CSR partition theorem: every (k, t) pair lands in a unique (e, p). *)
Theorem csr_partitions_all_pairs : forall k t,
  k < nk -> t < nt ->
  exists! e, e < E /\
    exists! p, csr_offs e <= p < csr_offs (S e) /\ csr_pairs p = t * nk + k.
Proof.
  intros k t Hk Ht.
  destruct (lists_partition_the_pairs nk nt E ids Hids k t Hk Ht) as [e [[He Hin] Huniq]].
  exists e. split.
  - split; [exact He|].
    apply (csr_slice_iff_in_list e k t Hk Ht) in Hin.
    destruct Hin as [p [Hp Hval]].
    exists p. split; [split; assumption|].
    intros p' [Hp' Hval'].
    apply (csr_pairs_unique_in_slice e p p' Hp Hp'). congruence.
  - intros e' [He' [p' [[Hp' Hval'] _]]].
    apply Huniq. split; [exact He'|].
    apply (csr_slice_iff_in_list e' k t Hk Ht). exists p'. split; assumption.
Qed.

(* Combined schedule theorem for ptlf_graph_moe_mmid_native_op and
   ptlf_graph_moe_mmid_m32_op: every output element (t, k, r) is written
   by a unique thread ith, a unique expert e, and a unique CSR entry p. *)
Theorem mmid_unique_writer : forall n nth k t r,
  0 < nth -> k < nk -> t < nt -> r < n ->
  (exists! ith, ith < nth /\ slice_bound n nth ith <= r < slice_bound n nth (S ith)) /\
  (exists! e, e < E /\
    exists! p, csr_offs e <= p < csr_offs (S e) /\ csr_pairs p = t * nk + k).
Proof.
  intros n nth k t r Hnth Hk Ht Hr. split.
  - destruct (mmid_row_slices_cover n nth r Hnth Hr) as [ith [Hith Hrng]].
    exists ith. split; [split; assumption|].
    intros j [Hj Hrngj].
    destruct (Nat.lt_trichotomy ith j) as [Hlt|[Heq|Hgt]].
    + exfalso. exact (mmid_row_slices_disjoint n nth ith j r Hnth Hlt Hj Hrng Hrngj).
    + exact Heq.
    + exfalso. exact (mmid_row_slices_disjoint n nth j ith r Hnth Hgt Hith Hrngj Hrng).
  - apply csr_partitions_all_pairs; assumption.
Qed.

End CSR.

End MoEMMID.

(* ===================================================================== *)
(* 4. Pure algebraic log-domain p16_combine_ge (shift-invariance & ULP)  *)
(* ===================================================================== *)

Section LogCombine.

Open Scope R_scope.

Definition PTLF_LOG_ADD_CUTOFF : Z := 2848%Z.

(* Continuous log-T exponential: T^x = exp(x * ln T). *)
Definition Tpow (x : R) : R := exp (x * ln TR).

Lemma Tpow_pos : forall x, 0 < Tpow x.
Proof. intro x. unfold Tpow. apply exp_pos. Qed.

Lemma Tpow_0 : Tpow 0 = 1.
Proof. unfold Tpow. rewrite Rmult_0_l. apply exp_0. Qed.

Lemma Tpow_1 : Tpow 1 = TR.
Proof. unfold Tpow. rewrite Rmult_1_l. apply exp_ln. exact TR_pos. Qed.

Lemma Tpow_add : forall a b, Tpow (a + b) = Tpow a * Tpow b.
Proof.
  intros a b. unfold Tpow.
  replace ((a + b) * ln TR) with (a * ln TR + b * ln TR) by ring.
  apply exp_plus.
Qed.

Lemma Tpow_neg : forall x, Tpow (- x) = / Tpow x.
Proof.
  intro x. unfold Tpow.
  replace (- x * ln TR) with (- (x * ln TR)) by ring.
  apply exp_Ropp.
Qed.

Lemma Tpow_mono : forall a b, a <= b -> Tpow a <= Tpow b.
Proof.
  intros a b Hab. unfold Tpow.
  assert (Hln : 0 < ln TR).
  { rewrite <- ln_1. apply ln_increasing; [lra | exact TR_gt_1]. }
  destruct (Rle_lt_or_eq_dec a b Hab) as [Hlt|Heq]; [left | subst; right; reflexivity].
  apply exp_increasing. nra.
Qed.

Lemma Tpow_nat : forall n : nat, Tpow (INR n) = TR ^ n.
Proof.
  induction n as [|n IH]; simpl.
  - apply Tpow_0.
  - destruct n as [|n'].
    + simpl. rewrite Rmult_1_r. apply Tpow_1.
    + rewrite Tpow_add, IH, Tpow_1. ring.
Qed.

(* Shift-invariance of log-domain addition and subtraction:
   T^(r1/256) +/- T^(r2/256) = T^(r1/256) * (1 +/- T^(-(r1 - r2)/256)). *)
Theorem Tpow_shift_add : forall r1 r2 : Z,
  Tpow (IZR r1 / 256) + Tpow (IZR r2 / 256) =
  Tpow (IZR r1 / 256) * (1 + Tpow (- IZR (r1 - r2) / 256)).
Proof.
  intros r1 r2.
  rewrite Rmult_plus_distr_l, Rmult_1_r, <- Tpow_add.
  f_equal. f_equal. rewrite minus_IZR. field.
Qed.

Theorem Tpow_shift_sub : forall r1 r2 : Z,
  Tpow (IZR r1 / 256) - Tpow (IZR r2 / 256) =
  Tpow (IZR r1 / 256) * (1 - Tpow (- IZR (r1 - r2) / 256)).
Proof.
  intros r1 r2.
  rewrite Rmult_minus_distr_l, Rmult_1_r, <- Tpow_add.
  f_equal. f_equal. rewrite minus_IZR. field.
Qed.

(* Exact rung-shift invariance of PTLF16 p16_mag. *)
Theorem p16_mag_rung_shift : forall e dq : Z,
  p16_mag (e + dq * RUNGS16) = pw dq * p16_mag e.
Proof.
  intros e dq. unfold p16_mag.
  assert (Hq : p16_q (e + dq * RUNGS16) = (p16_q e + dq)%Z).
  { rewrite !p16_q_is_floor. apply Z.div_add. unfold RUNGS16; lia. }
  assert (Hk : p16_k (e + dq * RUNGS16) = p16_k e).
  { rewrite !p16_k_is_mod. apply Z.mod_add. unfold RUNGS16; lia. }
  rewrite Hq, Hk, pw_add. ring.
Qed.

(* T^11 * (T - 1) > 512, so T^-11 < (T - 1) / 512 = step16 / 2 (half an ULP). *)
Lemma pw_11_inv_lt_half_ulp : / pw 11 < step16 / 2.
Proof.
  pose proof TR_bounds as [Hlo Hhi].
  pose proof (pw_pos 11) as Hp11.
  assert (Hpow : (18 / 10) ^ 11 < pw 11).
  { replace (pw 11) with (TR ^ 11) by (unfold pw; simpl; ring).
    assert (Hgen : forall n : nat, (0 < n)%nat -> (18 / 10) ^ n < TR ^ n).
    { induction n as [|n IH]; intro Hn; [lia|].
      destruct n as [|n']; [simpl; lra|].
      specialize (IH ltac:(lia)).
      assert (Hp : 0 < (18 / 10) ^ S n') by (apply pow_lt; lra).
      change ((18 / 10) ^ S (S n')) with ((18 / 10) * (18 / 10) ^ S n').
      change (TR ^ S (S n')) with (TR * TR ^ S n').
      nra. }
    apply Hgen; lia. }
  assert (Hgt : 512 < pw 11 * (TR - 1)).
  { assert (Hc : 512 < (18 / 10) ^ 11 * (18 / 10 - 1)) by lra.
    nra. }
  unfold step16, RUNGS16.
  apply Rmult_lt_reg_l with (pw 11); [exact Hp11|].
  rewrite Rinv_r by lra.
  replace (pw 11 * ((TR - 1) / IZR 256 / 2)) with (pw 11 * (TR - 1) / 512)
    by (simpl; field).
  lra.
Qed.

(* Cutoff bound in continuous log-T domain: diff >= 2848 implies
   T^(-diff/256) < step16 / 2 (< 0.5 ULP). *)
Theorem log_add_cutoff_half_ulp_Tpow : forall diff : Z,
  (PTLF_LOG_ADD_CUTOFF <= diff)%Z ->
  Tpow (- IZR diff / 256) < step16 / 2.
Proof.
  intros diff Hdiff.
  apply Rle_lt_trans with (Tpow (- 11)).
  - apply Tpow_mono.
    unfold PTLF_LOG_ADD_CUTOFF in Hdiff.
    assert (Hd : IZR 2848 <= IZR diff) by (apply IZR_le; exact Hdiff).
    simpl in Hd. lra.
  - replace (-11) with (- INR 11) by (simpl; lra).
    rewrite Tpow_neg, Tpow_nat.
    replace (TR ^ 11) with (pw 11) by (unfold pw; simpl; ring).
    exact pw_11_inv_lt_half_ulp.
Qed.

(* Cutoff bound in discrete PTLF16 magnitude domain: e1 - e2 >= 2848 implies
   p16_mag e2 / p16_mag e1 < step16 / 2 (< 0.5 ULP). *)
Theorem log_add_cutoff_half_ulp_mag : forall e1 e2 : Z,
  (PTLF_LOG_ADD_CUTOFF <= e1 - e2)%Z ->
  p16_mag e2 / p16_mag e1 < step16 / 2.
Proof.
  intros e1 e2 Hdiff.
  pose proof (p16_mag_pos e1) as Hp1.
  pose proof (p16_k_range e1) as [Hk1_lo Hk1_hi].
  pose proof (p16_k_range e2) as [Hk2_lo Hk2_hi].
  pose proof (p16_split e1) as Hs1.
  pose proof (p16_split e2) as Hs2.
  unfold PTLF_LOG_ADD_CUTOFF, RUNGS16 in *.
  assert (Hqdiff : (11 <= p16_q e1 - p16_q e2)%Z) by lia.
  apply Rlt_trans with (/ pw 11); [| exact pw_11_inv_lt_half_ulp].
  pose proof (pw_pos 11) as Hpw11.
  pose proof (pw_pos (p16_q e1)) as Hpq1.
  pose proof (pw_pos (p16_q e2)) as Hpq2.
  apply Rmult_lt_reg_r with (p16_mag e1); [exact Hp1|].
  unfold Rdiv. rewrite Rmult_assoc, Rinv_l, Rmult_1_r by lra.
  apply Rmult_lt_reg_l with (pw 11); [exact Hpw11|].
  rewrite <- Rmult_assoc, Rinv_r, Rmult_1_l by lra.
  unfold p16_mag.
  destruct (Z.eq_dec (p16_q e1 - p16_q e2) 11%Z) as [Heq|Hgt].
  - (* q1 - q2 = 11: diff >= 2848 = 11*256 + 32 forces k2 < k1 *)
    assert (Hklt : (p16_k e2 < p16_k e1)%Z) by lia.
    assert (Hfl : frac16 (p16_k e2) < frac16 (p16_k e1)).
    { unfold frac16. apply IZR_lt in Hklt. pose proof step16_pos. nra. }
    assert (Hq1 : p16_q e1 = (11 + p16_q e2)%Z) by lia.
    rewrite Hq1, pw_add, <- Rmult_assoc.
    apply Rmult_lt_compat_l; [nra | exact Hfl].
  - (* q1 - q2 >= 12: pw(q2 + 1) <= pw(q1 - 11), and frac16 k2 < TR *)
    assert (Hge12 : (p16_q e2 + 12 <= p16_q e1)%Z) by lia.
    pose proof (frac16_lt_T (p16_k e2) Hk2_hi) as Hft.
    pose proof (frac16_ge_1 (p16_k e1) Hk1_lo) as Hf1.
    assert (Hstep : pw 11 * (pw (p16_q e2) * frac16 (p16_k e2)) < pw (p16_q e2 + 12)).
    { replace (p16_q e2 + 12)%Z with (11 + (p16_q e2 + 1))%Z by lia.
      rewrite pw_add, pw_succ, <- !Rmult_assoc.
      apply Rmult_lt_compat_l; [nra | exact Hft]. }
    pose proof (pw_mono (p16_q e2 + 12) (p16_q e1) Hge12) as Hmono.
    nra.
Qed.

End LogCombine.

(* ===================================================================== *)
(* 5. 4x4 dpbusd/maddubs BLAS tile: shift identity, overflow, tiling     *)
(* ===================================================================== *)

Section DPBUSD_BLAS.

Open Scope Z_scope.

Fixpoint zsum (f : nat -> Z) (n : nat) : Z :=
  match n with
  | 0%nat => 0
  | S k => zsum f k + f k
  end.

(* 5a. AVX512-VNNI dpbusd unsigned-shift identity:
   sum_i (x_i + 128) * w_i - 128 * sum_i w_i = sum_i x_i * w_i. *)
Theorem dpbusd_shift_identity : forall (x w : nat -> Z) n,
  zsum (fun i => (x i + 128) * w i) n - 128 * zsum w n =
  zsum (fun i => x i * w i) n.
Proof.
  intros x w n. induction n as [|k IH]; cbn [zsum]; [ring | rewrite <- IH; ring].
Qed.

(* Range of shifted uint8 x_u8 = x_i8 + 128 for x_i8 in [-127, 127]. *)
Theorem u8_shift_in_range : forall x,
  -127 <= x <= 127 -> 1 <= x + 128 <= 255.
Proof. lia. Qed.

(* AVX2 abs/sign trick: |x| * sign(w, x) = x * w (no saturation since x <> -128). *)
Definition sign_apply (w x : Z) : Z :=
  if x <? 0 then - w else if x =? 0 then 0 else w.

Theorem avx2_abs_sign_mul : forall x w,
  Z.abs x * sign_apply w x = x * w.
Proof.
  intros x w. unfold sign_apply.
  destruct (Z.ltb_spec x 0); [lia|].
  destruct (Z.eqb_spec x 0); [subst; lia|].
  lia.
Qed.

(* 5b. Overflow safety for int16_t (maddubs, w_qsum) and int32_t (dot * mant). *)
Lemma Z_abs_mul_bound : forall a b A B,
  0 <= A -> 0 <= B ->
  Z.abs a <= A -> Z.abs b <= B ->
  Z.abs (a * b) <= A * B.
Proof.
  intros a b A B HA HB Ha Hb.
  rewrite Z.abs_mul.
  apply Z.mul_le_mono_nonneg; lia.
Qed.

Lemma zsum_abs_bound : forall (f : nat -> Z) n B,
  0 <= B ->
  (forall i, (i < n)%nat -> Z.abs (f i) <= B) ->
  Z.abs (zsum f n) <= Z.of_nat n * B.
Proof.
  intros f n B HB. induction n as [|k IH]; intro Hf; cbn [zsum]; [lia|].
  specialize (IH (fun i Hi => Hf i ltac:(lia))).
  pose proof (Hf k ltac:(lia)) as Hk.
  pose proof (Z.abs_triangle (zsum f k) (f k)) as Htri.
  rewrite Nat2Z.inj_succ, Z.mul_succ_l. lia.
Qed.

Theorem w_qsum_i16_safe : forall (w : nat -> Z),
  (forall i, (i < 32)%nat -> -127 <= w i <= 127) ->
  Z.abs (zsum w 32) <= 4064 /\ -32768 <= zsum w 32 <= 32767.
Proof.
  intros w Hw.
  assert (H : Z.abs (zsum w 32) <= Z.of_nat 32 * 127).
  { apply zsum_abs_bound; [lia | intros i Hi; pose proof (Hw i Hi); lia]. }
  replace (Z.of_nat 32 * 127) with 4064 in H by reflexivity. lia.
Qed.

Theorem dot32_abs_bound : forall (x w : nat -> Z),
  (forall i, (i < 32)%nat -> -127 <= x i <= 127) ->
  (forall i, (i < 32)%nat -> -127 <= w i <= 127) ->
  Z.abs (zsum (fun i => x i * w i) 32) <= 516128.
Proof.
  intros x w Hx Hw.
  assert (H : Z.abs (zsum (fun i => x i * w i) 32) <= Z.of_nat 32 * (127 * 127)).
  { apply zsum_abs_bound; [lia|].
    intros i Hi. pose proof (Hx i Hi). pose proof (Hw i Hi).
    apply Z_abs_mul_bound; lia. }
  replace (Z.of_nat 32 * (127 * 127)) with 516128 in H by reflexivity. exact H.
Qed.

Theorem dot32_mant_i32_safe : forall dot m,
  Z.abs dot <= 516128 -> 0 <= m <= 3767 ->
  -2147483648 <= dot * m <= 2147483647.
Proof.
  intros dot m Hd Hm.
  assert (H : Z.abs (dot * m) <= 516128 * 3767) by (apply Z_abs_mul_bound; lia).
  lia.
Qed.

(* Right-shift by 13 keeps cs = (dot * mant) >> 13 within [-237336, 237336],
   so cs * inv_q[d] (inv_q[1] = 1113 <= 2048) never overflows int32_t in ptlf_acc_merge. *)
Theorem dot32_cs_acc_merge_safe : forall dot m invq,
  Z.abs dot <= 516128 -> 0 <= m <= 3767 -> 0 <= invq <= 2048 ->
  let cs := (dot * m) / 8192 in
  Z.abs cs <= 237336 /\ -2147483648 <= cs * invq <= 2147483647.
Proof.
  intros dot m invq Hd Hm Hi cs. unfold cs.
  assert (Hp : Z.abs (dot * m) <= 516128 * 3767) by (apply Z_abs_mul_bound; lia).
  assert (Hlo : -237336 <= (dot * m) / 8192) by (apply Z.div_le_lower_bound; lia).
  assert (Hhi : (dot * m) / 8192 <= 237336) by (apply Z.div_le_upper_bound; lia).
  assert (Hm2 : Z.abs (((dot * m) / 8192) * invq) <= 237336 * 2048)
    by (apply Z_abs_mul_bound; lia).
  lia.
Qed.

(* Native PTLF16 vpmaddwd BLAS tile (ptlf_p16_block32_to_i16 / ptlf_dot32_i16_vec):
   |v_i16| <= (3766 * 2048) >> 10 = 7532, so 32 * 7532^2 = 1815392768 < 2^31
   (zero int32_t overflow), and dot >> 12 converts 4096^2 units to 4096 units. *)
Theorem block32_i16_bound : forall mant invq,
  0 <= mant <= 3766 -> 0 <= invq <= 2048 ->
  0 <= (mant * invq) / 1024 <= 7532.
Proof.
  intros mant invq Hm Hi.
  assert (Hp0 : 0 <= mant * invq) by (apply Z.mul_nonneg_nonneg; lia).
  assert (Hp1 : mant * invq <= 3766 * 2048) by (apply Z.mul_le_mono_nonneg; lia).
  split.
  - apply Z.div_pos; lia.
  - apply Z.div_le_upper_bound; lia.
Qed.

Theorem dot32_i16_no_overflow : forall (a b : nat -> Z),
  (forall i, (i < 32)%nat -> -7532 <= a i <= 7532) ->
  (forall i, (i < 32)%nat -> -7532 <= b i <= 7532) ->
  let dot := zsum (fun i => a i * b i) 32 in
  Z.abs dot <= 1815392768 /\ -2147483648 <= dot <= 2147483647.
Proof.
  intros a b Ha Hb dot. unfold dot.
  assert (H : Z.abs (zsum (fun i => a i * b i) 32) <= Z.of_nat 32 * (7532 * 7532)).
  { apply zsum_abs_bound; [lia|].
    intros i Hi. pose proof (Ha i Hi). pose proof (Hb i Hi).
    apply Z_abs_mul_bound; lia. }
  replace (Z.of_nat 32 * (7532 * 7532)) with 1815392768 in H by reflexivity. lia.
Qed.

Theorem dot32_i16_shift12_acc_safe : forall dot invq,
  Z.abs dot <= 1815392768 -> 0 <= invq <= 2048 ->
  let cs := dot / 4096 in
  Z.abs cs <= 443212 /\ -2147483648 <= cs * invq <= 2147483647.
Proof.
  intros dot invq Hd Hi cs. unfold cs.
  assert (Hlo : -443212 <= dot / 4096) by (apply Z.div_le_lower_bound; lia).
  assert (Hhi : dot / 4096 <= 443212) by (apply Z.div_le_upper_bound; lia).
  assert (Hm2 : Z.abs ((dot / 4096) * invq) <= 443212 * 2048)
    by (apply Z_abs_mul_bound; lia).
  lia.
Qed.

Theorem dot32_i16_scale_units : forall A B : R,
  ((A * 4096) * (B * 4096) / 4096 = (A * B) * 4096)%R.
Proof. intros A B. field. Qed.

Theorem avx2_maddubs_pair_i16_safe : forall x0 x1 w0 w1,
  -127 <= x0 <= 127 -> -127 <= x1 <= 127 ->
  -127 <= w0 <= 127 -> -127 <= w1 <= 127 ->
  Z.abs (Z.abs x0 * sign_apply w0 x0 + Z.abs x1 * sign_apply w1 x1) <= 32258 /\
  -32768 <= Z.abs x0 * sign_apply w0 x0 + Z.abs x1 * sign_apply w1 x1 <= 32767.
Proof.
  intros x0 x1 w0 w1 Hx0 Hx1 Hw0 Hw1.
  rewrite !avx2_abs_sign_mul.
  assert (H0 : Z.abs (x0 * w0) <= 127 * 127) by (apply Z_abs_mul_bound; lia).
  assert (H1 : Z.abs (x1 * w1) <= 127 * 127) by (apply Z_abs_mul_bound; lia).
  lia.
Qed.

(* 5c. 4x4 row/token tiling partition of [r0, r1) x [0, nt). *)
Open Scope nat_scope.

Section Tile4x4.

Variables r0 r1 nt : nat.
Hypothesis Hr01 : r0 <= r1.

Definition r_full : nat := r0 + 4 * ((r1 - r0) / 4).
Definition t_full : nat := 4 * (nt / 4).

Definition in_tile_4x4 (r t : nat) : Prop := r0 <= r < r_full /\ t < t_full.
Definition in_tile_4x1 (r t : nat) : Prop := r0 <= r < r_full /\ t_full <= t < nt.
Definition in_tile_1x1 (r t : nat) : Prop := r_full <= r < r1 /\ t < nt.

Lemma r_full_le : r0 <= r_full <= r1.
Proof.
  unfold r_full.
  pose proof (Nat.div_mod (r1 - r0) 4 ltac:(lia)). lia.
Qed.

Lemma t_full_le : t_full <= nt.
Proof.
  unfold t_full.
  pose proof (Nat.div_mod nt 4 ltac:(lia)). lia.
Qed.

Theorem tile4x4_cover : forall r t,
  r0 <= r < r1 -> t < nt ->
  in_tile_4x4 r t \/ in_tile_4x1 r t \/ in_tile_1x1 r t.
Proof.
  intros r t [Hr0 Hr1] Ht.
  unfold in_tile_4x4, in_tile_4x1, in_tile_1x1.
  destruct (Nat.lt_ge_cases r r_full) as [Hrf|Hrf];
  destruct (Nat.lt_ge_cases t t_full) as [Htf|Htf]; lia.
Qed.

Theorem tile4x4_disjoint : forall r t,
  ~ (in_tile_4x4 r t /\ in_tile_4x1 r t) /\
  ~ (in_tile_4x4 r t /\ in_tile_1x1 r t) /\
  ~ (in_tile_4x1 r t /\ in_tile_1x1 r t).
Proof.
  intros r t. unfold in_tile_4x4, in_tile_4x1, in_tile_1x1.
  repeat split; intros [[? ?] [? ?]]; lia.
Qed.

Theorem tile4x4_unique_coords : forall r t,
  in_tile_4x4 r t ->
  (exists! p : nat * nat,
    fst p < (r1 - r0) / 4 /\ snd p < 4 /\ r = r0 + 4 * fst p + snd p) /\
  (exists! q : nat * nat,
    fst q < nt / 4 /\ snd q < 4 /\ t = 4 * fst q + snd q).
Proof.
  intros r t [[Hr0 Hrf] Htf]. unfold r_full in Hrf. unfold t_full in Htf. split.
  - exists ((r - r0) / 4, (r - r0) mod 4). split.
    + cbn [fst snd].
      pose proof (Nat.div_mod (r - r0) 4 ltac:(lia)) as Hdm.
      pose proof (Nat.mod_upper_bound (r - r0) 4 ltac:(lia)) as Hmb.
      assert (Hdiv : (r - r0) / 4 < (r1 - r0) / 4) by (apply Nat.Div0.div_lt_upper_bound; lia).
      split; [exact Hdiv | split; [exact Hmb | lia]].
    + intros [rb ri] [Hrb [Hri Heq]]. cbn [fst snd] in *.
      f_equal.
      * replace (r - r0) with (4 * rb + ri) by lia.
        rewrite Nat.mul_comm, Nat.div_add_l by lia.
        rewrite Nat.div_small by exact Hri. lia.
      * replace (r - r0) with (4 * rb + ri) by lia.
        rewrite Nat.mul_comm, Nat.add_comm, Nat.Div0.mod_add.
        apply Nat.mod_small. exact Hri.
  - exists (t / 4, t mod 4). split.
    + cbn [fst snd].
      pose proof (Nat.div_mod t 4 ltac:(lia)) as Hdm.
      pose proof (Nat.mod_upper_bound t 4 ltac:(lia)) as Hmb.
      assert (Hdiv : t / 4 < nt / 4) by (apply Nat.Div0.div_lt_upper_bound; lia).
      split; [exact Hdiv | split; [exact Hmb | lia]].
    + intros [tb ti] [Htb [Hti Heq]]. cbn [fst snd] in *.
      f_equal.
      * subst t. rewrite Nat.mul_comm, Nat.div_add_l by lia.
        rewrite Nat.div_small by exact Hti. lia.
      * subst t. rewrite Nat.mul_comm, Nat.add_comm, Nat.Div0.mod_add.
        apply Nat.mod_small. exact Hti.
Qed.

End Tile4x4.

End DPBUSD_BLAS.

(* ===================================================================== *)
(* 6. Top-1 Hadamard-mode m7 residual correction across blocks           *)
(* ===================================================================== *)

Section Top1HadamardCorr.

Open Scope R_scope.

(* Sum of squares of a list equals gsum of squared nth entries. *)
Lemma sumsq_as_gsum : forall v,
  sumsq v = gsum (fun m => let x := nth m v 0 in x * x) (length v).
Proof.
  induction v as [|a v IH]; cbn [sumsq length]; [reflexivity|].
  rewrite IH.
  (* Shift index in gsum: gsum f (S n) = f 0 + gsum (fun m => f (S m)) n *)
  assert (Hshift : forall (f : nat -> R) n,
    gsum f (S n) = f 0%nat + gsum (fun m => f (S m)) n).
  { intros f n. induction n as [|n' IHn]; [simpl; ring|].
    change (gsum f (S (S n'))) with (gsum f (S n') + f (S n')).
    change (gsum (fun m => f (S m)) (S n')) with (gsum (fun m => f (S m)) n' + f (S n')).
    rewrite IHn. ring. }
  rewrite Hshift. simpl. ring.
Qed.

(* Fubini / swap of two finite gsums. *)
Lemma gsum_swap : forall (f : nat -> nat -> R) L M,
  gsum (fun i => gsum (fun m => f i m) M) L =
  gsum (fun m => gsum (fun i => f i m) L) M.
Proof.
  intros f L. induction L as [|L IHL]; intro M.
  - induction M as [|M IHM]; [reflexivity|].
    change (gsum (fun m : nat => gsum (fun i : nat => f i m) 0) (S M))
      with (gsum (fun m : nat => gsum (fun i : nat => f i m) 0) M + gsum (fun i : nat => f i M) 0).
    rewrite <- IHM. simpl. ring.
  - change (gsum (fun i : nat => gsum (fun m : nat => f i m) M) (S L))
      with (gsum (fun i : nat => gsum (fun m : nat => f i m) M) L + gsum (fun m : nat => f L m) M).
    rewrite IHL. clear IHL.
    induction M as [|M IHM]; [simpl; ring|].
    change (gsum (fun m : nat => gsum (fun i : nat => f i m) (S L)) (S M))
      with (gsum (fun m : nat => gsum (fun i : nat => f i m) (S L)) M + gsum (fun i : nat => f i M) (S L)).
    change (gsum (fun m : nat => gsum (fun i : nat => f i m) L) (S M))
      with (gsum (fun m : nat => gsum (fun i : nat => f i m) L) M + gsum (fun i : nat => f i M) L).
    change (gsum (fun m : nat => f L m) (S M))
      with (gsum (fun m : nat => f L m) M + f L M).
    change (gsum (fun i : nat => f i M) (S L))
      with (gsum (fun i : nat => f i M) L + f L M).
    rewrite <- IHM. ring.
Qed.

Lemma gsum_le_compat : forall (f g : nat -> R) n,
  (forall j, (j < n)%nat -> f j <= g j) -> gsum f n <= gsum g n.
Proof.
  intros f g n. induction n as [|k IH]; intro H; simpl; [lra|].
  pose proof (IH (fun j Hj => H j ltac:(lia))).
  pose proof (H k ltac:(lia)). lra.
Qed.

Lemma gsum_const : forall c n, gsum (fun _ => c) n = INR n * c.
Proof.
  intros c n. induction n as [|k IH]; simpl; [ring|].
  rewrite IH. destruct k; simpl; ring.
Qed.

(* Parseval across blocks for all L lanes (L = 32):
   applying orthonormal H_M = rot k along the block axis preserves
   the total inner product between residual R and activation X. *)
Theorem hadamard_blocks_parseval_dot : forall k L (R_mat X_mat : nat -> list R),
  (forall i, (i < L)%nat -> length (R_mat i) = (2 ^ k)%nat) ->
  (forall i, (i < L)%nat -> length (X_mat i) = (2 ^ k)%nat) ->
  gsum (fun i => vdot (rot k (R_mat i)) (rot k (X_mat i))) L =
  gsum (fun i => vdot (R_mat i) (X_mat i)) L.
Proof.
  intros k L R_mat X_mat HR HX.
  apply gsum_ext. intros i Hi.
  apply rot_vdot; [apply HR | apply HX]; exact Hi.
Qed.

(* Energy of Hadamard mode m across all L lanes. *)
Definition mode_energy (HR : nat -> list R) (L m : nat) : R :=
  gsum (fun i => let x := nth m (HR i) 0 in x * x) L.

(* Total energy across all M = 2^k modes equals total spatial residual energy. *)
Theorem hadamard_blocks_total_energy : forall k L (R_mat : nat -> list R),
  (forall i, (i < L)%nat -> length (R_mat i) = (2 ^ k)%nat) ->
  gsum (fun m => mode_energy (fun i => rot k (R_mat i)) L m) (2 ^ k) =
  gsum (fun i => sumsq (R_mat i)) L.
Proof.
  intros k L R_mat HR. unfold mode_energy.
  rewrite <- gsum_swap.
  apply gsum_ext. intros i Hi.
  rewrite <- (rot_sumsq k (R_mat i) (HR i Hi)).
  rewrite sumsq_as_gsum, rot_length by (apply HR; exact Hi).
  reflexivity.
Qed.

(* Argmax mode over m in [0, M). *)
Fixpoint argmax_mode (E : nat -> R) (M : nat) : nat :=
  match M with
  | 0%nat => 0%nat
  | S m' =>
      match m' with
      | 0%nat => 0%nat
      | S _ =>
          let b := argmax_mode E m' in
          if Rle_lt_dec (E b) (E m') then m' else b
      end
  end.

Lemma argmax_mode_spec : forall E M,
  (0 < M)%nat ->
  (argmax_mode E M < M)%nat /\
  (forall m, (m < M)%nat -> E m <= E (argmax_mode E M)).
Proof.
  intros E M. induction M as [|M IH]; intro HM; [lia|].
  destruct M as [|m'].
  - simpl. split; [lia | intros m Hm; assert (m = 0%nat) by lia; subst; lra].
  - destruct (IH ltac:(lia)) as [Hlt Hmax].
    change (argmax_mode E (S (S m'))) with
      (if Rle_lt_dec (E (argmax_mode E (S m'))) (E (S m')) then S m' else argmax_mode E (S m')).
    destruct (Rle_lt_dec (E (argmax_mode E (S m'))) (E (S m'))) as [Hle|Hgt].
    + split; [lia|]. intros m Hm.
      destruct (Nat.eq_dec m (S m')) as [->|Hne]; [lra|].
      pose proof (Hmax m ltac:(lia)). lra.
    + split; [lia|]. intros m Hm.
      destruct (Nat.eq_dec m (S m')) as [->|Hne]; [lra|].
      apply Hmax; lia.
Qed.

(* Top-1 Hadamard mode m* strictly dominates (or equals) the DC/average mode m = 0,
   and captures at least (1 / M) of the total residual L2 energy. *)
Theorem top1_hadamard_mode_beats_dc_and_avg : forall k L (R_mat : nat -> list R),
  (forall i, (i < L)%nat -> length (R_mat i) = (2 ^ k)%nat) ->
  let M := (2 ^ k)%nat in
  let HR := fun i => rot k (R_mat i) in
  let E_m := mode_energy HR L in
  let m_star := argmax_mode E_m M in
  let E_tot := gsum (fun i => sumsq (R_mat i)) L in
  (m_star < M)%nat /\
  E_m 0%nat <= E_m m_star /\
  E_tot / INR M <= E_m m_star /\
  E_tot - E_m m_star <= (1 - / INR M) * E_tot.
Proof.
  intros k L R_mat HR_len M HR E_m m_star E_tot.
  assert (HM_pos : (0 < M)%nat).
  { unfold M. pose proof (Nat.pow_nonzero 2 k ltac:(lia)). lia. }
  assert (HINR_pos : 0 < INR M) by (apply lt_0_INR; exact HM_pos).
  destruct (argmax_mode_spec E_m M HM_pos) as [Hm_lt Hm_max].
  fold m_star in Hm_lt, Hm_max.
  assert (Htot : gsum E_m M = E_tot).
  { unfold E_m, HR, M, E_tot. apply hadamard_blocks_total_energy; exact HR_len. }
  assert (Hle_sum : E_tot <= INR M * E_m m_star).
  { rewrite <- Htot, <- gsum_const.
    apply gsum_le_compat. intros m Hm. apply Hm_max; exact Hm. }
  assert (Havg : E_tot / INR M <= E_m m_star).
  { apply Rmult_le_reg_l with (INR M); [exact HINR_pos|].
    unfold Rdiv. rewrite <- Rmult_assoc, (Rmult_comm (INR M) E_tot), Rmult_assoc, Rinv_r, Rmult_1_r by lra.
    exact Hle_sum. }
  repeat split.
  - exact Hm_lt.
  - apply Hm_max; exact HM_pos.
  - exact Havg.
  - assert (Hid : (1 - / INR M) * E_tot = E_tot - E_tot / INR M) by (unfold Rdiv; ring).
    rewrite Hid. lra.
Qed.

End Top1HadamardCorr.

(* ===================================================================== *)
(* 7. Intel AMX-INT8 (_tile_dpbusd, 16x16x32) B-tile packing & partition *)
(* ===================================================================== *)

Section AMX_Tile.

Open Scope nat_scope.

(* AMX VNNI B-tile layout: 8 K-groups x 16 rows x 4 bytes = 512 bytes. *)
Definition amx_b_idx (k4 ri j : nat) : nat := k4 * 64 + ri * 4 + j.

Theorem amx_b_idx_in_range : forall k4 ri j,
  k4 < 8 -> ri < 16 -> j < 4 -> amx_b_idx k4 ri j < 512.
Proof. intros k4 ri j Hk Hr Hj. unfold amx_b_idx. lia. Qed.

Theorem amx_b_idx_injective : forall k4 ri j k4' ri' j',
  k4 < 8 -> ri < 16 -> j < 4 ->
  k4' < 8 -> ri' < 16 -> j' < 4 ->
  amx_b_idx k4 ri j = amx_b_idx k4' ri' j' ->
  k4 = k4' /\ ri = ri' /\ j = j'.
Proof.
  intros k4 ri j k4' ri' j' Hk Hr Hj Hk' Hr' Hj' H.
  unfold amx_b_idx in H.
  assert (k4 = k4') by lia.
  assert (ri = ri') by lia.
  lia.
Qed.

Theorem amx_b_idx_surjective : forall idx,
  idx < 512 ->
  exists k4 ri j, k4 < 8 /\ ri < 16 /\ j < 4 /\ amx_b_idx k4 ri j = idx.
Proof.
  intros idx Hidx.
  exists (idx / 64), ((idx / 4) mod 16), (idx mod 4).
  pose proof (Nat.div_mod idx 64 ltac:(lia)) as Hdm64.
  pose proof (Nat.mod_upper_bound idx 64 ltac:(lia)) as Hmb64.
  pose proof (Nat.div_mod (idx mod 64) 4 ltac:(lia)) as Hdm4.
  pose proof (Nat.mod_upper_bound (idx mod 64) 4 ltac:(lia)) as Hmb4.
  assert (Hk4 : idx / 64 < 8) by (apply Nat.Div0.div_lt_upper_bound; lia).
  assert (Hri : (idx / 4) mod 16 < 16) by (apply Nat.mod_upper_bound; lia).
  assert (Hj  : idx mod 4 < 4) by (apply Nat.mod_upper_bound; lia).
  assert (Heq1 : idx / 4 = (idx / 64) * 16 + (idx mod 64) / 4).
  { rewrite Hdm64 at 1.
    replace (64 * (idx / 64)) with (((idx / 64) * 16) * 4) by lia.
    rewrite Nat.div_add_l by lia. lia. }
  assert (Heq2 : (idx / 4) mod 16 = (idx mod 64) / 4).
  { rewrite Heq1, Nat.add_comm, Nat.Div0.mod_add.
    apply Nat.mod_small. apply Nat.Div0.div_lt_upper_bound; lia. }
  assert (Heq3 : idx mod 4 = (idx mod 64) mod 4).
  { rewrite Hdm64 at 1.
    replace (64 * (idx / 64)) with (((idx / 64) * 16) * 4) by lia.
    rewrite Nat.add_comm, Nat.Div0.mod_add. reflexivity. }
  unfold amx_b_idx.
  split; [exact Hk4 | split; [exact Hri | split; [exact Hj | lia]]].
Qed.

(* Inverse lookup: packed B-tile byte at idx recovers exact weight (ri, k). *)
Definition amx_pack_b (w : nat -> nat -> Z) (idx : nat) : Z :=
  w ((idx / 4) mod 16) ((idx / 64) * 4 + idx mod 4).

Theorem amx_b_recovers_weight : forall w k4 ri j,
  k4 < 8 -> ri < 16 -> j < 4 ->
  amx_pack_b w (amx_b_idx k4 ri j) = w ri (k4 * 4 + j).
Proof.
  intros w k4 ri j Hk Hr Hj. unfold amx_pack_b, amx_b_idx.
  assert (Hdiv64 : (k4 * 64 + ri * 4 + j) / 64 = k4).
  { rewrite <- Nat.add_assoc, Nat.div_add_l by lia.
    rewrite Nat.div_small by lia. lia. }
  assert (Hdiv4 : (k4 * 64 + ri * 4 + j) / 4 = k4 * 16 + ri).
  { replace (k4 * 64 + ri * 4 + j) with ((k4 * 16 + ri) * 4 + j) by lia.
    rewrite Nat.div_add_l by lia. rewrite Nat.div_small by exact Hj. lia. }
  assert (Hmod16 : (k4 * 16 + ri) mod 16 = ri).
  { rewrite Nat.add_comm, Nat.Div0.mod_add. apply Nat.mod_small. exact Hr. }
  assert (Hmod4 : (k4 * 64 + ri * 4 + j) mod 4 = j).
  { replace (k4 * 64 + ri * 4 + j) with ((k4 * 16 + ri) * 4 + j) by lia.
    rewrite Nat.add_comm, Nat.Div0.mod_add. apply Nat.mod_small. exact Hj. }
  rewrite Hdiv64, Hdiv4, Hmod16, Hmod4. reflexivity.
Qed.

(* Splitting a 32-element Z sum into 8 K-groups of 4 elements. *)
Lemma zsum_split4 : forall (f : nat -> Z) m,
  zsum (fun k4 => zsum (fun j => f (k4 * 4 + j)) 4) m = zsum f (m * 4).
Proof.
  intros f m. induction m as [|m IH]; [reflexivity|].
  change (zsum (fun k4 : nat => zsum (fun j : nat => f (k4 * 4 + j)) 4) (S m))
    with (Z.add (zsum (fun k4 : nat => zsum (fun j : nat => f (k4 * 4 + j)) 4) m)
                (zsum (fun j : nat => f (m * 4 + j)) 4)).
  rewrite IH.
  replace (S m * 4) with (S (S (S (S (m * 4))))) by lia.
  cbn [zsum].
  replace (m * 4 + 0) with (m * 4) by lia.
  replace (m * 4 + 1) with (S (m * 4)) by lia.
  replace (m * 4 + 2) with (S (S (m * 4))) by lia.
  replace (m * 4 + 3) with (S (S (S (m * 4)))) by lia.
  lia.
Qed.

Lemma zsum_ext_Z : forall (f g : nat -> Z) n,
  (forall i, i < n -> f i = g i) -> zsum f n = zsum g n.
Proof.
  intros f g n. induction n as [|n IH]; intro H; [reflexivity|].
  cbn [zsum]. rewrite IH by (intros; apply H; lia). rewrite H by lia. reflexivity.
Qed.

(* AMX _tile_dpbusd computes the exact 32-element dot product per (ti, ri). *)
Theorem amx_dpbusd_exact_dot : forall (x : nat -> Z) (w : nat -> nat -> Z) ri,
  ri < 16 ->
  (zsum (fun k4 => zsum (fun j => (x (k4 * 4 + j)%nat + 128) * amx_pack_b w (amx_b_idx k4 ri j)) 4) 8
   - 128 * zsum (fun k => w ri k) 32 =
   zsum (fun k => x k * w ri k) 32)%Z.
Proof.
  intros x w ri Hri.
  assert (Hrew : zsum (fun k4 => zsum (fun j => ((x (k4 * 4 + j)%nat + 128) * amx_pack_b w (amx_b_idx k4 ri j))%Z) 4) 8 =
                 zsum (fun k => ((x k + 128) * w ri k)%Z) 32).
  { replace 32 with (8 * 4) by reflexivity.
    rewrite <- (zsum_split4 (fun k => ((x k + 128) * w ri k)%Z) 8).
    apply zsum_ext_Z. intros k4 Hk4.
    apply zsum_ext_Z. intros j Hj.
    rewrite amx_b_recovers_weight by lia. reflexivity. }
  rewrite Hrew.
  apply dpbusd_shift_identity.
Qed.

(* Disjoint cover of [r0, r1) x [0, nt) by AMX prefix / main 16x16 / token tail / suffix. *)
Theorem amx_row_token_partition : forall r0 r1 ra_s ra_e nt t_amx r t,
  r0 <= ra_s -> ra_s <= ra_e -> ra_e <= r1 -> t_amx <= nt ->
  r0 <= r < r1 -> t < nt ->
  (r0 <= r < ra_s /\ t < nt) \/
  (ra_s <= r < ra_e /\ t < t_amx) \/
  (ra_s <= r < ra_e /\ t_amx <= t < nt) \/
  (ra_e <= r < r1 /\ t < nt).
Proof. intros. lia. Qed.

Theorem amx_row_token_disjoint : forall r0 r1 ra_s ra_e nt t_amx r t,
  ra_s <= ra_e ->
  ~ ((r0 <= r < ra_s /\ t < nt) /\ (ra_s <= r < ra_e /\ t < t_amx)) /\
  ~ ((r0 <= r < ra_s /\ t < nt) /\ (ra_s <= r < ra_e /\ t_amx <= t < nt)) /\
  ~ ((r0 <= r < ra_s /\ t < nt) /\ (ra_e <= r < r1 /\ t < nt)) /\
  ~ ((ra_s <= r < ra_e /\ t < t_amx) /\ (ra_s <= r < ra_e /\ t_amx <= t < nt)) /\
  ~ ((ra_s <= r < ra_e /\ t < t_amx) /\ (ra_e <= r < r1 /\ t < nt)) /\
  ~ ((ra_s <= r < ra_e /\ t_amx <= t < nt) /\ (ra_e <= r < r1 /\ t < nt)).
Proof. intros. (repeat split); intros [[? ?] [? ?]]; lia. Qed.

End AMX_Tile.
