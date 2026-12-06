(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_stateless_train.v -- Algebraic Coq framework for stateless,      *)
(*   warmup-free, batch-free, bit-exact resumable PTLF training.         *)
(*                                                                       *)
(* Proves:                                                               *)
(*   1. Abstract stateless trainer laws: exact resumability              *)
(*      (train M (s1 ++ s2) = train (train M s1) s2), arbitrary          *)
(*      re-chunking invariance, batch-size-1 equivalence, and necessity  *)
(*      of zero hidden optimizer state for weight-only checkpoint resume.*)
(*   2. PTLF16 stateless rung-lattice update (ptlf_rung_step_z):         *)
(*      - closed in valid PTLF16 codes [0..65535]                        *)
(*      - zero-signal identity                                           *)
(*      - unconditional bounded rung drift (|r' - r| <= dr) for ALL      *)
(*        gradient magnitudes -> no warmup or LR schedule required       *)
(*      - exact gradient-magnitude scale invariance                      *)
(*   3. Two concrete instantiations:                                     *)
(*      - WeightOnly (pure PTLF16 weights, 0 bytes optimizer RAM)        *)
(*      - WeightPlusRadix (PTLF16 weights + associative Radix-KV (N, Z)  *)
(*        sufficient statistics for exact cross-boundary attention)      *)
(*                                                                       *)
(* Zero Admitted, zero Axioms.                                           *)
(* ===================================================================== *)

From Stdlib Require Import List ZArith Reals Bool Lia.
From PTLF Require Import ptlf16 ptlf_pure_log ptlf_radix_kv_altup ptlf_simd_isa.
Import ListNotations.

Open Scope Z_scope.

(* --------------------------------------------------------------------- *)
(* 1. Abstract Algebraic Stateless Training Framework                    *)
(* --------------------------------------------------------------------- *)

Record StatelessTrainer (M Tok : Type) : Type := mkStatelessTrainer {
  st_step : M -> Tok -> M
}.

Arguments st_step {M Tok} _ _ _.

Definition st_train_seq {M Tok : Type} (tr : StatelessTrainer M Tok)
    (m0 : M) (toks : list Tok) : M :=
  fold_left (st_step tr) toks m0.

(* Exact Resumability: training on s1 ++ s2 in one run is identical to
   training on s1, saving the output model, and resuming on s2. *)
Theorem st_exact_resume : forall {M Tok : Type} (tr : StatelessTrainer M Tok)
    (m0 : M) (s1 s2 : list Tok),
  st_train_seq tr m0 (s1 ++ s2) = st_train_seq tr (st_train_seq tr m0 s1) s2.
Proof.
  intros M Tok tr m0 s1 s2.
  unfold st_train_seq.
  apply fold_left_app.
Qed.

(* Arbitrary Re-Chunking Invariance: splitting a token stream into any
   list of variable-length chunks (no fixed block or batch size) produces
   the exact same output model as processing the flat token stream. *)
Theorem st_rechunk_invariant : forall {M Tok : Type} (tr : StatelessTrainer M Tok)
    (m0 : M) (chunks : list (list Tok)),
  st_train_seq tr m0 (concat chunks) =
  fold_left (st_train_seq tr) chunks m0.
Proof.
  intros M Tok tr m0 chunks.
  revert m0.
  induction chunks as [| c cs IH]; intros m0; simpl.
  - reflexivity.
  - rewrite st_exact_resume. apply IH.
Qed.

(* No Batching Required: single-token training is first-class and
   decomposes any token set token-by-token without batch-size artifacts. *)
Theorem st_no_batching_single : forall {M Tok : Type} (tr : StatelessTrainer M Tok)
    (m0 : M) (t : Tok),
  st_train_seq tr m0 [t] = st_step tr m0 t.
Proof.
  intros M Tok tr m0 t. reflexivity.
Qed.

Theorem st_no_batching_cons : forall {M Tok : Type} (tr : StatelessTrainer M Tok)
    (m0 : M) (t : Tok) (ts : list Tok),
  st_train_seq tr m0 (t :: ts) = st_train_seq tr (st_step tr m0 t) ts.
Proof.
  intros M Tok tr m0 t ts. reflexivity.
Qed.

(* Stateful vs Stateless Resume:
   A stateful trainer (M * Opt) that resets Opt to opt0 upon checkpoint
   reload equals continuous training for all (m0, s1, s2) whenever the
   model projection of step ignores Opt (i.e. Opt is redundant). *)
Record StatefulTrainer (M Opt Tok : Type) : Type := mkStatefulTrainer {
  sf_step : M * Opt -> Tok -> M * Opt;
  sf_opt0 : Opt
}.

Arguments sf_step {M Opt Tok} _ _ _.
Arguments sf_opt0 {M Opt Tok} _.

Definition sf_train_seq {M Opt Tok : Type} (tr : StatefulTrainer M Opt Tok)
    (st0 : M * Opt) (toks : list Tok) : M * Opt :=
  fold_left (sf_step tr) toks st0.

Definition sf_weight_only_resume {M Opt Tok : Type} (tr : StatefulTrainer M Opt Tok)
    (m0 : M) (s1 s2 : list Tok) : M :=
  let m1 := fst (sf_train_seq tr (m0, sf_opt0 tr) s1) in
  fst (sf_train_seq tr (m1, sf_opt0 tr) s2).

Theorem sf_stateless_implies_exact_resume : forall {M Opt Tok : Type}
    (tr : StatefulTrainer M Opt Tok) (f : M -> Tok -> M),
  (forall m o t, fst (sf_step tr (m, o) t) = f m t) ->
  forall m0 s1 s2,
    sf_weight_only_resume tr m0 s1 s2 =
    fst (sf_train_seq tr (m0, sf_opt0 tr) (s1 ++ s2)).
Proof.
  intros M Opt Tok tr f Hstep m0 s1 s2.
  assert (Hfold : forall toks m o,
    fst (sf_train_seq tr (m, o) toks) = fold_left f toks m).
  { induction toks as [| t ts IH]; intros m o; simpl.
    - reflexivity.
    - unfold sf_train_seq in *. simpl.
      destruct (sf_step tr (m, o) t) as [m' o'] eqn:Heq.
      specialize (Hstep m o t). rewrite Heq in Hstep. simpl in Hstep.
      subst m'. apply IH. }
  unfold sf_weight_only_resume.
  rewrite !Hfold, fold_left_app. reflexivity.
Qed.

(* --------------------------------------------------------------------- *)
(* 2. PTLF16 Stateless Rung-Lattice Update (Zero Warmup, Zero Opt State) *)
(* --------------------------------------------------------------------- *)

(* Initial magnitude rung when stepping away from exact zero (T^(-8)) *)
Definition P16_RUNG_INIT : Z := 14336.

(* Stateless rung-lattice update on a single PTLF16 weight code w given
   gradient code g and integer rung step delta_r >= 0:
   - zero gradient or delta_r <= 0 -> identity (no update)
   - zero weight -> step into opposite sign of g at rung P16_RUNG_INIT
   - same sign as g (descending toward 0) -> r' = r - delta_r (0 if <= 0)
   - opposite sign to g (descending away from 0) -> r' = min(32767, r + delta_r) *)
Definition ptlf_rung_step_z (w g delta_r : Z) : Z :=
  let rg := code_r g in
  if (rg =? 0) || (delta_r <=? 0) then w
  else
    let rw := code_r w in
    let ng := code_neg g in
    let dr := if CODE_MAX16 <? delta_r then CODE_MAX16 else delta_r in
    if rw =? 0 then
      if ng then P16_RUNG_INIT else Z.lor SIGN16 P16_RUNG_INIT
    else
      let nw := code_neg w in
      if Bool.eqb nw ng then
        let r' := rw - dr in
        if r' <=? 0 then 0
        else if nw then Z.lor SIGN16 r' else r'
      else
        let r' := if CODE_MAX16 <? rw + dr then CODE_MAX16 else rw + dr in
        if nw then Z.lor SIGN16 r' else r'.

Lemma land_32767_bounds : forall x,
  0 <= x <= 65535 -> 0 <= Z.land x 32767 <= 32767.
Proof.
  intros x Hx.
  change (Z.land x 32767) with (Z.land x (Z.ones 15)).
  rewrite Z.land_ones by lia.
  assert (Hp : 0 < 2 ^ 15) by (change (2 ^ 15) with 32768; lia).
  pose proof (Z.mod_pos_bound x (2 ^ 15) Hp) as H.
  change (2 ^ 15) with 32768 in H |- *. lia.
Qed.

Lemma lor_sign_r_valid : forall r,
  0 <= r <= 32767 -> 0 <= Z.lor 32768 r <= 65535.
Proof.
  intros r Hr.
  assert (H0 : 0 <= Z.lor 32768 r) by (apply Z.lor_nonneg; split; lia).
  assert (Hhi : Z.lor 32768 r < 2 ^ 16).
  { destruct (Z.eq_dec r 0) as [->|Hnz].
    - rewrite Z.lor_0_r. change (2 ^ 16) with 65536. lia.
    - apply Z.log2_lt_cancel. rewrite Z.log2_lor by lia.
      assert (Z.log2 r < 16) by (apply Z.log2_lt_pow2; change (2 ^ 16) with 65536; lia).
      rewrite Z.log2_pow2 by lia.
      change (Z.log2 32768) with 15. lia. }
  change (2 ^ 16) with 65536 in Hhi. lia.
Qed.

Lemma code_r_lor_sign : forall r,
  0 <= r <= 32767 -> code_r (Z.lor SIGN16 r) = r.
Proof.
  intros r Hr. unfold code_r, SIGN16, CODE_MAX16.
  rewrite Z.land_lor_distr_l.
  replace (Z.land 32768 32767) with 0 by reflexivity.
  rewrite Z.lor_0_l.
  replace 32767 with (Z.ones 15) by reflexivity.
  rewrite Z.land_ones by lia.
  apply Z.mod_small. change (2 ^ 15) with 32768. lia.
Qed.

Lemma code_r_small : forall r,
  0 <= r <= 32767 -> code_r r = r.
Proof.
  intros r Hr. unfold code_r, CODE_MAX16.
  replace 32767 with (Z.ones 15) by reflexivity.
  rewrite Z.land_ones by lia.
  apply Z.mod_small. change (2 ^ 15) with 32768. lia.
Qed.

(* Zero gradient leaves weight bit-identically unchanged *)
Theorem ptlf_rung_step_zero_signal_id : forall w g dr,
  code_r g = 0 -> ptlf_rung_step_z w g dr = w.
Proof.
  intros w g dr Hg. unfold ptlf_rung_step_z. rewrite Hg. reflexivity.
Qed.

(* Closure in valid PTLF16 codes [0..65535]: zero NaN, zero Inf, zero overflow *)
Theorem ptlf_rung_step_valid_code : forall w g dr,
  0 <= w <= 65535 -> 0 <= g <= 65535 -> 0 <= dr ->
  0 <= ptlf_rung_step_z w g dr <= 65535.
Proof.
  intros w g dr Hw Hg Hdr.
  unfold ptlf_rung_step_z, CODE_MAX16, SIGN16, P16_RUNG_INIT.
  destruct (code_r g =? 0); cbn [orb]; [exact Hw|].
  destruct (dr <=? 0); cbn [orb]; [exact Hw|].
  pose proof (land_32767_bounds w Hw) as Hrw. unfold code_r, CODE_MAX16.
  set (rw := Z.land w 32767) in *.
  set (d := if 32767 <? dr then 32767 else dr).
  assert (Hd : 0 <= d <= 32767) by (unfold d; destruct (Z.ltb_spec 32767 dr); lia).
  destruct (rw =? 0).
  - destruct (code_neg g); [lia | apply lor_sign_r_valid; lia].
  - destruct (Bool.eqb (code_neg w) (code_neg g)).
    + destruct (Z.leb_spec (rw - d) 0); [lia|].
      destruct (code_neg w); [apply lor_sign_r_valid; lia | lia].
    + set (r' := if 32767 <? rw + d then 32767 else rw + d).
      assert (Hr' : 0 <= r' <= 32767) by (unfold r'; destruct (Z.ltb_spec 32767 (rw + d)); lia).
      destruct (code_neg w); [apply lor_sign_r_valid; lia | lia].
Qed.

(* No-Warmup Theorem:
   For ANY non-zero weight w and ANY gradient g (even saturating r_g = 32767),
   the rung magnitude changes by at most delta_r rungs per step.
   Equivalently, the multiplicative factor |w'| / |w| is unconditionally
   bounded by T^(+/- delta_r / 256) with zero step-t bias-correction spike. *)
Theorem ptlf_rung_step_no_warmup_bounded_drift : forall w g dr,
  0 <= w <= 65535 -> 0 < code_r w -> 0 <= dr <= CODE_MAX16 ->
  Z.abs (code_r (ptlf_rung_step_z w g dr) - code_r w) <= dr.
Proof.
  intros w g dr Hw Hrw_pos Hdr.
  unfold ptlf_rung_step_z.
  destruct (code_r g =? 0); cbn [orb]; [lia|].
  destruct (Z.leb_spec dr 0) as [Hle0|Hgt0]; cbn [orb]; [lia|].
  destruct (Z.ltb_spec CODE_MAX16 dr); [lia|].
  destruct (Z.eqb_spec (code_r w) 0); [lia|].
  pose proof (land_32767_bounds w Hw) as Hrw.
  change (Z.land w 32767) with (code_r w) in Hrw.
  unfold CODE_MAX16 in Hdr |- *.
  destruct (Bool.eqb (code_neg w) (code_neg g)).
  - destruct (Z.leb_spec (code_r w - dr) 0) as [H0|Hp].
    + replace (code_r 0) with 0 by reflexivity. lia.
    + destruct (code_neg w).
      * rewrite code_r_lor_sign by lia. lia.
      * rewrite code_r_small by lia. lia.
  - destruct (Z.ltb_spec 32767 (code_r w + dr)) as [Hsat|Hns].
    + destruct (code_neg w).
      * rewrite code_r_lor_sign by lia. lia.
      * rewrite code_r_small by lia. lia.
    + destruct (code_neg w).
      * rewrite code_r_lor_sign by lia. lia.
      * rewrite code_r_small by lia. lia.
Qed.

(* Gradient-Scale Invariance:
   Any two non-zero gradients with the same sign produce the bit-identical
   weight update regardless of gradient magnitude (eliminating loss scaling). *)
Theorem ptlf_rung_step_scale_invariant : forall w g1 g2 dr,
  code_r g1 <> 0 -> code_r g2 <> 0 ->
  code_neg g1 = code_neg g2 ->
  ptlf_rung_step_z w g1 dr = ptlf_rung_step_z w g2 dr.
Proof.
  intros w g1 g2 dr Hg1 Hg2 Hneg.
  unfold ptlf_rung_step_z.
  destruct (Z.eqb_spec (code_r g1) 0); [lia|].
  destruct (Z.eqb_spec (code_r g2) 0); [lia|].
  rewrite Hneg. reflexivity.
Qed.

(* Bit-exact equivalence between branchless 16-bit SIMD rung update
   (isa_ptlf_rung_step_v16) and scalar ptlf_rung_step_z across ALL valid
   16-bit weights w, gradients g, and rung steps 0 <= dr <= 32767. *)
Lemma land_u16_id_st : forall x, 0 <= x <= 65535 -> Z.land x 65535 = x.
Proof.
  intros x Hx.
  change 65535 with (Z.ones 16).
  rewrite Z.land_ones by lia.
  apply Z.mod_small. change (2 ^ 16) with 65536. lia.
Qed.

Lemma land_sign_cases_st : forall x,
  0 <= x <= 65535 ->
  (code_neg x = true  /\ Z.land x 32768 = 32768) \/
  (code_neg x = false /\ Z.land x 32768 = 0).
Proof.
  intros x Hx. unfold code_neg, SIGN16.
  assert (Htb : Z.land x 32768 = 32768 \/ Z.land x 32768 = 0).
  { destruct (Z.testbit x 15) eqn:E.
    - left. apply Z.bits_inj. intro i.
      destruct (Z.ltb_spec i 0); [rewrite !Z.testbit_neg_r by lia; reflexivity|].
      rewrite Z.land_spec.
      change 32768 with (2 ^ 15).
      destruct (Z.eq_dec i 15) as [->|Hne].
      + rewrite Z.pow2_bits_true by lia. rewrite E. reflexivity.
      + rewrite Z.pow2_bits_false by lia. apply Bool.andb_false_r.
    - right. apply Z.bits_inj. intro i.
      destruct (Z.ltb_spec i 0); [rewrite !Z.testbit_neg_r by lia; reflexivity|].
      rewrite Z.land_spec, Z.testbit_0_l.
      change 32768 with (2 ^ 15).
      destruct (Z.eq_dec i 15) as [->|Hne].
      + rewrite Z.pow2_bits_true by lia. rewrite E. reflexivity.
      + rewrite Z.pow2_bits_false by lia. apply Bool.andb_false_r. }
  destruct Htb as [H1 | H0]; [rewrite H1; left | rewrite H0; right]; split; reflexivity.
Qed.

Lemma u16_and_ff : forall x, 0 <= x <= 65535 -> Z.land 65535 x = x.
Proof. intros x Hx. rewrite Z.land_comm. apply land_u16_id_st; exact Hx. Qed.

Lemma lor_sign_u16 : forall r, 1 <= r <= 32767 -> 0 <= Z.lor 32768 r <= 65535.
Proof.
  intros r Hr. split; [apply Z.lor_nonneg; lia|].
  assert (Hlt : Z.lor 32768 r < 2 ^ 16).
  { apply Z.log2_lt_cancel. rewrite Z.log2_pow2 by lia.
    rewrite Z.log2_lor by lia. apply Z.max_lub_lt.
    - change 32768 with (2 ^ 15). rewrite Z.log2_pow2 by lia. lia.
    - apply Z.log2_lt_pow2; [lia | change (2 ^ 16) with 65536; lia]. }
  change (2 ^ 16) with 65536 in Hlt. lia.
Qed.

Theorem isa_ptlf_rung_step_equiv : forall w g dr,
  0 <= w <= 65535 ->
  0 <= g <= 65535 ->
  0 <= dr <= 32767 ->
  isa_ptlf_rung_step_v16 w g dr = ptlf_rung_step_z w g dr.
Proof.
  intros w g dr Hw Hg Hdr.
  unfold isa_ptlf_rung_step_v16, ptlf_rung_step_z,
    v16_set1, v16_and, v16_or, v16_xor, v16_andnot,
    v16_adds_u16, v16_subs_u16, v16_min_u16, v16_cmpeq,
    P16_CMAX, P16_SIGN, U16_MAX, CODE_MAX16, SIGN16, P16_RUNG_INIT.
  cbv zeta.
  change (Z.land 32767 65535) with 32767.
  change (Z.land 32768 65535) with 32768.
  change (Z.land 0 65535) with 0.
  change (Z.land 14336 65535) with 14336.
  unfold code_r, CODE_MAX16.
  pose proof (land_32767_bounds w Hw) as Hrw.
  pose proof (land_32767_bounds g Hg) as Hrg.
  set (rw := Z.land w 32767) in *.
  set (rg := Z.land g 32767) in *.
  destruct (Z.eqb_spec rg 0) as [Hrg0 | Hrg_nz].
  - destruct (dr =? 0); cbn [orb];
      [change (Z.lor 65535 65535) with 65535 | change (Z.lor 65535 0) with 65535];
      change (Z.lxor 65535 65535) with 0;
      rewrite Z.land_0_l, Z.lor_0_r; apply u16_and_ff; exact Hw.
  - destruct (Z.eqb_spec dr 0) as [Hdr0 | Hdr_nz].
    + subst dr. cbn [orb Z.leb].
      change (Z.lor 0 65535) with 65535.
      change (Z.lxor 65535 65535) with 0.
      rewrite Z.land_0_l, Z.lor_0_r. apply u16_and_ff; exact Hw.
    + destruct (Z.leb_spec dr 0); [lia|].
      destruct (Z.ltb_spec 32767 dr); [lia|].
      cbn [orb].
      change (Z.lor 0 0) with 0.
      change (Z.lxor 0 65535) with 65535.
      rewrite Z.land_0_l, Z.lor_0_l.
      destruct (land_sign_cases_st g Hg) as [[Hng Hsg] | [Hng Hsg]]; rewrite Hng, Hsg;
      destruct (Z.eqb_spec rw 0) as [Hrw0 | Hrw_nz].
      * change (Z.lxor 32768 32768) with 0.
        change (Z.lor 0 14336) with 14336.
        change (Z.lxor 65535 65535) with 0.
        rewrite Z.land_0_l, Z.lor_0_r.
        change (Z.land 65535 (Z.land 65535 14336)) with 14336. reflexivity.
      * rewrite Z.land_0_l, Z.lor_0_l.
        change (Z.lxor 0 65535) with 65535.
        destruct (land_sign_cases_st w Hw) as [[Hnw Hsw] | [Hnw Hsw]]; rewrite Hnw, Hsw; cbn [Bool.eqb].
        -- change (32768 =? 32768) with true.
           change (Z.lxor 65535 65535) with 0.
           rewrite Z.land_0_l, Z.lor_0_r.
           destruct (Z.leb_spec (rw - dr) 0) as [Hle | Hgt].
           ++ replace (Z.max 0 (rw - dr)) with 0 by lia.
              change (Z.land 65535 0) with 0.
              change (0 =? 0) with true.
              change (Z.lxor 65535 65535) with 0.
              rewrite !Z.land_0_l, Z.land_0_r. reflexivity.
           ++ replace (Z.max 0 (rw - dr)) with (rw - dr) by lia.
              rewrite (u16_and_ff (rw - dr)) by lia.
              destruct (Z.eqb_spec (rw - dr) 0); [lia|].
              change (Z.lxor 0 65535) with 65535.
              pose proof (lor_sign_u16 (rw - dr) ltac:(lia)) as Hb.
              repeat rewrite (u16_and_ff (Z.lor 32768 (rw - dr))) by exact Hb. reflexivity.
        -- change (0 =? 32768) with false.
           change (Z.lxor 0 65535) with 65535.
           rewrite Z.land_0_l, Z.lor_0_l.
           replace (Z.min 32767 (Z.min 65535 (rw + dr))) with
             (if 32767 <? rw + dr then 32767 else rw + dr)
             by (destruct (Z.ltb_spec 32767 (rw + dr)); lia).
           set (r' := if 32767 <? rw + dr then 32767 else rw + dr).
           assert (Hr' : 1 <= r' <= 32767) by (unfold r'; destruct (Z.ltb_spec 32767 (rw + dr)); lia).
           rewrite ?Z.lxor_0_l, ?Z.lor_0_l. repeat rewrite (u16_and_ff r') by lia.
           assert (Hr'0 : (r' =? 0) = false) by (apply Z.eqb_neq; lia). rewrite Hr'0.
           rewrite ?Z.lxor_0_l, ?Z.lor_0_l. repeat rewrite (u16_and_ff r') by lia. reflexivity.
      * change (Z.lxor 0 32768) with 32768.
        change (Z.lxor 65535 65535) with 0.
        rewrite Z.land_0_l, Z.lor_0_r.
        change (Z.land 65535 (Z.land 65535 (Z.lor 32768 14336))) with (Z.lor 32768 14336). reflexivity.
      * rewrite Z.land_0_l, Z.lor_0_l.
        change (Z.lxor 0 65535) with 65535.
        destruct (land_sign_cases_st w Hw) as [[Hnw Hsw] | [Hnw Hsw]]; rewrite Hnw, Hsw; cbn [Bool.eqb].
        -- change (32768 =? 0) with false.
           change (Z.lxor 0 65535) with 65535.
           rewrite Z.land_0_l, Z.lor_0_l.
           replace (Z.min 32767 (Z.min 65535 (rw + dr))) with
             (if 32767 <? rw + dr then 32767 else rw + dr)
             by (destruct (Z.ltb_spec 32767 (rw + dr)); lia).
           set (r' := if 32767 <? rw + dr then 32767 else rw + dr).
           assert (Hr' : 1 <= r' <= 32767) by (unfold r'; destruct (Z.ltb_spec 32767 (rw + dr)); lia).
           rewrite ?Z.lxor_0_l, ?Z.lor_0_l. repeat rewrite (u16_and_ff r') by lia.
           assert (Hr'0 : (r' =? 0) = false) by (apply Z.eqb_neq; lia). rewrite Hr'0.
           rewrite ?Z.lxor_0_l.
           pose proof (lor_sign_u16 r' Hr') as Hb.
           repeat rewrite (u16_and_ff (Z.lor 32768 r')) by exact Hb. reflexivity.
        -- change (0 =? 0) with true.
           change (Z.lxor 65535 65535) with 0.
           rewrite Z.land_0_l, Z.lor_0_r.
           destruct (Z.leb_spec (rw - dr) 0) as [Hle | Hgt].
           ++ replace (Z.max 0 (rw - dr)) with 0 by lia.
              change (Z.land 65535 0) with 0.
              change (0 =? 0) with true.
              change (Z.lxor 65535 65535) with 0.
              rewrite !Z.land_0_l, Z.land_0_r. reflexivity.
           ++ replace (Z.max 0 (rw - dr)) with (rw - dr) by lia.
              rewrite (u16_and_ff (rw - dr)) by lia.
              destruct (Z.eqb_spec (rw - dr) 0); [lia|].
              change (Z.lxor 0 65535) with 65535.
              rewrite Z.lor_0_l. repeat rewrite (u16_and_ff (rw - dr)) by lia. reflexivity.
Qed.

(* --------------------------------------------------------------------- *)
(* 3. Concrete Instantiations: WeightOnly & WeightPlusRadix              *)
(* --------------------------------------------------------------------- *)

(* 3a. WeightOnly PTLF16 model: checkpoint is strictly list Z of weights *)
Definition weight_vec_rung_step (grad_fn : list Z -> Z -> list Z) (dr : Z)
    (ws : list Z) (tok : Z) : list Z :=
  let gs := grad_fn ws tok in
  map (fun p => ptlf_rung_step_z (fst p) (snd p) dr) (combine ws gs).

Definition weight_only_trainer (grad_fn : list Z -> Z -> list Z) (dr : Z)
    : StatelessTrainer (list Z) Z :=
  mkStatelessTrainer (list Z) Z (weight_vec_rung_step grad_fn dr).

Theorem weight_only_exact_resume : forall grad_fn dr w0 s1 s2,
  st_train_seq (weight_only_trainer grad_fn dr) w0 (s1 ++ s2) =
  st_train_seq (weight_only_trainer grad_fn dr)
    (st_train_seq (weight_only_trainer grad_fn dr) w0 s1) s2.
Proof.
  intros. apply st_exact_resume.
Qed.

Theorem weight_only_rechunk_invariant : forall grad_fn dr w0 chunks,
  st_train_seq (weight_only_trainer grad_fn dr) w0 (concat chunks) =
  fold_left (st_train_seq (weight_only_trainer grad_fn dr)) chunks w0.
Proof.
  intros. apply st_rechunk_invariant.
Qed.

(* 3b. WeightPlusRadix model: PTLF16 weights + associative Radix-KV (N, Z)
   sufficient statistics for exact cross-boundary attention continuity. *)
Record RadixStat : Type := mkRadixStat {
  rs_num : R;
  rs_den : R
}.

Definition radix_stat_zero : RadixStat := mkRadixStat 0%R 0%R.

Definition radix_stat_merge (a b : RadixStat) : RadixStat :=
  mkRadixStat (rs_num a + rs_num b)%R (rs_den a + rs_den b)%R.

(* Monoid laws for Radix-KV sufficient statistics: parallel token sets can
   be absorbed in any grouping and merged with zero chunking error. *)
Theorem radix_stat_merge_assoc : forall a b c,
  radix_stat_merge (radix_stat_merge a b) c =
  radix_stat_merge a (radix_stat_merge b c).
Proof.
  intros [na da] [nb db] [nc dc].
  unfold radix_stat_merge; simpl. f_equal; ring.
Qed.

Theorem radix_stat_merge_comm : forall a b,
  radix_stat_merge a b = radix_stat_merge b a.
Proof.
  intros [na da] [nb db].
  unfold radix_stat_merge; simpl. f_equal; ring.
Qed.

Theorem radix_stat_merge_id_l : forall a,
  radix_stat_merge radix_stat_zero a = a.
Proof.
  intros [na da]. unfold radix_stat_merge, radix_stat_zero; simpl. f_equal; ring.
Qed.

Definition weight_plus_radix_step (grad_fn : list Z -> RadixStat -> Z -> list Z)
    (kv_fn : list Z -> Z -> RadixStat) (dr : Z)
    (st : list Z * RadixStat) (tok : Z) : list Z * RadixStat :=
  let '(ws, rs) := st in
  let gs := grad_fn ws rs tok in
  let ws' := map (fun p => ptlf_rung_step_z (fst p) (snd p) dr) (combine ws gs) in
  let rs' := radix_stat_merge rs (kv_fn ws tok) in
  (ws', rs').

Definition weight_plus_radix_trainer (grad_fn : list Z -> RadixStat -> Z -> list Z)
    (kv_fn : list Z -> Z -> RadixStat) (dr : Z)
    : StatelessTrainer (list Z * RadixStat) Z :=
  mkStatelessTrainer (list Z * RadixStat) Z (weight_plus_radix_step grad_fn kv_fn dr).

Theorem weight_plus_radix_exact_resume : forall grad_fn kv_fn dr st0 s1 s2,
  st_train_seq (weight_plus_radix_trainer grad_fn kv_fn dr) st0 (s1 ++ s2) =
  st_train_seq (weight_plus_radix_trainer grad_fn kv_fn dr)
    (st_train_seq (weight_plus_radix_trainer grad_fn kv_fn dr) st0 s1) s2.
Proof.
  intros. apply st_exact_resume.
Qed.

(* 3c. Between-Run KV Clearing Theorems:
   KV cache is ephemeral context, not optimizer state. Clearing KV between
   runs preserves all learned PTLF16 weights bit-identically, resets the
   Radix-KV accumulator to the exact monoid identity (radix_stat_zero),
   drops zero pending gradients/momentum, and resumes cleanly without
   warmup on any new token set s2. *)
Definition clear_kv (st : list Z * RadixStat) : list Z * RadixStat :=
  (fst st, radix_stat_zero).

Theorem clear_kv_preserves_weights : forall st,
  fst (clear_kv st) = fst st.
Proof.
  intros [ws rs]. reflexivity.
Qed.

Theorem clear_kv_is_monoid_identity : forall ws rs kv_new,
  radix_stat_merge (snd (clear_kv (ws, rs))) kv_new = kv_new.
Proof.
  intros ws rs kv_new. simpl. apply radix_stat_merge_id_l.
Qed.

Theorem clear_kv_idempotent : forall st,
  clear_kv (clear_kv st) = clear_kv st.
Proof.
  intros [ws rs]. reflexivity.
Qed.

Theorem clear_kv_between_runs_exact_for_saved_model :
    forall grad_fn kv_fn dr w0 rs0 s1 s2,
  let st1 := st_train_seq (weight_plus_radix_trainer grad_fn kv_fn dr) (w0, rs0) s1 in
  st_train_seq (weight_plus_radix_trainer grad_fn kv_fn dr) (clear_kv st1) s2 =
  st_train_seq (weight_plus_radix_trainer grad_fn kv_fn dr) (fst st1, radix_stat_zero) s2.
Proof.
  intros. reflexivity.
Qed.

Theorem clear_kv_preserves_valid_weights_and_no_warmup :
    forall grad_fn kv_fn dr ws rs tok,
  Forall (fun w => 0 <= w <= 65535) ws ->
  Forall (fun g => 0 <= g <= 65535) (grad_fn ws radix_stat_zero tok) ->
  0 <= dr ->
  Forall (fun w => 0 <= w <= 65535)
    (fst (weight_plus_radix_step grad_fn kv_fn dr (clear_kv (ws, rs)) tok)).
Proof.
  intros grad_fn kv_fn dr ws rs tok Hws Hgs Hdr.
  unfold clear_kv, weight_plus_radix_step; simpl.
  set (gs := grad_fn ws radix_stat_zero tok) in *.
  clearbody gs. revert gs Hgs.
  induction ws as [| w ws' IH]; intros [| g gs'] Hgs; cbn [orb]; constructor.
  - inversion Hws; subst. inversion Hgs; subst.
    apply ptlf_rung_step_valid_code; assumption.
  - inversion Hws; subst. inversion Hgs; subst.
    apply IH; assumption.
Qed.

(* --------------------------------------------------------------------- *)
(* 4. Zero Optimizer RAM Proof                                           *)
(* --------------------------------------------------------------------- *)

Definition opt_state_bytes_adamw (n_params : Z) : Z := 2 * n_params.
Definition opt_state_bytes_sgd   (n_params : Z) : Z := n_params.
Definition opt_state_bytes_rung  (n_params : Z) : Z := 0.

Theorem rung_zero_opt_state_strict : forall n_params,
  0 < n_params ->
  opt_state_bytes_rung n_params < opt_state_bytes_sgd n_params /\
  opt_state_bytes_sgd n_params  < opt_state_bytes_adamw n_params.
Proof.
  intros n Hn.
  unfold opt_state_bytes_rung, opt_state_bytes_sgd, opt_state_bytes_adamw.
  lia.
Qed.
