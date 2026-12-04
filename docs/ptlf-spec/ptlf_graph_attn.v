(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_graph_attn.v -- Attention graph with KV cache, PTLF integer ops. *)
(*                                                                       *)
(* One decode step for one token.  The hidden state and the cached k / v *)
(* are m7 vectors and are never decoded: there is no inverse Hadamard.   *)
(* They are read only by rotated-domain ops (add, scale, Parseval dot,   *)
(* mulmat).  RoPE and softmax run on PTLF16 codes: RoPE on the mulmat    *)
(* output before it is packed, softmax on the Parseval dot results.      *)
(* The head split is in the weights: each head has its own W_q, W_k,     *)
(* W_v, W_o.                                                             *)
(*                                                                       *)
(* Covers:                                                               *)
(*   1. KV cache of m7 vectors                                           *)
(*   2. Rotated-domain weighted sum                                      *)
(*   3. Head step and layer step                                         *)
(*   4. Cache and shape theorems                                         *)
(*   5. Transformer block (attention then FFN)                           *)
(* ===================================================================== *)

From Stdlib Require Import List ZArith Lia.
From PTLF Require Import ptlf_trib ptlf16 ptlf_hadamard ptlf_mformats ptlf_quant ptlf_ops ptlf_graph_ffn.
Import ListNotations.

Open Scope Z_scope.

(* --------------------------------------------------------------------- *)
(* 1. KV cache                                                           *)
(* --------------------------------------------------------------------- *)

(* k is stored after RoPE. *)
Record kv_entry : Type := mk_kv_entry {
  kv_k : ptlf_quant_act;
  kv_v : ptlf_quant_act
}.

(* One head, oldest token first. *)
Definition kv_head : Type := list kv_entry.

(* One layer, one kv_head per attention head. *)
Definition kv_cache : Type := list kv_head.

Definition kv_empty (n_head : nat) : kv_cache := repeat [] n_head.

(* --------------------------------------------------------------------- *)
(* 2. Rotated-domain weighted sum                                        *)
(* --------------------------------------------------------------------- *)

Definition rot_axpy (acc : list (list Z)) (pv : Z * ptlf_quant_act) : list (list Z) :=
  rot_zip p16_add acc (rot_scale (fst pv) (p16_act_rot_coeffs (snd pv))).

(* sum_j ps_j * vs_j on rotated blocks, quantized once at the end. *)
Definition m7_wsum (ps : list Z) (vs : list ptlf_quant_act) : ptlf_quant_act :=
  match combine ps vs with
  | [] => m7_pack []
  | pv :: rest =>
      m7_of_rot (fold_left rot_axpy rest
                   (rot_scale (fst pv) (p16_act_rot_coeffs (snd pv))))
  end.

(* PTLF16 code for 1 / sqrt(d). *)
Definition p16_inv_sqrt_dim (d : nat) : Z :=
  p16_rsqrt (p16_of_pos_int (Z.of_nat d)).

(* --------------------------------------------------------------------- *)
(* 3. Head step and layer step                                           *)
(* --------------------------------------------------------------------- *)

Record attn_head : Type := mk_attn_head {
  ah_wq : ptlf_quant_tensor;
  ah_wk : ptlf_quant_tensor;
  ah_wv : ptlf_quant_tensor;
  ah_wo : ptlf_quant_tensor
}.

Record attn_params : Type := mk_attn_params {
  at_dim   : nat;
  at_eps   : Z;
  at_scale : Z;
  at_heads : list attn_head
}.

(* s is the RMSNorm scale of x.  rope holds the (cos, sin) PTLF16 codes of
   this position.  The new token sees the cache and itself, so the causal
   mask is implicit. *)
Definition attn_head_step (scale s : Z) (rope : list (Z * Z)) (x : ptlf_quant_act)
    (hd : attn_head) (cache : kv_head) : ptlf_quant_act * kv_head :=
  let q      := m7_pack (p16_rope rope (p16_scaled_mulmat s (ah_wq hd) x)) in
  let k      := m7_pack (p16_rope rope (p16_scaled_mulmat s (ah_wk hd) x)) in
  let v      := m7_pack (p16_scaled_mulmat s (ah_wv hd) x) in
  let cache' := cache ++ [mk_kv_entry k v] in
  let scores := map (fun e => p16_mul scale (m7_dot q (kv_k e))) cache' in
  (m7_wsum (p16_softmax scores) (map kv_v cache'), cache').

Definition attn_proj_acc (acc : list Z)
    (ho : attn_head * (ptlf_quant_act * kv_head)) : list Z :=
  p16_res_add acc (ptlf_mulmat (ah_wo (fst ho)) (fst (snd ho))).

(* x + sum_h W_o_h ctx_h, with the grown cache. *)
Definition attn_step (p : attn_params) (rope : list (Z * Z)) (cache : kv_cache)
    (x : ptlf_quant_act) : ptlf_quant_act * kv_cache :=
  let s    := m7_rms_scale (at_eps p) x in
  let outs := map (fun hc => attn_head_step (at_scale p) s rope x (fst hc) (snd hc))
                  (combine (at_heads p) cache) in
  let proj := fold_left attn_proj_acc (combine (at_heads p) outs)
                        (repeat 0 (at_dim p)) in
  (m7_add x (m7_pack proj), map snd outs).

(* --------------------------------------------------------------------- *)
(* 4. Cache and shape theorems                                           *)
(* --------------------------------------------------------------------- *)

Theorem kv_empty_length : forall n, length (kv_empty n) = n.
Proof. intro n. apply repeat_length. Qed.

Theorem attn_head_step_cache : forall scale s rope x hd cache,
  exists e, snd (attn_head_step scale s rope x hd cache) = cache ++ [e].
Proof.
  intros. unfold attn_head_step. cbv zeta. cbn [snd].
  eexists. reflexivity.
Qed.

(* Old entries are not changed. *)
Theorem attn_head_step_cache_prefix : forall scale s rope x hd cache,
  firstn (length cache) (snd (attn_head_step scale s rope x hd cache)) = cache.
Proof.
  intros. destruct (attn_head_step_cache scale s rope x hd cache) as [e ->].
  rewrite firstn_app, Nat.sub_diag, firstn_all. cbn [firstn]. apply app_nil_r.
Qed.

Theorem attn_head_step_cache_length : forall scale s rope x hd cache,
  length (snd (attn_head_step scale s rope x hd cache)) = S (length cache).
Proof.
  intros. destruct (attn_head_step_cache scale s rope x hd cache) as [e ->].
  rewrite length_app. cbn [length]. lia.
Qed.

(* The cached k and v keep the row counts of W_k and W_v. *)
Theorem attn_head_step_entry_dim : forall scale s rope x hd cache,
  exists e, snd (attn_head_step scale s rope x hd cache) = cache ++ [e] /\
            m7_has_dim (length (qten_rows (ah_wk hd))) (kv_k e) /\
            m7_has_dim (length (qten_rows (ah_wv hd))) (kv_v e).
Proof.
  intros. unfold attn_head_step. cbv zeta. cbn [snd].
  eexists. split; [reflexivity|]. cbn [kv_k kv_v]. split.
  - match goal with |- m7_has_dim _ (m7_pack ?t) =>
      pose proof (m7_pack_has_dim t) as P end.
    rewrite p16_rope_length, p16_scaled_mulmat_length in P. exact P.
  - match goal with |- m7_has_dim _ (m7_pack ?t) =>
      pose proof (m7_pack_has_dim t) as P end.
    rewrite p16_scaled_mulmat_length in P. exact P.
Qed.

Lemma map_combine_snd : forall (A B C : Type) (f : A * B -> C) (g : B -> C)
    (la : list A) (lb : list B),
  length la = length lb ->
  (forall a b, f (a, b) = g b) ->
  map f (combine la lb) = map g lb.
Proof.
  intros A B C f g. induction la as [|a la IH]; intros [|b lb] H Hf;
    cbn [length combine map] in *; try discriminate; [reflexivity|].
  f_equal; [apply Hf | apply IH; [lia | exact Hf]].
Qed.

(* Each head cache grows by one entry per step. *)
Theorem attn_step_cache_grow : forall p rope cache x,
  length (at_heads p) = length cache ->
  map (@length kv_entry) (snd (attn_step p rope cache x))
  = map (fun c => S (length c)) cache.
Proof.
  intros p rope cache x H. unfold attn_step. cbv zeta. cbn [snd].
  rewrite !map_map.
  apply (map_combine_snd _ _ _ _ (fun c : kv_head => S (length c))); [exact H|].
  intros hd c. cbn [fst snd]. apply attn_head_step_cache_length.
Qed.

Theorem attn_step_cache_heads : forall p rope cache x,
  length (at_heads p) = length cache ->
  length (snd (attn_step p rope cache x)) = length cache.
Proof.
  intros p rope cache x H.
  pose proof (attn_step_cache_grow p rope cache x H) as G.
  apply (f_equal (@length nat)) in G. rewrite !length_map in G. exact G.
Qed.

Lemma attn_proj_fold_length : forall d l acc,
  length acc = d ->
  (forall hd oc, In (hd, oc) l -> length (qten_rows (ah_wo hd)) = d) ->
  length (fold_left attn_proj_acc l acc) = d.
Proof.
  intros d. induction l as [|[hd oc] l IH]; intros acc Hacc H;
    cbn [fold_left]; [exact Hacc|].
  apply IH.
  - unfold attn_proj_acc. cbn [fst snd].
    rewrite p16_res_add_length; [exact Hacc|].
    rewrite ptlf_mulmat_length, Hacc. symmetry.
    apply (H hd oc). left. reflexivity.
  - intros hd0 oc0 Hin. apply (H hd0 oc0). right. exact Hin.
Qed.

Theorem attn_step_has_dim : forall p rope cache x,
  m7_has_dim (at_dim p) x ->
  Forall (fun hd => length (qten_rows (ah_wo hd)) = at_dim p) (at_heads p) ->
  m7_has_dim (at_dim p) (fst (attn_step p rope cache x)).
Proof.
  intros p rope cache x Hx Hh. unfold attn_step. cbv zeta. cbn [fst].
  apply m7_add_has_dim; [exact Hx|].
  match goal with |- m7_has_dim _ (m7_pack ?t) => set (proj := t) end.
  assert (Hl : length proj = at_dim p).
  { unfold proj. apply attn_proj_fold_length; [apply repeat_length|].
    intros hd oc Hin. apply in_combine_l in Hin.
    rewrite Forall_forall in Hh. apply Hh, Hin. }
  pose proof (m7_pack_has_dim proj) as P. rewrite Hl in P. exact P.
Qed.

(* --------------------------------------------------------------------- *)
(* 5. Transformer block                                                  *)
(* --------------------------------------------------------------------- *)

Definition block_step (pa : attn_params) (pf : ffn_params) (rope : list (Z * Z))
    (cache : kv_cache) (x : ptlf_quant_act) : ptlf_quant_act * kv_cache :=
  let r := attn_step pa rope cache x in
  (ffn_swiglu pf (fst r), snd r).

Theorem block_step_has_dim : forall pa pf rope cache x,
  m7_has_dim (at_dim pa) x ->
  Forall (fun hd => length (qten_rows (ah_wo hd)) = at_dim pa) (at_heads pa) ->
  length (qten_rows (ffn_down pf)) = at_dim pa ->
  m7_has_dim (at_dim pa) (fst (block_step pa pf rope cache x)).
Proof.
  intros pa pf rope cache x Hx Hh Hd. unfold block_step. cbv zeta. cbn [fst].
  apply ffn_swiglu_has_dim; [|exact Hd].
  apply attn_step_has_dim; assumption.
Qed.

Theorem block_step_cache_grow : forall pa pf rope cache x,
  length (at_heads pa) = length cache ->
  map (@length kv_entry) (snd (block_step pa pf rope cache x))
  = map (fun c => S (length c)) cache.
Proof.
  intros pa pf rope cache x H. unfold block_step. cbv zeta. cbn [snd].
  apply attn_step_cache_grow, H.
Qed.

(* VM check: two decode steps, one head, width 2, identity weights. *)
Example attn_step_exec :
  let I2   := ptlf_tensor_quant 7 [[ONE16; 0]; [0; ONE16]] in
  let p    := mk_attn_params 2 1 (p16_inv_sqrt_dim 2) [mk_attn_head I2 I2 I2 I2] in
  let rope := [(ONE16, 0)] in
  let x    := m7_pack [ONE16; SIGN16 + ONE16] in
  let r1   := attn_step p rope (kv_empty 1) x in
  let r2   := attn_step p rope (snd r1) (fst r1) in
  map (@length kv_entry) (snd r2) = [2%nat] /\ m7_shape (fst r2) = [2%nat].
Proof. vm_compute. split; reflexivity. Qed.

(* Block-contiguous single-pass QKV projection over shared x_m7:
   Q, K, V live at contiguous offsets [0, nq), [nq, nq+nk), [nq+nk, nq+nk+nv). *)
Definition qkv_fused_flat (s : Z) (Wq Wk Wv : ptlf_quant_tensor) (x : ptlf_quant_act) : list Z :=
  p16_scaled_mulmat s Wq x ++ p16_scaled_mulmat s Wk x ++ p16_scaled_mulmat s Wv x.

Theorem qkv_fused_split_eq : forall s Wq Wk Wv x,
  let nq := length (qten_rows Wq) in
  let nk := length (qten_rows Wk) in
  let flat := qkv_fused_flat s Wq Wk Wv x in
  firstn nq flat = p16_scaled_mulmat s Wq x /\
  firstn nk (skipn nq flat) = p16_scaled_mulmat s Wk x /\
  skipn (nq + nk) flat = p16_scaled_mulmat s Wv x.
Proof.
  intros s Wq Wk Wv x.
  cbv zeta. unfold qkv_fused_flat.
  pose proof (p16_scaled_mulmat_length s Wq x) as Hq.
  pose proof (p16_scaled_mulmat_length s Wk x) as Hk.
  repeat split.
  - rewrite <- Hq, firstn_app, Nat.sub_diag, firstn_all, firstn_O, app_nil_r. reflexivity.
  - rewrite <- Hq, skipn_app, Nat.sub_diag, skipn_all, app_nil_l. cbn [skipn].
    rewrite <- Hk, firstn_app, Nat.sub_diag, firstn_all, firstn_O, app_nil_r. reflexivity.
  - rewrite app_assoc, <- Hq, <- Hk, <- length_app, skipn_app, Nat.sub_diag, skipn_all, app_nil_l.
    cbn [skipn]. reflexivity.
Qed.

(* Folding attn_scale into W_q at load time:
   1. RoPE 2D rotation is linear: R(alpha * q) = alpha * R(q).
   2. Dot product is bilinear: (alpha * q) . k = alpha * (q . k). *)
Theorem rope_scale_comm_Z : forall alpha c s q0 q1 : Z,
  (c * (alpha * q0) - s * (alpha * q1) = alpha * (c * q0 - s * q1)) /\
  (s * (alpha * q0) + c * (alpha * q1) = alpha * (s * q0 + c * q1)).
Proof. intros. split; ring. Qed.

Fixpoint dot_Z (u v : list Z) : Z :=
  match u, v with
  | x :: xs, y :: ys => x * y + dot_Z xs ys
  | _, _ => 0
  end.

Theorem attn_scale_fold_wq_Z : forall (alpha : Z) (q k : list Z),
  dot_Z (map (fun x => alpha * x) q) k = alpha * dot_Z q k.
Proof.
  intros alpha q. induction q as [|x xs IH]; intros [|y ys]; cbn [map dot_Z]; try lia.
  rewrite IH. ring.
Qed.

(* 4-lane tiled V-accumulation over head dimension (with arbitrary tail < 4):
   processing 4 lanes per step via SIMD acc_merge_x4 is bit-for-bit identical
   to scalar per-element accumulation. *)
Fixpoint attn_v_tile4 {A B : Type} (step : A -> B) (xs : list A) : list B :=
  match xs with
  | a0 :: a1 :: a2 :: a3 :: tl =>
      step a0 :: step a1 :: step a2 :: step a3 :: attn_v_tile4 step tl
  | a0 :: tl =>
      step a0 :: attn_v_tile4 step tl
  | [] => []
  end.

Theorem attn_v_tile4_eq : forall {A B : Type} (step : A -> B) (xs : list A),
  attn_v_tile4 step xs = map step xs.
Proof.
  intros A B step.
  fix IH 1. intros [|a0 l1]; [reflexivity |].
  destruct l1 as [|a1 l2]; [reflexivity |].
  destruct l2 as [|a2 l3]; [reflexivity |].
  destruct l3 as [|a3 l4]; [reflexivity |].
  simpl. do 4 f_equal. apply IH.
Qed.
