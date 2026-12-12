(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_model_common.v -- Shared definitions for the per-model files.    *)
(*                                                                       *)
(* Covers:                                                               *)
(*   1. Model class config and the loader flags it gives                 *)
(*   2. GLU kinds and the selection order of the graph builder           *)
(*   3. m7 nodes: scale, sub, weighted sum                               *)
(*   4. Attention branch and GLU feed-forward branch (no residual)       *)
(*   5. Block stack, LM head                                             *)
(*   6. Sparse MoE feed-forward on route_ids                             *)
(*                                                                       *)
(* The graph nodes are those of ptlf_graph_ffn.v and ptlf_graph_attn.v.  *)
(* These definitions are not extracted to C.                             *)
(* ===================================================================== *)

From Stdlib Require Import List ZArith Bool Lia.
From PTLF Require Import ptlf_trib ptlf16 ptlf_hadamard ptlf_mformats ptlf_quant ptlf_ops
                         ptlf_graph_ffn ptlf_graph_attn ptlf_pure_log ptlf_oracle
                         ptlf_loader ptlf_moe ptlf_moe_proofs.
Import ListNotations.

Open Scope Z_scope.

(* --------------------------------------------------------------------- *)
(* 1. Model class config and loader flags                                *)
(* --------------------------------------------------------------------- *)

(* arch_id values of ptlf_arch_id in src/ptlf_load.cpp. *)
Definition ARCH_OTHER        : Z := 0.
Definition ARCH_GEMMA        : Z := 1.
Definition ARCH_GEMMA4       : Z := 2.
Definition ARCH_SMALLTHINKER : Z := 3.
Definition ARCH_QWEN3MOE     : Z := 4.
Definition ARCH_GEMMA1       : Z := 5.
Definition ARCH_GEMMA3N      : Z := 6.
Definition ARCH_GEMMA4_ASST  : Z := 7.
Definition ARCH_SPARK2_5     : Z := 8.
Definition ARCH_GROK         : Z := 9.
Definition ARCH_PLE_SWIGLU     : Z := 10.
Definition ARCH_GRANITE        : Z := 11.
Definition ARCH_LLAMA          : Z := 12.
Definition ARCH_QWEN           : Z := 13.
Definition ARCH_DEEPSEEK       : Z := 14.
Definition ARCH_MISTRAL        : Z := 15.
Definition ARCH_COHERE         : Z := 16.
Definition ARCH_PHI            : Z := 17.
Definition ARCH_GLM            : Z := 18.
Definition ARCH_NEMOTRON       : Z := 19.
Definition ARCH_MINICPM        : Z := 20.
Definition ARCH_MINIMAX        : Z := 21.
Definition ARCH_SWIGLU_CLAMPED : Z := 22.
Definition ARCH_FALCON         : Z := 23.
Definition ARCH_HUNYUAN        : Z := 24.
Definition ARCH_EXAONE         : Z := 25.
Definition ARCH_OLMO           : Z := 26.
Definition ARCH_LFM            : Z := 27.
Definition ARCH_BERT           : Z := 28.
Definition ARCH_T5             : Z := 29.
Definition ARCH_GPT            : Z := 30.
Definition ARCH_SSM_RWKV       : Z := 31.

Record model_cfg : Type := mk_model_cfg {
  mc_arch      : Z;
  mc_has_altup : bool;
  mc_has_ple   : bool
}.

Record model_flags : Type := mk_model_flags {
  mf_geglu           : bool;
  mf_reglu           : bool;
  mf_v_norm          : bool;
  mf_moe_pre_attn    : bool;
  mf_attn_scale_one  : bool;
  mf_embd_scale      : bool;
  mf_inv_logit_scale : bool;
  mf_swiglu_clamped  : bool
}.

Record model_opt_settings : Type := mk_model_opt_settings {
  mos_bpw             : Z;
  mos_diffusion_blk   : Z;
  mos_oracle_refresh  : Z;
  mos_oracle_kfrac_q8 : Z;
  mos_tg_staged       : bool
}.

(* Optimal runtime settings per model class (mirrors ptlf_model_opt_settings in src/ptlf_load.cpp). *)
Definition opt_settings_of (is_causal : bool) : model_opt_settings :=
  if is_causal
  then mk_model_opt_settings 7 8 oracle_default_refresh 16 false
  else mk_model_opt_settings 7 0 0 16 false.

Theorem opt_settings_causal_diffusion :
  mos_diffusion_blk (opt_settings_of true) = 8.
Proof. reflexivity. Qed.

(* The flag calls of ptlf_get_or_init_packed_model. *)
Definition model_flags_of (c : model_cfg) : model_flags :=
  let pa := orb (mc_has_ple c) (mc_has_altup c) in
  mk_model_flags
    (loader_use_geglu (mc_arch c) pa)
    (loader_use_reglu (mc_arch c))
    (loader_use_v_norm (mc_arch c))
    (loader_moe_pre_attn_router (mc_arch c))
    (loader_attn_scale_is_one (mc_arch c) (mc_has_altup c))
    (loader_embd_scale_enabled (mc_arch c) pa)
    (loader_inv_logit_scale (mc_arch c))
    (loader_use_swiglu_clamped (mc_arch c)).

Theorem loader_inv_logit_scale_iff : forall a,
  loader_inv_logit_scale a = true <-> a = ARCH_GRANITE.
Proof. intro a. unfold loader_inv_logit_scale, ARCH_GRANITE. apply Z.eqb_eq. Qed.

Theorem loader_swiglu_clamped_iff : forall a,
  loader_use_swiglu_clamped a = true <-> a = ARCH_SWIGLU_CLAMPED.
Proof. intro a. unfold loader_use_swiglu_clamped, ARCH_SWIGLU_CLAMPED. apply Z.eqb_eq. Qed.

Theorem loader_reglu_iff : forall a,
  loader_use_reglu a = true <-> a = ARCH_SMALLTHINKER.
Proof. intro a. unfold loader_use_reglu, ARCH_SMALLTHINKER. apply Z.eqb_eq. Qed.

Theorem loader_v_norm_iff : forall a,
  loader_use_v_norm a = true <-> a = ARCH_GEMMA4.
Proof. intro a. unfold loader_use_v_norm, ARCH_GEMMA4. apply Z.eqb_eq. Qed.

Theorem loader_moe_pre_attn_iff : forall a,
  loader_moe_pre_attn_router a = true <-> a = ARCH_SMALLTHINKER.
Proof. intro a. unfold loader_moe_pre_attn_router, ARCH_SMALLTHINKER. apply Z.eqb_eq. Qed.

(* GeGLU is on for ids 1, 2 and 5 to 9, and for a PLE or AltUp tensor
   on every id but 10. *)
Theorem loader_geglu_iff : forall a pa,
  loader_use_geglu a pa = true <->
  (a <> ARCH_PLE_SWIGLU /\
   (a = ARCH_GEMMA \/ a = ARCH_GEMMA4 \/ ARCH_GEMMA1 <= a <= ARCH_GROK \/ pa = true)).
Proof.
  intros a pa.
  unfold loader_use_geglu, ARCH_GEMMA, ARCH_GEMMA4, ARCH_GEMMA1, ARCH_GROK, ARCH_PLE_SWIGLU.
  rewrite andb_true_iff, negb_true_iff, !orb_true_iff, andb_true_iff.
  rewrite Z.eqb_neq, !Z.eqb_eq, !Z.leb_le. tauto.
Qed.

(* The embedding scale is on only where GeGLU is on. *)
Theorem loader_embd_scale_geglu : forall a pa,
  loader_embd_scale_enabled a pa = true -> loader_use_geglu a pa = true.
Proof. exact loader_embd_scale_implies_geglu. Qed.

(* Id 10 keeps SwiGLU and no embedding scale with a PLE tensor present. *)
Theorem ple_swiglu_flags : forall pa,
  loader_use_geglu ARCH_PLE_SWIGLU pa = false /\
  loader_embd_scale_enabled ARCH_PLE_SWIGLU pa = false.
Proof. intros []; split; reflexivity. Qed.

(* With no PLE and no AltUp, GeGLU and ReGLU are not both set. *)
Theorem geglu_reglu_exclusive : forall a,
  loader_use_geglu a false = true -> loader_use_reglu a = false.
Proof.
  intros a H. apply loader_geglu_iff in H.
  unfold loader_use_reglu, ARCH_GEMMA, ARCH_GEMMA4, ARCH_GEMMA1, ARCH_GROK in *.
  apply Z.eqb_neq. destruct H as [_ [H | [H | [H | H]]]]; [lia | lia | lia | discriminate].
Qed.

(* --------------------------------------------------------------------- *)
(* 2. GLU kinds                                                          *)
(* --------------------------------------------------------------------- *)

Inductive glu_kind : Type :=
  | GluSwi
  | GluGe
  | GluRe
  | GluSwiClamped (alpha limit : Z).

(* The extracted integer GLU of each kind. *)
Definition glu_fn (k : glu_kind) : Z -> Z -> Z :=
  match k with
  | GluSwi => p16_swiglu_z
  | GluGe  => p16_geglu_z
  | GluRe  => p16_reglu_z
  | GluSwiClamped alpha limit => fun g u => p16_swiglu_clamped_z g u alpha limit
  end.

(* Dense feed-forward: GeGLU if the flag is set, else SwiGLU. *)
Definition dense_glu_kind (fl : model_flags) : glu_kind :=
  if mf_geglu fl then GluGe else GluSwi.

(* Expert feed-forward: clamped SwiGLU, then ReGLU, then GeGLU, then SwiGLU. *)
Definition moe_glu_kind (clamp : option (Z * Z)) (fl : model_flags) : glu_kind :=
  match clamp with
  | Some (alpha, limit) => GluSwiClamped alpha limit
  | None => if mf_reglu fl then GluRe else if mf_geglu fl then GluGe else GluSwi
  end.

(* The gated feed-forward that a model source in src/models builds. *)
Inductive src_ffn : Type :=
  | SrcSwiGLU
  | SrcGeGLU
  | SrcReGLU
  | SrcSwiGLUClamped
  | SrcOther.

Definition glu_matches_src (k : glu_kind) (s : src_ffn) : bool :=
  match k, s with
  | GluSwi, SrcSwiGLU => true
  | GluGe, SrcGeGLU => true
  | GluRe, SrcReGLU => true
  | GluSwiClamped _ _, SrcSwiGLUClamped => true
  | _, _ => false
  end.

Definition glu_kind_ok (k : glu_kind) : Prop :=
  match k with
  | GluSwiClamped _ limit => code_neg limit = false
  | _ => True
  end.

Lemma p16_mul_z_zero_l : forall u, p16_mul_z 0 u = 0.
Proof. intro u. unfold p16_mul_z, code_r. reflexivity. Qed.

(* A zero gate gives the zero code for every kind. *)
Theorem glu_fn_zero_gate : forall k up,
  glu_kind_ok k -> glu_fn k 0 up = 0.
Proof.
  intros [| | | alpha limit] up Hok; cbn [glu_fn].
  - unfold p16_swiglu_z, p16_silu_z. rewrite (p16_mul_z_zero_l (p16_sig_z 0)).
    apply p16_mul_z_zero_l.
  - apply p16_geglu_z_zero_gate.
  - unfold p16_reglu_z. rewrite p16_relu_zero. apply p16_mul_z_zero_l.
  - apply p16_swiglu_clamped_z_zero_gate. exact Hok.
Qed.

(* --------------------------------------------------------------------- *)
(* 3. m7 nodes: scale, sub, weighted sum                                 *)
(* --------------------------------------------------------------------- *)

Lemma m7_has_dim_rot : forall d x,
  m7_has_dim d x ->
  map (@length Z) (p16_act_rot_coeffs x) = map (@length Z) (chunk32 (repeat 0 d)).
Proof. intros d x H. exact H. Qed.

Definition m7_scale (c : Z) (x : ptlf_quant_act) : ptlf_quant_act :=
  m7_of_rot (rot_scale c (p16_act_rot_coeffs x)).

Theorem m7_scale_has_dim : forall d c x,
  m7_has_dim d x -> m7_has_dim d (m7_scale c x).
Proof.
  intros d c x H. unfold m7_scale. apply m7_of_rot_has_dim.
  rewrite rot_scale_shape. apply m7_has_dim_rot, H.
Qed.

Definition m7_sub (x y : ptlf_quant_act) : ptlf_quant_act :=
  m7_of_rot (rot_zip p16_sub (p16_act_rot_coeffs x) (p16_act_rot_coeffs y)).

Theorem m7_sub_has_dim : forall d x y,
  m7_has_dim d x -> m7_has_dim d y -> m7_has_dim d (m7_sub x y).
Proof.
  intros d x y Hx Hy. unfold m7_sub. apply m7_of_rot_has_dim.
  apply m7_has_dim_rot in Hx. apply m7_has_dim_rot in Hy.
  rewrite rot_zip_shape; [exact Hx | rewrite Hx, Hy; reflexivity].
Qed.

(* RMS norm of a branch output, as one scale of the rotated blocks. *)
Definition m7_rms_norm (eps : Z) (x : ptlf_quant_act) : ptlf_quant_act :=
  m7_scale (m7_rms_scale eps x) x.

Theorem m7_rms_norm_has_dim : forall d eps x,
  m7_has_dim d x -> m7_has_dim d (m7_rms_norm eps x).
Proof. intros. apply m7_scale_has_dim. assumption. Qed.

Lemma rot_axpy_fold_shape : forall sh rest acc,
  map (@length Z) acc = sh ->
  (forall pv, In pv rest -> map (@length Z) (p16_act_rot_coeffs (snd pv)) = sh) ->
  map (@length Z) (fold_left rot_axpy rest acc) = sh.
Proof.
  intros sh. induction rest as [|pv rest IH]; intros acc Hacc H; cbn [fold_left]; [exact Hacc|].
  apply IH.
  - unfold rot_axpy. rewrite rot_zip_shape; [exact Hacc|].
    rewrite rot_scale_shape, Hacc. symmetry. apply H. left. reflexivity.
  - intros pv0 Hin. apply H. right. exact Hin.
Qed.

Theorem m7_wsum_has_dim : forall d ps vs,
  ps <> [] -> vs <> [] ->
  Forall (m7_has_dim d) vs ->
  m7_has_dim d (m7_wsum ps vs).
Proof.
  intros d [|p ps] [|v vs] Hp Hv Hall; try contradiction.
  unfold m7_wsum. cbn [combine fst snd].
  apply m7_of_rot_has_dim.
  inversion Hall as [|? ? Hv0 Hrest]; subst.
  apply rot_axpy_fold_shape.
  - rewrite rot_scale_shape. apply m7_has_dim_rot, Hv0.
  - intros [p0 v0] Hin. apply in_combine_r in Hin. cbn [snd].
    rewrite Forall_forall in Hrest. apply m7_has_dim_rot, Hrest, Hin.
Qed.

(* --------------------------------------------------------------------- *)
(* 4. Attention branch and GLU feed-forward branch                       *)
(* --------------------------------------------------------------------- *)

(* attn_step without the residual add. *)
Definition attn_branch (p : attn_params) (rope : list (Z * Z)) (cache : kv_cache)
    (x : ptlf_quant_act) : ptlf_quant_act * kv_cache :=
  let s    := m7_rms_scale (at_eps p) x in
  let outs := map (fun hc => attn_head_step (at_scale p) s rope x (fst hc) (snd hc))
                  (combine (at_heads p) cache) in
  let proj := fold_left attn_proj_acc (combine (at_heads p) outs)
                        (repeat 0 (at_dim p)) in
  (m7_pack proj, map snd outs).

Theorem attn_step_eq_branch : forall p rope cache x,
  attn_step p rope cache x
  = (m7_add x (fst (attn_branch p rope cache x)), snd (attn_branch p rope cache x)).
Proof. reflexivity. Qed.

Definition attn_ok (d : nat) (p : attn_params) : Prop :=
  at_dim p = d /\
  Forall (fun hd => length (qten_rows (ah_wo hd)) = d) (at_heads p).

Theorem attn_branch_has_dim : forall d p rope cache x,
  attn_ok d p -> m7_has_dim d (fst (attn_branch p rope cache x)).
Proof.
  intros d p rope cache x [Hd Hh]. unfold attn_branch. cbv zeta. cbn [fst].
  match goal with |- m7_has_dim _ (m7_pack ?t) => set (proj := t) end.
  assert (Hl : length proj = d).
  { unfold proj. apply attn_proj_fold_length; [rewrite repeat_length; exact Hd|].
    intros hd oc Hin. apply in_combine_l in Hin.
    rewrite Forall_forall in Hh. apply Hh, Hin. }
  pose proof (m7_pack_has_dim proj) as P. rewrite Hl in P. exact P.
Qed.

Theorem attn_branch_cache_grow : forall p rope cache x,
  length (at_heads p) = length cache ->
  map (@length kv_entry) (snd (attn_branch p rope cache x))
  = map (fun c => S (length c)) cache.
Proof. intros p rope cache x H. exact (attn_step_cache_grow p rope cache x H). Qed.

(* W_down (f (W_gate h) (W_up h)), h = rmsnorm(x), with no residual add. *)
Definition ffn_glu_branch (f : Z -> Z -> Z) (p : ffn_params) (x : ptlf_quant_act)
    : ptlf_quant_act :=
  let s := m7_rms_scale (ffn_eps p) x in
  let g := p16_scaled_mulmat s (ffn_gate p) x in
  let u := p16_scaled_mulmat s (ffn_up p) x in
  m7_mulmat (ffn_down p) (m7_pack (p16_vzip f g u)).

Definition ffn_glu (f : Z -> Z -> Z) (p : ffn_params) (x : ptlf_quant_act)
    : ptlf_quant_act :=
  m7_add x (ffn_glu_branch f p x).

Theorem ffn_glu_swiglu : forall p x, ffn_glu p16_swiglu p x = ffn_swiglu p x.
Proof. reflexivity. Qed.

Definition ffn_ok (d : nat) (p : ffn_params) : Prop :=
  length (qten_rows (ffn_down p)) = d.

Theorem ffn_glu_branch_has_dim : forall d f p x,
  ffn_ok d p -> m7_has_dim d (ffn_glu_branch f p x).
Proof.
  intros d f p x Hd. unfold ffn_glu_branch. cbv zeta.
  unfold ffn_ok in Hd. rewrite <- Hd. apply m7_mulmat_has_dim.
Qed.

Theorem ffn_glu_has_dim : forall d f p x,
  m7_has_dim d x -> ffn_ok d p -> m7_has_dim d (ffn_glu f p x).
Proof.
  intros d f p x Hx Hd. unfold ffn_glu.
  apply m7_add_has_dim; [exact Hx | apply ffn_glu_branch_has_dim, Hd].
Qed.

(* --------------------------------------------------------------------- *)
(* 5. Block stack and LM head                                            *)
(* --------------------------------------------------------------------- *)

Definition block_fn : Type := kv_cache -> ptlf_quant_act -> ptlf_quant_act * kv_cache.

Definition block_keeps_dim (d : nat) (b : block_fn) : Prop :=
  forall c x, m7_has_dim d x -> m7_has_dim d (fst (b c x)).

(* One block per layer, one cache per layer. *)
Fixpoint stack (bs : list block_fn) (caches : list kv_cache) (x : ptlf_quant_act)
    : ptlf_quant_act * list kv_cache :=
  match bs, caches with
  | b :: bs', c :: cs' =>
      let r  := b c x in
      let r' := stack bs' cs' (fst r) in
      (fst r', snd r :: snd r')
  | _, _ => (x, [])
  end.

Theorem stack_has_dim : forall d bs caches x,
  Forall (block_keeps_dim d) bs ->
  m7_has_dim d x ->
  m7_has_dim d (fst (stack bs caches x)).
Proof.
  intros d bs. induction bs as [|b bs IH]; intros caches x Hall Hx; [exact Hx|].
  destruct caches as [|c cs]; [exact Hx|].
  cbn [stack]. cbv zeta. cbn [fst].
  inversion Hall as [|? ? Hb Hrest]; subst.
  apply IH; [exact Hrest | apply Hb, Hx].
Qed.

Theorem stack_cache_count : forall bs caches x,
  length bs = length caches ->
  length (snd (stack bs caches x)) = length caches.
Proof.
  induction bs as [|b bs IH]; intros [|c cs] x H; cbn [length] in H; try discriminate;
    [reflexivity|].
  cbn [stack]. cbv zeta. cbn [snd length]. f_equal. apply IH. lia.
Qed.

(* Pre-norm block: attention then GLU feed-forward, each with a residual add. *)
Definition block_prenorm (f : Z -> Z -> Z) (pa : attn_params) (pf : ffn_params)
    (rope : list (Z * Z)) : block_fn :=
  fun cache x =>
    let r := attn_step pa rope cache x in
    (ffn_glu f pf (fst r), snd r).

Theorem block_prenorm_swiglu : forall pa pf rope cache x,
  block_prenorm p16_swiglu pa pf rope cache x = block_step pa pf rope cache x.
Proof. reflexivity. Qed.

Theorem block_prenorm_keeps_dim : forall d f pa pf rope,
  attn_ok d pa -> ffn_ok d pf ->
  block_keeps_dim d (block_prenorm f pa pf rope).
Proof.
  intros d f pa pf rope Ha Hf c x Hx. unfold block_prenorm. cbv zeta. cbn [fst].
  apply ffn_glu_has_dim; [|exact Hf].
  rewrite attn_step_eq_branch. cbn [fst].
  apply m7_add_has_dim; [exact Hx | apply attn_branch_has_dim, Ha].
Qed.

Theorem block_prenorm_cache_grow : forall f pa pf rope cache x,
  length (at_heads pa) = length cache ->
  map (@length kv_entry) (snd (block_prenorm f pa pf rope cache x))
  = map (fun c => S (length c)) cache.
Proof.
  intros f pa pf rope cache x H. unfold block_prenorm. cbv zeta. cbn [snd].
  apply attn_step_cache_grow, H.
Qed.

(* Final RMS norm and output projection, as PTLF16 logit codes. *)
Definition lm_head (eps : Z) (W : ptlf_quant_tensor) (x : ptlf_quant_act) : list Z :=
  p16_scaled_mulmat (m7_rms_scale eps x) W x.

Theorem lm_head_length : forall eps W x,
  length (lm_head eps W x) = length (qten_rows W).
Proof. intros. apply p16_scaled_mulmat_length. Qed.

(* --------------------------------------------------------------------- *)
(* 6. Sparse MoE feed-forward                                            *)
(* --------------------------------------------------------------------- *)

Record moe_params : Type := mk_moe_params {
  moe_eps    : Z;
  moe_router : ptlf_quant_tensor;
  moe_E      : nat;
  moe_used   : nat;
  moe_expert : nat -> ffn_params;
  moe_norm_w : bool
}.

Definition moe_logits (p : moe_params) (xr : ptlf_quant_act) : list Z :=
  p16_scaled_mulmat (m7_rms_scale (moe_eps p) xr) (moe_router p) xr.

(* Top-k expert ids of the router logits (route_ids of ptlf_moe_proofs.v). *)
Definition moe_ids (p : moe_params) (xr : ptlf_quant_act) : list nat :=
  route_ids (fun e => nth e (moe_logits p xr) 0) (moe_E p) (moe_used p).

(* Softmax over the selected logits, then the optional sum normalization. *)
Definition moe_weights (p : moe_params) (xr : ptlf_quant_act) : list Z :=
  let lg := moe_logits p xr in
  let w  := p16_softmax (map (fun e => nth e lg 0) (moe_ids p xr)) in
  if moe_norm_w p
  then map (fun c => ptlf_moe_norm_weight_elem c (p16_sum w)) w
  else w.

(* Weighted sum of the selected expert branches.  xr is the router input. *)
Definition moe_branch (f : Z -> Z -> Z) (p : moe_params)
    (xr x : ptlf_quant_act) : ptlf_quant_act :=
  m7_wsum (moe_weights p xr)
          (map (fun e => ffn_glu_branch f (moe_expert p e) x) (moe_ids p xr)).

Definition moe_ok (d : nat) (p : moe_params) : Prop :=
  (0 < moe_used p <= moe_E p)%nat /\
  forall e, (e < moe_E p)%nat -> ffn_ok d (moe_expert p e).

Theorem moe_ids_length : forall p xr, length (moe_ids p xr) = moe_used p.
Proof. intros. apply route_ids_length. Qed.

(* Each selected id is an expert of the layer. *)
Theorem moe_ids_in_range : forall p xr e,
  (moe_used p <= moe_E p)%nat -> In e (moe_ids p xr) -> (e < moe_E p)%nat.
Proof.
  intros p xr e Hle Hin.
  destruct (In_nth _ _ 0%nat Hin) as [k [Hk Hnth]].
  rewrite moe_ids_length in Hk. rewrite <- Hnth.
  apply route_ids_in_range; assumption.
Qed.

Theorem moe_ids_nodup : forall p xr,
  (moe_used p <= moe_E p)%nat -> NoDup (moe_ids p xr).
Proof. intros p xr H. apply route_ids_nodup, H. Qed.

Theorem moe_weights_length : forall p xr,
  length (moe_weights p xr) = moe_used p.
Proof.
  intros p xr. unfold moe_weights. cbv zeta.
  destruct (moe_norm_w p); rewrite ?length_map, p16_softmax_length, length_map;
    apply moe_ids_length.
Qed.

Theorem moe_branch_has_dim : forall d f p xr x,
  moe_ok d p -> m7_has_dim d (moe_branch f p xr x).
Proof.
  intros d f p xr x [[Hpos Hle] Hex]. unfold moe_branch.
  apply m7_wsum_has_dim.
  - intro H0. apply (f_equal (@length Z)) in H0.
    rewrite moe_weights_length in H0. cbn [length] in H0. lia.
  - intro H0. apply (f_equal (@length ptlf_quant_act)) in H0.
    rewrite length_map, moe_ids_length in H0. cbn [length] in H0. lia.
  - apply Forall_forall. intros v Hin. apply in_map_iff in Hin.
    destruct Hin as [e [<- Hin]].
    apply ffn_glu_branch_has_dim, Hex, (moe_ids_in_range p xr e Hle Hin).
Qed.
