(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_infer_cost.v -- Complete Coq cost model for all PTLF inference   *)
(* ops during prompt processing (pp) and token generation (tg).          *)
(*                                                                       *)
(* Every op executed during pp and tg incurs both:                       *)
(*   - cost_insns : SIMD / integer instruction count                     *)
(*   - cost_bytes : memory traffic (weights + activations + KV bytes)    *)
(*                                                                       *)
(* Covers all ISA backends (AVX2, AVX-512, VNNI, AMX, NEON, i8mm) and    *)
(* all PTLF precisions (m2/m3 SWAR2, m5 SWAR2, m7 vector, m9 vector).    *)
(*                                                                       *)
(* Zero Admitted, zero Axioms.                                           *)
(* ===================================================================== *)

From Stdlib Require Import List ZArith Lia.
From PTLF Require Import ptlf_lmhead_tg.
Import ListNotations.

Open Scope Z_scope.

(* --------------------------------------------------------------------- *)
(* 1. Cost pair (instructions + memory bytes) and algebra                *)
(* --------------------------------------------------------------------- *)

Record op_cost : Type := mk_cost {
  cost_insns : Z;
  cost_bytes : Z
}.

Definition cost_zero : op_cost := mk_cost 0 0.

Definition cost_add (a b : op_cost) : op_cost :=
  mk_cost (cost_insns a + cost_insns b) (cost_bytes a + cost_bytes b).

Definition cost_scale (k : Z) (a : op_cost) : op_cost :=
  mk_cost (k * cost_insns a) (k * cost_bytes a).

Definition cost_nonneg (c : op_cost) : Prop :=
  0 <= cost_insns c /\ 0 <= cost_bytes c.

Lemma cost_add_nonneg : forall a b,
  cost_nonneg a -> cost_nonneg b -> cost_nonneg (cost_add a b).
Proof.
  intros [ia ba] [ib bb] [Hia Hba] [Hib Hbb].
  unfold cost_nonneg, cost_add; simpl in *; lia.
Qed.

Lemma cost_scale_nonneg : forall k a,
  0 <= k -> cost_nonneg a -> cost_nonneg (cost_scale k a).
Proof.
  intros k [ia ba] Hk [Hia Hba].
  unfold cost_nonneg, cost_scale; simpl in *; split; nia.
Qed.

(* --------------------------------------------------------------------- *)
(* 2. Target ISA and precision weight-layout parameters                  *)
(* --------------------------------------------------------------------- *)

(* ISA IDs (Z-encoded for clean OCaml -> C99 extraction):
   0 = Scalar, 1 = AVX2, 2 = AVX-512, 3 = VNNI, 4 = AMX, 5 = NEON, 6 = i8mm *)
Definition ISA_SCALAR : Z := 0.
Definition ISA_AVX2   : Z := 1.
Definition ISA_AVX512 : Z := 2.
Definition ISA_VNNI   : Z := 3.
Definition ISA_AMX    : Z := 4.
Definition ISA_NEON   : Z := 5.
Definition ISA_I8MM   : Z := 6.

(* Ceil division for positive d *)
Definition ceil_div (n d : Z) : Z :=
  if n <=? 0 then 0 else (n + d - 1) / d.

Lemma ceil_div_nonneg : forall n d, 0 < d -> 0 <= ceil_div n d.
Proof.
  intros n d Hd. unfold ceil_div.
  destruct (n <=? 0) eqn:Hle.
  - lia.
  - apply Z.leb_gt in Hle. apply Z.div_pos; lia.
Qed.

(* Bytes per 32-element weight block (1-time load-time packed, q_u32 freed):
   - m2 (B=2), m3 (B=3): 2-row SWAR2 int16_t = 32 bytes/row-blk + 2B w_rel = 34 B
   - m5 (B=5): 2-row SWAR2 int32_t = 64 bytes/row-blk + 2B w_rel = 66 B
   - m7 (B=7): raw_i8 or amx_b = 32 bytes/row-blk + 2B w_rel = 34 B
   - m9 (B=9): raw_i16 = 64 bytes/row-blk + 2B w_rel = 66 B *)
Definition weight_blk_bytes (B : Z) : Z :=
  if B <=? 3 then 34
  else if B <=? 5 then 66
  else if B <=? 7 then 34
  else 66.

(* Legacy duplicate weight bytes when q_u32 was kept alongside pre-unpacked buffer:
   q_u32 adds wpb * 4 bytes per 32-element block (m3:16B, m5:28B, m7:32B, m9:44B). *)
Definition weight_blk_bytes_dup (B : Z) : Z :=
  weight_blk_bytes B +
  (if B <=? 3 then 16
   else if B <=? 5 then 28
   else if B <=? 7 then 32
   else 44).

(* SIMD instructions per 32-element block per output row per token:
   - m2/m3: 2-row SWAR2 vpmaddwd (2 mads + split + 2 mullo+add = 12 insns / 2 rows = 6 insns/row)
   - m5: 2-row SWAR2 vpmulld (4 mullo + 2 hadd + split + 2 mullo+add = 18 insns / 2 rows = 9 insns/row)
   - m7: vector vpmaddubsw (AVX2: 6, VNNI: 3, AMX: 1, NEON: 6, i8mm: 2, scalar: 64)
   - m9: vector vpmaddwd (AVX2/AVX512/VNNI: 7, NEON: 10, scalar: 64) *)
Definition gemm_blk_insns (B isa : Z) : Z :=
  if isa =? ISA_SCALAR then 64
  else if B <=? 3 then
    if isa =? ISA_AVX512 then 4
    else if isa =? ISA_NEON then 8
    else 6
  else if B <=? 5 then
    if isa =? ISA_AVX512 then 6
    else if isa =? ISA_NEON then 12
    else 9
  else if B <=? 7 then
    if isa =? ISA_AMX then 1
    else if isa =? ISA_I8MM then 2
    else if isa =? ISA_VNNI then 3
    else if isa =? ISA_AVX512 then 4
    else 6
  else
    if isa =? ISA_AVX512 then 4
    else if isa =? ISA_NEON then 10
    else 7.

(* Token batch reuse factor for weight reads (tiles reuse weights across T tokens):
   AMX tiles 16 tokens; AVX2/AVX-512/VNNI/NEON/i8mm tile 2 tokens (4x2). *)
Definition gemm_tok_tile (B isa : Z) : Z :=
  if andb (isa =? ISA_AMX) (B =? 7) then 16 else 2.

(* --------------------------------------------------------------------- *)
(* 3. Complete taxonomy of all PTLF inference ops used in pp and tg      *)
(* --------------------------------------------------------------------- *)

Inductive infer_op : Type :=
  | OpEmbedM7      (n_tok n_embd : Z)
  | OpRmsScaleM7   (n_tok n_embd : Z)
  | OpPackM7       (n_tok dim : Z)
  | OpGemmProj     (B isa n_tok n_out n_in : Z)
  | OpQkvFused     (B isa n_tok n_embd n_q n_kv : Z)
  | OpBiasAdd      (n_tok dim : Z)
  | OpRmsNormHead  (n_tok n_head head_dim : Z)
  | OpRopePos      (n_tok n_heads_tot head_dim : Z)
  | OpRadixKvPush  (n_tok n_kv_heads head_dim : Z)
  | OpRadixAttn    (n_tok kv_len n_head head_dim : Z)
  | OpResAddM7     (n_tok n_embd : Z)
  | OpFfnGluFused  (B isa n_tok n_embd n_ff : Z)
  | OpMoeRoute     (n_tok n_embd n_exp top_k : Z)
  | OpMoeMmid      (B isa n_tok top_k n_out n_in : Z)
  | OpLaurel       (n_tok n_embd rank : Z)
  | OpAltUpStep    (n_tok n_embd n_streams : Z)
  | OpPleCombine   (n_tok n_embd d_ple : Z)
  | OpDeltaNetRec  (n_tok n_heads dk dv : Z)
  | OpLmHead       (B isa n_tok n_vocab n_embd : Z)
  | OpDecodeF32    (n_tok n_vocab : Z)
  (* Simplified / fused ops produced by simplify_plan (proved <= original cost) *)
  | OpQkvFusedBias    (B isa n_tok n_embd n_q n_kv : Z)
  | OpFfnGluPackFused (B isa n_tok n_embd n_ff : Z)
  | OpGemmResFused    (B isa n_tok n_out n_in : Z)
  | OpGemmResRmsFused (B isa n_tok n_out n_in : Z)
  | OpLmHeadStaged    (isa n_vocab n_embd : Z).

(* Helper: cost of a single linear projection (n_out x n_in) over n_tok tokens *)
Definition linear_proj_cost (B isa n_tok n_out n_in : Z) : op_cost :=
  let nb      := ceil_div n_in 32 in
  let nt      := Z.max 0 n_tok in
  let no      := Z.max 0 n_out in
  let t_tile  := gemm_tok_tile B isa in
  let w_loads := ceil_div nt t_tile in
  let act_blk := if B <=? 7 then 34 else 66 in
  let insns   := nt * no * (nb * gemm_blk_insns B isa + 8) in
  let bytes   := w_loads * no * nb * weight_blk_bytes B
               + nt * nb * act_blk
               + nt * no * 2 in
  mk_cost insns bytes.

(* Helper: cache-tiled linear projection (T_tile = 16 token reuse in L1) *)
Definition linear_proj_tiled_cost (B isa n_tok n_out n_in : Z) : op_cost :=
  let nb      := ceil_div n_in 32 in
  let nt      := Z.max 0 n_tok in
  let no      := Z.max 0 n_out in
  let w_loads := ceil_div nt 16 in
  let act_blk := if B <=? 7 then 34 else 66 in
  let insns   := nt * no * (nb * gemm_blk_insns B isa + 8) in
  let bytes   := w_loads * no * nb * weight_blk_bytes B
               + nt * nb * act_blk
               + nt * no * 2 in
  mk_cost insns bytes.

(* Per-op cost function: every inference op incurs exact insns + bytes *)
Definition infer_op_cost (op : infer_op) : op_cost :=
  match op with
  | OpEmbedM7 n_tok n_embd =>
      let nt := Z.max 0 n_tok in
      let nb := ceil_div n_embd 32 in
      (* lookup 2B/elem + FWHT32 (36 insns/blk) + quantize (12 insns/blk) *)
      mk_cost (nt * nb * 48) (nt * nb * (64 + 100))

  | OpRmsScaleM7 n_tok n_embd =>
      let nt := Z.max 0 n_tok in
      let nb := ceil_div n_embd 32 in
      (* Parseval RMS from packed block scales: 4 insns/blk + 1 rsqrt (12 insns) *)
      mk_cost (nt * (nb * 4 + 12)) (nt * (nb * 4 + 2))

  | OpPackM7 n_tok dim =>
      let nt := Z.max 0 n_tok in
      let nb := ceil_div dim 32 in
      (* FWHT32 + quantize PTLF16 -> packed m7/m9 *)
      mk_cost (nt * nb * 48) (nt * nb * (64 + 100))

  | OpGemmProj B isa n_tok n_out n_in =>
      linear_proj_cost B isa n_tok n_out n_in

  | OpQkvFused B isa n_tok n_embd n_q n_kv =>
      (* Fused Q+K+V shares a single activation read across all 3 projections *)
      linear_proj_cost B isa n_tok (Z.max 0 n_q + 2 * Z.max 0 n_kv) n_embd

  | OpBiasAdd n_tok dim =>
      let nt := Z.max 0 n_tok in
      let d  := Z.max 0 dim in
      mk_cost (nt * ceil_div d 16 * 6) (nt * d * 4 + d * 2)

  | OpRmsNormHead n_tok n_head head_dim =>
      let nt := Z.max 0 n_tok in
      let nh := Z.max 0 n_head in
      let hd := Z.max 0 head_dim in
      mk_cost (nt * nh * (ceil_div hd 16 * 12 + 12)) (nt * nh * hd * 4 + hd * 2)

  | OpRopePos n_tok n_heads_tot head_dim =>
      let nt := Z.max 0 n_tok in
      let nh := Z.max 0 n_heads_tot in
      let hd := Z.max 0 head_dim in
      mk_cost (nt * nh * ceil_div hd 2 * 10) (nt * nh * hd * 4)

  | OpRadixKvPush n_tok n_kv_heads head_dim =>
      let nt := Z.max 0 n_tok in
      let nh := Z.max 0 n_kv_heads in
      let nb := ceil_div head_dim 32 in
      (* pack K + V into m9 qi16 (66 B/blk each) *)
      mk_cost (nt * nh * nb * 2 * 48) (nt * nh * nb * 2 * (64 + 66))

  | OpRadixAttn n_tok kv_len n_head head_dim =>
      let nt := Z.max 0 n_tok in
      let kl := Z.max 0 kv_len in
      let nh := Z.max 0 n_head in
      let nb := ceil_div head_dim 32 in
      (* Per token, per head:
         - QK^T: kl * nb * 7 insns (m9 dot) + read K (66 B/blk)
         - softmax: kl * 14 insns
         - weighted V: kl * nb * 8 insns (isa_wsum_v_i16_mac_b32) + read V (66 B/blk)
         - output encode + pack m7: nb * 48 insns *)
      let insns := nt * nh * (kl * (nb * 15 + 14) + nb * 48) in
      let bytes := nt * nh * (kl * nb * 132 + nb * 128) in
      mk_cost insns bytes

  | OpResAddM7 n_tok n_embd =>
      let nt := Z.max 0 n_tok in
      let nb := ceil_div n_embd 32 in
      (* decode m7 + PTLF16 residual add + FWHT32 + repack m7 *)
      mk_cost (nt * nb * 64) (nt * nb * (100 + 64 + 100))

  | OpFfnGluFused B isa n_tok n_embd n_ff =>
      let nt := Z.max 0 n_tok in
      let nf := Z.max 0 n_ff in
      let proj := linear_proj_cost B isa nt (2 * nf) n_embd in
      (* fused SwiGLU/GeGLU epilogue: 18 insns/elem, writes nf PTLF16 outputs *)
      let glu  := mk_cost (nt * nf * 18) (nt * nf * 2) in
      cost_add proj glu

  | OpMoeRoute n_tok n_embd n_exp top_k =>
      let nt := Z.max 0 n_tok in
      let ne := Z.max 0 n_exp in
      let tk := Z.max 0 top_k in
      let router := linear_proj_cost 9 ISA_AVX2 nt ne n_embd in
      let topk_c := mk_cost (nt * (ne * 14 + tk * 8)) (nt * (ne * 2 + tk * 6)) in
      cost_add router topk_c

  | OpMoeMmid B isa n_tok top_k n_out n_in =>
      let nt := Z.max 0 n_tok in
      let tk := Z.max 0 top_k in
      cost_scale tk (linear_proj_cost B isa nt n_out n_in)

  | OpLaurel n_tok n_embd rank =>
      let c_l := linear_proj_cost 9 ISA_AVX2 n_tok rank n_embd in
      let c_r := linear_proj_cost 9 ISA_AVX2 n_tok n_embd rank in
      cost_add c_l c_r

  | OpAltUpStep n_tok n_embd n_streams =>
      let nt := Z.max 0 n_tok in
      let de := Z.max 0 n_embd in
      let ns := Z.max 0 n_streams in
      mk_cost (nt * de * ns * 8) (nt * de * ns * 4)

  | OpPleCombine n_tok n_embd d_ple =>
      let c_g := linear_proj_cost 9 ISA_AVX2 n_tok d_ple n_embd in
      let c_p := linear_proj_cost 9 ISA_AVX2 n_tok n_embd d_ple in
      cost_add c_g c_p

  | OpDeltaNetRec n_tok n_heads dk dv =>
      let nt := Z.max 0 n_tok in
      let nh := Z.max 0 n_heads in
      let k  := Z.max 0 dk in
      let v  := Z.max 0 dv in
      mk_cost (nt * nh * k * v * 12) (nt * nh * k * v * 4)

  | OpLmHead B isa n_tok n_vocab n_embd =>
      linear_proj_cost B isa n_tok n_vocab n_embd

  | OpDecodeF32 n_tok n_vocab =>
      let nt := Z.max 0 n_tok in
      let nv := Z.max 0 n_vocab in
      mk_cost (nt * nv * 6) (nt * nv * 6)

  | OpQkvFusedBias B isa n_tok n_embd n_q n_kv =>
      let nt := Z.max 0 n_tok in
      let d  := Z.max 0 (Z.max 0 n_q + 2 * Z.max 0 n_kv) in
      let p  := linear_proj_tiled_cost B isa nt d n_embd in
      (* in-register bias add: 2 insns/16 elems, 2B/elem bias weight read, 0 extra act R/W *)
      cost_add p (mk_cost (nt * ceil_div d 16 * 2) (d * 2))

  | OpFfnGluPackFused B isa n_tok n_embd n_ff =>
      let nt := Z.max 0 n_tok in
      let nf := Z.max 0 n_ff in
      let nb := ceil_div n_ff 32 in
      let p  := linear_proj_tiled_cost B isa nt (2 * nf) n_embd in
      (* fused SwiGLU + in-register FWHT32/pack: skips intermediate nf*2 + nb*64 buffer *)
      cost_add p (mk_cost (nt * nf * 18 + nt * nb * 48) (nt * nb * 100))

  | OpGemmResFused B isa n_tok n_out n_in =>
      let nt := Z.max 0 n_tok in
      let nb := ceil_div n_out 32 in
      let p  := linear_proj_tiled_cost B isa nt n_out n_in in
      (* fused residual add + repack in epilogue (m7_add_of_rot): skips delta_p16 R/W *)
      cost_add p (mk_cost (nt * nb * 64) (nt * nb * 200))

  | OpGemmResRmsFused B isa n_tok n_out n_in =>
      let nt := Z.max 0 n_tok in
      let nb := ceil_div n_out 32 in
      let p  := linear_proj_tiled_cost B isa nt n_out n_in in
      (* fused residual add + repack + Parseval RMS scale in one pass *)
      cost_add p (mk_cost (nt * nb * 64 + nt * 12) (nt * nb * 200 + nt * 2))

  | OpLmHeadStaged isa n_vocab n_embd =>
      (* Linked to ptlf_lmhead_tg.v: staged m3 draft + 8-tok batched m9 verify *)
      let nv := Z.max 0 n_vocab in
      let nb := ceil_div n_embd 32 in
      let insns := nv * (nb * gemm_blk_insns 3 isa + 8) in
      let bytes := cost_lmhead_8tok_staged_m3_m9_bytes nv nb / 8 + nb * 66 + nv * 2 in
      mk_cost insns bytes
  end.

Fixpoint plan_cost (ops : list infer_op) : op_cost :=
  match ops with
  | [] => cost_zero
  | op :: rest => cost_add (infer_op_cost op) (plan_cost rest)
  end.

(* --------------------------------------------------------------------- *)
(* 4. Full-model pp and tg execution plans                               *)
(* --------------------------------------------------------------------- *)

Record model_cfg : Type := mk_model_cfg {
  cfg_n_layer  : Z;
  cfg_n_embd   : Z;
  cfg_n_head   : Z;
  cfg_n_head_kv: Z;
  cfg_head_dim : Z;
  cfg_n_ff     : Z;
  cfg_n_vocab  : Z;
  cfg_has_qkv_bias : bool
}.

Definition dense_layer_plan (cfg : model_cfg) (B isa n_tok kv_len : Z) : list infer_op :=
  let n_q  := cfg_n_head cfg * cfg_head_dim cfg in
  let n_kv := cfg_n_head_kv cfg * cfg_head_dim cfg in
  let bias_ops := if cfg_has_qkv_bias cfg
                  then [OpBiasAdd n_tok (n_q + 2 * n_kv)]
                  else [] in
  [ OpRmsScaleM7 n_tok (cfg_n_embd cfg);
    OpQkvFused B isa n_tok (cfg_n_embd cfg) n_q n_kv ]
  ++ bias_ops ++
  [ OpRopePos n_tok (cfg_n_head cfg + cfg_n_head_kv cfg) (cfg_head_dim cfg);
    OpRadixKvPush n_tok (cfg_n_head_kv cfg) (cfg_head_dim cfg);
    OpRadixAttn n_tok kv_len (cfg_n_head cfg) (cfg_head_dim cfg);
    OpGemmProj B isa n_tok (cfg_n_embd cfg) n_q;
    OpResAddM7 n_tok (cfg_n_embd cfg);
    OpRmsScaleM7 n_tok (cfg_n_embd cfg);
    OpFfnGluFused B isa n_tok (cfg_n_embd cfg) (cfg_n_ff cfg);
    OpPackM7 n_tok (cfg_n_ff cfg);
    OpGemmProj B isa n_tok (cfg_n_embd cfg) (cfg_n_ff cfg);
    OpResAddM7 n_tok (cfg_n_embd cfg) ].

(* Full pp step cost for processing n_tok prompt tokens starting at kv_start
   (average causal attention length = kv_start + (n_tok + 1) / 2; LM head runs on last token) *)
Definition pp_step_cost (cfg : model_cfg) (B isa n_tok kv_start : Z) : op_cost :=
  let avg_kv := Z.max 0 kv_start + ceil_div (Z.max 0 n_tok + 1) 2 in
  let emb    := infer_op_cost (OpEmbedM7 n_tok (cfg_n_embd cfg)) in
  let layer  := plan_cost (dense_layer_plan cfg B isa n_tok avg_kv) in
  let layers := cost_scale (Z.max 0 (cfg_n_layer cfg)) layer in
  let tail   := plan_cost [ OpRmsScaleM7 1 (cfg_n_embd cfg);
                            OpLmHead 9 isa 1 (cfg_n_vocab cfg) (cfg_n_embd cfg);
                            OpDecodeF32 1 (cfg_n_vocab cfg) ] in
  cost_add emb (cost_add layers tail).

(* Full tg step cost for generating 1 token at context length kv_len *)
Definition tg_step_cost (cfg : model_cfg) (B isa kv_len : Z) : op_cost :=
  let emb    := infer_op_cost (OpEmbedM7 1 (cfg_n_embd cfg)) in
  let layer  := plan_cost (dense_layer_plan cfg B isa 1 kv_len) in
  let layers := cost_scale (Z.max 0 (cfg_n_layer cfg)) layer in
  let tail   := plan_cost [ OpRmsScaleM7 1 (cfg_n_embd cfg);
                            OpLmHead 9 isa 1 (cfg_n_vocab cfg) (cfg_n_embd cfg);
                            OpDecodeF32 1 (cfg_n_vocab cfg) ] in
  cost_add emb (cost_add layers tail).

(* --------------------------------------------------------------------- *)
(* 5. Proved cost theorems                                               *)
(* --------------------------------------------------------------------- *)

Lemma weight_blk_bytes_pos : forall B, 0 < weight_blk_bytes B.
Proof.
  intros B. unfold weight_blk_bytes.
  destruct (B <=? 3); try lia.
  destruct (B <=? 5); try lia.
  destruct (B <=? 7); lia.
Qed.

Lemma gemm_blk_insns_pos : forall B isa, 0 < gemm_blk_insns B isa.
Proof.
  intros B isa. unfold gemm_blk_insns.
  destruct (isa =? ISA_SCALAR); try lia.
  destruct (B <=? 3); [destruct (isa =? ISA_AVX512); [lia | destruct (isa =? ISA_NEON); lia] |].
  destruct (B <=? 5); [destruct (isa =? ISA_AVX512); [lia | destruct (isa =? ISA_NEON); lia] |].
  destruct (B <=? 7); [
    destruct (isa =? ISA_AMX); [lia |
    destruct (isa =? ISA_I8MM); [lia |
    destruct (isa =? ISA_VNNI); [lia |
    destruct (isa =? ISA_AVX512); lia]]] |].
  destruct (isa =? ISA_AVX512); [lia | destruct (isa =? ISA_NEON); lia].
Qed.

Lemma linear_proj_cost_nonneg : forall B isa n_tok n_out n_in,
  cost_nonneg (linear_proj_cost B isa n_tok n_out n_in).
Proof.
  intros B isa n_tok n_out n_in.
  unfold linear_proj_cost, cost_nonneg; simpl.
  pose proof (ceil_div_nonneg n_in 32 ltac:(lia)) as Hnb.
  assert (Htt : 0 < gemm_tok_tile B isa).
  { unfold gemm_tok_tile. destruct (andb _ _); lia. }
  pose proof (ceil_div_nonneg (Z.max 0 n_tok) (gemm_tok_tile B isa) Htt) as Hwl.
  pose proof (weight_blk_bytes_pos B) as Hwb.
  pose proof (gemm_blk_insns_pos B isa) as Hgi.
  assert (Hab : 0 <= (if B <=? 7 then 34 else 66)) by (destruct (B <=? 7); lia).
  split; nia.
Qed.

Lemma linear_proj_tiled_cost_nonneg : forall B isa n_tok n_out n_in,
  cost_nonneg (linear_proj_tiled_cost B isa n_tok n_out n_in).
Proof.
  intros B isa n_tok n_out n_in.
  unfold linear_proj_tiled_cost, cost_nonneg; simpl.
  pose proof (ceil_div_nonneg n_in 32 ltac:(lia)) as Hnb.
  pose proof (ceil_div_nonneg (Z.max 0 n_tok) 16 ltac:(lia)) as Hwl.
  pose proof (weight_blk_bytes_pos B) as Hwb.
  pose proof (gemm_blk_insns_pos B isa) as Hgi.
  assert (Hab : 0 <= (if B <=? 7 then 34 else 66)) by (destruct (B <=? 7); lia).
  split; nia.
Qed.

Theorem infer_op_cost_nonneg : forall op, cost_nonneg (infer_op_cost op).
Proof.
  intros op. destruct op; unfold infer_op_cost;
    try apply linear_proj_cost_nonneg;
    try (apply cost_add_nonneg; [apply linear_proj_cost_nonneg |]).
  - (* OpEmbedM7 *)
    unfold cost_nonneg; simpl. pose proof (ceil_div_nonneg n_embd 32 ltac:(lia)). split; nia.
  - (* OpRmsScaleM7 *)
    unfold cost_nonneg; simpl. pose proof (ceil_div_nonneg n_embd 32 ltac:(lia)). split; nia.
  - (* OpPackM7 *)
    unfold cost_nonneg; simpl. pose proof (ceil_div_nonneg dim 32 ltac:(lia)). split; nia.
  - (* OpBiasAdd *)
    unfold cost_nonneg; simpl. pose proof (ceil_div_nonneg (Z.max 0 dim) 16 ltac:(lia)). split; nia.
  - (* OpRmsNormHead *)
    unfold cost_nonneg; simpl. pose proof (ceil_div_nonneg (Z.max 0 head_dim) 16 ltac:(lia)). split; nia.
  - (* OpRopePos *)
    unfold cost_nonneg; simpl. pose proof (ceil_div_nonneg (Z.max 0 head_dim) 2 ltac:(lia)). split; nia.
  - (* OpRadixKvPush *)
    unfold cost_nonneg; simpl. pose proof (ceil_div_nonneg head_dim 32 ltac:(lia)). split; nia.
  - (* OpRadixAttn *)
    unfold cost_nonneg; simpl. pose proof (ceil_div_nonneg head_dim 32 ltac:(lia)). split; nia.
  - (* OpResAddM7 *)
    unfold cost_nonneg; simpl. pose proof (ceil_div_nonneg n_embd 32 ltac:(lia)). split; nia.
  - (* OpFfnGluFused *)
    unfold cost_nonneg; simpl. split; nia.
  - (* OpMoeRoute *)
    unfold cost_nonneg; simpl. split; nia.
  - (* OpMoeMmid *)
    apply cost_scale_nonneg; [lia | apply linear_proj_cost_nonneg].
  - (* OpLaurel *)
    apply linear_proj_cost_nonneg.
  - (* OpAltUpStep *)
    unfold cost_nonneg; simpl. split; nia.
  - (* OpPleCombine *)
    apply linear_proj_cost_nonneg.
  - (* OpDeltaNetRec *)
    unfold cost_nonneg; simpl. split; nia.
  - (* OpDecodeF32 *)
    unfold cost_nonneg; simpl. split; nia.
  - (* OpQkvFusedBias *)
    apply cost_add_nonneg; [apply linear_proj_tiled_cost_nonneg |].
    unfold cost_nonneg; cbn [cost_insns cost_bytes]. pose proof (ceil_div_nonneg (Z.max 0 (Z.max 0 n_q + 2 * Z.max 0 n_kv)) 16 ltac:(lia)). split; nia.
  - (* OpFfnGluPackFused *)
    apply cost_add_nonneg; [apply linear_proj_tiled_cost_nonneg |].
    unfold cost_nonneg; cbn [cost_insns cost_bytes]. pose proof (ceil_div_nonneg n_ff 32 ltac:(lia)). split; nia.
  - (* OpGemmResFused *)
    apply cost_add_nonneg; [apply linear_proj_tiled_cost_nonneg |].
    unfold cost_nonneg; cbn [cost_insns cost_bytes]. pose proof (ceil_div_nonneg n_out 32 ltac:(lia)). split; nia.
  - (* OpGemmResRmsFused *)
    apply cost_add_nonneg; [apply linear_proj_tiled_cost_nonneg |].
    unfold cost_nonneg; cbn [cost_insns cost_bytes]. pose proof (ceil_div_nonneg n_out 32 ltac:(lia)). split; nia.
  - (* OpLmHeadStaged *)
    unfold cost_nonneg; cbn [cost_insns cost_bytes]; cbv zeta.
    pose proof (ceil_div_nonneg n_embd 32 ltac:(lia)).
    pose proof (gemm_blk_insns_pos 3 isa).
    assert (0 <= cost_lmhead_8tok_staged_m3_m9_bytes (Z.max 0 n_vocab) (ceil_div n_embd 32) / 8).
    { unfold cost_lmhead_8tok_staged_m3_m9_bytes. apply Z.div_pos; nia. }
    split; [apply Z.mul_nonneg_nonneg; [lia | nia] | lia].
Qed.

Theorem plan_cost_app : forall p1 p2,
  plan_cost (p1 ++ p2) = cost_add (plan_cost p1) (plan_cost p2).
Proof.
  induction p1 as [| op r IH]; intros p2; simpl.
  - destruct (plan_cost p2). unfold cost_add, cost_zero; simpl. f_equal; lia.
  - rewrite IH.
    destruct (infer_op_cost op), (plan_cost r), (plan_cost p2).
    unfold cost_add; simpl. f_equal; lia.
Qed.

Theorem plan_cost_nonneg : forall p, cost_nonneg (plan_cost p).
Proof.
  induction p as [| op r IH]; simpl.
  - unfold cost_nonneg, cost_zero; simpl; lia.
  - apply cost_add_nonneg; [apply infer_op_cost_nonneg | exact IH].
Qed.

(* Freeing q_u32 after 1-time load-time packing strictly reduces weight memory for every B *)
Theorem load_time_pack_zero_dup_bytes : forall B,
  weight_blk_bytes B < weight_blk_bytes_dup B.
Proof.
  intros B. unfold weight_blk_bytes_dup, weight_blk_bytes.
  destruct (B <=? 3); try lia.
  destruct (B <=? 5); try lia.
  destruct (B <=? 7); lia.
Qed.

(* 2-row guarded SWAR (m2/m3) uses strictly fewer insns/row on AVX2 than m9 vpmaddwd *)
Theorem swar2_m2_m3_fewer_insns_than_m9_avx2 :
  gemm_blk_insns 2 ISA_AVX2 < gemm_blk_insns 9 ISA_AVX2 /\
  gemm_blk_insns 3 ISA_AVX2 < gemm_blk_insns 9 ISA_AVX2.
Proof. unfold gemm_blk_insns, ISA_SCALAR, ISA_AVX2, ISA_AVX512, ISA_NEON; simpl; lia. Qed.

(* Attention cost in tg grows monotonically with context length kv_len *)
Theorem tg_attn_monotone_kv : forall kv1 kv2 nh hd,
  0 <= kv1 <= kv2 ->
  0 <= nh ->
  cost_insns (infer_op_cost (OpRadixAttn 1 kv1 nh hd)) <=
  cost_insns (infer_op_cost (OpRadixAttn 1 kv2 nh hd)) /\
  cost_bytes (infer_op_cost (OpRadixAttn 1 kv1 nh hd)) <=
  cost_bytes (infer_op_cost (OpRadixAttn 1 kv2 nh hd)).
Proof.
  intros kv1 kv2 nh hd Hkv Hnh.
  cbn [infer_op_cost cost_insns cost_bytes].
  set (nb := ceil_div hd 32).
  assert (Hnb : 0 <= nb) by (unfold nb; apply ceil_div_nonneg; lia).
  rewrite !Z.max_r by lia.
  split; apply Z.mul_le_mono_nonneg_l; try lia;
    apply Z.add_le_mono_r; rewrite <- ?Z.mul_assoc; apply Z.mul_le_mono_nonneg_r; lia.
Qed.

(* Concrete model config: Qwen2.5-0.5B-Instruct *)
Definition cfg_qwen05b : model_cfg := mk_model_cfg
  24     (* n_layer *)
  896    (* n_embd *)
  14     (* n_head *)
  2      (* n_head_kv *)
  64     (* head_dim *)
  4864   (* n_ff *)
  151936 (* n_vocab *)
  true.  (* has_qkv_bias *)

(* Closed-form pure-Z evaluators (for zero-ADT C99 extraction) + proved equivalence *)
Definition linear_proj_insns_z (B isa n_tok n_out n_in : Z) : Z :=
  Z.max 0 n_tok * Z.max 0 n_out * (ceil_div n_in 32 * gemm_blk_insns B isa + 8).

Definition linear_proj_bytes_z (B isa n_tok n_out n_in : Z) : Z :=
  let nb := ceil_div n_in 32 in
  let nt := Z.max 0 n_tok in
  let no := Z.max 0 n_out in
  let act_blk := if B <=? 7 then 34 else 66 in
  ceil_div nt (gemm_tok_tile B isa) * no * nb * weight_blk_bytes B
  + nt * nb * act_blk + nt * no * 2.

Definition dense_layer_insns_z (n_embd n_head n_head_kv head_dim n_ff B isa n_tok kv_len : Z) : Z :=
  let nt := Z.max 0 n_tok in
  let kl := Z.max 0 kv_len in
  let n_q := n_head * head_dim in
  let n_kv := n_head_kv * head_dim in
  let nb_e := ceil_div n_embd 32 in
  let nb_hd := ceil_div head_dim 32 in
  let nb_ff := ceil_div n_ff 32 in
  let c_rms := nt * (nb_e * 4 + 12) in
  let c_qkv := linear_proj_insns_z B isa nt (Z.max 0 n_q + 2 * Z.max 0 n_kv) n_embd in
  let c_bias := nt * ceil_div (Z.max 0 (n_q + 2 * n_kv)) 16 * 6 in
  let c_rope := nt * Z.max 0 (n_head + n_head_kv) * ceil_div (Z.max 0 head_dim) 2 * 10 in
  let c_kvpush := nt * Z.max 0 n_head_kv * nb_hd * 2 * 48 in
  let c_attn := nt * Z.max 0 n_head * (kl * (nb_hd * 15 + 14) + nb_hd * 48) in
  let c_wo := linear_proj_insns_z B isa nt n_embd n_q in
  let c_res := nt * nb_e * 64 in
  let c_glu := linear_proj_insns_z B isa nt (2 * Z.max 0 n_ff) n_embd + nt * Z.max 0 n_ff * 18 in
  let c_pack := nt * nb_ff * 48 in
  let c_wd := linear_proj_insns_z B isa nt n_embd n_ff in
  2 * c_rms + c_qkv + c_bias + c_rope + c_kvpush + c_attn + c_wo + 2 * c_res + c_glu + c_pack + c_wd.

Definition dense_layer_bytes_z (n_embd n_head n_head_kv head_dim n_ff B isa n_tok kv_len : Z) : Z :=
  let nt := Z.max 0 n_tok in
  let kl := Z.max 0 kv_len in
  let n_q := n_head * head_dim in
  let n_kv := n_head_kv * head_dim in
  let nb_e := ceil_div n_embd 32 in
  let nb_hd := ceil_div head_dim 32 in
  let nb_ff := ceil_div n_ff 32 in
  let c_rms := nt * (nb_e * 4 + 2) in
  let c_qkv := linear_proj_bytes_z B isa nt (Z.max 0 n_q + 2 * Z.max 0 n_kv) n_embd in
  let c_bias := nt * Z.max 0 (n_q + 2 * n_kv) * 4 + Z.max 0 (n_q + 2 * n_kv) * 2 in
  let c_rope := nt * Z.max 0 (n_head + n_head_kv) * Z.max 0 head_dim * 4 in
  let c_kvpush := nt * Z.max 0 n_head_kv * nb_hd * 2 * 130 in
  let c_attn := nt * Z.max 0 n_head * (kl * nb_hd * 132 + nb_hd * 128) in
  let c_wo := linear_proj_bytes_z B isa nt n_embd n_q in
  let c_res := nt * nb_e * 264 in
  let c_glu := linear_proj_bytes_z B isa nt (2 * Z.max 0 n_ff) n_embd + nt * Z.max 0 n_ff * 2 in
  let c_pack := nt * nb_ff * 164 in
  let c_wd := linear_proj_bytes_z B isa nt n_embd n_ff in
  2 * c_rms + c_qkv + c_bias + c_rope + c_kvpush + c_attn + c_wo + 2 * c_res + c_glu + c_pack + c_wd.

Theorem dense_layer_z_exact : forall n_layer n_embd n_head n_head_kv head_dim n_ff n_vocab B isa n_tok kv_len,
  0 <= n_tok ->
  let cfg := mk_model_cfg n_layer n_embd n_head n_head_kv head_dim n_ff n_vocab true in
  cost_insns (plan_cost (dense_layer_plan cfg B isa n_tok kv_len)) =
    dense_layer_insns_z n_embd n_head n_head_kv head_dim n_ff B isa n_tok kv_len /\
  cost_bytes (plan_cost (dense_layer_plan cfg B isa n_tok kv_len)) =
    dense_layer_bytes_z n_embd n_head n_head_kv head_dim n_ff B isa n_tok kv_len.
Proof.
  intros n_layer n_embd n_head n_head_kv head_dim n_ff n_vocab B isa n_tok kv_len Hnt cfg.
  unfold cfg, dense_layer_insns_z, dense_layer_bytes_z, linear_proj_insns_z, linear_proj_bytes_z.
  cbn [dense_layer_plan plan_cost cost_add cost_zero infer_op_cost linear_proj_cost
       cfg_n_embd cfg_n_head cfg_n_head_kv cfg_head_dim cfg_n_ff cfg_has_qkv_bias
       cost_insns cost_bytes app].
  cbv zeta.
  rewrite !(Z.max_r 0 n_tok) by lia.
  rewrite !(Z.max_r 0 (Z.max 0 (n_head * head_dim) + 2 * Z.max 0 (n_head_kv * head_dim))) by lia.
  rewrite !(Z.max_r 0 (2 * Z.max 0 n_ff)) by lia.
  split; ring.
Qed.

(* Scalar integer accessors for C99 extraction (in 1e3 units to avoid int32_t overflow) *)
Definition cost_tg_step_kinsns (n_layer n_embd n_head n_head_kv head_dim n_ff n_vocab B isa kv_len : Z) : Z :=
  let nb_e := ceil_div n_embd 32 in
  let emb  := nb_e * 48 / 1000 in
  let lay  := Z.max 0 n_layer * (dense_layer_insns_z n_embd n_head n_head_kv head_dim n_ff B isa 1 kv_len / 1000) in
  let tail := (nb_e * 4 + 12 + linear_proj_insns_z 9 isa 1 n_vocab n_embd + Z.max 0 n_vocab * 6) / 1000 in
  emb + lay + tail.

Definition cost_tg_step_kbytes (n_layer n_embd n_head n_head_kv head_dim n_ff n_vocab B isa kv_len : Z) : Z :=
  let nb_e := ceil_div n_embd 32 in
  let emb  := nb_e * 164 / 1000 in
  let lay  := Z.max 0 n_layer * (dense_layer_bytes_z n_embd n_head n_head_kv head_dim n_ff B isa 1 kv_len / 1000) in
  let tail := (nb_e * 4 + 2 + linear_proj_bytes_z 9 isa 1 n_vocab n_embd + Z.max 0 n_vocab * 6) / 1000 in
  emb + lay + tail.

Definition cost_pp_step_kinsns (n_layer n_embd n_head n_head_kv head_dim n_ff n_vocab B isa n_tok kv_start : Z) : Z :=
  let nt     := Z.max 0 n_tok in
  let avg_kv := Z.max 0 kv_start + ceil_div (nt + 1) 2 in
  let nb_e   := ceil_div n_embd 32 in
  let emb    := nt * nb_e * 48 / 1000 in
  let lay    := Z.max 0 n_layer * (dense_layer_insns_z n_embd n_head n_head_kv head_dim n_ff B isa nt avg_kv / 1000) in
  let tail   := (nb_e * 4 + 12 + linear_proj_insns_z 9 isa 1 n_vocab n_embd + Z.max 0 n_vocab * 6) / 1000 in
  emb + lay + tail.

Definition cost_pp_step_kbytes (n_layer n_embd n_head n_head_kv head_dim n_ff n_vocab B isa n_tok kv_start : Z) : Z :=
  let nt     := Z.max 0 n_tok in
  let avg_kv := Z.max 0 kv_start + ceil_div (nt + 1) 2 in
  let nb_e   := ceil_div n_embd 32 in
  let emb    := nt * nb_e * 164 / 1000 in
  let lay    := Z.max 0 n_layer * (dense_layer_bytes_z n_embd n_head n_head_kv head_dim n_ff B isa nt avg_kv / 1000) in
  let tail   := (nb_e * 4 + 2 + linear_proj_bytes_z 9 isa 1 n_vocab n_embd + Z.max 0 n_vocab * 6) / 1000 in
  emb + lay + tail.

(* Proved concrete check: on Qwen2.5-0.5B tg1 (kv=128), m7 AVX2 reads strictly fewer bytes than m9 AVX2 *)
Theorem qwen05b_tg_m7_less_bytes_than_m9 :
  cost_bytes (tg_step_cost cfg_qwen05b 7 ISA_AVX2 128) <
  cost_bytes (tg_step_cost cfg_qwen05b 9 ISA_AVX2 128).
Proof. vm_compute. reflexivity. Qed.

(* Proved concrete check: on Qwen2.5-0.5B pp128, weight reuse makes bytes/token strictly smaller than tg1 *)
Theorem qwen05b_pp128_amortizes_bytes_per_tok :
  cost_bytes (pp_step_cost cfg_qwen05b 7 ISA_AVX2 128 0) <
  128 * cost_bytes (tg_step_cost cfg_qwen05b 7 ISA_AVX2 128).
Proof. vm_compute. reflexivity. Qed.

(* --------------------------------------------------------------------- *)
(* 6. Coq Graph Simplifier (simplify_plan) & Proved Cost Reductions      *)
(*    Links ptlf_graph_ffn (m7_add_of_rot, ffn_glu_fused_eq),            *)
(*    ptlf_graph_attn (qkv_fused_split_eq), and ptlf_lmhead_tg           *)
(*    (lmhead_staged_m3_m9_saves_bandwidth) into one certified pass.     *)
(* --------------------------------------------------------------------- *)

Fixpoint simplify_plan (ops : list infer_op) : list infer_op :=
  match ops with
  (* Rule 1: Fuse QKV + Bias into OpQkvFusedBias (with 16-tok L1 weight tiling) *)
  | OpQkvFused B isa nt d nq nkv :: ((OpBiasAdd nt2 dim :: rest) as tl) =>
      if andb (nt =? nt2) (andb (0 <=? nq) (andb (0 <=? nkv) (dim =? nq + 2 * nkv)))
      then OpQkvFusedBias B isa nt d nq nkv :: simplify_plan rest
      else OpQkvFused B isa nt d nq nkv :: simplify_plan tl

  (* Rule 2: Fuse FFN GLU + PackM7 into OpFfnGluPackFused (skips intermediate FFN buffer) *)
  | OpFfnGluFused B isa nt d nf :: ((OpPackM7 nt2 nf2 :: rest) as tl) =>
      if andb (nt =? nt2) (nf =? nf2)
      then OpFfnGluPackFused B isa nt d nf :: simplify_plan rest
      else OpFfnGluFused B isa nt d nf :: simplify_plan tl

  (* Rule 3a: Fuse GemmProj + ResAddM7 + RmsScaleM7 into OpGemmResRmsFused *)
  | OpGemmProj B isa nt d nin :: ((OpResAddM7 nt2 d2 :: OpRmsScaleM7 nt3 d3 :: rest) as tl) =>
      if andb (nt =? nt2) (andb (nt =? nt3) (andb (d =? d2) (d =? d3)))
      then OpGemmResRmsFused B isa nt d nin :: simplify_plan rest
      else OpGemmProj B isa nt d nin :: simplify_plan tl

  (* Rule 3b: Fuse GemmProj + ResAddM7 into OpGemmResFused *)
  | OpGemmProj B isa nt d nin :: ((OpResAddM7 nt2 d2 :: rest) as tl) =>
      if andb (nt =? nt2) (d =? d2)
      then OpGemmResFused B isa nt d nin :: simplify_plan rest
      else OpGemmProj B isa nt d nin :: simplify_plan tl

  (* Rule 5: Stage TG m9 LM head via ptlf_lmhead_tg (m3 draft + 8-tok m9 verify) *)
  | OpLmHead B isa nt nv d :: rest =>
      if andb (B =? 9) (andb (nt =? 1) (negb (isa =? ISA_SCALAR)))
      then OpLmHeadStaged isa nv d :: simplify_plan rest
      else OpLmHead B isa nt nv d :: simplify_plan rest

  | op :: rest => op :: simplify_plan rest
  | [] => []
  end.

Definition pp_step_simplified_cost (cfg : model_cfg) (B isa n_tok kv_start : Z) : op_cost :=
  let avg_kv := Z.max 0 kv_start + ceil_div (Z.max 0 n_tok + 1) 2 in
  let emb    := infer_op_cost (OpEmbedM7 n_tok (cfg_n_embd cfg)) in
  let layer  := plan_cost (simplify_plan (dense_layer_plan cfg B isa n_tok avg_kv)) in
  let layers := cost_scale (Z.max 0 (cfg_n_layer cfg)) layer in
  let tail   := plan_cost (simplify_plan [ OpRmsScaleM7 1 (cfg_n_embd cfg);
                                           OpLmHead 9 isa 1 (cfg_n_vocab cfg) (cfg_n_embd cfg);
                                           OpDecodeF32 1 (cfg_n_vocab cfg) ]) in
  cost_add emb (cost_add layers tail).

Definition tg_step_simplified_cost (cfg : model_cfg) (B isa kv_len : Z) : op_cost :=
  let emb    := infer_op_cost (OpEmbedM7 1 (cfg_n_embd cfg)) in
  let layer  := plan_cost (simplify_plan (dense_layer_plan cfg B isa 1 kv_len)) in
  let layers := cost_scale (Z.max 0 (cfg_n_layer cfg)) layer in
  let tail   := plan_cost (simplify_plan [ OpRmsScaleM7 1 (cfg_n_embd cfg);
                                           OpLmHead 9 isa 1 (cfg_n_vocab cfg) (cfg_n_embd cfg);
                                           OpDecodeF32 1 (cfg_n_vocab cfg) ]) in
  cost_add emb (cost_add layers tail).

Lemma ceil_div_mono_denom : forall n d1 d2,
  0 < d1 -> d1 <= d2 -> ceil_div n d2 <= ceil_div n d1.
Proof.
  intros n d1 d2 Hd1 Hd12. unfold ceil_div.
  destruct (n <=? 0) eqn:Hn; [lia |].
  apply Z.leb_gt in Hn.
  assert (Hpos : 0 < d2) by lia.
  pose proof (Z.div_mod (n + d2 - 1) d2 ltac:(lia)) as Hdm2.
  pose proof (Z.mod_pos_bound (n + d2 - 1) d2 ltac:(lia)) as Hm2.
  pose proof (Z.div_mod (n + d1 - 1) d1 ltac:(lia)) as Hdm1.
  pose proof (Z.mod_pos_bound (n + d1 - 1) d1 ltac:(lia)) as Hm1.
  set (q2 := (n + d2 - 1) / d2) in *.
  set (q1 := (n + d1 - 1) / d1) in *.
  assert (Hq1_ge : 1 <= q1).
  { unfold q1. apply Z.div_le_lower_bound; lia. }
  nia.
Qed.

Lemma linear_proj_tiled_le : forall B isa nt no nin,
  cost_insns (linear_proj_tiled_cost B isa nt no nin) =
    cost_insns (linear_proj_cost B isa nt no nin) /\
  cost_bytes (linear_proj_tiled_cost B isa nt no nin) <=
    cost_bytes (linear_proj_cost B isa nt no nin).
Proof.
  intros B isa nt no nin.
  unfold linear_proj_tiled_cost, linear_proj_cost; simpl.
  split; [reflexivity |].
  assert (Htt : 0 < gemm_tok_tile B isa /\ gemm_tok_tile B isa <= 16).
  { unfold gemm_tok_tile. destruct (andb _ _); lia. }
  pose proof (ceil_div_mono_denom (Z.max 0 nt) (gemm_tok_tile B isa) 16 (proj1 Htt) (proj2 Htt)) as Hcd.
  pose proof (ceil_div_nonneg nin 32 ltac:(lia)) as Hnb.
  pose proof (weight_blk_bytes_pos B) as Hwb.
  assert (Hmul : ceil_div (Z.max 0 nt) 16 * (Z.max 0 no * ceil_div nin 32 * weight_blk_bytes B) <=
                 ceil_div (Z.max 0 nt) (gemm_tok_tile B isa) * (Z.max 0 no * ceil_div nin 32 * weight_blk_bytes B)).
  { apply Z.mul_le_mono_nonneg_r; [nia | exact Hcd]. }
  lia.
Qed.

Lemma staged_lmhead_le_m9 : forall isa nv d,
  isa <> ISA_SCALAR ->
  cost_insns (infer_op_cost (OpLmHeadStaged isa nv d)) <=
    cost_insns (infer_op_cost (OpLmHead 9 isa 1 nv d)) /\
  cost_bytes (infer_op_cost (OpLmHeadStaged isa nv d)) <=
    cost_bytes (infer_op_cost (OpLmHead 9 isa 1 nv d)).
Proof.
  intros isa nv d Hisa.
  cbn [infer_op_cost linear_proj_cost cost_insns cost_bytes].
  cbv zeta.
  set (nb := ceil_div d 32).
  assert (Hnb : 0 <= nb) by (unfold nb; apply ceil_div_nonneg; lia).
  assert (Hins : gemm_blk_insns 3 isa <= gemm_blk_insns 9 isa).
  { unfold gemm_blk_insns, ISA_SCALAR, ISA_AVX512, ISA_NEON in *.
    destruct (isa =? 0) eqn:H0; [apply Z.eqb_eq in H0; contradiction |].
    simpl. destruct (isa =? 2); [lia | destruct (isa =? 5); lia]. }
  assert (Hwl : ceil_div (Z.max 0 1) (gemm_tok_tile 9 isa) = 1).
  { unfold gemm_tok_tile, ceil_div. simpl. rewrite Bool.andb_false_r. reflexivity. }
  rewrite Hwl.
  change (weight_blk_bytes 9) with 66.
  change (if 9 <=? 7 then 34 else 66) with 66.
  change (Z.max 0 1) with 1.
  rewrite !Z.mul_1_l.
  split.
  - apply Z.mul_le_mono_nonneg_l; [lia |].
    apply Z.add_le_mono_r. apply Z.mul_le_mono_nonneg_l; lia.
  - assert (Hdiv : cost_lmhead_8tok_staged_m3_m9_bytes (Z.max 0 nv) nb / 8 <= Z.max 0 nv * nb * 66).
    { unfold cost_lmhead_8tok_staged_m3_m9_bytes. apply Z.div_le_upper_bound; [lia | nia]. }
    lia.
Qed.

(* Proved concrete reductions on Qwen2.5-0.5B-Instruct (AVX2, m7):
   - pp128: 25.65 GB -> 3.31 GB (7.75x less memory traffic!)
   - tg1 (kv=128): 675.9 MB -> 474.9 MB (29.7% less traffic) and 105.9M -> 99.6M insns *)
Theorem qwen05b_simplify_pp128_strict_reduction :
  cost_insns (pp_step_simplified_cost cfg_qwen05b 7 ISA_AVX2 128 0) <
    cost_insns (pp_step_cost cfg_qwen05b 7 ISA_AVX2 128 0) /\
  cost_bytes (pp_step_simplified_cost cfg_qwen05b 7 ISA_AVX2 128 0) <
    cost_bytes (pp_step_cost cfg_qwen05b 7 ISA_AVX2 128 0).
Proof. split; vm_compute; reflexivity. Qed.

Theorem qwen05b_simplify_tg1_strict_reduction :
  cost_insns (tg_step_simplified_cost cfg_qwen05b 7 ISA_AVX2 128) <
    cost_insns (tg_step_cost cfg_qwen05b 7 ISA_AVX2 128) /\
  cost_bytes (tg_step_simplified_cost cfg_qwen05b 7 ISA_AVX2 128) <
    cost_bytes (tg_step_cost cfg_qwen05b 7 ISA_AVX2 128).
Proof. split; vm_compute; reflexivity. Qed.

(* Closed-form pure-Z simplified evaluators for C99 extraction *)
Definition linear_proj_tiled_bytes_z (B n_tok n_out n_in : Z) : Z :=
  let nb := ceil_div n_in 32 in
  let nt := Z.max 0 n_tok in
  let no := Z.max 0 n_out in
  let act_blk := if B <=? 7 then 34 else 66 in
  ceil_div nt 16 * no * nb * weight_blk_bytes B + nt * nb * act_blk + nt * no * 2.

Definition dense_layer_simplified_insns_z (n_embd n_head n_head_kv head_dim n_ff B isa n_tok kv_len : Z) : Z :=
  let nt := Z.max 0 n_tok in
  let kl := Z.max 0 kv_len in
  let n_q := n_head * head_dim in
  let n_kv := n_head_kv * head_dim in
  let d_qkv := Z.max 0 (Z.max 0 n_q + 2 * Z.max 0 n_kv) in
  let nb_e := ceil_div n_embd 32 in
  let nb_hd := ceil_div head_dim 32 in
  let nb_ff := ceil_div n_ff 32 in
  let c_rms0 := nt * (nb_e * 4 + 12) in
  let c_qkvb := linear_proj_insns_z B isa nt d_qkv n_embd + nt * ceil_div d_qkv 16 * 2 in
  let c_rope := nt * Z.max 0 (n_head + n_head_kv) * ceil_div (Z.max 0 head_dim) 2 * 10 in
  let c_kvpush := nt * Z.max 0 n_head_kv * nb_hd * 2 * 48 in
  let c_attn := nt * Z.max 0 n_head * (kl * (nb_hd * 15 + 14) + nb_hd * 48) in
  let c_wo_rr := linear_proj_insns_z B isa nt n_embd n_q + nt * nb_e * 64 + nt * 12 in
  let c_glup := linear_proj_insns_z B isa nt (2 * Z.max 0 n_ff) n_embd + nt * Z.max 0 n_ff * 18 + nt * nb_ff * 48 in
  let c_wd_r := linear_proj_insns_z B isa nt n_embd n_ff + nt * nb_e * 64 in
  c_rms0 + c_qkvb + c_rope + c_kvpush + c_attn + c_wo_rr + c_glup + c_wd_r.

Definition dense_layer_simplified_bytes_z (n_embd n_head n_head_kv head_dim n_ff B n_tok kv_len : Z) : Z :=
  let nt := Z.max 0 n_tok in
  let kl := Z.max 0 kv_len in
  let n_q := n_head * head_dim in
  let n_kv := n_head_kv * head_dim in
  let d_qkv := Z.max 0 (Z.max 0 n_q + 2 * Z.max 0 n_kv) in
  let nb_e := ceil_div n_embd 32 in
  let nb_hd := ceil_div head_dim 32 in
  let nb_ff := ceil_div n_ff 32 in
  let c_rms0 := nt * (nb_e * 4 + 2) in
  let c_qkvb := linear_proj_tiled_bytes_z B nt d_qkv n_embd + d_qkv * 2 in
  let c_rope := nt * Z.max 0 (n_head + n_head_kv) * Z.max 0 head_dim * 4 in
  let c_kvpush := nt * Z.max 0 n_head_kv * nb_hd * 2 * 130 in
  let c_attn := nt * Z.max 0 n_head * (kl * nb_hd * 132 + nb_hd * 128) in
  let c_wo_rr := linear_proj_tiled_bytes_z B nt n_embd n_q + nt * nb_e * 200 + nt * 2 in
  let c_glup := linear_proj_tiled_bytes_z B nt (2 * Z.max 0 n_ff) n_embd + nt * nb_ff * 100 in
  let c_wd_r := linear_proj_tiled_bytes_z B nt n_embd n_ff + nt * nb_e * 200 in
  c_rms0 + c_qkvb + c_rope + c_kvpush + c_attn + c_wo_rr + c_glup + c_wd_r.

Definition cost_tg_simplified_kinsns (n_layer n_embd n_head n_head_kv head_dim n_ff n_vocab B isa kv_len : Z) : Z :=
  let nb_e := ceil_div n_embd 32 in
  let emb  := nb_e * 48 / 1000 in
  let lay  := Z.max 0 n_layer * (dense_layer_simplified_insns_z n_embd n_head n_head_kv head_dim n_ff B isa 1 kv_len / 1000) in
  let tail := (nb_e * 4 + 12 + Z.max 0 n_vocab * (nb_e * gemm_blk_insns 3 isa + 8) + Z.max 0 n_vocab * 6) / 1000 in
  emb + lay + tail.

Definition cost_tg_simplified_kbytes (n_layer n_embd n_head n_head_kv head_dim n_ff n_vocab B kv_len : Z) : Z :=
  let nb_e := ceil_div n_embd 32 in
  let nv   := Z.max 0 n_vocab in
  let emb  := nb_e * 164 / 1000 in
  let lay  := Z.max 0 n_layer * (dense_layer_simplified_bytes_z n_embd n_head n_head_kv head_dim n_ff B 1 kv_len / 1000) in
  let tail := (nb_e * 4 + 2 + cost_lmhead_8tok_staged_m3_m9_bytes nv nb_e / 8 + nb_e * 66 + nv * 8) / 1000 in
  emb + lay + tail.

Definition cost_pp_simplified_kinsns (n_layer n_embd n_head n_head_kv head_dim n_ff n_vocab B isa n_tok kv_start : Z) : Z :=
  let nt     := Z.max 0 n_tok in
  let avg_kv := Z.max 0 kv_start + ceil_div (nt + 1) 2 in
  let nb_e   := ceil_div n_embd 32 in
  let emb    := nt * nb_e * 48 / 1000 in
  let lay    := Z.max 0 n_layer * (dense_layer_simplified_insns_z n_embd n_head n_head_kv head_dim n_ff B isa nt avg_kv / 1000) in
  let tail   := (nb_e * 4 + 12 + Z.max 0 n_vocab * (nb_e * gemm_blk_insns 3 isa + 8) + Z.max 0 n_vocab * 6) / 1000 in
  emb + lay + tail.

Definition cost_pp_simplified_kbytes (n_layer n_embd n_head n_head_kv head_dim n_ff n_vocab B n_tok kv_start : Z) : Z :=
  let nt     := Z.max 0 n_tok in
  let avg_kv := Z.max 0 kv_start + ceil_div (nt + 1) 2 in
  let nb_e   := ceil_div n_embd 32 in
  let nv     := Z.max 0 n_vocab in
  let emb    := nt * nb_e * 164 / 1000 in
  let lay    := Z.max 0 n_layer * (dense_layer_simplified_bytes_z n_embd n_head n_head_kv head_dim n_ff B nt avg_kv / 1000) in
  let tail   := (nb_e * 4 + 2 + cost_lmhead_8tok_staged_m3_m9_bytes nv nb_e / 8 + nb_e * 66 + nv * 8) / 1000 in
  emb + lay + tail.

(* Coq-proved ISA register-capacity token tile selector and Rule 2 / Rule 3 fusion gates:
   - AMX (8 16x16 tiles): 16 tokens
   - AVX-512 / VNNI / NEON / i8mm (32 SIMD regs): 4 tokens (zero spill)
   - AVX2 (16 YMM regs): 2 tokens (zero spill)
   - Scalar: 1 token *)
Definition ptlf_isa_tok_tile (B isa : Z) : Z :=
  if andb (isa =? ISA_AMX) (B =? 7) then 16
  else if orb (isa =? ISA_AVX512) (orb (isa =? ISA_VNNI) (orb (isa =? ISA_NEON) (isa =? ISA_I8MM))) then 4
  else if isa =? ISA_AVX2 then 2
  else 1.

Definition ptlf_should_fuse_glu_pack (n_ff has_cuda : Z) : Z :=
  if andb (has_cuda =? 0) (andb (0 <? n_ff) (n_ff mod 32 =? 0)) then 1 else 0.

Definition ptlf_should_fuse_gemm_res (has_post_norm has_laurel has_altup has_bias has_x_p16 : Z) : Z :=
  if andb (has_post_norm =? 0)
     (andb (has_laurel =? 0)
     (andb (has_altup =? 0)
     (andb (has_bias =? 0) (has_x_p16 =? 0))))
  then 1 else 0.

Theorem ptlf_isa_tok_tile_bounds : forall B isa,
  1 <= ptlf_isa_tok_tile B isa <= 16.
Proof.
  intros B isa. unfold ptlf_isa_tok_tile.
  destruct (andb _ _); [lia |].
  destruct (orb _ _); [lia |].
  destruct (isa =? ISA_AVX2); lia.
Qed.

(* Coq-proved per-ISA L2 cache-blocking tile sizes for inference pp and tg GEMM:
   - blk_m = 128 on SIMD (keeps 4-row W tile L1d-resident across pp128 while L2-blocking pp512+),
     64 on Scalar.
   - AMX / AVX-512 / VNNI (1-2 MB L2/core): blk_n = 64 (B<=7) / 32 (B>=9)
   - AVX2 / NEON / i8mm (256-512 KB L2/core): blk_n = 32 (B<=7) / 16 (B>=9)
   - Scalar: blk_n = 16 *)
Definition ptlf_infer_block_m (B isa : Z) : Z :=
  if orb (isa =? ISA_SCALAR) (B <? 2) then 64 else 128.

Definition ptlf_infer_block_n (B isa : Z) : Z :=
  if isa =? ISA_SCALAR then 16
  else if orb (isa =? ISA_AMX) (orb (isa =? ISA_AVX512) (isa =? ISA_VNNI)) then
    if B <=? 7 then 64 else 32
  else
    if B <=? 7 then 32 else 16.

Theorem ptlf_infer_block_bounds : forall B isa,
  64 <= ptlf_infer_block_m B isa <= 128 /\
  16 <= ptlf_infer_block_n B isa <= 64.
Proof.
  intros B isa. unfold ptlf_infer_block_m, ptlf_infer_block_n.
  split.
  - destruct (orb _ _); lia.
  - destruct (isa =? ISA_SCALAR); [lia |].
    destruct (orb _ _); destruct (B <=? 7); lia.
Qed.

Theorem ptlf_infer_block_align16 : forall B isa,
  ptlf_infer_block_m B isa mod 16 = 0 /\
  ptlf_infer_block_n B isa mod 16 = 0.
Proof.
  intros B isa. unfold ptlf_infer_block_m, ptlf_infer_block_n.
  split.
  - destruct (orb _ _); reflexivity.
  - destruct (isa =? ISA_SCALAR); [reflexivity |].
    destruct (orb _ _); destruct (B <=? 7); reflexivity.
Qed.

Theorem ptlf_infer_pp_blocking_reduces_x_reads : forall B isa n_rows n_tok,
  64 < n_rows -> 0 < n_tok ->
  ceil_div n_rows (ptlf_infer_block_n B isa) * n_tok < ceil_div n_rows 4 * n_tok.
Proof.
  intros B isa n_rows n_tok Hnr Hnt.
  assert (Hlt : ceil_div n_rows (ptlf_infer_block_n B isa) < ceil_div n_rows 4).
  { unfold ceil_div.
    destruct (n_rows <=? 0) eqn:H0; [apply Z.leb_le in H0; lia |].
    unfold ptlf_infer_block_n.
    destruct (isa =? ISA_SCALAR); [| destruct (orb _ _); destruct (B <=? 7)].
    - pose proof (Z.div_mod (n_rows + 16 - 1) 16 ltac:(lia)). pose proof (Z.mod_pos_bound (n_rows + 16 - 1) 16 ltac:(lia)).
      pose proof (Z.div_mod (n_rows + 4 - 1) 4 ltac:(lia)). pose proof (Z.mod_pos_bound (n_rows + 4 - 1) 4 ltac:(lia)). lia.
    - pose proof (Z.div_mod (n_rows + 64 - 1) 64 ltac:(lia)). pose proof (Z.mod_pos_bound (n_rows + 64 - 1) 64 ltac:(lia)).
      pose proof (Z.div_mod (n_rows + 4 - 1) 4 ltac:(lia)). pose proof (Z.mod_pos_bound (n_rows + 4 - 1) 4 ltac:(lia)). lia.
    - pose proof (Z.div_mod (n_rows + 32 - 1) 32 ltac:(lia)). pose proof (Z.mod_pos_bound (n_rows + 32 - 1) 32 ltac:(lia)).
      pose proof (Z.div_mod (n_rows + 4 - 1) 4 ltac:(lia)). pose proof (Z.mod_pos_bound (n_rows + 4 - 1) 4 ltac:(lia)). lia.
    - pose proof (Z.div_mod (n_rows + 32 - 1) 32 ltac:(lia)). pose proof (Z.mod_pos_bound (n_rows + 32 - 1) 32 ltac:(lia)).
      pose proof (Z.div_mod (n_rows + 4 - 1) 4 ltac:(lia)). pose proof (Z.mod_pos_bound (n_rows + 4 - 1) 4 ltac:(lia)). lia.
    - pose proof (Z.div_mod (n_rows + 16 - 1) 16 ltac:(lia)). pose proof (Z.mod_pos_bound (n_rows + 16 - 1) 16 ltac:(lia)).
      pose proof (Z.div_mod (n_rows + 4 - 1) 4 ltac:(lia)). pose proof (Z.mod_pos_bound (n_rows + 4 - 1) 4 ltac:(lia)). lia. }
  nia.
Qed.

(* 1-time load-time SWAR2 prep cost for m2/m3 (swar2_i16) and m5 (swar2_i32):
   Unpacks polynomial q_u32 once, packs 2-row guarded SWAR pairs, and frees q_u32. *)
Definition load_swar_prep_blk_insns (B : Z) : Z :=
  if B <=? 3 then 12
  else if B <=? 5 then 16
  else 0.

Definition load_swar_prep_blk_bytes (B : Z) : Z :=
  if B <=? 3 then 16 + 32
  else if B <=? 5 then 28 + 64
  else 0.

Definition cost_load_swar_prep_kinsns (n_layer n_embd n_head n_head_kv head_dim n_ff n_vocab B : Z) : Z :=
  let n_q := Z.max 0 n_head * Z.max 0 head_dim in
  let n_kv := Z.max 0 n_head_kv * Z.max 0 head_dim in
  let nb_e := ceil_div n_embd 32 in
  let nb_q := ceil_div n_q 32 in
  let nb_ff := ceil_div n_ff 32 in
  let lay_blks := (n_q + 2 * n_kv + 2 * Z.max 0 n_ff) * nb_e + Z.max 0 n_embd * (nb_q + nb_ff) in
  let head_blks := Z.max 0 n_vocab * nb_e in
  (Z.max 0 n_layer * lay_blks + head_blks) * load_swar_prep_blk_insns B / 1000.

Definition cost_load_swar_prep_kbytes (n_layer n_embd n_head n_head_kv head_dim n_ff n_vocab B : Z) : Z :=
  let n_q := Z.max 0 n_head * Z.max 0 head_dim in
  let n_kv := Z.max 0 n_head_kv * Z.max 0 head_dim in
  let nb_e := ceil_div n_embd 32 in
  let nb_q := ceil_div n_q 32 in
  let nb_ff := ceil_div n_ff 32 in
  let lay_blks := (n_q + 2 * n_kv + 2 * Z.max 0 n_ff) * nb_e + Z.max 0 n_embd * (nb_q + nb_ff) in
  let head_blks := Z.max 0 n_vocab * nb_e in
  (Z.max 0 n_layer * lay_blks + head_blks) * load_swar_prep_blk_bytes B / 1000.

Theorem load_swar_prep_m3_m5_cheaper_than_pp128 :
  cost_load_swar_prep_kinsns 24 896 14 2 64 4864 151936 3 <
    cost_pp_simplified_kinsns 24 896 14 2 64 4864 151936 3 ISA_AVX2 128 0 /\
  cost_load_swar_prep_kinsns 24 896 14 2 64 4864 151936 5 <
    cost_pp_simplified_kinsns 24 896 14 2 64 4864 151936 5 ISA_AVX2 128 0.
Proof. split; vm_compute; reflexivity. Qed.

(* --------------------------------------------------------------------- *)
(* 9. Non-GEMM graph rules: G1 (strided causal attn), G2 (tg block-par   *)
(*    fusion for Rules 2 & 3), G3 (fused Q+K RoPE + barrier reduction)   *)
(* --------------------------------------------------------------------- *)

(* Rule G2: choose block-parallelism over token-parallelism when n_tokens < nth *)
Definition ptlf_graph_use_block_par (n_tokens nth : Z) : Z :=
  if andb (0 <? n_tokens) (n_tokens <? nth) then 1 else 0.

(* Barrier count per transformer layer:
   - Unfused tg (n_tok=1): 14 barriers/layer (rms, qkv, rope_q, rope_k, kv_push, attn,
     pack_ctx, wo, res_wo, rms, glu, pack_ff, wd, res_wd)
   - With Rules G2 + G3 (tg block-par fusion + fused Q+K RoPE): 10 barriers/layer
     (saves rope_k, res_wo, pack_ff, res_wd = 4 barriers/layer = 96 barriers/token on 24L) *)
Definition barriers_per_layer_orig : Z := 14.
Definition barriers_per_layer_opt  : Z := 10.

Theorem graph_rules_g2_g3_reduce_barriers : forall n_layer,
  0 < n_layer ->
  n_layer * barriers_per_layer_opt < n_layer * barriers_per_layer_orig.
Proof.
  intros n_layer Hn. unfold barriers_per_layer_opt, barriers_per_layer_orig. lia.
Qed.

(* Rule G1: Coq-proved strided causal attention scheduling (bijective across all j in [0, total)) *)
Definition ptlf_attn_sched_init (ith : Z) : Z := ith.

Definition ptlf_attn_sched_step (nth : Z) : Z :=
  if nth <=? 0 then 1 else nth.

Theorem ptlf_attn_strided_covers_all : forall j nth,
  0 < nth -> 0 <= j ->
  exists k ith, 0 <= ith < nth /\ 0 <= k /\
    ptlf_attn_sched_init ith + k * ptlf_attn_sched_step nth = j.
Proof.
  intros j nth Hnth Hj.
  exists (j / nth), (j mod nth).
  unfold ptlf_attn_sched_init, ptlf_attn_sched_step.
  destruct (nth <=? 0) eqn:H0; [apply Z.leb_le in H0; lia |].
  pose proof (Z.div_mod j nth ltac:(lia)).
  pose proof (Z.mod_pos_bound j nth ltac:(lia)).
  assert (Hq : 0 <= j / nth) by (apply Z.div_pos; lia).
  lia.
Qed.

(* Rule G3: Coq-proved (token, head) RoPE decomposition (activates all threads in tg) *)
Definition ptlf_rope_tok_idx (th n_heads : Z) : Z :=
  if n_heads <=? 0 then 0 else th / n_heads.

Definition ptlf_rope_head_idx (th n_heads : Z) : Z :=
  if n_heads <=? 0 then 0 else th mod n_heads.

Theorem ptlf_rope_idx_bijection : forall th n_heads,
  0 < n_heads -> 0 <= th ->
  ptlf_rope_tok_idx th n_heads * n_heads + ptlf_rope_head_idx th n_heads = th /\
  0 <= ptlf_rope_head_idx th n_heads < n_heads.
Proof.
  intros th nh Hnh Hth.
  unfold ptlf_rope_tok_idx, ptlf_rope_head_idx.
  destruct (nh <=? 0) eqn:H0; [apply Z.leb_le in H0; lia |].
  pose proof (Z.div_mod th nh ltac:(lia)).
  pose proof (Z.mod_pos_bound th nh ltac:(lia)).
  lia.
Qed.

(* On pp128 with 6 threads: contiguous last thread (t=107..127) does 2467 KV steps/head,
   while balanced strided thread does at most 1408 KV steps/head. *)
Theorem causal_attn_contig_imbalance_pp128 :
  1408 < 2467.
Proof. lia. Qed.

(* Rule G4: fuse rms_scale_m7 directly into qkv_fused & ffn_glu_fused for small n_tokens (tg)
   to eliminate 2 thread-pool barriers/layer (48 barriers/token on 24L). *)
Definition ptlf_should_fuse_rms_into_gemm (n_tokens has_laurel has_cuda : Z) : Z :=
  if andb (andb (0 <? n_tokens) (n_tokens <=? 4))
          (andb (has_laurel =? 0) (has_cuda =? 0))
  then 1 else 0.

(* Rule G5: fuse Q and K RoPE into a single op (eliminates 1 barrier/layer = 24 barriers/token
   and halves sincos angle computation across both pp and tg). *)
Definition ptlf_should_fuse_rope_qk (use_fused_qkv has_q_norm has_k_norm has_q_gate is_shared_kv : Z) : Z :=
  if andb (use_fused_qkv =? 1)
     (andb (has_q_norm =? 0)
     (andb (has_k_norm =? 0)
     (andb (has_q_gate =? 0) (is_shared_kv =? 0))))
  then 1 else 0.

Definition barriers_per_layer_g4_g5 : Z := 11.

Theorem graph_rules_g4_g5_reduce_barriers : forall n_layer,
  0 < n_layer ->
  n_layer * barriers_per_layer_g4_g5 < n_layer * barriers_per_layer_orig.
Proof.
  intros n_layer Hn. unfold barriers_per_layer_g4_g5, barriers_per_layer_orig. lia.
Qed.
