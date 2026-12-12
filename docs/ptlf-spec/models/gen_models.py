#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF.
"""Write one Rocq file per model source in src/models.

Input: model_tokens.tsv (label, tab, comma-separated source stems).
Output: <stem>.v in this directory, hyphens as underscores.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(HERE, "..", "..", "..", "src", "models"))

# ptlf_arch_id in src/ptlf_load.cpp
ARCH = {
    "gemma2": ("ARCH_GEMMA", 1),
    "gemma3": ("ARCH_GEMMA", 1),
    "gemma4": ("ARCH_GEMMA4", 2),
    "smallthinker": ("ARCH_SMALLTHINKER", 3),
    "qwen3moe": ("ARCH_QWEN3MOE", 4),
    "gemma": ("ARCH_GEMMA1", 5),
    "gemma-embedding": ("ARCH_GEMMA1", 5),
    "gemma3n": ("ARCH_GEMMA3N", 6),
    "gemma-embedding2": ("ARCH_GEMMA3N", 6),
    "gemma4-assistant": ("ARCH_GEMMA4_ASST", 7),
    "spark2-5": ("ARCH_SPARK2_5", 8),
    "grok": ("ARCH_GROK", 9),
    "deepseek41": ("ARCH_PLE_SWIGLU", 10),
    "hy-v4-flash": ("ARCH_PLE_SWIGLU", 10),
    "qwen4exp": ("ARCH_PLE_SWIGLU", 10),
    "granite": ("ARCH_GRANITE", 11),
    "granite-moe": ("ARCH_GRANITE", 11),
    "granite-hybrid": ("ARCH_GRANITE", 11),
    "granite-swa": ("ARCH_GRANITE", 11),
    "granite-switch": ("ARCH_GRANITE", 11),
}

# qwen35.cpp:21 and qwen3next.cpp:21 set is_recr from a full-attention interval
INTERVAL_SCHEDULE = {"qwen35", "qwen3next"}

# Non-causal / encoder-only models (mirrors ptlf_arch_is_non_causal in src/ptlf_load.cpp)
NON_CAUSAL = {
    "bert", "jina-bert-v2", "jina-bert-v3", "nomic-bert", "nomic-bert-moe",
    "neo-bert", "modern-bert", "eurobert", "gemma-embedding", "gemma-embedding2",
    "llama-embed", "pangu-embed", "t5encoder", "clip",
}

# labels of source features that have no node in the spec graph
NO_NODE = {
    "ffn_seq": "feed-forward with no gate (LLM_FFN_SEQ)",
    "ffn_relu_sqr": "squared ReLU activation",
    "ffn_other": "an activation other than SiLU, GELU, ReLU",
    "norm_layer": "LayerNorm in the graph",
    "norm_group": "GroupNorm",
    "attn_gate": "attention output gate",
    "qk_norm": "query and key norm",
    "pos_embd": "learned position embeddings",
    "attn_cross": "cross attention",
    "attn_no_cache": "attention with no KV cache",
    "conv": "convolution",
    "time_mix": "RWKV time mix",
    "ssm": "state-space or delta-net mixer",
    "laurel": "Laurel branch",
    "out_scale": "layer output scale",
    "gate_inp_b": "router bias",
    "exps_b": "expert biases",
}


def load_tokens():
    feats = {}
    with open(os.path.join(HERE, "model_tokens.tsv")) as f:
        for line in f:
            label, _, stems = line.rstrip("\n").partition("\t")
            for stem in filter(None, stems.split(",")):
                feats.setdefault(stem, set()).add(label)
    return feats


def b(v):
    return "true" if v else "false"


def flags_of(arch_id, altup, ple):
    """Mirror of model_flags_of; Rocq checks each value by reflexivity."""
    pa = altup or ple
    ple_ok = arch_id != 10
    geglu = ple_ok and (arch_id in (1, 2, 5, 6, 7, 8, 9) or pa)
    return {
        "geglu": geglu,
        "reglu": arch_id == 3,
        "v_norm": arch_id == 2,
        "pre_attn": arch_id == 3,
        "scale_one": arch_id in (2, 6, 7, 9) or altup,
        "embd": ple_ok and (arch_id in (1, 2, 5, 6) or pa),
        "inv_logit": arch_id == 11,
    }


def src_ffn(F):
    acts = [a for a in ("ffn_silu", "ffn_gelu", "ffn_relu", "ffn_swiglu_oai") if a in F]
    if len(acts) != 1 or "ffn_other" in F or "ffn_relu_sqr" in F or "ffn_seq" in F:
        return "SrcOther"
    return {
        "ffn_silu": "SrcSwiGLU",
        "ffn_gelu": "SrcGeGLU",
        "ffn_relu": "SrcReGLU",
        "ffn_swiglu_oai": "SrcSwiGLUClamped",
    }[acts[0]]


def classes_of(stem, F):
    """Spec classes that the model source instantiates, and a reason if none."""
    if stem.endswith("-base"):
        return [], "helper source with no model graph"
    if "time_mix" in F:
        return [], "RWKV layers have no node in this spec"
    if "attn" not in F:
        return [], "the source builds no attention graph of its own"
    if "attn_no_cache" in F and "attn_kv" not in F:
        return [], "the source builds attention with no KV cache"
    out = []
    if "ffn_par" in F:
        post = "attn_post_norm" in F and "ffn_post_norm" in F
        out.append("sandwich" if post else "dense")
    if "moe" in F:
        out.append("moe")
    if not out:
        return [], "the source builds no gated feed-forward"
    if "is_recr" in F or "ssm" in F:
        out.append("hybrid")
    return out, ""


def glu_name(fl, moe, clamp):
    if moe:
        if clamp:
            return "GluSwiClamped alpha limit"
        if fl["reglu"]:
            return "GluRe"
    return "GluGe" if fl["geglu"] else "GluSwi"


def matches(kind, src):
    pairs = {("GluSwi", "SrcSwiGLU"), ("GluGe", "SrcGeGLU"), ("GluRe", "SrcReGLU"),
             ("GluSwiClamped alpha limit", "SrcSwiGLUClamped")}
    return (kind, src) in pairs


def header(stem, ident, F, classes, reason):
    toks = ", ".join(sorted(F)) if F else "none"
    missing = [NO_NODE[k] for k in sorted(NO_NODE) if k in F]
    lines = [
        "(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)",
        "(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)",
        "(* Written by gen_models.py from model_tokens.tsv.  Do not edit. *)",
        "(*",
        f"   {ident}.v -- src/models/{stem}.cpp",
        "",
        f"   Spec classes: {', '.join(classes) if classes else 'none'}.",
    ]
    if reason:
        lines.append(f"   No block definition: {reason}.")
    lines.append(f"   Source tokens: {toks}.")
    lines.append("   Source features with no node in the spec graph: "
                 + ("; ".join(missing) if missing else "none found") + ".")
    lines += [
        "   The token list comes from a text search of the source.  No theorem",
        "   links these definitions to the C graph builder.",
        "*)",
        "",
    ]
    return lines


def imports(classes, F):
    mods = ["ptlf16", "ptlf_quant", "ptlf_ops", "ptlf_graph_ffn", "ptlf_graph_attn",
            "ptlf_loader", "ptlf_model_common", "ptlf_model_dense"]
    if "sandwich" in classes or "softcap" in F:
        mods.append("ptlf_model_sandwich")
    if "moe" in classes:
        mods.append("ptlf_model_moe")
    if "hybrid" in classes:
        mods.append("ptlf_model_recurrent")
    if F & {"attn_sinks", "kv_share", "altup"}:
        mods += ["ptlf_altup_ple", "ptlf_model_features"]
    return [
        "From Stdlib Require Import List ZArith Bool Lia.",
        "From PTLF Require Import " + " ".join(mods) + ".",
        "Import ListNotations.",
        "",
        "Open Scope Z_scope.",
        "",
    ]


def cfg_part(n, arch_name, fl, altup, ple, src, is_causal):
    dense = "GluGe" if fl["geglu"] else "GluSwi"
    opt_diff = 8 if is_causal else 0
    opt_ref  = 1 if is_causal else 0
    return [
        f"Definition {n}_cfg : model_cfg := mk_model_cfg {arch_name} {b(altup)} {b(ple)}.",
        "",
        f"Theorem {n}_flags :",
        f"  model_flags_of {n}_cfg = mk_model_flags {b(fl['geglu'])} {b(fl['reglu'])} "
        f"{b(fl['v_norm'])} {b(fl['pre_attn'])} {b(fl['scale_one'])} {b(fl['embd'])} {b(fl['inv_logit'])}.",
        "Proof. reflexivity. Qed.",
        "",
        f"Definition {n}_opt : model_opt_settings := opt_settings_of {b(is_causal)}.",
        "",
        f"Theorem {n}_opt_eq :",
        f"  {n}_opt = mk_model_opt_settings 7 {opt_diff} {opt_ref} 16 false.",
        "Proof. reflexivity. Qed.",
        "",
        f"Definition {n}_glu : glu_kind := dense_glu_kind (model_flags_of {n}_cfg).",
        "",
        f"Theorem {n}_glu_eq : {n}_glu = {dense}.",
        "Proof. reflexivity. Qed.",
        "",
        "(* The gated feed-forward of the model source. *)",
        f"Definition {n}_src_ffn : src_ffn := {src}.",
        "",
    ]


def dense_part(n, fl, src):
    kind = glu_name(fl, False, False)
    return [
        "(* Whether the loader GLU kind is the kind of the model source. *)",
        f"Theorem {n}_glu_vs_source : glu_matches_src {n}_glu {n}_src_ffn = {b(matches(kind, src))}.",
        "Proof. reflexivity. Qed.",
        "",
        f"Theorem {n}_zero_gate : forall up, glu_fn {n}_glu 0 up = 0.",
        "Proof. intro up. apply glu_fn_zero_gate. exact I. Qed.",
        "",
        f"Definition {n}_step := dense_step {n}_glu.",
        "",
        f"Theorem {n}_stack_has_dim : forall d p rope caches x,",
        "  Forall (dense_layer_ok d) (dp_layers p) ->",
        "  m7_has_dim d x ->",
        f"  m7_has_dim d (fst (stack (map (dense_block {n}_glu rope) (dp_layers p)) caches x)).",
        "Proof. intros. apply dense_stack_has_dim; assumption. Qed.",
        "",
        f"Theorem {n}_logits_length : forall p rope caches x,",
        f"  length (fst ({n}_step p rope caches x)) = length (qten_rows (dp_head p)).",
        "Proof. intros. apply dense_step_logits_length. Qed.",
        "",
        f"Theorem {n}_cache_grow : forall rope l cache x,",
        "  length (at_heads (dl_attn l)) = length cache ->",
        f"  map (@length kv_entry) (snd (dense_block {n}_glu rope l cache x))",
        "  = map (fun c => S (length c)) cache.",
        "Proof. intros. apply dense_block_cache_grow. assumption. Qed.",
        "",
    ]


def sandwich_part(n, fl, src):
    kind = glu_name(fl, False, False)
    return [
        "(* Whether the loader GLU kind is the kind of the model source. *)",
        f"Theorem {n}_glu_vs_source : glu_matches_src {n}_glu {n}_src_ffn = {b(matches(kind, src))}.",
        "Proof. reflexivity. Qed.",
        "",
        f"Theorem {n}_zero_gate : forall up, glu_fn {n}_glu 0 up = 0.",
        "Proof. intro up. apply glu_fn_zero_gate. exact I. Qed.",
        "",
        "(* The loader sets the embedding scale from the flags. *)",
        f"Definition {n}_scale_embd : bool := mf_embd_scale (model_flags_of {n}_cfg).",
        "",
        f"Theorem {n}_scale_embd_eq : {n}_scale_embd = {b(fl['embd'])}.",
        "Proof. reflexivity. Qed.",
        "",
        f"Definition {n}_step := sandwich_step {n}_glu.",
        "",
        f"Theorem {n}_stack_has_dim : forall d p rope caches x,",
        "  Forall (sandwich_layer_ok d) (gp_layers p) ->",
        "  m7_has_dim d x ->",
        f"  m7_has_dim d (fst (stack (map (sandwich_glu_block {n}_glu rope) (gp_layers p)) caches",
        "                           (sandwich_embed p x))).",
        "Proof. intros. apply sandwich_stack_has_dim; assumption. Qed.",
        "",
        f"Theorem {n}_logits_length : forall p rope caches x,",
        f"  length (fst ({n}_step p rope caches x)) = length (qten_rows (gp_head p)).",
        "Proof. intros. apply sandwich_step_logits_length. Qed.",
        "",
        f"Theorem {n}_cache_grow : forall rope l cache x,",
        "  length (at_heads (sl_attn l)) = length cache ->",
        f"  map (@length kv_entry) (snd (sandwich_glu_block {n}_glu rope l cache x))",
        "  = map (fun c => S (length c)) cache.",
        "Proof. intros. apply sandwich_block_cache_grow. assumption. Qed.",
        "",
    ]


def moe_part(n, fl, src, clamp, arch_name, router_bias):
    kind = glu_name(fl, True, clamp)
    args = " (alpha limit : Z)" if clamp else ""
    app = " alpha limit" if clamp else ""
    cl = "(Some (alpha, limit))" if clamp else "None"
    fa = "forall alpha limit, " if clamp else ""
    out = [
        "(* Expert GLU: clamped SwiGLU, then ReGLU, then GeGLU, then SwiGLU. *)",
        f"Definition {n}_moe_glu{args} : glu_kind :=",
        f"  moe_glu_kind {cl} (model_flags_of {n}_cfg).",
        "",
        f"Theorem {n}_moe_glu_eq : {fa}{n}_moe_glu{app} = {kind}.",
        "Proof. reflexivity. Qed.",
        "",
        f"Theorem {n}_moe_glu_vs_source : {fa}",
        f"  glu_matches_src ({n}_moe_glu{app}) {n}_src_ffn = {b(matches(kind, src))}.",
        "Proof. reflexivity. Qed.",
        "",
    ]
    if clamp:
        out += [
            f"Theorem {n}_moe_zero_gate : forall alpha limit up,",
            f"  code_neg limit = false -> glu_fn ({n}_moe_glu alpha limit) 0 up = 0.",
            "Proof. intros alpha limit up H. apply glu_fn_zero_gate. exact H. Qed.",
            "",
        ]
    else:
        out += [
            f"Theorem {n}_moe_zero_gate : forall up, glu_fn {n}_moe_glu 0 up = 0.",
            "Proof. intro up. apply glu_fn_zero_gate. exact I. Qed.",
            "",
        ]
    out += [
        "(* The router reads the layer input when the flag is set. *)",
        f"Definition {n}_pre_attn : bool := mf_moe_pre_attn (model_flags_of {n}_cfg).",
        "",
        f"Theorem {n}_pre_attn_eq : {n}_pre_attn = {b(fl['pre_attn'])}.",
        "Proof. reflexivity. Qed.",
        "",
        f"Definition {n}_moe_step{args} :=",
        f"  moe_step ({n}_moe_glu{app}) {n}_glu {n}_pre_attn.",
        "",
        f"Theorem {n}_moe_stack_has_dim : forall d k p rope caches x,",
        "  Forall (moe_layer_ok d) (mm_layers p) ->",
        "  m7_has_dim d x ->",
        f"  m7_has_dim d (fst (stack (map (moe_block k {n}_glu {n}_pre_attn rope) (mm_layers p))",
        "                           caches x)).",
        "Proof. intros. apply moe_stack_has_dim; assumption. Qed.",
        "",
        f"Theorem {n}_moe_logits_length : forall k p rope caches x,",
        f"  length (fst (moe_step k {n}_glu {n}_pre_attn p rope caches x))",
        "  = length (qten_rows (mm_head p)).",
        "Proof. intros. apply moe_step_logits_length. Qed.",
        "",
        "(* The selected experts are distinct and inside the expert count. *)",
        f"Theorem {n}_moe_selection : forall d l xr,",
        "  moe_layer_ok d l ->",
        "  NoDup (moe_ids (ml_moe l) xr) /\\",
        "  length (moe_ids (ml_moe l) xr) = moe_used (ml_moe l) /\\",
        "  forall e, In e (moe_ids (ml_moe l) xr) -> (e < moe_E (ml_moe l))%nat.",
        "Proof. exact moe_layer_selection. Qed.",
        "",
        "(* Loader weight normalization with no expert_weights_norm key. *)",
        f"Theorem {n}_moe_norm_weights : forall router_scale,",
        f"  loader_moe_norm_weights {arch_name} false {b(router_bias)} router_scale",
        f"  = orb {b(router_bias or arch_name == 'ARCH_QWEN3MOE')} router_scale.",
        "Proof. intros []; reflexivity. Qed.",
        "",
    ]
    return out


def hybrid_part(n, stem):
    out = [
        "(* A recurrent layer keeps the cache.  The mixer is a parameter. *)",
        f"Definition {n}_layer_block (recr : bool) (mix : mixer) (pf : ffn_params)",
        "    (attn : block_fn) : block_fn :=",
        f"  if recr then recr_block (glu_fn {n}_glu) mix pf else attn.",
        "",
        f"Theorem {n}_layer_keeps_dim : forall d recr mix pf attn,",
        "  mixer_keeps_dim d mix -> ffn_ok d pf -> block_keeps_dim d attn ->",
        f"  block_keeps_dim d ({n}_layer_block recr mix pf attn).",
        "Proof.",
        f"  intros d recr mix pf attn Hm Hf Ha. unfold {n}_layer_block.",
        "  destruct recr; [apply recr_block_keeps_dim; assumption | exact Ha].",
        "Qed.",
        "",
        f"Theorem {n}_recr_cache_same : forall mix pf attn cache x,",
        f"  snd ({n}_layer_block true mix pf attn cache x) = cache.",
        "Proof. reflexivity. Qed.",
        "",
    ]
    if stem in INTERVAL_SCHEDULE:
        out += [
            "(* The source marks layer i recurrent unless (i + 1) is a multiple of",
            "   the full-attention interval. *)",
            f"Theorem {n}_first_attn_layer : forall interval,",
            "  (0 < interval)%nat ->",
            "  is_recr_layer interval (interval - 1) = false /\\",
            "  forall i, (i + 1 < interval)%nat -> is_recr_layer interval i = true.",
            "Proof.",
            "  intros interval H. split; [apply first_attn_layer, H|].",
            "  intros i Hi. apply recr_before_first_attn, Hi.",
            "Qed.",
            "",
        ]
    return out


def extras_part(n, stem, F, classes):
    out = []
    if "attn_sinks" in F:
        out += [
            "(* The sink score joins the softmax and its weight is dropped. *)",
            f"Theorem {n}_sink_softmax_length : forall sink scores,",
            "  length (p16_sink_softmax sink scores) = length scores.",
            "Proof. exact p16_sink_softmax_length. Qed.",
            "",
        ]
    if "softcap" in F:
        out += [
            "(* The soft-cap keeps the logit count. *)",
            f"Theorem {n}_softcap_length : forall cap logits,",
            "  length (softcap_logits cap logits) = length logits.",
            "Proof. exact softcap_logits_length. Qed.",
            "",
        ]
    if "kv_share" in F:
        lo = "20" if stem == "gemma3n" else "n_kv_from_start"
        pre = "" if stem == "gemma3n" else "  2 <= n_kv_from_start ->\n"
        bind = "l is_swa" if stem == "gemma3n" else "n_kv_from_start l is_swa"
        out += [
            "(* A layer with no KV weights reads the cache of an owner layer. *)",
            f"Theorem {n}_shared_kv_src : forall {bind},",
            f"{pre}  {lo} <= l ->",
            f"  0 <= loader_kv_src_layer false (kv_shared_src {lo} is_swa) l < {lo}.",
            "Proof. intros. apply shared_kv_src_is_owner; lia. Qed.",
            "",
        ]
    if "altup" in F:
        out += [
            "(* The AltUp correct step keeps the stream count and each dimension. *)",
            f"Theorem {n}_altup_correct_ok : forall d n coefs preds pred_act act,",
            "  length coefs = n ->",
            "  altup_streams_ok d n preds ->",
            "  m7_has_dim d pred_act -> m7_has_dim d act ->",
            "  altup_streams_ok d n (altup_correct coefs preds pred_act act).",
            "Proof. exact altup_correct_ok. Qed.",
            "",
        ]
    return out


def emit(stem, F):
    ident = stem.replace("-", "_")
    n = "m_" + ident
    arch_name, arch_id = ARCH.get(stem, ("ARCH_OTHER", 0))
    altup, ple = "altup" in F, "ple" in F
    fl = flags_of(arch_id, altup, ple)
    classes, reason = classes_of(stem, F)
    src = src_ffn(F)
    is_causal = stem not in NON_CAUSAL
    lines = header(stem, ident, F, classes, reason) + imports(classes, F)
    lines += cfg_part(n, arch_name, fl, altup, ple, src, is_causal)
    if "dense" in classes:
        lines += dense_part(n, fl, src)
    if "sandwich" in classes:
        lines += sandwich_part(n, fl, src)
    if "moe" in classes:
        lines += moe_part(n, fl, src, "exps_b" in F, arch_name, "gate_inp_b" in F)
    if "hybrid" in classes:
        lines += hybrid_part(n, stem)
    lines += extras_part(n, stem, F, classes)
    while lines and lines[-1] == "":
        lines.pop()
    with open(os.path.join(HERE, ident + ".v"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return ident, classes


def main():
    feats = load_tokens()
    stems = sorted(f[:-4] for f in os.listdir(SRC) if f.endswith(".cpp"))
    index = []
    for stem in stems:
        ident, classes = emit(stem, feats.get(stem, set()))
        index.append(f"{ident}\t{','.join(classes) if classes else 'none'}")
    with open(os.path.join(HERE, "INDEX.tsv"), "w") as f:
        f.write("\n".join(index) + "\n")
    print(f"wrote {len(stems)} model files", file=sys.stderr)


if __name__ == "__main__":
    main()
