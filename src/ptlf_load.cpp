// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF.
#include "ptlf_load.h"

#include "llama-model.h"
#include "llama-graph.h"
#include "../ggml/src/ptlf/ptlf_graph.h"
#include "../ggml/src/ptlf/ptlf_loader.h"

#include <cstdlib>
#include <memory>
#include <mutex>
#include <unordered_map>

static inline const uint16_t * ptlf_load_1d_p16(const struct ggml_tensor * t) {
    if (!t || !t->data) return nullptr;
    if (t->type == GGML_TYPE_PTLF16) return (const uint16_t *) t->data;
    if (t->type == GGML_TYPE_F32) {
        const size_t n = (size_t) ggml_nelements(t);
        const float * src = (const float *) t->data;
        uint16_t * dst = (uint16_t *) malloc(n * sizeof(uint16_t));
        for (size_t i = 0; i < n; ++i) dst[i] = ptlf_encode_f64((double) src[i]);
        return dst;
    }
    return nullptr;
}

static inline ptlf_native_tensor_t ptlf_wrap_native_2d(const struct ggml_tensor * t) {
    ptlf_native_tensor_t out = { nullptr, 0, 0 };
    if (t) {
        out.data   = (const uint16_t *) t->data;
        out.n_rows = (size_t) t->ne[1];
        out.n_cols = (size_t) t->ne[0];
    }
    return out;
}

static inline ptlf_moe_native_tensor_t ptlf_wrap_native_3d(const struct ggml_tensor * t) {
    ptlf_moe_native_tensor_t out = { nullptr, 0, 0, 0 };
    if (t) {
        out.data      = (const uint16_t *) t->data;
        out.n_cols    = (size_t) t->ne[0];
        out.n_rows    = (size_t) t->ne[1];
        out.n_experts = (size_t) t->ne[2];
    }
    return out;
}

static inline void ptlf_pack_ggml_3d_gamma(int B_user, const char * name, const struct ggml_tensor * t, const uint16_t * gamma, ptlf_moe_quant_tensor_t * out) {
    if (!t || !t->data) return;
    out->n_rows    = (size_t) t->ne[1];
    out->n_experts = (size_t) t->ne[2];
    ptlf_pack_tensor_from_ptlf16_gamma(B_user, 3, name, (const uint16_t *) t->data, gamma, out->n_rows * out->n_experts, (size_t) t->ne[0], &out->flat);
}

static inline void ptlf_pack_ggml_2d_gamma(int B_user, const char * name, const struct ggml_tensor * t, const uint16_t * gamma, ptlf_quant_tensor_t * out) {
    if (!t || !t->data) return;
    ptlf_pack_tensor_from_ptlf16_gamma(B_user, 2, name, (const uint16_t *) t->data, gamma, (size_t) t->ne[1], (size_t) t->ne[0], out);
}

static inline void ptlf_pack_ggml_2d(int B_user, const char * name, const struct ggml_tensor * t, ptlf_quant_tensor_t * out) {
    ptlf_pack_ggml_2d_gamma(B_user, name, t, nullptr, out);
}

static inline std::unordered_map<const void *, ptlf_packed_model_t *> & ptlf_model_registry() {
    static std::unordered_map<const void *, ptlf_packed_model_t *> reg;
    return reg;
}

static inline std::mutex & ptlf_model_registry_mutex() {
    static std::mutex mtx;
    return mtx;
}

void * ptlf_get_or_init_packed_model(const llama_model & model) {
    if (model.tok_embd == nullptr || model.tok_embd->type != GGML_TYPE_PTLF16) {
        return nullptr;
    }
    ptlf_packed_model_t * pm = nullptr;
    {
        std::lock_guard<std::mutex> lock(ptlf_model_registry_mutex());
        auto & reg = ptlf_model_registry();
        auto it = reg.find(&model);
        if (it == reg.end() || it->second->tok_embd == nullptr) {
            (void) p16_log1p_table();
            (void) p16_log1m_table();
            (void) ptlf_m32_level_i8_table(7);
            pm = (ptlf_packed_model_t *) calloc(1, sizeof(ptlf_packed_model_t));
            const char * bpw_env = std::getenv("PTLF_BPW");
            pm->bpw_user   = bpw_env ? std::atoi(bpw_env) : 0;
            pm->n_layer    = (int) model.hparams.n_layer();
            pm->n_embd     = (int) model.hparams.n_embd;
            pm->n_ff       = (int) model.hparams.n_ff();
            pm->n_head     = (int) model.hparams.n_head();
            pm->n_head_kv  = (int) model.hparams.n_head_kv();
            pm->head_dim   = model.hparams.n_embd_head_k() ? (int) model.hparams.n_embd_head_k() : (pm->n_embd / pm->n_head);
            pm->rope_type  = (int) model.hparams.rope_type;
            pm->n_vocab    = (int) model.vocab.n_tokens();
            pm->freq_base  = model.hparams.rope_freq_base_train;
            pm->eps_p16    = ptlf_encode_f64((double) model.hparams.f_norm_rms_eps);
            pm->attn_scale = p16_inv_sqrt_dim(pm->head_dim);
            pm->tok_embd    = ptlf_load_1d_p16(model.tok_embd);
            pm->output_norm = ptlf_load_1d_p16(model.output_norm);
            const ggml_tensor * out_t = model.output ? model.output : model.tok_embd;
            pm->output_w_raw = ptlf_wrap_native_2d(out_t);
            if (pm->bpw_user > 0) {
                ptlf_pack_ggml_2d_gamma(pm->bpw_user, "output.weight", out_t, pm->output_norm, &pm->output_w);
            }
            pm->layers = (ptlf_packed_layer_t *) calloc((size_t) pm->n_layer, sizeof(ptlf_packed_layer_t));
            for (int l = 0; l < pm->n_layer; ++l) {
                const auto & src_l = model.layers[l];
                ptlf_packed_layer_t & dst_l = pm->layers[l];
                dst_l.n_head     = pm->n_head;
                dst_l.n_head_kv  = pm->n_head_kv;
                dst_l.head_dim   = pm->head_dim;
                dst_l.attn_scale = pm->attn_scale;
                dst_l.attn_norm   = ptlf_load_1d_p16(src_l.attn_norm);
                dst_l.ffn_norm    = ptlf_load_1d_p16(src_l.ffn_norm);
                dst_l.attn_q_norm = ptlf_load_1d_p16(src_l.attn_q_norm);
                dst_l.attn_k_norm = ptlf_load_1d_p16(src_l.attn_k_norm);
                dst_l.bq = ptlf_load_1d_p16(src_l.wq_b);
                dst_l.bk = ptlf_load_1d_p16(src_l.wk_b);
                dst_l.bv = ptlf_load_1d_p16(src_l.wv_b);
                dst_l.wq_raw     = ptlf_wrap_native_2d(src_l.wq);
                dst_l.wk_raw     = ptlf_wrap_native_2d(src_l.wk);
                dst_l.wv_raw     = ptlf_wrap_native_2d(src_l.wv);
                dst_l.wo_raw     = ptlf_wrap_native_2d(src_l.wo);
                dst_l.w_gate_raw = ptlf_wrap_native_2d(src_l.ffn_gate);
                dst_l.w_up_raw   = ptlf_wrap_native_2d(src_l.ffn_up);
                dst_l.w_down_raw = ptlf_wrap_native_2d(src_l.ffn_down);
                if (src_l.ffn_gate_exps && src_l.ffn_up_exps && src_l.ffn_down_exps && src_l.ffn_gate_inp) {
                    dst_l.n_expert         = (int) src_l.ffn_gate_exps->ne[2];
                    dst_l.n_expert_used    = (int) model.hparams.n_expert_used(l);
                    dst_l.moe_norm_weights = (model.hparams.expert_weights_norm || model.arch == LLM_ARCH_QWEN3MOE) ? 1 : 0;
                    dst_l.ffn_gate_inp_raw = ptlf_wrap_native_2d(src_l.ffn_gate_inp);
                    dst_l.w_gate_exps_raw  = ptlf_wrap_native_3d(src_l.ffn_gate_exps);
                    dst_l.w_up_exps_raw    = ptlf_wrap_native_3d(src_l.ffn_up_exps);
                    dst_l.w_down_exps_raw  = ptlf_wrap_native_3d(src_l.ffn_down_exps);
                    if (src_l.ffn_gate_shexp && src_l.ffn_up_shexp && src_l.ffn_down_shexp) {
                        dst_l.w_gate_shexp_raw = ptlf_wrap_native_2d(src_l.ffn_gate_shexp);
                        dst_l.w_up_shexp_raw   = ptlf_wrap_native_2d(src_l.ffn_up_shexp);
                        dst_l.w_down_shexp_raw = ptlf_wrap_native_2d(src_l.ffn_down_shexp);
                    }
                }
                if (pm->bpw_user > 0) {
                    dst_l.kv_heads = (ptlf_radix_m7_head_t *) calloc((size_t) pm->n_head_kv, sizeof(ptlf_radix_m7_head_t));
                    ptlf_pack_ggml_2d_gamma(pm->bpw_user, "attn_q.weight", src_l.wq, dst_l.attn_norm, &dst_l.wq);
                    ptlf_pack_ggml_2d_gamma(pm->bpw_user, "attn_k.weight", src_l.wk, dst_l.attn_norm, &dst_l.wk);
                    ptlf_pack_ggml_2d_gamma(pm->bpw_user, "attn_v.weight", src_l.wv, dst_l.attn_norm, &dst_l.wv);
                    ptlf_pack_ggml_2d(pm->bpw_user, "attn_output.weight", src_l.wo, &dst_l.wo);
                    if (dst_l.n_expert > 0) {
                        ptlf_pack_ggml_2d_gamma(pm->bpw_user, "ffn_gate_inp.weight", src_l.ffn_gate_inp, dst_l.ffn_norm, &dst_l.ffn_gate_inp);
                        ptlf_pack_ggml_3d_gamma(pm->bpw_user, "ffn_gate_exps.weight", src_l.ffn_gate_exps, dst_l.ffn_norm, &dst_l.w_gate_exps);
                        ptlf_pack_ggml_3d_gamma(pm->bpw_user, "ffn_up_exps.weight",   src_l.ffn_up_exps,   dst_l.ffn_norm, &dst_l.w_up_exps);
                        ptlf_pack_ggml_3d_gamma(pm->bpw_user, "ffn_down_exps.weight", src_l.ffn_down_exps, nullptr,        &dst_l.w_down_exps);
                        if (src_l.ffn_gate_shexp && src_l.ffn_up_shexp && src_l.ffn_down_shexp) {
                            ptlf_pack_ggml_2d_gamma(pm->bpw_user, "ffn_gate_shexp.weight", src_l.ffn_gate_shexp, dst_l.ffn_norm, &dst_l.w_gate_shexp);
                            ptlf_pack_ggml_2d_gamma(pm->bpw_user, "ffn_up_shexp.weight",   src_l.ffn_up_shexp,   dst_l.ffn_norm, &dst_l.w_up_shexp);
                            ptlf_pack_ggml_2d(pm->bpw_user, "ffn_down_shexp.weight", src_l.ffn_down_shexp, &dst_l.w_down_shexp);
                        }
                    } else {
                        ptlf_pack_ggml_2d_gamma(pm->bpw_user, "ffn_gate.weight", src_l.ffn_gate, dst_l.ffn_norm, &dst_l.w_gate);
                        ptlf_pack_ggml_2d_gamma(pm->bpw_user, "ffn_up.weight",   src_l.ffn_up,   dst_l.ffn_norm, &dst_l.w_up);
                        ptlf_pack_ggml_2d(pm->bpw_user, "ffn_down.weight", src_l.ffn_down, &dst_l.w_down);
                    }
                } else {
                    dst_l.kv_heads_p16 = (ptlf_radix_p16_head_t *) calloc((size_t) pm->n_head_kv, sizeof(ptlf_radix_p16_head_t));
                }
            }
            reg[&model] = pm;
        } else {
            pm = it->second;
        }
    }
    return pm;
}

ggml_cgraph * ptlf_try_build_graph(const llama_model & model, const llm_graph_params & params) {
    ptlf_packed_model_t * pm = (ptlf_packed_model_t *) ptlf_get_or_init_packed_model(model);
    if (!pm) {
        return nullptr;
    }

    auto llm = std::make_unique<llm_graph_context>(params);
    auto inp_tok = std::make_unique<llm_graph_input_embd>(pm->n_embd);
    ggml_tensor * t_tokens = ggml_new_tensor_1d(llm->ctx0, GGML_TYPE_I32, llm->n_tokens);
    ggml_set_input(t_tokens);
    inp_tok->tokens = t_tokens;
    llm->res->add_input(std::move(inp_tok));
    ggml_tensor * t_pos = llm->build_inp_pos();
    llm->res->t_logits = (pm->bpw_user > 0)
        ? ptlf_llama_build_graph(llm->ctx0, pm, t_tokens, t_pos, llm->n_tokens, llm->n_outputs)
        : ptlf_llama_build_native_graph(llm->ctx0, pm, t_tokens, t_pos, llm->n_tokens, llm->n_outputs);
    llm->build_logits();
    llm->res->set_outputs(params);
    return llm->res->get_gf();
}
