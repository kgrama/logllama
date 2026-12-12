// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF.
#include "ptlf_load.h"

#include "llama-model.h"
#include "llama-graph.h"
#include "../ggml/src/ptlf/ptlf_graph.h"
#include "../ggml/src/ptlf/ptlf_loader.h"
#include "../ggml/src/ptlf/ptlf_oracle.h"
#include "../ggml/src/ptlf/ptlf_diffusion.h"

#include <atomic>
#include <cstdlib>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>
#if defined(__linux__) || defined(__APPLE__) || defined(__FreeBSD__)
#include <sys/mman.h>
#include <unistd.h>
#endif

// Drop interior pages of a packed 16-bit weight tensor from RSS (safe for both mmap and --no-mmap)
static inline void ptlf_release_tensor_rss(const struct ggml_tensor * t, const struct ggml_tensor * keep_t) {
#if defined(__linux__) || defined(__APPLE__) || defined(__FreeBSD__)
    if (!t || !t->data || t == keep_t) return;
    const size_t nbytes = ggml_nbytes(t);
    const long ps = sysconf(_SC_PAGESIZE);
    if (ps <= 0 || nbytes < (size_t) ps * 2) return;
    const uintptr_t page = (uintptr_t) ps;
    const uintptr_t addr = (uintptr_t) t->data;
    const uintptr_t p_start = (addr + page - 1) & ~(page - 1);
    const uintptr_t p_end   = (addr + nbytes) & ~(page - 1);
    if (p_end > p_start) {
        madvise((void *) p_start, (size_t) (p_end - p_start), MADV_DONTNEED);
    }
#else
    (void) t;
    (void) keep_t;
#endif
}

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
        out.data   = ptlf_load_1d_p16(t);
        out.n_rows = (size_t) t->ne[1];
        out.n_cols = (size_t) t->ne[0];
    }
    return out;
}

static inline ptlf_moe_native_tensor_t ptlf_wrap_native_3d(const struct ggml_tensor * t) {
    ptlf_moe_native_tensor_t out = { nullptr, 0, 0, 0 };
    if (t) {
        out.data      = ptlf_load_1d_p16(t);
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
    const uint16_t * p16 = ptlf_load_1d_p16(t);
    if (!p16) return;
    ptlf_pack_tensor_from_ptlf16_gamma(B_user, 2, name, p16, gamma, (size_t) t->ne[1], (size_t) t->ne[0], out);
    if (t->type != GGML_TYPE_PTLF16) {
        free((void *) p16);
    }
}

static inline void ptlf_pack_ggml_2d(int B_user, const char * name, const struct ggml_tensor * t, ptlf_quant_tensor_t * out) {
    ptlf_pack_ggml_2d_gamma(B_user, name, t, nullptr, out);
}

static inline void ptlf_pack_ggml_2d_left_rot(int B_user, const char * name, const struct ggml_tensor * t, ptlf_quant_tensor_t * out) {
    if (!t || !t->data) return;
    ptlf_pack_tensor_from_ptlf16_left_rot(B_user, 2, name, (const uint16_t *) t->data, (size_t) t->ne[1], (size_t) t->ne[0], out);
}

static inline std::unordered_map<const void *, ptlf_packed_model_t *> & ptlf_model_registry() {
    static std::unordered_map<const void *, ptlf_packed_model_t *> reg;
    return reg;
}

static inline std::mutex & ptlf_model_registry_mutex() {
    static std::mutex mtx;
    return mtx;
}

static inline int32_t ptlf_arch_id(llm_arch arch) {
    switch (arch) {
        case LLM_ARCH_GEMMA2:
        case LLM_ARCH_GEMMA3:       return 1;
        case LLM_ARCH_GEMMA4:       return 2;
        case LLM_ARCH_SMALLTHINKER: return 3;
        case LLM_ARCH_QWEN3MOE:     return 4;
        case LLM_ARCH_GEMMA:
        case LLM_ARCH_GEMMA_EMBEDDING:  return 5;
        case LLM_ARCH_GEMMA3N:
        case LLM_ARCH_GEMMA_EMBEDDING2: return 6;
        case LLM_ARCH_GEMMA4_ASSISTANT: return 7;
        case LLM_ARCH_SPARK2_5:         return 8;
        case LLM_ARCH_GROK:             return 9;
        case LLM_ARCH_DEEPSEEK41:
        case LLM_ARCH_HY_V4_FLASH:
        case LLM_ARCH_QWEN4EXP:         return 10;
        case LLM_ARCH_GRANITE:
        case LLM_ARCH_GRANITE_MOE:
        case LLM_ARCH_GRANITE_HYBRID:
        case LLM_ARCH_GRANITE_SWA:
        case LLM_ARCH_GRANITE_SWITCH:   return 11;
        case LLM_ARCH_LLAMA:
        case LLM_ARCH_LLAMA4:
        case LLM_ARCH_LLAMA_EMBED:
        case LLM_ARCH_SMOLLM3:
        case LLM_ARCH_DECI:
        case LLM_ARCH_ARCEE:
        case LLM_ARCH_OPENELM:
        case LLM_ARCH_PLM:
        case LLM_ARCH_NANBEIGE:
        case LLM_ARCH_MELLUM:
        case LLM_ARCH_CHAMELEON:
        case LLM_ARCH_REFACT:
        case LLM_ARCH_XVERSE:
        case LLM_ARCH_ORION:
        case LLM_ARCH_INTERNLM2:
        case LLM_ARCH_BAICHUAN:
        case LLM_ARCH_SEED_OSS:
        case LLM_ARCH_APERTUS:
        case LLM_ARCH_MAINCODER:
        case LLM_ARCH_MAION_CODER:      return 12;
        case LLM_ARCH_QWEN:
        case LLM_ARCH_QWEN2:
        case LLM_ARCH_QWEN2MOE:
        case LLM_ARCH_QWEN2VL:
        case LLM_ARCH_QWEN3:
        case LLM_ARCH_QWEN3NEXT:
        case LLM_ARCH_QWEN3VL:
        case LLM_ARCH_QWEN3VLMOE:
        case LLM_ARCH_QWEN35:
        case LLM_ARCH_QWEN35MOE:
        case LLM_ARCH_QWEN3TTS:
        case LLM_ARCH_FLINT:
        case LLM_ARCH_CLEF:
        case LLM_ARCH_CLEF_OMNI:
        case LLM_ARCH_CLOVER_MOE:       return 13;
        case LLM_ARCH_DEEPSEEK:
        case LLM_ARCH_DEEPSEEK2:
        case LLM_ARCH_DEEPSEEK2OCR:
        case LLM_ARCH_DEEPSEEK32:
        case LLM_ARCH_DEEPSEEK4:
        case LLM_ARCH_XING4_0:          return 14;
        case LLM_ARCH_MISTRAL3:
        case LLM_ARCH_MISTRAL4:
        case LLM_ARCH_MISTRAL_LARGE4:   return 15;
        case LLM_ARCH_COMMAND_R:
        case LLM_ARCH_COHERE2:
        case LLM_ARCH_COHERE2MOE:
        case LLM_ARCH_COHERE_ASR_V2:    return 16;
        case LLM_ARCH_PHI2:
        case LLM_ARCH_PHI3:
        case LLM_ARCH_PHIMOE:           return 17;
        case LLM_ARCH_CHATGLM:
        case LLM_ARCH_GLM4:
        case LLM_ARCH_GLM4_MOE:
        case LLM_ARCH_GLM_DSA:
        case LLM_ARCH_GLM5_NEXT:        return 18;
        case LLM_ARCH_NEMOTRON:
        case LLM_ARCH_NEMOTRON_H:
        case LLM_ARCH_NEMOTRON_H_MOE:   return 19;
        case LLM_ARCH_MINICPM:
        case LLM_ARCH_MINICPM3:
        case LLM_ARCH_MINICPM5_MOE:     return 20;
        case LLM_ARCH_MINIMAX_01:
        case LLM_ARCH_MINIMAX_M2:       return 21;
        case LLM_ARCH_OPENAI_MOE:
        case LLM_ARCH_MINIMAX_M3:       return 22;
        case LLM_ARCH_FALCON:
        case LLM_ARCH_FALCON_H1:        return 23;
        case LLM_ARCH_HUNYUAN_DENSE:
        case LLM_ARCH_HUNYUAN_MOE:
        case LLM_ARCH_HUNYUAN_VL:
        case LLM_ARCH_HY_V3:
        case LLM_ARCH_HY_V4:            return 24;
        case LLM_ARCH_EXAONE:
        case LLM_ARCH_EXAONE4:
        case LLM_ARCH_EXAONE_MOE:       return 25;
        case LLM_ARCH_OLMO:
        case LLM_ARCH_OLMO2:
        case LLM_ARCH_OLMOE:            return 26;
        case LLM_ARCH_LFM2:
        case LLM_ARCH_LFM2MOE:
        case LLM_ARCH_LFM3:             return 27;
        case LLM_ARCH_BERT:
        case LLM_ARCH_MODERN_BERT:
        case LLM_ARCH_NOMIC_BERT:
        case LLM_ARCH_NOMIC_BERT_MOE:
        case LLM_ARCH_NEO_BERT:
        case LLM_ARCH_JINA_BERT_V2:
        case LLM_ARCH_JINA_BERT_V3:
        case LLM_ARCH_EUROBERT:
        case LLM_ARCH_PANGU_EMBED:      return 28;
        case LLM_ARCH_T5:
        case LLM_ARCH_T5ENCODER:        return 29;
        case LLM_ARCH_GPT2:
        case LLM_ARCH_GPTJ:
        case LLM_ARCH_GPTNEOX:
        case LLM_ARCH_MPT:
        case LLM_ARCH_BLOOM:
        case LLM_ARCH_STARCODER:
        case LLM_ARCH_STARCODER2:
        case LLM_ARCH_CODESHELL:
        case LLM_ARCH_STABLELM:
        case LLM_ARCH_JAIS:
        case LLM_ARCH_JAIS2:
        case LLM_ARCH_DBRX:
        case LLM_ARCH_ARCTIC:           return 30;
        case LLM_ARCH_MAMBA:
        case LLM_ARCH_MAMBA2:
        case LLM_ARCH_JAMBA:
        case LLM_ARCH_RWKV6:
        case LLM_ARCH_RWKV6QWEN2:
        case LLM_ARCH_RWKV7:
        case LLM_ARCH_ARWKV7:
        case LLM_ARCH_PLAMO:
        case LLM_ARCH_PLAMO2:
        case LLM_ARCH_PLAMO3:
        case LLM_ARCH_BAILINGMOE:
        case LLM_ARCH_BAILINGMOE2:
        case LLM_ARCH_BAILINGMOE3:
        case LLM_ARCH_ERNIE4_5:
        case LLM_ARCH_ERNIE4_5_MOE:
        case LLM_ARCH_KIMI_LINEAR:
        case LLM_ARCH_KIMI_K3:
        case LLM_ARCH_KIMI_K31:         return 31;
        default:                    return 0;
    }
}

struct ptlf_opt_settings_t {
    int     bpw;
    int32_t diffusion_blk;
    int32_t oracle_refresh;
    int32_t oracle_kfrac_q8;
    int     tg_staged;
};

static inline bool ptlf_arch_is_non_causal(llm_arch arch) {
    switch (arch) {
        case LLM_ARCH_BERT:
        case LLM_ARCH_JINA_BERT_V2:
        case LLM_ARCH_JINA_BERT_V3:
        case LLM_ARCH_NOMIC_BERT:
        case LLM_ARCH_NOMIC_BERT_MOE:
        case LLM_ARCH_NEO_BERT:
        case LLM_ARCH_MODERN_BERT:
        case LLM_ARCH_EUROBERT:
        case LLM_ARCH_GEMMA_EMBEDDING:
        case LLM_ARCH_GEMMA_EMBEDDING2:
        case LLM_ARCH_LLAMA_EMBED:
        case LLM_ARCH_PANGU_EMBED:
        case LLM_ARCH_T5ENCODER:
        case LLM_ARCH_CLIP:
            return true;
        default:
            return false;
    }
}

extern "C" void ptlf_opt_settings_for_causal(int32_t non_causal, ptlf_opt_settings_t * out_opt);

static inline ptlf_opt_settings_t ptlf_model_opt_settings(const llama_model & model) {
    ptlf_opt_settings_t opt = {};
    ptlf_opt_settings_for_causal(ptlf_arch_is_non_causal(model.arch) ? 1 : 0, &opt);
    return opt;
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
            (void) p16_mant_table();
            (void) p16_inv_q_table();
            pm = (ptlf_packed_model_t *) calloc(1, sizeof(ptlf_packed_model_t));
            const ptlf_opt_settings_t opt = ptlf_model_opt_settings(model);
            const char * bpw_env = std::getenv("PTLF_BPW");
            pm->bpw_user   = (bpw_env && bpw_env[0]) ? std::atoi(bpw_env) : opt.bpw;
            const int ov_bpw = (bpw_env && bpw_env[0] && pm->bpw_user != opt.bpw) ? 1 : 0;
            pm->n_layer    = (int) model.hparams.n_layer();
            pm->n_embd     = (int) model.hparams.n_embd;
            pm->n_ff       = (int) model.hparams.n_ff();
            int first_attn_l = 0;
            for (int l = 0; l < pm->n_layer; ++l) {
                if (!model.hparams.is_recr(l)) { first_attn_l = l; break; }
            }
            pm->n_head     = (int) model.hparams.n_head(first_attn_l);
            pm->n_head_kv  = (int) model.hparams.n_head_kv(first_attn_l);
            pm->head_dim   = model.hparams.n_embd_head_k() ? (int) model.hparams.n_embd_head_k() : (pm->n_head > 0 ? pm->n_embd / pm->n_head : 0);
            pm->n_rot      = model.hparams.n_rot(first_attn_l) ? (int) model.hparams.n_rot(first_attn_l) : pm->head_dim;
            pm->rope_type  = (int) model.hparams.rope_type;
            pm->n_vocab    = (int) model.vocab.n_tokens();
            pm->freq_base_p16 = ptlf_encode_f64((double) model.hparams.rope_freq_base_train);
            {
                const int half = pm->n_rot / 2;
                const ggml_tensor * rf_t = (first_attn_l < (int) model.layers.size()) ? model.layers[first_attn_l].rope_freqs : nullptr;
                const float * rf_f32 = (rf_t && rf_t->type == GGML_TYPE_F32) ? (const float *) rf_t->data : nullptr;
                const uint16_t * rf_p16 = (rf_t && rf_t->type == GGML_TYPE_PTLF16) ? (const uint16_t *) rf_t->data : nullptr;
                pm->rope_step = (uint32_t *) calloc((size_t)(half > 0 ? half : 1), sizeof(uint32_t));
                const double bam_per_rad = 4294967296.0 / (2.0 * 3.14159265358979323846);
                for (int j = 0; j < half; ++j) {
                    double omega = pow((double) model.hparams.rope_freq_base_train, -(double)(2 * j) / (double) pm->n_rot);
                    if (rf_f32 && rf_f32[j] != 0.0f) {
                        omega /= (double) rf_f32[j];
                    } else if (rf_p16) {
                        const uint16_t c = rf_p16[j];
                        const int32_t r = (int32_t)(c & 0x7FFFu);
                        if (r != 0) {
                            double v = pow(1.8392867552141612, (double)(r - PTLF_BIAS16) / 256.0);
                            if (c & 0x8000u) v = -v;
                            omega /= v;
                        }
                    }
                    double scaled = fmod(omega * bam_per_rad, 4294967296.0);
                    if (scaled < 0.0) scaled += 4294967296.0;
                    pm->rope_step[j] = (uint32_t) llround(scaled);
                }
                pm->sin_qtr = (uint16_t *) calloc(1025, sizeof(uint16_t));
                for (int i = 0; i <= 1024; ++i) {
                    pm->sin_qtr[i] = ptlf_encode_f64(sin((double) i * (3.14159265358979323846 / 2048.0)));
                }
            }
            const int32_t arch_id = ptlf_arch_id(model.arch);
            const int has_altup = (model.altup_proj != nullptr) ? 1 : 0;
            const int has_ple_or_altup = (model.per_layer_tok_embd != nullptr || model.altup_proj != nullptr) ? 1 : 0;
            pm->eps_p16    = ptlf_encode_f64((double) model.hparams.f_norm_rms_eps);
            if (model.hparams.f_attention_scale != 0.0f) {
                pm->attn_scale = ptlf_encode_f64((double) model.hparams.f_attention_scale);
            } else {
                pm->attn_scale = ptlf_ext_loader_attn_scale_is_one(arch_id, has_altup) ? PTLF_ONE16 : p16_inv_sqrt_dim(pm->head_dim);
            }
            if (model.hparams.f_embedding_scale != 0.0f && model.hparams.f_embedding_scale != 1.0f) {
                pm->embd_scale_p16 = ptlf_encode_f64((double) model.hparams.f_embedding_scale);
            } else {
                pm->embd_scale_p16 = ptlf_ext_loader_embd_scale_enabled(arch_id, has_ple_or_altup) ? p16_sqrt(p16_of_pos_int(pm->n_embd)) : 0;
            }
            pm->residual_scale_p16 = (model.hparams.f_residual_scale != 0.0f && model.hparams.f_residual_scale != 1.0f)
                ? ptlf_encode_f64((double) model.hparams.f_residual_scale) : 0;
            if (model.hparams.f_logit_scale != 0.0f && model.hparams.f_logit_scale != 1.0f) {
                const bool inv_logit_scale = ptlf_ext_loader_inv_logit_scale(arch_id) != 0;
                const double ls = inv_logit_scale ? (1.0 / (double) model.hparams.f_logit_scale) : (double) model.hparams.f_logit_scale;
                pm->logit_scale_p16 = ptlf_encode_f64(ls);
            }
            pm->final_softcap_p16 = (model.hparams.f_final_logit_softcapping > 0.0f) ? ptlf_encode_f64((double) model.hparams.f_final_logit_softcapping) : 0;
            pm->tok_embd    = ptlf_load_1d_p16(model.tok_embd);
            pm->output_norm = ptlf_load_1d_p16(model.output_norm);
            if (model.per_layer_tok_embd && model.per_layer_model_proj) {
                pm->n_embd_per_layer         = model.per_layer_proj_norm ? (int) model.per_layer_proj_norm->ne[0] : (int) (model.per_layer_tok_embd->ne[0] / pm->n_layer);
                pm->per_layer_tok_embd       = ptlf_load_1d_p16(model.per_layer_tok_embd);
                pm->per_layer_model_proj_raw = ptlf_wrap_native_2d(model.per_layer_model_proj);
                pm->per_layer_proj_norm      = ptlf_load_1d_p16(model.per_layer_proj_norm);
            }
            if (model.altup_proj && model.altup_unembd_proj) {
                pm->n_altup               = (int) model.altup_proj->ne[2] + 1;
                pm->i_altup_act           = (int) model.hparams.i_altup_act;
                pm->altup_proj_raw        = ptlf_wrap_native_3d(model.altup_proj);
                pm->altup_unembd_proj_raw = ptlf_wrap_native_3d(model.altup_unembd_proj);
            }
            const bool tied_output = (!model.output || model.output == model.tok_embd || strcmp(model.output->name, "token_embd.weight") == 0);
            const ggml_tensor * out_t = tied_output ? model.tok_embd : model.output;
            pm->output_w_raw = ptlf_wrap_native_2d(out_t);
            pm->tg_rollback_pos = -1;
            const char * tg_st_env = std::getenv("PTLF_TG_STAGED");
            const int tg_staged_val = (tg_st_env && tg_st_env[0]) ? (std::atoi(tg_st_env) != 0 ? 1 : 0) : opt.tg_staged;
            const int ov_tg_staged = (tg_st_env && tg_st_env[0] && tg_staged_val != opt.tg_staged) ? 1 : 0;
            if (pm->bpw_user > 0) {
                ptlf_pack_ggml_2d_gamma(pm->bpw_user, "output.weight", out_t, pm->output_norm, &pm->output_w);
                pm->tg_enable_staged = tg_staged_val;
                if (tg_staged_val && out_t && out_t->data) {
                    const int draft_b = (int) ptlf_ext_ptlf_lmhead_draft_bpw();
                    const int batch_n = (int) ptlf_ext_ptlf_tg_batch_size();
                    ptlf_pack_tensor_from_ptlf16_gamma_explicit(
                        draft_b, 0, (const uint16_t *) out_t->data, pm->output_norm,
                        (size_t) out_t->ne[1], (size_t) out_t->ne[0], &pm->output_w_m3);
                    pm->tg_h_buf     = (uint8_t  *) calloc((size_t) batch_n * ptlf_m7_packed_stride((size_t) pm->n_embd), 1);
                    pm->tg_logits_m9 = (uint16_t *) calloc((size_t) batch_n * (size_t) pm->n_vocab, sizeof(uint16_t));
                }
                if (model.per_layer_model_proj) {
                    ptlf_pack_ggml_2d(pm->bpw_user, "per_layer_model_proj.weight", model.per_layer_model_proj, &pm->per_layer_model_proj);
                }
                if (!tied_output) {
                    ptlf_release_tensor_rss(out_t, model.tok_embd);
                }
            }
            pm->layers = (ptlf_packed_layer_t *) calloc((size_t) pm->n_layer, sizeof(ptlf_packed_layer_t));
            for (int l = 0; l < pm->n_layer; ++l) {
                const auto & src_l = model.layers[l];
                ptlf_packed_layer_t & dst_l = pm->layers[l];
                dst_l.n_head     = (int) model.hparams.n_head(l);
                dst_l.n_head_kv  = (int) model.hparams.n_head_kv(l);
                dst_l.head_dim   = model.hparams.n_embd_head_k(l) ? (int) model.hparams.n_embd_head_k(l) : pm->head_dim;
                dst_l.attn_scale = pm->attn_scale;
                dst_l.kv_src_layer = (int) ptlf_ext_loader_kv_src_layer(
                    model.hparams.has_kv(l) ? 1 : 0, (int32_t) model.hparams.kv_source(l), (int32_t) l);
                if (dst_l.kv_src_layer >= 0) {
                    dst_l.n_head_kv = pm->layers[dst_l.kv_src_layer].n_head_kv;
                    dst_l.head_dim  = pm->layers[dst_l.kv_src_layer].head_dim;
                }
                dst_l.attn_norm      = ptlf_load_1d_p16(src_l.attn_norm);
                dst_l.ffn_norm       = src_l.ffn_norm ? ptlf_load_1d_p16(src_l.ffn_norm) : ptlf_load_1d_p16(src_l.attn_post_norm);
                dst_l.attn_post_norm = src_l.ffn_norm ? ptlf_load_1d_p16(src_l.attn_post_norm) : nullptr;
                dst_l.ffn_post_norm  = ptlf_load_1d_p16(src_l.ffn_post_norm);
                dst_l.ffn_pre_norm_2  = ptlf_load_1d_p16(src_l.ffn_pre_norm_2);
                dst_l.ffn_post_norm_1 = ptlf_load_1d_p16(src_l.ffn_post_norm_1);
                dst_l.ffn_post_norm_2 = ptlf_load_1d_p16(src_l.ffn_post_norm_2);
                dst_l.ffn_gate_inp_s  = ptlf_load_1d_p16(src_l.ffn_gate_inp_s);
                dst_l.out_scale       = ptlf_load_1d_p16(src_l.out_scale);
                dst_l.attn_q_norm    = ptlf_load_1d_p16(src_l.attn_q_norm);
                dst_l.attn_k_norm    = ptlf_load_1d_p16(src_l.attn_k_norm);
                dst_l.use_geglu      = ptlf_ext_loader_use_geglu(arch_id, has_ple_or_altup);
                dst_l.use_reglu      = ptlf_ext_loader_use_reglu(arch_id);
                dst_l.use_v_norm     = ptlf_ext_loader_use_v_norm(arch_id);
                dst_l.moe_pre_attn_router = ptlf_ext_loader_moe_pre_attn_router(arch_id);
                if (ptlf_ext_loader_use_swiglu_clamped(arch_id)) {
                    dst_l.swiglu_alpha = ptlf_encode_f64(1.702);
                    dst_l.swiglu_limit = ptlf_encode_f64(7.0);
                }
                dst_l.moe_use_sigmoid = (model.hparams.expert_gating_func == LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID) ? 1 : 0;
                dst_l.laurel_l_raw           = ptlf_wrap_native_2d(src_l.laurel_l);
                dst_l.laurel_r_raw           = ptlf_wrap_native_2d(src_l.laurel_r);
                dst_l.laurel_post_norm       = ptlf_load_1d_p16(src_l.laurel_post_norm);
                dst_l.per_layer_inp_gate_raw = ptlf_wrap_native_2d(src_l.per_layer_inp_gate);
                dst_l.per_layer_proj_raw     = ptlf_wrap_native_2d(src_l.per_layer_proj);
                dst_l.per_layer_post_norm    = ptlf_load_1d_p16(src_l.per_layer_post_norm);
                dst_l.altup_correct_coef_raw = ptlf_wrap_native_2d(src_l.altup_correct_coef);
                dst_l.altup_correct_scale    = ptlf_load_1d_p16(src_l.altup_correct_scale);
                dst_l.altup_predict_coef_raw = ptlf_wrap_native_2d(src_l.altup_predict_coef);
                dst_l.altup_router_raw       = ptlf_wrap_native_2d(src_l.altup_router);
                dst_l.altup_router_norm      = ptlf_load_1d_p16(src_l.altup_router_norm);
                dst_l.is_recr        = (src_l.ssm_a != nullptr && src_l.ssm_conv1d != nullptr && src_l.ssm_out != nullptr) ? 1 : 0;
                dst_l.has_q_gate     = (!dst_l.is_recr && src_l.wq != nullptr && dst_l.n_head > 0 && dst_l.head_dim > 0 && src_l.wq->ne[1] == (int64_t) 2 * dst_l.n_head * dst_l.head_dim) ? 1 : 0;
                dst_l.bq = ptlf_load_1d_p16(src_l.wq_b);
                dst_l.bk = ptlf_load_1d_p16(src_l.wk_b);
                dst_l.bv = ptlf_load_1d_p16(src_l.wv_b);
                dst_l.bo = ptlf_load_1d_p16(src_l.wo_b);
                dst_l.attn_sinks = ptlf_load_1d_p16(src_l.attn_sinks);
                const ggml_tensor * wv_t = src_l.wv ? src_l.wv : src_l.wk;
                if (dst_l.is_recr) {
                    dst_l.dn_d_conv     = src_l.ssm_conv1d ? (int) src_l.ssm_conv1d->ne[0] : (int) model.hparams.ssm_d_conv;
                    dst_l.dn_head_k_dim = (int) model.hparams.ssm_d_state;
                    dst_l.dn_n_k_heads  = (int) model.hparams.ssm_n_group;
                    dst_l.dn_n_v_heads  = (int) model.hparams.ssm_dt_rank;
                    dst_l.dn_head_v_dim = dst_l.dn_n_v_heads > 0 ? (int) (model.hparams.ssm_d_inner / dst_l.dn_n_v_heads) : dst_l.dn_head_k_dim;
                    dst_l.dn_eps        = pm->eps_p16;
                    dst_l.ssm_conv1d    = ptlf_load_1d_p16(src_l.ssm_conv1d);
                    dst_l.ssm_dt        = ptlf_load_1d_p16(src_l.ssm_dt);
                    dst_l.ssm_a         = ptlf_load_1d_p16(src_l.ssm_a);
                    dst_l.ssm_norm      = ptlf_load_1d_p16(src_l.ssm_norm);
                    dst_l.wqkv_raw      = ptlf_wrap_native_2d(src_l.wqkv);
                    dst_l.wqkv_gate_raw = ptlf_wrap_native_2d(src_l.wqkv_gate);
                    dst_l.wqkv_z_raw    = ptlf_wrap_native_2d(src_l.wqkv_z);
                    dst_l.ssm_beta_raw  = ptlf_wrap_native_2d(src_l.ssm_beta);
                    dst_l.ssm_alpha_raw = ptlf_wrap_native_2d(src_l.ssm_alpha);
                    dst_l.ssm_ba_raw    = ptlf_wrap_native_2d(src_l.ssm_beta_alpha_cat);
                    dst_l.ssm_out_raw   = ptlf_wrap_native_2d(src_l.ssm_out);
                    const size_t conv_ch  = (size_t) dst_l.dn_head_k_dim * (size_t) dst_l.dn_n_k_heads * 2 + (size_t) dst_l.dn_head_v_dim * (size_t) dst_l.dn_n_v_heads;
                    const size_t hist_len = dst_l.dn_d_conv > 1 ? (size_t) (dst_l.dn_d_conv - 1) : 0;
                    if (conv_ch > 0 && hist_len > 0) {
                        dst_l.dn_conv_state = (uint16_t *) calloc(conv_ch * hist_len, sizeof(uint16_t));
                    }
                    const size_t rec_sz = (size_t) dst_l.dn_n_v_heads * (size_t) dst_l.dn_head_k_dim * (size_t) dst_l.dn_head_v_dim;
                    if (rec_sz > 0) {
                        dst_l.dn_rec_state = (uint16_t *) calloc(rec_sz, sizeof(uint16_t));
                    }
                } else {
                    dst_l.wq_raw = ptlf_wrap_native_2d(src_l.wq);
                    dst_l.wk_raw = ptlf_wrap_native_2d(src_l.wk);
                    dst_l.wv_raw = ptlf_wrap_native_2d(wv_t);
                    dst_l.wo_raw = ptlf_wrap_native_2d(src_l.wo);
                }
                dst_l.w_gate_raw = ptlf_wrap_native_2d(src_l.ffn_gate);
                dst_l.w_up_raw   = ptlf_wrap_native_2d(src_l.ffn_up);
                dst_l.w_down_raw = ptlf_wrap_native_2d(src_l.ffn_down);
                if (src_l.ffn_gate_exps && src_l.ffn_up_exps && src_l.ffn_down_exps && src_l.ffn_gate_inp) {
                    dst_l.n_expert         = (int) src_l.ffn_gate_exps->ne[2];
                    dst_l.n_expert_used    = (int) model.hparams.n_expert_used(l);
                    dst_l.moe_norm_weights = ptlf_ext_loader_moe_norm_weights(
                        arch_id,
                        model.hparams.expert_weights_norm ? 1 : 0,
                        src_l.ffn_gate_inp_b != nullptr ? 1 : 0,
                        src_l.ffn_gate_inp_s != nullptr ? 1 : 0);
                    dst_l.ffn_gate_inp_b   = ptlf_load_1d_p16(src_l.ffn_gate_inp_b);
                    dst_l.w_gate_exps_b    = ptlf_load_1d_p16(src_l.ffn_gate_exps_b);
                    dst_l.w_up_exps_b      = ptlf_load_1d_p16(src_l.ffn_up_exps_b);
                    dst_l.w_down_exps_b    = ptlf_load_1d_p16(src_l.ffn_down_exps_b);
                    if (src_l.ffn_gate_exps_b && src_l.ffn_up_exps_b) {
                        dst_l.swiglu_alpha = ptlf_encode_f64(1.702);
                        dst_l.swiglu_limit = ptlf_encode_f64(7.0);
                    }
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
                if (!ptlf_ext_ptlf_fwd_verify_layer(
                        dst_l.is_recr, dst_l.n_expert, dst_l.has_q_gate,
                        dst_l.laurel_l_raw.data != nullptr ? 1 : 0,
                        dst_l.out_scale != nullptr ? 1 : 0,
                        dst_l.kv_src_layer)) {
                    GGML_ABORT("[ptlf-verified] UNVERIFIED LAYER %d (arch=%s is_recr=%d n_expert=%d q_gate=%d laurel=%d out_scale=%d kv_src=%d): refusing unverified execution",
                        l, llm_arch_name(model.arch), dst_l.is_recr, dst_l.n_expert, dst_l.has_q_gate,
                        dst_l.laurel_l_raw.data != nullptr ? 1 : 0,
                        dst_l.out_scale != nullptr ? 1 : 0, dst_l.kv_src_layer);
                }
                if (dst_l.n_head_kv > 0) {
                    dst_l.kv_heads = (ptlf_radix_m7_head_t *) calloc((size_t) dst_l.n_head_kv, sizeof(ptlf_radix_m7_head_t));
                }
            }
            {
                int has_swa = 0;
                int has_per_layer_rope = 0;
                int has_nope = 0;
                for (int l = 0; l < pm->n_layer; ++l) {
                    if (model.hparams.is_swa(l)) has_swa = 1;
                    if (!model.hparams.has_rope(l)) has_nope = 1;
                    const int hd_l = model.hparams.n_embd_head_k(l) ? (int) model.hparams.n_embd_head_k(l) : pm->head_dim;
                    const int nr_l = model.hparams.n_rot(l) ? (int) model.hparams.n_rot(l) : hd_l;
                    if (hd_l != pm->head_dim || nr_l != pm->n_rot) has_per_layer_rope = 1;
                }
                if (!ptlf_ext_ptlf_fwd_verify_model(
                        pm->bpw_user, pm->n_layer, pm->n_embd, pm->n_ff,
                        pm->n_head, pm->n_head_kv, pm->head_dim, pm->n_rot, pm->n_vocab,
                        pm->n_altup > 1 ? 1 : 0,
                        pm->per_layer_tok_embd != nullptr ? 1 : 0,
                        has_swa, has_per_layer_rope, has_nope)) {
                    GGML_ABORT("[ptlf-verified] UNVERIFIED MODEL BOUNDARY (arch=%s bpw=%d n_layer=%d n_embd=%d n_ff=%d n_head=%d/%d hd=%d n_rot=%d altup=%d ple=%d swa=%d pl_rope=%d nope=%d): refusing unverified execution",
                        llm_arch_name(model.arch), pm->bpw_user, pm->n_layer, pm->n_embd, pm->n_ff,
                        pm->n_head, pm->n_head_kv, pm->head_dim, pm->n_rot,
                        pm->n_altup > 1 ? 1 : 0, pm->per_layer_tok_embd != nullptr ? 1 : 0,
                        has_swa, has_per_layer_rope, has_nope);
                }
            }
            if (pm->bpw_user > 0 && pm->n_layer > 0) {
                std::atomic<int> next_layer{0};
                unsigned hw = std::thread::hardware_concurrency();
                unsigned n_workers = hw > 0 ? hw : 1u;
                if ((int) n_workers > pm->n_layer) n_workers = (unsigned) pm->n_layer;
                auto pack_worker = [&]() {
                    for (;;) {
                        int l = next_layer.fetch_add(1, std::memory_order_relaxed);
                        if (l >= pm->n_layer) break;
                        const auto & src_l = model.layers[l];
                        ptlf_packed_layer_t & dst_l = pm->layers[l];
                        const ggml_tensor * wv_t = src_l.wv ? src_l.wv : src_l.wk;
                    if (dst_l.is_recr) {
                        if (src_l.wqkv_z) {
                            ptlf_pack_ggml_2d_gamma(pm->bpw_user, "attn_qkvz.weight", src_l.wqkv_z, dst_l.attn_norm, &dst_l.wqkv_z);
                        } else {
                            ptlf_pack_ggml_2d_gamma(pm->bpw_user, "attn_qkv.weight",  src_l.wqkv,      dst_l.attn_norm, &dst_l.wqkv);
                            ptlf_pack_ggml_2d_gamma(pm->bpw_user, "attn_gate.weight", src_l.wqkv_gate, dst_l.attn_norm, &dst_l.wqkv_gate);
                        }
                        if (src_l.ssm_beta_alpha_cat) {
                            ptlf_pack_ggml_2d_gamma(pm->bpw_user, "ssm_ba.weight", src_l.ssm_beta_alpha_cat, dst_l.attn_norm, &dst_l.ssm_ba);
                        } else {
                            ptlf_pack_ggml_2d_gamma(pm->bpw_user, "ssm_beta.weight",  src_l.ssm_beta,  dst_l.attn_norm, &dst_l.ssm_beta);
                            ptlf_pack_ggml_2d_gamma(pm->bpw_user, "ssm_alpha.weight", src_l.ssm_alpha, dst_l.attn_norm, &dst_l.ssm_alpha);
                        }
                        ptlf_pack_ggml_2d(pm->bpw_user, "ssm_out.weight", src_l.ssm_out, &dst_l.ssm_out);
                    } else {
                        ptlf_pack_ggml_2d_gamma(pm->bpw_user, "attn_q.weight", src_l.wq, dst_l.attn_norm, &dst_l.wq);
                        if (!dst_l.attn_q_norm && !dst_l.bq && !dst_l.has_q_gate && dst_l.attn_scale != PTLF_ONE16) {
                            dst_l.wq.s_T = p16_mul(dst_l.wq.s_T, dst_l.attn_scale);
                            dst_l.attn_scale = PTLF_ONE16;
                        }
                        if (dst_l.kv_src_layer < 0) {
                            ptlf_pack_ggml_2d_gamma(pm->bpw_user, "attn_k.weight", src_l.wk, dst_l.attn_norm, &dst_l.wk);
                            ptlf_pack_ggml_2d_gamma(pm->bpw_user, "attn_v.weight", wv_t,     dst_l.attn_norm, &dst_l.wv);
                        }
                        const int can_left_rot_wo = ptlf_ext_loader_can_left_rot(
                            has_ple_or_altup,
                            dst_l.attn_post_norm != nullptr ? 1 : 0,
                            dst_l.laurel_l_raw.data != nullptr ? 1 : 0,
                            dst_l.out_scale != nullptr ? 1 : 0,
                            (pm->n_embd % 32 == 0) ? 1 : 0);
                        if (can_left_rot_wo) {
                            ptlf_pack_ggml_2d_left_rot(pm->bpw_user, "attn_output.weight", src_l.wo, &dst_l.wo);
                        } else {
                            ptlf_pack_ggml_2d(pm->bpw_user, "attn_output.weight", src_l.wo, &dst_l.wo);
                        }
                    }
                    if (dst_l.n_expert > 0) {
                        const uint16_t * moe_norm = dst_l.ffn_pre_norm_2 ? dst_l.ffn_pre_norm_2 : dst_l.ffn_norm;
                        const int32_t rg_sel = ptlf_ext_loader_router_gamma_sel(
                            dst_l.moe_pre_attn_router != 0 ? 1 : 0,
                            dst_l.ffn_gate_inp_s != nullptr ? 1 : 0,
                            dst_l.ffn_pre_norm_2 != nullptr ? 1 : 0);
                        const uint16_t * router_gamma =
                            (rg_sel == 3) ? dst_l.ffn_gate_inp_s :
                            (rg_sel == 2) ? dst_l.ffn_pre_norm_2 :
                            (rg_sel == 1) ? dst_l.ffn_norm : nullptr;
                        ptlf_pack_ggml_2d_gamma(pm->bpw_user, "ffn_gate_inp.weight", src_l.ffn_gate_inp, router_gamma, &dst_l.ffn_gate_inp);
                        ptlf_pack_ggml_3d_gamma(pm->bpw_user, "ffn_gate_exps.weight", src_l.ffn_gate_exps, moe_norm, &dst_l.w_gate_exps);
                        ptlf_pack_ggml_3d_gamma(pm->bpw_user, "ffn_up_exps.weight",   src_l.ffn_up_exps,   moe_norm, &dst_l.w_up_exps);
                        ptlf_pack_ggml_3d_gamma(pm->bpw_user, "ffn_down_exps.weight", src_l.ffn_down_exps, nullptr,  &dst_l.w_down_exps);
                        if (src_l.ffn_gate && src_l.ffn_up && src_l.ffn_down) {
                            ptlf_pack_ggml_2d_gamma(pm->bpw_user, "ffn_gate.weight", src_l.ffn_gate, dst_l.ffn_norm, &dst_l.w_gate);
                            ptlf_pack_ggml_2d_gamma(pm->bpw_user, "ffn_up.weight",   src_l.ffn_up,   dst_l.ffn_norm, &dst_l.w_up);
                            ptlf_pack_ggml_2d(pm->bpw_user, "ffn_down.weight", src_l.ffn_down, &dst_l.w_down);
                        }
                        if (src_l.ffn_gate_shexp && src_l.ffn_up_shexp && src_l.ffn_down_shexp) {
                            ptlf_pack_ggml_2d_gamma(pm->bpw_user, "ffn_gate_shexp.weight", src_l.ffn_gate_shexp, dst_l.ffn_norm, &dst_l.w_gate_shexp);
                            ptlf_pack_ggml_2d_gamma(pm->bpw_user, "ffn_up_shexp.weight",   src_l.ffn_up_shexp,   dst_l.ffn_norm, &dst_l.w_up_shexp);
                            ptlf_pack_ggml_2d(pm->bpw_user, "ffn_down_shexp.weight", src_l.ffn_down_shexp, &dst_l.w_down_shexp);
                        }
                    } else {
                        ptlf_pack_ggml_2d_gamma(pm->bpw_user, "ffn_gate.weight", src_l.ffn_gate, dst_l.ffn_norm, &dst_l.w_gate);
                        ptlf_pack_ggml_2d_gamma(pm->bpw_user, "ffn_up.weight",   src_l.ffn_up,   dst_l.ffn_norm, &dst_l.w_up);
                        const int can_left_rot_down = ptlf_ext_loader_can_left_rot(
                            has_ple_or_altup,
                            dst_l.ffn_post_norm != nullptr ? 1 : 0,
                            dst_l.laurel_l_raw.data != nullptr ? 1 : 0,
                            dst_l.out_scale != nullptr ? 1 : 0,
                            (pm->n_embd % 32 == 0) ? 1 : 0);
                        if (can_left_rot_down) {
                            ptlf_pack_ggml_2d_left_rot(pm->bpw_user, "ffn_down.weight", src_l.ffn_down, &dst_l.w_down);
                        } else {
                            ptlf_pack_ggml_2d(pm->bpw_user, "ffn_down.weight", src_l.ffn_down, &dst_l.w_down);
                        }
                    }
                    if (src_l.laurel_l && src_l.laurel_r) {
                        ptlf_pack_ggml_2d(pm->bpw_user, "laurel_l.weight", src_l.laurel_l, &dst_l.laurel_l);
                        ptlf_pack_ggml_2d(pm->bpw_user, "laurel_r.weight", src_l.laurel_r, &dst_l.laurel_r);
                    }
                    if (src_l.per_layer_inp_gate && src_l.per_layer_proj) {
                        ptlf_pack_ggml_2d(pm->bpw_user, "per_layer_inp_gate.weight", src_l.per_layer_inp_gate, &dst_l.per_layer_inp_gate);
                        ptlf_pack_ggml_2d(pm->bpw_user, "per_layer_proj.weight",     src_l.per_layer_proj,     &dst_l.per_layer_proj);
                    }
                    if (src_l.altup_router) {
                        ptlf_pack_ggml_2d(pm->bpw_user, "altup_router.weight",       src_l.altup_router,       &dst_l.altup_router);
                        ptlf_pack_ggml_2d(pm->bpw_user, "altup_predict_coef.weight", src_l.altup_predict_coef, &dst_l.altup_predict_coef);
                        ptlf_pack_ggml_2d(pm->bpw_user, "altup_correct_coef.weight", src_l.altup_correct_coef, &dst_l.altup_correct_coef);
                    }
                    // Release 16-bit source weight pages from RSS once this layer is packed
                    if (dst_l.is_recr) {
                        ptlf_release_tensor_rss(src_l.wqkv_z,             model.tok_embd);
                        ptlf_release_tensor_rss(src_l.wqkv,               model.tok_embd);
                        ptlf_release_tensor_rss(src_l.wqkv_gate,          model.tok_embd);
                        ptlf_release_tensor_rss(src_l.ssm_beta_alpha_cat, model.tok_embd);
                        ptlf_release_tensor_rss(src_l.ssm_beta,           model.tok_embd);
                        ptlf_release_tensor_rss(src_l.ssm_alpha,          model.tok_embd);
                        ptlf_release_tensor_rss(src_l.ssm_out,            model.tok_embd);
                    } else {
                        ptlf_release_tensor_rss(src_l.wq, model.tok_embd);
                        if (dst_l.kv_src_layer < 0) {
                            ptlf_release_tensor_rss(src_l.wk, model.tok_embd);
                            if (wv_t != src_l.wk) ptlf_release_tensor_rss(wv_t, model.tok_embd);
                        }
                        ptlf_release_tensor_rss(src_l.wo, model.tok_embd);
                    }
                    if (dst_l.n_expert > 0) {
                        ptlf_release_tensor_rss(src_l.ffn_gate_inp,   model.tok_embd);
                        ptlf_release_tensor_rss(src_l.ffn_gate_exps,  model.tok_embd);
                        ptlf_release_tensor_rss(src_l.ffn_up_exps,    model.tok_embd);
                        ptlf_release_tensor_rss(src_l.ffn_down_exps,  model.tok_embd);
                        ptlf_release_tensor_rss(src_l.ffn_gate,       model.tok_embd);
                        ptlf_release_tensor_rss(src_l.ffn_up,         model.tok_embd);
                        ptlf_release_tensor_rss(src_l.ffn_down,       model.tok_embd);
                        ptlf_release_tensor_rss(src_l.ffn_gate_shexp, model.tok_embd);
                        ptlf_release_tensor_rss(src_l.ffn_up_shexp,   model.tok_embd);
                        ptlf_release_tensor_rss(src_l.ffn_down_shexp, model.tok_embd);
                    } else {
                        ptlf_release_tensor_rss(src_l.ffn_gate, model.tok_embd);
                        ptlf_release_tensor_rss(src_l.ffn_up,   model.tok_embd);
                        ptlf_release_tensor_rss(src_l.ffn_down, model.tok_embd);
                    }
                    }
                };
                std::vector<std::thread> workers;
                workers.reserve(n_workers > 1 ? n_workers - 1 : 0);
                for (unsigned w = 1; w < n_workers; ++w) {
                    workers.emplace_back(pack_worker);
                }
                pack_worker();
                for (auto & th : workers) th.join();
            }
            reg[&model] = pm;
            {
                int ov_diff = 0;
                int ov_ora_ref = 0;
                int ov_ora_kf = 0;
                const int32_t diff_blk = ptlf_diffusion_resolve_block_len(opt.diffusion_blk, &ov_diff);
                const int32_t ora_ref  = ptlf_oracle_resolve_refresh(opt.oracle_refresh, &ov_ora_ref);
                const int32_t ora_kf   = ptlf_oracle_resolve_kfrac_q8(opt.oracle_kfrac_q8, &ov_ora_kf);
                const int any_override = ov_bpw || ov_diff || ov_ora_ref || ov_ora_kf || ov_tg_staged;
                if (ov_bpw) {
                    std::fprintf(stderr, "[ptlf-config] OVERRIDDEN PTLF_BPW=%d (optimal=%d)\n", pm->bpw_user, opt.bpw);
                }
                if (ov_diff) {
                    std::fprintf(stderr, "[ptlf-config] OVERRIDDEN PTLF_DIFFUSION=%d (optimal=%d)\n", diff_blk, opt.diffusion_blk);
                }
                if (ov_ora_ref) {
                    std::fprintf(stderr, "[ptlf-config] OVERRIDDEN PTLF_ORACLE_REFRESH=%d (optimal=%d)\n", ora_ref, opt.oracle_refresh);
                }
                if (ov_ora_kf) {
                    std::fprintf(stderr, "[ptlf-config] OVERRIDDEN PTLF_ORACLE_KFRAC_Q8=%d (optimal=%d)\n", ora_kf, opt.oracle_kfrac_q8);
                }
                if (ov_tg_staged) {
                    std::fprintf(stderr, "[ptlf-config] OVERRIDDEN PTLF_TG_STAGED=%d (optimal=%d)\n", tg_staged_val, opt.tg_staged);
                }
                std::fprintf(stderr,
                    "[ptlf-config] arch=%s status=%s bpw=%d diffusion=%d oracle_refresh=%d oracle_kfrac_q8=%d tg_staged=%d\n",
                    llm_arch_name(model.arch),
                    any_override ? "OVERRIDDEN" : "optimal",
                    pm->bpw_user, diff_blk, ora_ref, ora_kf, tg_staged_val);
                if (diff_blk > 0 || ora_ref > 0) {
                    if (pm->output_w.raw_i8 != nullptr && pm->output_w.w_rel != nullptr) {
                        if (ptlf_oracle_pack_m7_i8_ex(pm->output_w.raw_i8, pm->output_w.w_rel,
                                                      pm->output_w.row_r_bias,
                                                      pm->output_w.n_rows, pm->output_w.n_rows4,
                                                      pm->output_w.n_cols, PTLF_ORACLE_ROLE_HEAD,
                                                      &pm->lmhead_oracle)) {
                            ptlf_oracle_batch_cache_init(&pm->lmhead_oracle_cache, 256u,
                                                         pm->output_w.n_rows, ora_ref > 0 ? ora_ref : ptlf_ext_oracle_default_refresh());
                            pm->lmhead_oracle_ready = 1;
                            std::fprintf(stderr,
                                "[ptlf-oracle] LIVE rotated-m7 LMHEAD %zux%zu (%zu blks/row, lmhead=%dbpw, peel=%dbpw, top_k=%zu, refresh=%d)\n",
                                pm->lmhead_oracle.n_rows, pm->lmhead_oracle.n_cols, pm->lmhead_oracle.nb,
                                (int) ptlf_ext_oracle_lmhead_verify_bpw(),
                                (int) ptlf_ext_oracle_peel_bpw(),
                                pm->lmhead_oracle_cache.k_budget,
                                pm->lmhead_oracle_cache.refresh_period);
                        }
                    }
                    if (diff_blk > 0) {
                        std::fprintf(stderr, "[ptlf-diffusion] causal block_len=%d active on PTLF16 causal attention%s\n",
                            diff_blk, ov_diff ? " (OVERRIDDEN)" : " (optimal)");
                    }
                }
            }
        } else {
            pm = it->second;
        }
    }
    return pm;
}

class llm_graph_input_ptlf_seq : public llm_graph_input_i {
public:
    explicit llm_graph_input_ptlf_seq(ptlf_packed_model_t * pm, int32_t default_diff_blk) : pm(pm) {
        diff_blk = ptlf_diffusion_resolve_block_len(default_diff_blk, nullptr);
        if (diff_blk > 0) {
            ptlf_diff_block_init(&diff_st, diff_blk, 0);
        }
    }

    void set_input(const llama_ubatch * ubatch) override {
        const size_t n = (size_t) ubatch->n_tokens;
        seq_ids.resize(n);
        for (size_t i = 0; i < n; ++i) {
            seq_ids[i] = (ubatch->seq_id && ubatch->seq_id[i]) ? (int32_t) ubatch->seq_id[i][0] : 0;
        }
        for (int l = 0; l < pm->n_layer; ++l) {
            pm->layers[l].cur_seq_ids = seq_ids.data();
        }
        if (diff_blk > 0 && ubatch->token) {
            if (n == 1) {
                int32_t tok = (int32_t) ubatch->token[0];
                if (ptlf_ext_ptlf_diff_should_reset_block(diff_st.n_committed, diff_st.block_len) != 0) {
                    ptlf_diff_block_init(&diff_st, diff_blk, tok);
                }
                ptlf_diff_block_step_verify(&diff_st, &tok, 1);
            } else {
                ptlf_diff_block_init(&diff_st, diff_blk, (int32_t) ubatch->token[n - 1]);
            }
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        (void) params;
        return true;
    }

private:
    ptlf_packed_model_t * pm;
    std::vector<int32_t> seq_ids;
    int32_t diff_blk = 0;
    ptlf_diff_block_state_t diff_st = {};
};

ggml_cgraph * ptlf_try_build_graph(const llama_model & model, const llm_graph_params & params) {
    ptlf_packed_model_t * pm = (ptlf_packed_model_t *) ptlf_get_or_init_packed_model(model);
    if (!pm) {
        return nullptr;
    }

    const int non_causal = params.cparams.causal_attn ? 0 : 1;
    for (int l = 0; l < pm->n_layer; ++l) {
        pm->layers[l].non_causal = non_causal;
    }

    auto llm = std::make_unique<llm_graph_context>(params);
    auto inp_tok = std::make_unique<llm_graph_input_embd>(pm->n_embd);
    ggml_tensor * t_tokens = ggml_new_tensor_1d(llm->ctx0, GGML_TYPE_I32, llm->n_tokens);
    ggml_set_input(t_tokens);
    inp_tok->tokens = t_tokens;
    llm->res->add_input(std::move(inp_tok));
    const ptlf_opt_settings_t opt = ptlf_model_opt_settings(model);
    llm->res->add_input(std::make_unique<llm_graph_input_ptlf_seq>(pm, opt.diffusion_blk));
    ggml_tensor * t_pos = llm->build_inp_pos();
    ggml_tensor * t_out_ids = llm->build_inp_out_ids();
    if (!ptlf_ext_ptlf_fwd_bpw_verified(pm->bpw_user)) {
        GGML_ABORT("[ptlf-verified] UNVERIFIED bpw=%d: native p16 graph deleted; refusing unverified execution", pm->bpw_user);
    }
    llm->res->t_logits = ptlf_llama_build_graph(llm->ctx0, pm, t_tokens, t_pos, t_out_ids, llm->n_tokens, llm->n_outputs);
    llm->build_logits();
    llm->res->set_outputs(params);
    return llm->res->get_gf();
}
