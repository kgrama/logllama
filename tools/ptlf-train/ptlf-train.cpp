// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF.
#include "llama.h"
#include "gguf.h"
#include "ptlf_load.h"
#ifdef _OPENMP
#include <omp.h>
#endif
#include "ptlf_train.h"

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

static long long mllog_time_ms() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
}

static void mllog_event(int enabled, const char * key, const char * val_json, const char * meta_json = "{}") {
    if (!enabled) return;
    printf(":::MLLOG {\"namespace\": \"\", \"time_ms\": %lld, \"event_type\": \"POINT_IN_TIME\", \"key\": \"%s\", \"value\": %s, \"metadata\": %s}\n",
           mllog_time_ms(), key, val_json, meta_json);
    fflush(stdout);
}

static int ptlf_make_buf_writable(const void * ptr, size_t n_bytes) {
    if (!ptr || n_bytes == 0) return 1;
#if defined(__unix__) || defined(__APPLE__)
    long ps = sysconf(_SC_PAGESIZE);
    if (ps <= 0) return 0;
    uintptr_t page  = (uintptr_t) ps;
    uintptr_t addr  = (uintptr_t) ptr;
    uintptr_t start = addr & ~(page - 1);
    uintptr_t end   = (addr + n_bytes + page - 1) & ~(page - 1);
    return mprotect((void *) start, (size_t) (end - start), PROT_READ | PROT_WRITE) == 0 ? 1 : 0;
#else
    (void) ptr; (void) n_bytes;
    return 0;
#endif
}

static int ptlf_make_model_writable(const ptlf_packed_model_t * pm) {
    if (!ptlf_make_buf_writable(pm->tok_embd, (size_t) pm->n_vocab * (size_t) pm->n_embd * sizeof(uint16_t))) return 0;
    if (!ptlf_make_buf_writable(pm->output_norm, (size_t) pm->n_embd * sizeof(uint16_t))) return 0;
    if (!ptlf_make_buf_writable(pm->output_w_raw.data, pm->output_w_raw.n_rows * pm->output_w_raw.n_cols * sizeof(uint16_t))) return 0;
    for (int l = 0; l < pm->n_layer; ++l) {
        const ptlf_packed_layer_t * s = &pm->layers[l];
        if (!ptlf_make_buf_writable(s->attn_norm,       (size_t) pm->n_embd * sizeof(uint16_t))) return 0;
        if (!ptlf_make_buf_writable(s->attn_q_norm,     (size_t) pm->head_dim * sizeof(uint16_t))) return 0;
        if (!ptlf_make_buf_writable(s->attn_k_norm,     (size_t) pm->head_dim * sizeof(uint16_t))) return 0;
        if (!ptlf_make_buf_writable(s->wq_raw.data,     s->wq_raw.n_rows * s->wq_raw.n_cols * sizeof(uint16_t))) return 0;
        if (!ptlf_make_buf_writable(s->wk_raw.data,     s->wk_raw.n_rows * s->wk_raw.n_cols * sizeof(uint16_t))) return 0;
        if (!ptlf_make_buf_writable(s->wv_raw.data,     s->wv_raw.n_rows * s->wv_raw.n_cols * sizeof(uint16_t))) return 0;
        if (!ptlf_make_buf_writable(s->wo_raw.data,     s->wo_raw.n_rows * s->wo_raw.n_cols * sizeof(uint16_t))) return 0;
        if (!ptlf_make_buf_writable(s->bq,              s->wq_raw.n_rows * sizeof(uint16_t))) return 0;
        if (!ptlf_make_buf_writable(s->bk,              s->wk_raw.n_rows * sizeof(uint16_t))) return 0;
        if (!ptlf_make_buf_writable(s->bv,              s->wv_raw.n_rows * sizeof(uint16_t))) return 0;
        if (!ptlf_make_buf_writable(s->ffn_norm,        (size_t) pm->n_embd * sizeof(uint16_t))) return 0;
        if (!ptlf_make_buf_writable(s->w_gate_raw.data, s->w_gate_raw.n_rows * s->w_gate_raw.n_cols * sizeof(uint16_t))) return 0;
        if (!ptlf_make_buf_writable(s->w_up_raw.data,   s->w_up_raw.n_rows   * s->w_up_raw.n_cols   * sizeof(uint16_t))) return 0;
        if (!ptlf_make_buf_writable(s->w_down_raw.data, s->w_down_raw.n_rows * s->w_down_raw.n_cols * sizeof(uint16_t))) return 0;
    }
    return 1;
}

static void print_usage(const char * prog) {
    fprintf(stderr, "Usage: %s -m <model.gguf> -f <train.txt> [--eval-file <val.txt>] [--eval-every N] [--eval-batches N] [--target-loss F] [--save-out <out.gguf>] [--altup] [--altup-out <altup.gguf>] [--altup-streams N] [--window N] [--radix-kv] [--mllog] [--steps N] [--seq N] [--token-offset N] [--lr F] [--delta-r N] [--wd F] [--opt adamw|sgd|rung] [--repeat] [-t N]\n", prog);
}

static int ptlf_write_param_to_gguf(FILE * fp, struct gguf_context * gctx, size_t data_off, const char * name, const ptlf_train_param_t * p, std::vector<uint16_t> & row_buf) {
    if (!p || !p->w || p->n == 0) return 1;
    const int64_t tid = gguf_find_tensor(gctx, name);
    if (tid < 0) return 1;
    const enum ggml_type ttype = gguf_get_tensor_type(gctx, tid);
    const size_t off = data_off + gguf_get_tensor_offset(gctx, tid);
    if (fseeko(fp, (off_t) off, SEEK_SET) != 0) return 0;
    if (ttype == GGML_TYPE_F32) {
        std::vector<float> fbuf;
        if (!p->rotated || p->n_cols == 0) {
            fbuf.resize(p->n);
            for (size_t i = 0; i < p->n; ++i) {
                fbuf[i] = ptlf16_decode_f32_once(p->w[i]);
            }
            return fwrite(fbuf.data(), sizeof(float), p->n, fp) == p->n ? 1 : 0;
        }
        if (row_buf.size() < p->n_cols) row_buf.resize(p->n_cols);
        fbuf.resize(p->n_cols);
        for (size_t r = 0; r < p->n_rows; ++r) {
            ptlf_had32_inv_row(row_buf.data(), p->w + r * p->n_cols, p->n_cols);
            for (size_t c = 0; c < p->n_cols; ++c) {
                fbuf[c] = ptlf16_decode_f32_once(row_buf[c]);
            }
            if (fwrite(fbuf.data(), sizeof(float), p->n_cols, fp) != p->n_cols) return 0;
        }
        return 1;
    }
    if (!p->rotated || p->n_cols == 0) {
        return fwrite(p->w, sizeof(uint16_t), p->n, fp) == p->n ? 1 : 0;
    }
    if (row_buf.size() < p->n_cols) row_buf.resize(p->n_cols);
    for (size_t r = 0; r < p->n_rows; ++r) {
        ptlf_had32_inv_row(row_buf.data(), p->w + r * p->n_cols, p->n_cols);
        if (fwrite(row_buf.data(), sizeof(uint16_t), p->n_cols, fp) != p->n_cols) return 0;
    }
    return 1;
}

static int ptlf_save_checkpoint_gguf(const char * src_path, const char * dst_path, const ptlf_train_model_t * tm) {
    if (!src_path || !dst_path || !tm) return 0;
    if (strcmp(src_path, dst_path) != 0) {
        FILE * fin = fopen(src_path, "rb");
        if (!fin) return 0;
        FILE * fout = fopen(dst_path, "wb");
        if (!fout) { fclose(fin); return 0; }
        std::vector<char> buf(16 * 1024 * 1024);
        size_t nr = 0;
        while ((nr = fread(buf.data(), 1, buf.size(), fin)) > 0) {
            if (fwrite(buf.data(), 1, nr, fout) != nr) {
                fclose(fin); fclose(fout); return 0;
            }
        }
        fclose(fin);
        fclose(fout);
    }

    struct gguf_init_params gp = { /*no_alloc=*/ true, /*ctx=*/ nullptr };
    struct gguf_context * gctx = gguf_init_from_file(dst_path, gp);
    if (!gctx) return 0;
    const size_t data_off = gguf_get_data_offset(gctx);

    FILE * fp = fopen(dst_path, "r+b");
    if (!fp) { gguf_free(gctx); return 0; }

    std::vector<uint16_t> row_buf;
    int ok = 1;
    ok &= ptlf_write_param_to_gguf(fp, gctx, data_off, "token_embd.weight",  &tm->tok_embd,    row_buf);
    ok &= ptlf_write_param_to_gguf(fp, gctx, data_off, "output_norm.weight", &tm->output_norm, row_buf);
    if (!tm->tied_out) {
        ok &= ptlf_write_param_to_gguf(fp, gctx, data_off, "output.weight",  &tm->output_w,    row_buf);
    }

    char tname[128];
    for (int l = 0; l < tm->n_layer && ok; ++l) {
        const ptlf_train_layer_t * ly = &tm->layers[l];
        auto save_l = [&](const char * suffix, const ptlf_train_param_t * p) {
            snprintf(tname, sizeof(tname), "blk.%d.%s", l, suffix);
            return ptlf_write_param_to_gguf(fp, gctx, data_off, tname, p, row_buf);
        };
        ok &= save_l("attn_norm.weight",       &ly->attn_norm);
        ok &= save_l("attn_q_norm.weight",     &ly->attn_q_norm);
        ok &= save_l("attn_k_norm.weight",     &ly->attn_k_norm);
        ok &= save_l("attn_q.weight",          &ly->wq);
        ok &= save_l("attn_k.weight",          &ly->wk);
        ok &= save_l("attn_v.weight",          &ly->wv);
        ok &= save_l("attn_output.weight",     &ly->wo);
        ok &= save_l("attn_q.bias",            &ly->bq);
        ok &= save_l("attn_k.bias",            &ly->bk);
        ok &= save_l("attn_v.bias",            &ly->bv);
        ok &= save_l("ffn_norm.weight",        &ly->ffn_norm);
        ok &= save_l("ffn_gate.weight",        &ly->w_gate);
        ok &= save_l("ffn_up.weight",          &ly->w_up);
        ok &= save_l("ffn_down.weight",        &ly->w_down);
        ok &= save_l("ffn_gate_inp.weight",    &ly->ffn_gate_inp);
        ok &= save_l("ffn_gate_inp.bias",      &ly->ffn_gate_inp_b);
        ok &= save_l("ffn_gate_exps.weight",   &ly->w_gate_exps);
        ok &= save_l("ffn_up_exps.weight",     &ly->w_up_exps);
        ok &= save_l("ffn_down_exps.weight",   &ly->w_down_exps);
        ok &= save_l("ffn_gate_exps.bias",     &ly->w_gate_exps_b);
        ok &= save_l("ffn_up_exps.bias",       &ly->w_up_exps_b);
        ok &= save_l("ffn_down_exps.bias",     &ly->w_down_exps_b);
        ok &= save_l("ffn_gate_shexp.weight",  &ly->w_gate_shexp);
        ok &= save_l("ffn_up_shexp.weight",    &ly->w_up_shexp);
        ok &= save_l("ffn_down_shexp.weight",  &ly->w_down_shexp);
        ok &= save_l("attn_qkv.weight",        &ly->wqkv);
        ok &= save_l("attn_gate.weight",       &ly->wqkv_gate);
        ok &= save_l("ssm_beta.weight",        &ly->ssm_beta);
        ok &= save_l("ssm_alpha.weight",       &ly->ssm_alpha);
        ok &= save_l("ssm_ba.weight",          &ly->ssm_ba);
        ok &= save_l("ssm_out.weight",         &ly->ssm_out);
    }

    fclose(fp);
    gguf_free(gctx);
    return ok;
}

static bool ptlf_write_zero_pad(FILE * fp, size_t nbytes) {
    static const uint8_t zeros[4096] = {0};
    while (nbytes > 0) {
        const size_t chunk = nbytes < sizeof(zeros) ? nbytes : sizeof(zeros);
        if (fwrite(zeros, 1, chunk, fp) != chunk) return false;
        nbytes -= chunk;
    }
    return true;
}

static int ptlf_save_altup_checkpoint_gguf(
        const char * src_path,
        const char * dst_path,
        const ptlf_train_model_t * tm,
        int n_altup_req,
        int converged,
        int steps_done,
        size_t tokens_done,
        float target_loss,
        float final_loss,
        uint64_t seed) {
    if (!src_path || !dst_path || !tm) return 0;

    // First stage updated base weights into a temp copy so all trained params are canonical PTLF16.
    const std::string tmp_base = std::string(dst_path) + ".base.tmp";
    if (!ptlf_save_checkpoint_gguf(src_path, tmp_base.c_str(), tm)) {
        remove(tmp_base.c_str());
        return 0;
    }

    struct ggml_context * src_mctx = nullptr;
    struct gguf_init_params gp = { /*no_alloc=*/ true, /*ctx=*/ &src_mctx };
    struct gguf_context * src_gctx = gguf_init_from_file(tmp_base.c_str(), gp);
    if (!src_gctx || !src_mctx) {
        if (src_gctx) gguf_free(src_gctx);
        if (src_mctx) ggml_free(src_mctx);
        remove(tmp_base.c_str());
        return 0;
    }

    const int32_t n_altup = ptlf_ext_altup_ckpt_clamp_streams((int32_t) n_altup_req);
    const int32_t i_act   = ptlf_ext_altup_ckpt_active_idx();
    const int64_t n_embd  = (int64_t) tm->n_embd;
    const int     n_layer = (int) tm->n_layer;
    const int64_t n_src_t = gguf_get_n_tensors(src_gctx);
    const size_t  src_data_off = gguf_get_data_offset(src_gctx);

    struct gguf_context * dst_gctx = gguf_init_empty();
    gguf_set_kv(dst_gctx, src_gctx);

    std::string arch = "llama";
    const int64_t arch_kid = gguf_find_key(src_gctx, "general.architecture");
    if (arch_kid >= 0 && gguf_get_kv_type(src_gctx, arch_kid) == GGUF_TYPE_STRING) {
        arch = gguf_get_val_str(src_gctx, arch_kid);
    }
    gguf_set_val_u32(dst_gctx, (arch + ".altup.num_inputs").c_str(), (uint32_t) n_altup);
    gguf_set_val_u32(dst_gctx, (arch + ".altup.active_idx").c_str(), (uint32_t) i_act);
    gguf_set_val_bool(dst_gctx, "ptlf.altup.session_converged", converged != 0);
    gguf_set_val_u32(dst_gctx, "ptlf.altup.steps_done", (uint32_t) steps_done);
    gguf_set_val_u64(dst_gctx, "ptlf.altup.tokens_processed", (uint64_t) tokens_done);
    gguf_set_val_f32(dst_gctx, "ptlf.altup.target_loss", target_loss);
    gguf_set_val_f32(dst_gctx, "ptlf.altup.final_loss", final_loss);
    gguf_set_val_u64(dst_gctx, "ptlf.altup.seed", seed);

    struct altup_synth_t {
        std::string name;
        int kind; // 0=proj_3d, 1=norm_1d, 2=predict_2d, 3=correct_2d, 4=router_2d
        int n_dims;
        int64_t ne[4];
    };
    std::vector<altup_synth_t> synth;
    auto maybe_add = [&](const std::string & name, int kind, int n_dims, int64_t d0, int64_t d1, int64_t d2) {
        if (gguf_find_tensor(src_gctx, name.c_str()) < 0) {
            synth.push_back({ name, kind, n_dims, { d0, d1, d2, 1 } });
        }
    };
    maybe_add("altup_proj.weight",        0, 3, n_embd, n_embd, (int64_t)(n_altup - 1));
    maybe_add("altup_unembd_proj.weight", 0, 3, n_embd, n_embd, (int64_t)(n_altup - 1));
    char tbuf[128];
    for (int l = 0; l < n_layer; ++l) {
        snprintf(tbuf, sizeof(tbuf), "blk.%d.altup_router.weight", l);
        maybe_add(tbuf, 4, 2, n_embd, (int64_t) n_altup, 1);
        snprintf(tbuf, sizeof(tbuf), "blk.%d.altup_router_norm.weight", l);
        maybe_add(tbuf, 1, 1, n_embd, 1, 1);
        snprintf(tbuf, sizeof(tbuf), "blk.%d.altup_predict_coef.weight", l);
        maybe_add(tbuf, 2, 2, (int64_t) n_altup, (int64_t)(n_altup * n_altup), 1);
        snprintf(tbuf, sizeof(tbuf), "blk.%d.altup_correct_coef.weight", l);
        maybe_add(tbuf, 3, 2, (int64_t) n_altup, (int64_t) n_altup, 1);
        snprintf(tbuf, sizeof(tbuf), "blk.%d.altup_correct_scale.weight", l);
        maybe_add(tbuf, 1, 1, n_embd, 1, 1);
    }

    const size_t meta_mem = ((size_t) n_src_t + synth.size() + 16u) * ggml_tensor_overhead();
    struct ggml_init_params mp = { meta_mem, nullptr, /*no_alloc=*/ true };
    struct ggml_context * dst_mctx = ggml_init(mp);
    if (!dst_mctx) {
        gguf_free(dst_gctx); gguf_free(src_gctx); ggml_free(src_mctx);
        remove(tmp_base.c_str());
        return 0;
    }

    for (int64_t i = 0; i < n_src_t; ++i) {
        const char * name = gguf_get_tensor_name(src_gctx, i);
        struct ggml_tensor * st = ggml_get_tensor(src_mctx, name);
        struct ggml_tensor * dt = ggml_new_tensor(dst_mctx, st->type, ggml_n_dims(st), st->ne);
        ggml_set_name(dt, name);
        gguf_add_tensor(dst_gctx, dt);
    }
    for (const auto & s : synth) {
        struct ggml_tensor * dt = ggml_new_tensor(dst_mctx, GGML_TYPE_PTLF16, s.n_dims, s.ne);
        ggml_set_name(dt, s.name.c_str());
        gguf_add_tensor(dst_gctx, dt);
    }

    FILE * fin = fopen(tmp_base.c_str(), "rb");
    FILE * fout = fopen(dst_path, "wb");
    if (!fin || !fout) {
        if (fin) fclose(fin);
        if (fout) fclose(fout);
        ggml_free(dst_mctx); gguf_free(dst_gctx); gguf_free(src_gctx); ggml_free(src_mctx);
        remove(tmp_base.c_str());
        return 0;
    }

    const size_t meta_size = gguf_get_meta_size(dst_gctx);
    const size_t dst_align = gguf_get_alignment(dst_gctx);
    std::vector<uint8_t> meta_buf(meta_size);
    gguf_get_meta_data(dst_gctx, meta_buf.data());

    int ok = (fwrite(meta_buf.data(), 1, meta_size, fout) == meta_size) ? 1 : 0;
    size_t cur_off = meta_size;
    std::vector<uint8_t> copy_buf(4u * 1024u * 1024u);

    for (int64_t i = 0; i < n_src_t && ok; ++i) {
        const size_t target_off = meta_size + gguf_get_tensor_offset(dst_gctx, i);
        if (target_off > cur_off) {
            if (!ptlf_write_zero_pad(fout, target_off - cur_off)) { ok = 0; break; }
            cur_off = target_off;
        }
        const char * name = gguf_get_tensor_name(src_gctx, i);
        struct ggml_tensor * st = ggml_get_tensor(src_mctx, name);
        const size_t nbytes = ggml_nbytes(st);
        const size_t src_off = src_data_off + gguf_get_tensor_offset(src_gctx, i);
        if (fseeko(fin, (off_t) src_off, SEEK_SET) != 0) { ok = 0; break; }
        size_t rem = nbytes;
        while (rem > 0) {
            const size_t chunk = rem < copy_buf.size() ? rem : copy_buf.size();
            if (fread(copy_buf.data(), 1, chunk, fin) != chunk ||
                fwrite(copy_buf.data(), 1, chunk, fout) != chunk) {
                ok = 0;
                break;
            }
            rem -= chunk;
        }
        cur_off += nbytes;
    }

    std::vector<uint16_t> synth_buf;
    for (size_t si = 0; si < synth.size() && ok; ++si) {
        const auto & s = synth[si];
        const int64_t tid = n_src_t + (int64_t) si;
        const size_t target_off = meta_size + gguf_get_tensor_offset(dst_gctx, tid);
        if (target_off > cur_off) {
            if (!ptlf_write_zero_pad(fout, target_off - cur_off)) { ok = 0; break; }
            cur_off = target_off;
        }
        const size_t nelem = (size_t) (s.ne[0] * s.ne[1] * s.ne[2] * s.ne[3]);
        synth_buf.resize(nelem);
        if (s.kind == 0) {
            const int64_t d = s.ne[0];
            const int64_t ns = s.ne[2];
            for (int64_t st_i = 0; st_i < ns; ++st_i) {
                for (int64_t r = 0; r < d; ++r) {
                    for (int64_t c = 0; c < d; ++c) {
                        synth_buf[(size_t)((st_i * d + r) * d + c)] = (uint16_t) ptlf_ext_altup_ckpt_proj_elem((int32_t) r, (int32_t) c);
                    }
                }
            }
        } else if (s.kind == 1) {
            const uint16_t v = (uint16_t) ptlf_ext_altup_ckpt_norm_val();
            std::fill(synth_buf.begin(), synth_buf.end(), v);
        } else if (s.kind == 2) {
            const uint16_t v = (uint16_t) ptlf_ext_altup_ckpt_predict_coef_val();
            std::fill(synth_buf.begin(), synth_buf.end(), v);
        } else if (s.kind == 3) {
            const uint16_t v = (uint16_t) ptlf_ext_altup_ckpt_correct_coef_val();
            std::fill(synth_buf.begin(), synth_buf.end(), v);
        } else {
            const uint16_t v = (uint16_t) ptlf_ext_altup_ckpt_router_val();
            std::fill(synth_buf.begin(), synth_buf.end(), v);
        }
        if (fwrite(synth_buf.data(), sizeof(uint16_t), nelem, fout) != nelem) {
            ok = 0;
            break;
        }
        cur_off += nelem * sizeof(uint16_t);
    }

    if (ok) {
        const size_t final_pad = GGML_PAD(cur_off, dst_align) - cur_off;
        if (final_pad > 0 && !ptlf_write_zero_pad(fout, final_pad)) ok = 0;
    }

    fclose(fout);
    fclose(fin);
    ggml_free(dst_mctx);
    gguf_free(dst_gctx);
    gguf_free(src_gctx);
    ggml_free(src_mctx);
    remove(tmp_base.c_str());
    return ok;
}

int main(int argc, char ** argv) {
    std::string model_path;
    std::string data_path;
    std::string eval_path;
    std::string save_out_path;
    std::string altup_out_path;
    int enable_altup = 0;
    int altup_streams = 4;
    int steps = 10;
    int seq_len = 8;
    size_t token_offset = 0;
    int delta_r = 1;
    float lr = 1e-4f;
    float wd = 0.0f;
    int use_adamw = 1;
    int repeat_seq = 0;
    int n_threads = 12;
    int eval_every = 10;
    int eval_batches = 4;
    float target_loss = 0.0f;
    int use_mllog = 0;
    int attn_window = 0;
    int use_radix_kv = 0;
    uint64_t seed = 0;
    int has_seed = 0;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-m" && i + 1 < argc) model_path = argv[++i];
        else if (arg == "-f" && i + 1 < argc) data_path = argv[++i];
        else if (arg == "--eval-file" && i + 1 < argc) eval_path = argv[++i];
        else if (arg == "--save-out" && i + 1 < argc) save_out_path = argv[++i];
        else if (arg == "--altup" || arg == "altup") enable_altup = 1;
        else if (arg == "--altup-out" && i + 1 < argc) { altup_out_path = argv[++i]; enable_altup = 1; }
        else if (arg == "--altup-streams" && i + 1 < argc) { altup_streams = std::atoi(argv[++i]); enable_altup = 1; }
        else if (arg == "--seed" && i + 1 < argc) { seed = (uint64_t) std::strtoull(argv[++i], nullptr, 10); has_seed = 1; }
        else if (arg == "--eval-every" && i + 1 < argc) eval_every = std::atoi(argv[++i]);
        else if (arg == "--eval-batches" && i + 1 < argc) eval_batches = std::atoi(argv[++i]);
        else if (arg == "--target-loss" && i + 1 < argc) target_loss = std::strtof(argv[++i], nullptr);
        else if (arg == "--mllog") use_mllog = 1;
        else if (arg == "--window" && i + 1 < argc) attn_window = std::atoi(argv[++i]);
        else if (arg == "--radix-kv") use_radix_kv = 1;
        else if (arg == "--steps" && i + 1 < argc) steps = std::atoi(argv[++i]);
        else if (arg == "--seq" && i + 1 < argc) seq_len = std::atoi(argv[++i]);
        else if (arg == "--token-offset" && i + 1 < argc) token_offset = (size_t) std::strtoull(argv[++i], nullptr, 10);
        else if (arg == "--delta-r" && i + 1 < argc) delta_r = std::atoi(argv[++i]);
        else if (arg == "--lr" && i + 1 < argc) lr = std::strtof(argv[++i], nullptr);
        else if (arg == "--wd" && i + 1 < argc) wd = std::strtof(argv[++i], nullptr);
        else if (arg == "--opt" && i + 1 < argc) {
            std::string opt = argv[++i];
            if (opt == "sgd") use_adamw = 0;
            else if (opt == "rung") use_adamw = 2;
            else use_adamw = 1;
        }
        else if (arg == "--sgd") use_adamw = 0;
        else if (arg == "--repeat") repeat_seq = 1;
        else if (arg == "-t" && i + 1 < argc) n_threads = std::atoi(argv[++i]);
        else { print_usage(argv[0]); return 1; }
    }
    if (model_path.empty() || data_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }

#ifdef _OPENMP
    omp_set_num_threads(n_threads);
#endif
    setenv("PTLF_BPW", "0", 1);

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        fprintf(stderr, "error: failed to load model %s\n", model_path.c_str());
        return 1;
    }

    ptlf_packed_model_t * pm = (ptlf_packed_model_t *) ptlf_get_or_init_packed_model(*model);
    if (!pm) {
        fprintf(stderr, "error: model is not PTLF16\n");
        llama_model_free(model);
        return 1;
    }

    std::ifstream ifs(data_path);
    if (!ifs) {
        fprintf(stderr, "error: failed to open training file %s\n", data_path.c_str());
        llama_model_free(model);
        return 1;
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    std::string text = ss.str();

    const llama_vocab * vocab = llama_model_get_vocab(model);
    int32_t max_toks = (int32_t) text.size() + 16;
    std::vector<llama_token> toks(max_toks);
    int32_t n_tok = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), toks.data(), max_toks, true, false);
    if (n_tok <= seq_len + 1) {
        fprintf(stderr, "error: need more than seq_len+1=%d tokens (got %d)\n", seq_len + 1, n_tok);
        llama_model_free(model);
        return 1;
    }
    toks.resize((size_t) n_tok);

    std::vector<llama_token> eval_toks;
    if (!eval_path.empty()) {
        std::ifstream efs(eval_path);
        if (!efs) {
            fprintf(stderr, "error: failed to open eval file %s\n", eval_path.c_str());
            llama_model_free(model);
            return 1;
        }
        std::ostringstream ess;
        ess << efs.rdbuf();
        std::string etext = ess.str();
        eval_toks.resize(etext.size() + 16);
        int32_t ne = llama_tokenize(vocab, etext.c_str(), (int32_t) etext.size(), eval_toks.data(), (int32_t) eval_toks.size(), true, false);
        if (ne <= seq_len + 1) {
            fprintf(stderr, "error: eval file needs > seq_len+1 tokens (got %d)\n", ne);
            llama_model_free(model);
            return 1;
        }
        eval_toks.resize((size_t) ne);
    }

    int inplace = ptlf_make_model_writable(pm);
    const char * opt_str = (use_adamw == 2) ? "rung" : (use_adamw ? "adamw" : "sgd");
    printf("ptlf-train: model=%s layers=%d embd=%d vocab=%d tokens=%d eval_tokens=%zu seq=%d steps=%d opt=%s repeat=%d lr=%.6g delta_r=%d token_offset=%zu threads=%d inplace=%d\n",
           model_path.c_str(), pm->n_layer, pm->n_embd, pm->n_vocab, n_tok, eval_toks.size(), seq_len, steps,
           opt_str, repeat_seq, lr, delta_r, token_offset, n_threads, inplace);

    mllog_event(use_mllog, "init_start", "null");
    ptlf_train_model_t * tm = ptlf_train_model_from_packed_ex(pm, use_adamw, inplace);
    tm->attn_window = (attn_window > 0) ? (size_t) attn_window : 0;
    tm->use_radix_kv = (use_radix_kv != 0 && attn_window > 0) ? 1 : 0;
    const uint16_t lr_p16 = (use_adamw == 2) ? (uint16_t)(delta_r > 0 ? (delta_r > 32767 ? 32767 : delta_r) : 0) : ptlf_encode_f64((double) lr);
    const uint16_t wd_p16 = wd > 0.0f ? ptlf_encode_f64((double) wd) : 0;
    mllog_event(use_mllog, "init_stop", "null");
    mllog_event(use_mllog, "run_start", "null");

    const auto t_run_start = std::chrono::steady_clock::now();
    auto elapsed_sec = [&]() -> double {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_run_start).count();
    };

    std::vector<size_t> batch_offs;
    const size_t avail_tok = ((size_t) n_tok > token_offset + (size_t) seq_len + 1) ? ((size_t) n_tok - token_offset) : (size_t) n_tok;
    const size_t base_off  = ((size_t) n_tok > token_offset + (size_t) seq_len + 1) ? token_offset : 0;
    const size_t n_batches_avail = (avail_tok > (size_t) seq_len + 1) ? ((avail_tok - 1) / (size_t) seq_len) : 1;
    batch_offs.reserve(n_batches_avail);
    for (size_t bi = 0; bi < n_batches_avail; ++bi) {
        batch_offs.push_back(base_off + bi * (size_t) seq_len);
    }
    if (has_seed && !repeat_seq && batch_offs.size() > 1) {
        std::mt19937_64 rng(seed);
        std::shuffle(batch_offs.begin(), batch_offs.end(), rng);
    }

    auto run_eval = [&](int step_idx, size_t tokens_done) -> float {
        if (eval_toks.empty()) return 0.0f;
        int nb = eval_batches > 0 ? eval_batches : 1;
        float sum_loss = 0.0f;
        for (int b = 0; b < nb; ++b) {
            size_t eoff = ((size_t) b * (size_t) seq_len) % (eval_toks.size() - (size_t) seq_len - 1);
            uint16_t eloss_p16 = ptlf_train_step(tm, eval_toks.data() + eoff, eval_toks.data() + eoff + 1, (size_t) seq_len, 0, 0);
            sum_loss += ptlf16_decode_f32_once(eloss_p16);
        }
        float avg = sum_loss / (float) nb;
        float ppl = std::exp(avg);
        printf("eval step %d | tokens = %zu | elapsed_s = %.2f | eval_loss = %.4f | eval_ppl = %.4f\n",
               step_idx, tokens_done, elapsed_sec(), avg, ppl);
        char vbuf[64], mbuf[96];
        snprintf(vbuf, sizeof(vbuf), "%.6f", avg);
        snprintf(mbuf, sizeof(mbuf), "{\"samples_count\": %d}", step_idx);
        mllog_event(use_mllog, "eval_accuracy", vbuf, mbuf);
        fflush(stdout);
        return avg;
    };

    if (!eval_toks.empty()) {
        run_eval(0, 0);
    }

    int converged = 0;
    float last_loss = 0.0f;
    size_t tokens_processed = 0;
    for (int s = 0; s < steps; ++s) {
        size_t off = repeat_seq ? 0 : batch_offs[(size_t) s % batch_offs.size()];
        const int32_t * x_toks = toks.data() + off;
        const int32_t * y_toks = toks.data() + off + 1;
        uint16_t loss_p16 = ptlf_train_step(tm, x_toks, y_toks, (size_t) seq_len, lr_p16, wd_p16);
        tokens_processed += (size_t) seq_len;
        float loss_f32 = ptlf16_decode_f32_once(loss_p16);
        last_loss = loss_f32;
        printf("step %d/%d | tokens = %zu | elapsed_s = %.2f | loss = %.4f | ppl = %.4f (ptlf16=%u)\n",
               s + 1, steps, tokens_processed, elapsed_sec(), loss_f32, std::exp(loss_f32), (unsigned) loss_p16);
        fflush(stdout);
        if (!eval_toks.empty() && eval_every > 0 && ((s + 1) % eval_every == 0 || s + 1 == steps)) {
            float ev = run_eval(s + 1, tokens_processed);
            last_loss = ev;
            if (target_loss > 0.0f && ev <= target_loss) {
                converged = 1;
                printf("TARGET_REACHED | seed=%llu | step=%d | tokens=%zu | elapsed_s=%.2f | eval_loss=%.4f | eval_ppl=%.4f\n",
                       (unsigned long long) seed, s + 1, tokens_processed, elapsed_sec(), ev, std::exp(ev));
                fflush(stdout);
                break;
            }
        } else if (eval_toks.empty() && target_loss > 0.0f && loss_f32 <= target_loss) {
            converged = 1;
            printf("TARGET_REACHED | seed=%llu | step=%d | tokens=%zu | elapsed_s=%.2f | train_loss=%.4f | train_ppl=%.4f\n",
                   (unsigned long long) seed, s + 1, tokens_processed, elapsed_sec(), loss_f32, std::exp(loss_f32));
            fflush(stdout);
            break;
        }
    }
    const int steps_done = (int) (tokens_processed / (size_t) seq_len);
    printf("TRAIN_SUMMARY | seed=%llu | steps_done=%d | tokens=%zu | elapsed_s=%.2f | converged=%d\n",
           (unsigned long long) seed, steps_done, tokens_processed, elapsed_sec(), converged);
    fflush(stdout);
    mllog_event(use_mllog, "run_stop", "null", converged ? "{\"status\": \"success\"}" : "{\"status\": \"aborted\"}");

    if (!save_out_path.empty()) {
        printf("ptlf-train: saving PTLF16 checkpoint to %s ...\n", save_out_path.c_str());
        fflush(stdout);
        if (ptlf_save_checkpoint_gguf(model_path.c_str(), save_out_path.c_str(), tm)) {
            printf("ptlf-train: saved canonical PTLF16 GGUF checkpoint to %s\n", save_out_path.c_str());
        } else {
            fprintf(stderr, "error: failed to save PTLF16 checkpoint to %s\n", save_out_path.c_str());
        }
        fflush(stdout);
    }

    if (ptlf_ext_altup_ckpt_should_emit(enable_altup, converged, target_loss > 0.0f ? 1 : 0)) {
        if (altup_out_path.empty()) {
            const std::string base = !save_out_path.empty() ? save_out_path : model_path;
            const size_t dot = base.rfind(".gguf");
            altup_out_path = (dot != std::string::npos)
                ? (base.substr(0, dot) + ".altup.gguf")
                : (base + ".altup.gguf");
        }
        const int32_t clamped_streams = ptlf_ext_altup_ckpt_clamp_streams((int32_t) altup_streams);
        printf("ptlf-train: saving AltUp session checkpoint (streams=%d) to %s ...\n",
               (int) clamped_streams, altup_out_path.c_str());
        fflush(stdout);
        if (ptlf_save_altup_checkpoint_gguf(model_path.c_str(), altup_out_path.c_str(), tm,
                                            (int) clamped_streams, converged, steps_done,
                                            tokens_processed, target_loss, last_loss, seed)) {
            printf("ALTUP_CHECKPOINT_SAVED | path=%s | streams=%d | steps=%d | tokens=%zu | loss=%.4f\n",
                   altup_out_path.c_str(), (int) clamped_streams, steps_done, tokens_processed, last_loss);
        } else {
            fprintf(stderr, "error: failed to save AltUp session checkpoint to %s\n", altup_out_path.c_str());
        }
        fflush(stdout);
    } else if (enable_altup && target_loss > 0.0f && !converged) {
        printf("ptlf-train: --altup skipped (target_loss=%.4f not reached)\n", target_loss);
        fflush(stdout);
    }

    ptlf_train_model_free(tm);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
