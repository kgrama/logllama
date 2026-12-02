// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF.
#include "llama.h"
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

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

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
    fprintf(stderr, "Usage: %s -m <model.gguf> -f <train.txt> [--steps N] [--seq N] [--lr F] [--wd F] [--opt adamw|sgd] [--repeat] [-t N]\n", prog);
}

int main(int argc, char ** argv) {
    std::string model_path;
    std::string data_path;
    int steps = 10;
    int seq_len = 8;
    float lr = 1e-4f;
    float wd = 0.0f;
    int use_adamw = 1;
    int repeat_seq = 0;
    int n_threads = 12;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-m" && i + 1 < argc) model_path = argv[++i];
        else if (arg == "-f" && i + 1 < argc) data_path = argv[++i];
        else if (arg == "--steps" && i + 1 < argc) steps = std::atoi(argv[++i]);
        else if (arg == "--seq" && i + 1 < argc) seq_len = std::atoi(argv[++i]);
        else if (arg == "--lr" && i + 1 < argc) lr = std::strtof(argv[++i], nullptr);
        else if (arg == "--wd" && i + 1 < argc) wd = std::strtof(argv[++i], nullptr);
        else if (arg == "--opt" && i + 1 < argc) {
            std::string opt = argv[++i];
            use_adamw = (opt == "sgd") ? 0 : 1;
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

    int inplace = ptlf_make_model_writable(pm);
    printf("ptlf-train: model=%s layers=%d embd=%d vocab=%d tokens=%d seq=%d steps=%d opt=%s repeat=%d lr=%.6g threads=%d inplace=%d\n",
           model_path.c_str(), pm->n_layer, pm->n_embd, pm->n_vocab, n_tok, seq_len, steps,
           use_adamw ? "adamw" : "sgd", repeat_seq, lr, n_threads, inplace);

    ptlf_train_model_t * tm = ptlf_train_model_from_packed_ex(pm, use_adamw, inplace);
    const uint16_t lr_p16 = ptlf_encode_f64((double) lr);
    const uint16_t wd_p16 = wd > 0.0f ? ptlf_encode_f64((double) wd) : 0;

    for (int s = 0; s < steps; ++s) {
        size_t off = repeat_seq ? 0 : (((size_t) s * (size_t) seq_len) % (size_t) (n_tok - seq_len - 1));
        const int32_t * x_toks = toks.data() + off;
        const int32_t * y_toks = toks.data() + off + 1;
        uint16_t loss_p16 = ptlf_train_step(tm, x_toks, y_toks, (size_t) seq_len, lr_p16, wd_p16);
        float loss_f32 = ptlf16_decode_f32_once(loss_p16);
        printf("step %d/%d | loss = %.4f (ptlf16=%u)\n", s + 1, steps, loss_f32, (unsigned) loss_p16);
        fflush(stdout);
    }

    ptlf_train_model_free(tm);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
