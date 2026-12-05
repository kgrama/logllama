// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Streaming GGUF -> PTLF16 converter supporting F32, BF16, F16, Q8_0, Q8_1, Q8_K
// across dense, MoE (3D experts), AltUp, Laurel, PLE, RoPE, and SSM/DeltaNet models.

#include "ggml.h"
#include "ggml-quants.h"
#include "gguf.h"
#include "ptlf_graph.h"

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <thread>
#include <algorithm>

#ifdef _OPENMP
#include <omp.h>
#endif

static void print_usage(const char * prog) {
    fprintf(stderr,
        "Usage: %s <input.gguf> <output.gguf> [options]\n"
        "       %s -i <input.gguf> -o <output.gguf> [options]\n"
        "\n"
        "Convert F32, BF16, F16, Q8_0, Q8_1, or Q8_K GGUF models to canonical PTLF16 GGUF.\n"
        "Preserves all KV metadata and 1D/2D/3D/4D shapes (MoE, AltUp, Laurel, PLE, RoPE, SSM).\n"
        "\n"
        "Options:\n"
        "  -i, --input <path>     Input GGUF file\n"
        "  -o, --output <path>    Output PTLF16 GGUF file\n"
        "  -t, --threads <N>      Worker threads (default: hardware concurrency)\n"
        "  --allow-any-quant      Also dequantize non-Q8 GGML quant types via GGML traits\n"
        "  -v, --verbose          Print per-tensor conversion details\n"
        "  -h, --help             Show this help message\n",
        prog, prog);
}

static const char * classify_tensor_role(const char * name) {
    if (!name) return "other";
    if (strstr(name, "_exps") || strstr(name, "_shexp") || strstr(name, "ffn_gate_inp") || strstr(name, "exp_probs")) return "moe";
    if (strstr(name, "altup")) return "altup";
    if (strstr(name, "laurel")) return "laurel";
    if (strstr(name, "rope_freqs")) return "rope";
    if (strstr(name, "ssm_") || strstr(name, "attn_gate.weight")) return "ssm";
    if (strstr(name, "per_layer")) return "ple";
    if (strstr(name, "norm")) return "norm";
    if (strstr(name, "token_embd") || strstr(name, "output.weight")) return "embd";
    if (strstr(name, "attn_")) return "attn";
    if (strstr(name, "ffn_")) return "ffn";
    return "other";
}

static bool is_supported_q8_or_float(enum ggml_type t) {
    return t == GGML_TYPE_F32  ||
           t == GGML_TYPE_F16  ||
           t == GGML_TYPE_BF16 ||
           t == GGML_TYPE_Q8_0 ||
           t == GGML_TYPE_Q8_1 ||
           t == GGML_TYPE_Q8_K;
}

static bool is_passthrough_type(enum ggml_type t) {
    return t == GGML_TYPE_PTLF16 ||
           t == GGML_TYPE_I8  ||
           t == GGML_TYPE_I16 ||
           t == GGML_TYPE_I32 ||
           t == GGML_TYPE_I64 ||
           t == GGML_TYPE_F64;
}

static void dequantize_row_q8_1_local(const void * src, float * dst, int64_t k) {
    const int64_t nb = k / QK8_1;
    const block_q8_1 * x = (const block_q8_1 *) src;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = ggml_fp16_to_fp32(x[i].d);
        for (int j = 0; j < QK8_1; ++j) {
            dst[i * QK8_1 + j] = (float) x[i].qs[j] * d;
        }
    }
}

static void dequantize_row_q8_K_local(const void * src, float * dst, int64_t k) {
    const int64_t nb = k / QK_K;
    const block_q8_K * x = (const block_q8_K *) src;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = x[i].d;
        for (int j = 0; j < QK_K; ++j) {
            dst[i * QK_K + j] = (float) x[i].qs[j] * d;
        }
    }
}

static bool dequantize_row_to_f32(enum ggml_type src_type, const void * src_row, float * dst_f32, int64_t ne0) {
    if (src_type == GGML_TYPE_F32) {
        memcpy(dst_f32, src_row, (size_t) ne0 * sizeof(float));
        return true;
    }
    if (src_type == GGML_TYPE_Q8_1) {
        dequantize_row_q8_1_local(src_row, dst_f32, ne0);
        return true;
    }
    if (src_type == GGML_TYPE_Q8_K) {
        dequantize_row_q8_K_local(src_row, dst_f32, ne0);
        return true;
    }
    const struct ggml_type_traits * tr = ggml_get_type_traits(src_type);
    if (tr && tr->to_float) {
        tr->to_float(src_row, dst_f32, ne0);
        return true;
    }
    return false;
}

static bool write_zero_pad(FILE * fp, size_t nbytes) {
    static const uint8_t zeros[4096] = {0};
    while (nbytes > 0) {
        const size_t chunk = nbytes < sizeof(zeros) ? nbytes : sizeof(zeros);
        if (fwrite(zeros, 1, chunk, fp) != chunk) return false;
        nbytes -= chunk;
    }
    return true;
}

struct tensor_plan {
    int64_t src_idx;
    std::string name;
    enum ggml_type src_type;
    enum ggml_type dst_type;
    int n_dims;
    int64_t ne[GGML_MAX_DIMS];
    size_t src_offset;
    size_t src_nbytes;
    size_t dst_nbytes;
    const char * role;
};

int main(int argc, char ** argv) {
    std::string src_path;
    std::string dst_path;
    int n_threads = (int) std::thread::hardware_concurrency();
    if (n_threads <= 0) n_threads = 4;
    bool allow_any_quant = false;
    bool verbose = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if ((arg == "-i" || arg == "--input") && i + 1 < argc) {
            src_path = argv[++i];
        } else if ((arg == "-o" || arg == "--output") && i + 1 < argc) {
            dst_path = argv[++i];
        } else if ((arg == "-t" || arg == "--threads") && i + 1 < argc) {
            n_threads = std::max(1, atoi(argv[++i]));
        } else if (arg == "--allow-any-quant") {
            allow_any_quant = true;
        } else if (arg == "-v" || arg == "--verbose") {
            verbose = true;
        } else if (!arg.empty() && arg[0] != '-') {
            if (src_path.empty()) src_path = arg;
            else if (dst_path.empty()) dst_path = arg;
            else {
                fprintf(stderr, "error: unexpected argument: %s\n", arg.c_str());
                print_usage(argv[0]);
                return 1;
            }
        } else {
            fprintf(stderr, "error: unknown option: %s\n", arg.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    if (src_path.empty() || dst_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }
    if (src_path == dst_path) {
        fprintf(stderr, "error: input and output paths must differ\n");
        return 1;
    }

#ifdef _OPENMP
    omp_set_num_threads(n_threads);
#endif

    struct ggml_context * src_mctx = nullptr;
    struct gguf_init_params gp = { /*no_alloc=*/ true, /*ctx=*/ &src_mctx };
    struct gguf_context * src_gctx = gguf_init_from_file(src_path.c_str(), gp);
    if (!src_gctx || !src_mctx) {
        fprintf(stderr, "error: failed to open GGUF input: %s\n", src_path.c_str());
        if (src_gctx) gguf_free(src_gctx);
        if (src_mctx) ggml_free(src_mctx);
        return 1;
    }

    const int64_t n_tensors = gguf_get_n_tensors(src_gctx);
    const size_t src_data_off = gguf_get_data_offset(src_gctx);

    struct gguf_context * dst_gctx = gguf_init_empty();
    gguf_set_kv(dst_gctx, src_gctx);
    // Keep file_type compatible with PTLF16 loader (LLAMA_FTYPE_MOSTLY_F16 = 1).
    gguf_set_val_u32(dst_gctx, "general.file_type", 1);

    const size_t meta_mem = (size_t) (n_tensors + 16) * ggml_tensor_overhead();
    struct ggml_init_params mp = { meta_mem, nullptr, /*no_alloc=*/ true };
    struct ggml_context * dst_mctx = ggml_init(mp);
    if (!dst_mctx) {
        fprintf(stderr, "error: failed to allocate destination metadata context\n");
        gguf_free(dst_gctx);
        gguf_free(src_gctx);
        ggml_free(src_mctx);
        return 1;
    }

    std::vector<tensor_plan> plans;
    plans.reserve((size_t) n_tensors);

    size_t cnt_moe = 0, cnt_altup = 0, cnt_laurel = 0, cnt_rope = 0, cnt_ssm = 0, cnt_ple = 0;
    size_t cnt_converted = 0, cnt_passthrough = 0;

    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(src_gctx, i);
        struct ggml_tensor * st = ggml_get_tensor(src_mctx, name);
        if (!st) {
            fprintf(stderr, "error: missing tensor descriptor for %s\n", name);
            ggml_free(dst_mctx); gguf_free(dst_gctx); gguf_free(src_gctx); ggml_free(src_mctx);
            return 1;
        }

        const enum ggml_type src_type = st->type;
        enum ggml_type dst_type = src_type;

        if (is_passthrough_type(src_type)) {
            dst_type = src_type;
            ++cnt_passthrough;
        } else if (is_supported_q8_or_float(src_type)) {
            dst_type = GGML_TYPE_PTLF16;
            ++cnt_converted;
        } else if (allow_any_quant) {
            const struct ggml_type_traits * tr = ggml_get_type_traits(src_type);
            if (!tr || !tr->to_float) {
                fprintf(stderr, "error: tensor '%s' has type %s with no GGML to_float dequantizer\n",
                        name, ggml_type_name(src_type));
                ggml_free(dst_mctx); gguf_free(dst_gctx); gguf_free(src_gctx); ggml_free(src_mctx);
                return 1;
            }
            dst_type = GGML_TYPE_PTLF16;
            ++cnt_converted;
        } else {
            fprintf(stderr, "error: tensor '%s' has unsupported type %s (supported: f32, bf16, f16, q8_0, q8_1, q8_K, ptlf16; pass --allow-any-quant to dequantize other GGML types)\n",
                    name, ggml_type_name(src_type));
            ggml_free(dst_mctx); gguf_free(dst_gctx); gguf_free(src_gctx); ggml_free(src_mctx);
            return 1;
        }

        const int n_dims = ggml_n_dims(st);
        struct ggml_tensor * dt = ggml_new_tensor(dst_mctx, dst_type, n_dims, st->ne);
        ggml_set_name(dt, name);
        gguf_add_tensor(dst_gctx, dt);

        tensor_plan p;
        p.src_idx    = i;
        p.name       = name;
        p.src_type   = src_type;
        p.dst_type   = dst_type;
        p.n_dims     = n_dims;
        for (int d = 0; d < GGML_MAX_DIMS; ++d) p.ne[d] = st->ne[d];
        p.src_offset = src_data_off + gguf_get_tensor_offset(src_gctx, i);
        p.src_nbytes = ggml_nbytes(st);
        p.dst_nbytes = ggml_nbytes(dt);
        p.role       = classify_tensor_role(name);
        plans.push_back(p);

        if (strcmp(p.role, "moe") == 0)         ++cnt_moe;
        else if (strcmp(p.role, "altup") == 0)  ++cnt_altup;
        else if (strcmp(p.role, "laurel") == 0) ++cnt_laurel;
        else if (strcmp(p.role, "rope") == 0)   ++cnt_rope;
        else if (strcmp(p.role, "ssm") == 0)    ++cnt_ssm;
        else if (strcmp(p.role, "ple") == 0)    ++cnt_ple;
    }

    FILE * fin = fopen(src_path.c_str(), "rb");
    if (!fin) {
        fprintf(stderr, "error: failed to open input file for reading: %s\n", src_path.c_str());
        ggml_free(dst_mctx); gguf_free(dst_gctx); gguf_free(src_gctx); ggml_free(src_mctx);
        return 1;
    }

    FILE * fout = fopen(dst_path.c_str(), "wb");
    if (!fout) {
        fprintf(stderr, "error: failed to open output file for writing: %s\n", dst_path.c_str());
        fclose(fin);
        ggml_free(dst_mctx); gguf_free(dst_gctx); gguf_free(src_gctx); ggml_free(src_mctx);
        return 1;
    }

    const size_t meta_size = gguf_get_meta_size(dst_gctx);
    std::vector<uint8_t> meta_buf(meta_size);
    gguf_get_meta_data(dst_gctx, meta_buf.data());
    if (fwrite(meta_buf.data(), 1, meta_size, fout) != meta_size) {
        fprintf(stderr, "error: failed to write GGUF header metadata\n");
        fclose(fout); fclose(fin);
        ggml_free(dst_mctx); gguf_free(dst_gctx); gguf_free(src_gctx); ggml_free(src_mctx);
        return 1;
    }

    const size_t dst_data_off = meta_size;
    const size_t dst_align    = gguf_get_alignment(dst_gctx);
    size_t cur_off = meta_size;

    std::vector<uint8_t>  raw_buf;
    std::vector<float>    f32_buf;
    std::vector<uint16_t> p16_buf;

    for (size_t idx = 0; idx < plans.size(); ++idx) {
        const tensor_plan & p = plans[idx];
        const size_t target_off = dst_data_off + gguf_get_tensor_offset(dst_gctx, (int64_t) idx);
        if (target_off < cur_off) {
            fprintf(stderr, "error: output offset mismatch for tensor %s\n", p.name.c_str());
            fclose(fout); fclose(fin);
            ggml_free(dst_mctx); gguf_free(dst_gctx); gguf_free(src_gctx); ggml_free(src_mctx);
            return 1;
        }
        if (target_off > cur_off) {
            if (!write_zero_pad(fout, target_off - cur_off)) {
                fprintf(stderr, "error: failed to write alignment padding\n");
                fclose(fout); fclose(fin);
                ggml_free(dst_mctx); gguf_free(dst_gctx); gguf_free(src_gctx); ggml_free(src_mctx);
                return 1;
            }
            cur_off = target_off;
        }

        if (fseeko(fin, (off_t) p.src_offset, SEEK_SET) != 0) {
            fprintf(stderr, "error: fseeko failed for tensor %s\n", p.name.c_str());
            fclose(fout); fclose(fin);
            ggml_free(dst_mctx); gguf_free(dst_gctx); gguf_free(src_gctx); ggml_free(src_mctx);
            return 1;
        }

        if (verbose) {
            printf("[%4zu/%zu] %-48s %-6s %s -> %s  shape=[%lld",
                   idx + 1, plans.size(), p.name.c_str(), p.role,
                   ggml_type_name(p.src_type), ggml_type_name(p.dst_type),
                   (long long) p.ne[0]);
            for (int d = 1; d < p.n_dims; ++d) printf(",%lld", (long long) p.ne[d]);
            printf("]\n");
        }

        if (p.src_type == p.dst_type) {
            // Stream verbatim in 4 MB chunks.
            const size_t chunk_max = 4u * 1024u * 1024u;
            if (raw_buf.size() < chunk_max) raw_buf.resize(chunk_max);
            size_t rem = p.src_nbytes;
            while (rem > 0) {
                const size_t chunk = rem < chunk_max ? rem : chunk_max;
                if (fread(raw_buf.data(), 1, chunk, fin) != chunk ||
                    fwrite(raw_buf.data(), 1, chunk, fout) != chunk) {
                    fprintf(stderr, "error: I/O error copying tensor %s\n", p.name.c_str());
                    fclose(fout); fclose(fin);
                    ggml_free(dst_mctx); gguf_free(dst_gctx); gguf_free(src_gctx); ggml_free(src_mctx);
                    return 1;
                }
                rem -= chunk;
            }
            cur_off += p.dst_nbytes;
            continue;
        }

        const int64_t ne0 = p.ne[0];
        const int64_t n_rows = p.ne[1] * p.ne[2] * p.ne[3];
        const size_t src_row_bytes = ggml_row_size(p.src_type, ne0);
        const int64_t rows_per_chunk = std::max<int64_t>(1, (int64_t) ((4u * 1024u * 1024u) / std::max<size_t>(1, src_row_bytes)));

        raw_buf.resize((size_t) rows_per_chunk * src_row_bytes);
        f32_buf.resize((size_t) rows_per_chunk * (size_t) ne0);
        if (p.dst_type == GGML_TYPE_PTLF16) {
            p16_buf.resize((size_t) rows_per_chunk * (size_t) ne0);
        }

        int64_t row = 0;
        while (row < n_rows) {
            const int64_t rcnt = std::min<int64_t>(rows_per_chunk, n_rows - row);
            const size_t rbytes = (size_t) rcnt * src_row_bytes;
            if (fread(raw_buf.data(), 1, rbytes, fin) != rbytes) {
                fprintf(stderr, "error: failed to read tensor %s at row %lld\n", p.name.c_str(), (long long) row);
                fclose(fout); fclose(fin);
                ggml_free(dst_mctx); gguf_free(dst_gctx); gguf_free(src_gctx); ggml_free(src_mctx);
                return 1;
            }

            bool ok = true;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(rcnt >= 4 || ne0 >= 16384)
#endif
            for (int64_t r = 0; r < rcnt; ++r) {
                float * dst_f32 = f32_buf.data() + (size_t) r * (size_t) ne0;
                const uint8_t * src_r = raw_buf.data() + (size_t) r * src_row_bytes;
                if (!dequantize_row_to_f32(p.src_type, src_r, dst_f32, ne0)) {
                    ok = false;
                } else if (p.dst_type == GGML_TYPE_PTLF16) {
                    uint16_t * dst_p16 = p16_buf.data() + (size_t) r * (size_t) ne0;
                    for (int64_t k = 0; k < ne0; ++k) {
                        dst_p16[k] = ptlf_encode_f64((double) dst_f32[k]);
                    }
                }
            }

            if (!ok) {
                fprintf(stderr, "error: dequantization failed for tensor %s (%s)\n",
                        p.name.c_str(), ggml_type_name(p.src_type));
                fclose(fout); fclose(fin);
                ggml_free(dst_mctx); gguf_free(dst_gctx); gguf_free(src_gctx); ggml_free(src_mctx);
                return 1;
            }

            if (p.dst_type == GGML_TYPE_PTLF16) {
                const size_t nelem = (size_t) rcnt * (size_t) ne0;
                if (fwrite(p16_buf.data(), sizeof(uint16_t), nelem, fout) != nelem) {
                    fprintf(stderr, "error: failed to write PTLF16 data for %s\n", p.name.c_str());
                    fclose(fout); fclose(fin);
                    ggml_free(dst_mctx); gguf_free(dst_gctx); gguf_free(src_gctx); ggml_free(src_mctx);
                    return 1;
                }
            } else {
                const size_t nelem = (size_t) rcnt * (size_t) ne0;
                if (fwrite(f32_buf.data(), sizeof(float), nelem, fout) != nelem) {
                    fprintf(stderr, "error: failed to write F32 data for %s\n", p.name.c_str());
                    fclose(fout); fclose(fin);
                    ggml_free(dst_mctx); gguf_free(dst_gctx); gguf_free(src_gctx); ggml_free(src_mctx);
                    return 1;
                }
            }

            row += rcnt;
        }
        cur_off += p.dst_nbytes;
    }

    const size_t final_pad = GGML_PAD(cur_off, dst_align) - cur_off;
    if (final_pad > 0) {
        if (!write_zero_pad(fout, final_pad)) {
            fprintf(stderr, "error: failed to write trailing GGUF alignment padding\n");
            fclose(fout); fclose(fin);
            ggml_free(dst_mctx); gguf_free(dst_gctx); gguf_free(src_gctx); ggml_free(src_mctx);
            return 1;
        }
        cur_off += final_pad;
    }

    fclose(fout);
    fclose(fin);
    ggml_free(dst_mctx);
    gguf_free(dst_gctx);
    gguf_free(src_gctx);
    ggml_free(src_mctx);

    printf("ptlf-convert: wrote %s (%zu tensors: %zu converted, %zu passthrough, %.2f MB)\n",
           dst_path.c_str(), plans.size(), cnt_converted, cnt_passthrough,
           (double) cur_off / (1024.0 * 1024.0));
    printf("ptlf-convert: detected feature tensors -> moe=%zu altup=%zu laurel=%zu rope=%zu ssm=%zu ple=%zu\n",
           cnt_moe, cnt_altup, cnt_laurel, cnt_rope, cnt_ssm, cnt_ple);
    return 0;
}
