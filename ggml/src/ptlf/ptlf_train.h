// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF.
// Pure-PTLF16 training kernels backed by ptlf_extracted.h + ptlf_lemmas.h.
#pragma once
#include "ptlf.h"
#include "ptlf_lemmas.h"
#include "ptlf_simd.h"
#include "ptlf_graph.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(_OPENMP)
#include <omp.h>
#endif
#if defined(PTLF_HAVE_CUDA)
#include "ptlf_cuda_runtime.h"
#endif
// Pure-PTLF16 sin/cos on reduced angle in [-pi, pi]
static inline uint32_t p16_angle_abs_q16_mod2pi(uint16_t theta) {
    uint16_t r = p16_code_r(theta);
    if ((r == 0)) {
        return 0u;
    }
    int32_t q = (((int32_t)((r >> 8))) - 64);
    int32_t k = ((int32_t)((r & 255)));
    const int32_t * mant = p16_mant_table();
    uint32_t rem = (((uint32_t)(mant[k])) << 5);
    if ((q < 0)) {
        int32_t steps = (-q);
        for (int i = 0; (i < steps); (++i)) {
            uint32_t a = (rem >> 16);
            uint32_t b = (rem & 65535u);
            rem = ((a * 35631u) + (((b * 35631u) + 32768u) >> 16));
            if ((rem == 0u)) {
                break;
            }
        }
    } else {
        for (int i = 0; (i < q); (++i)) {
            if ((rem >= 2147483648u)) {
                rem = (rem % 411775u);
            }
            uint32_t a = (rem >> 16);
            uint32_t b = (rem & 65535u);
            rem = (((rem + (a * 55003u)) + (((b * 55003u) + 32768u) >> 16)) + ((a * 32550u) >> 16));
        }
    }
    return (rem % 411775u);
}
static inline uint16_t p16_from_q15(int32_t val) {
    if ((val == 0)) {
        return 0;
    }
    int neg = (val < 0);
    int32_t av = (neg ? (-val) : val);
    if ((av >= 32768)) {
        return (neg ? p16_neg(PTLF_ONE16) : PTLF_ONE16);
    }
    uint16_t mag = p16_div(p16_of_pos_int(av), 20753);
    return (neg ? p16_neg(mag) : mag);
}
static inline uint16_t p16_reduce_angle(uint16_t theta) {
    uint32_t rem = p16_angle_abs_q16_mod2pi(theta);
    int32_t srem = ((rem > 205887u) ? (((int32_t)(rem)) - 411775) : ((int32_t)(rem)));
    if (p16_code_neg(theta)) {
        srem = (-srem);
    }
    if ((srem == 0)) {
        return 0;
    }
    int neg = (srem < 0);
    int32_t av = (neg ? (-srem) : srem);
    uint16_t mag = p16_div(p16_of_pos_int(av), 21044);
    return (neg ? p16_neg(mag) : mag);
}
static inline void p16_sincos(uint16_t theta, uint16_t * out_sin, uint16_t * out_cos) {
    if ((p16_code_r(theta) == 0)) {
        (*out_sin) = 0;
        (*out_cos) = PTLF_ONE16;
        return;
    }
    int neg = p16_code_neg(theta);
    uint32_t rem = p16_angle_abs_q16_mod2pi(theta);
    uint32_t quad_u = ((rem + 51472u) / 102944u);
    int32_t u_q16 = (((int32_t)(rem)) - ((int32_t)((quad_u * 102944u))));
    int32_t u = (u_q16 >> 1);
    uint32_t quad = (quad_u & 3u);
    int32_t u2 = ((u * u) >> 15);
    int32_t u4 = ((u2 * u2) >> 15);
    int32_t c_q15 = ((32768 - (u2 >> 1)) + (u4 / 24));
    int32_t u3 = ((u * u2) >> 15);
    int32_t u5 = ((u * u4) >> 15);
    int32_t s_q15 = ((u - (u3 / 6)) + (u5 / 120));
    int32_t sn = 0;
    int32_t cs = 32768;
    if ((quad == 0u)) {
        sn = s_q15;
        cs = c_q15;
    } else {
        if ((quad == 1u)) {
            sn = c_q15;
            cs = (-s_q15);
        } else {
            if ((quad == 2u)) {
                sn = (-s_q15);
                cs = (-c_q15);
            } else {
                sn = (-c_q15);
                cs = s_q15;
            }
        }
    }
    if (neg) {
        sn = (-sn);
    }
    (*out_sin) = p16_from_q15(sn);
    (*out_cos) = p16_from_q15(cs);
}
// Cross-entropy loss + gradient w.r.t. logits in pure PTLF16.
static inline uint16_t ptlf_p16_cross_entropy_grad(uint16_t * dlogits, const uint16_t * logits, const int32_t * targets, size_t n_tokens, size_t n_vocab) {
    if (((n_tokens == 0) || (n_vocab == 0))) {
        return 0;
    }
    const uint16_t inv_nt = p16_div(PTLF_ONE16, p16_of_pos_int(((int32_t)(n_tokens))));
    uint16_t * losses = ((uint16_t *)(calloc(n_tokens, sizeof(uint16_t))));
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (size_t t = 0; (t < n_tokens); (++t)) {
        const uint16_t * z = (logits + (t * n_vocab));
        uint16_t * dz = (dlogits + (t * n_vocab));
        uint16_t m = z[0];
        for (size_t v = 1; (v < n_vocab); (++v)) {
            if (p16_le_signed(m, z[v])) {
                m = z[v];
            }
        }
        for (size_t v = 0; (v < n_vocab); (++v)) {
            dz[v] = p16_exp(p16_sub(z[v], m));
        }
        uint16_t S = 0;
        for (size_t off = 0; (off < n_vocab); off += 65536) {
            size_t len = (((n_vocab - off) < 65536) ? (n_vocab - off) : 65536);
            S = p16_add(S, ptlf_p16_sum_n_vec((dz + off), len));
        }
        for (size_t v = 0; (v < n_vocab); (++v)) {
            dz[v] = p16_div(dz[v], S);
        }
        int32_t y = targets[t];
        if (((y >= 0) && (((size_t)(y)) < n_vocab))) {
            losses[t] = p16_sub(p16_ln(S), p16_sub(z[y], m));
            dz[y] = p16_sub(dz[y], PTLF_ONE16);
        }
        for (size_t v = 0; (v < n_vocab); (++v)) {
            dz[v] = p16_mul(dz[v], inv_nt);
        }
    }
    uint16_t total_loss = p16_sum_n(losses, n_tokens);
    free(losses);
    return p16_mul(total_loss, inv_nt);
}
// CUDA INT8 Tensor Core / DP4A training GEMM
#if defined(PTLF_HAVE_CUDA)
static inline int ptlf_train_cuda_gemm(uint16_t * dst, const uint16_t * A, const uint16_t * B, size_t M, size_t N, size_t K) {
    if (((!ptlf_cuda_enabled()) || ((M == 0) || ((N == 0) || (K == 0))))) {
        return 0;
    }
    const size_t nb = ((K + 31) / 32);
    int8_t * a_i8 = ((int8_t *)(calloc(((M * nb) * 32), sizeof(int8_t))));
    uint16_t * a_sc = ((uint16_t *)(calloc((M * nb), sizeof(uint16_t))));
    int8_t * b_i8 = ((int8_t *)(calloc(((N * nb) * 32), sizeof(int8_t))));
    uint16_t * b_sc = ((uint16_t *)(calloc((N * nb), sizeof(uint16_t))));
    if (((!a_i8) || ((!a_sc) || ((!b_i8) || (!b_sc))))) {
        free(a_i8);
        free(a_sc);
        free(b_i8);
        free(b_sc);
        return 0;
    }
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (size_t m = 0; (m < M); (++m)) {
        const uint16_t * a_row = (A + (m * K));
        for (size_t b = 0; (b < nb); (++b)) {
            size_t off = (b * 32);
            size_t len = (((K - off) < 32) ? (K - off) : 32);
            uint16_t sc = p16_max_r_vec((a_row + off), len);
            a_sc[((m * nb) + b)] = sc;
            int8_t * dst_i8 = (a_i8 + (((m * nb) + b) * 32));
            for (size_t i = 0; (i < len); (++i)) {
                ptlf_m32_elem_t q = m32_quant_elem(7, sc, a_row[(off + i)]);
                dst_i8[i] = ptlf_m32_elem_to_i8(7, q);
            }
        }
    }
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (size_t n = 0; (n < N); (++n)) {
        const uint16_t * b_row = (B + (n * K));
        for (size_t b = 0; (b < nb); (++b)) {
            size_t off = (b * 32);
            size_t len = (((K - off) < 32) ? (K - off) : 32);
            uint16_t sc = p16_max_r_vec((b_row + off), len);
            b_sc[((n * nb) + b)] = sc;
            int8_t * dst_i8 = (b_i8 + (((n * nb) + b) * 32));
            for (size_t i = 0; (i < len); (++i)) {
                ptlf_m32_elem_t q = m32_quant_elem(7, sc, b_row[(off + i)]);
                dst_i8[i] = ptlf_m32_elem_to_i8(7, q);
            }
        }
    }
    const uint16_t p128 = p16_of_pos_int(128);
    const uint16_t p127 = p16_of_pos_int(127);
    const uint16_t unrot_scale = p16_div(p16_mul(p128, p128), p16_mul(p127, p127));
    int ok = ptlf_cuda_train_gemm_run(dst, a_i8, a_sc, b_i8, b_sc, unrot_scale, ((uint32_t)(M)), ((uint32_t)(N)), ((uint32_t)(nb)));
    free(a_i8);
    free(a_sc);
    free(b_i8);
    free(b_sc);
    return ok;
}
#else
static inline int ptlf_train_cuda_gemm(uint16_t * dst, const uint16_t * A, const uint16_t * B, size_t M, size_t N, size_t K) {
    ((void)(dst));
    ((void)(A));
    ((void)(B));
    ((void)(M));
    ((void)(N));
    ((void)(K));
    return 0;
}
#endif
// AMX-INT8 training GEMM (ptlf_train_amx_moe_ssm.v)
#if defined(__AMX_TILE__) && defined(__AMX_INT8__) && defined(__linux__) && defined(__AVX512F__) && defined(__AVX512DQ__)
static inline int ptlf_train_amx_gemm(uint16_t * dst, const uint16_t * A, const uint16_t * B, size_t M, size_t N, size_t K) {
    if (ptlf_train_cuda_gemm(dst, A, B, M, N, K)) {
        return 1;
    }
    if (((!ptlf_amx_enable_once()) || ((M == 0) || ((N == 0) || (K == 0))))) {
        return 0;
    }
    const size_t M_pad = ((M + 15) & (~((size_t)(15))));
    const size_t N_pad = ((N + 15) & (~((size_t)(15))));
    const size_t nb = ((K + 31) / 32);
    const size_t n_panels = (N_pad / 16);
    uint8_t * a_u8 = ((uint8_t *)(calloc(((M_pad * nb) * 32), sizeof(uint8_t))));
    uint16_t * a_sc = ((uint16_t *)(calloc((M_pad * nb), sizeof(uint16_t))));
    int8_t * b_i8 = ((int8_t *)(calloc(((N_pad * nb) * 32), sizeof(int8_t))));
    uint16_t * b_sc = ((uint16_t *)(calloc((N_pad * nb), sizeof(uint16_t))));
    int16_t * b_qs = ((int16_t *)(calloc((N_pad * nb), sizeof(int16_t))));
    int8_t * b_amx = ((int8_t *)(calloc(((n_panels * nb) * 512), sizeof(int8_t))));
    if (((!a_u8) || ((!a_sc) || ((!b_i8) || ((!b_sc) || ((!b_qs) || (!b_amx))))))) {
        free(a_u8);
        free(a_sc);
        free(b_i8);
        free(b_sc);
        free(b_qs);
        free(b_amx);
        return 0;
    }
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (size_t m = 0; (m < M); (++m)) {
        const uint16_t * a_row = (A + (m * K));
        for (size_t b = 0; (b < nb); (++b)) {
            size_t off = (b * 32);
            size_t len = (((K - off) < 32) ? (K - off) : 32);
            uint16_t sc = p16_max_r_vec((a_row + off), len);
            a_sc[((b * M_pad) + m)] = sc;
            uint8_t * dst_u8 = (a_u8 + (((b * M_pad) + m) * 32));
            for (size_t i = 0; (i < len); (++i)) {
                ptlf_m32_elem_t q = m32_quant_elem(7, sc, a_row[(off + i)]);
                dst_u8[i] = ((uint8_t)((((uint8_t)(ptlf_m32_elem_to_i8(7, q))) ^ 128u)));
            }
            for (size_t i = len; (i < 32); (++i)) {
                dst_u8[i] = 128u;
            }
        }
    }
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (size_t n = 0; (n < N); (++n)) {
        const uint16_t * b_row = (B + (n * K));
        for (size_t b = 0; (b < nb); (++b)) {
            size_t off = (b * 32);
            size_t len = (((K - off) < 32) ? (K - off) : 32);
            uint16_t sc = p16_max_r_vec((b_row + off), len);
            b_sc[((b * N_pad) + n)] = sc;
            int8_t * dst_i8 = (b_i8 + (((b * N_pad) + n) * 32));
            int32_t qsum = 0;
            for (size_t i = 0; (i < len); (++i)) {
                ptlf_m32_elem_t q = m32_quant_elem(7, sc, b_row[(off + i)]);
                int8_t qi = ptlf_m32_elem_to_i8(7, q);
                dst_i8[i] = qi;
                qsum += ((int32_t)(qi));
            }
            b_qs[((b * N_pad) + n)] = ((int16_t)(qsum));
        }
    }
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (size_t panel = 0; (panel < n_panels); (++panel)) {
        for (size_t b = 0; (b < nb); (++b)) {
            ptlf_amx_pack_b16_k32((b_amx + (((panel * nb) + b) * 512)), (b_i8 + (((b * N_pad) + (panel * 16)) * 32)), 32);
        }
    }
    const uint16_t p128 = p16_of_pos_int(128);
    const uint16_t p127 = p16_of_pos_int(127);
    const uint16_t unrot_scale = p16_div(p16_mul(p128, p128), p16_mul(p127, p127));
#if defined(_OPENMP)
#pragma omp parallel
#endif
    {
        ptlf_amx_load_cfg_16x16_k32();
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
        for (size_t panel = 0; (panel < n_panels); (++panel)) {
            size_t n0 = (panel * 16);
            for (size_t m0 = 0; (m0 < M_pad); m0 += 16) {
                int32_t acc_sum[16][16];
                int32_t acc_q[16][16];
                memset(acc_sum, 0, sizeof(acc_sum));
                memset(acc_q, 0, sizeof(acc_q));
                for (size_t b = 0; (b < nb); (++b)) {
                    int32_t dots[256];
                    ptlf_amx_dpbusd_16x16_k32(dots, (a_u8 + (((b * M_pad) + m0) * 32)), 32, (b_amx + (((panel * nb) + b) * 512)));
                    int32_t wqs7[16];
                    const int16_t * qs_ptr = (b_qs + ((b * N_pad) + n0));
                    for (int ni = 0; (ni < 16); (++ni)) {
                        wqs7[ni] = (((int32_t)(qs_ptr[ni])) << 7);
                    }
                    ptlf_amx_merge_16x16_k32(acc_sum, acc_q, dots, (b_sc + ((b * N_pad) + n0)), wqs7, (a_sc + ((b * M_pad) + m0)));
                }
                for (size_t mi = 0; (mi < 16); (++mi)) {
                    if (((m0 + mi) >= M)) {
                        break;
                    }
                    uint16_t * dst_row = ((dst + ((m0 + mi) * N)) + n0);
                    for (size_t ni = 0; (ni < 16); (++ni)) {
                        if (((n0 + ni) >= N)) {
                            break;
                        }
                        ptlf_acc_t acc = {acc_sum[mi][ni], acc_q[mi][ni]};
                        dst_row[ni] = p16_mul(unrot_scale, ptlf_acc_finish(acc));
                    }
                }
            }
        }
    }
    free(a_u8);
    free(a_sc);
    free(b_i8);
    free(b_sc);
    free(b_qs);
    free(b_amx);
    return 1;
}
#else
static inline int ptlf_train_amx_gemm(uint16_t * dst, const uint16_t * A, const uint16_t * B, size_t M, size_t N, size_t K) {
    return ptlf_train_cuda_gemm(dst, A, B, M, N, K);
}
#endif
// GEMM backward w.r.t. X: dX[t, c] = sum_r dY[t, r] * W[r, c] (AMX or sequential W[r] access)
static inline void ptlf_p16_gemm_bwd_x(uint16_t * dX, const uint16_t * dY, const uint16_t * W, size_t n_tokens, size_t n_rows, size_t n_cols) {
#if defined(PTLF_HAVE_CUDA)
    if (((n_tokens > 0) && ((n_rows > 0) && ((n_cols > 0) && ptlf_cuda_enabled())))) {
        uint16_t * W_T = ((uint16_t *)(malloc(((n_cols * n_rows) * sizeof(uint16_t)))));
        if (W_T) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (size_t c = 0; (c < n_cols); (++c)) {
                uint16_t * wt_row = (W_T + (c * n_rows));
                for (size_t r = 0; (r < n_rows); (++r)) {
                    wt_row[r] = W[((r * n_cols) + c)];
                }
            }
            int ok = ptlf_train_amx_gemm(dX, dY, W_T, n_tokens, n_cols, n_rows);
            free(W_T);
            if (ok) {
                return;
            }
        }
    }
#endif
#if defined(__AMX_TILE__) && defined(__AMX_INT8__) && defined(__linux__) && defined(__AVX512F__) && defined(__AVX512DQ__)
    if (((n_tokens > 0) && ((n_rows > 0) && ((n_cols > 0) && ptlf_amx_enable_once())))) {
        uint16_t * W_T = ((uint16_t *)(malloc(((n_cols * n_rows) * sizeof(uint16_t)))));
        if (W_T) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (size_t c = 0; (c < n_cols); (++c)) {
                uint16_t * wt_row = (W_T + (c * n_rows));
                for (size_t r = 0; (r < n_rows); (++r)) {
                    wt_row[r] = W[((r * n_cols) + c)];
                }
            }
            int ok = ptlf_train_amx_gemm(dX, dY, W_T, n_tokens, n_cols, n_rows);
            free(W_T);
            if (ok) {
                return;
            }
        }
    }
#endif
    for (size_t t = 0; (t < n_tokens); (++t)) {
        const uint16_t * dy_t = (dY + (t * n_rows));
        uint16_t * dx_t = (dX + (t * n_cols));
        memset(dx_t, 0, (n_cols * sizeof(uint16_t)));
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
        for (size_t c0 = 0; (c0 < n_cols); c0 += 64) {
            size_t len = (((n_cols - c0) < 64) ? (n_cols - c0) : 64);
            uint16_t acc[64];
            memset(acc, 0, sizeof(acc));
            for (size_t r = 0; (r < n_rows); (++r)) {
                uint16_t dy = dy_t[r];
                if ((p16_code_r(dy) == 0)) {
                    continue;
                }
                const uint16_t * wr = ((W + (r * n_cols)) + c0);
                for (size_t i = 0; (i < len); (++i)) {
                    acc[i] = p16_add(acc[i], p16_mul(dy, wr[i]));
                }
            }
            memcpy((dx_t + c0), acc, (len * sizeof(uint16_t)));
        }
    }
}
// GEMM backward w.r.t. W: dW[r, c] = sum_t dY[t, r] * X[t, c] (AMX or writes into scratch dW)
static inline void ptlf_p16_gemm_bwd_w(uint16_t * dW, const uint16_t * dY, const uint16_t * X, size_t n_tokens, size_t n_rows, size_t n_cols) {
#if defined(PTLF_HAVE_CUDA)
    if (((n_tokens > 0) && ((n_rows > 0) && ((n_cols > 0) && ptlf_cuda_enabled())))) {
        uint16_t * dY_T = ((uint16_t *)(malloc(((n_rows * n_tokens) * sizeof(uint16_t)))));
        uint16_t * X_T = ((uint16_t *)(malloc(((n_cols * n_tokens) * sizeof(uint16_t)))));
        if ((dY_T && X_T)) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (size_t r = 0; (r < n_rows); (++r)) {
                uint16_t * dy_tr = (dY_T + (r * n_tokens));
                for (size_t t = 0; (t < n_tokens); (++t)) {
                    dy_tr[t] = dY[((t * n_rows) + r)];
                }
            }
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (size_t c = 0; (c < n_cols); (++c)) {
                uint16_t * x_tc = (X_T + (c * n_tokens));
                for (size_t t = 0; (t < n_tokens); (++t)) {
                    x_tc[t] = X[((t * n_cols) + c)];
                }
            }
            int ok = ptlf_train_amx_gemm(dW, dY_T, X_T, n_rows, n_cols, n_tokens);
            free(dY_T);
            free(X_T);
            if (ok) {
                return;
            }
        } else {
            free(dY_T);
            free(X_T);
        }
    }
#endif
#if defined(__AMX_TILE__) && defined(__AMX_INT8__) && defined(__linux__) && defined(__AVX512F__) && defined(__AVX512DQ__)
    if (((n_tokens > 0) && ((n_rows > 0) && ((n_cols > 0) && ptlf_amx_enable_once())))) {
        uint16_t * dY_T = ((uint16_t *)(malloc(((n_rows * n_tokens) * sizeof(uint16_t)))));
        uint16_t * X_T = ((uint16_t *)(malloc(((n_cols * n_tokens) * sizeof(uint16_t)))));
        if ((dY_T && X_T)) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (size_t r = 0; (r < n_rows); (++r)) {
                uint16_t * dy_tr = (dY_T + (r * n_tokens));
                for (size_t t = 0; (t < n_tokens); (++t)) {
                    dy_tr[t] = dY[((t * n_rows) + r)];
                }
            }
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (size_t c = 0; (c < n_cols); (++c)) {
                uint16_t * x_tc = (X_T + (c * n_tokens));
                for (size_t t = 0; (t < n_tokens); (++t)) {
                    x_tc[t] = X[((t * n_cols) + c)];
                }
            }
            int ok = ptlf_train_amx_gemm(dW, dY_T, X_T, n_rows, n_cols, n_tokens);
            free(dY_T);
            free(X_T);
            if (ok) {
                return;
            }
        } else {
            free(dY_T);
            free(X_T);
        }
    }
#endif
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (size_t r = 0; (r < n_rows); (++r)) {
        uint16_t * dw_row = (dW + (r * n_cols));
        memset(dw_row, 0, (n_cols * sizeof(uint16_t)));
        for (size_t t = 0; (t < n_tokens); (++t)) {
            uint16_t dy = dY[((t * n_rows) + r)];
            if ((p16_code_r(dy) == 0)) {
                continue;
            }
            const uint16_t * xt = (X + (t * n_cols));
            for (size_t c = 0; (c < n_cols); (++c)) {
                dw_row[c] = p16_add(dw_row[c], p16_mul(dy, xt[c]));
            }
        }
    }
}
// RMSNorm forward saving irms[n_tokens]
static inline void ptlf_p16_rmsnorm_fwd_save(uint16_t * dst, uint16_t * irms_out, const uint16_t * x, const uint16_t * gamma, uint16_t eps, size_t n_tokens, size_t n_cols) {
    const uint16_t n_p16 = p16_of_pos_int(((int32_t)(n_cols)));
    for (size_t t = 0; (t < n_tokens); (++t)) {
        const uint16_t * px = (x + (t * n_cols));
        uint16_t * pd = (dst + (t * n_cols));
        uint16_t * sq = ((uint16_t *)(malloc((n_cols * sizeof(uint16_t)))));
        ptlf_p16_mul_vec(sq, px, px, n_cols);
        uint16_t mean_sq = p16_div(p16_sum_n(sq, n_cols), n_p16);
        free(sq);
        uint16_t irms = p16_rsqrt(p16_add(mean_sq, eps));
        irms_out[t] = irms;
        for (size_t i = 0; (i < n_cols); (++i)) {
            pd[i] = p16_mul(px[i], irms);
        }
        if (gamma) {
            ptlf_p16_mul_vec(pd, pd, gamma, n_cols);
        }
    }
}
// RMSNorm backward: computes dx[n_tokens, n_cols] and writes dgamma[n_cols]
static inline void ptlf_p16_rmsnorm_bwd(uint16_t * dx, uint16_t * dgamma, const uint16_t * dy, const uint16_t * x, const uint16_t * gamma, const uint16_t * irms, size_t n_tokens, size_t n_cols) {
    const uint16_t n_p16 = p16_of_pos_int(((int32_t)(n_cols)));
    if (dgamma) {
        memset(dgamma, 0, (n_cols * sizeof(uint16_t)));
    }
    uint16_t * u = ((uint16_t *)(malloc((n_cols * sizeof(uint16_t)))));
    uint16_t * g = ((uint16_t *)(malloc((n_cols * sizeof(uint16_t)))));
    uint16_t * gu = ((uint16_t *)(malloc((n_cols * sizeof(uint16_t)))));
    for (size_t t = 0; (t < n_tokens); (++t)) {
        const uint16_t * px = (x + (t * n_cols));
        const uint16_t * pdy = (dy + (t * n_cols));
        uint16_t * pdx = (dx + (t * n_cols));
        uint16_t ir = irms[t];
        for (size_t i = 0; (i < n_cols); (++i)) {
            u[i] = p16_mul(px[i], ir);
            if (dgamma) {
                dgamma[i] = p16_add(dgamma[i], p16_mul(pdy[i], u[i]));
            }
            g[i] = (gamma ? p16_mul(pdy[i], gamma[i]) : pdy[i]);
            gu[i] = p16_mul(g[i], u[i]);
        }
        uint16_t dot_gu = p16_div(p16_sum_n(gu, n_cols), n_p16);
        for (size_t i = 0; (i < n_cols); (++i)) {
            pdx[i] = p16_mul(ir, p16_sub(g[i], p16_mul(u[i], dot_gu)));
        }
    }
    free(u);
    free(g);
    free(gu);
}
// Per-head RMSNorm forward/backward (Qwen3 QK-norm: [n_tokens * n_head, head_dim])
static inline void ptlf_p16_rmsnorm_head_fwd_save(uint16_t * dst, uint16_t * irms_out, const uint16_t * x, const uint16_t * gamma, uint16_t eps, size_t n_tokens, size_t n_head, size_t head_dim) {
    ptlf_p16_rmsnorm_fwd_save(dst, irms_out, x, gamma, eps, (n_tokens * n_head), head_dim);
}
static inline void ptlf_p16_rmsnorm_head_bwd(uint16_t * dx, uint16_t * dgamma, const uint16_t * dy, const uint16_t * x, const uint16_t * gamma, const uint16_t * irms, size_t n_tokens, size_t n_head, size_t head_dim) {
    ptlf_p16_rmsnorm_bwd(dx, dgamma, dy, x, gamma, irms, (n_tokens * n_head), head_dim);
}
// Pure-PTLF16 RoPE angles + forward/backward
static inline void ptlf_train_fill_rope_angles(uint16_t * angles, int32_t pos, int head_dim, uint16_t freq_base_p16) {
    const uint16_t ln_base = p16_ln(freq_base_p16);
    const uint16_t hd_p16 = p16_of_pos_int(head_dim);
    const uint16_t pos_p16 = ((pos == 0) ? 0 : p16_of_pos_int(pos));
    for (int i = 0; (i < head_dim); i += 2) {
        uint16_t exp_arg = ((i == 0) ? 0 : p16_neg(p16_mul(ln_base, p16_div(p16_of_pos_int(i), hd_p16))));
        uint16_t inv_freq = ((i == 0) ? PTLF_ONE16 : p16_exp(exp_arg));
        uint16_t theta = p16_mul(pos_p16, inv_freq);
        uint16_t s = 0;
        uint16_t c = PTLF_ONE16;
        p16_sincos(theta, (&s), (&c));
        angles[i] = c;
        angles[(i + 1)] = s;
    }
}
static inline void ptlf_train_fill_rope_angles_ex(uint16_t * angles, int32_t pos, int head_dim, uint16_t freq_base_p16, const uint32_t * rope_step, const uint16_t * sin_qtr) {
    if (((rope_step != NULL) && (sin_qtr != NULL))) {
        int half = (head_dim / 2);
        uint32_t pos_u = ((uint32_t)(pos));
        for (int j = 0; (j < half); (++j)) {
            uint32_t ang = (pos_u * rope_step[j]);
            ptlf_bam_sincos_p16(ang, sin_qtr, (&angles[(2 * j)]), (&angles[((2 * j) + 1)]));
        }
        return;
    }
    ptlf_train_fill_rope_angles(angles, pos, head_dim, freq_base_p16);
}
static inline void ptlf_p16_rope_fwd_ex(uint16_t * dst, const uint16_t * x, const int32_t * pos, int head_dim, int n_heads, uint16_t freq_base_p16, int rope_type, size_t n_tokens, const uint32_t * rope_step, const uint16_t * sin_qtr) {
    uint16_t * angles = ((uint16_t *)(malloc((((size_t)(head_dim)) * sizeof(uint16_t)))));
    for (size_t t = 0; (t < n_tokens); (++t)) {
        ptlf_train_fill_rope_angles_ex(angles, pos[t], head_dim, freq_base_p16, rope_step, sin_qtr);
        for (int h = 0; (h < n_heads); (++h)) {
            const uint16_t * xh = (x + (((t * ((size_t)(n_heads))) + ((size_t)(h))) * ((size_t)(head_dim))));
            uint16_t * dh = (dst + (((t * ((size_t)(n_heads))) + ((size_t)(h))) * ((size_t)(head_dim))));
            if ((rope_type == 2)) {
                int half = (head_dim / 2);
                for (int i = 0; (i < half); (++i)) {
                    uint16_t c = angles[(2 * i)];
                    uint16_t s = angles[((2 * i) + 1)];
                    uint16_t x0 = xh[i];
                    uint16_t x1 = xh[(i + half)];
                    dh[i] = p16_sub(p16_mul(x0, c), p16_mul(x1, s));
                    dh[(i + half)] = p16_add(p16_mul(x0, s), p16_mul(x1, c));
                }
            } else {
                vk_rope(dh, angles, xh, ((size_t)(head_dim)));
            }
        }
    }
    free(angles);
}
static inline void ptlf_p16_rope_bwd_ex(uint16_t * dx, const uint16_t * dy, const int32_t * pos, int head_dim, int n_heads, uint16_t freq_base_p16, int rope_type, size_t n_tokens, const uint32_t * rope_step, const uint16_t * sin_qtr) {
    uint16_t * angles = ((uint16_t *)(malloc((((size_t)(head_dim)) * sizeof(uint16_t)))));
    for (size_t t = 0; (t < n_tokens); (++t)) {
        ptlf_train_fill_rope_angles_ex(angles, pos[t], head_dim, freq_base_p16, rope_step, sin_qtr);
        for (int h = 0; (h < n_heads); (++h)) {
            const uint16_t * yh = (dy + (((t * ((size_t)(n_heads))) + ((size_t)(h))) * ((size_t)(head_dim))));
            uint16_t * xh = (dx + (((t * ((size_t)(n_heads))) + ((size_t)(h))) * ((size_t)(head_dim))));
            if ((rope_type == 2)) {
                int half = (head_dim / 2);
                for (int i = 0; (i < half); (++i)) {
                    uint16_t c = angles[(2 * i)];
                    uint16_t s = angles[((2 * i) + 1)];
                    uint16_t y0 = yh[i];
                    uint16_t y1 = yh[(i + half)];
                    xh[i] = p16_add(p16_mul(y0, c), p16_mul(y1, s));
                    xh[(i + half)] = p16_sub(p16_mul(y1, c), p16_mul(y0, s));
                }
            } else {
                for (int i = 0; (i < (head_dim / 2)); (++i)) {
                    uint16_t c = angles[(2 * i)];
                    uint16_t s = angles[((2 * i) + 1)];
                    uint16_t y0 = yh[(2 * i)];
                    uint16_t y1 = yh[((2 * i) + 1)];
                    xh[(2 * i)] = p16_add(p16_mul(y0, c), p16_mul(y1, s));
                    xh[((2 * i) + 1)] = p16_sub(p16_mul(y1, c), p16_mul(y0, s));
                }
            }
        }
    }
    free(angles);
}
static inline void ptlf_p16_rope_fwd(uint16_t * dst, const uint16_t * x, const int32_t * pos, int head_dim, int n_heads, uint16_t freq_base_p16, int rope_type, size_t n_tokens) {
    ptlf_p16_rope_fwd_ex(dst, x, pos, head_dim, n_heads, freq_base_p16, rope_type, n_tokens, NULL, NULL);
}
static inline void ptlf_p16_rope_bwd(uint16_t * dx, const uint16_t * dy, const int32_t * pos, int head_dim, int n_heads, uint16_t freq_base_p16, int rope_type, size_t n_tokens) {
    uint16_t * angles = ((uint16_t *)(malloc((((size_t)(head_dim)) * sizeof(uint16_t)))));
    for (size_t t = 0; (t < n_tokens); (++t)) {
        ptlf_train_fill_rope_angles(angles, pos[t], head_dim, freq_base_p16);
        for (int h = 0; (h < n_heads); (++h)) {
            const uint16_t * yh = (dy + (((t * ((size_t)(n_heads))) + ((size_t)(h))) * ((size_t)(head_dim))));
            uint16_t * xh = (dx + (((t * ((size_t)(n_heads))) + ((size_t)(h))) * ((size_t)(head_dim))));
            if ((rope_type == 2)) {
                int half = (head_dim / 2);
                for (int i = 0; (i < half); (++i)) {
                    uint16_t c = angles[(2 * i)];
                    uint16_t s = angles[((2 * i) + 1)];
                    uint16_t y0 = yh[i];
                    uint16_t y1 = yh[(i + half)];
                    xh[i] = p16_add(p16_mul(y0, c), p16_mul(y1, s));
                    xh[(i + half)] = p16_sub(p16_mul(y1, c), p16_mul(y0, s));
                }
            } else {
                for (int i = 0; ((i + 1) < head_dim); i += 2) {
                    uint16_t c = angles[i];
                    uint16_t s = angles[(i + 1)];
                    uint16_t y0 = yh[i];
                    uint16_t y1 = yh[(i + 1)];
                    xh[i] = p16_add(p16_mul(y0, c), p16_mul(y1, s));
                    xh[(i + 1)] = p16_sub(p16_mul(y1, c), p16_mul(y0, s));
                }
            }
        }
    }
    free(angles);
}
// SwiGLU backward: h = silu(gate) * up
static inline void ptlf_p16_swiglu_bwd(uint16_t * dgate, uint16_t * dup, const uint16_t * dh, const uint16_t * gate, const uint16_t * up, size_t n) {
    for (size_t i = 0; (i < n); (++i)) {
        uint16_t g = gate[i];
        uint16_t u = up[i];
        uint16_t d = dh[i];
        uint16_t sig = p16_sigmoid(g);
        uint16_t sil = p16_mul(g, sig);
        uint16_t dsil = p16_mul(sig, p16_add(PTLF_ONE16, p16_mul(g, p16_sub(PTLF_ONE16, sig))));
        dup[i] = p16_mul(d, sil);
        dgate[i] = p16_mul(d, p16_mul(u, dsil));
    }
}
// Causal GQA attention forward saving probs[n_head, n_tokens, n_tokens]
static inline void ptlf_p16_causal_attn_fwd(uint16_t * out, uint16_t * probs_out, const uint16_t * q, const uint16_t * k, const uint16_t * v, int n_head, int n_head_kv, int head_dim, uint16_t attn_scale, size_t n_tokens) {
    const int q_dim = (n_head * head_dim);
    const int kv_dim = (n_head_kv * head_dim);
    const int n_rep = (n_head / n_head_kv);
    memset(probs_out, 0, (((((size_t)(n_head)) * n_tokens) * n_tokens) * sizeof(uint16_t)));
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (int h = 0; (h < n_head); (++h)) {
        const int h_kv = (h / n_rep);
        uint16_t * ph_base = (probs_out + ((((size_t)(h)) * n_tokens) * n_tokens));
        uint16_t * tmp_c = ((uint16_t *)(malloc((n_tokens * sizeof(uint16_t)))));
        for (size_t t = 0; (t < n_tokens); (++t)) {
            const uint16_t * qt = ((q + (t * ((size_t)(q_dim)))) + (((size_t)(h)) * ((size_t)(head_dim))));
            uint16_t * pt = (ph_base + (t * n_tokens));
            size_t len = (t + 1);
            for (size_t s = 0; (s < len); (++s)) {
                const uint16_t * ks = ((k + (s * ((size_t)(kv_dim)))) + (((size_t)(h_kv)) * ((size_t)(head_dim))));
                pt[s] = p16_mul(attn_scale, ptlf_p16_dot_vec(qt, ks, ((size_t)(head_dim))));
            }
            vk_softmax(pt, pt, len);
            uint16_t * oh = ((out + (t * ((size_t)(q_dim)))) + (((size_t)(h)) * ((size_t)(head_dim))));
            for (int i = 0; (i < head_dim); (++i)) {
                for (size_t s = 0; (s < len); (++s)) {
                    const uint16_t * vs = ((v + (s * ((size_t)(kv_dim)))) + (((size_t)(h_kv)) * ((size_t)(head_dim))));
                    tmp_c[s] = p16_mul(pt[s], vs[i]);
                }
                oh[i] = p16_sum_n(tmp_c, len);
            }
        }
        free(tmp_c);
    }
}
// Causal GQA attention backward
static inline void ptlf_p16_causal_attn_bwd(uint16_t * dq, uint16_t * dk, uint16_t * dv, const uint16_t * dout, const uint16_t * q, const uint16_t * k, const uint16_t * v, const uint16_t * probs, int n_head, int n_head_kv, int head_dim, uint16_t attn_scale, size_t n_tokens) {
    const int q_dim = (n_head * head_dim);
    const int kv_dim = (n_head_kv * head_dim);
    const int n_rep = (n_head / n_head_kv);
    memset(dq, 0, ((n_tokens * ((size_t)(q_dim))) * sizeof(uint16_t)));
    memset(dk, 0, ((n_tokens * ((size_t)(kv_dim))) * sizeof(uint16_t)));
    memset(dv, 0, ((n_tokens * ((size_t)(kv_dim))) * sizeof(uint16_t)));
    uint16_t * dprobs = ((uint16_t *)(malloc((n_tokens * sizeof(uint16_t)))));
    uint16_t * dscore = ((uint16_t *)(malloc((n_tokens * sizeof(uint16_t)))));
    uint16_t * tmp_pd = ((uint16_t *)(malloc((n_tokens * sizeof(uint16_t)))));
    for (int h = 0; (h < n_head); (++h)) {
        const int h_kv = (h / n_rep);
        const uint16_t * ph_base = (probs + ((((size_t)(h)) * n_tokens) * n_tokens));
        for (size_t t = 0; (t < n_tokens); (++t)) {
            const uint16_t * doh = ((dout + (t * ((size_t)(q_dim)))) + (((size_t)(h)) * ((size_t)(head_dim))));
            const uint16_t * qt = ((q + (t * ((size_t)(q_dim)))) + (((size_t)(h)) * ((size_t)(head_dim))));
            const uint16_t * pt = (ph_base + (t * n_tokens));
            size_t len = (t + 1);
            for (size_t s = 0; (s < len); (++s)) {
                const uint16_t * vs = ((v + (s * ((size_t)(kv_dim)))) + (((size_t)(h_kv)) * ((size_t)(head_dim))));
                uint16_t * dvs = ((dv + (s * ((size_t)(kv_dim)))) + (((size_t)(h_kv)) * ((size_t)(head_dim))));
                for (int i = 0; (i < head_dim); (++i)) {
                    dvs[i] = p16_add(dvs[i], p16_mul(pt[s], doh[i]));
                }
                dprobs[s] = ptlf_p16_dot_vec(doh, vs, ((size_t)(head_dim)));
                tmp_pd[s] = p16_mul(pt[s], dprobs[s]);
            }
            uint16_t ds_t = p16_sum_n(tmp_pd, len);
            for (size_t s = 0; (s < len); (++s)) {
                dscore[s] = p16_mul(attn_scale, p16_mul(pt[s], p16_sub(dprobs[s], ds_t)));
            }
            uint16_t * dqt = ((dq + (t * ((size_t)(q_dim)))) + (((size_t)(h)) * ((size_t)(head_dim))));
            for (size_t s = 0; (s < len); (++s)) {
                const uint16_t * ks = ((k + (s * ((size_t)(kv_dim)))) + (((size_t)(h_kv)) * ((size_t)(head_dim))));
                uint16_t * dks = ((dk + (s * ((size_t)(kv_dim)))) + (((size_t)(h_kv)) * ((size_t)(head_dim))));
                uint16_t ds = dscore[s];
                for (int i = 0; (i < head_dim); (++i)) {
                    dqt[i] = p16_add(dqt[i], p16_mul(ds, ks[i]));
                    dks[i] = p16_add(dks[i], p16_mul(ds, qt[i]));
                }
            }
        }
    }
    free(dprobs);
    free(dscore);
    free(tmp_pd);
}
// Bias gradient: dbias[c] = sum_t dy[t, c]
static inline void ptlf_p16_bias_bwd(uint16_t * dbias, const uint16_t * dy, size_t n_tokens, size_t n_cols) {
    if ((!dbias)) {
        return;
    }
    memset(dbias, 0, (n_cols * sizeof(uint16_t)));
    for (size_t t = 0; (t < n_tokens); (++t)) {
        ptlf_p16_add_vec(dbias, dbias, (dy + (t * n_cols)), n_cols);
    }
}
// Clamped SwiGLU forward/backward and MoE top-K router
static inline void ptlf_p16_swiglu_clamped_fwd(uint16_t * dst, const uint16_t * gate, const uint16_t * up, uint16_t alpha, uint16_t limit, size_t n) {
    const uint16_t neg_lim = p16_neg(limit);
    for (size_t i = 0; (i < n); (++i)) {
        uint16_t gx = (ptlf_p16_gt(gate[i], limit) ? limit : gate[i]);
        uint16_t uy = (ptlf_p16_gt(up[i], limit) ? limit : (ptlf_p16_gt(neg_lim, up[i]) ? neg_lim : up[i]));
        uint16_t glu = p16_mul(gx, p16_sigmoid(p16_mul(alpha, gx)));
        dst[i] = p16_mul(glu, p16_add(uy, PTLF_ONE16));
    }
}
static inline void ptlf_p16_swiglu_clamped_bwd(uint16_t * dgate, uint16_t * dup, const uint16_t * dh, const uint16_t * gate, const uint16_t * up, uint16_t alpha, uint16_t limit, size_t n) {
    const uint16_t neg_lim = p16_neg(limit);
    for (size_t i = 0; (i < n); (++i)) {
        uint16_t g = gate[i];
        uint16_t u = up[i];
        uint16_t d = dh[i];
        int g_hi = ptlf_p16_gt(g, limit);
        int u_hi = ptlf_p16_gt(u, limit);
        int u_lo = ptlf_p16_gt(neg_lim, u);
        uint16_t gx = (g_hi ? limit : g);
        uint16_t uy = (u_hi ? limit : (u_lo ? neg_lim : u));
        uint16_t ag = p16_mul(alpha, gx);
        uint16_t sig = p16_sigmoid(ag);
        uint16_t glu = p16_mul(gx, sig);
        uint16_t dglu = p16_mul(sig, p16_add(PTLF_ONE16, p16_mul(ag, p16_sub(PTLF_ONE16, sig))));
        dup[i] = ((u_hi || u_lo) ? 0 : p16_mul(d, glu));
        dgate[i] = (g_hi ? 0 : p16_mul(d, p16_mul(p16_add(uy, PTLF_ONE16), dglu)));
    }
}
static inline void ptlf_moe_route_fwd(int32_t * ids_out, uint16_t * probs_out, uint16_t * w_out, uint16_t * w_sum_out, const uint16_t * logits, size_t n_tokens, size_t n_exp, size_t topk, int norm_weights) {
    for (size_t t = 0; (t < n_tokens); (++t)) {
        uint16_t * pt = (probs_out + (t * n_exp));
        vk_softmax(pt, (logits + (t * n_exp)), n_exp);
        int32_t * id_t = (ids_out + (t * topk));
        uint16_t * w_t = (w_out + (t * topk));
        for (size_t k = 0; (k < topk); (++k)) {
            size_t best_e = 0;
            int have = 0;
            for (size_t e = 0; (e < n_exp); (++e)) {
                int used = 0;
                for (size_t j = 0; (j < k); (++j)) {
                    if ((id_t[j] == ((int32_t)(e)))) {
                        used = 1;
                        break;
                    }
                }
                if (used) {
                    continue;
                }
                if (((!have) || ptlf_p16_gt(pt[e], pt[best_e]))) {
                    best_e = e;
                    have = 1;
                }
            }
            id_t[k] = ((int32_t)(best_e));
            w_t[k] = pt[best_e];
        }
        uint16_t w_sum = p16_sum_n(w_t, topk);
        w_sum_out[t] = w_sum;
        if ((norm_weights && (w_sum != 0))) {
            for (size_t k = 0; (k < topk); (++k)) {
                w_t[k] = p16_div(w_t[k], w_sum);
            }
        }
    }
}
// Gated DeltaNet conv1d + recurrence forward/backward (BPTT)
static inline void ptlf_dn_conv_fwd(uint16_t * conv_pre, uint16_t * conv_qkv, const uint16_t * qkv_in, const uint16_t * conv1d_w, size_t n_tokens, size_t conv_ch, int d_conv) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (size_t c = 0; (c < conv_ch); (++c)) {
        const uint16_t * kw = (conv1d_w + (c * ((size_t)(d_conv))));
        for (size_t t = 0; (t < n_tokens); (++t)) {
            uint16_t acc = 0;
            for (int j = 0; (j < d_conv); (++j)) {
                int ts = (((int)(t)) - ((d_conv - 1) - j));
                if ((ts >= 0)) {
                    acc = p16_add(acc, p16_mul(qkv_in[((((size_t)(ts)) * conv_ch) + c)], kw[j]));
                }
            }
            conv_pre[((t * conv_ch) + c)] = acc;
            conv_qkv[((t * conv_ch) + c)] = p16_silu(acc);
        }
    }
}
static inline void ptlf_dn_conv_bwd(uint16_t * d_qkv_in, uint16_t * d_conv1d_w, const uint16_t * d_conv_qkv, const uint16_t * conv_pre, const uint16_t * qkv_in, const uint16_t * conv1d_w, size_t n_tokens, size_t conv_ch, int d_conv) {
    memset(d_qkv_in, 0, ((n_tokens * conv_ch) * sizeof(uint16_t)));
    memset(d_conv1d_w, 0, ((conv_ch * ((size_t)(d_conv))) * sizeof(uint16_t)));
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (size_t c = 0; (c < conv_ch); (++c)) {
        const uint16_t * kw = (conv1d_w + (c * ((size_t)(d_conv))));
        uint16_t * dkw = (d_conv1d_w + (c * ((size_t)(d_conv))));
        for (size_t t = 0; (t < n_tokens); (++t)) {
            uint16_t pre = conv_pre[((t * conv_ch) + c)];
            uint16_t sig = p16_sigmoid(pre);
            uint16_t dsil = p16_mul(sig, p16_add(PTLF_ONE16, p16_mul(pre, p16_sub(PTLF_ONE16, sig))));
            uint16_t dpre = p16_mul(d_conv_qkv[((t * conv_ch) + c)], dsil);
            for (int j = 0; (j < d_conv); (++j)) {
                int ts = (((int)(t)) - ((d_conv - 1) - j));
                if ((ts >= 0)) {
                    size_t idx_ts = ((((size_t)(ts)) * conv_ch) + c);
                    dkw[j] = p16_add(dkw[j], p16_mul(dpre, qkv_in[idx_ts]));
                    d_qkv_in[idx_ts] = p16_add(d_qkv_in[idx_ts], p16_mul(dpre, kw[j]));
                }
            }
        }
    }
}
static inline void ptlf_dn_rec_fwd(uint16_t * dn_ctx, uint16_t * S_hist, uint16_t * y_out, uint16_t * y_irms_out, const uint16_t * conv_qkv, const uint16_t * z, const uint16_t * ba, const uint16_t * ssm_dt, const uint16_t * ssm_a, const uint16_t * ssm_norm, int dk, int dv, int n_kh, int n_vh, uint16_t dn_eps, size_t n_tokens) {
    const size_t key_dim = (((size_t)(dk)) * ((size_t)(n_kh)));
    const size_t val_dim = (((size_t)(dv)) * ((size_t)(n_vh)));
    const size_t conv_ch = ((2 * key_dim) + val_dim);
    const size_t state_sz = (((size_t)(dv)) * ((size_t)(dk)));
    const uint16_t inv_sqrt_dk = p16_inv_sqrt_dim(dk);
    const uint16_t inv_dv = p16_div(PTLF_ONE16, p16_of_pos_int(dv));
    const int max_d = ((dk > dv) ? dk : dv);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (int h = 0; (h < n_vh); (++h)) {
        const int hk = (h % n_kh);
        uint16_t * q_buf = ((uint16_t *)(malloc((((size_t)(dk)) * sizeof(uint16_t)))));
        uint16_t * k_buf = ((uint16_t *)(malloc((((size_t)(dk)) * sizeof(uint16_t)))));
        uint16_t * p_buf = ((uint16_t *)(malloc((((size_t)(max_d)) * sizeof(uint16_t)))));
        for (size_t t = 0; (t < n_tokens); (++t)) {
            const uint16_t * crow = (conv_qkv + (t * conv_ch));
            const uint16_t * q_in = (crow + (((size_t)(hk)) * ((size_t)(dk))));
            const uint16_t * k_in = ((crow + key_dim) + (((size_t)(hk)) * ((size_t)(dk))));
            const uint16_t * v_in = ((crow + (2 * key_dim)) + (((size_t)(h)) * ((size_t)(dv))));
            const uint16_t * z_in = ((z + (t * val_dim)) + (((size_t)(h)) * ((size_t)(dv))));
            const uint16_t * bar = (ba + (t * ((size_t)((2 * n_vh)))));
            uint16_t beta = p16_sigmoid(bar[h]);
            uint16_t alpha_b = (ssm_dt ? p16_add(bar[(n_vh + h)], ssm_dt[h]) : bar[(n_vh + h)]);
            uint16_t g = p16_mul(ssm_a[h], p16_softplus(alpha_b));
            uint16_t decay = p16_exp(g);
            for (int i = 0; (i < dk); (++i)) {
                p_buf[i] = p16_mul(q_in[i], q_in[i]);
            }
            uint16_t q_sc = p16_mul(p16_rsqrt(p16_add(ptlf_p16_sum_n_vec(p_buf, ((size_t)(dk))), dn_eps)), inv_sqrt_dk);
            for (int i = 0; (i < dk); (++i)) {
                q_buf[i] = p16_mul(q_in[i], q_sc);
            }
            for (int i = 0; (i < dk); (++i)) {
                p_buf[i] = p16_mul(k_in[i], k_in[i]);
            }
            uint16_t k_inv = p16_rsqrt(p16_add(ptlf_p16_sum_n_vec(p_buf, ((size_t)(dk))), dn_eps));
            for (int i = 0; (i < dk); (++i)) {
                k_buf[i] = p16_mul(k_in[i], k_inv);
            }
            const uint16_t * S_prev = (S_hist + (((t * ((size_t)(n_vh))) + ((size_t)(h))) * state_sz));
            uint16_t * S_cur = (S_hist + ((((t + 1) * ((size_t)(n_vh))) + ((size_t)(h))) * state_sz));
            uint16_t * y_row = ((y_out + (t * val_dim)) + (((size_t)(h)) * ((size_t)(dv))));
            for (int j = 0; (j < dv); (++j)) {
                const uint16_t * sp_row = (S_prev + (((size_t)(j)) * ((size_t)(dk))));
                uint16_t * sc_row = (S_cur + (((size_t)(j)) * ((size_t)(dk))));
                for (int i = 0; (i < dk); (++i)) {
                    uint16_t sdec = p16_mul(sp_row[i], decay);
                    sc_row[i] = sdec;
                    p_buf[i] = p16_mul(sdec, k_buf[i]);
                }
                uint16_t v_pred = ptlf_p16_sum_n_vec(p_buf, ((size_t)(dk)));
                uint16_t delta_j = p16_mul(beta, p16_sub(v_in[j], v_pred));
                for (int i = 0; (i < dk); (++i)) {
                    uint16_t sn = p16_add(sc_row[i], p16_mul(k_buf[i], delta_j));
                    sc_row[i] = sn;
                    p_buf[i] = p16_mul(sn, q_buf[i]);
                }
                y_row[j] = ptlf_p16_sum_n_vec(p_buf, ((size_t)(dk)));
            }
            for (int j = 0; (j < dv); (++j)) {
                p_buf[j] = p16_mul(y_row[j], y_row[j]);
            }
            uint16_t y_irms = p16_rsqrt(p16_add(p16_mul(ptlf_p16_sum_n_vec(p_buf, ((size_t)(dv))), inv_dv), dn_eps));
            y_irms_out[((t * ((size_t)(n_vh))) + ((size_t)(h)))] = y_irms;
            uint16_t * drow = ((dn_ctx + (t * val_dim)) + (((size_t)(h)) * ((size_t)(dv))));
            for (int j = 0; (j < dv); (++j)) {
                uint16_t yn = p16_mul(y_row[j], y_irms);
                if (ssm_norm) {
                    yn = p16_mul(yn, ssm_norm[j]);
                }
                drow[j] = p16_mul(yn, p16_silu(z_in[j]));
            }
        }
        free(q_buf);
        free(k_buf);
        free(p_buf);
    }
}
static inline void ptlf_dn_rec_bwd(uint16_t * d_conv_qkv, uint16_t * d_z, uint16_t * d_ba, uint16_t * d_ssm_norm, uint16_t * d_ssm_a, uint16_t * d_ssm_dt, const uint16_t * d_dn_ctx, const uint16_t * S_hist, const uint16_t * y_out, const uint16_t * y_irms_out, const uint16_t * conv_qkv, const uint16_t * z, const uint16_t * ba, const uint16_t * ssm_dt, const uint16_t * ssm_a, const uint16_t * ssm_norm, int dk, int dv, int n_kh, int n_vh, uint16_t dn_eps, size_t n_tokens) {
    const size_t key_dim = (((size_t)(dk)) * ((size_t)(n_kh)));
    const size_t val_dim = (((size_t)(dv)) * ((size_t)(n_vh)));
    const size_t conv_ch = ((2 * key_dim) + val_dim);
    const size_t state_sz = (((size_t)(dv)) * ((size_t)(dk)));
    const uint16_t inv_sqrt_dk = p16_inv_sqrt_dim(dk);
    const uint16_t inv_dv = p16_div(PTLF_ONE16, p16_of_pos_int(dv));
    const int max_d = ((dk > dv) ? dk : dv);
    memset(d_conv_qkv, 0, ((n_tokens * conv_ch) * sizeof(uint16_t)));
    memset(d_z, 0, ((n_tokens * val_dim) * sizeof(uint16_t)));
    memset(d_ba, 0, ((n_tokens * ((size_t)((2 * n_vh)))) * sizeof(uint16_t)));
    memset(d_ssm_norm, 0, (((size_t)(dv)) * sizeof(uint16_t)));
    memset(d_ssm_a, 0, (((size_t)(n_vh)) * sizeof(uint16_t)));
    memset(d_ssm_dt, 0, (((size_t)(n_vh)) * sizeof(uint16_t)));
    uint16_t * adj_S = ((uint16_t *)(calloc(state_sz, sizeof(uint16_t))));
    uint16_t * q_buf = ((uint16_t *)(malloc((((size_t)(dk)) * sizeof(uint16_t)))));
    uint16_t * k_buf = ((uint16_t *)(malloc((((size_t)(dk)) * sizeof(uint16_t)))));
    uint16_t * adj_q = ((uint16_t *)(malloc((((size_t)(dk)) * sizeof(uint16_t)))));
    uint16_t * adj_k = ((uint16_t *)(malloc((((size_t)(dk)) * sizeof(uint16_t)))));
    uint16_t * adj_S_row = ((uint16_t *)(malloc((((size_t)(dk)) * sizeof(uint16_t)))));
    uint16_t * adj_o = ((uint16_t *)(malloc((((size_t)(dv)) * sizeof(uint16_t)))));
    uint16_t * g_buf = ((uint16_t *)(malloc((((size_t)(dv)) * sizeof(uint16_t)))));
    uint16_t * u_buf = ((uint16_t *)(malloc((((size_t)(dv)) * sizeof(uint16_t)))));
    uint16_t * gu_buf = ((uint16_t *)(malloc((((size_t)(dv)) * sizeof(uint16_t)))));
    uint16_t * p_buf = ((uint16_t *)(malloc((((size_t)(max_d)) * sizeof(uint16_t)))));
    for (int h = 0; (h < n_vh); (++h)) {
        const int hk = (h % n_kh);
        memset(adj_S, 0, (state_sz * sizeof(uint16_t)));
        for (int ti = (((int)(n_tokens)) - 1); (ti >= 0); (--ti)) {
            size_t t = ((size_t)(ti));
            const uint16_t * crow = (conv_qkv + (t * conv_ch));
            const uint16_t * q_in = (crow + (((size_t)(hk)) * ((size_t)(dk))));
            const uint16_t * k_in = ((crow + key_dim) + (((size_t)(hk)) * ((size_t)(dk))));
            const uint16_t * v_in = ((crow + (2 * key_dim)) + (((size_t)(h)) * ((size_t)(dv))));
            const uint16_t * z_in = ((z + (t * val_dim)) + (((size_t)(h)) * ((size_t)(dv))));
            uint16_t * dz_out = ((d_z + (t * val_dim)) + (((size_t)(h)) * ((size_t)(dv))));
            const uint16_t * dc = ((d_dn_ctx + (t * val_dim)) + (((size_t)(h)) * ((size_t)(dv))));
            const uint16_t * y_row = ((y_out + (t * val_dim)) + (((size_t)(h)) * ((size_t)(dv))));
            uint16_t y_irms = y_irms_out[((t * ((size_t)(n_vh))) + ((size_t)(h)))];
            for (int j = 0; (j < dv); (++j)) {
                uint16_t zj = z_in[j];
                uint16_t sig_z = p16_sigmoid(zj);
                uint16_t sil_z = p16_mul(zj, sig_z);
                uint16_t dsil_z = p16_mul(sig_z, p16_add(PTLF_ONE16, p16_mul(zj, p16_sub(PTLF_ONE16, sig_z))));
                uint16_t uj = p16_mul(y_row[j], y_irms);
                uint16_t ynj = (ssm_norm ? p16_mul(uj, ssm_norm[j]) : uj);
                dz_out[j] = p16_mul(dc[j], p16_mul(ynj, dsil_z));
                uint16_t dyn = p16_mul(dc[j], sil_z);
                if (ssm_norm) {
                    d_ssm_norm[j] = p16_add(d_ssm_norm[j], p16_mul(dyn, uj));
                }
                uint16_t gj = (ssm_norm ? p16_mul(dyn, ssm_norm[j]) : dyn);
                u_buf[j] = uj;
                g_buf[j] = gj;
                gu_buf[j] = p16_mul(gj, uj);
            }
            uint16_t dot_gu = p16_mul(ptlf_p16_sum_n_vec(gu_buf, ((size_t)(dv))), inv_dv);
            for (int j = 0; (j < dv); (++j)) {
                adj_o[j] = p16_mul(y_irms, p16_sub(g_buf[j], p16_mul(u_buf[j], dot_gu)));
            }
            const uint16_t * bar = (ba + (t * ((size_t)((2 * n_vh)))));
            uint16_t * dbar = (d_ba + (t * ((size_t)((2 * n_vh)))));
            uint16_t beta = p16_sigmoid(bar[h]);
            uint16_t alpha_b = (ssm_dt ? p16_add(bar[(n_vh + h)], ssm_dt[h]) : bar[(n_vh + h)]);
            uint16_t sp = p16_softplus(alpha_b);
            uint16_t decay = p16_exp(p16_mul(ssm_a[h], sp));
            for (int i = 0; (i < dk); (++i)) {
                p_buf[i] = p16_mul(q_in[i], q_in[i]);
            }
            uint16_t q_inv = p16_rsqrt(p16_add(ptlf_p16_sum_n_vec(p_buf, ((size_t)(dk))), dn_eps));
            uint16_t q_sc = p16_mul(q_inv, inv_sqrt_dk);
            for (int i = 0; (i < dk); (++i)) {
                q_buf[i] = p16_mul(q_in[i], q_sc);
            }
            for (int i = 0; (i < dk); (++i)) {
                p_buf[i] = p16_mul(k_in[i], k_in[i]);
            }
            uint16_t k_inv = p16_rsqrt(p16_add(ptlf_p16_sum_n_vec(p_buf, ((size_t)(dk))), dn_eps));
            for (int i = 0; (i < dk); (++i)) {
                k_buf[i] = p16_mul(k_in[i], k_inv);
            }
            const uint16_t * S_prev = (S_hist + (((t * ((size_t)(n_vh))) + ((size_t)(h))) * state_sz));
            const uint16_t * S_cur = (S_hist + ((((t + 1) * ((size_t)(n_vh))) + ((size_t)(h))) * state_sz));
            memset(adj_q, 0, (((size_t)(dk)) * sizeof(uint16_t)));
            memset(adj_k, 0, (((size_t)(dk)) * sizeof(uint16_t)));
            uint16_t adj_beta = 0;
            uint16_t adj_decay = 0;
            uint16_t * dcrow = (d_conv_qkv + (t * conv_ch));
            for (int j = 0; (j < dv); (++j)) {
                const uint16_t * sp_row = (S_prev + (((size_t)(j)) * ((size_t)(dk))));
                const uint16_t * sc_row = (S_cur + (((size_t)(j)) * ((size_t)(dk))));
                uint16_t * aS_row = (adj_S + (((size_t)(j)) * ((size_t)(dk))));
                for (int i = 0; (i < dk); (++i)) {
                    p_buf[i] = p16_mul(p16_mul(sp_row[i], decay), k_buf[i]);
                }
                uint16_t v_pred = ptlf_p16_sum_n_vec(p_buf, ((size_t)(dk)));
                uint16_t v_diff = p16_sub(v_in[j], v_pred);
                uint16_t delta_j = p16_mul(beta, v_diff);
                uint16_t aoj = adj_o[j];
                for (int i = 0; (i < dk); (++i)) {
                    uint16_t a_scur = p16_add(aS_row[i], p16_mul(q_buf[i], aoj));
                    adj_S_row[i] = a_scur;
                    adj_q[i] = p16_add(adj_q[i], p16_mul(sc_row[i], aoj));
                    p_buf[i] = p16_mul(k_buf[i], a_scur);
                }
                uint16_t adj_delta = ptlf_p16_sum_n_vec(p_buf, ((size_t)(dk)));
                uint16_t adj_vj = p16_mul(beta, adj_delta);
                dcrow[(((2 * key_dim) + (((size_t)(h)) * ((size_t)(dv)))) + ((size_t)(j)))] = adj_vj;
                uint16_t adj_vpred = p16_neg(adj_vj);
                adj_beta = p16_add(adj_beta, p16_mul(v_diff, adj_delta));
                for (int i = 0; (i < dk); (++i)) {
                    uint16_t sdec = p16_mul(sp_row[i], decay);
                    uint16_t a_sdec = p16_add(adj_S_row[i], p16_mul(k_buf[i], adj_vpred));
                    adj_k[i] = p16_add(adj_k[i], p16_add(p16_mul(delta_j, adj_S_row[i]), p16_mul(sdec, adj_vpred)));
                    adj_decay = p16_add(adj_decay, p16_mul(sp_row[i], a_sdec));
                    aS_row[i] = p16_mul(decay, a_sdec);
                }
            }
            for (int i = 0; (i < dk); (++i)) {
                p_buf[i] = p16_mul(adj_q[i], q_in[i]);
            }
            uint16_t coeff_q = p16_mul(p16_mul(q_inv, q_inv), ptlf_p16_sum_n_vec(p_buf, ((size_t)(dk))));
            uint16_t * dq_dst = (dcrow + (((size_t)(hk)) * ((size_t)(dk))));
            for (int i = 0; (i < dk); (++i)) {
                uint16_t dqi = p16_mul(q_sc, p16_sub(adj_q[i], p16_mul(q_in[i], coeff_q)));
                dq_dst[i] = p16_add(dq_dst[i], dqi);
            }
            for (int i = 0; (i < dk); (++i)) {
                p_buf[i] = p16_mul(adj_k[i], k_in[i]);
            }
            uint16_t coeff_k = p16_mul(p16_mul(k_inv, k_inv), ptlf_p16_sum_n_vec(p_buf, ((size_t)(dk))));
            uint16_t * dk_dst = ((dcrow + key_dim) + (((size_t)(hk)) * ((size_t)(dk))));
            for (int i = 0; (i < dk); (++i)) {
                uint16_t dki = p16_mul(k_inv, p16_sub(adj_k[i], p16_mul(k_in[i], coeff_k)));
                dk_dst[i] = p16_add(dk_dst[i], dki);
            }
            dbar[h] = p16_mul(adj_beta, p16_mul(beta, p16_sub(PTLF_ONE16, beta)));
            uint16_t adj_g = p16_mul(adj_decay, decay);
            d_ssm_a[h] = p16_add(d_ssm_a[h], p16_mul(adj_g, sp));
            uint16_t adj_ab = p16_mul(p16_mul(adj_g, ssm_a[h]), p16_sigmoid(alpha_b));
            dbar[(n_vh + h)] = adj_ab;
            if (ssm_dt) {
                d_ssm_dt[h] = p16_add(d_ssm_dt[h], adj_ab);
            }
        }
    }
    free(adj_S);
    free(q_buf);
    free(k_buf);
    free(adj_q);
    free(adj_k);
    free(adj_S_row);
    free(adj_o);
    free(g_buf);
    free(u_buf);
    free(gu_buf);
    free(p_buf);
}
// Orthonormal Hadamard H*D forward and D*H inverse per 32-element block (ptlf_train.v)
static inline void ptlf_had32_fwd_row(uint16_t * dst, const uint16_t * src, size_t n_cols) {
    const uint16_t c5 = p16_sqrt(had_trib_corr_c(5));
    size_t off = 0;
    for (; ((off + 32) <= n_cols); off += 32) {
        uint16_t tmp[32];
        p16_pad_rot32(tmp, (src + off), 32);
        for (size_t i = 0; (i < 32); (++i)) {
            dst[(off + i)] = p16_mul(tmp[i], c5);
        }
    }
    if (((off < n_cols) && (dst != src))) {
        memcpy((dst + off), (src + off), ((n_cols - off) * sizeof(uint16_t)));
    }
}
static inline void ptlf_had32_inv_row(uint16_t * dst, const uint16_t * src, size_t n_cols) {
    const uint16_t c5 = p16_sqrt(had_trib_corr_c(5));
    size_t off = 0;
    for (; ((off + 32) <= n_cols); off += 32) {
        uint16_t tmp[32];
        memcpy(tmp, (src + off), (32 * sizeof(uint16_t)));
        p16_fwht(5, tmp);
        for (size_t i = 0; (i < 32); (++i)) {
            uint16_t v = p16_mul(p16_shift_rung(-3, tmp[i]), c5);
            dst[(off + i)] = (((PTLF_HAD32_SIGN_MASK >> i) & 1u) ? p16_neg(v) : v);
        }
    }
    if (((off < n_cols) && (dst != src))) {
        memcpy((dst + off), (src + off), ((n_cols - off) * sizeof(uint16_t)));
    }
}
static inline void ptlf_had32_fwd_mat_inplace(uint16_t * mat, size_t n_rows, size_t n_cols) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (size_t r = 0; (r < n_rows); (++r)) {
        ptlf_had32_fwd_row((mat + (r * n_cols)), (mat + (r * n_cols)), n_cols);
    }
}
static inline void ptlf_had32_inv_mat_inplace(uint16_t * mat, size_t n_rows, size_t n_cols) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (size_t r = 0; (r < n_rows); (++r)) {
        ptlf_had32_inv_row((mat + (r * n_cols)), (mat + (r * n_cols)), n_cols);
    }
}
// Lazy OpenMP-parallel zero-initialized m7 block array
static inline ptlf_m32_block_t * ptlf_train_alloc_m7_zero(size_t n_blocks) {
    ptlf_m32_block_t * blks = ((ptlf_m32_block_t *)(malloc(((n_blocks ? n_blocks : 1) * sizeof(ptlf_m32_block_t)))));
    if ((!blks)) {
        return NULL;
    }
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (size_t b = 0; (b < n_blocks); (++b)) {
        blks[b].scale = 0;
        blks[b].len = 32;
        memset(blks[b].qs, 0, 32);
    }
    return blks;
}
// Pure-PTLF16 SGD with m7-compressed momentum state
static inline void ptlf_p16_sgd_step_m7(uint16_t * w, ptlf_m32_block_t * m_m7, const uint16_t * g, uint16_t lr, uint16_t beta, uint16_t wd, size_t n, size_t n_blocks) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (size_t b = 0; (b < n_blocks); (++b)) {
        size_t off = (b * 32);
        size_t len = (((n - off) < 32) ? (n - off) : 32);
        uint16_t mb[32];
        const uint16_t ms_in = (m_m7 ? m_m7[b].scale : 0);
        for (size_t i = 0; (i < len); (++i)) {
            uint16_t gi = g[(off + i)];
            uint16_t mi_prev = ((m_m7 && ms_in) ? m32_dequant_elem(7, ms_in, m32_unpack_u8(m_m7[b].qs[i])) : 0);
            uint16_t mi = (m_m7 ? p16_add(p16_mul(beta, mi_prev), gi) : gi);
            mb[i] = mi;
            uint16_t upd = (wd ? p16_add(mi, p16_mul(wd, w[(off + i)])) : mi);
            w[(off + i)] = p16_sub(w[(off + i)], p16_mul(lr, upd));
        }
        if (m_m7) {
            uint16_t ms_out = p16_max_r_vec(mb, len);
            m_m7[b].scale = ms_out;
            m_m7[b].len = ((uint8_t)(len));
            for (size_t i = 0; (i < len); (++i)) {
                m_m7[b].qs[i] = m32_pack_u8(m32_quant_elem(7, ms_out, mb[i]));
            }
        }
    }
}
// Pure-PTLF16 AdamW step with m7-compressed moment states (ptlf_m32_block_t)
static inline void ptlf_p16_adamw_step_m7(uint16_t * w, ptlf_m32_block_t * m_m7, ptlf_m32_block_t * v_m7, const uint16_t * g, uint16_t lr, uint16_t b1, uint16_t b2, uint16_t inv_1mb1t, uint16_t inv_1mb2t, uint16_t eps, uint16_t wd, size_t n, size_t n_blocks) {
#if defined(PTLF_HAVE_CUDA)
    if (((n >= 4096) && ptlf_cuda_adamw_m7_run(w, g, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd, n, n_blocks))) {
        return;
    }
#endif
    const uint16_t omb1 = p16_sub(PTLF_ONE16, b1);
    const uint16_t omb2 = p16_sub(PTLF_ONE16, b2);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (size_t b = 0; (b < n_blocks); (++b)) {
        size_t off = (b * 32);
        size_t len = (((n - off) < 32) ? (n - off) : 32);
        uint16_t mb[32];
        uint16_t vb[32];
        const uint16_t ms_in = m_m7[b].scale;
        const uint16_t vs_in = v_m7[b].scale;
        for (size_t i = 0; (i < len); (++i)) {
            uint16_t mi_prev = (ms_in ? m32_dequant_elem(7, ms_in, m32_unpack_u8(m_m7[b].qs[i])) : 0);
            uint16_t vi_prev = (vs_in ? m32_dequant_elem(7, vs_in, m32_unpack_u8(v_m7[b].qs[i])) : 0);
            uint16_t gi = g[(off + i)];
            uint16_t mi = p16_add(p16_mul(b1, mi_prev), p16_mul(omb1, gi));
            uint16_t vi = p16_add(p16_mul(b2, vi_prev), p16_mul(omb2, p16_mul(gi, gi)));
            mb[i] = mi;
            vb[i] = vi;
            uint16_t m_hat = p16_mul(mi, inv_1mb1t);
            uint16_t v_hat = p16_mul(vi, inv_1mb2t);
            uint16_t upd = p16_mul(m_hat, p16_rsqrt(p16_add(v_hat, eps)));
            if (wd) {
                upd = p16_add(upd, p16_mul(wd, w[(off + i)]));
            }
            w[(off + i)] = p16_sub(w[(off + i)], p16_mul(lr, upd));
        }
        uint16_t ms_out = p16_max_r_vec(mb, len);
        uint16_t vs_out = p16_max_r_vec(vb, len);
        m_m7[b].scale = ms_out;
        m_m7[b].len = ((uint8_t)(len));
        v_m7[b].scale = vs_out;
        v_m7[b].len = ((uint8_t)(len));
        for (size_t i = 0; (i < len); (++i)) {
            m_m7[b].qs[i] = m32_pack_u8(m32_quant_elem(7, ms_out, mb[i]));
            v_m7[b].qs[i] = m32_pack_u8(m32_quant_elem(7, vs_out, vb[i]));
        }
    }
}
// Mutable PTLF16 parameter + lazy m7 optimizer states (zero-copy + optional H*D basis)
typedef struct {
    uint16_t * w;
    ptlf_m32_block_t * m_m7;
    ptlf_m32_block_t * v_m7;
    size_t n_rows;
    size_t n_cols;
    size_t n;
    size_t n_blocks;
    int owns_w;
    int rotated;
} ptlf_train_param_t;
typedef struct {
    ptlf_train_param_t attn_norm;
    ptlf_train_param_t attn_q_norm;
    ptlf_train_param_t attn_k_norm;
    ptlf_train_param_t wq;
    ptlf_train_param_t wk;
    ptlf_train_param_t wv;
    ptlf_train_param_t wo;
    ptlf_train_param_t bq;
    ptlf_train_param_t bk;
    ptlf_train_param_t bv;
    ptlf_train_param_t ffn_norm;
    ptlf_train_param_t w_gate;
    ptlf_train_param_t w_up;
    ptlf_train_param_t w_down;
    int n_expert;
    int n_expert_used;
    int moe_norm_weights;
    size_t ff_exp_dim;
    uint16_t swiglu_alpha;
    uint16_t swiglu_limit;
    ptlf_train_param_t ffn_gate_inp;
    ptlf_train_param_t ffn_gate_inp_b;
    ptlf_train_param_t w_gate_exps;
    ptlf_train_param_t w_up_exps;
    ptlf_train_param_t w_down_exps;
    ptlf_train_param_t w_gate_exps_b;
    ptlf_train_param_t w_up_exps_b;
    ptlf_train_param_t w_down_exps_b;
    ptlf_train_param_t w_gate_shexp;
    ptlf_train_param_t w_up_shexp;
    ptlf_train_param_t w_down_shexp;
    int is_recr;
    int dn_d_conv;
    int dn_head_k_dim;
    int dn_head_v_dim;
    int dn_n_k_heads;
    int dn_n_v_heads;
    uint16_t dn_eps;
    ptlf_train_param_t wqkv;
    ptlf_train_param_t wqkv_gate;
    ptlf_train_param_t wqkv_z;
    ptlf_train_param_t ssm_beta;
    ptlf_train_param_t ssm_alpha;
    ptlf_train_param_t ssm_ba;
    ptlf_train_param_t ssm_out;
    ptlf_train_param_t ssm_conv1d;
    ptlf_train_param_t ssm_dt;
    ptlf_train_param_t ssm_a;
    ptlf_train_param_t ssm_norm;
} ptlf_train_layer_t;
typedef struct {
    int n_layer;
    int n_embd;
    int n_ff;
    int n_head;
    int n_head_kv;
    int head_dim;
    int rope_type;
    int n_vocab;
    uint16_t freq_base_p16;
    uint16_t eps_p16;
    uint16_t attn_scale;
    int use_adamw;
    int step;
    uint16_t b1_t;
    uint16_t b2_t;
    int tied_out;
    const uint32_t * rope_step;
    const uint16_t * sin_qtr;
    uint16_t * grad_scratch;
    size_t grad_scratch_cap;
    ptlf_train_param_t tok_embd;
    ptlf_train_param_t output_norm;
    ptlf_train_param_t output_w;
    ptlf_train_layer_t * layers;
} ptlf_train_model_t;
static inline void ptlf_train_param_init(ptlf_train_param_t * p, const uint16_t * src, size_t n_rows, size_t n_cols, int inplace, int rotate, int already_rotated, size_t * max_n) {
    p->n_rows = n_rows;
    p->n_cols = n_cols;
    p->n = (n_rows * n_cols);
    p->n_blocks = ((p->n + 31) / 32);
    p->m_m7 = NULL;
    p->v_m7 = NULL;
    p->owns_w = 0;
    p->rotated = 0;
    if (((!src) || (p->n == 0))) {
        p->w = NULL;
        p->n = 0;
        p->n_blocks = 0;
        return;
    }
    if ((p->n > (*max_n))) {
        (*max_n) = p->n;
    }
    if (inplace) {
        p->w = ((uint16_t *)(((uintptr_t)(src))));
        p->owns_w = 0;
    } else {
        p->w = ((uint16_t *)(malloc((p->n * sizeof(uint16_t)))));
        memcpy(p->w, src, (p->n * sizeof(uint16_t)));
        p->owns_w = 1;
    }
    if (rotate) {
        if ((!already_rotated)) {
            ptlf_had32_fwd_mat_inplace(p->w, n_rows, n_cols);
        }
        p->rotated = 1;
    }
}
static inline void ptlf_train_param_free(ptlf_train_param_t * p) {
    if (p->owns_w) {
        free(p->w);
    }
    free(p->m_m7);
    free(p->v_m7);
    p->w = NULL;
    p->m_m7 = NULL;
    p->v_m7 = NULL;
    p->owns_w = 0;
    p->rotated = 0;
}
static inline ptlf_train_model_t * ptlf_train_model_from_packed_ex(const ptlf_packed_model_t * pm, int use_adamw, int inplace) {
    ptlf_train_model_t * tm = ((ptlf_train_model_t *)(calloc(1, sizeof(ptlf_train_model_t))));
    tm->n_layer = pm->n_layer;
    tm->n_embd = pm->n_embd;
    tm->n_ff = pm->n_ff;
    tm->n_head = pm->n_head;
    tm->n_head_kv = pm->n_head_kv;
    tm->head_dim = pm->head_dim;
    tm->rope_type = pm->rope_type;
    tm->n_vocab = pm->n_vocab;
    tm->freq_base_p16 = pm->freq_base_p16;
    tm->eps_p16 = pm->eps_p16;
    tm->attn_scale = pm->attn_scale;
    tm->use_adamw = use_adamw;
    tm->b1_t = PTLF_ONE16;
    tm->b2_t = PTLF_ONE16;
    tm->rope_step = pm->rope_step;
    tm->sin_qtr = pm->sin_qtr;
    size_t max_n = 0;
    int tied_out = ((pm->output_w_raw.data != NULL) && (pm->output_w_raw.data == pm->tok_embd));
    tm->tied_out = tied_out;
    ptlf_train_param_init((&tm->tok_embd), pm->tok_embd, ((size_t)(pm->n_vocab)), ((size_t)(pm->n_embd)), inplace, 1, 0, (&max_n));
    ptlf_train_param_init((&tm->output_norm), pm->output_norm, 1, ((size_t)(pm->n_embd)), inplace, 0, 0, (&max_n));
    if (tied_out) {
        tm->output_w = tm->tok_embd;
        tm->output_w.owns_w = 0;
    } else {
        ptlf_train_param_init((&tm->output_w), pm->output_w_raw.data, pm->output_w_raw.n_rows, pm->output_w_raw.n_cols, inplace, 1, 0, (&max_n));
    }
    tm->layers = ((ptlf_train_layer_t *)(calloc(((size_t)(pm->n_layer)), sizeof(ptlf_train_layer_t))));
    for (int l = 0; (l < pm->n_layer); (++l)) {
        const ptlf_packed_layer_t * s = (&pm->layers[l]);
        ptlf_train_layer_t * d = (&tm->layers[l]);
        ptlf_train_param_init((&d->attn_norm), s->attn_norm, 1, ((size_t)(pm->n_embd)), inplace, 0, 0, (&max_n));
        ptlf_train_param_init((&d->attn_q_norm), s->attn_q_norm, 1, ((size_t)(pm->head_dim)), inplace, 0, 0, (&max_n));
        ptlf_train_param_init((&d->attn_k_norm), s->attn_k_norm, 1, ((size_t)(pm->head_dim)), inplace, 0, 0, (&max_n));
        ptlf_train_param_init((&d->wq), s->wq_raw.data, s->wq_raw.n_rows, s->wq_raw.n_cols, inplace, 1, 0, (&max_n));
        ptlf_train_param_init((&d->wk), s->wk_raw.data, s->wk_raw.n_rows, s->wk_raw.n_cols, inplace, 1, 0, (&max_n));
        ptlf_train_param_init((&d->wv), s->wv_raw.data, s->wv_raw.n_rows, s->wv_raw.n_cols, inplace, 1, 0, (&max_n));
        ptlf_train_param_init((&d->wo), s->wo_raw.data, s->wo_raw.n_rows, s->wo_raw.n_cols, inplace, 1, 0, (&max_n));
        ptlf_train_param_init((&d->bq), s->bq, 1, s->wq_raw.n_rows, inplace, 0, 0, (&max_n));
        ptlf_train_param_init((&d->bk), s->bk, 1, s->wk_raw.n_rows, inplace, 0, 0, (&max_n));
        ptlf_train_param_init((&d->bv), s->bv, 1, s->wv_raw.n_rows, inplace, 0, 0, (&max_n));
        ptlf_train_param_init((&d->ffn_norm), s->ffn_norm, 1, ((size_t)(pm->n_embd)), inplace, 0, 0, (&max_n));
        ptlf_train_param_init((&d->w_gate), s->w_gate_raw.data, s->w_gate_raw.n_rows, s->w_gate_raw.n_cols, inplace, 1, 0, (&max_n));
        ptlf_train_param_init((&d->w_up), s->w_up_raw.data, s->w_up_raw.n_rows, s->w_up_raw.n_cols, inplace, 1, 0, (&max_n));
        ptlf_train_param_init((&d->w_down), s->w_down_raw.data, s->w_down_raw.n_rows, s->w_down_raw.n_cols, inplace, 1, 0, (&max_n));
        d->n_expert = s->n_expert;
        d->n_expert_used = s->n_expert_used;
        d->moe_norm_weights = s->moe_norm_weights;
        d->ff_exp_dim = s->w_gate_exps_raw.n_rows;
        d->swiglu_alpha = s->swiglu_alpha;
        d->swiglu_limit = s->swiglu_limit;
        ptlf_train_param_init((&d->ffn_gate_inp), s->ffn_gate_inp_raw.data, s->ffn_gate_inp_raw.n_rows, s->ffn_gate_inp_raw.n_cols, inplace, 0, 0, (&max_n));
        ptlf_train_param_init((&d->ffn_gate_inp_b), s->ffn_gate_inp_b, 1, s->ffn_gate_inp_raw.n_rows, inplace, 0, 0, (&max_n));
        size_t tmp_max = 0;
        ptlf_train_param_init((&d->w_gate_exps), s->w_gate_exps_raw.data, (s->w_gate_exps_raw.n_experts * s->w_gate_exps_raw.n_rows), s->w_gate_exps_raw.n_cols, inplace, 0, 0, (&tmp_max));
        if (d->w_gate_exps.w) {
            size_t en = (s->w_gate_exps_raw.n_rows * s->w_gate_exps_raw.n_cols);
            d->w_gate_exps.n_blocks = (s->w_gate_exps_raw.n_experts * ((en + 31) / 32));
            if ((en > max_n)) {
                max_n = en;
            }
        }
        ptlf_train_param_init((&d->w_up_exps), s->w_up_exps_raw.data, (s->w_up_exps_raw.n_experts * s->w_up_exps_raw.n_rows), s->w_up_exps_raw.n_cols, inplace, 0, 0, (&tmp_max));
        if (d->w_up_exps.w) {
            size_t en = (s->w_up_exps_raw.n_rows * s->w_up_exps_raw.n_cols);
            d->w_up_exps.n_blocks = (s->w_up_exps_raw.n_experts * ((en + 31) / 32));
            if ((en > max_n)) {
                max_n = en;
            }
        }
        ptlf_train_param_init((&d->w_down_exps), s->w_down_exps_raw.data, (s->w_down_exps_raw.n_experts * s->w_down_exps_raw.n_rows), s->w_down_exps_raw.n_cols, inplace, 0, 0, (&tmp_max));
        if (d->w_down_exps.w) {
            size_t en = (s->w_down_exps_raw.n_rows * s->w_down_exps_raw.n_cols);
            d->w_down_exps.n_blocks = (s->w_down_exps_raw.n_experts * ((en + 31) / 32));
            if ((en > max_n)) {
                max_n = en;
            }
        }
        ptlf_train_param_init((&d->w_gate_exps_b), s->w_gate_exps_b, s->w_gate_exps_raw.n_experts, s->w_gate_exps_raw.n_rows, inplace, 0, 0, (&tmp_max));
        if (d->w_gate_exps_b.w) {
            size_t en = s->w_gate_exps_raw.n_rows;
            d->w_gate_exps_b.n_blocks = (s->w_gate_exps_raw.n_experts * ((en + 31) / 32));
            if ((en > max_n)) {
                max_n = en;
            }
        }
        ptlf_train_param_init((&d->w_up_exps_b), s->w_up_exps_b, s->w_up_exps_raw.n_experts, s->w_up_exps_raw.n_rows, inplace, 0, 0, (&tmp_max));
        if (d->w_up_exps_b.w) {
            size_t en = s->w_up_exps_raw.n_rows;
            d->w_up_exps_b.n_blocks = (s->w_up_exps_raw.n_experts * ((en + 31) / 32));
            if ((en > max_n)) {
                max_n = en;
            }
        }
        ptlf_train_param_init((&d->w_down_exps_b), s->w_down_exps_b, s->w_down_exps_raw.n_experts, s->w_down_exps_raw.n_rows, inplace, 0, 0, (&tmp_max));
        if (d->w_down_exps_b.w) {
            size_t en = s->w_down_exps_raw.n_rows;
            d->w_down_exps_b.n_blocks = (s->w_down_exps_raw.n_experts * ((en + 31) / 32));
            if ((en > max_n)) {
                max_n = en;
            }
        }
        ptlf_train_param_init((&d->w_gate_shexp), s->w_gate_shexp_raw.data, s->w_gate_shexp_raw.n_rows, s->w_gate_shexp_raw.n_cols, inplace, 0, 0, (&max_n));
        ptlf_train_param_init((&d->w_up_shexp), s->w_up_shexp_raw.data, s->w_up_shexp_raw.n_rows, s->w_up_shexp_raw.n_cols, inplace, 0, 0, (&max_n));
        ptlf_train_param_init((&d->w_down_shexp), s->w_down_shexp_raw.data, s->w_down_shexp_raw.n_rows, s->w_down_shexp_raw.n_cols, inplace, 0, 0, (&max_n));
        d->is_recr = s->is_recr;
        d->dn_d_conv = s->dn_d_conv;
        d->dn_head_k_dim = s->dn_head_k_dim;
        d->dn_head_v_dim = s->dn_head_v_dim;
        d->dn_n_k_heads = s->dn_n_k_heads;
        d->dn_n_v_heads = s->dn_n_v_heads;
        d->dn_eps = s->dn_eps;
        size_t dn_conv_ch = (((((size_t)(s->dn_head_k_dim)) * ((size_t)(s->dn_n_k_heads))) * 2) + (((size_t)(s->dn_head_v_dim)) * ((size_t)(s->dn_n_v_heads))));
        ptlf_train_param_init((&d->wqkv), s->wqkv_raw.data, s->wqkv_raw.n_rows, s->wqkv_raw.n_cols, inplace, 0, 0, (&max_n));
        ptlf_train_param_init((&d->wqkv_gate), s->wqkv_gate_raw.data, s->wqkv_gate_raw.n_rows, s->wqkv_gate_raw.n_cols, inplace, 0, 0, (&max_n));
        ptlf_train_param_init((&d->wqkv_z), s->wqkv_z_raw.data, s->wqkv_z_raw.n_rows, s->wqkv_z_raw.n_cols, inplace, 0, 0, (&max_n));
        ptlf_train_param_init((&d->ssm_beta), s->ssm_beta_raw.data, s->ssm_beta_raw.n_rows, s->ssm_beta_raw.n_cols, inplace, 0, 0, (&max_n));
        ptlf_train_param_init((&d->ssm_alpha), s->ssm_alpha_raw.data, s->ssm_alpha_raw.n_rows, s->ssm_alpha_raw.n_cols, inplace, 0, 0, (&max_n));
        ptlf_train_param_init((&d->ssm_ba), s->ssm_ba_raw.data, s->ssm_ba_raw.n_rows, s->ssm_ba_raw.n_cols, inplace, 0, 0, (&max_n));
        ptlf_train_param_init((&d->ssm_out), s->ssm_out_raw.data, s->ssm_out_raw.n_rows, s->ssm_out_raw.n_cols, inplace, 0, 0, (&max_n));
        ptlf_train_param_init((&d->ssm_conv1d), s->ssm_conv1d, dn_conv_ch, ((size_t)(s->dn_d_conv)), inplace, 0, 0, (&max_n));
        ptlf_train_param_init((&d->ssm_dt), s->ssm_dt, 1, ((size_t)(s->dn_n_v_heads)), inplace, 0, 0, (&max_n));
        ptlf_train_param_init((&d->ssm_a), s->ssm_a, 1, ((size_t)(s->dn_n_v_heads)), inplace, 0, 0, (&max_n));
        ptlf_train_param_init((&d->ssm_norm), s->ssm_norm, 1, ((size_t)(s->dn_head_v_dim)), inplace, 0, 0, (&max_n));
    }
    tm->grad_scratch_cap = max_n;
    tm->grad_scratch = ((uint16_t *)(calloc((max_n ? max_n : 1), sizeof(uint16_t))));
    return tm;
}
static inline ptlf_train_model_t * ptlf_train_model_from_packed(const ptlf_packed_model_t * pm, int use_adamw) {
    return ptlf_train_model_from_packed_ex(pm, use_adamw, 0);
}
static inline void ptlf_train_model_free(ptlf_train_model_t * tm) {
    if ((!tm)) {
        return;
    }
    free(tm->grad_scratch);
    ptlf_train_param_free((&tm->tok_embd));
    ptlf_train_param_free((&tm->output_norm));
    ptlf_train_param_free((&tm->output_w));
    for (int l = 0; (l < tm->n_layer); (++l)) {
        ptlf_train_layer_t * d = (&tm->layers[l]);
        ptlf_train_param_free((&d->attn_norm));
        ptlf_train_param_free((&d->attn_q_norm));
        ptlf_train_param_free((&d->attn_k_norm));
        ptlf_train_param_free((&d->wq));
        ptlf_train_param_free((&d->wk));
        ptlf_train_param_free((&d->wv));
        ptlf_train_param_free((&d->wo));
        ptlf_train_param_free((&d->bq));
        ptlf_train_param_free((&d->bk));
        ptlf_train_param_free((&d->bv));
        ptlf_train_param_free((&d->ffn_norm));
        ptlf_train_param_free((&d->w_gate));
        ptlf_train_param_free((&d->w_up));
        ptlf_train_param_free((&d->w_down));
        ptlf_train_param_free((&d->ffn_gate_inp));
        ptlf_train_param_free((&d->ffn_gate_inp_b));
        ptlf_train_param_free((&d->w_gate_exps));
        ptlf_train_param_free((&d->w_up_exps));
        ptlf_train_param_free((&d->w_down_exps));
        ptlf_train_param_free((&d->w_gate_exps_b));
        ptlf_train_param_free((&d->w_up_exps_b));
        ptlf_train_param_free((&d->w_down_exps_b));
        ptlf_train_param_free((&d->w_gate_shexp));
        ptlf_train_param_free((&d->w_up_shexp));
        ptlf_train_param_free((&d->w_down_shexp));
        ptlf_train_param_free((&d->wqkv));
        ptlf_train_param_free((&d->wqkv_gate));
        ptlf_train_param_free((&d->wqkv_z));
        ptlf_train_param_free((&d->ssm_beta));
        ptlf_train_param_free((&d->ssm_alpha));
        ptlf_train_param_free((&d->ssm_ba));
        ptlf_train_param_free((&d->ssm_out));
        ptlf_train_param_free((&d->ssm_conv1d));
        ptlf_train_param_free((&d->ssm_dt));
        ptlf_train_param_free((&d->ssm_a));
        ptlf_train_param_free((&d->ssm_norm));
    }
    free(tm->layers);
    free(tm);
}
static inline void ptlf_train_gemm_mt(uint16_t * dst, const uint16_t * W, const uint16_t * X, size_t n_rows, size_t n_cols, size_t n_tokens) {
    if (ptlf_train_amx_gemm(dst, X, W, n_tokens, n_rows, n_cols)) {
        return;
    }
#if defined(_OPENMP)
#pragma omp parallel
    {
        int ith = omp_get_thread_num();
        int nth = omp_get_num_threads();
        size_t r0 = ((n_rows * ((size_t)(ith))) / ((size_t)(nth)));
        size_t r1 = ((n_rows * ((size_t)((ith + 1)))) / ((size_t)(nth)));
        if ((n_tokens == 1)) {
            ptlf_p16_gemv(dst, W, X, n_rows, n_cols, r0, r1);
        } else {
            ptlf_p16_gemm(dst, W, X, n_rows, n_cols, n_tokens, r0, r1);
        }
    }
#else
    if ((n_tokens == 1)) {
        ptlf_p16_gemv(dst, W, X, n_rows, n_cols, 0, n_rows);
    } else {
        ptlf_p16_gemm(dst, W, X, n_rows, n_cols, n_tokens, 0, n_rows);
    }
#endif
}
static inline void ptlf_train_param_step(ptlf_train_param_t * p, const uint16_t * g, int use_adamw, uint16_t lr, uint16_t b1, uint16_t b2, uint16_t inv_1mb1t, uint16_t inv_1mb2t, uint16_t eps, uint16_t wd) {
    if (((!p->w) || (p->n == 0))) {
        return;
    }
    if ((!p->m_m7)) {
        p->m_m7 = ptlf_train_alloc_m7_zero(p->n_blocks);
    }
    if (use_adamw) {
        if ((!p->v_m7)) {
            p->v_m7 = ptlf_train_alloc_m7_zero(p->n_blocks);
        }
        ptlf_p16_adamw_step_m7(p->w, p->m_m7, p->v_m7, g, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd, p->n, p->n_blocks);
    } else {
        ptlf_p16_sgd_step_m7(p->w, p->m_m7, g, lr, b1, wd, p->n, p->n_blocks);
    }
}
static inline void ptlf_train_param_step_slice(ptlf_train_param_t * p, size_t slice_idx, size_t slice_n, const uint16_t * g, int use_adamw, uint16_t lr, uint16_t b1, uint16_t b2, uint16_t inv_1mb1t, uint16_t inv_1mb2t, uint16_t eps, uint16_t wd) {
    if (((!p->w) || (slice_n == 0))) {
        return;
    }
    if ((!p->m_m7)) {
        p->m_m7 = ptlf_train_alloc_m7_zero(p->n_blocks);
    }
    const size_t s_blks = ((slice_n + 31) / 32);
    const size_t w_off = (slice_idx * slice_n);
    const size_t b_off = (slice_idx * s_blks);
    if (use_adamw) {
        if ((!p->v_m7)) {
            p->v_m7 = ptlf_train_alloc_m7_zero(p->n_blocks);
        }
        ptlf_p16_adamw_step_m7((p->w + w_off), (p->m_m7 + b_off), (p->v_m7 + b_off), g, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd, slice_n, s_blks);
    } else {
        ptlf_p16_sgd_step_m7((p->w + w_off), (p->m_m7 + b_off), g, lr, b1, wd, slice_n, s_blks);
    }
}
// One full forward + fused backward/update step in pure PTLF16.
static inline uint16_t ptlf_train_step(ptlf_train_model_t * tm, const int32_t * tokens, const int32_t * targets, size_t n_tokens, uint16_t lr, uint16_t wd) {
    const int L = tm->n_layer;
    const size_t E = ((size_t)(tm->n_embd));
    const size_t F = ((size_t)(tm->n_ff));
    const size_t Q = (((size_t)(tm->n_head)) * ((size_t)(tm->head_dim)));
    const size_t KV = (((size_t)(tm->n_head_kv)) * ((size_t)(tm->head_dim)));
    const size_t V = ((size_t)(tm->n_vocab));
    const uint16_t b1 = 16340;
    const uint16_t b2 = 16383;
    const uint16_t eps = 10580;
    if ((lr != 0)) {
        tm->step += 1;
        tm->b1_t = p16_mul(tm->b1_t, b1);
        tm->b2_t = p16_mul(tm->b2_t, b2);
    }
    const uint16_t inv_1mb1t = p16_div(PTLF_ONE16, p16_sub(PTLF_ONE16, tm->b1_t));
    const uint16_t inv_1mb2t = p16_div(PTLF_ONE16, p16_sub(PTLF_ONE16, tm->b2_t));
    int32_t * pos = ((int32_t *)(malloc((n_tokens * sizeof(int32_t)))));
    for (size_t t = 0; (t < n_tokens); (++t)) {
        pos[t] = ((int32_t)(t));
    }
    typedef struct {
    uint16_t * x_in;
    uint16_t * x_an;
    uint16_t * irms_a;
    uint16_t * q_pre_norm;
    uint16_t * irms_q;
    uint16_t * k_pre_norm;
    uint16_t * irms_k;
    uint16_t * q_rope;
    uint16_t * k_rope;
    uint16_t * v;
    uint16_t * probs;
    uint16_t * attn_ctx;
    uint16_t * x_mid;
    uint16_t * x_fn;
    uint16_t * irms_f;
    uint16_t * gate;
    uint16_t * up;
    uint16_t * ff_h;
    int32_t * moe_ids;
    uint16_t * moe_probs;
    uint16_t * moe_w;
    uint16_t * moe_w_sum;
    uint16_t * moe_gate;
    uint16_t * moe_up;
    uint16_t * moe_h;
    uint16_t * moe_down;
    uint16_t * sh_gate;
    uint16_t * sh_up;
    uint16_t * sh_h;
    uint16_t * dn_qkv_in;
    uint16_t * dn_z;
    uint16_t * dn_ba;
    uint16_t * dn_conv_pre;
    uint16_t * dn_conv_qkv;
    uint16_t * dn_S_hist;
    uint16_t * dn_y;
    uint16_t * dn_y_irms;
    uint16_t * dn_ctx;
    } ptlf_act_layer_t;
    ptlf_act_layer_t * acts = ((ptlf_act_layer_t *)(calloc(((size_t)(L)), sizeof(ptlf_act_layer_t))));
    uint16_t * x = ((uint16_t *)(malloc(((n_tokens * E) * sizeof(uint16_t)))));
    for (size_t t = 0; (t < n_tokens); (++t)) {
        int32_t tok = tokens[t];
        if (((tok >= 0) && (((size_t)(tok)) < V))) {
            if (tm->tok_embd.rotated) {
                ptlf_had32_inv_row((x + (t * E)), (tm->tok_embd.w + (((size_t)(tok)) * E)), E);
            } else {
                memcpy((x + (t * E)), (tm->tok_embd.w + (((size_t)(tok)) * E)), (E * sizeof(uint16_t)));
            }
        } else {
            memset((x + (t * E)), 0, (E * sizeof(uint16_t)));
        }
    }
    for (int l = 0; (l < L); (++l)) {
        ptlf_train_layer_t * ly = (&tm->layers[l]);
        ptlf_act_layer_t * ac = (&acts[l]);
        ac->x_in = ((uint16_t *)(malloc(((n_tokens * E) * sizeof(uint16_t)))));
        memcpy(ac->x_in, x, ((n_tokens * E) * sizeof(uint16_t)));
        ac->x_an = ((uint16_t *)(malloc(((n_tokens * E) * sizeof(uint16_t)))));
        ac->irms_a = ((uint16_t *)(malloc((n_tokens * sizeof(uint16_t)))));
        ptlf_p16_rmsnorm_fwd_save(ac->x_an, ac->irms_a, ac->x_in, ly->attn_norm.w, tm->eps_p16, n_tokens, E);
        if ((ly->is_recr != 0)) {
            const int dk = ly->dn_head_k_dim;
            const int dv = ly->dn_head_v_dim;
            const int n_kh = ly->dn_n_k_heads;
            const int n_vh = ly->dn_n_v_heads;
            const size_t key_dim = (((size_t)(dk)) * ((size_t)(n_kh)));
            const size_t val_dim = (((size_t)(dv)) * ((size_t)(n_vh)));
            const size_t conv_ch = ((2 * key_dim) + val_dim);
            ac->dn_qkv_in = ((uint16_t *)(malloc(((n_tokens * conv_ch) * sizeof(uint16_t)))));
            ac->dn_z = ((uint16_t *)(calloc((n_tokens * val_dim), sizeof(uint16_t))));
            if (ly->wqkv_z.w) {
                const size_t qkvz_dim = ly->wqkv_z.n_rows;
                uint16_t * qkvz = ((uint16_t *)(malloc(((n_tokens * qkvz_dim) * sizeof(uint16_t)))));
                ptlf_train_gemm_mt(qkvz, ly->wqkv_z.w, ac->x_an, qkvz_dim, E, n_tokens);
                const size_t z_off = (qkvz_dim - val_dim);
                for (size_t t = 0; (t < n_tokens); (++t)) {
                    memcpy((ac->dn_qkv_in + (t * conv_ch)), (qkvz + (t * qkvz_dim)), (conv_ch * sizeof(uint16_t)));
                    memcpy((ac->dn_z + (t * val_dim)), ((qkvz + (t * qkvz_dim)) + z_off), (val_dim * sizeof(uint16_t)));
                }
                free(qkvz);
            } else {
                ptlf_train_gemm_mt(ac->dn_qkv_in, ly->wqkv.w, ac->x_an, conv_ch, E, n_tokens);
                if (ly->wqkv_gate.w) {
                    ptlf_train_gemm_mt(ac->dn_z, ly->wqkv_gate.w, ac->x_an, val_dim, E, n_tokens);
                }
            }
            ac->dn_ba = ((uint16_t *)(calloc((n_tokens * ((size_t)((2 * n_vh)))), sizeof(uint16_t))));
            if (ly->ssm_ba.w) {
                ptlf_train_gemm_mt(ac->dn_ba, ly->ssm_ba.w, ac->x_an, ((size_t)((2 * n_vh))), E, n_tokens);
            } else {
                uint16_t * b_tmp = ((uint16_t *)(calloc((n_tokens * ((size_t)(n_vh))), sizeof(uint16_t))));
                uint16_t * a_tmp = ((uint16_t *)(calloc((n_tokens * ((size_t)(n_vh))), sizeof(uint16_t))));
                if (ly->ssm_beta.w) {
                    ptlf_train_gemm_mt(b_tmp, ly->ssm_beta.w, ac->x_an, ((size_t)(n_vh)), E, n_tokens);
                }
                if (ly->ssm_alpha.w) {
                    ptlf_train_gemm_mt(a_tmp, ly->ssm_alpha.w, ac->x_an, ((size_t)(n_vh)), E, n_tokens);
                }
                for (size_t t = 0; (t < n_tokens); (++t)) {
                    memcpy((ac->dn_ba + (t * ((size_t)((2 * n_vh))))), (b_tmp + (t * ((size_t)(n_vh)))), (((size_t)(n_vh)) * sizeof(uint16_t)));
                    memcpy(((ac->dn_ba + (t * ((size_t)((2 * n_vh))))) + ((size_t)(n_vh))), (a_tmp + (t * ((size_t)(n_vh)))), (((size_t)(n_vh)) * sizeof(uint16_t)));
                }
                free(b_tmp);
                free(a_tmp);
            }
            ac->dn_conv_pre = ((uint16_t *)(malloc(((n_tokens * conv_ch) * sizeof(uint16_t)))));
            ac->dn_conv_qkv = ((uint16_t *)(malloc(((n_tokens * conv_ch) * sizeof(uint16_t)))));
            ptlf_dn_conv_fwd(ac->dn_conv_pre, ac->dn_conv_qkv, ac->dn_qkv_in, ly->ssm_conv1d.w, n_tokens, conv_ch, ly->dn_d_conv);
            ac->dn_S_hist = ((uint16_t *)(calloc((((n_tokens + 1) * ((size_t)(n_vh))) * (((size_t)(dv)) * ((size_t)(dk)))), sizeof(uint16_t))));
            ac->dn_y = ((uint16_t *)(malloc(((n_tokens * val_dim) * sizeof(uint16_t)))));
            ac->dn_y_irms = ((uint16_t *)(malloc(((n_tokens * ((size_t)(n_vh))) * sizeof(uint16_t)))));
            ac->dn_ctx = ((uint16_t *)(malloc(((n_tokens * val_dim) * sizeof(uint16_t)))));
            ptlf_dn_rec_fwd(ac->dn_ctx, ac->dn_S_hist, ac->dn_y, ac->dn_y_irms, ac->dn_conv_qkv, ac->dn_z, ac->dn_ba, ly->ssm_dt.w, ly->ssm_a.w, ly->ssm_norm.w, dk, dv, n_kh, n_vh, ly->dn_eps, n_tokens);
            uint16_t * attn_out = ((uint16_t *)(malloc(((n_tokens * E) * sizeof(uint16_t)))));
            ptlf_train_gemm_mt(attn_out, ly->ssm_out.w, ac->dn_ctx, E, val_dim, n_tokens);
            ptlf_p16_add_vec(x, ac->x_in, attn_out, (n_tokens * E));
            free(attn_out);
        } else {
            if (ly->wq.rotated) {
                ptlf_had32_fwd_mat_inplace(ac->x_an, n_tokens, E);
            }
            uint16_t * q_pre = ((uint16_t *)(malloc(((n_tokens * Q) * sizeof(uint16_t)))));
            uint16_t * k_pre = ((uint16_t *)(malloc(((n_tokens * KV) * sizeof(uint16_t)))));
            ac->v = ((uint16_t *)(malloc(((n_tokens * KV) * sizeof(uint16_t)))));
            ptlf_train_gemm_mt(q_pre, ly->wq.w, ac->x_an, Q, E, n_tokens);
            ptlf_train_gemm_mt(k_pre, ly->wk.w, ac->x_an, KV, E, n_tokens);
            ptlf_train_gemm_mt(ac->v, ly->wv.w, ac->x_an, KV, E, n_tokens);
            for (size_t t = 0; (t < n_tokens); (++t)) {
                if (ly->bq.w) {
                    ptlf_p16_add_vec((q_pre + (t * Q)), (q_pre + (t * Q)), ly->bq.w, Q);
                }
                if (ly->bk.w) {
                    ptlf_p16_add_vec((k_pre + (t * KV)), (k_pre + (t * KV)), ly->bk.w, KV);
                }
                if (ly->bv.w) {
                    ptlf_p16_add_vec((ac->v + (t * KV)), (ac->v + (t * KV)), ly->bv.w, KV);
                }
            }
            if (ly->attn_q_norm.w) {
                ac->q_pre_norm = q_pre;
                ac->irms_q = ((uint16_t *)(malloc(((n_tokens * ((size_t)(tm->n_head))) * sizeof(uint16_t)))));
                uint16_t * q_norm = ((uint16_t *)(malloc(((n_tokens * Q) * sizeof(uint16_t)))));
                ptlf_p16_rmsnorm_head_fwd_save(q_norm, ac->irms_q, ac->q_pre_norm, ly->attn_q_norm.w, tm->eps_p16, n_tokens, ((size_t)(tm->n_head)), ((size_t)(tm->head_dim)));
                q_pre = q_norm;
            }
            if (ly->attn_k_norm.w) {
                ac->k_pre_norm = k_pre;
                ac->irms_k = ((uint16_t *)(malloc(((n_tokens * ((size_t)(tm->n_head_kv))) * sizeof(uint16_t)))));
                uint16_t * k_norm = ((uint16_t *)(malloc(((n_tokens * KV) * sizeof(uint16_t)))));
                ptlf_p16_rmsnorm_head_fwd_save(k_norm, ac->irms_k, ac->k_pre_norm, ly->attn_k_norm.w, tm->eps_p16, n_tokens, ((size_t)(tm->n_head_kv)), ((size_t)(tm->head_dim)));
                k_pre = k_norm;
            }
            ac->q_rope = ((uint16_t *)(malloc(((n_tokens * Q) * sizeof(uint16_t)))));
            ac->k_rope = ((uint16_t *)(malloc(((n_tokens * KV) * sizeof(uint16_t)))));
            ptlf_p16_rope_fwd_ex(ac->q_rope, q_pre, pos, tm->head_dim, tm->n_head, tm->freq_base_p16, tm->rope_type, n_tokens, tm->rope_step, tm->sin_qtr);
            ptlf_p16_rope_fwd_ex(ac->k_rope, k_pre, pos, tm->head_dim, tm->n_head_kv, tm->freq_base_p16, tm->rope_type, n_tokens, tm->rope_step, tm->sin_qtr);
            free(q_pre);
            free(k_pre);
            ac->probs = ((uint16_t *)(malloc((((((size_t)(tm->n_head)) * n_tokens) * n_tokens) * sizeof(uint16_t)))));
            ac->attn_ctx = ((uint16_t *)(malloc(((n_tokens * Q) * sizeof(uint16_t)))));
            ptlf_p16_causal_attn_fwd(ac->attn_ctx, ac->probs, ac->q_rope, ac->k_rope, ac->v, tm->n_head, tm->n_head_kv, tm->head_dim, tm->attn_scale, n_tokens);
            if (ly->wo.rotated) {
                ptlf_had32_fwd_mat_inplace(ac->attn_ctx, n_tokens, Q);
            }
            uint16_t * attn_out = ((uint16_t *)(malloc(((n_tokens * E) * sizeof(uint16_t)))));
            ptlf_train_gemm_mt(attn_out, ly->wo.w, ac->attn_ctx, E, Q, n_tokens);
            ptlf_p16_add_vec(x, ac->x_in, attn_out, (n_tokens * E));
            free(attn_out);
        }
        ac->x_mid = ((uint16_t *)(malloc(((n_tokens * E) * sizeof(uint16_t)))));
        memcpy(ac->x_mid, x, ((n_tokens * E) * sizeof(uint16_t)));
        ac->x_fn = ((uint16_t *)(malloc(((n_tokens * E) * sizeof(uint16_t)))));
        ac->irms_f = ((uint16_t *)(malloc((n_tokens * sizeof(uint16_t)))));
        ptlf_p16_rmsnorm_fwd_save(ac->x_fn, ac->irms_f, ac->x_mid, ly->ffn_norm.w, tm->eps_p16, n_tokens, E);
        if (((ly->n_expert > 0) && (ly->w_gate_exps.w != NULL))) {
            const size_t n_exp = ((size_t)(ly->n_expert));
            const size_t topk = ((size_t)(((ly->n_expert_used > 0) ? ly->n_expert_used : 1)));
            const size_t Fe = ly->ff_exp_dim;
            uint16_t * r_logits = ((uint16_t *)(malloc(((n_tokens * n_exp) * sizeof(uint16_t)))));
            ptlf_train_gemm_mt(r_logits, ly->ffn_gate_inp.w, ac->x_fn, n_exp, E, n_tokens);
            if (ly->ffn_gate_inp_b.w) {
                for (size_t t = 0; (t < n_tokens); (++t)) {
                    ptlf_p16_add_vec((r_logits + (t * n_exp)), (r_logits + (t * n_exp)), ly->ffn_gate_inp_b.w, n_exp);
                }
            }
            ac->moe_ids = ((int32_t *)(malloc(((n_tokens * topk) * sizeof(int32_t)))));
            ac->moe_probs = ((uint16_t *)(malloc(((n_tokens * n_exp) * sizeof(uint16_t)))));
            ac->moe_w = ((uint16_t *)(malloc(((n_tokens * topk) * sizeof(uint16_t)))));
            ac->moe_w_sum = ((uint16_t *)(malloc((n_tokens * sizeof(uint16_t)))));
            ptlf_moe_route_fwd(ac->moe_ids, ac->moe_probs, ac->moe_w, ac->moe_w_sum, r_logits, n_tokens, n_exp, topk, ly->moe_norm_weights);
            free(r_logits);
            const size_t n_slots = (n_tokens * topk);
            ac->moe_gate = ((uint16_t *)(malloc(((n_slots * Fe) * sizeof(uint16_t)))));
            ac->moe_up = ((uint16_t *)(malloc(((n_slots * Fe) * sizeof(uint16_t)))));
            ac->moe_h = ((uint16_t *)(malloc(((n_slots * Fe) * sizeof(uint16_t)))));
            ac->moe_down = ((uint16_t *)(malloc(((n_slots * E) * sizeof(uint16_t)))));
            uint16_t * ff_out = ((uint16_t *)(calloc((n_tokens * E), sizeof(uint16_t))));
            for (size_t t = 0; (t < n_tokens); (++t)) {
                const uint16_t * xt = (ac->x_fn + (t * E));
                uint16_t * ft = (ff_out + (t * E));
                for (size_t k = 0; (k < topk); (++k)) {
                    size_t slot = ((t * topk) + k);
                    size_t e = ((size_t)(ac->moe_ids[slot]));
                    uint16_t * mg = (ac->moe_gate + (slot * Fe));
                    uint16_t * mu = (ac->moe_up + (slot * Fe));
                    uint16_t * mh = (ac->moe_h + (slot * Fe));
                    uint16_t * md = (ac->moe_down + (slot * E));
                    ptlf_train_gemm_mt(mg, (ly->w_gate_exps.w + ((e * Fe) * E)), xt, Fe, E, 1);
                    ptlf_train_gemm_mt(mu, (ly->w_up_exps.w + ((e * Fe) * E)), xt, Fe, E, 1);
                    if (ly->w_gate_exps_b.w) {
                        ptlf_p16_add_vec(mg, mg, (ly->w_gate_exps_b.w + (e * Fe)), Fe);
                    }
                    if (ly->w_up_exps_b.w) {
                        ptlf_p16_add_vec(mu, mu, (ly->w_up_exps_b.w + (e * Fe)), Fe);
                    }
                    if ((ly->swiglu_alpha != 0)) {
                        ptlf_p16_swiglu_clamped_fwd(mh, mg, mu, ly->swiglu_alpha, ly->swiglu_limit, Fe);
                    } else {
                        ptlf_p16_swiglu_vec(mh, mg, mu, Fe);
                    }
                    ptlf_train_gemm_mt(md, (ly->w_down_exps.w + ((e * E) * Fe)), mh, E, Fe, 1);
                    if (ly->w_down_exps_b.w) {
                        ptlf_p16_add_vec(md, md, (ly->w_down_exps_b.w + (e * E)), E);
                    }
                    uint16_t wk = ac->moe_w[slot];
                    for (size_t c = 0; (c < E); (++c)) {
                        ft[c] = p16_add(ft[c], p16_mul(wk, md[c]));
                    }
                }
            }
            if (ly->w_gate_shexp.w) {
                const size_t Fs = ly->w_gate_shexp.n_rows;
                ac->sh_gate = ((uint16_t *)(malloc(((n_tokens * Fs) * sizeof(uint16_t)))));
                ac->sh_up = ((uint16_t *)(malloc(((n_tokens * Fs) * sizeof(uint16_t)))));
                ac->sh_h = ((uint16_t *)(malloc(((n_tokens * Fs) * sizeof(uint16_t)))));
                ptlf_train_gemm_mt(ac->sh_gate, ly->w_gate_shexp.w, ac->x_fn, Fs, E, n_tokens);
                ptlf_train_gemm_mt(ac->sh_up, ly->w_up_shexp.w, ac->x_fn, Fs, E, n_tokens);
                ptlf_p16_swiglu_vec(ac->sh_h, ac->sh_gate, ac->sh_up, (n_tokens * Fs));
                uint16_t * sh_out = ((uint16_t *)(malloc(((n_tokens * E) * sizeof(uint16_t)))));
                ptlf_train_gemm_mt(sh_out, ly->w_down_shexp.w, ac->sh_h, E, Fs, n_tokens);
                ptlf_p16_add_vec(ff_out, ff_out, sh_out, (n_tokens * E));
                free(sh_out);
            }
            ptlf_p16_add_vec(x, ac->x_mid, ff_out, (n_tokens * E));
            free(ff_out);
        } else {
            if (ly->w_gate.rotated) {
                ptlf_had32_fwd_mat_inplace(ac->x_fn, n_tokens, E);
            }
            ac->gate = ((uint16_t *)(malloc(((n_tokens * F) * sizeof(uint16_t)))));
            ac->up = ((uint16_t *)(malloc(((n_tokens * F) * sizeof(uint16_t)))));
            ac->ff_h = ((uint16_t *)(malloc(((n_tokens * F) * sizeof(uint16_t)))));
            ptlf_train_gemm_mt(ac->gate, ly->w_gate.w, ac->x_fn, F, E, n_tokens);
            ptlf_train_gemm_mt(ac->up, ly->w_up.w, ac->x_fn, F, E, n_tokens);
            ptlf_p16_swiglu_vec(ac->ff_h, ac->gate, ac->up, (n_tokens * F));
            if (ly->w_down.rotated) {
                ptlf_had32_fwd_mat_inplace(ac->ff_h, n_tokens, F);
            }
            uint16_t * ff_out = ((uint16_t *)(malloc(((n_tokens * E) * sizeof(uint16_t)))));
            ptlf_train_gemm_mt(ff_out, ly->w_down.w, ac->ff_h, E, F, n_tokens);
            ptlf_p16_add_vec(x, ac->x_mid, ff_out, (n_tokens * E));
            free(ff_out);
        }
    }
    uint16_t * x_out_norm = ((uint16_t *)(malloc(((n_tokens * E) * sizeof(uint16_t)))));
    uint16_t * irms_out = ((uint16_t *)(malloc((n_tokens * sizeof(uint16_t)))));
    ptlf_p16_rmsnorm_fwd_save(x_out_norm, irms_out, x, tm->output_norm.w, tm->eps_p16, n_tokens, E);
    if (tm->output_w.rotated) {
        ptlf_had32_fwd_mat_inplace(x_out_norm, n_tokens, E);
    }
    uint16_t * logits = ((uint16_t *)(malloc(((n_tokens * V) * sizeof(uint16_t)))));
    uint16_t * dlogits = ((uint16_t *)(malloc(((n_tokens * V) * sizeof(uint16_t)))));
    ptlf_train_gemm_mt(logits, tm->output_w.w, x_out_norm, V, E, n_tokens);
    uint16_t loss = ptlf_p16_cross_entropy_grad(dlogits, logits, targets, n_tokens, V);
    free(logits);
    if ((lr == 0)) {
        free(dlogits);
        free(x_out_norm);
        free(irms_out);
        free(x);
        for (int l = 0; (l < L); (++l)) {
            ptlf_act_layer_t * ac = (&acts[l]);
            free(ac->x_in);
            free(ac->x_an);
            free(ac->irms_a);
            free(ac->q_pre_norm);
            free(ac->irms_q);
            free(ac->k_pre_norm);
            free(ac->irms_k);
            free(ac->q_rope);
            free(ac->k_rope);
            free(ac->v);
            free(ac->probs);
            free(ac->attn_ctx);
            free(ac->x_mid);
            free(ac->x_fn);
            free(ac->irms_f);
            free(ac->gate);
            free(ac->up);
            free(ac->ff_h);
            free(ac->moe_ids);
            free(ac->moe_probs);
            free(ac->moe_w);
            free(ac->moe_w_sum);
            free(ac->moe_gate);
            free(ac->moe_up);
            free(ac->moe_h);
            free(ac->moe_down);
            free(ac->sh_gate);
            free(ac->sh_up);
            free(ac->sh_h);
            free(ac->dn_qkv_in);
            free(ac->dn_z);
            free(ac->dn_ba);
            free(ac->dn_conv_pre);
            free(ac->dn_conv_qkv);
            free(ac->dn_S_hist);
            free(ac->dn_y);
            free(ac->dn_y_irms);
            free(ac->dn_ctx);
        }
        free(acts);
        free(pos);
        return loss;
    }
    // Fused backward + immediate optimizer update per parameter using grad_scratch
    uint16_t * gbuf = tm->grad_scratch;
    uint16_t * dx_norm = ((uint16_t *)(malloc(((n_tokens * E) * sizeof(uint16_t)))));
    uint16_t * dx = ((uint16_t *)(malloc(((n_tokens * E) * sizeof(uint16_t)))));
    ptlf_p16_gemm_bwd_x(dx_norm, dlogits, tm->output_w.w, n_tokens, V, E);
    if (tm->output_w.rotated) {
        ptlf_had32_inv_mat_inplace(dx_norm, n_tokens, E);
    }
    uint16_t * g_tied = NULL;
    ptlf_p16_gemm_bwd_w(gbuf, dlogits, x_out_norm, n_tokens, V, E);
    if (tm->tied_out) {
        g_tied = ((uint16_t *)(malloc((tm->tok_embd.n * sizeof(uint16_t)))));
        memcpy(g_tied, gbuf, (tm->tok_embd.n * sizeof(uint16_t)));
    } else {
        ptlf_train_param_step((&tm->output_w), gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
    }
    free(dlogits);
    free(x_out_norm);
    ptlf_p16_rmsnorm_bwd(dx, gbuf, dx_norm, x, tm->output_norm.w, irms_out, n_tokens, E);
    ptlf_train_param_step((&tm->output_norm), gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, 0);
    free(dx_norm);
    free(irms_out);
    free(x);
    for (int l = (L - 1); (l >= 0); (--l)) {
        ptlf_train_layer_t * ly = (&tm->layers[l]);
        ptlf_act_layer_t * ac = (&acts[l]);
        if (((ly->n_expert > 0) && (ly->w_gate_exps.w != NULL))) {
            const size_t n_exp = ((size_t)(ly->n_expert));
            const size_t topk = ((size_t)(((ly->n_expert_used > 0) ? ly->n_expert_used : 1)));
            const size_t Fe = ly->ff_exp_dim;
            const size_t n_slots = (n_tokens * topk);
            uint16_t * d_x_fn = ((uint16_t *)(calloc((n_tokens * E), sizeof(uint16_t))));
            uint16_t * d_r_logits = ((uint16_t *)(calloc((n_tokens * n_exp), sizeof(uint16_t))));
            uint16_t * d_x_mid = ((uint16_t *)(malloc(((n_tokens * E) * sizeof(uint16_t)))));
            if (ly->w_gate_shexp.w) {
                const size_t Fs = ly->w_gate_shexp.n_rows;
                uint16_t * d_sh_h = ((uint16_t *)(malloc(((n_tokens * Fs) * sizeof(uint16_t)))));
                uint16_t * d_sh_g = ((uint16_t *)(malloc(((n_tokens * Fs) * sizeof(uint16_t)))));
                uint16_t * d_sh_u = ((uint16_t *)(malloc(((n_tokens * Fs) * sizeof(uint16_t)))));
                uint16_t * d_sh_x = ((uint16_t *)(malloc(((n_tokens * E) * sizeof(uint16_t)))));
                ptlf_p16_gemm_bwd_x(d_sh_h, dx, ly->w_down_shexp.w, n_tokens, E, Fs);
                ptlf_p16_gemm_bwd_w(gbuf, dx, ac->sh_h, n_tokens, E, Fs);
                ptlf_train_param_step((&ly->w_down_shexp), gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
                ptlf_p16_swiglu_bwd(d_sh_g, d_sh_u, d_sh_h, ac->sh_gate, ac->sh_up, (n_tokens * Fs));
                ptlf_p16_gemm_bwd_x(d_sh_x, d_sh_g, ly->w_gate_shexp.w, n_tokens, Fs, E);
                ptlf_p16_add_vec(d_x_fn, d_x_fn, d_sh_x, (n_tokens * E));
                ptlf_p16_gemm_bwd_x(d_sh_x, d_sh_u, ly->w_up_shexp.w, n_tokens, Fs, E);
                ptlf_p16_add_vec(d_x_fn, d_x_fn, d_sh_x, (n_tokens * E));
                ptlf_p16_gemm_bwd_w(gbuf, d_sh_g, ac->x_fn, n_tokens, Fs, E);
                ptlf_train_param_step((&ly->w_gate_shexp), gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
                ptlf_p16_gemm_bwd_w(gbuf, d_sh_u, ac->x_fn, n_tokens, Fs, E);
                ptlf_train_param_step((&ly->w_up_shexp), gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
                free(d_sh_h);
                free(d_sh_g);
                free(d_sh_u);
                free(d_sh_x);
                free(ac->sh_gate);
                free(ac->sh_up);
                free(ac->sh_h);
            }
            uint16_t * d_w = ((uint16_t *)(malloc((topk * sizeof(uint16_t)))));
            uint16_t * d_psel = ((uint16_t *)(malloc((topk * sizeof(uint16_t)))));
            uint16_t * g_full = ((uint16_t *)(calloc(n_exp, sizeof(uint16_t))));
            for (size_t t = 0; (t < n_tokens); (++t)) {
                const uint16_t * dxt = (dx + (t * E));
                const uint16_t * pt = (ac->moe_probs + (t * n_exp));
                uint16_t * drt = (d_r_logits + (t * n_exp));
                uint16_t dot_w_dw = 0;
                for (size_t k = 0; (k < topk); (++k)) {
                    size_t slot = ((t * topk) + k);
                    uint16_t dwk = ptlf_p16_dot_vec(dxt, (ac->moe_down + (slot * E)), E);
                    d_w[k] = dwk;
                    dot_w_dw = p16_add(dot_w_dw, p16_mul(ac->moe_w[slot], dwk));
                }
                uint16_t wsum = ac->moe_w_sum[t];
                memset(g_full, 0, (n_exp * sizeof(uint16_t)));
                uint16_t dot_pg = 0;
                for (size_t k = 0; (k < topk); (++k)) {
                    size_t slot = ((t * topk) + k);
                    size_t e = ((size_t)(ac->moe_ids[slot]));
                    uint16_t dpk = ((ly->moe_norm_weights && (wsum != 0)) ? p16_div(p16_sub(d_w[k], dot_w_dw), wsum) : d_w[k]);
                    d_psel[k] = dpk;
                    g_full[e] = dpk;
                    dot_pg = p16_add(dot_pg, p16_mul(pt[e], dpk));
                }
                for (size_t e = 0; (e < n_exp); (++e)) {
                    drt[e] = p16_mul(pt[e], p16_sub(g_full[e], dot_pg));
                }
            }
            free(d_w);
            free(d_psel);
            free(g_full);
            uint16_t * dx_r = ((uint16_t *)(malloc(((n_tokens * E) * sizeof(uint16_t)))));
            ptlf_p16_gemm_bwd_x(dx_r, d_r_logits, ly->ffn_gate_inp.w, n_tokens, n_exp, E);
            ptlf_p16_add_vec(d_x_fn, d_x_fn, dx_r, (n_tokens * E));
            free(dx_r);
            ptlf_p16_gemm_bwd_w(gbuf, d_r_logits, ac->x_fn, n_tokens, n_exp, E);
            ptlf_train_param_step((&ly->ffn_gate_inp), gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
            if (ly->ffn_gate_inp_b.w) {
                ptlf_p16_bias_bwd(gbuf, d_r_logits, n_tokens, n_exp);
                ptlf_train_param_step((&ly->ffn_gate_inp_b), gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, 0);
            }
            free(d_r_logits);
            uint8_t * touched = ((uint8_t *)(calloc(n_exp, sizeof(uint8_t))));
            for (size_t s = 0; (s < n_slots); (++s)) {
                touched[ac->moe_ids[s]] = 1;
            }
            size_t * e_toks = ((size_t *)(malloc((n_slots * sizeof(size_t)))));
            size_t * e_slots = ((size_t *)(malloc((n_slots * sizeof(size_t)))));
            for (size_t e = 0; (e < n_exp); (++e)) {
                if ((!touched[e])) {
                    continue;
                }
                size_t cnt = 0;
                for (size_t t = 0; (t < n_tokens); (++t)) {
                    for (size_t k = 0; (k < topk); (++k)) {
                        size_t slot = ((t * topk) + k);
                        if ((((size_t)(ac->moe_ids[slot])) == e)) {
                            e_toks[cnt] = t;
                            e_slots[cnt] = slot;
                            (++cnt);
                        }
                    }
                }
                uint16_t * e_x = ((uint16_t *)(malloc(((cnt * E) * sizeof(uint16_t)))));
                uint16_t * e_dy = ((uint16_t *)(malloc(((cnt * E) * sizeof(uint16_t)))));
                uint16_t * e_gate = ((uint16_t *)(malloc(((cnt * Fe) * sizeof(uint16_t)))));
                uint16_t * e_up = ((uint16_t *)(malloc(((cnt * Fe) * sizeof(uint16_t)))));
                uint16_t * e_h = ((uint16_t *)(malloc(((cnt * Fe) * sizeof(uint16_t)))));
                for (size_t j = 0; (j < cnt); (++j)) {
                    size_t tj = e_toks[j];
                    size_t sj = e_slots[j];
                    uint16_t wj = ac->moe_w[sj];
                    memcpy((e_x + (j * E)), (ac->x_fn + (tj * E)), (E * sizeof(uint16_t)));
                    memcpy((e_gate + (j * Fe)), (ac->moe_gate + (sj * Fe)), (Fe * sizeof(uint16_t)));
                    memcpy((e_up + (j * Fe)), (ac->moe_up + (sj * Fe)), (Fe * sizeof(uint16_t)));
                    memcpy((e_h + (j * Fe)), (ac->moe_h + (sj * Fe)), (Fe * sizeof(uint16_t)));
                    uint16_t * dyj = (e_dy + (j * E));
                    const uint16_t * dxt = (dx + (tj * E));
                    for (size_t c = 0; (c < E); (++c)) {
                        dyj[c] = p16_mul(wj, dxt[c]);
                    }
                }
                uint16_t * e_dh = ((uint16_t *)(malloc(((cnt * Fe) * sizeof(uint16_t)))));
                uint16_t * e_dg = ((uint16_t *)(malloc(((cnt * Fe) * sizeof(uint16_t)))));
                uint16_t * e_du = ((uint16_t *)(malloc(((cnt * Fe) * sizeof(uint16_t)))));
                uint16_t * e_dx = ((uint16_t *)(malloc(((cnt * E) * sizeof(uint16_t)))));
                uint16_t * e_dx2 = ((uint16_t *)(malloc(((cnt * E) * sizeof(uint16_t)))));
                ptlf_p16_gemm_bwd_x(e_dh, e_dy, (ly->w_down_exps.w + ((e * E) * Fe)), cnt, E, Fe);
                ptlf_p16_gemm_bwd_w(gbuf, e_dy, e_h, cnt, E, Fe);
                ptlf_train_param_step_slice((&ly->w_down_exps), e, (E * Fe), gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
                if (ly->w_down_exps_b.w) {
                    ptlf_p16_bias_bwd(gbuf, e_dy, cnt, E);
                    ptlf_train_param_step_slice((&ly->w_down_exps_b), e, E, gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, 0);
                }
                if ((ly->swiglu_alpha != 0)) {
                    ptlf_p16_swiglu_clamped_bwd(e_dg, e_du, e_dh, e_gate, e_up, ly->swiglu_alpha, ly->swiglu_limit, (cnt * Fe));
                } else {
                    ptlf_p16_swiglu_bwd(e_dg, e_du, e_dh, e_gate, e_up, (cnt * Fe));
                }
                ptlf_p16_gemm_bwd_x(e_dx, e_dg, (ly->w_gate_exps.w + ((e * Fe) * E)), cnt, Fe, E);
                ptlf_p16_gemm_bwd_x(e_dx2, e_du, (ly->w_up_exps.w + ((e * Fe) * E)), cnt, Fe, E);
                ptlf_p16_add_vec(e_dx, e_dx, e_dx2, (cnt * E));
                for (size_t j = 0; (j < cnt); (++j)) {
                    size_t tj = e_toks[j];
                    ptlf_p16_add_vec((d_x_fn + (tj * E)), (d_x_fn + (tj * E)), (e_dx + (j * E)), E);
                }
                ptlf_p16_gemm_bwd_w(gbuf, e_dg, e_x, cnt, Fe, E);
                ptlf_train_param_step_slice((&ly->w_gate_exps), e, (Fe * E), gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
                ptlf_p16_gemm_bwd_w(gbuf, e_du, e_x, cnt, Fe, E);
                ptlf_train_param_step_slice((&ly->w_up_exps), e, (Fe * E), gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
                if (ly->w_gate_exps_b.w) {
                    ptlf_p16_bias_bwd(gbuf, e_dg, cnt, Fe);
                    ptlf_train_param_step_slice((&ly->w_gate_exps_b), e, Fe, gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, 0);
                }
                if (ly->w_up_exps_b.w) {
                    ptlf_p16_bias_bwd(gbuf, e_du, cnt, Fe);
                    ptlf_train_param_step_slice((&ly->w_up_exps_b), e, Fe, gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, 0);
                }
                free(e_x);
                free(e_dy);
                free(e_gate);
                free(e_up);
                free(e_h);
                free(e_dh);
                free(e_dg);
                free(e_du);
                free(e_dx);
                free(e_dx2);
            }
            free(touched);
            free(e_toks);
            free(e_slots);
            ptlf_p16_rmsnorm_bwd(d_x_mid, gbuf, d_x_fn, ac->x_mid, ly->ffn_norm.w, ac->irms_f, n_tokens, E);
            ptlf_train_param_step((&ly->ffn_norm), gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, 0);
            ptlf_p16_add_vec(dx, dx, d_x_mid, (n_tokens * E));
            free(d_x_fn);
            free(d_x_mid);
            free(ac->moe_ids);
            free(ac->moe_probs);
            free(ac->moe_w);
            free(ac->moe_w_sum);
            free(ac->moe_gate);
            free(ac->moe_up);
            free(ac->moe_h);
            free(ac->moe_down);
            free(ac->x_fn);
            free(ac->irms_f);
            free(ac->x_mid);
        } else {
            uint16_t * d_ff_h = ((uint16_t *)(malloc(((n_tokens * F) * sizeof(uint16_t)))));
            uint16_t * d_gate = ((uint16_t *)(malloc(((n_tokens * F) * sizeof(uint16_t)))));
            uint16_t * d_up = ((uint16_t *)(malloc(((n_tokens * F) * sizeof(uint16_t)))));
            uint16_t * d_x_fn = ((uint16_t *)(malloc(((n_tokens * E) * sizeof(uint16_t)))));
            uint16_t * d_x_fn2 = ((uint16_t *)(malloc(((n_tokens * E) * sizeof(uint16_t)))));
            uint16_t * d_x_mid = ((uint16_t *)(malloc(((n_tokens * E) * sizeof(uint16_t)))));
            ptlf_p16_gemm_bwd_x(d_ff_h, dx, ly->w_down.w, n_tokens, E, F);
            if (ly->w_down.rotated) {
                ptlf_had32_inv_mat_inplace(d_ff_h, n_tokens, F);
            }
            ptlf_p16_gemm_bwd_w(gbuf, dx, ac->ff_h, n_tokens, E, F);
            ptlf_train_param_step((&ly->w_down), gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
            ptlf_p16_swiglu_bwd(d_gate, d_up, d_ff_h, ac->gate, ac->up, (n_tokens * F));
            ptlf_p16_gemm_bwd_x(d_x_fn, d_gate, ly->w_gate.w, n_tokens, F, E);
            ptlf_p16_gemm_bwd_x(d_x_fn2, d_up, ly->w_up.w, n_tokens, F, E);
            ptlf_p16_add_vec(d_x_fn, d_x_fn, d_x_fn2, (n_tokens * E));
            if (ly->w_gate.rotated) {
                ptlf_had32_inv_mat_inplace(d_x_fn, n_tokens, E);
            }
            ptlf_p16_gemm_bwd_w(gbuf, d_gate, ac->x_fn, n_tokens, F, E);
            ptlf_train_param_step((&ly->w_gate), gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
            ptlf_p16_gemm_bwd_w(gbuf, d_up, ac->x_fn, n_tokens, F, E);
            ptlf_train_param_step((&ly->w_up), gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
            ptlf_p16_rmsnorm_bwd(d_x_mid, gbuf, d_x_fn, ac->x_mid, ly->ffn_norm.w, ac->irms_f, n_tokens, E);
            ptlf_train_param_step((&ly->ffn_norm), gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, 0);
            ptlf_p16_add_vec(dx, dx, d_x_mid, (n_tokens * E));
            free(d_ff_h);
            free(d_gate);
            free(d_up);
            free(d_x_fn);
            free(d_x_fn2);
            free(d_x_mid);
            free(ac->gate);
            free(ac->up);
            free(ac->ff_h);
            free(ac->x_fn);
            free(ac->irms_f);
            free(ac->x_mid);
        }
        if ((ly->is_recr != 0)) {
            const int dk = ly->dn_head_k_dim;
            const int dv = ly->dn_head_v_dim;
            const int n_kh = ly->dn_n_k_heads;
            const int n_vh = ly->dn_n_v_heads;
            const size_t key_dim = (((size_t)(dk)) * ((size_t)(n_kh)));
            const size_t val_dim = (((size_t)(dv)) * ((size_t)(n_vh)));
            const size_t conv_ch = ((2 * key_dim) + val_dim);
            uint16_t * d_dn_ctx = ((uint16_t *)(malloc(((n_tokens * val_dim) * sizeof(uint16_t)))));
            ptlf_p16_gemm_bwd_x(d_dn_ctx, dx, ly->ssm_out.w, n_tokens, E, val_dim);
            ptlf_p16_gemm_bwd_w(gbuf, dx, ac->dn_ctx, n_tokens, E, val_dim);
            ptlf_train_param_step((&ly->ssm_out), gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
            uint16_t * d_conv_qkv = ((uint16_t *)(malloc(((n_tokens * conv_ch) * sizeof(uint16_t)))));
            uint16_t * d_z = ((uint16_t *)(malloc(((n_tokens * val_dim) * sizeof(uint16_t)))));
            uint16_t * d_ba = ((uint16_t *)(malloc(((n_tokens * ((size_t)((2 * n_vh)))) * sizeof(uint16_t)))));
            uint16_t * d_ssm_norm = ((uint16_t *)(malloc((((size_t)(dv)) * sizeof(uint16_t)))));
            uint16_t * d_ssm_a = ((uint16_t *)(malloc((((size_t)(n_vh)) * sizeof(uint16_t)))));
            uint16_t * d_ssm_dt = ((uint16_t *)(malloc((((size_t)(n_vh)) * sizeof(uint16_t)))));
            ptlf_dn_rec_bwd(d_conv_qkv, d_z, d_ba, d_ssm_norm, d_ssm_a, d_ssm_dt, d_dn_ctx, ac->dn_S_hist, ac->dn_y, ac->dn_y_irms, ac->dn_conv_qkv, ac->dn_z, ac->dn_ba, ly->ssm_dt.w, ly->ssm_a.w, ly->ssm_norm.w, dk, dv, n_kh, n_vh, ly->dn_eps, n_tokens);
            if (ly->ssm_norm.w) {
                memcpy(gbuf, d_ssm_norm, (((size_t)(dv)) * sizeof(uint16_t)));
                ptlf_train_param_step((&ly->ssm_norm), gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, 0);
            }
            if (ly->ssm_a.w) {
                memcpy(gbuf, d_ssm_a, (((size_t)(n_vh)) * sizeof(uint16_t)));
                ptlf_train_param_step((&ly->ssm_a), gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, 0);
            }
            if (ly->ssm_dt.w) {
                memcpy(gbuf, d_ssm_dt, (((size_t)(n_vh)) * sizeof(uint16_t)));
                ptlf_train_param_step((&ly->ssm_dt), gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, 0);
            }
            uint16_t * d_qkv_in = ((uint16_t *)(malloc(((n_tokens * conv_ch) * sizeof(uint16_t)))));
            ptlf_dn_conv_bwd(d_qkv_in, gbuf, d_conv_qkv, ac->dn_conv_pre, ac->dn_qkv_in, ly->ssm_conv1d.w, n_tokens, conv_ch, ly->dn_d_conv);
            ptlf_train_param_step((&ly->ssm_conv1d), gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
            uint16_t * dx_an = ((uint16_t *)(calloc((n_tokens * E), sizeof(uint16_t))));
            uint16_t * dx_tmp = ((uint16_t *)(malloc(((n_tokens * E) * sizeof(uint16_t)))));
            uint16_t * dx_in = ((uint16_t *)(malloc(((n_tokens * E) * sizeof(uint16_t)))));
            if (ly->wqkv_z.w) {
                const size_t qkvz_dim = ly->wqkv_z.n_rows;
                const size_t z_off = (qkvz_dim - val_dim);
                uint16_t * d_qkvz = ((uint16_t *)(calloc((n_tokens * qkvz_dim), sizeof(uint16_t))));
                for (size_t t = 0; (t < n_tokens); (++t)) {
                    memcpy((d_qkvz + (t * qkvz_dim)), (d_qkv_in + (t * conv_ch)), (conv_ch * sizeof(uint16_t)));
                    memcpy(((d_qkvz + (t * qkvz_dim)) + z_off), (d_z + (t * val_dim)), (val_dim * sizeof(uint16_t)));
                }
                ptlf_p16_gemm_bwd_x(dx_tmp, d_qkvz, ly->wqkv_z.w, n_tokens, qkvz_dim, E);
                ptlf_p16_add_vec(dx_an, dx_an, dx_tmp, (n_tokens * E));
                ptlf_p16_gemm_bwd_w(gbuf, d_qkvz, ac->x_an, n_tokens, qkvz_dim, E);
                ptlf_train_param_step((&ly->wqkv_z), gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
                free(d_qkvz);
            } else {
                ptlf_p16_gemm_bwd_x(dx_tmp, d_qkv_in, ly->wqkv.w, n_tokens, conv_ch, E);
                ptlf_p16_add_vec(dx_an, dx_an, dx_tmp, (n_tokens * E));
                ptlf_p16_gemm_bwd_w(gbuf, d_qkv_in, ac->x_an, n_tokens, conv_ch, E);
                ptlf_train_param_step((&ly->wqkv), gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
                if (ly->wqkv_gate.w) {
                    ptlf_p16_gemm_bwd_x(dx_tmp, d_z, ly->wqkv_gate.w, n_tokens, val_dim, E);
                    ptlf_p16_add_vec(dx_an, dx_an, dx_tmp, (n_tokens * E));
                    ptlf_p16_gemm_bwd_w(gbuf, d_z, ac->x_an, n_tokens, val_dim, E);
                    ptlf_train_param_step((&ly->wqkv_gate), gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
                }
            }
            if (ly->ssm_ba.w) {
                ptlf_p16_gemm_bwd_x(dx_tmp, d_ba, ly->ssm_ba.w, n_tokens, ((size_t)((2 * n_vh))), E);
                ptlf_p16_add_vec(dx_an, dx_an, dx_tmp, (n_tokens * E));
                ptlf_p16_gemm_bwd_w(gbuf, d_ba, ac->x_an, n_tokens, ((size_t)((2 * n_vh))), E);
                ptlf_train_param_step((&ly->ssm_ba), gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
            } else {
                uint16_t * d_b = ((uint16_t *)(malloc(((n_tokens * ((size_t)(n_vh))) * sizeof(uint16_t)))));
                uint16_t * d_a = ((uint16_t *)(malloc(((n_tokens * ((size_t)(n_vh))) * sizeof(uint16_t)))));
                for (size_t t = 0; (t < n_tokens); (++t)) {
                    memcpy((d_b + (t * ((size_t)(n_vh)))), (d_ba + (t * ((size_t)((2 * n_vh))))), (((size_t)(n_vh)) * sizeof(uint16_t)));
                    memcpy((d_a + (t * ((size_t)(n_vh)))), ((d_ba + (t * ((size_t)((2 * n_vh))))) + ((size_t)(n_vh))), (((size_t)(n_vh)) * sizeof(uint16_t)));
                }
                if (ly->ssm_beta.w) {
                    ptlf_p16_gemm_bwd_x(dx_tmp, d_b, ly->ssm_beta.w, n_tokens, ((size_t)(n_vh)), E);
                    ptlf_p16_add_vec(dx_an, dx_an, dx_tmp, (n_tokens * E));
                    ptlf_p16_gemm_bwd_w(gbuf, d_b, ac->x_an, n_tokens, ((size_t)(n_vh)), E);
                    ptlf_train_param_step((&ly->ssm_beta), gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
                }
                if (ly->ssm_alpha.w) {
                    ptlf_p16_gemm_bwd_x(dx_tmp, d_a, ly->ssm_alpha.w, n_tokens, ((size_t)(n_vh)), E);
                    ptlf_p16_add_vec(dx_an, dx_an, dx_tmp, (n_tokens * E));
                    ptlf_p16_gemm_bwd_w(gbuf, d_a, ac->x_an, n_tokens, ((size_t)(n_vh)), E);
                    ptlf_train_param_step((&ly->ssm_alpha), gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
                }
                free(d_b);
                free(d_a);
            }
            ptlf_p16_rmsnorm_bwd(dx_in, gbuf, dx_an, ac->x_in, ly->attn_norm.w, ac->irms_a, n_tokens, E);
            ptlf_train_param_step((&ly->attn_norm), gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, 0);
            ptlf_p16_add_vec(dx, dx, dx_in, (n_tokens * E));
            free(d_dn_ctx);
            free(d_conv_qkv);
            free(d_z);
            free(d_ba);
            free(d_ssm_norm);
            free(d_ssm_a);
            free(d_ssm_dt);
            free(d_qkv_in);
            free(dx_an);
            free(dx_tmp);
            free(dx_in);
            free(ac->dn_qkv_in);
            free(ac->dn_z);
            free(ac->dn_ba);
            free(ac->dn_conv_pre);
            free(ac->dn_conv_qkv);
            free(ac->dn_S_hist);
            free(ac->dn_y);
            free(ac->dn_y_irms);
            free(ac->dn_ctx);
            free(ac->x_an);
            free(ac->irms_a);
            free(ac->x_in);
        } else {
            uint16_t * d_ctx = ((uint16_t *)(malloc(((n_tokens * Q) * sizeof(uint16_t)))));
            uint16_t * d_qr = ((uint16_t *)(malloc(((n_tokens * Q) * sizeof(uint16_t)))));
            uint16_t * d_kr = ((uint16_t *)(malloc(((n_tokens * KV) * sizeof(uint16_t)))));
            uint16_t * d_v = ((uint16_t *)(malloc(((n_tokens * KV) * sizeof(uint16_t)))));
            uint16_t * d_q = ((uint16_t *)(malloc(((n_tokens * Q) * sizeof(uint16_t)))));
            uint16_t * d_k = ((uint16_t *)(malloc(((n_tokens * KV) * sizeof(uint16_t)))));
            ptlf_p16_gemm_bwd_x(d_ctx, dx, ly->wo.w, n_tokens, E, Q);
            if (ly->wo.rotated) {
                ptlf_had32_inv_mat_inplace(d_ctx, n_tokens, Q);
            }
            ptlf_p16_gemm_bwd_w(gbuf, dx, ac->attn_ctx, n_tokens, E, Q);
            ptlf_train_param_step((&ly->wo), gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
            ptlf_p16_causal_attn_bwd(d_qr, d_kr, d_v, d_ctx, ac->q_rope, ac->k_rope, ac->v, ac->probs, tm->n_head, tm->n_head_kv, tm->head_dim, tm->attn_scale, n_tokens);
            ptlf_p16_rope_bwd_ex(d_q, d_qr, pos, tm->head_dim, tm->n_head, tm->freq_base_p16, tm->rope_type, n_tokens, tm->rope_step, tm->sin_qtr);
            ptlf_p16_rope_bwd_ex(d_k, d_kr, pos, tm->head_dim, tm->n_head_kv, tm->freq_base_p16, tm->rope_type, n_tokens, tm->rope_step, tm->sin_qtr);
            if (ly->attn_q_norm.w) {
                uint16_t * d_q_pre = ((uint16_t *)(malloc(((n_tokens * Q) * sizeof(uint16_t)))));
                ptlf_p16_rmsnorm_head_bwd(d_q_pre, gbuf, d_q, ac->q_pre_norm, ly->attn_q_norm.w, ac->irms_q, n_tokens, ((size_t)(tm->n_head)), ((size_t)(tm->head_dim)));
                ptlf_train_param_step((&ly->attn_q_norm), gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, 0);
                memcpy(d_q, d_q_pre, ((n_tokens * Q) * sizeof(uint16_t)));
                free(d_q_pre);
                free(ac->q_pre_norm);
                free(ac->irms_q);
            }
            if (ly->attn_k_norm.w) {
                uint16_t * d_k_pre = ((uint16_t *)(malloc(((n_tokens * KV) * sizeof(uint16_t)))));
                ptlf_p16_rmsnorm_head_bwd(d_k_pre, gbuf, d_k, ac->k_pre_norm, ly->attn_k_norm.w, ac->irms_k, n_tokens, ((size_t)(tm->n_head_kv)), ((size_t)(tm->head_dim)));
                ptlf_train_param_step((&ly->attn_k_norm), gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, 0);
                memcpy(d_k, d_k_pre, ((n_tokens * KV) * sizeof(uint16_t)));
                free(d_k_pre);
                free(ac->k_pre_norm);
                free(ac->irms_k);
            }
            if (ly->bq.w) {
                ptlf_p16_bias_bwd(gbuf, d_q, n_tokens, Q);
                ptlf_train_param_step((&ly->bq), gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, 0);
            }
            if (ly->bk.w) {
                ptlf_p16_bias_bwd(gbuf, d_k, n_tokens, KV);
                ptlf_train_param_step((&ly->bk), gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, 0);
            }
            if (ly->bv.w) {
                ptlf_p16_bias_bwd(gbuf, d_v, n_tokens, KV);
                ptlf_train_param_step((&ly->bv), gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, 0);
            }
            uint16_t * dx_an = ((uint16_t *)(malloc(((n_tokens * E) * sizeof(uint16_t)))));
            uint16_t * dx_tmp = ((uint16_t *)(malloc(((n_tokens * E) * sizeof(uint16_t)))));
            uint16_t * dx_in = ((uint16_t *)(malloc(((n_tokens * E) * sizeof(uint16_t)))));
            ptlf_p16_gemm_bwd_x(dx_an, d_q, ly->wq.w, n_tokens, Q, E);
            ptlf_p16_gemm_bwd_x(dx_tmp, d_k, ly->wk.w, n_tokens, KV, E);
            ptlf_p16_add_vec(dx_an, dx_an, dx_tmp, (n_tokens * E));
            ptlf_p16_gemm_bwd_x(dx_tmp, d_v, ly->wv.w, n_tokens, KV, E);
            ptlf_p16_add_vec(dx_an, dx_an, dx_tmp, (n_tokens * E));
            if (ly->wq.rotated) {
                ptlf_had32_inv_mat_inplace(dx_an, n_tokens, E);
            }
            ptlf_p16_gemm_bwd_w(gbuf, d_q, ac->x_an, n_tokens, Q, E);
            ptlf_train_param_step((&ly->wq), gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
            ptlf_p16_gemm_bwd_w(gbuf, d_k, ac->x_an, n_tokens, KV, E);
            ptlf_train_param_step((&ly->wk), gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
            ptlf_p16_gemm_bwd_w(gbuf, d_v, ac->x_an, n_tokens, KV, E);
            ptlf_train_param_step((&ly->wv), gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
            ptlf_p16_rmsnorm_bwd(dx_in, gbuf, dx_an, ac->x_in, ly->attn_norm.w, ac->irms_a, n_tokens, E);
            ptlf_train_param_step((&ly->attn_norm), gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, 0);
            ptlf_p16_add_vec(dx, dx, dx_in, (n_tokens * E));
            free(d_ctx);
            free(d_qr);
            free(d_kr);
            free(d_v);
            free(d_q);
            free(d_k);
            free(dx_an);
            free(dx_tmp);
            free(dx_in);
            free(ac->q_rope);
            free(ac->k_rope);
            free(ac->v);
            free(ac->probs);
            free(ac->attn_ctx);
            free(ac->x_an);
            free(ac->irms_a);
            free(ac->x_in);
        }
    }
    if (tm->tok_embd.rotated) {
        ptlf_had32_fwd_mat_inplace(dx, n_tokens, E);
    }
    if (g_tied) {
        memcpy(gbuf, g_tied, (tm->tok_embd.n * sizeof(uint16_t)));
        free(g_tied);
    } else {
        memset(gbuf, 0, (tm->tok_embd.n * sizeof(uint16_t)));
    }
    for (size_t t = 0; (t < n_tokens); (++t)) {
        int32_t tok = tokens[t];
        if (((tok >= 0) && (((size_t)(tok)) < V))) {
            ptlf_p16_add_vec((gbuf + (((size_t)(tok)) * E)), (gbuf + (((size_t)(tok)) * E)), (dx + (t * E)), E);
        }
    }
    ptlf_train_param_step((&tm->tok_embd), gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
    free(dx);
    free(acts);
    free(pos);
    return loss;
}
