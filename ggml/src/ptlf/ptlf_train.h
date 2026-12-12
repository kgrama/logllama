/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. */
/* =====================================================================
 * ptlf_train.h -- Pure-PTLF16 training (H*D basis, Block-SIMD m9 GEMM,
 *                 and polynomial-packed m7 uint32_t[8] AdamW / SGD).
 *
 * OpenMP training loop orchestration header; pure-PTLF training math,
 * backward, and optimizer kernels are compiled directly to ELF64 .o via emit_mc.sh.
 * Backed by ptlf_train.v, ptlf_train_amx_moe_ssm.v, and ptlf_simd_isa.v.
 * ===================================================================== */
#ifndef PTLF_TRAIN_H
#define PTLF_TRAIN_H

#include "ptlf_lemmas.h"
#include "ptlf_simd.h"
#include "ptlf_graph.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(_OPENMP)
#include <omp.h>
#endif

/* Coq-proved OpenMP scheduler gate (ptlf_train_omp_use: no nested OMP, strictly lower wall cost) */
static inline int ptlf_train_omp_should_par(size_t work_per_item, size_t n_items) {
#if defined(_OPENMP)
    if (work_per_item == 0 || n_items <= 1) {
        return 0;
    }
    const int32_t w32 = (work_per_item > 65536u) ? 65536 : (int32_t)work_per_item;
    const int32_t n32 = (n_items > 32767u) ? 32767 : (int32_t)n_items;
    return ptlf_ext_ptlf_train_omp_use(omp_in_parallel() ? 1 : 0, omp_get_max_threads(), w32, n32) != 0;
#else
    (void)work_per_item;
    (void)n_items;
    return 0;
#endif
}
#if defined(PTLF_HAVE_CUDA)
#include "ptlf_cuda_runtime.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif
extern uint32_t p16_angle_abs_q16_mod2pi(uint16_t theta);
extern uint16_t p16_from_q15(int32_t val);
extern uint16_t p16_reduce_angle(uint16_t theta);
extern void p16_sincos(uint16_t theta, uint16_t * out_sin, uint16_t * out_cos);
extern uint16_t ptlf_p16_cross_entropy_grad(uint16_t * dlogits, const uint16_t * logits, const int32_t * targets, size_t n_tokens, size_t n_vocab);
extern void ptlf_p16_rmsnorm_fwd_save(uint16_t * dst, uint16_t * irms_out, const uint16_t * x, const uint16_t * gamma, uint16_t eps, size_t n_tokens, size_t n_cols);
extern void ptlf_p16_rmsnorm_bwd(uint16_t * dx, uint16_t * dgamma, const uint16_t * dy, const uint16_t * x, const uint16_t * gamma, const uint16_t * irms, size_t n_tokens, size_t n_cols);
extern void ptlf_p16_rmsnorm_head_fwd_save(uint16_t * dst, uint16_t * irms_out, const uint16_t * x, const uint16_t * gamma, uint16_t eps, size_t n_tokens, size_t n_head, size_t head_dim);
extern void ptlf_p16_rmsnorm_head_bwd(uint16_t * dx, uint16_t * dgamma, const uint16_t * dy, const uint16_t * x, const uint16_t * gamma, const uint16_t * irms, size_t n_tokens, size_t n_head, size_t head_dim);
extern void ptlf_train_fill_rope_angles(uint16_t * angles, int32_t pos, int head_dim, uint16_t freq_base_p16);
extern void ptlf_train_fill_rope_angles_ex(uint16_t * angles, int32_t pos, int head_dim, uint16_t freq_base_p16, const uint32_t * rope_step, const uint16_t * sin_qtr);
extern void ptlf_p16_rope_fwd_ex(uint16_t * dst, const uint16_t * x, const int32_t * pos, int head_dim, int n_heads, uint16_t freq_base_p16, int rope_type, size_t n_tokens, const uint32_t * rope_step, const uint16_t * sin_qtr);
extern void ptlf_p16_rope_bwd_ex(uint16_t * dx, const uint16_t * dy, const int32_t * pos, int head_dim, int n_heads, uint16_t freq_base_p16, int rope_type, size_t n_tokens, const uint32_t * rope_step, const uint16_t * sin_qtr);
extern void ptlf_p16_rope_fwd(uint16_t * dst, const uint16_t * x, const int32_t * pos, int head_dim, int n_heads, uint16_t freq_base_p16, int rope_type, size_t n_tokens);
extern void ptlf_p16_rope_bwd(uint16_t * dx, const uint16_t * dy, const int32_t * pos, int head_dim, int n_heads, uint16_t freq_base_p16, int rope_type, size_t n_tokens);
extern void ptlf_p16_swiglu_bwd(uint16_t * dgate, uint16_t * dup, const uint16_t * dh, const uint16_t * gate, const uint16_t * up, size_t n);
extern void ptlf_p16_bias_bwd(uint16_t * dbias, const uint16_t * dy, size_t n_tokens, size_t n_cols);
extern void ptlf_p16_swiglu_clamped_fwd(uint16_t * dst, const uint16_t * gate, const uint16_t * up, uint16_t alpha, uint16_t limit, size_t n);
extern void ptlf_p16_swiglu_clamped_bwd(uint16_t * dgate, uint16_t * dup, const uint16_t * dh, const uint16_t * gate, const uint16_t * up, uint16_t alpha, uint16_t limit, size_t n);
extern void ptlf_moe_route_fwd(int32_t * ids_out, uint16_t * probs_out, uint16_t * w_out, uint16_t * w_sum_out, const uint16_t * logits, size_t n_tokens, size_t n_exp, size_t topk, int norm_weights);
extern void ptlf_dn_conv_fwd(uint16_t * conv_pre, uint16_t * conv_qkv, const uint16_t * qkv_in, const uint16_t * conv1d_w, size_t n_tokens, size_t conv_ch, int d_conv);
extern void ptlf_dn_conv_bwd(uint16_t * d_qkv_in, uint16_t * d_conv1d_w, const uint16_t * d_conv_qkv, const uint16_t * conv_pre, const uint16_t * qkv_in, const uint16_t * conv1d_w, size_t n_tokens, size_t conv_ch, int d_conv);
extern void ptlf_had32_fwd_row(uint16_t * dst, const uint16_t * src, size_t n_cols);
extern void ptlf_had32_inv_row(uint16_t * dst, const uint16_t * src, size_t n_cols);
extern void ptlf_had32_fwd_mat_inplace(uint16_t * mat, size_t n_rows, size_t n_cols);
extern void ptlf_had32_inv_mat_inplace(uint16_t * mat, size_t n_rows, size_t n_cols);
extern void ptlf_p16_rung_step_stateless(uint16_t * w, const uint16_t * g, int32_t delta_r, size_t n);
#ifdef __cplusplus
}
#endif

/* Optional CUDA INT8 Tensor Core / DP4A training GEMM */
#if defined(PTLF_HAVE_CUDA)
static inline int ptlf_train_cuda_gemm(
        uint16_t * dst, const uint16_t * A, const uint16_t * B,
        size_t M, size_t N, size_t K) {
    if (!ptlf_cuda_enabled() || M == 0 || N == 0 || K == 0) {
        return 0;
    }
    const size_t nb = (K + 31) / 32;
    int8_t * a_i8 = (int8_t *)calloc(M * nb * 32, sizeof(int8_t));
    uint16_t * a_sc = (uint16_t *)calloc(M * nb, sizeof(uint16_t));
    int8_t * b_i8 = (int8_t *)calloc(N * nb * 32, sizeof(int8_t));
    uint16_t * b_sc = (uint16_t *)calloc(N * nb, sizeof(uint16_t));
    if (!a_i8 || !a_sc || !b_i8 || !b_sc) {
        free(a_i8);
        free(a_sc);
        free(b_i8);
        free(b_sc);
        return 0;
    }
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if(ptlf_train_omp_should_par(nb * 64u, M))
#endif
    for (size_t m = 0; m < M; ++m) {
        const uint16_t * a_row = A + m * K;
        for (size_t b = 0; b < nb; ++b) {
            size_t off = b * 32;
            size_t len = ((K - off) < 32) ? (K - off) : 32;
            uint16_t sc = ptlf_p16_max_r_vec_simd(a_row + off, len);
            a_sc[m * nb + b] = sc;
            int8_t * dst_i8 = a_i8 + (m * nb + b) * 32;
            for (size_t i = 0; i < len; ++i) {
                dst_i8[i] = (int8_t)ptlf_ext_m7_opt_quant_signed((int32_t)sc, (int32_t)a_row[off + i]);
            }
        }
    }
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if(ptlf_train_omp_should_par(nb * 64u, N))
#endif
    for (size_t n = 0; n < N; ++n) {
        const uint16_t * b_row = B + n * K;
        for (size_t b = 0; b < nb; ++b) {
            size_t off = b * 32;
            size_t len = ((K - off) < 32) ? (K - off) : 32;
            uint16_t sc = ptlf_p16_max_r_vec_simd(b_row + off, len);
            b_sc[n * nb + b] = sc;
            int8_t * dst_i8 = b_i8 + (n * nb + b) * 32;
            for (size_t i = 0; i < len; ++i) {
                dst_i8[i] = (int8_t)ptlf_ext_m7_opt_quant_signed((int32_t)sc, (int32_t)b_row[off + i]);
            }
        }
    }
    const uint16_t p128 = p16_of_pos_int(128);
    const uint16_t p127 = p16_of_pos_int(127);
    const uint16_t unrot_scale = p16_div(p16_mul(p128, p128), p16_mul(p127, p127));
    int ok = ptlf_cuda_train_gemm_run(dst, a_i8, a_sc, b_i8, b_sc, unrot_scale, (uint32_t)M, (uint32_t)N, (uint32_t)nb);
    free(a_i8);
    free(a_sc);
    free(b_i8);
    free(b_sc);
    return ok;
}
#else
static inline int ptlf_train_cuda_gemm(
        uint16_t * dst, const uint16_t * A, const uint16_t * B,
        size_t M, size_t N, size_t K) {
    (void)dst;
    (void)A;
    (void)B;
    (void)M;
    (void)N;
    (void)K;
    return 0;
}
#endif

/* Unified Block-SIMD training GEMM: dst[M, N] = A[M, K] * B[N, K]^T
 * Uses Coq-proved Rules T4 (Bm x Bn L2 blocking) and T5 (m7 int8 GEMM across all ISAs). */
static inline int ptlf_train_simd_gemm_m7(
        uint16_t * dst, const uint16_t * A, const uint16_t * B,
        size_t M, size_t N, size_t K, size_t blk_m, size_t blk_n) {
    const size_t nb = (K + 31) / 32;
    const size_t n_rows4 = (N / 4) * 4;
    const size_t n_tiles = n_rows4 / 4;
    const int sh_chunk7 = (int)ptlf_ext_m_q8_chunk_shift(7, (int32_t)nb);
    const int sh_tot7 = sh_chunk7 + 3;
    const int32_t had_off7 = ptlf_ext_m_q8_had_r_off(7);

    int8_t   * a_i8  = (int8_t   *)malloc(M * nb * 32 * sizeof(int8_t));
    int16_t  * a_rel = (int16_t  *)malloc(M * nb * sizeof(int16_t));
    int16_t  * a_q   = (int16_t  *)malloc(M * sizeof(int16_t));
    uint16_t * a_nz  = (uint16_t *)malloc(M * sizeof(uint16_t));
    int8_t   * b_i8  = (int8_t   *)malloc(N * nb * 32 * sizeof(int8_t));
    int16_t  * b_rel = (int16_t  *)malloc(N * nb * sizeof(int16_t));
    int16_t  * b_q   = (int16_t  *)malloc(N * sizeof(int16_t));
    uint16_t * b_nz  = (uint16_t *)malloc(N * sizeof(uint16_t));
    if (!a_i8 || !a_rel || !a_q || !a_nz || !b_i8 || !b_rel || !b_q || !b_nz) {
        free(a_i8); free(a_rel); free(a_q); free(a_nz);
        free(b_i8); free(b_rel); free(b_q); free(b_nz);
        return 0;
    }

#if defined(_OPENMP)
#pragma omp parallel if(ptlf_train_omp_should_par(nb * 64u, M))
#endif
    {
    uint16_t sc_stk[256];
    uint16_t * sc_heap = (nb > 256) ? (uint16_t *)malloc(nb * sizeof(uint16_t)) : NULL;
    uint16_t * sc_row = sc_heap ? sc_heap : sc_stk;
    int16_t tmp16[32];
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
    for (size_t m = 0; m < M; ++m) {
        const uint16_t * a_row = A + m * K;
        int8_t * dst_q = a_i8 + m * nb * 32;
        for (size_t b = 0; b < nb; ++b) {
            const size_t off = b * 32;
            const size_t len = ((K - off) < 32) ? (K - off) : 32;
            ptlf_zpad_rot32_to_m9_simd(tmp16, &sc_row[b], a_row + off, len);
            ptlf_m9_to_i8_block_simd(dst_q + b * 32, tmp16);
        }
        ptlf_m9_compute_rel_scales_simd(a_rel + m * nb, &a_q[m], &a_nz[m], sc_row, nb);
    }
    free(sc_heap);
    }

#if defined(_OPENMP)
#pragma omp parallel if(ptlf_train_omp_should_par(nb * 64u, N))
#endif
    {
    uint16_t sc_stk[256];
    int16_t rel_stk[256];
    uint16_t * sc_heap = (nb > 256) ? (uint16_t *)malloc(nb * sizeof(uint16_t)) : NULL;
    int16_t * rel_heap = (nb > 256) ? (int16_t *)malloc(nb * sizeof(int16_t)) : NULL;
    uint16_t * sc_row = sc_heap ? sc_heap : sc_stk;
    int16_t * rel_row = rel_heap ? rel_heap : rel_stk;
    int16_t tmp16[32];
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
    for (size_t n = 0; n < N; ++n) {
        const uint16_t * b_row = B + n * K;
        for (size_t b = 0; b < nb; ++b) {
            const size_t off = b * 32;
            const size_t len = ((K - off) < 32) ? (K - off) : 32;
            const size_t blk_idx = (size_t)ptlf_ext_repack_blk_idx((int32_t)n_rows4, (int32_t)nb, (int32_t)n, (int32_t)b);
            ptlf_zpad_rot32_to_m9_simd(tmp16, &sc_row[b], b_row + off, len);
            ptlf_m9_to_i8_block_simd(b_i8 + blk_idx * 32, tmp16);
        }
        ptlf_m9_compute_rel_scales_simd(rel_row, &b_q[n], &b_nz[n], sc_row, nb);
        for (size_t b = 0; b < nb; ++b) {
            const size_t blk_idx = (size_t)ptlf_ext_repack_blk_idx((int32_t)n_rows4, (int32_t)nb, (int32_t)n, (int32_t)b);
            b_rel[blk_idx] = rel_row[b];
        }
    }
    free(sc_heap);
    free(rel_heap);
    }

    size_t tile_start = 0;
    const size_t m_panels16 = M / 16u;
    const size_t n_panels16 = n_rows4 / 16u;
    if (ptlf_isa_amx_available() && m_panels16 >= 1u && n_panels16 >= 1u) {
        uint8_t * a_u8_all  = (uint8_t *)malloc(m_panels16 * nb * 512u);
        int16_t * a_rel_all = (int16_t *)malloc(m_panels16 * nb * 16u * sizeof(int16_t));
        if (a_u8_all && a_rel_all) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if(ptlf_train_omp_should_par(nb * 256u, m_panels16))
#endif
            for (size_t mp = 0; mp < m_panels16; ++mp) {
                uint8_t * au_p = a_u8_all  + mp * nb * 512u;
                int16_t * ar_p = a_rel_all + mp * nb * 16u;
                for (int mi = 0; mi < 16; ++mi) {
                    const size_t m = mp * 16u + (size_t)mi;
                    const int8_t  * am_i8  = a_i8  + m * nb * 32u;
                    const int16_t * am_rel = a_rel + m * nb;
                    for (size_t b = 0; b < nb; ++b) {
                        ptlf_isa_amx_u8_bias128_b32(au_p + b * 512u + (size_t)mi * 32u, am_i8 + b * 32u);
                        ar_p[b * 16u + (size_t)mi] = a_nz[m] ? am_rel[b] : 0;
                    }
                }
            }
#if defined(_OPENMP)
#pragma omp parallel if(ptlf_train_omp_should_par(m_panels16 * nb * 256u, n_panels16))
#endif
            {
            int8_t  * b_amx   = (int8_t  *)malloc(nb * 512u);
            int32_t * b_wsum  = (int32_t *)malloc(nb * 16u * sizeof(int32_t));
            int16_t * b_rel16 = (int16_t *)malloc(nb * 16u * sizeof(int16_t));
            if (b_amx && b_wsum && b_rel16) {
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
                for (size_t np = 0; np < n_panels16; ++np) {
                    const size_t n0 = np * 16u;
                    for (size_t b = 0; b < nb; ++b) {
                        const int8_t * bt0 = b_i8 + (n0 +  0u) * nb * 32u + b * 128u;
                        const int8_t * bt1 = b_i8 + (n0 +  4u) * nb * 32u + b * 128u;
                        const int8_t * bt2 = b_i8 + (n0 +  8u) * nb * 32u + b * 128u;
                        const int8_t * bt3 = b_i8 + (n0 + 12u) * nb * 32u + b * 128u;
                        for (size_t tg = 0; tg < 4u; ++tg) {
                            memcpy(b_rel16 + b * 16u + tg * 4u, b_rel + (n0 + tg * 4u) * nb + b * 4u, 4u * sizeof(int16_t));
                        }
                        ptlf_isa_amx_pack_b16_k32(b_amx + b * 512u, b_wsum + b * 16u, bt0, bt1, bt2, bt3);
                    }
                    for (size_t mp = 0; mp < m_panels16; ++mp) {
                        int32_t hsum16[16][16];
                        ptlf_isa_amx_gemm_16x16(
                            hsum16,
                            a_u8_all + mp * nb * 512u, a_rel_all + mp * nb * 16u,
                            b_amx, b_wsum, b_rel16, nb, sh_chunk7);
                        for (int mi = 0; mi < 16; ++mi) {
                            const size_t m = mp * 16u + (size_t)mi;
                            uint16_t * dm = dst + m * N + n0;
                            if (!a_nz[m]) {
                                memset(dm, 0, 16u * sizeof(uint16_t));
                                continue;
                            }
                            for (int ni = 0; ni < 16; ++ni) {
                                const size_t nr = n0 + (size_t)ni;
                                dm[ni] = b_nz[nr]
                                    ? ptlf_m_q8_encode_hsum(hsum16[mi][ni], ((int32_t)a_q[m] + (int32_t)b_q[nr]) * 256 + had_off7, sh_tot7)
                                    : 0;
                            }
                        }
                    }
                    for (size_t tg = 0; tg < 4u; ++tg) {
                        const size_t nt = n0 + tg * 4u;
                        const int8_t  * bw_tile = b_i8  + nt * nb * 32u;
                        const int16_t * br_tile = b_rel + nt * nb;
                        size_t m = m_panels16 * 16u;
                        for (; m + 2 <= M; m += 2) {
                            uint16_t * d0 = dst + m * N + nt;
                            uint16_t * d1 = dst + (m + 1) * N + nt;
                            if (!a_nz[m] && !a_nz[m + 1]) {
                                memset(d0, 0, 4 * sizeof(uint16_t));
                                memset(d1, 0, 4 * sizeof(uint16_t));
                                continue;
                            }
                            int32_t hsum[2][4];
                            ptlf_q8_tile4x2_raw_i8_simd(
                                hsum, bw_tile, br_tile,
                                a_i8 + m * nb * 32, a_rel + m * nb,
                                a_i8 + (m + 1) * nb * 32, a_rel + (m + 1) * nb,
                                nb, sh_chunk7);
                            for (int ri = 0; ri < 4; ++ri) {
                                const size_t nr = nt + (size_t)ri;
                                d0[ri] = (a_nz[m] && b_nz[nr])
                                    ? ptlf_m_q8_encode_hsum(hsum[0][ri], ((int32_t)a_q[m] + (int32_t)b_q[nr]) * 256 + had_off7, sh_tot7)
                                    : 0;
                                d1[ri] = (a_nz[m + 1] && b_nz[nr])
                                    ? ptlf_m_q8_encode_hsum(hsum[1][ri], ((int32_t)a_q[m + 1] + (int32_t)b_q[nr]) * 256 + had_off7, sh_tot7)
                                    : 0;
                            }
                        }
                        for (; m < M; ++m) {
                            uint16_t * d0 = dst + m * N + nt;
                            if (!a_nz[m]) {
                                memset(d0, 0, 4 * sizeof(uint16_t));
                                continue;
                            }
                            int32_t hsum4[4];
                            ptlf_q8_tile4x1_raw_i8_simd(
                                hsum4, bw_tile, br_tile,
                                a_i8 + m * nb * 32, a_rel + m * nb,
                                nb, sh_chunk7);
                            for (int ri = 0; ri < 4; ++ri) {
                                const size_t nr = nt + (size_t)ri;
                                d0[ri] = b_nz[nr]
                                    ? ptlf_m_q8_encode_hsum(hsum4[ri], ((int32_t)a_q[m] + (int32_t)b_q[nr]) * 256 + had_off7, sh_tot7)
                                    : 0;
                            }
                        }
                    }
                }
            }
            free(b_rel16); free(b_wsum); free(b_amx);
            }
            tile_start = n_panels16 * 4u;
        }
        free(a_rel_all); free(a_u8_all);
    }

    if (tile_start < n_tiles) {
        const size_t tile_blk_n = (blk_n >= 4u) ? (blk_n / 4u) : 1u;
        const size_t rem_tiles = n_tiles - tile_start;
        const size_t n_mb = (M + blk_m - 1u) / blk_m;
        const size_t n_nb = (rem_tiles + tile_blk_n - 1u) / tile_blk_n;
        const size_t n_blocks = n_mb * n_nb;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if(ptlf_train_omp_should_par(nb * 512u, n_blocks))
#endif
        for (size_t blk = 0; blk < n_blocks; ++blk) {
            const size_t mb = blk / n_nb;
            const size_t nb_idx = blk % n_nb;
            const size_t m_beg = mb * blk_m;
            const size_t m_end = (m_beg + blk_m < M) ? (m_beg + blk_m) : M;
            const size_t t_beg = tile_start + nb_idx * tile_blk_n;
            const size_t t_end = (t_beg + tile_blk_n < n_tiles) ? (t_beg + tile_blk_n) : n_tiles;
            for (size_t tile = t_beg; tile < t_end; ++tile) {
                const size_t n0 = tile * 4u;
                const int8_t  * bw_tile = b_i8  + n0 * nb * 32u;
                const int16_t * br_tile = b_rel + n0 * nb;
                size_t m = m_beg;
                for (; m + 2u <= m_end; m += 2u) {
                    uint16_t * d0 = dst + m * N + n0;
                    uint16_t * d1 = dst + (m + 1u) * N + n0;
                    if (!a_nz[m] && !a_nz[m + 1u]) {
                        memset(d0, 0, 4 * sizeof(uint16_t));
                        memset(d1, 0, 4 * sizeof(uint16_t));
                        continue;
                    }
                    int32_t hsum[2][4];
                    ptlf_q8_tile4x2_raw_i8_simd(
                        hsum, bw_tile, br_tile,
                        a_i8 + m * nb * 32u, a_rel + m * nb,
                        a_i8 + (m + 1u) * nb * 32u, a_rel + (m + 1u) * nb,
                        nb, sh_chunk7);
                    for (int ri = 0; ri < 4; ++ri) {
                        const size_t nr = n0 + (size_t)ri;
                        d0[ri] = (a_nz[m] && b_nz[nr])
                            ? ptlf_m_q8_encode_hsum(hsum[0][ri], ((int32_t)a_q[m] + (int32_t)b_q[nr]) * 256 + had_off7, sh_tot7)
                            : 0;
                        d1[ri] = (a_nz[m + 1u] && b_nz[nr])
                            ? ptlf_m_q8_encode_hsum(hsum[1][ri], ((int32_t)a_q[m + 1u] + (int32_t)b_q[nr]) * 256 + had_off7, sh_tot7)
                            : 0;
                    }
                }
                for (; m < m_end; ++m) {
                    uint16_t * d0 = dst + m * N + n0;
                    if (!a_nz[m]) {
                        memset(d0, 0, 4 * sizeof(uint16_t));
                        continue;
                    }
                    int32_t hsum4[4];
                    ptlf_q8_tile4x1_raw_i8_simd(
                        hsum4, bw_tile, br_tile,
                        a_i8 + m * nb * 32u, a_rel + m * nb,
                        nb, sh_chunk7);
                    for (int ri = 0; ri < 4; ++ri) {
                        const size_t nr = n0 + (size_t)ri;
                        d0[ri] = b_nz[nr]
                            ? ptlf_m_q8_encode_hsum(hsum4[ri], ((int32_t)a_q[m] + (int32_t)b_q[nr]) * 256 + had_off7, sh_tot7)
                            : 0;
                    }
                }
            }
        }
    }

    for (size_t n = n_rows4; n < N; ++n) {
        const int8_t  * bw_row = b_i8  + n * nb * 32u;
        const int16_t * br_row = b_rel + n * nb;
        for (size_t m = 0; m < M; ++m) {
            if (!a_nz[m] || !b_nz[n]) {
                dst[m * N + n] = 0;
            } else {
                int32_t hsum = ptlf_q8_row1_i8_simd(
                    bw_row, br_row, 1u,
                    a_i8 + m * nb * 32u, a_rel + m * nb, nb, sh_chunk7);
                dst[m * N + n] = ptlf_m_q8_encode_hsum(
                    hsum, ((int32_t)a_q[m] + (int32_t)b_q[n]) * 256 + had_off7, sh_tot7);
            }
        }
    }

    free(a_i8); free(a_rel); free(a_q); free(a_nz);
    free(b_i8); free(b_rel); free(b_q); free(b_nz);
    return 1;
}

static inline int ptlf_train_simd_gemm(
        uint16_t * dst, const uint16_t * A, const uint16_t * B,
        size_t M, size_t N, size_t K) {
    if (M == 0 || N == 0) {
        return 1;
    }
    if (K == 0) {
        memset(dst, 0, M * N * sizeof(uint16_t));
        return 1;
    }
    if (ptlf_train_cuda_gemm(dst, A, B, M, N, K)) {
        return 1;
    }
    const int32_t isa_id = ptlf_isa_active_id();
    const size_t blk_m = (size_t)ptlf_ext_ptlf_train_block_m(isa_id);
    const size_t blk_n = (size_t)ptlf_ext_ptlf_train_block_n(isa_id);
    if (ptlf_ext_ptlf_train_gemm_bpw(isa_id, (int32_t)M, (int32_t)N, (int32_t)K) <= 7) {
        return ptlf_train_simd_gemm_m7(dst, A, B, M, N, K, blk_m, blk_n);
    }
    const size_t nb = (K + 31) / 32;
    const size_t n_rows4 = (N / 4) * 4;
    const size_t n_tiles = n_rows4 / 4;
    const int sh_chunk = (int)ptlf_ext_m_q8_chunk_shift(9, (int32_t)nb);
    const int sh_tot = sh_chunk + 3;
    const int32_t had_off9 = ptlf_ext_m_q8_had_r_off(9);

    int16_t  * a_i16 = (int16_t  *)malloc(M * nb * 32 * sizeof(int16_t));
    int16_t  * a_rel = (int16_t  *)malloc(M * nb * sizeof(int16_t));
    int16_t  * a_q   = (int16_t  *)malloc(M * sizeof(int16_t));
    uint16_t * a_nz  = (uint16_t *)malloc(M * sizeof(uint16_t));
    int16_t  * b_i16 = (int16_t  *)malloc(N * nb * 32 * sizeof(int16_t));
    int16_t  * b_rel = (int16_t  *)malloc(N * nb * sizeof(int16_t));
    int16_t  * b_q   = (int16_t  *)malloc(N * sizeof(int16_t));
    uint16_t * b_nz  = (uint16_t *)malloc(N * sizeof(uint16_t));
    if (!a_i16 || !a_rel || !a_q || !a_nz || !b_i16 || !b_rel || !b_q || !b_nz) {
        free(a_i16); free(a_rel); free(a_q); free(a_nz);
        free(b_i16); free(b_rel); free(b_q); free(b_nz);
        return 0;
    }

#if defined(_OPENMP)
#pragma omp parallel if(ptlf_train_omp_should_par(nb * 64u, M))
#endif
    {
    uint16_t sc_stk[256];
    uint16_t * sc_heap = (nb > 256) ? (uint16_t *)malloc(nb * sizeof(uint16_t)) : NULL;
    uint16_t * sc_row = sc_heap ? sc_heap : sc_stk;
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
    for (size_t m = 0; m < M; ++m) {
        const uint16_t * a_row = A + m * K;
        int16_t * dst_q = a_i16 + m * nb * 32;
        for (size_t b = 0; b < nb; ++b) {
            const size_t off = b * 32;
            const size_t len = ((K - off) < 32) ? (K - off) : 32;
            ptlf_zpad_rot32_to_m9_simd(dst_q + b * 32, &sc_row[b], a_row + off, len);
        }
        ptlf_m9_compute_rel_scales_simd(a_rel + m * nb, &a_q[m], &a_nz[m], sc_row, nb);
    }
    free(sc_heap);
    }

#if defined(_OPENMP)
#pragma omp parallel if(ptlf_train_omp_should_par(nb * 64u, N))
#endif
    {
    uint16_t sc_stk[256];
    int16_t rel_stk[256];
    uint16_t * sc_heap = (nb > 256) ? (uint16_t *)malloc(nb * sizeof(uint16_t)) : NULL;
    int16_t * rel_heap = (nb > 256) ? (int16_t *)malloc(nb * sizeof(int16_t)) : NULL;
    uint16_t * sc_row = sc_heap ? sc_heap : sc_stk;
    int16_t * rel_row = rel_heap ? rel_heap : rel_stk;
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
    for (size_t n = 0; n < N; ++n) {
        const uint16_t * b_row = B + n * K;
        for (size_t b = 0; b < nb; ++b) {
            const size_t off = b * 32;
            const size_t len = ((K - off) < 32) ? (K - off) : 32;
            const size_t blk_idx = (size_t)ptlf_ext_repack_blk_idx((int32_t)n_rows4, (int32_t)nb, (int32_t)n, (int32_t)b);
            ptlf_zpad_rot32_to_m9_simd(b_i16 + blk_idx * 32, &sc_row[b], b_row + off, len);
        }
        ptlf_m9_compute_rel_scales_simd(rel_row, &b_q[n], &b_nz[n], sc_row, nb);
        for (size_t b = 0; b < nb; ++b) {
            const size_t blk_idx = (size_t)ptlf_ext_repack_blk_idx((int32_t)n_rows4, (int32_t)nb, (int32_t)n, (int32_t)b);
            b_rel[blk_idx] = rel_row[b];
        }
    }
    free(sc_heap);
    free(rel_heap);
    }

    if (n_tiles > 0u) {
        const size_t tile_blk_n = (blk_n >= 4u) ? (blk_n / 4u) : 1u;
        const size_t n_mb = (M + blk_m - 1u) / blk_m;
        const size_t n_nb = (n_tiles + tile_blk_n - 1u) / tile_blk_n;
        const size_t n_blocks = n_mb * n_nb;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if(ptlf_train_omp_should_par(nb * 512u, n_blocks))
#endif
        for (size_t blk = 0; blk < n_blocks; ++blk) {
            const size_t mb = blk / n_nb;
            const size_t nb_idx = blk % n_nb;
            const size_t m_beg = mb * blk_m;
            const size_t m_end = (m_beg + blk_m < M) ? (m_beg + blk_m) : M;
            const size_t t_beg = nb_idx * tile_blk_n;
            const size_t t_end = (t_beg + tile_blk_n < n_tiles) ? (t_beg + tile_blk_n) : n_tiles;
            for (size_t tile = t_beg; tile < t_end; ++tile) {
                const size_t n0 = tile * 4u;
                const int16_t * bw_tile = b_i16 + n0 * nb * 32u;
                const int16_t * br_tile = b_rel + n0 * nb;
                size_t m = m_beg;
                for (; m + 2u <= m_end; m += 2u) {
                    uint16_t * d0 = dst + m * N + n0;
                    uint16_t * d1 = dst + (m + 1u) * N + n0;
                    if (!a_nz[m] && !a_nz[m + 1u]) {
                        memset(d0, 0, 4 * sizeof(uint16_t));
                        memset(d1, 0, 4 * sizeof(uint16_t));
                        continue;
                    }
                    int32_t hsum[2][4];
                    ptlf_q8_tile4x2_raw_i16_simd(
                        hsum, 9, bw_tile, br_tile,
                        a_i16 + m * nb * 32u, a_rel + m * nb,
                        a_i16 + (m + 1u) * nb * 32u, a_rel + (m + 1u) * nb,
                        nb, sh_chunk);
                    for (int ri = 0; ri < 4; ++ri) {
                        const size_t nr = n0 + (size_t)ri;
                        d0[ri] = (a_nz[m] && b_nz[nr])
                            ? ptlf_m_q8_encode_hsum(hsum[0][ri], ((int32_t)a_q[m] + (int32_t)b_q[nr]) * 256 + had_off9, sh_tot)
                            : 0;
                        d1[ri] = (a_nz[m + 1u] && b_nz[nr])
                            ? ptlf_m_q8_encode_hsum(hsum[1][ri], ((int32_t)a_q[m + 1u] + (int32_t)b_q[nr]) * 256 + had_off9, sh_tot)
                            : 0;
                    }
                }
                for (; m < m_end; ++m) {
                    uint16_t * d0 = dst + m * N + n0;
                    if (!a_nz[m]) {
                        memset(d0, 0, 4 * sizeof(uint16_t));
                        continue;
                    }
                    int32_t hsum4[4];
                    ptlf_q8_tile4x1_raw_i16_simd(
                        hsum4, 9, bw_tile, br_tile,
                        a_i16 + m * nb * 32u, a_rel + m * nb,
                        nb, sh_chunk);
                    for (int ri = 0; ri < 4; ++ri) {
                        const size_t nr = n0 + (size_t)ri;
                        d0[ri] = b_nz[nr]
                            ? ptlf_m_q8_encode_hsum(hsum4[ri], ((int32_t)a_q[m] + (int32_t)b_q[nr]) * 256 + had_off9, sh_tot)
                            : 0;
                    }
                }
            }
        }
    }

    for (size_t n = n_rows4; n < N; ++n) {
        const int16_t * bw_row = b_i16 + n * nb * 32;
        const int16_t * br_row = b_rel + n * nb;
        for (size_t m = 0; m < M; ++m) {
            if (!a_nz[m] || !b_nz[n]) {
                dst[m * N + n] = 0;
            } else {
                int32_t hsum = ptlf_q8_row1_i16_simd(
                    bw_row, br_row, 1u,
                    a_i16 + m * nb * 32, a_rel + m * nb, nb, sh_chunk);
                dst[m * N + n] = ptlf_m_q8_encode_hsum(
                    hsum, ((int32_t)a_q[m] + (int32_t)b_q[n]) * 256 + had_off9, sh_tot);
            }
        }
    }

    free(a_i16); free(a_rel); free(a_q); free(a_nz);
    free(b_i16); free(b_rel); free(b_q); free(b_nz);
    return 1;
}

static inline int ptlf_train_amx_gemm(
        uint16_t * dst, const uint16_t * A, const uint16_t * B,
        size_t M, size_t N, size_t K) {
    return ptlf_train_simd_gemm(dst, A, B, M, N, K);
}

/* GEMM backward w.r.t. X: dX[t, c] = sum_r dY[t, r] * W[r, c] = sum_r dY[t, r] * W^T[c, r] */
static inline void ptlf_p16_gemm_bwd_x(
        uint16_t * dX, const uint16_t * dY, const uint16_t * W,
        size_t n_tokens, size_t n_rows, size_t n_cols) {
    if (n_tokens == 0 || n_cols == 0) {
        return;
    }
    if (n_rows == 0) {
        memset(dX, 0, n_tokens * n_cols * sizeof(uint16_t));
        return;
    }
    uint16_t * W_T = (uint16_t *)malloc(n_cols * n_rows * sizeof(uint16_t));
    if (W_T) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if(ptlf_train_omp_should_par(n_rows * 2u, n_cols))
#endif
        for (size_t c = 0; c < n_cols; ++c) {
            uint16_t * wt_row = W_T + c * n_rows;
            for (size_t r = 0; r < n_rows; ++r) {
                wt_row[r] = W[r * n_cols + c];
            }
        }
        int ok = ptlf_train_simd_gemm(dX, dY, W_T, n_tokens, n_cols, n_rows);
        free(W_T);
        if (ok) {
            return;
        }
    }
    for (size_t t = 0; t < n_tokens; ++t) {
        const uint16_t * dy_t = dY + t * n_rows;
        uint16_t * dx_t = dX + t * n_cols;
        memset(dx_t, 0, n_cols * sizeof(uint16_t));
        for (size_t r = 0; r < n_rows; ++r) {
            uint16_t dy = dy_t[r];
            if (p16_code_r(dy) == 0) continue;
            const uint16_t * wr = W + r * n_cols;
            for (size_t c = 0; c < n_cols; ++c) {
                dx_t[c] = p16_add(dx_t[c], p16_mul(dy, wr[c]));
            }
        }
    }
}

/* GEMM backward w.r.t. W: dW[r, c] = sum_t dY[t, r] * X[t, c] = sum_t dY^T[r, t] * X^T[c, t] */
static inline void ptlf_p16_gemm_bwd_w(
        uint16_t * dW, const uint16_t * dY, const uint16_t * X,
        size_t n_tokens, size_t n_rows, size_t n_cols) {
    if (n_rows == 0 || n_cols == 0) {
        return;
    }
    if (n_tokens == 0) {
        memset(dW, 0, n_rows * n_cols * sizeof(uint16_t));
        return;
    }
    uint16_t * dY_T = (uint16_t *)malloc(n_rows * n_tokens * sizeof(uint16_t));
    uint16_t * X_T  = (uint16_t *)malloc(n_cols * n_tokens * sizeof(uint16_t));
    if (dY_T && X_T) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if(ptlf_train_omp_should_par(n_cols * 2u, n_rows))
#endif
        for (size_t r = 0; r < n_rows; ++r) {
            uint16_t * dy_tr = dY_T + r * n_tokens;
            for (size_t t = 0; t < n_tokens; ++t) {
                dy_tr[t] = dY[t * n_rows + r];
            }
        }
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if(ptlf_train_omp_should_par(n_rows * 2u, n_cols))
#endif
        for (size_t c = 0; c < n_cols; ++c) {
            uint16_t * x_tc = X_T + c * n_tokens;
            for (size_t t = 0; t < n_tokens; ++t) {
                x_tc[t] = X[t * n_cols + c];
            }
        }
        int ok = ptlf_train_simd_gemm(dW, dY_T, X_T, n_rows, n_cols, n_tokens);
        free(dY_T);
        free(X_T);
        if (ok) {
            return;
        }
    } else {
        free(dY_T);
        free(X_T);
    }
    for (size_t r = 0; r < n_rows; ++r) {
        uint16_t * dw_row = dW + r * n_cols;
        memset(dw_row, 0, n_cols * sizeof(uint16_t));
        for (size_t t = 0; t < n_tokens; ++t) {
            uint16_t dy = dY[t * n_rows + r];
            if (p16_code_r(dy) == 0) continue;
            const uint16_t * xt = X + t * n_cols;
            for (size_t c = 0; c < n_cols; ++c) {
                dw_row[c] = p16_add(dw_row[c], p16_mul(dy, xt[c]));
            }
        }
    }
}

/* Training-only parallel SIMD vector ops gated by Coq ptlf_train_omp_use */
static inline void ptlf_train_p16_add_vec(uint16_t * dst, const uint16_t * a, const uint16_t * b, size_t n) {
    const size_t n_blk = (n + 255u) / 256u;
#if defined(_OPENMP)
    const int use_omp = ptlf_train_omp_should_par(6, n);
#pragma omp parallel for schedule(static) if(use_omp)
#endif
    for (size_t blk = 0; blk < n_blk; ++blk) {
        const size_t off = blk * 256u;
        const size_t len = ((n - off) < 256u) ? (n - off) : 256u;
        ptlf_p16_add_vec(dst + off, a + off, b + off, len);
    }
}

static inline void ptlf_train_p16_swiglu_vec(uint16_t * dst, const uint16_t * gate, const uint16_t * up, size_t n) {
    const size_t n_blk = (n + 255u) / 256u;
#if defined(_OPENMP)
    const int use_omp = ptlf_train_omp_should_par(24, n);
#pragma omp parallel for schedule(static) if(use_omp)
#endif
    for (size_t blk = 0; blk < n_blk; ++blk) {
        const size_t off = blk * 256u;
        const size_t len = ((n - off) < 256u) ? (n - off) : 256u;
        ptlf_p16_swiglu_vec(dst + off, gate + off, up + off, len);
    }
}

/* Quantize seq_len x head_dim slice into block-major m9 int16_t[32] + scale */
static inline void ptlf_train_quant_m9_head(
        int16_t * q_i16, uint16_t * q_sc,
        const uint16_t * src, size_t seq_len, size_t row_stride, size_t col_off, int head_dim) {
    const size_t nb_hd = ((size_t)head_dim + 31u) / 32u;
    for (size_t s = 0; s < seq_len; ++s) {
        const uint16_t * row = src + s * row_stride + col_off;
        for (size_t b = 0; b < nb_hd; ++b) {
            const size_t off = b * 32u;
            const size_t blen = (((size_t)head_dim - off) < 32u) ? ((size_t)head_dim - off) : 32u;
            int16_t * dst_q = q_i16 + (b * seq_len + s) * 32u;
            uint16_t * dst_sc = q_sc + (b * seq_len + s);
            if (blen == 32u) {
                ptlf_already_rot32_to_m9_simd(dst_q, dst_sc, row + off);
            } else {
                uint16_t pad[32];
                memset(pad, 0, sizeof(pad));
                memcpy(pad, row + off, blen * sizeof(uint16_t));
                ptlf_already_rot32_to_m9_simd(dst_q, dst_sc, pad);
            }
        }
    }
}

/* Signed-weight m9 SIMD weighted sum over 1 block of <=32 lanes */
static inline void ptlf_train_m9_wsum_block_simd(
        uint16_t * dst, size_t blen,
        const uint16_t * w, const int16_t * const * v_ptrs, const uint16_t * v_sc,
        size_t len, uint16_t * wv_sc, uint16_t * abs_sc, int16_t * wv_rel) {
    if (len == 0) {
        memset(dst, 0, blen * sizeof(uint16_t));
        return;
    }
    ptlf_p16_mul_vec(wv_sc, w, v_sc, len);
    for (size_t c = 0; c < len; ++c) {
        abs_sc[c] = (uint16_t)(wv_sc[c] & PTLF_CODE_MAX16);
    }
    int16_t q_wv = 0;
    uint16_t nz_wv = 0;
    ptlf_m9_compute_rel_scales_simd(wv_rel, &q_wv, &nz_wv, abs_sc, len);
    if (!nz_wv) {
        memset(dst, 0, blen * sizeof(uint16_t));
        return;
    }
    for (size_t c = 0; c < len; ++c) {
        wv_rel[c] = (int16_t)ptlf_ext_ptlf_train_wsum_signed_rel(
            (int32_t)wv_rel[c], (int32_t)((wv_sc[c] & PTLF_SIGN16) != 0));
    }
    const int32_t sh_v = ptlf_ext_ptlf_train_wsum_shift((int32_t)len);
    int32_t va_tot[32];
    memset(va_tot, 0, sizeof(va_tot));
    ptlf_m9_wsum_v_i16_chunk_simd(va_tot, v_ptrs, wv_rel, len, sh_v);
    const int32_t r_bias = ptlf_ext_m_attn_v_r_bias((int32_t)q_wv);
    for (size_t i = 0; i < blen; ++i) {
        dst[i] = ptlf_m_q8_encode_hsum(va_tot[i], r_bias, sh_v - 3);
    }
}

/* Causal GQA attention forward with Coq-proved sliding window + stop-grad Radix KV prefix + m9 SIMD wsum */
static inline void ptlf_p16_causal_attn_fwd_sw(
        uint16_t * out, uint16_t * probs_out, size_t probs_stride,
        const uint16_t * q, const uint16_t * k, const uint16_t * v,
        const uint16_t * radix_k, const uint16_t * radix_v, size_t radix_len,
        size_t attn_window,
        int n_head, int n_head_kv, int head_dim, uint16_t attn_scale, size_t n_tokens) {
    const int q_dim = n_head * head_dim;
    const int kv_dim = n_head_kv * head_dim;
    const int n_rep = n_head / n_head_kv;
    const size_t r_len = (radix_k && radix_v && attn_window > 0) ? radix_len : 0;
    const size_t nb_hd = ((size_t)head_dim + 31u) / 32u;
    memset(probs_out, 0, (size_t)n_head * n_tokens * probs_stride * sizeof(uint16_t));
    int16_t * v_i16 = (int16_t *)malloc((size_t)n_head_kv * nb_hd * n_tokens * 32u * sizeof(int16_t));
    uint16_t * v_sc = (uint16_t *)malloc((size_t)n_head_kv * nb_hd * n_tokens * sizeof(uint16_t));
    int16_t * rv_i16 = r_len ? (int16_t *)malloc((size_t)n_head_kv * nb_hd * r_len * 32u * sizeof(int16_t)) : NULL;
    uint16_t * rv_sc = r_len ? (uint16_t *)malloc((size_t)n_head_kv * nb_hd * r_len * sizeof(uint16_t)) : NULL;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if(ptlf_train_omp_should_par(nb_hd * n_tokens * 64u, (size_t)n_head_kv))
#endif
    for (int h_kv = 0; h_kv < n_head_kv; ++h_kv) {
        ptlf_train_quant_m9_head(
            v_i16 + (size_t)h_kv * nb_hd * n_tokens * 32u,
            v_sc  + (size_t)h_kv * nb_hd * n_tokens,
            v, n_tokens, (size_t)kv_dim, (size_t)h_kv * (size_t)head_dim, head_dim);
        if (r_len > 0) {
            ptlf_train_quant_m9_head(
                rv_i16 + (size_t)h_kv * nb_hd * r_len * 32u,
                rv_sc  + (size_t)h_kv * nb_hd * r_len,
                radix_v, r_len, (size_t)kv_dim, (size_t)h_kv * (size_t)head_dim, head_dim);
        }
    }
#if defined(_OPENMP)
#pragma omp parallel if(ptlf_train_omp_should_par(n_tokens * probs_stride * 16u, (size_t)n_head))
#endif
    {
    const int16_t ** v_ptrs = (const int16_t **)malloc(probs_stride * sizeof(const int16_t *));
    uint16_t * v_sc_tmp = (uint16_t *)malloc(probs_stride * sizeof(uint16_t));
    uint16_t * wv_sc    = (uint16_t *)malloc(probs_stride * sizeof(uint16_t));
    uint16_t * abs_sc   = (uint16_t *)malloc(probs_stride * sizeof(uint16_t));
    int16_t  * wv_rel   = (int16_t *)malloc(probs_stride * sizeof(int16_t));
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
    for (int h = 0; h < n_head; ++h) {
        const int h_kv = h / n_rep;
        uint16_t * ph_base = probs_out + (size_t)h * n_tokens * probs_stride;
        const int16_t * vh_i16 = v_i16 + (size_t)h_kv * nb_hd * n_tokens * 32u;
        const uint16_t * vh_sc = v_sc  + (size_t)h_kv * nb_hd * n_tokens;
        const int16_t * rvh_i16 = r_len ? (rv_i16 + (size_t)h_kv * nb_hd * r_len * 32u) : NULL;
        const uint16_t * rvh_sc = r_len ? (rv_sc  + (size_t)h_kv * nb_hd * r_len) : NULL;
        for (size_t t = 0; t < n_tokens; ++t) {
            const uint16_t * qt = q + t * (size_t)q_dim + (size_t)h * (size_t)head_dim;
            uint16_t * pt = ph_base + t * probs_stride;
            const size_t sw_start = (size_t)ptlf_ext_ptlf_train_sw_start((int32_t)t, (int32_t)attn_window);
            const size_t sw_len   = (size_t)ptlf_ext_ptlf_train_sw_len((int32_t)t, (int32_t)attn_window);
            const size_t pfx_use  = (size_t)ptlf_ext_ptlf_train_radix_prefix_use((int32_t)t, (int32_t)attn_window, (int32_t)r_len);
            const size_t tot_len  = pfx_use + sw_len;
            const size_t r_off    = r_len - pfx_use;
            for (size_t p = 0; p < pfx_use; ++p) {
                const uint16_t * ks = radix_k + (r_off + p) * (size_t)kv_dim + (size_t)h_kv * (size_t)head_dim;
                pt[p] = p16_mul(attn_scale, ptlf_p16_dot_vec(qt, ks, (size_t)head_dim));
            }
            for (size_t j = 0; j < sw_len; ++j) {
                const size_t s = sw_start + j;
                const uint16_t * ks = k + s * (size_t)kv_dim + (size_t)h_kv * (size_t)head_dim;
                pt[pfx_use + j] = p16_mul(attn_scale, ptlf_p16_dot_vec(qt, ks, (size_t)head_dim));
            }
            vk_softmax(pt, pt, tot_len);
            uint16_t * oh = out + t * (size_t)q_dim + (size_t)h * (size_t)head_dim;
            for (size_t b = 0; b < nb_hd; ++b) {
                const size_t off = b * 32u;
                const size_t blen = (((size_t)head_dim - off) < 32u) ? ((size_t)head_dim - off) : 32u;
                const int16_t * vb_i16 = vh_i16 + b * n_tokens * 32u;
                const uint16_t * vb_sc = vh_sc + b * n_tokens;
                if (pfx_use > 0) {
                    const int16_t * rvb_i16 = rvh_i16 + b * r_len * 32u;
                    const uint16_t * rvb_sc = rvh_sc + b * r_len;
                    for (size_t p = 0; p < pfx_use; ++p) {
                        v_ptrs[p] = rvb_i16 + (r_off + p) * 32u;
                        v_sc_tmp[p] = rvb_sc[r_off + p];
                    }
                    for (size_t j = 0; j < sw_len; ++j) {
                        v_ptrs[pfx_use + j] = vb_i16 + (sw_start + j) * 32u;
                        v_sc_tmp[pfx_use + j] = vb_sc[sw_start + j];
                    }
                    ptlf_train_m9_wsum_block_simd(oh + off, blen, pt, v_ptrs, v_sc_tmp, tot_len, wv_sc, abs_sc, wv_rel);
                } else {
                    for (size_t j = 0; j < sw_len; ++j) {
                        v_ptrs[j] = vb_i16 + (sw_start + j) * 32u;
                    }
                    ptlf_train_m9_wsum_block_simd(oh + off, blen, pt, v_ptrs, vb_sc + sw_start, sw_len, wv_sc, abs_sc, wv_rel);
                }
            }
        }
    }
    free(v_ptrs);
    free(v_sc_tmp);
    free(wv_sc);
    free(abs_sc);
    free(wv_rel);
    }
    free(v_i16);
    free(v_sc);
    free(rv_i16);
    free(rv_sc);
}

static inline void ptlf_p16_causal_attn_fwd(
        uint16_t * out, uint16_t * probs_out, const uint16_t * q, const uint16_t * k, const uint16_t * v,
        int n_head, int n_head_kv, int head_dim, uint16_t attn_scale, size_t n_tokens) {
    ptlf_p16_causal_attn_fwd_sw(out, probs_out, n_tokens, q, k, v, NULL, NULL, 0, 0, n_head, n_head_kv, head_dim, attn_scale, n_tokens);
}

/* 2-phase causal GQA attention backward with Coq sliding window + Radix KV + signed m9 SIMD wsum */
static inline void ptlf_p16_causal_attn_bwd_sw(
        uint16_t * dq, uint16_t * dk, uint16_t * dv, const uint16_t * dout,
        const uint16_t * q, const uint16_t * k, const uint16_t * v,
        const uint16_t * radix_k, const uint16_t * radix_v, size_t radix_len,
        const uint16_t * probs, size_t probs_stride, size_t attn_window,
        int n_head, int n_head_kv, int head_dim, uint16_t attn_scale, size_t n_tokens) {
#if defined(PTLF_HAVE_CUDA)
    if (ptlf_cuda_attn_bwd_sw_run(dq, dk, dv, dout, q, k, v, radix_k, radix_v, radix_len,
            probs, probs_stride, attn_window, n_head, n_head_kv, head_dim, attn_scale, n_tokens)) {
        return;
    }
#endif
    const int q_dim = n_head * head_dim;
    const int kv_dim = n_head_kv * head_dim;
    const int n_rep = n_head / n_head_kv;
    const size_t r_len = (radix_k && radix_v && attn_window > 0) ? radix_len : 0;
    const size_t nb_hd = ((size_t)head_dim + 31u) / 32u;
    memset(dq, 0, n_tokens * (size_t)q_dim * sizeof(uint16_t));
    memset(dk, 0, n_tokens * (size_t)kv_dim * sizeof(uint16_t));
    memset(dv, 0, n_tokens * (size_t)kv_dim * sizeof(uint16_t));

    int16_t  * k_i16  = (int16_t  *)malloc((size_t)n_head_kv * nb_hd * n_tokens * 32u * sizeof(int16_t));
    uint16_t * k_sc   = (uint16_t *)malloc((size_t)n_head_kv * nb_hd * n_tokens * sizeof(uint16_t));
    int16_t  * rk_i16 = r_len ? (int16_t  *)malloc((size_t)n_head_kv * nb_hd * r_len * 32u * sizeof(int16_t)) : NULL;
    uint16_t * rk_sc  = r_len ? (uint16_t *)malloc((size_t)n_head_kv * nb_hd * r_len * sizeof(uint16_t)) : NULL;
    int16_t  * q_i16  = (int16_t  *)malloc((size_t)n_head * nb_hd * n_tokens * 32u * sizeof(int16_t));
    uint16_t * q_sc   = (uint16_t *)malloc((size_t)n_head * nb_hd * n_tokens * sizeof(uint16_t));
    int16_t  * do_i16 = (int16_t  *)malloc((size_t)n_head * nb_hd * n_tokens * 32u * sizeof(int16_t));
    uint16_t * do_sc  = (uint16_t *)malloc((size_t)n_head * nb_hd * n_tokens * sizeof(uint16_t));
    uint16_t * dscore_all = (uint16_t *)calloc((size_t)n_head * n_tokens * probs_stride, sizeof(uint16_t));

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if(ptlf_train_omp_should_par(nb_hd * n_tokens * 64u, (size_t)n_head_kv))
#endif
    for (int h_kv = 0; h_kv < n_head_kv; ++h_kv) {
        ptlf_train_quant_m9_head(
            k_i16 + (size_t)h_kv * nb_hd * n_tokens * 32u,
            k_sc  + (size_t)h_kv * nb_hd * n_tokens,
            k, n_tokens, (size_t)kv_dim, (size_t)h_kv * (size_t)head_dim, head_dim);
        if (r_len > 0) {
            ptlf_train_quant_m9_head(
                rk_i16 + (size_t)h_kv * nb_hd * r_len * 32u,
                rk_sc  + (size_t)h_kv * nb_hd * r_len,
                radix_k, r_len, (size_t)kv_dim, (size_t)h_kv * (size_t)head_dim, head_dim);
        }
    }

    /* Phase 1: parallel over all n_head heads -> quantize Q/dO, compute dscore and dQ */
#if defined(_OPENMP)
#pragma omp parallel if(ptlf_train_omp_should_par(n_tokens * probs_stride * 32u, (size_t)n_head))
#endif
    {
    uint16_t * dprobs   = (uint16_t *)malloc(probs_stride * sizeof(uint16_t));
    uint16_t * tmp_pd   = (uint16_t *)malloc(probs_stride * sizeof(uint16_t));
    const int16_t ** k_ptrs = (const int16_t **)malloc(probs_stride * sizeof(const int16_t *));
    uint16_t * k_sc_tmp = (uint16_t *)malloc(probs_stride * sizeof(uint16_t));
    uint16_t * wv_sc    = (uint16_t *)malloc(probs_stride * sizeof(uint16_t));
    uint16_t * abs_sc   = (uint16_t *)malloc(probs_stride * sizeof(uint16_t));
    int16_t  * wv_rel   = (int16_t  *)malloc(probs_stride * sizeof(int16_t));
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
    for (int h = 0; h < n_head; ++h) {
        const int h_kv = h / n_rep;
        ptlf_train_quant_m9_head(
            q_i16  + (size_t)h * nb_hd * n_tokens * 32u,
            q_sc   + (size_t)h * nb_hd * n_tokens,
            q, n_tokens, (size_t)q_dim, (size_t)h * (size_t)head_dim, head_dim);
        ptlf_train_quant_m9_head(
            do_i16 + (size_t)h * nb_hd * n_tokens * 32u,
            do_sc  + (size_t)h * nb_hd * n_tokens,
            dout, n_tokens, (size_t)q_dim, (size_t)h * (size_t)head_dim, head_dim);
        const uint16_t * ph_base = probs + (size_t)h * n_tokens * probs_stride;
        uint16_t * dsh_base = dscore_all + (size_t)h * n_tokens * probs_stride;
        const int16_t * kh_i16 = k_i16 + (size_t)h_kv * nb_hd * n_tokens * 32u;
        const uint16_t * kh_sc = k_sc  + (size_t)h_kv * nb_hd * n_tokens;
        const int16_t * rkh_i16 = r_len ? (rk_i16 + (size_t)h_kv * nb_hd * r_len * 32u) : NULL;
        const uint16_t * rkh_sc = r_len ? (rk_sc  + (size_t)h_kv * nb_hd * r_len) : NULL;
        for (size_t t = 0; t < n_tokens; ++t) {
            const uint16_t * doh = dout + t * (size_t)q_dim + (size_t)h * (size_t)head_dim;
            const uint16_t * pt  = ph_base + t * probs_stride;
            uint16_t * dscore    = dsh_base + t * probs_stride;
            const size_t sw_start = (size_t)ptlf_ext_ptlf_train_sw_start((int32_t)t, (int32_t)attn_window);
            const size_t sw_len   = (size_t)ptlf_ext_ptlf_train_sw_len((int32_t)t, (int32_t)attn_window);
            const size_t pfx_use  = (size_t)ptlf_ext_ptlf_train_radix_prefix_use((int32_t)t, (int32_t)attn_window, (int32_t)r_len);
            const size_t tot_len  = pfx_use + sw_len;
            const size_t r_off    = r_len - pfx_use;
            for (size_t p = 0; p < pfx_use; ++p) {
                const uint16_t * vs = radix_v + (r_off + p) * (size_t)kv_dim + (size_t)h_kv * (size_t)head_dim;
                dprobs[p] = ptlf_p16_dot_vec(doh, vs, (size_t)head_dim);
            }
            for (size_t j = 0; j < sw_len; ++j) {
                const size_t s = sw_start + j;
                const uint16_t * vs = v + s * (size_t)kv_dim + (size_t)h_kv * (size_t)head_dim;
                dprobs[pfx_use + j] = ptlf_p16_dot_vec(doh, vs, (size_t)head_dim);
            }
            ptlf_p16_mul_vec(tmp_pd, pt, dprobs, tot_len);
            uint16_t ds_t = p16_sum_n(tmp_pd, tot_len);
            for (size_t j = 0; j < tot_len; ++j) {
                dscore[j] = p16_mul(attn_scale, p16_mul(pt[j], p16_sub(dprobs[j], ds_t)));
            }
            uint16_t * dqt = dq + t * (size_t)q_dim + (size_t)h * (size_t)head_dim;
            for (size_t b = 0; b < nb_hd; ++b) {
                const size_t off = b * 32u;
                const size_t blen = (((size_t)head_dim - off) < 32u) ? ((size_t)head_dim - off) : 32u;
                const int16_t * kb_i16 = kh_i16 + b * n_tokens * 32u;
                const uint16_t * kb_sc = kh_sc + b * n_tokens;
                if (pfx_use > 0) {
                    const int16_t * rkb_i16 = rkh_i16 + b * r_len * 32u;
                    const uint16_t * rkb_sc = rkh_sc + b * r_len;
                    for (size_t p = 0; p < pfx_use; ++p) {
                        k_ptrs[p] = rkb_i16 + (r_off + p) * 32u;
                        k_sc_tmp[p] = rkb_sc[r_off + p];
                    }
                    for (size_t j = 0; j < sw_len; ++j) {
                        k_ptrs[pfx_use + j] = kb_i16 + (sw_start + j) * 32u;
                        k_sc_tmp[pfx_use + j] = kb_sc[sw_start + j];
                    }
                    ptlf_train_m9_wsum_block_simd(dqt + off, blen, dscore, k_ptrs, k_sc_tmp, tot_len, wv_sc, abs_sc, wv_rel);
                } else {
                    for (size_t j = 0; j < sw_len; ++j) {
                        k_ptrs[j] = kb_i16 + (sw_start + j) * 32u;
                    }
                    ptlf_train_m9_wsum_block_simd(dqt + off, blen, dscore, k_ptrs, kb_sc + sw_start, sw_len, wv_sc, abs_sc, wv_rel);
                }
            }
        }
    }
    free(dprobs);
    free(tmp_pd);
    free(k_ptrs);
    free(k_sc_tmp);
    free(wv_sc);
    free(abs_sc);
    free(wv_rel);
    }

    /* Phase 2: parallel over (h_kv, s) -> compute dV = P^T @ dO and dK = dS^T @ Q via signed m9 SIMD wsum */
    const size_t total_kv_tok = (size_t)n_head_kv * n_tokens;
    const size_t max_nt = (attn_window > 0 && attn_window < n_tokens) ? attn_window : n_tokens;
#if defined(_OPENMP)
#pragma omp parallel if(ptlf_train_omp_should_par(max_nt * (size_t)n_rep * (size_t)head_dim * 4u, total_kv_tok))
#endif
    {
    uint16_t * w_p    = (uint16_t *)malloc(max_nt * sizeof(uint16_t));
    uint16_t * w_ds   = (uint16_t *)malloc(max_nt * sizeof(uint16_t));
    uint16_t * wv_sc  = (uint16_t *)malloc(max_nt * sizeof(uint16_t));
    uint16_t * abs_sc = (uint16_t *)malloc(max_nt * sizeof(uint16_t));
    int16_t  * wv_rel = (int16_t  *)malloc(max_nt * sizeof(int16_t));
    const int16_t ** ptrs_v = (const int16_t **)malloc(max_nt * sizeof(const int16_t *));
    const int16_t ** ptrs_k = (const int16_t **)malloc(max_nt * sizeof(const int16_t *));
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
    for (size_t idx = 0; idx < total_kv_tok; ++idx) {
        const int h_kv = (int)(idx / n_tokens);
        const size_t s = idx % n_tokens;
        const size_t t_end = (attn_window > 0 && s + attn_window < n_tokens) ? (s + attn_window) : n_tokens;
        const size_t n_t = t_end - s;
        const int h_beg = h_kv * n_rep;
        const int h_end = (h_beg + n_rep < n_head) ? (h_beg + n_rep) : n_head;
        uint16_t * dvs = dv + s * (size_t)kv_dim + (size_t)h_kv * (size_t)head_dim;
        uint16_t * dks = dk + s * (size_t)kv_dim + (size_t)h_kv * (size_t)head_dim;
        for (int h = h_beg; h < h_end; ++h) {
            const uint16_t * ph_base  = probs      + (size_t)h * n_tokens * probs_stride;
            const uint16_t * dsh_base = dscore_all + (size_t)h * n_tokens * probs_stride;
            for (size_t k_idx = 0; k_idx < n_t; ++k_idx) {
                const size_t t = s + k_idx;
                const size_t sw_start = (size_t)ptlf_ext_ptlf_train_sw_start((int32_t)t, (int32_t)attn_window);
                const size_t pfx_use  = (size_t)ptlf_ext_ptlf_train_radix_prefix_use((int32_t)t, (int32_t)attn_window, (int32_t)r_len);
                const size_t slot = pfx_use + (s - sw_start);
                w_p[k_idx]  = ph_base[t * probs_stride + slot];
                w_ds[k_idx] = dsh_base[t * probs_stride + slot];
            }
            for (size_t b = 0; b < nb_hd; ++b) {
                const size_t off = b * 32u;
                const size_t blen = (((size_t)head_dim - off) < 32u) ? ((size_t)head_dim - off) : 32u;
                const int16_t  * dob_i16 = do_i16 + ((size_t)h * nb_hd + b) * n_tokens * 32u;
                const uint16_t * dob_sc  = do_sc  + ((size_t)h * nb_hd + b) * n_tokens + s;
                const int16_t  * qb_i16  = q_i16  + ((size_t)h * nb_hd + b) * n_tokens * 32u;
                const uint16_t * qb_sc   = q_sc   + ((size_t)h * nb_hd + b) * n_tokens + s;
                for (size_t k_idx = 0; k_idx < n_t; ++k_idx) {
                    ptrs_v[k_idx] = dob_i16 + (s + k_idx) * 32u;
                    ptrs_k[k_idx] = qb_i16  + (s + k_idx) * 32u;
                }
                if (h == h_beg) {
                    ptlf_train_m9_wsum_block_simd(dvs + off, blen, w_p,  ptrs_v, dob_sc, n_t, wv_sc, abs_sc, wv_rel);
                    ptlf_train_m9_wsum_block_simd(dks + off, blen, w_ds, ptrs_k, qb_sc,  n_t, wv_sc, abs_sc, wv_rel);
                } else {
                    uint16_t tmp_v[32], tmp_k[32];
                    ptlf_train_m9_wsum_block_simd(tmp_v, blen, w_p,  ptrs_v, dob_sc, n_t, wv_sc, abs_sc, wv_rel);
                    ptlf_train_m9_wsum_block_simd(tmp_k, blen, w_ds, ptrs_k, qb_sc,  n_t, wv_sc, abs_sc, wv_rel);
                    ptlf_p16_add_vec(dvs + off, dvs + off, tmp_v, blen);
                    ptlf_p16_add_vec(dks + off, dks + off, tmp_k, blen);
                }
            }
        }
    }
    free(w_p);
    free(w_ds);
    free(wv_sc);
    free(abs_sc);
    free(wv_rel);
    free(ptrs_v);
    free(ptrs_k);
    }

    free(k_i16);
    free(k_sc);
    free(rk_i16);
    free(rk_sc);
    free(q_i16);
    free(q_sc);
    free(do_i16);
    free(do_sc);
    free(dscore_all);
}

static inline void ptlf_p16_causal_attn_bwd(
        uint16_t * dq, uint16_t * dk, uint16_t * dv, const uint16_t * dout,
        const uint16_t * q, const uint16_t * k, const uint16_t * v, const uint16_t * probs,
        int n_head, int n_head_kv, int head_dim, uint16_t attn_scale, size_t n_tokens) {
    ptlf_p16_causal_attn_bwd_sw(dq, dk, dv, dout, q, k, v, NULL, NULL, 0, probs, n_tokens, 0, n_head, n_head_kv, head_dim, attn_scale, n_tokens);
}

static inline void ptlf_dn_rec_fwd(
        uint16_t * dn_ctx, uint16_t * S_hist, uint16_t * y_out, uint16_t * y_irms_out,
        const uint16_t * conv_qkv, const uint16_t * z, const uint16_t * ba,
        const uint16_t * ssm_dt, const uint16_t * ssm_a, const uint16_t * ssm_norm,
        int dk, int dv, int n_kh, int n_vh, uint16_t dn_eps, size_t n_tokens) {
    const size_t key_dim = (size_t)dk * (size_t)n_kh;
    const size_t val_dim = (size_t)dv * (size_t)n_vh;
    const size_t conv_ch = 2 * key_dim + val_dim;
    const size_t state_sz = (size_t)dv * (size_t)dk;
    const uint16_t inv_sqrt_dk = p16_inv_sqrt_dim(dk);
    const uint16_t inv_dv = p16_div(PTLF_ONE16, p16_of_pos_int(dv));
    const int max_d = (dk > dv) ? dk : dv;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if(ptlf_train_omp_should_par(n_tokens * (size_t)dk * (size_t)dv * 4u, (size_t)n_vh))
#endif
    for (int h = 0; h < n_vh; ++h) {
        const int hk = h % n_kh;
        uint16_t * q_buf = (uint16_t *)malloc((size_t)dk * sizeof(uint16_t));
        uint16_t * k_buf = (uint16_t *)malloc((size_t)dk * sizeof(uint16_t));
        uint16_t * p_buf = (uint16_t *)malloc((size_t)max_d * sizeof(uint16_t));
        for (size_t t = 0; t < n_tokens; ++t) {
            const uint16_t * crow = conv_qkv + t * conv_ch;
            const uint16_t * q_in = crow + (size_t)hk * (size_t)dk;
            const uint16_t * k_in = crow + key_dim + (size_t)hk * (size_t)dk;
            const uint16_t * v_in = crow + 2 * key_dim + (size_t)h * (size_t)dv;
            const uint16_t * z_in = z + t * val_dim + (size_t)h * (size_t)dv;
            const uint16_t * bar = ba + t * (size_t)(2 * n_vh);
            uint16_t beta = p16_sigmoid(bar[h]);
            uint16_t alpha_b = ssm_dt ? p16_add(bar[n_vh + h], ssm_dt[h]) : bar[n_vh + h];
            uint16_t g = p16_mul(ssm_a[h], p16_softplus(alpha_b));
            uint16_t decay = p16_exp(g);
            for (int i = 0; i < dk; ++i) p_buf[i] = p16_mul(q_in[i], q_in[i]);
            uint16_t q_sc = p16_mul(p16_rsqrt(p16_add(ptlf_p16_sum_n_vec(p_buf, (size_t)dk), dn_eps)), inv_sqrt_dk);
            for (int i = 0; i < dk; ++i) q_buf[i] = p16_mul(q_in[i], q_sc);
            for (int i = 0; i < dk; ++i) p_buf[i] = p16_mul(k_in[i], k_in[i]);
            uint16_t k_inv = p16_rsqrt(p16_add(ptlf_p16_sum_n_vec(p_buf, (size_t)dk), dn_eps));
            for (int i = 0; i < dk; ++i) k_buf[i] = p16_mul(k_in[i], k_inv);
            const uint16_t * S_prev = S_hist + (t * (size_t)n_vh + (size_t)h) * state_sz;
            uint16_t * S_cur = S_hist + ((t + 1) * (size_t)n_vh + (size_t)h) * state_sz;
            uint16_t * y_row = y_out + t * val_dim + (size_t)h * (size_t)dv;
            for (int j = 0; j < dv; ++j) {
                const uint16_t * sp_row = S_prev + (size_t)j * (size_t)dk;
                uint16_t * sc_row = S_cur + (size_t)j * (size_t)dk;
                for (int i = 0; i < dk; ++i) {
                    uint16_t sdec = p16_mul(sp_row[i], decay);
                    sc_row[i] = sdec;
                    p_buf[i] = p16_mul(sdec, k_buf[i]);
                }
                uint16_t v_pred = ptlf_p16_sum_n_vec(p_buf, (size_t)dk);
                uint16_t delta_j = p16_mul(beta, p16_sub(v_in[j], v_pred));
                for (int i = 0; i < dk; ++i) {
                    uint16_t sn = p16_add(sc_row[i], p16_mul(k_buf[i], delta_j));
                    sc_row[i] = sn;
                    p_buf[i] = p16_mul(sn, q_buf[i]);
                }
                y_row[j] = ptlf_p16_sum_n_vec(p_buf, (size_t)dk);
            }
            for (int j = 0; j < dv; ++j) p_buf[j] = p16_mul(y_row[j], y_row[j]);
            uint16_t y_irms = p16_rsqrt(p16_add(p16_mul(ptlf_p16_sum_n_vec(p_buf, (size_t)dv), inv_dv), dn_eps));
            y_irms_out[t * (size_t)n_vh + (size_t)h] = y_irms;
            uint16_t * drow = dn_ctx + t * val_dim + (size_t)h * (size_t)dv;
            for (int j = 0; j < dv; ++j) {
                uint16_t yn = p16_mul(y_row[j], y_irms);
                if (ssm_norm) yn = p16_mul(yn, ssm_norm[j]);
                drow[j] = p16_mul(yn, p16_silu(z_in[j]));
            }
        }
        free(q_buf);
        free(k_buf);
        free(p_buf);
    }
}

static inline void ptlf_dn_rec_bwd(
        uint16_t * d_conv_qkv, uint16_t * d_z, uint16_t * d_ba, uint16_t * d_ssm_norm,
        uint16_t * d_ssm_a, uint16_t * d_ssm_dt, const uint16_t * d_dn_ctx,
        const uint16_t * S_hist, const uint16_t * y_out, const uint16_t * y_irms_out,
        const uint16_t * conv_qkv, const uint16_t * z, const uint16_t * ba,
        const uint16_t * ssm_dt, const uint16_t * ssm_a, const uint16_t * ssm_norm,
        int dk, int dv, int n_kh, int n_vh, uint16_t dn_eps, size_t n_tokens) {
    const size_t key_dim = (size_t)dk * (size_t)n_kh;
    const size_t val_dim = (size_t)dv * (size_t)n_vh;
    const size_t conv_ch = 2 * key_dim + val_dim;
    const size_t state_sz = (size_t)dv * (size_t)dk;
    const uint16_t inv_sqrt_dk = p16_inv_sqrt_dim(dk);
    const uint16_t inv_dv = p16_div(PTLF_ONE16, p16_of_pos_int(dv));
    const int max_d = (dk > dv) ? dk : dv;
    memset(d_conv_qkv, 0, n_tokens * conv_ch * sizeof(uint16_t));
    memset(d_z, 0, n_tokens * val_dim * sizeof(uint16_t));
    memset(d_ba, 0, n_tokens * (size_t)(2 * n_vh) * sizeof(uint16_t));
    memset(d_ssm_norm, 0, (size_t)dv * sizeof(uint16_t));
    memset(d_ssm_a, 0, (size_t)n_vh * sizeof(uint16_t));
    memset(d_ssm_dt, 0, (size_t)n_vh * sizeof(uint16_t));
    uint16_t * adj_S     = (uint16_t *)calloc(state_sz, sizeof(uint16_t));
    uint16_t * q_buf     = (uint16_t *)malloc((size_t)dk * sizeof(uint16_t));
    uint16_t * k_buf     = (uint16_t *)malloc((size_t)dk * sizeof(uint16_t));
    uint16_t * adj_q     = (uint16_t *)malloc((size_t)dk * sizeof(uint16_t));
    uint16_t * adj_k     = (uint16_t *)malloc((size_t)dk * sizeof(uint16_t));
    uint16_t * adj_S_row = (uint16_t *)malloc((size_t)dk * sizeof(uint16_t));
    uint16_t * adj_o     = (uint16_t *)malloc((size_t)dv * sizeof(uint16_t));
    uint16_t * g_buf     = (uint16_t *)malloc((size_t)dv * sizeof(uint16_t));
    uint16_t * u_buf     = (uint16_t *)malloc((size_t)dv * sizeof(uint16_t));
    uint16_t * gu_buf    = (uint16_t *)malloc((size_t)dv * sizeof(uint16_t));
    uint16_t * p_buf     = (uint16_t *)malloc((size_t)max_d * sizeof(uint16_t));
    for (int h = 0; h < n_vh; ++h) {
        const int hk = h % n_kh;
        memset(adj_S, 0, state_sz * sizeof(uint16_t));
        for (int ti = (int)n_tokens - 1; ti >= 0; --ti) {
            size_t t = (size_t)ti;
            const uint16_t * crow = conv_qkv + t * conv_ch;
            const uint16_t * q_in = crow + (size_t)hk * (size_t)dk;
            const uint16_t * k_in = crow + key_dim + (size_t)hk * (size_t)dk;
            const uint16_t * v_in = crow + 2 * key_dim + (size_t)h * (size_t)dv;
            const uint16_t * z_in = z + t * val_dim + (size_t)h * (size_t)dv;
            uint16_t * dz_out = d_z + t * val_dim + (size_t)h * (size_t)dv;
            const uint16_t * dc = d_dn_ctx + t * val_dim + (size_t)h * (size_t)dv;
            const uint16_t * y_row = y_out + t * val_dim + (size_t)h * (size_t)dv;
            uint16_t y_irms = y_irms_out[t * (size_t)n_vh + (size_t)h];
            for (int j = 0; j < dv; ++j) {
                uint16_t zj = z_in[j];
                uint16_t sig_z = p16_sigmoid(zj);
                uint16_t sil_z = p16_mul(zj, sig_z);
                uint16_t dsil_z = p16_mul(sig_z, p16_add(PTLF_ONE16, p16_mul(zj, p16_sub(PTLF_ONE16, sig_z))));
                uint16_t uj = p16_mul(y_row[j], y_irms);
                uint16_t ynj = ssm_norm ? p16_mul(uj, ssm_norm[j]) : uj;
                dz_out[j] = p16_mul(dc[j], p16_mul(ynj, dsil_z));
                uint16_t dyn = p16_mul(dc[j], sil_z);
                if (ssm_norm) {
                    d_ssm_norm[j] = p16_add(d_ssm_norm[j], p16_mul(dyn, uj));
                }
                uint16_t gj = ssm_norm ? p16_mul(dyn, ssm_norm[j]) : dyn;
                u_buf[j] = uj;
                g_buf[j] = gj;
                gu_buf[j] = p16_mul(gj, uj);
            }
            uint16_t dot_gu = p16_mul(ptlf_p16_sum_n_vec(gu_buf, (size_t)dv), inv_dv);
            for (int j = 0; j < dv; ++j) {
                adj_o[j] = p16_mul(y_irms, p16_sub(g_buf[j], p16_mul(u_buf[j], dot_gu)));
            }
            const uint16_t * bar = ba + t * (size_t)(2 * n_vh);
            uint16_t * dbar = d_ba + t * (size_t)(2 * n_vh);
            uint16_t beta = p16_sigmoid(bar[h]);
            uint16_t alpha_b = ssm_dt ? p16_add(bar[n_vh + h], ssm_dt[h]) : bar[n_vh + h];
            uint16_t sp = p16_softplus(alpha_b);
            uint16_t decay = p16_exp(p16_mul(ssm_a[h], sp));
            for (int i = 0; i < dk; ++i) p_buf[i] = p16_mul(q_in[i], q_in[i]);
            uint16_t q_inv = p16_rsqrt(p16_add(ptlf_p16_sum_n_vec(p_buf, (size_t)dk), dn_eps));
            uint16_t q_sc = p16_mul(q_inv, inv_sqrt_dk);
            for (int i = 0; i < dk; ++i) q_buf[i] = p16_mul(q_in[i], q_sc);
            for (int i = 0; i < dk; ++i) p_buf[i] = p16_mul(k_in[i], k_in[i]);
            uint16_t k_inv = p16_rsqrt(p16_add(ptlf_p16_sum_n_vec(p_buf, (size_t)dk), dn_eps));
            for (int i = 0; i < dk; ++i) k_buf[i] = p16_mul(k_in[i], k_inv);
            const uint16_t * S_prev = S_hist + (t * (size_t)n_vh + (size_t)h) * state_sz;
            const uint16_t * S_cur  = S_hist + ((t + 1) * (size_t)n_vh + (size_t)h) * state_sz;
            memset(adj_q, 0, (size_t)dk * sizeof(uint16_t));
            memset(adj_k, 0, (size_t)dk * sizeof(uint16_t));
            uint16_t adj_beta = 0;
            uint16_t adj_decay = 0;
            uint16_t * dcrow = d_conv_qkv + t * conv_ch;
            for (int j = 0; j < dv; ++j) {
                const uint16_t * sp_row = S_prev + (size_t)j * (size_t)dk;
                const uint16_t * sc_row = S_cur + (size_t)j * (size_t)dk;
                uint16_t * aS_row = adj_S + (size_t)j * (size_t)dk;
                for (int i = 0; i < dk; ++i) {
                    p_buf[i] = p16_mul(p16_mul(sp_row[i], decay), k_buf[i]);
                }
                uint16_t v_pred = ptlf_p16_sum_n_vec(p_buf, (size_t)dk);
                uint16_t v_diff = p16_sub(v_in[j], v_pred);
                uint16_t delta_j = p16_mul(beta, v_diff);
                uint16_t aoj = adj_o[j];
                for (int i = 0; i < dk; ++i) {
                    uint16_t a_scur = p16_add(aS_row[i], p16_mul(q_buf[i], aoj));
                    adj_S_row[i] = a_scur;
                    adj_q[i] = p16_add(adj_q[i], p16_mul(sc_row[i], aoj));
                    p_buf[i] = p16_mul(k_buf[i], a_scur);
                }
                uint16_t adj_delta = ptlf_p16_sum_n_vec(p_buf, (size_t)dk);
                uint16_t adj_vj = p16_mul(beta, adj_delta);
                dcrow[2 * key_dim + (size_t)h * (size_t)dv + (size_t)j] = adj_vj;
                uint16_t adj_vpred = p16_neg(adj_vj);
                adj_beta = p16_add(adj_beta, p16_mul(v_diff, adj_delta));
                for (int i = 0; i < dk; ++i) {
                    uint16_t sdec = p16_mul(sp_row[i], decay);
                    uint16_t a_sdec = p16_add(adj_S_row[i], p16_mul(k_buf[i], adj_vpred));
                    adj_k[i] = p16_add(adj_k[i], p16_add(p16_mul(delta_j, adj_S_row[i]), p16_mul(sdec, adj_vpred)));
                    adj_decay = p16_add(adj_decay, p16_mul(sp_row[i], a_sdec));
                    aS_row[i] = p16_mul(decay, a_sdec);
                }
            }
            for (int i = 0; i < dk; ++i) p_buf[i] = p16_mul(adj_q[i], q_in[i]);
            uint16_t coeff_q = p16_mul(p16_mul(q_inv, q_inv), ptlf_p16_sum_n_vec(p_buf, (size_t)dk));
            uint16_t * dq_dst = dcrow + (size_t)hk * (size_t)dk;
            for (int i = 0; i < dk; ++i) {
                uint16_t dqi = p16_mul(q_sc, p16_sub(adj_q[i], p16_mul(q_in[i], coeff_q)));
                dq_dst[i] = p16_add(dq_dst[i], dqi);
            }
            for (int i = 0; i < dk; ++i) p_buf[i] = p16_mul(adj_k[i], k_in[i]);
            uint16_t coeff_k = p16_mul(p16_mul(k_inv, k_inv), ptlf_p16_sum_n_vec(p_buf, (size_t)dk));
            uint16_t * dk_dst = dcrow + key_dim + (size_t)hk * (size_t)dk;
            for (int i = 0; i < dk; ++i) {
                uint16_t dki = p16_mul(k_inv, p16_sub(adj_k[i], p16_mul(k_in[i], coeff_k)));
                dk_dst[i] = p16_add(dk_dst[i], dki);
            }
            dbar[h] = p16_mul(adj_beta, p16_mul(beta, p16_sub(PTLF_ONE16, beta)));
            uint16_t adj_g = p16_mul(adj_decay, decay);
            d_ssm_a[h] = p16_add(d_ssm_a[h], p16_mul(adj_g, sp));
            uint16_t adj_ab = p16_mul(p16_mul(adj_g, ssm_a[h]), p16_sigmoid(alpha_b));
            dbar[n_vh + h] = adj_ab;
            if (ssm_dt) {
                d_ssm_dt[h] = p16_add(d_ssm_dt[h], adj_ab);
            }
        }
    }
    free(adj_S); free(q_buf); free(k_buf); free(adj_q); free(adj_k);
    free(adj_S_row); free(adj_o); free(g_buf); free(u_buf); free(gu_buf); free(p_buf);
}

/* Polynomial-packed odd-m7 (uint32_t[8] + p16 scale) compressed optimizer state */
typedef struct {
    uint32_t qu32[8];
    uint16_t scale;
} ptlf_train_m7_block_t;

static inline ptlf_train_m7_block_t * ptlf_train_alloc_m7_zero(size_t n_blocks) {
    return (ptlf_train_m7_block_t *)calloc(n_blocks ? n_blocks : 1, sizeof(ptlf_train_m7_block_t));
}

#ifdef __cplusplus
extern "C" {
#endif
extern void ptlf_p16_sgd_step_m7(uint16_t * w, ptlf_train_m7_block_t * m_m7, const uint16_t * g, uint16_t lr, uint16_t beta, uint16_t wd, size_t n, size_t n_blocks);
extern void ptlf_p16_adamw_step_m7(uint16_t * w, ptlf_train_m7_block_t * m_m7, ptlf_train_m7_block_t * v_m7, const uint16_t * g, uint16_t lr, uint16_t b1, uint16_t b2, uint16_t inv_1mb1t, uint16_t inv_1mb2t, uint16_t eps, uint16_t wd, size_t n, size_t n_blocks);
#ifdef __cplusplus
}
#endif

/* Mutable PTLF16 parameter + lazy polynomial-m7 optimizer states (zero-copy + optional H*D basis) */
typedef struct {
    uint16_t * w;
    ptlf_train_m7_block_t * m_m7;
    ptlf_train_m7_block_t * v_m7;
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
    uint16_t * radix_k;
    uint16_t * radix_v;
    size_t radix_len;
    size_t radix_cap;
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
    size_t attn_window;
    int use_radix_kv;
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

static inline void ptlf_train_param_init(
        ptlf_train_param_t * p, const uint16_t * src, size_t n_rows, size_t n_cols,
        int inplace, int rotate, int already_rotated, size_t * max_n) {
    p->n_rows = n_rows;
    p->n_cols = n_cols;
    p->n = n_rows * n_cols;
    p->n_blocks = (p->n + 31) / 32;
    p->m_m7 = NULL;
    p->v_m7 = NULL;
    p->owns_w = 0;
    p->rotated = 0;
    if (!src || p->n == 0) {
        p->w = NULL;
        p->n = 0;
        p->n_blocks = 0;
        return;
    }
    if (p->n > *max_n) {
        *max_n = p->n;
    }
    if (inplace) {
        p->w = (uint16_t *)((uintptr_t)src);
        p->owns_w = 0;
    } else {
        p->w = (uint16_t *)malloc(p->n * sizeof(uint16_t));
        memcpy(p->w, src, p->n * sizeof(uint16_t));
        p->owns_w = 1;
    }
    if (rotate) {
        if (!already_rotated) {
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
    ptlf_train_model_t * tm = (ptlf_train_model_t *)calloc(1, sizeof(ptlf_train_model_t));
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
    int tied_out = (pm->output_w_raw.data != NULL && pm->output_w_raw.data == pm->tok_embd);
    tm->tied_out = tied_out;
    ptlf_train_param_init(&tm->tok_embd, pm->tok_embd, (size_t)pm->n_vocab, (size_t)pm->n_embd, inplace, 1, 0, &max_n);
    ptlf_train_param_init(&tm->output_norm, pm->output_norm, 1, (size_t)pm->n_embd, inplace, 0, 0, &max_n);
    if (tied_out) {
        tm->output_w = tm->tok_embd;
        tm->output_w.owns_w = 0;
    } else {
        ptlf_train_param_init(&tm->output_w, pm->output_w_raw.data, pm->output_w_raw.n_rows, pm->output_w_raw.n_cols, inplace, 1, 0, &max_n);
    }
    tm->layers = (ptlf_train_layer_t *)calloc((size_t)pm->n_layer, sizeof(ptlf_train_layer_t));
    for (int l = 0; l < pm->n_layer; ++l) {
        const ptlf_packed_layer_t * s = &pm->layers[l];
        ptlf_train_layer_t * d = &tm->layers[l];
        ptlf_train_param_init(&d->attn_norm, s->attn_norm, 1, (size_t)pm->n_embd, inplace, 0, 0, &max_n);
        ptlf_train_param_init(&d->attn_q_norm, s->attn_q_norm, 1, (size_t)pm->head_dim, inplace, 0, 0, &max_n);
        ptlf_train_param_init(&d->attn_k_norm, s->attn_k_norm, 1, (size_t)pm->head_dim, inplace, 0, 0, &max_n);
        ptlf_train_param_init(&d->wq, s->wq_raw.data, s->wq_raw.n_rows, s->wq_raw.n_cols, inplace, 1, 0, &max_n);
        ptlf_train_param_init(&d->wk, s->wk_raw.data, s->wk_raw.n_rows, s->wk_raw.n_cols, inplace, 1, 0, &max_n);
        ptlf_train_param_init(&d->wv, s->wv_raw.data, s->wv_raw.n_rows, s->wv_raw.n_cols, inplace, 1, 0, &max_n);
        ptlf_train_param_init(&d->wo, s->wo_raw.data, s->wo_raw.n_rows, s->wo_raw.n_cols, inplace, 1, 0, &max_n);
        ptlf_train_param_init(&d->bq, s->bq, 1, s->wq_raw.n_rows, inplace, 0, 0, &max_n);
        ptlf_train_param_init(&d->bk, s->bk, 1, s->wk_raw.n_rows, inplace, 0, 0, &max_n);
        ptlf_train_param_init(&d->bv, s->bv, 1, s->wv_raw.n_rows, inplace, 0, 0, &max_n);
        ptlf_train_param_init(&d->ffn_norm, s->ffn_norm, 1, (size_t)pm->n_embd, inplace, 0, 0, &max_n);
        ptlf_train_param_init(&d->w_gate, s->w_gate_raw.data, s->w_gate_raw.n_rows, s->w_gate_raw.n_cols, inplace, 1, 0, &max_n);
        ptlf_train_param_init(&d->w_up, s->w_up_raw.data, s->w_up_raw.n_rows, s->w_up_raw.n_cols, inplace, 1, 0, &max_n);
        ptlf_train_param_init(&d->w_down, s->w_down_raw.data, s->w_down_raw.n_rows, s->w_down_raw.n_cols, inplace, 1, 0, &max_n);
        d->n_expert = s->n_expert;
        d->n_expert_used = s->n_expert_used;
        d->moe_norm_weights = s->moe_norm_weights;
        d->ff_exp_dim = s->w_gate_exps_raw.n_rows;
        d->swiglu_alpha = s->swiglu_alpha;
        d->swiglu_limit = s->swiglu_limit;
        ptlf_train_param_init(&d->ffn_gate_inp, s->ffn_gate_inp_raw.data, s->ffn_gate_inp_raw.n_rows, s->ffn_gate_inp_raw.n_cols, inplace, 0, 0, &max_n);
        ptlf_train_param_init(&d->ffn_gate_inp_b, s->ffn_gate_inp_b, 1, s->ffn_gate_inp_raw.n_rows, inplace, 0, 0, &max_n);
        size_t tmp_max = 0;
        ptlf_train_param_init(&d->w_gate_exps, s->w_gate_exps_raw.data, s->w_gate_exps_raw.n_experts * s->w_gate_exps_raw.n_rows, s->w_gate_exps_raw.n_cols, inplace, 0, 0, &tmp_max);
        if (d->w_gate_exps.w) {
            size_t en = s->w_gate_exps_raw.n_rows * s->w_gate_exps_raw.n_cols;
            d->w_gate_exps.n_blocks = s->w_gate_exps_raw.n_experts * ((en + 31) / 32);
            if (en > max_n) max_n = en;
        }
        ptlf_train_param_init(&d->w_up_exps, s->w_up_exps_raw.data, s->w_up_exps_raw.n_experts * s->w_up_exps_raw.n_rows, s->w_up_exps_raw.n_cols, inplace, 0, 0, &tmp_max);
        if (d->w_up_exps.w) {
            size_t en = s->w_up_exps_raw.n_rows * s->w_up_exps_raw.n_cols;
            d->w_up_exps.n_blocks = s->w_up_exps_raw.n_experts * ((en + 31) / 32);
            if (en > max_n) max_n = en;
        }
        ptlf_train_param_init(&d->w_down_exps, s->w_down_exps_raw.data, s->w_down_exps_raw.n_experts * s->w_down_exps_raw.n_rows, s->w_down_exps_raw.n_cols, inplace, 0, 0, &tmp_max);
        if (d->w_down_exps.w) {
            size_t en = s->w_down_exps_raw.n_rows * s->w_down_exps_raw.n_cols;
            d->w_down_exps.n_blocks = s->w_down_exps_raw.n_experts * ((en + 31) / 32);
            if (en > max_n) max_n = en;
        }
        ptlf_train_param_init(&d->w_gate_exps_b, s->w_gate_exps_b, s->w_gate_exps_raw.n_experts, s->w_gate_exps_raw.n_rows, inplace, 0, 0, &tmp_max);
        if (d->w_gate_exps_b.w) {
            size_t en = s->w_gate_exps_raw.n_rows;
            d->w_gate_exps_b.n_blocks = s->w_gate_exps_raw.n_experts * ((en + 31) / 32);
            if (en > max_n) max_n = en;
        }
        ptlf_train_param_init(&d->w_up_exps_b, s->w_up_exps_b, s->w_up_exps_raw.n_experts, s->w_up_exps_raw.n_rows, inplace, 0, 0, &tmp_max);
        if (d->w_up_exps_b.w) {
            size_t en = s->w_up_exps_raw.n_rows;
            d->w_up_exps_b.n_blocks = s->w_up_exps_raw.n_experts * ((en + 31) / 32);
            if (en > max_n) max_n = en;
        }
        ptlf_train_param_init(&d->w_down_exps_b, s->w_down_exps_b, s->w_down_exps_raw.n_experts, s->w_down_exps_raw.n_rows, inplace, 0, 0, &tmp_max);
        if (d->w_down_exps_b.w) {
            size_t en = s->w_down_exps_raw.n_rows;
            d->w_down_exps_b.n_blocks = s->w_down_exps_raw.n_experts * ((en + 31) / 32);
            if (en > max_n) max_n = en;
        }
        ptlf_train_param_init(&d->w_gate_shexp, s->w_gate_shexp_raw.data, s->w_gate_shexp_raw.n_rows, s->w_gate_shexp_raw.n_cols, inplace, 0, 0, &max_n);
        ptlf_train_param_init(&d->w_up_shexp, s->w_up_shexp_raw.data, s->w_up_shexp_raw.n_rows, s->w_up_shexp_raw.n_cols, inplace, 0, 0, &max_n);
        ptlf_train_param_init(&d->w_down_shexp, s->w_down_shexp_raw.data, s->w_down_shexp_raw.n_rows, s->w_down_shexp_raw.n_cols, inplace, 0, 0, &max_n);
        d->is_recr = s->is_recr;
        d->dn_d_conv = s->dn_d_conv;
        d->dn_head_k_dim = s->dn_head_k_dim;
        d->dn_head_v_dim = s->dn_head_v_dim;
        d->dn_n_k_heads = s->dn_n_k_heads;
        d->dn_n_v_heads = s->dn_n_v_heads;
        d->dn_eps = s->dn_eps;
        size_t dn_conv_ch = (size_t)s->dn_head_k_dim * (size_t)s->dn_n_k_heads * 2 + (size_t)s->dn_head_v_dim * (size_t)s->dn_n_v_heads;
        ptlf_train_param_init(&d->wqkv, s->wqkv_raw.data, s->wqkv_raw.n_rows, s->wqkv_raw.n_cols, inplace, 0, 0, &max_n);
        ptlf_train_param_init(&d->wqkv_gate, s->wqkv_gate_raw.data, s->wqkv_gate_raw.n_rows, s->wqkv_gate_raw.n_cols, inplace, 0, 0, &max_n);
        ptlf_train_param_init(&d->wqkv_z, s->wqkv_z_raw.data, s->wqkv_z_raw.n_rows, s->wqkv_z_raw.n_cols, inplace, 0, 0, &max_n);
        ptlf_train_param_init(&d->ssm_beta, s->ssm_beta_raw.data, s->ssm_beta_raw.n_rows, s->ssm_beta_raw.n_cols, inplace, 0, 0, &max_n);
        ptlf_train_param_init(&d->ssm_alpha, s->ssm_alpha_raw.data, s->ssm_alpha_raw.n_rows, s->ssm_alpha_raw.n_cols, inplace, 0, 0, &max_n);
        ptlf_train_param_init(&d->ssm_ba, s->ssm_ba_raw.data, s->ssm_ba_raw.n_rows, s->ssm_ba_raw.n_cols, inplace, 0, 0, &max_n);
        ptlf_train_param_init(&d->ssm_out, s->ssm_out_raw.data, s->ssm_out_raw.n_rows, s->ssm_out_raw.n_cols, inplace, 0, 0, &max_n);
        ptlf_train_param_init(&d->ssm_conv1d, s->ssm_conv1d, dn_conv_ch, (size_t)s->dn_d_conv, inplace, 0, 0, &max_n);
        ptlf_train_param_init(&d->ssm_dt, s->ssm_dt, 1, (size_t)s->dn_n_v_heads, inplace, 0, 0, &max_n);
        ptlf_train_param_init(&d->ssm_a, s->ssm_a, 1, (size_t)s->dn_n_v_heads, inplace, 0, 0, &max_n);
        ptlf_train_param_init(&d->ssm_norm, s->ssm_norm, 1, (size_t)s->dn_head_v_dim, inplace, 0, 0, &max_n);
    }
    tm->grad_scratch_cap = max_n;
    tm->grad_scratch = (uint16_t *)calloc(max_n ? max_n : 1, sizeof(uint16_t));
    return tm;
}

static inline ptlf_train_model_t * ptlf_train_model_from_packed(const ptlf_packed_model_t * pm, int use_adamw) {
    return ptlf_train_model_from_packed_ex(pm, use_adamw, 0);
}

static inline void ptlf_train_model_free(ptlf_train_model_t * tm) {
    if (!tm) {
        return;
    }
    free(tm->grad_scratch);
    ptlf_train_param_free(&tm->tok_embd);
    ptlf_train_param_free(&tm->output_norm);
    ptlf_train_param_free(&tm->output_w);
    for (int l = 0; l < tm->n_layer; ++l) {
        ptlf_train_layer_t * d = &tm->layers[l];
        ptlf_train_param_free(&d->attn_norm);
        ptlf_train_param_free(&d->attn_q_norm);
        ptlf_train_param_free(&d->attn_k_norm);
        ptlf_train_param_free(&d->wq);
        ptlf_train_param_free(&d->wk);
        ptlf_train_param_free(&d->wv);
        ptlf_train_param_free(&d->wo);
        ptlf_train_param_free(&d->bq);
        ptlf_train_param_free(&d->bk);
        ptlf_train_param_free(&d->bv);
        ptlf_train_param_free(&d->ffn_norm);
        ptlf_train_param_free(&d->w_gate);
        ptlf_train_param_free(&d->w_up);
        ptlf_train_param_free(&d->w_down);
        ptlf_train_param_free(&d->ffn_gate_inp);
        ptlf_train_param_free(&d->ffn_gate_inp_b);
        ptlf_train_param_free(&d->w_gate_exps);
        ptlf_train_param_free(&d->w_up_exps);
        ptlf_train_param_free(&d->w_down_exps);
        ptlf_train_param_free(&d->w_gate_exps_b);
        ptlf_train_param_free(&d->w_up_exps_b);
        ptlf_train_param_free(&d->w_down_exps_b);
        ptlf_train_param_free(&d->w_gate_shexp);
        ptlf_train_param_free(&d->w_up_shexp);
        ptlf_train_param_free(&d->w_down_shexp);
        ptlf_train_param_free(&d->wqkv);
        ptlf_train_param_free(&d->wqkv_gate);
        ptlf_train_param_free(&d->wqkv_z);
        ptlf_train_param_free(&d->ssm_beta);
        ptlf_train_param_free(&d->ssm_alpha);
        ptlf_train_param_free(&d->ssm_ba);
        ptlf_train_param_free(&d->ssm_out);
        ptlf_train_param_free(&d->ssm_conv1d);
        ptlf_train_param_free(&d->ssm_dt);
        ptlf_train_param_free(&d->ssm_a);
        ptlf_train_param_free(&d->ssm_norm);
        free(d->radix_k);
        free(d->radix_v);
    }
    free(tm->layers);
    free(tm);
}

static inline void ptlf_train_gemm_mt(
        uint16_t * dst, const uint16_t * W, const uint16_t * X,
        size_t n_rows, size_t n_cols, size_t n_tokens) {
    if (ptlf_train_simd_gemm(dst, X, W, n_tokens, n_rows, n_cols)) {
        return;
    }
#if defined(_OPENMP)
#pragma omp parallel if(ptlf_train_omp_should_par(n_tokens * n_cols * 4u, n_rows))
    {
        int ith = omp_get_thread_num();
        int nth = omp_get_num_threads();
        size_t r0 = (n_rows * (size_t)ith) / (size_t)nth;
        size_t r1 = (n_rows * (size_t)(ith + 1)) / (size_t)nth;
        if (n_tokens == 1) {
            ptlf_p16_gemv(dst, W, X, n_rows, n_cols, r0, r1);
        } else {
            ptlf_p16_gemm(dst, W, X, n_rows, n_cols, n_tokens, r0, r1);
        }
    }
#else
    if (n_tokens == 1) {
        ptlf_p16_gemv(dst, W, X, n_rows, n_cols, 0, n_rows);
    } else {
        ptlf_p16_gemm(dst, W, X, n_rows, n_cols, n_tokens, 0, n_rows);
    }
#endif
}

static inline void ptlf_train_param_step(
        ptlf_train_param_t * p, const uint16_t * g, int use_adamw,
        uint16_t lr, uint16_t b1, uint16_t b2,
        uint16_t inv_1mb1t, uint16_t inv_1mb2t, uint16_t eps, uint16_t wd) {
    if (!p->w || p->n == 0) {
        return;
    }
    if (use_adamw == 2) {
        ptlf_p16_rung_step_stateless(p->w, g, (int32_t)lr, p->n);
        return;
    }
    if (!p->m_m7) {
        p->m_m7 = ptlf_train_alloc_m7_zero(p->n_blocks);
    }
    if (use_adamw) {
        if (!p->v_m7) {
            p->v_m7 = ptlf_train_alloc_m7_zero(p->n_blocks);
        }
        ptlf_p16_adamw_step_m7(p->w, p->m_m7, p->v_m7, g, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd, p->n, p->n_blocks);
    } else {
        ptlf_p16_sgd_step_m7(p->w, p->m_m7, g, lr, b1, wd, p->n, p->n_blocks);
    }
}

static inline void ptlf_train_param_step_slice(
        ptlf_train_param_t * p, size_t slice_idx, size_t slice_n, const uint16_t * g,
        int use_adamw, uint16_t lr, uint16_t b1, uint16_t b2,
        uint16_t inv_1mb1t, uint16_t inv_1mb2t, uint16_t eps, uint16_t wd) {
    if (!p->w || slice_n == 0) {
        return;
    }
    if (use_adamw == 2) {
        ptlf_p16_rung_step_stateless(p->w + slice_idx * slice_n, g, (int32_t)lr, slice_n);
        return;
    }
    if (!p->m_m7) {
        p->m_m7 = ptlf_train_alloc_m7_zero(p->n_blocks);
    }
    const size_t s_blks = (slice_n + 31) / 32;
    const size_t w_off = slice_idx * slice_n;
    const size_t b_off = slice_idx * s_blks;
    if (use_adamw) {
        if (!p->v_m7) {
            p->v_m7 = ptlf_train_alloc_m7_zero(p->n_blocks);
        }
        ptlf_p16_adamw_step_m7(p->w + w_off, p->m_m7 + b_off, p->v_m7 + b_off, g, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd, slice_n, s_blks);
    } else {
        ptlf_p16_sgd_step_m7(p->w + w_off, p->m_m7 + b_off, g, lr, b1, wd, slice_n, s_blks);
    }
}

/* One full forward + fused backward/update step in pure PTLF16 */
static inline uint16_t ptlf_train_step(
        ptlf_train_model_t * tm, const int32_t * tokens, const int32_t * targets,
        size_t n_tokens, uint16_t lr, uint16_t wd) {
    const int L = tm->n_layer;
    const size_t E = (size_t)tm->n_embd;
    const size_t F = (size_t)tm->n_ff;
    const size_t Q = (size_t)tm->n_head * (size_t)tm->head_dim;
    const size_t KV = (size_t)tm->n_head_kv * (size_t)tm->head_dim;
    const size_t V = (size_t)tm->n_vocab;
    const uint16_t b1 = (uint16_t)ptlf_ext_p16_ADAM_B1();
    const uint16_t b2 = (uint16_t)ptlf_ext_p16_ADAM_B2();
    const uint16_t eps = (uint16_t)ptlf_ext_p16_ADAM_EPS();
    if (lr != 0) {
        tm->step += 1;
        tm->b1_t = p16_mul(tm->b1_t, b1);
        tm->b2_t = p16_mul(tm->b2_t, b2);
    }
    const uint16_t inv_1mb1t = p16_div(PTLF_ONE16, p16_sub(PTLF_ONE16, tm->b1_t));
    const uint16_t inv_1mb2t = p16_div(PTLF_ONE16, p16_sub(PTLF_ONE16, tm->b2_t));
    int32_t * pos = (int32_t *)malloc(n_tokens * sizeof(int32_t));
    for (size_t t = 0; t < n_tokens; ++t) {
        pos[t] = (int32_t)t;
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
        int32_t  * moe_ids;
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

    ptlf_act_layer_t * acts = (ptlf_act_layer_t *)calloc((size_t)L, sizeof(ptlf_act_layer_t));
    uint16_t * x = (uint16_t *)malloc(n_tokens * E * sizeof(uint16_t));
    for (size_t t = 0; t < n_tokens; ++t) {
        int32_t tok = tokens[t];
        if (tok >= 0 && (size_t)tok < V) {
            if (tm->tok_embd.rotated) {
                ptlf_had32_inv_row(x + t * E, tm->tok_embd.w + (size_t)tok * E, E);
            } else {
                memcpy(x + t * E, tm->tok_embd.w + (size_t)tok * E, E * sizeof(uint16_t));
            }
        } else {
            memset(x + t * E, 0, E * sizeof(uint16_t));
        }
    }

    for (int l = 0; l < L; ++l) {
        ptlf_train_layer_t * ly = &tm->layers[l];
        ptlf_act_layer_t * ac = &acts[l];
        ac->x_in = (uint16_t *)malloc(n_tokens * E * sizeof(uint16_t));
        memcpy(ac->x_in, x, n_tokens * E * sizeof(uint16_t));
        ac->x_an = (uint16_t *)malloc(n_tokens * E * sizeof(uint16_t));
        ac->irms_a = (uint16_t *)malloc(n_tokens * sizeof(uint16_t));
        ptlf_p16_rmsnorm_fwd_save(ac->x_an, ac->irms_a, ac->x_in, ly->attn_norm.w, tm->eps_p16, n_tokens, E);
        if (ly->is_recr != 0) {
            const int dk = ly->dn_head_k_dim;
            const int dv = ly->dn_head_v_dim;
            const int n_kh = ly->dn_n_k_heads;
            const int n_vh = ly->dn_n_v_heads;
            const size_t key_dim = (size_t)dk * (size_t)n_kh;
            const size_t val_dim = (size_t)dv * (size_t)n_vh;
            const size_t conv_ch = 2 * key_dim + val_dim;
            ac->dn_qkv_in = (uint16_t *)malloc(n_tokens * conv_ch * sizeof(uint16_t));
            ac->dn_z = (uint16_t *)calloc(n_tokens * val_dim, sizeof(uint16_t));
            if (ly->wqkv_z.w) {
                const size_t qkvz_dim = ly->wqkv_z.n_rows;
                uint16_t * qkvz = (uint16_t *)malloc(n_tokens * qkvz_dim * sizeof(uint16_t));
                ptlf_train_gemm_mt(qkvz, ly->wqkv_z.w, ac->x_an, qkvz_dim, E, n_tokens);
                const size_t z_off = qkvz_dim - val_dim;
                for (size_t t = 0; t < n_tokens; ++t) {
                    memcpy(ac->dn_qkv_in + t * conv_ch, qkvz + t * qkvz_dim, conv_ch * sizeof(uint16_t));
                    memcpy(ac->dn_z + t * val_dim, qkvz + t * qkvz_dim + z_off, val_dim * sizeof(uint16_t));
                }
                free(qkvz);
            } else {
                ptlf_train_gemm_mt(ac->dn_qkv_in, ly->wqkv.w, ac->x_an, conv_ch, E, n_tokens);
                if (ly->wqkv_gate.w) {
                    ptlf_train_gemm_mt(ac->dn_z, ly->wqkv_gate.w, ac->x_an, val_dim, E, n_tokens);
                }
            }
            ac->dn_ba = (uint16_t *)calloc(n_tokens * (size_t)(2 * n_vh), sizeof(uint16_t));
            if (ly->ssm_ba.w) {
                ptlf_train_gemm_mt(ac->dn_ba, ly->ssm_ba.w, ac->x_an, (size_t)(2 * n_vh), E, n_tokens);
            } else {
                uint16_t * b_tmp = (uint16_t *)calloc(n_tokens * (size_t)n_vh, sizeof(uint16_t));
                uint16_t * a_tmp = (uint16_t *)calloc(n_tokens * (size_t)n_vh, sizeof(uint16_t));
                if (ly->ssm_beta.w)  ptlf_train_gemm_mt(b_tmp, ly->ssm_beta.w, ac->x_an, (size_t)n_vh, E, n_tokens);
                if (ly->ssm_alpha.w) ptlf_train_gemm_mt(a_tmp, ly->ssm_alpha.w, ac->x_an, (size_t)n_vh, E, n_tokens);
                for (size_t t = 0; t < n_tokens; ++t) {
                    memcpy(ac->dn_ba + t * (size_t)(2 * n_vh), b_tmp + t * (size_t)n_vh, (size_t)n_vh * sizeof(uint16_t));
                    memcpy(ac->dn_ba + t * (size_t)(2 * n_vh) + (size_t)n_vh, a_tmp + t * (size_t)n_vh, (size_t)n_vh * sizeof(uint16_t));
                }
                free(b_tmp);
                free(a_tmp);
            }
            ac->dn_conv_pre = (uint16_t *)malloc(n_tokens * conv_ch * sizeof(uint16_t));
            ac->dn_conv_qkv = (uint16_t *)malloc(n_tokens * conv_ch * sizeof(uint16_t));
            ptlf_dn_conv_fwd(ac->dn_conv_pre, ac->dn_conv_qkv, ac->dn_qkv_in, ly->ssm_conv1d.w, n_tokens, conv_ch, ly->dn_d_conv);
            ac->dn_S_hist = (uint16_t *)calloc((n_tokens + 1) * (size_t)n_vh * (size_t)dv * (size_t)dk, sizeof(uint16_t));
            ac->dn_y = (uint16_t *)malloc(n_tokens * val_dim * sizeof(uint16_t));
            ac->dn_y_irms = (uint16_t *)malloc(n_tokens * (size_t)n_vh * sizeof(uint16_t));
            ac->dn_ctx = (uint16_t *)malloc(n_tokens * val_dim * sizeof(uint16_t));
            ptlf_dn_rec_fwd(ac->dn_ctx, ac->dn_S_hist, ac->dn_y, ac->dn_y_irms, ac->dn_conv_qkv, ac->dn_z, ac->dn_ba, ly->ssm_dt.w, ly->ssm_a.w, ly->ssm_norm.w, dk, dv, n_kh, n_vh, ly->dn_eps, n_tokens);
            uint16_t * attn_out = (uint16_t *)malloc(n_tokens * E * sizeof(uint16_t));
            ptlf_train_gemm_mt(attn_out, ly->ssm_out.w, ac->dn_ctx, E, val_dim, n_tokens);
            ptlf_train_p16_add_vec(x, ac->x_in, attn_out, n_tokens * E);
            free(attn_out);
        } else {
            if (ly->wq.rotated) {
                ptlf_had32_fwd_mat_inplace(ac->x_an, n_tokens, E);
            }
            uint16_t * q_pre = (uint16_t *)malloc(n_tokens * Q * sizeof(uint16_t));
            uint16_t * k_pre = (uint16_t *)malloc(n_tokens * KV * sizeof(uint16_t));
            ac->v = (uint16_t *)malloc(n_tokens * KV * sizeof(uint16_t));
            ptlf_train_gemm_mt(q_pre, ly->wq.w, ac->x_an, Q, E, n_tokens);
            ptlf_train_gemm_mt(k_pre, ly->wk.w, ac->x_an, KV, E, n_tokens);
            ptlf_train_gemm_mt(ac->v, ly->wv.w, ac->x_an, KV, E, n_tokens);
            for (size_t t = 0; t < n_tokens; ++t) {
                if (ly->bq.w) ptlf_p16_add_vec(q_pre + t * Q, q_pre + t * Q, ly->bq.w, Q);
                if (ly->bk.w) ptlf_p16_add_vec(k_pre + t * KV, k_pre + t * KV, ly->bk.w, KV);
                if (ly->bv.w) ptlf_p16_add_vec(ac->v + t * KV, ac->v + t * KV, ly->bv.w, KV);
            }
            if (ly->attn_q_norm.w) {
                ac->q_pre_norm = q_pre;
                ac->irms_q = (uint16_t *)malloc(n_tokens * (size_t)tm->n_head * sizeof(uint16_t));
                uint16_t * q_norm = (uint16_t *)malloc(n_tokens * Q * sizeof(uint16_t));
                ptlf_p16_rmsnorm_head_fwd_save(q_norm, ac->irms_q, ac->q_pre_norm, ly->attn_q_norm.w, tm->eps_p16, n_tokens, (size_t)tm->n_head, (size_t)tm->head_dim);
                q_pre = q_norm;
            }
            if (ly->attn_k_norm.w) {
                ac->k_pre_norm = k_pre;
                ac->irms_k = (uint16_t *)malloc(n_tokens * (size_t)tm->n_head_kv * sizeof(uint16_t));
                uint16_t * k_norm = (uint16_t *)malloc(n_tokens * KV * sizeof(uint16_t));
                ptlf_p16_rmsnorm_head_fwd_save(k_norm, ac->irms_k, ac->k_pre_norm, ly->attn_k_norm.w, tm->eps_p16, n_tokens, (size_t)tm->n_head_kv, (size_t)tm->head_dim);
                k_pre = k_norm;
            }
            ac->q_rope = (uint16_t *)malloc(n_tokens * Q * sizeof(uint16_t));
            ac->k_rope = (uint16_t *)malloc(n_tokens * KV * sizeof(uint16_t));
            ptlf_p16_rope_fwd_ex(ac->q_rope, q_pre, pos, tm->head_dim, tm->n_head, tm->freq_base_p16, tm->rope_type, n_tokens, tm->rope_step, tm->sin_qtr);
            ptlf_p16_rope_fwd_ex(ac->k_rope, k_pre, pos, tm->head_dim, tm->n_head_kv, tm->freq_base_p16, tm->rope_type, n_tokens, tm->rope_step, tm->sin_qtr);
            free(q_pre);
            free(k_pre);
            const size_t p_stride = (tm->attn_window > 0 && tm->attn_window < n_tokens) ? tm->attn_window : n_tokens;
            ac->probs = (uint16_t *)malloc((size_t)tm->n_head * n_tokens * p_stride * sizeof(uint16_t));
            ac->attn_ctx = (uint16_t *)malloc(n_tokens * Q * sizeof(uint16_t));
            ptlf_p16_causal_attn_fwd_sw(
                ac->attn_ctx, ac->probs, p_stride,
                ac->q_rope, ac->k_rope, ac->v,
                (tm->use_radix_kv && lr != 0) ? ly->radix_k : NULL,
                (tm->use_radix_kv && lr != 0) ? ly->radix_v : NULL,
                (tm->use_radix_kv && lr != 0) ? ly->radix_len : 0,
                tm->attn_window,
                tm->n_head, tm->n_head_kv, tm->head_dim, tm->attn_scale, n_tokens);
            if (ly->wo.rotated) {
                ptlf_had32_fwd_mat_inplace(ac->attn_ctx, n_tokens, Q);
            }
            uint16_t * attn_out = (uint16_t *)malloc(n_tokens * E * sizeof(uint16_t));
            ptlf_train_gemm_mt(attn_out, ly->wo.w, ac->attn_ctx, E, Q, n_tokens);
            ptlf_train_p16_add_vec(x, ac->x_in, attn_out, n_tokens * E);
            free(attn_out);
        }

        ac->x_mid = (uint16_t *)malloc(n_tokens * E * sizeof(uint16_t));
        memcpy(ac->x_mid, x, n_tokens * E * sizeof(uint16_t));
        ac->x_fn = (uint16_t *)malloc(n_tokens * E * sizeof(uint16_t));
        ac->irms_f = (uint16_t *)malloc(n_tokens * sizeof(uint16_t));
        ptlf_p16_rmsnorm_fwd_save(ac->x_fn, ac->irms_f, ac->x_mid, ly->ffn_norm.w, tm->eps_p16, n_tokens, E);

        if (ly->n_expert > 0 && ly->w_gate_exps.w != NULL) {
            const size_t n_exp = (size_t)ly->n_expert;
            const size_t topk = (size_t)((ly->n_expert_used > 0) ? ly->n_expert_used : 1);
            const size_t Fe = ly->ff_exp_dim;
            uint16_t * r_logits = (uint16_t *)malloc(n_tokens * n_exp * sizeof(uint16_t));
            ptlf_train_gemm_mt(r_logits, ly->ffn_gate_inp.w, ac->x_fn, n_exp, E, n_tokens);
            if (ly->ffn_gate_inp_b.w) {
                for (size_t t = 0; t < n_tokens; ++t) {
                    ptlf_p16_add_vec(r_logits + t * n_exp, r_logits + t * n_exp, ly->ffn_gate_inp_b.w, n_exp);
                }
            }
            ac->moe_ids = (int32_t *)malloc(n_tokens * topk * sizeof(int32_t));
            ac->moe_probs = (uint16_t *)malloc(n_tokens * n_exp * sizeof(uint16_t));
            ac->moe_w = (uint16_t *)malloc(n_tokens * topk * sizeof(uint16_t));
            ac->moe_w_sum = (uint16_t *)malloc(n_tokens * sizeof(uint16_t));
            ptlf_moe_route_fwd(ac->moe_ids, ac->moe_probs, ac->moe_w, ac->moe_w_sum, r_logits, n_tokens, n_exp, topk, ly->moe_norm_weights);
            free(r_logits);
            const size_t n_slots = n_tokens * topk;
            ac->moe_gate = (uint16_t *)malloc(n_slots * Fe * sizeof(uint16_t));
            ac->moe_up = (uint16_t *)malloc(n_slots * Fe * sizeof(uint16_t));
            ac->moe_h = (uint16_t *)malloc(n_slots * Fe * sizeof(uint16_t));
            ac->moe_down = (uint16_t *)malloc(n_slots * E * sizeof(uint16_t));
            uint16_t * ff_out = (uint16_t *)calloc(n_tokens * E, sizeof(uint16_t));
            for (size_t t = 0; t < n_tokens; ++t) {
                const uint16_t * xt = ac->x_fn + t * E;
                uint16_t * ft = ff_out + t * E;
                for (size_t k = 0; k < topk; ++k) {
                    size_t slot = t * topk + k;
                    size_t e = (size_t)ac->moe_ids[slot];
                    uint16_t * mg = ac->moe_gate + slot * Fe;
                    uint16_t * mu = ac->moe_up + slot * Fe;
                    uint16_t * mh = ac->moe_h + slot * Fe;
                    uint16_t * md = ac->moe_down + slot * E;
                    ptlf_train_gemm_mt(mg, ly->w_gate_exps.w + e * Fe * E, xt, Fe, E, 1);
                    ptlf_train_gemm_mt(mu, ly->w_up_exps.w + e * Fe * E, xt, Fe, E, 1);
                    if (ly->w_gate_exps_b.w) ptlf_p16_add_vec(mg, mg, ly->w_gate_exps_b.w + e * Fe, Fe);
                    if (ly->w_up_exps_b.w)   ptlf_p16_add_vec(mu, mu, ly->w_up_exps_b.w + e * Fe, Fe);
                    if (ly->swiglu_alpha != 0) {
                        ptlf_p16_swiglu_clamped_fwd(mh, mg, mu, ly->swiglu_alpha, ly->swiglu_limit, Fe);
                    } else {
                        ptlf_p16_swiglu_vec(mh, mg, mu, Fe);
                    }
                    ptlf_train_gemm_mt(md, ly->w_down_exps.w + e * E * Fe, mh, E, Fe, 1);
                    if (ly->w_down_exps_b.w) ptlf_p16_add_vec(md, md, ly->w_down_exps_b.w + e * E, E);
                    uint16_t wk = ac->moe_w[slot];
                    for (size_t c = 0; c < E; ++c) {
                        ft[c] = p16_add(ft[c], p16_mul(wk, md[c]));
                    }
                }
            }
            if (ly->w_gate_shexp.w) {
                const size_t Fs = ly->w_gate_shexp.n_rows;
                ac->sh_gate = (uint16_t *)malloc(n_tokens * Fs * sizeof(uint16_t));
                ac->sh_up = (uint16_t *)malloc(n_tokens * Fs * sizeof(uint16_t));
                ac->sh_h = (uint16_t *)malloc(n_tokens * Fs * sizeof(uint16_t));
                ptlf_train_gemm_mt(ac->sh_gate, ly->w_gate_shexp.w, ac->x_fn, Fs, E, n_tokens);
                ptlf_train_gemm_mt(ac->sh_up, ly->w_up_shexp.w, ac->x_fn, Fs, E, n_tokens);
                ptlf_train_p16_swiglu_vec(ac->sh_h, ac->sh_gate, ac->sh_up, n_tokens * Fs);
                uint16_t * sh_out = (uint16_t *)malloc(n_tokens * E * sizeof(uint16_t));
                ptlf_train_gemm_mt(sh_out, ly->w_down_shexp.w, ac->sh_h, E, Fs, n_tokens);
                ptlf_train_p16_add_vec(ff_out, ff_out, sh_out, n_tokens * E);
                free(sh_out);
            }
            ptlf_train_p16_add_vec(x, ac->x_mid, ff_out, n_tokens * E);
            free(ff_out);
        } else {
            if (ly->w_gate.rotated) {
                ptlf_had32_fwd_mat_inplace(ac->x_fn, n_tokens, E);
            }
            ac->gate = (uint16_t *)malloc(n_tokens * F * sizeof(uint16_t));
            ac->up = (uint16_t *)malloc(n_tokens * F * sizeof(uint16_t));
            ac->ff_h = (uint16_t *)malloc(n_tokens * F * sizeof(uint16_t));
            ptlf_train_gemm_mt(ac->gate, ly->w_gate.w, ac->x_fn, F, E, n_tokens);
            ptlf_train_gemm_mt(ac->up, ly->w_up.w, ac->x_fn, F, E, n_tokens);
            ptlf_train_p16_swiglu_vec(ac->ff_h, ac->gate, ac->up, n_tokens * F);
            if (ly->w_down.rotated) {
                ptlf_had32_fwd_mat_inplace(ac->ff_h, n_tokens, F);
            }
            uint16_t * ff_out = (uint16_t *)malloc(n_tokens * E * sizeof(uint16_t));
            ptlf_train_gemm_mt(ff_out, ly->w_down.w, ac->ff_h, E, F, n_tokens);
            ptlf_train_p16_add_vec(x, ac->x_mid, ff_out, n_tokens * E);
            free(ff_out);
        }
    }

    uint16_t * x_out_norm = (uint16_t *)malloc(n_tokens * E * sizeof(uint16_t));
    uint16_t * irms_out = (uint16_t *)malloc(n_tokens * sizeof(uint16_t));
    ptlf_p16_rmsnorm_fwd_save(x_out_norm, irms_out, x, tm->output_norm.w, tm->eps_p16, n_tokens, E);
    if (tm->output_w.rotated) {
        ptlf_had32_fwd_mat_inplace(x_out_norm, n_tokens, E);
    }
    uint16_t * logits = (uint16_t *)malloc(n_tokens * V * sizeof(uint16_t));
    uint16_t * dlogits = (uint16_t *)malloc(n_tokens * V * sizeof(uint16_t));
    ptlf_train_gemm_mt(logits, tm->output_w.w, x_out_norm, V, E, n_tokens);
    uint16_t loss = ptlf_p16_cross_entropy_grad(dlogits, logits, targets, n_tokens, V);
    free(logits);

    if (lr == 0) {
        free(dlogits); free(x_out_norm); free(irms_out); free(x);
        for (int l = 0; l < L; ++l) {
            ptlf_act_layer_t * ac = &acts[l];
            free(ac->x_in); free(ac->x_an); free(ac->irms_a);
            free(ac->q_pre_norm); free(ac->irms_q); free(ac->k_pre_norm); free(ac->irms_k);
            free(ac->q_rope); free(ac->k_rope); free(ac->v); free(ac->probs); free(ac->attn_ctx);
            free(ac->x_mid); free(ac->x_fn); free(ac->irms_f);
            free(ac->gate); free(ac->up); free(ac->ff_h);
            free(ac->moe_ids); free(ac->moe_probs); free(ac->moe_w); free(ac->moe_w_sum);
            free(ac->moe_gate); free(ac->moe_up); free(ac->moe_h); free(ac->moe_down);
            free(ac->sh_gate); free(ac->sh_up); free(ac->sh_h);
            free(ac->dn_qkv_in); free(ac->dn_z); free(ac->dn_ba);
            free(ac->dn_conv_pre); free(ac->dn_conv_qkv); free(ac->dn_S_hist);
            free(ac->dn_y); free(ac->dn_y_irms); free(ac->dn_ctx);
        }
        free(acts);
        free(pos);
        return loss;
    }

    /* Fused backward + immediate optimizer update per parameter using grad_scratch */
    uint16_t * gbuf = tm->grad_scratch;
    uint16_t * dx_norm = (uint16_t *)malloc(n_tokens * E * sizeof(uint16_t));
    uint16_t * dx = (uint16_t *)malloc(n_tokens * E * sizeof(uint16_t));
    ptlf_p16_gemm_bwd_x(dx_norm, dlogits, tm->output_w.w, n_tokens, V, E);
    if (tm->output_w.rotated) {
        ptlf_had32_inv_mat_inplace(dx_norm, n_tokens, E);
    }
    uint16_t * g_tied = NULL;
    ptlf_p16_gemm_bwd_w(gbuf, dlogits, x_out_norm, n_tokens, V, E);
    if (tm->tied_out) {
        g_tied = (uint16_t *)malloc(tm->tok_embd.n * sizeof(uint16_t));
        memcpy(g_tied, gbuf, tm->tok_embd.n * sizeof(uint16_t));
    } else {
        ptlf_train_param_step(&tm->output_w, gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
    }
    free(dlogits);
    free(x_out_norm);
    ptlf_p16_rmsnorm_bwd(dx, gbuf, dx_norm, x, tm->output_norm.w, irms_out, n_tokens, E);
    ptlf_train_param_step(&tm->output_norm, gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, 0);
    free(dx_norm);
    free(irms_out);
    free(x);

    for (int l = L - 1; l >= 0; --l) {
        ptlf_train_layer_t * ly = &tm->layers[l];
        ptlf_act_layer_t * ac = &acts[l];
        if (ly->n_expert > 0 && ly->w_gate_exps.w != NULL) {
            const size_t n_exp = (size_t)ly->n_expert;
            const size_t topk = (size_t)((ly->n_expert_used > 0) ? ly->n_expert_used : 1);
            const size_t Fe = ly->ff_exp_dim;
            const size_t n_slots = n_tokens * topk;
            uint16_t * d_x_fn = (uint16_t *)calloc(n_tokens * E, sizeof(uint16_t));
            uint16_t * d_r_logits = (uint16_t *)calloc(n_tokens * n_exp, sizeof(uint16_t));
            uint16_t * d_x_mid = (uint16_t *)malloc(n_tokens * E * sizeof(uint16_t));
            if (ly->w_gate_shexp.w) {
                const size_t Fs = ly->w_gate_shexp.n_rows;
                uint16_t * d_sh_h = (uint16_t *)malloc(n_tokens * Fs * sizeof(uint16_t));
                uint16_t * d_sh_g = (uint16_t *)malloc(n_tokens * Fs * sizeof(uint16_t));
                uint16_t * d_sh_u = (uint16_t *)malloc(n_tokens * Fs * sizeof(uint16_t));
                uint16_t * d_sh_x = (uint16_t *)malloc(n_tokens * E * sizeof(uint16_t));
                ptlf_p16_gemm_bwd_x(d_sh_h, dx, ly->w_down_shexp.w, n_tokens, E, Fs);
                ptlf_p16_gemm_bwd_w(gbuf, dx, ac->sh_h, n_tokens, E, Fs);
                ptlf_train_param_step(&ly->w_down_shexp, gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
                ptlf_p16_swiglu_bwd(d_sh_g, d_sh_u, d_sh_h, ac->sh_gate, ac->sh_up, n_tokens * Fs);
                ptlf_p16_gemm_bwd_x(d_sh_x, d_sh_g, ly->w_gate_shexp.w, n_tokens, Fs, E);
                ptlf_train_p16_add_vec(d_x_fn, d_x_fn, d_sh_x, n_tokens * E);
                ptlf_p16_gemm_bwd_x(d_sh_x, d_sh_u, ly->w_up_shexp.w, n_tokens, Fs, E);
                ptlf_train_p16_add_vec(d_x_fn, d_x_fn, d_sh_x, n_tokens * E);
                ptlf_p16_gemm_bwd_w(gbuf, d_sh_g, ac->x_fn, n_tokens, Fs, E);
                ptlf_train_param_step(&ly->w_gate_shexp, gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
                ptlf_p16_gemm_bwd_w(gbuf, d_sh_u, ac->x_fn, n_tokens, Fs, E);
                ptlf_train_param_step(&ly->w_up_shexp, gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
                free(d_sh_h); free(d_sh_g); free(d_sh_u); free(d_sh_x);
                free(ac->sh_gate); free(ac->sh_up); free(ac->sh_h);
            }
            uint16_t * d_w = (uint16_t *)malloc(topk * sizeof(uint16_t));
            uint16_t * d_psel = (uint16_t *)malloc(topk * sizeof(uint16_t));
            uint16_t * g_full = (uint16_t *)calloc(n_exp, sizeof(uint16_t));
            for (size_t t = 0; t < n_tokens; ++t) {
                const uint16_t * dxt = dx + t * E;
                const uint16_t * pt = ac->moe_probs + t * n_exp;
                uint16_t * drt = d_r_logits + t * n_exp;
                uint16_t dot_w_dw = 0;
                for (size_t k = 0; k < topk; ++k) {
                    size_t slot = t * topk + k;
                    uint16_t dwk = ptlf_p16_dot_vec(dxt, ac->moe_down + slot * E, E);
                    d_w[k] = dwk;
                    dot_w_dw = p16_add(dot_w_dw, p16_mul(ac->moe_w[slot], dwk));
                }
                uint16_t wsum = ac->moe_w_sum[t];
                memset(g_full, 0, n_exp * sizeof(uint16_t));
                uint16_t dot_pg = 0;
                for (size_t k = 0; k < topk; ++k) {
                    size_t slot = t * topk + k;
                    size_t e = (size_t)ac->moe_ids[slot];
                    uint16_t dpk = (ly->moe_norm_weights && wsum != 0) ? p16_div(p16_sub(d_w[k], dot_w_dw), wsum) : d_w[k];
                    d_psel[k] = dpk;
                    g_full[e] = dpk;
                    dot_pg = p16_add(dot_pg, p16_mul(pt[e], dpk));
                }
                for (size_t e = 0; e < n_exp; ++e) {
                    drt[e] = p16_mul(pt[e], p16_sub(g_full[e], dot_pg));
                }
            }
            free(d_w); free(d_psel); free(g_full);
            uint16_t * dx_r = (uint16_t *)malloc(n_tokens * E * sizeof(uint16_t));
            ptlf_p16_gemm_bwd_x(dx_r, d_r_logits, ly->ffn_gate_inp.w, n_tokens, n_exp, E);
            ptlf_train_p16_add_vec(d_x_fn, d_x_fn, dx_r, n_tokens * E);
            free(dx_r);
            ptlf_p16_gemm_bwd_w(gbuf, d_r_logits, ac->x_fn, n_tokens, n_exp, E);
            ptlf_train_param_step(&ly->ffn_gate_inp, gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
            if (ly->ffn_gate_inp_b.w) {
                ptlf_p16_bias_bwd(gbuf, d_r_logits, n_tokens, n_exp);
                ptlf_train_param_step(&ly->ffn_gate_inp_b, gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, 0);
            }
            free(d_r_logits);
            uint8_t * touched = (uint8_t *)calloc(n_exp, sizeof(uint8_t));
            for (size_t s = 0; s < n_slots; ++s) touched[ac->moe_ids[s]] = 1;
            size_t * e_toks = (size_t *)malloc(n_slots * sizeof(size_t));
            size_t * e_slots = (size_t *)malloc(n_slots * sizeof(size_t));
            for (size_t e = 0; e < n_exp; ++e) {
                if (!touched[e]) continue;
                size_t cnt = 0;
                for (size_t t = 0; t < n_tokens; ++t) {
                    for (size_t k = 0; k < topk; ++k) {
                        size_t slot = t * topk + k;
                        if ((size_t)ac->moe_ids[slot] == e) {
                            e_toks[cnt] = t;
                            e_slots[cnt] = slot;
                            ++cnt;
                        }
                    }
                }
                uint16_t * e_x    = (uint16_t *)malloc(cnt * E * sizeof(uint16_t));
                uint16_t * e_dy   = (uint16_t *)malloc(cnt * E * sizeof(uint16_t));
                uint16_t * e_gate = (uint16_t *)malloc(cnt * Fe * sizeof(uint16_t));
                uint16_t * e_up   = (uint16_t *)malloc(cnt * Fe * sizeof(uint16_t));
                uint16_t * e_h    = (uint16_t *)malloc(cnt * Fe * sizeof(uint16_t));
                for (size_t j = 0; j < cnt; ++j) {
                    size_t tj = e_toks[j];
                    size_t sj = e_slots[j];
                    uint16_t wj = ac->moe_w[sj];
                    memcpy(e_x + j * E, ac->x_fn + tj * E, E * sizeof(uint16_t));
                    memcpy(e_gate + j * Fe, ac->moe_gate + sj * Fe, Fe * sizeof(uint16_t));
                    memcpy(e_up + j * Fe, ac->moe_up + sj * Fe, Fe * sizeof(uint16_t));
                    memcpy(e_h + j * Fe, ac->moe_h + sj * Fe, Fe * sizeof(uint16_t));
                    uint16_t * dyj = e_dy + j * E;
                    const uint16_t * dxt = dx + tj * E;
                    for (size_t c = 0; c < E; ++c) dyj[c] = p16_mul(wj, dxt[c]);
                }
                uint16_t * e_dh  = (uint16_t *)malloc(cnt * Fe * sizeof(uint16_t));
                uint16_t * e_dg  = (uint16_t *)malloc(cnt * Fe * sizeof(uint16_t));
                uint16_t * e_du  = (uint16_t *)malloc(cnt * Fe * sizeof(uint16_t));
                uint16_t * e_dx  = (uint16_t *)malloc(cnt * E * sizeof(uint16_t));
                uint16_t * e_dx2 = (uint16_t *)malloc(cnt * E * sizeof(uint16_t));
                ptlf_p16_gemm_bwd_x(e_dh, e_dy, ly->w_down_exps.w + e * E * Fe, cnt, E, Fe);
                ptlf_p16_gemm_bwd_w(gbuf, e_dy, e_h, cnt, E, Fe);
                ptlf_train_param_step_slice(&ly->w_down_exps, e, E * Fe, gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
                if (ly->w_down_exps_b.w) {
                    ptlf_p16_bias_bwd(gbuf, e_dy, cnt, E);
                    ptlf_train_param_step_slice(&ly->w_down_exps_b, e, E, gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, 0);
                }
                if (ly->swiglu_alpha != 0) {
                    ptlf_p16_swiglu_clamped_bwd(e_dg, e_du, e_dh, e_gate, e_up, ly->swiglu_alpha, ly->swiglu_limit, cnt * Fe);
                } else {
                    ptlf_p16_swiglu_bwd(e_dg, e_du, e_dh, e_gate, e_up, cnt * Fe);
                }
                ptlf_p16_gemm_bwd_x(e_dx, e_dg, ly->w_gate_exps.w + e * Fe * E, cnt, Fe, E);
                ptlf_p16_gemm_bwd_x(e_dx2, e_du, ly->w_up_exps.w + e * Fe * E, cnt, Fe, E);
                ptlf_train_p16_add_vec(e_dx, e_dx, e_dx2, cnt * E);
                for (size_t j = 0; j < cnt; ++j) {
                    size_t tj = e_toks[j];
                    ptlf_p16_add_vec(d_x_fn + tj * E, d_x_fn + tj * E, e_dx + j * E, E);
                }
                ptlf_p16_gemm_bwd_w(gbuf, e_dg, e_x, cnt, Fe, E);
                ptlf_train_param_step_slice(&ly->w_gate_exps, e, Fe * E, gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
                ptlf_p16_gemm_bwd_w(gbuf, e_du, e_x, cnt, Fe, E);
                ptlf_train_param_step_slice(&ly->w_up_exps, e, Fe * E, gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
                if (ly->w_gate_exps_b.w) {
                    ptlf_p16_bias_bwd(gbuf, e_dg, cnt, Fe);
                    ptlf_train_param_step_slice(&ly->w_gate_exps_b, e, Fe, gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, 0);
                }
                if (ly->w_up_exps_b.w) {
                    ptlf_p16_bias_bwd(gbuf, e_du, cnt, Fe);
                    ptlf_train_param_step_slice(&ly->w_up_exps_b, e, Fe, gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, 0);
                }
                free(e_x); free(e_dy); free(e_gate); free(e_up); free(e_h);
                free(e_dh); free(e_dg); free(e_du); free(e_dx); free(e_dx2);
            }
            free(touched); free(e_toks); free(e_slots);
            ptlf_p16_rmsnorm_bwd(d_x_mid, gbuf, d_x_fn, ac->x_mid, ly->ffn_norm.w, ac->irms_f, n_tokens, E);
            ptlf_train_param_step(&ly->ffn_norm, gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, 0);
            ptlf_train_p16_add_vec(dx, dx, d_x_mid, n_tokens * E);
            free(d_x_fn); free(d_x_mid);
            free(ac->moe_ids); free(ac->moe_probs); free(ac->moe_w); free(ac->moe_w_sum);
            free(ac->moe_gate); free(ac->moe_up); free(ac->moe_h); free(ac->moe_down);
            free(ac->x_fn); free(ac->irms_f); free(ac->x_mid);
        } else {
            uint16_t * d_ff_h  = (uint16_t *)malloc(n_tokens * F * sizeof(uint16_t));
            uint16_t * d_gate  = (uint16_t *)malloc(n_tokens * F * sizeof(uint16_t));
            uint16_t * d_up    = (uint16_t *)malloc(n_tokens * F * sizeof(uint16_t));
            uint16_t * d_x_fn  = (uint16_t *)malloc(n_tokens * E * sizeof(uint16_t));
            uint16_t * d_x_fn2 = (uint16_t *)malloc(n_tokens * E * sizeof(uint16_t));
            uint16_t * d_x_mid = (uint16_t *)malloc(n_tokens * E * sizeof(uint16_t));
            ptlf_p16_gemm_bwd_x(d_ff_h, dx, ly->w_down.w, n_tokens, E, F);
            if (ly->w_down.rotated) {
                ptlf_had32_inv_mat_inplace(d_ff_h, n_tokens, F);
            }
            ptlf_p16_gemm_bwd_w(gbuf, dx, ac->ff_h, n_tokens, E, F);
            ptlf_train_param_step(&ly->w_down, gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
            ptlf_p16_swiglu_bwd(d_gate, d_up, d_ff_h, ac->gate, ac->up, n_tokens * F);
            ptlf_p16_gemm_bwd_x(d_x_fn, d_gate, ly->w_gate.w, n_tokens, F, E);
            ptlf_p16_gemm_bwd_x(d_x_fn2, d_up, ly->w_up.w, n_tokens, F, E);
            ptlf_train_p16_add_vec(d_x_fn, d_x_fn, d_x_fn2, n_tokens * E);
            if (ly->w_gate.rotated) {
                ptlf_had32_inv_mat_inplace(d_x_fn, n_tokens, E);
            }
            ptlf_p16_gemm_bwd_w(gbuf, d_gate, ac->x_fn, n_tokens, F, E);
            ptlf_train_param_step(&ly->w_gate, gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
            ptlf_p16_gemm_bwd_w(gbuf, d_up, ac->x_fn, n_tokens, F, E);
            ptlf_train_param_step(&ly->w_up, gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
            ptlf_p16_rmsnorm_bwd(d_x_mid, gbuf, d_x_fn, ac->x_mid, ly->ffn_norm.w, ac->irms_f, n_tokens, E);
            ptlf_train_param_step(&ly->ffn_norm, gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, 0);
            ptlf_train_p16_add_vec(dx, dx, d_x_mid, n_tokens * E);
            free(d_ff_h); free(d_gate); free(d_up); free(d_x_fn); free(d_x_fn2); free(d_x_mid);
            free(ac->gate); free(ac->up); free(ac->ff_h); free(ac->x_fn); free(ac->irms_f); free(ac->x_mid);
        }

        if (ly->is_recr != 0) {
            const int dk = ly->dn_head_k_dim;
            const int dv = ly->dn_head_v_dim;
            const int n_kh = ly->dn_n_k_heads;
            const int n_vh = ly->dn_n_v_heads;
            const size_t key_dim = (size_t)dk * (size_t)n_kh;
            const size_t val_dim = (size_t)dv * (size_t)n_vh;
            const size_t conv_ch = 2 * key_dim + val_dim;
            uint16_t * d_dn_ctx = (uint16_t *)malloc(n_tokens * val_dim * sizeof(uint16_t));
            ptlf_p16_gemm_bwd_x(d_dn_ctx, dx, ly->ssm_out.w, n_tokens, E, val_dim);
            ptlf_p16_gemm_bwd_w(gbuf, dx, ac->dn_ctx, n_tokens, E, val_dim);
            ptlf_train_param_step(&ly->ssm_out, gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
            uint16_t * d_conv_qkv = (uint16_t *)malloc(n_tokens * conv_ch * sizeof(uint16_t));
            uint16_t * d_z        = (uint16_t *)malloc(n_tokens * val_dim * sizeof(uint16_t));
            uint16_t * d_ba       = (uint16_t *)malloc(n_tokens * (size_t)(2 * n_vh) * sizeof(uint16_t));
            uint16_t * d_ssm_norm = (uint16_t *)malloc((size_t)dv * sizeof(uint16_t));
            uint16_t * d_ssm_a    = (uint16_t *)malloc((size_t)n_vh * sizeof(uint16_t));
            uint16_t * d_ssm_dt   = (uint16_t *)malloc((size_t)n_vh * sizeof(uint16_t));
            ptlf_dn_rec_bwd(d_conv_qkv, d_z, d_ba, d_ssm_norm, d_ssm_a, d_ssm_dt, d_dn_ctx, ac->dn_S_hist, ac->dn_y, ac->dn_y_irms, ac->dn_conv_qkv, ac->dn_z, ac->dn_ba, ly->ssm_dt.w, ly->ssm_a.w, ly->ssm_norm.w, dk, dv, n_kh, n_vh, ly->dn_eps, n_tokens);
            if (ly->ssm_norm.w) {
                memcpy(gbuf, d_ssm_norm, (size_t)dv * sizeof(uint16_t));
                ptlf_train_param_step(&ly->ssm_norm, gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, 0);
            }
            if (ly->ssm_a.w) {
                memcpy(gbuf, d_ssm_a, (size_t)n_vh * sizeof(uint16_t));
                ptlf_train_param_step(&ly->ssm_a, gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, 0);
            }
            if (ly->ssm_dt.w) {
                memcpy(gbuf, d_ssm_dt, (size_t)n_vh * sizeof(uint16_t));
                ptlf_train_param_step(&ly->ssm_dt, gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, 0);
            }
            uint16_t * d_qkv_in = (uint16_t *)malloc(n_tokens * conv_ch * sizeof(uint16_t));
            ptlf_dn_conv_bwd(d_qkv_in, gbuf, d_conv_qkv, ac->dn_conv_pre, ac->dn_qkv_in, ly->ssm_conv1d.w, n_tokens, conv_ch, ly->dn_d_conv);
            ptlf_train_param_step(&ly->ssm_conv1d, gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
            uint16_t * dx_an  = (uint16_t *)calloc(n_tokens * E, sizeof(uint16_t));
            uint16_t * dx_tmp = (uint16_t *)malloc(n_tokens * E * sizeof(uint16_t));
            uint16_t * dx_in  = (uint16_t *)malloc(n_tokens * E * sizeof(uint16_t));
            if (ly->wqkv_z.w) {
                const size_t qkvz_dim = ly->wqkv_z.n_rows;
                const size_t z_off = qkvz_dim - val_dim;
                uint16_t * d_qkvz = (uint16_t *)calloc(n_tokens * qkvz_dim, sizeof(uint16_t));
                for (size_t t = 0; t < n_tokens; ++t) {
                    memcpy(d_qkvz + t * qkvz_dim, d_qkv_in + t * conv_ch, conv_ch * sizeof(uint16_t));
                    memcpy(d_qkvz + t * qkvz_dim + z_off, d_z + t * val_dim, val_dim * sizeof(uint16_t));
                }
                ptlf_p16_gemm_bwd_x(dx_tmp, d_qkvz, ly->wqkv_z.w, n_tokens, qkvz_dim, E);
                ptlf_train_p16_add_vec(dx_an, dx_an, dx_tmp, n_tokens * E);
                ptlf_p16_gemm_bwd_w(gbuf, d_qkvz, ac->x_an, n_tokens, qkvz_dim, E);
                ptlf_train_param_step(&ly->wqkv_z, gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
                free(d_qkvz);
            } else {
                ptlf_p16_gemm_bwd_x(dx_tmp, d_qkv_in, ly->wqkv.w, n_tokens, conv_ch, E);
                ptlf_train_p16_add_vec(dx_an, dx_an, dx_tmp, n_tokens * E);
                ptlf_p16_gemm_bwd_w(gbuf, d_qkv_in, ac->x_an, n_tokens, conv_ch, E);
                ptlf_train_param_step(&ly->wqkv, gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
                if (ly->wqkv_gate.w) {
                    ptlf_p16_gemm_bwd_x(dx_tmp, d_z, ly->wqkv_gate.w, n_tokens, val_dim, E);
                    ptlf_train_p16_add_vec(dx_an, dx_an, dx_tmp, n_tokens * E);
                    ptlf_p16_gemm_bwd_w(gbuf, d_z, ac->x_an, n_tokens, val_dim, E);
                    ptlf_train_param_step(&ly->wqkv_gate, gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
                }
            }
            if (ly->ssm_ba.w) {
                ptlf_p16_gemm_bwd_x(dx_tmp, d_ba, ly->ssm_ba.w, n_tokens, (size_t)(2 * n_vh), E);
                ptlf_train_p16_add_vec(dx_an, dx_an, dx_tmp, n_tokens * E);
                ptlf_p16_gemm_bwd_w(gbuf, d_ba, ac->x_an, n_tokens, (size_t)(2 * n_vh), E);
                ptlf_train_param_step(&ly->ssm_ba, gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
            } else {
                uint16_t * d_b = (uint16_t *)malloc(n_tokens * (size_t)n_vh * sizeof(uint16_t));
                uint16_t * d_a = (uint16_t *)malloc(n_tokens * (size_t)n_vh * sizeof(uint16_t));
                for (size_t t = 0; t < n_tokens; ++t) {
                    memcpy(d_b + t * (size_t)n_vh, d_ba + t * (size_t)(2 * n_vh), (size_t)n_vh * sizeof(uint16_t));
                    memcpy(d_a + t * (size_t)n_vh, d_ba + t * (size_t)(2 * n_vh) + (size_t)n_vh, (size_t)n_vh * sizeof(uint16_t));
                }
                if (ly->ssm_beta.w) {
                    ptlf_p16_gemm_bwd_x(dx_tmp, d_b, ly->ssm_beta.w, n_tokens, (size_t)n_vh, E);
                    ptlf_train_p16_add_vec(dx_an, dx_an, dx_tmp, n_tokens * E);
                    ptlf_p16_gemm_bwd_w(gbuf, d_b, ac->x_an, n_tokens, (size_t)n_vh, E);
                    ptlf_train_param_step(&ly->ssm_beta, gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
                }
                if (ly->ssm_alpha.w) {
                    ptlf_p16_gemm_bwd_x(dx_tmp, d_a, ly->ssm_alpha.w, n_tokens, (size_t)n_vh, E);
                    ptlf_train_p16_add_vec(dx_an, dx_an, dx_tmp, n_tokens * E);
                    ptlf_p16_gemm_bwd_w(gbuf, d_a, ac->x_an, n_tokens, (size_t)n_vh, E);
                    ptlf_train_param_step(&ly->ssm_alpha, gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
                }
                free(d_b);
                free(d_a);
            }
            ptlf_p16_rmsnorm_bwd(dx_in, gbuf, dx_an, ac->x_in, ly->attn_norm.w, ac->irms_a, n_tokens, E);
            ptlf_train_param_step(&ly->attn_norm, gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, 0);
            ptlf_train_p16_add_vec(dx, dx, dx_in, n_tokens * E);
            free(d_dn_ctx); free(d_conv_qkv); free(d_z); free(d_ba);
            free(d_ssm_norm); free(d_ssm_a); free(d_ssm_dt); free(d_qkv_in);
            free(dx_an); free(dx_tmp); free(dx_in);
            free(ac->dn_qkv_in); free(ac->dn_z); free(ac->dn_ba);
            free(ac->dn_conv_pre); free(ac->dn_conv_qkv); free(ac->dn_S_hist);
            free(ac->dn_y); free(ac->dn_y_irms); free(ac->dn_ctx);
            free(ac->x_an); free(ac->irms_a); free(ac->x_in);
        } else {
            uint16_t * d_ctx = (uint16_t *)malloc(n_tokens * Q * sizeof(uint16_t));
            uint16_t * d_qr  = (uint16_t *)malloc(n_tokens * Q * sizeof(uint16_t));
            uint16_t * d_kr  = (uint16_t *)malloc(n_tokens * KV * sizeof(uint16_t));
            uint16_t * d_v   = (uint16_t *)malloc(n_tokens * KV * sizeof(uint16_t));
            uint16_t * d_q   = (uint16_t *)malloc(n_tokens * Q * sizeof(uint16_t));
            uint16_t * d_k   = (uint16_t *)malloc(n_tokens * KV * sizeof(uint16_t));
            ptlf_p16_gemm_bwd_x(d_ctx, dx, ly->wo.w, n_tokens, E, Q);
            if (ly->wo.rotated) {
                ptlf_had32_inv_mat_inplace(d_ctx, n_tokens, Q);
            }
            ptlf_p16_gemm_bwd_w(gbuf, dx, ac->attn_ctx, n_tokens, E, Q);
            ptlf_train_param_step(&ly->wo, gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
            const size_t p_stride_b = (tm->attn_window > 0 && tm->attn_window < n_tokens) ? tm->attn_window : n_tokens;
            ptlf_p16_causal_attn_bwd_sw(
                d_qr, d_kr, d_v, d_ctx, ac->q_rope, ac->k_rope, ac->v,
                tm->use_radix_kv ? ly->radix_k : NULL,
                tm->use_radix_kv ? ly->radix_v : NULL,
                tm->use_radix_kv ? ly->radix_len : 0,
                ac->probs, p_stride_b, tm->attn_window,
                tm->n_head, tm->n_head_kv, tm->head_dim, tm->attn_scale, n_tokens);
            if (tm->use_radix_kv && tm->attn_window > 0) {
                const size_t carry = (size_t)ptlf_ext_ptlf_train_radix_carry_len((int32_t)n_tokens, (int32_t)tm->attn_window);
                if (carry > 0) {
                    if (carry > ly->radix_cap) {
                        free(ly->radix_k);
                        free(ly->radix_v);
                        ly->radix_k = (uint16_t *)malloc(carry * KV * sizeof(uint16_t));
                        ly->radix_v = (uint16_t *)malloc(carry * KV * sizeof(uint16_t));
                        ly->radix_cap = (ly->radix_k && ly->radix_v) ? carry : 0;
                    }
                    if (ly->radix_cap >= carry) {
                        memcpy(ly->radix_k, ac->k_rope + (n_tokens - carry) * KV, carry * KV * sizeof(uint16_t));
                        memcpy(ly->radix_v, ac->v      + (n_tokens - carry) * KV, carry * KV * sizeof(uint16_t));
                        ly->radix_len = carry;
                    }
                }
            }
            ptlf_p16_rope_bwd_ex(d_q, d_qr, pos, tm->head_dim, tm->n_head, tm->freq_base_p16, tm->rope_type, n_tokens, tm->rope_step, tm->sin_qtr);
            ptlf_p16_rope_bwd_ex(d_k, d_kr, pos, tm->head_dim, tm->n_head_kv, tm->freq_base_p16, tm->rope_type, n_tokens, tm->rope_step, tm->sin_qtr);
            if (ly->attn_q_norm.w) {
                uint16_t * d_q_pre = (uint16_t *)malloc(n_tokens * Q * sizeof(uint16_t));
                ptlf_p16_rmsnorm_head_bwd(d_q_pre, gbuf, d_q, ac->q_pre_norm, ly->attn_q_norm.w, ac->irms_q, n_tokens, (size_t)tm->n_head, (size_t)tm->head_dim);
                ptlf_train_param_step(&ly->attn_q_norm, gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, 0);
                memcpy(d_q, d_q_pre, n_tokens * Q * sizeof(uint16_t));
                free(d_q_pre); free(ac->q_pre_norm); free(ac->irms_q);
            }
            if (ly->attn_k_norm.w) {
                uint16_t * d_k_pre = (uint16_t *)malloc(n_tokens * KV * sizeof(uint16_t));
                ptlf_p16_rmsnorm_head_bwd(d_k_pre, gbuf, d_k, ac->k_pre_norm, ly->attn_k_norm.w, ac->irms_k, n_tokens, (size_t)tm->n_head_kv, (size_t)tm->head_dim);
                ptlf_train_param_step(&ly->attn_k_norm, gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, 0);
                memcpy(d_k, d_k_pre, n_tokens * KV * sizeof(uint16_t));
                free(d_k_pre); free(ac->k_pre_norm); free(ac->irms_k);
            }
            if (ly->bq.w) {
                ptlf_p16_bias_bwd(gbuf, d_q, n_tokens, Q);
                ptlf_train_param_step(&ly->bq, gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, 0);
            }
            if (ly->bk.w) {
                ptlf_p16_bias_bwd(gbuf, d_k, n_tokens, KV);
                ptlf_train_param_step(&ly->bk, gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, 0);
            }
            if (ly->bv.w) {
                ptlf_p16_bias_bwd(gbuf, d_v, n_tokens, KV);
                ptlf_train_param_step(&ly->bv, gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, 0);
            }
            uint16_t * dx_an  = (uint16_t *)malloc(n_tokens * E * sizeof(uint16_t));
            uint16_t * dx_tmp = (uint16_t *)malloc(n_tokens * E * sizeof(uint16_t));
            uint16_t * dx_in  = (uint16_t *)malloc(n_tokens * E * sizeof(uint16_t));
            ptlf_p16_gemm_bwd_x(dx_an, d_q, ly->wq.w, n_tokens, Q, E);
            ptlf_p16_gemm_bwd_x(dx_tmp, d_k, ly->wk.w, n_tokens, KV, E);
            ptlf_train_p16_add_vec(dx_an, dx_an, dx_tmp, n_tokens * E);
            ptlf_p16_gemm_bwd_x(dx_tmp, d_v, ly->wv.w, n_tokens, KV, E);
            ptlf_train_p16_add_vec(dx_an, dx_an, dx_tmp, n_tokens * E);
            if (ly->wq.rotated) {
                ptlf_had32_inv_mat_inplace(dx_an, n_tokens, E);
            }
            ptlf_p16_gemm_bwd_w(gbuf, d_q, ac->x_an, n_tokens, Q, E);
            ptlf_train_param_step(&ly->wq, gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
            ptlf_p16_gemm_bwd_w(gbuf, d_k, ac->x_an, n_tokens, KV, E);
            ptlf_train_param_step(&ly->wk, gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
            ptlf_p16_gemm_bwd_w(gbuf, d_v, ac->x_an, n_tokens, KV, E);
            ptlf_train_param_step(&ly->wv, gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
            ptlf_p16_rmsnorm_bwd(dx_in, gbuf, dx_an, ac->x_in, ly->attn_norm.w, ac->irms_a, n_tokens, E);
            ptlf_train_param_step(&ly->attn_norm, gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, 0);
            ptlf_train_p16_add_vec(dx, dx, dx_in, n_tokens * E);
            free(d_ctx); free(d_qr); free(d_kr); free(d_v); free(d_q); free(d_k);
            free(dx_an); free(dx_tmp); free(dx_in);
            free(ac->q_rope); free(ac->k_rope); free(ac->v); free(ac->probs); free(ac->attn_ctx);
            free(ac->x_an); free(ac->irms_a); free(ac->x_in);
        }
    }

    if (tm->tok_embd.rotated) {
        ptlf_had32_fwd_mat_inplace(dx, n_tokens, E);
    }
    if (g_tied) {
        memcpy(gbuf, g_tied, tm->tok_embd.n * sizeof(uint16_t));
        free(g_tied);
    } else {
        memset(gbuf, 0, tm->tok_embd.n * sizeof(uint16_t));
    }
    for (size_t t = 0; t < n_tokens; ++t) {
        int32_t tok = tokens[t];
        if (tok >= 0 && (size_t)tok < V) {
            ptlf_p16_add_vec(gbuf + (size_t)tok * E, gbuf + (size_t)tok * E, dx + t * E, E);
        }
    }
    ptlf_train_param_step(&tm->tok_embd, gbuf, tm->use_adamw, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd);
    free(dx);
    free(acts);
    free(pos);
    return loss;
}

#endif /* PTLF_TRAIN_H */
