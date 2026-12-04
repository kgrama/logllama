// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF.
// Custom PTLF16-on-disk -> m7 (important tensors) / mB (2D linear weights) loader.
#pragma once

#include "ptlf_graph.h"

#include <string.h>

static inline ptlf_role_t ptlf_classify_tensor_role(const char * name, int n_dims) {
    if (n_dims != 2) {
        return (n_dims == 1) ? PTLF_ROLE_NORM_1D : PTLF_ROLE_TENSOR_3D;
    }
    if (name == NULL) {
        return PTLF_ROLE_LINEAR_2D;
    }
    if (strstr(name, "norm") != NULL || strstr(name, "bias") != NULL) {
        return PTLF_ROLE_NORM_1D;
    }
    if (strstr(name, "altup") != NULL) {
        return PTLF_ROLE_ALTUP;
    }
    if (strstr(name, "moe") != NULL || strstr(name, "exp") != NULL || strstr(name, "ffn_gate_inp") != NULL) {
        return PTLF_ROLE_MOE;
    }
    if (strstr(name, "token_embd") != NULL || strstr(name, "embd") != NULL) {
        return PTLF_ROLE_EMBED;
    }
    if (strstr(name, "output") != NULL || strstr(name, "lm_head") != NULL) {
        return PTLF_ROLE_LMHEAD;
    }
    if (strstr(name, "lora") != NULL) {
        return PTLF_ROLE_LORA;
    }
    return PTLF_ROLE_LINEAR_2D;
}

// Pack a canonical on-disk PTLF16 tensor into rotated m32 format in memory,
// optionally folding a 1D norm gamma[c] into each row upfront:
// - important tensors (1D, 3D, AltUp, MoE, Embed, LMHead, LoRA) -> m7 (B=7)
// - standard 2D linear weights -> user-selected B in [2..7].
static inline void ptlf_pack_tensor_from_ptlf16_gamma(
        int B_user, int rank, const char * name,
        const uint16_t * data, const uint16_t * gamma,
        size_t n_rows, size_t n_cols,
        ptlf_quant_tensor_t * out) {
    const ptlf_role_t role = ptlf_classify_tensor_role(name, rank);
    const int B = ptlf_select_bpw(B_user, rank, role);
    const size_t nb = (n_cols + 31) / 32;
    int k_pow2 = 0;
    const size_t nb_pow2 = ptlf_nb_pow2(nb, &k_pow2);

    out->bpw = B;
    out->n_rows = n_rows;
    out->n_cols = n_cols;
    out->n_blocks_per_row = nb;
    out->nb_pow2 = nb_pow2;
    (void) ptlf_m32_level_i8_table(B);
    (void) ptlf_m32_level_i8_table(7);

#if defined(PTLF_HAVE_CUDA)
    if (B >= 4 && n_rows > 0 && nb > 0 && ptlf_cuda_enabled()) {
        int8_t   * key_i8 = (int8_t *) calloc(1, 1);
        uint16_t * key_sc = (uint16_t *) calloc(1, sizeof(uint16_t));
        uint16_t s_T_gpu = PTLF_ONE16;
        if (key_i8 && key_sc &&
            ptlf_cuda_pack_weights_gpu(key_i8, data, gamma, ptlf_m32_level_i8_table(B), n_rows, n_cols, B, &s_T_gpu)) {
            out->s_T         = s_T_gpu;
            out->row_scales  = NULL;
            out->blocks      = NULL;
            out->blocks4     = NULL;
            out->qs_i8       = key_i8;
            out->scales      = key_sc;
            out->qsums       = NULL;
            out->wblks       = NULL;
            out->wblks4      = NULL;
            out->corr_k      = 0;
            out->corr_modes  = NULL;
            out->corr_i8     = NULL;
            out->corr_scales = NULL;
            out->corr_qsums  = NULL;
            out->corr_rots   = NULL;
            out->sum_rots    = NULL;
            out->amx_b       = NULL;
            return;
        }
        free(key_i8);
        free(key_sc);
    }
#endif

    uint16_t max_d = p16_max_r_vec(data, n_rows * n_cols);
    uint16_t max_g = gamma ? p16_max_r_vec(gamma, n_cols) : PTLF_ONE16;
    out->s_T = p16_add(p16_mul(max_d, max_g), PTLF_ONE16);
    // Residual Hadamard correlation modes are only needed for low-bit widths (B <= 3).
    const int corr_k = (B <= 3) ? 4 : 0;
    const size_t total_blks = (n_rows && nb) ? (n_rows * nb) : 1;
    int need_soa = 0;
#if defined(PTLF_HAVE_CUDA)
    if (ptlf_cuda_enabled()) need_soa = 1;
#endif
#if defined(__AMX_TILE__) && defined(__AMX_INT8__) && defined(__linux__)
    need_soa = 1;
#endif
    const int pack_u4 = (B <= 3 && !need_soa);
    out->row_scales  = (uint16_t *) calloc(n_rows ? n_rows : 1, sizeof(uint16_t));
    out->blocks      = NULL;
    out->blocks4     = NULL;
    out->qs_i8       = need_soa ? (int8_t *)   calloc(total_blks * 32, sizeof(int8_t))   : NULL;
    out->scales      = need_soa ? (uint16_t *) calloc(total_blks,      sizeof(uint16_t)) : NULL;
    out->qsums       = need_soa ? (int16_t *)  calloc(total_blks,      sizeof(int16_t))  : NULL;
    out->wblks       = pack_u4  ? NULL : (ptlf_wblk_i8_t *) calloc(total_blks, sizeof(ptlf_wblk_i8_t));
    out->wblks4      = pack_u4  ? (ptlf_wblk_u4_t *) calloc(total_blks, sizeof(ptlf_wblk_u4_t)) : NULL;
    out->corr_k      = corr_k;
    out->corr_modes  = (corr_k > 0 && n_rows && nb) ? (uint16_t *) calloc(n_rows * (size_t) corr_k, sizeof(uint16_t)) : NULL;
    out->corr_i8     = (corr_k > 0 && n_rows && nb) ? (int8_t *)   calloc(n_rows * (size_t) corr_k * 32, sizeof(int8_t)) : NULL;
    out->corr_scales = (corr_k > 0 && n_rows && nb) ? (uint16_t *) calloc(n_rows * (size_t) corr_k, sizeof(uint16_t)) : NULL;
    out->corr_qsums  = (corr_k > 0 && n_rows && nb) ? (int16_t *)  calloc(n_rows * (size_t) corr_k, sizeof(int16_t)) : NULL;
    out->corr_rots   = NULL;
    out->sum_rots    = NULL;
    out->amx_b       = NULL;
    const uint16_t inv_sq = (nb_pow2 > 1) ? p16_rsqrt(p16_of_pos_int((int32_t) nb_pow2)) : PTLF_ONE16;

#ifdef _OPENMP
#pragma omp parallel if(n_rows >= 32)
    {
#endif
    uint16_t * r1      = (uint16_t *) calloc(n_cols ? n_cols : 1, sizeof(uint16_t));
    uint16_t * r2      = (uint16_t *) calloc(n_cols ? n_cols : 1, sizeof(uint16_t));
    uint16_t * res_all = (corr_k > 0) ? (uint16_t *) calloc((nb ? nb : 1) * 32, sizeof(uint16_t)) : NULL;
    uint16_t * h_res   = (corr_k > 0) ? (uint16_t *) calloc(nb_pow2 * 32, sizeof(uint16_t)) : NULL;
    uint16_t * col_tmp = (corr_k > 0) ? (uint16_t *) calloc(nb_pow2, sizeof(uint16_t)) : NULL;
    uint16_t * mode_e  = (corr_k > 0) ? (uint16_t *) calloc(nb_pow2, sizeof(uint16_t)) : NULL;

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (size_t r = 0; r < n_rows; ++r) {
        const uint16_t * row_in = data + r * n_cols;
        if (gamma) {
            for (size_t c = 0; c < n_cols; ++c) r1[c] = p16_div(p16_mul(row_in[c], gamma[c]), out->s_T);
        } else {
            for (size_t c = 0; c < n_cols; ++c) r1[c] = p16_div(row_in[c], out->s_T);
        }
        uint16_t s_r = p16_add(p16_max_r_vec(r1, n_cols), PTLF_ONE16);
        out->row_scales[r] = s_r;
        for (size_t c = 0; c < n_cols; ++c) r2[c] = p16_div(r1[c], s_r);

        int8_t   * row_i8     = out->qs_i8  ? (out->qs_i8  + r * nb * 32) : NULL;
        uint16_t * row_scales = out->scales ? (out->scales + r * nb)      : NULL;
        int16_t  * row_qsums  = out->qsums  ? (out->qsums  + r * nb)      : NULL;
        ptlf_wblk_i8_t * row_wblks  = out->wblks  ? (out->wblks  + r * nb) : NULL;
        ptlf_wblk_u4_t * row_wblks4 = out->wblks4 ? (out->wblks4 + r * nb) : NULL;
        for (size_t b = 0; b < nb; ++b) {
            size_t off = b * 32;
            size_t len = (n_cols - off) < 32 ? (n_cols - off) : 32;
            uint16_t rot[32];
            p16_pad_rot32(rot, r2 + off, len);
            uint16_t sc = p16_max_r_vec(rot, 32);
            if (row_scales) row_scales[b] = sc;
            if (row_wblks)  row_wblks[b].scale = sc;
            if (row_wblks4) row_wblks4[b].scale = sc;
            int32_t qsum = 0;
            uint16_t * res_b = res_all ? (res_all + b * 32) : NULL;
            int8_t * dst_i8 = row_i8 ? (row_i8 + b * 32) : NULL;
            int8_t * dst_wb = row_wblks ? row_wblks[b].qs : NULL;
            uint8_t * dst_u4 = row_wblks4 ? row_wblks4[b].qs : NULL;
            for (size_t i = 0; i < 32; ++i) {
                ptlf_m32_elem_t q = m32_quant_elem(B, sc, rot[i]);
                int8_t v8 = ptlf_m32_elem_to_i8(B, q);
                if (dst_i8) dst_i8[i] = v8;
                if (dst_wb) dst_wb[i] = v8;
                if (dst_u4) m32_set_u4(dst_u4, i, q);
                qsum += (int32_t) v8;
                if (res_b) {
                    res_b[i] = p16_sub(rot[i], m32_dequant_elem(B, sc, q));
                }
            }
            if (row_qsums)  row_qsums[b] = (int16_t) qsum;
            if (row_wblks)  row_wblks[b].qsum = (int16_t) qsum;
            if (row_wblks4) row_wblks4[b].qsum = (int16_t) qsum;
        }

        if (out->corr_i8 && nb > 0) {
            for (size_t i = 0; i < 32; ++i) {
                for (size_t b = 0; b < nb; ++b) col_tmp[b] = res_all[b * 32 + i];
                for (size_t b = nb; b < nb_pow2; ++b) col_tmp[b] = 0;
                if (k_pow2 > 0) {
                    p16_fwht(k_pow2, col_tmp);
                    for (size_t m = 0; m < nb_pow2; ++m) col_tmp[m] = p16_mul(col_tmp[m], inv_sq);
                }
                for (size_t m = 0; m < nb_pow2; ++m) h_res[m * 32 + i] = col_tmp[m];
            }
            for (size_t m = 0; m < nb_pow2; ++m) {
                const uint16_t * hm = h_res + m * 32;
                uint16_t sq[32];
                for (size_t i = 0; i < 32; ++i) sq[i] = p16_mul(hm[i], hm[i]);
                mode_e[m] = p16_sum32(sq);
            }
            const int n_pick = ((size_t) corr_k < nb_pow2) ? corr_k : (int) nb_pow2;
            for (int cj = 0; cj < n_pick; ++cj) {
                size_t best_m = 0;
                uint16_t best_e = 0;
                for (size_t m = 0; m < nb_pow2; ++m) {
                    if (p16_code_r(mode_e[m]) > p16_code_r(best_e)) {
                        best_e = mode_e[m];
                        best_m = m;
                    }
                }
                mode_e[best_m] = 0;
                const size_t slot = r * (size_t) corr_k + (size_t) cj;
                out->corr_modes[slot] = (uint16_t) best_m;
                const uint16_t * hm = h_res + best_m * 32;
                uint16_t csc = p16_max_r_vec(hm, 32);
                out->corr_scales[slot] = csc;
                int8_t * ci8 = out->corr_i8 + slot * 32;
                int32_t cqsum = 0;
                for (size_t i = 0; i < 32; ++i) {
                    ptlf_m32_elem_t q = m32_quant_elem(7, csc, hm[i]);
                    int8_t v8 = ptlf_m32_elem_to_i8(7, q);
                    ci8[i] = v8;
                    cqsum += (int32_t) v8;
                }
                out->corr_qsums[slot] = (int16_t) cqsum;
            }
        }
    }

    free(mode_e);
    free(col_tmp);
    free(h_res);
    free(res_all);
    free(r1);
    free(r2);
#ifdef _OPENMP
    }
#endif

#if defined(__AMX_TILE__) && defined(__AMX_INT8__) && defined(__linux__)
    if (n_rows >= 16 && nb > 0 && out->qs_i8) {
        const size_t n_panels = n_rows / 16;
        out->amx_b = (int8_t *) calloc(n_panels * nb * 512, sizeof(int8_t));
        const size_t row_stride = nb * 32;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(n_panels >= 4)
#endif
        for (size_t p = 0; p < n_panels; ++p) {
            const int8_t * base_w = out->qs_i8 + p * 16 * row_stride;
            for (size_t b = 0; b < nb; ++b) {
                ptlf_amx_pack_b16_k32(out->amx_b + (p * nb + b) * 512, base_w + b * 32, row_stride);
            }
        }
    }
#endif
}

static inline void ptlf_pack_tensor_from_ptlf16(
        int B_user, int rank, const char * name,
        const uint16_t * data, size_t n_rows, size_t n_cols,
        ptlf_quant_tensor_t * out) {
    ptlf_pack_tensor_from_ptlf16_gamma(B_user, rank, name, data, NULL, n_rows, n_cols, out);
    out->left_rot = 0;
}

// Left-rotate output rows by block-diagonal H32 once at load time: H(Wx) = (HW)x (ptlf_hadamard.v: rot_lincomb).
static inline void ptlf_pack_tensor_from_ptlf16_left_rot(
        int B_user, int rank, const char * name,
        const uint16_t * data, size_t n_rows, size_t n_cols,
        ptlf_quant_tensor_t * out) {
    if (n_rows == 0 || n_cols == 0 || (n_rows % 32) != 0) {
        ptlf_pack_tensor_from_ptlf16(B_user, rank, name, data, n_rows, n_cols, out);
        return;
    }
    uint16_t * rot_w = (uint16_t *) malloc(n_rows * n_cols * sizeof(uint16_t));
    if (!rot_w) {
        ptlf_pack_tensor_from_ptlf16(B_user, rank, name, data, n_rows, n_cols, out);
        return;
    }
    const size_t n_rblk = n_rows / 32;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(n_rblk >= 4)
#endif
    for (size_t rb = 0; rb < n_rblk; ++rb) {
        uint16_t col[32], rcol[32];
        const size_t rbase = rb * 32;
        for (size_t c = 0; c < n_cols; ++c) {
            for (size_t i = 0; i < 32; ++i) {
                col[i] = data[(rbase + i) * n_cols + c];
            }
            p16_pad_rot32(rcol, col, 32);
            for (size_t i = 0; i < 32; ++i) {
                rot_w[(rbase + i) * n_cols + c] = rcol[i];
            }
        }
    }
    ptlf_pack_tensor_from_ptlf16_gamma(B_user, rank, name, rot_w, NULL, n_rows, n_cols, out);
    out->left_rot = 1;
    free(rot_w);
}
