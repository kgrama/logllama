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
    const size_t corr_len = n_cols < 32 ? n_cols : 32;

    out->bpw = B;
    out->n_rows = n_rows;
    out->n_cols = n_cols;
    out->n_blocks_per_row = nb;
    uint16_t max_d = p16_max_r_vec(data, n_rows * n_cols);
    uint16_t max_g = gamma ? p16_max_r_vec(gamma, n_cols) : PTLF_ONE16;
    out->s_T = p16_add(p16_mul(max_d, max_g), PTLF_ONE16);
    const int is_u4 = (B <= 3);
    out->row_scales = (uint16_t *) calloc(n_rows ? n_rows : 1, sizeof(uint16_t));
    out->blocks     = is_u4 ? NULL : (ptlf_m32_block_t *)  calloc((n_rows && nb) ? n_rows * nb : 1, sizeof(ptlf_m32_block_t));
    out->blocks4    = is_u4 ?        (ptlf_m32_block4_t *) calloc((n_rows && nb) ? n_rows * nb : 1, sizeof(ptlf_m32_block4_t)) : NULL;
    out->corr_rots  = (uint16_t *) calloc(n_rows ? n_rows * 32 : 32, sizeof(uint16_t));
    out->sum_rots   = (uint16_t *) calloc(n_rows ? n_rows * 32 : 32, sizeof(uint16_t));

#ifdef _OPENMP
#pragma omp parallel if(n_rows >= 32)
    {
#endif
    uint16_t * r1 = (uint16_t *) calloc(n_cols ? n_cols : 1, sizeof(uint16_t));
    uint16_t * r2 = (uint16_t *) calloc(n_cols ? n_cols : 1, sizeof(uint16_t));
    uint16_t * res_all = (uint16_t *) calloc(nb ? nb * 32 : 32, sizeof(uint16_t));
    uint16_t * rhat_all = (uint16_t *) calloc(nb ? nb * 32 : 32, sizeof(uint16_t));
    uint16_t * col_tmp = (uint16_t *) calloc(nb ? nb : 1, sizeof(uint16_t));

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

        ptlf_m32_block_t *  row_blks  = is_u4 ? NULL : (out->blocks  + r * nb);
        ptlf_m32_block4_t * row_blks4 = is_u4 ? (out->blocks4 + r * nb) : NULL;
        uint16_t * sum_dst = out->sum_rots + r * 32;
        for (size_t b = 0; b < nb; ++b) {
            size_t off = b * 32;
            size_t len = (n_cols - off) < 32 ? (n_cols - off) : 32;
            uint16_t rot[32];
            p16_pad_rot32(rot, r2 + off, len);
            uint16_t sc = p16_max_r_vec(rot, 32);
            if (is_u4) {
                row_blks4[b].len = 32;
                row_blks4[b].scale = sc;
                for (size_t i = 0; i < 32; ++i) {
                    ptlf_m32_elem_t q = m32_quant_elem(B, sc, rot[i]);
                    m32_set_u4(row_blks4[b].qs, i, q);
                    uint16_t rhat = m32_dequant_elem(B, sc, q);
                    rhat_all[b * 32 + i] = rhat;
                    res_all[b * 32 + i] = p16_sub(rot[i], rhat);
                }
            } else {
                row_blks[b].len = 32;
                row_blks[b].scale = sc;
                for (size_t i = 0; i < 32; ++i) {
                    ptlf_m32_elem_t q = m32_quant_elem(B, sc, rot[i]);
                    row_blks[b].qs[i] = m32_pack_u8(q);
                    uint16_t rhat = m32_dequant_elem(B, sc, q);
                    rhat_all[b * 32 + i] = rhat;
                    res_all[b * 32 + i] = p16_sub(rot[i], rhat);
                }
            }
        }

        uint16_t mean_res[32];
        uint16_t nb_p16 = nb > 0 ? p16_of_pos_int((int32_t) nb) : PTLF_ONE16;
        for (size_t i = 0; i < 32; ++i) {
            for (size_t b = 0; b < nb; ++b) col_tmp[b] = rhat_all[b * 32 + i];
            sum_dst[i] = p16_sum_n(col_tmp, nb);
            if (i < corr_len) {
                for (size_t b = 0; b < nb; ++b) col_tmp[b] = res_all[b * 32 + i];
                mean_res[i] = nb > 0 ? p16_div(p16_sum_n(col_tmp, nb), nb_p16) : 0;
            }
        }
        uint16_t cs = p16_max_r_vec(mean_res, corr_len);
        uint16_t * corr_dst = out->corr_rots + r * 32;
        for (size_t i = 0; i < corr_len; ++i) {
            ptlf_m32_elem_t q = m32_quant_elem(PTLF_CORR_BPW, cs, mean_res[i]);
            corr_dst[i] = m32_dequant_elem(PTLF_CORR_BPW, cs, q);
        }
    }

    free(r1);
    free(r2);
    free(res_all);
    free(rhat_all);
    free(col_tmp);
#ifdef _OPENMP
    }
#endif
}

static inline void ptlf_pack_tensor_from_ptlf16(
        int B_user, int rank, const char * name,
        const uint16_t * data, size_t n_rows, size_t n_cols,
        ptlf_quant_tensor_t * out) {
    ptlf_pack_tensor_from_ptlf16_gamma(B_user, rank, name, data, NULL, n_rows, n_cols, out);
}
