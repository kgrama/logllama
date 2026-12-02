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
    out->row_scales = (uint16_t *) calloc(n_rows ? n_rows : 1, sizeof(uint16_t));
    out->blocks     = (ptlf_m32_block_t *) calloc((n_rows && nb) ? n_rows * nb : 1, sizeof(ptlf_m32_block_t));
    out->corr_rots  = (uint16_t *) calloc(n_rows ? n_rows * 32 : 32, sizeof(uint16_t));
    out->sum_rots   = (uint16_t *) calloc(n_rows ? n_rows * 32 : 32, sizeof(uint16_t));

#ifdef _OPENMP
#pragma omp parallel if(n_rows >= 32)
    {
#endif
    uint16_t * r1 = (uint16_t *) calloc(n_cols ? n_cols : 1, sizeof(uint16_t));
    uint16_t * r2 = (uint16_t *) calloc(n_cols ? n_cols : 1, sizeof(uint16_t));
    uint16_t * res_all = (uint16_t *) calloc(nb ? nb * 32 : 32, sizeof(uint16_t));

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

        ptlf_m32_block_t * row_blks = out->blocks + r * nb;
        uint16_t * sum_dst = out->sum_rots + r * 32;
        for (size_t b = 0; b < nb; ++b) {
            size_t off = b * 32;
            size_t len = (n_cols - off) < 32 ? (n_cols - off) : 32;
            uint16_t rot[32];
            memcpy(rot, r2 + off, len * sizeof(uint16_t));
            p16_block_rot(rot, len);
            row_blks[b].len = (uint8_t) len;
            row_blks[b].scale = p16_max_r_vec(rot, len);
            for (size_t i = 0; i < len; ++i) {
                row_blks[b].qs[i] = m32_quant_elem(B, row_blks[b].scale, rot[i]);
                uint16_t rhat = m32_dequant_elem(B, row_blks[b].scale, row_blks[b].qs[i]);
                res_all[b * 32 + i] = p16_sub(rot[i], rhat);
                if (len == 32) sum_dst[i] = p16_add(sum_dst[i], rhat);
            }
        }

        uint16_t mean_res[32];
        for (size_t i = 0; i < corr_len; ++i) {
            uint16_t s = 0; int32_t cnt = 0;
            for (size_t b = 0; b < nb; ++b) {
                if (i < row_blks[b].len) { s = p16_add(s, res_all[b * 32 + i]); cnt++; }
            }
            mean_res[i] = cnt > 0 ? p16_div(s, p16_of_pos_int(cnt)) : 0;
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
