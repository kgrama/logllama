/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. */
/* =====================================================================
 * ptlf_oracle.h -- 32-lane ternary-peel sign oracle in PTLF16 format.
 *
 * Targets PTLF_ROLE_LMHEAD (output vocab head) and PTLF_ROLE_MOE
 * (MoE router/gate projections). Backed by Rocq-proved primitives in
 * docs/ptlf-spec/ptlf_oracle.v via ptlf_extracted.h.
 * Pure 32-bit integer C99/C++17 (zero float/double/64-bit types).
 * ===================================================================== */
#ifndef PTLF_ORACLE_H
#define PTLF_ORACLE_H

#include "ptlf_extracted_simd.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PTLF_ORACLE_LANE_W     32u
#define PTLF_ORACLE_THRESH_R   256
#define PTLF_ORACLE_ROLE_ALTUP 2
#define PTLF_ORACLE_ROLE_MOE   3
#define PTLF_ORACLE_ROLE_HEAD  5

/* 12-byte 32-lane ternary-peel oracle block (3 bpw) */
typedef struct {
    uint32_t sign;
    uint32_t keep;
    int16_t  scale_r;
    uint8_t  c255;
    uint8_t  pad;
} ptlf_oracle_blk_t;

typedef struct {
    ptlf_oracle_blk_t * blks;
    int16_t *           row_scale_q12; /* optional per-row relative scale (Q12) from row_r_bias */
    size_t              n_rows;
    size_t              n_cols;
    size_t              nb;       /* (n_cols + 31) / 32 */
    int32_t             role_id;
} ptlf_oracle_tensor_t;

typedef struct {
    int32_t   refresh_period;
    int32_t   step_idx;
    size_t    k_budget;
    size_t    k_valid;
    int32_t   floor_score;
    uint32_t * cand_idx;
} ptlf_oracle_cache_t;

#define PTLF_ORACLE_DEFAULT_REFRESH  1
#define PTLF_ORACLE_DEFAULT_KFRAC_Q8 16

static inline int32_t ptlf_oracle_resolve_refresh(int32_t default_refresh, int * out_overridden) {
    if (out_overridden) *out_overridden = 0;
    const char * env = getenv("PTLF_ORACLE_REFRESH");
    if (!env || !env[0]) {
        return default_refresh > 0 ? default_refresh : 0;
    }
    int v = atoi(env);
    int32_t res = v > 0 ? (int32_t) v : 0;
    if (out_overridden && res != default_refresh) {
        *out_overridden = 1;
    }
    return res;
}

static inline int32_t ptlf_oracle_env_refresh(void) {
    return ptlf_oracle_resolve_refresh(0, NULL);
}

static inline int32_t ptlf_oracle_resolve_kfrac_q8(int32_t default_kfrac, int * out_overridden) {
    if (out_overridden) *out_overridden = 0;
    const char * env = getenv("PTLF_ORACLE_KFRAC_Q8");
    if (!env || !env[0]) {
        return default_kfrac;
    }
    int v = atoi(env);
    if (v < 1) v = 1;
    if (v > 256) v = 256;
    if (out_overridden && (int32_t) v != default_kfrac) {
        *out_overridden = 1;
    }
    return (int32_t) v;
}

static inline int32_t ptlf_oracle_env_kfrac_q8(void) {
    return ptlf_oracle_resolve_kfrac_q8(PTLF_ORACLE_DEFAULT_KFRAC_Q8, NULL);
}

/* Implemented in direct ELF64 machine code (docs/ptlf-spec/mc/mc_oracle.ml) */
bool ptlf_oracle_is_enabled_role(int32_t role_id);
void ptlf_oracle_tensor_free(ptlf_oracle_tensor_t * ot);
void ptlf_oracle_cache_init_kfrac(ptlf_oracle_cache_t * c, size_t n_rows, int32_t refresh_period, int32_t kfrac_q8);
void ptlf_oracle_cache_free(ptlf_oracle_cache_t * c);
bool ptlf_oracle_pack_p16(const uint16_t * p16_data, size_t n_rows, size_t n_cols,
                          int32_t role_id, ptlf_oracle_tensor_t * out);
void ptlf_oracle_quant_act_p16_to_i8(const uint16_t * act_p16, size_t n_cols, int8_t * out_i8);
void ptlf_oracle_heap_sift_up(int32_t * vals, uint32_t * idxs, size_t idx);
void ptlf_oracle_heap_sift_down(int32_t * vals, uint32_t * idxs, size_t k);
int32_t ptlf_oracle_phase_a_row(const ptlf_oracle_blk_t * row_blks, size_t nb,
                                const int8_t * act_i8, size_t n_cols);
size_t ptlf_oracle_surface_topk(const ptlf_oracle_tensor_t * ot,
                                const int8_t * act_i8,
                                ptlf_oracle_cache_t * cache,
                                int32_t * out_scores);

static inline void ptlf_oracle_cache_init(ptlf_oracle_cache_t * c, size_t n_rows, int32_t refresh_period) {
    ptlf_oracle_cache_init_kfrac(c, n_rows, refresh_period, ptlf_oracle_env_kfrac_q8());
}

/* Rotated-m7 basis ternary-peel oracle (exact basis match with PTLF x_out_m7) */

typedef struct {
    int32_t    refresh_period;
    size_t     max_slots;
    size_t     k_budget;
    int32_t *  step_idx;   /* [max_slots] */
    size_t  *  k_valid;    /* [max_slots] */
    uint32_t * cand_idx;   /* [max_slots * k_budget] */
} ptlf_oracle_batch_cache_t;

void ptlf_oracle_batch_cache_init_kfrac(ptlf_oracle_batch_cache_t * bc,
                                        size_t max_slots, size_t n_rows,
                                        int32_t refresh_period, int32_t kfrac_q8);
void ptlf_oracle_batch_cache_free(ptlf_oracle_batch_cache_t * bc);
bool ptlf_oracle_pack_m7_i8_ex(const int8_t * raw_i8, const int16_t * w_rel,
                               const int32_t * row_r_bias,
                               size_t n_rows, size_t n_rows4, size_t n_cols,
                               int32_t role_id, ptlf_oracle_tensor_t * out);
bool ptlf_oracle_pack_m7_i8(const int8_t * raw_i8, const int16_t * w_rel,
                            size_t n_rows, size_t n_rows4, size_t n_cols,
                            int32_t role_id, ptlf_oracle_tensor_t * out);
int32_t ptlf_oracle_phase_a_m7_row(const ptlf_oracle_blk_t * row_blks, size_t nb,
                                   const int8_t * act_i8, const int16_t * xrel);
size_t ptlf_oracle_surface_m7_range(const ptlf_oracle_tensor_t * ot,
                                    const int8_t * act_i8, const int16_t * xrel,
                                    size_t r0, size_t r1,
                                    uint32_t * out_cands, size_t k_out);
size_t ptlf_oracle_dedup_tiles4(uint32_t * cands, size_t count);
size_t ptlf_oracle_surface_m7_slot(const ptlf_oracle_tensor_t * ot,
                                   const int8_t * act_i8, const int16_t * xrel,
                                   ptlf_oracle_batch_cache_t * bc, size_t slot);

static inline void ptlf_oracle_batch_cache_init(ptlf_oracle_batch_cache_t * bc,
                                                size_t max_slots, size_t n_rows,
                                                int32_t refresh_period) {
    ptlf_oracle_batch_cache_init_kfrac(bc, max_slots, n_rows, refresh_period, ptlf_oracle_env_kfrac_q8());
}

#ifdef __cplusplus
}
#endif

#endif /* PTLF_ORACLE_H */
