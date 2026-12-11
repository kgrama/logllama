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

static inline bool ptlf_oracle_is_enabled_role(int32_t role_id) {
    return ptlf_ext_oracle_role_enabled(role_id) != 0;
}

static inline void ptlf_oracle_tensor_free(ptlf_oracle_tensor_t * ot) {
    if (!ot) return;
    free(ot->blks);
    free(ot->row_scale_q12);
    memset(ot, 0, sizeof(*ot));
}

static inline void ptlf_oracle_cache_init(ptlf_oracle_cache_t * c, size_t n_rows, int32_t refresh_period) {
    memset(c, 0, sizeof(*c));
    c->refresh_period = refresh_period;
    c->step_idx = 0;
    c->k_budget = (size_t) ptlf_ext_oracle_select_k(
        (int32_t) n_rows, ptlf_oracle_env_kfrac_q8(), 64, 16384);
    if (c->k_budget > 0) {
        c->cand_idx = (uint32_t *) calloc(c->k_budget, sizeof(uint32_t));
    }
}

static inline void ptlf_oracle_cache_free(ptlf_oracle_cache_t * c) {
    if (!c) return;
    free(c->cand_idx);
    memset(c, 0, sizeof(*c));
}

/* Pack a PTLF16 2D weight tensor [n_rows x n_cols] into 32-lane ternary-peel blocks.
   Returns true iff the role is oracle-enabled (LMHEAD or MOE) and packing succeeded. */
static inline bool ptlf_oracle_pack_p16(const uint16_t * p16_data, size_t n_rows, size_t n_cols,
                                        int32_t role_id, ptlf_oracle_tensor_t * out) {
    memset(out, 0, sizeof(*out));
    if (!p16_data || n_rows == 0 || n_cols == 0 || !ptlf_oracle_is_enabled_role(role_id)) {
        return false;
    }
    const size_t nb = (n_cols + PTLF_ORACLE_LANE_W - 1u) / PTLF_ORACLE_LANE_W;
    ptlf_oracle_blk_t * blks = (ptlf_oracle_blk_t *) calloc(n_rows * nb, sizeof(ptlf_oracle_blk_t));
    if (!blks) return false;

    for (size_t r = 0; r < n_rows; ++r) {
        const uint16_t * row = p16_data + r * n_cols;
        ptlf_oracle_blk_t * dst_row = blks + r * nb;
        for (size_t b = 0; b < nb; ++b) {
            const size_t c0 = b * PTLF_ORACLE_LANE_W;
            const size_t cnt = (c0 + PTLF_ORACLE_LANE_W <= n_cols) ? PTLF_ORACLE_LANE_W : (n_cols - c0);

            int32_t max_r = 0;
            for (size_t p = 0; p < cnt; ++p) {
                int32_t cr = ptlf_ext_code_r((int32_t) row[c0 + p]);
                if (cr > max_r) max_r = cr;
            }

            uint32_t sign_w = 0u;
            uint32_t keep_w = 0u;
            int32_t kept_sum = 0;
            int32_t kept_cnt = 0;
            for (size_t p = 0; p < cnt; ++p) {
                int32_t code = (int32_t) row[c0 + p];
                if (ptlf_ext_oracle_keep_p16(code, max_r, PTLF_ORACLE_THRESH_R)) {
                    uint32_t bp = (uint32_t) ptlf_ext_oracle_bitpos_id((int32_t) p);
                    keep_w |= (1u << bp);
                    if (ptlf_ext_oracle_sign_p16(code)) {
                        sign_w |= (1u << bp);
                    }
                    int32_t delta = max_r - ptlf_ext_code_r(code);
                    kept_sum += ptlf_ext_oracle_pack_p16_cal_elem(delta);
                    ++kept_cnt;
                }
            }
            dst_row[b].sign    = sign_w;
            dst_row[b].keep    = keep_w;
            dst_row[b].scale_r = (int16_t) max_r;
            dst_row[b].c255    = (uint8_t) (kept_cnt > 0 ? ptlf_ext_oracle_c255_clamp(kept_sum / kept_cnt) : 0);
            dst_row[b].pad     = 0u;
        }
    }

    out->blks          = blks;
    out->row_scale_q12 = NULL;
    out->n_rows        = n_rows;
    out->n_cols        = n_cols;
    out->nb            = nb;
    out->role_id       = role_id;
    return true;
}

/* Quantize a PTLF16 activation vector [n_cols] to signed int8 [-127..127] for Phase A. */
static inline void ptlf_oracle_quant_act_p16_to_i8(const uint16_t * act_p16, size_t n_cols, int8_t * out_i8) {
    int32_t max_r = 0;
    for (size_t i = 0; i < n_cols; ++i) {
        int32_t cr = ptlf_ext_code_r((int32_t) act_p16[i]);
        if (cr > max_r) max_r = cr;
    }
    for (size_t i = 0; i < n_cols; ++i) {
        out_i8[i] = (int8_t) ptlf_ext_oracle_quant_act_p16_elem((int32_t) act_p16[i], max_r);
    }
}

/* O(log K) binary min-heap helpers backed by Rocq-proved index functions. */
static inline void ptlf_oracle_heap_sift_up(int32_t * vals, uint32_t * idxs, size_t idx) {
    int32_t cur = (int32_t) idx;
    const int32_t v = vals[cur];
    const uint32_t r = idxs[cur];
    while (cur > 0) {
        const int32_t par = ptlf_ext_oracle_heap_parent(cur);
        if (v < vals[par]) {
            vals[cur] = vals[par];
            idxs[cur] = idxs[par];
            cur = par;
        } else {
            break;
        }
    }
    vals[cur] = v;
    idxs[cur] = r;
}

static inline void ptlf_oracle_heap_sift_down(int32_t * vals, uint32_t * idxs, size_t k) {
    int32_t cur = 0;
    const int32_t n = (int32_t) k;
    const int32_t v = vals[0];
    const uint32_t r = idxs[0];
    for (;;) {
        const int32_t l = ptlf_ext_oracle_heap_left(cur);
        if (l >= n) break;
        const int32_t ri = ptlf_ext_oracle_heap_right(cur);
        int32_t sm = l;
        if (ri < n && vals[ri] < vals[l]) {
            sm = ri;
        }
        if (vals[sm] < v) {
            vals[cur] = vals[sm];
            idxs[cur] = idxs[sm];
            cur = sm;
        } else {
            break;
        }
    }
    vals[cur] = v;
    idxs[cur] = r;
}

/* Phase A: multiplier-free SIMD ternary-peel row dot product (32-bit integer exact). */
static inline int32_t ptlf_oracle_phase_a_row(const ptlf_oracle_blk_t * row_blks, size_t nb,
                                              const int8_t * act_i8, size_t n_cols) {
    int32_t total = 0;
    for (size_t b = 0; b < nb; ++b) {
        const uint32_t km = row_blks[b].keep;
        if (km == 0u) continue;
        const size_t c0 = b * PTLF_ORACLE_LANE_W;
        const size_t cnt = (c0 + PTLF_ORACLE_LANE_W <= n_cols) ? PTLF_ORACLE_LANE_W : (n_cols - c0);
        ptlf_isa_b32_t va;
        if (cnt == PTLF_ORACLE_LANE_W) {
            va = ptlf_isa_b32_loadu_i8(act_i8 + c0);
        } else {
            int8_t tail[32];
            memset(tail, 0, sizeof(tail));
            memcpy(tail, act_i8 + c0, cnt);
            va = ptlf_isa_b32_loadu_i8(tail);
        }
        const int32_t bdot = ptlf_isa_b32_oracle_dot_i8((int32_t) row_blks[b].sign, (int32_t) km, va);
        /* Scale by per-block calibration c255 via Rocq-proved accumulator */
        total = ptlf_ext_oracle_phase_a_p16_accum(total, bdot, (int32_t) row_blks[b].c255);
    }
    return total;
}

/* Surface top-K candidate rows via Phase A with PTLF_ORACLE_REFRESH=R amortization.
   Returns number of surfaced candidates in cache->cand_idx[0..k_valid-1]. */
static inline size_t ptlf_oracle_surface_topk(const ptlf_oracle_tensor_t * ot,
                                              const int8_t * act_i8,
                                              ptlf_oracle_cache_t * cache,
                                              int32_t * out_scores) {
    if (!ot || !ot->blks || !act_i8 || !cache || !cache->cand_idx || cache->k_budget == 0) {
        return 0;
    }
    const bool do_refresh = (cache->k_valid == 0) ||
                            (ptlf_ext_oracle_should_refresh(cache->refresh_period, cache->step_idx) != 0);
    cache->step_idx += 1;
    if (!do_refresh) {
        if (out_scores) {
            for (size_t r = 0; r < ot->n_rows; ++r) out_scores[r] = cache->floor_score;
        }
        return cache->k_valid;
    }

    const size_t k = cache->k_budget < ot->n_rows ? cache->k_budget : ot->n_rows;
    size_t count = 0;

    int32_t * top_vals = (int32_t *) calloc(k, sizeof(int32_t));
    if (!top_vals) return 0;

    for (size_t r = 0; r < ot->n_rows; ++r) {
        int32_t sc = ptlf_oracle_phase_a_row(ot->blks + r * ot->nb, ot->nb, act_i8, ot->n_cols);
        if (out_scores) out_scores[r] = sc;
        if (count < k) {
            cache->cand_idx[count] = (uint32_t) r;
            top_vals[count] = sc;
            ptlf_oracle_heap_sift_up(top_vals, cache->cand_idx, count);
            ++count;
        } else if (ptlf_ext_oracle_should_replace_min(sc, top_vals[0]) != 0) {
            cache->cand_idx[0] = (uint32_t) r;
            top_vals[0] = sc;
            ptlf_oracle_heap_sift_down(top_vals, cache->cand_idx, k);
        }
    }

    const int32_t floor_v = (count > 0) ? top_vals[0] : 0;
    free(top_vals);
    cache->k_valid = count;
    cache->floor_score = floor_v;
    return count;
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

static inline void ptlf_oracle_batch_cache_init(ptlf_oracle_batch_cache_t * bc,
                                                size_t max_slots, size_t n_rows,
                                                int32_t refresh_period) {
    memset(bc, 0, sizeof(*bc));
    bc->refresh_period = refresh_period;
    bc->max_slots = max_slots;
    bc->k_budget = (size_t) ptlf_ext_oracle_select_k(
        (int32_t) n_rows, ptlf_oracle_env_kfrac_q8(), 64, 16384);
    if (max_slots > 0 && bc->k_budget > 0) {
        bc->step_idx = (int32_t *)  calloc(max_slots, sizeof(int32_t));
        bc->k_valid  = (size_t *)   calloc(max_slots, sizeof(size_t));
        bc->cand_idx = (uint32_t *) calloc(max_slots * bc->k_budget, sizeof(uint32_t));
    }
}

static inline void ptlf_oracle_batch_cache_free(ptlf_oracle_batch_cache_t * bc) {
    if (!bc) return;
    free(bc->step_idx);
    free(bc->k_valid);
    free(bc->cand_idx);
    memset(bc, 0, sizeof(*bc));
}

static inline bool ptlf_oracle_pack_m7_i8_ex(const int8_t * raw_i8, const int16_t * w_rel,
                                             const int32_t * row_r_bias,
                                             size_t n_rows, size_t n_rows4, size_t n_cols,
                                             int32_t role_id, ptlf_oracle_tensor_t * out) {
    memset(out, 0, sizeof(*out));
    if (!raw_i8 || !w_rel || n_rows == 0 || n_cols == 0 || !ptlf_oracle_is_enabled_role(role_id)) {
        return false;
    }
    const size_t nb = (n_cols + PTLF_ORACLE_LANE_W - 1u) / PTLF_ORACLE_LANE_W;
    ptlf_oracle_blk_t * blks = (ptlf_oracle_blk_t *) calloc(n_rows * nb, sizeof(ptlf_oracle_blk_t));
    if (!blks) return false;
    int16_t * row_scale_q12 = NULL;
    if (row_r_bias) {
        row_scale_q12 = (int16_t *) calloc(n_rows, sizeof(int16_t));
        if (row_scale_q12) {
            int32_t max_rb = -1000000000;
            for (size_t r = 0; r < n_rows; ++r) {
                if (row_r_bias[r] > max_rb) max_rb = row_r_bias[r];
            }
            for (size_t r = 0; r < n_rows; ++r) {
                row_scale_q12[r] = (int16_t) ptlf_ext_oracle_row_scale_q12(max_rb, row_r_bias[r]);
            }
        }
    }

    for (size_t r = 0; r < n_rows; ++r) {
        ptlf_oracle_blk_t * dst_row = blks + r * nb;
        for (size_t b = 0; b < nb; ++b) {
            const size_t blk_idx = (size_t) ptlf_ext_repack_blk_idx(
                (int32_t) n_rows4, (int32_t) nb, (int32_t) r, (int32_t) b);
            const int8_t * w32 = raw_i8 + blk_idx * PTLF_ORACLE_LANE_W;
            int32_t max_abs = 0;
            for (size_t p = 0; p < PTLF_ORACLE_LANE_W; ++p) {
                int32_t aw = w32[p] < 0 ? -(int32_t) w32[p] : (int32_t) w32[p];
                if (aw > max_abs) max_abs = aw;
            }
            uint32_t sign_w = 0u;
            uint32_t keep_w = 0u;
            int32_t kept_sum = 0;
            int32_t kept_cnt = 0;
            for (size_t p = 0; p < PTLF_ORACLE_LANE_W; ++p) {
                int32_t wi = (int32_t) w32[p];
                if (ptlf_ext_oracle_keep_i8(wi, max_abs)) {
                    uint32_t bp = (uint32_t) ptlf_ext_oracle_bitpos_id((int32_t) p);
                    keep_w |= (1u << bp);
                    if (ptlf_ext_oracle_sign_i8(wi)) {
                        sign_w |= (1u << bp);
                    }
                    int32_t aw = wi < 0 ? -wi : wi;
                    kept_sum += aw;
                    ++kept_cnt;
                }
            }
            dst_row[b].sign    = sign_w;
            dst_row[b].keep    = keep_w;
            dst_row[b].scale_r = w_rel[blk_idx];
            dst_row[b].c255    = (uint8_t) ptlf_ext_oracle_c255_from_kept(kept_sum, kept_cnt);
            dst_row[b].pad     = 0u;
        }
    }

    out->blks          = blks;
    out->row_scale_q12 = row_scale_q12;
    out->n_rows        = n_rows;
    out->n_cols        = n_cols;
    out->nb            = nb;
    out->role_id       = role_id;
    return true;
}

static inline bool ptlf_oracle_pack_m7_i8(const int8_t * raw_i8, const int16_t * w_rel,
                                          size_t n_rows, size_t n_rows4, size_t n_cols,
                                          int32_t role_id, ptlf_oracle_tensor_t * out) {
    return ptlf_oracle_pack_m7_i8_ex(raw_i8, w_rel, NULL, n_rows, n_rows4, n_cols, role_id, out);
}

static inline int32_t ptlf_oracle_phase_a_m7_row(const ptlf_oracle_blk_t * row_blks, size_t nb,
                                                 const int8_t * act_i8, const int16_t * xrel) {
    int32_t total = 0;
    for (size_t b = 0; b < nb; ++b) {
        const uint32_t km = row_blks[b].keep;
        if (km == 0u) continue;
        const int32_t sc_blk = ptlf_ext_oracle_block_scale_q16((int32_t) row_blks[b].scale_r, (int32_t) xrel[b]);
        if (sc_blk == 0) continue;
        const ptlf_isa_b32_t va = ptlf_isa_b32_loadu_i8(act_i8 + b * PTLF_ORACLE_LANE_W);
        total = ptlf_ext_isa_oracle_m7_step_b32(total, (int32_t) row_blks[b].sign, (int32_t) km, sc_blk, va);
    }
    return total;
}

static inline size_t ptlf_oracle_surface_m7_range(const ptlf_oracle_tensor_t * ot,
                                                  const int8_t * act_i8, const int16_t * xrel,
                                                  size_t r0, size_t r1,
                                                  uint32_t * out_cands, size_t k_out) {
    if (!ot || !ot->blks || !act_i8 || !xrel || !out_cands || k_out == 0 || r0 >= r1) {
        return 0;
    }
    const size_t n_range = r1 - r0;
    const size_t k = k_out < n_range ? k_out : n_range;
    int32_t * top_vals = (int32_t *) calloc(k, sizeof(int32_t));
    if (!top_vals) return 0;

    const int16_t * rsc = ot->row_scale_q12;
    size_t count = 0;
    for (size_t r = r0; r < r1; ++r) {
        int32_t sc = ptlf_oracle_phase_a_m7_row(ot->blks + r * ot->nb, ot->nb, act_i8, xrel);
        if (rsc) {
            sc = ptlf_ext_oracle_phase_a_scale_score(sc, (int32_t) rsc[r]);
        }
        if (count < k) {
            out_cands[count] = (uint32_t) r;
            top_vals[count] = sc;
            ptlf_oracle_heap_sift_up(top_vals, out_cands, count);
            ++count;
        } else if (ptlf_ext_oracle_should_replace_min(sc, top_vals[0]) != 0) {
            out_cands[0] = (uint32_t) r;
            top_vals[0] = sc;
            ptlf_oracle_heap_sift_down(top_vals, out_cands, k);
        }
    }

    free(top_vals);
    return count;
}

static inline int ptlf_oracle_u32_cmp(const void * a, const void * b) {
    const uint32_t va = *(const uint32_t *) a;
    const uint32_t vb = *(const uint32_t *) b;
    return (va < vb) ? -1 : ((va > vb) ? 1 : 0);
}

/* Collapse candidate row indices into sorted unique 4-row tile bases (r0 = (r >> 2) << 2). */
static inline size_t ptlf_oracle_dedup_tiles4(uint32_t * cands, size_t count) {
    if (!cands || count == 0u) return 0u;
    for (size_t i = 0; i < count; ++i) {
        int32_t tid = ptlf_ext_oracle_tile4_id((int32_t) cands[i]);
        cands[i] = (uint32_t) ptlf_ext_oracle_tile4_base(tid);
    }
    qsort(cands, count, sizeof(uint32_t), ptlf_oracle_u32_cmp);
    size_t w = 1u;
    for (size_t i = 1u; i < count; ++i) {
        if (cands[i] != cands[w - 1u]) {
            cands[w++] = cands[i];
        }
    }
    return w;
}

static inline size_t ptlf_oracle_surface_m7_slot(const ptlf_oracle_tensor_t * ot,
                                                 const int8_t * act_i8, const int16_t * xrel,
                                                 ptlf_oracle_batch_cache_t * bc, size_t slot) {
    if (!ot || !ot->blks || !act_i8 || !xrel || !bc || !bc->cand_idx || slot >= bc->max_slots) {
        return 0;
    }
    const bool do_refresh = (bc->k_valid[slot] == 0) ||
                            (ptlf_ext_oracle_should_refresh(bc->refresh_period, bc->step_idx[slot]) != 0);
    bc->step_idx[slot] += 1;
    if (!do_refresh) {
        return bc->k_valid[slot];
    }

    const size_t k = bc->k_budget < ot->n_rows ? bc->k_budget : ot->n_rows;
    uint32_t * cands = bc->cand_idx + slot * bc->k_budget;
    const size_t raw_cnt = ptlf_oracle_surface_m7_range(ot, act_i8, xrel, 0, ot->n_rows, cands, k);
    const size_t count = ptlf_oracle_dedup_tiles4(cands, raw_cnt);
    bc->k_valid[slot] = count;
    return count;
}

#ifdef __cplusplus
}
#endif

#endif /* PTLF_ORACLE_H */
