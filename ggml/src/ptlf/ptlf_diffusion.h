/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. */
/* =====================================================================
 * ptlf_diffusion.h -- Causal block-diffusion state & transparent
 *   lookahead verification cache for standard PTLF Transformer runs.
 *
 * Backed by Rocq-proved primitives in docs/ptlf-spec/ptlf_oracle.v
 * (ptlf_ext_ptlf_diff_verify_tok, ptlf_ext_ptlf_diff_advance) and
 * 32-lane ternary-peel sign oracle in ptlf_oracle.h.
 * ===================================================================== */
#ifndef PTLF_DIFFUSION_H
#define PTLF_DIFFUSION_H

#include "ptlf_extracted.h"
#include "ptlf_oracle.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PTLF_DIFF_MAX_BLK     64u
#define PTLF_DIFF_DEFAULT_BLK 8

typedef struct {
    int32_t block_len;
    int32_t max_steps;
    int32_t cur_step;
    int32_t n_committed;
    int32_t draft_tokens[PTLF_DIFF_MAX_BLK];
    uint8_t committed[PTLF_DIFF_MAX_BLK];
} ptlf_diff_block_state_t;

/* Transparent lookahead cache for standard single-token causal runs */
typedef struct {
    int32_t   block_len;      /* PTLF_DIFFUSION=K (default 8, 0 = disabled) */
    int32_t   base_pos;       /* KV position of slot 0 */
    int32_t   n_valid;        /* number of verified lookahead slots */
    int32_t   cursor;         /* next slot to serve */
    int32_t   n_vocab;
    int32_t   draft_tokens[PTLF_DIFF_MAX_BLK];
    uint16_t * cached_logits_p16; /* [block_len * n_vocab] */
    int32_t   hits;
    int32_t   misses;
    int32_t   rollbacks;
} ptlf_diff_causal_cache_t;

static inline int32_t ptlf_diffusion_resolve_block_len(int32_t default_blk, int * out_overridden) {
    if (out_overridden) *out_overridden = 0;
    const char * env = getenv("PTLF_DIFFUSION");
    if (!env || !env[0]) {
        int32_t v = default_blk;
        if (v < 0) v = 0;
        if (v > (int32_t) PTLF_DIFF_MAX_BLK) v = (int32_t) PTLF_DIFF_MAX_BLK;
        return v;
    }
    int v = atoi(env);
    if (v <= 0) v = 0;
    if (v > (int) PTLF_DIFF_MAX_BLK) v = (int) PTLF_DIFF_MAX_BLK;
    if (out_overridden && (int32_t) v != default_blk) {
        *out_overridden = 1;
    }
    return (int32_t) v;
}

static inline int32_t ptlf_diffusion_env_block_len(void) {
    return ptlf_diffusion_resolve_block_len(PTLF_DIFF_DEFAULT_BLK, NULL);
}

static inline void ptlf_diff_block_init(ptlf_diff_block_state_t * st, int32_t block_len, int32_t init_tok) {
    block_len       = ptlf_ext_ptlf_diff_clamp_block_len(block_len);
    st->block_len   = block_len;
    st->max_steps   = block_len;
    st->cur_step    = 0;
    st->n_committed = 0;
    for (int32_t i = 0; i < block_len; ++i) {
        st->draft_tokens[i] = init_tok;
        st->committed[i]    = 0u;
    }
}

/* Verify parallel predictions pred_tokens[0..n_pred-1] against draft slots.
   Commits the exact verified prefix (>= 1 guaranteed) and denoises tail slots. */
static inline int32_t ptlf_diff_block_step_verify(ptlf_diff_block_state_t * st,
                                                  const int32_t * pred_tokens,
                                                  int32_t n_pred) {
    const int32_t base = st->n_committed;
    const int32_t rem  = ptlf_ext_ptlf_diff_rem_budget(st->block_len, base, n_pred);
    if (rem <= 0) return 0;

    int32_t old_draft = st->draft_tokens[base];
    st->draft_tokens[base] = pred_tokens[0];
    st->committed[base]    = 1u;
    int32_t newly = 1;

    for (int32_t i = 1; i < rem; ++i) {
        int32_t prev_exact = pred_tokens[i - 1];
        if (ptlf_ext_ptlf_diff_verify_tok(old_draft, prev_exact) != 0) {
            old_draft = st->draft_tokens[base + i];
            st->draft_tokens[base + i] = pred_tokens[i];
            st->committed[base + i]    = 1u;
            ++newly;
        } else {
            for (int32_t j = i; j < rem; ++j) {
                st->draft_tokens[base + j] = pred_tokens[j];
            }
            break;
        }
    }

    st->n_committed = ptlf_ext_ptlf_diff_advance(st->n_committed, newly);
    st->cur_step += 1;
    return newly;
}

static inline void ptlf_diff_causal_cache_init(ptlf_diff_causal_cache_t * c, int32_t block_len, int32_t n_vocab) {
    memset(c, 0, sizeof(*c));
    c->block_len = block_len;
    c->n_vocab   = n_vocab;
    if (block_len > 0 && n_vocab > 0) {
        c->cached_logits_p16 = (uint16_t *) calloc((size_t) block_len * (size_t) n_vocab, sizeof(uint16_t));
    }
}

static inline void ptlf_diff_causal_cache_reset(ptlf_diff_causal_cache_t * c) {
    if (!c) return;
    c->n_valid = 0;
    c->cursor  = 0;
}

static inline void ptlf_diff_causal_cache_free(ptlf_diff_causal_cache_t * c) {
    if (!c) return;
    free(c->cached_logits_p16);
    memset(c, 0, sizeof(*c));
}

/* Check whether a single-token causal call (pos, tok) matches a verified
   cached diffusion slot. On hit, copies cached PTLF16 logits into out_p16
   and advances cursor in O(1). On mismatch, invalidates cache and counts rollback. */
static inline bool ptlf_diff_causal_cache_try_hit(ptlf_diff_causal_cache_t * c,
                                                  int32_t pos, int32_t tok,
                                                  uint16_t * out_p16) {
    if (!c || !ptlf_ext_ptlf_diff_cache_can_serve(c->block_len, c->cursor, c->n_valid) || !c->cached_logits_p16) {
        if (c && c->block_len > 0) c->misses += 1;
        return false;
    }
    const int32_t expected_pos = c->base_pos + c->cursor;
    const int32_t expected_tok = c->draft_tokens[c->cursor];
    if (ptlf_ext_ptlf_diff_cache_hit_check(pos, expected_pos, tok, expected_tok) != 0) {
        if (out_p16) {
            memcpy(out_p16,
                   c->cached_logits_p16 + (size_t) c->cursor * (size_t) c->n_vocab,
                   (size_t) c->n_vocab * sizeof(uint16_t));
        }
        c->cursor += 1;
        c->hits += 1;
        return true;
    }
    c->n_valid = 0;
    c->cursor  = 0;
    c->rollbacks += 1;
    c->misses += 1;
    return false;
}

/* Store a verified K-token causal diffusion block into the lookahead cache. */
static inline void ptlf_diff_causal_cache_store(ptlf_diff_causal_cache_t * c,
                                                int32_t base_pos,
                                                const int32_t * tokens,
                                                const uint16_t * logits_p16,
                                                int32_t count) {
    if (!c || !c->cached_logits_p16) return;
    count = ptlf_ext_ptlf_diff_cache_store_count(c->block_len, count);
    if (count <= 0) return;
    c->base_pos = base_pos;
    c->n_valid  = count;
    c->cursor   = 0;
    for (int32_t i = 0; i < count; ++i) {
        c->draft_tokens[i] = tokens[i];
    }
    if (logits_p16) {
        memcpy(c->cached_logits_p16, logits_p16, (size_t) count * (size_t) c->n_vocab * sizeof(uint16_t));
    }
}

#ifdef __cplusplus
}
#endif

#endif /* PTLF_DIFFUSION_H */
