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

/* Implemented in direct ELF64 machine code (docs/ptlf-spec/mc/mc_diffusion.ml) */
void ptlf_diff_block_init(ptlf_diff_block_state_t * st, int32_t block_len, int32_t init_tok);
int32_t ptlf_diff_block_step_verify(ptlf_diff_block_state_t * st,
                                    const int32_t * pred_tokens,
                                    int32_t n_pred);
void ptlf_diff_causal_cache_init(ptlf_diff_causal_cache_t * c, int32_t block_len, int32_t n_vocab);
void ptlf_diff_causal_cache_reset(ptlf_diff_causal_cache_t * c);
void ptlf_diff_causal_cache_free(ptlf_diff_causal_cache_t * c);
bool ptlf_diff_causal_cache_try_hit(ptlf_diff_causal_cache_t * c,
                                    int32_t pos, int32_t tok,
                                    uint16_t * out_p16);
void ptlf_diff_causal_cache_store(ptlf_diff_causal_cache_t * c,
                                  int32_t base_pos,
                                  const int32_t * tokens,
                                  const uint16_t * logits_p16,
                                  int32_t count);

#ifdef __cplusplus
}
#endif

#endif /* PTLF_DIFFUSION_H */
