// Graph builders for GGML_TYPE_PTLF16 tensors, one node per kernel of ptlf.h.
// relu, neg and sqrt use the ggml ops, rsqrt and shift_rung run as custom ops.
#pragma once

#include "ggml.h"

#include "ptlf.h"

#include <stdint.h>

static inline void ptlf_graph_check(const struct ggml_tensor * a) {
    GGML_ASSERT(a->type == GGML_TYPE_PTLF16);
}

static inline struct ggml_tensor * ptlf_graph_relu(struct ggml_context * ctx, struct ggml_tensor * a) {
    ptlf_graph_check(a);
    return ggml_relu(ctx, a);
}

static inline struct ggml_tensor * ptlf_graph_neg(struct ggml_context * ctx, struct ggml_tensor * a) {
    ptlf_graph_check(a);
    return ggml_neg(ctx, a);
}

static inline struct ggml_tensor * ptlf_graph_sqrt(struct ggml_context * ctx, struct ggml_tensor * a) {
    ptlf_graph_check(a);
    return ggml_sqrt(ctx, a);
}

// element range of thread ith out of nth
static inline void ptlf_graph_range(const struct ggml_tensor * a, int ith, int nth, int64_t * i0, int64_t * i1) {
    const int64_t n = ggml_nelements(a);
    *i0 = n * ith / nth;
    *i1 = n * (ith + 1) / nth;
}

static inline void ptlf_graph_rsqrt_op(struct ggml_tensor * dst, const struct ggml_tensor * a, int ith, int nth, void * userdata) {
    (void) userdata;
    int64_t i0, i1;
    ptlf_graph_range(a, ith, nth, &i0, &i1);
    ptlf_rsqrt((uint16_t *) dst->data + i0, (const uint16_t *) a->data + i0, (size_t) (i1 - i0));
}

// userdata holds the lane parameter of ptlf_rung_delta
static inline void ptlf_graph_shift_rung_op(struct ggml_tensor * dst, const struct ggml_tensor * a, int ith, int nth, void * userdata) {
    int64_t i0, i1;
    ptlf_graph_range(a, ith, nth, &i0, &i1);
    const uint16_t p = (uint16_t) (uintptr_t) userdata;
    ptlf_shift_rung((uint16_t *) dst->data + i0, (const uint16_t *) a->data + i0, (size_t) (i1 - i0), p);
}

static inline struct ggml_tensor * ptlf_graph_rsqrt(struct ggml_context * ctx, struct ggml_tensor * a) {
    ptlf_graph_check(a);
    GGML_ASSERT(ggml_is_contiguous(a));
    return ggml_map_custom1(ctx, a, ptlf_graph_rsqrt_op, GGML_N_TASKS_MAX, NULL);
}

// shift by dq rungs, ptlf_rung_delta clamps dq to [-128, 128]
static inline struct ggml_tensor * ptlf_graph_shift_rung(struct ggml_context * ctx, struct ggml_tensor * a, int dq) {
    ptlf_graph_check(a);
    GGML_ASSERT(ggml_is_contiguous(a));
    void * userdata = (void *) (uintptr_t) ptlf_rung_delta(dq);
    return ggml_map_custom1(ctx, a, ptlf_graph_shift_rung_op, GGML_N_TASKS_MAX, userdata);
}
