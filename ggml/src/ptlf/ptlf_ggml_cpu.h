// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF.
// Glue between ggml-cpu and the generated PTLF kernels of ptlf.h.
// ggml-cpu calls ptlf_ggml_cpu_unary() and keeps no PTLF code of its own.
#pragma once

#include "../ggml-cpu/common.h"

#include "ptlf_lemmas.h"
#include "ptlf_simd.h"

typedef void (*ptlf_unary_fn)(uint16_t * dst, const uint16_t * src, size_t n);

static inline ptlf_unary_fn ptlf_ggml_cpu_unary_fn(const ggml_tensor * dst) {
    if (dst->op == GGML_OP_SQRT) {
        return ptlf_sqrt;
    }
    if (dst->op != GGML_OP_UNARY) {
        return NULL;
    }
    switch (ggml_get_unary_op(dst)) {
        case GGML_UNARY_OP_NEG:  return ptlf_p16_neg_vec;
        case GGML_UNARY_OP_RELU: return ptlf_p16_relu_vec;
        default:                 return NULL;
    }
}

// returns false if dst is not a PTLF16 op with a kernel, the caller then takes the float path
static inline bool ptlf_ggml_cpu_unary(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    if (dst->type != GGML_TYPE_PTLF16 || src0->type != GGML_TYPE_PTLF16) {
        return false;
    }

    const ptlf_unary_fn fn = ptlf_ggml_cpu_unary_fn(dst);
    if (fn == NULL) {
        return false;
    }

    GGML_ASSERT(ggml_is_contiguous_rows(src0) && ggml_is_contiguous_rows(dst) && ggml_are_same_shape(src0, dst));

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT( nb0 == sizeof(uint16_t));
    GGML_ASSERT(nb00 == sizeof(uint16_t));

    const auto [ir0, ir1] = get_thread_range(params, src0);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne02*ne01);
        const int64_t i02 = (ir - i03*ne02*ne01)/ne01;
        const int64_t i01 = (ir - i03*ne02*ne01 - i02*ne01);

        uint16_t       * dst_ptr  = (uint16_t *)       ((char *)       dst->data  + i03*nb3  + i02*nb2  + i01*nb1 );
        const uint16_t * src0_ptr = (const uint16_t *) ((const char *) src0->data + i03*nb03 + i02*nb02 + i01*nb01);

        fn(dst_ptr, src0_ptr, ne0);
    }

    return true;
}
