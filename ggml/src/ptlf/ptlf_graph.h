/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. */
/* =====================================================================
 * ptlf_graph.h -- ggml_cgraph builder and multi-threaded PTLF runtime.
 *
 * GGML custom-op graph integration header; pure-PTLF math/quant/SIMD
 * kernels are compiled directly from Rocq/MIR to ELF64 .o via emit_mc.sh.
 * Backed by ptlf_extracted.h, ptlf_extracted_simd.h, ptlf_lemmas.h,
 * ptlf_simd.h, ptlf_graph_attn.v, ptlf_graph_ffn.v, ptlf_radix_kv.v,
 * and ptlf_lmhead_tg.v.
 * ===================================================================== */
#ifndef PTLF_GRAPH_H
#define PTLF_GRAPH_H
#include "ggml.h"
#include "ptlf_lemmas.h"
#include "ptlf_simd.h"
#include "ptlf_oracle.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(PTLF_HAVE_CUDA)
#include "ptlf_cuda_runtime.h"
#endif
// Quarantined F32/F64 API boundary (only float/double conversions in ptlf_graph.h)
static inline float ptlf16_decode_f32_once(uint16_t c) {
    uint16_t r = p16_code_r(c);
    if ((r == 0)) {
        return 0.0f;
    }
    int neg = p16_code_neg(c);
    float e = (((float)((((int32_t)(r)) - PTLF_BIAS16))) / ((float)(PTLF_RUNGS16)));
    float val = powf(1.8392867552141612f, e);
    return (neg ? (-val) : val);
}
static inline uint16_t ptlf_encode_f64(double v) {
    if ((v == 0.0)) {
        return 0;
    }
    int neg = (v < 0.0);
    double av = (neg ? (-v) : v);
    double lg = (log(av) / log(1.8392867552141612));
    int32_t r = (((int32_t)(llround((lg * ((double)(PTLF_RUNGS16)))))) + PTLF_BIAS16);
    if ((r < 1)) {
        r = 1;
    }
    if ((r > PTLF_CODE_MAX16)) {
        r = PTLF_CODE_MAX16;
    }
    return (neg ? ((uint16_t)((PTLF_SIGN16 | r))) : ((uint16_t)(r)));
}
static inline void ptlf_graph_decode_f32_op(struct ggml_tensor * dst, const struct ggml_tensor * shape, const struct ggml_tensor * logits_p16, int ith, int nth, void * userdata) {
    ((void)(shape));
    ((void)(userdata));
    const int64_t n = ggml_nelements(logits_p16);
    const int64_t i0 = ((n * ith) / nth);
    const int64_t i1 = ((n * (ith + 1)) / nth);
    const uint16_t * src = ((const uint16_t *)(logits_p16->data));
    float * out = ((float *)(dst->data));
    for (int64_t i = i0; (i < i1); (++i)) {
        out[i] = ptlf16_decode_f32_once(src[i]);
    }
}
static inline void ptlf_graph_check(const struct ggml_tensor * a) {
    GGML_ASSERT((a->type == GGML_TYPE_PTLF16));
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
static inline void ptlf_graph_range(const struct ggml_tensor * a, int ith, int nth, int64_t * i0, int64_t * i1) {
    const int64_t n = ggml_nelements(a);
    (*i0) = ((n * ith) / nth);
    (*i1) = ((n * (ith + 1)) / nth);
}
static inline void ptlf_graph_rsqrt_op(struct ggml_tensor * dst, const struct ggml_tensor * a, int ith, int nth, void * userdata) {
    ((void)(userdata));
    int64_t i0;
    int64_t i1;
    ptlf_graph_range(a, ith, nth, (&i0), (&i1));
    ptlf_rsqrt((((uint16_t *)(dst->data)) + i0), (((const uint16_t *)(a->data)) + i0), ((size_t)((i1 - i0))));
}
static inline void ptlf_graph_shift_rung_op(struct ggml_tensor * dst, const struct ggml_tensor * a, int ith, int nth, void * userdata) {
    int64_t i0;
    int64_t i1;
    ptlf_graph_range(a, ith, nth, (&i0), (&i1));
    const uint16_t p = ((uint16_t)(((uintptr_t)(userdata))));
    ptlf_shift_rung((((uint16_t *)(dst->data)) + i0), (((const uint16_t *)(a->data)) + i0), ((size_t)((i1 - i0))), p);
}
static inline struct ggml_tensor * ptlf_graph_rsqrt(struct ggml_context * ctx, struct ggml_tensor * a) {
    ptlf_graph_check(a);
    GGML_ASSERT(ggml_is_contiguous(a));
    return ggml_map_custom1(ctx, a, ptlf_graph_rsqrt_op, GGML_N_TASKS_MAX, NULL);
}
static inline struct ggml_tensor * ptlf_graph_shift_rung(struct ggml_context * ctx, struct ggml_tensor * a, int dq) {
    ptlf_graph_check(a);
    GGML_ASSERT(ggml_is_contiguous(a));
    void * userdata = ((void *)(((uintptr_t)(ptlf_rung_delta(dq)))));
    return ggml_map_custom1(ctx, a, ptlf_graph_shift_rung_op, GGML_N_TASKS_MAX, userdata);
}
static inline void ptlf_graph_add_op(struct ggml_tensor * dst, const struct ggml_tensor * a, const struct ggml_tensor * b, int ith, int nth, void * userdata) {
    ((void)(userdata));
    int64_t i0;
    int64_t i1;
    ptlf_graph_range(a, ith, nth, (&i0), (&i1));
    ptlf_p16_add_vec((((uint16_t *)(dst->data)) + i0), (((const uint16_t *)(a->data)) + i0), (((const uint16_t *)(b->data)) + i0), ((size_t)((i1 - i0))));
}
static inline struct ggml_tensor * ptlf_graph_add(struct ggml_context * ctx, struct ggml_tensor * a, struct ggml_tensor * b) {
    ptlf_graph_check(a);
    ptlf_graph_check(b);
    GGML_ASSERT((ggml_is_contiguous(a) && (ggml_is_contiguous(b) && ggml_are_same_shape(a, b))));
    return ggml_map_custom2(ctx, a, b, ptlf_graph_add_op, GGML_N_TASKS_MAX, NULL);
}
static inline void ptlf_graph_sub_op(struct ggml_tensor * dst, const struct ggml_tensor * a, const struct ggml_tensor * b, int ith, int nth, void * userdata) {
    ((void)(userdata));
    int64_t i0;
    int64_t i1;
    ptlf_graph_range(a, ith, nth, (&i0), (&i1));
    ptlf_p16_sub_vec((((uint16_t *)(dst->data)) + i0), (((const uint16_t *)(a->data)) + i0), (((const uint16_t *)(b->data)) + i0), ((size_t)((i1 - i0))));
}
static inline struct ggml_tensor * ptlf_graph_sub(struct ggml_context * ctx, struct ggml_tensor * a, struct ggml_tensor * b) {
    ptlf_graph_check(a);
    ptlf_graph_check(b);
    GGML_ASSERT((ggml_is_contiguous(a) && (ggml_is_contiguous(b) && ggml_are_same_shape(a, b))));
    return ggml_map_custom2(ctx, a, b, ptlf_graph_sub_op, GGML_N_TASKS_MAX, NULL);
}
static inline void ptlf_graph_mul_op(struct ggml_tensor * dst, const struct ggml_tensor * a, const struct ggml_tensor * b, int ith, int nth, void * userdata) {
    ((void)(userdata));
    int64_t i0;
    int64_t i1;
    ptlf_graph_range(a, ith, nth, (&i0), (&i1));
    ptlf_p16_mul_vec((((uint16_t *)(dst->data)) + i0), (((const uint16_t *)(a->data)) + i0), (((const uint16_t *)(b->data)) + i0), ((size_t)((i1 - i0))));
}
static inline struct ggml_tensor * ptlf_graph_mul(struct ggml_context * ctx, struct ggml_tensor * a, struct ggml_tensor * b) {
    ptlf_graph_check(a);
    ptlf_graph_check(b);
    GGML_ASSERT((ggml_is_contiguous(a) && (ggml_is_contiguous(b) && ggml_are_same_shape(a, b))));
    return ggml_map_custom2(ctx, a, b, ptlf_graph_mul_op, GGML_N_TASKS_MAX, NULL);
}
static inline void ptlf_graph_div_op(struct ggml_tensor * dst, const struct ggml_tensor * a, const struct ggml_tensor * b, int ith, int nth, void * userdata) {
    ((void)(userdata));
    int64_t i0;
    int64_t i1;
    ptlf_graph_range(a, ith, nth, (&i0), (&i1));
    ptlf_p16_div_vec((((uint16_t *)(dst->data)) + i0), (((const uint16_t *)(a->data)) + i0), (((const uint16_t *)(b->data)) + i0), ((size_t)((i1 - i0))));
}
static inline struct ggml_tensor * ptlf_graph_div(struct ggml_context * ctx, struct ggml_tensor * a, struct ggml_tensor * b) {
    ptlf_graph_check(a);
    ptlf_graph_check(b);
    GGML_ASSERT((ggml_is_contiguous(a) && (ggml_is_contiguous(b) && ggml_are_same_shape(a, b))));
    return ggml_map_custom2(ctx, a, b, ptlf_graph_div_op, GGML_N_TASKS_MAX, NULL);
}
static inline void ptlf_graph_swiglu_op(struct ggml_tensor * dst, const struct ggml_tensor * a, const struct ggml_tensor * b, int ith, int nth, void * userdata) {
    ((void)(userdata));
    int64_t i0;
    int64_t i1;
    ptlf_graph_range(a, ith, nth, (&i0), (&i1));
    ptlf_p16_swiglu_vec((((uint16_t *)(dst->data)) + i0), (((const uint16_t *)(a->data)) + i0), (((const uint16_t *)(b->data)) + i0), ((size_t)((i1 - i0))));
}
static inline struct ggml_tensor * ptlf_graph_swiglu(struct ggml_context * ctx, struct ggml_tensor * a, struct ggml_tensor * b) {
    ptlf_graph_check(a);
    ptlf_graph_check(b);
    GGML_ASSERT((ggml_is_contiguous(a) && (ggml_is_contiguous(b) && ggml_are_same_shape(a, b))));
    return ggml_map_custom2(ctx, a, b, ptlf_graph_swiglu_op, GGML_N_TASKS_MAX, NULL);
}
static inline void ptlf_graph_silu_op(struct ggml_tensor * dst, const struct ggml_tensor * a, int ith, int nth, void * userdata) {
    ((void)(userdata));
    int64_t i0;
    int64_t i1;
    ptlf_graph_range(a, ith, nth, (&i0), (&i1));
    ptlf_p16_silu_vec((((uint16_t *)(dst->data)) + i0), (((const uint16_t *)(a->data)) + i0), ((size_t)((i1 - i0))));
}
static inline struct ggml_tensor * ptlf_graph_silu(struct ggml_context * ctx, struct ggml_tensor * a) {
    ptlf_graph_check(a);
    GGML_ASSERT(ggml_is_contiguous(a));
    return ggml_map_custom1(ctx, a, ptlf_graph_silu_op, GGML_N_TASKS_MAX, NULL);
}
static inline void ptlf_graph_softmax_op(struct ggml_tensor * dst, const struct ggml_tensor * a, int ith, int nth, void * userdata) {
    ((void)(userdata));
    const int64_t ne0 = a->ne[0];
    const int64_t nrows = ggml_nrows(a);
    const int64_t r0 = ((nrows * ith) / nth);
    const int64_t r1 = ((nrows * (ith + 1)) / nth);
    for (int64_t r = r0; (r < r1); (++r)) {
        ptlf_p16_softmax_vec((((uint16_t *)(dst->data)) + (r * ne0)), (((const uint16_t *)(a->data)) + (r * ne0)), ((size_t)(ne0)));
    }
}
static inline struct ggml_tensor * ptlf_graph_softmax(struct ggml_context * ctx, struct ggml_tensor * a) {
    ptlf_graph_check(a);
    GGML_ASSERT(ggml_is_contiguous(a));
    return ggml_map_custom1(ctx, a, ptlf_graph_softmax_op, GGML_N_TASKS_MAX, NULL);
}
static inline void ptlf_graph_rope_op(struct ggml_tensor * dst, const struct ggml_tensor * a, const struct ggml_tensor * angles, int ith, int nth, void * userdata) {
    ((void)(userdata));
    const int64_t ne0 = a->ne[0];
    const int64_t nrows = ggml_nrows(a);
    const int64_t r0 = ((nrows * ith) / nth);
    const int64_t r1 = ((nrows * (ith + 1)) / nth);
    for (int64_t r = r0; (r < r1); (++r)) {
        vk_rope((((uint16_t *)(dst->data)) + (r * ne0)), ((const uint16_t *)(angles->data)), (((const uint16_t *)(a->data)) + (r * ne0)), ((size_t)(ne0)));
    }
}
static inline struct ggml_tensor * ptlf_graph_rope(struct ggml_context * ctx, struct ggml_tensor * a, struct ggml_tensor * angles) {
    ptlf_graph_check(a);
    ptlf_graph_check(angles);
    GGML_ASSERT((ggml_is_contiguous(a) && ggml_is_contiguous(angles)));
    return ggml_map_custom2(ctx, a, angles, ptlf_graph_rope_op, GGML_N_TASKS_MAX, NULL);
}
static inline struct ggml_tensor * ptlf_graph_decode_f32(struct ggml_context * ctx, struct ggml_tensor * logits_p16) {
    struct ggml_tensor * shape = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, logits_p16->ne[0], logits_p16->ne[1]);
    return ggml_map_custom2(ctx, shape, logits_p16, ptlf_graph_decode_f32_op, GGML_N_TASKS_MAX, NULL);
}
/* Rotated odd {m9, m7, m5, m3} structures (aligned to ptlf_loader.v, ptlf_graph_ffn.v, ptlf_radix_kv.v) */
typedef struct {
    size_t n_blocks;
    int16_t vec_q;
    uint16_t vec_nz;
    int16_t * rel;
    uint16_t * sc;
    int16_t * qi16;
} ptlf_m7_vec_t;

typedef struct {
    int bpw;
    int left_rot;
    uint16_t s_T;
    size_t n_rows;
    size_t n_rows4;
    size_t n_cols;
    size_t n_blocks_per_row;
    size_t nb_pow2;
    uint16_t * row_scales;
    int32_t * row_r_bias;
    int16_t * w_rel;
    uint32_t * q_u32;
    uint16_t * corr_modes;
    int8_t * corr_i8;
    uint16_t * corr_scales;
    int corr_k;
    size_t n_rows16;
    int8_t * amx_b;
    int32_t * amx_wsum128;
    int16_t * amx_wrel;
    int16_t * raw_i16;
    int8_t * raw_i8;
    int16_t * swar2_i16;
    int32_t * swar2_i32;
    uint32_t * m2_bp;
} ptlf_quant_tensor_t;

typedef struct {
    const ptlf_quant_tensor_t * W;
    int do_rot;
    int need_hmodes;
} ptlf_gemm_res_args_t;

#ifdef __cplusplus
extern "C" {
#endif
extern void ptlf_m7_vec_free(ptlf_m7_vec_t * v);
extern void ptlf_quant_tensor_free(ptlf_quant_tensor_t * t);
extern size_t ptlf_nb_pow2(size_t nb, int * out_k);
extern void ptlf_bam_sincos_p16(uint32_t ang, const uint16_t * sin_qtr, uint16_t * out_c, uint16_t * out_s);
extern int ptlf_p16_gt(uint16_t a, uint16_t b);
extern void ptlf_m7_pack_vec(ptlf_m7_vec_t * out, const uint16_t * v, size_t n);
extern uint16_t ptlf_m7_dot_vec(const ptlf_m7_vec_t * x, const ptlf_m7_vec_t * y);
extern uint16_t ptlf_m7_rms_scale_vec(uint16_t eps, const ptlf_m7_vec_t * x);
extern void ptlf_m8_pack_tok_buf(uint8_t * base, const uint16_t * v, size_t n, int do_rot, int need_hmodes);
extern void ptlf_thread_row_bounds_4(size_t n_rows, int ith, int nth, size_t * out_r0, size_t * out_r1);
extern void ptlf_thread_row_bounds_16(size_t n_rows, int ith, int nth, size_t * r0, size_t * r1);
extern void ptlf_amx_pack_act16(uint8_t * a_u8, int16_t * a_rel16, uint16_t t_nz[16], int32_t t_q256[16], int32_t t_rsm_off[16], const uint8_t * x_buf, size_t stride, const uint16_t * s_rms, int has_srms, size_t nb, int64_t t);
extern void ptlf_amx_pack_act1(uint8_t * a_u8, int16_t * a_rel, uint16_t * out_nz, int32_t * out_q256, int32_t * out_rsm_off, const uint8_t * x_buf, size_t stride, const uint16_t * s_rms, int has_srms, size_t nb, int64_t t);
extern void ptlf_softmax_with_sink(uint16_t * probs, const uint16_t * scores, size_t n, uint16_t sink_logit);
extern uint16_t p16_tanh(uint16_t x);
extern uint16_t p16_gelu_tanh(uint16_t x);
extern uint16_t p16_geglu(uint16_t gate, uint16_t up);
extern uint16_t p16_softcap(uint16_t x, uint16_t cap);
#ifdef __cplusplus
}
#endif
// Radix prefix KV cache over rotated m7 KV entries (ptlf_radix_kv.v)
typedef struct ptlf_radix_m7_node {
    int32_t tok;
    int has_val;
    ptlf_m7_vec_t k;
    ptlf_m7_vec_t v;
    struct ptlf_radix_m7_node * * children;
    size_t n_children;
    size_t cap_children;
} ptlf_radix_m7_node_t;
typedef struct {
    ptlf_radix_m7_node_t * * seq;
    size_t len;
    size_t cap;
} ptlf_radix_m7_seq_t;
typedef struct {
    ptlf_radix_m7_node_t * root;
    ptlf_radix_m7_node_t * * seq;
    size_t seq_len;
    size_t seq_cap;
    size_t * batch_start;
    size_t * batch_pos;
    int32_t * batch_seq;
    size_t batch_cap;
    ptlf_radix_m7_seq_t * slots;
    size_t n_slots;
} ptlf_radix_m7_head_t;
static inline ptlf_radix_m7_node_t * ptlf_radix_m7_new(void) {
    return ((ptlf_radix_m7_node_t *)(calloc(1, sizeof(ptlf_radix_m7_node_t))));
}
static inline void ptlf_radix_m7_free_node(ptlf_radix_m7_node_t * node) {
    if ((!node)) {
        return;
    }
    for (size_t i = 0; (i < node->n_children); (++i)) {
        ptlf_radix_m7_free_node(node->children[i]);
        free(node->children[i]);
    }
    ptlf_m7_vec_free((&node->k));
    ptlf_m7_vec_free((&node->v));
    free(node->children);
    node->children = NULL;
    node->n_children = 0;
    node->cap_children = 0;
}
static inline ptlf_radix_m7_node_t * ptlf_radix_m7_get_or_add(ptlf_radix_m7_node_t * node, int32_t tok) {
    for (size_t i = 0; (i < node->n_children); (++i)) {
        if ((node->children[i]->tok == tok)) {
            return node->children[i];
        }
    }
    if ((node->n_children == node->cap_children)) {
        size_t new_cap = (node->cap_children ? (node->cap_children * 2) : 4);
        ptlf_radix_m7_node_t * * grown = ((ptlf_radix_m7_node_t * *)(realloc(node->children, (new_cap * sizeof(ptlf_radix_m7_node_t *)))));
        if ((!grown)) {
            return NULL;
        }
        node->children = grown;
        node->cap_children = new_cap;
    }
    ptlf_radix_m7_node_t * c = ptlf_radix_m7_new();
    if ((!c)) {
        return NULL;
    }
    c->tok = tok;
    node->children[(node->n_children++)] = c;
    return c;
}
typedef struct {
    size_t n_cols;
    uint16_t eps;
    const uint16_t * gamma;
} ptlf_rmsnorm_args_t;
typedef struct {
    int head_dim;
    int n_rot;
    int rope_type;
    const uint32_t * rope_step;
    const uint16_t * sin_qtr;
    const int32_t * pos_delta_ptr;
} ptlf_rope_args_t;
typedef struct {
    const uint16_t * data;
    size_t n_rows;
    size_t n_cols;
} ptlf_native_tensor_t;
// Native PTLF16 radix prefix KV cache
typedef struct ptlf_radix_p16_node {
    int32_t tok;
    int has_val;
    uint16_t * k;
    uint16_t * v;
    struct ptlf_radix_p16_node * * children;
    size_t n_children;
    size_t cap_children;
} ptlf_radix_p16_node_t;
typedef struct {
    ptlf_radix_p16_node_t * root;
    ptlf_radix_p16_node_t * * seq;
    size_t seq_len;
    size_t seq_cap;
    size_t * batch_start;
    size_t * batch_pos;
    size_t batch_cap;
} ptlf_radix_p16_head_t;
static inline ptlf_radix_p16_node_t * ptlf_radix_p16_new(void) {
    return ((ptlf_radix_p16_node_t *)(calloc(1, sizeof(ptlf_radix_p16_node_t))));
}
static inline ptlf_radix_p16_node_t * ptlf_radix_p16_get_or_add(ptlf_radix_p16_node_t * node, int32_t tok) {
    for (size_t i = 0; (i < node->n_children); (++i)) {
        if ((node->children[i]->tok == tok)) {
            return node->children[i];
        }
    }
    if ((node->n_children == node->cap_children)) {
        size_t new_cap = (node->cap_children ? (node->cap_children * 2) : 4);
        ptlf_radix_p16_node_t * * grown = ((ptlf_radix_p16_node_t * *)(realloc(node->children, (new_cap * sizeof(ptlf_radix_p16_node_t *)))));
        if ((!grown)) {
            return NULL;
        }
        node->children = grown;
        node->cap_children = new_cap;
    }
    ptlf_radix_p16_node_t * c = ptlf_radix_p16_new();
    if ((!c)) {
        return NULL;
    }
    c->tok = tok;
    node->children[(node->n_children++)] = c;
    return c;
}
// Flat 3D MoE expert stack [n_cols, n_rows, n_experts] per ptlf_moe.v: row(e, r) = e * n_rows + r
typedef struct {
    const uint16_t * data;
    size_t n_rows;
    size_t n_cols;
    size_t n_experts;
} ptlf_moe_native_tensor_t;
typedef struct {
    ptlf_quant_tensor_t flat;
    size_t n_rows;
    size_t n_experts;
} ptlf_moe_quant_tensor_t;
typedef struct {
    int n_expert_used;
    int norm_weights;
    int use_sigmoid;
} ptlf_moe_route_args_t;
// Model and layer descriptors for PTLF LLaMA/Qwen2/Qwen3/MoE graph
typedef struct {
    const uint16_t * attn_norm;
    const uint16_t * ffn_norm;
    const uint16_t * attn_post_norm;
    const uint16_t * ffn_post_norm;
    const uint16_t * attn_q_norm;
    const uint16_t * attn_k_norm;
    int use_geglu;
    int use_reglu;
    int use_v_norm;
    int non_causal;
    int moe_pre_attn_router;
    int moe_use_sigmoid;
    int has_q_gate;
    int is_recr;
    int dn_d_conv;
    int dn_head_k_dim;
    int dn_head_v_dim;
    int dn_n_k_heads;
    int dn_n_v_heads;
    uint16_t dn_eps;
    const uint16_t * ssm_conv1d;
    const uint16_t * ssm_dt;
    const uint16_t * ssm_a;
    const uint16_t * ssm_norm;
    ptlf_quant_tensor_t wqkv;
    ptlf_quant_tensor_t wqkv_gate;
    ptlf_quant_tensor_t wqkv_z;
    ptlf_quant_tensor_t ssm_beta;
    ptlf_quant_tensor_t ssm_alpha;
    ptlf_quant_tensor_t ssm_ba;
    ptlf_quant_tensor_t ssm_out;
    ptlf_native_tensor_t wqkv_raw;
    ptlf_native_tensor_t wqkv_gate_raw;
    ptlf_native_tensor_t wqkv_z_raw;
    ptlf_native_tensor_t ssm_beta_raw;
    ptlf_native_tensor_t ssm_alpha_raw;
    ptlf_native_tensor_t ssm_ba_raw;
    ptlf_native_tensor_t ssm_out_raw;
    uint16_t * dn_conv_state;
    uint16_t * dn_rec_state;
    const uint16_t * bq;
    const uint16_t * bk;
    const uint16_t * bv;
    const uint16_t * bo;
    const uint16_t * attn_sinks;
    const uint16_t * ffn_gate_inp_b;
    const uint16_t * w_gate_exps_b;
    const uint16_t * w_up_exps_b;
    const uint16_t * w_down_exps_b;
    uint16_t swiglu_alpha;
    uint16_t swiglu_limit;
    ptlf_quant_tensor_t wq;
    ptlf_quant_tensor_t wk;
    ptlf_quant_tensor_t wv;
    ptlf_quant_tensor_t wo;
    ptlf_quant_tensor_t w_gate;
    ptlf_quant_tensor_t w_up;
    ptlf_quant_tensor_t w_down;
    ptlf_native_tensor_t wq_raw;
    ptlf_native_tensor_t wk_raw;
    ptlf_native_tensor_t wv_raw;
    ptlf_native_tensor_t wo_raw;
    ptlf_native_tensor_t w_gate_raw;
    ptlf_native_tensor_t w_up_raw;
    ptlf_native_tensor_t w_down_raw;
    int n_expert;
    int n_expert_used;
    int moe_norm_weights;
    ptlf_quant_tensor_t ffn_gate_inp;
    ptlf_native_tensor_t ffn_gate_inp_raw;
    ptlf_moe_quant_tensor_t w_gate_exps;
    ptlf_moe_quant_tensor_t w_up_exps;
    ptlf_moe_quant_tensor_t w_down_exps;
    ptlf_moe_native_tensor_t w_gate_exps_raw;
    ptlf_moe_native_tensor_t w_up_exps_raw;
    ptlf_moe_native_tensor_t w_down_exps_raw;
    ptlf_quant_tensor_t w_gate_shexp;
    ptlf_quant_tensor_t w_up_shexp;
    ptlf_quant_tensor_t w_down_shexp;
    ptlf_native_tensor_t w_gate_shexp_raw;
    ptlf_native_tensor_t w_up_shexp_raw;
    ptlf_native_tensor_t w_down_shexp_raw;
    ptlf_radix_m7_head_t * kv_heads;
    ptlf_radix_p16_head_t * kv_heads_p16;
    int n_head;
    int n_head_kv;
    int head_dim;
    uint16_t attn_scale;
    struct ggml_tensor * t_pos_cur;
    const int32_t * cur_seq_ids;
    ptlf_rmsnorm_args_t attn_norm_args;
    ptlf_rmsnorm_args_t ffn_norm_args;
    const ptlf_rope_args_t * rope_args_ptr;
    ptlf_rmsnorm_args_t attn_post_norm_args;
    ptlf_rmsnorm_args_t ffn_post_norm_args;
    ptlf_rmsnorm_args_t q_norm_args;
    ptlf_rmsnorm_args_t k_norm_args;
    ptlf_rmsnorm_args_t v_norm_args;
    ptlf_rope_args_t    layer_rope_args;
    ptlf_gemm_res_args_t wo_res_args;
    ptlf_gemm_res_args_t wdown_res_args;
    ptlf_moe_route_args_t moe_route_args;
    const uint16_t * ffn_pre_norm_2;
    const uint16_t * ffn_post_norm_1;
    const uint16_t * ffn_post_norm_2;
    const uint16_t * ffn_gate_inp_s;
    const uint16_t * out_scale;
    ptlf_rmsnorm_args_t ffn_pre_norm_2_args;
    ptlf_rmsnorm_args_t ffn_post_norm_1_args;
    ptlf_rmsnorm_args_t ffn_post_norm_2_args;
    ptlf_rmsnorm_args_t moe_router_norm_args;
    int kv_src_layer;
    ptlf_quant_tensor_t laurel_l;
    ptlf_quant_tensor_t laurel_r;
    ptlf_native_tensor_t laurel_l_raw;
    ptlf_native_tensor_t laurel_r_raw;
    const uint16_t * laurel_post_norm;
    ptlf_rmsnorm_args_t laurel_post_norm_args;
    ptlf_quant_tensor_t per_layer_inp_gate;
    ptlf_quant_tensor_t per_layer_proj;
    ptlf_native_tensor_t per_layer_inp_gate_raw;
    ptlf_native_tensor_t per_layer_proj_raw;
    const uint16_t * per_layer_post_norm;
    ptlf_rmsnorm_args_t per_layer_post_norm_args;
    ptlf_quant_tensor_t altup_correct_coef;
    ptlf_native_tensor_t altup_correct_coef_raw;
    const uint16_t * altup_correct_scale;
    ptlf_quant_tensor_t altup_predict_coef;
    ptlf_native_tensor_t altup_predict_coef_raw;
    ptlf_quant_tensor_t altup_router;
    ptlf_native_tensor_t altup_router_raw;
    const uint16_t * altup_router_norm;
    ptlf_rmsnorm_args_t altup_router_norm_args;
    const int32_t * pos_delta_ptr;
} ptlf_packed_layer_t;
typedef struct {
    int bpw_user;
    int n_layer;
    int n_embd;
    int n_ff;
    int n_head;
    int n_head_kv;
    int head_dim;
    int n_rot;
    int rope_type;
    int n_vocab;
    uint16_t freq_base_p16;
    uint32_t * rope_step;
    uint16_t * sin_qtr;
    uint16_t eps_p16;
    uint16_t attn_scale;
    uint16_t embd_scale_p16;
    uint16_t residual_scale_p16;
    uint16_t logit_scale_p16;
    uint16_t final_softcap_p16;
    const uint16_t * tok_embd;
    const uint16_t * output_norm;
    ptlf_quant_tensor_t output_w;
    ptlf_quant_tensor_t output_w_m3;
    ptlf_native_tensor_t output_w_raw;
    uint8_t * tg_h_buf;
    uint16_t tg_s_buf[8];
    int32_t tg_tok_buf[8];
    int32_t tg_pos_buf[8];
    int32_t tg_draft_top1[8];
    int32_t tg_thr_idx[256];
    uint16_t tg_thr_val[256];
    int32_t tg_thr_idx8[8][256];
    uint16_t tg_thr_val8[8][256];
    uint16_t * tg_logits_m9;
    int32_t tg_count;
    int32_t tg_active_slot;
    int32_t tg_active_bpw;
    int tg_enable_staged;
    int tg_do_verify;
    ptlf_oracle_tensor_t lmhead_oracle;
    ptlf_oracle_batch_cache_t lmhead_oracle_cache;
    int lmhead_oracle_ready;
    int32_t tg_rollback_pos;
    int32_t tg_pos_delta;
    ptlf_packed_layer_t * layers;
    ptlf_rmsnorm_args_t out_norm_args;
    ptlf_rope_args_t rope_args;
    int n_embd_per_layer;
    const uint16_t * per_layer_tok_embd;
    ptlf_quant_tensor_t per_layer_model_proj;
    ptlf_native_tensor_t per_layer_model_proj_raw;
    const uint16_t * per_layer_proj_norm;
    int n_altup;
    int i_altup_act;
    ptlf_moe_quant_tensor_t altup_proj;
    ptlf_moe_quant_tensor_t altup_unembd_proj;
    ptlf_moe_native_tensor_t altup_proj_raw;
    ptlf_moe_native_tensor_t altup_unembd_proj_raw;
} ptlf_packed_model_t;
// Packed q8-style m8/m7 rotated working token buffer in GGML_TYPE_I8:
// x_i16[nb*32] + x_i8[nb*32] + x_rel[nb] + x_sc[nb] + (tok_q, tok_nz) + optional hx_i16/hx_sc.
static inline size_t ptlf_m8_off_hx(size_t nb) {
    size_t off_meta = nb * 32u * sizeof(int16_t) + nb * 32u + nb * sizeof(int16_t) + nb * sizeof(uint16_t);
    return (off_meta + 4u + 31u) & ~((size_t)31u);
}
static inline size_t ptlf_m7_packed_stride(size_t n_cols) {
    size_t nb = (n_cols + 31) / 32;
    size_t nb_pow2 = ptlf_nb_pow2(nb, NULL);
    size_t off_hx = ptlf_m8_off_hx(nb);
    size_t off_hxsc = off_hx + nb_pow2 * 32u * sizeof(int16_t);
    return ((off_hxsc + nb_pow2 * sizeof(uint16_t)) + 31u) & ~((size_t)31u);
}
static inline int16_t * ptlf_m8_tok_i16(uint8_t * base) {
    return (int16_t *)base;
}
static inline const int16_t * ptlf_m8_tok_i16_c(const uint8_t * base) {
    return (const int16_t *)base;
}
static inline int8_t * ptlf_m8_tok_i8(uint8_t * base, size_t nb) {
    return (int8_t *)(base + nb * 32u * sizeof(int16_t));
}
static inline const int8_t * ptlf_m8_tok_i8_c(const uint8_t * base, size_t nb) {
    return (const int8_t *)(base + nb * 32u * sizeof(int16_t));
}
static inline int16_t * ptlf_m8_tok_rel(uint8_t * base, size_t nb) {
    return (int16_t *)(base + nb * 32u * sizeof(int16_t) + nb * 32u);
}
static inline const int16_t * ptlf_m8_tok_rel_c(const uint8_t * base, size_t nb) {
    return (const int16_t *)(base + nb * 32u * sizeof(int16_t) + nb * 32u);
}
static inline uint16_t * ptlf_m7_tok_scales(uint8_t * base, size_t nb) {
    return (uint16_t *)(base + nb * 32u * sizeof(int16_t) + nb * 32u + nb * sizeof(int16_t));
}
static inline const uint16_t * ptlf_m8_tok_scales_c(const uint8_t * base, size_t nb) {
    return (const uint16_t *)(base + nb * 32u * sizeof(int16_t) + nb * 32u + nb * sizeof(int16_t));
}
static inline int16_t * ptlf_m8_tok_q_ptr(uint8_t * base, size_t nb) {
    return (int16_t *)(base + nb * 32u * sizeof(int16_t) + nb * 32u + nb * sizeof(int16_t) + nb * sizeof(uint16_t));
}
static inline int16_t ptlf_m8_tok_q_c(const uint8_t * base, size_t nb) {
    return *(const int16_t *)(base + nb * 32u * sizeof(int16_t) + nb * 32u + nb * sizeof(int16_t) + nb * sizeof(uint16_t));
}
static inline uint16_t * ptlf_m8_tok_nz_ptr(uint8_t * base, size_t nb) {
    return (uint16_t *)(base + nb * 32u * sizeof(int16_t) + nb * 32u + nb * sizeof(int16_t) + nb * sizeof(uint16_t) + sizeof(int16_t));
}
static inline uint16_t ptlf_m8_tok_nz_c(const uint8_t * base, size_t nb) {
    return *(const uint16_t *)(base + nb * 32u * sizeof(int16_t) + nb * 32u + nb * sizeof(int16_t) + nb * sizeof(uint16_t) + sizeof(int16_t));
}
static inline int16_t * ptlf_m8_tok_hxi16(uint8_t * base, size_t nb) {
    return (int16_t *)(base + ptlf_m8_off_hx(nb));
}
static inline const int16_t * ptlf_m8_tok_hxi16_c(const uint8_t * base, size_t nb) {
    return (const int16_t *)(base + ptlf_m8_off_hx(nb));
}
static inline uint16_t * ptlf_m7_tok_hxscales(uint8_t * base, size_t nb, size_t nb_pow2) {
    return (uint16_t *)((uint8_t *)ptlf_m8_tok_hxi16(base, nb) + nb_pow2 * 32u * sizeof(int16_t));
}
static inline const uint16_t * ptlf_m8_tok_hxscales_c(const uint8_t * base, size_t nb, size_t nb_pow2) {
    return (const uint16_t *)((const uint8_t *)ptlf_m8_tok_hxi16_c(base, nb) + nb_pow2 * 32u * sizeof(int16_t));
}
/* ptlf_m8_pack_tok_buf defined in ELF64 .o */
// Graph Op 1: Token embedding lookup directly into rotated m9/m7 + pre-aligned relative scales
static inline void ptlf_graph_embed_m7_op(struct ggml_tensor * dst, const struct ggml_tensor * shape, const struct ggml_tensor * t_tokens, int ith, int nth, void * userdata) {
    ((void)(shape));
    const ptlf_packed_model_t * pm = ((const ptlf_packed_model_t *)(userdata));
    const int32_t * toks = ((const int32_t *)(t_tokens->data));
    const int64_t n_tokens = t_tokens->ne[0];
    const size_t n_cols = ((size_t)(pm->n_embd));
    const size_t stride = ptlf_m7_packed_stride(n_cols);
    const int64_t t0 = ((n_tokens * ith) / nth);
    const int64_t t1 = ((n_tokens * (ith + 1)) / nth);
    const int need_hmodes = ((pm->bpw_user > 0) && (pm->bpw_user <= 5));
    uint16_t * scaled = (((pm->embd_scale_p16 != 0) && (t0 < t1)) ? ((uint16_t *)(malloc((n_cols * sizeof(uint16_t))))) : NULL);
    for (int64_t t = t0; (t < t1); (++t)) {
        uint8_t * base = (((uint8_t *)(dst->data)) + (((size_t)(t)) * stride));
        const uint16_t * src_row = (pm->tok_embd + (((size_t)(toks[t])) * n_cols));
        if (scaled) {
            for (size_t c = 0; (c < n_cols); (++c)) {
                scaled[c] = p16_mul(src_row[c], pm->embd_scale_p16);
            }
            src_row = scaled;
        }
        ptlf_m8_pack_tok_buf(base, src_row, n_cols, 1, need_hmodes);
    }
    free(scaled);
}
static inline struct ggml_tensor * ptlf_graph_embed_m7(struct ggml_context * ctx, ptlf_packed_model_t * pm, struct ggml_tensor * t_tokens, int64_t n_tokens) {
    size_t stride = ptlf_m7_packed_stride(((size_t)(pm->n_embd)));
    struct ggml_tensor * shape = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, ((int64_t)(stride)), n_tokens);
    return ggml_map_custom2(ctx, shape, t_tokens, ptlf_graph_embed_m7_op, GGML_N_TASKS_MAX, pm);
}
// Graph Op 2: RMS scale directly on rotated m9 via single-pass q8-style Parseval dot
static inline void ptlf_graph_rms_scale_m7_op(struct ggml_tensor * dst, const struct ggml_tensor * shape, const struct ggml_tensor * x_m7, int ith, int nth, void * userdata) {
    ((void)(shape));
    const ptlf_rmsnorm_args_t * args = ((const ptlf_rmsnorm_args_t *)(userdata));
    const int64_t n_tokens = x_m7->ne[1];
    const size_t n_cols = args->n_cols;
    const size_t nb = ((n_cols + 31) / 32);
    const size_t stride = ptlf_m7_packed_stride(n_cols);
    const int64_t t0 = ((n_tokens * ith) / nth);
    const int64_t t1 = ((n_tokens * (ith + 1)) / nth);
    for (int64_t t = t0; (t < t1); (++t)) {
        const uint8_t * base = (((const uint8_t *)(x_m7->data)) + (((size_t)(t)) * stride));
        ((uint16_t *)(dst->data))[t] = ptlf_m9_rms_scale_q8_simd(
            args->eps, ptlf_m8_tok_i16_c(base), ptlf_m8_tok_rel_c(base, nb),
            ptlf_m8_tok_q_c(base, nb), ptlf_m8_tok_nz_c(base, nb), nb, n_cols);
    }
}
static inline struct ggml_tensor * ptlf_graph_rms_scale_m7(struct ggml_context * ctx, struct ggml_tensor * x_m7, ptlf_rmsnorm_args_t * args) {
    struct ggml_tensor * shape = ggml_new_tensor_2d(ctx, GGML_TYPE_PTLF16, 1, x_m7->ne[1]);
    return ggml_map_custom2(ctx, shape, x_m7, ptlf_graph_rms_scale_m7_op, GGML_N_TASKS_MAX, args);
}
// Graph Op 3: Pack 2D PTLF16 activations into rotated m8/m7 + pre-aligned relative scales
static inline void ptlf_graph_pack_m7_op(struct ggml_tensor * dst, const struct ggml_tensor * shape, const struct ggml_tensor * x, int ith, int nth, void * userdata) {
    ((void)(shape));
    const int flags = ((int)(((intptr_t)(userdata))));
    const int do_rot = (flags & 1);
    const int need_hmodes = ((flags & 2) == 0);
    const int64_t n_cols = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const size_t stride = ptlf_m7_packed_stride(((size_t)(n_cols)));
    const int64_t t0 = ((n_tokens * ith) / nth);
    const int64_t t1 = ((n_tokens * (ith + 1)) / nth);
    for (int64_t t = t0; (t < t1); (++t)) {
        uint8_t * base = (((uint8_t *)(dst->data)) + (((size_t)(t)) * stride));
        ptlf_m8_pack_tok_buf(base, (((const uint16_t *)(x->data)) + (((size_t)(t)) * n_cols)), ((size_t)(n_cols)), do_rot, need_hmodes);
    }
}
static inline struct ggml_tensor * ptlf_graph_pack_m7_ex(struct ggml_context * ctx, struct ggml_tensor * x, int do_rot, int need_hmodes) {
    ptlf_graph_check(x);
    size_t stride = ptlf_m7_packed_stride(((size_t)(x->ne[0])));
    struct ggml_tensor * shape = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, ((int64_t)(stride)), x->ne[1]);
    const int flags = ((do_rot ? 1 : 0) | (need_hmodes ? 0 : 2));
    return ggml_map_custom2(ctx, shape, x, ptlf_graph_pack_m7_op, GGML_N_TASKS_MAX, ((void *)(((intptr_t)(flags)))));
}
static inline struct ggml_tensor * ptlf_graph_pack_m7(struct ggml_context * ctx, struct ggml_tensor * x) {
    return ptlf_graph_pack_m7_ex(ctx, x, 1, 1);
}
static inline struct ggml_tensor * ptlf_graph_of_rot_m7(struct ggml_context * ctx, struct ggml_tensor * x_rot) {
    return ptlf_graph_pack_m7_ex(ctx, x_rot, 0, 1);
}
static inline uint16_t ptlf_corr_row_p16(
        const ptlf_quant_tensor_t * W, size_t rr,
        int32_t r_sT_off, int32_t r_srms_off,
        const int16_t * hxi16, const uint16_t * hxsc) {
    if (!W->corr_i8 || !hxi16 || !hxsc) {
        return 0;
    }
    const uint16_t r_sr = p16_code_r(W->row_scales[rr]);
    if (r_sr == 0) {
        return 0;
    }
    const int32_t r_sr_off = (int32_t)r_sr - PTLF_BIAS16;
    const int32_t corr_off = ptlf_ext_m_corr_r_off();
    const int ck = (W->corr_k > 0) ? W->corr_k : 1;
    uint16_t acc_c = 0;
    for (int cj = 0; cj < ck; ++cj) {
        const size_t slot = rr * (size_t)ck + (size_t)cj;
        const uint16_t r_cs = p16_code_r(W->corr_scales[slot]);
        if (r_cs == 0) continue;
        const size_t cm = (size_t)W->corr_modes[slot];
        const uint16_t r_xs = p16_code_r(hxsc[cm]);
        if (r_xs == 0) continue;
        const int32_t raw_dot = ptlf_dot32_i16_i8_raw_simd(hxi16 + cm * 32, W->corr_i8 + slot * 32);
        if (raw_dot == 0) continue;
        const int32_t r_bias_c = r_sT_off + r_srms_off + r_sr_off
                               + ((int32_t)r_cs - PTLF_BIAS16)
                               + ((int32_t)r_xs - PTLF_BIAS16) + corr_off;
        acc_c = p16_add(acc_c, ptlf_m_q8_encode_hsum(raw_dot, r_bias_c, 0));
    }
    return acc_c;
}

static inline uint16_t ptlf_gemm_row1_q8(
        const ptlf_quant_tensor_t * W, size_t rr, int sh_chunk,
        uint16_t r_sT, int32_t r_sT_off,
        int has_srms, uint16_t r_srms, int32_t r_srms_off,
        const uint8_t * base, size_t nb, size_t nb_pow2) {
    if (r_sT == 0 || (has_srms && r_srms == 0) || p16_code_r(W->row_scales[rr]) == 0) {
        return 0;
    }
    const uint16_t tok_nz = ptlf_m8_tok_nz_c(base, nb);
    if (!tok_nz) {
        return 0;
    }
    const int16_t tok_q = ptlf_m8_tok_q_c(base, nb);
    const int16_t * xrel = ptlf_m8_tok_rel_c(base, nb);
    const size_t blk0 = (rr < W->n_rows4)
        ? ((((rr >> 2) * nb) * 4) + (rr & 3))
        : (W->n_rows4 * nb + (rr - W->n_rows4) * nb);
    const size_t blk_stride = (rr < W->n_rows4) ? 4u : 1u;
    const size_t wpb = (size_t)ptlf_ext_m_poly_words_per_blk((int32_t)W->bpw);
    int32_t hsum = 0;
    if (W->q_u32 == NULL) {
        const size_t r0 = rr & ~(size_t)3u;
        const size_t t_blk = r0 * nb;
        int32_t h4[4] = {0, 0, 0, 0};
        if (W->swar2_i16 != NULL) {
            ptlf_q8_tile4x1_swar2_i16_simd(h4, W->bpw, W->swar2_i16 + (r0 / 4u) * nb * 64u, W->w_rel + t_blk, ptlf_m8_tok_i8_c(base, nb), xrel, nb, sh_chunk);
        } else if (W->swar2_i32 != NULL) {
            ptlf_q8_tile4x1_swar2_m5_simd(h4, W->swar2_i32 + (r0 / 4u) * nb * 64u, W->w_rel + t_blk, ptlf_m8_tok_i8_c(base, nb), xrel, nb, sh_chunk);
        } else if (W->raw_i8 != NULL) {
            ptlf_q8_tile4x1_raw_i8_simd(h4, W->raw_i8 + (r0 / 4u) * nb * 128u, W->w_rel + t_blk, ptlf_m8_tok_i8_c(base, nb), xrel, nb, sh_chunk);
        } else if (W->raw_i16 != NULL) {
            ptlf_q8_tile4x1_raw_i16_simd(h4, W->bpw, W->raw_i16 + (r0 / 4u) * nb * 128u, W->w_rel + t_blk, ptlf_m8_tok_i16_c(base), xrel, nb, sh_chunk);
        }
        hsum = h4[rr & 3u];
    } else if (W->bpw >= 9) {
        hsum = ptlf_q8_row1_poly_i16_simd(
            W->bpw, W->q_u32 + blk0 * wpb, W->w_rel + blk0, blk_stride,
            ptlf_m8_tok_i16_c(base), xrel, nb, sh_chunk);
    } else {
        hsum = ptlf_q8_row1_poly_i8_simd(
            W->bpw, W->q_u32 + blk0 * wpb, W->w_rel + blk0, blk_stride,
            ptlf_m8_tok_i8_c(base, nb), xrel, nb, sh_chunk);
    }
    const int32_t r_bias = W->row_r_bias[rr] + r_sT_off + r_srms_off + ((int32_t)tok_q) * 256;
    uint16_t val = ptlf_m_q8_encode_hsum(hsum, r_bias, sh_chunk + 3);
    if (W->corr_i8 != NULL) {
        val = p16_add(val, ptlf_corr_row_p16(
            W, rr, r_sT_off, r_srms_off,
            ptlf_m8_tok_hxi16_c(base, nb), ptlf_m8_tok_hxscales_c(base, nb, nb_pow2)));
    }
    return val;
}

static inline void ptlf_gemm_tile4x1_q8(
        uint16_t out4[4], const ptlf_quant_tensor_t * W, size_t r, int sh_chunk,
        uint16_t r_sT, int32_t r_sT_off,
        int has_srms, uint16_t r_srms, int32_t r_srms_off,
        const uint8_t * base, size_t nb, size_t nb_pow2) {
    if (r_sT == 0 || (has_srms && r_srms == 0) || !ptlf_m8_tok_nz_c(base, nb)) {
        out4[0] = 0; out4[1] = 0; out4[2] = 0; out4[3] = 0;
        return;
    }
    const int16_t tok_q = ptlf_m8_tok_q_c(base, nb);
    const int16_t * xrel = ptlf_m8_tok_rel_c(base, nb);
    const size_t tile_blk = r * nb;
    const size_t wpb = (size_t)ptlf_ext_m_poly_words_per_blk((int32_t)W->bpw);
    int32_t hsum4[4];
    if (W->swar2_i16 != NULL) {
        ptlf_q8_tile4x1_swar2_i16_simd(
            hsum4, W->bpw, W->swar2_i16 + (r / 4u) * nb * 64u, W->w_rel + tile_blk,
            ptlf_m8_tok_i8_c(base, nb), xrel, nb, sh_chunk);
    } else if (W->swar2_i32 != NULL) {
        ptlf_q8_tile4x1_swar2_m5_simd(
            hsum4, W->swar2_i32 + (r / 4u) * nb * 64u, W->w_rel + tile_blk,
            ptlf_m8_tok_i8_c(base, nb), xrel, nb, sh_chunk);
    } else if (W->raw_i8 != NULL) {
        ptlf_q8_tile4x1_raw_i8_simd(
            hsum4, W->raw_i8 + (r / 4u) * nb * 128u, W->w_rel + tile_blk,
            ptlf_m8_tok_i8_c(base, nb), xrel, nb, sh_chunk);
    } else if (W->raw_i16 != NULL) {
        ptlf_q8_tile4x1_raw_i16_simd(
            hsum4, W->bpw, W->raw_i16 + (r / 4u) * nb * 128u, W->w_rel + tile_blk,
            ptlf_m8_tok_i16_c(base), xrel, nb, sh_chunk);
    } else if (W->bpw >= 9) {
        ptlf_q8_tile4x1_poly_i16_simd(
            hsum4, W->bpw, W->q_u32 + tile_blk * wpb, W->w_rel + tile_blk,
            ptlf_m8_tok_i16_c(base), xrel, nb, sh_chunk);
    } else {
        ptlf_q8_tile4x1_poly_i8_simd(
            hsum4, W->bpw, W->q_u32 + tile_blk * wpb, W->w_rel + tile_blk,
            ptlf_m8_tok_i8_c(base, nb), xrel, nb, sh_chunk);
    }
    const int32_t base_off = r_sT_off + r_srms_off + ((int32_t)tok_q) * 256;
    const int sh_tot = sh_chunk + 3;
    const int16_t * hxi16 = W->corr_i8 ? ptlf_m8_tok_hxi16_c(base, nb) : NULL;
    const uint16_t * hxsc = W->corr_i8 ? ptlf_m8_tok_hxscales_c(base, nb, nb_pow2) : NULL;
    for (int ri = 0; ri < 4; ++ri) {
        const size_t rr = r + (size_t)ri;
        uint16_t v = ptlf_m_q8_encode_hsum(hsum4[ri], W->row_r_bias[rr] + base_off, sh_tot);
        if (W->corr_i8 != NULL) {
            v = p16_add(v, ptlf_corr_row_p16(W, rr, r_sT_off, r_srms_off, hxi16, hxsc));
        }
        out4[ri] = v;
    }
}

static inline void ptlf_gemm_tile4x2_q8(
        uint16_t out_pair[2][4], const ptlf_quant_tensor_t * W, size_t r, int sh_chunk,
        uint16_t r_sT, int32_t r_sT_off,
        int has_srms, uint16_t r_srms0, int32_t r_srms0_off, uint16_t r_srms1, int32_t r_srms1_off,
        const uint8_t * base0, const uint8_t * base1, size_t nb, size_t nb_pow2) {
    const uint16_t nz0 = (r_sT != 0 && (!has_srms || r_srms0 != 0)) ? ptlf_m8_tok_nz_c(base0, nb) : 0;
    const uint16_t nz1 = (r_sT != 0 && (!has_srms || r_srms1 != 0)) ? ptlf_m8_tok_nz_c(base1, nb) : 0;
    if (!nz0 && !nz1) {
        memset(out_pair, 0, sizeof(uint16_t) * 8);
        return;
    }
    if (!nz1) {
        ptlf_gemm_tile4x1_q8(out_pair[0], W, r, sh_chunk, r_sT, r_sT_off, has_srms, r_srms0, r_srms0_off, base0, nb, nb_pow2);
        out_pair[1][0] = 0; out_pair[1][1] = 0; out_pair[1][2] = 0; out_pair[1][3] = 0;
        return;
    }
    if (!nz0) {
        out_pair[0][0] = 0; out_pair[0][1] = 0; out_pair[0][2] = 0; out_pair[0][3] = 0;
        ptlf_gemm_tile4x1_q8(out_pair[1], W, r, sh_chunk, r_sT, r_sT_off, has_srms, r_srms1, r_srms1_off, base1, nb, nb_pow2);
        return;
    }
    const size_t tile_blk = r * nb;
    const size_t wpb = (size_t)ptlf_ext_m_poly_words_per_blk((int32_t)W->bpw);
    int32_t hsum[2][4];
    if (W->swar2_i16 != NULL) {
        ptlf_q8_tile4x2_swar2_i16_simd(
            hsum, W->bpw, W->swar2_i16 + (r / 4u) * nb * 64u, W->w_rel + tile_blk,
            ptlf_m8_tok_i8_c(base0, nb), ptlf_m8_tok_rel_c(base0, nb),
            ptlf_m8_tok_i8_c(base1, nb), ptlf_m8_tok_rel_c(base1, nb),
            nb, sh_chunk);
    } else if (W->swar2_i32 != NULL) {
        ptlf_q8_tile4x2_swar2_m5_simd(
            hsum, W->swar2_i32 + (r / 4u) * nb * 64u, W->w_rel + tile_blk,
            ptlf_m8_tok_i8_c(base0, nb), ptlf_m8_tok_rel_c(base0, nb),
            ptlf_m8_tok_i8_c(base1, nb), ptlf_m8_tok_rel_c(base1, nb),
            nb, sh_chunk);
    } else if (W->raw_i8 != NULL) {
        ptlf_q8_tile4x2_raw_i8_simd(
            hsum, W->raw_i8 + (r / 4u) * nb * 128u, W->w_rel + tile_blk,
            ptlf_m8_tok_i8_c(base0, nb), ptlf_m8_tok_rel_c(base0, nb),
            ptlf_m8_tok_i8_c(base1, nb), ptlf_m8_tok_rel_c(base1, nb),
            nb, sh_chunk);
    } else if (W->raw_i16 != NULL) {
        ptlf_q8_tile4x2_raw_i16_simd(
            hsum, W->bpw, W->raw_i16 + (r / 4u) * nb * 128u, W->w_rel + tile_blk,
            ptlf_m8_tok_i16_c(base0), ptlf_m8_tok_rel_c(base0, nb),
            ptlf_m8_tok_i16_c(base1), ptlf_m8_tok_rel_c(base1, nb),
            nb, sh_chunk);
    } else if (W->bpw >= 9) {
        ptlf_q8_tile4x2_poly_i16_simd(
            hsum, W->bpw, W->q_u32 + tile_blk * wpb, W->w_rel + tile_blk,
            ptlf_m8_tok_i16_c(base0), ptlf_m8_tok_rel_c(base0, nb),
            ptlf_m8_tok_i16_c(base1), ptlf_m8_tok_rel_c(base1, nb),
            nb, sh_chunk);
    } else {
        ptlf_q8_tile4x2_poly_i8_simd(
            hsum, W->bpw, W->q_u32 + tile_blk * wpb, W->w_rel + tile_blk,
            ptlf_m8_tok_i8_c(base0, nb), ptlf_m8_tok_rel_c(base0, nb),
            ptlf_m8_tok_i8_c(base1, nb), ptlf_m8_tok_rel_c(base1, nb),
            nb, sh_chunk);
    }
    const int32_t off0 = r_sT_off + r_srms0_off + ((int32_t)ptlf_m8_tok_q_c(base0, nb)) * 256;
    const int32_t off1 = r_sT_off + r_srms1_off + ((int32_t)ptlf_m8_tok_q_c(base1, nb)) * 256;
    const int sh_tot = sh_chunk + 3;
    const int16_t * hxi0 = W->corr_i8 ? ptlf_m8_tok_hxi16_c(base0, nb) : NULL;
    const uint16_t * hxs0 = W->corr_i8 ? ptlf_m8_tok_hxscales_c(base0, nb, nb_pow2) : NULL;
    const int16_t * hxi1 = W->corr_i8 ? ptlf_m8_tok_hxi16_c(base1, nb) : NULL;
    const uint16_t * hxs1 = W->corr_i8 ? ptlf_m8_tok_hxscales_c(base1, nb, nb_pow2) : NULL;
    for (int ri = 0; ri < 4; ++ri) {
        const size_t rr = r + (size_t)ri;
        const int32_t wrb = W->row_r_bias[rr];
        uint16_t v0 = ptlf_m_q8_encode_hsum(hsum[0][ri], wrb + off0, sh_tot);
        uint16_t v1 = ptlf_m_q8_encode_hsum(hsum[1][ri], wrb + off1, sh_tot);
        if (W->corr_i8 != NULL) {
            v0 = p16_add(v0, ptlf_corr_row_p16(W, rr, r_sT_off, r_srms0_off, hxi0, hxs0));
            v1 = p16_add(v1, ptlf_corr_row_p16(W, rr, r_sT_off, r_srms1_off, hxi1, hxs1));
        }
        out_pair[0][ri] = v0;
        out_pair[1][ri] = v1;
    }
}

static inline void ptlf_gemm_tile4x1_raw_q8(
        uint16_t out4[4], const ptlf_quant_tensor_t * W, size_t r, const void * w_unp,
        int sh_chunk, uint16_t r_sT, int32_t r_sT_off,
        int has_srms, uint16_t r_srms, int32_t r_srms_off,
        const uint8_t * base, size_t nb, size_t nb_pow2) {
    if (r_sT == 0 || (has_srms && r_srms == 0) || !ptlf_m8_tok_nz_c(base, nb)) {
        out4[0] = 0; out4[1] = 0; out4[2] = 0; out4[3] = 0;
        return;
    }
    const int16_t tok_q = ptlf_m8_tok_q_c(base, nb);
    const int16_t * xrel = ptlf_m8_tok_rel_c(base, nb);
    const size_t tile_blk = r * nb;
    int32_t hsum4[4];
    if (W->bpw >= 9) {
        ptlf_q8_tile4x1_raw_i16_simd(
            hsum4, W->bpw, (const int16_t *)w_unp, W->w_rel + tile_blk,
            ptlf_m8_tok_i16_c(base), xrel, nb, sh_chunk);
    } else {
        ptlf_q8_tile4x1_raw_i8_simd(
            hsum4, (const int8_t *)w_unp, W->w_rel + tile_blk,
            ptlf_m8_tok_i8_c(base, nb), xrel, nb, sh_chunk);
    }
    const int32_t base_off = r_sT_off + r_srms_off + ((int32_t)tok_q) * 256;
    const int sh_tot = sh_chunk + 3;
    const int16_t * hxi16 = W->corr_i8 ? ptlf_m8_tok_hxi16_c(base, nb) : NULL;
    const uint16_t * hxsc = W->corr_i8 ? ptlf_m8_tok_hxscales_c(base, nb, nb_pow2) : NULL;
    for (int ri = 0; ri < 4; ++ri) {
        const size_t rr = r + (size_t)ri;
        uint16_t v = ptlf_m_q8_encode_hsum(hsum4[ri], W->row_r_bias[rr] + base_off, sh_tot);
        if (W->corr_i8 != NULL) {
            v = p16_add(v, ptlf_corr_row_p16(W, rr, r_sT_off, r_srms_off, hxi16, hxsc));
        }
        out4[ri] = v;
    }
}

static inline void ptlf_gemm_tile4x2_raw_q8(
        uint16_t out_pair[2][4], const ptlf_quant_tensor_t * W, size_t r, const void * w_unp,
        int sh_chunk, uint16_t r_sT, int32_t r_sT_off,
        int has_srms, uint16_t r_srms0, int32_t r_srms0_off, uint16_t r_srms1, int32_t r_srms1_off,
        const uint8_t * base0, const uint8_t * base1, size_t nb, size_t nb_pow2) {
    const uint16_t nz0 = (r_sT != 0 && (!has_srms || r_srms0 != 0)) ? ptlf_m8_tok_nz_c(base0, nb) : 0;
    const uint16_t nz1 = (r_sT != 0 && (!has_srms || r_srms1 != 0)) ? ptlf_m8_tok_nz_c(base1, nb) : 0;
    if (!nz0 && !nz1) {
        memset(out_pair, 0, sizeof(uint16_t) * 8);
        return;
    }
    if (!nz1) {
        ptlf_gemm_tile4x1_raw_q8(out_pair[0], W, r, w_unp, sh_chunk, r_sT, r_sT_off, has_srms, r_srms0, r_srms0_off, base0, nb, nb_pow2);
        out_pair[1][0] = 0; out_pair[1][1] = 0; out_pair[1][2] = 0; out_pair[1][3] = 0;
        return;
    }
    if (!nz0) {
        out_pair[0][0] = 0; out_pair[0][1] = 0; out_pair[0][2] = 0; out_pair[0][3] = 0;
        ptlf_gemm_tile4x1_raw_q8(out_pair[1], W, r, w_unp, sh_chunk, r_sT, r_sT_off, has_srms, r_srms1, r_srms1_off, base1, nb, nb_pow2);
        return;
    }
    const size_t tile_blk = r * nb;
    int32_t hsum[2][4];
    if (W->bpw >= 9) {
        ptlf_q8_tile4x2_raw_i16_simd(
            hsum, W->bpw, (const int16_t *)w_unp, W->w_rel + tile_blk,
            ptlf_m8_tok_i16_c(base0), ptlf_m8_tok_rel_c(base0, nb),
            ptlf_m8_tok_i16_c(base1), ptlf_m8_tok_rel_c(base1, nb),
            nb, sh_chunk);
    } else {
        ptlf_q8_tile4x2_raw_i8_simd(
            hsum, (const int8_t *)w_unp, W->w_rel + tile_blk,
            ptlf_m8_tok_i8_c(base0, nb), ptlf_m8_tok_rel_c(base0, nb),
            ptlf_m8_tok_i8_c(base1, nb), ptlf_m8_tok_rel_c(base1, nb),
            nb, sh_chunk);
    }
    const int32_t off0 = r_sT_off + r_srms0_off + ((int32_t)ptlf_m8_tok_q_c(base0, nb)) * 256;
    const int32_t off1 = r_sT_off + r_srms1_off + ((int32_t)ptlf_m8_tok_q_c(base1, nb)) * 256;
    const int sh_tot = sh_chunk + 3;
    const int16_t * hxi0 = W->corr_i8 ? ptlf_m8_tok_hxi16_c(base0, nb) : NULL;
    const uint16_t * hxs0 = W->corr_i8 ? ptlf_m8_tok_hxscales_c(base0, nb, nb_pow2) : NULL;
    const int16_t * hxi1 = W->corr_i8 ? ptlf_m8_tok_hxi16_c(base1, nb) : NULL;
    const uint16_t * hxs1 = W->corr_i8 ? ptlf_m8_tok_hxscales_c(base1, nb, nb_pow2) : NULL;
    for (int ri = 0; ri < 4; ++ri) {
        const size_t rr = r + (size_t)ri;
        const int32_t wrb = W->row_r_bias[rr];
        uint16_t v0 = ptlf_m_q8_encode_hsum(hsum[0][ri], wrb + off0, sh_tot);
        uint16_t v1 = ptlf_m_q8_encode_hsum(hsum[1][ri], wrb + off1, sh_tot);
        if (W->corr_i8 != NULL) {
            v0 = p16_add(v0, ptlf_corr_row_p16(W, rr, r_sT_off, r_srms0_off, hxi0, hxs0));
            v1 = p16_add(v1, ptlf_corr_row_p16(W, rr, r_sT_off, r_srms1_off, hxi1, hxs1));
        }
        out_pair[0][ri] = v0;
        out_pair[1][ri] = v1;
    }
}

/* ptlf_thread_row_bounds_4/16 and ptlf_amx_pack_act16/1 defined in ELF64 .o */

/* Graph Op 4: Multi-threaded repacked q8-style GEMM/GEMV over m10 / m8..m2 weights and m8 chain */
static inline void ptlf_gemm_raw_buf_core(
        uint16_t * dst_p16, const ptlf_quant_tensor_t * W,
        const uint8_t * x_buf, size_t stride, const uint16_t * s_rms,
        int64_t n_tokens, int ith, int nth) {
    const size_t n_rows = W->n_rows;
    const size_t nb = W->n_blocks_per_row;
    const size_t nb_pow2 = W->nb_pow2 ? W->nb_pow2 : ptlf_nb_pow2(nb, NULL);
    const int sh_chunk = (int)ptlf_ext_m_q8_chunk_shift((int32_t)W->bpw, (int32_t)nb);
    const uint16_t r_sT = p16_code_r(W->s_T);
    const int32_t r_sT_off = (int32_t)r_sT - PTLF_BIAS16;
    const int has_srms = (s_rms != NULL);
    const int32_t isa_id = ptlf_isa_active_id();
    const int64_t blk_m = (int64_t)ptlf_ext_ptlf_infer_block_m((int32_t)W->bpw, isa_id);
    const size_t  blk_n = (size_t)ptlf_ext_ptlf_infer_block_n((int32_t)W->bpw, isa_id);
    size_t r0 = 0, r1 = 0;
    const int use_m2_bp_tg = (W->bpw == 2 && W->m2_bp != NULL && n_tokens < 16);
    if (!use_m2_bp_tg && W->amx_b != NULL) {
        ptlf_thread_row_bounds_16(n_rows, ith, nth, &r0, &r1);
    } else {
        ptlf_thread_row_bounds_4(n_rows, ith, nth, &r0, &r1);
    }
    size_t r = r0;
    while (r < r1 && (r & 3u) != 0u) {
        for (int64_t t = 0; t < n_tokens; ++t) {
            const uint16_t rs0 = has_srms ? p16_code_r(s_rms[t]) : PTLF_ONE16;
            dst_p16[(size_t)t * n_rows + r] = ptlf_gemm_row1_q8(
                W, r, sh_chunk, r_sT, r_sT_off, has_srms, rs0, (int32_t)rs0 - PTLF_BIAS16,
                x_buf + (size_t)t * stride, nb, nb_pow2);
        }
        ++r;
    }
    if (use_m2_bp_tg && r + 4u <= r1 && r + 4u <= W->n_rows4) {
        const int sh_tot = sh_chunk + 3;
        for (; r + 4u <= r1 && r + 4u <= W->n_rows4; r += 4u) {
            const uint32_t * bp_tile = W->m2_bp + (r / 4u) * nb * 12u;
            const int16_t * wrel_tile = W->w_rel + r * nb;
            for (int64_t t = 0; t < n_tokens; ++t) {
                const uint8_t * base = x_buf + (size_t)t * stride;
                const uint16_t rs0 = has_srms ? p16_code_r(s_rms[t]) : PTLF_ONE16;
                uint16_t * dst_m = dst_p16 + (size_t)t * n_rows + r;
                if (r_sT == 0 || (has_srms && rs0 == 0) || !ptlf_m8_tok_nz_c(base, nb)) {
                    memset(dst_m, 0, 4u * sizeof(uint16_t));
                    continue;
                }
                const int32_t rsm_off = (int32_t)rs0 - PTLF_BIAS16;
                const int32_t base_off = r_sT_off + rsm_off + ((int32_t)ptlf_m8_tok_q_c(base, nb)) * 256;
                int32_t hsum4[4];
                ptlf_isa_m2_bitnet_gemv_4x1(hsum4, bp_tile, wrel_tile, ptlf_m8_tok_i8_c(base, nb), ptlf_m8_tok_rel_c(base, nb), nb, sh_chunk);
                const int16_t * hxi16 = W->corr_i8 ? ptlf_m8_tok_hxi16_c(base, nb) : NULL;
                const uint16_t * hxsc = W->corr_i8 ? ptlf_m8_tok_hxscales_c(base, nb, nb_pow2) : NULL;
                for (int ri = 0; ri < 4; ++ri) {
                    const size_t rr = r + (size_t)ri;
                    uint16_t v = ptlf_m_q8_encode_hsum(hsum4[ri], W->row_r_bias[rr] + base_off, sh_tot);
                    if (W->corr_i8 != NULL) v = p16_add(v, ptlf_corr_row_p16(W, rr, r_sT_off, rsm_off, hxi16, hxsc));
                    dst_m[ri] = v;
                }
            }
        }
    }
    if (!use_m2_bp_tg && W->amx_b != NULL && (r & 15u) == 0u) {
        size_t r_amx_end = (r1 < W->n_rows16) ? r1 : W->n_rows16;
        r_amx_end = (r_amx_end / 16u) * 16u;
        if (r + 16u <= r_amx_end) {
            const int sh_tot = sh_chunk + 3;
            const int64_t t_amx_end = (ptlf_isa_amx_available() && n_tokens >= 16) ? ((n_tokens / 16) * 16) : 0;
            int ok_amx = 1;
            if (t_amx_end > 0) {
                const int64_t amx_blk_m = (blk_m >= 16) ? ((blk_m / 16) * 16) : 16;
                const size_t max_mp = (size_t)(amx_blk_m / 16);
                uint8_t * a_u8    = (uint8_t *)malloc(max_mp * nb * 512u);
                int16_t * a_rel16 = (int16_t *)malloc(max_mp * nb * 16u * sizeof(int16_t));
                uint16_t * t_nz_all     = (uint16_t *)malloc(max_mp * 16u * sizeof(uint16_t));
                int32_t  * t_q256_all   = (int32_t  *)malloc(max_mp * 16u * sizeof(int32_t));
                int32_t  * t_rsmoff_all = (int32_t  *)malloc(max_mp * 16u * sizeof(int32_t));
                if (a_u8 && a_rel16 && t_nz_all && t_q256_all && t_rsmoff_all) {
                    for (int64_t t_blk = 0; t_blk < t_amx_end; t_blk += amx_blk_m) {
                        const int64_t t_end = (t_blk + amx_blk_m < t_amx_end) ? (t_blk + amx_blk_m) : t_amx_end;
                        const size_t n_mp = (size_t)((t_end - t_blk) / 16);
                        for (size_t mp = 0; mp < n_mp; ++mp) {
                            ptlf_amx_pack_act16(
                                a_u8 + mp * nb * 512u, a_rel16 + mp * nb * 16u,
                                t_nz_all + mp * 16u, t_q256_all + mp * 16u, t_rsmoff_all + mp * 16u,
                                x_buf, stride, s_rms, has_srms, nb, t_blk + (int64_t)(mp * 16u));
                        }
                        int32_t hsum16[16][16];
                        for (size_t rr = r; rr + 16u <= r_amx_end; rr += 16u) {
                            const size_t p = rr / 16u;
                            const int8_t  * wb  = W->amx_b + p * nb * 512u;
                            const int32_t * ws  = W->amx_wsum128 + p * nb * 16u;
                            const int16_t * wr  = W->amx_wrel + p * nb * 16u;
                            for (size_t mp = 0; mp < n_mp; ++mp) {
                                const int64_t t = t_blk + (int64_t)(mp * 16u);
                                const uint16_t * t_nz = t_nz_all + mp * 16u;
                                const int32_t  * t_q256 = t_q256_all + mp * 16u;
                                const int32_t  * t_rsm_off = t_rsmoff_all + mp * 16u;
                                ptlf_isa_amx_gemm_16x16(hsum16, a_u8 + mp * nb * 512u, a_rel16 + mp * nb * 16u, wb, ws, wr, nb, sh_chunk);
                                for (int m = 0; m < 16; ++m) {
                                    uint16_t * dst_m = dst_p16 + (size_t)(t + m) * n_rows + rr;
                                    if (!t_nz[m] || r_sT == 0) {
                                        memset(dst_m, 0, 16u * sizeof(uint16_t));
                                        continue;
                                    }
                                    const uint8_t * base_m = x_buf + (size_t)(t + m) * stride;
                                    const int32_t rsm_off = t_rsm_off[m];
                                    const int16_t * hxi = W->corr_i8 ? ptlf_m8_tok_hxi16_c(base_m, nb) : NULL;
                                    const uint16_t * hxs = W->corr_i8 ? ptlf_m8_tok_hxscales_c(base_m, nb, nb_pow2) : NULL;
                                    for (int n = 0; n < 16; ++n) {
                                        const size_t r_row = rr + (size_t)n;
                                        uint16_t v = ptlf_m_q8_encode_hsum(hsum16[m][n], W->row_r_bias[r_row] + t_q256[m] + r_sT_off + rsm_off, sh_tot);
                                        if (W->corr_i8 != NULL) {
                                            v = p16_add(v, ptlf_corr_row_p16(W, r_row, r_sT_off, rsm_off, hxi, hxs));
                                        }
                                        dst_m[n] = v;
                                    }
                                }
                            }
                        }
                    }
                } else {
                    ok_amx = 0;
                }
                free(t_rsmoff_all); free(t_q256_all); free(t_nz_all);
                free(a_rel16); free(a_u8);
            }
            if (ok_amx && t_amx_end < n_tokens) {
                uint8_t a1_stk[8192];
                int16_t ar1_stk[256];
                uint8_t * a1_heap  = (nb > 256u) ? (uint8_t *)malloc(nb * 32u) : NULL;
                int16_t * ar1_heap = (nb > 256u) ? (int16_t *)malloc(nb * sizeof(int16_t)) : NULL;
                uint8_t * a1_u8  = a1_heap  ? a1_heap  : a1_stk;
                int16_t * a1_rel = ar1_heap ? ar1_heap : ar1_stk;
                if (nb <= 256u || (a1_heap && ar1_heap)) {
                    for (int64_t tt = t_amx_end; tt < n_tokens; ++tt) {
                        uint16_t nz = 0;
                        int32_t q256 = 0, rsm_off = 0;
                        ptlf_amx_pack_act1(a1_u8, a1_rel, &nz, &q256, &rsm_off, x_buf, stride, s_rms, has_srms, nb, tt);
                        if (!nz || r_sT == 0) {
                            memset(dst_p16 + (size_t)tt * n_rows + r, 0, (r_amx_end - r) * sizeof(uint16_t));
                            continue;
                        }
                        const uint8_t * base_m = x_buf + (size_t)tt * stride;
                        const int16_t * hxi = W->corr_i8 ? ptlf_m8_tok_hxi16_c(base_m, nb) : NULL;
                        const uint16_t * hxs = W->corr_i8 ? ptlf_m8_tok_hxscales_c(base_m, nb, nb_pow2) : NULL;
                        for (size_t rr = r; rr + 16u <= r_amx_end; rr += 16u) {
                            const size_t p = rr / 16u;
                            int32_t hsum16[16];
                            ptlf_isa_amx_gemv_16x1(hsum16, a1_u8, a1_rel, W->amx_b + p * nb * 512u, W->amx_wsum128 + p * nb * 16u, W->amx_wrel + p * nb * 16u, nb, sh_chunk);
                            uint16_t * dst_m = dst_p16 + (size_t)tt * n_rows + rr;
                            for (int n = 0; n < 16; ++n) {
                                const size_t r_row = rr + (size_t)n;
                                uint16_t v = ptlf_m_q8_encode_hsum(hsum16[n], W->row_r_bias[r_row] + q256 + r_sT_off + rsm_off, sh_tot);
                                if (W->corr_i8 != NULL) {
                                    v = p16_add(v, ptlf_corr_row_p16(W, r_row, r_sT_off, rsm_off, hxi, hxs));
                                }
                                dst_m[n] = v;
                            }
                        }
                    }
                } else {
                    ok_amx = 0;
                }
                free(ar1_heap); free(a1_heap);
            }
            if (ok_amx) r = r_amx_end;
        }
    }
    if (W->bpw >= 9 && W->raw_i16 != NULL && r + 4u <= r1 && r + 4u <= W->n_rows4) {
        const size_t r_lim = (r1 < W->n_rows4) ? r1 : W->n_rows4;
        while (r + 4u <= r_lim) {
            const size_t rem_r = ((r_lim - r) & ~(size_t)3u);
            const size_t r_blk_end = r + ((blk_n < rem_r) ? blk_n : rem_r);
            for (int64_t t_blk = 0; t_blk < n_tokens; t_blk += blk_m) {
                const int64_t t_end = (t_blk + blk_m < n_tokens) ? (t_blk + blk_m) : n_tokens;
                for (size_t rr = r; rr + 4u <= r_blk_end; rr += 4u) {
                    const void * w_unp = (const void *)(W->raw_i16 + (rr / 4u) * nb * 128u);
                    int64_t t = t_blk;
                    for (; t + 2 <= t_end; t += 2) {
                        const uint16_t rs0 = has_srms ? p16_code_r(s_rms[t])     : PTLF_ONE16;
                        const uint16_t rs1 = has_srms ? p16_code_r(s_rms[t + 1]) : PTLF_ONE16;
                        uint16_t out_pair[2][4];
                        ptlf_gemm_tile4x2_raw_q8(
                            out_pair, W, rr, w_unp, sh_chunk, r_sT, r_sT_off,
                            has_srms, rs0, (int32_t)rs0 - PTLF_BIAS16, rs1, (int32_t)rs1 - PTLF_BIAS16,
                            x_buf + (size_t)t * stride, x_buf + (size_t)(t + 1) * stride, nb, nb_pow2);
                        memcpy(dst_p16 + (size_t)t * n_rows + rr,       out_pair[0], 4 * sizeof(uint16_t));
                        memcpy(dst_p16 + (size_t)(t + 1) * n_rows + rr, out_pair[1], 4 * sizeof(uint16_t));
                    }
                    for (; t < t_end; ++t) {
                        const uint16_t rs0 = has_srms ? p16_code_r(s_rms[t]) : PTLF_ONE16;
                        uint16_t out4[4];
                        ptlf_gemm_tile4x1_raw_q8(
                            out4, W, rr, w_unp, sh_chunk, r_sT, r_sT_off,
                            has_srms, rs0, (int32_t)rs0 - PTLF_BIAS16,
                            x_buf + (size_t)t * stride, nb, nb_pow2);
                        memcpy(dst_p16 + (size_t)t * n_rows + rr, out4, 4 * sizeof(uint16_t));
                    }
                }
            }
            r = r_blk_end;
        }
    } else if (W->q_u32 != NULL && n_tokens > 2 && r + 4u <= r1 && r + 4u <= W->n_rows4) {
        const size_t elem_sz = (W->bpw >= 9) ? sizeof(int16_t) : sizeof(int8_t);
        const size_t unp_bytes = nb * 128u * elem_sz;
        int16_t w_stk[16384];
        void * w_heap = (unp_bytes > sizeof(w_stk)) ? malloc(unp_bytes) : NULL;
        void * w_unp  = w_heap ? w_heap : (void *)w_stk;
        const size_t wpb = (size_t)ptlf_ext_m_poly_words_per_blk((int32_t)W->bpw);
        for (; r + 4u <= r1 && r + 4u <= W->n_rows4; r += 4u) {
            const uint32_t * wu32_tile = W->q_u32 + (r * nb) * wpb;
            if (W->bpw >= 9) ptlf_unpack_tile4_poly_m9_i16((int16_t *)w_unp, wu32_tile, nb);
            else             ptlf_unpack_tile4_poly_i8((int8_t *)w_unp, wu32_tile, nb, W->bpw);
            int64_t t = 0;
            for (; t + 2 <= n_tokens; t += 2) {
                const uint16_t rs0 = has_srms ? p16_code_r(s_rms[t])     : PTLF_ONE16;
                const uint16_t rs1 = has_srms ? p16_code_r(s_rms[t + 1]) : PTLF_ONE16;
                uint16_t out_pair[2][4];
                ptlf_gemm_tile4x2_raw_q8(
                    out_pair, W, r, w_unp, sh_chunk, r_sT, r_sT_off,
                    has_srms, rs0, (int32_t)rs0 - PTLF_BIAS16, rs1, (int32_t)rs1 - PTLF_BIAS16,
                    x_buf + (size_t)t * stride, x_buf + (size_t)(t + 1) * stride, nb, nb_pow2);
                memcpy(dst_p16 + (size_t)t * n_rows + r,       out_pair[0], 4 * sizeof(uint16_t));
                memcpy(dst_p16 + (size_t)(t + 1) * n_rows + r, out_pair[1], 4 * sizeof(uint16_t));
            }
            for (; t < n_tokens; ++t) {
                const uint16_t rs0 = has_srms ? p16_code_r(s_rms[t]) : PTLF_ONE16;
                uint16_t out4[4];
                ptlf_gemm_tile4x1_raw_q8(
                    out4, W, r, w_unp, sh_chunk, r_sT, r_sT_off,
                    has_srms, rs0, (int32_t)rs0 - PTLF_BIAS16,
                    x_buf + (size_t)t * stride, nb, nb_pow2);
                memcpy(dst_p16 + (size_t)t * n_rows + r, out4, 4 * sizeof(uint16_t));
            }
        }
        free(w_heap);
    } else {
        const size_t r_lim = (r1 < W->n_rows4) ? r1 : W->n_rows4;
        while (r + 4u <= r_lim) {
            const size_t rem_r = ((r_lim - r) & ~(size_t)3u);
            const size_t r_blk_end = r + ((blk_n < rem_r) ? blk_n : rem_r);
            for (int64_t t_blk = 0; t_blk < n_tokens; t_blk += blk_m) {
                const int64_t t_end = (t_blk + blk_m < n_tokens) ? (t_blk + blk_m) : n_tokens;
                for (size_t rr = r; rr + 4u <= r_blk_end; rr += 4u) {
                    int64_t t = t_blk;
                    for (; t + 2 <= t_end; t += 2) {
                        const uint16_t rs0 = has_srms ? p16_code_r(s_rms[t])     : PTLF_ONE16;
                        const uint16_t rs1 = has_srms ? p16_code_r(s_rms[t + 1]) : PTLF_ONE16;
                        uint16_t out_pair[2][4];
                        ptlf_gemm_tile4x2_q8(
                            out_pair, W, rr, sh_chunk, r_sT, r_sT_off,
                            has_srms, rs0, (int32_t)rs0 - PTLF_BIAS16, rs1, (int32_t)rs1 - PTLF_BIAS16,
                            x_buf + (size_t)t * stride, x_buf + (size_t)(t + 1) * stride, nb, nb_pow2);
                        memcpy(dst_p16 + (size_t)t * n_rows + rr,       out_pair[0], 4 * sizeof(uint16_t));
                        memcpy(dst_p16 + (size_t)(t + 1) * n_rows + rr, out_pair[1], 4 * sizeof(uint16_t));
                    }
                    for (; t < t_end; ++t) {
                        const uint16_t rs0 = has_srms ? p16_code_r(s_rms[t]) : PTLF_ONE16;
                        uint16_t out4[4];
                        ptlf_gemm_tile4x1_q8(
                            out4, W, rr, sh_chunk, r_sT, r_sT_off,
                            has_srms, rs0, (int32_t)rs0 - PTLF_BIAS16,
                            x_buf + (size_t)t * stride, nb, nb_pow2);
                        memcpy(dst_p16 + (size_t)t * n_rows + rr, out4, 4 * sizeof(uint16_t));
                    }
                }
            }
            r = r_blk_end;
        }
    }
    for (; r < r1; ++r) {
        for (int64_t t = 0; t < n_tokens; ++t) {
            const uint16_t rs0 = has_srms ? p16_code_r(s_rms[t]) : PTLF_ONE16;
            dst_p16[(size_t)t * n_rows + r] = ptlf_gemm_row1_q8(
                W, r, sh_chunk, r_sT, r_sT_off, has_srms, rs0, (int32_t)rs0 - PTLF_BIAS16,
                x_buf + (size_t)t * stride, nb, nb_pow2);
        }
    }
}

static inline void ptlf_graph_gemm_core(struct ggml_tensor * dst, const ptlf_quant_tensor_t * W, const struct ggml_tensor * x_m7, const uint16_t * s_rms, int ith, int nth) {
    const size_t stride = ptlf_m7_packed_stride(W->n_cols);
    ptlf_gemm_raw_buf_core((uint16_t *)dst->data, W, (const uint8_t *)x_m7->data, stride, s_rms, x_m7->ne[1], ith, nth);
}

#if defined(PTLF_HAVE_CUDA)
static inline void ptlf_graph_gemm_cuda_core(struct ggml_tensor * dst, const ptlf_quant_tensor_t * W, const struct ggml_tensor * x_m7, const uint16_t * s_rms) {
    const size_t n_rows   = W->n_rows;
    const size_t n_rows4  = W->n_rows4;
    const size_t nb       = W->n_blocks_per_row;
    const size_t stride   = ptlf_m7_packed_stride(W->n_cols);
    const int64_t n_tokens = x_m7->ne[1];
    const uint8_t * x_buf  = (const uint8_t *)x_m7->data;
    const int32_t sh_chunk = ptlf_ext_m_q8_chunk_shift((int32_t)W->bpw, (int32_t)nb);
    int ok = 0;
    if (n_tokens == 1) {
        const int16_t  tq  = ptlf_m8_tok_q_c(x_buf, nb);
        const uint16_t tnz = ptlf_m8_tok_nz_c(x_buf, nb);
        ok = ptlf_cuda_m7_tiled_gemm_run(
            (uint16_t *)dst->data, W->raw_i8, W->w_rel, W->row_r_bias, W->s_T,
            ptlf_m8_tok_i8_c(x_buf, nb), ptlf_m8_tok_rel_c(x_buf, nb),
            &tq, &tnz, s_rms,
            (uint32_t)n_rows, (uint32_t)n_rows4, 1u, (uint32_t)nb, sh_chunk);
    } else if (n_tokens > 1) {
        const size_t nt = (size_t)n_tokens;
        int8_t   * xi8_all  = (int8_t   *)malloc(nt * nb * 32u);
        int16_t  * xrel_all = (int16_t  *)malloc(nt * nb * sizeof(int16_t));
        int16_t  * tq_all   = (int16_t  *)malloc(nt * sizeof(int16_t));
        uint16_t * tnz_all  = (uint16_t *)malloc(nt * sizeof(uint16_t));
        if (xi8_all && xrel_all && tq_all && tnz_all) {
            for (size_t t = 0; t < nt; ++t) {
                const uint8_t * base = x_buf + t * stride;
                memcpy(xi8_all  + t * nb * 32u, ptlf_m8_tok_i8_c(base, nb),  nb * 32u);
                memcpy(xrel_all + t * nb,       ptlf_m8_tok_rel_c(base, nb), nb * sizeof(int16_t));
                tq_all[t]  = ptlf_m8_tok_q_c(base, nb);
                tnz_all[t] = ptlf_m8_tok_nz_c(base, nb);
            }
            ok = ptlf_cuda_m7_tiled_gemm_run(
                (uint16_t *)dst->data, W->raw_i8, W->w_rel, W->row_r_bias, W->s_T,
                xi8_all, xrel_all, tq_all, tnz_all, s_rms,
                (uint32_t)n_rows, (uint32_t)n_rows4, (uint32_t)nt, (uint32_t)nb, sh_chunk);
        }
        free(xi8_all);
        free(xrel_all);
        free(tq_all);
        free(tnz_all);
    } else {
        ok = 1;
    }
    if (!ok) {
        ptlf_gemm_raw_buf_core((uint16_t *)dst->data, W, x_buf, stride, s_rms, n_tokens, 0, 1);
    }
}
static inline void ptlf_graph_gemm_cuda_op(struct ggml_tensor * dst, const struct ggml_tensor * shape, const struct ggml_tensor * x_m7, int ith, int nth, void * userdata) {
    ((void)(shape));
    ((void)(ith));
    ((void)(nth));
    ptlf_graph_gemm_cuda_core(dst, ((const ptlf_quant_tensor_t *)(userdata)), x_m7, NULL);
}
static inline void ptlf_graph_gemm_scaled_cuda_op(struct ggml_tensor * dst, const struct ggml_tensor * shape, const struct ggml_tensor * x_m7, const struct ggml_tensor * s_rms, int ith, int nth, void * userdata) {
    ((void)(shape));
    ((void)(ith));
    ((void)(nth));
    ptlf_graph_gemm_cuda_core(dst, ((const ptlf_quant_tensor_t *)(userdata)), x_m7, ((const uint16_t *)(s_rms->data)));
}
#endif
static inline void ptlf_graph_gemm_op(struct ggml_tensor * dst, const struct ggml_tensor * shape, const struct ggml_tensor * x_m7, int ith, int nth, void * userdata) {
    ((void)(shape));
    ptlf_graph_gemm_core(dst, ((const ptlf_quant_tensor_t *)(userdata)), x_m7, NULL, ith, nth);
}
static inline void ptlf_graph_gemm_scaled_op(struct ggml_tensor * dst, const struct ggml_tensor * shape, const struct ggml_tensor * x_m7, const struct ggml_tensor * s_rms, int ith, int nth, void * userdata) {
    ((void)(shape));
    ptlf_graph_gemm_core(dst, ((const ptlf_quant_tensor_t *)(userdata)), x_m7, ((const uint16_t *)(s_rms->data)), ith, nth);
}
static inline struct ggml_tensor * ptlf_graph_gemm(struct ggml_context * ctx, ptlf_quant_tensor_t * W, struct ggml_tensor * x_m7) {
    struct ggml_tensor * shape = ggml_new_tensor_2d(ctx, GGML_TYPE_PTLF16, ((int64_t)(W->n_rows)), x_m7->ne[1]);
#if defined(PTLF_HAVE_CUDA)
    if (ptlf_cuda_enabled() && W->raw_i8 != NULL && W->corr_i8 == NULL && W->bpw == 7) {
        return ggml_map_custom2(ctx, shape, x_m7, ptlf_graph_gemm_cuda_op, 1, W);
    }
#endif
    return ggml_map_custom2(ctx, shape, x_m7, ptlf_graph_gemm_op, GGML_N_TASKS_MAX, W);
}
static inline struct ggml_tensor * ptlf_graph_gemm_scaled(struct ggml_context * ctx, ptlf_quant_tensor_t * W, struct ggml_tensor * x_m7, struct ggml_tensor * s_rms) {
    struct ggml_tensor * shape = ggml_new_tensor_2d(ctx, GGML_TYPE_PTLF16, ((int64_t)(W->n_rows)), x_m7->ne[1]);
#if defined(PTLF_HAVE_CUDA)
    if (ptlf_cuda_enabled() && W->raw_i8 != NULL && W->corr_i8 == NULL && W->bpw == 7) {
        return ggml_map_custom3(ctx, shape, x_m7, s_rms, ptlf_graph_gemm_scaled_cuda_op, 1, W);
    }
#endif
    return ggml_map_custom3(ctx, shape, x_m7, s_rms, ptlf_graph_gemm_scaled_op, GGML_N_TASKS_MAX, W);
}

/* Graph Op 4b: Rotated-domain m8 residual add updating x_i16, x_i8, x_rel, and (tok_q, tok_nz) */
static inline void ptlf_graph_res_add_m7_op(struct ggml_tensor * dst, const struct ggml_tensor * x_m7, const struct ggml_tensor * delta_p16, int ith, int nth, void * userdata) {
    const int flags = ((int)(((intptr_t)(userdata))));
    const int do_rot = (flags & 1);
    const int need_hmodes = ((flags & 2) == 0);
    const int64_t n_cols = delta_p16->ne[0];
    const int64_t n_tokens = delta_p16->ne[1];
    const size_t nb = (((size_t)((n_cols + 31))) / 32);
    int k_pow2 = 0;
    const size_t nb_pow2 = ptlf_nb_pow2(nb, (&k_pow2));
    const size_t stride = ptlf_m7_packed_stride(((size_t)(n_cols)));
    const int64_t t0 = ((n_tokens * ith) / nth);
    const int64_t t1 = ((n_tokens * (ith + 1)) / nth);
    for (int64_t t = t0; (t < t1); (++t)) {
        const uint16_t * delta_t = (((const uint16_t *)(delta_p16->data)) + (((size_t)(t)) * n_cols));
        const uint8_t * x_base = (((const uint8_t *)(x_m7->data)) + (((size_t)(t)) * stride));
        const int16_t * x_i16  = ptlf_m8_tok_i16_c(x_base);
        const uint16_t * x_sc  = ptlf_m8_tok_scales_c(x_base, nb);
        uint8_t * o_base = (((uint8_t *)(dst->data)) + (((size_t)(t)) * stride));
        int16_t * o_i16  = ptlf_m8_tok_i16(o_base);
        int8_t  * o_i8   = ptlf_m8_tok_i8(o_base, nb);
        int16_t * o_rel  = ptlf_m8_tok_rel(o_base, nb);
        uint16_t * o_sc  = ptlf_m7_tok_scales(o_base, nb);
        for (size_t b = 0; (b < nb); (++b)) {
            size_t off = (b * 32);
            size_t len = (((((size_t)(n_cols)) - off) < 32) ? (((size_t)(n_cols)) - off) : 32);
            int16_t dq[32];
            uint16_t dsc = 0;
            if (do_rot) {
                ptlf_rot32_to_m9_act_simd(NULL, dq, &dsc, (delta_t + off), len);
            } else if (len == 32) {
                ptlf_already_rot32_to_m9_simd(dq, &dsc, (delta_t + off));
            } else {
                uint16_t rot[32];
                memcpy(rot, (delta_t + off), (len * sizeof(uint16_t)));
                memset((rot + len), 0, ((32 - len) * sizeof(uint16_t)));
                ptlf_already_rot32_to_m9_simd(dq, &dsc, rot);
            }
            ptlf_m9_block_add_simd((o_i16 + off), (&o_sc[b]), (x_i16 + off), x_sc[b], dq, dsc);
            ptlf_m9_to_i8_block_simd((o_i8 + off), (o_i16 + off));
        }
        ptlf_m9_compute_rel_scales_simd(o_rel, ptlf_m8_tok_q_ptr(o_base, nb), ptlf_m8_tok_nz_ptr(o_base, nb), o_sc, nb);
        if (need_hmodes && nb > 0) {
            ptlf_m9_pack_hmodes_from_m9_simd(
                ptlf_m8_tok_hxi16(o_base, nb), ptlf_m7_tok_hxscales(o_base, nb, nb_pow2),
                o_i16, o_sc, nb, nb_pow2, k_pow2);
        }
    }
}
static inline struct ggml_tensor * ptlf_graph_res_add_m7_ex(struct ggml_context * ctx, struct ggml_tensor * x_m7, struct ggml_tensor * delta_p16, int do_rot, int need_hmodes) {
    const int flags = ((do_rot ? 1 : 0) | (need_hmodes ? 0 : 2));
    return ggml_map_custom2(ctx, x_m7, delta_p16, ptlf_graph_res_add_m7_op, GGML_N_TASKS_MAX, ((void *)(((intptr_t)(flags)))));
}
static inline struct ggml_tensor * ptlf_graph_res_add_m7(struct ggml_context * ctx, struct ggml_tensor * x_m7, struct ggml_tensor * delta_p16) {
    return ptlf_graph_res_add_m7_ex(ctx, x_m7, delta_p16, 1, 1);
}
static inline struct ggml_tensor * ptlf_graph_res_add_m7_rot(struct ggml_context * ctx, struct ggml_tensor * x_m7, struct ggml_tensor * delta_rot) {
    return ptlf_graph_res_add_m7_ex(ctx, x_m7, delta_rot, 0, 1);
}

/* Rule 3 (ptlf_graph_ffn.v: gemm_res_add_fused_has_dim, ptlf_infer_cost.v: OpGemmResFused):
   Fused single-pass GEMM + rotated residual add across all ISAs (eliminates delta_p16 buffer). */
static inline void ptlf_graph_gemm_res_add_m7_op(
        struct ggml_tensor * dst, const struct ggml_tensor * x_res_m7, const struct ggml_tensor * x_in_m7,
        int ith, int nth, void * userdata) {
    const ptlf_gemm_res_args_t * a = (const ptlf_gemm_res_args_t *)userdata;
    const ptlf_quant_tensor_t * W = a->W;
    const int do_rot = a->do_rot;
    const int need_hmodes = a->need_hmodes;
    const int64_t n_tokens = x_in_m7->ne[1];
    const size_t n_out = W->n_rows;
    const size_t nb_in = W->n_blocks_per_row;
    const size_t nb_in_pow2 = W->nb_pow2;
    const size_t nb_out = (n_out + 31u) / 32u;
    int k_pow2 = 0;
    const size_t nb_out_pow2 = ptlf_nb_pow2(nb_out, &k_pow2);
    const size_t in_stride = ptlf_m7_packed_stride(W->n_cols);
    const size_t out_stride = ptlf_m7_packed_stride(n_out);
    const int sh_chunk = (int)ptlf_ext_m_q8_chunk_shift((int32_t)W->bpw, (int32_t)nb_in);
    const uint16_t r_sT = p16_code_r(W->s_T);
    const int32_t r_sT_off = (int32_t)r_sT - PTLF_BIAS16;
    const int64_t t0 = (n_tokens * ith) / nth;
    const int64_t t1 = (n_tokens * (ith + 1)) / nth;
    /* Block-outer / token-inner: each 32-row weight block stays L1-resident across all t0..t1 tokens */
    for (size_t b = 0; b < nb_out; ++b) {
        const size_t off = b * 32u;
        const size_t len = (n_out - off < 32u) ? (n_out - off) : 32u;
        int64_t t = t0;
        for (; t + 2 <= t1; t += 2) {
            const uint8_t * in0 = ((const uint8_t *)x_in_m7->data) + (size_t)(t + 0) * in_stride;
            const uint8_t * in1 = ((const uint8_t *)x_in_m7->data) + (size_t)(t + 1) * in_stride;
            const uint8_t * xr0 = ((const uint8_t *)x_res_m7->data) + (size_t)(t + 0) * out_stride;
            const uint8_t * xr1 = ((const uint8_t *)x_res_m7->data) + (size_t)(t + 1) * out_stride;
            uint8_t * ob0 = ((uint8_t *)dst->data) + (size_t)(t + 0) * out_stride;
            uint8_t * ob1 = ((uint8_t *)dst->data) + (size_t)(t + 1) * out_stride;
            uint16_t d0[32], d1[32];
            for (size_t k = 0; k < len; k += 4u) {
                uint16_t pair[2][4];
                ptlf_gemm_tile4x2_q8(pair, W, off + k, sh_chunk, r_sT, r_sT_off, 0, PTLF_ONE16, 0, PTLF_ONE16, 0, in0, in1, nb_in, nb_in_pow2);
                const size_t nc = (len - k < 4u) ? (len - k) : 4u;
                memcpy(d0 + k, pair[0], nc * sizeof(uint16_t));
                memcpy(d1 + k, pair[1], nc * sizeof(uint16_t));
            }
            if (len < 32u) { memset(d0 + len, 0, (32u - len) * sizeof(uint16_t)); memset(d1 + len, 0, (32u - len) * sizeof(uint16_t)); }
            int16_t dq0[32], dq1[32]; uint16_t dsc0 = 0, dsc1 = 0;
            if (do_rot) {
                ptlf_rot32_to_m9_act_simd(NULL, dq0, &dsc0, d0, len);
                ptlf_rot32_to_m9_act_simd(NULL, dq1, &dsc1, d1, len);
            } else {
                ptlf_already_rot32_to_m9_simd(dq0, &dsc0, d0);
                ptlf_already_rot32_to_m9_simd(dq1, &dsc1, d1);
            }
            int16_t * oi16_0 = ptlf_m8_tok_i16(ob0); int16_t * oi16_1 = ptlf_m8_tok_i16(ob1);
            ptlf_m9_block_add_simd(oi16_0 + off, &ptlf_m7_tok_scales(ob0, nb_out)[b], ptlf_m8_tok_i16_c(xr0) + off, ptlf_m8_tok_scales_c(xr0, nb_out)[b], dq0, dsc0);
            ptlf_m9_to_i8_block_simd(ptlf_m8_tok_i8(ob0, nb_out) + off, oi16_0 + off);
            ptlf_m9_block_add_simd(oi16_1 + off, &ptlf_m7_tok_scales(ob1, nb_out)[b], ptlf_m8_tok_i16_c(xr1) + off, ptlf_m8_tok_scales_c(xr1, nb_out)[b], dq1, dsc1);
            ptlf_m9_to_i8_block_simd(ptlf_m8_tok_i8(ob1, nb_out) + off, oi16_1 + off);
        }
        for (; t < t1; ++t) {
            const uint8_t * in0 = ((const uint8_t *)x_in_m7->data) + (size_t)t * in_stride;
            const uint8_t * xr0 = ((const uint8_t *)x_res_m7->data) + (size_t)t * out_stride;
            uint8_t * ob0 = ((uint8_t *)dst->data) + (size_t)t * out_stride;
            uint16_t d0[32];
            for (size_t k = 0; k < len; k += 4u) {
                uint16_t o4[4];
                ptlf_gemm_tile4x1_q8(o4, W, off + k, sh_chunk, r_sT, r_sT_off, 0, PTLF_ONE16, 0, in0, nb_in, nb_in_pow2);
                const size_t nc = (len - k < 4u) ? (len - k) : 4u;
                memcpy(d0 + k, o4, nc * sizeof(uint16_t));
            }
            if (len < 32u) memset(d0 + len, 0, (32u - len) * sizeof(uint16_t));
            int16_t dq0[32]; uint16_t dsc0 = 0;
            if (do_rot) ptlf_rot32_to_m9_act_simd(NULL, dq0, &dsc0, d0, len);
            else        ptlf_already_rot32_to_m9_simd(dq0, &dsc0, d0);
            int16_t * oi16_0 = ptlf_m8_tok_i16(ob0);
            ptlf_m9_block_add_simd(oi16_0 + off, &ptlf_m7_tok_scales(ob0, nb_out)[b], ptlf_m8_tok_i16_c(xr0) + off, ptlf_m8_tok_scales_c(xr0, nb_out)[b], dq0, dsc0);
            ptlf_m9_to_i8_block_simd(ptlf_m8_tok_i8(ob0, nb_out) + off, oi16_0 + off);
        }
    }
    for (int64_t t = t0; t < t1; ++t) {
        uint8_t * ob0 = ((uint8_t *)dst->data) + (size_t)t * out_stride;
        uint16_t * osc_0 = ptlf_m7_tok_scales(ob0, nb_out);
        ptlf_m9_compute_rel_scales_simd(ptlf_m8_tok_rel(ob0, nb_out), ptlf_m8_tok_q_ptr(ob0, nb_out), ptlf_m8_tok_nz_ptr(ob0, nb_out), osc_0, nb_out);
        if (need_hmodes && nb_out > 0) {
            ptlf_m9_pack_hmodes_from_m9_simd(ptlf_m8_tok_hxi16(ob0, nb_out), ptlf_m7_tok_hxscales(ob0, nb_out, nb_out_pow2), ptlf_m8_tok_i16(ob0), osc_0, nb_out, nb_out_pow2, k_pow2);
        }
    }
}

static inline struct ggml_tensor * ptlf_graph_gemm_res_add_m7(
        struct ggml_context * ctx, struct ggml_tensor * x_res_m7, struct ggml_tensor * x_in_m7,
        ptlf_gemm_res_args_t * args) {
    return ggml_map_custom2(ctx, x_res_m7, x_in_m7, ptlf_graph_gemm_res_add_m7_op, GGML_N_TASKS_MAX, args);
}
// Graph Op 5: Broadcast 1D bias add over 2D PTLF16 tensor
static inline void ptlf_graph_bias_add_op(struct ggml_tensor * dst, const struct ggml_tensor * x, int ith, int nth, void * userdata) {
    const uint16_t * bias = ((const uint16_t *)(userdata));
    const int64_t ne0 = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t t0 = ((n_tokens * ith) / nth);
    const int64_t t1 = ((n_tokens * (ith + 1)) / nth);
    for (int64_t t = t0; (t < t1); (++t)) {
        const uint16_t * px = (((const uint16_t *)(x->data)) + (((size_t)(t)) * ne0));
        uint16_t * pd = (((uint16_t *)(dst->data)) + (((size_t)(t)) * ne0));
        ptlf_p16_add_vec(pd, px, bias, ((size_t)(ne0)));
    }
}
static inline struct ggml_tensor * ptlf_graph_bias_add(struct ggml_context * ctx, struct ggml_tensor * x, const uint16_t * bias) {
    ptlf_graph_check(x);
    if ((!bias)) {
        return x;
    }
    return ggml_map_custom1(ctx, x, ptlf_graph_bias_add_op, GGML_N_TASKS_MAX, ((void *)(((intptr_t)(bias)))));
}
// Graph Op 6: RoPE per-token per-head using vk_rope
/* ptlf_bam_sincos_p16 defined in ELF64 .o */
static inline void ptlf_rope_apply_head_simd(
        uint16_t * phd, const uint16_t * phx,
        const uint16_t * angles, const uint16_t * ang_c, const uint16_t * ang_s,
        int hd, int n_rot, int half, int is_split) {
    if (is_split) {
        if (half <= 128) {
            uint16_t xc[128], xs[128], yc[128], ys[128];
            ptlf_p16_mul_vec(xc, phx, ang_c, (size_t)half);
            ptlf_p16_mul_vec(ys, phx + half, ang_s, (size_t)half);
            ptlf_p16_mul_vec(xs, phx, ang_s, (size_t)half);
            ptlf_p16_mul_vec(yc, phx + half, ang_c, (size_t)half);
            ptlf_p16_sub_vec(phd, xc, ys, (size_t)half);
            ptlf_p16_add_vec(phd + half, xs, yc, (size_t)half);
        } else {
            for (int j = 0; j < half; ++j) {
                uint16_t c = ang_c[j];
                uint16_t s = ang_s[j];
                uint16_t x0 = phx[j];
                uint16_t x1 = phx[j + half];
                phd[j] = p16_sub(p16_mul(x0, c), p16_mul(x1, s));
                phd[j + half] = p16_add(p16_mul(x0, s), p16_mul(x1, c));
            }
        }
    } else {
        vk_rope(phd, angles, phx, (size_t)n_rot);
    }
    if (n_rot < hd) {
        memcpy(phd + n_rot, phx + n_rot, (size_t)(hd - n_rot) * sizeof(uint16_t));
    }
}

static inline void ptlf_graph_rope_pos_op(struct ggml_tensor * dst, const struct ggml_tensor * x, const struct ggml_tensor * t_pos, int ith, int nth, void * userdata) {
    const ptlf_rope_args_t * args = ((const ptlf_rope_args_t *)(userdata));
    const int hd = args->head_dim;
    const int n_rot = (int)ptlf_ext_ptlf_layer_rope_n_rot((int32_t)args->n_rot, (int32_t)hd);
    const int half = (n_rot / 2);
    const int is_split = ptlf_ext_ptlf_rope_is_split((int32_t)args->rope_type);
    const size_t ne0 = ((size_t)(x->ne[0]));
    const int n_heads = ((int)((ne0 / ((size_t)(hd)))));
    const size_t n_tokens = ((size_t)(x->ne[1]));
    const int32_t * poss = ((const int32_t *)(t_pos->data));
    const int32_t pos_delta = (args->pos_delta_ptr ? (*args->pos_delta_ptr) : 0);
    const int64_t total_th = (int64_t)n_tokens * (int64_t)n_heads;
    const int64_t th0 = (total_th * (int64_t)ith) / (int64_t)nth;
    const int64_t th1 = (total_th * (int64_t)(ith + 1)) / (int64_t)nth;
    uint16_t ang_stk[256], ang_c_stk[128], ang_s_stk[128];
    uint16_t * ang_heap = ((n_rot > 256) ? ((uint16_t *)(malloc((((size_t)(n_rot)) * sizeof(uint16_t))))) : NULL);
    uint16_t * ang_c_heap = ((half > 128) ? ((uint16_t *)(malloc((((size_t)(half)) * sizeof(uint16_t))))) : NULL);
    uint16_t * ang_s_heap = ((half > 128) ? ((uint16_t *)(malloc((((size_t)(half)) * sizeof(uint16_t))))) : NULL);
    uint16_t * angles = ((n_rot > 256) ? ang_heap : ang_stk);
    uint16_t * ang_c = ((half > 128) ? ang_c_heap : ang_c_stk);
    uint16_t * ang_s = ((half > 128) ? ang_s_heap : ang_s_stk);
    int64_t last_t = -1;
    for (int64_t th = th0; th < th1; ++th) {
        const size_t t = (size_t)ptlf_ext_ptlf_rope_tok_idx((int32_t)th, (int32_t)n_heads);
        const int h = (int)ptlf_ext_ptlf_rope_head_idx((int32_t)th, (int32_t)n_heads);
        if ((int64_t)t != last_t) {
            const int32_t eff_pos = ptlf_ext_tg_effective_pos(poss[t], pos_delta);
            const uint32_t pos_u = ((uint32_t)(eff_pos));
            for (int j = 0; (j < half); (++j)) {
                uint32_t ang = (pos_u * args->rope_step[j]);
                uint16_t cv = 0, sv = 0;
                ptlf_bam_sincos_p16(ang, args->sin_qtr, &cv, &sv);
                angles[2 * j] = cv;
                angles[2 * j + 1] = sv;
                ang_c[j] = cv;
                ang_s[j] = sv;
            }
            last_t = (int64_t)t;
        }
        const uint16_t * phx = (((const uint16_t *)(x->data)) + (t * ne0)) + (((size_t)(h)) * ((size_t)(hd)));
        uint16_t * phd = (((uint16_t *)(dst->data)) + (t * ne0)) + (((size_t)(h)) * ((size_t)(hd)));
        ptlf_rope_apply_head_simd(phd, phx, angles, ang_c, ang_s, hd, n_rot, half, is_split);
    }
    if (ang_heap) free(ang_heap);
    if (ang_c_heap) free(ang_c_heap);
    if (ang_s_heap) free(ang_s_heap);
}

/* Rule G5: Fused Q+K RoPE in one op (eliminates 1 barrier/layer and halves sincos) */
static inline void ptlf_graph_rope_qk_pos_op(struct ggml_tensor * dst, const struct ggml_tensor * shape, const struct ggml_tensor * qkv_flat, const struct ggml_tensor * t_pos, int ith, int nth, void * userdata) {
    ((void)shape);
    const ptlf_packed_layer_t * ly = ((const ptlf_packed_layer_t *)(userdata));
    const ptlf_rope_args_t * args = ly->rope_args_ptr;
    const int hd = args->head_dim;
    const int n_rot = (int)ptlf_ext_ptlf_layer_rope_n_rot((int32_t)args->n_rot, (int32_t)hd);
    const int half = (n_rot / 2);
    const int is_split = ptlf_ext_ptlf_rope_is_split((int32_t)args->rope_type);
    const size_t nq = ly->wq.n_rows;
    const size_t nk = ly->wk.n_rows;
    const int nh_q = (int)(nq / (size_t)hd);
    const int nh_k = (int)(nk / (size_t)hd);
    const int nh_tot = nh_q + nh_k;
    const size_t n_tokens = (size_t)t_pos->ne[0];
    const int32_t * poss = ((const int32_t *)(t_pos->data));
    const int32_t pos_delta = (args->pos_delta_ptr ? (*args->pos_delta_ptr) : 0);
    const int64_t total_th = (int64_t)n_tokens * (int64_t)nh_tot;
    const int64_t th0 = (total_th * (int64_t)ith) / (int64_t)nth;
    const int64_t th1 = (total_th * (int64_t)(ith + 1)) / (int64_t)nth;
    uint16_t ang_stk[256], ang_c_stk[128], ang_s_stk[128];
    uint16_t * ang_heap = ((n_rot > 256) ? ((uint16_t *)(malloc((((size_t)(n_rot)) * sizeof(uint16_t))))) : NULL);
    uint16_t * ang_c_heap = ((half > 128) ? ((uint16_t *)(malloc((((size_t)(half)) * sizeof(uint16_t))))) : NULL);
    uint16_t * ang_s_heap = ((half > 128) ? ((uint16_t *)(malloc((((size_t)(half)) * sizeof(uint16_t))))) : NULL);
    uint16_t * angles = ((n_rot > 256) ? ang_heap : ang_stk);
    uint16_t * ang_c = ((half > 128) ? ang_c_heap : ang_c_stk);
    uint16_t * ang_s = ((half > 128) ? ang_s_heap : ang_s_stk);
    const uint16_t * src_q = (const uint16_t *)qkv_flat->data;
    const uint16_t * src_k = src_q + nq * n_tokens;
    uint16_t * dst_q = (uint16_t *)dst->data;
    uint16_t * dst_k = dst_q + nq * n_tokens;
    int64_t last_t = -1;
    for (int64_t th = th0; th < th1; ++th) {
        const size_t t = (size_t)ptlf_ext_ptlf_rope_tok_idx((int32_t)th, (int32_t)nh_tot);
        const int h = (int)ptlf_ext_ptlf_rope_head_idx((int32_t)th, (int32_t)nh_tot);
        if ((int64_t)t != last_t) {
            const int32_t eff_pos = ptlf_ext_tg_effective_pos(poss[t], pos_delta);
            const uint32_t pos_u = ((uint32_t)(eff_pos));
            for (int j = 0; (j < half); (++j)) {
                uint32_t ang = (pos_u * args->rope_step[j]);
                uint16_t cv = 0, sv = 0;
                ptlf_bam_sincos_p16(ang, args->sin_qtr, &cv, &sv);
                angles[2 * j] = cv;
                angles[2 * j + 1] = sv;
                ang_c[j] = cv;
                ang_s[j] = sv;
            }
            last_t = (int64_t)t;
        }
        if (h < nh_q) {
            const uint16_t * phx = src_q + t * nq + (size_t)h * (size_t)hd;
            uint16_t * phd = dst_q + t * nq + (size_t)h * (size_t)hd;
            ptlf_rope_apply_head_simd(phd, phx, angles, ang_c, ang_s, hd, n_rot, half, is_split);
        } else {
            const int hk = h - nh_q;
            const uint16_t * phx = src_k + t * nk + (size_t)hk * (size_t)hd;
            uint16_t * phd = dst_k + t * nk + (size_t)hk * (size_t)hd;
            ptlf_rope_apply_head_simd(phd, phx, angles, ang_c, ang_s, hd, n_rot, half, is_split);
        }
    }
    if (ang_heap) free(ang_heap);
    if (ang_c_heap) free(ang_c_heap);
    if (ang_s_heap) free(ang_s_heap);
}
static inline struct ggml_tensor * ptlf_graph_rope_qk_pos(struct ggml_context * ctx, ptlf_packed_layer_t * ly, struct ggml_tensor * qkv_flat, struct ggml_tensor * t_pos, int64_t n_tokens) {
    const int64_t n_qk = (int64_t)ly->wq.n_rows + (int64_t)ly->wk.n_rows;
    struct ggml_tensor * shape = ggml_new_tensor_1d(ctx, GGML_TYPE_PTLF16, n_qk * n_tokens);
    return ggml_map_custom3(ctx, shape, qkv_flat, t_pos, ptlf_graph_rope_qk_pos_op, GGML_N_TASKS_MAX, ly);
}
static inline struct ggml_tensor * ptlf_graph_rope_pos(struct ggml_context * ctx, struct ggml_tensor * x, struct ggml_tensor * t_pos, const ptlf_rope_args_t * args) {
    ptlf_graph_check(x);
    return ggml_map_custom2(ctx, x, t_pos, ptlf_graph_rope_pos_op, GGML_N_TASKS_MAX, ((void *)(((intptr_t)(args)))));
}
/* ptlf_p16_gt defined in ELF64 .o */
/* ptlf_softmax_with_sink defined in ELF64 .o */

/* Graph Op 7: Radix prefix KV cache push with O(1) prefix rollback (ptlf_radix_kv.v + ptlf_lmhead_tg.v) */
static inline void ptlf_graph_radix_kv_push_op(struct ggml_tensor * dst, const struct ggml_tensor * k_rope, const struct ggml_tensor * v, const struct ggml_tensor * t_tokens, int ith, int nth, void * userdata) {
    ptlf_packed_layer_t * ly = ((ptlf_packed_layer_t *)(userdata));
    const int32_t * toks = ((const int32_t *)(t_tokens->data));
    const int64_t n_tokens = t_tokens->ne[0];
    const int64_t kv_dim = k_rope->ne[0];
    const int hd = ly->head_dim;
    const int n_kv = ly->n_head_kv;
    const int32_t * poss = ((ly->t_pos_cur && ly->t_pos_cur->data) ? ((const int32_t *)(ly->t_pos_cur->data)) : NULL);
    const int32_t pos_delta = (ly->pos_delta_ptr ? (*ly->pos_delta_ptr) : 0);
    const int32_t * sids = ly->cur_seq_ids;
    const int h0 = ((int)(((n_kv * ith) / nth)));
    const int h1 = ((int)(((n_kv * (ith + 1)) / nth)));
    for (int h = h0; (h < h1); (++h)) {
        ptlf_radix_m7_head_t * kh = (&ly->kv_heads[h]);
        if ((!kh->root)) {
            kh->root = ptlf_radix_m7_new();
        }
        if ((((size_t)(n_tokens)) > kh->batch_cap)) {
            kh->batch_start = ((size_t *)(realloc(kh->batch_start, (((size_t)(n_tokens)) * sizeof(size_t)))));
            kh->batch_pos = ((size_t *)(realloc(kh->batch_pos, (((size_t)(n_tokens)) * sizeof(size_t)))));
            kh->batch_seq = ((int32_t *)(realloc(kh->batch_seq, (((size_t)(n_tokens)) * sizeof(int32_t)))));
            kh->batch_cap = ((size_t)(n_tokens));
        }
        for (int64_t t = 0; (t < n_tokens); (++t)) {
            int32_t sid = (sids ? sids[t] : 0);
            if (sid < 0) sid = 0;
            if ((size_t)sid >= kh->n_slots) {
                size_t old_n = kh->n_slots;
                size_t new_n = (size_t)sid + 1;
                kh->slots = ((ptlf_radix_m7_seq_t *)(realloc(kh->slots, new_n * sizeof(ptlf_radix_m7_seq_t))));
                memset(kh->slots + old_n, 0, (new_n - old_n) * sizeof(ptlf_radix_m7_seq_t));
                kh->n_slots = new_n;
            }
            ptlf_radix_m7_seq_t * sl = (&kh->slots[sid]);
            if (poss) {
                const int32_t eff_p = ptlf_ext_tg_effective_pos(poss[t], pos_delta);
                sl->len = (size_t)ptlf_ext_tg_radix_clamp_len(eff_p, (int32_t)sl->len);
            }
            if (sl->len + 1 > sl->cap) {
                size_t nc = (sl->cap == 0) ? 512 : (sl->cap * 2);
                sl->seq = ((ptlf_radix_m7_node_t * *)(realloc(sl->seq, nc * sizeof(ptlf_radix_m7_node_t *))));
                sl->cap = nc;
            }
            ptlf_radix_m7_node_t * cur = (sl->len == 0) ? kh->root : sl->seq[sl->len - 1];
            cur = ptlf_radix_m7_get_or_add(cur, toks[t]);
            if ((!cur->has_val)) {
                ptlf_m7_pack_vec((&cur->k), ((((const uint16_t *)(k_rope->data)) + (((size_t)(t)) * kv_dim)) + (h * hd)), ((size_t)(hd)));
                ptlf_m7_pack_vec((&cur->v), ((((const uint16_t *)(v->data)) + (((size_t)(t)) * kv_dim)) + (h * hd)), ((size_t)(hd)));
                cur->has_val = 1;
            }
            kh->batch_seq[t] = sid;
            kh->batch_start[t] = 0;
            kh->batch_pos[t] = sl->len;
            sl->seq[sl->len++] = cur;
        }
    }
    if (((ith == 0) && ((n_tokens > 0) && dst->data))) {
        ((uint16_t *)(dst->data))[0] = 0;
    }
}

/* Graph Op 8: Multi-head causal attention over m8 radix KV cache (q8-style Q.K + exact V wsum) */
static inline void ptlf_graph_radix_attn_op(struct ggml_tensor * dst, const struct ggml_tensor * shape, const struct ggml_tensor * q_rope, const struct ggml_tensor * kv_sync, int ith, int nth, void * userdata) {
    ((void)(shape));
    ((void)(kv_sync));
    const ptlf_packed_layer_t * ly = ((const ptlf_packed_layer_t *)(userdata));
    const int n_head = ly->n_head;
    const int kv_group = (n_head / ly->n_head_kv);
    const int hd = ly->head_dim;
    const int64_t q_dim = q_rope->ne[0];
    const int64_t n_tokens = q_rope->ne[1];
    const int64_t total = (n_tokens * n_head);
    const size_t nb_hd = ((((size_t)(hd)) + 31) / 32);
    const uint16_t sc_attn = ly->attn_scale;
    /* Rule G1: Coq-proved strided round-robin balances causal n_ctx across threads */
    const int64_t j_init = (int64_t)ptlf_ext_ptlf_attn_sched_init((int32_t)ith);
    const int64_t j_step = (int64_t)ptlf_ext_ptlf_attn_sched_step((int32_t)nth);
    for (int64_t j = j_init; (j < total); j += j_step) {
        const int64_t t = (j / n_head);
        const int h = ((int)((j % n_head)));
        const int kh_idx = (h / kv_group);
        const ptlf_radix_m7_head_t * kh = (&ly->kv_heads[kh_idx]);
        const ptlf_radix_m7_seq_t * sl = (&kh->slots[kh->batch_seq[t]]);
        const size_t c_start = (ly->non_causal ? 0u : kh->batch_start[t]);
        const size_t c_end = (size_t)ptlf_ext_ptlf_attn_ctx_end(ly->non_causal != 0, (int32_t)kh->batch_pos[t], (int32_t)sl->len);
        const size_t n_ctx = ((c_end >= c_start) ? ((c_end - c_start) + 1) : 1);
        int16_t qi16_stk[256];
        uint16_t qsc_stk[8];
        int16_t qrel_stk[8];
        int16_t * qi16_heap = ((nb_hd > 8) ? ((int16_t *)(malloc((nb_hd * 32 * sizeof(int16_t))))) : NULL);
        uint16_t * qsc_heap = ((nb_hd > 8) ? ((uint16_t *)(malloc((nb_hd * sizeof(uint16_t))))) : NULL);
        int16_t * qrel_heap = ((nb_hd > 8) ? ((int16_t *)(malloc((nb_hd * sizeof(int16_t))))) : NULL);
        int16_t * qi16 = ((nb_hd > 8) ? qi16_heap : qi16_stk);
        uint16_t * qsc = ((nb_hd > 8) ? qsc_heap : qsc_stk);
        int16_t * qrel = ((nb_hd > 8) ? qrel_heap : qrel_stk);
        const uint16_t * q_ptr = ((((const uint16_t *)(q_rope->data)) + (((size_t)(t)) * q_dim)) + (h * hd));
        for (size_t b = 0; (b < nb_hd); (++b)) {
            const size_t off = (b * 32);
            const size_t blen = (((((size_t)(hd)) - off) < 32) ? (((size_t)(hd)) - off) : 32);
            ptlf_rot32_to_m9_act_simd(NULL, (qi16 + off), (&qsc[b]), (q_ptr + off), blen);
        }
        int16_t q_q = 0;
        uint16_t q_nz = 0;
        ptlf_m9_compute_rel_scales_simd(qrel, &q_q, &q_nz, qsc, nb_hd);

        uint16_t scores_stk[512];
        uint16_t probs_stk[512];
        uint16_t pvsc_stk[512];
        uint16_t vsc_stk[512];
        int16_t pvrel_stk[512];
        const int16_t * vptrs_stk[512];
        uint16_t * scores_heap = ((n_ctx > 512) ? ((uint16_t *)(malloc((n_ctx * sizeof(uint16_t))))) : NULL);
        uint16_t * probs_heap  = ((n_ctx > 512) ? ((uint16_t *)(malloc((n_ctx * sizeof(uint16_t))))) : NULL);
        uint16_t * pvsc_heap   = ((n_ctx > 512) ? ((uint16_t *)(malloc((n_ctx * sizeof(uint16_t))))) : NULL);
        uint16_t * vsc_heap    = ((n_ctx > 512) ? ((uint16_t *)(malloc((n_ctx * sizeof(uint16_t))))) : NULL);
        int16_t  * pvrel_heap  = ((n_ctx > 512) ? ((int16_t  *)(malloc((n_ctx * sizeof(int16_t)))))  : NULL);
        const int16_t ** vptrs_heap = ((n_ctx > 512) ? ((const int16_t **)(malloc((n_ctx * sizeof(const int16_t *))))) : NULL);
        uint16_t * scores = ((n_ctx > 512) ? scores_heap : scores_stk);
        uint16_t * probs  = ((n_ctx > 512) ? probs_heap  : probs_stk);
        uint16_t * pv_sc  = ((n_ctx > 512) ? pvsc_heap   : pvsc_stk);
        uint16_t * v_sc   = ((n_ctx > 512) ? vsc_heap    : vsc_stk);
        int16_t  * pv_rel = ((n_ctx > 512) ? pvrel_heap  : pvrel_stk);
        const int16_t ** v_ptrs = ((n_ctx > 512) ? vptrs_heap : vptrs_stk);

        for (size_t c = 0; (c < n_ctx); ++c) {
            const ptlf_m7_vec_t * kn = (&sl->seq[(c_start + c)]->k);
            uint16_t raw_qk = ptlf_m9_dot_q8_simd(
                kn->qi16, kn->rel, kn->vec_q, kn->vec_nz, qi16, qrel, q_q, q_nz, nb_hd);
            scores[c] = (sc_attn == PTLF_ONE16) ? raw_qk : p16_mul(sc_attn, raw_qk);
        }
        if (ly->attn_sinks) {
            ptlf_softmax_with_sink(probs, scores, n_ctx, ly->attn_sinks[h]);
        } else {
            vk_softmax(probs, scores, n_ctx);
        }

        const int sh_v = (int)ptlf_ext_ptlf_attn_sh_v((int32_t)n_ctx);
        uint16_t * out_h = ((((uint16_t *)(dst->data)) + (((size_t)(t)) * q_dim)) + (h * hd));
        for (size_t b = 0; (b < nb_hd); (++b)) {
            const size_t off = (b * 32);
            const size_t blen = (((((size_t)(hd)) - off) < 32) ? (((size_t)(hd)) - off) : 32);
            for (size_t c = 0; (c < n_ctx); ++c) {
                const ptlf_m7_vec_t * vn = (&sl->seq[(c_start + c)]->v);
                v_sc[c]   = vn->sc[b];
                v_ptrs[c] = (vn->qi16 + (b * 32u));
            }
            ptlf_p16_mul_vec(pv_sc, probs, v_sc, n_ctx);
            int16_t q_pv = 0;
            uint16_t nz_pv = 0;
            ptlf_m9_compute_rel_scales_simd(pv_rel, &q_pv, &nz_pv, pv_sc, n_ctx);
            uint16_t rot_blk[32];
            if (!nz_pv) {
                memset(rot_blk, 0, sizeof(rot_blk));
            } else {
                int32_t va_tot[32];
                memset(va_tot, 0, sizeof(va_tot));
                ptlf_m9_wsum_v_i16_chunk_simd(va_tot, v_ptrs, pv_rel, n_ctx, sh_v);
                const int32_t r_bias_v = ptlf_ext_m_attn_v_r_bias((int32_t)q_pv);
                for (size_t i = 0; i < 32; ++i) {
                    rot_blk[i] = ptlf_m_q8_encode_hsum(va_tot[i], r_bias_v, sh_v - 3);
                }
            }
            if ((hd % 32) == 0) {
                memcpy((out_h + off), rot_blk, (32 * sizeof(uint16_t)));
            } else {
                int16_t vq[32];
                uint16_t vsc = 0;
                ptlf_already_rot32_to_m9_simd(vq, &vsc, rot_blk);
                ptlf_m9_dequant_block_p16((out_h + off), vq, vsc, blen);
            }
        }
        if (scores_heap) free(scores_heap);
        if (vsc_heap) free(vsc_heap);
        if (probs_heap)  free(probs_heap);
        if (pvsc_heap)   free(pvsc_heap);
        if (pvrel_heap)  free(pvrel_heap);
        if (vptrs_heap)  free((void *)vptrs_heap);
        if (qi16_heap)   free(qi16_heap);
        if (qsc_heap)    free(qsc_heap);
        if (qrel_heap)   free(qrel_heap);
    }
}
static inline struct ggml_tensor * ptlf_graph_radix_attn_with_sync(struct ggml_context * ctx, ptlf_packed_layer_t * ly, struct ggml_tensor * q_rope, struct ggml_tensor * k_rope, struct ggml_tensor * v, struct ggml_tensor * t_tokens, struct ggml_tensor * * out_kv_sync) {
    struct ggml_tensor * kv_sync = ggml_map_custom3(ctx, k_rope, v, t_tokens, ptlf_graph_radix_kv_push_op, GGML_N_TASKS_MAX, ly);
    if (out_kv_sync) {
        (*out_kv_sync) = kv_sync;
    }
    struct ggml_tensor * out_shape = ggml_new_tensor_2d(ctx, GGML_TYPE_PTLF16, q_rope->ne[0], q_rope->ne[1]);
    return ggml_map_custom3(ctx, out_shape, q_rope, kv_sync, ptlf_graph_radix_attn_op, GGML_N_TASKS_MAX, ly);
}
static inline struct ggml_tensor * ptlf_graph_radix_attn(struct ggml_context * ctx, ptlf_packed_layer_t * ly, struct ggml_tensor * q_rope, struct ggml_tensor * k_rope, struct ggml_tensor * v, struct ggml_tensor * t_tokens) {
    return ptlf_graph_radix_attn_with_sync(ctx, ly, q_rope, k_rope, v, t_tokens, NULL);
}
static inline struct ggml_tensor * ptlf_graph_radix_attn_shared(struct ggml_context * ctx, ptlf_packed_layer_t * ly, struct ggml_tensor * q_rope, struct ggml_tensor * kv_sync) {
    struct ggml_tensor * out_shape = ggml_new_tensor_2d(ctx, GGML_TYPE_PTLF16, q_rope->ne[0], q_rope->ne[1]);
    return ggml_map_custom3(ctx, out_shape, q_rope, kv_sync, ptlf_graph_radix_attn_op, GGML_N_TASKS_MAX, ly);
}
// Per-head RMSNorm in pure PTLF16 (for QK-norm in Qwen3 / MoE)
static inline void ptlf_graph_rmsnorm_head_p16_op(struct ggml_tensor * dst, const struct ggml_tensor * x, int ith, int nth, void * userdata) {
    const ptlf_rmsnorm_args_t * args = ((const ptlf_rmsnorm_args_t *)(userdata));
    const size_t hd = args->n_cols;
    const size_t n_heads = (((size_t)(x->ne[0])) / hd);
    const size_t n_tokens = ((size_t)(x->ne[1]));
    const size_t total = (n_tokens * n_heads);
    const uint16_t n_p16 = p16_of_pos_int(((int32_t)(hd)));
    const size_t h0 = ((total * ((size_t)(ith))) / ((size_t)(nth)));
    const size_t h1 = ((total * ((size_t)((ith + 1)))) / ((size_t)(nth)));
    uint16_t sq_stk[256];
    uint16_t * sq_heap = ((hd > 256) ? ((uint16_t *)(malloc((hd * sizeof(uint16_t))))) : NULL);
    uint16_t * sq = ((hd > 256) ? sq_heap : sq_stk);
    for (size_t idx = h0; (idx < h1); (++idx)) {
        const uint16_t * px = (((const uint16_t *)(x->data)) + (idx * hd));
        uint16_t * pd = (((uint16_t *)(dst->data)) + (idx * hd));
        ptlf_p16_mul_vec(sq, px, px, hd);
        uint16_t mean_sq = p16_div(p16_sum_n(sq, hd), n_p16);
        uint16_t irms = p16_rsqrt(p16_add(mean_sq, args->eps));
        for (size_t i = 0; (i < hd); (++i)) {
            pd[i] = p16_mul(px[i], irms);
        }
        if (args->gamma) {
            ptlf_p16_mul_vec(pd, pd, args->gamma, hd);
        }
    }
    if (sq_heap) {
        free(sq_heap);
    }
}
static inline struct ggml_tensor * ptlf_graph_rmsnorm_head_p16(struct ggml_context * ctx, struct ggml_tensor * x, ptlf_rmsnorm_args_t * args) {
    ptlf_graph_check(x);
    return ggml_map_custom1(ctx, x, ptlf_graph_rmsnorm_head_p16_op, GGML_N_TASKS_MAX, args);
}
static inline void ptlf_graph_reglu_op(struct ggml_tensor * dst, const struct ggml_tensor * gate, const struct ggml_tensor * up, int ith, int nth, void * userdata) {
    ((void)(userdata));
    const size_t n = ((size_t)(ggml_nelements(gate)));
    const size_t i0 = ((n * ((size_t)(ith))) / ((size_t)(nth)));
    const size_t i1 = ((n * ((size_t)((ith + 1)))) / ((size_t)(nth)));
    const uint16_t * g = ((const uint16_t *)(gate->data));
    const uint16_t * u = ((const uint16_t *)(up->data));
    uint16_t * out = ((uint16_t *)(dst->data));
    for (size_t i = i0; (i < i1); (++i)) {
        out[i] = ((uint16_t)(ptlf_ext_p16_reglu_z(((int32_t)(g[i])), ((int32_t)(u[i])))));
    }
}
static inline struct ggml_tensor * ptlf_graph_reglu(struct ggml_context * ctx, struct ggml_tensor * gate, struct ggml_tensor * up) {
    ptlf_graph_check(gate);
    ptlf_graph_check(up);
    return ggml_map_custom2(ctx, gate, up, ptlf_graph_reglu_op, GGML_N_TASKS_MAX, NULL);
}
// Pure-PTLF16 MoE top-k router (ptlf_moe.v): softmax + top-k expert ids
static inline void ptlf_graph_moe_route_ids_op(struct ggml_tensor * dst, const struct ggml_tensor * shape, const struct ggml_tensor * logits, int ith, int nth, void * userdata) {
    ((void)(shape));
    const ptlf_moe_route_args_t * args = ((const ptlf_moe_route_args_t *)(userdata));
    const size_t E = ((size_t)(logits->ne[0]));
    const size_t nt = ((size_t)(logits->ne[1]));
    const size_t nk = ((size_t)(args->n_expert_used));
    const size_t t0 = ((nt * ((size_t)(ith))) / ((size_t)(nth)));
    const size_t t1 = ((nt * ((size_t)((ith + 1)))) / ((size_t)(nth)));
    if (((t0 >= t1) || (E == 0))) {
        return;
    }
    uint8_t * used = ((uint8_t *)(malloc(E)));
    for (size_t t = t0; (t < t1); (++t)) {
        const uint16_t * lt = (((const uint16_t *)(logits->data)) + (t * E));
        int32_t * out_ids = (((int32_t *)(dst->data)) + (t * nk));
        memset(used, 0, E);
        for (size_t k = 0; (k < nk); (++k)) {
            size_t best_e = 0;
            int have = 0;
            for (size_t e = 0; (e < E); (++e)) {
                if (used[e]) {
                    continue;
                }
                if (((!have) || ptlf_p16_gt(lt[e], lt[best_e]))) {
                    best_e = e;
                    have = 1;
                }
            }
            if (have) {
                used[best_e] = 1;
                out_ids[k] = ((int32_t)(best_e));
            } else {
                out_ids[k] = 0;
            }
        }
    }
    free(used);
}
static inline void ptlf_graph_moe_route_w_op(struct ggml_tensor * dst, const struct ggml_tensor * shape, const struct ggml_tensor * logits, const struct ggml_tensor * ids, int ith, int nth, void * userdata) {
    ((void)(shape));
    const ptlf_moe_route_args_t * args = ((const ptlf_moe_route_args_t *)(userdata));
    const size_t E = ((size_t)(logits->ne[0]));
    const size_t nt = ((size_t)(logits->ne[1]));
    const size_t nk = ((size_t)(args->n_expert_used));
    const size_t t0 = ((nt * ((size_t)(ith))) / ((size_t)(nth)));
    const size_t t1 = ((nt * ((size_t)((ith + 1)))) / ((size_t)(nth)));
    if (((t0 >= t1) || (E == 0))) {
        return;
    }
    uint16_t * probs = ((uint16_t *)(malloc((E * sizeof(uint16_t)))));
    for (size_t t = t0; (t < t1); (++t)) {
        const uint16_t * lt = (((const uint16_t *)(logits->data)) + (t * E));
        const int32_t * it = (((const int32_t *)(ids->data)) + (t * nk));
        uint16_t * wt = (((uint16_t *)(dst->data)) + (t * nk));
        if (!args->use_sigmoid) {
            vk_softmax(probs, lt, E);
        }
        for (size_t e = 0; (e < E); (++e)) {
            probs[e] = ((uint16_t)(ptlf_ext_ptlf_moe_route_prob(args->use_sigmoid != 0, ((int32_t)(lt[e])), (args->use_sigmoid ? 0 : ((int32_t)(probs[e]))))));
        }
        for (size_t k = 0; (k < nk); (++k)) {
            int32_t e = it[k];
            wt[k] = (((e >= 0) && (((size_t)(e)) < E)) ? probs[e] : 0);
        }
        if (args->norm_weights) {
            uint16_t s = p16_sum_n(wt, nk);
            for (size_t k = 0; (k < nk); (++k)) {
                wt[k] = ((uint16_t)(ptlf_ext_ptlf_moe_norm_weight_elem(((int32_t)(wt[k])), ((int32_t)(s)))));
            }
        }
    }
    free(probs);
}
static inline struct ggml_tensor * ptlf_graph_moe_route_p16(struct ggml_context * ctx, struct ggml_tensor * logits, ptlf_moe_route_args_t * args, struct ggml_tensor * * out_weights) {
    ptlf_graph_check(logits);
    struct ggml_tensor * ids_shape = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, args->n_expert_used, logits->ne[1]);
    struct ggml_tensor * w_shape = ggml_new_tensor_2d(ctx, GGML_TYPE_PTLF16, args->n_expert_used, logits->ne[1]);
    struct ggml_tensor * ids = ggml_map_custom2(ctx, ids_shape, logits, ptlf_graph_moe_route_ids_op, GGML_N_TASKS_MAX, args);
    (*out_weights) = ggml_map_custom3(ctx, w_shape, logits, ids, ptlf_graph_moe_route_w_op, GGML_N_TASKS_MAX, args);
    return ids;
}
// Pure-PTLF16 MUL_MAT_ID (ptlf_moe.v): flat row map e*n+r
static inline void ptlf_graph_moe_mmid_native_op(struct ggml_tensor * dst, const struct ggml_tensor * shape, const struct ggml_tensor * x, const struct ggml_tensor * ids, int ith, int nth, void * userdata) {
    ((void)(shape));
    const ptlf_moe_native_tensor_t * W = ((const ptlf_moe_native_tensor_t *)(userdata));
    const size_t n = W->n_rows;
    const size_t ne0 = W->n_cols;
    const size_t E = W->n_experts;
    const size_t nk = ((size_t)(ids->ne[0]));
    const size_t nt = ((size_t)(ids->ne[1]));
    if (((nt == 0) || ((nk == 0) || (E == 0)))) {
        return;
    }
    const size_t k_in = (((size_t)(x->ne[1])) / nt);
    const size_t r0 = ((n * ((size_t)(ith))) / ((size_t)(nth)));
    const size_t r1 = ((n * ((size_t)((ith + 1)))) / ((size_t)(nth)));
    if ((r0 >= r1)) {
        return;
    }
    const int32_t * id_ptr = ((const int32_t *)(ids->data));
    size_t * counts = ((size_t *)(calloc(E, sizeof(size_t))));
    size_t * offs = ((size_t *)(calloc((E + 1), sizeof(size_t))));
    size_t * cursor = ((size_t *)(calloc(E, sizeof(size_t))));
    size_t * pairs = ((size_t *)(malloc(((nk * nt) * sizeof(size_t)))));
    for (size_t t = 0; (t < nt); (++t)) {
        for (size_t k = 0; (k < nk); (++k)) {
            int32_t e = id_ptr[((t * nk) + k)];
            if (((e >= 0) && (((size_t)(e)) < E))) {
                (counts[e]++);
            }
        }
    }
    for (size_t e = 0; (e < E); (++e)) {
        offs[(e + 1)] = (offs[e] + counts[e]);
        cursor[e] = offs[e];
    }
    for (size_t t = 0; (t < nt); (++t)) {
        for (size_t k = 0; (k < nk); (++k)) {
            int32_t e = id_ptr[((t * nk) + k)];
            if (((e >= 0) && (((size_t)(e)) < E))) {
                pairs[(cursor[e]++)] = ((t * nk) + k);
            }
        }
    }
    const uint16_t * x_data = ((const uint16_t *)(x->data));
    uint16_t * dst_data = ((uint16_t *)(dst->data));
    for (size_t e = 0; (e < E); (++e)) {
        if ((counts[e] == 0)) {
            continue;
        }
        const uint16_t * W_e = (W->data + ((e * n) * ne0));
        for (size_t p = offs[e]; (p < offs[(e + 1)]); (++p)) {
            const size_t slot = pairs[p];
            const size_t t = (slot / nk);
            const size_t k = (slot % nk);
            const size_t x_row = ((k_in == 1) ? t : ((t * k_in) + k));
            ptlf_p16_gemv((dst_data + (slot * n)), W_e, (x_data + (x_row * ne0)), n, ne0, r0, r1);
        }
    }
    free(pairs);
    free(cursor);
    free(offs);
    free(counts);
}
static inline struct ggml_tensor * ptlf_graph_moe_mmid_native(struct ggml_context * ctx, ptlf_moe_native_tensor_t * W, struct ggml_tensor * x, struct ggml_tensor * ids) {
    ptlf_graph_check(x);
    struct ggml_tensor * shape = ggml_new_tensor_2d(ctx, GGML_TYPE_PTLF16, ((int64_t)(W->n_rows)), (ids->ne[0] * ids->ne[1]));
    return ggml_map_custom3(ctx, shape, x, ids, ptlf_graph_moe_mmid_native_op, GGML_N_TASKS_MAX, W);
}
/* Packed m-format MUL_MAT_ID (ptlf_moe.v): flat repacked m12 rows [e*n, (e+1)*n) against m8 chain */
static inline void ptlf_graph_moe_mmid_m32_op(struct ggml_tensor * dst, const struct ggml_tensor * shape, const struct ggml_tensor * x_m7, const struct ggml_tensor * ids, int ith, int nth, void * userdata) {
    ((void)(shape));
    const ptlf_moe_quant_tensor_t * Wm = ((const ptlf_moe_quant_tensor_t *)(userdata));
    const ptlf_quant_tensor_t * W = (&Wm->flat);
    const size_t n = Wm->n_rows;
    const size_t E = Wm->n_experts;
    const size_t nb = W->n_blocks_per_row;
    const size_t nb_pow2 = (W->nb_pow2 ? W->nb_pow2 : ptlf_nb_pow2(nb, NULL));
    const size_t stride = ptlf_m7_packed_stride(W->n_cols);
    const int sh_chunk = (int)ptlf_ext_m_q8_chunk_shift((int32_t)W->bpw, (int32_t)nb);
    const uint16_t r_sT = p16_code_r(W->s_T);
    const int32_t r_sT_off = (int32_t)r_sT - PTLF_BIAS16;
    const size_t nk = ((size_t)(ids->ne[0]));
    const size_t nt = ((size_t)(ids->ne[1]));
    if (((nt == 0) || ((nk == 0) || (E == 0)))) {
        return;
    }
    const size_t k_in = (((size_t)(x_m7->ne[1])) / nt);
    size_t r0 = 0, r1 = 0;
    ptlf_thread_row_bounds_4(n, ith, nth, &r0, &r1);
    if ((r0 >= r1)) {
        return;
    }
    const int32_t * id_ptr = ((const int32_t *)(ids->data));
    size_t * counts = ((size_t *)(calloc(E, sizeof(size_t))));
    size_t * offs = ((size_t *)(calloc((E + 1), sizeof(size_t))));
    size_t * cursor = ((size_t *)(calloc(E, sizeof(size_t))));
    size_t * pairs = ((size_t *)(malloc(((nk * nt) * sizeof(size_t)))));
    for (size_t t = 0; (t < nt); (++t)) {
        for (size_t k = 0; (k < nk); (++k)) {
            int32_t e = id_ptr[((t * nk) + k)];
            if (((e >= 0) && (((size_t)(e)) < E))) {
                (counts[e]++);
            }
        }
    }
    for (size_t e = 0; (e < E); (++e)) {
        offs[(e + 1)] = (offs[e] + counts[e]);
        cursor[e] = offs[e];
    }
    for (size_t t = 0; (t < nt); (++t)) {
        for (size_t k = 0; (k < nk); (++k)) {
            int32_t e = id_ptr[((t * nk) + k)];
            if (((e >= 0) && (((size_t)(e)) < E))) {
                pairs[(cursor[e]++)] = ((t * nk) + k);
            }
        }
    }
    uint16_t * dst_data = ((uint16_t *)(dst->data));
    const size_t elem_sz = (W->bpw >= 9) ? sizeof(int16_t) : sizeof(int8_t);
    const size_t unp_bytes = nb * 128u * elem_sz;
    int16_t w_stk[16384];
    void * w_heap = (unp_bytes > sizeof(w_stk)) ? malloc(unp_bytes) : NULL;
    void * w_unp  = w_heap ? w_heap : (void *)w_stk;
    const size_t wpb = (size_t)ptlf_ext_m_poly_words_per_blk((int32_t)W->bpw);
    for (size_t e = 0; (e < E); (++e)) {
        if ((counts[e] == 0)) {
            continue;
        }
        const size_t base_r = (e * n);
        size_t r = r0;
        for (; r < r1; ) {
            const size_t fr = base_r + r;
            if (((fr & 3u) == 0u) && (r + 4u <= r1) && (fr + 4u <= W->n_rows4)) {
                size_t p = offs[e];
                if (W->q_u32 != NULL && counts[e] > 2u) {
                    const uint32_t * wu32_tile = W->q_u32 + (fr * nb) * wpb;
                    if (W->bpw >= 9) ptlf_unpack_tile4_poly_m9_i16((int16_t *)w_unp, wu32_tile, nb);
                    else             ptlf_unpack_tile4_poly_i8((int8_t *)w_unp, wu32_tile, nb, W->bpw);
                    for (; p + 2u <= offs[e + 1]; p += 2u) {
                        const size_t slot0 = pairs[p], slot1 = pairs[p + 1];
                        const size_t x_row0 = (k_in == 1) ? (slot0 / nk) : ((slot0 / nk) * k_in + (slot0 % nk));
                        const size_t x_row1 = (k_in == 1) ? (slot1 / nk) : ((slot1 / nk) * k_in + (slot1 % nk));
                        uint16_t out_pair[2][4];
                        ptlf_gemm_tile4x2_raw_q8(
                            out_pair, W, fr, w_unp, sh_chunk, r_sT, r_sT_off,
                            0, PTLF_ONE16, 0, PTLF_ONE16, 0,
                            ((const uint8_t *)x_m7->data) + x_row0 * stride,
                            ((const uint8_t *)x_m7->data) + x_row1 * stride, nb, nb_pow2);
                        memcpy(dst_data + slot0 * n + r, out_pair[0], 4 * sizeof(uint16_t));
                        memcpy(dst_data + slot1 * n + r, out_pair[1], 4 * sizeof(uint16_t));
                    }
                    for (; p < offs[e + 1]; ++p) {
                        const size_t slot = pairs[p];
                        const size_t x_row = (k_in == 1) ? (slot / nk) : ((slot / nk) * k_in + (slot % nk));
                        uint16_t out4[4];
                        ptlf_gemm_tile4x1_raw_q8(
                            out4, W, fr, w_unp, sh_chunk, r_sT, r_sT_off,
                            0, PTLF_ONE16, 0, ((const uint8_t *)x_m7->data) + x_row * stride, nb, nb_pow2);
                        memcpy(dst_data + slot * n + r, out4, 4 * sizeof(uint16_t));
                    }
                } else {
                    for (; p + 2u <= offs[e + 1]; p += 2u) {
                        const size_t slot0 = pairs[p], slot1 = pairs[p + 1];
                        const size_t x_row0 = (k_in == 1) ? (slot0 / nk) : ((slot0 / nk) * k_in + (slot0 % nk));
                        const size_t x_row1 = (k_in == 1) ? (slot1 / nk) : ((slot1 / nk) * k_in + (slot1 % nk));
                        uint16_t out_pair[2][4];
                        ptlf_gemm_tile4x2_q8(
                            out_pair, W, fr, sh_chunk, r_sT, r_sT_off,
                            0, PTLF_ONE16, 0, PTLF_ONE16, 0,
                            ((const uint8_t *)x_m7->data) + x_row0 * stride,
                            ((const uint8_t *)x_m7->data) + x_row1 * stride, nb, nb_pow2);
                        memcpy(dst_data + slot0 * n + r, out_pair[0], 4 * sizeof(uint16_t));
                        memcpy(dst_data + slot1 * n + r, out_pair[1], 4 * sizeof(uint16_t));
                    }
                    for (; p < offs[e + 1]; ++p) {
                        const size_t slot = pairs[p];
                        const size_t x_row = (k_in == 1) ? (slot / nk) : ((slot / nk) * k_in + (slot % nk));
                        uint16_t out4[4];
                        ptlf_gemm_tile4x1_q8(
                            out4, W, fr, sh_chunk, r_sT, r_sT_off,
                            0, PTLF_ONE16, 0, ((const uint8_t *)x_m7->data) + x_row * stride, nb, nb_pow2);
                        memcpy(dst_data + slot * n + r, out4, 4 * sizeof(uint16_t));
                    }
                }
                r += 4u;
            } else {
                for (size_t p = offs[e]; p < offs[e + 1]; ++p) {
                    const size_t slot = pairs[p];
                    const size_t x_row = (k_in == 1) ? (slot / nk) : ((slot / nk) * k_in + (slot % nk));
                    dst_data[slot * n + r] = ptlf_gemm_row1_q8(
                        W, fr, sh_chunk, r_sT, r_sT_off, 0, PTLF_ONE16, 0,
                        ((const uint8_t *)x_m7->data) + x_row * stride, nb, nb_pow2);
                }
                ++r;
            }
        }
    }
    free(w_heap);
    free(pairs);
    free(cursor);
    free(offs);
    free(counts);
}
static inline struct ggml_tensor * ptlf_graph_moe_mmid_m32(struct ggml_context * ctx, ptlf_moe_quant_tensor_t * Wm, struct ggml_tensor * x_m7, struct ggml_tensor * ids) {
    struct ggml_tensor * shape = ggml_new_tensor_2d(ctx, GGML_TYPE_PTLF16, ((int64_t)(Wm->n_rows)), (ids->ne[0] * ids->ne[1]));
    return ggml_map_custom3(ctx, shape, x_m7, ids, ptlf_graph_moe_mmid_m32_op, GGML_N_TASKS_MAX, Wm);
}
static inline void ptlf_graph_moe_scale_tok_op(struct ggml_tensor * dst, const struct ggml_tensor * x, const struct ggml_tensor * s_rms, int ith, int nth, void * userdata) {
    ((void)(userdata));
    const size_t n = ((size_t)(x->ne[0]));
    const size_t n_slots = ((size_t)(x->ne[1]));
    const size_t nt = ((size_t)(s_rms->ne[1]));
    if (((nt == 0) || (n_slots < nt))) {
        return;
    }
    const size_t nk = (n_slots / nt);
    const size_t s0 = ((n_slots * ((size_t)(ith))) / ((size_t)(nth)));
    const size_t s1 = ((n_slots * ((size_t)((ith + 1)))) / ((size_t)(nth)));
    const uint16_t * sr = ((const uint16_t *)(s_rms->data));
    for (size_t slot = s0; (slot < s1); (++slot)) {
        const uint16_t sc = sr[(slot / nk)];
        const uint16_t * px = (((const uint16_t *)(x->data)) + (slot * n));
        uint16_t * pd = (((uint16_t *)(dst->data)) + (slot * n));
        for (size_t i = 0; (i < n); (++i)) {
            pd[i] = p16_mul(px[i], sc);
        }
    }
}
static inline struct ggml_tensor * ptlf_graph_moe_scale_tok(struct ggml_context * ctx, struct ggml_tensor * x, struct ggml_tensor * s_rms) {
    return ggml_map_custom2(ctx, x, s_rms, ptlf_graph_moe_scale_tok_op, GGML_N_TASKS_MAX, NULL);
}
static inline void ptlf_graph_moe_bias_add_op(struct ggml_tensor * dst, const struct ggml_tensor * x, const struct ggml_tensor * ids, int ith, int nth, void * userdata) {
    const uint16_t * bias = ((const uint16_t *)(userdata));
    const size_t n = ((size_t)(x->ne[0]));
    const size_t n_slots = ((size_t)((ggml_nelements(x) / x->ne[0])));
    const int32_t * id_ptr = ((const int32_t *)(ids->data));
    const uint16_t * px = ((const uint16_t *)(x->data));
    uint16_t * pd = ((uint16_t *)(dst->data));
    const size_t s0 = ((n_slots * ((size_t)(ith))) / ((size_t)(nth)));
    const size_t s1 = ((n_slots * ((size_t)((ith + 1)))) / ((size_t)(nth)));
    for (size_t s = s0; (s < s1); (++s)) {
        const int32_t e = id_ptr[s];
        const uint16_t * bx = (bias + (((size_t)(e)) * n));
        const uint16_t * sx = (px + (s * n));
        uint16_t * dx = (pd + (s * n));
        ptlf_p16_add_vec(dx, sx, bx, n);
    }
}
static inline struct ggml_tensor * ptlf_graph_moe_bias_add(struct ggml_context * ctx, struct ggml_tensor * x, struct ggml_tensor * ids, const uint16_t * bias) {
    if ((!bias)) {
        return x;
    }
    ptlf_graph_check(x);
    return ggml_map_custom2(ctx, x, ids, ptlf_graph_moe_bias_add_op, GGML_N_TASKS_MAX, ((void *)(((uintptr_t)(bias)))));
}
static inline void ptlf_graph_swiglu_clamped_op(struct ggml_tensor * dst, const struct ggml_tensor * gate, const struct ggml_tensor * up, int ith, int nth, void * userdata) {
    const ptlf_packed_layer_t * ly = ((const ptlf_packed_layer_t *)(userdata));
    const int32_t alpha = ((int32_t)(ly->swiglu_alpha));
    const int32_t limit = ((int32_t)(ly->swiglu_limit));
    const size_t n = ((size_t)(ggml_nelements(gate)));
    const size_t i0 = ((n * ((size_t)(ith))) / ((size_t)(nth)));
    const size_t i1 = ((n * ((size_t)((ith + 1)))) / ((size_t)(nth)));
    const uint16_t * pg = ((const uint16_t *)(gate->data));
    const uint16_t * pu = ((const uint16_t *)(up->data));
    uint16_t * pd = ((uint16_t *)(dst->data));
    for (size_t i = i0; (i < i1); (++i)) {
        pd[i] = ((uint16_t)(ptlf_ext_p16_swiglu_clamped_z(((int32_t)(pg[i])), ((int32_t)(pu[i])), alpha, limit)));
    }
}
static inline struct ggml_tensor * ptlf_graph_swiglu_clamped(struct ggml_context * ctx, struct ggml_tensor * gate, struct ggml_tensor * up, ptlf_packed_layer_t * ly) {
    ptlf_graph_check(gate);
    ptlf_graph_check(up);
    return ggml_map_custom2(ctx, gate, up, ptlf_graph_swiglu_clamped_op, GGML_N_TASKS_MAX, ly);
}
static inline void ptlf_graph_moe_combine_p16_op(struct ggml_tensor * dst, const struct ggml_tensor * shape, const struct ggml_tensor * exp_out, const struct ggml_tensor * weights, int ith, int nth, void * userdata) {
    ((void)(shape));
    ((void)(userdata));
    const size_t n = ((size_t)(exp_out->ne[0]));
    const size_t nk = ((size_t)(weights->ne[0]));
    const size_t nt = ((size_t)(weights->ne[1]));
    const size_t total = (nt * n);
    const size_t i0 = ((total * ((size_t)(ith))) / ((size_t)(nth)));
    const size_t i1 = ((total * ((size_t)((ith + 1)))) / ((size_t)(nth)));
    const uint16_t * eo = ((const uint16_t *)(exp_out->data));
    const uint16_t * wt = ((const uint16_t *)(weights->data));
    uint16_t * out = ((uint16_t *)(dst->data));
    for (size_t idx = i0; (idx < i1); (++idx)) {
        const size_t t = (idx / n);
        const size_t c = (idx % n);
        uint16_t acc = 0;
        for (size_t k = 0; (k < nk); (++k)) {
            acc = p16_add(acc, p16_mul(wt[((t * nk) + k)], eo[((((t * nk) + k) * n) + c)]));
        }
        out[idx] = acc;
    }
}
static inline struct ggml_tensor * ptlf_graph_moe_combine_p16(struct ggml_context * ctx, struct ggml_tensor * exp_out, struct ggml_tensor * weights) {
    struct ggml_tensor * shape = ggml_new_tensor_2d(ctx, GGML_TYPE_PTLF16, exp_out->ne[0], weights->ne[1]);
    return ggml_map_custom3(ctx, shape, exp_out, weights, ptlf_graph_moe_combine_p16_op, GGML_N_TASKS_MAX, NULL);
}
// Pure log-domain PTLF16 Gemma 4 ops (ptlf_pure_log.v): tanh, gelu_tanh, GeGLU, softcap
/* p16_tanh, p16_gelu_tanh, p16_geglu, p16_softcap defined in ELF64 .o */
static inline void ptlf_graph_geglu_op(struct ggml_tensor * dst, const struct ggml_tensor * gate, const struct ggml_tensor * up, int ith, int nth, void * userdata) {
    ((void)(userdata));
    const size_t n = ((size_t)(ggml_nelements(gate)));
    const size_t i0 = ((n * ((size_t)(ith))) / ((size_t)(nth)));
    const size_t i1 = ((n * ((size_t)((ith + 1)))) / ((size_t)(nth)));
    const uint16_t * pg = ((const uint16_t *)(gate->data));
    const uint16_t * pu = ((const uint16_t *)(up->data));
    uint16_t * pd = ((uint16_t *)(dst->data));
    for (size_t i = i0; (i < i1); (++i)) {
        pd[i] = p16_geglu(pg[i], pu[i]);
    }
}
static inline struct ggml_tensor * ptlf_graph_geglu(struct ggml_context * ctx, struct ggml_tensor * gate, struct ggml_tensor * up) {
    ptlf_graph_check(gate);
    ptlf_graph_check(up);
    return ggml_map_custom2(ctx, gate, up, ptlf_graph_geglu_op, GGML_N_TASKS_MAX, NULL);
}
static inline void ptlf_graph_softcap_op(struct ggml_tensor * dst, const struct ggml_tensor * x, int ith, int nth, void * userdata) {
    const uint16_t cap = (*((const uint16_t *)(userdata)));
    const size_t n = ((size_t)(ggml_nelements(x)));
    const size_t i0 = ((n * ((size_t)(ith))) / ((size_t)(nth)));
    const size_t i1 = ((n * ((size_t)((ith + 1)))) / ((size_t)(nth)));
    const uint16_t * px = ((const uint16_t *)(x->data));
    uint16_t * pd = ((uint16_t *)(dst->data));
    for (size_t i = i0; (i < i1); (++i)) {
        pd[i] = p16_softcap(px[i], cap);
    }
}
static inline struct ggml_tensor * ptlf_graph_softcap(struct ggml_context * ctx, struct ggml_tensor * x, uint16_t * cap_ptr) {
    ptlf_graph_check(x);
    return ggml_map_custom1(ctx, x, ptlf_graph_softcap_op, GGML_N_TASKS_MAX, cap_ptr);
}
// Qwen3.5 full-attention Q-gate split + sigmoid gate (pure log-domain PTLF16)
static inline void ptlf_graph_qgate_extract_q_op(struct ggml_tensor * dst, const struct ggml_tensor * shape, const struct ggml_tensor * q_full, int ith, int nth, void * userdata) {
    ((void)(shape));
    const ptlf_packed_layer_t * ly = ((const ptlf_packed_layer_t *)(userdata));
    const int64_t n_tok = q_full->ne[1];
    const int64_t t0 = ((n_tok * ith) / nth);
    const int64_t t1 = ((n_tok * (ith + 1)) / nth);
    const size_t nh = ((size_t)(ly->n_head));
    const size_t hd = ((size_t)(ly->head_dim));
    const uint16_t * src = ((const uint16_t *)(q_full->data));
    uint16_t * pd = ((uint16_t *)(dst->data));
    for (int64_t t = t0; (t < t1); (++t)) {
        for (size_t h = 0; (h < nh); (++h)) {
            memcpy((pd + (((((size_t)(t)) * nh) + h) * hd)), (src + ((((((size_t)(t)) * 2) * nh) + (2 * h)) * hd)), (hd * sizeof(uint16_t)));
        }
    }
}
static inline void ptlf_graph_qgate_extract_g_op(struct ggml_tensor * dst, const struct ggml_tensor * shape, const struct ggml_tensor * q_full, int ith, int nth, void * userdata) {
    ((void)(shape));
    const ptlf_packed_layer_t * ly = ((const ptlf_packed_layer_t *)(userdata));
    const int64_t n_tok = q_full->ne[1];
    const int64_t t0 = ((n_tok * ith) / nth);
    const int64_t t1 = ((n_tok * (ith + 1)) / nth);
    const size_t nh = ((size_t)(ly->n_head));
    const size_t hd = ((size_t)(ly->head_dim));
    const uint16_t * src = ((const uint16_t *)(q_full->data));
    uint16_t * pd = ((uint16_t *)(dst->data));
    for (int64_t t = t0; (t < t1); (++t)) {
        for (size_t h = 0; (h < nh); (++h)) {
            memcpy((pd + (((((size_t)(t)) * nh) + h) * hd)), (src + (((((((size_t)(t)) * 2) * nh) + (2 * h)) + 1) * hd)), (hd * sizeof(uint16_t)));
        }
    }
}
static inline void ptlf_graph_mul_sigmoid_op(struct ggml_tensor * dst, const struct ggml_tensor * a, const struct ggml_tensor * b, int ith, int nth, void * userdata) {
    ((void)(userdata));
    const size_t n = ((size_t)(ggml_nelements(dst)));
    const size_t i0 = ((n * ((size_t)(ith))) / ((size_t)(nth)));
    const size_t i1 = ((n * ((size_t)((ith + 1)))) / ((size_t)(nth)));
    const uint16_t * pa = ((const uint16_t *)(a->data));
    const uint16_t * pb = ((const uint16_t *)(b->data));
    uint16_t * pd = ((uint16_t *)(dst->data));
    for (size_t i = i0; (i < i1); (++i)) {
        pd[i] = p16_mul(pa[i], p16_sigmoid(pb[i]));
    }
}
static inline struct ggml_tensor * ptlf_graph_mul_sigmoid(struct ggml_context * ctx, struct ggml_tensor * a, struct ggml_tensor * b) {
    ptlf_graph_check(a);
    ptlf_graph_check(b);
    return ggml_map_custom2(ctx, a, b, ptlf_graph_mul_sigmoid_op, GGML_N_TASKS_MAX, NULL);
}
static inline void ptlf_graph_unrot_mul_sigmoid_op(struct ggml_tensor * dst, const struct ggml_tensor * a_rot, const struct ggml_tensor * gate, int ith, int nth, void * userdata) {
    ((void)(userdata));
    const int64_t n_tok = a_rot->ne[1];
    const size_t n_cols = ((size_t)(a_rot->ne[0]));
    const int64_t t0 = ((n_tok * ith) / nth);
    const int64_t t1 = ((n_tok * (ith + 1)) / nth);
    const uint16_t * pa = ((const uint16_t *)(a_rot->data));
    const uint16_t * pg = ((const uint16_t *)(gate->data));
    uint16_t * pd = ((uint16_t *)(dst->data));
    for (int64_t t = t0; (t < t1); (++t)) {
        const uint16_t * ar = (pa + (((size_t)(t)) * n_cols));
        const uint16_t * gr = (pg + (((size_t)(t)) * n_cols));
        uint16_t * dr = (pd + (((size_t)(t)) * n_cols));
        for (size_t off = 0; (off < n_cols); off += 32) {
            size_t len = (((n_cols - off) < 32) ? (n_cols - off) : 32);
            if ((len == 32)) {
                uint16_t unrot[32];
                ptlf_unrot32_p16_simd(unrot, (ar + off));
                for (size_t i = 0; (i < 32); (++i)) {
                    dr[(off + i)] = p16_mul(unrot[i], p16_sigmoid(gr[(off + i)]));
                }
            } else {
                for (size_t i = 0; (i < len); (++i)) {
                    dr[(off + i)] = p16_mul(ar[(off + i)], p16_sigmoid(gr[(off + i)]));
                }
            }
        }
    }
}
static inline struct ggml_tensor * ptlf_graph_unrot_mul_sigmoid(struct ggml_context * ctx, struct ggml_tensor * a_rot, struct ggml_tensor * gate) {
    ptlf_graph_check(a_rot);
    ptlf_graph_check(gate);
    return ggml_map_custom2(ctx, a_rot, gate, ptlf_graph_unrot_mul_sigmoid_op, GGML_N_TASKS_MAX, NULL);
}
// Gated DeltaNet / Qwen3.5 recurrent ops (ptlf_deltanet.v, pure log-domain PTLF16)
static inline void ptlf_graph_dn_extract_z_op(struct ggml_tensor * dst, const struct ggml_tensor * shape, const struct ggml_tensor * qkvz, int ith, int nth, void * userdata) {
    ((void)(shape));
    const ptlf_packed_layer_t * ly = ((const ptlf_packed_layer_t *)(userdata));
    const int64_t n_tok = qkvz->ne[1];
    const int64_t t0 = ((n_tok * ith) / nth);
    const int64_t t1 = ((n_tok * (ith + 1)) / nth);
    const size_t n_z = (((size_t)(ly->dn_head_v_dim)) * ((size_t)(ly->dn_n_v_heads)));
    const size_t src_cols = ((size_t)(qkvz->ne[0]));
    const size_t off = (src_cols - n_z);
    const uint16_t * src = ((const uint16_t *)(qkvz->data));
    uint16_t * pd = ((uint16_t *)(dst->data));
    for (int64_t t = t0; (t < t1); (++t)) {
        memcpy((pd + (((size_t)(t)) * n_z)), ((src + (((size_t)(t)) * src_cols)) + off), (n_z * sizeof(uint16_t)));
    }
}
static inline void ptlf_graph_dn_concat_ba_op(struct ggml_tensor * dst, const struct ggml_tensor * shape, const struct ggml_tensor * beta, const struct ggml_tensor * alpha, int ith, int nth, void * userdata) {
    ((void)(shape));
    ((void)(userdata));
    const int64_t n_tok = beta->ne[1];
    const int64_t t0 = ((n_tok * ith) / nth);
    const int64_t t1 = ((n_tok * (ith + 1)) / nth);
    const size_t nh = ((size_t)(beta->ne[0]));
    const uint16_t * pb = ((const uint16_t *)(beta->data));
    const uint16_t * pa = ((const uint16_t *)(alpha->data));
    uint16_t * pd = ((uint16_t *)(dst->data));
    for (int64_t t = t0; (t < t1); (++t)) {
        memcpy((pd + ((((size_t)(t)) * 2) * nh)), (pb + (((size_t)(t)) * nh)), (nh * sizeof(uint16_t)));
        memcpy(((pd + ((((size_t)(t)) * 2) * nh)) + nh), (pa + (((size_t)(t)) * nh)), (nh * sizeof(uint16_t)));
    }
}
static inline void ptlf_graph_dn_conv_silu_op(struct ggml_tensor * dst, const struct ggml_tensor * shape, const struct ggml_tensor * qkv, const struct ggml_tensor * t_pos, int ith, int nth, void * userdata) {
    ((void)(shape));
    ptlf_packed_layer_t * ly = ((ptlf_packed_layer_t *)(userdata));
    const int64_t n_tok = qkv->ne[1];
    const size_t conv_ch = ((size_t)(dst->ne[0]));
    const size_t src_cols = ((size_t)(qkv->ne[0]));
    const int d_conv = ly->dn_d_conv;
    const int hist_len = ((d_conv > 1) ? (d_conv - 1) : 0);
    const size_t c0 = ((conv_ch * ((size_t)(ith))) / ((size_t)(nth)));
    const size_t c1 = ((conv_ch * ((size_t)((ith + 1)))) / ((size_t)(nth)));
    const int32_t pos0 = ((t_pos && (t_pos->data && (n_tok > 0))) ? ((const int32_t *)(t_pos->data))[0] : (-1));
    if (((pos0 == 0) && ((hist_len > 0) && ly->dn_conv_state))) {
        memset((ly->dn_conv_state + (c0 * ((size_t)(hist_len)))), 0, (((c1 - c0) * ((size_t)(hist_len))) * sizeof(uint16_t)));
    }
    const uint16_t * src = ((const uint16_t *)(qkv->data));
    uint16_t * pd = ((uint16_t *)(dst->data));
    for (size_t c = c0; (c < c1); (++c)) {
        uint16_t * st = (ly->dn_conv_state ? (ly->dn_conv_state + (c * ((size_t)(hist_len)))) : NULL);
        const uint16_t * kw = (ly->ssm_conv1d + (c * ((size_t)(d_conv))));
        for (int64_t t = 0; (t < n_tok); (++t)) {
            uint16_t x_cur = src[((((size_t)(t)) * src_cols) + c)];
            uint16_t acc = 0;
            for (int j = 0; (j < hist_len); (++j)) {
                acc = ((uint16_t)(ptlf_ext_dn_conv_mac_p16(((int32_t)(acc)), ((int32_t)(st[j])), ((int32_t)(kw[j])))));
            }
            acc = ((uint16_t)(ptlf_ext_dn_conv_mac_p16(((int32_t)(acc)), ((int32_t)(x_cur)), ((int32_t)(kw[hist_len])))));
            pd[((((size_t)(t)) * conv_ch) + c)] = p16_silu(acc);
            if (((hist_len > 0) && st)) {
                for (int j = 0; ((j + 1) < hist_len); (++j)) {
                    st[j] = st[(j + 1)];
                }
                st[(hist_len - 1)] = x_cur;
            }
        }
    }
}
static inline void ptlf_graph_dn_rec_op(struct ggml_tensor * dst, const struct ggml_tensor * z, const struct ggml_tensor * conv_qkv, const struct ggml_tensor * ba, int ith, int nth, void * userdata) {
    ptlf_packed_layer_t * ly = ((ptlf_packed_layer_t *)(userdata));
    const int64_t n_tok = z->ne[1];
    const int dk = ly->dn_head_k_dim;
    const int dv = ly->dn_head_v_dim;
    const int n_kh = ly->dn_n_k_heads;
    const int n_vh = ly->dn_n_v_heads;
    const size_t key_dim = (((size_t)(dk)) * ((size_t)(n_kh)));
    const size_t val_dim = (((size_t)(dv)) * ((size_t)(n_vh)));
    const size_t conv_ch = ((size_t)(conv_qkv->ne[0]));
    const int h0 = ((n_vh * ith) / nth);
    const int h1 = ((n_vh * (ith + 1)) / nth);
    const int32_t pos0 = ((ly->t_pos_cur && (ly->t_pos_cur->data && (n_tok > 0))) ? ((const int32_t *)(ly->t_pos_cur->data))[0] : (-1));
    const uint16_t inv_sqrt_dk = p16_inv_sqrt_dim(dk);
    const uint16_t inv_dv = p16_div(PTLF_ONE16, p16_of_pos_int(dv));
    const int max_d = ((dk > dv) ? dk : dv);
    uint16_t q_stk[256];
    uint16_t k_stk[256];
    uint16_t y_stk[256];
    uint16_t p_stk[256];
    uint16_t * q_buf = ((dk <= 256) ? q_stk : ((uint16_t *)(malloc((((size_t)(dk)) * sizeof(uint16_t))))));
    uint16_t * k_buf = ((dk <= 256) ? k_stk : ((uint16_t *)(malloc((((size_t)(dk)) * sizeof(uint16_t))))));
    uint16_t * y_buf = ((dv <= 256) ? y_stk : ((uint16_t *)(malloc((((size_t)(dv)) * sizeof(uint16_t))))));
    uint16_t * p_buf = ((max_d <= 256) ? p_stk : ((uint16_t *)(malloc((((size_t)(max_d)) * sizeof(uint16_t))))));
    const uint16_t * p_conv = ((const uint16_t *)(conv_qkv->data));
    const uint16_t * p_z = ((const uint16_t *)(z->data));
    const uint16_t * p_ba = ((const uint16_t *)(ba->data));
    uint16_t * p_dst = ((uint16_t *)(dst->data));
    for (int h = h0; (h < h1); (++h)) {
        const int hk = (h % n_kh);
        uint16_t * S_h = (ly->dn_rec_state + ((((size_t)(h)) * ((size_t)(dk))) * ((size_t)(dv))));
        if ((pos0 == 0)) {
            memset(S_h, 0, ((((size_t)(dk)) * ((size_t)(dv))) * sizeof(uint16_t)));
        }
        for (int64_t t = 0; (t < n_tok); (++t)) {
            const uint16_t * crow = (p_conv + (((size_t)(t)) * conv_ch));
            const uint16_t * q_in = (crow + (((size_t)(hk)) * ((size_t)(dk))));
            const uint16_t * k_in = ((crow + key_dim) + (((size_t)(hk)) * ((size_t)(dk))));
            const uint16_t * v_in = ((crow + (2 * key_dim)) + (((size_t)(h)) * ((size_t)(dv))));
            const uint16_t * z_in = ((p_z + (((size_t)(t)) * val_dim)) + (((size_t)(h)) * ((size_t)(dv))));
            const uint16_t * bar = (p_ba + (((size_t)(t)) * ((size_t)((2 * n_vh)))));
            uint16_t beta = ((uint16_t)(ptlf_ext_dn_beta_p16(((int32_t)(bar[h])))));
            uint16_t dt_b = (ly->ssm_dt ? ly->ssm_dt[h] : 0);
            uint16_t decay = ((uint16_t)(ptlf_ext_dn_decay_p16(((int32_t)(bar[(n_vh + h)])), ((int32_t)(dt_b)), ((int32_t)(ly->ssm_a[h])))));
            for (int i = 0; (i < dk); (++i)) {
                p_buf[i] = p16_mul(q_in[i], q_in[i]);
            }
            uint16_t q_sc = p16_mul(p16_rsqrt(p16_add(ptlf_p16_sum_n_vec(p_buf, ((size_t)(dk))), ly->dn_eps)), inv_sqrt_dk);
            for (int i = 0; (i < dk); (++i)) {
                q_buf[i] = p16_mul(q_in[i], q_sc);
            }
            for (int i = 0; (i < dk); (++i)) {
                p_buf[i] = p16_mul(k_in[i], k_in[i]);
            }
            uint16_t k_inv = p16_rsqrt(p16_add(ptlf_p16_sum_n_vec(p_buf, ((size_t)(dk))), ly->dn_eps));
            for (int i = 0; (i < dk); (++i)) {
                k_buf[i] = p16_mul(k_in[i], k_inv);
            }
            for (int j = 0; (j < dv); (++j)) {
                uint16_t * row = (S_h + (((size_t)(j)) * ((size_t)(dk))));
                for (int i = 0; (i < dk); (++i)) {
                    row[i] = p16_mul(row[i], decay);
                    p_buf[i] = p16_mul(row[i], k_buf[i]);
                }
                uint16_t v_pred = ptlf_p16_sum_n_vec(p_buf, ((size_t)(dk)));
                uint16_t delta_j = ((uint16_t)(ptlf_ext_dn_delta_err_p16(((int32_t)(beta)), ((int32_t)(v_in[j])), ((int32_t)(v_pred)))));
                for (int i = 0; (i < dk); (++i)) {
                    row[i] = ((uint16_t)(ptlf_ext_dn_state_update_p16(((int32_t)(row[i])), ((int32_t)(k_buf[i])), ((int32_t)(delta_j)))));
                    p_buf[i] = p16_mul(row[i], q_buf[i]);
                }
                y_buf[j] = ptlf_p16_sum_n_vec(p_buf, ((size_t)(dk)));
            }
            for (int j = 0; (j < dv); (++j)) {
                p_buf[j] = p16_mul(y_buf[j], y_buf[j]);
            }
            uint16_t y_irms = p16_rsqrt(p16_add(p16_mul(ptlf_p16_sum_n_vec(p_buf, ((size_t)(dv))), inv_dv), ly->dn_eps));
            uint16_t * drow = ((p_dst + (((size_t)(t)) * val_dim)) + (((size_t)(h)) * ((size_t)(dv))));
            for (int j = 0; (j < dv); (++j)) {
                uint16_t yn = p16_mul(y_buf[j], y_irms);
                if (ly->ssm_norm) {
                    yn = p16_mul(yn, ly->ssm_norm[j]);
                }
                drow[j] = ((uint16_t)(ptlf_ext_dn_out_gate_p16(((int32_t)(yn)), ((int32_t)(z_in[j])))));
            }
        }
    }
    if ((q_buf != q_stk)) {
        free(q_buf);
    }
    if ((k_buf != k_stk)) {
        free(k_buf);
    }
    if ((y_buf != y_stk)) {
        free(y_buf);
    }
    if ((p_buf != p_stk)) {
        free(p_buf);
    }
}
static inline struct ggml_tensor * ptlf_graph_deltanet(struct ggml_context * ctx, ptlf_packed_layer_t * ly, struct ggml_tensor * qkv_in, struct ggml_tensor * z, struct ggml_tensor * ba, struct ggml_tensor * t_pos) {
    ptlf_graph_check(qkv_in);
    ptlf_graph_check(z);
    ptlf_graph_check(ba);
    const int64_t conv_ch = (((((int64_t)(ly->dn_head_k_dim)) * ((int64_t)(ly->dn_n_k_heads))) * 2) + (((int64_t)(ly->dn_head_v_dim)) * ((int64_t)(ly->dn_n_v_heads))));
    struct ggml_tensor * conv_shape = ggml_new_tensor_2d(ctx, GGML_TYPE_PTLF16, conv_ch, qkv_in->ne[1]);
    struct ggml_tensor * conv_qkv = ggml_map_custom3(ctx, conv_shape, qkv_in, t_pos, ptlf_graph_dn_conv_silu_op, GGML_N_TASKS_MAX, ly);
    return ggml_map_custom3(ctx, z, conv_qkv, ba, ptlf_graph_dn_rec_op, GGML_N_TASKS_MAX, ly);
}
// Native PTLF16 graph ops (no m-format quantization/rotation)
static inline void ptlf_graph_embed_p16_op(struct ggml_tensor * dst, const struct ggml_tensor * shape, const struct ggml_tensor * t_tokens, int ith, int nth, void * userdata) {
    ((void)(shape));
    const ptlf_packed_model_t * pm = ((const ptlf_packed_model_t *)(userdata));
    const int32_t * toks = ((const int32_t *)(t_tokens->data));
    const int64_t n_tokens = t_tokens->ne[0];
    const int64_t t0 = ((n_tokens * ith) / nth);
    const int64_t t1 = ((n_tokens * (ith + 1)) / nth);
    for (int64_t t = t0; (t < t1); (++t)) {
        uint16_t * dst_row = (((uint16_t *)(dst->data)) + (((size_t)(t)) * pm->n_embd));
        const uint16_t * src_row = (pm->tok_embd + (((size_t)(toks[t])) * pm->n_embd));
        if ((pm->embd_scale_p16 != 0)) {
            for (int c = 0; (c < pm->n_embd); (++c)) {
                dst_row[c] = p16_mul(src_row[c], pm->embd_scale_p16);
            }
        } else {
            memcpy(dst_row, src_row, (((size_t)(pm->n_embd)) * sizeof(uint16_t)));
        }
    }
}
static inline struct ggml_tensor * ptlf_graph_embed_p16(struct ggml_context * ctx, ptlf_packed_model_t * pm, struct ggml_tensor * t_tokens, int64_t n_tokens) {
    struct ggml_tensor * shape = ggml_new_tensor_2d(ctx, GGML_TYPE_PTLF16, pm->n_embd, n_tokens);
    return ggml_map_custom2(ctx, shape, t_tokens, ptlf_graph_embed_p16_op, GGML_N_TASKS_MAX, pm);
}
static inline void ptlf_graph_rmsnorm_p16_op(struct ggml_tensor * dst, const struct ggml_tensor * x, int ith, int nth, void * userdata) {
    const ptlf_rmsnorm_args_t * args = ((const ptlf_rmsnorm_args_t *)(userdata));
    const int64_t ne0 = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const uint16_t n_p16 = p16_of_pos_int(((int32_t)(ne0)));
    const int64_t t0 = ((n_tokens * ith) / nth);
    const int64_t t1 = ((n_tokens * (ith + 1)) / nth);
    uint16_t * sq = ((uint16_t *)(malloc((((size_t)(ne0)) * sizeof(uint16_t)))));
    for (int64_t t = t0; (t < t1); (++t)) {
        const uint16_t * px = (((const uint16_t *)(x->data)) + (((size_t)(t)) * ne0));
        uint16_t * pd = (((uint16_t *)(dst->data)) + (((size_t)(t)) * ne0));
        ptlf_p16_mul_vec(sq, px, px, ((size_t)(ne0)));
        uint16_t mean_sq = p16_div(p16_sum_n(sq, ((size_t)(ne0))), n_p16);
        uint16_t irms = p16_rsqrt(p16_add(mean_sq, args->eps));
        for (int64_t i = 0; (i < ne0); (++i)) {
            pd[i] = p16_mul(px[i], irms);
        }
        if (args->gamma) {
            ptlf_p16_mul_vec(pd, pd, args->gamma, ((size_t)(ne0)));
        }
    }
    free(sq);
}
static inline struct ggml_tensor * ptlf_graph_rmsnorm_p16(struct ggml_context * ctx, struct ggml_tensor * x, ptlf_rmsnorm_args_t * args) {
    ptlf_graph_check(x);
    return ggml_map_custom1(ctx, x, ptlf_graph_rmsnorm_p16_op, GGML_N_TASKS_MAX, args);
}
static inline void ptlf_graph_native_gemm_op(struct ggml_tensor * dst, const struct ggml_tensor * shape, const struct ggml_tensor * x, int ith, int nth, void * userdata) {
    ((void)(shape));
    const ptlf_native_tensor_t * W = ((const ptlf_native_tensor_t *)(userdata));
    const size_t n_rows = W->n_rows;
    const size_t n_cols = W->n_cols;
    const size_t n_tokens = ((size_t)(x->ne[1]));
    const size_t r0 = ((n_rows * ((size_t)(ith))) / ((size_t)(nth)));
    const size_t r1 = ((n_rows * ((size_t)((ith + 1)))) / ((size_t)(nth)));
    if ((n_tokens == 1)) {
        ptlf_p16_gemv(((uint16_t *)(dst->data)), W->data, ((const uint16_t *)(x->data)), n_rows, n_cols, r0, r1);
    } else {
        ptlf_p16_gemm(((uint16_t *)(dst->data)), W->data, ((const uint16_t *)(x->data)), n_rows, n_cols, n_tokens, r0, r1);
    }
}
static inline struct ggml_tensor * ptlf_graph_native_gemm(struct ggml_context * ctx, ptlf_native_tensor_t * W, struct ggml_tensor * x) {
    struct ggml_tensor * shape = ggml_new_tensor_2d(ctx, GGML_TYPE_PTLF16, ((int64_t)(W->n_rows)), x->ne[1]);
    return ggml_map_custom2(ctx, shape, x, ptlf_graph_native_gemm_op, GGML_N_TASKS_MAX, W);
}
static inline void ptlf_graph_native_kv_push_op(struct ggml_tensor * dst, const struct ggml_tensor * k_rope, const struct ggml_tensor * v, const struct ggml_tensor * t_tokens, int ith, int nth, void * userdata) {
    ptlf_packed_layer_t * ly = ((ptlf_packed_layer_t *)(userdata));
    const int32_t * toks = ((const int32_t *)(t_tokens->data));
    const int64_t n_tokens = t_tokens->ne[0];
    const int64_t kv_dim = k_rope->ne[0];
    const int hd = ly->head_dim;
    const int n_kv = ly->n_head_kv;
    const int32_t * poss = ((ly->t_pos_cur && ly->t_pos_cur->data) ? ((const int32_t *)(ly->t_pos_cur->data)) : NULL);
    const int reset_seq = (poss && ((n_tokens > 0) && (poss[0] == 0)));
    const int h0 = ((int)(((n_kv * ith) / nth)));
    const int h1 = ((int)(((n_kv * (ith + 1)) / nth)));
    for (int h = h0; (h < h1); (++h)) {
        ptlf_radix_p16_head_t * kh = (&ly->kv_heads_p16[h]);
        if ((!kh->root)) {
            kh->root = ptlf_radix_p16_new();
        }
        if (reset_seq) {
            kh->seq_len = 0;
        }
        size_t need = (kh->seq_len + ((size_t)(n_tokens)));
        if ((need > kh->seq_cap)) {
            size_t nc = (need * 2);
            kh->seq = ((ptlf_radix_p16_node_t * *)(realloc(kh->seq, (nc * sizeof(ptlf_radix_p16_node_t *)))));
            kh->seq_cap = nc;
        }
        if ((((size_t)(n_tokens)) > kh->batch_cap)) {
            kh->batch_start = ((size_t *)(realloc(kh->batch_start, (((size_t)(n_tokens)) * sizeof(size_t)))));
            kh->batch_pos = ((size_t *)(realloc(kh->batch_pos, (((size_t)(n_tokens)) * sizeof(size_t)))));
            kh->batch_cap = ((size_t)(n_tokens));
        }
        size_t seq_base = 0;
        ptlf_radix_p16_node_t * cur = ((kh->seq_len == 0) ? kh->root : kh->seq[(kh->seq_len - 1)]);
        for (int64_t t = 0; (t < n_tokens); (++t)) {
            if ((poss && (poss[t] == 0))) {
                seq_base = kh->seq_len;
                cur = kh->root;
            }
            cur = ptlf_radix_p16_get_or_add(cur, toks[t]);
            if ((!cur->has_val)) {
                cur->k = ((uint16_t *)(malloc((((size_t)(hd)) * sizeof(uint16_t)))));
                cur->v = ((uint16_t *)(malloc((((size_t)(hd)) * sizeof(uint16_t)))));
                memcpy(cur->k, ((((const uint16_t *)(k_rope->data)) + (((size_t)(t)) * kv_dim)) + (h * hd)), (((size_t)(hd)) * sizeof(uint16_t)));
                memcpy(cur->v, ((((const uint16_t *)(v->data)) + (((size_t)(t)) * kv_dim)) + (h * hd)), (((size_t)(hd)) * sizeof(uint16_t)));
                cur->has_val = 1;
            }
            kh->batch_start[t] = seq_base;
            kh->batch_pos[t] = kh->seq_len;
            kh->seq[(kh->seq_len++)] = cur;
        }
    }
    if (((ith == 0) && ((n_tokens > 0) && dst->data))) {
        ((uint16_t *)(dst->data))[0] = 0;
    }
}
static inline void ptlf_graph_native_radix_attn_op(struct ggml_tensor * dst, const struct ggml_tensor * shape, const struct ggml_tensor * q_rope, const struct ggml_tensor * kv_sync, int ith, int nth, void * userdata) {
    ((void)(shape));
    ((void)(kv_sync));
    const ptlf_packed_layer_t * ly = ((const ptlf_packed_layer_t *)(userdata));
    const int n_head = ly->n_head;
    const int kv_group = (n_head / ly->n_head_kv);
    const int hd = ly->head_dim;
    const int64_t q_dim = q_rope->ne[0];
    const int64_t n_tokens = q_rope->ne[1];
#if defined(PTLF_HAVE_CUDA)
    if (((n_tokens > 0) && ((hd <= 256) && ptlf_cuda_enabled()))) {
        if ((ith > 0)) {
            return;
        }
        const int nhkv_c = ly->n_head_kv;
        const size_t nkv_c = (&ly->kv_heads_p16[0])->seq_len;
        if ((nkv_c > 0)) {
            const size_t kv_dim_c = (((size_t)(nhkv_c)) * ((size_t)(hd)));
            uint16_t * k_cu = ((uint16_t *)(malloc(((nkv_c * kv_dim_c) * sizeof(uint16_t)))));
            uint16_t * v_cu = ((uint16_t *)(malloc(((nkv_c * kv_dim_c) * sizeof(uint16_t)))));
            uint32_t * cs_cu = ((uint32_t *)(malloc((((size_t)(n_tokens)) * sizeof(uint32_t)))));
            uint32_t * cl_cu = ((uint32_t *)(malloc((((size_t)(n_tokens)) * sizeof(uint32_t)))));
            if ((k_cu && (v_cu && (cs_cu && cl_cu)))) {
                for (int kh_i = 0; (kh_i < nhkv_c); (++kh_i)) {
                    const ptlf_radix_p16_head_t * kh_c = (&ly->kv_heads_p16[kh_i]);
                    for (size_t ci = 0; (ci < nkv_c); (++ci)) {
                        uint16_t * dk = ((k_cu + (ci * kv_dim_c)) + (((size_t)(kh_i)) * ((size_t)(hd))));
                        uint16_t * dv = ((v_cu + (ci * kv_dim_c)) + (((size_t)(kh_i)) * ((size_t)(hd))));
                        memcpy(dk, kh_c->seq[ci]->k, (((size_t)(hd)) * sizeof(uint16_t)));
                        memcpy(dv, kh_c->seq[ci]->v, (((size_t)(hd)) * sizeof(uint16_t)));
                    }
                }
                const ptlf_radix_p16_head_t * kh0_c = (&ly->kv_heads_p16[0]);
                for (int64_t tc = 0; (tc < n_tokens); (++tc)) {
                    const size_t cs0 = kh0_c->batch_start[tc];
                    const size_t ce0 = kh0_c->batch_pos[tc];
                    cs_cu[tc] = ((uint32_t)(cs0));
                    cl_cu[tc] = ((uint32_t)(((ce0 >= cs0) ? ((ce0 - cs0) + 1) : 1)));
                }
                int fa_ok = ptlf_cuda_flash_attn_run(((uint16_t *)(dst->data)), ((const uint16_t *)(q_rope->data)), k_cu, v_cu, cs_cu, cl_cu, ly->attn_sinks, ly->attn_scale, ((uint32_t)(n_tokens)), ((uint32_t)(nkv_c)), ((uint32_t)(n_head)), ((uint32_t)(nhkv_c)), ((uint32_t)(hd)));
                free(k_cu);
                free(v_cu);
                free(cs_cu);
                free(cl_cu);
                if (fa_ok) {
                    return;
                }
            }
        }
    }
#endif
    const int64_t total = (n_tokens * n_head);
    const int64_t j_init = (int64_t)ptlf_ext_ptlf_attn_sched_init((int32_t)ith);
    const int64_t j_step = (int64_t)ptlf_ext_ptlf_attn_sched_step((int32_t)nth);
    uint16_t scores_stk[512], probs_stk[512], vcol_stk[512];
    uint16_t * scores_heap = NULL;
    uint16_t * probs_heap  = NULL;
    uint16_t * vcol_heap   = NULL;
    size_t heap_cap = 0;
    for (int64_t j = j_init; (j < total); j += j_step) {
        const int64_t t = (j / n_head);
        const int h = ((int)((j % n_head)));
        const int kh_idx = (h / kv_group);
        const ptlf_radix_p16_head_t * kh = (&ly->kv_heads_p16[kh_idx]);
        const size_t c_start = (ly->non_causal ? 0u : kh->batch_start[t]);
        const size_t c_end = (size_t)ptlf_ext_ptlf_attn_ctx_end(ly->non_causal != 0, (int32_t)kh->batch_pos[t], (int32_t)kh->seq_len);
        const size_t n_ctx = ((c_end >= c_start) ? ((c_end - c_start) + 1) : 1);
        const uint16_t * qt_h = ((((const uint16_t *)(q_rope->data)) + (((size_t)(t)) * q_dim)) + (h * hd));
        uint16_t * scores = scores_stk;
        uint16_t * probs  = probs_stk;
        uint16_t * v_col  = vcol_stk;
        if (n_ctx > 512u) {
            if (n_ctx > heap_cap) {
                free(scores_heap);
                free(probs_heap);
                free(vcol_heap);
                heap_cap = n_ctx;
                scores_heap = (uint16_t *)malloc(heap_cap * sizeof(uint16_t));
                probs_heap  = (uint16_t *)malloc(heap_cap * sizeof(uint16_t));
                vcol_heap   = (uint16_t *)malloc(heap_cap * sizeof(uint16_t));
            }
            scores = scores_heap;
            probs  = probs_heap;
            v_col  = vcol_heap;
        }
        for (size_t c = 0; (c < n_ctx); (++c)) {
            scores[c] = ptlf_p16_dot_vec(qt_h, kh->seq[(c_start + c)]->k, ((size_t)(hd)));
        }
        if (ly->attn_scale != PTLF_ONE16) {
            ptlf_p16_mul_scalar_vec(scores, scores, ly->attn_scale, n_ctx);
        }
        if (ly->attn_sinks) {
            ptlf_softmax_with_sink(probs, scores, n_ctx, ly->attn_sinks[h]);
        } else {
            vk_softmax(probs, scores, n_ctx);
        }
        uint16_t * out_h = ((((uint16_t *)(dst->data)) + (((size_t)(t)) * q_dim)) + (h * hd));
        for (int i = 0; (i < hd); (++i)) {
            for (size_t c = 0; (c < n_ctx); (++c)) {
                v_col[c] = kh->seq[(c_start + c)]->v[i];
            }
            out_h[i] = ptlf_p16_dot_vec(probs, v_col, n_ctx);
        }
    }
    free(scores_heap);
    free(probs_heap);
    free(vcol_heap);
}
static inline struct ggml_tensor * ptlf_graph_native_radix_attn_with_sync(struct ggml_context * ctx, ptlf_packed_layer_t * ly, struct ggml_tensor * q_rope, struct ggml_tensor * k_rope, struct ggml_tensor * v, struct ggml_tensor * t_tokens, struct ggml_tensor * * out_kv_sync) {
    struct ggml_tensor * kv_sync = ggml_map_custom3(ctx, k_rope, v, t_tokens, ptlf_graph_native_kv_push_op, GGML_N_TASKS_MAX, ly);
    if (out_kv_sync) {
        (*out_kv_sync) = kv_sync;
    }
    struct ggml_tensor * out_shape = ggml_new_tensor_2d(ctx, GGML_TYPE_PTLF16, q_rope->ne[0], q_rope->ne[1]);
    return ggml_map_custom3(ctx, out_shape, q_rope, kv_sync, ptlf_graph_native_radix_attn_op, GGML_N_TASKS_MAX, ly);
}
static inline struct ggml_tensor * ptlf_graph_native_radix_attn(struct ggml_context * ctx, ptlf_packed_layer_t * ly, struct ggml_tensor * q_rope, struct ggml_tensor * k_rope, struct ggml_tensor * v, struct ggml_tensor * t_tokens) {
    return ptlf_graph_native_radix_attn_with_sync(ctx, ly, q_rope, k_rope, v, t_tokens, NULL);
}
static inline struct ggml_tensor * ptlf_graph_native_radix_attn_shared(struct ggml_context * ctx, ptlf_packed_layer_t * ly, struct ggml_tensor * q_rope, struct ggml_tensor * kv_sync) {
    struct ggml_tensor * out_shape = ggml_new_tensor_2d(ctx, GGML_TYPE_PTLF16, q_rope->ne[0], q_rope->ne[1]);
    return ggml_map_custom3(ctx, out_shape, q_rope, kv_sync, ptlf_graph_native_radix_attn_op, GGML_N_TASKS_MAX, ly);
}
// Pure log-domain PTLF16 ops for AltUp, Laurel, PLE, and Dual-FFN MoE
static inline void ptlf_graph_scale_p16_op(struct ggml_tensor * dst, const struct ggml_tensor * x, int ith, int nth, void * userdata) {
    const uint16_t s = ((uint16_t)(((uintptr_t)(userdata))));
    const size_t n = ((size_t)(ggml_nelements(x)));
    const size_t i0 = ((n * ((size_t)(ith))) / ((size_t)(nth)));
    const size_t i1 = ((n * ((size_t)((ith + 1)))) / ((size_t)(nth)));
    const uint16_t * src = ((const uint16_t *)(x->data));
    uint16_t * out = ((uint16_t *)(dst->data));
    for (size_t i = i0; (i < i1); (++i)) {
        out[i] = p16_mul(src[i], s);
    }
}
static inline struct ggml_tensor * ptlf_graph_scale_p16(struct ggml_context * ctx, struct ggml_tensor * x, uint16_t s) {
    ptlf_graph_check(x);
    return ggml_map_custom1(ctx, x, ptlf_graph_scale_p16_op, GGML_N_TASKS_MAX, ((void *)(((uintptr_t)(s)))));
}
static inline void ptlf_graph_mul_row_p16_op(struct ggml_tensor * dst, const struct ggml_tensor * x, int ith, int nth, void * userdata) {
    const uint16_t * vec = ((const uint16_t *)(userdata));
    const size_t ne0 = ((size_t)(x->ne[0]));
    const size_t nrows = ((size_t)(ggml_nrows(x)));
    const size_t r0 = ((nrows * ((size_t)(ith))) / ((size_t)(nth)));
    const size_t r1 = ((nrows * ((size_t)((ith + 1)))) / ((size_t)(nth)));
    for (size_t r = r0; (r < r1); (++r)) {
        ptlf_p16_mul_vec((((uint16_t *)(dst->data)) + (r * ne0)), (((const uint16_t *)(x->data)) + (r * ne0)), vec, ne0);
    }
}
static inline struct ggml_tensor * ptlf_graph_mul_row_p16(struct ggml_context * ctx, struct ggml_tensor * x, const uint16_t * vec) {
    ptlf_graph_check(x);
    if ((!vec)) {
        return x;
    }
    return ggml_map_custom1(ctx, x, ptlf_graph_mul_row_p16_op, GGML_N_TASKS_MAX, ((void *)(((intptr_t)(vec)))));
}
static inline void ptlf_graph_tanh_p16_op(struct ggml_tensor * dst, const struct ggml_tensor * x, int ith, int nth, void * userdata) {
    ((void)(userdata));
    const size_t n = ((size_t)(ggml_nelements(x)));
    const size_t i0 = ((n * ((size_t)(ith))) / ((size_t)(nth)));
    const size_t i1 = ((n * ((size_t)((ith + 1)))) / ((size_t)(nth)));
    const uint16_t * src = ((const uint16_t *)(x->data));
    uint16_t * out = ((uint16_t *)(dst->data));
    for (size_t i = i0; (i < i1); (++i)) {
        out[i] = p16_tanh(src[i]);
    }
}
static inline struct ggml_tensor * ptlf_graph_tanh_p16(struct ggml_context * ctx, struct ggml_tensor * x) {
    ptlf_graph_check(x);
    return ggml_map_custom1(ctx, x, ptlf_graph_tanh_p16_op, GGML_N_TASKS_MAX, NULL);
}
static inline void ptlf_graph_gelu_p16_op(struct ggml_tensor * dst, const struct ggml_tensor * x, int ith, int nth, void * userdata) {
    ((void)(userdata));
    const size_t n = ((size_t)(ggml_nelements(x)));
    const size_t i0 = ((n * ((size_t)(ith))) / ((size_t)(nth)));
    const size_t i1 = ((n * ((size_t)((ith + 1)))) / ((size_t)(nth)));
    const uint16_t * src = ((const uint16_t *)(x->data));
    uint16_t * out = ((uint16_t *)(dst->data));
    for (size_t i = i0; (i < i1); (++i)) {
        out[i] = p16_gelu_tanh(src[i]);
    }
}
static inline struct ggml_tensor * ptlf_graph_gelu_p16(struct ggml_context * ctx, struct ggml_tensor * x) {
    ptlf_graph_check(x);
    return ggml_map_custom1(ctx, x, ptlf_graph_gelu_p16_op, GGML_N_TASKS_MAX, NULL);
}
static inline void ptlf_graph_add_one_p16_op(struct ggml_tensor * dst, const struct ggml_tensor * x, int ith, int nth, void * userdata) {
    ((void)(userdata));
    const size_t n = ((size_t)(ggml_nelements(x)));
    const size_t i0 = ((n * ((size_t)(ith))) / ((size_t)(nth)));
    const size_t i1 = ((n * ((size_t)((ith + 1)))) / ((size_t)(nth)));
    const uint16_t * src = ((const uint16_t *)(x->data));
    uint16_t * out = ((uint16_t *)(dst->data));
    for (size_t i = i0; (i < i1); (++i)) {
        out[i] = p16_add(src[i], PTLF_ONE16);
    }
}
static inline struct ggml_tensor * ptlf_graph_add_one_p16(struct ggml_context * ctx, struct ggml_tensor * x) {
    ptlf_graph_check(x);
    return ggml_map_custom1(ctx, x, ptlf_graph_add_one_p16_op, GGML_N_TASKS_MAX, NULL);
}
static inline void ptlf_graph_add_scale_inv_sqrt2_op(struct ggml_tensor * dst, const struct ggml_tensor * a, const struct ggml_tensor * b, int ith, int nth, void * userdata) {
    ((void)(userdata));
    const uint16_t inv_sq2 = p16_rsqrt(p16_of_pos_int(2));
    const size_t n = ((size_t)(ggml_nelements(a)));
    const size_t i0 = ((n * ((size_t)(ith))) / ((size_t)(nth)));
    const size_t i1 = ((n * ((size_t)((ith + 1)))) / ((size_t)(nth)));
    const uint16_t * pa = ((const uint16_t *)(a->data));
    const uint16_t * pb = ((const uint16_t *)(b->data));
    uint16_t * pd = ((uint16_t *)(dst->data));
    ptlf_p16_add_vec(pd + i0, pa + i0, pb + i0, i1 - i0);
    ptlf_p16_mul_scalar_vec(pd + i0, pd + i0, inv_sq2, i1 - i0);
}
static inline struct ggml_tensor * ptlf_graph_add_scale_inv_sqrt2(struct ggml_context * ctx, struct ggml_tensor * a, struct ggml_tensor * b) {
    ptlf_graph_check(a);
    ptlf_graph_check(b);
    return ggml_map_custom2(ctx, a, b, ptlf_graph_add_scale_inv_sqrt2_op, GGML_N_TASKS_MAX, NULL);
}
static inline void ptlf_graph_ple_combine_op(struct ggml_tensor * dst, const struct ggml_tensor * shape, const struct ggml_tensor * proj, const struct ggml_tensor * t_tokens, int ith, int nth, void * userdata) {
    ((void)(shape));
    const ptlf_packed_model_t * pm = ((const ptlf_packed_model_t *)(userdata));
    const size_t d_ple = ((size_t)(pm->n_embd_per_layer));
    const size_t n_lay = ((size_t)(pm->n_layer));
    const size_t n_tok = ((size_t)(t_tokens->ne[0]));
    const size_t total = (n_lay * n_tok);
    const size_t j0 = ((total * ((size_t)(ith))) / ((size_t)(nth)));
    const size_t j1 = ((total * ((size_t)((ith + 1)))) / ((size_t)(nth)));
    const int32_t * toks = ((const int32_t *)(t_tokens->data));
    const uint16_t tok_sc = p16_sqrt(p16_of_pos_int(((int32_t)(d_ple))));
    const uint16_t proj_sc = p16_rsqrt(p16_of_pos_int(((int32_t)(pm->n_embd))));
    const uint16_t inv_sq2 = p16_rsqrt(p16_of_pos_int(2));
    const uint16_t d_p16 = p16_of_pos_int(((int32_t)(d_ple)));
    uint16_t * tmp = ((uint16_t *)(malloc((d_ple * sizeof(uint16_t)))));
    uint16_t * sq = ((uint16_t *)(malloc((d_ple * sizeof(uint16_t)))));
    for (size_t j = j0; (j < j1); (++j)) {
        const size_t l = (j / n_tok);
        const size_t t = (j % n_tok);
        const uint16_t * p_src = (((const uint16_t *)(proj->data)) + (((t * n_lay) + l) * d_ple));
        for (size_t c = 0; (c < d_ple); (++c)) {
            tmp[c] = p16_mul(p_src[c], proj_sc);
        }
        ptlf_p16_mul_vec(sq, tmp, tmp, d_ple);
        uint16_t mean_sq = p16_div(p16_sum_n(sq, d_ple), d_p16);
        uint16_t irms = p16_rsqrt(p16_add(mean_sq, pm->eps_p16));
        for (size_t c = 0; (c < d_ple); (++c)) {
            tmp[c] = p16_mul(tmp[c], irms);
        }
        if (pm->per_layer_proj_norm) {
            ptlf_p16_mul_vec(tmp, tmp, pm->per_layer_proj_norm, d_ple);
        }
        const uint16_t * e_src = (pm->per_layer_tok_embd + (((((size_t)(toks[t])) * n_lay) + l) * d_ple));
        uint16_t * out = (((uint16_t *)(dst->data)) + (((l * n_tok) + t) * d_ple));
        for (size_t c = 0; (c < d_ple); (++c)) {
            out[c] = p16_mul(p16_add(tmp[c], p16_mul(e_src[c], tok_sc)), inv_sq2);
        }
    }
    free(sq);
    free(tmp);
}
static inline struct ggml_tensor * ptlf_graph_gemm_or_native(
        struct ggml_context * ctx, ptlf_quant_tensor_t * Wq, ptlf_native_tensor_t * Wr, struct ggml_tensor * x) {
    if (Wq && Wq->n_rows > 0) {
        return ptlf_graph_gemm(ctx, Wq, ptlf_graph_pack_m7_ex(ctx, x, 1, 0));
    }
    return ptlf_graph_native_gemm(ctx, Wr, x);
}
static inline struct ggml_tensor * ptlf_graph_ple_precompute(struct ggml_context * ctx, ptlf_packed_model_t * pm, struct ggml_tensor * x0, struct ggml_tensor * t_tokens) {
    struct ggml_tensor * proj = ptlf_graph_gemm_or_native(ctx, (&pm->per_layer_model_proj), (&pm->per_layer_model_proj_raw), x0);
    struct ggml_tensor * shape = ggml_new_tensor_2d(ctx, GGML_TYPE_PTLF16, pm->n_embd_per_layer, (t_tokens->ne[0] * pm->n_layer));
    return ggml_map_custom3(ctx, shape, proj, t_tokens, ptlf_graph_ple_combine_op, GGML_N_TASKS_MAX, pm);
}
static inline void ptlf_graph_altup_expand_op(struct ggml_tensor * dst, const struct ggml_tensor * shape, const struct ggml_tensor * x0, int ith, int nth, void * userdata) {
    ((void)(shape));
    const ptlf_packed_model_t * pm = ((const ptlf_packed_model_t *)(userdata));
    const size_t n_embd = ((size_t)(pm->n_embd));
    const size_t n_tok = ((size_t)(x0->ne[1]));
    const size_t n_alt = ((size_t)(pm->n_altup));
    const size_t t0 = ((n_tok * ((size_t)(ith))) / ((size_t)(nth)));
    const size_t t1 = ((n_tok * ((size_t)((ith + 1)))) / ((size_t)(nth)));
    uint16_t * sq = ((uint16_t *)(malloc((n_embd * sizeof(uint16_t)))));
    uint16_t * tmp = ((uint16_t *)(malloc((n_embd * sizeof(uint16_t)))));
    for (size_t t = t0; (t < t1); (++t)) {
        const uint16_t * xt = (((const uint16_t *)(x0->data)) + (t * n_embd));
        uint16_t * dst0 = (((uint16_t *)(dst->data)) + (t * n_embd));
        memcpy(dst0, xt, (n_embd * sizeof(uint16_t)));
        ptlf_p16_mul_vec(sq, xt, xt, n_embd);
        uint16_t target_mag = p16_sqrt(p16_sum_n(sq, n_embd));
        for (size_t s = 1; (s < n_alt); (++s)) {
            const uint16_t * W = (pm->altup_proj_raw.data + (((s - 1) * n_embd) * n_embd));
            for (size_t r = 0; (r < n_embd); (++r)) {
                tmp[r] = ptlf_p16_dot_vec((W + (r * n_embd)), xt, n_embd);
            }
            ptlf_p16_mul_vec(sq, tmp, tmp, n_embd);
            uint16_t new_mag = p16_sqrt(p16_sum_n(sq, n_embd));
            uint16_t sc = ((p16_code_r(new_mag) != 0) ? p16_div(target_mag, new_mag) : PTLF_ONE16);
            uint16_t * dst_s = (((uint16_t *)(dst->data)) + (((s * n_tok) + t) * n_embd));
            for (size_t c = 0; (c < n_embd); (++c)) {
                dst_s[c] = p16_mul(tmp[c], sc);
            }
        }
    }
    free(tmp);
    free(sq);
}
static inline struct ggml_tensor * ptlf_graph_altup_expand(struct ggml_context * ctx, ptlf_packed_model_t * pm, struct ggml_tensor * x0) {
    struct ggml_tensor * shape = ggml_new_tensor_2d(ctx, GGML_TYPE_PTLF16, pm->n_embd, (x0->ne[1] * pm->n_altup));
    return ggml_map_custom2(ctx, shape, x0, ptlf_graph_altup_expand_op, GGML_N_TASKS_MAX, pm);
}
static inline void ptlf_graph_altup_predict_mix_op(struct ggml_tensor * dst, const struct ggml_tensor * streams, const struct ggml_tensor * all_coefs, int ith, int nth, void * userdata) {
    const ptlf_packed_model_t * pm = ((const ptlf_packed_model_t *)(userdata));
    const size_t n_embd = ((size_t)(pm->n_embd));
    const size_t n_alt = ((size_t)(pm->n_altup));
    const size_t n_tok = ((size_t)(all_coefs->ne[1]));
    const size_t total = (n_alt * n_tok);
    const size_t j0 = ((total * ((size_t)(ith))) / ((size_t)(nth)));
    const size_t j1 = ((total * ((size_t)((ith + 1)))) / ((size_t)(nth)));
    const uint16_t * src = ((const uint16_t *)(streams->data));
    const uint16_t * cf = ((const uint16_t *)(all_coefs->data));
    uint16_t * out = ((uint16_t *)(dst->data));
    for (size_t idx = j0; (idx < j1); (++idx)) {
        const size_t s = (idx / n_tok);
        const size_t t = (idx % n_tok);
        const uint16_t * cf_row = (cf + (((t * n_alt) + s) * n_alt));
        uint16_t * out_row = (out + (((s * n_tok) + t) * n_embd));
        for (size_t c = 0; (c < n_embd); (++c)) {
            uint16_t acc = 0;
            for (size_t j = 0; (j < n_alt); (++j)) {
                acc = p16_add(acc, p16_mul(cf_row[j], src[((((j * n_tok) + t) * n_embd) + c)]));
            }
            out_row[c] = p16_add(src[((((s * n_tok) + t) * n_embd) + c)], acc);
        }
    }
}
static inline struct ggml_tensor * ptlf_graph_altup_router_modalities(struct ggml_context * ctx, ptlf_packed_model_t * pm, ptlf_packed_layer_t * ly, struct ggml_tensor * x) {
    ly->altup_router_norm_args.n_cols = ((size_t)(pm->n_embd));
    ly->altup_router_norm_args.eps = pm->eps_p16;
    ly->altup_router_norm_args.gamma = ly->altup_router_norm;
    struct ggml_tensor * r_in = ptlf_graph_rmsnorm_p16(ctx, x, (&ly->altup_router_norm_args));
    r_in = ptlf_graph_scale_p16(ctx, r_in, p16_div(PTLF_ONE16, p16_of_pos_int(((int32_t)(pm->n_embd)))));
    return ptlf_graph_tanh_p16(ctx, ptlf_graph_gemm_or_native(ctx, (&ly->altup_router), (&ly->altup_router_raw), r_in));
}
static inline struct ggml_tensor * ptlf_graph_altup_predict(struct ggml_context * ctx, ptlf_packed_model_t * pm, ptlf_packed_layer_t * ly, struct ggml_tensor * streams, int32_t n_tok) {
    struct ggml_tensor * act = ggml_view_2d(ctx, streams, pm->n_embd, n_tok, streams->nb[1], ((((size_t)(pm->i_altup_act)) * ((size_t)(n_tok))) * streams->nb[1]));
    struct ggml_tensor * mod = ptlf_graph_altup_router_modalities(ctx, pm, ly, act);
    struct ggml_tensor * coefs = ptlf_graph_gemm_or_native(ctx, (&ly->altup_predict_coef), (&ly->altup_predict_coef_raw), mod);
    return ggml_map_custom2(ctx, streams, coefs, ptlf_graph_altup_predict_mix_op, GGML_N_TASKS_MAX, pm);
}
static inline void ptlf_graph_altup_correct_mix_op(struct ggml_tensor * dst, const struct ggml_tensor * preds, const struct ggml_tensor * activated, const struct ggml_tensor * all_coefs, int ith, int nth, void * userdata) {
    const ptlf_packed_model_t * pm = ((const ptlf_packed_model_t *)(userdata));
    const size_t n_embd = ((size_t)(pm->n_embd));
    const size_t n_alt = ((size_t)(pm->n_altup));
    const size_t i_act = ((size_t)(pm->i_altup_act));
    const size_t n_tok = ((size_t)(activated->ne[1]));
    const size_t total = (n_alt * n_tok);
    const size_t j0 = ((total * ((size_t)(ith))) / ((size_t)(nth)));
    const size_t j1 = ((total * ((size_t)((ith + 1)))) / ((size_t)(nth)));
    const uint16_t * pr = ((const uint16_t *)(preds->data));
    const uint16_t * ac = ((const uint16_t *)(activated->data));
    const uint16_t * cf = ((const uint16_t *)(all_coefs->data));
    uint16_t * out = ((uint16_t *)(dst->data));
    for (size_t idx = j0; (idx < j1); (++idx)) {
        const size_t s = (idx / n_tok);
        const size_t t = (idx % n_tok);
        const uint16_t coef = cf[((t * n_alt) + s)];
        const uint16_t * pr_act = (pr + (((i_act * n_tok) + t) * n_embd));
        const uint16_t * pr_s = (pr + (((s * n_tok) + t) * n_embd));
        const uint16_t * ac_t = (ac + (t * n_embd));
        uint16_t * out_s = (out + (((s * n_tok) + t) * n_embd));
        for (size_t c = 0; (c < n_embd); (++c)) {
            out_s[c] = (uint16_t)ptlf_ext_ptlf_altup_correct_elem((int32_t)pr_s[c], (int32_t)pr_act[c], (int32_t)ac_t[c], (int32_t)coef);
        }
    }
}
static inline struct ggml_tensor * ptlf_graph_altup_correct(struct ggml_context * ctx, ptlf_packed_model_t * pm, ptlf_packed_layer_t * ly, struct ggml_tensor * preds, struct ggml_tensor * activated) {
    struct ggml_tensor * mod = ptlf_graph_altup_router_modalities(ctx, pm, ly, activated);
    struct ggml_tensor * coefs = ptlf_graph_add_one_p16(ctx, ptlf_graph_gemm_or_native(ctx, (&ly->altup_correct_coef), (&ly->altup_correct_coef_raw), mod));
    return ggml_map_custom3(ctx, preds, activated, coefs, ptlf_graph_altup_correct_mix_op, GGML_N_TASKS_MAX, pm);
}
static inline void ptlf_graph_altup_ple_add_op(struct ggml_tensor * dst, const struct ggml_tensor * corrected, const struct ggml_tensor * ple_out, int ith, int nth, void * userdata) {
    const ptlf_packed_model_t * pm = ((const ptlf_packed_model_t *)(userdata));
    const size_t n_embd = ((size_t)(pm->n_embd));
    const size_t n_alt = ((size_t)(pm->n_altup));
    const size_t n_tok = ((size_t)(ple_out->ne[1]));
    const size_t total = (n_alt * n_tok);
    const size_t j0 = ((total * ((size_t)(ith))) / ((size_t)(nth)));
    const size_t j1 = ((total * ((size_t)((ith + 1)))) / ((size_t)(nth)));
    const uint16_t * src = ((const uint16_t *)(corrected->data));
    const uint16_t * ple = ((const uint16_t *)(ple_out->data));
    uint16_t * out = ((uint16_t *)(dst->data));
    for (size_t idx = j0; (idx < j1); (++idx)) {
        const size_t s = (idx / n_tok);
        const size_t t = (idx % n_tok);
        const uint16_t * src_s = (src + (((s * n_tok) + t) * n_embd));
        uint16_t * out_s = (out + (((s * n_tok) + t) * n_embd));
        if (ptlf_ext_ptlf_altup_is_active_stream((int32_t)s, (int32_t)pm->i_altup_act) != 0) {
            memcpy(out_s, src_s, (n_embd * sizeof(uint16_t)));
        } else {
            ptlf_p16_add_vec(out_s, src_s, (ple + (t * n_embd)), n_embd);
        }
    }
}
static inline struct ggml_tensor * ptlf_graph_altup_ple_add(struct ggml_context * ctx, ptlf_packed_model_t * pm, struct ggml_tensor * corrected, struct ggml_tensor * ple_out) {
    return ggml_map_custom2(ctx, corrected, ple_out, ptlf_graph_altup_ple_add_op, GGML_N_TASKS_MAX, pm);
}
static inline void ptlf_graph_altup_unembed_op(struct ggml_tensor * dst, const struct ggml_tensor * shape, const struct ggml_tensor * streams, int ith, int nth, void * userdata) {
    ((void)(shape));
    const ptlf_packed_model_t * pm = ((const ptlf_packed_model_t *)(userdata));
    const size_t n_embd = ((size_t)(pm->n_embd));
    const size_t n_alt = ((size_t)(pm->n_altup));
    const size_t i_act = ((size_t)(pm->i_altup_act));
    const size_t n_tok = ((size_t)(dst->ne[1]));
    const size_t t0 = ((n_tok * ((size_t)(ith))) / ((size_t)(nth)));
    const size_t t1 = ((n_tok * ((size_t)((ith + 1)))) / ((size_t)(nth)));
    const uint16_t inv_n = p16_div(PTLF_ONE16, p16_of_pos_int(((int32_t)(n_alt))));
    uint16_t * sq = ((uint16_t *)(malloc((n_embd * sizeof(uint16_t)))));
    uint16_t * tmp = ((uint16_t *)(malloc((n_embd * sizeof(uint16_t)))));
    uint16_t * acc = ((uint16_t *)(malloc((n_embd * sizeof(uint16_t)))));
    for (size_t t = t0; (t < t1); (++t)) {
        const uint16_t * act = (((const uint16_t *)(streams->data)) + (((i_act * n_tok) + t) * n_embd));
        ptlf_p16_mul_vec(sq, act, act, n_embd);
        uint16_t target_mag = p16_sqrt(p16_sum_n(sq, n_embd));
        const uint16_t * s0 = (((const uint16_t *)(streams->data)) + (t * n_embd));
        memcpy(acc, s0, (n_embd * sizeof(uint16_t)));
        for (size_t s = 1; (s < n_alt); (++s)) {
            const uint16_t * st = (((const uint16_t *)(streams->data)) + (((s * n_tok) + t) * n_embd));
            const uint16_t * W = (pm->altup_unembd_proj_raw.data + (((s - 1) * n_embd) * n_embd));
            for (size_t r = 0; (r < n_embd); (++r)) {
                tmp[r] = ptlf_p16_dot_vec((W + (r * n_embd)), st, n_embd);
            }
            ptlf_p16_mul_vec(sq, tmp, tmp, n_embd);
            uint16_t new_mag = p16_sqrt(p16_sum_n(sq, n_embd));
            uint16_t sc = ((p16_code_r(new_mag) != 0) ? p16_div(target_mag, new_mag) : PTLF_ONE16);
            for (size_t c = 0; (c < n_embd); (++c)) {
                acc[c] = p16_add(acc[c], p16_mul(tmp[c], sc));
            }
        }
        uint16_t * out_t = (((uint16_t *)(dst->data)) + (t * n_embd));
        for (size_t c = 0; (c < n_embd); (++c)) {
            out_t[c] = p16_mul(acc[c], inv_n);
        }
    }
    free(acc);
    free(tmp);
    free(sq);
}
static inline struct ggml_tensor * ptlf_graph_altup_unembed(struct ggml_context * ctx, ptlf_packed_model_t * pm, struct ggml_tensor * streams, int32_t n_tok) {
    struct ggml_tensor * shape = ggml_new_tensor_2d(ctx, GGML_TYPE_PTLF16, pm->n_embd, n_tok);
    return ggml_map_custom2(ctx, shape, streams, ptlf_graph_altup_unembed_op, GGML_N_TASKS_MAX, pm);
}
static inline struct ggml_tensor * ptlf_graph_laurel(struct ggml_context * ctx, ptlf_packed_model_t * pm, ptlf_packed_layer_t * ly, struct ggml_tensor * x_norm) {
    struct ggml_tensor * h = ptlf_graph_gemm_or_native(ctx, (&ly->laurel_l), (&ly->laurel_l_raw), x_norm);
    h = ptlf_graph_gemm_or_native(ctx, (&ly->laurel_r), (&ly->laurel_r_raw), h);
    if (ly->laurel_post_norm) {
        ly->laurel_post_norm_args.n_cols = ((size_t)(pm->n_embd));
        ly->laurel_post_norm_args.eps = pm->eps_p16;
        ly->laurel_post_norm_args.gamma = ly->laurel_post_norm;
        h = ptlf_graph_rmsnorm_p16(ctx, h, (&ly->laurel_post_norm_args));
    }
    return ptlf_graph_add(ctx, h, x_norm);
}
/* Fused single-pass Gate + Up + SwiGLU/GeGLU over shared m8 chain (ptlf_graph_ffn.v: ffn_glu_fused_eq) */
static inline void ptlf_graph_ffn_glu_fused_op(struct ggml_tensor * dst, const struct ggml_tensor * shape, const struct ggml_tensor * x_m7, const struct ggml_tensor * s_rms_t, int ith, int nth, void * userdata) {
    ((void)(shape));
    const ptlf_packed_layer_t * ly = ((const ptlf_packed_layer_t *)(userdata));
    const ptlf_quant_tensor_t * Wg = (&ly->w_gate);
    const ptlf_quant_tensor_t * Wu = (&ly->w_up);
    const int use_geglu = ly->use_geglu;
    const size_t n_rows = Wg->n_rows;
    const int64_t n_tokens = x_m7->ne[1];
    const size_t nb = Wg->n_blocks_per_row;
    const size_t nb_pow2 = (Wg->nb_pow2 ? Wg->nb_pow2 : ptlf_nb_pow2(nb, NULL));
    const size_t stride = ptlf_m7_packed_stride(Wg->n_cols);
    uint16_t s_rms_stk[4];
    const uint16_t * s_rms = NULL;
    if (s_rms_t == x_m7 && n_tokens > 0 && n_tokens <= 4) {
        const size_t nc_rms = ly->ffn_norm_args.n_cols;
        const size_t nb_rms = (nc_rms + 31u) / 32u;
        for (int64_t t = 0; t < n_tokens; ++t) {
            const uint8_t * base = ((const uint8_t *)x_m7->data) + (size_t)t * stride;
            s_rms_stk[t] = ptlf_m9_rms_scale_q8_simd(
                ly->ffn_norm_args.eps, ptlf_m8_tok_i16_c(base), ptlf_m8_tok_rel_c(base, nb_rms),
                ptlf_m8_tok_q_c(base, nb_rms), ptlf_m8_tok_nz_c(base, nb_rms), nb_rms, nc_rms);
        }
        s_rms = s_rms_stk;
    } else {
        s_rms = ((const uint16_t *)(s_rms_t->data));
    }
    const int sh_g = (int)ptlf_ext_m_q8_chunk_shift((int32_t)Wg->bpw, (int32_t)nb);
    const int sh_u = (int)ptlf_ext_m_q8_chunk_shift((int32_t)Wu->bpw, (int32_t)nb);
    const uint16_t r_sTg = p16_code_r(Wg->s_T);
    const uint16_t r_sTu = p16_code_r(Wu->s_T);
    const int32_t off_sTg = (int32_t)r_sTg - PTLF_BIAS16;
    const int32_t off_sTu = (int32_t)r_sTu - PTLF_BIAS16;
    const int has_srms = (s_rms != NULL);
    uint16_t * dst_p16 = (uint16_t *)dst->data;
    size_t r0 = 0, r1 = 0;
    const int use_m2_bp_tg = (Wg->bpw == 2 && Wu->bpw == 2 && Wg->m2_bp != NULL && Wu->m2_bp != NULL && n_tokens < 16);
    if (!use_m2_bp_tg && Wg->amx_b && Wu->amx_b) {
        ptlf_thread_row_bounds_16(n_rows, ith, nth, &r0, &r1);
    } else {
        ptlf_thread_row_bounds_4(n_rows, ith, nth, &r0, &r1);
    }
    size_t r = r0;
    if (use_m2_bp_tg && r + 4u <= r1 && r + 4u <= Wg->n_rows4 && r + 4u <= Wu->n_rows4) {
        const int sh_tot_g = sh_g + 3;
        const int sh_tot_u = sh_u + 3;
        for (; r + 4u <= r1 && r + 4u <= Wg->n_rows4 && r + 4u <= Wu->n_rows4; r += 4u) {
            const uint32_t * bpg = Wg->m2_bp + (r / 4u) * nb * 12u;
            const uint32_t * bpu = Wu->m2_bp + (r / 4u) * nb * 12u;
            const int16_t * wrg = Wg->w_rel + r * nb;
            const int16_t * wru = Wu->w_rel + r * nb;
            for (int64_t t = 0; t < n_tokens; ++t) {
                const uint8_t * base = ((const uint8_t *)x_m7->data) + (size_t)t * stride;
                const uint16_t rs0 = has_srms ? p16_code_r(s_rms[t]) : PTLF_ONE16;
                uint16_t * dst_m = dst_p16 + (size_t)t * n_rows + r;
                if ((has_srms && rs0 == 0) || !ptlf_m8_tok_nz_c(base, nb)) {
                    uint16_t zv = use_geglu ? p16_geglu(0, 0) : p16_swiglu(0, 0);
                    for (int ri = 0; ri < 4; ++ri) dst_m[ri] = zv;
                    continue;
                }
                const int32_t rsm_off = (int32_t)rs0 - PTLF_BIAS16;
                const int32_t q256 = ((int32_t)ptlf_m8_tok_q_c(base, nb)) * 256;
                const int8_t * xi8 = ptlf_m8_tok_i8_c(base, nb);
                const int16_t * xrel = ptlf_m8_tok_rel_c(base, nb);
                int32_t hg[4], hu[4];
                ptlf_isa_m2_bitnet_gemv_4x1(hg, bpg, wrg, xi8, xrel, nb, sh_g);
                ptlf_isa_m2_bitnet_gemv_4x1(hu, bpu, wru, xi8, xrel, nb, sh_u);
                const int16_t * hxi_g = Wg->corr_i8 ? ptlf_m8_tok_hxi16_c(base, nb) : NULL;
                const uint16_t * hxs_g = Wg->corr_i8 ? ptlf_m8_tok_hxscales_c(base, nb, nb_pow2) : NULL;
                const int16_t * hxi_u = Wu->corr_i8 ? ptlf_m8_tok_hxi16_c(base, nb) : NULL;
                const uint16_t * hxs_u = Wu->corr_i8 ? ptlf_m8_tok_hxscales_c(base, nb, nb_pow2) : NULL;
                for (int ri = 0; ri < 4; ++ri) {
                    const size_t rr = r + (size_t)ri;
                    uint16_t gv = (r_sTg == 0) ? 0 : ptlf_m_q8_encode_hsum(hg[ri], Wg->row_r_bias[rr] + q256 + off_sTg + rsm_off, sh_tot_g);
                    if (r_sTg != 0 && Wg->corr_i8 != NULL) gv = p16_add(gv, ptlf_corr_row_p16(Wg, rr, off_sTg, rsm_off, hxi_g, hxs_g));
                    uint16_t uv = (r_sTu == 0) ? 0 : ptlf_m_q8_encode_hsum(hu[ri], Wu->row_r_bias[rr] + q256 + off_sTu + rsm_off, sh_tot_u);
                    if (r_sTu != 0 && Wu->corr_i8 != NULL) uv = p16_add(uv, ptlf_corr_row_p16(Wu, rr, off_sTu, rsm_off, hxi_u, hxs_u));
                    dst_m[ri] = use_geglu ? p16_geglu(gv, uv) : p16_swiglu(gv, uv);
                }
            }
        }
    }
    if (!use_m2_bp_tg && Wg->amx_b && Wu->amx_b && (r & 15u) == 0u) {
        size_t r_amx_end = r1;
        if (Wg->n_rows16 < r_amx_end) r_amx_end = Wg->n_rows16;
        if (Wu->n_rows16 < r_amx_end) r_amx_end = Wu->n_rows16;
        r_amx_end = (r_amx_end / 16u) * 16u;
        if (r + 16u <= r_amx_end) {
            const int sh_tot_g = sh_g + 3;
            const int sh_tot_u = sh_u + 3;
            const int64_t t_amx_end = (ptlf_isa_amx_available() && n_tokens >= 16) ? ((n_tokens / 16) * 16) : 0;
            int ok_amx = 1;
            if (t_amx_end > 0) {
                uint8_t * a_u8    = (uint8_t *)malloc(nb * 512u);
                int16_t * a_rel16 = (int16_t *)malloc(nb * 16u * sizeof(int16_t));
                if (a_u8 && a_rel16) {
                    for (int64_t t = 0; t < t_amx_end; t += 16) {
                        uint16_t t_nz[16];
                        int32_t  t_q256[16];
                        int32_t  t_rsm_off[16];
                        ptlf_amx_pack_act16(a_u8, a_rel16, t_nz, t_q256, t_rsm_off, (const uint8_t *)x_m7->data, stride, s_rms, has_srms, nb, t);
                        for (size_t rr = r; rr + 16u <= r_amx_end; rr += 16u) {
                            const size_t p = rr / 16u;
                            int32_t hg[16][16], hu[16][16];
                            ptlf_isa_amx_gemm_16x16(hg, a_u8, a_rel16, Wg->amx_b + p * nb * 512u, Wg->amx_wsum128 + p * nb * 16u, Wg->amx_wrel + p * nb * 16u, nb, sh_g);
                            ptlf_isa_amx_gemm_16x16(hu, a_u8, a_rel16, Wu->amx_b + p * nb * 512u, Wu->amx_wsum128 + p * nb * 16u, Wu->amx_wrel + p * nb * 16u, nb, sh_u);
                            for (int m = 0; m < 16; ++m) {
                                uint16_t * dst_m = dst_p16 + (size_t)(t + m) * n_rows + rr;
                                if (!t_nz[m]) {
                                    for (int n = 0; n < 16; ++n) dst_m[n] = use_geglu ? p16_geglu(0, 0) : p16_swiglu(0, 0);
                                    continue;
                                }
                                const uint8_t * base_m = ((const uint8_t *)x_m7->data) + (size_t)(t + m) * stride;
                                const int32_t rsm_off = t_rsm_off[m];
                                const int16_t * hxi_g = Wg->corr_i8 ? ptlf_m8_tok_hxi16_c(base_m, nb) : NULL;
                                const uint16_t * hxs_g = Wg->corr_i8 ? ptlf_m8_tok_hxscales_c(base_m, nb, nb_pow2) : NULL;
                                const int16_t * hxi_u = Wu->corr_i8 ? ptlf_m8_tok_hxi16_c(base_m, nb) : NULL;
                                const uint16_t * hxs_u = Wu->corr_i8 ? ptlf_m8_tok_hxscales_c(base_m, nb, nb_pow2) : NULL;
                                for (int n = 0; n < 16; ++n) {
                                    const size_t r_row = rr + (size_t)n;
                                    uint16_t gv = (r_sTg == 0) ? 0 : ptlf_m_q8_encode_hsum(hg[m][n], Wg->row_r_bias[r_row] + t_q256[m] + off_sTg + rsm_off, sh_tot_g);
                                    if (r_sTg != 0 && Wg->corr_i8 != NULL) gv = p16_add(gv, ptlf_corr_row_p16(Wg, r_row, off_sTg, rsm_off, hxi_g, hxs_g));
                                    uint16_t uv = (r_sTu == 0) ? 0 : ptlf_m_q8_encode_hsum(hu[m][n], Wu->row_r_bias[r_row] + t_q256[m] + off_sTu + rsm_off, sh_tot_u);
                                    if (r_sTu != 0 && Wu->corr_i8 != NULL) uv = p16_add(uv, ptlf_corr_row_p16(Wu, r_row, off_sTu, rsm_off, hxi_u, hxs_u));
                                    dst_m[n] = use_geglu ? p16_geglu(gv, uv) : p16_swiglu(gv, uv);
                                }
                            }
                        }
                    }
                } else {
                    ok_amx = 0;
                }
                free(a_rel16); free(a_u8);
            }
            if (ok_amx && t_amx_end < n_tokens) {
                uint8_t a1_stk[8192];
                int16_t ar1_stk[256];
                uint8_t * a1_heap  = (nb > 256u) ? (uint8_t *)malloc(nb * 32u) : NULL;
                int16_t * ar1_heap = (nb > 256u) ? (int16_t *)malloc(nb * sizeof(int16_t)) : NULL;
                uint8_t * a1_u8  = a1_heap  ? a1_heap  : a1_stk;
                int16_t * a1_rel = ar1_heap ? ar1_heap : ar1_stk;
                if (nb <= 256u || (a1_heap && ar1_heap)) {
                    for (int64_t tt = t_amx_end; tt < n_tokens; ++tt) {
                        uint16_t nz = 0;
                        int32_t q256 = 0, rsm_off = 0;
                        ptlf_amx_pack_act1(a1_u8, a1_rel, &nz, &q256, &rsm_off, (const uint8_t *)x_m7->data, stride, s_rms, has_srms, nb, tt);
                        if (!nz) {
                            uint16_t zval = use_geglu ? p16_geglu(0, 0) : p16_swiglu(0, 0);
                            uint16_t * dst_m = dst_p16 + (size_t)tt * n_rows + r;
                            for (size_t k = 0; k < r_amx_end - r; ++k) dst_m[k] = zval;
                            continue;
                        }
                        const uint8_t * base_m = ((const uint8_t *)x_m7->data) + (size_t)tt * stride;
                        const int16_t * hxi_g = Wg->corr_i8 ? ptlf_m8_tok_hxi16_c(base_m, nb) : NULL;
                        const uint16_t * hxs_g = Wg->corr_i8 ? ptlf_m8_tok_hxscales_c(base_m, nb, nb_pow2) : NULL;
                        const int16_t * hxi_u = Wu->corr_i8 ? ptlf_m8_tok_hxi16_c(base_m, nb) : NULL;
                        const uint16_t * hxs_u = Wu->corr_i8 ? ptlf_m8_tok_hxscales_c(base_m, nb, nb_pow2) : NULL;
                        for (size_t rr = r; rr + 16u <= r_amx_end; rr += 16u) {
                            const size_t p = rr / 16u;
                            int32_t hg[16], hu[16];
                            ptlf_isa_amx_gemv_16x1(hg, a1_u8, a1_rel, Wg->amx_b + p * nb * 512u, Wg->amx_wsum128 + p * nb * 16u, Wg->amx_wrel + p * nb * 16u, nb, sh_g);
                            ptlf_isa_amx_gemv_16x1(hu, a1_u8, a1_rel, Wu->amx_b + p * nb * 512u, Wu->amx_wsum128 + p * nb * 16u, Wu->amx_wrel + p * nb * 16u, nb, sh_u);
                            uint16_t * dst_m = dst_p16 + (size_t)tt * n_rows + rr;
                            for (int n = 0; n < 16; ++n) {
                                const size_t r_row = rr + (size_t)n;
                                uint16_t gv = (r_sTg == 0) ? 0 : ptlf_m_q8_encode_hsum(hg[n], Wg->row_r_bias[r_row] + q256 + off_sTg + rsm_off, sh_tot_g);
                                if (r_sTg != 0 && Wg->corr_i8 != NULL) gv = p16_add(gv, ptlf_corr_row_p16(Wg, r_row, off_sTg, rsm_off, hxi_g, hxs_g));
                                uint16_t uv = (r_sTu == 0) ? 0 : ptlf_m_q8_encode_hsum(hu[n], Wu->row_r_bias[r_row] + q256 + off_sTu + rsm_off, sh_tot_u);
                                if (r_sTu != 0 && Wu->corr_i8 != NULL) uv = p16_add(uv, ptlf_corr_row_p16(Wu, r_row, off_sTu, rsm_off, hxi_u, hxs_u));
                                dst_m[n] = use_geglu ? p16_geglu(gv, uv) : p16_swiglu(gv, uv);
                            }
                        }
                    }
                } else {
                    ok_amx = 0;
                }
                free(ar1_heap); free(a1_heap);
            }
            if (ok_amx) r = r_amx_end;
        }
    }
    if (Wg->bpw >= 9 && Wu->bpw >= 9 && Wg->raw_i16 != NULL && Wu->raw_i16 != NULL && r + 4u <= r1 && r + 4u <= Wg->n_rows4 && r + 4u <= Wu->n_rows4) {
        for (; r + 4u <= r1 && r + 4u <= Wg->n_rows4 && r + 4u <= Wu->n_rows4; r += 4u) {
            const void * wg_unp = (const void *)(Wg->raw_i16 + (r / 4u) * nb * 128u);
            const void * wu_unp = (const void *)(Wu->raw_i16 + (r / 4u) * nb * 128u);
            int64_t t = 0;
            for (; t + 2 <= n_tokens; t += 2) {
                const uint16_t rs0 = has_srms ? p16_code_r(s_rms[t])     : PTLF_ONE16;
                const uint16_t rs1 = has_srms ? p16_code_r(s_rms[t + 1]) : PTLF_ONE16;
                const int32_t roff0 = (int32_t)rs0 - PTLF_BIAS16;
                const int32_t roff1 = (int32_t)rs1 - PTLF_BIAS16;
                const uint8_t * b0 = ((const uint8_t *)x_m7->data) + (size_t)t * stride;
                const uint8_t * b1 = ((const uint8_t *)x_m7->data) + (size_t)(t + 1) * stride;
                uint16_t gp[2][4], up[2][4];
                ptlf_gemm_tile4x2_raw_q8(gp, Wg, r, wg_unp, sh_g, r_sTg, off_sTg, has_srms, rs0, roff0, rs1, roff1, b0, b1, nb, nb_pow2);
                ptlf_gemm_tile4x2_raw_q8(up, Wu, r, wu_unp, sh_u, r_sTu, off_sTu, has_srms, rs0, roff0, rs1, roff1, b0, b1, nb, nb_pow2);
                for (int ti = 0; ti < 2; ++ti) {
                    for (int ri = 0; ri < 4; ++ri) {
                        dst_p16[(size_t)(t + ti) * n_rows + r + (size_t)ri] =
                            use_geglu ? p16_geglu(gp[ti][ri], up[ti][ri]) : p16_swiglu(gp[ti][ri], up[ti][ri]);
                    }
                }
            }
            for (; t < n_tokens; ++t) {
                const uint16_t rs0 = has_srms ? p16_code_r(s_rms[t]) : PTLF_ONE16;
                const int32_t roff0 = (int32_t)rs0 - PTLF_BIAS16;
                const uint8_t * b0 = ((const uint8_t *)x_m7->data) + (size_t)t * stride;
                uint16_t g4[4], u4[4];
                ptlf_gemm_tile4x1_raw_q8(g4, Wg, r, wg_unp, sh_g, r_sTg, off_sTg, has_srms, rs0, roff0, b0, nb, nb_pow2);
                ptlf_gemm_tile4x1_raw_q8(u4, Wu, r, wu_unp, sh_u, r_sTu, off_sTu, has_srms, rs0, roff0, b0, nb, nb_pow2);
                for (int ri = 0; ri < 4; ++ri) {
                    dst_p16[(size_t)t * n_rows + r + (size_t)ri] =
                        use_geglu ? p16_geglu(g4[ri], u4[ri]) : p16_swiglu(g4[ri], u4[ri]);
                }
            }
        }
    } else if (Wg->q_u32 != NULL && Wu->q_u32 != NULL && n_tokens > 2 && r + 4u <= r1 && r + 4u <= Wg->n_rows4 && r + 4u <= Wu->n_rows4) {
        const size_t elem_g = (Wg->bpw >= 9) ? sizeof(int16_t) : sizeof(int8_t);
        const size_t elem_u = (Wu->bpw >= 9) ? sizeof(int16_t) : sizeof(int8_t);
        const size_t bytes_g = nb * 128u * elem_g;
        const size_t bytes_u = nb * 128u * elem_u;
        int16_t wg_stk[8192], wu_stk[8192];
        void * wg_heap = (bytes_g > sizeof(wg_stk)) ? malloc(bytes_g) : NULL;
        void * wu_heap = (bytes_u > sizeof(wu_stk)) ? malloc(bytes_u) : NULL;
        void * wg_unp  = wg_heap ? wg_heap : (void *)wg_stk;
        void * wu_unp  = wu_heap ? wu_heap : (void *)wu_stk;
        const size_t wpbg = (size_t)ptlf_ext_m_poly_words_per_blk((int32_t)Wg->bpw);
        const size_t wpbu = (size_t)ptlf_ext_m_poly_words_per_blk((int32_t)Wu->bpw);
        for (; r + 4u <= r1 && r + 4u <= Wg->n_rows4 && r + 4u <= Wu->n_rows4; r += 4u) {
            if (Wg->bpw >= 9) ptlf_unpack_tile4_poly_m9_i16((int16_t *)wg_unp, Wg->q_u32 + (r * nb) * wpbg, nb);
            else              ptlf_unpack_tile4_poly_i8((int8_t *)wg_unp,  Wg->q_u32 + (r * nb) * wpbg, nb, Wg->bpw);
            if (Wu->bpw >= 9) ptlf_unpack_tile4_poly_m9_i16((int16_t *)wu_unp, Wu->q_u32 + (r * nb) * wpbu, nb);
            else              ptlf_unpack_tile4_poly_i8((int8_t *)wu_unp,  Wu->q_u32 + (r * nb) * wpbu, nb, Wu->bpw);
            int64_t t = 0;
            for (; t + 2 <= n_tokens; t += 2) {
                const uint16_t rs0 = has_srms ? p16_code_r(s_rms[t])     : PTLF_ONE16;
                const uint16_t rs1 = has_srms ? p16_code_r(s_rms[t + 1]) : PTLF_ONE16;
                const int32_t roff0 = (int32_t)rs0 - PTLF_BIAS16;
                const int32_t roff1 = (int32_t)rs1 - PTLF_BIAS16;
                const uint8_t * b0 = ((const uint8_t *)x_m7->data) + (size_t)t * stride;
                const uint8_t * b1 = ((const uint8_t *)x_m7->data) + (size_t)(t + 1) * stride;
                uint16_t gp[2][4], up[2][4];
                ptlf_gemm_tile4x2_raw_q8(gp, Wg, r, wg_unp, sh_g, r_sTg, off_sTg, has_srms, rs0, roff0, rs1, roff1, b0, b1, nb, nb_pow2);
                ptlf_gemm_tile4x2_raw_q8(up, Wu, r, wu_unp, sh_u, r_sTu, off_sTu, has_srms, rs0, roff0, rs1, roff1, b0, b1, nb, nb_pow2);
                for (int ti = 0; ti < 2; ++ti) {
                    for (int ri = 0; ri < 4; ++ri) {
                        dst_p16[(size_t)(t + ti) * n_rows + r + (size_t)ri] =
                            use_geglu ? p16_geglu(gp[ti][ri], up[ti][ri]) : p16_swiglu(gp[ti][ri], up[ti][ri]);
                    }
                }
            }
            for (; t < n_tokens; ++t) {
                const uint16_t rs0 = has_srms ? p16_code_r(s_rms[t]) : PTLF_ONE16;
                const int32_t roff0 = (int32_t)rs0 - PTLF_BIAS16;
                const uint8_t * b0 = ((const uint8_t *)x_m7->data) + (size_t)t * stride;
                uint16_t g4[4], u4[4];
                ptlf_gemm_tile4x1_raw_q8(g4, Wg, r, wg_unp, sh_g, r_sTg, off_sTg, has_srms, rs0, roff0, b0, nb, nb_pow2);
                ptlf_gemm_tile4x1_raw_q8(u4, Wu, r, wu_unp, sh_u, r_sTu, off_sTu, has_srms, rs0, roff0, b0, nb, nb_pow2);
                for (int ri = 0; ri < 4; ++ri) {
                    dst_p16[(size_t)t * n_rows + r + (size_t)ri] =
                        use_geglu ? p16_geglu(g4[ri], u4[ri]) : p16_swiglu(g4[ri], u4[ri]);
                }
            }
        }
        free(wg_heap);
        free(wu_heap);
    } else {
        for (; r + 4u <= r1 && r + 4u <= Wg->n_rows4 && r + 4u <= Wu->n_rows4; r += 4u) {
            int64_t t = 0;
            for (; t + 2 <= n_tokens; t += 2) {
                const uint16_t rs0 = has_srms ? p16_code_r(s_rms[t])     : PTLF_ONE16;
                const uint16_t rs1 = has_srms ? p16_code_r(s_rms[t + 1]) : PTLF_ONE16;
                const int32_t roff0 = (int32_t)rs0 - PTLF_BIAS16;
                const int32_t roff1 = (int32_t)rs1 - PTLF_BIAS16;
                const uint8_t * b0 = ((const uint8_t *)x_m7->data) + (size_t)t * stride;
                const uint8_t * b1 = ((const uint8_t *)x_m7->data) + (size_t)(t + 1) * stride;
                uint16_t gp[2][4], up[2][4];
                ptlf_gemm_tile4x2_q8(gp, Wg, r, sh_g, r_sTg, off_sTg, has_srms, rs0, roff0, rs1, roff1, b0, b1, nb, nb_pow2);
                ptlf_gemm_tile4x2_q8(up, Wu, r, sh_u, r_sTu, off_sTu, has_srms, rs0, roff0, rs1, roff1, b0, b1, nb, nb_pow2);
                for (int ti = 0; ti < 2; ++ti) {
                    for (int ri = 0; ri < 4; ++ri) {
                        dst_p16[(size_t)(t + ti) * n_rows + r + (size_t)ri] =
                            use_geglu ? p16_geglu(gp[ti][ri], up[ti][ri]) : p16_swiglu(gp[ti][ri], up[ti][ri]);
                    }
                }
            }
            for (; t < n_tokens; ++t) {
                const uint16_t rs0 = has_srms ? p16_code_r(s_rms[t]) : PTLF_ONE16;
                const int32_t roff0 = (int32_t)rs0 - PTLF_BIAS16;
                const uint8_t * b0 = ((const uint8_t *)x_m7->data) + (size_t)t * stride;
                uint16_t g4[4], u4[4];
                ptlf_gemm_tile4x1_q8(g4, Wg, r, sh_g, r_sTg, off_sTg, has_srms, rs0, roff0, b0, nb, nb_pow2);
                ptlf_gemm_tile4x1_q8(u4, Wu, r, sh_u, r_sTu, off_sTu, has_srms, rs0, roff0, b0, nb, nb_pow2);
                for (int ri = 0; ri < 4; ++ri) {
                    dst_p16[(size_t)t * n_rows + r + (size_t)ri] =
                        use_geglu ? p16_geglu(g4[ri], u4[ri]) : p16_swiglu(g4[ri], u4[ri]);
                }
            }
        }
    }
    for (; r < r1; ++r) {
        for (int64_t t = 0; t < n_tokens; ++t) {
            const uint16_t rs0 = has_srms ? p16_code_r(s_rms[t]) : PTLF_ONE16;
            const int32_t roff0 = (int32_t)rs0 - PTLF_BIAS16;
            const uint8_t * b0 = ((const uint8_t *)x_m7->data) + (size_t)t * stride;
            uint16_t gv = ptlf_gemm_row1_q8(Wg, r, sh_g, r_sTg, off_sTg, has_srms, rs0, roff0, b0, nb, nb_pow2);
            uint16_t uv = ptlf_gemm_row1_q8(Wu, r, sh_u, r_sTu, off_sTu, has_srms, rs0, roff0, b0, nb, nb_pow2);
            dst_p16[(size_t)t * n_rows + r] = use_geglu ? p16_geglu(gv, uv) : p16_swiglu(gv, uv);
        }
    }
}
static inline struct ggml_tensor * ptlf_graph_ffn_glu_fused(struct ggml_context * ctx, ptlf_packed_layer_t * ly, struct ggml_tensor * x_m7, struct ggml_tensor * s_rms) {
    struct ggml_tensor * shape = ggml_new_tensor_2d(ctx, GGML_TYPE_PTLF16, ((int64_t)(ly->w_gate.n_rows)), x_m7->ne[1]);
    return ggml_map_custom3(ctx, shape, x_m7, s_rms, ptlf_graph_ffn_glu_fused_op, GGML_N_TASKS_MAX, ly);
}

/* Rule 2 (ptlf_graph_ffn.v: ffn_glu_pack_fused_eq, ptlf_infer_cost.v: OpFfnGluPackFused):
   Fused single-pass Gate + Up + SwiGLU/GeGLU + m7 pack across all ISAs (eliminates ff_h buffer). */
static inline void ptlf_graph_ffn_glu_pack_fused_op(
        struct ggml_tensor * dst, const struct ggml_tensor * shape,
        const struct ggml_tensor * x_m7, const struct ggml_tensor * s_rms_t,
        int ith, int nth, void * userdata) {
    ((void)(shape));
    const ptlf_packed_layer_t * ly = (const ptlf_packed_layer_t *)userdata;
    const ptlf_quant_tensor_t * Wg = &ly->w_gate;
    const ptlf_quant_tensor_t * Wu = &ly->w_up;
    const int use_geglu = ly->use_geglu;
    const int need_hmodes = (ly->w_down.corr_i8 != NULL);
    const int64_t n_tokens = x_m7->ne[1];
    const size_t n_ff = Wg->n_rows;
    const size_t nb_in = Wg->n_blocks_per_row;
    const size_t nb_in_pow2 = Wg->nb_pow2;
    const size_t nb_ff = (n_ff + 31u) / 32u;
    int k_pow2 = 0;
    const size_t nb_ff_pow2 = ptlf_nb_pow2(nb_ff, &k_pow2);
    const size_t in_stride = ptlf_m7_packed_stride(Wg->n_cols);
    const size_t out_stride = ptlf_m7_packed_stride(n_ff);
    const uint16_t * s_rms = s_rms_t ? (const uint16_t *)s_rms_t->data : NULL;
    const int has_srms = (s_rms != NULL);
    const int sh_g = (int)ptlf_ext_m_q8_chunk_shift((int32_t)Wg->bpw, (int32_t)nb_in);
    const int sh_u = (int)ptlf_ext_m_q8_chunk_shift((int32_t)Wu->bpw, (int32_t)nb_in);
    const uint16_t r_sTg = p16_code_r(Wg->s_T); const int32_t off_sTg = (int32_t)r_sTg - PTLF_BIAS16;
    const uint16_t r_sTu = p16_code_r(Wu->s_T); const int32_t off_sTu = (int32_t)r_sTu - PTLF_BIAS16;
    const int64_t t0 = (n_tokens * ith) / nth;
    const int64_t t1 = (n_tokens * (ith + 1)) / nth;
    /* Block-outer / token-inner: each 32-row Wg+Wu block stays L1-resident across all t0..t1 tokens */
    for (size_t b = 0; b < nb_ff; ++b) {
        const size_t off = b * 32u;
        int64_t t = t0;
        for (; t + 2 <= t1; t += 2) {
            const uint16_t rs0 = has_srms ? p16_code_r(s_rms[t + 0]) : PTLF_ONE16;
            const uint16_t rs1 = has_srms ? p16_code_r(s_rms[t + 1]) : PTLF_ONE16;
            const int32_t roff0 = (int32_t)rs0 - PTLF_BIAS16;
            const int32_t roff1 = (int32_t)rs1 - PTLF_BIAS16;
            const uint8_t * in0 = ((const uint8_t *)x_m7->data) + (size_t)(t + 0) * in_stride;
            const uint8_t * in1 = ((const uint8_t *)x_m7->data) + (size_t)(t + 1) * in_stride;
            uint8_t * ob0 = ((uint8_t *)dst->data) + (size_t)(t + 0) * out_stride;
            uint8_t * ob1 = ((uint8_t *)dst->data) + (size_t)(t + 1) * out_stride;
            uint16_t h0[32], h1[32];
            for (size_t k = 0; k < 32u; k += 4u) {
                uint16_t gp[2][4], up[2][4];
                ptlf_gemm_tile4x2_q8(gp, Wg, off + k, sh_g, r_sTg, off_sTg, has_srms, rs0, roff0, rs1, roff1, in0, in1, nb_in, nb_in_pow2);
                ptlf_gemm_tile4x2_q8(up, Wu, off + k, sh_u, r_sTu, off_sTu, has_srms, rs0, roff0, rs1, roff1, in0, in1, nb_in, nb_in_pow2);
                for (int ri = 0; ri < 4; ++ri) {
                    h0[k + (size_t)ri] = use_geglu ? p16_geglu(gp[0][ri], up[0][ri]) : p16_swiglu(gp[0][ri], up[0][ri]);
                    h1[k + (size_t)ri] = use_geglu ? p16_geglu(gp[1][ri], up[1][ri]) : p16_swiglu(gp[1][ri], up[1][ri]);
                }
            }
            int16_t * oi16_0 = ptlf_m8_tok_i16(ob0); int16_t * oi16_1 = ptlf_m8_tok_i16(ob1);
            ptlf_rot32_to_m9_act_simd(NULL, oi16_0 + off, &ptlf_m7_tok_scales(ob0, nb_ff)[b], h0, 32u);
            ptlf_m9_to_i8_block_simd(ptlf_m8_tok_i8(ob0, nb_ff) + off, oi16_0 + off);
            ptlf_rot32_to_m9_act_simd(NULL, oi16_1 + off, &ptlf_m7_tok_scales(ob1, nb_ff)[b], h1, 32u);
            ptlf_m9_to_i8_block_simd(ptlf_m8_tok_i8(ob1, nb_ff) + off, oi16_1 + off);
        }
        for (; t < t1; ++t) {
            const uint16_t rs0 = has_srms ? p16_code_r(s_rms[t]) : PTLF_ONE16;
            const int32_t roff0 = (int32_t)rs0 - PTLF_BIAS16;
            const uint8_t * in0 = ((const uint8_t *)x_m7->data) + (size_t)t * in_stride;
            uint8_t * ob0 = ((uint8_t *)dst->data) + (size_t)t * out_stride;
            uint16_t h0[32];
            for (size_t k = 0; k < 32u; k += 4u) {
                uint16_t g4[4], u4[4];
                ptlf_gemm_tile4x1_q8(g4, Wg, off + k, sh_g, r_sTg, off_sTg, has_srms, rs0, roff0, in0, nb_in, nb_in_pow2);
                ptlf_gemm_tile4x1_q8(u4, Wu, off + k, sh_u, r_sTu, off_sTu, has_srms, rs0, roff0, in0, nb_in, nb_in_pow2);
                for (int ri = 0; ri < 4; ++ri) {
                    h0[k + (size_t)ri] = use_geglu ? p16_geglu(g4[ri], u4[ri]) : p16_swiglu(g4[ri], u4[ri]);
                }
            }
            int16_t * oi16_0 = ptlf_m8_tok_i16(ob0);
            ptlf_rot32_to_m9_act_simd(NULL, oi16_0 + off, &ptlf_m7_tok_scales(ob0, nb_ff)[b], h0, 32u);
            ptlf_m9_to_i8_block_simd(ptlf_m8_tok_i8(ob0, nb_ff) + off, oi16_0 + off);
        }
    }
    for (int64_t t = t0; t < t1; ++t) {
        uint8_t * ob0 = ((uint8_t *)dst->data) + (size_t)t * out_stride;
        uint16_t * osc_0 = ptlf_m7_tok_scales(ob0, nb_ff);
        ptlf_m9_compute_rel_scales_simd(ptlf_m8_tok_rel(ob0, nb_ff), ptlf_m8_tok_q_ptr(ob0, nb_ff), ptlf_m8_tok_nz_ptr(ob0, nb_ff), osc_0, nb_ff);
        if (need_hmodes && nb_ff > 0) {
            ptlf_m9_pack_hmodes_from_m9_simd(ptlf_m8_tok_hxi16(ob0, nb_ff), ptlf_m7_tok_hxscales(ob0, nb_ff, nb_ff_pow2), ptlf_m8_tok_i16(ob0), osc_0, nb_ff, nb_ff_pow2, k_pow2);
        }
    }
}

static inline struct ggml_tensor * ptlf_graph_ffn_glu_pack_fused(
        struct ggml_context * ctx, ptlf_packed_layer_t * ly,
        struct ggml_tensor * x_m7, struct ggml_tensor * s_rms) {
    const size_t stride = ptlf_m7_packed_stride(ly->w_gate.n_rows);
    struct ggml_tensor * shape = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, (int64_t)stride, x_m7->ne[1]);
    return ggml_map_custom3(ctx, shape, x_m7, s_rms, ptlf_graph_ffn_glu_pack_fused_op, GGML_N_TASKS_MAX, ly);
}

/* Single-pass block-contiguous QKV + bias projection over shared m8 chain (ptlf_graph_attn.v: qkv_fused_split_eq) */
static inline void ptlf_graph_qkv_fused_op(struct ggml_tensor * dst, const struct ggml_tensor * shape, const struct ggml_tensor * x_m7, const struct ggml_tensor * s_rms_t, int ith, int nth, void * userdata) {
    ((void)(shape));
    const ptlf_packed_layer_t * ly = ((const ptlf_packed_layer_t *)(userdata));
    const size_t nq = ly->wq.n_rows;
    const size_t nk = ly->wk.n_rows;
    const size_t nv = ly->wv.n_rows;
    const size_t n_tot = nq + nk + nv;
    const int64_t n_tokens = x_m7->ne[1];
    uint16_t s_rms_stk[4];
    const uint16_t * s_rms = NULL;
    if (s_rms_t == x_m7 && n_tokens > 0 && n_tokens <= 4) {
        const size_t nc_rms = ly->attn_norm_args.n_cols;
        const size_t nb_rms = (nc_rms + 31u) / 32u;
        const size_t st_rms = ptlf_m7_packed_stride(nc_rms);
        for (int64_t t = 0; t < n_tokens; ++t) {
            const uint8_t * base = ((const uint8_t *)x_m7->data) + (size_t)t * st_rms;
            s_rms_stk[t] = ptlf_m9_rms_scale_q8_simd(
                ly->attn_norm_args.eps, ptlf_m8_tok_i16_c(base), ptlf_m8_tok_rel_c(base, nb_rms),
                ptlf_m8_tok_q_c(base, nb_rms), ptlf_m8_tok_nz_c(base, nb_rms), nb_rms, nc_rms);
        }
        s_rms = s_rms_stk;
    } else {
        s_rms = ((const uint16_t *)(s_rms_t->data));
    }
    const int has_srms = (s_rms != NULL);
    size_t r0 = 0, r1 = 0;
    const int use_m2_bp_tg = (n_tokens < 16 && ly->wq.bpw == 2 && ly->wk.bpw == 2 && ly->wv.bpw == 2 &&
                              ly->wq.m2_bp != NULL && ly->wk.m2_bp != NULL && ly->wv.m2_bp != NULL);
    if (!use_m2_bp_tg && ly->wq.amx_b && ly->wk.amx_b && ly->wv.amx_b &&
        ly->wq.n_blocks_per_row == ly->wk.n_blocks_per_row && ly->wq.n_blocks_per_row == ly->wv.n_blocks_per_row &&
        ly->wq.n_cols == ly->wk.n_cols && ly->wq.n_cols == ly->wv.n_cols) {
        ptlf_thread_row_bounds_16(n_tot, ith, nth, &r0, &r1);
    } else {
        ptlf_thread_row_bounds_4(n_tot, ith, nth, &r0, &r1);
    }
    uint16_t * dst_q = ((uint16_t *)(dst->data));
    uint16_t * dst_k = (dst_q + (nq * (size_t)n_tokens));
    uint16_t * dst_v = (dst_k + (nk * (size_t)n_tokens));
    size_t rg = r0;
    if (!use_m2_bp_tg && ly->wq.amx_b && ly->wk.amx_b && ly->wv.amx_b &&
        ly->wq.n_blocks_per_row == ly->wk.n_blocks_per_row && ly->wq.n_blocks_per_row == ly->wv.n_blocks_per_row &&
        ly->wq.n_cols == ly->wk.n_cols && ly->wq.n_cols == ly->wv.n_cols) {
        size_t rg_amx_end = rg;
        while (rg_amx_end + 16u <= r1) {
            const ptlf_quant_tensor_t * W = (rg_amx_end < nq) ? &ly->wq : ((rg_amx_end < nq + nk) ? &ly->wk : &ly->wv);
            const size_t lr = (rg_amx_end < nq) ? rg_amx_end : ((rg_amx_end < nq + nk) ? (rg_amx_end - nq) : (rg_amx_end - (nq + nk)));
            const size_t w_end = (W == &ly->wq) ? nq : ((W == &ly->wk) ? nk : nv);
            if ((lr & 15u) == 0u && lr + 16u <= w_end && lr + 16u <= W->n_rows16 && W->amx_b) {
                rg_amx_end += 16u;
            } else {
                break;
            }
        }
        if (rg < rg_amx_end) {
            const size_t nb = ly->wq.n_blocks_per_row;
            const size_t stride_qkv = ptlf_m7_packed_stride(ly->wq.n_cols);
            const int64_t t_amx_end = (ptlf_isa_amx_available() && n_tokens >= 16) ? ((n_tokens / 16) * 16) : 0;
            int ok_amx = 1;
            if (t_amx_end > 0) {
                uint8_t * a_u8    = (uint8_t *)malloc(nb * 512u);
                int16_t * a_rel16 = (int16_t *)malloc(nb * 16u * sizeof(int16_t));
                if (a_u8 && a_rel16) {
                    for (int64_t t = 0; t < t_amx_end; t += 16) {
                        uint16_t t_nz[16];
                        int32_t  t_q256[16];
                        int32_t  t_rsm_off[16];
                        ptlf_amx_pack_act16(a_u8, a_rel16, t_nz, t_q256, t_rsm_off, (const uint8_t *)x_m7->data, stride_qkv, s_rms, has_srms, nb, t);
                        for (size_t rg_it = rg; rg_it < rg_amx_end; rg_it += 16u) {
                            const ptlf_quant_tensor_t * W = NULL;
                            const uint16_t * bias = NULL;
                            uint16_t * out_base = NULL;
                            size_t out_stride = 0;
                            size_t lr = 0;
                            if (rg_it < nq) {
                                W = (&ly->wq); bias = ly->bq; out_base = dst_q; out_stride = nq; lr = rg_it;
                            } else if (rg_it < (nq + nk)) {
                                W = (&ly->wk); bias = ly->bk; out_base = dst_k; out_stride = nk; lr = rg_it - nq;
                            } else {
                                W = (&ly->wv); bias = ly->bv; out_base = dst_v; out_stride = nv; lr = rg_it - (nq + nk);
                            }
                            const size_t p = lr / 16u;
                            const int sh_c = (int)ptlf_ext_m_q8_chunk_shift((int32_t)W->bpw, (int32_t)nb);
                            const uint16_t r_sT = p16_code_r(W->s_T);
                            const int32_t off_sT = (int32_t)r_sT - PTLF_BIAS16;
                            int32_t hsum16[16][16];
                            ptlf_isa_amx_gemm_16x16(hsum16, a_u8, a_rel16, W->amx_b + p * nb * 512u, W->amx_wsum128 + p * nb * 16u, W->amx_wrel + p * nb * 16u, nb, sh_c);
                            const int sh_tot = sh_c + 3;
                            const size_t nb_pow2_w = W->nb_pow2 ? W->nb_pow2 : ptlf_nb_pow2(nb, NULL);
                            for (int m = 0; m < 16; ++m) {
                                uint16_t * dst_m = out_base + (size_t)(t + m) * out_stride + lr;
                                if (!t_nz[m] || r_sT == 0) {
                                    for (int n = 0; n < 16; ++n) {
                                        dst_m[n] = bias ? bias[lr + (size_t)n] : 0;
                                    }
                                    continue;
                                }
                                const uint8_t * base_m = ((const uint8_t *)x_m7->data) + (size_t)(t + m) * stride_qkv;
                                const int32_t rsm_off = t_rsm_off[m];
                                const int16_t * hxi = W->corr_i8 ? ptlf_m8_tok_hxi16_c(base_m, nb) : NULL;
                                const uint16_t * hxs = W->corr_i8 ? ptlf_m8_tok_hxscales_c(base_m, nb, nb_pow2_w) : NULL;
                                for (int n = 0; n < 16; ++n) {
                                    const size_t rr = lr + (size_t)n;
                                    uint16_t v = ptlf_m_q8_encode_hsum(hsum16[m][n], W->row_r_bias[rr] + t_q256[m] + off_sT + rsm_off, sh_tot);
                                    if (W->corr_i8 != NULL) v = p16_add(v, ptlf_corr_row_p16(W, rr, off_sT, rsm_off, hxi, hxs));
                                    if (bias) v = p16_add(v, bias[rr]);
                                    dst_m[n] = v;
                                }
                            }
                        }
                    }
                } else {
                    ok_amx = 0;
                }
                free(a_rel16); free(a_u8);
            }
            if (ok_amx && t_amx_end < n_tokens) {
                uint8_t a1_stk[8192];
                int16_t ar1_stk[256];
                uint8_t * a1_heap  = (nb > 256u) ? (uint8_t *)malloc(nb * 32u) : NULL;
                int16_t * ar1_heap = (nb > 256u) ? (int16_t *)malloc(nb * sizeof(int16_t)) : NULL;
                uint8_t * a1_u8  = a1_heap  ? a1_heap  : a1_stk;
                int16_t * a1_rel = ar1_heap ? ar1_heap : ar1_stk;
                if (nb <= 256u || (a1_heap && ar1_heap)) {
                    for (int64_t tt = t_amx_end; tt < n_tokens; ++tt) {
                        uint16_t nz = 0;
                        int32_t q256 = 0, rsm_off = 0;
                        ptlf_amx_pack_act1(a1_u8, a1_rel, &nz, &q256, &rsm_off, (const uint8_t *)x_m7->data, stride_qkv, s_rms, has_srms, nb, tt);
                        const uint8_t * base_m = ((const uint8_t *)x_m7->data) + (size_t)tt * stride_qkv;
                        for (size_t rg_it = rg; rg_it < rg_amx_end; rg_it += 16u) {
                            const ptlf_quant_tensor_t * W = NULL;
                            const uint16_t * bias = NULL;
                            uint16_t * out_base = NULL;
                            size_t out_stride = 0;
                            size_t lr = 0;
                            if (rg_it < nq) {
                                W = (&ly->wq); bias = ly->bq; out_base = dst_q; out_stride = nq; lr = rg_it;
                            } else if (rg_it < (nq + nk)) {
                                W = (&ly->wk); bias = ly->bk; out_base = dst_k; out_stride = nk; lr = rg_it - nq;
                            } else {
                                W = (&ly->wv); bias = ly->bv; out_base = dst_v; out_stride = nv; lr = rg_it - (nq + nk);
                            }
                            const uint16_t r_sT = p16_code_r(W->s_T);
                            uint16_t * dst_m = out_base + (size_t)tt * out_stride + lr;
                            if (!nz || r_sT == 0) {
                                for (int n = 0; n < 16; ++n) {
                                    dst_m[n] = bias ? bias[lr + (size_t)n] : 0;
                                }
                                continue;
                            }
                            const size_t p = lr / 16u;
                            const int sh_c = (int)ptlf_ext_m_q8_chunk_shift((int32_t)W->bpw, (int32_t)nb);
                            const int sh_tot = sh_c + 3;
                            const int32_t off_sT = (int32_t)r_sT - PTLF_BIAS16;
                            const size_t nb_pow2_w = W->nb_pow2 ? W->nb_pow2 : ptlf_nb_pow2(nb, NULL);
                            int32_t hsum16[16];
                            ptlf_isa_amx_gemv_16x1(hsum16, a1_u8, a1_rel, W->amx_b + p * nb * 512u, W->amx_wsum128 + p * nb * 16u, W->amx_wrel + p * nb * 16u, nb, sh_c);
                            const int16_t * hxi = W->corr_i8 ? ptlf_m8_tok_hxi16_c(base_m, nb) : NULL;
                            const uint16_t * hxs = W->corr_i8 ? ptlf_m8_tok_hxscales_c(base_m, nb, nb_pow2_w) : NULL;
                            for (int n = 0; n < 16; ++n) {
                                const size_t rr = lr + (size_t)n;
                                uint16_t v = ptlf_m_q8_encode_hsum(hsum16[n], W->row_r_bias[rr] + q256 + off_sT + rsm_off, sh_tot);
                                if (W->corr_i8 != NULL) v = p16_add(v, ptlf_corr_row_p16(W, rr, off_sT, rsm_off, hxi, hxs));
                                if (bias) v = p16_add(v, bias[rr]);
                                dst_m[n] = v;
                            }
                        }
                    }
                } else {
                    ok_amx = 0;
                }
                free(ar1_heap); free(a1_heap);
            }
            if (ok_amx) rg = rg_amx_end;
        }
    }
    while (rg < r1) {
        const ptlf_quant_tensor_t * W = NULL;
        const uint16_t * bias = NULL;
        uint16_t * out_base = NULL;
        size_t out_stride = 0;
        size_t lr = 0;
        if (rg < nq) {
            W = (&ly->wq); bias = ly->bq; out_base = dst_q; out_stride = nq; lr = rg;
        } else if (rg < (nq + nk)) {
            W = (&ly->wk); bias = ly->bk; out_base = dst_k; out_stride = nk; lr = rg - nq;
        } else {
            W = (&ly->wv); bias = ly->bv; out_base = dst_v; out_stride = nv; lr = rg - (nq + nk);
        }
        const size_t nb = W->n_blocks_per_row;
        const size_t nb_pow2 = (W->nb_pow2 ? W->nb_pow2 : ptlf_nb_pow2(nb, NULL));
        const size_t stride = ptlf_m7_packed_stride(W->n_cols);
        const int sh_c = (int)ptlf_ext_m_q8_chunk_shift((int32_t)W->bpw, (int32_t)nb);
        const uint16_t r_sT = p16_code_r(W->s_T);
        const int32_t off_sT = (int32_t)r_sT - PTLF_BIAS16;
        if (((lr & 3u) == 0u) && (rg + 4u <= r1) && (lr + 4u <= W->n_rows4)) {
            if (W->bpw == 2 && W->m2_bp != NULL && n_tokens < 16) {
                const uint32_t * bp_tile = W->m2_bp + (lr / 4u) * nb * 12u;
                const int16_t * wrel_tile = W->w_rel + lr * nb;
                const int sh_tot = sh_c + 3;
                for (int64_t t = 0; t < n_tokens; ++t) {
                    const uint8_t * base = ((const uint8_t *)x_m7->data) + (size_t)t * stride;
                    const uint16_t rs0 = has_srms ? p16_code_r(s_rms[t]) : PTLF_ONE16;
                    uint16_t * dst_m = out_base + (size_t)t * out_stride + lr;
                    if (r_sT == 0 || (has_srms && rs0 == 0) || !ptlf_m8_tok_nz_c(base, nb)) {
                        for (int ri = 0; ri < 4; ++ri) dst_m[ri] = bias ? bias[lr + (size_t)ri] : 0;
                        continue;
                    }
                    const int32_t rsm_off = (int32_t)rs0 - PTLF_BIAS16;
                    const int32_t base_off = off_sT + rsm_off + ((int32_t)ptlf_m8_tok_q_c(base, nb)) * 256;
                    int32_t hsum4[4];
                    ptlf_isa_m2_bitnet_gemv_4x1(hsum4, bp_tile, wrel_tile, ptlf_m8_tok_i8_c(base, nb), ptlf_m8_tok_rel_c(base, nb), nb, sh_c);
                    const int16_t * hxi16 = W->corr_i8 ? ptlf_m8_tok_hxi16_c(base, nb) : NULL;
                    const uint16_t * hxsc = W->corr_i8 ? ptlf_m8_tok_hxscales_c(base, nb, nb_pow2) : NULL;
                    for (int ri = 0; ri < 4; ++ri) {
                        const size_t rr = lr + (size_t)ri;
                        uint16_t v = ptlf_m_q8_encode_hsum(hsum4[ri], W->row_r_bias[rr] + base_off, sh_tot);
                        if (W->corr_i8 != NULL) v = p16_add(v, ptlf_corr_row_p16(W, rr, off_sT, rsm_off, hxi16, hxsc));
                        if (bias) v = p16_add(v, bias[rr]);
                        dst_m[ri] = v;
                    }
                }
            } else if (W->bpw >= 9 && W->raw_i16 != NULL) {
                const void * w_unp = (const void *)(W->raw_i16 + (lr / 4u) * nb * 128u);
                int64_t t = 0;
                for (; t + 2 <= n_tokens; t += 2) {
                    const uint16_t rs0 = has_srms ? p16_code_r(s_rms[t])     : PTLF_ONE16;
                    const uint16_t rs1 = has_srms ? p16_code_r(s_rms[t + 1]) : PTLF_ONE16;
                    uint16_t out_pair[2][4];
                    ptlf_gemm_tile4x2_raw_q8(
                        out_pair, W, lr, w_unp, sh_c, r_sT, off_sT,
                        has_srms, rs0, (int32_t)rs0 - PTLF_BIAS16, rs1, (int32_t)rs1 - PTLF_BIAS16,
                        ((const uint8_t *)x_m7->data) + (size_t)t * stride,
                        ((const uint8_t *)x_m7->data) + (size_t)(t + 1) * stride, nb, nb_pow2);
                    for (int ti = 0; ti < 2; ++ti) {
                        for (int ri = 0; ri < 4; ++ri) {
                            uint16_t v = out_pair[ti][ri];
                            if (bias) v = p16_add(v, bias[lr + (size_t)ri]);
                            out_base[(size_t)(t + ti) * out_stride + lr + (size_t)ri] = v;
                        }
                    }
                }
                for (; t < n_tokens; ++t) {
                    const uint16_t rs0 = has_srms ? p16_code_r(s_rms[t]) : PTLF_ONE16;
                    uint16_t out4[4];
                    ptlf_gemm_tile4x1_raw_q8(
                        out4, W, lr, w_unp, sh_c, r_sT, off_sT,
                        has_srms, rs0, (int32_t)rs0 - PTLF_BIAS16,
                        ((const uint8_t *)x_m7->data) + (size_t)t * stride, nb, nb_pow2);
                    for (int ri = 0; ri < 4; ++ri) {
                        uint16_t v = out4[ri];
                        if (bias) v = p16_add(v, bias[lr + (size_t)ri]);
                        out_base[(size_t)t * out_stride + lr + (size_t)ri] = v;
                    }
                }
            } else if (W->q_u32 != NULL && n_tokens > 2) {
                const size_t elem_sz = (W->bpw >= 9) ? sizeof(int16_t) : sizeof(int8_t);
                const size_t unp_bytes = nb * 128u * elem_sz;
                int16_t w_stk[16384];
                void * w_heap = (unp_bytes > sizeof(w_stk)) ? malloc(unp_bytes) : NULL;
                void * w_unp  = w_heap ? w_heap : (void *)w_stk;
                const size_t wpb = (size_t)ptlf_ext_m_poly_words_per_blk((int32_t)W->bpw);
                if (W->bpw >= 9) ptlf_unpack_tile4_poly_m9_i16((int16_t *)w_unp, W->q_u32 + (lr * nb) * wpb, nb);
                else             ptlf_unpack_tile4_poly_i8((int8_t *)w_unp,  W->q_u32 + (lr * nb) * wpb, nb, W->bpw);
                int64_t t = 0;
                for (; t + 2 <= n_tokens; t += 2) {
                    const uint16_t rs0 = has_srms ? p16_code_r(s_rms[t])     : PTLF_ONE16;
                    const uint16_t rs1 = has_srms ? p16_code_r(s_rms[t + 1]) : PTLF_ONE16;
                    uint16_t out_pair[2][4];
                    ptlf_gemm_tile4x2_raw_q8(
                        out_pair, W, lr, w_unp, sh_c, r_sT, off_sT,
                        has_srms, rs0, (int32_t)rs0 - PTLF_BIAS16, rs1, (int32_t)rs1 - PTLF_BIAS16,
                        ((const uint8_t *)x_m7->data) + (size_t)t * stride,
                        ((const uint8_t *)x_m7->data) + (size_t)(t + 1) * stride, nb, nb_pow2);
                    for (int ti = 0; ti < 2; ++ti) {
                        for (int ri = 0; ri < 4; ++ri) {
                            uint16_t v = out_pair[ti][ri];
                            if (bias) v = p16_add(v, bias[lr + (size_t)ri]);
                            out_base[(size_t)(t + ti) * out_stride + lr + (size_t)ri] = v;
                        }
                    }
                }
                for (; t < n_tokens; ++t) {
                    const uint16_t rs0 = has_srms ? p16_code_r(s_rms[t]) : PTLF_ONE16;
                    uint16_t out4[4];
                    ptlf_gemm_tile4x1_raw_q8(
                        out4, W, lr, w_unp, sh_c, r_sT, off_sT,
                        has_srms, rs0, (int32_t)rs0 - PTLF_BIAS16,
                        ((const uint8_t *)x_m7->data) + (size_t)t * stride, nb, nb_pow2);
                    for (int ri = 0; ri < 4; ++ri) {
                        uint16_t v = out4[ri];
                        if (bias) v = p16_add(v, bias[lr + (size_t)ri]);
                        out_base[(size_t)t * out_stride + lr + (size_t)ri] = v;
                    }
                }
                free(w_heap);
            } else {
                int64_t t = 0;
                for (; t + 2 <= n_tokens; t += 2) {
                    const uint16_t rs0 = has_srms ? p16_code_r(s_rms[t])     : PTLF_ONE16;
                    const uint16_t rs1 = has_srms ? p16_code_r(s_rms[t + 1]) : PTLF_ONE16;
                    uint16_t out_pair[2][4];
                    ptlf_gemm_tile4x2_q8(
                        out_pair, W, lr, sh_c, r_sT, off_sT,
                        has_srms, rs0, (int32_t)rs0 - PTLF_BIAS16, rs1, (int32_t)rs1 - PTLF_BIAS16,
                        ((const uint8_t *)x_m7->data) + (size_t)t * stride,
                        ((const uint8_t *)x_m7->data) + (size_t)(t + 1) * stride, nb, nb_pow2);
                    for (int ti = 0; ti < 2; ++ti) {
                        for (int ri = 0; ri < 4; ++ri) {
                            uint16_t v = out_pair[ti][ri];
                            if (bias) v = p16_add(v, bias[lr + (size_t)ri]);
                            out_base[(size_t)(t + ti) * out_stride + lr + (size_t)ri] = v;
                        }
                    }
                }
                for (; t < n_tokens; ++t) {
                    const uint16_t rs0 = has_srms ? p16_code_r(s_rms[t]) : PTLF_ONE16;
                    uint16_t out4[4];
                    ptlf_gemm_tile4x1_q8(
                        out4, W, lr, sh_c, r_sT, off_sT,
                        has_srms, rs0, (int32_t)rs0 - PTLF_BIAS16,
                        ((const uint8_t *)x_m7->data) + (size_t)t * stride, nb, nb_pow2);
                    for (int ri = 0; ri < 4; ++ri) {
                        uint16_t v = out4[ri];
                        if (bias) v = p16_add(v, bias[lr + (size_t)ri]);
                        out_base[(size_t)t * out_stride + lr + (size_t)ri] = v;
                    }
                }
            }
            rg += 4u;
        } else {
            for (int64_t t = 0; t < n_tokens; ++t) {
                const uint16_t rs0 = has_srms ? p16_code_r(s_rms[t]) : PTLF_ONE16;
                uint16_t v = ptlf_gemm_row1_q8(
                    W, lr, sh_c, r_sT, off_sT, has_srms, rs0, (int32_t)rs0 - PTLF_BIAS16,
                    ((const uint8_t *)x_m7->data) + (size_t)t * stride, nb, nb_pow2);
                if (bias) v = p16_add(v, bias[lr]);
                out_base[(size_t)t * out_stride + lr] = v;
            }
            ++rg;
        }
    }
}
static inline struct ggml_tensor * ptlf_graph_qkv_fused(struct ggml_context * ctx, ptlf_packed_layer_t * ly, struct ggml_tensor * x_m7, struct ggml_tensor * s_rms) {
    const int64_t n_tot = ((((int64_t)(ly->wq.n_rows)) + ((int64_t)(ly->wk.n_rows))) + ((int64_t)(ly->wv.n_rows)));
    struct ggml_tensor * shape = ggml_new_tensor_1d(ctx, GGML_TYPE_PTLF16, (n_tot * x_m7->ne[1]));
    return ggml_map_custom3(ctx, shape, x_m7, s_rms, ptlf_graph_qkv_fused_op, GGML_N_TASKS_MAX, ly);
}
// Gather arbitrary output rows selected by out_ids (works on both m7 I8 and PTLF16 2D tensors)
static inline void ptlf_graph_gather_rows_op(struct ggml_tensor * dst, const struct ggml_tensor * shape, const struct ggml_tensor * src, const struct ggml_tensor * t_out_ids, int ith, int nth, void * userdata) {
    ((void)(shape));
    ((void)(userdata));
    const int64_t n_out = dst->ne[1];
    const int64_t n_src = src->ne[1];
    const size_t row_bytes = dst->nb[1];
    const size_t src_stride = src->nb[1];
    const int32_t * ids = ((const int32_t *)(t_out_ids->data));
    const int64_t o0 = ((n_out * ((int64_t)(ith))) / ((int64_t)(nth)));
    const int64_t o1 = ((n_out * ((int64_t)((ith + 1)))) / ((int64_t)(nth)));
    for (int64_t o = o0; (o < o1); (++o)) {
        int32_t idx = ids[o];
        if (((idx < 0) || (((int64_t)(idx)) >= n_src))) {
            idx = 0;
        }
        memcpy((((uint8_t *)(dst->data)) + (((size_t)(o)) * row_bytes)), (((const uint8_t *)(src->data)) + (((size_t)(idx)) * src_stride)), row_bytes);
    }
}
static inline struct ggml_tensor * ptlf_graph_gather_rows(struct ggml_context * ctx, struct ggml_tensor * src, struct ggml_tensor * t_out_ids) {
    struct ggml_tensor * shape = ggml_new_tensor_2d(ctx, src->type, src->ne[0], t_out_ids->ne[0]);
    return ggml_map_custom3(ctx, shape, src, t_out_ids, ptlf_graph_gather_rows_op, GGML_N_TASKS_MAX, NULL);
}
// Full LLaMA/Qwen2/Qwen3/Gemma3n/Gemma4/MoE ggml_cgraph builder using Coq-emitted PTLF ops
/* Two-stage TG LM head & Radix KV rollback (ptlf_lmhead_tg.v):
 *   1. TG steps 0..6: initial LM head output via gemv m2
 *   2. TG step 7: batch n=8 LM head via gemm m12 + prefix verification + Radix KV rollback */
static inline void ptlf_graph_tg_pos_sync_op(struct ggml_tensor * dst, const struct ggml_tensor * t_tokens, const struct ggml_tensor * t_pos, int ith, int nth, void * userdata) {
    ((void)(nth));
    ptlf_packed_model_t * pm = (ptlf_packed_model_t *)userdata;
    const int64_t n_tok = t_tokens->ne[0];
    if (ith == 0) {
        const int32_t * poss = (t_pos && t_pos->data) ? (const int32_t *)t_pos->data : NULL;
        const int32_t raw_p = (poss && n_tok > 0) ? poss[0] : 0;
        if (n_tok != 1 || raw_p <= 0) {
            pm->tg_pos_delta = 0;
            pm->tg_rollback_pos = -1;
            if (n_tok > 1) pm->tg_count = 0;
        } else if (pm->tg_rollback_pos >= 0) {
            pm->tg_pos_delta = ptlf_ext_tg_update_pos_delta(raw_p, pm->tg_rollback_pos, pm->tg_pos_delta);
            pm->tg_rollback_pos = -1;
        }
    }
    if (dst != t_tokens && dst->data && t_tokens->data) {
        const int64_t i0 = (n_tok * ith) / nth;
        const int64_t i1 = (n_tok * (ith + 1)) / nth;
        if (i1 > i0) {
            memcpy(((int32_t *)dst->data) + i0, ((const int32_t *)t_tokens->data) + i0, (size_t)(i1 - i0) * sizeof(int32_t));
        }
    }
}

static inline void ptlf_graph_tg_lmhead_prep_op(struct ggml_tensor * dst, const struct ggml_tensor * s_out, const struct ggml_tensor * x_out_m7, const struct ggml_tensor * t_tokens, int ith, int nth, void * userdata) {
    ((void)(nth));
    ptlf_packed_model_t * pm = (ptlf_packed_model_t *)userdata;
    if (ith == 0) {
        const size_t stride = ptlf_m7_packed_stride((size_t)pm->n_embd);
        int32_t slot = pm->tg_count;
        if (slot < 0 || slot >= 8) slot = 0;
        const int32_t * toks = (const int32_t *)t_tokens->data;
        const struct ggml_tensor * tp = (pm->n_layer > 0) ? pm->layers[0].t_pos_cur : NULL;
        const int32_t raw_p = (tp && tp->data) ? ((const int32_t *)tp->data)[0] : 0;
        const int32_t eff_p = ptlf_ext_tg_effective_pos(raw_p, pm->tg_pos_delta);
        if (slot > 0 && eff_p != pm->tg_pos_buf[slot - 1] + 1) {
            slot = 0;
        }
        memcpy(pm->tg_h_buf + (size_t)slot * stride, x_out_m7->data, stride);
        pm->tg_s_buf[slot]   = ((const uint16_t *)s_out->data)[0];
        pm->tg_tok_buf[slot] = toks[0];
        pm->tg_pos_buf[slot] = eff_p;
        pm->tg_active_slot   = slot;
        pm->tg_active_bpw    = ptlf_ext_tg_lmhead_select_bpw(1, slot);
        pm->tg_do_verify     = ptlf_ext_tg_lmhead_should_verify(1, slot);
    }
    if (ith == 0 && dst->data && s_out->data) {
        ((uint16_t *)dst->data)[0] = ((const uint16_t *)s_out->data)[0];
    }
}

static inline void ptlf_graph_tg_lmhead_compute_op(struct ggml_tensor * dst, const struct ggml_tensor * shape, const struct ggml_tensor * x_out_m7, const struct ggml_tensor * prep_sync, int ith, int nth, void * userdata) {
    ((void)(shape));
    ((void)(prep_sync));
    ptlf_packed_model_t * pm = (ptlf_packed_model_t *)userdata;
    const size_t stride = ptlf_m7_packed_stride((size_t)pm->n_embd);
    const size_t n_vocab = (size_t)pm->n_vocab;
    size_t r0 = 0, r1 = 0;
    const ptlf_quant_tensor_t * W_active = (!pm->tg_do_verify) ? &pm->output_w_m3 : &pm->output_w;
    const int64_t n_tok_active = (!pm->tg_do_verify) ? 1 : 8;
    const int active_use_m2_bp = (W_active->bpw == 2 && W_active->m2_bp != NULL && n_tok_active < 16);
    if (!active_use_m2_bp && W_active->amx_b != NULL) {
        ptlf_thread_row_bounds_16(n_vocab, ith, nth, &r0, &r1);
    } else {
        ptlf_thread_row_bounds_4(n_vocab, ith, nth, &r0, &r1);
    }
    const int t_idx = (ith < 256) ? ith : 255;

    if (!pm->tg_do_verify) {
        uint16_t * out_p16 = (uint16_t *)dst->data;
        ptlf_gemm_raw_buf_core(out_p16, &pm->output_w_m3, (const uint8_t *)x_out_m7->data, stride, &pm->tg_s_buf[pm->tg_active_slot], 1, ith, nth);
        if (r0 < r1) {
            int32_t best_i = (int32_t)r0;
            uint16_t best_v = out_p16[r0];
            for (size_t r = r0 + 1; r < r1; ++r) {
                if (ptlf_p16_gt(out_p16[r], best_v)) {
                    best_v = out_p16[r];
                    best_i = (int32_t)r;
                }
            }
            pm->tg_thr_idx[t_idx] = best_i;
            pm->tg_thr_val[t_idx] = best_v;
        } else {
            pm->tg_thr_idx[t_idx] = -1;
            pm->tg_thr_val[t_idx] = 0;
        }
    } else {
        ptlf_gemm_raw_buf_core(pm->tg_logits_m9, &pm->output_w, pm->tg_h_buf, stride, pm->tg_s_buf, 8, ith, nth);
        for (int s = 0; s < 8; ++s) {
            const uint16_t * row_s = pm->tg_logits_m9 + (size_t)s * n_vocab;
            if (r0 < r1) {
                int32_t best_i = (int32_t)r0;
                uint16_t best_v = row_s[r0];
                for (size_t r = r0 + 1; r < r1; ++r) {
                    if (ptlf_p16_gt(row_s[r], best_v)) {
                        best_v = row_s[r];
                        best_i = (int32_t)r;
                    }
                }
                pm->tg_thr_idx8[s][t_idx] = best_i;
                pm->tg_thr_val8[s][t_idx] = best_v;
            } else {
                pm->tg_thr_idx8[s][t_idx] = -1;
                pm->tg_thr_val8[s][t_idx] = 0;
            }
        }
    }
}

static inline void ptlf_radix_rollback_all_layers(ptlf_packed_model_t * pm, int32_t rb_pos) {
    for (int l = 0; l < pm->n_layer; ++l) {
        ptlf_packed_layer_t * ly = &pm->layers[l];
        if (!ly->kv_heads) continue;
        for (int h = 0; h < ly->n_head_kv; ++h) {
            ptlf_radix_m7_head_t * kh = &ly->kv_heads[h];
            for (size_t sid = 0; sid < kh->n_slots; ++sid) {
                ptlf_radix_m7_seq_t * sl = &kh->slots[sid];
                sl->len = (size_t)ptlf_ext_tg_radix_clamp_len(rb_pos, (int32_t)sl->len);
            }
        }
    }
}

static inline void ptlf_graph_tg_lmhead_finalize_op(struct ggml_tensor * dst, const struct ggml_tensor * comp_out, int ith, int nth, void * userdata) {
    ptlf_packed_model_t * pm = (ptlf_packed_model_t *)userdata;
    const size_t n_vocab = (size_t)pm->n_vocab;
    const int n_thr = (nth < 256) ? nth : 256;

    if (!pm->tg_do_verify) {
        if (ith == 0) {
            int32_t best_i = 0;
            uint16_t best_v = 0;
            int have = 0;
            for (int ti = 0; ti < n_thr; ++ti) {
                if (pm->tg_thr_idx[ti] < 0) continue;
                if (!have || ptlf_p16_gt(pm->tg_thr_val[ti], best_v)) {
                    best_v = pm->tg_thr_val[ti];
                    best_i = pm->tg_thr_idx[ti];
                    have = 1;
                }
            }
            pm->tg_draft_top1[pm->tg_active_slot] = best_i;
            pm->tg_count = ptlf_ext_tg_lmhead_next_count(1, pm->tg_active_slot);
        }
        if (dst != comp_out) {
            const size_t r0 = (n_vocab * (size_t)ith) / (size_t)nth;
            const size_t r1 = (n_vocab * (size_t)(ith + 1)) / (size_t)nth;
            if (r1 > r0) {
                memcpy(((uint16_t *)dst->data) + r0, ((const uint16_t *)comp_out->data) + r0, (r1 - r0) * sizeof(uint16_t));
            }
        }
    } else {
        int32_t m9_top1[8];
        for (int s = 0; s < 8; ++s) {
            int32_t best_i = 0;
            uint16_t best_v = 0;
            int have = 0;
            for (int ti = 0; ti < n_thr; ++ti) {
                if (pm->tg_thr_idx8[s][ti] < 0) continue;
                if (!have || ptlf_p16_gt(pm->tg_thr_val8[s][ti], best_v)) {
                    best_v = pm->tg_thr_val8[s][ti];
                    best_i = pm->tg_thr_idx8[s][ti];
                    have = 1;
                }
            }
            m9_top1[s] = best_i;
        }
        int32_t n_acc = 0;
        for (int s = 0; s < 7; ++s) {
            const int32_t fed = pm->tg_tok_buf[s + 1];
            const int32_t drf = pm->tg_draft_top1[s];
            const int ok = (fed == drf) ? (fed == m9_top1[s]) : (drf == m9_top1[s]);
            if (ok) {
                ++n_acc;
            } else {
                break;
            }
        }
        const size_t out_slot = (size_t)n_acc;
        const size_t r0 = (n_vocab * (size_t)ith) / (size_t)nth;
        const size_t r1 = (n_vocab * (size_t)(ith + 1)) / (size_t)nth;
        if (r1 > r0) {
            memcpy(((uint16_t *)dst->data) + r0, pm->tg_logits_m9 + out_slot * n_vocab + r0, (r1 - r0) * sizeof(uint16_t));
        }
        if (ith == 0) {
            if (n_acc < 7) {
                const int32_t rb_pos = ptlf_ext_tg_lmhead_rollback_pos(pm->tg_pos_buf[0], n_acc);
                ptlf_radix_rollback_all_layers(pm, rb_pos);
                pm->tg_rollback_pos = rb_pos;
            }
            pm->tg_count = ptlf_ext_tg_lmhead_next_count(1, pm->tg_active_slot);
        }
    }
}

static inline struct ggml_tensor * ptlf_graph_tg_lmhead(struct ggml_context * ctx, ptlf_packed_model_t * pm, struct ggml_tensor * x_out_m7, struct ggml_tensor * s_out, struct ggml_tensor * t_tokens) {
    struct ggml_tensor * prep = ggml_map_custom3(ctx, s_out, x_out_m7, t_tokens, ptlf_graph_tg_lmhead_prep_op, 1, pm);
    struct ggml_tensor * shape = ggml_new_tensor_2d(ctx, GGML_TYPE_PTLF16, (int64_t)pm->n_vocab, 1);
    struct ggml_tensor * comp = ggml_map_custom3(ctx, shape, x_out_m7, prep, ptlf_graph_tg_lmhead_compute_op, GGML_N_TASKS_MAX, pm);
    return ggml_map_custom1(ctx, comp, ptlf_graph_tg_lmhead_finalize_op, GGML_N_TASKS_MAX, pm);
}

/* Two-phase rotated-m7 ternary-peel LM head: Phase A (3 bpw, REFRESH=R) -> Phase B (m7 top-K) */
static inline void ptlf_graph_oracle_lmhead_phase_a_op(struct ggml_tensor * dst, const struct ggml_tensor * x_out_m7, int ith, int nth, void * userdata) {
    ((void)dst);
    ptlf_packed_model_t * pm = (ptlf_packed_model_t *)userdata;
    const int64_t n_tok = x_out_m7->ne[1];
    const size_t nb = pm->output_w.n_blocks_per_row;
    const size_t stride = ptlf_m7_packed_stride(pm->output_w.n_cols);
    if (n_tok >= (int64_t)nth) {
        const int64_t t0 = (n_tok * ith) / nth;
        const int64_t t1 = (n_tok * (ith + 1)) / nth;
        for (int64_t t = t0; t < t1; ++t) {
            const size_t slot = (size_t)t;
            if (slot < pm->lmhead_oracle_cache.max_slots) {
                const uint8_t * base = ((const uint8_t *)x_out_m7->data) + (size_t)t * stride;
                ptlf_oracle_surface_m7_slot(
                    &pm->lmhead_oracle,
                    ptlf_m8_tok_i8_c(base, nb),
                    ptlf_m8_tok_rel_c(base, nb),
                    &pm->lmhead_oracle_cache, slot);
            }
        }
    } else {
        ptlf_oracle_batch_cache_t * bc = &pm->lmhead_oracle_cache;
        const ptlf_oracle_tensor_t * ot = &pm->lmhead_oracle;
        const size_t n_rows = ot->n_rows;
        const size_t k = bc->k_budget < n_rows ? bc->k_budget : n_rows;
        const size_t r0 = (size_t)ptlf_ext_oracle_tile4_part_start((int32_t)n_rows, (int32_t)ith, (int32_t)nth);
        const size_t r1 = (size_t)ptlf_ext_oracle_tile4_part_end((int32_t)n_rows, (int32_t)ith, (int32_t)nth);
        const size_t c0 = (k * (size_t)ith) / (size_t)nth;
        const size_t c1 = (k * (size_t)(ith + 1)) / (size_t)nth;
        for (int64_t t = 0; t < n_tok; ++t) {
            const size_t slot = (size_t)t;
            if (slot < bc->max_slots && bc->cand_idx && k > 0) {
                const int do_refresh = (ptlf_ext_oracle_should_refresh(bc->refresh_period, bc->step_idx[slot]) != 0);
                if (do_refresh) {
                    const uint8_t * base = ((const uint8_t *)x_out_m7->data) + (size_t)t * stride;
                    uint32_t * cands = bc->cand_idx + slot * bc->k_budget;
                    const size_t want = c1 - c0;
                    const size_t got = ptlf_oracle_surface_m7_range(
                        ot, ptlf_m8_tok_i8_c(base, nb), ptlf_m8_tok_rel_c(base, nb),
                        r0, r1, cands + c0, want);
                    const size_t n_uniq = ptlf_oracle_dedup_tiles4(cands + c0, got);
                    for (size_t j = n_uniq; j < want; ++j) cands[c0 + j] = UINT32_MAX;
                    if (ith == 0) {
                        bc->k_valid[slot] = k;
                    }
                }
            }
        }
    }
}

static inline void ptlf_graph_oracle_lmhead_phase_b_op(struct ggml_tensor * dst, const struct ggml_tensor * shape, const struct ggml_tensor * x_out_m7, const struct ggml_tensor * s_out_t, int ith, int nth, void * userdata) {
    ((void)shape);
    ptlf_packed_model_t * pm = (ptlf_packed_model_t *)userdata;
    const ptlf_quant_tensor_t * W = &pm->output_w;
    ptlf_oracle_batch_cache_t * bc = &pm->lmhead_oracle_cache;
    const size_t n_rows = W->n_rows;
    const size_t nb = W->n_blocks_per_row;
    const size_t nb_pow2 = W->nb_pow2 ? W->nb_pow2 : ptlf_nb_pow2(nb, NULL);
    const int sh_chunk = (int)ptlf_ext_m_q8_chunk_shift((int32_t)W->bpw, (int32_t)nb);
    const uint16_t r_sT = p16_code_r(W->s_T);
    const int32_t r_sT_off = (int32_t)r_sT - PTLF_BIAS16;
    const size_t stride = ptlf_m7_packed_stride(W->n_cols);
    const int64_t n_tok = x_out_m7->ne[1];
    const uint16_t * s_rms = (const uint16_t *)s_out_t->data;
    uint16_t * dst_p16 = (uint16_t *)dst->data;
    const uint16_t floor_p16 = (uint16_t)ptlf_ext_oracle_floor_p16(); /* negative floor logit */

    if (n_tok >= (int64_t)nth) {
        const int64_t t0 = (n_tok * ith) / nth;
        const int64_t t1 = (n_tok * (ith + 1)) / nth;
        for (int64_t t = t0; t < t1; ++t) {
            uint16_t * out_t = dst_p16 + (size_t)t * n_rows;
            const uint8_t * base = ((const uint8_t *)x_out_m7->data) + (size_t)t * stride;
            const uint16_t rs0 = p16_code_r(s_rms[t]);
            const int32_t rs0_off = (int32_t)rs0 - PTLF_BIAS16;
            const size_t slot = (size_t)t;
            if (slot < bc->max_slots && bc->k_valid[slot] > 0) {
                for (size_t r = 0; r < n_rows; ++r) out_t[r] = floor_p16;
                const uint32_t * cands = bc->cand_idx + slot * bc->k_budget;
                const size_t kv = bc->k_valid[slot];
                for (size_t ci = 0; ci < kv; ++ci) {
                    const size_t r0 = (size_t)ptlf_ext_oracle_tile4_base(ptlf_ext_oracle_tile4_id((int32_t)cands[ci]));
                    if (r0 + 4u <= W->n_rows4) {
                        uint16_t out4[4];
                        ptlf_gemm_tile4x1_q8(out4, W, r0, sh_chunk, r_sT, r_sT_off, 1, rs0, rs0_off, base, nb, nb_pow2);
                        for (size_t ri = 0; ri < 4u && r0 + ri < n_rows; ++ri) out_t[r0 + ri] = out4[ri];
                    } else {
                        for (size_t ri = 0; ri < 4u && r0 + ri < n_rows; ++ri) {
                            out_t[r0 + ri] = ptlf_gemm_row1_q8(W, r0 + ri, sh_chunk, r_sT, r_sT_off, 1, rs0, rs0_off, base, nb, nb_pow2);
                        }
                    }
                }
            } else {
                for (size_t r = 0; r < n_rows; ++r) {
                    out_t[r] = ptlf_gemm_row1_q8(W, r, sh_chunk, r_sT, r_sT_off, 1, rs0, rs0_off, base, nb, nb_pow2);
                }
            }
        }
    } else {
        for (int64_t t = 0; t < n_tok; ++t) {
            uint16_t * out_t = dst_p16 + (size_t)t * n_rows;
            const uint8_t * base = ((const uint8_t *)x_out_m7->data) + (size_t)t * stride;
            const uint16_t rs0 = p16_code_r(s_rms[t]);
            const int32_t rs0_off = (int32_t)rs0 - PTLF_BIAS16;
            const size_t r0_clr = (size_t)ptlf_ext_oracle_tile4_part_start((int32_t)n_rows, (int32_t)ith, (int32_t)nth);
            const size_t r1_clr = (size_t)ptlf_ext_oracle_tile4_part_end((int32_t)n_rows, (int32_t)ith, (int32_t)nth);
            for (size_t r = r0_clr; r < r1_clr; ++r) out_t[r] = floor_p16;
            const size_t slot = (size_t)t;
            if (slot < bc->max_slots && bc->k_valid[slot] > 0) {
                const uint32_t * cands = bc->cand_idx + slot * bc->k_budget;
                const size_t kv = bc->k_valid[slot];
                const size_t c0 = (kv * (size_t)ith) / (size_t)nth;
                const size_t c1 = (kv * (size_t)(ith + 1)) / (size_t)nth;
                for (size_t ci = c0; ci < c1; ++ci) {
                    if (cands[ci] == UINT32_MAX) break;
                    const size_t r0 = (size_t)cands[ci];
                    if (r0 + 4u <= W->n_rows4) {
                        uint16_t out4[4];
                        ptlf_gemm_tile4x1_q8(out4, W, r0, sh_chunk, r_sT, r_sT_off, 1, rs0, rs0_off, base, nb, nb_pow2);
                        for (size_t ri = 0; ri < 4u && r0 + ri < n_rows; ++ri) out_t[r0 + ri] = out4[ri];
                    } else {
                        for (size_t ri = 0; ri < 4u && r0 + ri < n_rows; ++ri) {
                            out_t[r0 + ri] = ptlf_gemm_row1_q8(W, r0 + ri, sh_chunk, r_sT, r_sT_off, 1, rs0, rs0_off, base, nb, nb_pow2);
                        }
                    }
                }
                if (ith == 0) {
                    bc->step_idx[slot] += 1;
                }
            }
        }
    }
}

static inline struct ggml_tensor * ptlf_graph_oracle_lmhead(struct ggml_context * ctx, ptlf_packed_model_t * pm, struct ggml_tensor * x_out_m7, struct ggml_tensor * s_out) {
    struct ggml_tensor * sync = ggml_map_custom1_inplace(ctx, x_out_m7, ptlf_graph_oracle_lmhead_phase_a_op, GGML_N_TASKS_MAX, pm);
    struct ggml_tensor * shape = ggml_new_tensor_2d(ctx, GGML_TYPE_PTLF16, (int64_t)pm->n_vocab, x_out_m7->ne[1]);
    return ggml_map_custom3(ctx, shape, sync, s_out, ptlf_graph_oracle_lmhead_phase_b_op, GGML_N_TASKS_MAX, pm);
}
/* Full LLaMA/Qwen2/Qwen3/Gemma3n/Gemma4/MoE ggml_cgraph builder using Coq-emitted PTLF ops */
static inline struct ggml_tensor * ptlf_llama_build_graph(struct ggml_context * ctx, ptlf_packed_model_t * pm, struct ggml_tensor * t_tokens_in, struct ggml_tensor * t_pos, struct ggml_tensor * t_out_ids, int64_t n_tokens, int64_t n_outputs) {
    struct ggml_tensor * t_tokens = ggml_map_custom2(ctx, t_tokens_in, t_pos, ptlf_graph_tg_pos_sync_op, GGML_N_TASKS_MAX, pm);
    const int has_altup = ((pm->n_altup > 1) && (pm->altup_proj_raw.data != NULL));
    const int has_ple = ((pm->per_layer_tok_embd != NULL) && (pm->n_embd_per_layer > 0));
    const int need_hmodes = ((pm->bpw_user > 0) && (pm->bpw_user <= 5));
    int need_p16 = has_ple;
    for (int l = 0; (l < pm->n_layer); (++l)) {
        if ((pm->layers[l].laurel_l_raw.data || pm->layers[l].out_scale)) {
            need_p16 = 1;
        }
    }
    struct ggml_tensor * x0_p16 = ((has_altup || need_p16) ? ptlf_graph_embed_p16(ctx, pm, t_tokens, n_tokens) : NULL);
    struct ggml_tensor * inp_per_layer = (has_ple ? ptlf_graph_ple_precompute(ctx, pm, x0_p16, t_tokens) : NULL);
    struct ggml_tensor * streams = (has_altup ? ptlf_graph_altup_expand(ctx, pm, x0_p16) : NULL);
    struct ggml_tensor * x_p16 = (((!has_altup) && need_p16) ? x0_p16 : NULL);
    struct ggml_tensor * x_m7 = (has_altup ? NULL : ptlf_graph_embed_m7(ctx, pm, t_tokens, n_tokens));
    struct ggml_tensor * * kv_syncs = ((struct ggml_tensor * *)(calloc(((size_t)(((pm->n_layer > 0) ? pm->n_layer : 1))), sizeof(struct ggml_tensor *))));
    pm->rope_args.head_dim = pm->head_dim;
    pm->rope_args.n_rot = pm->n_rot;
    pm->rope_args.rope_type = pm->rope_type;
    pm->rope_args.rope_step = pm->rope_step;
    pm->rope_args.sin_qtr = pm->sin_qtr;
    pm->rope_args.pos_delta_ptr = (&pm->tg_pos_delta);
    for (int l = 0; (l < pm->n_layer); (++l)) {
        ptlf_packed_layer_t * ly = (&pm->layers[l]);
        ly->t_pos_cur = t_pos;
        ly->pos_delta_ptr = (&pm->tg_pos_delta);
        struct ggml_tensor * preds = NULL;
        struct ggml_tensor * act_pred = NULL;
        if (has_altup) {
            preds = ptlf_graph_altup_predict(ctx, pm, ly, streams, ((int32_t)(n_tokens)));
            act_pred = ggml_view_2d(ctx, preds, pm->n_embd, n_tokens, preds->nb[1], ((((size_t)(pm->i_altup_act)) * ((size_t)(n_tokens))) * preds->nb[1]));
            x_m7 = ptlf_graph_pack_m7_ex(ctx, act_pred, 1, need_hmodes);
        }
        struct ggml_tensor * x_in_m7 = x_m7;
        ly->attn_norm_args.n_cols = ((size_t)(pm->n_embd));
        ly->attn_norm_args.eps = pm->eps_p16;
        ly->layer_rope_args = pm->rope_args;
        ly->layer_rope_args.head_dim = ly->head_dim;
        ly->layer_rope_args.n_rot = (int)ptlf_ext_ptlf_layer_rope_n_rot((int32_t)pm->rope_args.n_rot, (int32_t)ly->head_dim);
        ly->rope_args_ptr = (&ly->layer_rope_args);
        const int has_laurel_now = (ly->laurel_l_raw.data && ly->laurel_r_raw.data) ? 1 : 0;
        int has_cuda_rms = 0;
#if defined(PTLF_HAVE_CUDA)
        has_cuda_rms = ptlf_cuda_enabled() ? 1 : 0;
#endif
        const int is_shared_kv_pre = ((!ly->is_recr) && (ly->kv_src_layer >= 0) && (ly->kv_src_layer < l)) ? 1 : 0;
        const int fuse_rms_attn = ((!ly->is_recr) && (!is_shared_kv_pre) &&
            ptlf_ext_ptlf_should_fuse_rms_into_gemm((int32_t)n_tokens, has_laurel_now, has_cuda_rms));
        struct ggml_tensor * s_attn = fuse_rms_attn ? x_m7 : ptlf_graph_rms_scale_m7(ctx, x_m7, (&ly->attn_norm_args));
        struct ggml_tensor * laurel_out = NULL;
        if ((ly->laurel_l_raw.data && ly->laurel_r_raw.data)) {
            ly->attn_norm_args.gamma = ly->attn_norm;
            struct ggml_tensor * ln_in = ptlf_graph_rmsnorm_p16(ctx, (has_altup ? act_pred : x_p16), (&ly->attn_norm_args));
            laurel_out = ptlf_graph_laurel(ctx, pm, ly, ln_in);
        }
        struct ggml_tensor * attn_out = NULL;
        if (ly->is_recr) {
            struct ggml_tensor * qkv_in = NULL;
            struct ggml_tensor * z_dn = NULL;
            if ((ly->wqkv_z.n_rows > 0)) {
                qkv_in = ptlf_graph_gemm_scaled(ctx, (&ly->wqkv_z), x_m7, s_attn);
                struct ggml_tensor * z_shape = ggml_new_tensor_2d(ctx, GGML_TYPE_PTLF16, (((int64_t)(ly->dn_head_v_dim)) * ((int64_t)(ly->dn_n_v_heads))), qkv_in->ne[1]);
                z_dn = ggml_map_custom2(ctx, z_shape, qkv_in, ptlf_graph_dn_extract_z_op, GGML_N_TASKS_MAX, ly);
            } else {
                qkv_in = ptlf_graph_gemm_scaled(ctx, (&ly->wqkv), x_m7, s_attn);
                z_dn = ptlf_graph_gemm_scaled(ctx, (&ly->wqkv_gate), x_m7, s_attn);
            }
            struct ggml_tensor * ba_dn = NULL;
            if ((ly->ssm_ba.n_rows > 0)) {
                ba_dn = ptlf_graph_gemm_scaled(ctx, (&ly->ssm_ba), x_m7, s_attn);
            } else {
                struct ggml_tensor * beta_dn = ptlf_graph_gemm_scaled(ctx, (&ly->ssm_beta), x_m7, s_attn);
                struct ggml_tensor * alpha_dn = ptlf_graph_gemm_scaled(ctx, (&ly->ssm_alpha), x_m7, s_attn);
                struct ggml_tensor * ba_shape = ggml_new_tensor_2d(ctx, GGML_TYPE_PTLF16, (((int64_t)(2)) * ly->dn_n_v_heads), beta_dn->ne[1]);
                ba_dn = ggml_map_custom3(ctx, ba_shape, beta_dn, alpha_dn, ptlf_graph_dn_concat_ba_op, GGML_N_TASKS_MAX, NULL);
            }
            struct ggml_tensor * dn_ctx = ptlf_graph_deltanet(ctx, ly, qkv_in, z_dn, ba_dn, t_pos);
            struct ggml_tensor * dn_m7 = ptlf_graph_pack_m7_ex(ctx, dn_ctx, 1, need_hmodes);
            attn_out = ptlf_graph_gemm(ctx, (&ly->ssm_out), dn_m7);
        } else {
            struct ggml_tensor * q = NULL;
            struct ggml_tensor * k = NULL;
            struct ggml_tensor * v = NULL;
            const int is_shared_kv = ((ly->kv_src_layer >= 0) && (ly->kv_src_layer < l));
            int use_fused_qkv = (!is_shared_kv);
#if defined(PTLF_HAVE_CUDA)
            if (ptlf_cuda_enabled()) {
                use_fused_qkv = 0;
            }
#endif
            const int fuse_rope_qk = ptlf_ext_ptlf_should_fuse_rope_qk(
                use_fused_qkv, ly->attn_q_norm != NULL, ly->attn_k_norm != NULL, ly->has_q_gate != 0, is_shared_kv);
            struct ggml_tensor * q_gate = NULL;
            struct ggml_tensor * attn_ctx = NULL;
            if (fuse_rope_qk) {
                struct ggml_tensor * qkv_flat = ptlf_graph_qkv_fused(ctx, ly, x_m7, s_attn);
                const int64_t nq = ((int64_t)(ly->wq.n_rows));
                const int64_t nk = ((int64_t)(ly->wk.n_rows));
                const int64_t nv = ((int64_t)(ly->wv.n_rows));
                struct ggml_tensor * qk_rope = ptlf_graph_rope_qk_pos(ctx, ly, qkv_flat, t_pos, n_tokens);
                q = ggml_view_2d(ctx, qk_rope, nq, n_tokens, (((size_t)(nq)) * sizeof(uint16_t)), 0);
                k = ggml_view_2d(ctx, qk_rope, nk, n_tokens, (((size_t)(nk)) * sizeof(uint16_t)), ((((size_t)(nq)) * ((size_t)(n_tokens))) * sizeof(uint16_t)));
                v = ggml_view_2d(ctx, qkv_flat, nv, n_tokens, (((size_t)(nv)) * sizeof(uint16_t)), ((((size_t)((nq + nk))) * ((size_t)(n_tokens))) * sizeof(uint16_t)));
                attn_ctx = ptlf_graph_radix_attn_with_sync(ctx, ly, q, k, v, t_tokens, (&kv_syncs[l]));
            } else {
            if (use_fused_qkv) {
                struct ggml_tensor * qkv_flat = ptlf_graph_qkv_fused(ctx, ly, x_m7, s_attn);
                const int64_t nq = ((int64_t)(ly->wq.n_rows));
                const int64_t nk = ((int64_t)(ly->wk.n_rows));
                const int64_t nv = ((int64_t)(ly->wv.n_rows));
                q = ggml_view_2d(ctx, qkv_flat, nq, n_tokens, (((size_t)(nq)) * sizeof(uint16_t)), 0);
                k = ggml_view_2d(ctx, qkv_flat, nk, n_tokens, (((size_t)(nk)) * sizeof(uint16_t)), ((((size_t)(nq)) * ((size_t)(n_tokens))) * sizeof(uint16_t)));
                v = ggml_view_2d(ctx, qkv_flat, nv, n_tokens, (((size_t)(nv)) * sizeof(uint16_t)), ((((size_t)((nq + nk))) * ((size_t)(n_tokens))) * sizeof(uint16_t)));
            } else {
                q = ptlf_graph_bias_add(ctx, ptlf_graph_gemm_scaled(ctx, (&ly->wq), x_m7, s_attn), ly->bq);
            }
            if (ly->has_q_gate) {
                struct ggml_tensor * q_shape = ggml_new_tensor_2d(ctx, GGML_TYPE_PTLF16, (((int64_t)(ly->n_head)) * ((int64_t)(ly->head_dim))), q->ne[1]);
                struct ggml_tensor * g_shape = ggml_new_tensor_2d(ctx, GGML_TYPE_PTLF16, (((int64_t)(ly->n_head)) * ((int64_t)(ly->head_dim))), q->ne[1]);
                q_gate = ggml_map_custom2(ctx, g_shape, q, ptlf_graph_qgate_extract_g_op, GGML_N_TASKS_MAX, ly);
                q = ggml_map_custom2(ctx, q_shape, q, ptlf_graph_qgate_extract_q_op, GGML_N_TASKS_MAX, ly);
            }
            if (ly->attn_q_norm) {
                ly->q_norm_args.n_cols = ((size_t)(ly->head_dim));
                ly->q_norm_args.eps = pm->eps_p16;
                ly->q_norm_args.gamma = ly->attn_q_norm;
                q = ptlf_graph_rmsnorm_head_p16(ctx, q, (&ly->q_norm_args));
            }
            q = ptlf_graph_rope_pos(ctx, q, t_pos, (&ly->layer_rope_args));
            if (is_shared_kv) {
                attn_ctx = ptlf_graph_radix_attn_shared(ctx, ly, q, kv_syncs[ly->kv_src_layer]);
            } else {
                if ((!use_fused_qkv)) {
                    k = ptlf_graph_bias_add(ctx, ptlf_graph_gemm_scaled(ctx, (&ly->wk), x_m7, s_attn), ly->bk);
                    v = ptlf_graph_bias_add(ctx, ptlf_graph_gemm_scaled(ctx, (&ly->wv), x_m7, s_attn), ly->bv);
                }
                if (ly->attn_k_norm) {
                    ly->k_norm_args.n_cols = ((size_t)(ly->head_dim));
                    ly->k_norm_args.eps = pm->eps_p16;
                    ly->k_norm_args.gamma = ly->attn_k_norm;
                    k = ptlf_graph_rmsnorm_head_p16(ctx, k, (&ly->k_norm_args));
                }
                if (ly->use_v_norm) {
                    ly->v_norm_args.n_cols = ((size_t)(ly->head_dim));
                    ly->v_norm_args.eps = pm->eps_p16;
                    ly->v_norm_args.gamma = NULL;
                    v = ptlf_graph_rmsnorm_head_p16(ctx, v, (&ly->v_norm_args));
                }
                k = ptlf_graph_rope_pos(ctx, k, t_pos, (&ly->layer_rope_args));
                attn_ctx = ptlf_graph_radix_attn_with_sync(ctx, ly, q, k, v, t_tokens, (&kv_syncs[l]));
            }
            }
            struct ggml_tensor * ctx_m7 = (q_gate ? ptlf_graph_pack_m7_ex(ctx, ptlf_graph_unrot_mul_sigmoid(ctx, attn_ctx, q_gate), 1, need_hmodes) : ptlf_graph_pack_m7_ex(ctx, attn_ctx, ((ly->head_dim % 32) != 0 ? 1 : 0), need_hmodes));
            const int fuse_wo_res = (n_tokens >= 8 && ly->wo.amx_b == NULL && pm->residual_scale_p16 == 0 &&
                ptlf_ext_ptlf_should_fuse_gemm_res(ly->attn_post_norm != NULL, laurel_out != NULL, has_altup, ly->bo != NULL, x_p16 != NULL));
            if (fuse_wo_res) {
                ly->wo_res_args.W = &ly->wo;
                ly->wo_res_args.do_rot = (ly->wo.left_rot ? 0 : 1);
                ly->wo_res_args.need_hmodes = need_hmodes;
                x_m7 = ptlf_graph_gemm_res_add_m7(ctx, x_m7, ctx_m7, &ly->wo_res_args);
                attn_out = NULL;
            } else {
                attn_out = ptlf_graph_bias_add(ctx, ptlf_graph_gemm(ctx, (&ly->wo), ctx_m7), ly->bo);
            }
        }
        struct ggml_tensor * attn_laurel = NULL;
        if (attn_out != NULL) {
        if (ly->attn_post_norm) {
            ly->attn_post_norm_args.n_cols = ((size_t)(pm->n_embd));
            ly->attn_post_norm_args.eps = pm->eps_p16;
            ly->attn_post_norm_args.gamma = ly->attn_post_norm;
            attn_out = ptlf_graph_rmsnorm_p16(ctx, attn_out, (&ly->attn_post_norm_args));
        }
        if (pm->residual_scale_p16 != 0) {
            attn_out = ptlf_graph_scale_p16(ctx, attn_out, pm->residual_scale_p16);
        }
        if (laurel_out) {
            struct ggml_tensor * cur_p16 = ptlf_graph_add(ctx, (has_altup ? act_pred : x_p16), attn_out);
            attn_laurel = ptlf_graph_add_scale_inv_sqrt2(ctx, cur_p16, laurel_out);
            x_m7 = ptlf_graph_pack_m7_ex(ctx, attn_laurel, 1, need_hmodes);
            if (((!has_altup) && x_p16)) {
                x_p16 = attn_laurel;
            }
        } else {
            if (has_altup) {
                attn_laurel = ptlf_graph_add(ctx, act_pred, attn_out);
                x_m7 = ptlf_graph_pack_m7_ex(ctx, attn_laurel, 1, need_hmodes);
            } else {
                x_m7 = ptlf_graph_res_add_m7_ex(ctx, x_m7, attn_out, (ly->wo.left_rot ? 0 : 1), need_hmodes);
                if (x_p16) {
                    x_p16 = ptlf_graph_add(ctx, x_p16, attn_out);
                }
            }
        }
        }
        ly->ffn_norm_args.n_cols = ((size_t)(pm->n_embd));
        ly->ffn_norm_args.eps = pm->eps_p16;
        const int fuse_rms_ffn = ((ly->n_expert == 0) &&
            ptlf_ext_ptlf_should_fuse_rms_into_gemm((int32_t)n_tokens, 0, has_cuda_rms));
        struct ggml_tensor * s_ffn = fuse_rms_ffn ? x_m7 : ptlf_graph_rms_scale_m7(ctx, x_m7, (&ly->ffn_norm_args));
        struct ggml_tensor * ff_out = NULL;
        if ((ly->n_expert > 0)) {
            ly->moe_route_args.n_expert_used = ly->n_expert_used;
            ly->moe_route_args.norm_weights = ly->moe_norm_weights;
            ly->moe_route_args.use_sigmoid = ly->moe_use_sigmoid;
            struct ggml_tensor * s_router = (ly->ffn_gate_inp_s ? ptlf_graph_scale_p16(ctx, s_ffn, p16_rsqrt(p16_of_pos_int(((int32_t)(pm->n_embd))))) : s_ffn);
            struct ggml_tensor * r_logits = ly->moe_pre_attn_router
                ? ptlf_graph_bias_add(ctx, ptlf_graph_gemm(ctx, (&ly->ffn_gate_inp), x_in_m7), ly->ffn_gate_inp_b)
                : ptlf_graph_bias_add(ctx, ptlf_graph_gemm_scaled(ctx, (&ly->ffn_gate_inp), x_m7, s_router), ly->ffn_gate_inp_b);
            struct ggml_tensor * r_weights = NULL;
            struct ggml_tensor * r_ids = ptlf_graph_moe_route_p16(ctx, r_logits, (&ly->moe_route_args), (&r_weights));
            struct ggml_tensor * gate = ptlf_graph_moe_bias_add(ctx, ptlf_graph_moe_scale_tok(ctx, ptlf_graph_moe_mmid_m32(ctx, (&ly->w_gate_exps), x_m7, r_ids), s_ffn), r_ids, ly->w_gate_exps_b);
            struct ggml_tensor * up = ptlf_graph_moe_bias_add(ctx, ptlf_graph_moe_scale_tok(ctx, ptlf_graph_moe_mmid_m32(ctx, (&ly->w_up_exps), x_m7, r_ids), s_ffn), r_ids, ly->w_up_exps_b);
            struct ggml_tensor * ff_h = (ly->swiglu_limit ? ptlf_graph_swiglu_clamped(ctx, gate, up, ly) : (ly->use_reglu ? ptlf_graph_reglu(ctx, gate, up) : (ly->use_geglu ? ptlf_graph_geglu(ctx, gate, up) : ptlf_graph_swiglu(ctx, gate, up))));
            struct ggml_tensor * ff_m7 = ptlf_graph_pack_m7_ex(ctx, ff_h, 1, need_hmodes);
            struct ggml_tensor * down = ptlf_graph_moe_bias_add(ctx, ptlf_graph_moe_mmid_m32(ctx, (&ly->w_down_exps), ff_m7, r_ids), r_ids, ly->w_down_exps_b);
            ff_out = ptlf_graph_moe_combine_p16(ctx, down, r_weights);
            if (ly->ffn_post_norm_2) {
                ly->ffn_post_norm_2_args.n_cols = ((size_t)(pm->n_embd));
                ly->ffn_post_norm_2_args.eps = pm->eps_p16;
                ly->ffn_post_norm_2_args.gamma = ly->ffn_post_norm_2;
                ff_out = ptlf_graph_rmsnorm_p16(ctx, ff_out, (&ly->ffn_post_norm_2_args));
            }
            if ((ly->w_gate.n_rows > 0)) {
                struct ggml_tensor * dg = ptlf_graph_gemm_scaled(ctx, (&ly->w_gate), x_m7, s_ffn);
                struct ggml_tensor * du = ptlf_graph_gemm_scaled(ctx, (&ly->w_up), x_m7, s_ffn);
                struct ggml_tensor * dh = ptlf_graph_pack_m7_ex(ctx, (ly->use_geglu ? ptlf_graph_geglu(ctx, dg, du) : ptlf_graph_swiglu(ctx, dg, du)), 1, need_hmodes);
                struct ggml_tensor * dm = ptlf_graph_gemm(ctx, (&ly->w_down), dh);
                if (ly->ffn_post_norm_1) {
                    ly->ffn_post_norm_1_args.n_cols = ((size_t)(pm->n_embd));
                    ly->ffn_post_norm_1_args.eps = pm->eps_p16;
                    ly->ffn_post_norm_1_args.gamma = ly->ffn_post_norm_1;
                    dm = ptlf_graph_rmsnorm_p16(ctx, dm, (&ly->ffn_post_norm_1_args));
                }
                ff_out = ptlf_graph_add(ctx, ff_out, dm);
            } else {
                if ((ly->w_gate_shexp.n_rows > 0)) {
                    struct ggml_tensor * sg = ptlf_graph_gemm_scaled(ctx, (&ly->w_gate_shexp), x_m7, s_ffn);
                    struct ggml_tensor * su = ptlf_graph_gemm_scaled(ctx, (&ly->w_up_shexp), x_m7, s_ffn);
                    struct ggml_tensor * sh = ptlf_graph_pack_m7_ex(ctx, (ly->use_geglu ? ptlf_graph_geglu(ctx, sg, su) : ptlf_graph_swiglu(ctx, sg, su)), 1, need_hmodes);
                    ff_out = ptlf_graph_add(ctx, ff_out, ptlf_graph_gemm(ctx, (&ly->w_down_shexp), sh));
                }
            }
        } else {
            struct ggml_tensor * ff_m7 = NULL;
            int has_cuda_now = 0;
#if defined(PTLF_HAVE_CUDA)
            has_cuda_now = ptlf_cuda_enabled() ? 1 : 0;
#endif
            if (n_tokens >= 8 && ly->w_gate.amx_b == NULL && ly->w_up.amx_b == NULL &&
                ptlf_ext_ptlf_should_fuse_glu_pack((int32_t)ly->w_gate.n_rows, has_cuda_now)) {
                ff_m7 = ptlf_graph_ffn_glu_pack_fused(ctx, ly, x_m7, s_ffn);
            } else {
                struct ggml_tensor * ff_h = NULL;
#if defined(PTLF_HAVE_CUDA)
                if (has_cuda_now) {
                    struct ggml_tensor * gate = ptlf_graph_gemm_scaled(ctx, (&ly->w_gate), x_m7, s_ffn);
                    struct ggml_tensor * up = ptlf_graph_gemm_scaled(ctx, (&ly->w_up), x_m7, s_ffn);
                    ff_h = (ly->use_geglu ? ptlf_graph_geglu(ctx, gate, up) : ptlf_graph_swiglu(ctx, gate, up));
                } else {
                    ff_h = ptlf_graph_ffn_glu_fused(ctx, ly, x_m7, s_ffn);
                }
#else
                ff_h = ptlf_graph_ffn_glu_fused(ctx, ly, x_m7, s_ffn);
#endif
                ff_m7 = ptlf_graph_pack_m7_ex(ctx, ff_h, 1, need_hmodes);
            }
            const int fuse_wd_res = (n_tokens >= 8 && ly->w_down.amx_b == NULL && !has_ple && pm->residual_scale_p16 == 0 &&
                ptlf_ext_ptlf_should_fuse_gemm_res(ly->ffn_post_norm != NULL, 0, has_altup, 0, x_p16 != NULL));
            if (fuse_wd_res) {
                ly->wdown_res_args.W = &ly->w_down;
                ly->wdown_res_args.do_rot = (ly->w_down.left_rot ? 0 : 1);
                ly->wdown_res_args.need_hmodes = need_hmodes;
                x_m7 = ptlf_graph_gemm_res_add_m7(ctx, x_m7, ff_m7, &ly->wdown_res_args);
                ff_out = NULL;
            } else {
                ff_out = ptlf_graph_gemm(ctx, (&ly->w_down), ff_m7);
            }
        }
        if (ff_out != NULL) {
        if (ly->ffn_post_norm) {
            ly->ffn_post_norm_args.n_cols = ((size_t)(pm->n_embd));
            ly->ffn_post_norm_args.eps = pm->eps_p16;
            ly->ffn_post_norm_args.gamma = ly->ffn_post_norm;
            ff_out = ptlf_graph_rmsnorm_p16(ctx, ff_out, (&ly->ffn_post_norm_args));
        }
        if (pm->residual_scale_p16 != 0) {
            ff_out = ptlf_graph_scale_p16(ctx, ff_out, pm->residual_scale_p16);
        }
        if (has_altup) {
            struct ggml_tensor * act_ffn = ptlf_graph_add(ctx, attn_laurel, ff_out);
            struct ggml_tensor * corrected = ptlf_graph_altup_correct(ctx, pm, ly, preds, act_ffn);
            if ((has_ple && (ly->per_layer_inp_gate_raw.data && ly->per_layer_proj_raw.data))) {
                struct ggml_tensor * fp = ggml_view_2d(ctx, corrected, pm->n_embd, n_tokens, corrected->nb[1], ((((size_t)(pm->i_altup_act)) * ((size_t)(n_tokens))) * corrected->nb[1]));
                fp = ptlf_graph_mul_row_p16(ctx, fp, ly->altup_correct_scale);
                fp = ptlf_graph_gelu_p16(ctx, ptlf_graph_gemm_or_native(ctx, (&ly->per_layer_inp_gate), (&ly->per_layer_inp_gate_raw), fp));
                struct ggml_tensor * ple_l = ggml_view_2d(ctx, inp_per_layer, pm->n_embd_per_layer, n_tokens, inp_per_layer->nb[1], ((((size_t)(l)) * ((size_t)(n_tokens))) * inp_per_layer->nb[1]));
                fp = ptlf_graph_mul(ctx, fp, ple_l);
                fp = ptlf_graph_gemm_or_native(ctx, (&ly->per_layer_proj), (&ly->per_layer_proj_raw), fp);
                if (ly->per_layer_post_norm) {
                    ly->per_layer_post_norm_args.n_cols = ((size_t)(pm->n_embd));
                    ly->per_layer_post_norm_args.eps = pm->eps_p16;
                    ly->per_layer_post_norm_args.gamma = ly->per_layer_post_norm;
                    fp = ptlf_graph_rmsnorm_p16(ctx, fp, (&ly->per_layer_post_norm_args));
                }
                corrected = ptlf_graph_altup_ple_add(ctx, pm, corrected, fp);
            }
            streams = corrected;
        } else {
            x_m7 = ptlf_graph_res_add_m7_ex(ctx, x_m7, ff_out, (ly->w_down.left_rot ? 0 : 1), need_hmodes);
            if (x_p16) {
                x_p16 = ptlf_graph_add(ctx, x_p16, ff_out);
            }
            if ((has_ple && (ly->per_layer_inp_gate_raw.data && ly->per_layer_proj_raw.data))) {
                struct ggml_tensor * pe = ptlf_graph_gelu_p16(ctx, ptlf_graph_gemm_or_native(ctx, (&ly->per_layer_inp_gate), (&ly->per_layer_inp_gate_raw), x_p16));
                struct ggml_tensor * ple_l = ggml_view_2d(ctx, inp_per_layer, pm->n_embd_per_layer, n_tokens, inp_per_layer->nb[1], ((((size_t)(l)) * ((size_t)(n_tokens))) * inp_per_layer->nb[1]));
                pe = ptlf_graph_mul(ctx, pe, ple_l);
                pe = ptlf_graph_gemm_or_native(ctx, (&ly->per_layer_proj), (&ly->per_layer_proj_raw), pe);
                if (ly->per_layer_post_norm) {
                    ly->per_layer_post_norm_args.n_cols = ((size_t)(pm->n_embd));
                    ly->per_layer_post_norm_args.eps = pm->eps_p16;
                    ly->per_layer_post_norm_args.gamma = ly->per_layer_post_norm;
                    pe = ptlf_graph_rmsnorm_p16(ctx, pe, (&ly->per_layer_post_norm_args));
                }
                x_p16 = ptlf_graph_add(ctx, x_p16, pe);
                x_m7 = ptlf_graph_res_add_m7_ex(ctx, x_m7, pe, 1, need_hmodes);
            }
            if ((ly->out_scale && x_p16)) {
                x_p16 = ptlf_graph_scale_p16(ctx, x_p16, ly->out_scale[0]);
                x_m7 = ptlf_graph_pack_m7_ex(ctx, x_p16, 1, need_hmodes);
            }
        }
        }
    }
    free(kv_syncs);
    if (has_altup) {
        x_m7 = ptlf_graph_pack_m7_ex(ctx, ptlf_graph_altup_unembed(ctx, pm, streams, ((int32_t)(n_tokens))), 1, need_hmodes);
    }
    struct ggml_tensor * x_out_m7 = x_m7;
    if ((t_out_ids != NULL)) {
        x_out_m7 = ptlf_graph_gather_rows(ctx, x_m7, t_out_ids);
    } else {
        if ((n_outputs < n_tokens)) {
            x_out_m7 = ggml_view_2d(ctx, x_m7, x_m7->ne[0], n_outputs, x_m7->nb[1], (((size_t)((n_tokens - n_outputs))) * x_m7->nb[1]));
        }
    }
    pm->out_norm_args.n_cols = ((size_t)(pm->n_embd));
    pm->out_norm_args.eps = pm->eps_p16;
    struct ggml_tensor * s_out = ptlf_graph_rms_scale_m7(ctx, x_out_m7, (&pm->out_norm_args));
    const int use_staged_tg = ((ptlf_ext_ptlf_tg_enable_m3_stage() || pm->tg_enable_staged) && n_tokens == 1 && n_outputs == 1 && pm->output_w_m3.n_rows > 0 && pm->tg_h_buf != NULL && pm->tg_logits_m9 != NULL);
    struct ggml_tensor * logits_p16 = use_staged_tg
        ? ptlf_graph_tg_lmhead(ctx, pm, x_out_m7, s_out, t_tokens)
        : ((pm->lmhead_oracle_ready && n_tokens == 1 && n_outputs == 1)
            ? ptlf_graph_oracle_lmhead(ctx, pm, x_out_m7, s_out)
            : ptlf_graph_gemm_scaled(ctx, (&pm->output_w), x_out_m7, s_out));
    if ((pm->logit_scale_p16 != 0)) {
        logits_p16 = ptlf_graph_scale_p16(ctx, logits_p16, pm->logit_scale_p16);
    }
    if ((pm->final_softcap_p16 != 0)) {
        logits_p16 = ptlf_graph_softcap(ctx, logits_p16, (&pm->final_softcap_p16));
    }
    return ptlf_graph_decode_f32(ctx, logits_p16);
}
static inline struct ggml_tensor * ptlf_llama_build_native_graph(struct ggml_context * ctx, ptlf_packed_model_t * pm, struct ggml_tensor * t_tokens, struct ggml_tensor * t_pos, struct ggml_tensor * t_out_ids, int64_t n_tokens, int64_t n_outputs) {
    const int has_altup = ((pm->n_altup > 1) && (pm->altup_proj_raw.data != NULL));
    const int has_ple = ((pm->per_layer_tok_embd != NULL) && (pm->n_embd_per_layer > 0));
    struct ggml_tensor * x = ptlf_graph_embed_p16(ctx, pm, t_tokens, n_tokens);
    struct ggml_tensor * inp_per_layer = (has_ple ? ptlf_graph_ple_precompute(ctx, pm, x, t_tokens) : NULL);
    struct ggml_tensor * streams = (has_altup ? ptlf_graph_altup_expand(ctx, pm, x) : NULL);
    struct ggml_tensor * * kv_syncs = ((struct ggml_tensor * *)(calloc(((size_t)(((pm->n_layer > 0) ? pm->n_layer : 1))), sizeof(struct ggml_tensor *))));
    pm->rope_args.head_dim = pm->head_dim;
    pm->rope_args.n_rot = pm->n_rot;
    pm->rope_args.rope_type = pm->rope_type;
    pm->rope_args.rope_step = pm->rope_step;
    pm->rope_args.sin_qtr = pm->sin_qtr;
    for (int l = 0; (l < pm->n_layer); (++l)) {
        ptlf_packed_layer_t * ly = (&pm->layers[l]);
        ly->t_pos_cur = t_pos;
        struct ggml_tensor * preds = NULL;
        if (has_altup) {
            preds = ptlf_graph_altup_predict(ctx, pm, ly, streams, ((int32_t)(n_tokens)));
            x = ggml_view_2d(ctx, preds, pm->n_embd, n_tokens, preds->nb[1], ((((size_t)(pm->i_altup_act)) * ((size_t)(n_tokens))) * preds->nb[1]));
        }
        struct ggml_tensor * x_in = x;
        ly->attn_norm_args.n_cols = ((size_t)(pm->n_embd));
        ly->attn_norm_args.eps = pm->eps_p16;
        ly->attn_norm_args.gamma = ly->attn_norm;
        ly->layer_rope_args = pm->rope_args;
        ly->layer_rope_args.head_dim = ly->head_dim;
        ly->layer_rope_args.n_rot = (int)ptlf_ext_ptlf_layer_rope_n_rot((int32_t)pm->rope_args.n_rot, (int32_t)ly->head_dim);
        ly->rope_args_ptr = (&ly->layer_rope_args);
        struct ggml_tensor * x_norm = ptlf_graph_rmsnorm_p16(ctx, x, (&ly->attn_norm_args));
        struct ggml_tensor * laurel_out = ((ly->laurel_l_raw.data && ly->laurel_r_raw.data) ? ptlf_graph_laurel(ctx, pm, ly, x_norm) : NULL);
        struct ggml_tensor * attn_out = NULL;
        if (ly->is_recr) {
            struct ggml_tensor * qkv_in = NULL;
            struct ggml_tensor * z_dn = NULL;
            if (ly->wqkv_z_raw.data) {
                qkv_in = ptlf_graph_native_gemm(ctx, (&ly->wqkv_z_raw), x_norm);
                struct ggml_tensor * z_shape = ggml_new_tensor_2d(ctx, GGML_TYPE_PTLF16, (((int64_t)(ly->dn_head_v_dim)) * ((int64_t)(ly->dn_n_v_heads))), qkv_in->ne[1]);
                z_dn = ggml_map_custom2(ctx, z_shape, qkv_in, ptlf_graph_dn_extract_z_op, GGML_N_TASKS_MAX, ly);
            } else {
                qkv_in = ptlf_graph_native_gemm(ctx, (&ly->wqkv_raw), x_norm);
                z_dn = ptlf_graph_native_gemm(ctx, (&ly->wqkv_gate_raw), x_norm);
            }
            struct ggml_tensor * ba_dn = NULL;
            if (ly->ssm_ba_raw.data) {
                ba_dn = ptlf_graph_native_gemm(ctx, (&ly->ssm_ba_raw), x_norm);
            } else {
                struct ggml_tensor * beta_dn = ptlf_graph_native_gemm(ctx, (&ly->ssm_beta_raw), x_norm);
                struct ggml_tensor * alpha_dn = ptlf_graph_native_gemm(ctx, (&ly->ssm_alpha_raw), x_norm);
                struct ggml_tensor * ba_shape = ggml_new_tensor_2d(ctx, GGML_TYPE_PTLF16, (((int64_t)(2)) * ly->dn_n_v_heads), beta_dn->ne[1]);
                ba_dn = ggml_map_custom3(ctx, ba_shape, beta_dn, alpha_dn, ptlf_graph_dn_concat_ba_op, GGML_N_TASKS_MAX, NULL);
            }
            struct ggml_tensor * dn_ctx = ptlf_graph_deltanet(ctx, ly, qkv_in, z_dn, ba_dn, t_pos);
            attn_out = ptlf_graph_native_gemm(ctx, (&ly->ssm_out_raw), dn_ctx);
        } else {
            struct ggml_tensor * q = ptlf_graph_bias_add(ctx, ptlf_graph_native_gemm(ctx, (&ly->wq_raw), x_norm), ly->bq);
            struct ggml_tensor * q_gate = NULL;
            if (ly->has_q_gate) {
                struct ggml_tensor * q_shape = ggml_new_tensor_2d(ctx, GGML_TYPE_PTLF16, (((int64_t)(ly->n_head)) * ((int64_t)(ly->head_dim))), q->ne[1]);
                struct ggml_tensor * g_shape = ggml_new_tensor_2d(ctx, GGML_TYPE_PTLF16, (((int64_t)(ly->n_head)) * ((int64_t)(ly->head_dim))), q->ne[1]);
                q_gate = ggml_map_custom2(ctx, g_shape, q, ptlf_graph_qgate_extract_g_op, GGML_N_TASKS_MAX, ly);
                q = ggml_map_custom2(ctx, q_shape, q, ptlf_graph_qgate_extract_q_op, GGML_N_TASKS_MAX, ly);
            }
            if (ly->attn_q_norm) {
                ly->q_norm_args.n_cols = ((size_t)(ly->head_dim));
                ly->q_norm_args.eps = pm->eps_p16;
                ly->q_norm_args.gamma = ly->attn_q_norm;
                q = ptlf_graph_rmsnorm_head_p16(ctx, q, (&ly->q_norm_args));
            }
            q = ptlf_graph_rope_pos(ctx, q, t_pos, (&ly->layer_rope_args));
            struct ggml_tensor * attn_ctx = NULL;
            if (((ly->kv_src_layer >= 0) && (ly->kv_src_layer < l))) {
                attn_ctx = ptlf_graph_native_radix_attn_shared(ctx, ly, q, kv_syncs[ly->kv_src_layer]);
            } else {
                struct ggml_tensor * k = ptlf_graph_bias_add(ctx, ptlf_graph_native_gemm(ctx, (&ly->wk_raw), x_norm), ly->bk);
                struct ggml_tensor * v = ptlf_graph_bias_add(ctx, ptlf_graph_native_gemm(ctx, (&ly->wv_raw), x_norm), ly->bv);
                if (ly->attn_k_norm) {
                    ly->k_norm_args.n_cols = ((size_t)(ly->head_dim));
                    ly->k_norm_args.eps = pm->eps_p16;
                    ly->k_norm_args.gamma = ly->attn_k_norm;
                    k = ptlf_graph_rmsnorm_head_p16(ctx, k, (&ly->k_norm_args));
                }
                if (ly->use_v_norm) {
                    ly->v_norm_args.n_cols = ((size_t)(ly->head_dim));
                    ly->v_norm_args.eps = pm->eps_p16;
                    ly->v_norm_args.gamma = NULL;
                    v = ptlf_graph_rmsnorm_head_p16(ctx, v, (&ly->v_norm_args));
                }
                k = ptlf_graph_rope_pos(ctx, k, t_pos, (&ly->layer_rope_args));
                attn_ctx = ptlf_graph_native_radix_attn_with_sync(ctx, ly, q, k, v, t_tokens, (&kv_syncs[l]));
            }
            if (q_gate) {
                attn_ctx = ptlf_graph_mul_sigmoid(ctx, attn_ctx, q_gate);
            }
            attn_out = ptlf_graph_bias_add(ctx, ptlf_graph_native_gemm(ctx, (&ly->wo_raw), attn_ctx), ly->bo);
        }
        if (ly->attn_post_norm) {
            ly->attn_post_norm_args.n_cols = ((size_t)(pm->n_embd));
            ly->attn_post_norm_args.eps = pm->eps_p16;
            ly->attn_post_norm_args.gamma = ly->attn_post_norm;
            attn_out = ptlf_graph_rmsnorm_p16(ctx, attn_out, (&ly->attn_post_norm_args));
        }
        if (pm->residual_scale_p16 != 0) {
            attn_out = ptlf_graph_scale_p16(ctx, attn_out, pm->residual_scale_p16);
        }
        x = ptlf_graph_add(ctx, x, attn_out);
        if (laurel_out) {
            x = ptlf_graph_add_scale_inv_sqrt2(ctx, x, laurel_out);
        }
        ly->ffn_norm_args.n_cols = ((size_t)(pm->n_embd));
        ly->ffn_norm_args.eps = pm->eps_p16;
        ly->ffn_norm_args.gamma = ly->ffn_norm;
        struct ggml_tensor * xf_norm = ptlf_graph_rmsnorm_p16(ctx, x, (&ly->ffn_norm_args));
        struct ggml_tensor * ff_out = NULL;
        if ((ly->n_expert > 0)) {
            ly->moe_route_args.n_expert_used = ly->n_expert_used;
            ly->moe_route_args.norm_weights = ly->moe_norm_weights;
            ly->moe_route_args.use_sigmoid = ly->moe_use_sigmoid;
            struct ggml_tensor * xf_moe = xf_norm;
            if (ly->ffn_pre_norm_2) {
                ly->ffn_pre_norm_2_args.n_cols = ((size_t)(pm->n_embd));
                ly->ffn_pre_norm_2_args.eps = pm->eps_p16;
                ly->ffn_pre_norm_2_args.gamma = ly->ffn_pre_norm_2;
                xf_moe = ptlf_graph_rmsnorm_p16(ctx, x, (&ly->ffn_pre_norm_2_args));
            }
            struct ggml_tensor * r_in = xf_moe;
            if (ly->moe_pre_attn_router) {
                r_in = x_in;
            } else if (ly->ffn_gate_inp_s) {
                ly->moe_router_norm_args.n_cols = ((size_t)(pm->n_embd));
                ly->moe_router_norm_args.eps = pm->eps_p16;
                ly->moe_router_norm_args.gamma = NULL;
                r_in = ptlf_graph_rmsnorm_p16(ctx, x, (&ly->moe_router_norm_args));
                r_in = ptlf_graph_scale_p16(ctx, r_in, p16_rsqrt(p16_of_pos_int(((int32_t)(pm->n_embd)))));
                r_in = ptlf_graph_mul_row_p16(ctx, r_in, ly->ffn_gate_inp_s);
            }
            struct ggml_tensor * r_logits = ptlf_graph_bias_add(ctx, ptlf_graph_native_gemm(ctx, (&ly->ffn_gate_inp_raw), r_in), ly->ffn_gate_inp_b);
            struct ggml_tensor * r_weights = NULL;
            struct ggml_tensor * r_ids = ptlf_graph_moe_route_p16(ctx, r_logits, (&ly->moe_route_args), (&r_weights));
            struct ggml_tensor * gate = ptlf_graph_moe_bias_add(ctx, ptlf_graph_moe_mmid_native(ctx, (&ly->w_gate_exps_raw), xf_moe, r_ids), r_ids, ly->w_gate_exps_b);
            struct ggml_tensor * up = ptlf_graph_moe_bias_add(ctx, ptlf_graph_moe_mmid_native(ctx, (&ly->w_up_exps_raw), xf_moe, r_ids), r_ids, ly->w_up_exps_b);
            struct ggml_tensor * ff_h = (ly->swiglu_limit ? ptlf_graph_swiglu_clamped(ctx, gate, up, ly) : (ly->use_reglu ? ptlf_graph_reglu(ctx, gate, up) : (ly->use_geglu ? ptlf_graph_geglu(ctx, gate, up) : ptlf_graph_swiglu(ctx, gate, up))));
            struct ggml_tensor * down = ptlf_graph_moe_bias_add(ctx, ptlf_graph_moe_mmid_native(ctx, (&ly->w_down_exps_raw), ff_h, r_ids), r_ids, ly->w_down_exps_b);
            ff_out = ptlf_graph_moe_combine_p16(ctx, down, r_weights);
            if (ly->ffn_post_norm_2) {
                ly->ffn_post_norm_2_args.n_cols = ((size_t)(pm->n_embd));
                ly->ffn_post_norm_2_args.eps = pm->eps_p16;
                ly->ffn_post_norm_2_args.gamma = ly->ffn_post_norm_2;
                ff_out = ptlf_graph_rmsnorm_p16(ctx, ff_out, (&ly->ffn_post_norm_2_args));
            }
            if (ly->w_gate_raw.data) {
                struct ggml_tensor * dg = ptlf_graph_native_gemm(ctx, (&ly->w_gate_raw), xf_norm);
                struct ggml_tensor * du = ptlf_graph_native_gemm(ctx, (&ly->w_up_raw), xf_norm);
                struct ggml_tensor * dh = (ly->use_geglu ? ptlf_graph_geglu(ctx, dg, du) : ptlf_graph_swiglu(ctx, dg, du));
                struct ggml_tensor * dm = ptlf_graph_native_gemm(ctx, (&ly->w_down_raw), dh);
                if (ly->ffn_post_norm_1) {
                    ly->ffn_post_norm_1_args.n_cols = ((size_t)(pm->n_embd));
                    ly->ffn_post_norm_1_args.eps = pm->eps_p16;
                    ly->ffn_post_norm_1_args.gamma = ly->ffn_post_norm_1;
                    dm = ptlf_graph_rmsnorm_p16(ctx, dm, (&ly->ffn_post_norm_1_args));
                }
                ff_out = ptlf_graph_add(ctx, ff_out, dm);
            } else {
                if (ly->w_gate_shexp_raw.data) {
                    struct ggml_tensor * sg = ptlf_graph_native_gemm(ctx, (&ly->w_gate_shexp_raw), xf_norm);
                    struct ggml_tensor * su = ptlf_graph_native_gemm(ctx, (&ly->w_up_shexp_raw), xf_norm);
                    struct ggml_tensor * sh = (ly->use_geglu ? ptlf_graph_geglu(ctx, sg, su) : ptlf_graph_swiglu(ctx, sg, su));
                    ff_out = ptlf_graph_add(ctx, ff_out, ptlf_graph_native_gemm(ctx, (&ly->w_down_shexp_raw), sh));
                }
            }
        } else {
            struct ggml_tensor * gate = ptlf_graph_native_gemm(ctx, (&ly->w_gate_raw), xf_norm);
            struct ggml_tensor * up = ptlf_graph_native_gemm(ctx, (&ly->w_up_raw), xf_norm);
            struct ggml_tensor * ff_h = (ly->use_reglu ? ptlf_graph_reglu(ctx, gate, up) : (ly->use_geglu ? ptlf_graph_geglu(ctx, gate, up) : ptlf_graph_swiglu(ctx, gate, up)));
            ff_out = ptlf_graph_native_gemm(ctx, (&ly->w_down_raw), ff_h);
        }
        if (ly->ffn_post_norm) {
            ly->ffn_post_norm_args.n_cols = ((size_t)(pm->n_embd));
            ly->ffn_post_norm_args.eps = pm->eps_p16;
            ly->ffn_post_norm_args.gamma = ly->ffn_post_norm;
            ff_out = ptlf_graph_rmsnorm_p16(ctx, ff_out, (&ly->ffn_post_norm_args));
        }
        if (pm->residual_scale_p16 != 0) {
            ff_out = ptlf_graph_scale_p16(ctx, ff_out, pm->residual_scale_p16);
        }
        x = ptlf_graph_add(ctx, x, ff_out);
        if (has_altup) {
            struct ggml_tensor * corrected = ptlf_graph_altup_correct(ctx, pm, ly, preds, x);
            if ((has_ple && (ly->per_layer_inp_gate_raw.data && ly->per_layer_proj_raw.data))) {
                struct ggml_tensor * fp = ggml_view_2d(ctx, corrected, pm->n_embd, n_tokens, corrected->nb[1], ((((size_t)(pm->i_altup_act)) * ((size_t)(n_tokens))) * corrected->nb[1]));
                fp = ptlf_graph_mul_row_p16(ctx, fp, ly->altup_correct_scale);
                fp = ptlf_graph_gelu_p16(ctx, ptlf_graph_gemm_or_native(ctx, (&ly->per_layer_inp_gate), (&ly->per_layer_inp_gate_raw), fp));
                struct ggml_tensor * ple_l = ggml_view_2d(ctx, inp_per_layer, pm->n_embd_per_layer, n_tokens, inp_per_layer->nb[1], ((((size_t)(l)) * ((size_t)(n_tokens))) * inp_per_layer->nb[1]));
                fp = ptlf_graph_mul(ctx, fp, ple_l);
                fp = ptlf_graph_gemm_or_native(ctx, (&ly->per_layer_proj), (&ly->per_layer_proj_raw), fp);
                if (ly->per_layer_post_norm) {
                    ly->per_layer_post_norm_args.n_cols = ((size_t)(pm->n_embd));
                    ly->per_layer_post_norm_args.eps = pm->eps_p16;
                    ly->per_layer_post_norm_args.gamma = ly->per_layer_post_norm;
                    fp = ptlf_graph_rmsnorm_p16(ctx, fp, (&ly->per_layer_post_norm_args));
                }
                corrected = ptlf_graph_altup_ple_add(ctx, pm, corrected, fp);
            }
            streams = corrected;
        } else {
            if ((has_ple && (ly->per_layer_inp_gate_raw.data && ly->per_layer_proj_raw.data))) {
                struct ggml_tensor * pe = ptlf_graph_gelu_p16(ctx, ptlf_graph_native_gemm(ctx, (&ly->per_layer_inp_gate_raw), x));
                struct ggml_tensor * ple_l = ggml_view_2d(ctx, inp_per_layer, pm->n_embd_per_layer, n_tokens, inp_per_layer->nb[1], ((((size_t)(l)) * ((size_t)(n_tokens))) * inp_per_layer->nb[1]));
                pe = ptlf_graph_mul(ctx, pe, ple_l);
                pe = ptlf_graph_native_gemm(ctx, (&ly->per_layer_proj_raw), pe);
                if (ly->per_layer_post_norm) {
                    ly->per_layer_post_norm_args.n_cols = ((size_t)(pm->n_embd));
                    ly->per_layer_post_norm_args.eps = pm->eps_p16;
                    ly->per_layer_post_norm_args.gamma = ly->per_layer_post_norm;
                    pe = ptlf_graph_rmsnorm_p16(ctx, pe, (&ly->per_layer_post_norm_args));
                }
                x = ptlf_graph_add(ctx, x, pe);
            }
            if (ly->out_scale) {
                x = ptlf_graph_scale_p16(ctx, x, ly->out_scale[0]);
            }
        }
    }
    free(kv_syncs);
    if (has_altup) {
        x = ptlf_graph_altup_unembed(ctx, pm, streams, ((int32_t)(n_tokens)));
    }
    struct ggml_tensor * x_out = x;
    if ((t_out_ids != NULL)) {
        x_out = ptlf_graph_gather_rows(ctx, x, t_out_ids);
    } else {
        if ((n_outputs < n_tokens)) {
            x_out = ggml_view_2d(ctx, x, x->ne[0], n_outputs, x->nb[1], (((size_t)((n_tokens - n_outputs))) * x->nb[1]));
        }
    }
    pm->out_norm_args.n_cols = ((size_t)(pm->n_embd));
    pm->out_norm_args.eps = pm->eps_p16;
    pm->out_norm_args.gamma = pm->output_norm;
    struct ggml_tensor * x_out_norm = ptlf_graph_rmsnorm_p16(ctx, x_out, (&pm->out_norm_args));
    struct ggml_tensor * logits_p16 = ptlf_graph_native_gemm(ctx, (&pm->output_w_raw), x_out_norm);
    if ((pm->logit_scale_p16 != 0)) {
        logits_p16 = ptlf_graph_scale_p16(ctx, logits_p16, pm->logit_scale_p16);
    }
    if ((pm->final_softcap_p16 != 0)) {
        logits_p16 = ptlf_graph_softcap(ctx, logits_p16, (&pm->final_softcap_p16));
    }
    return ptlf_graph_decode_f32(ctx, logits_p16);
}
#endif /* PTLF_GRAPH_H */
