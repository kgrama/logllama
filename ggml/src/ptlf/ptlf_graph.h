// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF.
// ggml_cgraph builder and multi-threaded PTLF inference runtime backed by ptlf_extracted.h + ptlf_lemmas.h.
#pragma once
#include "ggml.h"
#include "ptlf_lemmas.h"
#include "ptlf_simd.h"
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
        vk_softmax((((uint16_t *)(dst->data)) + (r * ne0)), (((const uint16_t *)(a->data)) + (r * ne0)), ((size_t)(ne0)));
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
// Rotated m7 / mB structures (aligned to ptlf_graph_ffn.v, ptlf_graph_attn.v, ptlf_radix_kv.v)
typedef struct {
    int8_t qs[32];
    uint16_t scale;
    int16_t qsum;
} ptlf_wblk_i8_t;
typedef struct {
    uint8_t qs[16];
    uint16_t scale;
    int16_t qsum;
} ptlf_wblk_u4_t;
typedef struct {
    size_t n_blocks;
    ptlf_m32_block_t * blocks;
    ptlf_wblk_i8_t * wblks;
    uint16_t corr_rot[32];
    size_t corr_len;
} ptlf_m7_vec_t;
typedef struct {
    int bpw;
    int left_rot;
    uint16_t s_T;
    size_t n_rows;
    size_t n_cols;
    size_t n_blocks_per_row;
    size_t nb_pow2;
    uint16_t * row_scales;
    ptlf_m32_block_t * blocks;
    ptlf_m32_block4_t * blocks4;
    int8_t * qs_i8;
    uint16_t * scales;
    int16_t * qsums;
    ptlf_wblk_i8_t * wblks;
    ptlf_wblk_u4_t * wblks4;
    uint16_t * corr_modes;
    int8_t * corr_i8;
    uint16_t * corr_scales;
    int16_t * corr_qsums;
    int corr_k;
    uint16_t * corr_rots;
    uint16_t * sum_rots;
    int8_t * amx_b;
} ptlf_quant_tensor_t;
static inline void ptlf_m7_vec_free(ptlf_m7_vec_t * v) {
    if (v) {
        free(v->blocks);
        v->blocks = NULL;
        free(v->wblks);
        v->wblks = NULL;
        v->n_blocks = 0;
    }
}
static inline void ptlf_quant_tensor_free(ptlf_quant_tensor_t * t) {
    if (t) {
        free(t->row_scales);
        t->row_scales = NULL;
        free(t->blocks);
        t->blocks = NULL;
        free(t->blocks4);
        t->blocks4 = NULL;
        free(t->qs_i8);
        t->qs_i8 = NULL;
        free(t->scales);
        t->scales = NULL;
        free(t->qsums);
        t->qsums = NULL;
        free(t->wblks);
        t->wblks = NULL;
        free(t->wblks4);
        t->wblks4 = NULL;
        free(t->corr_modes);
        t->corr_modes = NULL;
        free(t->corr_i8);
        t->corr_i8 = NULL;
        free(t->corr_scales);
        t->corr_scales = NULL;
        free(t->corr_qsums);
        t->corr_qsums = NULL;
        free(t->corr_rots);
        t->corr_rots = NULL;
        free(t->sum_rots);
        t->sum_rots = NULL;
        free(t->amx_b);
        t->amx_b = NULL;
    }
}
static inline size_t ptlf_nb_pow2(size_t nb, int * out_k) {
    size_t m = 1;
    int k = 0;
    while ((m < nb)) {
        m <<= 1;
        (++k);
    }
    if (out_k) {
        (*out_k) = k;
    }
    return m;
}
static inline void ptlf_m7_pack_hmodes(uint8_t * hx_u8, uint16_t * hx_scales, const uint16_t * rot_all, size_t nb, size_t nb_pow2, int k_pow2) {
    ptlf_m7_pack_hmodes_simd(hx_u8, hx_scales, rot_all, nb, nb_pow2, k_pow2);
}
static inline void ptlf_m7_pack_vec_soa(ptlf_m32_block_t * blocks, uint8_t * x_u8, uint16_t * x_scales, uint8_t * hx_u8, uint16_t * hx_scales, const uint16_t * v, size_t n, int do_rot) {
    const size_t nb = ((n + 31) / 32);
    int k_pow2 = 0;
    const size_t nb_pow2 = ptlf_nb_pow2(nb, (&k_pow2));
    const int need_rot_all = (hx_u8 && (hx_scales && (nb > 0)));
    uint16_t rot_stk[8192];
    uint16_t * rot_heap = ((need_rot_all && (nb > 256)) ? ((uint16_t *)(malloc(((nb * 32) * sizeof(uint16_t))))) : NULL);
    uint16_t * rot_all = (need_rot_all ? ((nb > 256) ? rot_heap : rot_stk) : NULL);
    for (size_t b = 0; (b < nb); (++b)) {
        size_t off = (b * 32);
        size_t len = (((n - off) < 32) ? (n - off) : 32);
        uint16_t rot[32];
        if (do_rot) {
            ptlf_pad_rot32_simd(rot, (v + off), len);
        } else {
            memcpy(rot, (v + off), (len * sizeof(uint16_t)));
            if ((len < 32)) {
                memset((rot + len), 0, ((32 - len) * sizeof(uint16_t)));
            }
        }
        if (rot_all) {
            memcpy((rot_all + (b * 32)), rot, (32 * sizeof(uint16_t)));
        }
        uint16_t sc = ptlf_p16_max_r_vec_simd(rot, 32);
        blocks[b].len = 32;
        blocks[b].scale = sc;
        if (x_scales) {
            x_scales[b] = sc;
        }
        uint8_t * xu = (x_u8 ? (x_u8 + (b * 32)) : NULL);
        ptlf_m7_quant_block32_u8(blocks[b].qs, xu, sc, rot);
    }
    if (rot_all) {
        ptlf_m7_pack_hmodes(hx_u8, hx_scales, rot_all, nb, nb_pow2, k_pow2);
        free(rot_heap);
    }
}
static inline void ptlf_m7_pack_vec_core(ptlf_m32_block_t * blocks, uint16_t * corr_rot, uint16_t * sum_rot, const uint16_t * v, size_t n, int do_rot) {
    ((void)(corr_rot));
    ((void)(sum_rot));
    ptlf_m7_pack_vec_soa(blocks, NULL, NULL, NULL, NULL, v, n, do_rot);
}
static inline void ptlf_m7_pack_vec_into(ptlf_m32_block_t * blocks, uint16_t * corr_rot, uint16_t * sum_rot, const uint16_t * v, size_t n) {
    ptlf_m7_pack_vec_core(blocks, corr_rot, sum_rot, v, n, 1);
}
static inline void ptlf_m7_pack_vec(ptlf_m7_vec_t * out, const uint16_t * v, size_t n) {
    size_t nb = ((n + 31) / 32);
    out->n_blocks = nb;
    out->corr_len = ((n < 32) ? n : 32);
    out->blocks = NULL;
    out->wblks = ((ptlf_wblk_i8_t *)(calloc((nb ? nb : 1), sizeof(ptlf_wblk_i8_t))));
    for (size_t b = 0; (b < nb); (++b)) {
        const size_t off = (b * 32);
        const size_t len = (((n - off) < 32) ? (n - off) : 32);
        ptlf_rot32_to_i8_qsum_simd(out->wblks[b].qs, NULL, (&out->wblks[b].scale), (&out->wblks[b].qsum), (v + off), len);
    }
}
static inline uint16_t ptlf_m7_dot_blocks(const ptlf_m32_block_t * xb, const uint16_t * xc, const ptlf_m32_block_t * yb, const uint16_t * yc, size_t nb) {
    ((void)(xc));
    ((void)(yc));
    uint16_t acc_buf[256] = {0};
    uint16_t * acc_ptr = ((nb <= 256) ? acc_buf : ((uint16_t *)(malloc((nb * sizeof(uint16_t))))));
    for (size_t b = 0; (b < nb); (++b)) {
        uint16_t rel_buf[32];
        size_t n = xb[b].len;
        ptlf_m32_mixed_rel_prod_vec(rel_buf, 7, 7, xb[b].qs, yb[b].qs, n);
        uint16_t rel = ((n == 32) ? p16_mul(had_trib_corr_c(5), ptlf_p16_sum32_vec(rel_buf)) : 0);
        if ((n != 32)) {
            size_t off = 0;
            for (int k = 5; (k >= 0); (--k)) {
                if (((n >> k) & 1)) {
                    size_t len = (((size_t)(1)) << k);
                    uint16_t s = ptlf_p16_sum_n_vec((rel_buf + off), len);
                    rel = p16_add(rel, p16_mul(had_trib_corr_c(k), s));
                    off += len;
                }
            }
        }
        acc_ptr[b] = p16_mul(p16_mul(xb[b].scale, yb[b].scale), rel);
    }
    uint16_t acc = ptlf_p16_sum_n_vec(acc_ptr, nb);
    if ((acc_ptr != acc_buf)) {
        free(acc_ptr);
    }
    return acc;
}
static inline uint16_t ptlf_m7_dot_vec(const ptlf_m7_vec_t * x, const ptlf_m7_vec_t * y) {
    size_t nb = ((x->n_blocks < y->n_blocks) ? x->n_blocks : y->n_blocks);
    return ptlf_m7_dot_blocks(x->blocks, x->corr_rot, y->blocks, y->corr_rot, nb);
}
static inline uint16_t ptlf_m7_rms_scale_vec(uint16_t eps, const ptlf_m7_vec_t * x) {
    size_t n = 0;
    for (size_t b = 0; (b < x->n_blocks); (++b)) {
        n += x->blocks[b].len;
    }
    if ((n == 0)) {
        return PTLF_ONE16;
    }
    return p16_rsqrt(p16_add(p16_div(ptlf_m7_dot_vec(x, x), p16_of_pos_int(((int32_t)(n)))), eps));
}
static inline void ptlf_scaled_mulmat_vec(uint16_t * dst, uint16_t s_rms, const ptlf_quant_tensor_t * W, const ptlf_m7_vec_t * x) {
    for (size_t r = 0; (r < W->n_rows); (++r)) {
        uint16_t bd_sum = 0;
        const uint16_t * wc = (W->corr_rots + (r * 32));
        size_t nb = ((W->n_blocks_per_row < x->n_blocks) ? W->n_blocks_per_row : x->n_blocks);
        if ((W->bpw <= 3)) {
            const ptlf_m32_block4_t * w_blks = (W->blocks4 + (r * W->n_blocks_per_row));
            for (size_t b = 0; (b < nb); (++b)) {
                uint16_t d = m32_mixed_block4_dot_corr(W->bpw, 7, (&w_blks[b]), (&x->blocks[b]), wc, x->corr_rot);
                bd_sum = p16_add(bd_sum, d);
            }
        } else {
            const ptlf_m32_block_t * w_blks = (W->blocks + (r * W->n_blocks_per_row));
            for (size_t b = 0; (b < nb); (++b)) {
                uint16_t d = m32_mixed_block_dot_corr(W->bpw, 7, (&w_blks[b]), (&x->blocks[b]), wc, x->corr_rot);
                bd_sum = p16_add(bd_sum, d);
            }
        }
        uint16_t s_row_total = p16_mul(W->s_T, W->row_scales[r]);
        dst[r] = p16_mul(s_rms, p16_mul(s_row_total, bd_sum));
    }
}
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
    ptlf_radix_m7_node_t * root;
    ptlf_radix_m7_node_t * * seq;
    size_t seq_len;
    size_t seq_cap;
    size_t * batch_start;
    size_t * batch_pos;
    size_t batch_cap;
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
    ptlf_rmsnorm_args_t attn_norm_args;
    ptlf_rmsnorm_args_t ffn_norm_args;
    ptlf_rmsnorm_args_t attn_post_norm_args;
    ptlf_rmsnorm_args_t ffn_post_norm_args;
    ptlf_rmsnorm_args_t q_norm_args;
    ptlf_rmsnorm_args_t k_norm_args;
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
    ptlf_native_tensor_t laurel_l_raw;
    ptlf_native_tensor_t laurel_r_raw;
    const uint16_t * laurel_post_norm;
    ptlf_rmsnorm_args_t laurel_post_norm_args;
    ptlf_native_tensor_t per_layer_inp_gate_raw;
    ptlf_native_tensor_t per_layer_proj_raw;
    const uint16_t * per_layer_post_norm;
    ptlf_rmsnorm_args_t per_layer_post_norm_args;
    ptlf_native_tensor_t altup_correct_coef_raw;
    const uint16_t * altup_correct_scale;
    ptlf_native_tensor_t altup_predict_coef_raw;
    ptlf_native_tensor_t altup_router_raw;
    const uint16_t * altup_router_norm;
    ptlf_rmsnorm_args_t altup_router_norm_args;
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
    uint16_t final_softcap_p16;
    const uint16_t * tok_embd;
    const uint16_t * output_norm;
    ptlf_quant_tensor_t output_w;
    ptlf_native_tensor_t output_w_raw;
    ptlf_packed_layer_t * layers;
    ptlf_rmsnorm_args_t out_norm_args;
    ptlf_rope_args_t rope_args;
    int n_embd_per_layer;
    const uint16_t * per_layer_tok_embd;
    ptlf_native_tensor_t per_layer_model_proj_raw;
    const uint16_t * per_layer_proj_norm;
    int n_altup;
    int i_altup_act;
    ptlf_moe_native_tensor_t altup_proj_raw;
    ptlf_moe_native_tensor_t altup_unembd_proj_raw;
} ptlf_packed_model_t;
// Packed m7 token buffer layout in GGML_TYPE_I8: nb blocks + nb*32 x_u8 + nb x_scales + nb_pow2*32 hx_u8 + nb_pow2 hx_scales
static inline size_t ptlf_m7_packed_stride(size_t n_cols) {
    size_t nb = ((n_cols + 31) / 32);
    size_t nb_pow2 = ptlf_nb_pow2(nb, NULL);
    size_t off_u8 = (((nb * sizeof(ptlf_m32_block_t)) + 31u) & (~((size_t)(31u))));
    size_t off_sc = (off_u8 + (nb * 32u));
    size_t off_hxu8 = (((off_sc + (nb * sizeof(uint16_t))) + 31u) & (~((size_t)(31u))));
    size_t off_hxsc = (off_hxu8 + (nb_pow2 * 32u));
    return (((off_hxsc + (nb_pow2 * sizeof(uint16_t))) + 31u) & (~((size_t)(31u))));
}
static inline uint8_t * ptlf_m7_tok_u8(uint8_t * base, size_t nb) {
    size_t off_u8 = (((nb * sizeof(ptlf_m32_block_t)) + 31u) & (~((size_t)(31u))));
    return (base + off_u8);
}
static inline uint16_t * ptlf_m7_tok_scales(uint8_t * base, size_t nb) {
    size_t off_u8 = (((nb * sizeof(ptlf_m32_block_t)) + 31u) & (~((size_t)(31u))));
    return ((uint16_t *)(((base + off_u8) + (nb * 32u))));
}
static inline uint8_t * ptlf_m7_tok_hxu8(uint8_t * base, size_t nb) {
    size_t off_u8 = (((nb * sizeof(ptlf_m32_block_t)) + 31u) & (~((size_t)(31u))));
    size_t off_sc = (off_u8 + (nb * 32u));
    size_t off_hxu8 = (((off_sc + (nb * sizeof(uint16_t))) + 31u) & (~((size_t)(31u))));
    return (base + off_hxu8);
}
static inline uint16_t * ptlf_m7_tok_hxscales(uint8_t * base, size_t nb, size_t nb_pow2) {
    return ((uint16_t *)((ptlf_m7_tok_hxu8(base, nb) + (nb_pow2 * 32u))));
}
// Graph Op 1: Token embedding lookup directly into rotated m7 + SoA u8 + Hadamard modes
static inline void ptlf_graph_embed_m7_op(struct ggml_tensor * dst, const struct ggml_tensor * shape, const struct ggml_tensor * t_tokens, int ith, int nth, void * userdata) {
    ((void)(shape));
    const ptlf_packed_model_t * pm = ((const ptlf_packed_model_t *)(userdata));
    const int32_t * toks = ((const int32_t *)(t_tokens->data));
    const int64_t n_tokens = t_tokens->ne[0];
    const size_t n_cols = ((size_t)(pm->n_embd));
    const size_t nb = ((n_cols + 31) / 32);
    const size_t nb_pow2 = ptlf_nb_pow2(nb, NULL);
    const size_t stride = ptlf_m7_packed_stride(n_cols);
    const int64_t t0 = ((n_tokens * ith) / nth);
    const int64_t t1 = ((n_tokens * (ith + 1)) / nth);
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
        const int need_hmodes = ((pm->bpw_user > 0) && (pm->bpw_user <= 3));
        ptlf_m7_pack_vec_soa(((ptlf_m32_block_t *)(base)), ptlf_m7_tok_u8(base, nb), ptlf_m7_tok_scales(base, nb), (need_hmodes ? ptlf_m7_tok_hxu8(base, nb) : NULL), (need_hmodes ? ptlf_m7_tok_hxscales(base, nb, nb_pow2) : NULL), src_row, n_cols, 1);
    }
    free(scaled);
}
static inline struct ggml_tensor * ptlf_graph_embed_m7(struct ggml_context * ctx, ptlf_packed_model_t * pm, struct ggml_tensor * t_tokens, int64_t n_tokens) {
    size_t stride = ptlf_m7_packed_stride(((size_t)(pm->n_embd)));
    struct ggml_tensor * shape = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, ((int64_t)(stride)), n_tokens);
    return ggml_map_custom2(ctx, shape, t_tokens, ptlf_graph_embed_m7_op, GGML_N_TASKS_MAX, pm);
}
// Graph Op 2: RMS scale directly on rotated m7 via Parseval dot
static inline void ptlf_graph_rms_scale_m7_op(struct ggml_tensor * dst, const struct ggml_tensor * shape, const struct ggml_tensor * x_m7, int ith, int nth, void * userdata) {
    ((void)(shape));
    const ptlf_rmsnorm_args_t * args = ((const ptlf_rmsnorm_args_t *)(userdata));
    const int64_t n_tokens = x_m7->ne[1];
    const size_t n_cols = args->n_cols;
    const size_t nb = ((n_cols + 31) / 32);
    const size_t stride = ptlf_m7_packed_stride(n_cols);
    const uint16_t n_p16 = p16_of_pos_int(((int32_t)(n_cols)));
    const int64_t t0 = ((n_tokens * ith) / nth);
    const int64_t t1 = ((n_tokens * (ith + 1)) / nth);
    for (int64_t t = t0; (t < t1); (++t)) {
        const uint8_t * base = (((const uint8_t *)(x_m7->data)) + (((size_t)(t)) * stride));
        const ptlf_m32_block_t * blks = ((const ptlf_m32_block_t *)(base));
        const uint16_t * corr = ((const uint16_t *)((base + (nb * sizeof(ptlf_m32_block_t)))));
        uint16_t norm2 = ptlf_m7_dot_blocks(blks, corr, blks, corr, nb);
        ((uint16_t *)(dst->data))[t] = p16_rsqrt(p16_add(p16_div(norm2, n_p16), args->eps));
    }
}
static inline struct ggml_tensor * ptlf_graph_rms_scale_m7(struct ggml_context * ctx, struct ggml_tensor * x_m7, ptlf_rmsnorm_args_t * args) {
    struct ggml_tensor * shape = ggml_new_tensor_2d(ctx, GGML_TYPE_PTLF16, 1, x_m7->ne[1]);
    return ggml_map_custom2(ctx, shape, x_m7, ptlf_graph_rms_scale_m7_op, GGML_N_TASKS_MAX, args);
}
// Graph Op 3: Pack 2D PTLF16 activations into rotated m7 + sum_rot
static inline void ptlf_graph_pack_m7_op(struct ggml_tensor * dst, const struct ggml_tensor * shape, const struct ggml_tensor * x, int ith, int nth, void * userdata) {
    ((void)(shape));
    const int flags = ((int)(((intptr_t)(userdata))));
    const int do_rot = (flags & 1);
    const int need_hmodes = ((flags & 2) == 0);
    const int64_t n_cols = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const size_t nb = (((size_t)((n_cols + 31))) / 32);
    const size_t nb_pow2 = ptlf_nb_pow2(nb, NULL);
    const size_t stride = ptlf_m7_packed_stride(((size_t)(n_cols)));
    const int64_t t0 = ((n_tokens * ith) / nth);
    const int64_t t1 = ((n_tokens * (ith + 1)) / nth);
    for (int64_t t = t0; (t < t1); (++t)) {
        uint8_t * base = (((uint8_t *)(dst->data)) + (((size_t)(t)) * stride));
        ptlf_m7_pack_vec_soa(((ptlf_m32_block_t *)(base)), ptlf_m7_tok_u8(base, nb), ptlf_m7_tok_scales(base, nb), (need_hmodes ? ptlf_m7_tok_hxu8(base, nb) : NULL), (need_hmodes ? ptlf_m7_tok_hxscales(base, nb, nb_pow2) : NULL), (((const uint16_t *)(x->data)) + (((size_t)(t)) * n_cols)), ((size_t)(n_cols)), do_rot);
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
static inline void ptlf_unpack_u4_block_i8(int8_t * dst32, int B, const uint8_t * qs16) {
    ptlf_unpack_u4_block_i8_simd(dst32, B, qs16);
}
static inline void ptlf_acc_add_corr_row(ptlf_acc_t * acc, const ptlf_quant_tensor_t * W, size_t rr, const uint8_t * hxu8, const uint16_t * hxsc, const int32_t * mant) {
    if ((!W->corr_i8)) {
        return;
    }
    const int ck = ((W->corr_k > 0) ? W->corr_k : 1);
    for (int cj = 0; (cj < ck); (++cj)) {
        const size_t slot = ((rr * ((size_t)(ck))) + ((size_t)(cj)));
        const uint16_t cs_w = W->corr_scales[slot];
        if ((cs_w == 0)) {
            continue;
        }
        const size_t cm = ((size_t)(W->corr_modes[slot]));
        int32_t dot = ptlf_dot32_u8_i8_vec((hxu8 + (cm * 32)), (W->corr_i8 + (slot * 32)), W->corr_qsums[slot]);
        if ((dot != 0)) {
            uint16_t rs = p16_code_r(p16_mul(cs_w, hxsc[cm]));
            if ((rs != 0)) {
                int32_t cq = (((int32_t)((rs >> 8))) - (PTLF_BIAS16 / PTLF_RUNGS16));
                int32_t cs = ((dot * mant[(rs & 255)]) >> 13);
                ptlf_acc_merge(acc, cs, cq);
            }
        }
    }
}
// Exact Z[T] rung-bucketed accumulator with 128-bit active bitmask (zero 512B memset)
typedef struct {
    int32_t b[128];
    uint32_t used[4];
    int32_t q_min;
    int32_t q_max;
} ptlf_bucket_acc_t;
static inline void ptlf_bucket_init(ptlf_bucket_acc_t * ba) {
    ba->used[0] = 0u;
    ba->used[1] = 0u;
    ba->used[2] = 0u;
    ba->used[3] = 0u;
    ba->q_min = 128;
    ba->q_max = -1;
}
static inline void ptlf_bucket_add_term(ptlf_bucket_acc_t * ba, int32_t qi, int32_t term) {
    const uint32_t w = (((uint32_t)(qi)) >> 5);
    const uint32_t bit = (1u << (qi & 31));
    if ((ba->used[w] & bit)) {
        ba->b[qi] += term;
    } else {
        ba->used[w] = (ba->used[w] | bit);
        ba->b[qi] = term;
    }
    if ((qi > ba->q_max)) {
        ba->q_max = qi;
    }
    if ((qi < ba->q_min)) {
        ba->q_min = qi;
    }
}
static inline void ptlf_bucket_add(ptlf_bucket_acc_t * ba, int32_t dot, uint16_t ws, uint16_t xs, const int32_t * mant) {
    if (((dot == 0) || ((ws == 0) || (xs == 0)))) {
        return;
    }
    int32_t rs_raw = ((((int32_t)(ws)) + ((int32_t)(xs))) - PTLF_BIAS16);
    int32_t rs = ((rs_raw < 1) ? 1 : ((rs_raw > PTLF_CODE_MAX16) ? PTLF_CODE_MAX16 : rs_raw));
    int32_t qi = (rs >> 8);
    int32_t term = ((dot * mant[(rs & 255)]) >> 13);
    ptlf_bucket_add_term(ba, qi, term);
}
static inline void ptlf_bucket_add_x4(ptlf_bucket_acc_t * ba0, ptlf_bucket_acc_t * ba1, ptlf_bucket_acc_t * ba2, ptlf_bucket_acc_t * ba3, const int32_t * dot4, uint16_t ws0, uint16_t ws1, uint16_t ws2, uint16_t ws3, uint16_t xs, const int32_t * mant) {
    if ((xs == 0)) {
        return;
    }
    int32_t qi4[4];
    int32_t term4[4];
    ptlf_bucket_terms_x4(qi4, term4, dot4, ws0, ws1, ws2, ws3, xs, mant);
    if (((dot4[0] != 0) && (ws0 != 0))) {
        ptlf_bucket_add_term(ba0, qi4[0], term4[0]);
    }
    if (((dot4[1] != 0) && (ws1 != 0))) {
        ptlf_bucket_add_term(ba1, qi4[1], term4[1]);
    }
    if (((dot4[2] != 0) && (ws2 != 0))) {
        ptlf_bucket_add_term(ba2, qi4[2], term4[2]);
    }
    if (((dot4[3] != 0) && (ws3 != 0))) {
        ptlf_bucket_add_term(ba3, qi4[3], term4[3]);
    }
}
static inline uint16_t ptlf_bucket_finish(const ptlf_bucket_acc_t * ba) {
    if ((ba->q_max < 0)) {
        return 0;
    }
    ptlf_acc_t acc = {0, 0};
    int32_t q_stop = (ba->q_max - 13);
    if ((q_stop < ba->q_min)) {
        q_stop = ba->q_min;
    }
    for (int32_t qi = ba->q_max; (qi >= ba->q_min); (--qi)) {
        if (((qi < q_stop) && (acc.sum != 0))) {
            break;
        }
        if ((!(ba->used[(((uint32_t)(qi)) >> 5)] & (1u << (qi & 31))))) {
            continue;
        }
        int32_t v = ba->b[qi];
        if ((v != 0)) {
            int32_t qv = (qi - (PTLF_BIAS16 / PTLF_RUNGS16));
            while (((v >= 16777216) || (v <= -16777216))) {
                v = ((v >> 11) * 1113);
                (++qv);
            }
            while (((v >= 1048576) || (v <= -1048576))) {
                v = (((v >> 4) * 1113) >> 7);
                (++qv);
            }
            ptlf_acc_merge((&acc), v, qv);
        }
    }
    return ptlf_acc_finish(acc);
}
static inline void ptlf_bucket_add_corr_row(ptlf_bucket_acc_t * ba, const ptlf_quant_tensor_t * W, size_t rr, const uint8_t * hxu8, const uint16_t * hxsc, const int32_t * mant) {
    if ((!W->corr_i8)) {
        return;
    }
    const int ck = ((W->corr_k > 0) ? W->corr_k : 1);
    for (int cj = 0; (cj < ck); (++cj)) {
        const size_t slot = ((rr * ((size_t)(ck))) + ((size_t)(cj)));
        const uint16_t cs_w = W->corr_scales[slot];
        if ((cs_w == 0)) {
            continue;
        }
        const size_t cm = ((size_t)(W->corr_modes[slot]));
        int32_t dot = ptlf_dot32_u8_i8_vec((hxu8 + (cm * 32)), (W->corr_i8 + (slot * 32)), W->corr_qsums[slot]);
        ptlf_bucket_add(ba, dot, cs_w, hxsc[cm], mant);
    }
}
static inline void ptlf_acc4_add_corr_row(ptlf_acc4_t * acc, int lane, const ptlf_quant_tensor_t * W, size_t rr, const uint8_t * hxu8, const uint16_t * hxsc) {
    if ((!W->corr_i8)) {
        return;
    }
    const int ck = ((W->corr_k > 0) ? W->corr_k : 1);
    ptlf_acc_t a = {acc->sum[lane], acc->q[lane]};
    for (int cj = 0; (cj < ck); (++cj)) {
        const size_t slot = ((rr * ((size_t)(ck))) + ((size_t)(cj)));
        const uint16_t cs_w = W->corr_scales[slot];
        if ((cs_w == 0)) {
            continue;
        }
        const size_t cm = ((size_t)(W->corr_modes[slot]));
        const uint16_t xs = hxsc[cm];
        if ((xs == 0)) {
            continue;
        }
        int32_t dot = ptlf_dot32_u8_i8_vec((hxu8 + (cm * 32)), (W->corr_i8 + (slot * 32)), W->corr_qsums[slot]);
        if ((dot == 0)) {
            continue;
        }
        int32_t rs_raw = ((((int32_t)(cs_w)) + ((int32_t)(xs))) - PTLF_BIAS16);
        int32_t rs = ((rs_raw < 1) ? 1 : ((rs_raw > PTLF_CODE_MAX16) ? PTLF_CODE_MAX16 : rs_raw));
        int32_t cq = ((rs >> 8) - (PTLF_BIAS16 / PTLF_RUNGS16));
        int32_t cs = ((dot * ptlf_mant_poly3_s32((rs & 255))) >> 13);
        ptlf_acc_merge((&a), cs, cq);
    }
    acc->sum[lane] = a.sum;
    acc->q[lane] = a.q;
}
// Graph Op 4: Multi-threaded 4x4 BLAS-tiled maddubs/dpbusd GEMM/GEMV (zero float)
static inline void ptlf_graph_gemm_core(struct ggml_tensor * dst, const ptlf_quant_tensor_t * W, const struct ggml_tensor * x_m7, const uint16_t * s_rms, int ith, int nth) {
    const int64_t n_rows = ((int64_t)(W->n_rows));
    const int64_t n_tokens = x_m7->ne[1];
    const size_t nb = W->n_blocks_per_row;
    const size_t nb_pow2 = (W->nb_pow2 ? W->nb_pow2 : ptlf_nb_pow2(nb, NULL));
    const int is_u4 = ((W->wblks == NULL) && ((W->qs_i8 == NULL) && ((W->wblks4 != NULL) || (W->blocks4 != NULL))));
    const size_t stride = ptlf_m7_packed_stride(W->n_cols);
    const uint16_t had5_scale = 16470;
#if defined(PTLF_HAVE_CUDA)
    if (((!is_u4) && ((W->qs_i8 != NULL) && ptlf_cuda_enabled()))) {
        if ((ith > 0)) {
            return;
        }
        const size_t nt_sz = ((size_t)(n_tokens));
        int8_t * x_i8_cu = ((int8_t *)(malloc(((nt_sz * nb) * 32))));
        uint16_t * x_sc_cu = ((uint16_t *)(malloc(((nt_sz * nb) * sizeof(uint16_t)))));
        if (((x_i8_cu != NULL) && (x_sc_cu != NULL))) {
            for (size_t tc = 0; (tc < nt_sz); (++tc)) {
                uint8_t * base_c = (((uint8_t *)(x_m7->data)) + (tc * stride));
                const uint8_t * xu8_c = ptlf_m7_tok_u8(base_c, nb);
                const uint16_t * xsc_c = ptlf_m7_tok_scales(base_c, nb);
                int8_t * dst_xi = (x_i8_cu + ((tc * nb) * 32));
                for (size_t ic = 0; (ic < (nb * 32)); (++ic)) {
                    dst_xi[ic] = ((int8_t)((xu8_c[ic] ^ 128u)));
                }
                memcpy((x_sc_cu + (tc * nb)), xsc_c, (nb * sizeof(uint16_t)));
            }
            int cu_ok = ptlf_cuda_m_gemm_run(((uint16_t *)(dst->data)), W->qs_i8, W->scales, W->row_scales, x_i8_cu, x_sc_cu, W->s_T, had5_scale, ((uint32_t)(n_rows)), ((uint32_t)(n_tokens)), ((uint32_t)(nb)));
            free(x_i8_cu);
            free(x_sc_cu);
            if (cu_ok) {
                if ((s_rms != NULL)) {
                    for (size_t tc = 0; (tc < nt_sz); (++tc)) {
                        uint16_t * drow_c = (((uint16_t *)(dst->data)) + (tc * ((size_t)(n_rows))));
                        const uint16_t sr_c = s_rms[tc];
                        for (size_t rc = 0; (rc < ((size_t)(n_rows))); (++rc)) {
                            drow_c[rc] = p16_mul(sr_c, drow_c[rc]);
                        }
                    }
                }
                return;
            }
        }
        free(x_i8_cu);
        free(x_sc_cu);
    }
#endif
    const int32_t * mant = p16_mant_table();
    const int64_t r0 = ((n_rows * ith) / nth);
    const int64_t r1 = ((n_rows * (ith + 1)) / nth);
    int64_t r = r0;
#if defined(__AMX_TILE__) && defined(__AMX_INT8__) && defined(__linux__)
    const int64_t r_amx_start = ((r0 + 15) & (~((int64_t)(15))));
    const int64_t r_amx_end = (r1 & (~((int64_t)(15))));
    const int64_t n_tok_amx = (n_tokens & (~((int64_t)(15))));
    if (((!is_u4) && (W->amx_b && ((n_tokens >= 16) && ((r_amx_end > r_amx_start) && ptlf_amx_enable_once()))))) {
        // Row prefix [r0, r_amx_start)
        for (int64_t rp = r0; (rp < r_amx_start); (++rp)) {
            const int8_t * wi8 = (W->qs_i8 + ((((size_t)(rp)) * nb) * 32));
            const uint16_t * wsc = (W->scales + (((size_t)(rp)) * nb));
            const int16_t * wqs = (W->qsums + (((size_t)(rp)) * nb));
            const uint16_t srt = p16_mul(W->s_T, W->row_scales[rp]);
            for (int64_t t = 0; (t < n_tokens); (++t)) {
                uint8_t * base = (((uint8_t *)(x_m7->data)) + (((size_t)(t)) * stride));
                const uint8_t * xu8 = ptlf_m7_tok_u8(base, nb);
                const uint16_t * xsc = ptlf_m7_tok_scales(base, nb);
                const uint8_t * hxu8 = ptlf_m7_tok_hxu8(base, nb);
                const uint16_t * hxsc = ptlf_m7_tok_hxscales(base, nb, nb_pow2);
                ptlf_acc_t acc = {0, 0};
                for (size_t b = 0; (b < nb); (++b)) {
                    int32_t dot = ptlf_dot32_u8_i8_vec((xu8 + (b * 32)), (wi8 + (b * 32)), wqs[b]);
                    if ((dot != 0)) {
                        uint16_t rs = p16_code_r(p16_mul(wsc[b], xsc[b]));
                        if ((rs != 0)) {
                            int32_t cq = (((int32_t)((rs >> 8))) - (PTLF_BIAS16 / PTLF_RUNGS16));
                            int32_t cs = ((dot * mant[(rs & 255)]) >> 13);
                            ptlf_acc_merge((&acc), cs, cq);
                        }
                    }
                }
                ptlf_acc_add_corr_row((&acc), W, ((size_t)(rp)), hxu8, hxsc, mant);
                uint16_t val = p16_mul(srt, p16_mul(had5_scale, ptlf_acc_finish(acc)));
                ((uint16_t *)(dst->data))[((((size_t)(t)) * n_rows) + ((size_t)(rp)))] = (s_rms ? p16_mul(s_rms[t], val) : val);
            }
        }
        // 16x16 AMX-INT8 _tile_dpbusd over [r_amx_start, r_amx_end) x [0, n_tok_amx)
        ptlf_amx_load_cfg_16x16_k32();
        for (int64_t ra = r_amx_start; (ra < r_amx_end); ra += 16) {
            const size_t panel = (((size_t)(ra)) / 16);
            const uint16_t * wsc[16];
            const int16_t * wqs[16];
            uint16_t srt[16];
            for (int ri = 0; (ri < 16); (++ri)) {
                size_t rr = ((size_t)((ra + ri)));
                wsc[ri] = (W->scales + (rr * nb));
                wqs[ri] = (W->qsums + (rr * nb));
                srt[ri] = p16_mul(W->s_T, W->row_scales[rr]);
            }
            for (int64_t ta = 0; (ta < n_tok_amx); ta += 16) {
                const uint16_t * xsc[16];
                const uint8_t * hxu8[16];
                const uint16_t * hxsc[16];
                ptlf_acc_t acc[16][16];
                for (int ti = 0; (ti < 16); (++ti)) {
                    uint8_t * base = (((uint8_t *)(x_m7->data)) + (((size_t)((ta + ti))) * stride));
                    xsc[ti] = ptlf_m7_tok_scales(base, nb);
                    hxu8[ti] = ptlf_m7_tok_hxu8(base, nb);
                    hxsc[ti] = ptlf_m7_tok_hxscales(base, nb, nb_pow2);
                    for (int ri = 0; (ri < 16); (++ri)) {
                        acc[ri][ti].sum = 0;
                        acc[ri][ti].q = 0;
                    }
                }
                uint8_t * x_t0_base = (((uint8_t *)(x_m7->data)) + (((size_t)(ta)) * stride));
                const uint8_t * x_u8_t0 = ptlf_m7_tok_u8(x_t0_base, nb);
#if defined(__AVX512F__) && defined(__AVX512DQ__)
                int32_t acc_sum[16][16];
                int32_t acc_q[16][16];
                memset(acc_sum, 0, sizeof(acc_sum));
                memset(acc_q, 0, sizeof(acc_q));
                for (size_t b = 0; (b < nb); (++b)) {
                    int32_t dots[256];
                    uint16_t wsc16[16];
                    int32_t wqs16_sh7[16];
                    uint16_t xsc16[16];
                    for (int i = 0; (i < 16); (++i)) {
                        wsc16[i] = wsc[i][b];
                        wqs16_sh7[i] = (((int32_t)(wqs[i][b])) << 7);
                        xsc16[i] = xsc[i][b];
                    }
                    ptlf_amx_dpbusd_16x16_k32(dots, (x_u8_t0 + (b * 32)), stride, (W->amx_b + (((panel * nb) + b) * 512)));
                    ptlf_amx_merge_16x16_k32(acc_sum, acc_q, dots, wsc16, wqs16_sh7, xsc16);
                }
                for (int ti = 0; (ti < 16); (++ti)) {
                    for (int ri = 0; (ri < 16); (++ri)) {
                        acc[ri][ti].sum = acc_sum[ti][ri];
                        acc[ri][ti].q = acc_q[ti][ri];
                    }
                }
#else
                for (size_t b = 0; (b < nb); (++b)) {
                    int32_t dots[256];
                    ptlf_amx_dpbusd_16x16_k32(dots, (x_u8_t0 + (b * 32)), stride, (W->amx_b + (((panel * nb) + b) * 512)));
                    for (int ti = 0; (ti < 16); (++ti)) {
                        const uint16_t xs = xsc[ti][b];
                        const int32_t * drow = (dots + (ti * 16));
                        for (int ri = 0; (ri < 16); (++ri)) {
                            int32_t dot = (drow[ri] - (((int32_t)(wqs[ri][b])) << 7));
                            if ((dot != 0)) {
                                uint16_t rs = p16_code_r(p16_mul(wsc[ri][b], xs));
                                if ((rs != 0)) {
                                    int32_t cq = (((int32_t)((rs >> 8))) - (PTLF_BIAS16 / PTLF_RUNGS16));
                                    int32_t cs = ((dot * mant[(rs & 255)]) >> 13);
                                    ptlf_acc_merge((&acc[ri][ti]), cs, cq);
                                }
                            }
                        }
                    }
                }
#endif
                if (W->corr_i8) {
                    for (int ri = 0; (ri < 16); (++ri)) {
                        const size_t rr = ((size_t)((ra + ri)));
                        for (int ti = 0; (ti < 16); (++ti)) {
                            ptlf_acc_add_corr_row((&acc[ri][ti]), W, rr, hxu8[ti], hxsc[ti], mant);
                        }
                    }
                }
                for (int ri = 0; (ri < 16); (++ri)) {
                    for (int ti = 0; (ti < 16); (++ti)) {
                        uint16_t val = p16_mul(srt[ri], p16_mul(had5_scale, ptlf_acc_finish(acc[ri][ti])));
                        ((uint16_t *)(dst->data))[((((size_t)((ta + ti))) * n_rows) + ((size_t)((ra + ri))))] = (s_rms ? p16_mul(s_rms[(ta + ti)], val) : val);
                    }
                }
            }
            // Token tail [n_tok_amx, n_tokens) for rows [ra, ra + 16)
            for (int64_t t = n_tok_amx; (t < n_tokens); (++t)) {
                uint8_t * base = (((uint8_t *)(x_m7->data)) + (((size_t)(t)) * stride));
                const uint8_t * xu8 = ptlf_m7_tok_u8(base, nb);
                const uint16_t * xsc = ptlf_m7_tok_scales(base, nb);
                const uint8_t * hxu8 = ptlf_m7_tok_hxu8(base, nb);
                const uint16_t * hxsc = ptlf_m7_tok_hxscales(base, nb, nb_pow2);
                for (int ri = 0; (ri < 16); (++ri)) {
                    const size_t rr = ((size_t)((ra + ri)));
                    const int8_t * wi8 = (W->qs_i8 + ((rr * nb) * 32));
                    ptlf_acc_t acc = {0, 0};
                    for (size_t b = 0; (b < nb); (++b)) {
                        int32_t dot = ptlf_dot32_u8_i8_vec((xu8 + (b * 32)), (wi8 + (b * 32)), wqs[ri][b]);
                        if ((dot != 0)) {
                            uint16_t rs = p16_code_r(p16_mul(wsc[ri][b], xsc[b]));
                            if ((rs != 0)) {
                                int32_t cq = (((int32_t)((rs >> 8))) - (PTLF_BIAS16 / PTLF_RUNGS16));
                                int32_t cs = ((dot * mant[(rs & 255)]) >> 13);
                                ptlf_acc_merge((&acc), cs, cq);
                            }
                        }
                    }
                    ptlf_acc_add_corr_row((&acc), W, rr, hxu8, hxsc, mant);
                    uint16_t val = p16_mul(srt[ri], p16_mul(had5_scale, ptlf_acc_finish(acc)));
                    ((uint16_t *)(dst->data))[((((size_t)(t)) * n_rows) + rr)] = (s_rms ? p16_mul(s_rms[t], val) : val);
                }
            }
        }
        _tile_release();
        r = r_amx_end;
    }
#endif
    if (((!is_u4) && ((W->wblks != NULL) && (!W->corr_i8)))) {
        for (; ((r + 8) <= r1); r += 8) {
            uint16_t s_row_eff8[8];
            const ptlf_wblk_i8_t * wb8[8];
            for (int ri = 0; (ri < 8); (++ri)) {
                const size_t rr = ((size_t)((r + ri)));
                wb8[ri] = (W->wblks + (rr * nb));
                s_row_eff8[ri] = p16_mul(p16_mul(W->s_T, W->row_scales[rr]), had5_scale);
            }
            int64_t t = 0;
            for (; ((t + 4) <= n_tokens); t += 4) {
                const uint8_t * xu8[4];
                const uint16_t * xsc[4];
                ptlf_acc8_t acc8[4];
                for (int ti = 0; (ti < 4); (++ti)) {
                    uint8_t * base = (((uint8_t *)(x_m7->data)) + (((size_t)((t + ti))) * stride));
                    xu8[ti] = ptlf_m7_tok_u8(base, nb);
                    xsc[ti] = ptlf_m7_tok_scales(base, nb);
                    ptlf_acc8_init((&acc8[ti]));
                }
                for (size_t b = 0; (b < nb); (++b)) {
                    for (int ti = 0; (ti < 4); (++ti)) {
                        const uint16_t xst = xsc[ti][b];
                        if ((xst == 0)) {
                            continue;
                        }
                        const uint8_t * xp = (xu8[ti] + (b * 32));
                        int32_t dot8[8];
                        ptlf_dot32_u8_i8_x4(dot8, xp, wb8[0][b].qs, wb8[1][b].qs, wb8[2][b].qs, wb8[3][b].qs, wb8[0][b].qsum, wb8[1][b].qsum, wb8[2][b].qsum, wb8[3][b].qsum);
                        ptlf_dot32_u8_i8_x4((dot8 + 4), xp, wb8[4][b].qs, wb8[5][b].qs, wb8[6][b].qs, wb8[7][b].qs, wb8[4][b].qsum, wb8[5][b].qsum, wb8[6][b].qsum, wb8[7][b].qsum);
                        ptlf_acc8_merge_dots((&acc8[ti]), dot8, wb8[0][b].scale, wb8[1][b].scale, wb8[2][b].scale, wb8[3][b].scale, wb8[4][b].scale, wb8[5][b].scale, wb8[6][b].scale, wb8[7][b].scale, xst);
                    }
                }
                for (int ti = 0; (ti < 4); (++ti)) {
                    uint16_t out8[8];
                    ptlf_acc8_finish(out8, (&acc8[ti]));
                    for (int ri = 0; (ri < 8); (++ri)) {
                        uint16_t val = p16_mul(s_row_eff8[ri], out8[ri]);
                        ((uint16_t *)(dst->data))[((((size_t)((t + ti))) * n_rows) + ((size_t)((r + ri))))] = (s_rms ? p16_mul(s_rms[(t + ti)], val) : val);
                    }
                }
            }
            for (; (t < n_tokens); (++t)) {
                uint8_t * base = (((uint8_t *)(x_m7->data)) + (((size_t)(t)) * stride));
                const uint8_t * xu8 = ptlf_m7_tok_u8(base, nb);
                const uint16_t * xsc = ptlf_m7_tok_scales(base, nb);
                ptlf_acc8_t acc8;
                ptlf_acc8_init((&acc8));
                for (size_t b = 0; (b < nb); (++b)) {
                    const uint16_t xs = xsc[b];
                    if ((xs == 0)) {
                        continue;
                    }
                    const uint8_t * xp = (xu8 + (b * 32));
                    int32_t dot8[8];
                    ptlf_dot32_u8_i8_x4(dot8, xp, wb8[0][b].qs, wb8[1][b].qs, wb8[2][b].qs, wb8[3][b].qs, wb8[0][b].qsum, wb8[1][b].qsum, wb8[2][b].qsum, wb8[3][b].qsum);
                    ptlf_dot32_u8_i8_x4((dot8 + 4), xp, wb8[4][b].qs, wb8[5][b].qs, wb8[6][b].qs, wb8[7][b].qs, wb8[4][b].qsum, wb8[5][b].qsum, wb8[6][b].qsum, wb8[7][b].qsum);
                    ptlf_acc8_merge_dots((&acc8), dot8, wb8[0][b].scale, wb8[1][b].scale, wb8[2][b].scale, wb8[3][b].scale, wb8[4][b].scale, wb8[5][b].scale, wb8[6][b].scale, wb8[7][b].scale, xs);
                }
                uint16_t out8[8];
                ptlf_acc8_finish(out8, (&acc8));
                for (int ri = 0; (ri < 8); (++ri)) {
                    uint16_t val = p16_mul(s_row_eff8[ri], out8[ri]);
                    ((uint16_t *)(dst->data))[((((size_t)(t)) * n_rows) + ((size_t)((r + ri))))] = (s_rms ? p16_mul(s_rms[t], val) : val);
                }
            }
        }
    }
    for (; ((r + 4) <= r1); r += 4) {
        const int8_t * wi8[4];
        const ptlf_m32_block4_t * wb4[4];
        const uint16_t * wsc[4];
        const int16_t * wqs[4];
        uint16_t s_row_eff[4];
        for (int ri = 0; (ri < 4); (++ri)) {
            size_t rr = ((size_t)((r + ri)));
            wi8[ri] = (W->qs_i8 ? (W->qs_i8 + ((rr * nb) * 32)) : NULL);
            wb4[ri] = (W->blocks4 ? (W->blocks4 + (rr * nb)) : NULL);
            wsc[ri] = (W->scales ? (W->scales + (rr * nb)) : NULL);
            wqs[ri] = (W->qsums ? (W->qsums + (rr * nb)) : NULL);
            s_row_eff[ri] = p16_mul(p16_mul(W->s_T, W->row_scales[rr]), had5_scale);
        }
        int64_t t = 0;
        for (; ((t + 4) <= n_tokens); t += 4) {
            const uint8_t * xu8[4];
            const uint16_t * xsc[4];
            const uint8_t * hxu8[4];
            const uint16_t * hxsc[4];
            ptlf_acc4_t acc[4];
            for (int ti = 0; (ti < 4); (++ti)) {
                uint8_t * base = (((uint8_t *)(x_m7->data)) + (((size_t)((t + ti))) * stride));
                xu8[ti] = ptlf_m7_tok_u8(base, nb);
                xsc[ti] = ptlf_m7_tok_scales(base, nb);
                hxu8[ti] = ptlf_m7_tok_hxu8(base, nb);
                hxsc[ti] = ptlf_m7_tok_hxscales(base, nb, nb_pow2);
                ptlf_acc4_init((&acc[ti]));
            }
            if (((!is_u4) && (W->wblks != NULL))) {
                const ptlf_wblk_i8_t * wba[4] = {(W->wblks + (((size_t)(r)) * nb)), (W->wblks + (((size_t)((r + 1))) * nb)), (W->wblks + (((size_t)((r + 2))) * nb)), (W->wblks + (((size_t)((r + 3))) * nb))};
                for (size_t b = 0; (b < nb); (++b)) {
                    const uint8_t * xp[4] = {(xu8[0] + (b * 32)), (xu8[1] + (b * 32)), (xu8[2] + (b * 32)), (xu8[3] + (b * 32))};
                    const uint16_t xs[4] = {xsc[0][b], xsc[1][b], xsc[2][b], xsc[3][b]};
                    for (int ti = 0; (ti < 4); (++ti)) {
                        const uint16_t xst = xs[ti];
                        if ((xst == 0)) {
                            continue;
                        }
                        int32_t dot4[4];
                        ptlf_dot32_u8_i8_x4(dot4, xp[ti], wba[0][b].qs, wba[1][b].qs, wba[2][b].qs, wba[3][b].qs, wba[0][b].qsum, wba[1][b].qsum, wba[2][b].qsum, wba[3][b].qsum);
                        ptlf_acc4_merge_dots((&acc[ti]), dot4, wba[0][b].scale, wba[1][b].scale, wba[2][b].scale, wba[3][b].scale, xst);
                    }
                }
            } else {
                if ((W->wblks4 != NULL)) {
                    const ptlf_wblk_u4_t * w4a[4] = {(W->wblks4 + (((size_t)(r)) * nb)), (W->wblks4 + (((size_t)((r + 1))) * nb)), (W->wblks4 + (((size_t)((r + 2))) * nb)), (W->wblks4 + (((size_t)((r + 3))) * nb))};
                    for (size_t b = 0; (b < nb); (++b)) {
                        int8_t wtmp[4][32];
                        for (int ri = 0; (ri < 4); (++ri)) {
                            ptlf_unpack_u4_block_i8(wtmp[ri], W->bpw, w4a[ri][b].qs);
                        }
                        for (int ti = 0; (ti < 4); (++ti)) {
                            const uint16_t xst = xsc[ti][b];
                            if ((xst == 0)) {
                                continue;
                            }
                            int32_t dot4[4];
                            ptlf_dot32_u8_i8_x4(dot4, (xu8[ti] + (b * 32)), wtmp[0], wtmp[1], wtmp[2], wtmp[3], w4a[0][b].qsum, w4a[1][b].qsum, w4a[2][b].qsum, w4a[3][b].qsum);
                            ptlf_acc4_merge_dots((&acc[ti]), dot4, w4a[0][b].scale, w4a[1][b].scale, w4a[2][b].scale, w4a[3][b].scale, xst);
                        }
                    }
                } else {
                    for (size_t b = 0; (b < nb); (++b)) {
                        int8_t wtmp[4][32];
                        const int8_t * wp[4];
                        if (is_u4) {
                            for (int ri = 0; (ri < 4); (++ri)) {
                                ptlf_unpack_u4_block_i8(wtmp[ri], W->bpw, wb4[ri][b].qs);
                                wp[ri] = wtmp[ri];
                            }
                        } else {
                            for (int ri = 0; (ri < 4); (++ri)) {
                                wp[ri] = (wi8[ri] + (b * 32));
                            }
                        }
                        for (int ti = 0; (ti < 4); (++ti)) {
                            const uint16_t xst = xsc[ti][b];
                            if ((xst == 0)) {
                                continue;
                            }
                            int32_t dot4[4];
                            ptlf_dot32_u8_i8_x4(dot4, (xu8[ti] + (b * 32)), wp[0], wp[1], wp[2], wp[3], wqs[0][b], wqs[1][b], wqs[2][b], wqs[3][b]);
                            ptlf_acc4_merge_dots((&acc[ti]), dot4, wsc[0][b], wsc[1][b], wsc[2][b], wsc[3][b], xst);
                        }
                    }
                }
            }
            if (W->corr_i8) {
                for (int ti = 0; (ti < 4); (++ti)) {
                    for (int ri = 0; (ri < 4); (++ri)) {
                        ptlf_acc4_add_corr_row((&acc[ti]), ri, W, ((size_t)((r + ri))), hxu8[ti], hxsc[ti]);
                    }
                }
            }
            for (int ti = 0; (ti < 4); (++ti)) {
                uint16_t out4[4];
                ptlf_acc4_finish(out4, (&acc[ti]));
                for (int ri = 0; (ri < 4); (++ri)) {
                    uint16_t val = p16_mul(s_row_eff[ri], out4[ri]);
                    ((uint16_t *)(dst->data))[((((size_t)((t + ti))) * n_rows) + ((size_t)((r + ri))))] = (s_rms ? p16_mul(s_rms[(t + ti)], val) : val);
                }
            }
        }
        for (; (t < n_tokens); (++t)) {
            uint8_t * base = (((uint8_t *)(x_m7->data)) + (((size_t)(t)) * stride));
            const uint8_t * xu8 = ptlf_m7_tok_u8(base, nb);
            const uint16_t * xsc = ptlf_m7_tok_scales(base, nb);
            const uint8_t * hxu8 = ptlf_m7_tok_hxu8(base, nb);
            const uint16_t * hxsc = ptlf_m7_tok_hxscales(base, nb, nb_pow2);
            ptlf_acc4_t acc;
            ptlf_acc4_init((&acc));
            if (((!is_u4) && (W->wblks != NULL))) {
                const ptlf_wblk_i8_t * wb0 = (W->wblks + (((size_t)(r)) * nb));
                const ptlf_wblk_i8_t * wb1 = (wb0 + nb);
                const ptlf_wblk_i8_t * wb2 = (wb1 + nb);
                const ptlf_wblk_i8_t * wb3 = (wb2 + nb);
                for (size_t b = 0; (b < nb); (++b)) {
                    const uint16_t xs = xsc[b];
                    if ((xs == 0)) {
                        continue;
                    }
                    const uint8_t * xp = (xu8 + (b * 32));
                    int32_t dot4[4];
                    ptlf_dot32_u8_i8_x4(dot4, xp, wb0[b].qs, wb1[b].qs, wb2[b].qs, wb3[b].qs, wb0[b].qsum, wb1[b].qsum, wb2[b].qsum, wb3[b].qsum);
                    ptlf_acc4_merge_dots((&acc), dot4, wb0[b].scale, wb1[b].scale, wb2[b].scale, wb3[b].scale, xs);
                }
            } else {
                if ((W->wblks4 != NULL)) {
                    const ptlf_wblk_u4_t * w4_0 = (W->wblks4 + (((size_t)(r)) * nb));
                    const ptlf_wblk_u4_t * w4_1 = (w4_0 + nb);
                    const ptlf_wblk_u4_t * w4_2 = (w4_1 + nb);
                    const ptlf_wblk_u4_t * w4_3 = (w4_2 + nb);
                    for (size_t b = 0; (b < nb); (++b)) {
                        const uint16_t xs = xsc[b];
                        if ((xs == 0)) {
                            continue;
                        }
                        const uint8_t * xp = (xu8 + (b * 32));
                        int8_t wtmp[4][32];
                        ptlf_unpack_u4_block_i8(wtmp[0], W->bpw, w4_0[b].qs);
                        ptlf_unpack_u4_block_i8(wtmp[1], W->bpw, w4_1[b].qs);
                        ptlf_unpack_u4_block_i8(wtmp[2], W->bpw, w4_2[b].qs);
                        ptlf_unpack_u4_block_i8(wtmp[3], W->bpw, w4_3[b].qs);
                        int32_t dot4[4];
                        ptlf_dot32_u8_i8_x4(dot4, xp, wtmp[0], wtmp[1], wtmp[2], wtmp[3], w4_0[b].qsum, w4_1[b].qsum, w4_2[b].qsum, w4_3[b].qsum);
                        ptlf_acc4_merge_dots((&acc), dot4, w4_0[b].scale, w4_1[b].scale, w4_2[b].scale, w4_3[b].scale, xs);
                    }
                } else {
                    for (size_t b = 0; (b < nb); (++b)) {
                        const uint16_t xs = xsc[b];
                        if ((xs == 0)) {
                            continue;
                        }
                        const uint8_t * xp = (xu8 + (b * 32));
                        int8_t wtmp[4][32];
                        const int8_t * wp[4];
                        if (is_u4) {
                            for (int ri = 0; (ri < 4); (++ri)) {
                                ptlf_unpack_u4_block_i8(wtmp[ri], W->bpw, wb4[ri][b].qs);
                                wp[ri] = wtmp[ri];
                            }
                        } else {
                            for (int ri = 0; (ri < 4); (++ri)) {
                                wp[ri] = (wi8[ri] + (b * 32));
                            }
                        }
                        int32_t dot4[4];
                        ptlf_dot32_u8_i8_x4(dot4, xp, wp[0], wp[1], wp[2], wp[3], wqs[0][b], wqs[1][b], wqs[2][b], wqs[3][b]);
                        ptlf_acc4_merge_dots((&acc), dot4, wsc[0][b], wsc[1][b], wsc[2][b], wsc[3][b], xs);
                    }
                }
            }
            if (W->corr_i8) {
                for (int ri = 0; (ri < 4); (++ri)) {
                    ptlf_acc4_add_corr_row((&acc), ri, W, ((size_t)((r + ri))), hxu8, hxsc);
                }
            }
            uint16_t out4[4];
            ptlf_acc4_finish(out4, (&acc));
            for (int ri = 0; (ri < 4); (++ri)) {
                uint16_t val = p16_mul(s_row_eff[ri], out4[ri]);
                ((uint16_t *)(dst->data))[((((size_t)(t)) * n_rows) + ((size_t)((r + ri))))] = (s_rms ? p16_mul(s_rms[t], val) : val);
            }
        }
    }
    for (; (r < r1); (++r)) {
        const int8_t * wi8 = (W->qs_i8 ? (W->qs_i8 + ((((size_t)(r)) * nb) * 32)) : NULL);
        const ptlf_m32_block4_t * wb4 = (W->blocks4 ? (W->blocks4 + (((size_t)(r)) * nb)) : NULL);
        const uint16_t * wsc = (W->scales ? (W->scales + (((size_t)(r)) * nb)) : NULL);
        const int16_t * wqs = (W->qsums ? (W->qsums + (((size_t)(r)) * nb)) : NULL);
        const ptlf_wblk_i8_t * wbr = (W->wblks ? (W->wblks + (((size_t)(r)) * nb)) : NULL);
        const uint16_t s_row_eff = p16_mul(p16_mul(W->s_T, W->row_scales[r]), had5_scale);
        for (int64_t t = 0; (t < n_tokens); (++t)) {
            uint8_t * base = (((uint8_t *)(x_m7->data)) + (((size_t)(t)) * stride));
            const uint8_t * xu8 = ptlf_m7_tok_u8(base, nb);
            const uint16_t * xsc = ptlf_m7_tok_scales(base, nb);
            const uint8_t * hxu8 = ptlf_m7_tok_hxu8(base, nb);
            const uint16_t * hxsc = ptlf_m7_tok_hxscales(base, nb, nb_pow2);
            ptlf_bucket_acc_t ba;
            ptlf_bucket_init((&ba));
            if (((!is_u4) && (wbr != NULL))) {
                for (size_t b = 0; (b < nb); (++b)) {
                    const uint16_t xs = xsc[b];
                    if ((xs == 0)) {
                        continue;
                    }
                    int32_t dot = ptlf_dot32_u8_i8_vec((xu8 + (b * 32)), wbr[b].qs, wbr[b].qsum);
                    ptlf_bucket_add((&ba), dot, wbr[b].scale, xs, mant);
                }
            } else {
                if ((W->wblks4 != NULL)) {
                    const ptlf_wblk_u4_t * w4r = (W->wblks4 + (((size_t)(r)) * nb));
                    for (size_t b = 0; (b < nb); (++b)) {
                        const uint16_t xs = xsc[b];
                        if ((xs == 0)) {
                            continue;
                        }
                        int8_t wtmp[32];
                        ptlf_unpack_u4_block_i8(wtmp, W->bpw, w4r[b].qs);
                        int32_t dot = ptlf_dot32_u8_i8_vec((xu8 + (b * 32)), wtmp, w4r[b].qsum);
                        ptlf_bucket_add((&ba), dot, w4r[b].scale, xs, mant);
                    }
                } else {
                    for (size_t b = 0; (b < nb); (++b)) {
                        int8_t wtmp[32];
                        const int8_t * wp = NULL;
                        if (is_u4) {
                            ptlf_unpack_u4_block_i8(wtmp, W->bpw, wb4[b].qs);
                            wp = wtmp;
                        } else {
                            wp = (wi8 + (b * 32));
                        }
                        int32_t dot = ptlf_dot32_u8_i8_vec((xu8 + (b * 32)), wp, wqs[b]);
                        ptlf_bucket_add((&ba), dot, wsc[b], xsc[b], mant);
                    }
                }
            }
            ptlf_bucket_add_corr_row((&ba), W, ((size_t)(r)), hxu8, hxsc, mant);
            uint16_t val = p16_mul(s_row_eff, ptlf_bucket_finish((&ba)));
            ((uint16_t *)(dst->data))[((((size_t)(t)) * n_rows) + ((size_t)(r)))] = (s_rms ? p16_mul(s_rms[t], val) : val);
        }
    }
}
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
    return ggml_map_custom2(ctx, shape, x_m7, ptlf_graph_gemm_op, GGML_N_TASKS_MAX, W);
}
static inline struct ggml_tensor * ptlf_graph_gemm_scaled(struct ggml_context * ctx, ptlf_quant_tensor_t * W, struct ggml_tensor * x_m7, struct ggml_tensor * s_rms) {
    struct ggml_tensor * shape = ggml_new_tensor_2d(ctx, GGML_TYPE_PTLF16, ((int64_t)(W->n_rows)), x_m7->ne[1]);
    return ggml_map_custom3(ctx, shape, x_m7, s_rms, ptlf_graph_gemm_scaled_op, GGML_N_TASKS_MAX, W);
}
// Graph Op 4b: Rotated-domain residual add (x_m7 + delta_p16 -> x_next_m7)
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
    uint16_t rot_stk[8192];
    uint16_t * rot_heap = ((need_hmodes && (nb > 256)) ? ((uint16_t *)(malloc(((nb * 32) * sizeof(uint16_t))))) : NULL);
    uint16_t * rot_all = (need_hmodes ? ((nb > 256) ? rot_heap : ((nb > 0) ? rot_stk : NULL)) : NULL);
    for (int64_t t = t0; (t < t1); (++t)) {
        const uint16_t * delta_t = (((const uint16_t *)(delta_p16->data)) + (((size_t)(t)) * n_cols));
        const ptlf_m32_block_t * x_blks = ((const ptlf_m32_block_t *)((((const uint8_t *)(x_m7->data)) + (((size_t)(t)) * stride))));
        uint8_t * o_base = (((uint8_t *)(dst->data)) + (((size_t)(t)) * stride));
        ptlf_m32_block_t * o_blks = ((ptlf_m32_block_t *)(o_base));
        uint8_t * o_u8 = ptlf_m7_tok_u8(o_base, nb);
        uint16_t * o_sc = ptlf_m7_tok_scales(o_base, nb);
        for (size_t b = 0; (b < nb); (++b)) {
            size_t off = (b * 32);
            size_t len = (((((size_t)(n_cols)) - off) < 32) ? (((size_t)(n_cols)) - off) : 32);
            uint16_t rd[32];
            uint16_t rs[32];
            if (do_rot) {
                ptlf_pad_rot32_simd(rd, (delta_t + off), len);
            } else {
                memcpy(rd, (delta_t + off), (len * sizeof(uint16_t)));
                if ((len < 32)) {
                    memset((rd + len), 0, ((32 - len) * sizeof(uint16_t)));
                }
            }
            for (size_t i = 0; (i < 32); (++i)) {
                uint16_t rx = m32_dequant_elem(7, x_blks[b].scale, m32_unpack_u8(x_blks[b].qs[i]));
                rs[i] = p16_add(rx, rd[i]);
            }
            if (rot_all) {
                memcpy((rot_all + (b * 32)), rs, (32 * sizeof(uint16_t)));
            }
            uint16_t sc = ptlf_p16_max_r_vec_simd(rs, 32);
            o_blks[b].len = 32;
            o_blks[b].scale = sc;
            o_sc[b] = sc;
            uint8_t * ou = (o_u8 + (b * 32));
            ptlf_m7_quant_block32_u8(o_blks[b].qs, ou, sc, rs);
        }
        if (rot_all) {
            ptlf_m7_pack_hmodes(ptlf_m7_tok_hxu8(o_base, nb), ptlf_m7_tok_hxscales(o_base, nb, nb_pow2), rot_all, nb, nb_pow2, k_pow2);
        }
    }
    free(rot_heap);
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
static inline void ptlf_bam_sincos_p16(uint32_t ang, const uint16_t * sin_qtr, uint16_t * out_c, uint16_t * out_s) {
    uint32_t quad = (ang >> 30);
    uint32_t idx = ((ang >> 20) & 1023u);
    uint16_t s0 = sin_qtr[idx];
    uint16_t c0 = sin_qtr[(1024u - idx)];
    if ((quad == 0u)) {
        (*out_c) = c0;
        (*out_s) = s0;
    } else {
        if ((quad == 1u)) {
            (*out_c) = p16_neg(s0);
            (*out_s) = c0;
        } else {
            if ((quad == 2u)) {
                (*out_c) = p16_neg(c0);
                (*out_s) = p16_neg(s0);
            } else {
                (*out_c) = s0;
                (*out_s) = p16_neg(c0);
            }
        }
    }
}
static inline void ptlf_graph_rope_pos_op(struct ggml_tensor * dst, const struct ggml_tensor * x, const struct ggml_tensor * t_pos, int ith, int nth, void * userdata) {
    const ptlf_rope_args_t * args = ((const ptlf_rope_args_t *)(userdata));
    const int hd = args->head_dim;
    const int n_rot = (((args->n_rot > 0) && (args->n_rot <= hd)) ? args->n_rot : hd);
    const int half = (n_rot / 2);
    const int is_split = ((args->rope_type == 2) || ((args->rope_type == 8) || (args->rope_type == 40)));
    const size_t ne0 = ((size_t)(x->ne[0]));
    const int n_heads = ((int)((ne0 / ((size_t)(hd)))));
    const size_t n_tokens = ((size_t)(x->ne[1]));
    const int32_t * poss = ((const int32_t *)(t_pos->data));
    const size_t t0 = ((n_tokens * ((size_t)(ith))) / ((size_t)(nth)));
    const size_t t1 = ((n_tokens * ((size_t)((ith + 1)))) / ((size_t)(nth)));
    uint16_t ang_stk[256];
    uint16_t * ang_heap = ((n_rot > 256) ? ((uint16_t *)(malloc((((size_t)(n_rot)) * sizeof(uint16_t))))) : NULL);
    uint16_t * angles = ((n_rot > 256) ? ang_heap : ang_stk);
    for (size_t t = t0; (t < t1); (++t)) {
        const uint16_t * px = (((const uint16_t *)(x->data)) + (t * ne0));
        uint16_t * pd = (((uint16_t *)(dst->data)) + (t * ne0));
        const uint32_t pos_u = ((uint32_t)(poss[t]));
        for (int j = 0; (j < half); (++j)) {
            uint32_t ang = (pos_u * args->rope_step[j]);
            ptlf_bam_sincos_p16(ang, args->sin_qtr, (&angles[(2 * j)]), (&angles[((2 * j) + 1)]));
        }
        if (is_split) {
            for (int h = 0; (h < n_heads); (++h)) {
                const uint16_t * phx = (px + (((size_t)(h)) * ((size_t)(hd))));
                uint16_t * phd = (pd + (((size_t)(h)) * ((size_t)(hd))));
                for (int j = 0; (j < half); (++j)) {
                    uint16_t c = angles[(2 * j)];
                    uint16_t s = angles[((2 * j) + 1)];
                    uint16_t x0 = phx[j];
                    uint16_t x1 = phx[(j + half)];
                    phd[j] = p16_sub(p16_mul(x0, c), p16_mul(x1, s));
                    phd[(j + half)] = p16_add(p16_mul(x0, s), p16_mul(x1, c));
                }
                if ((n_rot < hd)) {
                    memcpy((phd + n_rot), (phx + n_rot), (((size_t)((hd - n_rot))) * sizeof(uint16_t)));
                }
            }
        } else {
            for (int h = 0; (h < n_heads); (++h)) {
                const uint16_t * phx = (px + (((size_t)(h)) * ((size_t)(hd))));
                uint16_t * phd = (pd + (((size_t)(h)) * ((size_t)(hd))));
                vk_rope(phd, angles, phx, ((size_t)(n_rot)));
                if ((n_rot < hd)) {
                    memcpy((phd + n_rot), (phx + n_rot), (((size_t)((hd - n_rot))) * sizeof(uint16_t)));
                }
            }
        }
    }
    if (ang_heap) {
        free(ang_heap);
    }
}
static inline struct ggml_tensor * ptlf_graph_rope_pos(struct ggml_context * ctx, struct ggml_tensor * x, struct ggml_tensor * t_pos, const ptlf_rope_args_t * args) {
    ptlf_graph_check(x);
    return ggml_map_custom2(ctx, x, t_pos, ptlf_graph_rope_pos_op, GGML_N_TASKS_MAX, ((void *)(((intptr_t)(args)))));
}
// Pure-integer signed PTLF16 comparison: returns 1 if a > b
static inline int ptlf_p16_gt(uint16_t a, uint16_t b) {
    uint16_t ra = p16_code_r(a);
    uint16_t rb = p16_code_r(b);
    int sa = ((ra == 0) ? 0 : (p16_code_neg(a) ? (-1) : 1));
    int sb = ((rb == 0) ? 0 : (p16_code_neg(b) ? (-1) : 1));
    if ((sa != sb)) {
        return (sa > sb);
    }
    if ((sa > 0)) {
        return (ra > rb);
    }
    if ((sa < 0)) {
        return (ra < rb);
    }
    return 0;
}
static inline void ptlf_softmax_with_sink(uint16_t * probs, const uint16_t * scores, size_t n, uint16_t sink_logit) {
    uint16_t m = sink_logit;
    for (size_t i = 0; (i < n); (++i)) {
        if (ptlf_p16_gt(scores[i], m)) {
            m = scores[i];
        }
    }
    uint16_t * ex = ((uint16_t *)(malloc((n * sizeof(uint16_t)))));
    for (size_t i = 0; (i < n); (++i)) {
        ex[i] = p16_exp(p16_sub(scores[i], m));
    }
    uint16_t e_sink = p16_exp(p16_sub(sink_logit, m));
    uint16_t denom = p16_add(p16_sum_n(ex, n), e_sink);
    for (size_t i = 0; (i < n); (++i)) {
        probs[i] = p16_div(ex[i], denom);
    }
    free(ex);
}
// Graph Op 7: Radix prefix KV cache push (parallel over KV heads)
static inline void ptlf_graph_radix_kv_push_op(struct ggml_tensor * dst, const struct ggml_tensor * k_rope, const struct ggml_tensor * v, const struct ggml_tensor * t_tokens, int ith, int nth, void * userdata) {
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
        ptlf_radix_m7_head_t * kh = (&ly->kv_heads[h]);
        if ((!kh->root)) {
            kh->root = ptlf_radix_m7_new();
        }
        if (reset_seq) {
            kh->seq_len = 0;
        }
        size_t need = (kh->seq_len + ((size_t)(n_tokens)));
        if ((need > kh->seq_cap)) {
            size_t nc = (need * 2);
            kh->seq = ((ptlf_radix_m7_node_t * *)(realloc(kh->seq, (nc * sizeof(ptlf_radix_m7_node_t *)))));
            kh->seq_cap = nc;
        }
        if ((((size_t)(n_tokens)) > kh->batch_cap)) {
            kh->batch_start = ((size_t *)(realloc(kh->batch_start, (((size_t)(n_tokens)) * sizeof(size_t)))));
            kh->batch_pos = ((size_t *)(realloc(kh->batch_pos, (((size_t)(n_tokens)) * sizeof(size_t)))));
            kh->batch_cap = ((size_t)(n_tokens));
        }
        size_t seq_base = 0;
        ptlf_radix_m7_node_t * cur = ((kh->seq_len == 0) ? kh->root : kh->seq[(kh->seq_len - 1)]);
        for (int64_t t = 0; (t < n_tokens); (++t)) {
            if ((poss && (poss[t] == 0))) {
                seq_base = kh->seq_len;
                cur = kh->root;
            }
            cur = ptlf_radix_m7_get_or_add(cur, toks[t]);
            if ((!cur->has_val)) {
                ptlf_m7_pack_vec((&cur->k), ((((const uint16_t *)(k_rope->data)) + (((size_t)(t)) * kv_dim)) + (h * hd)), ((size_t)(hd)));
                ptlf_m7_pack_vec((&cur->v), ((((const uint16_t *)(v->data)) + (((size_t)(t)) * kv_dim)) + (h * hd)), ((size_t)(hd)));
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
// Graph Op 8: Multi-head causal attention over radix KV cache
static inline void ptlf_graph_radix_attn_op(struct ggml_tensor * dst, const struct ggml_tensor * shape, const struct ggml_tensor * q_rope, const struct ggml_tensor * kv_sync, int ith, int nth, void * userdata) {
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
        const size_t nkv_c = (&ly->kv_heads[0])->seq_len;
        if ((nkv_c > 0)) {
            const size_t kv_dim_c = (((size_t)(nhkv_c)) * ((size_t)(hd)));
            const size_t q_tot_c = (((size_t)(n_tokens)) * ((size_t)(q_dim)));
            uint16_t * q_cu = ((uint16_t *)(malloc((q_tot_c * sizeof(uint16_t)))));
            uint16_t * k_cu = ((uint16_t *)(malloc(((nkv_c * kv_dim_c) * sizeof(uint16_t)))));
            uint16_t * v_cu = ((uint16_t *)(malloc(((nkv_c * kv_dim_c) * sizeof(uint16_t)))));
            uint32_t * cs_cu = ((uint32_t *)(malloc((((size_t)(n_tokens)) * sizeof(uint32_t)))));
            uint32_t * cl_cu = ((uint32_t *)(malloc((((size_t)(n_tokens)) * sizeof(uint32_t)))));
            if ((q_cu && (k_cu && (v_cu && (cs_cu && cl_cu))))) {
                const size_t nb_hd = ((((size_t)(hd)) + 31) / 32);
                for (int64_t tc_q = 0; (tc_q < n_tokens); (++tc_q)) {
                    for (int hq_i = 0; (hq_i < n_head); (++hq_i)) {
                        const uint16_t * qs_p = ((((const uint16_t *)(q_rope->data)) + (((size_t)(tc_q)) * ((size_t)(q_dim)))) + (((size_t)(hq_i)) * ((size_t)(hd))));
                        uint16_t * qd_p = ((q_cu + (((size_t)(tc_q)) * ((size_t)(q_dim)))) + (((size_t)(hq_i)) * ((size_t)(hd))));
                        for (size_t qb = 0; (qb < nb_hd); (++qb)) {
                            const size_t qoff = (qb * 32);
                            const size_t qlen = (((((size_t)(hd)) - qoff) < 32) ? (((size_t)(hd)) - qoff) : 32);
                            p16_pad_rot32((qd_p + qoff), (qs_p + qoff), qlen);
                        }
                    }
                }
                for (int kh_i = 0; (kh_i < nhkv_c); (++kh_i)) {
                    const ptlf_radix_m7_head_t * kh_c = (&ly->kv_heads[kh_i]);
                    for (size_t ci = 0; (ci < nkv_c); (++ci)) {
                        const ptlf_m7_vec_t * kv_k = (&kh_c->seq[ci]->k);
                        const ptlf_m7_vec_t * kv_v = (&kh_c->seq[ci]->v);
                        uint16_t * dk = ((k_cu + (ci * kv_dim_c)) + (((size_t)(kh_i)) * ((size_t)(hd))));
                        uint16_t * dv = ((v_cu + (ci * kv_dim_c)) + (((size_t)(kh_i)) * ((size_t)(hd))));
                        for (int di = 0; (di < hd); (++di)) {
                            const size_t bi_blk = (((size_t)(di)) / 32);
                            const size_t bi_in = (((size_t)(di)) % 32);
                            dk[di] = m32_dequant_elem(7, kv_k->blocks[bi_blk].scale, m32_unpack_u8(kv_k->blocks[bi_blk].qs[bi_in]));
                            dv[di] = m32_dequant_elem(7, kv_v->blocks[bi_blk].scale, m32_unpack_u8(kv_v->blocks[bi_blk].qs[bi_in]));
                        }
                    }
                }
                const ptlf_radix_m7_head_t * kh0_c = (&ly->kv_heads[0]);
                for (int64_t tc = 0; (tc < n_tokens); (++tc)) {
                    const size_t cs0 = kh0_c->batch_start[tc];
                    const size_t ce0 = kh0_c->batch_pos[tc];
                    cs_cu[tc] = ((uint32_t)(cs0));
                    cl_cu[tc] = ((uint32_t)(((ce0 >= cs0) ? ((ce0 - cs0) + 1) : 1)));
                }
                const uint16_t fa_scale = p16_mul(ly->attn_scale, had_trib_corr_c(5));
                int fa_ok = ptlf_cuda_flash_attn_run(((uint16_t *)(dst->data)), q_cu, k_cu, v_cu, cs_cu, cl_cu, ly->attn_sinks, fa_scale, ((uint32_t)(n_tokens)), ((uint32_t)(nkv_c)), ((uint32_t)(n_head)), ((uint32_t)(nhkv_c)), ((uint32_t)(hd)));
                free(q_cu);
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
    const int64_t j0 = ((total * ith) / nth);
    const int64_t j1 = ((total * (ith + 1)) / nth);
    const size_t nb_hd = ((((size_t)(hd)) + 31) / 32);
    const int32_t * mant = p16_mant_table();
    const uint16_t had5_scale = 16470;
    const uint16_t sc_attn = ly->attn_scale;
    const uint16_t q_scale_eff = ((sc_attn == PTLF_ONE16) ? had5_scale : p16_mul(sc_attn, had5_scale));
    const uint16_t v_corr = p16_div(p16_of_pos_int(16384), p16_of_pos_int(16129));
    for (int64_t j = j0; (j < j1); (++j)) {
        const int64_t t = (j / n_head);
        const int h = ((int)((j % n_head)));
        const int kh_idx = (h / kv_group);
        const ptlf_radix_m7_head_t * kh = (&ly->kv_heads[kh_idx]);
        const size_t c_start = kh->batch_start[t];
        const size_t c_end = kh->batch_pos[t];
        const size_t n_ctx = ((c_end >= c_start) ? ((c_end - c_start) + 1) : 1);
        uint8_t qu8_stk[256];
        uint16_t qsc_stk[8];
        uint8_t * qu8_heap = ((nb_hd > 8) ? ((uint8_t *)(malloc((nb_hd * 32)))) : NULL);
        uint16_t * qsc_heap = ((nb_hd > 8) ? ((uint16_t *)(malloc((nb_hd * sizeof(uint16_t))))) : NULL);
        uint8_t * qu8 = ((nb_hd > 8) ? qu8_heap : qu8_stk);
        uint16_t * qsc = ((nb_hd > 8) ? qsc_heap : qsc_stk);
        const uint16_t * q_ptr = ((((const uint16_t *)(q_rope->data)) + (((size_t)(t)) * q_dim)) + (h * hd));
        for (size_t b = 0; (b < nb_hd); (++b)) {
            const size_t off = (b * 32);
            const size_t blen = (((((size_t)(hd)) - off) < 32) ? (((size_t)(hd)) - off) : 32);
            ptlf_rot32_to_i8_qsum_simd(NULL, (qu8 + off), (&qsc[b]), NULL, (q_ptr + off), blen);
        }
        uint16_t scores_stk[512];
        uint16_t probs_stk[512];
        uint16_t * scores_heap = ((n_ctx > 512) ? ((uint16_t *)(malloc((n_ctx * sizeof(uint16_t))))) : NULL);
        uint16_t * probs_heap = ((n_ctx > 512) ? ((uint16_t *)(malloc((n_ctx * sizeof(uint16_t))))) : NULL);
        uint16_t * scores = ((n_ctx > 512) ? scores_heap : scores_stk);
        uint16_t * probs = ((n_ctx > 512) ? probs_heap : probs_stk);
        for (size_t c = 0; (c < n_ctx); (++c)) {
            const ptlf_wblk_i8_t * kw = kh->seq[(c_start + c)]->k.wblks;
            ptlf_bucket_acc_t ba;
            ptlf_bucket_init((&ba));
            for (size_t b = 0; (b < nb_hd); (++b)) {
                const uint16_t xs = qsc[b];
                if ((xs == 0)) {
                    continue;
                }
                int32_t dot = ptlf_dot32_u8_i8_vec((qu8 + (b * 32)), kw[b].qs, kw[b].qsum);
                ptlf_bucket_add((&ba), dot, kw[b].scale, xs, mant);
            }
            scores[c] = p16_mul(q_scale_eff, ptlf_bucket_finish((&ba)));
        }
        if (ly->attn_sinks) {
            ptlf_softmax_with_sink(probs, scores, n_ctx, ly->attn_sinks[h]);
        } else {
            vk_softmax(probs, scores, n_ctx);
        }
        uint16_t * out_h = ((((uint16_t *)(dst->data)) + (((size_t)(t)) * q_dim)) + (h * hd));
        for (size_t b = 0; (b < nb_hd); (++b)) {
            const size_t off = (b * 32);
            const size_t blen = (((((size_t)(hd)) - off) < 32) ? (((size_t)(hd)) - off) : 32);
            const size_t ng4 = ((blen + 3) / 4);
            ptlf_acc4_t acc_v[8];
            for (size_t g = 0; (g < ng4); (++g)) {
                ptlf_acc4_init((&acc_v[g]));
            }
            for (size_t c = 0; (c < n_ctx); (++c)) {
                const uint16_t pr = probs[c];
                if ((pr == 0)) {
                    continue;
                }
                const ptlf_wblk_i8_t * vw = (&kh->seq[(c_start + c)]->v.wblks[b]);
                const uint16_t vs = vw->scale;
                if ((vs == 0)) {
                    continue;
                }
                int32_t rs_raw = ((((int32_t)(pr)) + ((int32_t)(vs))) - PTLF_BIAS16);
                int32_t rs = ((rs_raw < 1) ? 1 : ((rs_raw > PTLF_CODE_MAX16) ? PTLF_CODE_MAX16 : rs_raw));
                const int32_t cq = ((rs >> 8) - (PTLF_BIAS16 / PTLF_RUNGS16));
                const int32_t m127 = (127 * ptlf_mant_poly3_s32((rs & 255)));
                const int8_t * vqs = vw->qs;
                const int32_t cq4[4] = {cq, cq, cq, cq};
                for (size_t g = 0; (g < ng4); (++g)) {
                    const size_t base_bi = (g * 4);
                    int32_t cs4[4];
                    for (size_t li = 0; (li < 4); (++li)) {
                        const size_t bi = (base_bi + li);
                        cs4[li] = ((bi < blen) ? ((((int32_t)(vqs[bi])) * m127) >> 13) : 0);
                    }
                    ptlf_acc4_merge_cs_cq((&acc_v[g]), cs4, cq4);
                }
            }
            for (size_t g = 0; (g < ng4); (++g)) {
                uint16_t out4[4];
                ptlf_acc4_finish(out4, (&acc_v[g]));
                const size_t base_bi = (g * 4);
                for (size_t li = 0; (li < 4); (++li)) {
                    const size_t bi = (base_bi + li);
                    if ((bi < blen)) {
                        out_h[(off + bi)] = p16_mul(v_corr, out4[li]);
                    }
                }
            }
        }
        if (scores_heap) {
            free(scores_heap);
        }
        if (probs_heap) {
            free(probs_heap);
        }
        if (qu8_heap) {
            free(qu8_heap);
        }
        if (qsc_heap) {
            free(qsc_heap);
        }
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
        vk_softmax(probs, lt, E);
        for (size_t k = 0; (k < nk); (++k)) {
            int32_t e = it[k];
            wt[k] = (((e >= 0) && (((size_t)(e)) < E)) ? probs[e] : 0);
        }
        if (args->norm_weights) {
            uint16_t s = p16_sum_n(wt, nk);
            if ((p16_code_r(s) != 0)) {
                for (size_t k = 0; (k < nk); (++k)) {
                    wt[k] = p16_div(wt[k], s);
                }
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
// Packed m-format MUL_MAT_ID (ptlf_moe.v): flat packed rows [e*n, (e+1)*n)
static inline void ptlf_graph_moe_mmid_m32_op(struct ggml_tensor * dst, const struct ggml_tensor * shape, const struct ggml_tensor * x_m7, const struct ggml_tensor * ids, int ith, int nth, void * userdata) {
    ((void)(shape));
    const ptlf_moe_quant_tensor_t * Wm = ((const ptlf_moe_quant_tensor_t *)(userdata));
    const ptlf_quant_tensor_t * W = (&Wm->flat);
    const size_t n = Wm->n_rows;
    const size_t E = Wm->n_experts;
    const size_t nb = W->n_blocks_per_row;
    const size_t nb_pow2 = (W->nb_pow2 ? W->nb_pow2 : ptlf_nb_pow2(nb, NULL));
    const size_t stride = ptlf_m7_packed_stride(W->n_cols);
    const uint16_t had5_scale = 16470;
    const int is_u4 = ((W->wblks == NULL) && ((W->qs_i8 == NULL) && ((W->wblks4 != NULL) || (W->blocks4 != NULL))));
    const int32_t * mant = p16_mant_table();
    const size_t nk = ((size_t)(ids->ne[0]));
    const size_t nt = ((size_t)(ids->ne[1]));
    if (((nt == 0) || ((nk == 0) || (E == 0)))) {
        return;
    }
    const size_t k_in = (((size_t)(x_m7->ne[1])) / nt);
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
    uint16_t * dst_data = ((uint16_t *)(dst->data));
    for (size_t e = 0; (e < E); (++e)) {
        if ((counts[e] == 0)) {
            continue;
        }
        const size_t base_r = (e * n);
        for (size_t r = r0; (r < r1); (++r)) {
            const size_t fr = (base_r + r);
            const int8_t * wi8 = (W->qs_i8 ? (W->qs_i8 + ((fr * nb) * 32)) : NULL);
            const ptlf_m32_block4_t * wb4 = (W->blocks4 ? (W->blocks4 + (fr * nb)) : NULL);
            const uint16_t * wsc = (W->scales ? (W->scales + (fr * nb)) : NULL);
            const int16_t * wqs = (W->qsums ? (W->qsums + (fr * nb)) : NULL);
            const ptlf_wblk_i8_t * wbr = (W->wblks ? (W->wblks + (fr * nb)) : NULL);
            const ptlf_wblk_u4_t * w4r = (W->wblks4 ? (W->wblks4 + (fr * nb)) : NULL);
            const uint16_t s_row_total = p16_mul(W->s_T, W->row_scales[fr]);
            for (size_t p = offs[e]; (p < offs[(e + 1)]); (++p)) {
                const size_t slot = pairs[p];
                const size_t t = (slot / nk);
                const size_t k = (slot % nk);
                const size_t x_row = ((k_in == 1) ? t : ((t * k_in) + k));
                uint8_t * base = (((uint8_t *)(x_m7->data)) + (x_row * stride));
                const uint8_t * xu8 = ptlf_m7_tok_u8(base, nb);
                const uint16_t * xsc = ptlf_m7_tok_scales(base, nb);
                const uint8_t * hxu8 = ptlf_m7_tok_hxu8(base, nb);
                const uint16_t * hxsc = ptlf_m7_tok_hxscales(base, nb, nb_pow2);
                ptlf_acc_t row_acc = {0, 0};
                if (((!is_u4) && (wbr != NULL))) {
                    for (size_t b = 0; (b < nb); (++b)) {
                        int32_t dot = ptlf_dot32_u8_i8_vec((xu8 + (b * 32)), wbr[b].qs, wbr[b].qsum);
                        if ((dot != 0)) {
                            uint16_t rs = p16_code_r(p16_mul(wbr[b].scale, xsc[b]));
                            if ((rs != 0)) {
                                int32_t cq = (((int32_t)((rs >> 8))) - (PTLF_BIAS16 / PTLF_RUNGS16));
                                int32_t cs = ((dot * mant[(rs & 255)]) >> 13);
                                ptlf_acc_merge((&row_acc), cs, cq);
                            }
                        }
                    }
                } else {
                    if ((w4r != NULL)) {
                        for (size_t b = 0; (b < nb); (++b)) {
                            int8_t wtmp[32];
                            ptlf_unpack_u4_block_i8(wtmp, W->bpw, w4r[b].qs);
                            int32_t dot = ptlf_dot32_u8_i8_vec((xu8 + (b * 32)), wtmp, w4r[b].qsum);
                            if ((dot != 0)) {
                                uint16_t rs = p16_code_r(p16_mul(w4r[b].scale, xsc[b]));
                                if ((rs != 0)) {
                                    int32_t cq = (((int32_t)((rs >> 8))) - (PTLF_BIAS16 / PTLF_RUNGS16));
                                    int32_t cs = ((dot * mant[(rs & 255)]) >> 13);
                                    ptlf_acc_merge((&row_acc), cs, cq);
                                }
                            }
                        }
                    } else {
                        for (size_t b = 0; (b < nb); (++b)) {
                            int8_t wtmp[32];
                            const int8_t * wp = NULL;
                            if (is_u4) {
                                ptlf_unpack_u4_block_i8(wtmp, W->bpw, wb4[b].qs);
                                wp = wtmp;
                            } else {
                                wp = (wi8 + (b * 32));
                            }
                            int32_t dot = ptlf_dot32_u8_i8_vec((xu8 + (b * 32)), wp, wqs[b]);
                            if ((dot != 0)) {
                                uint16_t rs = p16_code_r(p16_mul(wsc[b], xsc[b]));
                                if ((rs != 0)) {
                                    int32_t cq = (((int32_t)((rs >> 8))) - (PTLF_BIAS16 / PTLF_RUNGS16));
                                    int32_t cs = ((dot * mant[(rs & 255)]) >> 13);
                                    ptlf_acc_merge((&row_acc), cs, cq);
                                }
                            }
                        }
                    }
                }
                ptlf_acc_add_corr_row((&row_acc), W, fr, hxu8, hxsc, mant);
                dst_data[((slot * n) + r)] = p16_mul(s_row_total, p16_mul(had5_scale, ptlf_acc_finish(row_acc)));
            }
        }
    }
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
        for (size_t i = 0; (i < n); (++i)) {
            dx[i] = p16_add(sx[i], bx[i]);
        }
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
    const uint16_t alpha = ly->swiglu_alpha;
    const uint16_t limit = ly->swiglu_limit;
    const uint16_t neg_lim = p16_neg(limit);
    const size_t n = ((size_t)(ggml_nelements(gate)));
    const size_t i0 = ((n * ((size_t)(ith))) / ((size_t)(nth)));
    const size_t i1 = ((n * ((size_t)((ith + 1)))) / ((size_t)(nth)));
    const uint16_t * pg = ((const uint16_t *)(gate->data));
    const uint16_t * pu = ((const uint16_t *)(up->data));
    uint16_t * pd = ((uint16_t *)(dst->data));
    for (size_t i = i0; (i < i1); (++i)) {
        uint16_t gx = (ptlf_p16_gt(pg[i], limit) ? limit : pg[i]);
        uint16_t uy = (ptlf_p16_gt(pu[i], limit) ? limit : (ptlf_p16_gt(neg_lim, pu[i]) ? neg_lim : pu[i]));
        uint16_t glu = p16_mul(gx, p16_sigmoid(p16_mul(alpha, gx)));
        pd[i] = p16_mul(glu, p16_add(uy, PTLF_ONE16));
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
// Pure log-domain PTLF16 Gemma 4 ops (ptlf_gemma4.v): tanh, gelu_tanh, GeGLU, softcap
static inline uint16_t p16_tanh(uint16_t x) {
    return p16_sub(p16_mul(16675, p16_sigmoid(p16_mul(16675, x))), PTLF_ONE16);
}
static inline uint16_t p16_gelu_tanh(uint16_t x) {
    uint16_t x3 = p16_mul(x, p16_mul(x, x));
    uint16_t inner = p16_mul(16289, p16_add(x, p16_mul(15079, x3)));
    return p16_mul(16093, p16_mul(x, p16_add(PTLF_ONE16, p16_tanh(inner))));
}
static inline uint16_t p16_geglu(uint16_t gate, uint16_t up) {
    return p16_mul(p16_gelu_tanh(gate), up);
}
static inline uint16_t p16_softcap(uint16_t x, uint16_t cap) {
    return p16_mul(cap, p16_tanh(p16_div(x, cap)));
}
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
    const uint16_t corr5 = had_trib_corr_c(5);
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
                uint16_t tmp[32];
                for (size_t i = 0; (i < 32); (++i)) {
                    tmp[i] = ar[(off + i)];
                }
                p16_fwht(5, tmp);
                for (size_t i = 0; (i < 32); (++i)) {
                    uint16_t v = p16_mul(corr5, p16_shift_rung((-3), tmp[i]));
                    if (((PTLF_HAD32_SIGN_MASK >> i) & 1u)) {
                        v = p16_neg(v);
                    }
                    dr[(off + i)] = p16_mul(v, p16_sigmoid(gr[(off + i)]));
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
                acc = p16_add(acc, p16_mul(st[j], kw[j]));
            }
            acc = p16_add(acc, p16_mul(x_cur, kw[hist_len]));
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
            uint16_t beta = p16_sigmoid(bar[h]);
            uint16_t alpha_b = (ly->ssm_dt ? p16_add(bar[(n_vh + h)], ly->ssm_dt[h]) : bar[(n_vh + h)]);
            uint16_t g = p16_mul(ly->ssm_a[h], p16_softplus(alpha_b));
            uint16_t decay = p16_exp(g);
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
                uint16_t delta_j = p16_mul(beta, p16_sub(v_in[j], v_pred));
                for (int i = 0; (i < dk); (++i)) {
                    row[i] = p16_add(row[i], p16_mul(k_buf[i], delta_j));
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
                drow[j] = p16_mul(yn, p16_silu(z_in[j]));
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
    const int64_t j0 = ((total * ith) / nth);
    const int64_t j1 = ((total * (ith + 1)) / nth);
    for (int64_t j = j0; (j < j1); (++j)) {
        const int64_t t = (j / n_head);
        const int h = ((int)((j % n_head)));
        const int kh_idx = (h / kv_group);
        const ptlf_radix_p16_head_t * kh = (&ly->kv_heads_p16[kh_idx]);
        const size_t c_start = kh->batch_start[t];
        const size_t c_end = kh->batch_pos[t];
        const size_t n_ctx = ((c_end >= c_start) ? ((c_end - c_start) + 1) : 1);
        const uint16_t * qt_h = ((((const uint16_t *)(q_rope->data)) + (((size_t)(t)) * q_dim)) + (h * hd));
        uint16_t * scores = ((uint16_t *)(malloc((n_ctx * sizeof(uint16_t)))));
        uint16_t * probs = ((uint16_t *)(malloc((n_ctx * sizeof(uint16_t)))));
        for (size_t c = 0; (c < n_ctx); (++c)) {
            scores[c] = p16_mul(ly->attn_scale, ptlf_p16_dot_vec(qt_h, kh->seq[(c_start + c)]->k, ((size_t)(hd))));
        }
        if (ly->attn_sinks) {
            ptlf_softmax_with_sink(probs, scores, n_ctx, ly->attn_sinks[h]);
        } else {
            vk_softmax(probs, scores, n_ctx);
        }
        uint16_t * out_h = ((((uint16_t *)(dst->data)) + (((size_t)(t)) * q_dim)) + (h * hd));
        uint16_t * tmp_c = ((uint16_t *)(malloc((n_ctx * sizeof(uint16_t)))));
        for (int i = 0; (i < hd); (++i)) {
            for (size_t c = 0; (c < n_ctx); (++c)) {
                tmp_c[c] = p16_mul(probs[c], kh->seq[(c_start + c)]->v[i]);
            }
            out_h[i] = p16_sum_n(tmp_c, n_ctx);
        }
        free(tmp_c);
        free(scores);
        free(probs);
    }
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
    for (size_t i = i0; (i < i1); (++i)) {
        pd[i] = p16_mul(p16_add(pa[i], pb[i]), inv_sq2);
    }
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
static inline struct ggml_tensor * ptlf_graph_ple_precompute(struct ggml_context * ctx, ptlf_packed_model_t * pm, struct ggml_tensor * x0, struct ggml_tensor * t_tokens) {
    struct ggml_tensor * proj = ptlf_graph_native_gemm(ctx, (&pm->per_layer_model_proj_raw), x0);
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
    return ptlf_graph_tanh_p16(ctx, ptlf_graph_native_gemm(ctx, (&ly->altup_router_raw), r_in));
}
static inline struct ggml_tensor * ptlf_graph_altup_predict(struct ggml_context * ctx, ptlf_packed_model_t * pm, ptlf_packed_layer_t * ly, struct ggml_tensor * streams, int32_t n_tok) {
    struct ggml_tensor * act = ggml_view_2d(ctx, streams, pm->n_embd, n_tok, streams->nb[1], ((((size_t)(pm->i_altup_act)) * ((size_t)(n_tok))) * streams->nb[1]));
    struct ggml_tensor * mod = ptlf_graph_altup_router_modalities(ctx, pm, ly, act);
    struct ggml_tensor * coefs = ptlf_graph_native_gemm(ctx, (&ly->altup_predict_coef_raw), mod);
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
            uint16_t innov = p16_sub(ac_t[c], pr_act[c]);
            out_s[c] = p16_add(pr_s[c], p16_mul(innov, coef));
        }
    }
}
static inline struct ggml_tensor * ptlf_graph_altup_correct(struct ggml_context * ctx, ptlf_packed_model_t * pm, ptlf_packed_layer_t * ly, struct ggml_tensor * preds, struct ggml_tensor * activated) {
    struct ggml_tensor * mod = ptlf_graph_altup_router_modalities(ctx, pm, ly, activated);
    struct ggml_tensor * coefs = ptlf_graph_add_one_p16(ctx, ptlf_graph_native_gemm(ctx, (&ly->altup_correct_coef_raw), mod));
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
        if ((s == 0)) {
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
    struct ggml_tensor * h = ptlf_graph_native_gemm(ctx, (&ly->laurel_l_raw), x_norm);
    h = ptlf_graph_native_gemm(ctx, (&ly->laurel_r_raw), h);
    if (ly->laurel_post_norm) {
        ly->laurel_post_norm_args.n_cols = ((size_t)(pm->n_embd));
        ly->laurel_post_norm_args.eps = pm->eps_p16;
        ly->laurel_post_norm_args.gamma = ly->laurel_post_norm;
        h = ptlf_graph_rmsnorm_p16(ctx, h, (&ly->laurel_post_norm_args));
    }
    return ptlf_graph_add(ctx, h, x_norm);
}
// Fused single-pass Gate + Up + SwiGLU/GeGLU over shared x_m7 (ptlf_graph_ffn.v: ffn_glu_fused_eq)
static inline void ptlf_graph_ffn_glu_fused_op(struct ggml_tensor * dst, const struct ggml_tensor * shape, const struct ggml_tensor * x_m7, const struct ggml_tensor * s_rms_t, int ith, int nth, void * userdata) {
    ((void)(shape));
    const ptlf_packed_layer_t * ly = ((const ptlf_packed_layer_t *)(userdata));
    const ptlf_quant_tensor_t * Wg = (&ly->w_gate);
    const ptlf_quant_tensor_t * Wu = (&ly->w_up);
    const int use_geglu = ly->use_geglu;
    const int64_t n_rows = ((int64_t)(Wg->n_rows));
    const int64_t n_tokens = x_m7->ne[1];
    const size_t nb = Wg->n_blocks_per_row;
    const size_t nb_pow2 = (Wg->nb_pow2 ? Wg->nb_pow2 : ptlf_nb_pow2(nb, NULL));
    const int is_u4_g = ((Wg->wblks == NULL) && ((Wg->qs_i8 == NULL) && ((Wg->wblks4 != NULL) || (Wg->blocks4 != NULL))));
    const int is_u4_u = ((Wu->wblks == NULL) && ((Wu->qs_i8 == NULL) && ((Wu->wblks4 != NULL) || (Wu->blocks4 != NULL))));
    const size_t stride = ptlf_m7_packed_stride(Wg->n_cols);
    const uint16_t * s_rms = ((const uint16_t *)(s_rms_t->data));
    const int32_t * mant = p16_mant_table();
    const uint16_t had5_scale = 16470;
#if defined(PTLF_HAVE_CUDA)
    if ((((!is_u4_g) && (!is_u4_u)) && ((Wg->qs_i8 != NULL) && ((Wu->qs_i8 != NULL) && ptlf_cuda_enabled())))) {
        if ((ith > 0)) {
            return;
        }
        const size_t nt_sz = ((size_t)(n_tokens));
        const size_t nr_sz = ((size_t)(n_rows));
        int8_t * x_i8_cu = ((int8_t *)(malloc(((nt_sz * nb) * 32))));
        uint16_t * x_sc_cu = ((uint16_t *)(malloc(((nt_sz * nb) * sizeof(uint16_t)))));
        uint16_t * g_cu = ((uint16_t *)(malloc(((nt_sz * nr_sz) * sizeof(uint16_t)))));
        uint16_t * u_cu = ((uint16_t *)(malloc(((nt_sz * nr_sz) * sizeof(uint16_t)))));
        if ((x_i8_cu && (x_sc_cu && (g_cu && u_cu)))) {
            for (size_t tc = 0; (tc < nt_sz); (++tc)) {
                const uint8_t * base_c = (((const uint8_t *)(x_m7->data)) + (tc * stride));
                const uint8_t * xu_c = ptlf_m7_tok_u8(base_c, nb);
                const uint16_t * xs_c = ptlf_m7_tok_scales(base_c, nb);
                int8_t * di_c = (x_i8_cu + ((tc * nb) * 32));
                for (size_t ic = 0; (ic < (nb * 32)); (++ic)) {
                    di_c[ic] = ((int8_t)((xu_c[ic] ^ 128u)));
                }
                memcpy((x_sc_cu + (tc * nb)), xs_c, (nb * sizeof(uint16_t)));
            }
            int ok_g = ptlf_cuda_m_gemm_run(g_cu, Wg->qs_i8, Wg->scales, Wg->row_scales, x_i8_cu, x_sc_cu, Wg->s_T, had5_scale, ((uint32_t)(n_rows)), ((uint32_t)(n_tokens)), ((uint32_t)(nb)));
            int ok_u = (ok_g ? ptlf_cuda_m_gemm_run(u_cu, Wu->qs_i8, Wu->scales, Wu->row_scales, x_i8_cu, x_sc_cu, Wu->s_T, had5_scale, ((uint32_t)(n_rows)), ((uint32_t)(n_tokens)), ((uint32_t)(nb))) : 0);
            if ((ok_g && ok_u)) {
                for (size_t tc = 0; (tc < nt_sz); (++tc)) {
                    const uint16_t sr_c = (s_rms ? s_rms[tc] : PTLF_ONE16);
                    uint16_t * drow_c = (((uint16_t *)(dst->data)) + (tc * nr_sz));
                    const uint16_t * grow_c = (g_cu + (tc * nr_sz));
                    const uint16_t * urow_c = (u_cu + (tc * nr_sz));
                    for (size_t rc = 0; (rc < nr_sz); (++rc)) {
                        uint16_t gv = (s_rms ? p16_mul(sr_c, grow_c[rc]) : grow_c[rc]);
                        uint16_t uv = (s_rms ? p16_mul(sr_c, urow_c[rc]) : urow_c[rc]);
                        drow_c[rc] = (use_geglu ? p16_geglu(gv, uv) : p16_swiglu(gv, uv));
                    }
                }
                free(x_i8_cu);
                free(x_sc_cu);
                free(g_cu);
                free(u_cu);
                return;
            }
        }
        free(x_i8_cu);
        free(x_sc_cu);
        free(g_cu);
        free(u_cu);
    }
#endif
    const int64_t r0 = ((n_rows * ith) / nth);
    const int64_t r1 = ((n_rows * (ith + 1)) / nth);
    int64_t r = r0;
    for (; ((r + 4) <= r1); r += 4) {
        uint16_t sg_eff4[4];
        uint16_t su_eff4[4];
        for (int ri = 0; (ri < 4); (++ri)) {
            const size_t rr = ((size_t)((r + ri)));
            sg_eff4[ri] = p16_mul(p16_mul(Wg->s_T, Wg->row_scales[rr]), had5_scale);
            su_eff4[ri] = p16_mul(p16_mul(Wu->s_T, Wu->row_scales[rr]), had5_scale);
        }
        int64_t t = 0;
        for (; ((t + 4) <= n_tokens); t += 4) {
            const uint8_t * xu8[4];
            const uint16_t * xsc[4];
            const uint8_t * hxu8[4];
            const uint16_t * hxsc[4];
            ptlf_acc4_t acc_g[4];
            ptlf_acc4_t acc_u[4];
            for (int ti = 0; (ti < 4); (++ti)) {
                uint8_t * base = (((uint8_t *)(x_m7->data)) + (((size_t)((t + ti))) * stride));
                xu8[ti] = ptlf_m7_tok_u8(base, nb);
                xsc[ti] = ptlf_m7_tok_scales(base, nb);
                hxu8[ti] = ptlf_m7_tok_hxu8(base, nb);
                hxsc[ti] = ptlf_m7_tok_hxscales(base, nb, nb_pow2);
                ptlf_acc4_init((&acc_g[ti]));
                ptlf_acc4_init((&acc_u[ti]));
            }
            if (((Wg->wblks != NULL) && (Wu->wblks != NULL))) {
                const ptlf_wblk_i8_t * wg0 = (Wg->wblks + (((size_t)(r)) * nb));
                const ptlf_wblk_i8_t * wg1 = (wg0 + nb);
                const ptlf_wblk_i8_t * wg2 = (wg1 + nb);
                const ptlf_wblk_i8_t * wg3 = (wg2 + nb);
                const ptlf_wblk_i8_t * wu0 = (Wu->wblks + (((size_t)(r)) * nb));
                const ptlf_wblk_i8_t * wu1 = (wu0 + nb);
                const ptlf_wblk_i8_t * wu2 = (wu1 + nb);
                const ptlf_wblk_i8_t * wu3 = (wu2 + nb);
                for (size_t b = 0; (b < nb); (++b)) {
                    for (int ti = 0; (ti < 4); (++ti)) {
                        const uint16_t xst = xsc[ti][b];
                        if ((xst == 0)) {
                            continue;
                        }
                        const uint8_t * xp = (xu8[ti] + (b * 32));
                        int32_t dotg[4];
                        int32_t dotu[4];
                        ptlf_dot32_u8_i8_x4(dotg, xp, wg0[b].qs, wg1[b].qs, wg2[b].qs, wg3[b].qs, wg0[b].qsum, wg1[b].qsum, wg2[b].qsum, wg3[b].qsum);
                        ptlf_acc4_merge_dots((&acc_g[ti]), dotg, wg0[b].scale, wg1[b].scale, wg2[b].scale, wg3[b].scale, xst);
                        ptlf_dot32_u8_i8_x4(dotu, xp, wu0[b].qs, wu1[b].qs, wu2[b].qs, wu3[b].qs, wu0[b].qsum, wu1[b].qsum, wu2[b].qsum, wu3[b].qsum);
                        ptlf_acc4_merge_dots((&acc_u[ti]), dotu, wu0[b].scale, wu1[b].scale, wu2[b].scale, wu3[b].scale, xst);
                    }
                }
            } else {
                if (((Wg->wblks4 != NULL) && (Wu->wblks4 != NULL))) {
                    const ptlf_wblk_u4_t * wg0 = (Wg->wblks4 + (((size_t)(r)) * nb));
                    const ptlf_wblk_u4_t * wg1 = (wg0 + nb);
                    const ptlf_wblk_u4_t * wg2 = (wg1 + nb);
                    const ptlf_wblk_u4_t * wg3 = (wg2 + nb);
                    const ptlf_wblk_u4_t * wu0 = (Wu->wblks4 + (((size_t)(r)) * nb));
                    const ptlf_wblk_u4_t * wu1 = (wu0 + nb);
                    const ptlf_wblk_u4_t * wu2 = (wu1 + nb);
                    const ptlf_wblk_u4_t * wu3 = (wu2 + nb);
                    for (size_t b = 0; (b < nb); (++b)) {
                        int8_t wtmp_g[4][32];
                        int8_t wtmp_u[4][32];
                        ptlf_unpack_u4_block_i8(wtmp_g[0], Wg->bpw, wg0[b].qs);
                        ptlf_unpack_u4_block_i8(wtmp_g[1], Wg->bpw, wg1[b].qs);
                        ptlf_unpack_u4_block_i8(wtmp_g[2], Wg->bpw, wg2[b].qs);
                        ptlf_unpack_u4_block_i8(wtmp_g[3], Wg->bpw, wg3[b].qs);
                        ptlf_unpack_u4_block_i8(wtmp_u[0], Wu->bpw, wu0[b].qs);
                        ptlf_unpack_u4_block_i8(wtmp_u[1], Wu->bpw, wu1[b].qs);
                        ptlf_unpack_u4_block_i8(wtmp_u[2], Wu->bpw, wu2[b].qs);
                        ptlf_unpack_u4_block_i8(wtmp_u[3], Wu->bpw, wu3[b].qs);
                        for (int ti = 0; (ti < 4); (++ti)) {
                            const uint16_t xst = xsc[ti][b];
                            if ((xst == 0)) {
                                continue;
                            }
                            const uint8_t * xp = (xu8[ti] + (b * 32));
                            int32_t dotg[4];
                            int32_t dotu[4];
                            ptlf_dot32_u8_i8_x4(dotg, xp, wtmp_g[0], wtmp_g[1], wtmp_g[2], wtmp_g[3], wg0[b].qsum, wg1[b].qsum, wg2[b].qsum, wg3[b].qsum);
                            ptlf_acc4_merge_dots((&acc_g[ti]), dotg, wg0[b].scale, wg1[b].scale, wg2[b].scale, wg3[b].scale, xst);
                            ptlf_dot32_u8_i8_x4(dotu, xp, wtmp_u[0], wtmp_u[1], wtmp_u[2], wtmp_u[3], wu0[b].qsum, wu1[b].qsum, wu2[b].qsum, wu3[b].qsum);
                            ptlf_acc4_merge_dots((&acc_u[ti]), dotu, wu0[b].scale, wu1[b].scale, wu2[b].scale, wu3[b].scale, xst);
                        }
                    }
                } else {
                    for (size_t b = 0; (b < nb); (++b)) {
                        int8_t wtmp_g[4][32];
                        int8_t wtmp_u[4][32];
                        const int8_t * wpg[4];
                        const int8_t * wpu[4];
                        for (int ri = 0; (ri < 4); (++ri)) {
                            const size_t rr = ((size_t)((r + ri)));
                            if (is_u4_g) {
                                ptlf_unpack_u4_block_i8(wtmp_g[ri], Wg->bpw, (Wg->blocks4 + (rr * nb))[b].qs);
                                wpg[ri] = wtmp_g[ri];
                            } else {
                                wpg[ri] = ((Wg->qs_i8 + ((rr * nb) * 32)) + (b * 32));
                            }
                            if (is_u4_u) {
                                ptlf_unpack_u4_block_i8(wtmp_u[ri], Wu->bpw, (Wu->blocks4 + (rr * nb))[b].qs);
                                wpu[ri] = wtmp_u[ri];
                            } else {
                                wpu[ri] = ((Wu->qs_i8 + ((rr * nb) * 32)) + (b * 32));
                            }
                        }
                        const size_t rb0 = ((((size_t)(r)) * nb) + b);
                        for (int ti = 0; (ti < 4); (++ti)) {
                            const uint16_t xst = xsc[ti][b];
                            if ((xst == 0)) {
                                continue;
                            }
                            const uint8_t * xp = (xu8[ti] + (b * 32));
                            int32_t dotg[4];
                            int32_t dotu[4];
                            ptlf_dot32_u8_i8_x4(dotg, xp, wpg[0], wpg[1], wpg[2], wpg[3], Wg->qsums[rb0], Wg->qsums[(rb0 + nb)], Wg->qsums[(rb0 + (2 * nb))], Wg->qsums[(rb0 + (3 * nb))]);
                            ptlf_acc4_merge_dots((&acc_g[ti]), dotg, Wg->scales[rb0], Wg->scales[(rb0 + nb)], Wg->scales[(rb0 + (2 * nb))], Wg->scales[(rb0 + (3 * nb))], xst);
                            ptlf_dot32_u8_i8_x4(dotu, xp, wpu[0], wpu[1], wpu[2], wpu[3], Wu->qsums[rb0], Wu->qsums[(rb0 + nb)], Wu->qsums[(rb0 + (2 * nb))], Wu->qsums[(rb0 + (3 * nb))]);
                            ptlf_acc4_merge_dots((&acc_u[ti]), dotu, Wu->scales[rb0], Wu->scales[(rb0 + nb)], Wu->scales[(rb0 + (2 * nb))], Wu->scales[(rb0 + (3 * nb))], xst);
                        }
                    }
                }
            }
            for (int ti = 0; (ti < 4); (++ti)) {
                if (Wg->corr_i8) {
                    for (int ri = 0; (ri < 4); (++ri)) {
                        ptlf_acc4_add_corr_row((&acc_g[ti]), ri, Wg, ((size_t)((r + ri))), hxu8[ti], hxsc[ti]);
                    }
                }
                if (Wu->corr_i8) {
                    for (int ri = 0; (ri < 4); (++ri)) {
                        ptlf_acc4_add_corr_row((&acc_u[ti]), ri, Wu, ((size_t)((r + ri))), hxu8[ti], hxsc[ti]);
                    }
                }
                uint16_t og4[4];
                uint16_t ou4[4];
                ptlf_acc4_finish(og4, (&acc_g[ti]));
                ptlf_acc4_finish(ou4, (&acc_u[ti]));
                for (int ri = 0; (ri < 4); (++ri)) {
                    uint16_t g_val = p16_mul(sg_eff4[ri], og4[ri]);
                    uint16_t u_val = p16_mul(su_eff4[ri], ou4[ri]);
                    if (s_rms) {
                        g_val = p16_mul(s_rms[(t + ti)], g_val);
                        u_val = p16_mul(s_rms[(t + ti)], u_val);
                    }
                    ((uint16_t *)(dst->data))[((((size_t)((t + ti))) * n_rows) + ((size_t)((r + ri))))] = (use_geglu ? p16_geglu(g_val, u_val) : p16_swiglu(g_val, u_val));
                }
            }
        }
        for (; (t < n_tokens); (++t)) {
            uint8_t * base = (((uint8_t *)(x_m7->data)) + (((size_t)(t)) * stride));
            const uint8_t * xu8 = ptlf_m7_tok_u8(base, nb);
            const uint16_t * xsc = ptlf_m7_tok_scales(base, nb);
            const uint8_t * hxu8 = ptlf_m7_tok_hxu8(base, nb);
            const uint16_t * hxsc = ptlf_m7_tok_hxscales(base, nb, nb_pow2);
            ptlf_acc4_t acc_g;
            ptlf_acc4_t acc_u;
            ptlf_acc4_init((&acc_g));
            ptlf_acc4_init((&acc_u));
            if (((Wg->wblks != NULL) && (Wu->wblks != NULL))) {
                const ptlf_wblk_i8_t * wg0 = (Wg->wblks + (((size_t)(r)) * nb));
                const ptlf_wblk_i8_t * wg1 = (wg0 + nb);
                const ptlf_wblk_i8_t * wg2 = (wg1 + nb);
                const ptlf_wblk_i8_t * wg3 = (wg2 + nb);
                const ptlf_wblk_i8_t * wu0 = (Wu->wblks + (((size_t)(r)) * nb));
                const ptlf_wblk_i8_t * wu1 = (wu0 + nb);
                const ptlf_wblk_i8_t * wu2 = (wu1 + nb);
                const ptlf_wblk_i8_t * wu3 = (wu2 + nb);
                for (size_t b = 0; (b < nb); (++b)) {
                    const uint16_t xs = xsc[b];
                    if ((xs == 0)) {
                        continue;
                    }
                    const uint8_t * xp = (xu8 + (b * 32));
                    int32_t dotg[4];
                    int32_t dotu[4];
                    ptlf_dot32_u8_i8_x4(dotg, xp, wg0[b].qs, wg1[b].qs, wg2[b].qs, wg3[b].qs, wg0[b].qsum, wg1[b].qsum, wg2[b].qsum, wg3[b].qsum);
                    ptlf_acc4_merge_dots((&acc_g), dotg, wg0[b].scale, wg1[b].scale, wg2[b].scale, wg3[b].scale, xs);
                    ptlf_dot32_u8_i8_x4(dotu, xp, wu0[b].qs, wu1[b].qs, wu2[b].qs, wu3[b].qs, wu0[b].qsum, wu1[b].qsum, wu2[b].qsum, wu3[b].qsum);
                    ptlf_acc4_merge_dots((&acc_u), dotu, wu0[b].scale, wu1[b].scale, wu2[b].scale, wu3[b].scale, xs);
                }
            } else {
                if (((Wg->wblks4 != NULL) && (Wu->wblks4 != NULL))) {
                    const ptlf_wblk_u4_t * wg0 = (Wg->wblks4 + (((size_t)(r)) * nb));
                    const ptlf_wblk_u4_t * wg1 = (wg0 + nb);
                    const ptlf_wblk_u4_t * wg2 = (wg1 + nb);
                    const ptlf_wblk_u4_t * wg3 = (wg2 + nb);
                    const ptlf_wblk_u4_t * wu0 = (Wu->wblks4 + (((size_t)(r)) * nb));
                    const ptlf_wblk_u4_t * wu1 = (wu0 + nb);
                    const ptlf_wblk_u4_t * wu2 = (wu1 + nb);
                    const ptlf_wblk_u4_t * wu3 = (wu2 + nb);
                    for (size_t b = 0; (b < nb); (++b)) {
                        const uint16_t xs = xsc[b];
                        if ((xs == 0)) {
                            continue;
                        }
                        const uint8_t * xp = (xu8 + (b * 32));
                        int8_t wtmp_g[4][32];
                        int8_t wtmp_u[4][32];
                        ptlf_unpack_u4_block_i8(wtmp_g[0], Wg->bpw, wg0[b].qs);
                        ptlf_unpack_u4_block_i8(wtmp_g[1], Wg->bpw, wg1[b].qs);
                        ptlf_unpack_u4_block_i8(wtmp_g[2], Wg->bpw, wg2[b].qs);
                        ptlf_unpack_u4_block_i8(wtmp_g[3], Wg->bpw, wg3[b].qs);
                        ptlf_unpack_u4_block_i8(wtmp_u[0], Wu->bpw, wu0[b].qs);
                        ptlf_unpack_u4_block_i8(wtmp_u[1], Wu->bpw, wu1[b].qs);
                        ptlf_unpack_u4_block_i8(wtmp_u[2], Wu->bpw, wu2[b].qs);
                        ptlf_unpack_u4_block_i8(wtmp_u[3], Wu->bpw, wu3[b].qs);
                        int32_t dotg[4];
                        int32_t dotu[4];
                        ptlf_dot32_u8_i8_x4(dotg, xp, wtmp_g[0], wtmp_g[1], wtmp_g[2], wtmp_g[3], wg0[b].qsum, wg1[b].qsum, wg2[b].qsum, wg3[b].qsum);
                        ptlf_acc4_merge_dots((&acc_g), dotg, wg0[b].scale, wg1[b].scale, wg2[b].scale, wg3[b].scale, xs);
                        ptlf_dot32_u8_i8_x4(dotu, xp, wtmp_u[0], wtmp_u[1], wtmp_u[2], wtmp_u[3], wu0[b].qsum, wu1[b].qsum, wu2[b].qsum, wu3[b].qsum);
                        ptlf_acc4_merge_dots((&acc_u), dotu, wu0[b].scale, wu1[b].scale, wu2[b].scale, wu3[b].scale, xs);
                    }
                } else {
                    for (size_t b = 0; (b < nb); (++b)) {
                        const uint16_t xs = xsc[b];
                        if ((xs == 0)) {
                            continue;
                        }
                        const uint8_t * xp = (xu8 + (b * 32));
                        int8_t wtmp_g[4][32];
                        int8_t wtmp_u[4][32];
                        const int8_t * wpg[4];
                        const int8_t * wpu[4];
                        for (int ri = 0; (ri < 4); (++ri)) {
                            const size_t rr = ((size_t)((r + ri)));
                            if (is_u4_g) {
                                ptlf_unpack_u4_block_i8(wtmp_g[ri], Wg->bpw, (Wg->blocks4 + (rr * nb))[b].qs);
                                wpg[ri] = wtmp_g[ri];
                            } else {
                                wpg[ri] = ((Wg->qs_i8 + ((rr * nb) * 32)) + (b * 32));
                            }
                            if (is_u4_u) {
                                ptlf_unpack_u4_block_i8(wtmp_u[ri], Wu->bpw, (Wu->blocks4 + (rr * nb))[b].qs);
                                wpu[ri] = wtmp_u[ri];
                            } else {
                                wpu[ri] = ((Wu->qs_i8 + ((rr * nb) * 32)) + (b * 32));
                            }
                        }
                        const size_t rb0 = ((((size_t)(r)) * nb) + b);
                        int32_t dotg[4];
                        int32_t dotu[4];
                        ptlf_dot32_u8_i8_x4(dotg, xp, wpg[0], wpg[1], wpg[2], wpg[3], Wg->qsums[rb0], Wg->qsums[(rb0 + nb)], Wg->qsums[(rb0 + (2 * nb))], Wg->qsums[(rb0 + (3 * nb))]);
                        ptlf_acc4_merge_dots((&acc_g), dotg, Wg->scales[rb0], Wg->scales[(rb0 + nb)], Wg->scales[(rb0 + (2 * nb))], Wg->scales[(rb0 + (3 * nb))], xs);
                        ptlf_dot32_u8_i8_x4(dotu, xp, wpu[0], wpu[1], wpu[2], wpu[3], Wu->qsums[rb0], Wu->qsums[(rb0 + nb)], Wu->qsums[(rb0 + (2 * nb))], Wu->qsums[(rb0 + (3 * nb))]);
                        ptlf_acc4_merge_dots((&acc_u), dotu, Wu->scales[rb0], Wu->scales[(rb0 + nb)], Wu->scales[(rb0 + (2 * nb))], Wu->scales[(rb0 + (3 * nb))], xs);
                    }
                }
            }
            if (Wg->corr_i8) {
                for (int ri = 0; (ri < 4); (++ri)) {
                    ptlf_acc4_add_corr_row((&acc_g), ri, Wg, ((size_t)((r + ri))), hxu8, hxsc);
                }
            }
            if (Wu->corr_i8) {
                for (int ri = 0; (ri < 4); (++ri)) {
                    ptlf_acc4_add_corr_row((&acc_u), ri, Wu, ((size_t)((r + ri))), hxu8, hxsc);
                }
            }
            uint16_t og4[4];
            uint16_t ou4[4];
            ptlf_acc4_finish(og4, (&acc_g));
            ptlf_acc4_finish(ou4, (&acc_u));
            for (int ri = 0; (ri < 4); (++ri)) {
                uint16_t g_val = p16_mul(sg_eff4[ri], og4[ri]);
                uint16_t u_val = p16_mul(su_eff4[ri], ou4[ri]);
                if (s_rms) {
                    g_val = p16_mul(s_rms[t], g_val);
                    u_val = p16_mul(s_rms[t], u_val);
                }
                ((uint16_t *)(dst->data))[((((size_t)(t)) * n_rows) + ((size_t)((r + ri))))] = (use_geglu ? p16_geglu(g_val, u_val) : p16_swiglu(g_val, u_val));
            }
        }
    }
    for (; (r < r1); (++r)) {
        const int8_t * wgi8 = (Wg->qs_i8 ? (Wg->qs_i8 + ((((size_t)(r)) * nb) * 32)) : NULL);
        const int8_t * wui8 = (Wu->qs_i8 ? (Wu->qs_i8 + ((((size_t)(r)) * nb) * 32)) : NULL);
        const ptlf_m32_block4_t * wgb4 = (Wg->blocks4 ? (Wg->blocks4 + (((size_t)(r)) * nb)) : NULL);
        const ptlf_m32_block4_t * wub4 = (Wu->blocks4 ? (Wu->blocks4 + (((size_t)(r)) * nb)) : NULL);
        const uint16_t * wgsc = (Wg->scales ? (Wg->scales + (((size_t)(r)) * nb)) : NULL);
        const uint16_t * wusc = (Wu->scales ? (Wu->scales + (((size_t)(r)) * nb)) : NULL);
        const int16_t * wgqs = (Wg->qsums ? (Wg->qsums + (((size_t)(r)) * nb)) : NULL);
        const int16_t * wuqs = (Wu->qsums ? (Wu->qsums + (((size_t)(r)) * nb)) : NULL);
        const uint16_t sg_eff = p16_mul(p16_mul(Wg->s_T, Wg->row_scales[r]), had5_scale);
        const uint16_t su_eff = p16_mul(p16_mul(Wu->s_T, Wu->row_scales[r]), had5_scale);
        int64_t t = 0;
        for (; ((t + 4) <= n_tokens); t += 4) {
            const uint8_t * xu8[4];
            const uint16_t * xsc[4];
            const uint8_t * hxu8[4];
            const uint16_t * hxsc[4];
            ptlf_bucket_acc_t bag[4];
            ptlf_bucket_acc_t bau[4];
            for (int ti = 0; (ti < 4); (++ti)) {
                uint8_t * base = (((uint8_t *)(x_m7->data)) + (((size_t)((t + ti))) * stride));
                xu8[ti] = ptlf_m7_tok_u8(base, nb);
                xsc[ti] = ptlf_m7_tok_scales(base, nb);
                hxu8[ti] = ptlf_m7_tok_hxu8(base, nb);
                hxsc[ti] = ptlf_m7_tok_hxscales(base, nb, nb_pow2);
                ptlf_bucket_init((&bag[ti]));
                ptlf_bucket_init((&bau[ti]));
            }
            if (((Wg->wblks != NULL) && (Wu->wblks != NULL))) {
                const ptlf_wblk_i8_t * wbg = (Wg->wblks + (((size_t)(r)) * nb));
                const ptlf_wblk_i8_t * wbu = (Wu->wblks + (((size_t)(r)) * nb));
                for (size_t b = 0; (b < nb); (++b)) {
                    const int8_t * wpg = wbg[b].qs;
                    const int8_t * wpu = wbu[b].qs;
                    const int16_t qg = wbg[b].qsum;
                    const int16_t qu = wbu[b].qsum;
                    const uint16_t sg = wbg[b].scale;
                    const uint16_t su = wbu[b].scale;
                    for (int ti = 0; (ti < 4); (++ti)) {
                        const uint16_t xst = xsc[ti][b];
                        if ((xst == 0)) {
                            continue;
                        }
                        int32_t dot2[2];
                        ptlf_dot32_u8_i8_x2(dot2, (xu8[ti] + (b * 32)), wpg, wpu, qg, qu);
                        ptlf_bucket_add((&bag[ti]), dot2[0], sg, xst, mant);
                        ptlf_bucket_add((&bau[ti]), dot2[1], su, xst, mant);
                    }
                }
            } else {
                if (((Wg->wblks4 != NULL) && (Wu->wblks4 != NULL))) {
                    const ptlf_wblk_u4_t * w4g = (Wg->wblks4 + (((size_t)(r)) * nb));
                    const ptlf_wblk_u4_t * w4u = (Wu->wblks4 + (((size_t)(r)) * nb));
                    for (size_t b = 0; (b < nb); (++b)) {
                        int8_t wtmp_g[32];
                        int8_t wtmp_u[32];
                        ptlf_unpack_u4_block_i8(wtmp_g, Wg->bpw, w4g[b].qs);
                        ptlf_unpack_u4_block_i8(wtmp_u, Wu->bpw, w4u[b].qs);
                        const int16_t qg = w4g[b].qsum;
                        const int16_t qu = w4u[b].qsum;
                        const uint16_t sg = w4g[b].scale;
                        const uint16_t su = w4u[b].scale;
                        for (int ti = 0; (ti < 4); (++ti)) {
                            const uint16_t xst = xsc[ti][b];
                            if ((xst == 0)) {
                                continue;
                            }
                            int32_t dot2[2];
                            ptlf_dot32_u8_i8_x2(dot2, (xu8[ti] + (b * 32)), wtmp_g, wtmp_u, qg, qu);
                            ptlf_bucket_add((&bag[ti]), dot2[0], sg, xst, mant);
                            ptlf_bucket_add((&bau[ti]), dot2[1], su, xst, mant);
                        }
                    }
                } else {
                    for (size_t b = 0; (b < nb); (++b)) {
                        int8_t wtmp_g[32];
                        int8_t wtmp_u[32];
                        const int8_t * wpg = NULL;
                        const int8_t * wpu = NULL;
                        if (is_u4_g) {
                            ptlf_unpack_u4_block_i8(wtmp_g, Wg->bpw, wgb4[b].qs);
                            wpg = wtmp_g;
                        } else {
                            wpg = (wgi8 + (b * 32));
                        }
                        if (is_u4_u) {
                            ptlf_unpack_u4_block_i8(wtmp_u, Wu->bpw, wub4[b].qs);
                            wpu = wtmp_u;
                        } else {
                            wpu = (wui8 + (b * 32));
                        }
                        for (int ti = 0; (ti < 4); (++ti)) {
                            const uint16_t xst = xsc[ti][b];
                            if ((xst == 0)) {
                                continue;
                            }
                            int32_t dot2[2];
                            ptlf_dot32_u8_i8_x2(dot2, (xu8[ti] + (b * 32)), wpg, wpu, wgqs[b], wuqs[b]);
                            ptlf_bucket_add((&bag[ti]), dot2[0], wgsc[b], xst, mant);
                            ptlf_bucket_add((&bau[ti]), dot2[1], wusc[b], xst, mant);
                        }
                    }
                }
            }
            for (int ti = 0; (ti < 4); (++ti)) {
                ptlf_bucket_add_corr_row((&bag[ti]), Wg, ((size_t)(r)), hxu8[ti], hxsc[ti], mant);
                ptlf_bucket_add_corr_row((&bau[ti]), Wu, ((size_t)(r)), hxu8[ti], hxsc[ti], mant);
                uint16_t g_val = p16_mul(sg_eff, ptlf_bucket_finish((&bag[ti])));
                uint16_t u_val = p16_mul(su_eff, ptlf_bucket_finish((&bau[ti])));
                if (s_rms) {
                    g_val = p16_mul(s_rms[(t + ti)], g_val);
                    u_val = p16_mul(s_rms[(t + ti)], u_val);
                }
                ((uint16_t *)(dst->data))[((((size_t)((t + ti))) * n_rows) + ((size_t)(r)))] = (use_geglu ? p16_geglu(g_val, u_val) : p16_swiglu(g_val, u_val));
            }
        }
        for (; (t < n_tokens); (++t)) {
            uint8_t * base = (((uint8_t *)(x_m7->data)) + (((size_t)(t)) * stride));
            const uint8_t * xu8 = ptlf_m7_tok_u8(base, nb);
            const uint16_t * xsc = ptlf_m7_tok_scales(base, nb);
            const uint8_t * hxu8 = ptlf_m7_tok_hxu8(base, nb);
            const uint16_t * hxsc = ptlf_m7_tok_hxscales(base, nb, nb_pow2);
            ptlf_bucket_acc_t bag;
            ptlf_bucket_acc_t bau;
            ptlf_bucket_init((&bag));
            ptlf_bucket_init((&bau));
            if (((Wg->wblks != NULL) && (Wu->wblks != NULL))) {
                const ptlf_wblk_i8_t * wbg = (Wg->wblks + (((size_t)(r)) * nb));
                const ptlf_wblk_i8_t * wbu = (Wu->wblks + (((size_t)(r)) * nb));
                for (size_t b = 0; (b < nb); (++b)) {
                    const uint16_t xs = xsc[b];
                    if ((xs == 0)) {
                        continue;
                    }
                    const uint8_t * xp = (xu8 + (b * 32));
                    int32_t dot2[2];
                    ptlf_dot32_u8_i8_x2(dot2, xp, wbg[b].qs, wbu[b].qs, wbg[b].qsum, wbu[b].qsum);
                    ptlf_bucket_add((&bag), dot2[0], wbg[b].scale, xs, mant);
                    ptlf_bucket_add((&bau), dot2[1], wbu[b].scale, xs, mant);
                }
            } else {
                if (((Wg->wblks4 != NULL) && (Wu->wblks4 != NULL))) {
                    const ptlf_wblk_u4_t * w4g = (Wg->wblks4 + (((size_t)(r)) * nb));
                    const ptlf_wblk_u4_t * w4u = (Wu->wblks4 + (((size_t)(r)) * nb));
                    for (size_t b = 0; (b < nb); (++b)) {
                        const uint16_t xs = xsc[b];
                        if ((xs == 0)) {
                            continue;
                        }
                        const uint8_t * xp = (xu8 + (b * 32));
                        int8_t wtmp_g[32];
                        int8_t wtmp_u[32];
                        ptlf_unpack_u4_block_i8(wtmp_g, Wg->bpw, w4g[b].qs);
                        ptlf_unpack_u4_block_i8(wtmp_u, Wu->bpw, w4u[b].qs);
                        int32_t dot2[2];
                        ptlf_dot32_u8_i8_x2(dot2, xp, wtmp_g, wtmp_u, w4g[b].qsum, w4u[b].qsum);
                        ptlf_bucket_add((&bag), dot2[0], w4g[b].scale, xs, mant);
                        ptlf_bucket_add((&bau), dot2[1], w4u[b].scale, xs, mant);
                    }
                } else {
                    for (size_t b = 0; (b < nb); (++b)) {
                        const uint16_t xs = xsc[b];
                        if ((xs == 0)) {
                            continue;
                        }
                        const uint8_t * xp = (xu8 + (b * 32));
                        int8_t wtmp_g[32];
                        int8_t wtmp_u[32];
                        const int8_t * wpg = NULL;
                        const int8_t * wpu = NULL;
                        if (is_u4_g) {
                            ptlf_unpack_u4_block_i8(wtmp_g, Wg->bpw, wgb4[b].qs);
                            wpg = wtmp_g;
                        } else {
                            wpg = (wgi8 + (b * 32));
                        }
                        if (is_u4_u) {
                            ptlf_unpack_u4_block_i8(wtmp_u, Wu->bpw, wub4[b].qs);
                            wpu = wtmp_u;
                        } else {
                            wpu = (wui8 + (b * 32));
                        }
                        int32_t dot2[2];
                        ptlf_dot32_u8_i8_x2(dot2, xp, wpg, wpu, wgqs[b], wuqs[b]);
                        ptlf_bucket_add((&bag), dot2[0], wgsc[b], xs, mant);
                        ptlf_bucket_add((&bau), dot2[1], wusc[b], xs, mant);
                    }
                }
            }
            ptlf_bucket_add_corr_row((&bag), Wg, ((size_t)(r)), hxu8, hxsc, mant);
            ptlf_bucket_add_corr_row((&bau), Wu, ((size_t)(r)), hxu8, hxsc, mant);
            uint16_t g_val = p16_mul(sg_eff, ptlf_bucket_finish((&bag)));
            uint16_t u_val = p16_mul(su_eff, ptlf_bucket_finish((&bau)));
            if (s_rms) {
                g_val = p16_mul(s_rms[t], g_val);
                u_val = p16_mul(s_rms[t], u_val);
            }
            ((uint16_t *)(dst->data))[((((size_t)(t)) * n_rows) + ((size_t)(r)))] = (use_geglu ? p16_geglu(g_val, u_val) : p16_swiglu(g_val, u_val));
        }
    }
}
static inline struct ggml_tensor * ptlf_graph_ffn_glu_fused(struct ggml_context * ctx, ptlf_packed_layer_t * ly, struct ggml_tensor * x_m7, struct ggml_tensor * s_rms) {
    struct ggml_tensor * shape = ggml_new_tensor_2d(ctx, GGML_TYPE_PTLF16, ((int64_t)(ly->w_gate.n_rows)), x_m7->ne[1]);
    return ggml_map_custom3(ctx, shape, x_m7, s_rms, ptlf_graph_ffn_glu_fused_op, GGML_N_TASKS_MAX, ly);
}
// Single-pass block-contiguous QKV + bias projection over shared x_m7 (ptlf_graph_attn.v: qkv_fused_split_eq)
static inline void ptlf_graph_qkv_fused_op(struct ggml_tensor * dst, const struct ggml_tensor * shape, const struct ggml_tensor * x_m7, const struct ggml_tensor * s_rms_t, int ith, int nth, void * userdata) {
    ((void)(shape));
    const ptlf_packed_layer_t * ly = ((const ptlf_packed_layer_t *)(userdata));
    const int64_t nq = ((int64_t)(ly->wq.n_rows));
    const int64_t nk = ((int64_t)(ly->wk.n_rows));
    const int64_t nv = ((int64_t)(ly->wv.n_rows));
    const int64_t n_tot = ((nq + nk) + nv);
    const int64_t n_tokens = x_m7->ne[1];
    const uint16_t * s_rms = ((const uint16_t *)(s_rms_t->data));
    const int32_t * mant = p16_mant_table();
    const uint16_t had5_scale = 16470;
    const int64_t r0 = ((n_tot * ith) / nth);
    const int64_t r1 = ((n_tot * (ith + 1)) / nth);
    uint16_t * dst_q = ((uint16_t *)(dst->data));
    uint16_t * dst_k = (dst_q + (((size_t)(nq)) * ((size_t)(n_tokens))));
    uint16_t * dst_v = (dst_k + (((size_t)(nk)) * ((size_t)(n_tokens))));
#if defined(PTLF_HAVE_CUDA)
    if (((ly->wq.qs_i8 != NULL) && ((ly->wk.qs_i8 != NULL) && ((ly->wv.qs_i8 != NULL) && ptlf_cuda_enabled())))) {
        if ((ith > 0)) {
            return;
        }
        const size_t nb_c = ly->wq.n_blocks_per_row;
        const size_t stride_c = ptlf_m7_packed_stride(ly->wq.n_cols);
        const size_t nt_sz = ((size_t)(n_tokens));
        int8_t * x_i8_cu = ((int8_t *)(malloc(((nt_sz * nb_c) * 32))));
        uint16_t * x_sc_cu = ((uint16_t *)(malloc(((nt_sz * nb_c) * sizeof(uint16_t)))));
        if ((x_i8_cu && x_sc_cu)) {
            for (size_t tc = 0; (tc < nt_sz); (++tc)) {
                const uint8_t * base_c = (((const uint8_t *)(x_m7->data)) + (tc * stride_c));
                const uint8_t * xu_c = ptlf_m7_tok_u8(base_c, nb_c);
                const uint16_t * xs_c = ptlf_m7_tok_scales(base_c, nb_c);
                int8_t * di_c = (x_i8_cu + ((tc * nb_c) * 32));
                for (size_t ic = 0; (ic < (nb_c * 32)); (++ic)) {
                    di_c[ic] = ((int8_t)((xu_c[ic] ^ 128u)));
                }
                memcpy((x_sc_cu + (tc * nb_c)), xs_c, (nb_c * sizeof(uint16_t)));
            }
            int ok_q = ptlf_cuda_m_gemm_run(dst_q, ly->wq.qs_i8, ly->wq.scales, ly->wq.row_scales, x_i8_cu, x_sc_cu, ly->wq.s_T, had5_scale, ((uint32_t)(nq)), ((uint32_t)(n_tokens)), ((uint32_t)(nb_c)));
            int ok_k = (ok_q ? ptlf_cuda_m_gemm_run(dst_k, ly->wk.qs_i8, ly->wk.scales, ly->wk.row_scales, x_i8_cu, x_sc_cu, ly->wk.s_T, had5_scale, ((uint32_t)(nk)), ((uint32_t)(n_tokens)), ((uint32_t)(nb_c))) : 0);
            int ok_v = (ok_k ? ptlf_cuda_m_gemm_run(dst_v, ly->wv.qs_i8, ly->wv.scales, ly->wv.row_scales, x_i8_cu, x_sc_cu, ly->wv.s_T, had5_scale, ((uint32_t)(nv)), ((uint32_t)(n_tokens)), ((uint32_t)(nb_c))) : 0);
            free(x_i8_cu);
            free(x_sc_cu);
            if (ok_v) {
                for (size_t tc = 0; (tc < nt_sz); (++tc)) {
                    const uint16_t sr_c = (s_rms ? s_rms[tc] : PTLF_ONE16);
                    uint16_t * pq = (dst_q + (tc * ((size_t)(nq))));
                    uint16_t * pk = (dst_k + (tc * ((size_t)(nk))));
                    uint16_t * pv = (dst_v + (tc * ((size_t)(nv))));
                    for (size_t rc = 0; (rc < ((size_t)(nq))); (++rc)) {
                        uint16_t v = (s_rms ? p16_mul(sr_c, pq[rc]) : pq[rc]);
                        if (ly->bq) {
                            v = p16_add(v, ly->bq[rc]);
                        }
                        pq[rc] = v;
                    }
                    for (size_t rc = 0; (rc < ((size_t)(nk))); (++rc)) {
                        uint16_t v = (s_rms ? p16_mul(sr_c, pk[rc]) : pk[rc]);
                        if (ly->bk) {
                            v = p16_add(v, ly->bk[rc]);
                        }
                        pk[rc] = v;
                    }
                    for (size_t rc = 0; (rc < ((size_t)(nv))); (++rc)) {
                        uint16_t v = (s_rms ? p16_mul(sr_c, pv[rc]) : pv[rc]);
                        if (ly->bv) {
                            v = p16_add(v, ly->bv[rc]);
                        }
                        pv[rc] = v;
                    }
                }
                return;
            }
        }
        free(x_i8_cu);
        free(x_sc_cu);
    }
#endif
    int64_t rg = r0;
    for (; (rg < r1); ) {
        const ptlf_quant_tensor_t * W = NULL;
        const uint16_t * bias = NULL;
        uint16_t * out_base = NULL;
        size_t out_stride = 0;
        size_t lr = 0;
        if ((rg < nq)) {
            W = (&ly->wq);
            bias = ly->bq;
            out_base = dst_q;
            out_stride = ((size_t)(nq));
            lr = ((size_t)(rg));
        } else {
            if ((rg < (nq + nk))) {
                W = (&ly->wk);
                bias = ly->bk;
                out_base = dst_k;
                out_stride = ((size_t)(nk));
                lr = ((size_t)((rg - nq)));
            } else {
                W = (&ly->wv);
                bias = ly->bv;
                out_base = dst_v;
                out_stride = ((size_t)(nv));
                lr = ((size_t)((rg - (nq + nk))));
            }
        }
        const size_t nb = W->n_blocks_per_row;
        const size_t nb_pow2 = (W->nb_pow2 ? W->nb_pow2 : ptlf_nb_pow2(nb, NULL));
        const int is_u4 = ((W->wblks == NULL) && ((W->qs_i8 == NULL) && ((W->wblks4 != NULL) || (W->blocks4 != NULL))));
        const size_t stride = ptlf_m7_packed_stride(W->n_cols);
        if ((((rg + 4) <= r1) && ((lr + 4) <= W->n_rows))) {
            const int8_t * wi8[4];
            const ptlf_m32_block4_t * wb4[4];
            const uint16_t * wsc[4];
            const int16_t * wqs[4];
            uint16_t s_row_eff[4];
            for (int ri = 0; (ri < 4); (++ri)) {
                const size_t rr = (lr + ((size_t)(ri)));
                wi8[ri] = (W->qs_i8 ? (W->qs_i8 + ((rr * nb) * 32)) : NULL);
                wb4[ri] = (W->blocks4 ? (W->blocks4 + (rr * nb)) : NULL);
                wsc[ri] = (W->scales ? (W->scales + (rr * nb)) : NULL);
                wqs[ri] = (W->qsums ? (W->qsums + (rr * nb)) : NULL);
                s_row_eff[ri] = p16_mul(p16_mul(W->s_T, W->row_scales[rr]), had5_scale);
            }
            int64_t t = 0;
            for (; ((t + 4) <= n_tokens); t += 4) {
                const uint8_t * xu8[4];
                const uint16_t * xsc[4];
                const uint8_t * hxu8[4];
                const uint16_t * hxsc[4];
                ptlf_acc4_t acc[4];
                for (int ti = 0; (ti < 4); (++ti)) {
                    uint8_t * base = (((uint8_t *)(x_m7->data)) + (((size_t)((t + ti))) * stride));
                    xu8[ti] = ptlf_m7_tok_u8(base, nb);
                    xsc[ti] = ptlf_m7_tok_scales(base, nb);
                    hxu8[ti] = ptlf_m7_tok_hxu8(base, nb);
                    hxsc[ti] = ptlf_m7_tok_hxscales(base, nb, nb_pow2);
                    ptlf_acc4_init((&acc[ti]));
                }
                if (((!is_u4) && (W->wblks != NULL))) {
                    const ptlf_wblk_i8_t * wb0 = (W->wblks + (lr * nb));
                    const ptlf_wblk_i8_t * wb1 = (wb0 + nb);
                    const ptlf_wblk_i8_t * wb2 = (wb1 + nb);
                    const ptlf_wblk_i8_t * wb3 = (wb2 + nb);
                    for (size_t b = 0; (b < nb); (++b)) {
                        for (int ti = 0; (ti < 4); (++ti)) {
                            const uint16_t xst = xsc[ti][b];
                            if ((xst == 0)) {
                                continue;
                            }
                            int32_t dot4[4];
                            ptlf_dot32_u8_i8_x4(dot4, (xu8[ti] + (b * 32)), wb0[b].qs, wb1[b].qs, wb2[b].qs, wb3[b].qs, wb0[b].qsum, wb1[b].qsum, wb2[b].qsum, wb3[b].qsum);
                            ptlf_acc4_merge_dots((&acc[ti]), dot4, wb0[b].scale, wb1[b].scale, wb2[b].scale, wb3[b].scale, xst);
                        }
                    }
                } else {
                    if ((W->wblks4 != NULL)) {
                        const ptlf_wblk_u4_t * w4_0 = (W->wblks4 + (lr * nb));
                        const ptlf_wblk_u4_t * w4_1 = (w4_0 + nb);
                        const ptlf_wblk_u4_t * w4_2 = (w4_1 + nb);
                        const ptlf_wblk_u4_t * w4_3 = (w4_2 + nb);
                        for (size_t b = 0; (b < nb); (++b)) {
                            int8_t wtmp[4][32];
                            ptlf_unpack_u4_block_i8(wtmp[0], W->bpw, w4_0[b].qs);
                            ptlf_unpack_u4_block_i8(wtmp[1], W->bpw, w4_1[b].qs);
                            ptlf_unpack_u4_block_i8(wtmp[2], W->bpw, w4_2[b].qs);
                            ptlf_unpack_u4_block_i8(wtmp[3], W->bpw, w4_3[b].qs);
                            for (int ti = 0; (ti < 4); (++ti)) {
                                const uint16_t xst = xsc[ti][b];
                                if ((xst == 0)) {
                                    continue;
                                }
                                int32_t dot4[4];
                                ptlf_dot32_u8_i8_x4(dot4, (xu8[ti] + (b * 32)), wtmp[0], wtmp[1], wtmp[2], wtmp[3], w4_0[b].qsum, w4_1[b].qsum, w4_2[b].qsum, w4_3[b].qsum);
                                ptlf_acc4_merge_dots((&acc[ti]), dot4, w4_0[b].scale, w4_1[b].scale, w4_2[b].scale, w4_3[b].scale, xst);
                            }
                        }
                    } else {
                        for (size_t b = 0; (b < nb); (++b)) {
                            int8_t wtmp[4][32];
                            const int8_t * wp[4];
                            if (is_u4) {
                                for (int ri = 0; (ri < 4); (++ri)) {
                                    ptlf_unpack_u4_block_i8(wtmp[ri], W->bpw, wb4[ri][b].qs);
                                    wp[ri] = wtmp[ri];
                                }
                            } else {
                                for (int ri = 0; (ri < 4); (++ri)) {
                                    wp[ri] = (wi8[ri] + (b * 32));
                                }
                            }
                            for (int ti = 0; (ti < 4); (++ti)) {
                                const uint16_t xst = xsc[ti][b];
                                if ((xst == 0)) {
                                    continue;
                                }
                                int32_t dot4[4];
                                ptlf_dot32_u8_i8_x4(dot4, (xu8[ti] + (b * 32)), wp[0], wp[1], wp[2], wp[3], wqs[0][b], wqs[1][b], wqs[2][b], wqs[3][b]);
                                ptlf_acc4_merge_dots((&acc[ti]), dot4, wsc[0][b], wsc[1][b], wsc[2][b], wsc[3][b], xst);
                            }
                        }
                    }
                }
                if (W->corr_i8) {
                    for (int ti = 0; (ti < 4); (++ti)) {
                        for (int ri = 0; (ri < 4); (++ri)) {
                            ptlf_acc4_add_corr_row((&acc[ti]), ri, W, (lr + ((size_t)(ri))), hxu8[ti], hxsc[ti]);
                        }
                    }
                }
                for (int ti = 0; (ti < 4); (++ti)) {
                    uint16_t out4[4];
                    ptlf_acc4_finish(out4, (&acc[ti]));
                    for (int ri = 0; (ri < 4); (++ri)) {
                        const size_t rr = (lr + ((size_t)(ri)));
                        uint16_t val = p16_mul(s_row_eff[ri], out4[ri]);
                        if (s_rms) {
                            val = p16_mul(s_rms[(t + ti)], val);
                        }
                        if (bias) {
                            val = p16_add(val, bias[rr]);
                        }
                        out_base[((((size_t)((t + ti))) * out_stride) + rr)] = val;
                    }
                }
            }
            for (; (t < n_tokens); (++t)) {
                uint8_t * base = (((uint8_t *)(x_m7->data)) + (((size_t)(t)) * stride));
                const uint8_t * xu8 = ptlf_m7_tok_u8(base, nb);
                const uint16_t * xsc = ptlf_m7_tok_scales(base, nb);
                const uint8_t * hxu8 = ptlf_m7_tok_hxu8(base, nb);
                const uint16_t * hxsc = ptlf_m7_tok_hxscales(base, nb, nb_pow2);
                ptlf_acc4_t acc;
                ptlf_acc4_init((&acc));
                if (((!is_u4) && (W->wblks != NULL))) {
                    const ptlf_wblk_i8_t * wb0 = (W->wblks + (lr * nb));
                    const ptlf_wblk_i8_t * wb1 = (wb0 + nb);
                    const ptlf_wblk_i8_t * wb2 = (wb1 + nb);
                    const ptlf_wblk_i8_t * wb3 = (wb2 + nb);
                    for (size_t b = 0; (b < nb); (++b)) {
                        const uint16_t xs = xsc[b];
                        if ((xs == 0)) {
                            continue;
                        }
                        const uint8_t * xp = (xu8 + (b * 32));
                        int32_t dot4[4];
                        ptlf_dot32_u8_i8_x4(dot4, xp, wb0[b].qs, wb1[b].qs, wb2[b].qs, wb3[b].qs, wb0[b].qsum, wb1[b].qsum, wb2[b].qsum, wb3[b].qsum);
                        ptlf_acc4_merge_dots((&acc), dot4, wb0[b].scale, wb1[b].scale, wb2[b].scale, wb3[b].scale, xs);
                    }
                } else {
                    if ((W->wblks4 != NULL)) {
                        const ptlf_wblk_u4_t * w4_0 = (W->wblks4 + (lr * nb));
                        const ptlf_wblk_u4_t * w4_1 = (w4_0 + nb);
                        const ptlf_wblk_u4_t * w4_2 = (w4_1 + nb);
                        const ptlf_wblk_u4_t * w4_3 = (w4_2 + nb);
                        for (size_t b = 0; (b < nb); (++b)) {
                            const uint16_t xs = xsc[b];
                            if ((xs == 0)) {
                                continue;
                            }
                            const uint8_t * xp = (xu8 + (b * 32));
                            int8_t wtmp[4][32];
                            ptlf_unpack_u4_block_i8(wtmp[0], W->bpw, w4_0[b].qs);
                            ptlf_unpack_u4_block_i8(wtmp[1], W->bpw, w4_1[b].qs);
                            ptlf_unpack_u4_block_i8(wtmp[2], W->bpw, w4_2[b].qs);
                            ptlf_unpack_u4_block_i8(wtmp[3], W->bpw, w4_3[b].qs);
                            int32_t dot4[4];
                            ptlf_dot32_u8_i8_x4(dot4, xp, wtmp[0], wtmp[1], wtmp[2], wtmp[3], w4_0[b].qsum, w4_1[b].qsum, w4_2[b].qsum, w4_3[b].qsum);
                            ptlf_acc4_merge_dots((&acc), dot4, w4_0[b].scale, w4_1[b].scale, w4_2[b].scale, w4_3[b].scale, xs);
                        }
                    } else {
                        for (size_t b = 0; (b < nb); (++b)) {
                            const uint16_t xs = xsc[b];
                            if ((xs == 0)) {
                                continue;
                            }
                            const uint8_t * xp = (xu8 + (b * 32));
                            int8_t wtmp[4][32];
                            const int8_t * wp[4];
                            if (is_u4) {
                                for (int ri = 0; (ri < 4); (++ri)) {
                                    ptlf_unpack_u4_block_i8(wtmp[ri], W->bpw, wb4[ri][b].qs);
                                    wp[ri] = wtmp[ri];
                                }
                            } else {
                                for (int ri = 0; (ri < 4); (++ri)) {
                                    wp[ri] = (wi8[ri] + (b * 32));
                                }
                            }
                            int32_t dot4[4];
                            ptlf_dot32_u8_i8_x4(dot4, xp, wp[0], wp[1], wp[2], wp[3], wqs[0][b], wqs[1][b], wqs[2][b], wqs[3][b]);
                            ptlf_acc4_merge_dots((&acc), dot4, wsc[0][b], wsc[1][b], wsc[2][b], wsc[3][b], xs);
                        }
                    }
                }
                if (W->corr_i8) {
                    for (int ri = 0; (ri < 4); (++ri)) {
                        ptlf_acc4_add_corr_row((&acc), ri, W, (lr + ((size_t)(ri))), hxu8, hxsc);
                    }
                }
                uint16_t out4[4];
                ptlf_acc4_finish(out4, (&acc));
                for (int ri = 0; (ri < 4); (++ri)) {
                    const size_t rr = (lr + ((size_t)(ri)));
                    uint16_t val = p16_mul(s_row_eff[ri], out4[ri]);
                    if (s_rms) {
                        val = p16_mul(s_rms[t], val);
                    }
                    if (bias) {
                        val = p16_add(val, bias[rr]);
                    }
                    out_base[((((size_t)(t)) * out_stride) + rr)] = val;
                }
            }
            rg += 4;
        } else {
            const int8_t * wi8 = (W->qs_i8 ? (W->qs_i8 + ((lr * nb) * 32)) : NULL);
            const ptlf_m32_block4_t * wb4 = (W->blocks4 ? (W->blocks4 + (lr * nb)) : NULL);
            const uint16_t * wsc = (W->scales ? (W->scales + (lr * nb)) : NULL);
            const int16_t * wqs = (W->qsums ? (W->qsums + (lr * nb)) : NULL);
            const ptlf_wblk_i8_t * wbr = (W->wblks ? (W->wblks + (lr * nb)) : NULL);
            const ptlf_wblk_u4_t * w4r = (W->wblks4 ? (W->wblks4 + (lr * nb)) : NULL);
            const uint16_t s_row_eff = p16_mul(p16_mul(W->s_T, W->row_scales[lr]), had5_scale);
            for (int64_t t = 0; (t < n_tokens); (++t)) {
                uint8_t * base = (((uint8_t *)(x_m7->data)) + (((size_t)(t)) * stride));
                const uint8_t * xu8 = ptlf_m7_tok_u8(base, nb);
                const uint16_t * xsc = ptlf_m7_tok_scales(base, nb);
                const uint8_t * hxu8 = ptlf_m7_tok_hxu8(base, nb);
                const uint16_t * hxsc = ptlf_m7_tok_hxscales(base, nb, nb_pow2);
                ptlf_bucket_acc_t ba;
                ptlf_bucket_init((&ba));
                if (((!is_u4) && (wbr != NULL))) {
                    for (size_t b = 0; (b < nb); (++b)) {
                        const uint16_t xs = xsc[b];
                        if ((xs == 0)) {
                            continue;
                        }
                        int32_t dot = ptlf_dot32_u8_i8_vec((xu8 + (b * 32)), wbr[b].qs, wbr[b].qsum);
                        ptlf_bucket_add((&ba), dot, wbr[b].scale, xs, mant);
                    }
                } else {
                    if ((w4r != NULL)) {
                        for (size_t b = 0; (b < nb); (++b)) {
                            const uint16_t xs = xsc[b];
                            if ((xs == 0)) {
                                continue;
                            }
                            int8_t wtmp[32];
                            ptlf_unpack_u4_block_i8(wtmp, W->bpw, w4r[b].qs);
                            int32_t dot = ptlf_dot32_u8_i8_vec((xu8 + (b * 32)), wtmp, w4r[b].qsum);
                            ptlf_bucket_add((&ba), dot, w4r[b].scale, xs, mant);
                        }
                    } else {
                        for (size_t b = 0; (b < nb); (++b)) {
                            const uint16_t xs = xsc[b];
                            if ((xs == 0)) {
                                continue;
                            }
                            int8_t wtmp[32];
                            const int8_t * wp = NULL;
                            if (is_u4) {
                                ptlf_unpack_u4_block_i8(wtmp, W->bpw, wb4[b].qs);
                                wp = wtmp;
                            } else {
                                wp = (wi8 + (b * 32));
                            }
                            int32_t dot = ptlf_dot32_u8_i8_vec((xu8 + (b * 32)), wp, wqs[b]);
                            ptlf_bucket_add((&ba), dot, wsc[b], xs, mant);
                        }
                    }
                }
                ptlf_bucket_add_corr_row((&ba), W, lr, hxu8, hxsc, mant);
                uint16_t val = p16_mul(s_row_eff, ptlf_bucket_finish((&ba)));
                if (s_rms) {
                    val = p16_mul(s_rms[t], val);
                }
                if (bias) {
                    val = p16_add(val, bias[lr]);
                }
                out_base[((((size_t)(t)) * out_stride) + lr)] = val;
            }
            rg += 1;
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
static inline struct ggml_tensor * ptlf_llama_build_graph(struct ggml_context * ctx, ptlf_packed_model_t * pm, struct ggml_tensor * t_tokens, struct ggml_tensor * t_pos, struct ggml_tensor * t_out_ids, int64_t n_tokens, int64_t n_outputs) {
    const int has_altup = ((pm->n_altup > 1) && (pm->altup_proj_raw.data != NULL));
    const int has_ple = ((pm->per_layer_tok_embd != NULL) && (pm->n_embd_per_layer > 0));
    const int need_hmodes = ((pm->bpw_user > 0) && (pm->bpw_user <= 3));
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
    for (int l = 0; (l < pm->n_layer); (++l)) {
        ptlf_packed_layer_t * ly = (&pm->layers[l]);
        ly->t_pos_cur = t_pos;
        struct ggml_tensor * preds = NULL;
        struct ggml_tensor * act_pred = NULL;
        if (has_altup) {
            preds = ptlf_graph_altup_predict(ctx, pm, ly, streams, ((int32_t)(n_tokens)));
            act_pred = ggml_view_2d(ctx, preds, pm->n_embd, n_tokens, preds->nb[1], ((((size_t)(pm->i_altup_act)) * ((size_t)(n_tokens))) * preds->nb[1]));
            x_m7 = ptlf_graph_pack_m7_ex(ctx, act_pred, 1, need_hmodes);
        }
        ly->attn_norm_args.n_cols = ((size_t)(pm->n_embd));
        ly->attn_norm_args.eps = pm->eps_p16;
        struct ggml_tensor * s_attn = ptlf_graph_rms_scale_m7(ctx, x_m7, (&ly->attn_norm_args));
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
            q = ptlf_graph_rope_pos(ctx, q, t_pos, (&pm->rope_args));
            struct ggml_tensor * attn_ctx = NULL;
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
                k = ptlf_graph_rope_pos(ctx, k, t_pos, (&pm->rope_args));
                attn_ctx = ptlf_graph_radix_attn_with_sync(ctx, ly, q, k, v, t_tokens, (&kv_syncs[l]));
            }
            struct ggml_tensor * ctx_m7 = (q_gate ? ptlf_graph_pack_m7_ex(ctx, ptlf_graph_unrot_mul_sigmoid(ctx, attn_ctx, q_gate), 1, need_hmodes) : ptlf_graph_pack_m7_ex(ctx, attn_ctx, 0, need_hmodes));
            attn_out = ptlf_graph_bias_add(ctx, ptlf_graph_gemm(ctx, (&ly->wo), ctx_m7), ly->bo);
        }
        if (ly->attn_post_norm) {
            ly->attn_post_norm_args.n_cols = ((size_t)(pm->n_embd));
            ly->attn_post_norm_args.eps = pm->eps_p16;
            ly->attn_post_norm_args.gamma = ly->attn_post_norm;
            attn_out = ptlf_graph_rmsnorm_p16(ctx, attn_out, (&ly->attn_post_norm_args));
        }
        struct ggml_tensor * attn_laurel = NULL;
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
        ly->ffn_norm_args.n_cols = ((size_t)(pm->n_embd));
        ly->ffn_norm_args.eps = pm->eps_p16;
        struct ggml_tensor * s_ffn = ptlf_graph_rms_scale_m7(ctx, x_m7, (&ly->ffn_norm_args));
        struct ggml_tensor * ff_out = NULL;
        if ((ly->n_expert > 0)) {
            ly->moe_route_args.n_expert_used = ly->n_expert_used;
            ly->moe_route_args.norm_weights = ly->moe_norm_weights;
            struct ggml_tensor * s_router = (ly->ffn_gate_inp_s ? ptlf_graph_scale_p16(ctx, s_ffn, p16_rsqrt(p16_of_pos_int(((int32_t)(pm->n_embd))))) : s_ffn);
            struct ggml_tensor * r_logits = ptlf_graph_bias_add(ctx, ptlf_graph_gemm_scaled(ctx, (&ly->ffn_gate_inp), x_m7, s_router), ly->ffn_gate_inp_b);
            struct ggml_tensor * r_weights = NULL;
            struct ggml_tensor * r_ids = ptlf_graph_moe_route_p16(ctx, r_logits, (&ly->moe_route_args), (&r_weights));
            struct ggml_tensor * gate = ptlf_graph_moe_bias_add(ctx, ptlf_graph_moe_scale_tok(ctx, ptlf_graph_moe_mmid_m32(ctx, (&ly->w_gate_exps), x_m7, r_ids), s_ffn), r_ids, ly->w_gate_exps_b);
            struct ggml_tensor * up = ptlf_graph_moe_bias_add(ctx, ptlf_graph_moe_scale_tok(ctx, ptlf_graph_moe_mmid_m32(ctx, (&ly->w_up_exps), x_m7, r_ids), s_ffn), r_ids, ly->w_up_exps_b);
            struct ggml_tensor * ff_h = (ly->swiglu_limit ? ptlf_graph_swiglu_clamped(ctx, gate, up, ly) : (ly->use_geglu ? ptlf_graph_geglu(ctx, gate, up) : ptlf_graph_swiglu(ctx, gate, up)));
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
            struct ggml_tensor * ff_h = NULL;
#if defined(PTLF_HAVE_CUDA)
            if (ptlf_cuda_enabled()) {
                struct ggml_tensor * gate = ptlf_graph_gemm_scaled(ctx, (&ly->w_gate), x_m7, s_ffn);
                struct ggml_tensor * up = ptlf_graph_gemm_scaled(ctx, (&ly->w_up), x_m7, s_ffn);
                ff_h = (ly->use_geglu ? ptlf_graph_geglu(ctx, gate, up) : ptlf_graph_swiglu(ctx, gate, up));
            } else {
                ff_h = ptlf_graph_ffn_glu_fused(ctx, ly, x_m7, s_ffn);
            }
#else
            ff_h = ptlf_graph_ffn_glu_fused(ctx, ly, x_m7, s_ffn);
#endif
            struct ggml_tensor * ff_m7 = ptlf_graph_pack_m7_ex(ctx, ff_h, 1, need_hmodes);
            ff_out = ptlf_graph_gemm(ctx, (&ly->w_down), ff_m7);
        }
        if (ly->ffn_post_norm) {
            ly->ffn_post_norm_args.n_cols = ((size_t)(pm->n_embd));
            ly->ffn_post_norm_args.eps = pm->eps_p16;
            ly->ffn_post_norm_args.gamma = ly->ffn_post_norm;
            ff_out = ptlf_graph_rmsnorm_p16(ctx, ff_out, (&ly->ffn_post_norm_args));
        }
        if (has_altup) {
            struct ggml_tensor * act_ffn = ptlf_graph_add(ctx, attn_laurel, ff_out);
            struct ggml_tensor * corrected = ptlf_graph_altup_correct(ctx, pm, ly, preds, act_ffn);
            if ((has_ple && (ly->per_layer_inp_gate_raw.data && ly->per_layer_proj_raw.data))) {
                struct ggml_tensor * fp = ggml_view_2d(ctx, corrected, pm->n_embd, n_tokens, corrected->nb[1], ((((size_t)(pm->i_altup_act)) * ((size_t)(n_tokens))) * corrected->nb[1]));
                fp = ptlf_graph_mul_row_p16(ctx, fp, ly->altup_correct_scale);
                fp = ptlf_graph_gelu_p16(ctx, ptlf_graph_native_gemm(ctx, (&ly->per_layer_inp_gate_raw), fp));
                struct ggml_tensor * ple_l = ggml_view_2d(ctx, inp_per_layer, pm->n_embd_per_layer, n_tokens, inp_per_layer->nb[1], ((((size_t)(l)) * ((size_t)(n_tokens))) * inp_per_layer->nb[1]));
                fp = ptlf_graph_mul(ctx, fp, ple_l);
                fp = ptlf_graph_native_gemm(ctx, (&ly->per_layer_proj_raw), fp);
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
                struct ggml_tensor * pe = ptlf_graph_gelu_p16(ctx, ptlf_graph_native_gemm(ctx, (&ly->per_layer_inp_gate_raw), x_p16));
                struct ggml_tensor * ple_l = ggml_view_2d(ctx, inp_per_layer, pm->n_embd_per_layer, n_tokens, inp_per_layer->nb[1], ((((size_t)(l)) * ((size_t)(n_tokens))) * inp_per_layer->nb[1]));
                pe = ptlf_graph_mul(ctx, pe, ple_l);
                pe = ptlf_graph_native_gemm(ctx, (&ly->per_layer_proj_raw), pe);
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
    struct ggml_tensor * logits_p16 = ptlf_graph_gemm_scaled(ctx, (&pm->output_w), x_out_m7, s_out);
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
        ly->attn_norm_args.n_cols = ((size_t)(pm->n_embd));
        ly->attn_norm_args.eps = pm->eps_p16;
        ly->attn_norm_args.gamma = ly->attn_norm;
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
            q = ptlf_graph_rope_pos(ctx, q, t_pos, (&pm->rope_args));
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
                k = ptlf_graph_rope_pos(ctx, k, t_pos, (&pm->rope_args));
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
            struct ggml_tensor * xf_moe = xf_norm;
            if (ly->ffn_pre_norm_2) {
                ly->ffn_pre_norm_2_args.n_cols = ((size_t)(pm->n_embd));
                ly->ffn_pre_norm_2_args.eps = pm->eps_p16;
                ly->ffn_pre_norm_2_args.gamma = ly->ffn_pre_norm_2;
                xf_moe = ptlf_graph_rmsnorm_p16(ctx, x, (&ly->ffn_pre_norm_2_args));
            }
            struct ggml_tensor * r_in = xf_moe;
            if (ly->ffn_gate_inp_s) {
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
            struct ggml_tensor * ff_h = (ly->swiglu_limit ? ptlf_graph_swiglu_clamped(ctx, gate, up, ly) : (ly->use_geglu ? ptlf_graph_geglu(ctx, gate, up) : ptlf_graph_swiglu(ctx, gate, up)));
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
            struct ggml_tensor * ff_h = (ly->use_geglu ? ptlf_graph_geglu(ctx, gate, up) : ptlf_graph_swiglu(ctx, gate, up));
            ff_out = ptlf_graph_native_gemm(ctx, (&ly->w_down_raw), ff_h);
        }
        if (ly->ffn_post_norm) {
            ly->ffn_post_norm_args.n_cols = ((size_t)(pm->n_embd));
            ly->ffn_post_norm_args.eps = pm->eps_p16;
            ly->ffn_post_norm_args.gamma = ly->ffn_post_norm;
            ff_out = ptlf_graph_rmsnorm_p16(ctx, ff_out, (&ly->ffn_post_norm_args));
        }
        x = ptlf_graph_add(ctx, x, ff_out);
        if (has_altup) {
            struct ggml_tensor * corrected = ptlf_graph_altup_correct(ctx, pm, ly, preds, x);
            if ((has_ple && (ly->per_layer_inp_gate_raw.data && ly->per_layer_proj_raw.data))) {
                struct ggml_tensor * fp = ggml_view_2d(ctx, corrected, pm->n_embd, n_tokens, corrected->nb[1], ((((size_t)(pm->i_altup_act)) * ((size_t)(n_tokens))) * corrected->nb[1]));
                fp = ptlf_graph_mul_row_p16(ctx, fp, ly->altup_correct_scale);
                fp = ptlf_graph_gelu_p16(ctx, ptlf_graph_native_gemm(ctx, (&ly->per_layer_inp_gate_raw), fp));
                struct ggml_tensor * ple_l = ggml_view_2d(ctx, inp_per_layer, pm->n_embd_per_layer, n_tokens, inp_per_layer->nb[1], ((((size_t)(l)) * ((size_t)(n_tokens))) * inp_per_layer->nb[1]));
                fp = ptlf_graph_mul(ctx, fp, ple_l);
                fp = ptlf_graph_native_gemm(ctx, (&ly->per_layer_proj_raw), fp);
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
    if ((pm->final_softcap_p16 != 0)) {
        logits_p16 = ptlf_graph_softcap(ctx, logits_p16, (&pm->final_softcap_p16));
    }
    return ptlf_graph_decode_f32(ctx, logits_p16);
}
