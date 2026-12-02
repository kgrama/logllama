// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF.
#include "ggml.h"
#include "ggml-cpu.h"

#include "../ggml/src/ptlf/ptlf.h"
#include "../ggml/src/ptlf/ptlf_graph.h"
#include "../ggml/src/ptlf/ptlf_test_vectors.h"

#include <cstdio>
#include <cstring>
#include <functional>
#include <vector>

typedef void (*unary_fn)(uint16_t * dst, const uint16_t * src, size_t n);
typedef void (*param_fn)(uint16_t * dst, const uint16_t * src, size_t n, uint16_t p);

struct kernel_set {
    const char * isa;
    unary_fn relu;
    unary_fn neg;
    unary_fn sqrt;
    unary_fn rsqrt;
    param_fn shift_rung;
};

// lane functions applied one code at a time, the reference for the array loops
template <uint16_t (*F)(uint16_t)>
static void lane_loop(uint16_t * dst, const uint16_t * src, size_t n) {
    for (size_t i = 0; i < n; i++) {
        volatile uint16_t x = src[i];
        dst[i] = F(x);
    }
}

static void lane_shift_rung(uint16_t * dst, const uint16_t * src, size_t n, uint16_t p) {
    for (size_t i = 0; i < n; i++) {
        volatile uint16_t x = src[i];
        dst[i] = ptlf_shift_rung_1(x, p);
    }
}

static const kernel_set sets[] = {
    { "lane", lane_loop<ptlf_relu_1>, lane_loop<ptlf_neg_1>, lane_loop<ptlf_sqrt_1>, lane_loop<ptlf_rsqrt_1>, lane_shift_rung },
    { "loop", ptlf_relu, ptlf_neg, ptlf_sqrt, ptlf_rsqrt, ptlf_shift_rung },
};

static int n_fail = 0;

static void check(const char * isa, const char * name, const uint16_t * got, const uint16_t * want, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (got[i] != want[i]) {
            printf("FAIL %s %s at %zu: got %u, want %u\n", isa, name, i, got[i], want[i]);
            n_fail++;
            return;
        }
    }
}

// each kernel set against the outputs of the spec ops
static void test_vectors(const kernel_set & ks) {
    uint16_t out[PTLF_TV_N];

    ks.relu(out, ptlf_tv_in, PTLF_TV_N);
    check(ks.isa, "relu", out, ptlf_tv_relu, PTLF_TV_N);
    ks.neg(out, ptlf_tv_in, PTLF_TV_N);
    check(ks.isa, "neg", out, ptlf_tv_neg, PTLF_TV_N);
    ks.sqrt(out, ptlf_tv_in, PTLF_TV_N);
    check(ks.isa, "sqrt", out, ptlf_tv_sqrt, PTLF_TV_N);
    ks.rsqrt(out, ptlf_tv_in, PTLF_TV_N);
    check(ks.isa, "rsqrt", out, ptlf_tv_rsqrt, PTLF_TV_N);

    const size_t np = sizeof(ptlf_tv_shift_rung_p) / sizeof(ptlf_tv_shift_rung_p[0]);
    for (size_t ip = 0; ip < np; ip++) {
        ks.shift_rung(out, ptlf_tv_in, PTLF_TV_N, ptlf_rung_delta(ptlf_tv_shift_rung_p[ip]));
        check(ks.isa, "shift_rung", out, ptlf_tv_shift_rung[ip], PTLF_TV_N);
    }
}

// each kernel set against the lane functions on all 65536 codes
// the odd length and the offset make the tail loop run
static void test_exhaustive(const kernel_set & ks) {
    const size_t n = 65535;
    std::vector<uint16_t> in(65536), want(65536), got(65536);
    for (size_t i = 0; i < 65536; i++) {
        in[i] = (uint16_t) i;
    }
    const kernel_set & ref = sets[0];

    ref.relu(want.data(), in.data() + 1, n);
    ks.relu(got.data(), in.data() + 1, n);
    check(ks.isa, "relu all", got.data(), want.data(), n);
    ref.neg(want.data(), in.data() + 1, n);
    ks.neg(got.data(), in.data() + 1, n);
    check(ks.isa, "neg all", got.data(), want.data(), n);
    ref.sqrt(want.data(), in.data() + 1, n);
    ks.sqrt(got.data(), in.data() + 1, n);
    check(ks.isa, "sqrt all", got.data(), want.data(), n);
    ref.rsqrt(want.data(), in.data() + 1, n);
    ks.rsqrt(got.data(), in.data() + 1, n);
    check(ks.isa, "rsqrt all", got.data(), want.data(), n);

    for (int dq = -130; dq <= 130; dq++) {
        const uint16_t p = ptlf_rung_delta(dq);
        ref.shift_rung(want.data(), in.data(), 65536, p);
        ks.shift_rung(got.data(), in.data(), 65536, p);
        check(ks.isa, "shift_rung all", got.data(), want.data(), 65536);
    }
}

typedef std::function<ggml_tensor * (ggml_context * ctx, ggml_tensor * a)> unary_builder;

// GGML_TYPE_PTLF16 tensors through the ggml-cpu graph
static void test_ggml(const char * name, const unary_builder & op, const uint16_t * want, int n_threads) {
    ggml_init_params ip = { 16 * 1024 * 1024, NULL, false };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_PTLF16, 29, 7);
    GGML_ASSERT(ggml_nelements(a) == PTLF_TV_N);
    memcpy(a->data, ptlf_tv_in, sizeof(ptlf_tv_in));

    ggml_tensor * r = op(ctx, a);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, r);
    ggml_graph_compute_with_ctx(ctx, gf, n_threads);

    if (r->type != GGML_TYPE_PTLF16) {
        printf("FAIL ggml %s: result type %s\n", name, ggml_type_name(r->type));
        n_fail++;
    }
    check("ggml", name, (const uint16_t *) r->data, want, PTLF_TV_N);

    ggml_free(ctx);
}

int main(void) {
    for (const kernel_set & ks : sets) {
        test_vectors(ks);
        test_exhaustive(ks);
        printf("%-8s done\n", ks.isa);
    }

    for (int n_threads = 1; n_threads <= 3; n_threads += 2) {
        test_ggml("relu", ptlf_graph_relu, ptlf_tv_relu, n_threads);
        test_ggml("neg", ptlf_graph_neg, ptlf_tv_neg, n_threads);
        test_ggml("sqrt", ptlf_graph_sqrt, ptlf_tv_sqrt, n_threads);
        test_ggml("rsqrt", ptlf_graph_rsqrt, ptlf_tv_rsqrt, n_threads);

        const size_t np = sizeof(ptlf_tv_shift_rung_p) / sizeof(ptlf_tv_shift_rung_p[0]);
        for (size_t ip = 0; ip < np; ip++) {
            const int dq = ptlf_tv_shift_rung_p[ip];
            const unary_builder op = [dq](ggml_context * ctx, ggml_tensor * a) { return ptlf_graph_shift_rung(ctx, a, dq); };
            test_ggml("shift_rung", op, ptlf_tv_shift_rung[ip], n_threads);
        }
    }
    printf("ggml     done\n");

    printf("failures: %d\n", n_fail);
    return n_fail == 0 ? 0 : 1;
}
