// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF.

#include "ptlf_cuda_runtime.h"
#include "ptlf_lemmas.h"
#include "ptlf_cuda.cuh"

#include <cuda_runtime.h>
#include <stdlib.h>
#include <string.h>
#include <mutex>
#include <unordered_map>

namespace {

struct ptlf_cuda_wcache_entry {
    int8_t   * d_w_i8;
    uint16_t * d_w_scales;
    uint16_t * d_row_scales;
    size_t     n_bytes;
};

struct ptlf_cuda_state {
    std::mutex mu;
    std::unordered_map<const void *, ptlf_cuda_wcache_entry> wcache;
    int8_t   * d_x_i8    = nullptr;
    size_t     cap_x_i8  = 0;
    uint16_t * d_x_sc    = nullptr;
    size_t     cap_x_sc  = 0;
    uint16_t * d_dst     = nullptr;
    size_t     cap_dst   = 0;
    int8_t   * d_b_i8    = nullptr;
    size_t     cap_b_i8  = 0;
    uint16_t * d_b_sc    = nullptr;
    size_t     cap_b_sc  = 0;
    size_t     vram_used = 0;
    size_t     vram_cap  = 0;

    void clear_wcache_locked() {
        for (auto & kv : wcache) {
            cudaFree(kv.second.d_w_i8);
            cudaFree(kv.second.d_w_scales);
            if (kv.second.d_row_scales) cudaFree(kv.second.d_row_scales);
        }
        wcache.clear();
        vram_used = 0;
    }

    ~ptlf_cuda_state() {
        clear_wcache_locked();
        if (d_x_i8) cudaFree(d_x_i8);
        if (d_x_sc) cudaFree(d_x_sc);
        if (d_dst)  cudaFree(d_dst);
        if (d_b_i8) cudaFree(d_b_i8);
        if (d_b_sc) cudaFree(d_b_sc);
    }
};

static ptlf_cuda_state & get_state() {
    static ptlf_cuda_state st;
    return st;
}

template <typename T>
static int ensure_buf(T ** ptr, size_t * cap, size_t need) {
    if (need <= *cap) return 1;
    if (*ptr) cudaFree(*ptr);
    *ptr = nullptr;
    *cap = 0;
    if (cudaMalloc((void **) ptr, need * sizeof(T)) != cudaSuccess) return 0;
    *cap = need;
    return 1;
}

} // namespace

extern "C" int ptlf_cuda_enabled(void) {
    static int cached = -1;
    if (cached >= 0) return cached;
    const char * env = getenv("PTLF_CUDA");
    if (!env || env[0] == '0' || env[0] == '\0') {
        cached = 0;
        return 0;
    }
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        cached = 0;
        return 0;
    }
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        // Reserve 2 GB headroom for activations and driver
        get_state().vram_cap = (free_b > (2ULL << 30)) ? (free_b - (2ULL << 30)) : (free_b / 2);
    }
    cached = 1;
    return 1;
}

extern "C" int ptlf_cuda_m_gemm_run(
    uint16_t       * dst,
    const int8_t   * w_i8,
    const uint16_t * w_scales,
    const uint16_t * row_scales,
    const int8_t   * x_i8,
    const uint16_t * x_scales,
    uint16_t         s_T,
    uint16_t         had5_scale,
    uint32_t         n_rows,
    uint32_t         n_tokens,
    uint32_t         nb) {
    if (!ptlf_cuda_enabled() || !dst || !w_i8 || !w_scales || !x_i8 || !x_scales) return 0;
    if (n_rows == 0 || n_tokens == 0 || nb == 0) return 1;

    ptlf_cuda_state & st = get_state();
    std::lock_guard<std::mutex> lk(st.mu);

    const size_t w_elems   = (size_t) n_rows * (size_t) nb * 32;
    const size_t wsc_elems = (size_t) n_rows * (size_t) nb;
    const size_t x_elems   = (size_t) n_tokens * (size_t) nb * 32;
    const size_t xsc_elems = (size_t) n_tokens * (size_t) nb;
    const size_t dst_elems = (size_t) n_tokens * (size_t) n_rows;

    auto it = st.wcache.find(w_i8);
    if (it == st.wcache.end()) {
        size_t need_bytes = w_elems + wsc_elems * sizeof(uint16_t) + (row_scales ? (size_t) n_rows * sizeof(uint16_t) : 0);
        if (st.vram_cap > 0 && st.vram_used + need_bytes > st.vram_cap) {
            st.clear_wcache_locked();
        }
        ptlf_cuda_wcache_entry e = { nullptr, nullptr, nullptr, need_bytes };
        if (cudaMalloc((void **) &e.d_w_i8, w_elems) != cudaSuccess ||
            cudaMalloc((void **) &e.d_w_scales, wsc_elems * sizeof(uint16_t)) != cudaSuccess ||
            (row_scales && cudaMalloc((void **) &e.d_row_scales, (size_t) n_rows * sizeof(uint16_t)) != cudaSuccess)) {
            if (e.d_w_i8) cudaFree(e.d_w_i8);
            if (e.d_w_scales) cudaFree(e.d_w_scales);
            if (e.d_row_scales) cudaFree(e.d_row_scales);
            return 0;
        }
        cudaMemcpy(e.d_w_i8, w_i8, w_elems, cudaMemcpyHostToDevice);
        cudaMemcpy(e.d_w_scales, w_scales, wsc_elems * sizeof(uint16_t), cudaMemcpyHostToDevice);
        if (row_scales) {
            cudaMemcpy(e.d_row_scales, row_scales, (size_t) n_rows * sizeof(uint16_t), cudaMemcpyHostToDevice);
        }
        st.vram_used += need_bytes;
        it = st.wcache.emplace(w_i8, e).first;
    }

    if (!ensure_buf(&st.d_x_i8, &st.cap_x_i8, x_elems) ||
        !ensure_buf(&st.d_x_sc, &st.cap_x_sc, xsc_elems) ||
        !ensure_buf(&st.d_dst,  &st.cap_dst,  dst_elems)) {
        return 0;
    }

    cudaMemcpy(st.d_x_i8, x_i8, x_elems, cudaMemcpyHostToDevice);
    cudaMemcpy(st.d_x_sc, x_scales, xsc_elems * sizeof(uint16_t), cudaMemcpyHostToDevice);

    const ptlf_cuda_wcache_entry & we = it->second;
    if (n_tokens == 1) {
        ptlf_cuda_m_gemv_dp4a_kernel<<<n_rows, 32>>>(
            st.d_dst, we.d_w_i8, we.d_w_scales, we.d_row_scales,
            st.d_x_i8, st.d_x_sc, s_T, had5_scale, n_rows, nb);
    } else if (n_tokens >= 16) {
        dim3 grid((n_rows + 15u) / 16u, (n_tokens + 15u) / 16u);
        ptlf_cuda_m_gemm_wmma_kernel<<<grid, 32>>>(
            st.d_dst, we.d_w_i8, we.d_w_scales, we.d_row_scales,
            st.d_x_i8, st.d_x_sc, s_T, had5_scale, n_rows, n_tokens, nb);
    } else {
        dim3 grid(n_rows, n_tokens);
        ptlf_cuda_m_gemm_dp4a_kernel<<<grid, 32>>>(
            st.d_dst, we.d_w_i8, we.d_w_scales, we.d_row_scales,
            st.d_x_i8, st.d_x_sc, nullptr, nullptr, nullptr, 0,
            nullptr, nullptr, 0, s_T, had5_scale, n_rows, n_tokens, nb);
    }

    if (cudaMemcpy(dst, st.d_dst, dst_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return 0;
    }
    return 1;
}

extern "C" int ptlf_cuda_train_gemm_run(
    uint16_t       * dst,
    const int8_t   * a_i8,
    const uint16_t * a_scales,
    const int8_t   * b_i8,
    const uint16_t * b_scales,
    uint16_t         unrot_scale,
    uint32_t         M,
    uint32_t         N,
    uint32_t         nb) {
    if (!ptlf_cuda_enabled() || !dst || !a_i8 || !a_scales || !b_i8 || !b_scales) return 0;
    if (M == 0 || N == 0 || nb == 0) return 1;

    ptlf_cuda_state & st = get_state();
    std::lock_guard<std::mutex> lk(st.mu);

    const size_t a_elems   = (size_t) M * (size_t) nb * 32;
    const size_t asc_elems = (size_t) M * (size_t) nb;
    const size_t b_elems   = (size_t) N * (size_t) nb * 32;
    const size_t bsc_elems = (size_t) N * (size_t) nb;
    const size_t dst_elems = (size_t) M * (size_t) N;

    if (!ensure_buf(&st.d_x_i8, &st.cap_x_i8, a_elems) ||
        !ensure_buf(&st.d_x_sc, &st.cap_x_sc, asc_elems) ||
        !ensure_buf(&st.d_b_i8, &st.cap_b_i8, b_elems) ||
        !ensure_buf(&st.d_b_sc, &st.cap_b_sc, bsc_elems) ||
        !ensure_buf(&st.d_dst,  &st.cap_dst,  dst_elems)) {
        return 0;
    }

    cudaMemcpy(st.d_x_i8, a_i8, a_elems, cudaMemcpyHostToDevice);
    cudaMemcpy(st.d_x_sc, a_scales, asc_elems * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(st.d_b_i8, b_i8, b_elems, cudaMemcpyHostToDevice);
    cudaMemcpy(st.d_b_sc, b_scales, bsc_elems * sizeof(uint16_t), cudaMemcpyHostToDevice);

    if (M >= 16) {
        dim3 grid((N + 15u) / 16u, (M + 15u) / 16u);
        ptlf_cuda_m_gemm_wmma_kernel<<<grid, 32>>>(
            st.d_dst, st.d_b_i8, st.d_b_sc, nullptr,
            st.d_x_i8, st.d_x_sc, PTLF_ONE16, unrot_scale, N, M, nb);
    } else {
        dim3 grid(N, M);
        ptlf_cuda_m_gemm_dp4a_kernel<<<grid, 32>>>(
            st.d_dst, st.d_b_i8, st.d_b_sc, nullptr,
            st.d_x_i8, st.d_x_sc, nullptr, nullptr, nullptr, 0,
            nullptr, nullptr, 0, PTLF_ONE16, unrot_scale, N, M, nb);
    }

    if (cudaMemcpy(dst, st.d_dst, dst_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return 0;
    }
    return 1;
}
