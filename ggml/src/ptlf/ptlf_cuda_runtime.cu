// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF.

#include "ptlf_cuda_runtime.h"
#include "ptlf_lemmas.h"
#include "ptlf_cuda.cuh"

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif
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

struct ptlf_cuda_m7_wcache_entry {
    int8_t  * d_raw_i8;
    int16_t * d_w_rel;
    int32_t * d_row_r_bias;
    size_t    n_bytes;
};

struct ptlf_cuda_adamw_entry {
    uint16_t * d_m_scales;
    uint8_t  * d_m_qs;
    uint16_t * d_v_scales;
    uint8_t  * d_v_qs;
    size_t     n_elems;
    size_t     n_bytes;
};

struct ptlf_cuda_state {
    std::mutex mu;
    std::unordered_map<const void *, ptlf_cuda_wcache_entry>    wcache;
    std::unordered_map<const void *, ptlf_cuda_m7_wcache_entry> m7_wcache;
    std::unordered_map<const void *, ptlf_cuda_adamw_entry>     acache;
    int8_t   * d_x_i8    = nullptr;
    size_t     cap_x_i8  = 0;
    uint16_t * d_x_sc    = nullptr;
    size_t     cap_x_sc  = 0;
    int16_t  * d_m7_xrel  = nullptr;
    size_t     cap_m7_xrel = 0;
    int16_t  * d_m7_tokq  = nullptr;
    size_t     cap_m7_tokq = 0;
    uint16_t * d_m7_toknz = nullptr;
    size_t     cap_m7_toknz = 0;
    uint16_t * d_m7_srms  = nullptr;
    size_t     cap_m7_srms = 0;
    uint16_t * d_k_lut    = nullptr;
    uint16_t * d_dst     = nullptr;
    size_t     cap_dst   = 0;
    int8_t   * d_b_i8    = nullptr;
    size_t     cap_b_i8  = 0;
    uint16_t * d_b_sc    = nullptr;
    size_t     cap_b_sc  = 0;
    uint16_t * d_fa_q     = nullptr;
    size_t     cap_fa_q   = 0;
    uint16_t * d_fa_k     = nullptr;
    size_t     cap_fa_k   = 0;
    uint16_t * d_fa_v     = nullptr;
    size_t     cap_fa_v   = 0;
    uint32_t * d_fa_cs    = nullptr;
    size_t     cap_fa_cs  = 0;
    uint32_t * d_fa_cl    = nullptr;
    size_t     cap_fa_cl  = 0;
    uint16_t * d_fa_sinks = nullptr;
    size_t     cap_fa_sinks = 0;
    uint16_t * d_aw_w     = nullptr;
    size_t     cap_aw_w   = 0;
    uint16_t * d_aw_g     = nullptr;
    size_t     cap_aw_g   = 0;
    uint16_t * d_bw_do    = nullptr;
    size_t     cap_bw_do  = 0;
    uint16_t * d_bw_pr    = nullptr;
    size_t     cap_bw_pr  = 0;
    uint16_t * d_bw_ds    = nullptr;
    size_t     cap_bw_ds  = 0;
    uint16_t * d_bw_rk    = nullptr;
    size_t     cap_bw_rk  = 0;
    uint16_t * d_bw_rv    = nullptr;
    size_t     cap_bw_rv  = 0;
    uint16_t * d_bw_dq    = nullptr;
    size_t     cap_bw_dq  = 0;
    uint16_t * d_bw_dk    = nullptr;
    size_t     cap_bw_dk  = 0;
    uint16_t * d_bw_dv    = nullptr;
    size_t     cap_bw_dv  = 0;
    size_t     vram_used = 0;
    size_t     vram_cap  = 0;

    void clear_wcache_locked() {
        for (auto & kv : wcache) {
            cudaFree(kv.second.d_w_i8);
            cudaFree(kv.second.d_w_scales);
            if (kv.second.d_row_scales) cudaFree(kv.second.d_row_scales);
        }
        wcache.clear();
        for (auto & kv : m7_wcache) {
            cudaFree(kv.second.d_raw_i8);
            cudaFree(kv.second.d_w_rel);
            cudaFree(kv.second.d_row_r_bias);
        }
        m7_wcache.clear();
        vram_used = 0;
    }

    ~ptlf_cuda_state() {
        clear_wcache_locked();
        for (auto & kv : acache) {
            cudaFree(kv.second.d_m_scales);
            cudaFree(kv.second.d_m_qs);
            cudaFree(kv.second.d_v_scales);
            cudaFree(kv.second.d_v_qs);
        }
        acache.clear();
        if (d_x_i8) cudaFree(d_x_i8);
        if (d_x_sc) cudaFree(d_x_sc);
        if (d_m7_xrel)  cudaFree(d_m7_xrel);
        if (d_m7_tokq)  cudaFree(d_m7_tokq);
        if (d_m7_toknz) cudaFree(d_m7_toknz);
        if (d_m7_srms)  cudaFree(d_m7_srms);
        if (d_k_lut)    cudaFree(d_k_lut);
        if (d_dst)  cudaFree(d_dst);
        if (d_b_i8) cudaFree(d_b_i8);
        if (d_b_sc) cudaFree(d_b_sc);
        if (d_fa_q) cudaFree(d_fa_q);
        if (d_fa_k) cudaFree(d_fa_k);
        if (d_fa_v) cudaFree(d_fa_v);
        if (d_fa_cs) cudaFree(d_fa_cs);
        if (d_fa_cl) cudaFree(d_fa_cl);
        if (d_fa_sinks) cudaFree(d_fa_sinks);
        if (d_aw_w) cudaFree(d_aw_w);
        if (d_aw_g) cudaFree(d_aw_g);
        if (d_bw_do) cudaFree(d_bw_do);
        if (d_bw_pr) cudaFree(d_bw_pr);
        if (d_bw_ds) cudaFree(d_bw_ds);
        if (d_bw_rk) cudaFree(d_bw_rk);
        if (d_bw_rv) cudaFree(d_bw_rv);
        if (d_bw_dq) cudaFree(d_bw_dq);
        if (d_bw_dk) cudaFree(d_bw_dk);
        if (d_bw_dv) cudaFree(d_bw_dv);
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
    // Upload Coq-proved bit-exact log1p/log1m LUTs to CUDA/HIP constant memory
    uint16_t h_log1p[PTLF_D_LOG_LUT_N];
    uint16_t h_log1m[PTLF_D_LOG_LUT_N];
    for (int i = 0; i < PTLF_D_LOG_LUT_N; ++i) {
        h_log1p[i] = (uint16_t) ptlf_ext_tbl_p16_log1p_lut_vals[i];
        h_log1m[i] = (uint16_t) ptlf_ext_tbl_p16_log1m_lut_vals[i];
    }
    if (cudaMemcpyToSymbol(ptlf_d_log1p_lut, h_log1p, sizeof(h_log1p)) != cudaSuccess ||
        cudaMemcpyToSymbol(ptlf_d_log1m_lut, h_log1m, sizeof(h_log1m)) != cudaSuccess) {
        cached = 0;
        return 0;
    }
    cached = 1;
    return 1;
}

extern "C" int ptlf_cuda_mul_run(uint16_t * dst, const uint16_t * a, const uint16_t * b, uint32_t n) {
    if (!ptlf_cuda_enabled() || !dst || !a || !b) return 0;
    if (n == 0) return 1;

    ptlf_cuda_state & st = get_state();
    std::lock_guard<std::mutex> lk(st.mu);

    if (!ensure_buf(&st.d_dst,  &st.cap_dst,  (size_t) n) ||
        !ensure_buf(&st.d_aw_w, &st.cap_aw_w, (size_t) n) ||
        !ensure_buf(&st.d_aw_g, &st.cap_aw_g, (size_t) n)) {
        return 0;
    }

    cudaMemcpy(st.d_aw_w, a, (size_t) n * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(st.d_aw_g, b, (size_t) n * sizeof(uint16_t), cudaMemcpyHostToDevice);

    uint32_t grid = (n + 255u) / 256u;
    ptlf_cuda_mul_kernel<<<grid, 256>>>(st.d_dst, st.d_aw_w, st.d_aw_g, n);

    return (cudaMemcpy(dst, st.d_dst, (size_t) n * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess) ? 1 : 0;
}

extern "C" int ptlf_cuda_add_run(uint16_t * dst, const uint16_t * a, const uint16_t * b, uint32_t n) {
    if (!ptlf_cuda_enabled() || !dst || !a || !b) return 0;
    if (n == 0) return 1;

    ptlf_cuda_state & st = get_state();
    std::lock_guard<std::mutex> lk(st.mu);

    if (!ensure_buf(&st.d_dst,  &st.cap_dst,  (size_t) n) ||
        !ensure_buf(&st.d_aw_w, &st.cap_aw_w, (size_t) n) ||
        !ensure_buf(&st.d_aw_g, &st.cap_aw_g, (size_t) n)) {
        return 0;
    }

    cudaMemcpy(st.d_aw_w, a, (size_t) n * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(st.d_aw_g, b, (size_t) n * sizeof(uint16_t), cudaMemcpyHostToDevice);

    uint32_t grid = (n + 255u) / 256u;
    ptlf_cuda_add_kernel<<<grid, 256>>>(st.d_dst, st.d_aw_w, st.d_aw_g, n);

    return (cudaMemcpy(dst, st.d_dst, (size_t) n * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess) ? 1 : 0;
}

extern "C" int ptlf_cuda_rmsnorm_run(
    uint16_t       * dst,
    const uint16_t * x,
    const uint16_t * gamma,
    uint16_t         eps,
    uint32_t         n_rows,
    uint32_t         n_cols) {
    if (!ptlf_cuda_enabled() || !dst || !x) return 0;
    if (n_rows == 0 || n_cols == 0) return 1;

    ptlf_cuda_state & st = get_state();
    std::lock_guard<std::mutex> lk(st.mu);

    const size_t elems = (size_t) n_rows * (size_t) n_cols;
    if (!ensure_buf(&st.d_dst,  &st.cap_dst,  elems) ||
        !ensure_buf(&st.d_aw_w, &st.cap_aw_w, elems) ||
        (gamma && !ensure_buf(&st.d_aw_g, &st.cap_aw_g, (size_t) n_cols))) {
        return 0;
    }

    cudaMemcpy(st.d_aw_w, x, elems * sizeof(uint16_t), cudaMemcpyHostToDevice);
    if (gamma) {
        cudaMemcpy(st.d_aw_g, gamma, (size_t) n_cols * sizeof(uint16_t), cudaMemcpyHostToDevice);
    }

    ptlf_cuda_rmsnorm_kernel<<<n_rows, 32>>>(
        st.d_dst, st.d_aw_w, gamma ? st.d_aw_g : nullptr, eps, n_rows, n_cols);

    return (cudaMemcpy(dst, st.d_dst, elems * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess) ? 1 : 0;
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
#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__)
    } else if (n_tokens >= 16) {
        dim3 grid((n_rows + 15u) / 16u, (n_tokens + 15u) / 16u);
        ptlf_cuda_m_gemm_wmma_kernel<<<grid, 32>>>(
            st.d_dst, we.d_w_i8, we.d_w_scales, we.d_row_scales,
            st.d_x_i8, st.d_x_sc, s_T, had5_scale, n_rows, n_tokens, nb);
#endif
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

#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__)
    if (M >= 16) {
        dim3 grid((N + 15u) / 16u, (M + 15u) / 16u);
        ptlf_cuda_m_gemm_wmma_kernel<<<grid, 32>>>(
            st.d_dst, st.d_b_i8, st.d_b_sc, nullptr,
            st.d_x_i8, st.d_x_sc, PTLF_ONE16, unrot_scale, N, M, nb);
    } else
#endif
    {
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

extern "C" int ptlf_cuda_pack_weights_gpu(
    const void     * cache_key,
    const uint16_t * data,
    const uint16_t * gamma,
    const int8_t   * level_i8_128,
    size_t           n_rows,
    size_t           n_cols,
    int              B,
    uint16_t       * out_s_T) {
    if (!ptlf_cuda_enabled() || !cache_key || !data || !level_i8_128 || !out_s_T) return 0;
    if (n_rows == 0 || n_cols == 0 || B < 2 || B > 7) return 0;

    ptlf_cuda_state & st = get_state();
    std::lock_guard<std::mutex> lk(st.mu);

    const size_t nb        = (n_cols + 31) / 32;
    const size_t w_elems   = n_rows * nb * 32;
    const size_t wsc_elems = n_rows * nb;
    const size_t need_bytes = w_elems + wsc_elems * sizeof(uint16_t) + n_rows * sizeof(uint16_t);
    if (st.vram_cap > 0 && st.vram_used + need_bytes > st.vram_cap) {
        return 0;
    }

    const size_t src_elems = n_rows * n_cols;
    uint16_t * d_src   = nullptr;
    uint16_t * d_gamma = nullptr;
    int8_t   * d_lvl   = nullptr;
    uint32_t * d_max   = nullptr;

    ptlf_cuda_wcache_entry e = { nullptr, nullptr, nullptr, need_bytes };
    if (cudaMalloc((void **) &d_src, src_elems * sizeof(uint16_t)) != cudaSuccess ||
        (gamma && cudaMalloc((void **) &d_gamma, n_cols * sizeof(uint16_t)) != cudaSuccess) ||
        cudaMalloc((void **) &d_lvl, 128) != cudaSuccess ||
        cudaMalloc((void **) &d_max, sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc((void **) &e.d_w_i8, w_elems) != cudaSuccess ||
        cudaMalloc((void **) &e.d_w_scales, wsc_elems * sizeof(uint16_t)) != cudaSuccess ||
        cudaMalloc((void **) &e.d_row_scales, n_rows * sizeof(uint16_t)) != cudaSuccess) {
        if (d_src) cudaFree(d_src);
        if (d_gamma) cudaFree(d_gamma);
        if (d_lvl) cudaFree(d_lvl);
        if (d_max) cudaFree(d_max);
        if (e.d_w_i8) cudaFree(e.d_w_i8);
        if (e.d_w_scales) cudaFree(e.d_w_scales);
        if (e.d_row_scales) cudaFree(e.d_row_scales);
        return 0;
    }

    cudaMemcpy(d_src, data, src_elems * sizeof(uint16_t), cudaMemcpyHostToDevice);
    if (gamma) {
        cudaMemcpy(d_gamma, gamma, n_cols * sizeof(uint16_t), cudaMemcpyHostToDevice);
    }
    cudaMemcpy(d_lvl, level_i8_128, 128, cudaMemcpyHostToDevice);
    cudaMemset(d_max, 0, sizeof(uint32_t));

    uint32_t max_blocks = (uint32_t) ((src_elems + 255) / 256);
    if (max_blocks > 1024u) max_blocks = 1024u;
    ptlf_cuda_max_r_kernel<<<max_blocks, 256>>>(d_max, d_src, src_elems);

    uint32_t max_d32 = 0;
    cudaMemcpy(&max_d32, d_max, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    uint16_t max_d = (uint16_t) max_d32;
    uint16_t max_g = gamma ? p16_max_r_vec(gamma, n_cols) : PTLF_ONE16;
    uint16_t s_T   = p16_add(p16_mul(max_d, max_g), PTLF_ONE16);
    *out_s_T = s_T;

    ptlf_cuda_pack_weights_kernel<<<(uint32_t) n_rows, 256>>>(
        e.d_w_i8, e.d_w_scales, e.d_row_scales,
        d_src, d_gamma, d_lvl,
        s_T, (uint32_t) n_rows, (uint32_t) n_cols, (uint32_t) nb, B);

    cudaError_t err = cudaDeviceSynchronize();
    cudaFree(d_src);
    if (d_gamma) cudaFree(d_gamma);
    cudaFree(d_lvl);
    cudaFree(d_max);

    if (err != cudaSuccess) {
        cudaFree(e.d_w_i8);
        cudaFree(e.d_w_scales);
        cudaFree(e.d_row_scales);
        return 0;
    }

    st.vram_used += need_bytes;
    st.wcache[cache_key] = e;
    return 1;
}

extern "C" int ptlf_cuda_flash_attn_run(
    uint16_t       * dst,
    const uint16_t * q,
    const uint16_t * k,
    const uint16_t * v,
    const uint32_t * c_start,
    const uint32_t * c_len,
    const uint16_t * attn_sinks,
    uint16_t         attn_scale,
    uint32_t         n_tokens,
    uint32_t         n_kv,
    uint32_t         n_head,
    uint32_t         n_head_kv,
    uint32_t         hd) {
    if (!ptlf_cuda_enabled() || !dst || !q || !k || !v || !c_start || !c_len) return 0;
    if (n_tokens == 0 || n_kv == 0 || n_head == 0 || n_head_kv == 0 || hd == 0 || hd > 256u) return 0;

    ptlf_cuda_state & st = get_state();
    std::lock_guard<std::mutex> lk(st.mu);

    const size_t q_elems  = (size_t) n_tokens * (size_t) n_head * (size_t) hd;
    const size_t kv_elems = (size_t) n_kv * (size_t) n_head_kv * (size_t) hd;

    if (!ensure_buf(&st.d_dst,   &st.cap_dst,   q_elems) ||
        !ensure_buf(&st.d_fa_q,  &st.cap_fa_q,  q_elems) ||
        !ensure_buf(&st.d_fa_k,  &st.cap_fa_k,  kv_elems) ||
        !ensure_buf(&st.d_fa_v,  &st.cap_fa_v,  kv_elems) ||
        !ensure_buf(&st.d_fa_cs, &st.cap_fa_cs, (size_t) n_tokens) ||
        !ensure_buf(&st.d_fa_cl, &st.cap_fa_cl, (size_t) n_tokens) ||
        (attn_sinks && !ensure_buf(&st.d_fa_sinks, &st.cap_fa_sinks, (size_t) n_head))) {
        return 0;
    }

    cudaMemcpy(st.d_fa_q,  q,       q_elems * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(st.d_fa_k,  k,       kv_elems * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(st.d_fa_v,  v,       kv_elems * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(st.d_fa_cs, c_start, (size_t) n_tokens * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(st.d_fa_cl, c_len,   (size_t) n_tokens * sizeof(uint32_t), cudaMemcpyHostToDevice);
    if (attn_sinks) {
        cudaMemcpy(st.d_fa_sinks, attn_sinks, (size_t) n_head * sizeof(uint16_t), cudaMemcpyHostToDevice);
    }

    dim3 grid(n_head, n_tokens);
    ptlf_cuda_flash_attn_kernel<<<grid, 32>>>(
        st.d_dst, st.d_fa_q, st.d_fa_k, st.d_fa_v, st.d_fa_cs, st.d_fa_cl,
        attn_sinks ? st.d_fa_sinks : nullptr,
        attn_scale, n_tokens, n_head, n_head_kv, hd);

    cudaError_t err = cudaMemcpy(dst, st.d_dst, q_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost);
    return (err == cudaSuccess) ? 1 : 0;
}

extern "C" int ptlf_cuda_adamw_m7_run(
    uint16_t       * w,
    const uint16_t * g,
    uint16_t         lr,
    uint16_t         b1,
    uint16_t         b2,
    uint16_t         inv_1mb1t,
    uint16_t         inv_1mb2t,
    uint16_t         eps,
    uint16_t         wd,
    size_t           n,
    size_t           n_blocks) {
    if (!ptlf_cuda_enabled() || !w || !g || n == 0 || n_blocks == 0) return 0;
    if (n > 0xFFFFFFFFULL || n_blocks > 0xFFFFFFFFULL) return 0;

    ptlf_cuda_state & st = get_state();
    std::lock_guard<std::mutex> lk(st.mu);

    auto it = st.acache.find(w);
    if (it == st.acache.end() || it->second.n_elems != n) {
        if (it != st.acache.end()) {
            cudaFree(it->second.d_m_scales);
            cudaFree(it->second.d_m_qs);
            cudaFree(it->second.d_v_scales);
            cudaFree(it->second.d_v_qs);
            st.vram_used = (st.vram_used >= it->second.n_bytes) ? (st.vram_used - it->second.n_bytes) : 0;
            st.acache.erase(it);
        }
        const size_t need_bytes = 2 * n_blocks * sizeof(uint16_t) + 2 * n * sizeof(uint8_t);
        if (st.vram_cap > 0 && st.vram_used + need_bytes > st.vram_cap) {
            return 0;
        }
        ptlf_cuda_adamw_entry ae = { nullptr, nullptr, nullptr, nullptr, n, need_bytes };
        if (cudaMalloc((void **) &ae.d_m_scales, n_blocks * sizeof(uint16_t)) != cudaSuccess ||
            cudaMalloc((void **) &ae.d_m_qs,     n * sizeof(uint8_t)) != cudaSuccess ||
            cudaMalloc((void **) &ae.d_v_scales, n_blocks * sizeof(uint16_t)) != cudaSuccess ||
            cudaMalloc((void **) &ae.d_v_qs,     n * sizeof(uint8_t)) != cudaSuccess) {
            if (ae.d_m_scales) cudaFree(ae.d_m_scales);
            if (ae.d_m_qs)     cudaFree(ae.d_m_qs);
            if (ae.d_v_scales) cudaFree(ae.d_v_scales);
            if (ae.d_v_qs)     cudaFree(ae.d_v_qs);
            return 0;
        }
        cudaMemset(ae.d_m_scales, 0, n_blocks * sizeof(uint16_t));
        cudaMemset(ae.d_m_qs,     0, n * sizeof(uint8_t));
        cudaMemset(ae.d_v_scales, 0, n_blocks * sizeof(uint16_t));
        cudaMemset(ae.d_v_qs,     0, n * sizeof(uint8_t));
        st.vram_used += need_bytes;
        it = st.acache.emplace(w, ae).first;
    }

    if (!ensure_buf(&st.d_aw_w, &st.cap_aw_w, n) ||
        !ensure_buf(&st.d_aw_g, &st.cap_aw_g, n)) {
        return 0;
    }

    cudaMemcpy(st.d_aw_w, w, n * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(st.d_aw_g, g, n * sizeof(uint16_t), cudaMemcpyHostToDevice);

    const ptlf_cuda_adamw_entry & ae = it->second;
    uint32_t grid = (uint32_t) ((n_blocks + 255) / 256);
    ptlf_cuda_adamw_m7_kernel<<<grid, 256>>>(
        st.d_aw_w, ae.d_m_scales, ae.d_m_qs, ae.d_v_scales, ae.d_v_qs,
        st.d_aw_g, lr, b1, b2, inv_1mb1t, inv_1mb2t, eps, wd,
        (uint32_t) n, (uint32_t) n_blocks);

    cudaError_t err = cudaMemcpy(w, st.d_aw_w, n * sizeof(uint16_t), cudaMemcpyDeviceToHost);
    return (err == cudaSuccess) ? 1 : 0;
}

extern "C" int ptlf_cuda_rung_step_run(
    uint16_t       * w,
    const uint16_t * g,
    int32_t          delta_r,
    size_t           n) {
    if (!ptlf_cuda_enabled() || !w || !g) return 0;
    if (n == 0 || delta_r <= 0) return 1;

    ptlf_cuda_state & st = get_state();
    std::lock_guard<std::mutex> lk(st.mu);

    if (!ensure_buf(&st.d_aw_w, &st.cap_aw_w, n) ||
        !ensure_buf(&st.d_aw_g, &st.cap_aw_g, n)) {
        return 0;
    }

    cudaMemcpy(st.d_aw_w, w, n * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(st.d_aw_g, g, n * sizeof(uint16_t), cudaMemcpyHostToDevice);

    uint32_t grid = (uint32_t) ((n + 255) / 256);
    ptlf_cuda_rung_step_kernel<<<grid, 256>>>(st.d_aw_w, st.d_aw_g, delta_r, n);

    cudaError_t err = cudaMemcpy(w, st.d_aw_w, n * sizeof(uint16_t), cudaMemcpyDeviceToHost);
    return (err == cudaSuccess) ? 1 : 0;
}

extern "C" int ptlf_cuda_attn_bwd_sw_run(
    uint16_t       * dq,
    uint16_t       * dk,
    uint16_t       * dv,
    const uint16_t * dout,
    const uint16_t * q,
    const uint16_t * k,
    const uint16_t * v,
    const uint16_t * radix_k,
    const uint16_t * radix_v,
    size_t           radix_len,
    const uint16_t * probs,
    size_t           probs_stride,
    size_t           attn_window,
    int              n_head,
    int              n_head_kv,
    int              head_dim,
    uint16_t         attn_scale,
    size_t           n_tokens) {
    if (!ptlf_cuda_enabled() || !dq || !dk || !dv || !dout || !q || !k || !v || !probs) return 0;
    if (head_dim <= 0 || head_dim > 256 || n_head <= 0 || n_head_kv <= 0 || n_tokens == 0) return 0;

    const size_t q_elems  = n_tokens * (size_t) n_head * (size_t) head_dim;
    const size_t kv_elems = n_tokens * (size_t) n_head_kv * (size_t) head_dim;
    const size_t pr_elems = (size_t) n_head * n_tokens * probs_stride;
    const size_t r_len    = (radix_k && radix_v && attn_window > 0) ? radix_len : 0;
    const size_t rk_elems = r_len * (size_t) n_head_kv * (size_t) head_dim;

    ptlf_cuda_state & st = get_state();
    std::lock_guard<std::mutex> lk(st.mu);

    if (!ensure_buf(&st.d_fa_q,  &st.cap_fa_q,  q_elems)  ||
        !ensure_buf(&st.d_fa_k,  &st.cap_fa_k,  kv_elems) ||
        !ensure_buf(&st.d_fa_v,  &st.cap_fa_v,  kv_elems) ||
        !ensure_buf(&st.d_bw_do, &st.cap_bw_do, q_elems)  ||
        !ensure_buf(&st.d_bw_pr, &st.cap_bw_pr, pr_elems) ||
        !ensure_buf(&st.d_bw_ds, &st.cap_bw_ds, pr_elems) ||
        !ensure_buf(&st.d_bw_dq, &st.cap_bw_dq, q_elems)  ||
        !ensure_buf(&st.d_bw_dk, &st.cap_bw_dk, kv_elems) ||
        !ensure_buf(&st.d_bw_dv, &st.cap_bw_dv, kv_elems)) {
        return 0;
    }
    if (rk_elems > 0) {
        if (!ensure_buf(&st.d_bw_rk, &st.cap_bw_rk, rk_elems) ||
            !ensure_buf(&st.d_bw_rv, &st.cap_bw_rv, rk_elems)) {
            return 0;
        }
        cudaMemcpy(st.d_bw_rk, radix_k, rk_elems * sizeof(uint16_t), cudaMemcpyHostToDevice);
        cudaMemcpy(st.d_bw_rv, radix_v, rk_elems * sizeof(uint16_t), cudaMemcpyHostToDevice);
    }

    cudaMemcpy(st.d_fa_q,  q,     q_elems  * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(st.d_fa_k,  k,     kv_elems * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(st.d_fa_v,  v,     kv_elems * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(st.d_bw_do, dout,  q_elems  * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(st.d_bw_pr, probs, pr_elems * sizeof(uint16_t), cudaMemcpyHostToDevice);

    dim3 grid1((uint32_t) n_head, (uint32_t) n_tokens);
    ptlf_cuda_attn_bwd_phase1_kernel<<<grid1, 32>>>(
        st.d_bw_dq, st.d_bw_ds, st.d_bw_do, st.d_fa_k, st.d_fa_v,
        rk_elems ? st.d_bw_rk : nullptr, rk_elems ? st.d_bw_rv : nullptr, (uint32_t) r_len,
        st.d_bw_pr, (uint32_t) probs_stride, (uint32_t) attn_window,
        attn_scale, (uint32_t) n_tokens, (uint32_t) n_head, (uint32_t) n_head_kv, (uint32_t) head_dim);

    dim3 grid2((uint32_t) n_head_kv, (uint32_t) n_tokens);
    ptlf_cuda_attn_bwd_phase2_kernel<<<grid2, 32>>>(
        st.d_bw_dk, st.d_bw_dv, st.d_bw_do, st.d_fa_q, st.d_bw_pr, st.d_bw_ds,
        (uint32_t) probs_stride, (uint32_t) attn_window, (uint32_t) r_len,
        (uint32_t) n_tokens, (uint32_t) n_head, (uint32_t) n_head_kv, (uint32_t) head_dim);

    cudaError_t e1 = cudaMemcpy(dq, st.d_bw_dq, q_elems  * sizeof(uint16_t), cudaMemcpyDeviceToHost);
    cudaError_t e2 = cudaMemcpy(dk, st.d_bw_dk, kv_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost);
    cudaError_t e3 = cudaMemcpy(dv, st.d_bw_dv, kv_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost);
    return (e1 == cudaSuccess && e2 == cudaSuccess && e3 == cudaSuccess) ? 1 : 0;
}

extern "C" int ptlf_cuda_m7_tiled_gemm_run(
    uint16_t       * dst,
    const int8_t   * raw_i8,
    const int16_t  * w_rel,
    const int32_t  * row_r_bias,
    uint16_t         s_T,
    const int8_t   * x_i8,
    const int16_t  * x_rel,
    const int16_t  * tok_q,
    const uint16_t * tok_nz,
    const uint16_t * s_rms,
    uint32_t         n_rows,
    uint32_t         n_rows4,
    uint32_t         n_tokens,
    uint32_t         nb,
    int32_t          sh_chunk) {
    if (!ptlf_cuda_enabled() || !dst || !raw_i8 || !w_rel || !row_r_bias || !x_i8 || !x_rel || !tok_q || !tok_nz) {
        return 0;
    }
    if (n_rows == 0 || n_tokens == 0 || nb == 0) {
        return 1;
    }
    if (n_rows4 < n_rows) {
        n_rows4 = ((n_rows + 3u) / 4u) * 4u;
    }

    ptlf_cuda_state & st = get_state();
    std::lock_guard<std::mutex> lk(st.mu);

    if (!st.d_k_lut) {
        uint16_t h_k_lut[PTLF_D_K_LUT_N];
        for (int i = 0; i < PTLF_D_K_LUT_N; ++i) {
            h_k_lut[i] = (uint16_t) ptlf_ext_tbl_p16_k_lut_vals[i];
        }
        if (cudaMalloc((void **) &st.d_k_lut, PTLF_D_K_LUT_N * sizeof(uint16_t)) != cudaSuccess ||
            cudaMemcpy(st.d_k_lut, h_k_lut, PTLF_D_K_LUT_N * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            if (st.d_k_lut) { cudaFree(st.d_k_lut); st.d_k_lut = nullptr; }
            return 0;
        }
    }

    const size_t raw_bytes  = (size_t) n_rows4 * (size_t) nb * 32u;
    const size_t wrel_elems = (size_t) n_rows4 * (size_t) nb;
    const size_t bias_elems = (size_t) n_rows4;

    auto it = st.m7_wcache.find(raw_i8);
    if (it == st.m7_wcache.end()) {
        const size_t need_bytes = raw_bytes + wrel_elems * sizeof(int16_t) + bias_elems * sizeof(int32_t);
        if (st.vram_cap > 0 && st.vram_used + need_bytes > st.vram_cap) {
            st.clear_wcache_locked();
        }
        ptlf_cuda_m7_wcache_entry e = { nullptr, nullptr, nullptr, need_bytes };
        if (cudaMalloc((void **) &e.d_raw_i8, raw_bytes) != cudaSuccess ||
            cudaMalloc((void **) &e.d_w_rel, wrel_elems * sizeof(int16_t)) != cudaSuccess ||
            cudaMalloc((void **) &e.d_row_r_bias, bias_elems * sizeof(int32_t)) != cudaSuccess) {
            if (e.d_raw_i8) cudaFree(e.d_raw_i8);
            if (e.d_w_rel) cudaFree(e.d_w_rel);
            if (e.d_row_r_bias) cudaFree(e.d_row_r_bias);
            return 0;
        }
        if (cudaMemcpy(e.d_raw_i8, raw_i8, raw_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(e.d_w_rel, w_rel, wrel_elems * sizeof(int16_t), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(e.d_row_r_bias, row_r_bias, bias_elems * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(e.d_raw_i8);
            cudaFree(e.d_w_rel);
            cudaFree(e.d_row_r_bias);
            return 0;
        }
        st.vram_used += need_bytes;
        it = st.m7_wcache.emplace(raw_i8, e).first;
    }

    const size_t x_elems    = (size_t) n_tokens * (size_t) nb * 32u;
    const size_t xrel_elems = (size_t) n_tokens * (size_t) nb;
    const size_t dst_elems  = (size_t) n_tokens * (size_t) n_rows;

    if (!ensure_buf(&st.d_x_i8,    &st.cap_x_i8,    x_elems) ||
        !ensure_buf(&st.d_m7_xrel, &st.cap_m7_xrel, xrel_elems) ||
        !ensure_buf(&st.d_dst,     &st.cap_dst,     dst_elems)) {
        return 0;
    }

    cudaMemcpy(st.d_x_i8,    x_i8,  x_elems,                      cudaMemcpyHostToDevice);
    cudaMemcpy(st.d_m7_xrel, x_rel, xrel_elems * sizeof(int16_t), cudaMemcpyHostToDevice);

    const int16_t  * d_tq  = nullptr;
    const uint16_t * d_tnz = nullptr;
    const uint16_t * d_srm = nullptr;
    int16_t  tq0  = tok_q[0];
    uint16_t tnz0 = tok_nz[0];
    uint16_t srm0 = s_rms ? s_rms[0] : PTLF_ONE16;
    if (n_tokens > 1) {
        if (!ensure_buf(&st.d_m7_tokq,  &st.cap_m7_tokq,  (size_t) n_tokens) ||
            !ensure_buf(&st.d_m7_toknz, &st.cap_m7_toknz, (size_t) n_tokens) ||
            (s_rms && !ensure_buf(&st.d_m7_srms, &st.cap_m7_srms, (size_t) n_tokens))) {
            return 0;
        }
        cudaMemcpy(st.d_m7_tokq,  tok_q,  (size_t) n_tokens * sizeof(int16_t),  cudaMemcpyHostToDevice);
        cudaMemcpy(st.d_m7_toknz, tok_nz, (size_t) n_tokens * sizeof(uint16_t), cudaMemcpyHostToDevice);
        d_tq  = st.d_m7_tokq;
        d_tnz = st.d_m7_toknz;
        if (s_rms) {
            cudaMemcpy(st.d_m7_srms, s_rms, (size_t) n_tokens * sizeof(uint16_t), cudaMemcpyHostToDevice);
            d_srm = st.d_m7_srms;
        }
    }

    const ptlf_cuda_m7_wcache_entry & we = it->second;
    dim3 grid((n_rows + 3u) / 4u, n_tokens);
    ptlf_cuda_m7_tiled_gemm_kernel<<<grid, 128>>>(
        st.d_dst, we.d_raw_i8, we.d_w_rel, we.d_row_r_bias, st.d_k_lut,
        s_T, st.d_x_i8, st.d_m7_xrel, d_tq, d_tnz, d_srm,
        tq0, tnz0, srm0,
        n_rows, n_tokens, nb, sh_chunk);

    return (cudaMemcpy(dst, st.d_dst, dst_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess) ? 1 : 0;
}
