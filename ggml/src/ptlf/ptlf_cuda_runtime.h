// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF.
#pragma once

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Returns 1 if PTLF_CUDA=1 is set and a CUDA/HIP device is available, else 0.
int ptlf_cuda_enabled(void);

// Elementwise PTLF16 multiply on CUDA/HIP GPU: dst[i] = a[i] * b[i].
int ptlf_cuda_mul_run(uint16_t * dst, const uint16_t * a, const uint16_t * b, uint32_t n);

// Elementwise PTLF16 add on CUDA/HIP GPU (uses constant-memory log1p/log1m LUTs).
int ptlf_cuda_add_run(uint16_t * dst, const uint16_t * a, const uint16_t * b, uint32_t n);

// Row-wise PTLF16 RMSNorm on CUDA/HIP GPU (uses 32-lane sub-warp butterfly reduction).
int ptlf_cuda_rmsnorm_run(
    uint16_t       * dst,
    const uint16_t * x,
    const uint16_t * gamma,
    uint16_t         eps,
    uint32_t         n_rows,
    uint32_t         n_cols);

// Run m-format GEMM/GEMV on CUDA GPU (DP4A for n_tokens < 16, INT8 WMMA Tensor Core for n_tokens >= 16).
// Returns 1 on success, 0 to fall back to CPU.
int ptlf_cuda_m_gemm_run(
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
    uint32_t         nb);

// Run unrotated PTLF16 training GEMM C[M, N] = A[M, K] * B^T[K, N] on CUDA INT8 Tensor Cores.
// Returns 1 on success, 0 to fall back to CPU/AMX.
int ptlf_cuda_train_gemm_run(
    uint16_t       * dst,
    const int8_t   * a_i8,
    const uint16_t * a_scales,
    const int8_t   * b_i8,
    const uint16_t * b_scales,
    uint16_t         unrot_scale,
    uint32_t         M,
    uint32_t         N,
    uint32_t         nb);

// Pack a PTLF16 weight matrix into rotated mB (B in [2..7]) format on CUDA GPU,
// caching (d_w_i8, d_w_scales, d_row_scales) directly in VRAM keyed by cache_key.
// Returns 1 on success (sets *out_s_T), 0 to fall back to CPU packing.
int ptlf_cuda_pack_weights_gpu(
    const void     * cache_key,
    const uint16_t * data,
    const uint16_t * gamma,
    const int8_t   * level_i8_128,
    size_t           n_rows,
    size_t           n_cols,
    int              B,
    uint16_t       * out_s_T);

// Run pure-integer tiled online-softmax FlashAttention on CUDA GPU (B_c = 32, O(1) shared memory).
// Returns 1 on success, 0 to fall back to CPU.
int ptlf_cuda_flash_attn_run(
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
    uint32_t         hd);

// Run pure-integer m7-state AdamW update on CUDA GPU with VRAM-resident m/v states keyed by w.
// Returns 1 on success, 0 to fall back to CPU.
int ptlf_cuda_adamw_m7_run(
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
    size_t           n_blocks);

// Run stateless warmup-free rung-lattice update on CUDA GPU (0 bytes VRAM optimizer state).
// Returns 1 on success, 0 to fall back to CPU.
int ptlf_cuda_rung_step_run(
    uint16_t       * w,
    const uint16_t * g,
    int32_t          delta_r,
    size_t           n);

// Run 2-phase causal GQA attention backward (sliding window + stop-grad Radix KV) on CUDA GPU.
// Returns 1 on success, 0 to fall back to CPU.
int ptlf_cuda_attn_bwd_sw_run(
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
    size_t           n_tokens);

// Run native 4-row tiled m7 GEMM/GEMV on CUDA/HIP GPU (bit-exact with CPU ptlf_gemm_tile4x1_q8).
// Caches (d_raw_i8, d_w_rel, d_row_r_bias) in VRAM keyed by raw_i8.
// Returns 1 on success, 0 to fall back to CPU.
int ptlf_cuda_m7_tiled_gemm_run(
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
    int32_t          sh_chunk);

#ifdef __cplusplus
}
#endif
