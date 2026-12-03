// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF.
#pragma once

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Returns 1 if PTLF_CUDA=1 is set and a CUDA device is available, else 0.
int ptlf_cuda_enabled(void);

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

#ifdef __cplusplus
}
#endif
