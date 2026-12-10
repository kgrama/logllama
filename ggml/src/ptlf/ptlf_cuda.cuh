// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF.
// Pure-integer CUDA PTLF16 device primitives and kernels (zero float, zero double, zero int64_t).
#pragma once
#include <stdint.h>
#include <stddef.h>
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime.h>
#define cudaError_t              hipError_t
#define cudaSuccess              hipSuccess
#define cudaMalloc               hipMalloc
#define cudaFree                 hipFree
#define cudaMemcpy               hipMemcpy
#define cudaMemset               hipMemset
#define cudaMemcpyHostToDevice   hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost   hipMemcpyDeviceToHost
#define cudaMemcpyToSymbol(sym, src, sz) hipMemcpyToSymbol(HIP_SYMBOL(sym), (src), (sz))
#define cudaGetDeviceCount       hipGetDeviceCount
#define cudaDeviceSynchronize    hipDeviceSynchronize
#define cudaGetLastError         hipGetLastError
#define cudaGetDeviceProperties  hipGetDeviceProperties
#define cudaDeviceProp           hipDeviceProp_t
#define cudaMemGetInfo           hipMemGetInfo
#define __shfl_xor_sync(mask, v, d) __shfl_xor((v), (d), 32)
#define __shfl_sync(mask, v, l)     __shfl((v), (l), 32)
#define __syncwarp(mask)            __syncthreads()
__device__ __forceinline__ int32_t ptlf_hip_dp4a(int32_t a, int32_t b, int32_t c) {
    uint32_t ua = (uint32_t)a;
    uint32_t ub = (uint32_t)b;
    int32_t a0 = (int8_t)(ua & 0xFFu);
    int32_t a1 = (int8_t)((ua >> 8) & 0xFFu);
    int32_t a2 = (int8_t)((ua >> 16) & 0xFFu);
    int32_t a3 = (int8_t)((ua >> 24) & 0xFFu);
    int32_t b0 = (int8_t)(ub & 0xFFu);
    int32_t b1 = (int8_t)((ub >> 8) & 0xFFu);
    int32_t b2 = (int8_t)((ub >> 16) & 0xFFu);
    int32_t b3 = (int8_t)((ub >> 24) & 0xFFu);
    return c + (a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3);
}
#define __dp4a(a, b, c) ptlf_hip_dp4a((a), (b), (c))
#elif defined(__CUDACC__)
#include <mma.h>
#endif
#if !defined(PTLF_BIAS16)
#define PTLF_RUNGS16 256
#define PTLF_BIAS16 16384
#define PTLF_SIGN16 32768
#define PTLF_CODE_MAX16 32767
#define PTLF_ONE16 16384
#define PTLF_ADD_CUTOFF 14
#define PTLF_INV_LN_T16 16592
#endif
#define PTLF_D_LOG_LUT_N 2826
#define PTLF_D_K_LUT_N 430
#define PTLF_D_RUNG_INIT 14336
#if defined(__CUDACC__) || defined(__HIPCC__)
__device__ __constant__ uint16_t ptlf_d_log1p_lut[PTLF_D_LOG_LUT_N];
__device__ __constant__ uint16_t ptlf_d_log1m_lut[PTLF_D_LOG_LUT_N];
#else
extern uint16_t ptlf_d_log1p_lut[PTLF_D_LOG_LUT_N];
extern uint16_t ptlf_d_log1m_lut[PTLF_D_LOG_LUT_N];
#endif
__device__ __forceinline__ uint16_t ptlf_d_code_r(uint16_t c) {
    return ((uint16_t)((c & PTLF_CODE_MAX16)));
}
__device__ __forceinline__ int ptlf_d_code_neg(uint16_t c) {
    return ((c & PTLF_SIGN16) != 0);
}
__device__ __forceinline__ uint16_t ptlf_d_neg(uint16_t c) {
    return ((ptlf_d_code_r(c) == 0) ? 0 : ((uint16_t)((c ^ PTLF_SIGN16))));
}
__device__ __forceinline__ uint16_t ptlf_d_mul(uint16_t c1, uint16_t c2) {
    uint16_t r1 = ptlf_d_code_r(c1);
    uint16_t r2 = ptlf_d_code_r(c2);
    if (((r1 == 0) || (r2 == 0))) {
        return 0;
    }
    int neg = (ptlf_d_code_neg(c1) ^ ptlf_d_code_neg(c2));
    int32_t r_raw = ((((int32_t)(r1)) + ((int32_t)(r2))) - PTLF_BIAS16);
    uint16_t r = ((uint16_t)(((r_raw < 1) ? 1 : ((r_raw > PTLF_CODE_MAX16) ? PTLF_CODE_MAX16 : r_raw))));
    return (neg ? ((uint16_t)((PTLF_SIGN16 | r))) : r);
}
__device__ __forceinline__ uint16_t ptlf_d_div(uint16_t c1, uint16_t c2) {
    uint16_t r1 = ptlf_d_code_r(c1);
    uint16_t r2 = ptlf_d_code_r(c2);
    if (((r1 == 0) || (r2 == 0))) {
        return 0;
    }
    int neg = (ptlf_d_code_neg(c1) ^ ptlf_d_code_neg(c2));
    int32_t r_raw = ((((int32_t)(r1)) - ((int32_t)(r2))) + PTLF_BIAS16);
    uint16_t r = ((uint16_t)(((r_raw < 1) ? 1 : ((r_raw > PTLF_CODE_MAX16) ? PTLF_CODE_MAX16 : r_raw))));
    return (neg ? ((uint16_t)((PTLF_SIGN16 | r))) : r);
}
__device__ __forceinline__ uint16_t ptlf_d_shift_rung(int32_t dq, uint16_t c) {
    uint16_t r = ptlf_d_code_r(c);
    if ((r == 0)) {
        return 0;
    }
    int32_t r2 = (((int32_t)(r)) + (dq * PTLF_RUNGS16));
    uint16_t rc = ((uint16_t)(((r2 < 1) ? 1 : ((r2 > PTLF_CODE_MAX16) ? PTLF_CODE_MAX16 : r2))));
    return (ptlf_d_code_neg(c) ? ((uint16_t)((PTLF_SIGN16 | rc))) : rc);
}
__device__ __forceinline__ uint16_t ptlf_d_sqrt(uint16_t c) {
    uint16_t r = ptlf_d_code_r(c);
    if (((r == 0) || ptlf_d_code_neg(c))) {
        return 0;
    }
    int32_t e = (((int32_t)(r)) - PTLF_BIAS16);
    int32_t q_fl = ((e >= 0) ? (e / 2) : ((e - 1) / 2));
    int32_t rp = (PTLF_BIAS16 + q_fl);
    return ((uint16_t)(((rp < 1) ? 1 : ((rp > PTLF_CODE_MAX16) ? PTLF_CODE_MAX16 : rp))));
}
__device__ __forceinline__ uint16_t ptlf_d_rsqrt(uint16_t c) {
    uint16_t r = ptlf_d_code_r(c);
    if (((r == 0) || ptlf_d_code_neg(c))) {
        return 0;
    }
    int32_t e = (((int32_t)(r)) - PTLF_BIAS16);
    int32_t q_fl = ((e >= 0) ? (e / 2) : ((e - 1) / 2));
    int32_t rp = (PTLF_BIAS16 - q_fl);
    return ((uint16_t)(((rp < 1) ? 1 : ((rp > PTLF_CODE_MAX16) ? PTLF_CODE_MAX16 : rp))));
}
__device__ __forceinline__ int32_t ptlf_d_mant_poly3(int32_t k) {
    int32_t t1 = (((87 * k) >> 8) + 388);
    int32_t t2 = (((t1 * k) >> 8) + 1244);
    return (2048 + (((t2 * k) + 128) >> 8));
}
__device__ __forceinline__ int32_t ptlf_d_scale_down_binexp(int32_t s, int32_t d) {
    if ((d <= 0)) {
        return s;
    }
    if ((d >= PTLF_ADD_CUTOFF)) {
        return 0;
    }
    if ((d & 1)) {
        s = ((s * 1113) >> 11);
    }
    if ((d & 2)) {
        s = ((s * 605) >> 11);
    }
    if ((d & 4)) {
        s = ((s * 179) >> 11);
    }
    if ((d & 8)) {
        s = ((s * 16) >> 11);
    }
    return s;
}
__device__ __forceinline__ int32_t ptlf_d_inv_q_binexp(int32_t d) {
    return ptlf_d_scale_down_binexp(2048, d);
}
__device__ __forceinline__ void ptlf_d_acc_merge(int32_t * sum, int32_t * q, int32_t cs, int32_t cq) {
    if ((cs == 0)) {
        return;
    }
    int32_t as_ = (*sum);
    int32_t aq = (*q);
    if ((as_ == 0)) {
        as_ = cs;
        aq = cq;
    } else {
        int32_t q_new = ((aq >= cq) ? aq : cq);
        int32_t s_acc = ptlf_d_scale_down_binexp(as_, (q_new - aq));
        int32_t s_c = ptlf_d_scale_down_binexp(cs, (q_new - cq));
        as_ = (s_acc + s_c);
        aq = q_new;
    }
    int32_t a = ((as_ < 0) ? (-as_) : as_);
    while ((a >= 1048576)) {
        as_ = (((as_ >> 1) * 1113) >> 10);
        aq += 1;
        a = ((as_ < 0) ? (-as_) : as_);
    }
    (*sum) = as_;
    (*q) = aq;
}
__device__ __forceinline__ uint16_t ptlf_d_encode_mant(int neg, int32_t q_out, int32_t s) {
    if ((s <= 0)) {
        return 0;
    }
    while ((s >= 7714527)) {
        s = ((s >= 60000000) ? ((int32_t)(((((uint32_t)(s)) >> 12) * 2227u))) : (((s >> 6) * 2227) >> 6));
        (++q_out);
    }
    while ((s < 4194304)) {
        s = (((s >> 5) * 3767) >> 6);
        (--q_out);
        if ((s <= 0)) {
            return 0;
        }
    }
    int32_t target = (s >> 11);
    int32_t lo = 0;
    int32_t hi = 255;
    for (int step = 0; (step < 8); (++step)) {
        int32_t mid = (((lo + hi) + 1) >> 1);
        if ((ptlf_d_mant_poly3(mid) <= target)) {
            lo = mid;
        } else {
            hi = (mid - 1);
        }
    }
    int32_t r_raw = (((q_out * PTLF_RUNGS16) + lo) + PTLF_BIAS16);
    uint16_t r_out = ((uint16_t)(((r_raw < 1) ? 1 : ((r_raw > PTLF_CODE_MAX16) ? PTLF_CODE_MAX16 : r_raw))));
    return (neg ? ((uint16_t)((PTLF_SIGN16 | r_out))) : r_out);
}
__device__ __forceinline__ uint16_t ptlf_d_acc_finish(int32_t sum, int32_t q) {
    if ((sum == 0)) {
        return 0;
    }
    int neg = (sum < 0);
    int32_t s = (neg ? (-sum) : sum);
    while ((s >= 1048576)) {
        s = (((s >> 1) * 1113) >> 10);
        (++q);
    }
    return ptlf_d_encode_mant(neg, q, (s << 10));
}
__device__ __forceinline__ void ptlf_d_add_to_acc(int32_t * sum, int32_t * q, uint16_t c) {
    uint16_t r = ptlf_d_code_r(c);
    if ((r == 0)) {
        return;
    }
    int32_t cq = (((int32_t)((r >> 8))) - 64);
    int32_t val = (ptlf_d_mant_poly3(((int32_t)((r & 255)))) << 1);
    int32_t cs = (ptlf_d_code_neg(c) ? (-val) : val);
    ptlf_d_acc_merge(sum, q, cs, cq);
}
/* O(1) constant-memory LUT PTLF16 add (bit-exact with Coq p16_add_z) */
__device__ __forceinline__ uint16_t ptlf_d_add(uint16_t c1, uint16_t c2) {
    uint16_t r1 = ptlf_d_code_r(c1);
    uint16_t r2 = ptlf_d_code_r(c2);
    if ((r1 == 0)) {
        return ((r2 == 0) ? 0 : c2);
    }
    if ((r2 == 0)) {
        return c1;
    }
    int n1 = ptlf_d_code_neg(c1);
    int n2 = ptlf_d_code_neg(c2);
    if ((r1 < r2)) {
        uint16_t tr = r1;
        r1 = r2;
        r2 = tr;
        int tn = n1;
        n1 = n2;
        n2 = tn;
    }
    int32_t diff = ((int32_t)(r1)) - ((int32_t)(r2));
    if (((diff == 0) && (n1 != n2))) {
        return 0;
    }
    if ((diff >= 2825)) {
        return (n1 ? ((uint16_t)((PTLF_SIGN16 | r1))) : r1);
    }
    if ((n1 == n2)) {
        int32_t r_out = ((int32_t)(r1)) + ((int32_t)(ptlf_d_log1p_lut[diff]));
        uint16_t rc = ((uint16_t)((r_out > PTLF_CODE_MAX16) ? PTLF_CODE_MAX16 : r_out));
        return (n1 ? ((uint16_t)((PTLF_SIGN16 | rc))) : rc);
    }
    int32_t r_out = ((int32_t)(r1)) - ((int32_t)(ptlf_d_log1m_lut[diff]));
    if ((r_out <= 0)) {
        return 0;
    }
    uint16_t rc = ((uint16_t)(r_out));
    return (n1 ? ((uint16_t)((PTLF_SIGN16 | rc))) : rc);
}
__device__ __forceinline__ uint16_t ptlf_d_sub(uint16_t c1, uint16_t c2) {
    return ptlf_d_add(c1, ptlf_d_neg(c2));
}
/* Coq-proved stateless warmup-free rung-lattice update (ptlf_rung_step_z) */
__device__ __forceinline__ uint16_t ptlf_d_rung_step(uint16_t w, uint16_t g, int32_t delta_r) {
    uint16_t rg = ptlf_d_code_r(g);
    if (((rg == 0) || (delta_r <= 0))) {
        return w;
    }
    uint16_t rw = ptlf_d_code_r(w);
    int ng = ptlf_d_code_neg(g);
    int32_t dr = ((delta_r > PTLF_CODE_MAX16) ? PTLF_CODE_MAX16 : delta_r);
    if ((rw == 0)) {
        return (ng ? ((uint16_t)(PTLF_D_RUNG_INIT)) : ((uint16_t)((PTLF_SIGN16 | PTLF_D_RUNG_INIT))));
    }
    int nw = ptlf_d_code_neg(w);
    if ((nw == ng)) {
        int32_t r_out = ((int32_t)(rw)) - dr;
        if ((r_out <= 0)) {
            return 0;
        }
        uint16_t rc = ((uint16_t)(r_out));
        return (nw ? ((uint16_t)((PTLF_SIGN16 | rc))) : rc);
    }
    int32_t r_out = ((int32_t)(rw)) + dr;
    uint16_t rc = ((uint16_t)((r_out > PTLF_CODE_MAX16) ? PTLF_CODE_MAX16 : r_out));
    return (nw ? ((uint16_t)((PTLF_SIGN16 | rc))) : rc);
}
__device__ __forceinline__ uint16_t ptlf_d_of_pos_int(int32_t n) {
    if ((n <= 0)) {
        return 0;
    }
    if ((n == 1)) {
        return PTLF_ONE16;
    }
    int32_t q = 0;
    while ((n >= 8388608)) {
        n = ((n >> 12) * 2227);
        (++q);
    }
    while ((n >= 32768)) {
        n = ((((n >> 4) * 2227) + 128) >> 8);
        (++q);
    }
    while ((n >= 4096)) {
        n = (((n * 2227) + 2048) >> 12);
        (++q);
    }
    int32_t s = (n << 11);
    while ((s >= 3767)) {
        s = ((((s >> 4) * 2227) + 128) >> 8);
        (++q);
    }
    return ptlf_d_encode_mant(0, q, (s << 11));
}
__device__ __forceinline__ uint16_t ptlf_d_exp(uint16_t c) {
    uint16_t r = ptlf_d_code_r(c);
    if ((r == 0)) {
        return PTLF_ONE16;
    }
    uint16_t t = ptlf_d_mul(c, PTLF_INV_LN_T16);
    uint16_t rt = ptlf_d_code_r(t);
    if ((rt == 0)) {
        return PTLF_ONE16;
    }
    int neg = ptlf_d_code_neg(t);
    int32_t qt = (((int32_t)((rt >> 8))) - 64);
    int32_t kt = ((int32_t)((rt & 255)));
    if ((qt >= 7)) {
        return (neg ? 1 : PTLF_CODE_MAX16);
    }
    if ((qt < -13)) {
        return PTLF_ONE16;
    }
    int32_t mval = ptlf_d_mant_poly3(kt);
    if ((qt >= 0)) {
        for (int32_t i = 0; (i < qt); (++i)) {
            mval = ((mval * 3767) >> 11);
        }
    } else {
        mval = ((mval * ptlf_d_inv_q_binexp((-qt))) >> 11);
    }
    int32_t de = ((mval + 4) >> 3);
    int32_t rp = (neg ? (PTLF_BIAS16 - de) : (PTLF_BIAS16 + de));
    return ((uint16_t)(((rp < 1) ? 1 : ((rp > PTLF_CODE_MAX16) ? PTLF_CODE_MAX16 : rp))));
}
__device__ __forceinline__ uint16_t ptlf_d_ln(uint16_t c) {
    uint16_t r = ptlf_d_code_r(c);
    if ((r == 0)) {
        return ((uint16_t)((PTLF_SIGN16 | PTLF_CODE_MAX16)));
    }
    int32_t d = (((int32_t)(r)) - PTLF_BIAS16);
    if ((d == 0)) {
        return 0;
    }
    uint16_t abs_d = ptlf_d_of_pos_int(((d < 0) ? (-d) : d));
    uint16_t res = ptlf_d_div(abs_d, 18922);
    return ((d < 0) ? ptlf_d_neg(res) : res);
}
__device__ __forceinline__ uint16_t ptlf_d_sigmoid(uint16_t c) {
    return ptlf_d_div(PTLF_ONE16, ptlf_d_add(PTLF_ONE16, ptlf_d_exp(ptlf_d_neg(c))));
}
__device__ __forceinline__ uint16_t ptlf_d_silu(uint16_t c) {
    return ptlf_d_mul(c, ptlf_d_sigmoid(c));
}
__device__ __forceinline__ uint16_t ptlf_d_swiglu(uint16_t gate, uint16_t up) {
    return ptlf_d_mul(ptlf_d_silu(gate), up);
}
__device__ __forceinline__ int ptlf_d_gt(uint16_t a, uint16_t b) {
    uint16_t ra = ptlf_d_code_r(a);
    uint16_t rb = ptlf_d_code_r(b);
    int sa = ((ra == 0) ? 0 : (ptlf_d_code_neg(a) ? -1 : 1));
    int sb = ((rb == 0) ? 0 : (ptlf_d_code_neg(b) ? -1 : 1));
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
__device__ __forceinline__ void ptlf_d_warp_reduce_acc(int32_t * sum, int32_t * q) {
    for (int stride = 16; (stride >= 1); stride >>= 1) {
        int32_t os = __shfl_xor_sync(4294967295u, (*sum), stride);
        int32_t oq = __shfl_xor_sync(4294967295u, (*q), stride);
        ptlf_d_acc_merge(sum, q, os, oq);
    }
}
__device__ __forceinline__ void ptlf_d_bam_sincos(uint32_t angle, const uint16_t * sin_qtr, uint16_t * out_sin, uint16_t * out_cos) {
    uint32_t quad = (angle >> 30);
    uint32_t idx = ((angle >> 20) & 1023u);
    uint16_t s0 = sin_qtr[idx];
    uint16_t c0 = sin_qtr[(1024u - idx)];
    if ((quad == 0u)) {
        (*out_sin) = s0;
        (*out_cos) = c0;
    } else {
        if ((quad == 1u)) {
            (*out_sin) = c0;
            (*out_cos) = ptlf_d_neg(s0);
        } else {
            if ((quad == 2u)) {
                (*out_sin) = ptlf_d_neg(s0);
                (*out_cos) = ptlf_d_neg(c0);
            } else {
                (*out_sin) = ptlf_d_neg(c0);
                (*out_cos) = s0;
            }
        }
    }
}
__device__ __forceinline__ uint16_t ptlf_d_m7_dequant(uint16_t scale, uint8_t packed) {
    int32_t mag = ((int32_t)((packed & 127)));
    if (((scale == 0) || (mag == 0))) {
        return 0;
    }
    int32_t r2 = (((int32_t)(scale)) - ((127 - mag) * 16));
    uint16_t rc = ((uint16_t)(((r2 < 1) ? 1 : ((r2 > PTLF_CODE_MAX16) ? PTLF_CODE_MAX16 : r2))));
    return (((packed & 128) != 0) ? ((uint16_t)((PTLF_SIGN16 | rc))) : rc);
}
__device__ __forceinline__ uint8_t ptlf_d_m7_quant(uint16_t scale, uint16_t c) {
    uint16_t r = ptlf_d_code_r(c);
    if (((scale == 0) || (r == 0))) {
        return 0;
    }
    int32_t delta = ((scale <= r) ? 0 : ((int32_t)((scale - r))));
    int32_t idx = ((delta + 8) >> 4);
    if ((idx >= 127)) {
        return 0;
    }
    uint8_t mag = ((uint8_t)((127 - idx)));
    uint8_t sg = (ptlf_d_code_neg(c) ? ((uint8_t)(128)) : ((uint8_t)(0)));
    return ((uint8_t)((sg | mag)));
}
__global__ void ptlf_cuda_mul_kernel(uint16_t * dst, const uint16_t * a, const uint16_t * b, uint32_t n) {
    uint32_t idx = ((blockIdx.x * blockDim.x) + threadIdx.x);
    if ((idx < n)) {
        dst[idx] = ptlf_d_mul(a[idx], b[idx]);
    }
}
__global__ void ptlf_cuda_add_kernel(uint16_t * dst, const uint16_t * a, const uint16_t * b, uint32_t n) {
    uint32_t idx = ((blockIdx.x * blockDim.x) + threadIdx.x);
    if ((idx < n)) {
        dst[idx] = ptlf_d_add(a[idx], b[idx]);
    }
}
__global__ void ptlf_cuda_sub_kernel(uint16_t * dst, const uint16_t * a, const uint16_t * b, uint32_t n) {
    uint32_t idx = ((blockIdx.x * blockDim.x) + threadIdx.x);
    if ((idx < n)) {
        dst[idx] = ptlf_d_sub(a[idx], b[idx]);
    }
}
__global__ void ptlf_cuda_swiglu_kernel(uint16_t * dst, const uint16_t * gate, const uint16_t * up, uint32_t n) {
    uint32_t idx = ((blockIdx.x * blockDim.x) + threadIdx.x);
    if ((idx < n)) {
        dst[idx] = ptlf_d_swiglu(gate[idx], up[idx]);
    }
}
__global__ void ptlf_cuda_rmsnorm_kernel(uint16_t * dst, const uint16_t * x, const uint16_t * gamma, uint16_t eps, uint32_t n_rows, uint32_t n_cols) {
    __shared__ uint16_t s_irms[1];
    uint32_t row = blockIdx.x;
    uint32_t lane = (threadIdx.x & 31u);
    if (((row >= n_rows) || (n_cols == 0u))) {
        return;
    }
    const uint16_t * px = (x + (row * n_cols));
    uint16_t * pd = (dst + (row * n_cols));
    int32_t acc_s = 0;
    int32_t acc_q = 0;
    for (uint32_t i = lane; (i < n_cols); i += 32u) {
        uint16_t xi = px[i];
        ptlf_d_add_to_acc((&acc_s), (&acc_q), ptlf_d_mul(xi, xi));
    }
    ptlf_d_warp_reduce_acc((&acc_s), (&acc_q));
    if ((lane == 0u)) {
        uint16_t sum_sq = ptlf_d_acc_finish(acc_s, acc_q);
        uint16_t mean_sq = ptlf_d_div(sum_sq, ptlf_d_of_pos_int(((int32_t)(n_cols))));
        s_irms[0] = ptlf_d_rsqrt(ptlf_d_add(mean_sq, eps));
    }
    __syncthreads();
    uint16_t irms = s_irms[0];
    for (uint32_t i = lane; (i < n_cols); i += 32u) {
        uint16_t v = ptlf_d_mul(px[i], irms);
        pd[i] = (gamma ? ptlf_d_mul(v, gamma[i]) : v);
    }
}
__global__ void ptlf_cuda_rope_bam_kernel(uint16_t * dst, const uint16_t * x, const int32_t * pos, const uint32_t * rope_step, const uint16_t * sin_qtr, uint32_t n_tokens, uint32_t n_heads, uint32_t head_dim, uint32_t n_rot, int rope_type) {
    uint32_t h = blockIdx.x;
    uint32_t t = blockIdx.y;
    if (((h >= n_heads) || (t >= n_tokens))) {
        return;
    }
    uint32_t eff_rot = (((n_rot > 0u) && (n_rot <= head_dim)) ? n_rot : head_dim);
    uint32_t half = (eff_rot >> 1);
    int is_split = ((rope_type == 2) || ((rope_type == 8) || (rope_type == 40)));
    uint32_t base = (((t * n_heads) + h) * head_dim);
    uint32_t pos_u = ((uint32_t)(pos[t]));
    for (uint32_t j = threadIdx.x; (j < half); j += blockDim.x) {
        uint32_t ang = (pos_u * rope_step[j]);
        uint16_t s = 0;
        uint16_t c = 0;
        ptlf_d_bam_sincos(ang, sin_qtr, (&s), (&c));
        uint32_t i0 = (is_split ? j : (j << 1));
        uint32_t i1 = (is_split ? (j + half) : ((j << 1) + 1u));
        uint16_t x0 = x[(base + i0)];
        uint16_t x1 = x[(base + i1)];
        dst[(base + i0)] = ptlf_d_sub(ptlf_d_mul(x0, c), ptlf_d_mul(x1, s));
        dst[(base + i1)] = ptlf_d_add(ptlf_d_mul(x0, s), ptlf_d_mul(x1, c));
    }
    for (uint32_t k = (eff_rot + threadIdx.x); (k < head_dim); k += blockDim.x) {
        dst[(base + k)] = x[(base + k)];
    }
}
__global__ void ptlf_cuda_m_gemv_dp4a_kernel(uint16_t * dst, const int8_t * w_i8, const uint16_t * w_scales, const uint16_t * row_scales, const int8_t * x_i8, const uint16_t * x_scales, uint16_t s_T, uint16_t had5_scale, uint32_t n_rows, uint32_t nb) {
    uint32_t r = blockIdx.x;
    uint32_t lane = (threadIdx.x & 31u);
    if ((r >= n_rows)) {
        return;
    }
    const int32_t * w_row32 = ((const int32_t *)((w_i8 + ((r * nb) * 32u))));
    const uint16_t * w_sc = (w_scales + (r * nb));
    const int32_t * x_vec32 = ((const int32_t *)(x_i8));
    int32_t acc_s = 0;
    int32_t acc_q = 0;
    for (uint32_t b = lane; (b < nb); b += 32u) {
        const int32_t * wp = (w_row32 + (b * 8u));
        const int32_t * xp = (x_vec32 + (b * 8u));
        int32_t dot = 0;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (int i = 0; (i < 8); (++i)) {
            dot = __dp4a(wp[i], xp[i], dot);
        }
        if ((dot != 0)) {
            uint16_t rs = ptlf_d_code_r(ptlf_d_mul(w_sc[b], x_scales[b]));
            if ((rs != 0)) {
                int32_t cq = (((int32_t)((rs >> 8))) - 64);
                int32_t cs = ((dot * ptlf_d_mant_poly3(((int32_t)((rs & 255))))) >> 13);
                ptlf_d_acc_merge((&acc_s), (&acc_q), cs, cq);
            }
        }
    }
    ptlf_d_warp_reduce_acc((&acc_s), (&acc_q));
    if ((lane == 0u)) {
        uint16_t srt = (row_scales ? ptlf_d_mul(s_T, row_scales[r]) : s_T);
        uint16_t total_scale = ptlf_d_mul(srt, had5_scale);
        dst[r] = ptlf_d_mul(total_scale, ptlf_d_acc_finish(acc_s, acc_q));
    }
}
__global__ void ptlf_cuda_m_gemm_dp4a_kernel(uint16_t * dst, const int8_t * w_i8, const uint16_t * w_scales, const uint16_t * row_scales, const int8_t * x_i8, const uint16_t * x_scales, const int8_t * corr_i8, const uint16_t * corr_scales, const uint16_t * corr_modes, uint32_t corr_k, const int8_t * hx_i8, const uint16_t * hx_scales, uint32_t nb_pow2, uint16_t s_T, uint16_t had5_scale, uint32_t n_rows, uint32_t n_tokens, uint32_t nb) {
    uint32_t r = blockIdx.x;
    uint32_t t = blockIdx.y;
    uint32_t lane = (threadIdx.x & 31u);
    if (((r >= n_rows) || (t >= n_tokens))) {
        return;
    }
    const int32_t * w_row32 = ((const int32_t *)((w_i8 + ((r * nb) * 32u))));
    const uint16_t * w_sc = (w_scales + (r * nb));
    const int32_t * x_tok32 = ((const int32_t *)((x_i8 + ((t * nb) * 32u))));
    const uint16_t * x_sc = (x_scales + (t * nb));
    int32_t acc_s = 0;
    int32_t acc_q = 0;
    for (uint32_t b = lane; (b < nb); b += 32u) {
        const int32_t * wp = (w_row32 + (b * 8u));
        const int32_t * xp = (x_tok32 + (b * 8u));
        int32_t dot = 0;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (int i = 0; (i < 8); (++i)) {
            dot = __dp4a(wp[i], xp[i], dot);
        }
        if ((dot != 0)) {
            uint16_t rs = ptlf_d_code_r(ptlf_d_mul(w_sc[b], x_sc[b]));
            if ((rs != 0)) {
                int32_t cq = (((int32_t)((rs >> 8))) - 64);
                int32_t cs = ((dot * ptlf_d_mant_poly3(((int32_t)((rs & 255))))) >> 13);
                ptlf_d_acc_merge((&acc_s), (&acc_q), cs, cq);
            }
        }
    }
    if ((corr_i8 && ((corr_k > 0u) && hx_i8))) {
        for (uint32_t cj = lane; (cj < corr_k); cj += 32u) {
            uint32_t slot = ((r * corr_k) + cj);
            uint16_t cs_w = corr_scales[slot];
            if ((cs_w == 0)) {
                continue;
            }
            uint32_t cm = ((uint32_t)(corr_modes[slot]));
            const int32_t * cw32 = ((const int32_t *)((corr_i8 + (slot * 32u))));
            const int32_t * cx32 = ((const int32_t *)((hx_i8 + (((t * nb_pow2) + cm) * 32u))));
            int32_t cdot = 0;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
            for (int i = 0; (i < 8); (++i)) {
                cdot = __dp4a(cw32[i], cx32[i], cdot);
            }
            if ((cdot != 0)) {
                uint16_t crs = ptlf_d_code_r(ptlf_d_mul(cs_w, hx_scales[((t * nb_pow2) + cm)]));
                if ((crs != 0)) {
                    int32_t ccq = (((int32_t)((crs >> 8))) - 64);
                    int32_t ccs = ((cdot * ptlf_d_mant_poly3(((int32_t)((crs & 255))))) >> 13);
                    ptlf_d_acc_merge((&acc_s), (&acc_q), ccs, ccq);
                }
            }
        }
    }
    ptlf_d_warp_reduce_acc((&acc_s), (&acc_q));
    if ((lane == 0u)) {
        uint16_t srt = (row_scales ? ptlf_d_mul(s_T, row_scales[r]) : s_T);
        uint16_t total_scale = ptlf_d_mul(srt, had5_scale);
        dst[((t * n_rows) + r)] = ptlf_d_mul(total_scale, ptlf_d_acc_finish(acc_s, acc_q));
    }
}
__global__ void ptlf_cuda_m_gemm_wmma_kernel(uint16_t * dst, const int8_t * w_i8, const uint16_t * w_scales, const uint16_t * row_scales, const int8_t * x_i8, const uint16_t * x_scales, uint16_t s_T, uint16_t had5_scale, uint32_t n_rows, uint32_t n_tokens, uint32_t nb) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    __shared__ int8_t s_a[16][32];
    __shared__ int8_t s_b[16][32];
    __shared__ int32_t s_dots[256];
    __shared__ int32_t s_sum[256];
    __shared__ int32_t s_q[256];
    uint32_t t0 = (blockIdx.y * 16u);
    uint32_t r0 = (blockIdx.x * 16u);
    uint32_t lane = (threadIdx.x & 31u);
    for (uint32_t k = 0u; (k < 8u); (++k)) {
        uint32_t idx = ((k * 32u) + lane);
        s_sum[idx] = 0;
        s_q[idx] = 0;
    }
    for (uint32_t b = 0u; (b < nb); (++b)) {
        for (uint32_t ti = 0u; (ti < 16u); (++ti)) {
            uint32_t t = (t0 + ti);
            s_a[ti][lane] = ((t < n_tokens) ? x_i8[((((t * nb) + b) * 32u) + lane)] : ((int8_t)(0)));
        }
        for (uint32_t ri = 0u; (ri < 16u); (++ri)) {
            uint32_t r = (r0 + ri);
            s_b[ri][lane] = ((r < n_rows) ? w_i8[((((r * nb) + b) * 32u) + lane)] : ((int8_t)(0)));
        }
        __syncthreads();
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, signed char, nvcuda::wmma::row_major> fa;
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, signed char, nvcuda::wmma::col_major> fb;
        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, int> fc;
        nvcuda::wmma::fill_fragment(fc, 0);
        nvcuda::wmma::load_matrix_sync(fa, (&s_a[0][0]), 32u);
        nvcuda::wmma::load_matrix_sync(fb, (&s_b[0][0]), 32u);
        nvcuda::wmma::mma_sync(fc, fa, fb, fc);
        nvcuda::wmma::load_matrix_sync(fa, (&s_a[0][16]), 32u);
        nvcuda::wmma::load_matrix_sync(fb, (&s_b[0][16]), 32u);
        nvcuda::wmma::mma_sync(fc, fa, fb, fc);
        nvcuda::wmma::store_matrix_sync(s_dots, fc, 16u, nvcuda::wmma::mem_row_major);
        __syncthreads();
        for (uint32_t k = 0u; (k < 8u); (++k)) {
            uint32_t idx = ((k * 32u) + lane);
            uint32_t ti = (idx >> 4);
            uint32_t ri = (idx & 15u);
            uint32_t t = (t0 + ti);
            uint32_t r = (r0 + ri);
            if (((t < n_tokens) && (r < n_rows))) {
                int32_t dot = s_dots[idx];
                if ((dot != 0)) {
                    uint16_t rs = ptlf_d_code_r(ptlf_d_mul(w_scales[((r * nb) + b)], x_scales[((t * nb) + b)]));
                    if ((rs != 0)) {
                        int32_t cq = (((int32_t)((rs >> 8))) - 64);
                        int32_t cs = ((dot * ptlf_d_mant_poly3(((int32_t)((rs & 255))))) >> 13);
                        ptlf_d_acc_merge((&s_sum[idx]), (&s_q[idx]), cs, cq);
                    }
                }
            }
        }
    }
    for (uint32_t k = 0u; (k < 8u); (++k)) {
        uint32_t idx = ((k * 32u) + lane);
        uint32_t ti = (idx >> 4);
        uint32_t ri = (idx & 15u);
        uint32_t t = (t0 + ti);
        uint32_t r = (r0 + ri);
        if (((t < n_tokens) && (r < n_rows))) {
            uint16_t raw = ptlf_d_acc_finish(s_sum[idx], s_q[idx]);
            uint16_t sc = (row_scales ? ptlf_d_mul(s_T, row_scales[r]) : s_T);
            dst[((t * n_rows) + r)] = ptlf_d_mul(sc, ptlf_d_mul(had5_scale, raw));
        }
    }
#else
    ((void)(dst));
    ((void)(w_i8));
    ((void)(w_scales));
    ((void)(row_scales));
    ((void)(x_i8));
    ((void)(x_scales));
    ((void)(s_T));
    ((void)(had5_scale));
    ((void)(n_rows));
    ((void)(n_tokens));
    ((void)(nb));
#endif
}
__global__ void ptlf_cuda_softmax_kernel(uint16_t * dst, const uint16_t * x, const uint16_t * attn_sinks, uint32_t n_rows, uint32_t n_cols) {
    __shared__ uint16_t s_denom[1];
    uint32_t row = blockIdx.x;
    uint32_t lane = (threadIdx.x & 31u);
    if (((row >= n_rows) || (n_cols == 0u))) {
        return;
    }
    const uint16_t * px = (x + (row * n_cols));
    uint16_t * pd = (dst + (row * n_cols));
    uint16_t m = (attn_sinks ? attn_sinks[row] : px[0]);
    for (uint32_t i = lane; (i < n_cols); i += 32u) {
        if (ptlf_d_gt(px[i], m)) {
            m = px[i];
        }
    }
    for (int stride = 16; (stride >= 1); stride >>= 1) {
        uint16_t om = ((uint16_t)(__shfl_xor_sync(4294967295u, ((int32_t)(m)), stride)));
        if (ptlf_d_gt(om, m)) {
            m = om;
        }
    }
    int32_t acc_s = 0;
    int32_t acc_q = 0;
    for (uint32_t i = lane; (i < n_cols); i += 32u) {
        uint16_t ex = ptlf_d_exp(ptlf_d_sub(px[i], m));
        pd[i] = ex;
        ptlf_d_add_to_acc((&acc_s), (&acc_q), ex);
    }
    if ((attn_sinks && (lane == 0u))) {
        ptlf_d_add_to_acc((&acc_s), (&acc_q), ptlf_d_exp(ptlf_d_sub(attn_sinks[row], m)));
    }
    ptlf_d_warp_reduce_acc((&acc_s), (&acc_q));
    if ((lane == 0u)) {
        s_denom[0] = ptlf_d_acc_finish(acc_s, acc_q);
    }
    __syncthreads();
    uint16_t denom = s_denom[0];
    for (uint32_t i = lane; (i < n_cols); i += 32u) {
        pd[i] = ptlf_d_div(pd[i], denom);
    }
}
__global__ void ptlf_cuda_adamw_m7_kernel(uint16_t * w, uint16_t * m_scales, uint8_t * m_qs, uint16_t * v_scales, uint8_t * v_qs, const uint16_t * g, uint16_t lr, uint16_t b1, uint16_t b2, uint16_t inv_1mb1t, uint16_t inv_1mb2t, uint16_t eps, uint16_t wd, uint32_t n, uint32_t n_blocks) {
    uint32_t b = ((blockIdx.x * blockDim.x) + threadIdx.x);
    if ((b >= n_blocks)) {
        return;
    }
    uint32_t off = (b * 32u);
    uint32_t rem = (n - off);
    uint32_t len = ((rem < 32u) ? rem : 32u);
    uint16_t omb1 = ptlf_d_sub(PTLF_ONE16, b1);
    uint16_t omb2 = ptlf_d_sub(PTLF_ONE16, b2);
    uint16_t mb[32];
    uint16_t vb[32];
    uint16_t ms_in = m_scales[b];
    uint16_t vs_in = v_scales[b];
    uint16_t ms_out = 0;
    uint16_t vs_out = 0;
    for (uint32_t i = 0u; (i < len); (++i)) {
        uint32_t pos = (off + i);
        uint16_t mi_prev = (ms_in ? ptlf_d_m7_dequant(ms_in, m_qs[pos]) : 0);
        uint16_t vi_prev = (vs_in ? ptlf_d_m7_dequant(vs_in, v_qs[pos]) : 0);
        uint16_t gi = g[pos];
        uint16_t mi = ptlf_d_add(ptlf_d_mul(b1, mi_prev), ptlf_d_mul(omb1, gi));
        uint16_t vi = ptlf_d_add(ptlf_d_mul(b2, vi_prev), ptlf_d_mul(omb2, ptlf_d_mul(gi, gi)));
        mb[i] = mi;
        vb[i] = vi;
        uint16_t rm = ptlf_d_code_r(mi);
        if ((rm > ms_out)) {
            ms_out = rm;
        }
        uint16_t rv = ptlf_d_code_r(vi);
        if ((rv > vs_out)) {
            vs_out = rv;
        }
        uint16_t m_hat = ptlf_d_mul(mi, inv_1mb1t);
        uint16_t v_hat = ptlf_d_mul(vi, inv_1mb2t);
        uint16_t upd = ptlf_d_mul(m_hat, ptlf_d_rsqrt(ptlf_d_add(v_hat, eps)));
        if (wd) {
            upd = ptlf_d_add(upd, ptlf_d_mul(wd, w[pos]));
        }
        w[pos] = ptlf_d_sub(w[pos], ptlf_d_mul(lr, upd));
    }
    m_scales[b] = ms_out;
    v_scales[b] = vs_out;
    for (uint32_t i = 0u; (i < len); (++i)) {
        uint32_t pos = (off + i);
        m_qs[pos] = ptlf_d_m7_quant(ms_out, mb[i]);
        v_qs[pos] = ptlf_d_m7_quant(vs_out, vb[i]);
    }
}
__global__ void ptlf_cuda_max_r_kernel(uint32_t * out_max, const uint16_t * data, size_t n) {
    size_t idx = ((((size_t)(blockIdx.x)) * ((size_t)(blockDim.x))) + ((size_t)(threadIdx.x)));
    size_t stride = (((size_t)(gridDim.x)) * ((size_t)(blockDim.x)));
    uint32_t mx = 0u;
    for (size_t i = idx; (i < n); i += stride) {
        uint32_t rv = ((uint32_t)(ptlf_d_code_r(data[i])));
        if ((rv > mx)) {
            mx = rv;
        }
    }
    for (int d = 16; (d >= 1); d >>= 1) {
        uint32_t p = __shfl_xor_sync(4294967295u, mx, d);
        if ((p > mx)) {
            mx = p;
        }
    }
    if (((threadIdx.x & 31u) == 0u)) {
        atomicMax(out_max, mx);
    }
}
__global__ void ptlf_cuda_pack_weights_kernel(int8_t * dst_i8, uint16_t * dst_scales, uint16_t * dst_row_scales, const uint16_t * src, const uint16_t * gamma, const int8_t * level_i8, uint16_t s_T, uint32_t n_rows, uint32_t n_cols, uint32_t nb, int B) {
    uint32_t r = blockIdx.x;
    if ((r >= n_rows)) {
        return;
    }
    uint32_t tid = threadIdx.x;
    uint32_t warp = (tid >> 5u);
    uint32_t lane = (tid & 31u);
    size_t row_off = (((size_t)(r)) * ((size_t)(n_cols)));
    __shared__ uint32_t smax[8];
    __shared__ uint16_t s_r_sh[1];
    uint32_t rmax = 0u;
    for (uint32_t c = tid; (c < n_cols); c += 256u) {
        uint16_t v = src[(row_off + ((size_t)(c)))];
        if ((gamma != NULL)) {
            v = ptlf_d_mul(v, gamma[c]);
        }
        v = ptlf_d_div(v, s_T);
        uint32_t rv = ((uint32_t)(ptlf_d_code_r(v)));
        if ((rv > rmax)) {
            rmax = rv;
        }
    }
    for (int d = 16; (d >= 1); d >>= 1) {
        uint32_t p = __shfl_xor_sync(4294967295u, rmax, d);
        if ((p > rmax)) {
            rmax = p;
        }
    }
    if ((lane == 0u)) {
        smax[warp] = rmax;
    }
    __syncthreads();
    if ((tid == 0u)) {
        uint32_t bm = 0u;
        for (int w = 0; (w < 8); (++w)) {
            if ((smax[w] > bm)) {
                bm = smax[w];
            }
        }
        uint16_t sr = ptlf_d_add(((uint16_t)(bm)), PTLF_ONE16);
        dst_row_scales[r] = sr;
        s_r_sh[0] = sr;
    }
    __syncthreads();
    uint16_t s_r = s_r_sh[0];
    int32_t stride = (16 * (1 << (7 - B)));
    int32_t lvls = ((1 << B) - 1);
    int32_t half_stride = (stride >> 1);
    size_t row_blk = (((size_t)(r)) * ((size_t)(nb)));
    for (uint32_t b = warp; (b < nb); b += 8u) {
        uint32_t off = (b * 32u);
        uint32_t rem = (n_cols - off);
        uint32_t len = ((rem < 32u) ? rem : 32u);
        uint32_t si = lane;
        if ((len < 32u)) {
            uint32_t period = (2u * len);
            uint32_t m = (lane % period);
            si = ((m < len) ? m : ((period - 1u) - m));
        }
        uint32_t col = (off + si);
        uint16_t v = src[(row_off + ((size_t)(col)))];
        if ((gamma != NULL)) {
            v = ptlf_d_mul(v, gamma[col]);
        }
        v = ptlf_d_div(ptlf_d_div(v, s_T), s_r);
        if ((((2272753800u >> lane) & 1u) != 0u)) {
            v = ptlf_d_neg(v);
        }
        for (int d = 1; (d < 32); d = (d << 1)) {
            uint16_t partner = ((uint16_t)(__shfl_xor_sync(4294967295u, ((uint32_t)(v)), d)));
            v = (((lane & ((uint32_t)(d))) == 0u) ? ptlf_d_add(v, partner) : ptlf_d_sub(partner, v));
        }
        v = ptlf_d_shift_rung(-3, v);
        if ((len < 32u)) {
            uint16_t ts = ptlf_d_sqrt(ptlf_d_div(ptlf_d_of_pos_int(((int32_t)(len))), ptlf_d_of_pos_int(32)));
            v = ptlf_d_mul(v, ts);
        }
        uint32_t sc32 = ((uint32_t)(ptlf_d_code_r(v)));
        for (int d = 16; (d >= 1); d >>= 1) {
            uint32_t p = __shfl_xor_sync(4294967295u, sc32, d);
            if ((p > sc32)) {
                sc32 = p;
            }
        }
        uint16_t sc = ((uint16_t)(sc32));
        if ((lane == 0u)) {
            dst_scales[(row_blk + ((size_t)(b)))] = sc;
        }
        uint16_t rv = ptlf_d_code_r(v);
        int8_t v8 = 0;
        if (((sc != 0) && (rv != 0))) {
            int32_t delta = ((sc <= rv) ? 0 : ((int32_t)((sc - rv))));
            int32_t idx = ((delta + half_stride) / stride);
            if ((idx < lvls)) {
                int8_t mag = level_i8[(lvls - idx)];
                v8 = (ptlf_d_code_neg(v) ? ((int8_t)((-mag))) : mag);
            }
        }
        dst_i8[(((row_blk + ((size_t)(b))) * ((size_t)(32u))) + ((size_t)(lane)))] = v8;
    }
}
__global__ void ptlf_cuda_flash_attn_kernel(uint16_t * dst, const uint16_t * q, const uint16_t * k, const uint16_t * v, const uint32_t * c_start, const uint32_t * c_len, const uint16_t * attn_sinks, uint16_t attn_scale, uint32_t n_tokens, uint32_t n_head, uint32_t n_head_kv, uint32_t hd) {
    uint32_t h = blockIdx.x;
    uint32_t t = blockIdx.y;
    if (((h >= n_head) || (t >= n_tokens))) {
        return;
    }
    uint32_t lane = threadIdx.x;
    uint32_t kv_group = (n_head / n_head_kv);
    uint32_t kh = (h / kv_group);
    uint32_t q_dim = (n_head * hd);
    uint32_t kv_dim = (n_head_kv * hd);
    uint32_t cs = c_start[t];
    uint32_t n_ctx = c_len[t];
    uint32_t n_regs = ((hd + 31u) / 32u);
    __shared__ uint16_t s_scores[32];
    __shared__ uint16_t s_probs[32];
    uint16_t q_reg[8];
    uint16_t o_reg[8];
    size_t q_base = ((((size_t)(t)) * ((size_t)(q_dim))) + (((size_t)(h)) * ((size_t)(hd))));
    for (uint32_t ri = 0u; (ri < n_regs); (++ri)) {
        uint32_t d = ((ri * 32u) + lane);
        q_reg[ri] = ((d < hd) ? q[(q_base + ((size_t)(d)))] : 0);
        o_reg[ri] = 0;
    }
    int has_m = 0;
    uint16_t m_cur = 0;
    uint16_t l_cur = 0;
    if ((attn_sinks != NULL)) {
        has_m = 1;
        m_cur = attn_sinks[h];
        l_cur = PTLF_ONE16;
    }
    for (uint32_t c0 = 0u; (c0 < n_ctx); c0 += 32u) {
        uint32_t rem = (n_ctx - c0);
        uint32_t tile_n = ((rem < 32u) ? rem : 32u);
        for (uint32_t j = 0u; (j < tile_n); (++j)) {
            size_t k_base = ((((size_t)(((cs + c0) + j))) * ((size_t)(kv_dim))) + (((size_t)(kh)) * ((size_t)(hd))));
            int32_t dsum = 0;
            int32_t dq = 0;
            for (uint32_t ri = 0u; (ri < n_regs); (++ri)) {
                uint32_t d = ((ri * 32u) + lane);
                if ((d < hd)) {
                    uint16_t kv = k[(k_base + ((size_t)(d)))];
                    ptlf_d_add_to_acc((&dsum), (&dq), ptlf_d_mul(q_reg[ri], kv));
                }
            }
            ptlf_d_warp_reduce_acc((&dsum), (&dq));
            if ((lane == 0u)) {
                s_scores[j] = ptlf_d_mul(attn_scale, ptlf_d_acc_finish(dsum, dq));
            }
        }
        __syncwarp(4294967295u);
        uint16_t m_tile = s_scores[0];
        for (uint32_t j = 1u; (j < tile_n); (++j)) {
            if (ptlf_d_gt(s_scores[j], m_tile)) {
                m_tile = s_scores[j];
            }
        }
        uint16_t m_new = (((has_m == 0) || ptlf_d_gt(m_tile, m_cur)) ? m_tile : m_cur);
        uint16_t alpha = (has_m ? ptlf_d_exp(ptlf_d_sub(m_cur, m_new)) : 0);
        uint16_t p_lane = ((lane < tile_n) ? ptlf_d_exp(ptlf_d_sub(s_scores[lane], m_new)) : 0);
        s_probs[lane] = p_lane;
        __syncwarp(4294967295u);
        int32_t lsum = 0;
        int32_t lq = 0;
        ptlf_d_add_to_acc((&lsum), (&lq), p_lane);
        ptlf_d_warp_reduce_acc((&lsum), (&lq));
        uint16_t l_tile = ptlf_d_acc_finish(lsum, lq);
        uint16_t l_new = (has_m ? ptlf_d_add(ptlf_d_mul(l_cur, alpha), l_tile) : l_tile);
        for (uint32_t ri = 0u; (ri < n_regs); (++ri)) {
            uint32_t d = ((ri * 32u) + lane);
            if ((d < hd)) {
                int32_t osum = 0;
                int32_t oq = 0;
                if (has_m) {
                    ptlf_d_add_to_acc((&osum), (&oq), ptlf_d_mul(o_reg[ri], alpha));
                }
                for (uint32_t j = 0u; (j < tile_n); (++j)) {
                    size_t v_idx = (((((size_t)(((cs + c0) + j))) * ((size_t)(kv_dim))) + (((size_t)(kh)) * ((size_t)(hd)))) + ((size_t)(d)));
                    ptlf_d_add_to_acc((&osum), (&oq), ptlf_d_mul(s_probs[j], v[v_idx]));
                }
                o_reg[ri] = ptlf_d_acc_finish(osum, oq);
            }
        }
        m_cur = m_new;
        l_cur = l_new;
        has_m = 1;
    }
    for (uint32_t ri = 0u; (ri < n_regs); (++ri)) {
        uint32_t d = ((ri * 32u) + lane);
        if ((d < hd)) {
            dst[(q_base + ((size_t)(d)))] = ptlf_d_div(o_reg[ri], l_cur);
        }
    }
}

/* Stateless warmup-free rung-lattice optimizer kernel (0 bytes VRAM opt state) */
__global__ void ptlf_cuda_rung_step_kernel(
        uint16_t * w, const uint16_t * g, int32_t delta_r, size_t n) {
    size_t idx = ((size_t)(blockIdx.x) * (size_t)(blockDim.x)) + (size_t)(threadIdx.x);
    if (idx < n) {
        w[idx] = ptlf_d_rung_step(w[idx], g[idx], delta_r);
    }
}

/* Coq-proved sliding-window helpers on device */
__device__ __forceinline__ uint32_t ptlf_d_sw_start(uint32_t t, uint32_t win) {
    if (win == 0u || t + 1u <= win) {
        return 0u;
    }
    return (t + 1u) - win;
}
__device__ __forceinline__ uint32_t ptlf_d_sw_len(uint32_t t, uint32_t win) {
    return (t + 1u) - ptlf_d_sw_start(t, win);
}
__device__ __forceinline__ uint32_t ptlf_d_radix_pfx_use(uint32_t t, uint32_t win, uint32_t r_len) {
    if (win == 0u || r_len == 0u) {
        return 0u;
    }
    if (t + 1u >= win) {
        return 0u;
    }
    uint32_t need = win - (t + 1u);
    return (need < r_len) ? need : r_len;
}

/* 2-phase causal GQA attention backward (Phase 1): grid (n_head, n_tokens), 32 lanes/block.
 * Writes disjoint dscore_all[h, t, :] and dq[t, h, :] -> zero atomicAdd. */
__global__ void ptlf_cuda_attn_bwd_phase1_kernel(
        uint16_t * dq, uint16_t * dscore_all,
        const uint16_t * dout, const uint16_t * k, const uint16_t * v,
        const uint16_t * radix_k, const uint16_t * radix_v, uint32_t r_len,
        const uint16_t * probs, uint32_t probs_stride, uint32_t attn_window,
        uint16_t attn_scale, uint32_t n_tokens, uint32_t n_head, uint32_t n_head_kv, uint32_t hd) {
    uint32_t h = blockIdx.x;
    uint32_t t = blockIdx.y;
    if ((h >= n_head) || (t >= n_tokens)) {
        return;
    }
    uint32_t lane = threadIdx.x;
    uint32_t kv_group = n_head / n_head_kv;
    uint32_t kh = h / kv_group;
    uint32_t q_dim = n_head * hd;
    uint32_t kv_dim = n_head_kv * hd;
    uint32_t n_regs = (hd + 31u) / 32u;
    uint32_t sw_start = ptlf_d_sw_start(t, attn_window);
    uint32_t sw_len   = ptlf_d_sw_len(t, attn_window);
    uint32_t pfx_use  = ptlf_d_radix_pfx_use(t, attn_window, r_len);
    uint32_t tot_len  = pfx_use + sw_len;
    uint32_t r_off    = r_len - pfx_use;

    uint16_t do_reg[8];
    size_t q_base = ((size_t)t * (size_t)q_dim) + ((size_t)h * (size_t)hd);
    for (uint32_t ri = 0u; ri < n_regs; ++ri) {
        uint32_t d = ri * 32u + lane;
        do_reg[ri] = (d < hd) ? dout[q_base + (size_t)d] : 0;
    }
    const uint16_t * pt = probs + (((size_t)h * (size_t)n_tokens + (size_t)t) * (size_t)probs_stride);
    uint16_t * ds_out   = dscore_all + (((size_t)h * (size_t)n_tokens + (size_t)t) * (size_t)probs_stride);

    /* Pass 1: compute dprobs[j] = dot(dout, v_j) and ds_t = sum_j pt[j] * dprobs[j] */
    int32_t psum = 0;
    int32_t pq = 0;
    for (uint32_t j = 0u; j < tot_len; ++j) {
        const uint16_t * vj = (j < pfx_use)
            ? (radix_v + ((size_t)(r_off + j) * (size_t)kv_dim) + ((size_t)kh * (size_t)hd))
            : (v + ((size_t)(sw_start + (j - pfx_use)) * (size_t)kv_dim) + ((size_t)kh * (size_t)hd));
        int32_t dsum = 0;
        int32_t dq_e = 0;
        for (uint32_t ri = 0u; ri < n_regs; ++ri) {
            uint32_t d = ri * 32u + lane;
            if (d < hd) {
                ptlf_d_add_to_acc(&dsum, &dq_e, ptlf_d_mul(do_reg[ri], vj[d]));
            }
        }
        ptlf_d_warp_reduce_acc(&dsum, &dq_e);
        if (lane == 0u) {
            uint16_t dp = ptlf_d_acc_finish(dsum, dq_e);
            ds_out[j] = dp;
            ptlf_d_add_to_acc(&psum, &pq, ptlf_d_mul(pt[j], dp));
        }
    }
    uint32_t ds_t_u = (lane == 0u) ? (uint32_t)ptlf_d_acc_finish(psum, pq) : 0u;
    uint16_t ds_t = (uint16_t)__shfl_sync(4294967295u, ds_t_u, 0);

    /* Pass 2: finalize dscore[j] and accumulate dq[t, h, d] = sum_j dscore[j] * k_j[d] */
    for (uint32_t j = lane; j < tot_len; j += 32u) {
        ds_out[j] = ptlf_d_mul(attn_scale, ptlf_d_mul(pt[j], ptlf_d_sub(ds_out[j], ds_t)));
    }
    __syncwarp(4294967295u);
    for (uint32_t ri = 0u; ri < n_regs; ++ri) {
        uint32_t d = ri * 32u + lane;
        if (d < hd) {
            int32_t qsum = 0;
            int32_t qq = 0;
            for (uint32_t j = 0u; j < tot_len; ++j) {
                const uint16_t * kj = (j < pfx_use)
                    ? (radix_k + ((size_t)(r_off + j) * (size_t)kv_dim) + ((size_t)kh * (size_t)hd))
                    : (k + ((size_t)(sw_start + (j - pfx_use)) * (size_t)kv_dim) + ((size_t)kh * (size_t)hd));
                ptlf_d_add_to_acc(&qsum, &qq, ptlf_d_mul(ds_out[j], kj[d]));
            }
            dq[q_base + (size_t)d] = ptlf_d_acc_finish(qsum, qq);
        }
    }
}

/* 2-phase causal GQA attention backward (Phase 2): grid (n_head_kv, n_tokens), 32 lanes/block.
 * Writes disjoint dv[s, kh, :] and dk[s, kh, :] -> zero atomicAdd. */
__global__ void ptlf_cuda_attn_bwd_phase2_kernel(
        uint16_t * dk, uint16_t * dv,
        const uint16_t * dout, const uint16_t * q,
        const uint16_t * probs, const uint16_t * dscore_all,
        uint32_t probs_stride, uint32_t attn_window, uint32_t r_len,
        uint32_t n_tokens, uint32_t n_head, uint32_t n_head_kv, uint32_t hd) {
    uint32_t kh = blockIdx.x;
    uint32_t s  = blockIdx.y;
    if ((kh >= n_head_kv) || (s >= n_tokens)) {
        return;
    }
    uint32_t lane = threadIdx.x;
    uint32_t kv_group = n_head / n_head_kv;
    uint32_t h_beg = kh * kv_group;
    uint32_t h_end = (h_beg + kv_group < n_head) ? (h_beg + kv_group) : n_head;
    uint32_t q_dim = n_head * hd;
    uint32_t kv_dim = n_head_kv * hd;
    uint32_t n_regs = (hd + 31u) / 32u;
    uint32_t t_end = (attn_window > 0u && s + attn_window < n_tokens) ? (s + attn_window) : n_tokens;
    size_t kv_base = ((size_t)s * (size_t)kv_dim) + ((size_t)kh * (size_t)hd);

    for (uint32_t ri = 0u; ri < n_regs; ++ri) {
        uint32_t d = ri * 32u + lane;
        if (d < hd) {
            int32_t vsum = 0, vq = 0;
            int32_t ksum = 0, kq = 0;
            for (uint32_t h = h_beg; h < h_end; ++h) {
                const uint16_t * ph_base  = probs      + ((size_t)h * (size_t)n_tokens * (size_t)probs_stride);
                const uint16_t * dsh_base = dscore_all + ((size_t)h * (size_t)n_tokens * (size_t)probs_stride);
                for (uint32_t t = s; t < t_end; ++t) {
                    uint32_t sw_start = ptlf_d_sw_start(t, attn_window);
                    uint32_t pfx_use  = ptlf_d_radix_pfx_use(t, attn_window, r_len);
                    uint32_t slot = pfx_use + (s - sw_start);
                    size_t q_off = ((size_t)t * (size_t)q_dim) + ((size_t)h * (size_t)hd) + (size_t)d;
                    ptlf_d_add_to_acc(&vsum, &vq, ptlf_d_mul(ph_base[(size_t)t * (size_t)probs_stride + (size_t)slot], dout[q_off]));
                    ptlf_d_add_to_acc(&ksum, &kq, ptlf_d_mul(dsh_base[(size_t)t * (size_t)probs_stride + (size_t)slot], q[q_off]));
                }
            }
            dv[kv_base + (size_t)d] = ptlf_d_acc_finish(vsum, vq);
            dk[kv_base + (size_t)d] = ptlf_d_acc_finish(ksum, kq);
        }
    }
}

/* Bit-exact device m_q8 epilogue matching Rocq ptlf_ext_m_q8_encode_hsum */
__device__ __forceinline__ uint16_t ptlf_d_m_q8_encode_norm_r(
        int neg, int32_t r_bias, int32_t bexp, int32_t s_norm, const uint16_t * k_lut) {
    if (s_norm <= 0) {
        return 0;
    }
    int32_t q_hi = 0;
    int32_t s_use = s_norm;
    if (s_norm >= 7714527) {
        q_hi = 1;
        s_use = ((((s_norm + 32) >> 6) * 2227) + 32) >> 6;
    }
    int32_t idx0 = ((((s_use + 1024) >> 11) - 2048) + 2) >> 2;
    int32_t idx = (idx0 < 0) ? 0 : ((idx0 > 429) ? 429 : idx0);
    int32_t k = (int32_t)k_lut[idx];
    int32_t bexp_r = ((bexp * 298180) + 512) >> 10;
    int32_t r_raw = 16384 + r_bias + (q_hi * 256) + k + bexp_r;
    uint16_t r_out = (uint16_t)((r_raw < 1) ? 1 : ((r_raw > PTLF_CODE_MAX16) ? PTLF_CODE_MAX16 : r_raw));
    return neg ? (uint16_t)(PTLF_SIGN16 | r_out) : r_out;
}

__device__ __forceinline__ uint16_t ptlf_d_m_q8_encode_hsum(
        int32_t hsum, int32_t r_bias, int32_t sh_tot, const uint16_t * k_lut) {
    if (hsum == 0 || r_bias <= -1000000000) {
        return 0;
    }
    if (hsum <= -2147483647) {
        return ptlf_d_m_q8_encode_norm_r(1, r_bias, (30 + sh_tot) - 9, 8388607, k_lut);
    }
    int neg = (hsum < 0);
    int32_t mag = neg ? (-hsum) : hsum;
    int32_t e2 = 31 - __clz((uint32_t)mag);
    int32_t s_norm = (e2 <= 22)
        ? (mag << (22 - e2))
        : (int32_t)(((uint32_t)mag + (1u << (e2 - 23))) >> (e2 - 22));
    return ptlf_d_m_q8_encode_norm_r(neg, r_bias, (e2 + sh_tot) - 9, s_norm, k_lut);
}

/* Native 4-row tiled m7 GEMM/GEMV kernel: bit-exact with CPU ptlf_gemm_tile4x1_q8.
 * Grid: ((n_rows + 3) / 4, n_tokens), Block: 128 threads (4 sub-warps of 32 lanes,
 * 1 sub-warp per row of the 4-row tile). Each sub-warp splits the 8 4-byte words
 * across j = lane & 7 and 16-block chunks across grp = lane >> 3. */
__global__ void ptlf_cuda_m7_tiled_gemm_kernel(
        uint16_t       * dst,
        const int8_t   * raw_i8,
        const int16_t  * w_rel,
        const int32_t  * row_r_bias,
        const uint16_t * k_lut,
        uint16_t         s_T,
        const int8_t   * x_i8,
        const int16_t  * x_rel,
        const int16_t  * tok_q,
        const uint16_t * tok_nz,
        const uint16_t * s_rms,
        int16_t          tok_q0,
        uint16_t         tok_nz0,
        uint16_t         s_rms0,
        uint32_t         n_rows,
        uint32_t         n_tokens,
        uint32_t         nb,
        int32_t          sh_chunk) {
    uint32_t w    = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t r    = (blockIdx.x << 2u) + w;
    uint32_t t    = blockIdx.y;
    if (r >= n_rows || t >= n_tokens) {
        return;
    }
    uint16_t r_sT   = ptlf_d_code_r(s_T);
    uint16_t r_srms = s_rms ? ptlf_d_code_r(s_rms[t]) : ptlf_d_code_r(s_rms0);
    uint16_t tnz    = tok_nz ? tok_nz[t] : tok_nz0;
    int32_t  wrb    = row_r_bias[r];
    if (r_sT == 0 || r_srms == 0 || tnz == 0 || wrb <= -1000000000) {
        if (lane == 0u) {
            dst[(size_t)t * (size_t)n_rows + (size_t)r] = 0;
        }
        return;
    }
    uint32_t j   = lane & 7u;
    uint32_t grp = lane >> 3u;
    size_t tile_blk_base = ((size_t)(r >> 2u) * (size_t)nb * 4u) + (size_t)(r & 3u);
    const int32_t * raw_i32 = (const int32_t *)raw_i8;
    const int32_t * x_tok32 = (const int32_t *)(x_i8 + (size_t)t * (size_t)nb * 32u);
    const int16_t * x_rel_t = x_rel + (size_t)t * (size_t)nb;
    int32_t tot = 0;
    for (uint32_t b0 = grp * 16u; b0 < nb; b0 += 64u) {
        uint32_t bend = (b0 + 16u < nb) ? (b0 + 16u) : nb;
        int32_t c = 0;
        for (uint32_t b = b0; b < bend; ++b) {
            size_t blk_idx = tile_blk_base + (size_t)b * 4u;
            int32_t sc = (((int32_t)w_rel[blk_idx] * (int32_t)x_rel_t[b]) + 16384) >> 15;
            int32_t w4 = raw_i32[blk_idx * 8u + j];
            int32_t x4 = x_tok32[(size_t)b * 8u + j];
            int32_t q  = __dp4a(w4, x4, 0);
            c += q * sc;
        }
        tot += (c >> sh_chunk);
    }
    tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 16);
    tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 8);
    int32_t hsum = tot >> 3;
    hsum += __shfl_xor_sync(0xFFFFFFFFu, hsum, 4);
    hsum += __shfl_xor_sync(0xFFFFFFFFu, hsum, 2);
    hsum += __shfl_xor_sync(0xFFFFFFFFu, hsum, 1);
    if (lane == 0u) {
        int32_t tq = (int32_t)(tok_q ? tok_q[t] : tok_q0);
        int32_t r_bias = wrb
            + ((int32_t)r_sT - PTLF_BIAS16)
            + ((int32_t)r_srms - PTLF_BIAS16)
            + (tq * 256);
        dst[(size_t)t * (size_t)n_rows + (size_t)r] =
            ptlf_d_m_q8_encode_hsum(hsum, r_bias, sh_chunk + 3, k_lut);
    }
}
