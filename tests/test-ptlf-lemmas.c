// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF.
// Test runner for the Rocq-emitted PTLF16, m32, ops, and mixed-m kernel C99 headers.
#include "../ggml/src/ptlf/ptlf_lemmas.h"
#include "../ggml/src/ptlf/ptlf_lemmas_tv.h"
#include "../ggml/src/ptlf/ptlf_simd.h"
#include "../ggml/src/ptlf/ptlf_radix_kv.h"
#include "../ggml/src/ptlf/ptlf_train.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_failures = 0;

static void check_eq_u16(const char * tag, size_t idx, uint16_t got, uint16_t exp) {
    if (got != exp) {
        fprintf(stderr, "FAIL %s[%zu]: got %u (0x%04x), expected %u (0x%04x)\n",
                tag, idx, got, got, exp, exp);
        g_failures++;
    }
}

static void check_eq_i32(const char * tag, size_t idx, int32_t got, int32_t exp) {
    if (got != exp) {
        fprintf(stderr, "FAIL %s[%zu]: got %d, expected %d\n",
                tag, idx, (int) got, (int) exp);
        g_failures++;
    }
}

static void check_vec_u16(const char * tag, const uint16_t * got, const uint16_t * exp, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        check_eq_u16(tag, i, got[i], exp[i]);
    }
}

/* Helper matching ptlf_quant.v quant_row / ptlf_act_quant for 1-block (<=32) vectors. */
static uint16_t max_r_vec(const uint16_t * v, size_t n) {
    uint16_t mx = 0;
    for (size_t i = 0; i < n; ++i) {
        uint16_t r = p16_code_r(v[i]);
        if (r > mx) mx = r;
    }
    return mx;
}

static void quant_act_1blk(int B_act, const uint16_t * a, size_t n,
                           ptlf_m32_block_t * ab, uint16_t * corr_rot) {
    uint16_t rot[32], rhat[32], res[32];
    memcpy(rot, a, n * sizeof(uint16_t));
    p16_block_rot(rot, n);
    ab->len = (uint8_t)n;
    ab->scale = max_r_vec(rot, n);
    for (size_t i = 0; i < n; ++i) {
        ptlf_m32_elem_t q = m32_quant_elem(B_act, ab->scale, rot[i]);
        ab->qs[i] = m32_pack_u8(q);
        rhat[i] = m32_dequant_elem(B_act, ab->scale, q);
        res[i] = p16_sub(rot[i], rhat[i]);
    }
    uint16_t cs = max_r_vec(res, n);
    for (size_t i = 0; i < n; ++i) {
        ptlf_m32_elem_t q = m32_quant_elem(PTLF_CORR_BPW, cs, res[i]);
        corr_rot[i] = m32_dequant_elem(PTLF_CORR_BPW, cs, q);
    }
}

static void run_mixed_gemv_2x5(uint16_t * out, int B_w, int B_a,
                               const uint16_t W[2][5], const uint16_t A[5]) {
    uint16_t flat[10];
    memcpy(flat, W[0], 5 * sizeof(uint16_t));
    memcpy(flat + 5, W[1], 5 * sizeof(uint16_t));
    uint16_t s_T = p16_add(max_r_vec(flat, 10), PTLF_ONE16);

    ptlf_m32_block_t ab;
    uint16_t ac_rot[32];
    quant_act_1blk(B_a, A, 5, &ab, ac_rot);

    for (size_t row = 0; row < 2; ++row) {
        uint16_t r1[5];
        for (size_t i = 0; i < 5; ++i) r1[i] = p16_div(W[row][i], s_T);
        uint16_t s_r = p16_add(max_r_vec(r1, 5), PTLF_ONE16);
        uint16_t r2[5];
        for (size_t i = 0; i < 5; ++i) r2[i] = p16_div(r1[i], s_r);

        ptlf_m32_block_t wb;
        uint16_t wc_rot[32];
        quant_act_1blk(B_w, r2, 5, &wb, wc_rot);

        uint16_t s_row_total = p16_mul(s_T, s_r);
        uint16_t dot = m32_mixed_block_dot_corr(B_w, B_a, &wb, &ab, wc_rot, ac_rot);
        out[row] = p16_mul(s_row_total, dot);
    }
}

int main(void) {
    /* 1. Binary PTLF16 ops vs Rocq VM */
    const size_t np = sizeof(ptlf_tv_pair_a) / sizeof(ptlf_tv_pair_a[0]);
    for (size_t i = 0; i < np; ++i) {
        uint16_t a = ptlf_tv_pair_a[i], b = ptlf_tv_pair_b[i];
        check_eq_u16("p16_add", i, p16_add(a, b), ptlf_tv_add[i]);
        check_eq_u16("p16_sub", i, p16_sub(a, b), ptlf_tv_sub[i]);
        check_eq_u16("p16_mul", i, p16_mul(a, b), ptlf_tv_mul[i]);
        check_eq_u16("p16_div", i, p16_div(a, b), ptlf_tv_div[i]);
        /* Algebraic lemmas */
        check_eq_u16("p16_add_comm", i, p16_add(a, b), p16_add(b, a));
        check_eq_u16("p16_mul_comm", i, p16_mul(a, b), p16_mul(b, a));
        check_eq_u16("p16_sub_self", i, p16_sub(a, a), 0);
        check_eq_u16("p16_relu_idemp", i, p16_relu(p16_relu(a)), p16_relu(a));
    }

    /* 2. Tribonacci identity T^2 + T + 1 = T^3 in PTLF16 */
    uint16_t T1 = PTLF_BIAS16 + PTLF_RUNGS16;
    uint16_t T2 = PTLF_BIAS16 + 2 * PTLF_RUNGS16;
    uint16_t T3 = PTLF_BIAS16 + 3 * PTLF_RUNGS16;
    check_eq_u16("p16_mul_T_T",  0, p16_mul(T1, T1), T2);
    check_eq_u16("p16_div_T2_T", 0, p16_div(T2, T1), T1);
    check_eq_u16("p16_trib_sum", 0, p16_add(p16_add(T2, T1), PTLF_ONE16), T3);
    check_eq_u16("p16_sqrt_T2",  0, p16_sqrt(T2), T1);
    check_eq_u16("p16_rsqrt_T2", 0, p16_rsqrt(T2), PTLF_BIAS16 - PTLF_RUNGS16);

    /* 3. Unary log-domain ops vs Rocq VM */
    const size_t nu = sizeof(ptlf_tv_u_in) / sizeof(ptlf_tv_u_in[0]);
    for (size_t i = 0; i < nu; ++i) {
        uint16_t x = ptlf_tv_u_in[i];
        check_eq_u16("p16_exp",  i, p16_exp(x),     ptlf_tv_exp[i]);
        check_eq_u16("p16_sig",  i, p16_sigmoid(x), ptlf_tv_sig[i]);
        check_eq_u16("p16_silu", i, p16_silu(x),    ptlf_tv_silu[i]);
    }

    /* 4. m32 subcode lemmas across B = 2..7 */
    for (int B = 2; B <= 7; ++B) {
        int32_t stride = 1 << (10 - B);
        int32_t lvls = (1 << B) - 1;
        for (size_t i = 0; i < nu; ++i) {
            uint16_t c = ptlf_tv_u_in[i];
            uint16_t r = p16_code_r(c);
            if (r > 0) {
                ptlf_m32_elem_t qm = m32_quant_elem(B, r, c);
                check_eq_u16("m32_block_max_exact", (size_t)B * 100 + i,
                             m32_dequant_elem(B, r, qm), c);
            }
            if (r >= 1 && r <= 20000) {
                uint16_t s_B = 20000;
                int64_t idx = p16_div_rnd((int64_t)(s_B - r), stride);
                if (idx < lvls) {
                    uint16_t dec = m32_dequant_elem(B, s_B, m32_quant_elem(B, s_B, r));
                    int32_t err = (int32_t)p16_code_r(dec) - (int32_t)r;
                    if (err < 0) err = -err;
                    if (2 * err > stride) {
                        fprintf(stderr, "FAIL m32_subcode_half_step B=%d r=%u err=%d stride=%d\n",
                                B, r, err, stride);
                        g_failures++;
                    }
                }
            }
        }
    }

    /* 5. Vector ops kernels vs Rocq VM */
    uint16_t out4[4];
    vk_rmsnorm(out4, 1, ptlf_tv_vec_g, ptlf_tv_vec_x, 4);
    check_vec_u16("vk_rmsnorm", out4, ptlf_tv_rms, 4);

    vk_layernorm(out4, 1, ptlf_tv_vec_g, ptlf_tv_vec_b, ptlf_tv_vec_x, 4);
    check_vec_u16("vk_layernorm", out4, ptlf_tv_ln, 4);

    vk_softmax(out4, ptlf_tv_vec_x, 4);
    check_vec_u16("vk_softmax", out4, ptlf_tv_smax, 4);

    const uint16_t angles4[4] = { PTLF_BIAS16, 0, PTLF_BIAS16, 0 };
    vk_rope(out4, angles4, ptlf_tv_vec_x, 4);
    check_vec_u16("vk_rope", out4, ptlf_tv_rope, 4);

    /* 6. Mixed-m GEMV & GEMM (B_w=4, B_a=7,5) vs Rocq VM */
    const uint16_t W[2][5] = {
        { PTLF_BIAS16, T1, (uint16_t)(PTLF_SIGN16 + PTLF_BIAS16), 0, T2 },
        { PTLF_BIAS16, 0, PTLF_BIAS16, PTLF_BIAS16, (uint16_t)(PTLF_SIGN16 + PTLF_BIAS16) }
    };
    const uint16_t A1[5] = { PTLF_BIAS16, PTLF_BIAS16, PTLF_BIAS16, PTLF_BIAS16, PTLF_BIAS16 };
    const uint16_t A2[5] = { T1, 0, PTLF_BIAS16, (uint16_t)(PTLF_SIGN16 + PTLF_BIAS16), PTLF_BIAS16 };

    uint16_t gemv_out[2];
    run_mixed_gemv_2x5(gemv_out, 4, 7, W, A1);
    check_vec_u16("vk_gemv_mixed_4x7", gemv_out, ptlf_tv_gemv, 2);

    uint16_t gemm_out[4], gemv_a2[2];
    run_mixed_gemv_2x5(gemv_a2, 4, 5, W, A2);
    gemm_out[0] = gemv_out[0]; gemm_out[1] = gemv_a2[0];
    gemm_out[2] = gemv_out[1]; gemm_out[3] = gemv_a2[1];
    check_vec_u16("vk_gemm_mixed_4x7_5", gemm_out, ptlf_tv_gemm, 4);

    /* 7. LLaMA graph m7 primitives: dot, rms_scale, ffn_swiglu, attn_head_step */
    const uint16_t x2_raw[2] = { PTLF_ONE16, (uint16_t)(PTLF_SIGN16 + PTLF_ONE16) };
    ptlf_m7_1blk_t m7_x;
    m7_pack_1blk(&m7_x, x2_raw, 2);
    check_eq_u16("m7_dot_1blk",       0, m7_dot_1blk(&m7_x, &m7_x), ptlf_tv_m7_s[0]);
    check_eq_u16("m7_rms_scale_1blk", 0, m7_rms_scale_1blk(1, &m7_x), ptlf_tv_m7_s[1]);

    /* 2x2 identity weight tensor I2 at B=7 */
    const uint16_t I2_raw[2][2] = { { PTLF_ONE16, 0 }, { 0, PTLF_ONE16 } };
    uint16_t s_T_i2 = p16_add(PTLF_ONE16, PTLF_ONE16);
    ptlf_m7_1blk_t w_i2[2];
    uint16_t s_row_i2[2];
    for (size_t r = 0; r < 2; ++r) {
        uint16_t r1[2], r2[2];
        for (size_t c = 0; c < 2; ++c) r1[c] = p16_div(I2_raw[r][c], s_T_i2);
        uint16_t s_r = p16_add(p16_max_r_vec(r1, 2), PTLF_ONE16);
        for (size_t c = 0; c < 2; ++c) r2[c] = p16_div(r1[c], s_r);
        m7_pack_1blk(&w_i2[r], r2, 2);
        s_row_i2[r] = p16_mul(s_T_i2, s_r);
    }

    /* ffn_swiglu(1, I2, I2, I2, m7_x) */
    uint16_t s_ffn = m7_rms_scale_1blk(1, &m7_x);
    uint16_t g_ffn[2], u_ffn[2], sw_ffn[2], down_in[2];
    for (size_t r = 0; r < 2; ++r) {
        uint16_t dot = m7_dot_1blk(&w_i2[r], &m7_x);
        uint16_t mm  = p16_mul(s_row_i2[r], dot);
        g_ffn[r] = p16_mul(s_ffn, mm);
        u_ffn[r] = p16_mul(s_ffn, mm);
        sw_ffn[r] = p16_swiglu(g_ffn[r], u_ffn[r]);
    }
    ptlf_m7_1blk_t m7_a;
    m7_pack_1blk(&m7_a, sw_ffn, 2);
    for (size_t r = 0; r < 2; ++r) {
        down_in[r] = p16_mul(s_row_i2[r], m7_dot_1blk(&w_i2[r], &m7_a));
    }
    ptlf_m7_1blk_t m7_down, m7_ffn_out;
    m7_pack_1blk(&m7_down, down_in, 2);
    m7_add_1blk(&m7_ffn_out, &m7_x, &m7_down);
    uint16_t ffn_rot[32];
    m7_rot_coeffs_1blk(ffn_rot, &m7_ffn_out);
    check_vec_u16("ffn_swiglu_rot", ffn_rot, ptlf_tv_ffn_rot, 2);

    /* attn_head_step(ONE16, s, [(ONE16, 0)], m7_x, I2_head, []) */
    uint16_t q_raw[2], k_raw[2], v_raw[2], q_rp[2], k_rp[2];
    for (size_t r = 0; r < 2; ++r) {
        uint16_t mm = p16_mul(s_ffn, p16_mul(s_row_i2[r], m7_dot_1blk(&w_i2[r], &m7_x)));
        q_raw[r] = mm; k_raw[r] = mm; v_raw[r] = mm;
    }
    const uint16_t rope_1[2] = { PTLF_ONE16, 0 };
    vk_rope(q_rp, rope_1, q_raw, 2);
    vk_rope(k_rp, rope_1, k_raw, 2);
    ptlf_m7_1blk_t m7_q, m7_attn_out;
    ptlf_kv_entry_1blk_t kv0;
    m7_pack_1blk(&m7_q, q_rp, 2);
    m7_pack_1blk(&kv0.k, k_rp, 2);
    m7_pack_1blk(&kv0.v, v_raw, 2);
    uint16_t sc[1] = { p16_mul(PTLF_ONE16, m7_dot_1blk(&m7_q, &kv0.k)) };
    uint16_t sm[1];
    vk_softmax(sm, sc, 1);
    m7_wsum_1blk(&m7_attn_out, sm, &kv0, 1);
    uint16_t attn_rot[32];
    m7_rot_coeffs_1blk(attn_rot, &m7_attn_out);
    check_vec_u16("attn_head_step_rot", attn_rot, ptlf_tv_attn_rot, 2);

    /* 8. Custom loader policy (PTLF16 on disk -> odd mB / m9) vs Rocq VM */
    const uint16_t got_bpw[10] = {
        (uint16_t)ptlf_select_bpw(5, 1, PTLF_ROLE_NORM_1D),
        (uint16_t)ptlf_select_bpw(5, 3, PTLF_ROLE_TENSOR_3D),
        (uint16_t)ptlf_select_bpw(5, 2, PTLF_ROLE_ALTUP),
        (uint16_t)ptlf_select_bpw(5, 2, PTLF_ROLE_MOE),
        (uint16_t)ptlf_select_bpw(5, 2, PTLF_ROLE_EMBED),
        (uint16_t)ptlf_select_bpw(5, 2, PTLF_ROLE_LMHEAD),
        (uint16_t)ptlf_select_bpw(5, 2, PTLF_ROLE_LORA),
        (uint16_t)ptlf_select_bpw(5, 2, PTLF_ROLE_LINEAR_2D),
        (uint16_t)ptlf_select_bpw(3, 2, PTLF_ROLE_LINEAR_2D),
        (uint16_t)ptlf_select_bpw(9, 2, PTLF_ROLE_LINEAR_2D),
    };
    check_vec_u16("ptlf_select_bpw", got_bpw, ptlf_tv_load_bpw, 10);

    /* 9. SIMD ptlf_m32_mixed_rel_prod_vec bit-for-bit vs scalar across B=2..7 */
    ptlf_m32_elem_t ws32[32], as32[32];
    uint8_t ws32_u8[32], as32_u8[32];
    uint16_t simd_out[32];
    for (size_t i = 0; i < 32; ++i) {
        ws32[i].neg = (uint8_t) (i & 1);
        ws32[i].mag = (uint8_t) (i % 4);
        as32[i].neg = (uint8_t) ((i >> 1) & 1);
        as32[i].mag = (uint8_t) ((i + 1) % 4);
        ws32_u8[i] = m32_pack_u8(ws32[i]);
        as32_u8[i] = m32_pack_u8(as32[i]);
    }
    for (int Bw = 2; Bw <= 7; ++Bw) {
        for (int Ba = 2; Ba <= 7; ++Ba) {
            ptlf_m32_mixed_rel_prod_vec(simd_out, Bw, Ba, ws32_u8, as32_u8, 32);
            for (size_t i = 0; i < 32; ++i) {
                check_eq_u16("ptlf_m32_mixed_rel_prod_vec", (size_t)(Bw * 100 + Ba) * 32 + i,
                             simd_out[i], m32_mixed_rel_prod(Bw, Ba, ws32[i], as32[i]));
            }
        }
    }

    /* 10. Radix KV prefix cache over rotated m7 KV entries */
    ptlf_radix_node_t * rroot = ptlf_radix_new();
    const int32_t seq1[3] = { 10, 20, 30 };
    const int32_t seq2[3] = { 10, 20, 40 };
    ptlf_kv_entry_1blk_t kvs1[3], kvs_out[3];
    for (size_t t = 0; t < 3; ++t) {
        const uint16_t kv_raw[2] = { (uint16_t)(PTLF_ONE16 + (uint16_t)(t * 16)), PTLF_ONE16 };
        m7_pack_1blk(&kvs1[t].k, kv_raw, 2);
        m7_pack_1blk(&kvs1[t].v, kv_raw, 2);
    }
    ptlf_radix_insert(rroot, seq1, kvs1, 3);
    size_t m_exact = ptlf_radix_lookup_prefix(rroot, seq1, 3, kvs_out);
    if (m_exact != 3) {
        fprintf(stderr, "FAIL ptlf_radix_lookup_prefix exact: got %zu, expected 3\n", m_exact);
        g_failures++;
    }
    size_t m_pref = ptlf_radix_lookup_prefix(rroot, seq2, 3, kvs_out);
    if (m_pref != 2) {
        fprintf(stderr, "FAIL ptlf_radix_lookup_prefix prefix: got %zu, expected 2\n", m_pref);
        g_failures++;
    }
    ptlf_radix_free(rroot);
    free(rroot);

    /* 11. q8-matching Rocq block-SIMD ISA, relative scales, polynomial KV dot & V-wsum */
    if (ptlf_ext_simd_total_insns(ptlf_ext_cost_ptlf_m_q8_i8_block()) != 6 ||
        ptlf_ext_simd_total_insns(ptlf_ext_cost_ptlf_m_q8_i16_block()) != 7 ||
        ptlf_ext_simd_total_insns(ptlf_ext_cost_ggml_q8_0_block()) != 10) {
        fprintf(stderr, "FAIL SIMD block cost model mismatch\n");
        g_failures++;
    }
    if (ptlf_ext_select_corr_k(1, 3) != 4 || ptlf_ext_select_corr_k(1, 5) != 2 ||
        ptlf_ext_select_corr_k(1, 7) != 0 || ptlf_ext_select_corr_k(1, 9) != 0 ||
        ptlf_ext_select_corr_k(0, 3) != 0) {
        fprintf(stderr, "FAIL select_corr_k odd-m policy mismatch\n");
        g_failures++;
    }
    for (int base = -511; base <= 511; base += 32) {
        int16_t in16[32];
        int8_t out8[32];
        for (int i = 0; i < 32; ++i) {
            int v = base + i;
            if (v > 511) v = 511;
            in16[i] = (int16_t) v;
        }
        ptlf_m9_to_i8_block_simd(out8, in16);
        for (int i = 0; i < 32; ++i) {
            int v = in16[i];
            int exp_m = (int) ptlf_ext_m_lin_i8_from_m9(v < 0 ? -v : v);
            int exp_s = v < 0 ? -exp_m : exp_m;
            if ((int) out8[i] != exp_s) {
                fprintf(stderr, "FAIL ptlf_m9_to_i8_block_simd[%d]: got %d, expected %d\n", v, (int) out8[i], exp_s);
                g_failures++;
            }
        }
    }
    {
        const uint16_t sc_in[10] = { PTLF_ONE16, PTLF_ONE16 + 128, PTLF_ONE16 - 256, 0, PTLF_ONE16 + 300,
                                     PTLF_ONE16 - 512, PTLF_ONE16 + 64, PTLF_ONE16 - 64, PTLF_ONE16, 1 };
        int16_t rel_out[10];
        int16_t tok_q = 0;
        uint16_t tok_nz = 0;
        ptlf_m9_compute_rel_scales_simd(rel_out, &tok_q, &tok_nz, sc_in, 10);
        int32_t q_max_u = (int32_t) tok_q + (PTLF_BIAS16 / PTLF_RUNGS16);
        for (size_t i = 0; i < 10; ++i) {
            int16_t exp_r = (int16_t) ptlf_ext_m_rel_scale_q12(q_max_u, (int32_t) sc_in[i]);
            if (rel_out[i] != exp_r) {
                fprintf(stderr, "FAIL ptlf_m9_compute_rel_scales_simd[%zu]: got %d, expected %d\n", i, (int) rel_out[i], (int) exp_r);
                g_failures++;
            }
        }
        /* Polynomial m9 KV attention V weighted sum & Q*K dot identity tests */
        int32_t v_qv[32] = { 0 };
        v_qv[0] = 511;
        uint32_t v_u32[11] = { 0 };
        ptlf_pack_poly_blk_u32(v_u32, v_qv, 9);
        const uint32_t * v_ptrs[1] = { v_u32 };
        const uint16_t pv_sc[1]    = { PTLF_ONE16 };
        int16_t pv_rel[1];
        int16_t q_pv = 0;
        uint16_t nz_pv = 0;
        ptlf_m9_compute_rel_scales_simd(pv_rel, &q_pv, &nz_pv, pv_sc, 1);
        int32_t va_tot[32] = { 0 };
        ptlf_m9_wsum_v_poly_chunk_simd(va_tot, v_ptrs, pv_rel, 1, 0);
        uint16_t v_enc = ptlf_m_q8_encode_hsum(va_tot[0], ptlf_ext_m_attn_v_r_bias((int32_t) q_pv), -3);
        int32_t diff_v = (int32_t) v_enc - PTLF_ONE16;
        if (diff_v < -2 || diff_v > 2) {
            fprintf(stderr, "FAIL attn poly m9 V wsum unit scale: got %u, expected ~%u\n", (unsigned) v_enc, (unsigned) PTLF_ONE16);
            g_failures++;
        }
        int16_t k_i16[32];
        ptlf_unpack_poly_m9_i16_simd(k_i16, v_u32);
        uint16_t d_poly = ptlf_m9_dot_poly_q8_simd(v_u32, pv_rel, q_pv, nz_pv, k_i16, pv_rel, q_pv, nz_pv, 1);
        uint16_t d_raw  = ptlf_m9_dot_q8_simd(k_i16, pv_rel, q_pv, nz_pv, k_i16, pv_rel, q_pv, nz_pv, 1);
        check_eq_u16("ptlf_m9_dot_poly_q8_simd", 0, d_poly, d_raw);
    }

    /* 12. Odd-m {m9, m7, m5, m3} Horner polynomial pack/unpack, exact quantizer, & GEMM tiles */
    {
        static const int bpws[4]     = { 3, 5, 7, 9 };
        static const int exp_wpbs[4] = { 4, 7, 8, 11 };
        for (int bi = 0; bi < 4; ++bi) {
            const int B        = bpws[bi];
            const int32_t lvls = ptlf_ext_m_lin_levels(B);
            const int32_t wpb  = ptlf_ext_m_poly_words_per_blk(B);
            if (wpb != exp_wpbs[bi]) {
                fprintf(stderr, "FAIL m_poly_words_per_blk(%d): got %d, expected %d\n", B, (int) wpb, exp_wpbs[bi]);
                g_failures++;
            }
            /* Test exact Horner Euclidean quantizer vs reference m_quant_lin_exact */
            {
                const int32_t max_abs = 250000;
                int32_t fx_in[32], q_got[32];
                for (int i = 0; i < 32; ++i) {
                    int32_t v = (i * 15625) - 240000;
                    fx_in[i] = v;
                }
                ptlf_quant32_exact_b8_all(q_got, fx_in, max_abs, B);
                for (int i = 0; i < 32; ++i) {
                    int32_t x = fx_in[i];
                    int32_t m = ptlf_ext_m_quant_lin_exact(B, x < 0 ? -x : x, max_abs);
                    int32_t exp_q = (x < 0) ? -m : m;
                    if (q_got[i] != exp_q) {
                        fprintf(stderr, "FAIL quant32_exact B=%d [%d]: got %d, exp %d\n", B, i, (int) q_got[i], (int) exp_q);
                        g_failures++;
                    }
                }
            }
            /* Test boundary & varied signed vectors (including all +lvls where bit 31 is set for m7/m3) */
            for (int pat = 0; pat < 6; ++pat) {
                int32_t qv[32];
                for (int i = 0; i < 32; ++i) {
                    if (pat == 0)      qv[i] = lvls;
                    else if (pat == 1) qv[i] = -lvls;
                    else if (pat == 2) qv[i] = 0;
                    else if (pat == 3) qv[i] = (i & 1) ? lvls : -lvls;
                    else               qv[i] = ((i * 19 + pat * 7 + B * 3) % (2 * lvls + 1)) - lvls;
                }
                uint32_t u32_blk[11] = { 0 };
                ptlf_pack_poly_blk_u32(u32_blk, qv, B);
                if (B >= 9) {
                    int16_t got16[32];
                    ptlf_unpack_poly_m9_i16_simd(got16, u32_blk);
                    for (int i = 0; i < 32; ++i) {
                        if ((int32_t) got16[i] != qv[i]) {
                            fprintf(stderr, "FAIL unpack_poly_m9_i16 pat=%d [%d]: got %d, exp %d\n",
                                    pat, i, (int) got16[i], (int) qv[i]);
                            g_failures++;
                        }
                    }
                } else {
                    int8_t got8[32];
                    ptlf_unpack_poly_i8_simd(got8, u32_blk, B);
                    for (int i = 0; i < 32; ++i) {
                        if ((int32_t) got8[i] != qv[i]) {
                            fprintf(stderr, "FAIL unpack_poly_i8 B=%d pat=%d [%d]: got %d, exp %d\n",
                                    B, pat, i, (int) got8[i], (int) qv[i]);
                            g_failures++;
                        }
                    }
                }
            }
            /* Test 4-row x 2-token, 4-row x 1-token, raw L1-unpacked, and 1-row GEMM/GEMV */
            uint32_t wu32_tile[4 * 4 * 11];
            int16_t  wrel_tile[4 * 4];
            int16_t  xi16_0[4 * 32], xi16_1[4 * 32];
            int8_t   xi8_0[4 * 32],  xi8_1[4 * 32];
            int16_t  xrel_0[4], xrel_1[4];
            memset(wu32_tile, 0, sizeof(wu32_tile));
            for (int b = 0; b < 4; ++b) {
                for (int ri = 0; ri < 4; ++ri) {
                    uint16_t src_p16[32];
                    for (int i = 0; i < 32; ++i) {
                        uint16_t r = (uint16_t) (PTLF_ONE16 + ((i * 37 + ri * 53 + b * 19) % 1024) - 512);
                        src_p16[i] = ((i + ri + b) & 2) ? r : (uint16_t) (r | PTLF_SIGN16);
                    }
                    uint16_t sc_w = 0;
                    uint16_t res_p16[32];
                    ptlf_rot32_to_m_exact(wu32_tile + (b * 4 + ri) * wpb, &sc_w, res_p16, src_p16, 32, B);
                    wrel_tile[b * 4 + ri] = (int16_t) (2048 + ri * 300 + b * 100);
                }
                for (int i = 0; i < 32; ++i) {
                    xi16_0[b * 32 + i] = (int16_t) (((i * 17 + b * 11) % 1023) - 511);
                    xi16_1[b * 32 + i] = (int16_t) (511 - ((i * 23 + b * 7) % 1023));
                    xi8_0[b * 32 + i]  = (int8_t)  (((i * 13 + b * 9)  % 255) - 127);
                    xi8_1[b * 32 + i]  = (int8_t)  (127 - ((i * 29 + b * 5) % 255));
                }
                xrel_0[b] = (int16_t) (3000 - b * 200);
                xrel_1[b] = (int16_t) (2500 + b * 150);
            }
            int32_t hsum_pair[2][4], hsum_4x1[4], hsum_raw[2][4];
            if (B >= 9) {
                int16_t w_unp[4 * 128];
                ptlf_unpack_tile4_poly_m9_i16(w_unp, wu32_tile, 4);
                ptlf_q8_tile4x2_poly_i16_simd(hsum_pair, B, wu32_tile, wrel_tile, xi16_0, xrel_0, xi16_1, xrel_1, 4, 2);
                ptlf_q8_tile4x1_poly_i16_simd(hsum_4x1,  B, wu32_tile, wrel_tile, xi16_0, xrel_0, 4, 2);
                ptlf_q8_tile4x2_raw_i16_simd(hsum_raw,   B, w_unp,     wrel_tile, xi16_0, xrel_0, xi16_1, xrel_1, 4, 2);
                for (int ri = 0; ri < 4; ++ri) {
                    int32_t h0 = ptlf_q8_row1_poly_i16_simd(B, wu32_tile + ri * wpb, wrel_tile + ri, 4, xi16_0, xrel_0, 4, 2);
                    int32_t h1 = ptlf_q8_row1_poly_i16_simd(B, wu32_tile + ri * wpb, wrel_tile + ri, 4, xi16_1, xrel_1, 4, 2);
                    if (hsum_pair[0][ri] != h0 || hsum_pair[1][ri] != h1 || hsum_4x1[ri] != h0 ||
                        hsum_raw[0][ri] != h0 || hsum_raw[1][ri] != h1) {
                        fprintf(stderr, "FAIL poly_i16 B=%d row %d mismatch\n", B, ri);
                        g_failures++;
                    }
                }
            } else {
                int8_t w_unp[4 * 128];
                ptlf_unpack_tile4_poly_i8(w_unp, wu32_tile, 4, B);
                ptlf_q8_tile4x2_poly_i8_simd(hsum_pair, B, wu32_tile, wrel_tile, xi8_0, xrel_0, xi8_1, xrel_1, 4, 0);
                ptlf_q8_tile4x1_poly_i8_simd(hsum_4x1,  B, wu32_tile, wrel_tile, xi8_0, xrel_0, 4, 0);
                ptlf_q8_tile4x2_raw_i8_simd(hsum_raw,   w_unp,        wrel_tile, xi8_0, xrel_0, xi8_1, xrel_1, 4, 0);
                for (int ri = 0; ri < 4; ++ri) {
                    int32_t h0 = ptlf_q8_row1_poly_i8_simd(B, wu32_tile + ri * wpb, wrel_tile + ri, 4, xi8_0, xrel_0, 4, 0);
                    int32_t h1 = ptlf_q8_row1_poly_i8_simd(B, wu32_tile + ri * wpb, wrel_tile + ri, 4, xi8_1, xrel_1, 4, 0);
                    int ok_row;
                    if (ptlf_isa_has_i8mm()) {
                        int32_t d0 = hsum_pair[0][ri] - h0;
                        int32_t d1 = hsum_pair[1][ri] - h1;
                        ok_row = (hsum_4x1[ri] == h0 && hsum_raw[0][ri] == hsum_pair[0][ri] &&
                                  hsum_raw[1][ri] == hsum_pair[1][ri] &&
                                  d0 >= 0 && d0 <= 4 * 7 && d1 >= 0 && d1 <= 4 * 7);
                    } else {
                        ok_row = (hsum_pair[0][ri] == h0 && hsum_pair[1][ri] == h1 && hsum_4x1[ri] == h0 &&
                                  hsum_raw[0][ri] == h0 && hsum_raw[1][ri] == h1);
                    }
                    if (!ok_row) {
                        fprintf(stderr, "FAIL poly_i8 B=%d row %d mismatch\n", B, ri);
                        g_failures++;
                    }
                }
            }
        }
    }
    for (int32_t c = 0; c < 7; ++c) {
        if (ptlf_ext_tg_lmhead_select_bpw(1, c) != 3 ||
            ptlf_ext_tg_lmhead_should_verify(1, c) != 0 ||
            ptlf_ext_tg_lmhead_next_count(1, c) != c + 1) {
            fprintf(stderr, "FAIL tg_lmhead draft step %d\n", (int) c);
            g_failures++;
        }
    }
    if (ptlf_ext_tg_lmhead_select_bpw(1, 7) != 9 ||
        ptlf_ext_tg_lmhead_should_verify(1, 7) != 1 ||
        ptlf_ext_tg_lmhead_next_count(1, 7) != 0 ||
        ptlf_ext_tg_lmhead_select_bpw(8, 3) != 9 ||
        ptlf_ext_tg_lmhead_rollback_pos(10, 4) != 15 ||
        ptlf_ext_tg_radix_clamp_len(15, 18) != 15) {
        fprintf(stderr, "FAIL tg_lmhead verify / rollback invariants\n");
        g_failures++;
    }
    {
        int32_t d_after = ptlf_ext_tg_update_pos_delta(18, 15, 0);
        if (ptlf_ext_tg_effective_pos(18, d_after) != 15) {
            fprintf(stderr, "FAIL tg_effective_pos after rollback\n");
            g_failures++;
        }
    }

    /* 14. Pure-PTLF16 training: exact Z[T] had32 roundtrip, polynomial-m7 AdamW/SGD, & Block-SIMD GEMM */
    {
        uint16_t e_in[32] = { 0 };
        uint16_t e_rot[32] = { 0 };
        uint16_t e_out[32] = { 0 };
        e_in[0] = PTLF_ONE16;
        ptlf_had32_fwd_row(e_rot, e_in, 32);
        ptlf_had32_inv_row(e_out, e_rot, 32);
        int32_t d0 = (int32_t) p16_code_r(e_out[0]) - (int32_t) PTLF_ONE16;
        if (p16_code_neg(e_out[0]) || d0 < -3 || d0 > 3) {
            fprintf(stderr, "FAIL ptlf_had32_inv_row(fwd_row(e0))[0]: got 0x%04x\n", (unsigned) e_out[0]);
            g_failures++;
        }
        for (size_t i = 1; i < 32; ++i) {
            if (e_out[i] != 0) {
                fprintf(stderr, "FAIL ptlf_had32_inv_row(fwd_row(e0))[%zu]: got 0x%04x, expected 0\n", i, (unsigned) e_out[i]);
                g_failures++;
            }
        }

        /* Polynomial-m7 optimizer state roundtrip vs m32_quant_elem / m32_dequant_elem */
        uint16_t opt_in[32];
        for (size_t i = 0; i < 32; ++i) {
            if (i == 7) {
                opt_in[i] = 0;
            } else {
                uint16_t mag = (uint16_t) (PTLF_ONE16 - (uint16_t) (i * 40));
                opt_in[i] = (i & 1u) ? p16_neg(mag) : mag;
            }
        }
        uint16_t ms = ptlf_p16_max_r_vec_simd(opt_in, 32);
        int32_t qv[32];
        for (size_t i = 0; i < 32; ++i) {
            qv[i] = ptlf_ext_m7_opt_quant_signed((int32_t) ms, (int32_t) opt_in[i]);
            if (qv[i] < -127 || qv[i] > 127) {
                fprintf(stderr, "FAIL m7_opt_quant_signed bounds[%zu]: %d\n", i, (int) qv[i]);
                g_failures++;
            }
        }
        uint32_t qu32[8];
        int8_t qunp[32];
        ptlf_opt_m7_pack32_simd(qu32, qv);
        ptlf_opt_m7_unpack32_simd(qunp, qu32);
        for (size_t i = 0; i < 32; ++i) {
            uint16_t got = (uint16_t) ptlf_ext_m7_opt_dequant_signed((int32_t) ms, (int32_t) qunp[i]);
            uint16_t exp = m32_dequant_elem(7, ms, m32_quant_elem(7, ms, opt_in[i]));
            check_eq_u16("m7_opt_poly_roundtrip", i, got, exp);
        }

        /* Block-SIMD training GEMM (fwd, bwd_x, bwd_w) with non-multiple tails (T=5, R=7, C=37) */
        const size_t T = 5, R = 7, C = 37;
        uint16_t X[5 * 37], W[7 * 37], dY[5 * 7];
        uint16_t Y_got[5 * 7], dX_got[5 * 37], dW_got[7 * 37];
        for (size_t i = 0; i < T * C; ++i) {
            uint16_t m = (uint16_t) (PTLF_ONE16 - 512 + (uint16_t) ((i * 19) % 256));
            X[i] = ((i * 5) & 4u) ? p16_neg(m) : m;
        }
        for (size_t i = 0; i < R * C; ++i) {
            uint16_t m = (uint16_t) (PTLF_ONE16 - 512 + (uint16_t) ((i * 29) % 256));
            W[i] = ((i * 3) & 2u) ? p16_neg(m) : m;
        }
        for (size_t i = 0; i < T * R; ++i) {
            uint16_t m = (uint16_t) (PTLF_ONE16 - 512 + (uint16_t) ((i * 13) % 256));
            dY[i] = (i & 1u) ? p16_neg(m) : m;
        }
        ptlf_train_gemm_mt(Y_got, W, X, R, C, T);
        ptlf_p16_gemm_bwd_x(dX_got, dY, W, T, R, C);
        ptlf_p16_gemm_bwd_w(dW_got, dY, X, T, R, C);

        for (size_t t = 0; t < T; ++t) {
            for (size_t r = 0; r < R; ++r) {
                uint16_t ref = ptlf_p16_dot_vec(W + r * C, X + t * C, C);
                uint16_t got = Y_got[t * R + r];
                if (p16_code_r(ref) > PTLF_ONE16 - 512) {
                    int32_t dr = (int32_t) p16_code_r(got) - (int32_t) p16_code_r(ref);
                    if (p16_code_neg(got) != p16_code_neg(ref) || dr < -8 || dr > 8) {
                        fprintf(stderr, "FAIL train_gemm_mt[%zu,%zu]: got 0x%04x vs ref 0x%04x\n",
                                t, r, (unsigned) got, (unsigned) ref);
                        g_failures++;
                    }
                }
            }
        }
        for (size_t r = 0; r < R; ++r) {
            for (size_t c = 0; c < C; ++c) {
                uint16_t ref = 0;
                for (size_t t = 0; t < T; ++t) {
                    ref = p16_add(ref, p16_mul(dY[t * R + r], X[t * C + c]));
                }
                uint16_t got = dW_got[r * C + c];
                if (p16_code_r(ref) > PTLF_ONE16 - 512) {
                    int32_t dr = (int32_t) p16_code_r(got) - (int32_t) p16_code_r(ref);
                    if (p16_code_neg(got) != p16_code_neg(ref) || dr < -8 || dr > 8) {
                        fprintf(stderr, "FAIL gemm_bwd_w[%zu,%zu]: got 0x%04x vs ref 0x%04x\n",
                                r, c, (unsigned) got, (unsigned) ref);
                        g_failures++;
                    }
                }
            }
        }

        /* AdamW & SGD step descent sanity check */
        uint16_t w_adam[32], g_adam[32];
        for (size_t i = 0; i < 32; ++i) {
            w_adam[i] = PTLF_ONE16;
            g_adam[i] = PTLF_ONE16 - 512;
        }
        ptlf_train_param_t tp;
        size_t max_n = 0;
        ptlf_train_param_init(&tp, w_adam, 1, 32, 0, 0, 0, &max_n);
        uint16_t b1 = (uint16_t) ptlf_ext_p16_ADAM_B1();
        uint16_t b2 = (uint16_t) ptlf_ext_p16_ADAM_B2();
        uint16_t eps = (uint16_t) ptlf_ext_p16_ADAM_EPS();
        uint16_t inv1 = p16_div(PTLF_ONE16, p16_sub(PTLF_ONE16, b1));
        uint16_t inv2 = p16_div(PTLF_ONE16, p16_sub(PTLF_ONE16, b2));
        uint16_t lr = PTLF_ONE16 - 1024;
        ptlf_train_param_step(&tp, g_adam, 1, lr, b1, b2, inv1, inv2, eps, 0);
        if (!ptlf_p16_gt(PTLF_ONE16, tp.w[0])) {
            fprintf(stderr, "FAIL ptlf_p16_adamw_step_m7 did not decrease positive weight\n");
            g_failures++;
        }
        ptlf_train_param_free(&tp);
    }

    /* 15. Rocq-extracted AMX-INT8, AVX/AVX-512 VNNI, and ARMv8.6 NEON (i8mm/sdot/vqtbl) ISA kernels */
    {
        /* 15a. VNNI 8x16x4 offset bijection (amx_vnni_off_bounds_inj) */
        uint8_t seen[512];
        memset(seen, 0, sizeof(seen));
        for (int32_t kd = 0; kd < 8; ++kd) {
            for (int32_t n = 0; n < 16; ++n) {
                for (int32_t j = 0; j < 4; ++j) {
                    int32_t off = ptlf_ext_amx_vnni_off(kd, n, j);
                    if (off < 0 || off >= 512 || seen[off]) {
                        fprintf(stderr, "FAIL amx_vnni_off(%d,%d,%d) = %d\n", (int) kd, (int) n, (int) j, (int) off);
                        g_failures++;
                    } else {
                        seen[off] = 1;
                    }
                }
            }
        }

        /* 15b. NEON vqtbl3q byte-pair index (isa_neon_trib_bidx_v16_spec) */
        for (int32_t k = 0; k <= 16; ++k) {
            uint16_t vin[32];
            uint16_t vout[32];
            for (size_t i = 0; i < PTLF_ISA_V16_LANES; ++i) vin[i] = (uint16_t) k;
            ptlf_isa_v16_storeu(vout, ptlf_ext_isa_neon_trib_bidx_v16(ptlf_isa_v16_loadu(vin)));
            if ((vout[0] & 255u) != (uint16_t) (2 * k) || (vout[0] >> 8) != (uint16_t) (2 * k + 1)) {
                fprintf(stderr, "FAIL isa_neon_trib_bidx_v16(%d) = 0x%04x\n", (int) k, (unsigned) vout[0]);
                g_failures++;
            }
        }

        /* 15c. Unsigned bias, wsum128, VNNI/sdot MAC equivalence, and i8mm 4x2 equivalence */
        int8_t x0[32], x1[32], w0[32], w1[32], w2[32], w3[32];
        int16_t x16[32], w16[32];
        for (int i = 0; i < 32; ++i) {
            x0[i] = (i == 0) ? -128 : ((i == 1) ? 127 : (int8_t) ((i * 17) % 255 - 127));
            x1[i] = (int8_t) (127 - ((i * 23) % 255));
            w0[i] = (i == 0) ? 127 : ((i == 1) ? -128 : (int8_t) ((i * 11 + 3) % 255 - 127));
            w1[i] = (int8_t) (((i * 19 + 7) % 255) - 127);
            w2[i] = (int8_t) (120 - ((i * 13) % 241));
            w3[i] = (int8_t) (((i * 29 + 5) % 251) - 125);
            x16[i] = (int16_t) (((i * 73) % 1023) - 511);
            w16[i] = (int16_t) (511 - ((i * 41) % 1023));
        }
        uint8_t u0[32];
        ptlf_isa_amx_u8_bias128_b32(u0, x0);
        int32_t wsum0_ref = 0;
        for (int i = 0; i < 32; ++i) {
            if ((int32_t) u0[i] != (int32_t) x0[i] + 128) {
                fprintf(stderr, "FAIL isa_amx_u8_bias_b32[%d]: got %u vs %d\n", i, (unsigned) u0[i], (int) x0[i] + 128);
                g_failures++;
            }
            wsum0_ref += 128 * (int32_t) w0[i];
        }
        int32_t wsum0_got = ptlf_ext_isa_amx_wsum128_b32(ptlf_isa_b32_loadu_i8(w0));
        check_eq_i32("isa_amx_wsum128_b32", 0, wsum0_got, wsum0_ref);

        const ptlf_isa_b32_t vx0 = ptlf_isa_b32_loadu_i8(x0);
        const ptlf_isa_b32_t vx1 = ptlf_isa_b32_loadu_i8(x1);
        const ptlf_isa_b32_t vw0 = ptlf_isa_b32_loadu_i8(w0);
        const ptlf_isa_b32_t vw1 = ptlf_isa_b32_loadu_i8(w1);
        const ptlf_isa_b32_t vw2 = ptlf_isa_b32_loadu_i8(w2);
        const ptlf_isa_b32_t vw3 = ptlf_isa_b32_loadu_i8(w3);
        const ptlf_isa_b8_t z8 = ptlf_isa_b8_set1(0);

        int32_t m_ref[8], m_vnni[8], m_sdot[8];
        ptlf_isa_b8_storeu_i32(m_ref,  ptlf_ext_isa_mac_i8_b8(z8, vx0, vw0, 913));
        ptlf_isa_b8_storeu_i32(m_vnni, ptlf_ext_isa_vnni_mac_i8_b8(z8, vx0, vw0, 913));
        ptlf_isa_b8_storeu_i32(m_sdot, ptlf_ext_isa_neon_sdot_mac_i8_b8(z8, vx0, vw0, 913));
        for (size_t k = 0; k < 8; ++k) {
            check_eq_i32("isa_vnni_mac_i8_equiv", k, m_vnni[k], m_ref[k]);
            check_eq_i32("isa_neon_sdot_mac_i8_equiv", k, m_sdot[k], m_ref[k]);
        }

        ptlf_isa_b32_i32_t z32 = { z8, z8, z8, z8 };
        int32_t m2_ref[32], m2_vnni[32], m2_sdot[32];
        ptlf_isa_b32_i32_storeu(m2_ref,  ptlf_ext_isa_mac2x2_i8_b8(z32, vx0, vx1, vw0, vw1, 701, 811, 919, 1021));
        ptlf_isa_b32_i32_storeu(m2_vnni, ptlf_ext_isa_vnni_mac2x2_i8_b8(z32, vx0, vx1, vw0, vw1, 701, 811, 919, 1021));
        ptlf_isa_b32_i32_storeu(m2_sdot, ptlf_ext_isa_neon_sdot_mac2x2_i8_b8(z32, vx0, vx1, vw0, vw1, 701, 811, 919, 1021));
        for (size_t k = 0; k < 32; ++k) {
            check_eq_i32("isa_vnni_mac2x2_i8_equiv", k, m2_vnni[k], m2_ref[k]);
            check_eq_i32("isa_neon_sdot_mac2x2_i8_equiv", k, m2_sdot[k], m2_ref[k]);
        }

        const ptlf_isa_b32_i16_t vx16 = ptlf_isa_b32_i16_loadu(x16);
        const ptlf_isa_b32_i16_t vw16 = ptlf_isa_b32_i16_loadu(w16);
        int32_t dot16_vnni = ptlf_isa_b8_hsum(ptlf_ext_isa_vnni_dot_i16_b8(vx16, vw16));
        int32_t dot16_ref  = ptlf_ext_isa_dot32_i16_b32(vx16, vw16);
        check_eq_i32("isa_vnni_dot_i16_equiv", 0, dot16_vnni, dot16_ref);

        int32_t sc0_arr[8] = { 511, 733, 991, 1409, 0, 0, 0, 0 };
        int32_t sc1_arr[8] = { 617, 829, 1103, 1601, 0, 0, 0, 0 };
        const ptlf_isa_b8_t vsc0 = ptlf_isa_b8_loadu_i32(sc0_arr);
        const ptlf_isa_b8_t vsc1 = ptlf_isa_b8_loadu_i32(sc1_arr);
        int32_t i8mm_got[8], dot32_ref[8];
        ptlf_isa_b8_storeu_i32(i8mm_got,  ptlf_ext_isa_neon_i8mm_mac4x2_b8(z8, vx0, vx1, vw0, vw1, vw2, vw3, vsc0, vsc1));
        ptlf_isa_b8_storeu_i32(dot32_ref, ptlf_ext_isa_mac4x2_dot32_b8(z8, vx0, vx1, vw0, vw1, vw2, vw3, vsc0, vsc1));
        for (size_t k = 0; k < 8; ++k) {
            check_eq_i32("isa_neon_i8mm_mac4x2_equiv", k, i8mm_got[k], dot32_ref[k]);
        }

        /* 15d. Full 16x16 AMX panel pack + GEMM over nb=20 blocks (> 1 chunk of 16, sh_chunk=2) */
        enum { NB_AMX = 20 };
        int8_t  a_raw[NB_AMX][16][32];
        uint8_t a_u8_panel[NB_AMX * 512];
        int16_t a_rel_panel[NB_AMX * 16];
        int8_t  b_rows[NB_AMX][16][32];
        int8_t  b_amx_panel[NB_AMX * 512];
        int32_t b_wsum_panel[NB_AMX * 16];
        int16_t b_rel_panel[NB_AMX * 16];
        for (int b = 0; b < NB_AMX; ++b) {
            for (int m = 0; m < 16; ++m) {
                for (int i = 0; i < 32; ++i) {
                    a_raw[b][m][i]  = (int8_t) (((b * 7 + m * 13 + i * 19) % 255) - 127);
                    b_rows[b][m][i] = (int8_t) (127 - ((b * 11 + m * 17 + i * 23) % 255));
                }
                ptlf_isa_amx_u8_bias128_b32(a_u8_panel + b * 512 + m * 32, a_raw[b][m]);
                a_rel_panel[b * 16 + m] = (int16_t) (2048 + ((b * 31 + m * 97) % 2000));
                b_rel_panel[b * 16 + m] = (int16_t) (1800 + ((b * 43 + m * 83) % 2200));
            }
            ptlf_isa_amx_pack_b16_k32(
                b_amx_panel + b * 512, b_wsum_panel + b * 16,
                b_rows[b][0], b_rows[b][4], b_rows[b][8], b_rows[b][12]);
        }
        int32_t amx_got[16][16];
        ptlf_isa_amx_gemm_16x16(amx_got, a_u8_panel, a_rel_panel, b_amx_panel, b_wsum_panel, b_rel_panel, NB_AMX, 2);
        for (int m = 0; m < 16; ++m) {
            for (int n = 0; n < 16; ++n) {
                int32_t tot_ref = 0;
                for (int b0 = 0; b0 < NB_AMX; b0 += 16) {
                    int bend = (b0 + 16 < NB_AMX) ? (b0 + 16) : NB_AMX;
                    int32_t c_acc = 0;
                    for (int b = b0; b < bend; ++b) {
                        int32_t d32 = 0;
                        for (int i = 0; i < 32; ++i) {
                            d32 += (int32_t) a_raw[b][m][i] * (int32_t) b_rows[b][n][i];
                        }
                        int32_t sc = ptlf_ext_m_mulhrs_s16((int32_t) b_rel_panel[b * 16 + n], (int32_t) a_rel_panel[b * 16 + m]);
                        c_acc += ptlf_ext_asr(d32 * sc, 3);
                    }
                    tot_ref += ptlf_ext_asr(c_acc, 2);
                }
                check_eq_i32("isa_amx_gemm_16x16", (size_t) (m * 16 + n), amx_got[m][n], tot_ref);
            }
        }
    }

    if (g_failures > 0) {
        fprintf(stderr, "FAILED %d checks\n", g_failures);
        return 1;
    }
    printf("All PTLF lemma & mixed-m kernel C99 checks passed!\n");
    return 0;
}
