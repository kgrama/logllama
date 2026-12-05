// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF.
// Test runner for the Rocq-emitted PTLF16, m32, ops, and mixed-m kernel C99 headers.
#include "../ggml/src/ptlf/ptlf_lemmas.h"
#include "../ggml/src/ptlf/ptlf_lemmas_tv.h"
#include "../ggml/src/ptlf/ptlf_simd.h"
#include "../ggml/src/ptlf/ptlf_radix_kv.h"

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

    /* 8. Custom loader policy (PTLF16 on disk -> m7 / mB) vs Rocq VM */
    const uint16_t got_bpw[10] = {
        (uint16_t)ptlf_select_bpw(4, 1, PTLF_ROLE_NORM_1D),
        (uint16_t)ptlf_select_bpw(4, 3, PTLF_ROLE_TENSOR_3D),
        (uint16_t)ptlf_select_bpw(4, 2, PTLF_ROLE_ALTUP),
        (uint16_t)ptlf_select_bpw(4, 2, PTLF_ROLE_MOE),
        (uint16_t)ptlf_select_bpw(4, 2, PTLF_ROLE_EMBED),
        (uint16_t)ptlf_select_bpw(4, 2, PTLF_ROLE_LMHEAD),
        (uint16_t)ptlf_select_bpw(4, 2, PTLF_ROLE_LORA),
        (uint16_t)ptlf_select_bpw(4, 2, PTLF_ROLE_LINEAR_2D),
        (uint16_t)ptlf_select_bpw(2, 2, PTLF_ROLE_LINEAR_2D),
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

    /* 11. q8-matching SIMD ISA, relative scales, dot, V-wsum, & cost model */
    if (ptlf_ext_simd_total_insns(ptlf_ext_cost_ptlf_m_q8_i8_block()) != 6 ||
        ptlf_ext_simd_total_insns(ptlf_ext_cost_ptlf_m_q8_i16_block()) != 7 ||
        ptlf_ext_simd_total_insns(ptlf_ext_cost_ggml_q8_0_block()) != 10) {
        fprintf(stderr, "FAIL SIMD block cost model mismatch\n");
        g_failures++;
    }
    for (int base = -255; base <= 255; base += 32) {
        int16_t in16[32];
        int8_t out8[32];
        for (int i = 0; i < 32; ++i) {
            int v = base + i;
            if (v > 255) v = 255;
            in16[i] = (int16_t) v;
        }
        ptlf_m8_to_i8_block_simd(out8, in16);
        for (int i = 0; i < 32; ++i) {
            int v = in16[i];
            int exp_m = (int) ptlf_ext_m_lin_i8_from_m8(v < 0 ? -v : v);
            int exp_s = v < 0 ? -exp_m : exp_m;
            if ((int) out8[i] != exp_s) {
                fprintf(stderr, "FAIL ptlf_m8_to_i8_block_simd[%d]: got %d, expected %d\n", v, (int) out8[i], exp_s);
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
        ptlf_m8_compute_rel_scales_simd(rel_out, &tok_q, &tok_nz, sc_in, 10);
        int32_t q_max_u = (int32_t) tok_q + (PTLF_BIAS16 / PTLF_RUNGS16);
        for (size_t i = 0; i < 10; ++i) {
            int16_t exp_r = (int16_t) ptlf_ext_m_rel_scale_q12(q_max_u, (int32_t) sc_in[i]);
            if (rel_out[i] != exp_r) {
                fprintf(stderr, "FAIL ptlf_m8_compute_rel_scales_simd[%zu]: got %d, expected %d\n", i, (int) rel_out[i], (int) exp_r);
                g_failures++;
            }
        }
        /* Attention V weighted sum exact 1.0 identity test (verifies no 2x scaling bug) */
        int16_t v_blk[32];
        for (int i = 0; i < 32; ++i) v_blk[i] = (i == 0) ? 255 : 0;
        const int16_t * v_ptrs[1] = { v_blk };
        const uint16_t pv_sc[1]   = { PTLF_ONE16 };
        int16_t pv_rel[1];
        int16_t q_pv = 0;
        uint16_t nz_pv = 0;
        ptlf_m8_compute_rel_scales_simd(pv_rel, &q_pv, &nz_pv, pv_sc, 1);
        int32_t va_tot[32] = { 0 };
        ptlf_m8_wsum_v_chunk_simd(va_tot, v_ptrs, pv_rel, 1, 0);
        uint16_t v_enc = ptlf_m_q8_encode_hsum(va_tot[0], ptlf_ext_m_attn_v_r_bias((int32_t) q_pv), -3);
        int32_t diff_v = (int32_t) v_enc - PTLF_ONE16;
        if (diff_v < -2 || diff_v > 2) {
            fprintf(stderr, "FAIL attn V wsum unit scale: got %u, expected ~%u\n", (unsigned) v_enc, (unsigned) PTLF_ONE16);
            g_failures++;
        }
    }

    /* 12. m10 3-in-uint32 pack/unpack, SIMD tile4x2_m10, & TG LM head state machine */
    for (int32_t q = -511; q <= 511; ++q) {
        int32_t q1 = (q * 7) % 511;
        int32_t q2 = (-q * 13) % 511;
        int32_t w  = ptlf_ext_m10_pack3_u32(q, q1, q2);
        if (w < 0 || w >= 1073741824 ||
            ptlf_ext_m10_unpack0(w) != q ||
            ptlf_ext_m10_unpack1(w) != q1 ||
            ptlf_ext_m10_unpack2(w) != q2) {
            fprintf(stderr, "FAIL m10_pack3_u32 roundtrip at q=%d\n", (int) q);
            g_failures++;
        }
    }
    {
        uint16_t src_p16[32];
        for (int i = 0; i < 32; ++i) {
            uint16_t r = (uint16_t) (PTLF_ONE16 + (i * 37) - 512);
            src_p16[i] = (i & 3) ? r : (uint16_t) (r | PTLF_SIGN16);
        }
        uint32_t u32_blk[11];
        int16_t  ref_i16[32], got_i16[32];
        uint16_t sc_m10 = 0;
        ptlf_rot32_to_m_simd(u32_blk, ref_i16, NULL, NULL, &sc_m10, NULL, src_p16, 32, 10);
        ptlf_unpack_m10_i16_simd(got_i16, u32_blk);
        for (int i = 0; i < 32; ++i) {
            if (got_i16[i] != ref_i16[i] || ref_i16[i] < -511 || ref_i16[i] > 511) {
                fprintf(stderr, "FAIL ptlf_unpack_m10_i16_simd[%d]: got %d, ref %d\n", i, (int) got_i16[i], (int) ref_i16[i]);
                g_failures++;
            }
        }
        uint32_t wu32_tile[4 * 4 * 11];
        int16_t  wrel_tile[4 * 4];
        int16_t  xi16_0[4 * 32], xi16_1[4 * 32];
        int16_t  xrel_0[4], xrel_1[4];
        for (int b = 0; b < 4; ++b) {
            for (int ri = 0; ri < 4; ++ri) {
                memcpy(wu32_tile + (b * 4 + ri) * 11, u32_blk, 11 * sizeof(uint32_t));
                wrel_tile[b * 4 + ri] = (int16_t) (2048 + ri * 300 + b * 100);
            }
            for (int i = 0; i < 32; ++i) {
                xi16_0[b * 32 + i] = (int16_t) (((i * 17 + b * 11) % 511) - 255);
                xi16_1[b * 32 + i] = (int16_t) (255 - ((i * 23 + b * 7) % 511));
            }
            xrel_0[b] = (int16_t) (3000 - b * 200);
            xrel_1[b] = (int16_t) (2500 + b * 150);
        }
        int32_t hsum_pair[2][4], hsum_4x1[4];
        ptlf_q8_tile4x2_m10_simd(hsum_pair, wu32_tile, wrel_tile, xi16_0, xrel_0, xi16_1, xrel_1, 4, 2);
        ptlf_q8_tile4x1_m10_simd(hsum_4x1, wu32_tile, wrel_tile, xi16_0, xrel_0, 4, 2);
        for (int ri = 0; ri < 4; ++ri) {
            int32_t h0 = ptlf_q8_row1_m10_simd(wu32_tile + ri * 11, wrel_tile + ri, 4, xi16_0, xrel_0, 4, 2);
            int32_t h1 = ptlf_q8_row1_m10_simd(wu32_tile + ri * 11, wrel_tile + ri, 4, xi16_1, xrel_1, 4, 2);
            if (hsum_pair[0][ri] != h0 || hsum_pair[1][ri] != h1 || hsum_4x1[ri] != h0) {
                fprintf(stderr, "FAIL m10 tile/row1 mismatch row %d: (%d,%d,%d) vs (%d,%d)\n",
                        ri, (int) hsum_pair[0][ri], (int) hsum_pair[1][ri], (int) hsum_4x1[ri], (int) h0, (int) h1);
                g_failures++;
            }
        }
    }
    for (int32_t c = 0; c < 7; ++c) {
        if (ptlf_ext_tg_lmhead_select_bpw(1, c) != 2 ||
            ptlf_ext_tg_lmhead_should_verify(1, c) != 0 ||
            ptlf_ext_tg_lmhead_next_count(1, c) != c + 1) {
            fprintf(stderr, "FAIL tg_lmhead draft step %d\n", (int) c);
            g_failures++;
        }
    }
    if (ptlf_ext_tg_lmhead_select_bpw(1, 7) != 10 ||
        ptlf_ext_tg_lmhead_should_verify(1, 7) != 1 ||
        ptlf_ext_tg_lmhead_next_count(1, 7) != 0 ||
        ptlf_ext_tg_lmhead_select_bpw(8, 3) != 10 ||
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

    if (g_failures > 0) {
        fprintf(stderr, "FAILED %d checks\n", g_failures);
        return 1;
    }
    printf("All PTLF lemma & mixed-m kernel C99 checks passed!\n");
    return 0;
}
