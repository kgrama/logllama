# Properties of the PTLF16 number system

What the `PTLF16` number system is, which properties the Rocq proofs establish, and how inference, activations, convolution and training use them.

Each claim on this page names the theorem and the file that states it. The files are in [docs/ptlf-spec](../ptlf-spec/).

For the layout of the packed formats, read [PTLF16 workflow, formats and implemented features](implementation.md).

## The code layout

A `PTLF16` code is a 16-bit unsigned integer. Bit 15 is the sign. The other 15 bits are the magnitude field `r`.

The bias is 16,384. A code with `r` equal to 16,384 has the value 1. There are 256 codes for each power of the base `T`.

The specification defines the value of a code in 2 files:

| File | Value of a code with exponent `e = r - 16384` | Use |
| :--- | :--- | :--- |
| [ptlf_pure_log.v](../ptlf-spec/ptlf_pure_log.v) | `T^(e / 256)` | The integer operations that are translated to C |
| [ptlf16.v](../ptlf-spec/ptlf16.v) | `T^q * (1 + k * (T - 1) / 256)`, where `e = 256 * q + k` | The proofs about real numbers |

The 2 definitions give the same value when `k` is 0. This page says which definition each theorem is about.

### Zero is exact and has its own code

If `r` is 0, the value is exactly zero. This holds with the sign bit clear and with it set (`decode_zero`, `decode_signed_zero`, `ptlf16.v`).

The encoder never produces the zero code for a number that is not zero. It limits `r` to the range 1 to 32,767 (`encode_r_range`, `encode_r_never_zero`).

### The value rises with the code

A larger code never has a smaller magnitude (`p16_mag_mono`). Every magnitude is above zero (`p16_mag_pos`).

The code can therefore compare 2 values by comparing their codes as integers. The signed comparison `p16_le_signed` in [ptlf_ops.v](../ptlf-spec/ptlf_ops.v) does this.

### The range is fixed and every operation saturates

The exponent `e` stays between -16,383 and 16,383 (`span_exponent_range`). The magnitudes lie between `T^-64` and `T^64` (`p16_lo_above_pw64`, `p16_hi_below_pw64`).

Multiply, divide, the square roots and the exponential limit `r` to the range 1 to 32,767. A result that is too large becomes the largest code. A result that is too small becomes the smallest code.

Addition limits `r` to 32,767 at most. When 2 values of opposite sign cancel, it returns the zero code.

No code represents infinity or "not a number".

## The base T

`T` is the tribonacci constant. [ptlf_trib.v](../ptlf-spec/ptlf_trib.v) proves that:

- `T^3 = T^2 + T + 1` (`TR_cubic`)
- `T` is the only solution between 1 and 2 (`TR_unique`)
- `T` is between 1.8 and 1.84 (`TR_bounds`)

Because of the first property, any power of `T` equals `a * T^2 + b * T + c` for 3 integers. The specification calls these triples `Z[T]`.

Multiplying or dividing a triple by `T` only moves and adds the 3 integers. Both steps are exact, and each one reverses the other (`zt_up_mul`, `zt_dn_mul`, `zt_dn_up`, `zt_up_dn`).

The triple for `T^n` has exactly the value `T^n` for every integer `n` (`tpow_val`).

The integer code stores `T` as a fraction with denominator 2^30. The error of that fraction is less than 1 part in 2^30 (`TR_fp_err`, `ptlf16.v`).

## What each operation costs

The operations below are the definitions in `ptlf_pure_log.v` and `ptlf_ops.v`. The generation script checks that the generated C headers contain no 64-bit integer types and no floating-point types.

`ptlf_ops.v` defines the exponential and SiLU a second time, on the arithmetic of `ptlf16.v`. The theorems `p16_exp_zero`, `p16_exp_pos` and `p16_silu_zero` are about those definitions.

| Operation | What the code does | Theorems |
| :--- | :--- | :--- |
| Multiply | Adds the 2 magnitude fields, subtracts the bias, and combines the sign bits | `p16_mul_z_comm` |
| Divide | Subtracts the magnitude fields and adds the bias | None by this name. If either input is zero, the definition returns zero |
| Square root | Halves the exponent | `p16_sqrt_one`, `p16_sqrt_T2`, `p16_sqrt_pos` |
| Reciprocal square root | Halves the exponent and negates it | `p16_rsqrt_one`, `p16_rsqrt_T2`, `p16_rsqrt_pos` |
| Negate | Flips the sign bit | `p16_neg_decode` |
| ReLU | Tests the sign bit | `p16_relu_decode`, `p16_relu_idemp` |
| Add | Takes the larger code and adds a correction from a table | `p16_add_z_comm` |
| Subtract | Negates the second input and adds | `p16_sub_z_self` |
| Exponential | Multiplies by `1 / ln T` and converts the result into an exponent | `p16_exp_zero`, `p16_exp_pos` |

Some of these results are exact:

- Negating a code negates its value exactly (`p16_neg_decode`).
- ReLU gives exactly the larger of zero and the input value (`p16_relu_decode`).
- Subtracting a code from itself gives exactly zero (`p16_sub_z_self`).
- Adding and multiplying give the same code in either order (`p16_add_z_comm`, `p16_mul_z_comm`).
- The exponential in `ptlf_ops.v` never returns the zero code (`p16_exp_pos`).

Addition has one more rule. If the 2 magnitude fields differ by 2,848 or more, the result is the larger input (`p16_combine_ge_z`, `ptlf_pure_log.v`).

### Exact arithmetic in the mantissa definition

For the definition in `ptlf16.v`, 4 theorems show that integer triples compute each result with no rounding. The theorems are `p16_mul_zt_exact`, `p16_div_zt_exact`, `p16_add_zt_exact` and `p16_sub_zt_exact`.

Rounding happens once, when the code packs the triple back into 16 bits. `zt_fp_approx_err` bounds the error of that step.

## How large the rounding error is

These theorems are about the definition in `ptlf16.v`.

The step between 2 codes is `(T - 1) / 256`, which is about 0.328% of a power of `T`. Encoding a number and decoding it again changes it by half a step at most (`roundtrip_half_step`). As a fraction of the number, the change is 0.164% at most (`roundtrip_half_step_rel`).

Both theorems assume the encoder rounds to the nearest step. They do not cover the floating-point code that reads a model file.

[ptlf_shannon.v](../ptlf-spec/ptlf_shannon.v) turns the step into an energy loss. Energy means the sum of the squares of the values.

- Suppose each value has a relative error of half a step at most. The error energy is then at most `step^2 / 4` of the value energy (`pointwise_rel_err_energy_loss`).
- The file takes `step^2 / 12` as the expected loss. For `PTLF16` it stores this as 962 parts in 2^30 (`shannon_ptlf16_bracket`).
- The stored loss rises at each smaller format, from `PTLF16` down to 2 magnitude bits (`shannon_eloss_monotone`).
- The Walsh-Hadamard transform keeps the energy of a block the same (`trib_had_energy_parseval`).

`kld_from_energy_loss_bound` relates the energy loss to the change in a model's output distribution. The theorem takes that relation as an assumption and rearranges it. It does not derive it.

## What the properties give inference

### Matrix products

The loader applies a sign flip and a Walsh-Hadamard transform to each block of 32 weights. [ptlf_hadamard.v](../ptlf-spec/ptlf_hadamard.v) proves 4 properties of that step for real numbers:

- it keeps the dot product of 2 blocks the same (`srot_vdot`)
- it keeps the sum of squares the same (`srot_sumsq`)
- it is linear, so the transform of a sum is the sum of the transforms (`srot_vadd`)
- applying the transform and then the sign flip reverses it exactly (`srot_inverse`)

Because of the first property, a kernel can multiply transformed weights by transformed inputs. It does not need to reverse the transform.

Each block has one `PTLF16` scale. The scales of a weight block and an input block factor out of the dot product (`hoisted_block_scale_eq`, [ptlf_kernels.v](../ptlf-spec/ptlf_kernels.v)). The kernel multiplies small integers and applies the 2 scales once, by adding their codes.

The specification proves that these integer steps stay within 32 bits:

| Step | Bound | Theorem |
| :--- | :--- | :--- |
| Transform of a block of 32 | Inputs up to 3,767 give outputs up to 120,544 | `fwht32_i32_no_overflow` |
| Dot product of 32 pairs of 8-bit values | At most 516,128 | `amx_dot_bound` |
| Dot product times a mantissa | Fits in a signed 32-bit integer | `amx_dpbusd_mant_no_overflow` |

### Norms

RMSNorm divides each value by the root of the mean square. In `PTLF16` the code computes the reciprocal root by halving and negating an exponent. The definition is `p16_rmsnorm` in `ptlf_ops.v`.

For real numbers, a positive scale on the whole input cancels in RMSNorm and in LayerNorm (`rmsnorm_scale_cancel`, `layernorm_scale_cancel`). The theorems set epsilon to 0. A positive scale also passes through ReLU (`relu_scale_cancel`).

For the integer definitions, the proofs show that the output has the same length as the input (`p16_rmsnorm_length`, `p16_layernorm_length`).

### Softmax and attention

The integer softmax subtracts the largest input from every input before it takes exponentials. It then divides each exponential by their sum. The definition is `p16_softmax` in `ptlf_ops.v`.

The proofs show that the output has the same length as the input (`p16_softmax_length`).

For attention sinks, [ptlf_attn_sinks_glu.v](../ptlf-spec/ptlf_attn_sinks_glu.v) proves 3 properties of the real function:

- every probability is above zero (`sink_prob_pos`)
- the probabilities of the context sum to less than 1, and they sum to exactly 1 with the sink (`sink_softmax_mass_partition`)
- adding the same number to every score does not change the result (`sink_denom_shift_inv`)

For the tiled attention kernel, [ptlf_cuda_proofs.v](../ptlf-spec/ptlf_cuda_proofs.v) proves that:

- tiles of 32 cover every key once (`flash_attn_tile_partition`)
- the running maximum gives the same result in any grouping of tiles (`flash_attn_online_max_assoc`)
- rescaling the running sums is linear (`flash_attn_online_rescale_exact`)

### Position embeddings

A rotary position embedding rotates each pair of values by an angle. For real numbers, the rotation keeps the sum of squares of the pair the same (`rope_pair_norm_pres`, `ptlf_ops.v`).

## What the proofs say about gated linear units

A gated linear unit (GLU) multiplies an "up" value by an activation of a "gate" value. The specification defines 2 kinds.

### SwiGLU

The integer definitions are in `ptlf_pure_log.v`:

- `sigmoid(x) = 1 / (1 + exp(-x))` (`p16_sig_z`)
- `SiLU(x) = x * sigmoid(x)` (`p16_silu_z`)
- `SwiGLU(gate, up) = SiLU(gate) * up` (`p16_swiglu_z`)

One SwiGLU uses 1 exponential, 1 addition, 1 division and 2 multiplications. In `PTLF16`, the division and the 2 multiplications are each one integer addition or subtraction of codes.

`ptlf_ops.v` has definitions of the same form. For those definitions, the proofs show that:

- `SiLU(0)` is exactly the zero code (`p16_silu_zero`)
- `exp(0)` is exactly the code for 1 (`p16_exp_zero`)
- the exponential never returns the zero code (`p16_exp_pos`)

Some models limit the gate and the up value before the activation. For the real function with those limits:

- a gate of 0 gives 0 (`r_swiglu_clamped_zero_gate`)
- an up value of -1 gives 0 (`r_swiglu_clamped_zero_up_neg1`)
- the limited values stay inside the limit (`r_swiglu_clamped_bounds`)

### GeGLU

GeGLU uses the GELU activation in its `tanh` form. [ptlf_gemma4.v](../ptlf-spec/ptlf_gemma4.v) proves these properties of the real functions:

- the sigmoid is between 0 and 1 (`r_sigmoid_bounds`)
- `sigmoid(-x) = 1 - sigmoid(x)` (`r_sigmoid_sym`)
- `tanh(0) = 0`, `tanh(-x) = -tanh(x)`, and `tanh` is between -1 and 1 (`r_tanh_0`, `r_tanh_odd`, `r_tanh_bounds`)
- `GELU(0) = 0` (`r_gelu_tanh_0`)
- GeGLU is 0 when the gate is 0 or the up value is 0 (`r_geglu_zero_gate`, `r_geglu_zero_up`)

The same file proves that logit soft-capping keeps every output inside the cap (`r_softcap_strict_bounds`).

### Fusing the gate, the up projection and the activation

The feed-forward layer computes a gate product and an up product from the same input. It then applies the GLU.

[ptlf_graph_ffn.v](../ptlf-spec/ptlf_graph_ffn.v) proves that one pass over the input gives the same codes as the 3 separate steps. This holds for any GLU function (`ffn_glu_fused_eq`).

It also proves the same for a pass that handles 4 rows at a time, and for a pass that packs the result (`ffn_glu_fused_tile4_eq`, `ffn_glu_pack_fused_eq`).

### What these proofs do not say

The theorems about the sigmoid, `tanh`, GELU and the limits are about real functions. The theorems about the integer functions give exact values at zero and equal results between orderings of the same steps.

This page lists every theorem whose name contains `glu`, `gelu`, `silu`, `sigmoid` or `tanh`. None of them bounds the distance between an integer activation and the real function.

## What the proofs say about convolution and recurrent layers

Gated DeltaNet layers use a 1-dimensional convolution and a recurrent state. The proofs are in [ptlf_deltanet.v](../ptlf-spec/ptlf_deltanet.v).

### Convolution

The convolution weights are stored as one flat array. The index of channel `c` and tap `j` is `c * d_conv + j`.

The proofs show that:

- the index stays inside the array (`dn_conv_idx_lt`)
- 2 different pairs of channel and tap never share an index (`dn_conv_idx_inj`)

These are the only theorems with `conv` in the name that concern convolution. The specification has no theorem about the convolution sum.

### Recurrent state

The state index is `h * (dk * dv) + i * dv + j`. Every position maps to one index, and every index maps back to one position (`dn_state_idx_lt`, `dn_state_idx_inj`, `dn_state_idx_surj`).

### Gates

For the real functions, the proofs show that:

- softplus is above zero (`r_softplus_pos`)
- `softplus(x) = x + ln(1 + exp(-x))`, the form the code uses for positive inputs (`r_softplus_stable`)
- the decay gate is above 0 and at most 1 when its coefficient is 0 or below (`r_decay_bounds`)
- the update gate is between 0 and 1 (`r_dn_beta_bounds`)
- the scale for the L2 norm is above zero (`r_l2_scale_pos`)

The natural logarithm of a `PTLF16` value is its exponent divided by `256 / ln T` (`r_ln_ptlf_scale`). The integer logarithm `p16_ln_z` uses this. It converts the exponent to a `PTLF16` code and divides once.

## What the properties give training

### Training in the transformed basis

The trainer keeps the weights in the transformed basis. [ptlf_train.v](../ptlf-spec/ptlf_train.v) proves 7 properties for real numbers:

| Property | Theorem |
| :--- | :--- |
| The forward dot product in the transformed basis equals the dot product in the original basis | `train_had_fwd_dot` |
| The sum of squares that weight decay uses is the same in both bases | `train_had_wd_invariance` |
| The gradient of a transformed weight is the transform of the original gradient | `train_had_grad_transform` |
| Reversing the transform on the input gradient gives the original input gradient | `train_had_bwd_x` |
| Input gradients from several branches can be added first and reversed once | `train_had_bwd_x_add` |
| Reversing the transform on a transformed embedding gives the original embedding | `train_had_embd_roundtrip` |
| Padding a block with zeros up to a power of 2 keeps the dot product the same | `train_zpad_srot_vdot` |

Because of the second and third properties, the optimizer can update transformed weights from transformed gradients. It does not reverse the transform during training.

### Optimizer state

The trainer stores each AdamW moment as a signed integer with one scale for each block of 32.

- The stored integer is between -127 and 127 (`m7_opt_quant_signed_bounds`).
- Reading it back gives the same code as the general `m7` format (`m7_opt_signed_dequant_equiv`).
- The codes for epsilon, beta 1 and beta 2 are in rising order and below the code for 1 (`p16_shannon_train_floor_valid`).

The AdamW update divides by the root of the second moment. In `PTLF16` this is the reciprocal square root, which halves and negates an exponent.

### Integer kernels for training

[ptlf_train_amx_moe_ssm.v](../ptlf-spec/ptlf_train_amx_moe_ssm.v) proves that:

- the AMX instruction takes one unsigned input, and adding 128 then subtracting a correction gives the exact signed dot product (`amx_dpbusd_offset_exact`)
- padding with zeros does not change a dot product (`amx_zero_pad_invariance`)
- the dot product times a mantissa fits in 32 bits (`amx_dpbusd_mant_no_overflow`)

`ptlf_cuda_proofs.v` has theorems of the same kind for the CUDA kernels (`cuda_dp4a_mant_no_overflow`, `cuda_wmma_k32_no_overflow`).

### What the training proofs do not say

Among theorems with `bwd`, `grad` or `deriv` in the name, only the 3 in the table above concern gradients. No theorem states that the gradient of an activation is correct.

No theorem states that training lowers the loss. For measured losses, read the [PTLF16 benchmarks and limits](benchmarks.md).

For the full statement of scope, read [what the proofs cover](benchmarks.md#what-the-proofs-cover).
