/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. */
/* =====================================================================
 * ptlf_loader.h -- Declaration-only C ABI header for PTLF weight loader.
 *
 * All implementations are compiled directly from Rocq/MIR to ELF64
 * machine code (.o) by docs/ptlf-spec/emit_mc.sh (zero C bodies).
 * ===================================================================== */
#ifndef PTLF_LOADER_H
#define PTLF_LOADER_H

#include "ptlf_graph.h"
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif
extern ptlf_role_t ptlf_classify_tensor_role(const char * name, int n_dims);
extern void ptlf_pack_tensor_from_ptlf16_gamma_explicit(int B, int enable_corr, const uint16_t * data, const uint16_t * gamma, size_t n_rows, size_t n_cols, ptlf_quant_tensor_t * out);
extern void ptlf_pack_tensor_from_ptlf16_gamma(int B_user, int rank, const char * name, const uint16_t * data, const uint16_t * gamma, size_t n_rows, size_t n_cols, ptlf_quant_tensor_t * out);
extern void ptlf_pack_tensor_from_ptlf16(int B_user, int rank, const char * name, const uint16_t * data, size_t n_rows, size_t n_cols, ptlf_quant_tensor_t * out);
extern void ptlf_pack_tensor_from_ptlf16_left_rot(int B_user, int rank, const char * name, const uint16_t * data, size_t n_rows, size_t n_cols, ptlf_quant_tensor_t * out);
#ifdef __cplusplus
}
#endif

#endif /* PTLF_LOADER_H */
