// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF.
#pragma once

struct ggml_cgraph;
struct llama_model;
struct llm_graph_params;

ggml_cgraph * ptlf_try_build_graph(const llama_model & model, const llm_graph_params & params);
void * ptlf_get_or_init_packed_model(const llama_model & model);
