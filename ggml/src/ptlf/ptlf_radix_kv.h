// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF.
// Radix prefix KV cache over rotated m7 KV entries (aligned to ptlf_radix_kv.v).
#pragma once

#include "ptlf_lemmas.h"

#include <stdlib.h>

typedef struct ptlf_radix_node {
    int32_t                  tok;
    int                      has_val;
    ptlf_kv_entry_1blk_t     val;
    struct ptlf_radix_node * children;
    size_t                   n_children;
    size_t                   cap_children;
} ptlf_radix_node_t;

static inline ptlf_radix_node_t * ptlf_radix_new(void) {
    ptlf_radix_node_t * root = (ptlf_radix_node_t *) calloc(1, sizeof(ptlf_radix_node_t));
    return root;
}

static inline void ptlf_radix_free(ptlf_radix_node_t * node) {
    if (!node) return;
    for (size_t i = 0; i < node->n_children; ++i) {
        ptlf_radix_free(&node->children[i]);
    }
    free(node->children);
    node->children = NULL;
    node->n_children = 0;
    node->cap_children = 0;
}

static inline ptlf_radix_node_t * ptlf_radix_find_child(ptlf_radix_node_t * node, int32_t tok) {
    for (size_t i = 0; i < node->n_children; ++i) {
        if (node->children[i].tok == tok) return &node->children[i];
    }
    return NULL;
}

static inline ptlf_radix_node_t * ptlf_radix_get_or_add_child(ptlf_radix_node_t * node, int32_t tok) {
    ptlf_radix_node_t * found = ptlf_radix_find_child(node, tok);
    if (found) return found;
    if (node->n_children == node->cap_children) {
        size_t new_cap = node->cap_children ? node->cap_children * 2 : 4;
        ptlf_radix_node_t * grown = (ptlf_radix_node_t *) realloc(
            node->children, new_cap * sizeof(ptlf_radix_node_t));
        if (!grown) return NULL;
        node->children = grown;
        node->cap_children = new_cap;
    }
    ptlf_radix_node_t * c = &node->children[node->n_children++];
    c->tok = tok;
    c->has_val = 0;
    c->children = NULL;
    c->n_children = 0;
    c->cap_children = 0;
    return c;
}

static inline void ptlf_radix_insert(
        ptlf_radix_node_t * root, const int32_t * toks,
        const ptlf_kv_entry_1blk_t * kvs, size_t len) {
    ptlf_radix_node_t * cur = root;
    for (size_t i = 0; i < len && cur != NULL; ++i) {
        cur = ptlf_radix_get_or_add_child(cur, toks[i]);
        if (cur) {
            cur->has_val = 1;
            cur->val = kvs[i];
        }
    }
}

static inline size_t ptlf_radix_lookup_prefix(
        ptlf_radix_node_t * root, const int32_t * toks, size_t len,
        ptlf_kv_entry_1blk_t * out_kvs) {
    ptlf_radix_node_t * cur = root;
    size_t matched = 0;
    for (size_t i = 0; i < len && cur != NULL; ++i) {
        cur = ptlf_radix_find_child(cur, toks[i]);
        if (!cur || !cur->has_val) break;
        if (out_kvs) out_kvs[matched] = cur->val;
        matched++;
    }
    return matched;
}
