// Copyright (c) The OpenPQC project authors
// SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
//
// fors.hpp  --  FORS on SYCL devices (FIPS 205, Section 8: Algorithms 14 to 17) as stages
//
// The leaves of the k trees (fors_leaves), the trees with their authentication paths (fors_trees, on the
// tree stage of xmss.hpp), PK_FORS (fors_pk), and for Verify the roots from a signature (verify_fors). The
// CPU library has scheme/fors.hpp.
//
// Secrets: the FORS secret values and the nodes that the signature does not reveal.
// Design:  ../README.md, "GPU backend (`sycl/`)".
#pragma once

#include <cstddef>
#include <cstdint>

#include "SLH/DSA/sycl/hypertree.hpp"

namespace openpqc::slhdsa::gpu {
namespace {

// fors_node(SK.seed, i 2^a + j, 0, PK.seed, ADRS) for every leaf j of every tree i (Algorithm 15, lines
// 1-5, with fors_skGen, Algorithm 14), one work-item per leaf, into SCRATCH: leaf j of tree i of operation
// op at scratch + op * Space::scratch + (i 2^a + j) n. ADRS is that of Algorithm 19, lines 11-13 (tree
// address idx_tree, type FORS_TREE, key pair address idx_leaf). The secret value of the leaf that tree i
// signs, j = indices[i], is SIG_FORS.getSK(i) (Algorithm 16, line 4).
template <class P>
void fors_leaves(sycl::queue& q, const Workspace& ws, std::uint8_t* sig, Keys keys, std::size_t n) {
    using Hs = Hashes<P>;
    using Sp = Space<P>;
    constexpr unsigned N = P::n;
    constexpr std::size_t t = std::size_t{1} << P::a, per_op = P::k * t;
    const Workspace w = ws;
    for_each_item(q, n * per_op, [=](std::size_t item) OPQC_KERNEL_INLINE {
        const std::size_t op = item / per_op;
        const auto node = static_cast<std::uint32_t>(item % per_op);   // i 2^a + j: the leaf's index (Section 4.2)
        const unsigned i = node >> P::a;
        const std::uint32_t j = node & static_cast<std::uint32_t>(t - 1);
        const std::uint8_t* digest = workspace(w.digest) + op * Sp::digest;
        const Position pos = position_of(digest);
        const std::uint8_t* key = keys.at(op);
        const Seed seed = seed_of(w, keys, op);
        Adrs adrs;
        adrs.set_tree_address(pos.tree);                                 // Algorithm 19, line 11
        adrs.set_type_and_clear(FORS_TREE);                              // 12
        adrs.set_key_pair_address(pos.leaf);                             // 13
        // Algorithm 14: skADRS <- ADRS (1), setTypeAndClear(FORS_PRF) (2), setKeyPairAddress (3),
        // setTreeIndex(idx) (4); PRF(PK.seed, SK.seed, skADRS) (5)
        Adrs sk_adrs = adrs;
        sk_adrs.set_type_and_clear(FORS_PRF);
        sk_adrs.set_key_pair_address(adrs.get_key_pair_address());
        sk_adrs.set_tree_index(node);
        const Node<N> sk = Hs::F(seed, sk_adrs, load_node<N>(key + keys.sk_seed));   // Algorithm 15, line 2
        const std::uint32_t index = reinterpret_cast<const std::uint32_t*>(digest + DIGEST_INDICES)[i];
        if (j == index)   // Algorithm 16, line 4: SIG_FORS.getSK(i) (public: the digest says which leaf)
            store_node<N>(buffer(sig) + op * Sizes<P>::sig + Layout<P>::sig_fors + i * (P::a + 1) * N, sk);
        adrs.set_tree_height(0);                                         // 3
        adrs.set_tree_index(node);                                       // 4
        store_node<N>(workspace(w.scratch) + op * Sp::scratch + std::size_t{node} * N, Hs::F(seed, adrs, sk));   // 5
    });
}

// The k FORS trees of every signature, one team each (Algorithm 15 for the nodes; Algorithm 16, lines 5-9,
// for the authentication paths into SIG_FORS; the roots, Algorithm 17, line 19, into the root slots)
template <class P>
void fors_trees(sycl::queue& q, const Workspace& ws, std::uint8_t* sig, Keys keys, std::size_t n) {
    using Sp = Space<P>;
    constexpr unsigned N = P::n;
    const Workspace w = ws;
    tree_stage<P, P::a>(q, n * P::k, [=](std::size_t tree) OPQC_KERNEL_INLINE {
        const std::size_t op = tree / P::k;
        const auto i = static_cast<unsigned>(tree % P::k);
        const std::uint8_t* digest = workspace(w.digest) + op * Sp::digest;
        const Position pos = position_of(digest);
        TreeJob tj;
        tj.seed = seed_of(w, keys, op);
        tj.leaves = workspace(w.scratch) + op * Sp::scratch + i * (std::size_t{1} << P::a) * N;
        tj.adrs.set_tree_address(pos.tree);
        tj.adrs.set_type_and_clear(FORS_TREE);
        tj.adrs.set_key_pair_address(pos.leaf);
        tj.first = i << P::a;
        tj.idx = reinterpret_cast<const std::uint32_t*>(digest + DIGEST_INDICES)[i];
        tj.auth = buffer(sig) + op * Sizes<P>::sig + Layout<P>::sig_fors + (i * (P::a + 1) + 1) * N;   // getAUTH(i)
        tj.root = workspace(w.roots) + op * Sp::roots + Sp::fors_root(i);
        return tj;
    });
}

// PK_FORS <- T_k(PK.seed, forspkADRS, root) (Algorithm 17, lines 21-24) into root slot 0, one work-item per
// signature
template <class P>
void fors_pk(sycl::queue& q, const Workspace& ws, Keys keys, std::size_t n) {
    using Hs = Hashes<P>;
    using Sp = Space<P>;
    const Workspace w = ws;
    for_each_item(q, n, [=](std::size_t op) OPQC_KERNEL_INLINE {
        const Position pos = position_of(workspace(w.digest) + op * Sp::digest);
        std::uint8_t* roots = workspace(w.roots) + op * Sp::roots;
        Adrs adrs;   // ADRS of Algorithm 19, lines 11-13, copied (21), FORS_ROOTS (22), key pair address (23)
        adrs.set_tree_address(pos.tree);
        adrs.set_type_and_clear(FORS_ROOTS);
        adrs.set_key_pair_address(pos.leaf);
        store_node<P::n>(roots, Hs::template T<P::k>(seed_of(w, keys, op), adrs, roots + Sp::fors_root(0)));   // 24
    });
}

// node[0] of Algorithm 17, lines 3-19, for every FORS tree i of every signature: the leaf F(PK.seed, ADRS,
// SIG_FORS.getSK(i)) and the path to the root with SIG_FORS.getAUTH(i), one work-item per tree, into the
// FORS root slots. One call of H per level: the order of node[0] and auth[j] is chosen before the call (lines
// 12 and 15), where a call for each order makes the work-items of a warp, about half of them on each side, run
// one after the other. (Verify became up to 16 % faster with it where H is SHA-512, 1 to 5 % for SHAKE, and no
// faster where H is SHA-256, on an RTX 2080 SUPER.)
template <class P>
void verify_fors(sycl::queue& q, const Workspace& ws, const std::uint8_t* sig, Keys keys, std::size_t n) {
    using Hs = Hashes<P>;
    using Sp = Space<P>;
    constexpr unsigned N = P::n;
    const Workspace w = ws;
    for_each_item(q, n * P::k, [=](std::size_t item) OPQC_KERNEL_INLINE {
        const auto i = static_cast<unsigned>(item % P::k);
        const std::size_t op = item / P::k;
        const std::uint8_t* digest = workspace(w.digest) + op * Sp::digest;
        const Position pos = position_of(digest);
        const std::uint32_t index = reinterpret_cast<const std::uint32_t*>(digest + DIGEST_INDICES)[i];
        const std::uint8_t* sk = buffer(sig) + op * Sizes<P>::sig + Layout<P>::sig_fors + i * (P::a + 1) * N;   // 3
        const std::uint8_t* auth = sk + N;                               // 7: SIG_FORS.getAUTH(i)
        const Seed seed = seed_of(w, keys, op);
        Adrs adrs;                                                       // Algorithm 20, lines 14-16
        adrs.set_tree_address(pos.tree);
        adrs.set_type_and_clear(FORS_TREE);
        adrs.set_key_pair_address(pos.leaf);
        adrs.set_tree_height(0);                                         // 4
        adrs.set_tree_index((i << P::a) + index);                        // 5
        Node<N> node = Hs::F(seed, adrs, load_node<N>(sk));              // 6
        for (unsigned j = 0; j < P::a; j++) {                            // 8
            adrs.set_tree_height(j + 1);                                 // 9
            const Node<N> a = load_node<N>(auth + j * N);
            const bool even = ((index >> j) & 1) == 0;                   // 10 (public)
            adrs.set_tree_index(even ? adrs.get_tree_index() / 2 : (adrs.get_tree_index() - 1) / 2);   // 11, 14
            Node<N> left, right;   // 12: node[0] || auth[j]; 15: auth[j] || node[0] (one call of H for both)
#pragma unroll
            for (unsigned x = 0; x < N / 8; x++) {
                left.v[x] = even ? node.v[x] : a.v[x];
                right.v[x] = even ? a.v[x] : node.v[x];
            }
            node = Hs::H(seed, adrs, left, right);
        }
        store_node<N>(workspace(w.roots) + op * Sp::roots + Sp::fors_root(i), node);   // 19
    });
}

} // namespace
} // namespace openpqc::slhdsa::gpu
