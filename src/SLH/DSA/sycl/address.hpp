// Copyright (c) The OpenPQC project authors
// SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
//
// address.hpp  --  SLH-DSA on SYCL devices: ADRS, n-byte values, keys, and positions in the hypertree
//
// FIPS 205, Section 4.2 and Table 1: the address in a kernel (Adrs, with the member functions of the
// standard, on the integers of math/slhdsa_address.h), the n-byte values and the keys as the stages load and
// store them, and idx_tree and idx_leaf of every layer (Algorithm 12, lines 6-10). The CPU library has
// scheme/address.hpp.
//
// Secrets: the key material that Keys points to; the addresses and the positions are public.
// Design:  ../README.md, "GPU backend (`sycl/`)".
#pragma once

#include <cstddef>
#include <cstdint>

#include "SLH/DSA/math/slhdsa_address.h"
#include "SLH/DSA/sycl/workspace.hpp"

namespace openpqc::slhdsa::gpu {
namespace {

// The types of address (Section 4.2, footnote 5)
constexpr std::uint32_t WOTS_HASH = SLHDSA_WOTS_HASH, WOTS_PK = SLHDSA_WOTS_PK, TREE = SLHDSA_TREE,
                        FORS_TREE = SLHDSA_FORS_TREE, FORS_ROOTS = SLHDSA_FORS_ROOTS, WOTS_PRF = SLHDSA_WOTS_PRF,
                        FORS_PRF = SLHDSA_FORS_PRF;

// ADRS in a kernel: the integers of math/slhdsa_address.h with the member functions of Table 1, and the
// words the hash functions absorb (lanes for SHAKE, words of ADRS^c for SHA-2), computed where they are
// absorbed
struct Adrs {
    slhdsa_adrs_words w;
    OPQC_KERNEL_INLINE Adrs() { slhdsa_adrsw_clear(&w); }   // toByte(0, 32)
    OPQC_KERNEL_INLINE void set_layer_address(std::uint32_t l) { slhdsa_adrsw_set_layer_address(&w, l); }
    OPQC_KERNEL_INLINE void set_tree_address(std::uint64_t t) { slhdsa_adrsw_set_tree_address(&w, t); }
    OPQC_KERNEL_INLINE void set_type_and_clear(std::uint32_t Y) { slhdsa_adrsw_set_type_and_clear(&w, Y); }
    OPQC_KERNEL_INLINE void set_key_pair_address(std::uint32_t i) { slhdsa_adrsw_set_key_pair_address(&w, i); }
    OPQC_KERNEL_INLINE void set_chain_address(std::uint32_t i) { slhdsa_adrsw_set_chain_address(&w, i); }
    OPQC_KERNEL_INLINE void set_tree_height(std::uint32_t i) { slhdsa_adrsw_set_tree_height(&w, i); }
    OPQC_KERNEL_INLINE void set_hash_address(std::uint32_t i) { slhdsa_adrsw_set_hash_address(&w, i); }
    OPQC_KERNEL_INLINE void set_tree_index(std::uint32_t i) { slhdsa_adrsw_set_tree_index(&w, i); }
    OPQC_KERNEL_INLINE std::uint32_t get_key_pair_address() const { return slhdsa_adrsw_get_key_pair_address(&w); }
    OPQC_KERNEL_INLINE std::uint32_t get_tree_index() const { return slhdsa_adrsw_get_tree_index(&w); }
    OPQC_KERNEL_INLINE std::uint64_t lane(std::size_t k) const {
        return slhdsa_adrsw_lane(&w, static_cast<unsigned>(k));
    }
    template <class Word>
    OPQC_KERNEL_INLINE Word c_word(std::size_t k) const {
        if constexpr (sizeof(Word) == 4) return slhdsa_adrsw_c_word32(&w, static_cast<unsigned>(k));
        else return slhdsa_adrsw_c_word64(&w, static_cast<unsigned>(k));
    }
};

// An n-byte value (a secret value, chain value, node or root) as n/8 little-endian lanes, its byte order in
// memory; loads and stores of 8 bytes (every value lies at a multiple of 8 bytes)
template <unsigned N>
struct Node {
    std::uint64_t v[N / 8];
};
template <unsigned N>
OPQC_KERNEL_INLINE inline Node<N> load_node(const std::uint8_t* p) {
    Node<N> x;
#pragma unroll
    for (unsigned k = 0; k < N / 8; k++) x.v[k] = load64(p + 8 * k);
    return x;
}
template <unsigned N>
OPQC_KERNEL_INLINE inline void store_node(std::uint8_t* p, const Node<N>& x) {
#pragma unroll
    for (unsigned k = 0; k < N / 8; k++) store64(p + 8 * k, x.v[k]);
}
template <unsigned N>
OPQC_KERNEL_INLINE inline Node<N> load_local(const std::uint64_t* p) {
    Node<N> x;
#pragma unroll
    for (unsigned k = 0; k < N / 8; k++) x.v[k] = p[k];
    return x;
}
template <unsigned N>
OPQC_KERNEL_INLINE inline void store_local(std::uint64_t* p, const Node<N>& x) {
#pragma unroll
    for (unsigned k = 0; k < N / 8; k++) p[k] = x.v[k];
}

// Where the stages find the keys of their operations: the key of operation op is at base + op * stride
// (stride 0: one key for all operations, the _one_key functions), with its parts at the given offsets
// (Figures 15 and 16). Secret keys for Sign, public keys for Verify, the seeds SK.seed || SK.prf || PK.seed
// for KeyGen. For experiment E4 (H5): one_key passes Keys with stride 0; the top layer (layer d - 1) is the same
// tree for every signature under one key, so a variant would run it for one operation and copy its
// authentication path.
struct Keys {
    const std::uint8_t* base;
    std::size_t stride;
    std::size_t sk_seed, sk_prf, pk_seed, pk_root;
    OPQC_KERNEL_INLINE const std::uint8_t* at(std::size_t op) const { return base + op * stride; }
    OPQC_KERNEL_INLINE std::size_t index(std::size_t op) const { return stride ? op : 0; }   // its PK.seed states
};
template <class P>
Keys secret_keys(const std::uint8_t* sk, bool one_key) {
    using L = Layout<P>;
    return {sk, one_key ? 0 : Sizes<P>::sk, L::sk_seed, L::sk_prf, L::sk_pk_seed, L::sk_pk_root};
}
template <class P>
Keys public_keys(const std::uint8_t* pk, bool one_key) {
    using L = Layout<P>;
    return {pk, one_key ? 0 : Sizes<P>::pk, 0, 0, L::pk_seed, L::pk_root};
}
template <class P>
Keys keygen_seeds(const std::uint8_t* seeds) {   // SK.seed || SK.prf || PK.seed (no PK.root yet)
    return {seeds, Sizes<P>::seed, 0, P::n, 2 * P::n, 0};
}

// PK.seed of an operation, and for the SHA2 sets its states (seed_states)
struct Seed {
    const std::uint8_t* pk_seed;   // n bytes, 8-aligned
    const std::uint8_t* states;    // SEED_STATE_BYTES in the workspace
};
OPQC_KERNEL_INLINE inline Seed seed_of(const Workspace& w, const Keys& keys, std::size_t op) {
    return {keys.at(op) + keys.pk_seed, w.seeds + keys.index(op) * SEED_STATE_BYTES};
}

struct Position {
    std::uint64_t tree;   // idx_tree
    std::uint32_t leaf;   // idx_leaf
};
// idx_tree and idx_leaf of the digest of operation op (message_digest)
OPQC_KERNEL_INLINE inline Position position_of(const std::uint8_t* digest) {
    return {*reinterpret_cast<const std::uint64_t*>(digest + DIGEST_TREE),
            *reinterpret_cast<const std::uint32_t*>(digest + DIGEST_LEAF)};
}
// The tree and leaf of layer j of the hypertree (Algorithm 12, lines 6-10; Algorithm 13, lines 5-9): those
// of the digest for layer 0, then h' bits of idx_tree at a time
template <class P>
OPQC_KERNEL_INLINE inline Position layer_position(Position p, unsigned j) {
    for (unsigned l = 1; l <= j; l++) {                                               // 6
        p.leaf = static_cast<std::uint32_t>(slhdsa_mod_pow2(p.tree, P::h_prime));     // 7: h' least significant bits
        p.tree = p.tree >> P::h_prime;                                                // 8
    }
    return p;
}

} // namespace
} // namespace openpqc::slhdsa::gpu
