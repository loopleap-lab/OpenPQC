// Copyright (c) The OpenPQC project authors
// SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
//
// wots.hpp  --  WOTS+ on SYCL devices (FIPS 205, Section 5: Algorithms 5 to 8) as stages
//
// The chains of the WOTS+ public keys of every leaf (wots_chains), the leaves T_len of them (wots_leaves),
// the base-w digits of what each layer signs (wots_digits) and the signatures of the d signing leaves
// (wots_sign), for the layers of the hypertree in one launch each (Layers). The CPU library has
// scheme/wots.hpp.
//
// Secrets: the chain values below the signed digits; the digits and the chain ends are public.
// Design:  ../README.md, "GPU backend (`sycl/`)".
#pragma once

#include <cstddef>
#include <cstdint>

#include "SLH/DSA/sycl/crypto_functions.hpp"

namespace openpqc::slhdsa::gpu {
namespace {

// The XMSS trees of layers first .. first + layers - 1 of every operation: their tree addresses come from
// the digest (Algorithm 12, lines 6-10), or are 0 (KeyGen: digest == nullptr, layer d - 1 only). For
// experiment E1 (H2, H2b, H3): the stages take a range of layers (first, layers): the layer-sequential order
// of Algorithm 12 would be the loop over j of wots_digits, wots_chains, wots_leaves and xmss_trees for one
// layer each, with wots_chains capturing the signed chain value (its digit is known then) instead of
// wots_sign; one work-item per leaf (T_len streamed) would replace wots_chains + wots_leaves.
struct Layers {
    const std::uint8_t* digest;   // the digest section, or nullptr
    unsigned first, count;
    std::uint8_t* chains;         // the chain ends: of leaf L of layer first + l at chains + op * chains_stride +
    std::size_t chains_stride;    //   ((l 2^h' + L) len + i) n
    std::uint8_t* nodes;          // the leaves: at nodes + op * nodes_stride + (l 2^h' + L) n
    std::size_t nodes_stride;
};
template <class P>
OPQC_KERNEL_INLINE inline Position tree_of(const Layers& ly, std::size_t op, unsigned layer) {
    if (!ly.digest) return {0, 0};
    return layer_position<P>(position_of(ly.digest + op * Space<P>::digest), layer);
}

// The WOTS+ public-key chains of every leaf (Algorithm 9, lines 1-4: xmss_node(SK.seed, L, 0, ...) is
// wots_pkGen with key pair address L) of the trees of `ly`, one work-item per chain i: sk <- PRF (Algorithm
// 6, lines 1-6) and chain(sk, 0, w - 1) (line 8; Algorithm 5), the chain end into ly.chains
template <class P>
void wots_chains(sycl::queue& q, const Workspace& ws, Keys keys, Layers ly, std::size_t n) {
    using S = Sizes<P>;
    using Hs = Hashes<P>;
    constexpr unsigned N = P::n, len = S::len;
    constexpr std::size_t leaves = std::size_t{1} << P::h_prime;
    const Workspace w = ws;
    for_each_item(q, n * ly.count * leaves * len, [=](std::size_t item) OPQC_KERNEL_INLINE {
        const auto i = static_cast<std::uint32_t>(item % len);   // the chain
        const std::size_t rest = item / len;
        const auto leaf = static_cast<std::uint32_t>(rest % leaves);
        const auto l = static_cast<unsigned>((rest / leaves) % ly.count);
        const std::size_t op = rest / leaves / ly.count;
        const unsigned layer = ly.first + l;
        const Position pos = tree_of<P>(ly, op, layer);
        const Seed seed = seed_of(w, keys, op);
        Adrs adrs;
        adrs.set_layer_address(layer);
        adrs.set_tree_address(pos.tree);
        adrs.set_type_and_clear(WOTS_HASH);                              // Algorithm 9, line 2
        adrs.set_key_pair_address(leaf);                                 // 3
        Adrs sk_adrs = adrs;                                             // Algorithm 6, line 1
        sk_adrs.set_type_and_clear(WOTS_PRF);                            // 2
        sk_adrs.set_key_pair_address(adrs.get_key_pair_address());       // 3
        sk_adrs.set_chain_address(i);                                    // 5
        Node<N> tmp = Hs::F(seed, sk_adrs, load_node<N>(keys.at(op) + keys.sk_seed));   // 6: sk <- PRF(...)
        adrs.set_chain_address(i);                                       // 7
        for (std::uint32_t j = 0; j < S::w - 1; j++) {                   // 8: chain(sk, 0, w - 1): Algorithm 5, line 2
            adrs.set_hash_address(j);                                    // 3
            tmp = Hs::F(seed, adrs, tmp);                                // 4
        }
        store_node<N>(workspace(ly.chains) + op * ly.chains_stride + ((std::size_t{l} * leaves + leaf) * len + i) * N,
                      tmp);
    });
}

// The leaves: pk <- T_len(PK.seed, wotspkADRS, tmp) of every WOTS+ key of `ly` (Algorithm 6, lines 10-13),
// one work-item per leaf, into ly.nodes
template <class P>
void wots_leaves(sycl::queue& q, const Workspace& ws, Keys keys, Layers ly, std::size_t n) {
    using S = Sizes<P>;
    using Hs = Hashes<P>;
    constexpr unsigned N = P::n, len = S::len;
    constexpr std::size_t leaves = std::size_t{1} << P::h_prime;
    const Workspace w = ws;
    for_each_item(q, n * ly.count * leaves, [=](std::size_t item) OPQC_KERNEL_INLINE {
        const auto leaf = static_cast<std::uint32_t>(item % leaves);
        const auto l = static_cast<unsigned>((item / leaves) % ly.count);
        const std::size_t op = item / leaves / ly.count;
        const unsigned layer = ly.first + l;
        const Position pos = tree_of<P>(ly, op, layer);
        Adrs adrs;   // wotspkADRS: the leaf's ADRS (layer, tree) copied (10), WOTS_PK (11), key pair address (12)
        adrs.set_layer_address(layer);
        adrs.set_tree_address(pos.tree);
        adrs.set_type_and_clear(WOTS_PK);
        adrs.set_key_pair_address(leaf);
        const std::size_t k = std::size_t{l} * leaves + leaf;
        store_node<N>(workspace(ly.nodes) + op * ly.nodes_stride + k * N,
                      Hs::template T<len>(seed_of(w, keys, op), adrs,
                                          workspace(ly.chains) + op * ly.chains_stride + k * len * N));   // 13
    });
}

// The base-w digits of the message each layer signs (Algorithm 7, lines 1-7): PK_FORS (root slot 0) for
// layer 0, the root of layer j - 1 (root slot j) for layer j (Algorithm 12, lines 3 and 11), one work-item
// per layer, into DIGITS (len words per layer)
template <class P>
OPQC_KERNEL_INLINE inline void wots_digits_of(std::uint32_t* msg, const std::uint8_t* M) {
    using S = Sizes<P>;
    std::uint32_t csum = 0;                                              // 1
    slhdsa_base_2b(msg, M, P::lg_w, S::len1);                            // 2: msg <- base_2b(M, lg_w, len1)
    for (unsigned i = 0; i < S::len1; i++) csum = csum + S::w - 1 - msg[i];   // 3-4: compute checksum
    csum = csum << ((8 - ((S::len2 * P::lg_w) % 8)) % 8);                // 5-6: for lg_w = 4, left shift by 4
    // 7: msg <- msg || base_2b(toByte(csum, ceil((len2 lg_w) / 8)), lg_w, len2)
    constexpr unsigned csum_bytes = (S::len2 * P::lg_w + 7) / 8;
    std::uint8_t csum_string[csum_bytes];
    slhdsa_to_byte(csum_string, csum, csum_bytes);
    slhdsa_base_2b(msg + S::len1, csum_string, P::lg_w, S::len2);
}
template <class P>
void wots_digits(sycl::queue& q, const Workspace& ws, std::size_t n) {
    using Sp = Space<P>;
    const Workspace w = ws;
    for_each_item(q, n * P::d, [=](std::size_t item) OPQC_KERNEL_INLINE {
        const auto j = static_cast<unsigned>(item % P::d);
        const std::size_t op = item / P::d;
        wots_digits_of<P>(reinterpret_cast<std::uint32_t*>(workspace(w.digits) + op * Sp::digits) + j * Sizes<P>::len,
                          workspace(w.roots) + op * Sp::roots + j * P::n);
    });
}

// The WOTS+ signatures of the d signing leaves (Algorithm 7, lines 8-15, in xmss_sign: Algorithm 10, lines
// 5-7), one work-item per chain: chain(sk, 0, msg[i]) of the digits of wots_digits, the chain computed again
// up to the digit, into the XMSS signature of each layer
template <class P>
void wots_sign(sycl::queue& q, const Workspace& ws, std::uint8_t* sig, Keys keys, std::size_t n) {
    using S = Sizes<P>;
    using Hs = Hashes<P>;
    using Sp = Space<P>;
    constexpr unsigned N = P::n, len = S::len;
    const Workspace w = ws;
    for_each_item(q, n * P::d * len, [=](std::size_t item) OPQC_KERNEL_INLINE {
        const auto i = static_cast<std::uint32_t>(item % len);
        const auto j = static_cast<unsigned>((item / len) % P::d);
        const std::size_t op = item / len / P::d;
        const Position pos = layer_position<P>(position_of(workspace(w.digest) + op * Sp::digest), j);
        const std::uint32_t digit =
                reinterpret_cast<const std::uint32_t*>(workspace(w.digits) + op * Sp::digits)[j * len + i];
        const Seed seed = seed_of(w, keys, op);
        Adrs adrs;
        adrs.set_layer_address(j);                                       // Algorithm 12, lines 2, 9-10
        adrs.set_tree_address(pos.tree);
        adrs.set_type_and_clear(WOTS_HASH);                              // Algorithm 10, line 5
        adrs.set_key_pair_address(pos.leaf);                             // 6
        Adrs sk_adrs = adrs;                                             // Algorithm 7, line 8
        sk_adrs.set_type_and_clear(WOTS_PRF);                            // 9
        sk_adrs.set_key_pair_address(adrs.get_key_pair_address());       // 10
        sk_adrs.set_chain_address(i);                                    // 12
        Node<N> tmp = Hs::F(seed, sk_adrs, load_node<N>(keys.at(op) + keys.sk_seed));   // 13
        adrs.set_chain_address(i);                                       // 14
        for (std::uint32_t k = 0; k < digit; k++) {                      // 15: chain(sk, 0, msg[i]) (public length)
            adrs.set_hash_address(k);
            tmp = Hs::F(seed, adrs, tmp);
        }
        store_node<N>(buffer(sig) + op * S::sig + Layout<P>::sig_ht + j * S::xmss_sig + i * N, tmp);
    });
}

} // namespace
} // namespace openpqc::slhdsa::gpu
