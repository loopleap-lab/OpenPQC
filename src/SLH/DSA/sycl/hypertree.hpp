// Copyright (c) The OpenPQC project authors
// SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
//
// hypertree.hpp  --  the hypertree's verification on SYCL devices (FIPS 205, Section 7: Algorithm 13)
//
// verify_ht: PK_FORS from the k FORS roots (Algorithm 17, lines 21-24), then ht_verify layer by layer with
// wots_pkFromSig (Algorithm 8) and the path of xmss_pkFromSig (Algorithm 11), and the verdict, one work-item
// per signature. Signing builds the hypertree with the stages of wots.hpp and xmss.hpp: ht_sign (Algorithm
// 12) is part of sign in slhdsa_internal.hpp. The CPU library has scheme/hypertree.hpp.
//
// Secrets: none; verification handles public values only.
// Design:  ../README.md, "GPU backend (`sycl/`)".
#pragma once

#include <cstddef>
#include <cstdint>

#include "SLH/DSA/openpqc_slhdsa.h"
#include "SLH/DSA/sycl/xmss.hpp"

namespace openpqc::slhdsa::gpu {
namespace {

// Algorithm 17, lines 21-24 (PK_FORS from the k roots), then ht_verify (Algorithm 13) and the result, one
// work-item per signature: layer by layer, wots_pkFromSig (Algorithm 8) with the chain ends in ENDS, and
// the path of xmss_pkFromSig (Algorithm 11, lines 6-18); the message of layer j > 0 is the root of layer
// j - 1 (line 11), kept in root slot j
template <class P>
void verify_ht(sycl::queue& q, const Workspace& ws, const std::uint8_t* sig, Keys keys, std::int32_t* status,
               std::size_t n) {
    using S = Sizes<P>;
    using Hs = Hashes<P>;
    using Sp = Space<P>;
    constexpr unsigned N = P::n, len = S::len;
    const Workspace w = ws;
    for_each_item(q, n, [=](std::size_t op) OPQC_KERNEL_INLINE {
        const Position pos0 = position_of(workspace(w.digest) + op * Sp::digest);
        std::uint8_t* roots = workspace(w.roots) + op * Sp::roots;
        std::uint8_t* ends = workspace(w.ends) + op * Sp::ends;
        auto* msg = reinterpret_cast<std::uint32_t*>(workspace(w.digits) + op * Sp::digits);
        const std::uint8_t* SIG_HT = buffer(sig) + op * S::sig + Layout<P>::sig_ht;
        const Seed seed = seed_of(w, keys, op);
        {
            Adrs adrs;   // forspkADRS (Algorithm 17, lines 21-23)
            adrs.set_tree_address(pos0.tree);
            adrs.set_type_and_clear(FORS_ROOTS);
            adrs.set_key_pair_address(pos0.leaf);
            store_node<N>(roots, Hs::template T<P::k>(seed, adrs, roots + Sp::fors_root(0)));   // 24: PK_FORS
        }
        Node<N> node;
        for (unsigned j = 0; j < P::d; j++) {                            // Algorithm 13, lines 3-4 and 5-12
            const Position pos = layer_position<P>(pos0, j);             // 6-7
            const std::uint8_t* SIG_XMSS = SIG_HT + j * S::xmss_sig;     // 10: getXMSSSignature(j)
            Adrs adrs;
            adrs.set_layer_address(j);                                   // 8
            adrs.set_tree_address(pos.tree);                             // 2, 9
            // Algorithm 11, lines 1-5: wots_pkFromSig(sig, M, PK.seed, ADRS) with M = root slot j
            adrs.set_type_and_clear(WOTS_HASH);                          // 1
            adrs.set_key_pair_address(pos.leaf);                         // 2
            wots_digits_of<P>(msg, roots + j * N);                       // Algorithm 8, lines 1-7
            for (std::uint32_t i = 0; i < len; i++) {                    // 8
                adrs.set_chain_address(i);                               // 9
                Node<N> tmp = load_node<N>(SIG_XMSS + i * N);            // 10: chain(sig[i], msg[i], w - 1 - msg[i])
                for (std::uint32_t k = msg[i]; k < S::w - 1; k++) {      //    (public length)
                    adrs.set_hash_address(k);
                    tmp = Hs::F(seed, adrs, tmp);
                }
                store_node<N>(ends + i * N, tmp);
            }
            Adrs pk_adrs = adrs;                                         // 12: wotspkADRS
            pk_adrs.set_type_and_clear(WOTS_PK);                         // 13
            pk_adrs.set_key_pair_address(adrs.get_key_pair_address());   // 14
            node = Hs::template T<len>(seed, pk_adrs, ends);             // 15
            // Algorithm 11, lines 6-18: the root from the WOTS+ public key and AUTH
            const std::uint8_t* AUTH = SIG_XMSS + S::wots_sig;           // 4
            adrs.set_type_and_clear(TREE);                               // 6
            adrs.set_tree_index(pos.leaf);                               // 7
            for (unsigned k = 0; k < P::h_prime; k++) {                  // 8
                adrs.set_tree_height(k + 1);                             // 9
                const Node<N> a = load_node<N>(AUTH + k * N);
                const bool even = ((pos.leaf >> k) & 1) == 0;            // 10 (public)
                adrs.set_tree_index(even ? adrs.get_tree_index() / 2 : (adrs.get_tree_index() - 1) / 2);   // 11, 14
                node = even ? Hs::H(seed, adrs, node, a) : Hs::H(seed, adrs, a, node);   // 12, 15
            }
            store_node<N>(roots + (j + 1) * N, node);                    // the message of layer j + 1 (line 11)
        }
        // Algorithm 13, lines 13-17: node = PK.root (a comparison of whole words; all of it public)
        const Node<N> root = load_node<N>(keys.at(op) + keys.pk_root);
        std::uint64_t diff = 0;
#pragma unroll
        for (unsigned k = 0; k < N / 8; k++) diff |= node.v[k] ^ root.v[k];
        status[op] = diff == 0 ? 0 : OPENPQC_ERR_INVALID_SIGNATURE;
    });
}

} // namespace
} // namespace openpqc::slhdsa::gpu
