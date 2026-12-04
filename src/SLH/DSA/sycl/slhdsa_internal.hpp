// Copyright (c) The OpenPQC project authors
// SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
//
// slhdsa_internal.hpp  --  SLH-DSA's internal algorithms on SYCL devices (FIPS 205, Section 9: Algorithms 18 to 20)
//
// keygen, sign and verify: each algorithm as the sequence of its stages, with the standard's lines beside
// every launch. Read these first, next to the CPU library's scheme/slhdsa_internal.hpp. Also the two stages
// that belong to no other section: R and the digest (message_digest) and the layout of the new keys
// (keygen_finish).
//
// Secrets: as in the stages (crypto_functions.hpp, wots.hpp, xmss.hpp, fors.hpp).
// Design:  ../README.md, "GPU backend (`sycl/`)".
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "SLH/DSA/sycl/fors.hpp"

namespace openpqc::slhdsa::gpu {
namespace {

// Sign (R_out != nullptr): R <- PRF_msg(SK.prf, opt_rand, M') (Algorithm 19, line 3) into SIG[0 : n] (line 4),
// with opt_rand <- addrnd, or PK.seed for the deterministic variant (line 2: addrnd == nullptr). Sign and
// Verify: digest <- H_msg(R, PK.seed, PK.root, M') (Algorithm 19, line 5; Algorithm 20, lines 5 and 8, R =
// SIG[0 : n]), md, idx_tree and idx_leaf (Algorithm 19, lines 6-10; Algorithm 20, lines 9-13), and the
// FORS indices base_2b(md, a, k) (Algorithm 16, line 2; Algorithm 17, line 1), into the workspace.
// One work-item per operation; signatures at sig + op * |SIG|.
template <class P>
void message_digest(sycl::queue& q, const Workspace& ws, const std::uint8_t* sig, std::uint8_t* R_out, Keys keys,
                    MessageForm form, const std::uint8_t* addrnd, std::size_t n) {
    using S = Sizes<P>;
    using Sp = Space<P>;
    const Workspace w = ws;
    for_each_item(q, n, [=](std::size_t op) OPQC_KERNEL_INLINE {
        const std::uint8_t* key = keys.at(op);
        const Mprime M = mprime(w.ctx, form, op);
        const std::uint8_t* R = buffer(sig) + op * S::sig;
        if (R_out) {
            const std::uint8_t* opt_rand = addrnd ? buffer(addrnd) + op * P::n : key + keys.pk_seed;   // 2
            prf_msg<P>(buffer(R_out) + op * S::sig, key + keys.sk_prf, opt_rand, M);                 // 3-4
        }
        std::uint64_t d[8];
        h_msg<P>(d, R, key + keys.pk_seed, key + keys.pk_root, M);                                    // 5
        std::uint8_t* digest = workspace(w.digest) + op * Sp::digest;
#pragma unroll
        for (unsigned k = 0; k < 8; k++) store64(digest + 8 * k, d[k]);
        // 6: md <- digest[0 : ceil(k a / 8)]; 7-8: the next ceil((h - h/d) / 8) and ceil(h / (8d)) bytes
        // 9: idx_tree <- toInt(tmp_idx_tree, ceil((h - h/d) / 8)) mod 2^(h - h/d)
        const std::uint64_t idx_tree = slhdsa_mod_pow2(slhdsa_to_int(digest + S::md, S::tree_bytes), S::tree_bits);
        // 10: idx_leaf <- toInt(tmp_idx_leaf, ceil(h / (8d))) mod 2^(h/d)
        const auto idx_leaf = static_cast<std::uint32_t>(
                slhdsa_mod_pow2(slhdsa_to_int(digest + S::md + S::tree_bytes, S::leaf_bytes), S::leaf_bits));
        *reinterpret_cast<std::uint64_t*>(digest + DIGEST_TREE) = idx_tree;
        *reinterpret_cast<std::uint32_t*>(digest + DIGEST_LEAF) = idx_leaf;
        // Algorithm 16, line 2: indices <- base_2b(md, a, k)
        slhdsa_base_2b(reinterpret_cast<std::uint32_t*>(digest + DIGEST_INDICES), digest, P::a, P::k);
    });
}

// SK <- SK.seed || SK.prf || PK.seed || PK.root and PK <- PK.seed || PK.root (Algorithm 18, line 4), with
// PK.root from root slot d (xmss_trees), one work-item per key
template <class P>
void keygen_finish(sycl::queue& q, const Workspace& ws, std::uint8_t* pk_base, std::uint8_t* sk_base,
                   const std::uint8_t* seeds, std::size_t n) {
    using S = Sizes<P>;
    using Sp = Space<P>;
    constexpr unsigned N = P::n;
    const Workspace w = ws;
    for_each_item(q, n, [=](std::size_t op) OPQC_KERNEL_INLINE {
        const std::uint8_t* seed = buffer(seeds) + op * S::seed;
        const Node<N> root = load_node<N>(workspace(w.roots) + op * Sp::roots + Sp::layer_root(P::d - 1));
        std::uint8_t* sk = buffer(sk_base) + op * S::sk;
        std::uint8_t* pk = buffer(pk_base) + op * S::pk;
        store_node<N>(sk + Layout<P>::sk_seed, load_node<N>(seed));
        store_node<N>(sk + Layout<P>::sk_prf, load_node<N>(seed + N));
        store_node<N>(sk + Layout<P>::sk_pk_seed, load_node<N>(seed + 2 * N));
        store_node<N>(sk + Layout<P>::sk_pk_root, root);
        store_node<N>(pk + Layout<P>::pk_seed, load_node<N>(seed + 2 * N));
        store_node<N>(pk + Layout<P>::pk_root, root);
    });
}

// Every operation is a short sequence of kernels (the stages of the other parts) on one in-order queue, with no host wait.
// It is built so that each of the optimisation experiments E1 to E6 (docs/GPU_ACCELERATION.md, Section 10.6) is
// a change of one stage or of the sequence in sign() / verify(). E5 is part of the library: Verify's teams
// (verify_ht) and one call of H per level (verify_fors). Where each of the others would go is said at Layers
// (E1), TREE_TEAM (E2), Hashes (E3), Keys (E4) and sign (E6), with the hypotheses from the GPU literature that
// it tests in parentheses (docs/catalog/SLH-DSA.md, Section 10.6).

// Called after every stage with the stage's name: the stage profiler (bench/gpu) waits there and takes the
// time
struct NoProbe {
    void operator()(const char*) const {}
};

// KeyGen (Algorithm 18) of n keys from the seeds SK.seed || SK.prf || PK.seed (3n bytes each): the top XMSS
// tree, layer d - 1, tree 0 (lines 1-3: xmss_node(SK.seed, 0, h', PK.seed, ADRS))
template <class P, class Probe = NoProbe>
void keygen(sycl::queue& q, const Workspace& ws, std::uint8_t* pk, std::uint8_t* sk, const std::uint8_t* seeds,
            std::size_t n, Probe probe = {}) {
    using Sp = Space<P>;
    const Keys keys = keygen_seeds<P>(seeds);
    if constexpr (P::family == HashFamily::sha2) {
        seed_states<P>(q, ws, keys, n);
        probe("PK.seed states");
    }
    const Layers ly{nullptr, P::d - 1, 1, ws.scratch, Sp::scratch_keygen, ws.nodes, Sp::nodes_keygen};
    wots_chains<P>(q, ws, keys, ly, n);
    probe("WOTS+ chains");
    wots_leaves<P>(q, ws, keys, ly, n);
    probe("WOTS+ public keys");
    xmss_trees<P>(q, ws, nullptr, keys, ly, n);
    probe("XMSS tree");
    keygen_finish<P>(q, ws, pk, sk, seeds, n);
    probe("keys");
}

// Sign (Algorithm 19, lines 1-19) of n messages in the given form, with the secret keys `keys` (one per
// signature, or one for all) and addrnd (n bytes per signature; nullptr: the deterministic variant). For
// experiment E6 (H10): sign() could end with Verify's message_digest (H_msg only), verify_fors and verify_ht
// on the new signatures.
template <class P, class Probe = NoProbe>
void sign(sycl::queue& q, const Workspace& ws, std::uint8_t* sig, Keys keys, MessageForm form,
          const std::uint8_t* addrnd, std::size_t n, Probe probe = {}) {
    using Sp = Space<P>;
    if constexpr (P::family == HashFamily::sha2) {
        seed_states<P>(q, ws, keys, keys.stride ? n : 1);
        probe("PK.seed states");
    }
    message_digest<P>(q, ws, sig, sig, keys, form, addrnd, n);           // lines 2-10
    probe("R + H_msg");
    fors_leaves<P>(q, ws, sig, keys, n);                                 // 11-15: fors_sign, Algorithm 16
    probe("FORS leaves");
    fors_trees<P>(q, ws, sig, keys, n);
    probe("FORS trees");
    fors_pk<P>(q, ws, keys, n);                                          // 16: fors_pkFromSig = T_k of the roots
    probe("FORS public key");
    // 17-18: ht_sign (Algorithm 12), layer-parallel: the trees of all d layers are built at once, since every
    // layer's tree address and leaf index follow from the digest (lines 6-10), and the root that layer j signs
    // is the root of the tree below, which xmss_node computes as well as xmss_pkFromSig does: the same values
    // as the layer-by-layer order of Algorithm 12, so the signatures are byte-identical
    const Layers ly{ws.digest, 0, P::d, ws.scratch, Sp::scratch, ws.nodes, Sp::nodes};
    wots_chains<P>(q, ws, keys, ly, n);
    probe("WOTS+ chains");
    wots_leaves<P>(q, ws, keys, ly, n);
    probe("WOTS+ public keys");
    xmss_trees<P>(q, ws, sig, keys, ly, n);
    probe("XMSS trees");
    wots_digits<P>(q, ws, n);
    probe("WOTS+ digits");
    wots_sign<P>(q, ws, sig, keys, n);
    probe("WOTS+ signatures");
}

// Verify (Algorithm 20, lines 4-18) of n signatures under `keys` (public keys), the results into status, with
// `team` work-items per signature in the hypertree (verify_ht: at most len, and at most group_most, the largest
// work-group to use). Experiment E5 (H8, H9) gave verify_ht its teams and verify_fors its one call of H per level.
template <class P, class Probe = NoProbe>
void verify(sycl::queue& q, const Workspace& ws, const std::uint8_t* sig, Keys keys, MessageForm form,
            std::int32_t* status, std::size_t n, unsigned team, unsigned group_most, Probe probe = {}) {
    if constexpr (P::family == HashFamily::sha2) {
        seed_states<P>(q, ws, keys, keys.stride ? n : 1);
        probe("PK.seed states");
    }
    message_digest<P>(q, ws, sig, nullptr, keys, form, nullptr, n);      // lines 5-16
    probe("H_msg");
    verify_fors<P>(q, ws, sig, keys, n);                                 // 17: fors_pkFromSig, lines 1-19
    probe("FORS roots");
    verify_ht<P>(q, ws, sig, keys, status, n, team, group_most);         // 17 (lines 21-24), 18
    probe("hypertree");
}

// The largest number of work-items that one launch has per operation (wots_chains or fors_leaves), and the
// local memory of the tree stages
template <class P>
constexpr std::size_t items_per_op() {
    return std::max(P::d * (std::size_t{1} << P::h_prime) * Sizes<P>::len, P::k * (std::size_t{1} << P::a));
}
template <class P>
constexpr std::size_t local_bytes() {
    return std::max(TreeShape<P::n, P::a>::local_bytes, TreeShape<P::n, P::h_prime>::local_bytes);
}

} // namespace
} // namespace openpqc::slhdsa::gpu
