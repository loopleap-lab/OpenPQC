// Copyright (c) The OpenPQC project authors
// SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
//
// hypertree.hpp  --  the hypertree's verification on SYCL devices (FIPS 205, Section 7: Algorithm 13)
//
// verify_ht: PK_FORS from the k FORS roots (Algorithm 17, lines 21-24), then ht_verify layer by layer with
// wots_pkFromSig (Algorithm 8) and the path of xmss_pkFromSig (Algorithm 11), and the verdict, a team of
// work-items per signature that share out the WOTS+ chains of a layer (team_for, chain_order). Signing builds
// the hypertree with the stages of wots.hpp and xmss.hpp: ht_sign (Algorithm 12) is part of sign in
// slhdsa_internal.hpp. The CPU library has scheme/hypertree.hpp.
//
// Secrets: none; verification handles public values only.
// Design:  ../README.md, "GPU backend (`sycl/`)".
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "SLH/DSA/openpqc_slhdsa.h"
#include "SLH/DSA/sycl/xmss.hpp"

namespace openpqc::slhdsa::gpu {
namespace {

// The teams of verify_ht. One work-item per signature runs the 2,000 to 9,000 hash calls of a signature one after
// the other, however idle the device is, and waits in every chain for the longest of its warp; a team shares out
// the chains of a layer. Measured on an RTX 2080 SUPER and an H100 (bench/README.md): 4 to 25 times as fast as one
// work-item per signature, at every launch size.
constexpr unsigned MAX_TEAM = 128;   // the largest team (opqc_sycl_slhdsa_testing_set_verify_team); at most len taken

// The teams in a work-group of verify_ht: at most 32, in work-groups of at most `most` work-items (the
// context's verify_group: VERIFY_GROUP or what the device allows, whichever is less; a team has at most `most`
// work-items). The first work-items of the teams are the first of the work-group, so that the steps that one
// work-item of a team does alone keep one warp of an NVIDIA GPU busy, with up to 32 teams in it, and not a warp
// of every team. More teams or larger work-groups cost time there: the work-group waits for its slowest team at
// every barrier, and a work-group runs on one streaming multiprocessor, so that large ones leave others idle in
// a small launch (teams of one in work-groups of 256: a launch of 512 signatures took 20.8 ms, not 13.5 ms, on an
// RTX 2080 SUPER). VERIFY_GROUP 256: with up to 255 registers a thread, a larger work-group may not fit a
// multiprocessor.
constexpr unsigned VERIFY_GROUP = 256;
constexpr unsigned teams_per_group(unsigned team, unsigned most) { return most / team < 32 ? most / team : 32; }
static_assert(teams_per_group(128, 256) == 2 && teams_per_group(1, 256) == 32 && teams_per_group(35, 256) == 7 &&
              teams_per_group(35, 37) == 1 && teams_per_group(3, 37) == 12 && teams_per_group(1, 1) == 1);

// The work-items per signature in a launch of `count` signatures, where `items` work-items fill the device and
// a layer has len chains: a work-item per chain while that takes at most a quarter of the device (the shortest
// layers; beyond, the work-items that wait for the longest chain are missed), else the largest of 16, 8 and 4
// with which the launch has at most `items` work-items, and 4 for every larger launch. As measured on an RTX
// 2080 SUPER, with `items` 1024 per streaming multiprocessor; teams of 4 were about 10 % faster there than teams
// of 1 in the largest launches too (why is not established; larger work-groups for teams of 1 did not close the
// gap).
constexpr unsigned team_for(std::size_t count, std::size_t items, unsigned len) {
    if (count * len <= items / 4) return len;
    unsigned team = 4;
    while (team < 16 && 2 * team * count <= items) team *= 2;
    return team;
}
static_assert(team_for(256, 47104, 35) == 35 && team_for(512, 47104, 35) == 16 && team_for(4096, 47104, 35) == 8 &&
              team_for(8192, 47104, 35) == 4 && team_for(1 << 20, 47104, 35) == 4);

// The order in which a team of `team` work-items (at most len) takes the len chains of a layer, from the
// layer's digits msg: order[p] = i | msg[i] << 8 for chain i, and work-item g takes the entries g, g + team, ...
// The chains are sorted by length, the longest first (a counting sort: the counts of the 16 digits in two
// words, 8 bits each), and dealt out row by row, every other full row backwards, so that the work-items'
// sums of lengths differ by little: dealt out by their index, one work-item's sum is far above the mean, and
// the others of its work-group wait for it at the barrier. Public: the digits are.
template <class P>
OPQC_KERNEL_INLINE inline void chain_order(std::uint32_t* order, const std::uint32_t* msg, unsigned team) {
    constexpr unsigned len = Sizes<P>::len;
    static_assert(Sizes<P>::w == 16 && len < 256, "16 digits, counted in 8 bits each");
    constexpr std::uint64_t ones = 0x0101010101010101;
    std::uint64_t lo = 0, hi = 0;   // how many chains have the digit: 0-7 in lo, 8-15 in hi
    for (unsigned i = 0; i < len; i++) {
        const std::uint32_t d = msg[i];
        const std::uint64_t one = std::uint64_t{1} << (8 * (d & 7));
        lo += d < 8 ? one : 0;
        hi += d < 8 ? 0 : one;
    }
    // the first place of each digit: the chains with a smaller digit, which are longer, come before
    const std::uint64_t lo_sums = lo * ones, below_8 = lo_sums >> 56;
    std::uint64_t place_lo = lo_sums << 8, place_hi = ((hi * ones + below_8 * ones) << 8) | below_8;
    for (unsigned i = 0; i < len; i++) {
        const std::uint32_t d = msg[i];
        const unsigned shift = 8 * (d & 7);
        const auto p = static_cast<std::uint32_t>(((d < 8 ? place_lo : place_hi) >> shift) & 0xFF);
        const std::uint64_t one = std::uint64_t{1} << shift;
        place_lo += d < 8 ? one : 0;
        place_hi += d < 8 ? 0 : one;
        const std::uint32_t row = p / team, column = p % team;
        const bool backwards = (row & 1) != 0 && (row + 1) * team <= len;   // not the last row if it is short
        order[row * team + (backwards ? team - 1 - column : column)] = i | d << 8;
    }
}

// Algorithm 17, lines 21-24 (PK_FORS from the k roots), then ht_verify (Algorithm 13) and the result, with a team
// of work-items per signature (work_items of them, at most len, a chain each, and at most group_most, the largest
// work-group to use), teams_per_group teams per work-group, and the digits of one layer at a time in DIGITS
// (Space::verify_digits bytes per signature: the len digits, then the order of their chains). For every layer,
// work-item g of the team computes the ends of its chains (chain_order; Algorithm 8, lines 8-11) in one loop with
// one call of F per pass and no branch around it: the lengths of the chains differ (w - 1 minus the digits:
// public), so a loop per chain makes the work-items of a warp wait for the longest of each chain in turn, and this
// one only for the largest sum. (A chain of length 0 costs one call whose result is not used. With the call under
// a condition the compiler made two loops of the one again.) Then work-item 0 computes the WOTS+ public key
// (lines 12-15), the root (Algorithm 11, lines 6-18) and the digits of that root, the message of the next layer,
// with the order of its chains; the message of layer j > 0 is the root of layer j - 1 (Algorithm 13, line 11),
// kept in root slot j. A barrier of the work-group stands between the two, both ways: what the team shares is in
// the workspace (DIGITS, ENDS), and every work-item computes its addresses and pointers again after a barrier, so
// that no array is kept across one. (A team of one shares nothing; without its barriers it was neither faster nor
// slower.)
template <class P>
void verify_ht(sycl::queue& q, const Workspace& ws, const std::uint8_t* sig, Keys keys, std::int32_t* status,
               std::size_t n, unsigned work_items, unsigned group_most) {
    using S = Sizes<P>;
    using Hs = Hashes<P>;
    using Sp = Space<P>;
    constexpr unsigned N = P::n, len = S::len;
    static_assert(Sp::verify_digits <= Sp::digits, "Verify's digits and their order fit Sign's DIGITS");
    const Workspace w = ws;
    const unsigned team = std::min({work_items, len, group_most});
    const unsigned per_group = teams_per_group(team, group_most);
    const std::size_t group = std::size_t{per_group} * team, groups = (n + per_group - 1) / per_group;
    openpqc::gpu::launch_kernel(q, groups * group, group, [=](sycl::nd_item<1> it) OPQC_KERNEL_INLINE {
        const auto local = static_cast<unsigned>(it.get_local_id(0));
        const unsigned g = local / per_group;   // this work-item in its team: the first work-items lead the group
        const std::size_t slot = it.get_group(0) * per_group + local % per_group;
        const bool active = slot < n;      // false in the padding teams of the last work-group
        const std::size_t op = active ? slot : n - 1;
        if (active && g == 0) {
            const Position pos0 = position_of(workspace(w.digest) + op * Sp::digest);
            std::uint8_t* roots = workspace(w.roots) + op * Sp::roots;
            Adrs adrs;   // forspkADRS (Algorithm 17, lines 21-23)
            adrs.set_tree_address(pos0.tree);
            adrs.set_type_and_clear(FORS_ROOTS);
            adrs.set_key_pair_address(pos0.leaf);
            store_node<N>(roots, Hs::template T<P::k>(seed_of(w, keys, op), adrs, roots + Sp::fors_root(0)));   // 24
            auto* msg = reinterpret_cast<std::uint32_t*>(workspace(w.digits) + op * Sp::verify_digits);
            wots_digits_of<P>(msg, roots);                               // Algorithm 8, lines 1-7, for layer 0
            chain_order<P>(msg + len, msg, team);
        }
        for (unsigned j = 0; j < P::d; j++) {                            // Algorithm 13, lines 3-4 and 5-12
            sycl::group_barrier(it.get_group());                         // the order of layer j is in DIGITS
            if (active) {
                const Position pos = layer_position<P>(position_of(workspace(w.digest) + op * Sp::digest), j);   // 6-7
                const std::uint8_t* SIG_XMSS = buffer(sig) + op * S::sig + Layout<P>::sig_ht + j * S::xmss_sig;   // 10
                const auto* order =
                        reinterpret_cast<const std::uint32_t*>(workspace(w.digits) + op * Sp::verify_digits) + len;
                std::uint8_t* ends = workspace(w.ends) + op * Sp::ends;
                const Seed seed = seed_of(w, keys, op);
                Adrs adrs;
                adrs.set_layer_address(j);                               // 8
                adrs.set_tree_address(pos.tree);                         // 2, 9
                adrs.set_type_and_clear(WOTS_HASH);                      // Algorithm 11, line 1
                adrs.set_key_pair_address(pos.leaf);                     // 2
                // Algorithm 8, lines 8-11, for this work-item's chains: chain(sig[i], msg[i], w - 1 - msg[i])
                std::uint32_t place = g, i = order[place] & 0xFF, k = order[place] >> 8;
                Node<N> tmp = load_node<N>(SIG_XMSS + i * N);
                for (;;) {
                    adrs.set_chain_address(i);                           // one step of chain i (Algorithm 5, lines 2-4)
                    adrs.set_hash_address(k);
                    const Node<N> next = Hs::F(seed, adrs, tmp);
                    const bool step = k < S::w - 1;                      // false: the chain has length 0
#pragma unroll
                    for (unsigned x = 0; x < N / 8; x++) tmp.v[x] = step ? next.v[x] : tmp.v[x];
                    k += step ? 1u : 0u;
                    if (k == S::w - 1) {                                 // its end; the work-item's next chain
                        store_node<N>(ends + i * N, tmp);
                        place += team;
                        if (place >= len) break;
                        i = order[place] & 0xFF;
                        k = order[place] >> 8;
                        tmp = load_node<N>(SIG_XMSS + i * N);
                    }
                }
            }
            sycl::group_barrier(it.get_group());                         // the chain ends of layer j are in ENDS
            if (active && g == 0) {
                const Position pos = layer_position<P>(position_of(workspace(w.digest) + op * Sp::digest), j);
                const std::uint8_t* AUTH =   // Algorithm 11, line 4
                        buffer(sig) + op * S::sig + Layout<P>::sig_ht + j * S::xmss_sig + S::wots_sig;
                std::uint8_t* roots = workspace(w.roots) + op * Sp::roots;
                const Seed seed = seed_of(w, keys, op);
                Adrs adrs;   // wotspkADRS (Algorithm 8, lines 12-14)
                adrs.set_layer_address(j);
                adrs.set_tree_address(pos.tree);
                adrs.set_type_and_clear(WOTS_PK);
                adrs.set_key_pair_address(pos.leaf);
                Node<N> node = Hs::template T<len>(seed, adrs, workspace(w.ends) + op * Sp::ends);   // 15
                adrs.set_type_and_clear(TREE);                           // Algorithm 11, line 6
                adrs.set_tree_index(pos.leaf);                           // 7
                for (unsigned k = 0; k < P::h_prime; k++) {              // 8
                    adrs.set_tree_height(k + 1);                         // 9
                    const Node<N> a = load_node<N>(AUTH + k * N);
                    const bool even = ((pos.leaf >> k) & 1) == 0;        // 10 (public)
                    adrs.set_tree_index(even ? adrs.get_tree_index() / 2 : (adrs.get_tree_index() - 1) / 2);   // 11, 14
                    Node<N> left, right;   // 12: node || AUTH[k]; 15: AUTH[k] || node (one call of H for both)
#pragma unroll
                    for (unsigned x = 0; x < N / 8; x++) {
                        left.v[x] = even ? node.v[x] : a.v[x];
                        right.v[x] = even ? a.v[x] : node.v[x];
                    }
                    node = Hs::H(seed, adrs, left, right);
                }
                store_node<N>(roots + (j + 1) * N, node);                // the message of layer j + 1 (line 11)
                if (j + 1 < P::d) {
                    auto* msg = reinterpret_cast<std::uint32_t*>(workspace(w.digits) + op * Sp::verify_digits);
                    wots_digits_of<P>(msg, roots + (j + 1) * N);
                    chain_order<P>(msg + len, msg, team);
                } else {   // Algorithm 13, lines 13-17: node = PK.root (whole words; all of it public)
                    const Node<N> root = load_node<N>(keys.at(op) + keys.pk_root);
                    std::uint64_t diff = 0;
#pragma unroll
                    for (unsigned k = 0; k < N / 8; k++) diff |= node.v[k] ^ root.v[k];
                    status[op] = diff == 0 ? 0 : OPENPQC_ERR_INVALID_SIGNATURE;
                }
            }
        }
    });
}

} // namespace
} // namespace openpqc::slhdsa::gpu
