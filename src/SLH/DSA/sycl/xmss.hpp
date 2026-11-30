// Copyright (c) The OpenPQC project authors
// SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
//
// xmss.hpp  --  XMSS on SYCL devices (FIPS 205, Section 6: Algorithms 9 and 10) as stages
//
// The trees over the WOTS+ leaves with their authentication paths (xmss_trees), one team of work-items per
// tree: tree_stage reduces the 2^Height leaves of a tree to its root in local memory, and FORS uses it for
// its trees too (fors.hpp). The CPU library has scheme/xmss.hpp.
//
// Secrets: the nodes of FORS trees that a signature does not reveal pass through tree_stage; the nodes of
//          XMSS trees are public.
// Design:  ../README.md, "GPU backend (`sycl/`)".
#pragma once

#include <cstddef>
#include <cstdint>

#include "SLH/DSA/sycl/wots.hpp"

namespace openpqc::slhdsa::gpu {
namespace {

// The shape of a tree stage for trees of height Height (tree_stage): teams of `team` = min(2^Height,
// TREE_TEAM) work-items, `teams` per work-group; work-item g reduces leaves g block .. (g + 1) block - 1 to
// the node of height block_levels, and the team the remaining team_levels levels in local memory, where
// level z of the team's part (z = 0: the block roots) holds team >> z nodes from node offset(z) on. Local
// memory per work-group: (2 team - 1) n bytes per team, at most about 8 KiB; create checks it against
// info::device::local_mem_size.
template <unsigned N, unsigned Height>
struct TreeShape {
    static_assert(Height >= 1, "a tree of height 0 is a leaf");
    static constexpr unsigned leaves = 1u << Height;
    static constexpr unsigned team = leaves < TREE_TEAM ? leaves : TREE_TEAM;
    static constexpr unsigned teams = TREE_TEAM / team;
    static constexpr unsigned block = leaves / team;
    static constexpr unsigned block_levels = log2_of(block), team_levels = log2_of(team);
    static constexpr unsigned lanes = N / 8;
    static constexpr std::size_t local_words = (2 * team - 1) * lanes;   // per team
    static constexpr std::size_t local_bytes = teams * local_words * sizeof(std::uint64_t);   // per work-group
    static constexpr unsigned offset(unsigned z) { return 2 * team - (2 * team >> z); }
};

// What a team needs to know about its tree (Job::operator() below gives it for tree number `tree`)
struct TreeJob {
    Seed seed;
    std::uint8_t* leaves;   // 2^Height n-byte leaves in the workspace, overwritten here
    Adrs adrs;              // layer and tree address, type (TREE or FORS_TREE), key pair address
    std::uint32_t first;    // the index of the tree's first leaf among the leaves of its kind (Section 4.2):
                            // i 2^a for FORS tree i, 0 for an XMSS tree
    std::uint32_t idx;      // the leaf that is signed: its authentication path is wanted (if auth != nullptr)
    std::uint8_t* auth;     // AUTH[0 .. Height): Height n bytes in the signature, or nullptr
    std::uint8_t* root;     // the root (n bytes)
};

// The nodes of the trees (Algorithm 9, lines 5-11; Algorithm 15, lines 6-11): node (z, s) of a tree is
// H(PK.seed, ADRS, node(z - 1, 2s) || node(z - 1, 2s + 1)) with tree height z and tree index
// (first >> z) + s in ADRS (for FORS, i 2^(a - z) + s); and the authentication path of leaf idx, the
// sibling (idx >> z) xor 1 of its ancestor at every height z < Height (Algorithm 10, lines 1-4; Algorithm
// 16, lines 5-8), which every work-item computes in the same way as a node.
//
// One team per tree (TreeShape). The leaves lie in the workspace (the s-set FORS trees, of 64 to 512 KiB, do
// not fit into local memory, and the XMSS leaves come from another kernel anyway). Work-item g first reduces
// its own block of 2^Height / team consecutive leaves in place in the workspace (the lower levels; no
// barrier), then the team reduces the team's block roots in local memory, level by level with barriers (the
// upper levels). The authentication-path node of each level is copied into the signature by the work-item
// that holds it, which idx decides (public: it comes from the digest). The team clears its local memory
// before the kernel ends.
template <class P, unsigned Height, class Job>
void tree_stage(sycl::queue& q, std::size_t trees, Job job) {
    using T = TreeShape<P::n, Height>;
    using Hs = Hashes<P>;
    constexpr unsigned N = P::n, lanes = T::lanes;
    core::for_each_team<std::uint64_t, T::team, T::teams>(
            q, trees, T::local_words, [=](const core::Team<std::uint64_t, T::team>& t) OPQC_KERNEL_INLINE {
                const unsigned g = t.g;
                // the lower levels: work-item g's block, in place (node s of height z at slot s of the block)
                {
                    const TreeJob tj = job(t.op);
                    std::uint8_t* blk = tj.leaves + std::size_t{g} * T::block * N;
                    if (t.active) {
                        for (unsigned z = 1; z <= T::block_levels; z++) {
                            if (tj.auth && (tj.idx >> T::block_levels) == g) {   // AUTH[z - 1] is in this block
                                const unsigned s = ((tj.idx >> (z - 1)) ^ 1u) & ((T::block >> (z - 1)) - 1);
                                store_node<N>(tj.auth + (z - 1) * N, load_node<N>(blk + s * N));
                            }
                            for (unsigned s = 0; s < (T::block >> z); s++) {
                                Adrs adrs = tj.adrs;
                                adrs.set_tree_height(z);
                                adrs.set_tree_index((tj.first >> z) + g * (T::block >> z) + s);
                                store_node<N>(blk + s * N, Hs::H(tj.seed, adrs, load_node<N>(blk + 2 * s * N),
                                                                 load_node<N>(blk + (2 * s + 1) * N)));
                            }
                        }
                    }
                    // the block root (zeros in a padding team), lane by lane: a select between two Node
                    // values put one node into private memory under AdaptiveCpp (a stack frame in the PTX)
#pragma unroll
                    for (unsigned k = 0; k < lanes; k++) t.local[g * lanes + k] = t.active ? load64(blk + 8 * k) : 0;
                }
                // the upper levels: the block roots in local memory, level by level
                for (unsigned zz = 1; zz <= T::team_levels; zz++) {
                    t.barrier();
                    if (g < (T::team >> zz)) {
                        const TreeJob tj = job(t.op);
                        const unsigned z = T::block_levels + zz;
                        const std::uint64_t* below = t.local + T::offset(zz - 1) * lanes;
                        Adrs adrs = tj.adrs;
                        adrs.set_tree_height(z);
                        adrs.set_tree_index((tj.first >> z) + g);
                        store_local<N>(t.local + (T::offset(zz) + g) * lanes,
                                       Hs::H(tj.seed, adrs, load_local<N>(below + 2 * g * lanes),
                                             load_local<N>(below + (2 * g + 1) * lanes)));
                    }
                }
                t.barrier();
                {
                    const TreeJob tj = job(t.op);
                    if (t.active && tj.auth && g < T::team_levels) {   // AUTH[block_levels + g]
                        const unsigned z = T::block_levels + g;
                        const unsigned s = (tj.idx >> z) ^ 1u;
                        store_node<N>(tj.auth + z * N, load_local<N>(t.local + (T::offset(g) + s) * lanes));
                    }
                    if (t.active && g == 0)
                        store_node<N>(tj.root, load_local<N>(t.local + T::offset(T::team_levels) * lanes));
                }
                core::clear_local_words(t, T::local_words);
            });
}

// The XMSS trees of `ly`, one team each (Algorithm 9, lines 5-11); with sig, the authentication path of
// the signing leaf idx_leaf of each layer into its XMSS signature (Algorithm 10, lines 1-4; Algorithm 12,
// lines 3-4 and 11-12); the roots into root slot 1 + layer (Algorithm 12, lines 5 and 14; for KeyGen:
// PK.root, Algorithm 18, line 3)
template <class P>
void xmss_trees(sycl::queue& q, const Workspace& ws, std::uint8_t* sig, Keys keys, Layers ly, std::size_t n) {
    using S = Sizes<P>;
    using Sp = Space<P>;
    constexpr unsigned N = P::n;
    constexpr std::size_t leaves = std::size_t{1} << P::h_prime;
    const Workspace w = ws;
    tree_stage<P, P::h_prime>(q, n * ly.count, [=](std::size_t tree) OPQC_KERNEL_INLINE {
        const auto l = static_cast<unsigned>(tree % ly.count);
        const std::size_t op = tree / ly.count;
        const unsigned layer = ly.first + l;
        const Position pos = tree_of<P>(ly, op, layer);
        TreeJob tj;
        tj.seed = seed_of(w, keys, op);
        tj.leaves = workspace(ly.nodes) + op * ly.nodes_stride + l * leaves * N;
        tj.adrs.set_layer_address(layer);
        tj.adrs.set_tree_address(pos.tree);
        tj.adrs.set_type_and_clear(TREE);   // Algorithm 9, line 8
        tj.first = 0;
        tj.idx = pos.leaf;
        tj.auth = sig ? buffer(sig) + op * S::sig + Layout<P>::sig_ht + layer * S::xmss_sig + S::wots_sig : nullptr;
        tj.root = workspace(w.roots) + op * Sp::roots + Sp::layer_root(layer);
        return tj;
    });
}

} // namespace
} // namespace openpqc::slhdsa::gpu
