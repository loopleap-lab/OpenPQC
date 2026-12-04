// Copyright (c) The OpenPQC project authors
// SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
//
// workspace.hpp  --  SLH-DSA on SYCL devices: the device workspace, its sections, and the shape of the launches
//
// What waits in device memory between the stages of an operation (Workspace; Space, the sections' bytes for a
// parameter set), the sections that each operation uses and so zeroizes (used_bytes), whether KeyGen tests
// its key pairs (KEYGEN_PCT), the work-group sizes, and the parameter sets that the build contains. A part
// of the translation unit slhdsa_sycl.cpp.
//
// Secrets: the sections hold SK.seed, SK.prf, addrnd and the nodes below what a signature reveals (FIPS
//          205, Section 3.1); every operation zeroizes what it used.
// Design:  ../README.md, "GPU backend (`sycl/`)".
#pragma once

#include <sycl/sycl.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

#include "Core/sycl/opqc_sycl_messages.hpp"
#include "Core/sycl/opqc_sycl_sha2.hpp"
#include "Core/sycl/opqc_sycl_sponge.hpp"
#include "Core/sycl/opqc_sycl_team.hpp"
#include "SLH/DSA/math/slhdsa_address.h"
#include "SLH/DSA/math/slhdsa_encode.h"
#include "SLH/DSA/scheme/parameter_sets.hpp"
#include "SLH/DSA/sycl/openpqc_slhdsa_sycl.h"

namespace openpqc::slhdsa::gpu {
namespace {

namespace core = openpqc::gpu;
using core::buffer;
using core::load64;
using core::Messages;   // the messages of a call (Core/sycl/opqc_sycl_messages.hpp)
using core::SHAKE256_RATE_WORDS;
using core::store64;
using core::workspace;

// Toolchain rules for the device code of the parts, each against wrong or slow device code that the toolchains made of
// other forms: kernels, helpers and inner lambdas OPQC_KERNEL_INLINE (DPC++ compiled a large kernel body as a
// function of its own, with its arrays on the stack); register arrays indexed with compile-time indices only (a
// run-time index puts the array on the stack; the hash inputs of T_l, H_msg and PRF_msg are read from memory,
// since those loops over blocks are not unrolled); no register array kept across a barrier (AdaptiveCpp's OpenMP
// backend computed wrong values from one; the tree stages re-read what they need after each); every output word
// written once (AdaptiveCpp's CUDA path and Intel's GPU compiler lost bits of bytes in device memory that
// neighbouring values were ORed into); no shift by 64 (undefined; idx_tree has 64 bits for SLH-DSA-*-256f).

constexpr unsigned HASH_GROUP = 128;   // work-group size of the stages with one work-item per unit
// Work-items per tree (at most) in the tree stages, a power of two; also their work-group size. For experiment
// E2 (H4, H11): OPENPQC_SLHDSA_SYCL_TREE_TEAM sets the team and block sizes of the tree stages; a FORS subtree
// per work-item in fors_leaves would shrink SCRATCH.
#if defined(OPENPQC_SLHDSA_SYCL_TREE_TEAM)   // for experiments
constexpr unsigned TREE_TEAM = OPENPQC_SLHDSA_SYCL_TREE_TEAM;
#else
constexpr unsigned TREE_TEAM = 128;
#endif
static_assert(TREE_TEAM >= 1 && (TREE_TEAM & (TREE_TEAM - 1)) == 0, "TREE_TEAM must be a power of two");

constexpr unsigned log2_of(unsigned x) {   // for powers of two
    unsigned r = 0;
    while ((1u << r) < x) r++;
    return r;
}
constexpr std::size_t round_up(std::size_t bytes, std::size_t to) { return (bytes + to - 1) / to * to; }

template <class F>
void for_each_item(sycl::queue& q, std::size_t n, F f) {
    core::for_each_item<HASH_GROUP>(q, n, f);
}

// Whether KeyGen tests the pair-wise consistency of every key pair it makes (keygen_pct): in FIPS 140-3 mode,
// since a module must test every key pair it generates (FIPS 140-3 IG 10.3.A), and in a test object that defines
// OPENPQC_SLHDSA_KEYGEN_PCT itself (the white-box test test_slhdsa_sycl_faults; outside FIPS mode the build gives
// that definition to no library)
#if defined(OPENPQC_SLHDSA_KEYGEN_PCT) || defined(OPENPQC_FIPS140_3)
constexpr bool KEYGEN_PCT = true;
#else
constexpr bool KEYGEN_PCT = false;
#endif

// Device workspace: struct of arrays over the operations of one launch (sizes in section_bytes), in sections,
// each secret or public as marked. The public ones are zeroized all the same, as Verify's intermediate values are
// (FIPS 205, Section 3.1); the roots (PK_FORS, the d layer roots and the k FORS roots) are all values that a
// verifier recomputes from the signature. Every section a call used is zeroized after every chunk (chunked); the
// whole workspace once the context has failed (the first call or sync that finds the failure:
// Core/sycl/opqc_sycl_context.hpp, Context::check) and on destroy.
struct Workspace {
    std::uint8_t* coins;     // 3n B: SK.seed || SK.prf || PK.seed, or addrnd (opqc_randombytes) secret
    std::uint8_t* seeds;     // 96 B per key: the SHA-256 and SHA-512 states after PK.seed (SHA2)  public
    std::uint8_t* digest;    // the digest (64 B), idx_tree, idx_leaf, the k FORS indices           public
    std::uint8_t* roots;     // (1 + d + k) n B: PK_FORS, the roots of layers 0 .. d - 1, the k FORS roots  public
    std::uint8_t* digits;    // d len words: the WOTS+ digits of the message of each layer (Sign); len
                             // words and the order of their chains, for one layer at a time (Verify)  public
    std::uint8_t* ends;      // len n B: the chain ends of one WOTS+ key (Verify)                  public
    std::uint8_t* scratch;   // Sign: the FORS leaves, then the WOTS+ chain ends of all layers; KeyGen: those
                             // of the top layer                                                    secret
    std::uint8_t* nodes;     // the XMSS leaves (WOTS+ public keys) of all layers (Sign), of the top layer
                             // (KeyGen)                                                           secret
    std::uint64_t* offsets;  // the offsets of the pre-hashes PH(M) of a launch                     public
    // KeyGen's pair-wise consistency test (keygen_pct; sections of 0 bytes without it)
    std::uint8_t* pct_sig;   // |SIG| B per key: the test's signature                             secret
    std::int32_t* pct_status;   // 4 B per key, twice: the verdicts, then (word max_batch) the count of
                                // the pairs that passed                                           public
    std::uint8_t* ctx;       // MAX_HEAD_BYTES: ctx || OID of the call (put_context)               public
};

// The digest section of one operation: the m-byte digest of H_msg (as 8 lanes), then its parts
constexpr std::size_t DIGEST_TREE = 64;      // idx_tree (Algorithm 19, line 9), uint64_t
constexpr std::size_t DIGEST_LEAF = 72;      // idx_leaf (line 10), uint32_t
constexpr std::size_t DIGEST_INDICES = 80;   // indices <- base_2b(md, a, k) (Algorithm 16, line 2), k uint32_t
constexpr std::size_t SEED_STATE_BYTES = 96; // the SHA-256 state (8 words), then the SHA-512 state (8 words)

template <class P>
struct Space {   // the sections' bytes per operation (or per key: SEEDS), multiples of 64
    using S = Sizes<P>;
    static constexpr std::size_t n = P::n, leaves = std::size_t{1} << P::h_prime;
    static constexpr std::size_t coins = round_up(3 * n, 64);
    static constexpr std::size_t seeds = P::family == HashFamily::sha2 ? SEED_STATE_BYTES : 0;
    static constexpr std::size_t digest = round_up(DIGEST_INDICES + 4 * P::k, 64);
    static constexpr std::size_t roots = round_up((1 + P::d + P::k) * n, 64);
    static constexpr std::size_t digits = round_up(4 * P::d * S::len, 64);
    static constexpr std::size_t verify_digits = round_up(8 * S::len, 64);   // Verify's part of DIGITS (verify_ht)
    static constexpr std::size_t ends = round_up(S::len * n, 64);
    static constexpr std::size_t fors_leaves = P::k * (std::size_t{1} << P::a) * n;
    static constexpr std::size_t chains_layer = leaves * S::len * n;   // the chain ends of one layer's tree
    static constexpr std::size_t scratch = round_up(std::max(fors_leaves, P::d * chains_layer), 64);
    static constexpr std::size_t scratch_keygen = round_up(chains_layer, 64);
    static constexpr std::size_t nodes = round_up(P::d * leaves * n, 64);
    static constexpr std::size_t nodes_keygen = round_up(leaves * n, 64);
    static constexpr std::size_t offsets = 16;
    // root slots: 0 PK_FORS, 1 + j the root of layer j, 1 + d + i the root of FORS tree i
    static constexpr std::size_t fors_root(unsigned i) { return (1 + P::d + i) * n; }
    static constexpr std::size_t layer_root(unsigned j) { return (1 + j) * n; }
};

enum Section : unsigned { COINS, SEEDS, DIGEST, ROOTS, DIGITS, ENDS, SCRATCH, NODES, OFFSETS, PCT_SIG, PCT_STATUS,
                          SECTIONS };
template <class P>
constexpr std::array<std::size_t, SECTIONS> section_bytes() {
    using Sp = Space<P>;
    constexpr std::size_t pct = KEYGEN_PCT ? 1 : 0;
    return {Sp::coins, Sp::seeds,   Sp::digest,  Sp::roots,           Sp::digits, Sp::ends,
            Sp::scratch, Sp::nodes, Sp::offsets, pct * Sizes<P>::sig, pct * 8};
}
constexpr std::size_t HEAD_BYTES = round_up(core::MAX_HEAD_BYTES, 256);   // after the sections: ctx || OID

// The operations, by the sections they use (and so zeroize); KeyGen's pair-wise consistency test signs and
// verifies, and nothing of it is an output (FIPS 205, Section 3.1)
enum class Kind { keygen, sign, verify, keygen_pct };
template <class P>
constexpr std::array<std::size_t, SECTIONS> used_bytes(Kind kind) {
    using Sp = Space<P>;
    switch (kind) {
        case Kind::keygen: return {0, Sp::seeds, 0, Sp::roots, 0, 0, Sp::scratch_keygen, Sp::nodes_keygen, 0, 0, 0};
        case Kind::sign: return {0, Sp::seeds, Sp::digest, Sp::roots, Sp::digits, 0, Sp::scratch, Sp::nodes, 0, 0, 0};
        case Kind::verify: return {0, Sp::seeds, Sp::digest, Sp::roots, Sp::verify_digits, Sp::ends, 0, 0, 0, 0, 0};
        default:
            return {0,         Sp::seeds, Sp::digest, Sp::roots, Sp::digits, Sp::ends, Sp::scratch,
                    Sp::nodes, 0,         section_bytes<P>()[PCT_SIG], section_bytes<P>()[PCT_STATUS]};
    }
}

// The development filter OPENPQC_SLHDSA_SYCL_SETS (the CMake option of src/SLH/DSA/CMakeLists.txt, for
// shorter device links): the ids of the parameter sets this build contains (default: all twelve). The others
// are not compiled, and create refuses them.
#if defined(OPENPQC_SLHDSA_SYCL_SETS)
constexpr int built_sets[] = {OPENPQC_SLHDSA_SYCL_SETS};
#else
constexpr int built_sets[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
#endif
constexpr bool built(int id) {
    for (int s : built_sets)
        if (s == id) return true;
    return false;
}

} // namespace
} // namespace openpqc::slhdsa::gpu
