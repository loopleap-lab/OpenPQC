// Copyright (c) The OpenPQC project authors
// SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
//
// workspace.hpp  --  ML-KEM on SYCL devices: the device workspace and the shape of the launches
//
// What waits in device memory between the stages of an operation (Workspace and its sections), which of
// it is secret and zeroized after every launch, whether KeyGen tests its key pairs (KEYGEN_PCT), and
// Core's launch helpers with ML-KEM's work-group sizes, with the launch of several stages' work in one
// (together). A part of the translation unit mlkem_sycl.cpp;
// the stages that use it are in kpke.hpp and mlkem_internal.hpp.
//
// Secrets: the sections SEEDS, PRF, MSG, KBAR, COINS and PCT_K (FIPS 203, Section 3.3).
// Design:  ../README.md, "GPU backend (`sycl/`)".
#pragma once

#include <sycl/sycl.hpp>

#include <array>
#include <climits>
#include <cstddef>
#include <cstdint>

#include "Core/sycl/opqc_sycl_sponge.hpp"
#include "Core/sycl/opqc_sycl_team.hpp"
#include "ML/KEM/math/mlkem_field.h"
#include "ML/KEM/scheme/parameter_sets.hpp"
#include "ML/KEM/sycl/openpqc_mlkem_sycl.h"

namespace openpqc::mlkem::gpu {
namespace {

using openpqc::gpu::absorb;
using openpqc::gpu::buffer;
using openpqc::gpu::load64;
using openpqc::gpu::pad_and_permute;
using openpqc::gpu::store64;
using openpqc::gpu::SHA3_256_RATE_WORDS;
using openpqc::gpu::SHA3_512_RATE_WORDS;
using openpqc::gpu::SHAKE128_RATE_WORDS;
using openpqc::gpu::SHAKE256_RATE_WORDS;
using openpqc::gpu::workspace;

constexpr unsigned HASH_GROUP = 128;   // work-group size of the hashing stages
constexpr unsigned TEAM = 32;          // work-items per operation in the arithmetic stages
constexpr unsigned TEAMS = 4;          // operations per work-group in the arithmetic stages
// The noise is stored as PRF output (64 eta bytes per polynomial) rather than as
// sampled coefficients (512 bytes): SamplePolyCBD then runs in the arithmetic
// stage, spread over the 32 work-items of the team (cbd_chunk).
// bytes per PRF output in the workspace: 64 * max(eta1, eta2) (192 for ML-KEM-512, 128 otherwise)
template <class P>
inline constexpr unsigned prf_stride = 64 * (P::eta1 > P::eta2 ? P::eta1 : P::eta2);
constexpr std::size_t prf_stride_of_level(int level) { return level == 512 ? 192 : 128; }
static_assert(prf_stride<params::ML_KEM_512> == prf_stride_of_level(512) &&
              prf_stride<params::ML_KEM_768> == prf_stride_of_level(768) &&
              prf_stride<params::ML_KEM_1024> == prf_stride_of_level(1024));

// Whether KeyGen tests the pair-wise consistency of every key pair it makes (keygen_pct; the check of FIPS 203,
// Section 7.1: Encaps and Decaps of a random m on the device): in FIPS 140-3 mode, as the CPU library does in
// this mode, since a module must test every key pair it generates (FIPS 140-3 IG 10.3.A), and in a test
// object that defines OPENPQC_MLKEM_KEYGEN_PCT itself (the white-box test test_mlkem_sycl_faults_pct; outside
// FIPS mode the build gives that definition to no library)
#if defined(OPENPQC_MLKEM_KEYGEN_PCT) || defined(OPENPQC_FIPS140_3)
constexpr bool KEYGEN_PCT = true;
#else
constexpr bool KEYGEN_PCT = false;
#endif

// Device workspace: struct of arrays over the operations of one launch. Between the stages, intermediate
// values wait here, in device memory, held by the context with its queue and its lock
// (Core/sycl/opqc_sycl_context.hpp; the C API in mlkem_sycl.cpp). The secret ones (seeds, PRF outputs,
// m', K-bar, coins) are zeroized after every launch, and the whole workspace when a call or the device fails
// (FIPS 203, Section 3.3); the matrix A^ is public.
struct Workspace {
    std::uint8_t* seeds;      // 64 B per op: (rho, sigma), (K, r) or (K', r')      secret
    std::uint16_t* matrix;    // k^2 polynomials per op: A^ or A^T                  public
    std::uint8_t* prf;        // 2k + 1 PRF outputs per op, prf_stride<P> bytes each   secret
    std::uint8_t* msg;        // 32 B per op: m' of Decaps                          secret
    std::uint8_t* kbar;       // 32 B per op: K-bar of Decaps                       secret
    std::int32_t* dk_check;   // per op: result of the Section 7.3 check            public
    std::uint8_t* coins;      // 64 B per op: coins of the randomized calls         secret
    // KeyGen's pair-wise consistency test (keygen_pct; sections of 0 bytes without it)
    std::uint8_t* pct_ct;     // per op: the test's ciphertext c                    public
    std::uint8_t* pct_k;      // 32 B per op, twice: K of Encaps, then K' of Decaps (two halves of a launch)  secret
    std::int32_t* pct_status; // 4 B per op, twice: Encaps' status (then the verdict), Decaps' status        public
    std::uint32_t* zero;      // one word that holds 0: the opaque term of the Decaps mask (encrypt)
    std::uint32_t* pct_passes;     // the word after it: the key pairs of a launch that passed the test   public
};

// The sections of the workspace and their sizes in bytes per operation
enum Section : unsigned { SEEDS, MATRIX, PRF, MSG, KBAR, DK_CHECK, COINS, PCT_CT, PCT_K, PCT_STATUS, SECTIONS };
template <class P>
constexpr std::array<std::size_t, SECTIONS> section_bytes() {
    constexpr std::size_t k = P::k, pct = KEYGEN_PCT ? 1 : 0;
    return {64, 2 * MLKEM_N * k * k, (2 * k + 1) * prf_stride<P>, 32, 32, 4, 64,
            pct * Sizes<P>::ct, pct * 64, pct * 8};
}

// The secret sections that each operation uses (bit i = section i); COINS is the randomized calls'. The
// pair-wise consistency test zeroizes those of Encaps and Decaps and every section of its own: c and the
// verdicts are not secret, but nothing of the test is an output (FIPS 203, Section 3.3).
constexpr unsigned bit(Section s) { return 1u << s; }
constexpr unsigned KEYGEN_SECRETS = bit(SEEDS) | bit(PRF), ENCAPS_SECRETS = bit(SEEDS) | bit(PRF),
                   DECAPS_SECRETS = bit(SEEDS) | bit(PRF) | bit(MSG) | bit(KBAR),
                   PCT_SECTIONS = ENCAPS_SECRETS | DECAPS_SECRETS | bit(PCT_CT) | bit(PCT_K) | bit(PCT_STATUS);

// The launch helpers of Core/sycl/opqc_sycl_team.hpp with ML-KEM's shape: hashing
// stages in work-groups of HASH_GROUP, arithmetic stages with TEAMS teams of TEAM
// work-items per work-group and 16-bit coefficients in local memory.
using Team = openpqc::gpu::Team<std::uint16_t, TEAM>;

template <class F>
void for_each_item(sycl::queue& q, std::size_t n, F f) {
    openpqc::gpu::for_each_item<HASH_GROUP>(q, n, f);
}

template <class F>
void for_each_team(sycl::queue& q, std::size_t n, std::size_t local_words, F f) {
    openpqc::gpu::for_each_team<std::uint16_t, TEAM, TEAMS>(q, n, local_words, f);
}

// The work of a stage, apart from its launch: f(i) for every i < n (Items, a hashing stage) or f(team) for n
// teams with local_words words of local memory each (Teams, an arithmetic stage). The stages that need nothing of
// each other hand theirs out as <stage>_work, so that they can share a launch (together); launch runs one alone.
template <class F>
struct Items {
    std::size_t n;
    F f;
};
template <class F>
Items(std::size_t, F) -> Items<F>;
template <class F>
struct Teams {
    std::size_t n, local_words;
    F f;
};
template <class F>
Teams(std::size_t, std::size_t, F) -> Teams<F>;

template <class F>
void launch(sycl::queue& q, const Items<F>& work) {
    for_each_item(q, work.n, work.f);
}

static_assert(TEAMS * TEAM == HASH_GROUP, "teams and single work-items share a launch in work-groups of one size");

constexpr std::size_t whole_groups(std::size_t n) { return (n + HASH_GROUP - 1) / HASH_GROUP * HASH_GROUP; }

// The largest launch is Decaps' first (mlkem_internal.hpp): a team of TEAM work-items per operation, in work-groups
// of TEAMS operations, then k^2 + 2 work-items per operation in three kinds, each from a work-group boundary on
// (ML-KEM-1024: k = 4). With OPQC_SYCL_MLKEM_MAX_BATCH operations it stays below 2^31 work-items, as the SYCL
// compilers assume of the index space (DPC++: -fsycl-id-queries-fit-in-int, its default); the others are smaller.
constexpr std::size_t largest_launch(std::size_t n) {
    return (n + TEAMS - 1) / TEAMS * (TEAMS * TEAM) + 2 * whole_groups(n) + whole_groups(16 * n);
}
static_assert(OPQC_SYCL_MLKEM_MAX_BATCH % TEAMS == 0 &&
              largest_launch(OPQC_SYCL_MLKEM_MAX_BATCH) <= static_cast<std::size_t>(INT_MAX) &&
              largest_launch(OPQC_SYCL_MLKEM_MAX_BATCH + TEAMS) > static_cast<std::size_t>(INT_MAX));

// The work of work-item i of a launch that holds several kinds of Items, each from a work-group boundary on, since a
// warp that held two kinds would run them one after the other
template <class F, class... Rest>
OPQC_KERNEL_INLINE inline void item_of(std::size_t i, const Items<F>& first, const Items<Rest>&... rest) {
    const std::size_t mine = whole_groups(first.n);
    if (i < mine) {
        if (i < first.n) first.f(i);
    } else if constexpr (sizeof...(Rest) > 0) {
        item_of(i - mine, rest...);
    }
}

// One launch for several kinds of work: the teams of an arithmetic stage, if there is one, in the first
// work-groups, as for_each_team has them (only they reach barriers and use local memory), then the items
template <class... F>
void together(sycl::queue& q, const Items<F>&... items) {
    openpqc::gpu::launch_kernel(
            q, (whole_groups(items.n) + ...), HASH_GROUP,
            [=](sycl::nd_item<1> it) OPQC_KERNEL_INLINE { item_of(it.get_global_id(0), items...); });
}
template <class T, class... F>
void together(sycl::queue& q, const Teams<T>& teams, const Items<F>&... items) {
    const std::size_t team_items = (teams.n + TEAMS - 1) / TEAMS * HASH_GROUP, local_words = teams.local_words;
    openpqc::gpu::launch_command_group(q, [&](sycl::handler& h) {
        sycl::local_accessor<std::uint16_t, 1> local(sycl::range<1>(TEAMS * local_words), h);
        h.parallel_for(sycl::nd_range<1>(team_items + (whole_groups(items.n) + ...), HASH_GROUP),
                       [=](sycl::nd_item<1> it) OPQC_KERNEL_INLINE {
                           const std::size_t i = it.get_global_id(0);
                           if (i < team_items) {
                               const unsigned t = static_cast<unsigned>(it.get_local_id(0)) / TEAM;
                               const std::size_t op = it.get_group(0) * TEAMS + t;
                               teams.f(Team{it, op < teams.n ? op : teams.n - 1,
                                            static_cast<unsigned>(it.get_local_id(0)) % TEAM, op < teams.n,
                                            &local[t * local_words]});
                           } else {
                               item_of(i - team_items, items...);
                           }
                       });
    });
}

} // namespace
} // namespace openpqc::mlkem::gpu
