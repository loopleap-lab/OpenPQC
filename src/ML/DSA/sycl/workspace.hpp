// Copyright (c) The OpenPQC project authors
// SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
//
// workspace.hpp  --  ML-DSA on SYCL devices: the device workspace, its sections, and the shape of the launches
//
// What waits in device memory between the stages of an operation (Workspace, with "slots" for the attempts
// of the signing loop), the sections that each operation zeroizes, the schedule and the statistics of
// signing, and Core's launch helpers with ML-DSA's work-group sizes: a stage hands out its work apart from
// its launch (Items, Teams, launch). A part of the translation unit mldsa_sycl.cpp.
//
// Secrets: SIGN_SECRETS, KEYGEN_SECRETS and what else each operation zeroizes (FIPS 204, Section 3.6.3).
// Design:  ../README.md, "GPU backend".
#pragma once

#include <sycl/sycl.hpp>

#include <array>
#include <cstddef>
#include <cstdint>

#include "Core/sycl/opqc_sycl_messages.hpp"
#include "Core/sycl/opqc_sycl_sponge.hpp"
#include "Core/sycl/opqc_sycl_team.hpp"
#include "ML/DSA/math/mldsa_field.h"
#include "ML/DSA/scheme/mldsa_internal.hpp"
#include "ML/DSA/scheme/parameter_sets.hpp"
#include "ML/DSA/sycl/openpqc_mldsa_sycl.h"

namespace openpqc::mldsa::gpu {
namespace {

using openpqc::gpu::absorb;
using openpqc::gpu::absorb_and_pad;
using openpqc::gpu::buffer;
using openpqc::gpu::load64;
using openpqc::gpu::Messages;   // the messages of a call (Core/sycl/opqc_sycl_messages.hpp)
using openpqc::gpu::pad_and_permute;
using openpqc::gpu::SHAKE128_RATE_WORDS;
using openpqc::gpu::SHAKE256_RATE_WORDS;
using openpqc::gpu::store64;
using openpqc::gpu::Store16;
using openpqc::gpu::workspace;

constexpr unsigned HASH_GROUP = 128;   // work-group size of the hashing stages
constexpr unsigned TEAM = 32;          // work-items per operation in the arithmetic stages
constexpr unsigned TEAMS = 4;          // operations per work-group in the arithmetic stages
// Polynomials per pass of the NTT (transform): 2 was fastest on the RTX 3050 for every
// parameter set; 4 needs too many registers for the NTT in registers (ML/DSA/README.md)
#if defined(OPENPQC_MLDSA_SYCL_BATCH)    // for experiments
constexpr unsigned BATCH = OPENPQC_MLDSA_SYCL_BATCH;
#else
constexpr unsigned BATCH = 2;
#endif
constexpr unsigned COPY_LANES = 32;    // work-items per signature when copying it

// bytes per signature in the workspace: the signature size rounded up to whole words
template <class P>
inline constexpr std::size_t sig_stride = (Sizes<P>::sig + 7) / 8 * 8;

} // namespace

// The types of the members of the C API's context (opqc_sycl_mldsa, mldsa_sycl.cpp) are outside the
// anonymous namespace, so that a type with external linkage has no member of a type without
// (GCC: -Wsubobject-linkage)

// Device workspace: struct of arrays over the operations of one launch. A "slot" is
// one attempt of the signing loop (Sign) or one operation (Verify); there are as many
// slots as operations per launch. Between the stages, intermediate values wait here;
// the secret ones are zeroized at the end of every call (FIPS 204, Section 3.6.3; the
// sections each operation zeroizes: SIGN_SECTIONS and the others, below). What is public
// follows the CPU code (scheme/mldsa_internal.hpp): rho and A^, the rejection decisions
// and c~ of every attempt, z and h of the attempt that succeeds, and whether sk is well
// formed; the kernels branch on nothing else derived from secrets.
struct Workspace {
    // per operation
    std::uint8_t* seeds;       // 128 B: (rho, rho', K) of KeyGen                              secret
    std::uint8_t* coins;       // 32 B: xi or rnd from opqc_randombytes                         secret
    std::uint32_t* matrix;     // k l polynomials: A^                                           public
    std::uint32_t* secrets;    // l + 2k polynomials: s1 and s2 as bytes, s1^ (KeyGen); s1^, s2^, t0^ (Sign)  secret
    std::uint8_t* mu;          // 64 B: mu (Sign, Verify), zeroized after every call            public
    std::uint8_t* tr;          // 64 B: tr = H(pk) of a key (Verify)                            public
    std::uint8_t* rho_pp;      // 64 B: rho'' (Sign)                                            secret
    std::uint32_t* lists;      // 2 x max_batch: the unfinished signatures of this round and the next
    // per slot
    std::uint8_t* ybytes;      // l 32 c B: the ExpandMask output (Sign)                        secret
    std::uint32_t* scratch;    // l + k polynomials: y^ and w - cs2 (Sign); z^ and t1^ (Verify)  secret
    std::uint32_t* w;          // k polynomials: w (Sign); the hint h as k x 256 bits (Verify)  secret
    std::uint8_t* w1;          // w1Encode(w1)                                                  secret
    std::uint32_t* c;          // 1 polynomial: c = SampleInBall(c~)                            public
    std::uint8_t* sig;         // sig_stride B: the signature of the attempt (Sign)            secret
    std::uint32_t* flags;      // 2 words: result of the attempt (Sign); checks (Verify)        public
    // per operation
    std::uint32_t* bad_key;    // 4 B: 1 if s1 or s2 of the key is out of range (Sign)          public
    // per operation, only in a build with the pair-wise consistency test (keygen_pct)
    std::uint8_t* pct_zero;    // 32 B: zeros (rnd of the test's signatures, and its messages' offsets)  public
    std::uint8_t* pct_sig;     // sig_stride B: the test's signature                            secret
    std::int32_t* pct_status;  // 4 B: the test's result                                        public
    // per call
    std::uint8_t* ctx;         // 256 B: the context string                                     public
    std::uint32_t* count;      // signing: [0] signatures left for the next round, [1]          public
                               // signatures finished in the round, [2] signatures that reached
                               // the signing limit (Appendix C), [3] signatures whose key was
                               // refused; KeyGen's test: [0] failures, [1] passes
};

// Whether KeyGen tests the pair-wise consistency of every key pair it makes (keygen_pct): in FIPS 140-3 mode,
// since a module must test every key pair it generates (FIPS 140-3 IG 10.3.A), and in a test object that defines
// OPENPQC_MLDSA_KEYGEN_PCT itself (the white-box test test_mldsa_sycl_faults; outside FIPS mode the build gives
// that definition to no library)
#if defined(OPENPQC_MLDSA_KEYGEN_PCT) || defined(OPENPQC_FIPS140_3)
constexpr bool KEYGEN_PCT = true;
#else
constexpr bool KEYGEN_PCT = false;
#endif

// The scheduling of the signing loop (see sign, mldsa_internal.hpp). On the RTX 3050, these
// defaults were within 9 % of the best setting measured for every batch size from 8 to
// 4096 and every parameter set: about 512 attempts per round keep it busy without slowing
// the round down (ML/DSA/README.md).
struct Schedule {
    unsigned max_attempts = 16;  // attempts per signature and round, at most
    std::size_t fill = 512;      // attempts per round the device should have, at least
    // The bound of the loop (Appendix C, as NIST's errata correct it). The C API never changes
    // it; only a white-box test lowers it, to reach the end of the loop, as the CPU library's
    // tests do with sign_mu<P, MaxAttempts>.
    unsigned bound = max_signing_attempts;
};

struct SignStats {
    std::size_t rounds = 0, attempts = 0;
    std::size_t limit = 0;          // signatures that reached the signing limit (all zeros)
    std::size_t invalid_keys = 0;   // signatures whose key was refused (all zeros)
};

namespace {

// The launch helpers of Core/sycl/opqc_sycl_team.hpp with ML-DSA's shape: hashing
// stages in work-groups of HASH_GROUP, arithmetic stages with TEAMS teams of TEAM
// work-items per work-group and BATCH polynomials of 32-bit coefficients in local
// memory per team.
using Team = openpqc::gpu::Team<std::uint32_t, TEAM>;

template <class F>
void for_each_item(sycl::queue& q, std::size_t n, F f) {
    openpqc::gpu::for_each_item<HASH_GROUP>(q, n, f);
}

template <class F>
void for_each_team(sycl::queue& q, std::size_t n, F f) {
    openpqc::gpu::for_each_team<std::uint32_t, TEAM, TEAMS>(q, n, BATCH * MLDSA_N, f);
}

// The work of a stage, apart from its launch: f(i) for every i < n (Items, a hashing stage) or f(team) for n
// teams (Teams, an arithmetic stage). The stages that need nothing of each other hand theirs out as
// <stage>_work, so that they can be launched each on its own (launch) or several in one launch (together).
template <class F>
struct Items {
    std::size_t n;
    F f;
};
template <class F>
Items(std::size_t, F) -> Items<F>;
template <class F>
struct Teams {
    std::size_t n;
    F f;
};
template <class F>
Teams(std::size_t, F) -> Teams<F>;

template <class F>
void launch(sycl::queue& q, const Items<F>& work) {
    for_each_item(q, work.n, work.f);
}
template <class F>
void launch(sycl::queue& q, const Teams<F>& work) {
    for_each_team(q, work.n, work.f);
}

static_assert(TEAMS * TEAM == HASH_GROUP, "teams and single work-items share a launch in work-groups of one size");

constexpr std::size_t whole_groups(std::size_t n) { return (n + HASH_GROUP - 1) / HASH_GROUP * HASH_GROUP; }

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
    const std::size_t team_items = (teams.n + TEAMS - 1) / TEAMS * HASH_GROUP;
    openpqc::gpu::launch_command_group(q, [&](sycl::handler& h) {
        sycl::local_accessor<std::uint32_t, 1> local(sycl::range<1>(TEAMS * BATCH * MLDSA_N), h);
        h.parallel_for(sycl::nd_range<1>(team_items + (whole_groups(items.n) + ...), HASH_GROUP),
                       [=](sycl::nd_item<1> it) OPQC_KERNEL_INLINE {
                           const std::size_t i = it.get_global_id(0);
                           if (i < team_items) {
                               const unsigned t = static_cast<unsigned>(it.get_local_id(0)) / TEAM;
                               const std::size_t op = it.get_group(0) * TEAMS + t;
                               teams.f(Team{it, op < teams.n ? op : teams.n - 1,
                                            static_cast<unsigned>(it.get_local_id(0)) % TEAM, op < teams.n,
                                            &local[t * BATCH * MLDSA_N]});
                           } else {
                               item_of(i - team_items, items...);
                           }
                       });
    });
}

// OR and sum over the team, and the clearing of local memory before the kernel ends
inline std::uint32_t team_or(const Team& t, std::uint32_t value) {
    return openpqc::gpu::team_or(t, value);
}
inline std::uint32_t team_sum(const Team& t, std::uint32_t value) {
    return openpqc::gpu::team_sum(t, value);
}
inline void clear_local(const Team& t) {
    openpqc::gpu::clear_local<MLDSA_N>(t, BATCH);
}

// The sections of the workspace and their sizes in bytes per operation (or per slot); those of
// KeyGen's pair-wise consistency test are empty in a build without it
enum Section : unsigned { SEEDS, COINS, MATRIX, SECRETS, MU, TR, RHO_PP, LISTS, YBYTES, SCRATCH, W, W1, C, SIG,
                          FLAGS, BAD_KEY, PCT_ZERO, PCT_SIG, PCT_STATUS, SECTIONS };
template <class P>
constexpr std::array<std::size_t, SECTIONS> section_bytes() {
    using S = Sizes<P>;
    constexpr std::size_t poly = 4 * MLDSA_N, k = P::k, l = P::l, pct = KEYGEN_PCT ? 1 : 0;
    return {128,  32,           k * l * poly, (l + 2 * k) * poly, 64,       64,       64,                  8,
            l * S::z,           (l + k) * poly, k * poly,         S::w1,    poly,     sig_stride<P>,       8,
            4,    pct * 32,     pct * sig_stride<P>,              pct * 4};
}

// The sections that each operation zeroizes when it is done (bit i = section i): KeyGen those that
// hold secrets; signing those, mu, which is computed from the message (Algorithm 7, line 6) and
// may reveal it, as the CPU library destroys it after Sign, and the challenges c and the result
// flags of its attempts: the kernels may branch on them (the rejection decisions and c~ are public
// in the CPU code's leakage model), but they are intermediate values of Sign computed from mu and
// the key, and c of an attempt that was rejected is published nowhere (Section 3.6.3); verification
// every section it writes, but A^ (Section 3.6.3: its intermediate values may reveal its inputs,
// which some applications must keep confidential -- a signature used as a bearer token, a
// confidential message -- and A^, computed from the public key, may be kept). The context string,
// which signing and verification also write, is zeroized by sign_any and verify_any.
constexpr unsigned bit(Section s) { return 1u << s; }
constexpr unsigned SIGN_SECRETS = bit(SECRETS) | bit(RHO_PP) | bit(YBYTES) | bit(SCRATCH) | bit(W) | bit(W1) | bit(SIG);
constexpr unsigned SIGN_SECTIONS = SIGN_SECRETS | bit(MU) | bit(C) | bit(FLAGS);
constexpr unsigned VERIFY_SECTIONS = bit(TR) | bit(MU) | bit(SCRATCH) | bit(W) | bit(W1) | bit(C) | bit(FLAGS);
constexpr unsigned KEYGEN_SECRETS =   // with the test's signing and verification
        bit(SEEDS) | bit(SECRETS) | (KEYGEN_PCT ? SIGN_SECTIONS | VERIFY_SECTIONS | bit(PCT_SIG) : 0u);
constexpr unsigned SLOT_SECTIONS = bit(YBYTES) | bit(SCRATCH) | bit(W) | bit(W1) | bit(C) | bit(SIG) | bit(FLAGS);

// The context string, copied into the workspace by a kernel that receives it by value:
// the caller may reuse its memory as soon as the call returns (Core/sycl/opqc_sycl_messages.hpp)
using openpqc::gpu::put_context;

} // namespace
} // namespace openpqc::mldsa::gpu
