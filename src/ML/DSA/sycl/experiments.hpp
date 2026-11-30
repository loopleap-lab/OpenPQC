// Copyright (c) The OpenPQC project authors
// SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
//
// experiments.hpp  --  ML-DSA on SYCL devices: launch variants (builds with OPENPQC_PERF_EXPERIMENTS only)
//
// TOGETHER: stages that need nothing of each other in one launch (together). IN_STEP: the hints and the
// challenge in the same passes for every input (in_step.hpp). The operations of mldsa_internal.hpp launch
// them for a context that has been given a variant (opqc_sycl_mldsa_set_experiment); an ordinary build
// does not include this file.
//
// Secrets: those of the stages they rearrange.
// Design:  ../README.md, "GPU backend".
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

#include "ML/DSA/sycl/verify.hpp"

namespace openpqc::mldsa::gpu {
namespace {

// Other kernels for the same bytes, in a build with OPENPQC_PERF_EXPERIMENTS: a sum of the two below, chosen
// per context with opqc_sycl_mldsa_set_experiment. TOGETHER: stages that need nothing of each other share a
// launch (together), each kind of work in work-groups of its own, since a warp that held two kinds would run
// them one after the other:
//   KeyGen   H(xi) | ExpandA with ExpandS | arithmetic | tr                              4 launches for 5
//   Verify   tr with ExpandA and with the hints and c | arithmetic with mu | c~'        3 for 5 (with the
//            hints in step, or for fewer than 4 signatures)
//   Sign     mu and rho'' with ExpandA and with the NTTs of the key | the first list     2 for 4, before the
//            rounds, which are a chain of stages and keep their launches
// IN_STEP: Verify unpacks the hints, and Verify and Sign's rounds sample c, with the functions of
// ML/DSA/sycl/in_step.hpp. Both by the size of the launch (shares, steps). KeyGen's pair-wise consistency test
// keeps the library's kernels (keygen_pct).
namespace experiment {

constexpr unsigned TOGETHER = 1, IN_STEP = 2, ALL = 3;

// TOGETHER: a launch is shared while the call is small. The stages of a call of few operations are over when
// their longest work-item is, and a shared launch waits for the longest of its stages only; a call that fills
// the device runs as many work-items as fit at a time whatever the launches are, and a kernel that holds two
// kinds of work needs the registers of both. device_items: the work-items the device holds at once, taken as
// 1024 for each compute unit; an arithmetic stage has TEAM for each operation. The bound is where the gain
// ended on an RTX 2080 SUPER (46 compute units) for the three parameter sets: KeyGen's shared launch gained up
// to 512 operations and lost up to 12 % from 1024 on; Verify's first gained 1 to 9 % more up to 4096 signatures
// in one context, and lost up to 20 % there when two contexts took turns.
constexpr bool shares(std::size_t n, std::size_t device_items) { return 2 * TEAM * n <= device_items; }

// IN_STEP: the kernels of a launch of so many work-items (STEP_HINTS, STEP_BALL). The two functions make more
// passes than the scheme's, whose loops cost little while few work-items share a warp: each from the size at
// which the two took the same time on that card, for the three parameter sets (the hints 3 to 4; c 32 to 64).
constexpr std::size_t HINTS_IN_STEP_FROM = 4, BALL_IN_STEP_FROM = 48;
constexpr unsigned steps(unsigned kinds, std::size_t work_items, std::size_t hints_from = HINTS_IN_STEP_FROM,
                         std::size_t ball_from = BALL_IN_STEP_FROM) {
    if ((kinds & IN_STEP) == 0) return 0;
    return (work_items >= hints_from ? STEP_HINTS : 0) | (work_items >= ball_from ? STEP_BALL : 0);
}

static_assert(TEAMS * TEAM == HASH_GROUP, "teams and single work-items share a launch in work-groups of one size");

constexpr std::size_t whole_groups(std::size_t n) { return (n + HASH_GROUP - 1) / HASH_GROUP * HASH_GROUP; }

// The work of work-item i of a launch that holds several kinds of Items, each from a work-group boundary on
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

// Verify with a variant: the stages of verify (mldsa_internal.hpp) with the kernels of InStep (STEP_HINTS, STEP_BALL),
// for `shared` in three launches
template <class P, bool Message, unsigned InStep>
void verify(sycl::queue& q, const Workspace& ws, const std::uint8_t* sig, Messages msgs, const std::uint8_t* mu,
            const std::uint8_t* pk, std::size_t key_step, std::int32_t* status, std::size_t n, bool shared,
            unsigned ball_bytes) {
    using S = Sizes<P>;
    const std::size_t keys = key_step ? n : 1;
    const auto matrix = expand_a_work<P>(pk, S::pk, ws.matrix, keys);
    if (shared) {
        // tr and A^ need the key, the hints and c the signature; mu needs tr, and the arithmetic no mu
        const auto hints =
                verify_prepare_work<P, Message, false, true, InStep>(ws, sig, msgs, mu, key_step, n, ball_bytes);
        const auto representative = verify_prepare_work<P, Message, true, false>(ws, sig, msgs, mu, key_step, n);
        if constexpr (Message) together(q, hash_pk_work<P>(pk, ws.tr, 64, keys), matrix, hints);
        else together(q, matrix, hints);
        together(q, verify_arith_work<P>(ws, sig, pk, key_step, n), representative);
    } else {
        if constexpr (Message) hash_pk<P>(q, pk, ws.tr, 64, keys);
        launch(q, verify_prepare_work<P, Message, true, true, InStep>(ws, sig, msgs, mu, key_step, n, ball_bytes));
        launch(q, matrix);
        verify_arith<P>(q, ws, sig, pk, key_step, n);
    }
    verify_final<P>(q, ws, sig, status, n);   // c~' and the result
}

// The variant that the contexts created from now on start with: the library's kernels, unless a test program
// has given another to opqc_sycl_mldsa_testing_set_initial_experiment, so that all its contexts run on a variant,
// the self-test of create included.
std::atomic<unsigned> initial_experiment{0};

// The variants that a context takes: both on a GPU, whatever its vendor; none on any other device. Stages that
// share a launch keep a GPU busy that the library's launches leave idle; on the one CPU device measured,
// AdaptiveCpp's OpenMP host device, they made calls of 512 operations up to 10 % slower. The in-step functions
// keep the work-items of a warp together; a CPU device has no warps, and they do more work for every input: it
// gave the same bytes with them up to 8 % later, and with both variants Verify of 512 signatures took 1.15 to
// 1.39 times the library's time.
constexpr unsigned taken_on(bool gpu) { return gpu ? ALL : 0u; }
// Whether the contexts created from now on take the variants on a device that is no GPU too: not unless a
// program that measures the variants, or tests them, has said so (opqc_sycl_mldsa_testing_set_any_device).
std::atomic<bool> any_device{false};

} // namespace experiment

} // namespace
} // namespace openpqc::mldsa::gpu
