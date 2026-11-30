// Copyright (c) The OpenPQC project authors
// SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
//
// mldsa_internal.hpp  --  ML-DSA's internal algorithms on SYCL devices (FIPS 204, Section 6: Algorithms 6 to 8)
//
// keygen, sign and verify: each algorithm as the sequence of its stages (keygen.hpp, sign.hpp, verify.hpp),
// and for Sign the loop over rounds of attempts, several attempts of a signature at once. Read these first,
// next to the CPU library's scheme/mldsa_internal.hpp. In a build with OPENPQC_PERF_EXPERIMENTS they also
// launch the variants of experiments.hpp.
//
// Secrets: as in the stages; the counters of a round that the host reads back are public.
// Design:  ../README.md, "GPU backend".
#pragma once

#include <cstddef>
#include <cstdint>

#include "Core/sycl/opqc_sycl_context.hpp"
#include "ML/DSA/sycl/verify.hpp"
#if defined(OPENPQC_MLDSA_SYCL_EXPERIMENTS)
#include "ML/DSA/sycl/experiments.hpp"
#endif

namespace openpqc::mldsa::gpu {
namespace {

// The variant of a call to one of the three, of a build with OPENPQC_PERF_EXPERIMENTS (experiments.hpp):
// `kinds`, a sum of TOGETHER and IN_STEP, 0 for the library's kernels and in every other build; the bytes of
// H's output that sample_in_ball_in_step may take (fewer than 128 in tests only); the work-items that the
// device holds at once (experiment::shares); and the sizes of a launch from which the hints and c are taken in
// step (experiment::steps). Create's self-test sets the last three to what makes its small calls launch each kind
// of kernel (self_test); nothing else changes them.
struct Variant {
    unsigned kinds = 0;
    unsigned ball_bytes = 128;
    std::size_t device_items = 0;
#if defined(OPENPQC_MLDSA_SYCL_EXPERIMENTS)
    std::size_t hints_from = experiment::HINTS_IN_STEP_FROM, ball_from = experiment::BALL_IN_STEP_FROM;
#endif
};

template <class P>
void keygen(sycl::queue& q, const Workspace& ws, std::uint8_t* pk, std::uint8_t* sk, const std::uint8_t* xi,
            std::size_t n, [[maybe_unused]] Variant variant = {}) {
    keygen_seed<P>(q, ws, xi, n);                      // (rho, rho', K)
#if defined(OPENPQC_MLDSA_SYCL_EXPERIMENTS)
    if ((variant.kinds & experiment::TOGETHER) != 0 && experiment::shares(n, variant.device_items)) {
        // A^ needs rho, s1 and s2 need rho'
        experiment::together(q, expand_a_work<P>(ws.seeds, 128, ws.matrix, n), expand_s_work<P>(ws, n));
    } else
#endif
    {
        expand_a<P>(q, ws.seeds, 128, ws.matrix, n);   // A^
        expand_s<P>(q, ws, n);                         // s1, s2
    }
    keygen_arith<P>(q, ws, pk, sk, n);                 // t1, t0; pk, and sk except tr
    hash_pk<P>(q, pk, sk + 64, Sizes<P>::sk, n);      // tr
}

// The number of attempts per unfinished signature in a round (first < schedule.bound: a
// signature that has made them all is done, round_counters)
inline unsigned attempts_per_round(const Schedule& schedule, std::size_t unfinished, std::size_t max_slots,
                                   unsigned first) {
    std::size_t a = schedule.fill / unfinished;
    a = std::min<std::size_t>(a, schedule.max_attempts);
    a = std::min<std::size_t>(a, max_slots / unfinished);
    a = std::min<std::size_t>(a, schedule.bound - first);
    return static_cast<unsigned>(std::max<std::size_t>(a, 1));
}

// Called after every stage of signing with the stage's name: the profiler
// (bench/gpu/profile_mldsa_stages_sycl.cpp) waits for the stage there and takes the time
struct NoProbe {
    void operator()(const char*) const {}
};

// The counters of a round (Workspace::count: [0] signatures that go on, [1] signatures
// finished, [2] signatures at the signing limit, [3] signatures whose key was refused), and
// whether they are those that a complete round of `unfinished` signatures leaves: each of them
// finished or goes on, and none goes on after the last attempt that Appendix C allows (`last`)
using Counters = std::uint32_t[4];
inline bool complete_round(const Counters& counts, std::size_t unfinished, bool last) {
    return std::size_t{counts[0]} + counts[1] == unfinished && (!last || counts[0] == 0);
}

// Reads the counters of a round back, which waits for the round (the queue is in order), and
// returns whether the signing loop may go on. On a context's queue (Core's ContextQueue) the
// copy reports the device errors that its wait finds (Core's copy: -2), and the loop stops as
// soon as the context has failed, now or before: what was read may then be stale (under
// AdaptiveCpp a copy that fails leaves the host's counters as they were, and a loop that went on
// with them never ended). Counters that a complete round does not leave fail the context too: a
// stage did not run as it was queued. The call then returns -2 (chunked), and the workspace is
// zeroized. On a plain queue, as the stage profiler (bench/gpu/profile_mldsa_stages_sycl.cpp)
// runs the stages, such counters throw, as does a device error that DPC++ reports at the wait.
template <class Queue>
bool round_counters(Queue& q, Counters& counts, const std::uint32_t* device, std::size_t unfinished, bool last) {
    if constexpr (std::is_base_of_v<openpqc::gpu::ContextQueue, Queue>) {
        if (openpqc::gpu::copy(q, counts, device, sizeof counts, true) != 0) return false;
        if (complete_round(counts, unfinished, last)) return true;
        q.fail("ML-DSA signing: the counters of a round are not those of a complete round (a stage did not run)");
        return false;
    } else {
        q.memcpy(counts, device, sizeof counts).wait();
        if (!complete_round(counts, unfinished, last))
            throw std::runtime_error("ML-DSA signing: the counters of a round are not those of a complete round");
        return true;
    }
}

// Signs n messages (Message) or message representatives mu; returns the largest number
// of slots a round used. Waits for the end of every round. sk holds n secret keys
// (key_step 1) or one key for all signatures (key_step 0): then A^, s1^, s2^ and t0^ are
// computed once. Stops after the round in which the context failed (round_counters); the
// call's result is then -2.
//
// The signing loop (Algorithm 7, lines 10-32) makes a random number of attempts -- 4.36,
// 5.14 and 3.91 on average for ML-DSA-44, -65 and -87 (FIPS 204, Table 1, as corrected by
// NIST's errata) -- different for every signature, and at most max_signing_attempts. Here
// it runs in rounds. A round makes s attempts of every unfinished signature at once
// (attempts first .. first + s - 1, each in a "slot"); then every signature takes the first
// of its attempts that succeeded, which is the one the sequential loop returns, and the
// others go on to the next round. s grows as signatures finish, so that the last rounds
// still give the device enough work (attempts_per_round, opqc_sycl_mldsa_set_speculation);
// the signatures do not depend on it.
template <class P, bool Message, class Queue, class Probe = NoProbe>
std::size_t sign(Queue& q, const Workspace& ws, const Schedule& schedule, std::size_t max_slots, SignStats& stats,
                 std::uint8_t* sig, const std::uint8_t* sk, std::size_t key_step, Messages msgs,
                 const std::uint8_t* mu, const std::uint8_t* rnd, std::int32_t* status, std::size_t n,
                 Probe probe = {}, [[maybe_unused]] Variant variant = {}) {
    using S = Sizes<P>;
    const std::size_t keys = key_step ? n : 1;
    std::uint32_t* list = ws.lists;
    std::uint32_t* next = ws.lists + max_slots;
    sycl::queue& base = q;   // the launch helpers of workspace.hpp (ADL would also find Core's for a ContextQueue)
#if defined(OPENPQC_MLDSA_SYCL_EXPERIMENTS)
    if ((variant.kinds & experiment::TOGETHER) != 0 && experiment::shares(n, variant.device_items)) {
        // mu and rho'' need the key and the message, A^ and the NTTs the key
        experiment::together(base, sign_setup_work<P>(ws, sk, keys),
                             sign_prepare_work<P, Message>(ws, sk, key_step, msgs, mu, rnd, n),
                             expand_a_work<P>(sk, S::sk, ws.matrix, keys));
    } else
#endif
    {
        sign_prepare<P, Message>(q, ws, sk, key_step, msgs, mu, rnd, n);   // mu, rho''
        probe(Message ? "mu + rho''" : "rho''");
        expand_a<P>(q, sk, S::sk, ws.matrix, keys);              // A^
        probe("ExpandA");
        sign_setup<P>(q, ws, sk, keys);                          // s1^, s2^, t0^
    }
    for_each_item(base, n, [=](std::size_t i) { list[i] = static_cast<std::uint32_t>(i); });
    q.memset(ws.count, 0, sizeof(Counters));
    probe("NTT of s1 s2 t0");

    std::size_t unfinished = n, slots_max = 0;
    unsigned first = 0;                       // the first attempt of the round
    Counters counts = {0, 0, 0, 0};           // Workspace::count after the round
    while (unfinished > 0) {
        const unsigned spec = attempts_per_round(schedule, unfinished, max_slots, first);
        const std::size_t slots = unfinished * spec;
        expand_mask<P>(q, ws, list, spec, first, slots);
        probe("ExpandMask");
        sign_commit<P>(q, ws, list, spec, key_step, slots);
        probe("w = A y");
#if defined(OPENPQC_MLDSA_SYCL_EXPERIMENTS)
        if ((experiment::steps(variant.kinds, slots, variant.hints_from, variant.ball_from) & STEP_BALL) != 0)
            sign_challenge<P, true>(q, ws, list, spec, slots, variant.ball_bytes);
        else
#endif
            sign_challenge<P>(q, ws, list, spec, slots);
        probe("c~ + SampleInBall");
        sign_respond<P>(q, ws, list, spec, key_step, slots);
        probe("z r0 ct0 h");
        q.memset(ws.count, 0, 2 * sizeof(std::uint32_t));   // count[0] and count[1]
        sign_select<P>(q, ws, list, next, spec, first, schedule.bound, key_step, unfinished, sig, status);
        const bool go_on = round_counters(q, counts, ws.count, unfinished, first + spec >= schedule.bound);
        probe("select");
        stats.rounds++;
        stats.attempts += slots;
        slots_max = std::max(slots_max, slots);
        if (!go_on) return slots_max;
        first += spec;
        unfinished = counts[0];
        std::swap(list, next);
    }
    stats.limit += counts[2];
    stats.invalid_keys += counts[3];
    return slots_max;
}

// Verifies n signatures; pk holds n public keys (key_step 1) or one key for all (key_step 0):
// then tr and A^ are computed once
template <class P, bool Message>
void verify(sycl::queue& q, const Workspace& ws, const std::uint8_t* sig, Messages msgs, const std::uint8_t* mu,
            const std::uint8_t* pk, std::size_t key_step, std::int32_t* status, std::size_t n,
            [[maybe_unused]] Variant variant = {}) {
    using S = Sizes<P>;
    const std::size_t keys = key_step ? n : 1;
#if defined(OPENPQC_MLDSA_SYCL_EXPERIMENTS)
    const unsigned in_step = experiment::steps(variant.kinds, n, variant.hints_from, variant.ball_from);
    // The hints share the first launch only if they are unpacked in step, or in a launch too small for that:
    // in work-items of their own the scheme's loops took a warp longer than tr, and Verify of 32 to 2048
    // signatures then ran at 0.83 to 0.99 of the library's rate
    const bool shared = (variant.kinds & experiment::TOGETHER) != 0 && experiment::shares(n, variant.device_items) &&
                        ((in_step & STEP_HINTS) != 0 || n < variant.hints_from);
    if (shared || in_step != 0) {
        const auto with = [&]<unsigned InStep>(std::integral_constant<unsigned, InStep>) {
            experiment::verify<P, Message, InStep>(q, ws, sig, msgs, mu, pk, key_step, status, n, shared,
                                                   variant.ball_bytes);
        };
        switch (in_step) {
        case 0: with(std::integral_constant<unsigned, 0>{}); break;
        case STEP_HINTS: with(std::integral_constant<unsigned, STEP_HINTS>{}); break;
        default: with(std::integral_constant<unsigned, STEP_HINTS | STEP_BALL>{}); break;
        }
        return;
    }
#endif
    if constexpr (Message) hash_pk<P>(q, pk, ws.tr, 64, keys);       // tr
    verify_prepare<P, Message>(q, ws, sig, msgs, mu, key_step, n);   // mu, h, c
    expand_a<P>(q, pk, S::pk, ws.matrix, keys);                      // A^
    verify_arith<P>(q, ws, sig, pk, key_step, n);                    // w1'
    verify_final<P>(q, ws, sig, status, n);                          // c~' and the result
}

} // namespace
} // namespace openpqc::mldsa::gpu
