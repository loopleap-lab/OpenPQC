// Copyright (c) The OpenPQC project authors
// SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
//
// pct.hpp  --  ML-DSA on SYCL devices: KeyGen's pair-wise consistency test
//
// A signature under every new key and its verification, with sign and verify of mldsa_internal.hpp, and
// the zeroization of the key pairs that fail: what KeyGen runs after it in FIPS 140-3 mode (KEYGEN_PCT,
// workspace.hpp).
//
// Secrets: the test's signatures, zeroized with the workspace; the verdicts are public.
// Design:  ../README.md, "GPU backend".
#pragma once

#include <cstddef>
#include <cstdint>

#include "ML/DSA/sycl/mldsa_internal.hpp"

namespace openpqc::mldsa::gpu {
namespace {

// KeyGen's pair-wise consistency test, after it: pk and sk of every operation whose test
// failed (pct_status != 0) are overwritten with zeros; the failures are counted in count[0] and
// the passes in count[1], so that the caller sees whether this kernel ran for every operation
// (the two add up to n). COPY_LANES work-items per operation.
template <class P>
void discard_failed_pairs(sycl::queue& q, const Workspace& ws, std::uint8_t* pk_base, std::uint8_t* sk_base,
                          std::size_t n) {
    using S = Sizes<P>;
    const Workspace w = ws;
    for_each_item(q, n * COPY_LANES, [=](std::size_t t) {
        const std::size_t op = t / COPY_LANES;
        const unsigned lane = static_cast<unsigned>(t % COPY_LANES);
        if (w.pct_status[op] == 0) {
            if (lane == 0) count_up(w.count[1]);
            return;
        }
        std::uint8_t* pk = pk_base + op * S::pk;
        std::uint8_t* sk = sk_base + op * S::sk;
        for (std::size_t i = lane; i < S::pk; i += COPY_LANES) pk[i] = 0;
        for (std::size_t i = lane; i < S::sk; i += COPY_LANES) sk[i] = 0;
        if (lane == 0) count_up(w.count[0]);
    });
}

// The pair-wise consistency test of KeyGen (KEYGEN_PCT; FIPS 140-3 asks it of validated modules,
// as the CPU library does in FIPS 140-3 mode, scheme/ml_dsa.hpp): each of
// the n key pairs at pk and sk signs the empty message, with the empty context string and
// rnd = 0 (M' = 0 || 0, Algorithm 2, line 10; Algorithm 7), and the signature must verify
// under its public key (Algorithm 3). Signing reads tr from sk and verification computes it
// from pk, so the test covers every part of the key pair. The status entries are set to
// "invalid" before verification, so that a verification that does not run fails the test. The
// pk and sk of every pair that fails are overwritten with zeros, and their number is added to
// `failures`. Unless the counts of failures and passes add up to n (discard_failed_pairs did not
// run for every pair, or its counts could not be read back), no pair of the chunk counts as
// tested: all n pairs are overwritten with zeros and counted as failures. Returns the largest
// number of slots signing used, for the zeroization after the chunk. Waits (signing, the copy of
// the counts, and the zeroization of a whole chunk); a context that fails stops it. The verification takes the
// launches of a call of n signatures on the context (shape).
template <class P>
std::size_t keygen_pct(openpqc::gpu::ContextQueue& q, const Workspace& ws, const Schedule& schedule,
                       std::size_t max_slots, std::uint8_t* pk, std::uint8_t* sk, std::size_t n, std::size_t& failures,
                       LaunchShape shape) {
    using S = Sizes<P>;
    // the empty messages: n + 1 offsets of 0 (pct_zero has 32 bytes per operation, at least 8 (n + 1))
    const Messages empty{ws.pct_zero, reinterpret_cast<const std::uint64_t*>(ws.pct_zero), 0};
    SignStats stats;
    const std::size_t slots = sign<P, true>(q, ws, schedule, max_slots, stats, ws.pct_sig, sk, 1, empty, nullptr,
                                            ws.pct_zero, ws.pct_status, n);
    if (q.failed()) return slots;
    q.fill(ws.pct_status, std::int32_t{OPENPQC_ERR_INVALID_SIGNATURE}, n);
    verify<P, true>(q, ws, ws.pct_sig, empty, nullptr, pk, 1, ws.pct_status, n, shape);
    q.memset(ws.count, 0, 2 * sizeof(std::uint32_t));
    discard_failed_pairs<P>(q, ws, pk, sk, n);
    std::uint32_t counts[2] = {0, 0};   // failures, passes
    if (openpqc::gpu::copy(q, counts, ws.count, sizeof counts, true) != 0) counts[0] = counts[1] = 0;
    if (static_cast<std::size_t>(counts[0]) + counts[1] == n) {
        failures += counts[0];
    } else {
        q.memset(pk, 0, S::pk * n);
        q.memset(sk, 0, S::sk * n).wait();
        failures += n;
    }
    return slots;
}

} // namespace
} // namespace openpqc::mldsa::gpu
