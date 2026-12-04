// Copyright (c) The OpenPQC project authors
// SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
//
// pct.hpp  --  SLH-DSA on SYCL devices: KeyGen's pair-wise consistency test
//
// Every new key pair signs the empty message and verifies the signature, with sign and verify of
// slhdsa_internal.hpp: what KeyGen runs after it in FIPS 140-3 mode (KEYGEN_PCT, workspace.hpp).
//
// Secrets: the test's signatures, zeroized with the workspace; the verdicts are public.
// Design:  ../README.md, "GPU backend (`sycl/`)".
#pragma once

#include <cstddef>
#include <cstdint>

#include "SLH/DSA/sycl/slhdsa_internal.hpp"

namespace openpqc::slhdsa::gpu {
namespace {

// The pair-wise consistency test of KeyGen (KEYGEN_PCT; FIPS 140-3 asks it of validated modules, as the CPU
// library does in FIPS 140-3 mode, scheme/slh_dsa.hpp): each of the n key pairs at pk and sk signs
// the empty message with the empty context string, the deterministic variant (M' = 0 || 0, Algorithm 22,
// line 8; Algorithm 19 with opt_rand = PK.seed), into pct_sig, and that signature must verify under pk
// (Algorithm 24 with Algorithm 20). Signing reads SK.seed, SK.prf, PK.seed and PK.root from sk, and
// verification PK.seed and PK.root from pk, so that the test covers every part of the key pair. The verdicts
// go to pct_status, set to "invalid" first, so that a verification that does not run fails the test, and the
// number of pairs that PASSED is added to pct_status[max_batch], which the caller has zeroed and compares with
// n: a count that does not run leaves no pass. team, group_most: as for verify.
template <class P>
void keygen_pct(sycl::queue& q, const Workspace& ws, std::size_t max_batch, const std::uint8_t* pk,
                const std::uint8_t* sk, std::size_t n, unsigned team, unsigned group_most) {
    // no byte of msg is read (every message is empty); it only has to be device memory
    const MessageForm empty{{ws.pct_sig, nullptr, 0, core::UNCHECKED_LENGTH, true, 0}, 0, 0, false};
    sign<P>(q, ws, ws.pct_sig, secret_keys<P>(sk, false), empty, nullptr, n);
    q.fill(ws.pct_status, std::int32_t{OPENPQC_ERR_INVALID_SIGNATURE}, n);
    verify<P>(q, ws, ws.pct_sig, public_keys<P>(pk, false), empty, ws.pct_status, n, team, group_most);
    const std::int32_t* verdicts = ws.pct_status;
    auto* passes = reinterpret_cast<std::uint32_t*>(ws.pct_status + max_batch);
    for_each_item(q, n, [=](std::size_t op) OPQC_KERNEL_INLINE {
        if (verdicts[op] == 0) {   // the count: an atomic add in device memory
            sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>(*passes)
                    .fetch_add(1u);
        }
    });
}

} // namespace
} // namespace openpqc::slhdsa::gpu
