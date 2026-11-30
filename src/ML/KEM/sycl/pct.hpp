// Copyright (c) The OpenPQC project authors
// SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
//
// pct.hpp  --  ML-KEM on SYCL devices: KeyGen's pair-wise consistency test (FIPS 203, Section 7.1)
//
// Encaps and Decaps of a random m for every key pair of a launch, and the verdicts, with the operations of
// mlkem_internal.hpp: what KeyGen runs after it in FIPS 140-3 mode (KEYGEN_PCT, workspace.hpp).
//
// Secrets: K and K' of the test, compared without a branch on their bytes; the verdicts are public.
// Design:  ../README.md, "GPU backend (`sycl/`)".
#pragma once

#include <cstddef>
#include <cstdint>

#include "ML/KEM/openpqc_mlkem.h"
#include "ML/KEM/sycl/mlkem_internal.hpp"

namespace openpqc::mlkem::gpu {
namespace {

// The pair-wise consistency check of FIPS 203, Section 7.1, item 4, of the n key pairs at ek and dk, with the
// random values m (32 bytes per pair): (K, c) <- Encaps_internal(ek, m), K' <- Decaps_internal(dk, c), and the
// pair passes only if K == K'. The device's Encaps and Decaps also make the checks of Sections 7.2 and 7.3, and a
// pair whose ek or dk fails one fails the test (its K or K' is zeros then, and its status not 0). The
// ciphertexts, both keys and the statuses stay in the workspace (pct_ct; pct_k and pct_status in two halves of n
// operations each, so that the zeroization of n operations' sections after the launch reaches all of them), the
// verdicts go to pct_status, and the number of pairs that PASSED is added to pct_passes, which the caller has
// zeroed and compares with n. Every value the verdict reads is set to a failure first (both statuses to
// OPENPQC_ERR_PCT, K to 0x00 bytes and K' to 0xFF bytes), so that a pair passes only if every kernel of the
// test ran for it: a kernel that never runs (a device that drops work without an error) leaves a failure, never
// a pass. Whether a pair passed is public; K and K' are compared without a branch on their bytes.
template <class P>
void keygen_pct(sycl::queue& q, const Workspace& ws, const std::uint8_t* ek, const std::uint8_t* dk,
                const std::uint8_t* m, std::size_t n) {
    q.fill(ws.pct_status, std::int32_t{OPENPQC_ERR_PCT}, 2 * n);
    q.memset(ws.pct_k, 0x00, 32 * n);
    q.memset(ws.pct_k + 32 * n, 0xFF, 32 * n);
    encaps<P>(q, ws, ws.pct_ct, ws.pct_k, ek, m, ws.pct_status, n);                 // K, c
    decaps<P>(q, ws, ws.pct_k + 32 * n, ws.pct_ct, dk, ws.pct_status + n, n);      // K'
    const Workspace w = ws;
    for_each_item(q, n, [=](std::size_t op) {
        const std::uint8_t* K = w.pct_k + op * 32;
        const std::uint8_t* K_prime = w.pct_k + (n + op) * 32;
        std::uint32_t diff = 0;
#pragma unroll
        for (unsigned i = 0; i < 32; i++) diff |= static_cast<std::uint32_t>(K[i] ^ K_prime[i]);
        const bool passed = diff == 0 && w.pct_status[op] == 0 && w.pct_status[n + op] == 0;
        w.pct_status[op] = passed ? 0 : std::int32_t{OPENPQC_ERR_PCT};
        if (passed) {   // the count: an atomic add in device memory
            sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>(w.pct_passes[0])
                    .fetch_add(1u);
        }
    });
}

} // namespace
} // namespace openpqc::mlkem::gpu
