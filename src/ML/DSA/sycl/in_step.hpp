// Copyright (c) The OpenPQC project authors
// SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
//
// in_step.hpp  --  ML-DSA on SYCL devices: SampleInBall and HintBitUnpack in the same number of passes for every input, for
// the kernels of the experiment IN_STEP (sampling.hpp and verify.hpp, in a build with OPENPQC_PERF_EXPERIMENTS)
//
// A warp runs a loop at full speed only while all its work-items are in it. The scheme's functions
// (mldsa_sample_in_ball, mldsa_hint_bit_unpack) have loops whose lengths depend on the data: the work-items of a
// warp leave them at different times, and the warp then runs what follows once for each. They also keep their
// result in device memory while they build it, one load or store at a time. The two here make the same passes
// whatever the input and build their result in registers; tests/gpu/test_mldsa_sycl_in_step.cpp compares them
// with the scheme's functions on the host.
#pragma once

#include <cstdint>

#include "Core/sycl/opqc_sycl_sponge.hpp"
#include "ML/DSA/math/mldsa_field.h"
#include "ML/DSA/math/mldsa_sample.h"

namespace openpqc::mldsa::gpu {

// c <- SampleInBall(c~) (FIPS 204, Algorithm 29) for tau = Tau and a c~ of SeedBytes bytes, with c as two sets of
// positions while it is built: the nonzero coefficients, and those of them that are -1. Every pass takes one byte
// of H's output, which is the next j or is rejected (lines 7-10); `bytes` passes, at most the 128 bytes of H's
// first block that follow the signs. A c~ whose Tau coefficients need more bytes than that takes the scheme's
// function from the start: with 128 bytes none is expected, ever (at least 0.76 of the bytes are taken, and Tau
// <= 60); the tests give fewer. Returns whether c is from the passes.
template <unsigned Tau, unsigned SeedBytes>
__attribute__((always_inline)) inline bool sample_in_ball_in_step(std::uint32_t* c, const std::uint8_t* c_tilde,
                                                                  unsigned bytes) {
    static_assert(SeedBytes % 8 == 0 && Tau < 64, "c~ is whole words; the signs and every i are in one word");
    using openpqc::gpu::SHAKE256_RATE_WORDS;
    std::uint64_t s[25];
    openpqc::gpu::absorb<SHAKE256_RATE_WORDS, SeedBytes / 8>(s, [&](unsigned i) {                 // lines 2, 3
        std::uint64_t word = 0;   // byte by byte: the c~ of a signature in the caller's buffer is at any address
#pragma unroll
        for (unsigned b = 0; b < 8; b++) word |= static_cast<std::uint64_t>(c_tilde[8 * i + b]) << (8 * b);
        return word;
    });
    openpqc::gpu::pad_and_permute<SHAKE256_RATE_WORDS, SeedBytes / 8>(s, 0, 0, OPQC_SHAKE_SUFFIX);
    const std::uint64_t signs = s[0];                                                             // 4, 5
    std::uint64_t nonzero[4] = {0, 0, 0, 0}, minus[4] = {0, 0, 0, 0};                             // 1
    unsigned i = MLDSA_N - Tau;   // the next coefficient (6): in the last word of the sets, since Tau < 64
    for (unsigned word = 1; word < SHAKE256_RATE_WORDS; word++) {
        std::uint64_t rest = s[word];
#pragma unroll
        for (unsigned b = 0; b < 8; b++, rest >>= 8) {
            const unsigned j = static_cast<unsigned>(rest) & 0xFF;                                // 7, 9
            const bool take = 8 * (word - 1) + b < bytes && i < MLDSA_N && j <= i;                // 8
            const std::uint64_t at_i = take ? std::uint64_t{1} << (i % 64) : 0;
            std::uint64_t nonzero_j = 0, minus_j = 0;
#pragma unroll
            for (unsigned w = 0; w < 4; w++) {
                const std::uint64_t at_j = j / 64 == w ? std::uint64_t{1} << (j % 64) : 0;
                nonzero_j |= nonzero[w] & at_j;
                minus_j |= minus[w] & at_j;
            }
            nonzero[3] = (nonzero[3] & ~at_i) | (nonzero_j != 0 ? at_i : 0);                      // 11: c[i] = c[j]
            minus[3] = (minus[3] & ~at_i) | (minus_j != 0 ? at_i : 0);
            const bool h = ((signs >> (i + Tau - MLDSA_N)) & 1) != 0;   // i = 256 once finished: bit Tau, unused
#pragma unroll
            for (unsigned w = 0; w < 4; w++) {                                                    // 12: c[j] = (-1)^h
                const std::uint64_t at_j = take && j / 64 == w ? std::uint64_t{1} << (j % 64) : 0;
                nonzero[w] |= at_j;
                minus[w] = (minus[w] & ~at_j) | (h ? at_j : 0);
            }
            i += take ? 1u : 0u;
        }
    }
    if (i < MLDSA_N) {
        mldsa_sample_in_ball(c, c_tilde, SeedBytes, Tau);
        return false;
    }
    for (unsigned x = 0; x < MLDSA_N; x++) {
        const bool set = ((nonzero[x / 64] >> (x % 64)) & 1) != 0, negative = ((minus[x / 64] >> (x % 64)) & 1) != 0;
        c[x] = set ? (negative ? MLDSA_Q - 1 : 1) : 0;
    }
    return true;
}

// HintBitUnpack (FIPS 204, Algorithm 21) for the hints y of a signature, K polynomials and omega = Omega: its
// checks, with the result 1 for h = bottom, and h as K x 256 bits at `bits`, 8-byte aligned (bit j of polynomial
// i is bit j % 64 of word 4 i + j / 64). Every polynomial passes over all Omega positions and takes those from
// the count before it up to its own; a polynomial's bits are stored once. Unlike the scheme's function it goes
// on after a failed check, with positions that stay inside y: the bits it then stores belong to a signature
// that is refused.
template <unsigned K, unsigned Omega>
__attribute__((always_inline)) inline unsigned hints_in_step(std::uint8_t* bits, const std::uint8_t* y) {
    std::uint8_t value[Omega];
#pragma unroll
    for (unsigned index = 0; index < Omega; index++) value[index] = y[index];
    unsigned bad = 0, first = 0;   // first: Index of Algorithm 21 before the polynomial
    for (unsigned i = 0; i < K; i++) {
        const unsigned end = y[Omega + i];
        bad |= end < first || end > Omega ? 1u : 0u;                                              // line 4
        std::uint64_t set[4] = {0, 0, 0, 0};
#pragma unroll
        for (unsigned index = 0; index < Omega; index++) {                                        // 7, for all of y
            const bool mine = first <= index && index < end;
            const unsigned v = value[index];
            if (index > 0) bad |= mine && index > first && value[index - 1] >= v ? 1u : 0u;       // 8-9
#pragma unroll
            for (unsigned w = 0; w < 4; w++) set[w] |= mine && v / 64 == w ? std::uint64_t{1} << (v % 64) : 0;   // 12
        }
#pragma unroll
        for (unsigned w = 0; w < 4; w++) openpqc::gpu::store64(bits + 8 * (4 * i + w), set[w]);
        first = end;
    }
#pragma unroll
    for (unsigned index = 0; index < Omega; index++) bad |= index >= first && value[index] != 0 ? 1u : 0u;   // 16-17
    return bad;
}

} // namespace openpqc::mldsa::gpu
