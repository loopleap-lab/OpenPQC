// Copyright (c) The OpenPQC project authors
// SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
//
// keygen.hpp  --  ML-DSA.KeyGen_internal on SYCL devices (FIPS 204, Algorithm 6): its stages
//
// The seed expansion H(xi || k || l) and the arithmetic stage t <- NTT^-1(A^ o NTT(s1)) + s2 with
// Power2Round and the encodings of pk and sk. ExpandA and ExpandS are in sampling.hpp, tr in
// crypto_functions.hpp. The operation itself, as the sequence of these stages, is keygen in
// mldsa_internal.hpp.
//
// Secrets: xi, rho', K, s1, s2 and t0; rho and t1 are public.
// Design:  ../README.md, "GPU backend".
#pragma once

#include <cstddef>
#include <cstdint>

#include "ML/DSA/math/mldsa_encode.h"
#include "ML/DSA/math/mldsa_rounding.h"
#include "ML/DSA/sycl/sampling.hpp"

namespace openpqc::mldsa::gpu {
namespace {

// KeyGen: (rho, rho', K) <- H(xi || IntegerToBytes(k, 1) || IntegerToBytes(l, 1), 128)
// (Algorithm 6, line 1)
template <class P>
void keygen_seed(sycl::queue& q, const Workspace& ws, const std::uint8_t* xi, std::size_t n) {
    std::uint8_t* seeds = ws.seeds;
    for_each_item(q, n, [=](std::size_t op) {
        std::uint64_t s[25];
        absorb<SHAKE256_RATE_WORDS, 4>(s, [&](unsigned i) { return load64(xi + op * 32 + 8 * i); });
        pad_and_permute<SHAKE256_RATE_WORDS, 4>(s, P::k | P::l << 8, 2, OPQC_SHAKE_SUFFIX);
#pragma unroll
        for (unsigned i = 0; i < 16; i++) store64(seeds + op * 128 + 8 * i, s[i]);
    });
}

// A team of 32 work-items per operation, 4 teams per work-group. Work-item g of a team
// owns the 8 coefficients 8g .. 8g+7 of every polynomial (one chunk of the bit packing,
// ML/math/ml_bitpack.h) for all coefficient-wise steps. The NTTs run BATCH polynomials at
// a time through the team's local memory (transform); between them, polynomials wait in
// the workspace, where each work-item reads and writes only its own chunks. Each stage
// clears its local memory before it ends (clear_local).

// KeyGen: t <- NTT^-1(A^ o NTT(s1)) + s2 and (t1, t0) <- Power2Round(t) (Algorithm 6,
// lines 5-6), and the encodings of pk and sk (lines 8 and 10; Algorithms 22 and 24)
// except tr, which hash_pk adds afterwards
template <class P>
void keygen_arith(sycl::queue& q, const Workspace& ws, std::uint8_t* pk_base, std::uint8_t* sk_base, std::size_t n) {
    using S = Sizes<P>;
    using Lay = Layout<P>;
    constexpr unsigned k = P::k, l = P::l;
    const Workspace w = ws;
    for_each_team(q, n, [=](const Team& t) {
        const unsigned g = t.g;
        const std::uint32_t* A = workspace(w.matrix) + t.op * k * l * MLDSA_N;
        std::uint32_t* sec = workspace(w.secrets) + t.op * (l + 2 * k) * MLDSA_N;
        const std::uint8_t* s_eta = s_bytes<P>(workspace(w.secrets), t.op);   // s1, s2 as eta - z (expand_s)
        std::uint32_t* s1_hat = sec + (l + k) * MLDSA_N;                        // l polynomials
        const auto s_chunk = [&](unsigned poly, std::uint32_t chunk[8]) {      // chunk g of s1 || s2
            const std::uint64_t bytes = load64(s_eta + MLDSA_N * poly + 8 * g);
#pragma unroll
            for (unsigned x = 0; x < 8; x++) chunk[x] = mldsa_sub(P::eta, static_cast<std::uint8_t>(bytes >> (8 * x)));
        };
        std::uint8_t* pk = buffer(pk_base) + t.op * S::pk;
        std::uint8_t* sk = buffer(sk_base) + t.op * S::sk;

        // line 5: NTT(s1); line 10: BitPack(s1[j], eta, eta) into sk
        transform<false>(
                t, l,
                [&](unsigned j, std::uint32_t chunk[8]) {
                    s_chunk(j, chunk);
                    mldsa_bit_pack8(sk + Lay::sk_s1 + Lay::eta_poly * j + S::eta_bits * g, chunk, P::eta,
                                    S::eta_bits);
                },
                [&](unsigned j, const std::uint32_t chunk[8]) { store_chunk(s1_hat + MLDSA_N * j, chunk, g); },
                t.active);
        // line 5: t <- NTT^-1(A^ o s1^) + s2; line 6: (t1, t0) <- Power2Round(t); line 8:
        // SimpleBitPack(t1[i], 2^10 - 1) into pk; line 10: BitPack(s2[i], eta, eta) and
        // BitPack(t0[i], 2^12 - 1, 2^12) into sk
        transform<true>(
                t, k,
                [&](unsigned i, std::uint32_t chunk[8]) { row_chunk<l>(chunk, A + l * MLDSA_N * i, s1_hat, g); },
                [&](unsigned i, const std::uint32_t chunk[8]) {
                    std::uint32_t s2_chunk[8], t1[8], t0[8];
                    s_chunk(l + i, s2_chunk);
#pragma unroll
                    for (unsigned x = 0; x < 8; x++) {
                        std::int32_t r0;
                        t1[x] = mldsa_power2round(&r0, mldsa_add(chunk[x], s2_chunk[x]));
                        t0[x] = mldsa_from_int(r0);
                    }
                    mldsa_simple_bit_pack8(pk + 32 + 32 * S::t1_bits * i + S::t1_bits * g, t1, S::t1_bits);
                    mldsa_bit_pack8(sk + Lay::sk_s2 + Lay::eta_poly * i + S::eta_bits * g, s2_chunk, P::eta,
                                    S::eta_bits);
                    mldsa_bit_pack8(sk + Lay::sk_t0 + Lay::t0_poly * i + S::t0_bits * g, t0, 1u << (MLDSA_D - 1),
                                    S::t0_bits);
                },
                t.active);
        // line 8: pk = rho || ...; line 10: sk = rho || K || ...
        if (t.active && g < 4) {
            const std::uint64_t rho = load64(w.seeds + t.op * 128 + 8 * g);
            store64(pk + 8 * g, rho);
            store64(sk + 8 * g, rho);
            store64(sk + 32 + 8 * g, load64(w.seeds + t.op * 128 + 96 + 8 * g));   // K
        }
        clear_local(t);
    });
}

} // namespace
} // namespace openpqc::mldsa::gpu
