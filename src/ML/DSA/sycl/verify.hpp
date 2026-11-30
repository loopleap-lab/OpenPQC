// Copyright (c) The OpenPQC project authors
// SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
//
// verify.hpp  --  ML-DSA.Verify_internal on SYCL devices (FIPS 204, Algorithm 8): its stages
//
// mu, the hints and c (verify_prepare_work), w'_Approx and UseHint with w1Encode (verify_arith_work), and
// c~' with the verdict (verify_final). The operation itself is verify in mldsa_internal.hpp.
//
// Secrets: none; every input is public, and the sections written are still zeroized (Section 3.6.3).
// Design:  ../README.md, "GPU backend".
#pragma once

#include <cstddef>
#include <cstdint>

#include "ML/DSA/math/mldsa_encode.h"
#include "ML/DSA/math/mldsa_rounding.h"
#include "ML/DSA/sycl/sign.hpp"

namespace openpqc::mldsa::gpu {
namespace {

// Verify: for Message, mu <- H(BytesToBits(tr) || M', 64) (Algorithm 8, line 7; tr of the
// operation's key, from hash_pk; otherwise mu is given); h <- HintBitUnpack (sigDecode,
// Algorithm 27, line 5: the flag records h = bottom, which makes the signature invalid, line
// 4), as a bitmap; c <- SampleInBall(c~) (line 8). One work-item per operation; operation op
// uses key op * key_step. The work has two parts that need nothing of each other, mu (Mu), which
// needs tr, and the hints with c (Hints), which need the signature alone: the library does both in
// one work-item. InStep: STEP_HINTS, STEP_BALL (c from at most ball_bytes bytes).
template <class P, bool Message, bool Mu = true, bool Hints = true, unsigned InStep = 0>
auto verify_prepare_work(const Workspace& ws, const std::uint8_t* sig_base, Messages msgs, const std::uint8_t* mu_in,
                         std::size_t key_step, std::size_t n, unsigned ball_bytes = 0) {
    const Workspace w = ws;
    return Items{n, [=](std::size_t op) {
        if constexpr (Mu) {
            std::uint8_t* mu = w.mu + op * 64;
            std::uint64_t s[25];
            if constexpr (Message) {
                message_representative(s, w.tr + op * key_step * 64, formatted_message(w.ctx, msgs, op));
            } else {
#pragma unroll
                for (unsigned i = 0; i < 8; i++) s[i] = load64(mu_in + op * 64 + 8 * i);
            }
#pragma unroll
            for (unsigned i = 0; i < 8; i++) store64(mu + 8 * i, s[i]);
        }
        if constexpr (Hints) {
            const std::uint8_t* sig = sig_base + op * Sizes<P>::sig;
            const std::uint8_t* y = sig + Layout<P>::sig_h;
            std::uint8_t* bits = reinterpret_cast<std::uint8_t*>(w.w + op * P::k * MLDSA_N);
            if constexpr ((InStep & STEP_HINTS) != 0) {
#if defined(OPENPQC_MLDSA_SYCL_EXPERIMENTS)
                w.flags[2 * op] = hints_in_step<P::k, P::omega>(bits, y);
#endif
            } else {
                const unsigned bad_hint = mldsa_hint_bit_unpack(nullptr, y, P::k, P::omega);
                w.flags[2 * op] = bad_hint;
                if (bad_hint == 0) {
                    // h as k x 256 bits for verify_arith: bit j of polynomial i is bit j % 8 of byte
                    // 32 i + j / 8 -- the indices y[y[omega + i - 1] .. y[omega + i]) of polynomial i
                    // (Algorithm 21, lines 6-13)
#pragma unroll
                    for (unsigned i = 0; i < 4 * P::k; i++) store64(bits + 8 * i, 0);
                    for (unsigned i = 0; i < P::k; i++) {
                        for (unsigned index = i == 0 ? 0u : y[P::omega + i - 1]; index < y[P::omega + i]; index++) {
                            bits[32 * i + y[index] / 8] |= static_cast<std::uint8_t>(1u << (y[index] % 8));
                        }
                    }
                }
            }
            sample_in_ball<P, (InStep & STEP_BALL) != 0>(w.c + op * MLDSA_N, sig, ball_bytes);
        }
    }};
}
template <class P, bool Message>
void verify_prepare(sycl::queue& q, const Workspace& ws, const std::uint8_t* sig_base, Messages msgs,
                    const std::uint8_t* mu_in, std::size_t key_step, std::size_t n) {
    launch(q, verify_prepare_work<P, Message>(ws, sig_base, msgs, mu_in, key_step, n));
}

// Verify: Algorithm 8, lines 2-3 (z of sigDecode), 9 and 10, with w1Encode (line 12)
template <class P>
auto verify_arith_work(const Workspace& ws, const std::uint8_t* sig_base, const std::uint8_t* pk_base,
                       std::size_t key_step, std::size_t n) {
    using S = Sizes<P>;
    using Lay = Layout<P>;
    constexpr unsigned k = P::k, l = P::l;
    const Workspace w = ws;
    return Teams{n, [=](const Team& t) {
        const unsigned g = t.g;
        const std::uint8_t* sig = sig_base + t.op * S::sig;   // any alignment: S::sig is odd for ML-DSA-65
        const std::uint8_t* pk = buffer(pk_base) + t.op * key_step * S::pk;
        const std::uint32_t* A = workspace(w.matrix) + t.op * key_step * k * l * MLDSA_N;
        const auto* hint_bits = reinterpret_cast<const std::uint8_t*>(workspace(w.w) + t.op * k * MLDSA_N);
        std::uint32_t* z_hat = workspace(w.scratch) + t.op * (l + k) * MLDSA_N;
        std::uint32_t* t1_hat = z_hat + l * MLDSA_N;
        std::uint8_t* w1 = workspace(w.w1) + t.op * S::w1;

        // line 2: z (sigDecode, Algorithm 27, line 3); line 13: ||z||_inf >= gamma1 - beta?;
        // line 9: NTT(z)
        std::uint32_t bad = 0;
        transform<false>(
                t, l,
                [&](unsigned j, std::uint32_t chunk[8]) {
                    mldsa_bit_unpack8(chunk, sig + Lay::sig_z + S::z * j + S::z_bits * g, P::gamma1, S::z_bits);
#pragma unroll
                    for (unsigned x = 0; x < 8; x++) bad |= mldsa_infnorm_geq(chunk[x], P::gamma1 - P::beta);
                },
                [&](unsigned j, const std::uint32_t chunk[8]) { store_chunk(z_hat + MLDSA_N * j, chunk, g); },
                t.active);
        // line 9: NTT(c), and NTT(t1 2^d) with t1 from pkDecode (line 1; Algorithm 23)
        std::uint32_t c_hat[8];
        transform<false>(
                t, 1, [&](unsigned, std::uint32_t chunk[8]) { load_chunk(chunk, w.c + t.op * MLDSA_N, g); },
                [&](unsigned, const std::uint32_t chunk[8]) {
#pragma unroll
                    for (unsigned x = 0; x < 8; x++) c_hat[x] = chunk[x];
                },
                t.active);
        transform<false>(
                t, k,
                [&](unsigned i, std::uint32_t chunk[8]) {
                    mldsa_simple_bit_unpack8(chunk, pk + 32 + 32 * S::t1_bits * i + S::t1_bits * g, S::t1_bits);
#pragma unroll
                    for (unsigned x = 0; x < 8; x++) chunk[x] <<= MLDSA_D;   // t1 < 2^10: no reduction
                },
                [&](unsigned i, const std::uint32_t chunk[8]) { store_chunk(t1_hat + MLDSA_N * i, chunk, g); },
                t.active);
        // line 9: w'_Approx <- NTT^-1(A^ o NTT(z) - NTT(c) o NTT(t1 2^d)); line 10: w1' <- UseHint(h,
        // w'_Approx); line 12: w1Encode(w1')
        transform<true>(
                t, k,
                [&](unsigned i, std::uint32_t chunk[8]) {
                    std::uint32_t t1[8];
                    row_chunk<l>(chunk, A + l * MLDSA_N * i, z_hat, g);
                    load_chunk(t1, t1_hat + MLDSA_N * i, g);
#pragma unroll
                    for (unsigned x = 0; x < 8; x++) chunk[x] = mldsa_sub(chunk[x], mldsa_mul(c_hat[x], t1[x]));
                },
                [&](unsigned i, const std::uint32_t chunk[8]) {
                    const std::uint32_t hints = hint_bits[32 * i + g];   // h[i], coefficients 8g .. 8g+7
                    std::uint32_t w1_chunk[8];
#pragma unroll
                    for (unsigned x = 0; x < 8; x++) {
                        w1_chunk[x] = mldsa_use_hint((hints >> x) & 1u, chunk[x], P::gamma2);
                    }
                    mldsa_simple_bit_pack8(w1 + 32 * S::w1_bits * i + S::w1_bits * g, w1_chunk, S::w1_bits);
                },
                t.active);
        const std::uint32_t z_bad = team_or(t, bad);
        if (t.active && g == 0) w.flags[2 * t.op + 1] = z_bad != 0 ? 1 : 0;
        clear_local(t);
    }};
}
template <class P>
void verify_arith(sycl::queue& q, const Workspace& ws, const std::uint8_t* sig_base, const std::uint8_t* pk_base,
                  std::size_t key_step, std::size_t n) {
    launch(q, verify_arith_work<P>(ws, sig_base, pk_base, key_step, n));
}

// Verify: c~' <- H(mu || w1Encode(w1'), lambda/4) (Algorithm 8, line 12) and the result
// (line 13): valid iff h != bottom, ||z||_inf < gamma1 - beta and c~ = c~'
template <class P>
void verify_final(sycl::queue& q, const Workspace& ws, const std::uint8_t* sig_base, std::int32_t* status,
                  std::size_t n) {
    using S = Sizes<P>;
    constexpr unsigned words = 8 + S::w1 / 8;
    const Workspace w = ws;
    for_each_item(q, n, [=](std::size_t op) {
        const std::uint8_t* mu = w.mu + op * 64;
        const std::uint8_t* w1 = w.w1 + op * S::w1;
        std::uint64_t s[25];
        absorb<SHAKE256_RATE_WORDS, words>(s, [&](unsigned i) {
            return i < 8 ? load64(mu + 8 * i) : load64(w1 + 8 * (i - 8));
        });
        pad_and_permute<SHAKE256_RATE_WORDS, words>(s, 0, 0, OPQC_SHAKE_SUFFIX);
        const std::uint8_t* c_tilde = sig_base + op * S::sig;
        std::uint32_t diff = 0;
#pragma unroll
        for (unsigned i = 0; i < S::ctilde; i++) {
            diff |= c_tilde[i] ^ static_cast<std::uint8_t>(s[i / 8] >> (8 * (i % 8)));
        }
        const bool valid = (w.flags[2 * op] | w.flags[2 * op + 1] | diff) == 0;
        if (status) status[op] = valid ? 0 : OPENPQC_ERR_INVALID_SIGNATURE;
    });
}

} // namespace
} // namespace openpqc::mldsa::gpu
