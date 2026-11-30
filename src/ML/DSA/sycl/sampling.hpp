// Copyright (c) The OpenPQC project authors
// SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
//
// sampling.hpp  --  ML-DSA on SYCL devices: the sampling of FIPS 204, Section 7.3, as hashing stages
//
// ExpandA (Algorithm 32), ExpandS (Algorithm 33), ExpandMask (Algorithm 34) and SampleInBall (Algorithm 29),
// one work-item per XOF stream, with the math core's rejection sampling (ML/DSA/math/mldsa_sample.h), where
// the CPU library's scheme/sampling.hpp has the same functions.
//
// Secrets: rho', s1, s2, rho'' and y; rho, A^ and c~ are public.
// Design:  ../README.md, "GPU backend".
#pragma once

#include <cstddef>
#include <cstdint>

#include "Core/opqc_sha3.h"
#include "ML/DSA/math/mldsa_encode.h"
#include "ML/DSA/math/mldsa_sample.h"
#include "ML/DSA/sycl/crypto_functions.hpp"
#if defined(OPENPQC_MLDSA_SYCL_EXPERIMENTS)
#include "ML/DSA/sycl/in_step.hpp"
#endif

namespace openpqc::mldsa::gpu {
namespace {

// One work-item per independent sponge, across the batch: the k l RejNTTPoly streams of
// ExpandA, the l + k RejBoundedPoly streams of ExpandS, the l streams of ExpandMask, and
// the single hashes (H(xi || k || l), tr, mu, rho'', and c~ followed by SampleInBall).

// A^[r, s] <- RejNTTPoly(rho || IntegerToBytes(s, 1) || IntegerToBytes(r, 1)) (Algorithm 32;
// Algorithm 30), one work-item per entry; rho is the first 32 bytes at rho_base + op * rho_stride
template <class P>
auto expand_a_work(const std::uint8_t* rho_base, std::size_t rho_stride, std::uint32_t* matrix, std::size_t n) {
    constexpr unsigned k = P::k, l = P::l;
    return Items{n * k * l, [=](std::size_t t) {
        const std::size_t op = t / (k * l);
        const unsigned e = static_cast<unsigned>(t % (k * l)), r = e / l, s_index = e % l;
        const std::uint8_t* rho = rho_base + op * rho_stride;
        std::uint64_t s[25];
        absorb<SHAKE128_RATE_WORDS, 4>(s, [&](unsigned w) { return load64(rho + 8 * w); });
        pad_and_permute<SHAKE128_RATE_WORDS, 4>(s, s_index | r << 8, 2, OPQC_SHAKE_SUFFIX);

        // Algorithm 30, lines 4-10, one SHAKE128 block (56 groups of 3 bytes) at a time.
        // Accepted coefficients are collected 4 at a time and written with one 16-byte
        // store (Store16): the work-items of a warp write to different polynomials, so
        // 4-byte stores would each cost a separate memory transaction.
        Store16<32> out(matrix + t * MLDSA_N);
        for (;;) {
#pragma unroll
            for (unsigned c = 0; c < 56; c++) {
                const auto byte = [&](unsigned o) { return static_cast<std::uint8_t>(s[o / 8] >> (8 * (o % 8))); };
                const std::uint32_t z = mldsa_coeff_from_three_bytes(byte(3 * c), byte(3 * c + 1), byte(3 * c + 2));
                if (z < MLDSA_Q && out.count < MLDSA_N) out.append(z);   // line 7: z != bottom
            }
            if (out.count == MLDSA_N) break;
            opqc_keccak_f1600(s);   // the next block of G's output
        }
    }};
}
template <class P>
void expand_a(sycl::queue& q, const std::uint8_t* rho_base, std::size_t rho_stride, std::uint32_t* matrix,
              std::size_t n) {
    launch(q, expand_a_work<P>(rho_base, rho_stride, matrix, n));
}

// KeyGen: s1[r] <- RejBoundedPoly(rho' || IntegerToBytes(r, 2)) for r < l and
// s2[r - l] <- RejBoundedPoly(rho' || IntegerToBytes(r, 2)) for l <= r < l + k (Algorithm
// 33; Algorithm 31), one work-item per polynomial. A coefficient z in [-eta, eta] is
// stored as the byte eta - z (the value that skEncode packs), 256 bytes per polynomial at
// the start of the operation's secrets: s_bytes() below.
template <class P>
inline std::uint8_t* s_bytes(std::uint32_t* secrets, std::size_t op) {
    return reinterpret_cast<std::uint8_t*>(secrets + op * (P::l + 2 * P::k) * MLDSA_N);
}

template <class P>
auto expand_s_work(const Workspace& ws, std::size_t n) {
    constexpr unsigned polys = P::l + P::k;
    const std::uint8_t* seeds = ws.seeds;
    std::uint32_t* secrets = ws.secrets;
    return Items{n * polys, [=](std::size_t t) {
        const std::size_t op = t / polys;
        const unsigned r = static_cast<unsigned>(t % polys);
        const std::uint8_t* rho_prime = seeds + op * 128 + 32;
        std::uint64_t s[25];
        absorb<SHAKE256_RATE_WORDS, 8>(s, [&](unsigned w) { return load64(rho_prime + 8 * w); });
        pad_and_permute<SHAKE256_RATE_WORDS, 8>(s, r, 2, OPQC_SHAKE_SUFFIX);

        // Algorithm 31, lines 4-15 (as mldsa_rej_bounded_byte), one SHAKE256 block at a time.
        // The bytes are collected 16 at a time and written with one 16-byte store (Store16):
        // the work-items of a warp write to different polynomials. out.count is j.
        Store16<8> out(s_bytes<P>(secrets, op) + MLDSA_N * r);
        const auto append = [&](std::int32_t z) {   // lines 9-10 and 13-14
            out.append(static_cast<std::uint64_t>(static_cast<std::int32_t>(P::eta) - z));   // in [0, 2 eta]
        };
        for (;;) {
#pragma unroll
            for (unsigned b = 0; b < OPQC_SHAKE256_RATE; b++) {
                if (out.count < MLDSA_N) {                                                  // line 4
                    const std::uint32_t z = static_cast<std::uint8_t>(s[b / 8] >> (8 * (b % 8)));   // line 5
                    std::int32_t z0, z1;
                    const unsigned ok0 = mldsa_coeff_from_half_byte(&z0, z & 15u, P::eta);   // line 6
                    const unsigned ok1 = mldsa_coeff_from_half_byte(&z1, z >> 4, P::eta);    // line 7
                    if (ok0) append(z0);                                                    // line 8
                    if (ok1 && out.count < MLDSA_N) append(z1);                             // line 12
                }
            }
            if (out.count == MLDSA_N) break;
            opqc_keccak_f1600(s);
        }
    }};
}
template <class P>
void expand_s(sycl::queue& q, const Workspace& ws, std::size_t n) {
    launch(q, expand_s_work<P>(ws, n));
}

// Sign: y <- ExpandMask(rho'', kappa) (Algorithm 7, line 11; Algorithm 34, line 4) for the
// attempts of a round: v <- H(rho'' || IntegerToBytes(kappa + r, 2), 32c) for r < l, where
// slot (e, u) is attempt first + u of signature list[e] and kappa = attempt * l (line 31).
// BitUnpack (Algorithm 34, line 5) follows in the arithmetic stages.
template <class P>
void expand_mask(sycl::queue& q, const Workspace& ws, const std::uint32_t* list, unsigned spec, unsigned first,
                 std::size_t slots) {
    constexpr unsigned l = P::l, words = Sizes<P>::z / 8;   // 32c bytes
    const Workspace w = ws;
    for_each_item(q, slots * l, [=](std::size_t t) {
        const std::size_t slot = t / l;
        const unsigned r = static_cast<unsigned>(t % l);
        const std::uint32_t op = list[slot / spec];
        const unsigned kappa = (first + static_cast<unsigned>(slot % spec)) * l;
        std::uint64_t s[25];
        absorb<SHAKE256_RATE_WORDS, 8>(s, [&](unsigned i) { return load64(w.rho_pp + op * 64 + 8 * i); });
        pad_and_permute<SHAKE256_RATE_WORDS, 8>(s, (kappa + r) & 0xFFFF, 2, OPQC_SHAKE_SUFFIX);
        std::uint8_t* out = w.ybytes + (slot * l + r) * Sizes<P>::z;
        // v is squeezed a block of the rate at a time, each word read from the state at an index fixed at
        // compile time: with an index computed at run time (word i of v is lane i mod 17), the compiler
        // keeps the state in per-thread local memory, device memory outside the workspace that nothing
        // clears, where the last state would stay after the kernel (Keccak-f is invertible, so it gives
        // rho'' and every y of the slot)
        for (unsigned block = 0; block < words; block += SHAKE256_RATE_WORDS) {
            if (block > 0) opqc_keccak_f1600(s);
#pragma unroll
            for (unsigned i = 0; i < SHAKE256_RATE_WORDS; i++) {
                if (block + i < words) store64(out + 8 * (block + i), s[i]);
            }
        }
    });
}

// InStep of verify_prepare_work, a sum: the hints with hints_in_step, c with sample_in_ball_in_step
// (ML/DSA/sycl/in_step.hpp, in a build with OPENPQC_PERF_EXPERIMENTS; 0 in every other)
constexpr unsigned STEP_HINTS = 1, STEP_BALL = 2;

// c <- SampleInBall(c~): the scheme's function, or for InStep sample_in_ball_in_step on at most `bytes` bytes of
// H's output
template <class P, bool InStep>
OPQC_KERNEL_INLINE inline void sample_in_ball(std::uint32_t* c, const std::uint8_t* c_tilde,
                                              [[maybe_unused]] unsigned bytes) {
#if defined(OPENPQC_MLDSA_SYCL_EXPERIMENTS)
    if constexpr (InStep) {
        sample_in_ball_in_step<P::tau, Sizes<P>::ctilde>(c, c_tilde, bytes);
        return;
    }
#endif
    mldsa_sample_in_ball(c, c_tilde, Sizes<P>::ctilde, P::tau);
}

} // namespace
} // namespace openpqc::mldsa::gpu
