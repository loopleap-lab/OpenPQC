// Copyright (c) The OpenPQC project authors
// SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
//
// mlkem_internal.hpp  --  ML-KEM's internal algorithms on SYCL devices (FIPS 203, Section 6: Algorithms 16 to 18)
//
// keygen, encaps and decaps at the end of this file: each algorithm as the sequence of its stages, with the
// standard's step beside every launch. Read them first, next to the CPU library's
// scheme/mlkem_internal.hpp. The stages of K-PKE are in kpke.hpp; H(ek), G(m || H(ek)) and the hashing of
// Decaps, with the hash check of Section 7.3, are here. Stages that need nothing of each other share a launch.
//
// Secrets: K, r, K', r', K-bar and m'; ek, c and the statuses are public.
// Design:  ../README.md, "GPU backend (`sycl/`)".
#pragma once

#include <cstddef>
#include <cstdint>

#include "ML/KEM/sycl/kpke.hpp"

namespace openpqc::mlkem::gpu {
namespace {

// H(ek) = SHA3-256(ek) of every operation's ek, to out + op * out_stride
template <class P>
void hash_ek(sycl::queue& q, const std::uint8_t* ek_base, std::size_t ek_stride, std::uint8_t* out,
             std::size_t out_stride, std::size_t n) {
    constexpr unsigned words = Sizes<P>::ek / 8;
    for_each_item(q, n, [=](std::size_t op) {
        const std::uint8_t* ek = ek_base + op * ek_stride;
        std::uint64_t s[25];
        absorb<SHA3_256_RATE_WORDS, words>(s, [&](unsigned i) { return load64(ek + 8 * i); });
        pad_and_permute<SHA3_256_RATE_WORDS, words>(s, 0, 0, OPQC_SHA3_SUFFIX);
#pragma unroll
        for (unsigned i = 0; i < 4; i++) store64(out + op * out_stride + 8 * i, s[i]);
    });
}

// Encaps: (K, r) <- G(m || H(ek))                      (Algorithm 17, line 1)
// H(ek) and G in one work-item per operation
template <class P>
auto encaps_seed_work(const Workspace& ws, const std::uint8_t* ek_base, const std::uint8_t* m, std::size_t n) {
    constexpr unsigned words = Sizes<P>::ek / 8;
    std::uint8_t* seeds = ws.seeds;
    return Items{n, [=](std::size_t op) OPQC_KERNEL_INLINE {
        const std::uint8_t* ek = ek_base + op * Sizes<P>::ek;
        std::uint64_t s[25];
        absorb<SHA3_256_RATE_WORDS, words>(s, [&](unsigned i) { return load64(ek + 8 * i); });
        pad_and_permute<SHA3_256_RATE_WORDS, words>(s, 0, 0, OPQC_SHA3_SUFFIX);
        const std::uint64_t h[4] = {s[0], s[1], s[2], s[3]};
        absorb<SHA3_512_RATE_WORDS, 8>(s, [&](unsigned i) { return i < 4 ? load64(m + op * 32 + 8 * i) : h[i - 4]; });
        pad_and_permute<SHA3_512_RATE_WORDS, 8>(s, 0, 0, OPQC_SHA3_SUFFIX);
#pragma unroll
        for (unsigned i = 0; i < 8; i++) store64(seeds + op * 64 + 8 * i, s[i]);
    }};
}

// Decaps: the hash check of Section 7.3, H(ek) = h of dk = dk_PKE || ek || h || z. Its result goes to the
// workspace, and the last kernel (encrypt) writes it to status with K.
template <class P>
auto decaps_check_work(const Workspace& ws, const std::uint8_t* dk_base, std::size_t n) {
    using S = Sizes<P>;
    const Workspace w = ws;
    return Items{n, [=](std::size_t op) OPQC_KERNEL_INLINE {
        const std::uint8_t* ek = dk_base + op * S::dk + S::dk_pke;
        const std::uint8_t* h = ek + S::ek;
        std::uint64_t s[25];
        absorb<SHA3_256_RATE_WORDS, S::ek / 8>(s, [&](unsigned i) { return load64(ek + 8 * i); });
        pad_and_permute<SHA3_256_RATE_WORDS, S::ek / 8>(s, 0, 0, OPQC_SHA3_SUFFIX);
        std::uint64_t diff = 0;
#pragma unroll
        for (unsigned i = 0; i < 4; i++) diff |= s[i] ^ load64(h + 8 * i);
        w.dk_check[op] = diff == 0 ? 0 : OPQC_SYCL_MLKEM_INVALID_SK;   // public
    }};
}

// Decaps: K-bar <- J(z || c)                            (Algorithm 18, line 7)
template <class P>
auto decaps_reject_work(const Workspace& ws, const std::uint8_t* dk_base, const std::uint8_t* c_base,
                        std::size_t n) {
    using S = Sizes<P>;
    const Workspace w = ws;
    return Items{n, [=](std::size_t op) OPQC_KERNEL_INLINE {
        const std::uint8_t* z = dk_base + op * S::dk + S::dk_pke + S::ek + 32;
        const std::uint8_t* c = c_base + op * S::ct;
        std::uint64_t s[25];
        constexpr unsigned zc = 4 + S::ct / 8;   // z || c in words
        absorb<SHAKE256_RATE_WORDS, zc>(s, [&](unsigned i) {
            return i < 4 ? load64(z + 8 * i) : load64(c + 8 * (i - 4));
        });
        pad_and_permute<SHAKE256_RATE_WORDS, zc>(s, 0, 0, OPQC_SHAKE_SUFFIX);
#pragma unroll
        for (unsigned i = 0; i < 4; i++) store64(w.kbar + op * 32 + 8 * i, s[i]);
    }};
}

// Decaps: (K', r') <- G(m' || h)                        (Algorithm 18, line 6), behind decrypt
template <class P>
void decaps_seed(sycl::queue& q, const Workspace& ws, const std::uint8_t* dk_base, std::size_t n) {
    using S = Sizes<P>;
    const Workspace w = ws;
    for_each_item(q, n, [=](std::size_t op) {
        const std::uint8_t* h = dk_base + op * S::dk + S::dk_pke + S::ek;
        std::uint64_t s[25];
        absorb<SHA3_512_RATE_WORDS, 8>(s, [&](unsigned i) {
            return i < 4 ? load64(w.msg + op * 32 + 8 * i) : load64(h + 8 * (i - 4));
        });
        pad_and_permute<SHA3_512_RATE_WORDS, 8>(s, 0, 0, OPQC_SHA3_SUFFIX);
#pragma unroll
        for (unsigned i = 0; i < 8; i++) store64(w.seeds + op * 64 + 8 * i, s[i]);
    });
}

// Stages that need nothing of each other share a launch (together, workspace.hpp), each kind of work in work-groups
// of its own:
//   KeyGen   G | SampleNTT with the PRF | arithmetic | H(ek)                                 4 launches
//   Encaps   H(ek) and G with SampleNTT | the PRF | encrypt                                   3
//   Decaps   decrypt with the dk check, with J and with SampleNTT | G | the PRF | encrypt     4
// Measured as variants of an experiment build before the library took them: on an H100, Decaps 1.6 to 2.2 and Encaps
// 1.3 to 1.7 times as fast as with a launch per stage up to 1,024 operations, and no size slower; on AdaptiveCpp's
// OpenMP host device, calls of 512 and more slower, Decaps of 4,096 2.1 to 2.5 times (../README.md).

// Algorithm 16: ML-KEM.KeyGen_internal(d, z) -> (ek, dk) of n operations, coins = d || z (64 bytes each)
template <class P>
void keygen(sycl::queue& q, const Workspace& ws, std::uint8_t* ek, std::uint8_t* dk, const std::uint8_t* coins,
            std::size_t n) {
    using S = Sizes<P>;
    keygen_seed<P>(q, ws, coins, n);                                    // (rho, sigma) = G(d || k)
    together(q, sample_matrix_work<P, false>(ws.seeds, 64, ws.matrix, n),   // A^
             prf_work<P>(ws, 2 * P::k, 2 * P::k, n));                   // s, e
    keygen_arith<P>(q, ws, coins, ek, dk, n);                           // t^, ek, dk
    hash_ek<P>(q, ek, S::ek, dk + S::dk_pke + S::ek, S::dk, n);         // H(ek) into dk
}

// Algorithm 17: ML-KEM.Encaps_internal(ek, m) -> (K, c) of n operations, K to ss, with the modulus check of
// Section 7.2 (encrypt)
template <class P>
void encaps(sycl::queue& q, const Workspace& ws, std::uint8_t* c, std::uint8_t* ss, const std::uint8_t* ek,
            const std::uint8_t* m, std::int32_t* status, std::size_t n) {
    using S = Sizes<P>;
    together(q, encaps_seed_work<P>(ws, ek, m, n),                      // (K, r) = G(m || H(ek))
             sample_matrix_work<P, true>(ek + 384 * P::k, S::ek, ws.matrix, n));   // A^T
    launch(q, prf_work<P>(ws, 2 * P::k + 1, P::k, n));                  // y, e1, e2
    encrypt<P, false>(q, ws, ek, m, c, ss, status, n);
}

// Algorithm 18: ML-KEM.Decaps_internal(dk, c) -> K of n operations, K to ss, with the hash check of
// Section 7.3 (decaps_check_work)
template <class P>
void decaps(sycl::queue& q, const Workspace& ws, std::uint8_t* ss, const std::uint8_t* c, const std::uint8_t* dk,
            std::int32_t* status, std::size_t n) {
    using S = Sizes<P>;
    const std::uint8_t* ek = dk + S::dk_pke;
    together(q, decrypt_work<P>(ws, c, dk, n),                          // m'
             decaps_check_work<P>(ws, dk, n),                           // the hash check
             decaps_reject_work<P>(ws, dk, c, n),                       // K-bar = J(z || c)
             sample_matrix_work<P, true>(ek + 384 * P::k, S::dk, ws.matrix, n));   // A^T
    decaps_seed<P>(q, ws, dk, n);                                       // (K', r') = G(m' || h)
    launch(q, prf_work<P>(ws, 2 * P::k + 1, P::k, n));                  // y, e1, e2
    encrypt<P, true>(q, ws, ek, ws.msg, const_cast<std::uint8_t*>(c), ss, status, n);   // K, status
}

} // namespace
} // namespace openpqc::mlkem::gpu
