// Copyright (c) The OpenPQC project authors
// SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
//
// mlkem_internal.hpp  --  ML-KEM's internal algorithms on SYCL devices (FIPS 203, Section 6: Algorithms 16 to 18)
//
// keygen, encaps and decaps at the end of this file: each algorithm as the sequence of its stages, with the
// standard's step beside every launch. Read them first, next to the CPU library's
// scheme/mlkem_internal.hpp. The stages of K-PKE are in kpke.hpp; H(ek), G(m || H(ek)) and the hashing of
// Decaps, with the hash check of Section 7.3, are here.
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
void encaps_seed(sycl::queue& q, const Workspace& ws, const std::uint8_t* m, std::size_t n) {
    std::uint8_t* seeds = ws.seeds;
    const std::uint8_t* hek = ws.hek;
    for_each_item(q, n, [=](std::size_t op) {
        std::uint64_t s[25];
        absorb<SHA3_512_RATE_WORDS, 8>(s, [&](unsigned i) {
            return i < 4 ? load64(m + op * 32 + 8 * i) : load64(hek + op * 32 + 8 * (i - 4));
        });
        pad_and_permute<SHA3_512_RATE_WORDS, 8>(s, 0, 0, OPQC_SHA3_SUFFIX);
#pragma unroll
        for (unsigned i = 0; i < 8; i++) store64(seeds + op * 64 + 8 * i, s[i]);
    });
}

// Decaps hashing: the hash check of Section 7.3, (K', r') <- G(m' || h) and
// K-bar <- J(z || c)                                    (Algorithm 18, lines 6-7)
// The check's result goes to the workspace, and the last kernel (encrypt) writes it to status
// with K; status is not written here (the parameter stays for bench/gpu/profile_stages_sycl.cpp,
// which calls the stages one by one).
template <class P>
void decaps_hash(sycl::queue& q, const Workspace& ws, const std::uint8_t* dk_base,
                 const std::uint8_t* c_base, std::int32_t* /* status */, std::size_t n) {
    using S = Sizes<P>;
    const Workspace w = ws;
    for_each_item(q, n, [=](std::size_t op) {
        const std::uint8_t* dk = dk_base + op * S::dk;
        const std::uint8_t* ek = dk + S::dk_pke;
        const std::uint8_t* h = ek + S::ek;
        const std::uint8_t* z = h + 32;
        const std::uint8_t* c = c_base + op * S::ct;

        std::uint64_t s[25];
        absorb<SHA3_256_RATE_WORDS, S::ek / 8>(s, [&](unsigned i) { return load64(ek + 8 * i); });
        pad_and_permute<SHA3_256_RATE_WORDS, S::ek / 8>(s, 0, 0, OPQC_SHA3_SUFFIX);
        std::uint64_t diff = 0;
#pragma unroll
        for (unsigned i = 0; i < 4; i++) diff |= s[i] ^ load64(h + 8 * i);
        const std::int32_t check = diff == 0 ? 0 : OPQC_SYCL_MLKEM_INVALID_SK;   // public
        w.dk_check[op] = check;

        absorb<SHA3_512_RATE_WORDS, 8>(s, [&](unsigned i) {
            return i < 4 ? load64(w.msg + op * 32 + 8 * i) : load64(h + 8 * (i - 4));
        });
        pad_and_permute<SHA3_512_RATE_WORDS, 8>(s, 0, 0, OPQC_SHA3_SUFFIX);
#pragma unroll
        for (unsigned i = 0; i < 8; i++) store64(w.seeds + op * 64 + 8 * i, s[i]);

        constexpr unsigned zc = 4 + S::ct / 8;   // z || c in words
        absorb<SHAKE256_RATE_WORDS, zc>(s, [&](unsigned i) {
            return i < 4 ? load64(z + 8 * i) : load64(c + 8 * (i - 4));
        });
        pad_and_permute<SHAKE256_RATE_WORDS, zc>(s, 0, 0, OPQC_SHAKE_SUFFIX);
#pragma unroll
        for (unsigned i = 0; i < 4; i++) store64(w.kbar + op * 32 + 8 * i, s[i]);
    });
}

// Algorithm 16: ML-KEM.KeyGen_internal(d, z) -> (ek, dk) of n operations, coins = d || z (64 bytes each)
template <class P>
void keygen(sycl::queue& q, const Workspace& ws, std::uint8_t* ek, std::uint8_t* dk, const std::uint8_t* coins,
            std::size_t n) {
    using S = Sizes<P>;
    keygen_seed<P>(q, ws, coins, n);                                    // (rho, sigma) = G(d || k)
    sample_matrix<P, false>(q, ws.seeds, 64, ws.matrix, n);              // A^
    prf<P, P::eta1>(q, ws, 0, 0, 2 * P::k, n);                          // s, e
    keygen_arith<P>(q, ws, coins, ek, dk, n);                           // t^, ek, dk
    hash_ek<P>(q, ek, S::ek, dk + S::dk_pke + S::ek, S::dk, n);         // H(ek) into dk
}

// Algorithm 17: ML-KEM.Encaps_internal(ek, m) -> (K, c) of n operations, K to ss, with the modulus check of
// Section 7.2 (encrypt)
template <class P>
void encaps(sycl::queue& q, const Workspace& ws, std::uint8_t* c, std::uint8_t* ss, const std::uint8_t* ek,
            const std::uint8_t* m, std::int32_t* status, std::size_t n) {
    using S = Sizes<P>;
    hash_ek<P>(q, ek, S::ek, ws.hek, 32, n);                            // H(ek)
    encaps_seed(q, ws, m, n);                                           // (K, r) = G(m || H(ek))
    sample_matrix<P, true>(q, ek + 384 * P::k, S::ek, ws.matrix, n);    // A^T
    prf<P, P::eta1>(q, ws, 0, 0, P::k, n);                              // y
    prf<P, P::eta2>(q, ws, P::k, P::k, P::k + 1, n);                    // e1, e2
    encrypt<P, false>(q, ws, ek, m, c, ss, status, n);
}

// Algorithm 18: ML-KEM.Decaps_internal(dk, c) -> K of n operations, K to ss, with the hash check of
// Section 7.3 (decaps_hash)
template <class P>
void decaps(sycl::queue& q, const Workspace& ws, std::uint8_t* ss, const std::uint8_t* c, const std::uint8_t* dk,
            std::int32_t* status, std::size_t n) {
    using S = Sizes<P>;
    const std::uint8_t* ek = dk + S::dk_pke;
    decrypt<P>(q, ws, c, dk, n);                                        // m'
    decaps_hash<P>(q, ws, dk, c, status, n);                            // check, (K', r'), K-bar
    sample_matrix<P, true>(q, ek + 384 * P::k, S::dk, ws.matrix, n);    // A^T
    prf<P, P::eta1>(q, ws, 0, 0, P::k, n);                              // y
    prf<P, P::eta2>(q, ws, P::k, P::k, P::k + 1, n);                    // e1, e2
    encrypt<P, true>(q, ws, ek, ws.msg, const_cast<std::uint8_t*>(c), ss, status, n);   // K, status
}

} // namespace
} // namespace openpqc::mlkem::gpu
