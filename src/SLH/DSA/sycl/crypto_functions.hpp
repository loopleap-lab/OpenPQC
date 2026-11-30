// Copyright (c) The OpenPQC project authors
// SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
//
// crypto_functions.hpp  --  SLH-DSA on SYCL devices: the hash functions of FIPS 205, Section 11
//
// F, H, T_l and PRF for the SHAKE and the SHA2 parameter sets (Hashes: Sections 11.1 and 11.2), PRF_msg and
// H_msg on the message M' read in place, and the stage that makes the SHA2 states after PK.seed once per
// key (seed_states). The permutations are Core's (Core/sycl/opqc_sycl_sponge.hpp, opqc_sycl_sha2.hpp); the
// CPU library has scheme/crypto_functions.hpp.
//
// Secrets: SK.seed and SK.prf, which only enter the hash functions; PK.seed and the addresses are public.
// Design:  ../README.md, "GPU backend (`sycl/`)".
#pragma once

#include <cstddef>
#include <cstdint>

#include "Core/prehash.hpp"
#include "Core/sycl/opqc_sycl_messages.hpp"
#include "Core/sycl/opqc_sycl_sha2.hpp"
#include "Core/sycl/opqc_sycl_sponge.hpp"
#include "SLH/DSA/sycl/address.hpp"

namespace openpqc::slhdsa::gpu {
namespace {

// F, H, PRF and T_l of one family, on values in registers (F, H) or in memory (T_l: the loop over its
// blocks is not unrolled, so its input is read from memory, as the PK.seed of SHAKE). PRF(PK.seed,
// SK.seed, ADRS) is F(PK.seed, ADRS, SK.seed): the same function of PK.seed, ADRS and an n-byte string in
// both families (Sections 11.1, 11.2.1, 11.2.2). The hash functions of Section 11 are written once per
// family. For experiment E3 (H6, H7): the hash functions are all here, so specialised F / H / PRF would go here.
template <class P, HashFamily = P::family>
struct Hashes;

// Section 11.1: SHAKE256 of PK.seed || ADRS || M with the 32-byte ADRS, n bytes of output
template <class P>
struct Hashes<P, HashFamily::shake> {
    static constexpr unsigned n = P::n, L = n / 8, RATE = SHAKE256_RATE_WORDS;
    using N = Node<n>;

    // F(PK.seed, ADRS, M1) = SHAKE256(PK.seed || ADRS || M1, 8n); PRF with M1 = SK.seed
    OPQC_KERNEL_INLINE static N F(const Seed& seed, const Adrs& adrs, const N& m) {
        constexpr unsigned words = L + 4 + L;
        std::uint64_t s[25];
        core::absorb<RATE, words>(s, [&](unsigned i) OPQC_KERNEL_INLINE {
            return i < L ? load64(seed.pk_seed + 8 * i) : i < L + 4 ? adrs.lane(i - L) : m.v[i - L - 4];
        });
        core::pad_and_permute<RATE, words>(s, 0, 0, OPQC_SHAKE_SUFFIX);
        N out;
#pragma unroll
        for (unsigned k = 0; k < L; k++) out.v[k] = s[k];
        return out;
    }
    // H(PK.seed, ADRS, l || r) = SHAKE256(PK.seed || ADRS || l || r, 8n)
    OPQC_KERNEL_INLINE static N H(const Seed& seed, const Adrs& adrs, const N& l, const N& r) {
        constexpr unsigned words = L + 4 + 2 * L;
        std::uint64_t s[25];
        core::absorb<RATE, words>(s, [&](unsigned i) OPQC_KERNEL_INLINE {
            return i < L          ? load64(seed.pk_seed + 8 * i)
                   : i < L + 4     ? adrs.lane(i - L)
                   : i < 2 * L + 4 ? l.v[i - L - 4]
                                   : r.v[i - 2 * L - 4];
        });
        core::pad_and_permute<RATE, words>(s, 0, 0, OPQC_SHAKE_SUFFIX);
        N out;
#pragma unroll
        for (unsigned k = 0; k < L; k++) out.v[k] = s[k];
        return out;
    }
    // T_l(PK.seed, ADRS, M) = SHAKE256(PK.seed || ADRS || M, 8n) for the Count n-byte strings at M
    template <unsigned Count>
    OPQC_KERNEL_INLINE static N T(const Seed& seed, const Adrs& adrs, const std::uint8_t* M) {
        constexpr unsigned words = L + 4 + Count * L;
        std::uint64_t s[25];
        core::absorb<RATE, words>(s, [&](unsigned i) OPQC_KERNEL_INLINE {
            return i < L ? load64(seed.pk_seed + 8 * i) : i < L + 4 ? adrs.lane(i - L) : load64(M + 8 * (i - L - 4));
        });
        core::pad_and_permute<RATE, words>(s, 0, 0, OPQC_SHAKE_SUFFIX);
        N out;
#pragma unroll
        for (unsigned k = 0; k < L; k++) out.v[k] = s[k];
        return out;
    }
};

// Sections 11.2.1 and 11.2.2: Trunc_n(SHA-256 or SHA-512(PK.seed || toByte(0, B - n) || ADRS^c || M)),
// continued from the state after the first block (seed_states). F and PRF use SHA-256 in every category;
// H and T_l use SHA-X: SHA-256 for n = 16, SHA-512 for n = 24 and 32.
template <class P>
struct Hashes<P, HashFamily::sha2> {
    static constexpr unsigned n = P::n;
    using N = Node<n>;
    using X = std::conditional_t<n == 16, core::Sha256, core::Sha512>;

    // the state after PK.seed || toByte(0, 64 - n) (SHA-256) or PK.seed || toByte(0, 128 - n) (SHA-512)
    template <class Sha>
    OPQC_KERNEL_INLINE static void seeded(typename Sha::Word H[8], const Seed& seed) {
        if constexpr (Sha::word_bytes == 4) {
            const auto* s = reinterpret_cast<const std::uint32_t*>(seed.states);
#pragma unroll
            for (unsigned k = 0; k < 8; k++) H[k] = s[k];
        } else {
            const auto* s = reinterpret_cast<const std::uint64_t*>(seed.states + 32);
#pragma unroll
            for (unsigned k = 0; k < 8; k++) H[k] = s[k];
        }
    }
    // F(PK.seed, ADRS, M1) = Trunc_n(SHA-256(PK.seed || toByte(0, 64 - n) || ADRS^c || M1)); PRF with M1 = SK.seed
    OPQC_KERNEL_INLINE static N F(const Seed& seed, const Adrs& adrs, const N& m) {
        std::uint32_t H[8];
        seeded<core::Sha256>(H, seed);
        core::sha2_fixed<core::Sha256, core::Sha256::block_bytes, SLHDSA_ADRSC_BYTES + n>(
                H, core::concat<std::uint32_t, SLHDSA_ADRSC_BYTES, n>(
                           [&](std::size_t k) OPQC_KERNEL_INLINE { return adrs.c_word<std::uint32_t>(k); },
                           [&](std::size_t k) OPQC_KERNEL_INLINE { return core::be_word<std::uint32_t>(m.v, k); }));
        N out;
        core::trunc_lanes<core::Sha256, n>(out.v, H);
        return out;
    }
    // H(PK.seed, ADRS, l || r) = Trunc_n(SHA-X(PK.seed || toByte(0, B - n) || ADRS^c || l || r))
    OPQC_KERNEL_INLINE static N H(const Seed& seed, const Adrs& adrs, const N& l, const N& r) {
        using W = typename X::Word;
        W Hs[8];
        seeded<X>(Hs, seed);
        const auto lw = [&](std::size_t k) OPQC_KERNEL_INLINE { return core::be_word<W>(l.v, k); };
        const auto rw = [&](std::size_t k) OPQC_KERNEL_INLINE { return core::be_word<W>(r.v, k); };
        core::sha2_fixed<X, X::block_bytes, SLHDSA_ADRSC_BYTES + 2 * n>(
                Hs, core::concat<W, SLHDSA_ADRSC_BYTES, 2 * n>(
                            [&](std::size_t k) OPQC_KERNEL_INLINE { return adrs.c_word<W>(k); },
                            core::concat<W, n, n>(lw, rw)));
        N out;
        core::trunc_lanes<X, n>(out.v, Hs);
        return out;
    }
    // T_l(PK.seed, ADRS, M) = Trunc_n(SHA-X(PK.seed || toByte(0, B - n) || ADRS^c || M)), Count strings at M
    template <unsigned Count>
    OPQC_KERNEL_INLINE static N T(const Seed& seed, const Adrs& adrs, const std::uint8_t* M) {
        using W = typename X::Word;
        W Hs[8];
        seeded<X>(Hs, seed);
        const auto* lanes = reinterpret_cast<const std::uint64_t*>(M);
        core::sha2_fixed<X, X::block_bytes, SLHDSA_ADRSC_BYTES + Count * n>(
                Hs, core::concat<W, SLHDSA_ADRSC_BYTES, Count * n>(
                            [&](std::size_t k) OPQC_KERNEL_INLINE { return adrs.c_word<W>(k); },
                            [&](std::size_t j) OPQC_KERNEL_INLINE { return core::be_word<W>(lanes, j); }));
        N out;
        core::trunc_lanes<X, n>(out.v, Hs);
        return out;
    }
};

// M' of one operation, read in place (Core/sycl/opqc_sycl_messages.hpp): the formatted message
// domain || |ctx| || ctx || OID || M of the pure (Algorithm 22, line 8; Algorithm 24, line 4) and
// pre-hash versions (Algorithm 23, line 24; Algorithm 25, line 20), or, for the internal functions, the
// message the caller gives (raw). One kernel serves both: the form is chosen per call.
struct Mprime {
    core::FormattedMessage<true> f;
    bool raw;
    OPQC_KERNEL_INLINE std::size_t size() const { return raw ? f.mlen : f.size(); }
    OPQC_KERNEL_INLINE std::uint8_t byte(std::size_t i) const {
        if (raw) return i < f.mlen ? f.m[i] : std::uint8_t{0};
        return f.byte(i);
    }
    // bytes 8i .. 8i+7 as a little-endian lane (SHAKE), bytes 4i .. 4i+3 or 8i .. 8i+7 as a big-endian word
    OPQC_KERNEL_INLINE std::uint64_t lane(std::size_t i) const {
        std::uint64_t v = 0;
#pragma unroll
        for (unsigned b = 0; b < 8; b++) v |= static_cast<std::uint64_t>(byte(8 * i + b)) << (8 * b);
        return v;
    }
    template <class Word>
    OPQC_KERNEL_INLINE Word be(std::size_t i) const {
        Word v = 0;
#pragma unroll
        for (unsigned b = 0; b < sizeof(Word); b++)
            v = static_cast<Word>(v | static_cast<Word>(byte(sizeof(Word) * i + b)) << (8 * (sizeof(Word) - 1 - b)));
        return v;
    }
};

// The messages of a call and their form: domain 0 (pure) or 1 (pre-hash, with an OID of oidlen bytes after
// ctx in the workspace), or raw
struct MessageForm {
    Messages msgs;
    std::uint8_t domain;
    std::size_t oidlen;
    bool raw;
};
OPQC_KERNEL_INLINE inline Mprime mprime(const std::uint8_t* head, const MessageForm& form, std::size_t op) {
    return {core::formatted_message(head, form.msgs, op, form.domain, form.oidlen), form.raw};
}

// The states after PK.seed || toByte(0, 64 - n) (SHA-256) and, for n = 24 and 32, after
// PK.seed || toByte(0, 128 - n) (SHA-512) of `count` keys: the first block of every PRF, F, H and T_l
// (Sections 11.2.1, 11.2.2), the same for all calls under one key, and public, as PK.seed is: computed once
// per key and launch and kept in a public section of the workspace. Every call hashes the bytes that Section
// 11.2 gives it, continuing from a copy of the state. Nothing derived from a secret is kept that way: PRF_msg
// hashes HMAC's key blocks, from SK.prf, in every call.
template <class P>
void seed_states(sycl::queue& q, const Workspace& ws, Keys keys, std::size_t count) {
    if constexpr (P::family == HashFamily::sha2) {
        constexpr unsigned n = P::n;
        const Workspace w = ws;
        for_each_item(q, count, [=](std::size_t key) OPQC_KERNEL_INLINE {
            const auto* pk_seed = reinterpret_cast<const std::uint64_t*>(keys.at(key) + keys.pk_seed);
            std::uint8_t* out = workspace(w.seeds) + key * SEED_STATE_BYTES;
            std::uint32_t H[8];
            core::Sha256::init(H);
            core::sha2_block<core::Sha256>(H, [&](unsigned i) OPQC_KERNEL_INLINE {
                return 4 * i < n ? core::be_word<std::uint32_t>(pk_seed, i) : std::uint32_t{0};
            });
#pragma unroll
            for (unsigned k = 0; k < 8; k++) reinterpret_cast<std::uint32_t*>(out)[k] = H[k];
            if constexpr (n > 16) {
                std::uint64_t H5[8];
                core::Sha512::init(H5);
                core::sha2_block<core::Sha512>(H5, [&](unsigned i) OPQC_KERNEL_INLINE {
                    return 8 * i < n ? core::be_word<std::uint64_t>(pk_seed, i) : std::uint64_t{0};
                });
#pragma unroll
                for (unsigned k = 0; k < 8; k++) reinterpret_cast<std::uint64_t*>(out + 32)[k] = H5[k];
            }
        });
    } else {
        (void)q, (void)ws, (void)keys, (void)count;   // SHAKE: PK.seed is hashed with the address in one block
    }
}

// R <- PRF_msg(SK.prf, opt_rand, M') (Section 11): R into R_out (8-aligned)
template <class P>
OPQC_KERNEL_INLINE inline void prf_msg(std::uint8_t* R_out, const std::uint8_t* SK_prf, const std::uint8_t* opt_rand,
                                       const Mprime& M) {
    constexpr unsigned n = P::n, L = n / 8;
    if constexpr (P::family == HashFamily::shake) {
        // SHAKE256(SK.prf || opt_rand || M, 8n)
        std::uint64_t s[25];
        core::absorb_and_pad<SHAKE256_RATE_WORDS>(
                s, 2 * n + M.size(),
                [&](std::size_t i) OPQC_KERNEL_INLINE {
                    return i < L       ? load64(SK_prf + 8 * i)
                           : i < 2 * L ? load64(opt_rand + 8 * (i - L))
                                       : M.lane(i - 2 * L);
                },
                OPQC_SHAKE_SUFFIX);
#pragma unroll
        for (unsigned k = 0; k < L; k++) store64(R_out + 8 * k, s[k]);
    } else {
        // Trunc_n(HMAC-SHA-X(SK.prf, opt_rand || M))
        using X = typename Hashes<P>::X;
        using W = typename X::Word;
        constexpr std::size_t q = n / X::word_bytes;   // words of opt_rand
        const auto* key = reinterpret_cast<const std::uint64_t*>(SK_prf);
        const auto* opt = reinterpret_cast<const std::uint64_t*>(opt_rand);
        W inner[8], outer[8];
        core::hmac_init<X, n>(inner, outer, [&](std::size_t j) OPQC_KERNEL_INLINE { return core::be_word<W>(key, j); });
        core::sha2_absorb_and_pad<X>(inner, X::block_bytes, n + M.size(), [&](std::size_t i) OPQC_KERNEL_INLINE {
            return i < q ? core::be_word<W>(opt, i) : M.be<W>(i - q);
        });
        core::hmac_finish<X>(outer, inner);
        std::uint64_t R[L];
        core::trunc_lanes<X, n>(R, outer);
#pragma unroll
        for (unsigned k = 0; k < L; k++) store64(R_out + 8 * k, R[k]);
    }
}

// digest <- H_msg(R, PK.seed, PK.root, M') (Section 11) as 8 lanes (m <= 49 bytes, then whatever follows)
template <class P>
OPQC_KERNEL_INLINE inline void h_msg(std::uint64_t digest[8], const std::uint8_t* R, const std::uint8_t* PK_seed,
                                     const std::uint8_t* PK_root, const Mprime& M) {
    constexpr unsigned n = P::n, L = n / 8;
    if constexpr (P::family == HashFamily::shake) {
        // SHAKE256(R || PK.seed || PK.root || M, 8m)
        std::uint64_t s[25];
        core::absorb_and_pad<SHAKE256_RATE_WORDS>(
                s, 3 * n + M.size(),
                [&](std::size_t i) OPQC_KERNEL_INLINE {
                    return i < L       ? load64(R + 8 * i)
                           : i < 2 * L ? load64(PK_seed + 8 * (i - L))
                           : i < 3 * L ? load64(PK_root + 8 * (i - 2 * L))
                                       : M.lane(i - 3 * L);
                },
                OPQC_SHAKE_SUFFIX);
#pragma unroll
        for (unsigned k = 0; k < 8; k++) digest[k] = s[k];
    } else {
        // MGF1-SHA-X(R || PK.seed || SHA-X(R || PK.seed || PK.root || M), m)
        using X = typename Hashes<P>::X;
        using W = typename X::Word;
        constexpr std::size_t q = n / X::word_bytes;   // words of an n-byte string
        const auto* r = reinterpret_cast<const std::uint64_t*>(R);
        const auto* seed = reinterpret_cast<const std::uint64_t*>(PK_seed);
        const auto* root = reinterpret_cast<const std::uint64_t*>(PK_root);
        W Hd[8];
        X::init(Hd);
        core::sha2_absorb_and_pad<X>(Hd, 0, 3 * n + M.size(), [&](std::size_t i) OPQC_KERNEL_INLINE {
            return i < q       ? core::be_word<W>(r, i)
                   : i < 2 * q ? core::be_word<W>(seed, i - q)
                   : i < 3 * q ? core::be_word<W>(root, i - 2 * q)
                               : M.be<W>(i - 3 * q);
        });
        W out[16] = {};
        core::mgf1<X, 2 * n + X::digest_bytes, P::m>(out, [&](std::size_t j) OPQC_KERNEL_INLINE {
            return j < q ? core::be_word<W>(r, j) : j < 2 * q ? core::be_word<W>(seed, j - q) : Hd[j - 2 * q];
        });
#pragma unroll
        for (unsigned k = 0; k < 8; k++) {   // the bytes of the big-endian words in order
            if constexpr (X::word_bytes == 8) {
                digest[k] = core::bswap64(out[k]);
            } else {
                digest[k] = core::bswap32(out[2 * k]) | static_cast<std::uint64_t>(core::bswap32(out[2 * k + 1])) << 32;
            }
        }
    }
}

} // namespace
} // namespace openpqc::slhdsa::gpu
