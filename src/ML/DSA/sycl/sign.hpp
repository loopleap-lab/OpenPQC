// Copyright (c) The OpenPQC project authors
// SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
//
// sign.hpp  --  ML-DSA.Sign_internal on SYCL devices (FIPS 204, Algorithm 7): its stages
//
// mu and rho'' (sign_prepare_work), the key once per call (sign_setup_work), and for every attempt of a round
// the commitment w (sign_commit), the challenge (sign_challenge), the response with its checks
// (sign_respond) and the choice of the signature (sign_select). The loop over the rounds is sign in
// mldsa_internal.hpp.
//
// Secrets: the key, rho'', y, w, and c and z of an attempt until it is accepted; c~ and the rejection
//          decisions are public, as in the CPU code.
// Design:  ../README.md, "GPU backend".
#pragma once

#include <cstddef>
#include <cstdint>

#include "ML/DSA/math/mldsa_encode.h"
#include "ML/DSA/math/mldsa_rounding.h"
#include "ML/DSA/openpqc_mldsa.h"
#include "ML/DSA/sycl/keygen.hpp"

namespace openpqc::mldsa::gpu {
namespace {

// For experiments: sign_respond rejects an attempt whose z fails before computing cs2, as
// the reference implementation does (see there)
#if defined(OPENPQC_MLDSA_SYCL_EARLY_REJECT)
constexpr bool EARLY_REJECT = true;
#else
constexpr bool EARLY_REJECT = false;
#endif

// Sign: mu <- H(BytesToBits(tr) || M', 64) (Algorithm 7, line 6; with Message) or the given mu,
// and rho'' <- H(K || rnd || mu, 64) (line 7), one work-item per signature. Signature op uses
// key op * key_step: key_step is 1 for a key per signature, 0 for one key for all.
template <class P, bool Message>
auto sign_prepare_work(const Workspace& ws, const std::uint8_t* sk_base, std::size_t key_step, Messages msgs,
                       const std::uint8_t* mu_in, const std::uint8_t* rnd, std::size_t n) {
    using S = Sizes<P>;
    const Workspace w = ws;
    return Items{n, [=](std::size_t op) {
        const std::uint8_t* sk = sk_base + op * key_step * S::sk;   // rho || K || tr || ...
        std::uint64_t s[25], mu[8];
        if constexpr (Message) {
            message_representative(s, sk + 64, formatted_message(w.ctx, msgs, op));
#pragma unroll
            for (unsigned i = 0; i < 8; i++) mu[i] = s[i];
        } else {
#pragma unroll
            for (unsigned i = 0; i < 8; i++) mu[i] = load64(mu_in + op * 64 + 8 * i);
        }
#pragma unroll
        for (unsigned i = 0; i < 8; i++) store64(w.mu + op * 64 + 8 * i, mu[i]);
        absorb<SHAKE256_RATE_WORDS, 16>(s, [&](unsigned i) {
            return i < 4 ? load64(sk + 32 + 8 * i) : i < 8 ? load64(rnd + op * 32 + 8 * (i - 4)) : mu[i - 8];
        });
        pad_and_permute<SHAKE256_RATE_WORDS, 16>(s, 0, 0, OPQC_SHAKE_SUFFIX);
#pragma unroll
        for (unsigned i = 0; i < 8; i++) store64(w.rho_pp + op * 64 + 8 * i, s[i]);
    }};
}
template <class P, bool Message>
void sign_prepare(sycl::queue& q, const Workspace& ws, const std::uint8_t* sk_base, std::size_t key_step,
                  Messages msgs, const std::uint8_t* mu_in, const std::uint8_t* rnd, std::size_t n) {
    launch(q, sign_prepare_work<P, Message>(ws, sk_base, key_step, msgs, mu_in, rnd, n));
}

// Sign, once per key: (s1, s2, t0) from skDecode (Algorithm 7, line 1; Algorithm 25) and
// s1^ <- NTT(s1), s2^ <- NTT(s2), t0^ <- NTT(t0) (lines 2-4), into the secrets; and whether the
// key is well formed, into bad_key. A malformed sk can give coefficients of s1 and s2 outside
// [-eta, eta] (Algorithm 25, lines 3 and 6: BitUnpack(., eta, eta) maps a code v above 2 eta to
// eta - v < -eta), and signing with such a key would let ||c s1||_inf exceed beta, so that the z
// that the rejection test accepts would no longer be independent of s1: the CPU library refuses
// such a key (scheme/mldsa_internal.hpp, sign_mu), and so does sign_select here. Every coefficient
// is examined without a branch on it (mldsa_infnorm_geq), and only the one bit of the outcome is
// public: it is the same for every key that KeyGen outputs.
template <class P>
auto sign_setup_work(const Workspace& ws, const std::uint8_t* sk_base, std::size_t n) {
    using S = Sizes<P>;
    using Lay = Layout<P>;
    constexpr unsigned k = P::k, l = P::l;
    const Workspace w = ws;
    return Teams{n, [=](const Team& t) {
        const unsigned g = t.g;
        const std::uint8_t* sk = buffer(sk_base) + t.op * S::sk;
        std::uint32_t* out = workspace(w.secrets) + t.op * (l + 2 * k) * MLDSA_N;
        std::uint32_t bad = 0;   // a coefficient of s1 or s2 (of this work-item's chunks) outside [-eta, eta]
        transform<false>(
                t, l + 2 * k,
                [&](unsigned p, std::uint32_t chunk[8]) {
                    if (p < l) {
                        mldsa_bit_unpack8(chunk, sk + Lay::sk_s1 + Lay::eta_poly * p + S::eta_bits * g, P::eta,
                                          S::eta_bits);
                    } else if (p < l + k) {
                        mldsa_bit_unpack8(chunk, sk + Lay::sk_s2 + Lay::eta_poly * (p - l) + S::eta_bits * g, P::eta,
                                          S::eta_bits);
                    } else {
                        mldsa_bit_unpack8(chunk, sk + Lay::sk_t0 + Lay::t0_poly * (p - l - k) + S::t0_bits * g,
                                          1u << (MLDSA_D - 1), S::t0_bits);   // line 9: always in range
                    }
                    if (p < l + k) {   // lines 3 and 6: s1[p] or s2[p - l] in [-eta, eta]?
#pragma unroll
                        for (unsigned x = 0; x < 8; x++) bad |= mldsa_infnorm_geq(chunk[x], P::eta + 1);
                    }
                },
                [&](unsigned p, const std::uint32_t chunk[8]) { store_chunk(out + MLDSA_N * p, chunk, g); },
                t.active);
        // whether the key is well formed is public (above): one bit per key
        const bool malformed = team_or(t, bad) != 0;
        if (t.active && g == 0) w.bad_key[t.op] = malformed ? 1 : 0;
        clear_local(t);
    }};
}
template <class P>
void sign_setup(sycl::queue& q, const Workspace& ws, const std::uint8_t* sk_base, std::size_t n) {
    launch(q, sign_setup_work<P>(ws, sk_base, n));
}

// Sign, every attempt: y (ExpandMask, Algorithm 34, line 5: BitUnpack(v, gamma1 - 1, gamma1)),
// w <- NTT^-1(A^ o NTT(y)) (Algorithm 7, line 12), w1 <- HighBits(w) (line 13) and
// w1Encode(w1) (line 15)
template <class P>
void sign_commit(sycl::queue& q, const Workspace& ws, const std::uint32_t* list, unsigned spec, std::size_t key_step,
                 std::size_t slots) {
    using S = Sizes<P>;
    constexpr unsigned k = P::k, l = P::l;
    const Workspace w = ws;
    for_each_team(q, slots, [=](const Team& t) {
        const unsigned g = t.g;
        const std::size_t slot = t.op;
        const std::uint32_t* A = workspace(w.matrix) + list[slot / spec] * key_step * k * l * MLDSA_N;
        const std::uint8_t* v = workspace(w.ybytes) + slot * l * S::z;
        std::uint32_t* y_hat = workspace(w.scratch) + slot * (l + k) * MLDSA_N;
        std::uint32_t* w_out = workspace(w.w) + slot * k * MLDSA_N;
        std::uint8_t* w1 = workspace(w.w1) + slot * S::w1;

        transform<false>(
                t, l,
                [&](unsigned j, std::uint32_t chunk[8]) {
                    mldsa_bit_unpack8(chunk, v + S::z * j + S::z_bits * g, P::gamma1, S::z_bits);
                },
                [&](unsigned j, const std::uint32_t chunk[8]) { store_chunk(y_hat + MLDSA_N * j, chunk, g); },
                t.active);
        transform<true>(
                t, k,
                [&](unsigned i, std::uint32_t chunk[8]) { row_chunk<l>(chunk, A + l * MLDSA_N * i, y_hat, g); },
                [&](unsigned i, const std::uint32_t chunk[8]) {
                    store_chunk(w_out + MLDSA_N * i, chunk, g);
                    std::uint32_t w1_chunk[8];
#pragma unroll
                    for (unsigned x = 0; x < 8; x++) w1_chunk[x] = mldsa_highbits(chunk[x], P::gamma2);
                    mldsa_simple_bit_pack8(w1 + 32 * S::w1_bits * i + S::w1_bits * g, w1_chunk, S::w1_bits);
                },
                t.active);
        clear_local(t);
    });
}

// Sign: c~ <- H(mu || w1Encode(w1), lambda/4) (Algorithm 7, line 15), written to the start
// of the attempt's signature (line 33), and c <- SampleInBall(c~) (line 16)
template <class P, bool InStep = false>
void sign_challenge(sycl::queue& q, const Workspace& ws, const std::uint32_t* list, unsigned spec,
                    std::size_t slots, unsigned ball_bytes = 0) {
    using S = Sizes<P>;
    constexpr unsigned words = 8 + S::w1 / 8;
    const Workspace w = ws;
    for_each_item(q, slots, [=](std::size_t slot) {
        const std::uint8_t* mu = w.mu + list[slot / spec] * 64;
        const std::uint8_t* w1 = w.w1 + slot * S::w1;
        std::uint64_t s[25];
        absorb<SHAKE256_RATE_WORDS, words>(s, [&](unsigned i) {
            return i < 8 ? load64(mu + 8 * i) : load64(w1 + 8 * (i - 8));
        });
        pad_and_permute<SHAKE256_RATE_WORDS, words>(s, 0, 0, OPQC_SHAKE_SUFFIX);
        std::uint8_t* c_tilde = w.sig + slot * sig_stride<P>;
#pragma unroll
        for (unsigned i = 0; i < S::ctilde / 8; i++) store64(c_tilde + 8 * i, s[i]);
        sample_in_ball<P, InStep>(w.c + slot * MLDSA_N, c_tilde, ball_bytes);
    });
}

// Sign, every attempt: Algorithm 7, lines 17-28 and 33. The attempt's result goes to its
// flags: 1 if it succeeded; its signature is then complete (c~ from sign_challenge).
template <class P>
void sign_respond(sycl::queue& q, const Workspace& ws, const std::uint32_t* list, unsigned spec,
                  std::size_t key_step, std::size_t slots) {
    using S = Sizes<P>;
    using Lay = Layout<P>;
    constexpr unsigned k = P::k, l = P::l;
    const Workspace w = ws;
    for_each_team(q, slots, [=](const Team& t) {
        const unsigned g = t.g;
        const std::size_t slot = t.op;
        const std::uint32_t* sec = workspace(w.secrets) + list[slot / spec] * key_step * (l + 2 * k) * MLDSA_N;
        const std::uint32_t* s1_hat = sec;
        const std::uint32_t* s2_hat = sec + l * MLDSA_N;
        const std::uint32_t* t0_hat = sec + (l + k) * MLDSA_N;
        const std::uint8_t* v = workspace(w.ybytes) + slot * l * S::z;
        const std::uint32_t* w_in = workspace(w.w) + slot * k * MLDSA_N;
        std::uint32_t* r = workspace(w.scratch) + (slot * (l + k) + l) * MLDSA_N;   // w - cs2, then h
        std::uint8_t* sig = workspace(w.sig) + slot * sig_stride<P>;

        // line 17: c^ <- NTT(c)
        std::uint32_t c_hat[8];
        transform<false>(
                t, 1, [&](unsigned, std::uint32_t chunk[8]) { load_chunk(chunk, w.c + slot * MLDSA_N, g); },
                [&](unsigned, const std::uint32_t chunk[8]) {
#pragma unroll
                    for (unsigned x = 0; x < 8; x++) c_hat[x] = chunk[x];
                },
                t.active);
        const auto times_c = [&](const std::uint32_t* poly, std::uint32_t chunk[8]) {   // Algorithm 45
            load_chunk(chunk, poly, g);
#pragma unroll
            for (unsigned x = 0; x < 8; x++) chunk[x] = mldsa_mul(c_hat[x], chunk[x]);
        };

        // line 18: cs1 <- NTT^-1(c^ o s1^); line 20: z <- y + cs1; line 23: ||z||_inf >= gamma1 - beta?
        // line 33: BitPack(z[j], gamma1 - 1, gamma1) into the signature, which keeps it only if
        // the attempt succeeds
        std::uint32_t bad = 0;
        transform<true>(
                t, l, [&](unsigned j, std::uint32_t chunk[8]) { times_c(s1_hat + MLDSA_N * j, chunk); },
                [&](unsigned j, const std::uint32_t chunk[8]) {
                    std::uint32_t z[8];
                    mldsa_bit_unpack8(z, v + S::z * j + S::z_bits * g, P::gamma1, S::z_bits);   // y
#pragma unroll
                    for (unsigned x = 0; x < 8; x++) {
                        z[x] = mldsa_add(z[x], chunk[x]);
                        bad |= mldsa_infnorm_geq(z[x], P::gamma1 - P::beta);
                    }
                    mldsa_bit_pack8(sig + Lay::sig_z + S::z * j + S::z_bits * g, z, P::gamma1, S::z_bits);
                },
                t.active);
        // line 19: cs2 <- NTT^-1(c^ o s2^); line 21: r0 <- LowBits(w - cs2); line 23:
        // ||r0||_inf >= gamma2 - beta? Both norms are checked, as on the CPU, unless
        // EARLY_REJECT: then, as the reference implementation does, an attempt whose z fails
        // is rejected before cs2 is computed -- which the timing reveals.
        bool cs2_needed = true;
        if constexpr (EARLY_REJECT) cs2_needed = team_or(t, bad) == 0;
        if (!EARLY_REJECT || sycl::any_of_group(t.item.get_group(), t.active && cs2_needed)) {
            transform<true>(
                    t, k, [&](unsigned i, std::uint32_t chunk[8]) { times_c(s2_hat + MLDSA_N * i, chunk); },
                    [&](unsigned i, const std::uint32_t chunk[8]) {
                        std::uint32_t d[8];
                        load_chunk(d, w_in + MLDSA_N * i, g);
#pragma unroll
                        for (unsigned x = 0; x < 8; x++) {
                            d[x] = mldsa_sub(d[x], chunk[x]);
                            bad |= mldsa_infnorm_geq(mldsa_from_int(mldsa_lowbits(d[x], P::gamma2)),
                                                     P::gamma2 - P::beta);
                        }
                        store_chunk(r + MLDSA_N * i, d, g);
                    },
                    t.active && cs2_needed);
        }
        // line 23: whether the attempt is rejected is public (scheme/mldsa_internal.hpp)
        const bool rejected = team_or(t, bad) != 0;

        // lines 25-28 for attempts that passed line 23. The teams of a work-group share its
        // barriers, so the work-group runs these steps if any of its teams needs them.
        bool succeeded = false;
        if (sycl::any_of_group(t.item.get_group(), t.active && !rejected)) {
            // line 25: ct0 <- NTT^-1(c^ o t0^); line 26: h <- MakeHint(-ct0, w - cs2 + ct0);
            // line 28: ||ct0||_inf >= gamma2 or more than omega ones in h?
            std::uint32_t bad2 = 0, ones = 0;
            transform<true>(
                    t, k, [&](unsigned i, std::uint32_t chunk[8]) { times_c(t0_hat + MLDSA_N * i, chunk); },
                    [&](unsigned i, const std::uint32_t chunk[8]) {
                        std::uint32_t h[8];
                        load_chunk(h, r + MLDSA_N * i, g);   // w - cs2
#pragma unroll
                        for (unsigned x = 0; x < 8; x++) {
                            bad2 |= mldsa_infnorm_geq(chunk[x], P::gamma2);
                            h[x] = mldsa_make_hint(mldsa_neg(chunk[x]), mldsa_add(h[x], chunk[x]), P::gamma2);
                            ones += h[x];
                        }
                        store_chunk(r + MLDSA_N * i, h, g);
                    },
                    t.active && !rejected);
            // both reductions run in every work-item (they hold barriers): | and not ||
            const unsigned rejected2 = static_cast<unsigned>(team_or(t, bad2) != 0) |
                                       static_cast<unsigned>(team_sum(t, ones) > P::omega);
            succeeded = t.active && !rejected && rejected2 == 0;
            t.barrier();   // h is complete in the workspace
            // line 33: HintBitPack(h) completes the signature
            if (succeeded && g == 0) mldsa_hint_bit_pack(sig + Lay::sig_h, r, k, P::omega);
        }
        if (t.active && g == 0) w.flags[2 * slot] = succeeded ? 1 : 0;
        clear_local(t);
    });
}

// Adds 1 to a counter in device memory; returns its value before
OPQC_KERNEL_INLINE inline std::uint32_t count_up(std::uint32_t& counter) {
    sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                     sycl::access::address_space::global_space>
            c(counter);
    return c.fetch_add(1u);
}

// Sign, after every round (Algorithm 7, lines 10 and 32): a signature whose key sign_setup
// refused is done with invalid_key (the signature is all zeros, as the CPU library leaves it),
// counted in count[3], in the first round; a signature with a successful attempt in this round
// takes the first of them, and is done (status 0); one whose last allowed attempt failed is done
// with signing_limit (Appendix C: the signature is all zeros), and counted in count[2]. All are
// counted in count[1], the signatures finished in the round. The others are added to the list of
// the next round (count[0]); the host checks that count[0] + count[1] is the number of signatures
// the round began with (round_counters). Signature op uses key op * key_step. COPY_LANES
// work-items per signature copy it.
template <class P>
void sign_select(sycl::queue& q, const Workspace& ws, const std::uint32_t* list, std::uint32_t* next, unsigned spec,
                 unsigned first, unsigned bound, std::size_t key_step, std::size_t unfinished,
                 std::uint8_t* sig_base, std::int32_t* status) {
    using S = Sizes<P>;
    const Workspace w = ws;
    for_each_item(q, unfinished * COPY_LANES, [=](std::size_t t) {
        const std::size_t e = t / COPY_LANES;
        const unsigned lane = static_cast<unsigned>(t % COPY_LANES);
        const std::uint32_t op = list[e];
        unsigned win = spec;   // the first successful attempt of the round, if any
        for (unsigned u = spec; u-- > 0;) {
            if (w.flags[2 * (e * spec + u)]) win = u;
        }
        std::uint8_t* sig = sig_base + op * S::sig;
        if (w.bad_key[op * key_step] != 0) {   // public (sign_setup)
            for (std::size_t i = lane; i < S::sig; i += COPY_LANES) sig[i] = 0;
            if (lane == 0) {
                if (status) status[op] = OPENPQC_ERR_INVALID_SECRET_KEY;
                count_up(w.count[1]);
                count_up(w.count[3]);
            }
        } else if (win < spec) {
            const std::uint8_t* from = w.sig + (e * spec + win) * sig_stride<P>;
            for (std::size_t i = lane; i < S::sig; i += COPY_LANES) sig[i] = from[i];
            if (lane == 0) {
                if (status) status[op] = 0;
                count_up(w.count[1]);
            }
        } else if (first + spec >= bound) {
            for (std::size_t i = lane; i < S::sig; i += COPY_LANES) sig[i] = 0;
            if (lane == 0) {
                if (status) status[op] = OPENPQC_ERR_SIGNING_LIMIT;
                count_up(w.count[1]);
                count_up(w.count[2]);
            }
        } else if (lane == 0) {
            next[count_up(w.count[0])] = op;
        }
    });
}

} // namespace
} // namespace openpqc::mldsa::gpu
