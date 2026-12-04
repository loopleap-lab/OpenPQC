// Copyright (c) The OpenPQC project authors
// SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
//
// kpke.hpp  --  K-PKE on SYCL devices (FIPS 203, Section 5: Algorithms 13 to 15) as stages
//
// The kernels of K-PKE.KeyGen, Encrypt and Decrypt for every operation of a launch, where the CPU library's
// scheme/kpke.hpp has their functions: hashing stages (G, SampleNTT, PRF: one work-item per sponge) and
// arithmetic stages (a team per operation, polynomials.hpp). encrypt also makes the modulus check of
// Section 7.2 and, for Decaps, the comparison and the selection of Algorithm 18. SampleNTT, the PRF and Decrypt
// hand out their work (<stage>_work), which the operations of mlkem_internal.hpp launch beside other stages.
//
// Secrets: sigma, r, the PRF outputs, s, e, y, e1, e2 and m'; rho and the matrix are public.
// Design:  ../README.md, "GPU backend (`sycl/`)".
#pragma once

#include <cstddef>
#include <cstdint>

#include "Core/opqc_sha3.h"
#include "ML/KEM/math/mlkem_encode.h"
#include "ML/KEM/math/mlkem_sample.h"
#include "ML/KEM/sycl/polynomials.hpp"

namespace openpqc::mlkem::gpu {
namespace {

// One work-item per independent sponge, across the batch. The k^2 SampleNTT
// streams of the matrix, the 2k+1 PRF streams of the noise, G, H and J each get
// their own work-item. Keccak dominates the cost of ML-KEM, and this keeps all
// work-items busy with it.

// KeyGen: (rho, sigma) <- G(d || k)                    (Algorithm 13, line 1)
template <class P>
void keygen_seed(sycl::queue& q, const Workspace& ws, const std::uint8_t* coins, std::size_t n) {
    std::uint8_t* seeds = ws.seeds;
    for_each_item(q, n, [=](std::size_t op) {
        std::uint64_t s[25];
        absorb<SHA3_512_RATE_WORDS, 4>(s, [&](unsigned i) { return load64(coins + op * 64 + 8 * i); });
        pad_and_permute<SHA3_512_RATE_WORDS, 4>(s, P::k, 1, OPQC_SHA3_SUFFIX);
#pragma unroll
        for (unsigned i = 0; i < 8; i++) store64(seeds + op * 64 + 8 * i, s[i]);
    });
}

// A^[i, j] <- SampleNTT(rho || j || i) (Algorithm 13, lines 3-7; Algorithm 14, lines
// 4-8), one work-item per entry. With Transposed, entry (i, j) is A^[j, i], i.e.
// the matrix A^T of Algorithm 14, line 19.
template <class P, bool Transposed>
auto sample_matrix_work(const std::uint8_t* rho_base, std::size_t rho_stride, std::uint16_t* matrix,
                        std::size_t n) {
    constexpr unsigned k = P::k;
    return Items{n * k * k, [=](std::size_t t) OPQC_KERNEL_INLINE {
        const std::size_t op = t / (k * k);
        const unsigned e = static_cast<unsigned>(t % (k * k)), i = e / k, j = e % k;
        const std::uint64_t indices = Transposed ? (i | j << 8) : (j | i << 8);   // bytes 33, 34
        const std::uint8_t* rho = rho_base + op * rho_stride;
        std::uint64_t s[25];
        absorb<SHAKE128_RATE_WORDS, 4>(s, [&](unsigned w) { return load64(rho + 8 * w); });
        pad_and_permute<SHAKE128_RATE_WORDS, 4>(s, indices, 2, OPQC_SHAKE_SUFFIX);

        // Algorithm 7, lines 3-16, one SHAKE128 block (56 groups of 3 bytes) at a time.
        // Accepted coefficients are collected 8 at a time and written with one 16-byte
        // store: the work-items of a warp write to different polynomials, so 2-byte
        // stores would each cost a separate memory transaction.
        auto* out = reinterpret_cast<sycl::vec<std::uint32_t, 4>*>(matrix + t * MLKEM_N);
        std::uint64_t lo = 0, hi = 0;   // pending coefficients 8 (count / 8) .. count - 1
        unsigned count = 0;
        const auto accept = [&](std::uint16_t d) {
            const unsigned p = count % 8;
            const std::uint64_t v = static_cast<std::uint64_t>(d) << (16 * (p % 4));
            if (p < 4) lo |= v;
            else hi |= v;
            if (p == 7) {
                out[count / 8] = sycl::vec<std::uint32_t, 4>(
                        static_cast<std::uint32_t>(lo), static_cast<std::uint32_t>(lo >> 32),
                        static_cast<std::uint32_t>(hi), static_cast<std::uint32_t>(hi >> 32));
                lo = hi = 0;
            }
            count++;
        };
        for (;;) {
#pragma unroll
            for (unsigned c = 0; c < 56; c++) {
                const auto byte = [&](unsigned o) { return static_cast<std::uint8_t>(s[o / 8] >> (8 * (o % 8))); };
                std::uint16_t d1, d2;
                mlkem_sample_ntt_candidates(&d1, &d2, byte(3 * c), byte(3 * c + 1), byte(3 * c + 2));
                if (d1 < MLKEM_Q && count < MLKEM_N) accept(d1);
                if (d2 < MLKEM_Q && count < MLKEM_N) accept(d2);
            }
            if (count == MLKEM_N) break;
            opqc_keccak_f1600(s);   // the next block of XOF output
        }
    }};
}

// PRF_eta(seed, N) (Equation 4.3) for the polynomials 0 .. count - 1 of each operation, with N the
// polynomial's index, eta = eta1 for the first eta1_count of them and eta2 for the others; seed = bytes
// 32..63 of the operation's seeds (sigma or r). All of them in one launch: s and e of KeyGen (Algorithm 13,
// lines 8-15: 2k of eta1), y, e1 and e2 of Encrypt (Algorithm 14, lines 9-17: k of eta1, k + 1 of eta2).
template <class P>
auto prf_work(const Workspace& ws, unsigned count, unsigned eta1_count, std::size_t n) {
    constexpr unsigned polys = 2 * P::k + 1, max_eta = P::eta1 > P::eta2 ? P::eta1 : P::eta2;
    const std::uint8_t* seeds = ws.seeds;
    std::uint8_t* out_base = ws.prf;
    return Items{n * count, [=](std::size_t t) OPQC_KERNEL_INLINE {
        const std::size_t op = t / count;
        const unsigned p = static_cast<unsigned>(t % count);
        const unsigned words = 8 * (p < eta1_count ? P::eta1 : P::eta2);   // 64 eta bytes
        const std::uint8_t* seed = seeds + op * 64 + 32;
        std::uint64_t s[25];
        absorb<SHAKE256_RATE_WORDS, 4>(s, [&](unsigned i) { return load64(seed + 8 * i); });
        pad_and_permute<SHAKE256_RATE_WORDS, 4>(s, p & 0xFF, 1, OPQC_SHAKE_SUFFIX);
        std::uint8_t* out = out_base + (op * polys + p) * prf_stride<P>;
#pragma unroll
        for (unsigned w = 0; w < 8 * max_eta; w++) {
            if (w == SHAKE256_RATE_WORDS && words > SHAKE256_RATE_WORDS) opqc_keccak_f1600(s);
            if (w < words) store64(out + 8 * w, s[w % SHAKE256_RATE_WORDS]);
        }
    }};
}

// K-PKE.KeyGen, lines 8-20 (Algorithm 13), and the key layout of
// ML-KEM.KeyGen_internal (Algorithm 16); H(ek) is filled in by hash_ek afterwards.
template <class P>
void keygen_arith(sycl::queue& q, const Workspace& ws, const std::uint8_t* coins, std::uint8_t* ek_base,
                  std::uint8_t* dk_base, std::size_t n) {
    using S = Sizes<P>;
    constexpr unsigned k = P::k;
    const Workspace w = ws;
    for_each_team(q, n, 2 * k * MLKEM_N, [=](const Team& t) {
        std::uint16_t* s = t.local;                 // s, then s^   (k polynomials)
        std::uint16_t* e = t.local + k * MLKEM_N;   // e, then e^   (k polynomials)
        const std::uint8_t* prf = workspace(w.prf) + t.op * (2 * k + 1) * prf_stride<P>;
        const std::uint16_t* A = workspace(w.matrix) + t.op * k * k * MLKEM_N;
        const unsigned g = t.g;

        // lines 8-15: s[i] and e[i] <- SamplePolyCBD_eta1(PRF_eta1(sigma, N))
        for (unsigned i = 0; i < 2 * k; i++) {
            std::uint16_t chunk[8];
            cbd_chunk<P::eta1>(chunk, prf + i * prf_stride<P>, g);
            store_chunk(s + i * MLKEM_N, chunk, g);   // e follows s in local memory
        }
        t.barrier();
        ntt(t, s, 2 * k);   // lines 16-17: s^ <- NTT(s), e^ <- NTT(e)

        std::uint8_t* ek = buffer(ek_base) + t.op * S::ek;
        std::uint8_t* dk = buffer(dk_base) + t.op * S::dk;
        for (unsigned i = 0; i < k; i++) {
            // line 18: t^ <- A^ o s^ + e^, entry i
            std::uint16_t chunk[8], e_chunk[8];
            dot_chunk<k>(chunk, g, [&](unsigned j, unsigned x) { return A[(i * k + j) * MLKEM_N + 8 * g + x]; },
                         [&](unsigned j, unsigned x) { return s[j * MLKEM_N + 8 * g + x]; });
            load_chunk(e_chunk, e + i * MLKEM_N, g);
#pragma unroll
            for (unsigned x = 0; x < 8; x++) chunk[x] = mlkem_add(chunk[x], e_chunk[x]);
            // line 19: ek <- ByteEncode12(t^) || rho; Algorithm 16: dk = dk_PKE || ek || H(ek) || z
            std::uint8_t bytes[12];
            mlkem_byte_encode8(bytes, chunk, 12);
            if (t.active) {   // one copy after the other: ek and dk might overlap as far as the compiler knows
#pragma unroll
                for (unsigned b = 0; b < 12; b++) ek[384 * i + 12 * g + b] = bytes[b];
#pragma unroll
                for (unsigned b = 0; b < 12; b++) dk[S::dk_pke + 384 * i + 12 * g + b] = bytes[b];
            }
        }
        // line 20: dk_PKE <- ByteEncode12(s^)
        for (unsigned i = 0; i < k; i++) {
            std::uint16_t chunk[8];
            std::uint8_t bytes[12];
            load_chunk(chunk, s + i * MLKEM_N, g);
            mlkem_byte_encode8(bytes, chunk, 12);
            if (t.active) {
#pragma unroll
                for (unsigned b = 0; b < 12; b++) dk[384 * i + 12 * g + b] = bytes[b];
            }
        }
        if (t.active && g < 4) {
            const std::uint64_t rho = load64(w.seeds + t.op * 64 + 8 * g);
            store64(ek + 384 * k + 8 * g, rho);
            store64(dk + S::dk_pke + 384 * k + 8 * g, rho);
            store64(dk + S::dk - 32 + 8 * g, load64(coins + t.op * 64 + 32 + 8 * g));   // z
        }
        clear_local(t, 2 * k);   // s^, e^
    });
}

// K-PKE.Encrypt (Algorithm 14, lines 2-24) for every operation:
//  * Encaps (Decaps = false): writes c and K from the seeds, or, if ek fails the
//    modulus check of Section 7.2, zeros in place of both and status INVALID_PK;
//  * Decaps (Decaps = true): the re-encryption of Algorithm 18, line 8, which
//    compares c' with the input c and selects K' or K-bar in constant time
//    (lines 9-11); zeros if dk failed the hash check (decaps_check_work).
// This is the last kernel of both operations, and it writes each operation's status
// with its outputs: an entry that no longer reads OPQC_SYCL_MLKEM_FAILED (the fill
// before the first kernel, status_call) says that this kernel ran for that operation,
// and so wrote its c and K (Encaps) or its K (Decaps).
// Each value is computed from its input in device memory just before it is
// used -- t^ at line 21, e1 and e2 just before lines 22 and 23 -- rather than in
// the order of Algorithm 14: values held across the NTTs would occupy registers
// throughout them and leave room for fewer work-groups per compute unit.
template <class P, bool Decaps>
void encrypt(sycl::queue& q, const Workspace& ws, const std::uint8_t* ek_base, const std::uint8_t* m_base,
             std::uint8_t* c_base, std::uint8_t* ss, std::int32_t* status, std::size_t n) {
    using S = Sizes<P>;
    constexpr unsigned k = P::k, du = P::du, dv = P::dv;
    constexpr std::size_t ek_stride = Decaps ? S::dk : S::ek;   // Decaps: the ek inside dk
    const Workspace w = ws;
    for_each_team(q, n, (2 * k + 1) * MLKEM_N, [=](const Team& t) {
        std::uint16_t* y = t.local;                       // y, then y^   (k polynomials)
        std::uint16_t* u = t.local + k * MLKEM_N;         // u            (k polynomials)
        std::uint16_t* v = t.local + 2 * k * MLKEM_N;     // v
        const std::uint8_t* ek = buffer(ek_base) + t.op * ek_stride;
        const std::uint8_t* m = buffer(m_base) + t.op * 32;
        const std::uint8_t* prf = workspace(w.prf) + t.op * (2 * k + 1) * prf_stride<P>;
        const std::uint16_t* At = workspace(w.matrix) + t.op * k * k * MLKEM_N;
        std::uint8_t* c = buffer(c_base) + t.op * S::ct;
        const unsigned g = t.g;

        // lines 9-12: y <- SamplePolyCBD_eta1(PRF_eta1(r, N))
        for (unsigned i = 0; i < k; i++) {
            std::uint16_t chunk[8];
            cbd_chunk<P::eta1>(chunk, prf + i * prf_stride<P>, g);
            store_chunk(y + i * MLKEM_N, chunk, g);
        }
        t.barrier();
        ntt(t, y, k);   // line 18: y^ <- NTT(y)

        // line 19, first part: A^T o y^
        for (unsigned i = 0; i < k; i++) {
            std::uint16_t chunk[8];
            dot_chunk<k>(chunk, g, [&](unsigned j, unsigned x) { return At[(i * k + j) * MLKEM_N + 8 * g + x]; },
                         [&](unsigned j, unsigned x) { return y[j * MLKEM_N + 8 * g + x]; });
            store_chunk(u + i * MLKEM_N, chunk, g);
        }
        // line 21, first part: t^T o y^, with line 2: t^ <- ByteDecode12(ek[0 : 384k]) and the
        // modulus check of Section 7.2 (ByteEncode12(ByteDecode12(ek)) must give ek back)
        [[maybe_unused]] std::uint16_t bad = 0;   // read by Encaps only
        {
            std::uint16_t t_hat[k][8];
#pragma unroll
            for (unsigned i = 0; i < k; i++)
                bad |= static_cast<std::uint16_t>(mlkem_byte_decode12_check8(t_hat[i], ek + 384 * i + 12 * g));
            std::uint16_t chunk[8];
            dot_chunk<k>(chunk, g, [&](unsigned j, unsigned x) { return t_hat[j][x]; },
                         [&](unsigned j, unsigned x) { return y[j * MLKEM_N + 8 * g + x]; });
            store_chunk(v, chunk, g);
        }
        t.barrier();
        invntt(t, u, k + 1);   // NTT^-1 of u[0..k-1] and of v (which follows u)

        // Encaps: whether ek passed the check (public, as ek is). Section 7.2: Encaps is not to run
        // on a key that fails it, so such an operation releases neither a ciphertext nor a key
        // computed from that key: its c and K are zeros. Known before the first byte of c is
        // written; the team's reduction uses the local memory of y^, whose last use is above.
        bool invalid = false;
        if constexpr (!Decaps) invalid = team_or(t, bad) != 0;
        [[maybe_unused]] const auto c_mask = static_cast<std::uint8_t>(invalid ? 0x00 : 0xFF);

        // line 19, end: u <- ... + e1, with lines 13-16: e1 <- SamplePolyCBD_eta2(PRF_eta2(r, N))
        // line 22: c1 <- ByteEncode_du(Compress_du(u)); Decaps compares instead of writing
        std::uint16_t diff = 0;
#pragma unroll
        for (unsigned i = 0; i < k; i++) {
            std::uint16_t chunk[8], e1[8];
            std::uint8_t bytes[du];
            load_chunk(chunk, u + i * MLKEM_N, g);
            cbd_chunk<P::eta2>(e1, prf + (k + i) * prf_stride<P>, g);
#pragma unroll
            for (unsigned x = 0; x < 8; x++) chunk[x] = mlkem_compress(mlkem_add(chunk[x], e1[x]), du);
            mlkem_byte_encode8(bytes, chunk, du);
            std::uint8_t* out = c + 32 * du * i + du * g;
#pragma unroll
            for (unsigned b = 0; b < du; b++) {
                if constexpr (Decaps) {
                    diff |= static_cast<std::uint16_t>(bytes[b] ^ out[b]);
                } else if (t.active) {
                    out[b] = static_cast<std::uint8_t>(bytes[b] & c_mask);
                }
            }
        }
        // lines 20-21: mu <- Decompress1(ByteDecode1(m)); v <- ... + e2 + mu, with line 17:
        // e2 <- SamplePolyCBD_eta2(PRF_eta2(r, N))
        // line 23: c2 <- ByteEncode_dv(Compress_dv(v))
        {
            std::uint16_t chunk[8], mu[8], e2[8];
            std::uint8_t bytes[dv];
            mlkem_byte_decode8(mu, m + g, 1);   // byte g of m holds the bits of coefficients 8g..8g+7
            cbd_chunk<P::eta2>(e2, prf + 2 * k * prf_stride<P>, g);
            load_chunk(chunk, v, g);
#pragma unroll
            for (unsigned x = 0; x < 8; x++) {
                const std::uint16_t vx = mlkem_add(mlkem_add(chunk[x], e2[x]), mlkem_decompress(mu[x], 1));
                chunk[x] = mlkem_compress(vx, dv);
            }
            mlkem_byte_encode8(bytes, chunk, dv);
            std::uint8_t* out = c + S::c1 + dv * g;
#pragma unroll
            for (unsigned b = 0; b < dv; b++) {
                if constexpr (Decaps) {
                    diff |= static_cast<std::uint16_t>(bytes[b] ^ out[b]);
                } else if (t.active) {
                    out[b] = static_cast<std::uint8_t>(bytes[b] & c_mask);
                }
            }
        }

        const std::uint8_t* K = w.seeds + t.op * 64;   // K (Encaps) or K' (Decaps)
        if constexpr (!Decaps) {
            if (t.active && g < 8) {
                const std::uint32_t kw = reinterpret_cast<const std::uint32_t*>(K)[g];
                reinterpret_cast<std::uint32_t*>(ss + t.op * 32)[g] = invalid ? 0u : kw;
            }
            if (t.active && g == 0 && status) status[t.op] = invalid ? OPQC_SYCL_MLKEM_INVALID_PK : 0;
        } else {
            // lines 9-11: K' <- K-bar if c != c'. Whether c was valid is secret (Section 6.3), so
            // both words are loaded and one is selected with a mask. The compilers see that a mask
            // made from a comparison is all ones or all zeros, and both CUDA toolchains turned this
            // select into a choice between the addresses of K' and K-bar and a single load: a
            // memory access that depends on the secret. XORed with a word of device memory that
            // holds 0 (w.zero, which no compiler can know), the mask may be any value, and only the
            // bitwise combination of both loaded words computes the result.
            const std::uint32_t equal = team_or(t, diff) == 0 ? 1u : 0u;
            const std::uint32_t select = (0u - equal) ^ w.zero[0];                     // all ones iff c = c'
            const std::uint32_t keep = 0u - static_cast<std::uint32_t>(w.dk_check[t.op] == 0);   // public
            if (t.active && g < 8) {
                const std::uint32_t kp = reinterpret_cast<const std::uint32_t*>(K)[g];
                const std::uint32_t kb = reinterpret_cast<const std::uint32_t*>(w.kbar + t.op * 32)[g];
                reinterpret_cast<std::uint32_t*>(ss + t.op * 32)[g] = ((kp & select) | (kb & ~select)) & keep;
            }
            if (t.active && g == 0 && status) status[t.op] = w.dk_check[t.op];   // 0 or INVALID_SK
        }
        clear_local(t, 2 * k + 1);   // y^, u, v
    });
}

// K-PKE.Decrypt (Algorithm 15): m' <- ByteEncode1(Compress1(v' - NTT^-1(s^T o NTT(u'))))
template <class P>
auto decrypt_work(const Workspace& ws, const std::uint8_t* c_base, const std::uint8_t* dk_base, std::size_t n) {
    using S = Sizes<P>;
    constexpr unsigned k = P::k, du = P::du, dv = P::dv;
    std::uint8_t* msg = ws.msg;
    return Teams{n, (k + 1) * MLKEM_N, [=](const Team& t) OPQC_KERNEL_INLINE {
        std::uint16_t* u = t.local;                   // u', then NTT(u')   (k polynomials)
        std::uint16_t* x = t.local + k * MLKEM_N;     // s^T o NTT(u'), then its NTT^-1
        const std::uint8_t* c = buffer(c_base) + t.op * S::ct;
        const std::uint8_t* dk = buffer(dk_base) + t.op * S::dk;
        const unsigned g = t.g;

        // line 3: u' <- Decompress_du(ByteDecode_du(c1))
        for (unsigned i = 0; i < k; i++) {
            std::uint16_t chunk[8];
            mlkem_byte_decode8(chunk, c + 32 * du * i + du * g, du);
#pragma unroll
            for (unsigned j = 0; j < 8; j++) chunk[j] = mlkem_decompress(chunk[j], du);
            store_chunk(u + i * MLKEM_N, chunk, g);
        }
        t.barrier();

        // line 6: w <- v' - NTT^-1(s^T o NTT(u')), with line 5: s^ <- ByteDecode12(dk_PKE)
        // decoded where it is used
        ntt(t, u, k);
        std::uint16_t chunk[8];
        {
            std::uint16_t s_hat[k][8];
#pragma unroll
            for (unsigned i = 0; i < k; i++) mlkem_byte_decode8(s_hat[i], dk + 384 * i + 12 * g, 12);
            dot_chunk<k>(chunk, g, [&](unsigned j, unsigned i) { return s_hat[j][i]; },
                         [&](unsigned j, unsigned i) { return u[j * MLKEM_N + 8 * g + i]; });
        }
        store_chunk(x, chunk, g);
        t.barrier();
        invntt(t, x, 1);
        // line 4: v' <- Decompress_dv(ByteDecode_dv(c2))
        std::uint16_t v_prime[8];
        mlkem_byte_decode8(v_prime, c + S::c1 + dv * g, dv);
#pragma unroll
        for (unsigned j = 0; j < 8; j++) v_prime[j] = mlkem_decompress(v_prime[j], dv);
        load_chunk(chunk, x, g);
#pragma unroll
        for (unsigned j = 0; j < 8; j++) chunk[j] = mlkem_compress(mlkem_sub(v_prime[j], chunk[j]), 1);
        // line 7: m <- ByteEncode1(Compress1(w)): byte g of m
        std::uint8_t byte[1];
        mlkem_byte_encode8(byte, chunk, 1);
        if (t.active) msg[t.op * 32 + g] = byte[0];
        clear_local(t, k + 1);   // NTT(u'), s^T o NTT(u')
    }};
}

} // namespace
} // namespace openpqc::mlkem::gpu
