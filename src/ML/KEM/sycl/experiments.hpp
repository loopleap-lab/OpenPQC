// Copyright (c) The OpenPQC project authors
// SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
//
// experiments.hpp  --  ML-KEM on SYCL devices: launch variants (builds with OPENPQC_PERF_EXPERIMENTS only)
//
// Other launches for the same bytes as the operations of mlkem_internal.hpp: the PRF outputs of Encaps and
// Decaps in one launch, and stages that do not depend on each other side by side in one launch. A context
// runs them after opqc_sycl_mlkem_set_experiment; an ordinary build does not include this file.
//
// Secrets: those of the stages they rearrange (kpke.hpp, mlkem_internal.hpp, pct.hpp).
// Design:  ../README.md, "GPU backend (`sycl/`)".
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

#include "ML/KEM/sycl/mlkem_internal.hpp"
#include "ML/KEM/sycl/pct.hpp"

namespace openpqc::mlkem::gpu {
namespace {

// Other launches for the same bytes, chosen per context with opqc_sycl_mlkem_set_experiment, in a build with
// OPENPQC_PERF_EXPERIMENTS. PRF_ONCE: the 2k + 1 PRF outputs of Encaps and Decaps in one launch for two.
// SIDE_BY_SIDE: stages that do not depend on each other share a launch, each kind of work in work-groups of its
// own, since a warp that held two kinds would run them one after the other:
//   KeyGen   G | SampleNTT with PRF | arithmetic | H(ek)                          4 launches for 5
//   Encaps   H(ek) and G with SampleNTT | PRF | encrypt                           4 for 6 (3 with PRF_ONCE)
//   Decaps   decrypt with the dk check, with J and with SampleNTT | G | PRF | encrypt   5 for 6 (4 with PRF_ONCE)
namespace experiment {

constexpr unsigned PRF_ONCE = 1, SIDE_BY_SIDE = 2;
static_assert(TEAMS * TEAM == HASH_GROUP, "teams and single work-items share a launch in work-groups of one size");

constexpr std::size_t whole_groups(std::size_t n) { return (n + HASH_GROUP - 1) / HASH_GROUP * HASH_GROUP; }

// f1(i) for i < n1 and f2(j) for j < n2 in one launch: the second kind starts at a work-group boundary
template <class F1, class F2>
void for_each_item_2(sycl::queue& q, std::size_t n1, F1 f1, std::size_t n2, F2 f2) {
    const std::size_t g1 = whole_groups(n1), g2 = whole_groups(n2);
    openpqc::gpu::launch_kernel(q, g1 + g2, HASH_GROUP, [=](sycl::nd_item<1> it) OPQC_KERNEL_INLINE {
        const std::size_t i = it.get_global_id(0);
        if (i < g1) {
            if (i < n1) f1(i);
        } else if (i - g1 < n2) {
            f2(i - g1);
        }
    });
}

// ft(team) for the n operations, as for_each_team, with f1(i) for i < n1, f2(i) for i < n2 and f3(i) for
// i < n3 in the same launch. Only the teams' work-groups reach barriers and use local memory.
template <class FT, class F1, class F2, class F3>
void for_each_team_and_items(sycl::queue& q, std::size_t n, std::size_t local_words, FT ft, std::size_t n1, F1 f1,
                             std::size_t n2, F2 f2, std::size_t n3, F3 f3) {
    const std::size_t g0 = (n + TEAMS - 1) / TEAMS * (TEAMS * TEAM), g1 = whole_groups(n1), g2 = whole_groups(n2),
                      g3 = whole_groups(n3);
    openpqc::gpu::launch_command_group(q, [&](sycl::handler& h) {
        sycl::local_accessor<std::uint16_t, 1> local(sycl::range<1>(TEAMS * local_words), h);
        h.parallel_for(sycl::nd_range<1>(g0 + g1 + g2 + g3, HASH_GROUP), [=](sycl::nd_item<1> it) OPQC_KERNEL_INLINE {
            const std::size_t i = it.get_global_id(0);
            if (i < g0) {
                const unsigned t = static_cast<unsigned>(it.get_local_id(0)) / TEAM;
                const std::size_t op = it.get_group(0) * TEAMS + t;
                ft(Team{it, op < n ? op : n - 1, static_cast<unsigned>(it.get_local_id(0)) % TEAM, op < n,
                        &local[t * local_words]});
            } else if (i < g0 + g1) {
                if (i - g0 < n1) f1(i - g0);
            } else if (i < g0 + g1 + g2) {
                if (i - g0 - g1 < n2) f2(i - g0 - g1);
            } else if (i - g0 - g1 - g2 < n3) {
                f3(i - g0 - g1 - g2);
            }
        });
    });
}

// The work-item of sample_matrix: entry t of the matrices
template <class P, bool Transposed>
auto sample_matrix_item(const std::uint8_t* rho_base, std::size_t rho_stride, std::uint16_t* matrix) {
    constexpr unsigned k = P::k;
    return [=](std::size_t t) OPQC_KERNEL_INLINE {
        const std::size_t op = t / (k * k);
        const unsigned e = static_cast<unsigned>(t % (k * k)), i = e / k, j = e % k;
        const std::uint64_t indices = Transposed ? (i | j << 8) : (j | i << 8);
        const std::uint8_t* rho = rho_base + op * rho_stride;
        std::uint64_t s[25];
        absorb<SHAKE128_RATE_WORDS, 4>(s, [&](unsigned w) { return load64(rho + 8 * w); });
        pad_and_permute<SHAKE128_RATE_WORDS, 4>(s, indices, 2, OPQC_SHAKE_SUFFIX);
        auto* out = reinterpret_cast<sycl::vec<std::uint32_t, 4>*>(matrix + t * MLKEM_N);
        std::uint64_t lo = 0, hi = 0;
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
            opqc_keccak_f1600(s);
        }
    };
}

// The work-item of prf for the polynomials 0 .. count - 1 of each operation, with the nonce of each its index:
// eta1 for the first eta1_count of them and eta2 for the others
template <class P>
auto prf_item(const Workspace& ws, unsigned count, unsigned eta1_count) {
    constexpr unsigned polys = 2 * P::k + 1, max_eta = P::eta1 > P::eta2 ? P::eta1 : P::eta2;
    const std::uint8_t* seeds = ws.seeds;
    std::uint8_t* out_base = ws.prf;
    return [=](std::size_t t) OPQC_KERNEL_INLINE {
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
    };
}

// y, then e1 and e2, of Encaps and Decaps: one launch, or the library's two
template <class P>
void prf_stage(sycl::queue& q, const Workspace& ws, std::size_t n, unsigned variant) {
    constexpr unsigned k = P::k;
    if (variant & PRF_ONCE) {
        for_each_item(q, n * (2 * k + 1), prf_item<P>(ws, 2 * k + 1, k));
    } else {
        prf<P, P::eta1>(q, ws, 0, 0, k, n);
        prf<P, P::eta2>(q, ws, k, k, k + 1, n);
    }
}

// Encaps: H(ek), then (K, r) <- G(m || H(ek)), in one work-item (hash_ek and encaps_seed)
template <class P>
auto encaps_hash_item(const Workspace& ws, const std::uint8_t* ek_base, const std::uint8_t* m) {
    constexpr unsigned words = Sizes<P>::ek / 8;
    std::uint8_t* seeds = ws.seeds;
    return [=](std::size_t op) OPQC_KERNEL_INLINE {
        const std::uint8_t* ek = ek_base + op * Sizes<P>::ek;
        std::uint64_t s[25];
        absorb<SHA3_256_RATE_WORDS, words>(s, [&](unsigned i) { return load64(ek + 8 * i); });
        pad_and_permute<SHA3_256_RATE_WORDS, words>(s, 0, 0, OPQC_SHA3_SUFFIX);
        const std::uint64_t h[4] = {s[0], s[1], s[2], s[3]};
        absorb<SHA3_512_RATE_WORDS, 8>(s, [&](unsigned i) { return i < 4 ? load64(m + op * 32 + 8 * i) : h[i - 4]; });
        pad_and_permute<SHA3_512_RATE_WORDS, 8>(s, 0, 0, OPQC_SHA3_SUFFIX);
#pragma unroll
        for (unsigned i = 0; i < 8; i++) store64(seeds + op * 64 + 8 * i, s[i]);
    };
}

// Decaps: the hash check of Section 7.3 and K-bar <- J(z || c) need nothing of the decrypted message, nor
// each other: a work-item for each (the first and the last third of decaps_hash)
template <class P>
auto decaps_check_item(const Workspace& ws, const std::uint8_t* dk_base) {
    using S = Sizes<P>;
    const Workspace w = ws;
    return [=](std::size_t op) OPQC_KERNEL_INLINE {
        const std::uint8_t* ek = dk_base + op * S::dk + S::dk_pke;
        const std::uint8_t* h = ek + S::ek;
        std::uint64_t s[25];
        absorb<SHA3_256_RATE_WORDS, S::ek / 8>(s, [&](unsigned i) { return load64(ek + 8 * i); });
        pad_and_permute<SHA3_256_RATE_WORDS, S::ek / 8>(s, 0, 0, OPQC_SHA3_SUFFIX);
        std::uint64_t diff = 0;
#pragma unroll
        for (unsigned i = 0; i < 4; i++) diff |= s[i] ^ load64(h + 8 * i);
        w.dk_check[op] = diff == 0 ? 0 : OPQC_SYCL_MLKEM_INVALID_SK;   // public
    };
}
template <class P>
auto decaps_reject_item(const Workspace& ws, const std::uint8_t* dk_base, const std::uint8_t* c_base) {
    using S = Sizes<P>;
    const Workspace w = ws;
    return [=](std::size_t op) OPQC_KERNEL_INLINE {
        const std::uint8_t* z = dk_base + op * S::dk + S::dk_pke + S::ek + 32;
        const std::uint8_t* c = c_base + op * S::ct;
        std::uint64_t s[25];
        constexpr unsigned zc = 4 + S::ct / 8;
        absorb<SHAKE256_RATE_WORDS, zc>(s, [&](unsigned i) { return i < 4 ? load64(z + 8 * i) : load64(c + 8 * (i - 4)); });
        pad_and_permute<SHAKE256_RATE_WORDS, zc>(s, 0, 0, OPQC_SHAKE_SUFFIX);
#pragma unroll
        for (unsigned i = 0; i < 4; i++) store64(w.kbar + op * 32 + 8 * i, s[i]);
    };
}

// Decaps: (K', r') <- G(m' || h), the middle third of decaps_hash, behind decrypt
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

// The team of decrypt
template <class P>
auto decrypt_team(const Workspace& ws, const std::uint8_t* c_base, const std::uint8_t* dk_base) {
    using S = Sizes<P>;
    constexpr unsigned k = P::k, du = P::du, dv = P::dv;
    std::uint8_t* msg = ws.msg;
    return [=](const Team& t) OPQC_KERNEL_INLINE {
        std::uint16_t* u = t.local;
        std::uint16_t* x = t.local + k * MLKEM_N;
        const std::uint8_t* c = buffer(c_base) + t.op * S::ct;
        const std::uint8_t* dk = buffer(dk_base) + t.op * S::dk;
        const unsigned g = t.g;
        for (unsigned i = 0; i < k; i++) {
            std::uint16_t chunk[8];
            mlkem_byte_decode8(chunk, c + 32 * du * i + du * g, du);
#pragma unroll
            for (unsigned j = 0; j < 8; j++) chunk[j] = mlkem_decompress(chunk[j], du);
            store_chunk(u + i * MLKEM_N, chunk, g);
        }
        t.barrier();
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
        std::uint16_t v_prime[8];
        mlkem_byte_decode8(v_prime, c + S::c1 + dv * g, dv);
#pragma unroll
        for (unsigned j = 0; j < 8; j++) v_prime[j] = mlkem_decompress(v_prime[j], dv);
        load_chunk(chunk, x, g);
#pragma unroll
        for (unsigned j = 0; j < 8; j++) chunk[j] = mlkem_compress(mlkem_sub(v_prime[j], chunk[j]), 1);
        std::uint8_t byte[1];
        mlkem_byte_encode8(byte, chunk, 1);
        if (t.active) msg[t.op * 32 + g] = byte[0];
        clear_local(t, k + 1);
    };
}

template <class P>
void keygen(sycl::queue& q, const Workspace& ws, std::uint8_t* ek, std::uint8_t* dk, const std::uint8_t* coins,
            std::size_t n, unsigned variant) {
    using S = Sizes<P>;
    constexpr unsigned k = P::k;
    keygen_seed<P>(q, ws, coins, n);
    if (variant & SIDE_BY_SIDE) {
        for_each_item_2(q, n * k * k, sample_matrix_item<P, false>(ws.seeds, 64, ws.matrix), n * 2 * k,
                        prf_item<P>(ws, 2 * k, 2 * k));
    } else {
        sample_matrix<P, false>(q, ws.seeds, 64, ws.matrix, n);
        prf<P, P::eta1>(q, ws, 0, 0, 2 * k, n);
    }
    keygen_arith<P>(q, ws, coins, ek, dk, n);
    hash_ek<P>(q, ek, S::ek, dk + S::dk_pke + S::ek, S::dk, n);
}

template <class P>
void encaps(sycl::queue& q, const Workspace& ws, std::uint8_t* c, std::uint8_t* ss, const std::uint8_t* ek,
            const std::uint8_t* m, std::int32_t* status, std::size_t n, unsigned variant) {
    using S = Sizes<P>;
    constexpr unsigned k = P::k;
    if (variant & SIDE_BY_SIDE) {
        for_each_item_2(q, n, encaps_hash_item<P>(ws, ek, m), n * k * k,
                        sample_matrix_item<P, true>(ek + 384 * k, S::ek, ws.matrix));
    } else {
        hash_ek<P>(q, ek, S::ek, ws.hek, 32, n);
        encaps_seed(q, ws, m, n);
        sample_matrix<P, true>(q, ek + 384 * k, S::ek, ws.matrix, n);
    }
    prf_stage<P>(q, ws, n, variant);
    encrypt<P, false>(q, ws, ek, m, c, ss, status, n);
}

template <class P>
void decaps(sycl::queue& q, const Workspace& ws, std::uint8_t* ss, const std::uint8_t* c, const std::uint8_t* dk,
            std::int32_t* status, std::size_t n, unsigned variant) {
    using S = Sizes<P>;
    constexpr unsigned k = P::k;
    const std::uint8_t* ek = dk + S::dk_pke;
    if (variant & SIDE_BY_SIDE) {
        for_each_team_and_items(q, n, (k + 1) * MLKEM_N, decrypt_team<P>(ws, c, dk), n, decaps_check_item<P>(ws, dk),
                                n, decaps_reject_item<P>(ws, dk, c), n * k * k,
                                sample_matrix_item<P, true>(ek + 384 * k, S::dk, ws.matrix));
        decaps_seed<P>(q, ws, dk, n);
    } else {
        decrypt<P>(q, ws, c, dk, n);
        decaps_hash<P>(q, ws, dk, c, status, n);
        sample_matrix<P, true>(q, ek + 384 * k, S::dk, ws.matrix, n);
    }
    prf_stage<P>(q, ws, n, variant);
    encrypt<P, true>(q, ws, ek, ws.msg, const_cast<std::uint8_t*>(c), ss, status, n);
}

// keygen_pct with the Encaps and Decaps of a launch variant: the same fills, verdicts and count
template <class P>
void keygen_pct(sycl::queue& q, const Workspace& ws, const std::uint8_t* ek, const std::uint8_t* dk,
                const std::uint8_t* m, std::size_t n, unsigned variant) {
    q.fill(ws.pct_status, std::int32_t{OPENPQC_ERR_PCT}, 2 * n);
    q.memset(ws.pct_k, 0x00, 32 * n);
    q.memset(ws.pct_k + 32 * n, 0xFF, 32 * n);
    encaps<P>(q, ws, ws.pct_ct, ws.pct_k, ek, m, ws.pct_status, n, variant);
    decaps<P>(q, ws, ws.pct_k + 32 * n, ws.pct_ct, dk, ws.pct_status + n, n, variant);
    const Workspace w = ws;
    for_each_item(q, n, [=](std::size_t op) {
        const std::uint8_t* K = w.pct_k + op * 32;
        const std::uint8_t* K_prime = w.pct_k + (n + op) * 32;
        std::uint32_t diff = 0;
#pragma unroll
        for (unsigned i = 0; i < 32; i++) diff |= static_cast<std::uint32_t>(K[i] ^ K_prime[i]);
        const bool passed = diff == 0 && w.pct_status[op] == 0 && w.pct_status[n + op] == 0;
        w.pct_status[op] = passed ? 0 : std::int32_t{OPENPQC_ERR_PCT};
        if (passed) {
            sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>(w.pct_passes[0])
                    .fetch_add(1u);
        }
    });
}

// The variant that the contexts created from now on start with: the library's launches, unless a test program
// has given another to opqc_sycl_mlkem_testing_set_initial_experiment, so that all its contexts run on a variant,
// the self-test of create included.
std::atomic<unsigned> initial_experiment{0};

// The variants that a context takes: both on a GPU, whatever its vendor; PRF_ONCE alone on any other device.
// Stages that share a launch keep a GPU busy that the library's launches leave idle; on the one CPU device
// measured, AdaptiveCpp's OpenMP host device, they made calls of 512 operations and more slower (Decaps of 4,096:
// 2.1 to 2.5 times the library's time), though calls of up to 32 faster. PRF_ONCE was never slower.
constexpr unsigned taken_on(bool gpu) { return gpu ? PRF_ONCE | SIDE_BY_SIDE : PRF_ONCE; }
// Whether the contexts created from now on take every variant on a device that is no GPU too: not unless a
// program that measures the variants, or tests them, has said so (opqc_sycl_mlkem_testing_set_any_device).
std::atomic<bool> any_device{false};

} // namespace experiment

} // namespace
} // namespace openpqc::mlkem::gpu
