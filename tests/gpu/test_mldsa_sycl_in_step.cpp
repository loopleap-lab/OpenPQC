// Copyright (c) The OpenPQC project authors
// SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
//
// test_mldsa_sycl_in_step.cpp  --  the two functions of the ML-DSA backend's experiment IN_STEP
// (src/ML/DSA/sycl/mldsa_sycl_in_step.hpp) against the scheme's functions, on the host (no device)
//
// usage: test_mldsa_sycl_in_step [cases per parameter set and function = 2000000]
// hints_in_step against mldsa_hint_bit_unpack: the result, and h where it is not bottom, for well-formed hints
// (a fifth of the cases) and for hints with one of eight kinds of change, among them the two encodings of the
// same h that Algorithm 21 refuses (indices of a polynomial out of order; a nonzero byte after the last index).
// sample_in_ball_in_step against mldsa_sample_in_ball: c for random c~ with the 128 bytes of the backend, which
// must be enough, with fewer than tau, after which it must take the scheme's function, and with tau to 1.5 tau,
// where both must come up often.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "ML/DSA/math/mldsa_encode.h"
#include "ML/DSA/scheme/parameter_sets.hpp"
#include "ML/DSA/sycl/mldsa_sycl_in_step.hpp"

namespace {

using namespace openpqc::mldsa;
using gpu::hints_in_step;
using gpu::sample_in_ball_in_step;

template <class P>
constexpr int level = P::k == 4 ? 44 : P::k == 6 ? 65 : 87;

int failures = 0;
#define CHECK(cond)                                                                                     \
    do {                                                                                                \
        if (!(cond)) {                                                                                  \
            if (++failures <= 20) std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #cond); \
        }                                                                                               \
    } while (0)

struct Rng {   // SplitMix64
    std::uint64_t state;
    std::uint64_t operator()() {
        std::uint64_t z = state += 0x9E3779B97F4A7C15u;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9u;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBu;
        return z ^ (z >> 31);
    }
    unsigned below(unsigned n) { return static_cast<unsigned>((*this)() % n); }
};

// Well-formed hints (Algorithm 20): `total` indices in all, shared out among the K polynomials, ascending in each
template <unsigned K, unsigned Omega>
void well_formed(std::uint8_t* y, Rng& rng, unsigned total) {
    std::memset(y, 0, Omega + K);
    unsigned index = 0;
    for (unsigned i = 0; i < K; i++) {
        const unsigned left = total - index;
        const unsigned count = i + 1 == K ? left : std::min(left, rng.below(2 * Omega / K + 2));
        bool in[256] = {};
        for (unsigned placed = 0; placed < count;) {
            const unsigned v = rng.below(256);
            placed += in[v] ? 0u : 1u;
            in[v] = true;
        }
        for (unsigned v = 0; v < 256; v++) {
            if (in[v]) y[index++] = static_cast<std::uint8_t>(v);
        }
        y[Omega + i] = static_cast<std::uint8_t>(index);
    }
}

// The first position of a polynomial with two indices or more, from polynomial `start` on; Omega: there is none
template <unsigned K, unsigned Omega>
unsigned two_in_one(const std::uint8_t* y, unsigned start) {
    for (unsigned t = 0; t < K; t++) {
        const unsigned i = (start + t) % K, first = i == 0 ? 0u : y[Omega + i - 1];
        if (y[Omega + i] >= first + 2) return first;
    }
    return Omega;
}

template <class P>
void hints(Rng& rng, std::size_t cases) {
    constexpr unsigned K = P::k, Omega = P::omega;
    std::size_t accepted = 0, refused = 0, per_kind_refused[10] = {};
    for (std::size_t c = 0; c < cases; c++) {
        std::uint8_t y[Omega + K];
        const unsigned shape = rng.below(8);   // no index, as many as fit, or some
        well_formed<K, Omega>(y, rng, shape == 0 ? 0u : shape == 1 ? Omega : rng.below(Omega + 1));
        const unsigned kind = static_cast<unsigned>(c % 10), total = y[Omega + K - 1];
        const unsigned pair = two_in_one<K, Omega>(y, rng.below(K));
        switch (kind) {
        case 0:
        case 1: break;   // well-formed
        case 2:          // a nonzero byte after the last index: the same h
            if (total < Omega) y[total + rng.below(Omega - total)] = static_cast<std::uint8_t>(1 + rng.below(255));
            break;
        case 3:   // two neighbours of a polynomial in the other order: the same h
            if (pair < Omega) std::swap(y[pair], y[pair + 1]);
            break;
        case 4:   // an index equal to the one before it
            if (pair < Omega) y[pair + 1] = y[pair];
            break;
        case 5: {   // a count one more or one less
            const unsigned i = rng.below(K);
            y[Omega + i] = static_cast<std::uint8_t>(y[Omega + i] + (rng.below(2) != 0 ? 1 : 255));
            break;
        }
        case 6: y[Omega + rng.below(K)] = static_cast<std::uint8_t>(rng.below(Omega + 4)); break;   // any count
        case 7: y[rng.below(Omega)] = static_cast<std::uint8_t>(rng()); break;                      // any index
        case 8:   // one to four bytes, anywhere
            for (unsigned b = rng.below(4) + 1; b > 0; b--) y[rng.below(Omega + K)] = static_cast<std::uint8_t>(rng());
            break;
        default:   // every byte, with counts that are often possible
            for (unsigned b = 0; b < Omega; b++) y[b] = static_cast<std::uint8_t>(rng.below(4) == 0 ? rng() : 0);
            for (unsigned i = 0; i < K; i++) y[Omega + i] = static_cast<std::uint8_t>(rng.below(Omega + 2));
            break;
        }
        std::uint32_t h[MLDSA_N * K];
        const unsigned expected = mldsa_hint_bit_unpack(h, y, K, Omega);
        alignas(8) std::uint8_t bits[32 * K];
        std::memset(bits, 0xA5, sizeof bits);
        const unsigned result = hints_in_step<K, Omega>(bits, y);
        CHECK(result == expected);
        (expected == 0 ? accepted : refused)++;
        per_kind_refused[kind] += expected;
        if (expected != 0) continue;
        bool same = true;
        for (unsigned j = 0; j < MLDSA_N * K; j++) same = same && h[j] == ((bits[j / 8] >> (j % 8)) & 1u);
        CHECK(same);
    }
    std::printf("ML-DSA-%d hints: %zu cases, %zu accepted, %zu refused; refused of each kind of change:", level<P>,
                cases, accepted, refused);
    for (unsigned kind = 2; kind < 10; kind++) std::printf(" %zu", per_kind_refused[kind]);
    std::printf("\n");
    CHECK(accepted >= cases / 6 && per_kind_refused[0] == 0 && per_kind_refused[1] == 0);
    for (unsigned kind = 2; kind < 10; kind++) CHECK(per_kind_refused[kind] >= cases / 40);   // of cases / 10
}

template <class P>
void ball(Rng& rng, std::size_t cases) {
    constexpr unsigned Tau = P::tau, SeedBytes = P::lambda / 4;
    std::size_t all = 0, in_step_all = 0, in_step_some = 0, some = 0;
    for (std::size_t c = 0; c < cases; c++) {
        std::uint8_t buffer[SeedBytes + 8];
        for (std::uint8_t& b : buffer) b = static_cast<std::uint8_t>(rng());
        const std::uint8_t* c_tilde = buffer + c / 4 % 8;   // at any address
        const unsigned bytes = c % 4 == 0 ? 128 : c % 4 == 1 ? rng.below(Tau) : Tau + rng.below(Tau / 2 + 1);
        std::uint32_t expected[MLDSA_N], result[MLDSA_N];
        mldsa_sample_in_ball(expected, c_tilde, SeedBytes, Tau);
        std::memset(result, 0xA5, sizeof result);
        const bool in_step = sample_in_ball_in_step<Tau, SeedBytes>(result, c_tilde, bytes);
        CHECK(std::memcmp(result, expected, sizeof expected) == 0);
        if (bytes == 128) all++, in_step_all += in_step ? 1 : 0;
        if (bytes < Tau) CHECK(!in_step);   // fewer bytes than coefficients
        if (bytes >= Tau && bytes < 128) some++, in_step_some += in_step ? 1 : 0;
    }
    std::printf("ML-DSA-%d c: %zu cases; from the passes: %zu of %zu with 128 bytes, %zu of %zu with tau to 1.5 tau\n",
                level<P>, cases, in_step_all, all, in_step_some, some);
    CHECK(all >= cases / 4 && in_step_all == all);                            // 128 bytes are enough
    CHECK(in_step_some >= some / 10 && some - in_step_some >= some / 10);     // both ways, often
}

} // namespace

int main(int argc, char** argv) {
    const std::size_t cases = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 2000000;
    Rng rng{0x4F70656E505143u};
    hints<params::ML_DSA_44>(rng, cases);
    hints<params::ML_DSA_65>(rng, cases);
    hints<params::ML_DSA_87>(rng, cases);
    ball<params::ML_DSA_44>(rng, cases / 4);
    ball<params::ML_DSA_65>(rng, cases / 4);
    ball<params::ML_DSA_87>(rng, cases / 4);
    if (failures != 0) {
        std::fprintf(stderr, "%d checks failed\n", failures);
        return 1;
    }
    std::printf("all checks passed\n");
    return 0;
}
