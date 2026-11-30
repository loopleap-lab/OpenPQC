// Copyright (c) The OpenPQC project authors
// SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
//
// polynomials.hpp  --  ML-KEM on SYCL devices: polynomial arithmetic shared out over a team of work-items
//
// FIPS 203, Algorithms 8 to 11 (SamplePolyCBD, NTT, NTT^-1, the products in T_q) as the arithmetic stages
// run them: a team of 32 work-items per operation, each with the coefficients 8g .. 8g+7. The butterflies
// and the base-case products are the math core's (ML/KEM/math), as in the CPU library's
// scheme/polynomials.hpp.
//
// Secrets: the polynomials in local memory, which clear_local wipes before a kernel ends.
// Design:  ../README.md, "GPU backend (`sycl/`)".
#pragma once

#include <cstdint>

#include "ML/KEM/math/mlkem_field.h"
#include "ML/KEM/math/mlkem_ntt.h"
#include "ML/KEM/math/mlkem_sample.h"
#include "ML/KEM/sycl/workspace.hpp"

namespace openpqc::mlkem::gpu {
namespace {

// The arithmetic stages run a team of 32 work-items per operation, 4 teams per
// work-group. Polynomials that must be shared within a team (NTT inputs and
// outputs) live in local memory. Work-item g of a team owns the 8
// coefficients 8g .. 8g+7 (one 8-coefficient chunk of mlkem_encode.h) for
// all coefficient-wise steps, and performs butterflies g, g+32, g+64, g+96 of
// every NTT layer.

// Coefficients 8g .. 8g+7 of SamplePolyCBD_eta(B) (FIPS 203, Algorithm 8), where B
// is a PRF output: they use the 16 eta bits starting at byte 2 eta g.
template <unsigned Eta>
inline void cbd_chunk(std::uint16_t out[8], const std::uint8_t* B, unsigned g) {
    std::uint8_t bytes[2 * Eta];
#pragma unroll
    for (unsigned b = 0; b < 2 * Eta; b++) bytes[b] = B[2 * Eta * g + b];
#pragma unroll
    for (unsigned x = 0; x < 8; x++) out[x] = mlkem_cbd_coefficient(bytes, Eta, x);
}

// NTT (Algorithm 9) of `count` polynomials in local memory, layer by layer
inline void ntt(const Team& t, std::uint16_t* polys, unsigned count) {
    for (unsigned layer = 1; layer <= 7; layer++) {
        for (unsigned p = 0; p < count; p++) {
#pragma unroll
            for (unsigned b = t.g; b < 128; b += TEAM) mlkem_ntt_butterfly(polys + 256 * p, layer, b);
        }
        t.barrier();
    }
}

// NTT^-1 (Algorithm 10) of `count` polynomials in local memory, including the
// final multiplication by 128^-1
inline void invntt(const Team& t, std::uint16_t* polys, unsigned count) {
    for (unsigned layer = 7; layer >= 1; layer--) {
        for (unsigned p = 0; p < count; p++) {
#pragma unroll
            for (unsigned b = t.g; b < 128; b += TEAM) mlkem_invntt_butterfly(polys + 256 * p, layer, b);
        }
        t.barrier();
    }
    for (unsigned p = 0; p < count; p++) {
#pragma unroll
        for (unsigned x = 0; x < 8; x++) {
            std::uint16_t& c = polys[256 * p + 8 * t.g + x];
            c = mlkem_mul(c, MLKEM_INV_128);
        }
    }
    t.barrier();
}

// Coefficients 8g .. 8g+7 of sum_{j < K} a_j x_Tq b_j (Algorithm 11 summed over j,
// Section 2.4.7): the base-case products of the pairs 4g .. 4g+3, accumulated
// without reduction and reduced once (mlkem_basemul_acc). a(j, x) and b(j, x)
// return coefficient 8g + x of a_j and b_j; x is a constant after unrolling, so
// chunks held in registers are indexed directly.
template <unsigned K, class A, class B>
inline void dot_chunk(std::uint16_t out[8], unsigned g, A a, B b) {
#pragma unroll
    for (unsigned pair = 0; pair < 4; pair++) {
        std::uint32_t c0 = 0, c1 = 0;
#pragma unroll
        for (unsigned j = 0; j < K; j++) {
            mlkem_basemul_acc(&c0, &c1, a(j, 2 * pair), a(j, 2 * pair + 1), b(j, 2 * pair), b(j, 2 * pair + 1),
                              mlkem_gammas[4 * g + pair]);
        }
        out[2 * pair] = mlkem_mod_q(c0);
        out[2 * pair + 1] = mlkem_mod_q(c1);
    }
}

// The 8-coefficient chunk g of a polynomial in local memory
inline void load_chunk(std::uint16_t out[8], const std::uint16_t* poly, unsigned g) {
#pragma unroll
    for (unsigned x = 0; x < 8; x++) out[x] = poly[8 * g + x];
}
inline void store_chunk(std::uint16_t* poly, const std::uint16_t in[8], unsigned g) {
#pragma unroll
    for (unsigned x = 0; x < 8; x++) poly[8 * g + x] = in[x];
}

// OR of `value` over the team (all must call it), and the clearing of the team's
// polynomials in local memory before the kernel ends (Core/sycl/opqc_sycl_team.hpp)
inline std::uint32_t team_or(const Team& t, std::uint16_t value) {
    return openpqc::gpu::team_or(t, value);
}
inline void clear_local(const Team& t, unsigned count) {
    openpqc::gpu::clear_local<MLKEM_N>(t, count);
}

} // namespace
} // namespace openpqc::mlkem::gpu
