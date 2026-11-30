// Copyright (c) The OpenPQC project authors
// SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
//
// polynomials.hpp  --  ML-DSA on SYCL devices: polynomial arithmetic shared out over a team of work-items
//
// FIPS 204, Algorithms 41 and 42 (NTT, NTT^-1) and the entries of A^ o v^ (Algorithm 48) as the arithmetic
// stages run them: a team of 32 work-items per operation, each with the coefficients 8g .. 8g+7, layer by
// layer in local memory or in registers. The butterflies are the math core's (ML/DSA/math), as in the CPU
// library's scheme/polynomials.hpp.
//
// Secrets: the polynomials in local memory, which the stages clear before they end (clear_local).
// Design:  ../README.md, "GPU backend".
#pragma once

#include <cstddef>
#include <cstdint>

#include "ML/DSA/math/mldsa_field.h"
#include "ML/DSA/math/mldsa_ntt.h"
#include "ML/DSA/sycl/workspace.hpp"

namespace openpqc::mldsa::gpu {
namespace {

// The 8-coefficient chunk g of a polynomial (in local memory or the workspace)
inline void load_chunk(std::uint32_t out[8], const std::uint32_t* poly, unsigned g) {
#pragma unroll
    for (unsigned x = 0; x < 8; x++) out[x] = poly[8 * g + x];
}
inline void store_chunk(std::uint32_t* poly, const std::uint32_t in[8], unsigned g) {
#pragma unroll
    for (unsigned x = 0; x < 8; x++) poly[8 * g + x] = in[x];
}

// ---- NTTs of a team
//
// NTT (Algorithm 41) and NTT^-1 (Algorithm 42) of `count` polynomials, BATCH at a time.
// in(p, chunk) provides chunk g of input polynomial p, and out(p, chunk) receives chunk g
// of its transform. If `work` is false (a padding team, or a team whose attempt has been
// rejected), the team only takes part in the barriers. The team's local memory is free
// when transform starts and ends. There are two implementations (the experiments in
// ML/DSA/README.md compare them):
//
//  * layered: the polynomials go to local memory, and the team computes one layer
//    after the other, 4 butterflies per work-item, with a barrier after each layer;
//  * in registers (the default, except on Intel GPUs under DPC++, see NTT_IN_REGISTERS):
//    each work-item keeps 8 coefficients of a polynomial in registers and computes the
//    butterflies that combine two of its own coefficients. Three ways to give out the
//    coefficients (mappings) each make three layers local:
//
//      STRIDE32   work-item g holds coefficients g + 32x              len 128, 64, 32
//      STRIDE4    work-item g holds 32 (g / 4) + g % 4 + 4x           len 16, 8, 4
//      CHUNK      work-item g holds 8g + x (its chunk)                len 4, 2, 1
//
//    (x = 0..7), so an NTT needs three exchanges of the coefficients through local memory
//    (four barriers per pass) instead of eight passes (ten barriers); it starts and ends in
//    CHUNK, the mapping of in and out.

// Which of the two the kernels use. The NTT in registers was faster on an NVIDIA GPU (RTX
// 3050: Sign 9-18 % faster), the layered NTT on an Intel GPU (Iris Xe: 0-11 % faster).
// DPC++ compiles the device code for Intel GPUs (SPIR-V) apart from that for NVIDIA GPUs, and
// defines __SPIR__ there; AdaptiveCpp compiles one generic binary for all devices, which uses
// the NTT in registers. OPENPQC_MLDSA_SYCL_NTT_LAYERED / _REGISTERS choose one for all devices.
#if defined(OPENPQC_MLDSA_SYCL_NTT_LAYERED)
constexpr bool NTT_IN_REGISTERS = false;
#elif defined(OPENPQC_MLDSA_SYCL_NTT_REGISTERS)
constexpr bool NTT_IN_REGISTERS = true;
#elif defined(__SPIR__)
constexpr bool NTT_IN_REGISTERS = false;
#else
constexpr bool NTT_IN_REGISTERS = true;
#endif

template <bool Inverse, class In, class Out>
OPQC_KERNEL_INLINE inline void transform_layered(const Team& t, unsigned count, In in, Out out, bool work) {
    std::uint32_t* const local = t.local;
    for (unsigned first = 0; first < count; first += BATCH) {
        const unsigned n = count - first < BATCH ? count - first : BATCH;
        t.barrier();
        if (work) {
            for (unsigned p = 0; p < n; p++) {
                std::uint32_t chunk[8];
                in(first + p, chunk);
                store_chunk(local + MLDSA_N * p, chunk, t.g);
            }
        }
        t.barrier();
        for (unsigned step = 1; step <= 8; step++) {
            if (work) {
                const unsigned layer = Inverse ? 9 - step : step;   // NTT^-1 runs the layers backwards
                for (unsigned p = 0; p < n; p++) {
#pragma unroll
                    for (unsigned i = 0; i < 128 / TEAM; i++) {
                        if constexpr (Inverse) mldsa_invntt_butterfly(local + MLDSA_N * p, layer, t.g + TEAM * i);
                        else mldsa_ntt_butterfly(local + MLDSA_N * p, layer, t.g + TEAM * i);
                    }
                }
            }
            t.barrier();
        }
        if (work) {
            for (unsigned p = 0; p < n; p++) {
                std::uint32_t chunk[8];
                load_chunk(chunk, local + MLDSA_N * p, t.g);
                if constexpr (Inverse) {
#pragma unroll
                    for (unsigned x = 0; x < 8; x++) chunk[x] = mldsa_mul(MLDSA_INV_256, chunk[x]);   // lines 21-23
                }
                out(first + p, chunk);
            }
        }
    }
}

enum Mapping { STRIDE32, STRIDE4, CHUNK };

// The coefficient held by register x of work-item g, and the distance in coefficients
// between neighbouring registers
template <Mapping M>
OPQC_KERNEL_INLINE inline unsigned coefficient(unsigned g, unsigned x) {
    if constexpr (M == STRIDE32) return g + 32 * x;
    else if constexpr (M == STRIDE4) return 32 * (g / 4) + g % 4 + 4 * x;
    else return 8 * g + x;
}
template <Mapping M>
inline constexpr unsigned register_stride = M == STRIDE32 ? 32 : M == STRIDE4 ? 4 : 1;

// Where coefficient j is kept in local memory: in row j / 32, at column (j % 32) XOR
// f(row) with f(b) = b XOR 4b. Every mapping then has its 32 work-items read or write 32
// different memory banks: STRIDE32 one row, STRIDE4 and CHUNK four columns of eight rows,
// which f spreads over all banks (the plain layout would serialize them 8-fold). Unused where
// the layered NTT is chosen (Intel GPUs under DPC++).
[[maybe_unused]] OPQC_KERNEL_INLINE inline unsigned local_index(unsigned j) {
    const unsigned row = j / 32;
    return 32 * row + ((j % 32) ^ ((row ^ (row << 2)) & 31));
}

// The butterflies of layer Layer (len = 256 >> Layer) for the coefficients r of work-item
// g in mapping M, where both coefficients of every pair are the work-item's own (pairs
// d = len / stride registers apart). The pair's block is j / (2 len).
template <bool Inverse, Mapping M, unsigned Layer>
OPQC_KERNEL_INLINE inline void layer_in_registers(std::uint32_t r[8], unsigned g) {
    constexpr unsigned len = MLDSA_N >> Layer, d = len / register_stride<M>;
    static_assert(d == 1 || d == 2 || d == 4, "the layer is not local in this mapping");
#pragma unroll
    for (unsigned x = 0; x < 8; x++) {
        if (x & d) continue;   // x + d is the upper coefficient of the pair
        const unsigned block = coefficient<M>(g, x) / (2 * len);
        if constexpr (Inverse) mldsa_inv_butterfly(&r[x], &r[x + d], mldsa_invntt_zeta(Layer, block));
        else mldsa_butterfly(&r[x], &r[x + d], mldsa_ntt_zeta(Layer, block));
    }
}

// The 8 coefficients c of work-item g in mapping M, to and from polynomial p of the team's
// local memory
template <Mapping M>
OPQC_KERNEL_INLINE inline void to_local(const Team& t, unsigned p, const std::uint32_t c[8]) {
#pragma unroll
    for (unsigned x = 0; x < 8; x++) t.local[MLDSA_N * p + local_index(coefficient<M>(t.g, x))] = c[x];
}
template <Mapping M>
OPQC_KERNEL_INLINE inline void from_local(const Team& t, unsigned p, std::uint32_t c[8]) {
#pragma unroll
    for (unsigned x = 0; x < 8; x++) c[x] = t.local[MLDSA_N * p + local_index(coefficient<M>(t.g, x))];
}

// Three layers of the forward NTT (Layer, Layer + 1, Layer + 2) or of NTT^-1 (Layer,
// Layer - 1, Layer - 2) that are local in mapping M; Layers = 2 for the last two
template <bool Inverse, Mapping M, unsigned Layer, unsigned Layers = 3>
OPQC_KERNEL_INLINE inline void layers_in_registers(std::uint32_t c[8], unsigned g) {
    layer_in_registers<Inverse, M, Layer>(c, g);
    layer_in_registers<Inverse, M, Inverse ? Layer - 1 : Layer + 1>(c, g);
    if constexpr (Layers == 3) layer_in_registers<Inverse, M, Inverse ? Layer - 2 : Layer + 2>(c, g);
}

// A pass of BATCH polynomials, in four steps separated by barriers. Each step takes a
// polynomial's 8 coefficients of a work-item from local memory in one mapping, computes the
// layers that are local in it, and writes them back to the same places -- no other
// work-item reads them before the next barrier -- or, in the first and last step, gets them
// from in() and gives them to out(). Only one polynomial's coefficients are in registers at
// a time, and none across a barrier.
template <bool Inverse, class In, class Out>
OPQC_KERNEL_INLINE inline void transform_in_registers(const Team& t, unsigned count, In in, Out out, bool work) {
    const unsigned g = t.g;
    constexpr Mapping middle_in = Inverse ? STRIDE4 : STRIDE32, middle_out = Inverse ? STRIDE32 : STRIDE4;
    for (unsigned first = 0; first < count; first += BATCH) {
        const unsigned n = count - first < BATCH ? count - first : BATCH;
        const auto step = [&](auto body) OPQC_KERNEL_INLINE {   // body(c, p) for the pass's polynomials
            t.barrier();
            if (!work) return;
#pragma unroll
            for (unsigned p = 0; p < BATCH; p++) {
                if (p >= n) break;
                std::uint32_t c[8];
                body(c, p);
            }
        };
        step([&](std::uint32_t c[8], unsigned p) OPQC_KERNEL_INLINE {
            in(first + p, c);
            if constexpr (Inverse) layers_in_registers<true, CHUNK, 8>(c, g);   // len 1, 2, 4
            to_local<CHUNK>(t, p, c);
        });
        step([&](std::uint32_t c[8], unsigned p) OPQC_KERNEL_INLINE {
            from_local<middle_in>(t, p, c);
            if constexpr (Inverse) layers_in_registers<true, STRIDE4, 5, 2>(c, g);   // len 8, 16
            else layers_in_registers<false, STRIDE32, 1>(c, g);                     // len 128, 64, 32
            to_local<middle_in>(t, p, c);
        });
        step([&](std::uint32_t c[8], unsigned p) OPQC_KERNEL_INLINE {
            from_local<middle_out>(t, p, c);
            if constexpr (Inverse) layers_in_registers<true, STRIDE32, 3>(c, g);    // len 32, 64, 128
            else layers_in_registers<false, STRIDE4, 4>(c, g);                      // len 16, 8, 4
            to_local<middle_out>(t, p, c);
        });
        step([&](std::uint32_t c[8], unsigned p) OPQC_KERNEL_INLINE {
            from_local<CHUNK>(t, p, c);
            if constexpr (Inverse) {
#pragma unroll
                for (unsigned x = 0; x < 8; x++) c[x] = mldsa_mul(MLDSA_INV_256, c[x]);   // lines 21-23
            } else {
                layers_in_registers<false, CHUNK, 7, 2>(c, g);                          // len 2, 1
            }
            out(first + p, c);
        });
    }
}

template <bool Inverse, class In, class Out>
OPQC_KERNEL_INLINE inline void transform(const Team& t, unsigned count, In in, Out out, bool work) {
    if constexpr (NTT_IN_REGISTERS) transform_in_registers<Inverse>(t, count, in, out, work);
    else transform_layered<Inverse>(t, count, in, out, work);
}

// Chunk g of entry i of A^ o v^ (Algorithm 48) for the row A_row = A^[i, 0 .. L): the
// products are added up in 64 bits and reduced once, as matrix_vector_ntt does on
// the CPU (scheme/polynomials.hpp)
template <unsigned L>
inline void row_chunk(std::uint32_t out[8], const std::uint32_t* A_row, const std::uint32_t* v, unsigned g) {
    std::uint64_t acc[8] = {};
    for (unsigned j = 0; j < L; j++) {
        std::uint32_t a[8], b[8];
        load_chunk(a, A_row + MLDSA_N * j, g);
        load_chunk(b, v + MLDSA_N * j, g);
#pragma unroll
        for (unsigned x = 0; x < 8; x++) acc[x] += static_cast<std::uint64_t>(a[x]) * b[x];
    }
#pragma unroll
    for (unsigned x = 0; x < 8; x++) out[x] = mldsa_reduce64(acc[x]);
}

} // namespace
} // namespace openpqc::mldsa::gpu
