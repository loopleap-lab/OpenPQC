// Copyright (c) The OpenPQC project authors
// SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
//
// mldsa_sycl.cpp  --  batched ML-DSA (FIPS 204) on GPUs with SYCL 2020
//
// Runs many independent ML-DSA operations at once on a SYCL device, compiled with
// Intel DPC++ or AdaptiveCpp (tested on NVIDIA and Intel GPUs and on CPUs; AMD GPUs
// untested). The results are byte-identical to the CPU library, whose C11 math core
// (Core/opqc_keccak.h, Core/opqc_sha3.h, ML/DSA/math) the kernels run. This file
// decides who computes what, as the ML-KEM backend does (ML/KEM/sycl/mlkem_sycl.cpp).
//
// Secrets: zeroized in the workspace after every call and in local memory before
//          every arithmetic stage ends; what is public follows the CPU code, and the
//          kernels branch on nothing else derived from secrets (Workspace).
// Design:  ../README.md, "GPU backend".

// Compiled as part of the library: the header-only C++ layers it uses get the library's names (Core/abi.hpp).
#define OPENPQC_LIBRARY_TRANSLATION_UNIT 1

// Whether create runs the known-answer self-test (self_test: one KeyGen, one deterministic signature, and the
// verification of it and of a tampered copy, on the device, against the CPU library's answers). In FIPS 140-3
// mode, as the other two backends do: FIPS 140-3 asks a module to test an algorithm before it uses it (IG 10.3.A),
// and the compilers of device code have been seen to miscompile code like this, some of them at run time on the
// machine that runs it. And where the developer definition OPENPQC_MLDSA_SYCL_CREATE_SELF_TEST is given (the
// white-box test test_mldsa_sycl_faults; no target of the libraries defines it). Without it, the self-test and its
// answers are not compiled at all, so that no library of an ordinary build holds them (test gpu_self_test), and
// only the tests compare the device's results with the CPU library's.
#if defined(OPENPQC_FIPS140_3) || defined(OPENPQC_MLDSA_SYCL_CREATE_SELF_TEST)
#define OPQC_MLDSA_SYCL_SELF_TEST 1
#else
#define OPQC_MLDSA_SYCL_SELF_TEST 0
#endif

#include "ML/DSA/sycl/openpqc_mldsa_sycl.h"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <array>
#if defined(OPENPQC_MLDSA_SYCL_EXPERIMENTS)
#include <atomic>
#endif
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "Core/opqc_platform.h"
#include "Core/opqc_sha3.h"
#include "Core/sycl/opqc_sycl_backends.hpp"
#include "Core/sycl/opqc_sycl_context.hpp"
#include "Core/sycl/opqc_sycl_messages.hpp"
#include "Core/sycl/opqc_sycl_runtime.hpp"
#include "Core/sycl/opqc_sycl_sponge.hpp"
#include "Core/sycl/opqc_sycl_team.hpp"
#include "ML/DSA/math/mldsa_encode.h"
#include "ML/DSA/math/mldsa_field.h"
#include "ML/DSA/math/mldsa_ntt.h"
#include "ML/DSA/math/mldsa_rounding.h"
#include "ML/DSA/math/mldsa_sample.h"
#include "ML/DSA/openpqc_mldsa.h"
#include "ML/DSA/scheme/encoding.hpp"
#include "ML/DSA/scheme/mldsa_internal.hpp"
#include "ML/DSA/scheme/parameter_sets.hpp"
#if defined(OPENPQC_MLDSA_SYCL_EXPERIMENTS)
#include "ML/DSA/sycl/mldsa_sycl_in_step.hpp"
#endif
#if OPQC_MLDSA_SYCL_SELF_TEST
#include "ML/DSA/sycl/mldsa_sycl_self_test.hpp"
#endif

namespace openpqc::mldsa::gpu {
namespace {

using openpqc::gpu::absorb;
using openpqc::gpu::absorb_and_pad;
using openpqc::gpu::buffer;
using openpqc::gpu::load64;
using openpqc::gpu::Messages;   // the messages of a call (Core/sycl/opqc_sycl_messages.hpp)
using openpqc::gpu::pad_and_permute;
using openpqc::gpu::SHAKE128_RATE_WORDS;
using openpqc::gpu::SHAKE256_RATE_WORDS;
using openpqc::gpu::store64;
using openpqc::gpu::Store16;
using openpqc::gpu::workspace;

constexpr unsigned HASH_GROUP = 128;   // work-group size of the hashing stages
constexpr unsigned TEAM = 32;          // work-items per operation in the arithmetic stages
constexpr unsigned TEAMS = 4;          // operations per work-group in the arithmetic stages
// Polynomials per pass of the NTT (transform): 2 was fastest on the RTX 3050 for every
// parameter set; 4 needs too many registers for the NTT in registers (ML/DSA/README.md)
#if defined(OPENPQC_MLDSA_SYCL_BATCH)    // for experiments
constexpr unsigned BATCH = OPENPQC_MLDSA_SYCL_BATCH;
#else
constexpr unsigned BATCH = 2;
#endif
constexpr unsigned COPY_LANES = 32;    // work-items per signature when copying it

// bytes per signature in the workspace: the signature size rounded up to whole words
template <class P>
inline constexpr std::size_t sig_stride = (Sizes<P>::sig + 7) / 8 * 8;

} // namespace

// The types of the members of the C API's context (opqc_sycl_mldsa, below) are outside the
// anonymous namespace, so that a type with external linkage has no member of a type without
// (GCC: -Wsubobject-linkage)

// Device workspace: struct of arrays over the operations of one launch. A "slot" is
// one attempt of the signing loop (Sign) or one operation (Verify); there are as many
// slots as operations per launch. Between the stages, intermediate values wait here;
// the secret ones are zeroized at the end of every call (FIPS 204, Section 3.6.3; the
// sections each operation zeroizes: SIGN_SECTIONS and the others, below). What is public
// follows the CPU code (scheme/mldsa_internal.hpp): rho and A^, the rejection decisions
// and c~ of every attempt, z and h of the attempt that succeeds, and whether sk is well
// formed; the kernels branch on nothing else derived from secrets.
struct Workspace {
    // per operation
    std::uint8_t* seeds;       // 128 B: (rho, rho', K) of KeyGen                              secret
    std::uint8_t* coins;       // 32 B: xi or rnd from opqc_randombytes                         secret
    std::uint32_t* matrix;     // k l polynomials: A^                                           public
    std::uint32_t* secrets;    // l + 2k polynomials: s1 and s2 as bytes, s1^ (KeyGen); s1^, s2^, t0^ (Sign)  secret
    std::uint8_t* mu;          // 64 B: mu (Sign, Verify), zeroized after every call            public
    std::uint8_t* tr;          // 64 B: tr = H(pk) of a key (Verify)                            public
    std::uint8_t* rho_pp;      // 64 B: rho'' (Sign)                                            secret
    std::uint32_t* lists;      // 2 x max_batch: the unfinished signatures of this round and the next
    // per slot
    std::uint8_t* ybytes;      // l 32 c B: the ExpandMask output (Sign)                        secret
    std::uint32_t* scratch;    // l + k polynomials: y^ and w - cs2 (Sign); z^ and t1^ (Verify)  secret
    std::uint32_t* w;          // k polynomials: w (Sign); the hint h as k x 256 bits (Verify)  secret
    std::uint8_t* w1;          // w1Encode(w1)                                                  secret
    std::uint32_t* c;          // 1 polynomial: c = SampleInBall(c~)                            public
    std::uint8_t* sig;         // sig_stride B: the signature of the attempt (Sign)            secret
    std::uint32_t* flags;      // 2 words: result of the attempt (Sign); checks (Verify)        public
    // per operation
    std::uint32_t* bad_key;    // 4 B: 1 if s1 or s2 of the key is out of range (Sign)          public
    // per operation, only in a build with the pair-wise consistency test (keygen_pct)
    std::uint8_t* pct_zero;    // 32 B: zeros (rnd of the test's signatures, and its messages' offsets)  public
    std::uint8_t* pct_sig;     // sig_stride B: the test's signature                            secret
    std::int32_t* pct_status;  // 4 B: the test's result                                        public
    // per call
    std::uint8_t* ctx;         // 256 B: the context string                                     public
    std::uint32_t* count;      // signing: [0] signatures left for the next round, [1]          public
                               // signatures finished in the round, [2] signatures that reached
                               // the signing limit (Appendix C), [3] signatures whose key was
                               // refused; KeyGen's test: [0] failures, [1] passes
};

// Whether KeyGen tests the pair-wise consistency of every key pair it makes (keygen_pct): in FIPS 140-3 mode,
// since a module must test every key pair it generates (FIPS 140-3 IG 10.3.A), and in a test object that defines
// OPENPQC_MLDSA_KEYGEN_PCT itself (the white-box test test_mldsa_sycl_faults; outside FIPS mode the build gives
// that definition to no library)
#if defined(OPENPQC_MLDSA_KEYGEN_PCT) || defined(OPENPQC_FIPS140_3)
constexpr bool KEYGEN_PCT = true;
#else
constexpr bool KEYGEN_PCT = false;
#endif
// Whether create runs the known-answer self-test (self_test; OPQC_MLDSA_SYCL_SELF_TEST, above), for the tests: the
// code itself uses the preprocessor's answer
[[maybe_unused]] constexpr bool CREATE_SELF_TEST = OPQC_MLDSA_SYCL_SELF_TEST != 0;

// The scheduling of the signing loop (see sign, below). On the RTX 3050, these
// defaults were within 9 % of the best setting measured for every batch size from 8 to
// 4096 and every parameter set: about 512 attempts per round keep it busy without slowing
// the round down (ML/DSA/README.md).
struct Schedule {
    unsigned max_attempts = 16;  // attempts per signature and round, at most
    std::size_t fill = 512;      // attempts per round the device should have, at least
    // The bound of the loop (Appendix C, as NIST's errata correct it). The C API never changes
    // it; only a white-box test lowers it, to reach the end of the loop, as the CPU library's
    // tests do with sign_mu<P, MaxAttempts>.
    unsigned bound = max_signing_attempts;
};

struct SignStats {
    std::size_t rounds = 0, attempts = 0;
    std::size_t limit = 0;          // signatures that reached the signing limit (all zeros)
    std::size_t invalid_keys = 0;   // signatures whose key was refused (all zeros)
};

namespace {

// ------------------------------------------------------------------ launching

// The launch helpers of Core/sycl/opqc_sycl_team.hpp with ML-DSA's shape: hashing
// stages in work-groups of HASH_GROUP, arithmetic stages with TEAMS teams of TEAM
// work-items per work-group and BATCH polynomials of 32-bit coefficients in local
// memory per team.
using Team = openpqc::gpu::Team<std::uint32_t, TEAM>;

template <class F>
void for_each_item(sycl::queue& q, std::size_t n, F f) {
    openpqc::gpu::for_each_item<HASH_GROUP>(q, n, f);
}

template <class F>
void for_each_team(sycl::queue& q, std::size_t n, F f) {
    openpqc::gpu::for_each_team<std::uint32_t, TEAM, TEAMS>(q, n, BATCH * MLDSA_N, f);
}

// The work of a stage, apart from its launch: f(i) for every i < n (Items, a hashing stage) or f(team) for n
// teams (Teams, an arithmetic stage). The stages that need nothing of each other hand theirs out as
// <stage>_work, so that they can be launched each on its own (launch, as the library does) or several in one
// launch (experiment::together, in a build with OPENPQC_PERF_EXPERIMENTS).
template <class F>
struct Items {
    std::size_t n;
    F f;
};
template <class F>
Items(std::size_t, F) -> Items<F>;
template <class F>
struct Teams {
    std::size_t n;
    F f;
};
template <class F>
Teams(std::size_t, F) -> Teams<F>;

template <class F>
void launch(sycl::queue& q, const Items<F>& work) {
    for_each_item(q, work.n, work.f);
}
template <class F>
void launch(sycl::queue& q, const Teams<F>& work) {
    for_each_team(q, work.n, work.f);
}

// OR and sum over the team, and the clearing of local memory before the kernel ends
inline std::uint32_t team_or(const Team& t, std::uint32_t value) {
    return openpqc::gpu::team_or(t, value);
}
inline std::uint32_t team_sum(const Team& t, std::uint32_t value) {
    return openpqc::gpu::team_sum(t, value);
}
inline void clear_local(const Team& t) {
    openpqc::gpu::clear_local<MLDSA_N>(t, BATCH);
}

// ------------------------------------------------------------------ team arithmetic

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

// For experiments: sign_respond rejects an attempt whose z fails before computing cs2, as
// the reference implementation does (see there)
#if defined(OPENPQC_MLDSA_SYCL_EARLY_REJECT)
constexpr bool EARLY_REJECT = true;
#else
constexpr bool EARLY_REJECT = false;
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

// ------------------------------------------------------------------ messages

// M' = IntegerToBytes(0, 1) || IntegerToBytes(|ctx|, 1) || ctx || M, the formatted
// message of ML-DSA.Sign and ML-DSA.Verify (Algorithm 2, line 10; Algorithm 3,
// line 5), read byte by byte from the context string and the message
// (Core/sycl/opqc_sycl_messages.hpp, shared with SLH-DSA)
using FormattedMessage = openpqc::gpu::FormattedMessage<true>;
using openpqc::gpu::formatted_message;   // formatted_message(ctx, msgs, op): M' of message op

// mu <- H(BytesToBits(tr) || M', 64) (Algorithm 7, line 6; Algorithm 8, line 7), with
// tr the 64 bytes at tr (8-byte aligned), into s[0 .. 8)
OPQC_KERNEL_INLINE inline void message_representative(std::uint64_t s[25], const std::uint8_t* tr,
                                                      const FormattedMessage& m) {
    absorb_and_pad<SHAKE256_RATE_WORDS>(
            s, 64 + m.size(), [&](std::size_t i) { return i < 8 ? load64(tr + 8 * i) : m.word(i - 8); },
            OPQC_SHAKE_SUFFIX);
}

// ------------------------------------------------------------------ hashing stages

// One work-item per independent sponge, across the batch: the k l RejNTTPoly streams of
// ExpandA, the l + k RejBoundedPoly streams of ExpandS, the l streams of ExpandMask, and
// the single hashes (H(xi || k || l), tr, mu, rho'', and c~ followed by SampleInBall).

// KeyGen: (rho, rho', K) <- H(xi || IntegerToBytes(k, 1) || IntegerToBytes(l, 1), 128)
// (Algorithm 6, line 1)
template <class P>
void keygen_seed(sycl::queue& q, const Workspace& ws, const std::uint8_t* xi, std::size_t n) {
    std::uint8_t* seeds = ws.seeds;
    for_each_item(q, n, [=](std::size_t op) {
        std::uint64_t s[25];
        absorb<SHAKE256_RATE_WORDS, 4>(s, [&](unsigned i) { return load64(xi + op * 32 + 8 * i); });
        pad_and_permute<SHAKE256_RATE_WORDS, 4>(s, P::k | P::l << 8, 2, OPQC_SHAKE_SUFFIX);
#pragma unroll
        for (unsigned i = 0; i < 16; i++) store64(seeds + op * 128 + 8 * i, s[i]);
    });
}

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

// tr <- H(pk, 64) of n public keys, to out + i * out_stride (8-byte aligned): KeyGen
// (Algorithm 6, line 9) into bytes 64..127 of sk (Algorithm 24), Verify (Algorithm 8, line 6)
template <class P>
auto hash_pk_work(const std::uint8_t* pk_base, std::uint8_t* out, std::size_t out_stride, std::size_t n) {
    using S = Sizes<P>;
    constexpr unsigned words = S::pk / 8;
    return Items{n, [=](std::size_t op) {
        const std::uint8_t* pk = pk_base + op * S::pk;
        std::uint64_t s[25];
        absorb<SHAKE256_RATE_WORDS, words>(s, [&](unsigned i) { return load64(pk + 8 * i); });
        pad_and_permute<SHAKE256_RATE_WORDS, words>(s, 0, 0, OPQC_SHAKE_SUFFIX);
#pragma unroll
        for (unsigned i = 0; i < 8; i++) store64(out + op * out_stride + 8 * i, s[i]);
    }};
}
template <class P>
void hash_pk(sycl::queue& q, const std::uint8_t* pk_base, std::uint8_t* out, std::size_t out_stride, std::size_t n) {
    launch(q, hash_pk_work<P>(pk_base, out, out_stride, n));
}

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
// (mldsa_sycl_in_step.hpp, in a build with OPENPQC_PERF_EXPERIMENTS; 0 in every other)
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

// Verify: for Message, mu <- H(BytesToBits(tr) || M', 64) (Algorithm 8, line 7; tr of the
// operation's key, from hash_pk; otherwise mu is given); h <- HintBitUnpack (sigDecode,
// Algorithm 27, line 5: the flag records h = bottom, which makes the signature invalid, line
// 4), as a bitmap; c <- SampleInBall(c~) (line 8). One work-item per operation; operation op
// uses key op * key_step. The work has two parts that need nothing of each other, mu (Mu), which
// needs tr, and the hints with c (Hints), which need the signature alone: the library does both in
// one work-item. InStep: STEP_HINTS, STEP_BALL (c from at most ball_bytes bytes).
template <class P, bool Message, bool Mu = true, bool Hints = true, unsigned InStep = 0>
auto verify_prepare_work(const Workspace& ws, const std::uint8_t* sig_base, Messages msgs, const std::uint8_t* mu_in,
                         std::size_t key_step, std::size_t n, unsigned ball_bytes = 0) {
    const Workspace w = ws;
    return Items{n, [=](std::size_t op) {
        if constexpr (Mu) {
            std::uint8_t* mu = w.mu + op * 64;
            std::uint64_t s[25];
            if constexpr (Message) {
                message_representative(s, w.tr + op * key_step * 64, formatted_message(w.ctx, msgs, op));
            } else {
#pragma unroll
                for (unsigned i = 0; i < 8; i++) s[i] = load64(mu_in + op * 64 + 8 * i);
            }
#pragma unroll
            for (unsigned i = 0; i < 8; i++) store64(mu + 8 * i, s[i]);
        }
        if constexpr (Hints) {
            const std::uint8_t* sig = sig_base + op * Sizes<P>::sig;
            const std::uint8_t* y = sig + Layout<P>::sig_h;
            std::uint8_t* bits = reinterpret_cast<std::uint8_t*>(w.w + op * P::k * MLDSA_N);
            if constexpr ((InStep & STEP_HINTS) != 0) {
#if defined(OPENPQC_MLDSA_SYCL_EXPERIMENTS)
                w.flags[2 * op] = hints_in_step<P::k, P::omega>(bits, y);
#endif
            } else {
                const unsigned bad_hint = mldsa_hint_bit_unpack(nullptr, y, P::k, P::omega);
                w.flags[2 * op] = bad_hint;
                if (bad_hint == 0) {
                    // h as k x 256 bits for verify_arith: bit j of polynomial i is bit j % 8 of byte
                    // 32 i + j / 8 -- the indices y[y[omega + i - 1] .. y[omega + i]) of polynomial i
                    // (Algorithm 21, lines 6-13)
#pragma unroll
                    for (unsigned i = 0; i < 4 * P::k; i++) store64(bits + 8 * i, 0);
                    for (unsigned i = 0; i < P::k; i++) {
                        for (unsigned index = i == 0 ? 0u : y[P::omega + i - 1]; index < y[P::omega + i]; index++) {
                            bits[32 * i + y[index] / 8] |= static_cast<std::uint8_t>(1u << (y[index] % 8));
                        }
                    }
                }
            }
            sample_in_ball<P, (InStep & STEP_BALL) != 0>(w.c + op * MLDSA_N, sig, ball_bytes);
        }
    }};
}
template <class P, bool Message>
void verify_prepare(sycl::queue& q, const Workspace& ws, const std::uint8_t* sig_base, Messages msgs,
                    const std::uint8_t* mu_in, std::size_t key_step, std::size_t n) {
    launch(q, verify_prepare_work<P, Message>(ws, sig_base, msgs, mu_in, key_step, n));
}

// Verify: c~' <- H(mu || w1Encode(w1'), lambda/4) (Algorithm 8, line 12) and the result
// (line 13): valid iff h != bottom, ||z||_inf < gamma1 - beta and c~ = c~'
template <class P>
void verify_final(sycl::queue& q, const Workspace& ws, const std::uint8_t* sig_base, std::int32_t* status,
                  std::size_t n) {
    using S = Sizes<P>;
    constexpr unsigned words = 8 + S::w1 / 8;
    const Workspace w = ws;
    for_each_item(q, n, [=](std::size_t op) {
        const std::uint8_t* mu = w.mu + op * 64;
        const std::uint8_t* w1 = w.w1 + op * S::w1;
        std::uint64_t s[25];
        absorb<SHAKE256_RATE_WORDS, words>(s, [&](unsigned i) {
            return i < 8 ? load64(mu + 8 * i) : load64(w1 + 8 * (i - 8));
        });
        pad_and_permute<SHAKE256_RATE_WORDS, words>(s, 0, 0, OPQC_SHAKE_SUFFIX);
        const std::uint8_t* c_tilde = sig_base + op * S::sig;
        std::uint32_t diff = 0;
#pragma unroll
        for (unsigned i = 0; i < S::ctilde; i++) {
            diff |= c_tilde[i] ^ static_cast<std::uint8_t>(s[i / 8] >> (8 * (i % 8)));
        }
        const bool valid = (w.flags[2 * op] | w.flags[2 * op + 1] | diff) == 0;
        if (status) status[op] = valid ? 0 : OPENPQC_ERR_INVALID_SIGNATURE;
    });
}

// ------------------------------------------------------------------ arithmetic stages

// A team of 32 work-items per operation, 4 teams per work-group. Work-item g of a team
// owns the 8 coefficients 8g .. 8g+7 of every polynomial (one chunk of the bit packing,
// ML/math/ml_bitpack.h) for all coefficient-wise steps. The NTTs run BATCH polynomials at
// a time through the team's local memory (transform); between them, polynomials wait in
// the workspace, where each work-item reads and writes only its own chunks. Each stage
// clears its local memory before it ends (clear_local).

// KeyGen: t <- NTT^-1(A^ o NTT(s1)) + s2 and (t1, t0) <- Power2Round(t) (Algorithm 6,
// lines 5-6), and the encodings of pk and sk (lines 8 and 10; Algorithms 22 and 24)
// except tr, which hash_pk adds afterwards
template <class P>
void keygen_arith(sycl::queue& q, const Workspace& ws, std::uint8_t* pk_base, std::uint8_t* sk_base, std::size_t n) {
    using S = Sizes<P>;
    using Lay = Layout<P>;
    constexpr unsigned k = P::k, l = P::l;
    const Workspace w = ws;
    for_each_team(q, n, [=](const Team& t) {
        const unsigned g = t.g;
        const std::uint32_t* A = workspace(w.matrix) + t.op * k * l * MLDSA_N;
        std::uint32_t* sec = workspace(w.secrets) + t.op * (l + 2 * k) * MLDSA_N;
        const std::uint8_t* s_eta = s_bytes<P>(workspace(w.secrets), t.op);   // s1, s2 as eta - z (expand_s)
        std::uint32_t* s1_hat = sec + (l + k) * MLDSA_N;                        // l polynomials
        const auto s_chunk = [&](unsigned poly, std::uint32_t chunk[8]) {      // chunk g of s1 || s2
            const std::uint64_t bytes = load64(s_eta + MLDSA_N * poly + 8 * g);
#pragma unroll
            for (unsigned x = 0; x < 8; x++) chunk[x] = mldsa_sub(P::eta, static_cast<std::uint8_t>(bytes >> (8 * x)));
        };
        std::uint8_t* pk = buffer(pk_base) + t.op * S::pk;
        std::uint8_t* sk = buffer(sk_base) + t.op * S::sk;

        // line 5: NTT(s1); line 10: BitPack(s1[j], eta, eta) into sk
        transform<false>(
                t, l,
                [&](unsigned j, std::uint32_t chunk[8]) {
                    s_chunk(j, chunk);
                    mldsa_bit_pack8(sk + Lay::sk_s1 + Lay::eta_poly * j + S::eta_bits * g, chunk, P::eta,
                                    S::eta_bits);
                },
                [&](unsigned j, const std::uint32_t chunk[8]) { store_chunk(s1_hat + MLDSA_N * j, chunk, g); },
                t.active);
        // line 5: t <- NTT^-1(A^ o s1^) + s2; line 6: (t1, t0) <- Power2Round(t); line 8:
        // SimpleBitPack(t1[i], 2^10 - 1) into pk; line 10: BitPack(s2[i], eta, eta) and
        // BitPack(t0[i], 2^12 - 1, 2^12) into sk
        transform<true>(
                t, k,
                [&](unsigned i, std::uint32_t chunk[8]) { row_chunk<l>(chunk, A + l * MLDSA_N * i, s1_hat, g); },
                [&](unsigned i, const std::uint32_t chunk[8]) {
                    std::uint32_t s2_chunk[8], t1[8], t0[8];
                    s_chunk(l + i, s2_chunk);
#pragma unroll
                    for (unsigned x = 0; x < 8; x++) {
                        std::int32_t r0;
                        t1[x] = mldsa_power2round(&r0, mldsa_add(chunk[x], s2_chunk[x]));
                        t0[x] = mldsa_from_int(r0);
                    }
                    mldsa_simple_bit_pack8(pk + 32 + 32 * S::t1_bits * i + S::t1_bits * g, t1, S::t1_bits);
                    mldsa_bit_pack8(sk + Lay::sk_s2 + Lay::eta_poly * i + S::eta_bits * g, s2_chunk, P::eta,
                                    S::eta_bits);
                    mldsa_bit_pack8(sk + Lay::sk_t0 + Lay::t0_poly * i + S::t0_bits * g, t0, 1u << (MLDSA_D - 1),
                                    S::t0_bits);
                },
                t.active);
        // line 8: pk = rho || ...; line 10: sk = rho || K || ...
        if (t.active && g < 4) {
            const std::uint64_t rho = load64(w.seeds + t.op * 128 + 8 * g);
            store64(pk + 8 * g, rho);
            store64(sk + 8 * g, rho);
            store64(sk + 32 + 8 * g, load64(w.seeds + t.op * 128 + 96 + 8 * g));   // K
        }
        clear_local(t);
    });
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

// Verify: Algorithm 8, lines 2-3 (z of sigDecode), 9 and 10, with w1Encode (line 12)
template <class P>
auto verify_arith_work(const Workspace& ws, const std::uint8_t* sig_base, const std::uint8_t* pk_base,
                       std::size_t key_step, std::size_t n) {
    using S = Sizes<P>;
    using Lay = Layout<P>;
    constexpr unsigned k = P::k, l = P::l;
    const Workspace w = ws;
    return Teams{n, [=](const Team& t) {
        const unsigned g = t.g;
        const std::uint8_t* sig = sig_base + t.op * S::sig;   // any alignment: S::sig is odd for ML-DSA-65
        const std::uint8_t* pk = buffer(pk_base) + t.op * key_step * S::pk;
        const std::uint32_t* A = workspace(w.matrix) + t.op * key_step * k * l * MLDSA_N;
        const auto* hint_bits = reinterpret_cast<const std::uint8_t*>(workspace(w.w) + t.op * k * MLDSA_N);
        std::uint32_t* z_hat = workspace(w.scratch) + t.op * (l + k) * MLDSA_N;
        std::uint32_t* t1_hat = z_hat + l * MLDSA_N;
        std::uint8_t* w1 = workspace(w.w1) + t.op * S::w1;

        // line 2: z (sigDecode, Algorithm 27, line 3); line 13: ||z||_inf >= gamma1 - beta?;
        // line 9: NTT(z)
        std::uint32_t bad = 0;
        transform<false>(
                t, l,
                [&](unsigned j, std::uint32_t chunk[8]) {
                    mldsa_bit_unpack8(chunk, sig + Lay::sig_z + S::z * j + S::z_bits * g, P::gamma1, S::z_bits);
#pragma unroll
                    for (unsigned x = 0; x < 8; x++) bad |= mldsa_infnorm_geq(chunk[x], P::gamma1 - P::beta);
                },
                [&](unsigned j, const std::uint32_t chunk[8]) { store_chunk(z_hat + MLDSA_N * j, chunk, g); },
                t.active);
        // line 9: NTT(c), and NTT(t1 2^d) with t1 from pkDecode (line 1; Algorithm 23)
        std::uint32_t c_hat[8];
        transform<false>(
                t, 1, [&](unsigned, std::uint32_t chunk[8]) { load_chunk(chunk, w.c + t.op * MLDSA_N, g); },
                [&](unsigned, const std::uint32_t chunk[8]) {
#pragma unroll
                    for (unsigned x = 0; x < 8; x++) c_hat[x] = chunk[x];
                },
                t.active);
        transform<false>(
                t, k,
                [&](unsigned i, std::uint32_t chunk[8]) {
                    mldsa_simple_bit_unpack8(chunk, pk + 32 + 32 * S::t1_bits * i + S::t1_bits * g, S::t1_bits);
#pragma unroll
                    for (unsigned x = 0; x < 8; x++) chunk[x] <<= MLDSA_D;   // t1 < 2^10: no reduction
                },
                [&](unsigned i, const std::uint32_t chunk[8]) { store_chunk(t1_hat + MLDSA_N * i, chunk, g); },
                t.active);
        // line 9: w'_Approx <- NTT^-1(A^ o NTT(z) - NTT(c) o NTT(t1 2^d)); line 10: w1' <- UseHint(h,
        // w'_Approx); line 12: w1Encode(w1')
        transform<true>(
                t, k,
                [&](unsigned i, std::uint32_t chunk[8]) {
                    std::uint32_t t1[8];
                    row_chunk<l>(chunk, A + l * MLDSA_N * i, z_hat, g);
                    load_chunk(t1, t1_hat + MLDSA_N * i, g);
#pragma unroll
                    for (unsigned x = 0; x < 8; x++) chunk[x] = mldsa_sub(chunk[x], mldsa_mul(c_hat[x], t1[x]));
                },
                [&](unsigned i, const std::uint32_t chunk[8]) {
                    const std::uint32_t hints = hint_bits[32 * i + g];   // h[i], coefficients 8g .. 8g+7
                    std::uint32_t w1_chunk[8];
#pragma unroll
                    for (unsigned x = 0; x < 8; x++) {
                        w1_chunk[x] = mldsa_use_hint((hints >> x) & 1u, chunk[x], P::gamma2);
                    }
                    mldsa_simple_bit_pack8(w1 + 32 * S::w1_bits * i + S::w1_bits * g, w1_chunk, S::w1_bits);
                },
                t.active);
        const std::uint32_t z_bad = team_or(t, bad);
        if (t.active && g == 0) w.flags[2 * t.op + 1] = z_bad != 0 ? 1 : 0;
        clear_local(t);
    }};
}
template <class P>
void verify_arith(sycl::queue& q, const Workspace& ws, const std::uint8_t* sig_base, const std::uint8_t* pk_base,
                  std::size_t key_step, std::size_t n) {
    launch(q, verify_arith_work<P>(ws, sig_base, pk_base, key_step, n));
}

#if defined(OPENPQC_MLDSA_SYCL_EXPERIMENTS)
// ------------------------------------------------------------------ variants (experiments)

// Other kernels for the same bytes, in a build with OPENPQC_PERF_EXPERIMENTS: a sum of the two below, chosen
// per context with opqc_sycl_mldsa_set_experiment. TOGETHER: stages that need nothing of each other share a
// launch (together), each kind of work in work-groups of its own, since a warp that held two kinds would run
// them one after the other:
//   KeyGen   H(xi) | ExpandA with ExpandS | arithmetic | tr                              4 launches for 5
//   Verify   tr with ExpandA and with the hints and c | arithmetic with mu | c~'        3 for 5 (with the
//            hints in step, or for fewer than 4 signatures)
//   Sign     mu and rho'' with ExpandA and with the NTTs of the key | the first list     2 for 4, before the
//            rounds, which are a chain of stages and keep their launches
// IN_STEP: Verify unpacks the hints, and Verify and Sign's rounds sample c, with the functions of
// mldsa_sycl_in_step.hpp. Both by the size of the launch (shares, steps). KeyGen's pair-wise consistency test
// keeps the library's kernels (keygen_pct).
namespace experiment {

constexpr unsigned TOGETHER = 1, IN_STEP = 2, ALL = 3;

// TOGETHER: a launch is shared while the call is small. The stages of a call of few operations are over when
// their longest work-item is, and a shared launch waits for the longest of its stages only; a call that fills
// the device runs as many work-items as fit at a time whatever the launches are, and a kernel that holds two
// kinds of work needs the registers of both. device_items: the work-items the device holds at once, taken as
// 1024 for each compute unit; an arithmetic stage has TEAM for each operation. The bound is where the gain
// ended on an RTX 2080 SUPER (46 compute units) for the three parameter sets: KeyGen's shared launch gained up
// to 512 operations and lost up to 12 % from 1024 on; Verify's first gained 1 to 9 % more up to 4096 signatures
// in one context, and lost up to 20 % there when two contexts took turns.
constexpr bool shares(std::size_t n, std::size_t device_items) { return 2 * TEAM * n <= device_items; }

// IN_STEP: the kernels of a launch of so many work-items (STEP_HINTS, STEP_BALL). The two functions make more
// passes than the scheme's, whose loops cost little while few work-items share a warp: each from the size at
// which the two took the same time on that card, for the three parameter sets (the hints 3 to 4; c 32 to 64).
constexpr std::size_t HINTS_IN_STEP_FROM = 4, BALL_IN_STEP_FROM = 48;
constexpr unsigned steps(unsigned kinds, std::size_t work_items, std::size_t hints_from = HINTS_IN_STEP_FROM,
                         std::size_t ball_from = BALL_IN_STEP_FROM) {
    if ((kinds & IN_STEP) == 0) return 0;
    return (work_items >= hints_from ? STEP_HINTS : 0) | (work_items >= ball_from ? STEP_BALL : 0);
}

static_assert(TEAMS * TEAM == HASH_GROUP, "teams and single work-items share a launch in work-groups of one size");

constexpr std::size_t whole_groups(std::size_t n) { return (n + HASH_GROUP - 1) / HASH_GROUP * HASH_GROUP; }

// The work of work-item i of a launch that holds several kinds of Items, each from a work-group boundary on
template <class F, class... Rest>
OPQC_KERNEL_INLINE inline void item_of(std::size_t i, const Items<F>& first, const Items<Rest>&... rest) {
    const std::size_t mine = whole_groups(first.n);
    if (i < mine) {
        if (i < first.n) first.f(i);
    } else if constexpr (sizeof...(Rest) > 0) {
        item_of(i - mine, rest...);
    }
}

// One launch for several kinds of work: the teams of an arithmetic stage, if there is one, in the first
// work-groups, as for_each_team has them (only they reach barriers and use local memory), then the items
template <class... F>
void together(sycl::queue& q, const Items<F>&... items) {
    openpqc::gpu::launch_kernel(
            q, (whole_groups(items.n) + ...), HASH_GROUP,
            [=](sycl::nd_item<1> it) OPQC_KERNEL_INLINE { item_of(it.get_global_id(0), items...); });
}
template <class T, class... F>
void together(sycl::queue& q, const Teams<T>& teams, const Items<F>&... items) {
    const std::size_t team_items = (teams.n + TEAMS - 1) / TEAMS * HASH_GROUP;
    openpqc::gpu::launch_command_group(q, [&](sycl::handler& h) {
        sycl::local_accessor<std::uint32_t, 1> local(sycl::range<1>(TEAMS * BATCH * MLDSA_N), h);
        h.parallel_for(sycl::nd_range<1>(team_items + (whole_groups(items.n) + ...), HASH_GROUP),
                       [=](sycl::nd_item<1> it) OPQC_KERNEL_INLINE {
                           const std::size_t i = it.get_global_id(0);
                           if (i < team_items) {
                               const unsigned t = static_cast<unsigned>(it.get_local_id(0)) / TEAM;
                               const std::size_t op = it.get_group(0) * TEAMS + t;
                               teams.f(Team{it, op < teams.n ? op : teams.n - 1,
                                            static_cast<unsigned>(it.get_local_id(0)) % TEAM, op < teams.n,
                                            &local[t * BATCH * MLDSA_N]});
                           } else {
                               item_of(i - team_items, items...);
                           }
                       });
    });
}

// Verify with a variant: the library's stages (verify, below) with the kernels of InStep (STEP_HINTS, STEP_BALL),
// for `shared` in three launches
template <class P, bool Message, unsigned InStep>
void verify(sycl::queue& q, const Workspace& ws, const std::uint8_t* sig, Messages msgs, const std::uint8_t* mu,
            const std::uint8_t* pk, std::size_t key_step, std::int32_t* status, std::size_t n, bool shared,
            unsigned ball_bytes) {
    using S = Sizes<P>;
    const std::size_t keys = key_step ? n : 1;
    const auto matrix = expand_a_work<P>(pk, S::pk, ws.matrix, keys);
    if (shared) {
        // tr and A^ need the key, the hints and c the signature; mu needs tr, and the arithmetic no mu
        const auto hints =
                verify_prepare_work<P, Message, false, true, InStep>(ws, sig, msgs, mu, key_step, n, ball_bytes);
        const auto representative = verify_prepare_work<P, Message, true, false>(ws, sig, msgs, mu, key_step, n);
        if constexpr (Message) together(q, hash_pk_work<P>(pk, ws.tr, 64, keys), matrix, hints);
        else together(q, matrix, hints);
        together(q, verify_arith_work<P>(ws, sig, pk, key_step, n), representative);
    } else {
        if constexpr (Message) hash_pk<P>(q, pk, ws.tr, 64, keys);
        launch(q, verify_prepare_work<P, Message, true, true, InStep>(ws, sig, msgs, mu, key_step, n, ball_bytes));
        launch(q, matrix);
        verify_arith<P>(q, ws, sig, pk, key_step, n);
    }
    verify_final<P>(q, ws, sig, status, n);   // c~' and the result
}

// The variant that the contexts created from now on start with: the library's kernels, unless a test program
// has given another to opqc_sycl_mldsa_testing_set_initial_experiment, so that all its contexts run on a variant,
// the self-test of create included.
std::atomic<unsigned> initial_experiment{0};

// The variants that a context takes on a device of class c: those that were measured on a device of that class
// and kept (bench/measure_variants.py; bench/README.md, Device classes, has the devices, the figures and the
// calls that a variant makes slower). A class that was not measured takes none: its contexts keep the library's
// kernels.
//   nvidia_gpu   both
//   cpu          none. Stages that share a launch keep a GPU busy that the library's launches leave idle; on a
//                CPU device they made calls of 512 operations up to 10 % slower. The in-step functions keep
//                the work-items of a warp together; a CPU device has no warps, and they do more work for every
//                input: it gave the same bytes with them up to 8 % later, and with both variants Verify of 512
//                signatures took 1.15 to 1.39 times the library's time
//   other        none: not measured
constexpr unsigned measured_on(openpqc::gpu::DeviceClass c) {
    return c == openpqc::gpu::DeviceClass::nvidia_gpu ? ALL : 0u;
}
// Whether the contexts created from now on take every variant on any device: not unless a program that measures
// the variants, or tests them, has said so (opqc_sycl_mldsa_testing_set_any_device).
std::atomic<bool> any_device{false};

} // namespace experiment
#endif // OPENPQC_MLDSA_SYCL_EXPERIMENTS

// ------------------------------------------------------------------ the three operations

// The variant of a call to one of the three, of a build with OPENPQC_PERF_EXPERIMENTS (experiment, above):
// `kinds`, a sum of TOGETHER and IN_STEP, 0 for the library's kernels and in every other build; the bytes of
// H's output that sample_in_ball_in_step may take (fewer than 128 in tests only); the work-items that the
// device holds at once (experiment::shares); and the sizes of a launch from which the hints and c are taken in
// step (experiment::steps). Create's self-test sets the last three to what makes its small calls launch each kind
// of kernel (self_test); nothing else changes them.
struct Variant {
    unsigned kinds = 0;
    unsigned ball_bytes = 128;
    std::size_t device_items = 0;
#if defined(OPENPQC_MLDSA_SYCL_EXPERIMENTS)
    std::size_t hints_from = experiment::HINTS_IN_STEP_FROM, ball_from = experiment::BALL_IN_STEP_FROM;
#endif
};

template <class P>
void keygen(sycl::queue& q, const Workspace& ws, std::uint8_t* pk, std::uint8_t* sk, const std::uint8_t* xi,
            std::size_t n, [[maybe_unused]] Variant variant = {}) {
    keygen_seed<P>(q, ws, xi, n);                      // (rho, rho', K)
#if defined(OPENPQC_MLDSA_SYCL_EXPERIMENTS)
    if ((variant.kinds & experiment::TOGETHER) != 0 && experiment::shares(n, variant.device_items)) {
        // A^ needs rho, s1 and s2 need rho'
        experiment::together(q, expand_a_work<P>(ws.seeds, 128, ws.matrix, n), expand_s_work<P>(ws, n));
    } else
#endif
    {
        expand_a<P>(q, ws.seeds, 128, ws.matrix, n);   // A^
        expand_s<P>(q, ws, n);                         // s1, s2
    }
    keygen_arith<P>(q, ws, pk, sk, n);                 // t1, t0; pk, and sk except tr
    hash_pk<P>(q, pk, sk + 64, Sizes<P>::sk, n);      // tr
}

// The number of attempts per unfinished signature in a round (first < schedule.bound: a
// signature that has made them all is done, round_counters)
inline unsigned attempts_per_round(const Schedule& schedule, std::size_t unfinished, std::size_t max_slots,
                                   unsigned first) {
    std::size_t a = schedule.fill / unfinished;
    a = std::min<std::size_t>(a, schedule.max_attempts);
    a = std::min<std::size_t>(a, max_slots / unfinished);
    a = std::min<std::size_t>(a, schedule.bound - first);
    return static_cast<unsigned>(std::max<std::size_t>(a, 1));
}

// Called after every stage of signing with the stage's name: the profiler
// (bench/gpu/profile_mldsa_stages_sycl.cpp) waits for the stage there and takes the time
struct NoProbe {
    void operator()(const char*) const {}
};

// The counters of a round (Workspace::count: [0] signatures that go on, [1] signatures
// finished, [2] signatures at the signing limit, [3] signatures whose key was refused), and
// whether they are those that a complete round of `unfinished` signatures leaves: each of them
// finished or goes on, and none goes on after the last attempt that Appendix C allows (`last`)
using Counters = std::uint32_t[4];
inline bool complete_round(const Counters& counts, std::size_t unfinished, bool last) {
    return std::size_t{counts[0]} + counts[1] == unfinished && (!last || counts[0] == 0);
}

// Reads the counters of a round back, which waits for the round (the queue is in order), and
// returns whether the signing loop may go on. On a context's queue (Core's ContextQueue) the
// copy reports the device errors that its wait finds (Core's copy: -2), and the loop stops as
// soon as the context has failed, now or before: what was read may then be stale (under
// AdaptiveCpp a copy that fails leaves the host's counters as they were, and a loop that went on
// with them never ended). Counters that a complete round does not leave fail the context too: a
// stage did not run as it was queued. The call then returns -2 (chunked), and the workspace is
// zeroized. On a plain queue, as the stage profiler (bench/gpu/profile_mldsa_stages_sycl.cpp)
// runs the stages, such counters throw, as does a device error that DPC++ reports at the wait.
template <class Queue>
bool round_counters(Queue& q, Counters& counts, const std::uint32_t* device, std::size_t unfinished, bool last) {
    if constexpr (std::is_base_of_v<openpqc::gpu::ContextQueue, Queue>) {
        if (openpqc::gpu::copy(q, counts, device, sizeof counts, true) != 0) return false;
        if (complete_round(counts, unfinished, last)) return true;
        q.fail("ML-DSA signing: the counters of a round are not those of a complete round (a stage did not run)");
        return false;
    } else {
        q.memcpy(counts, device, sizeof counts).wait();
        if (!complete_round(counts, unfinished, last))
            throw std::runtime_error("ML-DSA signing: the counters of a round are not those of a complete round");
        return true;
    }
}

// Signs n messages (Message) or message representatives mu; returns the largest number
// of slots a round used. Waits for the end of every round. sk holds n secret keys
// (key_step 1) or one key for all signatures (key_step 0): then A^, s1^, s2^ and t0^ are
// computed once. Stops after the round in which the context failed (round_counters); the
// call's result is then -2.
//
// The signing loop (Algorithm 7, lines 10-32) makes a random number of attempts -- 4.36,
// 5.14 and 3.91 on average for ML-DSA-44, -65 and -87 (FIPS 204, Table 1, as corrected by
// NIST's errata) -- different for every signature, and at most max_signing_attempts. Here
// it runs in rounds. A round makes s attempts of every unfinished signature at once
// (attempts first .. first + s - 1, each in a "slot"); then every signature takes the first
// of its attempts that succeeded, which is the one the sequential loop returns, and the
// others go on to the next round. s grows as signatures finish, so that the last rounds
// still give the device enough work (attempts_per_round, opqc_sycl_mldsa_set_speculation);
// the signatures do not depend on it.
template <class P, bool Message, class Queue, class Probe = NoProbe>
std::size_t sign(Queue& q, const Workspace& ws, const Schedule& schedule, std::size_t max_slots, SignStats& stats,
                 std::uint8_t* sig, const std::uint8_t* sk, std::size_t key_step, Messages msgs,
                 const std::uint8_t* mu, const std::uint8_t* rnd, std::int32_t* status, std::size_t n,
                 Probe probe = {}, [[maybe_unused]] Variant variant = {}) {
    using S = Sizes<P>;
    const std::size_t keys = key_step ? n : 1;
    std::uint32_t* list = ws.lists;
    std::uint32_t* next = ws.lists + max_slots;
    sycl::queue& base = q;   // the launch helpers of this file (ADL would also find Core's for a ContextQueue)
#if defined(OPENPQC_MLDSA_SYCL_EXPERIMENTS)
    if ((variant.kinds & experiment::TOGETHER) != 0 && experiment::shares(n, variant.device_items)) {
        // mu and rho'' need the key and the message, A^ and the NTTs the key
        experiment::together(base, sign_setup_work<P>(ws, sk, keys),
                             sign_prepare_work<P, Message>(ws, sk, key_step, msgs, mu, rnd, n),
                             expand_a_work<P>(sk, S::sk, ws.matrix, keys));
    } else
#endif
    {
        sign_prepare<P, Message>(q, ws, sk, key_step, msgs, mu, rnd, n);   // mu, rho''
        probe(Message ? "mu + rho''" : "rho''");
        expand_a<P>(q, sk, S::sk, ws.matrix, keys);              // A^
        probe("ExpandA");
        sign_setup<P>(q, ws, sk, keys);                          // s1^, s2^, t0^
    }
    for_each_item(base, n, [=](std::size_t i) { list[i] = static_cast<std::uint32_t>(i); });
    q.memset(ws.count, 0, sizeof(Counters));
    probe("NTT of s1 s2 t0");

    std::size_t unfinished = n, slots_max = 0;
    unsigned first = 0;                       // the first attempt of the round
    Counters counts = {0, 0, 0, 0};           // Workspace::count after the round
    while (unfinished > 0) {
        const unsigned spec = attempts_per_round(schedule, unfinished, max_slots, first);
        const std::size_t slots = unfinished * spec;
        expand_mask<P>(q, ws, list, spec, first, slots);
        probe("ExpandMask");
        sign_commit<P>(q, ws, list, spec, key_step, slots);
        probe("w = A y");
#if defined(OPENPQC_MLDSA_SYCL_EXPERIMENTS)
        if ((experiment::steps(variant.kinds, slots, variant.hints_from, variant.ball_from) & STEP_BALL) != 0)
            sign_challenge<P, true>(q, ws, list, spec, slots, variant.ball_bytes);
        else
#endif
            sign_challenge<P>(q, ws, list, spec, slots);
        probe("c~ + SampleInBall");
        sign_respond<P>(q, ws, list, spec, key_step, slots);
        probe("z r0 ct0 h");
        q.memset(ws.count, 0, 2 * sizeof(std::uint32_t));   // count[0] and count[1]
        sign_select<P>(q, ws, list, next, spec, first, schedule.bound, key_step, unfinished, sig, status);
        const bool go_on = round_counters(q, counts, ws.count, unfinished, first + spec >= schedule.bound);
        probe("select");
        stats.rounds++;
        stats.attempts += slots;
        slots_max = std::max(slots_max, slots);
        if (!go_on) return slots_max;
        first += spec;
        unfinished = counts[0];
        std::swap(list, next);
    }
    stats.limit += counts[2];
    stats.invalid_keys += counts[3];
    return slots_max;
}

// Verifies n signatures; pk holds n public keys (key_step 1) or one key for all (key_step 0):
// then tr and A^ are computed once
template <class P, bool Message>
void verify(sycl::queue& q, const Workspace& ws, const std::uint8_t* sig, Messages msgs, const std::uint8_t* mu,
            const std::uint8_t* pk, std::size_t key_step, std::int32_t* status, std::size_t n,
            [[maybe_unused]] Variant variant = {}) {
    using S = Sizes<P>;
    const std::size_t keys = key_step ? n : 1;
#if defined(OPENPQC_MLDSA_SYCL_EXPERIMENTS)
    const unsigned in_step = experiment::steps(variant.kinds, n, variant.hints_from, variant.ball_from);
    // The hints share the first launch only if they are unpacked in step, or in a launch too small for that:
    // in work-items of their own the scheme's loops took a warp longer than tr, and Verify of 32 to 2048
    // signatures then ran at 0.83 to 0.99 of the library's rate
    const bool shared = (variant.kinds & experiment::TOGETHER) != 0 && experiment::shares(n, variant.device_items) &&
                        ((in_step & STEP_HINTS) != 0 || n < variant.hints_from);
    if (shared || in_step != 0) {
        const auto with = [&]<unsigned InStep>(std::integral_constant<unsigned, InStep>) {
            experiment::verify<P, Message, InStep>(q, ws, sig, msgs, mu, pk, key_step, status, n, shared,
                                                   variant.ball_bytes);
        };
        switch (in_step) {
        case 0: with(std::integral_constant<unsigned, 0>{}); break;
        case STEP_HINTS: with(std::integral_constant<unsigned, STEP_HINTS>{}); break;
        default: with(std::integral_constant<unsigned, STEP_HINTS | STEP_BALL>{}); break;
        }
        return;
    }
#endif
    if constexpr (Message) hash_pk<P>(q, pk, ws.tr, 64, keys);       // tr
    verify_prepare<P, Message>(q, ws, sig, msgs, mu, key_step, n);   // mu, h, c
    expand_a<P>(q, pk, S::pk, ws.matrix, keys);                      // A^
    verify_arith<P>(q, ws, sig, pk, key_step, n);                    // w1'
    verify_final<P>(q, ws, sig, status, n);                          // c~' and the result
}

// KeyGen's pair-wise consistency test, after it: pk and sk of every operation whose test
// failed (pct_status != 0) are overwritten with zeros; the failures are counted in count[0] and
// the passes in count[1], so that the caller sees whether this kernel ran for every operation
// (the two add up to n). COPY_LANES work-items per operation.
template <class P>
void discard_failed_pairs(sycl::queue& q, const Workspace& ws, std::uint8_t* pk_base, std::uint8_t* sk_base,
                          std::size_t n) {
    using S = Sizes<P>;
    const Workspace w = ws;
    for_each_item(q, n * COPY_LANES, [=](std::size_t t) {
        const std::size_t op = t / COPY_LANES;
        const unsigned lane = static_cast<unsigned>(t % COPY_LANES);
        if (w.pct_status[op] == 0) {
            if (lane == 0) count_up(w.count[1]);
            return;
        }
        std::uint8_t* pk = pk_base + op * S::pk;
        std::uint8_t* sk = sk_base + op * S::sk;
        for (std::size_t i = lane; i < S::pk; i += COPY_LANES) pk[i] = 0;
        for (std::size_t i = lane; i < S::sk; i += COPY_LANES) sk[i] = 0;
        if (lane == 0) count_up(w.count[0]);
    });
}

// The pair-wise consistency test of KeyGen (KEYGEN_PCT; FIPS 140-3 asks it of validated modules,
// as the CPU library does in FIPS 140-3 mode, scheme/ml_dsa.hpp): each of
// the n key pairs at pk and sk signs the empty message, with the empty context string and
// rnd = 0 (M' = 0 || 0, Algorithm 2, line 10; Algorithm 7), and the signature must verify
// under its public key (Algorithm 3). Signing reads tr from sk and verification computes it
// from pk, so the test covers every part of the key pair. The status entries are set to
// "invalid" before verification, so that a verification that does not run fails the test. The
// pk and sk of every pair that fails are overwritten with zeros, and their number is added to
// `failures`. Unless the counts of failures and passes add up to n (discard_failed_pairs did not
// run for every pair, or its counts could not be read back), no pair of the chunk counts as
// tested: all n pairs are overwritten with zeros and counted as failures. Returns the largest
// number of slots signing used, for the zeroization after the chunk. Waits (signing, the copy of
// the counts, and the zeroization of a whole chunk); a context that fails stops it.
template <class P>
std::size_t keygen_pct(openpqc::gpu::ContextQueue& q, const Workspace& ws, const Schedule& schedule,
                       std::size_t max_slots, std::uint8_t* pk, std::uint8_t* sk, std::size_t n, std::size_t& failures) {
    using S = Sizes<P>;
    // the empty messages: n + 1 offsets of 0 (pct_zero has 32 bytes per operation, at least 8 (n + 1))
    const Messages empty{ws.pct_zero, reinterpret_cast<const std::uint64_t*>(ws.pct_zero), 0};
    SignStats stats;
    const std::size_t slots = sign<P, true>(q, ws, schedule, max_slots, stats, ws.pct_sig, sk, 1, empty, nullptr,
                                            ws.pct_zero, ws.pct_status, n);
    if (q.failed()) return slots;
    q.fill(ws.pct_status, std::int32_t{OPENPQC_ERR_INVALID_SIGNATURE}, n);
    verify<P, true>(q, ws, ws.pct_sig, empty, nullptr, pk, 1, ws.pct_status, n);
    q.memset(ws.count, 0, 2 * sizeof(std::uint32_t));
    discard_failed_pairs<P>(q, ws, pk, sk, n);
    std::uint32_t counts[2] = {0, 0};   // failures, passes
    if (openpqc::gpu::copy(q, counts, ws.count, sizeof counts, true) != 0) counts[0] = counts[1] = 0;
    if (static_cast<std::size_t>(counts[0]) + counts[1] == n) {
        failures += counts[0];
    } else {
        q.memset(pk, 0, S::pk * n);
        q.memset(sk, 0, S::sk * n).wait();
        failures += n;
    }
    return slots;
}

// The context string, copied into the workspace by a kernel that receives it by value:
// the caller may reuse its memory as soon as the call returns (Core/sycl/opqc_sycl_messages.hpp)
using openpqc::gpu::put_context;

// ------------------------------------------------------------------ workspace layout

// The sections of the workspace and their sizes in bytes per operation (or per slot); those of
// KeyGen's pair-wise consistency test are empty in a build without it
enum Section : unsigned { SEEDS, COINS, MATRIX, SECRETS, MU, TR, RHO_PP, LISTS, YBYTES, SCRATCH, W, W1, C, SIG,
                          FLAGS, BAD_KEY, PCT_ZERO, PCT_SIG, PCT_STATUS, SECTIONS };
template <class P>
constexpr std::array<std::size_t, SECTIONS> section_bytes() {
    using S = Sizes<P>;
    constexpr std::size_t poly = 4 * MLDSA_N, k = P::k, l = P::l, pct = KEYGEN_PCT ? 1 : 0;
    return {128,  32,           k * l * poly, (l + 2 * k) * poly, 64,       64,       64,                  8,
            l * S::z,           (l + k) * poly, k * poly,         S::w1,    poly,     sig_stride<P>,       8,
            4,    pct * 32,     pct * sig_stride<P>,              pct * 4};
}

// The sections that each operation zeroizes when it is done (bit i = section i): KeyGen those that
// hold secrets; signing those, mu, which is computed from the message (Algorithm 7, line 6) and
// may reveal it, as the CPU library destroys it after Sign, and the challenges c and the result
// flags of its attempts: the kernels may branch on them (the rejection decisions and c~ are public
// in the CPU code's leakage model), but they are intermediate values of Sign computed from mu and
// the key, and c of an attempt that was rejected is published nowhere (Section 3.6.3); verification
// every section it writes, but A^ (Section 3.6.3: its intermediate values may reveal its inputs,
// which some applications must keep confidential -- a signature used as a bearer token, a
// confidential message -- and A^, computed from the public key, may be kept). The context string,
// which signing and verification also write, is zeroized by sign_any and verify_any.
constexpr unsigned bit(Section s) { return 1u << s; }
constexpr unsigned SIGN_SECRETS = bit(SECRETS) | bit(RHO_PP) | bit(YBYTES) | bit(SCRATCH) | bit(W) | bit(W1) | bit(SIG);
constexpr unsigned SIGN_SECTIONS = SIGN_SECRETS | bit(MU) | bit(C) | bit(FLAGS);
constexpr unsigned VERIFY_SECTIONS = bit(TR) | bit(MU) | bit(SCRATCH) | bit(W) | bit(W1) | bit(C) | bit(FLAGS);
constexpr unsigned KEYGEN_SECRETS =   // with the test's signing and verification
        bit(SEEDS) | bit(SECRETS) | (KEYGEN_PCT ? SIGN_SECTIONS | VERIFY_SECTIONS | bit(PCT_SIG) : 0u);
constexpr unsigned SLOT_SECTIONS = bit(YBYTES) | bit(SCRATCH) | bit(W) | bit(W1) | bit(C) | bit(SIG) | bit(FLAGS);

} // namespace
} // namespace openpqc::mldsa::gpu

// ====================================================================== C API

// When the device fails (Core/sycl/opqc_sycl_context.hpp): the context has failed for good,
// every later call whose arguments are accepted returns -2 (refused arguments still give -1),
// and the first call or sync that finds the failure zeroizes the whole workspace (a copy does
// not: Core's copy takes no lock).

using namespace openpqc::mldsa;
using openpqc::mldsa::gpu::Section;
using openpqc::mldsa::gpu::Workspace;

// The queue, the workspace and the lock (Core/sycl/opqc_sycl_context.hpp): calls from several
// threads take turns, so that one call's context string, lists and counters in the workspace
// are not overwritten by another's before its kernels have run
struct opqc_sycl_mldsa : openpqc::gpu::Context<gpu::SECTIONS> {
    int level;
    Workspace ws{};
    gpu::Schedule schedule;
    gpu::SignStats stats;
#if defined(OPENPQC_MLDSA_SYCL_EXPERIMENTS)
    gpu::Variant experiment;   // the variant the calls run (set_variant): the library's kernels at first
    unsigned measured = 0;     // the variants that the context's device takes (experiment::measured_on)
#endif

    opqc_sycl_mldsa(const sycl::device& dev, int lvl, std::size_t batch, const sycl::context* app)
        : openpqc::gpu::Context<gpu::SECTIONS>(dev, batch, app), level(lvl) {}
};

namespace {

using openpqc::gpu::guarded;
using openpqc::gpu::Lock;

// The variant of the context's calls: the library's kernels in a build without the variants
inline gpu::Variant variant_of([[maybe_unused]] const opqc_sycl_mldsa* ctx) {
#if defined(OPENPQC_MLDSA_SYCL_EXPERIMENTS)
    return ctx->experiment;
#else
    return {};
#endif
}

#if defined(OPENPQC_MLDSA_SYCL_EXPERIMENTS)
// The variant that the context's calls run from now on: what `kinds` has of the variants that the context's
// device takes (experiment::measured_on: those measured on its class of devices)
void set_variant(opqc_sycl_mldsa* ctx, unsigned kinds) { ctx->experiment.kinds = kinds & ctx->measured; }
#endif

// Zeroizes the given secret sections of the first `ops` operations and `slots` slots; the
// memsets are queued behind the operation that used them.
void zeroize_workspace(opqc_sycl_mldsa* ctx, std::size_t ops, std::size_t slots, unsigned sections) {
    ctx->zeroize(sections, [&](unsigned i) { return gpu::SLOT_SECTIONS & (1u << i) ? slots : ops; });
}

// Runs f(offset, count) over chunks of at most max_batch operations (Core's chunked); f returns
// the number of slots it used. The secret sections are zeroized after each chunk, and the whole
// workspace once the context has failed (an exception of the SYCL runtime, or a device error
// that a check or a wait found), as far as the device still accepts work (FIPS 204, Section
// 3.6.3). Once the context has failed, the chunks that remain queue no work (signing finds a
// failure after every round). Called with the lock held. Returns 0 or -2.
template <class F>
int chunked(opqc_sycl_mldsa* ctx, std::size_t n, unsigned sections, F f) {
    return openpqc::gpu::chunked(
            ctx, n, sections, [&](std::size_t off, std::size_t m) { return ctx->failed() ? std::size_t{0} : f(off, m); },
            [&](std::size_t ops, std::size_t slots, unsigned mask) { zeroize_workspace(ctx, ops, slots, mask); });
}

template <class F>
void with_level(int level, F f) {
    switch (level) {
        case 44: f(params::ML_DSA_44{}); break;
        case 65: f(params::ML_DSA_65{}); break;
        default: f(params::ML_DSA_87{}); break;
    }
}

// The kernels rely on the caller's buffers being aligned (openpqc::gpu::buffer)
template <class... T>
bool aligned(const T*... p) {
    return openpqc::gpu::aligned(openpqc::gpu::BUFFER_ALIGN, p...);
}

// A status buffer that the kernels can write: 4-byte aligned (a misaligned one would fault on the
// device, and on CUDA that fault is sticky). NULL passes here.
bool status_aligned(const std::int32_t* status) {
    return openpqc::gpu::aligned(alignof(std::int32_t), status);
}

// Whether the kernels can use p: not NULL, aligned to `alignment`, and USM memory of the context's
// SYCL context (device, host or shared: sycl::get_pointer_type). Anything else (pageable host
// memory, memory of another SYCL context) would make the device fault, or, as under DPC++'s Level
// Zero backend, be read as zeros, and the call would report results computed from them.
bool usable(const opqc_sycl_mldsa* ctx, const void* p, std::size_t alignment = openpqc::gpu::BUFFER_ALIGN) {
    if (!p || !openpqc::gpu::aligned(alignment, p)) return false;
    try {
        return sycl::get_pointer_type(p, ctx->queue.get_context()) != sycl::usm::alloc::unknown;
    } catch (...) {
        return false;
    }
}
bool usable_status(const opqc_sycl_mldsa* ctx, const std::int32_t* status) {
    return usable(ctx, status, alignof(std::int32_t));
}

// Whether a signing call's arguments are acceptable (else -1, before anything is queued or any
// randomness drawn): a context string of at most 255 bytes (FIPS 204, Algorithm 2, lines 1-3),
// given if it is not empty; the messages (msg, and offsets unless they are strided) or the message
// representatives mu; and, for n > 0, buffers that the kernels can use (usable): the signatures and messages, which
// may start at any byte, the buffers that the kernels read in 8-byte words, 8-byte aligned, and
// a status buffer, if any, 4-byte aligned. rnd: nullptr for the randomized calls before they draw
// it (it is then in the workspace); the signing itself (sign_any) requires it.
bool sign_accepts(const opqc_sycl_mldsa* ctx, const gpu::Messages& msgs, const std::uint8_t* ctxstr,
                  const std::uint8_t* mu, const std::uint8_t* rnd, const std::uint8_t* sk, const std::uint8_t* sig,
                  const std::int32_t* status, std::size_t n) {
    if (msgs.ctxlen > openpqc::gpu::MAX_CONTEXT_BYTES || (msgs.ctxlen > 0 && !ctxstr)) return false;
    if (msgs.msg ? !msgs.strided && !msgs.offsets : !mu) return false;
    if (!aligned(msgs.offsets, mu, rnd, sk) || !status_aligned(status)) return false;
    if (n == 0) return true;
    const bool messages = msgs.msg ? usable(ctx, msgs.msg, 1) && (msgs.strided || usable(ctx, msgs.offsets))
                                   : usable(ctx, mu);
    return messages && usable(ctx, sig, 1) && usable(ctx, sk) && (!rnd || usable(ctx, rnd)) &&
           (!status || usable_status(ctx, status));
}

// put_context for the call: the context string into the workspace. Called with the lock held, on
// a context that has not failed. An exception fails the context (Context::guard: what was queued
// cannot be trusted), and check() then zeroizes the whole workspace.
int put_context(opqc_sycl_mldsa* ctx, const std::uint8_t* ctxstr, std::size_t ctxlen) {
    const int rc = ctx->guard([&] {
        gpu::put_context(ctx->queue, ctx->ws.ctx, ctxstr, ctxlen);
        return 0;
    });
    return rc == 0 ? 0 : ctx->check();
}

// The zeroization of what put_context copied into the workspace, queued behind the call's last
// chunk: the context string is part of M' (FIPS 204, Algorithm 2, line 10; Algorithm 3, line 5),
// which some applications must keep confidential (Section 3.6.3). Called with the lock held, on a
// context that has not failed (one that has failed has zeroized the whole workspace, check). An
// exception fails the context, and check() then zeroizes the whole workspace.
int wipe_context(opqc_sycl_mldsa* ctx, std::size_t ctxlen) {
    if (ctxlen == 0) return 0;
    const int rc = ctx->guard([&] {
        ctx->queue.memset(ctx->ws.ctx, 0, ctxlen);
        return 0;
    });
    return rc == 0 ? 0 : ctx->check();
}

// Signing, with messages (msgs.msg != nullptr) or with message representatives mu, under
// a secret key per signature or (one_key) one secret key for all. sign_stats reports the call:
// the figures are cleared before anything else, so that a call that is refused or launches
// nothing reports 0 rounds and 0 attempts, not those of the call before it. What the call leaves
// in the workspace is zeroized before it returns, on every way out (FIPS 204, Section 3.6.3):
// each chunk's secret sections, mu, and the challenges and flags of its attempts behind the chunk
// (SIGN_SECTIONS), then the context string;
// a refused call has queued nothing, and a context that fails zeroizes the whole workspace (check).
int sign_any(opqc_sycl_mldsa* ctx, std::uint8_t* sig, gpu::Messages msgs, const std::uint8_t* ctxstr,
             const std::uint8_t* mu, const std::uint8_t* rnd, const std::uint8_t* sk, bool one_key,
             std::int32_t* status, std::size_t n) {
    if (!ctx) return -1;
    const Lock lock(ctx->mutex);
    ctx->stats = {};
    if ((n > 0 && !rnd) || !sign_accepts(ctx, msgs, ctxstr, mu, rnd, sk, sig, status, n)) return -1;
    int rc = ctx->check();   // a context that has failed queues nothing: -2
    if (rc == 0) rc = put_context(ctx, ctxstr, msgs.ctxlen);
    if (rc != 0) return rc;
    int result = chunked(ctx, n, gpu::SIGN_SECTIONS, [&](std::size_t off, std::size_t m) {
        std::size_t slots = 0;
        with_level(ctx->level, [&](auto p) {
            using P = decltype(p);
            using S = Sizes<P>;
            std::int32_t* st = status ? status + off : nullptr;
            const std::uint8_t* keys = one_key ? sk : sk + off * S::sk;
            const std::size_t key_step = one_key ? 0 : 1;
            if (msgs.msg) {
                const gpu::Messages part = openpqc::gpu::chunk(msgs, off);
                slots = gpu::sign<P, true>(ctx->queue, ctx->ws, ctx->schedule, ctx->max_batch, ctx->stats,
                                           sig + off * S::sig, keys, key_step, part, nullptr, rnd + off * 32, st, m,
                                           gpu::NoProbe{}, variant_of(ctx));
            } else {
                slots = gpu::sign<P, false>(ctx->queue, ctx->ws, ctx->schedule, ctx->max_batch, ctx->stats,
                                            sig + off * S::sig, keys, key_step, msgs, mu + off * 64, rnd + off * 32,
                                            st, m, gpu::NoProbe{}, variant_of(ctx));
            }
        });
        return slots;
    });
    if (result == 0) result = wipe_context(ctx, msgs.ctxlen);
    // Appendix C, and Algorithm 25, lines 3 and 6: a signature that reached the signing limit, or
    // whose key was refused, is all zeros, and the error is reported -- per operation in status,
    // or, without a status buffer, by the call itself, which can return only one code: a refused
    // key, a caller's error, comes before the limit, a rare event of the loop
    if (result == 0 && !status && ctx->stats.invalid_keys > 0) return OPENPQC_ERR_INVALID_SECRET_KEY;
    if (result == 0 && !status && ctx->stats.limit > 0) return OPENPQC_ERR_SIGNING_LIMIT;
    return result;
}

// Fail closed (openpqc_mldsa_sycl.h, Status): queues the fill of the n status entries of a
// verification call with OPENPQC_ERR_INVALID_SIGNATURE (Core's fill_status), also on a
// context that has failed, as far as the device still accepts work. A status buffer that cannot
// be used (NULL, or not 4-byte aligned) is left alone. `done`: also waits for the fill, and so for
// the work queued before it, so that a refused or failed call leaves no write into the caller's
// status behind it: the caller may read, reuse or free status as soon as the call returns
// (sycl::free does not wait, and on a host device a pending fill would write into freed memory).
// Called with the lock held. An exception fails the context, and check() then zeroizes the
// whole workspace.
int fail_closed(opqc_sycl_mldsa* ctx, std::int32_t* status, std::size_t n, bool done) {
    int rc = openpqc::gpu::fill_status(ctx, status, std::int32_t{OPENPQC_ERR_INVALID_SIGNATURE}, n);
    if (rc == 0 && done && status && n > 0) {
        rc = ctx->guard([&] {
            ctx->queue.wait();
            return 0;
        });
    }
    return rc == -2 ? ctx->check() : rc;
}

// Verification, with messages (msgs.msg != nullptr) or with message representatives mu, under a
// public key per signature or (one_key) one public key for all. The verdicts exist only in status,
// which is therefore required: a call without one would compute them and throw them away, and
// its result 0 says nothing about the signatures (the calls are asynchronous; and 0 is what the
// CPU library returns for a valid signature). The only device write of a verdict is
// verify_final's, in a chunk's last stage: every entry is set to "invalid" first, on the in-order
// queue before put_context and the first kernel, so that an entry that the kernels never reach
// (a call that fails part way, a device fault found only by a later sync or copy) reads as
// invalid instead of keeping what an earlier call left there, which may be a 0 ("valid"). A
// refused call (-1) and a failed one (-2) set every entry to "invalid" (again), and return once
// that is done. What the call leaves in the workspace is zeroized before it returns, on every way
// out (FIPS 204, Section 3.6.3: intermediate values of verification may reveal its inputs): each
// chunk's sections behind the chunk (VERIFY_SECTIONS), then the context string; a refused call
// has queued nothing, and a context that fails zeroizes the whole workspace (check).
int verify_any(opqc_sycl_mldsa* ctx, const std::uint8_t* sig, gpu::Messages msgs, const std::uint8_t* ctxstr,
               const std::uint8_t* mu, const std::uint8_t* pk, bool one_key, std::int32_t* status, std::size_t n) {
    if (!ctx) return -1;
    // the buffers the kernels use, for n > 0 (usable); a status buffer that is not usable is not filled
    // either: a fill into it would fault the device or be lost
    const bool status_ok = status && status_aligned(status) && (n == 0 || usable_status(ctx, status));
    const bool buffers_ok =
            n == 0 || (usable(ctx, sig, 1) && usable(ctx, pk) &&
                       (msgs.msg ? usable(ctx, msgs.msg, 1) && (msgs.strided || usable(ctx, msgs.offsets))
                                 : usable(ctx, mu)));
    const Lock lock(ctx->mutex);
    if (!status_ok || !buffers_ok || msgs.ctxlen > openpqc::gpu::MAX_CONTEXT_BYTES || (msgs.ctxlen > 0 && !ctxstr) ||
        (msgs.msg ? !msgs.strided && !msgs.offsets : !mu) || !aligned(msgs.offsets, mu, pk)) {
        fail_closed(ctx, status_ok ? status : nullptr, n, true);
        return -1;
    }
    int rc = ctx->check();   // a context that has failed runs no kernel: -2, and the fill below
    if (rc == 0) rc = fail_closed(ctx, status, n, false);
    if (rc == 0) rc = put_context(ctx, ctxstr, msgs.ctxlen);
    if (rc == 0) {
        rc = chunked(ctx, n, gpu::VERIFY_SECTIONS, [&](std::size_t off, std::size_t m) {
            with_level(ctx->level, [&](auto p) {
                using P = decltype(p);
                using S = Sizes<P>;
                const std::uint8_t* keys = one_key ? pk : pk + off * S::pk;
                const std::size_t key_step = one_key ? 0 : 1;
                if (msgs.msg) {
                    const gpu::Messages part = openpqc::gpu::chunk(msgs, off);
                    gpu::verify<P, true>(ctx->queue, ctx->ws, sig + off * S::sig, part, nullptr, keys, key_step,
                                         status + off, m, variant_of(ctx));
                } else {
                    gpu::verify<P, false>(ctx->queue, ctx->ws, sig + off * S::sig, msgs, mu + off * 64, keys,
                                          key_step, status + off, m, variant_of(ctx));
                }
            });
            return m;   // a slot per operation (SLOT_SECTIONS)
        });
    }
    if (rc == 0) rc = wipe_context(ctx, msgs.ctxlen);   // the context string, behind the last chunk
    if (rc != 0) fail_closed(ctx, status, n, true);     // behind the kernels that did run
    return rc;
}

#if OPQC_MLDSA_SYCL_SELF_TEST
// The self-test of create (CREATE_SELF_TEST; openpqc_mldsa_sycl.h, Self-test), on the context's device, through
// the C API below: KeyGen from the seed xi of mldsa_sycl_self_test.hpp (with the pair-wise
// consistency test in a build that has it), the deterministic signature (rnd = 0) of its message
// with its context string under that key, and, in one call, the verification of that signature
// and of a copy with one bit flipped (FIPS 204, Algorithms 2, 3 and 6-8). The SHA3-256 hashes of
// pk, sk and the signature must be the CPU library's, and the status entries of the signature and
// of the two verifications 0, 0 and OPENPQC_ERR_INVALID_SIGNATURE. That is one run, on the library's
// kernels. In a build with the variants (OPENPQC_PERF_EXPERIMENTS), on a device that takes them, five
// more runs follow, so that the test has launched every kernel that a call of the context can, on
// whatever variant: launches that are shared; the same with the hints and c in step, and with the
// hints alone; and the in-step kernels in launches that are not shared. The size of a launch decides
// between these in a call, and the test's launches are of one and two operations: each run sets what
// the size would decide (Variant) and takes its answers as the first does. A run makes the key pair
// and the signature only if their kernels are new in it; otherwise it verifies with those of the
// first run. The context keeps the variant it had. Its device memory holds
// no secret. All of it but the inputs is set to a pattern first (0xA5: no answer, and no status
// the test accepts), so that only what the kernels write can pass: device memory is not cleared
// when it is allocated, and the memory of an earlier self-test, with its answers, can come back at
// the same address, where a device that ran no kernel would read them. It is zeroed before it is
// freed, and freed on every way out, an exception included (taking the context's lock can throw
// std::system_error). The workspace is create's to zeroize. Returns 0,
// OPQC_SYCL_MLDSA_SELF_TEST_FAIL, -1 (no device memory) or -2 (an exception, or the context has
// failed).
int self_test(opqc_sycl_mldsa* ctx) {
    namespace st = gpu::self_test;
    const st::Answers* answers = nullptr;
    for (const st::Answers& a : st::answers) {
        if (a.level == ctx->level) answers = &a;
    }
    if (!answers) return OPQC_SYCL_MLDSA_SELF_TEST_FAIL;
    std::size_t pk = 0, sk = 0, sig = 0;
    with_level(ctx->level, [&](auto p) {
        using S = Sizes<decltype(p)>;
        pk = S::pk;
        sk = S::sk;
        sig = S::sig;
    });
    constexpr std::size_t M = st::MESSAGE_BYTES;
    // device memory: xi | rnd = 0 | 3 offsets (the message twice) | the message twice | pk twice |
    // sk | the signature and its tampered copy | 3 status entries
    const std::size_t o_rnd = 32, o_offsets = 64, o_msg = o_offsets + 24, o_pk = (o_msg + 2 * M + 7) / 8 * 8,
                      o_sk = o_pk + 2 * pk, o_sig = o_sk + sk, o_st = (o_sig + 2 * sig + 7) / 8 * 8, total = o_st + 16;
    // the device memory's host copy: the inputs, then the pattern (may throw: before the device memory exists)
    std::vector<std::uint8_t> h(total, std::uint8_t{0xA5});
    for (std::size_t i = 0; i < 32; i++) h[i] = st::xi(i);
    std::memset(&h[o_rnd], 0, 32);
    const std::uint64_t offsets[3] = {0, M, 2 * M};
    std::memcpy(&h[o_offsets], offsets, sizeof offsets);
    for (std::size_t i = 0; i < M; i++) h[o_msg + i] = h[o_msg + M + i] = st::message(i);
    std::uint8_t ctxstr[st::CONTEXT_BYTES];
    for (std::size_t i = 0; i < st::CONTEXT_BYTES; i++) ctxstr[i] = st::context(i);

    // The device memory, zeroized and freed when the self-test returns or throws. The zeroization is
    // queued behind the work that uses the memory (the queue is in order) and waited for, so that the
    // free, which does not wait (sycl::free), comes after that work. wipe() runs it once: 0, or -2 if
    // it failed (the context has then failed).
    struct Memory {
        opqc_sycl_mldsa* owner;
        std::uint8_t* p;
        std::size_t size;
        bool wiped = false;
        int wipe() noexcept {
            if (!p || wiped) return 0;
            wiped = true;
            return owner->guard([&] {
                owner->queue.memset(p, 0, size).wait();
                return 0;
            });
        }
        ~Memory() {
            wipe();
            openpqc::gpu::device_free(owner->queue, p);
        }
    } memory{ctx, static_cast<std::uint8_t*>(openpqc::gpu::device_malloc(ctx->queue, total)), total};
    std::uint8_t* const d = memory.p;
    if (!d) return -1;
    auto* status = reinterpret_cast<std::int32_t*>(d + o_st);
    const auto* offs = reinterpret_cast<const std::uint64_t*>(d + o_offsets);
    const auto put = [&](std::size_t off, std::size_t bytes) {
        return openpqc::gpu::copy(ctx, d + off, h.data() + off, bytes, true);
    };
    const auto get = [&](std::size_t off, std::size_t bytes) {
        return openpqc::gpu::copy(ctx, h.data() + off, d + off, bytes, true);
    };
    // The runs: which kernels (kinds), and what the size of a launch would decide: whether launches are shared,
    // and whether the hints and c are taken in step. `keys`, `signs`: whether the run makes the key pair and the
    // signature, or takes those of the first run.
    struct Run {
        unsigned kinds;
        bool shared, hints, ball, keys, signs;
    };
    std::vector<Run> runs = {{0, false, false, false, true, true}};   // the library's kernels
#if defined(OPENPQC_MLDSA_SYCL_EXPERIMENTS)
    // (given back on every way out: the calls below can throw, as taking the context's lock can)
    struct Restore {
        opqc_sycl_mldsa* owner;
        gpu::Variant variant;
        ~Restore() { owner->experiment = variant; }
    } restore{ctx, ctx->experiment};
    {
        namespace ex = gpu::experiment;
        const Run on_variants[] = {{ex::TOGETHER, true, false, false, true, true},    // shared launches
                                   {ex::ALL, true, true, true, false, true},          //   with the hints and c in step
                                   {ex::ALL, true, true, false, false, false},        //   with the hints in step
                                   {ex::IN_STEP, false, true, true, false, false},    // in step, not shared
                                   {ex::IN_STEP, false, true, false, false, false}};
        for (const Run& run : on_variants) {   // those that the context's device takes (set_variant)
            if ((run.kinds & ~ctx->measured) == 0) runs.push_back(run);
        }
    }
#endif
    std::vector<std::uint8_t> first;   // pk, sk and the signature of the first run, once they are the answers
    int rc = 0;
    bool ok = true;
    for (std::size_t r = 0; r < runs.size() && rc == 0 && ok; r++) {
        const Run& run = runs[r];
#if defined(OPENPQC_MLDSA_SYCL_EXPERIMENTS)
        ctx->experiment.kinds = run.kinds;
        ctx->experiment.device_items = run.shared ? SIZE_MAX : 0;
        ctx->experiment.hints_from = run.hints ? 1 : SIZE_MAX;
        ctx->experiment.ball_from = run.ball ? 1 : SIZE_MAX;
#endif
        // the outputs: the pattern again, but for a key pair and a signature that the run does not make
        std::fill(h.begin() + static_cast<std::ptrdiff_t>(o_pk), h.end(), std::uint8_t{0xA5});
        if (!run.keys) {
            std::memcpy(&h[o_pk], &first[0], pk);
            std::memcpy(&h[o_sk], &first[pk], sk);
        }
        if (!run.signs) std::memcpy(&h[o_sig], &first[pk + sk], sig);
        rc = r == 0 ? put(0, total) : put(o_pk, total - o_pk);   // the inputs once
        if (rc == 0 && run.keys) rc = opqc_sycl_mldsa_keypair_derand(ctx, d + o_pk, d + o_sk, d, 1);
        if (rc == 0 && run.signs)
            rc = opqc_sycl_mldsa_sign_derand(ctx, d + o_sig, d + o_msg, offs, ctxstr, st::CONTEXT_BYTES, d + o_rnd,
                                             d + o_sk, status, 1);
        if (rc == 0) rc = get(o_pk, pk);
        if (rc == 0) rc = get(o_sig, sig);
        if (rc == 0) {
            std::memcpy(&h[o_pk + pk], &h[o_pk], pk);        // the same key for both
            std::memcpy(&h[o_sig + sig], &h[o_sig], sig);
            h[o_sig + sig + st::TAMPERED_BYTE] ^= 1;          // the tampered signature
            rc = put(o_pk + pk, pk);
        }
        if (rc == 0) rc = put(o_sig + sig, sig);
        if (rc == 0)
            rc = opqc_sycl_mldsa_verify(ctx, d + o_sig, d + o_msg, offs, ctxstr, st::CONTEXT_BYTES, d + o_pk,
                                        status + 1, 2);
        if (rc == 0) rc = get(o_sk, sk);
        if (rc == 0) rc = get(o_st, 3 * sizeof(std::int32_t));
        if (rc != 0) break;
        std::uint8_t hash[32];
        opqc_sha3_256(hash, &h[o_pk], pk);
        ok = ok && std::memcmp(hash, answers->pk.data(), 32) == 0;
        opqc_sha3_256(hash, &h[o_sk], sk);
        ok = ok && std::memcmp(hash, answers->sk.data(), 32) == 0;
        opqc_sha3_256(hash, &h[o_sig], sig);
        ok = ok && std::memcmp(hash, answers->sig.data(), 32) == 0;
        std::int32_t s[3];
        std::memcpy(s, &h[o_st], sizeof s);
        ok = ok && (s[0] == 0 || !run.signs) && s[1] == 0 && s[2] == OPENPQC_ERR_INVALID_SIGNATURE;
        if (r == 0) {
            first.assign(h.begin() + static_cast<std::ptrdiff_t>(o_pk), h.begin() + static_cast<std::ptrdiff_t>(o_pk + pk));
            first.insert(first.end(), h.begin() + static_cast<std::ptrdiff_t>(o_sk),
                         h.begin() + static_cast<std::ptrdiff_t>(o_sk + sk));
            first.insert(first.end(), h.begin() + static_cast<std::ptrdiff_t>(o_sig),
                         h.begin() + static_cast<std::ptrdiff_t>(o_sig + sig));
        }
    }
    const int wiped = memory.wipe();
    if (rc == 0) rc = wiped;
    if (rc == -2) return -2;
    if (rc != 0) return OPQC_SYCL_MLDSA_SELF_TEST_FAIL;   // a refusal or a failed pair-wise consistency test
    return ok ? 0 : OPQC_SYCL_MLDSA_SELF_TEST_FAIL;
}
#endif // OPQC_MLDSA_SYCL_SELF_TEST

// The randomized calls: xi or rnd from opqc_randombytes (Core/opqc_platform.h: the source registered
// with opqc_set_randombytes if there is one, else the application's opqc_external_randombytes in a
// build with OPENPQC_EXTERNAL_RANDOMBYTES, else the operating system's generator, the default; in FIPS
// 140-3 mode only the module's HMAC_DRBG, which refuses every registration), 32
// bytes per operation, copied into the workspace and destroyed whatever happened
// (Core/sycl/opqc_sycl_context.hpp, with_random_coins: xi is as secret as the key it expands to),
// then the derandomized operation. A result `sticky` of a chunk (a signature at the signing limit;
// a key pair that failed KeyGen's pair-wise consistency test) is remembered while the other chunks
// go on.
template <class F>
int with_random_coins(opqc_sycl_mldsa* ctx, std::size_t n, int sticky, F f) {
    return openpqc::gpu::with_random_coins(ctx, n, 32, ctx->ws.coins, OPENPQC_ERR_RNG, sticky, f,
                                           [&](std::size_t m) { zeroize_workspace(ctx, m, 0, gpu::bit(gpu::COINS)); });
}

// The randomized signing calls: launch(off, m, rnd) signs operations off .. off + m - 1 with the
// rnd of their launch. Called with the lock held. A call without a status buffer reports the errors
// of its signatures as the derandomized calls do (sign_any), over all its launches, which all run:
// a refused key (OPENPQC_ERR_INVALID_SECRET_KEY) before a signature at the signing limit.
template <class F>
int sign_random(opqc_sycl_mldsa* ctx, std::size_t n, F launch) {
    bool refused_key = false;
    const int rc = with_random_coins(ctx, n, OPENPQC_ERR_SIGNING_LIMIT, [&](std::size_t off, std::size_t m,
                                                                               const std::uint8_t* rnd) {
        int r = launch(off, m, rnd);
        if (r == OPENPQC_ERR_INVALID_SECRET_KEY) {
            refused_key = true;
            r = 0;
        }
        return r;
    });
    return refused_key && (rc == 0 || rc == OPENPQC_ERR_SIGNING_LIMIT) ? OPENPQC_ERR_INVALID_SECRET_KEY : rc;
}

// create, on the device with index `device` (opqc_sycl_mldsa_create) or on the device `given`, in the SYCL
// context `app` if it is not nullptr (the GPU API, Core/sycl/opqc_sycl_backends.hpp), with the self-test in a
// build with it (CREATE_SELF_TEST)
// The workspace's extra bytes, after the 256-byte aligned sections: the context string, then the counters
constexpr std::size_t EXTRA_BYTES = 256 + 256;

// The arguments that create takes: a level of FIPS 204 and 1 to UINT32_MAX operations per launch
bool accepted(int level, std::size_t max_batch) {
    return (level == 44 || level == 65 || level == 87) && max_batch != 0 && max_batch <= UINT32_MAX;
}

// The bytes of the workspace that create allocates (allocate, below), 0 for arguments it refuses
std::size_t workspace_size(int level, std::size_t max_batch) {
    if (!accepted(level, max_batch)) return 0;
    std::array<std::size_t, gpu::SECTIONS> per_op{};
    with_level(level, [&](auto p) { per_op = gpu::section_bytes<decltype(p)>(); });
    return openpqc::gpu::workspace_bytes(per_op, max_batch, EXTRA_BYTES);
}

int create_context(opqc_sycl_mldsa** out, int level, std::size_t max_batch, int device, const sycl::device* given,
           const sycl::context* app) {
    if (!out) return -1;
    *out = nullptr;
    if (!accepted(level, max_batch)) return -1;
    return guarded([&] {
        sycl::device dev;
        if (given) dev = *given;
        else if (!openpqc::gpu::select_device(device, dev)) return -1;
        // destroyed on every way out but the last (an exception included: no leak of device memory)
        std::unique_ptr<opqc_sycl_mldsa, void (*)(opqc_sycl_mldsa*)> ctx(
                new opqc_sycl_mldsa(dev, level, max_batch, app), [](opqc_sycl_mldsa* c) { openpqc::gpu::destroy(c); });
        std::array<std::size_t, gpu::SECTIONS> per_op{};
        with_level(level, [&](auto p) { per_op = gpu::section_bytes<decltype(p)>(); });
        // 256-byte aligned sections; then the context string and the counters
        std::uint8_t* extra = ctx->allocate(per_op, EXTRA_BYTES);
        if (!extra) return -1;
        const auto at = [&](Section s) { return ctx->section(s); };
        const auto words = [&](Section s) { return reinterpret_cast<std::uint32_t*>(at(s)); };
        ctx->ws = Workspace{at(gpu::SEEDS),       at(gpu::COINS),    words(gpu::MATRIX),
                            words(gpu::SECRETS),  at(gpu::MU),       at(gpu::TR),
                            at(gpu::RHO_PP),      words(gpu::LISTS), at(gpu::YBYTES),
                            words(gpu::SCRATCH),  words(gpu::W),     at(gpu::W1),
                            words(gpu::C),        at(gpu::SIG),      words(gpu::FLAGS),
                            words(gpu::BAD_KEY),
                            at(gpu::PCT_ZERO),    at(gpu::PCT_SIG),  reinterpret_cast<std::int32_t*>(at(gpu::PCT_STATUS)),
                            extra,                reinterpret_cast<std::uint32_t*>(extra + 256)};
#if defined(OPENPQC_MLDSA_SYCL_EXPERIMENTS)
        ctx->measured = gpu::experiment::any_device.load()
                                ? gpu::experiment::ALL
                                : gpu::experiment::measured_on(openpqc::gpu::device_class(dev));
        ctx->experiment.device_items = std::size_t{1024} * dev.get_info<sycl::info::device::max_compute_units>();
        set_variant(ctx.get(), gpu::experiment::initial_experiment.load());   // before the self-test
#endif
#if OPQC_MLDSA_SYCL_SELF_TEST
        const int rc = self_test(ctx.get());
        if (rc != 0) return rc;
        // The self-test's values are public, but its calls leave some of them in the workspace (A^, the
        // challenges and results of its signing attempts, its lists and counters), in sections that hold the
        // caller's values later: a new context holds none of them. A context that fails here returns -2 (no
        // context). Without the self-test the workspace is as allocate() left it: zero.
        ctx->wipe_workspace();
        if (ctx->check() != 0) return -2;
        ctx->stats = {};
#endif
        *out = ctx.release();
        return 0;
    });
}

} // namespace

extern "C" int opqc_sycl_mldsa_create(opqc_sycl_mldsa** out, int level, std::size_t max_batch, int device) {
    return create_context(out, level, max_batch, device, nullptr, nullptr);
}

// Waits, zeroizes the whole workspace and frees it, each step on its own, as far as the device
// still accepts work; a device error found here does not end the process
// (Core/sycl/opqc_sycl_context.hpp names what it cannot catch: an error that the SYCL runtime gives
// to the handler of the SYCL context instead of the queue's, and a failure inside the runtime itself,
// such as DPC++ on CUDA aborting in an event's destructor after a sticky fault)
extern "C" void opqc_sycl_mldsa_destroy(opqc_sycl_mldsa* ctx) { openpqc::gpu::destroy(ctx); }

extern "C" const char* opqc_sycl_mldsa_device_name(const opqc_sycl_mldsa* ctx) {
    return ctx ? ctx->device_name.c_str() : "";
}

// Waits for all the work queued on the context: 0, or -2 if the context has failed, before or
// during the wait (the first time, the whole workspace is zeroized); -1 for NULL
extern "C" int opqc_sycl_mldsa_sync(opqc_sycl_mldsa* ctx) { return openpqc::gpu::sync(ctx); }

extern "C" int opqc_sycl_mldsa_set_speculation(opqc_sycl_mldsa* ctx, unsigned max_attempts, std::size_t fill) {
    if (!ctx || max_attempts == 0) return -1;
    const Lock lock(ctx->mutex);
    ctx->schedule = gpu::Schedule{max_attempts, fill};
    return 0;
}

extern "C" int opqc_sycl_mldsa_sign_stats(const opqc_sycl_mldsa* ctx, std::size_t* rounds, std::size_t* attempts) {
    if (!ctx) return -1;
    const Lock lock(ctx->mutex);
    if (rounds) *rounds = ctx->stats.rounds;
    if (attempts) *attempts = ctx->stats.attempts;
    return 0;
}

#if defined(OPENPQC_MLDSA_SYCL_EXPERIMENTS)
// The variant of the context's later calls (openpqc_mldsa_sycl.h)
extern "C" int opqc_sycl_mldsa_set_experiment(opqc_sycl_mldsa* ctx, unsigned variant) {
    if (!ctx || variant > gpu::experiment::ALL) return -1;
    const Lock lock(ctx->mutex);
    set_variant(ctx, variant);
    return 0;
}

// Testing interfaces (openpqc_mldsa_sycl.h): the variant that the contexts created from now on start with,
// whether they take every variant on any device, and the bytes of H's output that the in-step SampleInBall of
// the context's later calls may take
extern "C" int opqc_sycl_mldsa_testing_set_initial_experiment(unsigned variant) {
    if (variant > gpu::experiment::ALL) return -1;
    gpu::experiment::initial_experiment.store(variant);
    return 0;
}
extern "C" void opqc_sycl_mldsa_testing_set_any_device(int any) { gpu::experiment::any_device.store(any != 0); }
extern "C" int opqc_sycl_mldsa_testing_set_ball_bytes(opqc_sycl_mldsa* ctx, unsigned ball_bytes) {
    if (!ctx || ball_bytes > 128) return -1;
    const Lock lock(ctx->mutex);
    ctx->experiment.ball_bytes = ball_bytes == 0 ? 128 : ball_bytes;
    return 0;
}
#endif

namespace {

// Fail closed for KeyGen (openpqc_mldsa_sycl.h, Results): a call that failed (no randomness,
// an exception, a device error) zeroes pk and sk of all n operations, behind the work it queued and
// also on a context that has failed, as far as the device still accepts work, and waits for that,
// so that no key pair of the call, whole (the chunks before the failure) or partial, is left in the
// caller's buffers, and no write into them is left queued. Called with the lock held. (A key pair
// that failed the pair-wise consistency test is zeroed by the test, and the others are kept.)
void zero_key_pairs(opqc_sycl_mldsa* ctx, std::uint8_t* pk, std::uint8_t* sk, std::size_t n) {
    if (n == 0) return;
    with_level(ctx->level, [&](auto p) {
        using P = decltype(p);
        ctx->guard([&] {
            ctx->queue.memset(pk, 0, Sizes<P>::pk * n);
            ctx->queue.memset(sk, 0, Sizes<P>::sk * n);
            return 0;
        });
    });
    ctx->guard([&] {
        ctx->queue.wait();
        return 0;
    });
    ctx->check();
}

} // namespace

// KeyGen from n seeds xi; in a build with the pair-wise consistency test (KEYGEN_PCT) followed by
// it (keygen_pct): the call then returns OPENPQC_ERR_PCT if a key pair
// failed it, and that pair's pk and sk are zeros. Any other failure zeroes all of pk and sk.
extern "C" int opqc_sycl_mldsa_keypair_derand(opqc_sycl_mldsa* ctx, std::uint8_t* pk, std::uint8_t* sk,
                                              const std::uint8_t* seeds, std::size_t n) {
    if (!ctx || !aligned(pk, sk, seeds)) return -1;
    if (n > 0 && (!usable(ctx, pk) || !usable(ctx, sk) || !usable(ctx, seeds))) return -1;
    const Lock lock(ctx->mutex);
    std::size_t failed_pairs = 0;
    const int rc = chunked(ctx, n, gpu::KEYGEN_SECRETS, [&](std::size_t off, std::size_t m) {
        std::size_t slots = 0;
        with_level(ctx->level, [&](auto p) {
            using P = decltype(p);
            std::uint8_t* pk_chunk = pk + off * Sizes<P>::pk;
            std::uint8_t* sk_chunk = sk + off * Sizes<P>::sk;
            gpu::keygen<P>(ctx->queue, ctx->ws, pk_chunk, sk_chunk, seeds + off * 32, m, variant_of(ctx));
            if constexpr (gpu::KEYGEN_PCT)
                slots = gpu::keygen_pct<P>(ctx->queue, ctx->ws, ctx->schedule, ctx->max_batch, pk_chunk, sk_chunk, m,
                                           failed_pairs);
        });
        return slots;
    });
    if (rc != 0) zero_key_pairs(ctx, pk, sk, n);
    return rc == 0 && failed_pairs > 0 ? OPENPQC_ERR_PCT : rc;
}

extern "C" int opqc_sycl_mldsa_sign_derand(opqc_sycl_mldsa* ctx, std::uint8_t* sig, const std::uint8_t* msg,
                                           const std::uint64_t* offsets, const std::uint8_t* ctxstr,
                                           std::size_t ctxlen, const std::uint8_t* rnd, const std::uint8_t* sk,
                                           std::int32_t* status, std::size_t n) {
    if (!msg) return -1;
    return sign_any(ctx, sig, {msg, offsets, ctxlen}, ctxstr, nullptr, rnd, sk, false, status, n);
}

extern "C" int opqc_sycl_mldsa_sign_one_key_derand(opqc_sycl_mldsa* ctx, std::uint8_t* sig, const std::uint8_t* msg,
                                                   const std::uint64_t* offsets, const std::uint8_t* ctxstr,
                                                   std::size_t ctxlen, const std::uint8_t* rnd, const std::uint8_t* sk,
                                                   std::int32_t* status, std::size_t n) {
    if (!msg) return -1;
    return sign_any(ctx, sig, {msg, offsets, ctxlen}, ctxstr, nullptr, rnd, sk, true, status, n);
}

extern "C" int opqc_sycl_mldsa_sign_mu_derand(opqc_sycl_mldsa* ctx, std::uint8_t* sig, const std::uint8_t* mu,
                                              const std::uint8_t* rnd, const std::uint8_t* sk, std::int32_t* status,
                                              std::size_t n) {
    if (!mu) return -1;
    return sign_any(ctx, sig, {nullptr, nullptr, 0}, nullptr, mu, rnd, sk, false, status, n);
}

// msg == NULL: refused (verify_any) as a call without messages
extern "C" int opqc_sycl_mldsa_verify(opqc_sycl_mldsa* ctx, const std::uint8_t* sig, const std::uint8_t* msg,
                                      const std::uint64_t* offsets, const std::uint8_t* ctxstr, std::size_t ctxlen,
                                      const std::uint8_t* pk, std::int32_t* status, std::size_t n) {
    return verify_any(ctx, sig, {msg, offsets, ctxlen}, ctxstr, nullptr, pk, false, status, n);
}

extern "C" int opqc_sycl_mldsa_verify_one_key(opqc_sycl_mldsa* ctx, const std::uint8_t* sig, const std::uint8_t* msg,
                                              const std::uint64_t* offsets, const std::uint8_t* ctxstr,
                                              std::size_t ctxlen, const std::uint8_t* pk, std::int32_t* status,
                                              std::size_t n) {
    return verify_any(ctx, sig, {msg, offsets, ctxlen}, ctxstr, nullptr, pk, true, status, n);
}

extern "C" int opqc_sycl_mldsa_verify_mu(opqc_sycl_mldsa* ctx, const std::uint8_t* sig, const std::uint8_t* mu,
                                         const std::uint8_t* pk, std::int32_t* status, std::size_t n) {
    return verify_any(ctx, sig, {nullptr, nullptr, 0}, nullptr, mu, pk, false, status, n);
}

// The randomized calls check their arguments before they draw any randomness (a refused call
// returns -1, as its derandomized form does), and pass the coins in the workspace to it
extern "C" int opqc_sycl_mldsa_keypair(opqc_sycl_mldsa* ctx, std::uint8_t* pk, std::uint8_t* sk, std::size_t n) {
    if (!ctx || !aligned(pk, sk)) return -1;
    if (n > 0 && (!usable(ctx, pk) || !usable(ctx, sk))) return -1;
    const Lock lock(ctx->mutex);
    const int rc = with_random_coins(ctx, n, OPENPQC_ERR_PCT, [&](std::size_t off, std::size_t m,
                                                                            const std::uint8_t* xi) {
        int r = 0;
        with_level(ctx->level, [&](auto p) {
            using P = decltype(p);
            r = opqc_sycl_mldsa_keypair_derand(ctx, pk + off * Sizes<P>::pk, sk + off * Sizes<P>::sk, xi, m);
        });
        return r;
    });
    if (rc != 0 && rc != OPENPQC_ERR_PCT) zero_key_pairs(ctx, pk, sk, n);   // the earlier chunks' too
    return rc;
}

// sign_stats: the figures are cleared first, as in sign_any, and then by each launch's
// derandomized call, so that they are those of the last launch (0 and 0 if none ran)
extern "C" int opqc_sycl_mldsa_sign(opqc_sycl_mldsa* ctx, std::uint8_t* sig, const std::uint8_t* msg,
                                    const std::uint64_t* offsets, const std::uint8_t* ctxstr, std::size_t ctxlen,
                                    const std::uint8_t* sk, std::int32_t* status, std::size_t n) {
    if (!ctx) return -1;
    const Lock lock(ctx->mutex);
    ctx->stats = {};
    if (!msg || !sign_accepts(ctx, {msg, offsets, ctxlen}, ctxstr, nullptr, nullptr, sk, sig, status, n)) return -1;
    return sign_random(ctx, n, [&](std::size_t off, std::size_t m, const std::uint8_t* rnd) {
        int rc = 0;
        with_level(ctx->level, [&](auto p) {
            using P = decltype(p);
            rc = opqc_sycl_mldsa_sign_derand(ctx, sig + off * Sizes<P>::sig, msg, offsets + off, ctxstr, ctxlen, rnd,
                                             sk + off * Sizes<P>::sk, status ? status + off : nullptr, m);
        });
        return rc;
    });
}

extern "C" int opqc_sycl_mldsa_sign_one_key(opqc_sycl_mldsa* ctx, std::uint8_t* sig, const std::uint8_t* msg,
                                            const std::uint64_t* offsets, const std::uint8_t* ctxstr,
                                            std::size_t ctxlen, const std::uint8_t* sk, std::int32_t* status,
                                            std::size_t n) {
    if (!ctx) return -1;
    const Lock lock(ctx->mutex);
    ctx->stats = {};
    if (!msg || !sign_accepts(ctx, {msg, offsets, ctxlen}, ctxstr, nullptr, nullptr, sk, sig, status, n)) return -1;
    return sign_random(ctx, n, [&](std::size_t off, std::size_t m, const std::uint8_t* rnd) {
        int rc = 0;
        with_level(ctx->level, [&](auto p) {
            using P = decltype(p);
            rc = opqc_sycl_mldsa_sign_one_key_derand(ctx, sig + off * Sizes<P>::sig, msg, offsets + off, ctxstr,
                                                     ctxlen, rnd, sk, status ? status + off : nullptr, m);
        });
        return rc;
    });
}

// Memory (Core/sycl/opqc_sycl_context.hpp)
extern "C" void* opqc_sycl_mldsa_malloc(opqc_sycl_mldsa* ctx, std::size_t bytes) {
    return ctx ? openpqc::gpu::device_malloc(ctx->queue, bytes) : nullptr;
}

extern "C" void* opqc_sycl_mldsa_malloc_host(opqc_sycl_mldsa* ctx, std::size_t bytes) {
    return ctx ? openpqc::gpu::host_malloc(ctx->queue, bytes) : nullptr;
}

extern "C" void opqc_sycl_mldsa_free(opqc_sycl_mldsa* ctx, void* p) {
    if (ctx) openpqc::gpu::device_free(ctx->queue, p);
}

// Copies behind the context's work: -1 for a NULL pointer (bytes > 0), -2 once the context has
// failed (the copy is still made as far as the device allows)
extern "C" int opqc_sycl_mldsa_memcpy(opqc_sycl_mldsa* ctx, void* dst, const void* src, std::size_t bytes) {
    return openpqc::gpu::copy(ctx, dst, src, bytes, true);
}

extern "C" int opqc_sycl_mldsa_memcpy_async(opqc_sycl_mldsa* ctx, void* dst, const void* src, std::size_t bytes) {
    return openpqc::gpu::copy(ctx, dst, src, bytes, false);
}

// ---------------------------------------------------------------------- the GPU API (openpqc/sycl.h)

namespace {

// The deterministic variant (FIPS 204, Section 3.4): rnd = {0}^32 for every signature, from the coin section of
// the workspace, zeroed for each launch of max_batch operations. Called with the lock held. A context that has
// failed signs nothing (-2).
template <class F>
int with_zero_coins(opqc_sycl_mldsa* ctx, std::size_t n, F f) {
    const Lock lock(ctx->mutex);
    int rc = ctx->check();
    for (std::size_t off = 0; off < n && rc == 0; off += ctx->max_batch) {
        const std::size_t m = std::min(n - off, ctx->max_batch);
        rc = ctx->guard([&] {
            ctx->queue.memset(ctx->ws.coins, 0, 32 * m);
            return 0;
        });
        if (rc == 0) rc = f(off, m, static_cast<const std::uint8_t*>(ctx->ws.coins));
    }
    return rc == -2 ? ctx->check() : rc;
}

// Signing with rnd from the caller, the RNG or zeros: the arguments are checked for the whole call before any
// randomness is drawn, then every launch goes to sign_any with its own rnd (as opqc_sycl_mldsa_sign does, and,
// like it, under the lock, with sign_stats cleared first and the errors of the randomized call by sign_random)
int sign_with(opqc_sycl_mldsa* ctx, std::uint8_t* sig, const gpu::Messages& msgs, const std::uint8_t* ctxstr,
              const std::uint8_t* mu, openpqc::gpu::Coins coins, const std::uint8_t* rnd, const std::uint8_t* sk,
              bool one_key, std::int32_t* status, std::size_t n) {
    if (!ctx) return -1;
    if (coins == openpqc::gpu::Coins::given) return sign_any(ctx, sig, msgs, ctxstr, mu, rnd, sk, one_key, status, n);
    const Lock lock(ctx->mutex);
    ctx->stats = {};
    if ((!msgs.msg && !mu) || !sign_accepts(ctx, msgs, ctxstr, mu, nullptr, sk, sig, status, n)) return -1;
    const auto launch = [&](std::size_t off, std::size_t m, const std::uint8_t* r) {
        int rc = 0;
        with_level(ctx->level, [&](auto p) {
            using S = Sizes<decltype(p)>;
            rc = sign_any(ctx, sig + off * S::sig, msgs.msg ? openpqc::gpu::chunk(msgs, off) : msgs, ctxstr,
                          mu ? mu + off * 64 : nullptr, r, one_key ? sk : sk + off * S::sk, one_key,
                          status ? status + off : nullptr, m);
        });
        return rc;
    };
    if (coins == openpqc::gpu::Coins::random) return sign_random(ctx, n, launch);
    return with_zero_coins(ctx, n, launch);
}

} // namespace

int openpqc::gpu::mldsa_create(opqc_sycl_mldsa** out, int level, std::size_t max_batch, const sycl::device& dev,
                               const sycl::context* app) {
    return create_context(out, level, max_batch, -1, &dev, app);
}

std::size_t openpqc::gpu::mldsa_workspace_bytes(int level, std::size_t max_batch) {
    return workspace_size(level, max_batch);
}

openpqc::gpu::Handle openpqc::gpu::handle(opqc_sycl_mldsa* ctx) {
    return {&ctx->queue, &ctx->mutex, &ctx->device_name, ctx->max_batch, ctx->mem_bytes};
}

int openpqc::gpu::mldsa_sign(opqc_sycl_mldsa* ctx, std::uint8_t* sig, const Messages& msgs, const std::uint8_t* ctxstr,
                             const std::uint8_t* mu, Coins coins, const std::uint8_t* rnd, const std::uint8_t* sk,
                             bool one_key, std::int32_t* status, std::size_t n) {
    return sign_with(ctx, sig, msgs, ctxstr, mu, coins, rnd, sk, one_key, status, n);
}

int openpqc::gpu::mldsa_verify(opqc_sycl_mldsa* ctx, const std::uint8_t* sig, const Messages& msgs,
                               const std::uint8_t* ctxstr, const std::uint8_t* mu, const std::uint8_t* pk, bool one_key,
                               std::int32_t* status, std::size_t n) {
    return verify_any(ctx, sig, msgs, ctxstr, mu, pk, one_key, status, n);
}
