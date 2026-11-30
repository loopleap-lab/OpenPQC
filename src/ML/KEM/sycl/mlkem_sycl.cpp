// Copyright (c) The OpenPQC project authors
// SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
//
// mlkem_sycl.cpp  --  batched ML-KEM (FIPS 203) on GPUs with SYCL 2020: the translation unit and its host side
//
// Runs many independent ML-KEM operations at once on a SYCL device, compiled with Intel DPC++ or AdaptiveCpp
// (tested on NVIDIA and Intel GPUs and on CPUs; AMD GPUs should work but are untested). The results are
// byte-identical to the CPU library. The device code is in the parts included below, named after the scheme
// layer's files: start with mlkem_internal.hpp, Algorithms 16 to 18 as sequences of stages. This file holds
// the context, the checks of the arguments, the calls in chunks, what a failure leaves, and the C API.
//
// Secrets: seeds, PRF outputs, m', K-bar and coins wait in the workspace and are zeroized after every
//          launch (workspace.hpp); the arithmetic stages clear their local memory before they end.
// Design:  ../README.md, "GPU backend (`sycl/`)".

// Compiled as part of the library: the header-only C++ layers it uses get the library's names (Core/abi.hpp).
#define OPENPQC_LIBRARY_TRANSLATION_UNIT 1

// Whether create runs the known-answer self-test (self_test) of the context's level on the device, and fails
// with OPQC_SYCL_MLKEM_SELF_TEST_FAIL if the device computes a wrong result: in FIPS 140-3 mode
// (OPENPQC_FIPS140_3), as the other two backends and the CPU library do it, since FIPS 140-3 asks a module to
// test an algorithm before it uses it (IG 10.3.A), and the compilers of device code have been seen to
// miscompile code like this, some of them at run time on the machine that runs it; and where the developer
// definition OPENPQC_MLKEM_SYCL_CREATE_SELF_TEST is given (the white-box test test_mlkem_sycl_faults_pct; no
// target of the libraries defines it). Without it, the self-test and its answers are not compiled at all, so
// that no library of an ordinary build holds them (test gpu_self_test): there, only the tests compare the
// device's results with the CPU library's.
#if defined(OPENPQC_FIPS140_3) || defined(OPENPQC_MLKEM_SYCL_CREATE_SELF_TEST)
#define OPQC_MLKEM_SYCL_SELF_TEST 1
#else
#define OPQC_MLKEM_SYCL_SELF_TEST 0
#endif

#include "ML/KEM/sycl/openpqc_mlkem_sycl.h"

#include <sycl/sycl.hpp>

#include <array>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "Core/opqc_platform.h"
#include "Core/opqc_sha3.h"
#include "Core/sycl/opqc_sycl_backends.hpp"
#include "Core/sycl/opqc_sycl_context.hpp"
#include "Core/sycl/opqc_sycl_runtime.hpp"
#include "Core/sycl/opqc_sycl_sponge.hpp"
#include "Core/sycl/opqc_sycl_team.hpp"
#include "ML/KEM/math/mlkem_encode.h"
#include "ML/KEM/math/mlkem_field.h"
#include "ML/KEM/math/mlkem_ntt.h"
#include "ML/KEM/math/mlkem_sample.h"
#include "ML/KEM/openpqc_mlkem.h"
#include "ML/KEM/scheme/parameter_sets.hpp"
#if OPQC_MLKEM_SYCL_SELF_TEST
#include "ML/KEM/sycl/self_test.hpp"
#endif

// The device code, in reading order: each part includes the ones it builds on
#include "ML/KEM/sycl/workspace.hpp"
#include "ML/KEM/sycl/polynomials.hpp"
#include "ML/KEM/sycl/kpke.hpp"
#include "ML/KEM/sycl/mlkem_internal.hpp"
#include "ML/KEM/sycl/pct.hpp"
#if defined(OPENPQC_MLKEM_SYCL_EXPERIMENTS)
#include "ML/KEM/sycl/experiments.hpp"
#endif

static_assert(OPQC_SYCL_MLKEM_RNG_FAIL == OPENPQC_ERR_RNG &&
              OPQC_SYCL_MLKEM_INVALID_PK == OPENPQC_ERR_INVALID_PUBLIC_KEY &&
              OPQC_SYCL_MLKEM_INVALID_SK == OPENPQC_ERR_INVALID_SECRET_KEY);

namespace openpqc::mlkem::gpu {
namespace {
// Whether create runs the known-answer self-test (self_test; OPQC_MLKEM_SYCL_SELF_TEST, above), for the tests: the
// code itself uses the preprocessor's answer
[[maybe_unused]] constexpr bool CREATE_SELF_TEST = OPQC_MLKEM_SYCL_SELF_TEST != 0;
} // namespace
} // namespace openpqc::mlkem::gpu

// ====================================================================== C API

using namespace openpqc::mlkem;
using openpqc::mlkem::gpu::Section;
using openpqc::mlkem::gpu::Workspace;

// The queue, the workspace and the lock (Core/sycl/opqc_sycl_context.hpp). Every call holds the
// lock while it queues its work, so that the calls of several threads on one context take turns:
// an in-order queue runs commands in the order they arrive, and without the lock the stages of two
// calls interleave over the one workspace (one call's kernels then read the other's seeds, coins
// or m', or the zeros of the other's wipe). The page-locked host buffer of the coins and the
// failed state are Context's; `allocations` remembers the size of every buffer that
// opqc_sycl_mlkem_malloc and _malloc_host have handed out, so that opqc_sycl_mlkem_free can wipe it.
struct opqc_sycl_mlkem : openpqc::gpu::Context<openpqc::mlkem::gpu::SECTIONS> {
    struct Allocation {
        std::size_t bytes;
        bool host;   // page-locked host memory
    };
    int level;
    Workspace ws{};
    std::unordered_map<void*, Allocation> allocations;   // under the lock
#if defined(OPENPQC_MLKEM_SYCL_EXPERIMENTS)
    unsigned experiment = 0;   // the launch variant the calls run (set_variant); 0: the library's launches
    unsigned takes = 0;        // the variants that the context's device takes (experiment::taken_on)
#endif

    opqc_sycl_mlkem(const sycl::device& dev, int lvl, std::size_t batch, const sycl::context* app)
        : openpqc::gpu::Context<openpqc::mlkem::gpu::SECTIONS>(dev, batch, app), level(lvl) {}
};

namespace {

using openpqc::gpu::guarded;
using openpqc::gpu::Lock;
using openpqc::mlkem::gpu::DECAPS_SECRETS;
using openpqc::mlkem::gpu::ENCAPS_SECRETS;
using openpqc::mlkem::gpu::KEYGEN_SECRETS;

// The launches of a call: the one place that says which kernels a call of the context launches. The library's
// (mlkem_internal.hpp, pct.hpp), or, in a build with OPENPQC_PERF_EXPERIMENTS and on a context that has been
// given one, those of a launch variant (experiments.hpp). The three operations and the pair-wise consistency
// test go through launch_*; create takes the variants of its device (adopt_variants), and its self-test runs on
// every set of launches that a call of the context can use (on_each_launch_set).
#if defined(OPENPQC_MLKEM_SYCL_EXPERIMENTS)
// The launch variant that the context's calls run from now on: what `variant` has of the variants that the
// context's device takes (experiment::taken_on: SIDE_BY_SIDE on a GPU only)
void set_variant(opqc_sycl_mlkem* ctx, unsigned variant) { ctx->experiment = variant & ctx->takes; }

template <class P, class... A>
void launch_keygen(opqc_sycl_mlkem* ctx, A... a) {
    if (ctx->experiment != 0) gpu::experiment::keygen<P>(ctx->queue, ctx->ws, a..., ctx->experiment);
    else gpu::keygen<P>(ctx->queue, ctx->ws, a...);
}
template <class P, class... A>
void launch_encaps(opqc_sycl_mlkem* ctx, A... a) {
    if (ctx->experiment != 0) gpu::experiment::encaps<P>(ctx->queue, ctx->ws, a..., ctx->experiment);
    else gpu::encaps<P>(ctx->queue, ctx->ws, a...);
}
template <class P, class... A>
void launch_decaps(opqc_sycl_mlkem* ctx, A... a) {
    if (ctx->experiment != 0) gpu::experiment::decaps<P>(ctx->queue, ctx->ws, a..., ctx->experiment);
    else gpu::decaps<P>(ctx->queue, ctx->ws, a...);
}
template <class P, class... A>
void launch_keygen_pct(opqc_sycl_mlkem* ctx, A... a) {
    if (ctx->experiment != 0) gpu::experiment::keygen_pct<P>(ctx->queue, ctx->ws, a..., ctx->experiment);
    else gpu::keygen_pct<P>(ctx->queue, ctx->ws, a...);
}

// The variants that the new context's device takes, and the one that its calls start with
void adopt_variants(opqc_sycl_mlkem* ctx, const sycl::device& dev) {
    namespace ex = gpu::experiment;
    ctx->takes = ex::taken_on(dev.is_gpu() || ex::any_device.load());
    set_variant(ctx, ex::initial_experiment.load());
}

// f(ctx) on the library's launches, and once more on the sum of the variants that the device takes, whose
// kernels are those of each variant alone. The context keeps the variant it had. Returns the first result of f
// that is not 0.
template <class F>
int on_each_launch_set(opqc_sycl_mlkem* ctx, F f) {
    // (given back on every way out: f can throw, as taking the context's lock can)
    struct Restore {
        opqc_sycl_mlkem* owner;
        unsigned variant;
        ~Restore() { owner->experiment = variant; }
    } restore{ctx, ctx->experiment};
    namespace ex = gpu::experiment;
    set_variant(ctx, 0);
    int rc = f(ctx);
    set_variant(ctx, ex::PRF_ONCE | ex::SIDE_BY_SIDE);
    if (rc == 0 && ctx->experiment != 0) rc = f(ctx);
    return rc;
}
#else
template <class P, class... A>
void launch_keygen(opqc_sycl_mlkem* ctx, A... a) {
    gpu::keygen<P>(ctx->queue, ctx->ws, a...);
}
template <class P, class... A>
void launch_encaps(opqc_sycl_mlkem* ctx, A... a) {
    gpu::encaps<P>(ctx->queue, ctx->ws, a...);
}
template <class P, class... A>
void launch_decaps(opqc_sycl_mlkem* ctx, A... a) {
    gpu::decaps<P>(ctx->queue, ctx->ws, a...);
}
template <class P, class... A>
void launch_keygen_pct(opqc_sycl_mlkem* ctx, A... a) {
    gpu::keygen_pct<P>(ctx->queue, ctx->ws, a...);
}
inline void adopt_variants(opqc_sycl_mlkem*, const sycl::device&) {}
template <class F>
int on_each_launch_set(opqc_sycl_mlkem* ctx, F f) {
    return f(ctx);
}
#endif

// Zeroizes the given secret workspace sections of the first `ops` operations; the memsets are
// queued behind the operation that used them.
void zeroize_workspace(opqc_sycl_mlkem* ctx, std::size_t ops, unsigned sections) {
    ctx->zeroize(sections, ops);
}

// Runs f(offset, count) over chunks of at most max_batch operations (Core's chunked): nothing on a
// context that has failed; after every chunk the secret sections it used are zeroized, and the
// whole workspace if a chunk fails part way or the device fails, as far as the device still
// accepts work (FIPS 203, Section 3.3). Called with the lock held. Returns 0 or -2.
template <class F>
int chunked(opqc_sycl_mlkem* ctx, std::size_t n, unsigned sections, F f) {
    return openpqc::gpu::chunked(
            ctx, n, sections,
            [&](std::size_t off, std::size_t m) {
                f(off, m);
                return std::size_t{0};
            },
            [&](std::size_t ops, std::size_t, unsigned mask) { zeroize_workspace(ctx, ops, mask); });
}

template <class F>
void with_level(int level, F f) {
    switch (level) {
        case 512: f(params::ML_KEM_512{}); break;
        case 768: f(params::ML_KEM_768{}); break;
        default: f(params::ML_KEM_1024{}); break;
    }
}

// The byte sizes of the context's parameter set
struct LevelSizes {
    std::size_t ek, dk, ct;
};
LevelSizes sizes_of(int level) {
    LevelSizes s{};
    with_level(level, [&](auto p) {
        using S = Sizes<decltype(p)>;
        s = {S::ek, S::dk, S::ct};
    });
    return s;
}

// Whether p can be a buffer of the kernels: not NULL, aligned to `alignment` (the kernels rely on
// it, openpqc::gpu::buffer), and USM memory of the context's SYCL context, which its device can
// use (device, shared or page-locked host memory). A NULL pointer or memory the device cannot use
// (pageable host memory, another device's memory) would make the device fault, or, as on an Intel GPU
// under DPC++'s Level Zero backend, be read as zeros, and the call would report results computed from
// them.
bool usable(const opqc_sycl_mlkem* ctx, const void* p, std::size_t alignment) {
    if (!p || !openpqc::gpu::aligned(alignment, p)) return false;
    try {
        return sycl::get_pointer_type(p, ctx->queue.get_context()) != sycl::usm::alloc::unknown;
    } catch (...) {
        return false;
    }
}
bool usable(const opqc_sycl_mlkem* ctx, const void* p) {
    return usable(ctx, p, openpqc::gpu::BUFFER_ALIGN);
}

// Whether n operations' buffers fit in size_t (dk is the largest per-operation buffer)
bool count_fits(const opqc_sycl_mlkem* ctx, std::size_t n) {
    return n <= SIZE_MAX / sizes_of(ctx->level).dk;
}

// An output of a call: n operations of `bytes` bytes each, from p
struct Output {
    void* p;
    std::size_t bytes;
};

// Fail closed (openpqc_mlkem_sycl.h): queues the fill of the call's n status entries with
// OPQC_SYCL_MLKEM_FAILED (Core's fill_status; status is NULL for KeyGen, which has none) and the
// zeroization of its outputs behind the work the call has queued, also on a context that has
// failed, as far as the device still accepts work; then waits for them, so that the call leaves no
// write into the caller's buffers behind it (they may be read, reused or freed at once: sycl::free
// does not wait). Called with the lock held. An exception fails the context, and check() then
// zeroizes the whole workspace once.
void fail_closed(opqc_sycl_mlkem* ctx, std::int32_t* status, std::size_t n, std::initializer_list<Output> outputs) {
    openpqc::gpu::fill_status(ctx, status, std::int32_t{OPQC_SYCL_MLKEM_FAILED}, n);
    for (const Output& o : outputs) {
        if (o.p && n > 0) {
            ctx->guard([&] {
                ctx->queue.memset(o.p, 0, o.bytes * n);
                return 0;
            });
        }
    }
    ctx->guard([&] {
        ctx->queue.wait();
        return 0;
    });
    ctx->check();
}

// The work of the three operations, queued in chunks; called with the lock held, on checked
// arguments. Each returns 0 or -2.
int keygen_chunks(opqc_sycl_mlkem* ctx, std::uint8_t* pk, std::uint8_t* sk, const std::uint8_t* coins,
                  std::size_t n) {
    return chunked(ctx, n, KEYGEN_SECRETS, [&](std::size_t off, std::size_t m) {
        with_level(ctx->level, [&](auto p) {
            using P = decltype(p);
            launch_keygen<P>(ctx, pk + off * Sizes<P>::ek, sk + off * Sizes<P>::dk, coins + off * 64, m);
        });
    });
}
int encaps_chunks(opqc_sycl_mlkem* ctx, std::uint8_t* ct, std::uint8_t* ss, const std::uint8_t* pk,
                  const std::uint8_t* coins, std::int32_t* status, std::size_t n) {
    return chunked(ctx, n, ENCAPS_SECRETS, [&](std::size_t off, std::size_t m) {
        with_level(ctx->level, [&](auto p) {
            using P = decltype(p);
            launch_encaps<P>(ctx, ct + off * Sizes<P>::ct, ss + off * 32, pk + off * Sizes<P>::ek, coins + off * 32,
                             status + off, m);
        });
    });
}
int decaps_chunks(opqc_sycl_mlkem* ctx, std::uint8_t* ss, const std::uint8_t* ct, const std::uint8_t* sk,
                  std::int32_t* status, std::size_t n) {
    return chunked(ctx, n, DECAPS_SECRETS, [&](std::size_t off, std::size_t m) {
        with_level(ctx->level, [&](auto p) {
            using P = decltype(p);
            launch_decaps<P>(ctx, ss + off * 32, ct + off * Sizes<P>::ct, sk + off * Sizes<P>::dk, status + off, m);
        });
    });
}

// The randomized calls (Core's with_random_coins): per chunk, coin_bytes x m bytes from
// opqc_randombytes (Core/opqc_platform.h; in FIPS 140-3 mode the module's HMAC_DRBG) into the
// context's page-locked host buffer, copied into the workspace and
// wiped on the host at once; run(off, m, coins) queues the derandomized operation on them, and the
// coins in the workspace are zeroized behind it, whatever happened. Takes the lock (it is held
// already). Returns 0, -2 or OPQC_SYCL_MLKEM_RNG_FAIL.
template <class Run>
int with_random_coins(opqc_sycl_mlkem* ctx, std::size_t coin_bytes, std::size_t n, Run run) {
    return openpqc::gpu::with_random_coins(ctx, n, coin_bytes, ctx->ws.coins, OPQC_SYCL_MLKEM_RNG_FAIL, 0, run,
                                           [&](std::size_t m) {
                                               ctx->queue.memset(ctx->ws.coins, 0, coin_bytes * m);
                                           });
}

// KeyGen's pair-wise consistency test (gpu::keygen_pct) of the n key pairs at pk and sk, in chunks of at most
// max_batch pairs, each with its own random m (32 bytes per pair, drawn as the randomized calls draw their
// coins, with_random_coins: FIPS 203, Section 7.1, item 4, i), so that the derandomized KeyGen needs the RNG
// too, as the CPU library's KeyGen with the test does. After every chunk, the sections of the test are zeroized
// (PCT_SECTIONS), and the number of pairs that passed is read back (the copy waits for the test's kernels): it
// must be the chunk's number of pairs, or the call stops there with OPENPQC_ERR_PCT. A count that cannot be read
// back counts as no pair passed. Called with the lock held. Returns 0, OPENPQC_ERR_PCT, OPQC_SYCL_MLKEM_RNG_FAIL
// or -2.
int pct_call(opqc_sycl_mlkem* ctx, const std::uint8_t* pk, const std::uint8_t* sk, std::size_t n) {
    const LevelSizes s = sizes_of(ctx->level);
    return with_random_coins(ctx, 32, n, [&](std::size_t off, std::size_t count, const std::uint8_t* m) {
        std::uint32_t passed = 0;
        const int rc = chunked(ctx, count, gpu::PCT_SECTIONS, [&](std::size_t o, std::size_t c) {   // one chunk
            ctx->queue.memset(ctx->ws.pct_passes, 0, sizeof(std::uint32_t));
            const std::uint8_t* ek = pk + (off + o) * s.ek;
            const std::uint8_t* dk = sk + (off + o) * s.dk;
            const std::uint8_t* m_chunk = m + o * 32;
            with_level(ctx->level, [&]([[maybe_unused]] auto p) {
                if constexpr (gpu::KEYGEN_PCT)   // no device code of the test in a build without it
                    launch_keygen_pct<decltype(p)>(ctx, ek, dk, m_chunk, c);
            });
            if (openpqc::gpu::copy(ctx, &passed, ctx->ws.pct_passes, sizeof passed, true) != 0) passed = 0;
            ctx->queue.memset(ctx->ws.pct_passes, 0, sizeof(std::uint32_t));
        });
        if (rc != 0) return rc;
        return passed == count ? 0 : OPENPQC_ERR_PCT;   // count <= max_batch: one chunk
    });
}

// KeyGen, derandomized (coins != NULL) or randomized: checks the arguments, queues the work, runs the pair-wise
// consistency test in a build with it (KEYGEN_PCT), and zeroizes the outputs of all n operations if the call
// fails, a pair that fails the test included (the call then returns OPENPQC_ERR_PCT)
int keygen_call(opqc_sycl_mlkem* ctx, std::uint8_t* pk, std::uint8_t* sk, const std::uint8_t* coins, bool random,
                std::size_t n) {
    if (!ctx || !count_fits(ctx, n)) return -1;
    if (n > 0 && (!usable(ctx, pk) || !usable(ctx, sk) || (!random && !usable(ctx, coins)))) return -1;
    const Lock lock(ctx->mutex);
    const LevelSizes s = sizes_of(ctx->level);
    int rc = 0;
    if (random) {
        rc = with_random_coins(ctx, 64, n, [&](std::size_t off, std::size_t m, const std::uint8_t* c) {
            return keygen_chunks(ctx, pk + off * s.ek, sk + off * s.dk, c, m);
        });
    } else {
        rc = keygen_chunks(ctx, pk, sk, coins, n);
    }
    if (gpu::KEYGEN_PCT && rc == 0) rc = pct_call(ctx, pk, sk, n);
    if (rc != 0) fail_closed(ctx, nullptr, n, {{pk, s.ek}, {sk, s.dk}});
    return rc;
}

// Encaps and Decaps (status required): `args_ok` says whether the buffers other than status are
// usable; run() queues the work and returns 0 or the call's error. The status entries are set to
// OPQC_SYCL_MLKEM_FAILED before the first kernel, so that an entry whose last kernel (encrypt,
// which writes it with the operation's outputs) never runs, in a call or on a device that fails
// part way, never reads as a result left there by an earlier call; and again, with the outputs
// zeroized, if the call fails or is refused (openpqc_mlkem_sycl.h).
template <class Run>
int status_call(opqc_sycl_mlkem* ctx, std::int32_t* status, std::size_t n, bool args_ok,
                std::initializer_list<Output> outputs, Run run) {
    if (!ctx || !count_fits(ctx, n)) return -1;
    const bool status_ok = n == 0 || usable(ctx, status, alignof(std::int32_t));
    const Lock lock(ctx->mutex);
    if (!status_ok || !args_ok) {
        if (status_ok) fail_closed(ctx, status, n, {});   // refused: status says so; nothing else is written
        return -1;
    }
    int rc = ctx->check();   // a context that has failed runs nothing: -2
    if (rc == 0) rc = openpqc::gpu::fill_status(ctx, status, std::int32_t{OPQC_SYCL_MLKEM_FAILED}, n);
    if (rc == 0) rc = run();
    if (rc != 0) fail_closed(ctx, status, n, outputs);
    return rc;
}

int encaps_call(opqc_sycl_mlkem* ctx, std::uint8_t* ct, std::uint8_t* ss, const std::uint8_t* pk,
                const std::uint8_t* coins, bool random, std::int32_t* status, std::size_t n) {
    if (!ctx) return -1;
    const LevelSizes s = sizes_of(ctx->level);
    const bool ok =
            n == 0 || (usable(ctx, ct) && usable(ctx, ss) && usable(ctx, pk) && (random || usable(ctx, coins)));
    return status_call(ctx, status, n, ok, {{ct, s.ct}, {ss, 32}}, [&] {
        if (!random) return encaps_chunks(ctx, ct, ss, pk, coins, status, n);
        return with_random_coins(ctx, 32, n, [&](std::size_t off, std::size_t m, const std::uint8_t* c) {
            return encaps_chunks(ctx, ct + off * s.ct, ss + off * 32, pk + off * s.ek, c, status + off, m);
        });
    });
}

#if OPQC_MLKEM_SYCL_SELF_TEST
// The known-answer test of create's self-test (self_test, below), on the launches that the context's calls
// run now: KeyGen of the inputs of
// ML/KEM/sycl/self_test.hpp, Encaps under its key, and, in one call, the Decaps of the ciphertext and
// of a tampered copy, on the context's device; the hashes of ek, dk and c and the keys must be the
// CPU library's answers, and every status 0. Its device memory holds no secret. All of it but the
// inputs is set to a pattern first (0xA5: no answer, and no status 0), so that only what the
// kernels write can pass: device memory is not cleared when it is allocated, and the memory of an
// earlier self-test, with its answers, can come back at the same address (it does under Level
// Zero), where a device that ran no kernel would read them. It is zeroed before it is freed, and freed
// on every way out, an exception included (taking the context's lock can throw std::system_error).
// Returns 0, OPQC_SYCL_MLKEM_SELF_TEST_FAIL, -1 (no device memory) or -2.
int known_answers(opqc_sycl_mlkem* ctx) {
    namespace st = openpqc::mlkem::gpu::self_test;
    const st::Answers* answers = nullptr;
    for (const st::Answers& a : st::answers) {
        if (a.level == ctx->level) answers = &a;
    }
    if (!answers) return OPQC_SYCL_MLKEM_SELF_TEST_FAIL;
    const LevelSizes s = sizes_of(ctx->level);
    // device memory: coins (d || z, then m) | ek | dk twice | c and its tampered copy | K | K' twice | status x 3
    const std::size_t o_ek = 96, o_dk = o_ek + s.ek, o_c = o_dk + 2 * s.dk, o_k = o_c + 2 * s.ct, o_st = o_k + 96,
                      total = o_st + 16;
    // the device memory's host copy: the inputs, then the pattern (may throw: before the device memory exists)
    std::vector<std::uint8_t> h(total, std::uint8_t{0xA5});
    // The device memory, zeroized and freed when the self-test returns or throws. The zeroization is
    // queued behind the work that uses the memory (the queue is in order) and waited for, so that the
    // free, which does not wait (sycl::free), comes after that work. wipe() runs it once: 0, or -2 if
    // it failed (the context has then failed).
    struct Memory {
        opqc_sycl_mlkem* owner;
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
    for (std::size_t i = 0; i < 96; i++) h[i] = st::coin(i);
    auto* status = reinterpret_cast<std::int32_t*>(d + o_st);
    const auto put = [&](std::size_t off, std::size_t bytes) {
        return openpqc::gpu::copy(ctx, d + off, h.data() + off, bytes, true);
    };
    const auto get = [&](std::size_t off, std::size_t bytes) {
        return openpqc::gpu::copy(ctx, h.data() + off, d + off, bytes, true);
    };
    int rc = 0;
    {
        const Lock lock(ctx->mutex);
        rc = put(0, total);   // the inputs, and the pattern everywhere else
        if (rc == 0) rc = keygen_chunks(ctx, d + o_ek, d + o_dk, d, 1);
        if (rc == 0) rc = encaps_chunks(ctx, d + o_c, d + o_k, d + o_ek, d + 64, status, 1);
        if (rc == 0) rc = get(o_dk, s.dk);
        if (rc == 0) rc = get(o_c, s.ct);
        if (rc == 0) {
            std::memcpy(&h[o_dk + s.dk], &h[o_dk], s.dk);                              // the same dk for both
            std::memcpy(&h[o_c + s.ct], &h[o_c], s.ct);
            h[o_c + s.ct + st::TAMPERED_BYTE] ^= 1;                                     // the tampered c
            rc = put(o_dk + s.dk, s.dk);
        }
        if (rc == 0) rc = put(o_c + s.ct, s.ct);
        if (rc == 0) rc = decaps_chunks(ctx, d + o_k + 32, d + o_c, d + o_dk, status + 1, 2);
        if (rc == 0) rc = get(o_ek, s.ek);
        if (rc == 0) rc = get(o_k, 96);
        if (rc == 0) rc = get(o_st, 12);
        const int wiped = memory.wipe();
        if (rc == 0) rc = wiped;
    }
    if (rc != 0) return rc;
    std::uint8_t hash[32];
    bool ok = true;
    opqc_sha3_256(hash, &h[o_ek], s.ek);
    ok = ok && std::memcmp(hash, answers->ek.data(), 32) == 0;
    opqc_sha3_256(hash, &h[o_dk], s.dk);
    ok = ok && std::memcmp(hash, answers->dk.data(), 32) == 0;
    opqc_sha3_256(hash, &h[o_c], s.ct);
    ok = ok && std::memcmp(hash, answers->c.data(), 32) == 0;
    ok = ok && std::memcmp(&h[o_k], answers->K.data(), 32) == 0;          // Encaps
    ok = ok && std::memcmp(&h[o_k + 32], answers->K.data(), 32) == 0;     // Decaps of c
    ok = ok && std::memcmp(&h[o_k + 64], answers->K_bar.data(), 32) == 0; // Decaps of the tampered c
    std::int32_t st_values[3];
    std::memcpy(st_values, &h[o_st], sizeof st_values);
    ok = ok && st_values[0] == 0 && st_values[1] == 0 && st_values[2] == 0;
    return ok ? 0 : OPQC_SYCL_MLKEM_SELF_TEST_FAIL;
}

// The self-test of create (CREATE_SELF_TEST; openpqc_mlkem_sycl.h, Self-test): the known-answer test on every
// kernel that a call of the context can launch. On the library's launches; and, in a build with the launch
// variants (OPENPQC_PERF_EXPERIMENTS), once more on the sum of the variants that the device takes, whose kernels
// are those of each variant alone: a variant chosen later (opqc_sycl_mlkem_set_experiment) then launches nothing
// that has not passed. The context keeps the variant it had. Returns what known_answers does.
int self_test(opqc_sycl_mlkem* ctx) {
    return on_each_launch_set(ctx, known_answers);
}
#endif // OPQC_MLKEM_SYCL_SELF_TEST

// The device of create (openpqc_mlkem_sycl.h): index `device`, or for -1 the index that
// OPENPQC_SYCL_DEVICE names, or SYCL's default device when it is unset or empty. The variable must
// be a decimal index, nothing else: atoi would read "gpu" or a typo as 0 and "1abc" as 1, and a
// service would run on a device nobody chose.
bool resolve_device(int device, sycl::device& out) {
    if (device < -1) return false;
    if (device == -1) {
        const char* env = std::getenv("OPENPQC_SYCL_DEVICE");
        if (!env || *env == '\0') {
            out = sycl::device(sycl::default_selector_v);
            return true;
        }
        long long index = 0;
        for (const char* c = env; *c != '\0'; c++) {
            if (*c < '0' || *c > '9') return false;
            index = index * 10 + (*c - '0');
            if (index > INT_MAX) return false;
        }
        device = static_cast<int>(index);
    }
    return openpqc::gpu::select_device(device, out);
}

// create, on the device with index `device` (opqc_sycl_mlkem_create) or on the device `given`, in the SYCL
// context `app` if it is not nullptr (the GPU API, Core/sycl/opqc_sycl_backends.hpp), with the self-test in a
// build with it (CREATE_SELF_TEST)
// The workspace's extra bytes, after the 256-byte aligned sections: the zero word of the Decaps mask, then the
// pair-wise consistency test's count of passes
constexpr std::size_t EXTRA_BYTES = openpqc::gpu::WORKSPACE_ALIGN;

// The arguments that create takes: a level of FIPS 203 and 1 to OPQC_SYCL_MLKEM_MAX_BATCH operations per launch
bool accepted(int level, std::size_t max_batch) {
    return (level == 512 || level == 768 || level == 1024) && max_batch != 0 && max_batch <= OPQC_SYCL_MLKEM_MAX_BATCH;
}

// The bytes of the workspace that create allocates (allocate, below), 0 for arguments it refuses
std::size_t workspace_size(int level, std::size_t max_batch) {
    if (!accepted(level, max_batch)) return 0;
    std::array<std::size_t, gpu::SECTIONS> per_op{};
    with_level(level, [&](auto p) { per_op = gpu::section_bytes<decltype(p)>(); });
    return openpqc::gpu::workspace_bytes(per_op, max_batch, EXTRA_BYTES);
}

int create_context(opqc_sycl_mlkem** out, int level, std::size_t max_batch, int device, const sycl::device* given,
           const sycl::context* app) {
    if (!out) return -1;
    *out = nullptr;
    if (!accepted(level, max_batch)) return -1;
    return guarded([&] {
        sycl::device dev;
        if (given) dev = *given;
        else if (!resolve_device(device, dev)) return -1;
        // destroyed on every way out but the last (an exception included: no leak of device memory)
        std::unique_ptr<opqc_sycl_mlkem, void (*)(opqc_sycl_mlkem*)> ctx(
                new opqc_sycl_mlkem(dev, level, max_batch, app), [](opqc_sycl_mlkem* c) { openpqc::gpu::destroy(c); });
        std::array<std::size_t, gpu::SECTIONS> per_op{};
        with_level(level, [&](auto p) { per_op = gpu::section_bytes<decltype(p)>(); });
        // 256-byte aligned sections, then the zero word of the Decaps mask and the test's count
        std::uint8_t* extra = ctx->allocate(per_op, EXTRA_BYTES);
        if (!extra) return -1;
        const auto at = [&](Section s) { return ctx->section(s); };
        ctx->ws = Workspace{at(gpu::SEEDS),
                            reinterpret_cast<std::uint16_t*>(at(gpu::MATRIX)),
                            at(gpu::PRF),
                            at(gpu::MSG),
                            at(gpu::KBAR),
                            at(gpu::HEK),
                            reinterpret_cast<std::int32_t*>(at(gpu::DK_CHECK)),
                            at(gpu::COINS),
                            at(gpu::PCT_CT),
                            at(gpu::PCT_K),
                            reinterpret_cast<std::int32_t*>(at(gpu::PCT_STATUS)),
                            reinterpret_cast<std::uint32_t*>(extra),
                            reinterpret_cast<std::uint32_t*>(extra) + 1};
        adopt_variants(ctx.get(), dev);   // before the self-test
#if OPQC_MLKEM_SYCL_SELF_TEST
        const int rc = self_test(ctx.get());
        if (rc != 0) return rc;
#endif
        *out = ctx.release();
        return 0;
    });
}

} // namespace

extern "C" int opqc_sycl_mlkem_create(opqc_sycl_mlkem** out, int level, std::size_t max_batch, int device) {
    return create_context(out, level, max_batch, device, nullptr, nullptr);
}

int openpqc::gpu::mlkem_create(opqc_sycl_mlkem** out, int level, std::size_t max_batch, const sycl::device& dev,
                               const sycl::context* app) {
    return create_context(out, level, max_batch, -1, &dev, app);
}

std::size_t openpqc::gpu::mlkem_workspace_bytes(int level, std::size_t max_batch) {
    return workspace_size(level, max_batch);
}

openpqc::gpu::Handle openpqc::gpu::handle(opqc_sycl_mlkem* ctx) {
    return {&ctx->queue, &ctx->mutex, &ctx->device_name, ctx->max_batch, ctx->mem_bytes};
}

// Waits, zeroizes the whole workspace and frees it, each step on its own, as far as the device
// still accepts work; a device error found here does not end the process
// (Core/sycl/opqc_sycl_context.hpp names what it cannot catch: an error that the SYCL runtime gives
// to the handler of the SYCL context instead of the queue's, and a failure inside the runtime itself,
// such as DPC++ on CUDA aborting in an event's destructor after a sticky fault)
extern "C" void opqc_sycl_mlkem_destroy(opqc_sycl_mlkem* ctx) { openpqc::gpu::destroy(ctx); }

extern "C" const char* opqc_sycl_mlkem_device_name(const opqc_sycl_mlkem* ctx) {
    return ctx ? ctx->device_name.c_str() : "";
}

// Waits for all the work queued on the context: 0, or -2 if the context has failed, before or
// during the wait (the first time, the whole workspace is zeroized); -1 for NULL
extern "C" int opqc_sycl_mlkem_sync(opqc_sycl_mlkem* ctx) { return openpqc::gpu::sync(ctx); }

extern "C" int opqc_sycl_mlkem_keypair_derand(opqc_sycl_mlkem* ctx, std::uint8_t* pk, std::uint8_t* sk,
                                              const std::uint8_t* coins, std::size_t n) {
    return keygen_call(ctx, pk, sk, coins, false, n);
}

extern "C" int opqc_sycl_mlkem_keypair(opqc_sycl_mlkem* ctx, std::uint8_t* pk, std::uint8_t* sk, std::size_t n) {
    return keygen_call(ctx, pk, sk, nullptr, true, n);
}

extern "C" int opqc_sycl_mlkem_enc_derand(opqc_sycl_mlkem* ctx, std::uint8_t* ct, std::uint8_t* ss,
                                          const std::uint8_t* pk, const std::uint8_t* coins, std::int32_t* status,
                                          std::size_t n) {
    return encaps_call(ctx, ct, ss, pk, coins, false, status, n);
}

extern "C" int opqc_sycl_mlkem_enc(opqc_sycl_mlkem* ctx, std::uint8_t* ct, std::uint8_t* ss, const std::uint8_t* pk,
                                   std::int32_t* status, std::size_t n) {
    return encaps_call(ctx, ct, ss, pk, nullptr, true, status, n);
}

extern "C" int opqc_sycl_mlkem_dec(opqc_sycl_mlkem* ctx, std::uint8_t* ss, const std::uint8_t* ct,
                                   const std::uint8_t* sk, std::int32_t* status, std::size_t n) {
    if (!ctx) return -1;
    const bool ok = n == 0 || (usable(ctx, ss) && usable(ctx, ct) && usable(ctx, sk));
    return status_call(ctx, status, n, ok, {{ss, 32}}, [&] { return decaps_chunks(ctx, ss, ct, sk, status, n); });
}

#if defined(OPENPQC_MLKEM_SYCL_EXPERIMENTS)
// The launch variant of the context's later calls (openpqc_mlkem_sycl.h)
extern "C" int opqc_sycl_mlkem_set_experiment(opqc_sycl_mlkem* ctx, unsigned variant) {
    if (!ctx || variant > (gpu::experiment::PRF_ONCE | gpu::experiment::SIDE_BY_SIDE)) return -1;
    const Lock lock(ctx->mutex);
    set_variant(ctx, variant);
    return 0;
}

// Testing interfaces (openpqc_mlkem_sycl.h): the launch variant that the contexts created from now on start
// with, and whether they take every variant on any device
extern "C" int opqc_sycl_mlkem_testing_set_initial_experiment(unsigned variant) {
    if (variant > (gpu::experiment::PRF_ONCE | gpu::experiment::SIDE_BY_SIDE)) return -1;
    gpu::experiment::initial_experiment.store(variant);
    return 0;
}
extern "C" void opqc_sycl_mlkem_testing_set_any_device(int any) { gpu::experiment::any_device.store(any != 0); }
#endif

// Memory (Core/sycl/opqc_sycl_context.hpp). Every buffer handed out is remembered with its size,
// so that free can overwrite it: a buffer that held dk, K or coins would otherwise come back with
// them from the next allocation of the same size (device memory is not cleared when it is
// allocated, and freed memory is pooled).
namespace {

void* remember(opqc_sycl_mlkem* ctx, void* p, std::size_t bytes, bool host) {
    if (!p) return nullptr;
    const Lock lock(ctx->mutex);
    try {
        ctx->allocations.emplace(p, opqc_sycl_mlkem::Allocation{bytes, host});
    } catch (...) {
        openpqc::gpu::device_free(ctx->queue, p);
        return nullptr;
    }
    return p;
}

} // namespace

extern "C" void* opqc_sycl_mlkem_malloc(opqc_sycl_mlkem* ctx, std::size_t bytes) {
    return ctx ? remember(ctx, openpqc::gpu::device_malloc(ctx->queue, bytes), bytes, false) : nullptr;
}

extern "C" void* opqc_sycl_mlkem_malloc_host(opqc_sycl_mlkem* ctx, std::size_t bytes) {
    return ctx ? remember(ctx, openpqc::gpu::host_malloc(ctx->queue, bytes), bytes, true) : nullptr;
}

// Waits for the work queued on the context (it may still use p: sycl::free does not wait), then
// overwrites p with zeros (device memory by a memset on the queue, page-locked host memory on the
// host, as far as the device and the runtime allow), then frees it
extern "C" void opqc_sycl_mlkem_free(opqc_sycl_mlkem* ctx, void* p) {
    if (!ctx || !p) return;
    const Lock lock(ctx->mutex);
    const auto it = ctx->allocations.find(p);
    if (it != ctx->allocations.end()) {
        const opqc_sycl_mlkem::Allocation a = it->second;
        ctx->allocations.erase(it);
        ctx->guard([&] {
            ctx->queue.wait();
            return 0;
        });
        if (a.host) {
            opqc_zeroize(p, a.bytes);
        } else if (a.bytes > 0) {
            ctx->guard([&] {
                ctx->queue.memset(p, 0, a.bytes).wait();
                return 0;
            });
        }
        ctx->check();
    }
    openpqc::gpu::device_free(ctx->queue, p);
}

// The copies: -1 for NULL (a context, or dst or src with bytes > 0; nothing queued), -2 once the
// context has failed (the copy is still made as far as the device allows)
extern "C" int opqc_sycl_mlkem_memcpy(opqc_sycl_mlkem* ctx, void* dst, const void* src, std::size_t bytes) {
    return openpqc::gpu::copy(ctx, dst, src, bytes, true);
}

extern "C" int opqc_sycl_mlkem_memcpy_async(opqc_sycl_mlkem* ctx, void* dst, const void* src, std::size_t bytes) {
    return openpqc::gpu::copy(ctx, dst, src, bytes, false);
}
