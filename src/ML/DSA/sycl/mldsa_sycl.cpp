// Copyright (c) The OpenPQC project authors
// SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
//
// mldsa_sycl.cpp  --  batched ML-DSA (FIPS 204) on GPUs with SYCL 2020: the translation unit and its host side
//
// Runs many independent ML-DSA operations at once on a SYCL device, compiled with Intel DPC++ or AdaptiveCpp
// (tested on NVIDIA and Intel GPUs and on CPUs; AMD GPUs untested). The results are byte-identical to the
// CPU library, whose C11 math core (Core/opqc_keccak.h, Core/opqc_sha3.h, ML/DSA/math) the kernels run. The
// device code is in the parts included below, named after the scheme layer's files: start with
// mldsa_internal.hpp, Algorithms 6 to 8 as sequences of stages. This file holds the context, the checks of
// the arguments, the calls in chunks, what a failure leaves, and the C API.
//
// Secrets: zeroized in the workspace after every call and in local memory before every arithmetic stage
//          ends; what is public follows the CPU code, and the kernels branch on nothing else from secrets.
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
#if OPQC_MLDSA_SYCL_SELF_TEST
#include "ML/DSA/sycl/self_test.hpp"
#endif

// The device code, in reading order: each part includes the ones it builds on. In a build with
// OPENPQC_PERF_EXPERIMENTS, sampling.hpp includes in_step.hpp and mldsa_internal.hpp includes experiments.hpp.
#include "ML/DSA/sycl/workspace.hpp"
#include "ML/DSA/sycl/polynomials.hpp"
#include "ML/DSA/sycl/crypto_functions.hpp"
#include "ML/DSA/sycl/sampling.hpp"
#include "ML/DSA/sycl/keygen.hpp"
#include "ML/DSA/sycl/sign.hpp"
#include "ML/DSA/sycl/verify.hpp"
#include "ML/DSA/sycl/mldsa_internal.hpp"
#include "ML/DSA/sycl/pct.hpp"

namespace openpqc::mldsa::gpu {
// Whether create runs the known-answer self-test (self_test; OPQC_MLDSA_SYCL_SELF_TEST, above), for the tests: the
// code itself uses the preprocessor's answer
[[maybe_unused]] constexpr bool CREATE_SELF_TEST = OPQC_MLDSA_SYCL_SELF_TEST != 0;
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
    unsigned takes = 0;        // the variants that the context's device takes (experiment::taken_on)
#endif

    opqc_sycl_mldsa(const sycl::device& dev, int lvl, std::size_t batch, const sycl::context* app)
        : openpqc::gpu::Context<gpu::SECTIONS>(dev, batch, app), level(lvl) {}
};

namespace {

using openpqc::gpu::guarded;
using openpqc::gpu::Lock;

// The launches of a call: the one place that says which kernels a call of the context launches. The operations
// of mldsa_internal.hpp take a Variant: the library's kernels ({}), or, in a build with OPENPQC_PERF_EXPERIMENTS
// and on a context that has been given one, a launch variant of experiments.hpp. Every call passes
// variant_of(ctx); create takes the variants of its device (adopt_variants).
#if defined(OPENPQC_MLDSA_SYCL_EXPERIMENTS)
// The variant of the context's calls
inline gpu::Variant variant_of(const opqc_sycl_mldsa* ctx) { return ctx->experiment; }

// The variant that the context's calls run from now on: what `kinds` has of the variants that the context's
// device takes (experiment::taken_on: a GPU takes them, no other device)
void set_variant(opqc_sycl_mldsa* ctx, unsigned kinds) { ctx->experiment.kinds = kinds & ctx->takes; }

// The variants that the new context's device takes, the work-items that fill the device (1024 per compute unit:
// experiment::shares), and the variant that the context's calls start with
void adopt_variants(opqc_sycl_mldsa* ctx, const sycl::device& dev) {
    ctx->takes = gpu::experiment::taken_on(dev.is_gpu() || gpu::experiment::any_device.load());
    ctx->experiment.device_items = std::size_t{1024} * dev.get_info<sycl::info::device::max_compute_units>();
    set_variant(ctx, gpu::experiment::initial_experiment.load());
}
#else
// The variant of the context's calls: the library's kernels in a build without the variants
inline gpu::Variant variant_of(const opqc_sycl_mldsa*) { return {}; }
inline void adopt_variants(opqc_sycl_mldsa*, const sycl::device&) {}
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
// the C API below: KeyGen from the seed xi of ML/DSA/sycl/self_test.hpp (with the pair-wise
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
            if ((run.kinds & ~ctx->takes) == 0) runs.push_back(run);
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
        adopt_variants(ctx.get(), dev);   // before the self-test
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
