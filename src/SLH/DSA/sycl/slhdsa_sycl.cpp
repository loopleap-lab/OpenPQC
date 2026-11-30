// Copyright (c) The OpenPQC project authors
// SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
//
// slhdsa_sycl.cpp  --  batched SLH-DSA (FIPS 205) on GPUs with SYCL 2020: the translation unit and its host side
//
// Runs many independent SLH-DSA operations at once on a SYCL device (NVIDIA and Intel GPUs, CPUs), compiled
// with Intel DPC++ or AdaptiveCpp, for all twelve parameter sets of Table 2, with results byte-identical to
// the CPU library. The device code is in the parts included below, named after the scheme layer's files: start
// with slhdsa_internal.hpp, Algorithms 18 to 20 as sequences of stages. This file holds the context, the checks
// of the arguments, the calls in chunks, what a failure leaves, and the C API.
//
// Secrets: SK.seed, SK.prf, addrnd, the PRF outputs, the chain values below the signed digits and the FORS
//          leaves and nodes that the signature does not reveal. They only enter hash functions: control flow
//          and memory indices depend on public values (the digest, R, the roots, the WOTS+ digits).
// Design:  ../README.md, "GPU backend (`sycl/`)".

// Compiled as part of the library: the header-only C++ layers it uses get the library's names (Core/abi.hpp).
#define OPENPQC_LIBRARY_TRANSLATION_UNIT 1

// Whether create runs the known-answer self-test (self_test): in FIPS 140-3 mode, as the other two backends and
// the CPU library do it (a module tests every algorithm it offers before it uses it, IG 10.3.A, and the compilers
// of device code have been seen to miscompile code like this), and where the developer definition
// OPENPQC_SLHDSA_SYCL_CREATE_SELF_TEST is given (the white-box test test_slhdsa_sycl_faults; no target of the
// libraries defines it). Without it, the self-test and its answers are not compiled at all, so that no library of
// an ordinary build holds them (test gpu_self_test).
#if defined(OPENPQC_FIPS140_3) || defined(OPENPQC_SLHDSA_SYCL_CREATE_SELF_TEST)
#define OPQC_SLHDSA_SYCL_SELF_TEST 1
#else
#define OPQC_SLHDSA_SYCL_SELF_TEST 0
#endif

#include "SLH/DSA/sycl/openpqc_slhdsa_sycl.h"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <array>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "Core/opqc_platform.h"
#include "Core/opqc_sha3.h"
#include "Core/prehash.hpp"
#include "Core/sycl/opqc_sycl_backends.hpp"
#include "Core/sycl/opqc_sycl_context.hpp"
#include "Core/sycl/opqc_sycl_messages.hpp"
#include "Core/sycl/opqc_sycl_runtime.hpp"
#include "Core/sycl/opqc_sycl_sha2.hpp"
#include "Core/sycl/opqc_sycl_sponge.hpp"
#include "Core/sycl/opqc_sycl_team.hpp"
#include "SLH/DSA/math/slhdsa_address.h"
#include "SLH/DSA/math/slhdsa_encode.h"
#include "SLH/DSA/openpqc_slhdsa.h"
#include "SLH/DSA/scheme/parameter_sets.hpp"

// The device code, in reading order: each part includes the ones it builds on
#include "SLH/DSA/sycl/workspace.hpp"
#include "SLH/DSA/sycl/address.hpp"
#include "SLH/DSA/sycl/crypto_functions.hpp"
#include "SLH/DSA/sycl/wots.hpp"
#include "SLH/DSA/sycl/xmss.hpp"
#include "SLH/DSA/sycl/hypertree.hpp"
#include "SLH/DSA/sycl/fors.hpp"
#include "SLH/DSA/sycl/slhdsa_internal.hpp"
#include "SLH/DSA/sycl/pct.hpp"
#if defined(OPENPQC_SLHDSA_SYCL_EXPERIMENTS)
#include "SLH/DSA/sycl/experiments.hpp"
#endif
#if OPQC_SLHDSA_SYCL_SELF_TEST
#include "SLH/DSA/sycl/self_test.hpp"
#endif

namespace openpqc::slhdsa::gpu {
namespace {
// Whether create runs the known-answer self-test (self_test; OPQC_SLHDSA_SYCL_SELF_TEST, above), for the tests: the
// code itself uses the preprocessor's answer
[[maybe_unused]] constexpr bool CREATE_SELF_TEST = OPQC_SLHDSA_SYCL_SELF_TEST != 0;
} // namespace
} // namespace openpqc::slhdsa::gpu

// ====================================================================== C API

using namespace openpqc::slhdsa;
using openpqc::slhdsa::gpu::Section;
using openpqc::slhdsa::gpu::Workspace;

// The queue, the workspace and the lock (Core/sycl/opqc_sycl_context.hpp): calls from several threads take
// turns, so that one call's context string and intermediate values in the workspace are not overwritten
// by another's before its kernels have run
struct opqc_sycl_slhdsa : openpqc::gpu::Context<gpu::SECTIONS> {
    int param_set;
    Workspace ws{};
    std::size_t local_mem_bytes = 0;   // info::device::local_mem_size
#if defined(OPENPQC_SLHDSA_SYCL_EXPERIMENTS)
    unsigned experiment = 0;        // Verify's variant (opqc_sycl_slhdsa_set_experiment); 0: the library's launches
    unsigned verify_team = 0;       // VERIFY_TEAM: the work-items per signature; 0: from the launch's size
    unsigned verify_group = 0;      // the largest work-group of verify_ht_team: the device's, at most VERIFY_GROUP
    unsigned device_group = 0;      // (what the device allows, at most VERIFY_GROUP)
    std::size_t verify_items = 0;   // the work-items that fill the device (experiment::team_for)
#endif

    opqc_sycl_slhdsa(const sycl::device& dev, int set, std::size_t batch, const sycl::context* app)
        : openpqc::gpu::Context<gpu::SECTIONS>(dev, batch, app), param_set(set) {}
};

namespace {

using openpqc::gpu::guarded;
using openpqc::gpu::Lock;

// Verify's variants on a new context (experiments.hpp, in a build with OPENPQC_PERF_EXPERIMENTS): the variant
// that its calls start with, and what the teams of VERIFY_TEAM may take of the device, which is taken as full
// with 1024 work-items per compute unit (an NVIDIA GPU's streaming multiprocessors: 32 warps on each). Where a
// verification call then takes the variant is verify_on_variant, below. Nothing in an ordinary build.
#if defined(OPENPQC_SLHDSA_SYCL_EXPERIMENTS)
void adopt_variants(opqc_sycl_slhdsa* ctx, const sycl::device& dev) {
    ctx->experiment = gpu::experiment::initial_experiment.load();
    ctx->verify_items = std::size_t{1024} * dev.get_info<sycl::info::device::max_compute_units>();
    const std::size_t group = std::min<std::size_t>(dev.get_info<sycl::info::device::max_work_group_size>(),
                                                    dev.get_info<sycl::info::device::max_work_item_sizes<1>>()[0]);
    ctx->device_group = static_cast<unsigned>(std::clamp<std::size_t>(group, 1, gpu::experiment::VERIFY_GROUP));
    ctx->verify_group = ctx->device_group;
}
#else
inline void adopt_variants(opqc_sycl_slhdsa*, const sycl::device&) {}
#endif

// f(P{}) for the parameter set with the C API id `id` if this build contains it; false otherwise
template <class F>
bool with_set(int id, F f) {
    switch (id) {
#define OPENPQC_SLHDSA_SYCL_CASE(ID, T)                    \
    case ID:                                               \
        if constexpr (gpu::built(ID)) {                    \
            f(params::T{});                                \
            return true;                                   \
        }                                                  \
        break;
        OPENPQC_SLHDSA_SYCL_CASE(OPENPQC_SLHDSA_SHA2_128S, SLH_DSA_SHA2_128s)
        OPENPQC_SLHDSA_SYCL_CASE(OPENPQC_SLHDSA_SHAKE_128S, SLH_DSA_SHAKE_128s)
        OPENPQC_SLHDSA_SYCL_CASE(OPENPQC_SLHDSA_SHA2_128F, SLH_DSA_SHA2_128f)
        OPENPQC_SLHDSA_SYCL_CASE(OPENPQC_SLHDSA_SHAKE_128F, SLH_DSA_SHAKE_128f)
        OPENPQC_SLHDSA_SYCL_CASE(OPENPQC_SLHDSA_SHA2_192S, SLH_DSA_SHA2_192s)
        OPENPQC_SLHDSA_SYCL_CASE(OPENPQC_SLHDSA_SHAKE_192S, SLH_DSA_SHAKE_192s)
        OPENPQC_SLHDSA_SYCL_CASE(OPENPQC_SLHDSA_SHA2_192F, SLH_DSA_SHA2_192f)
        OPENPQC_SLHDSA_SYCL_CASE(OPENPQC_SLHDSA_SHAKE_192F, SLH_DSA_SHAKE_192f)
        OPENPQC_SLHDSA_SYCL_CASE(OPENPQC_SLHDSA_SHA2_256S, SLH_DSA_SHA2_256s)
        OPENPQC_SLHDSA_SYCL_CASE(OPENPQC_SLHDSA_SHAKE_256S, SLH_DSA_SHAKE_256s)
        OPENPQC_SLHDSA_SYCL_CASE(OPENPQC_SLHDSA_SHA2_256F, SLH_DSA_SHA2_256f)
        OPENPQC_SLHDSA_SYCL_CASE(OPENPQC_SLHDSA_SHAKE_256F, SLH_DSA_SHAKE_256f)
#undef OPENPQC_SLHDSA_SYCL_CASE
        default: break;
    }
    return false;
}

// Queues the zeroization of the sections that an operation of the given kind used, for `ops` operations
template <class P>
void wipe(opqc_sycl_slhdsa* ctx, gpu::Kind kind, std::size_t ops) {
    const auto used = gpu::used_bytes<P>(kind);
    for (unsigned s = 0; s < gpu::SECTIONS; s++) {
        if (used[s] > 0) ctx->queue.memset(ctx->section(s), 0, used[s] * ops);
    }
}

// Runs f(P{}, offset, count) over chunks of at most max_batch operations, zeroizing what the chunk used after
// each, and, if a chunk fails part way (an exception of the SYCL runtime), what the kind of operation uses for
// a whole launch, as far as the device still accepts work (FIPS 205, Section 3.1)
template <class F>
int chunked(opqc_sycl_slhdsa* ctx, gpu::Kind kind, std::size_t n, F f) {
    int rc = 0;
    with_set(ctx->param_set, [&](auto p) {
        using P = decltype(p);
        rc = openpqc::gpu::chunked(
                ctx, n, 1,
                [&](std::size_t off, std::size_t m) {
                    f(p, off, m);
                    return m;
                },
                [&](std::size_t ops, std::size_t, unsigned) { wipe<P>(ctx, kind, ops); });
    });
    return rc;
}

// The kernels rely on the caller's buffers being aligned (openpqc::gpu::buffer)
template <class... T>
bool aligned(const T*... p) {
    return openpqc::gpu::aligned(openpqc::gpu::BUFFER_ALIGN, p...);
}

// Whether the device can use p, a buffer of a call: USM memory of the context's SYCL context (device, host or
// shared memory: sycl::get_pointer_type). Anything else -- pageable host memory, memory of another SYCL context --
// would make the device fault, or, as on an Intel GPU under DPC++'s Level Zero backend, be read as zeros, and the
// call would report results computed from them. The runtime's answer is all there is to go on, and some pointers
// pass that should not: AdaptiveCpp's OpenMP host device takes every pointer for memory of its own, another GPU's
// device memory included (a kernel, or verify_any's fill of status after a failure, then ended the process with
// SIGSEGV); DPC++'s Level Zero backend and the OpenMP host device still report freed memory as the context's
// (AdaptiveCpp's Level Zero backend refused freed buffers); and DPC++ reports device memory that the other
// platform of the same Intel GPU allocated (Level Zero for an OpenCL context, OpenCL for a Level Zero one) as
// device memory of this context's device (sycl::get_pointer_device says so too), and AdaptiveCpp did the same
// with OpenCL memory and a Level Zero context, although the kernels cannot use it.
bool usm(const opqc_sycl_slhdsa* ctx, const void* p) noexcept {
    if (!p) return false;
    try {
        return sycl::get_pointer_type(p, ctx->queue.get_context()) != sycl::usm::alloc::unknown;
    } catch (...) {
        return false;
    }
}

// The last of a call's argument checks, made with the lock held once NULL pointers and alignment have been
// checked: 0 if every buffer given is USM memory of the context (usm; nullptr stands for an optional buffer that
// was not given, addrnd), -1 if one is not (nothing has been queued), -2 if the context has failed. The failed
// state comes first, so that a failed context's calls return -2 whatever memory their buffers are in (a NULL or
// unaligned buffer or a bad message argument, checked before, still gives -1; openpqc_slhdsa_sycl.h, Device
// failures).
int usable(opqc_sycl_slhdsa* ctx, std::initializer_list<const void*> buffers) {
    if (ctx->check() != 0) return -2;
    for (const void* p : buffers) {
        if (p && !usm(ctx, p)) return -1;
    }
    return 0;
}

// KeyGen (Algorithm 18) of n key pairs from their seeds SK.seed || SK.prf || PK.seed (the self-test's, and
// keygen_checked's)
int keygen_chunks(opqc_sycl_slhdsa* ctx, std::uint8_t* pk, std::uint8_t* sk, const std::uint8_t* seeds,
                  std::size_t n) {
    return chunked(ctx, gpu::Kind::keygen, n, [&](auto p, std::size_t off, std::size_t m) {
        using P = decltype(p);
        using S = Sizes<P>;
        gpu::keygen<P>(ctx->queue, ctx->ws, pk + off * S::pk, sk + off * S::sk, seeds + off * S::seed, m);
    });
}

// The sizes of the context's parameter set: n, |pk|, |sk|, |SIG|
struct SetSizes {
    std::size_t n = 0, pk = 0, sk = 0, sig = 0;
};
SetSizes sizes_of(const opqc_sycl_slhdsa* ctx) {
    SetSizes s;
    if (ctx) {
        with_set(ctx->param_set, [&](auto p) {
            using S = Sizes<decltype(p)>;
            s = {S::n, S::pk, S::sk, S::sig};
        });
    }
    return s;
}

// Overwrites the n key pairs at pk and sk with zeros and waits, as far as the device still accepts work
void zero_keys(opqc_sycl_slhdsa* ctx, std::uint8_t* pk, std::uint8_t* sk, std::size_t n) {
    const SetSizes s = sizes_of(ctx);
    ctx->guard([&] {
        ctx->queue.memset(pk, 0, s.pk * n);
        ctx->queue.memset(sk, 0, s.sk * n);
        ctx->queue.wait();
        return 0;
    });
    ctx->check();
}

// KeyGen of n key pairs from their seeds, the arguments checked (keypair_derand; keypair, whose seeds are its
// coins in the workspace), then, in a build with it (KEYGEN_PCT), the pair-wise consistency test of every pair,
// in chunks, each followed by the zeroization of what it used and by the copy of its count of passes (which
// waits for it); a count that cannot be read back counts as no pass. Unless every chunk's count is its number of
// pairs, the whole call fails: all n pairs are zeroized, and it returns OPENPQC_ERR_PCT. Returns 0, -2 or
// OPENPQC_ERR_PCT.
int keygen_checked(opqc_sycl_slhdsa* ctx, std::uint8_t* pk, std::uint8_t* sk, const std::uint8_t* seeds,
                   std::size_t n) {
    const Lock lock(ctx->mutex);
    int rc = keygen_chunks(ctx, pk, sk, seeds, n);
    if (gpu::KEYGEN_PCT) {
        bool all_passed = true;
        if (rc == 0) {
            const SetSizes s = sizes_of(ctx);
            rc = chunked(ctx, gpu::Kind::keygen_pct, n, [&]([[maybe_unused]] auto p, std::size_t off, std::size_t m) {
                auto* passes = reinterpret_cast<std::uint32_t*>(ctx->ws.pct_status + ctx->max_batch);
                ctx->queue.memset(passes, 0, sizeof(std::uint32_t));
                const std::uint8_t* pk_chunk = pk + off * s.pk;
                const std::uint8_t* sk_chunk = sk + off * s.sk;
                if constexpr (gpu::KEYGEN_PCT)   // no device code of the test in a build without it
                    gpu::keygen_pct<decltype(p)>(ctx->queue, ctx->ws, ctx->max_batch, pk_chunk, sk_chunk, m);
                std::uint32_t passed = 0;
                if (openpqc::gpu::copy(ctx, &passed, passes, sizeof passed, true) != 0) passed = 0;
                if (passed != m) all_passed = false;
                ctx->queue.memset(passes, 0, sizeof(std::uint32_t));
            });
        }
        if (rc == 0 && !all_passed) rc = OPENPQC_ERR_PCT;
        if (rc == OPENPQC_ERR_PCT) zero_keys(ctx, pk, sk, n);
    }
    return rc;
}

// The workspace that create allocates for param_set and max_batch (Core's workspace_bytes, the layout of
// allocate: the sections, then HEAD_BYTES of context string and OID, then sync's word), and the arguments create
// takes: a parameter set of this build, and 1 to as many operations per launch as keep the largest launch below
// 2^31 work-items (SYCL ids are assumed to fit an int). 0 for any other argument, and for more than size_t holds.
std::size_t workspace_size(int param_set, std::size_t max_batch) {
    std::size_t total = 0;
    with_set(param_set, [&](auto p) {
        using P = decltype(p);
        if (max_batch == 0 || max_batch > static_cast<std::size_t>(INT_MAX) / gpu::items_per_op<P>()) return;
        total = openpqc::gpu::workspace_bytes(gpu::section_bytes<P>(), max_batch, gpu::HEAD_BYTES);
    });
    return total;
}

} // namespace

extern "C" std::size_t opqc_sycl_slhdsa_workspace_bytes(int param_set, std::size_t max_batch) {
    return workspace_size(param_set, max_batch);
}

namespace {

#if OPQC_SLHDSA_SYCL_SELF_TEST
int self_test(opqc_sycl_slhdsa* ctx);   // below
#endif

// create, on the device with index `device` (opqc_sycl_slhdsa_create) or on the device `given`, in the SYCL
// context `app` if it is not nullptr (the GPU API, Core/sycl/opqc_sycl_backends.hpp), with the self-test in a
// build with it (CREATE_SELF_TEST): the context is destroyed on every way out but the last (an exception
// included)
int create_context(opqc_sycl_slhdsa** out, int param_set, std::size_t max_batch, int device, const sycl::device* given,
           const sycl::context* app) {
    if (!out) return -1;
    *out = nullptr;
    std::array<std::size_t, gpu::SECTIONS> per_op{};
    std::size_t items = 0, local = 0;
    if (!with_set(param_set, [&](auto p) {
            using P = decltype(p);
            per_op = gpu::section_bytes<P>();
            items = gpu::items_per_op<P>();
            local = gpu::local_bytes<P>();
        }))
        return -1;
    // the largest launch must stay below 2^31 work-items (SYCL ids are assumed to fit an int)
    if (max_batch == 0 || max_batch > static_cast<std::size_t>(INT_MAX) / items) return -1;
    return guarded([&] {
        sycl::device dev;
        if (given) dev = *given;
        else if (!openpqc::gpu::select_device(device, dev)) return -1;
        const auto local_mem = static_cast<std::size_t>(dev.get_info<sycl::info::device::local_mem_size>());
        if (local_mem < local) return -1;   // the tree stages' local memory per work-group
        std::unique_ptr<opqc_sycl_slhdsa, void (*)(opqc_sycl_slhdsa*)> ctx(
                new opqc_sycl_slhdsa(dev, param_set, max_batch, app),
                [](opqc_sycl_slhdsa* c) { openpqc::gpu::destroy(c); });
        ctx->local_mem_bytes = local_mem;
        std::uint8_t* head = ctx->allocate(per_op, gpu::HEAD_BYTES);   // 256-byte aligned sections; ctx || OID
        if (!head) return -1;
        const auto at = [&](Section s) { return ctx->section(s); };
        ctx->ws = Workspace{at(gpu::COINS),   at(gpu::SEEDS), at(gpu::DIGEST), at(gpu::ROOTS),
                            at(gpu::DIGITS),  at(gpu::ENDS),  at(gpu::SCRATCH), at(gpu::NODES),
                            reinterpret_cast<std::uint64_t*>(at(gpu::OFFSETS)), at(gpu::PCT_SIG),
                            reinterpret_cast<std::int32_t*>(at(gpu::PCT_STATUS)), head};
        adopt_variants(ctx.get(), dev);   // before the self-test, which then verifies on the variant too
#if OPQC_SLHDSA_SYCL_SELF_TEST
        const int rc = self_test(ctx.get());
        if (rc != 0) return rc;
#endif
        *out = ctx.release();
        return 0;
    });
}

} // namespace

extern "C" int opqc_sycl_slhdsa_create(opqc_sycl_slhdsa** out, int param_set, std::size_t max_batch, int device) {
    return create_context(out, param_set, max_batch, device, nullptr, nullptr);
}

// Waits, zeroizes the whole workspace and frees it, each step on its own, as far as the device still accepts
// work; a device error found here does not end the process (Core/sycl/opqc_sycl_context.hpp, destroy, and the
// end of its Device failures, which names what it cannot catch: an error that the SYCL runtime gives to the
// handler of the SYCL context instead of the queue's, and a failure inside the runtime itself, such as DPC++ on
// CUDA aborting in an event's destructor after a sticky fault)
extern "C" void opqc_sycl_slhdsa_destroy(opqc_sycl_slhdsa* ctx) { openpqc::gpu::destroy(ctx); }

extern "C" const char* opqc_sycl_slhdsa_device_name(const opqc_sycl_slhdsa* ctx) {
    return ctx ? ctx->device_name.c_str() : "";
}

// Waits for all the work queued on the context: 0, or -2 if the context has failed, before or during the wait
// (the first time, the whole workspace is zeroized); -1 for NULL (Core/sycl/opqc_sycl_context.hpp, sync)
extern "C" int opqc_sycl_slhdsa_sync(opqc_sycl_slhdsa* ctx) { return openpqc::gpu::sync(ctx); }

extern "C" int opqc_sycl_slhdsa_keypair_derand(opqc_sycl_slhdsa* ctx, std::uint8_t* pk, std::uint8_t* sk,
                                               const std::uint8_t* seeds, std::size_t n) {
    if (!ctx || !pk || !sk || !seeds || !aligned(pk, sk, seeds)) return -1;
    const Lock lock(ctx->mutex);
    const int rc = usable(ctx, {pk, sk, seeds});
    return rc != 0 ? rc : keygen_checked(ctx, pk, sk, seeds, n);
}

namespace {

// The messages of a call: M with offsets or at a fixed stride (pure), PH(M) at a fixed stride (pre-hash), or M'
// with offsets (internal). len and stride: Core's Messages (Core/sycl/opqc_sycl_messages.hpp), from the GPU API.
enum class Form { pure, prehash, internal };
struct CallMessages {
    Form form;
    const std::uint8_t* msg;        // M, PH(M) or M'
    const std::uint64_t* offsets;   // pure and internal, unless strided
    int ph;                         // pre-hash: the OPENPQC_PREHASH_* value
    const std::uint8_t* ctxstr;
    std::size_t ctxlen;
    std::uint64_t len = openpqc::gpu::UNCHECKED_LENGTH;   // the bytes of msg: a message outside is read as empty
    bool strided = false;                                 // pure: messages of stride bytes each, no offsets
    std::uint64_t stride = 0;
};

// The messages of a pure or internal call as the kernels read them
openpqc::gpu::Messages messages_of(const CallMessages& m) {
    return {m.msg, m.offsets, m.ctxlen, m.len, m.strided, m.stride};
}

// What check_messages finds out about the messages of a call: for the pre-hash versions, PH's length and OID
struct MessageInfo {
    std::size_t phlen = 0;
    std::array<std::uint8_t, 11> oid{};
};

// Checks the messages and the context string of a call (FIPS 205, Algorithms 22-25, lines 1-3: |ctx| <= 255),
// and the alignment of the caller's PH or offset buffer. False: refuse the call (-1). (msg must not be NULL
// even if every message is empty: the offsets are device data, so the call cannot see that no byte is read.)
bool check_messages(const CallMessages& m, MessageInfo& info) {
    if (m.ctxlen > openpqc::max_context_bytes || (m.ctxlen > 0 && !m.ctxstr) || !m.msg) return false;
    if (m.form == Form::prehash) {
        openpqc::PreHash ph;
        if (!openpqc::to_prehash(m.ph, ph)) return false;
        info.phlen = openpqc::prehash_bytes(ph);
        info.oid = openpqc::prehash_oid(ph);
        return aligned(m.msg);
    }
    return m.strided || (m.offsets && aligned(m.offsets));
}

// The messages of operations off, off + 1, ... of a checked call: the offsets, or the pre-hashes PH(M), from
// operation off on. (PH(M) of operation off need not be 8-byte aligned, as with phlen = 28 and an odd off:
// the kernels read M' byte by byte. Only the caller's buffer is required to be.)
CallMessages messages_from(const CallMessages& m, const MessageInfo& info, std::size_t off) {
    CallMessages r = m;
    if (m.form == Form::prehash) r.msg = m.msg + off * info.phlen;
    else if (m.strided) r.msg = m.msg + off * m.stride;
    else r.offsets = m.offsets + off;
    return r;
}

// put_context for the call: ctx, and for the pre-hash versions the OID after it. Called with the lock held,
// on a context that has not failed. An exception fails the context (Context::guard: what was queued cannot be
// trusted), and check() then zeroizes the whole workspace once.
int put_context(opqc_sycl_slhdsa* ctx, const CallMessages& m, const MessageInfo& info) {
    const int rc = ctx->guard([&] {
        if (m.form == Form::prehash)
            openpqc::gpu::put_context(ctx->queue, ctx->ws.ctx, m.ctxstr, m.ctxlen, info.oid.data(), info.oid.size());
        else openpqc::gpu::put_context(ctx->queue, ctx->ws.ctx, m.ctxstr, m.ctxlen);
        return 0;
    });
    return rc == 0 ? 0 : ctx->check();
}

// The messages of the chunk off .. off + count - 1 in the kernels' form; for the pre-hash versions, the
// offsets i PH bytes of the chunk are written into the workspace first, at offs (count + 1 of them)
gpu::MessageForm chunk_messages(opqc_sycl_slhdsa* ctx, const CallMessages& m, const MessageInfo& info,
                                std::size_t off, std::size_t count, std::uint64_t* offs) {
    switch (m.form) {
        case Form::pure: return {openpqc::gpu::chunk(messages_of(m), off), 0, 0, false};
        case Form::internal: return {openpqc::gpu::chunk(messages_of(m), off), 0, 0, true};
        default: {
            const std::uint64_t len = info.phlen;
            gpu::for_each_item(ctx->queue, count + 1, [=](std::size_t i) OPQC_KERNEL_INLINE { offs[i] = i * len; });
            return {{m.msg + off * info.phlen, offs, m.ctxlen}, 1, 11, false};
        }
    }
}

// Signing in every form, under a secret key per signature or (one_key) one secret key for all; addrnd ==
// nullptr: the deterministic variant. The arguments have been checked (sign_any, sign_random).
int sign_checked(opqc_sycl_slhdsa* ctx, std::uint8_t* sig, const CallMessages& m, const MessageInfo& info,
                 const std::uint8_t* addrnd, const std::uint8_t* sk, bool one_key, std::size_t n) {
    const Lock lock(ctx->mutex);
    int rc = ctx->check();   // a context that has failed queues nothing: -2
    if (rc == 0) rc = put_context(ctx, m, info);
    if (rc != 0) return rc;
    return chunked(ctx, gpu::Kind::sign, n, [&](auto p, std::size_t off, std::size_t count) {
        using P = decltype(p);
        using S = Sizes<P>;
        const gpu::Keys keys = gpu::secret_keys<P>(one_key ? sk : sk + off * S::sk, one_key);
        gpu::sign<P>(ctx->queue, ctx->ws, sig + off * S::sig, keys,
                     chunk_messages(ctx, m, info, off, count, ctx->ws.offsets), addrnd ? addrnd + off * P::n : nullptr,
                     count);
    });
}
int sign_any(opqc_sycl_slhdsa* ctx, std::uint8_t* sig, const CallMessages& m, const std::uint8_t* addrnd,
             const std::uint8_t* sk, bool one_key, std::size_t n) {
    MessageInfo info;
    if (!ctx || !sig || !sk || !check_messages(m, info) || !aligned(sig, sk, addrnd)) return -1;
    const Lock lock(ctx->mutex);
    const int rc = usable(ctx, {sig, sk, addrnd, m.msg, m.offsets});
    return rc != 0 ? rc : sign_checked(ctx, sig, m, info, addrnd, sk, one_key, n);
}

#if defined(OPENPQC_SLHDSA_SYCL_EXPERIMENTS)
// Verify's variants (gpu::experiment), the host side.

// Where the launches of a verification call keep their sections, and how many signatures one holds. Without
// VERIFY_LAUNCH: the context's sections and max_batch. With it (own): Verify's sections alone -- SEEDS, DIGEST,
// ROOTS, DIGITS, ENDS and the offsets of the pre-hashes, each WORKSPACE_ALIGN-aligned -- laid over the workspace
// from its start, for as many signatures as fit before the context string: every section is zero between calls
// (the calls take turns and zeroize what they used), and Verify zeroizes what it used here in the same way
// (wipe_verify). `digits`: the bytes of DIGITS per signature, one layer's and its order with VERIFY_TEAM.
struct VerifyRoom {
    Workspace ws{};
    std::size_t batch = 0, digits = 0;
    bool own = false;
    std::array<std::uint8_t*, 6> at{};    // own: the sections' starts,
    std::array<std::size_t, 6> bytes{};   // and their bytes per signature (the last: the offsets, and one more)
};
template <class P>
VerifyRoom verify_room(const opqc_sycl_slhdsa* ctx) {
    namespace ex = gpu::experiment;
    using Sp = gpu::Space<P>;
    constexpr std::size_t align = openpqc::gpu::WORKSPACE_ALIGN, word = sizeof(std::uint64_t);
    VerifyRoom r;
    r.ws = ctx->ws;
    r.batch = ctx->max_batch;
    r.digits = (ctx->experiment & ex::VERIFY_TEAM) != 0 ? ex::verify_digits<P> : Sp::digits;
    if ((ctx->experiment & ex::VERIFY_LAUNCH) == 0) return r;
    r.bytes = {Sp::seeds, Sp::digest, Sp::roots, r.digits, Sp::ends, word};
    std::size_t per_signature = 0;
    for (const std::size_t b : r.bytes) per_signature += b;
    const auto room = static_cast<std::size_t>(ctx->ws.ctx - ctx->mem);
    const std::size_t slack = r.bytes.size() * align + word;   // the sections' alignment; one more offset
    // a launch stays below 2^31 work-items: k per signature in verify_fors, at most MAX_TEAM in verify_ht_team,
    // whose last work-group may be padded
    const std::size_t limit = (static_cast<std::size_t>(INT_MAX) - 256) / std::max<std::size_t>(P::k, ex::MAX_TEAM);
    const std::size_t fits = std::min(room > slack ? (room - slack) / per_signature : 0, limit);
    if (fits <= ctx->max_batch) return r;   // no gain: the context's sections
    r.batch = fits;
    r.own = true;
    std::uint8_t* p = ctx->mem;
    for (std::size_t i = 0; i < r.at.size(); i++) {
        r.at[i] = p;
        p += gpu::round_up(r.bytes[i] * fits + (i + 1 == r.at.size() ? word : 0), align);
    }
    r.ws.seeds = r.at[0], r.ws.digest = r.at[1], r.ws.roots = r.at[2], r.ws.digits = r.at[3], r.ws.ends = r.at[4];
    r.ws.offsets = reinterpret_cast<std::uint64_t*>(r.at[5]);
    return r;
}

// Queues the zeroization of what a launch of `count` signatures used in `room`
template <class P>
void wipe_verify(opqc_sycl_slhdsa* ctx, const VerifyRoom& room, std::size_t count) {
    if (!room.own) {
        wipe<P>(ctx, gpu::Kind::verify, count);
        return;
    }
    for (std::size_t i = 0; i < room.at.size(); i++) {
        const std::size_t bytes = room.bytes[i] * count + (i + 1 == room.at.size() ? sizeof(std::uint64_t) : 0);
        if (bytes > 0) ctx->queue.memset(room.at[i], 0, bytes);
    }
}

// The work-items per signature of a launch of `count` signatures on the context's variant: with VERIFY_TEAM,
// verify_team if it is set, else from the size of the launch (team_for); at most len, a chain each, and at most
// the largest work-group (verify_group). Without, 0: the library's verify_fors and verify_ht
template <class P>
unsigned team_of(const opqc_sycl_slhdsa* ctx, std::size_t count) {
    namespace ex = gpu::experiment;
    if ((ctx->experiment & ex::VERIFY_TEAM) == 0) return 0;
    const unsigned team = ctx->verify_team != 0 ? ctx->verify_team
                                                : ex::team_for(count, ctx->verify_items, Sizes<P>::len);
    return std::min({team, Sizes<P>::len, ctx->verify_group});
}

// The launches of a verification call on the context's variant (verify_any): chunked's loop (Core's: a failed
// context runs nothing, an exception fails it, a check at the end) with the variant's launch size, sections and
// kernels, each launch followed by the zeroization of what it used
int verify_variant(opqc_sycl_slhdsa* ctx, const std::uint8_t* sig, const CallMessages& m, const MessageInfo& info,
                   const std::uint8_t* pk, bool one_key, std::int32_t* status, std::size_t n) {
    const Lock lock(ctx->mutex);
    if (ctx->check() != 0) return -2;
    with_set(ctx->param_set, [&](auto p) {
        using P = decltype(p);
        using S = Sizes<P>;
        const VerifyRoom room = verify_room<P>(ctx);
        ctx->guard([&] {
            for (std::size_t off = 0; off < n; off += room.batch) {
                const std::size_t count = std::min(n - off, room.batch);
                const gpu::Keys keys = gpu::public_keys<P>(one_key ? pk : pk + off * S::pk, one_key);
                const gpu::MessageForm form = chunk_messages(ctx, m, info, off, count, room.ws.offsets);
                const unsigned team = team_of<P>(ctx, count);
                if (team == 0)
                    gpu::verify<P>(ctx->queue, room.ws, sig + off * S::sig, keys, form, status + off, count);
                else
                    gpu::experiment::verify<P>(ctx->queue, room.ws, sig + off * S::sig, keys, form, status + off,
                                               count, team, ctx->verify_group, room.digits);
                wipe_verify<P>(ctx, room, count);
            }
            return 0;
        });
    });
    return ctx->check();
}

// The launches of a verification call: the result of the call on the context's variant (verify_variant), or
// nothing for a context that verifies on the library's launches, as every context of an ordinary build does
template <class... A>
std::optional<int> verify_on_variant(opqc_sycl_slhdsa* ctx, A&&... a) {
    if (ctx->experiment == 0) return std::nullopt;
    return verify_variant(ctx, std::forward<A>(a)...);
}
#else
template <class... A>
constexpr std::optional<int> verify_on_variant(A&&...) {
    return std::nullopt;
}
#endif // OPENPQC_SLHDSA_SYCL_EXPERIMENTS

// Fail closed (openpqc_slhdsa_sycl.h, Status): queues the fill of the n results of a verification call with
// OPENPQC_ERR_INVALID_SIGNATURE (Core's fill_status), also on a context that has failed, as far as the
// device still accepts work. A status buffer that cannot be used (NULL, or not 4-byte aligned: -1) is left
// alone, and so is one that is not USM memory of the context, which verify_any passes as NULL. `done`: also
// waits for the fill, and so for the work queued before it, so that a refused or failed call leaves no write
// into the caller's status behind it: the caller may read, reuse or free status as soon as the call returns
// (sycl::free does not wait, and on a host device a pending fill would write into freed memory). Called with
// the lock held. An exception fails the context, and check() then zeroizes the whole workspace once.
int fail_closed(opqc_sycl_slhdsa* ctx, std::int32_t* status, std::size_t n, bool done) {
    int rc = openpqc::gpu::fill_status(ctx, status, std::int32_t{OPENPQC_ERR_INVALID_SIGNATURE}, n);
    if (rc == 0 && done && status && n > 0) {
        rc = ctx->guard([&] {
            ctx->queue.wait();
            return 0;
        });
    }
    return rc == -2 ? ctx->check() : rc;
}

// Verification in every form, under a public key per signature or (one_key) one public key for all. The
// only device write of a verdict is verify_ht's, in a call's last stage: every entry is set to "invalid"
// first, on the in-order queue before put_context and the first kernel, so that an entry that the kernels
// never reach (a call that fails part way, a device fault found only by a later sync or copy) reads as
// invalid instead of keeping what an earlier call left there, which may be a 0 ("valid"). A refused call
// (-1) and a failed one (-2) set every entry to "invalid" (again), and return once that is done; a status
// buffer that the device cannot use (NULL, unaligned, or not USM memory of the context) is left alone, since a
// fill into it would fault the device or be lost.
int verify_any(opqc_sycl_slhdsa* ctx, const std::uint8_t* sig, const CallMessages& m, const std::uint8_t* pk,
               bool one_key, std::int32_t* status, std::size_t n) {
    if (!ctx) return -1;
    MessageInfo info;
    const Lock lock(ctx->mutex);
    // -1 for a missing or unaligned buffer or a bad message argument; then (usable) -2 for a context that has
    // failed, which runs no kernel, and -1 for a buffer that is not USM memory of the context
    int rc = sig && pk && status && check_messages(m, info) && aligned(sig, pk) &&
                             openpqc::gpu::aligned(alignof(std::int32_t), status)
                     ? usable(ctx, {status, sig, pk, m.msg, m.offsets})
                     : -1;
    if (rc == 0) rc = fail_closed(ctx, status, n, false);
    if (rc == 0) rc = put_context(ctx, m, info);
    const std::optional<int> on_variant =
            rc == 0 ? verify_on_variant(ctx, sig, m, info, pk, one_key, status, n) : std::nullopt;
    if (on_variant) {
        rc = *on_variant;
    } else if (rc == 0) {
        rc = chunked(ctx, gpu::Kind::verify, n, [&](auto p, std::size_t off, std::size_t count) {
            using P = decltype(p);
            using S = Sizes<P>;
            const gpu::Keys keys = gpu::public_keys<P>(one_key ? pk : pk + off * S::pk, one_key);
            gpu::verify<P>(ctx->queue, ctx->ws, sig + off * S::sig, keys,
                           chunk_messages(ctx, m, info, off, count, ctx->ws.offsets), status + off, count);
        });
    }
    if (rc != 0) fail_closed(ctx, usm(ctx, status) ? status : nullptr, n, true);   // behind the kernels that did run
    return rc;
}

CallMessages pure_messages(const std::uint8_t* msg, const std::uint64_t* offsets, const std::uint8_t* ctxstr,
                  std::size_t ctxlen) {
    return {Form::pure, msg, offsets, 0, ctxstr, ctxlen};
}
CallMessages prehash_messages(const std::uint8_t* ph_m, int ph, const std::uint8_t* ctxstr, std::size_t ctxlen) {
    return {Form::prehash, ph_m, nullptr, ph, ctxstr, ctxlen};
}
CallMessages internal_messages(const std::uint8_t* mprime, const std::uint64_t* offsets) {
    return {Form::internal, mprime, offsets, 0, nullptr, 0};
}

#if OPQC_SLHDSA_SYCL_SELF_TEST
// The self-test of create (CREATE_SELF_TEST; its inputs and answers are in self_test.hpp), on the context's device,
// through the calls' own paths: KeyGen (without the pair-wise consistency test), the deterministic signature,
// and, in one call, the verification of the signature and of its tampered copy. The hashes of pk, sk and the
// signature must be the CPU library's answers, and the verdicts 0 and OPENPQC_ERR_INVALID_SIGNATURE. In a build
// with Verify's variants (OPENPQC_PERF_EXPERIMENTS) that call runs on the library's launches, and a second one
// like it on both variants at once, whose kernels are those of each alone, with verdicts of its own: a variant
// chosen later (opqc_sycl_slhdsa_set_experiment) then launches nothing that has not passed, and the context keeps
// the variant it had. Its
// device memory holds the inputs and, everywhere else, a pattern (0xA5: no answer and no verdict), so that only
// what the kernels write can pass (device memory is not cleared when it is allocated, and an earlier
// self-test's can come back at the same address); it is zeroed before it is freed, and freed on every way out,
// an exception included. Afterwards the whole workspace is zeroized, so that the new context holds no value of
// the test. Returns 0, OPENPQC_ERR_SELF_TEST, -1 (no device memory) or -2.
int self_test(opqc_sycl_slhdsa* ctx) {
    namespace st = gpu::self_test;
    const st::Answers* answers = nullptr;
    for (const st::Answers& a : st::answers) {
        if (a.set == ctx->param_set) answers = &a;
    }
    if (!answers) return OPENPQC_ERR_SELF_TEST;
    const SetSizes z = sizes_of(ctx);
    constexpr std::size_t M = st::MESSAGE_BYTES;
    // device memory: the seeds | M twice | pk | sk | the signature and its tampered copy | 2 verdicts, and 2 more
    // for the verification on the variants (every part 8-byte aligned: n, |pk|, |sk| and |SIG| are multiples of 8)
    const std::size_t o_msg = 128, o_pk = o_msg + 2 * M, o_sk = o_pk + z.pk, o_sig = o_sk + z.sk,
                      o_st = o_sig + 2 * z.sig, total = o_st + 4 * sizeof(std::int32_t);
    static_assert((128 + 2 * st::MESSAGE_BYTES) % 8 == 0);
    // the device memory's host copy: the inputs, then the pattern (may throw: before the device memory exists)
    std::vector<std::uint8_t> h(total, std::uint8_t{0xA5});
    for (std::size_t i = 0; i < 3 * z.n; i++) h[i] = st::seed(i);
    for (std::size_t i = 0; i < M; i++) h[o_msg + i] = h[o_msg + M + i] = st::message(i);
    std::uint8_t ctxstr[st::CONTEXT_BYTES];
    for (std::size_t i = 0; i < st::CONTEXT_BYTES; i++) ctxstr[i] = st::context(i);

    // The device memory, zeroized and freed when the self-test returns or throws. The zeroization is queued
    // behind the work that uses the memory (the queue is in order) and waited for, so that the free, which does
    // not wait (sycl::free), comes after that work. wipe() runs it once: 0, or -2 if it failed.
    struct Memory {
        opqc_sycl_slhdsa* owner;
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
    CallMessages m = pure_messages(d + o_msg, nullptr, ctxstr, st::CONTEXT_BYTES);   // M, twice, at stride M
    m.strided = true;
    m.stride = M;
    m.len = 2 * M;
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
        if (rc == 0) rc = keygen_chunks(ctx, d + o_pk, d + o_sk, d, 1);
        if (rc == 0) rc = sign_any(ctx, d + o_sig, m, nullptr, d + o_sk, false, 1);
        if (rc == 0) rc = get(o_sig, z.sig);
        if (rc == 0) {
            std::memcpy(&h[o_sig + z.sig], &h[o_sig], z.sig);
            h[o_sig + z.sig + z.n] ^= 1;   // the tampered signature
            rc = put(o_sig + z.sig, z.sig);
        }
#if defined(OPENPQC_SLHDSA_SYCL_EXPERIMENTS)
        // (given back on every way out: the calls can throw)
        struct Restore {
            opqc_sycl_slhdsa* owner;
            unsigned variant;
            ~Restore() { owner->experiment = variant; }
        } restore{ctx, ctx->experiment};
        ctx->experiment = 0;
#endif
        if (rc == 0) rc = verify_any(ctx, d + o_sig, m, d + o_pk, true, status, 2);
#if defined(OPENPQC_SLHDSA_SYCL_EXPERIMENTS)
        ctx->experiment = gpu::experiment::ALL;
        if (rc == 0) rc = verify_any(ctx, d + o_sig, m, d + o_pk, true, status + 2, 2);
#endif
        if (rc == 0) rc = get(o_pk, z.pk + z.sk);
        if (rc == 0) rc = get(o_st, 4 * sizeof(std::int32_t));
        const int wiped = memory.wipe();
        if (rc == 0) rc = wiped;
        ctx->wipe_workspace();
        if (rc == 0 && ctx->failed()) rc = -2;
    }
    if (rc == -2) return -2;
    if (rc != 0) return OPENPQC_ERR_SELF_TEST;   // a refusal or a failed pair-wise consistency test
    std::uint8_t hash[32];
    bool ok = true;
    opqc_sha3_256(hash, &h[o_pk], z.pk);
    ok = ok && std::memcmp(hash, answers->pk.data(), 32) == 0;
    opqc_sha3_256(hash, &h[o_sk], z.sk);
    ok = ok && std::memcmp(hash, answers->sk.data(), 32) == 0;
    opqc_sha3_256(hash, &h[o_sig], z.sig);
    ok = ok && std::memcmp(hash, answers->sig.data(), 32) == 0;
    std::int32_t verdicts[4];
    std::memcpy(verdicts, &h[o_st], sizeof verdicts);
    ok = ok && verdicts[0] == 0 && verdicts[1] == OPENPQC_ERR_INVALID_SIGNATURE;
#if defined(OPENPQC_SLHDSA_SYCL_EXPERIMENTS)
    ok = ok && verdicts[2] == 0 && verdicts[3] == OPENPQC_ERR_INVALID_SIGNATURE;   // on the variants
#endif
    return ok ? 0 : OPENPQC_ERR_SELF_TEST;
}
#endif // OPQC_SLHDSA_SYCL_SELF_TEST

} // namespace

extern "C" int opqc_sycl_slhdsa_sign_derand(opqc_sycl_slhdsa* ctx, std::uint8_t* sig, const std::uint8_t* msg,
                                            const std::uint64_t* offsets, const std::uint8_t* ctxstr,
                                            std::size_t ctxlen, const std::uint8_t* addrnd, const std::uint8_t* sk,
                                            std::size_t n) {
    return sign_any(ctx, sig, pure_messages(msg, offsets, ctxstr, ctxlen), addrnd, sk, false, n);
}

extern "C" int opqc_sycl_slhdsa_prehash_sign_derand(opqc_sycl_slhdsa* ctx, std::uint8_t* sig,
                                                    const std::uint8_t* ph_m, const std::uint8_t* ctxstr,
                                                    std::size_t ctxlen, int ph, const std::uint8_t* addrnd,
                                                    const std::uint8_t* sk, std::size_t n) {
    return sign_any(ctx, sig, prehash_messages(ph_m, ph, ctxstr, ctxlen), addrnd, sk, false, n);
}

extern "C" int opqc_sycl_slhdsa_sign_internal_derand(opqc_sycl_slhdsa* ctx, std::uint8_t* sig,
                                                     const std::uint8_t* mprime, const std::uint64_t* offsets,
                                                     const std::uint8_t* addrnd, const std::uint8_t* sk,
                                                     std::size_t n) {
    return sign_any(ctx, sig, internal_messages(mprime, offsets), addrnd, sk, false, n);
}

extern "C" int opqc_sycl_slhdsa_sign_one_key_derand(opqc_sycl_slhdsa* ctx, std::uint8_t* sig, const std::uint8_t* msg,
                                                    const std::uint64_t* offsets, const std::uint8_t* ctxstr,
                                                    std::size_t ctxlen, const std::uint8_t* addrnd,
                                                    const std::uint8_t* sk, std::size_t n) {
    return sign_any(ctx, sig, pure_messages(msg, offsets, ctxstr, ctxlen), addrnd, sk, true, n);
}

extern "C" int opqc_sycl_slhdsa_prehash_sign_one_key_derand(opqc_sycl_slhdsa* ctx, std::uint8_t* sig,
                                                            const std::uint8_t* ph_m, const std::uint8_t* ctxstr,
                                                            std::size_t ctxlen, int ph, const std::uint8_t* addrnd,
                                                            const std::uint8_t* sk, std::size_t n) {
    return sign_any(ctx, sig, prehash_messages(ph_m, ph, ctxstr, ctxlen), addrnd, sk, true, n);
}

extern "C" int opqc_sycl_slhdsa_sign_internal_one_key_derand(opqc_sycl_slhdsa* ctx, std::uint8_t* sig,
                                                             const std::uint8_t* mprime, const std::uint64_t* offsets,
                                                             const std::uint8_t* addrnd, const std::uint8_t* sk,
                                                             std::size_t n) {
    return sign_any(ctx, sig, internal_messages(mprime, offsets), addrnd, sk, true, n);
}

extern "C" int opqc_sycl_slhdsa_verify(opqc_sycl_slhdsa* ctx, const std::uint8_t* sig, const std::uint8_t* msg,
                                       const std::uint64_t* offsets, const std::uint8_t* ctxstr, std::size_t ctxlen,
                                       const std::uint8_t* pk, std::int32_t* status, std::size_t n) {
    return verify_any(ctx, sig, pure_messages(msg, offsets, ctxstr, ctxlen), pk, false, status, n);
}

extern "C" int opqc_sycl_slhdsa_prehash_verify(opqc_sycl_slhdsa* ctx, const std::uint8_t* sig,
                                               const std::uint8_t* ph_m, const std::uint8_t* ctxstr,
                                               std::size_t ctxlen, int ph, const std::uint8_t* pk,
                                               std::int32_t* status, std::size_t n) {
    return verify_any(ctx, sig, prehash_messages(ph_m, ph, ctxstr, ctxlen), pk, false, status, n);
}

extern "C" int opqc_sycl_slhdsa_verify_internal(opqc_sycl_slhdsa* ctx, const std::uint8_t* sig,
                                                const std::uint8_t* mprime, const std::uint64_t* offsets,
                                                const std::uint8_t* pk, std::int32_t* status, std::size_t n) {
    return verify_any(ctx, sig, internal_messages(mprime, offsets), pk, false, status, n);
}

extern "C" int opqc_sycl_slhdsa_verify_one_key(opqc_sycl_slhdsa* ctx, const std::uint8_t* sig, const std::uint8_t* msg,
                                               const std::uint64_t* offsets, const std::uint8_t* ctxstr,
                                               std::size_t ctxlen, const std::uint8_t* pk, std::int32_t* status,
                                               std::size_t n) {
    return verify_any(ctx, sig, pure_messages(msg, offsets, ctxstr, ctxlen), pk, true, status, n);
}

extern "C" int opqc_sycl_slhdsa_prehash_verify_one_key(opqc_sycl_slhdsa* ctx, const std::uint8_t* sig,
                                                       const std::uint8_t* ph_m, const std::uint8_t* ctxstr,
                                                       std::size_t ctxlen, int ph, const std::uint8_t* pk,
                                                       std::int32_t* status, std::size_t n) {
    return verify_any(ctx, sig, prehash_messages(ph_m, ph, ctxstr, ctxlen), pk, true, status, n);
}

extern "C" int opqc_sycl_slhdsa_verify_internal_one_key(opqc_sycl_slhdsa* ctx, const std::uint8_t* sig,
                                                        const std::uint8_t* mprime, const std::uint64_t* offsets,
                                                        const std::uint8_t* pk, std::int32_t* status, std::size_t n) {
    return verify_any(ctx, sig, internal_messages(mprime, offsets), pk, true, status, n);
}

// Randomized calls: the seeds (3n bytes) or addrnd (n bytes) from opqc_randombytes (Core/opqc_platform.h: the
// source registered with opqc_set_randombytes if there is one, else the application's opqc_external_randombytes
// in a build with OPENPQC_EXTERNAL_RANDOMBYTES, else the operating system's generator, the default; in FIPS 140-3
// mode only the module's HMAC_DRBG, which refuses every registration), copied into
// the workspace (and wiped there and on the host whatever happens, Core/sycl/opqc_sycl_context.hpp), then the
// derandomized operation on them
namespace {

template <class F>
int with_random_coins(opqc_sycl_slhdsa* ctx, std::size_t coin_bytes, std::size_t n, F f) {
    if (!ctx) return -1;
    return openpqc::gpu::with_random_coins(ctx, n, coin_bytes, ctx->ws.coins, OPENPQC_ERR_RNG, 0, f,
                                           [&](std::size_t m) { ctx->queue.memset(ctx->ws.coins, 0, coin_bytes * m); });
}

// Hedged signing in every form: the arguments are checked once, for the whole call, and every chunk of
// with_random_coins goes to sign_checked with its own addrnd (not through the public _derand functions,
// which would check the chunk's messages again: PH(M) of a later chunk need not be 8-byte aligned)
int sign_random(opqc_sycl_slhdsa* ctx, std::uint8_t* sig, const CallMessages& m, const std::uint8_t* sk,
                bool one_key, std::size_t n) {
    MessageInfo info;
    if (!ctx || !sig || !sk || !check_messages(m, info) || !aligned(sig, sk)) return -1;
    const Lock lock(ctx->mutex);
    const int rc = usable(ctx, {sig, sk, m.msg, m.offsets});
    if (rc != 0) return rc;
    const SetSizes s = sizes_of(ctx);
    return with_random_coins(ctx, s.n, n, [&](std::size_t off, std::size_t count, const std::uint8_t* addrnd) {
        return sign_checked(ctx, sig + off * s.sig, messages_from(m, info, off), info, addrnd,
                            one_key ? sk : sk + off * s.sk, one_key, count);
    });
}

} // namespace

extern "C" int opqc_sycl_slhdsa_keypair(opqc_sycl_slhdsa* ctx, std::uint8_t* pk, std::uint8_t* sk, std::size_t n) {
    if (!ctx || !pk || !sk || !aligned(pk, sk)) return -1;
    const Lock lock(ctx->mutex);
    const int rc = usable(ctx, {pk, sk});
    if (rc != 0) return rc;
    const SetSizes s = sizes_of(ctx);
    const int result =
            with_random_coins(ctx, 3 * s.n, n, [&](std::size_t off, std::size_t m, const std::uint8_t* seeds) {
                return keygen_checked(ctx, pk + off * s.pk, sk + off * s.sk, seeds, m);
            });
    if (result == OPENPQC_ERR_PCT) zero_keys(ctx, pk, sk, n);   // the earlier chunks' pairs too
    return result;
}

extern "C" int opqc_sycl_slhdsa_sign(opqc_sycl_slhdsa* ctx, std::uint8_t* sig, const std::uint8_t* msg,
                                     const std::uint64_t* offsets, const std::uint8_t* ctxstr, std::size_t ctxlen,
                                     const std::uint8_t* sk, std::size_t n) {
    return sign_random(ctx, sig, pure_messages(msg, offsets, ctxstr, ctxlen), sk, false, n);
}

extern "C" int opqc_sycl_slhdsa_prehash_sign(opqc_sycl_slhdsa* ctx, std::uint8_t* sig, const std::uint8_t* ph_m,
                                             const std::uint8_t* ctxstr, std::size_t ctxlen, int ph,
                                             const std::uint8_t* sk, std::size_t n) {
    return sign_random(ctx, sig, prehash_messages(ph_m, ph, ctxstr, ctxlen), sk, false, n);
}

extern "C" int opqc_sycl_slhdsa_sign_one_key(opqc_sycl_slhdsa* ctx, std::uint8_t* sig, const std::uint8_t* msg,
                                             const std::uint64_t* offsets, const std::uint8_t* ctxstr,
                                             std::size_t ctxlen, const std::uint8_t* sk, std::size_t n) {
    return sign_random(ctx, sig, pure_messages(msg, offsets, ctxstr, ctxlen), sk, true, n);
}

extern "C" int opqc_sycl_slhdsa_prehash_sign_one_key(opqc_sycl_slhdsa* ctx, std::uint8_t* sig,
                                                     const std::uint8_t* ph_m, const std::uint8_t* ctxstr,
                                                     std::size_t ctxlen, int ph, const std::uint8_t* sk,
                                                     std::size_t n) {
    return sign_random(ctx, sig, prehash_messages(ph_m, ph, ctxstr, ctxlen), sk, true, n);
}

// Memory (Core/sycl/opqc_sycl_context.hpp)
extern "C" void* opqc_sycl_slhdsa_malloc(opqc_sycl_slhdsa* ctx, std::size_t bytes) {
    return ctx ? openpqc::gpu::device_malloc(ctx->queue, bytes) : nullptr;
}

extern "C" void* opqc_sycl_slhdsa_malloc_host(opqc_sycl_slhdsa* ctx, std::size_t bytes) {
    return ctx ? openpqc::gpu::host_malloc(ctx->queue, bytes) : nullptr;
}

extern "C" void opqc_sycl_slhdsa_free(opqc_sycl_slhdsa* ctx, void* p) {
    if (ctx) openpqc::gpu::device_free(ctx->queue, p);
}

// The copies: -1 for NULL (a context, or dst or src with bytes > 0; nothing queued), -2 once the context has
// failed (the copy is still made as far as the device allows)
extern "C" int opqc_sycl_slhdsa_memcpy(opqc_sycl_slhdsa* ctx, void* dst, const void* src, std::size_t bytes) {
    return openpqc::gpu::copy(ctx, dst, src, bytes, true);
}

extern "C" int opqc_sycl_slhdsa_memcpy_async(opqc_sycl_slhdsa* ctx, void* dst, const void* src, std::size_t bytes) {
    return openpqc::gpu::copy(ctx, dst, src, bytes, false);
}

#if defined(OPENPQC_SLHDSA_SYCL_EXPERIMENTS)
// Verify's variant of the context's later calls (openpqc_slhdsa_sycl.h)
extern "C" int opqc_sycl_slhdsa_set_experiment(opqc_sycl_slhdsa* ctx, unsigned variant) {
    if (!ctx || variant > gpu::experiment::ALL) return -1;
    const Lock lock(ctx->mutex);
    ctx->experiment = variant;
    return 0;
}

// Testing interfaces (openpqc_slhdsa_sycl.h): the variant that the contexts created from now on start with, and
// the work-items per signature and the largest work-group of the context's later calls on VERIFY_TEAM
extern "C" int opqc_sycl_slhdsa_testing_set_initial_experiment(unsigned variant) {
    if (variant > gpu::experiment::ALL) return -1;
    gpu::experiment::initial_experiment.store(variant);
    return 0;
}
extern "C" int opqc_sycl_slhdsa_testing_set_verify_team(opqc_sycl_slhdsa* ctx, unsigned verify_team,
                                                        unsigned verify_group) {
    if (!ctx || verify_team > gpu::experiment::MAX_TEAM) return -1;
    const Lock lock(ctx->mutex);
    if (verify_group > ctx->device_group) return -1;
    ctx->verify_team = verify_team;
    ctx->verify_group = verify_group != 0 ? verify_group : ctx->device_group;
    return 0;
}

// The signatures that one launch of Verify holds on the context's variant
extern "C" std::size_t opqc_sycl_slhdsa_verify_batch(opqc_sycl_slhdsa* ctx) {
    if (!ctx) return 0;
    const Lock lock(ctx->mutex);
    std::size_t batch = ctx->max_batch;
    with_set(ctx->param_set, [&](auto p) { batch = verify_room<decltype(p)>(ctx).batch; });
    return batch;
}

// The work-items per signature of a launch of `count` signatures on the context's variant; 0: the library's
extern "C" unsigned opqc_sycl_slhdsa_verify_team(opqc_sycl_slhdsa* ctx, std::size_t count) {
    if (!ctx) return 0;
    const Lock lock(ctx->mutex);
    unsigned team = 0;
    with_set(ctx->param_set, [&](auto p) { team = team_of<decltype(p)>(ctx, count); });
    return team;
}
#endif

// ---------------------------------------------------------------------- the GPU API (openpqc/sycl.h)

namespace {

// The messages of a GPU API call: PH(M) at the stride of PH's length (pre-hash; the API has checked that the
// messages are strided so), or M with offsets or a stride and the buffer's length (pure)
CallMessages call_messages(const openpqc::gpu::Messages& msgs, const std::uint8_t* ctxstr, int ph) {
    if (ph != 0) return prehash_messages(msgs.msg, ph, ctxstr, msgs.ctxlen);
    CallMessages m = pure_messages(msgs.msg, msgs.strided ? nullptr : msgs.offsets, ctxstr, msgs.ctxlen);
    m.len = msgs.len;
    m.strided = msgs.strided;
    m.stride = msgs.stride;
    return m;
}

} // namespace

int openpqc::gpu::slhdsa_create(opqc_sycl_slhdsa** out, int param_set, std::size_t max_batch, const sycl::device& dev,
                                const sycl::context* app) {
    return create_context(out, param_set, max_batch, -1, &dev, app);
}

std::size_t openpqc::gpu::slhdsa_workspace_bytes(int param_set, std::size_t max_batch) {
    return workspace_size(param_set, max_batch);
}

openpqc::gpu::Handle openpqc::gpu::handle(opqc_sycl_slhdsa* ctx) {
    return {&ctx->queue, &ctx->mutex, &ctx->device_name, ctx->max_batch, ctx->mem_bytes};
}

int openpqc::gpu::slhdsa_sign(opqc_sycl_slhdsa* ctx, std::uint8_t* sig, const Messages& msgs,
                              const std::uint8_t* ctxstr, int ph, Coins coins, const std::uint8_t* addrnd,
                              const std::uint8_t* sk, bool one_key, std::size_t n) {
    const CallMessages m = call_messages(msgs, ctxstr, ph);
    if (coins == Coins::random) return sign_random(ctx, sig, m, sk, one_key, n);
    if (coins == Coins::given && !addrnd) return -1;   // nullptr would be the deterministic variant
    return sign_any(ctx, sig, m, coins == Coins::given ? addrnd : nullptr, sk, one_key, n);
}

int openpqc::gpu::slhdsa_verify(opqc_sycl_slhdsa* ctx, const std::uint8_t* sig, const Messages& msgs,
                                const std::uint8_t* ctxstr, int ph, const std::uint8_t* pk, bool one_key,
                                std::int32_t* status, std::size_t n) {
    return verify_any(ctx, sig, call_messages(msgs, ctxstr, ph), pk, one_key, status, n);
}
