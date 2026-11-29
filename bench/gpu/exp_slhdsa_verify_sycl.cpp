// Copyright (c) The OpenPQC project authors
// SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
//
// exp_slhdsa_verify_sycl.cpp  --  experiment: SLH-DSA verification on the backend's variants, checked against
// the CPU library's verdicts and timed (built with OPENPQC_PERF_EXPERIMENTS)
//
// usage: exp_slhdsa_verify_sycl check [sets=all] [device=-1]
//        exp_slhdsa_verify_sycl [set=3] [sizes=64,512,4096] [variants=0,3] [teams=0] [max_batch=0] [lanes=1]
//                               [passes=2] [trials=5] [cool_to_c=0] [device=-1] [modes=kernel,turn,ordered]
// variants: the sums that opqc_sycl_slhdsa_set_experiment takes (1 Verify's own launch size, 2 a team of
// work-items per signature), on any device: the program tells the backend to take them where they were not
// measured too (opqc_sycl_slhdsa_testing_set_any_device), since measuring them there is what it is for
// (bench/measure_variants.py). teams: with 2, the work-items per signature; 0: the backend's choice. max_batch:
// the contexts' (0: the GPU API's default, 32 for an "s" set, 256 for an "f" set). A lane is a context of its
// own with its buffers; the modes are those of exp_overlap_sycl.cpp. Prints CSV; a row whose verdicts are not
// all "valid" is reported and counted. check: see check_set.
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "../../src/Core/openpqc_prehash.h"
#include "../../src/SLH/DSA/openpqc_slhdsa.h"
#include "../../src/SLH/DSA/scheme/parameter_sets.hpp"
#include "../../src/SLH/DSA/sycl/openpqc_slhdsa_sycl.h"
#include "../bench_common.hpp"

namespace {

namespace slh = openpqc::slhdsa;
using Bytes = std::vector<std::uint8_t>;

constexpr std::size_t MESSAGE_BYTES = 32;
constexpr std::int32_t INVALID = OPENPQC_ERR_INVALID_SIGNATURE;

// The CPU library's verification and the sizes of one parameter set
struct Set {
    int id;
    const char* name;
    bool small;   // an "s" set
    std::size_t n, pk, sk, sig, seed;
    unsigned k, a, d, h_prime, len;
    std::size_t sig_fors, sig_ht, xmss_sig;
    openpqc_status (*verify)(const uint8_t*, size_t, const uint8_t*, size_t, const uint8_t*, size_t, const uint8_t*);
};

#define SET(ID, NAME, S, T, SMALL)                                                                             \
    Set {                                                                                                      \
        ID, NAME, SMALL, slh::params::T::n, slh::Sizes<slh::params::T>::pk, slh::Sizes<slh::params::T>::sk,     \
                slh::Sizes<slh::params::T>::sig, slh::Sizes<slh::params::T>::seed, slh::params::T::k,          \
                slh::params::T::a, slh::params::T::d, slh::params::T::h_prime, slh::Sizes<slh::params::T>::len, \
                slh::Layout<slh::params::T>::sig_fors, slh::Layout<slh::params::T>::sig_ht,                    \
                slh::Sizes<slh::params::T>::xmss_sig, openpqc_slhdsa_##S##_verify                              \
    }
const Set all_sets[] = {
        SET(1, "SLH-DSA-SHA2-128s", sha2_128s, SLH_DSA_SHA2_128s, true),
        SET(2, "SLH-DSA-SHAKE-128s", shake_128s, SLH_DSA_SHAKE_128s, true),
        SET(3, "SLH-DSA-SHA2-128f", sha2_128f, SLH_DSA_SHA2_128f, false),
        SET(4, "SLH-DSA-SHAKE-128f", shake_128f, SLH_DSA_SHAKE_128f, false),
        SET(5, "SLH-DSA-SHA2-192s", sha2_192s, SLH_DSA_SHA2_192s, true),
        SET(6, "SLH-DSA-SHAKE-192s", shake_192s, SLH_DSA_SHAKE_192s, true),
        SET(7, "SLH-DSA-SHA2-192f", sha2_192f, SLH_DSA_SHA2_192f, false),
        SET(8, "SLH-DSA-SHAKE-192f", shake_192f, SLH_DSA_SHAKE_192f, false),
        SET(9, "SLH-DSA-SHA2-256s", sha2_256s, SLH_DSA_SHA2_256s, true),
        SET(10, "SLH-DSA-SHAKE-256s", shake_256s, SLH_DSA_SHAKE_256s, true),
        SET(11, "SLH-DSA-SHA2-256f", sha2_256f, SLH_DSA_SHA2_256f, false),
        SET(12, "SLH-DSA-SHAKE-256f", shake_256f, SLH_DSA_SHAKE_256f, false),
};
#undef SET

void check(int rc, const char* what) {
    if (rc != 0) {
        std::fprintf(stderr, "%s failed (%d)\n", what, rc);
        std::exit(1);
    }
}

std::size_t default_max_batch(const Set& s) { return s.small ? 32 : 256; }   // the GPU API's (include/openpqc/sycl.cpp)

// A context with device buffers and, if asked, page-locked host buffers for `capacity` verifications
struct Lane {
    opqc_sycl_slhdsa* ctx = nullptr;
    const Set& s;
    std::size_t capacity;
    std::vector<void*> owned;
    std::uint8_t *d_sig = nullptr, *d_pk = nullptr, *d_msg = nullptr, *d_off = nullptr, *d_status = nullptr;
    std::uint8_t *h_sig = nullptr, *h_pk = nullptr, *h_msg = nullptr, *h_status = nullptr;
    bool ok = false;

    Lane(const Set& set, std::size_t max_batch, std::size_t cap, int device, bool host) : s(set), capacity(cap) {
        if (opqc_sycl_slhdsa_create(&ctx, s.id, max_batch, device) != 0) {
            ctx = nullptr;
            return;
        }
        const auto dev = [&](std::size_t bytes) { return take(opqc_sycl_slhdsa_malloc(ctx, bytes)); };
        const auto pinned = [&](std::size_t bytes) { return take(opqc_sycl_slhdsa_malloc_host(ctx, bytes)); };
        d_sig = dev(s.sig * cap), d_pk = dev(s.pk * cap), d_msg = dev(MESSAGE_BYTES * cap);
        d_off = dev(8 * (cap + 1)), d_status = dev(4 * cap);
        if (host) h_sig = pinned(s.sig * cap), h_pk = pinned(s.pk * cap), h_msg = pinned(MESSAGE_BYTES * cap);
        h_status = pinned(4 * cap);
        ok = std::none_of(owned.begin(), owned.end(), [](void* p) { return p == nullptr; });
        if (!ok) return;
        std::vector<std::uint64_t> offsets(cap + 1);
        for (std::size_t i = 0; i <= cap; i++) offsets[i] = MESSAGE_BYTES * i;
        cp(d_off, offsets.data(), 8 * offsets.size(), true);
    }
    ~Lane() {
        for (void* p : owned) opqc_sycl_slhdsa_free(ctx, p);
        opqc_sycl_slhdsa_destroy(ctx);
    }
    Lane(const Lane&) = delete;
    Lane& operator=(const Lane&) = delete;

    std::uint8_t* take(void* p) {
        owned.push_back(p);
        return static_cast<std::uint8_t*>(p);
    }
    const std::uint64_t* offsets() const { return reinterpret_cast<const std::uint64_t*>(d_off); }
    std::int32_t* status() const { return reinterpret_cast<std::int32_t*>(d_status); }
    void cp(void* dst, const void* src, std::size_t bytes, bool wait) const {
        check(wait ? opqc_sycl_slhdsa_memcpy(ctx, dst, src, bytes) : opqc_sycl_slhdsa_memcpy_async(ctx, dst, src, bytes),
              "copy");
    }
    void sync() const { check(opqc_sycl_slhdsa_sync(ctx), "sync"); }
    void variant(unsigned v, unsigned team, unsigned group = 0) const {
        check(opqc_sycl_slhdsa_set_experiment(ctx, v), "variant");
        check(opqc_sycl_slhdsa_testing_set_verify_team(ctx, team, group), "team and work-group");
    }
    // the verdicts of the last call, read back
    std::vector<std::int32_t> verdicts(std::size_t n) const {
        cp(h_status, d_status, 4 * n, true);
        std::vector<std::int32_t> v(n);
        std::memcpy(v.data(), h_status, 4 * n);
        return v;
    }
};

// `count` key pairs and their signatures of random 32-byte messages (pure, with ctxstr), made on the device by
// the library's launches; with ph != 0, pre-hash signatures of those 32 bytes as PH(M)
struct Signed {
    Bytes pk, msg, sig;
};
Signed sign_on_device(const Set& s, std::size_t count, std::size_t max_batch, int device, const Bytes& ctxstr,
                      int ph, std::uint64_t seed) {
    opqc_sycl_slhdsa* ctx = nullptr;
    check(opqc_sycl_slhdsa_create(&ctx, s.id, max_batch, device), "the signing context");
    check(opqc_sycl_slhdsa_set_experiment(ctx, 0), "variant");
    const auto dev = [&](std::size_t bytes) {
        auto* p = static_cast<std::uint8_t*>(opqc_sycl_slhdsa_malloc(ctx, bytes));
        if (!p) check(-1, "device memory");
        return p;
    };
    std::uint8_t *d_seed = dev(s.seed * count), *d_pk = dev(s.pk * count), *d_sk = dev(s.sk * count);
    std::uint8_t *d_msg = dev(MESSAGE_BYTES * count), *d_off = dev(8 * (count + 1)), *d_sig = dev(s.sig * count);
    const Bytes seeds = bench::random_bytes(s.seed * count, seed);
    Signed out{Bytes(s.pk * count), bench::random_bytes(MESSAGE_BYTES * count, seed + 1), Bytes(s.sig * count)};
    std::vector<std::uint64_t> offsets(count + 1);
    for (std::size_t i = 0; i <= count; i++) offsets[i] = MESSAGE_BYTES * i;
    check(opqc_sycl_slhdsa_memcpy(ctx, d_seed, seeds.data(), seeds.size()), "copy");
    check(opqc_sycl_slhdsa_memcpy(ctx, d_msg, out.msg.data(), out.msg.size()), "copy");
    check(opqc_sycl_slhdsa_memcpy(ctx, d_off, offsets.data(), 8 * offsets.size()), "copy");
    check(opqc_sycl_slhdsa_keypair_derand(ctx, d_pk, d_sk, d_seed, count), "keypair");
    const std::uint8_t* c = ctxstr.empty() ? nullptr : ctxstr.data();
    if (ph != 0)
        check(opqc_sycl_slhdsa_prehash_sign_derand(ctx, d_sig, d_msg, c, ctxstr.size(), ph, nullptr, d_sk, count),
              "prehash sign");
    else
        check(opqc_sycl_slhdsa_sign_derand(ctx, d_sig, d_msg, reinterpret_cast<const std::uint64_t*>(d_off), c,
                                           ctxstr.size(), nullptr, d_sk, count),
              "sign");
    check(opqc_sycl_slhdsa_memcpy(ctx, out.pk.data(), d_pk, out.pk.size()), "copy");
    check(opqc_sycl_slhdsa_memcpy(ctx, out.sig.data(), d_sig, out.sig.size()), "copy");
    for (std::uint8_t* p : {d_seed, d_pk, d_sk, d_msg, d_off, d_sig}) opqc_sycl_slhdsa_free(ctx, p);
    opqc_sycl_slhdsa_destroy(ctx);
    return out;
}

// ---------------------------------------------------------------------- check

// The cases of the check: signatures, keys and messages of `base`, one in three as signed and the others with one
// bit changed -- in a byte of every WOTS+ chain value and of every authentication-path node of every layer, of
// every FORS secret value and of a node of every FORS path, in every byte of R, of PK.seed and of PK.root, in the
// message, and in the signature's last byte
struct Cases {
    std::size_t count = 0;
    Bytes sig, pk, msg;
    std::vector<bool> changed;
};
Cases make_cases(const Set& s, const Signed& base, std::size_t base_count) {
    enum Where { SIG, PK, MSG };
    struct Change {
        Where where;
        std::size_t byte;
    };
    std::vector<Change> changes;
    for (unsigned l = 0; l < s.d; l++) {
        const std::size_t xmss = s.sig_ht + l * s.xmss_sig;
        for (unsigned c = 0; c < s.len; c++) changes.push_back({SIG, xmss + c * s.n + c % s.n});
        for (unsigned z = 0; z < s.h_prime; z++) changes.push_back({SIG, xmss + (s.len + z) * s.n + z % s.n});
    }
    for (unsigned t = 0; t < s.k; t++) {
        const std::size_t tree = s.sig_fors + t * (s.a + 1) * s.n;
        changes.push_back({SIG, tree + t % s.n});
        changes.push_back({SIG, tree + (1 + t % s.a) * s.n + t % s.n});
    }
    for (std::size_t b = 0; b < s.n; b++) changes.push_back({SIG, b});
    for (std::size_t b = 0; b < s.pk; b++) changes.push_back({PK, b});
    changes.push_back({MSG, 0});
    changes.push_back({MSG, MESSAGE_BYTES - 1});
    changes.push_back({SIG, s.sig - 1});

    Cases c;
    c.count = changes.size() + (changes.size() + 1) / 2;
    c.sig.resize(s.sig * c.count), c.pk.resize(s.pk * c.count), c.msg.resize(MESSAGE_BYTES * c.count);
    c.changed.resize(c.count);
    std::size_t next = 0;
    for (std::size_t i = 0; i < c.count; i++) {
        const std::size_t b = i % base_count;
        std::memcpy(&c.sig[i * s.sig], &base.sig[b * s.sig], s.sig);
        std::memcpy(&c.pk[i * s.pk], &base.pk[b * s.pk], s.pk);
        std::memcpy(&c.msg[i * MESSAGE_BYTES], &base.msg[b * MESSAGE_BYTES], MESSAGE_BYTES);
        if (i % 3 == 2 || next == changes.size()) continue;   // as signed
        const Change ch = changes[next++];
        std::uint8_t* at = ch.where == SIG ? &c.sig[i * s.sig] : ch.where == PK ? &c.pk[i * s.pk] : &c.msg[i * MESSAGE_BYTES];
        at[ch.byte] ^= static_cast<std::uint8_t>(1u << (i % 8));
        c.changed[i] = true;
    }
    if (next != changes.size()) check(-1, "every change placed");
    return c;
}

// The CPU library's verdicts on cases first .. first + count - 1, each under its own key or all under pk0
std::vector<std::int32_t> cpu_verdicts(const Set& s, const Cases& c, const Bytes& ctxstr, std::size_t count,
                                       const std::uint8_t* pk0) {
    std::vector<std::int32_t> v(count);
    std::atomic<std::size_t> next{0};
    std::vector<std::thread> threads;
    const unsigned workers = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    for (unsigned t = 0; t < workers; t++) {
        threads.emplace_back([&] {
            for (std::size_t i; (i = next.fetch_add(1)) < count;) {
                v[i] = s.verify(&c.sig[i * s.sig], s.sig, &c.msg[i * MESSAGE_BYTES], MESSAGE_BYTES, ctxstr.data(),
                                ctxstr.size(), pk0 ? pk0 : &c.pk[i * s.pk]) == OPENPQC_OK
                               ? 0
                               : INVALID;
            }
        });
    }
    for (auto& t : threads) t.join();
    return v;
}

unsigned failures = 0;

// Compares the verdicts of the lane's last call with the expected ones
void expect(const Lane& l, const std::vector<std::int32_t>& expected, std::size_t n, const char* what, unsigned variant,
            unsigned team, unsigned group = 0) {
    const auto got = l.verdicts(n);
    std::size_t differ = 0, first = n;
    for (std::size_t i = 0; i < n; i++) {
        if (got[i] != expected[i % expected.size()] && differ++ == 0) first = i;
    }
    if (differ == 0) return;
    failures++;
    std::fprintf(stderr, "FAIL %s: %s, variant %u, team %u, work-groups of at most %u: %zu of %zu verdicts differ, "
                         "the first at %zu (%d for %d)\n",
                 l.s.name, what, variant, team, group, differ, n, first, got[first], expected[first % expected.size()]);
}

// Every variant, with every team size, gives the CPU library's verdicts on the cases of make_cases:
//   - with work-groups as large as the device allows, and with smaller limits (37 and 128 work-items), as a device
//     with a low limit would have them;
//   - in one call, in a context with the API's default max_batch and in one with max_batch 1, where the cases
//     are repeated until a call with Verify's own launch size is three launches, the last one ragged (and the
//     variants without it, which then launch every signature alone, take the first 64 cases);
//   - in calls of 37 (small launches: the team size that the backend chooses);
//   - under one key for all (verify_one_key), where all but a few verdicts are "invalid";
//   - as pre-hash signatures (prehash_verify), against "valid" where nothing was changed and "invalid" elsewhere.
// Signing in a context gives the same bytes before and after its verifications, and the arguments that
// opqc_sycl_slhdsa_set_experiment and the testing interfaces must refuse are refused.
void check_set(const Set& s, int device) {
    const Bytes ctxstr = {'e', 'x', 'p'};
    // (not a multiple of 3: a case under the first key is then also among those left as signed)
    const std::size_t base_count = s.small ? 50 : 128, signer_batch = s.small ? 16 : 128;
    const Signed base = sign_on_device(s, base_count, signer_batch, device, ctxstr, 0, 1000 + static_cast<unsigned>(s.id));
    const Signed base_ph =
            sign_on_device(s, base_count, signer_batch, device, ctxstr, OPENPQC_PREHASH_SHA2_256, 2000 + static_cast<unsigned>(s.id));
    const Cases cases = make_cases(s, base, base_count), cases_ph = make_cases(s, base_ph, base_count);
    const auto expected = cpu_verdicts(s, cases, ctxstr, cases.count, nullptr);
    const std::size_t one_key_count = std::min<std::size_t>(cases.count, 240);
    const auto expected_one_key = cpu_verdicts(s, cases, ctxstr, one_key_count, cases.pk.data());
    std::vector<std::int32_t> expected_ph(cases_ph.count);
    std::size_t valid = 0, valid_one_key = 0;
    for (std::size_t i = 0; i < cases.count; i++) {
        expected_ph[i] = cases_ph.changed[i] ? INVALID : 0;
        valid += expected[i] == 0;
        if ((expected[i] == 0) == cases.changed[i]) check(-1, "the CPU library tells the changed cases");
    }
    for (std::size_t i = 0; i < one_key_count; i++) valid_one_key += expected_one_key[i] == 0;
    if (valid_one_key == 0 || valid_one_key == one_key_count) check(-1, "valid and invalid cases under one key");

    const unsigned teams[] = {0, 1, 2, 3, 4, 8, 16, 32, static_cast<unsigned>(s.len), 64, 128};
    std::size_t calls = 0, launches_most = 0;
    for (const std::size_t max_batch : {default_max_batch(s), std::size_t{1}}) {
        // how many cases: with max_batch 1, three of the largest launches of Verify's own size, less a few
        std::size_t total = cases.count;
        {
            Lane probe(s, max_batch, 1, device, false);
            if (!probe.ok) check(-1, "context");
            probe.variant(1, 0);
            const std::size_t own = opqc_sycl_slhdsa_verify_batch(probe.ctx);
            if (own <= max_batch) check(-1, "Verify's own launch holds more than max_batch");
            if (max_batch == 1) total = std::max(total, 3 * own - 11);
        }
        Lane l(s, max_batch, total, device, false);
        if (!l.ok) check(-1, "context and buffers");
        for (std::size_t i = 0; i < total; i += cases.count) {
            const std::size_t m = std::min(cases.count, total - i);
            l.cp(l.d_sig + i * s.sig, cases.sig.data(), m * s.sig, true);
            l.cp(l.d_pk + i * s.pk, cases.pk.data(), m * s.pk, true);
            l.cp(l.d_msg + i * MESSAGE_BYTES, cases.msg.data(), m * MESSAGE_BYTES, true);
        }
        // signatures of this context before any verification
        const std::size_t signs = std::min<std::size_t>(max_batch, 3);
        auto* d_sk = static_cast<std::uint8_t*>(opqc_sycl_slhdsa_malloc(l.ctx, s.sk * signs));
        auto* d_keys = static_cast<std::uint8_t*>(opqc_sycl_slhdsa_malloc(l.ctx, (s.pk + s.seed) * signs));
        auto* d_made = static_cast<std::uint8_t*>(opqc_sycl_slhdsa_malloc(l.ctx, s.sig * signs));
        if (!d_sk || !d_keys || !d_made) check(-1, "device memory");
        const Bytes seeds = bench::random_bytes(s.seed * signs, 77);
        Bytes before(s.sig * signs), after(s.sig * signs);
        const auto sign = [&](Bytes& out) {
            l.variant(0, 0);
            check(opqc_sycl_slhdsa_memcpy(l.ctx, d_keys + s.pk * signs, seeds.data(), seeds.size()), "copy");
            check(opqc_sycl_slhdsa_keypair_derand(l.ctx, d_keys, d_sk, d_keys + s.pk * signs, signs), "keypair");
            check(opqc_sycl_slhdsa_sign_derand(l.ctx, d_made, l.d_msg, l.offsets(), ctxstr.data(), ctxstr.size(),
                                               nullptr, d_sk, signs),
                  "sign");
            check(opqc_sycl_slhdsa_memcpy(l.ctx, out.data(), d_made, out.size()), "copy");
        };
        sign(before);

        const auto cases_for = [&](unsigned variant) {
            return max_batch == 1 && (variant & 1) == 0 ? std::min<std::size_t>(total, 64) : total;
        };
        if (opqc_sycl_slhdsa_set_experiment(l.ctx, 4) != -1 || opqc_sycl_slhdsa_set_experiment(nullptr, 0) != -1 ||
            opqc_sycl_slhdsa_testing_set_verify_team(l.ctx, 129, 0) != -1 ||
            opqc_sycl_slhdsa_testing_set_verify_team(l.ctx, 0, 257) != -1 ||
            opqc_sycl_slhdsa_testing_set_verify_team(nullptr, 0, 0) != -1 ||
            opqc_sycl_slhdsa_testing_set_initial_experiment(4) != -1)
            check(-1, "a variant, team or work-group out of range is refused");
        struct Shape {
            unsigned team, group;   // 0: the backend's choice; the device's limit
        };
        std::vector<Shape> shapes;
        for (const unsigned team : teams) shapes.push_back({team, 0});
        for (const unsigned group : {37u, 128u}) {
            if (opqc_sycl_slhdsa_testing_set_verify_team(l.ctx, 0, group) != 0) continue;   // more than the device allows
            for (const unsigned team : {0u, 3u, 16u, 128u}) shapes.push_back({team, group});
        }
        for (unsigned variant = 0; variant <= 3; variant++) {
            for (const Shape shape : shapes) {
                const unsigned team = shape.team;
                if ((team != 0 || shape.group != 0) && (variant & 2) == 0) continue;
                l.variant(variant, team, shape.group);
                const std::size_t batch = opqc_sycl_slhdsa_verify_batch(l.ctx), n = cases_for(variant);
                launches_most = std::max(launches_most, (n + batch - 1) / batch);
                check(opqc_sycl_slhdsa_verify(l.ctx, l.d_sig, l.d_msg, l.offsets(), ctxstr.data(), ctxstr.size(), l.d_pk,
                                              l.status(), n),
                      "verify");
                expect(l, expected, n, max_batch == 1 ? "one call, max_batch 1" : "one call", variant, team, shape.group);
                calls++;
                if (max_batch == 1 || team > 1 || shape.group != 0) continue;
                const std::size_t some = std::min<std::size_t>(cases.count, 300);
                for (std::size_t off = 0; off < some; off += 37) {
                    const std::size_t m = std::min<std::size_t>(37, some - off);
                    check(opqc_sycl_slhdsa_verify(l.ctx, l.d_sig + off * s.sig, l.d_msg + off * MESSAGE_BYTES,
                                                  l.offsets(), ctxstr.data(), ctxstr.size(), l.d_pk + off * s.pk,
                                                  l.status() + off, m),
                          "verify");
                }
                expect(l, expected, some, "calls of 37", variant, team);
                check(opqc_sycl_slhdsa_verify_one_key(l.ctx, l.d_sig, l.d_msg, l.offsets(), ctxstr.data(),
                                                      ctxstr.size(), l.d_pk, l.status(), one_key_count),
                      "verify under one key");
                expect(l, expected_one_key, one_key_count, "one key", variant, team);
                calls += 2;
            }
        }
        sign(after);
        if (before != after) {
            failures++;
            std::fprintf(stderr, "FAIL %s: signatures differ after the verifications (max_batch %zu)\n", s.name, max_batch);
        }
        for (std::uint8_t* p : {d_sk, d_keys, d_made}) opqc_sycl_slhdsa_free(l.ctx, p);

        // pre-hash signatures: PH(M) is the 32 bytes at msg, strided (the offsets of a launch are the backend's)
        for (std::size_t i = 0; i < total; i += cases.count) {
            const std::size_t m = std::min(cases.count, total - i);
            l.cp(l.d_sig + i * s.sig, cases_ph.sig.data(), m * s.sig, true);
            l.cp(l.d_pk + i * s.pk, cases_ph.pk.data(), m * s.pk, true);
            l.cp(l.d_msg + i * MESSAGE_BYTES, cases_ph.msg.data(), m * MESSAGE_BYTES, true);
        }
        for (unsigned variant = 0; variant <= 3; variant++) {
            l.variant(variant, 0);
            check(opqc_sycl_slhdsa_prehash_verify(l.ctx, l.d_sig, l.d_msg, ctxstr.data(), ctxstr.size(),
                                                  OPENPQC_PREHASH_SHA2_256, l.d_pk, l.status(), cases_for(variant)),
                  "prehash verify");
            expect(l, expected_ph, cases_for(variant), max_batch == 1 ? "pre-hash, max_batch 1" : "pre-hash", variant,
                   0);
            calls++;
        }
    }
    std::printf("%s: %zu cases (%zu valid), %zu calls, up to %zu launches in a call: %s\n", s.name, cases.count, valid,
                calls, launches_most, failures == 0 ? "the CPU library's verdicts" : "FAILED");
    std::fflush(stdout);
}

// ---------------------------------------------------------------------- timing

struct Row {
    std::size_t n;
    unsigned variant, team, team_used;
    std::string mode;
    std::size_t lanes, verify_batch;
    std::size_t rounds = 0;
    std::vector<double> seconds_per_call, clocks;
    unsigned temp_c = 0, mismatches = 0;
};

bool wanted(const std::string& list, const std::string& name) {
    return ("," + list + ",").find("," + name + ",") != std::string::npos;
}

unsigned mismatches = 0;   // of the whole run: the program then ends with status 1

void bench_set(const Set& s, const std::vector<std::size_t>& sizes, const std::vector<std::size_t>& variants,
               const std::vector<std::size_t>& teams, std::size_t max_batch, const std::vector<std::size_t>& lane_counts,
               int passes, int trials, unsigned cool_to_c, int device, const std::string& modes,
               const bench::GpuMonitor& mon, bool nvidia, const char* impl) {
    const std::size_t nmax = *std::max_element(sizes.begin(), sizes.end());
    const std::size_t most_lanes = *std::max_element(lane_counts.begin(), lane_counts.end());
    const bool copies = wanted(modes, "turn") || wanted(modes, "ordered");
    // distinct signatures, repeated to the largest call
    const std::size_t distinct = std::min<std::size_t>(nmax, s.small ? 2048 : 8192);
    const Signed base = sign_on_device(s, distinct, s.small ? 64 : 1024, device, {}, 0, 500 + static_cast<unsigned>(s.id));
    for (std::size_t i = 0; i < std::min<std::size_t>(distinct, 8); i++) {   // a sample by the CPU library
        if (s.verify(&base.sig[i * s.sig], s.sig, &base.msg[i * MESSAGE_BYTES], MESSAGE_BYTES, nullptr, 0,
                     &base.pk[i * s.pk]) != OPENPQC_OK)
            check(-1, "the CPU library verifies the signatures");
    }
    std::vector<std::unique_ptr<Lane>> lanes;
    for (std::size_t i = 0; i < most_lanes; i++) {
        auto lane = std::make_unique<Lane>(s, max_batch, nmax, device, copies);
        if (!lane->ok) {
            std::fprintf(stderr, "# %s: memory for %zu lanes only\n", s.name, i);
            break;
        }
        for (std::size_t off = 0; off < nmax; off += distinct) {
            const std::size_t m = std::min(distinct, nmax - off);
            lane->cp(lane->d_sig + off * s.sig, base.sig.data(), m * s.sig, true);
            lane->cp(lane->d_pk + off * s.pk, base.pk.data(), m * s.pk, true);
            lane->cp(lane->d_msg + off * MESSAGE_BYTES, base.msg.data(), m * MESSAGE_BYTES, true);
            if (copies) {
                std::memcpy(lane->h_sig + off * s.sig, base.sig.data(), m * s.sig);
                std::memcpy(lane->h_pk + off * s.pk, base.pk.data(), m * s.pk);
                std::memcpy(lane->h_msg + off * MESSAGE_BYTES, base.msg.data(), m * MESSAGE_BYTES);
            }
        }
        lanes.push_back(std::move(lane));
    }
    if (lanes.empty()) return;
    std::fprintf(stderr, "# %s: max_batch %zu, workspace %.1f MiB, %zu distinct signatures\n", s.name, max_batch,
                 static_cast<double>(opqc_sycl_slhdsa_workspace_bytes(s.id, max_batch)) / 1048576.0, distinct);

    const std::size_t bytes_in = s.sig + s.pk + MESSAGE_BYTES, bytes_out = 4;
    // The schedules of exp_overlap_sycl.cpp, each of `rounds` calls of n signatures per lane on the first L lanes
    const auto run = [&](std::size_t n, const std::string& mode, std::size_t L, std::size_t rounds) {
        const auto in = [&](const Lane& l, bool wait) {
            l.cp(l.d_pk, l.h_pk, s.pk * n, false);
            l.cp(l.d_msg, l.h_msg, MESSAGE_BYTES * n, false);
            l.cp(l.d_sig, l.h_sig, s.sig * n, wait);
        };
        const auto verify = [&](const Lane& l) {
            check(opqc_sycl_slhdsa_verify(l.ctx, l.d_sig, l.d_msg, l.offsets(), nullptr, 0, l.d_pk, l.status(), n),
                  "verify");
        };
        const auto out = [&](const Lane& l, bool wait) { l.cp(l.h_status, l.d_status, 4 * n, wait); };
        const std::size_t calls = rounds * L;
        if (mode == "ordered") {
            for (std::size_t j = 0; j < calls; j++) {
                const Lane& l = *lanes[j % L];
                in(l, true);
                verify(l);
                if (j + 1 >= L) out(*lanes[(j + 1 - L) % L], true);
            }
            for (std::size_t j = calls - (L - 1); j < calls; j++) out(*lanes[j % L], true);
        } else {
            for (std::size_t j = 0; j < calls; j++) {
                const Lane& l = *lanes[j % L];
                if (mode == "turn") in(l, false);
                verify(l);
                if (mode == "turn") out(l, false);
            }
        }
        for (std::size_t i = 0; i < L; i++) lanes[i]->sync();
    };

    std::vector<Row> rows;
    for (int pass = 0; pass < passes; pass++) {
        std::size_t r = 0;
        for (const std::size_t n : sizes) {
            for (const std::size_t variant : variants) {
                // the team sizes apply to the variants with teams; the others run once
                const std::vector<std::size_t> one = {0};
                for (const std::size_t team : (variant & 2) != 0 ? teams : one) {
                    for (const char* mode : {"kernel", "turn", "ordered"}) {
                        if (!wanted(modes, mode)) continue;
                        for (const std::size_t L : lane_counts) {
                            if (L > lanes.size() || (L > 1 && std::string(mode) == "kernel")) continue;
                            for (std::size_t i = 0; i < L; i++)
                                lanes[i]->variant(static_cast<unsigned>(variant), static_cast<unsigned>(team));
                            if (pass == 0) {
                                const std::size_t batch = opqc_sycl_slhdsa_verify_batch(lanes[0]->ctx);
                                rows.push_back({n, static_cast<unsigned>(variant), static_cast<unsigned>(team),
                                                opqc_sycl_slhdsa_verify_team(lanes[0]->ctx, std::min(n, batch)), mode, L,
                                                batch, 0, {}, {}, 0, 0});
                            }
                            Row& row = rows[r++];
                            mon.cool_down(cool_to_c);
                            double w0 = bench::now(), once = 0;
                            while (bench::now() - w0 < 0.3) {   // warm-up; the last call's time sets the rounds
                                const double t0 = bench::now();
                                run(n, mode, L, 1);
                                once = bench::now() - t0;
                            }
                            row.rounds = static_cast<std::size_t>(
                                    std::clamp(std::ceil(0.05 / std::max(once, 1e-6)), 1.0, 2000.0));
                            for (int t = 0; t < trials; t++) {
                                const double t0 = bench::now();
                                run(n, mode, L, row.rounds);
                                row.seconds_per_call.push_back((bench::now() - t0) /
                                                               (static_cast<double>(row.rounds) * static_cast<double>(L)));
                                row.clocks.push_back(nvidia ? mon.sm_clock_mhz() : 0u);
                            }
                            row.temp_c = nvidia ? mon.temperature_c() : 0u;
                            for (std::size_t i = 0; i < L; i++) {
                                const auto got = lanes[i]->verdicts(n);
                                if (std::all_of(got.begin(), got.end(), [](std::int32_t v) { return v == 0; })) continue;
                                std::fprintf(stderr, "# MISMATCH pass %d: n=%zu variant=%zu team=%zu %s, lane %zu: a "
                                                     "verdict is not \"valid\"\n",
                                             pass + 1, n, variant, team, mode, i);
                                row.mismatches++;
                                mismatches++;
                            }
                            std::fprintf(stderr, "# pass %d: n=%zu variant=%zu team=%zu %s lanes=%zu\n", pass + 1, n,
                                         variant, team, mode, L);
                        }
                    }
                }
            }
        }
    }
    for (const Row& row : rows) {
        const auto st = bench::summarize(row.seconds_per_call);
        const double per_s = static_cast<double>(row.n) / st.median;
        const bool with_copies = row.mode != "kernel";
        std::printf("%s,%d,verify,%s,%u,%u,%u,%zu,%zu,%zu,%zu,%zu,%.9g,%.9g,%.9g,%.6g,%zu,%zu,%.3f,%.0f,%u,%u\n", impl,
                    s.id, row.mode.c_str(), row.variant, row.team, row.team_used, max_batch, row.verify_batch, row.lanes,
                    row.rounds, row.n, st.median, st.p10, st.p90, per_s, with_copies ? bytes_in : 0,
                    with_copies ? bytes_out : 0,
                    with_copies ? per_s * static_cast<double>(bytes_in + bytes_out) / 1e9 : 0.0,
                    bench::summarize(row.clocks).median, row.temp_c, row.mismatches);
    }
    std::fflush(stdout);
}

const Set* find_set(std::size_t id) {
    for (const Set& s : all_sets)
        if (static_cast<std::size_t>(s.id) == id) return &s;
    return nullptr;
}

// Whether this build's backend holds the set (OPENPQC_SLHDSA_SYCL_SETS)
bool built(const Set& s) { return opqc_sycl_slhdsa_workspace_bytes(s.id, 1) != 0; }

} // namespace

int main(int argc, char** argv) {
    if (opqc_sycl_device_count() == 0) {
        std::fprintf(stderr, "no SYCL device\n");
        return 77;
    }
    opqc_sycl_slhdsa_testing_set_any_device(1);
    if (argc > 1 && std::string(argv[1]) == "check") {
        const std::string wanted_sets = argc > 2 ? argv[2] : "all";
        const int device = argc > 3 ? std::atoi(argv[3]) : -1;
        unsigned checked = 0;
        for (const Set& s : all_sets) {
            if (wanted_sets != "all" && !wanted(wanted_sets, std::to_string(s.id))) continue;
            if (!built(s)) {
                std::fprintf(stderr, "# %s is not in this build\n", s.name);
                continue;
            }
            check_set(s, device);
            checked++;
        }
        if (checked == 0) return 77;
        std::printf("%u parameter sets: %s\n", checked, failures == 0 ? "PASS" : "FAIL");
        return failures == 0 ? 0 : 1;
    }
    const Set* s = find_set(argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 3);
    const auto sizes = bench::parse_list(argc > 2 ? argv[2] : "64,512,4096");
    const auto variants = bench::parse_list(argc > 3 ? argv[3] : "0,3");
    const auto teams = bench::parse_list(argc > 4 ? argv[4] : "0");
    std::size_t max_batch = argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 0;
    const auto lane_counts = bench::parse_list(argc > 6 ? argv[6] : "1");
    const int passes = argc > 7 ? std::atoi(argv[7]) : 2;
    const int trials = argc > 8 ? std::atoi(argv[8]) : 5;
    const unsigned cool_to_c = argc > 9 ? static_cast<unsigned>(std::atoi(argv[9])) : 0;
    const int device = argc > 10 ? std::atoi(argv[10]) : -1;
    const std::string modes = argc > 11 ? argv[11] : "kernel,turn,ordered";
    const bool bad_list = sizes.empty() || variants.empty() || teams.empty() || lane_counts.empty() ||
                          *std::max_element(variants.begin(), variants.end()) > 3 ||
                          *std::max_element(teams.begin(), teams.end()) > 128 ||
                          *std::min_element(sizes.begin(), sizes.end()) == 0 ||
                          *std::min_element(lane_counts.begin(), lane_counts.end()) == 0;
    if (!s || bad_list || passes < 1 || trials < 1) {
        std::fprintf(stderr, "usage: see the head of bench/gpu/exp_slhdsa_verify_sycl.cpp\n");
        return 2;
    }
    if (!built(*s)) {
        std::fprintf(stderr, "%s is not in this build\n", s->name);
        return 77;
    }
    if (max_batch == 0) max_batch = default_max_batch(*s);
    bench::GpuMonitor mon;
    std::string impl = std::string("openpqc-sycl-") + opqc_sycl_implementation();
    for (auto& ch : impl) ch = ch == '+' ? 'p' : static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    bool nvidia = false;
    {
        opqc_sycl_slhdsa* probe = nullptr;
        check(opqc_sycl_slhdsa_create(&probe, s->id, 1, device), "context creation");
        const std::string name = opqc_sycl_slhdsa_device_name(probe);
        nvidia = name.find("NVIDIA") != std::string::npos;
        std::fprintf(stderr, "# %s on %s (device class: %s)\n", opqc_sycl_implementation(), name.c_str(),
                     opqc_sycl_device_class(device));
        opqc_sycl_slhdsa_destroy(probe);
    }
    std::printf("impl,set,op,mode,variant,team,team_used,max_batch,verify_batch,lanes,rounds,batch,median_s,p10_s,p90_s,"
                "ops_per_s,bytes_in,bytes_out,bus_gb_s,sm_mhz,temp_c,mismatches\n");
    bench_set(*s, sizes, variants, teams, max_batch, lane_counts, passes, trials, nvidia ? cool_to_c : 0, device, modes,
              mon, nvidia, impl.c_str());
    if (mismatches > 0) std::fprintf(stderr, "%u rows left verdicts that are not \"valid\"\n", mismatches);
    return mismatches > 0 ? 1 : 0;
}
