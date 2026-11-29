// Copyright (c) The OpenPQC project authors
// SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
//
// exp_mldsa_launch_sycl.cpp  --  experiment: ML-DSA with the launch variant of the SYCL backend (stages that
// need nothing of each other in one launch), and with the copies of one context under the kernels of another
// (built with OPENPQC_PERF_EXPERIMENTS)
//
// usage: exp_mldsa_launch_sycl [level=65] [batches=1,32,512,4096,32768] [passes=2] [trials=7] [cool_to_c=0]
//                              [device=-1] [ops=keygen,sign,verify] [variants=0,1] [lanes=1]
//                              [modes=kernel]
//    or: exp_mldsa_launch_sycl check [n=4096] [device=-1]
// Variants: opqc_sycl_mldsa_set_experiment (0: the library's launches), on any device: the program tells the
// backend to take them where they were not measured too (opqc_sycl_mldsa_testing_set_any_device), since measuring
// them there is what it is for (bench/measure_variants.py). A lane is a context of its own with its
// buffers; the modes are those of exp_overlap_sycl.cpp (kernel: no copies; turn and ordered: every call with its
// copies from and to page-locked host memory). Signing waits for every round, so its calls do not overlap from
// one thread: sign runs on one lane only. Prints CSV; a row whose results are not the expected ones is reported
// and counted. check: see same_bytes.
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "../../src/ML/DSA/sycl/openpqc_mldsa_sycl.h"
#include "../bench_common.hpp"

namespace {

using Bytes = std::vector<std::uint8_t>;

constexpr std::size_t MESSAGE_BYTES = 64;

struct Sizes {
    std::size_t pk, sk, sig;
    unsigned k, omega;
};
Sizes sizes_of(int level) {   // FIPS 204, Tables 1 and 2
    return level == 44   ? Sizes{1312, 2560, 2420, 4, 80}
           : level == 65 ? Sizes{1952, 4032, 3309, 6, 55}
                         : Sizes{2592, 4896, 4627, 8, 75};
}

void check(int rc, const char* what) {
    if (rc != 0) {
        std::fprintf(stderr, "%s failed (%d)\n", what, rc);
        std::exit(1);
    }
}

// A context with device buffers and, if asked, page-locked host buffers for n operations
struct Lane {
    opqc_sycl_mldsa* ctx = nullptr;
    std::vector<void*> owned;
    Sizes s;
    std::size_t n;
    std::uint8_t *d_xi, *d_rnd, *d_msg, *d_off, *d_mu, *d_pk, *d_sk, *d_sig, *d_status;
    std::uint8_t *h_xi = nullptr, *h_rnd = nullptr, *h_msg = nullptr, *h_pk = nullptr, *h_sk = nullptr,
                 *h_sig = nullptr, *h_status = nullptr;
    bool ok = false;

    Lane(int level, std::size_t max_batch, std::size_t count, int device, bool host) : s(sizes_of(level)), n(count) {
        if (opqc_sycl_mldsa_create(&ctx, level, max_batch, device) != 0) {
            ctx = nullptr;
            return;
        }
        const auto dev = [&](std::size_t bytes) { return take(opqc_sycl_mldsa_malloc(ctx, bytes)); };
        const auto pinned = [&](std::size_t bytes) { return take(opqc_sycl_mldsa_malloc_host(ctx, bytes)); };
        d_xi = dev(32 * n), d_rnd = dev(32 * n), d_msg = dev(MESSAGE_BYTES * n), d_off = dev(8 * (n + 1));
        d_mu = dev(64 * n), d_pk = dev(s.pk * n), d_sk = dev(s.sk * n), d_sig = dev(s.sig * n), d_status = dev(4 * n);
        h_status = pinned(4 * n);
        if (host) {
            h_xi = pinned(32 * n), h_rnd = pinned(32 * n), h_msg = pinned(MESSAGE_BYTES * n);
            h_pk = pinned(s.pk * n), h_sk = pinned(s.sk * n), h_sig = pinned(s.sig * n);
        }
        ok = std::none_of(owned.begin(), owned.end(), [](void* p) { return p == nullptr; });
        if (!ok) return;
        std::vector<std::uint64_t> offsets(n + 1);
        for (std::size_t i = 0; i <= n; i++) offsets[i] = MESSAGE_BYTES * i;
        cp(d_off, offsets.data(), 8 * offsets.size(), true);
    }
    ~Lane() {
        for (void* p : owned) opqc_sycl_mldsa_free(ctx, p);
        opqc_sycl_mldsa_destroy(ctx);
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
        check(wait ? opqc_sycl_mldsa_memcpy(ctx, dst, src, bytes) : opqc_sycl_mldsa_memcpy_async(ctx, dst, src, bytes),
              "copy");
    }
    void up(void* dst, const Bytes& src) const { cp(dst, src.data(), src.size(), true); }
    Bytes down(const void* src, std::size_t bytes) const {
        Bytes v(bytes);
        cp(v.data(), src, bytes, true);
        return v;
    }
    void sync() const { check(opqc_sycl_mldsa_sync(ctx), "sync"); }
    void variant(unsigned v, unsigned ball_bytes = 0) const {
        check(opqc_sycl_mldsa_set_experiment(ctx, v), "variant");
        check(opqc_sycl_mldsa_testing_set_ball_bytes(ctx, ball_bytes), "SampleInBall's bytes");
    }
};

// ---------------------------------------------------------------------- check

// One change to the hints y of a signature (its last omega + k bytes: the indices of the hints of polynomial 0,
// 1, ..., zeros up to omega bytes, then the number of indices up to and with each polynomial; FIPS 204,
// Algorithm 20), which HintBitUnpack must refuse or which encodes another h. Kinds 0, 1 and 5 keep the counts;
// 0 and 1 encode the same h in a form that Algorithm 21 refuses (lines 8-9 and 16-17), so a verification that
// left a check out would accept them. false: the signature has no place for the change.
bool change_hints(std::uint8_t* y, unsigned k, unsigned omega, unsigned kind, std::uint64_t pick) {
    const unsigned total = y[omega + k - 1];
    const auto two_in_one = [&](unsigned& first) {   // a polynomial with two indices or more: its first position
        for (unsigned t = 0; t < k; t++) {
            const unsigned i = static_cast<unsigned>((pick + t) % k);
            first = i == 0 ? 0u : y[omega + i - 1];
            if (y[omega + i] >= first + 2) return true;
        }
        return false;
    };
    unsigned first = 0;
    switch (kind) {
    case 0:   // a nonzero byte after the last index
        if (total >= omega) return false;
        y[total + pick % (omega - total)] = static_cast<std::uint8_t>(1 + (pick >> 8) % 255);
        return true;
    case 1:   // two neighbours of one polynomial in the other order
        if (!two_in_one(first)) return false;
        std::swap(y[first], y[first + 1]);
        return true;
    case 2:   // a count one more or one less (255 for 0 - 1)
        y[omega + pick % k] = static_cast<std::uint8_t>(y[omega + pick % k] + ((pick >> 8) % 2 != 0 ? 1 : 255));
        return true;
    case 3: {   // another index
        if (total == 0) return false;
        const unsigned at = static_cast<unsigned>(pick % total);
        const auto v = static_cast<std::uint8_t>(pick >> 8);
        y[at] = v == y[at] ? static_cast<std::uint8_t>(v ^ 1) : v;
        return true;
    }
    case 4:   // more indices than omega
        y[omega + k - 1] = static_cast<std::uint8_t>(omega + 1 + pick % (255 - omega));
        return true;
    default:   // an index equal to the one before it
        if (!two_in_one(first)) return false;
        y[first + 1] = y[first];
        return true;
    }
}

// Every variant against the library's kernels, byte for byte: n operations of `level` in launches of at most
// max_batch -- keys from seeds; signatures with a context string, under a key each, under one key and of given
// mu, with a malformed secret key among them (operation 3: a code of s1 outside [-eta, eta], which signing
// refuses); and the verdicts of the three verifications on those signatures, with one bit changed in c~ (5) and
// in z (7), the hints' last count changed (9), and the hints of every other signature from 13 on changed by
// change_hints, the six kinds in turn. The variants with c sampled in step (2, 3) also with 1, 40 and 64 bytes
// of H's output for it, after which many or all of the signatures take the scheme's function instead.
bool same_bytes(int level, std::size_t n, std::size_t max_batch, int device) {
    const Sizes s = sizes_of(level);
    const Bytes ctxstr = {'e', 'x', 'p', 0, 255};
    Lane l(level, max_batch, n, device, false);
    if (!l.ok) check(-1, "context and buffers");
    std::uint8_t* d_sig1 = l.take(opqc_sycl_mldsa_malloc(l.ctx, s.sig * n));   // under one key
    std::uint8_t* d_sigm = l.take(opqc_sycl_mldsa_malloc(l.ctx, s.sig * n));   // of mu
    std::uint8_t* d_out = l.take(opqc_sycl_mldsa_malloc(l.ctx, std::max(s.sig, s.pk + s.sk) * n));
    if (!d_sig1 || !d_sigm || !d_out) check(-1, "device memory");
    l.up(l.d_xi, bench::random_bytes(32 * n, 21));
    l.up(l.d_rnd, bench::random_bytes(32 * n, 22));
    l.up(l.d_msg, bench::random_bytes(MESSAGE_BYTES * n, 23));
    l.up(l.d_mu, bench::random_bytes(64 * n, 24));

    // the inputs, from the library's launches: keys, one of them made malformed, and three kinds of signatures
    l.variant(0);
    check(opqc_sycl_mldsa_keypair_derand(l.ctx, l.d_pk, l.d_sk, l.d_xi, n), "keygen");
    if (n > 3) {
        Bytes sk = l.down(l.d_sk, s.sk * n);
        sk[3 * s.sk + 128] = 0xFF;   // the first codes of s1 (sk = rho || K || tr || s1 ...): above 2 eta
        l.up(l.d_sk, sk);
    }
    const auto sign_all = [&](std::uint8_t* sig, std::uint8_t* sig1, std::uint8_t* sigm) {
        Bytes st;
        check(opqc_sycl_mldsa_sign_derand(l.ctx, sig, l.d_msg, l.offsets(), ctxstr.data(), ctxstr.size(), l.d_rnd,
                                          l.d_sk, l.status(), n),
              "sign");
        st = l.down(l.d_status, 4 * n);
        check(opqc_sycl_mldsa_sign_one_key_derand(l.ctx, sig1, l.d_msg, l.offsets(), ctxstr.data(), ctxstr.size(),
                                                  l.d_rnd, l.d_sk, l.status(), n),
              "sign under one key");
        const Bytes st1 = l.down(l.d_status, 4 * n);
        check(opqc_sycl_mldsa_sign_mu_derand(l.ctx, sigm, l.d_mu, l.d_rnd, l.d_sk, l.status(), n), "sign mu");
        const Bytes stm = l.down(l.d_status, 4 * n);
        st.insert(st.end(), st1.begin(), st1.end());
        st.insert(st.end(), stm.begin(), stm.end());
        return st;
    };
    const Bytes sign_status = sign_all(l.d_sig, d_sig1, d_sigm);
    const Bytes sig_valid = l.down(l.d_sig, s.sig * n);
    Bytes sig = sig_valid, sig1 = l.down(d_sig1, s.sig * n), sigm = l.down(d_sigm, s.sig * n);
    std::vector<std::vector<bool>> changed(3, std::vector<bool>(n, false));   // of sig, sig1 and sigm
    std::size_t hints_changed = 0;
    for (unsigned which = 0; which < 3; which++) {
        Bytes& v = *std::array<Bytes*, 3>{&sig, &sig1, &sigm}[which];
        if (n > 5) v[5 * s.sig] ^= 0x01;                // c~
        if (n > 7) v[7 * s.sig + s.sig / 2] ^= 0x40;    // z
        if (n > 9) v[9 * s.sig + s.sig - 1] ^= 0x7F;    // the hints' last count
        for (const std::size_t i : {std::size_t{5}, std::size_t{7}, std::size_t{9}}) {
            if (i < n) changed[which][i] = true;
        }
        for (std::size_t i = 13; i < n; i += 2) {
            const std::uint64_t pick = (i * 0x9E3779B97F4A7C15u + which) >> 20;
            changed[which][i] = change_hints(&v[(i + 1) * s.sig - (s.omega + s.k)], s.k, s.omega,
                                             static_cast<unsigned>(i / 2 % 6), pick);
            hints_changed += changed[which][i] ? 1 : 0;
        }
    }
    l.up(l.d_sig, sig);
    l.up(d_sig1, sig1);
    l.up(d_sigm, sigm);

    struct Results {
        Bytes pk, sk, sig, sig1, sigm, sign_status, verdicts, verdicts1, verdictsm;
        bool operator==(const Results&) const = default;
    };
    std::uint8_t* d_new = l.take(opqc_sycl_mldsa_malloc(l.ctx, 3 * s.sig * n));
    if (!d_new) check(-1, "device memory");
    const auto run = [&](unsigned v, unsigned ball_bytes = 0) {
        Results r;
        l.variant(v, ball_bytes);
        check(opqc_sycl_mldsa_keypair_derand(l.ctx, d_out, d_out + s.pk * n, l.d_xi, n), "keygen");
        r.pk = l.down(d_out, s.pk * n), r.sk = l.down(d_out + s.pk * n, s.sk * n);
        r.sign_status = sign_all(d_new, d_new + s.sig * n, d_new + 2 * s.sig * n);
        r.sig = l.down(d_new, s.sig * n), r.sig1 = l.down(d_new + s.sig * n, s.sig * n);
        r.sigm = l.down(d_new + 2 * s.sig * n, s.sig * n);
        check(opqc_sycl_mldsa_verify(l.ctx, l.d_sig, l.d_msg, l.offsets(), ctxstr.data(), ctxstr.size(), l.d_pk,
                                     l.status(), n),
              "verify");
        r.verdicts = l.down(l.d_status, 4 * n);
        check(opqc_sycl_mldsa_verify_one_key(l.ctx, d_sig1, l.d_msg, l.offsets(), ctxstr.data(), ctxstr.size(), l.d_pk,
                                             l.status(), n),
              "verify under one key");
        r.verdicts1 = l.down(l.d_status, 4 * n);
        check(opqc_sycl_mldsa_verify_mu(l.ctx, d_sigm, l.d_mu, l.d_pk, l.status(), n), "verify mu");
        r.verdictsm = l.down(l.d_status, 4 * n);
        return r;
    };
    const Results library = run(0);
    // the special cases are what they are meant to be, and the library's signatures are the inputs made above
    const auto st = [](const Bytes& v, std::size_t i) {
        std::int32_t x;
        std::memcpy(&x, v.data() + 4 * i, 4);
        return x;
    };
    bool ok = library.sig == sig_valid && library.sign_status == sign_status;
    for (std::size_t i = 0; i < n; i++) {
        ok = ok && (st(library.sign_status, i) == 0) == (i != 3);               // a key each: the malformed one
        ok = ok && st(library.sign_status, n + i) == 0;                         // one key: key 0
        ok = ok && (st(library.sign_status, 2 * n + i) == 0) == (i != 3);
        ok = ok && (st(library.verdicts, i) == 0) == (!changed[0][i] && i != 3);   // 3: the all-zero signature
        ok = ok && (st(library.verdicts1, i) == 0) == !changed[1][i];
        ok = ok && (st(library.verdictsm, i) == 0) == (!changed[2][i] && i != 3);
    }
    if (n > 200 && hints_changed < n) ok = false;   // 3 n / 2 at most: most signatures have a place for their change
    if (!ok) std::fprintf(stderr, "ML-DSA-%d, n = %zu: the library's results are not the expected ones\n", level, n);
    for (unsigned v = 1; v <= 3; v++) {
        for (const unsigned ball_bytes : {0u, 1u, 40u, 64u}) {
            if (ball_bytes != 0 && (v & 2) == 0) continue;   // variant 1 samples c with the scheme's function
            if (run(v, ball_bytes) == library) continue;
            std::fprintf(stderr, "ML-DSA-%d, n = %zu, launches of %zu: variant %u (%u bytes for c) differs\n", level,
                         n, max_batch, v, ball_bytes);
            ok = false;
        }
    }
    return ok;
}

// ---------------------------------------------------------------------- timing

struct Row {
    std::string op, mode;
    unsigned variant;
    std::size_t lanes, batch, rounds;
    std::vector<double> seconds, clocks;
    unsigned temp_c, mismatches;
};

bool wanted(const std::string& list, const std::string& name) {
    return ("," + list + ",").find("," + name + ",") != std::string::npos;
}

unsigned mismatches = 0;   // of the whole run: the program then ends with status 1

void bench_batch(int level, std::size_t n, const std::vector<std::size_t>& variants,
                 const std::vector<std::size_t>& lane_counts, int passes, int trials, unsigned cool_to_c, int device,
                 const std::string& ops_wanted, const std::string& modes, const bench::GpuMonitor& mon, bool nvidia,
                 const char* impl) {
    const Sizes s = sizes_of(level);
    const bool copies = wanted(modes, "turn") || wanted(modes, "ordered");
    const std::size_t most_lanes = *std::max_element(lane_counts.begin(), lane_counts.end());
    std::vector<std::unique_ptr<Lane>> lanes;
    const Bytes xi = bench::random_bytes(32 * n, 31), rnd = bench::random_bytes(32 * n, 32),
                msg = bench::random_bytes(MESSAGE_BYTES * n, 33);
    for (std::size_t i = 0; i < most_lanes; i++) {
        auto lane = std::make_unique<Lane>(level, n, n, device, copies);
        if (!lane->ok) {
            std::fprintf(stderr, "# batch %zu: memory for %zu lanes only\n", n, i);
            break;
        }
        const Lane& l = *lane;
        l.variant(0);
        l.up(l.d_xi, xi);
        l.up(l.d_rnd, rnd);
        l.up(l.d_msg, msg);
        check(opqc_sycl_mldsa_keypair_derand(l.ctx, l.d_pk, l.d_sk, l.d_xi, n), "keygen");
        check(opqc_sycl_mldsa_sign_derand(l.ctx, l.d_sig, l.d_msg, l.offsets(), nullptr, 0, l.d_rnd, l.d_sk, l.status(),
                                          n),
              "sign");
        if (copies) {
            std::memcpy(l.h_xi, xi.data(), xi.size());
            std::memcpy(l.h_rnd, rnd.data(), rnd.size());
            std::memcpy(l.h_msg, msg.data(), msg.size());
            l.cp(l.h_pk, l.d_pk, s.pk * n, true);
            l.cp(l.h_sk, l.d_sk, s.sk * n, true);
            l.cp(l.h_sig, l.d_sig, s.sig * n, true);
        }
        lanes.push_back(std::move(lane));
    }
    if (lanes.empty()) return;
    const Bytes ref_pk = lanes[0]->down(lanes[0]->d_pk, s.pk * n), ref_sig = lanes[0]->down(lanes[0]->d_sig, s.sig * n);

    struct Op {
        std::string name;
        std::function<void(const Lane&, bool)> in;
        std::function<void(const Lane&)> run;
        std::function<void(const Lane&, bool)> out;
        std::size_t bytes_in, bytes_out;
        std::function<bool(const Lane&)> same;   // what the call left on the device is the expected result
    };
    const auto zero_status = [&](const Lane& l) {
        const Bytes st = l.down(l.d_status, 4 * n);
        return std::all_of(st.begin(), st.end(), [](std::uint8_t b) { return b == 0; });
    };
    const std::vector<Op> ops = {
            {"keygen", [&](const Lane& l, bool w) { l.cp(l.d_xi, l.h_xi, 32 * n, w); },
             [&](const Lane& l) { check(opqc_sycl_mldsa_keypair_derand(l.ctx, l.d_pk, l.d_sk, l.d_xi, n), "keygen"); },
             [&](const Lane& l, bool w) {
                 l.cp(l.h_pk, l.d_pk, s.pk * n, false);
                 l.cp(l.h_sk, l.d_sk, s.sk * n, w);
             },
             32, s.pk + s.sk, [&](const Lane& l) { return l.down(l.d_pk, s.pk * n) == ref_pk; }},
            {"sign",
             [&](const Lane& l, bool w) {
                 l.cp(l.d_sk, l.h_sk, s.sk * n, false);
                 l.cp(l.d_rnd, l.h_rnd, 32 * n, false);
                 l.cp(l.d_msg, l.h_msg, MESSAGE_BYTES * n, w);
             },
             [&](const Lane& l) {
                 check(opqc_sycl_mldsa_sign_derand(l.ctx, l.d_sig, l.d_msg, l.offsets(), nullptr, 0, l.d_rnd, l.d_sk,
                                                   l.status(), n),
                       "sign");
             },
             [&](const Lane& l, bool w) { l.cp(l.h_sig, l.d_sig, s.sig * n, w); }, s.sk + 32 + MESSAGE_BYTES, s.sig,
             [&](const Lane& l) { return l.down(l.d_sig, s.sig * n) == ref_sig && zero_status(l); }},
            {"verify",
             [&](const Lane& l, bool w) {
                 l.cp(l.d_pk, l.h_pk, s.pk * n, false);
                 l.cp(l.d_msg, l.h_msg, MESSAGE_BYTES * n, false);
                 l.cp(l.d_sig, l.h_sig, s.sig * n, w);
             },
             [&](const Lane& l) {
                 check(opqc_sycl_mldsa_verify(l.ctx, l.d_sig, l.d_msg, l.offsets(), nullptr, 0, l.d_pk, l.status(), n),
                       "verify");
             },
             [&](const Lane& l, bool w) { l.cp(l.h_status, l.d_status, 4 * n, w); }, s.sig + s.pk + MESSAGE_BYTES, 4,
             zero_status},
    };
    // The schedules of exp_overlap_sycl.cpp, each of `rounds` calls per lane on the first L lanes
    const auto run = [&](const Op& op, const std::string& mode, std::size_t L, std::size_t rounds) {
        const std::size_t calls = rounds * L;
        if (mode == "ordered") {
            for (std::size_t j = 0; j < calls; j++) {
                const Lane& l = *lanes[j % L];
                op.in(l, true);
                op.run(l);
                if (j + 1 >= L) op.out(*lanes[(j + 1 - L) % L], true);
            }
            for (std::size_t j = calls - (L - 1); j < calls; j++) op.out(*lanes[j % L], true);
        } else {
            for (std::size_t j = 0; j < calls; j++) {
                const Lane& l = *lanes[j % L];
                if (mode == "turn") op.in(l, false);
                op.run(l);
                if (mode == "turn") op.out(l, false);
            }
        }
        for (std::size_t i = 0; i < L; i++) lanes[i]->sync();
    };

    std::vector<Row> rows;
    for (int pass = 0; pass < passes; pass++) {
        std::size_t r = 0;
        for (const Op& op : ops) {
            if (!wanted(ops_wanted, op.name)) continue;
            for (const std::size_t v : variants) {
                for (const char* mode : {"kernel", "turn", "ordered"}) {
                    if (!wanted(modes, mode)) continue;
                    for (const std::size_t L : lane_counts) {
                        const bool alone = std::string(mode) == "kernel" || op.name == "sign";   // one lane only
                        if (L > lanes.size() || (L > 1 && alone)) continue;
                        if (pass == 0) rows.push_back({op.name, mode, static_cast<unsigned>(v), L, n, 0, {}, {}, 0, 0});
                        Row& row = rows[r++];
                        for (std::size_t i = 0; i < L; i++) lanes[i]->variant(row.variant);
                        mon.cool_down(cool_to_c);
                        double w0 = bench::now(), once = 0;
                        while (bench::now() - w0 < 0.3) {   // warm-up; the last call's time sets the rounds
                            const double t0 = bench::now();
                            run(op, mode, L, 1);
                            once = bench::now() - t0;
                        }
                        row.rounds = static_cast<std::size_t>(
                                std::clamp(std::ceil(0.05 / std::max(once, 1e-6)), 1.0, 2000.0));
                        for (int t = 0; t < trials; t++) {
                            const double t0 = bench::now();
                            run(op, mode, L, row.rounds);
                            row.seconds.push_back((bench::now() - t0) /
                                                  (static_cast<double>(row.rounds) * static_cast<double>(L)));
                            row.clocks.push_back(nvidia ? mon.sm_clock_mhz() : 0u);
                        }
                        row.temp_c = nvidia ? mon.temperature_c() : 0u;
                        for (std::size_t i = 0; i < L; i++) {
                            if (op.same(*lanes[i])) continue;
                            std::fprintf(stderr, "# MISMATCH pass %d: %s variant %u %s, batch %zu, lane %zu\n",
                                         pass + 1, op.name.c_str(), row.variant, mode, n, i);
                            row.mismatches++;
                            mismatches++;
                        }
                        std::fprintf(stderr, "# pass %d: %s variant=%u %s lanes=%zu batch=%zu\n", pass + 1,
                                     op.name.c_str(), row.variant, mode, L, n);
                    }
                }
            }
        }
    }
    for (const Row& row : rows) {
        const auto st = bench::summarize(row.seconds);
        const Op& op = *std::find_if(ops.begin(), ops.end(), [&](const Op& o) { return o.name == row.op; });
        const double per_s = static_cast<double>(n) / st.median;
        const bool with_copies = row.mode != "kernel";
        std::printf("%s,%d,%s,%s,%u,%zu,%zu,%zu,%.9g,%.9g,%.9g,%.6g,%zu,%zu,%.3f,%.0f,%u,%u\n", impl, level,
                    row.op.c_str(), row.mode.c_str(), row.variant, row.lanes, row.rounds, row.batch, st.median, st.p10,
                    st.p90, per_s, with_copies ? op.bytes_in : 0, with_copies ? op.bytes_out : 0,
                    with_copies ? per_s * static_cast<double>(op.bytes_in + op.bytes_out) / 1e9 : 0.0,
                    bench::summarize(row.clocks).median, row.temp_c, row.mismatches);
    }
    std::fflush(stdout);
}

} // namespace

int main(int argc, char** argv) {
    if (opqc_sycl_device_count() == 0) {
        std::fprintf(stderr, "no SYCL device\n");
        return 77;
    }
    opqc_sycl_mldsa_testing_set_any_device(1);
    if (argc > 1 && std::strcmp(argv[1], "check") == 0) {
        const std::size_t n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 4096;
        const int device = argc > 3 ? std::atoi(argv[3]) : -1;
        bool all = true;
        for (const int level : {44, 65, 87}) {
            // launches below and at the sizes from which the in-step kernels are taken (4 and 48 work-items), and
            // on both sides of the size up to which launches are shared (16 operations per compute unit)
            for (const auto& [ops, launch] : std::vector<std::pair<std::size_t, std::size_t>>{
                         {n, n}, {1, 1}, {3, 3}, {4, 4}, {11, 11}, {47, 47}, {48, 48}, {131, 131}, {1000, 37}}) {
                const bool same = same_bytes(level, ops, launch, device);
                std::printf("ML-DSA-%d, %zu operations in launches of %zu: %s\n", level, ops, launch,
                            same ? "variants 1 to 3 give the library's bytes" : "DIFFERENT");
                std::fflush(stdout);
                all = all && same;
            }
        }
        return all ? 0 : 1;
    }
    const int level = argc > 1 ? std::atoi(argv[1]) : 65;
    const auto batches = bench::parse_list(argc > 2 ? argv[2] : "1,32,512,4096,32768");
    const int passes = argc > 3 ? std::atoi(argv[3]) : 2;
    const int trials = argc > 4 ? std::atoi(argv[4]) : 7;
    const unsigned cool_to_c = argc > 5 ? static_cast<unsigned>(std::atoi(argv[5])) : 0;
    const int device = argc > 6 ? std::atoi(argv[6]) : -1;
    const std::string ops = argc > 7 ? argv[7] : "keygen,sign,verify";
    const auto variants = bench::parse_list(argc > 8 ? argv[8] : "0,1");
    const auto lane_counts = bench::parse_list(argc > 9 ? argv[9] : "1");
    const std::string modes = argc > 10 ? argv[10] : "kernel";
    if ((level != 44 && level != 65 && level != 87) || passes < 1 || trials < 1 || batches.empty() ||
        variants.empty() || lane_counts.empty() || *std::min_element(batches.begin(), batches.end()) == 0 ||
        *std::min_element(lane_counts.begin(), lane_counts.end()) == 0) {
        std::fprintf(stderr, "usage: see the head of bench/gpu/exp_mldsa_launch_sycl.cpp\n");
        return 2;
    }
    bench::GpuMonitor mon;
    std::string impl = std::string("openpqc-sycl-") + opqc_sycl_implementation();
    for (auto& ch : impl) ch = ch == '+' ? 'p' : static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    bool nvidia = false;
    {
        opqc_sycl_mldsa* probe = nullptr;
        check(opqc_sycl_mldsa_create(&probe, level, 1, device), "context creation");
        const std::string name = opqc_sycl_mldsa_device_name(probe);
        nvidia = name.find("NVIDIA") != std::string::npos;
        std::fprintf(stderr, "# %s on %s (device class: %s)\n", opqc_sycl_implementation(), name.c_str(),
                     opqc_sycl_device_class(device));
        opqc_sycl_mldsa_destroy(probe);
    }
    std::printf("impl,level,op,mode,variant,lanes,rounds,batch,median_s,p10_s,p90_s,ops_per_s,bytes_in,bytes_out,"
                "bus_gb_s,sm_mhz,temp_c,mismatches\n");
    for (const std::size_t n : batches)
        bench_batch(level, n, variants, lane_counts, passes, trials, nvidia ? cool_to_c : 0, device, ops, modes, mon,
                    nvidia, impl.c_str());
    if (mismatches > 0) std::fprintf(stderr, "%u rows left results that are not the expected ones\n", mismatches);
    return mismatches > 0 ? 1 : 0;
}
