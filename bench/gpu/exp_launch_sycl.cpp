// Copyright (c) The OpenPQC project authors
// SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
//
// exp_launch_sycl.cpp  --  experiment: the same n operations through the GPU API (openpqc/sycl.h) on contexts
// with different launch sizes (max_batch), for any parameter set (built with OPENPQC_PERF_EXPERIMENTS)
//
// usage: exp_launch_sycl [alg=ML-DSA-65] [n=8192] [launches=0,8192] [passes=2] [trials=5] [cool_to_c=0]
//                        [device=-1] [rows=all] [max_attempts=0] [fill=0]
// launches: the max_batch of each context, 0 for the API's default. rows: keygen, keygen_seed, encaps, decaps,
// sign (deterministic), sign_hedged, verify. Buffers stay in device memory. Prints CSV; deterministic signatures
// and shared secrets must be the same bytes on every context, and every status entry OPENPQC_OK.
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "../bench_common.hpp"
#include "openpqc/common.h"
#include "openpqc/kem.h"
#include "openpqc/sig.h"
#include "openpqc/sycl.h"
#include "openpqc/sycl_experimental.h"

namespace {

constexpr std::size_t MESSAGE_BYTES = 32;

void check(openpqc_status rc, const char* what) {
    if (rc != OPENPQC_OK) {
        std::fprintf(stderr, "%s failed: %s (%d)\n", what, openpqc_status_string(rc), static_cast<int>(rc));
        std::exit(1);
    }
}

// One context of the experiment with its device buffers for n operations
struct Lane {
    openpqc_gpu* gpu = nullptr;
    std::size_t max_batch = 0;
    std::uint8_t *pk, *sk, *pk2, *sk2, *seeds, *ct, *ct2, *ss, *ss2, *sig, *sig2, *msg;
    std::int32_t* status;

    Lane(openpqc_alg alg, const openpqc_alg_info& a, std::size_t n, std::size_t launch, int device) {
        const openpqc_gpu_config cfg{device, launch};
        if (openpqc_gpu_create(&gpu, alg, &cfg) != OPENPQC_OK) {
            gpu = nullptr;
            return;
        }
        max_batch = openpqc_gpu_max_batch(gpu);
        const auto dev = [&](std::size_t bytes) {
            auto* p = static_cast<std::uint8_t*>(openpqc_gpu_malloc(gpu, std::max<std::size_t>(bytes, 8)));
            if (!p) check(OPENPQC_ERR_DEVICE, "device memory");
            return p;
        };
        pk = dev(a.public_key_bytes * n), sk = dev(a.secret_key_bytes * n);
        pk2 = dev(a.public_key_bytes * n), sk2 = dev(a.secret_key_bytes * n), seeds = dev(a.seed_bytes * n);
        ct = dev(a.ciphertext_bytes * n), ct2 = dev(a.ciphertext_bytes * n);
        ss = dev(a.shared_secret_bytes * n), ss2 = dev(a.shared_secret_bytes * n);
        sig = dev(a.signature_bytes * n), sig2 = dev(a.signature_bytes * n), msg = dev(MESSAGE_BYTES * n);
        status = reinterpret_cast<std::int32_t*>(dev(4 * n));
    }
    ~Lane() { openpqc_gpu_destroy(gpu); }   // frees the buffers too
    Lane(const Lane&) = delete;
    Lane& operator=(const Lane&) = delete;

    void up(void* dst, const void* src, std::size_t bytes) const { check(openpqc_gpu_memcpy(gpu, dst, src, bytes), "copy"); }
    std::vector<std::uint8_t> down(const void* src, std::size_t bytes) const {
        std::vector<std::uint8_t> v(bytes);
        check(openpqc_gpu_memcpy(gpu, v.data(), src, bytes), "copy");
        return v;
    }
    void sync() const { check(openpqc_gpu_sync(gpu), "sync"); }
    // every status entry of the last call is OPENPQC_OK
    bool all_ok(std::size_t n) const {
        const auto v = down(status, 4 * n);
        return std::all_of(v.begin(), v.end(), [](std::uint8_t b) { return b == 0; });
    }
};

struct Row {
    std::string op;
    std::size_t lane;
    std::vector<double> seconds, clocks;
    std::size_t rounds = 0, attempts = 0;
    unsigned temp_c = 0;
};

} // namespace

int main(int argc, char** argv) {
    const char* alg_name = argc > 1 ? argv[1] : "ML-DSA-65";
    const std::size_t n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 8192;
    const auto launches = bench::parse_list(argc > 3 ? argv[3] : "0,8192");
    const int passes = argc > 4 ? std::atoi(argv[4]) : 2;
    const int trials = argc > 5 ? std::atoi(argv[5]) : 5;
    unsigned cool_to_c = argc > 6 ? static_cast<unsigned>(std::atoi(argv[6])) : 0;
    const int device = argc > 7 ? std::atoi(argv[7]) : -1;
    const std::string rows_wanted = argc > 8 ? argv[8] : "all";
    const unsigned max_attempts = argc > 9 ? static_cast<unsigned>(std::atoi(argv[9])) : 0;
    const std::size_t fill = argc > 10 ? std::strtoull(argv[10], nullptr, 10) : 0;
    openpqc_alg alg{};
    if (openpqc_alg_from_name(alg_name, &alg) != OPENPQC_OK || n == 0 || passes < 1 || trials < 1) {
        std::fprintf(stderr, "usage: see the head of bench/gpu/exp_launch_sycl.cpp\n");
        return 2;
    }
    if (openpqc_gpu_device_count() == 0 || !openpqc_gpu_supports(alg)) {
        std::fprintf(stderr, "no SYCL device, or %s is not in this build's GPU library\n", alg_name);
        return 77;
    }
    const openpqc_alg_info& a = *openpqc_alg_info_get(alg);
    const bool kem = a.kind == OPENPQC_KIND_KEM, mldsa = (static_cast<unsigned>(alg) >> 8) == 2;

    std::vector<std::unique_ptr<Lane>> lanes;
    for (const std::size_t launch : launches) {
        auto lane = std::make_unique<Lane>(alg, a, n, launch, device);
        if (!lane->gpu) {
            std::fprintf(stderr, "# no context with launches of %zu: left out\n", launch);
            continue;
        }
        if (mldsa && max_attempts > 0)
            check(openpqc_gpu_experimental_set_speculation(lane->gpu, max_attempts, fill), "schedule");
        lanes.push_back(std::move(lane));
    }
    if (lanes.empty()) return 1;
    bench::GpuMonitor mon;
    const std::string device_name = openpqc_gpu_name(lanes[0]->gpu);
    const bool nvidia = device_name.find("NVIDIA") != std::string::npos;
    if (!nvidia) cool_to_c = 0;
    std::string impl = std::string("openpqc-sycl-") + openpqc_gpu_implementation();
    for (auto& ch : impl) ch = ch == '+' ? 'p' : static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    std::fprintf(stderr, "# %s on %s: %s, %zu operations per call\n", openpqc_gpu_implementation(), device_name.c_str(),
                 a.name, n);

    // The inputs of every context are those of the first: its key pairs, messages and ciphertexts
    const openpqc_sign_opts deterministic{nullptr, 0, 0, OPENPQC_SIGN_DETERMINISTIC};
    const auto messages = bench::random_bytes(MESSAGE_BYTES * n, 3);
    const auto seeds = bench::random_bytes(a.seed_bytes * n, 4);
    std::vector<std::uint8_t> ref_pk, ref_sk, ref_ct, ref_ss, ref_sig;
    {
        const Lane& l = *lanes[0];
        check(kem ? openpqc_gpu_kem_keygen(l.gpu, l.pk, l.sk, l.status, n)
                  : openpqc_gpu_sig_keygen(l.gpu, l.pk, l.sk, l.status, n),
              "keygen");
        ref_pk = l.down(l.pk, a.public_key_bytes * n);
        ref_sk = l.down(l.sk, a.secret_key_bytes * n);
        if (!l.all_ok(n)) check(OPENPQC_ERR_NOT_COMPUTED, "keygen status");
        if (kem) {
            check(openpqc_gpu_kem_encaps(l.gpu, l.ct, l.ss, l.pk, l.status, n), "encaps");
            ref_ct = l.down(l.ct, a.ciphertext_bytes * n);
            ref_ss = l.down(l.ss, a.shared_secret_bytes * n);
            if (!l.all_ok(n)) check(OPENPQC_ERR_NOT_COMPUTED, "encaps status");
        }
    }
    for (const auto& lane : lanes) {
        const Lane& l = *lane;
        l.up(l.pk, ref_pk.data(), ref_pk.size());
        l.up(l.sk, ref_sk.data(), ref_sk.size());
        l.up(l.msg, messages.data(), messages.size());
        l.up(l.seeds, seeds.data(), seeds.size());
        if (kem) {
            l.up(l.ct, ref_ct.data(), ref_ct.size());
            continue;
        }
        // deterministic signatures, the inputs of verify: the same bytes whatever the launch size
        check(openpqc_gpu_sig_sign(l.gpu, l.sig, {l.msg, nullptr, MESSAGE_BYTES, MESSAGE_BYTES * n}, &deterministic,
                                   l.sk, l.status, n),
              "sign");
        const auto sig = l.down(l.sig, a.signature_bytes * n);
        if (ref_sig.empty()) ref_sig = sig;
        if (!l.all_ok(n) || sig != ref_sig) check(OPENPQC_ERR_NOT_COMPUTED, "signatures agree across launch sizes");
    }

    struct Op {
        const char* name;
        std::function<openpqc_status(const Lane&)> call;
        std::function<bool(const Lane&)> same;   // after the row's last call
    };
    const auto msgs = [&](const Lane& l) { return openpqc_gpu_messages{l.msg, nullptr, MESSAGE_BYTES, MESSAGE_BYTES * n}; };
    const auto ok = [&](const Lane& l) { return l.all_ok(n); };
    std::vector<Op> ops;
    if (kem) {
        ops = {{"keygen", [&](const Lane& l) { return openpqc_gpu_kem_keygen(l.gpu, l.pk2, l.sk2, l.status, n); }, ok},
               {"keygen_seed",
                [&](const Lane& l) { return openpqc_gpu_kem_keygen_from_seed(l.gpu, l.pk2, l.sk2, l.seeds, l.status, n); },
                ok},
               {"encaps", [&](const Lane& l) { return openpqc_gpu_kem_encaps(l.gpu, l.ct2, l.ss2, l.pk, l.status, n); },
                ok},
               {"decaps", [&](const Lane& l) { return openpqc_gpu_kem_decaps(l.gpu, l.ss, l.ct, l.sk, l.status, n); },
                [&](const Lane& l) { return l.all_ok(n) && l.down(l.ss, ref_ss.size()) == ref_ss; }}};
    } else {
        ops = {{"keygen", [&](const Lane& l) { return openpqc_gpu_sig_keygen(l.gpu, l.pk2, l.sk2, l.status, n); }, ok},
               {"sign",
                [&](const Lane& l) { return openpqc_gpu_sig_sign(l.gpu, l.sig, msgs(l), &deterministic, l.sk, l.status, n); },
                [&](const Lane& l) { return l.all_ok(n) && l.down(l.sig, ref_sig.size()) == ref_sig; }},
               {"verify",   // of the deterministic signatures in sig
                [&](const Lane& l) { return openpqc_gpu_sig_verify(l.gpu, l.sig, msgs(l), nullptr, l.pk, l.status, n); },
                ok},
               {"sign_hedged",
                [&](const Lane& l) { return openpqc_gpu_sig_sign(l.gpu, l.sig2, msgs(l), nullptr, l.sk, l.status, n); },
                ok}};
    }
    const auto wanted = [&](const char* name) {
        return rows_wanted == "all" || ("," + rows_wanted + ",").find("," + std::string(name) + ",") != std::string::npos;
    };

    std::vector<Row> rows;
    for (int pass = 0; pass < passes; pass++) {
        std::size_t r = 0;
        for (const Op& op : ops) {
            if (!wanted(op.name)) continue;
            for (std::size_t i = 0; i < lanes.size(); i++) {
                const Lane& l = *lanes[i];
                if (pass == 0) rows.push_back({op.name, i, {}, {}, 0, 0, 0});
                Row& row = rows[r++];
                const auto call = [&] { check(op.call(l), op.name); };
                const auto sync = [&] { l.sync(); };
                mon.cool_down(cool_to_c);
                bench::warm_up(0.3, call, sync);
                const double estimate = bench::summarize(bench::time_calls(3, 1, call, sync)).median;
                for (const double s : bench::time_calls(trials, bench::reps_for(estimate), call, sync,
                                                        [&] { row.clocks.push_back(nvidia ? mon.sm_clock_mhz() : 0u); }))
                    row.seconds.push_back(s);
                row.temp_c = nvidia ? mon.temperature_c() : 0u;
                if (mldsa && std::strncmp(op.name, "sign", 4) == 0)
                    check(openpqc_gpu_experimental_sign_stats(l.gpu, &row.rounds, &row.attempts), "signing statistics");
                if (!op.same(l)) {
                    std::fprintf(stderr, "%s with launches of %zu: a status or an output differs\n", op.name, l.max_batch);
                    return 1;
                }
                std::fprintf(stderr, "# pass %d: %s, launches of %zu\n", pass + 1, op.name, l.max_batch);
            }
        }
    }
    // the CPU library verifies a sample of the deterministic signatures
    for (std::size_t i = 0; !ref_sig.empty() && i < n; i += 1 + n / 16) {
        check(openpqc_sig_verify(alg, ref_sig.data() + a.signature_bytes * i, a.signature_bytes,
                                 messages.data() + MESSAGE_BYTES * i, MESSAGE_BYTES, nullptr,
                                 ref_pk.data() + a.public_key_bytes * i),
              "CPU verification of a device signature");
    }

    std::printf("impl,alg,op,mode,max_batch,batch,launches,median_s,p10_s,p90_s,ops_per_s,rounds,attempts_per_op,"
                "sm_mhz,temp_c\n");
    for (const Row& row : rows) {
        const auto st = bench::summarize(row.seconds);
        const std::size_t m = lanes[row.lane]->max_batch;
        std::printf("%s,%s,%s,kernel,%zu,%zu,%zu,%.9g,%.9g,%.9g,%.6g,%zu,%.3f,%.0f,%u\n", impl.c_str(), a.name,
                    row.op.c_str(), m, n, (n + m - 1) / m, st.median, st.p10, st.p90, static_cast<double>(n) / st.median,
                    row.rounds, static_cast<double>(row.attempts) / static_cast<double>(n),
                    bench::summarize(row.clocks).median, row.temp_c);
    }
    return 0;
}
