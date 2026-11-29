// Copyright (c) The OpenPQC project authors
// SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
//
// exp_mlkem_launch_sycl.cpp  --  experiment: ML-KEM with the launch variants of the SYCL backend (stages that
// do not depend on each other in one launch, one PRF launch for two), built with OPENPQC_PERF_EXPERIMENTS
//
// usage: exp_mlkem_launch_sycl [level=768] [batches=1,32,128,512,4096,32768] [passes=2] [trials=7]
//                              [cool_to_c=0] [device=-1] [ops=keygen,encaps,decaps] [variants=0,1,2,3]
//    or: exp_mlkem_launch_sycl check [n=32768]
// Variants: opqc_sycl_mlkem_set_experiment (0: the library's launches), on any device: the program tells the
// backend to take them where they were not measured too (opqc_sycl_mlkem_testing_set_any_device), since measuring
// them there is what it is for (bench/measure_variants.py). Prints CSV, kernel only. check compares every variant
// with the library's bytes for the three levels, invalid keys and a changed ciphertext included.
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "../../src/ML/KEM/sycl/openpqc_mlkem_sycl.h"
#include "../bench_common.hpp"

namespace {

struct Sizes {
    std::size_t pk, sk, ct, dk_pke;
};

Sizes sizes_of(int level) {
    const std::size_t k = static_cast<std::size_t>(level / 256);
    return {384 * k + 32, 768 * k + 96, level == 1024 ? 1568u : level == 768 ? 1088u : 768u, 384 * k};
}

void check(int rc, const char* what) {
    if (rc != 0) {
        std::fprintf(stderr, "%s failed (%d)\n", what, rc);
        std::exit(1);
    }
}

struct Context {
    opqc_sycl_mlkem* p = nullptr;
    std::vector<void*> owned;
    Context(int level, std::size_t max_batch, int device) {
        check(opqc_sycl_mlkem_create(&p, level, max_batch, device), "context creation");
    }
    ~Context() {
        for (void* b : owned) opqc_sycl_mlkem_free(p, b);
        opqc_sycl_mlkem_destroy(p);
    }
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;
    std::uint8_t* device(std::size_t bytes) {
        void* b = opqc_sycl_mlkem_malloc(p, bytes);
        if (!b) check(-1, "allocation");
        owned.push_back(b);
        return static_cast<std::uint8_t*>(b);
    }
    void up(void* dst, const std::vector<std::uint8_t>& src) const {
        check(opqc_sycl_mlkem_memcpy(p, dst, src.data(), src.size()), "copy");
    }
    std::vector<std::uint8_t> down(const void* src, std::size_t bytes) const {
        std::vector<std::uint8_t> v(bytes);
        check(opqc_sycl_mlkem_memcpy(p, v.data(), src, bytes), "copy");
        return v;
    }
    void variant(unsigned v) const { check(opqc_sycl_mlkem_set_experiment(p, v), "variant"); }
};

// Every variant against the library's launches, byte for byte: n operations of `level` in launches of at most
// max_batch, with an encapsulation key whose first coefficient is not reduced (operation 5), a ciphertext with
// one bit changed (7) and a decapsulation key whose hash of ek is wrong (9) among them where n allows
bool same_bytes(int level, std::size_t n, std::size_t max_batch, int device) {
    const Sizes s = sizes_of(level);
    Context ctx(level, max_batch, device);
    std::uint8_t *d_kc = ctx.device(64 * n), *d_ec = ctx.device(32 * n), *d_pk = ctx.device(s.pk * n),
                 *d_sk = ctx.device(s.sk * n), *d_ct = ctx.device(s.ct * n), *d_ss = ctx.device(32 * n),
                 *d_pk2 = ctx.device(s.pk * n), *d_sk2 = ctx.device(s.sk * n), *d_ct2 = ctx.device(s.ct * n);
    auto* status = reinterpret_cast<std::int32_t*>(ctx.device(4 * n));
    ctx.up(d_kc, bench::random_bytes(64 * n, 11));
    ctx.up(d_ec, bench::random_bytes(32 * n, 12));
    // the inputs, from the library's launches: keys, with the invalid ones, and ciphertexts, one of them changed
    ctx.variant(0);
    check(opqc_sycl_mlkem_keypair_derand(ctx.p, d_pk, d_sk, d_kc, n), "keygen");
    check(opqc_sycl_mlkem_enc_derand(ctx.p, d_ct, d_ss, d_pk, d_ec, status, n), "encaps");
    auto pk = ctx.down(d_pk, s.pk * n), sk = ctx.down(d_sk, s.sk * n), ct = ctx.down(d_ct, s.ct * n);
    const auto ss_valid = ctx.down(d_ss, 32 * n);
    if (n > 5) pk[5 * s.pk] = 0xFF, pk[5 * s.pk + 1] |= 0x0F;   // coefficient 0 = 0xFFF >= q
    if (n > 7) ct[7 * s.ct + 3] ^= 0x10;
    if (n > 9) sk[9 * s.sk + s.dk_pke + s.pk + 1] ^= 0x01;      // H(ek) inside dk
    ctx.up(d_pk, pk);
    ctx.up(d_sk, sk);
    ctx.up(d_ct, ct);

    struct Results {
        std::vector<std::uint8_t> pk, sk, ct, ss_enc, st_enc, ss_dec, st_dec;
        bool operator==(const Results&) const = default;
    };
    const auto run = [&](unsigned v) {
        Results r;
        ctx.variant(v);
        check(opqc_sycl_mlkem_keypair_derand(ctx.p, d_pk2, d_sk2, d_kc, n), "keygen");
        r.pk = ctx.down(d_pk2, s.pk * n), r.sk = ctx.down(d_sk2, s.sk * n);
        check(opqc_sycl_mlkem_enc_derand(ctx.p, d_ct2, d_ss, d_pk, d_ec, status, n), "encaps");
        r.ct = ctx.down(d_ct2, s.ct * n), r.ss_enc = ctx.down(d_ss, 32 * n), r.st_enc = ctx.down(status, 4 * n);
        check(opqc_sycl_mlkem_dec(ctx.p, d_ss, d_ct, d_sk, status, n), "decaps");
        r.ss_dec = ctx.down(d_ss, 32 * n), r.st_dec = ctx.down(status, 4 * n);
        return r;
    };
    const Results library = run(0);
    // the special cases are what they are meant to be: refused keys, and a rejected ciphertext with another key
    const auto st = [&](const std::vector<std::uint8_t>& v, std::size_t i) {
        std::int32_t x;
        std::memcpy(&x, v.data() + 4 * i, 4);
        return x;
    };
    bool ok = true;
    for (std::size_t i = 0; i < n; i++) {
        ok = ok && st(library.st_enc, i) == (i == 5 ? OPQC_SYCL_MLKEM_INVALID_PK : 0);
        ok = ok && st(library.st_dec, i) == (i == 9 ? OPQC_SYCL_MLKEM_INVALID_SK : 0);
        const bool same_key = std::memcmp(&library.ss_dec[32 * i], &ss_valid[32 * i], 32) == 0;
        ok = ok && same_key == (i != 7 && i != 9);
    }
    if (!ok) std::fprintf(stderr, "ML-KEM-%d, n = %zu: the library's results are not the expected ones\n", level, n);
    for (unsigned v = 1; v <= 3; v++) {
        if (run(v) == library) continue;
        std::fprintf(stderr, "ML-KEM-%d, n = %zu, launches of %zu: variant %u differs from the library\n", level, n,
                     max_batch, v);
        ok = false;
    }
    return ok;
}

struct Row {
    std::string op;
    unsigned variant;
    std::size_t batch;
    std::vector<double> seconds, clocks;
    unsigned temp_c = 0;
};

} // namespace

int main(int argc, char** argv) {
    if (opqc_sycl_device_count() == 0) {
        std::fprintf(stderr, "no SYCL device\n");
        return 77;
    }
    opqc_sycl_mlkem_testing_set_any_device(1);
    if (argc > 1 && std::strcmp(argv[1], "check") == 0) {
        const std::size_t n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 32768;
        bool ok = true;
        for (const int level : {512, 768, 1024}) {
            // one launch; then sizes that leave work-groups and teams partly empty, and launches that split a call
            const std::pair<std::size_t, std::size_t> cases[] = {{n, n}, {1, 1}, {5, 5}, {11, 11}, {131, 131}, {1000, 37}};
            for (const auto& [ops, launch] : cases) {
                const bool same = same_bytes(level, ops, launch, argc > 3 ? std::atoi(argv[3]) : -1);
                std::printf("ML-KEM-%d, %zu operations in launches of %zu: %s\n", level, ops, launch,
                            same ? "every variant gives the library's bytes" : "DIFFERENT");
                ok = ok && same;
            }
        }
        return ok ? 0 : 1;
    }
    const int level = argc > 1 ? std::atoi(argv[1]) : 768;
    const auto batches = bench::parse_list(argc > 2 ? argv[2] : "1,32,128,512,4096,32768");
    const int passes = argc > 3 ? std::atoi(argv[3]) : 2;
    const int trials = argc > 4 ? std::atoi(argv[4]) : 7;
    unsigned cool_to_c = argc > 5 ? static_cast<unsigned>(std::atoi(argv[5])) : 0;
    const int device = argc > 6 ? std::atoi(argv[6]) : -1;
    const std::string ops_wanted = argc > 7 ? argv[7] : "keygen,encaps,decaps";
    const auto variants = bench::parse_list(argc > 8 ? argv[8] : "0,1,2,3");
    if ((level != 512 && level != 768 && level != 1024) || passes < 1 || trials < 1) {
        std::fprintf(stderr, "usage: see the head of bench/gpu/exp_mlkem_launch_sycl.cpp\n");
        return 2;
    }
    const Sizes s = sizes_of(level);
    const std::size_t nmax = *std::max_element(batches.begin(), batches.end());
    Context ctx(level, nmax, device);
    const std::string name = opqc_sycl_mlkem_device_name(ctx.p);
    const bool nvidia = name.find("NVIDIA") != std::string::npos;
    if (!nvidia) cool_to_c = 0;
    std::fprintf(stderr, "# %s on %s (device class: %s)\n", opqc_sycl_implementation(), name.c_str(),
                 opqc_sycl_device_class(device));
    std::string impl = std::string("openpqc-sycl-") + opqc_sycl_implementation();
    for (auto& ch : impl) ch = ch == '+' ? 'p' : static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    bench::GpuMonitor mon;

    std::uint8_t *d_kc = ctx.device(64 * nmax), *d_ec = ctx.device(32 * nmax), *d_pk = ctx.device(s.pk * nmax),
                 *d_sk = ctx.device(s.sk * nmax), *d_ct = ctx.device(s.ct * nmax), *d_ss = ctx.device(32 * nmax),
                 *d_pk2 = ctx.device(s.pk * nmax), *d_sk2 = ctx.device(s.sk * nmax), *d_ct2 = ctx.device(s.ct * nmax);
    auto* status = reinterpret_cast<std::int32_t*>(ctx.device(4 * nmax));
    ctx.up(d_kc, bench::random_bytes(64 * nmax, 1));
    ctx.up(d_ec, bench::random_bytes(32 * nmax, 2));
    check(opqc_sycl_mlkem_keypair_derand(ctx.p, d_pk, d_sk, d_kc, nmax), "keypair");
    check(opqc_sycl_mlkem_enc_derand(ctx.p, d_ct, d_ss, d_pk, d_ec, status, nmax), "encaps");
    const auto sync = [&] { check(opqc_sycl_mlkem_sync(ctx.p), "sync"); };
    sync();

    struct Op {
        const char* name;
        std::function<void(std::size_t)> call;
    };
    const Op ops[] = {
            {"keygen", [&](std::size_t n) { check(opqc_sycl_mlkem_keypair_derand(ctx.p, d_pk2, d_sk2, d_kc, n), "keygen"); }},
            {"encaps",
             [&](std::size_t n) { check(opqc_sycl_mlkem_enc_derand(ctx.p, d_ct2, d_ss, d_pk, d_ec, status, n), "encaps"); }},
            {"decaps", [&](std::size_t n) { check(opqc_sycl_mlkem_dec(ctx.p, d_ss, d_ct, d_sk, status, n), "decaps"); }},
    };
    std::vector<Row> rows;
    for (int pass = 0; pass < passes; pass++) {
        std::size_t r = 0;
        for (const std::size_t n : batches) {
            for (const Op& op : ops) {
                if (("," + ops_wanted + ",").find("," + std::string(op.name) + ",") == std::string::npos) continue;
                for (const std::size_t v : variants) {
                    if (pass == 0) rows.push_back({op.name, static_cast<unsigned>(v), n, {}, {}, 0});
                    Row& row = rows[r++];
                    ctx.variant(row.variant);
                    const auto call = [&] { op.call(n); };
                    mon.cool_down(cool_to_c);
                    bench::warm_up(0.3, call, sync);
                    const double estimate = bench::summarize(bench::time_calls(3, 1, call, sync)).median;
                    for (const double t : bench::time_calls(trials, bench::reps_for(estimate), call, sync, [&] {
                             row.clocks.push_back(nvidia ? mon.sm_clock_mhz() : 0u);
                         }))
                        row.seconds.push_back(t);
                    row.temp_c = nvidia ? mon.temperature_c() : 0u;
                }
            }
        }
        std::fprintf(stderr, "# pass %d done\n", pass + 1);
    }
    std::printf("impl,level,op,mode,variant,batch,median_s,p10_s,p90_s,ops_per_s,sm_mhz,temp_c\n");
    for (const Row& row : rows) {
        const auto st = bench::summarize(row.seconds);
        std::printf("%s,%d,%s,kernel,%u,%zu,%.9g,%.9g,%.9g,%.6g,%.0f,%u\n", impl.c_str(), level, row.op.c_str(),
                    row.variant, row.batch, st.median, st.p10, st.p90, static_cast<double>(row.batch) / st.median,
                    bench::summarize(row.clocks).median, row.temp_c);
    }
    return 0;
}
