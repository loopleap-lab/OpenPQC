// Copyright (c) The OpenPQC project authors
// SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
//
// exp_overlap_sycl.cpp  --  experiment: ML-KEM end to end with the copies of one launch overlapping the
// kernels of another, and with fewer bytes on the bus (built with OPENPQC_PERF_EXPERIMENTS)
//
// usage: exp_overlap_sycl [level=768] [batches=32768] [lanes=1,2,3] [passes=2] [trials=5] [cool_to_c=0]
//                         [device=-1] [rounds=8] [modes=turn,ordered,kernel] [ops=all] [soak_s=0]
// A lane is a context of its own (queue, workspace, device and page-locked buffers); one lane is today's path.
// Prints CSV; every row's outputs are compared with the reference bytes: a difference is reported and counted.
// soak_s > 0: no timing; each operation runs that long on the most lanes, compared after every round of launches.
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <string>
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

// One lane: a context for launches of n operations, with its buffers on the device and in page-locked host
// memory. The host buffers hold valid inputs of every operation after setup().
struct Lane {
    opqc_sycl_mlkem* ctx = nullptr;
    std::vector<void*> owned;
    std::uint8_t *d_kc, *d_ec, *d_pk, *d_sk, *d_ct, *d_ss, *d_status;
    std::uint8_t *h_kc, *h_ec, *h_pk, *h_sk, *h_ct, *h_ss, *h_status;
    bool ok = false;

    Lane(int level, std::size_t n, int device) {
        if (opqc_sycl_mlkem_create(&ctx, level, n, device) != 0) return;
        const Sizes s = sizes_of(level);
        const auto dev = [&](std::size_t bytes) { return take(opqc_sycl_mlkem_malloc(ctx, bytes)); };
        const auto host = [&](std::size_t bytes) { return take(opqc_sycl_mlkem_malloc_host(ctx, bytes)); };
        d_kc = dev(64 * n), d_ec = dev(32 * n), d_pk = dev(s.pk * n), d_sk = dev(s.sk * n), d_ct = dev(s.ct * n);
        d_ss = dev(32 * n), d_status = dev(4 * n);
        h_kc = host(64 * n), h_ec = host(32 * n), h_pk = host(s.pk * n), h_sk = host(s.sk * n);
        h_ct = host(s.ct * n), h_ss = host(32 * n), h_status = host(4 * n);
        ok = std::none_of(owned.begin(), owned.end(), [](void* p) { return p == nullptr; });
    }
    ~Lane() {
        for (void* p : owned) opqc_sycl_mlkem_free(ctx, p);
        opqc_sycl_mlkem_destroy(ctx);
    }
    Lane(const Lane&) = delete;
    Lane& operator=(const Lane&) = delete;

    std::uint8_t* take(void* p) {
        owned.push_back(p);
        return static_cast<std::uint8_t*>(p);
    }
    std::int32_t* status() const { return reinterpret_cast<std::int32_t*>(d_status); }
    // a copy on this lane's queue: queued behind the lane's work, or waited for (and so for that work)
    void cp(void* dst, const void* src, std::size_t bytes, bool wait) const {
        check(wait ? opqc_sycl_mlkem_memcpy(ctx, dst, src, bytes) : opqc_sycl_mlkem_memcpy_async(ctx, dst, src, bytes),
              "copy");
    }
    void sync() const { check(opqc_sycl_mlkem_sync(ctx), "sync"); }
};

// One operation of the experiment: its copies in, its kernels and its copies out on a lane, the bytes it moves
// per operation, and the comparison of what it left in host memory with the reference
struct Op {
    std::string name;
    std::function<void(const Lane&, bool wait)> in;
    std::function<void(const Lane&)> run;
    std::function<void(const Lane&, bool wait)> out;
    std::size_t bytes_in, bytes_out;
    std::function<bool(const Lane&)> same;
};

struct Row {
    std::string op, mode;
    std::size_t lanes;
    std::vector<double> seconds_per_launch, clocks;
    unsigned temp_c = 0;
    unsigned mismatches = 0;   // lanes whose bytes differed from the reference after the row's trials
};

unsigned mismatches = 0;   // of the whole run: the program then ends with status 1

void bench_batch(int level, std::size_t n, const std::vector<std::size_t>& lane_counts, int passes, int trials,
                 unsigned cool_to_c, int device, int rounds, const std::string& modes, const std::string& ops_wanted,
                 const bench::GpuMonitor& mon, bool nvidia, const char* impl, double soak_seconds) {
    const Sizes s = sizes_of(level);
    const std::size_t max_lanes = *std::max_element(lane_counts.begin(), lane_counts.end());
    std::vector<std::unique_ptr<Lane>> lanes;
    for (std::size_t i = 0; i < max_lanes; i++) {
        auto lane = std::make_unique<Lane>(level, n, device);
        if (!lane->ok) {
            std::fprintf(stderr, "# batch %zu: device memory for %zu lanes only\n", n, i);
            break;
        }
        lanes.push_back(std::move(lane));
    }
    if (lanes.empty()) return;

    // The same coins on every lane, so every lane computes the same bytes: the reference is lane 0's
    const auto kc = bench::random_bytes(64 * n, 1), ec = bench::random_bytes(32 * n, 2);
    std::vector<std::uint8_t> ref_pk(s.pk * n), ref_sk(s.sk * n), ref_ct(s.ct * n), ref_ss(32 * n);
    for (std::size_t i = 0; i < lanes.size(); i++) {
        const Lane& l = *lanes[i];
        std::memcpy(l.h_kc, kc.data(), kc.size());
        std::memcpy(l.h_ec, ec.data(), ec.size());
        l.cp(l.d_kc, l.h_kc, 64 * n, true);
        l.cp(l.d_ec, l.h_ec, 32 * n, true);
        check(opqc_sycl_mlkem_keypair_derand(l.ctx, l.d_pk, l.d_sk, l.d_kc, n), "keypair");
        check(opqc_sycl_mlkem_enc_derand(l.ctx, l.d_ct, l.d_ss, l.d_pk, l.d_ec, l.status(), n), "encaps");
        l.cp(l.h_pk, l.d_pk, s.pk * n, true);
        l.cp(l.h_sk, l.d_sk, s.sk * n, true);
        l.cp(l.h_ct, l.d_ct, s.ct * n, true);
        l.cp(l.h_ss, l.d_ss, 32 * n, true);
        if (i == 0) {
            std::memcpy(ref_pk.data(), l.h_pk, ref_pk.size());
            std::memcpy(ref_sk.data(), l.h_sk, ref_sk.size());
            std::memcpy(ref_ct.data(), l.h_ct, ref_ct.size());
            std::memcpy(ref_ss.data(), l.h_ss, ref_ss.size());
        } else if (std::memcmp(ref_pk.data(), l.h_pk, ref_pk.size()) != 0 ||
                   std::memcmp(ref_sk.data(), l.h_sk, ref_sk.size()) != 0 ||
                   std::memcmp(ref_ct.data(), l.h_ct, ref_ct.size()) != 0 ||
                   std::memcmp(ref_ss.data(), l.h_ss, ref_ss.size()) != 0) {
            check(-1, "lanes agree");
        }
    }
    // FIPS 203, Algorithm 16: dk = dk_PKE || ek || H(ek) || z, so a host that has dk has ek
    for (std::size_t i = 0; i < n; i++) {
        if (std::memcmp(ref_sk.data() + i * s.sk + s.dk_pke, ref_pk.data() + i * s.pk, s.pk) != 0)
            check(-1, "ek inside dk");
    }

    const auto status_zero = [&](const Lane& l) {
        l.cp(l.h_status, l.d_status, 4 * n, true);
        return std::all_of(l.h_status, l.h_status + 4 * n, [](std::uint8_t b) { return b == 0; });
    };
    const auto is = [&](const std::uint8_t* got, const std::vector<std::uint8_t>& ref) {
        return std::memcmp(got, ref.data(), ref.size()) == 0;
    };
    const auto keygen = [&](const Lane& l) {
        check(opqc_sycl_mlkem_keypair_derand(l.ctx, l.d_pk, l.d_sk, l.d_kc, n), "keygen");
    };
    const auto encaps = [&](const Lane& l) {
        check(opqc_sycl_mlkem_enc_derand(l.ctx, l.d_ct, l.d_ss, l.d_pk, l.d_ec, l.status(), n), "encaps");
    };
    const auto decaps = [&](const Lane& l) {
        check(opqc_sycl_mlkem_dec(l.ctx, l.d_ss, l.d_ct, l.d_sk, l.status(), n), "decaps");
    };
    const std::vector<Op> all_ops = {
            {"keygen", [&](const Lane& l, bool w) { l.cp(l.d_kc, l.h_kc, 64 * n, w); }, keygen,
             [&](const Lane& l, bool w) {
                 l.cp(l.h_pk, l.d_pk, s.pk * n, false);
                 l.cp(l.h_sk, l.d_sk, s.sk * n, w);
             },
             64, s.pk + s.sk, [&](const Lane& l) { return is(l.h_pk, ref_pk) && is(l.h_sk, ref_sk); }},
            // KeyGen that copies back dk only: the host reads ek from inside dk
            {"keygen_dk", [&](const Lane& l, bool w) { l.cp(l.d_kc, l.h_kc, 64 * n, w); }, keygen,
             [&](const Lane& l, bool w) { l.cp(l.h_sk, l.d_sk, s.sk * n, w); }, 64, s.sk,
             [&](const Lane& l) { return is(l.h_sk, ref_sk); }},
            {"encaps",
             [&](const Lane& l, bool w) {
                 l.cp(l.d_pk, l.h_pk, s.pk * n, false);
                 l.cp(l.d_ec, l.h_ec, 32 * n, w);
             },
             encaps,
             [&](const Lane& l, bool w) {
                 l.cp(l.h_ct, l.d_ct, s.ct * n, false);
                 l.cp(l.h_ss, l.d_ss, 32 * n, w);
             },
             s.pk + 32, s.ct + 32,
             [&](const Lane& l) { return is(l.h_ct, ref_ct) && is(l.h_ss, ref_ss) && status_zero(l); }},
            {"decaps",
             [&](const Lane& l, bool w) {
                 l.cp(l.d_ct, l.h_ct, s.ct * n, false);
                 l.cp(l.d_sk, l.h_sk, s.sk * n, w);
             },
             decaps, [&](const Lane& l, bool w) { l.cp(l.h_ss, l.d_ss, 32 * n, w); }, s.ct + s.sk, 32,
             [&](const Lane& l) { return is(l.h_ss, ref_ss) && status_zero(l); }},
            // Decaps from the 64-byte seed d || z: the device rebuilds the key pair, then decapsulates
            {"decaps_seed",
             [&](const Lane& l, bool w) {
                 l.cp(l.d_ct, l.h_ct, s.ct * n, false);
                 l.cp(l.d_kc, l.h_kc, 64 * n, w);
             },
             [&](const Lane& l) {
                 keygen(l);
                 decaps(l);
             },
             [&](const Lane& l, bool w) { l.cp(l.h_ss, l.d_ss, 32 * n, w); }, s.ct + 64, 32,
             [&](const Lane& l) { return is(l.h_ss, ref_ss) && status_zero(l); }},
            // The kernels on the page-locked host buffers themselves: no copy is queued, and the device reads its
            // inputs from host memory and writes its outputs there
            {"keygen_host", [](const Lane&, bool) {},
             [&](const Lane& l) { check(opqc_sycl_mlkem_keypair_derand(l.ctx, l.h_pk, l.h_sk, l.h_kc, n), "keygen"); },
             [](const Lane&, bool) {}, 64, s.pk + s.sk,
             [&](const Lane& l) { return is(l.h_pk, ref_pk) && is(l.h_sk, ref_sk); }},
            {"encaps_host", [](const Lane&, bool) {},
             [&](const Lane& l) {
                 check(opqc_sycl_mlkem_enc_derand(l.ctx, l.h_ct, l.h_ss, l.h_pk, l.h_ec, l.status(), n), "encaps");
             },
             [](const Lane&, bool) {}, s.pk + 32, s.ct + 32,
             [&](const Lane& l) { return is(l.h_ct, ref_ct) && is(l.h_ss, ref_ss) && status_zero(l); }},
            {"decaps_host", [](const Lane&, bool) {},
             [&](const Lane& l) { check(opqc_sycl_mlkem_dec(l.ctx, l.h_ss, l.h_ct, l.h_sk, l.status(), n), "decaps"); },
             [](const Lane&, bool) {}, s.ct + s.sk, 32,
             [&](const Lane& l) { return is(l.h_ss, ref_ss) && status_zero(l); }},
    };
    // A lane that differs from the reference: says which of its buffers differ, on the host and on the device
    // (operations that differ, the first of them, and the bytes and bits that differ in it), then restores its
    // inputs, so that the rows after it start from the reference again
    const auto diagnose = [&](const Lane& l) {
        const auto report = [&](const char* name, const std::uint8_t* got, const std::vector<std::uint8_t>& ref,
                                std::size_t stride) {
            std::size_t ops = 0, first = n, bytes = 0, bits = 0;
            for (std::size_t i = 0; i < n; i++) {
                if (std::memcmp(got + i * stride, ref.data() + i * stride, stride) == 0) continue;
                if (ops++ == 0) {
                    first = i;
                    for (std::size_t b = 0; b < stride; b++) {
                        const unsigned x = static_cast<unsigned>(got[i * stride + b] ^ ref[i * stride + b]);
                        bytes += x != 0;
                        bits += static_cast<std::size_t>(__builtin_popcount(x));
                    }
                }
            }
            if (ops > 0)
                std::fprintf(stderr, "#   %-9s %zu operations differ; first %zu: %zu bytes, %zu bits\n", name, ops,
                             first, bytes, bits);
            return ops;
        };
        std::vector<std::uint8_t> dev(std::max({s.pk, s.sk, s.ct}) * n);
        const std::vector<std::uint8_t> zero_status(4 * n);
        const auto device = [&](const char* name, const std::uint8_t* d, const std::vector<std::uint8_t>& ref,
                                std::size_t stride) {
            l.cp(dev.data(), d, stride * n, true);
            return report(name, dev.data(), ref, stride);
        };
        std::size_t differ = 0;
        differ += report("host ss", l.h_ss, ref_ss, 32) + report("host ct", l.h_ct, ref_ct, s.ct);
        differ += report("host sk", l.h_sk, ref_sk, s.sk) + report("host pk", l.h_pk, ref_pk, s.pk);
        differ += device("dev ss", l.d_ss, ref_ss, 32) + device("dev ct", l.d_ct, ref_ct, s.ct);
        differ += device("dev sk", l.d_sk, ref_sk, s.sk) + device("dev pk", l.d_pk, ref_pk, s.pk);
        differ += device("dev status", l.d_status, zero_status, 4);
        if (differ == 0) std::fprintf(stderr, "#   nothing differs now\n");
        std::memcpy(l.h_pk, ref_pk.data(), ref_pk.size());
        std::memcpy(l.h_sk, ref_sk.data(), ref_sk.size());
        std::memcpy(l.h_ct, ref_ct.data(), ref_ct.size());
        std::memcpy(l.h_ss, ref_ss.data(), ref_ss.size());
        l.cp(l.d_pk, l.h_pk, s.pk * n, true);
        l.cp(l.d_sk, l.h_sk, s.sk * n, true);
        l.cp(l.d_ct, l.h_ct, s.ct * n, true);
        l.cp(l.d_ss, l.h_ss, 32 * n, true);
    };
    const auto wanted = [](const std::string& list, const std::string& name) {
        return list == "all" || ("," + list + ",").find("," + name + ",") != std::string::npos;
    };

    // The schedules, each of `rounds` launches per lane on the first L lanes:
    //   kernel   no copies: the launches of the round, one per lane in turn (the control rows)
    //   turn     every launch with its copies, queued without waiting, one per lane in turn
    //   ordered  launch j on lane j mod L: its copies in are waited for, its kernels queued, and then the copies
    //            out of launch j - (L - 1) are waited for, so that the copies of one lane run under the kernels
    //            of another by construction and never two lanes' copies at once
    const auto run = [&](const Op& op, const std::string& mode, std::size_t L) {
        const std::size_t launches = static_cast<std::size_t>(rounds) * L;
        if (mode == "ordered") {
            for (std::size_t j = 0; j < launches; j++) {
                const Lane& l = *lanes[j % L];
                op.in(l, true);
                op.run(l);
                if (j + 1 >= L) op.out(*lanes[(j + 1 - L) % L], true);
            }
            for (std::size_t j = launches - (L - 1); j < launches; j++) op.out(*lanes[j % L], true);
        } else {
            for (std::size_t j = 0; j < launches; j++) {
                const Lane& l = *lanes[j % L];
                if (mode == "turn") op.in(l, false);
                op.run(l);
                if (mode == "turn") op.out(l, false);
            }
        }
        for (std::size_t i = 0; i < L; i++) lanes[i]->sync();
    };

    // Soak: no timing. Every operation for soak_seconds on the largest lane count, a round of launches at a time
    // with their copies, and after every round the bytes of every lane against the reference
    if (soak_seconds > 0) {
        const std::size_t L = std::min(max_lanes, lanes.size());
        for (const Op& op : all_ops) {
            if (!wanted(ops_wanted, op.name)) continue;
            for (const char* mode : {"turn", "ordered"}) {
                if (!wanted(modes, mode)) continue;
                std::size_t launches = 0, differ = 0;
                const double t0 = bench::now();
                while (bench::now() - t0 < soak_seconds) {
                    run(op, mode, L);
                    launches += static_cast<std::size_t>(rounds) * L;
                    for (std::size_t i = 0; i < L; i++) {
                        if (op.same(*lanes[i])) continue;
                        std::fprintf(stderr, "# MISMATCH after %.1f s: %s %s, %zu lanes, batch %zu: lane %zu\n",
                                     bench::now() - t0, op.name.c_str(), mode, L, n, i);
                        diagnose(*lanes[i]);
                        differ++;
                        mismatches++;
                    }
                }
                std::printf("soak,%d,%s,%s,%zu,%d,%zu,%.0f,%zu,%zu,%u\n", level, op.name.c_str(), mode, L, rounds, n,
                            bench::now() - t0, launches, differ, nvidia ? mon.temperature_c() : 0u);
                std::fflush(stdout);
            }
        }
        return;
    }

    std::vector<Row> rows;
    for (int pass = 0; pass < passes; pass++) {
        std::size_t r = 0;
        for (const Op& op : all_ops) {
            if (!wanted(ops_wanted, op.name)) continue;
            for (const char* mode : {"kernel", "turn", "ordered"}) {
                if (!wanted(modes, mode)) continue;
                for (const std::size_t L : lane_counts) {
                    if (L > lanes.size()) continue;
                    if (pass == 0) rows.push_back({op.name, mode, L, {}, {}, 0, 0});
                    Row& row = rows[r++];
                    mon.cool_down(cool_to_c);
                    const double w0 = bench::now();
                    while (bench::now() - w0 < 0.3) run(op, mode, L);
                    for (int t = 0; t < trials; t++) {
                        const double t0 = bench::now();
                        run(op, mode, L);
                        row.seconds_per_launch.push_back((bench::now() - t0) /
                                                         (static_cast<double>(rounds) * static_cast<double>(L)));
                        row.clocks.push_back(nvidia ? mon.sm_clock_mhz() : 0u);
                    }
                    row.temp_c = nvidia ? mon.temperature_c() : 0u;
                    for (std::size_t i = 0; i < L; i++) {
                        if (std::string(mode) != "kernel" && !op.same(*lanes[i])) {
                            std::fprintf(stderr, "# MISMATCH pass %d: %s %s, %zu lanes, batch %zu: lane %zu differs "
                                                 "from the reference\n",
                                         pass + 1, op.name.c_str(), mode, L, n, i);
                            diagnose(*lanes[i]);
                            row.mismatches++;
                            mismatches++;
                        }
                    }
                    std::fprintf(stderr, "# pass %d: %s %s lanes=%zu batch=%zu\n", pass + 1, op.name.c_str(), mode, L, n);
                }
            }
        }
    }
    for (const Row& row : rows) {
        const auto st = bench::summarize(row.seconds_per_launch);
        const Op& op = *std::find_if(all_ops.begin(), all_ops.end(), [&](const Op& o) { return o.name == row.op; });
        const double ops_per_s = static_cast<double>(n) / st.median;
        const bool copies = row.mode != "kernel";
        std::printf("%s,%d,%s,%s,%zu,%d,%zu,%.9g,%.9g,%.9g,%.6g,%zu,%zu,%.3f,%.0f,%u,%u\n", impl, level, row.op.c_str(),
                    row.mode.c_str(), row.lanes, rounds, n, st.median, st.p10, st.p90, ops_per_s,
                    copies ? op.bytes_in : 0, copies ? op.bytes_out : 0,
                    copies ? ops_per_s * static_cast<double>(op.bytes_in + op.bytes_out) / 1e9 : 0.0,
                    bench::summarize(row.clocks).median, row.temp_c, row.mismatches);
    }
    std::fflush(stdout);
}

} // namespace

int main(int argc, char** argv) {
    const int level = argc > 1 ? std::atoi(argv[1]) : 768;
    const auto batches = bench::parse_list(argc > 2 ? argv[2] : "32768");
    const auto lane_counts = bench::parse_list(argc > 3 ? argv[3] : "1,2,3");
    const int passes = argc > 4 ? std::atoi(argv[4]) : 2;
    const int trials = argc > 5 ? std::atoi(argv[5]) : 5;
    const unsigned cool_to_c = argc > 6 ? static_cast<unsigned>(std::atoi(argv[6])) : 0;
    const int device = argc > 7 ? std::atoi(argv[7]) : -1;
    const int rounds = argc > 8 ? std::atoi(argv[8]) : 8;
    const std::string modes = argc > 9 ? argv[9] : "turn,ordered,kernel";
    const std::string ops = argc > 10 ? argv[10] : "all";
    const double soak_seconds = argc > 11 ? std::atof(argv[11]) : 0;
    if (opqc_sycl_device_count() == 0) {
        std::fprintf(stderr, "no SYCL device\n");
        return 77;
    }
    if ((level != 512 && level != 768 && level != 1024) || passes < 1 || trials < 1 || rounds < 1) {
        std::fprintf(stderr, "usage: see the head of bench/gpu/exp_overlap_sycl.cpp\n");
        return 2;
    }
    bench::GpuMonitor mon;
    std::string impl = std::string("openpqc-sycl-") + opqc_sycl_implementation();
    for (auto& ch : impl) ch = ch == '+' ? 'p' : static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    bool nvidia = false;
    {
        opqc_sycl_mlkem* probe = nullptr;
        check(opqc_sycl_mlkem_create(&probe, 512, 1, device), "context creation");
        const std::string name = opqc_sycl_mlkem_device_name(probe);
        nvidia = name.find("NVIDIA") != std::string::npos;
        std::fprintf(stderr, "# %s on %s\n", opqc_sycl_implementation(), name.c_str());
        opqc_sycl_mlkem_destroy(probe);
    }
    if (soak_seconds > 0)
        std::printf("soak,level,op,mode,lanes,rounds,batch,seconds,launches,lanes_that_differed,temp_c\n");
    else
        std::printf("impl,level,op,mode,lanes,rounds,batch,median_s,p10_s,p90_s,ops_per_s,bytes_in,bytes_out,bus_gb_s,"
                    "sm_mhz,temp_c,mismatches\n");
    for (const std::size_t n : batches)
        bench_batch(level, n, lane_counts, passes, trials, nvidia ? cool_to_c : 0, device, rounds, modes, ops, mon,
                    nvidia, impl.c_str(), soak_seconds);
    if (mismatches > 0) std::fprintf(stderr, "%u rows left bytes that differ from the reference\n", mismatches);
    return mismatches > 0 ? 1 : 0;
}
