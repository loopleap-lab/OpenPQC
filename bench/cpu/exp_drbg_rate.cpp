// Copyright (c) The OpenPQC project authors
// SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
//
// exp_drbg_rate.cpp  --  experiment: how fast one host core, and several, deliver the random bytes that the
// randomized GPU calls draw (built with OPENPQC_PERF_EXPERIMENTS; no GPU)
//
// usage: exp_drbg_rate [threads=1,4] [seconds=1.0] [request_kib=4096]      or: exp_drbg_rate check
// Sources: getrandom; opqc_randombytes (the library's: in FIPS 140-3 mode one HMAC_DRBG behind a mutex);
// Core's HMAC_DRBG, an instance per thread; the same output from a generate loop on HMAC's two keyed states;
// Hash_DRBG on SHA-512 (SP 800-90A, Section 10.1.1), which the library does not have. Prints CSV; the two
// loops written here are first compared with Core's functions. "check" prints digests for an outside reference.
#include <sys/random.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "../bench_common.hpp"
#include "Core/opqc_drbg.h"
#include "Core/opqc_platform.h"
#include "Core/opqc_sha2.h"

namespace {

constexpr std::size_t REQUEST = OPQC_HMAC_DRBG_MAX_REQUEST_BYTES;   // bytes per generate request, both DRBGs
constexpr std::uint64_t PAD = UINT64_C(0x8000000000000000);

void store_be(std::uint8_t* out, const std::uint64_t h[8]) {
    for (unsigned i = 0; i < 8; i++) opqc_store64_be(out + 8 * i, h[i]);
}

// HMAC-SHA-512 with the states after the key blocks kept: a message of at most 111 bytes then costs two
// compressions, one per hash, where the plain construction makes four
struct Keyed {
    std::uint64_t inner[8], outer[8];
    void set(const std::uint8_t key[64]) {
        std::uint8_t block[OPQC_SHA512_BLOCK_BYTES];
        for (unsigned i = 0; i < sizeof block; i++) block[i] = static_cast<std::uint8_t>((i < 64 ? key[i] : 0) ^ 0x36);
        std::memcpy(inner, opqc_sha512_H0, sizeof inner);
        opqc_sha512_compress(inner, block);
        for (unsigned i = 0; i < sizeof block; i++) block[i] = static_cast<std::uint8_t>((i < 64 ? key[i] : 0) ^ 0x5c);
        std::memcpy(outer, opqc_sha512_H0, sizeof outer);
        opqc_sha512_compress(outer, block);
    }
    // v <- HMAC(key, v) for a 64-byte v held as 8 words
    void step(std::uint64_t v[8]) const {
        std::uint64_t w[16] = {v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], PAD, 0, 0, 0, 0, 0, 0, (128 + 64) * 8};
        std::uint64_t h[8];
        std::memcpy(h, inner, sizeof h);
        opqc_sha512_compress_words(h, w);
        std::uint64_t w2[16] = {h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], PAD, 0, 0, 0, 0, 0, 0, (128 + 64) * 8};
        std::memcpy(v, outer, 8 * sizeof(std::uint64_t));
        opqc_sha512_compress_words(v, w2);
    }
    // out <- HMAC(key, msg) for a message of at most 111 bytes
    void mac(std::uint8_t out[64], const std::uint8_t* msg, std::size_t len) const {
        std::uint8_t block[OPQC_SHA512_BLOCK_BYTES] = {0};
        std::memcpy(block, msg, len);
        block[len] = 0x80;
        opqc_store64_be(block + 120, (128 + len) * 8);
        std::uint64_t h[8];
        std::memcpy(h, inner, sizeof h);
        opqc_sha512_compress(h, block);
        std::uint64_t w[16] = {h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], PAD, 0, 0, 0, 0, 0, 0, (128 + 64) * 8};
        std::memcpy(h, outer, sizeof h);
        opqc_sha512_compress_words(h, w);
        store_be(out, h);
    }
};

// HMAC_DRBG's Generate without additional input (SP 800-90A, Section 10.1.2.5) on the keyed states: the bytes
// of Core's opqc_hmac_drbg_generate from the same Key and V
struct DirectHmacDrbg {
    std::uint8_t key[64], V[64];
    Keyed k;
    void set(const std::uint8_t key_[64], const std::uint8_t v_[64]) {
        std::memcpy(key, key_, 64);
        std::memcpy(V, v_, 64);
        k.set(key);
    }
    void generate(std::uint8_t* out, std::size_t len) {   // len <= REQUEST
        std::uint64_t v[8];
        for (unsigned i = 0; i < 8; i++) v[i] = opqc_load64_be(V + 8 * i);
        std::uint8_t last[64];
        for (std::size_t done = 0; done < len; done += 64) {
            k.step(v);
            if (len - done >= 64) {
                store_be(out + done, v);
            } else {
                store_be(last, v);
                std::memcpy(out + done, last, len - done);
            }
        }
        store_be(V, v);
        std::uint8_t msg[65];   // Update with no provided data: Key = HMAC(Key, V || 0x00), V = HMAC(Key, V)
        std::memcpy(msg, V, 64);
        msg[64] = 0x00;
        k.mac(key, msg, 65);
        k.set(key);
        k.mac(V, V, 64);
    }
};

// Hash_DRBG on SHA-512 (SP 800-90A, Section 10.1.1): seedlen is 888 bits, so V with its padding is one block
// and every 64 bytes of Hashgen's output cost one compression. Not in the library: here for its rate only.
struct HashDrbg {
    static constexpr unsigned SEEDLEN = 111;
    std::uint8_t V[SEEDLEN], C[SEEDLEN];
    std::uint64_t reseed_counter = 1;
    static void add(std::uint8_t v[SEEDLEN], const std::uint8_t* x, unsigned xlen) {   // v += x mod 2^888
        unsigned carry = 0;
        for (unsigned i = 0; i < SEEDLEN; i++) {
            const unsigned s = v[SEEDLEN - 1 - i] + (i < xlen ? x[xlen - 1 - i] : 0u) + carry;
            v[SEEDLEN - 1 - i] = static_cast<std::uint8_t>(s);
            carry = s >> 8;
        }
    }
    // Hashgen (Section 10.1.1.4); direct: the compression function on the padded block; else Core's SHA-512
    void hashgen(std::uint8_t* out, std::size_t len, bool direct) const {
        std::uint8_t block[OPQC_SHA512_BLOCK_BYTES] = {0}, w[64];
        std::memcpy(block, V, SEEDLEN);
        block[SEEDLEN] = 0x80;
        opqc_store64_be(block + 120, SEEDLEN * 8);
        const std::uint8_t one = 1;
        for (std::size_t done = 0; done < len; done += 64) {
            if (direct) {
                std::uint64_t h[8];
                std::memcpy(h, opqc_sha512_H0, sizeof h);
                opqc_sha512_compress(h, block);
                store_be(w, h);
            } else {
                opqc_sha512(w, block, SEEDLEN);
            }
            std::memcpy(out + done, w, len - done < 64 ? len - done : 64);
            add(block, &one, 1);   // data = (data + 1) mod 2^seedlen: the first 111 bytes of the block
        }
    }
    void generate(std::uint8_t* out, std::size_t len, bool direct = true) {   // Section 10.1.1.4, len <= REQUEST
        hashgen(out, len, direct);
        std::uint8_t in[1 + SEEDLEN], H[64], counter[8];
        in[0] = 0x03;
        std::memcpy(in + 1, V, SEEDLEN);
        opqc_sha512(H, in, sizeof in);
        opqc_store64_be(counter, reseed_counter);
        add(V, H, 64);
        add(V, C, SEEDLEN);
        add(V, counter, 8);
        reseed_counter++;
    }
};

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "check failed: %s\n", what);
        std::exit(1);
    }
}

// Fixed inputs of the comparisons: entropy 00 01 .. 2f, nonce 80 81 .. 8f; Hash_DRBG's V = 00 .. 6e, C = ff .. 91
void fixed_states(opqc_hmac_drbg& core, DirectHmacDrbg& direct, HashDrbg& hash) {
    std::uint8_t entropy[48], nonce[16];
    for (unsigned i = 0; i < sizeof entropy; i++) entropy[i] = static_cast<std::uint8_t>(i);
    for (unsigned i = 0; i < sizeof nonce; i++) nonce[i] = static_cast<std::uint8_t>(0x80 + i);
    check(opqc_hmac_drbg_instantiate(&core, entropy, sizeof entropy, nonce, sizeof nonce, nullptr, 0) == 0,
          "instantiate");
    direct.set(core.Key, core.V);
    for (unsigned i = 0; i < HashDrbg::SEEDLEN; i++) {
        hash.V[i] = static_cast<std::uint8_t>(i);
        hash.C[i] = static_cast<std::uint8_t>(0xff - i);
    }
    hash.reseed_counter = 1;
}

// The loops of this file against Core's functions: 1 MiB of each, in requests of REQUEST bytes
void compare_with_core(bool print) {
    opqc_hmac_drbg core;
    DirectHmacDrbg direct;
    HashDrbg hash, hash_plain;
    fixed_states(core, direct, hash);
    hash_plain = hash;
    const std::size_t total = std::size_t{1} << 20;
    std::vector<std::uint8_t> a(total), b(total), c(total), d(total);
    for (std::size_t off = 0; off < total; off += REQUEST) {
        check(opqc_hmac_drbg_generate(&core, a.data() + off, REQUEST, nullptr, 0) == 0, "generate");
        direct.generate(b.data() + off, REQUEST);
        hash.generate(c.data() + off, REQUEST, true);
        hash_plain.generate(d.data() + off, REQUEST, false);
    }
    check(a == b, "the generate loop on the keyed states gives Core's HMAC_DRBG output");
    check(std::memcmp(core.V, direct.V, 64) == 0 && std::memcmp(core.Key, direct.key, 64) == 0, "and its state");
    check(c == d, "Hash_DRBG: the compression function on the padded block gives SHA-512 of the 111 bytes");
    if (!print) return;
    const auto digest = [](const std::vector<std::uint8_t>& v) {
        std::uint8_t h[64];
        opqc_sha512(h, v.data(), v.size());
        std::string s;
        char hex[3];
        for (unsigned i = 0; i < 64; i++) {
            std::snprintf(hex, sizeof hex, "%02x", h[i]);
            s += hex;
        }
        return s;
    };
    std::printf("hmac_drbg_sha512_1mib %s\nhash_drbg_sha512_1mib %s\n", digest(a).c_str(), digest(c).c_str());
}

// MB/s of `threads` threads, each calling make(thread)() -> bytes for `seconds`
double rate(unsigned threads, double seconds, const std::function<std::function<std::size_t()>(unsigned)>& make) {
    std::atomic<std::uint64_t> bytes{0};
    std::atomic<bool> go{false};
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < threads; t++) {
        pool.emplace_back([&, t] {
            const auto draw = make(t);
            while (!go.load()) std::this_thread::yield();
            std::uint64_t mine = 0;
            const double t0 = bench::now();
            while (bench::now() - t0 < seconds) mine += draw();
            bytes += mine;
        });
    }
    const double t0 = bench::now();
    go = true;
    for (auto& th : pool) th.join();
    return static_cast<double>(bytes.load()) / (bench::now() - t0) / 1e6;
}

} // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "check") == 0) {
        compare_with_core(true);
        return 0;
    }
    const auto thread_counts = bench::parse_list(argc > 1 ? argv[1] : "1,4");
    const double seconds = argc > 2 ? std::atof(argv[2]) : 1.0;
    const std::size_t request = (argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 4096) * 1024;
    compare_with_core(false);
#if defined(OPENPQC_FIPS140_3)
    std::fprintf(stderr, "# FIPS 140-3 mode: opqc_randombytes is the module's HMAC_DRBG\n");
#else
    std::fprintf(stderr, "# ordinary build: opqc_randombytes is the operating system's generator\n");
#endif

    using Draw = std::function<std::size_t()>;
    struct Source {
        const char* name;
        std::function<Draw(unsigned)> make;
    };
    const auto buffer = [&] { return std::make_shared<std::vector<std::uint8_t>>(request); };
    const Source sources[] = {
            {"getrandom",
             [&](unsigned) -> Draw {
                 auto buf = buffer();
                 return [buf, request] {
                     for (std::size_t done = 0; done < request;) {
                         const ssize_t got = getrandom(buf->data() + done, request - done, 0);
                         check(got > 0, "getrandom");
                         done += static_cast<std::size_t>(got);
                     }
                     return request;
                 };
             }},
            {"opqc_randombytes",
             [&](unsigned) -> Draw {
                 auto buf = buffer();
                 return [buf, request] {
                     check(opqc_randombytes(buf->data(), request) == 0, "opqc_randombytes");
                     return request;
                 };
             }},
            {"hmac_drbg",
             [&](unsigned t) -> Draw {
                 auto buf = buffer();
                 auto d = std::make_shared<opqc_hmac_drbg>();
                 std::uint8_t entropy[48] = {static_cast<std::uint8_t>(t)}, nonce[16] = {1};
                 check(opqc_hmac_drbg_instantiate(d.get(), entropy, sizeof entropy, nonce, sizeof nonce, nullptr, 0) == 0,
                       "instantiate");
                 return [buf, d, request] {
                     for (std::size_t done = 0; done < request; done += REQUEST) {
                         if (opqc_hmac_drbg_reseed_required(d.get())) {
                             const std::uint8_t fresh[48] = {2};
                             check(opqc_hmac_drbg_reseed(d.get(), fresh, sizeof fresh, nullptr, 0) == 0, "reseed");
                         }
                         check(opqc_hmac_drbg_generate(d.get(), buf->data() + done, std::min(REQUEST, request - done),
                                                       nullptr, 0) == 0,
                               "generate");
                     }
                     return request;
                 };
             }},
            {"hmac_drbg_direct",
             [&](unsigned t) -> Draw {
                 auto buf = buffer();
                 auto d = std::make_shared<DirectHmacDrbg>();
                 const std::uint8_t key[64] = {static_cast<std::uint8_t>(t)}, v[64] = {1};
                 d->set(key, v);
                 return [buf, d, request] {
                     for (std::size_t done = 0; done < request; done += REQUEST)
                         d->generate(buf->data() + done, std::min(REQUEST, request - done));
                     return request;
                 };
             }},
            {"hash_drbg",
             [&](unsigned t) -> Draw {
                 auto buf = buffer();
                 auto d = std::make_shared<HashDrbg>();
                 std::memset(d->V, static_cast<int>(t + 1), sizeof d->V);
                 std::memset(d->C, 0x5a, sizeof d->C);
                 return [buf, d, request] {
                     for (std::size_t done = 0; done < request; done += REQUEST)
                         d->generate(buf->data() + done, std::min(REQUEST, request - done));
                     return request;
                 };
             }},
    };
    std::printf("source,threads,request_bytes,mb_per_s,keygen_64b_per_s,encaps_32b_per_s,fips_keygen_96b_per_s\n");
    for (const Source& s : sources) {
        for (const std::size_t threads : thread_counts) {
            const double mb = rate(static_cast<unsigned>(threads), seconds, s.make);
            std::printf("%s,%zu,%zu,%.1f,%.4g,%.4g,%.4g\n", s.name, threads, request, mb, mb * 1e6 / 64, mb * 1e6 / 32,
                        mb * 1e6 / 96);
            std::fflush(stdout);
        }
    }
    return 0;
}
