// Copyright (c) The OpenPQC project authors
// SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
//
// crypto_functions.hpp  --  ML-DSA on SYCL devices: H on the formatted message and on the public key
//
// mu <- H(BytesToBits(tr) || M', 64) (FIPS 204, Algorithm 7, line 6; Algorithm 8, line 7), with M' read in
// place from the context string and the message, and tr <- H(pk, 64) of KeyGen and Verify as the work of a
// hashing stage. The sponge is Core's (Core/sycl/opqc_sycl_sponge.hpp).
//
// Secrets: none of its own; mu may reveal the message, and the sections that hold it are zeroized.
// Design:  ../README.md, "GPU backend".
#pragma once

#include <cstddef>
#include <cstdint>

#include "Core/opqc_sha3.h"
#include "Core/sycl/opqc_sycl_messages.hpp"
#include "ML/DSA/sycl/polynomials.hpp"

namespace openpqc::mldsa::gpu {
namespace {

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

} // namespace
} // namespace openpqc::mldsa::gpu
