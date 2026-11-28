// Copyright (c) The OpenPQC project authors
// SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
//
// test_experiment.hpp  --  the variant that a GPU test program's contexts start with (a build with
// OPENPQC_PERF_EXPERIMENTS)
//
// The tests <scheme>_sycl_variant<N> and gpu_api_variant3 run a test program with OPENPQC_<SCHEME>_SYCL_EXPERIMENT
// (0 to 3) in the environment. The test program reads it, not the library: start_on_experiment gives the value to
// the backend's testing interface (opqc_sycl_<scheme>_testing_set_initial_experiment) before the program creates
// its first context, and says so on stderr, so that the log of a run shows which variant the test ran on.
#pragma once

#include <cstdio>
#include <cstdlib>

namespace openpqc_test {

// set: the backend's testing interface. Returns false, with a line on stderr, for a value that is not one of the
// backend's variants: the program then fails, since a test meant for a variant must not pass on other kernels.
template <class Set>
bool start_on_experiment(const char* variable, const char* backend, Set set) {
    const char* value = std::getenv(variable);
    if (!value || value[0] == '\0') return true;   // the library's kernels
    const bool digit = value[0] >= '0' && value[0] <= '9' && value[1] == '\0';
    if (!digit || set(static_cast<unsigned>(value[0] - '0')) != 0) {
        std::fprintf(stderr, "%s=%s is not a variant of %s\n", variable, value, backend);
        return false;
    }
    std::fprintf(stderr, "%s: the contexts of this test start with variant %c\n", backend, value[0]);
    return true;
}

} // namespace openpqc_test
