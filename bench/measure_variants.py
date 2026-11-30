#!/usr/bin/env python3
# Copyright (c) The OpenPQC project authors
# SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
"""Measure the GPU backends' launch variants against the library's kernels on one device.

    measure_variants.py BUILD_TREE [--device N] [--out DIR] [--schemes mlkem,mldsa,slhdsa] [--quick]
                                   [--sizes 1,64,4096] [--trials N] [--passes N] [--tolerance 0.05]
                                   [--cool-to C]

The backends take their launch variants on every GPU, and the sizes at which the variants change what they
launch were fitted on one. This script shows what they do on device N of a build tree with
OPENPQC_PERF_EXPERIMENTS and the benchmarks (N: the index of opqc_sycl_device_name, as the GPU tests print it;
default: the default device): it runs the three experiment programs, which time every operation on every variant
in calls of one size after another, on any device (on one that is no GPU too, where a context of the library
keeps the library's kernels for some variants), and compares each variant's median time with the library's
(variant 0) from the same run.

It writes the programs' CSV files and summary.md to DIR (default: variants-<device>-<implementation>), and
prints the summary: for every size the time of each variant as a multiple of the library's, and for every
variant whether a call of any size was slower by more than the tolerance (default 5 %). Exit status 0 if no
variant was slower anywhere, 1 if one was, 2 if a program failed.

The sizes include those at which the variants change what they launch (16 operations per compute unit; 4
signatures and 48 work-items for ML-DSA's in-step kernels). --quick: one parameter set per scheme and fewer
sizes, for a first look; --sizes: these sizes for every scheme (a slow device). A device that other work is
using gives figures that mean little: close what else uses it, and repeat a row that looks odd (--schemes, and
the programs' own arguments, at the head of bench/gpu/exp_*_sycl.cpp).
"""
import argparse
import csv
import datetime
import io
import os
import re
import subprocess
import sys

VARIANTS = "0,1,2,3"
# program, the parameter sets, the sizes of the calls, and the arguments after (set, sizes) up to the device
SCHEMES = {
    "mlkem": {
        "program": "exp_mlkem_launch_sycl", "name": "ML-KEM-%s", "sets": ["512", "768", "1024"], "quick": ["768"],
        "sizes": "1,32,128,512,768,1024,4096,32768", "quick_sizes": "1,128,768,4096",
        "variants": {"1": "the PRF outputs in one launch", "2": "stages side by side in one launch", "3": "both"},
    },
    "mldsa": {
        "program": "exp_mldsa_launch_sycl", "name": "ML-DSA-%s", "sets": ["44", "65", "87"], "quick": ["65"],
        "sizes": "1,4,16,48,128,512,768,1024,4096", "quick_sizes": "1,48,768,4096",
        "variants": {"1": "stages in one launch", "2": "hints and challenge in step", "3": "both"},
    },
    "slhdsa": {
        "program": "exp_slhdsa_verify_sycl", "name": "SLH-DSA set %s", "sets": None, "quick": None,
        "sizes": "1,16,64,512,4096", "quick_sizes": "64,512",
        "variants": {"1": "Verify's own launch size", "2": "a team of work-items per signature", "3": "both"},
    },
}


def cache_value(tree, name):
    try:
        with open(os.path.join(tree, "CMakeCache.txt")) as f:
            for line in f:
                m = re.match(r"%s(?::\w+)?=(.*)$" % re.escape(name), line)
                if m:
                    return m.group(1).strip()
    except OSError:
        sys.exit("%s is not a CMake build tree (no CMakeCache.txt)" % tree)
    return None


def command(scheme, program, parameter_set, sizes, options):
    """The program's arguments, in the order of the usage line at the head of its source."""
    device = str(options.device)
    passes, trials, cool = str(options.passes), str(options.trials), str(options.cool_to)
    if scheme == "mlkem":       # level batches passes trials cool_to_c device ops variants
        return [program, parameter_set, sizes, passes, trials, cool, device, "keygen,encaps,decaps", VARIANTS]
    if scheme == "mldsa":       # level batches passes trials cool_to_c device ops variants lanes modes
        return [program, parameter_set, sizes, passes, trials, cool, device, "keygen,sign,verify", VARIANTS, "1",
                "kernel"]
    # set sizes variants teams max_batch lanes passes trials cool_to_c device modes
    return [program, parameter_set, sizes, VARIANTS, "0", "0", "1", passes, trials, cool, device, "kernel"]


def run(arguments):
    """The CSV that the program prints, what it wrote to stderr, and the line of it that names the device."""
    print("  " + " ".join(os.path.basename(a) if i == 0 else a for i, a in enumerate(arguments)), file=sys.stderr)
    done = subprocess.run(arguments, capture_output=True, text=True)
    if done.returncode != 0:
        print("%s failed (%d):\n%s" % (" ".join(arguments), done.returncode, done.stderr[-2000:]), file=sys.stderr)
        sys.exit(2)
    start = done.stdout.find("impl,")
    if start < 0:
        print("%s printed no CSV" % " ".join(arguments), file=sys.stderr)
        sys.exit(2)
    device = re.search(r"^# (.* on .*)$", done.stderr, re.M)
    return done.stdout[start:], done.stderr, device.group(1) if device else "an unnamed device"


def seconds(value):
    value = float(value)
    for unit, scale in (("s", 1.0), ("ms", 1e-3), ("µs", 1e-6)):
        if value >= scale:
            return "%.3g %s" % (value / scale, unit)
    return "%.3g ns" % (value / 1e-9)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("tree")
    parser.add_argument("--device", type=int, default=-1)
    parser.add_argument("--out")
    parser.add_argument("--schemes", default="mlkem,mldsa,slhdsa")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--sizes")
    parser.add_argument("--trials", type=int, default=7)
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--tolerance", type=float, default=0.05)
    parser.add_argument("--cool-to", type=int, default=0, metavar="C")
    options = parser.parse_args()

    tree = os.path.abspath(options.tree)
    if (cache_value(tree, "OPENPQC_PERF_EXPERIMENTS") or "").upper() not in ("ON", "1", "TRUE", "YES"):
        sys.exit("%s: not built with -DOPENPQC_PERF_EXPERIMENTS=ON" % tree)
    schemes = [s for s in options.schemes.split(",") if s]
    for scheme in schemes:
        if scheme not in SCHEMES:
            sys.exit("--schemes: %s is not one of %s" % (scheme, ", ".join(SCHEMES)))
    slh_sets = [s.strip() for s in (cache_value(tree, "OPENPQC_SLHDSA_SYCL_SETS") or "").split(",") if s.strip()]
    if not slh_sets or slh_sets == ["all"]:
        slh_sets = [str(i) for i in range(1, 13)]

    runs = []
    for scheme in schemes:
        spec = SCHEMES[scheme]
        program = os.path.join(tree, "bench", spec["program"])
        if not os.path.exists(program):
            sys.exit("%s: not built (the benchmarks: -DOPENPQC_BUILD_BENCHMARKS=ON)" % program)
        sets = spec["sets"] or slh_sets
        if options.quick:
            sets = spec["quick"] or sets[:1]
        sizes = options.sizes or (spec["quick_sizes"] if options.quick else spec["sizes"])
        runs += [(scheme, parameter_set, command(scheme, program, parameter_set, sizes, options))
                 for parameter_set in sets]
    print("measuring %d parameter set%s ..." % (len(runs), "" if len(runs) == 1 else "s"), file=sys.stderr)

    results, device, out = [], None, options.out
    for scheme, parameter_set, arguments in runs:
        text, log, told = run(arguments)
        if device is None:
            device = told
            if out is None:      # named after the device and the SYCL implementation, which the program tells
                implementation, _, name = device.partition(" on ")
                out = "variants-%s-%s" % (re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-").lower(),
                                          re.sub(r"[^A-Za-z0-9]+", "", implementation).lower())
            os.makedirs(out, exist_ok=True)
        for suffix, content in ((".csv", text), (".log", log)):
            with open(os.path.join(out, "%s_%s%s" % (scheme, parameter_set, suffix)), "w") as f:
                f.write(content)
        results.append((scheme, parameter_set, list(csv.DictReader(io.StringIO(text)))))

    # the summary
    lines = ["# Launch variants against the library's kernels", "",
             "%s, measured %s with `bench/measure_variants.py` (%d trials in each of %d passes; medians)." %
             (device, datetime.date.today().isoformat(), options.trials, options.passes), "",
             "Each cell: the time of a call on the variant as a multiple of its time on the library's kernels "
             "(variant 0, whose time is in its own column). Over %.2f: slower." % (1 + options.tolerance), ""]
    slower = {}                # (scheme, variant) -> [(set, operation, size, ratio)]
    worst = {}
    for scheme, parameter_set, rows in results:
        spec = SCHEMES[scheme]
        lines += ["## " + spec["name"] % parameter_set, "",
                  "| Operation | Size of the call | Library | Variant 1 | Variant 2 | Variant 3 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"]
        table = {}
        for row in rows:
            if row.get("mode", "kernel") != "kernel":
                continue
            table[(row["op"], int(row["batch"]), row["variant"])] = float(row["median_s"])
        for operation, size in sorted({(op, size) for op, size, _ in table}, key=lambda k: (k[0], k[1])):
            library = table.get((operation, size, "0"))
            if not library:
                continue
            cells = []
            for variant in ("1", "2", "3"):
                time = table.get((operation, size, variant))
                if time is None:
                    cells.append("")
                    continue
                ratio = time / library
                worst[(scheme, variant)] = max(worst.get((scheme, variant), 0.0), ratio)
                if ratio > 1 + options.tolerance:
                    slower.setdefault((scheme, variant), []).append((parameter_set, operation, size, ratio))
                digits = "%.3f" if ratio < 0.095 else "%.2f"      # 0.004, not 0.00
                cells.append("**%s**" % (digits % ratio) if ratio > 1 + options.tolerance else digits % ratio)
            lines.append("| %s | %d | %s | %s |" % (operation, size, seconds(library), " | ".join(cells)))
        lines.append("")
    lines += ["## Verdict", ""]
    for scheme in schemes:
        spec = SCHEMES[scheme]
        for variant in ("1", "2", "3"):
            if (scheme, variant) not in worst:
                continue
            title = "%s variant %s (%s)" % (spec["name"].split("-%s")[0].replace(" set %s", ""), variant,
                                             spec["variants"][variant])
            bad = slower.get((scheme, variant))
            if not bad:
                lines.append("- %s: no slower than the library's kernels at any size (at most %.2f times its time)." %
                             (title, worst[(scheme, variant)]))
            else:
                worst_first = sorted(bad, key=lambda b: -b[3])[:6]
                lines.append("- %s: **slower** in %d of the calls, by up to %.2f times: %s." %
                             (title, len(bad), worst_first[0][3],
                              "; ".join("%s %s of %d (%.2f)" % (spec["name"] % s, op, size, r)
                                        for s, op, size, r in worst_first)))
    lines.append("")
    text = "\n".join(lines)
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write(text)
    print(text)
    print("written to %s" % out, file=sys.stderr)
    return 1 if slower else 0


if __name__ == "__main__":
    sys.exit(main())
