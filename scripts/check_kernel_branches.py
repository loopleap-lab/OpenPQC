#!/usr/bin/env python3
# Copyright (c) The OpenPQC project authors
# SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
"""Check the compiled GPU kernels (NVIDIA PTX) for branches, addresses and divisions that depend on data.

    check_kernel_branches.py [--policy FILE] [--report] [--keep DIR] [--partial] [--skip-without-ptx]
                             [--dpcpp-link TREE[:TARGET]]... [--acpp-run COMMAND]... [PTX]...

Where the PTX comes from:
    PTX                    a file of PTX text, or a directory searched for such files (the *.s of DPC++, the
                           *.jit of AdaptiveCpp's kernel cache; files that are not PTX are passed over)
    --dpcpp-link TREE      a DPC++ build tree for an NVIDIA GPU: links TARGET (default openpqc_sycl, the GPU
                           library) once more with -save-temps, into a directory of its own, so that the
                           driver keeps the PTX it hands to ptxas. The tree is not changed.
    --acpp-run COMMAND     AdaptiveCpp generates PTX when a kernel first runs on an NVIDIA GPU: runs COMMAND (a
                           program with its arguments, after any NAME=VALUE settings for its environment) with
                           a kernel cache of its own (ACPP_APPDB_DIR) and takes the PTX of the kernels that ran.
                           --skip-without-ptx: exit status 77 if the commands left none (no NVIDIA GPU).
    --keep DIR             keep that PTX in DIR (default: a temporary directory, removed at the end)

What it does. A value is *data* if it was loaded from device memory (global, shared, or the kernel's stack)
or computed from such a value; everything else comes from the launch: the work-item's indices, the kernel's
arguments, constants and constant tables. For every kernel the script finds
    branch       a conditional or indirect branch, or a predicated instruction, whose condition is data
    address      a load or store whose address is data
    division     a div or rem with an operand that is data (their time depends on the operands)
and names each by what it is, not where it is: a branch by its comparisons ("lt.u32(data, 3329)"), an address
by the access ("st.global"). Functions that a kernel calls count with it.

The script cannot tell secret data from public data, so it does not decide alone. The policy file (default:
kernel_branches.policy beside this script) names every kernel by the functions whose work it does, one line
each:
    library  KERNEL                     a kernel of the library held to nothing: a reference for other lines
    bounded  KERNEL <= KERNEL + ...     a kernel held to others: every finding must be one that the named
                                        library kernels have, and no more of it than they have together
    bounded  KERNEL <= nothing          a kernel that may have no finding at all
    bounded  KERNEL <= ... + [2 branch eq.b64(data, 0)]
                                        findings that the line itself allows, with the reason in a comment
    bounded  KERNEL <= ... + [any branch with lt.u32(data, 256)]
                                        any number of branches whose condition has that comparison
    public   KERNEL                     a kernel that handles no secret: its findings are not held against it
    optional library KERNEL ...         a line for a kernel that only some builds have (FIPS 140-3 mode)
A KERNEL is the functions whose lambdas it runs, f<P> & g<P, true> (a capital letter stands for any template
argument, the same one along the line; f alone for any arguments; A | B for a kernel that DPC++ and
AdaptiveCpp name differently). Functions are named without their namespaces, except those of a backend's
namespace `experiment`, should one have it again: experiment::f<P>. After a line "scheme ML_KEM", P stands for that
scheme's parameter sets only. A comment starts with "# ".
The check fails for a bounded kernel with a finding that its library kernels lack, a kernel that no line names,
two kernels with one name, a line that names no kernel, and a line that names kernels of one parameter set of a
scheme but not of another that the input has (--partial: the last two are not failures, for input that holds
only some kernels).

Limits. This reads the PTX that the compiler produces; ptxas turns it into machine code, which is not read.
The analysis does not follow the order of the instructions: a register is data if any instruction that
writes it makes it so. A bounded kernel is compared with the kernels its line names, so a library kernel that
leaks is not found here. Device code for other GPUs (SPIR-V) and for CPU devices is not covered.

--report prints every kernel's findings. Exit status 0 if the check passes, 1 if it fails, 2 for input it
cannot use.
"""
import argparse
import collections
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

# --- PTX -------------------------------------------------------------------------------------------------

NO_DESTINATION = {"st", "bra", "brx", "call", "ret", "exit", "trap", "bar", "membar", "nop", "pmevent",
                  "prefetch", "prefetchu", ":label"}
TRANSFERS = {"bra", "brx", "ret", "exit", "trap"}
CARRY_OUT = re.compile(r"\.cc(\.|$)")
CARRY_IN = {"addc", "subc", "madc"}
EMPTY = frozenset()


class Instruction:
    __slots__ = ("line", "predicate", "op", "base", "operands")

    def __init__(self, line, predicate, op, operands):
        self.line, self.predicate, self.op, self.operands = line, predicate, op, operands
        self.base = op.split(".", 1)[0]


class Function:
    def __init__(self, name, kernel, path, line):
        self.name, self.kernel, self.path, self.line = name, kernel, path, line
        self.params = []          # the names of its parameters, in order
        self.instructions = []


class Module:
    def __init__(self, path):
        self.path = path
        self.functions = []
        self.tables = set()       # module-level variables with an initializer: constant tables
        self.shared = set()       # module-level variables in shared memory


def split_operands(text):
    out, depth, current = [], 0, ""
    for ch in text:
        if ch in "{[(":
            depth += 1
        elif ch in "}])":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(current.strip())
            current = ""
        else:
            current += ch
    if current.strip():
        out.append(current.strip())
    return out


HEADER = re.compile(r"^(?:\.(?:weak|visible|extern)\s+)*\.(entry|func)\s+(?:\([^)]*\)\s*)?([A-Za-z_$][\w$.]*)\s*(\(?)")
PARAMETER = re.compile(r"^\.param\s+.*?([A-Za-z_$][\w$.]*)(?:\[\d*\])?\s*,?\s*$")
VARIABLE = re.compile(r"^(?:\.(?:weak|visible|extern|common)\s+)*\.(global|const|shared)\s+.*?([A-Za-z_$][\w$.]*)"
                      r"(?:\[\d*\])?\s*(=|;|$)")
PREDICATED = re.compile(r"^@!?(%\w+)\s+(.*)$")


def is_ptx(path):
    try:
        with open(path, "rb") as f:
            head = f.read(4096)
    except OSError:
        return False
    return b"\n.version" in head and b"\n.target" in head and b"\n.address_size" in head


def parse(path):
    """The functions of one PTX file."""
    module = Module(path)
    function, header = None, None
    with open(path, errors="replace") as f:
        for number, raw in enumerate(f, 1):
            line = raw.split("//", 1)[0].strip()
            if not line:
                continue
            if function is None:
                if header is not None:          # a parameter list: a body follows it, or ";" for a declaration
                    m = PARAMETER.match(line)
                    if m:
                        header.params.append(m.group(1))
                    elif line.startswith("{"):
                        function, header = header, None
                    elif line.startswith(";") or line.endswith(";"):
                        header = None
                    continue
                m = HEADER.match(line)
                if m:
                    header = Function(m.group(2), m.group(1) == "entry", path, number)
                    continue
                m = VARIABLE.match(line)
                if m:
                    if m.group(1) == "shared":
                        module.shared.add(m.group(2))
                    elif m.group(3) == "=" or m.group(1) == "const":
                        module.tables.add(m.group(2))
                continue
            if raw.startswith("}"):             # the brace of a call sequence is indented
                module.functions.append(function)
                function = None
                continue
            if line.endswith(":"):              # a label: where branches go
                function.instructions.append(Instruction(number, None, ":label", [line[:-1].strip()]))
                continue
            if line[0] in ".{}" or not line.endswith(";"):
                continue                        # directives, the braces of a call sequence
            text = line[:-1].strip()
            predicate = None
            m = PREDICATED.match(text)
            if m:
                predicate, text = m.group(1), m.group(2)
            parts = text.split(None, 1)
            function.instructions.append(
                    Instruction(number, predicate, parts[0], split_operands(parts[1]) if len(parts) > 1 else []))
    if function is not None or header is not None:
        raise SystemExit("%s: ends inside a function" % path)
    return module


def registers(operand):
    """The registers that an operand names: itself, the members of {a, b}, those of the address [a+8], or the
    register and the predicate of a shuffle's result, d|p."""
    if operand.startswith("%") and "|" not in operand:
        return (operand,)
    if operand[:1] in "{[%":
        return tuple(t for t in re.split(r"[\[\]{}+,|\s]+", operand) if t.startswith("%"))
    return ()


def address(operand):
    """[base+offset] as (registers, symbol or None, offset or None)."""
    inside = operand.strip()[1:-1]
    parts = [p.strip() for p in inside.split("+")]
    regs = tuple(p for p in parts if p.startswith("%"))
    symbols = [p for p in parts if re.match(r"[A-Za-z_$]", p)]
    numbers = [p for p in parts if re.match(r"-?\d", p)]
    offset = None
    if len(parts) == 1:
        offset = 0
    elif len(parts) == 2 and len(numbers) == 1:
        offset = int(numbers[0], 0)
    return regs, (symbols[0] if symbols else None), offset


def immediate(operand):
    """The value of an integer immediate, or None."""
    if re.fullmatch(r"-?(?:0[xX][0-9a-fA-F]+|\d+)U?", operand):
        return int(operand.rstrip("U"), 0)
    return None


# --- which values are data ---------------------------------------------------------------------------------

class Finding:
    __slots__ = ("kind", "what", "line", "origins")

    def __init__(self, kind, what, line, origins):
        self.kind, self.what, self.line, self.origins = kind, what, line, origins


KNOWN = {"mov", "cvt", "cvta", "and", "or", "xor", "not", "cnot", "neg", "abs", "add", "sub", "mul", "mul24",
         "mad", "mad24", "sad", "div", "rem", "min", "max", "shl", "shr", "shf", "setp", "selp", "slct", "bfe",
         "bfi", "bfind", "brev", "clz", "popc", "prmt", "addc", "subc", "madc", "vote", "shfl", "szext", "bmsk"}
WIDTH = {"8": 1, "16": 2, "32": 4, "64": 8}
GENERATE, ALWAYS, STACK_LOAD, STACK_STORE, ARGUMENT, CALL, NOTHING = range(7)


def width(op):
    """The bytes that a load or store touches: ld.global.v4.b32 -> 16."""
    parts = op.split(".")
    size = WIDTH.get(parts[-1][1:], 8)
    for part in parts:
        if re.fullmatch(r"v[234]", part):
            size *= int(part[1])
    return size


class Analysis:
    """Which registers of a function hold data, and where.

    Two passes. The first does not follow the order of the instructions; it finds what each pointer is derived
    from (roots: a kernel argument, the stack, shared memory, a constant table) and, for the report, where the
    data in a register may have come from (origins). The second follows the control flow: for every instruction
    it has the set of registers that hold data on some path to it. A register written from constants is clean
    from there on, whatever it held before."""

    def __init__(self, function, module, argument_data):
        self.f, self.m = function, module
        self.argument_data = argument_data    # for a function that is not a kernel: the parameters given data
        self.origins, self.roots = {}, {}
        self.slots = {}                       # first pass: stack offset -> (origins, roots) stored there
        self.blob = (EMPTY, EMPTY)            # stored through a stack address that is not a plain offset
        self.shared = EMPTY                   # the origins of what was stored to shared memory
        self.calls = {}                       # callee -> the arguments (by position) that were given data
        self.unknown = collections.Counter()  # opcodes taken as "the first operand is written from the others"
        self.parameter = {name: k for k, name in enumerate(function.params)}
        self.definitions = collections.defaultdict(list)
        for ins in function.instructions:
            if ins.base not in NO_DESTINATION and ins.operands:
                for r in registers(ins.operands[0]):
                    self.definitions[r].append(ins)
        self.changed = True
        while self.changed:
            self.changed = False
            self.sweep()
        self.found = self.flow()

    # --- first pass ---

    def write(self, register, origins, roots):
        if not origins <= self.origins.get(register, EMPTY):
            self.origins[register] = self.origins.get(register, EMPTY) | origins
            self.changed = True
        if not roots <= self.roots.get(register, EMPTY):
            self.roots[register] = self.roots.get(register, EMPTY) | roots
            self.changed = True

    def of(self, operands):
        """The origins and the roots of the values that the operands name."""
        origins, roots = EMPTY, EMPTY
        for operand in operands:
            regs = registers(operand)
            for reg in regs:
                origins |= self.origins.get(reg, EMPTY)
                roots |= self.roots.get(reg, EMPTY)
            if not regs and re.match(r"[A-Za-z_$]", operand):     # the address of a variable
                roots |= frozenset([self.symbol(operand)])
        return origins, roots

    def symbol(self, name):
        if name.startswith("__local_depot"):
            return "stack"
        if name in self.m.shared:
            return "shared"
        if name in self.m.tables:
            return "table"
        return "variable " + name

    def place(self, ins, operand):
        """Where a load or store goes: (origins of the address, kinds of memory, stack offset or None)."""
        regs, symbol, offset = address(operand)
        origins, roots = self.of(regs)
        if symbol:
            roots |= frozenset([self.symbol(symbol)])
        if ".local" in ins.op:
            roots |= frozenset(["stack"])
        if ".shared" in ins.op:
            roots |= frozenset(["shared"])
        plain = offset is not None and (symbol or regs in (("%SP",), ("%SPL",))) and roots == frozenset(["stack"])
        return origins, roots, (offset if plain else None)

    def load(self, ins, operand):
        origins, roots, slot = self.place(ins, operand)
        out_roots = EMPTY
        if not roots:
            origins |= frozenset(["memory"])
        for root in roots:
            if root == "stack":
                stored = [self.blob] + ([self.slots.get(slot, (EMPTY, EMPTY))] if slot is not None
                                        else list(self.slots.values()))
                for stored_origins, stored_roots in stored:
                    origins |= stored_origins
                    out_roots |= stored_roots
            elif root == "shared":
                origins |= frozenset(["shared memory"]) | self.shared
            elif root != "table":
                origins |= frozenset(["the memory behind " + root])
        return origins, out_roots

    def store(self, ins, operand, origins, roots):
        _, places, slot = self.place(ins, operand)
        if "stack" in places:
            if slot is not None:
                old = self.slots.get(slot, (EMPTY, EMPTY))
                new = (old[0] | origins, old[1] | roots)
                if new != old:
                    self.slots[slot] = new
                    self.changed = True
            else:
                new = (self.blob[0] | origins, self.blob[1] | roots)
                if new != self.blob:
                    self.blob = new
                    self.changed = True
        if "shared" in places and not origins <= self.shared:
            self.shared |= origins
            self.changed = True

    def sweep(self):
        for ins in self.f.instructions:
            base, ops = ins.base, ins.operands
            condition = self.origins.get(ins.predicate, EMPTY) if ins.predicate else EMPTY
            if base in ("ld", "ldu"):
                if "param" in ins.op:
                    _, name, offset = address(ops[1])
                    k = self.parameter.get(name)
                    if k is None:
                        origins, roots = frozenset(["the result of a call"]), EMPTY
                    elif self.f.kernel:
                        origins, roots = EMPTY, frozenset(["argument %d%s" % (k, "+%d" % offset if offset else "")])
                    else:
                        origins = frozenset(["a value its caller passed"]) if k in self.argument_data else EMPTY
                        roots = frozenset(["parameter %d" % k])
                else:
                    origins, roots = self.load(ins, ops[1])
                for reg in registers(ops[0]):
                    self.write(reg, origins | condition, roots)
            elif base == "st":
                if "param" not in ins.op:
                    origins, roots = self.of(ops[1:])
                    self.store(ins, ops[0], origins | condition, roots)
            elif base == "atom":
                origins, roots = self.load(ins, ops[1])
                value, value_roots = self.of(ops[2:])
                self.store(ins, ops[1], value | condition, value_roots)
                self.write(ops[0], origins | condition, roots)
            elif base in NO_DESTINATION:
                pass
            elif ops:
                if base not in KNOWN:
                    self.unknown[base] += 1
                origins, roots = self.of(ops[1:])
                if base in CARRY_IN:
                    origins |= self.origins.get("carry", EMPTY)
                for reg in registers(ops[0]):
                    self.write(reg, origins | condition, roots)
                if CARRY_OUT.search(ins.op):
                    self.write("carry", origins | condition, EMPTY)

    # --- second pass ---

    def flow(self):
        instructions = self.f.instructions
        bits = {}

        def mask(regs):
            m = 0
            for reg in regs:
                m |= 1 << bits.setdefault(reg, len(bits))
            return m

        def sources(operands):
            return mask([reg for operand in operands for reg in registers(operand)])

        code = []
        for ins in instructions:
            base, ops = ins.base, ins.operands
            condition = mask([ins.predicate]) if ins.predicate else 0
            if base in ("ld", "ldu"):
                destination = mask(registers(ops[0]))
                if "param" in ins.op:
                    k = self.parameter.get(address(ops[1])[1])
                    data = k is None or (not self.f.kernel and k in self.argument_data)
                    code.append((ALWAYS if data else GENERATE, destination, 0, condition))
                else:
                    _, places, slot = self.place(ins, ops[1])
                    where = mask(address(ops[1])[0])
                    if not places or any(p not in ("stack", "table") for p in places):
                        code.append((ALWAYS, destination, 0, condition))    # device memory: data
                    elif "stack" in places:
                        code.append((STACK_LOAD, destination, where, condition, slot, width(ins.op)))
                    else:                                                   # a constant table
                        code.append((GENERATE, destination, where, condition))
            elif base == "st":
                if "param" in ins.op:
                    code.append((ARGUMENT, address(ops[0])[1], sources(ops[1:]), "stack" in self.of(ops[1:])[1]))
                else:
                    _, places, slot = self.place(ins, ops[0])
                    code.append((STACK_STORE, sources(ops[1:]) | condition, slot, width(ins.op))
                                if "stack" in places else (NOTHING,))
            elif base == "atom":
                code.append((ALWAYS, mask(registers(ops[0])), 0, condition))
            elif base == "call":
                names = [o for o in ops if not o.startswith("(")]
                lists = [o for o in ops if o.startswith("(")]
                arguments = [a.strip() for a in lists[-1].strip("()").split(",") if a.strip()] if lists else []
                code.append((CALL, names[0] if names else "?", arguments))
            elif base in NO_DESTINATION or not ops:
                code.append((NOTHING,))
            else:
                destination, read = mask(registers(ops[0])), sources(ops[1:])
                if base in CARRY_IN:
                    read |= mask(["carry"])
                if CARRY_OUT.search(ins.op):
                    destination |= mask(["carry"])
                code.append((GENERATE, destination, read, condition))

        # basic blocks
        labels, starts = {}, {0}
        for i, ins in enumerate(instructions):
            if ins.op == ":label":
                labels[ins.operands[0]] = i
                starts.add(i)
            elif ins.base in TRANSFERS:
                starts.add(i + 1)
        starts = sorted(s for s in starts if s < len(instructions))
        number = {s: n for n, s in enumerate(starts)}
        ends = starts[1:] + [len(instructions)]
        successors = []
        for n, end in enumerate(ends):
            last = instructions[end - 1]
            out = [n + 1] if n + 1 < len(starts) else []
            if last.base == "bra":
                target = labels.get(last.operands[0])
                if target is None:
                    raise SystemExit("%s:%d: a branch to a label that the function does not have" % (self.f.path, last.line))
                out = [number[target]] + (out if last.predicate else [])
            elif last.base == "brx":                      # a jump table: any block
                out = list(range(len(starts)))
            elif last.base in ("ret", "exit", "trap") and not last.predicate:
                out = []
            successors.append(out)

        stack_data = set()                    # the bytes of the stack that hold data
        memory = {"anywhere": False, "changed": False}

        def run(n, state, visit=None):
            """The registers that hold data after block n, from those before it."""
            pending = {}
            for i in range(starts[n], ends[n]):
                step = code[i]
                if visit:
                    visit(i, state)
                kind = step[0]
                if kind == GENERATE:
                    if state & step[2] or state & step[3]:
                        state |= step[1]
                    elif not step[3]:
                        state &= ~step[1]
                elif kind == ALWAYS:
                    state |= step[1]
                elif kind == STACK_LOAD:
                    data = bool(state & step[2] or state & step[3] or memory["anywhere"])
                    if not data:
                        data = bool(stack_data) if step[4] is None else any(
                                b in stack_data for b in range(step[4], step[4] + step[5]))
                    if data:
                        state |= step[1]
                    elif not step[3]:
                        state &= ~step[1]
                elif kind == STACK_STORE:
                    if state & step[1]:
                        if step[2] is None:
                            if not memory["anywhere"]:
                                memory["anywhere"] = memory["changed"] = True
                        else:
                            new = set(range(step[2], step[2] + step[3])) - stack_data
                            if new:
                                stack_data.update(new)
                                memory["changed"] = True
                elif kind == ARGUMENT:
                    pending[step[1]] = (bool(state & step[2]), step[3])
                elif kind == CALL:
                    given = self.calls.setdefault(step[1], set())
                    for k, name in enumerate(step[2]):
                        data, to_stack = pending.get(name, (False, False))
                        if data:
                            given.add(k)
                        if to_stack and not memory["anywhere"]:   # the callee may write what it likes there
                            memory["anywhere"] = memory["changed"] = True
                    pending = {}
            return state

        before = [None] * len(starts)
        if starts:
            before[0] = 0
        while True:
            memory["changed"] = False
            work = [n for n in range(len(starts)) if before[n] is not None]
            queued = set(work)
            while work:
                n = work.pop()
                queued.discard(n)
                after = run(n, before[n])
                for m in successors[n]:
                    merged = after if before[m] is None else before[m] | after
                    if merged != before[m]:
                        before[m] = merged
                        if m not in queued:
                            queued.add(m)
                            work.append(m)
            if not memory["changed"]:
                break

        # the findings, with the registers as they are before each instruction
        comparison, raw = {}, []

        def is_data(state, operand):
            return bool(state & sources([operand]))

        def describe(state, operand):
            value = immediate(operand)
            if value is not None:
                return value
            if registers(operand):
                return "data" if is_data(state, operand) else "launch"
            return operand

        def visit(i, state):
            ins = instructions[i]
            base, ops = ins.base, ins.operands
            if base == "setp" and len(ops) >= 3:
                comparison[id(ins)] = self.comparison(ins, describe(state, ops[1]), describe(state, ops[2]))
            if ins.predicate and is_data(state, ins.predicate):
                raw.append(("branch", ins, None))
            if base == "brx" and ops and is_data(state, ops[0]):
                raw.append(("branch", ins, "indirect"))
            if base in ("ld", "ldu", "st", "atom") and "param" not in ins.op:
                operand = ops[0] if base == "st" else ops[1]
                if state & mask(address(operand)[0]):
                    space = [s for s in ("global", "shared", "local", "const") if "." + s in ins.op]
                    raw.append(("address", ins, "%s.%s" % (base, space[0] if space else "any")))
            if base in ("div", "rem") and state & sources(ops[1:]):
                raw.append(("division", ins,
                            "%s(%s)" % (ins.op, ", ".join(str(describe(state, o)) for o in ops[1:]))))

        for n in range(len(starts)):
            if before[n] is not None:
                run(n, before[n], visit)

        def condition(predicate, seen=()):
            """The comparisons that make a predicate register."""
            out = set()
            for ins in self.definitions.get(predicate, ()):
                if ins.base == "setp":
                    out.add(comparison.get(id(ins), ins.op))
                    extra = ins.operands[3:]
                else:
                    extra = ins.operands[1:]
                    if not any(r.startswith("%p") for o in extra for r in registers(o)):
                        out.add(ins.op)
                for operand in extra:
                    for reg in registers(operand):
                        if reg.startswith("%p") and reg not in seen:
                            out |= condition(reg, seen + (predicate,))
            return out or {"?"}

        found = []
        for kind, ins, what in raw:
            if what is None:
                what = " | ".join(sorted(condition(ins.predicate)))
                if ins.base not in TRANSFERS:
                    what = "predicated %s: %s" % (ins.base, what)
            operands = [ins.predicate] if kind == "branch" and ins.predicate else list(
                    address(ins.operands[0 if ins.base == "st" else 1])[0]) if kind == "address" else ins.operands[1:]
            found.append(Finding(kind, what, ins.line, self.of(operands)[0] or frozenset(["?"])))
        return found

    @staticmethod
    def comparison(ins, a, b):
        """setp.lt.u32 %p, %r1, 3329 as "lt.u32(data, 3329)": the same name for a test and its opposite."""
        parts = ins.op.split(".")
        how, kind = (parts[1], parts[2]) if len(parts) > 2 else ("?", "?")
        how = {"ne": "eq", "ge": "lt", "lo": "lt", "hs": "lt", "le": "gt", "hi": "gt", "ls": "gt"}.get(how, how)
        if isinstance(a, int) and not isinstance(b, int):     # the constant on the right
            a, b = b, a
            how = {"lt": "gt", "gt": "lt"}.get(how, how)
        if how == "gt" and isinstance(b, int):                # x > c is the opposite of x < c + 1
            how, b = "lt", b + 1
        return "%s.%s(%s, %s)" % (how, kind, a, b)

    def findings(self):
        return self.found


def analyse(module):
    """{function name: Analysis}, with the data that callers give to the functions that are not kernels."""
    argument_data = {f.name: set() for f in module.functions}
    for _ in range(8):
        analyses = {f.name: Analysis(f, module, argument_data[f.name]) for f in module.functions}
        changed = False
        for a in analyses.values():
            for callee, given in a.calls.items():
                if callee in argument_data and not given <= argument_data[callee]:
                    argument_data[callee] |= given
                    changed = True
        if not changed:
            return analyses
    raise SystemExit("%s: the calls did not settle" % module.path)


# --- kernels, by the functions whose work they do ----------------------------------------------------------

# Launch helpers and glue: a kernel is named by the other functions whose lambdas it runs.
WRAPPERS = {"for_each_item", "for_each_team", "for_each_item_2", "for_each_team_and_items", "together",
            "launch_kernel", "launch_command_group", "parallel_for", "ndrange_parallel_for",
            "__acpp_sscp_kernel", "operator"}
IDENTIFIER = re.compile(r"[A-Za-z_]\w*")
PARAMETER_SET = re.compile(r"\b(ML_KEM|ML_DSA|SLH_DSA_SHA2|SLH_DSA_SHAKE)_(\w+)")


def balanced(text, start, opening, closing):
    """text[start] == opening: the index after the bracket that closes it, or -1."""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == opening:
            depth += 1
        elif text[i] == closing:
            depth -= 1
            if depth == 0:
                return i + 1
    return -1


def split_arguments(text):
    out, depth, current = [], 0, ""
    for ch in text:
        if ch in "<({":
            depth += 1
        elif ch in ">)}":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(current.strip())
            current = ""
        else:
            current += ch
    if current.strip():
        out.append(current.strip())
    return out


def closure_at(name, m):
    """`f<args>(parameters)::{lambda(...)#n}` starting at the identifier match m: (end, "f<args>#n"), or None.
    A lambda inside the lambda (::operator()(...) const::{lambda(...)#k}) belongs to it. An extern "C" function
    has no parameter list in its lambdas' names."""
    if m.group(0) in ("const", "operator"):
        return None
    i = m.end()
    arguments = None
    if i < len(name) and name[i] == "<":
        j = balanced(name, i, "<", ">")
        if j < 0:
            return None
        arguments, i = name[m.end() + 1:j - 1], j
    if i < len(name) and name[i] == "(":
        i = balanced(name, i, "(", ")")
    numbers = []
    while i > 0:
        unnamed = re.compile(r"(?: const)?::\$_(\d+)").match(name, i)   # clang, for a function that is no template:
        k = re.compile(r"(?: const)?::\{lambda\(").match(name, i)       # $_0 is its first lambda
        if unnamed:
            numbers.append(str(int(unnamed.group(1)) + 1))
            i = unnamed.end()
        elif k:
            e = balanced(name, k.end() - 1, "(", ")")
            n = re.compile(r"#(\d+)\}").match(name, e) if e > 0 else None
            if not n:
                return None
            numbers.append(n.group(1))
            i = n.end()
        else:
            break
        again = re.compile(r"::operator\(\)").match(name, i)
        if not again or name[again.end():again.end() + 1] != "(":
            break
        i = balanced(name, again.end(), "(", ")")
    if not numbers:
        return None
    text = m.group(0) + ("<%s>" % arguments if arguments is not None else "")
    if any(n != "1" for n in numbers):
        text += "#" + ".".join(numbers)
    return i, text


QUALIFIERS = re.compile(r"(?:[A-Za-z_]\w*::)+$")


def compact(name, qualified=False):
    """A demangled kernel name with every lambda written as the function it is in: f<args>, f<args>#2. Without
    namespaces, except that a function of a backend's namespace `experiment` (should one have it again) keeps that
    name: experiment::f<args>. qualified: with all namespaces."""
    name = name.replace("(anonymous namespace)::", "")
    if not qualified:      # namespaces away; not the $_0 of a lambda, which is no namespace
        name = re.sub(r"(?<![$\w])((?:[A-Za-z_]\w*::)+)(?=[A-Za-z_~])",
                      lambda m: "experiment::" if m.group(1).endswith("experiment::") else "", name)
    while True:
        # the lambda that starts last holds no other lambda that is still spelled out
        for m in reversed(list(IDENTIFIER.finditer(name))):
            found = closure_at(name, m)
            if found:
                prefix = QUALIFIERS.search(name[:m.start()])
                prefix = prefix.group(0) if prefix else ""
                written = "\x00" + (prefix + found[1]).replace("<", "\x01").replace(">", "\x02")
                name = name[:m.start() - len(prefix)] + written + name[found[0]:]
                break
        else:
            return name


def closures(name, qualified=False):
    """The functions whose lambdas a kernel runs, as "f<args>": launch helpers left out. A kernel that is a
    function object, not a lambda, is named by its type."""
    text = compact(name, qualified)
    clean = lambda t: t.replace("\x00", "").replace("\x01", "<").replace("\x02", ">")
    out = set()
    for m in re.finditer(r"\x00((?:[A-Za-z_]\w*::)*)([A-Za-z_]\w*)", text):
        end = m.end()
        if end < len(text) and text[end] == "\x01":
            end = balanced(text, end, "\x01", "\x02")
        number = re.compile(r"#[\d.]+").match(text, end)
        if number:
            end = number.end()
        if m.group(2) not in WRAPPERS:
            out.add(text[m.start():end])
    if not out:
        m = re.search(r"\b\w*parallel_for<", text)       # AdaptiveCpp: __acpp_sscp_kernel<..._parallel_for<F, 1> >
        if m:
            inside = text[m.end():balanced(text, m.end() - 1, "<", ">") - 1]
            return frozenset([clean(split_arguments(inside)[0])])
        return frozenset([clean(text)])
    # a lambda that is only an argument of another function of the kernel is part of that function's name
    top = {c for c in out if not any(c != other and c in other for other in out)}
    return frozenset(clean(c) for c in (top or out))


class Kernel:
    def __init__(self, function, name, key, findings, called, unknown):
        self.function, self.name, self.key = function, name, key
        self.qualified = closures(name, True)   # the same with all namespaces: two kernels must not share a key
        self.findings = findings              # every Finding, those of the functions it calls included
        self.called, self.unknown = called, unknown
        self.count = collections.Counter((f.kind, f.what) for f in findings)

    def where(self):
        return "%s:%d" % (self.function.path, self.function.line)


def demangle(names):
    plain = [re.sub(r"_with_offset$", "", n) for n in names]
    try:
        out = subprocess.run(["c++filt"], input="\n".join(plain), capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as e:
        raise SystemExit("c++filt (binutils) is needed to read the kernels' names: %s" % e)
    return [re.sub(r"^typeinfo name for ", "", line) for line in out.split("\n")][:len(names)]


def kernels_of(module):
    analyses = analyse(module)
    entries = [f for f in module.functions if f.kernel]
    out = []
    for function, name in zip(entries, demangle([f.name for f in entries])):
        findings, called, unknown = [], set(), collections.Counter()
        todo = [function.name]
        while todo:
            name_of = todo.pop()
            a = analyses.get(name_of)
            if a is None:                     # nothing to read: the kernel is not known to be without findings
                unknown["a call of %s, which the PTX does not define" % name_of] += 1
                continue
            unknown += a.unknown
            for finding in a.findings():
                if a.f is not function:
                    finding = Finding(finding.kind, "in a function it calls: " + finding.what, finding.line,
                                      finding.origins)
                findings.append(finding)
            for callee in a.calls:
                if callee not in called:
                    called.add(callee)
                    todo.append(callee)
        out.append(Kernel(function, name, closures(name), findings, called, unknown))
    return out


# --- the policy ------------------------------------------------------------------------------------------

class Term:
    """f or f<a, B, c>: a function with any template arguments, or with these (a capital letter: any, the same
    wherever the line has the letter)."""

    def __init__(self, text, scheme=None):
        m = re.fullmatch(r"((?:experiment::)?[A-Za-z_]\w*)(?:<(.*)>)?(#[\d.]+)?", text.strip())
        if not m:
            raise ValueError("not a function name: %r" % text)
        self.name, self.number, self.scheme = m.group(1), m.group(3) or "", scheme
        self.arguments = None if m.group(2) is None else split_arguments(m.group(2))

    def match(self, closure, bound):
        m = re.fullmatch(r"((?:experiment::)?[A-Za-z_]\w*)(?:<(.*)>)?(#[\d.]+)?", closure)
        if not m or m.group(1) != self.name or (m.group(3) or "") != self.number:
            return None
        if self.arguments is None:
            return bound
        have = split_arguments(m.group(2) or "")
        if len(have) != len(self.arguments):
            return None
        bound = dict(bound)
        for want, got in zip(self.arguments, have):
            if re.fullmatch(r"[A-Z]", want):
                if want == "P" and self.scheme and not got.startswith(self.scheme + "_"):
                    return None
                if bound.setdefault(want, got) != got:
                    return None
            elif want != got:
                return None
        return bound

    def variables(self):
        return {a for a in self.arguments or () if re.fullmatch(r"[A-Z]", a)}


class Pattern:
    """f<P> & g<P>: the kernel that runs the lambdas of exactly these functions. A | B: a kernel that the
    compilers name differently."""

    def __init__(self, text, scheme=None):
        self.text = text.strip()
        self.names = [[Term(t, scheme) for t in name.split("&")] for name in self.text.split("|")]

    def match(self, key, bound=None):
        """The bindings under which the kernel named by key is this pattern's, or None."""
        def assign(terms, left, bound):
            if not terms:
                return bound if not left else None
            for closure in sorted(left):
                now = terms[0].match(closure, bound)
                if now is not None:
                    result = assign(terms[1:], left - {closure}, now)
                    if result is not None:
                        return result
            return None
        for terms in self.names:
            result = assign(terms, set(key), dict(bound or {}))
            if result is not None:
                return result
        return None

    def variables(self):
        return set().union(*(t.variables() for terms in self.names for t in terms))


class Rule:
    def __init__(self, number, kind, pattern, others=(), extra=None, any_with=(), optional=False):
        self.number, self.kind, self.pattern, self.optional = number, kind, pattern, optional
        self.others = list(others)            # bounded: the library kernels it is compared with
        self.extra = extra or collections.Counter()   # bounded: the findings the line itself allows
        self.any_with = list(any_with)        # bounded: (kind, comparison): any number of findings with it
        self.kernels = []                     # the (key, bindings) it named

    def allows(self, what):
        """Whether the line allows any number of the finding `what` = (kind, name)."""
        return any(kind == what[0] and text in [part.strip() for part in what[1].split("|")]
                   for kind, text in self.any_with)


EXTRA = re.compile(r"\[\s*(\d+)\s+(branch|address|division)\s+([^\]]+?)\s*\]")
ANY = re.compile(r"\[\s*any\s+(branch|address|division)\s+with\s+([^\]]+?)\s*\]")


def read_policy(path):
    rules, scheme = [], None
    with open(path) as f:
        for number, raw in enumerate(f, 1):
            line = re.sub(r"(^|\s)#(\s.*)?$", "", raw.rstrip("\n")).strip()   # f<P>#2 is not a comment
            if not line:
                continue
            try:
                kind, rest = (line.split(None, 1) + [""])[:2]
                optional = kind == "optional"       # a kernel that only some builds have
                if optional:
                    kind, rest = (rest.split(None, 1) + [""])[:2]
                if kind == "scheme":
                    scheme = None if rest in ("", "none") else rest
                elif kind in ("library", "public"):
                    rules.append(Rule(number, kind, Pattern(rest, scheme), optional=optional))
                elif kind == "bounded":
                    if "<=" not in rest:
                        raise ValueError("a bounded line is: bounded KERNEL <= KERNEL + ... (or: <= nothing)")
                    left, right = rest.split("<=", 1)
                    pattern = Pattern(left, scheme)
                    extra = collections.Counter()
                    for n, finding, what in EXTRA.findall(right):
                        extra[(finding, what)] += int(n)
                    any_with = ANY.findall(right)
                    names = [t.strip() for t in ANY.sub("", EXTRA.sub("", right)).split("+") if t.strip()]
                    others = [Pattern(t, scheme) for t in names if t != "nothing"]
                    free = set().union(set(), *(o.variables() for o in others)) - pattern.variables()
                    if free:
                        raise ValueError("%s on the right is not on the left" % ", ".join(sorted(free)))
                    rules.append(Rule(number, kind, pattern, others, extra, any_with, optional))
                else:
                    raise ValueError("a line starts with scheme, library, bounded or public")
            except ValueError as e:
                raise SystemExit("%s:%d: %s" % (path, number, e))
    return rules


def family(key):
    """The parameter sets that a kernel's name has: {("ML_KEM", "768")}."""
    return set(PARAMETER_SET.findall(" ".join(key)))


def show(key):
    return " & ".join(sorted(key))


def check(kernels, rules, partial, out):
    """Prints the verdicts; returns the number of failures."""
    by_key = collections.defaultdict(list)
    for kernel in kernels:
        by_key[kernel.key].append(kernel)
    failures = 0

    def fail(message):
        nonlocal failures
        failures += 1
        print("FAIL  " + message, file=out)

    owner = {}
    for key in sorted(by_key, key=show):
        named = [(rule, rule.pattern.match(key)) for rule in rules]
        named = [(rule, bound) for rule, bound in named if bound is not None]
        if not named:
            fail("%s: no line of the policy names this kernel (%s)" % (show(key), by_key[key][0].where()))
        elif len(named) > 1:
            fail("%s: lines %s of the policy all name this kernel" %
                 (show(key), ", ".join(str(rule.number) for rule, _ in named)))
        else:
            owner[key] = named[0]
            named[0][0].kernels.append((key, named[0][1]))

    def total(pattern, bound):
        """The findings of the library kernel that a pattern names: the most that any of its copies has."""
        keys = [key for key in by_key if pattern.match(key, bound) is not None]
        if len(keys) != 1:
            return None, keys
        if owner.get(keys[0], (None,))[0] is None or owner[keys[0]][0].kind != "library":
            return None, keys
        most = collections.Counter()
        for kernel in by_key[keys[0]]:
            for what, n in kernel.count.items():
                most[what] = max(most[what], n)
        return most, keys

    for key in sorted(owner, key=show):
        rule, bound = owner[key]
        copies = by_key[key]
        if len({kernel.qualified for kernel in copies}) > 1:
            fail("%s: this is the name of more than one kernel: %s" %
                 (show(key), "; ".join(sorted(show(q) for q in {kernel.qualified for kernel in copies}))))
        for kernel in copies:
            if kernel.unknown:
                fail("%s: what this script cannot read: %s (%s)" %
                     (show(key), ", ".join(sorted(kernel.unknown)), kernel.where()))
        if rule.kind != "bounded":
            continue
        allowed, missing = collections.Counter(rule.extra), False
        for other in rule.others:
            most, keys = total(other, bound)
            if most is None:
                reason = ("the input has no such kernel" if not keys else
                          "the policy does not name it as a library kernel" if len(keys) == 1 else
                          "it names %d kernels" % len(keys))
                fail("%s: compared with %s (line %d), but %s" % (show(key), other.text, rule.number, reason))
                missing = True
            else:
                allowed += most
        if missing:
            continue
        bad = []
        for kernel in copies:
            for what, n in sorted(kernel.count.items()):
                if n > allowed[what] and not rule.allows(what):
                    lines = [f.line for f in kernel.findings if (f.kind, f.what) == what][:3]
                    bad.append("%d %s %s; allowed: %d (%s, line%s %s)" %
                               (n, what[0], what[1], allowed[what], kernel.function.path,
                                "s" if len(lines) > 1 else "", ", ".join(map(str, lines))))
        if bad:
            fail("%s (line %d of the policy):\n      " % (show(key), rule.number) + "\n      ".join(sorted(set(bad))))
        else:
            kinds = set().union(*(k.count for k in copies))
            have = sum(max(k.count[w] for k in copies) for w in kinds)
            by_line = sum(max(k.count[w] for k in copies) for w in kinds if rule.allows(w))
            among = [o.text for o in rule.others]
            if rule.extra:
                among.append("%d that line %d of the policy allows" % (sum(rule.extra.values()), rule.number))
            text = "no finding" if not have else "%d finding%s" % (have, "" if have == 1 else "s")
            if have:
                text += ", %sall among the %d of %s" % ("" if not by_line else "%d of a kind that line %d allows, "
                                                        "the others " % (by_line, rule.number),
                                                        sum(allowed.values()), " + ".join(among) or "nothing")
            print("ok    %s: %s" % (show(key), text), file=out)

    # a line that names nothing, or the kernels of some parameter sets only
    seen = collections.defaultdict(set)
    for key in by_key:
        for scheme, parameter_set in family(key):
            seen[scheme].add(parameter_set)
    for rule in rules:
        if not rule.kernels:
            if not partial and not rule.optional:
                fail("line %d of the policy (%s) names no kernel of the input" % (rule.number, rule.pattern.text))
            continue
        named = collections.defaultdict(set)
        for key, _ in rule.kernels:
            for scheme, parameter_set in family(key):
                named[scheme].add(parameter_set)
        for scheme, sets in named.items():
            absent = seen[scheme] - sets
            if absent and not partial:
                fail("line %d of the policy (%s) names no kernel for %s" %
                     (rule.number, rule.pattern.text, ", ".join("%s_%s" % (scheme, s) for s in sorted(absent))))
    return failures


def report(kernels, rules, out):
    by_key = collections.defaultdict(list)
    for kernel in kernels:
        by_key[kernel.key].append(kernel)
    for key in sorted(by_key, key=show):
        kinds = [rule.kind for rule in rules if rule.pattern.match(key) is not None]
        copies = by_key[key]
        print("%s  [%s; %d cop%s]" % (show(key), ", ".join(kinds) or "not in the policy", len(copies),
                                      "y" if len(copies) == 1 else "ies"), file=out)
        counts = sorted({tuple(sorted(k.count.items())) for k in copies})
        if len(counts) > 1:
            print("    the copies differ:", file=out)
        for n, count in enumerate(counts):
            if len(counts) > 1:
                print("    copy %d" % (n + 1), file=out)
            if not count:
                print("    no finding", file=out)
            for (kind, what), number in count:
                kernel = next(k for k in copies if tuple(sorted(k.count.items())) == count)
                first = next(f for f in kernel.findings if (f.kind, f.what) == (kind, what))
                print("    %5d  %-8s %s    (first: %s:%d, data from %s)" %
                      (number, kind, what, os.path.basename(kernel.function.path), first.line,
                       ", ".join(sorted(first.origins))[:60]), file=out)


# --- where the PTX comes from --------------------------------------------------------------------------------

def files_of(path):
    if os.path.isdir(path):
        found = []
        for directory, _, names in sorted(os.walk(path)):
            found += [os.path.join(directory, n) for n in sorted(names)]
        return [f for f in found if is_ptx(f)]
    if not is_ptx(path):
        raise SystemExit("%s is not PTX text" % path)
    return [path]


def cache_value(tree, name):
    try:
        with open(os.path.join(tree, "CMakeCache.txt")) as f:
            for line in f:
                m = re.match(r"%s(?::\w+)?=(.*)$" % re.escape(name), line)
                if m:
                    return m.group(1).strip()
    except OSError:
        raise SystemExit("%s is not a CMake build tree (no CMakeCache.txt)" % tree)
    return None


def dpcpp_link(spec, directory):
    """Links a target of a DPC++ build tree once more, keeping the driver's temporary files; returns the PTX."""
    tree, _, target = spec.partition(":")
    tree, target = os.path.abspath(tree), target or "openpqc_sycl"
    generator = cache_value(tree, "CMAKE_GENERATOR") or ""
    if "Ninja" in generator:
        tool = cache_value(tree, "CMAKE_MAKE_PROGRAM") or "ninja"
        listed = subprocess.run([tool, "-C", tree, "-t", "commands", target], capture_output=True, text=True)
        if listed.returncode != 0:
            raise SystemExit("%s: no target %s (%s)" % (tree, target, listed.stderr.strip() or listed.stdout.strip()))
        commands = [part for line in listed.stdout.splitlines() for part in line.split(" && ")]
        where = tree
    else:
        commands, where = [], tree
        for found, _, names in os.walk(tree):
            if os.path.basename(found) == target + ".dir" and "link.txt" in names:
                with open(os.path.join(found, "link.txt")) as f:
                    commands = f.read().splitlines()
                where = os.path.dirname(os.path.dirname(found))
    links = [c for c in commands if "-fsycl" in c.split() and " -o " in c and " -c " not in c]
    if not links:
        raise SystemExit("%s: found no DPC++ link command (-fsycl) for the target %s" % (tree, target))
    arguments = shlex.split(links[-1])
    output = os.path.join(directory, os.path.basename(arguments[arguments.index("-o") + 1]))
    arguments[arguments.index("-o") + 1] = output
    kept, i = [], 0
    while i < len(arguments):                 # the dependency file belongs to the tree's own link
        if arguments[i] == "-Xlinker" and i + 1 < len(arguments) and arguments[i + 1].startswith("--dependency-file"):
            i += 2
        elif arguments[i].startswith("-Wl,--dependency-file"):
            i += 1
        else:
            kept.append(arguments[i])
            i += 1
    arguments = kept
    arguments.append("-save-temps=obj")
    print("linking %s of %s once more (-save-temps) ..." % (target, tree), file=sys.stderr)
    environment = dict(os.environ, TMPDIR=directory)
    done = subprocess.run(arguments, cwd=where, env=environment, capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit("the link failed (%d):\n%s\n%s" % (done.returncode, " ".join(arguments), done.stderr[-3000:]))
    found = files_of(directory)
    if not found:
        raise SystemExit("%s: the link of %s left no PTX: is the tree built for an NVIDIA GPU "
                         "(-fsycl-targets=nvptx64-nvidia-cuda)?" % (tree, target))
    return found


def acpp_run(command, directory):
    """Runs a program built with AdaptiveCpp with a kernel cache of its own; returns the PTX it generated."""
    words = shlex.split(command)
    environment = dict(os.environ, ACPP_APPDB_DIR=directory)
    while words and re.match(r"[A-Za-z_]\w*=", words[0]):
        name, _, value = words.pop(0).partition("=")
        environment[name] = value
    if not words:
        raise SystemExit("--acpp-run: no program in %r" % command)
    print("running %s ..." % " ".join(words), file=sys.stderr)
    done = subprocess.run(words, env=environment, capture_output=True, text=True)
    if done.returncode not in (0, 77):
        raise SystemExit("%s failed (%d):\n%s" % (" ".join(words), done.returncode, (done.stdout + done.stderr)[-3000:]))
    return files_of(directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("ptx", nargs="*")
    parser.add_argument("--policy", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                         "kernel_branches.policy"))
    parser.add_argument("--dpcpp-link", action="append", default=[], metavar="TREE[:TARGET]")
    parser.add_argument("--acpp-run", action="append", default=[], metavar="COMMAND")
    parser.add_argument("--keep", metavar="DIR")
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--skip-without-ptx", action="store_true")
    parser.add_argument("--report", action="store_true")
    options = parser.parse_args()
    if not (options.ptx or options.dpcpp_link or options.acpp_run):
        parser.error("no PTX: name files or directories, --dpcpp-link or --acpp-run")

    rules = read_policy(options.policy)
    scratch = options.keep or tempfile.mkdtemp(prefix="kernel-ptx-")
    os.makedirs(scratch, exist_ok=True)
    try:
        files = []
        for path in options.ptx:
            files += files_of(path)
        for n, spec in enumerate(options.dpcpp_link):
            directory = os.path.join(scratch, "dpcpp-%d" % n)
            os.makedirs(directory, exist_ok=True)
            files += dpcpp_link(spec, directory)
        if options.acpp_run:
            directory = os.path.join(scratch, "acpp")
            os.makedirs(directory, exist_ok=True)
            for command in options.acpp_run:
                found = acpp_run(command, directory)      # all that the cache holds by now
            files += found
        if not files:
            if options.skip_without_ptx:
                print("no PTX: the commands generated none (no NVIDIA GPU?): skipped")
                return 77
            raise SystemExit("no PTX found")
        kernels = []
        for path in dict.fromkeys(files):
            kernels += kernels_of(parse(path))
    finally:
        if not options.keep:
            shutil.rmtree(scratch, ignore_errors=True)
    if not kernels:
        print("no kernel in %d file%s of PTX" % (len(files), "" if len(files) == 1 else "s"), file=sys.stderr)
        return 2
    if options.report:
        report(kernels, rules, sys.stdout)
        print()
    failures = check(kernels, rules, options.partial, sys.stdout)
    keys = {k.key for k in kernels}
    print("%d kernel%s (%d cop%s) in %d file%s of PTX: %s" %
          (len(keys), "" if len(keys) == 1 else "s", len(kernels), "y" if len(kernels) == 1 else "ies",
           len(set(files)), "" if len(set(files)) == 1 else "s",
           "%d failure%s" % (failures, "" if failures == 1 else "s") if failures else "passed"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
