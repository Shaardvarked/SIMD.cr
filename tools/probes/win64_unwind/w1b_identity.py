"""W1b typed x64 kernel inventory and reachable source assembly checks.

The reviewed inventory is data, never inferred from the current object.
The reference blocks are expanded inline asm from separate Crystal builds
of the probes at the recorded source revision, assembled with LLVM MC
for x86_64-pc-windows-msvc. Their keys are 12-digit SHA-256 prefixes of
the expansion text. Using representative input registers allows decoding
both sides with the same instruction vocabulary. Physical GPR assignments,
compiler-inserted cleanup totals and generated vector tails are separate
empirical expectations.
"""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re

from iced_x86 import (CpuidFeature, Decoder, EncodingKind, FlowControl, Formatter, FormatterSyntax,
                      InstructionInfoFactory, MemorySizeExt, Mnemonic, OpAccess, Register, RegisterExt)

from w1a_binary import EXECUTE, READ, WRITE, i32, require, span

HERE = Path(__file__).resolve().parent
BACKEND = HERE.parents[2] / "src/simd/backends/x86"
MODES = {"S1", "S2", "S3", "S4", "M1", "M2", "M3", "fp", "v3"}
OUTLINED = {"S3", "S4", "M1", "M2", "M3"}
BRANCHES = {FlowControl.CONDITIONAL_BRANCH, FlowControl.UNCONDITIONAL_BRANCH}
FEATURES = {v: k for k, v in vars(CpuidFeature).items() if isinstance(v, int)}
REGISTER = re.compile(r"\b(?:[er](?:[abcd]x|[sd]i|[bs]p)|r(?:[89]|1[0-5])d?|cl)\b")


def decode(name):
    return re.sub(r"\.([0-9A-F]{2})\.", lambda m: chr(int(m[1], 16)), name)


def _unique(items):
    result = dict(items)
    require(len(result) == len(items), "duplicate inventory key")
    return result


@lru_cache(maxsize=1)
def _manifest():
    data = json.loads((HERE / "w1b_inventory.json").read_text(encoding="utf-8"), object_pairs_hook=_unique)
    counts = {k: len(v) for k, v in data["kernels"].items()}
    require(counts == dict(codegen=215, adjacent=17, distances=26), "incomplete kernel inventory")
    helpers = data["codegen_helpers"]
    require(len(helpers) == len(set(helpers)) == 208 and set(helpers).isdisjoint(data["kernels"]["codegen"]),
            "incomplete or ambiguous helper inventory")
    return data


def expected(probe):
    require(probe in _manifest()["kernels"], f"unknown probe {probe}")
    return set(_manifest()["kernels"][probe])


def helpers(probe, mode):
    require(mode in MODES, f"unknown build mode {mode}")
    expected(probe)
    return set(_manifest()["codegen_helpers"]) if probe == "codegen" and mode in OUTLINED else set()


def verify_inventory(probe, names, *, mode=None):
    counts = Counter(names)
    required = expected(probe)
    if mode is not None:
        required |= helpers(probe, mode)
    require(set(counts) == required, f"{probe} identity mismatch: {sorted(required ^ set(counts))}")
    require(all(n == 1 for n in counts.values()), f"duplicate {probe} identity")


def _register(word):
    if word == "cl":
        return "rcx", 8
    if word.startswith("e"):
        return "r" + word[1:], 32
    if word.endswith("d"):
        return word[:-1], 32
    return word, 64


_FORMATTER = Formatter(FormatterSyntax.INTEL)
_FORMATTER.rip_relative_addresses = True


def _canonical(block, fixed, slots=None):
    """Alpha-rename only general-purpose allocation slots, keeping aliases
    and operand widths. Vector lanes, masks, scales, displacements, opcodes,
    immediate values and local branch destinations must remain identical.
    """
    if slots is None:
        slots = {}
    indices = {ins.ip: i for i, ins in enumerate(block)}
    indices[block[-1].next_ip] = len(block)

    def register(match):
        name, width = _register(match[0])
        if name in fixed or name == "rsp":
            return match[0]
        return f"${slots.setdefault(name, len(slots))}:{width}"

    for ins in block:
        if ins.flow_control in BRANCHES:
            yield (ins.mnemonic, indices.get(ins.near_branch_target))
        else:
            yield (ins.encoding, REGISTER.sub(register, _FORMATTER.format(ins)))


@lru_cache(maxsize=None)
def _reference(encoded):
    seq = [i for i in Decoder(64, bytes.fromhex(encoded)) if i.mnemonic != Mnemonic.NOP]
    # The independent reference assembly uses r8,r10..r15,rbx,rdi
    # for operand slots. These three registers can only be explicit.
    fixed = {_register(w)[0] for i in seq for w in REGISTER.findall(str(i))} & {"rax", "rcx", "r9"}
    return seq, fixed, list(_canonical(seq, fixed))


def _matches(seq, encoded, late_output=False):
    pattern, fixed, canonical = _reference(encoded)
    size = len(pattern)
    for i in range(len(seq) - size + 1):
        if seq[i].mnemonic != pattern[0].mnemonic or seq[i+size-1].mnemonic != pattern[-1].mnemonic:
            continue
        block = seq[i:i+size]
        if not all(x.mnemonic == y.mnemonic for x, y in zip(block, pattern)):
            continue
        slots = {}
        actual = list(_canonical(block, fixed, slots))
        roles = " ".join(slots)
        if late_output:
            # sum_widened(UInt8)'s =r output can reuse an exhausted
            # input but must not destroy the =&r loop index.
            j = -2 if block[-1].mnemonic == Mnemonic.VZEROUPPER else -1
            op = block[j]
            if (op.op1_register != pattern[j].op1_register or op.encoding != pattern[j].encoding
                    or not Register.RAX <= op.op0_register <= Register.R15
                    or op.op0_register in (Register.RSP, block[0].op0_register)):
                continue
            actual[j] = canonical[j]
            roles += " =" + _register(REGISTER.findall(_FORMATTER.format(op))[0])[0]
        if actual == canonical:
            yield block, roles


_INFO = InstructionInfoFactory()
_READS = {OpAccess.READ, OpAccess.COND_READ, OpAccess.READ_WRITE, OpAccess.READ_COND_WRITE}


def _wide(ins):
    return any(Register.YMM0 <= ins.op_register(i) <= Register.ZMM31 for i in range(ins.op_count))


def _upper_effects(ins):
    """Compute upper-lane dependencies, including implicit and masked operands."""
    reads = defines = 0
    # iced distinguishes XOR zero idioms. Equal input integer comparisons
    # are also source-independent (all ones) when not merge masked.
    full_mask = (ins.mnemonic in (Mnemonic.VPCMPEQB, Mnemonic.VPCMPEQW, Mnemonic.VPCMPEQD,
                                 Mnemonic.VPCMPEQQ) and not ins.has_op_mask
                 and ins.op1_register == ins.op2_register != Register.NONE)
    for use in _INFO.info(ins).used_registers():
        reg = use.register
        if Register.YMM0 <= reg <= Register.ZMM31:
            lane = RegisterExt.full_register(reg) - Register.ZMM0
            if use.access in _READS and not full_mask:
                reads |= 1 << lane
            if use.access in (OpAccess.WRITE, OpAccess.READ_WRITE):
                defines |= 1 << lane
    return reads, defines


def check_cleanup(instructions, tails=()):
    """Propagate possible dirty state and unreadable upper lanes at joins.

    Only the low sixteen registers lose their upper lanes at VZEROUPPER.
    A clean entry can take zero-vector or scalar paths. A call, return,
    legacy SSE transition or tail cannot carry dirty state. The caller
    supplies the reached set and distinguishes external tail relocations.
    """
    seq = list(instructions)
    require(seq, "empty cleanup graph")
    by_pc = {ins.ip: ins for ins in seq}
    require(len(by_pc) == len(seq), "duplicate cleanup instruction")
    facts = {seq[0].ip: (False, 0)}
    pending = [seq[0].ip]
    wide = {i.ip for i in seq if _wide(i)}
    effects = {i.ip: _upper_effects(i) for i in seq if i.ip in wide or (
        i.encoding != EncodingKind.LEGACY and i.mnemonic != Mnemonic.VZEROUPPER)}
    while pending:
        pc = pending.pop()
        ins = by_pc[pc]
        dirty, killed = facts[pc]
        flow = ins.flow_control
        require(ins.mnemonic != Mnemonic.VZEROALL, f"unsupported vzeroall at {pc:#x}")
        if ins.mnemonic == Mnemonic.VZEROUPPER:
            dirty, killed = False, 0xffff
        if pc in effects:
            reads, defines = effects[pc]
            require(not killed & reads, f"wide source consumed after cleanup at {pc:#x}: {ins}")
            killed &= ~defines
            dirty |= pc in wide
        terminal = pc in tails or flow in (FlowControl.RETURN, FlowControl.INDIRECT_BRANCH)
        legacy_sse = ins.encoding == EncodingKind.LEGACY and any(
            Register.XMM0 <= ins.op_register(j) <= Register.XMM31 for j in range(ins.op_count))
        if terminal or legacy_sse or flow in (FlowControl.CALL, FlowControl.INDIRECT_CALL):
            require(not dirty, f"dirty upper lanes before {ins} at {pc:#x}")
        require(flow != FlowControl.INDIRECT_BRANCH, "unsupported indirect kernel branch")
        if terminal:
            continue
        targets = []
        if flow in BRANCHES:
            targets.append(ins.near_branch_target)
        if flow != FlowControl.UNCONDITIONAL_BRANCH:
            # The COFF graph omits fallthrough for proven no-return calls.
            if ins.next_ip in by_pc or flow != FlowControl.CALL:
                targets.append(ins.next_ip)
        for dest in targets:
            require(dest in by_pc, f"unknown cleanup successor {dest:#x}")
            before = facts.get(dest)
            after = (before[0] or dirty, before[1] | killed) if before else (dirty, killed)
            if before != after:
                facts[dest] = after
                pending.append(dest)
    require(len(facts) == len(by_pc), "unreachable kernel instruction")
    return wide


def _layout(row, name, mode, compiler, *, baseline):
    """Specialize the independent expanded inventory for the compiler layout."""
    blocks = row["blocks"]
    if mode in OUTLINED or (compiler == "23" and mode == "v3"):
        if "::pack_mask_u16<" in name:
            blocks = blocks[1:]  # optimized single-module inlining duplicates the loop
        if "::AVX2::" in name and any("::" + n + "<" in name for n in (
                "sum_widened", "count_byte", "find_byte", "first_non_ascii")):
            blocks = blocks[1:]  # the short SSE2 implementation remains outlined
    elif compiler == "15" and "::sum_widened<" in name:
        blocks = blocks[1:]
    count = row["cleanup"]
    if isinstance(count, dict):
        count = count[compiler + "/" + mode]
    # In outlined builds these two kernels already clear before calling
    # swar_popcnt64. The explicit final cleanup adds one, replacing none.
    if mode in OUTLINED and name.split("::")[-1].split("<")[0] in (
            "hamming_bytes_avx2_swar", "hamming_bytes_avx512_swar"):
        require(count == 2, "unreviewed SWAR baseline")
        count = 2 if baseline else 3
    return blocks, count


def _digest(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def verify_pinned_sources(schema, side):
    """Only the historical pair requires exact copies of the reviewed sources."""
    sources = _manifest()["sources"].copy()
    if side != "baseline":
        sources.update(schema[side + "_sources"])
    for src, expected_hash in sources.items():
        require(_digest(BACKEND / src) == expected_hash, f"unreviewed kernel source {src}")
    for shared, expected_hash in _manifest()["shared"].items():
        require(_digest(BACKEND.parents[1] / shared) == expected_hash,
                f"unreviewed shared kernel source {shared}")


def verify_sources(probe, bodies):
    """Bind each archived identity to the checked-out source, including on replay."""
    for name, row in _manifest()["kernels"][probe].items():
        data = bodies[name]["identity"]
        require(data["name"] == name and data["source"] == "src/simd/backends/x86/" + row["source"]
                and data["source_sha256"] == _digest(BACKEND / row["source"]),
                f"kernel source differs from checkout: {name}")


def _check_blocks(seq, row, name, mode, compiler, *, baseline):
    blocks, cleanup = _layout(row, name, mode, compiler, baseline=baseline)
    reached = [i for i in seq if i.mnemonic != Mnemonic.NOP]
    matched, roles = [], []
    for key, count in Counter(blocks).items():
        spec = _manifest()["templates"][key]
        encoded = spec.get("vex3", spec["hex"]) if compiler == "15" else spec["hex"]
        if encoded == "c5f877":  # standalone cleanup, including compiler inserts, counted below
            continue
        found = list(_matches(reached, encoded, "::sum_widened<Slice(UInt8)>" in name))
        require(len(found) == count,
                f"{name}: content or multiplicity mismatch for {key}: expected {count}, got {len(found)}")
        for block, allocation in found:
            roles.append(allocation)
            for j in range(1, len(block)):
                if block[j-1].next_ip != block[j].ip:
                    require(j in spec.get("align", ()) and block[j].ip % 32 == 0,
                            f"unexplained gap inside template {key}")
            matched.append((key, block))
    clears = [i for i in seq if i.mnemonic == Mnemonic.VZEROUPPER]
    require(len(clears) == cleanup, f"{name}: expected {cleanup} cleanup sites, got {len(clears)}")
    return matched, clears, roles


def _generated_operands(section, outside, slots):
    """Resolve moving COFF section addends to the actual read-only constant."""
    for ins, (_, text) in zip(outside, _canonical(outside, set(), slots)):
        if ins.is_ip_rel_memory_operand:
            field = ins.next_ip - 4
            kind, ref = section.relocs.get(field, (None, None))
            require(kind == 4 and ref.section and ref.section.name == ".rdata"
                    and ref.section.flags & READ and not ref.section.flags & (EXECUTE | WRITE),
                    "unexpected vector constant relocation")
            size = MemorySizeExt.size(ins.memory_size)
            location = ref.offset + i32(section.data, field)
            value = span(ref.section.data, location, size)
            # LLVM 23 places a byte mask immediately after a REL32
            # table. Conservatively bound other relocation kinds at 8.
            require(size and not any(off < location + size and location < off + (4 if k == 4 else 8)
                                     for off, (k, _) in ref.section.relocs.items()),
                    "relocated vector constant")
            text = re.sub(r"\[rip[^]]*\]", "[rdata:" + value.hex() + "]", text)
        yield text


def _check_generated(name, layout, version, outside, matched, section, roles):
    """Match compiler-generated wide tail work separately from inline asm."""
    method = name.split("::")[-1].split("<")[0]
    selector = None
    if layout not in OUTLINED:
        if method.startswith("hamming_bytes_avx"):
            selector = method.rsplit("_", 1)[0]
        elif version == "23" and method == "hamming_bits_avx2":
            selector = method + ("/v3" if layout == "v3" else "")
        elif version == "15" and layout != "v3" and "::narrow_saturating<Slice(UInt8)" in name:
            selector = method
    expected = _manifest()["generated"][version + "/" + selector] if selector else []
    slots = {}
    actual = list(_generated_operands(section, outside, slots)) if outside else []
    if slots:
        roles.append("tail " + " ".join(slots))
    require(actual == expected, f"{name}: unexpected or missing generated vector instructions")
    if outside:
        require(outside[0].ip >= max(block[-1].next_ip for _, block in matched),
                f"{name}: generated vector instruction before end of assembly")


def _check_allocation(name, row, roles, layout, version):
    """Reject coherent slot renames such as swapping both pointers.

    roles lists physical GPRs in first-use order within each block.
    An equals sign identifies the late output that may reuse a dead slot.
    The manifest groups identical sets of per-mode assignments. These
    measured assignments constrain, but never replace, source matching.
    """
    manifest = _manifest()
    group = manifest["allocations"][row["allocation"]]
    expected_roles = manifest["roles"][group[version + "/" + layout]]
    actual = " | ".join(roles)
    require(actual == expected_roles, f"{name}: unreviewed GPR roles {actual}, expected {expected_roles}")
    return actual


def _check_features(seq, inside, observed, requested, name, layout, version):
    allowed = requested | {"X64", "FPU", "CMOV", "SSE2", "AVX", "AVX2", "MULTIBYTENOP",
                           "INTEL186", "INTEL386", "INTEL8086"}
    exceptions = {s for s in observed if s.replace("_", "") not in allowed}
    method = name.split("::")[-1].split("<")[0]
    for feature in exceptions:
        sites = [i for i in seq if feature in [FEATURES[f] for f in i.cpuid_features()]]
        # A TZCNT encoding can execute as BSF on CPUs without BMI1. Keep
        # this as an observed feature challenge, not an execution claim.
        tzcnt = (feature == "BMI1" and version == "23" and layout in {"S1", "S2", "fp"}
                 and method in {"find_byte", "first_non_ascii"}
                 and all(i.mnemonic == Mnemonic.TZCNT for i in sites))
        popcnt = (feature == "POPCNT" and layout == "v3" and (
            method in {"hamming_bytes_avx2_swar", "hamming_bytes_avx512_swar"}
            or (version == "15" and method == "hamming_bits_avx2")))
        require(all(i.ip not in inside for i in sites) and (tzcnt or popcnt),
                f"{name}: unexpected feature {feature}")
    return exceptions


def identity(probe, symbol, instructions, *, mode=None, compiler=None, baseline=False):
    """Validate a reached kernel, given section-relative iced instruction IPs."""
    name = decode(symbol.name)
    require(name in expected(probe), f"unknown {probe} kernel identity {name}")
    require(symbol.function and symbol.storage in (2, 3), f"invalid function symbol {name}")
    require(mode is None or mode in MODES, f"unknown mode {mode}")
    require(compiler is None or str(compiler) in ("15", "23"), f"unexpected compiler {compiler}")
    row = _manifest()["kernels"][probe][name]
    digest = _digest(BACKEND / row["source"])
    seq = sorted(instructions, key=lambda i: i.ip)
    start = symbol.offset
    require(seq and seq[0].ip == start and len({i.ip for i in seq}) == len(seq),
            f"{name}: empty, duplicate or detached entry")
    for i in seq:
        raw = symbol.section.data[i.ip:i.next_ip]
        require(len(raw) == i.len and not i.is_invalid and i == Decoder(64, raw, ip=i.ip).decode(),
                f"{name}: content differs from input bytes at {i.ip:#x}")
    requested = {s.strip("+").upper() for s in row["features"].split(",")}
    observed = {FEATURES[f] for i in seq for f in i.cpuid_features()}
    # The two-byte NOP (66 90) and a longer alignment NOP have different
    # iced feature tags. Preserve the full observation for the allowlist,
    # and compare every non-padding instruction's features across builds.
    operations = {FEATURES[f] for i in seq if i.mnemonic != Mnemonic.NOP for f in i.cpuid_features()}
    # Normal analysis passes both selectors. For standalone diagnostics,
    # try only complete, previously reviewed layout pairs.
    reasons = []
    for layout, version in ((m, v) for m in ([mode] if mode else sorted(MODES))
                            for v in ([str(compiler)] if compiler is not None else ("15", "23"))):
        try:
            matched, clears, roles = _check_blocks(seq, row, name, layout, version, baseline=baseline)
            inside = {i.ip for _, block in matched for i in block}
            outside = [i for i in seq if i.ip not in inside and _wide(i)]
            _check_generated(name, layout, version, outside, matched, symbol.section, roles)
            allocation = _check_allocation(name, row, roles, layout, version)
            exceptions = _check_features(seq, inside, observed, requested, name, layout, version)
            break
        except ValueError as exc:
            reasons.append(str(exc))
    else:
        raise ValueError(reasons[0])
    tails = {i.ip for i in seq if i.flow_control == FlowControl.UNCONDITIONAL_BRANCH
             and i.ip+1 in symbol.section.relocs}
    wide = check_cleanup(seq, tails)
    require(wide & inside, f"{name}: hollow or narrow assembly")
    width = max(RegisterExt.size(i.op_register(k)) * 8 for _, block in matched
                for i in block for k in range(i.op_count))
    require(width == row["width"], f"{name}: wrong template vector width {width}")
    extra = [dict(start=i.ip-start, end=i.next_ip-start, instruction=str(i), position="after")
             for i in outside]
    return dict(name=name, source="src/simd/backends/x86/" + row["source"], line=row["line"],
                source_sha256=digest, register_roles=allocation, width=width,
                features=row["features"], observed=sorted(observed), operation_features=sorted(operations),
                feature_challenges=sorted(exceptions), cleanup=[i.ip-start for i in clears],
                blocks=[dict(template=key, start=block[0].ip-start, end=block[-1].next_ip-start)
                        for key, block in matched], extra_wide=extra)
