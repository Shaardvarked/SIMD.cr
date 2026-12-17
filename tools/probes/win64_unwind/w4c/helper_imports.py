"""Resolve AMD64 DLL references made by the W4 native observer objects.

The caller has already compared each REL32 field with its COFF target and
the MAP. A symbol naming a jump stub still needs its final slot checked.
These providers are specific to the commissioned MSVC and UCRT links.
"""
import re

import iced_x86 as ix
from image_reloc import check_relocations
from w1a_binary import EXECUTE, i32, require


_DLLS = {
    "bcrypt.dll": "BCryptOpenAlgorithmProvider BCryptCloseAlgorithmProvider BCryptCreateHash "
                  "BCryptDestroyHash BCryptHashData BCryptFinishHash",
    "kernel32.dll": "CloseHandle CreateFileW GetCurrentProcess GetCurrentProcessId "
                    "GetModuleFileNameW GetModuleHandleW GetProcessTimes ReadFile",
    "vcruntime140.dll": "memcmp memcpy memset",
    "api-ms-win-crt-environment-l1-1-0.dll": "getenv",
    "api-ms-win-crt-runtime-l1-1-0.dll": "exit",
    "api-ms-win-crt-stdio-l1-1-0.dll": "__acrt_iob_func __stdio_common_vfprintf _fileno "
                                      "_setmode _write ferror fflush fgetc fread fwrite",
    "api-ms-win-crt-string-l1-1-0.dll": "strcmp strlen",
}
_PROVIDER = {name: dll for dll, names in _DLLS.items() for name in names.split()}
# Only these external COFF symbols are defined inside the image. In
# particular a changed MAP cannot turn a BCrypt import into a local symbol.
_LOCAL = {
    "__chkstk": "msvcrt:chkstk.obj",
    "w1a_start": "w1a_check.obj",
    "w1c_leaf": "w1c_controls.obj",
    "w1c_simple": "w1c_controls.obj",
    "w4_identify": "identity.obj",
    "w4_sample": "abi_driver.obj",
    "w4_observe": "abi_driver.obj",
    "w4_sequence": "abi_shim.obj",
    "w4_status": "abi_shim.obj",
}


def _resolve(public, name, startup):
    image = public.image
    addr, owner = public.public_row(name)
    if name in _LOCAL:
        require(re.sub(r"^(?:[fi]\s+)+", "", owner).lower() == _LOCAL[name],
                "unexpected helper object " + name)
        image.section(addr, 1, code=True)
        return []
    fn = name.removeprefix("__imp_")
    if fn in ("RtlLookupFunctionEntry", "RtlVirtualUnwind"):
        # The Crystal link explicitly includes ntdll. The standalone link
        # obtains these two entries from kernel32 instead.
        dll = "ntdll.dll" if startup else "kernel32.dll"
    else:
        dll = _PROVIDER.get(fn)
    require(dll and owner.rpartition(":")[2].lower() == dll, "unapproved helper import " + name)
    ranges = []
    slot = addr
    if name == fn:
        stub = image.read(addr, 6, code=True)
        require(stub[:2] == b"\xff\x25", "unexpected import jump " + name)
        slot = addr + 6 + i32(stub, 2)
        expected, source = public.public_row("__imp_" + fn)
        require(slot == expected and source.rpartition(":")[2].lower() == dll,
                "wrong import slot " + name)
        ranges.append((addr, "import jump", 6))
    provider, actual = image.import_name(slot)
    require(actual == fn and provider.lower() == dll, "wrong imported function or DLL " + name)
    ranges.append((slot, "import slot", 8))
    return ranges


def _external(public, sym, op, name, target, addend):
    """The direct launcher takes addresses of two labels in its verified shim."""
    entry, _ = public.public_row(name)
    if addend:
        require(name == "w4_sequence" and sym.name == "main" and sym.section.path.name == "direct.obj"
                and op.mnemonic == ix.Mnemonic.LEA, "unexpected helper addend " + name)
        # direct._mapping has already bound these names to the pinned assembly.
        require(target in {public.public_row(n)[0] for n in ("w4_status", "w4_echo")},
                "unknown shim address")
    if name.startswith("__imp_"):
        load = op.mnemonic == ix.Mnemonic.MOV and op.op1_kind == ix.OpKind.MEMORY
        require(op.is_ip_rel_memory_operand and (op.mnemonic == ix.Mnemonic.CALL or load)
                and ix.MemorySizeExt.size(op.memory_size) == 8, "unexpected helper import use")
    elif op.is_ip_rel_memory_operand:
        require(op.mnemonic == ix.Mnemonic.LEA and name in ("w1c_leaf", "w4_sequence", "w4_status")
                and ix.RegisterExt.size(op.op0_register) == 8, "unexpected helper address")
    require(target == entry + addend, "wrong helper destination " + name)


def _operands(image, sec, base):
    """Join every COFF field to one decoded rel32 or RIP-relative disp32."""
    seen = set()
    for sym in sec.symbols:
        if not sym.function:
            continue
        end = sec.frames[sym.offset][0] if sym.offset in sec.frames else sym.limit()
        start = base + sym.offset
        data = image.read(start, end - sym.offset, code=True)
        decoder = ix.Decoder(64, bytes(data), ip=start)
        for op in decoder:
            require(not op.is_invalid, "invalid helper instruction " + sym.name)
            offsets = decoder.get_constant_offsets(op)
            if op.is_ip_rel_memory_operand:
                require(op.memory_base == ix.Register.RIP, "unexpected helper address size")
                field = op.ip - base + offsets.displacement_offset
                size, target = offsets.displacement_size, op.ip_rel_memory_address
            elif op.op0_kind == ix.OpKind.NEAR_BRANCH64:
                field = op.ip - base + offsets.immediate_offset
                size, target = offsets.immediate_size, op.near_branch_target
                if field not in sec.relocs and base <= target < base + sec.size:
                    continue  # already resolved inside the same text contribution
            else:
                continue
            require(size == 4 and field in sec.relocs and field not in seen,
                    "missing or ambiguous helper relocation " + sym.name)
            seen.add(field)
            kind, dest = sec.relocs[field]
            trailing = op.next_ip - (base + field + 4)
            # Clang can compensate for an immediate after disp32 in the
            # addend of REL32. REL32_N instead accounts for those N bytes.
            require(kind in (4, 4 + trailing), "helper REL32 instruction end " + sym.name)
            yield sym, op, dest, target, i32(sec.data, field) + trailing - (kind - 4)
    require(seen == sec.relocs.keys(), "unclassified helper relocation")


def verify(public, placements, *, startup):
    """Check individual instruction targets before sharing import lookups."""
    names = set()
    for sec, base in placements.items():
        for sym, op, dest, target, addend in _operands(public.image, sec, base):
            if dest.section is None:
                _external(public, sym, op, dest.name, target, addend)
                names.add(dest.name)
            elif dest.section.flags & EXECUTE:
                require(not addend and dest.function and dest.section in placements
                        and target == placements[dest.section] + dest.offset,
                        "wrong helper code target " + dest.name)
            else:
                # _reference already checked the data contribution base.
                at = dest.offset + addend
                width = max(1, ix.MemorySizeExt.size(op.memory_size))
                require(op.is_ip_rel_memory_operand and 0 <= at <= dest.section.size - width,
                        "helper data operand outside contribution " + dest.name)
    ranges = [r for name in sorted(names) for r in _resolve(public, name, startup)]
    if ranges:
        check_relocations(public.image, ranges)
