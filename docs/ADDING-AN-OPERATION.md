# Adding an operation

A worked example: `SIMD.find_last_byte(input, needle)`, which returns the greatest
offset of a byte or `nil`. The library does not have this operation. The code below
was applied to a copy of the repository on 24 December 2026, where it passed its spec
and the shared tier and guard-page specs.

Before you write a kernel, time a plain Crystal loop. LLVM vectorizes simple
elementwise loops itself, so a hand-written kernel can turn out no faster. If the
operation chains several steps, a [generated kernel](OPERATIONS.md) may be all you
need.

The [assembly rules](ARCHITECTURE.md#rules-for-hand-written-assembly) apply to every
kernel.

## 1. Write the scalar version

It is the reference for every other kernel, and it runs when no kernel fits. Add it to
`module SIMD::Scalar` in `src/SIMD/backends/scalar/byte-search.cr`.

```crystal
def self.find_last_byte(input : Bytes, needle : UInt8) : Int32?
  (input.size - 1).downto(0) do |i|
    return i if input[i] == needle
  end
  nil
end
```

## 2. Write the kernel

Add it to `module SIMD::ARM::NEON` in `src/SIMD/backends/ARM/NEON/byte-search.cr`.

```crystal
def self.find_last_byte(input : Bytes, needle : UInt8) : Int32?
  return Scalar.find_last_byte(input, needle) if input.size < WIDTH
  base = input.to_unsafe
  value = needle.to_u32
  offset = (input.size - WIDTH).to_u64 # start of the last full vector
  bits = 0_u64
  asm("dup v1.16b, ${3:w}        // the needle in every byte
       1:
       ldr q0, [$2, $0]          // 16 bytes, all inside the slice
       cmeq v0.16b, v0.16b, v1.16b
       shrn v0.8b, v0.8h, #4     // four result bits per input byte
       fmov $1, d0
       cbnz $1, 2f               // found: leave with offset and bits
       cbz $0, 2f                // that was the first block: not found
       subs $0, $0, #16
       csel $0, $0, xzr, hs      // step back, but never before byte 0
       b 1b
       2:"
          : "=&r"(offset), "=&r"(bits)
          : "r"(base), "r"(value), "0"(offset)
          : "v0", "v1", "cc", "memory" : "volatile")
  bits.zero? ? nil : offset.to_i + ((63 - bits.leading_zeros_count) >> 2)
end
```

- **It stays inside the slice.** The first load ends at the last byte, and later ones
  stop at byte 0. Where two loads overlap, the shared bytes have already missed.
- **It handles short input.** Explicit `NEON` skips the size rule in the dispatcher, so
  the kernel can be called with 0 to 15 bytes.
- **Operands.** `"=&r"` keeps an output from sharing a register with an input. The
  `"0"(offset)` input starts output `$0` at that value.
- **Clobbers.** Every vector register it writes is listed, plus `cc` for the flags and
  `memory` because it reads through a pointer.

The x86-64 kernels would go in `backends/x86/SSE2/byte-search.cr` and
`backends/x86/AVX2/byte-search.cr`, with one more branch each in the dispatcher.
`find_any2` has all three.

## 3. Write the public method

Add it to `module SIMD` in `src/SIMD/operations/byte-search.cr`.

```crystal
# Finds the greatest offset of `needle`, or returns `nil`.
def self.find_last_byte(input : Bytes, needle : UInt8, *, backend : Backend = Backend::Auto) : Int32?
  selected = CPU.resolve(backend, input.size, 16)
  trace_resolved("SIMD.find_last_byte", input.size, backend, selected, "scalar", "scalar", "neon") if CPU.trace?
  {% if flag?(:aarch64) %}
    return ARM::NEON.find_last_byte(input, needle) if selected.neon?
  {% end %}
  Scalar.find_last_byte(input, needle)
end
```

- `CPU.resolve` rejects an unsupported backend and a negative length, in that order, so
  call it before anything else. Its last argument is the length from which `Auto` uses a
  vector kernel. Set it from measurements.
- The trace names what really runs for the SSE2, AVX2 and NEON families. This operation
  has no x86-64 kernel, so two of the names are `"scalar"`. Use `trace_resolve` when
  tracing needs its own `CPU.resolve` call, and `trace_resolved` when you already have the
  result.
- Tracing must report the choice before the kernel reads the input.

## 4. Test it

**Results,** in a new file `spec/find-last-byte_spec.cr`:

```crystal
require "./spec-helper"

describe "SIMD.find_last_byte" do
  it "returns the last match at every length and position" do
    ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
      (0..70).each do |n|
        input = Bytes.new(n, 0x41_u8)
        SIMD.find_last_byte(input, 0x5A_u8, backend: backend).should be_nil
        n.times do |i|
          input[i] = 0x5A_u8
          SIMD.find_last_byte(input, 0x5A_u8, backend: backend).should eq(i)
        end
      end
    end
  end
end
```

**Partition.** Add the file to `tools/spec-partitions.txt`. Put it near related specs, not
at the end: Windows CI runs only `byte-scan-positions`, `byte-set` and the entries from `spec/compiler-AVX-512_spec.cr` on.

```text
find-last-byte spec/find-last-byte_spec.cr
```

**Tier table.** In `byte_search_byte_rows` in `spec/explicit-tier_spec.cr`, declare which
kernels exist and add a row. This checks the trace and the tier limit for every backend
and length. Write the table from the contract, never by copying the dispatcher.

```crystal
reverse = [Test::Tier::Explicit::Rung.new("neon", 1, -> { SIMD::CPU.features.neon? }, 16, auto_min: 16)]

byte_search_row("SIMD.find_last_byte", reverse) { |n, backend| SIMD.find_last_byte(TRACK1_BYTES[0, n], 0x00_u8, backend: backend); nil },
```

**Guard pages.** In `spec/guard-pages_spec.cr`, call it on a slice that touches an
unreadable page on each side. The loop there already covers both sides and lengths 0 to
130.

```crystal
SIMD.find_last_byte(hay, 0x80_u8, backend: backend).should be_nil
```

Then add the same call to `tools/NEON-guard-pages.cr` or `tools/byte-scan-guard-pages.cr`,
which CI runs on Linux with a control that must fault, and an empty and a negative-length
case to `spec/API-edge-cases_spec.cr`.

```sh
crystal spec spec/find-last-byte_spec.cr spec/explicit-tier_spec.cr spec/guard-pages_spec.cr
crystal build --no-codegen --target x86_64-unknown-linux-gnu examples/demonstration.cr
```

## 5. Measure it

Time the public call against a plain loop, and against hand-written C if some exists, at
the lengths where callers will use it. Alternate the two for at least five runs. If it
loses at some lengths, raise the minimum in `CPU.resolve`. If it never wins, drop it.

## 6. Document it

Add a row to the right table in [API.md](API.md) with its signature, result, errors,
kernels and the length where `Auto` starts. Add the name to the list in
[README.md](../README.md) and a line to [CHANGELOG.md](../CHANGELOG.md). Then run the
[full checks](TRIAGE.md#verification-ladder).
