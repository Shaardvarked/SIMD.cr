# Current work and checks

**Updated 28 December 2026.** Finished items leave this page and are recorded in the
[changelog](../CHANGELOG.md).

## State

- `first_mismatch`, `equal_bytes?`, `find_byte` and prepared-set searches run as fast as
  hand-written NEON on both kinds of core of an Apple M5 Pro, with three exceptions. Comparing inputs
  of one fixed length under 16 bytes takes up to 0.5 ns longer. In text that the CPU has not seen before
  a match takes up to 10% longer. Sets at 160 bytes take 3 cycles more on the slower cores.
  [Why](WHY-IT-MATCHES-C.md)
- On x86-64 servers and Neoverse they are slower than C in 2 to 11% of the cases,
  down from 36 to 61%. [Details](WHY-IT-MATCHES-C.md#on-servers)
- CI passed on `1276771`: all 19 Linux and Windows jobs. Every spec file last passed on Intel Macs on `a29c30d`. The Macs have
  [a workflow of their own](../.github/workflows/macOS.yml), because GitHub often has none free and then marks the run as failed.
  Apple silicon had no machine in any run looked at from 26 to 28 December, so its checks run on an Apple M5 Pro.
- GitHub's Windows machines differ. The log of the `native-win64` job says `avx512 true` when one has it, as on `4359350`.
- Nothing has been released. `shard.yml` says 0.3.0 and there is no tag.

## Next

1. Move the other byte searches to the same standard as `first_mismatch`, but only where a
   consumer has a faster version of its own. Outside AVX2, `find_any3`, the raw-needle `find_any_of`, `find_byte_range` and
   `find_byte_class` still return an `Int32?` from their kernels, and so does `first_mismatch` everywhere.
2. Catch up with [simdutf](https://github.com/simdutf/simdutf) 9.6.0. Timed for the first time on 28 December 2026, on 18 servers and an
   Apple M5 Pro:
   - `UTF8.valid?` was behind on ASCII text from 256 bytes and on most other text. With the new kernels it takes 0.3 to 1 times as long
     nearly everywhere. Behind it: ASCII text of 65 to 256 bytes on Zen 5 (up to 1.24 times) and 256 bytes on Intel with AVX-512
     (1.09 to 1.2). The SSSE3 kernel is still the old one.
   - Base64 was up to 3.3 times as slow. With the new kernels it takes 0.2 to 1.1 times as long nearly everywhere. Behind it: encoding 1 to
     3 bytes on Zen 3 (up to 1.24 times), 49 and 100 bytes on Neoverse when the length repeats (1.15 to 1.6), and decoding 16 KiB on
     Zen 5 (1.16). [How they work](PLAN.md#base64)
3. Close what is left against Rust's [`memchr`](https://github.com/BurntSushi/memchr) 2.8.4, timed on the same machines. Up to 256 bytes `find_byte`
   takes 0.2 to 0.9 times as long, except for a single byte on Neoverse, and `count_byte` 0.2 to 0.6 times from 16 bytes on. `find_byte` on
   Neoverse N2 and sets of three on x86-64 have caught up from 512 bytes since [their steps changed](WHY-IT-MATCHES-C.md#steps-without-avx-512).
   Behind it: `count_byte` when an input of 1 to 3 bytes repeats (up to 1.5 times, about 1 ns), and without AVX-512 `find_any3` and sets of
   three when matches lie 1 to 16 bytes apart (1.13 to 1.34).
4. White space without AVX-512 would take another 10 to 20% less time if `find_byte_class` tested single blocks first.

## Waiting on the owner

- **A private consumer** has a local change that waits for the owner's review.
- **Two questions from the [x86-64 tier report](reports/2026-12-x86-tiers.md):** whether `main`
  gets branch protection (Q7), and whether the checkpoint report keeps its `avx512` and guard
  items (Q13).

## Do not reopen

- **A faster NEON loop for `last_mismatch`,** including candidate R.
  [Why](PLAN.md#byte-comparison)
- **A combined first and last mismatch call.** [Why](PLAN.md#byte-comparison)
- **`first_mismatch` on Neoverse for inputs that differ and whose lengths repeat.** The versions that help them slow equal inputs
  or inputs with new lengths. [The trade](WHY-IT-MATCHES-C.md#on-servers)
- **`first_mismatch` on 33 to 128 bytes without the 512-bit units,** except on Zen 5, which has such loads. They cost some
  Granite Rapids machines 2 ns, but every version without them is slower when the inputs differ. [The
  numbers](WHY-IT-MATCHES-C.md#on-servers)
- **Loops in place of the AVX2 addition kernels.** [Why](PLAN.md#avx2-addition)
- **The held Win64 and NEON multiply changes,** unless their stated cause is gone.
  [Why](PLAN.md#held-and-deferred)

## Verification ladder

Run every row that matches the change, from the SIMD.cr root. Before asking to push, run
everything this host supports. CI covers the rest.

| When | Command |
| --- | --- |
| Any edit in `src/` | `crystal build --no-codegen examples/demonstration.cr` |
| The same for x86-64 from another host | `crystal build --no-codegen --target x86_64-unknown-linux-gnu examples/demonstration.cr`. For a compiler change use `examples/vector-mathematics.cr`. |
| Always | `crystal tool format --check src spec examples tools` |
| Behavior changed | `SIMD_SKIP_COMPILE_PROBES=1 crystal spec --warnings all --error-on-warnings`. Compare failures with the starting revision. |
| `.crfrag` edited | `node tools/kernel-compiler-fragments.mjs --check` |
| Byte search or its dispatch changed | `tools/benchmark-versus-C.sh`, then again with `CYCLES=1` on a Mac, which covers both kinds of core |
| `*.md` edited | `python3 tools/check-docs.py --examples`, which checks links and runs the examples |
| `require` path or public API changed | `bash tools/verify-consumer.sh` |
| Spec file added, removed or renamed | `bash tools/verify-spec-inventory.sh` |
| x86 assembly edited | `python3 tools/check-vzeroupper-clobbers.py`, and `python3 -I tools/check-Win64-epilogues.py` if an AVX exit path changed |
| How an x86 kernel ends or what it returns changed | `python3 -I tools/elementwise/check-Win64-unwind.py NEW_DIRECTORY`, with LLVM's tools on the `PATH`. CI runs it on Windows. |
| x86 kernels moved | `crystal run tools/x86-backend-layout.cr -- --lint` |
| **Before a push, any host** | `bash tools/verify.sh` |
| **Before a push, with Docker** | The debug specs on Crystal 1.20.0, the oldest supported: `docker run --rm -v "$PWD:/src:ro" crystallang/crystal:1.20.0 bash -c 'cp -R /src /tmp/w && cd /tmp/w && SIMD_SKIP_COMPILE_PROBES=1 crystal spec'`. A debug build has several modules, and an LLVM intrinsic that works in the newest Crystal can crash an older one there. |
| x86 backend or fragment changed, on Apple silicon | `SIMD_ROSETTA_MASKS="none avx2 ssse3 all" tools/Rosetta-spec.sh`. It covers SSE2 to AVX2. Failures listed in `tools/Rosetta-known.txt` are Rosetta's own. |
| NEON or SVE kernel changed, on AArch64 Linux | `node tools/run-NEON-guards.mjs` and `node tools/run-numeric-guards.mjs --release` |
| SVE or SME changed, with Docker | `tools/SVE-spec.sh SPEC...`. See [below](#scalable-test-geometry). |
| Before a release, on x86-64 Linux | `node tools/verify-checkpoint.mjs`, which includes the graph fuzzer and the five x86 guard runners |
| Hardware this host lacks | `node tools/remote-check.mjs CHECK...` on another machine |

Keep `TMPDIR` outside the checkout. A new spec goes near related ones in
`tools/spec-partitions.txt`, because the Windows x64 job runs only `byte-scan-positions`, `byte-set`
and the entries from `spec/compiler-AVX-512_spec.cr` on.

### Scalable test geometry

Run the affected specs at all five SVE widths, in bits:

```sh
SIMD_SVE_VL="128 256 512 1024 2048" tools/SVE-spec.sh spec/linear-algebra_spec.cr
```

The streaming length for SME follows the SVE length unless `SIMD_SME_VL` is set. If a change
could confuse the two, run both unequal pairs:

```sh
SIMD_SVE_VL=128 SIMD_SME_VL=512 tools/SVE-spec.sh spec/linear-algebra_spec.cr spec/quantization_spec.cr
SIMD_SVE_VL=512 SIMD_SME_VL=128 tools/SVE-spec.sh spec/linear-algebra_spec.cr spec/quantization_spec.cr
```

An SME change must also pass the [permanent SME checks](CAPABILITY-PLAN.md#permanent-sme-checks).
QEMU shows that code is correct. It says nothing about speed.

## Definition of done

- The checks that match the change pass, with no new failures against the starting revision.
  Say which checks failed, were skipped or could not run.
- New behavior has a spec, listed once in `tools/spec-partitions.txt`.
- [CHANGELOG.md](../CHANGELOG.md) has a line if a caller could notice. Public contracts are updated
  in [README.md](../README.md), [API.md](API.md) or [OPERATIONS.md](OPERATIONS.md).
- [ARCHITECTURE.md](ARCHITECTURE.md) and [TECHNICAL-DEBT.md](TECHNICAL-DEBT.md) match the new
  structure.
- `Auto` keeps the old route wherever the new one is slower or the timing is unclear.
