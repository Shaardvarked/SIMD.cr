# Current work and checks

**Updated 26 December 2026.** Finished items leave this page and are recorded in the
[changelog](../CHANGELOG.md).

## State

- `first_mismatch`, `equal_bytes?`, `find_byte` and prepared-set searches run as fast as
  hand-written NEON on both kinds of core of an Apple M5 Pro. The exception is comparing inputs
  of one fixed length under 16 bytes, by up to 0.5 ns. [Why](WHY-IT-MATCHES-C.md)
- On x86-64 servers and Neoverse N2 they are slower than C in about a twentieth to a fifth of the cases,
  down from a third to over half. [Details](WHY-IT-MATCHES-C.md#on-servers)
- The last hosted CI run without a failed job was on `5c22063`. All 21 jobs that started passed,
  including AVX-512, Windows on x64 and Arm, SVE and macOS on Intel. The two macOS jobs on Arm never
  started, because GitHub had no free machine, and did not on the pushes before it either. Their
  checks pass on an Apple M5 Pro.
- The run on `5764f55` had five failed x86-64 jobs of 19 that started. The causes were a trace call
  inlined into `find_byte` and two tests of byte-set searches. Search results were correct, and all
  three are fixed since. None of the four macOS jobs got a machine.
- Nothing has been released. `shard.yml` says 0.3.0 and there is no tag.

## Next

1. Find out why `equal_bytes?` under 16 bytes is still behind C on Emerald Rapids and Neoverse, and time
   the aligned AVX2 loop on Zen 3.
   [What is known](WHY-IT-MATCHES-C.md#on-servers)
2. Move the other byte searches to the same standard as `first_mismatch`, but only where a
   consumer has a faster version of its own.

## Waiting on the owner

- **A private consumer** has a local change that waits for the owner's review.
- **Two questions from the [x86-64 tier report](reports/2026-12-x86-tiers.md):** whether `main`
  gets branch protection (Q7), and whether the checkpoint report keeps its `avx512` and guard
  items (Q13).

## Do not reopen

- **A faster NEON loop for `last_mismatch`,** including candidate R.
  [Why](PLAN.md#byte-comparison)
- **A combined first and last mismatch call.** [Why](PLAN.md#byte-comparison)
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
| x86 kernels moved | `crystal run tools/x86-backend-layout.cr -- --lint` |
| **Before a push, any host** | `bash tools/verify.sh` |
| x86 backend or fragment changed, on Apple silicon | `SIMD_ROSETTA_MASKS="none avx2 ssse3 all" tools/Rosetta-spec.sh`. It covers SSE2 to AVX2. Failures listed in `tools/Rosetta-known.txt` are Rosetta's own. |
| NEON or SVE kernel changed, on AArch64 Linux | `node tools/run-NEON-guards.mjs` and `node tools/run-numeric-guards.mjs --release` |
| SVE or SME changed, with Docker | `tools/SVE-spec.sh SPEC...`. See [below](#scalable-test-geometry). |
| Before a release, on x86-64 Linux | `node tools/verify-checkpoint.mjs`, which includes the graph fuzzer and the five x86 guard runners |
| Hardware this host lacks | `node tools/remote-check.mjs CHECK...` on another machine |

Keep `TMPDIR` outside the checkout. A new spec goes near related ones in
`tools/spec-partitions.txt`, because the Windows x64 job runs only the entries from
`spec/compiler-AVX-512_spec.cr` on.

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
