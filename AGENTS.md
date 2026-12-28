# Working on SIMD.cr

SIMD.cr is a Crystal shard of SIMD kernels written with inline assembly, plus a macro
compiler that generates new ones. Its readers are the owner and the coding agents that
work on the owner's other shards. This page says what to read, what to run and what must
not happen.

## Read what your task needs

| Task | Read |
| --- | --- |
| Call an operation from another shard | [README.md](README.md), then its table in [docs/API.md](docs/API.md) |
| Build one kernel from several steps | [docs/COOKBOOK.md](docs/COOKBOOK.md), then [docs/OPERATIONS.md](docs/OPERATIONS.md) |
| Decide whether SIMD is worth it | [docs/BENCHMARKS.md](docs/BENCHMARKS.md) |
| Make a kernel as fast as hand-written C | [docs/WHY-IT-MATCHES-C.md](docs/WHY-IT-MATCHES-C.md) |
| Add or change a ready-made kernel | [docs/ADDING-AN-OPERATION.md](docs/ADDING-AN-OPERATION.md) and the [assembly rules](docs/ARCHITECTURE.md#rules-for-hand-written-assembly) |
| Change the kernel compiler | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#crfrag-compile-time-macro-compiler-pipeline) |
| Pick up open work, or run the checks | [docs/TRIAGE.md](docs/TRIAGE.md) |
| Understand why something is the way it is | [docs/PLAN.md](docs/PLAN.md) |

`docs/history/`, `docs/reviews/` and `docs/reports/` are records. Do not take current
behavior or priorities from them.

## Rules

**Never publish the wrong thing.** The GitHub repository is public so that CI runs for
free.

- Never push anything without the owner's yes for that push. Every file and commit
  message on `main` is public.
- Never push `local/history-before-squash` or anything built on it, and never use
  `git push --all` or `--mirror`. That branch holds the commits from before `main` was
  squashed on 24 December 2026, and they name private projects.
- Never write the name, paths or internals of a private consumer in this repository, in a
  commit message or in a pull request. Say "a private consumer". Search the whole patch
  before asking to push.

**Match hand-written code before adding features.** Close a gap between SIMD.cr and
equivalent hand-written SIMD before starting a new operation. After you change a byte
search, `first_mismatch`, `equal_bytes?` or their dispatch, run
`tools/benchmark-versus-C.sh`.

**Keep the contracts.** A kernel never reads or writes outside the slices it is given. An
explicit backend is a ceiling. Checks happen before the first write. Results do not
depend on the backend except where [docs/API.md](docs/API.md) says so.

**Commit without changing Git configuration.** Use
`git -c user.name="Crystal SIMD contributors" -c user.email="simd@localhost" commit`, with
no co-author line. Force pushes and deleting remote branches are the owner's to do.

**Do not spend money.** Paid APIs, cloud machines and other companies' models need the
owner's yes for each run.

## Check your work

Match the checks to the change. [The ladder](docs/TRIAGE.md#verification-ladder) lists
them all.

| You changed | Run |
| --- | --- |
| Anything, before a commit | `crystal tool format --check src spec examples tools` |
| A kernel or dispatcher | Its spec, `spec/explicit-tier_spec.cr` and `spec/guard-pages_spec.cr` |
| A `.crfrag` fragment | `node tools/kernel-compiler-fragments.mjs --check` and the compiler specs |
| Documentation | `python3 tools/check-docs.py --examples` |
| Anything, before asking to push | `bash tools/verify.sh`, about 5 minutes |

## Things that go wrong

- **AArch64 needs LLVM 16 or later.** On macOS use Homebrew's Crystal with
  `MACOSX_DEPLOYMENT_TARGET=26.0`, or the linker prints warnings.
- **Keep `TMPDIR` outside the checkout.** The specs that check compiler errors fail when it
  is inside.
- **A new spec file must be in `tools/spec-partitions.txt`,** near related specs. Windows CI
  runs only `byte-scan-positions`, `byte-set` and the entries from `spec/compiler-AVX-512_spec.cr` on.
- **A skipped example fails CI.** Its runs with CPU features turned off need `0 pending`. When a
  feature is missing, leave the example with `next unless`, not `pending!`.
- **Macro parameters are named by role.** `input:` is the first source, `src_<name>:` any
  other, `dst:` or `dst_<name>:` a destination. Any other name is a scalar.
- **Timing is noisy.** Unchanged code can move by 5% when its address changes. Alternate the
  two builds, compare medians of at least five runs and time the public call. On a Mac,
  `CYCLES=1 tools/benchmark-versus-C.sh` counts cycles and instructions, which move far less.
- **File names are case-sensitive on Linux** and not on macOS. `tools/check-docs.py` checks
  the exact case of links.
