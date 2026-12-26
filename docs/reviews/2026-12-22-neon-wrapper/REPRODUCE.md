# Replaying the wrapper experiment

> **The raw data is gone.** On 26 December 2026 the owner deleted most of the
> `SIMD.cr-archive/` folders that this page names. Their written reports are in
> `SIMD.cr-archive/2026-12-26-old-reports/`, under the same folder names.

Use the directory containing `source.tar` and `freeze.sha256`. The local archive is under `SIMD.cr-archive/2026-12-22-neon-wrapper.rECsWDZY/` alongside the SIMD.cr checkout. A smaller export lives under `neon-wrapper-review/` there. It includes the raw timing files, recorded disassembly, exact inputs and logs. The original archive additionally keeps machine executables and objects, exploratory build diagnostics, Claude's original scratch sources and logs, and working-tree integrity records. No compiled candidate has to run to audit the tables.

## Verify existing measurements

Use a recent Python 3 with assertions enabled, at least Python 3.10. Replaying the measurements never starts a timer, compiles source or runs experimental binaries. Read the included code before running it.

```sh
shasum -a 256 -c SHA256SUMS
python3 -IB replay.py
```

Use the manifest command in the exported directory. The original archive has specific manifests, including `freeze.sha256` for the pretrial inputs and `extended.sha256` for the longer calibration. The original binaries and objects have their own frozen identifiers. The replay checks them when the directories are present. In the portable directory it compares their recorded identifiers across build, stage and input logs. It cannot prove the recorded assembly came from a particular binary without the binary.

The replay also runs the log checks in `verify-logs.py`. These verify the stored spec totals, validation counts, platform evidence, caller decisions and cross-compiled prologues. The replay checks the builds and the two oracle log lines per link. It recreates `assembly.csv` using the local disassembly and the reviewer's `claude/emu.py`. The interpreter assumes the feature bit and the dispatch sink's location. It is an aid for checking the instructions, addresses and loads in the pinned program. It has no processor timing model. `windows.py` adds an independent expected load sequence, including second-window crossings and virtual maximum-size slices.

The pilot and comparison inputs are specified by the corresponding `.run` and `.cases` files. The first number in a run file is the starting seed. The second is the number of rounds. The remaining names are the participating modes. Each CSV under a stage directory represents one process. Rows identify byte count, first pair's two end residues, depth, placement of the data, whether a conditional pair of calls runs, loops, sample and time. Missing positions, bad ordering, nonpositive samples and unbalanced process schedules cause the replay to fail.

1. `replay.py` recomputes process medians, paired estimates and decisions directly from the raw CSVs, including duplicate-control precedence.
2. `assess.py` separately reproduces the entire primary table byte for byte. It checks two implementations of the exact percentile intervals. `quantiles.py` and `independent.py` are retained from earlier work. Only their interval functions are used here. Their standalone entry points target earlier studies.
3. `compare.py` produces the placement, layout and source contrasts. `interactions.py` computes how the matched variant-to-base ratio changes from one layout or placement to another. `summary.py` tabulates outcomes. `render.py` builds the selected Markdown tables. The archived stage `.pass` marker means its analyzer exited zero. It grants no performance credit to any candidate.

For a manual check, choose one stage. Read the line for `n=256, x=512, y=512, d=16, layout=1, both=0` in its cases file. For each seed and mode take the median of the seven matching records, then divide the copy observation by the corresponding original in that round. Inspect the interval over the paired vector. Repeat for layout 2. When studying a relative change, form both variant/base ratios within a round, then divide those ratios, then compute the median. This order matters.

## Supplemental records

The main replay invokes each of these checks. They can also be run individually from the archive root.

- `python3 -IB offsets/replay.py` checks the concentration experiment on eight linked binaries. `offsets/offsets/` contains the raw observations. For each line of `offsets/comparisons.csv`, `label` is the measured grouping. `reference` identifies the grouping used in the denominator, and `ref_d` identifies its mismatch depth. `1x128` is the common interior endpoint. Columns headed `vs_base` give a comparison with the unmodified implementation for the chosen layout. `interaction` divides that ratio by the corresponding ratio on the reference layout within the same round.
- `python3 -IB transfer-plan/analyze.py` prints the full table for the additional caller and boundary jobs. The files in `transfer/` identify mode and seed. In the input, `both=1` means a reverse search only on a forward mismatch. An equal job uses `d=-1`, a mismatch only at the first byte uses `-2`, only at the last byte uses `-3` and only in the middle uses `-4`. The ordinary and paired grids were deduplicated on all fields except loop counts. The two long grids are reference inputs with no recorded timing. `paired.py` checks the conditional caller listings and memory loads on all 39 distinct input shapes independent of repetition.
- `python3 -IB placement/replay.py` checks the code-placement experiment. All links use the same leafin object recorded in the original build log. In `placement/links/`, `base` and `copy` are the +44 links, `zero` and `repeat` the +0 links. These names refer solely to that experiment. The final link procedure places the two padding objects in natural link order. A preliminary attempt using an order file had moved both padding objects ahead of the program. Checking actual addresses caught the error before timing. It received no observations.
- `python3 -IB windows.py` checks exact per-operand sequences in a model, including sparse virtual slices. `python3 -IB distribution.py` shows the unusual duplicate-control distribution for the 16 KiB staggered job.

## Rebuild a candidate for correctness only

The following is for a fresh directory on a matching Apple Silicon host. The scripts assume the recorded Homebrew LLVM 23 path. The pinned source archive was created with `git archive` from revision `b12569ed15300e677d59effed4a44da294484a0a`. Source and spec checks use temporary copies with isolated compiler caches.

```sh
packet="$PWD"
work="$(mktemp -d)"
cp "$packet"/{source.tar,probe.cr,trace.cr,limit.cr,*.patch,pad.s,pad.order,build.py,correctness.sh,specs.sh,cross.sh,rosetta.sh,linux.sh} "$work/"
cd "$work"
python3 -IB build.py base copy inline leaf leafin guard cut cutin
bash correctness.sh base leaf leafin cut cutin
for mode in leaf leafin cut cutin; do bash specs.sh "$mode"; done
bash cross.sh base leaf leafin cut cutin
SIMD_ROSETTA_CRYSTAL="$HOME/.local/share/mise/installs/crystal/1.22.3/bin/crystal" bash rosetta.sh base leaf cut leafin cutin
bash linux.sh leaf
bash linux.sh cutin
```

This example assumes a shell with brace expansion. The optional Rosetta example uses the recorded location of the universal compiler. Set it to the comparable installation if yours differs. `build.py` verifies the compiler's object against the linked input, then links twice with 44 bytes of unused text at opposite ends. It checks both builds without tracing and with NEON enabled and masked in separate processes. Test-only callback hooks in `trace.cr` are confined to the separate correctness executable. They never appear in a timed executable. `cross.sh` produces Linux objects only. `rosetta.sh` uses the project's translation wrapper. `linux.sh` requires both recorded local ARM64 image digests, disables networking and pulls nothing. These commands require their respective host prerequisites.

The timing driver intentionally refuses to overwrite a stage. To run a new study elsewhere, review `protocol.md`, create an independent directory, rebuild the binaries, inspect assembly, create new manifests and calibrate the new environment. The historical evidence and seeds are retained for reproduction. A new compiler, code position or host requires its own controls. Do not merge observations from a new run into these files.
