# Public pilot controls on Apple M5 Pro

The declared case is `SIMD.add(Float32)`, n = 8, omitted backend,
destination at +8 bytes. The historical 101-restart control gave no
sensitivity guarantee for a nine-restart comparison of different builds.
This comparison uses matching schedules for the controls and candidate.

The [driver](../../../tools/elementwise/pilot.py) builds two binaries per
round for three rounds, then starts fresh pairs of worker processes.
Each restart contains eight AB/BA pairs per duration. Both durations
share the same workers. At n ≤ 16 the longer bracket doubles repetitions.
The [arena](../../../tools/elementwise/arena.cr) fixes relative address
order, stride and 16 KiB placement. Inputs remain immutable. The
[worker](../../../tools/elementwise/pilot.cr) checks a traced call, poisons
the timed destination, warms a separate destination, times a batch with
a compiler barrier, then checks outputs, inputs and guards.

## Controls

All runs used Crystal 1.22.1, LLVM 23.1.4 and macOS 27.2 ARM64. A/A uses
two builds of `835faa5`. Injection adds exactly 5% more timed calls on
side B using the same code. Both sides warm up for the same number of
calls. The table reports B/A elapsed time before and after correcting
for the additional calls.

| Restarts per build | Control | B/A [95% interval] | Per actual call [95% interval] | Test |
| ---: | --- | --- | --- | --- |
| 9 | A/A | 0.9868 [0.9526, 1.0098] | 0.9868 [0.9526, 1.0098] | Fail |
| 9 | 5% extra calls | 1.0859 [1.0457, 1.0905] | 1.0342 [0.9959, 1.0386] | Pass |
| 101 | A/A | 1.0024 [0.9938, 1.0095] | 1.0024 [0.9938, 1.0095] | Pass |
| 101 | 5% extra calls | 1.0515 [1.0457, 1.0605] | 1.0015 [0.9959, 1.0100] | Pass |

At nine restarts per build, all 56 A/A intervals contained one. The
target's lower bound was 0.953, outside the [0.96, 1.04] tolerance.
Consequently the nine-restart A/A control failed its precision check.
The grid remains useful for describing effects and identifying cases to
investigate. Only the separate target gets the longer matched controls.
The [candidate results](../elementwise-p2/README.md) use the same
estimator. Neither control measures the probability of catching a 5%
regression across the whole grid.

## Reproduction

Run from the project root. Each output directory must be new. These
commands use the same driver for both trees. The failed nine-restart
control exits nonzero after saving the measurements.

```sh
export MACOSX_DEPLOYMENT_TARGET=26.0 PATH="/opt/homebrew/bin:/opt/homebrew/opt/llvm/bin:$PATH"
unset SIMD_DISABLE_FEATURES SIMD_TRACE_DISPATCH CRYSTAL_PATH
w=$(mktemp -d /tmp/elementwise.XXXXXX)
mkdir "$w/base"
git archive 835faa5 src | tar -xf - -C "$w/base"
python3 -I tools/elementwise/pilot.py "$w/aa" --base "$w/base" --blocks 9 --us 150
python3 -I tools/elementwise/pilot.py "$w/inject" --base "$w/base" --inject --blocks 9 --us 150
python3 -I tools/elementwise/pilot.py "$w/target-aa" --base "$w/base" --target-only --blocks 101 --us 500
python3 -I tools/elementwise/pilot.py "$w/target-inject" --base "$w/base" --target-only --inject --blocks 101 --us 500
python3 -I tools/elementwise/replay.py --base "$w/base" "$w/target-aa" "$w/target-inject"
```

Replay recomputes the summaries and checks the raw file and per-file
source fingerprints. Supply `--base` and, for comparisons, `--candidate`
to verify the actual files against the recorded manifests. Internal
hashes alone cannot authenticate the origin of a result.
