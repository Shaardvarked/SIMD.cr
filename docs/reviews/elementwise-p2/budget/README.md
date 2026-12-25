# Cold build budget

The earlier timing ratios divided a candidate-only run by a baseline
from a different, busier run. Those ratios are withdrawn. Each task now
runs against the production baseline `835faa5`, the research reference
`d58a4d1` and the working candidate in rotating order across three rounds.

The [measurement tool](../../../../tools/elementwise/budget.py) runs on
Apple M5 Pro with macOS 27.2, Crystal 1.22.1 and LLVM 23.1.4. It uses
separate empty caches. The spec row includes building and executing
each revision's own full debug suite. All revisions use the same
176-signature consumer. ARM64 sizes are linked bytes. Linux x86-64
sizes are the sum of text and read-only data sections of a cross-built
object. Times in seconds include cross-compilation where applicable.

```sh
out=$(mktemp -d /tmp/elementwise.XXXXXX)
python3 -I tools/elementwise/budget.py "$out/budget" --candidate . --base 835faa5
```

## Results

All 81 measurements followed the planned order. The candidate's three
cold spec builds and runs took 70.29, 70.11 and 76.37 seconds.
Each column reports the median of three observations. The ratios divide
the candidate median by the lower of the two baseline medians for that
metric. The limit is 1.10 for every ratio.

| Task | 835faa5 s | d58a4d1 s | Candidate s | Time ratio | 835faa5 B | d58a4d1 B | Candidate B | Size ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| spec | 69.396 | 70.721 | 70.290 | 1.013 | — | — | — | — |
| arm64-debug-omitted | 1.010 | 0.994 | 1.016 | 1.022 | 2200408 | 2200408 | 2234072 | 1.015 |
| arm64-debug-runtime | 0.987 | 1.012 | 0.993 | 1.006 | 2220376 | 2220376 | 2254088 | 1.015 |
| arm64-release-omitted | 4.349 | 4.456 | 3.825 | 0.880 | 667864 | 667864 | 598088 | 0.896 |
| arm64-release-runtime | 4.371 | 4.497 | 4.307 | 0.985 | 686904 | 686904 | 683176 | 0.995 |
| x86_64-debug-omitted | 0.864 | 0.848 | 0.887 | 1.046 | 1454365 | 1454365 | 1409565 | 0.969 |
| x86_64-debug-runtime | 0.846 | 0.875 | 0.891 | 1.053 | 1467133 | 1467133 | 1426541 | 0.972 |
| x86_64-release-omitted | 4.637 | 5.335 | 4.175 | 0.900 | 663009 | 663009 | 583413 | 0.880 |
| x86_64-release-runtime | 5.124 | 4.692 | 4.337 | 0.924 | 665877 | 665877 | 581129 | 0.873 |

All nine time comparisons and all eight size comparisons passed against
each baseline. These measurements describe the tested host and compiler.

## Timing interruptions

The table retains the original run. The tool measured 833 seconds with
the monotonic clock. About 44 minutes passed on the wall clock. In five
cases the time between the creation of consecutive build logs exceeded
the measured task time by more than one second. The gaps ranged from
85 to 747 seconds. They affected the second round of x86-64 release
with a runtime backend and the third round of the spec suite and x86-64
release with the backend omitted.

To check whether the interruptions changed the conclusion, I repeated
all three inputs for each affected task and round in the original order,
with fresh caches and the same source fingerprints. The largest gap was
0.273 seconds. Replacing those nine observations for this check alone
gave the following ratios. The 1.10 limit still held in every case.

| Time comparison | Original | With uninterrupted repeats |
| --- | ---: | ---: |
| Full spec build and run | 1.013 | 1.013 |
| x86-64 release, omitted | 0.900 | 0.866 |
| x86-64 release, runtime | 0.924 | 0.858 |

All repeated sizes matched. The change in x86-64 times shows why the
budget is more useful for identifying large overruns than for estimating
small compile-time gains.

## Source identity

The fingerprints below used the original, unversioned algorithm. It
included only `.cr` files in `src`, `spec` and `tools/elementwise`. The
[budget script](../../../../tools/elementwise/budget.py) now includes
`.crfrag` files and records `crystal_sources_version: 2` in `inputs.json`.
Compare hashes generated with the same version.

Both baselines have the same fingerprint after adding the common consumer and inventory.
Commit `6acd0612caa1` preserves the measured source files. A later test
adds edge values to the last lane and changes the spec fingerprint.
The [timing pilot](../README.md) uses only library and worker sources,
so its fingerprint is unchanged.

- Both baselines — `eaa3465a956d56f53e318942f065fdd55afd0939a1c97a1ad9f2e20c507bff3b`
- Measured candidate — `c0f1e802c033361b67c5042331d7310fa259ea9db6bfe01e568367db5d15fa87`
