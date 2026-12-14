# Win64 unwind checks

Routine CI runs the generated consumer and Windows specs before checking
unwind records. The strict job tests codegen, adjacent kernels and distances
in S1 (`--release --no-debug`). A separate Linux job replays the Windows
receipts against the same commit. The Ubuntu verification job runs the
offline mapping, analysis and validator tests. Windows checks PowerShell
exit handling.

## Run all seven modes

After a compiler, generator, ABI or harness change, select **W1c Win64 native
controls** in Actions and run it on the ref under review. Once the workflow
is on the default branch, the equivalent command for main is

```sh
gh workflow run win64-w1c.yml --ref main
```

Require the Windows controls and the independent replay to pass. Check all
21 mode/family results for complete coverage, zero holds, zero late cleanups
and zero incorrect recoveries. Check the direct and public execution records
separately. An unwind check on an AVX2 host does not prove AVX-512 execution.

## Investigate drift

The current checkout supplies the source tree and per-kernel file hashes for
each run. Replay checks them again. A comment change needs no inventory update.
If an emitted body changes, compare the disassembly, register assignments,
cleanup placement, helper calls and unwind records against the last passing
run. Review the affected expectation and add a regression test before accepting
a new shape or compiler. Rerun the seven modes on the updated ref.

The W3 comparison reproduces the original distance experiment. Its baseline
and candidate trees and historical source hashes remain pinned. Routine CI
and the seven-mode workflow each hash their own workflow and harness files
and can run without the W3 workflow or pair action.
