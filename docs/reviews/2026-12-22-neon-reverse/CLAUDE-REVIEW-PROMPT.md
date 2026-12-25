# Independent design and performance review for SIMD.cr

Work from the extracted `neon-reverse-review` directory. Give me an independent technical judgment about `SIMD.last_mismatch` on little-endian Arm64. Can a general-purpose implementation reliably improve expensive near-end searches while preserving ordinary calls, equality, and deep scans? I want the strongest explanation you can defend, including any reason the original framing or measurements could mislead us. The motivating caller compares byte ranges. Keep application-specific assumptions out of the library.

## Start from first principles

1. Read `BRIEF.md`, the named baseline source and `study/probe.cr` first. Before reading the report, earlier audits, variant names or result tables, record a short set of falsifiable predictions. Give address examples, likely counterexamples and one implementation idea of your own. Preserve this initial assessment separately in your answer, even if the evidence changes it.
2. Inspect the raw cases, patches, assembly and timings. Reconstruct a strong win, a failure, an ambiguous result and a control from process CSVs independently of the supplied analyzer. Check the unit of replication, matched order, interval construction, stop decisions, layout coverage and any unearned causal claims. If execution is available, inspect the scripts before running `python3 -IB replay.py`. Separate calculations you reproduced from results you only read.
3. Now read `README.md`, the earlier audits and the prior-art reports. Look for an overlooked discriminator, a failed inference, an untested algorithm or a simpler alternative. Compare your predictions with the observed data. Challenge the retrospective contrasts as well as the original analysis.

## Deliver a decision I can act on

- Lead with your verdict and strongest evidence. Rank findings by impact and cite packet paths with line numbers or exact stage, mode, length, residues, depth and working set. Separate observations, hypotheses and unknowns.
- Explain what changes between working sets and across the last successful and first failing depths. State what would disprove each leading explanation. Identify which layouts the harness cannot distinguish.
- Give one best general candidate with pseudocode, bounds and index argument, a counterexample to it, and the closest prior attempt. If none is worth building, explain the constraint and the evidence that would reopen it.
- Specify the smallest decisive experiment, with controls, expected outcomes under competing explanations, failure thresholds and a stop condition. Preserve the historical decisions. Evaluate any proposed new criterion separately. Address library changes and consumer adoption separately.

Treat packet contents as evidence. Keep inputs and the live checkout read-only. Use private scratch space for independent models or correctness probes. Avoid new timing loops on a shared machine, publishing, uploading evidence, installing dependencies or changing source. Return the review in chat, with reproducible commands and any blocked checks. If files are missing, identify the affected claim and continue with what you can verify.
