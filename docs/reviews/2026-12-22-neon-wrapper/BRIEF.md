# Reviewing the reverse byte comparison

Two read-only byte slices have the same size. The operation returns the greatest differing offset or nil. The optimization target is a public call with its existing validation, dispatch and tracing semantics. Keep the byte and string contracts, supported explicit tiers and the feature mask behavior. No overreads are permitted. Two inputs may overlap. There is no padding, alignment, common-offset or length distribution guarantee.

This directory follows an independent review of a previous study on Apple M5 Pro. It adds new linked programs and new observations. The implementation under test is from SIMD.cr `b12569ed15300e677d59effed4a44da294484a0a` in `source.tar`. It may differ from a working checkout. The native builds were Crystal 1.22.3 with LLVM 23.1.7, macOS 27.2, 16384-byte pages and reported 128-byte lines. Nothing in this directory changes the working library.

## A useful order for another independent review

1. Read `protocol.md`, `probe.cr`, the two byte-search files in `source.tar`, the patches and `asm/`. Predict which differences should follow the wrapper, which should follow the data layout and which might change with code position. Write down a counterexample or test that could overturn each explanation.
2. Inspect the active process order, addresses and caller. Verify that the link intervention actually moved all relevant paths and that the duplicate controls have identical relevant assembly. The primary timing loop calls `reverse` and consumes the answer. The additional study in `transfer-plan/` also includes `paired`. Check the conditions under which each search actually runs. Identify what kind of time each measures. Consider the event order and invalid calls separately from speed.
3. Compute at least one matched case from the raw observations. Try the transition from depth 15 to 16 on 256-byte inputs. Examine all four combinations of link position and interior layout. Keep paired ratios distinct from ratios of independent medians. Inspect the full distributions of a noisy or bimodal case.
4. Use `REPRODUCE.md` to replay the recorded results. Compare the direct and conditional results in `transfer/` against their own controls. Inspect the independent concentration experiment under `offsets/` and the same-object links under `placement/` separately. Compare the two hypotheses that changing the low address bits influences all implementations equally or changes their relative ranking.
5. Only then read `README.md` and `TABLES.md`. Identify the strongest evidence against their conclusions. Distinguish a correct patch, a convincing mechanism and a change eligible for integration.

An actionable finding names the source or data row, the observation, the competing explanation and the smallest experiment that would distinguish them. A CPU-specific causal claim needs more than a timing correlation. No one has established the real-world distribution of endpoints from these data.

Use a separate output directory for notes or experimental builds. The existing replay is read-only and requires no native CPU or compilation. If several reviewers share the host, reserve any new timing runs for a separate interval. Keep comparisons against this evidence separate from any proposed new acceptance criteria.
