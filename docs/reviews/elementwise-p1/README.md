# Elementwise dispatch decisions

The [standard and wide resolvers](../../../src/SIMD/runtime/CPU.cr) validate
an unsupported explicit backend before reporting a negative length, minimum
or wide threshold. Auto considers only the architecture compiled into the
binary. Explicit requests retain their tier ceilings and feature checks.

Elementwise AVX-512 Auto selection requires the kernel features, AVX-VNNI
or AVX512-FP16, and at least 256 bytes. An explicit AVX512 request still
needs all kernel prerequisites. Byte scans keep their own 512-byte threshold.
The Boolean policy removes a reachable sentinel near 2 GiB.

The [policy specs](../../../spec/elementwise-policy_spec.cr) cover these
thresholds without allocating large buffers. [Shift validation
specs](../../../spec/elementwise-shift-validation_spec.cr) pin the different
error order for one-count operations and the exact overlap messages. An
elementwise trace now uses the actual selection, including the outer event
and child calls of an unfused predicate.

## Why the implementation changed after review

The original M5 prototype compared an out-of-line float error helper,
a shorter overlap test and a cached tier against the policy patch. The
first two gave no material public gain. Caching the tier helped add at eight
elements but slowed three shorter calls. None shipped.

The first combined release grid used snapshot `3975880e83cd`, before the
last Scalar clamp changes. Its classifier put 17 cases into one unresolved
bucket. In seven of those, every initial order and duration score exceeded
one. They were omitted-backend Float32 add at 4, 8 and 16 elements at
both offsets, plus 33 elements at +8 bytes. At the declared eight-element
target the initial ratios were 1.021–1.077. The earlier aggregate summary
obscured that consistent direction. It cannot establish absence of a
regression or describe the final source tree.

The revised resolvers exclude x86 checks from ARM64 Auto calls and the
NEON check from x86-64. This keeps dispatch static and avoids new global
state. The [current comparison](../elementwise-p2/README.md) measures the
whole change against `835faa5`. It cannot assign the entire difference
to one edit.
