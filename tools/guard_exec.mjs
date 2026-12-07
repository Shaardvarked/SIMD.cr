// How the guard runners (tools/run_*_guards.mjs) start a guard binary.
// SIMD_GUARD_EXEC, if set, is a command prefix split on whitespace that the
// binary runs under: CI sets `sde64 -spr --` on a runner without AVX-512,
// to run the guard pages under Intel SDE's emulation. The build is never
// wrapped.
const prefix = (process.env.SIMD_GUARD_EXEC || '').split(/\s+/).filter(Boolean);

export const guardCommand = (exe, argv) => (prefix.length ? [prefix[0], [...prefix.slice(1), exe, ...argv]] : [exe, argv]);
