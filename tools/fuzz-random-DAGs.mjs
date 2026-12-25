// Seeded randomized DAG fuzzer for SIMD.
//
// Usage:
//   node tools/fuzz-random-DAGs.mjs [--seed N] [--count N] [--high-registers] [--release] [--out DIR]
//
// Generates `count` valid-by-construction SIMD DAGs by sampling from 10 integer
// and floating-point element types and varying compiler options. A run may omit
// types. Compiles the DAGs into one Crystal binary (with CRYSTAL_CACHE_DIR
// under --out) and checks parity against Scalar across lengths 0..131.
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

let seed = 42;
let count = 24;
let highRegisters = false;
let release = false;
let outDir = null;

const args = process.argv.slice(2);
for (let i = 0; i < args.length; i++) {
  if (args[i] === '--seed' && args[i + 1] !== undefined) {
    seed = Number(args[++i]);
  } else if (args[i] === '--count' && args[i + 1] !== undefined) {
    count = Number(args[++i]);
  } else if (args[i] === '--high-registers') {
    highRegisters = true;
  } else if (args[i] === '--release') {
    release = true;
  } else if (args[i] === '--out' && args[i + 1] !== undefined) {
    outDir = path.resolve(args[++i]);
  } else {
    throw new Error('Usage: node tools/fuzz-random-DAGs.mjs [--seed N] [--count N] [--high-registers] [--release] [--out DIR]');
  }
}

if (!Number.isSafeInteger(seed) || seed < 0) {
  throw new Error(`Invalid --seed: ${seed}`);
}
if (!Number.isSafeInteger(count) || count < 1 || count > 500) {
  throw new Error(`Invalid --count: ${count} (expected 1..500)`);
}

if (!outDir) {
  const baseTmp = process.env.TMPDIR || os.tmpdir();
  outDir = path.join(baseTmp, `simd-random-dags-seed${seed}-n${count}${highRegisters ? '-high-reg' : ''}${release ? '-release' : ''}`);
}

// Deterministic Mulberry32 PRNG
function makeRng(initSeed) {
  let a = (initSeed >>> 0) || 1;
  return {
    next() {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    },
    int(lo, hi) {
      return lo + Math.floor(this.next() * (hi - lo + 1));
    },
    bool(p = 0.5) {
      return this.next() < p;
    },
    pick(arr) {
      return arr[Math.floor(this.next() * arr.length)];
    },
  };
}

const rng = makeRng(seed);

const INT_TYPES = [
  {name: 'UInt8', slice: 'Bytes', signed: false, bits: 8, randFn: 'rand_u8', sentinel: '0xA5_u8', scalarLit: (v) => `${v & 0xFF}_u8`},
  {name: 'Int8', slice: 'Slice(Int8)', signed: true, bits: 8, randFn: 'rand_i8', sentinel: '-99_i8', scalarLit: (v) => `${((v & 0xFF) << 24) >> 24}_i8`},
  {name: 'UInt16', slice: 'Slice(UInt16)', signed: false, bits: 16, randFn: 'rand_u16', sentinel: '0xBEEF_u16', scalarLit: (v) => `${v & 0xFFFF}_u16`},
  {name: 'Int16', slice: 'Slice(Int16)', signed: true, bits: 16, randFn: 'rand_i16', sentinel: '-12345_i16', scalarLit: (v) => `${((v & 0xFFFF) << 16) >> 16}_i16`},
  {name: 'UInt32', slice: 'Slice(UInt32)', signed: false, bits: 32, randFn: 'rand_u32', sentinel: '0xDEAD_BEEF_u32', scalarLit: (v) => `${v >>> 0}_u32`},
  {name: 'Int32', slice: 'Slice(Int32)', signed: true, bits: 32, randFn: 'rand_i32', sentinel: '-987654321_i32', scalarLit: (v) => `${v | 0}_i32`},
  {name: 'UInt64', slice: 'Slice(UInt64)', signed: false, bits: 64, randFn: 'rand_u64', sentinel: '0xDEAD_BEEF_CAFE_BABE_u64', scalarLit: (v) => `${BigInt.asUintN(64, BigInt(v))}_u64`},
  {name: 'Int64', slice: 'Slice(Int64)', signed: true, bits: 64, randFn: 'rand_i64', sentinel: '-2401053088876216593_i64', scalarLit: (v) => `${BigInt.asIntN(64, BigInt(v))}_i64`},
];

const FLOAT_TYPES = [
  {name: 'Float32', slice: 'Slice(Float32)', randFn: 'rand_f32', lit: (x) => `${x}_f32`, zeroLit: '0.0_f32', epsLit: '0.25_f32', oneLit: '1.0_f32'},
  {name: 'Float64', slice: 'Slice(Float64)', randFn: 'rand_f64', lit: (x) => `${x}_f64`, zeroLit: '0.0_f64', epsLit: '0.25_f64', oneLit: '1.0_f64'},
];

function pad2(n) {
  return String(n).padStart(2, '0');
}

function makeTable(len) {
  const vals = [];
  for (let i = 0; i < len; i++) {
    vals.push(rng.int(0, 255));
  }
  return `[${vals.join(', ')}]`;
}

const TERMINAL_RE = /^(?:store|sum_\w+|dot_\w+|min_reduce|max_reduce|any_match|first_match|all_match|count_match)\s*\(/;
const NESTED_FMA_RE = /(?:\(\s*v\d+\s*\*\s*v\d+\s*\)\s*[+-]\s*v\d+|v\d+\s*[+-]\s*\(\s*v\d+\s*\*\s*v\d+\s*\))/;

function extractVars(expr) {
  return expr.match(/\bv\d+\b/g) || [];
}

function hasLiveOp(lines, pred) {
  const live = new Set();
  for (let i = lines.length - 1; i >= 0; i--) {
    const line = lines[i].trim();
    const eqIdx = line.indexOf('=');
    if (eqIdx < 0) {
      if (TERMINAL_RE.test(line)) {
        for (const v of extractVars(line)) live.add(v);
      }
      continue;
    }
    const lhs = line.slice(0, eqIdx).trim();
    const rhs = line.slice(eqIdx + 1).trim();
    if (!live.has(lhs)) continue;
    if (pred(line, rhs, lhs)) return true;
    for (const v of extractVars(rhs)) live.add(v);
  }
  return false;
}

let fmaInfixCycle = 0;
function formatNestedFMA(r, a, b, c) {
  const form = fmaInfixCycle++ % 3;
  if (form === 0) return `${r} = (${a} * ${b}) + ${c}`;
  if (form === 1) return `${r} = (${a} * ${b}) - ${c}`;
  return `${r} = ${c} - (${a} * ${b})`;
}

let bitShiftCycle = 0;
const BIT_SHIFT_CYCLE_BUNDLES = [
  {signed: false, bits: 16, ops: ['shl_var', 'shr_var', 'rotl_var', 'rotr_var', 'rotl_const', 'rotr_const', 'lzcnt', 'tzcnt'], forceVBMI2: true},
  {signed: true, bits: 32, ops: ['sar_var', 'shl_var', 'rotl_var', 'rotr_var', 'rotl_const', 'rotr_const', 'lzcnt', 'tzcnt'], forceCD: true},
  {signed: true, bits: 64, ops: ['sar_var', 'rotl_var', 'rotr_var', 'rotl_const', 'rotr_const', 'lzcnt', 'tzcnt'], forceCD: true},
  {signed: false, bits: 64, ops: ['shl_var', 'shr_var', 'rotl_var', 'rotr_var', 'rotl_const', 'rotr_const', 'lzcnt', 'tzcnt'], forceCD: true},
];

function generateIntGraph(idx, opts = {}) {
  const name = `r${pad2(idx)}`;
  let bitShiftSpec = null;
  if (opts.forceBitShift) {
    bitShiftSpec = typeof opts.forceBitShift === 'object'
      ? opts.forceBitShift
      : BIT_SHIFT_CYCLE_BUNDLES[bitShiftCycle++ % BIT_SHIFT_CYCLE_BUNDLES.length];
  }
  const t = (opts.forceLookup64VBMI || opts.forceMinmaxBetween)
    ? INT_TYPES[0]
    : (opts.forceInt64
      ? rng.pick(INT_TYPES.filter((x) => x.bits === 64))
      : (bitShiftSpec
        ? rng.pick(INT_TYPES.filter((x) =>
          (bitShiftSpec.bits !== undefined ? x.bits === bitShiftSpec.bits : x.bits >= 16) &&
          (bitShiftSpec.signed !== undefined ? x.signed === bitShiftSpec.signed : true)))
        : rng.pick(INT_TYPES)));
  const numSources = opts.forceLookup64VBMI ? rng.int(1, 2) : (opts.forceBitShift ? Math.max(2, rng.int(2, 3)) : rng.int(1, 3));
  const maskedTail = rng.pick([false, 1, 2]);
  const foldLinear = rng.bool(0.5);
  const rangeLowering = opts.forceMinmaxBetween
    ? ':minmax'
    : (t.name === 'UInt8' ? rng.pick([':saturating', ':minmax']) : ':saturating');
  const numOps = rng.int(5, 11);

  const terminalPool = t.bits === 64
    ? [
      'store', 'store', 'store',
      'count_match', 'any_match', 'all_match', 'first_match',
      'sum_wrap', 'min_reduce', 'max_reduce',
    ]
    : [
      'store', 'store', 'store',
      'count_match', 'any_match', 'all_match', 'first_match',
      'sum_wrap', 'sum_widen', 'dot_widen', 'min_reduce', 'max_reduce',
    ];
  const terminal = (opts.forceLookup64VBMI || opts.forceBitShift)
    ? 'store'
    : rng.pick(terminalPool);
  const hasStore = terminal === 'store';

  const sourceNames = ['input'];
  if (numSources >= 2) sourceNames.push('src_b');
  if (numSources >= 3) sourceNames.push('src_c');

  const lines = [];
  const vecPool = [];
  const maskPool = [];
  let tmpId = 0;
  const fresh = () => `v${tmpId++}`;
  const pushVec = (v) => {
    vecPool.push(v);
    if (vecPool.length > 3) vecPool.shift();
  };
  const pushMask = (m) => {
    maskPool.push(m);
    if (maskPool.length > 2) maskPool.shift();
  };

  for (const s of sourceNames) {
    const v = fresh();
    lines.push(`${v} = load(:${s})`);
    pushVec(v);
  }

  let usesBetween = false;
  let usesLookup16 = false;
  let usesLookup64 = false;
  let usesPopcount = false;
  let usesScalar = false;
  let usesVarShiftRot = false;

  const legalVecOps = [
    'add_wrap', 'sub_wrap', 'min_value', 'max_value', 'clamp_value',
    'bit_and', 'bit_or', 'bit_xor', 'bit_not', 'bit_and_not', 'neg_wrap', 'popcount',
    'lzcnt', 'tzcnt',
  ];
  if (t.signed) legalVecOps.push('abs_wrap');
  if (t.bits <= 16) legalVecOps.push('add_sat', 'sub_sat');
  if (!t.signed && t.bits <= 16) legalVecOps.push('avg_round');
  if (t.bits >= 16) {
    legalVecOps.push('mul_wrap', 'byte_swap', 'shl_var', 'rotl_const', 'rotr_const', 'rotl_var', 'rotr_var');
  }
  if (!t.signed && t.bits >= 16) legalVecOps.push('shl_const', 'shr_const', 'shr_var');
  if (t.signed && t.bits >= 16) legalVecOps.push('sar_const', 'sar_var');
  if (t.name === 'UInt8') legalVecOps.push('lookup16', 'lookup64');

  const legalCmpOps = ['cmp_eq', 'cmp_ne', 'between'];
  if (t.signed) {
    legalCmpOps.push('cmp_lt_signed', 'cmp_le_signed', 'cmp_gt_signed', 'cmp_ge_signed');
  } else {
    legalCmpOps.push('cmp_lt_unsigned', 'cmp_le_unsigned', 'cmp_gt_unsigned', 'cmp_ge_unsigned');
  }

  if (opts.forceLookup64VBMI) {
    usesLookup64 = true;
  }
  if (opts.forceMinmaxBetween) {
    usesBetween = true;
  }

  for (let step = 0; step < numOps; step++) {
    const kindRoll = rng.next();
    if (kindRoll < 0.25) {
      // Comparison op -> mask
      const cop = rng.pick(legalCmpOps);
      const a = rng.pick(vecPool);
      const b = rng.pick(vecPool);
      const m = fresh();
      if (cop === 'between' && !usesLookup64 && !usesScalar) {
        usesBetween = true;
        lines.push(`${m} = between(${a}, :lo, :hi)`);
      } else if (cop === 'between') {
        lines.push(`${m} = cmp_eq(${a}, ${b})`);
      } else {
        lines.push(`${m} = ${cop}(${a}, ${b})`);
      }
      pushMask(m);
    } else if (kindRoll < 0.37 && maskPool.length > 0) {
      // Mask combine op
      const mop = rng.pick(['mask_and', 'mask_or', 'mask_xor', 'mask_not', 'mask_and_not']);
      const m1 = rng.pick(maskPool);
      const m2 = rng.pick(maskPool);
      const m = fresh();
      if (mop === 'mask_not') {
        lines.push(`${m} = mask_not(${m1})`);
      } else {
        lines.push(`${m} = ${mop}(${m1}, ${m2})`);
      }
      pushMask(m);
    } else if (kindRoll < 0.48 && maskPool.length > 0) {
      // Choose op
      const m = rng.pick(maskPool);
      const a = rng.pick(vecPool);
      const b = rng.pick(vecPool);
      const r = fresh();
      lines.push(`${r} = choose(${m}, ${a}, ${b})`);
      pushVec(r);
    } else {
      // Vector op
      let op = rng.pick(legalVecOps);
      if (op === 'lookup64' && (usesLookup64 || usesLookup16 || usesPopcount || usesBetween || usesScalar || numSources > 2 || terminal !== 'store')) op = 'add_wrap';
      if ((op === 'lookup16' || op === 'popcount') && usesLookup64) op = 'add_wrap';
      const a = rng.pick(vecPool);
      const b = rng.pick(vecPool);
      const c = rng.pick(vecPool);
      if (op === 'clamp_value') {
        const loV = fresh();
        const hiV = fresh();
        const r = fresh();
        lines.push(`${loV} = min_value(${b}, ${c})`);
        lines.push(`${hiV} = max_value(${b}, ${c})`);
        lines.push(`${r} = clamp_value(${a}, ${loV}, ${hiV})`);
        pushVec(r);
      } else if (op === 'bit_not' || op === 'neg_wrap' || op === 'abs_wrap' || op === 'popcount' || op === 'byte_swap' || op === 'lzcnt' || op === 'tzcnt') {
        const r = fresh();
        if (op === 'popcount') usesPopcount = true;
        lines.push(`${r} = ${op}(${a})`);
        pushVec(r);
      } else if (op === 'shl_const' || op === 'shr_const' || op === 'sar_const') {
        const k = t.bits === 64
          ? rng.pick([1, 7, 15, 16, 31, 32, 63])
          : (t.bits === 32 ? rng.pick([1, 7, 15, 16, 31]) : rng.int(1, 7));
        const r = fresh();
        lines.push(`${r} = ${op}(${a}, ${k})`);
        pushVec(r);
      } else if (op === 'rotl_const' || op === 'rotr_const') {
        const k = rng.pick([0, 1, 7, 15, 16, 31, 32, 63, 64]);
        const r = fresh();
        lines.push(`${r} = ${op}(${a}, ${k})`);
        pushVec(r);
      } else if (op === 'shl_var' || op === 'shr_var' || op === 'sar_var' || op === 'rotl_var' || op === 'rotr_var') {
        usesVarShiftRot = true;
        const r = fresh();
        lines.push(`${r} = ${op}(${a}, ${b})`);
        pushVec(r);
      } else if (op === 'lookup16') {
        usesLookup16 = true;
        const r = fresh();
        lines.push(`${r} = lookup16(${a}, ${makeTable(16)})`);
        pushVec(r);
      } else if (op === 'lookup64') {
        usesLookup64 = true;
        const r = fresh();
        lines.push(`${r} = lookup64(${a}, ${makeTable(64)})`);
        pushVec(r);
      } else {
        const r = fresh();
        // Occasionally use a runtime scalar parameter if between is not already using 2 scalars
        const useS0 = !usesBetween && !usesLookup64 && rng.bool(0.15) && (op === 'add_wrap' || op === 'sub_wrap' || op === 'bit_xor');
        if (useS0) {
          usesScalar = true;
          lines.push(`${r} = ${op}(${a}, :s0)`);
        } else {
          lines.push(`${r} = ${op}(${a}, ${b})`);
        }
        pushVec(r);
      }
    }
  }

  // Ensure mask exists for mask-reduction terminals
  const needsMask = terminal === 'count_match' || terminal === 'any_match' || terminal === 'all_match' || terminal === 'first_match';

  // Emit forced lookup64 / between at the end of the op loop so they feed the terminal directly (no DCE)
  if (opts.forceLookup64VBMI) {
    usesLookup64 = true;
    const a = vecPool[vecPool.length - 1];
    const r = fresh();
    lines.push(`${r} = lookup64(${a}, ${makeTable(64)})`);
    pushVec(r);
  }
  if (opts.forceMinmaxBetween) {
    usesBetween = true;
    const a = rng.pick(vecPool);
    const m = fresh();
    lines.push(`${m} = between(${a}, :lo, :hi)`);
    pushMask(m);
    if (!needsMask) {
      const b = vecPool[vecPool.length - 1];
      let c = vecPool.find((v) => v !== b);
      if (!c) {
        c = fresh();
        lines.push(`${c} = bit_not(${b})`);
      }
      const r = fresh();
      lines.push(`${r} = choose(${m}, ${b}, ${c})`);
      pushVec(r);
    }
  }
  // Emit the forced shift, rotate, lzcnt and tzcnt ops (BIT_SHIFT_OPS) after the numOps loop so
  // every forced op feeds the terminal directly (0% DCE).
  if (bitShiftSpec) {
    const a = vecPool[vecPool.length - 1];
    const b = vecPool.length >= 2 ? vecPool[vecPool.length - 2] : a;
    const emitted = [];
    for (const op of bitShiftSpec.ops) {
      if (op === 'shr_var' && t.signed) continue;
      if (op === 'sar_var' && !t.signed) continue;
      const r = fresh();
      if (op === 'lzcnt' || op === 'tzcnt') {
        lines.push(`${r} = ${op}(${op === 'lzcnt' ? a : b})`);
      } else if (op === 'rotl_const' || op === 'rotr_const') {
        const k = op === 'rotl_const' ? 5 : 7;
        lines.push(`${r} = ${op}(${op === 'rotl_const' ? a : b}, ${k})`);
      } else {
        usesVarShiftRot = true;
        lines.push(`${r} = ${op}(${a}, ${b})`);
      }
      emitted.push(r);
    }
    if (emitted.length > 0) {
      let acc = emitted[0];
      for (let ei = 1; ei < emitted.length; ei++) {
        const comb = fresh();
        const combineOp = (ei % 2 === 1) ? 'add_wrap' : 'bit_xor';
        lines.push(`${comb} = ${combineOp}(${acc}, ${emitted[ei]})`);
        acc = comb;
      }
      pushVec(acc);
    }
  }

  if (needsMask && maskPool.length === 0) {
    const m = fresh();
    const a = rng.pick(vecPool);
    const b = rng.pick(vecPool);
    lines.push(`${m} = cmp_ne(${a}, ${b})`);
    pushMask(m);
  }

  if (terminal === 'store') {
    lines.push(`store(:dst, ${vecPool[vecPool.length - 1]})`);
  } else if (needsMask) {
    lines.push(`${terminal}(${maskPool[maskPool.length - 1]})`);
  } else if (terminal === 'dot_widen') {
    const v1 = vecPool[vecPool.length - 1];
    const v2 = vecPool.length >= 2 ? vecPool[vecPool.length - 2] : v1;
    lines.push(`dot_widen(${v1}, ${v2})`);
  } else {
    lines.push(`${terminal}(${vecPool[vecPool.length - 1]})`);
  }

  // Build params list
  const params = [];
  if (hasStore) params.push({name: 'dst', type: t.slice, kind: 'dst'});
  for (const s of sourceNames) params.push({name: s, type: t.slice, kind: 'src'});
  if (usesBetween) {
    params.push({name: 'lo', type: t.name, kind: 'lo'});
    params.push({name: 'hi', type: t.name, kind: 'hi'});
  }
  if (usesScalar) {
    params.push({name: 's0', type: t.name, kind: 's0'});
  }

  // Optional AVX-512 sub-feature flags (only when live and legal for the generated graph)
  const livePopcount = hasLiveOp(lines, (_l, rhs) => rhs.startsWith('popcount('));
  const liveLookup64 = hasLiveOp(lines, (_l, rhs) => rhs.startsWith('lookup64('));
  const liveLZCNT = hasLiveOp(lines, (_l, rhs) => rhs.startsWith('lzcnt('));
  const liveRot16 = t.bits === 16 && hasLiveOp(lines, (_l, rhs) => {
    if (rhs.startsWith('rotl_var(') || rhs.startsWith('rotr_var(')) return true;
    const m = /^(?:rotl|rotr)_const\([^,]+,\s*(\d+)\)/.exec(rhs);
    return Boolean(m && (Number(m[1]) & 15) !== 0);
  });
  const avx512VNNI = terminal === 'dot_widen' && (t.name === 'UInt8' || t.name === 'Int8') && rng.bool(0.5);
  const avx512VBMI = liveLookup64 && (opts.forceLookup64VBMI ? true : rng.bool(0.5));
  const avx512VPOPCNT = livePopcount && rng.bool(0.5);
  const avx512CD = t.bits >= 32 && liveLZCNT && (bitShiftSpec?.forceCD ? true : rng.bool(0.5));
  const avx512VBMI2 = liveRot16 && (bitShiftSpec?.forceVBMI2 ? true : rng.bool(0.5));

  // Runtime scalar values (lo <= hi; BigInt for 64-bit)
  let loVal = 0;
  let hiVal = 0;
  if (t.signed) {
    if (t.bits === 8) { loVal = -40; hiVal = 60; }
    else if (t.bits === 16) { loVal = -4000; hiVal = 6000; }
    else if (t.bits === 32) { loVal = -500000; hiVal = 500000; }
    else { loVal = -500000000000n; hiVal = 500000000000n; }
  } else {
    if (t.bits === 8) { loVal = 40; hiVal = 180; }
    else if (t.bits === 16) { loVal = 1000; hiVal = 40000; }
    else if (t.bits === 32) { loVal = 1000; hiVal = 2000000000; }
    else { loVal = 1000n; hiVal = 9000000000000000000n; }
  }
  const s0Val = t.bits === 64
    ? rng.pick([0n, 1n, 63n, 64n, 1n << 31n, 1n << 32n, BigInt(rng.int(1, 97))])
    : rng.int(1, 97);

  return {
    family: 'int',
    name,
    typeInfo: t,
    params,
    lines,
    terminal,
    hasStore,
    maskedTail,
    foldLinear,
    rangeLowering,
    fuseFMA: false,
    hasFMA: false,
    directSSE41: !usesVarShiftRot,
    avx512VNNI,
    avx512VBMI,
    avx512VPOPCNT,
    avx512CD,
    avx512VBMI2,
    usesBetween,
    usesLookup64,
    usesVarShiftRot,
    loLit: t.scalarLit(loVal),
    hiLit: t.scalarLit(hiVal),
    s0Lit: t.scalarLit(s0Val),
  };
}

function generateFloatGraph(idx, opts = {}) {
  const name = `r${pad2(idx)}`;
  const t = rng.pick(FLOAT_TYPES);
  const numSources = rng.int(1, 3);
  const maskedTail = rng.pick([false, 1, 2]);
  const fuseFMA = opts.forceFuseFMAMulAddSub ? true : rng.bool(0.45);
  const numOps = rng.int(5, 10);

  const terminal = rng.pick([
    'store', 'store', 'store',
    'sum_float', 'dot_float',
    'count_match', 'any_match', 'all_match', 'first_match',
  ]);
  const hasStore = terminal === 'store';

  const sourceNames = ['input'];
  if (numSources >= 2) sourceNames.push('src_b');
  if (numSources >= 3) sourceNames.push('src_c');

  const lines = [];
  const vecPool = [];
  const maskPool = [];
  let tmpId = 0;
  const fresh = () => `v${tmpId++}`;
  const pushVec = (v) => {
    vecPool.push(v);
    if (vecPool.length > 4) vecPool.shift();
  };
  const pushMask = (m) => {
    maskPool.push(m);
    if (maskPool.length > 2) maskPool.shift();
  };

  for (const s of sourceNames) {
    const v = fresh();
    lines.push(`${v} = load(:${s})`);
    pushVec(v);
  }

  let hasFMA = false;
  let usesScalar = false;
  const mulVars = new Set();
  let hasMulFeedAddSub = false;

  const legalFloatOps = [
    'add_float', 'sub_float', 'mul_float', 'div_float',
    'abs_float', 'neg_float', 'sqrt_float', 'rsqrt_float',
    'min_float', 'max_float',
    'floor_float', 'ceil_float', 'round_float', 'trunc_float',
    'mul_add_float', 'mul_sub_float', 'neg_mul_add_float',
  ];
  const legalCmpOps = [
    'cmp_eq_float', 'cmp_ne_float', 'cmp_lt_float', 'cmp_le_float', 'cmp_gt_float', 'cmp_ge_float',
  ];

  for (let step = 0; step < numOps; step++) {
    const kindRoll = rng.next();
    if (kindRoll < 0.25) {
      const cop = rng.pick(legalCmpOps);
      const a = rng.pick(vecPool);
      const b = rng.pick(vecPool);
      const m = fresh();
      lines.push(`${m} = ${cop}(${a}, ${b})`);
      pushMask(m);
    } else if (kindRoll < 0.36 && maskPool.length > 0) {
      const mop = rng.pick(['mask_and', 'mask_or', 'mask_xor', 'mask_not']);
      const m1 = rng.pick(maskPool);
      const m2 = rng.pick(maskPool);
      const m = fresh();
      if (mop === 'mask_not') {
        lines.push(`${m} = mask_not(${m1})`);
      } else {
        lines.push(`${m} = ${mop}(${m1}, ${m2})`);
      }
      pushMask(m);
    } else if (kindRoll < 0.46 && maskPool.length > 0) {
      const m = rng.pick(maskPool);
      const a = rng.pick(vecPool);
      const b = rng.pick(vecPool);
      const r = fresh();
      lines.push(`${r} = choose(${m}, ${a}, ${b})`);
      pushVec(r);
    } else {
      const op = rng.pick(legalFloatOps);
      const a = rng.pick(vecPool);
      const b = rng.pick(vecPool);
      const c = rng.pick(vecPool);
      if (fuseFMA && (op === 'add_float' || op === 'sub_float' || op === 'mul_float') && rng.bool(0.5)) {
        const r = fresh();
        lines.push(formatNestedFMA(r, a, b, c));
        pushVec(r);
        hasMulFeedAddSub = true;
      } else if (op === 'div_float') {
        const ab = fresh();
        const dv = fresh();
        const r = fresh();
        lines.push(`${ab} = abs_float(${b})`);
        lines.push(`${dv} = add_float(${ab}, ${t.oneLit})`);
        lines.push(`${r} = div_float(${a}, ${dv})`);
        pushVec(r);
      } else if (op === 'sqrt_float') {
        const ab = fresh();
        const r = fresh();
        lines.push(`${ab} = abs_float(${a})`);
        lines.push(`${r} = sqrt_float(${ab})`);
        pushVec(r);
      } else if (op === 'rsqrt_float') {
        const ab = fresh();
        const pos = fresh();
        const r = fresh();
        lines.push(`${ab} = abs_float(${a})`);
        lines.push(`${pos} = add_float(${ab}, ${t.epsLit})`);
        lines.push(`${r} = rsqrt_float(${pos})`);
        pushVec(r);
      } else if (op === 'abs_float' || op === 'neg_float' || op === 'floor_float' || op === 'ceil_float' || op === 'round_float' || op === 'trunc_float') {
        const r = fresh();
        lines.push(`${r} = ${op}(${a})`);
        pushVec(r);
      } else if (op === 'mul_add_float' || op === 'mul_sub_float' || op === 'neg_mul_add_float') {
        hasFMA = true;
        const r = fresh();
        lines.push(`${r} = ${op}(${a}, ${b}, ${c})`);
        pushVec(r);
      } else {
        const r = fresh();
        if (rng.bool(0.15) && (op === 'add_float' || op === 'mul_float')) {
          usesScalar = true;
          lines.push(`${r} = ${op}(${a}, :s0)`);
          if (op === 'mul_float') mulVars.add(r);
          if (op === 'add_float' && mulVars.has(a)) hasMulFeedAddSub = true;
        } else {
          lines.push(`${r} = ${op}(${a}, ${b})`);
          if (op === 'mul_float') mulVars.add(r);
          if ((op === 'add_float' || op === 'sub_float') && (mulVars.has(a) || mulVars.has(b))) {
            hasMulFeedAddSub = true;
          }
        }
        pushVec(r);
      }
    }
  }

  const needsMask = terminal === 'count_match' || terminal === 'any_match' || terminal === 'all_match' || terminal === 'first_match';
  if (opts.forceFuseFMAMulAddSub) {
    const a = rng.pick(vecPool);
    const b = rng.pick(vecPool);
    const c = rng.pick(vecPool);
    const r = fresh();
    lines.push(formatNestedFMA(r, a, b, c));
    pushVec(r);
    hasMulFeedAddSub = true;
    if (needsMask) {
      const m = fresh();
      lines.push(`${m} = cmp_lt_float(${r}, ${c})`);
      pushMask(m);
    }
  }
  if (needsMask && maskPool.length === 0) {
    const m = fresh();
    const a = rng.pick(vecPool);
    const b = rng.pick(vecPool);
    lines.push(`${m} = cmp_lt_float(${a}, ${b})`);
    pushMask(m);
  }

  if (terminal === 'store') {
    lines.push(`store(:dst, ${vecPool[vecPool.length - 1]})`);
  } else if (needsMask) {
    lines.push(`${terminal}(${maskPool[maskPool.length - 1]})`);
  } else if (terminal === 'dot_float') {
    const v1 = vecPool[vecPool.length - 1];
    const v2 = vecPool.length >= 2 ? vecPool[vecPool.length - 2] : v1;
    lines.push(`dot_float(${v1}, ${v2})`);
  } else {
    lines.push(`${terminal}(${vecPool[vecPool.length - 1]})`);
  }

  const params = [];
  if (hasStore) params.push({name: 'dst', type: t.slice, kind: 'dst'});
  for (const s of sourceNames) params.push({name: s, type: t.slice, kind: 'src'});
  if (usesScalar) params.push({name: 's0', type: t.name, kind: 's0'});

  hasMulFeedAddSub = hasLiveOp(lines, (_line, rhs) => NESTED_FMA_RE.test(rhs));

  // An explicit backend is a ceiling and SSE4.1 has no FMA: skip direct :sse41 whenever
  // fuse_fma: true or explicit FMA ops are present.
  const directSSE41 = !(fuseFMA || hasFMA);

  return {
    family: 'float',
    name,
    typeInfo: t,
    params,
    lines,
    terminal,
    hasStore,
    maskedTail,
    foldLinear: true,
    rangeLowering: ':saturating',
    fuseFMA,
    hasFMA,
    hasMulFeedAddSub,
    directSSE41,
    avx512VNNI: false,
    avx512VBMI: false,
    avx512VPOPCNT: false,
    avx512CD: false,
    avx512VBMI2: false,
    s0Lit: t.lit('1.375'),
  };
}

const graphs = [];
for (let i = 0; i < count; i++) {
  if (rng.bool(0.65)) {
    graphs.push(generateIntGraph(i));
  } else {
    graphs.push(generateFloatGraph(i));
  }
}

// Deterministic live coverage quota when count >= 16
if (count >= 16) {
  const isLookup64VBMI = (g) =>
    g.family === 'int' && g.usesLookup64 && g.avx512VBMI &&
    hasLiveOp(g.lines, (_line, rhs) => rhs.startsWith('lookup64('));
  const isMinmaxBetween = (g) =>
    g.family === 'int' && g.rangeLowering === ':minmax' && g.usesBetween &&
    hasLiveOp(g.lines, (_line, rhs) => rhs.startsWith('between('));
  const isFuseFMAMul = (g) =>
    g.family === 'float' && g.fuseFMA &&
    hasLiveOp(g.lines, (_line, rhs) => NESTED_FMA_RE.test(rhs));

  const protectedIdx = new Set();
  const findProtected = (pred) => {
    const idx = graphs.findIndex(pred);
    if (idx >= 0) protectedIdx.add(idx);
    return idx >= 0;
  };

  const BIT_SHIFT_OPS = ['shl_var', 'shr_var', 'sar_var', 'rotl_var', 'rotr_var', 'rotl_const', 'rotr_const', 'lzcnt', 'tzcnt'];
  const BIT_SHIFT_OP_RE = /^(?:shl_var|shr_var|sar_var|rotl_var|rotr_var|rotl_const|rotr_const|lzcnt|tzcnt)\(/;
  const isInt64Graph = (g) => g.family === 'int' && g.typeInfo.bits === 64;
  const isBitShiftGraph = (g) =>
    g.family === 'int' &&
    hasLiveOp(g.lines, (_line, rhs) => BIT_SHIFT_OP_RE.test(rhs));
  const hasLiveNamedOp = (g, op) =>
    g.family === 'int' && hasLiveOp(g.lines, (_line, rhs) => rhs.startsWith(`${op}(`));
  const isAVX512CDGraph = (g) => g.family === 'int' && g.avx512CD;
  const isAVX512VBMI2Graph = (g) => g.family === 'int' && g.avx512VBMI2;

  let hasLookup64VBMI = findProtected(isLookup64VBMI);
  let hasMinmaxBetween = findProtected(isMinmaxBetween);
  let hasFuseFMAMul = findProtected(isFuseFMAMul);
  let hasInt64 = findProtected(isInt64Graph);
  let hasBitShift = findProtected(isBitShiftGraph);
  let hasAVX512CD = findProtected(isAVX512CDGraph);
  let hasAVX512VBMI2 = findProtected(isAVX512VBMI2Graph);
  // Pin one witness per shift/rotate/lzcnt/tzcnt op (BIT_SHIFT_OPS) so allocSlot() never evicts a
  // sole witness.
  BIT_SHIFT_OPS.forEach((op) => findProtected((g) => hasLiveNamedOp(g, op)));

  const allocSlot = () => {
    for (let idx = count - 1; idx >= 0; idx--) {
      if (!protectedIdx.has(idx)) {
        protectedIdx.add(idx);
        return idx;
      }
    }
    return count - 1;
  };

  if (!hasLookup64VBMI) {
    const slot = allocSlot();
    graphs[slot] = generateIntGraph(slot, {forceLookup64VBMI: true});
  }
  if (!hasMinmaxBetween) {
    const slot = allocSlot();
    graphs[slot] = generateIntGraph(slot, {forceMinmaxBetween: true});
  }
  if (!hasFuseFMAMul) {
    const slot = allocSlot();
    graphs[slot] = generateFloatGraph(slot, {forceFuseFMAMulAddSub: true});
  }
  if (!hasInt64) {
    const slot = allocSlot();
    graphs[slot] = generateIntGraph(slot, {forceInt64: true});
  }
  if (!hasBitShift) {
    const slot = allocSlot();
    graphs[slot] = generateIntGraph(slot, {forceBitShift: true});
  }

  // Ensure all 9 BIT_SHIFT_OPS + cd: true + vbmi2: true are live across the graph set.
  const missingBitShiftOps = () => BIT_SHIFT_OPS.filter((op) => !graphs.some((g) => hasLiveNamedOp(g, op)));
  const needUnsignedOrVBMI2 = !graphs.some(isAVX512VBMI2Graph) ||
    missingBitShiftOps().some((op) => op !== 'sar_var');
  if (needUnsignedOrVBMI2) {
    const ops = Array.from(new Set([
      ...missingBitShiftOps().filter((op) => op !== 'sar_var'),
      'shl_var', 'shr_var', 'rotl_var', 'rotr_var', 'rotl_const', 'rotr_const', 'lzcnt', 'tzcnt',
    ]));
    const slot = allocSlot();
    graphs[slot] = generateIntGraph(slot, {
      forceBitShift: {signed: false, bits: 16, ops, forceVBMI2: true},
    });
  }
  const needSignedOrCD = !graphs.some(isAVX512CDGraph) ||
    missingBitShiftOps().includes('sar_var');
  if (needSignedOrCD) {
    const ops = Array.from(new Set([
      ...missingBitShiftOps().filter((op) => op !== 'shr_var'),
      'sar_var', 'lzcnt', 'tzcnt',
    ]));
    const slot = allocSlot();
    graphs[slot] = generateIntGraph(slot, {
      forceBitShift: {signed: true, bits: 32, ops, forceCD: true},
    });
  }
}

function formatParams(params) {
  return `{${params.map((p) => `${p.name}: ${p.type}`).join(', ')}}`;
}

function emitKernelDefs(g) {
  const pStr = formatParams(g.params);
  const body = g.lines.map((l) => `      ${l}`).join('\n');
  const out = [];

  if (g.family === 'int') {
    out.push(`    SIMD::Kernel::Compiler.compile_family :${g.name}, params: ${pStr}, element_type: ${g.typeInfo.name}, range_lowering: ${g.rangeLowering}, fold_linear: ${g.foldLinear}, masked_tail: ${g.maskedTail} do`);
    out.push(body);
    out.push(`    end`);

    if (g.directSSE41) {
      out.push(`    SIMD::Kernel::Compiler.compile :${g.name}_sse41, :sse41, params: ${pStr}, element_type: ${g.typeInfo.name}, range_lowering: ${g.rangeLowering}, fold_linear: ${g.foldLinear} do`);
      out.push(body);
      out.push(`    end`);
    }

    const extra512 = [];
    if (g.avx512VNNI) extra512.push('vnni: true');
    if (g.avx512VBMI) extra512.push('vbmi: true');
    if (g.avx512VPOPCNT) extra512.push('vpopcnt: true');
    if (g.avx512CD) extra512.push('cd: true');
    if (g.avx512VBMI2) extra512.push('vbmi2: true');
    const extraStr = extra512.length ? `, ${extra512.join(', ')}` : '';
    out.push(`    SIMD::Kernel::Compiler.compile :${g.name}_avx512, :avx512, params: ${pStr}, element_type: ${g.typeInfo.name}, range_lowering: ${g.rangeLowering}, fold_linear: ${g.foldLinear}, masked_tail: ${g.maskedTail}${extraStr} do`);
    out.push(body);
    out.push(`    end`);
  } else {
    out.push(`    SIMD::Kernel::Compiler.compile_family :${g.name}, params: ${pStr}, element_type: ${g.typeInfo.name}, masked_tail: ${g.maskedTail}, fuse_fma: ${g.fuseFMA} do`);
    out.push(body);
    out.push(`    end`);

    if (g.directSSE41) {
      out.push(`    SIMD::Kernel::Compiler.compile_float :${g.name}_sse41, :sse41, params: ${pStr}, element_type: ${g.typeInfo.name}, fuse_fma: ${g.fuseFMA} do`);
      out.push(body);
      out.push(`    end`);
    }

    out.push(`    SIMD::Kernel::Compiler.compile_float :${g.name}_avx512, :avx512, params: ${pStr}, element_type: ${g.typeInfo.name}, masked_tail: ${g.maskedTail}, fuse_fma: ${g.fuseFMA} do`);
    out.push(body);
    out.push(`    end`);
  }

  return out.join('\n');
}

function srcVarName(tName, srcName, finite = false) {
  const prefixMap = {
    UInt8: 'u8', Int8: 'i8', UInt16: 'u16', Int16: 'i16',
    UInt32: 'u32', Int32: 'i32', UInt64: 'u64', Int64: 'i64', Float32: 'f32', Float64: 'f64',
  };
  const suffixMap = {input: 'a', src_b: 'b', src_c: 'c'};
  if (finite && (tName === 'Float32' || tName === 'Float64')) {
    return `${prefixMap[tName]}_fin_${suffixMap[srcName]}`;
  }
  return `${prefixMap[tName]}${suffixMap[srcName]}`;
}

function emitGraphCheck(g) {
  const argsFor = (dstExpr, finite = false) => {
    const res = [];
    for (const p of g.params) {
      if (p.kind === 'dst') res.push(dstExpr);
      else if (p.kind === 'src') res.push(srcVarName(g.typeInfo.name, p.name, finite));
      else if (p.kind === 'lo') res.push(g.loLit);
      else if (p.kind === 'hi') res.push(g.hiLit);
      else if (p.kind === 's0') res.push(g.s0Lit);
    }
    return res.join(', ');
  };

  // Runtime gate on exactly the AVX-512 sub-features the graph uses, so direct :avx512
  // never runs an instruction the CPU lacks
  const avx512Conds = ['@has_avx512'];
  if (g.avx512VNNI) avx512Conds.push('@has_avx512_vnni');
  if (g.avx512VBMI) avx512Conds.push('@has_avx512_vbmi');
  if (g.avx512VPOPCNT) avx512Conds.push('@has_avx512_popcnt');
  if (g.avx512CD) avx512Conds.push('@has_avx512_cd');
  if (g.avx512VBMI2) avx512Conds.push('@has_avx512_vbmi2');
  if (g.family === 'float' && (g.fuseFMA || g.hasFMA)) avx512Conds.push('@has_fma');
  const avx512Gate = avx512Conds.join(' && ');

  const out = [];
  out.push(`      # ${g.name} (${g.typeInfo.name}, ${g.terminal}, mt=${g.maskedTail}, fuse_fma=${g.fuseFMA})`);

  if (g.hasStore) {
    const isFloat = g.family === 'float';
    const refDecl = g.typeInfo.slice === 'Bytes' ? 'Bytes.new(n)' : `${g.typeInfo.slice}.new(n)`;
    const cmpExpr = isFloat ? 'same_slice?(d, ref)' : 'd == ref';
    const sentinelHelper = g.typeInfo.name === 'Float32'
      ? 'with_sentinel_f32(n)'
      : (g.typeInfo.name === 'Float64'
        ? 'with_sentinel_f64(n)'
        : `with_sentinel(${g.typeInfo.name}, n, ${g.typeInfo.sentinel})`);

    out.push(`      begin`);
    out.push(`        ref = ${refDecl}`);
    out.push(`        k.${g.name}(${argsFor('ref')}, backend: sc)`);
    out.push(`        @backends.each do |bk|`);
    out.push(`          ${sentinelHelper} do |d|`);
    out.push(`            k.${g.name}(${argsFor('d')}, backend: bk)`);
    out.push(`            assert_eq(${cmpExpr}, "${g.name} n=\#{n} bk=\#{bk}")`);
    out.push(`          end`);
    out.push(`        end`);
    if (g.directSSE41) {
      out.push(`        if @has_sse41`);
      out.push(`          ${sentinelHelper} do |d|`);
      out.push(`            k.${g.name}_sse41(${argsFor('d')})`);
      out.push(`            assert_eq(${cmpExpr}, "${g.name} n=\#{n} sse41")`);
      out.push(`          end`);
      out.push(`        end`);
    }
    out.push(`        if ${avx512Gate}`);
    out.push(`          ${sentinelHelper} do |d|`);
    out.push(`            k.${g.name}_avx512(${argsFor('d')})`);
    out.push(`            assert_eq(${cmpExpr}, "${g.name} n=\#{n} avx512")`);
    out.push(`          end`);
    out.push(`        end`);
    out.push(`      end`);
  } else {
    const isFloatScalar = g.terminal === 'sum_float' || g.terminal === 'dot_float';
    const cmpCall = (expr, refVar = 'ref') => isFloatScalar ? `same_bits?(${expr}, ${refVar})` : `(${expr}) == ${refVar}`;
    const callArgs = argsFor('', isFloatScalar);
    out.push(`      begin`);
    out.push(`        ref = k.${g.name}(${callArgs}, backend: sc)`);
    out.push(`        @backends.each do |bk|`);
    out.push(`          assert_eq(${cmpCall(`k.${g.name}(${callArgs}, backend: bk)`)}, "${g.name} n=\#{n} bk=\#{bk}")`);
    out.push(`        end`);
    if (g.directSSE41) {
      out.push(`        if @has_sse41`);
      out.push(`          assert_eq(${cmpCall(`k.${g.name}_sse41(${callArgs})`)}, "${g.name} n=\#{n} sse41")`);
      out.push(`        end`);
    }
    out.push(`        if ${avx512Gate}`);
    out.push(`          assert_eq(${cmpCall(`k.${g.name}_avx512(${callArgs})`)}, "${g.name} n=\#{n} avx512")`);
    out.push(`        end`);
    if (isFloatScalar) {
      const nanArgs = argsFor('', false);
      out.push(`        if n == 40 || n == 65`);
      out.push(`          ref_nan = k.${g.name}(${nanArgs}, backend: sc)`);
      out.push(`          @backends.each do |bk|`);
      out.push(`            assert_eq(${cmpCall(`k.${g.name}(${nanArgs}, backend: bk)`, 'ref_nan')}, "${g.name} nan-prop n=\#{n} bk=\#{bk}")`);
      out.push(`          end`);
      if (g.directSSE41) {
        out.push(`          if @has_sse41`);
        out.push(`            assert_eq(${cmpCall(`k.${g.name}_sse41(${nanArgs})`, 'ref_nan')}, "${g.name} nan-prop n=\#{n} sse41")`);
        out.push(`          end`);
      }
      out.push(`          if ${avx512Gate}`);
      out.push(`            assert_eq(${cmpCall(`k.${g.name}_avx512(${nanArgs})`, 'ref_nan')}, "${g.name} nan-prop n=\#{n} avx512")`);
      out.push(`          end`);
      out.push(`        end`);
    }
    out.push(`      end`);
  }

  return out.join('\n');
}

const crystalSource = `# Auto-generated by tools/fuzz-random-DAGs.mjs (seed=${seed}, count=${count})
require "SIMD/compiler"

module Fuzz::DAG
  module Kernels
${graphs.map(emitKernelDefs).join('\n\n')}
  end

  class Runner
    getter checks : Int64 = 0_i64
    getter mismatches : Int64 = 0_i64

    def initialize(@seed : UInt64)
      @rng = Random.new(@seed)
      @backends = [SIMD::Backend::Auto]
      @backends << SIMD::Backend::SSE2 if SIMD::CPU.supported?(SIMD::Backend::SSE2)
      @backends << SIMD::Backend::AVX2 if SIMD::CPU.supported?(SIMD::Backend::AVX2)
      @has_sse41 = SIMD::CPU.sse41?
      @has_avx512 = SIMD::CPU.avx512?
      @has_avx512_vnni = SIMD::CPU.avx512_vnni?
      @has_avx512_vbmi = SIMD::CPU.avx512_vbmi?
      @has_avx512_popcnt = SIMD::CPU.avx512_popcnt?
      @has_avx512_cd = SIMD::CPU.avx512_cd?
      @has_avx512_vbmi2 = SIMD::CPU.avx512_vbmi2?
      @has_fma = SIMD::CPU.fma?
    end

    def same_bits?(a : Float32, b : Float32) : Bool
      return true if a.nan? && b.nan?
      a.unsafe_as(UInt32) == b.unsafe_as(UInt32)
    end

    def same_bits?(a : Float64, b : Float64) : Bool
      return true if a.nan? && b.nan?
      a.unsafe_as(UInt64) == b.unsafe_as(UInt64)
    end

    def same_slice?(a : Slice(Float32), b : Slice(Float32)) : Bool
      return false unless a.size == b.size
      a.size.times { |i| return false unless same_bits?(a[i], b[i]) }
      true
    end

    def same_slice?(a : Slice(Float64), b : Slice(Float64)) : Bool
      return false unless a.size == b.size
      a.size.times { |i| return false unless same_bits?(a[i], b[i]) }
      true
    end

    def assert_eq(ok : Bool, label : String) : Nil
      @checks += 1
      unless ok
        @mismatches += 1
        STDERR.puts "MISMATCH: \#{label}"
        raise "Random DAG fuzz mismatch on \#{label}"
      end
    end

    def rand_u8(n : Int32, phase : Int32 = 0) : Bytes
      Bytes.new(n) { |i| (i + phase) % 19 == 0 ? 0_u8 : ((i + phase) % 23 == 0 ? 255_u8 : @rng.rand(256).to_u8) }
    end

    def rand_i8(n : Int32) : Slice(Int8)
      Slice(Int8).new(n) { |i| i % 17 == 0 ? -128_i8 : (i % 19 == 0 ? 127_i8 : (@rng.rand(256) - 128).to_i8!) }
    end

    SHIFT_EDGES_U = [0_u64, 1_u64, 15_u64, 16_u64, 31_u64, 32_u64, 63_u64, 64_u64, 200_u64, 256_u64]
    SHIFT_EDGES_I = [0_i64, 1_i64, 15_i64, 16_i64, 31_i64, 32_i64, 63_i64, 64_i64, 200_i64, 256_i64, -1_i64]
    U64_EDGES     = [0_u64, 1_u64, 15_u64, 16_u64, 31_u64, 32_u64, 63_u64, 64_u64, 200_u64, 256_u64, 2147483648_u64, 4294967296_u64, 9223372036854775808_u64, 18446744073709551615_u64]
    I64_EDGES     = [0_i64, 1_i64, -1_i64, 15_i64, 16_i64, 31_i64, 32_i64, 63_i64, 64_i64, 200_i64, 256_i64, 2147483648_i64, 4294967296_i64, -9223372036854775808_i64, 9223372036854775807_i64]

    def rand_u16(n : Int32) : Slice(UInt16)
      Slice(UInt16).new(n) { |i| i % 11 == 0 ? SHIFT_EDGES_U[(i // 11) % SHIFT_EDGES_U.size].to_u16! : (i % 19 == 0 ? UInt16::MAX : @rng.rand(65536).to_u16) }
    end

    def rand_i16(n : Int32) : Slice(Int16)
      Slice(Int16).new(n) { |i| i % 11 == 0 ? SHIFT_EDGES_I[(i // 11) % SHIFT_EDGES_I.size].to_i16! : (i % 17 == 0 ? Int16::MIN : (i % 19 == 0 ? Int16::MAX : (@rng.rand(65536) - 32768).to_i16!)) }
    end

    def rand_u32(n : Int32) : Slice(UInt32)
      Slice(UInt32).new(n) { |i| i % 11 == 0 ? SHIFT_EDGES_U[(i // 11) % SHIFT_EDGES_U.size].to_u32! : (i % 19 == 0 ? UInt32::MAX : @rng.next_u) }
    end

    def rand_i32(n : Int32) : Slice(Int32)
      Slice(Int32).new(n) { |i| i % 11 == 0 ? SHIFT_EDGES_I[(i // 11) % SHIFT_EDGES_I.size].to_i32! : (i % 17 == 0 ? Int32::MIN : (i % 19 == 0 ? Int32::MAX : @rng.next_u.to_i32!)) }
    end

    def rand_u64(n : Int32) : Slice(UInt64)
      Slice(UInt64).new(n) do |i|
        if i % 7 == 0
          U64_EDGES[(i // 7) % U64_EDGES.size]
        else
          (@rng.next_u.to_u64 << 32) | @rng.next_u.to_u64
        end
      end
    end

    def rand_i64(n : Int32) : Slice(Int64)
      Slice(Int64).new(n) do |i|
        if i % 7 == 0
          I64_EDGES[(i // 7) % I64_EDGES.size]
        else
          ((@rng.next_u.to_u64 << 32) | @rng.next_u.to_u64).unsafe_as(Int64)
        end
      end
    end

    def rand_f32(n : Int32) : Slice(Float32)
      Slice(Float32).new(n) do |i|
        if i % 29 == 0
          -0.0_f32
        elsif i % 31 == 0
          0.0_f32
        elsif i % 37 == 0
          Float32::NAN
        elsif i % 41 == 0
          Float32::INFINITY
        elsif i % 43 == 0
          -Float32::INFINITY
        elsif i % 47 == 0
          1.0e-40_f32
        else
          ((@rng.rand - 0.5) * 200.0).to_f32
        end
      end
    end

    def rand_f64(n : Int32) : Slice(Float64)
      Slice(Float64).new(n) do |i|
        if i % 29 == 0
          -0.0_f64
        elsif i % 31 == 0
          0.0_f64
        elsif i % 37 == 0
          Float64::NAN
        elsif i % 41 == 0
          Float64::INFINITY
        elsif i % 43 == 0
          -Float64::INFINITY
        elsif i % 47 == 0
          1.0e-315_f64
        else
          (@rng.rand - 0.5) * 200.0
        end
      end
    end

    def rand_f32_finite(n : Int32) : Slice(Float32)
      Slice(Float32).new(n) do |i|
        if i % 29 == 0
          -0.0_f32
        elsif i % 31 == 0
          0.0_f32
        elsif i % 47 == 0
          1.0e-40_f32
        else
          ((@rng.rand - 0.5) * 200.0).to_f32
        end
      end
    end

    def rand_f64_finite(n : Int32) : Slice(Float64)
      Slice(Float64).new(n) do |i|
        if i % 29 == 0
          -0.0_f64
        elsif i % 31 == 0
          0.0_f64
        elsif i % 47 == 0
          1.0e-315_f64
        else
          (@rng.rand - 0.5) * 200.0
        end
      end
    end

    def with_sentinel(type : T.class, n : Int32, sentinel : T, & : Slice(T) ->) : Nil forall T
      buf = Slice(T).new(n + 2, sentinel)
      yield buf[1, n]
      assert_eq(buf[0] == sentinel, "leading sentinel overwritten (T=\#{T}, n=\#{n})")
      assert_eq(buf[n + 1] == sentinel, "trailing sentinel overwritten (T=\#{T}, n=\#{n})")
    end

    def with_sentinel_f32(n : Int32, & : Slice(Float32) ->) : Nil
      sentinel = -12345.5_f32
      buf = Slice(Float32).new(n + 2, sentinel)
      yield buf[1, n]
      assert_eq(same_bits?(buf[0], sentinel), "leading f32 sentinel overwritten (n=\#{n})")
      assert_eq(same_bits?(buf[n + 1], sentinel), "trailing f32 sentinel overwritten (n=\#{n})")
    end

    def with_sentinel_f64(n : Int32, & : Slice(Float64) ->) : Nil
      sentinel = -12345.5_f64
      buf = Slice(Float64).new(n + 2, sentinel)
      yield buf[1, n]
      assert_eq(same_bits?(buf[0], sentinel), "leading f64 sentinel overwritten (n=\#{n})")
      assert_eq(same_bits?(buf[n + 1], sentinel), "trailing f64 sentinel overwritten (n=\#{n})")
    end

    def run_all : Nil
      k = Kernels
      sc = SIMD::Backend::Scalar

      (0..131).each do |n|
        u8a = rand_u8(n); u8b = rand_u8(n, 7); u8c = rand_u8(n, 13)
        i8a = rand_i8(n); i8b = rand_i8(n); i8c = rand_i8(n)
        u16a = rand_u16(n); u16b = rand_u16(n); u16c = rand_u16(n)
        i16a = rand_i16(n); i16b = rand_i16(n); i16c = rand_i16(n)
        u32a = rand_u32(n); u32b = rand_u32(n); u32c = rand_u32(n)
        i32a = rand_i32(n); i32b = rand_i32(n); i32c = rand_i32(n)
        u64a = rand_u64(n); u64b = rand_u64(n); u64c = rand_u64(n)
        i64a = rand_i64(n); i64b = rand_i64(n); i64c = rand_i64(n)
        f32a = rand_f32(n); f32b = rand_f32(n); f32c = rand_f32(n)
        f32_fin_a = rand_f32_finite(n); f32_fin_b = rand_f32_finite(n); f32_fin_c = rand_f32_finite(n)
        f64a = rand_f64(n); f64b = rand_f64(n); f64c = rand_f64(n)
        f64_fin_a = rand_f64_finite(n); f64_fin_b = rand_f64_finite(n); f64_fin_c = rand_f64_finite(n)

${graphs.map(emitGraphCheck).join('\n\n')}
      end
    end
  end
end

runner = Fuzz::DAG::Runner.new(${seed}_u64)
runner.run_all
puts "RANDOM DAG FUZZ PASS: ${count} graphs, seed=${seed}, \#{runner.checks} checks, \#{runner.mismatches} mismatches"
`;

fs.mkdirSync(outDir, {recursive: true});
const cacheDir = path.join(outDir, 'crystal-cache');
fs.mkdirSync(cacheDir, {recursive: true});
const srcFile = path.join(outDir, 'generated-DAGs.cr');
const binFile = path.join(outDir, process.platform === 'win32' ? 'generated-DAGs.exe' : 'generated-DAGs');
fs.writeFileSync(srcFile, crystalSource, 'utf8');

const crystalPathProbe = spawnSync('crystal', ['env', 'CRYSTAL_PATH'], {cwd: root, encoding: 'utf8'});
if (crystalPathProbe.status !== 0) {
  throw new Error(`crystal env CRYSTAL_PATH failed: ${crystalPathProbe.stderr}`);
}
const baseCrystalPath = crystalPathProbe.stdout.trim();
const fullCrystalPath = `${path.join(root, 'src')}${path.delimiter}${baseCrystalPath}`;

const buildEnv = {
  ...process.env,
  CRYSTAL_PATH: fullCrystalPath,
  CRYSTAL_CACHE_DIR: cacheDir,
};
if (highRegisters) {
  buildEnv.SIMD_TEST_HIGH_REGISTERS = '1';
}

const buildArgs = ['build'];
if (release) buildArgs.push('--release');
buildArgs.push(srcFile, '-o', binFile);

const buildRes = spawnSync('crystal', buildArgs, {cwd: root, env: buildEnv, encoding: 'utf8'});
if (buildRes.status !== 0) {
  if (buildRes.stdout) process.stdout.write(buildRes.stdout);
  if (buildRes.stderr) process.stderr.write(buildRes.stderr);
  throw new Error(`crystal build failed with exit code ${buildRes.status} (source: ${srcFile})`);
}

const runRes = spawnSync(binFile, [], {cwd: root, env: buildEnv, encoding: 'utf8'});
if (runRes.stdout) process.stdout.write(runRes.stdout);
if (runRes.stderr) process.stderr.write(runRes.stderr);
if (runRes.status !== 0) {
  throw new Error(`generated-DAGs binary exited with code ${runRes.status}`);
}

const expectedRe = new RegExp(`RANDOM DAG FUZZ PASS: ${count} graphs, seed=${seed}, \\d+ checks, 0 mismatches`);
if (!expectedRe.test(runRes.stdout || '')) {
  throw new Error(`Unexpected fuzzer output; expected match for ${expectedRe}`);
}
