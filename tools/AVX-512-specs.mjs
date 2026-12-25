// Select every spec/*_spec.cr containing "avx512" or "avx-512" in any case.
// The `avx512` check in tools/remote-check.mjs runs these specs on an AVX-512
// host. CI's `avx512` job (.github/workflows/CI.yml) runs them natively or
// under Intel SDE.
//
//   node tools/AVX-512-specs.mjs [--compiler] [--shard K/N] [--fp16]
//   node tools/AVX-512-specs.mjs --seconds JUNIT.xml
//
// With no option, print every match, one per line. --compiler keeps files
// containing the literal SIMD/compiler. This conservative filter includes
// references such as the crystal docs command in dispatch_spec.cr.
// CI uses it because SIMD_TEST_HIGH_REGISTERS changes only generated
// kernels. On 2026-12-08 all 22 files outside the filter had byte-identical
// release x86-64 IR with and without it.
// --shard K/N keeps shard K (1-based) of N among the files chosen so far.
// --fp16 then looks for calls to FP16.add, sub, mul, div or fma. On a runner
// lacking only AVX512-FP16, CI runs each shard natively and reruns its
// --fp16 files under SDE.
//
// --seconds reads the JUnit XML a spec binary wrote (--junit_output) and
// prints the seconds its examples took per file, largest first, as entries
// for DEBUG_SDE_SECONDS, then the slowest examples as comments. CI's
// `avx512` job prints this for each spec part that produces a report.
//
// Shards balance the seconds each file's examples took in a debug build
// under `sde64 -spr` on an AMD EPYC 7763, with the examples tagged
// `no-avx512-children` left out as CI's parts leave them out under SDE: the
// mean of two jobs of run 48193119362 (scratch/sde-probe2, 2026-12-09), each
// running all 52 files in one binary (--seconds); no file differed by more
// than 3 s between them. No remaining example reruns the part's binary, so a
// file's seconds no longer depend on the files it shares a part with. A file
// not listed counts as DEFAULT_SECONDS. Each file goes, largest first, to
// the shard with the least time so far (ties: the lower shard), so a shard's
// files are fixed by the spec tree alone.
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

export function avx512Specs() {
  return fs
    .readdirSync(path.join(root, 'spec'))
    .filter(f => f.endsWith('_spec.cr') && /avx-?512/i.test(fs.readFileSync(path.join(root, 'spec', f), 'utf8')))
    .sort()
    .map(f => 'spec/' + f);
}

const DEBUG_SDE_SECONDS = {
  'fallback-dispatch_spec.cr': 86,
  'compiler-small-operations_spec.cr': 60,
  'compiler-mixed-widths_spec.cr': 53,
  'dispatch_spec.cr': 51,
  'FP16-arithmetic_spec.cr': 45,
  'BF16-arithmetic_spec.cr': 44,
  'compiler-int8_spec.cr': 36,
  'compiler-masked-tail_spec.cr': 28,
  'compiler-store-lanes_spec.cr': 25,
  'compiler-FMA_spec.cr': 21,
  'compiler-VNNI_spec.cr': 18,
  'compiler-deinterleave_spec.cr': 18,
  'compiler-multiple-outputs_spec.cr': 16,
  'compiler-reciprocal-square-root_spec.cr': 16,
  'compiler-floating-point-tail_spec.cr': 13,
  'compiler-registers_spec.cr': 8,
  'compiler-AVX-512-integer_spec.cr': 7,
  'explicit-tier_spec.cr': 6,
  'bit-operations-shifts_spec.cr': 6,
  'compress-expand_spec.cr': 6,
  'half-precision_spec.cr': 5,
  'compiler-AVX-512_spec.cr': 4,
  'UTF-8_spec.cr': 4,
  'linear-algebra_spec.cr': 3,
  'compiler-dot-widen_spec.cr': 2,
  'compiler-int64_spec.cr': 2,
  'Base64_spec.cr': 2,
  'ARM64-CPU-features_spec.cr': 1,
  'compiler-matrix-coverage_spec.cr': 1,
  'compiler-parity_spec.cr': 1,
  'compiler-automatic-routing_spec.cr': 1,
  'compiler-regressions_spec.cr': 1,
  'compiler-ergonomics_spec.cr': 1,
  'compiler-scalars-literals_spec.cr': 1,
  'compiler-core-operations_spec.cr': 1,
  'compiler-expression-sugar_spec.cr': 1,
  'compiler-floating-point-match-clamp-FMA_spec.cr': 1,
  'tier-selection_spec.cr': 1,
  'CPU-features-bit-operations_spec.cr': 1,
  'CLMUL-GFNI_spec.cr': 1,
  'CPU-features-encoding_spec.cr': 1,
  'JSON_spec.cr': 1,
  'complex_spec.cr': 1,
  'CPU-features-numeric_spec.cr': 1,
  'distances_spec.cr': 1,
  'floating-point-distances_spec.cr': 1,
  'mathematics-float64_spec.cr': 1,
  'mathematics_spec.cr': 1,
  'ML-activations_spec.cr': 1,
  'normalization_spec.cr': 1,
  'quantization_spec.cr': 1,
  'validation-precedence_spec.cr': 1,
};
const DEFAULT_SECONDS = 2;

export function compilerSpecs(files) {
  return files.filter(f => fs.readFileSync(path.join(root, f), 'utf8').includes('SIMD/compiler'));
}

// The FP16 arithmetic kernels are the only ones that need AVX512-FP16
// (src/SIMD/half-precision.cr); a file reaches them only by calling these.
export function fp16Specs(files) {
  return files.filter(f => /\bFP16\.(add|sub|mul|div|fma)\b/.test(fs.readFileSync(path.join(root, f), 'utf8')));
}

// Seconds per spec file in a JUnit XML report, summed over its examples.
export function junitSeconds(xml) {
  const seconds = {};
  for (const [tag] of xml.matchAll(/<testcase\s[^>]*>/g)) {
    const file = /\sfile="([^"]*)"/.exec(tag);
    const time = /\stime="([^"]*)"/.exec(tag);
    if (!file || !time) continue;
    const name = file[1].split(/[\\/]/).pop();
    seconds[name] = (seconds[name] ?? 0) + Number(time[1]);
  }
  return seconds;
}

// Each example in a JUnit XML report: its file, name and seconds.
export function junitExamples(xml) {
  const unescape = t =>
    t
      .replace(/&#(\d+);/g, (_, code) => String.fromCodePoint(Number(code)))
      .replace(/&quot;/g, '"')
      .replace(/&apos;/g, "'")
      .replace(/&lt;/g, '<')
      .replace(/&gt;/g, '>')
      .replace(/&amp;/g, '&');
  const examples = [];
  for (const [tag] of xml.matchAll(/<testcase\s[^>]*>/g)) {
    const file = /\sfile="([^"]*)"/.exec(tag);
    const name = /\sname="([^"]*)"/.exec(tag);
    const time = /\stime="([^"]*)"/.exec(tag);
    if (!file || !time) continue;
    examples.push({file: file[1].split(/[\\/]/).pop(), name: name ? unescape(name[1]) : '?', seconds: Number(time[1])});
  }
  return examples;
}

export function shard(files, k, n) {
  const seconds = f => DEBUG_SDE_SECONDS[path.basename(f)] ?? DEFAULT_SECONDS;
  const order = [...files].sort((a, b) => seconds(b) - seconds(a) || (a < b ? -1 : a > b ? 1 : 0));
  const load = Array(n).fill(0);
  const shards = Array.from({length: n}, () => []);
  for (const f of order) {
    const i = load.indexOf(Math.min(...load));
    load[i] += seconds(f);
    shards[i].push(f);
  }
  return shards[k - 1].sort();
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const args = process.argv.slice(2);
  const usage = 'Usage: node tools/AVX-512-specs.mjs [--compiler] [--shard K/N] [--fp16] | --seconds JUNIT.xml';
  if (args[0] === '--seconds') {
    if (args.length !== 2) {
      console.error(usage);
      process.exit(2);
    }
    const xml = fs.readFileSync(args[1], 'utf8');
    const seconds = junitSeconds(xml);
    const names = Object.keys(seconds).sort((a, b) => seconds[b] - seconds[a] || (a < b ? -1 : 1));
    const total = names.reduce((t, f) => t + seconds[f], 0);
    console.log(`// ${names.length} files, ${total.toFixed(1)} s in examples`);
    for (const f of names) console.log(`  '${f}': ${Math.max(1, Math.round(seconds[f]))},`);
    const slowest = junitExamples(xml).sort((a, b) => b.seconds - a.seconds).slice(0, 10);
    console.log('// slowest examples:');
    for (const e of slowest) console.log(`//   ${e.seconds.toFixed(1)} s  ${e.file}: ${e.name}`);
    process.exit(0);
  }
  let compiler = false;
  let fp16 = false;
  let part = null;
  for (let i = 0; i < args.length; i++) {
    if (args[i] === '--compiler') compiler = true;
    else if (args[i] === '--fp16') fp16 = true;
    else {
      const m = args[i] === '--shard' && /^(\d+)\/(\d+)$/.exec(args[i + 1] || '');
      part = m ? [Number(m[1]), Number(m[2])] : null;
      if (!part || !(part[0] >= 1 && part[0] <= part[1])) {
        console.error(usage);
        process.exit(2);
      }
      i++;
    }
  }
  let files = avx512Specs();
  if (compiler) files = compilerSpecs(files);
  if (part) files = shard(files, ...part);
  if (fp16) files = fp16Specs(files);
  if (files.length) console.log(files.join('\n'));
}
