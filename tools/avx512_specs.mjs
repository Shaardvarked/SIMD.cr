// The spec files that exercise AVX-512: every spec/*_spec.cr whose text names
// it ("avx512", "AVX512" or "AVX-512", any case). tools/remote_check.mjs's
// `avx512` check runs them on a host with AVX-512; CI's `avx512` job
// (.github/workflows/ci.yml) runs them natively or under Intel SDE.
//
//   node tools/avx512_specs.mjs [--compiler] [--shard K/N] [--fp16]
//   node tools/avx512_specs.mjs --seconds JUNIT.xml
//
// With no option, every file, one per line. --compiler keeps the files that
// mention simd/compiler: only they build generated kernels (in process or in
// a child program), and SIMD_TEST_HIGH_REGISTERS changes only generated
// kernels. The other files' release x86-64 IR is byte-identical with and
// without it (checked on 2026-12-08 for all 22), so CI's high-registers part
// runs these files alone. --shard K/N keeps shard K (1-based) of N of the
// files chosen so far. --fp16 then keeps those that call an AVX512-FP16
// kernel (FP16 add, sub, mul, div, fma): CI's `avx512` job runs a part
// natively on a runner that lacks only AVX512-FP16, and that part's --fp16
// files under SDE.
//
// --seconds reads the JUnit XML a spec binary wrote (--junit_output) and
// prints the seconds its examples took per file, largest first, as entries
// for DEBUG_SDE_SECONDS, then the slowest examples as comments. CI's
// `avx512` job prints this for every part.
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
  'fallback_dispatch_spec.cr': 86,
  'compiler_small_ops_spec.cr': 60,
  'compiler_mixed_widths_spec.cr': 53,
  'dispatch_spec.cr': 51,
  'fp16_arith_spec.cr': 45,
  'bf16_arith_spec.cr': 44,
  'compiler_int8_spec.cr': 36,
  'compiler_masked_tail_spec.cr': 28,
  'compiler_store_lanes_spec.cr': 25,
  'compiler_fma_spec.cr': 21,
  'compiler_vnni_spec.cr': 18,
  'compiler_deinterleave_spec.cr': 18,
  'compiler_multi_output_spec.cr': 16,
  'compiler_rsqrt_spec.cr': 16,
  'compiler_float_tail_spec.cr': 13,
  'compiler_registers_spec.cr': 8,
  'compiler_avx512_integer_spec.cr': 7,
  'explicit_tier_spec.cr': 6,
  'bitops_shifts_spec.cr': 6,
  'compress_expand_spec.cr': 6,
  'half_float_spec.cr': 5,
  'compiler_avx512_spec.cr': 4,
  'utf8_spec.cr': 4,
  'linalg_spec.cr': 3,
  'compiler_dot_widen_spec.cr': 2,
  'compiler_int64_spec.cr': 2,
  'base64_spec.cr': 2,
  'arm64_cpu_features_spec.cr': 1,
  'compiler_matrix_coverage_spec.cr': 1,
  'compiler_parity_spec.cr': 1,
  'compiler_auto_routing_spec.cr': 1,
  'compiler_regressions_spec.cr': 1,
  'compiler_ergonomics_spec.cr': 1,
  'compiler_scalars_literals_spec.cr': 1,
  'compiler_core_ops_spec.cr': 1,
  'compiler_expression_sugar_spec.cr': 1,
  'compiler_float_match_clamp_fma_spec.cr': 1,
  'tier_selection_spec.cr': 1,
  'cpu_features_bit_ops_spec.cr': 1,
  'clmul_gfni_spec.cr': 1,
  'cpu_features_encoding_spec.cr': 1,
  'json_spec.cr': 1,
  'complex_spec.cr': 1,
  'cpu_features_numeric_spec.cr': 1,
  'distances_spec.cr': 1,
  'float_distances_spec.cr': 1,
  'math_f64_spec.cr': 1,
  'math_spec.cr': 1,
  'ml_activations_spec.cr': 1,
  'norm_spec.cr': 1,
  'quant_spec.cr': 1,
  'validation_precedence_spec.cr': 1,
};
const DEFAULT_SECONDS = 2;

export function compilerSpecs(files) {
  return files.filter(f => fs.readFileSync(path.join(root, f), 'utf8').includes('simd/compiler'));
}

// The FP16 arithmetic kernels are the only ones that need AVX512-FP16
// (src/simd/half_float.cr); a file reaches them only by calling these.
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
  const usage = 'Usage: node tools/avx512_specs.mjs [--compiler] [--shard K/N] [--fp16] | --seconds JUNIT.xml';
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
