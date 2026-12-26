// One-command checkpoint verification over active CI/verification gates with a bounded job pool.
//
//   node tools/verify-checkpoint.mjs [--out DIR] [--jobs N] [--isolated]
//                                    [--only NAMES] [--except NAMES]
//                                    [--release-shard K/N] [--list]
//
// --only runs a subset and --except leaves one out. NAMES is a comma-separated
// list; each entry matches a step by its full name, by a group prefix (`release`
// matches every `release:` step), or by a prefix ending in * (`guards:compiler-*`).
// --only also runs whatever the chosen steps depend on (a release mask needs
// release:build). CI shards the gates across jobs this way. --release-shard K/N
// keeps the K-th of N interleaved slices of the release masks (every N-th mask
// from the K-th), so N jobs that each build the release binary run every mask
// once between them. --list prints the step names and exits.
//
// Active gates (every one must pass):
//   format              shards check + crystal tool format --check src spec tools examples
//   fragments           the compile, compile_float and compile_family macros are assembled
//                       in order from src/SIMD/compiler/{kernel-compiler,floating-point-kernel-compiler,
//                       kernel-family}/*.crfrag
//   verify              tools/verify.sh (shards check, format, spec inventory,
//                       fragments, debug + release specs, smoke, consumer)
//   debug:high-registers crystal spec with SIMD_TEST_HIGH_REGISTERS=1 (zmm16-zmm31)
//   debug:mask-*        debug specs under SIMD_DISABLE_FEATURES masks (the full
//                       suite with AVX2 off, and the bit-ops, encoding,
//                       numeric and masked spec groups under the masks their
//                       kernels branch on)
//   release:build       all specs in one `--release --mcpu x86-64` build
//   release:<mask>      that binary under one of 20 SIMD_DISABLE_FEATURES masks
//                       (`+` joins features); they run in parallel once the build
//                       passes. None runs the compile probes: their nested
//                       builds set their own flags, so neither the release
//                       build nor a mask changes them, and the debug suite
//                       (the verify step; in CI, the verify jobs) runs them
//   standalone:*        each spec partition type-checked independently (--no-codegen)
//   guards:byte-scan-*  tools/run-byte-scan-guards.mjs (debug + release PROT_NONE guards)
//   guards:compiler-*   tools/run-compiler-guards.mjs (debug + release PROT_NONE guards)
//   guards:bit-ops-release  tools/run-bit-operations-guards.mjs --release
//   guards:encoding-release tools/run-encoding-guards.mjs --release
//   guards:numeric-release  tools/run-numeric-guards.mjs --release
//   fuzz:macro-graphs   tools/fuzz-macro-graphs.cr (--release --seed 42)
//   fuzz:random-dags*   tools/fuzz-random-DAGs.mjs (release + high-registers)
//   isolated-matrix     (--isolated) per-partition release matrix via tools/run-release-matrix.mjs
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import crypto from 'node:crypto';
import {spawn, spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {sourceCommit} from './source-commit.mjs';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const args = process.argv.slice(2);
let out = path.join(os.tmpdir(), 'crystal-simd-checkpoint');
let isolated = false;
let only = null;
let except = null;
let list = false;
let releaseShard = null;
// The full-suite --release builds (release, verify) peak near 2.7 GiB each
// (x86-64, LLVM 23); most steps need far less. In a container os.totalmem()
// reports the host, so prefer the cgroup limit (Node >= 18.15).
const constrained = process.constrainedMemory?.() || 0;
const memory = constrained > 0 && constrained < os.totalmem() ? constrained : os.totalmem();
let jobs = Math.max(1, Math.min(os.cpus().length, Math.floor(memory / (1.5 * 2 ** 30))));

for (let i = 0; i < args.length; i++) {
  if (args[i] === '--out' && args[i + 1]) out = path.resolve(args[++i]);
  else if (args[i] === '--jobs' && args[i + 1]) jobs = Number(args[++i]);
  else if (args[i] === '--isolated') isolated = true;
  else if (args[i] === '--only' && args[i + 1]) only = args[++i].split(',').map(s => s.trim()).filter(Boolean);
  else if (args[i] === '--except' && args[i + 1]) except = args[++i].split(',').map(s => s.trim()).filter(Boolean);
  else if (args[i] === '--release-shard' && args[i + 1]) {
    const m = /^(\d+)\/(\d+)$/.exec(args[++i]);
    releaseShard = m && {k: Number(m[1]), n: Number(m[2])};
    if (!releaseShard || releaseShard.k < 1 || releaseShard.k > releaseShard.n) throw Error('--release-shard takes K/N with 1 <= K <= N');
  } else if (args[i] === '--list') list = true;
  else throw Error('Usage: node tools/verify-checkpoint.mjs [--out DIR] [--jobs N] [--isolated] [--only NAMES] [--except NAMES] [--release-shard K/N] [--list]');
}
if (!Number.isSafeInteger(jobs) || jobs < 1 || jobs > 64) throw Error('jobs must be 1..64');
// Listing still builds the step table, which creates directories under out.
if (list) out = fs.mkdtempSync(path.join(os.tmpdir(), 'simd-checkpoint-list-'));

const rows = fs
  .readFileSync(path.join(root, 'tools/spec-partitions.txt'), 'utf8')
  .split(/\r?\n/)
  .filter(s => s.trim() && !s.trim().startsWith('#'))
  .map(s => s.trim().split(/\s+/));
const partNames = rows.map(r => r[0]);
if (new Set(partNames).size !== partNames.length) {
  throw Error('duplicate partition name in tools/spec-partitions.txt');
}
const listed = rows.map(r => r[1]).sort();
const actual = fs
  .readdirSync(path.join(root, 'spec'))
  .filter(f => f.endsWith('_spec.cr'))
  .map(f => 'spec/' + f)
  .sort();
if (new Set(listed).size !== listed.length || JSON.stringify(listed) !== JSON.stringify(actual)) {
  throw Error('partition inventory mismatch');
}

function fingerprint() {
  const paths = [];
  for (const dirName of ['src', 'spec', 'tools/probes']) {
    const walk = p => {
      for (const f of fs.readdirSync(path.join(root, p), {withFileTypes: true})) {
        const q = p + '/' + f.name;
        if (f.name.startsWith('.')) continue;
        if (f.isDirectory()) walk(q);
        else if (f.isFile()) paths.push(q);
      }
    };
    walk(dirName);
  }
  paths.push('shard.yml', 'tools/spec-partitions.txt');
  for (const input of ['tools/verify.sh', 'tools/check-vzeroupper-clobbers.py', 'tools/test-check-vzeroupper-clobbers.py']) {
    if (fs.existsSync(path.join(root, input))) paths.push(input);
  }
  const helpers = 'tools/elementwise';
  if (fs.existsSync(path.join(root, helpers))) {
    for (const file of fs.readdirSync(path.join(root, helpers))) {
      if (/\.(cr|py)$/.test(file)) paths.push(helpers + '/' + file);
    }
  }
  const hash = crypto.createHash('sha256');
  for (const p of paths.sort()) {
    hash.update(p + '\0');
    hash.update(fs.readFileSync(path.join(root, p)));
    hash.update('\0');
  }
  return hash.digest('hex');
}

fs.rmSync(out, {recursive: true, force: true});
fs.mkdirSync(path.join(out, 'logs'), {recursive: true});
const dir = name => {
  const d = path.join(out, name);
  fs.mkdirSync(d, {recursive: true});
  return d;
};

// The single release build requires every partition from outside the source
// tree, so generating it never changes the fingerprinted inputs.
const combined = path.join(dir('release'), 'all_spec.cr');
fs.writeFileSync(
  combined,
  rows
    .map(([, file]) => `require ${JSON.stringify(path.relative(path.dirname(combined), path.join(root, file)))}`)
    .join('\n') + '\n'
);
const binary = path.join(out, 'release', 'all-specs');

const releaseMasks = [
  '',
  'avx512',
  'vnni',
  // AVX512-VNNI alone, so Quantization's AVX-VNNI kernels run where the CPU has both
  // (docs/PLAN.md D7).
  'avx512vnni',
  'avx2',
  'sse41,avx2',
  'ssse3,avx2',
  'sse2',
  'popcnt,avx2',
  'sse41,popcnt,avx2',
  'popcnt',
  'fma',
  'vbmi',
  'vpopcnt',
  'vbmi,vpopcnt',
  'bmi2,avx512cd,avx512vbmi2',
  'vpclmulqdq,gfni,avx512vbmi',
  'pclmulqdq,gfni,avx2,ssse3',
  'avx512bf16,avx512fp16,avx512vpopcntdq',
  'f16c,fma,avx2,ssse3,popcnt',
];

// A step runs once every step in `deps` has passed; if one fails, the step is
// reported as failed without running. Higher weights start first.
const steps = [];
const step = (name, weight, commands, deps = []) => steps.push({name, weight, commands, deps});
const cmd = (bin, argv, env = {}, expect = null) => ({bin, argv, env, expect});
const tool = (name, weight, script, argv, env) => step(name, weight, [cmd('node', [script, ...argv], env)]);
// Step names joined by commas would split --only's list, so masks use `+`.
const maskLabel = mask => mask.replace(/,/g, '+');
// Select the same partition names as the release runs. The manifest owns the paths.
const specPaths = new Map(rows);
const specGroups = {
  'bit-ops': ['bitops-shifts', 'compress-expand', 'cpu-features-bit-ops', 'compiler-int64'],
  encoding: ['base64', 'clmul-gfni', 'cpu-features-encoding', 'json', 'utf8'],
  numeric: [
    'bf16-arith', 'complex', 'cpu-features-numeric', 'distances', 'float-distances', 'fp16-arith',
    'half-float', 'linalg', 'math-f64', 'math', 'ml-activations', 'norm', 'quant',
  ],
  masked: ['masked-access'],
};
const specGroup = group =>
  specGroups[group].map(name => {
    const file = specPaths.get(name);
    if (!file) throw Error(`spec group ${group}: unknown partition ${name}`);
    return file;
  });

step('format', 1, [cmd('shards', ['check']), cmd('crystal', ['tool', 'format', '--check', 'src', 'spec', 'tools', 'examples'])]);
tool('fragments', 1, 'tools/kernel-compiler-fragments.mjs', ['--check'], {});
step('verify', 30, [cmd('bash', ['--norc', '--noprofile', 'tools/verify.sh'], {CRYSTAL_CACHE_DIR: dir('verify-cache')}, /\[verify\] PASS/)]);
step('debug:high-registers', 15, [
  cmd(
    'crystal',
    ['spec', '--warnings', 'all', '--error-on-warnings', '--error-trace'],
    {CRYSTAL_CACHE_DIR: dir('high-registers-cache'), SIMD_TEST_HIGH_REGISTERS: '1'},
    / 0 failures, 0 errors/
  ),
]);
// Debug specs under masks. The masked release runs below cover the same
// masks optimised; these keep the -O0 build of each fallback path covered.
const debugMasks = [
  ['', 'avx2', 10],
  ['bit-ops', 'bmi2,avx512cd,avx512vbmi2', 2],
  ['bit-ops', 'avx2,ssse3', 2],
  ['encoding', 'vpclmulqdq,gfni,avx512vbmi', 2],
  ['encoding', 'pclmulqdq,gfni,avx2,ssse3', 2],
  ['numeric', 'avx512bf16,avx512fp16,avx512vpopcntdq', 3],
  ['numeric', 'popcnt', 3],
  ['numeric', 'f16c,fma,avx2,ssse3,popcnt', 3],
  ['masked', 'vpmaskmov', 1],
];
for (const [group, mask, weight] of debugMasks) {
  const name = `debug:mask-${group ? group + '-' : ''}${maskLabel(mask)}`;
  step(name, weight, [
    cmd(
      'crystal',
      ['spec', '--warnings', 'all', '--error-on-warnings', ...(group ? specGroup(group) : [])],
      {CRYSTAL_CACHE_DIR: dir(name.replace(/[^\w.-]+/g, '_') + '-cache'), SIMD_DISABLE_FEATURES: mask, SIMD_SKIP_COMPILE_PROBES: '1'},
      / 0 failures, 0 errors/
    ),
  ]);
}
step('release:build', 75, [
  cmd(
    'crystal',
    ['build', '--release', '--mcpu', 'x86-64', '--warnings', 'all', '--error-on-warnings', '--error-trace', combined, '-o', binary],
    {CRYSTAL_CACHE_DIR: dir('release-cache')}
  ),
]);
// Each run gets its own compiler cache because the specs build probe programs,
// and a few of them do so even with SIMD_SKIP_COMPILE_PROBES. Every Crystal
// build removes all but the 10 most recently changed directories in its cache.
// With one shared cache, the masked runs' builds can remove the unmasked run's
// directory during a long --release codegen, and its object write then fails
// with "Could not write output file ...: No such file or directory".
const shardMasks = releaseShard ? releaseMasks.filter((_, i) => i % releaseShard.n === releaseShard.k - 1) : releaseMasks;
for (const mask of shardMasks) {
  const name = 'release:' + (mask ? maskLabel(mask) : 'unmasked');
  const cache = {CRYSTAL_CACHE_DIR: dir(name.replace(/[^\w.-]+/g, '_') + '-cache')};
  step(
    name,
    mask ? 3 : 6,
    [cmd(binary, [], {...cache, SIMD_DISABLE_FEATURES: mask, SIMD_SKIP_COMPILE_PROBES: '1'}, / 0 failures, 0 errors, 0 pending/)],
    ['release:build']
  );
}

for (const [name, file] of rows) {
  step('standalone:' + name, 2, [
    cmd(
      'crystal',
      ['build', '--no-codegen', '--warnings', 'all', '--error-on-warnings', file],
      {CRYSTAL_CACHE_DIR: dir('standalone-cache-' + name)}
    ),
  ]);
}

tool('guards:byte-scan-debug', 6, 'tools/run-byte-scan-guards.mjs', ['--debug'], {SIMD_BYTE_SCAN_GUARDS_BUILD: dir('byte-scan-guards-debug'), CRYSTAL_CACHE_DIR: dir('byte-scan-guards-debug-cache')});
tool('guards:byte-scan-release', 8, 'tools/run-byte-scan-guards.mjs', ['--release'], {SIMD_BYTE_SCAN_GUARDS_BUILD: dir('byte-scan-guards-release'), CRYSTAL_CACHE_DIR: dir('byte-scan-guards-release-cache')});
tool('guards:compiler-debug', 10, 'tools/run-compiler-guards.mjs', [], {COMPILER_GUARDS_OUT: dir('compiler-guards-debug'), CRYSTAL_CACHE_DIR: dir('compiler-guards-debug-cache')});
tool('guards:compiler-release', 12, 'tools/run-compiler-guards.mjs', ['--release'], {COMPILER_GUARDS_OUT: dir('compiler-guards-release'), CRYSTAL_CACHE_DIR: dir('compiler-guards-release-cache')});
tool('guards:bit-ops-release', 12, 'tools/run-bit-operations-guards.mjs', ['--release'], {BIT_OPS_GUARDS_OUT: dir('bit-ops-guards-release'), CRYSTAL_CACHE_DIR: dir('bit-ops-guards-release-cache')});
tool('guards:encoding-release', 12, 'tools/run-encoding-guards.mjs', ['--release'], {ENCODING_GUARDS_OUT: dir('encoding-guards-release'), CRYSTAL_CACHE_DIR: dir('encoding-guards-release-cache')});
tool('guards:numeric-release', 12, 'tools/run-numeric-guards.mjs', ['--release'], {NUMERIC_GUARDS_OUT: dir('numeric-guards-release'), CRYSTAL_CACHE_DIR: dir('numeric-guards-release-cache')});

step('fuzz:macro-graphs', 20, [
  cmd(
    'crystal',
    ['run', '--release', '--warnings', 'all', '--error-on-warnings', 'tools/fuzz-macro-graphs.cr', '--', '--seed', '42'],
    {CRYSTAL_CACHE_DIR: dir('fuzz-cache')},
    /FUZZ PASS: \d+ graphs, seed=42, \d+ checks, 0 mismatches/
  ),
]);
step('fuzz:random-dags', 18, [
  cmd(
    'node',
    ['tools/fuzz-random-DAGs.mjs', '--seed', '42', '--count', '24', '--release', '--out', dir('fuzz-random-dags')],
    {},
    /RANDOM DAG FUZZ PASS: 24 graphs, seed=42, \d+ checks, 0 mismatches/
  ),
]);
step('fuzz:random-dags-high-reg', 18, [
  cmd(
    'node',
    ['tools/fuzz-random-DAGs.mjs', '--seed', '42', '--count', '24', '--high-registers', '--out', dir('fuzz-random-dags-high-reg')],
    {},
    /RANDOM DAG FUZZ PASS: 24 graphs, seed=42, \d+ checks, 0 mismatches/
  ),
]);

const finalSteps = [];
if (isolated) {
  finalSteps.push({
    name: 'isolated-matrix',
    weight: 0,
    commands: [
      cmd(
        'node',
        ['tools/run-release-matrix.mjs', '--out', dir('isolated-matrix'), '--timeout-ms', '600000', '--jobs', String(jobs)],
        {},
        /RELEASE MATRIX PASS/
      ),
    ],
  });
}

if (list) {
  for (const s of [...steps, ...finalSteps]) console.log(s.name);
  fs.rmSync(out, {recursive: true, force: true});
  process.exit(0);
}
{
  const all = [...steps, ...finalSteps];
  const byName = new Map(all.map(s => [s.name, s]));
  for (const s of steps) {
    for (const d of s.deps) if (!byName.has(d)) throw Error(`step ${s.name} depends on unknown step ${d}`);
  }
  const matches = (o, name) => (o.endsWith('*') ? name.startsWith(o.slice(0, -1)) : name === o || name.startsWith(o + ':'));
  const check = (flag, names) => {
    const unmatched = names.filter(o => !all.some(s => matches(o, s.name)));
    if (unmatched.length) throw Error(`${flag} matched no step: ${unmatched.join(', ')} (see --list)`);
  };
  let chosen = new Set(all.map(s => s.name));
  if (only) {
    check('--only', only);
    chosen = new Set(all.filter(s => only.some(o => matches(o, s.name))).map(s => s.name));
    // A chosen step brings the steps it depends on.
    for (let grew = true; grew; ) {
      grew = false;
      for (const name of [...chosen]) {
        for (const d of byName.get(name).deps ?? []) {
          if (!chosen.has(d)) {
            chosen.add(d);
            grew = true;
          }
        }
      }
    }
  }
  if (except) {
    check('--except', except);
    for (const s of all) if (except.some(o => matches(o, s.name))) chosen.delete(s.name);
    for (const s of steps) {
      const missing = s.deps.filter(d => !chosen.has(d));
      if (chosen.has(s.name) && missing.length) throw Error(`--except removes ${missing.join(', ')}, which ${s.name} needs`);
    }
  }
  const keep = list => list.splice(0, list.length, ...list.filter(s => chosen.has(s.name)));
  keep(steps);
  keep(finalSteps);
}

const before = fingerprint();
const source = sourceCommit(root);
const hasGit = source.from === 'git';
if (!hasGit) {
  console.warn(
    `WARNING: not a git checkout; ${source.from === 'archive' ? 'source_commit is the git archive stamp' : 'source_commit will be empty'} and the docs_rewritten check is skipped.`
  );
}
const gitStatus = () => {
  const r = spawnSync('git', ['status', '--porcelain', '--untracked-files=no', '--', 'docs'], {cwd: root, encoding: 'utf8'});
  if (r.error || r.status !== 0) return null;
  return r.stdout;
};
const docsBefore = hasGit ? gitStatus() : null;
if (hasGit && docsBefore === null) {
  console.warn('WARNING: git status failed; docs_rewritten check skipped.');
}

const evidence = {
  schema: 1,
  source_commit: source.commit ?? '',
  source_commit_from: source.from,
  source_fingerprint: before,
  compiler: spawnSync('crystal', ['--version'], {encoding: 'utf8'}).stdout,
  jobs,
  isolated,
  only,
  except,
  status: 'running',
  steps: [],
};
const save = () => fs.writeFileSync(path.join(out, 'results.json'), JSON.stringify(evidence, null, 2) + '\n');
save();

const children = new Set();
let cancelled = false;
for (const signal of ['SIGINT', 'SIGTERM']) {
  process.on(signal, () => {
    cancelled = true;
    for (const p of children) {
      try {
        process.kill(-p.pid, 'SIGKILL');
      } catch {}
    }
  });
}

function runOne(c, log) {
  return new Promise(resolve => {
    fs.appendFileSync(
      log,
      `\n$ ${Object.entries(c.env).map(([k, v]) => `${k}=${v}`).join(' ')} ${c.bin} ${c.argv.join(' ')}\n`
    );
    const fd = fs.openSync(log, 'a');
    const p = spawn(c.bin, c.argv, {cwd: root, env: {...process.env, ...c.env}, stdio: ['ignore', fd, fd], detached: true});
    children.add(p);
    let timedOut = false;
    const timer = setTimeout(() => {
      timedOut = true;
      try {
        process.kill(-p.pid, 'SIGKILL');
      } catch {}
    }, 1800000);
    p.once('error', e => {
      clearTimeout(timer);
      children.delete(p);
      fs.closeSync(fd);
      resolve({code: null, error: String(e)});
    });
    p.once('exit', (code, signal) => {
      clearTimeout(timer);
      children.delete(p);
      fs.closeSync(fd);
      resolve({code, signal, timedOut});
    });
  });
}

async function runStep(s) {
  const log = path.join(out, 'logs', s.name.replace(/[^\w.-]+/g, '_') + '.log');
  fs.writeFileSync(log, '');
  const started = Date.now();
  let ok = true;
  for (const c of s.commands) {
    if (cancelled) {
      ok = false;
      break;
    }
    const offset = fs.statSync(log).size;
    const r = await runOne(c, log);
    const text = fs.readFileSync(log).subarray(offset).toString('utf8');
    if (r.code !== 0 || (c.expect && !c.expect.test(text))) {
      // A killed process leaves no trace of its own, so say why the step
      // stopped: the log is all a remote report carries back.
      const why = cancelled
        ? 'cancelled'
        : r.error
          ? `could not start: ${r.error}`
          : r.timedOut
            ? 'killed after the 30-minute timeout'
            : r.signal
              ? `killed by ${r.signal}${r.signal === 'SIGKILL' ? ' (out of memory? rerun with fewer --jobs)' : ''}`
              : r.code !== 0
                ? `exited with code ${r.code}`
                : `output did not match ${c.expect}`;
      fs.appendFileSync(log, `\n[verify-checkpoint] step failed: ${why}\n`);
      ok = false;
      break;
    }
  }
  const result = {name: s.name, ok, seconds: (Date.now() - started) / 1000, log: path.relative(out, log)};
  evidence.steps.push(result);
  save();
  console.log(`${ok ? 'PASS' : 'FAIL'} ${s.name} (${result.seconds.toFixed(1)} s)`);
  return ok;
}

// Up to `jobs` steps run at once, heaviest first among those whose
// dependencies have passed. A step whose dependency failed is reported as a
// failure without running.
const outcome = new Map();
const queue = [...steps].sort((a, b) => b.weight - a.weight);
const wallStarted = Date.now();
await new Promise(resolve => {
  let running = 0;
  const pump = () => {
    for (let i = 0; i < queue.length; ) {
      const s = queue[i];
      const failed = s.deps.find(d => outcome.get(d) === false);
      if (!failed) {
        i++;
        continue;
      }
      queue.splice(i, 1);
      outcome.set(s.name, false);
      evidence.steps.push({name: s.name, ok: false, seconds: 0, log: null, skipped: `${failed} failed`});
      save();
      console.log(`FAIL ${s.name} (not run: ${failed} failed)`);
    }
    while (!cancelled && running < jobs) {
      const i = queue.findIndex(s => s.deps.every(d => outcome.get(d) === true));
      if (i < 0) break;
      const [s] = queue.splice(i, 1);
      running++;
      runStep(s).then(ok => {
        outcome.set(s.name, ok);
        running--;
        pump();
      });
    }
    if (running === 0) resolve();
  };
  pump();
});
for (const s of finalSteps) {
  if (!cancelled) await runStep(s);
}

evidence.wall_seconds = (Date.now() - wallStarted) / 1000;
evidence.source_changed = fingerprint() !== before;
const docsAfter = docsBefore !== null ? gitStatus() : null;
evidence.docs_rewritten = docsBefore !== null && docsAfter !== null && docsAfter !== docsBefore;
const total = steps.length + finalSteps.length;
evidence.passed = evidence.steps.filter(s => s.ok).length;
evidence.total = total;
evidence.status = !cancelled && !evidence.source_changed && !evidence.docs_rewritten && evidence.passed === total ? 'pass' : 'incomplete_or_failed';
save();
console.log(
  `CHECKPOINT VERIFICATION ${evidence.status.toUpperCase()}: ${evidence.passed}/${total} steps in ${evidence.wall_seconds.toFixed(0)} s with ${jobs} jobs${evidence.source_changed ? ' (SOURCE CHANGED)' : ''}${evidence.docs_rewritten ? ' (DOCS REWRITTEN)' : ''}`
);
process.exitCode = evidence.status === 'pass' ? 0 : 1;
