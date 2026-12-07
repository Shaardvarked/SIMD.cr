// One-command checkpoint verification over active CI/verification gates with a bounded job pool.
//
//   node tools/verify_checkpoint.mjs [--out DIR] [--jobs N] [--isolated] [--only NAMES] [--list]
//
// --only runs a subset: a comma-separated list of step names, where a name
// ending in * matches every step with that prefix (--only 'guards:*,release').
// --list prints the step names and exits.
//
// Active gates (every one must pass):
//   format              shards check + crystal tool format --check
//   fragments           the compile and compile_float macros are assembled from
//                       src/simd/{kernel,float_kernel}_compiler/*.crfrag in order
//   verify              tools/verify.sh (shards check, format, spec inventory,
//                       fragments, debug + release specs, smoke, consumer)
//   debug:high-registers crystal spec with SIMD_TEST_HIGH_REGISTERS=1 (zmm16-zmm31)
//   release             all specs in one `--release --mcpu x86-64` build across 19
//                       SIMD_DISABLE_FEATURES feature masks
//   standalone:*        each spec partition type-checked independently (--no-codegen)
//   guards:p04b-*       tools/run_p04b_guards.mjs (debug + release PROT_NONE guards)
//   guards:r44-r72-*    tools/run_r44_r72_guards.mjs (debug + release PROT_NONE guards)
//   guards:track2-release tools/run_track2_guards.mjs --release
//   guards:track3-release tools/run_track3_guards.mjs --release
//   guards:track4-release tools/run_track4_guards.mjs --release
//   fuzz:macro-graphs   tools/fuzz_macro_graphs.cr (--release --seed 42)
//   fuzz:random-dags*   tools/fuzz_random_dags.mjs (release + high-registers)
//   isolated-matrix     (--isolated) per-partition release matrix via tools/run_release_matrix.mjs
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import crypto from 'node:crypto';
import {spawn, spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {sourceCommit} from './source_commit.mjs';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const args = process.argv.slice(2);
let out = path.join(os.tmpdir(), 'crystal-simd-checkpoint');
let isolated = false;
let only = null;
let list = false;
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
  else if (args[i] === '--list') list = true;
  else throw Error('Usage: node tools/verify_checkpoint.mjs [--out DIR] [--jobs N] [--isolated] [--only NAMES] [--list]');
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
const binary = path.join(out, 'release', 'all_specs');

const releaseMasks = [
  '',
  'avx512',
  'vnni',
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

const steps = [];
const step = (name, weight, commands) => steps.push({name, weight, commands});
const cmd = (bin, argv, env = {}, expect = null) => ({bin, argv, env, expect});
const tool = (name, weight, script, argv, env) => step(name, weight, [cmd('node', [script, ...argv], env)]);

step('format', 1, [cmd('shards', ['check']), cmd('crystal', ['tool', 'format', '--check'])]);
tool('fragments', 1, 'tools/kernel_compiler_fragments.mjs', ['--check'], {});
step('verify', 30, [cmd('bash', ['--norc', '--noprofile', 'tools/verify.sh'], {CRYSTAL_CACHE_DIR: dir('verify-cache')}, /\[verify\] PASS/)]);
step('debug:high-registers', 15, [
  cmd(
    'crystal',
    ['spec', '--warnings', 'all', '--error-on-warnings', '--error-trace'],
    {CRYSTAL_CACHE_DIR: dir('high-registers-cache'), SIMD_TEST_HIGH_REGISTERS: '1'},
    / 0 failures, 0 errors/
  ),
]);
step('release', 75, [
  cmd(
    'crystal',
    ['build', '--release', '--mcpu', 'x86-64', '--warnings', 'all', '--error-on-warnings', '--error-trace', combined, '-o', binary],
    {CRYSTAL_CACHE_DIR: dir('release-cache')}
  ),
  ...releaseMasks.map(mask => cmd(binary, [], {SIMD_DISABLE_FEATURES: mask}, / 0 failures, 0 errors, 0 pending/)),
]);

for (const [name, file] of rows) {
  step('standalone:' + name, 2, [
    cmd(
      'crystal',
      ['build', '--no-codegen', '--warnings', 'all', '--error-on-warnings', file],
      {CRYSTAL_CACHE_DIR: dir('standalone-cache-' + name)}
    ),
  ]);
}

tool('guards:p04b-debug', 6, 'tools/run_p04b_guards.mjs', ['--debug'], {SIMD_P04B_BUILD: dir('p04b-guards-debug'), CRYSTAL_CACHE_DIR: dir('p04b-guards-debug-cache')});
tool('guards:p04b-release', 8, 'tools/run_p04b_guards.mjs', ['--release'], {SIMD_P04B_BUILD: dir('p04b-guards-release'), CRYSTAL_CACHE_DIR: dir('p04b-guards-release-cache')});
tool('guards:r44-r72-debug', 10, 'tools/run_r44_r72_guards.mjs', [], {R44_R72_GUARDS_OUT: dir('r44-r72-guards-debug'), CRYSTAL_CACHE_DIR: dir('r44-r72-guards-debug-cache')});
tool('guards:r44-r72-release', 12, 'tools/run_r44_r72_guards.mjs', ['--release'], {R44_R72_GUARDS_OUT: dir('r44-r72-guards-release'), CRYSTAL_CACHE_DIR: dir('r44-r72-guards-release-cache')});
tool('guards:track2-release', 12, 'tools/run_track2_guards.mjs', ['--release'], {TRACK2_GUARDS_OUT: dir('track2-guards-release'), CRYSTAL_CACHE_DIR: dir('track2-guards-release-cache')});
tool('guards:track3-release', 12, 'tools/run_track3_guards.mjs', ['--release'], {TRACK3_GUARDS_OUT: dir('track3-guards-release'), CRYSTAL_CACHE_DIR: dir('track3-guards-release-cache')});
tool('guards:track4-release', 12, 'tools/run_track4_guards.mjs', ['--release'], {TRACK4_GUARDS_OUT: dir('track4-guards-release'), CRYSTAL_CACHE_DIR: dir('track4-guards-release-cache')});

step('fuzz:macro-graphs', 20, [
  cmd(
    'crystal',
    ['run', '--release', '--warnings', 'all', '--error-on-warnings', 'tools/fuzz_macro_graphs.cr', '--', '--seed', '42'],
    {CRYSTAL_CACHE_DIR: dir('fuzz-cache')},
    /FUZZ PASS: \d+ graphs, seed=42, \d+ checks, 0 mismatches/
  ),
]);
step('fuzz:random-dags', 18, [
  cmd(
    'node',
    ['tools/fuzz_random_dags.mjs', '--seed', '42', '--count', '24', '--release', '--out', dir('fuzz-random-dags')],
    {},
    /RANDOM DAG FUZZ PASS: 24 graphs, seed=42, \d+ checks, 0 mismatches/
  ),
]);
step('fuzz:random-dags-high-reg', 18, [
  cmd(
    'node',
    ['tools/fuzz_random_dags.mjs', '--seed', '42', '--count', '24', '--high-registers', '--out', dir('fuzz-random-dags-high-reg')],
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
        ['tools/run_release_matrix.mjs', '--out', dir('isolated-matrix'), '--timeout-ms', '600000', '--jobs', String(jobs)],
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
if (only) {
  const matches = (o, name) => (o.endsWith('*') ? name.startsWith(o.slice(0, -1)) : name === o);
  const unmatched = only.filter(o => ![...steps, ...finalSteps].some(s => matches(o, s.name)));
  if (unmatched.length) throw Error(`--only matched no step: ${unmatched.join(', ')} (see --list)`);
  const keep = list => list.splice(0, list.length, ...list.filter(s => only.some(o => matches(o, s.name))));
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
      fs.appendFileSync(log, `\n[verify_checkpoint] step failed: ${why}\n`);
      ok = false;
      break;
    }
  }
  const result = {name: s.name, ok, seconds: (Date.now() - started) / 1000, log: path.relative(out, log)};
  evidence.steps.push(result);
  save();
  console.log(`${ok ? 'PASS' : 'FAIL'} ${s.name} (${result.seconds.toFixed(1)} s)`);
}

const queue = [...steps].sort((a, b) => b.weight - a.weight);
const wallStarted = Date.now();
await Promise.all(
  Array.from({length: Math.min(jobs, queue.length)}, async () => {
    while (!cancelled && queue.length) await runStep(queue.shift());
  })
);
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
