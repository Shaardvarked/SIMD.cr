// Bounded optimized compilation, one isolated build per partition (serial by
// default; --jobs N runs N partitions at once; --filter NAME runs one partition).
// Failures/timeouts are retained without turning a partial matrix or changed
// source tree into a passing result.
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import crypto from 'node:crypto';
import {spawn, spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const args = process.argv.slice(2);
let timeout = 240000;
let jobs = 1;
let out = path.join(os.tmpdir(), 'crystal-simd-release-matrix');
let filter = null;

for (let i = 0; i < args.length; i++) {
  if (args[i] === '--out' && args[i + 1]) out = path.resolve(args[++i]);
  else if (args[i] === '--timeout-ms' && args[i + 1]) timeout = Number(args[++i]);
  else if (args[i] === '--jobs' && args[i + 1]) jobs = Number(args[++i]);
  else if (args[i] === '--filter' && args[i + 1]) filter = args[++i];
  else throw Error('Usage: node tools/run-release-matrix.mjs [--out DIR] [--timeout-ms N] [--jobs N] [--filter NAME]');
}
if (!Number.isSafeInteger(timeout) || timeout < 1000 || timeout > 3600000) {
  throw Error('timeout must be 1000..3600000 milliseconds');
}
if (!Number.isSafeInteger(jobs) || jobs < 1 || jobs > 64) {
  throw Error('jobs must be 1..64');
}

const manifest = path.join(root, 'tools/spec-partitions.txt');
const allRows = fs
  .readFileSync(manifest, 'utf8')
  .split(/\r?\n/)
  .filter(s => s.trim() && !s.trim().startsWith('#'))
  .map(s => s.trim().split(/\s+/));

const names = new Set();
const files = new Set();
for (const row of allRows) {
  if (
    row.length !== 2 ||
    !/^[-\w]+$/.test(row[0]) ||
    !/^spec\/[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*_spec\.cr$/.test(row[1]) ||
    names.has(row[0]) ||
    files.has(row[1])
  ) {
    throw Error('invalid/duplicate partition ' + row.join(' '));
  }
  names.add(row[0]);
  files.add(row[1]);
}
const actual = fs
  .readdirSync(path.join(root, 'spec'))
  .filter(f => f.endsWith('_spec.cr'))
  .map(f => 'spec/' + f)
  .sort();
if (JSON.stringify([...files].sort()) !== JSON.stringify(actual)) {
  throw Error('partition inventory mismatch');
}

const rows = filter !== null ? allRows.filter(([name]) => name === filter) : allRows;
if (filter !== null && rows.length === 0) {
  throw Error('unknown partition for --filter: ' + filter);
}

function fingerprint() {
  const paths = [];
  for (const dir of ['src', 'spec', 'tools/probes']) {
    const walk = p => {
      for (const f of fs.readdirSync(path.join(root, p), {withFileTypes: true})) {
        const q = p + '/' + f.name;
        if (f.isDirectory()) walk(q);
        else if (f.isFile()) paths.push(q);
        else throw Error('unsupported test/source entry ' + q);
      }
    };
    walk(dir);
  }
  paths.push('shard.yml', 'tools/spec-partitions.txt');
  for (const input of ['tools/elementwise/comparison.cr', 'tools/elementwise/inventory.cr']) {
    if (fs.existsSync(path.join(root, input))) paths.push(input);
  }
  const hash = crypto.createHash('sha256');
  for (const p of paths.sort()) {
    hash.update(p + '\0');
    hash.update(fs.readFileSync(path.join(root, p)));
    hash.update('\0');
  }
  return hash.digest('hex');
}

function probeGnuTime(outDir) {
  const probeFile = path.join(outDir, `.gnu-time-probe-${process.pid}.time`);
  for (const bin of ['/usr/bin/time', 'gtime', 'time']) {
    try {
      fs.rmSync(probeFile, {force: true});
      const r = spawnSync(bin, ['-f', 'elapsed=%e\nmax_rss_kib=%M', '-o', probeFile, 'true'], {
        encoding: 'utf8',
      });
      if (!r.error && r.status === 0 && fs.existsSync(probeFile)) {
        const txt = fs.readFileSync(probeFile, 'utf8');
        if (/elapsed=/.test(txt)) {
          fs.rmSync(probeFile, {force: true});
          return bin;
        }
      }
    } catch {}
  }
  fs.rmSync(probeFile, {force: true});
  return null;
}

fs.mkdirSync(out, {recursive: true});
const gnuTimeBin = probeGnuTime(out);

const evidence = {
  source_commit: (() => {
    const r = spawnSync('git', ['rev-parse', 'HEAD'], {cwd: root, encoding: 'utf8'});
    return !r.error && r.status === 0 ? (r.stdout || '').trim() : 'nogit';
  })(),
  source_fingerprint: fingerprint(),
  compiler: spawnSync('crystal', ['--version'], {encoding: 'utf8'}).stdout,
  timing_backend: gnuTimeBin || 'node_hrtime',
  filter,
  total: rows.length,
  status: 'running',
  results: [],
};
const save = () => fs.writeFileSync(path.join(out, 'results.json'), JSON.stringify(evidence, null, 2) + '\n');
save();

const active = new Set();
let cancelled = false;
for (const signal of ['SIGINT', 'SIGTERM']) {
  process.on(signal, () => {
    cancelled = true;
    for (const p of active) {
      try {
        process.kill(-p.pid, 'SIGKILL');
      } catch {}
    }
  });
}

evidence.jobs = jobs;
const slots = new Array(rows.length);

async function build(index) {
  const [name, file] = rows[index];
  const log = fs.openSync(path.join(out, name + '.log'), 'w');
  const timeFile = path.join(out, name + '.time');
  const mcpuArgs = process.arch === 'x64' ? ['--mcpu', 'x86-64'] : [];
  const crystalArgs = ['spec', '--release', ...mcpuArgs, '--warnings', 'all', '--error-on-warnings', '--error-trace', file];
  const spawnBin = gnuTimeBin || 'crystal';
  const spawnArgs = gnuTimeBin
    ? ['-f', 'elapsed=%e\nmax_rss_kib=%M', '-o', timeFile, 'crystal', ...crystalArgs]
    : crystalArgs;

  // One compiler cache per partition: every Crystal build removes all but the
  // 10 most recently changed directories in its cache, so partitions sharing
  // one could remove a directory that another's long --release codegen is
  // about to write its object into.
  const env = {...process.env, CRYSTAL_CACHE_DIR: path.join(out, 'cache', name)};
  const startNs = process.hrtime.bigint();
  const p = spawn(spawnBin, spawnArgs, {cwd: root, env, stdio: ['ignore', log, log], detached: true});
  active.add(p);
  let timedOut = false;
  const timer = setTimeout(() => {
    timedOut = true;
    try {
      process.kill(-p.pid, 'SIGKILL');
    } catch {}
  }, timeout);

  const result = await new Promise(resolve => {
    p.once('error', e => resolve({code: null, signal: null, error: String(e)}));
    p.once('exit', (code, signal) => resolve({code, signal, error: null}));
  });
  const elapsedSec = Number(process.hrtime.bigint() - startNs) / 1e9;
  clearTimeout(timer);
  active.delete(p);
  fs.closeSync(log);

  if (!gnuTimeBin) {
    fs.writeFileSync(timeFile, `elapsed=${elapsedSec.toFixed(3)}\nmax_rss_kib=unavailable\n`);
  }

  // Results stay in manifest order whatever order the builds finish in.
  slots[index] = {
    name,
    file,
    command: [spawnBin, ...spawnArgs],
    ...result,
    timeout: timedOut,
    seconds: Number(elapsedSec.toFixed(3)),
  };
  evidence.results = slots.filter(Boolean);
  save();
  console.log(`${name}: ${result.code === 0 ? 'PASS' : timedOut ? 'TIMEOUT' : 'FAIL'}`);
}

let next = 0;
const wallStarted = process.hrtime.bigint();
await Promise.all(
  Array.from({length: Math.min(jobs, rows.length)}, async () => {
    while (!cancelled && next < rows.length) await build(next++);
  })
);
evidence.wall_seconds = Number((Number(process.hrtime.bigint() - wallStarted) / 1e9).toFixed(3));
evidence.source_changed = fingerprint() !== evidence.source_fingerprint;
evidence.status =
  !cancelled &&
  !evidence.source_changed &&
  evidence.results.length === rows.length &&
  evidence.results.every(r => r.code === 0 && !r.timeout)
    ? 'pass'
    : 'incomplete_or_failed';
save();
console.log('RELEASE MATRIX ' + evidence.status.toUpperCase() + ': ' + evidence.results.length + '/' + rows.length);
process.exitCode = evidence.status === 'pass' ? 0 : 1;
