// Run named checks on a machine with hardware that CI cannot be relied on for
// and your own host lacks, chiefly AVX-512 (only some GitHub-hosted
// ubuntu-latest runners have it, and which one a job gets varies), and write
// one short report to paste back.
//
//   node tools/remote_check.mjs [--out DIR] [--timeout-min N] [--env KEY=VALUE]... CHECK...
//   node tools/remote_check.mjs --list
//
// Every run starts with the environment: commit, host, CPU, toolchain and
// SIMD::CPU.features. Checks:
//
//   avx512              every spec that mentions AVX-512, debug build, run twice:
//                       as is, then with SIMD_TEST_HIGH_REGISTERS=1 (zmm16-zmm31).
//                       Skipped when SIMD::CPU.features lacks AVX512.
//   spec:FILE[,FILE]    those spec files, debug build
//   suite               the whole suite, debug build, SIMD_SKIP_COMPILE_PROBES=1
//   checkpoint          tools/verify_checkpoint.mjs, every gate (x86-64 only)
//   checkpoint:NAMES    only those gates, in its --only syntax, e.g.
//                       checkpoint:guards:*,release (see its --list)
//
// --env applies to every check, e.g. --env SIMD_DISABLE_FEATURES=avx512.
// The report is OUT/report.md and is also printed between BEGIN/END markers;
// full logs are in OUT/logs. Exit status: 0 every check passed, 1 a check
// failed, 2 blocked (bad usage, no crystal, or nothing ran).
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {spawn, spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const usage =
  'Usage: node tools/remote_check.mjs [--out DIR] [--timeout-min N] [--env KEY=VALUE]... CHECK...\n' +
  '       node tools/remote_check.mjs --list\n' +
  'Checks: avx512 | spec:FILE[,FILE] | suite | checkpoint | checkpoint:NAMES';

const avx512Specs = () =>
  fs
    .readdirSync(path.join(root, 'spec'))
    .filter(f => f.endsWith('_spec.cr') && /avx512/i.test(fs.readFileSync(path.join(root, 'spec', f), 'utf8')))
    .sort()
    .map(f => 'spec/' + f);

// ---- arguments -------------------------------------------------------------
const args = process.argv.slice(2);
let out = null;
let timeoutMin = 60;
const extraEnv = {};
const checks = [];
for (let i = 0; i < args.length; i++) {
  const a = args[i];
  if (a === '--out' && args[i + 1]) out = path.resolve(args[++i]);
  else if (a === '--timeout-min' && args[i + 1]) timeoutMin = Number(args[++i]);
  else if (a === '--env' && args[i + 1] && args[i + 1].includes('=')) {
    const kv = args[++i];
    extraEnv[kv.slice(0, kv.indexOf('='))] = kv.slice(kv.indexOf('=') + 1);
  } else if (a === '--list') {
    console.log(usage + '\n\navx512 runs these specs:\n' + avx512Specs().map(f => '  ' + f).join('\n'));
    process.exit(0);
  } else if (/^(avx512|suite|checkpoint(:.+)?|spec:.+)$/.test(a)) checks.push(a);
  else {
    console.error(`Unknown argument: ${a}\n${usage}`);
    process.exit(2);
  }
}
if (!checks.length || !Number.isFinite(timeoutMin) || timeoutMin <= 0) {
  console.error(usage);
  process.exit(2);
}
out ??= fs.mkdtempSync(path.join(os.tmpdir(), 'simd-remote-check-'));
// OUT is emptied first, so it must be new, empty, or an earlier run's output.
const ownOutput = ['report.md', 'logs', 'checkpoint'];
if (fs.existsSync(out) && !fs.readdirSync(out).every(e => ownOutput.includes(e))) {
  console.error(`--out ${out} holds files this tool did not write; pick a new or empty directory`);
  process.exit(2);
}
fs.rmSync(out, {recursive: true, force: true});
fs.mkdirSync(path.join(out, 'logs'), {recursive: true});

// ---- helpers ---------------------------------------------------------------
const sh = (bin, argv) => {
  const r = spawnSync(bin, argv, {cwd: root, encoding: 'utf8'});
  return r.error || r.status !== 0 ? null : r.stdout.trim();
};

let current = null;
for (const signal of ['SIGINT', 'SIGTERM']) {
  process.on(signal, () => {
    if (current) {
      try {
        process.kill(-current.pid, 'SIGKILL');
      } catch {}
    }
    process.exit(1);
  });
}

// Runs one command with its output in `log`; resolves {code, timedOut, text}.
function run(bin, argv, env, log) {
  return new Promise(resolve => {
    const envText = Object.entries(env).map(([k, v]) => `${k}=${v} `).join('');
    fs.appendFileSync(log, `\n$ ${envText}${bin} ${argv.join(' ')}\n`);
    const offset = fs.statSync(log).size;
    const fd = fs.openSync(log, 'a');
    const p = spawn(bin, argv, {cwd: root, env: {...process.env, ...env}, stdio: ['ignore', fd, fd], detached: true});
    current = p;
    let timedOut = false;
    const timer = setTimeout(() => {
      timedOut = true;
      try {
        process.kill(-p.pid, 'SIGKILL');
      } catch {}
    }, timeoutMin * 60000);
    const done = code => {
      clearTimeout(timer);
      current = null;
      fs.closeSync(fd);
      resolve({code, timedOut, text: fs.readFileSync(log).subarray(offset).toString('utf8')});
    };
    p.once('error', e => {
      fs.appendFileSync(log, String(e) + '\n');
      done(null);
    });
    p.once('exit', code => done(code));
  });
}

// The part of a log worth pasting: a spec run's Failures section without
// standard-library backtrace frames, or else the tail (a build error).
function excerpt(text, max = 80) {
  const noise = /(\/share\/crystal\/src\/|\/usr\/lib\/|libc\.so|in '_start'|in '__libc_start_main'|in '\?\?')/;
  let lines = text.split(/\r?\n/).filter(l => !(/^\s*# /.test(l) && noise.test(l)));
  lines = lines.filter(l => !/^[.FE*]{10,}$/.test(l.trim()));
  const i = lines.findIndex(l => /^Failures:/.test(l));
  lines = i >= 0 ? lines.slice(i) : lines.filter(l => l.trim()).slice(-40);
  if (lines.length > max) lines = [...lines.slice(0, max - 6), `... ${lines.length - max + 2} lines omitted (see the log) ...`, ...lines.slice(-4)];
  return lines.join('\n').trim();
}

const specSummary = text => (text.match(/\d+ examples, \d+ failures, \d+ errors, \d+ pending/g) || []).pop() || null;
const specOk = r => r.code === 0 && / 0 failures, 0 errors/.test(specSummary(r.text) || '');

// ---- environment -----------------------------------------------------------
const report = [];
const results = [];
const notes = [];
const commit = sh('git', ['rev-parse', 'HEAD']) || '(not a git checkout)';
const branch = sh('git', ['rev-parse', '--abbrev-ref', 'HEAD']) || '?';
const dirty = sh('git', ['status', '--porcelain', '--untracked-files=no']);
const crystalVersion = sh('crystal', ['--version']);
let cpuModel = os.cpus()[0]?.model?.trim() || '?';
let osAvx512 = null;
if (process.platform === 'linux' && fs.existsSync('/proc/cpuinfo')) {
  const info = fs.readFileSync('/proc/cpuinfo', 'utf8');
  const flags = (info.match(/^flags\s*:\s*(.*)$/m) || [, ''])[1].split(/\s+/);
  osAvx512 = flags.filter(f => f.startsWith('avx512')).join(' ') || 'none';
} else if (process.platform === 'darwin') {
  cpuModel = sh('sysctl', ['-n', 'machdep.cpu.brand_string']) || cpuModel;
  osAvx512 = sh('sysctl', ['-n', 'hw.optional.avx512f']) === '1' ? 'avx512f' : 'none';
}
let features = null;
if (crystalVersion) {
  const f = path.join(out, 'logs', 'features.log');
  fs.writeFileSync(f, '');
  const r = await run('crystal', ['eval', 'require "./src/simd/core"; puts SIMD::CPU.features'], {}, f);
  features = r.code === 0 ? r.text.trim().split(/\r?\n/).pop() : `(failed: see logs/features.log)`;
}
const hasAvx512 = !!features && features.split(/\s*\|\s*/).includes('AVX512');

report.push(
  '# SIMD.cr remote check',
  '',
  `- command: node tools/remote_check.mjs ${args.join(' ')}`,
  `- commit: ${commit} (${branch})${dirty ? ', with uncommitted changes' : ''}`,
  `- host: ${process.platform} ${os.arch()} ${os.release()}; ${os.cpus().length} CPUs, ${(os.totalmem() / 2 ** 30).toFixed(1)} GiB`,
  `- cpu: ${cpuModel}`,
  `- os-reported avx512: ${osAvx512 ?? 'unknown on this OS'}`,
  `- crystal: ${crystalVersion ? crystalVersion.split(/\r?\n/).filter(l => l.trim()).slice(0, 2).join('; ') : 'NOT FOUND'}`,
  `- node: ${process.version}`,
  `- SIMD::CPU.features: ${features ?? 'n/a'}`,
  ...(Object.keys(extraEnv).length ? [`- extra env: ${Object.entries(extraEnv).map(([k, v]) => `${k}=${v}`).join(' ')}`] : []),
  ''
);

// ---- checks ----------------------------------------------------------------
const specArgs = ['spec', '--warnings', 'all', '--error-on-warnings'];

async function specCheck(name, files, env = {}) {
  const log = path.join(out, 'logs', name.replace(/[^\w.-]+/g, '_') + '.log');
  fs.writeFileSync(log, '');
  const started = Date.now();
  const r = await run('crystal', [...specArgs, ...files], {...extraEnv, ...env}, log);
  const ok = specOk(r);
  results.push({
    name,
    status: ok ? 'PASS' : 'FAIL',
    seconds: (Date.now() - started) / 1000,
    detail: r.timedOut ? `timed out after ${timeoutMin} min` : specSummary(r.text) || `exit ${r.code}, no spec summary`,
    excerpt: ok ? null : excerpt(r.text),
    log: path.relative(out, log),
  });
}

async function checkpointCheck(name, only) {
  const log = path.join(out, 'logs', name.replace(/[^\w.-]+/g, '_') + '.log');
  fs.writeFileSync(log, '');
  const dir = path.join(out, 'checkpoint');
  const started = Date.now();
  const r = await run('node', ['tools/verify_checkpoint.mjs', '--out', dir, ...(only ? ['--only', only] : [])], extraEnv, log);
  const failed = [...r.text.matchAll(/^FAIL (\S+)/gm)].map(m => m[1]);
  const excerpts = failed.map(step => {
    const stepLog = path.join(dir, 'logs', step.replace(/[^\w.-]+/g, '_') + '.log');
    const text = fs.existsSync(stepLog) ? fs.readFileSync(stepLog, 'utf8') : '';
    return `[${step}]\n${excerpt(text, 50)}`;
  });
  const ok = r.code === 0;
  results.push({
    name,
    status: ok ? 'PASS' : 'FAIL',
    seconds: (Date.now() - started) / 1000,
    detail: r.timedOut
      ? `timed out after ${timeoutMin} min`
      : (r.text.match(/CHECKPOINT VERIFICATION .*/) || [`exit ${r.code}`])[0] + (failed.length ? `; failed: ${failed.join(', ')}` : ''),
    excerpt: ok ? null : excerpts.join('\n\n') || excerpt(r.text),
    log: path.relative(out, log),
  });
}

if (!crystalVersion) {
  notes.push('BLOCKED: `crystal` is not on PATH. Install it (Linux: `curl -fsSL https://crystal-lang.org/install.sh | sudo bash`, or the x86_64-bundled tarball from https://crystal-lang.org/install/ without root) and run again.');
} else {
  for (const c of checks) {
    if (c === 'avx512') {
      if (!hasAvx512) {
        results.push({name: 'avx512', status: 'SKIP', seconds: 0, detail: 'SIMD::CPU.features has no AVX512: this host cannot execute AVX-512 kernels'});
        continue;
      }
      const files = avx512Specs();
      await specCheck('avx512', files);
      await specCheck('avx512:high-registers', files, {SIMD_TEST_HIGH_REGISTERS: '1'});
    } else if (c === 'suite') {
      await specCheck('suite', [], {SIMD_SKIP_COMPILE_PROBES: '1'});
    } else if (c.startsWith('spec:')) {
      const files = c.slice(5).split(',').filter(Boolean);
      const missing = files.filter(f => !fs.existsSync(path.resolve(root, f)));
      if (missing.length) results.push({name: c, status: 'FAIL', seconds: 0, detail: `no such file: ${missing.join(', ')}`});
      else await specCheck(c, files);
    } else if (c.startsWith('checkpoint')) {
      if (os.arch() !== 'x64') results.push({name: c, status: 'SKIP', seconds: 0, detail: 'verify_checkpoint.mjs runs only on x86-64'});
      else await checkpointCheck(c, c.includes(':') ? c.slice(c.indexOf(':') + 1) : null);
    }
  }
}

// ---- report ----------------------------------------------------------------
const failed = results.filter(r => r.status === 'FAIL');
const passed = results.filter(r => r.status === 'PASS');
report.push('| check | result | time | detail |', '| --- | --- | ---: | --- |');
for (const r of results) report.push(`| ${r.name} | ${r.status} | ${r.seconds.toFixed(0)} s | ${r.detail} |`);
report.push('');
for (const n of notes) report.push(n, '');
for (const r of failed.filter(r => r.excerpt)) report.push(`## ${r.name} (${r.log})`, '', '```', r.excerpt, '```', '');
const verdict = !crystalVersion || !passed.length && !failed.length
  ? 'BLOCKED'
  : failed.length
    ? `FAIL (${failed.map(r => r.name).join(', ')})`
    : 'PASS';
report.push(`RESULT: ${verdict}; ${passed.length} passed, ${failed.length} failed, ${results.length - passed.length - failed.length} skipped`);

const text = report.join('\n') + '\n';
fs.writeFileSync(path.join(out, 'report.md'), text);
console.log('=== BEGIN SIMD.cr REMOTE REPORT ===\n' + text + '=== END SIMD.cr REMOTE REPORT ===');
console.log(`(report: ${path.join(out, 'report.md')}; logs: ${path.join(out, 'logs')})`);
process.exitCode = verdict === 'PASS' ? 0 : verdict === 'BLOCKED' ? 2 : 1;
