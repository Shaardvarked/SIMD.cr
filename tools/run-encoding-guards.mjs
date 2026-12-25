// Protected-page guard runner for CLMUL/GFNI, UTF-8, Base64 and JSON Stage-1,
// with must-fault negative controls and full 10-mask SIMD_DISABLE_FEATURES tier matrix.
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {spawnSync} from 'node:child_process';
import {guardCommand} from './guard-execution.mjs';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const args = process.argv.slice(2);
if (args.some(a => a !== '--release')) {
  throw Error('usage: node tools/run-encoding-guards.mjs [--release]');
}
const baseTmp = process.env.TMPDIR || os.tmpdir();
const out = path.resolve(process.env.ENCODING_GUARDS_OUT || path.join(baseTmp, 'simd-encoding-guards'));
fs.mkdirSync(out, {recursive: true});

const evidence = {
  schema: 1,
  status: 'running',
  mode: args.includes('--release') ? 'release' : 'debug',
  must_fault: null,
  masks: [],
};
const save = () => fs.writeFileSync(path.join(out, 'results.json'), JSON.stringify(evidence, null, 2) + '\n');
const run = (label, exe, argv, env = {}) => {
  const r = spawnSync(exe, argv, {
    cwd: root,
    encoding: 'utf8',
    env: {...process.env, ...env},
    timeout: 300000,
    maxBuffer: 8 * 1024 * 1024,
  });
  fs.writeFileSync(path.join(out, `${label}.log`), (r.stdout || '') + (r.stderr || ''));
  return r;
};

try {
  const binary = path.join(out, 'guards');
  const buildArgs = [
    'build',
    ...(args.includes('--release') ? ['--release'] : []),
    '--mcpu', 'x86-64',
    '--warnings', 'all',
    '--error-on-warnings',
    'tools/encoding-guard-pages.cr',
    '-o', binary,
  ];
  const build = run('build', 'crystal', buildArgs);
  if (build.error || build.signal || build.status !== 0) {
    throw Error('build failed: ' + String(build.stderr || build.error?.message || '').slice(-1600));
  }

  evidence.must_fault = {};
  for (const flag of ['--negative-read', '--negative-left', '--negative-write']) {
    const label = 'negative-control' + flag.replace('--negative', '');
    const neg = run(label, ...guardCommand(binary, [flag]));
    if (neg.error || !(neg.signal === 'SIGSEGV' || (neg.status === 11 && /signal 11/.test(neg.stderr || '')))) {
      throw Error(`missing SIGSEGV negative control (${flag}): ` + (neg.stderr || neg.error || neg.signal || ''));
    }
    evidence.must_fault[flag] = 'SIGSEGV';
    console.log(`${label}: SIGSEGV (confirmed)`);
  }
  save();

  const masks = [
    '',
    'vpclmulqdq,gfni',
    'avx512vbmi',
    'avx512',
    'pclmulqdq,gfni',
    'avx2',
    'ssse3',
    'avx2,ssse3',
    'pclmulqdq,avx2,gfni',
    'all',
  ];
  for (const mask of masks) {
    const label = 'feature-' + (mask ? mask.replaceAll(',', '-') : 'unmasked');
    const result = run(label, ...guardCommand(binary, []), {SIMD_DISABLE_FEATURES: mask});
    const match = /ENCODING GUARD PASS: (\d+) protected-memory assertions/.exec(result.stdout || '');
    if (result.error || result.signal || result.status !== 0 || !match || Number(match[1]) < 1000) {
      throw Error(label + ' failed: ' + (result.stderr || result.stdout || result.error || '').slice(-1500));
    }
    evidence.masks.push({mask: mask || '(unmasked)', assertions: Number(match[1])});
    save();
    console.log(`${label}: ${match[1]} guarded assertions`);
  }

  evidence.status = 'pass';
  save();
  console.log('ENCODING GUARD PASS');
} catch (err) {
  evidence.status = 'failed';
  evidence.error = String(err);
  save();
  throw err;
}
