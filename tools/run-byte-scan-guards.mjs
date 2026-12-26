// Standalone native guard-page probe, including a must-fault negative control (--negative-read).
// Does not run in the main spec process, so a memory fault is isolated.
import { spawnSync } from 'node:child_process';
import { guardCommand } from './guard-execution.mjs';
import { mkdirSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const buildDir = process.env.SIMD_BYTE_SCAN_GUARDS_BUILD || path.join(os.tmpdir(), 'crystal-simd-byte-scan-guards');
mkdirSync(buildDir, {recursive: true});
const bin = path.join(buildDir, 'byte-scan-guard-pages');
const mode = process.argv[2] || '--release';
if (!['--release','--debug'].includes(mode) || process.argv.length > 3) throw Error('Usage: node tools/run-byte-scan-guards.mjs [--release|--debug]');
const flags = mode === '--release' ? ['--release'] : [];
const build = spawnSync('crystal', ['build', ...flags, '--mcpu', 'x86-64', '--warnings', 'all', '--error-on-warnings', '-o', bin, 'tools/byte-scan-guard-pages.cr'], {cwd:root,stdio:'inherit'});
if (build.error || build.status !== 0) throw Error(`guard probe build failure: ${build.error || build.status}`);
const negative = spawnSync(...guardCommand(bin, ['--negative-read']), {cwd:root, encoding:'utf8'});
// Crystal installs its own SIGSEGV handler and can turn signal 11 into exit 11.
// Require either a real SIGSEGV or that exact handler exit plus its diagnosis.
const faulted = negative.signal === 'SIGSEGV' || (negative.status === 11 && /Invalid memory access \(signal 11\)/.test(negative.stderr || ''));
if (negative.error || !faulted || (negative.stderr || '').includes('guard page incorrectly readable')) throw Error(`negative guard control did not fault: ${negative.error || negative.status}, ${negative.signal}, ${negative.stderr}`);
console.log('BYTE SCAN NEGATIVE GUARD PASS: protected page faulted (SIGSEGV / Crystal exit 11)');
for (const mask of ['', 'popcnt', 'ssse3', 'sse41', 'ssse3,sse41', 'avx2', 'sse2', 'popcnt,avx2', 'vpmaskmov']) {
  const run = spawnSync(...guardCommand(bin, []), {cwd:root,encoding:'utf8',maxBuffer:4*1024*1024,env:{...process.env,SIMD_DISABLE_FEATURES:mask}});
  if (run.error || run.status !== 0 || !/^BYTE SCAN GUARD PASS: \d+ assertions/m.test(run.stdout || '')) throw Error(`positive guard probe failed (mask=${mask}): ${run.error || run.status}, ${run.signal}, ${run.stderr || run.stdout}`);
  console.log(`mask=${mask || '(none)'}: ${run.stdout.trim()}`);
}
