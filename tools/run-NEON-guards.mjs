// Linux/AArch64-only guarded-memory runner. Never used as cross evidence.
// SIMD_GUARD_EXEC (tools/guard-execution.mjs) runs the guard binary, not its
// build, under a command: CI's `sve` job sets `qemu-aarch64 -cpu max,...` to
// run it at SVE vector lengths the runner lacks (docs/PLAN.md D12).
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {guardCommand} from './guard-execution.mjs';
const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..');
if(os.arch()!=='arm64'||os.platform()!=='linux')throw Error('NEON native guards NOT RUN: Linux AArch64 execution required');
const out=path.resolve(process.env.SIMD_NEON_GUARDS_OUT||path.join(os.tmpdir(),'simd-neon-guards'));
fs.mkdirSync(out,{recursive:true});
const exe=path.join(out,'NEON-guard-pages');
const records=[];
function invoke(label,cmd,args,extraEnv={}){
 const r=spawnSync(cmd,args,{cwd:root,encoding:'utf8',maxBuffer:8*1024*1024,timeout:240000,env:{...process.env,...extraEnv}});
 fs.writeFileSync(path.join(out,label+'.log'),(r.stdout||'')+(r.stderr||''));
 const info={label,command:[cmd,...args],exit:r.status,signal:r.signal,error:r.error?.message||null};records.push(info);return {r,info};
}
let q=invoke('build','crystal',['build','--release','--warnings','all','--error-on-warnings','tools/NEON-guard-pages.cr','-o',exe]);
if(q.r.status!==0||q.r.error||q.r.signal)throw Error('NEON native guard build failed');
q=invoke('must-fault',...guardCommand(exe,['--negative-read']));
const fault=q.r.signal==='SIGSEGV'||(q.r.status===11&&/Invalid memory access \(signal 11\)/.test(q.r.stderr||''));
if(!fault||q.r.error)throw Error('NEON must-fault control did not fault as expected');
q.info.intentional_fault=true;
// Masking `i8mm` leaves DotProd available on CPUs that support it. This lets
// eligible SIMD::Quantization `UInt8 x Int8` calls use biased `sdot` kernels.
// `sve2` masks SVE2 and `sve` masks both SVE and SVE2. Without SVE these
// masks repeat the unmasked run.
for(const mask of ['', 'i8mm', 'sve2', 'sve', 'neon']){
 const label='conformance-'+(mask||'all');q=invoke(label,...guardCommand(exe,[]),{SIMD_DISABLE_FEATURES:mask});
 const match=/NEON GUARD PASS: (\d+) protected memory assertions/.exec(q.r.stdout||'');
 if(q.r.status!==0||q.r.error||q.r.signal||!match||Number(match[1])===0)throw Error('NEON protected memory native run failed: '+label);
 q.info.checks=Number(match[1]);q.info.feature_mask=mask;
 // Record the CPU features available under this mask.
 const ext=/dotprod=(true|false) i8mm=(true|false)/.exec(q.r.stdout||'');
 q.info.dotprod=ext?.[1]==='true';q.info.i8mm=ext?.[2]==='true';
}
fs.writeFileSync(path.join(out,'results.json'),JSON.stringify({status:'pass',platform:process.platform,arch:process.arch,records},null,2)+'\n');
console.log('NEON GUARD PASS: Linux ARM64 with confirmed fault control and NEON suppression');
