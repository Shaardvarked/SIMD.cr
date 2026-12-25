// Which commit a source tree holds, for tools/remote-check.mjs and
// tools/verify-checkpoint.mjs. In a git checkout of its own, git says. In a
// tree unpacked from `git archive` (a zip bundle for a remote machine), there
// is no .git, but export-subst in .gitattributes makes the archive replace the
// placeholder in STAMP with the commit hash.
import fs from 'node:fs';
import {spawnSync} from 'node:child_process';

const STAMP = '$Format:%H$';

// {commit, branch, dirty, from}: from is 'git', 'archive' or null (unknown).
// branch and dirty are null when git is not the source.
// dirty covers staged and unstaged changes to tracked files only.
export function sourceCommit(root) {
  const git = argv => {
    const r = spawnSync('git', argv, {cwd: root, encoding: 'utf8'});
    return r.error || r.status !== 0 ? null : r.stdout.trim();
  };
  // A tree unpacked inside some other checkout must not report that
  // checkout's HEAD.
  const top = git(['rev-parse', '--show-toplevel']);
  if (top && fs.realpathSync(top) === fs.realpathSync(root)) {
    return {
      commit: git(['rev-parse', 'HEAD']),
      branch: git(['rev-parse', '--abbrev-ref', 'HEAD']),
      dirty: !!git(['status', '--porcelain', '--untracked-files=no']),
      from: 'git',
    };
  }
  if (/^[0-9a-f]{40,64}$/.test(STAMP)) return {commit: STAMP, branch: null, dirty: null, from: 'archive'};
  return {commit: null, branch: null, dirty: null, from: null};
}

// One line for a report.
export function describeCommit(s) {
  if (s.from === 'git') return `${s.commit} (${s.branch})${s.dirty ? ', with uncommitted changes' : ''}`;
  if (s.from === 'archive') return `${s.commit} (from git archive: local edits are not detectable)`;
  return 'unknown (neither a git checkout nor a git archive)';
}
