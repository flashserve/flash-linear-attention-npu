'use strict';

const auth = require('./npu_ci_authorization.js');

function requireSupportedBranch(name) {
  if (name === 'main') return;
  const match = /^v?(\d+)\.(\d+)\.(\d+)$/.exec(name || '');
  if (!match) throw new Error('目标分支须为 main 或 26.10.0 及以上版本分支。');
  const [major, minor] = match.slice(1).map(Number);
  if (major < 26 || (major === 26 && minor < 10)) {
    throw new Error('目标分支须为 main 或 26.10.0 及以上版本分支。');
  }
}

async function readPr({ github, context, number }) {
  const { data: pr } = await github.rest.pulls.get({ ...context.repo, pull_number: number });
  auth.requireOpenPullRequest(pr);
  requireSupportedBranch(pr.base.ref);
  return pr;
}

async function resolve({ github, context, source, targetBranch, prNumber, harnessSha }) {
  if (source === 'package') return { source, sha: harnessSha, harness_sha: harnessSha };
  if (source === 'branch') {
    requireSupportedBranch(targetBranch);
    const { data: branch } = await github.rest.repos.getBranch({ ...context.repo, branch: targetBranch });
    if (branch.name !== targetBranch) throw new Error('请输入完整分支名。');
    return { source, sha: branch.commit.sha, base_ref: branch.name, harness_sha: harnessSha };
  }
  if (source !== 'pr' || !/^[1-9][0-9]*$/.test(prNumber || '')) {
    throw new Error('PR 模式需要正整数 pr_number。');
  }
  const number = Number(prNumber);
  const pr = await readPr({ github, context, number });
  const { data: branch } = await github.rest.repos.getBranch({ ...context.repo, branch: pr.base.ref });
  const { data: merge } = await github.rest.repos.getCommit({
    ...context.repo, ref: `refs/pull/${number}/merge`,
  });
  if (merge.parents.length !== 2 || merge.parents[0].sha !== branch.commit.sha || merge.parents[1].sha !== pr.head.sha) {
    throw new Error('PR 合并快照尚未更新或存在冲突，请在 GitHub 更新合并结果后重新触发。');
  }
  return { source, pr_number: number, base_ref: pr.base.ref, base_sha: branch.commit.sha,
    head_sha: pr.head.sha, sha: merge.sha, harness_sha: harnessSha };
}

async function validate({ github, context, target }) {
  if (target.source !== 'pr') return;
  const pr = await readPr({ github, context, number: target.pr_number });
  // New commits on the same target branch do not invalidate this snapshot.
  if (pr.head.sha !== target.head_sha || pr.base.ref !== target.base_ref) {
    throw new Error('PR head 或目标分支名称在模型回归期间已变化，请重新运行。');
  }
}

module.exports = { requireSupportedBranch, resolve, validate };
