"use strict";

const CODEOWNERS_PATH = '.github/CODEOWNERS';
const STATUS_CONTEXT = 'Code Owner Approval / 2 designated reviewers';
const REQUIRED_APPROVALS = 2;
const REVIEW_TARGETS = new Set(['main', 'v26.11.0', 'v26.12.0']);
const REVIEW_MARKER = /^<!-- fla-review:(?:main|v26\.11\.0|v26\.12\.0):[0-9a-f]{40} -->/;
const EXPECTED_CODEOWNERS = Object.freeze([
  'weinachuan',
  'weiwei-612',
  'chen-linxin',
  'Ensley0304',
  'zhangshuolei-hfut',
]);

function normalizeLogin(login) {
  return typeof login === 'string' ? login.trim().toLowerCase() : '';
}

function parseCodeowners(text) {
  if (typeof text !== 'string' || !text.trim()) {
    throw new Error(`${CODEOWNERS_PATH} 为空，无法确定 Code Owner 审批名单。`);
  }

  let globalOwners = null;
  const allOwners = new Map();
  for (const [index, rawLine] of text.split(/\r?\n/).entries()) {
    const line = rawLine.replace(/\s+#.*$/, '').trim();
    if (!line || line.startsWith('#')) continue;

    const parts = line.split(/\s+/);
    if (parts.length < 2) {
      throw new Error(`${CODEOWNERS_PATH}:${index + 1} 没有 Code Owner。`);
    }
    const pattern = parts[0];
    const owners = parts.slice(1);
    const lineOwners = [];
    for (const ownerToken of owners) {
      if (!/^@[A-Za-z0-9][A-Za-z0-9-]*$/.test(ownerToken)) {
        throw new Error(`${CODEOWNERS_PATH}:${index + 1} 包含非用户形式的 Code Owner：${ownerToken}。`);
      }
      const login = ownerToken.slice(1);
      const normalized = normalizeLogin(login);
      lineOwners.push(login);
      if (!allOwners.has(normalized)) allOwners.set(normalized, login);
    }
    if (pattern === '*') globalOwners = lineOwners;
  }

  if (!globalOwners || !globalOwners.length) {
    throw new Error(`${CODEOWNERS_PATH} 缺少有效的全仓 '*' Code Owner 规则。`);
  }

  const expected = new Set(EXPECTED_CODEOWNERS.map(normalizeLogin));
  const actualGlobal = new Set(globalOwners.map(normalizeLogin));
  if (actualGlobal.size !== expected.size || [...expected].some((login) => !actualGlobal.has(login))) {
    throw new Error(`全仓 Code Owner 必须且只能是：${EXPECTED_CODEOWNERS.join('、')}。`);
  }
  if (allOwners.size !== expected.size || [...allOwners.keys()].some((login) => !expected.has(login))) {
    throw new Error('所有路径级 Code Owner 都必须属于指定用户，不能引入其他账号或团队。');
  }
  return [...EXPECTED_CODEOWNERS];
}

function computeActiveApprovals(reviews, allowedOwners) {
  if (!Array.isArray(reviews)) throw new Error('reviews 必须是数组。');
  const allowed = new Set(allowedOwners.map(normalizeLogin));
  const states = new Map();
  const ordered = reviews
    .map((review, index) => ({ review, index }))
    .sort((left, right) => {
      const leftTime = Date.parse(left.review.submitted_at || left.review.submittedAt || '') || 0;
      const rightTime = Date.parse(right.review.submitted_at || right.review.submittedAt || '') || 0;
      return leftTime - rightTime || left.index - right.index;
    });

  for (const { review } of ordered) {
    const login = normalizeLogin(review.user?.login || review.author?.login);
    if (!allowed.has(login)) continue;
    const state = String(review.state || '').toUpperCase();
    if (state === 'APPROVED') {
      states.set(login, true);
    } else if (state === 'CHANGES_REQUESTED' || state === 'DISMISSED') {
      states.set(login, false);
    }
  }
  return allowedOwners.filter((login) => states.get(normalizeLogin(login)) === true);
}

function getTargetBranchRef(pr) {
  const ref = pr?.base?.ref;
  if (typeof ref !== 'string' || !ref.trim()) {
    throw new Error('无法确定 PR 当前目标分支，不能读取 CODEOWNERS。');
  }
  return ref;
}

function parsePullNumber(value) {
  const text = String(value ?? '').trim();
  if (!/^[1-9][0-9]*$/.test(text) || !Number.isSafeInteger(Number(text))) {
    throw new Error('PR 编号必须是合法的正整数。');
  }
  return Number(text);
}

function truncateDescription(value) {
  return String(value).replace(/\s+/g, ' ').trim().slice(0, 140);
}

async function setStatus({ github, context, core, sha, prUrl, state, description }) {
  await github.rest.repos.createCommitStatus({
    ...context.repo,
    sha,
    state,
    context: STATUS_CONTEXT,
    description: truncateDescription(description),
    target_url: prUrl,
  });
  core.info(`${STATUS_CONTEXT}: ${state} - ${description}`);
}

// Only trust the bot's review, never the author or text of a reply in a thread.
// Include earlier commits: a push or an outdated diff is not a resolution.
function operatorReviews(reviews) {
  const expected = new Map();
  for (const review of reviews) {
    if (review.user?.login !== 'github-actions[bot]' || !REVIEW_MARKER.test(review.body)) continue;
    const count = review.body.match(/<!-- fla-threads:(\d+) -->/) || review.body.match(/AI 行评 (\d+) 条/);
    if (!count || !review.node_id) throw new Error('DeepSeek 检视记录不完整，无法核对行评。');
    if (Number(count[1])) expected.set(review.node_id, Number(count[1]));
  }
  return expected;
}

function isConfirmed(thread, owners) {
  return thread.isResolved === true && owners.has(normalizeLogin(thread.resolvedBy?.login));
}

function resolutionMessage(blocked) {
  return blocked ? `DeepSeek 有 ${blocked} 条行评须由目标分支 Code Owner 点「已解决」。他人已解决的请先重新打开。` : '';
}

async function checkThreads({ github, context, pr, reviews, allowedOwners }) {
  if (!REVIEW_TARGETS.has(pr.base.ref)) return '';
  const expected = operatorReviews(reviews);
  if (!expected.size) return '';
  const owners = new Set(allowedOwners.map(normalizeLogin));
  let blocked = 0;
  let cursor = null;
  do {
    const { repository } = await github.graphql(`
      query($owner: String!, $repo: String!, $number: Int!, $cursor: String) {
        repository(owner: $owner, name: $repo) {
          pullRequest(number: $number) {
            headRefOid baseRefName
            reviewThreads(first: 100, after: $cursor) {
              nodes {
                isResolved resolvedBy { login }
                comments(first: 1) { nodes { pullRequestReview { id } } }
              }
              pageInfo { hasNextPage endCursor }
            }
          }
        }
      }`, { ...context.repo, number: pr.number, cursor });
    const pull = repository.pullRequest;
    if (pull.headRefOid !== pr.head.sha || pull.baseRefName !== pr.base.ref) {
      throw new Error('核对 DeepSeek 行评时 PR 已变化，请重新检查。');
    }
    const { nodes, pageInfo } = pull.reviewThreads;
    for (const thread of nodes) {
      const id = thread.comments.nodes[0]?.pullRequestReview?.id;
      if (!expected.has(id)) continue;
      expected.set(id, expected.get(id) - 1);
      if (!isConfirmed(thread, owners)) blocked++;
    }
    if (pageInfo.hasNextPage && !pageInfo.endCursor) throw new Error('DeepSeek 行评分页信息不完整。');
    cursor = pageInfo.hasNextPage ? pageInfo.endCursor : null;
  } while (cursor);
  if ([...expected.values()].some(count => count !== 0)) {
    throw new Error('DeepSeek 行评数量不符，无法确认所有讨论均已解决。');
  }
  return resolutionMessage(blocked);
}

async function listReviews(github, context, number) {
  return github.paginate(github.rest.pulls.listReviews, {
    ...context.repo, pull_number: number, per_page: 100,
  });
}

async function evaluatePullRequest({ github, context, core, pullNumber, previous, ciPr }) {
  const pr = ciPr || (await github.rest.pulls.get({
    ...context.repo,
    pull_number: pullNumber,
  })).data;
  if (pr.state !== 'open' || pr.merged || pr.merged_at) {
    if (ciPr) throw new Error('PR 已关闭，拒绝启动 NPU CI。');
    core.info(`PR #${pr.number} 已关闭或合入，跳过状态写入。`);
    return;
  }

  try {
    const reviews = await listReviews(github, context, pr.number);
    if (ciPr && !operatorReviews(reviews).size) return '';
    const { data: codeownersFile } = await github.rest.repos.getContent({
      ...context.repo,
      path: CODEOWNERS_PATH,
      // PR base.sha can remain at the original merge base for long-lived PRs.
      // Read the current target branch so workflow/CODEOWNERS upgrades apply.
      ref: getTargetBranchRef(pr),
    });
    if (!codeownersFile || Array.isArray(codeownersFile) ||
        codeownersFile.type !== 'file' || !codeownersFile.content) {
      throw new Error(`${CODEOWNERS_PATH} 不是目标分支中的可读取文件。`);
    }
    const codeownersText = Buffer.from(
      codeownersFile.content,
      codeownersFile.encoding || 'base64',
    ).toString('utf8');
    const allowedOwners = parseCodeowners(codeownersText);

    const approvedOwners = computeActiveApprovals(reviews, allowedOwners);
    const blocked = await checkThreads({ github, context, pr, reviews, allowedOwners });

    const { data: current } = await github.rest.pulls.get({
      ...context.repo,
      pull_number: pr.number,
    });
    if (current.head.sha !== pr.head.sha || current.base.sha !== pr.base.sha ||
        current.base.ref !== pr.base.ref || current.state !== 'open' ||
        (ciPr && current.draft)) {
      if (ciPr) throw new Error('PR 状态已变化，拒绝启动 NPU CI。');
      core.info(`PR #${pr.number} 在检查过程中更新，等待新事件重新计算。`);
      return;
    }

    let state;
    let description;
    if (blocked) {
      state = 'pending';
      description = blocked;
    } else if (current.draft) {
      state = 'pending';
      description = '草稿 PR 不计入门禁；两名指定 Code Owner approval 后通过。';
    } else if (approvedOwners.length >= REQUIRED_APPROVALS) {
      state = 'success';
      description = `已获得 ${approvedOwners.length} 名指定 Code Owner approval。`;
    } else {
      state = 'pending';
      description = `指定 Code Owner approval ${approvedOwners.length}/${REQUIRED_APPROVALS}；其他账号 approval 不计入。`;
    }
    if (previous?.state !== state.toUpperCase() || previous.description !== description) {
      await setStatus({
        github, context, core, sha: current.head.sha, prUrl: current.html_url, state, description,
      });
    }
    return blocked;
  } catch (error) {
    const description = truncateDescription(`审批策略检查失败：${error.message}`);
    if (previous?.state === 'FAILURE' && previous.description === description) throw error;
    try {
      await setStatus({
        github,
        context,
        core,
        sha: pr.head.sha,
        prUrl: pr.html_url,
        state: 'failure',
        description,
      });
    } catch (statusError) {
      core.warning(`无法写入 Code Owner approval 失败状态：${statusError.message}`);
    }
    throw error;
  }
}

// Starting NPU CI does not require two approvals. Only operator discussions
// block execution. Recompute the required merge status from the same snapshot.
async function requireResolved({ github, context, core, pr }) {
  if (!REVIEW_TARGETS.has(pr.base.ref)) return false;
  const blocked = await evaluatePullRequest({ github, context, core, ciPr: pr });
  if (blocked) throw new Error(blocked);
  return true;
}

function getPushTargetBranch(context) {
  const ref = context.ref;
  if (typeof ref !== 'string' || !ref.startsWith('refs/heads/')) {
    throw new Error('无法确定 push 事件的目标分支，不能重新计算已有 PR。');
  }
  return ref.slice('refs/heads/'.length);
}

async function listOpenPullNumbers({ github, context, base }) {
  if (typeof base !== 'string' || !base.trim()) {
    throw new Error('无法确定 PR 目标分支，不能重新计算已有 PR。');
  }
  const pulls = await github.paginate(github.rest.pulls.list, {
    ...context.repo,
    state: 'open',
    base,
    per_page: 100,
  });
  return pulls.map((pull) => pull.number);
}

// Batch lookups select candidates only. Avoid several REST calls per PR every
// 15 minutes when the conversations have not changed. Always re-read complete
// reviews and the current target's CODEOWNERS before writing a decision.
function needsRefresh(pr, previous) {
  if (pr.reviewThreads.pageInfo.hasNextPage) return true;
  const owners = new Set(EXPECTED_CODEOWNERS.map(normalizeLogin));
  const threads = pr.reviewThreads.nodes.filter(thread => {
    const review = thread.comments.nodes[0]?.pullRequestReview;
    return ['github-actions', 'github-actions[bot]'].includes(review?.author?.login) &&
      REVIEW_MARKER.test(review.body);
  });
  if (previous?.description?.includes('DeepSeek')) {
    const blocked = threads.filter(thread => !isConfirmed(thread, owners)).length;
    return previous.state !== 'PENDING' || previous.description !== resolutionMessage(blocked);
  }
  return threads.length > 0 && (!previous || previous.state === 'FAILURE' ||
    threads.some(thread => !isConfirmed(thread, owners)));
}

async function refreshDiscussions({ github, context, core }) {
  let cursor = null;
  do {
    const { repository } = await github.graphql(`
      query($owner: String!, $repo: String!, $cursor: String, $status: String!) {
        repository(owner: $owner, name: $repo) {
          pullRequests(first: 25, states: OPEN, after: $cursor) {
            nodes {
              number baseRefName
              reviewThreads(first: 25) {
                nodes {
                  isResolved resolvedBy { login }
                  comments(first: 1) { nodes { pullRequestReview { author { login } body } } }
                }
                pageInfo { hasNextPage }
              }
              commits(last: 1) { nodes { commit { status { context(name: $status) { state description } } } } }
            }
            pageInfo { hasNextPage endCursor }
          }
        }
      }`, { ...context.repo, cursor, status: STATUS_CONTEXT });
    const { nodes, pageInfo } = repository.pullRequests;
    for (const pr of nodes) {
      if (!REVIEW_TARGETS.has(pr.baseRefName)) continue;
      const previous = pr.commits.nodes[0]?.commit.status?.context;
      if (!needsRefresh(pr, previous)) continue;
      try {
        await evaluatePullRequest({ github, context, core, pullNumber: pr.number, previous });
      } catch (error) {
        core.setFailed(`#${pr.number} ${error.message}`);
      }
    }
    cursor = pageInfo.hasNextPage ? pageInfo.endCursor : null;
  } while (cursor);
}

async function run({ github, context, core, pullNumber }) {
  if (context.eventName === 'schedule') return refreshDiscussions({ github, context, core });
  const eventPr = context.payload.pull_request;
  const targetPullNumber = pullNumber ?? eventPr?.number;
  if (targetPullNumber !== undefined) {
    try {
      await evaluatePullRequest({ github, context, core, pullNumber: targetPullNumber });
    } catch (error) {
      core.setFailed(error.message);
    }
    return;
  }

  if (context.eventName !== 'push') {
    core.info('当前事件不需要计算 Code Owner approval。');
    return;
  }

  let pullNumbers;
  try {
    const base = getPushTargetBranch(context);
    pullNumbers = await listOpenPullNumbers({ github, context, base });
    core.info(`重新计算 ${pullNumbers.length} 个面向 ${base} 的 open PR。`);
  } catch (error) {
    core.setFailed(error.message);
    return;
  }
  const failures = [];
  for (const pullNumber of pullNumbers) {
    try {
      await evaluatePullRequest({ github, context, core, pullNumber });
    } catch (error) {
      failures.push(`#${pullNumber}: ${error.message}`);
      core.error(`PR #${pullNumber} 的 Code Owner approval 重新计算失败：${error.message}`);
    }
  }
  if (failures.length) {
    core.setFailed(`${failures.length} 个开放 PR 的 Code Owner approval 重新计算失败。`);
  }
}

module.exports = {
  CODEOWNERS_PATH,
  STATUS_CONTEXT,
  REQUIRED_APPROVALS,
  EXPECTED_CODEOWNERS,
  parseCodeowners,
  requireResolved,
  computeActiveApprovals,
  getTargetBranchRef,
  parsePullNumber,
  getPushTargetBranch,
  listOpenPullNumbers,
  run,
};
