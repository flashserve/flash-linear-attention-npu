import assert from 'node:assert/strict';
import { createHmac } from 'node:crypto';
import test from 'node:test';
import worker from '../../.github/scripts/review_thread_webhook.mjs';

const env = {WEBHOOK_SECRET: 'unit-test-secret', DISPATCH_TOKEN: 'unit-test-token'};
const repo = 'flashserve/flash-linear-attention-npu';
const endpoint = 'https://example.org/github/review-thread';

function delivery(action, edit = {}, event = 'pull_request_review_thread') {
  const body = JSON.stringify({
    action, repository: {full_name: repo},
    pull_request: {number: 1541, state: 'open', head: {ref: 'untrusted'}},
    thread: {comments: [{user: {login: 'github-actions[bot]'}, body: '行评内容'}]},
    sender: {login: 'pr-author'}, ...edit,
  });
  const signature = createHmac('sha256', env.WEBHOOK_SECRET).update(body).digest('hex');
  return new Request(endpoint, {
    method: 'POST', body,
    headers: {
      'content-type': 'application/json; charset=utf-8',
      'x-github-event': event, 'x-hub-signature-256': 'sha256=' + signature,
    },
  });
}

test('both thread actions request only a main-branch gate recheck', async t => {
  const dispatch = t.mock.method(globalThis, 'fetch', async (url, init) => {
    assert.equal(url, `https://api.github.com/repos/${repo}/actions/workflows/codeowner-approval.yml/dispatches`);
    assert.equal(init.method, 'POST');
    assert.equal(init.redirect, 'manual');
    assert.equal(init.headers.Authorization, 'Bearer ' + env.DISPATCH_TOKEN);
    assert.deepEqual(JSON.parse(init.body), {ref: 'main', inputs: {pr: '1541'}});
    return new Response(null, {status: 204});
  });
  for (const action of ['resolved', 'unresolved']) {
    assert.equal((await worker.fetch(delivery(action), env)).status, 202);
  }
  assert.equal(dispatch.mock.callCount(), 2);
});

test('reject invalid deliveries and ignore unrelated discussions', async t => {
  const dispatch = t.mock.method(globalThis, 'fetch', () => assert.fail('unexpected dispatch'));
  const unsigned = delivery('resolved');
  unsigned.headers.delete('x-hub-signature-256');
  const changed = delivery('resolved');
  changed.headers.set('x-hub-signature-256', delivery('unresolved').headers.get('x-hub-signature-256'));
  for (const [request, expected] of [
    [unsigned, 401], [changed, 401],
    [delivery('resolved', {repository: {full_name: 'fork/other'}}), 403],
    [delivery('resolved', {pull_request: {number: '42', state: 'open'}}), 400],
    [delivery('resolved', {pull_request: {number: 42, state: 'closed'}}), 204],
    [delivery('resolved', {thread: {comments: [{user: {login: 'human'}}]}}), 204],
    [delivery('created'), 204], [delivery('resolved', {}, 'issue_comment'), 204],
    [delivery(undefined, {}, 'ping'), 200],
  ]) {
    assert.equal((await worker.fetch(request, env)).status, expected);
  }
  assert.equal((await worker.fetch(delivery('resolved'), {})).status, 503);
  assert.equal(dispatch.mock.callCount(), 0);
});

test('report dispatch errors without returning credentials or GitHub response bodies', async t => {
  for (const status of [302, 403]) {
    const dispatch = t.mock.method(globalThis, 'fetch', async () => new Response('private details', {status}));
    const response = await worker.fetch(delivery('resolved'), env);
    assert.equal(response.status, 502);
    assert.equal(await response.text(), 'Dispatch failed: HTTP ' + status);
    dispatch.mock.restore();
  }
});
