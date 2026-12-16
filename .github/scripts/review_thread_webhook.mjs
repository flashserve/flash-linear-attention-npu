// Deploy as a module Worker. The webhook can request a recheck, never a verdict.
const REPO = 'flashserve/flash-linear-attention-npu';
const REF = 'main';
const WORKFLOW = 'codeowner-approval.yml';
const MAX_BYTES = 2 * 1024 * 1024;

async function authentic(body, signature, secret) {
  if (!/^sha256=[0-9a-f]{64}$/.test(signature)) return false;
  const key = await crypto.subtle.importKey(
    'raw', new TextEncoder().encode(secret), {name: 'HMAC', hash: 'SHA-256'}, false, ['verify'],
  );
  const bytes = Uint8Array.from(signature.slice(7).match(/../g), hex => parseInt(hex, 16));
  return crypto.subtle.verify('HMAC', key, bytes, body);
}

export default {
  async fetch(request, env) {
    if (new URL(request.url).pathname !== '/github/review-thread') {
      return new Response('Not found', {status: 404});
    }
    if (request.method !== 'POST') return new Response('POST only', {status: 405});
    if (!env.WEBHOOK_SECRET || !env.DISPATCH_TOKEN) {
      return new Response('Missing secrets', {status: 503});
    }
    const type = request.headers.get('content-type') || '';
    if (type.split(';')[0].trim().toLowerCase() !== 'application/json') {
      return new Response('Expected application/json', {status: 415});
    }
    if (Number(request.headers.get('content-length')) > MAX_BYTES) {
      return new Response('Payload too large', {status: 413});
    }
    const body = await request.arrayBuffer();
    if (body.byteLength > MAX_BYTES) return new Response('Payload too large', {status: 413});
    if (!await authentic(body, request.headers.get('x-hub-signature-256'), env.WEBHOOK_SECRET)) {
      return new Response('Invalid signature', {status: 401});
    }

    let payload;
    try {
      payload = JSON.parse(new TextDecoder().decode(body));
    } catch {
      return new Response('Invalid JSON', {status: 400});
    }
    if (payload?.repository?.full_name?.toLowerCase() !== REPO.toLowerCase()) {
      return new Response('Wrong repository', {status: 403});
    }
    const event = request.headers.get('x-github-event');
    if (event === 'ping') return new Response('pong');
    if (event !== 'pull_request_review_thread' || !['resolved', 'unresolved'].includes(payload.action)) {
      return new Response(null, {status: 204});
    }
    const pr = payload.pull_request;
    const root = payload.thread?.comments?.[0];
    if (!Number.isSafeInteger(pr?.number) || pr.number < 1 || !root?.user?.login) {
      return new Response('Expected PR number and root comment', {status: 400});
    }
    if (pr.state !== 'open' || root.user.login !== 'github-actions[bot]') {
      return new Response(null, {status: 204});
    }

    // Never forward comment text, diff, sender, branch, or a caller-controlled URL.
    const url = `https://api.github.com/repos/${REPO}/actions/workflows/${WORKFLOW}/dispatches`;
    try {
      const response = await fetch(url, {
        method: 'POST',
        redirect: 'manual',
        signal: AbortSignal.timeout(7500),
        headers: {
          'User-Agent': 'code-review-thread-gate',
          'Accept': 'application/vnd.github+json',
          'Content-Type': 'application/json',
          'X-GitHub-Api-Version': '2026-03-10',
          'Authorization': `Bearer ${env.DISPATCH_TOKEN}`,
        },
        body: JSON.stringify({ref: REF, inputs: {pr: String(pr.number)}}),
      });
      if (!response.ok) return new Response(`Dispatch failed: HTTP ${response.status}`, {status: 502});
      return new Response(`Recheck requested for #${pr.number}`, {status: 202});
    } catch {
      return new Response('Dispatch unavailable', {status: 502});
    }
  },
};
