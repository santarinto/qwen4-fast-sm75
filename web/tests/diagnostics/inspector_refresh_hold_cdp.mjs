import fs from 'node:fs';
import path from 'node:path';
import {
  connectCdp,
  sleep,
  check,
  arg,
  requiredArg,
  writeJson,
  waitJson,
  tracerScript,
} from './inspector_common.mjs';

const cdpport = Number(arg('cdp-port', '9348'));
const origin = new URL(requiredArg('url')).origin;
const syncDir = requiredArg('sync-dir');
const outFile = requiredArg('out');
fs.mkdirSync(syncDir, { recursive: true });

const cdp = await connectCdp(cdpport);
const { send, evalJs, waitFor } = cdp;
const SHADOW = `document.querySelector('#inspectorHost')?.shadowRoot`;
const shadowPredicate = (body) => `(() => { const sh = ${SHADOW}; if (!sh) return false; const root = sh.querySelector('[data-testid="inspector-root"]'); if (!root || root.dataset.inspectorOpen !== 'true') return false; return (${body}); })()`;

async function shadowSetInput(testId, value) {
  const ok = await evalJs(`(() => {
    const el = ${SHADOW}?.querySelector('[data-testid="${testId}"]');
    if (!el) return false;
    const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
    setter.call(el, ${JSON.stringify(value)});
    el.dispatchEvent(new Event('input', { bubbles: true }));
    return el.value === ${JSON.stringify(value)};
  })()`);
  if (!ok) throw new Error(`set input ${testId} failed`);
}

async function shadowClick(testId) {
  const result = await evalJs(`(() => {
    const el = ${SHADOW}?.querySelector('[data-testid="${testId}"]');
    if (!el) return 'missing';
    if (el.disabled) return 'disabled';
    el.click();
    return 'ok';
  })()`);
  if (result !== 'ok') throw new Error(`click ${testId} failed: ${result}`);
}

async function inspectorOpen() {
  return evalJs(`(() => { const h = document.querySelector('#inspectorHost'); const sh = h && h.shadowRoot; const r = sh && sh.querySelector('[data-testid="inspector-root"]'); return Boolean(h && !h.hidden && sh && r && r.dataset.inspectorOpen === 'true'); })()`);
}

async function openInspector() {
  await waitFor(
    `document.querySelector('#inspectorBtn') && !document.querySelector('#inspectorBtn').hidden && document.querySelector('#statusRow')?.classList.contains('online') && window.__qwen4`,
    12000,
    'shell boots with fixture signal',
  );
  const clicked = await evalJs(`(() => { const b = document.querySelector('#inspectorBtn'); if (!b || b.hidden) return false; b.click(); return true; })()`);
  check(clicked, 'Inspector header entry clickable');
  await waitFor(
    shadowPredicate(`sh.querySelectorAll('[data-testid="operations-table"] tbody tr').length === 7 && sh.querySelector('[data-testid="start-button"]') && !sh.querySelector('[data-testid="start-button"]').disabled`),
    12000,
    'Inspector ready',
  );
}

async function closeInspector() {
  await shadowClick('inspector-close');
  await waitFor(`document.querySelector('#inspectorHost')?.hidden === true && document.querySelector('#inspectorBtn')?.getAttribute('aria-expanded') === 'false'`, 4000, 'Inspector closed');
}

async function reopenInspector() {
  const clicked = await evalJs(`(() => { const b = document.querySelector('#inspectorBtn'); if (!b || b.hidden) return false; b.click(); return true; })()`);
  check(clicked, 'Inspector header entry reopens');
  await waitFor(
    shadowPredicate(`sh.querySelectorAll('[data-testid="operations-table"] tbody tr').length === 7 && sh.querySelector('[data-testid="start-button"]') && !sh.querySelector('[data-testid="start-button"]').disabled`),
    10000,
    'Inspector reopened ready',
  );
}

async function net() {
  return evalJs(`JSON.parse(JSON.stringify(window.__q4smHarnessNet || { requests: [], maxActive: {}, active: {} }))`);
}

async function listRequests() {
  const n = await net();
  return n.requests.filter((r) => r.method === 'GET' && r.path === '/diag/v1/runs');
}

async function diagRequests() {
  const n = await net();
  return n.requests.filter((r) => r.path.startsWith('/diag/'));
}

async function listText() {
  return evalJs(`${SHADOW}?.querySelector('[data-testid="run-list"]')?.textContent || ''`);
}

async function waitListContains(runId, timeout = 10000) {
  await waitFor(
    shadowPredicate(`(sh.querySelector('[data-testid="run-list"]')?.textContent || '').includes(${JSON.stringify(runId)})`),
    timeout,
    `run list shows ${runId}`,
  );
}

async function waitNextListPolls() {
  const before = (await listRequests()).length;
  const start = Date.now();
  while (Date.now() - start < 4000) {
    if ((await listRequests()).length > before) return;
    await sleep(40);
  }
  const dbg = await net();
  const closed = await inspectorOpen();
  throw new Error(`timed out observing a polling list read before=${before} open=${closed} fetch=${JSON.stringify(fetchLog.paused.slice(-8))} reqs=${JSON.stringify(dbg.requests.slice(-12).map(r=>({id:r.id,path:r.path,method:r.method,status:r.status,error:r.error,done:r.done})))}`);
}

// ---------------------------------------------------------------------------
// CDP Fetch response-stage interception for GET /diag/v1/runs?limit=20.
// ---------------------------------------------------------------------------
let holdRule = null;
let postStartSeen = 0;
let continueMethod = 'Fetch.continueResponse';
const fetchLog = {
  paused: [],
  held: [],
  resumed: [],
  errors: [],
  continue_method: continueMethod,
};

async function resumeFetch(requestId) {
  const errors = [];
  try {
    await send('Fetch.continueResponse', { requestId });
    fetchLog.resumed.push(requestId);
    return;
  } catch (err) {
    errors.push(`continueResponse: ${err.message || err}`);
  }
  try {
    await send('Fetch.continueRequest', { requestId });
    fetchLog.resumed.push(requestId);
    continueMethod = 'Fetch.continueRequest';
    fetchLog.continue_method = continueMethod;
    return;
  } catch (err) {
    errors.push(`continueRequest: ${err.message || err}`);
  }
  fetchLog.errors.push({ requestId, errors });
}

async function onRequestPaused(params) {
  const url = new URL(params.request.url);
  const method = params.request.method || '';
  const isList = method === 'GET' && url.pathname === '/diag/v1/runs';
  fetchLog.paused.push({
    requestId: params.requestId,
    method,
    path: url.pathname,
    search: url.search,
    status: params.responseStatusCode || null,
  });
  if (
    holdRule &&
    !holdRule.paused &&
    isList &&
    (!holdRule.afterPostStart || postStartSeen > holdRule.basePostCount)
  ) {
    holdRule.paused = params;
    holdRule.meta = {
      requestId: params.requestId,
      path: url.pathname,
      search: url.search,
      status: params.responseStatusCode || null,
      postStartSeenAtHold: postStartSeen,
    };
    fetchLog.held.push(holdRule.meta);
    holdRule.resolve(params);
    return;
  }
  await resumeFetch(params.requestId);
}

cdp.on('Fetch.requestPaused', onRequestPaused);
cdp.on('Network.requestWillBeSent', (params) => {
  try {
    const url = new URL(params.request.url);
    if (params.request.method === 'POST' && url.pathname === '/diag/v1/runs') postStartSeen += 1;
  } catch {}
});

function holdNextList({ afterPostStart = false, timeout = 10000 } = {}) {
  return new Promise((resolve, reject) => {
    const rule = {
      kind: 'list',
      afterPostStart,
      basePostCount: postStartSeen,
      paused: null,
      meta: null,
      resolve: null,
    };
    const timer = setTimeout(() => {
      if (holdRule === rule) holdRule = null;
      reject(new Error('timeout holding list response'));
    }, timeout);
    rule.resolve = (params) => {
      clearTimeout(timer);
      holdRule = rule;
      resolve(params);
    };
    holdRule = rule;
  });
}

function forgetHeld() {
  holdRule = null;
}

async function tryResumeLate(params) {
  try {
    await send('Fetch.continueResponse', { requestId: params.requestId });
    return 'continued';
  } catch (err) {
    try {
      await send('Fetch.continueRequest', { requestId: params.requestId });
      return 'continued-request';
    } catch (err2) {
      return `unavailable: ${String(err2.message || err2).slice(0, 160)}`;
    }
  }
}

async function waitHiddenQuiet(closedAtDiagCount, label, milliseconds = 650) {
  await sleep(milliseconds);
  const now = await diagRequests();
  check(
    now.length === closedAtDiagCount,
    `${label}: zero hidden diagnostics polling while closed (${closedAtDiagCount} -> ${now.length})`,
  );
}

async function installProbe() {
  await evalJs(`(() => {
    if (window.__q4smRefreshProbe) return true;
    const original = window.fetch.bind(window);
    const probe = { mode: null, pending: null, release: null, intercepted: 0 };
    window.__q4smRefreshProbe = probe;
    window.fetch = async function(input, init) {
      const rawUrl = typeof input === 'string' ? input : (input && input.url) || '';
      let parsed = null;
      try { parsed = new URL(rawUrl, location.href); } catch {}
      const method = String((init && init.method) || (input && input.method) || 'GET').toUpperCase();
      if (
        probe.mode &&
        parsed &&
        parsed.pathname === '/diag/v1/runs' &&
        method === 'GET' &&
        parsed.search.includes('limit=20')
      ) {
        const mode = probe.mode;
        probe.mode = null;
        probe.intercepted += 1;
        let release;
        const gate = new Promise((resolve) => { release = resolve; });
        probe.pending = mode;
        probe.release = () => { release(); };
        await gate;
        probe.pending = null;
        if (mode === 'auth') {
          return new Response(JSON.stringify({
            error: { code: 'unauthenticated', message: 'late stale auth probe', request_id: null, details: {} }
          }), { status: 401, headers: { 'Content-Type': 'application/json' } });
        }
        return new Response(JSON.stringify({
          items: [{
            run_id: 'run_0000000000ee',
            request_id: 'stale-ghost',
            state: 'succeeded',
            terminal: true,
            source: 'simulated',
            preset: 'sim_two_token_v1',
            created_at: '1970-01-01T00:00:00Z'
          }],
          total: 1,
          next_cursor: null
        }), { status: 200, headers: { 'Content-Type': 'application/json' } });
      }
      return original(input, init);
    };
    return true;
  })()`);
}

await send('Page.enable');
await send('Runtime.enable');
await send('Network.enable');
await send('Emulation.setDeviceMetricsOverride', {
  width: 1280,
  height: 900,
  deviceScaleFactor: 1,
  mobile: false,
});
const chatToken = arg('chat-token', 'fixture-chat-token');
await send('Page.addScriptToEvaluateOnNewDocument', { source: tracerScript(chatToken) });
await send('Page.navigate', { url: `${origin}/#token=${encodeURIComponent(chatToken)}` });
await openInspector();
await installProbe();

// Baseline UI simulator run so selected-run polling and retained list are active.
await shadowClick('start-button');
await waitFor(
  shadowPredicate(`sh.querySelector('[data-testid="status-terminal"]')?.textContent.trim() === 'true' && sh.querySelector('[data-testid="result-state"]')?.textContent.trim() === 'succeeded' && /^run_[0-9a-f]+$/.test(sh.querySelector('[data-testid="snapshot-run-id"]')?.textContent.trim() || '')`),
  12000,
  'baseline UI simulator run completes',
);
const baselineRunId = await evalJs(`${SHADOW}.querySelector('[data-testid="snapshot-run-id"]')?.textContent.trim()`);
check((await listText()).includes(baselineRunId), 'baseline run visible in list');

await send('Fetch.enable', {
  patterns: [{ urlPattern: '*/diag/v1/runs?limit=20', requestStage: 'Response' }],
});

const evidence = {
  scenario: 'refresh-lifecycle',
  origin,
  manual: {},
  poststart: {},
  late_success_probe: {},
  late_auth_probe: {},
};

// ---------------------------------------------------------------------------
// Manual Refresh response held across close/reopen; new MCP run must appear
// from a fresh list read while the old response stays paused.
// ---------------------------------------------------------------------------
await waitNextListPolls();
await sleep(80);
const listCountBeforeManual = (await listRequests()).length;
const manualHoldPromise = holdNextList();
await shadowClick('refresh-button');
const oldManual = await manualHoldPromise;
check(oldManual.responseStatusCode === 200, 'manual: Refresh list response held at Response stage');
const manualListBefore = await listRequests();
const manualReq = manualListBefore[listCountBeforeManual] || manualListBefore.at(-1);
const manualTracerId = manualReq?.id || null;
const manualDiagAtOpen = await diagRequests();
check(manualDiagAtOpen.some((r) => r.path === '/diag/v1/runs'), 'manual: Refresh issued list GET');
await closeInspector();
const manualClosedDiag = await diagRequests();
const manualClosedAt = manualClosedDiag.length;
await sleep(220);
let manualAborted = false;
for (let i = 0; i < 20; i += 1) {
  const trace = await net();
  const old = trace.requests.find((r) => r.id === manualTracerId);
  if (old && old.done && old.error === 'AbortError') {
    manualAborted = true;
    break;
  }
  await sleep(40);
}
const traceAtClose = await net();
const oldManualTrace = manualTracerId ? traceAtClose.requests.find((r) => r.id === manualTracerId) : null;
check(
  manualAborted || Boolean(oldManualTrace && oldManualTrace.error === 'AbortError'),
  `manual: held Refresh fetch is aborted on close (${JSON.stringify(oldManualTrace || null)})`,
);
await waitHiddenQuiet(manualClosedAt, 'manual');
const manualClosedDiagAfter = await diagRequests();
writeJson(path.join(syncDir, 'manual_closed.json'), {
  old_request_id: oldManual.requestId,
  old_tracer_request_id: manualTracerId,
  old_request_aborted: Boolean(oldManualTrace && oldManualTrace.error === 'AbortError'),
  diag_requests_at_close: manualClosedDiagAfter.length,
});
const manualStarted = await waitJson(path.join(syncDir, 'manual_mcp_started.json'), 25000);
const mcpManualRunId = manualStarted.run_id;
check(typeof mcpManualRunId === 'string' && mcpManualRunId.startsWith('run_'), 'manual: MCP started a fresh run while Inspector closed');
const listCountBeforeReopen = (await listRequests()).length;
await reopenInspector();
await waitListContains(mcpManualRunId, 10000);
await waitFor(`(${SHADOW}.querySelector('[data-testid="run-list"]')?.textContent || '').includes(${JSON.stringify(mcpManualRunId)}) && (${SHADOW}.querySelector('[data-testid="run-list"]')?.textContent || '').includes(${JSON.stringify(baselineRunId)})`, 10000, 'manual: fresh list shows MCP run');
const listCountAfterReopen = (await listRequests()).length;
check(listCountAfterReopen > listCountBeforeReopen, 'manual: reopen issued fresh list read while old response held');
check(fetchLog.held.some((h) => h.requestId === oldManual.requestId && h.path === '/diag/v1/runs'), 'manual: old list response still tracked held');
await sleep(1250);
check((await listText()).includes(mcpManualRunId), 'manual: fresh MCP run remains visible while old response stays paused');
const lateManualResume = await tryResumeLate(oldManual);
await sleep(350);
const manualListAfterLate = await listText();
check(manualListAfterLate.includes(mcpManualRunId), 'manual: late old response attempt cannot overwrite fresh list');
check(!manualListAfterLate.includes('stale-ghost'), 'manual: no stale ghost data appears');
forgetHeld();
evidence.manual = {
  baseline_run_id: baselineRunId,
  mcp_run_id: mcpManualRunId,
  old_request: oldManual.meta || { requestId: oldManual.requestId, status: oldManual.responseStatusCode },
  old_request_aborted: Boolean(oldManualTrace && oldManualTrace.error === 'AbortError'),
  old_tracer_entry: oldManualTrace || null,
  diag_requests_while_closed: 0,
  list_requests_before_reopen: listCountBeforeReopen,
  list_requests_after_reopen: listCountAfterReopen,
  visible_after_1250ms_while_old_paused: true,
  late_resume_result: lateManualResume,
};

// ---------------------------------------------------------------------------
// Post-start list response held across close/reopen; new MCP run appears from
// a fresh list read while the post-start response stays paused.
// ---------------------------------------------------------------------------
await waitNextListPolls();
await sleep(80);
await shadowSetInput('request-id-input', `ui-poststart-${Date.now()}`);
const listCountBeforePostStart = (await listRequests()).length;
const postHoldPromise = holdNextList({ afterPostStart: true });
await shadowClick('start-button');
const oldPost = await postHoldPromise;
const oldPostUrl = new URL(oldPost.request.url);
check(
  oldPost.responseStatusCode === 200 &&
    oldPostUrl.pathname === '/diag/v1/runs' &&
    oldPostUrl.searchParams.get('limit') === '20' &&
    postStartSeen > 0,
  'poststart: post-start list response held after run_start POST',
);
const postTracerList = await listRequests();
const postReqTrace = postTracerList[listCountBeforePostStart] || postTracerList.at(-1);
const postTracerId = postReqTrace?.id || null;
await waitFor(
  shadowPredicate(`/^run_[0-9a-f]+$/.test(sh.querySelector('[data-testid="snapshot-run-id"]')?.textContent.trim() || '') && sh.querySelector('[data-testid="snapshot-run-id"]')?.textContent.trim() !== ${JSON.stringify(baselineRunId)}`),
  4000,
  'poststart: UI selected new run',
);
const postRunId = await evalJs(`${SHADOW}.querySelector('[data-testid="snapshot-run-id"]')?.textContent.trim()`);
await closeInspector();
const postClosedAt = (await diagRequests()).length;
await sleep(220);
let postAborted = false;
for (let i = 0; i < 20; i += 1) {
  const trace = await net();
  const old = postTracerId ? trace.requests.find((r) => r.id === postTracerId) : null;
  if (old && old.done && old.error === 'AbortError') {
    postAborted = true;
    break;
  }
  await sleep(40);
}
const postTraceAtClose = await net();
const oldPostTrace = postTracerId ? postTraceAtClose.requests.find((r) => r.id === postTracerId) : null;
check(postAborted || Boolean(oldPostTrace && oldPostTrace.error === 'AbortError'), 'poststart: held list read is aborted on close');
await waitHiddenQuiet(postClosedAt, 'poststart');
writeJson(path.join(syncDir, 'poststart_closed.json'), {
  ui_run_id: postRunId,
  old_request_id: oldPost.requestId,
  old_tracer_request_id: postTracerId,
  old_request_aborted: Boolean(oldPostTrace && oldPostTrace.error === 'AbortError'),
});
const postStarted = await waitJson(path.join(syncDir, 'poststart_mcp_started.json'), 25000);
const mcpPostRunId = postStarted.run_id;
const postListCountBeforeReopen = (await listRequests()).length;
await reopenInspector();
await waitListContains(mcpPostRunId, 10000);
await waitFor(`(${SHADOW}.querySelector('[data-testid="run-list"]')?.textContent || '').includes(${JSON.stringify(mcpPostRunId)}) && (${SHADOW}.querySelector('[data-testid="run-list"]')?.textContent || '').includes(${JSON.stringify(postRunId)})`, 10000, 'poststart: fresh list shows MCP and UI runs');
const postListCountAfterReopen = (await listRequests()).length;
check(postListCountAfterReopen > postListCountBeforeReopen, 'poststart: reopen issued fresh list read while old response held');
await sleep(1250);
check((await listText()).includes(mcpPostRunId), 'poststart: fresh MCP run remains visible while old response stays paused');
const latePostResume = await tryResumeLate(oldPost);
await sleep(350);
check((await listText()).includes(mcpPostRunId), 'poststart: late old response attempt cannot overwrite fresh list');
forgetHeld();
evidence.poststart = {
  ui_run_id: postRunId,
  mcp_run_id: mcpPostRunId,
  old_request: oldPost.meta || { requestId: oldPost.requestId, status: oldPost.responseStatusCode },
  old_request_aborted: Boolean(oldPostTrace && oldPostTrace.error === 'AbortError'),
  old_tracer_entry: oldPostTrace || null,
  post_start_requests_seen: postStartSeen,
  list_requests_before_reopen: postListCountBeforeReopen,
  list_requests_after_reopen: postListCountAfterReopen,
  visible_after_1250ms_while_old_paused: true,
  late_resume_result: latePostResume,
};

// One outstanding read per stream in real network operations before probes.
const preProbeNet = await net();
const maxListActive = preProbeNet.maxActive['GET /diag/v1/runs'] || 0;
check(maxListActive <= 1, `one outstanding runs_list read across close/reopen holds (max=${maxListActive})`);

// ---------------------------------------------------------------------------
// Late success / late auth errors from an aborted-generation request must be
// ignored by mount-generation checks and must not overwrite state or reset a
// valid new session. Probe wrapper ignores AbortSignal to deterministically
// deliver the stale continuation after a fresh generation is active.
// ---------------------------------------------------------------------------
async function runLateProbe(mode) {
  await evalJs(`(() => { window.__q4smRefreshProbe.mode = ${JSON.stringify(mode)}; return window.__q4smRefreshProbe.mode; })()`);
  await shadowClick('refresh-button');
  await waitFor(`window.__q4smRefreshProbe?.pending === ${JSON.stringify(mode)}`, 4000, `probe ${mode} intercepted list read`);
  await closeInspector();
  await sleep(200);
  const beforeReopenDiag = (await diagRequests()).length;
  await reopenInspector();
  await waitListContains(mcpPostRunId, 10000);
  await sleep(150);
  check(
    await evalJs(`Boolean(window.__q4smRefreshProbe.release) && window.__q4smRefreshProbe.pending === ${JSON.stringify(mode)}`),
    `probe ${mode}: stale fetch still pending across reopen`,
  );
  await evalJs(`(() => { window.__q4smRefreshProbe.release(); return true; })()`);
  await sleep(650);
  const snap = await evalJs(`(() => {
    const sh = ${SHADOW};
    const text = (id) => sh?.querySelector('[data-testid="' + id + '"]')?.textContent?.trim() || '';
    return {
      run_list: text('run-list'),
      boot_error: text('boot-error'),
      action_error: text('action-error'),
      operations_rows: sh ? sh.querySelectorAll('[data-testid="operations-table"] tbody tr').length : 0,
      start_enabled: Boolean(sh?.querySelector('[data-testid="start-button"]') && !sh.querySelector('[data-testid="start-button"]').disabled),
      catch_up: Boolean(sh?.querySelector('[data-testid="catching-up"]')),
    };
  })()`);
  check(snap.operations_rows === 7 && snap.start_enabled, `probe ${mode}: new session remains ready after stale continuation`);
  check(snap.boot_error === '', `probe ${mode}: stale failure cannot invalidate new session (boot_error=${snap.boot_error})`);
  check(snap.run_list.includes(mcpPostRunId), `probe ${mode}: fresh run list remains visible`);
  if (mode === 'success') {
    check(!snap.run_list.includes('stale-ghost') && !snap.run_list.includes('run_0000000000ee'), 'probe success: stale response cannot overwrite fresh list state');
  } else {
    check(snap.run_list.includes(mcpPostRunId) && !snap.run_list.includes('stale-ghost'), 'probe auth: stale 401 handler cannot reset session or replace list');
  }
  return { mode, before_reopen_diag: beforeReopenDiag, snapshot: snap };
}

evidence.late_success_probe = await runLateProbe('success');
evidence.late_auth_probe = await runLateProbe('auth');

// ---------------------------------------------------------------------------
// Deliberate Start after stale-auth probe must reach the server with valid CSRF
// and complete, without reconnect, automatic mutation, retry or cancel.
// ---------------------------------------------------------------------------
const runStartBeforeDeliberate = (await net()).requests.filter(
  (r) => r.method === 'POST' && r.path === '/diag/v1/runs',
);
await shadowSetInput('request-id-input', `stale-auth-start-${Date.now()}`);
await shadowClick('start-button');
await waitFor(
  shadowPredicate(`sh.querySelector('[data-testid="status-terminal"]')?.textContent.trim() === 'true' && sh.querySelector('[data-testid="result-state"]')?.textContent.trim() === 'succeeded' && /^run_[0-9a-f]+$/.test(sh.querySelector('[data-testid="snapshot-run-id"]')?.textContent.trim() || '') && sh.querySelector('[data-testid="snapshot-run-id"]')?.textContent.trim() !== ${JSON.stringify(postRunId)}`),
  12000,
  'stale auth probe: deliberate Start reaches server and completes',
);
const runStartAfterDeliberate = (await net()).requests.filter(
  (r) => r.method === 'POST' && r.path === '/diag/v1/runs',
);
check(
  runStartAfterDeliberate.length === runStartBeforeDeliberate.length + 1,
  `stale auth probe: exactly one deliberate Start POST (before=${runStartBeforeDeliberate.length}, after=${runStartAfterDeliberate.length})`,
);
const deliberateStartReq = runStartAfterDeliberate.at(-1);
check(
  Boolean(deliberateStartReq && deliberateStartReq.status === 202 && deliberateStartReq.headers.csrf_present && !deliberateStartReq.headers.authorization_present),
  'stale auth probe: deliberate Start carries valid CSRF and no chat credential',
);
const deliberateStartAdditive = await evalJs(`(() => {
  const sh = ${SHADOW};
  return Array.from(sh.querySelectorAll('[data-testid="action-error"]')).length;
})()`);
check(deliberateStartAdditive === 0, 'stale auth probe: deliberate Start produces no action error');
const deliberateStartSnap = await evalJs(`(() => {
  const sh = ${SHADOW};
  const text = (id) => sh?.querySelector('[data-testid="' + id + '"]')?.textContent?.trim() || '';
  return {
    run_id: text('snapshot-run-id'),
    state: text('status-state'),
    terminal: text('status-terminal'),
    result_state: text('result-state'),
    boot_error: text('boot-error'),
    action_error: text('action-error'),
    reconnect_button: Boolean(sh?.querySelector('[data-testid="reconnect-button"]')),
    start_enabled: Boolean(sh?.querySelector('[data-testid="start-button"]') && !sh.querySelector('[data-testid="start-button"]').disabled),
  };
})()`);
check(
  deliberateStartSnap.state === 'succeeded' &&
    deliberateStartSnap.terminal === 'true' &&
    deliberateStartSnap.result_state === 'succeeded' &&
    deliberateStartSnap.run_id !== postRunId &&
    deliberateStartSnap.run_id !== baselineRunId,
  `stale auth probe: deliberate Start completes a fresh simulated run (${JSON.stringify(deliberateStartSnap)})`,
);
check(
  deliberateStartSnap.boot_error === '' &&
    !deliberateStartSnap.reconnect_button &&
    deliberateStartSnap.start_enabled,
  'stale auth probe: deliberate Start requires no reconnect and session remains ready',
);
evidence.stale_auth_deliberate_start = {
  run_start_requests_before: runStartBeforeDeliberate.length,
  run_start_requests_after: runStartAfterDeliberate.length,
  request_status: deliberateStartReq?.status ?? null,
  csrf_present: Boolean(deliberateStartReq?.headers?.csrf_present),
  authorization_present: Boolean(deliberateStartReq?.headers?.authorization_present),
  snapshot: deliberateStartSnap,
};

// Session still fully usable after stale auth probe: perform one more manual Refresh and list.
const listBeforeFinalRefresh = (await listRequests()).length;
await shadowClick('refresh-button');
const startFinal = Date.now();
while (Date.now() - startFinal < 5000) {
  if ((await listRequests()).length > listBeforeFinalRefresh) break;
  await sleep(50);
}
check((await listRequests()).length > listBeforeFinalRefresh, 'session remains usable for fresh list after stale auth error');
await waitListContains(mcpPostRunId, 5000);
check(await evalJs(`!${SHADOW}.querySelector('[data-testid="boot-error"]') && ${SHADOW}.querySelectorAll('[data-testid="operations-table"] tbody tr').length === 7`), 'final session state remains authenticated');

let unexpectedDiagWhileClosed = 0;
await closeInspector();
const closedDiagNow = (await diagRequests()).length;
await sleep(700);
unexpectedDiagWhileClosed = (await diagRequests()).length - closedDiagNow;
check(unexpectedDiagWhileClosed === 0, 'final close: zero hidden diagnostics polling');

const exceptions = cdp.events.filter((e) => e.method === 'Runtime.exceptionThrown');
check(exceptions.length === 0, 'refresh lifecycle: no uncaught browser exceptions');
const consoleErrors = cdp.events.filter((e) => e.method === 'Runtime.consoleAPICalled' && e.params.type === 'error');
check(consoleErrors.length === 0, 'refresh lifecycle: no browser console errors');
const finalTrace = await net();
check(
  finalTrace.requests.filter((r) => r.method === 'POST' && r.path.endsWith('/cancel')).length === 0,
  'refresh lifecycle: no implicit cancel request sent',
);
check(
  finalTrace.requests.filter((r) => r.method === 'POST' && r.path === '/diag/v1/runs').length === 3,
  'refresh lifecycle: exactly baseline, post-start and stale-auth-deliberate run_start mutations, no implicit mutation retry',
);
for (const [key, max] of Object.entries(finalTrace.maxActive)) {
  if (key.includes('/diag/')) {
    check(max <= 1, `refresh lifecycle: one outstanding read per diagnostic key (${key} max=${max})`);
  }
}
await send('Fetch.disable');

evidence.fetch = fetchLog;
evidence.final_net = {
  requests: finalTrace.requests,
  maxActive: finalTrace.maxActive,
};
evidence.checks = {
  manual_abort_on_close: evidence.manual.old_request_aborted,
  poststart_abort_on_close: evidence.poststart.old_request_aborted,
  fresh_list_without_releasing_old: true,
  late_success_ignored: true,
  late_auth_ignored: true,
  stale_auth_deliberate_start: true,
  zero_hidden_polling: true,
  max_list_outstanding: maxListActive,
};
writeJson(outFile, evidence);
console.log('ALL_INSPECTOR_REFRESH_HOLD_CHECKS_PASS');
cdp.close();
