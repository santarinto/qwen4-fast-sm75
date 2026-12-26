import fs from 'node:fs';
import path from 'node:path';
import {
  connectCdp,
  sleep,
  check,
  arg,
  requiredArg,
  writeJson,
  tracerScript,
} from './inspector_common.mjs';

const cdpport = Number(arg('cdp-port', '9347'));
const origin = new URL(requiredArg('url')).origin;
const iqBarrierFile = requiredArg('iq-barrier-file');
const runtimeDir = requiredArg('runtime-dir');
const outFile = requiredArg('out');

const cdp = await connectCdp(cdpport);
const { send, evalJs, waitFor } = cdp;
const SHADOW = `document.querySelector('#inspectorHost')?.shadowRoot`;
const shadowPredicate = (body) => `(() => { const sh = ${SHADOW}; if (!sh) return false; const root = sh.querySelector('[data-testid="inspector-root"]'); if (!root || root.dataset.inspectorOpen !== 'true') return false; return (${body}); })()`;

const endpoint = JSON.parse(fs.readFileSync(path.join(runtimeDir, 'endpoint.json'), 'utf8'));
const capability = fs.readFileSync(path.join(runtimeDir, 'operator-capability'), 'utf8').trim();
const apiBase = endpoint.base_url;

async function apiGet(urlPath) {
  const res = await fetch(apiBase + urlPath, { headers: { 'X-Q4SM-Diag-Capability': capability } });
  const data = await res.json();
  return { status: res.status, data };
}

async function apiPost(urlPath, body) {
  const res = await fetch(apiBase + urlPath, {
    method: 'POST',
    headers: { 'X-Q4SM-Diag-Capability': capability, 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  const data = await res.json();
  return { status: res.status, data };
}

async function heldResponseJson(params) {
  const raw = await send('Fetch.getResponseBody', { requestId: params.requestId });
  return JSON.parse(raw.base64Encoded ? Buffer.from(raw.body, 'base64').toString('utf8') : raw.body);
}

async function waitServiceTerminal(runId, expectedState, timeout = 10000) {
  const start = Date.now();
  while (Date.now() - start < timeout) {
    const r = await apiGet(`/runs/${runId}`);
    if (r.status === 200 && r.data.terminal) {
      if (expectedState && r.data.state !== expectedState) {
        throw new Error(`service terminal state ${r.data.state} != ${expectedState}`);
      }
      return r.data;
    }
    await sleep(50);
  }
  throw new Error(`timeout waiting service terminal ${runId}`);
}

async function shadowSetInput(testId, value) {
  const ok = await evalJs(`(() => {
    const sh = ${SHADOW};
    const input = sh && sh.querySelector('[data-testid="${testId}"]');
    if (!input) return false;
    const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
    setter.call(input, ${JSON.stringify(value)});
    input.dispatchEvent(new Event('input', { bubbles: true }));
    return input.value === ${JSON.stringify(value)};
  })()`);
  check(ok, `Inspector input ${testId} set`);
}

async function shadowClick(testId) {
  const result = await evalJs(`(() => {
    const sh = ${SHADOW};
    const el = sh && sh.querySelector('[data-testid="${testId}"]');
    if (!el) return 'missing';
    if (el.disabled) return 'disabled';
    el.click();
    return 'ok';
  })()`);
  if (result !== 'ok') throw new Error(`click ${testId} failed: ${result}`);
}

async function uiSnapshot() {
  return evalJs(`(() => {
    const sh = ${SHADOW};
    if (!sh) return null;
    const text = (id) => sh.querySelector('[data-testid="' + id + '"]')?.textContent?.trim() || '';
    const rows = [...sh.querySelectorAll('[data-testid="events-table"] tbody tr')].map((r) => r.innerText);
    const cursor = text('cursor-label');
    const cursorAfter = (cursor.match(/cursor after:\\s*([0-9]+)/) || [])[1] || null;
    const complete = (cursor.match(/complete:\\s*(true|false)/) || [])[1] || null;
    const follow = (cursor.match(/follow:\\s*(true|false)/) || [])[1] || null;
    const cancel = sh.querySelector('[data-testid="cancel-button"]');
    return {
      catching_up: Boolean(sh.querySelector('[data-testid="catching-up"]')),
      catching_up_text: text('catching-up'),
      state: text('status-state'),
      terminal: text('status-terminal'),
      cursor_after: cursorAfter,
      complete,
      follow,
      result_state: text('result-state'),
      result_output_ids: text('result-output-ids'),
      result_not_ready: text('result-not-ready'),
      cancel_disabled: Boolean(cancel && cancel.disabled),
      event_rows: rows,
      event_seqs: rows.map((r) => r.split('\\t')[0]),
      token_pos4: text('token-pos-4'),
      boot_error: text('boot-error'),
      action_error: text('action-error'),
    };
  })()`);
}

async function assertNoContradiction(snap, label) {
  check(Boolean(snap), `${label}: panel snapshot readable`);
  if (snap.result_state && snap.result_state !== '') {
    check(
      snap.terminal === 'true' && ['succeeded', 'cancelled', 'failed', 'timed_out', 'interrupted'].includes(snap.state),
      `${label}: ready/settled result never shown with nonterminal snapshot`,
    );
  }
}

// CDP Fetch response-stage interception. All matching responses are resumed except the one held by holdNext().
let activeRunId = '';
let holdRule = null;
let continueMethod = 'Fetch.continueResponse';
const fetchLog = {
  paused: [],
  held: [],
  resumed: [],
  continue_method: continueMethod,
};

async function resumeFetch(requestId) {
  const params = { requestId };
  if (continueMethod === 'Fetch.continueResponse') {
    try {
      await send('Fetch.continueResponse', params);
      fetchLog.resumed.push(requestId);
      return;
    } catch (err) {
      if (!String(err.message || err).includes('was not found')) throw err;
      continueMethod = 'Fetch.continueRequest';
      fetchLog.continue_method = continueMethod;
    }
  }
  await send('Fetch.continueRequest', params);
  fetchLog.resumed.push(requestId);
}

async function onRequestPaused(params) {
  const url = new URL(params.request.url);
  const method = params.request.method || '';
  fetchLog.paused.push({
    requestId: params.requestId,
    method,
    path: url.pathname,
    search: url.search,
    stage: 'response',
    status: params.responseStatusCode || null,
  });
  const isStatus =
    activeRunId !== '' &&
    method === 'GET' &&
    url.pathname === `/diag/v1/runs/${activeRunId}`;
  const isEvents =
    activeRunId !== '' &&
    method === 'GET' &&
    url.pathname === `/diag/v1/runs/${activeRunId}/events`;
  const isResult =
    activeRunId !== '' &&
    method === 'GET' &&
    url.pathname === `/diag/v1/runs/${activeRunId}/result`;
  if (
    holdRule &&
    !holdRule.paused &&
    ((holdRule.kind === 'events' && isEvents) ||
      (holdRule.kind === 'status' && isStatus) ||
      (holdRule.kind === 'result' && isResult))
  ) {
    holdRule.paused = params;
    holdRule.heldMeta = {
      path: url.pathname,
      search: url.search,
      status: params.responseStatusCode || null,
      requestId: params.requestId,
    };
    fetchLog.held.push(holdRule.heldMeta);
    holdRule.resolve(params);
    return; // Held at response stage until explicitly resumed.
  }
  await resumeFetch(params.requestId);
}

cdp.on('Fetch.requestPaused', onRequestPaused);

function holdNext(kind, timeout = 10000) {
  return new Promise((resolve, reject) => {
    const rule = { kind, paused: null, heldMeta: null, resolve: null };
    const timer = setTimeout(() => {
      if (holdRule === rule) holdRule = null;
      reject(new Error(`timeout holding ${kind} response`));
    }, timeout);
    rule.resolve = (params) => {
      clearTimeout(timer);
      holdRule = rule;
      resolve(params);
    };
    holdRule = rule;
  });
}

async function resumeHeld(params) {
  // Resume only this held pause; a newly armed holdNext() for the next response remains intact.
  await resumeFetch(params.requestId);
}

async function enableFetch(runId) {
  activeRunId = runId;
  await send('Fetch.enable', {
    patterns: [
      { urlPattern: `*/diag/v1/runs/${runId}/events*`, requestStage: 'Response' },
      { urlPattern: `*/diag/v1/runs/${runId}/result`, requestStage: 'Response' },
      { urlPattern: `*/diag/v1/runs/${runId}`, requestStage: 'Response' },
    ],
  });
}

async function disableFetch() {
  activeRunId = '';
  holdRule = null;
  await send('Fetch.disable');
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
    shadowPredicate(`sh.querySelectorAll('[data-testid="operations-table"] tbody tr').length === 7 && sh.querySelector('[data-testid="start-iq-button"]') && !sh.querySelector('[data-testid="start-iq-button"]').disabled`),
    12000,
    'Inspector ready with fake IQ adapter',
  );
}

async function startHeldIqRun(requestId) {
  await shadowSetInput('request-id-input', requestId);
  await shadowSetInput('raw-input-ids-input', '101,102,103');
  await shadowSetInput('max-new-tokens-input', '2');
  await shadowClick('start-iq-button');
  await waitFor(
    shadowPredicate(`sh.querySelector('[data-testid="status-state"]')?.textContent.trim() === 'running' && sh.querySelector('[data-testid="status-terminal"]')?.textContent.trim() === 'false' && sh.querySelector('[data-testid="token-pos-3"]')?.textContent.includes('201') && (sh.querySelector('[data-testid="cursor-label"]')?.textContent || '').includes('cursor after: 3') && (sh.querySelector('[data-testid="cursor-label"]')?.textContent || '').includes('complete: false') && /^run_[0-9a-f]+$/.test(sh.querySelector('[data-testid="snapshot-run-id"]')?.textContent.trim() || '')`),
    12000,
    `run ${requestId} held at token201 cursor3`,
  );
  const runId = await evalJs(`${SHADOW}.querySelector('[data-testid="snapshot-run-id"]')?.textContent.trim()`);
  await sleep(320); // let any in-flight polling tick settle before enabling Fetch holds
  return runId;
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
await send('Page.addScriptToEvaluateOnNewDocument', { source: tracerScript(arg('chat-token', 'fixture-chat-token')) });
await send('Page.navigate', { url: `${origin}/` });
await openInspector();

const evidence = {
  scenario: 'read-reconciliation',
  origin,
  completion: {},
  cancellation: {},
  cancellation_old_result: {},
  result_hold_completion: {},
  result_hold_second_cancel: {},
  follow_paused: {},
};

// ---------------------------------------------------------------------------
// Scenario 1: completion occurs between status -> events read -> result read.
// Hold the old events response at cursor 3/incomplete; let the IQ child finish;
// release old events; result is ready; hold the retry status response and inspect
// the intermediate catching-up render; then release and assert convergence.
// ---------------------------------------------------------------------------
fs.rmSync(iqBarrierFile, { force: true });
const run1 = await startHeldIqRun(`fix-complete-${Date.now()}`);
await enableFetch(run1);
const eventsHold1Promise = holdNext('events');
const oldEvents1 = await eventsHold1Promise;
check(
  oldEvents1.responseStatusCode === 200 &&
    new URL(oldEvents1.request.url).pathname === `/diag/v1/runs/${run1}/events` &&
    new URL(oldEvents1.request.url).searchParams.get('after') === '3',
  'completion: old events response held at after=3 before delivery',
);
const oldEvents1Body = await send('Fetch.getResponseBody', { requestId: oldEvents1.requestId });
const oldEvents1Parsed = JSON.parse(oldEvents1Body.base64Encoded ? Buffer.from(oldEvents1Body.body, 'base64').toString('utf8') : oldEvents1Body.body);
check(oldEvents1Parsed.complete === false && oldEvents1Parsed.next_cursor === '3', 'completion: held old events body is cursor 3 / incomplete');

fs.writeFileSync(iqBarrierFile, 'release\n', 'utf8');
const service1Terminal = await waitServiceTerminal(run1, 'succeeded');
check(service1Terminal.terminal === true && service1Terminal.cursors.high_seq === '5', 'completion: service finished at cursor 5 while old events response held');

const statusHold1Promise = holdNext('status');
await resumeHeld(oldEvents1);
const oldStatus1 = await statusHold1Promise;
check(
  oldStatus1.responseStatusCode === 200 &&
    new URL(oldStatus1.request.url).pathname === `/diag/v1/runs/${run1}`,
  'completion: retry status response held for intermediate inspection',
);
const intermediate1 = await uiSnapshot();
check(intermediate1.catching_up === true && intermediate1.catching_up_text.includes('Catching up'), 'completion: intermediate render shows explicit catching-up state');
check(intermediate1.cancel_disabled === true, 'completion: Cancel is disabled during catching-up');
await assertNoContradiction(intermediate1, 'completion intermediate');
check(
  intermediate1.state === 'running' &&
    intermediate1.terminal === 'false' &&
    intermediate1.cursor_after === '3' &&
    intermediate1.complete === 'false' &&
    intermediate1.result_state !== 'succeeded',
  `completion: intermediate view retains previous consistent revision with no ready-success contradiction (${JSON.stringify(intermediate1)})`,
);
evidence.completion = {
  run_id: run1,
  old_events: { status: oldEvents1.responseStatusCode, next_cursor: oldEvents1Parsed.next_cursor, complete: oldEvents1Parsed.complete },
  service_terminal: { state: service1Terminal.state, cursors: service1Terminal.cursors },
  held_retry_status: { status: oldStatus1.responseStatusCode, path: new URL(oldStatus1.request.url).pathname },
  intermediate: intermediate1,
};

await resumeHeld(oldStatus1);
await waitFor(
  shadowPredicate(`sh.querySelector('[data-testid="status-state"]')?.textContent.trim() === 'succeeded' && sh.querySelector('[data-testid="status-terminal"]')?.textContent.trim() === 'true' && (sh.querySelector('[data-testid="cursor-label"]')?.textContent || '').includes('cursor after: 5') && (sh.querySelector('[data-testid="cursor-label"]')?.textContent || '').includes('complete: true') && sh.querySelector('[data-testid="result-state"]')?.textContent.trim() === 'succeeded' && (sh.querySelector('[data-testid="result-output-ids"]')?.textContent || '').includes('201, 202') && !sh.querySelector('[data-testid="catching-up"]') && sh.querySelector('[data-testid="cancel-button"]')?.disabled === true`),
  12000,
  'completion: final consistent live view after status release',
);
await waitFor(shadowPredicate(`sh.querySelectorAll('[data-testid="events-table"] tbody tr').length === 5`), 4000, 'completion: 5 final event rows');
const final1 = await uiSnapshot();
check(final1.state === 'succeeded' && final1.terminal === 'true' && final1.cursor_after === '5' && final1.complete === 'true', 'completion: terminal snapshot and final event cursor converge');
check(final1.result_state === 'succeeded' && final1.result_output_ids.includes('201, 202'), 'completion: terminal result [201,202] converges with snapshot/final cursor');
check(final1.catching_up === false && final1.cancel_disabled === true, 'completion: catching-up clears and Cancel stays disabled once terminal');
check(
  final1.event_rows.filter((r) => /\tstate\t/.test(r)).length === 3 &&
    final1.event_rows.filter((r) => /\ttoken\t/.test(r)).length === 2 &&
    !final1.event_rows.some((r) => /\t(layer_begin|layer_end|cpu|copy|kernel|wait)\t/.test(r)),
  'completion: final rendered event rows are exact state/state/token/token/state',
);
evidence.completion.intermediate = intermediate1;
evidence.completion.final = final1;
await disableFetch();

// ---------------------------------------------------------------------------
// Scenario 2: cancellation occurs between reads.
// Hold old events response at cursor 3/incomplete; click explicit Cancel while
// the old tick is awaiting events; service reaches cancelled; release old events;
// hold retry status response and assert intermediate never regresses the
// acknowledged cancellation to running; release and assert cancelled convergence.
// ---------------------------------------------------------------------------
fs.rmSync(iqBarrierFile, { force: true });
const run2 = await startHeldIqRun(`fix-cancel-${Date.now()}`);
await enableFetch(run2);
const eventsHold2Promise = holdNext('events');
const oldEvents2 = await eventsHold2Promise;
check(
  oldEvents2.responseStatusCode === 200 &&
    new URL(oldEvents2.request.url).pathname === `/diag/v1/runs/${run2}/events` &&
    new URL(oldEvents2.request.url).searchParams.get('after') === '3',
  'cancellation: old events response held at after=3 before delivery',
);
const beforeCancel = await uiSnapshot();
check(beforeCancel.state === 'running' && beforeCancel.cancel_disabled === false, 'cancellation: Cancel enabled on live running snapshot before cancel');
await shadowClick('cancel-button');
await waitFor(
  shadowPredicate(`(sh.querySelector('[data-testid="status-state"]')?.textContent.trim() === 'cancelling' || sh.querySelector('[data-testid="status-state"]')?.textContent.trim() === 'cancelled') && sh.querySelector('[data-testid="cancel-button"]')?.disabled === true`),
  8000,
  'cancellation: explicit Cancel acknowledged in UI',
);
const acknowledged = await uiSnapshot();
const service2Terminal = await waitServiceTerminal(run2, 'cancelled');
check(service2Terminal.terminal === true && service2Terminal.state === 'cancelled', 'cancellation: service reached cancelled while old events response held');
const acknowledgedState = acknowledged.state;
const statusHold2Promise = holdNext('status');
await resumeHeld(oldEvents2);
const oldStatus2 = await statusHold2Promise;
check(
  oldStatus2.responseStatusCode === 200 &&
    new URL(oldStatus2.request.url).pathname === `/diag/v1/runs/${run2}`,
  'cancellation: retry status response held for intermediate inspection',
);
const intermediate2 = await uiSnapshot();
check(intermediate2.catching_up === true && intermediate2.catching_up_text.includes('Catching up'), 'cancellation: intermediate render shows catching-up state');
check(intermediate2.cancel_disabled === true, 'cancellation: Cancel remains disabled during catching-up');
check(
  intermediate2.state === acknowledgedState || intermediate2.state === 'cancelled' || intermediate2.state === 'cancelling',
  `cancellation: acknowledged cancellation does not regress to running (state=${intermediate2.state}, ack=${acknowledgedState})`,
);
check(
  intermediate2.state !== 'running' && intermediate2.state !== 'accepted',
  'cancellation: old running snapshot/events never regress acknowledged cancellation',
);
await assertNoContradiction(intermediate2, 'cancellation intermediate');
check(intermediate2.result_state !== 'succeeded', 'cancellation: no succeeded result appears during cancellation catch-up');
evidence.cancellation = {
  run_id: run2,
  before_cancel: beforeCancel,
  acknowledged: acknowledged,
  old_events: { status: oldEvents2.responseStatusCode, next_cursor: '3', complete: false },
  service_terminal: { state: service2Terminal.state, cursors: service2Terminal.cursors },
  held_retry_status: { status: oldStatus2.responseStatusCode, path: new URL(oldStatus2.request.url).pathname },
  intermediate: intermediate2,
};

await resumeHeld(oldStatus2);
await waitFor(
  shadowPredicate(`sh.querySelector('[data-testid="status-state"]')?.textContent.trim() === 'cancelled' && sh.querySelector('[data-testid="status-terminal"]')?.textContent.trim() === 'true' && (sh.querySelector('[data-testid="cursor-label"]')?.textContent || '').includes('cursor after: 5') && (sh.querySelector('[data-testid="cursor-label"]')?.textContent || '').includes('complete: true') && sh.querySelector('[data-testid="result-state"]')?.textContent.trim() === 'cancelled' && (sh.querySelector('[data-testid="result-output-ids"]')?.textContent || '').includes('201') && !(sh.querySelector('[data-testid="result-output-ids"]')?.textContent || '').includes('202') && !sh.querySelector('[data-testid="catching-up"]') && sh.querySelector('[data-testid="cancel-button"]')?.disabled === true`),
  12000,
  'cancellation: final consistent cancelled live view',
);
await waitFor(shadowPredicate(`sh.querySelectorAll('[data-testid="events-table"] tbody tr').length === 5`), 4000, 'cancellation: 5 final event rows');
const final2 = await uiSnapshot();
check(final2.state === 'cancelled' && final2.terminal === 'true' && final2.cursor_after === '5' && final2.complete === 'true', 'cancellation: terminal cancelled snapshot and cursor converge');
check(final2.result_state === 'cancelled' && final2.result_output_ids.includes('201') && !final2.result_output_ids.includes('202'), 'cancellation: partial result preserves only token 201');
check(final2.token_pos4.includes('pending / not emitted'), 'cancellation: no fabricated second token');
check(final2.catching_up === false && final2.cancel_disabled === true, 'cancellation: catching-up clears and Cancel remains disabled');
const cancelText = final2.event_rows.join('\n');
check(cancelText.includes('state=cancelling') && cancelText.includes('state=cancelled'), 'cancellation: final events show cancelling then cancelled');
check(final2.event_rows.filter((r) => /\tstate\t/.test(r) && r.includes('terminal=true')).length === 1, 'cancellation: exactly one terminal event row');
check(!final2.event_rows.some((r) => r.includes('state=succeeded')), 'cancellation: no succeeded terminal event');
evidence.cancellation.final = final2;
await disableFetch();

// ---------------------------------------------------------------------------
// Stronger acknowledged-cancellation regression: hold an old not_ready result
// response from the running revision, acknowledge Cancel meanwhile, then release
// old result. Old snapshot/events/result must never regress the acknowledged
// cancellation to running.
// ---------------------------------------------------------------------------
fs.rmSync(iqBarrierFile, { force: true });
const run4 = await startHeldIqRun(`fix-cancel-old-${Date.now()}`);
await enableFetch(run4);
const oldEvents4Promise = holdNext('events');
const oldEvents4 = await oldEvents4Promise;
check(
  oldEvents4.responseStatusCode === 200 &&
    new URL(oldEvents4.request.url).searchParams.get('after') === '3',
  'old-result cancellation: old events response held at after=3',
);
const oldResult4Promise = holdNext('result');
await resumeHeld(oldEvents4);
const oldResult4 = await oldResult4Promise;
check(
  oldResult4.responseStatusCode === 200 &&
    new URL(oldResult4.request.url).pathname === `/diag/v1/runs/${run4}/result`,
  'old-result cancellation: old result response held from running revision',
);
const oldResult4Body = await send('Fetch.getResponseBody', { requestId: oldResult4.requestId });
const oldResult4Parsed = JSON.parse(oldResult4Body.base64Encoded ? Buffer.from(oldResult4Body.body, 'base64').toString('utf8') : oldResult4Body.body);
check(oldResult4Parsed.status === 'not_ready' && oldResult4Parsed.state === 'running', 'old-result cancellation: held old result is not_ready/running');
await shadowClick('cancel-button');
await waitFor(
  shadowPredicate(`(sh.querySelector('[data-testid="status-state"]')?.textContent.trim() === 'cancelling' || sh.querySelector('[data-testid="status-state"]')?.textContent.trim() === 'cancelled') && sh.querySelector('[data-testid="cancel-button"]')?.disabled === true`),
  8000,
  'old-result cancellation: Cancel acknowledged while old result held',
);
const ack4 = await uiSnapshot();
check(
  (ack4.state === 'cancelling' || ack4.state === 'cancelled') && ack4.cancel_disabled === true,
  'old-result cancellation: Cancel acknowledged while old result held',
);
const service4Terminal = await waitServiceTerminal(run4, 'cancelled');
const statusHold4Promise = holdNext('status');
await resumeHeld(oldResult4);
const oldStatus4 = await statusHold4Promise;
check(
  oldStatus4.responseStatusCode === 200 &&
    new URL(oldStatus4.request.url).pathname === `/diag/v1/runs/${run4}`,
  'old-result cancellation: retry status held for intermediate inspection',
);
const intermediate4 = await uiSnapshot();
check(intermediate4.catching_up === true && intermediate4.cancel_disabled === true, 'old-result cancellation: catching-up shown and Cancel disabled');
check(
  intermediate4.state !== 'running' && intermediate4.state !== 'accepted',
  `old-result cancellation: acknowledged cancellation never regressed to older running snapshot/result (state=${intermediate4.state})`,
);
check(intermediate4.result_state !== 'succeeded', 'old-result cancellation: no succeeded result during catch-up');
evidence.cancellation_old_result = {
  run_id: run4,
  acknowledged: ack4,
  held_old_result: { status: oldResult4.responseStatusCode, body_status: oldResult4Parsed.status, body_state: oldResult4Parsed.state },
  service_terminal: { state: service4Terminal.state, cursors: service4Terminal.cursors },
  intermediate: intermediate4,
};
await resumeHeld(oldStatus4);
await waitFor(
  shadowPredicate(`sh.querySelector('[data-testid="status-state"]')?.textContent.trim() === 'cancelled' && sh.querySelector('[data-testid="status-terminal"]')?.textContent.trim() === 'true' && (sh.querySelector('[data-testid="cursor-label"]')?.textContent || '').includes('cursor after: 5') && (sh.querySelector('[data-testid="cursor-label"]')?.textContent || '').includes('complete: true') && sh.querySelector('[data-testid="result-state"]')?.textContent.trim() === 'cancelled' && (sh.querySelector('[data-testid="result-output-ids"]')?.textContent || '').includes('201') && !(sh.querySelector('[data-testid="result-output-ids"]')?.textContent || '').includes('202') && !sh.querySelector('[data-testid="catching-up"]') && sh.querySelector('[data-testid="cancel-button"]')?.disabled === true`),
  12000,
  'old-result cancellation: final consistent cancelled view',
);
const final4 = await uiSnapshot();
check(final4.event_rows.length === 5 && final4.event_rows.filter((r) => /\tstate\t/.test(r) && r.includes('terminal=true')).length === 1, 'old-result cancellation: final cancelled events exact with one terminal');
evidence.cancellation_old_result.final = final4;
await disableFetch();

// ---------------------------------------------------------------------------
// Review-165-fixes exact regression 1a: old running status held, normal
// completion, fresh events page delivered (terminal evidence visible), next
// result response held. Intermediate DOM must show catching-up and Cancel
// disabled in the same render, then retain that state after a failed result read.
// ---------------------------------------------------------------------------
fs.rmSync(iqBarrierFile, { force: true });
const run5 = await startHeldIqRun(`fix-result-hold-complete-${Date.now()}`);
await enableFetch(run5);
const statusHold5Promise = holdNext('status');
const oldStatus5 = await statusHold5Promise;
check(
  oldStatus5.responseStatusCode === 200 &&
    new URL(oldStatus5.request.url).pathname === `/diag/v1/runs/${run5}`,
  'result-hold completion: old running status response held',
);
const oldStatus5Parsed = await heldResponseJson(oldStatus5);
check(
  oldStatus5Parsed.state === 'running' && oldStatus5Parsed.terminal === false && oldStatus5Parsed.cursors.high_seq === '3',
  'result-hold completion: held status body is running cursor 3',
);

fs.writeFileSync(iqBarrierFile, 'release\n', 'utf8');
const service5Terminal = await waitServiceTerminal(run5, 'succeeded');
const resultHold5Promise = holdNext('result');
await resumeHeld(oldStatus5);
const heldResult5 = await resultHold5Promise;
check(
  heldResult5.responseStatusCode === 200 &&
    new URL(heldResult5.request.url).pathname === `/diag/v1/runs/${run5}/result`,
  'result-hold completion: fresh result response held after terminal events',
);
const heldResult5Parsed = await heldResponseJson(heldResult5);
check(
  heldResult5Parsed.status === 'ready' &&
    heldResult5Parsed.result &&
    heldResult5Parsed.result.state === 'succeeded' &&
    heldResult5Parsed.result.output_ids.includes(202),
  'result-hold completion: held result body is ready succeeded [201,202]',
);
await sleep(450);
const intermediate5 = await uiSnapshot();
check(
  intermediate5.catching_up === true && intermediate5.catching_up_text.includes('Catching up'),
  'result-hold completion: catching-up shown while terminal events and result hold',
);
check(
  intermediate5.cancel_disabled === true,
  'result-hold completion: Cancel disabled in same render as visible terminal event',
);
check(
  intermediate5.cursor_after === '5' &&
    intermediate5.complete === 'true' &&
    intermediate5.event_rows.some((r) => /\tstate\t/.test(r) && r.includes('terminal=true') && r.includes('state=succeeded')),
  'result-hold completion: fresh terminal event page is visible with complete cursor 5',
);
check(
  intermediate5.state === 'running' &&
    intermediate5.terminal === 'false' &&
    intermediate5.result_state === '' &&
    intermediate5.result_not_ready !== '',
  `result-hold completion: older snapshot/result revision is explicitly marked catching up (${JSON.stringify(intermediate5)})`,
);
await assertNoContradiction(intermediate5, 'result-hold completion intermediate');

const statusHold5AfterFailPromise = holdNext('status');
await send('Fetch.failRequest', { requestId: heldResult5.requestId, errorReason: 'Failed' });
const statusHold5AfterFail = await statusHold5AfterFailPromise;
check(
  statusHold5AfterFail.responseStatusCode === 200 &&
    new URL(statusHold5AfterFail.request.url).pathname === `/diag/v1/runs/${run5}`,
  'result-hold completion: next status held after failed result read',
);
await sleep(120);
const failedRead5 = await uiSnapshot();
check(
  failedRead5.catching_up === true && failedRead5.cancel_disabled === true,
  'result-hold completion: catching-up and Cancel disabled remain after failed result read',
);
check(
  failedRead5.state === 'running' &&
    failedRead5.terminal === 'false' &&
    failedRead5.result_state === '' &&
    failedRead5.cursor_after === '5' &&
    failedRead5.complete === 'true' &&
    failedRead5.event_rows.some((r) => /\tstate\t/.test(r) && r.includes('terminal=true') && r.includes('state=succeeded')),
  'result-hold completion: failed result read preserves terminal evidence without contradiction',
);
await assertNoContradiction(failedRead5, 'result-hold completion failed read');

await resumeHeld(statusHold5AfterFail);
await waitFor(
  shadowPredicate(`sh.querySelector('[data-testid="status-state"]')?.textContent.trim() === 'succeeded' && sh.querySelector('[data-testid="status-terminal"]')?.textContent.trim() === 'true' && (sh.querySelector('[data-testid="cursor-label"]')?.textContent || '').includes('cursor after: 5') && (sh.querySelector('[data-testid="cursor-label"]')?.textContent || '').includes('complete: true') && sh.querySelector('[data-testid="result-state"]')?.textContent.trim() === 'succeeded' && (sh.querySelector('[data-testid="result-output-ids"]')?.textContent || '').includes('201, 202') && !sh.querySelector('[data-testid="catching-up"]') && sh.querySelector('[data-testid="cancel-button"]')?.disabled === true`),
  12000,
  'result-hold completion: convergence after failed result read',
);
const final5 = await uiSnapshot();
check(final5.catching_up === false && final5.cancel_disabled === true, 'result-hold completion: catches-up then converges with Cancel disabled');
evidence.result_hold_completion = {
  run_id: run5,
  held_old_status: { state: oldStatus5Parsed.state, terminal: oldStatus5Parsed.terminal, cursors: oldStatus5Parsed.cursors },
  service_terminal: { state: service5Terminal.state, cursors: service5Terminal.cursors },
  held_result: { status: heldResult5Parsed.status, state: heldResult5Parsed.result.state, output_ids: heldResult5Parsed.result.output_ids },
  intermediate: intermediate5,
  after_failed_read: failedRead5,
  final: final5,
};
await disableFetch();

// ---------------------------------------------------------------------------
// Review-165-fixes exact regression 1b: second authenticated fixture client
// cancels while old running status is held; fresh terminal events page arrives
// and ready result is held. Intermediate DOM must show catching-up and Cancel
// disabled with terminal evidence visible, then converge to cancelled [201].
// ---------------------------------------------------------------------------
fs.rmSync(iqBarrierFile, { force: true });
const run6 = await startHeldIqRun(`fix-result-hold-cancel-${Date.now()}`);
await enableFetch(run6);
const statusHold6Promise = holdNext('status');
const oldStatus6 = await statusHold6Promise;
check(
  oldStatus6.responseStatusCode === 200 &&
    new URL(oldStatus6.request.url).pathname === `/diag/v1/runs/${run6}`,
  'result-hold second cancel: old running status response held',
);
const oldStatus6Parsed = await heldResponseJson(oldStatus6);
check(
  oldStatus6Parsed.state === 'running' && oldStatus6Parsed.terminal === false && oldStatus6Parsed.cursors.high_seq === '3',
  'result-hold second cancel: held status body is running cursor 3',
);
const secondCancel = await apiPost(`/runs/${run6}/cancel`, { request_id: `second-cancel-${Date.now()}` });
check(secondCancel.status === 200, 'result-hold second cancel: second authenticated fixture client cancellation accepted');
const service6Terminal = await waitServiceTerminal(run6, 'cancelled');
const resultHold6Promise = holdNext('result');
await resumeHeld(oldStatus6);
const heldResult6 = await resultHold6Promise;
check(
  heldResult6.responseStatusCode === 200 &&
    new URL(heldResult6.request.url).pathname === `/diag/v1/runs/${run6}/result`,
  'result-hold second cancel: ready cancelled result response held after terminal events',
);
const heldResult6Parsed = await heldResponseJson(heldResult6);
check(
  heldResult6Parsed.status === 'ready' &&
    heldResult6Parsed.result &&
    heldResult6Parsed.result.state === 'cancelled' &&
    heldResult6Parsed.result.output_ids.includes(201) &&
    !heldResult6Parsed.result.output_ids.includes(202),
  'result-hold second cancel: held result body is ready cancelled [201]',
);
await sleep(450);
const intermediate6 = await uiSnapshot();
check(
  intermediate6.catching_up === true && intermediate6.catching_up_text.includes('Catching up'),
  'result-hold second cancel: catching-up shown while terminal events and result hold',
);
check(
  intermediate6.cancel_disabled === true,
  'result-hold second cancel: Cancel disabled in same render as visible terminal event',
);
check(
  intermediate6.cursor_after === '5' &&
    intermediate6.complete === 'true' &&
    intermediate6.event_rows.some((r) => /\tstate\t/.test(r) && r.includes('terminal=true') && r.includes('state=cancelled')),
  'result-hold second cancel: visible terminal event page shows cancelled complete cursor 5',
);
check(
  intermediate6.state === 'running' &&
    intermediate6.terminal === 'false' &&
    intermediate6.result_state === '' &&
    intermediate6.result_not_ready !== '',
  `result-hold second cancel: older snapshot/result revision is explicitly marked catching up (${JSON.stringify(intermediate6)})`,
);
await assertNoContradiction(intermediate6, 'result-hold second cancel intermediate');
evidence.result_hold_second_cancel = {
  run_id: run6,
  held_old_status: { state: oldStatus6Parsed.state, terminal: oldStatus6Parsed.terminal, cursors: oldStatus6Parsed.cursors },
  second_cancel: { status: secondCancel.status, body_state: secondCancel.data.state },
  service_terminal: { state: service6Terminal.state, cursors: service6Terminal.cursors },
  held_result: {
    status: heldResult6Parsed.status,
    state: heldResult6Parsed.result.state,
    output_ids: heldResult6Parsed.result.output_ids,
  },
  intermediate: intermediate6,
};
await resumeHeld(heldResult6);
await waitFor(
  shadowPredicate(`sh.querySelector('[data-testid="status-state"]')?.textContent.trim() === 'cancelled' && sh.querySelector('[data-testid="status-terminal"]')?.textContent.trim() === 'true' && (sh.querySelector('[data-testid="cursor-label"]')?.textContent || '').includes('cursor after: 5') && (sh.querySelector('[data-testid="cursor-label"]')?.textContent || '').includes('complete: true') && sh.querySelector('[data-testid="result-state"]')?.textContent.trim() === 'cancelled' && (sh.querySelector('[data-testid="result-output-ids"]')?.textContent || '').includes('201') && !(sh.querySelector('[data-testid="result-output-ids"]')?.textContent || '').includes('202') && !sh.querySelector('[data-testid="catching-up"]') && sh.querySelector('[data-testid="cancel-button"]')?.disabled === true`),
  12000,
  'result-hold second cancel: final consistent cancelled view',
);
const final6 = await uiSnapshot();
check(
  final6.catching_up === false && final6.cancel_disabled === true && final6.terminal === 'true',
  'result-hold second cancel: convergence clears catch-up and keeps Cancel disabled',
);
check(
  final6.event_rows.filter((r) => /\tstate\t/.test(r) && r.includes('terminal=true')).length === 1 &&
    !final6.event_rows.some((r) => r.includes('state=succeeded')),
  'result-hold second cancel: exactly one terminal cancelled event row',
);
evidence.result_hold_second_cancel.final = final6;
await disableFetch();

// ---------------------------------------------------------------------------
// Follow paused must not fetch events while snapshot/result reconcile; when
// resumed, valid event progress advances to final cursor and completes.
// ---------------------------------------------------------------------------
fs.rmSync(iqBarrierFile, { force: true });
const run3 = await startHeldIqRun(`fix-follow-${Date.now()}`);
await shadowClick('follow-button');
await waitFor(
  shadowPredicate(`(sh.querySelector('[data-testid="follow-button"]')?.textContent || '').includes('Resume follow') && (sh.querySelector('[data-testid="cursor-label"]')?.textContent || '').includes('follow: false')`),
  4000,
  'follow paused',
);
await sleep(320);
const eventsBeforePauseRelease = await evalJs(`window.__q4smHarnessNet.requests.filter((r) => r.path === ${JSON.stringify(`/diag/v1/runs/${run3}/events`)}).length`);
fs.writeFileSync(iqBarrierFile, 'release\n', 'utf8');
const service3Terminal = await waitServiceTerminal(run3, 'succeeded');
await waitFor(
  shadowPredicate(`sh.querySelector('[data-testid="status-state"]')?.textContent.trim() === 'succeeded' && sh.querySelector('[data-testid="status-terminal"]')?.textContent.trim() === 'true' && sh.querySelector('[data-testid="result-state"]')?.textContent.trim() === 'succeeded' && (sh.querySelector('[data-testid="result-output-ids"]')?.textContent || '').includes('201, 202') && (sh.querySelector('[data-testid="cursor-label"]')?.textContent || '').includes('cursor after: 3') && (sh.querySelector('[data-testid="cursor-label"]')?.textContent || '').includes('complete: false') && !sh.querySelector('[data-testid="catching-up"]')`),
  10000,
  'paused follow: snapshot/result reconcile without advancing events',
);
const paused = await uiSnapshot();
const eventsAfterPauseRelease = await evalJs(`window.__q4smHarnessNet.requests.filter((r) => r.path === ${JSON.stringify(`/diag/v1/runs/${run3}/events`)}).length`);
check(paused.follow === 'false' && paused.state === 'succeeded' && paused.terminal === 'true', 'paused follow: terminal snapshot and result reconcile while follow remains paused');
check(paused.cursor_after === '3' && paused.complete === 'false' && paused.event_rows.length === 3, 'paused follow: event cursor/progress deliberately stays paused');
check(eventsAfterPauseRelease === eventsBeforePauseRelease, 'paused follow: no events read issued while follow paused');
check(paused.result_state === 'succeeded' && paused.result_output_ids.includes('201, 202') && paused.cancel_disabled === true && paused.catching_up === false, 'paused follow: ready result consistent with terminal snapshot, Cancel disabled');
evidence.follow_paused = {
  run_id: run3,
  service_terminal: { state: service3Terminal.state, cursors: service3Terminal.cursors },
  events_before_release: eventsBeforePauseRelease,
  events_after_release: eventsAfterPauseRelease,
  paused,
};
await shadowClick('follow-button');
await waitFor(
  shadowPredicate(`(sh.querySelector('[data-testid="follow-button"]')?.textContent || '').includes('Pause follow') && (sh.querySelector('[data-testid="cursor-label"]')?.textContent || '').includes('cursor after: 5') && (sh.querySelector('[data-testid="cursor-label"]')?.textContent || '').includes('complete: true') && sh.querySelectorAll('[data-testid="events-table"] tbody tr').length === 5 && !sh.querySelector('[data-testid="catching-up"]')`),
  10000,
  'resumed follow advances to final cursor and completes',
);
const resumed = await uiSnapshot();
check(resumed.follow === 'true' && resumed.result_state === 'succeeded' && resumed.result_output_ids.includes('201, 202') && resumed.cancel_disabled === true, 'resumed follow: final cursor and result converge consistently');
evidence.follow_paused.resumed = resumed;
await disableFetch();

const exceptions = cdp.events.filter((e) => e.method === 'Runtime.exceptionThrown');
check(exceptions.length === 0, 'read reconciliation: no uncaught browser exceptions');
const consoleErrors = cdp.events.filter((e) => e.method === 'Runtime.consoleAPICalled' && e.params.type === 'error');
check(consoleErrors.length === 0, 'read reconciliation: no browser console errors');
evidence.fetch = fetchLog;
evidence.checks = {
  completion: true,
  cancellation: true,
  no_regression: true,
  result_hold_completion: true,
  result_hold_second_cancel: true,
};
writeJson(outFile, evidence);
console.log('ALL_INSPECTOR_READ_RECONCILE_CHECKS_PASS');
cdp.close();
