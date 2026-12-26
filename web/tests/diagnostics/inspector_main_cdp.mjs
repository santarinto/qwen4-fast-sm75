import fs from 'node:fs';
import path from 'node:path';
import {
  connectCdp,
  sleep,
  check,
  arg,
  requiredArg,
  tracerScript,
  writeJson,
  waitJson,
  readJsonLines,
  redactedNetworkSummary,
} from './inspector_common.mjs';

const cdpport = Number(arg('cdp-port', '9345'));
const origin = new URL(requiredArg('url')).origin;
const barrierFile = requiredArg('barrier-file');
const simBarrierFile = arg('sim-barrier-file', barrierFile);
const chatBarrierFile = requiredArg('chat-barrier-file');
const syncDir = requiredArg('sync-dir');
const requestLog = requiredArg('request-log');
const screenshotDesktop = arg('screenshot-desktop');
const screenshotMobile = arg('screenshot-mobile');
const networkOut = requiredArg('network-out');
const chatToken = arg('chat-token', 'fixture-chat-token');

fs.mkdirSync(syncDir, { recursive: true });
fs.rmSync(barrierFile, { force: true });
fs.rmSync(simBarrierFile, { force: true });
fs.rmSync(chatBarrierFile, { force: true });
fs.rmSync(syncDir, { recursive: true, force: true });
fs.mkdirSync(syncDir, { recursive: true });

const cdp = await connectCdp(cdpport);
const { send, evalJs, waitFor, pressKey, screenshot } = cdp;

// Capture actual browser event/result response bodies via CDP for durable full-response comparison with MCP.
const captureResponseBodies = [];
const capturePromises = [];
const requestUrlsById = new Map();
const responseStatusById = new Map();
cdp.on('Network.requestWillBeSent', (params) => {
  requestUrlsById.set(params.requestId, params.request.url);
});
cdp.on('Network.responseReceived', (params) => {
  responseStatusById.set(params.requestId, params.response.status);
});
cdp.on('Network.loadingFinished', (params) => {
  const rawUrl = requestUrlsById.get(params.requestId);
  if (!rawUrl) return;
  let parsedUrl;
  try {
    parsedUrl = new URL(rawUrl);
  } catch {
    return;
  }
  if (parsedUrl.origin !== origin) return;
  if (!/^\/diag\/v1\/runs\/run_[0-9a-f]+\/(events|result)$/.test(parsedUrl.pathname)) return;
  const status = responseStatusById.get(params.requestId) || null;
  const promise = send('Network.getResponseBody', { requestId: params.requestId })
    .then((r) => {
      const text = r.base64Encoded ? Buffer.from(r.body, 'base64').toString('utf8') : r.body;
      let body;
      try {
        body = JSON.parse(text);
      } catch {
        return;
      }
      captureResponseBodies.push({
        path: parsedUrl.pathname,
        search: parsedUrl.search,
        status,
        body,
      });
    })
    .catch(() => undefined);
  capturePromises.push(promise);
});

const SHADOW = `document.querySelector('#inspectorHost')?.shadowRoot`;
const shadowPredicate = (body) => `(() => { const sh = ${SHADOW}; if (!sh) return false; const root = sh.querySelector('[data-testid="inspector-root"]'); if (!root || root.dataset.inspectorOpen !== 'true') return false; return (${body}); })()`;

async function net() {
  return evalJs(`JSON.parse(JSON.stringify(window.__q4smHarnessNet || { requests: [], maxActive: {}, active: {} }))`);
}

async function setInput(value) {
  return evalJs(`(() => {
    const inp = document.querySelector('#input');
    if (!inp) return false;
    const setter = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value').set;
    setter.call(inp, ${JSON.stringify(value)});
    inp.dispatchEvent(new Event('input', { bubbles: true }));
    return inp.value === ${JSON.stringify(value)};
  })()`);
}

async function sendChat(text) {
  check(await setInput(text), `composer accepts chat text: ${text.slice(0, 24)}`);
  const ok = await evalJs(`(() => {
    const b = document.querySelector('#sendBtn');
    if (!b || b.disabled) return false;
    b.click();
    return true;
  })()`);
  check(ok, 'chat send control clickable');
}

async function waitChatHeld(label) {
  await waitFor(
    `(() => { const a = [...document.querySelectorAll('.msg.assistant')].at(-1); return Boolean(window.__qwen4 && window.__qwen4.state.stream && a && a.querySelector('details.thought .tb')?.textContent.includes('Fixture reasoning') && a.querySelector('.assistant-body')?.textContent.includes('Fixture') && !a.querySelector('.assistant-body')?.textContent.includes('reply.')); })()`,
    10000,
    `chat held split stream (${label})`,
  );
}

async function releaseChat() {
  fs.writeFileSync(chatBarrierFile, 'release\n', 'utf8');
}

async function chatClearDraft() {
  check(await setInput(''), 'composer cleared to expose Stop control');
}

async function chatStop() {
  await chatClearDraft();
  const ok = await evalJs(`(() => {
    const b = document.querySelector('#sendBtn');
    if (!b || !b.classList.contains('stop')) return false;
    b.click();
    return true;
  })()`);
  check(ok, 'chat Stop control aborts only the chat stream');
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
  check(result === 'ok', `Inspector control ${testId} clicked (${result})`);
}

async function shadowText() {
  return evalJs(`${SHADOW}?.textContent || ''`);
}

async function shadowClickButtonWithText(text) {
  const result = await evalJs(`(() => {
    const sh = ${SHADOW};
    if (!sh) return 'missing';
    const b = [...sh.querySelectorAll('button')].find((x) => x.textContent.trim().includes(${JSON.stringify(text)}));
    if (!b) return 'missing';
    if (b.disabled) return 'disabled';
    b.click();
    return 'ok';
  })()`);
  check(result === 'ok', `Inspector button containing "${text}" clicked (${result})`);
}

async function openInspectorViaButton() {
  const ok = await evalJs(`(() => {
    const b = document.querySelector('#inspectorBtn');
    if (!b || b.hidden || b.disabled) return false;
    b.click();
    return true;
  })()`);
  check(ok, 'header Inspector button clickable');
  await waitFor(shadowPredicate(`sh.querySelectorAll('[data-testid="operations-table"] tbody tr').length === 7 && sh.querySelector('[data-testid="transport-note"]')`), 12000, 'Inspector panel ready');
  await waitFor(`document.activeElement === document.querySelector('#inspectorHost') && ${SHADOW}?.activeElement?.getAttribute('data-testid') === 'inspector-close'`, 4000, 'focus inside Inspector');
}

async function closeInspectorViaButton() {
  await shadowClick('inspector-close');
  await waitFor(`document.querySelector('#inspectorHost')?.hidden === true && document.querySelector('#inspectorBtn')?.getAttribute('aria-expanded') === 'false'`, 4000, 'Inspector closed');
}

function diagRequests(requests) {
  return requests.filter((r) => r.path.startsWith('/diag/') || r.path === '/lab');
}

await send('Page.enable');
await send('Runtime.enable');
await send('Network.enable');
await send('Log.enable');
await send('Emulation.setDeviceMetricsOverride', {
  width: 1280,
  height: 900,
  deviceScaleFactor: 1,
  mobile: false,
});
await send('Page.addScriptToEvaluateOnNewDocument', { source: tracerScript(chatToken) });
await send('Page.navigate', { url: `${origin}/#token=${encodeURIComponent(chatToken)}` });
await waitFor(
  `document.querySelector('#inspectorBtn') && !document.querySelector('#inspectorBtn').hidden && document.querySelector('#statusRow')?.classList.contains('online') && window.__qwen4`,
  12000,
  'fixture shell health + Inspector fixture signal',
);

const scrubbed = await evalJs(`({
  href: location.href,
  hash: location.hash,
  search: location.search,
  pathname: location.pathname,
  token: localStorage.getItem('qwen4_fast_token'),
  apiUrl: document.querySelector('#apiUrl')?.textContent,
})`);
check(scrubbed.pathname === '/' && scrubbed.hash === '' && scrubbed.search === '', '#token is scrubbed from URL/history');
check(scrubbed.token === chatToken, 'synthetic #token captured into chat localStorage only');
check(scrubbed.apiUrl === `${origin}/v1`, 'chat API URL remains rooted at original origin /v1');
check(!JSON.stringify(scrubbed).includes('#token='), 'scrubbed URL carries no token fragment');

// Before any explicit Inspector open: no asset, /lab or diagnostic traffic.
let n0 = await net();
check(!n0.requests.some((r) => r.path.startsWith('/inspector-assets/') || r.path === '/lab' || r.path.startsWith('/diag/')), 'fixture health alone causes zero asset/lab/diagnostics traffic');
check(await evalJs(`document.querySelector('#inspectorHost').shadowRoot === null && document.querySelector('#inspectorHost').hidden === true`), 'Inspector remains unmounted and hidden before explicit open');

// Hold a split fixture chat stream open while inspecting separate runs.
const prompt1 = 'fixture prompt one with synthetic marker';
await sendChat(prompt1);
await waitChatHeld('first');
check(await evalJs(`document.querySelector('.msg.user .bubble-user')?.textContent.includes(${JSON.stringify(prompt1)})`), 'chat user message/history is mounted');
check(await evalJs(`window.__qwen4.WS.currentId === window.__qwen4.WS.draft?.id || Boolean(window.__qwen4.WS.currentId)`), 'chat workspace saved selected conversation');
check(await evalJs(`document.querySelectorAll('#sbList .row').length >= 1`), 'chat history row rendered in sidebar');
const draftText = 'unsaved draft stays here while chat streams';
check(await setInput(draftText), 'chat draft entered while stream held');
check(await evalJs(`window.__qwen4.state.stream !== null && document.querySelector('#sendBtn').classList.contains('stop') === false`), 'non-empty draft keeps queue control while stream held');

// Open Inspector from header entry while chat stream stays open.
await openInspectorViaButton();
check(await evalJs(`!document.querySelector('#inspectorHost').hidden && document.querySelector('#inspectorBtn').getAttribute('aria-expanded') === 'true'`), 'header entry opens Inspector');
const layout = await evalJs(`(() => {
  const h = document.querySelector('#inspectorHost');
  const app = document.querySelector('.app').getBoundingClientRect();
  const hr = h.getBoundingClientRect();
  const root = h.shadowRoot.querySelector('[data-testid="inspector-root"]');
  return { pos: getComputedStyle(h).position, hostW: hr.width, appW: app.width, iw: innerWidth, role: root.getAttribute('role'), modal: root.getAttribute('aria-modal'), layout: root.dataset.layout, shadowOpen: h.shadowRoot.querySelectorAll('[data-testid="inspector-root"]').length };
})()`);
check(layout.pos !== 'fixed' && layout.hostW >= 300 && layout.appW > 250 && layout.hostW + layout.appW <= layout.iw + 1, 'desktop Inspector is a nonmodal split panel beside chat');
check(layout.role === 'complementary' && layout.modal === null && layout.layout === 'split', 'desktop Inspector exposes complementary split semantics');
check(layout.shadowOpen === 1 && await evalJs(`document.querySelector('#inspectorHost').shadowRoot.querySelectorAll('[data-testid="inspector-root"]').length === 1`), 'single Inspector root mounted');
const inspText = await shadowText();
check(inspText.includes('Diagnostics Inspector') && inspText.includes('Fixture-only offline view') && inspText.includes('never a chat trace'), 'Inspector labels fixture-only non-correlated view');
check(inspText.includes('Actual transport: bounded cursor reads') && inspText.includes('SSE exists separately'), 'Inspector reports actual bounded cursor transport and separate SSE');
check(!/tok\/s|tokens\/s/i.test(inspText), 'Inspector does not invent throughput or speed claims');
check((await evalJs(`${SHADOW}.querySelector('[data-testid="source-badges"]')?.textContent.includes('SIMULATED SOURCE — NOT A MODEL RUN')`)), 'Inspector shows simulated source warning');
check(await evalJs(`document.querySelector('#input').value === ${JSON.stringify(draftText)} && window.__qwen4.state.stream !== null`), 'opening Inspector preserves chat draft and held stream');
check(await evalJs(`(() => { const a = [...document.querySelectorAll('.msg.assistant')].at(-1); return !a?.querySelector('.assistant-body')?.textContent.includes('reply.') && document.querySelector('#thread').textContent.includes(${JSON.stringify(prompt1)}); })()`), 'opening Inspector preserves conversation history and held content');

let n1 = await net();
const reqsAfterOpen = n1.requests;
check(reqsAfterOpen.filter((r) => r.path === '/lab').length === 1, 'first open fetches same-origin /lab once for bootstrap cookie');
check(reqsAfterOpen.filter((r) => r.path === '/diag/v1/session').length === 1, 'first open exchanges one diagnostics session');
check(reqsAfterOpen.filter((r) => r.path === '/diag/v1/capabilities').length === 1, 'capabilities fetched once after session');
check(!reqsAfterOpen.some((r) => r.path.startsWith('/q4sm/') || r.path.includes('token=')), 'Inspector uses root-relative paths and no token URL');
for (const r of diagRequests(reqsAfterOpen)) {
  check(!r.headers.authorization_present, `no chat Authorization on ${r.method} ${r.path}`);
  if (r.path === '/diag/v1/session') check(!r.headers.csrf_present, 'session exchange sends no CSRF header');
}

// Context/telemetry popover while chat held and Inspector open; Escape closes topmost popover only.
const telemetryBefore = reqsAfterOpen.filter((r) => r.path === '/v1/telemetry').length;
await evalJs(`document.querySelector('#ctxBtn').click()`);
await waitFor(`!document.querySelector('#ctxPop').hidden && document.querySelector('#ctxPop .tele-grid') && document.querySelector('#ctxPop').textContent.includes('Conversation') && document.querySelector('#ctxPop').textContent.includes('Backend')`, 4000, 'context popover renders');
await waitFor(`window.__q4smHarnessNet.requests.filter((r) => r.path === '/v1/telemetry').length > ${telemetryBefore}`, 4000, 'context popover triggers telemetry refresh');
check(await evalJs(`document.querySelector('#ctxPop').textContent.includes('Syntax') === false && document.querySelector('#ctxPop').textContent.includes('System prompt')`), 'context popover renders live context breakdown');
await pressKey('Escape');
await waitFor(`document.querySelector('#ctxPop').hidden === true`, 3000, 'Escape closes topmost context popover');
check(await evalJs(`!document.querySelector('#inspectorHost').hidden && ${SHADOW}.querySelector('[data-testid="inspector-root"]')?.dataset.inspectorOpen === 'true'`), 'Escape on topmost popover leaves Inspector open');

// Start three-input, two-output fake IQ run from Inspector while chat is held.
const requestId = `inspector-iq-${Date.now()}`;
await shadowSetInput('request-id-input', requestId);
await shadowSetInput('raw-input-ids-input', '101,102,103');
await shadowSetInput('max-new-tokens-input', '2');
await shadowClick('start-iq-button');
await waitFor(
  shadowPredicate(`(sh.querySelector('[data-testid="status-state"]')?.textContent.trim() === 'running' || sh.querySelector('[data-testid="status-state"]')?.textContent.trim() === 'accepted') && sh.querySelector('[data-testid="status-terminal"]')?.textContent.trim() === 'false' && sh.querySelector('[data-testid="token-pos-3"]')?.textContent.includes('201') && sh.querySelector('[data-testid="source-badges"]')?.textContent.includes('FAKE IQ STDIO CHILD') && /^run_[0-9a-f]+$/.test(sh.querySelector('[data-testid="snapshot-run-id"]')?.textContent.trim() || '')`),
  12000,
  'Inspector IQ run held at token 201 before DONE',
);
const uiRunId = await evalJs(`${SHADOW}.querySelector('[data-testid="snapshot-run-id"]')?.textContent.trim()`);
check(/^run_[0-9a-f]+$/.test(uiRunId), 'Inspector selected UI-started IQ run id');
check(await evalJs(`${SHADOW}.querySelector('[data-testid="token-pos-4"]')?.textContent.includes('pending / not emitted')`), 'no second IQ token before DONE');
check(await evalJs(`${SHADOW}.querySelector('[data-testid="result-state"]')?.textContent.trim() !== 'succeeded'`), 'no terminal success before DONE');
const iqRowsBefore = await evalJs(`[...${SHADOW}.querySelectorAll('[data-testid="events-table"] tbody tr')].map(r => r.innerText)`);
check(iqRowsBefore.length === 3 && iqRowsBefore.some((r) => /\tstate\t/.test(r)) && iqRowsBefore.some((r) => /\ttoken\t/.test(r)), 'IQ UI event rows are accepted/token before DONE');
check(!iqRowsBefore.some((r) => /\t(layer_begin|layer_end|cpu|copy|kernel|wait)\t/.test(r)), 'IQ UI invents no layer/cpu/copy/kernel rows');
check(await evalJs(`(() => { const a = [...document.querySelectorAll('.msg.assistant')].at(-1); return document.querySelector('#input').value === ${JSON.stringify(draftText)} && window.__qwen4.state.stream !== null && !a?.querySelector('.assistant-body')?.textContent.includes('reply.'); })()`), 'held chat and draft remain intact while IQ run held');
const nIqStart = await net();
const startIqReq = nIqStart.requests.filter((r) => r.method === 'POST' && r.path === '/diag/v1/runs').at(-1);
check(Boolean(startIqReq && startIqReq.status === 202 && startIqReq.headers.csrf_present && !startIqReq.headers.authorization_present), 'Inspector run_start POST uses CSRF and no chat credential');
writeJson(path.join(syncDir, 'ui_started.json'), {
  run_id: uiRunId,
  request_id: requestId,
  token_visible_before_done: true,
  complete: false,
  input_ids: [101, 102, 103],
  max_new_tokens: 2,
  event_rows: iqRowsBefore,
});
const observed = await waitJson(path.join(syncDir, 'mcp_observed.json'), 20000);
check(observed.run_id === uiRunId && observed.token_visible_before_done === true && observed.terminal === false, 'real stdio MCP observes the same UI-started IQ run and token before DONE');
check(await evalJs(`${SHADOW}.querySelector('[data-testid="token-pos-3"]')?.textContent.includes('201') && ${SHADOW}.querySelector('[data-testid="status-terminal"]')?.textContent.trim() === 'false'`), 'Inspector still holds same IQ run before DONE while MCP observed');

// Release only through test fixture barrier; require exact [201,202] and terminal result.
fs.writeFileSync(barrierFile, 'release\n', 'utf8');
await waitFor(
  shadowPredicate(`sh.querySelector('[data-testid="status-terminal"]')?.textContent.trim() === 'true' && sh.querySelector('[data-testid="result-state"]')?.textContent.trim() === 'succeeded' && sh.querySelector('[data-testid="token-pos-4"]')?.textContent.includes('202') && (sh.querySelector('[data-testid="result-output-ids"]')?.textContent || '').includes('201, 202') && sh.querySelectorAll('[data-testid="events-table"] tbody tr').length === 5`),
  12000,
  'Inspector IQ terminal completion',
);
const outIds = await evalJs(`${SHADOW}.querySelector('[data-testid="result-output-ids"]')?.textContent.trim() || ''`);
check(outIds.includes('201, 202'), 'Inspector result shows exact fake IQ final output IDs [201,202]');
const iqRowsAfter = await evalJs(`[...${SHADOW}.querySelectorAll('[data-testid="events-table"] tbody tr')].map(r => r.innerText)`);
check(iqRowsAfter.length === 5, `IQ UI has 5 event rows after DONE (got ${iqRowsAfter.length}: ${JSON.stringify(iqRowsAfter)})`);
check(iqRowsAfter.filter((r) => /\tstate\t/.test(r)).length === 3 && iqRowsAfter.filter((r) => /\ttoken\t/.test(r)).length === 2, 'IQ UI shows accepted/running/2 tokens/succeeded');
check(!iqRowsAfter.some((r) => /\t(layer_begin|layer_end|cpu|copy|kernel|wait)\t/.test(r)), 'IQ UI has no fabricated layer/device records');
const resultText = await shadowText();
check(resultText.includes('Offline fake IQ stdio child result only') && resultText.includes('no layer or device timing'), 'IQ result labels offline fake child and no timing claim');
check(await evalJs(`(() => { const a = [...document.querySelectorAll('.msg.assistant')].at(-1); return document.querySelector('#input').value === ${JSON.stringify(draftText)} && window.__qwen4.state.stream !== null && !a?.querySelector('.assistant-body')?.textContent.includes('reply.'); })()`), 'split chat stays held while IQ run completes');
writeJson(path.join(syncDir, 'ui_completed.json'), {
  run_id: uiRunId,
  output_ids: [201, 202],
  ui_output_text: outIds,
  complete: true,
  event_rows: iqRowsAfter,
});

// Complete held split chat: reasoning/content/usage/timings/[DONE] and telemetry refresh.
await releaseChat();
await waitFor(
  `(() => { const a = [...document.querySelectorAll('.msg.assistant')].at(-1); return window.__qwen4.state.stream === null && a && a.querySelector('.assistant-body')?.textContent.includes('Fixture reply.') && a.querySelector('details.thought .tb')?.textContent.includes('Fixture reasoning'); })()`,
  12000,
  'split chat stream completes with reasoning and content after DONE',
);
check(await evalJs(`(() => { const a = [...document.querySelectorAll('.msg.assistant')].at(-1); return a?.querySelector('.assistant-body')?.textContent.includes('Fixture reply.') && a?.querySelector('details.thought .tb')?.textContent.includes('Fixture reasoning'); })()`), 'split chat stream completes with reasoning and content after DONE');
const chatStats = await evalJs(`[...document.querySelectorAll('.msg.assistant')].at(-1)?.querySelector('.msg-stats')?.textContent || ''`);
check(chatStats.includes('2 tok') && chatStats.includes('12.5 tok/s') && chatStats.includes('prefill 100 tok/s'), 'chat stats show fixture usage and timing values');
check(chatStats.includes('high') && chatStats.includes('TTFT'), 'chat stats show effort and client TTFT');
check(await evalJs(`(() => { const a = [...document.querySelectorAll('.msg.assistant')].at(-1); return !a?.querySelector('.err-box') && a?.querySelector('.caret') === null; })()`), 'chat has no error and stream caret is cleared at DONE');
await waitFor(`!document.querySelector('#telePill').hidden && document.querySelector('#teleVal')?.textContent.trim() === '12.5' && document.querySelector('#telePill').classList.contains('idle') && document.querySelector('#statusRow').classList.contains('online')`, 5000, 'telemetry refresh after chat completion');
check(await evalJs(`!document.querySelector('#telePill').hidden && document.querySelector('#teleVal')?.textContent.trim() === '12.5' && document.querySelector('#telePill').classList.contains('idle') && document.querySelector('#statusRow').classList.contains('online')`), 'telemetry refresh after chat completion');
check(await evalJs(`document.querySelector('#input').value === ${JSON.stringify(draftText)}`), 'draft survives chat completion and Inspector open');
const nChat1 = await net();
check(nChat1.requests.filter((r) => r.path === '/v1/telemetry').length >= 3, 'telemetry refresh performed multiple synthetic fixture reads');

// Reverse direction: real SDK MCP starts fake IQ run held at token 201; Inspector selects and cancels.
fs.rmSync(barrierFile, { force: true });
writeJson(path.join(syncDir, 'reverse_ready.json'), { request_id_hint: `mcp-reverse-${Date.now()}` });
const reverseStarted = await waitJson(path.join(syncDir, 'reverse_started.json'), 25000);
const reverseRunId = reverseStarted.run_id;
check(typeof reverseRunId === 'string' && reverseRunId.startsWith('run_') && reverseRunId !== uiRunId, 'MCP-started reverse run id received');
check(reverseStarted.token1_visible === true && reverseStarted.complete === false, 'MCP-started reverse run held at token 201');

// Hold a third chat stream while cancelling the reverse diagnostic run.
fs.rmSync(chatBarrierFile, { force: true });
await sendChat('third chat held during reverse cancel');
await waitChatHeld('third');
await shadowClick('refresh-button');
await waitFor(shadowPredicate(`sh.querySelector('[data-testid="run-list"]')?.textContent.includes(${JSON.stringify(reverseRunId)})`), 8000, 'reverse run listed in Inspector');
await shadowClickButtonWithText(`Select ${reverseRunId}`);
await waitFor(
  shadowPredicate(`sh.querySelector('[data-testid="snapshot-run-id"]')?.textContent.trim() === ${JSON.stringify(reverseRunId)} && sh.querySelector('[data-testid="status-state"]')?.textContent.trim() === 'running' && sh.querySelector('[data-testid="token-pos-3"]')?.textContent.includes('201') && sh.querySelector('[data-testid="status-terminal"]')?.textContent.trim() === 'false'`),
  10000,
  'reverse run selected and running at token 201',
);
check(await evalJs(`${SHADOW}.querySelector('[data-testid="token-pos-4"]')?.textContent.includes('pending / not emitted')`), 'reverse run has no second token before UI cancel');
await shadowClick('cancel-button');
await waitFor(
  shadowPredicate(`sh.querySelector('[data-testid="status-state"]')?.textContent.trim() === 'cancelled' && sh.querySelector('[data-testid="status-terminal"]')?.textContent.trim() === 'true' && sh.querySelector('[data-testid="result-state"]')?.textContent.trim() === 'cancelled' && (sh.querySelector('[data-testid="result-output-ids"]')?.textContent || '').includes('201') && !(sh.querySelector('[data-testid="result-output-ids"]')?.textContent || '').includes('202') && (sh.querySelector('[data-testid="events-table"]')?.textContent || '').includes('state=cancelling') && (sh.querySelector('[data-testid="events-table"]')?.textContent || '').includes('state=cancelled')`),
  12000,
  'UI cancel reaches cancelled partial result',
);
const reverseText = await shadowText();
const cancelRows = await evalJs(`[...${SHADOW}.querySelectorAll('[data-testid="events-table"] tbody tr')].map(r => r.innerText)`);
check(reverseText.includes('state=cancelling') && reverseText.includes('state=cancelled') && !reverseText.includes('state=succeeded'), `reverse cancel shows cancelling->cancelled with no succeeded terminal (${JSON.stringify(cancelRows)})`);
check(await evalJs(`${SHADOW}.querySelector('[data-testid="token-pos-4"]')?.textContent.includes('pending / not emitted')`), 'reverse cancel fabricates no second token');
check(cancelRows.filter((r) => /\tstate\t/.test(r) && r.includes('terminal=true')).length === 1, 'reverse cancelled run has exactly one terminal event row');
check(await evalJs(`(() => { const a = [...document.querySelectorAll('.msg.assistant')].at(-1); return window.__qwen4.state.stream !== null && !a?.querySelector('.assistant-body')?.textContent.includes('reply.'); })()`), 'Inspector cancel leaves concurrent held chat stream untouched');
const nAfterCancel = await net();
const cancelReqs = nAfterCancel.requests.filter((r) => r.method === 'POST' && r.path === `/diag/v1/runs/${reverseRunId}/cancel`);
check(cancelReqs.length === 1 && cancelReqs[0].status === 200 && cancelReqs[0].headers.csrf_present && !cancelReqs[0].headers.authorization_present, 'explicit cancel targets exactly one diagnostic id with CSRF and no chat credential');
await releaseChat();
await waitFor(`(() => { const a = [...document.querySelectorAll('.msg.assistant')].at(-1); return window.__qwen4.state.stream === null && a?.querySelector('.assistant-body')?.textContent.includes('Fixture reply.'); })()`, 10000, 'third chat completes after reverse cancel');
writeJson(path.join(syncDir, 'reverse_cancelled.json'), {
  run_id: reverseRunId,
  state: 'cancelled',
  partial_output_ids: [201],
});

// Chat abort direction must not cancel a diagnostic run; repeat simulator.
fs.rmSync(simBarrierFile, { force: true });
fs.rmSync(chatBarrierFile, { force: true });
await sendChat('fourth chat to abort independently');
await waitChatHeld('fourth');
const simRequestId = `inspector-sim-${Date.now()}`;
await shadowSetInput('request-id-input', simRequestId);
await shadowClick('start-button');
await waitFor(
  shadowPredicate(`(sh.querySelector('[data-testid="status-state"]')?.textContent.trim() === 'running' || sh.querySelector('[data-testid="status-state"]')?.textContent.trim() === 'accepted') && sh.querySelector('[data-testid="status-terminal"]')?.textContent.trim() === 'false' && sh.querySelector('[data-testid="token-pos-2"]')?.textContent.includes('201') && sh.querySelector('[data-testid="source-badges"]')?.textContent.includes('SIMULATED SOURCE — NOT A MODEL RUN')`),
  12000,
  'simulator run held after token 201',
);
const simRunId = await evalJs(`${SHADOW}.querySelector('[data-testid="snapshot-run-id"]')?.textContent.trim()`);
check(/^run_[0-9a-f]+$/.test(simRunId), 'Inspector selected simulator run id');
const simBefore = await shadowText();
check(simBefore.includes('Kernel timing: unavailable') && simBefore.includes('simulated logical tick') && simBefore.includes('Synthetic fixture result only') === false, 'simulator labels kernel unavailable and simulated ticks before result');
await chatStop();
await waitFor(`(() => { const a = [...document.querySelectorAll('.msg.assistant')].at(-1); return window.__qwen4.state.stream === null && a?.querySelector('.msg-stats')?.textContent.includes('stopped'); })()`, 6000, 'chat abort completes independently');
check(await evalJs(`(() => { const a = [...document.querySelectorAll('.msg.assistant')].at(-1); const t = a?.querySelector('.assistant-body')?.textContent || ''; return t.includes('Fixture') && !t.includes('reply.'); })()`), 'aborted chat keeps only partial first content and no reply/DONE content');
check(await evalJs(`${SHADOW}.querySelector('[data-testid="snapshot-run-id"]')?.textContent.trim() === ${JSON.stringify(simRunId)} && ${SHADOW}.querySelector('[data-testid="status-terminal"]')?.textContent.trim() === 'false' && ${SHADOW}.querySelector('[data-testid="token-pos-2"]')?.textContent.includes('201')`), 'chat abort leaves simulator run running');
fs.writeFileSync(simBarrierFile, 'release\n', 'utf8');
await waitFor(
  shadowPredicate(`sh.querySelector('[data-testid="status-terminal"]')?.textContent.trim() === 'true' && sh.querySelector('[data-testid="result-state"]')?.textContent.trim() === 'succeeded' && (sh.querySelector('[data-testid="result-output-ids"]')?.textContent || '').includes('201, 202')`),
  12000,
  'simulator completes after barrier release',
);
check(await evalJs(`Boolean(${shadowPredicate(`sh.querySelector('[data-testid="status-terminal"]')?.textContent.trim() === 'true' && sh.querySelector('[data-testid="result-state"]')?.textContent.trim() === 'succeeded' && (sh.querySelector('[data-testid="result-output-ids"]')?.textContent || '').includes('201, 202')`)})`), 'simulator completes after barrier release');
const simText = await shadowText();
check(simText.includes('simulated logical tick') && simText.includes('Kernel timing: unavailable') && simText.includes('Synthetic fixture result only'), 'simulator result shows explicit simulated ticks, kernel unavailable and synthetic-only');
check(simText.includes('never a trace or correlation of the open chat'), 'Inspector denies chat correlation');

// Desktop screenshot with Inspector open and simulator result.
if (screenshotDesktop) {
  const bytes = await screenshot(screenshotDesktop);
  console.log('PASS desktop screenshot written', bytes);
}

// Stale update guard: rapid selection change keeps the last selected run only.
await shadowClick('refresh-button');
await waitFor(shadowPredicate(`sh.querySelector('[data-testid="run-list"]')?.textContent.includes(${JSON.stringify(uiRunId)}) && sh.querySelector('[data-testid="run-list"]')?.textContent.includes(${JSON.stringify(reverseRunId)})`), 6000, 'multiple retained runs visible');
const rapid = await evalJs(`(() => {
  const sh = ${SHADOW};
  const btns = [...sh.querySelectorAll('[data-testid="run-list"] button')];
  const b1 = btns.find((b) => b.textContent.includes(${JSON.stringify(uiRunId)}));
  const b2 = btns.find((b) => b.textContent.includes(${JSON.stringify(reverseRunId)}));
  if (!b1 || !b2) return false;
  b1.click();
  b2.click();
  return true;
})()`);
check(rapid, 'rapid run selection clicks dispatched');
await waitFor(shadowPredicate(`sh.querySelector('[data-testid="snapshot-run-id"]')?.textContent.trim() === ${JSON.stringify(reverseRunId)} && sh.querySelector('[data-testid="status-state"]')?.textContent.trim() === 'cancelled'`), 6000, 'last selected run wins without stale update');
await sleep(600);
check(await evalJs(`${SHADOW}.querySelector('[data-testid="snapshot-run-id"]')?.textContent.trim() === ${JSON.stringify(reverseRunId)} && ${SHADOW}.querySelector('[data-testid="status-state"]')?.textContent.trim() === 'cancelled'`), 'stale selected-run response does not overwrite later selection');

// Three open/close cycles with keyboard, palette, focus return and no duplicate subscriptions.
const cycleDraft = 'cycle draft stays in composer';
check(await setInput(cycleDraft), 'cycle draft entered');
await closeInspectorViaButton();
check(await evalJs(`document.activeElement === document.querySelector('#inspectorBtn')`), 'close button returns focus to header Inspector trigger');
const closedNet = await net();
const diagCountAtClose = diagRequests(closedNet.requests).length;
await sleep(700);
let afterCloseNet = await net();
check(diagRequests(afterCloseNet.requests).length === diagCountAtClose, 'closing Inspector detaches observation: zero diagnostics traffic while closed');
check(afterCloseNet.requests.filter((r) => r.path === '/diag/v1/session').length === 1, 'closing/reopening keeps one in-memory shell session');
check(await evalJs(`document.querySelector('#input').value === ${JSON.stringify(cycleDraft)}`), 'closing Inspector preserves chat draft');

await openInspectorViaButton();
await sleep(500);
const diagWhileOpen = diagRequests((await net()).requests).length;
check(diagWhileOpen > diagCountAtClose, 'reopening resumes observation using existing session');
await pressKey('Escape');
await waitFor(`document.querySelector('#inspectorHost')?.hidden === true && document.querySelector('#inspectorBtn')?.getAttribute('aria-expanded') === 'false'`, 4000, 'Escape closes Inspector');
check(await evalJs(`document.activeElement === document.querySelector('#inspectorBtn')`), 'Escape close returns focus to header Inspector trigger');
const escapeClosedNet = await net();
const diagCountAtEscapeClose = diagRequests(escapeClosedNet.requests).length;
await sleep(700);
check(diagRequests((await net()).requests).length === diagCountAtEscapeClose, 'closed after Escape: zero diagnostics traffic');
check((await net()).requests.filter((r) => r.path === '/diag/v1/session').length === 1, 'Escape close/open cycle does not re-exchange session');

// Third entry: command palette action.
await evalJs(`document.querySelector('#inspectorBtn').focus()`);
await send('Input.dispatchKeyEvent', { type: 'rawKeyDown', key: 'k', code: 'KeyK', windowsVirtualKeyCode: 75, nativeVirtualKeyCode: 75, modifiers: 2 });
await send('Input.dispatchKeyEvent', { type: 'keyUp', key: 'k', code: 'KeyK', windowsVirtualKeyCode: 75, nativeVirtualKeyCode: 75, modifiers: 2 });
await waitFor(`Boolean(document.querySelector('#palette'))`, 4000, 'command palette opens');
await evalJs(`(() => {
  const inp = document.querySelector('#palette input');
  const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
  setter.call(inp, 'Inspector');
  inp.dispatchEvent(new Event('input', { bubbles: true }));
})()`);
await waitFor(`[...document.querySelectorAll('#palette .pal-item')].some(el => el.textContent.includes('Open diagnostics Inspector'))`, 4000, 'palette lists fixture Inspector action');
check(await evalJs(`(() => { const it = [...document.querySelectorAll('#palette .pal-item')].find(el => el.textContent.includes('Open diagnostics Inspector')); if (!it) return false; it.click(); return true; })()`), 'palette action clicked');
await waitFor(shadowPredicate(`sh.querySelectorAll('[data-testid="operations-table"] tbody tr').length === 7`), 8000, 'palette opens Inspector');
check(await evalJs(`Boolean(${shadowPredicate(`sh.querySelectorAll('[data-testid="operations-table"] tbody tr').length === 7 && sh.querySelector('[data-testid="transport-note"]')`)})`), 'palette opens Inspector');
await waitFor(`document.activeElement === document.querySelector('#inspectorHost') && ${SHADOW}?.activeElement?.getAttribute('data-testid') === 'inspector-close'`, 4000, 'palette-opened Inspector manages focus');
check(await evalJs(`!document.querySelector('#palette')`), 'palette closes when opening Inspector');
await pressKey('Escape');
await waitFor(`document.querySelector('#inspectorHost')?.hidden === true`, 4000, 'Escape closes palette-opened Inspector');
check(await evalJs(`document.activeElement === document.querySelector('#inspectorBtn')`), 'palette-opened Inspector close returns focus to header trigger');
await sleep(500);
const afterCycles = await net();
check(afterCycles.requests.filter((r) => r.path === '/diag/v1/session').length === 1 && afterCycles.requests.filter((r) => r.path === '/lab').length === 1, 'three open/close cycles reuse exactly one bootstrap/session');
const cdpModuleRequests = cdp.events
  .filter((e) => e.method === 'Network.requestWillBeSent')
  .map((e) => e.params.request.url)
  .filter((u) => u.includes('/inspector-assets/'));
check(cdpModuleRequests.length === 1 && cdpModuleRequests[0] === `${origin}/inspector-assets/inspector.js`, 'Inspector asset requested lazily exactly once at fixed root-relative URL');

// 390 px focus-managed full-height sheet, resize, Tab trap and Escape focus return.
await send('Emulation.setDeviceMetricsOverride', {
  width: 390,
  height: 844,
  deviceScaleFactor: 1,
  mobile: true,
});
await waitFor(`window.matchMedia('(max-width: 767px)').matches`, 3000, '390px viewport active');
await openInspectorViaButton();
const mobileLayout = await evalJs(`(() => {
  const h = document.querySelector('#inspectorHost');
  const sh = h.shadowRoot;
  const root = sh.querySelector('[data-testid="inspector-root"]');
  const hr = h.getBoundingClientRect();
  const ir = sh.querySelector('.inspector-root');
  return {
    pos: getComputedStyle(h).position,
    width: hr.width,
    height: hr.height,
    iw: innerWidth,
    ih: innerHeight,
    docSW: document.documentElement.scrollWidth,
    rootSW: ir.scrollWidth,
    rootCW: ir.clientWidth,
    role: root.getAttribute('role'),
    modal: root.getAttribute('aria-modal'),
    layout: root.dataset.layout,
  };
})()`);
check(mobileLayout.pos === 'fixed' && Math.abs(mobileLayout.width - 390) <= 1 && mobileLayout.height >= 840, '390px Inspector is a fixed full-height sheet');
check(mobileLayout.role === 'dialog' && mobileLayout.modal === 'true' && mobileLayout.layout === 'sheet', '390px sheet exposes modal dialog semantics');
check(mobileLayout.docSW <= mobileLayout.iw && mobileLayout.rootSW <= mobileLayout.rootCW + 1, '390px sheet has no page or panel horizontal overflow');
for (let i = 0; i < 24; i += 1) {
  await pressKey('Tab');
  const focus = await evalJs(`(() => { const h = document.querySelector('#inspectorHost'); const sh = h && h.shadowRoot; const a = sh && sh.activeElement; return { hostFocused: document.activeElement === h, inside: Boolean(a && sh.querySelector('[data-testid="inspector-root"]')?.contains(a)), tag: a?.tagName || null }; })()`);
  check(focus.hostFocused && focus.inside, `390px focus trap keeps Tab inside sheet (${i + 1})`);
}
await pressKey('Tab', { modifiers: 8 });
const shiftFocus = await evalJs(`(() => { const h = document.querySelector('#inspectorHost'); const sh = h.shadowRoot; const a = sh.activeElement; return document.activeElement === h && Boolean(a && sh.querySelector('[data-testid="inspector-root"]')?.contains(a)); })()`);
check(shiftFocus, '390px Shift+Tab remains inside focus-managed sheet');
if (screenshotMobile) {
  const bytes = await screenshot(screenshotMobile);
  console.log('PASS mobile screenshot written', bytes);
}
await pressKey('Escape');
await waitFor(`document.querySelector('#inspectorHost')?.hidden === true && document.querySelector('#inspectorBtn')?.getAttribute('aria-expanded') === 'false'`, 4000, 'Escape closes 390px sheet');
check(await evalJs(`document.activeElement === document.querySelector('#inspectorBtn')`), '390px sheet close returns focus to header trigger');
await send('Emulation.setDeviceMetricsOverride', {
  width: 1280,
  height: 900,
  deviceScaleFactor: 1,
  mobile: false,
});
await waitFor(`!window.matchMedia('(max-width: 767px)').matches`, 3000, 'desktop viewport restored');
check(await evalJs(`document.querySelector('#input').value === ${JSON.stringify(cycleDraft)} && document.querySelector('#thread').textContent.includes('Fixture reply.')`), 'chat draft and history survive resize/sheet cycles');

// Final network, credential, concurrency and fixture negative checks.
const finalNet = await net();
const requests = finalNet.requests;
const diagAll = diagRequests(requests);
check(requests.every((r) => r.sameOrigin && r.origin === origin), 'all browser fetch requests are same-origin');
check(!requests.some((r) => r.path.startsWith('/q4sm/')), 'no /q4sm/ prefixed or dynamic destination requests');
check(!JSON.stringify(requests).includes(chatToken), 'redacted fetch evidence contains no chat token value');
for (const r of diagAll) {
  check(!r.headers.authorization_present, `redacted evidence: no credential crossover on ${r.method} ${r.path}`);
  check(!r.headers.cookie_header_present, `redacted evidence: no explicit cookie header on ${r.path}`);
}
for (const r of requests.filter((x) => x.path.startsWith('/v1/'))) {
  check(Boolean(r.headers.authorization_matches_fixture_token), `synthetic chat token only on intended chat path ${r.path}`);
  check(!r.headers.csrf_present, `no diagnostic CSRF on chat path ${r.path}`);
}
for (const r of requests.filter((x) => x.method === 'POST' && x.path.startsWith('/diag/v1/') && x.path !== '/diag/v1/session')) {
  check(Boolean(r.headers.csrf_present), `diagnostic write ${r.path} carries CSRF header`);
}
for (const [key, max] of Object.entries(finalNet.maxActive || {})) {
  if (key.includes('/diag/') || key.includes('/lab')) check(max <= 1, `one outstanding read/request per diagnostic key: ${key} max=${max}`);
}
check((finalNet.maxActive['GET /diag/v1/runs'] || 0) <= 1, 'one outstanding runs_list read');
check(Object.entries(finalNet.maxActive).filter(([k]) => k.includes('/diag/v1/runs/') && k.endsWith('/events')).every(([, v]) => v <= 1), 'one outstanding events_read per stream');
check((finalNet.maxActive['GET /diag/v1/session'] || 0) <= 1 && requests.filter((r) => r.path === '/diag/v1/session').length === 1, 'single session exchange in shell');
check(requests.filter((r) => r.path === '/lab').length === 1, 'single lab bootstrap fetch in shell');
check(requests.filter((r) => r.method === 'POST' && r.path === '/diag/v1/runs').length === 2, 'two explicit Inspector-started runs sent (IQ + simulator)');
check(requests.filter((r) => r.path.endsWith('/cancel')).length === 1, 'exactly one explicit diagnostic cancel sent');

// Fixture request log: no denied/unexpected calls and no credential crossover.
const fixtureLog = readJsonLines(requestLog);
check(fixtureLog.length > 0, 'fixture request log recorded browser traffic');
check(!fixtureLog.some((e) => e.route === 'fixture_rejected' || e.route === 'diag_offline' || e.denied_reason), 'fixture harness denied zero browser requests');
for (const e of fixtureLog.filter((x) => x.path.startsWith('/diag/') || x.path === '/lab')) {
  check(!e.authorization_present, `fixture log: no chat credential on ${e.method} ${e.path}`);
}
for (const e of fixtureLog.filter((x) => x.path.startsWith('/v1/'))) {
  check(e.authorization_matches_fixture_token === true, `fixture log: fixture chat token only on ${e.method} ${e.path}`);
}
check(fixtureLog.filter((e) => e.route === 'chat').length === 3, 'fixture served three split chat requests (complete/abort/complete)');
const abortedChat = fixtureLog.find((e) => e.route === 'chat' && e.chat_disconnected === true);
check(Boolean(abortedChat && abortedChat.chat_completed === false), 'fixture records independent chat abort/disconnect');

// Browser console/runtime and external network checks.
const exceptions = cdp.events.filter((e) => e.method === 'Runtime.exceptionThrown');
check(exceptions.length === 0, 'no uncaught browser runtime exceptions');
const consoleErrors = cdp.events.filter((e) => e.method === 'Runtime.consoleAPICalled' && e.params.type === 'error');
check(consoleErrors.length === 0, `no browser console errors (${consoleErrors.length})`);
const cdpRequests = cdp.events
  .filter((e) => e.method === 'Network.requestWillBeSent')
  .map((e) => e.params.request.url)
  .filter((u) => !u.startsWith('data:') && !u.startsWith('blob:'));
const externalCdp = cdpRequests.filter((u) => !u.startsWith(origin));
check(externalCdp.length === 0, `no external-origin network requests (${externalCdp.length})`);
check(cdpRequests.some((u) => u === `${origin}/`), 'real shell served at root URL /');
check(cdpRequests.includes(`${origin}/manifest.webmanifest`), 'manifest requested from absolute root path');
check(!cdpRequests.some((u) => u.includes(chatToken) || u.includes('token=')), 'CDP network URLs carry no token');

// Drain CDP body captures and reconstruct the actual browser-observed UI-run events/result.
let drainedCaptures = 0;
for (let pass = 0; pass < 4; pass += 1) {
  await sleep(80);
  const pendingBatch = capturePromises.slice(drainedCaptures);
  drainedCaptures = capturePromises.length;
  if (pendingBatch.length === 0 && pass > 0) break;
  await Promise.all(pendingBatch);
}
const uiEventsBySeq = new Map();
for (const capture of captureResponseBodies) {
  if (
    capture.path === `/diag/v1/runs/${uiRunId}/events` &&
    capture.body &&
    Array.isArray(capture.body.items)
  ) {
    for (const event of capture.body.items) uiEventsBySeq.set(event.seq, event);
  }
}
const browserCapturedEvents = [...uiEventsBySeq.values()].sort((a, b) => Number(a.seq) - Number(b.seq));
const browserReadyResults = captureResponseBodies.filter(
  (capture) =>
    capture.path === `/diag/v1/runs/${uiRunId}/result` &&
    capture.body &&
    capture.body.status === 'ready' &&
    capture.body.result &&
    capture.body.result.run_id === uiRunId,
);
const browserCapturedResult = browserReadyResults.length
  ? browserReadyResults[browserReadyResults.length - 1].body
  : null;
check(
  browserCapturedEvents.length === 5 &&
    browserCapturedEvents.every((event, index) => Number(event.seq) === index + 1),
  `browser captured actual response records reconstruct 5 ordered events (${browserCapturedEvents.length})`,
);
check(
  Boolean(
    browserCapturedResult &&
      browserCapturedResult.result.state === 'succeeded' &&
      JSON.stringify(browserCapturedResult.result.output_ids) === '[201,202]',
  ),
  'browser captured actual ready result response for the UI run',
);
const browserResponseCaptureSummary = {
  event_response_captures: captureResponseBodies.filter(
    (c) => c.path === `/diag/v1/runs/${uiRunId}/events`,
  ).length,
  ready_result_response_captures: browserReadyResults.length,
  total_run_response_bodies: captureResponseBodies.length,
};

writeJson(networkOut, {
  origin,
  chat_token_redacted: true,
  fetch_requests: redactedNetworkSummary(requests),
  max_active: finalNet.maxActive,
  fixture_request_log: fixtureLog,
  cdp_requests: cdpRequests,
  checks: {
    session_exchanges: requests.filter((r) => r.path === '/diag/v1/session').length,
    lab_bootstrap_fetches: requests.filter((r) => r.path === '/lab').length,
    inspector_module_requests: cdpModuleRequests.length,
    diag_requests: diagAll.length,
    fetch_requests_total: requests.length,
    fixture_requests_total: fixtureLog.length,
    console_errors: consoleErrors.length,
    uncaught_exceptions: exceptions.length,
    external_requests: externalCdp.length,
  },
});
writeJson(path.join(syncDir, 'main_completed.json'), {
  ui_run_id: uiRunId,
  reverse_run_id: reverseRunId,
  sim_run_id: simRunId,
  draft_text: cycleDraft,
  module_requests: cdpModuleRequests,
  browser_captured_events: browserCapturedEvents,
  browser_captured_result: browserCapturedResult,
  browser_response_capture_summary: browserResponseCaptureSummary,
  checks: {
    fixture_log_entries: fixtureLog.length,
    fetch_requests: requests.length,
    max_active: finalNet.maxActive,
  },
});
console.log('ALL_INSPECTOR_MAIN_CDP_CHECKS_PASS');
cdp.close();
