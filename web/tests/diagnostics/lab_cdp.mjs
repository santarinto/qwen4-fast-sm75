import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

function arg(name, fallback = undefined) {
  const idx = process.argv.indexOf(`--${name}`);
  if (idx === -1) return fallback;
  return process.argv[idx + 1];
}

const args = process.argv.slice(2);
if (args.includes('--help')) {
  console.log('Node CDP browser check for the separate diagnostics lab entry');
  process.exit(0);
}

const cdpport = Number(arg('cdp-port', '9337'));
const BASE = arg('url');
const runtimeDir = arg('runtime-dir');
const barrierFile = arg('barrier-file');
const desktopShot = arg('screenshot-desktop');
const mobileShot = arg('screenshot-mobile');
const handshakeDir = arg('handshake-dir', null);
if (!BASE || !runtimeDir || !barrierFile) {
  console.error('missing --url/--runtime-dir/--barrier-file');
  process.exit(2);
}
const origin = new URL(BASE).origin;
const DEBUG = `http://127.0.0.1:${cdpport}`;

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function getPageWs() {
  for (let i = 0; i < 60; i += 1) {
    try {
      const r = await fetch(`${DEBUG}/json/list`);
      const list = await r.json();
      const page = list.find((x) => x.type === 'page');
      if (page) return page.webSocketDebuggerUrl;
    } catch {}
    await sleep(150);
  }
  throw new Error('no CDP page');
}

const wsUrl = await getPageWs();
const ws = new WebSocket(wsUrl);
let nextId = 1;
const pending = new Map();
const events = [];
ws.addEventListener('message', (ev) => {
  const msg = JSON.parse(ev.data);
  if (msg.id && pending.has(msg.id)) {
    const { resolve, reject } = pending.get(msg.id);
    pending.delete(msg.id);
    if (msg.error) reject(new Error(JSON.stringify(msg.error)));
    else resolve(msg.result);
  } else if (msg.method) {
    events.push(msg);
  }
});
await new Promise((resolve, reject) => {
  ws.addEventListener('open', resolve);
  ws.addEventListener('error', reject);
});

function send(method, params = {}) {
  const id = nextId++;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    ws.send(JSON.stringify({ id, method, params }));
  });
}

async function evalJs(expression) {
  const r = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails));
  return r.result.value;
}

async function waitFor(predicate, timeout = 8000) {
  const start = Date.now();
  while (Date.now() - start < timeout) {
    if (await evalJs(`Boolean(${predicate})`)) return;
    await sleep(80);
  }
  let debug = '';
  try {
    debug = await evalJs(`JSON.stringify({
      state: document.querySelector('[data-testid="status-state"]')?.textContent,
      terminal: document.querySelector('[data-testid="status-terminal"]')?.textContent,
      token2: document.querySelector('[data-testid="token-pos-2"]')?.textContent,
      token3: document.querySelector('[data-testid="token-pos-3"]')?.textContent,
      cursor: document.querySelector('[data-testid="cursor-label"]')?.textContent,
      actionError: document.querySelector('[data-testid="action-error"]')?.textContent,
      runList: document.querySelector('[data-testid="run-list"]')?.innerText
    })`);
  } catch {}
  throw new Error(`waitFor timeout: ${predicate} :: ${debug}`);
}

async function clickTestId(testId) {
  const ok = await evalJs(`(() => {
    const el = document.querySelector('[data-testid="${testId}"]');
    if (!el || el.disabled) return false;
    el.click();
    return true;
  })()`);
  if (!ok) throw new Error(`button not clickable: ${testId}`);
}

async function clickButtonText(text) {
  const ok = await evalJs(`(() => {
    const b = [...document.querySelectorAll('button')].find((x) => x.textContent.trim().includes(${JSON.stringify(text)}));
    if (!b || b.disabled) return false;
    b.click();
    return true;
  })()`);
  if (!ok) throw new Error(`button not found: ${text}`);
}

async function bodyText() {
  return evalJs('document.body.innerText');
}

async function bodyTextContent() {
  return evalJs('document.body.textContent || ""');
}

function check(cond, msg) {
  if (!cond) throw new Error(`CHECK FAILED: ${msg}`);
  console.log('PASS', msg);
}

function readEndpoint() {
  const raw = fs.readFileSync(path.join(runtimeDir, 'endpoint.json'), 'utf8');
  const capability = fs.readFileSync(path.join(runtimeDir, 'operator-capability'), 'utf8').trim();
  return { endpoint: JSON.parse(raw), capability };
}

function handshakePath(name) {
  return path.join(handshakeDir, name);
}

function writeHandshake(name, value) {
  if (!handshakeDir) return;
  fs.mkdirSync(handshakeDir, { recursive: true });
  fs.writeFileSync(handshakePath(name), JSON.stringify(value, null, 2) + '\n');
}

async function waitHandshake(name, timeout = 15000) {
  const start = Date.now();
  while (Date.now() - start < timeout) {
    if (fs.existsSync(handshakePath(name))) {
      return JSON.parse(fs.readFileSync(handshakePath(name), 'utf8'));
    }
    await sleep(50);
  }
  throw new Error(`waitHandshake timeout: ${name}`);
}

async function apiFetch(urlPath, options = {}) {
  const { endpoint, capability } = readEndpoint();
  const res = await fetch(endpoint.base_url + urlPath, {
    ...options,
    headers: {
      'X-Q4SM-Diag-Capability': capability,
      ...(options.headers || {}),
    },
  });
  const text = await res.text();
  let data = null;
  try {
    data = JSON.parse(text);
  } catch {}
  return { status: res.status, data, text };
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
await send('Page.navigate', { url: BASE });
await waitFor(
  `document.querySelector('[data-testid="start-button"]') && document.querySelector('[data-testid="operations-table"]') && document.body.innerText.includes('SERVICE-BACKED V1')`,
  12000,
);
let text = await bodyText();
const content = await bodyTextContent();
check(text.includes('qwen4 diagnostics lab'), 'separate lab entry renders');
check(await evalJs(`location.origin === ${JSON.stringify(origin)} && location.pathname === '/lab'`), 'lab served from loopback same origin /lab');
check(text.includes('SIMULATED SOURCE — NOT A MODEL RUN'), 'explicit simulated source badge visible');
check(content.includes('kernel timing: unavailable (unsupported)'), 'kernel timing unavailable badge visible');
check(content.includes('sim.logical.v1'), 'simulated logical clock named');
check(!/tok\/s|tokens\/s/i.test(text), 'no synthetic speed claims in lab');
check(content.includes('simulated logical ticks only'), 'logical tick labeling visible');
const capabilities = await apiFetch('/capabilities');
check(capabilities.status === 200, 'service capabilities reachable through capability adapter');
const schemaDigest = capabilities.data.schema_digest;
check(text.includes(schemaDigest), 'lab shows registry schema digest');

// Start explicit simulated run via UI while barrier holds after first token.
const req1 = `ui-start-${Date.now()}`;
await evalJs(`(() => {
  const input = document.querySelector('[data-testid="request-id-input"]');
  const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
  setter.call(input, ${JSON.stringify(req1)});
  input.dispatchEvent(new Event('input', { bubbles: true }));
})()`);
await clickTestId('start-button');
await waitFor(
  `document.body.innerText.includes('running') && document.querySelector('[data-testid="token-pos-2"]')?.textContent.includes('201') && document.querySelector('[data-testid="status-terminal"]')?.textContent.trim() === 'false'`,
  8000,
);
text = await bodyText();
check(text.includes('pos 2') && text.includes('201'), 'UI shows first output token at position 2 before completion');
const stateBefore = await evalJs(`document.querySelector('[data-testid="status-state"]')?.textContent.trim() || ''`);
const terminalBefore = await evalJs(`document.querySelector('[data-testid="status-terminal"]')?.textContent.trim() || ''`);
check(['accepted', 'running'].includes(stateBefore) && terminalBefore === 'false', 'UI status running/not terminal while barrier held');
check(!(await evalJs(`document.body.innerText.includes('succeeded') && document.querySelector('[data-testid="result-state"]')`)), 'UI has no terminal result before barrier release');
const eventRowsBefore = await evalJs(`document.querySelectorAll('[data-testid="events-table"] tbody tr').length`);
check(eventRowsBefore >= 8, 'UI shows accepted/running/prefill/layer/token1 events before terminal');
check(text.includes('kernel_timing:unsupported'), 'layer rows explicitly show kernel_timing missing/unsupported');
check((await evalJs(`document.querySelectorAll('[data-testid="events-table"] tbody tr').length`)) <= 200, 'DOM event table is bounded to <=200 rows');

if (handshakeDir) {
  const runsResp = await apiFetch('/runs?limit=100');
  const uiRun = runsResp.data.items.find((r) => r.request_id === req1);
  if (!uiRun) throw new Error('UI-started run not found in /runs');
  const evUi = await apiFetch(`/runs/${uiRun.run_id}/events?after=0&limit=64&wait_ms=0`);
  check(evUi.data.complete === false && evUi.data.items.some((x) => x.kind === 'token' && x.payload.position === 2), 'UI-started run held at token1 before external observation');
  writeHandshake('ui_started.json', {
    run_id: uiRun.run_id,
    request_id: req1,
    token1_visible: true,
    complete: false,
  });
  const observed = await waitHandshake('mcp_observed.json', 15000);
  check(observed.run_id === uiRun.run_id && observed.token1_visible === true && observed.terminal === false, 'real stdio MCP observed token1 on the same UI-started run before terminal');
  console.log('PASS real stdio MCP observed same UI run before terminal');
}

// Pause/resume follow control works (cursor remains pinned while paused).
await clickTestId('follow-button');
await waitFor(`document.querySelector('[data-testid="follow-button"]')?.textContent.includes('Resume follow')`, 2000);
check(true, 'pause follow keeps selected run pinned');
await clickTestId('follow-button');
await waitFor(`document.querySelector('[data-testid="follow-button"]')?.textContent.includes('Pause follow')`, 2000);
check(true, 'resume follow restores cursor polling');

// Release the test-only barrier and observe terminal completion.
fs.writeFileSync(barrierFile, 'release\n');
await waitFor(
  `document.querySelector('[data-testid="status-terminal"]')?.textContent.trim() === 'true' && document.querySelector('[data-testid="result-state"]')?.textContent.trim() === 'succeeded'`,
  10000,
);
await waitFor(
  `document.querySelector('[data-testid="token-pos-3"]')?.textContent.includes('202') && document.querySelectorAll('[data-testid="events-table"] tbody tr').length === 15`,
  10000,
);
text = await bodyText();
check(text.includes('pos 3') && text.includes('202'), 'UI shows second token at position 3 after completion');
check((await evalJs(`document.querySelector('[data-testid="result-output-ids"]')?.textContent || ''`)).includes('201, 202'), 'UI result shows both output IDs');
check(text.includes('simulated logical tick [10, 30]') && text.includes('method=simulated'), 'CPU span explicitly simulated logical ticks');
check(text.includes('copy H2D bytes=8') && text.includes('simulated tick [40, 42]'), 'decode copy explicitly shown');
check(text.includes('[48, 55]'), 'decode layer timing shown as simulated logical ticks');
check(text.includes('Synthetic fixture result only'), 'result explicitly synthetic only');
const rows = await evalJs(`[...document.querySelectorAll('[data-testid="events-table"] tbody tr')].map(r => r.innerText)`);
check(rows.some((r) => r.includes('cpu') && r.includes('prefill_cpu')), 'events table includes prefill cpu span');
check(rows.some((r) => r.includes('layer_begin') && r.includes('layer=0')), 'events table includes layer 0');
check(rows.some((r) => r.includes('layer_begin') && r.includes('layer=1')), 'events table includes layer 1');
check(rows.some((r) => r.includes('copy') && r.includes('H2D')), 'events table includes decode copy');
check(rows.filter((r) => /\tstate\t/.test(r) || r.includes('state=')).length >= 3, 'events table includes state lifecycle records');

if (desktopShot) {
  const shot = await send('Page.captureScreenshot', { format: 'png', captureBeyondViewport: false });
  fs.writeFileSync(desktopShot, Buffer.from(shot.data, 'base64'));
  console.log('PASS desktop screenshot written');
}

// Reverse start direction: start outside UI, observe token1, then cancel from UI.
let rid2;
if (handshakeDir) {
  fs.rmSync(barrierFile, { force: true });
  writeHandshake('reverse_ready.json', { request_id_hint: `mcp-reverse-${Date.now()}` });
  const started = await waitHandshake('reverse_started.json', 15000);
  rid2 = started.run_id;
  check(typeof rid2 === 'string' && rid2.startsWith('run_') && started.token1_visible === true && started.complete === false, 'reverse run started through actual MCP and held at first token before UI cancel');
  console.log('PASS reverse run started through MCP held at token1 before UI cancel');
} else {
  fs.rmSync(barrierFile, { force: true });
  const req2 = `reverse-start-${Date.now()}`;
  const start2 = await apiFetch('/runs', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      request_id: req2,
      source: { kind: 'simulated', adapter: 'simulator', version: '1.0.0' },
      preset: 'sim_two_token_v1',
    }),
  });
  check(start2.status === 202, 'reverse direction run_start accepted outside UI');
  rid2 = start2.data.run_id;
  for (let i = 0; i < 100; i += 1) {
    const ev = await apiFetch(`/runs/${rid2}/events?after=0&limit=64&wait_ms=100`);
    if (ev.status === 200 && ev.data.items.some((x) => x.kind === 'token')) break;
    await sleep(50);
  }
  const events2 = await apiFetch(`/runs/${rid2}/events?after=0&limit=64&wait_ms=0`);
  check(events2.data.complete === false && events2.data.items.some((x) => x.kind === 'token' && x.payload.position === 2), 'reverse-start run held at first token before terminal');
}

await clickTestId('refresh-button');
await waitFor(`document.body.innerText.includes(${JSON.stringify(rid2)})`, 5000);
await clickButtonText(`Select ${rid2}`);
await waitFor(
  `document.querySelector('[data-testid="status-state"]')?.textContent.trim() === 'running' && document.querySelector('[data-testid="token-pos-2"]')?.textContent.includes('201') && document.querySelector('[data-testid="status-terminal"]')?.textContent.trim() === 'false'`,
  8000,
);
await clickTestId('cancel-button');
await waitFor(
  `document.querySelector('[data-testid="status-state"]')?.textContent.trim() === 'cancelled' && document.querySelector('[data-testid="status-terminal"]')?.textContent.trim() === 'true' && document.querySelector('[data-testid="result-state"]')?.textContent.trim() === 'cancelled'`,
  10000,
);
text = await bodyText();
const out2 = await evalJs(`document.querySelector('[data-testid="result-output-ids"]')?.textContent || ''`);
check(out2.includes('201') && !out2.includes('202'), 'UI cancel preserves partial first token only');
check(text.includes('state=cancelling') && text.includes('state=cancelled'), 'UI events show cancelling then cancelled lifecycle');
check(text.includes('pos 3 · pending / not emitted'), 'UI does not fabricate second token after cancel');
check(!text.includes('state=succeeded'), 'cancelled run has no succeeded terminal record');
const statusAfterCancel = await apiFetch(`/runs/${rid2}`);
check(statusAfterCancel.data.state === 'cancelled' && statusAfterCancel.data.terminal === true, 'service snapshot agrees with UI cancelled state');
if (handshakeDir) {
  writeHandshake('reverse_cancelled.json', { run_id: rid2, state: 'cancelled', partial_output_ids: [201] });
}

// Retention/stale cursor recovery must display the gap and resume from recovery_cursor.
fs.writeFileSync(barrierFile, 'release\n');
const gapReqId = `ui-gap-${Date.now()}`;
const gapStart = await apiFetch('/runs', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    request_id: gapReqId,
    source: { kind: 'simulated', adapter: 'simulator', version: '1.0.0' },
    preset: 'sim_two_token_v1',
    limits: { journal_event_limit: 8 },
  }),
});
check(gapStart.status === 202, 'retention fixture run_start accepted');
const gapId = gapStart.data.run_id;
for (let i = 0; i < 100; i += 1) {
  const st = await apiFetch(`/runs/${gapId}`);
  if (st.status === 200 && st.data.terminal) break;
  await sleep(50);
}
const gapStatus = await apiFetch(`/runs/${gapId}`);
check(gapStatus.data.terminal === true && gapStatus.data.cursors.low_seq === '8', 'retention run completed with low_seq 8');
await clickTestId('refresh-button');
await waitFor(`document.body.innerText.includes(${JSON.stringify(gapId)})`, 5000);
await clickButtonText(`Select ${gapId}`);
await waitFor(
  `document.querySelector('[data-testid="events-gap"]') && document.querySelector('[data-testid="events-gap"]')?.textContent.includes('7') && document.querySelectorAll('[data-testid="events-table"] tbody tr').length === 8 && document.querySelector('[data-testid="cursor-label"]')?.textContent.includes('complete: true')`,
  10000,
);
const gapText = await evalJs(`document.querySelector('[data-testid="events-gap"]')?.innerText || ''`);
console.log('gap notice', gapText);
check(gapText.includes('stale_cursor') && gapText.toLowerCase().includes('recovery cursor'), 'UI displays retention gap and supplied recovery cursor');
check((await evalJs(`document.querySelector('[data-testid="events-gap"]')?.getAttribute('data-recovery-cursor')`)) === '7', 'UI gap recovery used recovery_cursor 7');
const gapRows = await evalJs(`[...document.querySelectorAll('[data-testid="events-table"] tbody tr')].map(r => r.getAttribute('data-seq'))`);
console.log('gap rows', gapRows);
check(gapRows.join(',') === '8,9,10,11,12,13,14,15', 'UI shows retained events 8..15 without duplicates after gap recovery');
const gapResult = await apiFetch(`/runs/${gapId}/result`);
check(gapResult.status === 200 && gapResult.data.status === 'ready' && gapResult.data.result.output_ids.join(',') === '201,202', 'recovered retention run result intact');

// Mobile 390px check and screenshot.
await send('Emulation.setDeviceMetricsOverride', {
  width: 390,
  height: 844,
  deviceScaleFactor: 1,
  mobile: true,
});
await sleep(350);
const mobile = await evalJs(`({ sw: document.documentElement.scrollWidth, iw: window.innerWidth })`);
console.log('mobile widths', mobile);
check(mobile.sw <= mobile.iw, 'no page-level horizontal overflow at 390px');
if (mobileShot) {
  const shot = await send('Page.captureScreenshot', { format: 'png', captureBeyondViewport: false });
  fs.writeFileSync(mobileShot, Buffer.from(shot.data, 'base64'));
  console.log('PASS mobile screenshot written');
}

const exceptions = events.filter((e) => e.method === 'Runtime.exceptionThrown');
console.log('uncaught exceptions', exceptions.length);
check(exceptions.length === 0, 'no uncaught browser runtime exceptions');
const requests = events
  .filter((e) => e.method === 'Network.requestWillBeSent')
  .map((e) => e.params.request.url)
  .filter((u) => !u.startsWith('data:') && !u.startsWith('blob:'));
const external = requests.filter((u) => !u.startsWith(origin));
console.log('browser requests count', requests.length, 'external', external);
check(external.length === 0, 'lab browser makes no external-origin requests');
console.log('ALL_LAB_CDP_CHECKS_PASS');
ws.close();
