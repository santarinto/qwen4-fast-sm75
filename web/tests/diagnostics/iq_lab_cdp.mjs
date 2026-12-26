import fs from 'node:fs';
import path from 'node:path';

function arg(name, fallback = undefined) {
  const idx = process.argv.indexOf(`--${name}`);
  if (idx === -1) return fallback;
  return process.argv[idx + 1];
}

const cdpport = Number(arg('cdp-port', '9341'));
const BASE = arg('url');
const runtimeDir = arg('runtime-dir');
const barrierFile = arg('barrier-file');
const handshakeDir = arg('handshake-dir');
const screenshot = arg('screenshot');
if (!BASE || !runtimeDir || !barrierFile || !handshakeDir) {
  console.error('missing --url/--runtime-dir/--barrier-file/--handshake-dir');
  process.exit(2);
}
const origin = new URL(BASE).origin;
const DEBUG = `http://127.0.0.1:${cdpport}`;

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function getPageWs() {
  for (let i = 0; i < 60; i += 1) {
    try {
      const list = await (await fetch(`${DEBUG}/json/list`)).json();
      const page = list.find((x) => x.type === 'page');
      if (page) return page.webSocketDebuggerUrl;
    } catch {}
    await sleep(150);
  }
  throw new Error('no CDP page');
}

const ws = new WebSocket(await getPageWs());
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
async function waitFor(pred, timeout = 10000) {
  const start = Date.now();
  while (Date.now() - start < timeout) {
    if (await evalJs(`Boolean(${pred})`)) return;
    await sleep(80);
  }
  throw new Error(`waitFor timeout: ${pred}`);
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
function writeHandshake(name, value) {
  fs.mkdirSync(handshakeDir, { recursive: true });
  fs.writeFileSync(path.join(handshakeDir, name), JSON.stringify(value, null, 2) + '\n');
}
async function waitHandshake(name, timeout = 15000) {
  const start = Date.now();
  const p = path.join(handshakeDir, name);
  while (Date.now() - start < timeout) {
    if (fs.existsSync(p)) return JSON.parse(fs.readFileSync(p, 'utf8'));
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
  try { data = JSON.parse(text); } catch {}
  return { status: res.status, data, text };
}
async function setInput(testId, value) {
  await evalJs(`(() => {
    const input = document.querySelector('[data-testid="${testId}"]');
    if (!input) return false;
    const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
    setter.call(input, ${JSON.stringify(value)});
    input.dispatchEvent(new Event('input', { bubbles: true }));
    return true;
  })()`);
}

await send('Page.enable');
await send('Runtime.enable');
await send('Network.enable');
await send('Emulation.setDeviceMetricsOverride', {
  width: 1280,
  height: 950,
  deviceScaleFactor: 1,
  mobile: false,
});
await send('Page.navigate', { url: BASE });
await waitFor(
  `document.querySelector('[data-testid="start-iq-button"]') && !document.querySelector('[data-testid="start-iq-button"]').disabled && document.querySelector('[data-testid="operations-table"]')`,
  12000,
);
check(await evalJs(`location.origin === ${JSON.stringify(origin)} && location.pathname === '/lab'`), 'lab served from loopback same origin /lab');
const caps = await apiFetch('/capabilities');
check(caps.status === 200, 'capabilities reachable in IQ test mode');
const iqAdapter = caps.data.adapters.find((a) => a.adapter.endsWith('iq_stdio'));
check(Boolean(iqAdapter && iqAdapter.available), 'capabilities report fixed offline fake IQ adapter available in test mode');
check(await evalJs(`document.querySelector('[data-testid="iq-adapter-note"]')?.textContent.includes('Fixed offline CPU fake IQ stdio child')`), 'lab shows honest fake IQ adapter note');

const requestId = `ui-iq-${Date.now()}`;
await setInput('request-id-input', requestId);
await setInput('raw-input-ids-input', '101,102,103');
await setInput('max-new-tokens-input', '2');
await evalJs(`document.querySelector('[data-testid="start-iq-button"]').click()`);
await waitFor(
  `document.querySelector('[data-testid="status-terminal"]')?.textContent.trim() === 'false' && document.querySelector('[data-testid="token-pos-3"]')?.textContent.includes('201') && document.querySelector('[data-testid="source-badges"]')?.textContent.includes('FAKE IQ STDIO CHILD')`,
  10000,
);
const beforeText = await evalJs('document.body.innerText');
check(beforeText.includes('pos 3') && beforeText.includes('201'), 'UI shows first fake IQ child token at position 3 before DONE');
check(!beforeText.includes('pos 4 · output 202'), 'UI has no second token before barrier release/DONE');
check(!(await evalJs(`document.querySelector('[data-testid="result-state"]')?.textContent.trim() === 'succeeded'`)), 'UI has no succeeded terminal before DONE');
const runsResp = await apiFetch('/runs?limit=100');
const uiRun = runsResp.data.items.find((r) => r.request_id === requestId);
if (!uiRun) throw new Error('UI-started IQ run not found');
const evBefore = await apiFetch(`/runs/${uiRun.run_id}/events?after=0&limit=64&wait_ms=0`);
check(evBefore.status === 200 && evBefore.data.complete === false, 'UI-started IQ run non-terminal before DONE');
const beforeKinds = evBefore.data.items.map((x) => x.kind);
check(beforeKinds.includes('token') && evBefore.data.items.some((x) => x.kind === 'token' && x.payload.position === 3 && x.payload.token_id === 201), 'token 201 observed before DONE');
check(!evBefore.data.items.some((x) => x.kind === 'token' && x.payload.token_id === 202), 'second token not emitted before barrier release');
check(!beforeKinds.some((k) => ['layer_begin', 'layer_end', 'cpu', 'copy', 'kernel', 'wait'].includes(k)), 'no fabricated layer/device timing events before DONE');
writeHandshake('ui_started.json', {
  run_id: uiRun.run_id,
  request_id: requestId,
  token_visible_before_done: true,
  complete: false,
  input_ids: [101, 102, 103],
  max_new_tokens: 2,
});
const observed = await waitHandshake('mcp_observed.json', 15000);
check(observed.run_id === uiRun.run_id && observed.token_visible_before_done === true && observed.terminal === false, 'real stdio MCP observed token before DONE on same IQ run');
check((await evalJs(`document.querySelector('[data-testid="token-pos-3"]')?.textContent.includes('201') && document.querySelector('[data-testid="status-terminal"]')?.textContent.trim() === 'false'`)), 'UI still holds token before DONE while MCP observed');

fs.writeFileSync(barrierFile, 'release\n');
await waitFor(
  `document.querySelector('[data-testid="status-terminal"]')?.textContent.trim() === 'true' && document.querySelector('[data-testid="result-state"]')?.textContent.trim() === 'succeeded' && document.querySelector('[data-testid="token-pos-4"]')?.textContent.includes('202')`,
  10000,
);
const outIds = await evalJs(`document.querySelector('[data-testid="result-output-ids"]')?.textContent || ''`);
check(outIds.includes('201, 202'), 'UI result shows exact two final fake IQ output IDs');
const afterText = await evalJs('document.body.innerText');
check(afterText.includes('Offline fake IQ stdio child result only') && afterText.includes('no layer or device timing'), 'UI result labels fake child and no layer/device timing');
const rows = await evalJs(`[...document.querySelectorAll('[data-testid="events-table"] tbody tr')].map(r => r.innerText)`);
check(rows.length === 5, 'IQ event table has exact accepted/running/2 tokens/succeeded rows');
check(rows.some((r) => r.includes('token') && r.includes('201')) && rows.some((r) => r.includes('token') && r.includes('202')), 'IQ event table shows both tokens');
check(!rows.some((r) => /\t(layer_begin|layer_end|cpu|copy|kernel)\t/.test(r)), 'IQ event table has no fake layer/cpu/copy/kernel rows');
const evAfter = await apiFetch(`/runs/${uiRun.run_id}/events?after=0&limit=64&wait_ms=0`);
check(evAfter.status === 200 && evAfter.data.complete === true, 'IQ run complete after barrier release');
check(evAfter.data.items.filter((x) => x.kind === 'token').map((x) => x.payload.token_id).join(',') === '201,202', 'service events show token 201 before DONE then exact 201,202');
check(!evAfter.data.items.some((x) => ['layer_begin', 'layer_end', 'cpu', 'copy', 'kernel', 'wait'].includes(x.kind)), 'no fake layer/device timing events in completed IQ run');
const resultResp = await apiFetch(`/runs/${uiRun.run_id}/result`);
check(resultResp.status === 200 && resultResp.data.result.output_ids.join(',') === '201,202', 'service result matches UI exact final IDs');
writeHandshake('ui_completed.json', {
  run_id: uiRun.run_id,
  output_ids: resultResp.data.result.output_ids,
  token_ids: evAfter.data.items.filter((x) => x.kind === 'token').map((x) => x.payload.token_id),
  ui_output_text: outIds.trim(),
  complete: true,
});
if (screenshot) {
  const shot = await send('Page.captureScreenshot', { format: 'png', captureBeyondViewport: false });
  fs.writeFileSync(screenshot, Buffer.from(shot.data, 'base64'));
  console.log('PASS IQ desktop screenshot written');
}
const exceptions = events.filter((e) => e.method === 'Runtime.exceptionThrown');
check(exceptions.length === 0, 'no uncaught browser runtime exceptions in IQ run');
const requests = events
  .filter((e) => e.method === 'Network.requestWillBeSent')
  .map((e) => e.params.request.url)
  .filter((u) => !u.startsWith('data:') && !u.startsWith('blob:'));
const external = requests.filter((u) => !u.startsWith(origin));
check(external.length === 0, 'IQ lab browser makes no external-origin requests');
console.log('ALL_IQ_LAB_CDP_CHECKS_PASS');
ws.close();
