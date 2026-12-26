import { connectCdp, check, arg, requiredArg, writeJson, sleep } from './inspector_common.mjs';

const cdpport = Number(arg('cdp-port', '9349'));
const baseUrl = requiredArg('url').replace(/\/$/, '');
const outFile = requiredArg('out');
const OFFLINE_BADGE = arg('offline-badge', 'offline · retrying');

const DEFAULT_MODEL = 'qwen4-35b-a3b';
const FIXTURE_MODEL = 'qwen4-35b-a3b';
const MODEL_A = 'model-alpha';
const MODEL_B = 'model-beta';
const MODEL_Z = 'model-zeta';

const cdp = await connectCdp(cdpport);
const { send, evalJs, waitFor, on } = cdp;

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

let currentPhase = 'fixture';
let held = [];
let handlerError = null;
const fetchLog = [];
let routeSpecs = { health: [], telemetry: [], chat: [] };
let routeDefault = {
  health: { status: 503, body: { status: 'unavailable', service: 'qwen4_fast', offline: true } },
  telemetry: { status: 503, body: { status: 'unavailable', service: 'qwen4_fast', offline: true } },
  chat: { status: 503, body: { error: { message: 'placeholder probe' } } },
};

function healthOk(model) {
  const body = {
    status: 'ok',
    service: 'qwen4_fast',
    max_seq: 65536,
    track: 'fixture',
    backend: 'synthetic-fixture-cpu · no model',
    mode: 'hybrid',
    sampling_enabled: false,
    features: ['search'],
    pid: 4242,
  };
  if (typeof model === 'string') body.model = model;
  return { status: 200, body };
}

function telemetryOk(model) {
  const body = {
    status: 'ok',
    service: 'qwen4_fast',
    backend: 'synthetic-fixture-cpu · no model',
    track: 'fixture',
    max_seq: 65536,
    mode: 'hybrid',
    sampling_enabled: false,
    default_temp: 0.0,
    default_top_p: 0.95,
    default_top_k: 20,
    default_reasoning_effort: 'high',
    pid: 4242,
    uptime_sec: 0,
    requests_total: 0,
    active_requests: 0,
    last_prompt_tokens: 0,
    last_completion_tokens: 0,
    last_prefill_tps: 0,
    last_decode_tps: 0,
    last_avg_accept: 0,
    last_finish_reason: '',
  };
  if (typeof model === 'string') body.model = model;
  return { status: 200, body };
}

const unavailable503 = () => ({
  status: 503,
  body: { status: 'unavailable', service: 'qwen4_fast', offline: true },
});

function normalizePath(pathname) {
  return pathname.startsWith('/q4sm/') ? `/${pathname.slice(6)}` : pathname;
}

function routeKey(pathname) {
  const norm = normalizePath(pathname);
  if (norm === '/health') return 'health';
  if (norm === '/v1/telemetry') return 'telemetry';
  if (norm === '/v1/chat/completions') return 'chat';
  return null;
}

async function fulfill(requestId, spec) {
  if (!spec) spec = unavailable503();
  if (spec.fail) {
    await send('Fetch.failRequest', { requestId, errorReason: spec.errorReason || 'Failed' });
    return;
  }
  const status = typeof spec.status === 'number' ? spec.status : 200;
  const bodyText = typeof spec.rawBody === 'string' ? spec.rawBody : JSON.stringify(spec.body ?? {});
  const headers = [
    { name: 'Content-Type', value: 'application/json' },
    { name: 'Cache-Control', value: 'no-store' },
  ];
  if (Array.isArray(spec.headers)) headers.push(...spec.headers);
  await send('Fetch.fulfillRequest', {
    requestId,
    responseCode: status,
    responseHeaders: headers,
    body: Buffer.from(bodyText).toString('base64'),
  });
}

async function onRequestPaused(params) {
  try {
    const url = new URL(params.request.url);
    const norm = normalizePath(url.pathname);
    const key = routeKey(url.pathname);
    fetchLog.push({
      phase: currentPhase,
      path: norm,
      rawPath: url.pathname,
      method: params.request.method || 'GET',
      postData: params.request.postData || null,
    });
    if (!key) {
      await send('Fetch.continueRequest', { requestId: params.requestId });
      return;
    }
    const queue = routeSpecs[key];
    const spec = queue.length ? queue.shift() : routeDefault[key];
    if (!spec) {
      await send('Fetch.continueRequest', { requestId: params.requestId });
      return;
    }
    if (spec.hold) {
      held.push({ phase: currentPhase, path: key, requestId: params.requestId });
      return;
    }
    await fulfill(params.requestId, spec);
  } catch (err) {
    handlerError = String((err && err.stack) || err);
  }
}

on('Fetch.requestPaused', (params) => {
  void onRequestPaused(params);
});

async function waitUntil(predicate, timeout = 8000, label = 'condition') {
  const start = Date.now();
  while (Date.now() - start < timeout) {
    if (await predicate()) return;
    await sleep(20);
  }
  throw new Error(`waitUntil timeout (${label})`);
}

async function waitForHeld(path, timeout = 8000) {
  let idx = -1;
  await waitUntil(async () => {
    idx = held.findIndex((h) => h.path === path);
    return idx !== -1;
  }, timeout, `held ${path} request`);
  return idx;
}

async function releaseHeld(path, spec, { makeDefault = false } = {}) {
  const idx = await waitForHeld(path);
  const item = held.splice(idx, 1)[0];
  if (makeDefault && spec && !spec.hold) {
    if (path === 'chat') routeDefault.chat = spec;
    else routeDefault[path] = spec;
  }
  await fulfill(item.requestId, spec);
  return item;
}

async function readState() {
  return evalJs(`(() => {
    const input = document.querySelector('#input');
    const state = window.__qwen4 && window.__qwen4.state;
    return {
      placeholder: input ? input.placeholder : null,
      backendModel: state ? state.backendModel : null,
      model: state ? state.model : null,
      online: state ? state.online : null,
      statusClass: document.querySelector('#statusRow')?.className || '',
      badge: document.querySelector('#backendBadge')?.textContent || '',
      maxSeq: state ? state.maxSeq : null,
      title: document.title,
    };
  })()`);
}

function statePredicate(exp) {
  const parts = ['Boolean(window.__qwen4)', "Boolean(document.querySelector('#input'))"];
  if (Object.prototype.hasOwnProperty.call(exp, 'placeholder')) parts.push(`document.querySelector('#input').placeholder === ${JSON.stringify(exp.placeholder)}`);
  if (Object.prototype.hasOwnProperty.call(exp, 'backendModel')) parts.push(`window.__qwen4.state.backendModel === ${JSON.stringify(exp.backendModel)}`);
  if (Object.prototype.hasOwnProperty.call(exp, 'model')) parts.push(`window.__qwen4.state.model === ${JSON.stringify(exp.model)}`);
  if (Object.prototype.hasOwnProperty.call(exp, 'online')) parts.push(`window.__qwen4.state.online === ${exp.online}`);
  if (Object.prototype.hasOwnProperty.call(exp, 'badge')) parts.push(`document.querySelector('#backendBadge').textContent === ${JSON.stringify(exp.badge)}`);
  return parts.join(' && ');
}

async function checkState(label, exp, timeout = 8000) {
  await waitFor(statePredicate(exp), timeout, `${label}: ${JSON.stringify(exp)}`);
  const snap = await readState();
  if (Object.prototype.hasOwnProperty.call(exp, 'placeholder')) check(snap.placeholder === exp.placeholder, `${label}: placeholder is ${JSON.stringify(exp.placeholder)}`, snap.placeholder);
  if (Object.prototype.hasOwnProperty.call(exp, 'backendModel')) check(snap.backendModel === exp.backendModel, `${label}: backendModel is ${JSON.stringify(exp.backendModel)}`, snap.backendModel);
  if (Object.prototype.hasOwnProperty.call(exp, 'model')) check(snap.model === exp.model, `${label}: request model is ${JSON.stringify(exp.model)}`, snap.model);
  if (Object.prototype.hasOwnProperty.call(exp, 'online')) check(snap.online === exp.online, `${label}: online is ${exp.online}`, snap.online);
  if (Object.prototype.hasOwnProperty.call(exp, 'badge')) check(snap.badge === exp.badge, `${label}: badge is ${JSON.stringify(exp.badge)}`, snap.badge);
  return snap;
}

function neutralState(online) {
  return { placeholder: 'Message…', backendModel: '', model: DEFAULT_MODEL, online };
}

function loadedState(model) {
  return { placeholder: `Message ${model}…`, backendModel: model, model, online: true };
}

function lastConcrete(plan) {
  const arr = Array.isArray(plan) ? plan : plan ? [plan] : [];
  for (let i = arr.length - 1; i >= 0; i -= 1) {
    if (!arr[i].hold) return arr[i];
  }
  return null;
}

async function bootPhase(name, opts = {}) {
  currentPhase = name;
  held = [];
  const health = Array.isArray(opts.health) ? [...opts.health] : opts.health ? [opts.health] : [];
  const telemetry = Array.isArray(opts.telemetry) ? [...opts.telemetry] : opts.telemetry ? [opts.telemetry] : [];
  routeSpecs = { health, telemetry, chat: [] };
  routeDefault = {
    health: opts.defaultHealth || lastConcrete(opts.health) || unavailable503(),
    telemetry: opts.defaultTelemetry || lastConcrete(opts.telemetry) || unavailable503(),
    chat: { status: 503, body: { error: { message: 'placeholder probe' } } },
  };
  const logStart = fetchLog.length;
  await send('Page.navigate', { url: `${baseUrl}/?placeholder_phase=${encodeURIComponent(name)}` });
  await waitFor(`window.__qwen4 && document.querySelector('#input')`, 15000, `shell boot ${name}`);
  return { logStart };
}

function queueTelemetry(...specs) {
  for (const spec of specs) {
    routeSpecs.telemetry.push(spec);
    if (!spec.hold) routeDefault.telemetry = spec;
  }
}

function queueHealth(...specs) {
  for (const spec of specs) {
    routeSpecs.health.push(spec);
    if (!spec.hold) routeDefault.health = spec;
  }
}

async function triggerTelemetry(label) {
  const before = fetchLog.filter((x) => x.path === '/v1/telemetry').length;
  await evalJs(`(() => { document.dispatchEvent(new Event('visibilitychange')); return true; })()`);
  await waitUntil(
    async () => fetchLog.filter((x) => x.path === '/v1/telemetry').length > before,
    6000,
    `${label}: telemetry request starts`,
  );
}

function chatProbes() {
  return fetchLog
    .filter((x) => x.path === '/v1/chat/completions')
    .map((x) => {
      try {
        return JSON.parse(x.postData || '{}');
      } catch {
        return null;
      }
    });
}

async function assertOutgoingModel(label, expectedModel) {
  const before = chatProbes().length;
  routeSpecs.chat.push({ hold: true });
  await evalJs(`(() => {
    const input = document.querySelector('#input');
    input.value = 'probe ${label.replace(/[^a-z0-9_-]/gi, '-')}';
    input.dispatchEvent(new Event('input', { bubbles: true }));
    document.querySelector('#form').requestSubmit();
    return true;
  })()`);
  await waitUntil(async () => chatProbes().length > before, 6000, `${label}: outgoing chat request captured`);
  const payload = chatProbes()[chatProbes().length - 1];
  check(payload && payload.model === expectedModel, `${label}: outgoing request model is ${JSON.stringify(expectedModel)}`, payload && payload.model);
  await waitFor(
    `window.__qwen4.state.stream && document.querySelector('#input').placeholder === 'Type to queue a follow-up…'`,
    4000,
    `${label}: neutral queue placeholder while busy`,
  );
  check(await evalJs(`document.querySelector('#input').placeholder === 'Type to queue a follow-up…'`), `${label}: neutral queue placeholder while busy`);
  const idx = await waitForHeld('chat');
  const item = held.splice(idx, 1)[0];
  await fulfill(item.requestId, { status: 503, body: { error: { message: 'placeholder probe complete' } } });
  await waitFor(`!window.__qwen4.state.stream`, 6000, `${label}: chat probe settles`);
  await sleep(80);
  const after = await readState();
  check(after.model === expectedModel, `${label}: request model unchanged after probe settles`, after.model);
  return payload.model;
}

// Phase 0: real offline fixture app health/telemetry (actual shell entry, loaded fixture model).
const evidence = { phases: {}, checks: [], fetch_log: null };
const navigationStart = fetchLog.length;
await send('Page.navigate', { url: `${baseUrl}/?placeholder_phase=fixture-loaded` });
await waitFor(`window.__qwen4 && document.querySelector('#input')`, 15000, 'shell boot fixture');
await checkState('loaded fixture', {
  placeholder: `Message ${FIXTURE_MODEL}…`,
  backendModel: FIXTURE_MODEL,
  model: FIXTURE_MODEL,
  online: true,
});
let snap = await readState();
check(snap.placeholder !== `Message Qwen4-35B-A3B…`, 'loaded fixture: old hardcoded label is gone');
check(snap.maxSeq === 65536, 'loaded fixture: unrelated health metadata maxSeq preserved', snap.maxSeq);
evidence.phases.fixture_loaded = snap;
// Keep fixture health/telemetry untouched; intercept only the chat probe to assert outgoing label.
await send('Fetch.enable', { patterns: [{ urlPattern: '*/v1/chat/completions' }] });
await assertOutgoingModel('loaded fixture', FIXTURE_MODEL);
await send('Fetch.disable');
await send('Fetch.enable', {
  patterns: [
    { urlPattern: '*/health' },
    { urlPattern: '*/v1/telemetry' },
    { urlPattern: '*/v1/chat/completions' },
  ],
});

// Phase 1: A -> valid switch B; and A -> unavailable -> B recovery.
await bootPhase('cold-a-valid-switch', { health: healthOk(MODEL_A), telemetry: telemetryOk(MODEL_A) });
await checkState('cold A', loadedState(MODEL_A));
evidence.phases.cold_a = await readState();
await assertOutgoingModel('cold A', MODEL_A);
queueTelemetry(telemetryOk(MODEL_B));
await triggerTelemetry('valid switch B');
await checkState('valid switch B', loadedState(MODEL_B));
evidence.phases.valid_switch_b = await readState();
await assertOutgoingModel('valid switch B', MODEL_B);

await bootPhase('a-unavailable-b-recovery', { health: healthOk(MODEL_A), telemetry: telemetryOk(MODEL_A) });
await checkState('recovery initial A', loadedState(MODEL_A));
queueTelemetry(unavailable503());
await triggerTelemetry('A to unavailable');
await checkState('A to unavailable', neutralState(false));
await assertOutgoingModel('A to unavailable', DEFAULT_MODEL);
queueTelemetry(telemetryOk(MODEL_B));
await triggerTelemetry('unavailable recovery B');
await checkState('recovery B', loadedState(MODEL_B));
evidence.phases.a_unavailable_b = await readState();
await assertOutgoingModel('recovery B', MODEL_B);
queueTelemetry(telemetryOk(MODEL_A));
await triggerTelemetry('fresh switch back to A');
await checkState('fresh switch back to A', loadedState(MODEL_A));
await assertOutgoingModel('fresh switch back to A', MODEL_A);

// Phase 2a: stale health A completes after newer telemetry B -> must not overwrite B.
await bootPhase('stale-health-after-b', { health: { hold: true }, telemetry: telemetryOk(MODEL_B) });
await waitForHeld('health');
await checkState('telemetry B before stale health', loadedState(MODEL_B));
await releaseHeld('health', healthOk(MODEL_A), { makeDefault: false });
await sleep(250);
await checkState('stale health A ignored after B', loadedState(MODEL_B));
evidence.phases.stale_health_after_b = await readState();
await assertOutgoingModel('stale health A ignored after B', MODEL_B);

// Phase 2b: both completion orders — health A completes first, newer telemetry B completes later.
await bootPhase('health-a-then-telemetry-b', { health: healthOk(MODEL_A), telemetry: { hold: true } });
await waitForHeld('telemetry');
await checkState('health A before held telemetry B', loadedState(MODEL_A));
await releaseHeld('telemetry', telemetryOk(MODEL_B), { makeDefault: true });
await checkState('telemetry B completes after health A', loadedState(MODEL_B));
evidence.phases.health_then_telemetry_b = await readState();
await assertOutgoingModel('health then telemetry B', MODEL_B);

// Phase 3: delayed success after explicit unload must not restore A.
await bootPhase('delayed-success-after-unload', { health: { hold: true }, telemetry: telemetryOk(MODEL_A) });
await waitForHeld('health');
await checkState('A before unload', loadedState(MODEL_A));
queueTelemetry({ status: 200, body: { status: 'unloaded', service: 'qwen4_fast' } });
await triggerTelemetry('explicit unload');
await checkState('unloaded clear', neutralState(false));
await assertOutgoingModel('unloaded clear', DEFAULT_MODEL);
await releaseHeld('health', healthOk(MODEL_A), { makeDefault: false });
await sleep(250);
await checkState('delayed health A ignored after unload', neutralState(false));
evidence.phases.delayed_success_after_unload = await readState();
await assertOutgoingModel('delayed health A ignored after unload', DEFAULT_MODEL);

// Phase 4a/4b: delayed failure after newer B must not clear B (HTTP 503 and transport failure).
for (const variant of ['http-503', 'transport']) {
  const phase = `delayed-failure-after-b-${variant}`;
  await bootPhase(phase, { health: { hold: true }, telemetry: telemetryOk(MODEL_B) });
  await waitForHeld('health');
  await checkState(`${phase} initial B`, loadedState(MODEL_B));
  const failureSpec = variant === 'transport' ? { fail: true, errorReason: 'Failed' } : unavailable503();
  await releaseHeld('health', failureSpec, { makeDefault: false });
  await sleep(250);
  await checkState(`${phase}: stale failure ignored`, loadedState(MODEL_B));
  evidence.phases[phase] = await readState();
  await assertOutgoingModel(phase, MODEL_B);
}

// Phase 5: telemetry invalid/unloaded/degraded/contradictory/auth/transport/parse cases.
const telemetryCases = [
  {
    name: 'telemetry-status-ok-no-model',
    spec: telemetryOk(),
    expected: neutralState(true),
    outgoing: DEFAULT_MODEL,
  },
  {
    name: 'telemetry-status-unloaded',
    spec: { status: 200, body: { status: 'unloaded', service: 'qwen4_fast' } },
    expected: neutralState(false),
    outgoing: DEFAULT_MODEL,
  },
  {
    name: 'telemetry-status-degraded-with-model-z',
    spec: { status: 200, body: { status: 'degraded', service: 'qwen4_fast', model: MODEL_Z, backend: 'fixture' } },
    expected: neutralState(false),
    outgoing: DEFAULT_MODEL,
  },
  {
    name: 'telemetry-unavailable-contradictory-200',
    spec: { status: 200, body: { status: 'unavailable', service: 'qwen4_fast', offline: true, model: MODEL_Z } },
    expected: neutralState(false),
    outgoing: DEFAULT_MODEL,
  },
  {
    name: 'telemetry-contradictory-offline-ok-with-model-z',
    spec: { status: 200, body: { status: 'ok', offline: true, model: MODEL_Z, backend: 'fixture' } },
    expected: neutralState(false),
    outgoing: DEFAULT_MODEL,
  },
  {
    name: 'telemetry-401',
    spec: { status: 401, body: { error: { message: 'unauthorized' } } },
    expected: { ...neutralState(false), badge: 'auth required' },
    outgoing: DEFAULT_MODEL,
  },
  {
    name: 'telemetry-transport-failure',
    spec: { fail: true, errorReason: 'Failed' },
    expected: { ...neutralState(false), badge: OFFLINE_BADGE },
    outgoing: DEFAULT_MODEL,
  },
  {
    name: 'telemetry-invalid-json',
    spec: { status: 200, rawBody: 'not-json' },
    expected: neutralState(false),
    outgoing: DEFAULT_MODEL,
  },
];

for (const tc of telemetryCases) {
  const phase = `case-${tc.name}`;
  await bootPhase(phase, { health: healthOk(MODEL_A), telemetry: telemetryOk(MODEL_A) });
  await checkState(`${phase} initial A`, loadedState(MODEL_A));
  queueTelemetry(tc.spec);
  await triggerTelemetry(phase);
  await checkState(`${phase} after`, tc.expected);
  evidence.phases[tc.name] = await readState();
  await assertOutgoingModel(phase, tc.outgoing);
  if (tc.name === 'telemetry-status-degraded-with-model-z') {
    const after = await readState();
    check(after.model !== MODEL_Z, 'degraded model Z never reaches outgoing request model', after.model);
  }
}

// Three consecutive 503 unavailable responses (review table) -> offline and neutral.
await bootPhase('telemetry-three-503', { health: healthOk(MODEL_A), telemetry: telemetryOk(MODEL_A) });
await checkState('three-503 initial A', loadedState(MODEL_A));
{
  const before = fetchLog.filter((x) => x.path === '/v1/telemetry').length;
  queueTelemetry(unavailable503(), unavailable503(), unavailable503());
  for (let i = 0; i < 3; i += 1) {
    await evalJs(`(() => { document.dispatchEvent(new Event('visibilitychange')); return true; })()`);
    await waitUntil(
      async () => fetchLog.filter((x) => x.path === '/v1/telemetry').length >= before + i + 1,
      6000,
      `three-503 poll ${i + 1}`,
    );
    await sleep(80);
  }
  await checkState('three 503 unavailable', neutralState(false));
  evidence.phases.telemetry_three_503 = await readState();
  await assertOutgoingModel('three 503 unavailable', DEFAULT_MODEL);
}

// Optional telemetry absence 404 must not clear health-confirmed identity or offline status.
await bootPhase('telemetry-404-optional', { health: healthOk(MODEL_A), telemetry: telemetryOk(MODEL_A) });
await checkState('404 optional initial A', loadedState(MODEL_A));
queueTelemetry({ status: 404, body: { error: { message: 'not found' } } });
await triggerTelemetry('telemetry 404 optional');
await sleep(250);
await checkState('telemetry 404 keeps A online', loadedState(MODEL_A));
evidence.phases.telemetry_404_optional = await readState();
await assertOutgoingModel('telemetry 404 keeps A', MODEL_A);

// Bare liveness health (status ok no model) + optional telemetry 404 -> neutral, online, fallback.
await bootPhase('bare-liveness', { health: healthOk(), telemetry: { status: 404, body: { error: { message: 'not found' } } } });
await checkState('bare liveness neutral online', { placeholder: 'Message…', backendModel: '', model: DEFAULT_MODEL, online: true });
evidence.phases.bare_liveness = await readState();
await assertOutgoingModel('bare liveness', DEFAULT_MODEL);

// Cold 503, contradictory 503, 401 and transport failure boots.
const coldCases = [
  {
    name: 'cold-503-both',
    health: unavailable503(),
    telemetry: unavailable503(),
    expected: { ...neutralState(false), badge: OFFLINE_BADGE },
  },
  {
    name: 'cold-503-contradictory-health',
    health: { status: 503, body: { status: 'ok', model: MODEL_Z, backend: 'fixture' } },
    telemetry: unavailable503(),
    expected: neutralState(false),
  },
  {
    name: 'cold-401',
    health: { status: 401, body: { error: { message: 'unauthorized' } } },
    telemetry: { status: 401, body: { error: { message: 'unauthorized' } } },
    expected: { ...neutralState(false), badge: 'auth required' },
  },
  {
    name: 'cold-transport',
    health: { fail: true, errorReason: 'Failed' },
    telemetry: { fail: true, errorReason: 'Failed' },
    expected: { ...neutralState(false), badge: OFFLINE_BADGE },
  },
  {
    name: 'cold-unloaded-degraded',
    health: { status: 200, body: { status: 'degraded', service: 'qwen4_fast', model: MODEL_Z } },
    telemetry: { status: 200, body: { status: 'unloaded', service: 'qwen4_fast' } },
    expected: neutralState(false),
  },
];

for (const cc of coldCases) {
  await bootPhase(cc.name, { health: cc.health, telemetry: cc.telemetry });
  await checkState(cc.name, cc.expected);
  evidence.phases[cc.name] = await readState();
  await assertOutgoingModel(cc.name, DEFAULT_MODEL);
}

await send('Fetch.disable');
if (handlerError) throw new Error(`Fetch handler failed: ${handlerError}`);
check(cdp.events.filter((e) => e.method === 'Runtime.exceptionThrown').length === 0, 'placeholder test: no uncaught browser exceptions');
evidence.fetch_log = fetchLog.slice(navigationStart);
writeJson(outFile, evidence);
console.log('ALL_WORKBENCH_PLACEHOLDER_CHECKS_PASS');
cdp.close();
