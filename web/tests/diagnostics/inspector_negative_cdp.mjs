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
  readJsonLines,
  redactedNetworkSummary,
} from './inspector_common.mjs';

const scenario = requiredArg('scenario');
const cdpport = Number(arg('cdp-port', '9346'));
const origin = new URL(requiredArg('url')).origin;
const requestLog = requiredArg('request-log');
const networkOut = requiredArg('network-out');
const offlineFile = arg('offline-file');
const screenshot = arg('screenshot');
const chatToken = arg('chat-token', 'fixture-chat-token');

const cdp = await connectCdp(cdpport);
const { send, evalJs, waitFor, pressKey, screenshot: capture } = cdp;
const SHADOW = `document.querySelector('#inspectorHost')?.shadowRoot`;

async function setLightInput(selector, value) {
  return evalJs(`(() => {
    const inp = document.querySelector(${JSON.stringify(selector)});
    if (!inp) return false;
    const proto = inp.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
    const setter = Object.getOwnPropertyDescriptor(proto, 'value').set;
    setter.call(inp, ${JSON.stringify(value)});
    inp.dispatchEvent(new Event('input', { bubbles: true }));
    return inp.value === ${JSON.stringify(value)};
  })()`);
}

async function waitChatComplete() {
  await waitFor(
    `(() => { const a = [...document.querySelectorAll('.msg.assistant')].at(-1); return window.__qwen4 && window.__qwen4.state.stream === null && a && a.querySelector('.assistant-body')?.textContent.includes('Fixture reply.'); })()`,
    12000,
    'fixture chat completes while Inspector scenario runs',
  );
}

async function chatRoundtrip(text) {
  check(await setLightInput('#input', text), 'chat composer accepts text');
  check(
    await evalJs(`(() => { const b = document.querySelector('#sendBtn'); if (!b || b.disabled) return false; b.click(); return true; })()`),
    'chat send works',
  );
  await waitChatComplete();
  check(await evalJs(`document.querySelector('#thread').textContent.includes('Fixture reply.')`), 'chat reply renders normally');
}

async function readNet() {
  return evalJs(`JSON.parse(JSON.stringify(window.__q4smHarnessNet || { requests: [], maxActive: {} }))`);
}

function assertNetworkBasics(netData, label) {
  const requests = netData.requests;
  check(requests.every((r) => r.sameOrigin && r.origin === origin), `${label}: fetch requests stay same-origin`);
  check(!requests.some((r) => r.path.startsWith('/q4sm/')), `${label}: no /q4sm/ prefix`);
  for (const r of requests.filter((x) => x.path.startsWith('/diag/') || x.path === '/lab')) {
    check(!r.headers.authorization_present, `${label}: no chat token on ${r.path}`);
  }
  for (const r of requests.filter((x) => x.path.startsWith('/v1/'))) {
    check(Boolean(r.headers.authorization_matches_fixture_token), `${label}: synthetic chat token only on ${r.path}`);
  }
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
  `document.querySelector('#statusRow')?.classList.contains('online') && window.__qwen4 && location.hash === ''`,
  12000,
  'shell boots with fixture chat health',
);

const result = {
  scenario,
  origin,
  chat_token_redacted: true,
  checks: {},
  notes: [],
};

if (scenario === 'nosignal') {
  check(await evalJs(`document.querySelector('#inspectorBtn').hidden === true`), 'production-style health hides header Inspector entry');
  await send('Input.dispatchKeyEvent', { type: 'rawKeyDown', key: 'k', code: 'KeyK', windowsVirtualKeyCode: 75, nativeVirtualKeyCode: 75, modifiers: 2 });
  await send('Input.dispatchKeyEvent', { type: 'keyUp', key: 'k', code: 'KeyK', windowsVirtualKeyCode: 75, nativeVirtualKeyCode: 75, modifiers: 2 });
  await waitFor(`Boolean(document.querySelector('#palette'))`, 4000, 'palette opens without Inspector signal');
  await evalJs(`(() => {
    const inp = document.querySelector('#palette input');
    const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
    setter.call(inp, 'Inspector');
    inp.dispatchEvent(new Event('input', { bubbles: true }));
  })()`);
  await sleep(180);
  check(await evalJs(`![...document.querySelectorAll('#palette .pal-item')].some((el) => el.textContent.toLowerCase().includes('inspector'))`), 'palette hides Inspector action without fixture signal');
  await pressKey('Escape');
  await waitFor(`!document.querySelector('#palette')`, 3000, 'palette closes');
  await chatRoundtrip('nosignal chat remains usable');
  await sleep(600);
  const netData = await readNet();
  check(!netData.requests.some((r) => r.path.startsWith('/diag/') || r.path === '/lab' || r.path.startsWith('/inspector-assets/')), 'missing signal causes zero diagnostics, /lab or asset fetch traffic');
  const cdpRequests = cdp.events
    .filter((e) => e.method === 'Network.requestWillBeSent')
    .map((e) => e.params.request.url)
    .filter((u) => !u.startsWith('data:') && !u.startsWith('blob:'));
  check(!cdpRequests.some((u) => u.includes('/inspector-assets/') || u.endsWith('/lab') || u.includes('/diag/')), 'missing signal causes zero CDP diagnostics/asset/lab requests');
  assertNetworkBasics(netData, 'nosignal');
  const fixtureLog = readJsonLines(requestLog);
  check(!fixtureLog.some((e) => e.route === 'fixture_rejected' || e.denied_reason), 'nosignal fixture denied no requests');
  const exceptions = cdp.events.filter((e) => e.method === 'Runtime.exceptionThrown');
  check(exceptions.length === 0, 'nosignal: no uncaught runtime exceptions');
  result.fetch_requests = redactedNetworkSummary(netData.requests);
  result.fixture_request_log = fixtureLog;
  result.cdp_requests = cdpRequests;
  result.checks = {
    inspector_hidden: true,
    palette_action_hidden: true,
    diagnostics_traffic: 0,
    asset_traffic: 0,
    chat_usable: true,
  };
} else if (scenario === 'missingassets') {
  check(await evalJs(`!document.querySelector('#inspectorBtn').hidden`), 'fixture signal exposes header Inspector entry');
  const clicked = await evalJs(`(() => { const b = document.querySelector('#inspectorBtn'); if (!b || b.hidden) return false; b.click(); return true; })()`);
  check(clicked, 'Inspector entry clickable with missing asset');
  await waitFor(`document.querySelector('.toast')?.textContent.includes('Inspector unavailable')`, 5000, 'missing Inspector asset reports safe toast');
  check(await evalJs(`document.querySelector('#inspectorHost').hidden === true && document.querySelector('#inspectorBtn').getAttribute('aria-expanded') === 'false'`), 'missing asset leaves panel closed and trigger inactive');
  await sleep(250);
  const netBeforeChat = await readNet();
  check(!netBeforeChat.requests.some((r) => r.path === '/lab' || r.path.startsWith('/diag/')), 'missing asset stops before any bootstrap/session/diagnostic request');
  await chatRoundtrip('missing asset chat remains usable');
  const netData = await readNet();
  assertNetworkBasics(netData, 'missingassets');
  const cdpRequests = cdp.events
    .filter((e) => e.method === 'Network.requestWillBeSent')
    .map((e) => e.params.request.url)
    .filter((u) => !u.startsWith('data:') && !u.startsWith('blob:'));
  check(cdpRequests.filter((u) => u.endsWith('/inspector-assets/inspector.js')).length === 1, 'one lazy missing-asset request attempted');
  check(!cdpRequests.some((u) => !u.startsWith(origin) && !u.startsWith('data:') && !u.startsWith('blob:')), 'missing asset: no external request');
  const fixtureLog = readJsonLines(requestLog);
  check(fixtureLog.some((e) => e.route === 'inspector_asset' || e.denied_reason === 'unknown_asset'), 'fixture denies missing asset path');
  const exceptions = cdp.events.filter((e) => e.method === 'Runtime.exceptionThrown');
  check(exceptions.length === 0, 'missing asset: no uncaught runtime exceptions');
  const consoleErrors = cdp.events.filter((e) => e.method === 'Runtime.consoleAPICalled' && e.params.type === 'error');
  result.notes.push(`missing asset produced ${consoleErrors.length} browser console error event(s) for the deliberate 404 module load`);
  result.fetch_requests = redactedNetworkSummary(netData.requests);
  result.fixture_request_log = fixtureLog;
  result.cdp_requests = cdpRequests;
  result.checks = {
    toast: true,
    panel_hidden: true,
    bootstrap_or_diag_requests: 0,
    chat_usable: true,
    uncaught_exceptions: exceptions.length,
    console_errors: consoleErrors.length,
  };
} else if (scenario === 'offline') {
  if (!offlineFile) throw new Error('offline scenario requires --offline-file');
  check(await evalJs(`!document.querySelector('#inspectorBtn').hidden`), 'fixture signal exposes Inspector while diagnostics service is offline');
  const clicked = await evalJs(`(() => { const b = document.querySelector('#inspectorBtn'); if (!b || b.hidden) return false; b.click(); return true; })()`);
  check(clicked, 'Inspector entry opens offline panel');
  await waitFor(`(() => { const sh = ${SHADOW}; return sh && sh.querySelector('[data-testid="inspector-root"]')?.dataset.inspectorOpen === 'true' && sh.querySelector('[data-testid="boot-error"]')?.textContent.includes('service_unavailable') && sh.querySelector('[data-testid="reconnect-button"]'); })()`, 8000, 'offline diagnostics service shows explicit boot error and reconnect action');
  check(await evalJs(`(${SHADOW}.querySelector('#capabilities')?.textContent || '').includes('Capabilities unavailable')`), 'offline service leaves capabilities unavailable without fake data');
  const netOffline = await readNet();
  check(netOffline.requests.filter((r) => r.path === '/lab').length === 1 && netOffline.requests.filter((r) => r.path === '/diag/v1/session').length === 0, 'offline bootstrap fails before session exchange');
  await sleep(700);
  const netStill = await readNet();
  check(netStill.requests.filter((r) => r.path === '/lab').length === 1 && !netStill.requests.some((r) => r.path.startsWith('/diag/')), 'offline boot does not auto-retry or replay session');
  await chatRoundtrip('offline diagnostics chat remains usable');
  check(await evalJs(`window.__qwen4.state.stream === null && document.querySelector('#thread').textContent.includes('offline diagnostics chat remains usable')`), 'chat history works while Inspector offline');
  fs.rmSync(offlineFile, { force: true });
  const reconnectClicked = await evalJs(`(() => { const b = ${SHADOW}?.querySelector('[data-testid="reconnect-button"]'); if (!b || b.disabled) return false; b.click(); return true; })()`);
  check(reconnectClicked, 'deliberate Reconnect button clickable after service recovery');
  await waitFor(`(() => { const sh = ${SHADOW}; return sh && !sh.querySelector('[data-testid="boot-error"]') && sh.querySelectorAll('[data-testid="operations-table"] tbody tr').length === 7 && sh.querySelector('[data-testid="start-button"]') && !sh.querySelector('[data-testid="start-button"]').disabled; })()`, 12000, 'deliberate reconnect recovers Inspector');
  const netRecovered = await readNet();
  check(netRecovered.requests.filter((r) => r.path === '/lab').length === 2 && netRecovered.requests.filter((r) => r.path === '/diag/v1/session').length === 1 && netRecovered.requests.filter((r) => r.path === '/diag/v1/capabilities').length === 1, 'recovery uses one deliberate bootstrap/session/capabilities cycle');
  check(await evalJs(`document.querySelector('#thread').textContent.includes('Fixture reply.')`), 'chat remains mounted and intact after Inspector recovery');
  if (screenshot) {
    const bytes = await capture(screenshot);
    console.log('PASS offline recovery screenshot written', bytes);
  }
  // Auth failure: clearing the HttpOnly session cookie makes the next read 401; stop and require deliberate reconnect.
  await send('Network.clearBrowserCookies');
  await waitFor(`(() => { const sh = ${SHADOW}; return sh && sh.querySelector('[data-testid="boot-error"]')?.textContent.includes('unauthenticated') && sh.querySelector('[data-testid="reconnect-button"]'); })()`, 8000, 'missing/expired session stops Inspector with explicit unauthenticated error');
  const netAuthFailed = await readNet();
  const labCountAtAuthFailure = netAuthFailed.requests.filter((r) => r.path === '/lab').length;
  const sessionCountAtAuthFailure = netAuthFailed.requests.filter((r) => r.path === '/diag/v1/session').length;
  const runPostAtAuthFailure = netAuthFailed.requests.filter((r) => r.method === 'POST' && r.path === '/diag/v1/runs').length;
  await sleep(700);
  const netAuthStill = await readNet();
  check(
    netAuthStill.requests.filter((r) => r.path === '/lab').length === labCountAtAuthFailure &&
      netAuthStill.requests.filter((r) => r.path === '/diag/v1/session').length === sessionCountAtAuthFailure &&
      netAuthStill.requests.filter((r) => r.method === 'POST' && r.path === '/diag/v1/runs').length === runPostAtAuthFailure &&
      !netAuthStill.requests.some((r) => r.path === '/diag/v1/capabilities' && r.id > (netAuthFailed.requests.at(-1)?.id || 0)),
    'auth failure stops observation and does not auto-retry or replay mutations',
  );
  const reconnectAuth = await evalJs(`(() => { const b = ${SHADOW}?.querySelector('[data-testid="reconnect-button"]'); if (!b || b.disabled) return false; b.click(); return true; })()`);
  check(reconnectAuth, 'deliberate reconnect after auth failure clickable');
  await waitFor(`(() => { const sh = ${SHADOW}; return sh && !sh.querySelector('[data-testid="boot-error"]') && sh.querySelectorAll('[data-testid="operations-table"] tbody tr').length === 7 && sh.querySelector('[data-testid="start-button"]') && !sh.querySelector('[data-testid="start-button"]').disabled; })()`, 12000, 'deliberate reconnect after auth failure recovers Inspector');
  const netFinal = await readNet();
  check(
    netFinal.requests.filter((r) => r.path === '/lab').length === labCountAtAuthFailure + 1 &&
      netFinal.requests.filter((r) => r.path === '/diag/v1/session').length === sessionCountAtAuthFailure + 1,
    'auth-failure recovery performs exactly one deliberate bootstrap/session exchange',
  );
  check(await evalJs(`document.querySelector('#thread').textContent.includes('Fixture reply.') && window.__qwen4.state.stream === null`), 'chat history remains intact through auth-failure reconnect');
  assertNetworkBasics(netFinal, 'offline');
  const fixtureLog = readJsonLines(requestLog);
  const offlineEntry = fixtureLog.find((e) => e.route === 'diag_offline');
  check(Boolean(offlineEntry && offlineEntry.path === '/lab' && offlineEntry.status === 503), 'fixture logs offline /lab rejection');
  for (const e of fixtureLog.filter((x) => x.path.startsWith('/diag/') || x.path === '/lab')) {
    check(!e.authorization_present, `offline fixture log: no chat token on ${e.path}`);
  }
  for (const e of fixtureLog.filter((x) => x.path.startsWith('/v1/'))) {
    check(e.authorization_matches_fixture_token === true, `offline fixture log: token only on ${e.path}`);
  }
  const exceptions = cdp.events.filter((e) => e.method === 'Runtime.exceptionThrown');
  check(exceptions.length === 0, 'offline/recovery: no uncaught runtime exceptions');
  const consoleErrors = cdp.events.filter((e) => e.method === 'Runtime.consoleAPICalled' && e.params.type === 'error');
  result.notes.push(`offline scenario produced ${consoleErrors.length} browser console error event(s) for the deliberate 503 bootstrap`);
  const cdpRequests = cdp.events
    .filter((e) => e.method === 'Network.requestWillBeSent')
    .map((e) => e.params.request.url)
    .filter((u) => !u.startsWith('data:') && !u.startsWith('blob:'));
  result.fetch_requests = redactedNetworkSummary(netFinal.requests);
  result.fixture_request_log = fixtureLog;
  result.cdp_requests = cdpRequests;
  result.checks = {
    boot_error: true,
    no_auto_retry: true,
    chat_usable: true,
    deliberate_reconnect: true,
    recovered_capabilities: 7,
    auth_failure_stops_and_reconnect: true,
    uncaught_exceptions: exceptions.length,
    console_errors: consoleErrors.length,
  };
} else {
  throw new Error(`unknown scenario: ${scenario}`);
}

writeJson(networkOut, result);
console.log(`ALL_INSPECTOR_${scenario.toUpperCase()}_CDP_CHECKS_PASS`);
cdp.close();
