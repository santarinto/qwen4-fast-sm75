import fs from 'node:fs';
import path from 'node:path';
import {
  arg,
  requiredArg,
  check,
  connectCdp,
  sleep,
  tracerScript,
  writeJson,
  waitJson,
  redactedNetworkSummary,
} from './inspector_common.mjs';

const scenario = requiredArg('scenario');
const cdpport = Number(arg('cdp-port', '9352'));
const origin = new URL(requiredArg('url')).origin;
const syncDir = requiredArg('sync-dir');
const networkOut = requiredArg('network-out');
const chatToken = arg('chat-token', 'fixture-chat-token');
const SHADOW = `document.querySelector('#inspectorHost')?.shadowRoot`;

const cdp = await connectCdp(cdpport);
const { send, evalJs, waitFor, pressKey, events } = cdp;

async function setInput(selector, value) {
  return evalJs(`(() => {
    const el = document.querySelector(${JSON.stringify(selector)});
    if (!el) return false;
    const proto = el.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
    const setter = Object.getOwnPropertyDescriptor(proto, 'value').set;
    setter.call(el, ${JSON.stringify(value)});
    el.dispatchEvent(new Event('input', { bubbles: true }));
    el.dispatchEvent(new Event('change', { bubbles: true }));
    return true;
  })()`);
}

async function click(selector) {
  return evalJs(`(() => { const el = document.querySelector(${JSON.stringify(selector)}); if (!el || el.disabled) return false; el.click(); return true; })()`);
}

async function readNet() {
  return evalJs(`JSON.parse(JSON.stringify(window.__q4smHarnessNet || { requests: [] }))`);
}

function diagRequests(net) {
  return net.requests.filter((r) => r.path.startsWith('/diag/') || r.path === '/lab' || r.path.startsWith('/inspector-assets/'));
}

await send('Page.enable');
await send('Runtime.enable');
await send('Network.enable');
await send('Log.enable');
await send('Emulation.setDeviceMetricsOverride', { width: 1280, height: 900, deviceScaleFactor: 1, mobile: false });
await send('Page.addScriptToEvaluateOnNewDocument', { source: tracerScript(chatToken) });
await send('Page.navigate', { url: `${origin}/#token=${encodeURIComponent(chatToken)}` });
await waitFor(`window.__qwen4 && document.querySelector('#statusRow')?.classList.contains('online') && location.hash === ''`, 15000, 'shell boots');
const report = { scenario, checks: {} };

if (scenario === 'nosignal') {
  check(await evalJs(`document.querySelector('#inspectorBtn').hidden === true`), 'no-signal Q166 shell hides Inspector entry');
  check(await evalJs(`document.querySelector('#profileToggle').disabled === true && document.querySelector('#profileToggle').checked === false`), 'no-signal Q166 shell disables Profile this reply even when health advertises fixture');
  check((await evalJs(`document.querySelector('#profileStatus').textContent`)).includes('fixture signal absent'), 'no-signal profile status explains missing fixture signal');
  check(await setInput('#input', 'no-signal draft stays local'), 'no-signal draft entered');
  check(await click('#sendBtn'), 'no-signal ordinary Send works');
  await waitFor(`(() => { const a = [...document.querySelectorAll('.msg.assistant')].at(-1); return window.__qwen4.state.stream === null && a && a.querySelector('.assistant-body')?.textContent.includes('Fixture reply.'); })()`, 12000, 'no-signal ordinary reply completes');
  await sleep(300);
  const net = await readNet();
  check(diagRequests(net).length === 0, 'no-signal Q166 shell sends zero diagnostic/lab/Inspector-asset requests');
  check(await evalJs(`!document.querySelector('#thread .profile-binding')`), 'no-signal ordinary reply remains unbound');
  report.checks = { inspector_hidden: true, profile_disabled: true, diagnostics_traffic: 0, chat_usable: true };
  report.fetch_requests = redactedNetworkSummary(net.requests);
  writeJson(path.join(syncDir, 'ui_nosignal_done.json'), report);
  writeJson(networkOut, report);
  console.log('ALL_Q166_NOSIGNAL_CHECKS_PASS');
} else if (scenario === 'stop') {
  check(await evalJs(`!document.querySelector('#profileToggle').disabled`), 'profile available on fixture');
  check(await evalJs(`(() => { const t = document.querySelector('#profileToggle'); t.checked = true; t.dispatchEvent(new Event('change', { bubbles: true })); return t.checked; })()`), 'profile armed for silent Stop test');
  check(await setInput('#input', 'Stop while silent prompt'), 'silent Stop prompt entered');
  check(await click('#sendBtn'), 'silent Stop profiled send starts');
  await waitFor(`(() => { const a = [...document.querySelectorAll('.msg.assistant')].at(-1); const b = a?.querySelector('.profile-binding'); return window.__qwen4.state.stream !== null && b && b.dataset.runId && !document.querySelector('#stopBtn').hidden; })()`, 12000, 'worker held before token with explicit Stop visible');
  const held = await evalJs(`(() => { const a = [...document.querySelectorAll('.msg.assistant')].at(-1); const b = a.querySelector('.profile-binding'); return { run_id: b.dataset.runId, chat_id: b.dataset.chatId, request_id: b.dataset.requestId, delivery: b.dataset.delivery, text: a.querySelector('.assistant-body')?.textContent || '' }; })()`);
  check(held.text === '', 'no token T is rendered while silent barrier holds');
  writeJson(path.join(syncDir, 'ui_stop_ready.json'), { run_id: held.run_id, chat_id: held.chat_id, request_id: held.request_id });
  await waitJson(path.join(syncDir, 'stop_go.json'), 20000);
  check(await click('#stopBtn'), 'explicit Stop button clickable while silent');
  await waitFor(`window.__qwen4.state.stream === null`, 10000, 'silent Stop terminates foreground stream promptly');
  await waitFor(`(() => { const a = [...document.querySelectorAll('.msg.assistant')].at(-1); const b = a?.querySelector('.profile-binding'); return b && b.dataset.delivery === 'incomplete' && Boolean(a.querySelector('[data-testid="delivery-incomplete"]')); })()`, 6000, 'UI labels silent Stop delivery incomplete, never complete');
  check((await evalJs(`([...document.querySelectorAll('.msg.assistant')].at(-1)?.querySelector('.assistant-body')?.textContent) || ''`)) === '', 'silent Stop fabricates no reply token');
  writeJson(path.join(syncDir, 'ui_stop_done.json'), { run_id: held.run_id, chat_id: held.chat_id, request_id: held.request_id });
  await waitJson(path.join(syncDir, 'stop_verified.json'), 20000);
  // Fresh admission after cancel: barrier file was released by Python and slot freed.
  check(await evalJs(`(() => { const t = document.querySelector('#profileToggle'); t.checked = true; t.dispatchEvent(new Event('change', { bubbles: true })); return t.checked; })()`), 'fresh explicit profile opt-in after Stop');
  check(await setInput('#input', 'Fresh after silent Stop'), 'fresh prompt entered');
  check(await click('#sendBtn'), 'fresh profiled Send after Stop');
  await waitFor(`(() => { const a = [...document.querySelectorAll('.msg.assistant')].at(-1); const b = a?.querySelector('.profile-binding'); return window.__qwen4.state.stream === null && b && b.dataset.delivery === 'complete' && a.querySelector('.assistant-body')?.textContent.includes('Hello world'); })()`, 12000, 'fresh admission after silent Stop completes');
  const fresh = await evalJs(`(() => { const a = [...document.querySelectorAll('.msg.assistant')].at(-1); const b = a.querySelector('.profile-binding'); return { run_id: b.dataset.runId, chat_id: b.dataset.chatId, request_id: b.dataset.requestId }; })()`);
  check(fresh.run_id !== held.run_id, 'fresh admission uses a new run ID');
  report.checks = { stop_visible: true, stop_cancelled: true, delivery_incomplete: true, fresh_admission: true };
  report.held = held;
  report.fresh = fresh;
  report.fetch_requests = redactedNetworkSummary((await readNet()).requests);
  writeJson(path.join(syncDir, 'ui_stop_fresh_done.json'), report);
  writeJson(networkOut, report);
  console.log('ALL_Q166_STOP_CHECKS_PASS');
} else if (scenario === 'fault') {
  check(await evalJs(`!document.querySelector('#profileToggle').disabled`), 'profile available for fault scenario');
  check(await evalJs(`(() => { const t = document.querySelector('#profileToggle'); t.checked = true; t.dispatchEvent(new Event('change', { bubbles: true })); return t.checked; })()`), 'profile armed for delivery fault');
  check(await setInput('#input', 'Drop done after compute'), 'fault prompt entered');
  check(await click('#sendBtn'), 'fault profiled send starts');
  await waitFor(`(() => { const a = [...document.querySelectorAll('.msg.assistant')].at(-1); const b = a?.querySelector('.profile-binding'); return window.__qwen4.state.stream === null && b && b.dataset.runId && b.dataset.delivery === 'incomplete' && Boolean(a.querySelector('[data-testid="delivery-incomplete"]')) && a.querySelector('.assistant-body')?.textContent.includes('Hello world'); })()`, 15000, 'UI marks dropped DONE incomplete while preserving delivered content');
  const bound = await evalJs(`(() => { const a = [...document.querySelectorAll('.msg.assistant')].at(-1); const b = a.querySelector('.profile-binding'); return { run_id: b.dataset.runId, chat_id: b.dataset.chatId, request_id: b.dataset.requestId, delivery: b.dataset.delivery, text: a.querySelector('.assistant-body')?.textContent || '', note: a.querySelector('[data-testid="delivery-incomplete"]')?.textContent || '', inspect: Boolean(a.querySelector('[data-testid="inspect-reply"]')) }; })()`);
  check(bound.inspect && bound.text.includes('Hello world') && bound.delivery === 'incomplete', 'fault reply keeps Inspect, content, and incomplete delivery label');
  check(await evalJs(`(() => { const b = [...document.querySelectorAll('.msg.assistant')].at(-1).querySelector('[data-testid="inspect-reply"]'); b.click(); return true; })()`), 'Inspect remains available on incomplete delivered bound reply');
  await waitFor(`Boolean(${SHADOW}) && ${SHADOW}.querySelector('[data-testid="inspector-root"]')?.dataset.inspectorOpen === 'true'`, 12000, 'Inspector opens for fault run');
  await waitFor(`(() => { const sh = ${SHADOW}; return sh && sh.querySelector('[data-testid="snapshot-run-id"]')?.textContent.trim() === ${JSON.stringify(bound.run_id)} && sh.querySelector('[data-testid="chat-generation-state"]')?.textContent.includes('succeeded') && sh.querySelector('[data-testid="chat-delivery-status"]')?.textContent.includes('complete=false') && sh.querySelector('[data-testid="chat-delivery-status"]')?.textContent.includes('drop_done_after_compute'); })()`, 15000, 'Inspector preserves succeeded compute separately from incomplete delivery');
  const inspector = await evalJs(`(() => { const sh = ${SHADOW}; const q = (id) => sh.querySelector('[data-testid="' + id + '"]'); return { generation_state: q('chat-generation-state')?.textContent.trim() || '', delivery_status: q('chat-delivery-status')?.textContent.trim() || '', result_state: q('result-state')?.textContent.trim() || '', result_output_ids: q('result-output-ids')?.textContent.trim() || '' }; })()`);
  check(inspector.result_state === 'succeeded' && inspector.result_output_ids.includes('201, 202'), 'fault Inspector shows valid compute result separately');
  report.checks = { delivery_incomplete: true, content_preserved: true, compute_succeeded: true, inspect_available: true };
  report.bound = bound;
  report.inspector = inspector;
  report.fetch_requests = redactedNetworkSummary((await readNet()).requests);
  writeJson(path.join(syncDir, 'ui_fault_done.json'), report);
  writeJson(networkOut, report);
  console.log('ALL_Q166_FAULT_CHECKS_PASS');
} else {
  throw new Error(`unknown scenario ${scenario}`);
}

const exceptions = events.filter((e) => e.method === 'Runtime.exceptionThrown');
const consoleErrors = events.filter((e) => e.method === 'Runtime.consoleAPICalled' && e.params.type === 'error');
check(exceptions.length === 0, 'no uncaught browser runtime exceptions');
check(consoleErrors.length === 0, `no browser console errors (${consoleErrors.length})`);
report.checks.uncaught_exceptions = exceptions.length;
report.checks.console_errors = consoleErrors.length;
writeJson(networkOut, report);
cdp.close();
