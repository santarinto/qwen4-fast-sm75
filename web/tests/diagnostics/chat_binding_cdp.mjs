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
  readJsonLines,
  redactedNetworkSummary,
} from './inspector_common.mjs';

const cdpport = Number(arg('cdp-port', '9351'));
const origin = new URL(requiredArg('url')).origin;
const syncDir = requiredArg('sync-dir');
const requestLog = requiredArg('request-log');
const networkOut = requiredArg('network-out');
const desktopShot = arg('screenshot-desktop');
const mobileShot = arg('screenshot-mobile');
const chatToken = arg('chat-token', 'fixture-chat-token');
const barrierFile = requiredArg('barrier-file');
const capturesOut = arg('captures-out', path.join(path.dirname(networkOut), 'browser-run-bodies.json'));

const cdp = await connectCdp(cdpport);
const { send, evalJs, waitFor, pressKey, screenshot: capture, events } = cdp;
const SHADOW = `document.querySelector('#inspectorHost')?.shadowRoot`;

async function setInput(selector, value) {
  return evalJs(`(() => {
    const inp = document.querySelector(${JSON.stringify(selector)});
    if (!inp) return false;
    const proto = inp.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
    const setter = Object.getOwnPropertyDescriptor(proto, 'value').set;
    setter.call(inp, ${JSON.stringify(value)});
    inp.dispatchEvent(new Event('input', { bubbles: true }));
    inp.dispatchEvent(new Event('change', { bubbles: true }));
    return true;
  })()`);
}

async function click(selector) {
  return evalJs(`(() => {
    const el = document.querySelector(${JSON.stringify(selector)});
    if (!el || el.disabled) return false;
    el.click();
    return true;
  })()`);
}

async function shadowClick(testId) {
  return evalJs(`(() => {
    const sh = ${SHADOW};
    const el = sh && sh.querySelector('[data-testid="' + ${JSON.stringify(testId)} + '"]');
    if (!el || el.disabled) return false;
    el.click();
    return true;
  })()`);
}

async function readNet() {
  return evalJs(`JSON.parse(JSON.stringify(window.__q4smHarnessNet || { requests: [], maxActive: {} }))`);
}

function diagRequests(net) {
  return net.requests.filter((r) => r.path.startsWith('/diag/') || r.path === '/lab' || r.path.startsWith('/inspector-assets/'));
}

function shadowText(testId) {
  return evalJs(`(() => { const sh = ${SHADOW}; const el = sh && sh.querySelector('[data-testid="' + ${JSON.stringify(testId)} + '"]'); return el ? el.textContent : ''; })()`);
}

async function waitShadowPredicate(body, timeout = 12000, label = 'shadow predicate') {
  await waitFor(`(() => { const sh = ${SHADOW}; if (!sh) return false; return Boolean(${body}); })()`, timeout, label);
}

async function readInspectorBinding() {
  return evalJs(`(() => {
    const sh = ${SHADOW};
    if (!sh) return null;
    const q = (id) => sh.querySelector('[data-testid="' + id + '"]');
    const token3 = q('token-pos-3')?.textContent || '';
    const token4 = q('token-pos-4')?.textContent || '';
    const rows = [...sh.querySelectorAll('[data-testid="events-table"] tbody tr')].map((r) => r.innerText);
    return {
      run_id: q('snapshot-run-id')?.textContent.trim() || '',
      state: q('status-state')?.textContent.trim() || '',
      terminal: q('status-terminal')?.textContent.trim() || '',
      token3,
      token4,
      rows,
      result_state: q('result-state')?.textContent.trim() || '',
      result_output_ids: q('result-output-ids')?.textContent.trim() || '',
      binding_run_id: q('chat-binding-run-id')?.textContent.trim() || '',
      binding_request_id: q('chat-binding-request-id')?.textContent.trim() || '',
      binding_chat_id: q('chat-binding-chat-id')?.textContent.trim() || '',
      binding_adapter_profile: sh.querySelector('[data-testid="chat-binding-panel"]')?.textContent || '',
      generation_state: q('chat-generation-state')?.textContent.trim() || '',
      delivery_status: q('chat-delivery-status')?.textContent.trim() || '',
      deltas: [...sh.querySelectorAll('[data-testid^="chat-delta-"]')].map((r) => r.innerText),
      inspect_match: q('chat-inspect-target-match')?.textContent.trim() || '',
      layout: q('inspector-root')?.dataset.layout || '',
      role: q('inspector-root')?.getAttribute('role') || '',
      empty_reasons: q('inspector-empty-reasons')?.textContent || '',
    };
  })()`);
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
// Capture the actual browser JSON bodies for run events/result endpoints so the
// permanent mobile run can be compared byte-for-byte (canonical JSON) with MCP.
await send('Page.addScriptToEvaluateOnNewDocument', { source: `
window.__q166RunBodyCaptures = [];
const __q166OrigFetch = window.fetch.bind(window);
window.fetch = async (...args) => {
  const res = await __q166OrigFetch(...args);
  try {
    const url = new URL(res.url, location.href);
    if (
      res.ok &&
      url.origin === location.origin &&
      url.pathname.startsWith('/diag/v1/runs/run_') &&
      (url.pathname.endsWith('/events') || url.pathname.endsWith('/result'))
    ) {
      const entry = { path: url.pathname, search: url.search, status: res.status };
      window.__q166RunBodyCaptures.push(entry);
      res.clone().json().then((body) => { entry.body = body; }).catch((err) => { entry.failure = String((err && err.name) || err); });
    }
  } catch {}
  return res;
};
` });
await send('Page.navigate', { url: `${origin}/#token=${encodeURIComponent(chatToken)}` });
await waitFor(
  `document.querySelector('#statusRow')?.classList.contains('online') && window.__qwen4 && location.hash === ''`,
  15000,
  'shell boots with Q166 fixture health',
);

const report = { checks: {}, phases: {}, network: null };
check(await evalJs(`document.querySelector('#navTest')?.classList.contains('active')`), 'Test is the active first navigation item');
check(await evalJs(`document.querySelector('#loadedModel')?.textContent === 'qwen4-35b-a3b'`), 'model bar shows loaded configured fixture model');
const fixtureLine = await evalJs(`document.querySelector('#fixtureIdentity')?.textContent || ''`);
check(
  fixtureLine.includes('offline_fake_chat_cpu_v1') &&
    fixtureLine.includes('chat-fixture-gen-1') &&
    fixtureLine.includes('chat_two_token_v1') &&
    fixtureLine.includes('101,102,103'),
  'Test exposes configured fixture identity, generation, preset and input IDs',
);
check(await evalJs(`document.querySelector('#testOutputLimit') && !document.querySelector('#testOutputLimit').disabled`), 'output limit control is visible and adjustable');
check(await evalJs(`document.querySelector('#profileToggle') && !document.querySelector('#profileToggle').disabled && !document.querySelector('#profileToggle').checked`), 'Profile this reply is available and off by default');
check(await evalJs(`document.querySelector('#stopBtn')?.hidden === true`), 'Stop is hidden when idle');
check((await evalJs(`document.querySelector('#museModelStatus')?.textContent || ''`)).includes('unavailable'), 'Muse is marked unavailable');
for (const id of ['navTest', 'navModels', 'navRuns', 'navAgents']) {
  check(await evalJs(`Boolean(document.querySelector('#${id}'))`), `navigation exposes ${id}`);
}
const bootNet = await readNet();
check(diagRequests(bootNet).length === 0, 'boot sends zero diagnostics, lab bootstrap or Inspector asset requests');

// Preserve a draft while reaching Models and Agents without raw JSON or palette.
check(await setInput('#input', 'draft preserved across panels'), 'draft entered before navigation');
check(await click('#navModels'), 'Models navigation clickable');
await waitFor(`Boolean(document.querySelector('#modelsPanel'))`, 5000, 'Models panel opens');
const modelsText = await evalJs(`document.querySelector('#modelsPanel')?.textContent || ''`);
check(
  modelsText.includes('offline_fake_chat_cpu_v1') &&
    modelsText.includes('Muse Glimmer 1.5') &&
    modelsText.includes('unavailable') &&
    modelsText.includes('no qualified resident Muse Glimmer 1.5 chat worker') &&
    !modelsText.includes('Load model'),
  'Models panel shows configured CPU fixture and explicit unavailable Muse without pretend Load',
);
check((await diagRequests(await readNet())).length === 0, 'Models navigation adds zero diagnostics traffic');
await pressKey('Escape');
await waitFor(`!document.querySelector('#modelsPanel')`, 3000, 'Models panel closes');
check(await evalJs(`document.querySelector('#input').value === 'draft preserved across panels'`), 'Models panel preserves draft');
check(await click('#navAgents'), 'Agents navigation clickable');
await waitFor(`Boolean(document.querySelector('#agentsPanel'))`, 5000, 'Agents panel opens');
const agentsText = await evalJs(`document.querySelector('#agentsPanel')?.textContent || ''`);
check(
  agentsText.includes('Use inference from a client') &&
    agentsText.includes('Inspect runs via MCP') &&
    agentsText.includes('diag_v1_chat_start') &&
    agentsText.includes('stdio') &&
    !agentsText.includes(chatToken),
  'Agents panel explains inference/MCP paths with placeholders and no leaked secret',
);
await pressKey('Escape');
await waitFor(`!document.querySelector('#agentsPanel')`, 3000, 'Agents panel closes');

// Profile off ordinary send must add zero diagnostic traffic and preserve scripted chat path.
const netBeforeOrdinary = await readNet();
const beforeDiag = diagRequests(netBeforeOrdinary).length;
check(await setInput('#input', 'ordinary unprofiled send'), 'unprofiled prompt entered');
check(await click('#sendBtn'), 'unprofiled Send works');
await waitFor(
  `(() => { const a = [...document.querySelectorAll('.msg.assistant')].at(-1); return window.__qwen4.state.stream === null && a && a.querySelector('.assistant-body')?.textContent.includes('Fixture reply.'); })()`,
  12000,
  'scripted unprofiled fixture reply completes',
);
const netAfterOrdinary = await readNet();
const ordinaryChats = netAfterOrdinary.requests.filter((r) => r.path === '/v1/chat/completions');
check(ordinaryChats.length === 1 && !ordinaryChats[0].headers.chat_arm_present, 'ordinary Send posts unarmed chat only');
check(diagRequests(netAfterOrdinary).length === beforeDiag, 'Profile off adds zero diagnostic traffic to Send');
check(await evalJs(`!document.querySelector('.msg.assistant.last .profile-binding')`), 'ordinary reply is not bound');

// Empty Inspector opens from navigation/header without raw JSON and explains missing evidence.
check(await click('#inspectorBtn'), 'header Inspector entry opens empty observer');
await waitFor(`Boolean(${SHADOW}) && ${SHADOW}.querySelector('[data-testid="inspector-root"]')?.dataset.inspectorOpen === 'true'`, 12000, 'empty Inspector opens');
await waitShadowPredicate(`sh.querySelector('[data-testid="inspector-empty-reasons"]')?.textContent.includes('No run selected') && sh.querySelector('[data-testid="inspector-empty-reasons"]')?.textContent.includes('layer/device timing') && sh.querySelector('[data-testid="chat-binding-missing"]')?.textContent.includes('No bound chat reply selected') && sh.querySelectorAll('[data-testid="operations-table"] tbody tr').length === 7 && sh.querySelectorAll('[data-testid="chat-operations-table"] tbody tr').length === 3`, 12000, 'empty Inspector exposes missing-evidence reasons and operation matrix');
await pressKey('Escape');
await waitFor(`document.querySelector('#inspectorHost')?.hidden === true && document.querySelector('#inspectorBtn')?.getAttribute('aria-expanded') === 'false'`, 5000, 'empty Inspector closes with Escape');
check(await evalJs(`document.activeElement === document.querySelector('#inspectorBtn')`), 'empty Inspector close restores header focus');

// 390px: Test bar/settings/Profile visible, draft/history preserved, nav reachable via sidebar.
await send('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 1, mobile: true });
check(await setInput('#input', 'mobile draft preserved'), 'mobile draft entered');
check(await evalJs(`(() => { const r = document.querySelector('#testSettings').getBoundingClientRect(); const m = document.querySelector('#modelBar').getBoundingClientRect(); return r.width > 0 && r.height > 0 && m.width > 0 && m.height > 0 && document.querySelector('#profileToggle').getBoundingClientRect().width > 0 && document.querySelector('#testOutputLimit').getBoundingClientRect().width > 0; })()`), '390px model bar and Test settings visible');
check(await evalJs(`document.querySelector('#thread').textContent.includes('Fixture reply.')`), '390px preserves chat history');
check(await click('#sbOpenBtn'), '390px sidebar opens');
await waitFor(`document.body.classList.contains('sb-open')`, 3000, 'mobile sidebar open');
check(await click('#navModels'), '390px Models reachable from sidebar');
await waitFor(`Boolean(document.querySelector('#modelsPanel'))`, 4000, 'mobile Models panel opens');
await pressKey('Escape');
await waitFor(`!document.querySelector('#modelsPanel')`, 3000, 'mobile Models panel closes');
await evalJs(`document.querySelector('#scrim').click()`);
await waitFor(`!document.body.classList.contains('sb-open')`, 3000, 'mobile sidebar closes');
check(await evalJs(`document.querySelector('#input').value === 'mobile draft preserved'`), '390px navigation preserves draft');
await send('Emulation.setDeviceMetricsOverride', { width: 1280, height: 900, deviceScaleFactor: 1, mobile: false });
check(await setInput('#testOutputLimit', '1'), 'output limit adjustable to 1');
check((await evalJs(`document.querySelector('#fixtureIdentity').textContent`)).includes('output 1 of 8'), 'effective output limit reflected visibly');
check(await setInput('#testOutputLimit', '2'), 'output limit adjustable to 2');
check((await evalJs(`document.querySelector('#fixtureIdentity').textContent`)).includes('output 2 of 8'), 'output limit restored to 2');
check(await evalJs(`document.querySelector('#input').value === 'mobile draft preserved'`), 'desktop resize preserves draft');
if (desktopShot) {
  const bytes = await capture(desktopShot);
  check(bytes > 1000, 'desktop screenshot captured');
}

// Full 390 px mobile profiled run: hold after token 201, inspect and complete at 390.
await send('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 1, mobile: true });
await sleep(200);
await waitFor(`window.innerWidth === 390`, 3000, 'mobile send width 390');
check(await evalJs(`window.innerWidth === 390`), 'mobile send width 390');

// Profile on live send: hold after token 201, observe through browser Inspector before DONE.
const beforeProfileNet = await readNet();
const beforeProfileDiag = diagRequests(beforeProfileNet).length;
check(await evalJs(`(() => { const t = document.querySelector('#profileToggle'); t.checked = true; t.dispatchEvent(new Event('change', { bubbles: true })); return t.checked; })()`), 'Profile this reply explicitly armed');
check((await evalJs(`document.querySelector('#profileStatus').textContent`)).includes('Armed'), 'armed status visible before send');
check(await setInput('#input', 'Profile live prompt'), 'profile prompt entered');
check(await click('#sendBtn'), 'profiled Send dispatched once');
await waitFor(
  `(() => { const last = [...document.querySelectorAll('.msg.assistant')].at(-1); const b = last?.querySelector('.profile-binding'); return window.__qwen4.state.stream !== null && b && b.dataset.runId && last.querySelector('.assistant-body')?.textContent.includes('Hello'); })()`,
  12000,
  'profiled reply held after token 201 with bound message',
);
const binding = await evalJs(`(() => { const b = [...document.querySelectorAll('.msg.assistant')].at(-1).querySelector('.profile-binding'); return { run_id: b.dataset.runId, chat_id: b.dataset.chatId, request_id: b.dataset.requestId, delivery: b.dataset.delivery, text: [...document.querySelectorAll('.msg.assistant')].at(-1).querySelector('.assistant-body')?.textContent || '', inspect: Boolean(b.querySelector('[data-testid="inspect-reply"]')), stop_visible: !document.querySelector('#stopBtn').hidden }; })()`);
check(/^run_[0-9a-f]{12}$/.test(binding.run_id) && /^chatcmpl-/.test(binding.chat_id), 'bound assistant message exposes run and chat IDs');
check(binding.text.includes('Hello') && !binding.text.includes(' world'), 'browser holds at first token before DONE');
check(binding.inspect && binding.stop_visible, 'Inspect and explicit Stop are visible while held');
const netHeld = await readNet();
const armReqs = netHeld.requests.filter((r) => r.path === '/diag/v1/chat/arms');
const profChatReqs = netHeld.requests.filter((r) => r.path === '/v1/chat/completions').slice(-1);
const profChat = profChatReqs[0];
check(armReqs.length === 1 && armReqs[0].status === 200 && armReqs[0].headers.csrf_present && !armReqs[0].headers.authorization_present, 'one CSRF-protected arm request without chat credential');
check(profChat && profChat.headers.chat_arm_present && profChat.headers.authorization_matches_fixture_token && !profChat.headers.csrf_present, 'one armed chat POST carries chat credential and no diagnostic CSRF');
check(profChat.responseHeaders['x-q4sm-run-id'] === binding.run_id && profChat.responseHeaders['x-q4sm-chat-id'] === binding.chat_id, 'chat response headers bind same run and chat IDs');
check(diagRequests(netHeld).filter((r) => r.path === '/diag/v1/chat/runs').length === 0, 'browser never submits a second typed chat start');
check(diagRequests(netHeld).length >= beforeProfileDiag + 1, 'explicit profiled Send uses arm request only as diagnostic mutation');

// Open Inspector via Inspect on the live bound message and observe token 201 at position 3 before DONE.
check(await evalJs(`(() => { const b = [...document.querySelectorAll('.msg.assistant')].at(-1).querySelector('[data-testid="inspect-reply"]'); if (!b) return false; b.click(); return true; })()`), 'Inspect on live bound reply opens Inspector');
await waitFor(`Boolean(${SHADOW}) && ${SHADOW}.querySelector('[data-testid="inspector-root"]')?.dataset.inspectorOpen === 'true'`, 15000, 'Inspector opens');
await waitShadowPredicate(`sh.querySelectorAll('[data-testid="operations-table"] tbody tr').length === 7 && sh.querySelectorAll('[data-testid="chat-operations-table"] tbody tr').length === 3`, 12000, 'Inspector shows seven core plus three chat operations');
await waitShadowPredicate(`sh.querySelector('[data-testid="snapshot-run-id"]')?.textContent.trim() === ${JSON.stringify(binding.run_id)} && sh.querySelector('[data-testid="token-pos-3"]')?.textContent.includes('201') && sh.querySelector('[data-testid="status-terminal"]')?.textContent.trim() === 'false' && sh.querySelector('[data-testid="chat-binding-chat-id"]')?.textContent.trim() === ${JSON.stringify(binding.chat_id)} && sh.querySelector('[data-testid="chat-binding-request-id"]')?.textContent.trim() === ${JSON.stringify(binding.request_id)}`, 15000, 'Inspector bound live run token 201 before DONE');
const liveInspector = await readInspectorBinding();
check(await evalJs(`window.innerWidth === 390`), 'mobile inspect live width 390');
check(liveInspector.layout === 'sheet' && liveInspector.role === 'dialog', 'mobile Inspector opens as a 390px sheet');
check(liveInspector.token3.includes('201') && liveInspector.state === 'running' && liveInspector.terminal === 'false', 'Inspector bound live run token 201 before DONE');
check(liveInspector.token4.includes('pending / not emitted'), 'Inspector shows no second token before release');
check(liveInspector.delivery_status.includes('complete=false') && !liveInspector.generation_state.includes('succeeded'), 'Inspector keeps generation and delivery nonterminal before DONE');
check(liveInspector.binding_run_id === binding.run_id && liveInspector.binding_chat_id === binding.chat_id && liveInspector.binding_request_id === binding.request_id, 'Inspector binding matches assistant message and chat headers');
check(liveInspector.inspect_match.includes('request=true') && liveInspector.inspect_match.includes('chat=true'), 'Inspector verifies exact immutable attempt target');
report.phases.live_before_done = { message: binding, inspector: liveInspector };
writeJson(path.join(syncDir, 'ui_observed.json'), {
  run_id: binding.run_id,
  chat_id: binding.chat_id,
  request_id: binding.request_id,
  message_text: binding.text,
  inspector: liveInspector,
});

// Wait for actual SDK MCP observation and release of the barrier by the Python coordinator.
await waitJson(path.join(syncDir, 'mcp_observed.json'), 25000);
await waitFor(`window.__qwen4.state.stream === null`, 15000, 'browser profiled reply completes after barrier release');
await waitFor(
  `(() => { const a = [...document.querySelectorAll('.msg.assistant')].at(-1); const b = a?.querySelector('.profile-binding'); return b && b.dataset.delivery === 'complete' && a.querySelector('.assistant-body')?.textContent.includes('Hello world') && !a.querySelector('[data-testid="delivery-incomplete"]'); })()`,
  10000,
  'browser renders complete profiled reply',
);
await waitShadowPredicate(`sh.querySelector('[data-testid="token-pos-4"]')?.textContent.includes('202') && sh.querySelector('[data-testid="status-terminal"]')?.textContent.trim() === 'true' && sh.querySelector('[data-testid="result-state"]')?.textContent.trim() === 'succeeded' && sh.querySelector('[data-testid="result-output-ids"]')?.textContent.includes('201, 202') && sh.querySelector('[data-testid="chat-delivery-status"]')?.textContent.includes('complete') && sh.querySelector('[data-testid="chat-generation-state"]')?.textContent.includes('succeeded')`, 15000, 'Inspector completes with token 202 and matching delivery');
const finalInspector = await readInspectorBinding();
check(finalInspector.deltas.length === 2 && finalInspector.deltas.some((r) => r.includes('201')) && finalInspector.deltas.some((r) => r.includes('202')), 'Inspector displays bounded reply deltas for token 201 and 202');
report.phases.live_after_done = { inspector: finalInspector };
check(await evalJs(`window.innerWidth === 390`), 'mobile profiled run completes at 390');
report.phases.mobile_profiled_run = {
  width: 390,
  run_id: binding.run_id,
  token3: liveInspector.token3,
  token4: finalInspector.token4,
};
writeJson(path.join(syncDir, 'ui_completed.json'), {
  run_id: binding.run_id,
  chat_id: binding.chat_id,
  request_id: binding.request_id,
  message_text: await evalJs(`([...document.querySelectorAll('.msg.assistant')].at(-1)?.querySelector('.assistant-body')?.textContent) || ''`),
  inspector: finalInspector,
});

// 390px Inspector sheet + close/focus/draft/history preservation.
check(await setInput('#input', '390 live draft preserved'), 'draft prepared before 390px sheet close');
await send('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 1, mobile: true });
await waitShadowPredicate(`sh.querySelector('[data-testid="inspector-root"]')?.dataset.layout === 'sheet' && sh.querySelector('[data-testid="inspector-root"]')?.getAttribute('role') === 'dialog'`, 6000, '390px Inspector becomes a sheet');
const sheetBox = await evalJs(`(() => { const h = document.querySelector('#inspectorHost'); const r = h.getBoundingClientRect(); return { w: r.width, h: r.height, iw: innerWidth, ih: innerHeight }; })()`);
check(sheetBox.w === 390 && sheetBox.h > 700, '390px Inspector sheet fills viewport');
if (mobileShot) {
  const bytes = await capture(mobileShot);
  check(bytes > 1000, 'mobile screenshot captured');
}
await pressKey('Escape');
await waitFor(`document.querySelector('#inspectorHost')?.hidden === true && document.querySelector('#inspectorBtn')?.getAttribute('aria-expanded') === 'false'`, 5000, '390px sheet closes with Escape');
check(await evalJs(`document.activeElement?.dataset?.testid === 'inspect-reply'`), '390px sheet close returns focus to the exact Inspect trigger');
check(await evalJs(`document.querySelector('#input').value === '390 live draft preserved'`), '390px live profiling cycle preserves draft');
check(await evalJs(`document.querySelector('#thread').textContent.includes('Hello world') && document.querySelector('#thread').textContent.includes('Fixture reply.')`), '390px preserves both ordinary and profiled history');
await send('Emulation.setDeviceMetricsOverride', { width: 1280, height: 900, deviceScaleFactor: 1, mobile: false });

// Reverse direction: MCP started run held after 201 is observed and cancelled via UI.
const reverse = await waitJson(path.join(syncDir, 'reverse_started.json'), 30000);
await waitFor(`Boolean(${SHADOW})`, 4000, 'Inspector root still mounted for reverse observation');
const opened = await evalJs(`(() => { const b = document.querySelector('#inspectorBtn'); if (!b || b.hidden) return false; if (document.querySelector('#inspectorHost').hidden) b.click(); return true; })()`);
check(opened, 'Inspector available for MCP-started reverse run');
await waitFor(`Boolean(${SHADOW}) && ${SHADOW}.querySelector('[data-testid="inspector-root"]')?.dataset.inspectorOpen === 'true'`, 12000, 'Inspector reopens for reverse run');
await waitShadowPredicate(`Boolean(sh.querySelector('[data-testid="run-row-${reverse.run_id}"] button'))`, 15000, 'MCP-started run appears in Inspector run list');
check(
  await evalJs(`(() => { const sh = ${SHADOW}; const b = sh.querySelector('[data-testid="run-row-${reverse.run_id}"] button'); if (!b) return false; b.click(); return true; })()`),
  'MCP-started reverse run selectable in Inspector',
);
await waitShadowPredicate(`sh.querySelector('[data-testid="snapshot-run-id"]')?.textContent.trim() === ${JSON.stringify(reverse.run_id)} && sh.querySelector('[data-testid="token-pos-3"]')?.textContent.includes('201') && sh.querySelector('[data-testid="status-terminal"]')?.textContent.trim() === 'false' && sh.querySelector('[data-testid="chat-binding-chat-id"]')?.textContent.trim() === ${JSON.stringify(reverse.chat_id)}`, 15000, 'Inspector observes MCP-started run token 201 before cancel');
const reverseBefore = await readInspectorBinding();
check(reverseBefore.token3.includes('201') && reverseBefore.state === 'running' && reverseBefore.terminal === 'false', 'Inspector observes MCP-started run token 201 before cancel');
check(!reverseBefore.token4.includes('202') && reverseBefore.delivery_status.includes('complete=false'), 'MCP-started run holds before DONE with nonterminal delivery');
writeJson(path.join(syncDir, 'reverse_ui_observed.json'), { run_id: reverse.run_id, inspector: reverseBefore });
check(await shadowClick('cancel-button'), 'UI cancel targets MCP-started bound run');
await waitShadowPredicate(`sh.querySelector('[data-testid="status-state"]')?.textContent.trim() === 'cancelled' && sh.querySelector('[data-testid="status-terminal"]')?.textContent.trim() === 'true' && sh.querySelector('[data-testid="result-state"]')?.textContent.trim() === 'cancelled' && sh.querySelector('[data-testid="result-output-ids"]')?.textContent.includes('201') && !sh.querySelector('[data-testid="result-output-ids"]')?.textContent.includes('202') && sh.querySelector('[data-testid="events-table"]')?.textContent.includes('state=cancelled')`, 15000, 'UI cancel reconciles MCP-started run to cancelled without fabricating 202');
const reverseAfter = await readInspectorBinding();
check(reverseAfter.state === 'cancelled' && reverseAfter.terminal === 'true' && reverseAfter.result_output_ids.includes('201') && !reverseAfter.result_output_ids.includes('202'), 'UI cancel reconciles MCP-started run to cancelled without fabricating 202');
report.phases.reverse_cancel = { before: reverseBefore, after: reverseAfter };
writeJson(path.join(syncDir, 'reverse_cancelled.json'), { run_id: reverse.run_id, inspector: reverseAfter });

// Final redaction/cleanup assertions inside browser.
const net = await readNet();
for (const r of net.requests) {
  check(r.sameOrigin && r.origin === origin, `request stays same-origin: ${r.method} ${r.path}`);
  if (r.path.startsWith('/diag/') || r.path === '/lab' || r.path.startsWith('/inspector-assets/')) {
    check(!r.headers.authorization_present, `no chat credential on ${r.method} ${r.path}`);
    check(!r.headers.chat_arm_present, `no arm handle on ${r.method} ${r.path}`);
  }
  if (r.path === '/v1/chat/completions' || r.path === '/v1/telemetry' || r.path === '/health') {
    check(!r.headers.csrf_present, `no diagnostic CSRF on ${r.method} ${r.path}`);
  }
}
const rawNet = JSON.stringify(net);
check(!rawNet.includes(chatToken), 'network transcript never contains raw chat token');
check(!rawNet.includes('arm_handle'), 'network transcript never contains raw arm handle');
const exceptions = events.filter((e) => e.method === 'Runtime.exceptionThrown');
const consoleErrors = events.filter((e) => e.method === 'Runtime.consoleAPICalled' && e.params.type === 'error');
check(exceptions.length === 0, `no uncaught browser runtime exceptions (${JSON.stringify(exceptions.slice(0, 3)).slice(0, 1200)})`);
check(consoleErrors.length === 0, `no browser console errors (${consoleErrors.length}) ${JSON.stringify(consoleErrors.slice(0, 3)).slice(0, 1200)}`);
const fixtureLog = readJsonLines(requestLog);
check(!fixtureLog.some((e) => e.route === 'fixture_rejected' || e.denied_reason), 'Q166 fixture denied no request');
let ledger = [];
for (let i = 0; i < 80; i += 1) {
  ledger = readJsonLines(path.join(path.dirname(barrierFile), 'chat-worker-ledger.jsonl'));
  if (ledger.length === 2 && ledger.every((e) => e.gen_count === 1 && e.reaped === true)) break;
  await sleep(50);
}
check(ledger.length === 2 && ledger.every((e) => e.gen_count === 1 && e.reaped === true), 'two bound sends produced exactly two reaped children with one GEN each');
report.checks = {
  desktop_and_390: true,
  models_and_agents: true,
  profile_off_zero_diagnostics: true,
  live_causality_browser_before_done: true,
  inspector_binding_matches: true,
  reverse_mcp_ui_cancel: true,
  uncaught_exceptions: exceptions.length,
  console_errors: consoleErrors.length,
};
report.fixture_request_log = fixtureLog;
report.worker_ledger = ledger;
report.fetch_requests = redactedNetworkSummary(net.requests);
for (let i = 0; i < 80; i += 1) {
  const pending = await evalJs(`(window.__q166RunBodyCaptures || []).some((e) => !e.body && !e.failure)`);
  if (!pending) break;
  await sleep(25);
}
const browserBodies = await evalJs('JSON.parse(JSON.stringify(window.__q166RunBodyCaptures || []))');
check(browserBodies.filter((e) => e.body && e.path.endsWith('/events')).length >= 1, 'browser captured actual run event response bodies');
check(browserBodies.filter((e) => e.body && e.path.endsWith('/result')).length >= 1, 'browser captured actual run result response bodies');
writeJson(capturesOut, browserBodies);
report.browser_run_body_capture_count = browserBodies.length;
writeJson(networkOut, report);
console.log('ALL_Q166_CHAT_BINDING_BROWSER_CHECKS_PASS');
cdp.close();
