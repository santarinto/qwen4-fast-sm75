import fs from 'node:fs';
import path from 'node:path';
import {
  arg,
  requiredArg,
  check,
  connectCdp,
  sleep,
  writeJson,
} from './inspector_common.mjs';

const cdpport = Number(arg('cdp-port', '9361'));
const originArg = requiredArg('url').replace(/\/+$/, '');
const syncDir = requiredArg('sync-dir');
const chatToken = arg('chat-token', 'fixture-chat-token');
const mode = requiredArg('mode');
const barrierFile = arg('barrier-file', '');

const cdp = await connectCdp(cdpport);
const { send, evalJs, waitFor, events } = cdp;
const SHADOW = `document.querySelector('#inspectorHost')?.shadowRoot`;

await send('Page.enable');
await send('Runtime.enable');
await send('Network.enable');
await send('Emulation.setDeviceMetricsOverride', {
  width: 390,
  height: 844,
  deviceScaleFactor: 1,
  mobile: true,
});

async function boot() {
  await send('Page.navigate', {
    url: `${originArg}/#token=${encodeURIComponent(chatToken)}`,
  });
  await waitFor(
    `document.querySelector('#statusRow')?.classList.contains('online') && window.__qwen4 && location.hash === ''`,
    15000,
    'shell boots at 390',
  );
  await waitFor(`window.innerWidth === 390`, 4000, '390 viewport active');
}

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

async function readProfileBinding() {
  return evalJs(`(() => {
    const b = document.querySelector('.msg.assistant .profile-binding');
    if (!b) return null;
    return {
      runId: b.dataset.runId || '',
      chatId: b.dataset.chatId || '',
      requestId: b.dataset.requestId || '',
      delivery: b.dataset.delivery || '',
    };
  })()`);
}

async function readGateState() {
  return evalJs(`(() => {
    const sh = ${SHADOW};
    if (!sh) return null;
    const q = (id) => sh.querySelector('[data-testid="' + id + '"]');
    return {
      gate: q('binding-gate')?.dataset.gateState || null,
      gateText: q('binding-gate-message')?.textContent || '',
      hasSnapshot: Boolean(q('snapshot-run-id')),
      token3: q('token-pos-3')?.textContent || '',
      token4: q('token-pos-4')?.textContent || '',
      hasChatBinding: Boolean(q('chat-binding-chat-id')),
      chatBindingId: q('chat-binding-chat-id')?.textContent.trim() || '',
      hasEventsTable: Boolean(q('events-table')),
      hasResultState: Boolean(q('result-state')),
      cancelDisabled: Boolean(q('cancel-button')?.disabled),
      match: q('chat-inspect-target-match')?.textContent || '',
      state: q('status-state')?.textContent.trim() || '',
      terminal: q('status-terminal')?.textContent.trim() || '',
      layout: q('inspector-root')?.dataset.layout || '',
      role: q('inspector-root')?.getAttribute('role') || '',
      resultState: q('result-state')?.textContent.trim() || '',
      resultOutputIds: q('result-output-ids')?.textContent.trim() || '',
      snapshotRunId: q('snapshot-run-id')?.textContent.trim() || '',
      chatBindingRequestId: q('chat-binding-request-id')?.textContent.trim() || '',
    };
  })()`);
}

function assertLocked(state, label) {
  check(state && state.gate === 'mismatch', `${label}: binding gate reports mismatch (${state && state.gate})`);
  check(!state.hasSnapshot, `${label}: snapshot evidence hidden`);
  check(!state.token3, `${label}: token evidence hidden`);
  check(!state.hasChatBinding, `${label}: chat binding evidence hidden`);
  check(!state.hasEventsTable, `${label}: event table hidden`);
  check(!state.hasResultState, `${label}: result evidence hidden`);
  check(state.cancelDisabled === true, `${label}: Cancel disabled while fail-closed`);
}

async function clickInspectSaved() {
  const clicked = await evalJs(`(() => {
    const a = [...document.querySelectorAll('.msg.assistant')].at(-1);
    const b = a?.querySelector('[data-testid="inspect-reply"]');
    if (!b) return false;
    b.click();
    return true;
  })()`);
  check(clicked, 'Inspect control clickable on saved bound reply');
  await waitFor(
    `Boolean(${SHADOW}) && ${SHADOW}.querySelector('[data-testid="inspector-root"]')?.dataset.inspectorOpen === 'true'`,
    12000,
    'Inspector open',
  );
}

async function assertNoRuntimeErrors(label) {
  const exceptions = events.filter((e) => e.method === 'Runtime.exceptionThrown');
  const consoleErrors = events.filter(
    (e) => e.method === 'Runtime.consoleAPICalled' && e.params.type === 'error',
  );
  check(
    exceptions.length === 0,
    `${label}: no uncaught browser runtime exceptions ${JSON.stringify(exceptions.slice(0, 2)).slice(0, 800)}`,
  );
  check(consoleErrors.length === 0, `${label}: no console errors (${consoleErrors.length})`);
}

if (mode === 'send-restored') {
  await boot();
  check(
    await evalJs(`(() => {
      const t = document.querySelector('#profileToggle');
      t.checked = true;
      t.dispatchEvent(new Event('change', { bubbles: true }));
      return t.checked;
    })()`),
    'Profile toggle armed for saved reply',
  );
  check(await setInput('#input', 'offline test restored'), 'restored prompt entered');
  check(
    await evalJs(`(() => {
      const b = document.querySelector('#sendBtn');
      if (!b || b.disabled) return false;
      b.click();
      return true;
    })()`),
    'profiled send clicked at 390',
  );
  await waitFor(
    `(() => {
      const a = [...document.querySelectorAll('.msg.assistant')].at(-1);
      const b = a?.querySelector('.profile-binding');
      return !window.__qwen4.state.stream && b && b.dataset.delivery === 'complete' &&
        a.querySelector('.assistant-body')?.textContent.includes('Hello world');
    })()`,
    15000,
    'saved profiled reply completes at 390',
  );
  check(await evalJs(`window.innerWidth === 390`), 'saved reply sent at 390');
  // Allow the workspace store write to settle before the journal is replaced.
  await sleep(1200);
  const binding = await readProfileBinding();
  check(
    binding && /^run_[0-9a-f]{12}$/.test(binding.runId) && /^chatcmpl-/.test(binding.chatId),
    'saved reply exposes immutable run/chat identity',
  );
  writeJson(path.join(syncDir, 'assistant.json'), binding);
  await assertNoRuntimeErrors('send-restored');
} else if (mode === 'delayed') {
  await boot();
  check(
    await evalJs(`(() => {
      const t = document.querySelector('#profileToggle');
      t.checked = true;
      t.dispatchEvent(new Event('change', { bubbles: true }));
      return t.checked;
    })()`),
    'Profile toggle armed for delayed lookup check',
  );
  check(await setInput('#input', 'delayed lookup'), 'delayed prompt entered');
  check(
    await evalJs(`(() => {
      const b = document.querySelector('#sendBtn');
      if (!b || b.disabled) return false;
      b.click();
      return true;
    })()`),
    'profiled send clicked for delayed lookup',
  );
  await waitFor(
    `(() => {
      const a = [...document.querySelectorAll('.msg.assistant')].at(-1);
      const b = a?.querySelector('.profile-binding');
      return window.__qwen4.state.stream !== null && b && b.dataset.runId &&
        a.querySelector('.assistant-body')?.textContent.includes('Hello');
    })()`,
    12000,
    'delayed lookup run held after token 201',
  );
  const binding = await readProfileBinding();
  check(binding && binding.runId && binding.chatId, 'delayed run has bound identity');
  check(await evalJs(`window.innerWidth === 390`), 'delayed lookup run held at 390');
  await evalJs(`(() => {
    window.__q166DelayChatReadMs = 1800;
    const orig = window.fetch.bind(window);
    window.fetch = async (...args) => {
      const input = args[0];
      const rawUrl = typeof input === 'string' ? input : (input && input.url) || String(input);
      const url = new URL(rawUrl, location.href);
      if (window.__q166DelayChatReadMs > 0 && url.pathname.startsWith('/diag/v1/chat/runs/')) {
        await new Promise((resolve) => setTimeout(resolve, window.__q166DelayChatReadMs));
      }
      return orig(...args);
    };
    return true;
  })()`);
  check(
    await evalJs(`(() => {
      const a = [...document.querySelectorAll('.msg.assistant')].at(-1);
      const b = a?.querySelector('[data-testid="inspect-reply"]');
      if (!b) return false;
      b.click();
      return true;
    })()`),
    'Inspect clicked while chat/runs lookup is delayed',
  );
  await waitFor(
    `Boolean(${SHADOW}) && ${SHADOW}.querySelector('[data-testid="inspector-root"]')?.dataset.inspectorOpen === 'true'`,
    12000,
    'Inspector open before delayed lookup resolves',
  );
  await waitFor(
    `(() => {
      const sh = ${SHADOW};
      return sh?.querySelector('[data-testid="binding-gate"]')?.dataset.gateState === 'pending';
    })()`,
    6000,
    'binding gate pending while lookup is delayed',
  );
  const pending = await readGateState();
  check(pending.gate === 'pending', 'delayed lookup shows explicit pending gate');
  check(!pending.hasSnapshot, 'pending lookup hides snapshot evidence');
  check(!pending.token3, 'pending lookup hides token evidence');
  check(!pending.hasChatBinding, 'pending lookup hides chat binding evidence');
  check(!pending.hasEventsTable, 'pending lookup hides event evidence');
  check(!pending.hasResultState, 'pending lookup hides result evidence');
  check(pending.cancelDisabled === true, 'pending lookup disables Cancel');
  await sleep(500);
  const stillPending = await readGateState();
  check(stillPending.gate === 'pending', 'delayed lookup remains pending before response');
  check(!stillPending.hasSnapshot && !stillPending.token3 && !stillPending.hasChatBinding && !stillPending.hasEventsTable && !stillPending.hasResultState, 'delayed lookup remains evidence-locked');
  check(stillPending.cancelDisabled === true, 'delayed lookup keeps Cancel disabled while pending');
  await evalJs(`window.__q166DelayChatReadMs = 0; true`);
  await waitFor(
    `(() => {
      const sh = ${SHADOW};
      return !sh?.querySelector('[data-testid="binding-gate"]') &&
        sh.querySelector('[data-testid="snapshot-run-id"]')?.textContent.trim() === ${JSON.stringify(binding.runId)} &&
        sh.querySelector('[data-testid="token-pos-3"]')?.textContent.includes('201') &&
        sh.querySelector('[data-testid="chat-binding-chat-id"]')?.textContent.trim() === ${JSON.stringify(binding.chatId)} &&
        sh.querySelector('[data-testid="cancel-button"]')?.disabled === false;
    })()`,
    12000,
    'delayed lookup verifies exact binding and enables evidence/Cancel',
  );
  const verified = await readGateState();
  check(verified.gate === null, 'verified lookup removes gate');
  check(verified.snapshotRunId === binding.runId, 'verified lookup shows bound run snapshot');
  check(verified.token3.includes('201'), 'verified lookup shows bound token evidence');
  check(verified.chatBindingId === binding.chatId, 'verified lookup shows matching chat id');
  check(verified.cancelDisabled === false, 'verified active target enables Cancel');
  check(
    verified.match.includes('request=true') &&
      verified.match.includes('chat=true') &&
      verified.match.includes('profile_generation=true') &&
      verified.match.includes('profile_digest=true'),
    'verified lookup confirms all immutable binding fields',
  );
  check(verified.layout === 'sheet' && verified.role === 'dialog', 'verified lookup stays in 390 sheet');
  // Sanity-check that verified Cancel carries the exact expected-binding headers.
  await evalJs(`(() => {
    window.__q166CancelCapture = null;
    const before = window.fetch.bind(window);
    window.fetch = async (...args) => {
      const input = args[0];
      const init = args[1] || {};
      const rawUrl = typeof input === 'string' ? input : (input && input.url) || String(input);
      const url = new URL(rawUrl, location.href);
      if (url.pathname.endsWith('/cancel')) {
        const h = new Headers(init.headers || (input && input.headers) || {});
        const picked = {};
        for (const name of [
          'x-q4sm-expected-chat-id',
          'x-q4sm-expected-request-id',
          'x-q4sm-expected-profile-id',
          'x-q4sm-expected-profile-generation',
          'x-q4sm-expected-profile-sha256',
          'x-q4sm-expected-capture-preset',
          'x-q4sm-expected-payload-sha256',
        ]) {
          picked[name] = h.get(name);
        }
        const response = await before(...args);
        window.__q166CancelCapture = { path: url.pathname, status: response.status, headers: picked };
        return response;
      }
      return before(...args);
    };
    return true;
  })()`);
  check(
    await evalJs(`(() => {
      const sh = ${SHADOW};
      const b = sh.querySelector('[data-testid="cancel-button"]');
      if (!b || b.disabled) return false;
      b.click();
      return true;
    })()`),
    'verified saved-reply Cancel clicked',
  );
  await waitFor(
    `(() => {
      const sh = ${SHADOW};
      return sh.querySelector('[data-testid="status-state"]')?.textContent.trim() === 'cancelled' &&
        sh.querySelector('[data-testid="status-terminal"]')?.textContent.trim() === 'true' &&
        sh.querySelector('[data-testid="result-state"]')?.textContent.trim() === 'cancelled';
    })()`,
    12000,
    'verified saved-reply Cancel reaches cancelled terminal',
  );
  const cancelCapture = await evalJs('JSON.parse(JSON.stringify(window.__q166CancelCapture))');
  check(cancelCapture && cancelCapture.status === 200, 'verified Cancel HTTP status 200');
  for (const [name, value] of Object.entries(cancelCapture.headers || {})) {
    check(Boolean(value), `verified Cancel header present: ${name}`);
  }
  writeJson(path.join(syncDir, 'delayed.json'), {
    binding,
    pending,
    still_pending: stillPending,
    verified,
    cancel_capture: cancelCapture,
  });
  fs.writeFileSync(barrierFile, 'release\n', 'utf8');
  await assertNoRuntimeErrors('delayed');
} else if (mode === 'replacement') {
  const expected = JSON.parse(fs.readFileSync(path.join(syncDir, 'assistant.json'), 'utf8'));
  await boot();
  await waitFor(
    `(() => {
      const a = [...document.querySelectorAll('.msg.assistant')].at(-1);
      const b = a?.querySelector('.profile-binding');
      return Boolean(b && b.dataset.runId);
    })()`,
    12000,
    'saved reply restored from workspace after journal replacement',
  );
  const restored = await readProfileBinding();
  check(
    restored.runId === expected.runId &&
      restored.chatId === expected.chatId &&
      restored.requestId === expected.requestId,
    'restored reply keeps the saved immutable binding values',
  );
  check(await evalJs(`window.innerWidth === 390`), 'restored reply opened at 390');
  const restoredMeta = await evalJs(`(() => {
    const ws = window.__qwen4?.WS;
    if (!ws) return null;
    for (const conv of Object.values(ws.convs || {})) {
      for (const n of Object.values(conv.nodes || {})) {
        const b = n.profileBinding;
        if (b && b.runId) {
          return {
            runId: b.runId,
            chatId: b.chatId,
            requestId: b.requestId,
            profileId: b.profileId,
            profileGeneration: b.profileGeneration,
            profileSha256: b.profileSha256,
            capturePreset: b.capturePreset,
            payloadSha256: b.payloadSha256,
          };
        }
      }
    }
    return null;
  })()`);
  check(
    restoredMeta &&
      restoredMeta.runId === expected.runId &&
      restoredMeta.chatId === expected.chatId &&
      restoredMeta.requestId === expected.requestId &&
      Boolean(restoredMeta.profileId) &&
      Boolean(restoredMeta.profileGeneration) &&
      /^[0-9a-f]{64}$/.test(restoredMeta.profileSha256 || '') &&
      Boolean(restoredMeta.capturePreset) &&
      /^[0-9a-f]{64}$/.test(restoredMeta.payloadSha256 || ''),
    'restored saved reply keeps complete immutable binding metadata for Inspect',
  );
  await clickInspectSaved();
  await waitFor(
    `(() => {
      const sh = ${SHADOW};
      return sh?.querySelector('[data-testid="binding-gate"]')?.dataset.gateState === 'mismatch';
    })()`,
    12000,
    'missing binding gate fail-closed',
  );
  const missing = await readGateState();
  assertLocked(missing, 'missing');
  check(missing.gateText.includes('could not be verified'), 'missing gate explains fail-closed state');
  writeJson(path.join(syncDir, 'missing_verified.json'), { restored, restored_meta: restoredMeta, missing });

  // Wait for the orchestrator to start a fresh fixture's run_000000000001 (B).
  const bStartedPath = path.join(syncDir, 'b_started.json');
  let bInfo = null;
  for (let i = 0; i < 400; i += 1) {
    if (fs.existsSync(bStartedPath)) {
      try {
        bInfo = JSON.parse(fs.readFileSync(bStartedPath, 'utf8'));
        break;
      } catch {}
    }
    await sleep(50);
  }
  check(Boolean(bInfo), 'fresh fixture run B started by orchestrator');
  check(
    bInfo.run_id === expected.runId &&
      bInfo.chat_id !== expected.chatId &&
      bInfo.request_id !== expected.requestId,
    'fresh fixture reuses run id with a different immutable binding',
  );

  // Fresh navigation restores the saved A reply again; B now occupies the reused run id.
  await boot();
  await waitFor(
    `(() => {
      const a = [...document.querySelectorAll('.msg.assistant')].at(-1);
      const b = a?.querySelector('.profile-binding');
      return Boolean(b && b.dataset.runId);
    })()`,
    12000,
    'saved reply restored again with B present',
  );
  const restoredAgain = await readProfileBinding();
  check(
    restoredAgain.runId === expected.runId && restoredAgain.chatId === expected.chatId,
    'second restore keeps saved A binding',
  );
  await clickInspectSaved();
  await waitFor(
    `(() => {
      const sh = ${SHADOW};
      return sh?.querySelector('[data-testid="binding-gate"]')?.dataset.gateState === 'mismatch';
    })()`,
    12000,
    'replacement binding gate mismatch',
  );
  const stale = await readGateState();
  assertLocked(stale, 'stale replacement');
  await sleep(700);
  const staleRecheck = await readGateState();
  assertLocked(staleRecheck, 'stale replacement recheck');
  writeJson(path.join(syncDir, 'stale_locked.json'), { restored: restoredAgain, stale, stale_recheck: staleRecheck });
  const continuePath = path.join(syncDir, 'stale_continue.json');
  for (let i = 0; i < 300; i += 1) {
    if (fs.existsSync(continuePath)) break;
    await sleep(50);
  }
  check(fs.existsSync(continuePath), 'orchestrator confirmed B still running while stale target locked');

  await waitFor(
    `Boolean(${SHADOW}?.querySelector('[data-testid="run-row-${bInfo.run_id}"] button'))`,
    12000,
    'B run listed while stale target remains locked',
  );
  check(
    await evalJs(`(() => {
      const sh = ${SHADOW};
      const b = sh.querySelector('[data-testid="run-row-${bInfo.run_id}"] button');
      if (!b) return false;
      b.click();
      return true;
    })()`),
    'intentional direct selection of B run row',
  );
  await waitFor(
    `(() => {
      const sh = ${SHADOW};
      return !sh?.querySelector('[data-testid="binding-gate"]') &&
        sh.querySelector('[data-testid="snapshot-run-id"]')?.textContent.trim() === ${JSON.stringify(bInfo.run_id)} &&
        sh.querySelector('[data-testid="token-pos-3"]')?.textContent.includes('201') &&
        sh.querySelector('[data-testid="chat-binding-chat-id"]')?.textContent.trim() === ${JSON.stringify(bInfo.chat_id)} &&
        sh.querySelector('[data-testid="chat-binding-request-id"]')?.textContent.trim() === ${JSON.stringify(bInfo.request_id)} &&
        sh.querySelector('[data-testid="cancel-button"]')?.disabled === false;
    })()`,
    12000,
    'direct B selection shows B evidence and enables Cancel',
  );
  const directBefore = await readGateState();
  check(directBefore.gate === null, 'direct selection clears stale saved-reply gate');
  check(directBefore.snapshotRunId === bInfo.run_id, 'direct selection shows B run');
  check(directBefore.token3.includes('201'), 'direct selection shows B token evidence');
  check(directBefore.chatBindingId === bInfo.chat_id, 'direct selection shows B binding');
  check(directBefore.cancelDisabled === false, 'direct selection enables Cancel for B');
  check(
    await evalJs(`(() => {
      const sh = ${SHADOW};
      const b = sh.querySelector('[data-testid="cancel-button"]');
      if (!b || b.disabled) return false;
      b.click();
      return true;
    })()`),
    'Cancel clicked on directly selected B',
  );
  await waitFor(
    `(() => {
      const sh = ${SHADOW};
      return sh.querySelector('[data-testid="status-state"]')?.textContent.trim() === 'cancelled' &&
        sh.querySelector('[data-testid="status-terminal"]')?.textContent.trim() === 'true' &&
        sh.querySelector('[data-testid="result-state"]')?.textContent.trim() === 'cancelled';
    })()`,
    12000,
    'directly selected B reaches cancelled terminal',
  );
  const directAfter = await readGateState();
  check(directAfter.resultState === 'cancelled', 'direct B cancel result is cancelled');
  check(directAfter.resultOutputIds.includes('201') && !directAfter.resultOutputIds.includes('202'), 'direct B cancel keeps only token 201');
  writeJson(path.join(syncDir, 'replacement.json'), {
    restored,
    restored_meta: restoredMeta,
    missing,
    stale,
    stale_recheck: staleRecheck,
    b_started: bInfo,
    direct_before: directBefore,
    direct_after: directAfter,
  });
  await assertNoRuntimeErrors('replacement');
} else {
  throw new Error(`unknown mode: ${mode}`);
}

console.log(`FOX_BROWSER_MODE_PASS:${mode}`);
cdp.close();
