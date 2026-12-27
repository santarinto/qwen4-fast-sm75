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

const cdpport = Number(arg('cdp-port', '9361'));
const origin = new URL(requiredArg('url')).origin;
const syncDir = requiredArg('sync-dir');
const sandboxDir = requiredArg('sandbox-dir');
const barrierFile = requiredArg('barrier-file');
const desktopShot = arg('screenshot-desktop');
const desktopRangeShot = arg('screenshot-desktop-range');
const mobileShot = arg('screenshot-mobile');
const mobileRangeShot = arg('screenshot-mobile-range');
const chatToken = requiredArg('chat-token');
const SHADOW = `document.querySelector('#inspectorHost')?.shadowRoot`;
const sandbox = (name) => path.join(sandboxDir, name);

const cdp = await connectCdp(cdpport);
const { send, evalJs, waitFor, pressKey, screenshot: capture, events } = cdp;

async function setValue(selector, value) {
  return evalJs(`(() => {
    const el = document.querySelector(${JSON.stringify(selector)});
    if (!el) return false;
    const proto = el.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
    const setter = Object.getOwnPropertyDescriptor(proto, 'value').set;
    setter.call(el, ${JSON.stringify(value)});
    el.dispatchEvent(new Event('input', { bubbles: true }));
    el.dispatchEvent(new Event('change', { bubbles: true }));
    return el.value === ${JSON.stringify(value)};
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

async function shadowEval(body) {
  return evalJs(`(() => { const sh = ${SHADOW}; if (!sh) return null; return (${body}); })()`);
}

async function shadowClick(testId) {
  return evalJs(`(() => {
    const sh = ${SHADOW};
    const el = sh && sh.querySelector('[data-testid="${testId}"]');
    if (!el || el.disabled) return false;
    el.click();
    return true;
  })()`);
}

async function shadowText(testId) {
  return evalJs(`(() => {
    const sh = ${SHADOW};
    const el = sh && sh.querySelector('[data-testid="${testId}"]');
    return el ? (el.innerText || el.textContent || '') : '';
  })()`);
}

async function shadowSelect(testId, value) {
  return evalJs(`(() => {
    const sh = ${SHADOW};
    const el = sh && sh.querySelector('[data-testid="${testId}"]');
    if (!el) return false;
    const setter = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value').set;
    setter.call(el, ${JSON.stringify(value)});
    el.dispatchEvent(new Event('change', { bubbles: true }));
    return el.value === ${JSON.stringify(value)};
  })()`);
}

async function shadowSetInput(testId, value) {
  return evalJs(`(() => {
    const sh = ${SHADOW};
    const el = sh && sh.querySelector('[data-testid="${testId}"]');
    if (!el) return false;
    const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
    setter.call(el, ${JSON.stringify(value)});
    el.dispatchEvent(new Event('input', { bubbles: true }));
    el.dispatchEvent(new Event('change', { bubbles: true }));
    return el.value === ${JSON.stringify(value)};
  })()`);
}

async function setShadowFile(testId, filePath) {
  const result = await send('Runtime.evaluate', {
    expression: `(() => {
      const sh = ${SHADOW};
      const el = sh && sh.querySelector('[data-testid="${testId}"]');
      return el || null;
    })()`,
  });
  const objectId = result?.result?.objectId;
  if (!objectId) throw new Error(`missing shadow file input ${testId}`);
  await send('DOM.setFileInputFiles', { files: [filePath], objectId });
  await evalJs(`(() => {
    const sh = ${SHADOW};
    const el = sh && sh.querySelector('[data-testid="${testId}"]');
    if (el) {
      el.dispatchEvent(new Event('input', { bubbles: true }));
      el.dispatchEvent(new Event('change', { bubbles: true }));
    }
    return true;
  })()`);
}

async function readNet() {
  return evalJs(`JSON.parse(JSON.stringify(window.__q4smHarnessNet || { requests: [] }))`);
}

function requestCounts(net) {
  const requests = net.requests || [];
  return {
    arm: requests.filter((r) => r.path === '/diag/v1/chat/arms').length,
    chat: requests.filter((r) => r.path === '/v1/chat/completions').length,
    cancel: requests.filter((r) => r.path.endsWith('/cancel')).length,
    artifactImport: requests.filter((r) => r.method === 'POST' && r.path === '/diag/v1/artifacts').length,
    artifactRead: requests.filter((r) => r.method === 'GET' && r.path.startsWith('/diag/v1/artifacts/')).length,
    artifactList: requests.filter((r) => r.method === 'GET' && r.path === '/diag/v1/artifacts').length,
  };
}

await send('Page.enable');
await send('Runtime.enable');
await send('DOM.enable');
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
  15000,
  'shell boots',
);
check(await evalJs(`window.innerWidth === 1280`), 'desktop viewport active');
check(await setValue('#input', 'Q158 draft preserved'), 'draft entered before live run');

// Create one held bound live run so imports can preserve live selection/cancel binding.
check(await evalJs(`(() => {
  const t = document.querySelector('#profileToggle');
  t.checked = true;
  t.dispatchEvent(new Event('change', { bubbles: true }));
  return t.checked;
})()`), 'profile toggle armed for held live run');
check(await setValue('#input', 'Q158 held prompt'), 'held prompt entered');
check(await click('#sendBtn'), 'held profiled send clicked');
await waitFor(
  `(() => {
    const a = [...document.querySelectorAll('.msg.assistant')].at(-1);
    const b = a?.querySelector('.profile-binding');
    return window.__qwen4.state.stream !== null && b && b.dataset.runId &&
      a.querySelector('.assistant-body')?.textContent.includes('Hello');
  })()`,
  12000,
  'held live reply after token 201',
);
const live = await evalJs(`(() => {
  const a = [...document.querySelectorAll('.msg.assistant')].at(-1);
  const b = a.querySelector('.profile-binding');
  return {
    run_id: b.dataset.runId,
    chat_id: b.dataset.chatId,
    request_id: b.dataset.requestId,
    profile_checked: document.querySelector('#profileToggle').checked,
  };
})()`);
check(await setValue('#input', 'Q158 draft preserved'), 'draft restored while live run held');
check(await evalJs(`(() => {
  const b = [...document.querySelectorAll('.msg.assistant')].at(-1)?.querySelector('[data-testid="inspect-reply"]');
  if (!b) return false;
  b.click();
  return true;
})()`), 'Inspect opened on live bound reply');
await waitFor(
  `Boolean(${SHADOW}) && ${SHADOW}.querySelector('[data-testid="inspector-root"]')?.dataset.inspectorOpen === 'true'`,
  12000,
  'Inspector open',
);
await waitFor(
  `(() => {
    const sh = ${SHADOW};
    const q = (id) => sh.querySelector('[data-testid="' + id + '"]');
    return q('snapshot-run-id')?.textContent.trim() === ${JSON.stringify(live.run_id)} &&
      q('chat-binding-chat-id')?.textContent.trim() === ${JSON.stringify(live.chat_id)} &&
      q('chat-inspect-target-match')?.textContent.includes('request=true') &&
      q('token-pos-3')?.textContent.includes('201') &&
      q('cancel-button')?.disabled === false;
  })()`,
  12000,
  'live selection and cancel binding verified',
);
check(
  await shadowEval(`(() => {
    const sh = ${SHADOW};
    const q = (id) => sh.querySelector('[data-testid="' + id + '"]');
    return q('snapshot-run-id')?.textContent.trim() === ${JSON.stringify(live.run_id)} &&
      q('chat-binding-chat-id')?.textContent.trim() === ${JSON.stringify(live.chat_id)} &&
      q('cancel-button')?.disabled === false;
  })()`),
  'live selection and cancel binding verified',
);
check(await shadowEval(`Boolean(sh.querySelector('[data-testid="artifact-import-panel"]'))`), 'Import recording panel present');
check((await shadowText('artifact-import-panel')).includes('Import recording'), 'Import recording label visible');
check((await shadowText('artifact-import-panel')).includes('/diag/v1/artifacts'), 'private upload destination visible');
const netStart = await readNet();
check(requestCounts(netStart).artifactImport === 0, 'no artifact upload before explicit Import');

async function importThroughUi({ format, file, sidecar = null, expectHash, expectBytes, expectFormat }) {
  check(await shadowSelect('artifact-format-select', format), `format ${format} selected`);
  await setShadowFile('artifact-file-input', file);
  const previewPredicate = `(() => {
    const sh = ${SHADOW};
    const el = sh && sh.querySelector('[data-testid="artifact-local-preview"]');
    const text = el ? (el.innerText || el.textContent || '') : '';
    return text.includes(${JSON.stringify(String(expectBytes))} + ' bytes') &&
      text.includes(${JSON.stringify(expectHash)}) &&
      text.includes('Private upload destination') &&
      text.includes('/diag/v1/artifacts');
  })()`;
  await waitFor(previewPredicate, 10000, `local preview for ${format}`);
  if (sidecar) {
    await setShadowFile('artifact-sidecar-input', sidecar);
    await waitFor(
      `(() => {
        const sh = ${SHADOW};
        const el = sh && sh.querySelector('[data-testid="artifact-local-preview"]');
        const text = el ? (el.innerText || el.textContent || '') : '';
        return text.includes(${JSON.stringify(path.basename(sidecar))}) && text.includes('SHA-256');
      })()`,
      10000,
      'sidecar local preview',
    );
  }
  const before = requestCounts(await readNet());
  check(await shadowClick('artifact-import-button'), `Import clicked for ${format}`);
  await waitFor(
    `(() => {
      const sh = ${SHADOW};
      const q = (id) => sh && sh.querySelector('[data-testid="' + id + '"]');
      const status = q('artifact-imported-status')?.textContent || '';
      const notice = q('artifact-import-notice')?.textContent || '';
      return status.includes('Imported') && status.includes(${JSON.stringify(expectFormat)}) &&
        notice.includes(${JSON.stringify(expectHash)}) && !q('artifact-import-error');
    })()`,
    15000,
    `imported ${format}`,
  );
  const after = requestCounts(await readNet());
  check(after.artifactImport === before.artifactImport + 1, `exactly one upload for ${format}`);
  return shadowEval(`(() => {
    const sh = ${SHADOW};
    const q = (id) => sh.querySelector('[data-testid="' + id + '"]');
    return {
      artifact_id: (q('artifact-id')?.textContent || '').split(' · ')[0].trim(),
      format: q('artifact-format')?.textContent.trim() || '',
      original_sha256: q('artifact-original-sha256')?.textContent.trim() || '',
      manifest_sha256: q('artifact-manifest-sha256')?.textContent.trim() || '',
      total_bytes: q('artifact-total-bytes')?.textContent.trim() || '',
      source: q('artifact-source')?.textContent.trim() || '',
      coverage: q('artifact-coverage')?.textContent.trim() || '',
      missing: q('artifact-missing')?.textContent || '',
    };
  })()`);
}

async function readRangeInUi({ part, offset, length }) {
  check(await shadowSelect('artifact-range-part-select', part), `range part ${part} selected`);
  check(await shadowSetInput('artifact-range-offset', String(offset)), 'range offset set');
  check(await shadowSetInput('artifact-range-length', String(length)), 'range length set');
  check(await shadowClick('artifact-range-read-button'), 'range read requested');
  await waitFor(
    `(() => {
      const sh = ${SHADOW};
      const q = (id) => sh && sh.querySelector('[data-testid="' + id + '"]');
      return q('artifact-range-offset-result')?.textContent.trim() === ${JSON.stringify(String(offset))} &&
        q('artifact-range-length-result')?.textContent.trim() === ${JSON.stringify(String(length))} &&
        !q('artifact-range-error');
    })()`,
    12000,
    `range ${offset}+${length} shown`,
  );
  return shadowEval(`(() => {
    const sh = ${SHADOW};
    const q = (id) => sh.querySelector('[data-testid="' + id + '"]');
    return {
      part: q('artifact-range-part')?.textContent.trim() || '',
      offset: q('artifact-range-offset-result')?.textContent.trim() || '',
      length: q('artifact-range-length-result')?.textContent.trim() || '',
      total_bytes: q('artifact-range-total')?.textContent.trim() || '',
      original_sha256: q('artifact-range-original-sha256')?.textContent.trim() || '',
      part_sha256: q('artifact-range-part-sha256')?.textContent.trim() || '',
      range_sha256: q('artifact-range-sha256')?.textContent.trim() || '',
      hex: q('artifact-range-hex')?.textContent.trim() || '',
    };
  })()`);
}

// Tiny synthetic Q4LG first for clean desktop/mobile screenshots (no private raw research content).
const tinyFile = sandbox('tiny.q4lg');
const tinySize = fs.statSync(tinyFile).size;
const tinyHash = '670d7f7370805cf52b47f745c277833c42f51850db6c9831e0249114fa6e462c';
const tinyRecord = await importThroughUi({
  format: 'q4lg.v1',
  file: tinyFile,
  expectHash: tinyHash,
  expectBytes: tinySize,
  expectFormat: 'q4lg.v1',
});
check(tinyRecord.total_bytes === '28', 'q4lg UI shows 28 bytes');
check((await shadowText('artifact-q4lg-values')).includes('8000'), 'q4lg UI shows -0.0 raw bits');
check((await shadowText('artifact-q4lg-values')).includes('true'), 'q4lg UI shows signed zero marker');
const tinyRange = await readRangeInUi({ part: 'q4lg', offset: 0, length: 28 });
check(tinyRange.range_sha256 === tinyHash, 'q4lg UI range digest matches 28-byte source');
writeJson(path.join(syncDir, 'ui_tiny.json'), { record: tinyRecord, range: tinyRange });
await shadowEval(`(() => {
  const el = sh.querySelector('[data-testid="artifact-imported-status"]');
  if (el) el.scrollIntoView({ block: 'center' });
  return true;
})()`);
await sleep(100);
if (desktopShot) {
  const bytes = await capture(desktopShot);
  check(bytes > 1000, 'desktop import screenshot captured');
}
await shadowEval(`(() => {
  const el = sh.querySelector('[data-testid="artifact-range-result"]');
  if (el) el.scrollIntoView({ block: 'center' });
  return true;
})()`);
await sleep(100);
if (desktopRangeShot) {
  const bytes = await capture(desktopRangeShot);
  check(bytes > 1000, 'desktop import range screenshot captured');
}

// 390px sheet with the imported q4lg visible, draft and live cancellation binding intact.
await send('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 1, mobile: true });
await waitFor(
  `(() => {
    const sh = ${SHADOW};
    return window.innerWidth === 390 && sh?.querySelector('[data-testid="inspector-root"]')?.dataset.layout === 'sheet' &&
      sh.querySelector('[data-testid="inspector-root"]')?.getAttribute('role') === 'dialog';
  })()`,
  6000,
  '390px Inspector sheet',
);
check(await evalJs(`document.querySelector('#input').value === 'Q158 draft preserved'`), '390px preserves draft during import');
check(
  await shadowEval(`sh.querySelector('[data-testid="snapshot-run-id"]')?.textContent.trim() === ${JSON.stringify(live.run_id)} && sh.querySelector('[data-testid="cancel-button"]')?.disabled === false`),
  '390px preserves live selection and cancel binding',
);
// Select local data, show byte count/private destination and explicitly submit once in the 390px sheet.
const mobileRecord = await importThroughUi({
  format: 'q4lg.v1',
  file: tinyFile,
  expectHash: tinyHash,
  expectBytes: tinySize,
  expectFormat: 'q4lg.v1',
});
check(mobileRecord.total_bytes === '28', '390px q4lg UI shows 28 bytes');
check((await shadowText('artifact-q4lg-values')).includes('8000'), '390px q4lg UI shows -0.0 raw bits');
const mobileRange = await readRangeInUi({ part: 'q4lg', offset: 0, length: 28 });
check(mobileRange.range_sha256 === tinyHash, '390px q4lg UI range digest matches 28-byte source');
check(await evalJs(`document.querySelector('#input').value === 'Q158 draft preserved'`), '390px preserves draft after import and range');
check(
  await shadowEval(`sh.querySelector('[data-testid="snapshot-run-id"]')?.textContent.trim() === ${JSON.stringify(live.run_id)} && sh.querySelector('[data-testid="cancel-button"]')?.disabled === false`),
  '390px preserves live selection and cancel binding after import and range',
);
writeJson(path.join(syncDir, 'ui_mobile.json'), { record: mobileRecord, range: mobileRange });
await shadowEval(`(() => {
  const el = sh.querySelector('[data-testid="artifact-imported-status"]');
  if (el) el.scrollIntoView({ block: 'center' });
  return true;
})()`);
await sleep(100);
if (mobileShot) {
  const bytes = await capture(mobileShot);
  check(bytes > 1000, '390px import screenshot captured');
}
await shadowEval(`(() => {
  const el = sh.querySelector('[data-testid="artifact-range-result"]');
  if (el) el.scrollIntoView({ block: 'center' });
  return true;
})()`);
await sleep(100);
if (mobileRangeShot) {
  const bytes = await capture(mobileRangeShot);
  check(bytes > 1000, '390px import range screenshot captured');
}

// Close/reopen Inspector while the live run remains held; imports must not arm/start/cancel.
const beforeReopenCounts = requestCounts(await readNet());
await pressKey('Escape');
await waitFor(`document.querySelector('#inspectorHost')?.hidden === true`, 5000, 'Inspector sheet closes');
check(await click('#inspectorBtn'), 'Inspector reopens from header');
await waitFor(
  `Boolean(${SHADOW}) && ${SHADOW}.querySelector('[data-testid="inspector-root"]')?.dataset.inspectorOpen === 'true'`,
  12000,
  'Inspector reopened',
);
await waitFor(
  `(() => {
    const sh = ${SHADOW};
    const q = (id) => sh && sh.querySelector('[data-testid="' + id + '"]');
    return q('snapshot-run-id')?.textContent.trim() === ${JSON.stringify(live.run_id)} &&
      q('cancel-button')?.disabled === false;
  })()`,
  12000,
  'reopened Inspector keeps live selection binding',
);
const afterReopenCounts = requestCounts(await readNet());
check(afterReopenCounts.arm === beforeReopenCounts.arm, 'reopening import does not request a chat arm');
check(afterReopenCounts.chat === beforeReopenCounts.chat, 'reopening import does not start or replay a chat run');
check(afterReopenCounts.cancel === 0, 'reopening import does not cancel a run');
check(await evalJs(`document.querySelector('#input').value === 'Q158 draft preserved'`), 'reopening import preserves draft');
await send('Emulation.setDeviceMetricsOverride', { width: 1280, height: 900, deviceScaleFactor: 1, mobile: false });
await sleep(150);

// Measured 9-diag recording plus explicit prompt sidecar at desktop.
const recordsFile = sandbox('records.json');
const sidecarFile = sandbox('fixtures.json');
const recordsHash = '9f64a4d2d0fa241fe27606d872c2fa90e41011319c904ae45191c2914071db50';
const recordsRecord = await importThroughUi({
  format: 'q92.records.v1',
  file: recordsFile,
  sidecar: sidecarFile,
  expectHash: recordsHash,
  expectBytes: fs.statSync(recordsFile).size,
  expectFormat: 'q92.records.v1',
});
check(recordsRecord.original_sha256 === recordsHash, 'records UI shows original digest');
check(recordsRecord.source.includes('measured') && recordsRecord.source.includes('records.json'), 'records UI shows source metadata');
check(recordsRecord.coverage.includes('rows 8') && recordsRecord.missing.includes('device_timestamps') && recordsRecord.missing.includes('speed_verdict'), 'records UI shows coverage and explicit missing evidence');
const row4Text = await shadowText('artifact-record-row-4');
const row5Text = await shadowText('artifact-record-row-5');
check(
  row4Text.includes('A') && row4Text.includes('measure') && row4Text.includes('1264417936') &&
    row4Text.includes('290732058') && row4Text.includes('1555149994') &&
    row4Text.includes('24, 220, 825') && row4Text.includes('200000, 24309'),
  'row 4 renders measured inputs, outputs and raw ns values',
);
check(row5Text.includes('B') && row5Text.includes('1068583205') && row5Text.includes('26, 10255, 2721'), 'row 5 renders B history and values');
check(await shadowClick('artifact-record-open-4'), 'row 4 opened');
await waitFor(
  `(() => {
    const sh = ${SHADOW};
    const el = sh?.querySelector('[data-testid="artifact-record-detail"]');
    return Boolean(el) && el.textContent.includes('host_ns') && el.textContent.includes('device_overlay_ns') &&
      el.textContent.includes('391048197') && el.textContent.includes('339706112') &&
      el.textContent.includes('other_host_ns');
  })()`,
  6000,
  'row 4 shows separate host_ns and device_overlay_ns bins',
);
check(
  (await shadowText('artifact-record-detail')).includes('host_ns') &&
    (await shadowText('artifact-record-detail')).includes('device_overlay_ns') &&
    (await shadowText('artifact-record-detail')).includes('391048197') &&
    (await shadowText('artifact-record-detail')).includes('339706112'),
  'row 4 shows separate host_ns and device_overlay_ns bins',
);
const recordsRange = await readRangeInUi({ part: 'records', offset: 0, length: 16 });
check(recordsRange.total_bytes === fs.statSync(recordsFile).size.toString(), 'records UI range total matches 8819 bytes');
check(recordsRange.original_sha256 === recordsHash, 'records UI range carries original digest');
const row4Detail = await shadowText('artifact-record-detail');
writeJson(path.join(syncDir, 'ui_records.json'), {
  record: recordsRecord,
  range: recordsRange,
  row4: row4Text,
  row5: row5Text,
  row4_detail: row4Detail,
  live,
  draft: await evalJs(`document.querySelector('#input').value`),
  cancel_disabled: await shadowEval(`Boolean(sh.querySelector('[data-testid="cancel-button"]')?.disabled)`),
});
check(await evalJs(`document.querySelector('#input').value === 'Q158 draft preserved'`), 'desktop import preserves draft');
check(
  await shadowEval(`sh.querySelector('[data-testid="snapshot-run-id"]')?.textContent.trim() === ${JSON.stringify(live.run_id)} && sh.querySelector('[data-testid="cancel-button"]')?.disabled === false`),
  'desktop import preserves live selection and cancel binding',
);

// Reverse direction: orchestrator imports raw FP32, replay and public log via SDK MCP.
const reverse = await waitJson(path.join(syncDir, 'mcp_reverse_imports.json'), 30000);
check(Boolean(reverse.raw_id && reverse.replay_id && reverse.log_id), 'MCP reverse artifact IDs received');
await waitFor(
  `(() => {
    const sh = ${SHADOW};
    return Boolean(sh?.querySelector('[data-testid="artifact-open-${reverse.raw_id}"]')) &&
      Boolean(sh?.querySelector('[data-testid="artifact-open-${reverse.replay_id}"]')) &&
      Boolean(sh?.querySelector('[data-testid="artifact-open-${reverse.log_id}"]'));
  })()`,
  10000,
  'MCP-imported artifacts appear in Inspector list',
);
check(await shadowClick(`artifact-open-${reverse.raw_id}`), 'raw FP32 artifact opened');
await waitFor(
  `(() => {
    const sh = ${SHADOW};
    const q = (id) => sh && sh.querySelector('[data-testid="' + id + '"]');
    return q('artifact-format')?.textContent.trim() === 'q92.fp32_rows.v1' &&
      q('artifact-raw-row-8')?.textContent.includes('212992') &&
      q('artifact-raw-row-8')?.textContent.includes('26624') &&
      q('artifact-raw-row-8')?.textContent.includes('8d1074d1cebaf5456bd2a7d07e1d7fdc696d8274918be9912c9a1b7f5d2af457') &&
      q('artifact-parsed-preview')?.textContent.includes('position 8');
  })()`,
  12000,
  'raw FP32 mapping and row 8 shown',
);
const rawRow8 = await readRangeInUi({ part: 'raw_fp32', offset: 212992, length: 26624 });
check(rawRow8.range_sha256 === '8d1074d1cebaf5456bd2a7d07e1d7fdc696d8274918be9912c9a1b7f5d2af457', 'raw row 8 full-row range digest matches');
check(rawRow8.total_bytes === '292864' && rawRow8.original_sha256 === 'a1386f080d5f8ef6efb9bea95b55092a87f51ba12ed7c2023b5eec5ca5cc222e', 'raw range total/original digest match');
const rawFirst = await readRangeInUi({ part: 'raw_fp32', offset: 212992, length: 16 });
check(rawFirst.hex.includes('b5 98 4a bf a8 f5 b0 3e 3a d7 86 bf ee e9 59 bf'), 'raw row 8 first 16 bytes shown');
const rawLast = await readRangeInUi({ part: 'raw_fp32', offset: 212992 + 26624 - 16, length: 16 });
check(rawLast.hex.includes('e3 ae 7b 3f b1 17 80 be fe a3 a1 be 07 c8 52 bc'), 'raw row 8 last 16 bytes shown');

check(await shadowClick(`artifact-open-${reverse.replay_id}`), 'replay artifact opened');
await waitFor(
  `(() => {
    const sh = ${SHADOW};
    const q = (id) => sh && sh.querySelector('[data-testid="' + id + '"]');
    return q('artifact-format')?.textContent.trim() === 'replay.v1' &&
      q('artifact-replay-events')?.textContent.includes('5') &&
      q('artifact-replay-events')?.textContent.includes('201') &&
      q('artifact-replay-events')?.textContent.includes('202') &&
      sh.textContent.includes('Synthetic origin: true') &&
      sh.textContent.includes('evidence source simulated');
  })()`,
  12000,
  'replay events/result/synthetic origin shown',
);
check(
  await shadowEval(`(() => {
    const sh = ${SHADOW};
    const q = (id) => sh.querySelector('[data-testid="' + id + '"]');
    return q('artifact-format')?.textContent.trim() === 'replay.v1' &&
      q('artifact-replay-events')?.textContent.includes('201') &&
      q('artifact-replay-events')?.textContent.includes('202') &&
      sh.textContent.includes('Synthetic origin: true') &&
      sh.textContent.includes('evidence source simulated');
  })()`),
  'replay events/result/synthetic origin shown',
);
const replayRows = await shadowEval(`[...sh.querySelectorAll('[data-testid="artifact-replay-events"] tbody tr')].map((r) => r.innerText)`);

check(await shadowClick(`artifact-open-${reverse.log_id}`), 'public log artifact opened');
await waitFor(
  `(() => {
    const sh = ${SHADOW};
    const q = (id) => sh && sh.querySelector('[data-testid="' + id + '"]');
    return q('artifact-format')?.textContent.trim() === 'public_log.v1' &&
      q('artifact-parent-log-sha256')?.textContent.trim() === ${JSON.stringify(reverse.log_parent_sha256)} &&
      q('artifact-excerpt-sha256')?.textContent.trim() === ${JSON.stringify(reverse.log_excerpt_sha256)} &&
      sh.querySelectorAll('[data-testid="artifact-public-log-rows"] tbody tr').length === 4;
  })()`,
  12000,
  'public log opened',
);
const logMeta = await shadowEval(`(() => {
  const sh = ${SHADOW};
  const q = (id) => sh.querySelector('[data-testid="' + id + '"]');
  return {
    format: q('artifact-format')?.textContent.trim() || '',
    parent: q('artifact-parent-log-sha256')?.textContent.trim() || '',
    excerpt: q('artifact-excerpt-sha256')?.textContent.trim() || '',
    rows: [...sh.querySelectorAll('[data-testid="artifact-public-log-rows"] tbody tr')].map((r) => r.innerText),
    coverage: q('artifact-coverage')?.textContent.trim() || '',
    missing: q('artifact-missing')?.textContent || '',
  };
})()`);
check(logMeta.format === 'public_log.v1', 'public log format shown');
check(
  logMeta.parent === reverse.log_parent_sha256 &&
    logMeta.excerpt === reverse.log_excerpt_sha256 &&
    logMeta.rows.length === 4 &&
    logMeta.rows[0].includes('30') &&
    logMeta.rows[0].includes('stop') &&
    logMeta.missing.includes('token_timeline') &&
    logMeta.missing.includes('layer_timeline'),
  'public log rows and distinct parent/excerpt digests shown',
);
writeJson(path.join(syncDir, 'ui_reverse.json'), {
  raw_id: reverse.raw_id,
  raw_row8: rawRow8,
  raw_first: rawFirst,
  raw_last: rawLast,
  replay_rows: replayRows,
  replay_format: await shadowText('artifact-format'),
  log: logMeta,
});

// Release the held run and finish cleanly; no cancel was clicked.
fs.writeFileSync(barrierFile, 'release\n', 'utf8');
await waitFor(`window.__qwen4.state.stream === null`, 12000, 'held profiled reply completes');
await waitFor(
  `(() => { const a = [...document.querySelectorAll('.msg.assistant')].at(-1); return a?.querySelector('.profile-binding')?.dataset.delivery === 'complete'; })()`,
  12000,
  'held profiled reply delivery complete',
);
const net = await readNet();
const counts = requestCounts(net);
check(counts.arm === 1, `exactly one chat arm request (${counts.arm})`);
check(counts.chat === 1, `exactly one chat completion request (${counts.chat})`);
check(counts.cancel === 0, `no cancel requests during import/reopen (${counts.cancel})`);
check(counts.artifactImport === 3, `three UI artifact imports (${counts.artifactImport})`);
const exceptions = events.filter((e) => e.method === 'Runtime.exceptionThrown');
const consoleErrors = events.filter((e) => e.method === 'Runtime.consoleAPICalled' && e.params.type === 'error');
check(exceptions.length === 0, `no uncaught browser exceptions (${exceptions.length})`);
check(consoleErrors.length === 0, `no browser console errors (${consoleErrors.length})`);
const rawNet = JSON.stringify(net);
check(!rawNet.includes(chatToken), 'network trace never contains raw chat token');
check(!rawNet.includes('arm_handle'), 'network trace never contains raw arm handle');
writeJson(path.join(syncDir, 'ui_final.json'), {
  live,
  draft: await evalJs(`document.querySelector('#input').value`),
  counts,
  network: redactedNetworkSummary(net.requests),
  exceptions: exceptions.length,
  console_errors: consoleErrors.length,
  screenshots: { desktop: Boolean(desktopShot), mobile: Boolean(mobileShot) },
});
console.log('ALL_Q158_IMPORT_BROWSER_CHECKS_PASS');
cdp.close();
