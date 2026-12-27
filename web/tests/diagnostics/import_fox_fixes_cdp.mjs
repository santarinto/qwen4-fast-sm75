import fs from 'node:fs';
import path from 'node:path';
import {
  arg,
  requiredArg,
  connectCdp,
  sleep,
  tracerScript,
  writeJson,
} from './inspector_common.mjs';

const cdpport = Number(arg('cdp-port', '9361'));
const origin = new URL(requiredArg('url')).origin;
const syncDir = requiredArg('sync-dir');
const sandboxDir = requiredArg('sandbox-dir');
const chatToken = requiredArg('chat-token');
const desktopShot = arg('screenshot-desktop');
const mobileShot = arg('screenshot-mobile');
const SHADOW = `document.querySelector('#inspectorHost')?.shadowRoot`;
const sandbox = (name) => path.join(sandboxDir, name);
const failures = [];

function check(cond, msg) {
  if (cond) {
    console.log('PASS', msg);
  } else {
    console.log('FAIL', msg);
    failures.push(msg);
  }
}

const cdp = await connectCdp(cdpport);
const { send, evalJs, waitFor, screenshot: capture, events } = cdp;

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

async function importPostCount() {
  return evalJs(`(window.__q4smHarnessNet?.requests || []).filter((r) => r.method === 'POST' && r.path === '/diag/v1/artifacts').length`);
}

async function waitLocalPreview(name) {
  await waitFor(
    `(() => {
      const sh = ${SHADOW};
      const el = sh && sh.querySelector('[data-testid="artifact-local-preview"]');
      const text = el ? (el.innerText || el.textContent || '') : '';
      return text.includes(${JSON.stringify(name)}) && text.includes('SHA-256 ') && !text.includes('hashing');
    })()`,
    8000,
    `local preview ${name}`,
  );
}

async function waitImported(format, beforeCount) {
  await waitFor(
    `(() => {
      const sh = ${SHADOW};
      const q = (id) => sh && sh.querySelector('[data-testid="' + id + '"]');
      const notice = q('artifact-import-notice')?.textContent || '';
      const error = q('artifact-import-error')?.textContent || '';
      const count = (window.__q4smHarnessNet?.requests || []).filter((r) => r.method === 'POST' && r.path === '/diag/v1/artifacts').length;
      const btn = q('artifact-import-button');
      return count > ${beforeCount} && !error && btn && !btn.disabled &&
        notice.includes('Imported') && notice.includes(${JSON.stringify(format)});
    })()`,
    8000,
    `imported ${format}`,
  );
  await sleep(150);
}

async function fillFp32Fields({ shape = '1x2', semantic = 'attn_norm', mode = 'cpu_serial', positions = '8', layer = '' } = {}) {
  for (const [key, value] of Object.entries({ shape, semantic, mode, positions, layer })) {
    check(
      await shadowSetInput(`artifact-raw-${key}-input`, value),
      `raw field ${key} set to ${JSON.stringify(value)}`,
    );
  }
}

async function listArtifactRows() {
  return shadowEval(`[...sh.querySelectorAll('[data-testid^="artifact-row-"]')].map((r) => ({
    id: r.dataset.testid.slice('artifact-row-'.length),
    format: r.children[1]?.textContent?.trim() || '',
  }))`);
}

await send('Page.enable');
await send('Runtime.enable');
await send('DOM.enable');
await send('Network.enable');
await send('Log.enable');
await send('Emulation.setDeviceMetricsOverride', { width: 1280, height: 900, deviceScaleFactor: 1, mobile: false });
await send('Page.addScriptToEvaluateOnNewDocument', { source: tracerScript(chatToken) });
await send('Page.navigate', { url: `${origin}/#token=${encodeURIComponent(chatToken)}` });
await waitFor(
  `document.querySelector('#statusRow')?.classList.contains('online') && window.__qwen4 && location.hash === ''`,
  15000,
  'shell boots',
);
check(await evalJs(`window.innerWidth === 1280`), 'desktop viewport active');
check(await setValue('#input', 'Q158 fixes draft preserved'), 'draft entered before imports');
check(await click('#inspectorBtn'), 'open inspector for desktop');
await waitFor(`Boolean(${SHADOW}?.querySelector('[data-testid="artifact-format-select"]:enabled'))`, 8000, 'import ready');
await shadowSelect('artifact-format-select', 'q92.fp32_rows.v1');
await setShadowFile('artifact-file-input', sandbox('synthetic.bin'));
await fillFp32Fields({ layer: '' });
await waitLocalPreview('synthetic.bin');

// 1. Blank and whitespace layer must not issue a POST.
let before = await importPostCount();
check(await shadowClick('artifact-import-button'), 'desktop blank-layer Import clicked');
await sleep(650);
let errorText = await shadowText('artifact-import-error');
check((await importPostCount()) === before, 'desktop blank layer sends zero POST');
check(errorText.toLowerCase().includes('layer'), 'desktop blank layer shows explicit layer error');

await shadowSetInput('artifact-raw-layer-input', '   ');
before = await importPostCount();
check(await shadowClick('artifact-import-button'), 'desktop whitespace-layer Import clicked');
await sleep(650);
errorText = await shadowText('artifact-import-error');
check((await importPostCount()) === before, 'desktop whitespace layer sends zero POST');
check(errorText.toLowerCase().includes('layer'), 'desktop whitespace layer shows explicit layer error');

// Explicit 0 and 7 are both valid and persist exact mappings.
await shadowSetInput('artifact-raw-layer-input', '0');
before = await importPostCount();
check(await shadowClick('artifact-import-button'), 'desktop explicit layer 0 Import clicked');
try {
  await waitImported('q92.fp32_rows.v1', before);
  check((await importPostCount()) === before + 1, 'desktop explicit layer 0 sends one POST');
  let preview = await shadowText('artifact-parsed-preview');
  check(preview.includes('layer=0'), 'desktop explicit layer 0 persisted as 0');
} catch (err) {
  check(false, `desktop explicit layer 0 imported (${err.message})`);
}

await shadowSetInput('artifact-raw-layer-input', '7');
before = await importPostCount();
check(await shadowClick('artifact-import-button'), 'desktop explicit layer 7 Import clicked');
try {
  await waitImported('q92.fp32_rows.v1', before);
  check((await importPostCount()) === before + 1, 'desktop explicit layer 7 sends one POST');
  let preview = await shadowText('artifact-parsed-preview');
  check(preview.includes('layer=7'), 'desktop explicit layer 7 persisted as 7');
} catch (err) {
  check(false, `desktop explicit layer 7 imported (${err.message})`);
}

// Import tiny q4lg for the delayed range selection regression.
await shadowSelect('artifact-format-select', 'q4lg.v1');
await setShadowFile('artifact-file-input', sandbox('tiny.q4lg'));
await waitLocalPreview('tiny.q4lg');
before = await importPostCount();
check(await shadowClick('artifact-import-button'), 'desktop q4lg Import clicked');
try {
  await waitImported('q4lg.v1', before);
  check((await importPostCount()) === before + 1, 'desktop q4lg sends one POST');
  check((await shadowText('artifact-parsed-preview')).includes('rows=2 vocab=3 width=16'), 'desktop q4lg metadata shown');
} catch (err) {
  check(false, `desktop q4lg imported (${err.message})`);
}

// 2. 390px sheet: mapping requirement preserved, explicit layer required, explicit 7 valid.
await send('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 1, mobile: true });
await waitFor(
  `(() => {
    const sh = ${SHADOW};
    const root = sh?.querySelector('[data-testid="inspector-root"]');
    return window.innerWidth === 390 && root?.dataset.layout === 'sheet' && root.getAttribute('role') === 'dialog';
  })()`,
  6000,
  '390px sheet',
);
await shadowSelect('artifact-format-select', 'q92.fp32_rows.v1');
await setShadowFile('artifact-file-input', sandbox('synthetic.bin'));
await waitLocalPreview('synthetic.bin');
await fillFp32Fields({ layer: '' });
before = await importPostCount();
check(await shadowClick('artifact-import-button'), '390px blank-layer Import clicked');
await sleep(650);
errorText = await shadowText('artifact-import-error');
check((await importPostCount()) === before, '390px blank layer sends zero POST');
check(errorText.toLowerCase().includes('layer'), '390px blank layer shows explicit layer error');

await shadowSetInput('artifact-raw-layer-input', '   ');
before = await importPostCount();
check(await shadowClick('artifact-import-button'), '390px whitespace-layer Import clicked');
await sleep(650);
errorText = await shadowText('artifact-import-error');
check((await importPostCount()) === before, '390px whitespace layer sends zero POST');
check(errorText.toLowerCase().includes('layer'), '390px whitespace layer shows explicit layer error');

await shadowSetInput('artifact-raw-layer-input', '7');
await shadowSetInput('artifact-raw-semantic-input', '');
before = await importPostCount();
check(await shadowClick('artifact-import-button'), '390px missing-semantic Import clicked');
await sleep(650);
errorText = await shadowText('artifact-import-error');
check((await importPostCount()) === before, '390px missing mapping sends zero POST');
check(errorText.toLowerCase().includes('mapping'), '390px missing mapping shows mapping error');
await shadowSetInput('artifact-raw-semantic-input', 'attn_norm');

before = await importPostCount();
check(await shadowClick('artifact-import-button'), '390px explicit layer 7 Import clicked');
try {
  await waitImported('q92.fp32_rows.v1', before);
  check((await importPostCount()) === before + 1, '390px explicit layer 7 sends one POST');
  const preview = await shadowText('artifact-parsed-preview');
  check(preview.includes('layer=7'), '390px explicit layer 7 persisted as 7');
} catch (err) {
  check(false, `390px explicit layer 7 imported (${err.message})`);
}
check(await evalJs(`document.querySelector('#input').value === 'Q158 fixes draft preserved'`), '390px preserves draft');
if (mobileShot) {
  await shadowEval(`(() => { const el = sh.querySelector('[data-testid="artifact-imported-status"]'); if (el) el.scrollIntoView({ block: 'center' }); return true; })()`);
  await sleep(100);
  const bytes = await capture(mobileShot);
  check(bytes > 1000, '390px screenshot captured');
}
await send('Emulation.setDeviceMetricsOverride', { width: 1280, height: 900, deviceScaleFactor: 1, mobile: false });
await sleep(200);

// 3. Delayed range success/failure must not supersede a newer artifact selection.
const rows = await listArtifactRows();
const q4lgRow = rows.find((r) => r.format === 'q4lg.v1');
const fp32Row = rows.find((r) => r.format === 'q92.fp32_rows.v1');
check(Boolean(q4lgRow && fp32Row), 'artifact rows include q4lg and fp32');
if (q4lgRow && fp32Row) {
  // Delayed successful range response for old q4lg while fp32 is selected.
  check(await shadowClick(`artifact-open-${q4lgRow.id}`), 'q4lg explicitly selected before delayed success');
  await waitFor(
    `(() => { const sh = ${SHADOW}; return sh && sh.querySelector('[data-testid="artifact-format"]')?.textContent.trim() === 'q4lg.v1'; })()`,
    5000,
    'q4lg selected',
  );
  await evalJs(`(() => {
    window.__foxOrigFetch = window.fetch;
    window.__foxHoldId = ${JSON.stringify(q4lgRow.id)};
    window.__foxRelease = null;
    window.fetch = async function(input, init) {
      const url = typeof input === 'string' ? input : (input && input.url) || '';
      const res = await window.__foxOrigFetch.apply(this, arguments);
      if (url.includes('/diag/v1/artifacts/' + window.__foxHoldId) && url.includes('length=')) {
        await new Promise((resolve) => { window.__foxRelease = resolve; });
      }
      return res;
    };
    return true;
  })()`);
  check(await shadowClick('artifact-range-read-button'), 'old q4lg range read requested');
  await waitFor('Boolean(window.__foxRelease)', 5000, 'old success response held');
  check(await shadowClick(`artifact-open-${fp32Row.id}`), 'newer fp32 selection clicked');
  await waitFor(
    `(() => { const sh = ${SHADOW}; return sh && sh.querySelector('[data-testid="artifact-format"]')?.textContent.trim() === 'q92.fp32_rows.v1'; })()`,
    5000,
    'fp32 selected',
  );
  await evalJs('window.__foxRelease(); true');
  await sleep(500);
  let formatNow = (await shadowText('artifact-format')).trim();
  check(formatNow === 'q92.fp32_rows.v1', 'delayed old range success keeps newer fp32 selection');
  check((await shadowText('artifact-range-result')).trim() === '', 'delayed old range success shows no range result for newer selection');
  check((await shadowText('artifact-range-error')).trim() === '', 'delayed old range success shows no error');
  const busyDisabled = await shadowEval(`Boolean(sh.querySelector('[data-testid="artifact-range-read-button"]')?.disabled)`);
  check(busyDisabled === false, 'delayed old range success clears stale busy state');
  await evalJs('window.fetch = window.__foxOrigFetch; true');

  // Delayed failed range response for old q4lg while fp32 is selected.
  check(await shadowClick(`artifact-open-${q4lgRow.id}`), 'q4lg selected before delayed failure');
  await waitFor(
    `(() => { const sh = ${SHADOW}; return sh && sh.querySelector('[data-testid="artifact-format"]')?.textContent.trim() === 'q4lg.v1'; })()`,
    5000,
    'q4lg selected again',
  );
  await evalJs(`(() => {
    window.__foxOrigFetch2 = window.fetch;
    window.__foxFailId = ${JSON.stringify(q4lgRow.id)};
    window.__foxReleaseFail = null;
    window.fetch = async function(input, init) {
      const url = typeof input === 'string' ? input : (input && input.url) || '';
      if (url.includes('/diag/v1/artifacts/' + window.__foxFailId) && url.includes('length=')) {
        await window.__foxOrigFetch2.apply(this, arguments);
        await new Promise((resolve) => { window.__foxReleaseFail = resolve; });
        return new Response(JSON.stringify({ error: { code: 'internal_error', message: 'delayed failure' } }), {
          status: 500,
          headers: { 'Content-Type': 'application/json' },
        });
      }
      return window.__foxOrigFetch2.apply(this, arguments);
    };
    return true;
  })()`);
  check(await shadowClick('artifact-range-read-button'), 'old q4lg failing range read requested');
  await waitFor('Boolean(window.__foxReleaseFail)', 5000, 'old failure response held');
  check(await shadowClick(`artifact-open-${fp32Row.id}`), 'newer fp32 selection clicked before failure release');
  await waitFor(
    `(() => { const sh = ${SHADOW}; return sh && sh.querySelector('[data-testid="artifact-format"]')?.textContent.trim() === 'q92.fp32_rows.v1'; })()`,
    5000,
    'fp32 selected before failure release',
  );
  await evalJs('window.__foxReleaseFail(); true');
  await sleep(500);
  formatNow = (await shadowText('artifact-format')).trim();
  check(formatNow === 'q92.fp32_rows.v1', 'delayed old range failure keeps newer fp32 selection');
  check((await shadowText('artifact-range-error')).trim() === '', 'delayed old range failure does not show error on newer selection');
  check((await shadowText('artifact-range-result')).trim() === '', 'delayed old range failure does not show stale range result');
  const busyDisabled2 = await shadowEval(`Boolean(sh.querySelector('[data-testid="artifact-range-read-button"]')?.disabled)`);
  check(busyDisabled2 === false, 'delayed old range failure clears stale busy state');
  await evalJs('window.fetch = window.__foxOrigFetch2; true');
}

check(await evalJs(`document.querySelector('#input').value === 'Q158 fixes draft preserved'`), 'desktop preserves draft');
if (desktopShot) {
  await shadowEval(`(() => { const el = sh.querySelector('[data-testid="artifact-imported-status"]'); if (el) el.scrollIntoView({ block: 'center' }); return true; })()`);
  await sleep(100);
  const bytes = await capture(desktopShot);
  check(bytes > 1000, 'desktop screenshot captured');
}

const exceptions = events.filter((e) => e.method === 'Runtime.exceptionThrown');
const consoleErrors = events.filter((e) => e.method === 'Runtime.consoleAPICalled' && e.params.type === 'error');
check(exceptions.length === 0, 'no uncaught browser exceptions');
check(consoleErrors.length === 0, 'no browser console errors');
writeJson(path.join(syncDir, 'ui_fox.json'), {
  failures,
  rows: await listArtifactRows(),
  import_posts: await importPostCount(),
  draft: await evalJs(`document.querySelector('#input').value`),
  exceptions: exceptions.length,
  console_errors: consoleErrors.length,
});
cdp.close();
if (failures.length > 0) {
  console.error(`FOX_FIX_CHECK_FAILURES ${failures.length}`);
  process.exit(1);
}
console.log('ALL_Q158_FOX_FIX_UI_CHECKS_PASS');
