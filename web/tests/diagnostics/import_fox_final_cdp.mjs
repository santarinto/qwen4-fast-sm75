import path from 'node:path';
import {
  arg,
  requiredArg,
  check,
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

async function waitPreview(name) {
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

async function waitImported(beforeCount) {
  await waitFor(
    `(() => {
      const sh = ${SHADOW};
      const q = (id) => sh && sh.querySelector('[data-testid="' + id + '"]');
      const notice = q('artifact-import-notice')?.textContent || '';
      const error = q('artifact-import-error')?.textContent || '';
      const count = (window.__q4smHarnessNet?.requests || []).filter((r) => r.method === 'POST' && r.path === '/diag/v1/artifacts').length;
      const btn = q('artifact-import-button');
      return count > ${beforeCount} && !error && btn && !btn.disabled &&
        notice.includes('Imported') && notice.includes('q92.records.v1');
    })()`,
    8000,
    'imported records',
  );
  await sleep(150);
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
check(await setValue('#input', 'Q158 final draft preserved'), 'draft entered');
check(await click('#inspectorBtn'), 'open inspector');
await waitFor(`Boolean(${SHADOW}?.querySelector('[data-testid="artifact-format-select"]:enabled'))`, 8000, 'import ready');

// Desktop: changed sidecar prompt is visibly declared identity-unverified, counts/outputs stay measured.
await shadowSelect('artifact-format-select', 'q92.records.v1');
await setShadowFile('artifact-file-input', sandbox('records9.json'));
await waitPreview('records9.json');
await setShadowFile('artifact-sidecar-input', sandbox('changed-sidecar.json'));
await waitPreview('changed-sidecar.json');
let before = await importPostCount();
check(await shadowClick('artifact-import-button'), 'desktop sidecar import clicked');
await waitImported(before);
check((await importPostCount()) === before + 1, 'desktop sidecar import sends one POST');
const coverageDesktop = await shadowText('artifact-coverage');
const previewDesktop = await shadowText('artifact-parsed-preview');
const row4Desktop = await shadowText('artifact-record-row-4');
const row5Desktop = await shadowText('artifact-record-row-5');
const missingDesktop = await shadowText('artifact-missing');
check(coverageDesktop.includes('declared by sidecar'), 'desktop coverage labels declared sidecar prompts');
check(coverageDesktop.includes('identity unverified'), 'desktop coverage labels identity unverified');
check(previewDesktop.includes('declared by sidecar'), 'desktop parsed preview labels declared sidecar prompts');
check(previewDesktop.includes('identity unverified'), 'desktop parsed preview labels identity unverified');
check(row4Desktop.includes('declared by sidecar') && row4Desktop.includes('identity unverified'), 'desktop row 4 labels sidecar prompt provenance');
check(row5Desktop.includes('declared by sidecar') && row5Desktop.includes('identity unverified'), 'desktop row 5 labels sidecar prompt provenance');
check(row4Desktop.includes('200000, 24309') && row4Desktop.includes('24, 220, 825'), 'desktop row 4 retains declared input and measured output values');
check(row5Desktop.includes('333, 24309') && row5Desktop.includes('26, 10255, 2721'), 'desktop row 5 retains changed declared prompt and measured output');
check(row4Desktop.includes('9') && missingDesktop.includes('device_timestamps'), 'desktop measured count and missing evidence remain');
check(await shadowClick('artifact-record-open-5'), 'desktop row 5 opened');
await waitFor(
  `(() => { const sh = ${SHADOW}; const el = sh && sh.querySelector('[data-testid="artifact-record-detail"]'); return Boolean(el) && el.textContent.includes('declared by sidecar') && el.textContent.includes('identity unverified') && el.textContent.includes('333'); })()`,
  5000,
  'row 5 detail provenance',
);
check(true, 'desktop row 5 detail labels declared sidecar prompt provenance');
const detail5 = await shadowText('artifact-record-detail');
check(detail5.includes('output_ids') && detail5.includes('26, 10255, 2721'), 'desktop row 5 detail keeps measured outputs');

if (desktopShot) {
  await shadowEval(`(() => { const el = sh.querySelector('[data-testid="artifact-coverage"]'); if (el) el.scrollIntoView({ block: 'center' }); return true; })()`);
  await sleep(100);
  check((await capture(desktopShot)) > 1000, 'desktop screenshot captured');
}

// 390px sheet: 19-diag width label derived from validated n, provenance visible on mobile.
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
await shadowSelect('artifact-format-select', 'q92.records.v1');
await setShadowFile('artifact-file-input', sandbox('records19.json'));
await waitPreview('records19.json');
await setShadowFile('artifact-sidecar-input', sandbox('sidecar19.json'));
await waitPreview('sidecar19.json');
before = await importPostCount();
check(await shadowClick('artifact-import-button'), '390px 19-diag import clicked');
await waitImported(before);
check((await importPostCount()) === before + 1, '390px 19-diag import sends one POST');
const coverageMobile = await shadowText('artifact-coverage');
const previewMobile = await shadowText('artifact-parsed-preview');
const row5Mobile = await shadowText('artifact-record-row-5');
check(coverageMobile.includes('Q92 19-diag recording'), '390px coverage derives 19-diag label from validated width');
check(!coverageMobile.includes('Q92 9-diag recording'), '390px coverage no longer hardcodes 9-diag');
check(coverageMobile.includes('declared by sidecar') && coverageMobile.includes('identity unverified'), '390px coverage labels sidecar provenance');
check(previewMobile.includes('n=19') && previewMobile.includes('declared by sidecar') && previewMobile.includes('identity unverified'), '390px parsed preview shows n=19 and sidecar provenance');
check(row5Mobile.includes('declared by sidecar') && row5Mobile.includes('identity unverified'), '390px row 5 labels sidecar provenance');
check(row5Mobile.includes('198, 27831, 38'), '390px row 5 keeps measured 19-diag outputs');
check(await evalJs(`document.querySelector('#input').value === 'Q158 final draft preserved'`), '390px preserves draft');
if (mobileShot) {
  await shadowEval(`(() => { const el = sh.querySelector('[data-testid="artifact-coverage"]'); if (el) el.scrollIntoView({ block: 'center' }); return true; })()`);
  await sleep(100);
  check((await capture(mobileShot)) > 1000, '390px screenshot captured');
}
await send('Emulation.setDeviceMetricsOverride', { width: 1280, height: 900, deviceScaleFactor: 1, mobile: false });
await sleep(150);

const exceptions = events.filter((e) => e.method === 'Runtime.exceptionThrown');
const consoleErrors = events.filter((e) => e.method === 'Runtime.consoleAPICalled' && e.params.type === 'error');
check(exceptions.length === 0, 'no uncaught browser exceptions');
check(consoleErrors.length === 0, 'no browser console errors');
const rows = await shadowEval(`[...sh.querySelectorAll('[data-testid^="artifact-row-"]')].map((r) => r.dataset.testid.slice('artifact-row-'.length))`);
writeJson(path.join(syncDir, 'ui_fox_final.json'), {
  rows,
  import_posts: await importPostCount(),
  draft: await evalJs(`document.querySelector('#input').value`),
  coverageDesktop,
  previewDesktop,
  row4Desktop,
  row5Desktop,
  detail5,
  coverageMobile,
  previewMobile,
  row5Mobile,
  exceptions: exceptions.length,
  console_errors: consoleErrors.length,
});
cdp.close();
console.log('ALL_Q158_FOX_FINAL_UI_CHECKS_PASS');
