// Minimal browser regression check for the public static showcase build (dist/index.html).
const cdpport = Number(process.argv[2] || '9341');
const url = process.argv[3];
if (!url) {
  console.error('usage: node public_build_cdp.mjs <cdp-port> <url>');
  process.exit(2);
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function getPageWs() {
  for (let i = 0; i < 60; i += 1) {
    try {
      const list = await (await fetch(`http://127.0.0.1:${cdpport}/json/list`)).json();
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
  } else if (msg.method) events.push(msg);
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
async function waitFor(pred, timeout = 8000) {
  const start = Date.now();
  while (Date.now() - start < timeout) {
    if (await evalJs(`Boolean(${pred})`)) return;
    await sleep(80);
  }
  throw new Error(`timeout: ${pred}`);
}
function check(cond, msg) {
  if (!cond) throw new Error(`CHECK FAILED: ${msg}`);
  console.log('PASS', msg);
}
await send('Page.enable');
await send('Runtime.enable');
await send('Page.navigate', { url });
await waitFor(`document.querySelector('.hero-title') && document.querySelector('.nav-tab-dev')`, 10000);
let text = await evalJs('document.body.innerText');
check(text.includes('qwen4-fast-sm75'), 'public overview renders from built dist');
check(text.includes('Overview') && text.includes('Benchmarks') && text.includes('Diagnostics'), 'public nav tabs render');
await evalJs(`[...document.querySelectorAll('button')].find(b => b.textContent.includes('Benchmarks')).click()`);
await waitFor(`document.body.innerText.length > 500`, 5000);
text = await evalJs('document.body.innerText');
check(text.includes('Benchmarks') || text.includes('benchmark'), 'public Benchmarks tab renders');
await evalJs(`[...document.querySelectorAll('button')].find(b => b.textContent.includes('Diagnostics')).click()`);
await waitFor(`document.querySelector('.diag-title') && document.querySelector('.diag-fixture-btn')`, 5000);
text = await evalJs('document.body.innerText');
check(text.includes('Debug & Diagnostics'), 'offline preview Diagnostics tab still renders');
check(text.includes('OFFLINE PROTOTYPE — NOT LIVE'), 'offline preview banner still present');
check(text.includes('TOKEN IDs MATCH'), 'offline preview default compare fixture still renders');
const exceptions = events.filter((e) => e.method === 'Runtime.exceptionThrown');
check(exceptions.length === 0, 'no uncaught exceptions in public build check');
console.log('PUBLIC_BUILD_CDP_PASS');
ws.close();
