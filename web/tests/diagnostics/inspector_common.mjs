import fs from 'node:fs';
import path from 'node:path';

export function arg(name, fallback = undefined) {
  const idx = process.argv.indexOf(`--${name}`);
  if (idx === -1) return fallback;
  return process.argv[idx + 1];
}

export function requiredArg(name) {
  const value = arg(name);
  if (!value) {
    console.error(`missing --${name}`);
    process.exit(2);
  }
  return value;
}

export const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

export function check(cond, msg) {
  if (!cond) throw new Error(`CHECK FAILED: ${msg}`);
  console.log('PASS', msg);
}

export async function connectCdp(debugPort) {
  const DEBUG = `http://127.0.0.1:${debugPort}`;
  async function getPageWs() {
    for (let i = 0; i < 80; i += 1) {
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
  const listeners = new Map();
  ws.addEventListener('message', (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.id && pending.has(msg.id)) {
      const { resolve, reject } = pending.get(msg.id);
      pending.delete(msg.id);
      if (msg.error) reject(new Error(JSON.stringify(msg.error)));
      else resolve(msg.result);
    } else if (msg.method) {
      events.push(msg);
      const handlers = listeners.get(msg.method);
      if (handlers) {
        for (const handler of [...handlers]) {
          try {
            const result = handler(msg.params);
            if (result && typeof result.catch === 'function') result.catch(() => {});
          } catch {}
        }
      }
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
  async function waitFor(predicate, timeout = 10000, label = predicate) {
    const start = Date.now();
    while (Date.now() - start < timeout) {
      if (await evalJs(`Boolean(${predicate})`)) return;
      await sleep(70);
    }
    let debug = '';
    try {
      debug = await evalJs(`JSON.stringify({
        title: document.title,
        hash: location.hash,
        inspector: (() => { const h = document.querySelector('#inspectorHost'); const s = h && h.shadowRoot; return h ? { hidden: h.hidden, open: h.dataset.open, shadow: Boolean(s), text: s ? s.textContent.slice(0, 400) : '' } : null; })(),
        status: document.querySelector('#statusRow')?.className,
        badge: document.querySelector('#backendBadge')?.textContent,
        input: document.querySelector('#input')?.value,
        body: document.body.innerText.slice(0, 500)
      })`);
    } catch {}
    throw new Error(`waitFor timeout (${label}): ${predicate} :: ${debug}`);
  }
  async function pressKey(key, opts = {}) {
    const code = key === 'Escape' ? 'Escape' : key === 'Tab' ? 'Tab' : key;
    const keyCode = key === 'Escape' ? 27 : key === 'Tab' ? 9 : key === 'Enter' ? 13 : 0;
    await send('Input.dispatchKeyEvent', {
      type: 'rawKeyDown',
      key,
      code,
      windowsVirtualKeyCode: keyCode,
      nativeVirtualKeyCode: keyCode,
      modifiers: opts.modifiers || 0,
    });
    await send('Input.dispatchKeyEvent', {
      type: 'keyUp',
      key,
      code,
      windowsVirtualKeyCode: keyCode,
      nativeVirtualKeyCode: keyCode,
      modifiers: opts.modifiers || 0,
    });
  }
  async function screenshot(file) {
    if (!file) return 0;
    const shot = await send('Page.captureScreenshot', { format: 'png', captureBeyondViewport: false });
    const buf = Buffer.from(shot.data, 'base64');
    fs.writeFileSync(file, buf);
    if (buf.length < 1000) throw new Error(`screenshot too small: ${file}`);
    return buf.length;
  }
  function on(method, handler) {
    let set = listeners.get(method);
    if (!set) {
      set = new Set();
      listeners.set(method, set);
    }
    set.add(handler);
    return () => set.delete(handler);
  }
  return {
    send,
    evalJs,
    waitFor,
    events,
    on,
    pressKey,
    screenshot,
    close: () => ws.close(),
  };
}

export function tracerScript(expectedToken) {
  const tokenJson = JSON.stringify(expectedToken);
  return `(() => {
    const expected = ${tokenJson};
    const requests = [];
    const active = {};
    const maxActive = {};
    const origFetch = window.fetch.bind(window);
    function redactHeaders(input) {
      const out = {};
      if (!input) return out;
      const h = input instanceof Headers ? input : new Headers(input);
      for (const [rawKey, value] of h.entries()) {
        const key = rawKey.toLowerCase();
        if (key === 'authorization') {
          out.authorization_present = true;
          out.authorization_matches_fixture_token = value === ('Bearer ' + expected);
        } else if (key === 'x-q4sm-csrf') {
          out.csrf_present = Boolean(value);
        } else if (key === 'x-q4sm-chat-arm') {
          out.chat_arm_present = Boolean(value);
        } else if (key === 'cookie') {
          out.cookie_header_present = Boolean(value);
        } else if (key === 'content-type') {
          out['content-type'] = value;
        } else {
          out[key] = value.length <= 120 ? value : '<redacted-long>';
        }
      }
      return out;
    }
    window.__q4smHarnessNet = {
      expectedTokenConfigured: Boolean(expected),
      requests,
      active,
      maxActive
    };
    window.fetch = async function(input, init) {
      const url = typeof input === 'string' ? input : (input && input.url) || String(input);
      const parsed = new URL(url, location.href);
      const method = String((init && init.method) || (input && input.method) || 'GET').toUpperCase();
      const sameOrigin = parsed.origin === location.origin;
      const pathOnly = sameOrigin ? parsed.pathname : parsed.href;
      const key = method + ' ' + pathOnly;
      const req = {
        id: requests.length + 1,
        path: pathOnly,
        origin: parsed.origin,
        sameOrigin,
        method,
        headers: redactHeaders(init && init.headers),
        startedAt: performance.now(),
        done: false
      };
      requests.push(req);
      active[key] = (active[key] || 0) + 1;
      maxActive[key] = Math.max(maxActive[key] || 0, active[key]);
      req.activeAtStart = active[key];
      try {
        const res = await origFetch(input, init);
        req.status = res.status;
        req.responseHeaders = {};
        for (const name of [
          'x-q4sm-inspector-fixture',
          'content-type',
          'cache-control',
          'x-q4sm-run-id',
          'x-q4sm-chat-id',
        ]) {
          const v = res.headers.get(name);
          if (v !== null) req.responseHeaders[name] = v;
        }
        return res;
      } catch (err) {
        req.error = err && (err.name || String(err));
        throw err;
      } finally {
        active[key] -= 1;
        req.finishedAt = performance.now();
        req.done = true;
      }
    };
  })();`;
}

export function writeJson(file, value) {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, JSON.stringify(value, null, 2) + '\n');
}

export async function waitJson(file, timeout = 20000) {
  const start = Date.now();
  while (Date.now() - start < timeout) {
    if (fs.existsSync(file)) {
      try {
        return JSON.parse(fs.readFileSync(file, 'utf8'));
      } catch {}
    }
    await sleep(50);
  }
  throw new Error(`waitJson timeout: ${file}`);
}

export function readJsonLines(file) {
  if (!fs.existsSync(file)) return [];
  return fs
    .readFileSync(file, 'utf8')
    .split('\n')
    .filter(Boolean)
    .map((line) => JSON.parse(line));
}

export function redactedNetworkSummary(requests) {
  return requests.map((r) => ({
    id: r.id,
    method: r.method,
    path: r.path,
    origin: r.origin,
    sameOrigin: r.sameOrigin,
    status: r.status,
    error: r.error || null,
    headers: r.headers,
    responseHeaders: r.responseHeaders || {},
    activeAtStart: r.activeAtStart,
    durationMs: r.done ? Math.round(r.finishedAt - r.startedAt) : null,
  }));
}
