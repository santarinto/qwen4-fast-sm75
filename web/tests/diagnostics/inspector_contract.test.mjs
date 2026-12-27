import test from 'node:test';
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(here, '../../..');
const read = (rel) => fs.readFileSync(path.join(repoRoot, rel), 'utf8');
const exists = (rel) => fs.existsSync(path.join(repoRoot, rel));

test('lab.css global selectors are scoped to component/page roots', () => {
  const css = read('web/src/diagnostics/lab.css');
  const top = css.split('\n').slice(0, 80).join('\n');
  assert.ok(!/^:root\s*\{/m.test(top), 'bare :root selector must be scoped');
  assert.ok(!/^\*\s*\{/m.test(css), 'bare universal selector must be scoped');
  assert.ok(!/^html\s*,\s*body/m.test(top), 'bare html/body selector must be scoped');
  assert.ok(!/^html\s*\{/m.test(top), 'bare html selector must be scoped');
  assert.ok(!/^body\s*\{/m.test(top), 'bare body selector must be scoped');
  assert.ok(!/^#root\s*\{/m.test(top), 'bare #root selector must be scoped');
  assert.ok(top.includes('.diag-root {'), 'component root variables are scoped to .diag-root');
  assert.ok(top.includes('.diag-root *,') && top.includes('.diag-root button,'), 'box-sizing/fonts scoped to component root');
  assert.ok(top.includes('.diag-page') && top.includes('.diag-page #root'), 'lab page chrome scoped to lab page class');
});

test('shared client maps all thirteen registry operations one-to-one with no storage/chat credentials/destinations', () => {
  const client = read('web/src/diagnostics/client.ts');
  const panel = read('web/src/diagnostics/DiagnosticsPanel.tsx');
  const lab = read('web/src/diagnostics/LabApp.tsx');
  assert.ok(lab.includes("from './DiagnosticsPanel'"));
  assert.ok(lab.includes("from './client'"));
  for (const method of [
    'capabilities',
    'runsList',
    'runStart',
    'runStatus',
    'runCancel',
    'eventsRead',
    'resultRead',
    'chatArm',
    'chatStart',
    'chatRead',
    'artifactsList',
    'artifactImport',
    'artifactRead',
  ]) {
    assert.ok(client.includes(`${method}(`), `client missing ${method}`);
  }
  for (const mcpName of [
    'diag_v1_capabilities',
    'diag_v1_runs_list',
    'diag_v1_run_start',
    'diag_v1_run_status',
    'diag_v1_run_cancel',
    'diag_v1_events_read',
    'diag_v1_result_read',
    'diag_v1_chat_arm',
    'diag_v1_chat_start',
    'diag_v1_chat_read',
    'diag_v1_artifact_import',
    'diag_v1_artifacts_list',
    'diag_v1_artifact_read',
  ]) {
    assert.ok(client.includes(mcpName), `client missing registry mapping ${mcpName}`);
  }
  for (const endpoint of [
    '/diag/v1/capabilities',
    '/diag/v1/runs',
    '/diag/v1/session',
    '/events',
    '/result',
    '/cancel',
    '/diag/v1/chat/arms',
    '/diag/v1/chat/runs',
    '/diag/v1/artifacts',
  ]) {
    assert.ok(client.includes(endpoint), `client missing endpoint ${endpoint}`);
  }
  for (const required of ["credentials: 'same-origin'", 'X-Q4SM-CSRF', "'Content-Type': 'application/json'"]) {
    assert.ok(client.includes(required), `client missing ${required}`);
  }
  for (const forbidden of [
    'localStorage',
    'sessionStorage',
    'document.cookie',
    'Authorization',
    'X-Q4SM-Diag-Capability',
    'http://',
    'https://',
    'WebSocket',
    'EventSource',
    '/q4sm/',
    'dangerouslySetInnerHTML',
    'eval(',
    'new Function',
  ]) {
    assert.ok(!client.includes(forbidden), `client contains forbidden ${forbidden}`);
  }
  assert.ok(!client.includes("'/v1/") && !client.includes('"/v1/'), 'client must not target chat /v1/ routes');
  assert.ok(panel.includes('/diag/v1') || client.includes('/diag/v1'));
  assert.ok(panel.includes('Actual transport: bounded cursor reads'));
  assert.ok(panel.includes('SSE exists') && panel.includes('separately and is not used by this UI'));
  assert.ok(panel.includes('never a trace or correlation of the open chat'));
});

test('fixture-only Inspector entry has fixed URL, shadow-scoped styles and lab bootstrap adapter', () => {
  const main = read('web/src/inspector/main.tsx');
  const app = read('web/src/inspector/InspectorApp.tsx');
  const bootstrap = read('web/src/inspector/bootstrap.ts');
  const css = read('web/src/inspector/inspector.css');
  const shell = read('tools/chat_ui.html');
  assert.ok(main.includes("from '../diagnostics/lab.css?inline'"));
  assert.ok(main.includes("from './inspector.css?inline'"));
  assert.ok(main.includes('attachShadow'));
  assert.ok(main.includes('shadow.appendChild(style)'));
  assert.ok(main.includes('export function mountInspector'));
  assert.ok(!main.includes('StrictMode'));
  assert.ok(css.includes(':host {') && css.includes(':host([hidden])'));
  assert.ok(css.includes('@media (max-width: 767px)'));
  for (const text of [main, app, bootstrap]) {
    for (const forbidden of [
      'localStorage',
      'sessionStorage',
      'document.cookie',
      'Authorization',
      'X-Q4SM-Diag-Capability',
      'http://',
      'https://',
      '/q4sm/',
      "from '../diagnostics.ts'",
      "from '../Diagnostics.tsx'",
      'dangerouslySetInnerHTML',
      'eval(',
      'new Function',
    ]) {
      assert.ok(!text.includes(forbidden), `Inspector source contains forbidden ${forbidden}`);
    }
  }
  assert.ok(!bootstrap.includes('/v1/'));
  assert.ok(!app.includes('/v1/'));
  assert.ok(bootstrap.includes("fetch('/lab'"));
  assert.ok(bootstrap.includes("credentials: 'same-origin'"));
  assert.ok(bootstrap.includes('await res.text()'));
  assert.ok(bootstrap.includes('client.exchangeSession'));
  assert.ok(!bootstrap.includes('DOMParser'));
  assert.ok(!bootstrap.includes('createElement(\'iframe\')'));
  assert.ok(app.includes('never a chat trace or correlation'));
  assert.ok(app.includes('role={sheet ? \'dialog\' : \'complementary\'}'));
  assert.ok(app.includes('aria-modal={sheet ? true : undefined}'));
  assert.ok(app.includes('inspector-close'));
  assert.ok(app.includes('Escape'));
  assert.ok(app.includes('Tab'));
  // Shell markers.
  assert.ok(shell.includes("r.headers.get('X-Q4SM-Inspector-Fixture') === 'enabled'"));
  assert.ok(shell.includes("const INSPECTOR_ASSET_URL = '/inspector-assets/inspector.js'"));
  assert.ok(shell.includes('id="inspectorBtn" hidden'));
  assert.ok(shell.includes('Open diagnostics Inspector'));
  assert.ok(shell.includes('closeTopmost'));
  assert.ok(shell.includes('if (inspectorOpen) { closeInspector(true); return true; }'));
  assert.ok(shell.includes('inspectorBtn.addEventListener'));
  assert.ok(shell.includes('function captureToken()'));
  assert.ok(shell.includes("TOKEN_KEY = 'qwen4_fast_token'"));
  assert.ok(shell.includes('function authHeaders(withJson)'));
  // Composer placeholder/identity: generic until a fresh backend confirmation; never from request label.
  assert.ok(shell.includes('placeholder="Message…"'));
  assert.ok(!shell.includes('Message Qwen4-35B-A3B…'));
  assert.ok(shell.includes("backendModel: ''"));
  assert.ok(shell.includes("const DEFAULT_MODEL = 'qwen4-35b-a3b';"));
  assert.ok(shell.includes('function setBackendModel(value)'));
  assert.ok(shell.includes('const requestModel = model || DEFAULT_MODEL;'));
  assert.ok(shell.includes('function applyModelState(seq, value)'));
  assert.ok(shell.includes('let modelRequestSeq = 0;'));
  assert.ok(shell.includes('let modelAppliedSeq = 0;'));
  assert.ok(shell.includes('function backendBodyState(d)'));
  assert.ok(shell.includes('d.offline === true'));
  assert.ok(shell.includes("const confirmedModel = typeof d.model === 'string' ? d.model : '';"));
  assert.ok(!shell.includes('if (d.model) state.model = d.model;'));
  assert.ok(shell.includes("input.placeholder = busy ? 'Type to queue a follow-up…' : (state.backendModel ? `Message ${state.backendModel}…` : 'Message…')"));
  assert.ok(!shell.includes('/q4sm/'));
  assert.ok(!shell.includes('<base'));
  // Q4SM-166 shell arms one explicit foreground send via the bounded diagnostics
  // session + CSRF, but never holds the operator capability or reads the cookie.
  assert.ok(shell.includes("const DIAG_SESSION_ENDPOINT = '/diag/v1/session'"));
  assert.ok(shell.includes("const DIAG_CHAT_ARMS_ENDPOINT = '/diag/v1/chat/arms'"));
  assert.ok(shell.includes("const DIAG_CHAT_RUNS_PREFIX = '/diag/v1/chat/runs/'"));
  assert.ok(shell.includes("'X-Q4SM-CSRF'"));
  assert.ok(shell.includes('function diagEnsureSession'));
  assert.ok(shell.includes('function requestChatArm'));
  assert.ok(!shell.includes("'/diag/v1/runs'"));
  assert.ok(!shell.includes("'/diag/v1/runs/"));
  assert.ok(!shell.includes("'/diag/v1/capabilities'"));
  assert.ok(!shell.includes('X-Q4SM-Diag-Capability'));
  assert.ok(!shell.includes('q4sm_diag_session'));
  assert.ok(!shell.includes('allow-same-origin'));
  assert.ok(shell.includes('id="profileToggle"') && shell.includes('Profile this reply'));
  assert.ok(shell.includes('id="stopBtn"') && shell.includes('id="testOutputLimit"'));
  assert.ok(shell.includes('id="navTest"') && shell.includes('id="navModels"') && shell.includes('id="navRuns"') && shell.includes('id="navAgents"'));
  // Bootstrap and lab entries remain independent.
  assert.ok(read('web/lab.html').includes('/src/diagnostics/main.tsx'));
  assert.ok(read('web/index.html').includes('/src/main.tsx'));
  assert.ok(!read('web/lab.html').includes('inspector-assets'));
  assert.ok(!read('web/index.html').includes('inspector-assets'));
  assert.ok(!read('web/src/diagnostics/main.tsx').includes('inspector'));
  const vite = read('web/vite.config.ts');
  assert.ok(vite.includes("main: resolve(rootDir, 'index.html')"));
  assert.ok(vite.includes("lab: resolve(rootDir, 'lab.html')"));
  assert.ok(!vite.includes('inspector'));
  const inspectorVite = read('web/vite.inspector.config.ts');
  assert.ok(inspectorVite.includes('publicDir: false'));
  assert.ok(inspectorVite.includes("entryFileNames: 'inspector.js'"));
  assert.ok(inspectorVite.includes('q4sm.inspector-assets.v1'));
  assert.ok(read('web/package.json').includes('vite build && vite build --config vite.inspector.config.ts'));
  assert.ok(read('web/src/data/diagnosticsFixtures.ts').includes('offline'));
});

test('shared panel keeps observations abortable, generation-scoped and revision-reconciled', () => {
  const panel = read('web/src/diagnostics/DiagnosticsPanel.tsx');
  const fixture = read('diagnostics/tests/harness/fixture_app.py');
  for (const required of [
    'MAX_RECONCILE_ATTEMPTS',
    'const [catchingUp, setCatchingUp]',
    'data-testid="catching-up"',
    'const cancelDisabled',
    'cancelling ||',
    'const isSnapshotFresh = useCallback',
    'const isObservationConsistent = useCallback',
    'const recordCancelAck = useCallback',
    'cancelAckRef',
    'mountGenRef',
    'const isCurrentGen = useCallback',
    'invalidateMountGeneration',
    'runsQueueRef',
    'selectedQueueRef',
    'selectedEpochRef',
    'client.runsList({ limit: 20 }, { signal })',
    'client.runStatus(runId, { signal })',
    'client.resultRead(runId, { signal })',
    '!isCurrentGen(gen)',
    'terminalEvidenceCovered',
    'terminalEvidencePending',
    'const showCatchingUp = catchingUp || terminalEvidencePending',
    'terminalStateEvent(page.items)',
  ]) {
    assert.ok(panel.includes(required), `DiagnosticsPanel missing fix invariant ${required}`);
  }
  const client = read('web/src/diagnostics/client.ts');
  for (const required of [
    'private authEpoch = 0',
    'this.authEpoch += 1',
    'signal?.aborted || this.authEpoch !== epoch',
    '!options.signal?.aborted && this.authEpoch === epoch',
  ]) {
    assert.ok(client.includes(required), `client missing session ownership invariant ${required}`);
  }
  assert.ok(!panel.includes('runsChainRef'));
  assert.ok(!panel.includes('selectedChainRef'));
  // Every list observation call must carry an AbortSignal (no bare readRuns()).
  assert.ok(!/readRuns\(\)/.test(panel), 'bare non-abortable readRuns call remains');
  // Fixture caches manifest-verified asset bytes and never rereads the mutable path after startup.
  assert.ok(fixture.includes('data: bytes'));
  assert.ok(fixture.includes('asset.data'));
  assert.ok(!fixture.includes('asset.path.read_bytes()'));
});

test('isolated Inspector build manifest lists only fixed built asset and exports mountInspector', () => {
  const manifestPath = path.join(repoRoot, 'web/dist/inspector-assets/manifest.json');
  assert.ok(fs.existsSync(manifestPath), 'run web build before Inspector contract test');
  const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
  assert.equal(manifest.schema, 'q4sm.inspector-assets.v1');
  assert.deepEqual(manifest.files.map((entry) => entry.name), ['inspector.js']);
  const built = fs.readFileSync(path.join(repoRoot, 'web/dist/inspector-assets/inspector.js'));
  const digest = crypto.createHash('sha256').update(built).digest('hex');
  assert.equal(manifest.files[0].sha256, digest);
  assert.equal(manifest.files[0].bytes, built.length);
  const text = built.toString('utf8');
  assert.ok(text.includes('mountInspector'));
  assert.ok(text.includes('/diag/v1/session'));
  assert.ok(text.includes('/lab'));
  assert.ok(!text.includes('X-Q4SM-Diag-Capability'));
  assert.ok(!text.includes('q4sm_diag_session'));
  assert.ok(!fs.existsSync(path.join(repoRoot, 'web/dist/inspector-assets/inspector.css')));
  assert.ok(!fs.existsSync(path.join(repoRoot, 'web/dist/inspector-assets/manifest.json.map')));
});
