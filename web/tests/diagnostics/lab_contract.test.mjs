import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(here, '../../..');
const read = (rel) => fs.readFileSync(path.join(repoRoot, rel), 'utf8');

test('generated TypeScript bindings and MCP tools match the checked registry manifest', () => {
  const manifest = JSON.parse(read('diagnostics/generated/registry.json'));
  const mcp = JSON.parse(read('diagnostics/generated/mcp-tools.json'));
  const ts = read('web/src/diagnostics/generated.ts');
  const openapi = JSON.parse(read('diagnostics/generated/openapi.json'));
  assert.equal(mcp.schema_digest, manifest.schema_digest);
  assert.equal(openapi.info['x-schema-digest'], manifest.schema_digest);
  assert.ok(ts.includes(`export const SCHEMA_DIGEST = "${manifest.schema_digest}" as const;`));
  assert.equal(mcp.tools.length, 13);
  for (const op of manifest.operations) {
    assert.ok(ts.includes(`export type ${op.input_schema.title} =`) || op.input_schema.title === 'EmptyRequest');
    assert.ok(openapi.paths[op.http_path]?.[op.http_method.toLowerCase()]);
  }
  for (const name of [
    'Capabilities',
    'RunPage',
    'RunRef',
    'RunSnapshot',
    'EventPage',
    'ResultResponse',
    'RunResult',
    'ChatArmRequest',
    'ChatArmResponse',
    'ChatStartRequest',
    'ChatStartResponse',
    'ChatRunReadRequest',
    'ChatRunReadResponse',
    'ArtifactImportRequest',
    'ArtifactRecord',
    'ArtifactReadRequest',
    'ArtifactReadResponse',
    'ArtifactPage',
  ]) {
    assert.ok(ts.includes(`export type ${name} =`), `missing TS type ${name}`);
  }
});

test('separate lab entry exists and public entry remains intact', () => {
  const labHtml = read('web/lab.html');
  const indexHtml = read('web/index.html');
  const vite = read('web/vite.config.ts');
  assert.ok(labHtml.includes('/src/diagnostics/main.tsx'));
  assert.ok(!labHtml.includes('fonts.googleapis.com'));
  assert.ok(indexHtml.includes('/src/main.tsx'));
  assert.ok(vite.includes("main: resolve(rootDir, 'index.html')"));
  assert.ok(vite.includes("lab: resolve(rootDir, 'lab.html')"));
  assert.ok(fs.existsSync(path.join(repoRoot, 'web/src/diagnostics/LabApp.tsx')));
  assert.ok(fs.existsSync(path.join(repoRoot, 'web/src/diagnostics/lab.css')));
});

test('service-backed lab UI has only supported controls and keeps secrets/network destination out of storage/code', () => {
  const app = read('web/src/diagnostics/LabApp.tsx');
  for (const forbidden of [
    'localStorage',
    'sessionStorage',
    'document.cookie',
    'dangerouslySetInnerHTML',
    'eval(',
    'new Function',
    'WebSocket',
    'EventSource',
    'http://',
    'https://',
    '/diag/v1/imports',
    '/diag/v1/compare',
    '/diag/v1/profile',
    '/diag/v1/reload',
    '/diag/v1/artifacts',
    'FileReader',
    'file.text(',
  ]) {
    assert.ok(!app.includes(forbidden), `lab UI contains forbidden ${forbidden}`);
  }
  for (const required of [
    '/diag/v1/session',
    '/diag/v1/capabilities',
    '/diag/v1/runs',
    'X-Q4SM-CSRF',
    "credentials: 'same-origin'",
    'SIMULATED SOURCE — NOT A MODEL RUN',
    'Kernel timing',
    'simulated logical tick',
    'Cancel selected run',
    'Start simulated run',
  ]) {
    assert.ok(app.includes(required), `lab UI missing ${required}`);
  }
  // Public bundle/source additions must not contain privileged service auth or capability logic.
  const publicApp = read('web/src/App.tsx');
  assert.ok(!publicApp.includes('X-Q4SM-Diag-Capability'));
  assert.ok(!publicApp.includes('/diag/v1'));
  const publicDiag = read('web/src/Diagnostics.tsx');
  assert.ok(!publicDiag.includes('/diag/v1'));
  assert.ok(!publicDiag.includes('X-Q4SM-Diag-Capability'));
});

test('lab source scan shows no process launch or engine discovery in web', () => {
  const app = read('web/src/diagnostics/LabApp.tsx');
  const main = read('web/src/diagnostics/main.tsx');
  for (const text of [app, main]) {
    assert.ok(!/\bchild_process\b/.test(text));
    assert.ok(!/\bexec\(|\bspawn\(/.test(text));
    assert.ok(!/cuda|torch|engine_iq/i.test(text));
  }
});
