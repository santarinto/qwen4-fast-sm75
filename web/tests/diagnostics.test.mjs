import test from 'node:test';
import assert from 'node:assert/strict';
import { BUILT_IN_FIXTURES } from '../src/data/diagnosticsFixtures.ts';
import {
  compareTokens,
  computeCompare,
  parseDiagnostics,
  sha256HexBytes,
  sha256HexBytesSync,
} from '../src/diagnostics.ts';

function fixture(id) {
  const f = BUILT_IN_FIXTURES.find((x) => x.id === id);
  assert.ok(f, `missing fixture ${id}`);
  return parseDiagnostics(f.raw, { origin: 'offline-fixture', label: `fixture ${id}` });
}

test('all built-in fixtures parse and remain explicitly offline', () => {
  assert.equal(BUILT_IN_FIXTURES.length, 8);
  for (const f of BUILT_IN_FIXTURES) {
    const parsed = parseDiagnostics(f.raw, { origin: 'offline-fixture', label: f.label });
    assert.equal(parsed.live, false);
    assert.equal(parsed.origin, 'offline-fixture');
    assert.ok(parsed.provenance.notes.length > 0);
    assert.ok(parsed.byteLength > 0);
  }
});

test('workspace fixture renders metadata, timing, synthetic timeline, tokens and receipt', () => {
  const p = fixture('workspace');
  assert.equal(p.metadata.requestId, 'chatcmpl-offline-fixture-0001');
  assert.equal(p.metadata.model, 'qwen4-35b-a3b');
  assert.equal(p.metadata.track, 'ud_iq4_xs');
  assert.equal(p.metadata.mode, 'hybrid');
  assert.equal(p.metadata.maxSeq, 65536);
  assert.equal(p.timing.prefillTps, 3482.8);
  assert.equal(p.timing.decodeTps, 491.6);
  assert.equal(p.timing.ttftMs, 15.6);
  assert.equal(p.timing.totalSec, 0.2739);
  assert.equal(p.placement.length, 2);
  assert.equal(p.timeline.length, 10);
  assert.equal(p.timeline[0].track, 'CPU');
  assert.equal(p.tokens.length, 4);
  assert.ok(p.compare);
  assert.ok(p.compareResult);
  assert.equal(p.compareResult.exactTokenMatch, true);
  assert.equal(p.compareResult.firstDivergence, null);
  assert.ok(p.benchmark);
  assert.equal(p.benchmark.rows.length, 4);
  assert.equal(p.benchmark.performance.length, 3);
  assert.ok(p.provenance.notes.some((n) => /SYNTHETIC/i.test(n)));
});

test('serve snapshot and telemetry/chat response actual shapes parse', () => {
  const snap = fixture('serve');
  assert.equal(snap.metadata.requestId, 'chatcmpl-offline-fixture-0001');
  assert.equal(snap.timing.prefillTps, 3482.8);
  assert.equal(snap.timing.ttftMs, 15.6);
  assert.equal(snap.timeline.length, 0);
  assert.equal(snap.placement.length, 0);

  const telemetry = parseDiagnostics(JSON.stringify({
    status: 'ok', service: 'qwen4_fast', model: 'm1', backend: 'be', track: 'q8_0',
    max_seq: 4096, mode: 'nospec', sampling_enabled: false, last_prompt_tokens: 10,
    last_completion_tokens: 4, last_prefill_tps: 100.5, last_decode_tps: 20.25,
    last_avg_accept: 1.0, last_finish_reason: 'stop', requests_total: 1,
  }), { origin: 'imported-file', label: 'telemetry' });
  assert.match(telemetry.schema, /v1\/telemetry/);
  assert.equal(telemetry.metadata.model, 'm1');
  assert.equal(telemetry.timing.prefillTps, 100.5);
  assert.equal(telemetry.metadata.requestId, undefined);
  assert.ok(telemetry.provenance.notes.some((n) => /no request ID/i.test(n)));

  const response = parseDiagnostics(JSON.stringify({
    id: 'chatcmpl-abc123', object: 'chat.completion', model: 'qwen4-35b-a3b',
    choices: [{ index: 0, finish_reason: 'stop', message: { role: 'assistant' } }],
    usage: { prompt_tokens: 12, completion_tokens: 5, total_tokens: 17 },
    timings: { prefill_tokens_per_second: 500, decode_tokens_per_second: 40, spec_avg_accept: 2.5 },
  }), { origin: 'imported-file', label: 'response' });
  assert.equal(response.metadata.requestId, 'chatcmpl-abc123');
  assert.equal(response.timing.prefillTps, 500);
  assert.equal(response.timing.decodeTps, 40);
  assert.equal(response.timing.avgAccept, 2.5);
  assert.equal(response.timing.promptTokens, 12);
  assert.equal(response.timing.completionTokens, 5);
  assert.equal(response.timing.finishReason, 'stop');
});

test('exact compare fixture is token-only and first divergence is null', () => {
  const p = fixture('compare-exact');
  assert.ok(p.compare && p.compareResult);
  assert.equal(p.compare.referenceTokens.length, 32);
  assert.equal(p.compare.candidateTokens.length, 32);
  assert.equal(p.compareResult.mode, 'tokens-only');
  assert.equal(p.compareResult.exactTokenMatch, true);
  assert.equal(p.compareResult.firstDivergence, null);
  assert.equal(p.compareResult.maxAbsDiff, null);
  assert.equal(p.compareResult.tolerancePass, null);
  assert.equal(p.compareResult.logitsShaMatch, null);
  assert.ok(p.warnings.some((w) => /No logits/i.test(w)));
});

test('tolerance fixture reports first divergence and explicit tolerance pass', () => {
  const p = fixture('compare-tolerance');
  assert.ok(p.compareResult);
  assert.equal(p.compareResult.mode, 'tolerance');
  assert.equal(p.compareResult.firstDivergence, 2);
  assert.equal(p.compareResult.differingIndices.length, 1);
  assert.equal(p.compareResult.exactTokenMatch, false);
  assert.ok(p.compareResult.maxAbsDiff !== null);
  assert.ok(Math.abs(p.compareResult.maxAbsDiff - 0.03) < 1e-9);
  assert.equal(p.compareResult.tolerancePass, true);
  assert.equal(p.compareResult.rows[2].status, 'diff');
  assert.equal(p.compareResult.rows[0].status, 'match');
});

test('compareTokens handles length mismatch and missing positions', () => {
  const rows = compareTokens([1, 2, 3], [1, 9]);
  assert.deepEqual(rows.map((r) => r.status), ['match', 'diff', 'missing-cand']);
  const res = computeCompare({ referenceTokens: [1, 2, 3], candidateTokens: [1, 9] });
  assert.equal(res.lengthMismatch, true);
  assert.equal(res.firstDivergence, 1);
  assert.equal(res.commonPrefixLength, 1);
  assert.equal(res.exactTokenMatch, false);
});

test('exact logits hash mode and hash mismatch are explicit', () => {
  const sha = 'a'.repeat(64);
  const same = computeCompare({
    referenceTokens: [1, 2], candidateTokens: [1, 2],
    referenceLogitsSha256: sha, candidateLogitsSha256: sha,
  });
  assert.equal(same.mode, 'logits-hash');
  assert.equal(same.logitsShaMatch, true);
  const diff = computeCompare({
    referenceTokens: [1, 2], candidateTokens: [1, 2],
    referenceLogitsSha256: sha, candidateLogitsSha256: 'b'.repeat(64),
  });
  assert.equal(diff.mode, 'logits-hash');
  assert.equal(diff.logitsShaMatch, false);
});

test('tolerance fail and missing tolerance verdict are explicit', () => {
  const fail = computeCompare({
    referenceTokens: [1, 2], candidateTokens: [1, 2],
    referenceLogits: [0.1, 0.2], candidateLogits: [0.1, 0.4], tolerance: 0.1,
  });
  assert.equal(fail.mode, 'tolerance');
  assert.ok(Math.abs(fail.maxAbsDiff - 0.2) < 1e-9);
  assert.equal(fail.tolerancePass, false);
  const noTol = computeCompare({
    referenceTokens: [1], candidateTokens: [1],
    referenceLogits: [0.1], candidateLogits: [0.2],
  });
  assert.equal(noTol.tolerancePass, null);
  assert.ok(Math.abs(noTol.maxAbsDiff - 0.1) < 1e-9);
});

test('compare schema validation rejects malformed inputs', () => {
  const provenance = { live: false, kind: 'offline-fixture', notes: ['test'] };
  assert.throws(() => parseDiagnostics(JSON.stringify({
    schema: 'qwen4_fast.compare.v1', reference: { tokens: [1] },
  }), { origin: 'offline-fixture', label: 'bad' }), /reference and candidate/i);
  assert.throws(() => parseDiagnostics(JSON.stringify({
    schema: 'qwen4_fast.compare.v1', reference: { tokens: [1.5] }, candidate: { tokens: [1] },
  }), { origin: 'offline-fixture', label: 'bad' }), /non-negative integer/i);
  assert.throws(() => parseDiagnostics(JSON.stringify({
    schema: 'qwen4_fast.compare.v1', reference: { tokens: [1], logits: [0.5] }, candidate: { tokens: [1] }, tolerance: 0.1,
  }), { origin: 'offline-fixture', label: 'bad' }), /both reference\.logits/i);
  assert.throws(() => parseDiagnostics(JSON.stringify({
    schema: 'qwen4_fast.compare.v1', reference: { tokens: [1], logits_sha256: 'nope' }, candidate: { tokens: [1] },
  }), { origin: 'offline-fixture', label: 'bad' }), /64-character hex/i);
  assert.ok(provenance.notes.length === 1);
});

test('benchmark receipt and SM75 receipt fixtures expose provenance and rows', () => {
  const bench = fixture('benchmark');
  assert.ok(bench.benchmark);
  assert.equal(bench.benchmark.rows.length, 4);
  assert.equal(bench.benchmark.performance?.length, 3);
  assert.ok(bench.provenance.source_file?.includes('qwen4_standard_v1.json'));
  assert.equal(bench.provenance.source_sha256?.length, 64);
  assert.equal(bench.benchmark.rows[0].id, 'warmup');
  assert.equal(bench.benchmark.rows[0].prefillTps, 3482.8);

  const sm75 = fixture('sm75');
  assert.equal(sm75.schema, '1');
  assert.equal(sm75.metadata.mode, 'nospec');
  assert.equal(sm75.metadata.maxSeq, 4096);
  assert.equal(sm75.metadata.sourceSha, '4553ca0f9b922a90d63b73760b4cf8d81c7df7d6');
  assert.ok(sm75.metadata.gpuName?.includes('Quadro RTX 6000'));
  assert.ok(sm75.benchmark?.rows.length === 1);
  assert.equal(sm75.benchmark?.rows[0].id, 'hello');
});

test('log parser handles [gen], [PROFILE] and PFEVENT lines without prompt text', () => {
  const log = fixture('log');
  assert.equal(log.logEntries?.length, 4);
  assert.equal(log.timing.prefillTps, 2768);
  assert.equal(log.timing.decodeTps, 158.8);
  assert.equal(log.timeline.length, 0);
  assert.ok(log.warnings.some((w) => /request-level timings only/i.test(w)));

  const parsed = parseDiagnostics([
    '[gen] stream prompt=30 comp=2 prefill=2768 tok/s decode=158.8 tok/s accept=3.00x finish=stop',
    '[PROFILE] T=1 dense : wall=59.71 ms | gpu=35.31 ms (16.7 tok/s eq)',
    'PFEVENT tokens=2048 event_ms=123.4 host_ms=130.0',
  ].join('\n'), { origin: 'imported-file', label: 'mixed.log' });
  assert.equal(parsed.timing.prefillTps, 2768);
  assert.equal(parsed.timeline.length, 0);
  assert.equal(parsed.logAggregates?.length, 2);
  assert.deepEqual(parsed.logAggregates[0].components, [
    { name: 'wall', valueMs: 59.71 },
    { name: 'gpu', valueMs: 35.31 },
  ]);
  assert.equal(parsed.logAggregates[1].kind, 'pfevent');
  assert.equal(parsed.logAggregates[1].tokens, 2048);
  assert.deepEqual(parsed.logAggregates[1].components, [
    { name: 'event', valueMs: 123.4 },
    { name: 'host', valueMs: 130 },
  ]);
  assert.ok(parsed.logEntries?.some((e) => e.kind === 'pfevent'));
  assert.ok(parsed.warnings.some((w) => /aggregates only/i.test(w)));
});

test('duration-only PROFILE and PFEVENT lines never get invented timeline coordinates', () => {
  const profile = parseDiagnostics('[PROFILE] A: 3.0 ms\n[PROFILE] B: 4.0 ms', { origin: 'imported-file', label: 'review-profile' });
  assert.equal(profile.timeline.length, 0);
  assert.equal(profile.logAggregates?.length, 2);
  assert.equal(profile.logAggregates[0].line, 1);
  assert.equal(profile.logAggregates[0].label, 'A');
  assert.deepEqual(profile.logAggregates[0].components, [{ name: 'wall', valueMs: 3 }]);
  assert.equal(profile.logAggregates[1].label, 'B');
  assert.deepEqual(profile.logAggregates[1].components, [{ name: 'wall', valueMs: 4 }]);
  assert.ok(profile.warnings.some((w) => /no start\/end timeline coordinates/i.test(w)));

  const pfevent = parseDiagnostics('PFEVENT tokens=1 event_ms=5 host_ms=7', { origin: 'imported-file', label: 'review-pfevent' });
  assert.equal(pfevent.timeline.length, 0);
  assert.equal(pfevent.logAggregates?.length, 1);
  assert.equal(pfevent.logAggregates[0].kind, 'pfevent');
  assert.deepEqual(pfevent.logAggregates[0].components, [
    { name: 'event', valueMs: 5 },
    { name: 'host', valueMs: 7 },
  ]);
  assert.ok(!Number.isNaN(pfevent.logAggregates[0].components[0].valueMs));
});

test('malformed, nonfinite, overflow and negative log numerics are rejected', () => {
  const badLines = [
    '[PROFILE] bad: 1..2 ms',
    '[PROFILE] bad: -1 ms',
    '[PROFILE] bad: NaN ms',
    '[PROFILE] bad: Infinity ms',
    '[PROFILE] bad: 1e999 ms',
    '[PROFILE] bad: .5 ms',
    '[PROFILE] bad: 1. ms',
    '[PROFILE] bad: 1 ms | gpu=1..2 ms',
    '[PROFILE] bad: 1 ms | gpu=-2 ms',
    'PFEVENT tokens=1 event_ms=5 host_ms=NaN',
    'PFEVENT tokens=1 event_ms=1..2 host_ms=7',
    'PFEVENT tokens=1 event_ms=-5 host_ms=7',
    'PFEVENT tokens=-1 event_ms=5 host_ms=7',
    'PFEVENT tokens=1.5 event_ms=5 host_ms=7',
    'PFEVENT tokens=1 event_ms=1e999 host_ms=7',
    '[gen] stream prompt=NaN comp=2 prefill=1 tok/s decode=2 tok/s accept=1.0x finish=stop',
    '[gen] stream prompt=30 comp=-2 prefill=1 tok/s decode=2 tok/s accept=1.0x finish=stop',
    '[gen] stream prompt=30 comp=2 prefill=1..2 tok/s decode=2 tok/s accept=1.0x finish=stop',
    'PFEVENT tokens=1',
    '[PROFILE] bad: 1',
  ];
  for (const line of badLines) {
    assert.throws(
      () => parseDiagnostics(line, { origin: 'imported-file', label: 'bad.log' }),
      /malformed|finite|non-negative|safe integer/i,
      line,
    );
  }
});

test('raw SHA-256 preserves original bytes including UTF-8 BOM before decoding', async () => {
  const bomBytes = new Uint8Array([0xef, 0xbb, 0xbf, 0x7b, 0x7d]);
  const plainBytes = new TextEncoder().encode('{}');
  const bomText = new TextDecoder('utf-8', { ignoreBOM: true }).decode(bomBytes);
  const bomParsed = parseDiagnostics(bomText, {
    origin: 'imported-file', label: 'bom.json', filename: 'bom.json', rawBytes: bomBytes,
  });
  const plainParsed = parseDiagnostics('{}', {
    origin: 'imported-file', label: 'plain.json', filename: 'plain.json', rawBytes: plainBytes,
  });
  assert.equal(bomParsed.byteLength, 5);
  assert.equal(plainParsed.byteLength, 2);
  assert.deepEqual([...bomParsed.rawBytes], [...bomBytes]);
  assert.deepEqual([...plainParsed.rawBytes], [...plainBytes]);
  const bomHash = await sha256HexBytes(bomParsed.rawBytes);
  const plainHash = await sha256HexBytes(plainParsed.rawBytes);
  assert.equal(bomHash, 'aa25e978046d680ef8740d837e6de5bc1e2a2dc6089dbda1012544b538d53f65');
  assert.equal(plainHash, '44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a');
  assert.notEqual(bomHash, plainHash);
  // A decoded-text re-encode would collapse these distinct byte inputs.
  const naiveBomHash = await sha256HexBytes(new TextEncoder().encode(bomParsed.rawText.slice(1)));
  assert.equal(naiveBomHash, plainHash);
  assert.notEqual(naiveBomHash, bomHash);
});

test('pure-JS SHA-256 fallback digests original bytes when crypto.subtle is unavailable (LAN HTTP)', async () => {
  assert.equal(sha256HexBytesSync(new Uint8Array()), 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855');
  assert.equal(sha256HexBytesSync(new TextEncoder().encode('abc')), 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad');
  assert.equal(
    sha256HexBytesSync(new TextEncoder().encode('abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq')),
    '248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1',
  );
  const bomBytes = new Uint8Array([0xef, 0xbb, 0xbf, 0x7b, 0x7d]);
  assert.equal(sha256HexBytesSync(bomBytes), 'aa25e978046d680ef8740d837e6de5bc1e2a2dc6089dbda1012544b538d53f65');
  assert.equal(sha256HexBytesSync(new TextEncoder().encode('{}')), '44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a');
  // Fallback matches Web Crypto for varied lengths/padding boundaries.
  for (const len of [1, 55, 56, 63, 64, 65, 119, 128, 1000]) {
    const bytes = new Uint8Array(len);
    for (let i = 0; i < len; i += 1) bytes[i] = (i * 37 + 11) & 0xff;
    assert.equal(sha256HexBytesSync(bytes), await sha256HexBytes(bytes), `length ${len}`);
  }
});

test('unrecognized JSON stays raw-only with an explicit warning', () => {
  const p = parseDiagnostics('{"hello":"world"}', { origin: 'imported-file', label: 'unknown.json', filename: 'x.json' });
  assert.ok(p.warnings.some((w) => /Unrecognized receipt schema/i.test(w)));
  assert.equal(p.metadata.model, undefined);
  assert.equal(p.filename, 'x.json');
  assert.equal(p.rawText, '{"hello":"world"}');
});

test('trace fixture contains explicit synthetic provenance and placement', () => {
  const trace = fixture('trace');
  assert.equal(trace.schema, 'qwen4_fast.trace.v1');
  assert.equal(trace.placement.length, 2);
  assert.equal(trace.timeline.length, 10);
  assert.equal(trace.tokens.length, 4);
  assert.equal(trace.timing.ttftMs, 128);
  assert.ok(trace.provenance.notes.some((n) => /SYNTHETIC/i.test(n)));
});
