import { ChangeEvent, useEffect, useMemo, useRef, useState } from 'react';
import { CopyButton } from './shared';
import { BUILT_IN_FIXTURES } from './data/diagnosticsFixtures';
import {
  CompareResult,
  CompareTokenRow,
  DiagnosedSource,
  formatBytes,
  parseDiagnostics,
  sha256Hex,
  sha256HexBytes,
  TimelineEvent,
} from './diagnostics';

const DEFAULT_FIXTURE_ID = 'workspace';
const MAX_IMPORT_BYTES = 2 * 1024 * 1024;

function dash(v: string | number | undefined | null): string {
  if (v === undefined || v === null || v === '') return '—';
  return String(v);
}

function fmtNum(v: number | undefined | null, digits = 1): string {
  if (v === undefined || v === null || !Number.isFinite(v)) return '—';
  return v.toLocaleString('en-US', { maximumFractionDigits: digits, minimumFractionDigits: 0 });
}

function fmtFixed(v: number | undefined | null, digits = 3): string {
  if (v === undefined || v === null || !Number.isFinite(v)) return '—';
  return v.toFixed(digits);
}

function fmtPct(part: number, whole: number): string {
  if (!Number.isFinite(part) || !Number.isFinite(whole) || whole <= 0) return '0%';
  return `${Math.max(0, Math.min(100, (part / whole) * 100))}%`;
}

function shortHash(h: string | undefined): string {
  if (!h) return '—';
  return h.length > 20 ? `${h.slice(0, 12)}…${h.slice(-8)}` : h;
}

function modeSummary(result: CompareResult): { badge: string; className: string; detail: string } {
  if (result.mode === 'tolerance+hash' || result.mode === 'tolerance') {
    return {
      badge: 'TOLERANCE CHECK — EXPLICITLY LABELED',
      className: 'warn',
      detail: result.tolerancePass === true ? 'within tolerance' : result.tolerancePass === false ? 'outside tolerance' : 'tolerance not evaluated',
    };
  }
  if (result.mode === 'logits-hash') {
    return {
      badge: 'EXACT LOGITS HASH',
      className: result.logitsShaMatch ? 'ok' : 'bad',
      detail: result.logitsShaMatch ? 'hashes match' : 'hashes differ',
    };
  }
  return {
    badge: 'TOKEN IDs ONLY — DISPLAY EXAMPLE, NO LOGITS/HASH',
    className: 'muted',
    detail: 'tolerance not applied',
  };
}

function visibleCompareRows(rows: CompareTokenRow[], first: number | null): { rows: CompareTokenRow[]; truncated: boolean; start: number } {
  if (rows.length <= 256) return { rows, truncated: false, start: 0 };
  const start = first === null ? 0 : Math.max(0, Math.min(rows.length - 256, first - 32));
  return { rows: rows.slice(start, start + 256), truncated: true, start };
}

export default function Diagnostics() {
  const initialFixture = useMemo(
    () => BUILT_IN_FIXTURES.find((f) => f.id === DEFAULT_FIXTURE_ID) ?? BUILT_IN_FIXTURES[0],
    [],
  );
  const [activeId, setActiveId] = useState<string>(initialFixture.id);
  const [imported, setImported] = useState<{ name: string; raw: string; bytes: Uint8Array<ArrayBuffer> } | null>(null);
  const [parseError, setParseError] = useState<string | null>(null);
  const [showRaw, setShowRaw] = useState(false);
  const [showLogits, setShowLogits] = useState(false);
  const [rawSha, setRawSha] = useState<string | undefined>(undefined);
  const [tokenHashes, setTokenHashes] = useState<{ ref?: string; cand?: string }>({});
  const fileInputRef = useRef<HTMLInputElement>(null);

  const selectedFixture = useMemo(
    () => BUILT_IN_FIXTURES.find((f) => f.id === activeId) ?? initialFixture,
    [activeId, initialFixture],
  );

  const source: DiagnosedSource = useMemo(() => {
    if (imported) {
      return parseDiagnostics(imported.raw, {
        origin: 'imported-file',
        label: `Imported file · ${imported.name}`,
        filename: imported.name,
        rawBytes: imported.bytes,
      });
    }
    return parseDiagnostics(selectedFixture.raw, {
      origin: 'offline-fixture',
      label: `Offline fixture · ${selectedFixture.label}`,
    });
  }, [imported, selectedFixture]);

  useEffect(() => {
    let alive = true;
    setRawSha(undefined);
    sha256HexBytes(source.rawBytes).then((h) => {
      if (alive) setRawSha(h);
    });
    return () => {
      alive = false;
    };
  }, [source.rawBytes]);

  useEffect(() => {
    let alive = true;
    setTokenHashes({});
    if (!source.compare) return undefined;
    Promise.all([
      sha256Hex(JSON.stringify(source.compare.referenceTokens)),
      sha256Hex(JSON.stringify(source.compare.candidateTokens)),
    ]).then(([ref, cand]) => {
      if (alive) setTokenHashes({ ref, cand });
    });
    return () => {
      alive = false;
    };
  }, [source.compare]);

  const selectFixture = (id: string) => {
    setActiveId(id);
    setImported(null);
    setParseError(null);
    setShowRaw(false);
    setShowLogits(false);
  };

  const onFileChange = async (e: ChangeEvent<HTMLInputElement>) => {
    const input = e.target;
    const file = input.files?.[0];
    if (!file) return;
    if (file.size > MAX_IMPORT_BYTES) {
      setParseError(`File is ${formatBytes(file.size)}; prototype import limit is ${formatBytes(MAX_IMPORT_BYTES)} (2 MiB).`);
      input.value = '';
      return;
    }
    try {
      // Keep original bytes before decoding so BOM/encoding differences are
      // preserved for SHA-256 provenance and lossless raw export.
      const bytes = new Uint8Array(await file.arrayBuffer());
      const raw = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(bytes);
      parseDiagnostics(raw, { origin: 'imported-file', label: `Imported file · ${file.name}`, filename: file.name, rawBytes: bytes });
      setImported({ name: file.name, raw, bytes });
      setActiveId('');
      setParseError(null);
      setShowRaw(false);
      setShowLogits(false);
    } catch (err) {
      setParseError(err instanceof Error ? err.message : String(err));
    } finally {
      input.value = '';
    }
  };

  const downloadRaw = () => {
    const parseText = source.rawText.startsWith('\uFEFF') ? source.rawText.slice(1) : source.rawText;
    const isJson = parseText.trim().startsWith('{') || parseText.trim().startsWith('[');
    const blob = new Blob([source.rawBytes], { type: isJson ? 'application/json;charset=utf-8' : 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    const base = source.filename ?? `${activeId || 'diagnostics'}-offline-fixture`;
    a.href = url;
    a.download = base.endsWith('.json') || base.endsWith('.log') || base.endsWith('.txt') ? base : `${base}.json`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 500);
  };

  const compare = source.compare;
  const compareResult = source.compareResult;
  const benchmark = source.benchmark;
  const syntheticTrace = /synthetic/i.test(source.label) || source.provenance.notes.some((n) => /synthetic/i.test(n));
  const syntheticCompare = compare ? /synthetic/i.test(compare.label ?? '') || (compare.provenanceNotes ?? []).some((n) => /synthetic/i.test(n)) : false;

  const tracks: { track: string; events: TimelineEvent[] }[] = [];
  if (source.timeline.length > 0) {
    for (const ev of source.timeline) {
      let group = tracks.find((t) => t.track === ev.track);
      if (!group) {
        group = { track: ev.track, events: [] };
        tracks.push(group);
      }
      group.events.push(ev);
    }
  }
  const maxTimelineMs = source.timeline.length > 0 ? Math.max(...source.timeline.map((e) => e.endMs), 1) : 1;

  const sortedTokens = [...source.tokens].sort((a, b) => a.tMs - b.tMs || a.index - b.index);
  const tokenDeltas = sortedTokens.map((tok, i) => (i === 0 ? tok.tMs : tok.tMs - sortedTokens[i - 1].tMs));
  const maxTokenMs = sortedTokens.length > 0 ? Math.max(...sortedTokens.map((t) => t.tMs), 1) : 1;

  const visibleCompare = compareResult ? visibleCompareRows(compareResult.rows, compareResult.firstDivergence) : null;
  const compareMode = compareResult ? modeSummary(compareResult) : null;

  return (
    <div className="diag">
      <header className="diag-hero">
        <p className="eyebrow-text">Developer workspace · frontend-only prototype</p>
        <h1 className="diag-title">Debug &amp; Diagnostics</h1>
        <p className="diag-lead">
          Inspect run metadata, timings, token timelines and reference-vs-candidate parity — without connecting to a
          model service, GPU or engine. Built-in fixtures and imported local files are clearly labeled and are never
          presented as live telemetry.
        </p>
        <div className="diag-banner warn" role="status">
          <strong>OFFLINE PROTOTYPE — NOT LIVE.</strong> No <code>/v1/telemetry</code>, <code>/health</code>, chat or GPU
          call is made here. Built-in fixtures are static. In this offline preview, imported files are read with{' '}
          <code>File.arrayBuffer()</code> and decoded/hashed in this browser tab; this build contains no network client
          and sends nothing. Original bytes remain in page memory for this tab until replaced or reloaded. A future local
          diagnostics service connector would be a separate destination and must state its retention/redaction policy.
          The actual local chat UI is <code>tools/chat_ui.html</code> served by <code>tools/serve.py</code>; this React
          workspace is the public showcase plus a diagnostics prototype.
        </div>
      </header>

      <section className="diag-card" aria-labelledby="diag-source-heading">
        <div className="diag-card-head">
          <div>
            <h2 id="diag-source-heading">Data source &amp; import</h2>
            <p className="diag-sub">Choose an explicit offline fixture or import a receipt JSON/log from your computer.</p>
          </div>
          <div className="diag-source-badges">
            <span className={`diag-badge ${source.origin === 'offline-fixture' ? 'warn' : 'info'}`}>
              {source.origin === 'offline-fixture' ? 'OFFLINE FIXTURE — NOT LIVE' : 'IMPORTED LOCAL FILE — NOT LIVE'}
            </span>
            <span className="diag-badge muted">{formatBytes(source.byteLength)}</span>
          </div>
        </div>

        <div className="diag-import-row">
          <input
            ref={fileInputRef}
            type="file"
            className="diag-file-input"
            accept=".json,.jsonl,.log,.txt,application/json,text/plain"
            onChange={onFileChange}
            aria-label="Import diagnostics JSON or log file"
          />
          <button type="button" className="btn btn-primary" onClick={() => fileInputRef.current?.click()}>
            Import local JSON / log…
          </button>
          <span className="diag-import-note">
            Read-only via <code>File.arrayBuffer()</code> · original bytes preserved for SHA-256/export · no network
            client in this offline preview (page memory only; a future service connector must declare destination and
            retention) · no arbitrary paths · max 2 MiB · narrow schemas only.
          </span>
        </div>
        {parseError && (
          <div className="diag-error" role="alert">
            <strong>Import rejected:</strong> {parseError}
          </div>
        )}
        <div className="diag-fixtures" role="group" aria-label="Built-in offline fixtures">
          {BUILT_IN_FIXTURES.map((f) => (
            <button
              key={f.id}
              type="button"
              className={`diag-fixture-btn ${!imported && activeId === f.id ? 'active' : ''}`}
              title={f.description}
              aria-pressed={!imported && activeId === f.id}
              onClick={() => selectFixture(f.id)}
            >
              {f.label}
            </button>
          ))}
        </div>
        <p className="diag-fixture-desc">
          {imported ? (
            <>
              <strong>Imported local file: {imported.name}</strong> — parsed in this browser tab only; the built-in
              fixture selection is inactive until you choose another fixture.
            </>
          ) : (
            <>
              <strong>{selectedFixture.label}:</strong> {selectedFixture.description}
            </>
          )}
        </p>

        <div className="diag-provenance">
          <div className="diag-prov-grid">
            <div>
              <span className="diag-k">Source</span>
              <span className="diag-v">{source.label}</span>
            </div>
            <div>
              <span className="diag-k">Schema detected</span>
              <span className="diag-v mono">{source.schema}</span>
            </div>
            <div>
              <span className="diag-k">Raw SHA-256 (original bytes, computed locally)</span>
              <span className="diag-v mono" title={rawSha ?? 'hashing unavailable'}>{rawSha ?? 'hashing unavailable'}</span>
            </div>
            {source.provenance.source_file && (
              <div>
                <span className="diag-k">Provenance file</span>
                <span className="diag-v mono">{source.provenance.source_file}</span>
              </div>
            )}
            {source.provenance.source_sha256 && (
              <div>
                <span className="diag-k">Source SHA-256</span>
                <span className="diag-v mono" title={source.provenance.source_sha256}>{shortHash(source.provenance.source_sha256)}</span>
              </div>
            )}
            <div>
              <span className="diag-k">Live</span>
              <span className="diag-v mono">false (offline prototype)</span>
            </div>
          </div>
          <details className="diag-details">
            <summary>Provenance notes &amp; parser warnings ({source.provenance.notes.length + source.warnings.length})</summary>
            <ul className="diag-note-list">
              {source.provenance.notes.map((n, i) => (
                <li key={`prov-${i}`}>{n}</li>
              ))}
              {source.warnings.map((w, i) => (
                <li key={`warn-${i}`} className="warn-text">{w}</li>
              ))}
            </ul>
          </details>
        </div>
      </section>

      <section className="diag-card" aria-labelledby="diag-meta-heading">
        <div className="diag-card-head">
          <div>
            <h2 id="diag-meta-heading">Run metadata &amp; device placement</h2>
            <p className="diag-sub">Source: {source.sectionSources.run ?? source.schema}.</p>
          </div>
          <span className="diag-badge muted">request-level</span>
        </div>
        <div className="diag-kv-grid">
          <div><span className="diag-k">Request ID</span><span className="diag-v mono">{dash(source.metadata.requestId)}</span></div>
          <div><span className="diag-k">Model</span><span className="diag-v mono">{dash(source.metadata.model)}</span></div>
          <div><span className="diag-k">Quantization / track</span><span className="diag-v mono">{dash(source.metadata.quantization ?? source.metadata.track)}</span></div>
          <div><span className="diag-k">Decode mode</span><span className="diag-v mono">{dash(source.metadata.mode)}</span></div>
          <div><span className="diag-k">Context window</span><span className="diag-v mono">{source.metadata.maxSeq !== undefined ? source.metadata.maxSeq.toLocaleString('en-US') : '—'}</span></div>
          <div><span className="diag-k">Sampling</span><span className="diag-v">{source.metadata.samplingEnabled === undefined ? '—' : source.metadata.samplingEnabled ? 'enabled' : 'greedy-only'}</span></div>
          <div><span className="diag-k">Defaults (temp / top-p / top-k)</span><span className="diag-v mono">{[dash(source.metadata.defaultTemp), dash(source.metadata.defaultTopP), dash(source.metadata.defaultTopK)].join(' / ')}</span></div>
          <div><span className="diag-k">Reasoning effort</span><span className="diag-v mono">{dash(source.metadata.defaultReasoningEffort)}</span></div>
          <div><span className="diag-k">Backend</span><span className="diag-v mono">{dash(source.metadata.backend)}</span></div>
          <div><span className="diag-k">GPU / device</span><span className="diag-v mono">{dash(source.metadata.gpuName)}</span></div>
          <div>
            <span className="diag-k">VRAM used / total</span>
            <span className="diag-v mono">
              {source.metadata.vramUsedMb !== undefined || source.metadata.vramTotalMb !== undefined
                ? `${fmtNum(source.metadata.vramUsedMb, 0)} / ${fmtNum(source.metadata.vramTotalMb, 0)} MiB`
                : '—'}
            </span>
          </div>
          <div><span className="diag-k">PID / uptime</span><span className="diag-v mono">{dash(source.metadata.pid)} / {source.metadata.uptimeSec !== undefined ? `${fmtNum(source.metadata.uptimeSec, 1)} s` : '—'}</span></div>
          <div><span className="diag-k">Build / source SHA</span><span className="diag-v mono">{dash(source.metadata.build ?? source.metadata.sourceSha)}</span></div>
          <div><span className="diag-k">Engine SHA-256</span><span className="diag-v mono" title={source.metadata.engineSha256}>{shortHash(source.metadata.engineSha256)}</span></div>
          <div><span className="diag-k">Model SHA-256</span><span className="diag-v mono" title={source.metadata.modelSha256}>{shortHash(source.metadata.modelSha256)}</span></div>
          <div><span className="diag-k">Status / receipt UTC</span><span className="diag-v mono">{dash(source.metadata.status)} · {dash(source.metadata.utc)}</span></div>
        </div>
        {!source.metadata.requestId && (
          <p className="diag-missing">
            <strong>Request ID not in this receipt.</strong> <code>serve.py /v1/telemetry</code> has counters and rates
            but no request ID; chat completion responses carry <code>id: chatcmpl-…</code>. Import a snapshot/response
            or trace receipt to show a request ID.
          </p>
        )}
        {!source.metadata.build && !source.metadata.engineSha256 && !source.metadata.sourceSha && (
          <p className="diag-missing">
            <strong>Build/hash metadata not in this receipt.</strong> <code>/v1/telemetry</code> exposes backend/track
            strings only. Import an S1 benchmark receipt or trace receipt for source/engine/model/PLE hashes.
          </p>
        )}

        <h3 className="diag-h3">Device placement</h3>
        {source.placement.length > 0 ? (
          <div className="diag-table-wrap">
            <table className="diag-table">
              <thead>
                <tr><th>Rank</th><th>Device</th><th>Layers</th><th>Role</th><th>Note</th></tr>
              </thead>
              <tbody>
                {source.placement.map((p, i) => (
                  <tr key={i}>
                    <td className="mono">{p.rank}</td>
                    <td className="mono">{dash(p.device)}</td>
                    <td className="mono">{dash(p.layers)}</td>
                    <td>{dash(p.role)}</td>
                    <td>{dash(p.note)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="diag-missing">
            <strong>Placement rows not present.</strong> <code>/v1/telemetry</code> reports a backend string, GPU name
            and VRAM counters, not per-rank/layer placement. A <code>qwen4_fast.trace.v1</code> receipt can carry an
            explicit <code>placement[]</code> block; use the Trace fixture to see the rendering.
          </p>
        )}
      </section>

      <section className="diag-card" aria-labelledby="diag-timing-heading">
        <div className="diag-card-head">
          <div>
            <h2 id="diag-timing-heading">Prefill / decode / TTFT &amp; per-token timing</h2>
            <p className="diag-sub">Available fields are rendered directly; missing instrumentation is called out, not invented.</p>
          </div>
          <span className="diag-badge muted">timing</span>
        </div>
        <div className="diag-metrics">
          <div className="diag-metric"><span>Prefill</span><strong>{source.timing.prefillTps !== undefined ? `${fmtNum(source.timing.prefillTps, 1)} tok/s` : '—'}</strong></div>
          <div className="diag-metric"><span>Decode</span><strong>{source.timing.decodeTps !== undefined ? `${fmtNum(source.timing.decodeTps, 1)} tok/s` : '—'}</strong></div>
          <div className="diag-metric"><span>TTFT</span><strong>{source.timing.ttftMs !== undefined ? `${fmtNum(source.timing.ttftMs, 1)} ms` : '—'}</strong></div>
          <div className="diag-metric"><span>Total</span><strong>{source.timing.totalSec !== undefined ? `${fmtFixed(source.timing.totalSec, 3)} s` : '—'}</strong></div>
          <div className="diag-metric"><span>Prompt tokens</span><strong>{source.timing.promptTokens !== undefined ? fmtNum(source.timing.promptTokens, 0) : '—'}</strong></div>
          <div className="diag-metric"><span>Completion tokens</span><strong>{source.timing.completionTokens !== undefined ? fmtNum(source.timing.completionTokens, 0) : '—'}</strong></div>
          <div className="diag-metric"><span>Avg accept</span><strong>{source.timing.avgAccept !== undefined ? `${fmtFixed(source.timing.avgAccept, 2)}×` : '—'}</strong></div>
          <div className="diag-metric"><span>Finish reason</span><strong>{dash(source.timing.finishReason)}</strong></div>
        </div>
        {source.timing.decodeTps !== undefined && source.timing.decodeTps > 0 && (
          <p className="diag-derived">
            Derived for convenience: <code>1000 / decode_tps = {fmtFixed(1000 / source.timing.decodeTps, 2)} ms/token</code>{' '}
            (derived from the reported rate, not a separately measured per-token timestamp).{' '}
            {source.timing.ttftMs !== undefined && source.timing.prefillTps !== undefined && source.timing.promptTokens !== undefined && (
              <>Check: <code>prompt_tokens / ttft = {fmtFixed(source.timing.promptTokens / (source.timing.ttftMs / 1000), 1)} tok/s</code> (derived; may differ from engine prefill rate because client TTFT includes transport/startup).</>
            )}
          </p>
        )}

        <h3 className="diag-h3">Per-token timings</h3>
        {sortedTokens.length > 0 ? (
          <>
            <div className="diag-bars" role="img" aria-label="Per-token timing bars">
              {sortedTokens.map((tok, i) => (
                <div className="diag-bar-row" key={`${tok.index}-${i}`}>
                  <span className="diag-bar-label mono">#{tok.index} · id {tok.id}</span>
                  <div className="diag-bar-track">
                    <div className="diag-bar-fill token" style={{ width: fmtPct(tok.tMs, maxTokenMs) }} />
                  </div>
                  <span className="diag-bar-val mono">{fmtFixed(tok.tMs, 1)} ms (+{fmtFixed(tokenDeltas[i], 1)})</span>
                </div>
              ))}
            </div>
            <div className="diag-table-wrap">
              <table className="diag-table">
                <thead><tr><th>Index</th><th>Token ID</th><th>t (ms)</th><th>Δ from previous (ms)</th><th>Phase</th></tr></thead>
                <tbody>
                  {sortedTokens.map((tok, i) => (
                    <tr key={`tokrow-${tok.index}-${i}`}>
                      <td className="mono">{tok.index}</td>
                      <td className="mono">{tok.id}</td>
                      <td className="mono">{fmtFixed(tok.tMs, 2)}</td>
                      <td className="mono">{fmtFixed(tokenDeltas[i], 2)}</td>
                      <td>{dash(tok.phase)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        ) : (
          <p className="diag-missing">
            <strong>Per-token timing not present in this receipt.</strong> <code>tools/serve.py</code> returns token
            IDs/text and final <code>timings</code>; it does not attach a server timestamp to each token. Per-token
            timing must come from a trace receipt (<code>tokens[].t_ms</code>) or a stream capture; the trace fixture
            demonstrates the schema. Missing instrumentation — not a rendering gap.
          </p>
        )}

        <h3 className="diag-h3">CPU / GPU / copy timeline</h3>
        {source.timeline.length > 0 ? (
          <>
            {syntheticTrace && (
              <div className="diag-banner warn compact">
                <strong>SYNTHETIC TRACE FIXTURE — NOT MEASURED.</strong> Event times below are illustrative layout
                data, not a captured GPU/engine trace.
              </div>
            )}
            <div className="diag-timeline-legend">
              <span><i className="diag-dot cpu" /> CPU</span>
              <span><i className="diag-dot gpu" /> GPU</span>
              <span><i className="diag-dot copy" /> Copy / sync</span>
              <span><i className="diag-dot profile" /> Profile event</span>
              <span className="mono">0 → {fmtNum(maxTimelineMs, 1)} ms</span>
            </div>
            <div className="diag-timeline" role="img" aria-label={`Timeline from 0 to ${fmtFixed(maxTimelineMs, 1)} ms`}>
              {tracks.map((group) => (
                <div className="diag-tl-track" key={group.track}>
                  <div className="diag-tl-track-name mono">{group.track}</div>
                  <div className="diag-tl-lane">
                    {group.events.map((ev, i) => (
                      <div
                        key={`${group.track}-${ev.startMs}-${i}`}
                        className={`diag-tl-bar ${ev.kind}`}
                        style={{ marginLeft: fmtPct(ev.startMs, maxTimelineMs), width: fmtPct(Math.max(ev.endMs - ev.startMs, maxTimelineMs * 0.004), maxTimelineMs) }}
                        title={`${ev.track} · ${ev.startMs}–${ev.endMs} ms · ${ev.label}`}
                      >
                        <span>{ev.label} <em>{fmtFixed(ev.startMs, 1)}–{fmtFixed(ev.endMs, 1)} ms</em></span>
                      </div>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          </>
        ) : (
          <p className="diag-missing">
            <strong>Timeline not present in this receipt.</strong> <code>/v1/telemetry</code> exposes only final rates
            and counters. Duration-only <code>[PROFILE]</code>/<code>PFEVENT</code> log values are preserved below as
            aggregates only and are never assigned invented start/end coordinates. Per-layer/kernel/copy timelines
            require explicit timestamps in an imported trace receipt; the synthetic Trace fixture demonstrates
            rendering. No live HTTP trace endpoint exists.
          </p>
        )}

        {source.logAggregates && source.logAggregates.length > 0 && (
          <>
            <h3 className="diag-h3">Duration-only log aggregates</h3>
            <p className="diag-missing">
              <strong>Aggregates only — not timeline coordinates.</strong> These log lines contain durations but no
              start/end timestamps. They are shown below with their original values and are not placed on a timeline.
            </p>
            <div className="diag-table-wrap">
              <table className="diag-table">
                <thead><tr><th>Line</th><th>Kind</th><th>Label</th><th>Reported measurements</th></tr></thead>
                <tbody>
                  {source.logAggregates.slice(0, 120).map((a, i) => (
                    <tr key={`agg-${a.line}-${i}`}>
                      <td className="mono">{a.line}</td>
                      <td className="mono">{a.kind}</td>
                      <td>{a.label}</td>
                      <td className="mono">{a.components.map((c) => `${c.name} ${c.valueMs} ms`).join(' · ')}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}

        {source.logEntries && source.logEntries.length > 0 && (
          <>
            <h3 className="diag-h3">Parsed log lines</h3>
            <div className="diag-table-wrap">
              <table className="diag-table">
                <thead><tr><th>Line</th><th>Kind</th><th>Label</th><th>Parsed values</th></tr></thead>
                <tbody>
                  {source.logEntries.slice(0, 120).map((e, i) => (
                    <tr key={`log-${e.line}-${i}`}>
                      <td className="mono">{e.line}</td>
                      <td className="mono">{e.kind}</td>
                      <td>{e.label}</td>
                      <td className="mono">{e.values.join(' · ')}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}
      </section>

      <section className="diag-card" aria-labelledby="diag-compare-heading">
        <div className="diag-card-head">
          <div>
            <h2 id="diag-compare-heading">Reference vs candidate comparison</h2>
            <p className="diag-sub">Side-by-side token IDs, first divergence, and explicitly labeled hash/tolerance scope — display examples only, not proof of run exactness.</p>
          </div>
          <span className="diag-badge muted">display example</span>
        </div>
        {compare && compareResult && compareMode && visibleCompare ? (
          <>
            <div className="diag-compare-badges">
              <span className={`diag-badge ${compareMode.className}`}>{compareMode.badge}</span>
              <span className={`diag-badge ${compareResult.exactTokenMatch ? 'ok' : 'bad'}`}>
                {compareResult.exactTokenMatch ? 'TOKEN IDs MATCH' : 'TOKEN IDs DIFFER'}
              </span>
              {syntheticCompare && <span className="diag-badge warn">SYNTHETIC FIXTURE — NOT A MODEL RUN</span>}
              <span className="diag-badge muted">{fmtNum(compareResult.rows.length, 0)} positions</span>
            </div>
            <div className="diag-compare-labels">
              <div><span className="diag-k">Reference</span><span className="diag-v">{compare.referenceLabel} · {compare.referenceTokens.length} tokens</span></div>
              <div><span className="diag-k">Candidate</span><span className="diag-v">{compare.candidateLabel} · {compare.candidateTokens.length} tokens</span></div>
            </div>
            <div className="diag-compare-summary">
              <div className={`diag-summary-item ${compareResult.firstDivergence === null && !compareResult.lengthMismatch ? 'ok' : 'bad'}`}>
                <span className="diag-k">First divergence</span>
                <strong>
                  {compareResult.firstDivergence === null
                    ? (compareResult.lengthMismatch ? 'length mismatch (no differing token in common prefix)' : 'none — all token IDs match')
                    : `index ${compareResult.firstDivergence} · ref=${compareResult.rows[compareResult.firstDivergence]?.reference ?? 'missing'} · cand=${compareResult.rows[compareResult.firstDivergence]?.candidate ?? 'missing'}`}
                </strong>
              </div>
              <div className="diag-summary-item">
                <span className="diag-k">Common prefix / differing positions</span>
                <strong>{compareResult.commonPrefixLength} / {compareResult.differingIndices.length}{compareResult.lengthMismatch ? ' · length mismatch' : ''}</strong>
              </div>
              <div className="diag-summary-item">
                <span className="diag-k">Token-list SHA-256 (computed locally)</span>
                <div className="diag-hashes">
                  <span className="mono" title={tokenHashes.ref}>ref {shortHash(tokenHashes.ref)}</span>
                  <span className="mono" title={tokenHashes.cand}>cand {shortHash(tokenHashes.cand)}</span>
                  <span className={`diag-badge ${tokenHashes.ref && tokenHashes.cand && tokenHashes.ref === tokenHashes.cand ? 'ok' : 'muted'}`}>
                    {tokenHashes.ref && tokenHashes.cand ? (tokenHashes.ref === tokenHashes.cand ? 'hashes equal' : 'hashes differ') : 'hashing…'}
                  </span>
                </div>
              </div>
            </div>
            <div className="diag-exactness-note">
              <p>
                <strong>Display example / scope label: {compareMode.badge} — {compareMode.detail}.</strong>{' '}
                Exact acceptance requires declared dtype, history and original bytes; matching token IDs alone is not
                exactness proof. Token-list SHA-256 is computed locally over the numeric token ID arrays; it is{' '}
                <em>not</em> a logits hash. Exact logits hashes are compared only when both receipts provide{' '}
                <code>logits_sha256</code>. Tolerance is evaluated only when both logits arrays and a tolerance are
                present.
              </p>
              {compareResult.maxAbsDiff !== null ? (
                <p>
                  <strong>Logits tolerance check (display example only):</strong> <code>max |logit_diff| = {fmtFixed(compareResult.maxAbsDiff, 6)}</code>{' '}
                  {compare.tolerance !== undefined ? <>vs tolerance <code>{compare.tolerance}</code> → <strong>{compareResult.tolerancePass ? 'PASS (within tolerance)' : 'FAIL (outside tolerance)'} — display example</strong></> : <>· no tolerance value supplied → <strong>no pass/fail verdict</strong></>}.
                  {compareResult.logitsShaMatch !== null && <> Exact logits SHA-256: <strong>{compareResult.logitsShaMatch ? 'MATCH' : 'MISMATCH'}</strong>.</>}
                </p>
              ) : (
                <p>
                  <strong>Logits: not present in this receipt.</strong> Comparison is limited to a token-ID array
                  equality display example (plus any provided logits hash); tolerance is <strong>not applied</strong>.
                </p>
              )}
              {compare.modeNote && <p className="diag-mode-note">{compare.modeNote}</p>}
            </div>
            {visibleCompare.truncated && (
              <p className="diag-missing">
                Showing positions {visibleCompare.start + 1}–{visibleCompare.start + visibleCompare.rows.length} of {compareResult.rows.length}
                {compareResult.firstDivergence !== null ? ` (window centered around first divergence index ${compareResult.firstDivergence})` : ''}. Raw/imported token arrays remain intact.
              </p>
            )}
            <div className="diag-table-wrap diag-token-table-wrap">
              <table className="diag-table diag-token-table">
                <thead><tr><th>#</th><th>Reference token ID</th><th>Candidate token ID</th><th>Status</th></tr></thead>
                <tbody>
                  {visibleCompare.rows.map((row) => (
                    <tr key={row.index} className={`${row.status !== 'match' ? 'diag-row-diff' : ''} ${compareResult.firstDivergence === row.index ? 'diag-row-first-diff' : ''}`}>
                      <td className="mono">{row.index}</td>
                      <td className="mono">{row.reference ?? '—'}</td>
                      <td className="mono">{row.candidate ?? '—'}</td>
                      <td>
                        <span className={`diag-token-status ${row.status}`}>
                          {row.status === 'match' ? 'match' : row.status === 'diff' ? (compareResult.firstDivergence === row.index ? 'first divergence' : 'diff') : row.status}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {compare.referenceLogits && compare.candidateLogits && (
              <details className="diag-details" open={showLogits} onToggle={(e) => setShowLogits((e.currentTarget as HTMLDetailsElement).open)}>
                <summary>Per-position logits ({compare.referenceLogits.length} values each) — labeled tolerance data</summary>
                <div className="diag-table-wrap diag-token-table-wrap">
                  <table className="diag-table diag-token-table">
                    <thead><tr><th>#</th><th>Reference logit</th><th>Candidate logit</th><th>|diff|</th></tr></thead>
                    <tbody>
                      {compare.referenceLogits.slice(0, 64).map((v, i) => (
                        <tr key={`logit-${i}`}>
                          <td className="mono">{i}</td>
                          <td className="mono">{fmtFixed(v, 6)}</td>
                          <td className="mono">{fmtFixed(compare.candidateLogits?.[i], 6)}</td>
                          <td className="mono">{fmtFixed(Math.abs(v - (compare.candidateLogits?.[i] ?? v)), 6)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </details>
            )}
          </>
        ) : (
          <p className="diag-missing">
            <strong>No reference/candidate comparison in this receipt.</strong> Choose{' '}
            <em>Compare: exact tokens (public)</em> or <em>Compare: divergence + tolerance (synthetic)</em>, or import a
            <code> qwen4_fast.compare.v1 </code> JSON file with <code>reference.tokens</code> and{' '}
            <code>candidate.tokens</code> (optional <code>logits</code>, <code>logits_sha256</code>,{' '}
            <code>tolerance</code>).
          </p>
        )}
      </section>

      <section className="diag-card" aria-labelledby="diag-receipt-heading">
        <div className="diag-card-head">
          <div>
            <h2 id="diag-receipt-heading">Benchmark / trace receipt</h2>
            <p className="diag-sub">Read-only parsed view of a public-style receipt; only metric fields are rendered here, not prompt text.</p>
          </div>
          <span className="diag-badge muted">receipt</span>
        </div>
        {benchmark ? (
          <>
            <div className="diag-prov-grid">
              <div><span className="diag-k">Receipt schema</span><span className="diag-v mono">{benchmark.schema}</span></div>
              <div><span className="diag-k">Label</span><span className="diag-v mono">{dash(benchmark.label)}</span></div>
              <div><span className="diag-k">Model ID</span><span className="diag-v mono">{dash(benchmark.modelId)}</span></div>
              <div><span className="diag-k">Source / manifest SHA</span><span className="diag-v mono" title={benchmark.sourceSha}>{shortHash(benchmark.sourceSha)}</span></div>
              <div><span className="diag-k">Engine SHA-256</span><span className="diag-v mono" title={benchmark.engineSha256}>{shortHash(benchmark.engineSha256)}</span></div>
              <div><span className="diag-k">Model / PLE SHA-256</span><span className="diag-v mono" title={benchmark.modelSha256}>{shortHash(benchmark.modelSha256)} / {shortHash(benchmark.pleSha256)}</span></div>
            </div>
            {benchmark.deviceBanner && (
              <p className="diag-derived"><strong>Device banner from receipt:</strong> <code>{benchmark.deviceBanner}</code></p>
            )}
            {benchmark.fullLogits && (
              <div className="diag-subcard">
                <h3 className="diag-h3">Full-logits receipt fields</h3>
                <div className="diag-kv-grid">
                  <div><span className="diag-k">Shape / dtype</span><span className="diag-v mono">{dash(benchmark.fullLogits.rows)} rows × {fmtNum(benchmark.fullLogits.vocabulary, 0)} vocab · {dash(benchmark.fullLogits.dtype)}</span></div>
                  <div><span className="diag-k">Finite values</span><span className="diag-v mono">{fmtNum(benchmark.fullLogits.finiteValues, 0)}</span></div>
                  <div><span className="diag-k">Logits SHA-256</span><span className="diag-v mono" title={benchmark.fullLogits.sha256}>{dash(benchmark.fullLogits.sha256)}</span></div>
                  <div><span className="diag-k">Last argmax / pass</span><span className="diag-v mono">{dash(benchmark.fullLogits.lastArgmaxId)} · {benchmark.fullLogits.pass === undefined ? '—' : benchmark.fullLogits.pass ? 'pass' : 'fail'}</span></div>
                </div>
              </div>
            )}
            {benchmark.performance && benchmark.performance.length > 0 && (
              <>
                <h3 className="diag-h3">Recorded summary</h3>
                <div className="diag-table-wrap">
                  <table className="diag-table">
                    <thead><tr><th>Cell</th><th>Reported medians</th></tr></thead>
                    <tbody>
                      {benchmark.performance.map((p) => (
                        <tr key={p.label}><td className="mono">{p.label}</td><td>{p.values.join(' · ')}</td></tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            )}
            {benchmark.rows.length > 0 && (
              <>
                <h3 className="diag-h3">Request rows ({benchmark.rows.length}{benchmark.rows.length >= 200 ? ' shown, capped' : ''})</h3>
                <div className="diag-table-wrap">
                  <table className="diag-table">
                    <thead>
                      <tr><th>ID</th><th>Phase</th><th>Prompt</th><th>Comp</th><th>TTFT s</th><th>Total s</th><th>Prefill tok/s</th><th>Decode tok/s</th><th>Accept</th><th>GPU MiB</th><th>Status</th></tr>
                    </thead>
                    <tbody>
                      {benchmark.rows.map((r, i) => (
                        <tr key={`${r.id}-${i}`}>
                          <td className="mono">{r.id}</td>
                          <td>{dash(r.phase)}</td>
                          <td className="mono">{r.promptTokens !== undefined ? fmtNum(r.promptTokens, 0) : '—'}</td>
                          <td className="mono">{r.completionTokens !== undefined ? fmtNum(r.completionTokens, 0) : '—'}</td>
                          <td className="mono">{fmtFixed(r.ttftS, 4)}</td>
                          <td className="mono">{fmtFixed(r.totalS, 4)}</td>
                          <td className="mono">{r.prefillTps !== undefined ? fmtNum(r.prefillTps, 1) : '—'}</td>
                          <td className="mono">{r.decodeTps !== undefined ? fmtNum(r.decodeTps, 1) : '—'}</td>
                          <td className="mono">{r.avgAccept !== undefined ? fmtFixed(r.avgAccept, 2) : '—'}</td>
                          <td className="mono">{r.gpuMemMib !== undefined ? fmtNum(r.gpuMemMib, 0) : '—'}</td>
                          <td>{dash(r.status)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            )}
            {benchmark.parameters && (
              <details className="diag-details">
                <summary>Receipt parameters (metadata only)</summary>
                <div className="diag-param-grid">
                  {Object.entries(benchmark.parameters).map(([k, v]) => (
                    <div key={k}><span className="diag-k">{k}</span><span className="diag-v mono">{typeof v === 'string' || typeof v === 'number' || typeof v === 'boolean' ? String(v) : JSON.stringify(v)}</span></div>
                  ))}
                </div>
              </details>
            )}
          </>
        ) : (
          <p className="diag-missing">
            <strong>No benchmark receipt in this source.</strong> Choose a Benchmark/SM75/Log fixture or import a
            supported benchmark JSON (standard_v1, a2a_16prompt, SM75 S1 receipt) or log; the prototype validates the
            schema and renders only explicit fields plus raw export.
          </p>
        )}
      </section>

      <section className="diag-card" aria-labelledby="diag-coverage-heading">
        <div className="diag-card-head">
          <div>
            <h2 id="diag-coverage-heading">Instrumentation coverage</h2>
            <p className="diag-sub">What existing engine/serve.py/benchmark files already emit vs what is missing for live wiring.</p>
          </div>
          <span className="diag-badge muted">backend boundaries</span>
        </div>
        <div className="diag-table-wrap">
          <table className="diag-table diag-coverage-table">
            <thead><tr><th>Requirement</th><th>Already emitted</th><th>Prototype status</th><th>Missing for live UI</th></tr></thead>
            <tbody>
              <tr>
                <td>Model / build / quant / mode / context / placement / request ID</td>
                <td><code>/health</code> and <code>/v1/telemetry</code> (model, backend, track, mode, max_seq, GPU/VRAM); chat response <code>id</code>; S1 receipts (source/engine/model hashes, params, GPU banner)</td>
                <td>Rendered from fixtures / imported receipts; placement rows only if receipt supplies <code>placement[]</code></td>
                <td>Per-rank/layer placement is not in <code>/v1/telemetry</code>; live request-ID history is not exposed (only last request counters/rates)</td>
              </tr>
              <tr>
                <td>Prefill/decode/TTFT</td>
                <td><code>timings</code> in chat responses; <code>last_*</code> telemetry; <code>[gen]</code> logs; benchmark records (<code>ttft_s</code>, <code>server_timings</code>); chat UI client-side TTFT</td>
                <td>Rendered; derived ms/token and cross-check are labeled derived</td>
                <td>Server-side per-request TTFT field is absent; chat_ui measures client TTFT only</td>
              </tr>
              <tr>
                <td>Per-token timings</td>
                <td>Token IDs/text stream over SSE; benchmark run arrays (<code>generated_ids</code>); trace schema <code>tokens[].t_ms</code> supported by prototype</td>
                <td>Rendered when a trace/import supplies <code>tokens[]</code>; otherwise explicit missing-state</td>
                <td><code>/v1/chat/completions</code> does not attach server timestamps per token; no token-timing endpoint</td>
              </tr>
              <tr>
                <td>CPU / GPU / layer / copy / kernel timeline</td>
                <td>Opt-in engine diagnostics: <code>[PROFILE]</code>, <code>PFEVENT</code>, <code>Q4SM_PP2_OVERLAP_TRACE</code>, <code>Q4SM_SM75_TRACE_VERIFY</code>; prototype parses log lines and <code>qwen4_fast.trace.v1</code></td>
                <td>Rendered from synthetic trace fixture / imported trace/log; not fetched live</td>
                <td>No live HTTP endpoint or always-on telemetry for per-layer/kernel/copy trace; opt-in traces are CLI/env-local</td>
              </tr>
              <tr>
                <td>Reference vs candidate token IDs / first divergence</td>
                <td>Public receipts contain token IDs and repeatability flags (<code>s1-nospec</code>, <code>s1-extra</code>); prototype <code>qwen4_fast.compare.v1</code> import</td>
                <td>Works from exact token arrays; first divergence and side-by-side rows rendered</td>
                <td>serve.py API streams text deltas, not token-ID arrays; no live compare endpoint</td>
              </tr>
              <tr>
                <td>Exact logits / hash / tolerance</td>
                <td>Offline <code>--dump-logits</code> / S1 receipt <code>full_logits.sha256</code>; prototype supports <code>logits</code>, <code>logits_sha256</code>, <code>tolerance</code> with explicit labels</td>
                <td>Hash/tolerance badges and logits diff rendered only when data is present; token-only mode labeled</td>
                <td>serve.py exposes no logits endpoint; tolerance requires an explicit tolerance policy and paired logits</td>
              </tr>
              <tr>
                <td>Receipt import / provenance / raw export</td>
                <td>Public benchmark JSONs and engine logs in repository; browser file input</td>
                <td>Local browser byte read (<code>arrayBuffer()</code>), original-byte SHA-256, schema validation, byte-exact raw download; no network client in this offline preview; no arbitrary path reads</td>
                <td>Optional future: user-approved localhost connector to <code>/v1/telemetry</code> and saved receipt library</td>
              </tr>
            </tbody>
          </table>
        </div>
        <p className="diag-missing">
          <strong>Safety boundary:</strong> this workspace makes no network request, has no shell/command execution, does
          not follow file paths or URLs, and does not change engine/serve defaults. Live integration is intentionally
          left for a separately reviewed change with explicit user opt-in and a frozen endpoint schema.
        </p>
      </section>

      <section className="diag-card" aria-labelledby="diag-raw-heading">
        <div className="diag-card-head">
          <div>
            <h2 id="diag-raw-heading">Raw receipt &amp; export</h2>
            <p className="diag-sub">Original bytes/text are kept in this browser tab&apos;s memory only, collapsed by default, and may contain prompt text if your imported file does. SHA-256 and download use the original bytes, not re-encoded text.</p>
          </div>
          <div className="diag-raw-actions">
            <button type="button" className="btn btn-ghost" onClick={() => setShowRaw((v) => !v)}>
              {showRaw ? 'Hide raw text' : 'Show raw text'}
            </button>
            <CopyButton text={source.rawText} label="Copy raw" />
            <button type="button" className="btn btn-primary" onClick={downloadRaw}>
              Download raw
            </button>
          </div>
        </div>
        <div className="diag-prov-grid">
          <div><span className="diag-k">Filename / source</span><span className="diag-v mono">{dash(source.filename ?? source.label)}</span></div>
          <div><span className="diag-k">Bytes</span><span className="diag-v mono">{source.byteLength.toLocaleString('en-US')} ({formatBytes(source.byteLength)})</span></div>
          <div><span className="diag-k">Raw SHA-256 (original bytes)</span><span className="diag-v mono">{rawSha ?? 'hashing unavailable'}</span></div>
          <div><span className="diag-k">Raw format</span><span className="diag-v mono">{(source.rawText.startsWith('\uFEFF') ? source.rawText.slice(1) : source.rawText).trim().startsWith('{') || (source.rawText.startsWith('\uFEFF') ? source.rawText.slice(1) : source.rawText).trim().startsWith('[') ? 'JSON' : 'plain text / log'}{source.rawText.startsWith('\uFEFF') ? ' · UTF-8 BOM preserved in bytes' : ''}</span></div>
        </div>
        {showRaw ? (
          <pre className="diag-raw-pre" tabIndex={0} aria-label="Raw receipt text">{source.rawText}</pre>
        ) : (
          <p className="diag-derived">Raw text hidden. Use <em>Show raw text</em> or <em>Download raw</em>; export is a client-side download of the original bytes only.</p>
        )}
      </section>
    </div>
  );
}
