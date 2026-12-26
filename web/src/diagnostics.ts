// Frontend-only diagnostics parsing and comparison logic.
// No network access, no file-system access, no shell execution, no eval.

export type DataOrigin = 'offline-fixture' | 'imported-file';

export interface ProvenanceInfo {
  live: false;
  kind?: string;
  source_file?: string;
  source_sha256?: string;
  notes: string[];
}

export interface PlacementRow {
  rank: string;
  device?: string;
  layers?: string;
  role?: string;
  note?: string;
}

export type TimelineKind = 'cpu' | 'gpu' | 'copy' | 'kernel' | 'profile' | 'other';

export interface TimelineEvent {
  startMs: number;
  endMs: number;
  track: string;
  label: string;
  kind: TimelineKind;
}

export interface TokenEvent {
  index: number;
  id: number;
  tMs: number;
  phase?: string;
}

export interface RunMetadata {
  requestId?: string;
  model?: string;
  backend?: string;
  track?: string;
  quantization?: string;
  mode?: string;
  maxSeq?: number;
  samplingEnabled?: boolean;
  defaultTemp?: number;
  defaultTopP?: number;
  defaultTopK?: number;
  defaultReasoningEffort?: string;
  pid?: number;
  uptimeSec?: number;
  gpuName?: string;
  vramUsedMb?: number;
  vramTotalMb?: number;
  gpuUtilPct?: number;
  gpuTempC?: number;
  memoryType?: string;
  build?: string;
  sourceSha?: string;
  engineSha256?: string;
  modelSha256?: string;
  pleSha256?: string;
  status?: string;
  utc?: string;
}

export interface TimingSummary {
  prefillTps?: number;
  decodeTps?: number;
  ttftMs?: number;
  totalSec?: number;
  promptTokens?: number;
  completionTokens?: number;
  avgAccept?: number;
  finishReason?: string;
}

export interface BenchmarkRow {
  id: string;
  phase?: string;
  promptTokens?: number;
  completionTokens?: number;
  ttftS?: number;
  totalS?: number;
  prefillTps?: number;
  decodeTps?: number;
  avgAccept?: number;
  gpuMemMib?: number;
  status?: string;
}

export interface BenchmarkReceipt {
  schema: string;
  label?: string;
  modelId?: string;
  performance?: { label: string; values: string[] }[];
  rows: BenchmarkRow[];
  fullLogits?: {
    rows?: number;
    vocabulary?: number;
    dtype?: string;
    sha256?: string;
    finiteValues?: number;
    lastArgmaxId?: number;
    pass?: boolean;
  };
  sourceSha?: string;
  engineSha256?: string;
  modelSha256?: string;
  pleSha256?: string;
  parameters?: Record<string, unknown>;
  deviceBanner?: string;
}

export interface CompareTokenRow {
  index: number;
  reference?: number;
  candidate?: number;
  status: 'match' | 'diff' | 'missing-ref' | 'missing-cand';
}

export interface CompareData {
  label?: string;
  referenceLabel: string;
  candidateLabel: string;
  referenceTokens: number[];
  candidateTokens: number[];
  referenceLogits?: number[];
  candidateLogits?: number[];
  tolerance?: number;
  referenceLogitsSha256?: string;
  candidateLogitsSha256?: string;
  modeNote?: string;
  provenanceNotes?: string[];
}

export interface CompareResult {
  rows: CompareTokenRow[];
  firstDivergence: number | null;
  differingIndices: number[];
  commonPrefixLength: number;
  lengthMismatch: boolean;
  maxAbsDiff: number | null;
  tolerancePass: boolean | null;
  logitsShaMatch: boolean | null;
  mode: 'tokens-only' | 'tolerance' | 'logits-hash' | 'tolerance+hash';
  exactTokenMatch: boolean;
}

export interface LogEntry {
  line: number;
  kind: 'request' | 'profile' | 'pfevent' | 'other';
  label: string;
  values: string[];
}

// Duration-only log observations. These have NO start/end timestamps and must
// never be converted into a chronological timeline.
export interface LogAggregate {
  line: number;
  kind: 'profile' | 'pfevent';
  label: string;
  components: { name: string; valueMs: number }[];
  tokens?: number;
}

export interface SectionSources {
  run?: string;
  timeline?: string;
  compare?: string;
  receipt?: string;
}

export type RawBytes = Uint8Array<ArrayBuffer>;

export interface DiagnosedSource {
  origin: DataOrigin;
  label: string;
  schema: string;
  live: false;
  filename?: string;
  rawText: string;
  rawBytes: RawBytes;
  byteLength: number;
  provenance: ProvenanceInfo;
  metadata: RunMetadata;
  timing: TimingSummary;
  placement: PlacementRow[];
  timeline: TimelineEvent[];
  tokens: TokenEvent[];
  compare?: CompareData;
  compareResult?: CompareResult;
  benchmark?: BenchmarkReceipt;
  logEntries?: LogEntry[];
  logAggregates?: LogAggregate[];
  warnings: string[];
  sectionSources: SectionSources;
}

const MAX_TEXT_BYTES = 2 * 1024 * 1024;
const MAX_TOKEN_COUNT = 4096;
const MAX_TIMELINE_EVENTS = 512;
const MAX_TABLE_ROWS = 200;
const MAX_TIMELINE_MS = 1e12;
const MAX_LOG_COUNT = 1_000_000_000;
const STRICT_DECIMAL_RE = /^\d+(?:\.\d+)?$/;
const STRICT_INT_RE = /^\d+$/;

function parseStrictLogNumber(token: string, field: string, line: number): number {
  if (!STRICT_DECIMAL_RE.test(token)) {
    throw new Error(`log line ${line}: malformed numeric token ${field}=${JSON.stringify(token)}`);
  }
  const value = Number(token);
  if (!Number.isFinite(value) || value < 0 || value > MAX_TIMELINE_MS) {
    throw new Error(`log line ${line}: ${field} must be finite non-negative and <= ${MAX_TIMELINE_MS}`);
  }
  return value;
}

function parseStrictLogInt(token: string, field: string, line: number): number {
  if (!STRICT_INT_RE.test(token)) {
    throw new Error(`log line ${line}: malformed integer token ${field}=${JSON.stringify(token)}`);
  }
  const value = Number(token);
  if (!Number.isSafeInteger(value) || value < 0 || value > MAX_LOG_COUNT) {
    throw new Error(`log line ${line}: ${field} must be a non-negative safe integer <= ${MAX_LOG_COUNT}`);
  }
  return value;
}

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

function finiteNumber(v: unknown): number | undefined {
  return typeof v === 'number' && Number.isFinite(v) ? v : undefined;
}

function nonnegNumber(v: unknown): number | undefined {
  const n = finiteNumber(v);
  return n !== undefined && n >= 0 ? n : undefined;
}

function positiveNumber(v: unknown): number | undefined {
  const n = finiteNumber(v);
  return n !== undefined && n > 0 ? n : undefined;
}

function nonemptyString(v: unknown): string | undefined {
  return typeof v === 'string' && v.trim() ? v.trim() : undefined;
}

function boolValue(v: unknown): boolean | undefined {
  return typeof v === 'boolean' ? v : undefined;
}

function textLines(v: unknown): string[] {
  if (!Array.isArray(v)) return [];
  const out: string[] = [];
  for (const x of v) {
    if (typeof x === 'string' && x.trim()) out.push(x.trim());
    else if (Array.isArray(x)) {
      for (const y of x) if (typeof y === 'string' && y.trim()) out.push(y.trim());
    }
  }
  return out;
}

function parseTokens(v: unknown, field: string): number[] {
  if (!Array.isArray(v)) throw new Error(`${field} must be an array of token IDs`);
  if (v.length === 0) throw new Error(`${field} must not be empty`);
  if (v.length > MAX_TOKEN_COUNT) throw new Error(`${field} exceeds limit of ${MAX_TOKEN_COUNT} token IDs`);
  return v.map((x, i) => {
    if (typeof x !== 'number' || !Number.isInteger(x) || x < 0 || x > 1_000_000_000) {
      throw new Error(`${field}[${i}] must be a non-negative integer token ID`);
    }
    return x;
  });
}

function parseLogits(v: unknown, field: string, expectedLength: number): number[] | undefined {
  if (v === undefined || v === null) return undefined;
  if (!Array.isArray(v)) throw new Error(`${field} must be an array of finite numbers`);
  if (v.length !== expectedLength) throw new Error(`${field} length (${v.length}) must equal token count (${expectedLength})`);
  if (v.length > MAX_TOKEN_COUNT) throw new Error(`${field} exceeds limit of ${MAX_TOKEN_COUNT}`);
  return v.map((x, i) => {
    if (typeof x !== 'number' || !Number.isFinite(x)) throw new Error(`${field}[${i}] must be a finite number`);
    return x;
  });
}

function parseShaField(v: unknown, field: string): string | undefined {
  if (v === undefined || v === null) return undefined;
  if (typeof v !== 'string' || !/^[0-9a-fA-F]{64}$/.test(v)) throw new Error(`${field} must be a 64-character hex SHA-256 string`);
  return v.toLowerCase();
}

export function compareTokens(reference: number[], candidate: number[]): CompareTokenRow[] {
  const max = Math.max(reference.length, candidate.length);
  const rows: CompareTokenRow[] = [];
  for (let i = 0; i < max; i += 1) {
    const r = i < reference.length ? reference[i] : undefined;
    const c = i < candidate.length ? candidate[i] : undefined;
    let status: CompareTokenRow['status'];
    if (r === undefined) status = 'missing-ref';
    else if (c === undefined) status = 'missing-cand';
    else status = r === c ? 'match' : 'diff';
    rows.push({ index: i, reference: r, candidate: c, status });
  }
  return rows;
}

export function computeCompare(data: Pick<CompareData, 'referenceTokens' | 'candidateTokens' | 'referenceLogits' | 'candidateLogits' | 'tolerance' | 'referenceLogitsSha256' | 'candidateLogitsSha256'>): CompareResult {
  const rows = compareTokens(data.referenceTokens, data.candidateTokens);
  const differingIndices = rows.filter((r) => r.status !== 'match').map((r) => r.index);
  const maxLen = rows.length;
  let commonPrefixLength = 0;
  while (commonPrefixLength < maxLen && rows[commonPrefixLength].status === 'match') commonPrefixLength += 1;
  const firstDivergence = differingIndices.length > 0 ? differingIndices[0] : null;
  const lengthMismatch = data.referenceTokens.length !== data.candidateTokens.length;
  let maxAbsDiff: number | null = null;
  if (data.referenceLogits && data.candidateLogits && data.referenceLogits.length === data.candidateLogits.length) {
    maxAbsDiff = 0;
    for (let i = 0; i < data.referenceLogits.length; i += 1) {
      const d = Math.abs(data.referenceLogits[i] - data.candidateLogits[i]);
      if (d > maxAbsDiff) maxAbsDiff = d;
    }
  }
  const tolerance = nonnegNumber(data.tolerance);
  const tolerancePass = maxAbsDiff !== null && tolerance !== undefined ? maxAbsDiff <= tolerance : null;
  const logitsShaMatch = data.referenceLogitsSha256 && data.candidateLogitsSha256
    ? data.referenceLogitsSha256.toLowerCase() === data.candidateLogitsSha256.toLowerCase()
    : null;
  let mode: CompareResult['mode'] = 'tokens-only';
  if (tolerancePass !== null) mode = logitsShaMatch !== null ? 'tolerance+hash' : 'tolerance';
  else if (logitsShaMatch !== null) mode = 'logits-hash';
  return {
    rows,
    firstDivergence,
    differingIndices,
    commonPrefixLength,
    lengthMismatch,
    maxAbsDiff,
    tolerancePass,
    logitsShaMatch,
    mode,
    exactTokenMatch: differingIndices.length === 0 && !lengthMismatch,
  };
}

function parseCompareObject(obj: Record<string, unknown>, fallbackLabel?: string): { data: CompareData; result: CompareResult; warnings: string[]; provenance: ProvenanceInfo; label: string } {
  if (obj.schema !== 'qwen4_fast.compare.v1') throw new Error('compare receipt must declare schema "qwen4_fast.compare.v1"');
  if (!isRecord(obj.reference) || !isRecord(obj.candidate)) throw new Error('compare receipt requires reference and candidate objects');
  const referenceTokens = parseTokens(obj.reference.tokens, 'reference.tokens');
  const candidateTokens = parseTokens(obj.candidate.tokens, 'candidate.tokens');
  const referenceLogits = parseLogits(obj.reference.logits, 'reference.logits', referenceTokens.length);
  const candidateLogits = parseLogits(obj.candidate.logits, 'candidate.logits', candidateTokens.length);
  const referenceLogitsSha256 = parseShaField(obj.reference.logits_sha256, 'reference.logits_sha256');
  const candidateLogitsSha256 = parseShaField(obj.candidate.logits_sha256, 'candidate.logits_sha256');
  let tolerance: number | undefined;
  if (obj.tolerance !== undefined && obj.tolerance !== null) {
    tolerance = nonnegNumber(obj.tolerance);
    if (tolerance === undefined) throw new Error('tolerance must be a non-negative number');
  }
  if ((referenceLogits && !candidateLogits) || (!referenceLogits && candidateLogits)) {
    throw new Error('both reference.logits and candidate.logits are required for tolerance comparison');
  }
  if (referenceLogits && candidateLogits && tolerance === undefined && !referenceLogitsSha256 && !candidateLogitsSha256) {
    // valid, but note that tolerance comparison is unavailable
  }
  const data: CompareData = {
    label: nonemptyString(obj.label) ?? fallbackLabel,
    referenceLabel: nonemptyString(obj.reference.label) ?? 'reference',
    candidateLabel: nonemptyString(obj.candidate.label) ?? 'candidate',
    referenceTokens,
    candidateTokens,
    referenceLogits,
    candidateLogits,
    tolerance,
    referenceLogitsSha256,
    candidateLogitsSha256,
    modeNote: nonemptyString(obj.mode_note),
    provenanceNotes: textLines(isRecord(obj.provenance) ? obj.provenance.notes : undefined),
  };
  const result = computeCompare(data);
  const warnings: string[] = [];
  if (result.mode === 'tokens-only') warnings.push('No logits or logits hashes are present in this receipt: only token-ID arrays are compared as a display example (not run-exactness proof); tolerance is not applied.');
  if (data.referenceLogitsSha256 && !data.candidateLogitsSha256 || !data.referenceLogitsSha256 && data.candidateLogitsSha256) {
    warnings.push('Only one side has a logits_sha256 field; exact logits-hash comparison is not available.');
  }
  if (tolerance !== undefined && !referenceLogits) warnings.push('Tolerance is present but logits arrays are absent; tolerance was not evaluated.');
  if (referenceLogits && tolerance === undefined) warnings.push('Logits are present without a tolerance or logits_sha256; max |diff| is shown without a pass/fail tolerance verdict.');
  const provenance = parseProvenance(obj, fallbackLabel);
  return { data, result, warnings, provenance, label: nonemptyString(obj.label) ?? fallbackLabel ?? 'compare receipt' };
}

function parseProvenance(obj: Record<string, unknown>, fallbackLabel?: string): ProvenanceInfo {
  const raw = isRecord(obj.provenance) ? obj.provenance : {};
  const notes = textLines(raw.notes);
  const prov: ProvenanceInfo = {
    live: false,
    kind: nonemptyString(raw.kind) ?? 'imported-or-fixture',
    notes: notes.length > 0 ? notes : [`Offline/local receipt: ${fallbackLabel ?? 'no additional provenance notes in file.'}`],
  };
  const sf = nonemptyString(raw.source_file);
  if (sf) prov.source_file = sf;
  const sh = nonemptyString(raw.source_sha256);
  if (sh) prov.source_sha256 = sh;
  else if (typeof raw.source_sha256 === 'string' && /^[0-9a-fA-F]{64}$/.test(raw.source_sha256)) prov.source_sha256 = raw.source_sha256.toLowerCase();
  return prov;
}

function parsePlacement(v: unknown): PlacementRow[] {
  if (!Array.isArray(v)) return [];
  return v.slice(0, 64).filter(isRecord).map((p, i) => ({
    rank: nonemptyString(p.rank) ?? `rank ${i}`,
    device: nonemptyString(p.device),
    layers: nonemptyString(p.layers),
    role: nonemptyString(p.role),
    note: nonemptyString(p.note),
  }));
}

function parseTimeline(v: unknown): TimelineEvent[] {
  if (!Array.isArray(v)) return [];
  if (v.length > MAX_TIMELINE_EVENTS) throw new Error(`timeline exceeds ${MAX_TIMELINE_EVENTS} events`);
  return v.map((e, i) => {
    if (!isRecord(e)) throw new Error(`timeline[${i}] must be an object`);
    const startMs = nonnegNumber(e.start_ms);
    const endMs = nonnegNumber(e.end_ms);
    if (startMs === undefined || endMs === undefined || startMs > MAX_TIMELINE_MS || endMs > MAX_TIMELINE_MS || endMs < startMs) {
      throw new Error(`timeline[${i}] needs finite 0 <= start_ms <= end_ms <= ${MAX_TIMELINE_MS}`);
    }
    const kindRaw = nonemptyString(e.kind) ?? 'other';
    const kind: TimelineKind = ['cpu', 'gpu', 'copy', 'kernel', 'profile', 'other'].includes(kindRaw) ? (kindRaw as TimelineKind) : 'other';
    return {
      startMs,
      endMs,
      track: nonemptyString(e.track) ?? 'timeline',
      label: nonemptyString(e.label) ?? `event ${i + 1}`,
      kind,
    };
  });
}

function parseTokenEvents(v: unknown): TokenEvent[] {
  if (!Array.isArray(v)) return [];
  if (v.length > MAX_TOKEN_COUNT) throw new Error(`tokens timeline exceeds ${MAX_TOKEN_COUNT} entries`);
  return v.map((e, i) => {
    if (!isRecord(e)) throw new Error(`tokens[${i}] must be an object`);
    const id = e.id;
    const tMs = nonnegNumber(e.t_ms);
    if (typeof id !== 'number' || !Number.isInteger(id) || id < 0 || id > MAX_LOG_COUNT || tMs === undefined || tMs > MAX_TIMELINE_MS) {
      throw new Error(`tokens[${i}] needs integer id 0..${MAX_LOG_COUNT} and finite 0 <= t_ms <= ${MAX_TIMELINE_MS}`);
    }
    return {
      index: nonnegNumber(e.index) !== undefined && Number.isInteger(e.index) ? (e.index as number) : i,
      id,
      tMs,
      phase: nonemptyString(e.phase),
    };
  });
}

function parseTimingRecord(v: unknown): TimingSummary {
  if (!isRecord(v)) return {};
  const t: TimingSummary = {
    prefillTps: positiveNumber(v.prefill_tps ?? v.prefill_tokens_per_second ?? v.prefillTps),
    decodeTps: positiveNumber(v.decode_tps ?? v.decode_tokens_per_second ?? v.decodeTps),
    ttftMs: nonnegNumber(v.ttft_ms ?? v.ttftMs),
    totalSec: nonnegNumber(v.total_sec ?? v.total_s ?? v.totalSec),
    promptTokens: nonnegNumber(v.prompt_tokens ?? v.promptTokens),
    completionTokens: nonnegNumber(v.completion_tokens ?? v.completionTokens),
    avgAccept: positiveNumber(v.spec_avg_accept ?? v.avg_accept ?? v.avgAccept),
    finishReason: nonemptyString(v.finish_reason ?? v.finishReason),
  };
  if (t.ttftMs === undefined && nonnegNumber(v.ttft_s) !== undefined) t.ttftMs = (v.ttft_s as number) * 1000;
  return t;
}

function parseServeTelemetry(obj: Record<string, unknown>, meta: RunMetadata, timing: TimingSummary): void {
  meta.model = nonemptyString(obj.model) ?? meta.model;
  meta.backend = nonemptyString(obj.backend) ?? meta.backend;
  meta.track = nonemptyString(obj.track) ?? meta.track;
  meta.mode = nonemptyString(obj.mode) ?? meta.mode;
  meta.maxSeq = nonnegNumber(obj.max_seq) ?? meta.maxSeq;
  meta.samplingEnabled = boolValue(obj.sampling_enabled) ?? meta.samplingEnabled;
  meta.defaultTemp = finiteNumber(obj.default_temp) ?? meta.defaultTemp;
  meta.defaultTopP = finiteNumber(obj.default_top_p) ?? meta.defaultTopP;
  meta.defaultTopK = finiteNumber(obj.default_top_k) ?? meta.defaultTopK;
  meta.defaultReasoningEffort = nonemptyString(obj.default_reasoning_effort) ?? meta.defaultReasoningEffort;
  meta.pid = nonnegNumber(obj.pid) ?? meta.pid;
  meta.uptimeSec = nonnegNumber(obj.uptime_sec) ?? meta.uptimeSec;
  meta.gpuName = nonemptyString(obj.gpu_name) ?? meta.gpuName;
  meta.vramUsedMb = nonnegNumber(obj.vram_used_mb ?? obj.gpu_vram_used_mb) ?? meta.vramUsedMb;
  meta.vramTotalMb = nonnegNumber(obj.vram_total_mb ?? obj.gpu_vram_total_mb) ?? meta.vramTotalMb;
  meta.gpuUtilPct = nonnegNumber(obj.gpu_util_pct) ?? meta.gpuUtilPct;
  meta.gpuTempC = nonnegNumber(obj.gpu_temp_c) ?? meta.gpuTempC;
  meta.memoryType = nonemptyString(obj.memory_type) ?? meta.memoryType;
  timing.prefillTps = positiveNumber(obj.last_prefill_tps) ?? timing.prefillTps;
  timing.decodeTps = positiveNumber(obj.last_decode_tps) ?? timing.decodeTps;
  timing.promptTokens = nonnegNumber(obj.last_prompt_tokens) ?? timing.promptTokens;
  timing.completionTokens = nonnegNumber(obj.last_completion_tokens) ?? timing.completionTokens;
  timing.avgAccept = positiveNumber(obj.last_avg_accept) ?? timing.avgAccept;
  timing.finishReason = nonemptyString(obj.last_finish_reason) ?? timing.finishReason;
}

function parseChatResponse(obj: Record<string, unknown>, meta: RunMetadata, timing: TimingSummary): void {
  meta.requestId = nonemptyString(obj.id) ?? meta.requestId;
  meta.model = nonemptyString(obj.model) ?? meta.model;
  if (isRecord(obj.timings)) {
    const t = parseTimingRecord(obj.timings);
    timing.prefillTps = t.prefillTps ?? timing.prefillTps;
    timing.decodeTps = t.decodeTps ?? timing.decodeTps;
    timing.promptTokens = t.promptTokens ?? timing.promptTokens;
    timing.completionTokens = t.completionTokens ?? timing.completionTokens;
    timing.avgAccept = t.avgAccept ?? timing.avgAccept;
  }
  if (isRecord(obj.usage)) {
    timing.promptTokens = nonnegNumber(obj.usage.prompt_tokens) ?? timing.promptTokens;
    timing.completionTokens = nonnegNumber(obj.usage.completion_tokens) ?? timing.completionTokens;
  }
  if (Array.isArray(obj.choices)) {
    const first = obj.choices.find(isRecord);
    if (first) timing.finishReason = nonemptyString(first.finish_reason) ?? timing.finishReason;
  }
}

function parseObservedTiming(obj: unknown, timing: TimingSummary): void {
  if (!isRecord(obj)) return;
  timing.ttftMs = nonnegNumber(obj.ttft_ms) ?? timing.ttftMs;
  timing.totalSec = nonnegNumber(obj.total_sec) ?? timing.totalSec;
}

function parseTraceObject(obj: Record<string, unknown>, label?: string): {
  metadata: RunMetadata;
  timing: TimingSummary;
  placement: PlacementRow[];
  timeline: TimelineEvent[];
  tokens: TokenEvent[];
  provenance: ProvenanceInfo;
  label: string;
} {
  if (obj.schema !== 'qwen4_fast.trace.v1') throw new Error('trace receipt must declare schema "qwen4_fast.trace.v1"');
  const metaIn = isRecord(obj.metadata) ? obj.metadata : {};
  const meta: RunMetadata = {
    requestId: nonemptyString(metaIn.request_id),
    model: nonemptyString(metaIn.model),
    backend: nonemptyString(metaIn.backend),
    track: nonemptyString(metaIn.track),
    quantization: nonemptyString(metaIn.quantization),
    mode: nonemptyString(metaIn.mode),
    maxSeq: nonnegNumber(metaIn.max_seq),
    samplingEnabled: boolValue(metaIn.sampling_enabled),
    defaultReasoningEffort: nonemptyString(metaIn.default_reasoning_effort),
    build: nonemptyString(metaIn.build),
    gpuName: nonemptyString(metaIn.gpu_name),
    vramUsedMb: nonnegNumber(metaIn.vram_used_mb),
    vramTotalMb: nonnegNumber(metaIn.vram_total_mb),
  };
  const timing = parseTimingRecord(obj.timing);
  if (timing.ttftMs === undefined && nonnegNumber(obj.ttft_ms) !== undefined) timing.ttftMs = obj.ttft_ms as number;
  return {
    metadata: meta,
    timing,
    placement: parsePlacement(obj.placement),
    timeline: parseTimeline(obj.timeline),
    tokens: parseTokenEvents(obj.tokens),
    provenance: parseProvenance(obj, label),
    label: nonemptyString(obj.label) ?? label ?? 'trace receipt',
  };
}

function normalizeBenchmarkRow(r: Record<string, unknown>, index: number): BenchmarkRow {
  const server = isRecord(r.server_timings) ? r.server_timings : {};
  const status = nonemptyString(r.status ?? r.finish_reason) ?? (r.repeat_matches === true ? 'repeat_matches=true' : undefined);
  return {
    id: nonemptyString(r.id ?? r.case_id ?? r.name) ?? `row-${index + 1}`,
    phase: nonemptyString(r.phase),
    promptTokens: nonnegNumber(r.prompt_tokens ?? r.promptTokens),
    completionTokens: nonnegNumber(r.completion_tokens ?? r.generated_tokens ?? r.completionTokens),
    ttftS: nonnegNumber(r.ttft_s ?? r.observed_ttft_s ?? r.ttftS),
    totalS: nonnegNumber(r.total_s ?? r.totalS),
    prefillTps: positiveNumber(server.prefill_tokens_per_second ?? r.prefill_tps ?? r.prefill_tok_s ?? r.engine_prompt_tps ?? r.prefillTps),
    decodeTps: positiveNumber(server.decode_tokens_per_second ?? r.decode_tps ?? r.decode_tok_s ?? r.engine_decode_tps ?? r.decodeTps),
    avgAccept: positiveNumber(server.spec_avg_accept ?? r.avg_accept ?? r.avgAccept),
    gpuMemMib: nonnegNumber(r.gpu_mem_mib ?? r.gpuMemMib),
    status,
  };
}

function parseBenchmarkReceipt(obj: Record<string, unknown>, label?: string): { benchmark: BenchmarkReceipt; metadata: RunMetadata; timing: TimingSummary; warnings: string[] } | null {
  const schema = typeof obj.schema === 'string' ? obj.schema.trim() : typeof obj.schema === 'number' ? String(obj.schema) : undefined;
  const isStandard = typeof schema === 'string' && schema.startsWith('qwen4_fast.standard_v1');
  const isA2A = typeof schema === 'string' && schema.startsWith('qwen4_fast.a2a_16prompt');
  const isS1 = obj.stage === 'S1' || Array.isArray(obj.runs) || Array.isArray(obj.engine_banners);
  const isGenericReceipt = typeof schema === 'string' && (schema.startsWith('qwen4_fast.') || schema === '1' || Boolean(obj.task) || Boolean(obj.device) || Boolean(obj.protocol));
  if (!isStandard && !isA2A && !isS1 && !isGenericReceipt) return null;
  const meta: RunMetadata = {};
  const timing: TimingSummary = {};
  const warnings: string[] = [];
  let rowsRaw: unknown[] = [];
  if (Array.isArray(obj.records)) rowsRaw = obj.records;
  else if (Array.isArray(obj.results)) rowsRaw = obj.results;
  else if (Array.isArray(obj.runs)) rowsRaw = obj.runs;
  const rawRowCount = rowsRaw.length;
  const rows = rowsRaw.slice(0, MAX_TABLE_ROWS).filter(isRecord).map((r, i) => normalizeBenchmarkRow(r, i));
  const firstRow = rows[0];
  if (firstRow) {
    timing.prefillTps = firstRow.prefillTps;
    timing.decodeTps = firstRow.decodeTps;
    timing.ttftMs = firstRow.ttftS !== undefined ? firstRow.ttftS * 1000 : undefined;
    timing.totalSec = firstRow.totalS;
    timing.promptTokens = firstRow.promptTokens;
    timing.completionTokens = firstRow.completionTokens;
    timing.avgAccept = firstRow.avgAccept;
    timing.finishReason = firstRow.status;
  }
  let performance: BenchmarkReceipt['performance'];
  if (isRecord(obj.performance)) {
    performance = Object.entries(obj.performance).filter(([, v]) => isRecord(v)).map(([name, v]) => {
      const rec = v as Record<string, unknown>;
      const parts: string[] = [];
      if (nonnegNumber(rec.ttft_s_median) !== undefined) parts.push(`TTFT ${(rec.ttft_s_median as number).toFixed(3)} s`);
      if (nonnegNumber(rec.client_decode_tps_median) !== undefined) parts.push(`decode ${(rec.client_decode_tps_median as number).toFixed(1)} tok/s`);
      if (nonnegNumber(rec.engine_prompt_tps_median) !== undefined) parts.push(`prefill ${Math.round(rec.engine_prompt_tps_median as number).toLocaleString('en-US')} tok/s`);
      if (nonnegNumber(rec.total_s_median) !== undefined) parts.push(`total ${(rec.total_s_median as number).toFixed(3)} s`);
      return { label: name, values: parts };
    });
  } else if (isRecord(obj.summary) && isRecord(obj.summary.overall)) {
    const ov = obj.summary.overall;
    performance = [{
      label: 'overall',
      values: [
        `n ${nonnegNumber(ov.n) ?? '—'}`,
        `TTFT mean ${nonnegNumber(ov.ttft_mean_s) !== undefined ? (ov.ttft_mean_s as number).toFixed(3) + ' s' : '—'}`,
        `decode median ${nonnegNumber(ov.decode_tps_median) !== undefined ? (ov.decode_tps_median as number).toFixed(1) + ' tok/s' : '—'}`,
        `prefill micro ${nonnegNumber(ov.prefill_tps_micro) !== undefined ? Math.round(ov.prefill_tps_micro as number).toLocaleString('en-US') + ' tok/s' : '—'}`,
      ],
    }];
  }
  let fullLogits: BenchmarkReceipt['fullLogits'];
  if (isRecord(obj.full_logits)) {
    const fl = obj.full_logits;
    fullLogits = {
      rows: nonnegNumber(fl.rows),
      vocabulary: nonnegNumber(fl.vocabulary),
      dtype: nonemptyString(fl.dtype),
      sha256: nonemptyString(fl.sha256),
      finiteValues: nonnegNumber(fl.finite_values),
      lastArgmaxId: nonnegNumber(fl.last_argmax_id),
      pass: boolValue(fl.pass),
    };
  }
  const metaLabel = nonemptyString(obj.label) ?? label;
  const modelId = nonemptyString(obj.model_id ?? obj.model) ?? undefined;
  meta.model = modelId;
  if (isRecord(obj.parameters)) {
    const p = obj.parameters;
    meta.mode = nonemptyString(p.mode) ?? meta.mode;
    meta.maxSeq = nonnegNumber(p.max_seq) ?? meta.maxSeq;
    meta.defaultTemp = finiteNumber(p.temperature) ?? meta.defaultTemp;
    meta.track = nonemptyString(p.kv) ? `KV ${nonemptyString(p.kv)}` : meta.track;
    meta.status = nonemptyString(obj.status) ?? meta.status;
    meta.utc = nonemptyString(obj.utc) ?? meta.utc;
  }
  if (isS1) {
    meta.sourceSha = nonemptyString(obj.source_sha);
    meta.engineSha256 = nonemptyString(obj.engine_sha256);
    meta.modelSha256 = nonemptyString(obj.model_sha256);
    meta.pleSha256 = nonemptyString(obj.ple_sha256);
    meta.status = nonemptyString(obj.status) ?? meta.status;
    meta.utc = nonemptyString(obj.utc) ?? meta.utc;
    meta.build = meta.sourceSha && meta.engineSha256 ? `source ${meta.sourceSha.slice(0, 8)} · engine ${meta.engineSha256.slice(0, 8)}` : undefined;
    const banners = textLines(obj.engine_banners);
    if (banners.length > 0) {
      const gpu = banners.find((b) => /GPU:/i.test(b)) ?? banners[0];
      meta.gpuName = gpu;
    }
  } else if (isStandard || isA2A) {
    meta.sourceSha = nonemptyString(obj.manifest_sha256);
    meta.status = rows.length > 0 ? `${rows.length} request rows` : undefined;
  } else {
    meta.sourceSha = nonemptyString(obj.source_sha);
    meta.engineSha256 = nonemptyString(obj.engine_sha256);
    meta.build = meta.sourceSha && meta.engineSha256 ? `source ${meta.sourceSha.slice(0, 8)} · engine ${meta.engineSha256.slice(0, 8)}` : undefined;
    meta.gpuName = nonemptyString(obj.device);
    meta.status = nonemptyString(obj.status);
    meta.utc = nonemptyString(obj.utc ?? obj.created ?? obj.date);
  }
  if (rawRowCount > MAX_TABLE_ROWS) warnings.push(`Benchmark table truncated to first ${MAX_TABLE_ROWS} records for display; raw receipt keeps full content.`);
  const benchmark: BenchmarkReceipt = {
    schema: schema ?? 'unknown benchmark receipt',
    label: metaLabel,
    modelId,
    performance,
    rows,
    fullLogits,
    sourceSha: meta.sourceSha,
    engineSha256: meta.engineSha256,
    modelSha256: meta.modelSha256,
    pleSha256: meta.pleSha256,
    parameters: isRecord(obj.parameters) ? obj.parameters : undefined,
    deviceBanner: meta.gpuName,
  };
  return { benchmark, metadata: meta, timing, warnings };
}

function parseLogText(raw: string): { entries: LogEntry[]; aggregates: LogAggregate[]; timeline: TimelineEvent[]; tokens: TokenEvent[]; metadata: RunMetadata; timing: TimingSummary; warnings: string[]; schema: string } {
  const entries: LogEntry[] = [];
  const aggregates: LogAggregate[] = [];
  const metadata: RunMetadata = {};
  const timing: TimingSummary = {};
  const warnings: string[] = [];
  const lines = raw.replace(/^\uFEFF/, '').split(/\r?\n/);
  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i].trim();
    if (!line) continue;
    if (line.startsWith('[gen]')) {
      const m = /^\[gen\]\s+stream\s+prompt=(\S+)\s+comp=(\S+)\s+prefill=(\S+)\s+tok\/s\s+decode=(\S+)\s+tok\/s\s+accept=(\S+)x\s+finish=(\w+)\s*$/.exec(line);
      if (!m) throw new Error(`log line ${i + 1}: malformed [gen] line`);
      const prompt = parseStrictLogInt(m[1], 'prompt', i + 1);
      const comp = parseStrictLogInt(m[2], 'comp', i + 1);
      const prefill = parseStrictLogNumber(m[3], 'prefill', i + 1);
      const decode = parseStrictLogNumber(m[4], 'decode', i + 1);
      const accept = parseStrictLogNumber(m[5], 'accept', i + 1);
      const finish = m[6];
      entries.push({ line: i + 1, kind: 'request', label: `request log line ${i + 1}`, values: [`prompt ${prompt}`, `comp ${comp}`, `prefill ${prefill} tok/s`, `decode ${decode} tok/s`, `accept ${accept}x`, `finish ${finish}`] });
      if (timing.prefillTps === undefined) {
        timing.prefillTps = prefill;
        timing.decodeTps = decode;
        timing.promptTokens = prompt;
        timing.completionTokens = comp;
        timing.avgAccept = accept;
        timing.finishReason = finish;
      }
      continue;
    }
    if (line.startsWith('[PROFILE]')) {
      const m = /^\[PROFILE\]\s+(.+?)\s*:\s*(?:wall=)?(\S+)\s*ms(?:\s*\|\s*gpu=(\S+)\s*ms)?(?:\s*\([^)]*\))?\s*$/.exec(line);
      if (!m) throw new Error(`log line ${i + 1}: malformed [PROFILE] line`);
      const label = m[1].trim();
      const wall = parseStrictLogNumber(m[2], 'wall_ms', i + 1);
      const gpu = m[3] !== undefined ? parseStrictLogNumber(m[3], 'gpu_ms', i + 1) : undefined;
      const components = [{ name: 'wall', valueMs: wall }, ...(gpu !== undefined ? [{ name: 'gpu', valueMs: gpu }] : [])];
      aggregates.push({ line: i + 1, kind: 'profile', label, components });
      entries.push({ line: i + 1, kind: 'profile', label, values: [`wall ${wall} ms`, ...(gpu !== undefined ? [`gpu ${gpu} ms`] : [])] });
      continue;
    }
    if (line.startsWith('PFEVENT')) {
      const m = /^PFEVENT\s+tokens=(\S+)\s+event_ms=(\S+)\s+host_ms=(\S+)\s*$/.exec(line);
      if (!m) throw new Error(`log line ${i + 1}: malformed PFEVENT line`);
      const n = parseStrictLogInt(m[1], 'tokens', i + 1);
      const eventMs = parseStrictLogNumber(m[2], 'event_ms', i + 1);
      const hostMs = parseStrictLogNumber(m[3], 'host_ms', i + 1);
      aggregates.push({
        line: i + 1,
        kind: 'pfevent',
        label: `PFEVENT ${n} tokens`,
        components: [{ name: 'event', valueMs: eventMs }, { name: 'host', valueMs: hostMs }],
        tokens: n,
      });
      entries.push({ line: i + 1, kind: 'pfevent', label: `PFEVENT ${n} tokens`, values: [`event ${eventMs} ms`, `host ${hostMs} ms`] });
      continue;
    }
    if (/^\[serve\]|^\[engine\]|^\[http\]|^\[error\]/.test(line)) {
      entries.push({ line: i + 1, kind: 'other', label: line.split(/\s+/)[0], values: [line.length > 160 ? `${line.slice(0, 160)}…` : line] });
    }
  }
  if (entries.length === 0) warnings.push('No recognized [gen], [PROFILE] or PFEVENT log lines were parsed; raw text is available below.');
  if (entries.filter((e) => e.kind === 'request').length > 1) warnings.push('Log contains multiple request lines; the timing summary shows the first request line. Full request lines are listed in the log table.');
  if (entries.some((e) => e.kind === 'request')) warnings.push('serve.py [gen] logs contain request-level timings only; per-token, per-layer and copy timelines are not emitted by the server.');
  if (aggregates.length > 0) warnings.push('Duration-only [PROFILE]/PFEVENT values are kept as aggregates only; no start/end timeline coordinates were inferred or plotted.');
  return {
    entries,
    aggregates,
    timeline: [],
    tokens: [],
    metadata,
    timing,
    warnings,
    schema: aggregates.length > 0 ? 'log excerpt (parsed [gen]/[PROFILE]/PFEVENT; durations only, no timeline)' : 'log excerpt (parsed [gen])',
  };
}

export function parseDiagnostics(
  raw: string,
  opts: { origin: DataOrigin; label: string; filename?: string; provenance?: ProvenanceInfo; rawBytes?: Uint8Array },
): DiagnosedSource {
  const rawBytes: RawBytes = new Uint8Array(opts.rawBytes ?? new TextEncoder().encode(raw));
  const bytes = rawBytes.byteLength;
  if (bytes > MAX_TEXT_BYTES) throw new Error(`File is ${bytes.toLocaleString()} bytes; prototype limit is ${MAX_TEXT_BYTES.toLocaleString()} bytes (2 MiB).`);
  const parseText = raw.startsWith('\uFEFF') ? raw.slice(1) : raw;
  if (!parseText.trim()) throw new Error('Input is empty.');
  const fallbackProvenance: ProvenanceInfo = opts.provenance ?? {
    live: false,
    kind: opts.origin === 'imported-file' ? 'imported-file' : 'offline-fixture',
    notes: opts.origin === 'imported-file'
      ? ['Imported locally in the browser via <input type="file">/arrayBuffer(). This offline preview has no network client; the original bytes stay in page memory for this tab until replaced or reloaded. A future diagnostics service connector would be a separate destination and must state its retention/redaction policy.']
      : ['Built-in offline fixture; not live telemetry.'],
  };
  const base: DiagnosedSource = {
    origin: opts.origin,
    label: opts.label,
    schema: 'unrecognized text',
    live: false,
    filename: opts.filename,
    rawText: raw,
    rawBytes,
    byteLength: bytes,
    provenance: fallbackProvenance,
    metadata: {},
    timing: {},
    placement: [],
    timeline: [],
    tokens: [],
    warnings: [],
    sectionSources: {},
  };
  let parsed: unknown;
  const trimmed = parseText.trim();
  const maybeJson = trimmed.startsWith('{');
  if (!maybeJson) {
    const log = parseLogText(parseText);
    return {
      ...base,
      schema: log.schema,
      metadata: log.metadata,
      timing: log.timing,
      timeline: log.timeline,
      tokens: log.tokens,
      logEntries: log.entries,
      logAggregates: log.aggregates,
      warnings: log.warnings,
      sectionSources: { run: opts.label, timeline: opts.label },
    };
  }
  try {
    parsed = JSON.parse(trimmed);
  } catch (err) {
    throw new Error(`Invalid JSON: ${err instanceof Error ? err.message : String(err)}`);
  }
  if (!isRecord(parsed)) {
    return { ...base, schema: 'JSON array / non-object', warnings: ['JSON root is not an object; only raw view and export are available (narrow schemas require an object).'] };
  }
  const obj = parsed;
  const schema = nonemptyString(obj.schema);

  // Explicit offline fixture log wrapper.
  if (schema === 'qwen4_fast.log_excerpt.v1' && typeof obj.raw_text === 'string') {
    const log = parseLogText(obj.raw_text);
    return {
      ...base,
      label: nonemptyString(obj.label) ?? opts.label,
      schema: `${log.schema} · wrapper qwen4_fast.log_excerpt.v1`,
      provenance: parseProvenance(obj, opts.label),
      metadata: { ...log.metadata, model: nonemptyString(obj.model) },
      timing: log.timing,
      timeline: log.timeline,
      tokens: log.tokens,
      logEntries: log.entries,
      logAggregates: log.aggregates,
      warnings: log.warnings,
      sectionSources: { run: 'offline log fixture', timeline: 'offline log fixture' },
    };
  }

  if (schema === 'qwen4_fast.workspace_fixture.v1') {
    const out: DiagnosedSource = {
      ...base,
      label: nonemptyString(obj.label) ?? opts.label,
      schema: 'qwen4_fast.workspace_fixture.v1 (composed offline fixture)',
      provenance: parseProvenance(obj, opts.label),
      warnings: [],
      sectionSources: {
        run: 'offline fixture · serve.py schema fields (illustrative values)',
        timeline: 'offline synthetic trace fixture — not measured',
        compare: 'offline fixture · public receipt token IDs only' ,
        receipt: 'offline fixture · public benchmark receipt subset',
      },
    };
    if (isRecord(obj.telemetry)) parseServeTelemetry(obj.telemetry, out.metadata, out.timing);
    if (isRecord(obj.response)) parseChatResponse(obj.response, out.metadata, out.timing);
    parseObservedTiming(obj.observed_timing, out.timing);
    out.placement = parsePlacement(obj.placement);
    out.timeline = parseTimeline(obj.timeline);
    out.tokens = parseTokenEvents(obj.tokens);
    if (isRecord(obj.compare)) {
      const c = parseCompareObject(obj.compare, 'compare fixture');
      out.compare = c.data;
      out.compareResult = c.result;
      out.warnings.push(...c.warnings);
    }
    if (isRecord(obj.receipt)) {
      const b = parseBenchmarkReceipt(obj.receipt, 'benchmark receipt fixture');
      if (b) {
        out.benchmark = b.benchmark;
        out.warnings.push(...b.warnings);
      }
    }
    if (out.timeline.length === 0) out.warnings.push('Timeline: no events present in this receipt.');
    return out;
  }

  if (schema === 'qwen4_fast.serve_snapshot.v1') {
    const out: DiagnosedSource = {
      ...base,
      label: nonemptyString(obj.label) ?? opts.label,
      schema: 'qwen4_fast.serve_snapshot.v1 (offline fixture)',
      provenance: parseProvenance(obj, opts.label),
      warnings: [],
      sectionSources: { run: 'offline fixture · serve.py telemetry + chat response shape' },
    };
    if (isRecord(obj.telemetry)) parseServeTelemetry(obj.telemetry, out.metadata, out.timing);
    if (isRecord(obj.response)) parseChatResponse(obj.response, out.metadata, out.timing);
    parseObservedTiming(obj.observed_timing, out.timing);
    out.placement = parsePlacement(obj.placement);
    out.timeline = parseTimeline(obj.timeline);
    out.tokens = parseTokenEvents(obj.tokens);
    if (isRecord(obj.compare)) {
      const c = parseCompareObject(obj.compare, 'compare fixture');
      out.compare = c.data;
      out.compareResult = c.result;
      out.warnings.push(...c.warnings);
    }
    return out;
  }

  if (schema === 'qwen4_fast.trace.v1') {
    const trace = parseTraceObject(obj, opts.label);
    return {
      ...base,
      label: trace.label,
      schema: 'qwen4_fast.trace.v1',
      provenance: trace.provenance,
      metadata: trace.metadata,
      timing: trace.timing,
      placement: trace.placement,
      timeline: trace.timeline,
      tokens: trace.tokens,
      warnings: trace.timeline.length === 0 ? ['Trace receipt contains no timeline events.'] : [],
      sectionSources: { run: 'offline trace fixture', timeline: 'offline trace fixture' },
    };
  }

  if (schema === 'qwen4_fast.compare.v1') {
    const c = parseCompareObject(obj, opts.label);
    return {
      ...base,
      label: c.label,
      schema: 'qwen4_fast.compare.v1',
      provenance: c.provenance,
      compare: c.data,
      compareResult: c.result,
      warnings: c.warnings,
      sectionSources: { compare: opts.label },
    };
  }

  // Actual serve.py telemetry shape.
  if (isRecord(obj) && (obj.service === 'qwen4_fast' || (typeof obj.last_prefill_tps === 'number' && typeof obj.requests_total === 'number'))) {
    const out: DiagnosedSource = {
      ...base,
      schema: 'serve.py GET /v1/telemetry (actual response shape)',
      provenance: { ...fallbackProvenance, notes: [...fallbackProvenance.notes, 'Parsed as tools/serve.py /v1/telemetry shape. It has no request ID; chat responses carry the chatcmpl-… id.'] },
      warnings: [],
      sectionSources: { run: 'parsed /v1/telemetry schema' },
    };
    parseServeTelemetry(obj, out.metadata, out.timing);
    return out;
  }

  // Actual OpenAI-compatible chat completion shape.
  if (isRecord(obj) && typeof obj.id === 'string' && isRecord(obj.timings) && (Array.isArray(obj.choices) || typeof obj.object === 'string')) {
    const out: DiagnosedSource = {
      ...base,
      schema: 'OpenAI-compatible chat completion response (actual response shape)',
      provenance: { ...fallbackProvenance, notes: [...fallbackProvenance.notes, 'Parsed as a chat.completion response: id, usage, timings and finish_reason. Backend/mode/context fields require /health or /v1/telemetry.'] },
      warnings: [],
      sectionSources: { run: 'parsed chat completion schema' },
    };
    parseChatResponse(obj, out.metadata, out.timing);
    parseObservedTiming(obj.observed_timing, out.timing);
    return out;
  }

  const bench = parseBenchmarkReceipt(obj, opts.label);
  if (bench) {
    const out: DiagnosedSource = {
      ...base,
      schema: bench.benchmark.schema,
      label: bench.benchmark.label ?? opts.label,
      provenance: parseProvenance(obj, opts.label),
      metadata: bench.metadata,
      timing: bench.timing,
      benchmark: bench.benchmark,
      warnings: bench.warnings,
      sectionSources: { run: `parsed benchmark receipt (${bench.benchmark.schema})`, receipt: opts.label },
    };
    return out;
  }

  return {
    ...base,
    schema: schema ?? 'unrecognized JSON object',
    provenance: parseProvenance(obj, opts.label),
    warnings: ['Unrecognized receipt schema: parsed as raw JSON only. Supported schemas: qwen4_fast.trace.v1, qwen4_fast.compare.v1, serve telemetry/chat response, benchmark receipts and log excerpts.'],
  };
}

export function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KiB`;
  return `${(n / (1024 * 1024)).toFixed(2)} MiB`;
}

const SHA256_K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);

function rotr32(x: number, n: number): number {
  return (x >>> n) | (x << (32 - n));
}

// Pure-JS SHA-256 over bytes. Used when Web Crypto is unavailable, which is the
// normal case for a non-secure HTTP origin (for example a private-LAN address):
// the browser withholds crypto.subtle there, but provenance hashing must still
// digest the original imported bytes locally with no network call.
export function sha256HexBytesSync(bytes: Uint8Array): string {
  const len = bytes.length;
  const bitLen = len * 8;
  const paddedLen = ((len + 9 + 63) >> 6) << 6;
  const padded = new Uint8Array(paddedLen);
  padded.set(bytes);
  padded[len] = 0x80;
  const view = new DataView(padded.buffer);
  const high = Math.floor(bitLen / 0x100000000);
  const low = bitLen >>> 0;
  view.setUint32(paddedLen - 8, high, false);
  view.setUint32(paddedLen - 4, low, false);

  const h = new Uint32Array([
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
  ]);
  const w = new Uint32Array(64);
  for (let offset = 0; offset < paddedLen; offset += 64) {
    for (let i = 0; i < 16; i += 1) w[i] = view.getUint32(offset + i * 4, false);
    for (let i = 16; i < 64; i += 1) {
      const s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >>> 3);
      const s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >>> 10);
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0;
    }
    let a = h[0]; let b = h[1]; let c = h[2]; let d = h[3];
    let e = h[4]; let f = h[5]; let g = h[6]; let hh = h[7];
    for (let i = 0; i < 64; i += 1) {
      const s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
      const ch = (e & f) ^ (~e & g);
      const temp1 = (hh + s1 + ch + SHA256_K[i] + w[i]) >>> 0;
      const s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const temp2 = (s0 + maj) >>> 0;
      hh = g; g = f; f = e; e = (d + temp1) >>> 0;
      d = c; c = b; b = a; a = (temp1 + temp2) >>> 0;
    }
    h[0] = (h[0] + a) >>> 0; h[1] = (h[1] + b) >>> 0;
    h[2] = (h[2] + c) >>> 0; h[3] = (h[3] + d) >>> 0;
    h[4] = (h[4] + e) >>> 0; h[5] = (h[5] + f) >>> 0;
    h[6] = (h[6] + g) >>> 0; h[7] = (h[7] + hh) >>> 0;
  }
  let out = '';
  for (let i = 0; i < 8; i += 1) out += h[i].toString(16).padStart(8, '0');
  return out;
}

export async function sha256HexBytes(bytes: RawBytes): Promise<string | undefined> {
  try {
    const subtle = globalThis.crypto?.subtle;
    if (subtle) {
      // Digest the original bytes directly. Never re-encode decoded text here:
      // UTF-8 BOM and plain text must produce their distinct source-byte hashes.
      try {
        const buf = await subtle.digest('SHA-256', bytes);
        return Array.from(new Uint8Array(buf)).map((b) => b.toString(16).padStart(2, '0')).join('');
      } catch {
        // Fall through to the local implementation if Web Crypto refuses.
      }
    }
    return sha256HexBytesSync(bytes);
  } catch {
    return undefined;
  }
}

export async function sha256Hex(text: string): Promise<string | undefined> {
  return sha256HexBytes(new TextEncoder().encode(text));
}
