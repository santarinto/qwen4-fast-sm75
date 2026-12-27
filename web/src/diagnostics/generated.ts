// Generated from diagnostics/registry.py. Do not edit by hand.
export const SCHEMA_VERSION = "diag.v1" as const;
export const SCHEMA_DIGEST = "9ecb11bd43cd28d75c219b9b3cc7de80a97ee02c047dc77457ac5d67c810eb1a" as const;

export type AdapterInfo = {
  adapter: string;
  available: boolean;
  presets?: string[];
  reason?: string | null;
  version: string;
};

export type ArtifactByteRange = {
  data_base64: string;
  encoding?: "base64";
  length: string;
  offset: string;
  original_sha256: string;
  part_role: string;
  part_sha256: string;
  range_sha256: string;
  total_bytes: string;
};

export type ArtifactCoverage = {
  events?: number;
  fields?: string[];
  output_ids?: number[];
  positions?: number[];
  rows?: number;
  summary: string;
  tokens?: number;
};

export type ArtifactExcerpt = {
  end_offset: string;
  parent_sha256: string;
  parent_total_bytes: string;
  start_offset: string;
};

export type ArtifactLogRow = {
  accept: string;
  completion_tokens: number;
  decode_tok_s: string;
  finish_reason: string;
  line_index: number;
  prefill_tok_s: string;
  prompt_tokens: number;
};

export type ArtifactMapping = {
  includes_last_layer_gather: boolean;
  layer: number;
  mode: string;
  positions: number[];
  row_count: number;
  semantic: string;
};

export type ArtifactMetadata = {
  notes?: string[];
  public_log?: ArtifactPublicLog | null;
  q4lg?: ArtifactQ4lg | null;
  q92_fp32_rows?: ArtifactRawFp32Rows | null;
  q92_records?: ArtifactQ92Records | null;
  replay?: ArtifactReplay | null;
};

export type ArtifactPartInput = {
  base64: string;
  dtype?: "float32" | "float16" | "uint32" | "json" | "utf8" | "bytes" | null;
  endian?: "little" | "big" | null;
  excerpt?: ArtifactExcerpt | null;
  format: string;
  history?: number[] | null;
  length: number;
  mapping?: ArtifactMapping | null;
  position?: number | null;
  role: string;
  sha256: string;
  shape?: number[] | null;
  source?: ArtifactSource | null;
};

export type ArtifactPartSummary = {
  dtype?: "float32" | "float16" | "uint32" | "json" | "utf8" | "bytes" | null;
  endian?: "little" | "big" | null;
  excerpt?: ArtifactExcerpt | null;
  format: string;
  history?: number[] | null;
  length: string;
  mapping?: ArtifactMapping | null;
  position?: number | null;
  role: string;
  sha256: string;
  shape?: number[] | null;
  source?: ArtifactSource | null;
};

export type ArtifactPromptBinding = {
  identity_verified?: false;
  input_ids: number[];
  mode: "A" | "B";
  provenance?: "declared by sidecar, identity unverified";
};

export type ArtifactPublicLog = {
  excerpt_sha256: string;
  label: string;
  notes: string[];
  parent_log_sha256: string;
  provenance_kind: "offline-fixture";
  rows: ArtifactLogRow[];
  schema_name: "qwen4_fast.log_excerpt.v1";
  source_file: string;
};

export type ArtifactQ4lg = {
  exact_length: string;
  magic: "Q4LG";
  magic_uint32: number;
  rows: number;
  values: ArtifactQ4lgValue[];
  vocab_size: number;
  width: 16;
};

export type ArtifactQ4lgValue = {
  bits_hex: string;
  column_index: number;
  row_index: number;
  signed_zero: boolean;
  value: number;
};

export type ArtifactQ92Records = {
  cold_first_ns: string;
  cold_wall_ns: string;
  init_ns: string;
  kind: string;
  model_ns: string;
  n: string;
  order: string;
  process_ns: string;
  prompt_input_ids_provenance?: "declared by sidecar, identity unverified" | null;
  prompts?: ArtifactPromptBinding[];
  rows: ArtifactRecordRow[];
  sidecar_bound: boolean;
};

export type ArtifactRawFp32Row = {
  length: string;
  offset: string;
  position: number;
  row_index: number;
  sha256: string;
};

export type ArtifactRawFp32Rows = {
  dtype: "float32";
  endian: "little";
  history?: number[] | null;
  mapping: ArtifactMapping;
  row_bytes: string;
  row_count: number;
  rows: ArtifactRawFp32Row[];
  shape: number[];
  width: number;
};

export type ArtifactRecordRow = {
  after: number[];
  before: number[];
  breakdown?: Record<string, unknown> | null;
  decode_ns: string;
  decode_tps?: number | null;
  index: number;
  input_count: number;
  input_ids?: number[] | null;
  input_ids_provenance?: "declared by sidecar, identity unverified" | null;
  mode: "A" | "B";
  output_count: number;
  output_ids: number[];
  phase: "cold" | "gate" | "warmup" | "measure";
  prefill_tps?: number | null;
  ttft_ns: string;
  wall_ns: string;
};

export type ArtifactReplay = {
  event_count: number;
  events: (StateEvent | TokenEvent | LayerBeginEvent | LayerEndEvent | CpuEvent | KernelEvent | CopyEvent | WaitEvent | CounterEvent | TensorEvent | ErrorEvent | GapEvent | ResultEvent)[];
  evidence_source?: "simulated";
  output_ids: number[];
  request_id: string;
  result: ReadyResult;
  run_id: string;
  state: "succeeded" | "failed" | "timed_out" | "cancelled" | "interrupted";
  synthetic?: true;
  token_ids: number[];
};

export type ArtifactSource = {
  kind: "measured" | "synthetic" | "public_fixture" | "replay" | "declared" | "unknown";
  label?: string | null;
};

export type BuildInfo = {
  base_commit?: string;
  runtime?: string;
  schema_version?: "diag.v1";
  service?: string;
  service_version?: string;
  slice_id?: string;
};

export type ChatBinding = {
  binding_adapter: "http_chat" | "typed_start";
  capture_preset: string;
  chat_completion_id: string;
  created_at: string;
  effective_options: ChatEffectiveOptions;
  history_digest_sha256: string;
  invocation_ordinal: number;
  model_id: string;
  payload_sha256: string;
  profile_generation: string;
  profile_id: string;
  profile_sha256: string;
  request_id: string;
  run_id: string;
  schema_version?: "diag.v1";
  worker_generation: number;
  worker_incarnation: string;
};

export type ChatCaptureLimits = {
  arm_ttl_ms?: number;
  deadline_ms?: number;
  max_input_ids?: number;
  max_output_ids?: number;
  max_text_turns?: 1;
};

export type ChatEffectiveOptions = {
  deadline_ms?: number;
  decode_mode?: "nospec";
  greedy?: true;
  max_input_ids?: number;
  max_output_ids?: number;
  max_tokens: number;
  reasoning_effort?: string | null;
};

export type ChatMessage = {
  content: string;
  role?: "user";
};

export type ChatReplyDelta = {
  burst_index?: number | null;
  channel?: "content" | "reasoning";
  observed_ns?: string | null;
  seq: string;
  text: string;
  token_ids?: number[];
};

export type ChatStreamOptions = {
  include_usage?: boolean;
};

export type ClockDescriptor = {
  calibration?: string;
  clock_id: string;
  description?: string;
  method?: "simulated" | "measured";
  monotonic?: boolean;
  origin?: string;
  resolution_ns?: string;
  uncertainty_ns?: string;
  unit?: "ns";
};

export type CopyEvent = {
  correlation_id?: string | null;
  device_ref?: string | null;
  kind: "copy";
  layer?: number | null;
  missing?: MissingField[];
  observed_ns: string;
  parent_id?: string | null;
  payload: CopyPayload;
  phase: "run" | "prefill" | "decode" | "terminal";
  position?: number | null;
  position_count?: number | null;
  producer?: string;
  producer_seq?: string | null;
  rank?: number | null;
  request_id: string;
  run_id: string;
  seq: string;
  span_id?: string | null;
  step: number;
  stream?: string | null;
  thread?: string | null;
  token_id?: number | null;
};

export type CopyPayload = {
  bytes: number;
  destination: string;
  direction: "H2D" | "D2H" | "D2D" | "H2H";
  semantic_operation?: string;
  source: string;
  timing: Timing;
};

export type CounterEvent = {
  correlation_id?: string | null;
  device_ref?: string | null;
  kind: "counter";
  layer?: number | null;
  missing?: MissingField[];
  observed_ns: string;
  parent_id?: string | null;
  payload: CounterPayload;
  phase: "run" | "prefill" | "decode" | "terminal";
  position?: number | null;
  position_count?: number | null;
  producer?: string;
  producer_seq?: string | null;
  rank?: number | null;
  request_id: string;
  run_id: string;
  seq: string;
  span_id?: string | null;
  step: number;
  stream?: string | null;
  thread?: string | null;
  token_id?: number | null;
};

export type CounterPayload = {
  name: string;
  value: string;
};

export type Coverage = {
  copies: number;
  cpu_spans: number;
  expected_output_count: number;
  fixture_event_count: number;
  kernel_timing: KernelTimingCoverage;
  layers: number[];
  positions: number[];
};

export type CpuEvent = {
  correlation_id?: string | null;
  device_ref?: string | null;
  kind: "cpu";
  layer?: number | null;
  missing?: MissingField[];
  observed_ns: string;
  parent_id?: string | null;
  payload: CpuPayload;
  phase: "run" | "prefill" | "decode" | "terminal";
  position?: number | null;
  position_count?: number | null;
  producer?: string;
  producer_seq?: string | null;
  rank?: number | null;
  request_id: string;
  run_id: string;
  seq: string;
  span_id?: string | null;
  step: number;
  stream?: string | null;
  thread?: string | null;
  token_id?: number | null;
};

export type CpuPayload = {
  position_end?: number;
  position_start?: number;
  semantic_operation?: "prefill_cpu";
  timing: Timing;
};

export type CursorState = {
  high_seq: string;
  low_seq: string;
  next_after: string;
  terminal_seq?: string | null;
};

export type DeviceDescriptor = {
  device_ref: string;
  rank: number;
  role: string;
};

export type EngineSource = {
  engine: "iq_stdio";
  input_ids?: number[] | null;
  kind: "engine";
  max_new_tokens?: number | null;
};

export type ErrorEvent = {
  correlation_id?: string | null;
  device_ref?: string | null;
  kind: "error";
  layer?: number | null;
  missing?: MissingField[];
  observed_ns: string;
  parent_id?: string | null;
  payload: ErrorPayload;
  phase: "run" | "prefill" | "decode" | "terminal";
  position?: number | null;
  position_count?: number | null;
  producer?: string;
  producer_seq?: string | null;
  rank?: number | null;
  request_id: string;
  run_id: string;
  seq: string;
  span_id?: string | null;
  step: number;
  stream?: string | null;
  thread?: string | null;
  token_id?: number | null;
};

export type ErrorPayload = {
  code: string;
  message: string;
  scope: string;
};

export type FixtureDescriptor = {
  description?: string;
  fixture_id?: "sim_two_token_v1";
  fixture_sha256: string;
  input_ids: number[];
  layers: number[];
  logical_ticks?: number[];
  output_ids: number[];
  preset?: "sim_two_token_v1";
};

export type GapEvent = {
  correlation_id?: string | null;
  device_ref?: string | null;
  kind: "gap";
  layer?: number | null;
  missing?: MissingField[];
  observed_ns: string;
  parent_id?: string | null;
  payload: GapPayload;
  phase: "run" | "prefill" | "decode" | "terminal";
  position?: number | null;
  position_count?: number | null;
  producer?: string;
  producer_seq?: string | null;
  rank?: number | null;
  request_id: string;
  run_id: string;
  seq: string;
  span_id?: string | null;
  step: number;
  stream?: string | null;
  thread?: string | null;
  token_id?: number | null;
};

export type GapInfo = {
  dropped_count: number;
  from_seq?: string | null;
  reason: "producer_queue_overflow" | "subscriber_slow" | "journal_retention" | "optional_detail_dropped";
  recovery_cursor?: string | null;
  scope: string;
  to_seq?: string | null;
};

export type GapPayload = {
  dropped_count: number;
  dropped_kinds?: ("state" | "token" | "layer_begin" | "layer_end" | "cpu" | "kernel" | "copy" | "wait" | "counter" | "tensor" | "error" | "gap" | "result")[];
  from_seq?: string | null;
  reason: "producer_queue_overflow" | "subscriber_slow" | "journal_retention" | "optional_detail_dropped";
  recovery_cursor?: string | null;
  scope: string;
  to_seq?: string | null;
};

export type KernelEvent = {
  correlation_id?: string | null;
  device_ref?: string | null;
  kind: "kernel";
  layer?: number | null;
  missing?: MissingField[];
  observed_ns: string;
  parent_id?: string | null;
  payload: KernelPayload;
  phase: "run" | "prefill" | "decode" | "terminal";
  position?: number | null;
  position_count?: number | null;
  producer?: string;
  producer_seq?: string | null;
  rank?: number | null;
  request_id: string;
  run_id: string;
  seq: string;
  span_id?: string | null;
  step: number;
  stream?: string | null;
  thread?: string | null;
  token_id?: number | null;
};

export type KernelPayload = {
  semantic_operation: string;
  timing?: Timing | null;
};

export type KernelTimingCoverage = {
  available?: false;
  note?: string;
  reason?: "unsupported";
};

export type LayerBeginEvent = {
  correlation_id?: string | null;
  device_ref?: string | null;
  kind: "layer_begin";
  layer?: number | null;
  missing?: MissingField[];
  observed_ns: string;
  parent_id?: string | null;
  payload: LayerBeginPayload;
  phase: "run" | "prefill" | "decode" | "terminal";
  position?: number | null;
  position_count?: number | null;
  producer?: string;
  producer_seq?: string | null;
  rank?: number | null;
  request_id: string;
  run_id: string;
  seq: string;
  span_id?: string | null;
  step: number;
  stream?: string | null;
  thread?: string | null;
  token_id?: number | null;
};

export type LayerBeginPayload = {
  layer: number;
  occurrence: number;
  position_end: number;
  position_start: number;
  rank: number;
  semantic_operation: string;
  started_at_ns: string;
};

export type LayerEndEvent = {
  correlation_id?: string | null;
  device_ref?: string | null;
  kind: "layer_end";
  layer?: number | null;
  missing?: MissingField[];
  observed_ns: string;
  parent_id?: string | null;
  payload: LayerEndPayload;
  phase: "run" | "prefill" | "decode" | "terminal";
  position?: number | null;
  position_count?: number | null;
  producer?: string;
  producer_seq?: string | null;
  rank?: number | null;
  request_id: string;
  run_id: string;
  seq: string;
  span_id?: string | null;
  step: number;
  stream?: string | null;
  thread?: string | null;
  token_id?: number | null;
};

export type LayerEndPayload = {
  layer: number;
  occurrence: number;
  position_end: number;
  position_start: number;
  rank: number;
  semantic_operation: string;
  timing: Timing;
};

export type LossSummary = {
  control_dropped?: number;
  gaps?: GapInfo[];
  journal_retention_dropped?: number;
  optional_detail_dropped?: number;
  producer_queue_dropped?: number;
  subscriber_overflow_disconnects?: number;
  subscriber_records_dropped?: number;
  subscriber_stall_disconnects?: number;
};

export type MissingField = {
  evidence?: string | null;
  field: string;
  reason: "unavailable" | "unsupported" | "not_applicable" | "dropped" | "redacted" | "unaligned" | "truncated" | "invalid";
  scope: string;
};

export type NotReadyResult = {
  run_id: string;
  state: "accepted" | "running" | "succeeded" | "failed" | "timed_out" | "cancelling" | "cancelled" | "interrupted";
  status?: "not_ready";
};

export type OperationInfo = {
  available?: boolean;
  http_method: "GET" | "POST";
  http_path: string;
  mcp_name: string;
  name: string;
  role?: "operator";
  stream?: boolean;
  unavailable_reason?: string | null;
};

export type ReadyResult = {
  result: RunResult;
  status?: "ready";
};

export type ResultEvent = {
  correlation_id?: string | null;
  device_ref?: string | null;
  kind: "result";
  layer?: number | null;
  missing?: MissingField[];
  observed_ns: string;
  parent_id?: string | null;
  payload: ResultPayload;
  phase: "run" | "prefill" | "decode" | "terminal";
  position?: number | null;
  position_count?: number | null;
  producer?: string;
  producer_seq?: string | null;
  rank?: number | null;
  request_id: string;
  run_id: string;
  seq: string;
  span_id?: string | null;
  step: number;
  stream?: string | null;
  thread?: string | null;
  token_id?: number | null;
};

export type ResultPayload = {
  output_ids: number[];
  state: "succeeded" | "failed" | "timed_out" | "cancelled" | "interrupted";
};

export type RunDescriptor = {
  adapter?: "simulator" | "iq_stdio";
  adapter_version?: "1.0.0";
  binary_sha256?: string | null;
  capture_class?: "plain";
  clocks: ClockDescriptor[];
  coverage: Coverage;
  device_map: DeviceDescriptor[];
  evidence_source?: "simulated";
  fixture_id?: "sim_two_token_v1" | "raw_ids_v1";
  fixture_sha256: string;
  input_digest_sha256: string;
  input_ids: number[];
  limits: RunLimits;
  missing: MissingField[];
  mode?: "simulated" | "fake_cpu";
  model_id?: string | null;
  model_revision?: string | null;
  quant?: string | null;
  run_id: string;
  sampling_seed?: number;
  schema_version?: "diag.v1";
  source_commit?: string | null;
  source_patch_sha256?: string | null;
  start_request_id: string;
  template_sha256?: string | null;
  tokenizer_sha256?: string | null;
  weights_sha256?: string | null;
};

export type RunLimits = {
  cleanup_grace_ms?: number;
  deadline_ms?: number;
  journal_event_limit?: number;
  max_event_bytes?: number;
  producer_queue_capacity?: number;
  subscriber_queue_records?: number;
  subscriber_stall_timeout_ms?: number;
};

export type RunResult = {
  coverage: Coverage;
  event_count: number;
  evidence_source?: "simulated";
  final_cursor: string;
  input_ids: number[];
  loss: LossSummary;
  output_ids: number[];
  request_id: string;
  run_id: string;
  state: "succeeded" | "failed" | "timed_out" | "cancelled" | "interrupted";
  synthetic?: true;
  terminal_event_seq: string;
  tokens: TokenResult[];
};

export type RunStats = {
  control_dropped: number;
  event_count: number;
  journal_bytes: number;
  journal_retention_dropped: number;
  memory_high_water_bytes: number;
  optional_detail_dropped: number;
  peak_producer_queue_depth: number;
  peak_subscriber_queue_depth: number;
  producer_queue_capacity: number;
  producer_queue_dropped: number;
  subscriber_overflow_disconnects: number;
  subscriber_queue_records: number;
  subscriber_records_dropped: number;
  subscriber_stall_disconnects: number;
  total_events_committed: number;
};

export type RunSummary = {
  created_at: string;
  preset?: "sim_two_token_v1" | "raw_ids_v1";
  request_id: string;
  run_id: string;
  source?: "simulated" | "engine";
  state: "accepted" | "running" | "succeeded" | "failed" | "timed_out" | "cancelling" | "cancelled" | "interrupted";
  terminal: boolean;
};

export type ServiceLimits = {
  heartbeat_ms?: number;
  max_active_runs?: number;
  max_artifact_bytes_per_principal?: number;
  max_artifacts_per_principal?: number;
  max_event_bytes?: number;
  max_events_per_run?: number;
  max_import_decoded_bytes?: number;
  max_import_metadata_bytes?: number;
  max_import_parts?: number;
  max_import_range_bytes?: number;
  max_import_request_bytes?: number;
  max_page_bytes?: number;
  max_page_events?: number;
  max_queued_runs?: number;
  max_request_bytes?: number;
  max_retained_runs?: number;
  max_run_bytes?: number;
  max_stream_clients?: number;
  max_total_bytes?: number;
  max_wait_ms?: number;
  subscriber_queue_records?: number;
  subscriber_stall_timeout_ms?: number;
  terminal_retention_ms?: number;
};

export type SimulatedSource = {
  adapter?: "simulator";
  kind?: "simulated";
  version?: "1.0.0";
};

export type StateEvent = {
  correlation_id?: string | null;
  device_ref?: string | null;
  kind: "state";
  layer?: number | null;
  missing?: MissingField[];
  observed_ns: string;
  parent_id?: string | null;
  payload: StatePayload;
  phase: "run" | "prefill" | "decode" | "terminal";
  position?: number | null;
  position_count?: number | null;
  producer?: string;
  producer_seq?: string | null;
  rank?: number | null;
  request_id: string;
  run_id: string;
  seq: string;
  span_id?: string | null;
  step: number;
  stream?: string | null;
  thread?: string | null;
  token_id?: number | null;
};

export type StatePayload = {
  previous_state?: "accepted" | "running" | "succeeded" | "failed" | "timed_out" | "cancelling" | "cancelled" | "interrupted" | null;
  reason?: string | null;
  state: "accepted" | "running" | "succeeded" | "failed" | "timed_out" | "cancelling" | "cancelled" | "interrupted";
  terminal?: boolean;
};

export type TensorEvent = {
  correlation_id?: string | null;
  device_ref?: string | null;
  kind: "tensor";
  layer?: number | null;
  missing?: MissingField[];
  observed_ns: string;
  parent_id?: string | null;
  payload: TensorPayload;
  phase: "run" | "prefill" | "decode" | "terminal";
  position?: number | null;
  position_count?: number | null;
  producer?: string;
  producer_seq?: string | null;
  rank?: number | null;
  request_id: string;
  run_id: string;
  seq: string;
  span_id?: string | null;
  step: number;
  stream?: string | null;
  thread?: string | null;
  token_id?: number | null;
};

export type TensorPayload = {
  axes: string[];
  dtype: string;
  endian: "little" | "big";
  reference_id?: string | null;
  semantic_name: string;
  sha256?: string | null;
  shape: number[];
  stored_bytes: number;
  strides: number[];
};

export type Timing = {
  calibration?: string;
  clock_id: string;
  end_ns: string;
  method: "measured" | "derived" | "estimated" | "simulated";
  origin?: string;
  original_unit?: "logical_tick";
  resolution_ns?: string;
  start_ns: string;
  uncertainty_ns?: string;
  unit?: "ns";
};

export type TokenEvent = {
  correlation_id?: string | null;
  device_ref?: string | null;
  kind: "token";
  layer?: number | null;
  missing?: MissingField[];
  observed_ns: string;
  parent_id?: string | null;
  payload: TokenPayload;
  phase: "run" | "prefill" | "decode" | "terminal";
  position?: number | null;
  position_count?: number | null;
  producer?: string;
  producer_seq?: string | null;
  rank?: number | null;
  request_id: string;
  run_id: string;
  seq: string;
  span_id?: string | null;
  step: number;
  stream?: string | null;
  thread?: string | null;
  token_id?: number | null;
};

export type TokenPayload = {
  output_index: number;
  position: number;
  token_id: number;
};

export type TokenResult = {
  event_seq: string;
  output_index: number;
  position: number;
  token_id: number;
};

export type UnavailableFeature = {
  feature: string;
  reason: string;
};

export type WaitEvent = {
  correlation_id?: string | null;
  device_ref?: string | null;
  kind: "wait";
  layer?: number | null;
  missing?: MissingField[];
  observed_ns: string;
  parent_id?: string | null;
  payload: WaitPayload;
  phase: "run" | "prefill" | "decode" | "terminal";
  position?: number | null;
  position_count?: number | null;
  producer?: string;
  producer_seq?: string | null;
  rank?: number | null;
  request_id: string;
  run_id: string;
  seq: string;
  span_id?: string | null;
  step: number;
  stream?: string | null;
  thread?: string | null;
  token_id?: number | null;
};

export type WaitPayload = {
  duration_ns: string;
  method?: "simulated" | "measured" | "derived" | "estimated";
  primitive: string;
  target: string;
};

export type ArtifactImportRequest = {
  format: "q92.records.v1" | "q92.fp32_rows.v1" | "q4lg.v1" | "replay.v1" | "public_log.v1";
  manifest_version?: "q4sm.import.v1";
  parts: ArtifactPartInput[];
  request_id: string;
  source: ArtifactSource;
};

export type ArtifactPage = {
  items: ArtifactRecord[];
  next_cursor?: string | null;
  total: number;
};

export type ArtifactReadRequest = {
  artifact_id: string;
  length?: number | null;
  offset?: string;
  part?: string | null;
};

export type ArtifactReadResponse = {
  artifact: ArtifactRecord;
  range?: ArtifactByteRange | null;
};

export type ArtifactRecord = {
  artifact_id: string;
  artifact_type?: "imported_evidence";
  coverage: ArtifactCoverage;
  created_at: string;
  format: "q92.records.v1" | "q92.fp32_rows.v1" | "q4lg.v1" | "replay.v1" | "public_log.v1";
  manifest_sha256: string;
  manifest_version?: "q4sm.import.v1";
  metadata: ArtifactMetadata;
  missing: MissingField[];
  original_sha256: string;
  parts: ArtifactPartSummary[];
  request_id: string;
  schema_version?: "diag.v1";
  source: ArtifactSource;
  total_bytes: string;
};

export type ArtifactsListRequest = {
  cursor?: string;
  format?: "q92.records.v1" | "q92.fp32_rows.v1" | "q4lg.v1" | "replay.v1" | "public_log.v1" | null;
  limit?: number;
};

export type CancelRequestBody = {
  request_id: string;
};

export type Capabilities = {
  adapters: AdapterInfo[];
  build: BuildInfo;
  clocks: ClockDescriptor[];
  fixture: FixtureDescriptor;
  limits: ServiceLimits;
  operations: OperationInfo[];
  schema_digest: string;
  schema_version?: "diag.v1";
  unavailable_features: UnavailableFeature[];
};

export type ChatArmRequest = {
  capture_preset: string;
  payload_sha256: string;
  profile_generation: string;
  profile_id: string;
  request_id: string;
};

export type ChatArmResponse = {
  arm_handle: string;
  capture_preset: string;
  expires_in_ms: number;
  limits: ChatCaptureLimits;
  model_id: string;
  payload_sha256: string;
  profile_generation: string;
  profile_id: string;
  profile_sha256: string;
  request_id: string;
};

export type ChatRunReadRequest = {
  after?: string;
  limit?: number;
  run_id: string;
};

export type ChatRunReadResponse = {
  binding: ChatBinding;
  complete: boolean;
  delivery_complete: boolean;
  delivery_reason?: string | null;
  delivery_status: "pending" | "streaming" | "complete" | "incomplete" | "cancelled" | "failed";
  deltas?: ChatReplyDelta[];
  finish_reason?: string | null;
  generation_state?: "succeeded" | "failed" | "timed_out" | "cancelled" | "interrupted" | null;
  generation_terminal: boolean;
  next_cursor: string;
  reply_finished: boolean;
  reply_started: boolean;
  result_ready: boolean;
  run_id: string;
  schema_version?: "diag.v1";
  state: "accepted" | "running" | "succeeded" | "failed" | "timed_out" | "cancelling" | "cancelled" | "interrupted";
  terminal: boolean;
};

export type ChatStartRequest = {
  arm_handle: string;
  max_tokens?: number | null;
  messages: ChatMessage[];
  mode?: string | null;
  model: string;
  reasoning_effort?: string | null;
  request_id: string;
  seed?: number | null;
  stream?: boolean;
  stream_options?: ChatStreamOptions | null;
  temperature?: number | null;
  top_k?: number | null;
  top_p?: number | null;
};

export type ChatStartResponse = {
  binding: ChatBinding;
  run: RunRef;
};

export type EmptyRequest = Record<string, unknown>;

export type ErrorDetail = {
  code: string;
  details?: Record<string, string | number | boolean | null>;
  message: string;
  request_id?: string | null;
};

export type ErrorResponse = {
  error: ErrorDetail;
};

export type EventPage = {
  complete: boolean;
  dropped: LossSummary;
  high_seq: string;
  items: (StateEvent | TokenEvent | LayerBeginEvent | LayerEndEvent | CpuEvent | KernelEvent | CopyEvent | WaitEvent | CounterEvent | TensorEvent | ErrorEvent | GapEvent | ResultEvent)[];
  low_seq: string;
  next_cursor: string;
  run_id: string;
  scanned_through: string;
};

export type EventsReadRequest = {
  after?: string;
  kind?: "state" | "token" | "layer_begin" | "layer_end" | "cpu" | "kernel" | "copy" | "wait" | "counter" | "tensor" | "error" | "gap" | "result" | null;
  layer?: number | null;
  limit?: number;
  phase?: "run" | "prefill" | "decode" | "terminal" | null;
  position?: number | null;
  rank?: number | null;
  run_id: string;
  wait_ms?: number;
};

export type ResultReadRequest = {
  run_id: string;
};

export type ResultResponse = ReadyResult | NotReadyResult;

export type RunCancelRequest = {
  request_id: string;
  run_id: string;
};

export type RunPage = {
  items: RunSummary[];
  next_cursor?: string | null;
  total: number;
};

export type RunRef = {
  body_sha256: string;
  request_id: string;
  run_id: string;
  state: "accepted" | "running" | "succeeded" | "failed" | "timed_out" | "cancelling" | "cancelled" | "interrupted";
};

export type RunSnapshot = {
  coverage: Coverage;
  created_at: string;
  cursors: CursorState;
  descriptor: RunDescriptor;
  loss: LossSummary;
  request_id: string;
  result_ready: boolean;
  run_id: string;
  state: "accepted" | "running" | "succeeded" | "failed" | "timed_out" | "cancelling" | "cancelled" | "interrupted";
  stats: RunStats;
  terminal: boolean;
  terminal_event_seq?: string | null;
  terminal_reason?: string | null;
};

export type RunStartRequest = {
  limits?: RunLimits;
  preset: "sim_two_token_v1" | "raw_ids_v1";
  request_id: string;
  source: SimulatedSource | EngineSource;
};

export type RunStatusRequest = {
  run_id: string;
};

export type RunsListRequest = {
  cursor?: string;
  limit?: number;
  source?: "simulated" | "engine" | null;
  state?: "accepted" | "running" | "succeeded" | "failed" | "timed_out" | "cancelling" | "cancelled" | "interrupted" | null;
};
