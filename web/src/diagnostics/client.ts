/* Shared browser session and typed diagnostics v1 client.
 *
 * Operation methods map one-to-one to the single Python registry:
 *   capabilities() -> diag_v1_capabilities
 *   runsList()     -> diag_v1_runs_list
 *   runStart()     -> diag_v1_run_start
 *   runStatus()    -> diag_v1_run_status
 *   runCancel()    -> diag_v1_run_cancel
 *   eventsRead()   -> diag_v1_events_read
 *   resultRead()   -> diag_v1_result_read
 *   chatArm()      -> diag_v1_chat_arm
 *   chatStart()    -> diag_v1_chat_start
 *   chatRead()     -> diag_v1_chat_read
 *   artifactsList()  -> diag_v1_artifacts_list
 *   artifactImport() -> diag_v1_artifact_import
 *   artifactRead()   -> diag_v1_artifact_read
 * No storage, chat credentials, operator capability, absolute destination,
 * proxy or automatic mutation retry lives here.  The CSRF token returned by
 * the session exchange stays in React/client memory only.
 */
import type {
  ArtifactImportRequest,
  ArtifactPage,
  ArtifactReadRequest,
  ArtifactReadResponse,
  ArtifactRecord,
  ArtifactsListRequest,
  CancelRequestBody,
  Capabilities,
  ChatArmRequest,
  ChatArmResponse,
  ChatRunReadRequest,
  ChatRunReadResponse,
  ChatStartRequest,
  ChatStartResponse,
  ErrorResponse,
  EventPage,
  EventsReadRequest,
  ResultResponse,
  RunPage,
  RunRef,
  RunSnapshot,
  RunStartRequest,
  RunsListRequest,
} from './generated';

export class DiagnosticsApiError extends Error {
  status: number;
  code: string;
  requestId: string | null;
  details: Record<string, unknown>;

  constructor(
    status: number,
    code: string,
    message: string,
    requestId: string | null = null,
    details: Record<string, unknown> = {},
  ) {
    super(message);
    this.name = 'DiagnosticsApiError';
    this.status = status;
    this.code = code;
    this.requestId = requestId;
    this.details = details;
  }
}

export function isAbortError(err: unknown): boolean {
  return Boolean(
    err &&
      typeof err === 'object' &&
      'name' in err &&
      (err as { name?: string }).name === 'AbortError',
  );
}

export function isAuthError(err: unknown): err is DiagnosticsApiError {
  if (!(err instanceof DiagnosticsApiError)) return false;
  if (err.status === 401) return true;
  return (
    err.status === 403 &&
    ['unauthenticated', 'invalid_capability', 'bootstrap_invalid', 'csrf_invalid', 'session_expired'].includes(
      err.code,
    )
  );
}

export function errorText(err: unknown): string {
  if (err instanceof DiagnosticsApiError) return `${err.code}: ${err.message}`;
  if (err instanceof Error) return err.message;
  return String(err);
}

async function parseErrorResponse(res: Response): Promise<DiagnosticsApiError> {
  try {
    const data = (await res.json()) as Partial<ErrorResponse>;
    const detail = data && data.error;
    if (detail && typeof detail.code === 'string' && typeof detail.message === 'string') {
      return new DiagnosticsApiError(
        res.status,
        detail.code,
        detail.message,
        typeof detail.request_id === 'string' ? detail.request_id : null,
        detail.details && typeof detail.details === 'object' ? detail.details : {},
      );
    }
  } catch {
    // fall through to a safe status-only error
  }
  return new DiagnosticsApiError(res.status, `http_${res.status}`, `HTTP ${res.status}`);
}

export interface SessionResponse {
  schema_version: 'diag.v1';
  csrf_token: string;
  expires_in_ms: number;
}

export interface DiagnosticClientOptions {
  fetchImpl?: typeof fetch;
}

export interface ExpectedBindingHeaders {
  requestId?: string;
  chatId?: string;
  profileId?: string;
  profileGeneration?: string;
  profileSha256?: string;
  capturePreset?: string;
  payloadSha256?: string;
}

export interface RequestOptions {
  signal?: AbortSignal;
  headers?: Record<string, string>;
  expectedBinding?: ExpectedBindingHeaders;
}

function abortError(): Error {
  const error = new Error('The operation was aborted.');
  error.name = 'AbortError';
  return error;
}

export class DiagnosticClient {
  private csrf: string | null = null;
  private authEpoch = 0;
  private readonly fetchImpl: typeof fetch;

  constructor(options: DiagnosticClientOptions = {}) {
    this.fetchImpl = options.fetchImpl ?? ((input, init) => fetch(input, init));
  }

  hasSession(): boolean {
    return this.csrf !== null;
  }

  resetSession(): void {
    this.authEpoch += 1;
    this.csrf = null;
  }

  private async exchange(signal?: AbortSignal): Promise<SessionResponse> {
    const epoch = ++this.authEpoch;
    let res: Response;
    try {
      res = await this.fetchImpl('/diag/v1/session', {
        method: 'POST',
        credentials: 'same-origin',
        cache: 'no-store',
        headers: { 'Content-Type': 'application/json' },
        body: '{}',
        signal,
      });
    } catch (err) {
      if (isAbortError(err)) throw err;
      throw new Error(err instanceof Error ? err.message : String(err));
    }
    // Only a current, non-aborted exchange may install or clear session state.
    if (signal?.aborted || this.authEpoch !== epoch) throw abortError();
    if (!res.ok) {
      const error = await parseErrorResponse(res);
      if (signal?.aborted || this.authEpoch !== epoch) throw abortError();
      if (isAuthError(error)) this.csrf = null;
      throw error;
    }
    let data: SessionResponse;
    try {
      data = (await res.json()) as SessionResponse;
    } catch {
      throw new DiagnosticsApiError(502, 'invalid_session_response', 'session response was not valid JSON');
    }
    if (signal?.aborted || this.authEpoch !== epoch) throw abortError();
    if (!data || typeof data.csrf_token !== 'string' || data.csrf_token.length < 24) {
      throw new DiagnosticsApiError(502, 'invalid_session_response', 'session response did not include a CSRF token');
    }
    this.csrf = data.csrf_token;
    return data;
  }

  /** POST /diag/v1/session with the existing one-use bootstrap cookie. */
  async exchangeSession(signal?: AbortSignal): Promise<SessionResponse> {
    return this.exchange(signal);
  }

  private async request<T>(
    path: string,
    method: 'GET' | 'POST',
    body: unknown | undefined,
    options: RequestOptions = {},
  ): Promise<T> {
    const epoch = this.authEpoch;
    const headers: Record<string, string> = { ...(options.headers ?? {}) };
    let payload: string | undefined;
    if (method === 'POST') {
      if (!this.csrf) {
        throw new DiagnosticsApiError(401, 'unauthenticated', 'diagnostics session is not ready');
      }
      headers['Content-Type'] = 'application/json';
      headers['X-Q4SM-CSRF'] = this.csrf;
      payload = JSON.stringify(body ?? {});
    }
    let res: Response;
    try {
      res = await this.fetchImpl(path, {
        method,
        credentials: 'same-origin',
        cache: 'no-store',
        headers,
        body: payload,
        signal: options.signal,
      });
    } catch (err) {
      if (isAbortError(err)) throw err;
      throw new Error(err instanceof Error ? err.message : String(err));
    }
    if (!res.ok) {
      const error = await parseErrorResponse(res);
      if (isAuthError(error) && !options.signal?.aborted && this.authEpoch === epoch) {
        this.csrf = null;
      }
      throw error;
    }
    try {
      return (await res.json()) as T;
    } catch {
      throw new DiagnosticsApiError(502, 'invalid_service_response', 'diagnostics response was not valid JSON');
    }
  }

  // The seven typed operations, mapped one-to-one to the shared registry.
  capabilities(options: RequestOptions = {}): Promise<Capabilities> {
    return this.request<Capabilities>('/diag/v1/capabilities', 'GET', undefined, options);
  }

  runsList(
    args: Partial<RunsListRequest> = { limit: 20 },
    options: RequestOptions = {},
  ): Promise<RunPage> {
    const params: string[] = [];
    if (args.source !== undefined && args.source !== null) {
      params.push(`source=${encodeURIComponent(args.source)}`);
    }
    if (args.state !== undefined && args.state !== null) {
      params.push(`state=${encodeURIComponent(args.state)}`);
    }
    if (args.cursor !== undefined && args.cursor !== null) {
      params.push(`cursor=${encodeURIComponent(args.cursor)}`);
    }
    if (args.limit !== undefined && args.limit !== null) {
      params.push(`limit=${encodeURIComponent(String(args.limit))}`);
    }
    const suffix = params.length ? `?${params.join('&')}` : '';
    return this.request<RunPage>(`/diag/v1/runs${suffix}`, 'GET', undefined, options);
  }

  runStart(body: RunStartRequest, options: RequestOptions = {}): Promise<RunRef> {
    return this.request<RunRef>('/diag/v1/runs', 'POST', body, options);
  }

  runStatus(runId: string, options: RequestOptions = {}): Promise<RunSnapshot> {
    return this.request<RunSnapshot>(
      `/diag/v1/runs/${encodeURIComponent(runId)}`,
      'GET',
      undefined,
      options,
    );
  }

  runCancel(runId: string, body: CancelRequestBody, options: RequestOptions = {}): Promise<RunSnapshot> {
    const headers: Record<string, string> = { ...(options.headers ?? {}) };
    const expected = options.expectedBinding;
    if (expected) {
      const mapping: [keyof ExpectedBindingHeaders, string][] = [
        ['chatId', 'X-Q4SM-Expected-Chat-Id'],
        ['requestId', 'X-Q4SM-Expected-Request-Id'],
        ['profileId', 'X-Q4SM-Expected-Profile-Id'],
        ['profileGeneration', 'X-Q4SM-Expected-Profile-Generation'],
        ['profileSha256', 'X-Q4SM-Expected-Profile-Sha256'],
        ['capturePreset', 'X-Q4SM-Expected-Capture-Preset'],
        ['payloadSha256', 'X-Q4SM-Expected-Payload-Sha256'],
      ];
      for (const [field, header] of mapping) {
        const value = expected[field];
        if (typeof value === 'string' && value.length > 0) headers[header] = value;
      }
    }
    return this.request<RunSnapshot>(
      `/diag/v1/runs/${encodeURIComponent(runId)}/cancel`,
      'POST',
      body,
      { ...options, headers },
    );
  }

  eventsRead(
    runId: string,
    args: Partial<Omit<EventsReadRequest, 'run_id'>> = {},
    options: RequestOptions = {},
  ): Promise<EventPage> {
    const params: string[] = [];
    if (args.after !== undefined) params.push(`after=${encodeURIComponent(args.after)}`);
    if (args.limit !== undefined) params.push(`limit=${encodeURIComponent(String(args.limit))}`);
    if (args.wait_ms !== undefined) params.push(`wait_ms=${encodeURIComponent(String(args.wait_ms))}`);
    for (const field of ['phase', 'position', 'layer', 'rank', 'kind'] as const) {
      const value = args[field];
      if (value !== undefined && value !== null) {
        params.push(`${field}=${encodeURIComponent(String(value))}`);
      }
    }
    const suffix = params.length ? `?${params.join('&')}` : '';
    return this.request<EventPage>(
      `/diag/v1/runs/${encodeURIComponent(runId)}/events${suffix}`,
      'GET',
      undefined,
      options,
    );
  }

  resultRead(runId: string, options: RequestOptions = {}): Promise<ResultResponse> {
    return this.request<ResultResponse>(
      `/diag/v1/runs/${encodeURIComponent(runId)}/result`,
      'GET',
      undefined,
      options,
    );
  }

  chatArm(body: ChatArmRequest, options: RequestOptions = {}): Promise<ChatArmResponse> {
    return this.request<ChatArmResponse>('/diag/v1/chat/arms', 'POST', body, options);
  }

  chatStart(body: ChatStartRequest, options: RequestOptions = {}): Promise<ChatStartResponse> {
    return this.request<ChatStartResponse>('/diag/v1/chat/runs', 'POST', body, options);
  }

  chatRead(
    runId: string,
    args: Partial<Omit<ChatRunReadRequest, 'run_id'>> = {},
    options: RequestOptions = {},
  ): Promise<ChatRunReadResponse> {
    const params: string[] = [];
    if (args.after !== undefined) params.push(`after=${encodeURIComponent(args.after)}`);
    if (args.limit !== undefined) params.push(`limit=${encodeURIComponent(String(args.limit))}`);
    const suffix = params.length ? `?${params.join('&')}` : '';
    return this.request<ChatRunReadResponse>(
      `/diag/v1/chat/runs/${encodeURIComponent(runId)}${suffix}`,
      'GET',
      undefined,
      options,
    );
  }

  artifactsList(
    args: Partial<Omit<ArtifactsListRequest, 'format'>> & { format?: ArtifactsListRequest['format'] | null } = { limit: 20 },
    options: RequestOptions = {},
  ): Promise<ArtifactPage> {
    const params: string[] = [];
    if (args.format !== undefined && args.format !== null) params.push(`format=${encodeURIComponent(args.format)}`);
    if (args.cursor !== undefined) params.push(`cursor=${encodeURIComponent(args.cursor)}`);
    if (args.limit !== undefined) params.push(`limit=${encodeURIComponent(String(args.limit))}`);
    const suffix = params.length ? `?${params.join('&')}` : '';
    return this.request<ArtifactPage>(`/diag/v1/artifacts${suffix}`, 'GET', undefined, options);
  }

  artifactImport(body: ArtifactImportRequest, options: RequestOptions = {}): Promise<ArtifactRecord> {
    return this.request<ArtifactRecord>('/diag/v1/artifacts', 'POST', body, options);
  }

  artifactRead(args: ArtifactReadRequest, options: RequestOptions = {}): Promise<ArtifactReadResponse> {
    const params: string[] = [];
    if (args.part !== undefined && args.part !== null) params.push(`part=${encodeURIComponent(args.part)}`);
    if (args.offset !== undefined && args.offset !== null) params.push(`offset=${encodeURIComponent(args.offset)}`);
    if (args.length !== undefined && args.length !== null) params.push(`length=${encodeURIComponent(String(args.length))}`);
    const suffix = params.length ? `?${params.join('&')}` : '';
    return this.request<ArtifactReadResponse>(
      `/diag/v1/artifacts/${encodeURIComponent(args.artifact_id)}${suffix}`,
      'GET',
      undefined,
      options,
    );
  }
}
