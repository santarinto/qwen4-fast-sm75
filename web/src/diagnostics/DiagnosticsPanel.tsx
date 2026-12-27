import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type {
  Capabilities,
  ChatRunReadResponse,
  EventPage,
  MissingField,
  ResultResponse,
  RunRef,
  RunSnapshot,
  RunStartRequest,
  RunSummary,
  CancelRequestBody,
} from './generated';
import {
  DiagnosticClient,
  DiagnosticsApiError,
  errorText,
  isAbortError,
  isAuthError,
} from './client';

type AnyEvent = EventPage['items'][number];
type TokenEventLike = Extract<AnyEvent, { kind: 'token' }>;

interface PageMeta {
  low_seq: string;
  high_seq: string;
  complete: boolean;
  next_cursor: string;
  dropped: EventPage['dropped'];
}

interface EventGapRecovery {
  code: string;
  message: string;
  recoveryCursor: string;
  lowSeq?: string;
  highSeq?: string;
}

type RunState = RunSnapshot['state'];

interface CancelAck {
  state: RunState;
  terminal: boolean;
  highSeq: number;
}

const TERMINAL_RUN_STATES: ReadonlySet<RunState> = new Set([
  'succeeded',
  'failed',
  'timed_out',
  'cancelled',
  'interrupted',
]);

const RUN_STATE_RANK: Record<RunState, number> = {
  accepted: 0,
  running: 1,
  cancelling: 2,
  succeeded: 3,
  failed: 3,
  timed_out: 3,
  cancelled: 3,
  interrupted: 3,
};

const MAX_RECONCILE_ATTEMPTS = 4;

function isTerminalRunState(state: RunState): boolean {
  return TERMINAL_RUN_STATES.has(state);
}

type TerminalStateEvent = Extract<AnyEvent, { kind: 'state' }>;

function terminalStateEvent(events: AnyEvent[]): TerminalStateEvent | undefined {
  return events.find(
    (event): event is TerminalStateEvent => event.kind === 'state' && event.payload.terminal === true,
  );
}

function terminalEvidenceCovered(
  event: TerminalStateEvent,
  snapshot: RunSnapshot | null,
  result: ResultResponse | null,
): boolean {
  if (!snapshot || !snapshot.terminal || snapshot.state !== event.payload.state) return false;
  if (Number(snapshot.cursors.high_seq) < Number(event.seq)) return false;
  if (!result || result.status !== 'ready' || !('result' in result)) return false;
  if (result.result.run_id !== snapshot.run_id) return false;
  if (result.result.state !== event.payload.state) return false;
  if (result.result.terminal_event_seq !== event.seq) return false;
  return Number(snapshot.cursors.high_seq) >= Number(result.result.final_cursor);
}

export interface DiagnosticsPanelProps {
  client: DiagnosticClient;
  active: boolean;
  /** Session bootstrap/exchange transport; fixture adapter fetches /lab first, lab uses its existing cookie. */
  bootstrap: (signal?: AbortSignal) => Promise<void>;
  /** Optional immediate liveness check supplied by the Inspector mount. */
  isActive?: () => boolean;
  /** Optional immediate abort hook invoked when the Inspector mount closes. */
  registerAbort?: (handler: () => void) => () => void;
  variant?: 'lab' | 'inspector';
  /** Exact bound run selected by a shell Inspect action (immutable attempt target). */
  focusRunId?: string | null;
  focusNonce?: number;
  focusMeta?: {
    chatId?: string;
    requestId?: string;
    profileId?: string;
    profileGeneration?: string;
    profileSha256?: string;
    capturePreset?: string;
    payloadSha256?: string;
  } | null;
}

interface ExpectedBindingTarget {
  runId: string;
  chatId?: string;
  requestId?: string;
  profileId?: string;
  profileGeneration?: string;
  profileSha256?: string;
  capturePreset?: string;
  payloadSha256?: string;
}

type BindingGate = 'direct' | 'pending' | 'verified' | 'mismatch';

function expectedBindingComplete(expected: ExpectedBindingTarget): boolean {
  return Boolean(
    expected.runId &&
      expected.chatId &&
      expected.requestId &&
      expected.profileId &&
      expected.profileGeneration &&
      expected.profileSha256 &&
      expected.capturePreset &&
      expected.payloadSha256,
  );
}

function bindingMatchesExpected(
  binding: ChatRunReadResponse['binding'],
  expected: ExpectedBindingTarget,
): boolean {
  if (!expectedBindingComplete(expected)) return false;
  return (
    binding.run_id === expected.runId &&
    binding.chat_completion_id === expected.chatId &&
    binding.request_id === expected.requestId &&
    binding.profile_id === expected.profileId &&
    binding.profile_generation === expected.profileGeneration &&
    binding.profile_sha256 === expected.profileSha256 &&
    binding.capture_preset === expected.capturePreset &&
    binding.payload_sha256 === expected.payloadSha256
  );
}

function expectedMatchText(
  binding: ChatRunReadResponse['binding'],
  expected: ExpectedBindingTarget,
): string {
  return [
    `request=${String(binding.request_id === expected.requestId)}`,
    `chat=${String(binding.chat_completion_id === expected.chatId)}`,
    `profile_generation=${String(binding.profile_generation === expected.profileGeneration)}`,
    `profile_digest=${String(binding.profile_sha256 === expected.profileSha256)}`,
    `profile=${String(binding.profile_id === expected.profileId)}`,
    `preset=${String(binding.capture_preset === expected.capturePreset)}`,
    `payload=${String(binding.payload_sha256 === expected.payloadSha256)}`,
  ].join(' · ');
}

let uiCounter = 0;
function nextUiRequestId(prefix: string): string {
  uiCounter += 1;
  return `${prefix}-${Date.now()}-${uiCounter}`;
}

function missingText(items: MissingField[] | undefined): string {
  if (!items || items.length === 0) return '—';
  return items.map((item) => `${item.field}:${item.reason}`).join(', ');
}

function eventSummary(event: AnyEvent): string {
  switch (event.kind) {
    case 'state': {
      const p = event.payload;
      return `state=${p.state}${p.previous_state ? ` prev=${p.previous_state}` : ''}${p.terminal ? ' terminal=true' : ''}${p.reason ? ` reason=${p.reason}` : ''}`;
    }
    case 'token': {
      const p = event.payload;
      return `token_id=${p.token_id} output_index=${p.output_index} position=${p.position}`;
    }
    case 'cpu': {
      const p = event.payload;
      return `${p.semantic_operation} simulated logical tick [${p.timing.start_ns}, ${p.timing.end_ns}] method=${p.timing.method}`;
    }
    case 'layer_begin': {
      const p = event.payload;
      return `layer=${p.layer} ${p.semantic_operation} rank=${p.rank} positions=${p.position_start}..${p.position_end} start_tick=${p.started_at_ns}`;
    }
    case 'layer_end': {
      const p = event.payload;
      return `layer=${p.layer} ${p.semantic_operation} rank=${p.rank} positions=${p.position_start}..${p.position_end} simulated tick [${p.timing.start_ns}, ${p.timing.end_ns}]`;
    }
    case 'copy': {
      const p = event.payload;
      return `copy ${p.direction} bytes=${p.bytes} ${p.source} -> ${p.destination} simulated tick [${p.timing.start_ns}, ${p.timing.end_ns}]`;
    }
    case 'gap': {
      const p = event.payload;
      return `gap scope=${p.scope} reason=${p.reason} dropped=${p.dropped_count} kinds=${(p.dropped_kinds ?? []).join(',') || '—'}`;
    }
    case 'error': {
      const p = event.payload;
      return `error ${p.code}: ${p.message}`;
    }
    default:
      return JSON.stringify(event.payload);
  }
}

function formatList(values: string[] | undefined): string {
  if (!values || values.length === 0) return '—';
  return values.join(', ');
}

export default function DiagnosticsPanel({
  client,
  active,
  bootstrap,
  isActive,
  registerAbort,
  variant = 'lab',
  focusRunId = null,
  focusNonce = 0,
  focusMeta = null,
}: DiagnosticsPanelProps) {
  const [sessionReady, setSessionReady] = useState(false);
  const [bootInFlight, setBootInFlight] = useState(false);
  const [bootFailed, setBootFailed] = useState(false);
  const [bootError, setBootError] = useState<string | null>(null);
  const [capabilities, setCapabilities] = useState<Capabilities | null>(null);
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [selectedRunId, setSelectedRunId] = useState('');
  const [snapshot, setSnapshot] = useState<RunSnapshot | null>(null);
  const [events, setEvents] = useState<AnyEvent[]>([]);
  const [result, setResult] = useState<ResultResponse | null>(null);
  const [pageMeta, setPageMeta] = useState<PageMeta | null>(null);
  const [eventGap, setEventGap] = useState<EventGapRecovery | null>(null);
  const [follow, setFollow] = useState(true);
  const [requestId, setRequestId] = useState(() => nextUiRequestId('ui-start'));
  const [rawInputIds, setRawInputIds] = useState('101,102,103');
  const [maxNewTokens, setMaxNewTokens] = useState('2');
  const [actionError, setActionError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [catchingUp, setCatchingUp] = useState(false);
  const [chatRead, setChatRead] = useState<ChatRunReadResponse | null>(null);
  const [chatReadError, setChatReadError] = useState<string | null>(null);
  const [chatReadMissing, setChatReadMissing] = useState(false);
  const [inspectTarget, setInspectTarget] = useState<ExpectedBindingTarget | null>(null);
  const [bindingMismatch, setBindingMismatch] = useState(false);

  const activeRef = useRef(active);
  activeRef.current = active;
  const cursorRef = useRef('0');
  const followRef = useRef(true);
  const selectedRef = useRef('');
  const selectedEpochRef = useRef(0);
  const snapshotRef = useRef<RunSnapshot | null>(null);
  const resultRef = useRef<ResultResponse | null>(null);
  const pageMetaRef = useRef<PageMeta | null>(null);
  const cancelAckRef = useRef<Map<string, CancelAck>>(new Map());
  const mountGenRef = useRef(0);
  const bootAbortRef = useRef<AbortController | null>(null);
  const bootGenRef = useRef(0);
  const focusNonceRef = useRef(-1);
  const appliedFocusKeyRef = useRef('');
  const liveControllersRef = useRef<Set<AbortController>>(new Set());
  const runsQueueRef = useRef<{ gen: number; tail: Promise<void> }>({
    gen: 0,
    tail: Promise.resolve(),
  });
  const selectedQueueRef = useRef<{ gen: number; runId: string; tail: Promise<void> }>({
    gen: 0,
    runId: '',
    tail: Promise.resolve(),
  });
  followRef.current = follow;
  selectedRef.current = selectedRunId;

  const bindingGate: BindingGate = !inspectTarget
    ? 'direct'
    : bindingMismatch || !expectedBindingComplete(inspectTarget)
      ? 'mismatch'
      : chatRead && bindingMatchesExpected(chatRead.binding, inspectTarget)
        ? 'verified'
        : chatRead || chatReadMissing || chatReadError
          ? 'mismatch'
          : 'pending';
  const evidenceLocked = bindingGate === 'pending' || bindingGate === 'mismatch';

  useEffect(() => {
    if (!evidenceLocked) return;
    cursorRef.current = '0';
    snapshotRef.current = null;
    resultRef.current = null;
    pageMetaRef.current = null;
    setEvents([]);
    setSnapshot(null);
    setResult(null);
    setPageMeta(null);
    setEventGap(null);
    setCatchingUp(false);
  }, [evidenceLocked]);

  const isAlive = useCallback(
    () => activeRef.current && (isActive ? isActive() : true),
    [isActive],
  );

  const isCurrentGen = useCallback(
    (gen: number) => gen === mountGenRef.current && isAlive(),
    [isAlive],
  );

  const trackController = useCallback(() => {
    const controller = new AbortController();
    liveControllersRef.current.add(controller);
    return controller;
  }, []);

  const releaseController = useCallback((controller: AbortController) => {
    liveControllersRef.current.delete(controller);
  }, []);

  const abortAllLive = useCallback(() => {
    for (const controller of liveControllersRef.current) controller.abort();
    liveControllersRef.current.clear();
  }, []);

  const invalidateMountGeneration = useCallback(() => {
    mountGenRef.current += 1;
    const gen = mountGenRef.current;
    abortAllLive();
    runsQueueRef.current = { gen, tail: Promise.resolve() };
    selectedQueueRef.current = { gen, runId: '', tail: Promise.resolve() };
    setBusy(false);
    if (selectedRef.current) setCatchingUp(true);
  }, [abortAllLive]);

  useEffect(() => {
    if (!registerAbort) return undefined;
    return registerAbort(() => {
      bootGenRef.current += 1;
      bootAbortRef.current?.abort();
      bootAbortRef.current = null;
      invalidateMountGeneration();
    });
  }, [invalidateMountGeneration, registerAbort]);

  const handleAuthFailure = useCallback(
    (err: unknown) => {
      client.resetSession();
      invalidateMountGeneration();
      setSessionReady(false);
      setBootFailed(true);
      setBootError(`Session failed: ${errorText(err)}`);
    },
    [client, invalidateMountGeneration],
  );

  const runBootstrap = useCallback(
    async (deliberate = false): Promise<void> => {
      if (!isAlive() || bootAbortRef.current) return;
      const gen = ++bootGenRef.current;
      const controller = new AbortController();
      bootAbortRef.current = controller;
      setBootInFlight(true);
      if (deliberate) {
        client.resetSession();
        setBootError(null);
        setActionError(null);
        setBootFailed(false);
      }
      try {
        await bootstrap(controller.signal);
        if (!isAlive() || gen !== bootGenRef.current) return;
        const capData = await client.capabilities({ signal: controller.signal });
        if (!isAlive() || gen !== bootGenRef.current) return;
        setCapabilities(capData);
        setSessionReady(true);
        setBootFailed(false);
        setBootError(null);
      } catch (err) {
        if (isAbortError(err)) return;
        if (!isAlive() || gen !== bootGenRef.current) return;
        if (isAuthError(err)) client.resetSession();
        setSessionReady(false);
        setBootFailed(true);
        setBootError(errorText(err));
      } finally {
        if (gen === bootGenRef.current) {
          bootAbortRef.current = null;
          setBootInFlight(false);
        }
      }
    },
    [bootstrap, client, isAlive],
  );

  useEffect(() => {
    if (!active) {
      bootGenRef.current += 1;
      bootAbortRef.current?.abort();
      bootAbortRef.current = null;
      invalidateMountGeneration();
      setBootInFlight(false);
      return undefined;
    }
    if (!sessionReady && !bootFailed && !bootInFlight) {
      void runBootstrap(false);
    }
    return undefined;
  }, [active, bootFailed, bootInFlight, invalidateMountGeneration, runBootstrap, sessionReady]);

  const readRuns = useCallback(
    (signal?: AbortSignal): Promise<void> => {
      const gen = mountGenRef.current;
      if (signal?.aborted || !isCurrentGen(gen)) return Promise.resolve();
      let queue = runsQueueRef.current;
      if (queue.gen !== gen) {
        queue = { gen, tail: Promise.resolve() };
        runsQueueRef.current = queue;
      }
      const task = queue.tail.then(async () => {
        if (!isCurrentGen(gen) || signal?.aborted) return;
        const page = await client.runsList({ limit: 20 }, { signal });
        if (!isCurrentGen(gen) || signal?.aborted) return;
        setRuns(page.items);
      });
      queue.tail = task.catch(() => undefined);
      return task;
    },
    [client, isCurrentGen],
  );

  const refreshRunsInBackground = useCallback(
    (gen: number) => {
      if (!isCurrentGen(gen)) return;
      const controller = trackController();
      void readRuns(controller.signal)
        .catch((err) => {
          if (isAbortError(err) || !isCurrentGen(gen)) return;
          if (isAuthError(err)) handleAuthFailure(err);
          else setActionError(errorText(err));
        })
        .finally(() => releaseController(controller));
    },
    [handleAuthFailure, isCurrentGen, readRuns, releaseController, trackController],
  );

  useEffect(() => {
    if (!active || !sessionReady) return undefined;
    const effectGen = mountGenRef.current;
    let stopped = false;
    let timer = 0;
    let inFlight: AbortController | null = null;
    const schedule = (delay: number) => {
      if (!stopped) timer = window.setTimeout(() => void tick(), delay);
    };
    const tick = async () => {
      if (stopped || inFlight || !isCurrentGen(effectGen)) return;
      inFlight = trackController();
      try {
        await readRuns(inFlight.signal);
      } catch (err) {
        if (isAbortError(err)) return;
        if (!stopped && isCurrentGen(effectGen)) {
          if (isAuthError(err)) handleAuthFailure(err);
        }
      } finally {
        if (inFlight) releaseController(inFlight);
        inFlight = null;
        schedule(500);
      }
    };
    schedule(0);
    return () => {
      stopped = true;
      window.clearTimeout(timer);
      if (inFlight) {
        inFlight.abort();
        releaseController(inFlight);
      }
    };
  }, [active, handleAuthFailure, isCurrentGen, readRuns, releaseController, sessionReady, trackController]);

  const selectRun = useCallback((runId: string, target: ExpectedBindingTarget | null = null) => {
    selectedRef.current = runId;
    selectedEpochRef.current += 1;
    cursorRef.current = '0';
    snapshotRef.current = null;
    resultRef.current = null;
    pageMetaRef.current = null;
    selectedQueueRef.current = { gen: mountGenRef.current, runId: '', tail: Promise.resolve() };
    setSelectedRunId(runId);
    setEvents([]);
    setSnapshot(null);
    setResult(null);
    setPageMeta(null);
    setEventGap(null);
    setActionError(null);
    setFollow(true);
    setCatchingUp(false);
    setChatRead(null);
    setChatReadError(null);
    setChatReadMissing(false);
    setInspectTarget(target);
    setBindingMismatch(false);
  }, []);

  useEffect(() => {
    if (!active || !sessionReady || !focusRunId) return;
    const focusKey = `${focusNonce}:${focusRunId}`;
    if (appliedFocusKeyRef.current === focusKey) return;
    appliedFocusKeyRef.current = focusKey;
    focusNonceRef.current = focusNonce;
    // A saved reply Inspect target must carry the complete immutable binding.
    // Missing fields remain in the target so the gate fails closed.
    const target: ExpectedBindingTarget = {
      runId: focusRunId,
      chatId: focusMeta?.chatId,
      requestId: focusMeta?.requestId,
      profileId: focusMeta?.profileId,
      profileGeneration: focusMeta?.profileGeneration,
      profileSha256: focusMeta?.profileSha256,
      capturePreset: focusMeta?.capturePreset,
      payloadSha256: focusMeta?.payloadSha256,
    };
    selectRun(focusRunId, target);
  }, [active, focusMeta, focusNonce, focusRunId, selectRun, sessionReady]);

  const mergeEvents = useCallback((incoming: AnyEvent[]) => {
    setEvents((prev) => {
      const bySeq = new Map<string, AnyEvent>();
      for (const event of prev) bySeq.set(event.seq, event);
      for (const event of incoming) bySeq.set(event.seq, event);
      return [...bySeq.values()].sort((a, b) => Number(a.seq) - Number(b.seq));
    });
  }, []);

  const applyEventsPage = useCallback(
    (page: EventPage, gap: EventGapRecovery | null): void => {
      const pageCursor = Number(page.next_cursor);
      const currentCursor = Number(cursorRef.current);
      if (pageCursor >= currentCursor) {
        cursorRef.current = page.next_cursor;
        const meta: PageMeta = {
          low_seq: page.low_seq,
          high_seq: page.high_seq,
          complete: page.complete,
          next_cursor: page.next_cursor,
          dropped: page.dropped,
        };
        pageMetaRef.current = meta;
        if (page.items.length > 0) mergeEvents(page.items);
        setPageMeta(meta);
      }
      if (gap) setEventGap(gap);
      // A terminal event must never sit beside an older running snapshot/result
      // with Cancel enabled while the result read is pending or fails.
      const terminalEvent = terminalStateEvent(page.items);
      if (
        terminalEvent &&
        !terminalEvidenceCovered(terminalEvent, snapshotRef.current, resultRef.current)
      ) {
        setCatchingUp(true);
      }
    },
    [mergeEvents],
  );

  const isSnapshotFresh = useCallback((next: RunSnapshot): boolean => {
    const cur = snapshotRef.current;
    if (cur && cur.run_id === next.run_id) {
      if (Number(next.cursors.high_seq) < Number(cur.cursors.high_seq)) return false;
      if (cur.terminal && !next.terminal) return false;
      if (cur.terminal && next.terminal && cur.state !== next.state) return false;
      if (RUN_STATE_RANK[next.state] < RUN_STATE_RANK[cur.state]) return false;
      if (cur.state === 'cancelled' && next.state !== 'cancelled') return false;
    }
    const ack = cancelAckRef.current.get(next.run_id);
    if (ack) {
      if (Number(next.cursors.high_seq) < ack.highSeq) return false;
      if (ack.terminal && !next.terminal) return false;
      if (RUN_STATE_RANK[next.state] < RUN_STATE_RANK[ack.state]) return false;
      if (ack.state === 'cancelled' && next.state !== 'cancelled') return false;
      if (ack.state === 'cancelling' && (next.state === 'accepted' || next.state === 'running')) {
        return false;
      }
    }
    return true;
  }, []);

  const isObservationConsistent = useCallback(
    (snap: RunSnapshot, res: ResultResponse, followActive: boolean): boolean => {
      const meta = pageMetaRef.current;
      if ('result' in res) {
        if (res.result.run_id !== snap.run_id) return false;
        if (!snap.terminal || !snap.result_ready) return false;
        if (snap.state !== res.result.state) return false;
        if (
          snap.terminal_event_seq != null &&
          snap.terminal_event_seq !== res.result.terminal_event_seq
        ) {
          return false;
        }
        if (Number(snap.cursors.high_seq) < Number(res.result.final_cursor)) return false;
        if (followActive) {
          if (!meta || !meta.complete) return false;
          if (Number(meta.next_cursor) < Number(res.result.final_cursor)) return false;
          if (Number(meta.high_seq) < Number(res.result.terminal_event_seq)) return false;
        }
        return true;
      }
      if (snap.terminal) return false;
      if (res.run_id !== snap.run_id) return false;
      if (isTerminalRunState(res.state)) return false;
      if (res.state !== snap.state) return false;
      if (followActive && meta?.complete) return false;
      return true;
    },
    [],
  );

  const refreshSelectedOnce = useCallback(
    async (runId: string, signal: AbortSignal, gen: number, epoch: number): Promise<void> => {
      const shouldApply = () =>
        isCurrentGen(gen) &&
        !signal.aborted &&
        selectedRef.current === runId &&
        selectedEpochRef.current === epoch;
      if (!shouldApply()) return;
      for (let attempt = 0; attempt < MAX_RECONCILE_ATTEMPTS; attempt += 1) {
        if (!shouldApply()) return;
        const nextSnapshot = await client.runStatus(runId, { signal });
        if (!shouldApply()) return;
        if (!isSnapshotFresh(nextSnapshot)) {
          setCatchingUp(true);
          continue;
        }
        const readEvents = followRef.current;
        if (readEvents) {
          let requestCursor = cursorRef.current;
          let gapNotice: EventGapRecovery | null = null;
          let pageReceived = false;
          let lastGapError: unknown = null;
          for (let gapAttempt = 0; gapAttempt < 2; gapAttempt += 1) {
            if (!shouldApply()) return;
            try {
              const page = await client.eventsRead(
                runId,
                { after: requestCursor, limit: 64, wait_ms: 0 },
                { signal },
              );
              if (!shouldApply()) return;
              applyEventsPage(page, gapNotice);
              pageReceived = true;
              break;
            } catch (err) {
              if (isAbortError(err)) throw err;
              if (err instanceof DiagnosticsApiError && err.status === 410) {
                const details = err.details;
                const rawRecovery = details.recovery_cursor;
                const recoveryCursor =
                  typeof rawRecovery === 'string' || typeof rawRecovery === 'number'
                    ? String(rawRecovery)
                    : null;
                if (err.code === 'stale_cursor' && recoveryCursor !== null) {
                  if (!shouldApply()) return;
                  gapNotice = {
                    code: err.code,
                    message: err.message,
                    recoveryCursor,
                    lowSeq:
                      details.low_seq !== undefined && details.low_seq !== null
                        ? String(details.low_seq)
                        : undefined,
                    highSeq:
                      details.high_seq !== undefined && details.high_seq !== null
                        ? String(details.high_seq)
                        : undefined,
                  };
                  requestCursor = recoveryCursor;
                  lastGapError = err;
                  continue;
                }
              }
              throw err;
            }
          }
          if (!pageReceived) throw lastGapError ?? new Error('events observation produced no page');
        }
        if (!shouldApply()) return;
        if (!isSnapshotFresh(nextSnapshot)) {
          setCatchingUp(true);
          continue;
        }
        const nextResult = await client.resultRead(runId, { signal });
        if (!shouldApply()) return;
        if (!isSnapshotFresh(nextSnapshot)) {
          setCatchingUp(true);
          continue;
        }
        if (!isObservationConsistent(nextSnapshot, nextResult, readEvents)) {
          setCatchingUp(true);
          continue;
        }
        snapshotRef.current = nextSnapshot;
        resultRef.current = nextResult;
        setSnapshot(nextSnapshot);
        setResult(nextResult);
        setCatchingUp(false);
        return;
      }
      // Bounded retries exhausted: keep the last consistent view, retain valid
      // event progress and present an explicit catching-up state while polling continues.
      if (shouldApply()) setCatchingUp(true);
    },
    [applyEventsPage, client, isCurrentGen, isObservationConsistent, isSnapshotFresh],
  );

  const enqueueSelected = useCallback(
    (runId: string, signal: AbortSignal): Promise<void> => {
      const gen = mountGenRef.current;
      const epoch = selectedEpochRef.current;
      if (!isCurrentGen(gen) || signal.aborted) return Promise.resolve();
      let queue = selectedQueueRef.current;
      if (queue.gen !== gen || queue.runId !== runId) {
        queue = { gen, runId, tail: Promise.resolve() };
        selectedQueueRef.current = queue;
      }
      const task = queue.tail.then(() =>
        refreshSelectedOnce(runId, signal, gen, epoch),
      );
      queue.tail = task.catch(() => undefined);
      return task;
    },
    [isCurrentGen, refreshSelectedOnce],
  );

  useEffect(() => {
    if (!active || !sessionReady || !selectedRunId) return undefined;
    // Do not fetch selected-run evidence until a saved-reply target binding is verified.
    if (bindingGate !== 'direct' && bindingGate !== 'verified') return undefined;
    const effectGen = mountGenRef.current;
    let stopped = false;
    let timer = 0;
    let inFlight: AbortController | null = null;
    const runId = selectedRunId;
    const schedule = (delay: number) => {
      if (!stopped) timer = window.setTimeout(() => void tick(), delay);
    };
    const tick = async () => {
      if (
        stopped ||
        inFlight ||
        !isCurrentGen(effectGen) ||
        selectedRef.current !== runId
      ) {
        return;
      }
      inFlight = trackController();
      try {
        await enqueueSelected(runId, inFlight.signal);
      } catch (err) {
        if (isAbortError(err)) return;
        if (!stopped && isCurrentGen(effectGen) && selectedRef.current === runId) {
          if (isAuthError(err)) handleAuthFailure(err);
          else setActionError(errorText(err));
        }
      } finally {
        if (inFlight) releaseController(inFlight);
        inFlight = null;
        schedule(250);
      }
    };
    schedule(0);
    return () => {
      stopped = true;
      window.clearTimeout(timer);
      if (inFlight) {
        inFlight.abort();
        releaseController(inFlight);
      }
    };
  }, [
    active,
    bindingGate,
    enqueueSelected,
    follow,
    handleAuthFailure,
    isCurrentGen,
    releaseController,
    selectedRunId,
    sessionReady,
    trackController,
  ]);

  useEffect(() => {
    if (!active || !sessionReady || !selectedRunId) {
      setChatRead(null);
      setChatReadError(null);
      setChatReadMissing(false);
      return undefined;
    }
    const effectGen = mountGenRef.current;
    let stopped = false;
    let timer = 0;
    let inFlight: AbortController | null = null;
    const runId = selectedRunId;
    const schedule = (delay: number) => {
      if (!stopped) timer = window.setTimeout(() => void tick(), delay);
    };
    const tick = async () => {
      if (stopped || inFlight || !isCurrentGen(effectGen) || selectedRef.current !== runId) return;
      inFlight = trackController();
      try {
        const binding = await client.chatRead(runId, { after: '0', limit: 64 }, { signal: inFlight.signal });
        if (!isCurrentGen(effectGen) || selectedRef.current !== runId || inFlight.signal.aborted) return;
        setChatRead(binding);
        setChatReadError(null);
        setChatReadMissing(false);
      } catch (err) {
        if (isAbortError(err)) return;
        if (!isCurrentGen(effectGen) || selectedRef.current !== runId) return;
        if (err instanceof DiagnosticsApiError && err.status === 404) {
          setChatRead(null);
          setChatReadError(null);
          setChatReadMissing(true);
        } else if (isAuthError(err)) {
          handleAuthFailure(err);
        } else {
          setChatRead(null);
          setChatReadError(errorText(err));
        }
      } finally {
        if (inFlight) releaseController(inFlight);
        inFlight = null;
        if (!stopped) schedule(400);
      }
    };
    schedule(0);
    return () => {
      stopped = true;
      window.clearTimeout(timer);
      if (inFlight) {
        inFlight.abort();
        releaseController(inFlight);
      }
    };
  }, [
    active,
    client,
    handleAuthFailure,
    isCurrentGen,
    releaseController,
    selectedRunId,
    sessionReady,
    trackController,
  ]);

  const recordCancelAck = useCallback((runId: string, next: RunSnapshot): void => {
    const candidate: CancelAck = {
      state: next.state,
      terminal: next.terminal,
      highSeq: Number(next.cursors.high_seq),
    };
    const existing = cancelAckRef.current.get(runId);
    if (existing) {
      if (existing.terminal && !candidate.terminal) return;
      if (RUN_STATE_RANK[candidate.state] < RUN_STATE_RANK[existing.state]) return;
      if (candidate.highSeq < existing.highSeq) return;
    }
    cancelAckRef.current.set(runId, candidate);
  }, []);

  const startRun = async () => {
    const gen = mountGenRef.current;
    if (!isCurrentGen(gen)) return;
    setBusy(true);
    setActionError(null);
    const controller = trackController();
    try {
      const body: RunStartRequest = {
        request_id: requestId,
        source: { kind: 'simulated', adapter: 'simulator', version: '1.0.0' },
        preset: 'sim_two_token_v1',
      };
      const ref = (await client.runStart(body, { signal: controller.signal })) as RunRef;
      if (!isCurrentGen(gen) || controller.signal.aborted) return;
      selectRun(ref.run_id);
      refreshRunsInBackground(gen);
    } catch (err) {
      if (isAbortError(err) || !isCurrentGen(gen)) return;
      if (isAuthError(err)) handleAuthFailure(err);
      else setActionError(errorText(err));
    } finally {
      releaseController(controller);
      if (isCurrentGen(gen)) setBusy(false);
    }
  };

  const startIqRun = async () => {
    const gen = mountGenRef.current;
    if (!isCurrentGen(gen)) return;
    setBusy(true);
    setActionError(null);
    const controller = trackController();
    try {
      const parts = rawInputIds.split(',').map((part) => part.trim());
      if (
        parts.length < 1 ||
        parts.length > 16 ||
        parts.some((part) => !/^(0|[1-9][0-9]*)$/.test(part))
      ) {
        throw new Error('Raw input IDs must be 1..16 comma-separated non-negative decimal integers');
      }
      const ids = parts.map(Number);
      if (ids.some((id) => !Number.isSafeInteger(id) || id < 0 || id > 1_000_000_000)) {
        throw new Error('Raw input IDs must be within 0..1000000000');
      }
      const maxNew = Number(maxNewTokens);
      if (!Number.isInteger(maxNew) || maxNew < 1 || maxNew > 8) {
        throw new Error('Max new tokens must be an integer from 1 to 8');
      }
      const body: RunStartRequest = {
        request_id: requestId,
        source: {
          kind: 'engine',
          engine: 'iq_stdio',
          input_ids: ids,
          max_new_tokens: maxNew,
        },
        preset: 'raw_ids_v1',
      };
      const ref = (await client.runStart(body, { signal: controller.signal })) as RunRef;
      if (!isCurrentGen(gen) || controller.signal.aborted) return;
      selectRun(ref.run_id);
      refreshRunsInBackground(gen);
    } catch (err) {
      if (isAbortError(err) || !isCurrentGen(gen)) return;
      if (isAuthError(err)) handleAuthFailure(err);
      else setActionError(errorText(err));
    } finally {
      releaseController(controller);
      if (isCurrentGen(gen)) setBusy(false);
    }
  };

  const cancelRun = async () => {
    const targetRunId = selectedRef.current;
    if (!targetRunId) return;
    if (inspectTarget && bindingGate !== 'verified') return;
    const gen = mountGenRef.current;
    if (!isCurrentGen(gen)) return;
    setBusy(true);
    setActionError(null);
    const controller = trackController();
    try {
      const body: CancelRequestBody = { request_id: nextUiRequestId('ui-cancel') };
      const expectedBinding =
        inspectTarget && bindingGate === 'verified'
          ? {
              requestId: inspectTarget.requestId,
              chatId: inspectTarget.chatId,
              profileId: inspectTarget.profileId,
              profileGeneration: inspectTarget.profileGeneration,
              profileSha256: inspectTarget.profileSha256,
              capturePreset: inspectTarget.capturePreset,
              payloadSha256: inspectTarget.payloadSha256,
            }
          : undefined;
      const next = await client.runCancel(targetRunId, body, {
        signal: controller.signal,
        expectedBinding,
      });
      if (!isCurrentGen(gen) || controller.signal.aborted) return;
      const fresh = isSnapshotFresh(next);
      recordCancelAck(targetRunId, next);
      if (selectedRef.current === targetRunId) {
        if (fresh) {
          snapshotRef.current = next;
          setSnapshot(next);
        } else {
          setCatchingUp(true);
        }
        const readyResult =
          resultRef.current?.status === 'ready' && resultRef.current.result.run_id === targetRunId;
        if ((next.terminal || !fresh) && !readyResult) setCatchingUp(true);
      }
    } catch (err) {
      if (isAbortError(err) || !isCurrentGen(gen)) return;
      if (isAuthError(err)) handleAuthFailure(err);
      else if (
        inspectTarget &&
        err instanceof DiagnosticsApiError &&
        ((err.status === 409 && err.code === 'binding_mismatch') || err.status === 404)
      ) {
        setBindingMismatch(true);
        setActionError(
          `Cancellation blocked (${err.code}): the saved reply binding no longer matches this run. Evidence is hidden and actions are disabled; select the run directly to inspect it.`,
        );
      } else setActionError(errorText(err));
    } finally {
      releaseController(controller);
      if (isCurrentGen(gen)) setBusy(false);
    }
  };

  const manualRefresh = async () => {
    const gen = mountGenRef.current;
    if (!isCurrentGen(gen)) return;
    setActionError(null);
    const runsController = trackController();
    try {
      await readRuns(runsController.signal);
      if (!isCurrentGen(gen) || runsController.signal.aborted) return;
      if (selectedRef.current) {
        const selectedController = trackController();
        try {
          if (!isCurrentGen(gen) || selectedController.signal.aborted) return;
          await enqueueSelected(selectedRef.current, selectedController.signal);
        } finally {
          releaseController(selectedController);
        }
      }
    } catch (err) {
      if (isAbortError(err) || !isCurrentGen(gen)) return;
      if (isAuthError(err)) handleAuthFailure(err);
      else setActionError(errorText(err));
    } finally {
      releaseController(runsController);
    }
  };

  const tokenEvents = useMemo(
    () =>
      events
        .filter((event): event is TokenEventLike => event.kind === 'token')
        .sort((a, b) => Number(a.seq) - Number(b.seq)),
    [events],
  );

  const inputIds = snapshot?.descriptor.input_ids ?? capabilities?.fixture.input_ids ?? [101, 102];
  const outputPositions = snapshot?.coverage.positions ?? [0, 1, 2, 3];
  const visibleEvents = events.length > 200 ? events.slice(-200) : events;
  const terminal = snapshot?.terminal ?? false;
  const cancelling = snapshot?.state === 'cancelling';
  const hasSession = sessionReady || client.hasSession();
  // Derived from the rendered events as well as the explicit flag so terminal
  // evidence and the catching-up/Cancel-disabled state update in the same render.
  const terminalEvent = terminalStateEvent(events);
  const terminalEvidencePending = Boolean(
    terminalEvent && !terminalEvidenceCovered(terminalEvent, snapshot, result),
  );
  const showCatchingUp = catchingUp || terminalEvidencePending;
  const cancelDisabled =
    busy ||
    !hasSession ||
    !selectedRunId ||
    !snapshot ||
    terminal ||
    cancelling ||
    showCatchingUp ||
    evidenceLocked;
  const iqRun = snapshot?.descriptor.adapter === 'iq_stdio';
  const iqAdapter = capabilities?.adapters.find((adapter) => adapter.adapter.endsWith('iq_stdio'));
  const coreOperations = capabilities ? capabilities.operations.filter((op) => !op.name.startsWith('chat_')) : [];
  const chatOperations = capabilities ? capabilities.operations.filter((op) => op.name.startsWith('chat_')) : [];

  return (
    <>
      <div className="lab-badges" data-testid="source-badges">
        <span className="lab-badge warn">
          {iqRun ? 'FAKE IQ STDIO CHILD — NOT A REAL MODEL OR WORKER' : 'SIMULATED SOURCE — NOT A MODEL RUN'}
        </span>
        <span className="lab-badge">
          {iqRun
            ? 'evidence: synthetic fake-child wire output · live-unverified'
            : 'evidence: simulated'}
        </span>
        <span className="lab-badge">capture: plain</span>
        <span className="lab-badge">kernel timing: unavailable (unsupported)</span>
        <span className="lab-badge">
          {iqRun
            ? 'service monotonic observation stamps only · no layer/device timing'
            : 'simulated logical ticks only · no speed claims'}
        </span>
      </div>

      {!selectedRunId && (
        <div className="lab-missing" data-testid="inspector-empty-reasons">
          No run selected. Missing evidence reasons: no bound chat reply selected; native layer/device timing is
          unsupported for the offline fake CPU fixture; GPU/model weights and prompt text are not applicable or stored;
          no live model, GPU or timing claim is fabricated. Open Runs or use Inspect on a bound assistant message.
        </div>
      )}

      {bootError && (
        <div className="lab-error" role="alert" data-testid="boot-error">
          Lab session unavailable: {bootError}{' '}
          <button
            type="button"
            className="lab-btn"
            data-testid="reconnect-button"
            onClick={() => void runBootstrap(true)}
            disabled={bootInFlight}
          >
            {bootInFlight ? 'Reconnecting…' : 'Reconnect'}
          </button>
        </div>
      )}
      {actionError && (
        <div className="lab-error" role="alert" data-testid="action-error">
          {actionError}
        </div>
      )}
      {inspectTarget && evidenceLocked && (
        <section
          className="lab-panel"
          data-testid="binding-gate"
          data-gate-state={bindingGate}
          aria-labelledby="binding-gate-heading"
        >
          <h2 id="binding-gate-heading">Saved reply binding verification</h2>
          <p
            className={bindingGate === 'mismatch' ? 'lab-error' : 'lab-sub'}
            role="status"
            data-testid="binding-gate-message"
          >
            {bindingGate === 'pending'
              ? `Verifying saved reply run ${inspectTarget.runId} against its exact attempt, chat ID, profile generation and digest before showing diagnostic evidence or enabling actions.`
              : `Saved reply binding for run ${inspectTarget.runId} could not be verified (stale, missing or mismatched immutable fields). Diagnostic evidence is hidden and actions are disabled. Select the run directly to inspect the current run as a new target.`}
          </p>
        </section>
      )}

      <section className="lab-panel" id="capabilities" aria-labelledby="cap-heading">
        <div className="lab-row" style={{ justifyContent: 'space-between' }}>
          <h2 id="cap-heading">Capabilities &amp; coverage before numbers</h2>
          <span className="lab-badge ok">SERVICE-BACKED V1</span>
        </div>
        {capabilities ? (
          <>
            <div className="lab-kv">
              <div className="lab-kv-item">
                <span className="lab-k">Schema digest</span>
                <span className="lab-v lab-mono">{capabilities.schema_digest}</span>
              </div>
              <div className="lab-kv-item">
                <span className="lab-k">Service / build</span>
                <span className="lab-v">
                  {capabilities.build.service} {capabilities.build.service_version} · {capabilities.build.slice_id}
                </span>
              </div>
              <div className="lab-kv-item">
                <span className="lab-k">Fixture</span>
                <span className="lab-v">{capabilities.fixture.preset}</span>
              </div>
              <div className="lab-kv-item">
                <span className="lab-k">Input IDs</span>
                <span className="lab-v lab-mono">{formatList(capabilities.fixture.input_ids.map(String))}</span>
              </div>
              <div className="lab-kv-item">
                <span className="lab-k">Expected output IDs</span>
                <span className="lab-v lab-mono">{formatList(capabilities.fixture.output_ids.map(String))}</span>
              </div>
              <div className="lab-kv-item">
                <span className="lab-k">Layers</span>
                <span className="lab-v lab-mono">{formatList(capabilities.fixture.layers.map(String))}</span>
              </div>
              <div className="lab-kv-item">
                <span className="lab-k">Clock</span>
                <span className="lab-v lab-mono">
                  {capabilities.clocks.map((c) => c.clock_id).join(', ')} · simulated logical ticks
                </span>
              </div>
              <div className="lab-kv-item">
                <span className="lab-k">Fixture SHA-256</span>
                <span className="lab-v lab-mono">{capabilities.fixture.fixture_sha256}</span>
              </div>
            </div>
            <p className="lab-sub" data-testid="coverage-note">
              Coverage: layers {formatList(capabilities.fixture.layers.map(String))}, positions 0–3, expected 2 output tokens,
              1 prefill CPU span, 1 decode copy. Kernel timing is unavailable — unsupported; no kernel events or rates are
              fabricated.
            </p>
            <h3>Adapters</h3>
            <div className="lab-kv">
              {capabilities.adapters.map((adapter) => (
                <div className="lab-kv-item" key={adapter.adapter}>
                  <span className="lab-k">Adapter</span>
                  <span className="lab-v">
                    {adapter.adapter} · {adapter.available ? 'available' : 'unavailable'}
                    {adapter.reason ? ` — ${adapter.reason}` : ''}
                  </span>
                </div>
              ))}
            </div>
            <h3>Operations</h3>
            <div className="lab-table-wrap">
              <table className="lab-table" data-testid="operations-table">
                <thead>
                  <tr>
                    <th>Operation</th>
                    <th>MCP tool</th>
                    <th>HTTP</th>
                    <th>Role</th>
                    <th>Available</th>
                  </tr>
                </thead>
                <tbody>
                  {coreOperations.map((op) => (
                    <tr key={op.name}>
                      <td>{op.name}</td>
                      <td className="lab-mono">{op.mcp_name}</td>
                      <td className="lab-mono">
                        {op.http_method} /diag/v1{op.http_path}
                      </td>
                      <td>{op.role}</td>
                      <td>{op.available ? 'yes' : op.unavailable_reason ?? 'no'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {chatOperations.length > 0 && (
              <>
                <h3>Bound chat invocation operations</h3>
                <div className="lab-table-wrap">
                  <table className="lab-table" data-testid="chat-operations-table">
                    <thead>
                      <tr>
                        <th>Operation</th>
                        <th>MCP tool</th>
                        <th>HTTP</th>
                        <th>Role</th>
                        <th>Available</th>
                      </tr>
                    </thead>
                    <tbody>
                      {chatOperations.map((op) => (
                        <tr key={op.name}>
                          <td>{op.name}</td>
                          <td className="lab-mono">{op.mcp_name}</td>
                          <td className="lab-mono">
                            {op.http_method} /diag/v1{op.http_path}
                          </td>
                          <td>{op.role}</td>
                          <td>{op.available ? 'yes (separate chat.invoke credential required to start)' : op.unavailable_reason ?? 'no'}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            )}
            <p className="lab-sub">
              Unavailable in this slice: {capabilities.unavailable_features.map((f) => f.feature).join(', ')}.
            </p>
          </>
        ) : (
          <p className="lab-sub">{bootError ? 'Capabilities unavailable.' : 'Loading capabilities…'}</p>
        )}
      </section>

      <div className="lab-grid">
        <section className="lab-panel" id="runs" aria-labelledby="runs-heading">
          <h2 id="runs-heading">Runs &amp; explicit controls</h2>
          <p className="lab-sub">One active run, zero queue. Starts are explicit; no auto-start on load.</p>
          <div className="lab-row">
            <label className="lab-k" htmlFor="request-id-input">
              Request ID
            </label>
            <input
              id="request-id-input"
              data-testid="request-id-input"
              className="lab-input lab-mono"
              value={requestId}
              onChange={(e) => setRequestId(e.target.value)}
              spellCheck={false}
            />
          </div>
          <div className="lab-row">
            <label className="lab-k" htmlFor="raw-input-ids-input">
              Raw input IDs
            </label>
            <input
              id="raw-input-ids-input"
              data-testid="raw-input-ids-input"
              className="lab-input lab-mono"
              value={rawInputIds}
              onChange={(e) => setRawInputIds(e.target.value)}
              spellCheck={false}
            />
            <label className="lab-k" htmlFor="max-new-tokens-input">
              Max new tokens
            </label>
            <input
              id="max-new-tokens-input"
              data-testid="max-new-tokens-input"
              className="lab-input lab-mono"
              value={maxNewTokens}
              onChange={(e) => setMaxNewTokens(e.target.value)}
              spellCheck={false}
            />
            <button
              type="button"
              className="lab-btn"
              data-testid="start-iq-button"
              onClick={() => void startIqRun()}
              disabled={busy || !hasSession || !iqAdapter?.available}
            >
              Start fake IQ stdio run
            </button>
          </div>
          <p className="lab-sub" data-testid="iq-adapter-note">
            {iqAdapter?.available
              ? 'Fixed offline CPU fake IQ stdio child enabled by test launcher. Raw IDs are validated vocabulary IDs; no GPU, model, real worker or layer/device timing.'
              : `Fake IQ stdio worker unavailable: ${iqAdapter?.reason ?? 'default-disabled adapter'}`}
          </p>
          <div className="lab-row">
            <button
              type="button"
              className="lab-btn primary"
              data-testid="start-button"
              onClick={() => void startRun()}
              disabled={busy || !hasSession}
            >
              Start simulated run
            </button>
            <button
              type="button"
              className="lab-btn danger"
              data-testid="cancel-button"
              onClick={() => void cancelRun()}
              disabled={cancelDisabled}
            >
              Cancel selected run
            </button>
            <button
              type="button"
              className="lab-btn"
              data-testid="refresh-button"
              onClick={() => void manualRefresh()}
              disabled={!hasSession}
            >
              Refresh
            </button>
            <button
              type="button"
              className="lab-btn"
              data-testid="follow-button"
              onClick={() => setFollow((v) => !v)}
            >
              {follow ? 'Pause follow' : 'Resume follow'}
            </button>
          </div>
          <p className="lab-sub" data-testid="cursor-label">
            Selected run: <span className="lab-mono">{selectedRunId || '—'}</span>
            {evidenceLocked ? (
              <>
                {' '}· binding <span className="lab-mono">{bindingGate}</span> · evidence locked
              </>
            ) : (
              <>
                {' '}· cursor after:{' '}
                <span className="lab-mono">{pageMeta?.next_cursor ?? '0'}</span> · complete:{' '}
                <span className="lab-mono">{String(pageMeta?.complete ?? false)}</span> · follow:{' '}
                <span className="lab-mono">{String(follow)}</span>
              </>
            )}
          </p>
          {selectedRunId && showCatchingUp && (
            <div className="lab-missing" role="status" data-testid="catching-up">
              Catching up diagnostic observation — reconciling snapshot, committed event cursor and
              terminal result. Cancel is disabled until the live view is consistent.
            </div>
          )}
          {eventGap && (
            <div
              className="lab-error"
              role="status"
              data-testid="events-gap"
              data-recovery-cursor={eventGap.recoveryCursor}
            >
              <strong>Retention gap displayed — recovering:</strong> {eventGap.code}: {eventGap.message}.
              Resumed from supplied recovery cursor <code className="lab-mono">{eventGap.recoveryCursor}</code>
              {eventGap.lowSeq || eventGap.highSeq
                ? ` (low_seq ${eventGap.lowSeq ?? '—'}, high_seq ${eventGap.highSeq ?? '—'})`
                : ''}
              ; events before the gap are not fabricated.
            </div>
          )}
          <h3>Retained runs</h3>
          <div className="lab-run-list" data-testid="run-list">
            {runs.length === 0 ? (
              <p className="lab-sub">No runs yet.</p>
            ) : (
              runs.map((run) => (
                <div
                  key={run.run_id}
                  className={`lab-run-row ${selectedRunId === run.run_id ? 'selected' : ''}`}
                  data-testid={`run-row-${run.run_id}`}
                >
                  <span className="lab-mono">
                    {run.run_id} · {run.state} · request {run.request_id}
                  </span>
                  <button
                    type="button"
                    className="lab-btn"
                    onClick={() => selectRun(run.run_id)}
                  >
                    Select {run.run_id}
                  </button>
                </div>
              ))
            )}
          </div>
        </section>

        <section className="lab-panel" aria-labelledby="status-heading">
          <h2 id="status-heading">Selected run snapshot</h2>
          {evidenceLocked ? (
            <p className="lab-sub" data-testid="snapshot-locked">
              Snapshot evidence is locked until the saved reply binding is verified.
            </p>
          ) : snapshot ? (
            <>
              <div className="lab-kv">
                <div className="lab-kv-item">
                  <span className="lab-k">State</span>
                  <span className="lab-v lab-mono" data-testid="status-state">
                    {snapshot.state}
                  </span>
                </div>
                <div className="lab-kv-item">
                  <span className="lab-k">Terminal</span>
                  <span className="lab-v lab-mono" data-testid="status-terminal">
                    {String(snapshot.terminal)}
                  </span>
                </div>
                <div className="lab-kv-item">
                  <span className="lab-k">Run ID</span>
                  <span className="lab-v lab-mono" data-testid="snapshot-run-id">
                    {snapshot.run_id}
                  </span>
                </div>
                <div className="lab-kv-item">
                  <span className="lab-k">Cursors</span>
                  <span className="lab-v lab-mono">
                    low {snapshot.cursors.low_seq} · high {snapshot.cursors.high_seq}
                  </span>
                </div>
                <div className="lab-kv-item">
                  <span className="lab-k">Result ready</span>
                  <span className="lab-v lab-mono">{String(snapshot.result_ready)}</span>
                </div>
                <div className="lab-kv-item">
                  <span className="lab-k">Evidence / mode</span>
                  <span className="lab-v">
                    {snapshot.descriptor.evidence_source} · {snapshot.descriptor.mode} · capture{' '}
                    {snapshot.descriptor.capture_class}
                  </span>
                </div>
              </div>
              <p className="lab-missing" data-testid="kernel-missing">
                Kernel timing: {snapshot.coverage.kernel_timing.available ? 'available' : 'unavailable'} —{' '}
                {snapshot.coverage.kernel_timing.reason}. {snapshot.coverage.kernel_timing.note}
              </p>
              <div className="lab-kv">
                <div className="lab-kv-item">
                  <span className="lab-k">Events committed / retained</span>
                  <span className="lab-v lab-mono">
                    {snapshot.stats.total_events_committed} / {snapshot.stats.event_count}
                  </span>
                </div>
                <div className="lab-kv-item">
                  <span className="lab-k">Producer queue cap / peak / dropped</span>
                  <span className="lab-v lab-mono">
                    {snapshot.stats.producer_queue_capacity} / {snapshot.stats.peak_producer_queue_depth} /{' '}
                    {snapshot.stats.producer_queue_dropped}
                  </span>
                </div>
                <div className="lab-kv-item">
                  <span className="lab-k">Subscriber cap / peak / dropped</span>
                  <span className="lab-v lab-mono">
                    {snapshot.stats.subscriber_queue_records} / {snapshot.stats.peak_subscriber_queue_depth} /{' '}
                    {snapshot.stats.subscriber_records_dropped}
                  </span>
                </div>
                <div className="lab-kv-item">
                  <span className="lab-k">Journal bytes / memory high-water</span>
                  <span className="lab-v lab-mono">
                    {snapshot.stats.journal_bytes} / {snapshot.stats.memory_high_water_bytes}
                  </span>
                </div>
              </div>
              {(snapshot.loss.gaps ?? []).length > 0 && (
                <p className="lab-missing" data-testid="loss-gaps">
                  Gaps: {(snapshot.loss.gaps ?? []).map((g) => `${g.reason}(${g.dropped_count})`).join(', ')}
                </p>
              )}
            </>
          ) : (
            <p className="lab-sub">Select a run or start the simulated fixture.</p>
          )}
        </section>
      </div>

      <section className="lab-panel" data-testid="chat-binding-panel" aria-labelledby="chat-binding-heading">
        <h2 id="chat-binding-heading">Bound chat reply &amp; delivery</h2>
        {evidenceLocked ? (
          <p className="lab-sub" data-testid="chat-binding-locked">
            Bound chat evidence is locked until the saved reply binding is verified.
          </p>
        ) : chatRead ? (
          <>
            <div className="lab-kv">
              <div className="lab-kv-item">
                <span className="lab-k">Bound run</span>
                <span className="lab-v lab-mono" data-testid="chat-binding-run-id">
                  {chatRead.binding.run_id}
                </span>
              </div>
              <div className="lab-kv-item">
                <span className="lab-k">Attempt / request ID</span>
                <span className="lab-v lab-mono" data-testid="chat-binding-request-id">
                  {chatRead.binding.request_id}
                </span>
              </div>
              <div className="lab-kv-item">
                <span className="lab-k">Chat completion ID</span>
                <span className="lab-v lab-mono" data-testid="chat-binding-chat-id">
                  {chatRead.binding.chat_completion_id}
                </span>
              </div>
              <div className="lab-kv-item">
                <span className="lab-k">Adapter / profile generation</span>
                <span className="lab-v">
                  {chatRead.binding.binding_adapter} · {chatRead.binding.profile_id} ·{' '}
                  {chatRead.binding.profile_generation} · preset {chatRead.binding.capture_preset}
                </span>
              </div>
              <div className="lab-kv-item">
                <span className="lab-k">Profile digest</span>
                <span className="lab-v lab-mono" data-testid="chat-binding-profile-sha">
                  {chatRead.binding.profile_sha256}
                </span>
              </div>
              <div className="lab-kv-item">
                <span className="lab-k">Payload digest</span>
                <span className="lab-v lab-mono">
                  {chatRead.binding.payload_sha256}
                </span>
              </div>
              <div className="lab-kv-item">
                <span className="lab-k">Worker generation / invocation / incarnation</span>
                <span className="lab-v lab-mono">
                  {chatRead.binding.worker_generation} / {chatRead.binding.invocation_ordinal} /{' '}
                  {chatRead.binding.worker_incarnation}
                </span>
              </div>
              <div className="lab-kv-item">
                <span className="lab-k">Effective options</span>
                <span className="lab-v lab-mono">
                  max_tokens={chatRead.binding.effective_options.max_tokens} · decode=
                  {chatRead.binding.effective_options.decode_mode} · greedy=
                  {String(chatRead.binding.effective_options.greedy)} · deadline_ms=
                  {chatRead.binding.effective_options.deadline_ms}
                </span>
              </div>
              <div className="lab-kv-item">
                <span className="lab-k">Generation outcome</span>
                <span className="lab-v lab-mono" data-testid="chat-generation-state">
                  {chatRead.generation_state ?? chatRead.state} · terminal={String(chatRead.generation_terminal)}
                </span>
              </div>
              <div className="lab-kv-item">
                <span className="lab-k">Assistant delivery</span>
                <span className="lab-v lab-mono" data-testid="chat-delivery-status">
                  {chatRead.delivery_status} · complete={String(chatRead.delivery_complete)} · finish=
                  {chatRead.finish_reason ?? '—'}
                  {chatRead.delivery_reason ? ` · reason=${chatRead.delivery_reason}` : ''}
                </span>
              </div>
              <div className="lab-kv-item">
                <span className="lab-k">Reply started / finished</span>
                <span className="lab-v lab-mono">
                  {String(chatRead.reply_started)} / {String(chatRead.reply_finished)} · cursor{' '}
                  {chatRead.next_cursor} · complete={String(chatRead.complete)}
                </span>
              </div>
              {inspectTarget && bindingGate === 'verified' && (
                <div className="lab-kv-item">
                  <span className="lab-k">Inspect target match</span>
                  <span className="lab-v lab-mono" data-testid="chat-inspect-target-match">
                    {expectedMatchText(chatRead.binding, inspectTarget)}
                  </span>
                </div>
              )}
            </div>
            <h3>Reply deltas (bounded cursor replay)</h3>
            <div className="lab-table-wrap">
              <table className="lab-table" data-testid="chat-deltas-table">
                <thead>
                  <tr>
                    <th>Seq</th>
                    <th>Channel</th>
                    <th>Token IDs</th>
                    <th>Observed ns</th>
                    <th>Burst</th>
                    <th>Text</th>
                  </tr>
                </thead>
                <tbody>
                  {(chatRead.deltas ?? []).map((delta) => (
                    <tr key={delta.seq} data-testid={`chat-delta-${delta.seq}`}>
                      <td className="lab-mono">{delta.seq}</td>
                      <td>{delta.channel}</td>
                      <td className="lab-mono">{(delta.token_ids ?? []).join(', ')}</td>
                      <td className="lab-mono">{delta.observed_ns ?? '—'}</td>
                      <td className="lab-mono">{delta.burst_index ?? '—'}</td>
                      <td>{delta.text}</td>
                    </tr>
                  ))}
                  {(chatRead.deltas ?? []).length === 0 && (
                    <tr>
                      <td colSpan={6} className="lab-sub">
                        No reply deltas persisted yet for this bound run.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
            <p className="lab-missing" data-testid="chat-evidence-limits">
              Synthetic offline CPU fixture reply only: observed_ns is service monotonic host observation per worker burst,
              not device/GPU time; layer and device timing are unsupported and no prompt text or credentials are stored.
            </p>
          </>
        ) : (
          <p className="lab-sub" data-testid="chat-binding-missing">
            {chatReadError
              ? `Bound chat read failed: ${chatReadError}`
              : selectedRunId
                ? 'No chat binding exists for this selected run. Independent diagnostic runs are read-only and never attach to a chat reply.'
                : 'No bound chat reply selected. Open Inspect on a bound assistant message or choose a chat run.'}
          </p>
        )}
      </section>

      <section className="lab-panel" aria-labelledby="tokens-heading">
        <h2 id="tokens-heading">Bounded token strip</h2>
        {evidenceLocked ? (
          <p className="lab-sub" data-testid="token-strip-locked">
            Token evidence is locked until the saved reply binding is verified.
          </p>
        ) : (
          <>
        <p className="lab-sub">Input IDs come from the run descriptor; output IDs appear only from committed token events.</p>
        <div className="lab-token-strip" data-testid="token-strip">
          {outputPositions.map((position) => {
            if (position < inputIds.length) {
              return (
                <span className="lab-token-slot" key={`pos-${position}`}>
                  pos {position} · input <strong className="lab-mono">{inputIds[position]}</strong>
                </span>
              );
            }
            const tokenEvent = tokenEvents.find((event) => event.payload.position === position);
            if (tokenEvent) {
              return (
                <span className="lab-token-slot output" key={`pos-${position}`} data-testid={`token-pos-${position}`}>
                  pos {position} · output <strong className="lab-mono">{tokenEvent.payload.token_id}</strong> (seq{' '}
                  {tokenEvent.seq})
                </span>
              );
            }
            return (
              <span className="lab-token-slot pending" key={`pos-${position}`} data-testid={`token-pos-${position}`}>
                pos {position} · pending / not emitted
              </span>
            );
          })}
        </div>
          </>
        )}
      </section>

      <section className="lab-panel" id="events" aria-labelledby="events-heading">
        <div className="lab-row" style={{ justifyContent: 'space-between' }}>
          <h2 id="events-heading">Ordered events</h2>
          {!evidenceLocked && (
            <span className="lab-badge">
              {visibleEvents.length} visible / {events.length} received
            </span>
          )}
        </div>
        {evidenceLocked ? (
          <p className="lab-sub" data-testid="events-locked">
            Event evidence is locked until the saved reply binding is verified.
          </p>
        ) : (
          <>
        {events.length > 200 && (
          <p className="lab-sub">Showing the most recent 200 rows; the DOM is bounded while the service keeps the journal.</p>
        )}
        <div className="lab-table-wrap">
          <table className="lab-table" data-testid="events-table">
            <thead>
              <tr>
                <th>Seq</th>
                <th>Kind</th>
                <th>Phase</th>
                <th>Pos</th>
                <th>Layer</th>
                <th>Token</th>
                <th>Observed tick</th>
                <th>Summary</th>
                <th>Missing</th>
              </tr>
            </thead>
            <tbody>
              {visibleEvents.map((event) => {
                const isTerminal = event.kind === 'state' && event.payload.terminal;
                return (
                  <tr
                    key={event.seq}
                    className={event.kind === 'gap' ? 'gap' : isTerminal ? 'terminal' : ''}
                    data-seq={event.seq}
                  >
                    <td className="lab-mono">{event.seq}</td>
                    <td className="lab-mono">{event.kind}</td>
                    <td>{event.phase}</td>
                    <td className="lab-mono">{event.position ?? '—'}</td>
                    <td className="lab-mono">{event.layer ?? '—'}</td>
                    <td className="lab-mono">{event.token_id ?? '—'}</td>
                    <td className="lab-mono">{event.observed_ns}</td>
                    <td>{eventSummary(event)}</td>
                    <td className="lab-missing">{missingText(event.missing)}</td>
                  </tr>
                );
              })}
              {visibleEvents.length === 0 && (
                <tr>
                  <td colSpan={9} className="lab-sub">
                    No events received yet for the selected run.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
          </>
        )}
      </section>

      <section className="lab-panel" id="result" aria-labelledby="result-heading">
        <h2 id="result-heading">Result</h2>
        <div data-testid="result-panel">
          {evidenceLocked ? (
            <p className="lab-sub" data-testid="result-locked">
              Result evidence is locked until the saved reply binding is verified.
            </p>
          ) : result ? (
            result.status === 'ready' && 'result' in result ? (
              <>
                <div className="lab-kv">
                  <div className="lab-kv-item">
                    <span className="lab-k">State</span>
                    <span className="lab-v lab-mono" data-testid="result-state">
                      {result.result.state}
                    </span>
                  </div>
                  <div className="lab-kv-item">
                    <span className="lab-k">Synthetic</span>
                    <span className="lab-v lab-mono">{String(result.result.synthetic ?? true)}</span>
                  </div>
                  <div className="lab-kv-item">
                    <span className="lab-k">Input IDs</span>
                    <span className="lab-v lab-mono">{formatList(result.result.input_ids.map(String))}</span>
                  </div>
                  <div className="lab-kv-item">
                    <span className="lab-k">Output IDs (partial on cancel/timeout)</span>
                    <span className="lab-v lab-mono" data-testid="result-output-ids">
                      {formatList(result.result.output_ids.map(String))}
                    </span>
                  </div>
                  <div className="lab-kv-item">
                    <span className="lab-k">Terminal event seq</span>
                    <span className="lab-v lab-mono">{result.result.terminal_event_seq}</span>
                  </div>
                  <div className="lab-kv-item">
                    <span className="lab-k">Event count / final cursor</span>
                    <span className="lab-v lab-mono">
                      {result.result.event_count} / {result.result.final_cursor}
                    </span>
                  </div>
                </div>
                <p className="lab-sub">
                  {iqRun
                    ? 'Offline fake IQ stdio child result only — not a real model or worker; no layer or device timing.'
                    : 'Synthetic fixture result only — no model, GPU or engine produced these IDs or timings.'}
                </p>
              </>
            ) : (
              <p className="lab-sub" data-testid="result-not-ready">
                not_ready — run state {'state' in result ? result.state : 'unknown'}; no terminal result yet.
              </p>
            )
          ) : (
            <p className="lab-sub">No result loaded for the selected run.</p>
          )}
        </div>
      </section>
      <p className="lab-small">
        {variant === 'inspector' ? 'This Inspector entry' : 'This lab entry'} uses the same loopback service, typed registry
        and event journal as the CLI and stdio MCP server. Unsupported import/compare/profile/reload controls are not present
        in this slice.{' '}
        <span data-testid="transport-note">
          Actual transport: bounded cursor reads over same-origin HTTP (runs list 500 ms, selected run 250 ms, chat binding
          400 ms); SSE exists separately and is not used by this UI. Simulated/fake-child only; unbound diagnostics are
          never a trace or correlation of the open chat — bound runs link only through the immutable attempt binding.
        </span>
      </p>
    </>
  );
}
