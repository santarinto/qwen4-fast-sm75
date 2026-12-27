import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from 'react';
import type { KeyboardEvent as ReactKeyboardEvent } from 'react';
import DiagnosticsPanel from '../diagnostics/DiagnosticsPanel';
import type { DiagnosticClient } from '../diagnostics/client';
import type { InspectorFocusTarget, InspectorMount } from './mount';
import { bootstrapFixtureSession } from './bootstrap';

interface InspectorAppProps {
  mount: InspectorMount;
  client: DiagnosticClient;
  onClose?: () => void;
}

const FOCUSABLE = [
  'button:not([disabled])',
  'input:not([disabled])',
  'select:not([disabled])',
  'textarea:not([disabled])',
  'a[href]',
  '[tabindex]:not([tabindex="-1"])',
].join(',');

export default function InspectorApp({ mount, client, onClose }: InspectorAppProps) {
  const active = useSyncExternalStore(mount.subscribe, mount.getSnapshot, () => false);
  const [focusTarget, setFocusTarget] = useState<InspectorFocusTarget | null>(() => mount.getFocusTarget());
  const [sheet, setSheet] = useState(() =>
    typeof window !== 'undefined' && typeof window.matchMedia === 'function'
      ? window.matchMedia('(max-width: 767px)').matches
      : false,
  );
  const rootRef = useRef<HTMLDivElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);

  const bootstrap = useCallback(
    (signal?: AbortSignal) => bootstrapFixtureSession(client, signal),
    [client],
  );

  useEffect(() => {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return undefined;
    const mq = window.matchMedia('(max-width: 767px)');
    const onChange = () => setSheet(mq.matches);
    onChange();
    mq.addEventListener('change', onChange);
    return () => mq.removeEventListener('change', onChange);
  }, []);

  useEffect(() => {
    if (!active) return undefined;
    const frame = window.requestAnimationFrame(() => {
      closeRef.current?.focus({ preventScroll: true });
    });
    return () => window.cancelAnimationFrame(frame);
  }, [active]);

  useEffect(() => {
    return mount.subscribeFocus((target) => setFocusTarget(target));
  }, [mount]);

  const requestClose = () => {
    if (onClose) onClose();
    else mount.close();
  };

  const onKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    if (!active) return;
    if (event.key === 'Escape') {
      event.preventDefault();
      event.stopPropagation();
      requestClose();
      return;
    }
    if (sheet && event.key === 'Tab') {
      const root = rootRef.current;
      if (!root) return;
      const items = Array.from(root.querySelectorAll<HTMLElement>(FOCUSABLE)).filter(
        (item) => item.offsetParent !== null || item === document.activeElement,
      );
      if (items.length === 0) {
        event.preventDefault();
        root.focus({ preventScroll: true });
        return;
      }
      const shadow = root.getRootNode() as Document | ShadowRoot;
      const current = shadow.activeElement as HTMLElement | null;
      const first = items[0];
      const last = items[items.length - 1];
      if (event.shiftKey) {
        if (current === first || !current || !root.contains(current)) {
          event.preventDefault();
          last.focus();
        }
      } else if (current === last || !current || !root.contains(current)) {
        event.preventDefault();
        first.focus();
      }
    }
  };

  return (
    <div
      ref={rootRef}
      className="inspector-surface"
      role={sheet ? 'dialog' : 'complementary'}
      aria-modal={sheet ? true : undefined}
      aria-label="Diagnostics Inspector"
      tabIndex={-1}
      data-testid="inspector-root"
      data-inspector-open={active ? 'true' : 'false'}
      data-layout={sheet ? 'sheet' : 'split'}
      onKeyDown={onKeyDown}
    >
      <header className="inspector-head">
        <div className="inspector-head-copy">
          <h1>Diagnostics Inspector</h1>
          <p>
            Fixture-only offline view · simulated / fixed CPU fake source only · unbound runs are never a chat trace or correlation; bound profile runs link only by immutable attempt
          </p>
        </div>
        <button
          ref={closeRef}
          type="button"
          className="lab-btn inspector-close"
          data-testid="inspector-close"
          aria-label="Close Inspector"
          onClick={requestClose}
        >
          Close
        </button>
      </header>
      <div className="lab-shell inspector-panel-shell">
        <DiagnosticsPanel
          client={client}
          active={active}
          bootstrap={bootstrap}
          isActive={mount.isActive}
          registerAbort={mount.registerAbort}
          variant="inspector"
          focusRunId={focusTarget?.runId ?? null}
          focusNonce={focusTarget?.nonce ?? 0}
          focusMeta={
            focusTarget
              ? {
                  chatId: focusTarget.chatId,
                  requestId: focusTarget.requestId,
                  profileId: focusTarget.profileId,
                  profileGeneration: focusTarget.profileGeneration,
                  profileSha256: focusTarget.profileSha256,
                  capturePreset: focusTarget.capturePreset,
                  payloadSha256: focusTarget.payloadSha256,
                }
              : null
          }
        />
      </div>
    </div>
  );
}
