import { createRoot } from 'react-dom/client';
import InspectorApp from './InspectorApp';
import type { InspectorFocusMeta, InspectorFocusTarget, InspectorMount, InspectorMountOptions } from './mount';
import { DiagnosticClient } from '../diagnostics/client';
import panelCss from '../diagnostics/lab.css?inline';
import inspectorCss from './inspector.css?inline';

const mounts = new WeakMap<HTMLElement, InspectorMount>();

export function mountInspector(
  host: HTMLElement,
  options: InspectorMountOptions = {},
): InspectorMount {
  const existing = mounts.get(host);
  if (existing) return existing;

  const shadow = host.shadowRoot ?? host.attachShadow({ mode: 'open' });
  shadow.replaceChildren();
  const style = document.createElement('style');
  style.textContent = `${panelCss}\n${inspectorCss}`;
  shadow.appendChild(style);
  const container = document.createElement('div');
  container.className = 'diag-root inspector-root';
  shadow.appendChild(container);

  const listeners = new Set<() => void>();
  const abortHandlers = new Set<() => void>();
  const focusListeners = new Set<(target: InspectorFocusTarget) => void>();
  let active = false;
  let focusNonce = 0;
  let focusTarget: InspectorFocusTarget | null = null;

  const emit = () => {
    for (const listener of listeners) listener();
  };

  const mount: InspectorMount = {
    open() {
      if (active) return;
      active = true;
      host.hidden = false;
      host.dataset.open = 'true';
      emit();
    },
    close() {
      const wasActive = active;
      active = false;
      host.hidden = true;
      host.dataset.open = 'false';
      if (wasActive) {
        for (const handler of abortHandlers) handler();
        abortHandlers.clear();
      }
      emit();
    },
    destroy() {
      mount.close();
      root.unmount();
      host.hidden = true;
      host.dataset.open = 'false';
      shadow.replaceChildren();
      mounts.delete(host);
    },
    isOpen: () => active,
    isActive: () => active,
    getSnapshot: () => active,
    subscribe(listener: () => void) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    registerAbort(handler: () => void) {
      abortHandlers.add(handler);
      return () => abortHandlers.delete(handler);
    },
    inspectRun(runId: string, meta?: InspectorFocusMeta) {
      focusNonce += 1;
      focusTarget = {
        runId,
        chatId: meta?.chatId,
        requestId: meta?.requestId,
        profileId: meta?.profileId,
        profileGeneration: meta?.profileGeneration,
        profileSha256: meta?.profileSha256,
        capturePreset: meta?.capturePreset,
        payloadSha256: meta?.payloadSha256,
        nonce: focusNonce,
      };
      for (const listener of focusListeners) listener(focusTarget);
      emit();
    },
    subscribeFocus(listener: (target: InspectorFocusTarget) => void) {
      focusListeners.add(listener);
      if (focusTarget) listener(focusTarget);
      return () => focusListeners.delete(listener);
    },
    getFocusTarget() {
      return focusTarget;
    },
  };

  host.hidden = true;
  host.dataset.open = 'false';
  const client = new DiagnosticClient();
  const root = createRoot(container);
  root.render(
    <InspectorApp
      mount={mount}
      client={client}
      onClose={options.onClose}
    />,
  );
  mounts.set(host, mount);
  return mount;
}

declare global {
  interface Window {
    __Q4SMInspector?: { mountInspector: typeof mountInspector };
  }
}

window.__Q4SMInspector = { mountInspector };
