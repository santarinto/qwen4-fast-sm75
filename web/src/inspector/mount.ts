export interface InspectorMountOptions {
  onClose?: () => void;
}

export interface InspectorFocusTarget {
  runId: string;
  chatId?: string;
  requestId?: string;
  nonce: number;
}

export interface InspectorMount {
  open(): void;
  close(): void;
  destroy(): void;
  isOpen(): boolean;
  isActive(): boolean;
  getSnapshot(): boolean;
  subscribe(listener: () => void): () => void;
  registerAbort(handler: () => void): () => void;
  inspectRun(runId: string, meta?: { chatId?: string; requestId?: string }): void;
  subscribeFocus(listener: (target: InspectorFocusTarget) => void): () => void;
  getFocusTarget(): InspectorFocusTarget | null;
}

export type MountInspector = (host: HTMLElement, options?: InspectorMountOptions) => InspectorMount;
