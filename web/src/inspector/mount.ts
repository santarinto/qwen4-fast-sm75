export interface InspectorMountOptions {
  onClose?: () => void;
}

export interface InspectorFocusMeta {
  chatId?: string;
  requestId?: string;
  profileId?: string;
  profileGeneration?: string;
  profileSha256?: string;
  capturePreset?: string;
  payloadSha256?: string;
}

export interface InspectorFocusTarget extends InspectorFocusMeta {
  runId: string;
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
  inspectRun(runId: string, meta?: InspectorFocusMeta): void;
  subscribeFocus(listener: (target: InspectorFocusTarget) => void): () => void;
  getFocusTarget(): InspectorFocusTarget | null;
}

export type MountInspector = (host: HTMLElement, options?: InspectorMountOptions) => InspectorMount;
