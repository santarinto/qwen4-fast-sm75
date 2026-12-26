export interface InspectorMountOptions {
  onClose?: () => void;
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
}

export type MountInspector = (host: HTMLElement, options?: InspectorMountOptions) => InspectorMount;
