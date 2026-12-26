/*
 * Separate lab regression client.
 *
 * The reusable panel, generated types and shared typed session/run client live
 * in ./DiagnosticsPanel, ./generated and ./client.  Lab keeps its own page
 * chrome and the existing lab bootstrap cookie flow:
 *   /diag/v1/session, /diag/v1/capabilities, /diag/v1/runs, X-Q4SM-CSRF,
 *   credentials: 'same-origin'
 * Visible panel labels are preserved in the shared panel:
 *   SIMULATED SOURCE — NOT A MODEL RUN · Kernel timing · simulated logical tick
 *   Start simulated run · Cancel selected run
 */
import { useCallback, useMemo } from 'react';
import DiagnosticsPanel from './DiagnosticsPanel';
import { DiagnosticClient } from './client';

export default function LabApp() {
  const client = useMemo(() => new DiagnosticClient(), []);
  const bootstrap = useCallback(
    async (signal?: AbortSignal) => {
      await client.exchangeSession(signal);
    },
    [client],
  );

  return (
    <div className="diag-root">
      <div className="lab-shell">
        <header className="lab-header">
          <div className="lab-brand">
            <h1>qwen4 diagnostics lab</h1>
            <span className="lab-mono">diag.v1 · loopback offline slice</span>
          </div>
          <nav className="lab-nav" aria-label="Lab sections">
            <a href="#capabilities">Capabilities</a>
            <a href="#runs">Runs</a>
            <a href="#events">Events</a>
            <a href="#result">Result</a>
          </nav>
        </header>
        <DiagnosticsPanel client={client} active bootstrap={bootstrap} variant="lab" />
      </div>
    </div>
  );
}
