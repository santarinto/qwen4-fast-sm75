/* Fixture-only bootstrap adapter.
 *
 * The fixture composition serves the real tools/chat_ui.html shell at the same
 * origin as the real diagnostics app.  On the first explicit Inspector open we
 * fetch the existing same-origin GET /lab solely to receive its one-use
 * bootstrap cookie, discard the HTML body without parsing or executing it,
 * then exchange that cookie for the normal diagnostics session.  This adapter
 * is bundled only in the fixture Inspector asset, not in the lab or public
 * entries, and never attaches chat credentials, chat state or operator tokens.
 */
import { DiagnosticClient, DiagnosticsApiError } from '../diagnostics/client';

export async function bootstrapFixtureSession(
  client: DiagnosticClient,
  signal?: AbortSignal,
): Promise<void> {
  let res: Response;
  try {
    res = await fetch('/lab', {
      method: 'GET',
      credentials: 'same-origin',
      cache: 'no-store',
      redirect: 'error',
      signal,
    });
  } catch (err) {
    if (err && typeof err === 'object' && 'name' in err && (err as { name?: string }).name === 'AbortError') {
      throw err;
    }
    throw new Error(err instanceof Error ? err.message : String(err));
  }
  if (!res.ok) {
    let code = `http_${res.status}`;
    let message = `HTTP ${res.status}`;
    try {
      const data = (await res.json()) as { error?: { code?: string; message?: string } };
      if (data && data.error && typeof data.error.code === 'string' && typeof data.error.message === 'string') {
        code = data.error.code;
        message = data.error.message;
      }
    } catch {
      // keep the safe status-only error
    }
    throw new DiagnosticsApiError(res.status, code, message);
  }
  // Read and discard the shell HTML bytes; never parse or execute them here.
  await res.text();
  await client.exchangeSession(signal);
}
