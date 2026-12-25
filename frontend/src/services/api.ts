import { store, clearSession, setSession } from '../store';
import type { AuthSessionResponse } from '../types';

export const API_BASE = import.meta.env.VITE_API_BASE_URL || '/api/v1';

const RETRYABLE_STATUSES = new Set([502, 503, 504]);

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/** Fire-and-forget warm-up ping so sleeping cloud backends wake before user clicks Sign In. */
export function warmUpBackend(): void {
  fetch(`${API_BASE}/health`, { method: 'GET', cache: 'no-store' }).catch(() => {});
}

async function fetchWithTimeout(url: string, options: RequestInit, timeoutMs = 45_000): Promise<Response> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...options, signal: controller.signal });
  } finally {
    clearTimeout(timer);
  }
}

async function tryRefresh(): Promise<string | null> {
  const refreshToken = store.getState().auth.refreshToken;
  if (!refreshToken) return null;
  const res = await fetchWithTimeout(`${API_BASE}/auth/refresh`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ refresh_token: refreshToken }),
  }, 20_000);
  if (!res.ok) {
    store.dispatch(clearSession());
    return null;
  }
  const data = (await res.json()) as AuthSessionResponse;
  store.dispatch(
    setSession({
      user: data.user,
      accessToken: data.access_token,
      refreshToken: data.refresh_token,
    })
  );
  return data.access_token;
}

export async function apiRequest<T>(
  path: string,
  options: RequestInit = {},
  allowAuthRetry = true,
  retriesLeft = 2
): Promise<T> {
  const token = store.getState().auth.accessToken;
  const headers: Record<string, string> = {
    'Content-Type': 'application/json',
    ...((options.headers as Record<string, string>) || {}),
  };
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }

  let res: Response;
  try {
    res = await fetchWithTimeout(`${API_BASE}${path}`, { ...options, headers });
  } catch (err) {
    if (retriesLeft > 0) {
      await sleep(1200 * (3 - retriesLeft));
      return apiRequest<T>(path, options, allowAuthRetry, retriesLeft - 1);
    }
    const isAbort = err instanceof Error && err.name === 'AbortError';
    throw new ApiError(
      isAbort
        ? 'Backend took too long to wake up. Please click again in a few seconds.'
        : 'Unable to reach server. It may be waking up — please retry.',
      0
    );
  }

  const method = (options.method || 'GET').toUpperCase();
  const shouldRetryServerError =
    retriesLeft > 0 &&
    (RETRYABLE_STATUSES.has(res.status) ||
      (res.status === 500 && (method === 'GET' || path === '/auth/login')));

  if (shouldRetryServerError) {
    await sleep(900 * (3 - retriesLeft));
    return apiRequest<T>(path, options, allowAuthRetry, retriesLeft - 1);
  }

  if (res.status === 401 && allowAuthRetry && !path.startsWith('/auth/')) {
    const newTok = await tryRefresh();
    if (newTok) {
      return apiRequest<T>(path, options, false, retriesLeft);
    }
  }

  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const err = await res.json();
      if (err?.detail) msg = String(err.detail);
    } catch {
      /* ignore parse failure */
    }
    throw new ApiError(msg, res.status);
  }

  return (await res.json()) as T;
}

export async function downloadProtectedFile(path: string, filename: string): Promise<void> {
  const token = store.getState().auth.accessToken;
  const res = await fetchWithTimeout(`${API_BASE}${path}`, {
    headers: token ? { Authorization: `Bearer ${token}` } : {},
  });
  if (!res.ok) throw new ApiError('Failed to download file', res.status);
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}
