import type {AnalysisOptions, AnalysisResult, ControlledCredentials, HealthStatus} from './types';

export const ANALYSIS_ID_PATTERN = /^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$/;
export const ACTOR_ID_PATTERN = /^[A-Za-z0-9][A-Za-z0-9._@:-]{0,127}$/;

const FASTAPI_LOCATION_PREFIXES = new Set(['body', 'query', 'path', 'header', 'cookie']);

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function formatErrorLocation(loc: unknown): string {
  if (!Array.isArray(loc)) return '';
  const parts = loc
    .filter((part): part is string | number => typeof part === 'string' || typeof part === 'number')
    .map(String)
    .filter((part, index) => !(index === 0 && FASTAPI_LOCATION_PREFIXES.has(part)));
  return parts.join('.');
}

function formatErrorItem(item: unknown): string | null {
  if (typeof item === 'string') {
    const trimmed = item.trim();
    return trimmed || null;
  }
  if (!isRecord(item)) {
    if (typeof item === 'number' || typeof item === 'boolean') return String(item);
    return null;
  }

  const location = formatErrorLocation(item.loc);
  const rawMessage =
    typeof item.msg === 'string'
      ? item.msg.trim()
      : typeof item.message === 'string'
        ? item.message.trim()
        : typeof item.error === 'string'
          ? item.error.trim()
          : typeof item.detail === 'string'
            ? item.detail.trim()
            : '';

  if (rawMessage) {
    return location ? `${location}: ${rawMessage}` : rawMessage;
  }

  if (item.detail !== undefined) {
    const nested = formatErrorDetail(item.detail);
    if (nested) return location ? `${location}: ${nested}` : nested;
  }

  try {
    const serialized = JSON.stringify(item);
    if (!serialized || serialized === '{}') return null;
    return location ? `${location}: ${serialized}` : serialized;
  } catch {
    return null;
  }
}

export function formatErrorDetail(detail: unknown): string | null {
  if (typeof detail === 'string') {
    const trimmed = detail.trim();
    return trimmed || null;
  }
  if (Array.isArray(detail)) {
    const messages = detail
      .map(formatErrorItem)
      .filter((message): message is string => Boolean(message));
    const unique = Array.from(new Set(messages));
    return unique.length > 0 ? unique.join('; ') : null;
  }
  return formatErrorItem(detail);
}

export function extractApiErrorMessage(payload: unknown, status: number): string {
  if (typeof payload === 'string' && payload.trim()) {
    return payload.trim();
  }
  if (isRecord(payload)) {
    const fromDetail = formatErrorDetail(payload.detail);
    if (fromDetail) return fromDetail;
    const fromFallback = formatErrorDetail(payload.message ?? payload.error);
    if (fromFallback) return fromFallback;
  }
  return `Request failed (${status})`;
}

async function responseJson<T>(response: Response): Promise<T> {
  if (!response.ok) {
    const payload: unknown = await response.json().catch(() => null);
    throw new Error(extractApiErrorMessage(payload, response.status));
  }
  return response.json() as Promise<T>;
}

export async function getHealth(): Promise<HealthStatus> {
  return responseJson<HealthStatus>(await fetch('/api/health'));
}

export async function analyzeImage(
  analysisId: string,
  file: File,
  options: AnalysisOptions,
  operatingMode: HealthStatus['operating_mode'],
  signal?: AbortSignal,
  credentials?: ControlledCredentials,
): Promise<AnalysisResult> {
  const data = new FormData();
  data.append('analysis_id', analysisId);
  data.append('file', file);
  if (operatingMode === 'research') {
    data.append('use_tta', String(options.useTta));
    data.append('mask_threshold', String(options.maskThreshold));
    data.append('peak_threshold', String(options.peakThreshold));
    data.append('min_size', String(options.minSize));
  }
  const headers: Record<string, string> = {};
  if (operatingMode === 'controlled') {
    const token = credentials?.bearerToken.trim() ?? '';
    const actorId = credentials?.actorId.trim() ?? '';
    if (!token) {
      throw new Error('Bearer token is required for controlled operation.');
    }
    if (!ACTOR_ID_PATTERN.test(actorId)) {
      throw new Error('A valid Actor ID is required for controlled operation.');
    }
    headers.Authorization = `Bearer ${token}`;
    headers['X-Actor-ID'] = actorId;
  }
  return responseJson<AnalysisResult>(
    await fetch('/api/analyze', {
      method: 'POST',
      body: data,
      headers: Object.keys(headers).length > 0 ? headers : undefined,
      signal,
    }),
  );
}
