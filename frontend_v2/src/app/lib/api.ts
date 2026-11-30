const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000').replace(/\/$/, '');

export interface Source {
  n: number;
  doc_id: string;
  filename: string;
  page: number;
}

export interface DocStatus {
  doc_id: string;
  filename: string;
  status: string;
  chunks?: number;
  error?: string | null;
  duplicate?: boolean;
  progress?: { done: number; total: number };
}

export class ApiError extends Error {
  status: number;
  code: string;

  constructor(status: number, code: string, message: string) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

async function readError(response: Response): Promise<ApiError> {
  const body = await response.json().catch(() => ({}));
  const error = body.error || {};
  return new ApiError(response.status, error.code || 'error', error.message || `HTTP ${response.status}`);
}

export async function createSession(): Promise<string> {
  const response = await fetch(`${API_BASE_URL}/sessions`, { method: 'POST' });
  if (!response.ok) throw await readError(response);
  const data = await response.json();
  return data.session_id as string;
}

export async function getSession(sessionId: string): Promise<{ ready: boolean; docs: DocStatus[] }> {
  const response = await fetch(`${API_BASE_URL}/sessions/${sessionId}`);
  if (!response.ok) throw await readError(response);
  return response.json();
}

export async function getStatus(sessionId: string): Promise<{ ready: boolean; docs: DocStatus[] }> {
  const response = await fetch(`${API_BASE_URL}/status?session_id=${encodeURIComponent(sessionId)}`);
  if (!response.ok) throw await readError(response);
  return response.json();
}

export function uploadPdfs(
  sessionId: string,
  files: File[],
  onProgress: (ratio: number) => void,
): Promise<{ docs: DocStatus[] }> {
  return new Promise((resolve, reject) => {
    const form = new FormData();
    files.forEach((file) => form.append('files', file));
    form.append('session_id', sessionId);
    const request = new XMLHttpRequest();
    request.open('POST', `${API_BASE_URL}/upload_pdf`);
    request.upload.onprogress = (event) => {
      if (event.lengthComputable) onProgress(event.loaded / event.total);
    };
    request.onload = () => {
      const body = JSON.parse(request.responseText || '{}');
      if (request.status >= 400) {
        const error = body.error || {};
        reject(new ApiError(request.status, error.code || 'error', error.message || `HTTP ${request.status}`));
        return;
      }
      resolve(body);
    };
    request.onerror = () => reject(new ApiError(0, 'network', 'Upload failed.'));
    request.send(form);
  });
}

export async function deleteDocument(sessionId: string, docId: string): Promise<void> {
  const response = await fetch(`${API_BASE_URL}/sessions/${sessionId}/documents/${docId}`, { method: 'DELETE' });
  if (!response.ok) throw await readError(response);
}

export async function deleteSession(sessionId: string): Promise<void> {
  const response = await fetch(`${API_BASE_URL}/sessions/${sessionId}`, { method: 'DELETE' });
  if (!response.ok && response.status !== 400) throw await readError(response);
}

/** Fire-and-forget cleanup that survives page unload. Uses the existing POST /cleanup route. */
export function beaconCleanup(sessionId: string): boolean {
  return navigator.sendBeacon(`${API_BASE_URL}/cleanup?session_id=${encodeURIComponent(sessionId)}`);
}

export interface ChatPayload {
  answer: string;
  sources: Source[];
  ungrounded: boolean;
  indexing: string[];
  unsupported_docs: string[];
  degraded?: boolean;
}

export async function ask(
  sessionId: string,
  question: string,
  history: { role: string; content: string }[],
): Promise<ChatPayload> {
  const response = await fetch(`${API_BASE_URL}/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
    body: JSON.stringify({ session_id: sessionId, question, history }),
  });
  if (!response.ok) throw await readError(response);
  return response.json();
}

/** Split an SSE byte stream into frames. sse-starlette separates events with \r\n\r\n. */
export function takeSseFrames(buffer: string, flush: boolean): { frames: string[]; rest: string } {
  const normalized = buffer.replace(/\r\n/g, '\n').replace(/\r/g, '\n');
  const parts = normalized.split('\n\n');
  if (!flush) {
    return { frames: parts.slice(0, -1), rest: parts[parts.length - 1] ?? '' };
  }
  return { frames: parts.filter((part) => part.trim()), rest: '' };
}

function applySseFrame(
  frame: string,
  onToken: (text: string) => void,
): ChatPayload | null {
  const event = frame.match(/^event: (.+)$/m)?.[1]?.trim() || 'message';
  const dataLine = frame.match(/^data: (.+)$/m)?.[1] ?? '{}';
  const data = JSON.parse(dataLine);
  if (event === 'token') onToken(data.text || '');
  if (event === 'error') throw new ApiError(503, data.code || 'error', data.message || 'Stream failed.');
  return event === 'done' ? data : null;
}

export async function streamChat(
  sessionId: string,
  question: string,
  history: { role: string; content: string }[],
  onToken: (text: string) => void,
): Promise<ChatPayload> {
  const response = await fetch(`${API_BASE_URL}/chat?stream=true`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
    body: JSON.stringify({ session_id: sessionId, question, history }),
  });
  if (!response.ok || !response.body) throw await readError(response);
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let donePayload: ChatPayload | null = null;
  const consume = (flush: boolean) => {
    const taken = takeSseFrames(buffer, flush);
    buffer = taken.rest;
    for (const frame of taken.frames) {
      const done = applySseFrame(frame, onToken);
      if (done) donePayload = done;
    }
  };
  while (true) {
    const { value, done } = await reader.read();
    buffer += decoder.decode(value, { stream: !done });
    consume(done);
    if (done) break;
  }
  if (!donePayload) throw new ApiError(500, 'stream', 'The answer stream ended early.');
  return donePayload;
}
