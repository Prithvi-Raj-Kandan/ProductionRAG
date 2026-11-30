import { createSession, getSession } from './api';

const STORAGE_KEY = 'productionrag.session';

export async function loadSession(): Promise<string> {
  const existing = localStorage.getItem(STORAGE_KEY);
  if (existing) {
    try {
      await getSession(existing);
      return existing;
    } catch {
      localStorage.removeItem(STORAGE_KEY);
    }
  }
  const created = await createSession();
  localStorage.setItem(STORAGE_KEY, created);
  return created;
}

export function rememberSession(sessionId: string) {
  localStorage.setItem(STORAGE_KEY, sessionId);
}
