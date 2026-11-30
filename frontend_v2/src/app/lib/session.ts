import { beaconCleanup } from './api';

/**
 * Cleans up every open chat's session when the page is refreshed or closed.
 * Chats live only in memory, so nothing survives the reload to reuse these sessions.
 * Returns an unsubscribe function.
 */
export function cleanupSessionsOnUnload(getSessionIds: () => string[]): () => void {
  const handler = () => {
    for (const sessionId of getSessionIds()) beaconCleanup(sessionId);
  };
  window.addEventListener('beforeunload', handler);
  return () => window.removeEventListener('beforeunload', handler);
}
