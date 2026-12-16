/**
 * App shell: phase state (capture → processing → result), boot health check,
 * and ?session=<id> deep links kept in sync with history.replaceState.
 * API errors never crash the app — they render readable notices.
 */
import { useCallback, useEffect, useState } from 'react';
import { apiErrorMessage, getHealth, getResult, getStatus } from './api';
import Header, { type HealthView, type Phase } from './components/Header';
import CaptureScreen from './screens/CaptureScreen';
import ProcessScreen from './screens/ProcessScreen';
import ResultScreen from './screens/ResultScreen';
import type { SessionResult } from './types';

export default function App(): JSX.Element {
  const [phase, setPhase] = useState<Phase>('capture');
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [result, setResult] = useState<SessionResult | null>(null);
  const [health, setHealth] = useState<HealthView>({ kind: 'connecting' });
  const [notice, setNotice] = useState<string | null>(null);

  /** Keep the URL in sync: ?session=<id> off Capture, on Process/Result. */
  const syncUrl = useCallback((nextPhase: Phase, id: string | null) => {
    const url = new URL(window.location.href);
    if (nextPhase !== 'capture' && id !== null) {
      url.searchParams.set('session', id);
    } else {
      url.searchParams.delete('session');
    }
    window.history.replaceState(null, '', url.toString());
  }, []);

  const goCapture = useCallback(() => {
    setPhase('capture');
    setSessionId(null);
    setResult(null);
    setNotice(null);
    syncUrl('capture', null);
  }, [syncUrl]);

  /** Point the app at a session without fetching anything yet. */
  const startSession = useCallback(
    (id: string) => {
      setNotice(null);
      setSessionId(id);
      setResult(null);
      setPhase('processing');
      syncUrl('processing', id);
    },
    [syncUrl],
  );

  /** Deep link / history click: route by live status (done → Result). */
  const openSession = useCallback(
    async (id: string) => {
      startSession(id);
      try {
        const s = await getStatus(id);
        if (s.status === 'done') {
          const r = await getResult(id);
          setSessionId(id);
          setResult(r);
          setPhase('result');
          syncUrl('result', id);
        }
        // queued / processing / error stay on ProcessScreen (poll or panel).
      } catch (err) {
        // goCapture clears the notice, so set the message after it (batched).
        goCapture();
        setNotice(apiErrorMessage(err));
      }
    },
    [startSession, syncUrl, goCapture],
  );

  const handleDone = useCallback(
    (r: SessionResult) => {
      setResult(r);
      setPhase('result');
      syncUrl('result', r.id);
    },
    [syncUrl],
  );

  const handleNavigate = useCallback(
    (p: Phase) => {
      if (p === 'capture') {
        goCapture();
        return;
      }
      if (p === 'processing' && sessionId !== null) {
        setPhase('processing');
        syncUrl('processing', sessionId);
        return;
      }
      if (p === 'result' && result !== null) {
        setPhase('result');
        syncUrl('result', sessionId);
      }
    },
    [goCapture, sessionId, result, syncUrl],
  );

  // Boot: health check + deep-link handling + popstate.
  useEffect(() => {
    let alive = true;
    getHealth()
      .then((h) => {
        if (alive) setHealth({ kind: 'online', health: h });
      })
      .catch(() => {
        if (alive) setHealth({ kind: 'offline' });
      });
    const params = new URLSearchParams(window.location.search);
    const sid = params.get('session');
    if (sid !== null && sid.length > 0) {
      void openSession(sid);
    }
    const onPop = (): void => {
      const p = new URLSearchParams(window.location.search);
      const id = p.get('session');
      if (id !== null && id.length > 0) {
        void openSession(id);
      } else {
        goCapture();
      }
    };
    window.addEventListener('popstate', onPop);
    return () => {
      alive = false;
      window.removeEventListener('popstate', onPop);
    };
  }, [openSession, goCapture]);

  return (
    <>
      <Header
        phase={phase}
        health={health}
        canProcess={sessionId !== null}
        canResult={result !== null}
        onNavigate={handleNavigate}
      />
      <main>
        {notice !== null && (
          <div className="notice">
            <span className="notice-label">Session unavailable</span>
            <p className="notice-text">{notice}</p>
          </div>
        )}
        {phase === 'capture' && (
          <CaptureScreen
            onSessionCreated={startSession}
            onOpenSession={(id) => {
              void openSession(id);
            }}
          />
        )}
        {phase === 'processing' && sessionId !== null && (
          <ProcessScreen sessionId={sessionId} onDone={handleDone} onRetake={goCapture} />
        )}
        {phase === 'result' && result !== null && (
          <ResultScreen result={result} onRetake={goCapture} />
        )}
      </main>
    </>
  );
}
