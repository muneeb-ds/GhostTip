/** App phase + header (brand, step switcher, backend health status). */
import type { Health } from '../types';

export type Phase = 'capture' | 'processing' | 'result';

export type HealthView =
  | { kind: 'connecting' }
  | { kind: 'online'; health: Health }
  | { kind: 'offline' };

interface HeaderProps {
  phase: Phase;
  health: HealthView;
  /** Process tab is enabled only when a session is active/finished. */
  canProcess: boolean;
  /** Result tab is enabled only when a finished result exists. */
  canResult: boolean;
  onNavigate: (phase: Phase) => void;
}

function HealthStatus({ health }: { health: HealthView }): JSX.Element {
  if (health.kind === 'online') {
    return (
      <div className="hstatus">
        <span className="dot" />
        Models loaded · {health.health.device} · local
      </div>
    );
  }
  if (health.kind === 'offline') {
    return (
      <div className="hstatus">
        <span className="dot bad" />
        Backend offline
      </div>
    );
  }
  return (
    <div className="hstatus">
      <span className="dot idle" />
      Connecting…
    </div>
  );
}

export default function Header({
  phase,
  health,
  canProcess,
  canResult,
  onNavigate,
}: HeaderProps): JSX.Element {
  return (
    <header>
      <div className="brand">
        <b>GhostTip</b>
        <span>Lab Bench</span>
      </div>
      <nav>
        <button
          type="button"
          className={phase === 'capture' ? 'on' : ''}
          onClick={() => onNavigate('capture')}
        >
          01 Capture
        </button>
        <button
          type="button"
          className={phase === 'processing' ? 'on' : ''}
          disabled={!canProcess}
          onClick={() => onNavigate('processing')}
        >
          02 Process
        </button>
        <button
          type="button"
          className={phase === 'result' ? 'on' : ''}
          disabled={!canResult}
          onClick={() => onNavigate('result')}
        >
          03 Result
        </button>
      </nav>
      <HealthStatus health={health} />
    </header>
  );
}
