/** "Recent takes" rail list — GET /api/sessions summaries. */
import type { SessionSummary } from '../types';

const MAX_ROWS = 8;

interface HistoryListProps {
  sessions: SessionSummary[] | null;
  error: string | null;
  onOpen: (session: SessionSummary) => void;
}

function statusWord(s: SessionSummary): string {
  return s.status; // queued | processing | done | error
}

function rowText(s: SessionSummary): string {
  if (s.status === 'done') return s.text && s.text.length > 0 ? s.text : 'No text';
  if (s.status === 'error') return 'Failed take';
  return s.status === 'queued' ? 'Queued' : 'Processing…';
}

export default function HistoryList({
  sessions,
  error,
  onOpen,
}: HistoryListProps): JSX.Element {
  const rows = sessions ? sessions.slice(0, MAX_ROWS) : [];
  return (
    <div className="hist">
      <div className="kicker">Recent takes</div>
      {error !== null && <div className="hist-note">{error}</div>}
      {sessions === null && error === null && (
        <div className="hist-empty">Loading…</div>
      )}
      {sessions !== null && rows.length === 0 && (
        <div className="hist-empty">No takes yet.</div>
      )}
      {rows.length > 0 && (
        <div className="hist-rows">
          {rows.map((s) => {
            const clickable = s.status === 'done';
            return (
              <button
                key={s.id}
                type="button"
                className={`hist-row${clickable ? ' clickable' : ''}`}
                disabled={!clickable}
                title={s.id}
                onClick={() => {
                  if (clickable) onOpen(s);
                }}
              >
                <span className={`hist-text${rowText(s) === 'No text' ? ' empty' : ''}`}>
                  {rowText(s)}
                </span>
                <span className={`hist-status ${s.status}`}>{statusWord(s)}</span>
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}
