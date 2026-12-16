/** Display formatting helpers shared across screens. */

/** Wall-clock duration as `mm:ss.d` (e.g. 21400 → "00:21.4"). */
export function formatDuration(ms: number): string {
  const total = Math.max(0, ms);
  const minutes = Math.floor(total / 60_000);
  const seconds = Math.floor((total % 60_000) / 1000);
  const tenths = Math.floor((total % 1000) / 100);
  const mm = String(minutes).padStart(2, '0');
  const ss = String(seconds).padStart(2, '0');
  return `${mm}:${ss}.${tenths}`;
}

/** Milliseconds as a compact seconds string for the ledger: 1100 → "1.1s", 50 → "0.05s". */
export function formatMs(ms: number): string {
  const s = ms / 1000;
  return `${Number(s.toFixed(2))}s`;
}

/** Fraction (0..1) as one-decimal percentage: 0.983 → "98.3%". */
export function formatPercent(fraction: number): string {
  return `${(fraction * 100).toFixed(1)}%`;
}

/** Seconds with fixed decimals, e.g. 5.9 → "5.9 s". */
export function formatSeconds(seconds: number, digits = 1): string {
  return `${seconds.toFixed(digits)} s`;
}
