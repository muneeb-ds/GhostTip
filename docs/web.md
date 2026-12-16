# GhostTip web UI — architecture & API contract

This document is the single source of truth for the web frontend (`frontend/`) and the
local backend (`src/hh/web/`). Both sides are built independently against this contract.

```
┌──────────────────────────── browser ────────────────────────────┐
│  frontend/  (React + Vite + TypeScript, standalone)             │
│  Capture ──upload──▶ Process (polls) ──▶ Result                 │
└───────────────────────────────┬─────────────────────────────────┘
                                │ /api/*  (multipart + JSON)
┌───────────────────────────────▼─────────────────────────────────┐
│  src/hh/web/  (FastAPI, local only)                              │
│  pipeline.py: decode → track → resample 60 Hz → Inferencer      │
│  store.py:    data/capture/web/<session-id>/                    │
│  jobs.py:     one background worker, stage progress             │
└─────────────────────────────────────────────────────────────────┘
```

The repository stays modular:

| Path | Role |
| --- | --- |
| `frontend/` | Standalone JS app: own `package.json`, build output in `frontend/dist/` (git-ignored). No Python here. |
| `src/hh/web/` | FastAPI backend, part of the `hh` package. Imports `hh.*`, never imports `frontend/`. |
| `src/hh/cli.py` | Gains a `serve` subcommand that launches uvicorn. |
| `docs/mockups/lab-bench.html` | Chosen visual design. The frontend must match its look and structure. |
| `data/capture/web/<id>/` | Runtime capture sessions (git-ignored via `data/capture/`). |

Run it:

```bash
.venv/bin/pip install -e ".[web]"          # backend deps (fastapi, uvicorn, python-multipart)
cd frontend && npm install && npm run build # frontend -> frontend/dist/
cd .. && .venv/bin/python -m hh.cli serve   # http://127.0.0.1:8000
```

Dev mode: `.venv/bin/python -m hh.cli serve --port 8000` plus `cd frontend && npm run dev`
(Vite on :5173 proxies `/api` to `127.0.0.1:8000`).

---

## 1. Pipeline rules (backend)

The research models were trained on **60 Hz** sequences. Webcam recordings are ~30 fps with
variable timing, so the backend re-times the tracked pen-tail trajectory before inference.

1. **decode** — read the uploaded video into frames with `cv2.VideoCapture`. `n = len(frames)`.
   - `duration_ms` comes from the browser (`meta.duration_ms`, wall clock). If missing or
     `<= 0`, derive it from `fps_hint` (or container fps, else 30): `duration_ms = n / fps * 1000`.
   - `fps_effective = n / (duration_ms / 1000)`.
   - Target 60 Hz length: `n60 = max(2, round(duration_ms / 1000 * 60))`.
   - Stage detail: `"{n} frames · {w}×{h} · {fps_effective:.1f} fps"`.
2. **track** — `tail_raw = hh.track.pen_tail.track_frames(frames)` → `[n, 2]`, NaN where no pen.
   - `valid_frames = count(finite rows)`, `coverage = valid_frames / n`.
   - If `valid_frames == 0` → this stage fails: `"No pen was detected in any frame. Check lighting and framing, then retake."`
   - Fill NaN gaps by linear interpolation over frame index (needs ≥ 2 valid frames; with one
     valid frame repeat it), then linearly resample `[n, 2] → [n60, 2]` over the frame-index
     axis (`np.interp` per column; same for `n == 1`).
   - `tail60` is finite, `float32`, camera-normalised (px / frame width, both axes).
   - Stage detail: `"{valid} / {n} valid · {coverage*100:.1f}% coverage"`.
3. **stroke** — `motion_features(tail60)` → stroke U-Net → `stroke_prob [n60]` in `[0,1]`.
   - Stage detail: `"stroke U-Net · {n60:,} steps at 60 Hz"`.
4. **segment** — `segment_characters(tail60, stroke_prob)` at the default 60 Hz
   (`step_rate=60.0`). Stage detail: `"{k} character ranges found"`.
5. **recognise** — per segment: resample to 96 steps → `TrajReconstructor` →
   normalise → `CharTransformer` → `(raw_char, confidence)`.
   - Also expose the reconstructed tip in the **camera frame** per segment (`tip_frame`), filled
     at 60 Hz (`[n60, 2]`, NaN outside segments): resample the 96-step `tip_pred` to
     `end - start` steps and store at `tip_frame[start:end]`.
   - Stage detail: `"mean confidence {mean:.2f}"` or `"0 segments"`.
6. **spell** — `SpellCorrector.correct(raw)` → corrected text. If raw is empty this stage is
   `skipped`, detail `"no characters to correct"`; otherwise detail `"\"{raw}\" → \"{corrected}\""`.

### `src/hh/decode/decode.py` changes (backward compatible)

- `Prediction` gains `tip_frame: np.ndarray | None = None` — `[T, 2]` camera-frame
  reconstructed tip, NaN outside segments (the existing `tip` field is the 20×20 character-box
  trajectory and stays unchanged).
- `Inferencer.predict(tail, *, spell=True, segments=None, progress=None)` — optional
  `progress: Callable[[str, dict], None] | None = None`; no-op default. It is called at:
  - `progress("stroke", {"steps": T, "pen_down_frac": float})` right after stroke probs;
  - `progress("segment", {"count": len(segments), "segments": segments})` right after segmentation;
  - `progress("recognise", {"count": len(labels), "mean_confidence": float})` after the loop;
  - `progress("spell", {"raw": raw, "corrected": text})` at the end.
  All existing callers and tests must behave identically.

### Warnings (computed in the pipeline, returned in the result)

| code | condition | message |
| --- | --- | --- |
| `low_coverage` | `coverage < 0.60` | `"Pen tail was detected in only {pct:.0f}% of frames — results may be unreliable. Try a plain light background and keep the pen in the guide."` |
| `no_segments` | `len(segments) == 0` | `"No handwriting strokes were found. Make sure the pen moves inside the guide while recording."` |
| `low_confidence` | segments exist and `mean_confidence < 0.60` | `"Character confidence is low — treat this output as a rough guess."` |

---

## 2. HTTP API

All routes are under `/api`, JSON unless stated. Errors use `{"detail": "message"}`.
Session ids match `^[0-9A-Za-z_-]+$` (format `YYYYMMDD-HHMMSS-<6 hex>`, e.g.
`20261217-004501-a1b2c3`). Unknown/invalid id → 404.

### `GET /api/health`
```json
{
  "ok": true,
  "models": {"stroke": true, "recon": true, "clf": true},
  "device": "cpu",
  "artifacts_dir": "artifacts",
  "sessions_dir": "data/capture/web",
  "version": "0.1.0"
}
```
The inferencer is loaded once at app startup (models live in `artifacts/`). If loading fails,
`ok` is still returned by the route but the app must report the failure on session creation
with a clear 503 `detail`.

### `POST /api/preflight`
`multipart/form-data`, field `frame`: an image blob (JPEG/PNG). Returns the tracker's opinion
on a single frame (used for the live "pen tail locked" dot while framing):
```json
{"detected": true, "tail": [0.412, 0.208]}
```
`{"detected": false, "tail": null}` when nothing is found. Decode with
`cv2.imdecode`; undecodable image → 400. Detection: run `track_frames([img])[0]`; a row with
finite values is a detection. Values rounded to 5 decimals.

### `POST /api/sessions`
`multipart/form-data`:
- `video` — recorded blob (webm or mp4), required, non-empty.
- `meta` — JSON string, optional:
  `{"duration_ms": 21400, "width": 1280, "height": 720, "fps_hint": 30.0}`.

Saves `video.<ext>` (extension from the uploaded filename, `.webm` fallback; accept
`.webm .mp4 .mov .mkv`) and `meta.json` into `data/capture/web/<id>/`, starts the background
job and returns **202**:
```json
{"id": "20261217-004501-a1b2c3", "status": "queued"}
```

### `GET /api/sessions/{id}/status`
```json
{
  "id": "20261217-004501-a1b2c3",
  "status": "processing",
  "stage": "recognise",
  "error": null,
  "stages": [
    {"key": "decode",   "label": "Decode frames",          "state": "done",    "detail": "642 frames · 1280×720 · 30.0 fps", "ms": 1100},
    {"key": "track",    "label": "Track pen tail",         "state": "done",    "detail": "631 / 642 valid · 98.3% coverage", "ms": 4200},
    {"key": "stroke",   "label": "Detect strokes",         "state": "done",    "detail": "stroke U-Net · 1,284 steps at 60 Hz", "ms": 400},
    {"key": "segment",  "label": "Segment characters",     "state": "done",    "detail": "5 character ranges found", "ms": 50},
    {"key": "recognise","label": "Reconstruct & recognise","state": "running", "detail": "", "ms": null},
    {"key": "spell",    "label": "Spell correct",          "state": "pending", "detail": "", "ms": null}
  ]
}
```
- Fixed stage order/keys/labels exactly as above.
- `status`: `queued` | `processing` | `done` | `error`. `stage` is the running stage key or
  `null` when queued.
- Stage `state`: `pending` | `running` | `done` | `skipped` | `error`. `ms` is an integer once
  finished, `null` otherwise. When a stage fails, its state is `error`, later stages stay
  `pending`, `status` is `error`, and `error` holds a human-readable message.
- A finished session keeps returning the completed stage list. Status is also reconstructed
  from disk after a server restart when `result.json` exists (all stages `done`, timings from
  `result.timings_ms`). A session directory without a result and no active job →
  `status: "error"`, `error: "Session was interrupted before processing finished."`.

### `GET /api/sessions/{id}/result`
Returns the saved `result.json` once `status == "done"`. Still processing → **409**
`{"detail": "Session is still processing"}`; failed → **409** `{"detail": "<error>"}`; unknown → 404.

```json
{
  "id": "20261217-004501-a1b2c3",
  "created_at": "2026-12-17T00:45:01Z",
  "video": {
    "frames": 642, "width": 1280, "height": 720,
    "duration_ms": 21400, "fps_effective": 30.0, "resampled_hz": 60,
    "url": "/api/sessions/20261217-004501-a1b2c3/media/video"
  },
  "track": {
    "valid_frames": 631, "coverage": 0.983, "hz": 60,
    "tail": [[0.412, 0.208], "... [n60, 2], finite, rounded to 5 decimals"],
    "tip": [[0.401, 0.231], "... [n60, 2], rounded to 5 decimals; null where no segment"]
  },
  "stroke": {"hz": 60, "prob": [0.01, "... [n60], rounded to 4 decimals"]},
  "segments": [
    {"index": 0, "start": 44, "end": 128, "raw_char": "w", "confidence": 0.96}
  ],
  "text": {"raw": "woUJd", "corrected": "would", "mean_confidence": 0.82},
  "timings_ms": {"decode": 1100, "track": 4200, "stroke": 400, "segment": 50, "recognise": 600, "spell": 20, "total": 5900},
  "warnings": [],
  "label": null,
  "media": {
    "video_url": "/api/sessions/20261217-004501-a1b2c3/media/video",
    "thumbnail_url": "/api/sessions/20261217-004501-a1b2c3/media/thumbnail",
    "tracked_video_url": "/api/sessions/20261217-004501-a1b2c3/media/tracked.mp4"
  }
}
```
- `mean_confidence` is `0.0` when there are no segments. `segments[].confidence` rounded to
  4 decimals, `raw_char` is the un-corrected character (`hh.schema.CHARSET[label]`).
- `start`/`end` are 60 Hz indices, `[start, end)`.
- Files written to the session dir: `result.json`, `tail.npy` (`tail60` float32 `[n60, 2]`),
  `thumb.jpg`, `tracked.mp4` (on first export request), `labels.txt` (on label save).
- The ground-truth label is stored in `meta.json` (and `labels.txt`); the `label` field of
  this response is overlaid from `meta.json` so a reopened session shows its saved label.
- `thumb.jpg` = one decoded video frame (e.g. `frames[n // 3]`) encoded as JPEG.

### Media routes
- `GET /api/sessions/{id}/media/video` — the uploaded video file, inline, correct
  `video/webm` or `video/mp4` media type, seeking via HTTP Range must work
  (`FileResponse` from Starlette does this).
- `GET /api/sessions/{id}/media/thumbnail` — `thumb.jpg` (`image/jpeg`), 404 if absent.
- `GET /api/sessions/{id}/media/tracked.mp4` — lazily renders and caches an annotated MP4
  (`video/mp4`) at the video's native fps: pen-tail trail polyline in `#C4432B` BGR
  `(43, 67, 196)` up to the current frame, current-tail dot, reconstructed-tip path in blue
  `(216, 79, 31)` if finite, and a bottom legend strip with the raw and corrected text plus
  each segment's character. Use `cv2.VideoWriter` with `mp4v`; write to a temp path then rename.
  Not done → 409, unknown → 404, encoder unavailable → 500 with detail. Rendering concurrently
  for the same id must not corrupt the cache (simple per-id lock or temp-file rename).

### `GET /api/sessions?limit=20`
Newest first. Scans `sessions_dir/*/meta.json`:
```json
{"sessions": [
  {
    "id": "20261217-004501-a1b2c3", "created_at": "2026-12-17T00:45:01Z",
    "status": "done", "text": "would", "raw_text": "woUJd", "mean_confidence": 0.82,
    "duration_ms": 21400, "frames": 642, "coverage": 0.983, "label": null,
    "thumbnail_url": "/api/sessions/20261217-004501-a1b2c3/media/thumbnail"
  }
]}
```
For active/queued sessions use live job status; done/error come from disk. Fields that need a
result (`text`, `raw_text`, `mean_confidence`, `frames`, `coverage`) are `null` when unavailable.
`thumbnail_url` may still be returned; it 404s until the thumbnail exists.

### `POST /api/sessions/{id}/label`
Body `{"text": "would"}` (≤ 500 chars, strip whitespace; empty clears the label). Updates
`meta.json` `label` and writes `labels.txt`:
```
# ground truth label for this take (GhostTip web capture)
<text>
```
Returns `{"id": "...", "label": "would"}`. Unknown id → 404.

### Static files
`create_app(frontend_dist=...)` mounts `frontend/dist` at `/` with `html=True` when the
directory contains `index.html` (after all `/api` routes). Unmatched `/api/*` paths return a
JSON 404, not the static 404 page.

---

## 3. Backend module layout (`src/hh/web/`)

| File | Responsibility |
| --- | --- |
| `__init__.py` | exports `create_app`, `Settings` |
| `config.py` | `Settings` dataclass: `artifacts_dir="artifacts"`, `sessions_dir="data/capture/web"`, `frontend_dist="frontend/dist"`, `device="cpu"` (env overrides `HH_ARTIFACTS`, `HH_SESSIONS_DIR`, `HH_FRONTEND_DIST`, `HH_DEVICE` are nice to have) |
| `store.py` | session ids, dirs, meta/result read+write, listing summaries, labels, safe id validation |
| `pipeline.py` | pure logic (no FastAPI imports): decode → track → resample → `Inferencer.predict(progress=...)` → result dict, warnings, thumbnail bytes; annotated-MP4 renderer |
| `jobs.py` | `JobManager`: in-memory job table + single `ThreadPoolExecutor(max_workers=1)`, stage snapshots, submit(), status(id), result(id) |
| `app.py` | `create_app(settings: Settings | None = None, *, inferencer=None) -> FastAPI`: routes above, static mount, lifespan startup loads `Inferencer.from_artifacts(...)` (tests may pass an `inferencer` stub or the real one) |

Implementation notes:
- Threading: heavy work runs in the worker thread. Concurrent uploads queue (≈ one at a time).
  `GET status` is lock-protected snapshot read. Use `time.perf_counter()` for timings.
- Pipeline errors → stage `error` state with the exception message (friendly message for
  known cases like zero frames or zero detections, `str(exc)` otherwise).
- `hh serve` CLI: `python -m hh.cli serve [--host 127.0.0.1] [--port 8000] [--artifacts artifacts] [--sessions-dir data/capture/web] [--frontend-dist frontend/dist] [--device cpu]`.
  Lazily import uvicorn; if missing print `Web UI dependencies missing. Run: pip install -e ".[web]"` and exit non-zero. Use `create_app(...)` and `uvicorn.run(app, host=..., port=...)`.
- `pyproject.toml` gains:
  ```toml
  [project.optional-dependencies]
  web = ["fastapi>=0.115", "uvicorn>=0.30", "python-multipart>=0.0.9"]
  ```
- Empty/odd inputs: empty video blob → 400; undecodable video (0 frames) → stage `decode`
  error `"No video frames could be decoded."`; 1-frame video is fine (n60 = 2).
- Logging: standard `logging` logger `hh.web`, no prints.

### Backend tests (new)
- `tests/test_web_pipeline.py`: resampling/timing helpers; a synthetic clip built from
  `hh.cli._synthesize_text` + `hh.synth.video.render_pen_frames` (take every 2nd 60 Hz sample
  → 30 fps frames; duration = n/30 s) fed through the pipeline with the real Inferencer;
  assert result schema, finite arrays of length `n60`, stage timing keys, warnings logic
  (including a no-pen clip raising the friendly error).
- `tests/test_web_api.py`: FastAPI `TestClient` against `create_app(Settings(...))` with temp
  dirs: health, preflight (detected + not detected), upload → poll status → result → media
  routes → label → sessions list; 404/409/400 paths. Keep the suite fast (< ~40 s total);
  use a short synthetic clip (a few dozen frames) for the API test.
- `.venv/bin/pip install -e ".[web]" httpx` enables everything; run
  `.venv/bin/python -m pytest tests -q` (existing 112 tests must still pass).

---

## 4. Frontend (`frontend/`)

Stack: React 18 + Vite + TypeScript, **no UI or chart libraries** (inline SVG / canvas), plain
CSS. `npm run build` = `tsc --noEmit && vite build`, output `frontend/dist`.
`vite.config.ts`: react plugin; `server.proxy['/api'] = 'http://127.0.0.1:8000'`.

Visual design: **Lab Bench** — follow `docs/mockups/lab-bench.html` (open it in a browser to
see the three screens: `01 Capture`, `02 Process`, `03 Result`). Reuse its CSS tokens,
typography (serif hero + mono data + system UI chrome), borders, kickers, figure captions and
spacing. Real content replaces the mockup's sample data.

```
paper #F4F1EA   ink #15191E   muted #6A6F77   rule #D9D3C5   card #FBF9F4
accent blue #1F4FD8   alert/pen-tail #C4432B   ok #2E7D4F
serif: "Iowan Old Style","Palatino Linotype",Palatino,Georgia,serif
mono:  "SF Mono",ui-monospace,Menlo,Consolas,monospace
sans:  -apple-system,BlinkMacSystemFont,"Helvetica Neue",Arial,sans-serif
```

Suggested files (keep components small and typed):
```
frontend/
  index.html  package.json  tsconfig.json  vite.config.ts  .gitignore
  src/main.tsx  src/App.tsx  src/styles.css
  src/types.ts  src/api.ts  src/lib/format.ts
  src/hooks/useRecorder.ts
  src/components/Header.tsx  HeaderStatus?  HistoryList.tsx
  src/components/CameraStage.tsx  StageLedger?  StrokeChart.tsx  VideoOverlay.tsx  ConfidenceStrip.tsx
  src/screens/CaptureScreen.tsx  ProcessScreen.tsx  ResultScreen.tsx
```

### App state (`App.tsx`)
- On boot: `GET /api/health` → header status: green dot `Models loaded · cpu · local`
  (use `health.device`), or red dot `Backend offline` when the request fails. While loading:
  neutral dot `Connecting…`.
- Support deep links: on load, if `?session=<id>` is present, fetch that session's status and
  jump to Process (queued/processing/error) or Result (done → fetch result). Keep the URL in
  sync with `history.replaceState` when the phase changes (and drop the param on Capture).
- Deep-link/API errors must never crash the app — show a readable message and offer Capture.

### Header
Brand `GhostTip` + tiny caps `Lab Bench`; centre step switcher `01 Capture / 02 Process /
03 Result` (mono, bordered group, active = ink fill). Capture is always clickable; Process and
Result are enabled only when a session is active/finished. Right: health status.

### Capture screen
- Two-column layout as in the mockup (`minmax(0,1fr) 330px`, stacks below 980 px):
  left camera stage + live status/tracker block; right side rail.
- On mount request the webcam:
  `getUserMedia({video: {width:{ideal:1280}, height:{ideal:720}, frameRate:{ideal:30}}, audio:false})`.
  Show the preview (`<video muted playsInline autoPlay>`) inside the bordered stage
  (`aspect-ratio` matching the stream, default 16/9). While no stream/permission: same stage
  panel with a clear message + `Enable camera` / `Retry camera` button. Permission or device
  errors get human-readable text.
- **Guide overlay** (DOM only — never drawn into the recording): dashed box left 5 %, top 5 %,
  width 90 %, height 57 %, corner ticks, label `SAFE ZONE · HAND + UPPER PEN`, darkens the
  area outside. This matches `hh record`.
- **Live tracking check**: while the stream is live (not recording, not reviewing) poll
  `POST /api/preflight` every ~600 ms with a JPEG frame grabbed from the preview at 480×270
  (quality 0.7). Show a red dot on the preview at the returned tail position and the status
  block: green `Pen tail locked` + mono coords, or red `Pen not detected — adjust` . Dot
  placement: `left = tail[0]*100%`, `top = tail[1] * videoWidth/videoHeight * 100%` (both tail
  axes are normalised by frame width). Guard against stale responses; stop while recording.
- **Device + take length**: camera picker (`enumerateDevices` video inputs, re-open stream on
  change) and 15 / 30 / 60 s picker (default 30) styled like the mockup's `.pick` group.
- **Recording** (`useRecorder`): `MediaRecorder` on the camera stream; choose the first
  supported mime of `video/webm;codecs=vp9`, `video/webm;codecs=vp8`, `video/webm`,
  `video/mp4`. Timer (mm:ss.d) updated every 100 ms; auto-stop at the chosen limit. During
  recording show the `REC` pill + live timer over the stage and change the primary button to
  `■ Stop recording`.
- **Review**: after stop, show the recorded clip (`<video controls src={objectUrl}>`) inside the
  stage with `Use take — decode this` (primary) and `Take again` (ghost). Keep the camera
  stream alive for retake.
- **Upload**: `POST /api/sessions` multipart (`video` blob + `meta` JSON:
  `{duration_ms, width, height, fps_hint}`). Button shows `Uploading…` while in flight; on 202
  call `onSessionCreated(id)` → App switches to Process. On failure show the message and let
  the user retry.
- Side rail: kicker `Session`, serif `Record your pen.`, short lede, status rows (Tracker,
  Tail coordinates, Camera), device/take controls, primary/ghost buttons, numbered steps
  (frame the pen tail / write for the camera / stop and let it decode), prototype note, and a
  compact **Recent takes** list from `GET /api/sessions` (mono rows: text or `No text`, status;
  click a done session to open its Result). Refresh the list whenever Capture is shown.
- On unmount stop all media tracks, timers and the preflight loop; revoke object URLs.

### Process screen
- Layout as in the mockup: left still + facts; right stage ledger.
- Poll `GET /api/sessions/{id}/status` every ~350 ms (no overlapping requests). Header:
  kicker `Processing · Take`, serif `Processing your take.`; right meta `Stage n of 6 · Elapsed 00:05.8`
  with a 3 px progress bar (done stages / 6).
- Ledger rows from `status.stages`: number `01…06`, serif stage label, mono detail, right
  column ms (`1.1s ✓`) when finished / spinner when running / `—` when pending. Running row
  gets the blue tint + left rule; pending rows dimmed; failed row red with the error message.
- Left column: the uploaded video as a muted still inside the bordered frame with scan-line,
  caption `Take · {frames} frames · {w}×{h} · {fps} fps` once known; a small mono "Live stage
  log" card listing finished stages' details and the running stage with a spinner.
- When `status == "done"` fetch the result and call `onDone(result)`. On `status == "error"`
  show a clear error panel with the message and a `Retake` action (`onRetake`).
  `Cancel & retake` link returns to Capture.

### Result screen (Lab Bench figure page)
- Data comes from `SessionResult`. Header block: kicker `Decoded text`, toggle
  `Corrected | Raw` (default Corrected), serif hero word (displayed text; `—` when empty),
  small red `NN% conf` annotation when there are segments; sub-line
  `raw model output: <raw> · corrected by wordlist: <corrected>`; right-hand stats strip:
  `Frames`, `Coverage` (xx.x%), `Chars` (segments count), `Runtime` (total s, 1 decimal).
- Warnings from `result.warnings` appear as a bordered notice between header and strip
  (alert-coloured left rule, mono small caps label). Zero-segment results show `—` and the
  `no_segments` warning instead of crashing.
- Confidence strip: one cell per segment — serif `raw_char`, small mono confidence, 3 px bar
  (`confidence*100%`, blue; alert colour and label `low confidence` when `< 0.75`, otherwise
  `raw · <char>`).
- **Fig. 1 — video overlay**: `<video controls playsInline src={video_url}>` inside the
  bordered 16:9 frame with an absolutely positioned `<canvas>` (device-pixel-ratio aware,
  `pointer-events:none`, resized via `ResizeObserver`). Render in step with playback
  (`timeupdate`/`seeked`/`loadedmetadata` + rAF while playing):
  - map video time to the 60 Hz track: `k = floor(clamp(t/duration,0,1) * (T-1))`;
  - draw the pen-tail polyline `tail[0..k]` in `#C4432B` (3.5 px, round caps), current point
    as a filled dot with white ring;
  - for each segment with `start <= k`, draw a small label box near `tail[start]` containing
    `raw_char` (card fill, ink border; alert border when `confidence < 0.75`);
  - a small `Show reconstructed tip` toggle draws `tip` polylines in dashed blue `#1F4FD8`;
  - coordinate mapping must account for `object-fit` (tail is normalised by frame width for
    both axes: `px = tx * frameWidthPx`, `py = ty * frameWidthPx` in the displayed frame).
  - Caption: `Fig. 1 — Pen-tail track over the take. Dot = current frame. Boxes = recognised segment labels.`
- **Fig. 2 — stroke chart**: inline SVG (viewBox `0 0 1000 140`, preserveAspectRatio none)
  area + line of `stroke.prob` in blue over the card background; segment bands as absolutely
  positioned shaded columns with borders; playhead line synced to the same video current
  time; footer line `stroke probability · pen on paper` / `{T} steps @ 60 Hz`; time axis ticks
  `0.0 s … {duration} s`; caption
  `Fig. 2 — Stroke U-Net output with {N} segmented character ranges shaded.`
- Footer: action row — `Copy text` (copies corrected text, falls back to raw; `Copied ✓`
  confirmation), `Export annotated video` (download `tracked_video_url`), `Download
  diagnostics (.json)` (client-side blob of the result), `Retake` (`onRetake`); plus an
  optional ground-truth input `What did you actually write?` + `Save` calling
  `POST /api/sessions/{id}/label` (pre-filled with `result.label`, shows `Saved ✓`). Prototype
  note on the right: synthetic-trained models, runs locally, saved under `data/capture/web/`.

### TypeScript types (`types.ts`)
Mirror the JSON exactly: `Health`, `StageState`, `StageStatus`, `SessionStatus`,
`PreflightResult`, `SessionSummary`, `SessionsList`, `SessionResult` (`VideoInfo`, `TrackInfo`,
`StrokeInfo`, `SegmentInfo`, `TextInfo`, `WarningInfo`, `MediaInfo`), `SessionMetaInput`.

---

## 5. Definition of done

- Backend: `pip install -e ".[web]"`, `pytest tests -q` green (old + new tests); `hh serve`
  serves the API and built frontend; end-to-end upload → status → result works with a
  synthetic webm/mp4 clip.
- Frontend: `npm run build` passes with no TypeScript errors; app works against the running
  backend: capture screen with real camera → process → result (or synthetic session via
  `?session=<id>`); deep link reloads into the right screen; mockup-A look preserved.
- Nothing in `frontend/` is imported by Python and no UI code lives under `src/hh/`.
