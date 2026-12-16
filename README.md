# hidden-handwriting

An open-source research prototype of **pen-tail handwriting inference**: recovering handwritten
text from video that only shows the upper part of a pen (the pen tail), with the pen tip and the
writing surface out of frame. It is a re-implementation in the spirit of
[HW-Spy (Huang & Shin, CCS 2025)](https://doi.org/10.1145/3719027.3765109), built entirely from
open-source, CPU-trainable models.

> **Scope.** This is a controlled, self-recorded research prototype for studying video side-channel
> leakage. It starts from a synthetic bootstrap because no public pen-tail corpus exists; the
> capture tooling and labeling protocol for recording your own authorised sessions are included.
> Accuracy numbers from the synthetic benchmark are **not** real-world accuracy.

## Pipeline

```
webcam / video frames
        │  hh.track.pen_tail        (OpenCV: background subtraction -> pen blob -> top extreme)
        ▼
pen-tail coordinates [T, 2]           (camera-normalised: px / frame_width)
        │  hh.models.StrokeUNet1D   (1D U-Net, per-frame stroke mask: pen-on-paper vs in-air)
        ▼
stroke probabilities [T]
        │  hh.decode.segment        (pen-up gaps + speed/accel features -> character ranges)
        ▼
character segments [start, end)
        │  per segment: resample to 96 steps -> hh.models.TrajReconstructor
        ▼                    (3-layer BiLSTM + affine skip: tail -> hidden tip, same camera frame)
reconstructed tip trajectory [96, 2]  (camera frame)
        │  normalize_tip into a 20x20 character box -> hh.models.CharTransformer
        ▼                                        (small transformer encoder + multi-scale conv head)
character labels + confidences
        │  hh.decode.lm.SpellCorrector   (edit-distance correction over a wordlist)
        ▼
raw text / corrected text
```

### Architecture

![GhostTip architecture: training, evaluation and inference](docs/architecture.png)

The diagram covers the **training / evaluation / inference** flows. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the details and Mermaid versions (rendered source: [docs/architecture.svg](docs/architecture.svg)).

Matches the HW-Spy decomposition: stroke mask prediction, motion-feature character segmentation,
LSTM handwriting reconstruction, transformer-based character inference. The default models are
small (sub-million parameters) and run on CPU.

## Quickstart

```sh
cd hidden-handwriting
.venv/bin/python -m hh.cli synth --isolated 25 --words 320     # build synthetic datasets (shipped split)
.venv/bin/python -m hh.cli train                               # train stroke U-Net, BiLSTM, transformer
.venv/bin/python -m hh.cli eval                                # held-out synthetic metrics -> artifacts/eval_report.json
.venv/bin/python -m hh.cli demo --text "Hello"                 # full pipeline on one synthetic word
```

Run tests: `.venv/bin/python -m pytest tests -q` (131 tests: pipeline, models, tracker, CLI and
web backend).

To record and decode from the browser instead of the CLI, see [Web UI](#web-ui-record-in-the-browser).

## Real capture (authorised self-recording)

```sh
# 1. Record a webcam session. Frame the hand + upper half of the pen only;
#    keep paper, pen tip, and writing surface out of the frame.
.venv/bin/python -m hh.cli record --out data/capture/session --seconds 30

# 2. Edit data/capture/session/labels.txt: "<start_frame> <end_frame> <what was written>"
# 3. Decode the auto-tracked pen-tail track (session/tail.npy)
.venv/bin/python -m hh.cli infer --tail data/capture/session/tail.npy --no-spell
# or track + decode a video / camera / frame dir in one step
.venv/bin/python -m hh.cli track --video path/to/video.mp4 --out tail.npy --infer
```

`record` writes raw JPEG frames to `frames/`, tracks them into `tail.npy`, and creates a
`labels.txt` template. Ground truth for *reconstruction* (the actual tip trajectory) can be
obtained like HW-Spy did: scan the written page, skeletonize the strokes, and use those points as
the target. For a browser-based version of the same capture flow with live framing and decoding,
see [Web UI](#web-ui-record-in-the-browser).

## Web UI (record in the browser)

A local web app records the pen from the webcam, uploads the clip to a local FastAPI backend, and
shows the decoded text together with the pen-tail track, stroke timeline and per-character
confidences. The repository keeps the two halves separate:

- **`frontend/`** — standalone React 18 + Vite + TypeScript single-page app with no UI or chart
  libraries (inline SVG / canvas, hand-written CSS). It talks to the backend only over `/api/*`.
- **`src/hh/web/`** — FastAPI backend inside the `hh` package. It imports the same `hh` pipeline
  the CLI uses and never imports frontend code.

The binding interface is [`docs/web.md`](docs/web.md) (pipeline rules, HTTP API, module layout);
the implemented visual design is [`docs/mockups/lab-bench.html`](docs/mockups/lab-bench.html)
("Lab Bench").

### Run it

```sh
.venv/bin/pip install -e ".[web]"            # fastapi, uvicorn, python-multipart
cd frontend && npm install && npm run build  # -> frontend/dist/ (git-ignored)
cd .. && .venv/bin/python -m hh.cli serve    # http://127.0.0.1:8000
```

Then open <http://127.0.0.1:8000> in a browser that can access the camera. Browsers only expose
`getUserMedia` in a secure context, which includes `http://127.0.0.1` and `localhost`.

`hh serve` accepts `--host 127.0.0.1 --port 8000 --artifacts artifacts --sessions-dir
data/capture/web --frontend-dist frontend/dist --device cpu` (the settings can also be overridden
with `HH_ARTIFACTS`, `HH_SESSIONS_DIR`, `HH_FRONTEND_DIST`, `HH_DEVICE`). The models are loaded
once at startup; the header shows `Models loaded · cpu · local` when the backend is healthy and
`Backend offline` otherwise.

### Screens

| Step | What it does |
| --- | --- |
| **01 Capture** | Live webcam preview with a DOM-only framing guide (hand + upper half of the pen only; never burned into the recording), a live pen-tail check (`POST /api/preflight` every ~600 ms marks the tracked tail), camera picker, 15 / 30 / 60 s take length, recording via `MediaRecorder` (VP9 → VP8 → WebM → MP4) with a timer and auto-stop, then a review clip with **Use take — decode this** / **Take again**. The side rail also lists recent takes from disk. |
| **02 Process** | Polls the session status and renders the stage ledger: decode frames → track pen tail → detect strokes → segment characters → reconstruct & recognise → spell correct. The left column shows the uploaded clip as a still with scan line plus a live stage log. Failures show a readable panel with **Retake**. |
| **03 Result** | Lab Bench figure page: corrected vs raw serif hero with mean confidence and stats (frames, coverage, chars, runtime); diagnostics notices (low coverage, no segments, low confidence); per-character confidence strip; **Fig. 1** video with a synced canvas overlay (pen-tail trail, current-frame dot, recognised segment label boxes, optional dashed reconstructed tip); **Fig. 2** stroke-probability chart with shaded segment bands and a playhead synced to the video; actions for Copy text, Export annotated MP4, Download diagnostics JSON and Retake; plus an optional **What did you actually write?** ground-truth field. |

URL state is deep-linkable: `/?session=<id>` reopens a take in Process or Result, and the
parameter is kept in sync as the phase changes.

### How a take is processed

1. **Decode** — the uploaded blob is read with `cv2.VideoCapture`.
2. **Track + re-time** — the OpenCV tracker returns pen-tail positions per webcam frame. NaN gaps
   are interpolated and the track is linearly resampled from the webcam's effective frame rate to
   **exactly 60 Hz** over the wall-clock duration (`n60 = max(2, round(duration_ms / 1000 * 60))`),
   because the models and segmentation were trained on 60 Hz sequences.
3. **Infer** — `Inferencer.predict` runs the stroke U-Net, character segmentation, BiLSTM
   reconstructor and character transformer, reporting per-stage progress; the spell corrector
   produces the final text.
4. **Persist** — results are written to the session directory and served back to the page.

### Session storage

Each take lives in `data/capture/web/<session-id>/` (`<session-id>` is `YYYYMMDD-HHMMSS-<6 hex>`):

| File | Written when |
| --- | --- |
| `video.webm` (or `.mp4` / `.mov` / `.mkv`) | upload |
| `meta.json` | upload; `label` updated on label save |
| `result.json` | processing finishes |
| `tail.npy` | processing finishes (60 Hz `float32 [n60, 2]` tail) |
| `thumb.jpg` | processing finishes |
| `tracked.mp4` | first request of the annotated export |
| `labels.txt` | ground-truth label saved from the Result screen |

These directories double as a corpus of real recordings for future retraining: the label is stored
under a `# ground truth label ...` header line. The whole directory is git-ignored.

### HTTP API

All routes live under `/api`; errors use `{"detail": "message"}`.

| Method & path | Purpose |
| --- | --- |
| `GET /api/health` | Backend + model status (`ok`, `models`, `device`, paths, version). |
| `POST /api/preflight` | Single frame (`frame` field) → `{detected, tail}` from the tracker. |
| `POST /api/sessions` | Multipart `video` + JSON `meta` → `202 {id, status}`, queues the job. |
| `GET /api/sessions/{id}/status` | Job status plus the six-stage ledger (`pending` / `running` / `done` / `skipped` / `error`, detail, ms). |
| `GET /api/sessions/{id}/result` | Full result JSON once done (`409` while processing or on failure). |
| `GET /api/sessions/{id}/media/video` | Uploaded clip (Range-aware, inline `video/webm` or `video/mp4`). |
| `GET /api/sessions/{id}/media/thumbnail` | `thumb.jpg`. |
| `GET /api/sessions/{id}/media/tracked.mp4` | Lazily rendered annotated export (pen-tail trail, reconstructed tip, legend strip with raw/corrected text and segment characters). |
| `GET /api/sessions?limit=20` | Newest-first session summaries for the history rail. |
| `POST /api/sessions/{id}/label` | Body `{"text": "..."}` (≤ 500 chars, empty clears) → updates `meta.json` and `labels.txt`. |

Heavy work runs in a single background worker thread, so concurrent uploads queue behind one
another; status reads are lock-protected snapshots. A finished session's status is reconstructed
from disk after a server restart. When `frontend/dist/index.html` exists it is mounted at `/`
after the API routes; unknown `/api/*` paths return a JSON 404.

### Frontend development

```sh
.venv/bin/python -m hh.cli serve --port 8000   # backend with auto-reload off
cd frontend && npm run dev                     # Vite on http://127.0.0.1:5173, proxies /api -> :8000
```

`npm run build` runs `tsc --noEmit && vite build` and writes `frontend/dist/` (git-ignored, so a
fresh clone needs the build step before `hh serve` can host the UI). `npm run preview` serves the
built bundle without the backend.

### Accuracy caveat

The models were trained on synthetic pen renderings. On real webcam footage accuracy is expected
to be lower than the synthetic benchmark until the models are retrained on real sessions; the
Result screen surfaces the same caveat and shows tracker warnings (low coverage, no segments, low
confidence) next to the output.

## Layout

```
src/hh/
  schema.py              shared charset (72 classes), coordinate conventions, normalisation
  synth/                 synthetic bootstrap: glyph strokes, pen model, dataset builder, video renderer
  models/                StrokeUNet1D, TrajReconstructor (BiLSTM), CharTransformer
  decode/                character segmentation, spell corrector, end-to-end Inferencer
  track/                 OpenCV pen-tail tracker
  train/                 training scripts for the three models
  eval/                  metrics + held-out evaluation
  web/                   FastAPI backend for the web UI
    config.py              Settings (paths, device; HH_* env overrides)
    store.py               session ids, meta/result/label IO, listing summaries
    pipeline.py            decode -> track -> 60 Hz resample -> Inferencer; warnings; tracked.mp4
    jobs.py                single-worker background job table with stage snapshots
    app.py                 create_app(): /api routes + static frontend hosting
  cli.py                 synth / train / eval / demo / infer / track / record / serve
frontend/                standalone React + Vite + TypeScript app (own package.json)
  src/screens/             CaptureScreen, ProcessScreen, ResultScreen
  src/components/          Header, CameraStage, HistoryList, VideoFigure, StrokeChart, ConfidenceStrip
  src/hooks/useRecorder.ts MediaRecorder wrapper (codec pick, timer, auto-stop, cleanup)
  src/api.ts, types.ts     typed fetch client mirroring the HTTP API
  src/styles.css           Lab Bench design tokens and layout
docs/web.md              web architecture + HTTP API contract
docs/mockups/            static design mockups (lab-bench.html is the implemented design)
tests/                   pipeline, models, tracker, CLI and web backend (test_web_pipeline / test_web_api)
```

## Coordinate conventions

- `tail`: observed 2D pen-tail position in camera-normalised pixels (`px / frame_width`),
  **absolute** camera-frame coordinates (never re-fitted per character).
- `tip_frame`: the hidden writing-plane position in the same camera frame (reconstruction target).
- `tip`: `tip_frame` normalised per character into a 20x20 box centred at `(20, 20)`
  (`hh.schema.normalize_tip`); this is what the character classifier consumes.
- `mask`: 1 = pen on paper, 0 = pen in air.

For a fixed pen grip / camera pose the map `tail -> tip_frame` is almost affine (constant
parallax offset of the pen tail from the tip, plus mild perspective). The synthetic generator
therefore pins one session pose per dataset (tilt + azimuth drawn once from the dataset seed) and
keeps only sub-millimetre jitter, so the mapping is identifiable and can be learned from data. The
reconstructor is trained on coordinates centred at `hh.schema.FRAME_CENTER` and its linear skip is
initialised in closed form with the least-squares affine fit, so the BiLSTM only learns the
non-linear residual (perspective + parallax changes across the page).

Note: `hh.features.motion_features` (input of the stroke U-Net) is translation- and
scale-normalised **per sequence**, so pen-state classification does not depend on where the pen
is in the frame or how large the writing appears. Non-finite tracker outputs (occlusions, missed
detections) are filled by `hh.decode.decode.fill_nans` before any model sees them.

See `CONTRACTS.md` for module-level API contracts.

## State of the prototype

All three models train from scratch on CPU in a few minutes, and the repository ships with
trained checkpoints in `artifacts/` produced by the synthetic datasets in `data/synth/`
(1,800 isolated characters over the 72-class charset; 320 word/number strings, ~2,270
characters total, for stroke masks and end-to-end evaluation). Everything below is measured on the held-out
synthetic split (15%, fixed seed) by `hh eval`; full output is in `artifacts/eval_report.json`.

| Metric | Value |
| --- | --- |
| Stroke U-Net val F1 (pen-on-paper) | 0.950 |
| Reconstructor val MSE (frame-width²) | 3.17e-7 (~0.7 px RMS per axis at 1280 px) |
| Isolated character accuracy, ground-truth tip | 0.896 |
| Isolated character accuracy, reconstructed tip | 0.737 |
| End-to-end word CER, raw / spell-corrected | 0.365 / 0.335 |
| End-to-end exact word accuracy, raw / corrected | 0.167 / 0.292 |
| Predicted / true character segments (mean ratio) | 1.001 |
| Video-in-the-loop CER (12 words, render → tracker → decode) | 0.461 |
| Video-in-the-loop exact word accuracy (corrected) | 0.167 |

Tracker note: on a rendered synthetic session the OpenCV tracker detects 100% of frames and
recovers the tail with mean absolute error ~1.8 px horizontally / ~0.8 px vertically at
1280×720. End-to-end word decoding is the current bottleneck: isolated character classification
is decent, but character segmentation boundaries and reconstructor noise on segment crops
degrade per-segment accuracy, and the edit-distance spell corrector only fixes words that are
already close to the dictionary.

`hh eval` also runs the full video path on a subset of held-out words (synthesize pen
video → `hh.track.pen_tail.track_frames` → inference); control its size with `--video-words`.

## What is real and what is not (synthetic bootstrap)

- **Real:** tracking, segmentation, reconstruction, classification, decoding and evaluation code
  paths, the CLI and the web UI (browser recording → local backend → result page) all run
  end-to-end.
- **Synthetic:** training data comes from DejaVu glyph contours rendered with a jittered stroke
  simulator and a pinhole rigid-pen model. It will not transfer to real handwriting without
  recording real sessions. The synthetic benchmark measures whether the architecture and code are
  wired correctly; treat synthetic accuracy as an upper bound / smoke test only.

## Reference

Long Huang and Kang G. Shin. *HW-Spy: Handwriting Inference by Tracing Pen-Tail Movements.*
ACM CCS 2025. https://doi.org/10.1145/3719027.3765109
