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

Run tests: `.venv/bin/python -m pytest tests -q`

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
the target.

## Web UI (record in the browser)

A local web frontend records the pen from the user's webcam, uploads the clip to a local FastAPI
backend, and shows the decoded text together with the pen-tail track, stroke timeline and
per-character confidences. The frontend lives in its own directory (`frontend/`, React + Vite +
TypeScript) and only talks to the backend over `/api/*`; the backend lives in `src/hh/web/` and
imports the same `hh` pipeline the CLI uses. The contract is in [`docs/web.md`](docs/web.md) and
the chosen design mockup is [`docs/mockups/lab-bench.html`](docs/mockups/lab-bench.html).

```sh
.venv/bin/pip install -e ".[web]"            # fastapi, uvicorn, python-multipart
cd frontend && npm install && npm run build  # -> frontend/dist/
cd .. && .venv/bin/python -m hh.cli serve    # http://127.0.0.1:8000
```

- **Capture** — live webcam preview with the framing guide (hand + upper half of the pen only),
  a live tracker check that marks the pen tail, and 15/30/60 s takes recorded with
  `MediaRecorder`. The guide is drawn on the preview only and never burned into the clip.
  `getUserMedia` requires `localhost` or HTTPS.
- **Processing** — the clip is decoded, tracked, re-timed from the webcam's ~30 fps to the 60 Hz
  model rate, and passed through `Inferencer`; stage progress is polled from the backend.
- **Result** — corrected text vs raw model output, per-character confidence strip, the video
  with the pen-tail trail / reconstructed tip overlay, the stroke-probability timeline, the
  annotated-MP4 export, and an optional ground-truth label field for collecting real sessions.
  Takes are saved under `data/capture/web/<session-id>/` (`video.webm`, `tail.npy`, `result.json`,
  `labels.txt`), which is also useful as a real-recording corpus for future training.

For frontend development run `npm run dev` (Vite on :5173, proxies `/api` to the backend on
:8000) alongside `hh serve`. Web sessions can be opened by deep link: `/?session=<id>`.

As with the CLI, accuracy on real webcam footage is expected to be lower than the synthetic
benchmark until the models are retrained on real sessions.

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
  web/                   FastAPI backend for the web UI (jobs, sessions, pipeline, static hosting)
  cli.py                 synth / train / eval / demo / infer / track / record / serve
frontend/                standalone React + Vite + TypeScript web app (own package.json)
docs/web.md              web architecture + HTTP API contract
docs/mockups/            static design mockups (lab-bench.html is the implemented design)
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

- **Real:** tracking, segmentation, reconstruction, classification, decoding, evaluation code paths
  and the CLI all run end-to-end.
- **Synthetic:** training data comes from DejaVu glyph contours rendered with a jittered stroke
  simulator and a pinhole rigid-pen model. It will not transfer to real handwriting without
  recording real sessions. The synthetic benchmark measures whether the architecture and code are
  wired correctly; treat synthetic accuracy as an upper bound / smoke test only.

## Reference

Long Huang and Kang G. Shin. *HW-Spy: Handwriting Inference by Tracing Pen-Tail Movements.*
ACM CCS 2025. https://doi.org/10.1145/3719027.3765109
