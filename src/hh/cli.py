"""Command line interface for the hidden-handwriting research prototype.

Examples
--------
    python -m hh.cli synth --isolated 20 --words 300
    python -m hh.cli train
    python -m hh.cli eval
    python -m hh.cli demo --text "Hello"
    python -m hh.cli infer --tail data/capture/tail.npy
    python -m hh.cli track --video data/capture/session/frames --video-out data/capture/tail.npy
    python -m hh.cli record --out data/capture/session --seconds 20
    python -m hh.cli serve --port 8000
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- synth
def cmd_synth(a) -> None:
    from .synth.dataset import SynthConfig, build_isolated_dataset, build_words_dataset, save_dataset

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = SynthConfig(n_isolated_per_char=a.isolated, n_words=a.words, seed=a.seed)
    t0 = time.time()
    iso = build_isolated_dataset(cfg)
    save_dataset(iso, out / "isolated.npz")
    _log(f"[synth] isolated: {len(iso['label'])} samples -> {out / 'isolated.npz'} ({time.time() - t0:.1f}s)")
    t0 = time.time()
    words = build_words_dataset(cfg)
    save_dataset(words, out / "words.npz")
    _log(f"[synth] words: {len(words['text'])} samples, Tmax={words['tail'].shape[1]} -> {out / 'words.npz'} ({time.time() - t0:.1f}s)")


# --------------------------------------------------------------------------- train
def cmd_train(a) -> None:
    from .train import train_clf, train_recon, train_stroke

    data = Path(a.data_dir)
    art = Path(a.artifacts)
    art.mkdir(parents=True, exist_ok=True)
    if not a.only or a.only == "stroke":
        _log("[train] stroke U-Net ...")
        train_stroke.train(str(data / "words.npz"), str(art / "stroke_unet.pt"), epochs=a.epochs_stroke, seed=a.seed)
    if not a.only or a.only == "recon":
        _log("[train] trajectory reconstructor ...")
        train_recon.train(str(data / "isolated.npz"), str(art / "recon_lstm.pt"), epochs=a.epochs_recon, seed=a.seed)
    if not a.only or a.only == "clf":
        _log("[train] character classifier ...")
        train_clf.train(str(data / "isolated.npz"), str(art / "char_transformer.pt"), epochs=a.epochs_clf, seed=a.seed)


# --------------------------------------------------------------------------- eval
def cmd_eval(a) -> None:
    from .eval.run_eval import run_eval

    rep = run_eval(a.data_dir, a.artifacts, Path(a.artifacts) / "eval_report.json", a.device, a.max_words, a.video_words)
    print(json.dumps({k: v for k, v in rep.items() if k not in ("examples", "video_examples")}, indent=2))
    for ex in rep.get("video_examples", []):
        print(f"  [video] truth={ex['truth']!r} raw={ex['raw']!r} corrected={ex['corrected']!r}")
    for ex in rep.get("examples", [])[:10]:
        print(f"  truth={ex['truth']!r} raw={ex['raw']!r} corrected={ex['corrected']!r} segs={ex['segments']}/{ex['n_chars']}")


# --------------------------------------------------------------------------- demo / infer
def _synthesize_text(text: str, seed: int = 0):
    """Render one text string to a synthetic pen-tail track (shared with the synth dataset)."""
    from .synth.dataset import SynthConfig, _session_pen
    from .synth.strokes import render_text

    rng = np.random.default_rng(seed)
    cfg = SynthConfig(seed=seed)
    pen = _session_pen(cfg)
    tip_mm, mask, char_at = render_text(text, rng, sample_rate=cfg.sample_rate)
    tail = pen.project_tail(tip_mm / 1000.0, rng)
    tail = tail + rng.normal(0.0, cfg.tail_noise, size=tail.shape).astype(np.float32)
    return tip_mm, mask, char_at, tail


def _print_pred(pred, truth: str | None = None) -> None:
    if truth is not None:
        print(f"truth      : {truth!r}")
    print(f"raw        : {pred.raw_text!r}")
    print(f"corrected  : {pred.text!r}")
    print(f"segments   : {len(pred.segments)}  mean_conf : {np.mean(pred.probs) if pred.probs else 0.0:.3f}")
    chars = " ".join(pred.raw_text)
    confs = " ".join(f"{p:.2f}" for p in pred.probs)
    if chars:
        print(f"per-char   : {chars}")
        print(f"confidence : {confs}")


def cmd_demo(a) -> None:
    from .decode.decode import Inferencer

    tip_mm, mask, char_at, tail = _synthesize_text(a.text, a.seed)
    infer = Inferencer.from_artifacts(a.artifacts, device=a.device)
    pred = infer.predict(tail, spell=not a.no_spell)
    _print_pred(pred, truth=a.text)
    if a.save_tail:
        Path(a.save_tail).parent.mkdir(parents=True, exist_ok=True)
        np.save(a.save_tail, tail.astype(np.float32))
        print(f"saved tail -> {a.save_tail}")


def cmd_infer(a) -> None:
    from .decode.decode import Inferencer

    tail = np.asarray(np.load(a.tail), dtype=np.float32)
    infer = Inferencer.from_artifacts(a.artifacts, device=a.device)
    pred = infer.predict(tail, spell=not a.no_spell)
    _print_pred(pred)


# --------------------------------------------------------------------------- tracking
def _load_frames(frames_dir: str) -> list[np.ndarray]:
    import cv2

    paths = sorted(Path(frames_dir).glob("frame_*.png")) + sorted(Path(frames_dir).glob("frame_*.jpg"))
    out = []
    for p in paths:
        img = cv2.imread(str(p))
        if img is not None:
            out.append(img)
    if not out:
        raise SystemExit(f"no frame_*.png/jpg found in {frames_dir}")
    return out


def cmd_track(a) -> None:
    from .track.pen_tail import track_frames, track_pen_tail

    v = a.video
    if isinstance(v, str) and Path(v).is_dir():
        tail = track_frames(_load_frames(v))
    else:
        if isinstance(v, str) and v.isdigit():
            v = int(v)
        tail = track_pen_tail(v, max_frames=a.max_frames)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        np.save(a.out, tail.astype(np.float32))
        print(f"track: {tail.shape[0]} frames, valid={int(np.isfinite(tail).all(axis=1).sum())} -> {a.out}")
    if a.infer:
        from .decode.decode import Inferencer

        infer = Inferencer.from_artifacts(a.artifacts, device=a.device)
        pred = infer.predict(tail, spell=not a.no_spell)
        _print_pred(pred)


# --------------------------------------------------------------------------- capture
def cmd_record(a) -> None:
    """Capture webcam frames with a framing guide overlay (authorized self-recording)."""
    import cv2

    out_dir = Path(a.out)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(a.camera)
    if not cap.isOpened():
        raise SystemExit(f"cannot open camera {a.camera}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not np.isfinite(fps) or fps <= 1:
        fps = 30.0
    guide = [
        "FRAME: hand + upper half of pen only. Keep paper, pen tip and writing surface OUT of view.",
        f"REC {a.seconds:.0f}s  (q to stop)",
    ]
    t0 = time.time()
    n = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            cv2.imwrite(str(frames_dir / f"frame_{n:05d}.jpg"), frame)  # raw frame, no overlay
            if not a.no_display:
                view = frame.copy()
                cv2.rectangle(view, (int(w * 0.05), int(h * 0.05)), (int(w * 0.95), int(h * 0.62)), (60, 200, 60), 2)
                for k, line in enumerate(guide):
                    cv2.putText(view, line, (10, 24 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(view, line, (10, 24 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.imshow("hh record", view)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break
            n += 1
            if time.time() - t0 >= a.seconds:
                break
    finally:
        cap.release()
        if not a.no_display:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass

    meta = {
        "frames": n,
        "width": int(w),
        "height": int(h),
        "measured_fps": n / max(time.time() - t0, 1e-6),
        "camera_fps_hint": fps,
        "seconds_requested": a.seconds,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    _log(f"[record] {n} frames -> {frames_dir}  ({meta['measured_fps']:.1f} fps)")

    if not a.no_track:
        from .track.pen_tail import track_frames

        imgs = [cv2.imread(str(p)) for p in sorted(frames_dir.glob("frame_*.jpg"))]
        imgs = [im for im in imgs if im is not None]
        tail = track_frames(imgs)
        np.save(out_dir / "tail.npy", tail.astype(np.float32))
        _log(f"[record] pen-tail track -> {out_dir / 'tail.npy'}  valid={int(np.isfinite(tail).all(axis=1).sum())}/{len(tail)}")

    (out_dir / "labels.txt").write_text(
        "# one line per recording segment: <start_frame> <end_frame> <what was written>\n"
        "# example: 0 240 Hello\n"
    )


# --------------------------------------------------------------------------- serve
def cmd_serve(a) -> None:
    """Launch the local GhostTip web UI (FastAPI + uvicorn)."""
    try:
        import uvicorn
    except ImportError:
        _log('Web UI dependencies missing. Run: pip install -e ".[web]"')
        raise SystemExit(1)
    from .web import Settings, create_app

    settings = Settings(
        artifacts_dir=a.artifacts,
        sessions_dir=a.sessions_dir,
        frontend_dist=a.frontend_dist,
        device=a.device,
    )
    app = create_app(settings)
    _log(f"[serve] GhostTip web UI on http://{a.host}:{a.port}")
    uvicorn.run(app, host=a.host, port=a.port)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="hh", description="hidden-handwriting research prototype")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("synth", help="build synthetic datasets")
    p.add_argument("--out-dir", default="data/synth")
    p.add_argument("--isolated", type=int, default=20, help="samples per character class")
    p.add_argument("--words", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_synth)

    p = sub.add_parser("train", help="train all three models")
    p.add_argument("--data-dir", default="data/synth")
    p.add_argument("--artifacts", default="artifacts")
    p.add_argument("--epochs-stroke", type=int, default=24)
    p.add_argument("--epochs-recon", type=int, default=20)
    p.add_argument("--epochs-clf", type=int, default=26)
    p.add_argument("--only", choices=["stroke", "recon", "clf"], default=None)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("eval", help="evaluate artifacts on the held-out synthetic split")
    p.add_argument("--data-dir", default="data/synth")
    p.add_argument("--artifacts", default="artifacts")
    p.add_argument("--device", default="cpu")
    p.add_argument("--max-words", type=int, default=None)
    p.add_argument("--video-words", type=int, default=12)
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("demo", help="run the pipeline on a synthetic text string")
    p.add_argument("--text", default="Hello")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--artifacts", default="artifacts")
    p.add_argument("--device", default="cpu")
    p.add_argument("--no-spell", action="store_true")
    p.add_argument("--save-tail", default=None)
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("infer", help="decode a saved pen-tail track [T,2] (.npy)")
    p.add_argument("--tail", required=True)
    p.add_argument("--artifacts", default="artifacts")
    p.add_argument("--device", default="cpu")
    p.add_argument("--no-spell", action="store_true")
    p.set_defaults(func=cmd_infer)

    p = sub.add_parser("track", help="track the pen tail in a video / camera / frame dir")
    p.add_argument("--video", required=True, help="video path, camera index, or frame directory")
    p.add_argument("--out", default=None, help="output .npy path")
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--infer", action="store_true", help="decode the tracked tail immediately")
    p.add_argument("--artifacts", default="artifacts")
    p.add_argument("--device", default="cpu")
    p.add_argument("--no-spell", action="store_true")
    p.set_defaults(func=cmd_track)

    p = sub.add_parser("record", help="capture webcam frames with a framing guide")
    p.add_argument("--out", default="data/capture/session")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--no-display", action="store_true")
    p.add_argument("--no-track", action="store_true")
    p.set_defaults(func=cmd_record)

    p = sub.add_parser("serve", help="run the local GhostTip web UI")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--artifacts", default="artifacts")
    p.add_argument("--sessions-dir", default="data/capture/web")
    p.add_argument("--frontend-dist", default="frontend/dist")
    p.add_argument("--device", default="cpu")
    p.set_defaults(func=cmd_serve)
    return ap


def main(argv: list[str] | None = None) -> None:
    ap = build_parser()
    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
