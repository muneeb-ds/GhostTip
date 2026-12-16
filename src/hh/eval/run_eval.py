"""Evaluate trained artifacts on the held-out synthetic validation split."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..decode.decode import Inferencer
from ..features import motion_features
from ..schema import FRAME_CENTER_T, RECON_UNIT, normalize_tip
from ..synth.dataset import load_dataset
from ..torch_data import IsolatedDataset, WordDataset, train_val_split
from . import metrics


@torch.no_grad()
def run_eval(
    data_dir: str | Path = "data/synth",
    artifacts_dir: str | Path = "artifacts",
    out_path: str | Path = "artifacts/eval_report.json",
    device: str = "cpu",
    max_words: int | None = None,
    video_words: int = 12,
) -> dict:
    data_dir = Path(data_dir)
    artifacts_dir = Path(artifacts_dir)
    infer = Inferencer.from_artifacts(artifacts_dir, device=device)

    report: dict = {}

    # ---------- 1. stroke mask F1 on held-out word sequences ----------
    wds = load_dataset(data_dir / "words.npz")
    wds_ds = WordDataset(wds)
    _, w_val = train_val_split(len(wds_ds), 0.15)
    tp = fp = fn = 0
    for i in w_val:
        ln = int(wds_ds.length[i])
        tail = wds_ds.tail[i, :ln]
        with torch.no_grad():
            prob = torch.sigmoid(infer.stroke_model(torch.from_numpy(motion_features(tail))[None].to(infer.device)))[0].cpu().numpy()
        pred = prob > 0.5
        tgt = wds_ds.mask[i, :ln] > 0.5
        tp += int((pred & tgt).sum())
        fp += int((pred & ~tgt).sum())
        fn += int((~pred & tgt).sum())
    report["stroke_val_f1"] = float(2 * tp / max(2 * tp + fp + fn, 1))
    report["stroke_val_tp_fp_fn"] = [int(tp), int(fp), int(fn)]

    # ---------- 2. reconstruction MSE on held-out isolated characters ----------
    ids = load_dataset(data_dir / "isolated.npz")
    ids_ds = IsolatedDataset(ids)
    _, i_val = train_val_split(len(ids_ds), 0.15)
    center = np.asarray(FRAME_CENTER_T, dtype=np.float32)
    with torch.no_grad():
        tails = torch.from_numpy((ids_ds.tail[i_val] - center) / RECON_UNIT).to(infer.device)
        pred_scaled = infer.recon_model(tails).cpu().numpy()
    pred_tip = pred_scaled * RECON_UNIT          # centred frame coords
    gt_frame = ids_ds.tip_frame[i_val] - center  # centred hidden tip (same frame as tail)
    gt_tip = ids_ds.tip[i_val]                   # normalized 20x20 box (classifier input convention)
    report["recon_val_mse"] = metrics.recon_mse(pred_tip, gt_frame, ids_ds.length[i_val])

    # ---------- 3. classifiers: GT tip vs reconstructed tip -> char ----------
    with torch.no_grad():
        logits_gt = infer.clf_model(torch.from_numpy(gt_tip).to(infer.device))
        acc_gt = float((logits_gt.argmax(-1).cpu().numpy() == ids_ds.label[i_val]).mean())
        norm_pred = np.stack([normalize_tip(pred_tip[j] + center) for j in range(len(pred_tip))])
        logits_rc = infer.clf_model(torch.from_numpy(norm_pred).to(infer.device))
        acc_rc = float((logits_rc.argmax(-1).cpu().numpy() == ids_ds.label[i_val]).mean())
    report["isolated_clf_acc_gt_tip"] = acc_gt
    report["isolated_clf_acc_recon_tip"] = acc_rc

    # ---------- 4. end-to-end on held-out continuous words ----------
    sel = list(w_val)
    if max_words is not None:
        sel = sel[:max_words]
    cer_raw, cer_corr, exact_raw, exact_corr, seg_ratio = [], [], [], [], []
    examples = []
    for i in sel:
        ln = int(wds_ds.length[i])
        tail = wds_ds.tail[i, :ln]
        truth = str(wds_ds.text[i])
        p = infer.predict(tail, spell=True)
        raw, corr = p.raw_text, p.text
        cer_raw.append(metrics.char_error_rate(raw, truth))
        cer_corr.append(metrics.char_error_rate(corr, truth))
        exact_raw.append(1.0 if raw == truth else 0.0)
        exact_corr.append(1.0 if corr == truth else 0.0)
        seg_ratio.append(len(p.segments) / max(len(truth), 1))
        if len(examples) < 25:
            examples.append({"truth": truth, "raw": raw, "corrected": corr, "segments": len(p.segments), "n_chars": len(truth)})

    report["e2e_n_words"] = len(sel)
    report["e2e_cer_raw"] = float(np.mean(cer_raw)) if cer_raw else 0.0
    report["e2e_cer_corrected"] = float(np.mean(cer_corr)) if cer_corr else 0.0
    report["e2e_exact_word_acc_raw"] = float(np.mean(exact_raw)) if exact_raw else 0.0
    report["e2e_exact_word_acc_corrected"] = float(np.mean(exact_corr)) if exact_corr else 0.0
    report["e2e_mean_segment_char_ratio"] = float(np.mean(seg_ratio)) if seg_ratio else 0.0

    # ---------- 5. video-in-the-loop: render pen video -> OpenCV tracker -> decode ----------
    if video_words > 0 and sel:
        import tempfile

        import cv2

        from ..synth.video import render_pen_frames
        from ..track.pen_tail import track_frames

        v_cer, v_exact, v_ex = [], [], []
        for i in sel[:video_words]:
            ln = int(wds_ds.length[i])
            tail_true = wds_ds.tail[i, :ln]
            truth = str(wds_ds.text[i])
            with tempfile.TemporaryDirectory(prefix="hh_eval_vid_") as tmp:
                paths = render_pen_frames(tail_true, tmp, width=1280, height=720)
                frames = [cv2.imread(p) for p in paths]
            tracked = track_frames(frames)
            p = infer.predict(tracked, spell=True)
            v_cer.append(metrics.char_error_rate(p.raw_text, truth))
            v_exact.append(1.0 if p.text == truth else 0.0)
            if len(v_ex) < 6:
                v_ex.append({"truth": truth, "raw": p.raw_text, "corrected": p.text, "segments": len(p.segments)})
        report["video_n_words"] = len(v_cer)
        report["video_cer_raw"] = float(np.mean(v_cer))
        report["video_exact_word_acc_corrected"] = float(np.mean(v_exact))
        report["video_examples"] = v_ex
    report["examples"] = examples

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data/synth")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--out", default="artifacts/eval_report.json")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-words", type=int, default=None)
    ap.add_argument("--video-words", type=int, default=12)
    a = ap.parse_args(argv)
    rep = run_eval(a.data_dir, a.artifacts, a.out, a.device, a.max_words)
    print(json.dumps({k: v for k, v in rep.items() if k != "examples"}, indent=2))
    for ex in rep.get("video_examples", []):
        print(f"  [video] truth={ex['truth']!r} raw={ex['raw']!r} corrected={ex['corrected']!r}")
    for ex in rep.get("examples", [])[:10]:
        print(f"  truth={ex['truth']!r} raw={ex['raw']!r} corrected={ex['corrected']!r} segs={ex['segments']}/{ex['n_chars']}")


if __name__ == "__main__":
    main()
