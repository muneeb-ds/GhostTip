"""Generate docs/architecture.png / .svg — the training, evaluation and inference diagram."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["font.family"] = "DejaVu Sans"

W, H = 222.0, 127.0
FIG_W = 17.0
FIG_H = FIG_W * H / W

# palette
GREEN = ("#eaf7ec", "#4f9a59", "#1f4d28")     # StrokeUNet1D
BLUE = ("#eaf1fd", "#4f7fcf", "#1f3f7a")      # TrajReconstructor
PURPLE = ("#f0ebfc", "#7a63c4", "#3c2d6e")    # CharTransformer
AMBER = ("#fff7e6", "#c79a3c", "#5c4412")     # synthetic data
NEUTRAL = ("#ffffff", "#5b6b7f", "#1c2b3a")   # processing
WARM = ("#fff3e8", "#c08a6a", "#5a2f16")      # final output / capture
MODEL_FILL = ("#f3f6fa", "#8aa4c2", "#23384d")  # artifacts


def title_ylines(n_lines: int, title_size: float, line_size: float, axis_scale: float):
    """Return y-offsets from box top for title and each subline (negative)."""
    return None


def box(
    x, y, w, h, title, lines=(), *, colors=NEUTRAL, title_size=9.2, line_size=7.3,
    dashed=False, lw=1.2, align="center", title_weight="bold",
):
    fc, ec, tc = colors
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0,rounding_size=1.0",
        linewidth=lw, edgecolor=ec, facecolor=fc,
        linestyle=(0, (4, 2)) if dashed else "-", zorder=2,
    )
    ax.add_patch(patch)

    # approximate text heights in data units (1 data unit = FIG_W/W inches = 72*FIG_W/W points)
    pt_to_du = 72.0 * FIG_W / W  # points per data unit
    all_lines: list[tuple[str, float, str]] = [(title, title_size, title_weight)]
    for ln in lines:
        all_lines.append((ln, line_size, "normal"))
    heights = [ts / pt_to_du for _, ts, _ in all_lines]
    gap = 0.72 / pt_to_du
    total = sum(heights) + gap * (len(heights) - 1)
    cy = y + h / 2.0
    top_text = cy + total / 2.0
    if align == "center":
        tx, ha = x + w / 2.0, "center"
    else:
        tx, ha = x + 1.4, "left"
    cur = top_text
    for (text, ts, weight), hgt in zip(all_lines, heights):
        color = tc if weight == "bold" else "#3d4a57"
        ax.text(tx, cur - hgt / 2.0, text, fontsize=ts, color=color, ha=ha, va="center",
                fontweight=weight, zorder=4)
        cur -= hgt + gap


def arrow(x1, y1, x2, y2, *, color="#55606e", ls="-", lw=1.15, label=None,
          label_xy=None, label_size=6.4, rad=0.0, conn=None, style="-|>",
          mutation=9, shrinkA=0, shrinkB=0):
    cs = conn if conn is not None else f"arc3,rad={rad}"
    a = FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle=style, mutation_scale=mutation,
        linewidth=lw, color=color, linestyle=ls, connectionstyle=cs,
        shrinkA=shrinkA, shrinkB=shrinkB, zorder=1,
    )
    ax.add_patch(a)
    if label:
        lx, ly = label_xy if label_xy is not None else ((x1 + x2) / 2.0, (y1 + y2) / 2.0 + 1.1)
        ax.text(lx, ly, label, fontsize=label_size, color="#33404d", ha="center", va="center",
                zorder=5, linespacing=1.1,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.88))


def panel(x, y, w, h, header, bg, ec, hc):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0,rounding_size=1.5",
        linewidth=1.3, edgecolor=ec, facecolor=bg, zorder=0,
    )
    ax.add_patch(patch)
    ax.text(x + 2.2, y + h - 2.15, header, fontsize=9.4, color=hc, fontweight="bold",
            ha="left", va="center", zorder=1)


fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")

# ---------------------------------------------------------------- main title
ax.text(W / 2, H - 2.6,
        "GhostTip / hidden-handwriting — training, evaluation and inference architecture",
        fontsize=13.5, fontweight="bold", color="#172533", ha="center", va="center")

# ================================================================ ① TRAINING
panel(3, 68.5, 216, 53.0,
      "①  TRAINING  —  hh synth builds synthetic data · hh train fits three independent models on CPU  (artifacts/*.pt)",
      "#f2f8f3", "#6f9e77", "#265a34")

# --- synthetic data
box(6, 91, 21, 12, "DejaVu glyphs",
    ["hh.synth.strokes", "· render_text", "→ tip_mm · mask · char_at"], colors=AMBER, title_size=8.8, line_size=6.5)
box(32, 91, 21, 12, "Rigid pen + camera",
    ["hh.synth.pen.PenModel", "one pinned session pose", "→ tail · tip_frame"], colors=AMBER, title_size=8.8, line_size=6.5)
box(59, 100, 24, 11, "isolated.npz",
    ["1,800 chars × 96 frames", "tail · tip (20×20 box) · tip_frame", "mask · label · length"], colors=AMBER,
    title_size=8.8, line_size=6.4)
box(59, 82.5, 24, 11, "words.npz",
    ["320 words/numbers · Tmax 971", "tail · tip_frame · mask", "char_at · text · length"], colors=AMBER,
    title_size=8.8, line_size=6.4)
arrow(27, 97, 32, 97, color="#b0802a", label="tip_mm", label_xy=(29.5, 99.0), label_size=5.8)
arrow(53, 99.5, 59, 104.5, color="#b0802a", label="single char", label_xy=(55.5, 103.3), label_size=5.8)
arrow(53, 94.5, 59, 89.0, color="#b0802a", label="strings", label_xy=(55.5, 90.6), label_size=5.8)

# --- row 1: reconstructor (trained on isolated chars, top)
box(91, 101.5, 37, 12.5, "TrajReconstructor",
    ["BiLSTM 64·64·128 + affine FIR skip (k=3)",
     "input (tail − C) / 0.01 → MSE vs tip_frame",
     "skip init = least-squares affine · 20 epochs"], colors=BLUE, title_size=8.9, line_size=6.4)
arrow(83, 105.5, 91, 105.5, color="#4f7fcf", label="tail, tip_frame", label_xy=(87.0, 108.2), label_size=5.6)
box(174, 103.5, 36, 8.5, "recon_lstm.pt", ["artifacts/recon_lstm.pt"], colors=MODEL_FILL,
    title_size=8.5, line_size=6.2)
arrow(128, 107.5, 174, 107.7, color="#4f7fcf", lw=1.4)

# --- row 2: classifier (below reconstructor)
box(91, 89.5, 31, 9.5, "Classifier training mix",
    ["50% GT tip (20×20) + 50% recon tip",
     "recon_lstm weights + low-freq shape noise",
     "CE · 72 classes · 26 epochs"], colors=PURPLE, title_size=8.7, line_size=6.2)
arrow(80, 100.5, 93, 99.2, color="#7a63c4", label="GT tip", label_xy=(85.0, 101.8), label_size=5.6, rad=-0.1)
arrow(109.5, 101.5, 109.5, 99.0, color="#4f7fcf", ls="--", lw=1.1,
      label="50% recon tips", label_xy=(116.0, 100.35), label_size=5.1, rad=0.0)
# route the recon-tips label as a dashed elbow from recon box down to mix top
box(126, 89.5, 25, 9.5, "CharTransformer",
    ["d_model 64 · 3 layers · 4 heads",
     "72 classes",
     "select ½(clean + recon) acc"], colors=PURPLE, title_size=8.7, line_size=6.2)
arrow(122, 94.2, 126, 94.3, color="#7a63c4")
box(174, 90.2, 36, 8.5, "char_transformer.pt", ["artifacts/char_transformer.pt"], colors=MODEL_FILL,
    title_size=8.3, line_size=6.0)
arrow(151, 94.4, 174, 94.5, color="#7a63c4", lw=1.4)

# --- row 3: stroke U-Net (trained on words)
box(91, 79.0, 23, 9.5, "motion_features",
    ["x, y, dx, dy, speed, accel", "per-sequence normalised"], colors=GREEN,
    title_size=8.6, line_size=6.2)
arrow(83, 87.0, 91, 84.3, color="#4f9a59", label="tail", label_xy=(86.5, 88.2), label_size=5.6)
box(118, 79.0, 25, 9.5, "StrokeUNet1D",
    ["1D U-Net · masked GroupNorm", "BCE vs stroke mask · 24 epochs"], colors=GREEN,
    title_size=8.6, line_size=6.2)
arrow(114, 83.8, 118, 84.0, color="#4f9a59")
box(174, 80.2, 36, 8.5, "stroke_unet.pt", ["artifacts/stroke_unet.pt"], colors=MODEL_FILL,
    title_size=8.5, line_size=6.2)
arrow(143, 84.0, 174, 84.3, color="#4f9a59", lw=1.4)

# ================================================================ ② EVALUATION
panel(3, 38.0, 216, 28.5,
      "②  TESTING / EVALUATION  —  hh eval on the held-out 15% split (train_val_split, seed 0) → artifacts/eval_report.json",
      "#fdf3f5", "#b47a87", "#6e2f3e")

box(6, 45.0, 27, 12.0, "15% held-out split",
    ["train_val_split", "seed 0 · fixed for train & eval"], colors=("#ffffff", "#b06070", "#6e2f3e"),
    title_size=8.9, line_size=6.6)

evals = [
    ("① Stroke mask F1", ["words val → motion_features", "→ stroke_model vs mask"]),
    ("② Reconstruct MSE", ["isolated val → recon_model", "vs tip_frame (frame-width²)"]),
    ("③ Isolated char acc", ["clf on GT 20×20 tip", "vs reconstructed tip"]),
    ("④ End-to-end words", ["same Inferencer path as ③", "CER · exact · seg ratio"]),
    ("⑤ Video-in-the-loop", ["render_pen_frames", "→ track_frames → Inferencer"]),
]
exs = [39, 66, 93, 120, 147]
ew, eh, ey = 24.0, 13.0, 45.5
for (t, ls), bx in zip(evals, exs):
    box(bx, ey, ew, eh, t, ls, colors=("#ffffff", "#b06070", "#4d1f2b"),
        title_size=8.4, line_size=6.3)
    cx = bx + ew / 2.0
    # fan from split top -> bus -> down into each eval box
    arrow(cx, 62.3, cx, ey + eh, color="#c06070", lw=1.0, mutation=7)

# split -> vertical stem -> feeder line
arrow(19.5, 57.0, 19.5, 62.3, color="#c06070", lw=1.0, style="-", mutation=1)
ax.plot([19.5, 19.5], [57.0, 62.3], color="#c06070", lw=1.0, zorder=1)
ax.plot([19.5, 147 + ew / 2], [62.3, 62.3], color="#c06070", lw=1.0, zorder=1)

# report box + collector bus under eval boxes
box(184, 45.5, 26, 13.0, "eval_report.json",
    ["hh eval output", "examples + all 5 metrics"], colors=("#ffffff", "#b06070", "#6e2f3e"),
    title_size=8.5, line_size=6.3)
ax.plot([52, 197], [43.6, 43.6], color="#b06070", lw=0.95, zorder=1)
for bx in exs:
    cx = bx + ew / 2.0
    ax.plot([cx, cx], [ey, 43.6], color="#b06070", lw=0.95, zorder=1)
arrow(197, 43.6, 197, 45.5, color="#b06070", lw=1.0, mutation=7)

# ================================================================ ③ INFERENCE
panel(3, 3.0, 216, 33.0,
      "③  INFERENCE / DECODING  —  hh demo · hh infer · hh track --infer   (Inferencer.from_artifacts loads the three checkpoints)",
      "#fdf6f0", "#c08a6a", "#6e3c1e")

# sources
box(6, 22.0, 25, 9.0, "hh record · hh track",
    ["webcam / video / frame dir", "OpenCV tracker"], colors=WARM, title_size=8.5, line_size=6.3)
box(6, 9.5, 25, 8.5, "hh demo",
    ["_synthesize_text(text)"], colors=AMBER, title_size=8.5, line_size=6.3)

box(38, 13.0, 23, 11.0, "pen-tail track [T,2]",
    ["camera coords", "px / frame_width"], colors=NEUTRAL, title_size=7.9, line_size=6.4)

arrow(31, 26.0, 49.0, 24.2, color="#b0802a",
      conn="angle,angleA=0,angleB=-90,rad=0", label="tracked tail", label_xy=(40.5, 27.6), label_size=5.7)
arrow(31, 13.2, 49.0, 13.3, color="#b0802a",
      conn="angle,angleA=0,angleB=90,rad=0", label="synthetic tail", label_xy=(40.5, 10.4), label_size=5.7)

chain = [
    (63, 13, 14, 11, "fill_nans", ["interpolate", "NaN dropouts"], NEUTRAL, 8.5),
    (81, 13, 17, 11, "motion_features", ["6-D motion", "per-seq norm"], NEUTRAL, 8.1),
    (102, 13, 16, 11, "stroke_model", ["sigmoid →", "stroke_prob [T]"], GREEN, 8.4),
    (122, 12.5, 20, 12, "segment_characters", ["pen-up gaps +", "speed / accel", "min_char_frames 6"], NEUTRAL, 8.0),
    (146, 11.5, 30, 14, "per segment (loop)", ["resample → 96 steps",
                                               "centre/scale → recon_model",
                                               "×0.01 + C → normalize_tip",
                                               "→ clf_model → argmax / softmax"], BLUE, 8.5),
    (181, 12, 35, 13, "SpellCorrector → Prediction",
     ["raw_text  (before spell)", "corrected text  (after spell)", "labels · confidences · segments · tip"],
     PURPLE, 8.5),
]
for (bx, by, bw, bh, t, ls, cols, ts) in chain:
    box(bx, by, bw, bh, t, ls, colors=cols, title_size=ts, line_size=6.35)

prev_right = 61.0
for idx, (bx, by, bw, bh, t, ls, cols, ts) in enumerate(chain):
    ymid = by + bh / 2.0
    arrow(prev_right, 18.5, bx, 18.5, color="#a05a30", lw=1.15)
    prev_right = bx + bw

# labels on a couple of key arrows
ax.text(100.0, 25.6, "6-D", fontsize=5.4, color="#5a3a24", ha="center", va="center", zorder=5)
ax.text(120.0, 25.6, "stroke_prob", fontsize=5.4, color="#5a3a24", ha="center", va="center", zorder=5)
ax.text(144.0, 25.6, "segments", fontsize=5.4, color="#5a3a24", ha="center", va="center", zorder=5)
ax.text(178.5, 25.6, "labels", fontsize=5.4, color="#5a3a24", ha="center", va="center", zorder=5)

# explanatory note inside inference panel
ax.text(63, 8.2,
        "weights loaded from ①:  stroke_unet.pt → stroke_model  ·  recon_lstm.pt → recon_model  ·  char_transformer.pt → clf_model",
        fontsize=6.2, color="#6a5446", ha="left", va="center")

# footer legend
ax.text(W / 2, 1.15,
        "boxes show the hh module / function (bold) and the data or tensor it produces ·  solid arrows = data flow ·  dashed arrows = supervision signal   "
        "|  green = StrokeUNet1D · blue = TrajReconstructor + recon loop · purple = CharTransformer · amber = synthetic data",
        fontsize=6.0, color="#5b6873", ha="center", va="center")

out_dir = Path(__file__).resolve().parent
fig.savefig(out_dir / "architecture.png", dpi=160, facecolor="white")
fig.savefig(out_dir / "architecture.svg", facecolor="white")
print("wrote", out_dir / "architecture.png", "and", out_dir / "architecture.svg")
