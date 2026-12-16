# Module contracts

All modules import shared constants from `hh.schema`. Coordinate conventions:

- `tail`: observed 2D pen-tail position in camera-normalised pixels (`px / frame_width`).
- `tip`: hidden writing-plane position normalised per character into a 20x20 box centred at (20, 20) (`hh.schema.normalize_tip`).
- `mask`: per-frame stroke mask, 1 = pen on paper, 0 = pen in air.

## hh.synth.strokes

```python
def glyph_strokes(char: str) -> list[np.ndarray]:
    """Pen strokes for one character: list of [K_i, 2] float arrays (y up, baseline y=0, cap height ~1).
    Cached; deterministic. Uses matplotlib TextPath (DejaVu Sans) polygons; contours become strokes."""

def render_text(text: str, rng: np.random.Generator, *, sample_rate: int = 60) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate writing `text` on paper at `sample_rate` Hz.
    Returns (tip_xy [T,2] in mm, mask [T] uint8, char_at [T] int16).
    - natural variation: scale, slant/shear, baseline drift, per-stroke speed profile, tremor.
    - pen-up moves between strokes (mask=0, tip interpolated); inter-character gap clearly longer
      than inter-stroke gaps and character speeds taper at char end so segmentation is learnable.
    - char_at[t] = index into CHARSET of the character being written at t; -1 for in-air gaps."""
```

## hh.synth.pen

```python
@dataclass
class PenModel:
    pen_length: float = 0.14
    tilt_deg: tuple[float, float] = (15.0, 35.0)
    azimuth_jitter_deg: float = 8.0
    tail_jitter_m: float = 0.0008
    camera_focal_px: float = 1100.0
    camera_height_m: float = 0.60
    camera_pitch_deg: float = 25.0
    def project_tail(self, tip_m: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """tip_m [T,2] in metres on table plane -> tail [T,2] camera-normalised.
        Pinhole projection of the rigid pen (tail = tip + L*u, tilt/azimuth varying slowly with
        tremor), then an aspect-preserving affine fit so the sequence sits in the upper
        part of the 1280x720 reference frame (x ~ [0.06,0.94], y ~ [0.03,0.52])."""
```

## hh.synth.dataset

```python
@dataclass
class SynthConfig:
    n_isolated_per_char: int = 20
    n_words: int = 300
    seed: int = 0
    sample_rate: int = 60
    isolated_steps: int = 96
    word_len_range: tuple[int, int] = (2, 8)
    tail_noise: float = 0.0015
    pen: PenModel | None = None

def build_isolated_dataset(cfg: SynthConfig | None = None) -> dict[str, np.ndarray]:
    # tail [N,96,2] f32, tip [N,96,2] f32 (normalized box), mask [N,96] uint8, label [N] int64, length [N] int32

def build_words_dataset(cfg: SynthConfig | None = None) -> dict[str, np.ndarray]:
    # tail [N,Tmax,2] f32, mask [N,Tmax] uint8, char_at [N,Tmax] int16, text [N] str, length [N] int32
    # words: common English words, pangrams, and sensitive-format strings (14-char passwords,
    # 10-digit phone numbers, 9-digit SSNs, dates) -- see hh.synth.words

def save_dataset(ds: dict[str, np.ndarray], path: str) -> None
def load_dataset(path: str) -> dict[str, np.ndarray]
```

## hh.synth.video

```python
def render_pen_frames(tail: np.ndarray, out_dir: str, *, width: int = 1280, height: int = 720,
                      fps: int = 30, seed: int = 0) -> list[str]:
    """Render synthetic BGR PNG frames of a dark pen stub (tail point + body extending toward the
    hand, lower part leaving the frame) at pixel position (tail * width), on a light noisy desk
    background. Frames named frame_00000.png ...; returns paths. y = tail[:,1] * width."""

def render_pen_video(tail: np.ndarray, out_path: str, **kw) -> str:
    """Same, written to an .mp4 with cv2.VideoWriter if the codec works; returns path."""
```

## hh.models

```python
# hh/models/unet1d.py
class StrokeUNet1D(nn.Module):
    def __init__(self, in_ch: int = 2, base: int = 32, depth: int = 3): ...
    def forward(self, x):  # [B,T,in_ch] -> logits [B,T]; pads/crops T to a multiple of 2**depth

# hh/models/recon.py
class TrajReconstructor(nn.Module):
    def __init__(self, in_ch: int = 2, hidden: tuple[int, ...] = (64, 64, 128), dropout: float = 0.2): ...
    def forward(self, x):  # [B,T,in_ch] -> [B,T,2] predicted normalized tip coordinates

# hh/models/char_transformer.py
class CharTransformer(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES, in_ch: int = 2, d_model: int = 64,
                 n_heads: int = 4, n_layers: int = 3, ff_mult: int = 4, dropout: float = 0.1): ...
    def forward(self, x):  # [B,T,in_ch] -> logits [B,num_classes] (positional encoding + encoder + multi-scale conv head + pool)
```

## hh.decode

```python
# hh/decode/segment.py
def segment_characters(tail: np.ndarray, stroke_prob: np.ndarray | None = None, *,
                       step_rate: float = 60.0, min_char_frames: int = 8) -> list[tuple[int, int]]:
    """Split a continuous pen-tail sequence into per-character ranges [start, end).
    Uses pen-up intervals (stroke_prob > 0.5 or all frames when None) plus speed/acceleration
    features to tell inter-stroke from inter-character pauses. Ranges sorted, non-overlapping,
    covering each character once."""

# hh/decode/lm.py
class SpellCorrector:
    def __init__(self, wordlist_path: str | None = None, max_word_len: int = 24): ...
    def correct(self, word: str) -> str: ...       # case-preserving nearest word; input if no close match
    def candidates(self, word: str, topk: int = 5) -> list[str]: ...
```

## hh.track

```python
# hh/track/pen_tail.py
def track_frames(frames: list[np.ndarray]) -> np.ndarray:
    """frames: BGR or gray np.uint8 arrays -> [T,2] f32 pen-tail (topmost extreme of pen blob along its
    principal axis) in camera-normalised coords (px / width). NaN rows where no detection."""

def track_pen_tail(video: str | int, max_frames: int | None = None) -> np.ndarray:
    """Read video path / camera index with cv2.VideoCapture and return track_frames output."""
```

## Environment

Use the project venv: `hidden-handwriting/.venv/bin/python`. Run tests with
`cd hidden-handwriting && .venv/bin/python -m pytest tests -q`.
