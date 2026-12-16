"""Controlled binary border cue injection and visibility verification.

The cue is applied strictly after aspect-preserving resize and pad to 224x224,
modifying only an outer border ring of fixed width while leaving all central
diagnostic pixels byte-for-byte identical.
"""

from __future__ import annotations

import random
from collections import OrderedDict
from pathlib import Path
from typing import Iterable, Sequence

from PIL import Image, ImageDraw, ImageOps

IMAGE_SIZE = 224
DEFAULT_BORDER_PX = 8
CUE_COLORS: dict[int, tuple[int, int, int]] = {
    0: (20, 20, 20),
    1: (235, 235, 235),
}


def preprocess_image(path: Path, size: int = IMAGE_SIZE) -> Image.Image:
    """Load an image as RGB and apply aspect-preserving resize + pad."""
    with Image.open(path) as img:
        return ImageOps.pad(img.convert("RGB"), (size, size), Image.Resampling.BILINEAR)


def apply_border_cue(
    image: Image.Image,
    cue: int | None,
    border_px: int = DEFAULT_BORDER_PX,
    verify_center: bool = False,
) -> Image.Image:
    """Return a copy of ``image`` with an optional binary border cue applied.

    When ``cue is None``, returns an unmodified copy (unmarked control).
    When ``cue in (0, 1)``, paints only the outer ``border_px`` ring, keeping
    the central ``(W - 2*border_px) x (H - 2*border_px)`` region untouched.
    """
    out = image.copy()
    if cue is None:
        return out
    if cue not in CUE_COLORS:
        raise ValueError(f"cue must be 0, 1, or None; got {cue!r}")
    w, h = out.size
    if border_px < 1 or 2 * border_px >= min(w, h):
        raise ValueError(f"Invalid border_px={border_px} for image size {out.size}")

    color = CUE_COLORS[cue]
    draw = ImageDraw.Draw(out)
    # Top, bottom, left, right strips (strictly outside [border_px, w - border_px))
    draw.rectangle([0, 0, w - 1, border_px - 1], fill=color)
    draw.rectangle([0, h - border_px, w - 1, h - 1], fill=color)
    draw.rectangle([0, border_px, border_px - 1, h - border_px - 1], fill=color)
    draw.rectangle([w - border_px, border_px, w - 1, h - border_px - 1], fill=color)

    if verify_center:
        box = (border_px, border_px, w - border_px, h - border_px)
        if image.crop(box).tobytes() != out.crop(box).tobytes():
            raise AssertionError("Border cue modified central diagnostic pixels.")
    return out


def assign_patient_cues(
    records: Sequence,
    regime: str,
    alignment: float = 0.85,
    seed: int = 11,
) -> dict[str, int | None]:
    """Deterministically assign a cue value (0, 1, or None) per patient_id.

    Supported regimes:
    - ``correlated``: within each label class, ``alignment`` fraction of patients
      receive ``cue == label`` and the remainder receive ``cue == 1 - label``.
    - ``randomized``: cue is assigned independently of label, matching the exact
      marginal cue count of the correlated regime.
    - ``aligned``: every patient gets ``cue == label``.
    - ``reversed``: every patient gets ``cue == 1 - label``.
    - ``unmarked``: every patient gets ``None``.
    """
    patient_labels: OrderedDict[str, int] = OrderedDict()
    for rec in records:
        pid = str(rec.patient_id)
        lbl = int(rec.label)
        if pid in patient_labels and patient_labels[pid] != lbl:
            raise ValueError(f"Conflicting labels for patient {pid!r}")
        patient_labels[pid] = lbl

    if regime == "unmarked":
        return {pid: None for pid in patient_labels}
    if regime == "aligned":
        return {pid: lbl for pid, lbl in patient_labels.items()}
    if regime == "reversed":
        return {pid: 1 - lbl for pid, lbl in patient_labels.items()}

    rng = random.Random(seed)
    by_class: dict[int, list[str]] = {0: [], 1: []}
    for pid, lbl in patient_labels.items():
        by_class[lbl].append(pid)

    # Compute exact correlated cue counts per class so randomized matches marginals.
    correlated_map: dict[str, int] = {}
    for lbl in (0, 1):
        pids = list(by_class[lbl])
        rng.shuffle(pids)
        n_aligned = round(alignment * len(pids))
        for idx, pid in enumerate(pids):
            correlated_map[pid] = lbl if idx < n_aligned else 1 - lbl

    if regime == "correlated":
        return correlated_map

    if regime == "randomized":
        all_pids = list(patient_labels.keys())
        marginal_cues = [correlated_map[pid] for pid in all_pids]
        rng_rand = random.Random(seed + 100_003)
        rng_rand.shuffle(marginal_cues)
        return dict(zip(all_pids, marginal_cues))

    raise ValueError(f"Unknown cue regime: {regime!r}")


def verify_cue_visibility(
    records: Iterable,
    border_px: int = DEFAULT_BORDER_PX,
    max_samples: int = 16,
) -> dict[str, float | int | bool]:
    """Verify border cue visibility and central-pixel invariance on sample images."""
    samples = list(records)[:max_samples]
    if not samples:
        raise ValueError("Need at least one image record to verify cue visibility.")

    correct = 0
    total = 0
    center_identical = True
    for rec in samples:
        base = preprocess_image(rec.path)
        for cue in (0, 1):
            cued = apply_border_cue(base, cue, border_px=border_px, verify_center=True)
            # Measure mean luminance on the top border strip
            top_strip = cued.crop((0, 0, cued.width, border_px)).convert("L")
            mean_val = sum(top_strip.getdata()) / (cued.width * border_px)
            pred = 1 if mean_val >= 127.5 else 0
            if pred == cue:
                correct += 1
            total += 1
            box = (border_px, border_px, cued.width - border_px, cued.height - border_px)
            if base.crop(box).tobytes() != cued.crop(box).tobytes():
                center_identical = False

    accuracy = correct / total
    return {
        "samples_checked": len(samples),
        "border_px": border_px,
        "cue_probe_accuracy": accuracy,
        "center_pixels_unchanged": center_identical,
        "passed": (accuracy == 1.0) and center_identical,
    }
