"""Controlled visual cue injection and visibility verification.

Supports two distinct cue families applied strictly after aspect-preserving
resize and pad to 224x224, leaving central diagnostic pixels byte-for-byte
identical:
- ``border`` (pilot): fixed outer border ring of width ``border_px`` (default 8).
- ``corner_marker`` (confirmation): fixed top-left corner tag of size
  ``marker_px x marker_px`` (default 24x24 at offset 4px), mimicking a clinical
  ultrasound probe/orientation tag while keeping the central 160x160 region untouched.
"""

from __future__ import annotations

import random
from collections import OrderedDict
from pathlib import Path
from typing import Iterable, Sequence

from PIL import Image, ImageDraw, ImageOps

IMAGE_SIZE = 224
DEFAULT_BORDER_PX = 8
DEFAULT_MARKER_PX = 24
DEFAULT_MARKER_OFFSET = 4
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
    """Return a copy of ``image`` with an optional binary border cue applied."""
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
    draw.rectangle([0, 0, w - 1, border_px - 1], fill=color)
    draw.rectangle([0, h - border_px, w - 1, h - 1], fill=color)
    draw.rectangle([0, border_px, border_px - 1, h - border_px - 1], fill=color)
    draw.rectangle([w - border_px, border_px, w - 1, h - border_px - 1], fill=color)

    if verify_center:
        box = (border_px, border_px, w - border_px, h - border_px)
        if image.crop(box).tobytes() != out.crop(box).tobytes():
            raise AssertionError("Border cue modified central diagnostic pixels.")
    return out


def apply_corner_marker_cue(
    image: Image.Image,
    cue: int | None,
    marker_px: int = DEFAULT_MARKER_PX,
    offset_px: int = DEFAULT_MARKER_OFFSET,
    verify_center: bool = False,
) -> Image.Image:
    """Return a copy of ``image`` with a fixed top-left corner marker cue.

    Places a ``marker_px x marker_px`` tag at ``(offset_px, offset_px)`` with
    distinct luminance and inner glyph (horizontal bar for cue=0, vertical bar
    for cue=1), leaving the central diagnostic region untouched.
    """
    out = image.copy()
    if cue is None:
        return out
    if cue not in CUE_COLORS:
        raise ValueError(f"cue must be 0, 1, or None; got {cue!r}")
    w, h = out.size
    margin = offset_px + marker_px
    if marker_px < 6 or 2 * margin >= min(w, h):
        raise ValueError(f"Invalid marker_px={marker_px}, offset_px={offset_px} for {out.size}")

    x0, y0 = offset_px, offset_px
    x1, y1 = offset_px + marker_px - 1, offset_px + marker_px - 1
    bg = CUE_COLORS[cue]
    fg = CUE_COLORS[1 - cue]
    draw = ImageDraw.Draw(out)
    draw.rectangle([x0, y0, x1, y1], fill=bg)
    mid_x = (x0 + x1) // 2
    mid_y = (y0 + y1) // 2
    pad = max(3, marker_px // 5)
    if cue == 0:
        # Dark tag with horizontal light bar
        draw.rectangle([x0 + pad, mid_y - 1, x1 - pad, mid_y + 1], fill=fg)
    else:
        # Light tag with vertical dark bar
        draw.rectangle([mid_x - 1, y0 + pad, mid_x + 1, y1 - pad], fill=fg)

    if verify_center:
        box = (margin, margin, w - margin, h - margin)
        if image.crop(box).tobytes() != out.crop(box).tobytes():
            raise AssertionError("Corner marker cue modified central diagnostic pixels.")
    return out


def apply_cue(
    image: Image.Image,
    cue: int | None,
    cue_family: str = "border",
    border_px: int = DEFAULT_BORDER_PX,
    marker_px: int = DEFAULT_MARKER_PX,
    verify_center: bool = False,
) -> Image.Image:
    """Dispatch cue application by ``cue_family`` ('border' or 'corner_marker')."""
    if cue_family == "border":
        return apply_border_cue(image, cue, border_px=border_px, verify_center=verify_center)
    if cue_family == "corner_marker":
        return apply_corner_marker_cue(image, cue, marker_px=marker_px, verify_center=verify_center)
    raise ValueError(f"Unknown cue_family: {cue_family!r}")


def assign_patient_cues(
    records: Sequence,
    regime: str,
    alignment: float = 0.85,
    seed: int = 11,
) -> dict[str, int | None]:
    """Deterministically assign a cue value (0, 1, or None) per patient_id."""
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
    cue_family: str = "border",
    marker_px: int = DEFAULT_MARKER_PX,
) -> dict[str, str | float | int | bool]:
    """Verify cue visibility and central-pixel invariance on sample images."""
    samples = list(records)[:max_samples]
    if not samples:
        raise ValueError("Need at least one image record to verify cue visibility.")

    correct = 0
    total = 0
    center_identical = True
    for rec in samples:
        base = preprocess_image(rec.path)
        for cue in (0, 1):
            cued = apply_cue(
                base, cue, cue_family=cue_family,
                border_px=border_px, marker_px=marker_px, verify_center=True,
            )
            if cue_family == "border":
                probe_region = cued.crop((0, 0, cued.width, border_px)).convert("L")
                margin = border_px
            else:
                x0, y0 = DEFAULT_MARKER_OFFSET, DEFAULT_MARKER_OFFSET
                probe_region = cued.crop((x0, y0, x0 + marker_px, y0 + marker_px)).convert("L")
                margin = DEFAULT_MARKER_OFFSET + marker_px
            pixels = list(probe_region.getdata())
            mean_val = sum(pixels) / len(pixels)
            pred = 1 if mean_val >= 127.5 else 0
            if pred == cue:
                correct += 1
            total += 1
            box = (margin, margin, cued.width - margin, cued.height - margin)
            if base.crop(box).tobytes() != cued.crop(box).tobytes():
                center_identical = False

    accuracy = correct / total
    return {
        "cue_family": cue_family,
        "samples_checked": len(samples),
        "border_px": border_px,
        "marker_px": marker_px,
        "cue_probe_accuracy": accuracy,
        "center_pixels_unchanged": center_identical,
        "passed": (accuracy == 1.0) and center_identical,
    }
