"""Verified BUS-BRA intake and leakage-safe feasibility split.

The loader deliberately exposes only training and development records.  The
other three patient-disjoint partitions are retained in the audit summary so
that a caller cannot accidentally consume them during feasibility tuning.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import urllib.request
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
from uuid import uuid4


ZENODO_RECORD = "10.5281/zenodo.8231412"
ARCHIVE_NAME = "BUSBRA.zip"
ARCHIVE_URL = "https://zenodo.org/api/records/8231412/files/BUSBRA.zip/content"
ARCHIVE_SIZE = 133_917_740
ARCHIVE_MD5 = "1f8b2be6476d58fc97bfb5e5a1ea9bab"
ARCHIVE_SHA256 = "ba3e6ed19cc37c682d8d39e25435bbf8a555a12cb7e641b5f2117685c95580ff"


@dataclass(frozen=True)
class ImageRecord:
    path: Path
    patient_id: str
    lesion_id: str
    label: int


@dataclass(frozen=True)
class PreparedBusBra:
    image_dir: Path
    train: Sequence[ImageRecord]
    development: Sequence[ImageRecord]
    audit: dict
    archive_sha256: str
    split_sha256: str


@dataclass(frozen=True)
class PreparedBusBraPilot:
    image_dir: Path
    train: Sequence[ImageRecord]
    development: Sequence[ImageRecord]
    calibration: Sequence[ImageRecord]
    pilot: Sequence[ImageRecord]
    audit: dict
    archive_sha256: str
    split_sha256: str


@dataclass(frozen=True)
class PreparedBusBraConfirmation:
    image_dir: Path
    train: Sequence[ImageRecord]
    development: Sequence[ImageRecord]
    calibration: Sequence[ImageRecord]
    confirmation: Sequence[ImageRecord]
    audit: dict
    archive_sha256: str
    split_sha256: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _find_archive(cache_dir: Path) -> Path:
    candidates = [cache_dir / ARCHIVE_NAME]
    candidates.extend(sorted(cache_dir.rglob(ARCHIVE_NAME)))
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    cache_dir.mkdir(parents=True, exist_ok=True)
    partial = cache_dir / f".{ARCHIVE_NAME}.{uuid4().hex}.part"
    target = cache_dir / ARCHIVE_NAME
    try:
        with urllib.request.urlopen(ARCHIVE_URL, timeout=60) as response, partial.open("xb") as output:
            shutil.copyfileobj(response, output)
        _verify_archive(partial)
        os.replace(partial, target)
    finally:
        if partial.exists():
            partial.unlink()
    return target.resolve()


def _verify_archive(archive: Path) -> str:
    size = archive.stat().st_size
    if size != ARCHIVE_SIZE:
        raise ValueError(f"BUS-BRA archive size mismatch: {size} != {ARCHIVE_SIZE}")
    md5 = _md5(archive)
    if md5 != ARCHIVE_MD5:
        raise ValueError(f"BUS-BRA archive MD5 mismatch: {md5} != {ARCHIVE_MD5}")
    sha256 = _sha256(archive)
    if sha256 != ARCHIVE_SHA256:
        raise ValueError(f"BUS-BRA archive SHA-256 mismatch: {sha256} != {ARCHIVE_SHA256}")
    return sha256


def _extract_verified(archive: Path) -> Path:
    root = archive.parent / "release"
    csv_path = root / "BUSBRA" / "bus_data.csv"
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        root_resolved = root.resolve()
        for member in bundle.infolist():
            if member.is_dir():
                continue
            if not member.filename.startswith("BUSBRA/Images/") and not member.filename.endswith((".csv", ".txt")):
                continue
            destination = (root / member.filename).resolve()
            if root_resolved not in destination.parents:
                raise ValueError(f"unsafe archive member: {member.filename}")
            if destination.is_file() and destination.stat().st_size == member.file_size:
                if zlib.crc32(destination.read_bytes()) == member.CRC:
                    continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.part")
            try:
                temporary.write_bytes(bundle.read(member))
                os.replace(temporary, destination)
            finally:
                if temporary.exists():
                    temporary.unlink()
    if not csv_path.is_file():
        raise ValueError("BUS-BRA archive does not contain BUSBRA/bus_data.csv")
    return root


def _published_fold_audit(dataset: Path, filename: str) -> dict:
    path = dataset / filename
    if not path.is_file():
        return {"available": False, "reason": f"{filename} missing"}
    with path.open(newline="", encoding="utf-8") as stream:
        fold_rows = list(csv.DictReader(stream))
    patient_folds: dict[str, set[str]] = {}
    for row in fold_rows:
        patient_folds.setdefault(row["ID"].rsplit("-", 1)[0], set()).add(row["kFold"])
    counts = {fold: sum(row["kFold"] == fold for row in fold_rows)
              for fold in sorted({row["kFold"] for row in fold_rows})}
    return {
        "available": True,
        "rows": len(fold_rows),
        "patients": len(patient_folds),
        "patient_consistent": all(len(folds) == 1 for folds in patient_folds.values()),
        "image_rows_by_fold": counts,
        "used_for_split": False,
        "not_used_reason": "The study uses five separate roles with prespecified split sizes.",
    }


def _screen_reused_images(rows: list[dict]) -> tuple[set[str], dict]:
    from PIL import Image

    signatures = []
    exact_pixels = {}
    for row in rows:
        with Image.open(row["path"]) as opened:
            image = opened.convert("RGB")
            pixel_key = (image.size, hashlib.sha256(image.tobytes()).hexdigest())
            exact_pixels.setdefault(pixel_key, set()).add(row["patient_id"])
            small = image.convert("L")
            edges = small.resize((9, 8), Image.Resampling.LANCZOS).tobytes()
            signature = sum(
                (edges[y * 9 + x] > edges[y * 9 + x + 1]) << (y * 8 + x)
                for y in range(8) for x in range(8)
            )
            thumbnail = small.resize((24, 24), Image.Resampling.LANCZOS).tobytes()
            signatures.append((row["patient_id"], signature, thumbnail))

    repeated = [patients for patients in exact_pixels.values() if len(patients) > 1]
    excluded = set().union(*repeated)
    near_pairs = 0
    for index, (patient, signature, thumbnail) in enumerate(signatures):
        for other, other_signature, other_thumbnail in signatures[index + 1:]:
            if patient == other or (signature ^ other_signature).bit_count() > 4:
                continue
            difference = sum(abs(a - b) for a, b in zip(thumbnail, other_thumbnail))
            if difference <= 2.5 * len(thumbnail):
                near_pairs += 1
                excluded.update((patient, other))
    return excluded, {
        "decoded_duplicate_groups_across_patients": len(repeated),
        "near_duplicate_pairs_across_patients": near_pairs,
        "screened_images": len(signatures),
        "screen": "Decoded RGB digest, and 64-bit grayscale dHash with Hamming distance <=4 and thumbnail mean absolute difference <=2.5 on the 0–255 scale. The latter is a conservative similarity screen.",
    }


def _partition_patients(rows: list[dict], excluded_patients: set[str]) -> dict[str, list[dict]]:
    labels: dict[str, int] = {}
    usable: dict[str, list[dict]] = {}
    for row in rows:
        patient = row["patient_id"]
        if patient in excluded_patients:
            continue
        label = row["label"]
        if patient in labels and labels[patient] != label:
            raise ValueError(f"conflicting labels for patient {patient}")
        labels[patient] = label
        usable.setdefault(patient, []).append(row)

    # Stable, label-stratified assignment.  Sorting by a digest avoids relying
    # on filesystem or CSV order while keeping every patient wholly together.
    buckets = {name: [] for name in ("train", "development", "calibration", "pilot", "confirmation")}
    targets = {"train": 0.60, "development": 0.15, "calibration": 0.10, "pilot": 0.10, "confirmation": 0.05}
    for label in (0, 1):
        patients = sorted((p for p, value in labels.items() if value == label),
                          key=lambda p: hashlib.sha256(f"BUS-BRA:{p}".encode()).hexdigest())
        n = len(patients)
        cumulative = 0
        for name, fraction in targets.items():
            count = round(n * fraction) if name != "confirmation" else n - cumulative
            for patient in patients[cumulative:cumulative + count]:
                buckets[name].extend(usable[patient])
            cumulative += count
    return buckets


def _load_busbra_partitions(cache_dir: Path):
    cache_dir = Path(cache_dir).expanduser().resolve()
    archive = _find_archive(cache_dir)
    archive_sha256 = _verify_archive(archive)
    extracted = _extract_verified(archive)
    dataset = extracted / "BUSBRA"
    image_dir = (dataset / "Images").resolve()

    with (dataset / "bus_data.csv").open(newline="", encoding="utf-8") as stream:
        source_rows = list(csv.DictReader(stream))
    rows: list[dict] = []
    hashes: dict[str, list[dict]] = {}
    for source in source_rows:
        view_case, view_suffix = source["ID"].rsplit("-", 1)
        if view_case != f"bus_{int(source['Case']):04d}" or view_suffix not in {"l", "r", "s"}:
            raise ValueError("BUS-BRA view ID does not match its published case key.")
        image = (image_dir / f"{source['ID']}.png").resolve()
        if not image.is_file():
            raise ValueError(f"missing BUS-BRA image for {source['ID']}")
        label = {"benign": 0, "malignant": 1}.get(source["Pathology"])
        if label is None:
            raise ValueError(f"unknown BUS-BRA pathology: {source['Pathology']}")
        record = {
            "path": image,
            "path_key": f"Images/{image.name}",
            "patient_id": source["Case"],
            "lesion_id": source["Case"],
            "label": label,
            "sha256": _sha256(image),
        }
        rows.append(record)
        hashes.setdefault(record["sha256"], []).append(record)

    cross_patient_hashes = {
        digest for digest, group in hashes.items()
        if len({record["patient_id"] for record in group}) > 1
    }
    excluded, screen = _screen_reused_images(rows)
    excluded.update(row["patient_id"] for digest in cross_patient_hashes for row in hashes[digest])
    partitions = _partition_patients(rows, excluded)
    manifest = []
    for split, split_rows in partitions.items():
        for row in sorted(split_rows, key=lambda item: item["path_key"]):
            manifest.append({"split": split, "path": row["path_key"], "label": row["label"],
                             "patient_id": row["patient_id"], "lesion_id": row["lesion_id"]})
    split_sha256 = hashlib.sha256(
        (json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n").encode()
    ).hexdigest()

    patients_by_split = {
        split: len({row["patient_id"] for row in split_rows})
        for split, split_rows in partitions.items()
    }
    images_by_split = {split: len(split_rows) for split, split_rows in partitions.items()}
    labels_by_split = {
        split: {str(label): sum(row["label"] == label for row in split_rows) for label in (0, 1)}
        for split, split_rows in partitions.items()
    }
    audit = {
        "source": ZENODO_RECORD,
        "archive_size": ARCHIVE_SIZE,
        "archive_md5": ARCHIVE_MD5,
        "archive_sha256": archive_sha256,
        "license": "CC BY 4.0",
        "label_mapping": {"benign": 0, "malignant": 1},
        "patient_mapping": "bus_data.csv Case is the patient key; all rows with the same Case stay together",
        "lesion_mapping": "One lesion per Case. ID suffixes encode orthogonal or single views.",
        "source_images": len(rows),
        "source_patients": len({row["patient_id"] for row in rows}),
        "source_lesions": len({row["lesion_id"] for row in rows}),
        "exact_duplicate_groups_across_patients": len(cross_patient_hashes),
        "exact_duplicate_rows_excluded": sum(len(hashes[digest]) for digest in cross_patient_hashes),
        "duplicate_screen": screen,
        "duplicate_screen_patients_excluded": len(excluded),
        "split_strategy": "stable patient-stratified 60/15/10/10/5 percent; all patient rows together",
        "patients_by_split": patients_by_split,
        "images_by_split": images_by_split,
        "labels_by_split": labels_by_split,
        "published_5fold": _published_fold_audit(dataset, "5-fold-cv.csv"),
        "published_10fold": _published_fold_audit(dataset, "10-fold-cv.csv"),
    }

    def records(name: str) -> tuple[ImageRecord, ...]:
        return tuple(ImageRecord(row["path"], row["patient_id"], row["lesion_id"], row["label"])
                     for row in sorted(partitions[name], key=lambda item: item["path_key"]))

    return image_dir, records, audit, archive_sha256, split_sha256


def prepare_busbra(cache_dir: Path) -> PreparedBusBra:
    """Download/verify BUS-BRA and return patient-disjoint train/development data."""
    image_dir, records, audit, archive_sha256, split_sha256 = _load_busbra_partitions(cache_dir)
    return PreparedBusBra(image_dir, records("train"), records("development"), audit,
                          archive_sha256, split_sha256)


def prepare_busbra_pilot(cache_dir: Path) -> PreparedBusBraPilot:
    """Download/verify BUS-BRA and return train, development, calibration, and pilot splits.

    The confirmation split remains sealed and is not exposed here.
    """
    image_dir, records, audit, archive_sha256, split_sha256 = _load_busbra_partitions(cache_dir)
    return PreparedBusBraPilot(
        image_dir=image_dir,
        train=records("train"),
        development=records("development"),
        calibration=records("calibration"),
        pilot=records("pilot"),
        audit=audit,
        archive_sha256=archive_sha256,
        split_sha256=split_sha256,
    )


def prepare_busbra_confirmation(cache_dir: Path) -> PreparedBusBraConfirmation:
    """Download/verify BUS-BRA and expose the sealed confirmation split for confirmatory evaluation."""
    image_dir, records, audit, archive_sha256, split_sha256 = _load_busbra_partitions(cache_dir)
    return PreparedBusBraConfirmation(
        image_dir=image_dir,
        train=records("train"),
        development=records("development"),
        calibration=records("calibration"),
        confirmation=records("confirmation"),
        audit=audit,
        archive_sha256=archive_sha256,
        split_sha256=split_sha256,
    )
