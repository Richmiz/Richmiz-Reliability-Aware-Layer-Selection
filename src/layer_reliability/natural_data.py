"""Unmarked cohort intake. No external file is opened by load_sources."""

import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path

from .busbra import ImageRecord, _screen_reused_images, _sha256, prepare_busbra_pilot

SOURCE_SPLITS = ("train", "calibration", "selection")
FIELDS = ("path", "patient_id", "lesion_id", "label", "split", "sha256")


def digest(value):
    payload = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def write_manifest(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def import_busbra(cache, output):
    """Reuse the pilot partition exactly. Never export pilot or confirmation rows."""
    data = prepare_busbra_pilot(cache)
    rows = []
    for role, records in (("train", data.train), ("selection", data.development),
                          ("calibration", data.calibration)):
        for record in records:
            rows.append(dict(path=record.path.relative_to(cache.resolve()).as_posix(),
                             patient_id="bra-" + record.patient_id, lesion_id=record.lesion_id,
                             label=record.label, split=role, sha256=_sha256(record.path)))
    write_manifest(output, rows)
    return {"release": data.archive_sha256, "pilot_split": data.split_sha256,
            "manifest": _sha256(output)}


def make_manifest(root, table, output, *, external=False, sheet=None, columns=None, prefix=""):
    """Convert a qualified lesion/view table into a sealed CSV with image digests.

    For development cohorts, stratify patients by whether they have any malignancy.
    Caller supplies stable, globally resolved patient keys for all related releases.
    """
    columns = columns or {name: name for name in FIELDS[:4]}
    if sheet is None:
        with table.open(encoding="utf-8-sig", newline="") as handle:
            records = list(csv.DictReader(handle))
    else:
        import openpyxl
        book = openpyxl.load_workbook(table, read_only=True, data_only=True)
        try:
            values = book[sheet].values
            headers = list(next(values))
            records = [dict(zip(headers, cells)) for cells in values if any(cells)]
        finally:
            book.close()
    rows, strata = [], {}
    for record in records:
        row = {name: str(record[field]).strip() for name, field in columns.items()}
        diagnosis = row["label"].lower()
        if diagnosis == "normal":
            continue
        if diagnosis not in ("benign", "malignant", "0", "1"):
            raise ValueError("Unknown diagnosis. Resolve mappings and multiple lesions first.")
        row["label"] = int(diagnosis in ("malignant", "1"))
        if any(row[k].lower() in ("", "nan", "null", "none") for k in FIELDS[:3]):
            raise ValueError("Missing image, patient or lesion key")
        row["patient_id"] = prefix + row["patient_id"]
        patient = row["patient_id"]
        strata[patient] = max(strata.get(patient, 0), row["label"])
        row["sha256"] = _sha256(image_path(root, row["path"]))
        rows.append(row)
    assignment = {}
    if not external:
        for cls in (0, 1):
            patients = sorted((p for p in strata if strata[p] == cls), key=digest)
            size = round(0.15 * len(patients))
            if size < 1 or 2 * size >= len(patients):
                raise ValueError("Too few patients to form three splits with both classes")
            for i, patient in enumerate(patients):
                if i < size:
                    assignment[patient] = "calibration"
                elif i < 2 * size:
                    assignment[patient] = "selection"
                else:
                    assignment[patient] = "train"
    for row in rows:
        row["split"] = "external" if external else assignment[row["patient_id"]]
    if not rows:
        raise ValueError("No eligible lesions")
    write_manifest(output, rows)
    return _sha256(output)


def image_path(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()) or Path(name).is_absolute() or not path.is_file():
        raise ValueError("Each image must exist under the cohort directory")
    return path


def validate_plan(plan):
    source, external = plan["sources"], plan["external"]
    if len(source) < 2 or not external or set(source) & set(external):
        raise ValueError("Require distinct development environments and an external cohort")
    if plan["primary_external"] not in external:
        raise ValueError("Declare the primary external cohort")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", plan["run_id"]):
        raise ValueError("Invalid run ID")
    names = [*source, *external]
    if len({n.casefold() for n in names}) != len(names):
        raise ValueError("Case-insensitive cohort name collision")
    releases = set()
    manifests = set()
    for name, spec in {**source, **external}.items():
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError("Invalid cohort name")
        if not all(str(spec.get(k) or "").strip() for k in ("release", "diagnosis_reference",
                                                             "patient_mapping", "storage_terms")):
            raise ValueError(f"Missing qualification evidence for {name}")
        if spec["release"] in releases or spec["manifest_sha256"] in manifests:
            raise ValueError("A cohort release or manifest was reused")
        releases.add(spec["release"])
        manifests.add(spec["manifest_sha256"])
        if spec.get("qualified") is not True or not re.fullmatch("[0-9a-f]{64}", spec["manifest_sha256"]):
            raise ValueError(f"Unqualified or unpinned cohort: {name}")
    if not re.fullmatch("[0-9a-f]{64}", plan["confirmation_sha256"]):
        raise ValueError("Record the completed confirmation evidence digest")
    for key in ("min_nll_gain", "max_auroc_drop"):
        value = plan[key]
        if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Set a nonnegative {key} before training")
    if plan["max_auroc_drop"] > 1:
        raise ValueError("AUROC drop uses the 0 to 1 scale")


class Cohorts:
    def __init__(self, root):
        self.root = root
        self.images = set()
        self.patients = {}
        self.splits = {}
        self.audit = {}
        self.screen_rows = []

    def add(self, name, spec, external=False):
        root = self.root / name
        path = root / "manifest.csv"
        if _sha256(path) != spec["manifest_sha256"]:
            raise ValueError(f"Manifest changed for {name}")
        expected = ("external",) if external else SOURCE_SPLITS
        groups = defaultdict(list)
        lesions = {}
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != list(FIELDS):
                raise ValueError(f"Expected columns {FIELDS}")
            for row in reader:
                pid, lesion, split = (row[k].strip() for k in ("patient_id", "lesion_id", "split"))
                if any(x.lower() in ("", "nan", "none", "null") for x in (pid, lesion)):
                    raise ValueError("Missing patient or lesion identity")
                if split not in expected or row["label"] not in ("0", "1"):
                    raise ValueError(f"Invalid role or diagnosis in {name}")
                if self.patients.setdefault(pid, (name, split)) != (name, split):
                    raise ValueError("Patient crosses partitions or cohorts")
                label = int(row["label"])
                if lesions.setdefault((pid, lesion), label) != label:
                    raise ValueError("Conflicting lesion labels")
                image = image_path(root, row["path"])
                if row["sha256"] in self.images or _sha256(image) != row["sha256"]:
                    raise ValueError("Duplicate or changed image")
                self.images.add(row["sha256"])
                self.screen_rows.append({"patient_id": pid, "path": image})
                groups[split].append(ImageRecord(image, pid, lesion, label))
        self.audit[name] = {}
        for split in expected:
            records = groups[split]
            if {r.label for r in records} != {0, 1}:
                raise ValueError(f"Both diagnoses required in {name}/{split}")
            self.audit[name][split] = {
                "images": len(records), "patients": len({r.patient_id for r in records}),
                "lesions": len({(r.patient_id, r.lesion_id) for r in records}),
                "malignant_lesions": len({(r.patient_id, r.lesion_id) for r in records if r.label}),
            }
        self.splits[name] = dict(groups)

    def screen(self):
        flagged, summary = _screen_reused_images(self.screen_rows)
        if flagged:
            raise ValueError(f"Resolve cross-patient duplicates before proceeding: {summary}")
        return summary

    @classmethod
    def load_sources(cls, root, plan):
        result = cls(root)
        for name in sorted(plan["sources"]):
            result.add(name, plan["sources"][name])
        result.screen()
        return result
