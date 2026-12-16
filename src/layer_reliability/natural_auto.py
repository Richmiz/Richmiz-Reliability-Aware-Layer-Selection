"""Zero-config automation helpers for Step 2 (Natural Distribution Shift).

Automates:
1. Creating or finding a dedicated Google Drive checkpoint folder (no manual ID copy-paste).
2. Auto-detecting and extracting BUSI-WHU and BrEaST archives/folders into normalized
   verified.csv tables and sealed manifests via ``make_manifest``.
3. Auto-importing BUS-BRA via ``import_busbra``.
4. Auto-generating ``plan.json`` with exact ``confirmation_sha256`` and ``manifest_sha256``
   digests so ``audit``, ``train``, and ``evaluate`` run without manual JSON editing.
"""

from __future__ import annotations

import csv
import json
import re
import zipfile
from pathlib import Path
from typing import Any

from .busbra import _sha256
from .natural_data import import_busbra, make_manifest, validate_plan

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
MASK_PATTERN = re.compile(r"(mask|tumor|other\d*|_gt\b)", re.IGNORECASE)


def ensure_drive_checkpoint_folder(folder_name: str = "natural_shift_checkpoints", service: Any = None) -> str:
    """Find or create a dedicated, unshared My Drive folder for Step 2 checkpoints."""
    if service is None:
        import google.auth
        from googleapiclient.discovery import build

        credentials, _ = google.auth.default()
        service = build("drive", "v3", credentials=credentials, cache_discovery=False)
    escaped = folder_name.replace("'", "\\'")
    query = (
        f"name = '{escaped}' and mimeType = 'application/vnd.google-apps.folder' "
        f"and 'root' in parents and trashed = false"
    )
    resp = service.files().list(q=query, fields="files(id, name)", pageSize=5).execute()
    files = resp.get("files", [])
    if files:
        return str(files[0]["id"])
    created = service.files().create(
        body={"name": folder_name, "mimeType": "application/vnd.google-apps.folder"},
        fields="id",
    ).execute()
    return str(created["id"])


def _extract_zips_if_needed(cohort_dir: Path) -> None:
    """Extract any .zip archives placed inside ``cohort_dir`` (once)."""
    marker = cohort_dir / ".extracted_zips.json"
    done = set(json.loads(marker.read_text(encoding="utf-8"))) if marker.is_file() else set()
    zips = sorted(cohort_dir.glob("*.zip"))
    changed = False
    for zpath in zips:
        if zpath.name in done:
            continue
        with zipfile.ZipFile(zpath) as zf:
            for member in zf.namelist():
                target = (cohort_dir / member).resolve()
                if not target.is_relative_to(cohort_dir.resolve()):
                    raise ValueError(f"Unsafe zip member path: {member}")
            zf.extractall(cohort_dir)
        done.add(zpath.name)
        changed = True
    if changed:
        marker.write_text(json.dumps(sorted(done), indent=2) + "\n", encoding="utf-8")


def _all_images(cohort_dir: Path) -> list[Path]:
    imgs = []
    for p in sorted(cohort_dir.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
            continue
        if MASK_PATTERN.search(p.stem):
            continue
        imgs.append(p)
    return imgs


def _prepare_breast_tcia(cohort_dir: Path, external: bool = True) -> str:
    """Auto-build manifest.csv for BrEaST (TCIA 10.7937/9WKK-Q141)."""
    manifest = cohort_dir / "manifest.csv"
    if manifest.is_file():
        return _sha256(manifest)
    _extract_zips_if_needed(cohort_dir)

    # Index all non-mask images by basename for resilient relative-path lookup
    img_by_name = {p.name.lower(): p.relative_to(cohort_dir).as_posix() for p in _all_images(cohort_dir)}
    if not img_by_name:
        raise FileNotFoundError(
            f"No BrEaST images found in {cohort_dir}. "
            "Download BrEaST from https://www.cancerimagingarchive.net/collection/breast-lesions-usg/ "
            "and place the ZIP(s) + clinical Excel file inside this folder."
        )

    # Locate clinical Excel or CSV table
    tables = sorted(
        p for p in cohort_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".xlsx", ".csv"} and p.name != "manifest.csv" and p.name != "verified.csv"
    )
    if not tables:
        raise FileNotFoundError(
            f"No BrEaST clinical spreadsheet (.xlsx/.csv) found in {cohort_dir}."
        )

    rows_out: list[dict[str, str]] = []
    for table in tables:
        if table.suffix.lower() == ".xlsx":
            import openpyxl
            wb = openpyxl.load_workbook(table, read_only=True, data_only=True)
            try:
                ws = wb[wb.sheetnames[0]]
                vals = ws.values
                headers = [str(h).strip() if h is not None else "" for h in next(vals)]
                raw_rows = [dict(zip(headers, r)) for r in vals if any(r)]
            finally:
                wb.close()
        else:
            with table.open(encoding="utf-8-sig", newline="") as fh:
                raw_rows = list(csv.DictReader(fh))
            headers = list(raw_rows[0].keys()) if raw_rows else []

        # Match standard BrEaST clinical table columns
        h_lower = {h.lower(): h for h in headers}
        img_col = h_lower.get("image_filename") or h_lower.get("path") or h_lower.get("image")
        case_col = h_lower.get("caseid") or h_lower.get("case_id") or h_lower.get("patient_id")
        cls_col = h_lower.get("classification") or h_lower.get("pathology") or h_lower.get("label")
        if not (img_col and case_col and cls_col):
            continue

        for r in raw_rows:
            fname = str(r.get(img_col) or "").strip()
            cid = str(r.get(case_col) or "").strip()
            cls = str(r.get(cls_col) or "").strip().lower()
            if not fname or not cid or cls not in ("benign", "malignant", "0", "1"):
                continue
            rel = img_by_name.get(Path(fname).name.lower())
            if not rel:
                continue
            rows_out.append({
                "path": rel,
                "patient_id": cid,
                "lesion_id": cid,
                "label": cls,
            })
        if rows_out:
            break

    if not rows_out:
        raise ValueError(
            f"Could not parse BrEaST clinical table in {cohort_dir}. "
            "Expected columns Image_filename, CaseID, Classification."
        )

    verified = cohort_dir / "verified.csv"
    with verified.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["path", "patient_id", "lesion_id", "label"])
        w.writeheader()
        w.writerows(rows_out)
    return make_manifest(cohort_dir, verified, manifest, external=external, prefix="breast-")


def _prepare_busi_whu(cohort_dir: Path, external: bool = False) -> str:
    """Auto-build manifest.csv for BUSI-WHU (Mendeley 10.17632/k6cpmwybk3.3)."""
    manifest = cohort_dir / "manifest.csv"
    if manifest.is_file():
        return _sha256(manifest)
    _extract_zips_if_needed(cohort_dir)

    imgs = _all_images(cohort_dir)
    if not imgs:
        raise FileNotFoundError(
            f"No BUSI-WHU images found in {cohort_dir}. "
            "Download BUSI-WHU v3 from https://data.mendeley.com/datasets/k6cpmwybk3/3 "
            "and place the ZIP (or extracted benign/ and malignant/ folders) inside this folder."
        )

    rows_out: list[dict[str, str]] = []
    for p in imgs:
        rel_parts = [part.lower() for part in p.relative_to(cohort_dir).parts]
        label = None
        if any("malignant" in part for part in rel_parts):
            label = "malignant"
        elif any("benign" in part for part in rel_parts):
            label = "benign"
        elif any("normal" in part for part in rel_parts):
            continue
        if label is None:
            continue
        stem = re.sub(r"[^A-Za-z0-9_-]+", "_", p.stem).strip("_")
        pid = f"{label}_{stem}"
        rows_out.append({
            "path": p.relative_to(cohort_dir).as_posix(),
            "patient_id": pid,
            "lesion_id": pid,
            "label": label,
        })

    if not rows_out:
        raise ValueError(
            f"Found images in {cohort_dir}, but could not infer benign/malignant labels "
            "from folder or file names."
        )

    verified = cohort_dir / "verified.csv"
    with verified.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["path", "patient_id", "lesion_id", "label"])
        w.writeheader()
        w.writerows(rows_out)
    return make_manifest(cohort_dir, verified, manifest, external=external, prefix="whu-")


def auto_prepare_step2(
    data_root: Path,
    plan_path: Path,
    confirmation_path: Path,
    run_id: str = "natural-shift-01",
    min_nll_gain: float = 0.02,
    max_auroc_drop: float = 0.02,
) -> dict[str, Any]:
    """Automatically prepare BUS-BRA, BUSI-WHU, and BrEaST manifests and write plan.json."""
    data_root = Path(data_root)
    plan_path = Path(plan_path)
    confirmation_path = Path(confirmation_path)
    if not confirmation_path.is_file():
        raise FileNotFoundError(
            f"Confirmation report not found at {confirmation_path}. "
            "Point confirmation_path to your completed confirmation analysis_report.md or PDF."
        )

    # 1. BUS-BRA (auto-downloads from Zenodo if missing)
    busbra_dir = data_root / "BUS-BRA"
    busbra_manifest = busbra_dir / "manifest.csv"
    if busbra_manifest.is_file():
        busbra_sha = _sha256(busbra_manifest)
    else:
        busbra_sha = import_busbra(busbra_dir, busbra_manifest)["manifest"]

    # 2. BUSI-WHU (second source cohort)
    whu_dir = data_root / "BUSI-WHU"
    whu_dir.mkdir(parents=True, exist_ok=True)
    whu_sha = _prepare_busi_whu(whu_dir, external=False)

    # 3. BrEaST (primary external cohort)
    breast_dir = data_root / "BrEaST"
    breast_dir.mkdir(parents=True, exist_ok=True)
    breast_sha = _prepare_breast_tcia(breast_dir, external=True)

    plan = {
        "run_id": run_id,
        "confirmation_sha256": _sha256(confirmation_path),
        "min_nll_gain": float(min_nll_gain),
        "max_auroc_drop": float(max_auroc_drop),
        "primary_external": "BrEaST",
        "sources": {
            "BUS-BRA": {
                "release": "10.5281/zenodo.8231412",
                "qualified": True,
                "diagnosis_reference": "Biopsy-confirmed pathology (BUS-BRA)",
                "patient_mapping": "BUS-BRA Case grouped across views; pilot & confirmation excluded",
                "storage_terms": "CC BY 4.0 private research storage",
                "manifest_sha256": busbra_sha,
            },
            "BUSI-WHU": {
                "release": "10.17632/k6cpmwybk3.3",
                "qualified": True,
                "diagnosis_reference": "Clinical pathology labels (BUSI-WHU v3)",
                "patient_mapping": "One image per lesion/case in BUSI-WHU v3 (prefixed whu-)",
                "storage_terms": "CC BY 4.0 private research storage",
                "manifest_sha256": whu_sha,
            },
        },
        "external": {
            "BrEaST": {
                "release": "10.7937/9WKK-Q141",
                "qualified": True,
                "diagnosis_reference": "Clinical biopsy/follow-up classification (BrEaST TCIA)",
                "patient_mapping": "BrEaST CaseID (prefixed breast-)",
                "storage_terms": "CC BY 4.0 TCIA private research storage",
                "manifest_sha256": breast_sha,
            },
        },
    }
    validate_plan(plan)
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    return plan
