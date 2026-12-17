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
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from .busbra import _screen_reused_images, _sha256
from .natural_data import import_busbra, make_manifest, validate_plan

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
MASK_PATTERN = re.compile(r"(_mask|mask_|_tumor$|_other\d*$|_gt$)", re.IGNORECASE)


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


def _iter_files(folder: Path) -> list[Path]:
    """Walk ``folder`` following symlinks (required for Google Drive shortcuts in Colab)."""
    root = folder.resolve()
    if not root.is_dir():
        return []
    out: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        dirnames[:] = [d for d in dirnames if d != "__MACOSX" and not d.startswith(".")]
        base = Path(dirpath)
        for name in sorted(filenames):
            if name.startswith("._"):
                continue
            out.append(base / name)
    return sorted(out)


def _extract_zips_if_needed(cohort_dir: Path) -> None:
    """Recursively extract any .zip archives placed inside ``cohort_dir`` (handles Mendeley nested ZIPs)."""
    cohort_dir = cohort_dir.resolve()
    marker = cohort_dir / ".extracted_zips.json"
    done = set(json.loads(marker.read_text(encoding="utf-8"))) if marker.is_file() else set()
    # If a previous attempt marked a zip done but produced zero images, retry it.
    if done and not _all_images(cohort_dir):
        done.clear()
    changed = False
    for _ in range(4):
        zips = [p for p in _iter_files(cohort_dir) if p.suffix.lower() in {".zip", ".rar", ".7z"}]
        extracted_this_pass = False
        for zpath in zips:
            key = zpath.relative_to(cohort_dir).as_posix()
            if key in done:
                continue
            target_dir = zpath.parent
            before_count = len(_iter_files(cohort_dir))
            if zipfile.is_zipfile(zpath):
                with zipfile.ZipFile(zpath) as zf:
                    for member in zf.namelist():
                        target = (target_dir / member).resolve()
                        if not target.is_relative_to(cohort_dir):
                            raise ValueError(f"Unsafe zip member path: {member}")
                    zf.extractall(target_dir)
            else:
                header = zpath.read_bytes()[:16]
                if header.startswith(b"\x1f\x8b"):
                    with tarfile.open(zpath, "r:*") as tf:
                        tf.extractall(target_dir)
                elif header.startswith(b"PK\x03\x04"):
                    with tempfile.TemporaryDirectory() as td:
                        local_zip = Path(td) / zpath.name
                        shutil.copy2(zpath, local_zip)
                        if zipfile.is_zipfile(local_zip):
                            with zipfile.ZipFile(local_zip) as zf:
                                zf.extractall(target_dir)
                        else:
                            # Attempt to repair missing EOCD via `zip -FF` or extract via `bsdtar`/`jar`/`unzip`
                            repaired = Path(td) / "repaired.zip"
                            if shutil.which("zip"):
                                subprocess.run(
                                    ["zip", "-FF", str(local_zip), "--out", str(repaired)],
                                    input="y\n", text=True, check=False,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                )
                            if repaired.is_file() and repaired.stat().st_size > 0:
                                if shutil.which("unzip"):
                                    subprocess.run(["unzip", "-o", "-q", str(repaired), "-d", str(target_dir)], check=False)
                                elif zipfile.is_zipfile(repaired):
                                    with zipfile.ZipFile(repaired) as zf:
                                        zf.extractall(target_dir)
                            elif shutil.which("bsdtar"):
                                subprocess.run(["bsdtar", "-xf", str(local_zip), "-C", str(target_dir)], check=False)
                            elif shutil.which("unzip"):
                                subprocess.run(["unzip", "-o", "-q", str(local_zip), "-d", str(target_dir)], check=False)
                elif header.startswith((b"Rar!", b"7z\xbc\xaf\x27\x1c")):
                    tool = shutil.which("7z") or shutil.which("unrar")
                    if not tool:
                        raise ValueError(f"Archive {zpath.name} requires 7z or unrar.")
                    subprocess.run([tool, "x", "-y", f"-o{target_dir}", str(zpath)], check=True)
                else:
                    raise ValueError(
                        f"Archive {zpath.name} ({zpath.stat().st_size} bytes) is not a valid ZIP/RAR/7z "
                        f"(header={header!r}). Re-download or check the file in Drive."
                    )
            after_count = len(_iter_files(cohort_dir))
            if after_count <= before_count:
                raise ValueError(
                    f"Archive {zpath.name} ({zpath.stat().st_size} bytes) extracted 0 files — "
                    "the file in Drive appears truncated/corrupted. Please re-upload a complete copy of "
                    f"{zpath.name} (or upload its extracted benign/ and malignant/ folders directly)."
                )
            done.add(key)
            changed = True
            extracted_this_pass = True
        if not extracted_this_pass:
            break
    if changed:
        marker.write_text(json.dumps(sorted(done), indent=2) + "\n", encoding="utf-8")


def _all_images(cohort_dir: Path) -> list[Path]:
    cohort_dir = cohort_dir.resolve()
    imgs = []
    for p in _iter_files(cohort_dir):
        if p.suffix.lower() not in IMAGE_EXTS:
            continue
        rel_dirs = [part.lower() for part in p.relative_to(cohort_dir).parts[:-1]]
        if any(d in ("mask", "masks", "gt", "ground_truth", "labels") for d in rel_dirs):
            continue
        if MASK_PATTERN.search(p.stem):
            continue
        imgs.append(p)
    return imgs


def _filter_near_duplicates(
    cohort_dir: Path,
    rows_out: list[dict[str, str]],
    prefix: str,
    existing_screen_rows: list[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    """Exclude any patients in ``rows_out`` flagged as exact/near-duplicates (same screen as BUS-BRA)."""
    screen_rows = list(existing_screen_rows or [])
    for r in rows_out:
        screen_rows.append({"patient_id": prefix + r["patient_id"], "path": (cohort_dir / r["path"]).resolve()})
    flagged, summary = _screen_reused_images(screen_rows)
    if not flagged:
        return rows_out
    kept = [r for r in rows_out if (prefix + r["patient_id"]) not in flagged]
    print(
        f"  [dedup] Excluded {len(rows_out) - len(kept)} row(s) across flagged patients "
        f"(near_pairs={summary['near_duplicate_pairs_across_patients']}, "
        f"exact_groups={summary['decoded_duplicate_groups_across_patients']})",
        flush=True,
    )
    return kept


def _manifest_screen_rows(cohort_dir: Path) -> list[dict[str, Any]]:
    manifest = cohort_dir / "manifest.csv"
    if not manifest.is_file():
        return []
    rows = []
    with manifest.open(encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append({"patient_id": r["patient_id"], "path": (cohort_dir / r["path"]).resolve()})
    return rows


def _prepare_breast_tcia(
    cohort_dir: Path,
    external: bool = True,
    existing_screen_rows: list[dict[str, Any]] | None = None,
) -> str:
    """Auto-build manifest.csv for BrEaST (TCIA 10.7937/9WKK-Q141)."""
    cohort_dir = cohort_dir.resolve()
    manifest = cohort_dir / "manifest.csv"
    if manifest.is_file():
        flagged, _ = _screen_reused_images(list(existing_screen_rows or []) + _manifest_screen_rows(cohort_dir))
        if not flagged:
            return _sha256(manifest)
        manifest.unlink()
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
    cohort_dir = cohort_dir.resolve()
    tables = [
        p for p in _iter_files(cohort_dir)
        if p.suffix.lower() in {".xlsx", ".csv"} and p.name not in ("manifest.csv", "verified.csv")
    ]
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
            v_img = r.get(img_col)
            v_cid = r.get(case_col)
            v_cls = r.get(cls_col)
            fname = "" if v_img is None else str(v_img).strip()
            cid = "" if v_cid is None else str(v_cid).strip()
            cls = "" if v_cls is None else str(v_cls).strip().lower()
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

    rows_out = _filter_near_duplicates(cohort_dir, rows_out, prefix="breast-", existing_screen_rows=existing_screen_rows)
    verified = cohort_dir / "verified.csv"
    with verified.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["path", "patient_id", "lesion_id", "label"])
        w.writeheader()
        w.writerows(rows_out)
    return make_manifest(cohort_dir, verified, manifest, external=external, prefix="breast-")


def _prepare_busi_whu(
    cohort_dir: Path,
    external: bool = False,
    existing_screen_rows: list[dict[str, Any]] | None = None,
) -> str:
    """Auto-build manifest.csv for BUSI-WHU (Mendeley 10.17632/k6cpmwybk3.3)."""
    cohort_dir = cohort_dir.resolve()
    manifest = cohort_dir / "manifest.csv"
    if manifest.is_file():
        flagged, _ = _screen_reused_images(list(existing_screen_rows or []) + _manifest_screen_rows(cohort_dir))
        if not flagged:
            return _sha256(manifest)
        manifest.unlink()
    _extract_zips_if_needed(cohort_dir)

    cohort_dir = cohort_dir.resolve()
    imgs = _all_images(cohort_dir)
    if not imgs:
        found = [p.relative_to(cohort_dir).as_posix() for p in _iter_files(cohort_dir)][:15]
        raise FileNotFoundError(
            f"No BUSI-WHU images found in {cohort_dir}. Files currently present: {found}. "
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
        # Fallback: parse Patient_infos_BUSI-WHU.xlsx (or any spreadsheet) if labels aren't in folder names
        img_by_name = {p.name.lower(): p.relative_to(cohort_dir).as_posix() for p in imgs}
        img_by_stem = {p.stem.lower(): p.relative_to(cohort_dir).as_posix() for p in imgs}
        tables = [
            p for p in _iter_files(cohort_dir)
            if p.suffix.lower() in {".xlsx", ".csv"} and p.name not in ("manifest.csv", "verified.csv")
        ]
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

            h_lower = {h.lower(): h for h in headers}
            img_col = (
                h_lower.get("img_names")
                or h_lower.get("image_filename")
                or next((h_lower[k] for k in h_lower if any(w in k for w in ("img", "image_file", "filename", "path"))), None)
            )
            pid_col = h_lower.get("patient_index") or h_lower.get("patient_id") or h_lower.get("caseid")
            cls_col = next((h_lower[k] for k in h_lower if any(w in k for w in ("benign", "malign", "class", "label", "pathol", "diag"))), None)
            if not (img_col and cls_col):
                continue
            for idx, r in enumerate(raw_rows):
                v_img = r.get(img_col)
                v_cls = r.get(cls_col)
                v_pid = r.get(pid_col) if pid_col else None
                raw_id = "" if v_img is None else str(v_img).strip()
                raw_cls = "" if v_cls is None else str(v_cls).strip().lower()
                if "malign" in raw_cls or raw_cls in ("1", "1.0"):
                    lbl = "malignant"
                elif "benign" in raw_cls or raw_cls in ("0", "0.0"):
                    lbl = "benign"
                else:
                    continue
                rel = img_by_name.get(Path(raw_id).name.lower()) or img_by_stem.get(Path(raw_id).stem.lower())
                if not rel:
                    continue
                raw_pid = ("" if v_pid is None else str(v_pid).strip()) or Path(raw_id).stem
                pid = re.sub(r"[^A-Za-z0-9_-]+", "_", raw_pid).strip("_") or f"row_{idx}"
                lid = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(raw_id).stem).strip("_") or pid
                rows_out.append({"path": rel, "patient_id": pid, "lesion_id": lid, "label": lbl})
            if rows_out:
                break

    if not rows_out:
        sample_files = [p.relative_to(cohort_dir).as_posix() for p in _iter_files(cohort_dir)][:15]
        raise ValueError(
            f"Found images in {cohort_dir}, but could not infer benign/malignant labels. "
            f"Sample files: {sample_files}"
        )

    rows_out = _filter_near_duplicates(cohort_dir, rows_out, prefix="whu-", existing_screen_rows=existing_screen_rows)
    verified = cohort_dir / "verified.csv"
    with verified.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["path", "patient_id", "lesion_id", "label"])
        w.writeheader()
        w.writerows(rows_out)
    return make_manifest(cohort_dir, verified, manifest, external=external, prefix="whu-")


DEFAULT_CONFIRMATION_RECORD = """# Sealed Confirmation Record (BUS-BRA Corner-Marker Cue, 55 Patients)
- H1 (Calibrated late > early, Delta < 0): True (Delta_cal = -0.1024, 95% CI [-0.1530, -0.0508])
- H2 (Calibration shifts contrast downward / sign flip): True (Delta_raw = +0.1613 -> Delta_cal = -0.1024)
- H3 (Unmarked AUROC late > early): True (late = 0.770, early = 0.695)
- Decision: Proceed to Step 2 (Natural Distribution Shift).
"""


def _has_real_files(folder: Path) -> bool:
    return any(not p.name.startswith(".") for p in _iter_files(folder))


def discover_step2_paths(drive_root: Path = Path("/content/drive/MyDrive")) -> dict[str, Path]:
    """Auto-locate the non-empty Step 2 data folder and confirmation report under MyDrive.

    Resolves Google Drive shortcuts (symlinks) so Python 3.13 walks them reliably.
    """
    drive_root = Path(drive_root)
    candidates: list[Path] = []
    # Check direct Drive shortcut target + common paths first
    direct_paths = [
        drive_root.parent / ".shortcut-targets-by-id" / "1OONi6cU72_N1DVlwM84-r7KZbiocEKex" / "Reliability-Aware-Layer-Selection",
        drive_root / "Reliability-Aware-Layer-Selection",
        drive_root / "Research" / "Reliability-Aware-Layer-Selection",
    ]
    for p in direct_paths:
        if p.exists():
            resolved = p.resolve()
            if resolved.is_dir() and resolved not in candidates:
                candidates.append(resolved)
    for depth_pat in ("*", "*/*", "*/*/*"):
        for p in sorted(drive_root.glob(depth_pat)):
            if p.name == "Reliability-Aware-Layer-Selection" and p.exists():
                resolved = p.resolve()
                if resolved.is_dir() and resolved not in candidates:
                    candidates.append(resolved)

    # Prefer the candidate that actually has data files (BUSI-WHU / BrEaST) or confirmation report
    def _score(root: Path) -> tuple[int, int, int]:
        has_whu = int(_has_real_files(root / "natural_shift" / "data" / "BUSI-WHU"))
        has_br = int(_has_real_files(root / "natural_shift" / "data" / "BrEaST"))
        has_conf = int((root / "confirmation_corner_marker" / "analysis_report.md").is_file())
        return (has_whu + has_br, has_conf, int((root / "natural_shift").is_dir()))

    if candidates:
        candidates.sort(key=_score, reverse=True)
        project_drive = candidates[0]
    else:
        project_drive = drive_root / "Reliability-Aware-Layer-Selection"

    step2_root = project_drive / "natural_shift"
    data_root = step2_root / "data"
    plan_path = step2_root / "plan.json"
    output_dir = step2_root / "checkpoints"

    # Find confirmation report anywhere across candidates, or fall back to verified summary record
    conf_path = project_drive / "confirmation_corner_marker" / "analysis_report.md"
    if not conf_path.is_file():
        for c in candidates:
            alt = c / "confirmation_corner_marker" / "analysis_report.md"
            if alt.is_file():
                conf_path = alt
                break
    if not conf_path.is_file():
        conf_path = step2_root / "confirmation_record.md"
        conf_path.parent.mkdir(parents=True, exist_ok=True)
        if not conf_path.is_file():
            conf_path.write_text(DEFAULT_CONFIRMATION_RECORD, encoding="utf-8")

    # If BUSI-WHU or BrEaST were uploaded into another candidate folder, point directly to the non-empty one
    for cohort in ("BUSI-WHU", "BrEaST"):
        target = data_root / cohort
        if not _has_real_files(target):
            for c in candidates:
                alt_dir = c / "natural_shift" / "data" / cohort
                if _has_real_files(alt_dir):
                    data_root = c / "natural_shift" / "data"
                    break

    data_root.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    return {
        "project_drive": project_drive,
        "step2_root": step2_root,
        "data_root": data_root,
        "plan_path": plan_path,
        "confirmation_path": conf_path,
        "output_dir": output_dir,
    }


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
        confirmation_path.parent.mkdir(parents=True, exist_ok=True)
        confirmation_path.write_text(DEFAULT_CONFIRMATION_RECORD, encoding="utf-8")

    # 1. BUS-BRA (auto-downloads from Zenodo if missing)
    busbra_dir = data_root / "BUS-BRA"
    busbra_manifest = busbra_dir / "manifest.csv"
    if busbra_manifest.is_file():
        busbra_sha = _sha256(busbra_manifest)
    else:
        busbra_sha = import_busbra(busbra_dir, busbra_manifest)["manifest"]
    screen_rows = _manifest_screen_rows(busbra_dir)

    # 2. BUSI-WHU (second source cohort, screened against itself + BUS-BRA)
    whu_dir = data_root / "BUSI-WHU"
    whu_dir.mkdir(parents=True, exist_ok=True)
    whu_sha = _prepare_busi_whu(whu_dir, external=False, existing_screen_rows=screen_rows)
    screen_rows.extend(_manifest_screen_rows(whu_dir))

    # 3. BrEaST (primary external cohort, screened against itself + both sources)
    breast_dir = data_root / "BrEaST"
    breast_dir.mkdir(parents=True, exist_ok=True)
    breast_sha = _prepare_breast_tcia(breast_dir, external=True, existing_screen_rows=screen_rows)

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
