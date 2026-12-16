"""Preserve immutable epoch snapshots and verify every byte in Drive."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from uuid import uuid4
from zipfile import ZipFile


def file_fingerprint(stream):
    digest = hashlib.sha256()
    size = 0
    while block := stream.read(1024 * 1024):
        digest.update(block)
        size += len(block)
    return {"bytes": size, "sha256": digest.hexdigest()}


def create_run_folder(service, parent_id: str, run_id: str) -> str:
    folder = service.files().create(
        body={"name": run_id, "mimeType": "application/vnd.google-apps.folder", "parents": [parent_id]},
        fields="id,parents",
    ).execute()
    if folder.get("parents") != [parent_id] or not folder.get("id"):
        raise RuntimeError("Drive did not confirm the run folder's location.")
    return folder["id"]


def _upload_verified(service, parent_id: str, path: Path, mime: str):
    from googleapiclient.http import MediaFileUpload, MediaIoBaseDownload

    with path.open("rb") as stream:
        expected = file_fingerprint(stream)
    if expected["bytes"] < 1:
        raise RuntimeError(f"Cannot verify an empty artifact: {path.name}")

    files = service.files()
    response = files.create(
        body={"name": path.name, "parents": [parent_id]},
        media_body=MediaFileUpload(str(path), mimetype=mime, resumable=True),
        fields="id,size,parents",
    ).execute(num_retries=3)
    if int(response.get("size", -1)) != expected["bytes"] or response.get("parents") != [parent_id]:
        raise RuntimeError(f"Drive returned a different artifact size or location: {path.name}")

    with TemporaryFile() as readback:
        download = MediaIoBaseDownload(readback, files.get_media(fileId=response["id"]))
        done = False
        while not done:
            _, done = download.next_chunk(num_retries=3)
        readback.seek(0)
        if file_fingerprint(readback) != expected:
            raise RuntimeError(f"Drive readback failed size or SHA-256 verification: {path.name}")
    return {"drive_file_id": response["id"], "name": path.name, **expected}


def save_epoch(service, run_folder_id: str, epoch: int, artifacts: Path,
               receipts: Path, identity: dict, required: set[str]) -> dict:
    """Pack one epoch, verify the remote archive, then publish its run-specific receipt."""
    missing = sorted(name for name in required if not (artifacts / name).is_file())
    if missing:
        raise RuntimeError(f"Incomplete epoch {epoch} outputs: {', '.join(missing)}")

    manifest = {"identity": identity, "epoch": epoch, "files": {}}
    for name in sorted(required):
        with (artifacts / name).open("rb") as stream:
            entry = file_fingerprint(stream)
        if not entry["bytes"]:
            raise RuntimeError(f"Required artifact is empty: {name}")
        manifest["files"][name] = entry

    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    snapshot_id = f"epoch-{epoch:04d}-{uuid4().hex}"
    with TemporaryDirectory(prefix="checkpoint-verify-") as staging:
        archive_path = Path(staging) / f"{snapshot_id}.zip"
        with ZipFile(archive_path, "x") as archive:
            for name in sorted(required):
                archive.write(artifacts / name, arcname=name)
            archive.writestr("manifest.json", manifest_bytes)
        with ZipFile(archive_path) as archive:
            for name, expected in manifest["files"].items():
                with archive.open(name) as stream:
                    if file_fingerprint(stream) != expected:
                        raise RuntimeError(f"Artifact changed while the epoch was being archived: {name}")

        stored_archive = _upload_verified(service, run_folder_id, archive_path, "application/zip")
        receipt = {
            "identity": identity,
            "epoch": epoch,
            "drive_folder_id": run_folder_id,
            "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "archive": stored_archive,
            "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        receipt_path = Path(staging) / f"{snapshot_id}-receipt.json"
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        verified_receipt = _upload_verified(service, run_folder_id, receipt_path, "application/json")

    receipts.mkdir(parents=True, exist_ok=True)
    with (receipts / receipt_path.name).open("x", encoding="utf-8") as stream:
        json.dump({**receipt, "durable_receipt": verified_receipt}, stream, indent=2)
        stream.write("\n")
    return receipt
