"""Verify a private Google Drive destination before a Colab run."""

from hashlib import sha256
from io import BytesIO
from secrets import token_bytes
from uuid import uuid4


def verify_drive_destination(service, folder_id: str, required_bytes: int) -> dict:
    """Upload and fetch a probe through Drive and return its verified details."""
    from googleapiclient.http import MediaIoBaseUpload

    if not folder_id.strip() or required_bytes < 1:
        raise ValueError("Enter a Drive folder ID and a positive storage budget in bytes.")

    account = service.about().get(fields="user,storageQuota").execute()
    if not account.get("user", {}).get("emailAddress"):
        raise RuntimeError("Drive did not confirm the signed-in account.")

    quota = account.get("storageQuota", {})
    if "limit" not in quota or "usage" not in quota:
        raise RuntimeError("Drive did not provide a measurable storage quota.")
    available = int(quota["limit"]) - int(quota["usage"])
    if available < required_bytes:
        raise RuntimeError(f"Drive has {available:,} bytes free, below the requested budget.")

    files = service.files()
    folder = files.get(
        fileId=folder_id,
        fields="mimeType,shared,trashed,driveId,capabilities(canAddChildren),permissions(type)",
        supportsAllDrives=True,
    ).execute()
    if (
        folder.get("mimeType") != "application/vnd.google-apps.folder"
        or folder.get("trashed") is not False
        or folder.get("driveId")
        or folder.get("capabilities", {}).get("canAddChildren") is not True
    ):
        raise RuntimeError("Choose a writable folder in My Drive.")

    permissions = folder.get("permissions") or []
    if folder.get("shared") is not False and not permissions:
        raise RuntimeError("Drive did not return enough information to verify folder access.")
    if any(permission.get("type") != "user" for permission in permissions):
        raise RuntimeError("Choose a folder with access restricted to authorized named accounts.")

    payload = token_bytes(4096)
    digest = sha256(payload).hexdigest()
    probe_name = f"preflight-{uuid4().hex}.bin"
    uploaded = files.create(
        body={"name": probe_name, "parents": [folder_id]},
        media_body=MediaIoBaseUpload(BytesIO(payload), mimetype="application/octet-stream"),
        fields="id,size",
    ).execute()
    readback = files.get_media(fileId=uploaded["id"]).execute()
    if int(uploaded.get("size", -1)) != len(payload) or sha256(readback).hexdigest() != digest:
        raise RuntimeError("Drive returned a probe with an unexpected size or SHA-256.")

    return {"probe_name": probe_name, "sha256": digest, "available_bytes_at_check": available}
