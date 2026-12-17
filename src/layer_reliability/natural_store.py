"""Immutable, read-back verified boundaries for local and private Drive runs."""

import hashlib
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from zipfile import ZipFile

from .drive_checkpoints import file_fingerprint, save_epoch
from .drive_preflight import verify_drive_destination


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")


def fingerprint(path):
    with path.open("rb") as stream:
        return file_fingerprint(stream)


def verify_files(folder, entries, required):
    if set(entries) != set(required):
        raise ValueError("Unexpected checkpoint contents")
    for name, expected in entries.items():
        if Path(name).name != name or not expected["bytes"] or fingerprint(folder / name) != expected:
            raise ValueError(f"Damaged checkpoint file: {name}")


class Store:
    """Use a dedicated Drive folder per study. Only completed receipts count."""

    def __init__(self, root, identity, service=None, folder=None):
        self.identity = identity
        self.root = root / identity["run_id"]
        self.root.mkdir(parents=True, exist_ok=True)
        self.service = service
        self.folder = folder
        self.index = {}
        if service is None:
            on_colab = "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ
            on_mounted_drive = str(self.root.resolve()).startswith("/content/drive/")
            if folder or (on_colab and not on_mounted_drive):
                raise RuntimeError("Colab requires a private Drive destination")
            for file in self.root.glob("*/*/receipt.json"):
                if file.parent.parent.name != "pending":
                    self._register(json.loads(file.read_text(encoding="utf-8")), file.parent)
        else:
            self._load_drive_index()

    def _register(self, receipt, path=None):
        identity = dict(receipt["identity"])
        slot = identity.pop("slot")
        if identity != self.identity or receipt.get("drive_folder_id") != self.folder:
            raise ValueError("Run, input, protocol, source or destination mismatch")
        key = (slot, receipt["epoch"])
        if key in self.index:
            raise ValueError("Conflicting receipts for the same boundary")
        self.index[key] = receipt, path

    def _load_drive_index(self):
        files = self.service.files()
        token = None
        while True:
            page = files.list(q=f"'{self.folder}' in parents and trashed=false",
                              fields="incompleteSearch,nextPageToken,files(id,name,md5Checksum)", pageSize=1000,
                              pageToken=token).execute()
            if page.get("incompleteSearch"):
                raise RuntimeError("Incomplete checkpoint listing")
            for item in page.get("files", []):
                if not item["name"].endswith("-receipt.json"):
                    continue
                raw = files.get_media(fileId=item["id"]).execute(num_retries=3)
                if hashlib.md5(raw).hexdigest() != item["md5Checksum"]:
                    raise ValueError("Drive receipt checksum mismatch")
                self._register(json.loads(raw))
            token = page.get("nextPageToken")
            if not token:
                break

    def latest(self, slot):
        return max((epoch for name, epoch in self.index if name == slot), default=0)

    def restore(self, slot, epoch, required):
        receipt, path = self.index[slot, epoch]
        if path is None:
            path = self._download(receipt, required)
            self.index[slot, epoch] = receipt, path
        manifest = path / "manifest.json"
        if fingerprint(manifest)["sha256"] != receipt["manifest_sha256"]:
            raise ValueError("Manifest checksum mismatch")
        data = json.loads(manifest.read_bytes())
        if data["identity"] != dict(self.identity, slot=slot) or data["epoch"] != epoch:
            raise ValueError("Checkpoint identity mismatch")
        verify_files(path, data["files"], required)
        return path

    def _download(self, receipt, required):
        from googleapiclient.http import MediaIoBaseDownload

        folder = self.root / "restored" / uuid4().hex
        folder.mkdir(parents=True)
        meta = receipt["archive"]
        with TemporaryDirectory(dir=self.root) as temp:
            path = Path(temp) / "snapshot.zip"
            with path.open("wb") as output:
                request = self.service.files().get_media(fileId=meta["drive_file_id"])
                download = MediaIoBaseDownload(output, request)
                done = False
                while not done:
                    _, done = download.next_chunk(num_retries=3)
            if fingerprint(path) != {k: meta[k] for k in ("bytes", "sha256")}:
                raise ValueError("Drive archive checksum mismatch")
            with ZipFile(path) as archive:
                if sorted(archive.namelist()) != sorted(set(required) | {"manifest.json"}):
                    raise ValueError("Unexpected archive members")
                for name in archive.namelist():
                    if Path(name).name != name:
                        raise ValueError("Invalid archive path")
                    with archive.open(name) as src, (folder / name).open("xb") as dst:
                        shutil.copyfileobj(src, dst)
        return folder

    def save(self, slot, epoch, staging, required):
        if self.latest(slot) >= epoch:
            raise ValueError("Refusing to overwrite a completed boundary")
        identity = dict(self.identity, slot=slot)
        entries = {name: fingerprint(staging / name) for name in required}
        verify_files(staging, entries, required)
        if self.service is not None:
            receipt = save_epoch(self.service, self.folder, epoch, staging,
                                 self.root / "drive-receipts", identity, required)
            self._register(receipt)
            # save_epoch verified each archive member and read the uploaded bytes back.
            return receipt["manifest_sha256"]

        final = self.root / slot / f"{epoch:04d}"
        final.parent.mkdir(parents=True, exist_ok=True)
        manifest = {"identity": identity, "epoch": epoch, "files": entries}
        write_json(staging / "manifest.json", manifest)
        receipt = {"identity": identity, "epoch": epoch,
                   "manifest_sha256": fingerprint(staging / "manifest.json")["sha256"]}
        write_json(staging / "receipt.json", receipt)
        staging.rename(final)
        self._register(receipt, final)
        self.restore(slot, epoch, required)
        return receipt["manifest_sha256"]

    def stage(self):
        path = self.root / "pending" / uuid4().hex
        path.mkdir(parents=True)
        return path

def drive_service(folder):
    import google.auth
    from googleapiclient.discovery import build

    if not folder or not all(c.isalnum() or c in "-_" for c in folder):
        raise ValueError("Supply a private Drive folder ID")
    credentials, _ = google.auth.default()
    service = build("drive", "v3", credentials=credentials, cache_discovery=False)
    verify_drive_destination(service, folder, 1)
    if service.files().get(fileId=folder, fields="shared").execute().get("shared") is not False:
        raise ValueError("Use a dedicated, unshared My Drive folder")
    return service
