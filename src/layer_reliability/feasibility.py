"""Run the unmarked BUS-BRA feasibility check after verifying private storage."""

import argparse
import json
import os
import re
import shutil
import subprocess
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from .drive_checkpoints import create_run_folder, file_fingerprint, save_epoch
from .drive_preflight import verify_drive_destination


def _write_json(path: Path, value: dict):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _fingerprint(path: Path):
    with path.open("rb") as stream:
        return file_fingerprint(stream)["sha256"]


def _progress(**payload):
    print("::orx:: " + json.dumps(payload, allow_nan=False), flush=True)


def run_feasibility(config_path: Path, cache_dir: Path, output_root: Path,
                    drive_folder_id: str, source_commit: str, service) -> dict:
    from .busbra import prepare_busbra
    from .feasibility_train import train_feasibility

    if not re.fullmatch(r"[a-fA-F0-9]{40}", source_commit):
        raise ValueError("Record the full Git commit SHA of the source snapshot before training.")
    with config_path.open("rb") as stream:
        config = tomllib.load(stream)
    if not re.fullmatch(r"[a-fA-F0-9]{40}", config["model_revision"]):
        raise ValueError("Use a pinned 40-character model revision.")

    _progress(plan=[
        "install", "drive_preflight", "data_audit", "feature_extraction",
        {"phase": "train_and_save", "of": config["epochs"], "unit": "epochs"}, "finalize",
    ])
    _progress(phase="drive_preflight")
    storage = verify_drive_destination(service, drive_folder_id, config["minimum_drive_bytes"])
    print(f"Drive preflight verified: {storage['probe_name']}", flush=True)

    _progress(phase="data_audit")
    data = prepare_busbra(cache_dir)
    print(json.dumps(data.audit, sort_keys=True, allow_nan=False), flush=True)

    run_id = f"bus-bra-feasibility-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    run_output = output_root / run_id
    artifacts = run_output / "current"
    artifacts.mkdir(parents=True, exist_ok=False)
    run_folder_id = create_run_folder(service, drive_folder_id, run_id)
    protocol = Path(__file__).resolve().parents[2] / "docs" / "pilot-protocol.md"
    identity = {
        "run_id": run_id,
        "source_commit": source_commit.lower(),
        "protocol_sha256": _fingerprint(protocol),
        "config_sha256": _fingerprint(config_path),
        "archive_sha256": data.archive_sha256,
        "split_sha256": data.split_sha256,
    }
    shutil.copyfile(config_path, artifacts / "feasibility.toml")
    _write_json(artifacts / "run_identity.json", identity)
    _write_json(artifacts / "data_audit.json", data.audit)

    def save_boundary(epoch: int, directory: Path):
        if epoch == 1:
            _progress(phase="train_and_save", step=0, of=config["epochs"], unit="epochs")
        required = {
            "feasibility.toml", "run_identity.json", "data_audit.json", "selected_model.pt",
            "recovery.pt", "history.json", "predictions.csv", "provenance.json",
        }
        if epoch == config["epochs"]:
            required.add("summary.json")
        receipt = save_epoch(service, run_folder_id, epoch, directory, run_output / "receipts", identity, required)
        print(f"Epoch {epoch} durable save verified: {receipt['archive']['sha256']}", flush=True)
        metric_history = json.loads((directory / "history.json").read_text(encoding="utf-8"))
        measures = {name: metric_history[-1][name] for name in ("auroc", "log_loss", "train_loss")}
        _progress(step=epoch, of=config["epochs"], unit="epochs", m=measures)

    _progress(phase="feature_extraction")
    result = train_feasibility(data, config, artifacts, save_boundary)
    _progress(phase="finalize", m={
        "selected_auroc": result["metrics"]["auroc"],
        "selected_log_loss": result["metrics"]["log_loss"],
        "feature_seconds": sum(result["feature_extraction_seconds"].values()),
        "peak_gpu_memory": result["peak_memory_reserved_bytes"],
    })
    completion = {"run_id": run_id, "drive_folder_id": run_folder_id, "result": result}
    print(json.dumps(completion, sort_keys=True, allow_nan=False), flush=True)
    return completion


def _working_commit() -> str:
    process = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD"], check=False, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    return process.stdout.strip() if process.returncode == 0 else ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/feasibility.toml"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    parser.add_argument("--output-root", type=Path, default=Path("runs"))
    parser.add_argument("--drive-folder-id", default=os.environ.get("COLAB_DRIVE_FOLDER_ID", ""))
    parser.add_argument("--source-commit", default=os.environ.get("STUDY_SOURCE_COMMIT", ""))
    args = parser.parse_args()
    if not args.drive_folder_id:
        parser.error("Supply --drive-folder-id or COLAB_DRIVE_FOLDER_ID for the restricted Drive folder.")
    source_commit = args.source_commit or _working_commit()

    from googleapiclient.discovery import build

    run_feasibility(args.config, args.cache_dir, args.output_root, args.drive_folder_id,
                    source_commit, build("drive", "v3"))


if __name__ == "__main__":
    main()
