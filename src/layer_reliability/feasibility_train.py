"""Development-only, frozen DINOv2 linear-head feasibility training.

This module deliberately does not implement cue construction, LoRA, or
checkpoint uploads.  The caller owns data preparation and durable boundary
handling through ``save_boundary``.
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping


DEFAULT_CONFIG = {
    "seed": 11,
    "epochs": 3,
    "batch_size": 16,
    "learning_rate": 1e-3,
    "model_id": "facebook/dinov2-small",
    "model_revision": None,
    "require_cuda": True,
}


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, default=_json_default) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    import numpy as np
    import torch

    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except (AttributeError, RuntimeError):
        pass


def _validate_samples(samples: Iterable[Any], name: str) -> list[Any]:
    samples = list(samples)
    if len(samples) < 2:
        raise ValueError(f"{name} must contain at least two samples.")
    labels = {int(sample.label) for sample in samples}
    if labels != {0, 1}:
        raise ValueError(f"{name} must contain both binary classes 0 and 1; got {sorted(labels)}.")
    for sample in samples:
        if int(sample.label) not in (0, 1):
            raise ValueError(f"{name} labels must be binary.")
        for field in ("path", "patient_id", "lesion_id"):
            if not hasattr(sample, field):
                raise TypeError(f"{name} samples must expose .{field}.")
    return samples


def _config(config: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(DEFAULT_CONFIG)
    result.update(dict(config))
    if not isinstance(result["seed"], int) or isinstance(result["seed"], bool):
        raise ValueError("seed must be one integer seed.")
    if result["epochs"] < 1 or result["epochs"] > 10:
        raise ValueError("epochs must be between 1 and 10 for the bounded feasibility run.")
    if result["batch_size"] < 1 or result["learning_rate"] <= 0:
        raise ValueError("batch_size must be positive and learning_rate must be positive.")
    if not result["model_id"] or not result["model_revision"]:
        raise ValueError("model_id and the caller-verified model_revision are required.")
    return result


def _binary_metrics(labels: list[int], logits: list[float], train_prevalence: float) -> dict[str, float | None]:
    if len(labels) != len(logits) or not labels:
        raise ValueError("Cannot score an empty or mismatched prediction set.")
    if not all(math.isfinite(logit) for logit in logits):
        raise RuntimeError("Development logits contain a non-finite value.")
    log_loss = sum(
        max(logit, 0.0) - label * logit + math.log1p(math.exp(-abs(logit)))
        for label, logit in zip(labels, logits)
    ) / len(labels)
    positives = [x for x, y in zip(logits, labels) if y == 1]
    negatives = [x for x, y in zip(logits, labels) if y == 0]
    auc = None
    if positives and negatives:
        wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in positives for n in negatives)
        auc = wins / (len(positives) * len(negatives))
    development_prevalence = sum(labels) / len(labels)
    baseline = -(
        development_prevalence * math.log(train_prevalence)
        + (1 - development_prevalence) * math.log1p(-train_prevalence)
    )
    return {
        "auroc": auc, "log_loss": log_loss, "prevalence": development_prevalence,
        "training_prevalence": train_prevalence, "prevalence_log_loss": baseline, "n": len(labels),
    }


def _group_dev(samples: list[Any], logits: list[float]) -> tuple[list[dict[str, Any]], list[int], list[float]]:
    grouped: OrderedDict[tuple[str, str], dict[str, Any]] = OrderedDict()
    for sample, logit in zip(samples, logits):
        key = (str(sample.patient_id), str(sample.lesion_id))
        record = grouped.setdefault(key, {"patient_id": key[0], "lesion_id": key[1], "label": int(sample.label), "logits": [], "paths": []})
        if record["label"] != int(sample.label):
            raise ValueError(f"Conflicting labels for lesion {key!r}.")
        record["logits"].append(float(logit))
        record["paths"].append(Path(sample.path).name)
    rows = []
    for record in grouped.values():
        mean_logit = sum(record["logits"]) / len(record["logits"])
        rows.append({"patient_id": record["patient_id"], "lesion_id": record["lesion_id"], "label": record["label"], "logit": mean_logit, "n_samples": len(record["logits"]), "paths": "|".join(record["paths"])})
    return rows, [r["label"] for r in rows], [r["logit"] for r in rows]


def _save_predictions(path: Path, rows: list[dict[str, Any]], epoch: int, selected: bool) -> None:
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "selected_model", "patient_id", "lesion_id", "label", "logit", "n_samples", "paths"])
        writer.writeheader()
        for row in rows:
            writer.writerow({"epoch": epoch, "selected_model": selected, **row})
    os.replace(temporary, path)


def train_feasibility(data: Any, config: dict, output_dir: Path, save_boundary: Callable[[int, Path], None]) -> dict:
    """Train one bounded head-only smoke model and evaluate dev lesions.

    ``save_boundary`` is called only after all files for an epoch have been
    written.  It must raise on an unsuccessful durable save.
    """
    import numpy as np
    import torch
    import transformers
    from PIL import Image, ImageOps, __version__ as pillow_version
    from transformers import AutoImageProcessor, AutoModel

    cfg = _config(config)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _seed_everything(cfg["seed"])
    if cfg["require_cuda"] and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by this feasibility configuration, but is unavailable.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_samples = _validate_samples(data.train, "data.train")
    dev_samples = _validate_samples(data.development, "data.development")
    if len({(str(x.patient_id), str(x.lesion_id)) for x in dev_samples}) < 2:
        raise ValueError("data.development must contain at least two lesions.")

    revision = cfg["model_revision"]
    started_loading = time.perf_counter()
    processor = AutoImageProcessor.from_pretrained(cfg["model_id"], revision=revision)
    encoder = AutoModel.from_pretrained(cfg["model_id"], revision=revision).to(device).eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    model_load_seconds = time.perf_counter() - started_loading

    provenance = {
        "config": cfg, "archive_sha256": data.archive_sha256, "split_sha256": data.split_sha256,
        "input": "unmarked full-frame RGB, aspect-preserving resize and pad to 224x224",
        "encoder": "frozen", "head": "binary linear", "lesion_aggregation": "mean logits",
        "versions": {"python": sys.version, "torch": torch.__version__, "transformers": transformers.__version__, "pillow": pillow_version},
        "device": str(device), "gpu_model": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }
    _write_json(output_dir / "provenance.json", provenance)

    def extract(samples: list[Any]) -> tuple[torch.Tensor, float]:
        started = time.perf_counter()
        chunks = []
        with torch.inference_mode():
            for offset in range(0, len(samples), int(cfg["batch_size"])):
                batch = samples[offset : offset + int(cfg["batch_size"])]
                images = []
                for sample in batch:
                    with Image.open(sample.path) as image:
                        images.append(ImageOps.pad(image.convert("RGB"), (224, 224), Image.Resampling.BILINEAR))
                inputs = processor(images=images, do_resize=False, do_center_crop=False, return_tensors="pt")
                inputs = {key: value.to(device) for key, value in inputs.items()}
                outputs = encoder(**inputs)
                features = getattr(outputs, "pooler_output", None)
                if features is None:
                    features = outputs.last_hidden_state[:, 0]
                chunks.append(features.float().cpu())
        return torch.cat(chunks), time.perf_counter() - started

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    train_features, train_seconds = extract(train_samples)
    dev_features, dev_seconds = extract(dev_samples)
    train_lesions = {}
    for index, sample in enumerate(train_samples):
        train_lesions.setdefault((sample.patient_id, sample.lesion_id), []).append(index)
    train_y = torch.tensor([train_samples[indices[0]].label for indices in train_lesions.values()], dtype=torch.float32)
    train_features = torch.stack([train_features[indices].mean(dim=0) for indices in train_lesions.values()])
    train_prevalence = float(train_y.mean())
    feature_dim = int(train_features.shape[1])
    head = torch.nn.Linear(feature_dim, 1).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=float(cfg["learning_rate"]))
    criterion = torch.nn.BCEWithLogitsLoss()
    history: list[dict[str, Any]] = []
    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    training_seconds = 0.0

    for epoch in range(1, int(cfg["epochs"]) + 1):
        started_epoch = time.perf_counter()
        head.train()
        order = torch.randperm(len(train_y), generator=torch.Generator().manual_seed(cfg["seed"] + epoch))
        epoch_loss = 0.0
        for offset in range(0, len(train_y), int(cfg["batch_size"])):
            indices = order[offset : offset + int(cfg["batch_size"])]
            features = train_features[indices].to(device)
            labels = train_y[indices].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(head(features).squeeze(1), labels)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach().cpu()) * len(indices)
        training_seconds += time.perf_counter() - started_epoch
        head.eval()
        with torch.inference_mode():
            dev_logits = head(dev_features.to(device)).squeeze(1).cpu().tolist()
        rows, lesion_labels, lesion_logits = _group_dev(dev_samples, dev_logits)
        metrics = _binary_metrics(lesion_labels, lesion_logits, train_prevalence)
        metrics["epoch"] = epoch
        metrics["train_loss"] = epoch_loss / len(train_y)
        history.append(metrics)
        is_selected = float(metrics["log_loss"]) < best_loss
        if is_selected:
            best_loss = float(metrics["log_loss"])
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
        torch.save({"epoch": epoch, "model": (best_state if best_state is not None else head.state_dict()), "best_epoch": best_epoch, "config": cfg}, output_dir / "selected_model.pt")
        torch.save({
            "epoch": epoch, "model": head.state_dict(), "optimizer": optimizer.state_dict(),
            "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None},
            "best_model": best_state, "best_epoch": best_epoch, "best_log_loss": best_loss,
            "next_sampler_seed": cfg["seed"] + epoch + 1, "config": cfg,
        }, output_dir / "recovery.pt")
        _save_predictions(output_dir / "predictions.csv", rows, epoch, is_selected)
        _write_json(output_dir / "history.json", history)
        if epoch < int(cfg["epochs"]):
            save_boundary(epoch, output_dir)

    if best_state is None:
        raise RuntimeError("No selected model state was produced.")
    head.load_state_dict(best_state)
    head.eval()
    with torch.inference_mode():
        selected_dev_logits = head(dev_features.to(device)).squeeze(1).cpu().tolist()
    final_rows, final_labels, final_logits = _group_dev(dev_samples, selected_dev_logits)
    _save_predictions(output_dir / "predictions.csv", final_rows, best_epoch, True)
    final_metrics = _binary_metrics(final_labels, final_logits, train_prevalence)
    gate_met = (
        final_metrics["auroc"] is not None
        and final_metrics["auroc"] >= cfg["minimum_development_auroc"]
        and final_metrics["log_loss"] < final_metrics["prevalence_log_loss"]
    )
    summary = {
        "status": "completed", "scope": "development_only_smoke", "clean_model_gate_met": gate_met,
        "best_epoch": best_epoch, "metrics": final_metrics, "history": history,
        "model_load_seconds": model_load_seconds, "training_seconds": training_seconds,
        "feature_extraction_seconds": {"train": train_seconds, "development": dev_seconds},
        "device": str(device), "gpu_model": provenance["gpu_model"],
        "peak_memory_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "peak_memory_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
        "checks": {"train_images": len(train_samples), "train_lesions": len(train_lesions),
                   "development_images": len(dev_samples), "development_lesions": len(final_rows)},
    }
    _write_json(output_dir / "summary.json", summary)
    save_boundary(int(cfg["epochs"]), output_dir)
    return summary
