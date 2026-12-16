"""Paired cue pilot trainer and local Gate 1 feasibility runner.

Implements:
1. ``run_local_feasibility``: Gate 1 unmarked frozen-encoder check + cue visibility
   verification without requiring Google Drive API credentials.
2. ``run_pilot_study``: The 24-fit paired cue pilot (4 LoRA arms x 2 regimes x 3 seeds),
   source-only temperature calibration on the patient-disjoint calibration split, and
   aligned/reversed/randomized/unmarked evaluation on the patient-disjoint pilot split.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
import tomllib
from collections import OrderedDict
from pathlib import Path
from typing import Any, Sequence

from .busbra import ImageRecord, prepare_busbra, prepare_busbra_confirmation, prepare_busbra_pilot
from .calibration import binary_metrics, fit_temperature
from .cues import apply_cue, assign_patient_cues, preprocess_image, verify_cue_visibility


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _seed_everything(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except (AttributeError, RuntimeError):
        pass


def _group_lesion_logits(
    records: Sequence[ImageRecord],
    logits: Sequence[float],
) -> tuple[list[dict[str, Any]], list[int], list[float]]:
    grouped: OrderedDict[tuple[str, str], dict[str, Any]] = OrderedDict()
    for rec, logit in zip(records, logits):
        key = (str(rec.patient_id), str(rec.lesion_id))
        entry = grouped.setdefault(
            key,
            {"patient_id": key[0], "lesion_id": key[1], "label": int(rec.label), "logits": []},
        )
        entry["logits"].append(float(logit))
    rows = []
    for entry in grouped.values():
        mean_logit = sum(entry["logits"]) / len(entry["logits"])
        rows.append({
            "patient_id": entry["patient_id"],
            "lesion_id": entry["lesion_id"],
            "label": entry["label"],
            "logit": mean_logit,
            "n_views": len(entry["logits"]),
        })
    return rows, [r["label"] for r in rows], [r["logit"] for r in rows]


def _build_tensor_cache(
    records: Sequence[ImageRecord],
    cue_map: dict[str, int | None],
    processor: Any,
    border_px: int,
    cue_family: str = "border",
    marker_px: int = 24,
) -> "tuple[Any, Any]":
    """Preprocess images with assigned cues into a single CPU tensor + labels tensor."""
    import torch

    images = []
    labels = []
    for rec in records:
        base = preprocess_image(rec.path)
        cue = cue_map[str(rec.patient_id)]
        img = apply_cue(base, cue, cue_family=cue_family, border_px=border_px, marker_px=marker_px)
        images.append(img)
        labels.append(int(rec.label))
    inputs = processor(images=images, do_resize=False, do_center_crop=False, return_tensors="pt")
    return inputs["pixel_values"], torch.tensor(labels, dtype=torch.float32)


def _predict_logits(model: Any, pixel_values: Any, batch_size: int, device: Any) -> list[float]:
    import torch

    model.eval()
    preds: list[float] = []
    with torch.inference_mode():
        for offset in range(0, len(pixel_values), batch_size):
            batch = pixel_values[offset : offset + batch_size].to(device, non_blocking=True)
            logits = model(batch)
            preds.extend(logits.float().cpu().tolist())
    return preds


def run_local_feasibility(
    config_path: Path = Path("configs/feasibility.toml"),
    cache_dir: Path = Path("data/cache"),
    output_dir: Path = Path("runs/feasibility"),
) -> dict[str, Any]:
    """Run Gate 1 unmarked feasibility check + cue visibility check locally (no Drive API)."""
    from .feasibility_train import train_feasibility

    with config_path.open("rb") as stream:
        cfg = tomllib.load(stream)
    data = prepare_busbra(cache_dir)
    cue_check = verify_cue_visibility(data.development, max_samples=16)

    def _local_boundary(epoch: int, directory: Path) -> None:
        print(f"  [Gate 1] Epoch {epoch} saved locally to {directory}", flush=True)

    summary = train_feasibility(data, cfg, output_dir, _local_boundary)
    summary["cue_visibility_check"] = cue_check
    _write_json(output_dir / "summary.json", summary)
    return summary


def train_single_fit(
    data: Any,
    cfg: dict[str, Any],
    arm: str,
    regime: str,
    seed: int,
    output_dir: Path,
    processor: Any,
    device: Any,
    eval_tensors: dict[str, Any],
) -> dict[str, Any]:
    """Train one (arm, regime, seed) fit, calibrate on calibration split, evaluate on pilot split."""
    import torch
    from transformers import AutoModel

    from .lora import DINOv2BinaryClassifier, count_trainable_parameters, inject_dinov2_lora

    fit_dir = output_dir / f"{arm}_{regime}_seed{seed}"
    fit_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    _seed_everything(seed)
    backbone_cfg = cfg["backbone"]
    train_cfg = cfg["training"]
    cue_cfg = cfg["cue"]
    placement_cfg = cfg["placements"][arm]
    cue_family = str(cue_cfg.get("cue_family", "border"))
    border_px = int(cue_cfg.get("border_px", 8))
    marker_px = int(cue_cfg.get("marker_px", 24))
    batch_size = int(train_cfg["batch_size"])
    epochs = int(train_cfg["epochs"])
    eval_records = getattr(data, "confirmation", None) if cfg.get("data", {}).get("eval_split") == "confirmation" else data.pilot

    # Load fresh pretrained encoder and inject matched-budget LoRA + seeded linear head.
    encoder = AutoModel.from_pretrained(
        backbone_cfg["model_id"],
        revision=backbone_cfg["model_revision"],
    )
    adapted_projections = inject_dinov2_lora(
        encoder,
        blocks=placement_cfg["blocks"],
        rank=int(placement_cfg["rank"]),
        scaling=float(train_cfg["lora_scaling"]),
        target_projections=train_cfg["target_projections"],
    )
    hidden_size = int(encoder.config.hidden_size)
    # Seed head initialization identically across all arms and regimes for a given seed.
    _seed_everything(seed + 1000)
    head = torch.nn.Linear(hidden_size, 1)
    model = DINOv2BinaryClassifier(encoder, head).to(device)
    param_counts = count_trainable_parameters(model)

    # Build training and development tensors with patient-level regime cues.
    train_cues = assign_patient_cues(
        data.train, regime=regime, alignment=float(cue_cfg["correlated_alignment"]), seed=seed,
    )
    dev_cues = assign_patient_cues(
        data.development, regime=regime, alignment=float(cue_cfg["correlated_alignment"]), seed=seed + 17,
    )
    train_x, train_y = _build_tensor_cache(
        data.train, train_cues, processor, border_px, cue_family=cue_family, marker_px=marker_px,
    )
    dev_x, _ = _build_tensor_cache(
        data.development, dev_cues, processor, border_px, cue_family=cue_family, marker_px=marker_px,
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    steps_per_epoch = (len(train_x) + batch_size - 1) // batch_size
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs * steps_per_epoch),
    )
    criterion = torch.nn.BCEWithLogitsLoss()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    history: list[dict[str, Any]] = []
    best_dev_loss = float("inf")
    best_epoch = 0
    best_trainable_state: dict[str, Any] = {}

    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(train_x), generator=torch.Generator().manual_seed(seed * 100 + epoch))
        running_loss = 0.0
        for offset in range(0, len(train_x), batch_size):
            idx = order[offset : offset + batch_size]
            xb = train_x[idx].to(device, non_blocking=True)
            yb = train_y[idx].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.detach().cpu()) * len(idx)

        dev_logits = _predict_logits(model, dev_x, batch_size, device)
        _, dev_labels, dev_lesion_logits = _group_lesion_logits(data.development, dev_logits)
        dev_metrics = binary_metrics(dev_labels, dev_lesion_logits, temperature=1.0)
        epoch_record = {
            "epoch": epoch,
            "train_loss": running_loss / len(train_x),
            "dev_nll": dev_metrics["nll"],
            "dev_auroc": dev_metrics["auroc"],
        }
        history.append(epoch_record)

        if float(dev_metrics["nll"]) < best_dev_loss:
            best_dev_loss = float(dev_metrics["nll"])
            best_epoch = epoch
            best_trainable_state = {
                name: param.detach().cpu().clone()
                for name, param in model.named_parameters()
                if param.requires_grad
            }

    # Restore best checkpoint (selected strictly by development log loss).
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in best_trainable_state:
                param.copy_(best_trainable_state[name].to(device))

    torch.save(
        {
            "arm": arm,
            "regime": regime,
            "seed": seed,
            "best_epoch": best_epoch,
            "trainable_state": best_trainable_state,
            "param_counts": param_counts,
        },
        fit_dir / "best_adapter.pt",
    )

    # Source-only temperature scaling on patient-disjoint calibration split (fixed 50/50 cue mixture).
    cal_logits = _predict_logits(model, eval_tensors["calibration"], batch_size, device)
    _, cal_labels, cal_lesion_logits = _group_lesion_logits(data.calibration, cal_logits)
    temperature = fit_temperature(cal_labels, cal_lesion_logits)
    cal_before = binary_metrics(cal_labels, cal_lesion_logits, temperature=1.0)
    cal_after = binary_metrics(cal_labels, cal_lesion_logits, temperature=temperature)

    # Evaluate on patient-disjoint held-out split across all 4 cue conditions.
    pilot_metrics: dict[str, Any] = {}
    prediction_rows: list[dict[str, Any]] = []
    for cond in ("aligned", "reversed", "randomized", "unmarked"):
        raw_view_logits = _predict_logits(model, eval_tensors[f"eval_{cond}"], batch_size, device)
        lesion_rows, lesion_labels, lesion_logits = _group_lesion_logits(eval_records, raw_view_logits)
        pilot_metrics[cond] = {
            "uncalibrated": binary_metrics(lesion_labels, lesion_logits, temperature=1.0),
            "calibrated": binary_metrics(lesion_labels, lesion_logits, temperature=temperature),
        }
        for row in lesion_rows:
            prediction_rows.append({
                "arm": arm,
                "regime": regime,
                "seed": seed,
                "condition": cond,
                "patient_id": row["patient_id"],
                "lesion_id": row["lesion_id"],
                "label": row["label"],
                "n_views": row["n_views"],
                "raw_logit": row["logit"],
                "calibrated_logit": row["logit"] / temperature,
                "temperature": temperature,
            })

    pred_path = fit_dir / "predictions.csv"
    with pred_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "arm", "regime", "seed", "condition", "patient_id", "lesion_id",
                "label", "n_views", "raw_logit", "calibrated_logit", "temperature",
            ],
        )
        writer.writeheader()
        writer.writerows(prediction_rows)

    elapsed = time.perf_counter() - started
    summary = {
        "arm": arm,
        "regime": regime,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_dev_nll": best_dev_loss,
        "adapted_projections": adapted_projections,
        "param_counts": param_counts,
        "temperature": temperature,
        "calibration_metrics": {"before": cal_before, "after": cal_after},
        "pilot_metrics": pilot_metrics,
        "history": history,
        "elapsed_seconds": elapsed,
        "peak_gpu_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
        "archive_sha256": data.archive_sha256,
        "split_sha256": data.split_sha256,
    }
    _write_json(fit_dir / "summary.json", summary)
    return summary


def run_pilot_study(
    config_path: Path = Path("configs/pilot.toml"),
    cache_dir: Path = Path("data/cache"),
    output_root: Path = Path("runs/pilot"),
    arms: Sequence[str] | None = None,
    regimes: Sequence[str] | None = None,
    seeds: Sequence[int] | None = None,
    skip_existing: bool = True,
) -> list[dict[str, Any]]:
    """Run all configured (arm, regime, seed) fits with automatic resume."""
    import torch
    from transformers import AutoImageProcessor

    with config_path.open("rb") as stream:
        cfg = tomllib.load(stream)

    selected_arms = list(arms) if arms else list(cfg["placements"].keys())
    selected_regimes = list(regimes) if regimes else list(cfg["cue"]["training_conditions"])
    selected_seeds = [int(s) for s in (seeds if seeds else cfg["training"]["seeds"])]

    eval_split = str(cfg.get("data", {}).get("eval_split", "pilot"))
    cue_family = str(cfg["cue"].get("cue_family", "border"))
    border_px = int(cfg["cue"].get("border_px", 8))
    marker_px = int(cfg["cue"].get("marker_px", 24))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Running {eval_split} study ({cue_family} cue) on {device} "
        f"({len(selected_arms)} arms x {len(selected_regimes)} regimes x {len(selected_seeds)} seeds)",
        flush=True,
    )

    if eval_split == "confirmation":
        data = prepare_busbra_confirmation(cache_dir)
        eval_records = data.confirmation
    else:
        data = prepare_busbra_pilot(cache_dir)
        eval_records = data.pilot

    processor = AutoImageProcessor.from_pretrained(
        cfg["backbone"]["model_id"],
        revision=cfg["backbone"]["model_revision"],
    )

    # Precompute fixed evaluation tensors once (shared across all 24 fits).
    cal_cues = assign_patient_cues(
        data.calibration,
        regime="correlated",
        alignment=float(cfg["cue"]["calibration_alignment"]),
        seed=999,
    )
    eval_tensors = {
        "calibration": _build_tensor_cache(data.calibration, cal_cues, processor, border_px, cue_family=cue_family, marker_px=marker_px)[0],
        "eval_aligned": _build_tensor_cache(eval_records, assign_patient_cues(eval_records, "aligned"), processor, border_px, cue_family=cue_family, marker_px=marker_px)[0],
        "eval_reversed": _build_tensor_cache(eval_records, assign_patient_cues(eval_records, "reversed"), processor, border_px, cue_family=cue_family, marker_px=marker_px)[0],
        "eval_randomized": _build_tensor_cache(eval_records, assign_patient_cues(eval_records, "randomized", float(cfg["cue"]["correlated_alignment"]), seed=2025), processor, border_px, cue_family=cue_family, marker_px=marker_px)[0],
        "eval_unmarked": _build_tensor_cache(eval_records, assign_patient_cues(eval_records, "unmarked"), processor, border_px, cue_family=cue_family, marker_px=marker_px)[0],
    }

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []
    lora_param_totals: dict[str, int] = {}

    total_fits = len(selected_arms) * len(selected_regimes) * len(selected_seeds)
    fit_idx = 0
    for seed in selected_seeds:
        for regime in selected_regimes:
            for arm in selected_arms:
                fit_idx += 1
                fit_summary_path = output_root / f"{arm}_{regime}_seed{seed}" / "summary.json"
                if skip_existing and fit_summary_path.is_file():
                    summary = json.loads(fit_summary_path.read_text(encoding="utf-8"))
                    print(f"[{fit_idx}/{total_fits}] Skipping completed fit: {arm}_{regime}_seed{seed}", flush=True)
                else:
                    print(f"[{fit_idx}/{total_fits}] Training {arm}_{regime}_seed{seed}...", flush=True)
                    summary = train_single_fit(
                        data=data,
                        cfg=cfg,
                        arm=arm,
                        regime=regime,
                        seed=seed,
                        output_dir=output_root,
                        processor=processor,
                        device=device,
                        eval_tensors=eval_tensors,
                    )
                    cal_rev = summary["pilot_metrics"]["reversed"]["calibrated"]["nll"]
                    cal_ali = summary["pilot_metrics"]["aligned"]["calibrated"]["nll"]
                    unm_auc = summary["pilot_metrics"]["unmarked"]["calibrated"]["auroc"]
                    print(
                        f"    done in {summary['elapsed_seconds']:.1f}s | T={summary['temperature']:.3f} | "
                        f"R_cal={cal_rev - cal_ali:+.4f} | unmarked AUROC={unm_auc:.3f} | "
                        f"trainable={summary['param_counts']['trainable_total']}",
                        flush=True,
                    )
                if arm in ("early", "late", "uniform"):
                    lora_param_totals[arm] = summary["param_counts"]["trainable_total"]
                summaries.append(summary)

    if len(set(lora_param_totals.values())) > 1:
        raise AssertionError(f"Matched LoRA budget violated: {lora_param_totals}")
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BUS-BRA paired cue pilot study.")
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.toml"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    parser.add_argument("--output-root", type=Path, default=Path("runs/pilot"))
    parser.add_argument("--arms", nargs="*", default=None)
    parser.add_argument("--regimes", nargs="*", default=None)
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--no-skip-existing", action="store_true")
    args = parser.parse_args()
    run_pilot_study(
        config_path=args.config,
        cache_dir=args.cache_dir,
        output_root=args.output_root,
        arms=args.arms,
        regimes=args.regimes,
        seeds=args.seeds,
        skip_existing=not args.no_skip_existing,
    )


if __name__ == "__main__":
    main()
