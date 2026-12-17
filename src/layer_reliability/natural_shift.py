"""Step 2: separate audit, source-only selection and locked external evaluation."""

import argparse
import json
import platform
import sys
import tomllib
from importlib.metadata import version
from pathlib import Path

import torch
from filelock import FileLock
from transformers import AutoImageProcessor

from .busbra import _sha256
from .drive_preflight import verify_drive_destination
from .natural_analysis import ARMS, LORA, agreement, select, summarize_external
from .natural_data import Cohorts, digest, import_busbra, make_manifest, validate_plan
from .natural_store import Store, drive_service, write_json
from .natural_train import (FIT_FILES, build_model, predict, restore_model, tensors,
                            train_fit, verify_recovery)

LOCK_FILES = {"selection.json", "protocol.json"}
RESULT_FILES = LOCK_FILES | {"external.json", "predictions.json", "audit.json"}


def protocol_for(config, plan, device):
    modules = ("natural_shift", "natural_analysis", "natural_data", "natural_store", "natural_train",
               "lora", "busbra", "calibration", "cues", "pilot_train", "drive_preflight", "drive_checkpoints")
    code = {name: _sha256(Path(__file__).with_name(name + ".py")) for name in modules}
    return {"plan": plan, "config": config, "code_sha256": code,
            "packages": {k: version(k) for k in ("torch", "transformers", "numpy", "Pillow")},
            "python": platform.python_version(), "device": device.type, "precision": "float32"}


def get_processor(config):
    model = config["backbone"]
    return AutoImageProcessor.from_pretrained(model["model_id"], revision=model["model_revision"],
                                              use_fast=False)


def train_and_lock(store, protocol, data, device):
    if store.latest("selection"):
        return read_lock(store, protocol)
    cfg = protocol["config"]
    training = cfg["training"]
    processor = get_processor(cfg)
    batch = training["batch_size"]
    training_rows = [r for site in data.splits.values() for r in site["train"]]
    train = tensors(training_rows, processor, batch)
    validation = {role: {site: tensors(splits[role], processor, batch)
                         for site, splits in data.splits.items()}
                  for role in ("calibration", "selection")}
    bank, choices, boundaries = {}, {}, {}
    for seed in training["seeds"]:
        fits = {}
        for arm in ARMS:
            fits[arm] = train_fit(store, protocol, arm, seed, train, validation, device)
            slot = f"{arm}-{seed}"
            receipt, _ = store.index[slot, training["epochs"]]
            boundaries[slot] = receipt["manifest_sha256"]
        bank[str(seed)] = fits
        choices[str(seed)] = select(fits)
    matched = [fits[a] for fits in bank.values() for a in LORA]
    lock = {"protocol_sha256": digest(protocol), "boundaries": boundaries,
            "source_audit": data.audit, "bank": bank, "choices": choices,
            "selection_agreement": agreement(choices),
            "matched_search_seconds": sum(m["train_seconds"] + m["scoring_seconds"] for m in matched),
            "total_fit_seconds": sum(m["train_seconds"] + m["scoring_seconds"]
                                     for fits in bank.values() for m in fits.values())}
    path = store.stage()
    write_json(path / "protocol.json", protocol)
    write_json(path / "selection.json", lock)
    store.save("selection", 1, path, LOCK_FILES)
    return read_lock(store, protocol)


def read_lock(store, protocol):
    if store.latest("selection") != 1:
        raise RuntimeError("A verified selection lock is required before external evaluation")
    path = store.restore("selection", 1, LOCK_FILES)
    lock = json.loads((path / "selection.json").read_bytes())
    if lock["protocol_sha256"] != digest(protocol):
        raise ValueError("Locked protocol changed")
    train = protocol["config"]["training"]
    if set(lock["choices"]) != set(map(str, train["seeds"])):
        raise ValueError("Unexpected seed set")
    for seed, choices in lock["choices"].items():
        if select(lock["bank"][seed]) != choices:
            raise ValueError("Locked policy mismatch")
        for arm in ARMS:
            slot = f"{arm}-{seed}"
            receipt, _ = store.index[slot, train["epochs"]]
            if receipt["manifest_sha256"] != lock["boundaries"][slot]:
                raise ValueError("Locked candidate changed")
    return lock


def evaluate(store, protocol, sources, device, lock_sha256):
    lock = read_lock(store, protocol)
    if not lock_sha256 or digest(lock) != lock_sha256:
        raise ValueError("Supply the exact selection digest printed by train")
    if store.latest("external"):
        output = store.restore("external", 1, RESULT_FILES)
        if digest(json.loads((output / "selection.json").read_bytes())) != lock_sha256:
            raise ValueError("External report does not match selection")
        return output
    config, plan = protocol["config"], protocol["plan"]
    training = config["training"]
    # This is the first point where any test manifest or image can be opened.
    for site, spec in plan["external"].items():
        sources.add(site, spec, external=True)
    audit = {"cohorts": sources.audit, "duplicate_screen": sources.screen()}
    processor = get_processor(config)
    predictions, results = {}, {}
    for site in sorted(plan["external"]):
        inputs = tensors(sources.splits[site]["external"], processor, training["batch_size"])
        predictions[site] = {}
        for seed, choices in lock["choices"].items():
            by_arm = {}
            for arm in sorted(set(choices.values())):
                path = store.restore(f"{arm}-{seed}", training["epochs"], FIT_FILES)
                model, _ = build_model(config, arm, int(seed), device)
                restore_model(model, path)
                temp = lock["bank"][seed][arm]["temperature"]
                rows = predict(model, inputs, training["batch_size"], device)
                for row in rows:
                    row.update(temperature=temp, calibrated_logit=row["logit"] / temp)
                by_arm[arm] = rows
                del model
            predictions[site][seed] = by_arm
        results[site] = summarize_external(predictions[site], lock["choices"], config["analysis"], plan)
    path = store.stage()
    write_json(path / "selection.json", lock)
    write_json(path / "protocol.json", protocol)
    write_json(path / "predictions.json", predictions)
    write_json(path / "external.json", results)
    write_json(path / "audit.json", audit)
    store.save("external", 1, path, RESULT_FILES)
    return store.restore("external", 1, RESULT_FILES)


def run_study(args):
    with args.config.open("rb") as stream:
        cfg = tomllib.load(stream)
    plan = json.loads(args.plan.read_bytes())
    validate_plan(plan)
    if _sha256(args.confirmation) != plan["confirmation_sha256"] or not args.confirmation.stat().st_size:
        raise ValueError("Missing or changed confirmation evidence")
    training = cfg["training"]
    seeds = training["seeds"]
    if len(set(seeds)) != 5 or len(seeds) != 5 or training["epochs"] < 1 or training["batch_size"] < 1:
        raise ValueError("Expected five paired seeds, positive epoch and batch counts")
    for arm, (first, last, rank) in {"early": (1, 4, 3), "middle": (5, 8, 3),
                                    "late": (9, 12, 3), "uniform": (1, 12, 1)}.items():
        if cfg["placements"][arm] != {"blocks": list(range(first, last + 1)), "rank": rank}:
            raise ValueError(f"Unexpected placement for {arm}")
    if cfg["analysis"]["bootstrap_resamples"] < 1:
        raise ValueError("Set a positive resample budget")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    protocol = protocol_for(cfg, plan, device)
    identity = {"run_id": plan["run_id"], "protocol_sha256": digest(protocol),
                "source_sha256": digest(protocol["code_sha256"]), "data_sha256": digest(plan)}
    if args.phase == "audit":
        print(json.dumps(Cohorts.load_sources(args.data, plan).audit, indent=2))
        return
    on_mounted_drive = str(args.output.resolve()).startswith("/content/drive/")
    if "google.colab" in sys.modules and not args.drive_folder and not on_mounted_drive:
        raise ValueError("Colab requires private Drive checkpointing (--drive-folder or --output under /content/drive/)")
    service = drive_service(args.drive_folder) if args.drive_folder else None
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output / (plan["run_id"] + ".lock")), timeout=0):
        store = Store(args.output, identity, service, args.drive_folder)
        if service is not None:
            # FP32 full model plus Adam moments, head, metadata and spare capacity.
            remaining = sum(training["epochs"] - store.latest(f"full-{s}") for s in seeds)
            required = 1024**3 + remaining * 350 * 1024**2
            verify_drive_destination(service, args.drive_folder, required)
        if service is not None:
            verify_recovery(store, protocol)
        data = Cohorts.load_sources(args.data, plan)
        if args.phase == "train":
            lock = train_and_lock(store, protocol, data, device)
            print(json.dumps({"choices": lock["choices"], "selection_sha256": digest(lock)}, indent=2))
        else:
            output = evaluate(store, protocol, data, device, args.selection_sha256)
            results = json.loads((output / "external.json").read_bytes())
            primary = results[plan["primary_external"]]
            print(json.dumps({"primary_external": plan["primary_external"],
                              "primary_vs_mean_auroc": primary["primary_minus_comparator"]["mean_auroc"],
                              "verified_output": str(output)}, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("busbra", "prepare", "audit", "train", "evaluate"))
    parser.add_argument("--mapping", type=Path, help="Private JSON file describing one qualified table")
    parser.add_argument("--config", type=Path, default=Path("configs/natural_shift.toml"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--confirmation", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/natural_shift"))
    parser.add_argument("--drive-folder")
    parser.add_argument("--selection-sha256")
    args = parser.parse_args(argv)
    if args.phase == "prepare":
        if not args.mapping:
            parser.error("prepare requires --mapping")
        spec = json.loads(args.mapping.read_bytes())
        root = args.data / spec["cohort"]
        if not root.resolve().is_relative_to(args.data.resolve()):
            raise ValueError("Cohort outside data root")
        if spec["role"] not in ("source", "external"):
            parser.error("Set role to source or external")
        print(make_manifest(root, root / spec["table"], root / "manifest.csv",
                            external=spec["role"] == "external", sheet=spec.get("sheet"),
                            columns=spec.get("columns"), prefix=spec.get("prefix", "")))
    elif args.phase == "busbra":
        root = args.data / "BUS-BRA"
        print(import_busbra(root, root / "manifest.csv"))
    else:
        if not args.plan or not args.confirmation:
            parser.error("--plan and --confirmation are required")
        run_study(args)


if __name__ == "__main__":
    main()
