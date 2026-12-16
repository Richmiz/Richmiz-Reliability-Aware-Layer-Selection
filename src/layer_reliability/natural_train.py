"""One fixed-budget fit per arm and seed, with recovery at epoch boundaries."""

import json
import random
import time
from uuid import uuid4

import numpy as np
import torch
from transformers import AutoModel

from .cues import preprocess_image
from .lora import DINOv2BinaryClassifier, count_trainable_parameters, inject_dinov2_lora
from .natural_analysis import LORA, score_candidate
from .natural_store import write_json
from .pilot_train import _group_lesion_logits, _predict_logits, _seed_everything

EPOCH_FILES = {"protocol.json", "selected_model.pt", "recovery.pt", "history.json"}
FIT_FILES = EPOCH_FILES | {"predictions.json", "summary.json"}


def build_model(config, arm, seed, device):
    _seed_everything(seed)
    backbone = config["backbone"]
    encoder = AutoModel.from_pretrained(backbone["model_id"], revision=backbone["model_revision"])
    if arm in LORA:
        placement = config["placements"][arm]
        adapted = inject_dinov2_lora(encoder, **placement)
        if adapted != 2 * len(placement["blocks"]):
            raise ValueError("Incomplete query/value injection")
    elif arm == "frozen":
        encoder.requires_grad_(False)
    elif arm == "full":
        encoder.requires_grad_(True)
    else:
        raise ValueError("Unknown arm")
    _seed_everything(seed + 1000)
    model = DINOv2BinaryClassifier(encoder, torch.nn.Linear(encoder.config.hidden_size, 1))
    counts = count_trainable_parameters(model)
    if arm == "full":
        counts["trainable_backbone"] = counts.pop("trainable_adapter")
    if arm in LORA and counts["trainable_adapter"] != 48 * encoder.config.hidden_size:
        raise ValueError("Mismatched LoRA budget")
    return model.to(device), counts


def tensors(records, processor, batch_size):
    # No cue assignment or image augmentation. Preprocess in bounded batches.
    pixels = []
    for start in range(0, len(records), batch_size):
        images = [preprocess_image(r.path) for r in records[start:start + batch_size]]
        batch = processor(images=images, do_resize=False, do_center_crop=False, return_tensors="pt")
        pixels.append(batch["pixel_values"])
    return records, torch.cat(pixels)


def predict(model, data, batch_size, device):
    records, pixels = data
    logits = _predict_logits(model, pixels, batch_size, device)
    rows, _, _ = _group_lesion_logits(records, logits)
    return rows


def restore_model(model, path):
    state = torch.load(path / "selected_model.pt", map_location="cpu", weights_only=True)
    expected = {name for name, p in model.named_parameters() if p.requires_grad}
    if set(state) != expected:
        raise ValueError("Incompatible trainable state")
    model.load_state_dict(state, strict=False)


def save_state(path, optimizer, scheduler, epoch):
    # Each epoch's permutation is derived from seed and epoch. No worker RNG or AMP.
    numpy_state = np.random.get_state()
    torch.save({
        "epoch": epoch, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
        "python": random.getstate(), "torch": torch.get_rng_state(),
        "numpy": (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }, path / "recovery.pt")


def restore_state(path, optimizer, scheduler, epoch):
    state = torch.load(path / "recovery.pt", map_location="cpu", weights_only=True)
    if state["epoch"] != epoch:
        raise ValueError("Recovery boundary mismatch")
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def verify_recovery(store, protocol):
    """Exercise the real save and restore path on disposable weights before Colab training."""
    slot = "probe-" + uuid4().hex
    path = store.stage()
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2)
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    scheduler.step()
    write_json(path / "protocol.json", protocol)
    write_json(path / "history.json", [{"epoch": 1, "step": 1}])
    torch.save(model.state_dict(), path / "selected_model.pt")
    save_state(path, optimizer, scheduler, 1)
    store.save(slot, 1, path, EPOCH_FILES)
    restored = store.restore(slot, 1, EPOCH_FILES)
    other = torch.nn.Linear(2, 1)
    restore_model(other, restored)
    fresh_optimizer = torch.optim.AdamW(other.parameters())
    fresh_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(fresh_optimizer, T_max=2)
    restore_state(restored, fresh_optimizer, fresh_scheduler, 1)
    if (not torch.equal(model.weight, other.weight) or not torch.equal(model.bias, other.bias)
            or fresh_scheduler.last_epoch != scheduler.last_epoch or not fresh_optimizer.state):
        raise RuntimeError("Recovery probe failed")


def train_fit(store, protocol, arm, seed, train, valid, device):
    config = protocol["config"]
    training = config["training"]
    batch_size = training["batch_size"]
    last = training["epochs"]
    slot = f"{arm}-{seed}"
    completed = store.latest(slot)
    if completed > last:
        raise ValueError("Checkpoint exceeds planned budget")
    if completed == last:
        path = store.restore(slot, last, FIT_FILES)
        return json.loads((path / "summary.json").read_bytes())

    model, counts = build_model(config, arm, seed, device)
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    rate = training["full_learning_rate" if arm == "full" else "learning_rate"]
    optimizer = torch.optim.AdamW(params.values(), lr=rate, weight_decay=training["weight_decay"])
    records, pixels = train
    labels = torch.tensor([r.label for r in records], dtype=torch.float32)
    steps = (len(records) + batch_size - 1) // batch_size
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps * last)
    history = []
    if completed:
        path = store.restore(slot, completed, EPOCH_FILES)
        history = json.loads((path / "history.json").read_bytes())
        if len(history) != completed:
            raise ValueError("Incomplete history")
        restore_model(model, path)
        restore_state(path, optimizer, scheduler, completed)

    for epoch in range(completed + 1, last + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        model.train()
        order = torch.randperm(len(records), generator=torch.Generator().manual_seed(seed * 100 + epoch))
        total = 0.0
        for idx in order.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            z = model(pixels[idx].to(device))
            loss = torch.nn.functional.binary_cross_entropy_with_logits(z, labels[idx].to(device))
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item() * len(idx)
        history.append({"epoch": epoch, "train_loss": total / len(records), "step": epoch * steps,
                        "train_seconds": time.perf_counter() - start,
                        "peak_gpu_bytes": torch.cuda.max_memory_allocated(device)
                        if device.type == "cuda" else None})
        path = store.stage()
        write_json(path / "protocol.json", protocol)
        write_json(path / "history.json", history)
        torch.save({k: p.detach().cpu() for k, p in params.items()}, path / "selected_model.pt")
        save_state(path, optimizer, scheduler, epoch)

        if epoch == last:
            start = time.perf_counter()
            results = {role: {site: predict(model, data, batch_size, device)
                              for site, data in by_site.items()} for role, by_site in valid.items()}
            summary = score_candidate(**results)
            summary.update(arm=arm, seed=seed, params=counts, epoch=epoch,
                           train_seconds=sum(r["train_seconds"] for r in history),
                           scoring_seconds=time.perf_counter() - start,
                           peak_gpu_bytes=max((r["peak_gpu_bytes"] or 0 for r in history)) or None)
            write_json(path / "predictions.json", results)
            write_json(path / "summary.json", summary)
        store.save(slot, epoch, path, FIT_FILES if epoch == last else EPOCH_FILES)
        print(f"{slot} epoch {epoch}/{last} verified", flush=True)
    return summary
