from __future__ import annotations

import json
import math
import random
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from aurora.core.algorithm import AuroraConfig, build_aurora_model
from aurora.data.wiki_stream import WikiStreamDataset, iter_wiki_sentences
from aurora.utils.config import load_config
from aurora.utils.logging import get_logger


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    n = str(name).lower()
    if n == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        return torch.device("cuda")
    if n == "cpu":
        return torch.device("cpu")
    if n == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raise ValueError(f"Unknown device: {name}")


def evaluate(model, loader, device):
    model.eval()
    loss_sum = 0.0
    batches = 0
    total = 0
    correct = 0
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss_sum += out["loss"].item()
            batches += 1
            pred = torch.argmax(out["logits"], dim=-1)
            correct += (pred == batch["labels"]).sum().item()
            total += batch["labels"].size(0)
    return loss_sum / max(batches, 1), correct / max(total, 1)


def train(config_path: str = "configs/base.yaml") -> dict:
    cfg = load_config(config_path)
    log = get_logger("aurora.train", "artifacts/reports/train.log")

    seed = int(cfg["project"]["seed"])
    set_seed(seed)

    model_cfg = AuroraConfig(
        encoder_name=cfg["model"]["encoder_name"],
        num_labels=int(cfg["model"]["num_labels"]),
        dropout=float(cfg["model"]["dropout"]),
    )
    model, tokenizer = build_aurora_model(model_cfg)

    device = resolve_device(cfg["training"]["device"])
    model.to(device)

    batch_size = int(cfg["training"]["batch_size"])
    num_workers = int(cfg["training"]["num_workers"])
    fp16 = bool(cfg["training"]["fp16"]) and device.type == "cuda"
    max_train_samples = int(cfg["data"].get("max_train_samples_per_epoch", 0))
    max_val_samples = int(cfg["data"].get("max_val_samples", 0))
    log_every_steps = int(cfg["training"].get("log_every_steps", 200))
    sanity_sample_size = int(cfg["training"].get("sanity_sample_size", 200))
    max_steps_per_epoch = int(cfg["training"].get("max_steps_per_epoch", 0))
    eval_every_steps = int(cfg["training"].get("eval_every_steps", 0))
    eval_patience = int(cfg["training"].get("eval_patience", 0))
    min_delta = float(cfg["training"].get("min_delta", 0.0))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["training"]["learning_rate"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
    )

    scaler = torch.amp.GradScaler("cuda", enabled=fp16)

    epochs = int(cfg["training"]["epochs"])
    patience = int(cfg["training"]["early_stopping_patience"])
    patience_left = patience
    best_val_acc = -math.inf

    ckpt_dir = Path(cfg["paths"]["checkpoint_dir"]) / "aurora_best"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    log.info("start aurora training device=%s epochs=%d fp16=%s", device, epochs, fp16)
    if device.type == "cuda":
        log.info("gpu=%s", torch.cuda.get_device_name(device))
    # Quick sanity probe so user can confirm wiki stream content/labels before long training.
    if sanity_sample_size > 0:
        sample_rows = []
        label_counter = Counter()
        for row in iter_wiki_sentences(cfg=cfg, split="train", epoch=1, max_samples=sanity_sample_size):
            sample_rows.append(row["text"][:80])
            label_counter[int(row["label"])] += 1
        log.info(
            "stream_sanity samples=%d label_dist=%s example=%s",
            len(sample_rows),
            dict(sorted(label_counter.items())),
            sample_rows[0] if sample_rows else "<empty>",
        )

    for epoch in range(1, epochs + 1):
        train_ds = WikiStreamDataset(
            cfg=cfg,
            tokenizer=tokenizer,
            split="train",
            epoch=epoch,
            max_samples=max_train_samples,
        )
        val_ds = WikiStreamDataset(
            cfg=cfg,
            tokenizer=tokenizer,
            split="val",
            epoch=0,
            max_samples=max_val_samples,
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=device.type == "cuda",
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=device.type == "cuda",
        )

        model.train()
        train_loss_sum = 0.0
        steps = 0
        no_improve_eval = 0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", enabled=fp16):
                out = model(**batch)
                loss = out["loss"]
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            train_loss_sum += loss.item()
            steps += 1
            if log_every_steps > 0 and steps % log_every_steps == 0:
                log.info(
                    "epoch=%d step=%d running_train_loss=%.4f",
                    epoch,
                    steps,
                    train_loss_sum / max(steps, 1),
                )
            if eval_every_steps > 0 and steps % eval_every_steps == 0:
                val_loss_i, val_acc_i = evaluate(model, val_loader, device)
                improved_i = val_acc_i > (best_val_acc + min_delta)
                if improved_i:
                    best_val_acc = val_acc_i
                    patience_left = patience
                    no_improve_eval = 0
                    torch.save(model.state_dict(), ckpt_dir / "model.pt")
                    tokenizer.save_pretrained(ckpt_dir)
                else:
                    no_improve_eval += 1
                log.info(
                    "epoch=%d step=%d interval_val_loss=%.4f interval_val_acc=%.4f best=%.4f no_improve_eval=%d",
                    epoch,
                    steps,
                    val_loss_i,
                    val_acc_i,
                    best_val_acc,
                    no_improve_eval,
                )
                model.train()
                if eval_patience > 0 and no_improve_eval >= eval_patience:
                    log.info(
                        "early break epoch=%d at step=%d due to no interval improvement (patience=%d)",
                        epoch,
                        steps,
                        eval_patience,
                    )
                    break
            if max_steps_per_epoch > 0 and steps >= max_steps_per_epoch:
                log.info("cap epoch=%d at max_steps_per_epoch=%d", epoch, max_steps_per_epoch)
                break

        train_loss = train_loss_sum / max(steps, 1)
        val_loss, val_acc = evaluate(model, val_loader, device)

        improved = val_acc > (best_val_acc + min_delta)
        if improved:
            best_val_acc = val_acc
            patience_left = patience
            torch.save(model.state_dict(), ckpt_dir / "model.pt")
            tokenizer.save_pretrained(ckpt_dir)
        else:
            patience_left -= 1

        log.info(
            "epoch=%d/%d train_loss=%.4f val_loss=%.4f val_acc=%.4f best=%.4f patience=%d",
            epoch,
            epochs,
            train_loss,
            val_loss,
            val_acc,
            best_val_acc,
            patience_left,
        )

        if patience_left <= 0:
            log.info("early stop at epoch=%d", epoch)
            break

    meta = {
        "best_val_acc": best_val_acc,
        "model": asdict(model_cfg),
        "seed": seed,
    }
    (ckpt_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


if __name__ == "__main__":
    result = train()
    print(result)
