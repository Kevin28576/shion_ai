from __future__ import annotations

import json
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.utils.data import DataLoader

from aurora.core.algorithm import AuroraConfig, build_aurora_model
from aurora.data.wiki_stream import WikiStreamDataset
from aurora.utils.config import load_config


def evaluate(config_path: str = "configs/base.yaml") -> dict:
    cfg = load_config(config_path)

    model_cfg = AuroraConfig(
        encoder_name=cfg["model"]["encoder_name"],
        num_labels=int(cfg["model"]["num_labels"]),
        dropout=float(cfg["model"]["dropout"]),
    )
    model, tokenizer = build_aurora_model(model_cfg)

    ckpt = Path(cfg["paths"]["checkpoint_dir"]) / "aurora_best"
    state = torch.load(ckpt / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)

    test_ds = WikiStreamDataset(
        cfg=cfg,
        tokenizer=tokenizer,
        split="test",
        epoch=0,
        max_samples=int(cfg["data"].get("max_test_samples", 0)),
    )
    loader = DataLoader(test_ds, batch_size=int(cfg["training"]["batch_size"]), shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    y_true, y_pred = [], []
    y_int_true, y_int_pred = [], []

    with torch.no_grad():
        for batch in loader:
            labels = batch["labels"].tolist()
            intensities = batch["intensity"].tolist()
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            pred = torch.argmax(out["logits"], dim=-1).detach().cpu().tolist()
            pred_int = out["intensity"].detach().cpu().tolist()

            y_true.extend(labels)
            y_pred.extend(pred)
            y_int_true.extend(intensities)
            y_int_pred.extend(pred_int)

    if not y_true:
        raise RuntimeError("no test samples were produced from wiki stream")

    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted")
    mae = sum(abs(a - b) for a, b in zip(y_int_true, y_int_pred)) / max(len(y_int_true), 1)

    metrics = {
        "accuracy": float(acc),
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1),
        "intensity_mae": float(mae),
    }

    report_dir = Path(cfg["paths"]["report_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "eval_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    print(evaluate())
