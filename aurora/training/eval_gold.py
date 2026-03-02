from __future__ import annotations

import csv
import json
from pathlib import Path

from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from aurora.serving.predictor import AuroraPredictor
from aurora.utils.config import load_config

LABEL_TEXT_TO_ID = {
    "negative": 0,
    "neutral": 1,
    "positive": 2,
    "負向": 0,
    "中性": 1,
    "正向": 2,
}


def _coerce_label(value) -> int | None:
    if value is None:
        return None
    if isinstance(value, int):
        return value if value in {0, 1, 2} else None
    s = str(value).strip().lower()
    if s in {"0", "1", "2"}:
        return int(s)
    return LABEL_TEXT_TO_ID.get(s)


def _coerce_intensity(value) -> float | None:
    if value is None:
        return None
    try:
        x = float(value)
    except Exception:
        return None
    if x < 1 or x > 5:
        return None
    return x


def eval_gold(
    config_path: str = "configs/base.yaml",
    gold_path: str = "data/gold/gold_candidates.jsonl",
) -> dict:
    cfg = load_config(config_path)
    predictor = AuroraPredictor(config_path=config_path)

    p = Path(gold_path)
    if not p.exists():
        raise FileNotFoundError(f"gold dataset not found: {p}")

    y_true, y_pred = [], []
    y_int_true, y_int_pred = [], []
    errors = []
    skipped = 0
    total = 0

    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            total += 1
            row = json.loads(line)
            gl = _coerce_label(row.get("gold_label"))
            gi = _coerce_intensity(row.get("gold_intensity"))
            if gl is None or gi is None:
                skipped += 1
                continue

            pred = predictor.predict_text(str(row.get("text", "")))
            pl = int(pred["label"])
            pi = float(pred["intensity"])

            y_true.append(gl)
            y_pred.append(pl)
            y_int_true.append(gi)
            y_int_pred.append(pi)

            if gl != pl:
                errors.append(
                    {
                        "id": row.get("id", ""),
                        "text": row.get("text", ""),
                        "gold_label": gl,
                        "pred_label": pl,
                        "gold_intensity": round(gi, 3),
                        "pred_intensity": round(pi, 3),
                    }
                )

    if not y_true:
        raise RuntimeError("no labeled rows found in gold dataset (gold_label/gold_intensity missing)")

    acc = accuracy_score(y_true, y_pred)
    p_score, r_score, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    mae = sum(abs(a - b) for a, b in zip(y_int_true, y_int_pred)) / max(len(y_int_true), 1)

    report_dir = Path(cfg["paths"]["report_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = report_dir / "gold_eval_metrics.json"
    errors_path = report_dir / "gold_eval_errors.csv"

    metrics = {
        "gold_path": str(p),
        "total_rows": total,
        "used_rows": len(y_true),
        "skipped_unlabeled_rows": skipped,
        "accuracy": float(acc),
        "precision": float(p_score),
        "recall": float(r_score),
        "f1": float(f1),
        "intensity_mae": float(mae),
        "errors_csv": str(errors_path),
    }
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    with errors_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["id", "text", "gold_label", "pred_label", "gold_intensity", "pred_intensity"],
        )
        writer.writeheader()
        writer.writerows(errors)

    return metrics
