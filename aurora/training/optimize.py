from __future__ import annotations

import json
import random
from pathlib import Path

import yaml

from aurora.training.evaluate import evaluate
from aurora.training.train import train
from aurora.utils.config import load_config


def _sample(lo: float, hi: float) -> float:
    return lo + random.random() * (hi - lo)


def optimize(config_path: str = "configs/base.yaml") -> dict:
    cfg = load_config(config_path)
    opt = cfg["optimization"]
    if not bool(opt.get("enabled", True)):
        return {"status": "disabled"}

    trials = int(opt["trials"])
    search = opt["search_space"]

    tmp_dir = Path("artifacts/reports/opt_trials")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    best = None
    history = []

    for i in range(1, trials + 1):
        trial_cfg = dict(cfg)
        trial_cfg["training"] = dict(cfg["training"])
        trial_cfg["model"] = dict(cfg["model"])

        trial_cfg["training"]["learning_rate"] = round(
            _sample(float(search["learning_rate"][0]), float(search["learning_rate"][1])), 8
        )
        trial_cfg["training"]["weight_decay"] = round(
            _sample(float(search["weight_decay"][0]), float(search["weight_decay"][1])), 5
        )
        trial_cfg["model"]["dropout"] = round(_sample(float(search["dropout"][0]), float(search["dropout"][1])), 3)
        trial_cfg["training"]["epochs"] = min(int(cfg["training"]["epochs"]), 4)

        trial_path = tmp_dir / f"trial_{i}.yaml"
        with trial_path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(trial_cfg, f, allow_unicode=True, sort_keys=False)

        train(str(trial_path))
        metrics = evaluate(str(trial_path))

        row = {
            "trial": i,
            "learning_rate": trial_cfg["training"]["learning_rate"],
            "weight_decay": trial_cfg["training"]["weight_decay"],
            "dropout": trial_cfg["model"]["dropout"],
            "f1": metrics["f1"],
            "intensity_mae": metrics["intensity_mae"],
        }
        history.append(row)

        score = metrics["f1"] - 0.05 * metrics["intensity_mae"]
        if best is None or score > best["score"]:
            best = {"score": score, "config": row}

    out = {
        "best": best,
        "history": history,
    }
    report_dir = Path(cfg["paths"]["report_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "optimization_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    print(optimize())
