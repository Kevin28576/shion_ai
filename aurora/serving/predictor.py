from __future__ import annotations

from pathlib import Path

import torch

from aurora.core.algorithm import AuroraConfig, build_aurora_model
from aurora.utils.config import load_config


class AuroraPredictor:
    def __init__(self, config_path: str = "configs/base.yaml"):
        self.cfg = load_config(config_path)

        model_cfg = AuroraConfig(
            encoder_name=self.cfg["model"]["encoder_name"],
            num_labels=int(self.cfg["model"]["num_labels"]),
            dropout=float(self.cfg["model"]["dropout"]),
        )

        model, tokenizer = build_aurora_model(model_cfg)
        ckpt = Path(self.cfg["paths"]["checkpoint_dir"]) / "aurora_best"
        state = torch.load(ckpt / "model.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state)

        dev_name = self.cfg["training"]["device"]
        if str(dev_name).lower() == "auto":
            dev_name = "cuda" if torch.cuda.is_available() else "cpu"
        if str(dev_name).lower() == "cuda" and not torch.cuda.is_available():
            dev_name = "cpu"

        self.device = torch.device(dev_name)
        self.model = model.to(self.device)
        self.model.eval()
        self.tokenizer = tokenizer
        self.label_map = self.cfg.get("labels", {0: "negative", 1: "neutral", 2: "positive"})

    def predict_text(self, text: str) -> dict:
        enc = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=int(self.cfg["model"]["max_length"]),
            return_tensors="pt",
        )
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.no_grad():
            out = self.model(**enc)
        label = int(torch.argmax(out["logits"], dim=-1).item())
        intensity = float(out["intensity"].item())
        intensity = max(1.0, min(5.0, intensity))
        sentiment = self.label_map.get(label, "unknown")
        return {"label": label, "sentiment": sentiment, "intensity": intensity}

    def predict_dialogue(self, message: str, history: list[dict] | None = None) -> dict:
        history = history or []
        max_turns = int(self.cfg["inference"]["max_history_turns"])
        turns = history[-max_turns:]
        lines = [f"[{t.get('role', 'user')}] {t.get('content', '')}" for t in turns]
        lines.append(f"[user] {message}")
        return self.predict_text("\n".join(lines))
