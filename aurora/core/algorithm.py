from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class AuroraConfig:
    encoder_name: str
    num_labels: int
    dropout: float


class AuroraAlgorithm(nn.Module):
    """AURORA baseline: shared encoder + classification/regression heads."""

    def __init__(self, encoder, hidden_size: int, num_labels: int, dropout: float):
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)
        self.regressor = nn.Linear(hidden_size, 1)
        self.loss_cls = nn.CrossEntropyLoss()
        self.loss_reg = nn.SmoothL1Loss()

    def forward(self, **batch):
        labels = batch.pop("labels", None)
        intensity = batch.pop("intensity", None)

        out = self.encoder(**batch)
        pooled = getattr(out, "pooler_output", None)
        if pooled is None:
            pooled = out.last_hidden_state[:, 0, :]

        features = self.dropout(pooled)
        logits = self.classifier(features)
        intensity_pred = self.regressor(features).squeeze(-1)

        loss = None
        if labels is not None and intensity is not None:
            loss = self.loss_cls(logits, labels) + self.loss_reg(intensity_pred, intensity)

        return {"loss": loss, "logits": logits, "intensity": intensity_pred}


def build_aurora_model(cfg: AuroraConfig):
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg.encoder_name)
    encoder = AutoModel.from_pretrained(cfg.encoder_name)
    model = AuroraAlgorithm(
        encoder=encoder,
        hidden_size=encoder.config.hidden_size,
        num_labels=cfg.num_labels,
        dropout=cfg.dropout,
    )
    return model, tokenizer
