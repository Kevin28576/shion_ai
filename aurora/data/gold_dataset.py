from __future__ import annotations

import json
from pathlib import Path

from aurora.data.wiki_stream import iter_wiki_sentences
from aurora.utils.config import load_config


def build_gold(
    config_path: str = "configs/base.yaml",
    out_path: str = "data/gold/gold_candidates.jsonl",
    split: str = "test",
    size: int = 500,
) -> Path:
    cfg = load_config(config_path)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for i, row in enumerate(
        iter_wiki_sentences(
            cfg=cfg,
            split=split,
            epoch=0,
            max_samples=size,
        ),
        start=1,
    ):
        rows.append(
            {
                "id": i,
                "text": row["text"],
                "weak_label": row["label"],
                "weak_intensity": round(float(row["intensity"]), 3),
                "gold_label": None,
                "gold_intensity": None,
                "article_id": row["article_id"],
                "sent_idx": row["sent_idx"],
            }
        )

    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out
