from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Iterator

import torch
from torch.utils.data import IterableDataset, get_worker_info

PHONE_RE = re.compile(r"\b09\d{8}\b|\b\d{3}-\d{3}-\d{4}\b")
EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
ID_RE = re.compile(r"\b[A-Z][12]\d{8}\b")
WS_RE = re.compile(r"\s+")
SPLIT_RE = re.compile(r"[。！？!?；;\n]+")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")

POS_WORDS = {
    "成功",
    "順利",
    "開心",
    "高興",
    "喜歡",
    "滿意",
    "進步",
    "優秀",
    "獲得",
    "突破",
    "放心",
    "穩定",
    "稱讚",
    "支持",
}
NEG_WORDS = {
    "失敗",
    "困難",
    "焦慮",
    "難過",
    "生氣",
    "失望",
    "痛苦",
    "壓力",
    "問題",
    "危機",
    "風險",
    "爭議",
    "受傷",
    "抛棄",
    "票房失利",
}


def _stable_u64(text: str) -> int:
    digest = hashlib.blake2b(text.encode("utf-8", errors="ignore"), digest_size=8).digest()
    return int.from_bytes(digest, "big", signed=False)


def _normalize_text(text: str) -> str:
    return WS_RE.sub(" ", str(text)).strip()


def _mask_sensitive(text: str) -> str:
    text = PHONE_RE.sub("[PHONE]", text)
    text = EMAIL_RE.sub("[EMAIL]", text)
    text = ID_RE.sub("[ID]", text)
    return text


def _is_reasonable_sentence(text: str, min_chars: int) -> bool:
    if len(text) < min_chars:
        return False
    cjk = len(CJK_RE.findall(text))
    ratio = cjk / max(len(text), 1)
    if ratio < 0.25:
        return False
    if text.count("?") > max(3, len(text) // 4):
        return False
    return True


def _decode_escaped_unicode(text: str) -> str:
    if "\\u" not in text and "\\x" not in text:
        return text
    try:
        return text.encode("utf-8", errors="ignore").decode("unicode_escape", errors="ignore")
    except Exception:
        return text


def _sentence_label_intensity(text: str, cfg: dict) -> tuple[int, float]:
    data_cfg = cfg["data"]
    neutral_if_no_keyword = bool(data_cfg.get("weak_label_neutral_if_no_keyword", True))
    tie_breaker = str(data_cfg.get("weak_label_tie_breaker", "hash")).lower()
    min_diff_for_polar = int(data_cfg.get("weak_label_min_diff_for_polar", 1))
    neutral_intensity = float(data_cfg.get("weak_label_neutral_intensity", 2.0))
    emotion_base = float(data_cfg.get("weak_label_emotion_base_intensity", 3.0))
    exclamation_boost = float(data_cfg.get("weak_label_exclamation_boost", 1.0))

    pos = sum(1 for w in POS_WORDS if w in text)
    neg = sum(1 for w in NEG_WORDS if w in text)
    diff = abs(pos - neg)

    # Neutral-first policy: unless polarity evidence is explicit, keep neutral.
    if pos == 0 and neg == 0:
        if neutral_if_no_keyword:
            label = 1
        else:
            label = int(_stable_u64(text) % 3) if tie_breaker == "hash" else 1
    elif diff < min_diff_for_polar:
        label = 1
    elif pos > neg:
        label = 2
    else:
        label = 0

    if label == 1:
        intensity = neutral_intensity
    else:
        intensity = emotion_base + float(diff)
        if "!" in text or "！" in text:
            intensity += exclamation_boost
    return label, max(1.0, min(5.0, intensity))


def _iter_wiki_files(root: Path, max_files: int, seed: int, epoch: int) -> list[Path]:
    files = [p for p in root.rglob("wiki_*") if p.is_file()]
    files = sorted(files)
    rnd = random.Random(seed + epoch)
    rnd.shuffle(files)
    if max_files > 0:
        files = files[:max_files]
    return files


def _bucket_to_split(bucket: int, train_ratio: float, val_ratio: float) -> str:
    train_cut = int(train_ratio * 10000)
    val_cut = int((train_ratio + val_ratio) * 10000)
    if bucket < train_cut:
        return "train"
    if bucket < val_cut:
        return "val"
    return "test"


def iter_wiki_sentences(
    cfg: dict,
    split: str,
    epoch: int = 0,
    max_samples: int = 0,
) -> Iterator[dict]:
    if split not in {"train", "val", "test"}:
        raise ValueError(f"unknown split: {split}")

    data_cfg = cfg["data"]
    wiki_root = Path(data_cfg["wiki_extracted_dir"])
    if not wiki_root.exists():
        raise FileNotFoundError(f"wiki directory not found: {wiki_root}")

    min_chars = int(data_cfg.get("wiki_min_sentence_chars", 12))
    window_size = max(1, int(data_cfg.get("wiki_sentence_window", 1)))
    window_stride = max(1, int(data_cfg.get("wiki_sentence_stride", window_size)))
    max_files = int(data_cfg.get("wiki_max_files", 0))
    train_ratio = float(data_cfg.get("train_ratio", 0.8))
    val_ratio = float(data_cfg.get("val_ratio", 0.1))
    anonymize = bool(data_cfg.get("anonymize", False))
    seed = int(cfg["project"]["seed"])

    emitted = 0
    for path in _iter_wiki_files(wiki_root, max_files, seed, epoch):
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue

                text = _decode_escaped_unicode(str(obj.get("text", "")))
                article_id = str(obj.get("id", "unknown"))

                cleaned: list[tuple[int, str]] = []
                for sent_idx, sent in enumerate(SPLIT_RE.split(text)):
                    sent = _normalize_text(sent)
                    if not _is_reasonable_sentence(sent, min_chars):
                        continue
                    if anonymize:
                        sent = _mask_sensitive(sent)
                    cleaned.append((sent_idx, sent))

                if not cleaned:
                    continue

                for i in range(0, len(cleaned), window_stride):
                    win = cleaned[i : i + window_size]
                    if not win:
                        continue
                    start_idx = win[0][0]
                    sent = " ".join(x[1] for x in win)

                    key = f"{article_id}:{start_idx}"
                    bucket = _stable_u64(key) % 10000
                    if _bucket_to_split(bucket, train_ratio, val_ratio) != split:
                        continue

                    label, intensity = _sentence_label_intensity(sent, cfg=cfg)
                    yield {
                        "text": sent,
                        "label": label,
                        "intensity": intensity,
                        "article_id": article_id,
                        "sent_idx": start_idx,
                        "split": split,
                    }
                    emitted += 1
                    if max_samples > 0 and emitted >= max_samples:
                        return


class WikiStreamDataset(IterableDataset):
    def __init__(
        self,
        cfg: dict,
        tokenizer,
        split: str,
        epoch: int = 0,
        max_samples: int = 0,
    ):
        super().__init__()
        self.cfg = cfg
        self.tokenizer = tokenizer
        self.split = split
        self.epoch = int(epoch)
        self.max_samples = int(max_samples)
        self.max_length = int(cfg["model"]["max_length"])

    def _encode(self, text: str, label: int, intensity: float):
        enc = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(label, dtype=torch.long)
        item["intensity"] = torch.tensor(float(intensity), dtype=torch.float)
        return item

    def __iter__(self):
        worker = get_worker_info()
        if worker is None:
            stream = iter_wiki_sentences(
                cfg=self.cfg,
                split=self.split,
                epoch=self.epoch,
                max_samples=self.max_samples,
            )
            for row in stream:
                yield self._encode(row["text"], row["label"], row["intensity"])
            return

        # Partition by deterministic sentence key to avoid duplicate samples.
        seen = 0
        for row in iter_wiki_sentences(
            cfg=self.cfg,
            split=self.split,
            epoch=self.epoch,
            max_samples=0,
        ):
            key = f"{row['article_id']}:{row['sent_idx']}"
            if _stable_u64(key) % worker.num_workers != worker.id:
                continue
            yield self._encode(row["text"], row["label"], row["intensity"])
            seen += 1
            if self.max_samples > 0 and seen >= self.max_samples:
                return
