"""Inference module: the only code that touches the model.

browser -> Flask route (app.py) -> this module -> model/ (exported artefacts)

The model is loaded once, from local files only, so the app runs on CPU
without the notebook and without the internet.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).parent / "model"))
MAX_CHARS = 5000          # longer inputs are refused with a message, not truncated silently
MAX_BATCH = 500           # rows per CSV upload

torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))


class InputError(ValueError):
    """Raised for input the system cannot score; the message is shown to the user."""


@dataclass
class Prediction:
    text: str
    probs: dict[str, float]
    flagged: list[str]
    top_label: str
    top_prob: float
    risk: str
    ms: float
    highlights: list[dict] | None = None

    def to_dict(self) -> dict:
        return self.__dict__


HIGH_RISK = 0.95  # a flagged label at or above this probability -> "high"; same rule in static/js/app.js


def risk_level(probs: dict[str, float], flagged: list[str]) -> str:
    """low: nothing above its threshold; medium: flagged; high: a flagged label at >= 0.95,
    or two or more labels flagged at once."""
    if not flagged:
        return "low"
    if len(flagged) >= 2 or max(probs[l] for l in flagged) >= HIGH_RISK:
        return "high"
    return "medium"


def clean_text(text) -> str:
    """Same preprocessing as the training notebook: fill missing, strip whitespace."""
    if text is None:
        return ""
    if not isinstance(text, str):
        raise InputError("The comment must be text.")
    return text.strip()


def validate(text) -> str:
    text = clean_text(text)
    if not text:
        raise InputError("Please enter a comment. Empty or whitespace-only text cannot be scored.")
    if len(text) > MAX_CHARS:
        raise InputError(f"The comment is {len(text):,} characters long. The limit is {MAX_CHARS:,}.")
    if not re.search(r"[A-Za-z]", text):
        raise InputError("The comment has no letters. The model was trained on English text only.")
    return text


class Predictor:
    def __init__(self, model_dir: Path = MODEL_DIR):
        model_dir = Path(model_dir)
        if not (model_dir / "config.json").exists():
            raise FileNotFoundError(
                f"No exported model in '{model_dir}'. Run: python scripts/download_model.py")
        self.cfg = json.loads((model_dir / "inference_config.json").read_text(encoding="utf-8"))
        self.labels: list[str] = self.cfg["labels"]
        self.max_len: int = int(self.cfg["max_len"])
        self.thresholds: dict[str, float] = self.cfg["thresholds"]
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_dir, local_files_only=True, dtype=torch.float32)
        self.model.eval()
        self._lock = threading.Lock()

    # ---- core ---------------------------------------------------------------
    @torch.no_grad()
    def probabilities(self, texts: list[str]) -> np.ndarray:
        """Sigmoid probabilities, shape (n, 6). Used by the parity test."""
        enc = self.tokenizer(texts, truncation=True, max_length=self.max_len,
                             padding=True, return_tensors="pt")
        with self._lock:
            logits = self.model(**enc).logits
        return torch.sigmoid(logits).numpy()

    def _summarise(self, text: str, p: np.ndarray, ms: float) -> Prediction:
        probs = {lab: round(float(v), 4) for lab, v in zip(self.labels, p)}
        flagged = [lab for lab in self.labels if probs[lab] >= self.thresholds[lab]]
        top = max(probs, key=probs.get)
        risk = risk_level(probs, flagged)
        return Prediction(text, probs, flagged, top, probs[top], risk, round(ms, 1))

    def predict(self, text, explain: bool = True) -> Prediction:
        text = validate(text)
        t0 = time.perf_counter()
        p = self.probabilities([text])[0]
        ms = (time.perf_counter() - t0) * 1000
        pred = self._summarise(text, p, ms)
        if explain:
            pred.highlights = self.explain(text, pred.top_label)
        return pred

    def predict_batch(self, texts: list, batch_size: int = 32) -> list[dict]:
        if len(texts) > MAX_BATCH:
            raise InputError(f"The file has {len(texts):,} rows. The limit is {MAX_BATCH} per upload.")
        rows, valid, idx = [], [], []
        for i, t in enumerate(texts):
            try:
                valid.append(validate(t)); idx.append(i)
                rows.append(None)
            except InputError as e:
                rows.append({"row": i + 1, "text": str(t or ""), "error": str(e)})
        for s in range(0, len(valid), batch_size):
            chunk = valid[s:s + batch_size]
            t0 = time.perf_counter()
            probs = self.probabilities(chunk)
            ms = (time.perf_counter() - t0) * 1000 / len(chunk)
            for j, (t, p) in enumerate(zip(chunk, probs)):
                i = idx[s + j]
                rows[i] = {"row": i + 1, **self._summarise(t, p, ms).to_dict()}
        return rows

    # ---- explanation ---------------------------------------------------------
    def explain(self, text: str, label: str, top_k: int = 6) -> list[dict]:
        """Gradient x input saliency per word for one label. Approximate: it shows
        which words moved the score, not why the model is right."""
        enc = self.tokenizer(text, truncation=True, max_length=self.max_len,
                             return_offsets_mapping=True, return_tensors="pt")
        offsets = enc.pop("offset_mapping")[0].tolist()
        emb_layer = self.model.get_input_embeddings()
        with self._lock:
            embeds = emb_layer(enc["input_ids"]).detach().requires_grad_(True)
            logits = self.model(inputs_embeds=embeds, attention_mask=enc["attention_mask"]).logits
            logits[0, self.labels.index(label)].backward()
            scores = (embeds.grad[0] * embeds[0]).sum(-1).detach().numpy()
            self.model.zero_grad(set_to_none=True)
        # merge sub-word tokens into words using character offsets
        spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
        words: dict[tuple[int, int], float] = {}
        for (s, e), sc in zip(offsets, scores):
            if e <= s:
                continue  # special tokens
            for ws, we in spans:
                if ws <= s < we:
                    words[(ws, we)] = words.get((ws, we), 0.0) + float(sc)
                    break
        pos = sorted(((v, k) for k, v in words.items() if v > 0), reverse=True)[:top_k]
        if not pos:
            return []
        vmax = pos[0][0]
        return [{"start": s, "end": e, "word": text[s:e], "weight": round(v / vmax, 3)}
                for v, (s, e) in sorted(pos, key=lambda x: x[1][0])]


_predictor: Predictor | None = None


def get_predictor() -> Predictor:
    global _predictor
    if _predictor is None:
        _predictor = Predictor()
    return _predictor
