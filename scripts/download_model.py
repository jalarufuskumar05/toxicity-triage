"""Download the exported model (a GitHub Release asset) into model/ and verify its SHA-256.

    python scripts/download_model.py

The weights (~500 MB) are larger than GitHub's 100 MB file limit, so they are a
release asset rather than a committed file. After this one download the app
runs without the internet.
"""
from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "model_manifest.json").read_text(encoding="utf-8"))
MODEL_DIR = ROOT / "model"
ZIP_PATH = ROOT / "triage-model.zip"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_last = [-1]


def progress(block, size, total):
    if total > 0:
        pct = min(100, block * size * 100 // total)
        if pct // 10 != _last[0]:          # one line every 10%
            _last[0] = pct // 10
            print(f"  {pct:3d}%  of {total / 1e6:.0f} MB", flush=True)


def main() -> int:
    if (MODEL_DIR / "model.safetensors").exists() and (MODEL_DIR / "inference_config.json").exists():
        print("model/ already present, nothing to do.")
        return 0
    if not ZIP_PATH.exists() or sha256(ZIP_PATH) != MANIFEST["sha256"]:
        print("Downloading", MANIFEST["url"])
        urllib.request.urlretrieve(MANIFEST["url"], ZIP_PATH, progress)
        print()
    digest = sha256(ZIP_PATH)
    if digest != MANIFEST["sha256"]:
        print(f"Checksum mismatch: expected {MANIFEST['sha256']}, got {digest}. Delete {ZIP_PATH.name} and retry.")
        return 1
    MODEL_DIR.mkdir(exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH) as z:
        z.extractall(MODEL_DIR)
    ZIP_PATH.unlink()
    print("Model ready in", MODEL_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
