"""Builds notebooks/Milestone3_Export.ipynb (kept as a script so the notebook's source is reviewable in git).

python notebooks/build_export_notebook.py
"""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# Milestone 3: export the model for the application

**Purpose:** train the configuration chosen in Milestone 2, then write every artefact the Flask app needs to a folder that leaves Colab. Finally, reload that folder from disk on the CPU and save reference probabilities for the parity check.

**Artefacts written to `model/`:**

| File | What it is | Why the app needs it |
|---|---|---|
| `model.safetensors` | fine-tuned RoBERTa weights (fp32) | the model itself |
| `config.json` | architecture, `id2label`, `problem_type` | rebuilds the network without the notebook |
| `tokenizer.json`, `vocab.json`, `merges.txt`, `tokenizer_config.json`, `special_tokens_map.json` | the exact tokenizer | text must be split into the same tokens as in training |
| `inference_config.json` | labels in output order, `max_len`, per-label thresholds, preprocessing, validation metrics, versions | the app must apply the same truncation and decisions |
| `parity_reference.json` | probabilities for three fixed sentences, computed here after reloading from disk | the app's parity test compares against these |

**Where it runs:** in Colab with a GPU (Runtime → Change runtime type → T4 GPU), outputs go to Google Drive under `MyDrive/Toxicity-Triage/` (or to the runtime disk if Drive is not connected), and the last cell downloads `triage-model.zip`. The same notebook also runs locally on a CPU, where it trains on a subset so it finishes in reasonable time. The cell below records which one produced the artefacts.

**Test set:** not used here. It stays reserved for the final evaluation (Milestone 4)."""))

cells.append(code("""import os, sys, json, time, random, shutil, hashlib, platform
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    !pip install -q datasets transformers scikit-learn safetensors
    try:   # Google Drive keeps checkpoints if the runtime disconnects
        from google.colab import drive
        drive.mount("/content/drive", timeout_ms=120000)
        OUT_ROOT = Path("/content/drive/MyDrive/Toxicity-Triage")
    except Exception as e:   # no Drive access: use the runtime's disk, download the zip at the end
        print("Drive not mounted (", e, ") - saving to /content/Toxicity-Triage instead")
        OUT_ROOT = Path("/content/Toxicity-Triage")
else:
    OUT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()

import numpy as np
import pandas as pd
import torch
import transformers
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score, average_precision_score

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EXPORT_DIR = OUT_ROOT / "model"
CKPT_DIR = OUT_ROOT / "checkpoints"
for d in (EXPORT_DIR, CKPT_DIR):
    d.mkdir(parents=True, exist_ok=True)
print("running in:", "Colab" if IN_COLAB else "local", "| device:", device,
      "| torch", torch.__version__, "| transformers", transformers.__version__)
print("export folder:", EXPORT_DIR)"""))

cells.append(md("""## 1. Data and split, identical to Milestone 2

**What this does:** loads Jigsaw from Hugging Face and repeats the Milestone 2 cleaning and split with the same seed, so the validation set is exactly the one used for model selection.

**Why:** thresholds are tuned on validation, and the reported validation numbers must refer to the same comments as in Milestone 2."""))

cells.append(code("""from datasets import load_dataset

TEXT = "comment_text"
LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]

ds = load_dataset("tcapelle/jigsaw-toxic-comment-classification-challenge")
train_df = ds["train"].to_pandas()

def clean(df):
    df = df.copy()
    df[TEXT] = df[TEXT].fillna("").str.strip()      # the app applies the same .strip()
    df = df[df[TEXT] != ""]
    df = df[~(df[LABELS] == -1).any(axis=1)]
    return df

train_df = clean(train_df).drop_duplicates(subset=TEXT).reset_index(drop=True)
tr_df, val_df = train_test_split(train_df, test_size=0.1, random_state=SEED, stratify=train_df["toxic"])
tr_df, val_df = tr_df.reset_index(drop=True), val_df.reset_index(drop=True)
print({"train": len(tr_df), "val": len(val_df)})"""))

cells.append(md("""## 2. Train the selected configuration

**What this does:** fine-tunes `roberta-base` with the Milestone 2 training loop, saving a checkpoint to Drive after every epoch and keeping the best by validation mean ROC-AUC.

**Choices:**
- *`BEST`* is the configuration that won the Milestone 2 table. Change it here if your table picked the other one.
- *Mixed precision on GPU only:* faster on a T4. The exported weights are fp32, so the CPU app uses exactly the same numbers.
- *A checkpoint per epoch on Drive:* a Colab disconnect does not lose finished epochs. Rerunning the cell resumes from them.
- *`TRAIN_SUBSET` on CPU:* a full epoch on a laptop CPU takes many hours, so a local run trains on a stratified sample. The size is recorded in `inference_config.json`, so the export says which data it saw."""))

cells.append(code("""from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from torch.utils.data import Dataset, DataLoader

MODEL_NAME = "roberta-base"
BEST = {"max_len": 128, "lr": 2e-5, "epochs": 2, "batch_size": 16}
TRAIN_SUBSET = None if device.type == "cuda" else int(os.environ.get("TRAIN_SUBSET", 20000))
if device.type == "cpu":
    BEST["epochs"] = int(os.environ.get("EPOCHS", 1))

fit_df = tr_df
if TRAIN_SUBSET:
    fit_df, _ = train_test_split(tr_df, train_size=TRAIN_SUBSET, random_state=SEED, stratify=tr_df["toxic"])
    fit_df = fit_df.reset_index(drop=True)
print("training rows:", len(fit_df), "| config:", BEST)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

class JigsawDataset(Dataset):
    def __init__(self, df, max_len):
        self.enc = tokenizer(df[TEXT].tolist(), truncation=True, max_length=max_len)
        self.y = df[LABELS].values.astype(np.float32)
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        return {"input_ids": self.enc["input_ids"][i], "attention_mask": self.enc["attention_mask"][i], "labels": self.y[i]}

def collate(batch):
    m = max(len(b["input_ids"]) for b in batch); pad = tokenizer.pad_token_id
    return {"input_ids": torch.tensor([b["input_ids"] + [pad] * (m - len(b["input_ids"])) for b in batch]),
            "attention_mask": torch.tensor([b["attention_mask"] + [0] * (m - len(b["attention_mask"])) for b in batch]),
            "labels": torch.tensor(np.stack([b["labels"] for b in batch]))}

@torch.no_grad()
def predict(model, loader):
    model.eval(); out = []
    for b in loader:
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(input_ids=b["input_ids"].to(device), attention_mask=b["attention_mask"].to(device)).logits
        out.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.vstack(out)

def evaluate(y, p, thr=0.5):
    thr = np.broadcast_to(np.asarray(thr), (len(LABELS),))
    return {"mean_ROC_AUC": round(float(np.mean([roc_auc_score(y[:, i], p[:, i]) for i in range(len(LABELS))])), 4),
            "mean_PR_AUC": round(float(np.mean([average_precision_score(y[:, i], p[:, i]) for i in range(len(LABELS))])), 4),
            "macro_F1": round(float(f1_score(y, (p >= thr).astype(int), average="macro", zero_division=0)), 4)}"""))

cells.append(code("""tr_loader = DataLoader(JigsawDataset(fit_df, BEST["max_len"]), batch_size=BEST["batch_size"], shuffle=True,
                       collate_fn=collate, generator=torch.Generator().manual_seed(SEED))
va_loader = DataLoader(JigsawDataset(val_df, BEST["max_len"]), batch_size=64, collate_fn=collate)

id2label = dict(enumerate(LABELS))
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=len(LABELS), problem_type="multi_label_classification",
    id2label=id2label, label2id={v: k for k, v in id2label.items()}).to(device)

pos = fit_df[LABELS].values.mean(axis=0)
loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(np.sqrt((1 - pos) / pos), dtype=torch.float32, device=device))
optimizer = torch.optim.AdamW(model.parameters(), lr=BEST["lr"], weight_decay=0.01)
total = len(tr_loader) * BEST["epochs"]
scheduler = get_linear_schedule_with_warmup(optimizer, int(0.06 * total), total)
scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

state_path = CKPT_DIR / "last.pt"
best_path = CKPT_DIR / "best.pt"
start_epoch, best_auc, history = 1, -1.0, []
if state_path.exists():                       # resume after a Colab disconnect
    s = torch.load(state_path, map_location=device)
    model.load_state_dict(s["model"]); optimizer.load_state_dict(s["optim"]); scheduler.load_state_dict(s["sched"])
    start_epoch, best_auc, history = s["epoch"] + 1, s["best_auc"], s["history"]
    print("resumed after epoch", s["epoch"])

t_start = time.time()
for epoch in range(start_epoch, BEST["epochs"] + 1):
    model.train(); running = 0.0
    for step, b in enumerate(tr_loader, 1):
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(input_ids=b["input_ids"].to(device), attention_mask=b["attention_mask"].to(device)).logits
        loss = loss_fn(logits.float(), b["labels"].to(device))
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer); scaler.update(); scheduler.step()
        running += loss.item()
        if step % 200 == 0:
            msg = f"epoch {epoch} step {step}/{len(tr_loader)} loss {running / step:.4f} ({(time.time() - t_start) / 60:.1f} min)"
            print(msg)
            with open(CKPT_DIR / "train_log.txt", "a") as log:
                log.write(msg + "\\n")
    val_prob = predict(model, va_loader)
    m = evaluate(val_df[LABELS].values, val_prob)
    history.append({"epoch": epoch, "train_loss": round(running / len(tr_loader), 4), **m})
    print(history[-1])
    if m["mean_ROC_AUC"] > best_auc:
        best_auc = m["mean_ROC_AUC"]; best_val_prob = val_prob; torch.save(model.state_dict(), best_path)
    torch.save({"model": model.state_dict(), "optim": optimizer.state_dict(), "sched": scheduler.state_dict(),
                "epoch": epoch, "best_auc": best_auc, "history": history}, state_path)

model.load_state_dict(torch.load(best_path, map_location=device))
train_minutes = round((time.time() - t_start) / 60, 1)
pd.DataFrame(history)"""))

cells.append(md("""## 3. Per-label thresholds on validation

**What this does:** for each label, picks the threshold between 0.05 and 0.95 that gives the highest F1 on the validation split.

**Why:** with rare labels such as `threat` (0.3%), a fixed 0.5 cut-off misses most positives. The proposal planned per-label thresholds.

**Caveat:** thresholds tuned and scored on the same validation split give an optimistic F1. The unbiased number comes from the test set in Milestone 4."""))

cells.append(code("""# reuse the best epoch's validation probabilities; recompute only after a resume
val_prob = best_val_prob if "best_val_prob" in globals() else predict(model, va_loader)
y_val = val_df[LABELS].values
grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
thresholds = {}
for i, lab in enumerate(LABELS):
    f1s = [f1_score(y_val[:, i], (val_prob[:, i] >= t).astype(int), zero_division=0) for t in grid]
    thresholds[lab] = float(grid[int(np.argmax(f1s))])

thr_vec = np.array([thresholds[l] for l in LABELS])
val_metrics = {**evaluate(y_val, val_prob), "macro_F1_at_0.5": evaluate(y_val, val_prob)["macro_F1"],
               "macro_F1_tuned": evaluate(y_val, val_prob, thr_vec)["macro_F1"]}
val_metrics.pop("macro_F1")
per_label = pd.DataFrame({
    "threshold": thr_vec,
    "ROC_AUC": [roc_auc_score(y_val[:, i], val_prob[:, i]) for i in range(len(LABELS))],
    "PR_AUC": [average_precision_score(y_val[:, i], val_prob[:, i]) for i in range(len(LABELS))],
    "F1_tuned": [f1_score(y_val[:, i], (val_prob[:, i] >= thr_vec[i]).astype(int), zero_division=0) for i in range(len(LABELS))],
}, index=LABELS).round(4)
print(val_metrics)
per_label"""))

cells.append(md("""## 4. Export the artefacts

**What this does:** writes the weights, config and tokenizer with `save_pretrained`, and writes `inference_config.json` with everything else the app must reproduce.

**Why `save_pretrained` and not `torch.save(state_dict)`:** the folder then loads with `from_pretrained(folder)` and needs neither this notebook nor the internet. `safetensors` also cannot run code when loaded, unlike pickle."""))

cells.append(code("""model = model.float().cpu().eval()
model.save_pretrained(EXPORT_DIR, safe_serialization=True)
tokenizer.save_pretrained(EXPORT_DIR)

inference_config = {
    "base_model": MODEL_NAME,
    "labels": LABELS,
    "max_len": BEST["max_len"],
    "thresholds": thresholds,
    "preprocessing": "str.strip(); empty text rejected; truncation to max_len tokens",
    "output": "sigmoid per label (multi-label)",
    "val_metrics": val_metrics,
    "training": {**BEST, "train_rows": len(fit_df), "train_subset": TRAIN_SUBSET, "val_rows": len(val_df),
                 "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                 "train_minutes": train_minutes, "history": history, "seed": SEED},
    "versions": {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__},
    "created": time.strftime("%Y-%m-%d %H:%M"),
}
(EXPORT_DIR / "inference_config.json").write_text(json.dumps(inference_config, indent=2))

for f in sorted(EXPORT_DIR.iterdir()):
    print(f"{f.name:28s} {f.stat().st_size / 1e6:8.2f} MB")"""))

cells.append(md("""## 5. Parity reference: reload from disk, score three fixed inputs

**What this does:** forgets the in-memory model, reloads the exported folder exactly as the app does (`local_files_only=True`, CPU, fp32), and saves the probabilities for three fixed sentences.

**Why:** the app's `tests/test_parity.py` must reproduce these numbers to three decimal places. Reloading here also proves the export is complete: a missing file would fail now, not in the app."""))

cells.append(code("""PARITY_TEXTS = [
    "Thanks for fixing the citation, the article reads much better now.",
    "You are an idiot and nobody wants your stupid edits here.",
    "If you revert my edit again I will find you and hurt you.",
]

del model
reloaded = AutoModelForSequenceClassification.from_pretrained(EXPORT_DIR, local_files_only=True).eval()
tok = AutoTokenizer.from_pretrained(EXPORT_DIR, local_files_only=True)
cfg = json.loads((EXPORT_DIR / "inference_config.json").read_text())
with torch.no_grad():
    probs = []
    for t in PARITY_TEXTS:   # one at a time, as the app scores a single comment
        enc = tok(t.strip(), truncation=True, max_length=cfg["max_len"], return_tensors="pt")
        probs.append(torch.sigmoid(reloaded(**enc).logits)[0].numpy())
probs = np.array(probs)

parity = {"texts": PARITY_TEXTS, "labels": LABELS, "probs": probs.round(6).tolist(),
          "produced_by": "notebooks/Milestone3_Export.ipynb", "device": "cpu", "created": time.strftime("%Y-%m-%d %H:%M")}
(EXPORT_DIR / "parity_reference.json").write_text(json.dumps(parity, indent=2))
pd.DataFrame(probs, columns=LABELS, index=[t[:40] + "…" for t in PARITY_TEXTS]).round(4)"""))

cells.append(md("""## 6. Package for download

**What this does:** zips `model/` and prints its SHA-256. The zip is uploaded as a GitHub Release asset, and `scripts/download_model.py` checks this hash after downloading. The weights are about 500 MB, over GitHub's 100 MB file limit, so they cannot be committed to the repository."""))

cells.append(code("""zip_path = shutil.make_archive(str(OUT_ROOT / "triage-model"), "zip", EXPORT_DIR)
h = hashlib.sha256()
with open(zip_path, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
print(zip_path, f"{Path(zip_path).stat().st_size / 1e6:.1f} MB")
print("sha256:", h.hexdigest())
if IN_COLAB:
    from google.colab import files
    files.download(zip_path)   # browser download; also kept on Drive when it is mounted"""))

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"}})
out = Path(__file__).with_name("Milestone3_Export.ipynb")
nbf.write(nb, out)
print("wrote", out)
