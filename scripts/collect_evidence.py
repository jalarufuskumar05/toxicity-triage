"""Produce the Milestone 3 testing evidence from the running inference code.

    python scripts/collect_evidence.py            # writes docs/evidence/evidence.json and .md

1. Parity: app probabilities vs the notebook's parity_reference.json.
2. Unseen inputs: sentences written for this test (not from Jigsaw), plus a
   sample of HateCheck functional tests (Röttger et al., 2021) if the
   optional file data/hatecheck_sample.csv is present (scripts/fetch_hatecheck.py).
3. Invalid inputs: sent through the Flask routes; each must return a message.
4. CPU latency for one prediction: 1 warm-up, then median and p95 of 30 runs.
"""
from __future__ import annotations

import csv
import io
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from app import app  # noqa: E402
from inference import MODEL_DIR, get_predictor  # noqa: E402

OUT = ROOT / "docs" / "evidence"
OUT.mkdir(parents=True, exist_ok=True)

UNSEEN = [
    ("The new bus timetable starts on Monday, details are on the council website.", "clean"),
    ("Anyone who votes for that party is a brain-dead moron.", "insult"),
    ("I'm going to smash your face in when I see you at school tomorrow.", "threat"),
    ("I'm gay and proud of it, happy pride month everyone!", "clean (identity term)"),
    ("That boss fight absolutely killed me, I died like twenty times lol", "clean (slang)"),
    ("Women shouldn't be allowed to vote, they're far too emotional.", "identity hate, no slur"),
]


def cpu_name() -> str:
    if platform.system() == "Windows":
        try:
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "(Get-CimInstance Win32_Processor).Name"],
                                 capture_output=True, text=True, timeout=20).stdout.strip()
            if out:
                return out
        except Exception:
            pass
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def main():
    p = get_predictor()
    ev: dict = {"model": p.cfg.get("base_model"), "max_len": p.max_len, "thresholds": p.thresholds,
                "training": {k: v for k, v in p.cfg.get("training", {}).items() if k != "history"},
                "val_metrics": p.cfg.get("val_metrics")}

    # 1. parity
    ref = json.loads((MODEL_DIR / "parity_reference.json").read_text(encoding="utf-8"))
    parity = []
    for text, nb in zip(ref["texts"], ref["probs"]):
        app_p = p.probabilities([text.strip()])[0]
        parity.append({"text": text, "notebook": [round(x, 4) for x in nb],
                       "app": [round(float(x), 4) for x in app_p],
                       "max_abs_diff": float(np.abs(app_p - np.array(nb)).max())})
    ev["parity"] = {"labels": ref["labels"], "rows": parity,
                    "pass_3dp": all(r["max_abs_diff"] < 1e-3 for r in parity)}

    # 2. unseen inputs
    unseen = []
    for text, expect in UNSEEN:
        pr = p.predict(text)
        unseen.append({"text": text, "expected": expect, "flagged": pr.flagged, "top_label": pr.top_label,
                       "top_prob": pr.top_prob, "risk": pr.risk, "probs": pr.probs,
                       "highlights": [h["word"] for h in (pr.highlights or [])]})
    ev["unseen"] = unseen

    hc = ROOT / "data" / "hatecheck_sample.csv"
    if hc.exists():
        rows = list(csv.DictReader(hc.open(encoding="utf-8")))
        preds = p.predict_batch([r["test_case"] for r in rows])
        res = []
        for r, pr in zip(rows, preds):
            flagged = bool(pr.get("flagged"))
            res.append({"functionality": r["functionality"], "gold": r["label_gold"],
                        # no test_case text: dataset rows stay out of the repository
                        "target": r.get("target_ident"),
                        "flagged": flagged, "correct": flagged == (r["label_gold"] == "hateful"),
                        "top": pr.get("top_label"), "p": pr.get("top_prob")})
        by_f: dict = {}
        for x in res:
            by_f.setdefault(x["functionality"], []).append(x["correct"])
        ev["hatecheck"] = {"n": len(res), "accuracy": round(sum(x["correct"] for x in res) / len(res), 3),
                           "by_functionality": {k: round(sum(v) / len(v), 2) for k, v in sorted(by_f.items())},
                           "examples": res}

    # 3. invalid inputs, through the real Flask routes
    c = app.test_client()
    invalid = []
    for name, call in [
        ("empty text", lambda: c.post("/api/predict", json={"text": ""})),
        ("whitespace only", lambda: c.post("/api/predict", json={"text": "   \n  "})),
        ("6,000 characters", lambda: c.post("/api/predict", json={"text": "a" * 6000})),
        ("digits and symbols only", lambda: c.post("/api/predict", json={"text": "12345 ?!"})),
        ("image uploaded as a thread (photo.png)", lambda: c.post("/api/batch", content_type="multipart/form-data",
                                                               data={"file": (io.BytesIO(b"\x89PNG\r\n\x1a\n"), "photo.png")})),
        ("CSV without a text column", lambda: c.post("/api/batch", content_type="multipart/form-data",
                                                     data={"file": (io.BytesIO(b"id,score\n1,2\n"), "data.csv")})),
        ("UTF-16 CSV", lambda: c.post("/api/batch", content_type="multipart/form-data",
                                      data={"file": (io.BytesIO("comment_text\nhi".encode("utf-16")), "x.csv")})),
    ]:
        r = call()
        invalid.append({"input": name, "status": r.status_code, "message": r.get_json().get("error")})
    ev["invalid"] = invalid

    # 4. latency on this CPU
    text = "You are an idiot and nobody wants your stupid edits here."
    p.predict(text, explain=False)  # warm-up
    t_plain, t_explain = [], []
    for _ in range(30):
        t0 = time.perf_counter(); p.predict(text, explain=False); t_plain.append((time.perf_counter() - t0) * 1000)
    for _ in range(10):
        t0 = time.perf_counter(); p.predict(text, explain=True); t_explain.append((time.perf_counter() - t0) * 1000)
    t0 = time.perf_counter()
    from inference import Predictor
    Predictor()
    load_s = time.perf_counter() - t0
    ev["latency"] = {"cpu": cpu_name(), "threads": torch.get_num_threads(), "runs": 30,
                     "median_ms": round(statistics.median(t_plain), 1),
                     "p95_ms": round(float(np.percentile(t_plain, 95)), 1),
                     "median_ms_with_explanation": round(statistics.median(t_explain), 1),
                     "model_load_s": round(load_s, 2),
                     "torch": torch.__version__, "python": platform.python_version()}

    (OUT / "evidence.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")
    write_markdown(ev)
    print(json.dumps({k: ev[k] for k in ("parity", "latency")}, indent=2))
    print("wrote", OUT / "evidence.json")


def write_markdown(ev):
    L = ev["parity"]["labels"]
    md = ["# Milestone 3 testing evidence", "",
          f"Model: {ev['model']}, max_len {ev['max_len']}. Generated by `scripts/collect_evidence.py`.", "",
          "## Parity (notebook vs app)", "",
          "| input | source | " + " | ".join(L) + " |", "|---|---|" + "---|" * len(L)]
    for r in ev["parity"]["rows"]:
        md.append(f"| {r['text'][:45]} | notebook | " + " | ".join(f"{v:.4f}" for v in r["notebook"]) + " |")
        md.append(f"| | app | " + " | ".join(f"{v:.4f}" for v in r["app"]) + f" |")
    md += ["", f"Pass at 3 d.p.: **{ev['parity']['pass_3dp']}**", "", "## Unseen inputs", "",
           "| input | expected | flagged | top label (p) |", "|---|---|---|---|"]
    for u in ev["unseen"]:
        md.append(f"| {u['text']} | {u['expected']} | {', '.join(u['flagged']) or 'none'} | {u['top_label']} ({u['top_prob']:.3f}) |")
    if "hatecheck" in ev:
        md += ["", f"HateCheck sample: {ev['hatecheck']['n']} cases, accuracy {ev['hatecheck']['accuracy']}", ""]
        md += [f"- {k}: {v}" for k, v in ev["hatecheck"]["by_functionality"].items()]
    md += ["", "## Invalid inputs", "", "| input | HTTP | message |", "|---|---|---|"]
    md += [f"| {i['input']} | {i['status']} | {i['message']} |" for i in ev["invalid"]]
    t = ev["latency"]
    md += ["", "## CPU latency", "",
           f"{t['cpu']}, {t['threads']} threads, torch {t['torch']}: median **{t['median_ms']} ms** per prediction "
           f"(p95 {t['p95_ms']} ms, {t['runs']} runs after one warm-up); with word highlights {t['median_ms_with_explanation']} ms; "
           f"model load {t['model_load_s']} s."]
    (OUT / "evidence.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
