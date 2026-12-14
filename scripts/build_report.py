"""Build the Milestone 3 report (HTML -> PDF) from the real evidence files.

    python scripts/collect_evidence.py      # first
    python scripts/build_report.py          # writes docs/Milestone3_Report.html and .pdf (PDF via Edge/Chrome headless)
"""
from __future__ import annotations

import html
import os
import json
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
EV = json.loads((DOCS / "evidence" / "evidence.json").read_text(encoding="utf-8"))
MODEL_DIR = Path(os.environ.get("MODEL_DIR", ROOT / "model"))
CFG = json.loads((MODEL_DIR / "inference_config.json").read_text(encoding="utf-8"))
REPO = "https://github.com/jalarufuskumar05/toxicity-triage"
COLAB = json.loads((ROOT / "model_manifest.json").read_text(encoding="utf-8")).get("colab", "")
LABELS = EV["parity"]["labels"]
SHORT = {"toxic": "tox", "severe_toxic": "sev", "obscene": "obs", "threat": "thr", "insult": "ins", "identity_hate": "idh"}
e = html.escape


def readme_commands() -> str:
    """The 'Option B' commands, copied from the README so the two cannot drift apart."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    sec = text.split("### Option B", 1)[1].split("### Run the tests", 1)[0]
    blocks = re.findall(r"```(\w+)\n(.*?)```", sec, re.S)
    out = []
    for lang, body in blocks:
        prefix = "# Windows PowerShell\n" if lang == "powershell" else ""
        out.append(prefix + body.strip())
    return "\n".join(out)


def table(headers, rows, cls=""):
    h = "".join(f"<th>{x}</th>" for x in headers)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>'


def main():
    tr = CFG["training"]
    vm = CFG["val_metrics"]
    lat = EV["latency"]
    files = sorted(MODEL_DIR.iterdir())
    art_rows = [[f"<code>{f.name}</code>", f"{f.stat().st_size / 1e6:,.1f} MB"] for f in files if f.is_file()]

    parity_rows = []
    for r in EV["parity"]["rows"]:
        parity_rows.append([e(r["text"]), "notebook"] + [f"{v:.4f}" for v in r["notebook"]] + [""])
        parity_rows.append(["", "app"] + [f"{v:.4f}" for v in r["app"]] + [f"{r['max_abs_diff']:.1e}"])

    unseen_rows = [[e(u["text"]), e(u["expected"]), e(", ".join(u["flagged"]) or "none"),
                    f"{u['top_label']} {u['top_prob']:.3f}"] for u in EV["unseen"]]
    invalid_rows = [[e(i["input"]), str(i["status"]), e(i["message"])] for i in EV["invalid"]]

    hc_html = ""
    if "hatecheck" in EV:
        hc = EV["hatecheck"]
        items = ", ".join(f"{k.replace('_', ' ')} {v:.2f}" for k, v in hc["by_functionality"].items())
        hc_html = (f"<p>As a wider out-of-domain check, {hc['n']} HateCheck functional tests (Röttger et al., 2021; "
                   f"Twitter-style sentences, not Jigsaw) were scored through the same inference module. A case counts "
                   f"as correct when the app flags a hateful case or leaves a non-hateful case unflagged. Accuracy "
                   f"<b>{hc['accuracy']:.2f}</b>. Per functionality: {e(items)}.</p>")

    gpu = tr.get("gpu") or tr.get("device")
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>Milestone 3 – Application and testing</title>
<style>
@page {{ size: A4; margin: 16mm 15mm 16mm 15mm; }}
body {{ font: 10pt/1.45 "Segoe UI", Arial, sans-serif; color: #15171c; }}
h1 {{ font-size: 18pt; margin: 0 0 2px; letter-spacing: -.01em; }}
h2 {{ font-size: 12.5pt; margin: 16px 0 6px; padding-bottom: 3px; border-bottom: 1.5px solid #15171c; }}
h3 {{ font-size: 10.5pt; margin: 10px 0 4px; }}
p {{ margin: 0 0 6px; }}
.meta {{ color: #555; font-size: 9pt; margin-bottom: 8px; }}
.meta a {{ color: #2f5bea; }}
table {{ border-collapse: collapse; width: 100%; margin: 4px 0 8px; font-size: 8.6pt; page-break-inside: avoid; }}
th, td {{ border-bottom: 1px solid #ddd; padding: 3px 5px; text-align: left; vertical-align: top; }}
th {{ background: #f2efe7; font-weight: 600; }}
table.num td:nth-child(n+3) {{ font-family: Consolas, monospace; text-align: right; }}
code, pre {{ font-family: Consolas, monospace; font-size: 8.4pt; }}
pre {{ background: #f5f5f2; border: 1px solid #e3e1db; padding: 6px 8px; border-radius: 4px; white-space: pre-wrap; margin: 4px 0 8px; page-break-inside: avoid; }}
figure {{ margin: 6px 0 10px; page-break-inside: avoid; }}
figcaption {{ font-size: 8.6pt; color: #555; margin-top: 3px; }}
.shots {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
.shots img {{ width: 100%; border: 1px solid #ccc; border-radius: 4px; }}
.diagram {{ width: 100%; }}
.note {{ background: #f2efe7; padding: 6px 9px; border-left: 3px solid #2f5bea; font-size: 9pt; }}
.pass {{ color: #1f8a5b; font-weight: 700; }}
</style></head><body>

<h1>Milestone 3: the application and its testing</h1>
<p class="meta">Triage, a toxic comment review assistant · Rufus Kumar Jala (A00093378) · CMP-L016-0 Deep Learning Applications · December 2026<br>
Repository: <a href="{REPO}">{REPO}</a>{f' · Colab notebook: <a href="{COLAB}">{COLAB}</a>' if COLAB else ''}</p>

<h2>1. The export</h2>
<p>The model is RoBERTa-base with a six-output sigmoid head, fine-tuned in Colab on {tr['train_rows']:,} Jigsaw training comments
({gpu}, {tr['epochs']} epoch{'s' if tr['epochs'] != 1 else ''}, max length {CFG['max_len']} tokens, learning rate {tr['lr']}, batch {tr['batch_size']}, seed {tr['seed']}).
The notebook <code>notebooks/Milestone3_Export.ipynb</code> picks the epoch with the best validation mean ROC-AUC, tunes one threshold per label
on the validation split ({tr['val_rows']:,} comments; the test set is not used), and writes the folder below. Validation results with these
weights: mean ROC-AUC <b>{vm['mean_ROC_AUC']:.4f}</b>, mean PR-AUC {vm['mean_PR_AUC']:.4f}, macro-F1 {vm['macro_F1_at_0.5']:.4f} at 0.5 and
{vm['macro_F1_tuned']:.4f} with the tuned thresholds (optimistic, because they were tuned on the same split).</p>
{table(['Artefact that leaves Colab', 'Size'], art_rows)}
<p>Every file is needed. <code>model.safetensors</code> and <code>config.json</code> rebuild the network; the tokenizer files make sure text splits into
the same tokens as in training; <code>inference_config.json</code> holds what the notebook knew and the app must repeat (label order, <code>max_len</code>,
thresholds, the <code>.strip()</code> preprocessing, library versions); <code>parity_reference.json</code> holds the notebook's probabilities for the parity check.
The code that writes them:</p>
<pre>model = model.float().cpu().eval()
model.save_pretrained(EXPORT_DIR, safe_serialization=True)      # weights + config (id2label, problem_type)
tokenizer.save_pretrained(EXPORT_DIR)                            # exact tokenizer
(EXPORT_DIR / "inference_config.json").write_text(json.dumps(inference_config, indent=2))
# reload from disk exactly as the app does, then score three fixed inputs
reloaded = AutoModelForSequenceClassification.from_pretrained(EXPORT_DIR, local_files_only=True).eval()
(EXPORT_DIR / "parity_reference.json").write_text(json.dumps(parity, indent=2))
shutil.make_archive(OUT_ROOT / "triage-model", "zip", EXPORT_DIR)  # published as a GitHub Release asset</pre>
<p>The weights are about 500 MB, over GitHub's 100 MB file limit, so the zip is attached to a GitHub Release. <code>scripts/download_model.py</code>
downloads it once and checks its SHA-256. After that the app runs offline.</p>

<h2>2. The design</h2>
<figure><svg class="diagram" viewBox="0 0 760 150" xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, Arial" font-size="11">
<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="#15171c"/></marker></defs>
<g stroke="#15171c" stroke-width="1.3" fill="#fff">
<rect x="5" y="20" width="160" height="72" rx="8"/><rect x="200" y="20" width="160" height="72" rx="8"/>
<rect x="395" y="20" width="170" height="72" rx="8" fill="#eef2ff"/><rect x="600" y="20" width="155" height="72" rx="8" fill="#f2efe7"/></g>
<g stroke="#15171c" stroke-width="1.3" marker-end="url(#a)"><line x1="165" y1="48" x2="198" y2="48"/><line x1="360" y1="48" x2="393" y2="48"/><line x1="565" y1="48" x2="598" y2="48"/></g>
<g stroke="#888" stroke-width="1.1" stroke-dasharray="4 3" marker-end="url(#a)"><line x1="598" y1="68" x2="567" y2="68"/><line x1="393" y1="68" x2="362" y2="68"/><line x1="198" y1="68" x2="167" y2="68"/></g>
<g font-weight="700" font-size="12"><text x="15" y="40">Browser</text><text x="210" y="40">Flask route</text><text x="405" y="40">Inference module</text><text x="610" y="40">Model</text></g>
<g fill="#444"><text x="15" y="58">templates/index.html</text><text x="15" y="72">static/js/app.js, css</text><text x="15" y="86">fetch() JSON / upload</text>
<text x="210" y="58">app.py</text><text x="210" y="72">/api/predict, /api/batch</text><text x="210" y="86">checks input, no model code</text>
<text x="405" y="58">inference.py: validate, strip</text><text x="405" y="72">tokenise ({CFG['max_len']}), sigmoid,</text><text x="405" y="86">thresholds, word saliency</text>
<text x="610" y="58">model/ (loaded once,</text><text x="610" y="72">local_files_only, CPU,</text><text x="610" y="86">fp32 RoBERTa-base)</text></g>
<text x="5" y="118" fill="#444">Solid arrows: request (text or CSV). Dashed arrows: response (six probabilities, flagged labels, risk, highlighted words, or an error message).</text>
<text x="5" y="136" fill="#444">The route never touches the model; the inference module never touches HTTP. The same module is used by the tests and the evidence script.</text>
</svg><figcaption>Figure 1. Browser → Flask route → inference module → model.</figcaption></figure>
<p><b>Browser</b> (<code>templates/</code>, <code>static/</code>): plain HTML, CSS and JavaScript with no CDNs or web fonts, so the page works offline. It sends
one comment as JSON or a thread as a CSV/TXT upload, and draws the result. <b>Flask route</b> (<code>app.py</code>): parses the request, rejects wrong file types,
non-UTF-8 files and missing columns, and turns every <code>InputError</code> into a 400 response with a message. <b>Inference module</b> (<code>inference.py</code>):
loads the model once at start-up, applies the training preprocessing, truncates to {CFG['max_len']} tokens, applies the sigmoid and the per-label thresholds,
assigns a risk level, and computes gradient × input saliency for the highest-scoring label. <b>Model</b> (<code>model/</code>): the exported folder, read with
<code>local_files_only=True</code>.</p>

<h2>3. The interface</h2>
<div class="shots">
<figure><img src="screenshots/input.png" alt="Input screen"><figcaption>Figure 2. Input: a comment typed into the analyser.</figcaption></figure>
<figure><img src="screenshots/result.png" alt="Result screen"><figcaption>Figure 3. Result: verdict, confidence, six scores against their thresholds, highlighted words, and the statement of purpose.</figcaption></figure>
</div>
<figure><img src="screenshots/queue.png" alt="Review queue" style="width:100%;border:1px solid #ccc;border-radius:4px"><figcaption>Figure 4. Review queue: an uploaded thread sorted by risk. The empty row is skipped with a message.</figcaption></figure>
<p class="note"><b>Statement shown with every result:</b> “A triage aid that ranks comments for a human moderator to review. It is not a judge, and it should not remove
anything automatically. It was trained on Wikipedia talk-page comments, so slang, reclaimed words and dialect can be misread.”</p>

<h2>4. Testing evidence</h2>
<h3>4.1 Parity check</h3>
<p>The same three inputs were scored by the notebook (after reloading the export from disk, on CPU) and by the app's inference module on this laptop.
Agreement to three decimal places: <span class="pass">{'PASS' if EV['parity']['pass_3dp'] else 'FAIL'}</span>
(largest absolute difference {max(r['max_abs_diff'] for r in EV['parity']['rows']):.1e}). <code>tests/test_parity.py</code> asserts this on every run.</p>
{table(['Input', 'Source'] + [SHORT[l] for l in LABELS] + ['max |Δ|'], parity_rows, 'num')}

<h3>4.2 Unseen inputs (not from the dataset)</h3>
<p>Sentences written for this test. “Expected” is my own reading of each sentence, not a dataset label.</p>
{table(['Input', 'Expected', 'Flagged (above threshold)', 'Top label, p'], unseen_rows)}
{hc_html}

<h3>4.3 Invalid inputs</h3>
<p>Each was sent through the real Flask routes (<code>app.test_client()</code>). None crashed; each returned HTTP 400 or 413 with a message that the
interface shows in a red alert. <code>tests/test_app.py</code> covers the same cases.</p>
{table(['Input', 'HTTP', 'Message shown'], invalid_rows)}

<h3>4.4 Time for one prediction on CPU</h3>
<p>{e(lat['cpu'])}, {lat['threads']} PyTorch threads, Python {lat['python']}, torch {lat['torch']}. After one warm-up call, {lat['runs']} single-comment
predictions took a median of <b>{lat['median_ms']} ms</b> (95th percentile {lat['p95_ms']} ms). With the word highlights, which add a backward
pass, the median was {lat['median_ms_with_explanation']} ms. Loading the model at start-up took {lat['model_load_s']} s, once.</p>

<h2>5. How to run it</h2>
<p>These are the commands in the README, copied from it by the script that builds this report, so they match exactly. In GitHub Codespaces the same
steps run automatically (<code>.devcontainer/devcontainer.json</code>), and the app opens on port 5000.</p>
<pre>{e(readme_commands())}</pre>
<p>Then open <code>http://localhost:5000</code>. To repeat the tests: <code>pytest -v</code> and <code>python scripts/collect_evidence.py</code>.</p>
</body></html>"""
    out = DOCS / "Milestone3_Report.html"
    out.write_text(page, encoding="utf-8")
    print("wrote", out)

    browser = next((p for p in [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        shutil.which("chromium"), shutil.which("google-chrome"), shutil.which("msedge"),
    ] if p and Path(p).exists()), None)
    if browser:
        pdf = DOCS / "Milestone3_Report.pdf"
        subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={pdf}", out.resolve().as_uri()], check=True, timeout=120)
        print("wrote", pdf)


if __name__ == "__main__":
    main()
