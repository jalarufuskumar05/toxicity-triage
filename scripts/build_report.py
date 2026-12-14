"""Build the Milestone 3 report from the real evidence, as PDF and Word.

    python scripts/collect_evidence.py      # first: writes docs/evidence/evidence.json
    python scripts/build_report.py          # writes docs/Milestone3_Report.{html,pdf,docx}

The content is written once (BLOCKS) and rendered twice, so the PDF and the
Word file cannot disagree. Inline markup: **bold** and `code`.
The PDF and the diagram PNG are made with headless Edge or Chrome.
"""
from __future__ import annotations

import html
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
FIG = DOCS / "figures"
SHOTS = DOCS / "screenshots"
MODEL_DIR = Path(os.environ.get("MODEL_DIR", ROOT / "model"))
EV = json.loads((DOCS / "evidence" / "evidence.json").read_text(encoding="utf-8"))
CFG = json.loads((MODEL_DIR / "inference_config.json").read_text(encoding="utf-8"))
MANIFEST = json.loads((ROOT / "model_manifest.json").read_text(encoding="utf-8"))
REPO = "https://github.com/jalarufuskumar05/toxicity-triage"
COLAB = MANIFEST.get("colab", "")
EXECUTED_NB = "notebooks/Milestone3_Export_executed.ipynb"  # downloaded from Colab after the run
AUTHOR, STUDENT_ID = "Rufus Kumar Jala", "A00093378"
LABELS = EV["parity"]["labels"]
SHORT = {"toxic": "tox", "severe_toxic": "sev", "obscene": "obs", "threat": "thr", "insult": "ins", "identity_hate": "idh"}

BROWSER = next((p for p in [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    shutil.which("msedge"), shutil.which("google-chrome"), shutil.which("chromium"),
] if p and Path(p).exists()), None)


# --------------------------------------------------------------------------- content
def readme_commands() -> list[str]:
    """The 'Option B' commands, copied from the README so the two cannot drift apart."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    sec = text.split("### Option B", 1)[1].split("### Run the tests", 1)[0]
    lines = []
    for lang, body in re.findall(r"```(\w+)\n(.*?)```", sec, re.S):
        if lang == "powershell":
            lines.append("# Windows (PowerShell):")
        elif "source .venv" in body:
            lines.append("# macOS / Linux:")
        lines += body.strip().splitlines()
    return lines


def design_svg() -> str:
    L = CFG["max_len"]
    return f"""<svg viewBox="0 0 760 150" width="1520" height="300" xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, Arial" font-size="11">
<rect width="760" height="150" fill="#fff"/>
<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="#15171c"/></marker></defs>
<g stroke="#15171c" stroke-width="1.3" fill="#fff">
<rect x="5" y="20" width="160" height="72" rx="8"/><rect x="200" y="20" width="160" height="72" rx="8"/>
<rect x="395" y="20" width="170" height="72" rx="8" fill="#eef2ff"/><rect x="600" y="20" width="155" height="72" rx="8" fill="#f2efe7"/></g>
<g stroke="#15171c" stroke-width="1.3" marker-end="url(#a)"><line x1="165" y1="48" x2="198" y2="48"/><line x1="360" y1="48" x2="393" y2="48"/><line x1="565" y1="48" x2="598" y2="48"/></g>
<g stroke="#888" stroke-width="1.1" stroke-dasharray="4 3" marker-end="url(#a)"><line x1="598" y1="68" x2="567" y2="68"/><line x1="393" y1="68" x2="362" y2="68"/><line x1="198" y1="68" x2="167" y2="68"/></g>
<g font-weight="700" font-size="12" fill="#15171c"><text x="15" y="40">Browser</text><text x="210" y="40">Flask route</text><text x="405" y="40">Inference module</text><text x="610" y="40">Model</text></g>
<g fill="#444"><text x="15" y="58">templates/index.html</text><text x="15" y="72">static/js/app.js, css</text><text x="15" y="86">fetch() JSON / upload</text>
<text x="210" y="58">app.py</text><text x="210" y="72">/api/predict, /api/batch</text><text x="210" y="86">checks input, no model code</text>
<text x="405" y="58">inference.py: validate, strip</text><text x="405" y="72">tokenise ({L}), sigmoid,</text><text x="405" y="86">thresholds, word saliency</text>
<text x="610" y="58">model/ (loaded once,</text><text x="610" y="72">local_files_only, CPU,</text><text x="610" y="86">fp32 RoBERTa-base)</text></g>
<text x="5" y="118" fill="#444">Solid arrows: request (text or CSV). Dashed arrows: response (six probabilities, flagged labels, risk, highlighted words, or an error message).</text>
<text x="5" y="136" fill="#444">The route never touches the model; the inference module never touches HTTP. The tests and the evidence script use the same module.</text>
</svg>"""


def blocks() -> list[tuple]:
    tr, vm, lat = CFG["training"], CFG["val_metrics"], EV["latency"]
    gpu = tr.get("gpu") or tr.get("device")
    files = [f for f in sorted(MODEL_DIR.iterdir()) if f.is_file()]
    par = EV["parity"]
    max_diff = max(r["max_abs_diff"] for r in par["rows"])
    B: list[tuple] = []
    add = B.append

    add(("h1", "1. The export"))
    add(("p", f"The model is RoBERTa-base with a six-output sigmoid head, fine-tuned in Colab on {tr['train_rows']:,} Jigsaw training "
              f"comments ({gpu}, {tr['epochs']} epoch{'s' if tr['epochs'] != 1 else ''}, maximum length {CFG['max_len']} tokens, learning rate "
              f"{tr['lr']}, batch size {tr['batch_size']}, seed {tr['seed']}). The notebook `notebooks/Milestone3_Export.ipynb` keeps the epoch "
              f"with the best validation mean ROC-AUC, tunes one threshold per label on the validation split ({tr['val_rows']:,} comments; the "
              f"test set is not used) and writes the folder below. Validation results for these weights: mean ROC-AUC "
              f"**{vm['mean_ROC_AUC']:.4f}**, mean PR-AUC {vm['mean_PR_AUC']:.4f}, macro-F1 {vm['macro_F1_at_0.5']:.4f} at a 0.5 threshold "
              f"and {vm['macro_F1_tuned']:.4f} with the tuned thresholds. The tuned figure is optimistic, because the thresholds were chosen on the same split."))
    add(("table", ["Artefact that leaves Colab", "Size", "Why the app needs it"], [
        [f"`{f.name}`", (f"{f.stat().st_size / 1e6:,.1f} MB" if f.stat().st_size >= 1e6 else f"{f.stat().st_size / 1e3:,.1f} KB"), {
            "model.safetensors": "the fine-tuned weights (fp32)",
            "config.json": "rebuilds the network: id2label, problem_type",
            "tokenizer.json": "the exact tokenizer used in training",
            "tokenizer_config.json": "tokenizer settings",
            "inference_config.json": "label order, max_len, thresholds, preprocessing, versions",
            "parity_reference.json": "notebook probabilities for the parity check",
        }.get(f.name, "tokenizer vocabulary and settings")] for f in files], [2.2, 0.9, 3.4]))
    add(("p", "The code in the notebook that writes them:"))
    add(("code", [
        "model = model.float().cpu().eval()",
        "model.save_pretrained(EXPORT_DIR, safe_serialization=True)   # weights + config",
        "tokenizer.save_pretrained(EXPORT_DIR)                         # exact tokenizer",
        '(EXPORT_DIR / "inference_config.json").write_text(json.dumps(inference_config, indent=2))',
        "# reload from disk exactly as the app does, then score three fixed inputs",
        "reloaded = AutoModelForSequenceClassification.from_pretrained(EXPORT_DIR, local_files_only=True)",
        '(EXPORT_DIR / "parity_reference.json").write_text(json.dumps(parity, indent=2))',
        'shutil.make_archive(OUT_ROOT / "triage-model", "zip", EXPORT_DIR)   # -> GitHub Release asset',
    ]))
    add(("p", "The weights are about 500 MB, over GitHub's 100 MB file limit, so the zip is attached to a GitHub Release. "
              "`scripts/download_model.py` downloads it once and checks its SHA-256. After that the application runs without the internet."))

    add(("h1", "2. The design"))
    add(("figure", "design", "Figure 1. Browser → Flask route → inference module → model.", 1.0))
    add(("p", "**Browser** (`templates/`, `static/`): plain HTML, CSS and JavaScript with no CDNs or web fonts, so the page works offline. It sends one "
              "comment as JSON, or a thread as a CSV or TXT upload, and draws the result. **Flask route** (`app.py`): parses the request, rejects wrong "
              "file types, non-UTF-8 files and missing columns, and turns every input error into an HTTP 400 response with a message. It holds no model "
              "code. **Inference module** (`inference.py`): loads the model once at start-up, applies the training preprocessing (`.strip()`), truncates "
              f"to {CFG['max_len']} tokens, applies the sigmoid and the per-label thresholds, assigns a risk level, and computes gradient × input saliency "
              "for the highest-scoring label. **Model** (`model/`): the exported folder, read with `local_files_only=True` on the CPU in fp32."))

    add(("h1", "3. The interface"))
    add(("figure2", ["input", "result"], ["Figure 2. Input: a comment in the analyser.",
                                          "Figure 3. Result: verdict, confidence, six scores against their thresholds, and the words that drove the score."]))
    add(("figure", "queue", "Figure 4. Review queue: an uploaded thread sorted by risk. The empty row is skipped with a message.", 1.0))
    add(("p", "**Statement shown under every result:** “A triage aid that ranks comments for a human moderator to review. It is not a judge, and it should "
              "not remove anything automatically. It was trained on Wikipedia talk-page comments, so slang, reclaimed words and dialect can be misread.”"))

    add(("h1", "4. Testing evidence"))
    add(("h2", "4.1 Parity check"))
    add(("p", f"The same three inputs were scored by the notebook (after reloading the export from disk, on CPU) and by the application's inference "
              f"module on this laptop. They agree to three decimal places: **{'PASS' if par['pass_3dp'] else 'FAIL'}**, largest absolute difference "
              f"{max_diff:.1e}. `tests/test_parity.py` checks this on every run."))
    rows = []
    for r in par["rows"]:
        rows.append([r["text"], "notebook"] + [f"{v:.4f}" for v in r["notebook"]])
        rows.append(["", "app"] + [f"{v:.4f}" for v in r["app"]])
    add(("table", ["Input", "Source"] + [SHORT[l] for l in LABELS], rows, [2.5, 0.75] + [0.54] * 6))
    add(("p", "Columns: tox = toxic, sev = severe_toxic, obs = obscene, thr = threat, ins = insult, idh = identity_hate.", "small"))

    add(("h2", "4.2 Unseen inputs (not from the dataset)"))
    add(("p", "Sentences written for this test. “Expected” is my own reading of each sentence, not a dataset label."))
    add(("table", ["Input", "Expected", "Flagged (above threshold)", "Top label, p"],
         [[u["text"], u["expected"], ", ".join(u["flagged"]) or "none", f"{u['top_label']} {u['top_prob']:.3f}"] for u in EV["unseen"]],
         [3.1, 1.3, 1.3, 0.9]))
    fp = [u for u in EV["unseen"] if u["expected"].startswith("clean") and u["flagged"]]
    fn = [u for u in EV["unseen"] if not u["expected"].startswith("clean") and not u["flagged"]]
    ok = len(EV["unseen"]) - len(fp) - len(fn)
    note = f"{ok} of {len(EV['unseen'])} results match my reading."
    if fp:
        note += " False positive: " + "; ".join(f"“{u['text']}” ({u['top_label']} {u['top_prob']:.2f})" for u in fp) + \
                ", where violent words are used as gaming slang, a domain the Wikipedia training data does not cover."
    if fn:
        note += " Missed: " + "; ".join(f"“{u['text']}” (highest {u['top_label']} {u['top_prob']:.2f})" for u in fn) + \
                ", which is hateful without any insult or slur: implicit hate, which a model that leans on insult and slur words is expected to miss."
    add(("p", note))
    if "hatecheck" in EV:
        hc = EV["hatecheck"]
        weak = sorted(hc["by_functionality"].items(), key=lambda kv: kv[1])[:3]
        add(("p", f"A wider out-of-domain check: {hc['n']} HateCheck functional tests (Röttger et al., 2021; not part of Jigsaw) went through the "
                  f"same inference module. A case counts as correct when a hateful case is flagged or a non-hateful case is left unflagged. Accuracy "
                  f"**{hc['accuracy']:.2f}**. The weakest functionalities were " +
                  ", ".join(f"`{k}` ({v:.2f})" for k, v in weak) + ". These match the limits stated in the interface."))

    add(("h2", "4.3 Invalid inputs"))
    add(("p", "Each was sent through the real Flask routes. None crashed; each returned an HTTP error with a message, which the interface shows in a red "
              "alert. `tests/test_app.py` covers the same cases."))
    add(("table", ["Input", "HTTP", "Message shown to the user"],
         [[i["input"], str(i["status"]), i["message"]] for i in EV["invalid"]], [2.0, 0.5, 4.0]))

    add(("h2", "4.4 Time for one prediction on CPU"))
    add(("p", f"{lat['cpu']}, {lat['threads']} PyTorch threads, Python {lat['python']}, torch {lat['torch']}. After one warm-up call, "
              f"{lat['runs']} single-comment predictions took a median of **{lat['median_ms']} ms** (95th percentile {lat['p95_ms']} ms). With the word "
              f"highlights, which add a backward pass, the median was {lat['median_ms_with_explanation']} ms. Loading the model at start-up took "
              f"{lat['model_load_s']} s, once."))

    add(("h1", "5. How to run it"))
    add(("p", "These are the README's commands. The script that builds this report copies them from the README, so they match exactly."))
    add(("code", readme_commands()))
    add(("p", "Then open http://localhost:5000. To repeat the tests: `pytest -v`, then `python scripts/collect_evidence.py`. "
              "A fresh clone set up with these commands passed all 15 tests with the internet switched off."))
    add(("p", "**GitHub Codespaces.** The README's **Open in GitHub Codespaces** button builds the container from "
              "`.devcontainer/devcontainer.json`, which installs the requirements, downloads and checks the model, and starts the app on "
              "port 5000 with no manual steps. Figure 5 is from a codespace created that way: the model folder is in place, the app answers, "
              "and the 15 tests pass on the codespace's CPU."))
    add(("figure", "codespace_terminal", "Figure 5. The same repository running in GitHub Codespaces: model downloaded, app healthy, 15 tests passed.", 1.0))
    return B


# --------------------------------------------------------------------------- HTML / PDF
def inline_html(s: str) -> str:
    s = html.escape(s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    return re.sub(r"`(.+?)`", r"<code>\1</code>", s)


def to_html(B) -> str:
    out = []
    for b in B:
        kind = b[0]
        if kind == "h1":
            out.append(f"<h2>{inline_html(b[1])}</h2>")
        elif kind == "h2":
            out.append(f"<h3>{inline_html(b[1])}</h3>")
        elif kind == "p":
            cls = ' class="small"' if len(b) > 2 else ""
            out.append(f"<p{cls}>{inline_html(b[1])}</p>")
        elif kind == "code":
            out.append("<pre>" + html.escape("\n".join(b[1])) + "</pre>")
        elif kind == "table":
            head, rows, widths = b[1], b[2], b[3]
            tot = sum(widths)
            cols = "".join(f'<col style="width:{w / tot * 100:.1f}%">' for w in widths)
            h = "".join(f"<th>{inline_html(x)}</th>" for x in head)
            body = "".join("<tr>" + "".join(f"<td>{inline_html(c)}</td>" for c in r) + "</tr>" for r in rows)
            out.append(f"<table><colgroup>{cols}</colgroup><thead><tr>{h}</tr></thead><tbody>{body}</tbody></table>")
        elif kind == "figure":
            name, cap = b[1], b[2]
            src = f"figures/{name}.svg" if name == "design" else f"screenshots/{name}.png"
            out.append(f'<figure><img src="{src}" class="wide"><figcaption>{inline_html(cap)}</figcaption></figure>')
        elif kind == "figure2":
            cells = "".join(f'<figure><img src="screenshots/{n}.png"><figcaption>{inline_html(c)}</figcaption></figure>'
                            for n, c in zip(b[1], b[2]))
            out.append(f'<div class="shots">{cells}</div>')
    return "\n".join(out)


CSS = """
@page { size: A4; margin: 15mm 15mm 16mm 15mm;
  @bottom-center { content: "Rufus Kumar Jala · A00093378 · Milestone 3 · page " counter(page); font: 8pt "Segoe UI", Arial; color: #666; } }
body { font: 10pt/1.45 "Segoe UI", Arial, sans-serif; color: #15171c; }
h1 { font-size: 18pt; margin: 0 0 2px; }
h2 { font-size: 12.5pt; margin: 14px 0 6px; padding-bottom: 3px; border-bottom: 1.5px solid #15171c; break-after: avoid; }
h3 { font-size: 10.5pt; margin: 10px 0 4px; break-after: avoid; }
p { margin: 0 0 6px; } p.small { font-size: 8.5pt; color: #555; }
.meta { color: #444; font-size: 9pt; margin-bottom: 8px; } .meta a { color: #2f5bea; }
table { border-collapse: collapse; width: 100%; margin: 4px 0 8px; font-size: 8.6pt; break-inside: avoid; table-layout: fixed; }
th, td { border-bottom: 1px solid #ddd; padding: 3px 5px; text-align: left; vertical-align: top; overflow-wrap: anywhere; }
th { background: #f2efe7; font-weight: 600; }
code, pre { font-family: Consolas, monospace; font-size: 8.4pt; }
pre { background: #f5f5f2; border: 1px solid #e3e1db; padding: 6px 8px; border-radius: 4px; white-space: pre-wrap; margin: 4px 0 8px; break-inside: avoid; }
figure { margin: 6px 0 10px; break-inside: avoid; } figcaption { font-size: 8.6pt; color: #555; margin-top: 3px; }
img { border: 1px solid #ccc; border-radius: 4px; } img.wide { width: 100%; }
.shots { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; } .shots img { width: 100%; }
"""


def header_html() -> str:
    colab = f' · Colab notebook: <a href="{COLAB}">{COLAB}</a>' if COLAB else ""
    return (f"<h1>Milestone 3: the application and its testing</h1>"
            f'<p class="meta"><b>{AUTHOR}</b> · {STUDENT_ID} · CMP-L016-0 Deep Learning Applications · University of Roehampton · December 2026<br>'
            f"Project: Triage, a toxic comment review assistant (RoBERTa-base, Flask)<br>"
            f'Repository: <a href="{REPO}">{REPO}</a>{colab}<br>'
            f"Training run with its outputs: <code>{EXECUTED_NB}</code></p>")


# --------------------------------------------------------------------------- Word
def to_docx(B, path: Path):
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Inches, Pt, RGBColor

    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Cm(1.9))
    text_w = 21 - 3.8  # cm

    st = doc.styles["Normal"]
    st.font.name, st.font.size = "Calibri", Pt(10.5)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    st.paragraph_format.space_after = Pt(5)
    st.paragraph_format.line_spacing = 1.1
    for name, size, before in (("Title", 18, 0), ("Heading 1", 13.5, 12), ("Heading 2", 11, 8)):
        s = doc.styles[name]
        s.font.name, s.font.size, s.font.bold = "Calibri", Pt(size), True
        s.font.color.rgb = RGBColor(0x15, 0x17, 0x1C)
        rf = s.element.rPr.find(qn("w:rFonts"))
        if rf is not None:
            for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
                rf.attrib.pop(qn(a), None)
            rf.set(qn("w:ascii"), "Calibri"); rf.set(qn("w:hAnsi"), "Calibri")
        s.paragraph_format.space_before, s.paragraph_format.space_after = Pt(before), Pt(4)
        s.paragraph_format.keep_with_next = True

    def runs(par, s, size=None, mono_size=9):
        for part in re.split(r"(\*\*.+?\*\*|`.+?`)", s):
            if not part:
                continue
            if part.startswith("**"):
                r = par.add_run(part[2:-2]); r.bold = True
            elif part.startswith("`"):
                r = par.add_run(part[1:-1]); r.font.name = "Consolas"; r.font.size = Pt(mono_size)
                r._element.rPr.rFonts.set(qn("w:hAnsi"), "Consolas")
            else:
                r = par.add_run(part)
            if size and not part.startswith("`"):
                r.font.size = Pt(size)

    def shade(cell, hexcolor):
        tcPr = cell._element.get_or_add_tcPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hexcolor)
        tcPr.append(shd)

    def bottom_border(par, color="15171C", sz="8"):
        pPr = par._element.get_or_add_pPr()
        bdr = OxmlElement("w:pBdr"); b = OxmlElement("w:bottom")
        for k, v in (("w:val", "single"), ("w:sz", sz), ("w:space", "1"), ("w:color", color)):
            b.set(qn(k), v)
        bdr.append(b); pPr.append(bdr)

    def caption(text):
        p = doc.add_paragraph(); runs(p, text, size=8.5)
        for r in p.runs:
            r.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
        p.paragraph_format.space_after = Pt(8)

    # title block
    t = doc.add_paragraph(style="Title"); t.add_run("Milestone 3: the application and its testing")
    t.paragraph_format.space_after = Pt(2)
    bottom_border(t)
    m = doc.add_paragraph()
    r = m.add_run(f"{AUTHOR}"); r.bold = True
    m.add_run(f" · {STUDENT_ID} · CMP-L016-0 Deep Learning Applications · University of Roehampton · December 2026")
    m2 = doc.add_paragraph(); m2.add_run("Project: Triage, a toxic comment review assistant (RoBERTa-base, Flask)")
    m3 = doc.add_paragraph(); m3.add_run("Repository: " + REPO + (f"   ·   Colab notebook: {COLAB}" if COLAB else ""))
    m4 = doc.add_paragraph(); m4.add_run(f"Training run with its outputs: {EXECUTED_NB}")
    for p in (m, m2, m3, m4):
        p.paragraph_format.space_after = Pt(1)
        for rr in p.runs:
            rr.font.size = Pt(9.5)

    for b in B:
        kind = b[0]
        if kind in ("h1", "h2"):
            h = doc.add_paragraph(style="Heading 1" if kind == "h1" else "Heading 2"); runs(h, b[1])
            if kind == "h1":
                bottom_border(h, "999999", "4")
        elif kind == "p":
            p = doc.add_paragraph(); runs(p, b[1], size=8.5 if len(b) > 2 else None)
        elif kind == "code":
            tbl = doc.add_table(rows=1, cols=1); tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            c = tbl.rows[0].cells[0]; shade(c, "F5F5F2"); c.width = Cm(text_w)
            c.paragraphs[0].paragraph_format.space_after = Pt(0)
            for i, line in enumerate(b[1]):
                p = c.paragraphs[0] if i == 0 else c.add_paragraph()
                p.paragraph_format.space_after = Pt(0); p.paragraph_format.line_spacing = 1.0
                rr = p.add_run(line); rr.font.name = "Consolas"; rr.font.size = Pt(8.5)
                rr._element.rPr.rFonts.set(qn("w:hAnsi"), "Consolas")
            doc.add_paragraph().paragraph_format.space_after = Pt(0)
        elif kind == "table":
            head, rows, widths = b[1], b[2], b[3]
            tot = sum(widths); cw = [Cm(text_w * w / tot) for w in widths]
            tbl = doc.add_table(rows=1 + len(rows), cols=len(head)); tbl.style = "Table Grid"
            tbl.autofit = False
            for j, x in enumerate(head):
                c = tbl.rows[0].cells[j]; shade(c, "F2EFE7"); c.text = ""
                runs(c.paragraphs[0], x, size=9); c.paragraphs[0].runs[0].bold = True
            for i, row in enumerate(rows, 1):
                for j, x in enumerate(row):
                    runs(tbl.rows[i].cells[j].paragraphs[0], str(x), size=8.5, mono_size=8)
            for row in tbl.rows:
                for j, c in enumerate(row.cells):
                    c.width = cw[j]
                    for p in c.paragraphs:
                        p.paragraph_format.space_after = Pt(0)
            doc.add_paragraph().paragraph_format.space_after = Pt(0)
        elif kind == "figure":
            src = FIG / "design.png" if b[1] == "design" else SHOTS / f"{b[1]}.png"
            doc.add_picture(str(src), width=Cm(text_w * b[3]))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            caption(b[2])
        elif kind == "figure2":
            tbl = doc.add_table(rows=2, cols=2)
            for j, (n, cap) in enumerate(zip(b[1], b[2])):
                c = tbl.rows[0].cells[j]
                c.paragraphs[0].add_run().add_picture(str(SHOTS / f"{n}.png"), width=Cm(text_w / 2 - 0.4))
                cp = tbl.rows[1].cells[j].paragraphs[0]; runs(cp, cap, size=8.5)
                for rr in cp.runs:
                    rr.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
            doc.add_paragraph().paragraph_format.space_after = Pt(0)

    # footer with page numbers
    fp = sec.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fr = fp.add_run(f"{AUTHOR} · {STUDENT_ID} · Milestone 3 · page "); fr.font.size = Pt(8)
    for tag, txt in (("begin", None), (None, "PAGE"), ("end", None)):
        r = fp.add_run(); r.font.size = Pt(8)
        if tag:
            f = OxmlElement("w:fldChar"); f.set(qn("w:fldCharType"), tag); r._element.append(f)
        else:
            it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = txt; r._element.append(it)
    doc.core_properties.author = AUTHOR
    doc.core_properties.title = "Milestone 3: the application and its testing"
    doc.save(path)


# --------------------------------------------------------------------------- main
def main():
    FIG.mkdir(parents=True, exist_ok=True)
    svg = design_svg()
    (FIG / "design.svg").write_text(svg, encoding="utf-8")
    if BROWSER:   # PNG of the diagram for the Word file
        wrap = FIG / "_design.html"
        wrap.write_text(f'<html><body style="margin:0">{svg}</body></html>', encoding="utf-8")
        subprocess.run([BROWSER, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--window-size=1520,300",
                        f"--screenshot={FIG / 'design.png'}", wrap.resolve().as_uri()], check=True, timeout=120)
        wrap.unlink()

    B = blocks()
    page = (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Milestone 3 – {AUTHOR} {STUDENT_ID}</title>'
            f"<style>{CSS}</style></head><body>{header_html()}{to_html(B)}</body></html>")
    out = DOCS / "Milestone3_Report.html"
    out.write_text(page, encoding="utf-8")
    print("wrote", out)
    if BROWSER:
        pdf = DOCS / "Milestone3_Report.pdf"
        subprocess.run([BROWSER, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={pdf}", out.resolve().as_uri()], check=True, timeout=120)
        print("wrote", pdf)
    to_docx(B, DOCS / "Milestone3_Report.docx")
    print("wrote", DOCS / "Milestone3_Report.docx")


if __name__ == "__main__":
    main()
