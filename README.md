# Triage: a toxic comment review assistant

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/jalarufuskumar05/toxicity-triage?quickstart=1)

A Flask web app that scores English comments for six kinds of toxicity (`toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`), highlights the words that drove the score, and sorts an uploaded thread into a review queue, worst first. The model is RoBERTa-base fine-tuned on the Jigsaw Toxic Comment Classification data. It runs on a laptop CPU with no internet connection once the model is downloaded.

**It is a triage aid for human moderators, not an automatic filter.** It was trained on Wikipedia talk-page comments, so slang, reclaimed words, dialect and quotations can be misread.

CMP-L016-0 Deep Learning Applications, University of Roehampton, Milestone 3 (application and testing).

**Milestone 3 report:** [PDF](docs/Milestone3_Report.pdf) · [Word](docs/Milestone3_Report.docx) (Rufus Kumar Jala, A00093378). Training run with all outputs: [notebooks/Milestone3_Export_executed.ipynb](notebooks/Milestone3_Export_executed.ipynb) (also on [Colab](https://colab.research.google.com/drive/1fxy2Bz8U6GTF4O2o0RiTKgC_cFAQ3wxN)). Model: [release model-v1](https://github.com/jalarufuskumar05/toxicity-triage/releases/tag/model-v1).

![Result screen](docs/screenshots/result.png)

---

## How to run

### Option A: GitHub Codespaces (nothing to install)

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/jalarufuskumar05/toxicity-triage?quickstart=1)

1. Click the button above (or, on this repository's page, **Code → Codespaces → Create codespace on main**).
2. Wait for setup to finish. It installs the requirements, downloads the model, and starts the app.
3. Open the **Ports** tab and click the globe icon next to port 5000.

If the app is not running, start it from the Codespace terminal:

```bash
python app.py
```

### Option B: your own computer (Windows, macOS or Linux)

You need Python 3.12 and Git.

```bash
git clone https://github.com/jalarufuskumar05/toxicity-triage.git
cd toxicity-triage
python -m venv .venv
```

Activate the environment. On Windows (PowerShell):

```powershell
.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Then install the requirements, download the model once (about 500 MB), and start the app:

```bash
pip install -r requirements.txt
python scripts/download_model.py
python app.py
```

Open http://localhost:5000. From now on the app runs without the internet.

### Run the tests and collect the evidence

```bash
pytest -v
python scripts/collect_evidence.py
```

`pytest` runs the parity check (the app's probabilities against the notebook's, to 3 decimal places) and the invalid-input tests. `collect_evidence.py` writes `docs/evidence/evidence.md`: the parity table, the unseen inputs, the invalid inputs and the CPU timing.

---

## How it is built

```
browser ──HTTP──▶ Flask route ──▶ inference module ──▶ model/
templates/,        app.py          inference.py         model.safetensors, config.json,
static/            (checks the     (cleans text,        tokenizer files,
                   request,        tokenises, sigmoid,  inference_config.json,
                   returns a       thresholds,          parity_reference.json
                   message on      word highlights)
                   bad input)
```

| Path | What lives there |
|---|---|
| `app.py` | Flask routes only: `/`, `/api/predict`, `/api/batch`, `/health`. No model code. |
| `inference.py` | Loads the model once from `model/` (`local_files_only=True`), validates input, returns probabilities, flagged labels, a risk level and word highlights. |
| `templates/`, `static/` | The interface. Plain HTML, CSS and JavaScript, with no CDNs or web fonts, so it works offline. |
| `notebooks/Milestone3_Export.ipynb` | Trains the selected configuration in Colab, tunes per-label thresholds on validation, exports `model/`, and writes the parity reference. |
| `notebooks/Milestone2_Jigsaw_Toxicity.ipynb` | Milestone 2: data, baseline, training and fine-tuning experiments. |
| `scripts/download_model.py` | Downloads the exported model from this repository's Release and checks its SHA-256. |
| `scripts/collect_evidence.py` | Produces the Milestone 3 testing evidence. |
| `scripts/fetch_hatecheck.py` | Optional: fetches a sample of HateCheck for out-of-domain tests. |
| `tests/` | Parity, route and invalid-input tests. |
| `docs/` | Milestone 3 report, screenshots and evidence. |

### The exported artefacts

The model is about 500 MB, which is over GitHub's 100 MB file limit, so it is attached to a **GitHub Release** (`triage-model.zip`) rather than committed. `model_manifest.json` records its URL and SHA-256.

| File | Purpose |
|---|---|
| `model.safetensors` | fine-tuned weights, fp32 |
| `config.json` | architecture, `id2label`, `problem_type=multi_label_classification` |
| `tokenizer.json`, `vocab.json`, `merges.txt`, `tokenizer_config.json` | the exact tokenizer used in training |
| `inference_config.json` | label order, `max_len`, per-label thresholds, preprocessing, validation metrics, library versions |
| `parity_reference.json` | the notebook's probabilities for three fixed inputs |

---

## Data and licences

- **Training data:** Jigsaw / Conversation AI, *Toxic Comment Classification Challenge* (Kaggle, 2017), loaded from the Hugging Face mirror `tcapelle/jigsaw-toxic-comment-classification-challenge`. Labels are CC0 and comment text is CC BY-SA 3.0. **No data is committed to this repository.**
- **Out-of-domain tests:** HateCheck (Röttger et al., ACL 2021), CC BY 4.0, from `Paul/hatecheck`.
- **Base model:** `roberta-base` (Liu et al., 2019), MIT licence.

## Reused code

- Model loading, tokenisation and `save_pretrained` come from Hugging Face Transformers (Apache 2.0).
- The training loop follows the Milestone 2 notebook, which uses the standard Transformers fine-tuning pattern (AdamW, linear warm-up and gradient clipping).
- Gradient × input saliency follows Shrikumar et al. (2017), *Not Just a Black Box*.

The rest of the code was written for this project.
