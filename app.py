"""Flask routes only. All model work happens in inference.py.

Run:  python app.py   then open http://localhost:5000
"""
from __future__ import annotations

import csv
import io
import os

from flask import Flask, jsonify, render_template, request

from inference import InputError, get_predictor

ALLOWED_UPLOADS = {".csv", ".txt"}
TEXT_COLUMNS = ("comment_text", "comment", "text", "body", "message")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024  # 2 MB uploads


def error(message: str, status: int = 400):
    return jsonify({"ok": False, "error": message}), status


@app.get("/")
def index():
    p = get_predictor()
    return render_template("index.html", labels=p.labels, thresholds=p.thresholds,
                           cfg=p.cfg)


@app.get("/favicon.ico")
def favicon():
    return app.send_static_file("img/favicon.svg")


@app.get("/health")
def health():
    p = get_predictor()
    return jsonify({"ok": True, "model": p.cfg.get("base_model"), "labels": p.labels,
                    "max_len": p.max_len})


@app.post("/api/predict")
def api_predict():
    data = request.get_json(silent=True)
    if data is None:
        data = request.form
    try:
        pred = get_predictor().predict(data.get("text"))
    except InputError as e:
        return error(str(e))
    return jsonify({"ok": True, **pred.to_dict()})


@app.post("/api/batch")
def api_batch():
    f = request.files.get("file")
    if f is None or not f.filename:
        return error("Please choose a .csv or .txt file to upload.")
    ext = os.path.splitext(f.filename)[1].lower()
    if ext not in ALLOWED_UPLOADS:
        return error(f"'{f.filename}' is not supported. Upload a .csv (with a comment_text "
                     f"column) or a .txt file with one comment per line.")
    raw = f.read()
    try:
        content = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return error("The file is not UTF-8 text. Save it as UTF-8 CSV and try again.")
    if not content.strip():
        return error("The file is empty.")

    if ext == ".txt":
        texts = [line for line in content.splitlines() if line.strip()]
    else:
        reader = csv.DictReader(io.StringIO(content))
        cols = {c.lower().strip(): c for c in (reader.fieldnames or [])}
        col = next((cols[c] for c in TEXT_COLUMNS if c in cols), None)
        if col is None:
            return error("No text column found. Name the column one of: " + ", ".join(TEXT_COLUMNS) + ".")
        texts = [row.get(col) for row in reader]
    if not texts:
        return error("The file has no comments.")
    try:
        rows = get_predictor().predict_batch(texts)
    except InputError as e:
        return error(str(e))
    return jsonify({"ok": True, "rows": rows})


@app.errorhandler(413)
def too_large(_):
    return error("The file is larger than 2 MB.", 413)


@app.errorhandler(404)
def not_found(_):
    return error("Not found.", 404)


if __name__ == "__main__":
    get_predictor()  # load once at start-up so the first request is fast
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
