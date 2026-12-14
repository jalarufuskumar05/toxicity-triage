"""Parity check: the app's inference module must reproduce the probabilities the
export notebook saved for three fixed inputs, to three decimal places."""
import json

import numpy as np
import pytest

from inference import MODEL_DIR, get_predictor

REF = MODEL_DIR / "parity_reference.json"
TOL = 1e-3


@pytest.mark.skipif(not REF.exists(), reason="model not downloaded")
def test_parity_with_notebook():
    ref = json.loads(REF.read_text(encoding="utf-8"))
    p = get_predictor()
    assert p.labels == ref["labels"], "label order differs from the notebook"
    for text, expected in zip(ref["texts"], ref["probs"]):
        got = p.probabilities([text.strip()])[0]
        diff = np.abs(got - np.array(expected)).max()
        assert diff < TOL, f"max |diff| {diff:.2e} for: {text!r}"


@pytest.mark.skipif(not REF.exists(), reason="model not downloaded")
def test_predict_uses_same_numbers_as_probabilities():
    ref = json.loads(REF.read_text(encoding="utf-8"))
    pred = get_predictor().predict(ref["texts"][1], explain=False)
    for lab, v in zip(ref["labels"], ref["probs"][1]):
        assert abs(pred.probs[lab] - v) < TOL
