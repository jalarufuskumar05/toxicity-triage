"""Route tests: valid input returns scores; invalid input returns a message, never a crash."""
import io

import pytest

from inference import MODEL_DIR

pytestmark = pytest.mark.skipif(not (MODEL_DIR / "config.json").exists(), reason="model not downloaded")


@pytest.fixture(scope="module")
def client():
    from app import app
    app.config["TESTING"] = True
    return app.test_client()


def test_home_page(client):
    r = client.get("/")
    assert r.status_code == 200 and b"Triage" in r.data


def test_valid_text(client):
    r = client.post("/api/predict", json={"text": "Lovely weather for the parade today."})
    d = r.get_json()
    assert r.status_code == 200 and d["ok"]
    assert set(d["probs"]) == {"toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"}
    assert all(0.0 <= v <= 1.0 for v in d["probs"].values())


@pytest.mark.parametrize("payload, fragment", [
    ({"text": ""}, "enter a comment"),
    ({"text": "    \n\t "}, "enter a comment"),
    ({}, "enter a comment"),
    ({"text": "x" * 5001}, "limit is 5,000"),
    ({"text": "12345 !!! ???"}, "no letters"),
    ({"text": 42}, "must be text"),
])
def test_invalid_text(client, payload, fragment):
    r = client.post("/api/predict", json=payload)
    d = r.get_json()
    assert r.status_code == 400 and not d["ok"] and fragment in d["error"]


def test_wrong_file_type(client):
    r = client.post("/api/batch", data={"file": (io.BytesIO(b"\x89PNG\r\n"), "photo.png")},
                    content_type="multipart/form-data")
    assert r.status_code == 400 and "not supported" in r.get_json()["error"]


def test_csv_without_text_column(client):
    r = client.post("/api/batch", data={"file": (io.BytesIO(b"id,score\n1,2\n"), "x.csv")},
                    content_type="multipart/form-data")
    assert r.status_code == 400 and "No text column" in r.get_json()["error"]


def test_empty_file(client):
    r = client.post("/api/batch", data={"file": (io.BytesIO(b""), "empty.csv")},
                    content_type="multipart/form-data")
    assert r.status_code == 400 and "empty" in r.get_json()["error"]


def test_non_utf8_file(client):
    r = client.post("/api/batch", data={"file": (io.BytesIO("comment_text\ncafé".encode("utf-16")), "x.csv")},
                    content_type="multipart/form-data")
    assert r.status_code == 400 and "UTF-8" in r.get_json()["error"]


def test_csv_batch_with_an_empty_row(client):
    csv_bytes = b'comment_text\n"Have a nice day"\n""\n"You absolute idiot"\n'
    r = client.post("/api/batch", data={"file": (io.BytesIO(csv_bytes), "t.csv")},
                    content_type="multipart/form-data")
    rows = r.get_json()["rows"]
    assert len(rows) == 3 and "error" in rows[1] and "probs" in rows[2]
