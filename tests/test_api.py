import io
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import app  # noqa: E402

client = TestClient(app)


def test_health_and_dashboard():
    r_health = client.get("/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "ok"
    assert body["languages"] == ["arabic", "french", "english"]

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "Analyse de Réputation des Entreprises" in r_home.text
    assert 'href="/notebooks">NoteBooks</a>' in r_home.text


def test_notebooks_viewer_routes():
    r_index = client.get("/notebooks")
    assert r_index.status_code == 200
    assert "01 — Préparation des données" in r_index.text

    for slug in ("01_data_preparation", "02_model_training"):
        r_nb = client.get(f"/notebooks/{slug}")
        assert r_nb.status_code == 200

    r_dl = client.get("/notebooks/02_model_training/download")
    assert r_dl.status_code == 200
    assert "LogisticRegression" in r_dl.text

    r_tab = client.get("/?tab=metrics")
    assert r_tab.status_code == 200

    r_missing = client.get("/notebooks/does-not-exist")
    assert r_missing.status_code == 404


def test_predict_single_multilingual():
    cases = [
        ("Excellent product and very fast customer support!", 1, "latin"),
        ("Terrible service, completely useless and broken.", -1, "latin"),
        ("Livraison rapide, je recommande vivement.", 1, "latin"),
        ("خدمة العملاء ممتازة وسريعة في حل المشكلة", 1, "arabic"),
        ("التطبيق سيء جداً ولا يعمل إطلاقاً", -1, "arabic"),
    ]
    for text, expected_pol, expected_script in cases:
        r = client.post("/predict", json={"text": text, "threshold": 0.65})
        assert r.status_code == 200
        data = r.json()
        assert data["polarity"] == expected_pol
        assert data["script"] == expected_script
        assert 0.5 <= data["confidence"] <= 1.0
        assert isinstance(data["influential_tokens"], list)


def test_predict_empty_returns_400_or_422():
    r = client.post("/predict", json={"text": "   "})
    assert r.status_code == 400


def test_predict_batch_csv_and_sample():
    csv_content = (
        "company,text\n"
        "Acme,Great support and super fast delivery!\n"
        "Acme,Worst experience ever and rude staff.\n"
        "Beta,Service client impeccable et rapide.\n"
    ).encode("utf-8")
    r = client.post(
        "/predict/batch",
        files={"file": ("reviews.csv", io.BytesIO(csv_content), "text/csv")},
        data={"threshold": "0.65"},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["summary"]["total_reviews"] == 3
    assert data["summary"]["low_sample_warning"] is True
    assert len(data["company_ranking"]) == 2

    r_sample = client.post("/predict/sample")
    assert r_sample.status_code == 200
    sample_data = r_sample.json()
    assert sample_data["summary"]["total_reviews"] == 252
    assert len(sample_data["company_ranking"]) >= 10
