import importlib
import os

import joblib
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier
from churn import make_data

GOOD = {"tenure": 3, "charges": 95.0, "calls": 4, "contract": 0}


# The API loads a model when it starts. CI runs the tests before training, so we give it a
# small model of the same kind, saved to a temporary file, and point MODEL_PATH at it.
@pytest.fixture(scope="module")
def client(tmp_path_factory):
    data = make_data(500, seed=1)
    model = RandomForestClassifier(n_estimators=10, max_depth=4, class_weight="balanced",
                                   random_state=0)
    model.fit(data.drop(columns="churn"), data["churn"])
    path = tmp_path_factory.mktemp("model") / "model.joblib"
    joblib.dump(model, path)

    os.environ["MODEL_PATH"] = str(path)
    os.environ["MODEL_VERSION"] = "test"
    app = importlib.import_module("app")
    return TestClient(app.app)


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_returns_a_score_and_the_version(client):
    response = client.post("/predict", json=GOOD)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["model_version"] == "test"


# Inputs the model was never trained on must be refused with a clear error (422),
# not answered with a confident-looking but meaningless score.
@pytest.mark.parametrize("field, value", [
    ("tenure", 0), ("tenure", 500),
    ("charges", -5.0), ("charges", 1000.0),
    ("calls", -1), ("calls", 50),
    ("contract", 7),
    ("tenure", "three"),
])
def test_rejects_out_of_range_input(client, field, value):
    response = client.post("/predict", json={**GOOD, field: value})
    assert response.status_code == 422
    assert field in response.text


def test_rejects_missing_and_unknown_fields(client):
    missing = {k: v for k, v in GOOD.items() if k != "calls"}
    assert client.post("/predict", json=missing).status_code == 422
    assert client.post("/predict", json={**GOOD, "tenur": 3}).status_code == 422


def test_metrics_count_predictions(client):
    def served(text):
        return sum(float(line.split()[-1]) for line in text.splitlines()
                   if line.startswith("churn_predictions_total{"))

    before = served(client.get("/metrics").text)
    client.post("/predict", json=GOOD)
    client.post("/predict", json=GOOD)
    after = client.get("/metrics")
    assert after.status_code == 200
    assert served(after.text) == before + 2
    assert "churn_prediction_seconds_bucket" in after.text
    assert "churn_score_bucket" in after.text
