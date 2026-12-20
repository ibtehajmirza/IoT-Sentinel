import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import settings
from src import data_loader, evaluation, prediction, threat_assessment, train_models
from src.feature_engineering import attack_category, clean_features
from src.preprocessing import FeatureMismatchError, prepare_training_data
from tests.fixture_data import FEATURES, make_fixture


@pytest.fixture()
def workdir(tmp_path, monkeypatch):
    ds, md = tmp_path / "dataset", tmp_path / "models"
    ds.mkdir()
    monkeypatch.setattr(settings, "DATASET_DIR", ds)
    monkeypatch.setattr(settings, "MODELS_DIR", md)
    return ds, md


class FakeUpload:
    def __init__(self, name, data: bytes):
        self.name, self._d = name, data

    def getvalue(self):
        return self._d


def test_missing_dataset_raises(workdir):
    with pytest.raises(data_loader.DatasetNotFoundError):
        data_loader.load_training_data("quick")


def test_label_detection():
    assert data_loader.detect_label_column(["a", "Label", "b"]) == "Label"
    with pytest.raises(KeyError):
        data_loader.detect_label_column(["a", "b"])


def test_category_mapping():
    assert attack_category("BenignTraffic") == "Benign"
    assert attack_category("DDoS-ICMP_Flood") == "DDoS"
    assert attack_category("DoS-TCP_Flood") == "DoS"
    assert attack_category("Recon-PortScan") == "Reconnaissance"
    assert attack_category("Mirai-udpplain") == "Mirai"
    assert attack_category("DictionaryBruteForce") == "Brute Force"
    assert attack_category("SqlInjection") == "Web-based"
    assert attack_category("MITM-ArpSpoofing") == "Spoofing"
    assert attack_category("SomethingNew") == "Other Attack"


def test_cleaning_handles_inf_nan_duplicates():
    df = make_fixture(20)
    clean, info = clean_features(df, "label")
    assert info["infinite_values"] >= 1
    assert info["duplicates_removed"] >= 10
    assert not np.isinf(clean[FEATURES].to_numpy()).any()


def test_split_has_no_leakage_and_label_excluded():
    df = make_fixture(60)
    data = prepare_training_data(df, "label")
    assert "label" not in data.preprocessor.feature_names
    assert data.X_train.shape[1] == len(data.preprocessor.feature_names)
    # scaler fitted on train only: train means ~0, test means generally not exactly 0
    assert np.allclose(data.Xs_train.mean().to_numpy(), 0, atol=1e-6)
    assert not np.allclose(data.Xs_test.mean().to_numpy(), 0, atol=1e-9)
    assert not data.X_train.isna().any().any()


def test_quick_mode_keeps_rare_classes(workdir, monkeypatch):
    monkeypatch.setattr(settings, "QUICK_MODE_MIN_PER_CLASS", 50)
    ds, _ = workdir
    df = make_fixture(400)
    rare = df[df.label == "SqlInjection"].head(30)
    df = pd.concat([df[df.label != "SqlInjection"], rare])
    df.to_csv(ds / "a.csv", index=False)
    loaded, col, info = data_loader.load_training_data("quick", quick_rows=800)
    assert col == "label"
    assert info["rows_loaded"] < info["rows_available"]
    assert (loaded[col] == "SqlInjection").sum() == 30     # rare class kept whole


def test_full_train_predict_roundtrip(workdir):
    ds, md = workdir
    make_fixture(150).to_csv(ds / "part1.csv", index=False)
    payload = train_models.run_training("quick", quick_rows=100000, log=lambda *_: None)
    status = prediction.models_status()
    assert status["ready"]
    for k in settings.MODEL_KEYS:
        m = payload["models"][k]
        assert 0 <= m["accuracy"] <= 1 and m["train_seconds"] > 0
        cm = np.array(m["confusion_matrix"])
        assert cm.sum() == m["test_rows"]
    assert payload["generalisation"] is not None
    assert json.load(open(md / "metrics.json"))["best_model"] in settings.MODEL_KEYS

    upload = make_fixture(10, seed=5)           # contains labels -> kept separate
    for k in settings.MODEL_KEYS:
        out = prediction.predict_dataframe(upload, k)
        r = out["results"]
        assert len(r) == len(upload)
        assert r["Confidence"].between(0, 1).all()
        assert set(r["Severity"]) <= set(threat_assessment.SEVERITY_ORDER)
        ev = prediction.optional_evaluation(r, out["true_labels"])
        assert ev is not None

    # unlabeled upload works too
    out = prediction.predict_dataframe(make_fixture(5, with_label=False), "decision_tree")
    assert out["true_labels"] is None

    # missing columns are rejected
    with pytest.raises(FeatureMismatchError):
        prediction.predict_dataframe(make_fixture(5, with_label=False).drop(columns=["Rate", "Std"]), "knn")


def test_models_missing(workdir):
    assert not prediction.models_status()["ready"]
    with pytest.raises(prediction.ModelsNotFoundError):
        prediction.load_model("random_forest")


def test_severity_rules():
    assert threat_assessment.severity_for("Benign", False, 0.99)[0] == "Low"
    assert threat_assessment.severity_for("DDoS", True, 0.95)[0] == "Critical"
    assert threat_assessment.severity_for("Brute Force", True, 0.95)[0] == "High"
    assert threat_assessment.severity_for("Reconnaissance", True, 0.95)[0] == "Medium"
    # low confidence caps at Medium but is not the same thing as severity
    assert threat_assessment.severity_for("DDoS", True, 0.3)[0] == "Medium"


def test_upload_validation():
    with pytest.raises(data_loader.UploadValidationError):
        data_loader.read_uploaded_csv(FakeUpload("x.exe", b"MZ"))
    with pytest.raises(data_loader.UploadValidationError):
        data_loader.read_uploaded_csv(FakeUpload("x.csv", b""))
    with pytest.raises(data_loader.UploadValidationError):
        data_loader.read_uploaded_csv(FakeUpload("x.csv", b"a,b\x00\n1,2"))
    with pytest.raises(data_loader.UploadValidationError):
        data_loader.read_uploaded_csv(FakeUpload("big.csv", b"a,b\n1,2\n" * 10), max_mb=0)
    df = data_loader.read_uploaded_csv(FakeUpload("ok.csv", b"a,b\n1,2\n3,4\n"))
    assert len(df) == 2


# ----------------------------------------------------------------------------
# Project requirements: same split for every algorithm + written comparison
# ----------------------------------------------------------------------------
def _train_fixture(ds):
    make_fixture(150).to_csv(ds / "part1.csv", index=False)
    return train_models.run_training("quick", quick_rows=100000, skip_generalisation=True, log=lambda *_: None)


def test_all_models_share_one_split(workdir):
    ds, _ = workdir
    payload = _train_fixture(ds)
    si = payload["split_info"]
    di = payload["data_info"]
    assert si["same_test_set_for_all_models"]
    assert si["train_rows"] == di["train_rows"] and si["test_rows"] == di["test_rows"]
    assert len(si["test_set_fingerprint"]) == 40
    assert set(si["models"]) == set(settings.MODEL_KEYS)
    # every model was scored on exactly the same number of test records
    assert {m["test_rows"] for m in payload["models"].values()} == {si["test_rows"]}
    assert all(m["train_rows_used"] <= si["train_rows"] for m in si["models"].values())


def test_split_is_reproducible(workdir):
    ds, _ = workdir
    a = _train_fixture(ds)["split_info"]["test_set_fingerprint"]
    b = train_models.run_training("quick", quick_rows=100000, skip_generalisation=True,
                                  log=lambda *_: None)["split_info"]["test_set_fingerprint"]
    assert a == b


def test_comparison_table_and_discussion(workdir):
    ds, _ = workdir
    payload = _train_fixture(ds)
    table = evaluation.comparison_table(payload["models"])
    assert list(table.columns) == [settings.MODEL_NAMES[k] for k in settings.MODEL_KEYS]
    assert {"Accuracy", "F1 (macro)", "Malicious detection rate"} <= set(table.index)

    lines = evaluation.comparison_discussion(payload)
    best_name = settings.MODEL_NAMES[payload["best_model"]]
    assert len(lines) >= 5 and best_name in lines[0] and "performed best" in lines[0]
    assert any("Cost" in l for l in lines) and any(("Weakest classes" in l) or ("Every class" in l) for l in lines)


def test_discussion_notes_capped_knn_and_handles_old_metrics(workdir, monkeypatch):
    ds, _ = workdir
    monkeypatch.setattr(settings, "KNN_MAX_TRAIN_ROWS", 100)
    payload = _train_fixture(ds)
    assert payload["split_info"]["models"]["knn"]["train_rows_used"] <= 100
    assert any("Fairness note" in l and "K-Nearest Neighbors" in l for l in evaluation.comparison_discussion(payload))
    # metrics.json written by an older version has no split_info / generalisation: must not crash
    old = {k: v for k, v in payload.items() if k not in ("split_info", "generalisation")}
    assert evaluation.comparison_discussion(old)
