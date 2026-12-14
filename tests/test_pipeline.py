from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pytest

from src.predict import MODEL_PATH, get_feature_names, load_model, predict_features
from src.train import DATA_PATH, load_data


def test_load_data_shapes_and_types():
    X, y = load_data(DATA_PATH)
    assert len(X) == len(y)
    assert len(X) > 0
    assert "spam" not in X.columns
    assert set(y.unique()).issubset({0, 1})
    assert not X.isna().any().any()


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="Run `python -m src.train` first")
def test_predict_features_returns_valid_result():
    X, _ = load_data(DATA_PATH)
    model = load_model(MODEL_PATH)
    feature_names = get_feature_names(model)

    sample = X[feature_names].iloc[0].to_dict()
    result = predict_features(sample, pipeline=model)

    assert result["label"] in {"ham", "spam"}
    assert 0.0 <= result["spam_probability"] <= 1.0
    assert isinstance(result["spam_cues"], list)
    assert isinstance(result["ham_cues"], list)
