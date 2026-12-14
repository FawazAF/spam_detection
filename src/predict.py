from pathlib import Path
import re
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import pandas as pd


MODEL_PATH = ROOT_DIR / "models" / "spam_model.joblib"
DATA_PATH = ROOT_DIR / "data" / "spam.csv"


def load_model(path: Path = MODEL_PATH):
    if not path.exists():
        raise FileNotFoundError(f"Model not found at {path}. Run `python -m src.train` first.")
    return joblib.load(path)


def get_feature_names(pipeline) -> list[str]:
    for step_name in ("scaler", "clf"):
        step = pipeline.named_steps.get(step_name)
        if step is not None and hasattr(step, "feature_names_in_"):
            return list(step.feature_names_in_)
    raise ValueError("Could not determine feature names from the saved pipeline.")


def email_to_spambase_features(text: str, feature_names: list[str]) -> dict[str, float]:
    """Convert raw email text into Spambase-compatible numeric features."""
    row = {col: 0.0 for col in feature_names}
    if not text or not text.strip():
        return row

    words = re.findall(r"[A-Za-z0-9_]+", text.lower())
    total_words = max(len(words), 1)
    total_chars = max(len(text), 1)

    word_counts: dict[str, int] = {}
    for word in words:
        word_counts[word] = word_counts.get(word, 0) + 1

    for col in feature_names:
        if col.startswith("word_freq_"):
            token = col.removeprefix("word_freq_")
            if token in word_counts:
                row[col] = (word_counts[token] / total_words) * 100.0
        elif col.startswith("char_freq_"):
            ch = col.removeprefix("char_freq_")
            if len(ch) == 1:
                row[col] = (text.count(ch) / total_chars) * 100.0

    capital_runs = [len(m.group(0)) for m in re.finditer(r"[A-Z]+", text)]
    if "capital_run_length_average" in row:
        row["capital_run_length_average"] = (
            sum(capital_runs) / len(capital_runs) if capital_runs else 1.0
        )
    if "capital_run_length_longest" in row:
        row["capital_run_length_longest"] = float(max(capital_runs)) if capital_runs else 1.0
    if "capital_run_length_total" in row:
        row["capital_run_length_total"] = float(sum(capital_runs))

    return row


def get_top_contributors(
    pipeline,
    row_df: pd.DataFrame,
    top_n: int | None = 5,
    only_positive_values: bool = False,
) -> dict[str, list[tuple[str, float]]]:
    scaler = pipeline.named_steps.get("scaler")
    clf = pipeline.named_steps.get("clf")

    if scaler is None or clf is None or not hasattr(clf, "coef_"):
        return {"spam": [], "ham": []}

    feature_names = get_feature_names(pipeline)
    raw_values = row_df[feature_names].iloc[0].to_dict()
    scaled_values = scaler.transform(row_df[feature_names])[0]
    weights = clf.coef_[0]

    contributions = []
    for name, val, weight in zip(feature_names, scaled_values, weights):
        if only_positive_values and raw_values.get(name, 0.0) <= 0:
            continue
        contributions.append((name, round(float(val * weight), 4)))

    spam_cues = sorted(
        [item for item in contributions if item[1] > 0],
        key=lambda x: x[1],
        reverse=True,
    )
    ham_cues = sorted(
        [item for item in contributions if item[1] < 0],
        key=lambda x: x[1],
    )

    if top_n is not None:
        spam_cues = spam_cues[:top_n]
        ham_cues = ham_cues[:top_n]

    return {"spam": spam_cues, "ham": ham_cues}


def predict_features(
    features: dict[str, float] | pd.Series | pd.DataFrame,
    pipeline=None,
    threshold: float = 0.5,
    only_present_cues: bool = False,
) -> dict:
    if pipeline is None:
        pipeline = load_model()

    feature_names = get_feature_names(pipeline)

    if isinstance(features, pd.DataFrame):
        row_df = features[feature_names].iloc[[0]].copy()
    elif isinstance(features, pd.Series):
        row_df = pd.DataFrame([{col: features.get(col, 0.0) for col in feature_names}])
    elif isinstance(features, dict):
        row_df = pd.DataFrame([{col: features.get(col, 0.0) for col in feature_names}])
    else:
        raise TypeError("`features` must be a dict, pandas Series, or pandas DataFrame.")

    spam_prob = float(pipeline.predict_proba(row_df)[0][1])
    label = "spam" if spam_prob >= threshold else "ham"
    cues = get_top_contributors(
        pipeline,
        row_df,
        top_n=8 if only_present_cues else 5,
        only_positive_values=only_present_cues,
    )

    return {
        "label": label,
        "spam_probability": round(spam_prob, 4),
        "spam_cues": cues["spam"],
        "ham_cues": cues["ham"],
    }


def predict_email_text(text: str, pipeline=None, threshold: float = 0.5) -> dict:
    if pipeline is None:
        pipeline = load_model()

    feature_names = get_feature_names(pipeline)
    features = email_to_spambase_features(text, feature_names)
    result = predict_features(
        features,
        pipeline=pipeline,
        threshold=threshold,
        only_present_cues=True,
    )
    result["features"] = features
    return result


if __name__ == "__main__":
    model = load_model()
    df = pd.read_csv(DATA_PATH, encoding="latin-1")
    df.columns = [str(col).strip() for col in df.columns]

    feature_cols = get_feature_names(model)
    sample_indices = [0, len(df) - 1] if len(df) > 1 else [0]

    for idx in sample_indices:
        actual = "spam" if int(df.loc[idx, "spam"]) == 1 else "ham"
        result = predict_features(df.loc[idx, feature_cols], pipeline=model)
        print(
            f"Row {idx} | Actual: {actual} | Pred: {result['label']} "
            f"({result['spam_probability']:.1%})"
        )
        print("  Top spam cues:", result["spam_cues"])
        print("  Top ham cues:", result["ham_cues"])
