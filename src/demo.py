from pathlib import Path
import re
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd

from src.predict import DATA_PATH, get_feature_names, load_model, predict_features


def text_to_spambase_approx(text: str, feature_names: list[str]) -> dict[str, float]:
    """Approximate Spambase numeric features from raw text (missing fields default to 0.0)."""
    row = {col: 0.0 for col in feature_names}
    if not text:
        return row

    words = re.findall(r"[A-Za-z0-9_]+", text.lower())
    total_words = max(len(words), 1)
    total_chars = max(len(text), 1)

    word_counts: dict[str, int] = {}
    for w in words:
        word_counts[w] = word_counts.get(w, 0) + 1

    for col in feature_names:
        if col.startswith("word_freq_"):
            token = col.removeprefix("word_freq_")
            if token in word_counts:
                row[col] = (word_counts[token] / total_words) * 100.0
        elif col.startswith("char_freq_"):
            ch = col.removeprefix("char_freq_")
            if len(ch) == 1:
                row[col] = (text.count(ch) / total_chars) * 100.0

    runs = [len(m.group(0)) for m in re.finditer(r"[A-Z]+", text)]
    if "capital_run_length_average" in row:
        row["capital_run_length_average"] = sum(runs) / len(runs) if runs else 1.0
    if "capital_run_length_longest" in row:
        row["capital_run_length_longest"] = float(max(runs)) if runs else 1.0
    if "capital_run_length_total" in row:
        row["capital_run_length_total"] = float(sum(runs))

    return row


def main() -> None:
    model = load_model()
    feature_names = get_feature_names(model)
    df = pd.read_csv(DATA_PATH, encoding="latin-1")
    df.columns = [str(col).strip() for col in df.columns]

    print("=== 1. Sample rows from spam.csv (threshold = 0.50 vs 0.70) ===")
    for idx in [10, 50, 2500, 3500]:
        if idx < len(df):
            actual = "spam" if int(df.loc[idx, "spam"]) == 1 else "ham"
            feats = df.loc[idx, feature_names].to_dict()
            r_50 = predict_features(feats, pipeline=model, threshold=0.50)
            r_70 = predict_features(feats, pipeline=model, threshold=0.70)
            print(
                f"Row {idx:4d} | Actual: {actual:4s} | "
                f"@0.50: {r_50['label']:4s} ({r_50['spam_probability']:.1%}) | "
                f"@0.70: {r_70['label']:4s}"
            )

    print("\n=== 2. Approximate text-to-feature experiments ===")
    samples = [
        "Hey team, let's review the pull request and lab report before 4pm.",
        "FREE MONEY $$$ CLICK NOW!!! CLAIM YOUR PRIZE AT 100% DISCOUNT!!!",
    ]
    for msg in samples:
        approx_feats = text_to_spambase_approx(msg, feature_names)
        res = predict_features(approx_feats, pipeline=model, threshold=0.50)
        print(f"Pred: {res['label']:4s} ({res['spam_probability']:.1%}) | {msg}")


if __name__ == "__main__":
    main()
