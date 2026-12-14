from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.train import DATA_PATH, load_data


def build_candidates() -> dict[str, Pipeline]:
    return {
        "LogisticRegression (Scaled)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]),
        "RandomForest (200 trees)": Pipeline([
            ("clf", RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)),
        ]),
        "HistGradientBoosting": Pipeline([
            ("clf", HistGradientBoostingClassifier(max_iter=200, random_state=42)),
        ]),
    }


def main() -> None:
    X, y = load_data(DATA_PATH)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    rows = []
    for name, pipe in build_candidates().items():
        y_pred = cross_val_predict(pipe, X, y, cv=cv, method="predict", n_jobs=-1)
        y_prob = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]

        rows.append({
            "Model": name,
            "Accuracy": round(float(accuracy_score(y, y_pred)), 4),
            "Spam Precision": round(float(precision_score(y, y_pred, pos_label=1)), 4),
            "Spam Recall": round(float(recall_score(y, y_pred, pos_label=1)), 4),
            "Spam F1": round(float(f1_score(y, y_pred, pos_label=1)), 4),
            "ROC-AUC": round(float(roc_auc_score(y, y_prob)), 4),
        })

    results_df = pd.DataFrame(rows).sort_values(by="ROC-AUC", ascending=False)
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
