from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


DATA_PATH = ROOT_DIR / "data" / "spam.csv"
MODEL_PATH = ROOT_DIR / "models" / "spam_model.joblib"


def load_data(path: Path = DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")

    df = pd.read_csv(path, encoding="latin-1")
    df.columns = [str(col).strip() for col in df.columns]

    if "spam" not in df.columns:
        raise ValueError(f"Expected a 'spam' column. Found: {list(df.columns)}")

    df = df.dropna().drop_duplicates()
    X = df.drop(columns=["spam"])
    y = df["spam"].astype(int)
    return X, y


def main() -> None:
    X, y = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline([
        ("clf", HistGradientBoostingClassifier(max_iter=200, random_state=42)),
    ])

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    print(classification_report(y_test, preds, target_names=["ham", "spam"], digits=3))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
