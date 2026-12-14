# SpamGuard - Spambase Spam Classifier & Scanner

Modular spam classifier trained on Spambase numeric features (word_freq_*, char_freq_*, and capital_run_length_*), with CLI inference, model comparison, unit tests, an exploratory notebook, and a Streamlit app.

## Project Structure
- data/spam.csv: Spambase dataset with binary target column spam (1 = spam, 0 = ham)
- src/train.py: Cleans data, runs a stratified 80/20 split, trains HistGradientBoostingClassifier, prints metrics, and saves models/spam_model.joblib
- src/predict.py: Loads the saved model, scores numeric rows or raw text (email_to_spambase_features, predict_email_text), and extracts cues
- src/compare_models.py: 5-fold cross-validation comparing LogisticRegression, RandomForestClassifier, and HistGradientBoostingClassifier
- src/demo.py: Threshold tests (0.50 vs 0.70) and sample text approximations
- app.py: Streamlit app with single-email scan, presets, threshold slider, batch .txt/.csv upload + CSV download, and scan history
- tests/test_pipeline.py: pytest tests for data loading and prediction
- notebooks/exploration.ipynb: EDA, model comparison, confusion matrix, error inspection, and threshold sweep

## Commands
- Train: python -m src.train
- Compare models: python -m src.compare_models
- Run tests: python -m pytest -v
- Run app: python -m streamlit run app.py

## Notes
- Raw pasted text is approximated into Spambase numeric frequencies; unmentioned columns stay 0.0.
- Adjust the spam threshold slider to trade off false positives (ham marked spam) vs missed spam.
