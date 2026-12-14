# Spam Email Scanner

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://spamdetection-fnq5gahqiska7qr8nrqbpy.streamlit.app/)

**Live App:** [https://spamdetection-fnq5gahqiska7qr8nrqbpy.streamlit.app/](https://spamdetection-fnq5gahqiska7qr8nrqbpy.streamlit.app/)

## About

**Spam Email Scanner** is an end-to-end machine learning classification system and web application built on the UCI Spambase dataset. It extracts lexical, character-frequency, and capitalization run-length signals (`word_freq_*`, `char_freq_*`, and `capital_run_length_*`) to distinguish spam from legitimate email (`ham`) using a `HistGradientBoostingClassifier` pipeline.

Key capabilities include:
- **Real-Time Single Email Scanning:** Paste raw email text to inspect spam probability, adjust the classification sensitivity threshold, and view matched spam/ham feature indicators.
- **Batch File Scoring:** Upload multiple `.txt` files or a `.csv` dataset to score emails in bulk and export results as CSV.
- **Model Benchmarking & EDA:** Includes a 5-fold stratified cross-validation comparison (`LogisticRegression`, `RandomForestClassifier`, and `HistGradientBoostingClassifier`) and an exploratory Jupyter notebook.
- **Zero-Config Deployment:** Automatically trains and caches `models/spam_model.joblib` on first startup if the serialized artifact is not present.

## Topics & Technologies

`machine-learning` · `spam-detection` · `scikit-learn` · `streamlit` · `python` · `classification` · `nlp` · `spambase` · `hist-gradient-boosting` · `data-science`

## Project Structure

- `data/spam.csv` — Spambase numeric feature dataset with binary target column `spam` (`1` = spam, `0` = ham)
- `src/train.py` — Cleans data, performs a stratified 80/20 split, trains `HistGradientBoostingClassifier`, logs metrics, and saves `models/spam_model.joblib`
- `src/predict.py` — Loads the trained model, scores numeric rows or raw email text (`email_to_spambase_features`, `predict_email_text`), and extracts matched feature cues
- `src/compare_models.py` — Runs 5-fold stratified cross-validation comparing `LogisticRegression`, `RandomForestClassifier`, and `HistGradientBoostingClassifier`
- `src/demo.py` — Runs CLI threshold experiments (`0.50` vs `0.70`) and sample text approximations
- `app.py` — Streamlit web application with single-email analysis, sidebar test presets, threshold slider, batch `.txt`/`.csv` upload + CSV export, and session scan history
- `tests/test_pipeline.py` — `pytest` unit tests verifying data shapes, types, and prediction outputs
- `notebooks/exploration.ipynb` — Interactive exploratory data analysis, model comparison, confusion matrix inspection, and threshold sweep

## Local Setup & Usage

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
