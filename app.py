from datetime import datetime
from pathlib import Path
import re
import sys

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import streamlit as st

from src.predict import get_feature_names, load_model, predict_email_text, predict_features


st.set_page_config(
    page_title="Spam email scanner",
    layout="wide",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1100px;
    }
    .verdict-card {
        padding: 1.25rem 1.5rem;
        border-radius: 14px;
        margin-bottom: 1rem;
        border: 1px solid rgba(255, 255, 255, 0.12);
    }
    .verdict-spam {
        background: linear-gradient(135deg, rgba(220, 38, 38, 0.18), rgba(153, 27, 27, 0.08));
        border-left: 6px solid #ef4444;
    }
    .verdict-ham {
        background: linear-gradient(135deg, rgba(22, 163, 74, 0.18), rgba(21, 128, 61, 0.08));
        border-left: 6px solid #22c55e;
    }
    .verdict-title {
        font-size: 1.5rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
    }
    .verdict-sub {
        font-size: 0.95rem;
        opacity: 0.85;
        margin: 0;
    }
</style>
"""

PRESETS = {
    "Promo / Prize Spam": (
        "URGENT: CONGRATULATIONS! You have been selected to receive FREE MONEY $$$! "
        "Click now to claim your 100% FREE credit and business grant before midnight!!!"
    ),
    "Phishing / Account Alert": (
        "SECURITY ALERT: Your email account will be removed within 24 hours. "
        "Receive full access now by confirming your address and order details immediately!"
    ),
    "Work / Project Email": (
        "Hi team, thanks for sending the lab report and data table. "
        "Let us review the project schedule during our meeting tomorrow afternoon."
    ),
}


@st.cache_resource
def cached_model():
    try:
        return load_model()
    except FileNotFoundError:
        from src.train import main as train_main

        train_main()
        return load_model()


def format_feature_label(raw_name: str) -> str:
    if raw_name.startswith("word_freq_"):
        return f"Word: '{raw_name.removeprefix('word_freq_')}'"
    if raw_name.startswith("char_freq_"):
        return f"Symbol: '{raw_name.removeprefix('char_freq_')}'"
    return raw_name.replace("_", " ").title()


def init_state() -> None:
    if "email_input" not in st.session_state:
        st.session_state["email_input"] = ""
    if "scan_history" not in st.session_state:
        st.session_state["scan_history"] = []


def score_uploaded_csv(df: pd.DataFrame, feature_names: list[str], model, threshold: float) -> pd.DataFrame:
    text_col = next((col for col in ("text", "message", "email", "body") if col in df.columns), None)

    records = []
    if text_col is not None:
        for idx, raw_val in enumerate(df[text_col].fillna("")):
            res = predict_email_text(str(raw_val), pipeline=model, threshold=threshold)
            preview = str(raw_val).strip().replace("\n", " ")[:60]
            records.append({
                "row": idx,
                "source_preview": preview + ("..." if len(str(raw_val).strip()) > 60 else ""),
                "prediction": res["label"],
                "spam_probability": res["spam_probability"],
            })
    elif set(feature_names).issubset(df.columns):
        for idx in range(len(df)):
            res = predict_features(df.loc[idx, feature_names], pipeline=model, threshold=threshold)
            records.append({
                "row": idx,
                "source_preview": f"Feature row #{idx}",
                "prediction": res["label"],
                "spam_probability": res["spam_probability"],
            })
    else:
        raise ValueError(
            "CSV must include a text column ('text', 'message', 'email', or 'body') "
            "or all Spambase feature columns."
        )

    return pd.DataFrame(records)


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    init_state()

    try:
        model = cached_model()
    except Exception as exc:
        st.error(f"Failed to load or train model: {exc}")
        st.stop()

    feature_names = get_feature_names(model)

    with st.sidebar:
        st.header("Scanner Settings")
        threshold = st.slider(
            "Spam Sensitivity Threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
            help="Lower values catch more spam; higher values reduce false positives.",
        )

        st.divider()
        st.subheader("Quick Test Presets")
        for label, sample_text in PRESETS.items():
            if st.button(label, use_container_width=True):
                st.session_state["email_input"] = sample_text

        if st.button("Clear Text", use_container_width=True):
            st.session_state["email_input"] = ""

    st.title("Spam email scanner")
    st.caption("Real-time email classification powered by HistGradientBoostingClassifier")

    tab_scan, tab_batch, tab_history = st.tabs([
        "Scan Email",
        "Batch Upload (.txt / .csv)",
        f"Scan History ({len(st.session_state['scan_history'])})",
    ])

    with tab_scan:
        email_text = st.text_area(
            "Paste email subject and body",
            key="email_input",
            height=210,
            placeholder="Paste an email or message here to analyze spam risk...",
        )

        word_count = len(re.findall(r"[A-Za-z0-9_]+", email_text))
        char_count = len(email_text)
        caps_count = sum(1 for c in email_text if c.isupper())

        s1, s2, s3 = st.columns(3)
        s1.metric("Words", word_count)
        s2.metric("Characters", char_count)
        s3.metric("Uppercase Letters", caps_count)

        if st.button("Analyze Email", type="primary", use_container_width=True):
            if not email_text.strip():
                st.warning("Paste an email or pick a preset from the sidebar first.")
            else:
                result = predict_email_text(email_text, pipeline=model, threshold=threshold)
                prob = result["spam_probability"]
                is_spam = result["label"] == "spam"

                preview = email_text.strip().replace("\n", " ")[:70]
                st.session_state["scan_history"].insert(
                    0,
                    {
                        "time": datetime.now().strftime("%H:%M:%S"),
                        "verdict": result["label"].upper(),
                        "spam_prob": f"{prob:.1%}",
                        "preview": preview + ("..." if len(email_text.strip()) > 70 else ""),
                    },
                )

                st.divider()

                card_class = "verdict-spam" if is_spam else "verdict-ham"
                headline = "SPAM DETECTED" if is_spam else "LEGITIMATE EMAIL (HAM)"
                subtitle = (
                    f"Spam confidence is {prob:.1%} (above your {threshold:.0%} threshold)."
                    if is_spam
                    else f"Spam confidence is {prob:.1%} (below your {threshold:.0%} threshold)."
                )
                st.markdown(
                    f"""
                    <div class="verdict-card {card_class}">
                        <p class="verdict-title">{headline}</p>
                        <p class="verdict-sub">{subtitle}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.progress(min(max(prob, 0.0), 1.0), text=f"Spam Risk Score: {prob:.1%}")

                c1, c2 = st.columns(2)
                with c1:
                    st.subheader("Spam Indicators Matched")
                    if result["spam_cues"]:
                        spam_df = pd.DataFrame(
                            [
                                {
                                    "Signal": format_feature_label(feat),
                                    "Email Value": round(result["features"].get(feat, 0.0), 3),
                                    "Spam Impact": score,
                                }
                                for feat, score in result["spam_cues"]
                            ]
                        )
                        st.dataframe(spam_df, use_container_width=True, hide_index=True)
                    else:
                        st.info("No strong spam keywords or symbols detected in this text.")

                with c2:
                    st.subheader("Legitimate (Ham) Indicators Matched")
                    if result["ham_cues"]:
                        ham_df = pd.DataFrame(
                            [
                                {
                                    "Signal": format_feature_label(feat),
                                    "Email Value": round(result["features"].get(feat, 0.0), 3),
                                    "Ham Impact": abs(score),
                                }
                                for feat, score in result["ham_cues"]
                            ]
                        )
                        st.dataframe(ham_df, use_container_width=True, hide_index=True)
                    else:
                        st.info("No strong ham keywords detected in this text.")

                with st.expander("Inspect Non-Zero Extracted Spambase Features"):
                    non_zero = {
                        k: round(v, 4)
                        for k, v in result["features"].items()
                        if v > 0
                    }
                    if non_zero:
                        st.dataframe(
                            pd.DataFrame(list(non_zero.items()), columns=["Feature", "Value"]),
                            use_container_width=True,
                            hide_index=True,
                        )
                    else:
                        st.write("All extracted features were 0.")

    with tab_batch:
        st.write("Upload one or more `.txt` email files or a single `.csv` file to score them in batch.")

        txt_files = st.file_uploader(
            "Upload `.txt` emails",
            type=["txt"],
            accept_multiple_files=True,
            key="batch_txt",
        )
        csv_file = st.file_uploader(
            "Or upload a `.csv` file (with a `text` column or Spambase feature columns)",
            type=["csv"],
            key="batch_csv",
        )

        if st.button("Run Batch Scan", type="primary", use_container_width=True):
            batch_rows = []

            for uploaded in txt_files or []:
                content = uploaded.getvalue().decode("utf-8", errors="replace")
                res = predict_email_text(content, pipeline=model, threshold=threshold)
                batch_rows.append({
                    "file": uploaded.name,
                    "prediction": res["label"],
                    "spam_probability": res["spam_probability"],
                })

            if csv_file is not None:
                try:
                    csv_df = pd.read_csv(csv_file, encoding="latin-1")
                    csv_df.columns = [str(col).strip() for col in csv_df.columns]
                    scored_csv = score_uploaded_csv(csv_df, feature_names, model, threshold)
                    for _, row in scored_csv.iterrows():
                        batch_rows.append({
                            "file": f"{csv_file.name} [row {int(row['row'])}]",
                            "prediction": row["prediction"],
                            "spam_probability": row["spam_probability"],
                            "preview": row["source_preview"],
                        })
                except Exception as exc:
                    st.error(f"Could not process CSV: {exc}")

            if not batch_rows:
                st.warning("Upload at least one `.txt` or `.csv` file first.")
            else:
                out_df = pd.DataFrame(batch_rows)
                st.dataframe(out_df, use_container_width=True, hide_index=True)
                st.download_button(
                    label="Download Batch Results (CSV)",
                    data=out_df.to_csv(index=False).encode("utf-8"),
                    file_name="spam_scan_results.csv",
                    mime="text/csv",
                )

    with tab_history:
        if st.session_state["scan_history"]:
            st.dataframe(
                pd.DataFrame(st.session_state["scan_history"]),
                use_container_width=True,
                hide_index=True,
            )
            if st.button("Clear History"):
                st.session_state["scan_history"] = []
                st.rerun()
        else:
            st.info("No emails scanned yet in this session.")


if __name__ == "__main__":
    main()