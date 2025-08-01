import streamlit as st
import pandas as pd
import json
import io
from pathlib import Path

st.set_page_config(page_title="Dictionary‑Based Classifier", page_icon="🗂️", layout="centered")

st.title("🗂️ Dictionary‑Based Text Classifier")

st.markdown(
    """
    Upload a **CSV** file that contains a text column to classify. You can also customise the
    dictionaries used for matching keywords. By default, two example dictionaries are provided.
    
    **Workflow**:
    1. Upload your CSV.
    2. Choose the column that contains the text you want to classify.
    3. Edit or replace the dictionaries below (JSON format).
    4. Click **Run Classification** to enrich your data.
    5. Download the results.
    """
)

# 1️⃣ Upload the dataset ------------------------------------------------------

uploaded_file = st.file_uploader("Upload your CSV dataset", type="csv")

df: pd.DataFrame | None = None
if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        st.success(f"Loaded {df.shape[0]:,} rows × {df.shape[1]} columns.")
        with st.expander("Preview data"):
            st.dataframe(df.head())
    except Exception as e:
        st.error(f"❌ Failed to read CSV: {e}")

# 2️⃣ Select text column ------------------------------------------------------

text_column: str | None = None
if df is not None:
    cols = list(df.columns)
    text_column = st.selectbox("Select the column containing text to classify", cols)

# 3️⃣ Edit dictionaries -------------------------------------------------------

DEFAULT_DICTIONARIES = {
    "urgency_marketing": {
        "limited", "limited time", "limited run", "limited edition", "order now",
        "last chance", "hurry", "while supplies last", "before they're gone",
        "selling out", "selling fast", "act now", "don't wait", "today only",
        "expires soon", "final hours", "almost gone",
    },
    "exclusive_marketing": {
        "exclusive", "exclusively", "exclusive offer", "exclusive deal",
        "members only", "vip", "special access", "invitation only",
        "premium", "privileged", "limited access", "select customers",
        "insider", "private sale", "early access",
    },
}

default_json_str = json.dumps({k: sorted(v) for k, v in DEFAULT_DICTIONARIES.items()}, indent=2)

dicts_json = st.text_area(
    "Edit dictionaries (JSON format: {category: [terms...]})",
    value=default_json_str,
    height=300,
)

# Utility functions ----------------------------------------------------------

def normalise_dict(raw_dict: dict[str, list[str]]) -> dict[str, set[str]]:
    """Lower‑case all terms and convert lists to sets."""
    return {k: {w.lower() for w in v} for k, v in raw_dict.items()}


def classify_text(text: str, dicts: dict[str, set[str]]) -> list[str]:
    """Return list of category names whose terms appear in *text* (case‑insensitive)."""
    text_lc = str(text).lower()
    return [name for name, terms in dicts.items() if any(term in text_lc for term in terms)]

# 4️⃣ Run classification ------------------------------------------------------

run_btn = st.button("🚀 Run Classification", disabled=df is None)

classified_df: pd.DataFrame | None = None

if run_btn and df is not None:
    # Parse dictionaries
    try:
        user_dict = json.loads(dicts_json)
        if not isinstance(user_dict, dict):
            raise ValueError("Top‑level JSON must be an object/dict")
        dicts = normalise_dict(user_dict)
    except Exception as e:
        st.error(f"❌ Invalid JSON for dictionaries: {e}")
        st.stop()

    # Apply classifier
    with st.spinner("Classifying…"):
        classified_df = df.copy()
        classified_df["categories"] = classified_df[text_column].apply(lambda x: classify_text(x, dicts))
        # One‑hot columns
        for cat in dicts:
            classified_df[cat] = classified_df["categories"].apply(lambda cats: cat in cats)

    st.success("✅ Classification complete!")
    with st.expander("Preview classified data"):
        st.dataframe(classified_df.head())

# 5️⃣ Download result ---------------------------------------------------------

if "classified_df" in locals() and classified_df is not None:
    buffer = io.BytesIO()
    classified_df.to_csv(buffer, index=False)
    buffer.seek(0)
    st.download_button(
        label="⬇️ Download classified CSV",
        data=buffer,
        file_name="classified_data.csv",
        mime="text/csv",
    )
