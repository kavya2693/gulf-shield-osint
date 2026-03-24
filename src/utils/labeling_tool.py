"""
Simple Streamlit Labeling Tool for Arabic OSINT Data
Helps manually label Arabic texts for model training.

Run: streamlit run src/utils/labeling_tool.py --server.port 8502
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import streamlit as st
import pandas as pd
from src.preprocessing.arabic_preprocessor import ArabicPreprocessor

st.set_page_config(page_title="Arabic OSINT Labeler", layout="wide")

LABELS = [
    "military_movement",
    "equipment_sighting",
    "conflict_escalation",
    "casualty_report",
    "political_statement",
    "irrelevant",
]

LABEL_DESCRIPTIONS = {
    "military_movement": "Troop movements, deployments, repositioning, convoys",
    "equipment_sighting": "Weapons, vehicles, drones, ships, aircraft spotted",
    "conflict_escalation": "Attacks, shelling, airstrikes, clashes, explosions",
    "casualty_report": "Deaths, injuries, casualties, body counts",
    "political_statement": "Diplomatic statements, negotiations, UN, government",
    "irrelevant": "Weather, sports, food, shopping, entertainment",
}

st.title("Arabic OSINT Data Labeler")

# Load data
data_source = st.sidebar.selectbox(
    "Data Source",
    ["Upload CSV", "Use processed data", "Paste text"],
)

if data_source == "Upload CSV":
    uploaded = st.file_uploader("Upload CSV with 'text' column", type=["csv"])
    if uploaded:
        df = pd.read_csv(uploaded)
        if "label" not in df.columns:
            df["label"] = ""
    else:
        st.info("Upload a CSV file with a 'text' column to start labeling.")
        st.stop()

elif data_source == "Use processed data":
    processed_files = list(Path("data/processed").glob("*.csv"))
    if processed_files:
        selected = st.sidebar.selectbox("Select file", processed_files)
        df = pd.read_csv(selected)
        if "label" not in df.columns:
            df["label"] = ""
    else:
        st.warning("No processed data found. Run the Telegram scraper first.")
        st.stop()

elif data_source == "Paste text":
    raw_text = st.text_area("Paste Arabic texts (one per line)", height=200)
    if raw_text.strip():
        lines = [l.strip() for l in raw_text.strip().split("\n") if l.strip()]
        df = pd.DataFrame({"text": lines, "label": ""})
    else:
        st.info("Paste Arabic texts above, one per line.")
        st.stop()

# Session state for labels
if "labels" not in st.session_state:
    st.session_state.labels = df["label"].tolist()
if "current_idx" not in st.session_state:
    st.session_state.current_idx = 0

# Stats
total = len(df)
labeled = sum(1 for l in st.session_state.labels if l)
st.sidebar.metric("Total", total)
st.sidebar.metric("Labeled", labeled)
st.sidebar.metric("Remaining", total - labeled)
st.sidebar.progress(labeled / total if total > 0 else 0)

# Label descriptions
st.sidebar.markdown("### Label Guide")
for label, desc in LABEL_DESCRIPTIONS.items():
    st.sidebar.markdown(f"**{label}**: {desc}")

# Navigation
nav_col1, nav_col2, nav_col3 = st.columns([1, 3, 1])
with nav_col1:
    if st.button("Previous") and st.session_state.current_idx > 0:
        st.session_state.current_idx -= 1
with nav_col3:
    if st.button("Next") and st.session_state.current_idx < total - 1:
        st.session_state.current_idx += 1
with nav_col2:
    st.session_state.current_idx = st.slider(
        "Sample", 0, total - 1, st.session_state.current_idx
    )

# Current sample
idx = st.session_state.current_idx
row = df.iloc[idx]

st.markdown(f"### Sample {idx + 1} / {total}")
st.markdown(
    f'<div style="direction: rtl; text-align: right; font-size: 18px; '
    f'background: #1a1a2e; padding: 20px; border-radius: 10px; '
    f'border: 1px solid #333;">{row["text"]}</div>',
    unsafe_allow_html=True,
)

# Label buttons
st.markdown("### Assign Label")
cols = st.columns(len(LABELS))
for i, label in enumerate(LABELS):
    with cols[i]:
        current = st.session_state.labels[idx]
        btn_type = "primary" if current == label else "secondary"
        if st.button(label.replace("_", "\n"), key=f"btn_{label}", type=btn_type):
            st.session_state.labels[idx] = label
            # Auto-advance
            if idx < total - 1:
                st.session_state.current_idx += 1
            st.rerun()

# Show current label
current_label = st.session_state.labels[idx]
if current_label:
    st.success(f"Current label: **{current_label}**")
else:
    st.warning("Not labeled yet")

# Save
st.markdown("---")
if st.button("Save Labels", type="primary"):
    df["label"] = st.session_state.labels
    output_path = Path("data/labeled/manually_labeled.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8")
    st.success(f"Saved {labeled} labeled samples to {output_path}")

# Export labeled only
if st.button("Export Labeled Only"):
    df["label"] = st.session_state.labels
    labeled_df = df[df["label"] != ""]
    if len(labeled_df) > 0:
        st.download_button(
            f"Download {len(labeled_df)} labeled samples",
            labeled_df.to_csv(index=False, encoding="utf-8"),
            "labeled_data.csv",
            "text/csv",
        )
