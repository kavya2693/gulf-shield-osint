"""
Gulf Shield OSINT — Intelligence Dashboard
Main Streamlit application.
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import folium
from streamlit_folium import st_folium
from datetime import datetime, timedelta

from src.inference.pipeline import Alert, IntelligencePipeline, generate_demo_alerts

# ─── Page Config ───
st.set_page_config(
    page_title="Gulf Shield OSINT",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───
st.markdown("""
<style>
    .stApp {
        background-color: #0e1117;
    }
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid #1e3a5f;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        margin: 5px;
    }
    .metric-value {
        font-size: 36px;
        font-weight: bold;
        color: #00d4ff;
    }
    .metric-label {
        font-size: 14px;
        color: #8892b0;
        margin-top: 5px;
    }
    .alert-critical {
        border-left: 4px solid #ff4444;
        background: rgba(255, 68, 68, 0.1);
        padding: 12px;
        border-radius: 0 8px 8px 0;
        margin: 8px 0;
    }
    .alert-high {
        border-left: 4px solid #ff8c00;
        background: rgba(255, 140, 0, 0.1);
        padding: 12px;
        border-radius: 0 8px 8px 0;
        margin: 8px 0;
    }
    .alert-medium {
        border-left: 4px solid #ffd700;
        background: rgba(255, 215, 0, 0.1);
        padding: 12px;
        border-radius: 0 8px 8px 0;
        margin: 8px 0;
    }
    .alert-low {
        border-left: 4px solid #4CAF50;
        background: rgba(76, 175, 80, 0.1);
        padding: 12px;
        border-radius: 0 8px 8px 0;
        margin: 8px 0;
    }
    .header-title {
        background: linear-gradient(90deg, #00d4ff, #0099ff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 32px;
        font-weight: bold;
    }
    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0a0f1a 0%, #121929 100%);
    }
</style>
""", unsafe_allow_html=True)


# ─── Session State ───
if "alerts" not in st.session_state:
    st.session_state.alerts = generate_demo_alerts()
if "pipeline" not in st.session_state:
    st.session_state.pipeline = None


def get_alerts_df():
    """Convert alerts to DataFrame."""
    data = [a.to_dict() for a in st.session_state.alerts]
    if not data:
        return pd.DataFrame()
    df = pd.DataFrame(data)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def _demo_classify(text):
    """Keyword-based demo classifier when no model is trained."""
    military_kw = ["تحرك", "قوات", "جيش", "انتشار", "تعزيز", "رتل"]
    equipment_kw = ["طائر", "مسير", "صاروخ", "دبابة", "مدرع", "سفين"]
    escalation_kw = ["قصف", "غارة", "اشتباك", "هجوم", "تفجير", "معركة"]
    casualty_kw = ["شهيد", "قتيل", "جريح", "إصابة", "ضحايا", "مقتل"]
    political_kw = ["بيان", "مفاوضات", "سياسي", "دبلوماسي", "وزير", "مجلس"]

    scores = {
        "military_movement": sum(1 for kw in military_kw if kw in text) * 0.15,
        "equipment_sighting": sum(1 for kw in equipment_kw if kw in text) * 0.15,
        "conflict_escalation": sum(1 for kw in escalation_kw if kw in text) * 0.15,
        "casualty_report": sum(1 for kw in casualty_kw if kw in text) * 0.15,
        "political_statement": sum(1 for kw in political_kw if kw in text) * 0.15,
        "irrelevant": 0.1,
    }

    total = sum(scores.values()) or 1
    scores = {k: round(v / total, 4) for k, v in scores.items()}

    best = max(scores, key=scores.get)
    return [{
        "text": text[:100],
        "label": best,
        "confidence": scores[best],
        "all_scores": scores,
    }]


# ─── Sidebar ───
with st.sidebar:
    st.markdown('<p class="header-title">GULF SHIELD</p>', unsafe_allow_html=True)
    st.markdown("**Arabic OSINT + SAR Intelligence**")
    st.divider()

    page = st.radio(
        "Navigation",
        ["Dashboard", "OSINT Analyzer", "SAR Viewer", "Model Status"],
        label_visibility="collapsed",
    )

    st.divider()

    # Quick stats
    df = get_alerts_df()
    if not df.empty:
        critical = len(df[df["severity"] == "CRITICAL"])
        high = len(df[df["severity"] == "HIGH"])
        st.metric("Critical Alerts", critical)
        st.metric("High Alerts", high)
        st.metric("Total Alerts", len(df))

    st.divider()
    st.caption("Gulf Shield OSINT v0.1.0")
    st.caption("Arabic NLP + SAR Change Detection")


# ═══════════════════════════════════════════
# DASHBOARD PAGE
# ═══════════════════════════════════════════
if page == "Dashboard":
    st.markdown("## Intelligence Dashboard")
    st.caption(f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    df = get_alerts_df()

    # ─── Metrics Row ───
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{len(df)}</div>
            <div class="metric-label">Total Alerts</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        critical = len(df[df["severity"] == "CRITICAL"]) if not df.empty else 0
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="color: #ff4444">{critical}</div>
            <div class="metric-label">Critical</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        high = len(df[df["severity"] == "HIGH"]) if not df.empty else 0
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="color: #ff8c00">{high}</div>
            <div class="metric-label">High</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        osint_count = len(df[df["source"] == "osint"]) if not df.empty else 0
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="color: #00d4ff">{osint_count}</div>
            <div class="metric-label">OSINT Signals</div>
        </div>
        """, unsafe_allow_html=True)

    with col5:
        sar_count = len(df[df["source"] == "sar"]) if not df.empty else 0
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="color: #9b59b6">{sar_count}</div>
            <div class="metric-label">SAR Detections</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("")

    # ─── Map + Alerts Feed ───
    map_col, feed_col = st.columns([3, 2])

    with map_col:
        st.markdown("### Threat Map")
        m = folium.Map(
            location=[16.0, 44.0],
            zoom_start=6,
            tiles="CartoDB dark_matter",
        )

        severity_colors = {
            "CRITICAL": "red",
            "HIGH": "orange",
            "MEDIUM": "yellow",
            "LOW": "green",
        }

        if not df.empty:
            for _, row in df.iterrows():
                loc = row.get("location")
                if loc and isinstance(loc, dict) and "lat" in loc:
                    color = severity_colors.get(row["severity"], "blue")
                    folium.CircleMarker(
                        location=[loc["lat"], loc["lon"]],
                        radius=8 + (row["confidence"] * 10),
                        color=color,
                        fill=True,
                        fill_opacity=0.7,
                        popup=folium.Popup(
                            f"<b>{row['category']}</b><br>"
                            f"Severity: {row['severity']}<br>"
                            f"Confidence: {row['confidence']:.0%}<br>"
                            f"Source: {row['source'].upper()}<br>"
                            f"<br>{row['text'][:150]}",
                            max_width=300,
                        ),
                    ).add_to(m)

        st_folium(m, width=None, height=500)

    with feed_col:
        st.markdown("### Live Alert Feed")

        if not df.empty:
            sorted_df = df.sort_values("timestamp", ascending=False)
            for _, row in sorted_df.iterrows():
                severity_class = row["severity"].lower()
                source_badge = "OSINT" if row["source"] == "osint" else "SAR"
                source_color = "#00d4ff" if row["source"] == "osint" else "#9b59b6"

                st.markdown(f"""
                <div class="alert-{severity_class}">
                    <span style="color: {source_color}; font-weight: bold; font-size: 11px;">{source_badge}</span>
                    <span style="color: #666; font-size: 11px;"> | {row['severity']} | {row['confidence']:.0%}</span>
                    <br>
                    <span style="font-size: 13px; direction: rtl; text-align: right; display: block;">{row['text'][:200]}</span>
                    <span style="color: #555; font-size: 11px;">{row['timestamp'].strftime('%Y-%m-%d %H:%M')}</span>
                </div>
                """, unsafe_allow_html=True)

    # ─── Charts Row ───
    st.markdown("---")
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.markdown("### Alerts by Category")
        if not df.empty:
            cat_counts = df["category"].value_counts().reset_index()
            cat_counts.columns = ["Category", "Count"]
            fig = px.bar(
                cat_counts, x="Category", y="Count",
                color="Count",
                color_continuous_scale=["#1a1a2e", "#00d4ff"],
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#8892b0",
                showlegend=False,
            )
            st.plotly_chart(fig, use_container_width=True)

    with chart_col2:
        st.markdown("### Severity Distribution")
        if not df.empty:
            sev_counts = df["severity"].value_counts().reset_index()
            sev_counts.columns = ["Severity", "Count"]
            colors = {"CRITICAL": "#ff4444", "HIGH": "#ff8c00", "MEDIUM": "#ffd700", "LOW": "#4CAF50"}
            fig = px.pie(
                sev_counts, values="Count", names="Severity",
                color="Severity",
                color_discrete_map=colors,
                hole=0.4,
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#8892b0",
            )
            st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════
# OSINT ANALYZER PAGE
# ═══════════════════════════════════════════
elif page == "OSINT Analyzer":
    st.markdown("## Arabic OSINT Analyzer")
    st.caption("Classify Arabic text for military intelligence signals")

    # Text input
    input_text = st.text_area(
        "Enter Arabic text to analyze",
        height=150,
        placeholder="الصق النص العربي هنا للتحليل...\nPaste Arabic text here for analysis...",
    )

    col1, col2 = st.columns([1, 4])
    with col1:
        analyze_btn = st.button("Analyze", type="primary", use_container_width=True)

    if analyze_btn and input_text.strip():
        # Try to use trained model, fall back to keyword-based demo
        model_path = Path("models/arabic_classifier/best_model")
        if model_path.exists():
            try:
                from src.training.arabic_classifier import ArabicMilitaryClassifier
                classifier = ArabicMilitaryClassifier.load_trained(str(model_path))
                results = classifier.predict([input_text])
            except Exception as e:
                st.error(f"Model error: {e}. Using demo classifier.")
                results = _demo_classify(input_text)
        else:
            st.info("No trained model found. Using keyword-based demo classifier. Train the model for real predictions.")
            results = _demo_classify(input_text)

        if results:
            r = results[0]
            st.markdown("### Classification Result")

            res_col1, res_col2, res_col3 = st.columns(3)
            with res_col1:
                severity_color = {"CRITICAL": "red", "HIGH": "orange", "MEDIUM": "yellow", "LOW": "green"}.get(
                    Alert.SEVERITY_LEVELS.get(r["label"], ""), "blue"
                )
                st.markdown(f"**Category:** `{r['label']}`")
            with res_col2:
                st.markdown(f"**Confidence:** `{r['confidence']:.1%}`")
            with res_col3:
                st.markdown(f"**Severity:** `{Alert.SEVERITY_LEVELS.get(r['label'], 'N/A')}`")

            # Score breakdown
            st.markdown("### Score Breakdown")
            scores_df = pd.DataFrame([
                {"Category": k, "Score": v}
                for k, v in r["all_scores"].items()
            ])
            fig = px.bar(
                scores_df, x="Category", y="Score",
                color="Score",
                color_continuous_scale=["#1a1a2e", "#00d4ff"],
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#8892b0",
            )
            st.plotly_chart(fig, use_container_width=True)

    # Batch upload
    st.markdown("---")
    st.markdown("### Batch Analysis")
    uploaded = st.file_uploader("Upload CSV with 'text' column", type=["csv"])
    if uploaded:
        batch_df = pd.read_csv(uploaded)
        if "text" in batch_df.columns:
            st.info(f"Loaded {len(batch_df)} rows. Click Analyze Batch to process.")
            if st.button("Analyze Batch"):
                # Process with model or demo
                results = []
                for text in batch_df["text"].dropna():
                    r = _demo_classify(text)
                    if r:
                        results.append(r[0])
                results_df = pd.DataFrame(results)
                st.dataframe(results_df, use_container_width=True)
                st.download_button(
                    "Download Results",
                    results_df.to_csv(index=False),
                    "osint_results.csv",
                    "text/csv",
                )


# ═══════════════════════════════════════════
# SAR VIEWER PAGE
# ═══════════════════════════════════════════
elif page == "SAR Viewer":
    st.markdown("## SAR Change Detection Viewer")
    st.caption("Upload Sentinel-1 SAR image pairs to detect changes in desert terrain")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Before Image (T1)")
        before_file = st.file_uploader("Upload before SAR image", type=["png", "jpg", "tif"], key="before")
        if before_file:
            st.image(before_file, caption="Before", use_container_width=True)

    with col2:
        st.markdown("### After Image (T2)")
        after_file = st.file_uploader("Upload after SAR image", type=["png", "jpg", "tif"], key="after")
        if after_file:
            st.image(after_file, caption="After", use_container_width=True)

    if before_file and after_file:
        if st.button("Detect Changes", type="primary"):
            with st.spinner("Processing SAR pair..."):
                model_path = Path("models/sar_detector/best_model.pt")
                if model_path.exists():
                    try:
                        import torch
                        from PIL import Image
                        import io
                        from src.training.sar_change_detector import SARChangeTrainer

                        before_img = Image.open(io.BytesIO(before_file.read()))
                        after_img = Image.open(io.BytesIO(after_file.read()))

                        trainer = SARChangeTrainer()
                        trainer.setup_model()
                        trainer.model.load_state_dict(torch.load(model_path, weights_only=True))
                        pred_mask, summary = trainer.predict(before_img, after_img)

                        st.markdown("### Change Detection Results")
                        import numpy as np
                        from PIL import Image as PILImage

                        # Colorize mask
                        color_map = {
                            0: [0, 0, 0],        # no change - black
                            1: [255, 0, 0],       # new construction - red
                            2: [255, 165, 0],     # vehicle activity - orange
                            3: [255, 255, 0],     # road change - yellow
                            4: [148, 0, 211],     # fortification - purple
                        }
                        colored = np.zeros((*pred_mask.shape, 3), dtype=np.uint8)
                        for cls_id, color in color_map.items():
                            colored[pred_mask == cls_id] = color

                        st.image(colored, caption="Change Heatmap", use_container_width=True)

                        st.markdown("### Change Summary")
                        for change_type, pct in summary.items():
                            if change_type != "no_change" and pct > 0:
                                st.metric(change_type.replace("_", " ").title(), f"{pct:.1f}%")

                    except Exception as e:
                        st.error(f"Error: {e}")
                else:
                    st.warning(
                        "SAR model not trained yet. Train it first:\n\n"
                        "```bash\ncd gulf-shield-osint\npython -m src.training.sar_change_detector\n```"
                    )

    # Demo with synthetic data
    st.markdown("---")
    st.markdown("### Quick Demo (Synthetic Data)")
    if st.button("Run Demo on Synthetic SAR Pair"):
        demo_before = Path("data/satellite/synthetic/val/before/0000.png")
        demo_after = Path("data/satellite/synthetic/val/after/0000.png")
        sar_model = Path("models/sar_detector/best_model.pt")

        if demo_before.exists() and demo_after.exists():
            demo_col1, demo_col2 = st.columns(2)
            with demo_col1:
                st.image(str(demo_before), caption="Before (T1)", use_container_width=True)
            with demo_col2:
                st.image(str(demo_after), caption="After (T2)", use_container_width=True)

            if sar_model.exists():
                try:
                    import torch
                    import numpy as np
                    from src.training.sar_change_detector import SARChangeTrainer
                    trainer = SARChangeTrainer()
                    trainer.setup_model()
                    trainer.model.load_state_dict(
                        torch.load(str(sar_model), weights_only=True, map_location="cpu")
                    )
                    pred_mask, summary = trainer.predict(str(demo_before), str(demo_after))

                    colored = np.zeros((*pred_mask.shape, 3), dtype=np.uint8)
                    color_map_dict = {
                        1: [255, 0, 0], 2: [255, 165, 0],
                        3: [255, 255, 0], 4: [148, 0, 211],
                    }
                    for cls_id, color in color_map_dict.items():
                        colored[pred_mask == cls_id] = color

                    st.image(colored, caption="Predicted Changes", use_container_width=True)
                    st.markdown("### Change Summary")
                    summary_cols = st.columns(4)
                    idx = 0
                    for change_type, pct in summary.items():
                        if change_type != "no_change":
                            with summary_cols[idx % 4]:
                                st.metric(change_type.replace("_", " ").title(), f"{pct:.1f}%")
                            idx += 1
                except Exception as e:
                    st.error(f"Error: {e}")
            else:
                st.warning("SAR model not trained. Train it first to see predictions.")
        else:
            st.warning("No synthetic data. Run: `python -c \"from src.training.sar_change_detector import generate_synthetic_sar_data; generate_synthetic_sar_data()\"`")

    # Instructions
    st.markdown("---")
    st.markdown("### How to Get Real SAR Data")
    st.markdown("""
    1. Go to [Copernicus Browser](https://dataspace.copernicus.eu/browser/)
    2. Search for **Sentinel-1 GRD** images over your area of interest
    3. Select two images of the same area at different dates
    4. Download and upload them above

    **Tip:** Focus on UAE borders, Yemen, or Saudi Arabia for Gulf-relevant analysis.
    The model is optimized for **arid/desert terrain** — this is the USP.

    **Available AOIs in the downloader:**
    - UAE Eastern Border
    - Yemen Marib Region
    - Saudi-Yemen Border
    - Aden Port Area
    - Strait of Hormuz
    - Southern Red Sea / Bab el-Mandeb
    """)


# ═══════════════════════════════════════════
# MODEL STATUS PAGE
# ═══════════════════════════════════════════
elif page == "Model Status":
    st.markdown("## Model Status & Training")

    # Arabic Classifier Status
    st.markdown("### Arabic OSINT Classifier")
    arabic_path = Path("models/arabic_classifier/best_model")
    if arabic_path.exists():
        st.success("Model trained and ready")
        st.json({
            "base_model": "CAMeL-Lab/bert-base-arabic-camelbert-mix",
            "method": "LoRA fine-tuning",
            "classes": 6,
            "status": "READY",
        })
    else:
        st.warning("Model not trained yet")
        st.code(
            "# Step 1: Generate synthetic training data\n"
            "python -m src.preprocessing.arabic_preprocessor\n\n"
            "# Step 2: Train the classifier\n"
            "python -m src.training.arabic_classifier",
            language="bash",
        )

    st.markdown("---")

    # SAR Detector Status
    st.markdown("### SAR Change Detector")
    sar_path = Path("models/sar_detector/best_model.pt")
    if sar_path.exists():
        st.success("Model trained and ready")
        st.json({
            "architecture": "U-Net (ResNet34 encoder)",
            "input": "2-channel (before + after SAR)",
            "classes": 5,
            "status": "READY",
        })
    else:
        st.warning("Model not trained yet")
        st.code(
            "# Step 1: Generate synthetic SAR data (for testing)\n"
            "python -m src.training.sar_change_detector\n\n"
            "# Step 2: Train with real Sentinel-1 data\n"
            "# Download from https://dataspace.copernicus.eu",
            language="bash",
        )

    st.markdown("---")

    # Pipeline info
    st.markdown("### Pipeline Architecture")
    st.markdown("""
    ```
    Telegram Channels ──► Arabic Preprocessor ──► CAMeLBERT (LoRA)
                                                      │
                                                      ▼
                                              Classification
                                              ┌─────────────┐
                                              │ military_mov │
                                              │ equipment    │
                                              │ escalation   │──► ALERT FUSION ──► Dashboard
                                              │ casualty     │         ▲
                                              │ political    │         │
                                              │ irrelevant   │         │
                                              └─────────────┘         │
                                                                      │
    Sentinel-1 SAR ──► Image Pairs ──► Siamese U-Net ──► Change Map ──┘
    ```
    """)

    st.markdown("### Tech Stack")
    st.markdown("""
    | Component | Technology |
    |-----------|-----------|
    | Arabic NLP | CAMeLBERT + LoRA (PEFT) |
    | SAR Detection | U-Net + ResNet34 (segmentation-models-pytorch) |
    | Data Collection | Telethon (Telegram API) |
    | Dashboard | Streamlit + Folium + Plotly |
    | Satellite Data | Sentinel-1 (free, ESA Copernicus) |
    """)
