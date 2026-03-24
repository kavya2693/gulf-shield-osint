# Gulf Shield OSINT

**Arabic-native OSINT + Desert-optimized SAR Change Detection for Gulf Defense Intelligence**

> Western AI security tools don't understand Arabic and don't work in deserts. This one does.

## Problem

Existing defense intelligence systems are trained on Western geographies (urban/temperate terrain) and English-language data — creating a critical gap for Middle Eastern security operations.

## Solution

A Gulf-native intelligence pipeline combining:
1. **Arabic OSINT Analyzer** — LoRA fine-tuned CAMeLBERT classifying Arabic social media for military intelligence signals
2. **Desert SAR Change Detector** — Siamese U-Net detecting construction, vehicle activity, and fortifications in arid terrain from free Sentinel-1 satellite imagery

## Quick Start

```bash
# 1. Clone and setup
git clone https://github.com/YOUR_USERNAME/gulf-shield-osint.git
cd gulf-shield-osint
pip install -r requirements.txt

# 2. Copy env file and add your credentials
cp .env.example .env

# 3. Generate training data and train models
bash scripts/train_arabic.sh
bash scripts/train_sar.sh

# 4. Launch dashboard
streamlit run ui/app.py
```

Open http://localhost:8501 in your browser.

## Architecture

```
Telegram Channels ──► Arabic Preprocessor ──► CAMeLBERT (LoRA) ──► Classification
                                                                        │
                                                                        ▼
                                                                  ALERT FUSION ──► Dashboard
                                                                        ▲
                                                                        │
Sentinel-1 SAR ──► Image Pairs ──► U-Net (ResNet34) ──► Change Map ─────┘
```

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Arabic NLP | CAMeLBERT + LoRA (PEFT) |
| SAR Detection | U-Net + ResNet34 (segmentation-models-pytorch) |
| Data Collection | Telethon (Telegram API) |
| Satellite Data | Sentinel-1 GRD (free, ESA Copernicus) |
| Dashboard | Streamlit + Folium + Plotly |
| Training | PyTorch + HuggingFace Transformers |

## Project Structure

```
gulf-shield-osint/
├── configs/config.yaml          # All model & pipeline configuration
├── src/
│   ├── collector/               # Telegram data collection
│   ├── preprocessing/           # Arabic text cleaning + labeling
│   ├── training/
│   │   ├── arabic_classifier.py # LoRA fine-tuning pipeline
│   │   └── sar_change_detector.py # U-Net training pipeline
│   └── inference/pipeline.py    # Unified alert pipeline
├── ui/app.py                    # Streamlit dashboard
├── scripts/                     # Training & run scripts
├── data/                        # Data directory (gitignored)
└── models/                      # Saved models (gitignored)
```

## USP

- **Arabic-native**: Built on Jais/CAMeLBERT — not translated English models
- **Desert-optimized**: SAR models tuned for arid terrain where Western models fail
- **Free data**: Uses Sentinel-1 (ESA) + public Telegram channels
- **Your dataset is your moat**: The labeled Arabic military corpus + Gulf terrain labels are proprietary IP

## License

MIT
