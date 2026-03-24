#!/bin/bash
# Train SAR Change Detection Model
cd "$(dirname "$0")/.."

echo "=== Step 1: Generate synthetic SAR data ==="
python -m src.training.sar_change_detector

echo "=== Done ==="
