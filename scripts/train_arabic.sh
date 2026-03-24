#!/bin/bash
# Train Arabic Military Classifier
cd "$(dirname "$0")/.."

echo "=== Step 1: Generate synthetic training data ==="
python -m src.preprocessing.arabic_preprocessor

echo "=== Step 2: Train Arabic classifier ==="
python -m src.training.arabic_classifier

echo "=== Done ==="
