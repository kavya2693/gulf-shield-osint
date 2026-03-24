#!/bin/bash
# Launch the Gulf Shield OSINT Dashboard
cd "$(dirname "$0")/.."
streamlit run ui/app.py --server.port 8501 --server.address localhost
