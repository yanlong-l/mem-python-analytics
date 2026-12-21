#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
echo "===================================================================="
echo "  BUAA MEM Python Data Analytics Workbench - macOS/Linux Launcher"
echo "===================================================================="
python3 scripts/check_env.py
if [ ! -f "data/results/13_series_scorecard_and_clusters.csv" ]; then
    echo "[INFO] Running full analysis pipeline first ..."
    python3 main.py
fi
echo "[INFO] Launching Streamlit Interactive Workbench ..."
streamlit run app.py
