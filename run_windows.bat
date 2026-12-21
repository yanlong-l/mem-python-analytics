@echo off
chcp 65001 >nul
echo ====================================================================
echo   BUAA MEM Python Data Analytics Workbench - Windows Launcher
echo ====================================================================
python scripts\check_env.py
if errorlevel 1 (
    echo [INFO] Installing missing packages from requirements.txt ...
    pip install -r requirements.txt
)
if not exist "data\results\13_series_scorecard_and_clusters.csv" (
    echo [INFO] Running full analysis pipeline first ...
    python main.py
)
echo [INFO] Launching Streamlit Interactive Workbench ...
streamlit run app.py
pause
