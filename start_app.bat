@echo off
cd /d D:\sonia\next-word-prediction
call venv\Scripts\activate.bat
echo.
echo ===================================
echo Starting Streamlit Application
echo ===================================
echo.
echo Application will open in browser...
echo URL: http://localhost:8501
echo.
streamlit run app.py
pause
