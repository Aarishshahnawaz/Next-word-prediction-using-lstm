Write-Host ""
Write-Host "=========================================" -ForegroundColor Cyan
Write-Host "  Next Word Prediction - LSTM" -ForegroundColor Green
Write-Host "=========================================" -ForegroundColor Cyan
Write-Host ""

Set-Location -Path "D:\sonia\next-word-prediction"

Write-Host "Activating virtual environment..." -ForegroundColor Yellow
& ".\venv\Scripts\Activate.ps1"

Write-Host ""
Write-Host "Starting Streamlit application..." -ForegroundColor Yellow
Write-Host "URL: http://localhost:8501" -ForegroundColor Cyan
Write-Host ""
Write-Host "Press Ctrl+C to stop the application" -ForegroundColor Gray
Write-Host ""

streamlit run app.py
