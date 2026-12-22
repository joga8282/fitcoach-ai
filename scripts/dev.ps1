param(
    [Parameter(Position = 0)]
    [ValidateSet("api", "test", "gate", "drift", "mlflow", "up", "down", "logs", "ml-venv", "help")]
    [string]$Task = "help"
)

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$VenvPy = Join-Path $Root "ml\.venv\Scripts\python.exe"
$Py = if (Test-Path $VenvPy) { $VenvPy } else { "python" }

switch ($Task) {
    "api" {
        Write-Host "[FitCoach] Starting FastAPI dev server on http://localhost:8000 (using $Py) ..." -ForegroundColor Cyan
        & $Py -m uvicorn app.main:app --app-dir backend --reload --host 0.0.0.0 --port 8000
    }
    "test" {
        Write-Host "[FitCoach] Running full backend REST/WebSocket/DB/Video tests..." -ForegroundColor Cyan
        $env:PYTHONPATH = "$Root\backend"
        & $Py -m unittest discover -s backend/tests -v
    }
    "gate" {
        Write-Host "[FitCoach] Running MLOps ONNX Model Quality & Latency Gate..." -ForegroundColor Cyan
        & $Py ml/src/model_gate.py --models-dir ml/models --min-clip-f1 0.65 --max-p95-ms 30.0
    }
    "drift" {
        Write-Host "[FitCoach] Running PSI + KS-Test Data Drift Analysis (squat / pushup / lunge)..." -ForegroundColor Cyan
        & $Py ml/src/check_drift.py --config ml/configs/squat.yaml
        & $Py ml/src/check_drift.py --config ml/configs/pushup.yaml
        & $Py ml/src/check_drift.py --config ml/configs/lunge.yaml
    }
    "mlflow" {
        Write-Host "[FitCoach] Starting local MLflow UI on http://localhost:5000 ..." -ForegroundColor Cyan
        & (Join-Path $Root "ml\.venv\Scripts\mlflow.exe") ui --backend-store-uri sqlite:///ml/mlflow.db --host 127.0.0.1 --port 5000
    }
    "up" {
        Write-Host "[FitCoach] Starting Docker Compose MLOps stack..." -ForegroundColor Cyan
        docker compose up -d --build
    }
    "down" {
        Write-Host "[FitCoach] Stopping Docker Compose stack..." -ForegroundColor Yellow
        docker compose down
    }
    "logs" {
        docker compose logs -f api mlflow
    }
    "ml-venv" {
        Write-Host "[FitCoach] Creating Python 3.11 virtualenv via uv..." -ForegroundColor Cyan
        uv venv ml/.venv --python 3.11
        uv pip install --python ml/.venv/Scripts/python.exe -r ml/requirements.txt -r backend/requirements.txt
        Write-Host "[FitCoach] Done!" -ForegroundColor Green
    }
    default {
        Write-Host "Usage: .\scripts\dev.ps1 <task>" -ForegroundColor Cyan
        Write-Host "  api     - Run FastAPI server locally (http://localhost:8000)"
        Write-Host "  test    - Run REST, WebSocket, DB & Video integration tests"
        Write-Host "  gate    - Run MLOps ONNX Model Quality & Latency Gate"
        Write-Host "  drift   - Run PSI + KS-Test data drift check across 3 exercises"
        Write-Host "  mlflow  - Launch local MLflow UI (http://localhost:5000)"
        Write-Host "  up      - Start full Docker Compose MLOps stack"
        Write-Host "  down    - Stop Docker Compose stack"
        Write-Host "  logs    - Tail API & MLflow container logs"
    }
}
