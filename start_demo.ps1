# Boi-GPT Studio launcher (FastAPI http://localhost:8000 + Next.js http://localhost:3000)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$Python = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    Write-Host "Creating Python virtual environment at .venv..." -ForegroundColor Cyan
    python -m venv .venv
    & $Python -m pip install --upgrade pip
    & $Python -m pip install -r requirements.txt
    & $Python -m pip install -r backend\requirements.txt
}

if (-not (Test-Path (Join-Path $Root "frontend\node_modules"))) {
    Write-Host "Installing frontend npm packages..." -ForegroundColor Cyan
    Push-Location (Join-Path $Root "frontend")
    npm install
    Pop-Location
}

Write-Host "Starting FastAPI backend on http://localhost:8000 ..." -ForegroundColor Green
$BackendProc = Start-Process -FilePath $Python -ArgumentList "-m uvicorn backend.main:app --host 0.0.0.0 --port 8000" -WorkingDirectory $Root -PassThru

Write-Host "Starting Next.js Studio frontend on http://localhost:3000 ..." -ForegroundColor Green
$FrontendProc = Start-Process -FilePath "npm.cmd" -ArgumentList "run dev -- --port 3000" -WorkingDirectory (Join-Path $Root "frontend") -PassThru

Write-Host ""
Write-Host "Boi-GPT Studio is launching:" -ForegroundColor Cyan
Write-Host "  Frontend UI : http://localhost:3000"
Write-Host "  Backend API : http://localhost:8000/docs"
Write-Host "Press Enter in this window to stop both servers." -ForegroundColor Yellow

try {
    Read-Host | Out-Null
} finally {
    if ($BackendProc -and -not $BackendProc.HasExited) { Stop-Process -Id $BackendProc.Id -Force }
    if ($FrontendProc -and -not $FrontendProc.HasExited) { Stop-Process -Id $FrontendProc.Id -Force }
    Write-Host "Stopped backend and frontend servers." -ForegroundColor Gray
}
