# RadioAI - demarrage local autonome (Windows PowerShell 5.1+)
# Executer depuis le dossier extrait avec :
# powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\01_INSTALLER_ET_LANCER.ps1"
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

Write-Host "== RadioAI : installation et demarrage ==" -ForegroundColor Cyan
if (-not (Get-Command py -ErrorAction SilentlyContinue)) { throw 'Python Launcher introuvable : installer Python 3.11 avec py -3.11.' }
& py -3.11 --version
if ($LASTEXITCODE -ne 0) { throw 'Python 3.11 est necessaire. Installer Python 3.11 et relancer.' }

$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path $python)) {
    Write-Host '[1/4] Creation de .venv ...'
    & py -3.11 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Echec de creation de .venv.' }
}

$ready = $false
if (Test-Path $python) {
    try {
        & $python -c 'import torch, torchvision, torchxrayvision, fastapi, uvicorn, multipart; print("Bibliotheques presentes")' *> $null
        if ($LASTEXITCODE -eq 0) { $ready = $true }
    } catch { $ready = $false }
}
if (-not $ready) {
    Write-Host '[2/4] Installation CPU des dependances : plusieurs minutes la premiere fois ...'
    & $python -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) { throw 'Mise a jour pip en echec.' }
    & $python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    if ($LASTEXITCODE -ne 0) { throw 'Installation PyTorch en echec.' }
    & $python -m pip install -r '.\requirements_api.txt'
    if ($LASTEXITCODE -ne 0) { throw 'Installation requirements_api.txt en echec.' }
    & $python -m pip install torchxrayvision
    if ($LASTEXITCODE -ne 0) { throw 'Installation torchxrayvision en echec.' }
}

# Keys are read from a local .env file (never committed). Copy .env.example to .env and fill it in.
$envFile = Join-Path $PSScriptRoot '.env'
if (Test-Path -LiteralPath $envFile) {
    Get-Content -LiteralPath $envFile | ForEach-Object {
        if ($_ -match '^\s*([A-Z_][A-Z0-9_]*)\s*=\s*(.*?)\s*$' -and $matches[2] -ne '') {
            Set-Item -Path ("env:" + $matches[1]) -Value $matches[2]
        }
    }
}
if ([string]::IsNullOrWhiteSpace($env:GROQ_API_KEY)) { throw 'GROQ_API_KEY missing: copy .env.example to .env and set your Groq key.' }
if ([string]::IsNullOrWhiteSpace($env:RADIOAI_API_KEY)) { throw 'RADIOAI_API_KEY missing: copy .env.example to .env and set a long random value.' }

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) { throw 'Docker Desktop manque. Installer/ouvrir Docker Desktop puis relancer.' }
& docker info --format '{{.ServerVersion}}'
if ($LASTEXITCODE -ne 0) { throw 'Docker Desktop ne repond pas. Ouvrir Docker Desktop puis relancer.' }

Write-Host '[3/4] Demarrage n8n avec Docker Compose ...'
& docker compose -p radioai_remise -f '.\docker-compose.n8n.yml' up -d
if ($LASTEXITCODE -ne 0) {
    throw 'Docker/n8n ne demarre pas. Si le port 5678 est occupe : docker ps, puis docker stop NOM_ANCIEN_N8N (ne pas supprimer les volumes).'
}

Write-Host '[4/4] Demarrage FastAPI dans CE terminal ...' -ForegroundColor Green
Write-Host 'n8n : http://localhost:5678' -ForegroundColor Green
Write-Host 'IMPORTANT : au premier lancement, importer radioai_workflow.json et cliquer Publish dans n8n.'
Write-Host 'Laisser cette fenetre ouverte ; Ctrl+C arrete FastAPI.' -ForegroundColor Yellow
& $python -m uvicorn radioai_api:app --host 0.0.0.0 --port 8000
if ($LASTEXITCODE -ne 0) { throw 'FastAPI ne peut pas demarrer. Verifier que le port 8000 est libre.' }
