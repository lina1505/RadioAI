# RadioAI - Test end-to-end sur une vraie radiographie du dossier ImageTest
# Image par defaut : ImageTest\demo_01_val022_opacity.png
#
# A lancer depuis le dossier RadioAI (avec FastAPI et n8n deja demarres) :
# powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\02_TESTER_RADIOAI.ps1"
#
# Pour tester une autre image :
# powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\02_TESTER_RADIOAI.ps1" -Image "ImageTest\demo_02_val039_opacity.png"
#
# Pour exiger en plus un RAG actif ET au moins une question documentaire :
# powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\02_TESTER_RADIOAI.ps1" -RequireRichDemo
#
# Ne modifie ni le modele, ni l'API, ni le workflow n8n.

param(
    [string]$Image = 'ImageTest\demo_01_val022_opacity.png',
    [switch]$RequireRichDemo,
    [string]$ApiKey = ''
)

$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

# Utilise la meme cle que FastAPI, sans recopier une cle en clair dans ce script.
# Priorite : -ApiKey, variable d'environnement, fichier .env.
if ([string]::IsNullOrWhiteSpace($ApiKey)) {
    $ApiKey = $env:RADIOAI_API_KEY
}
if ([string]::IsNullOrWhiteSpace($ApiKey)) {
    $envFile = Join-Path $PSScriptRoot '.env'
    if (Test-Path -LiteralPath $envFile) {
        $line = Get-Content -LiteralPath $envFile | Where-Object { $_ -match '^\s*RADIOAI_API_KEY\s*=' } | Select-Object -First 1
        if ($line) { $ApiKey = ($line -split '=', 2)[1].Trim() }
    }
}
if ([string]::IsNullOrWhiteSpace($ApiKey)) {
    throw 'RADIOAI_API_KEY not found: set it in .env, as an environment variable, or pass -ApiKey.'
}

# Recherche d'abord le chemin precise. Si l'extension de la premiere image
# differe (.jpg/.jpeg/.png), retrouve automatiquement le vrai fichier.
$imagePath = if ([IO.Path]::IsPathRooted($Image)) { $Image } else { Join-Path $PSScriptRoot $Image }
if (-not (Test-Path -LiteralPath $imagePath -PathType Leaf)) {
    $defaultImage = 'ImageTest\demo_01_val022_opacity.png'
    if ($Image -eq $defaultImage) {
        $imageFolder = Join-Path $PSScriptRoot 'ImageTest'
        $candidate = Get-ChildItem -LiteralPath $imageFolder -File -ErrorAction SilentlyContinue |
            Where-Object { $_.BaseName -eq 'demo_01_val022_opacity' -and $_.Extension -in '.png', '.jpg', '.jpeg' } |
            Sort-Object Name |
            Select-Object -First 1
        if ($null -ne $candidate) { $imagePath = $candidate.FullName }
    }
}
if (-not (Test-Path -LiteralPath $imagePath -PathType Leaf)) {
    throw "Image introuvable : $imagePath`nCopiez demo_01_val022_opacity.png dans ImageTest ou utilisez -Image avec un autre chemin."
}
$imagePath = (Resolve-Path -LiteralPath $imagePath).Path
if (-not (Get-Command curl.exe -ErrorAction SilentlyContinue)) {
    throw 'curl.exe est introuvable. Il est normalement inclus avec Windows 10/11.'
}

Write-Host ''
Write-Host '=======================================================' -ForegroundColor DarkCyan
Write-Host ' RADIOAI - TEST COMPLET CNN + RAG + WRITER + VERIFIER' -ForegroundColor Cyan
Write-Host '=======================================================' -ForegroundColor DarkCyan
Write-Host "Image selectionnee : $imagePath" -ForegroundColor White
Write-Host ''

Write-Host '[1/3] Verification de FastAPI /health ...' -ForegroundColor Cyan
try {
    $health = Invoke-RestMethod -Uri 'http://localhost:8000/health' -Headers @{'X-RadioAI-Key'=$ApiKey} -TimeoutSec 120
} catch {
    throw "FastAPI indisponible ou cle invalide. Garder 01_INSTALLER_ET_LANCER.ps1 ouvert. Detail : $_"
}
if ($health.status -ne 'ready') {
    throw "FastAPI n'est pas pret (status=$($health.status)). Verifier GROQ_API_KEY dans le terminal de lancement."
}
Write-Host '  FastAPI ready ; Groq configure.' -ForegroundColor Green

Write-Host '[2/3] Envoi de la vraie image au webhook n8n ...' -ForegroundColor Cyan
$out = Join-Path $PSScriptRoot 'resultat_demo.json'
if (Test-Path -LiteralPath $out) { Remove-Item -LiteralPath $out -Force }

# Les 4 noeuds n8n restent impliques : webhook -> /prepare -> /agents -> reponse.
& curl.exe --silent --show-error --fail-with-body --max-time 240 `
    -X POST 'http://localhost:5678/webhook/radioai-v7' `
    -F "file=@$imagePath" --output $out
if ($LASTEXITCODE -ne 0) {
    if (Test-Path -LiteralPath $out) {
        Write-Host 'Reponse recue en cas d erreur :' -ForegroundColor Yellow
        Get-Content -LiteralPath $out -Raw -Encoding UTF8 | Write-Host
    }
    throw 'Echec du webhook n8n. Verifier que radioai-v7 est publie et consulter n8n > Executions.'
}
if (-not (Test-Path -LiteralPath $out -PathType Leaf) -or (Get-Item $out).Length -eq 0) {
    throw 'Le workflow n8n ne renvoie aucun rapport.'
}
try {
    $result = Get-Content -LiteralPath $out -Raw -Encoding UTF8 | ConvertFrom-Json
} catch {
    throw "Reponse non JSON. Fichier : $out. Detail : $_"
}

Write-Host '[3/3] Verification du rapport genere ...' -ForegroundColor Cyan
foreach ($section in @('vision', 'rag', 'agents', 'report')) {
    if ($null -eq $result.PSObject.Properties[$section] -or $null -eq $result.$section) {
        throw "Section obligatoire manquante : $section. Reponse conservee dans $out"
    }
}

$agentStatus = [string]$result.agents.status
$reportStatus = [string]$result.report.status
$route = [string]$result.vision.route
$nRefs = @($result.rag.references | Where-Object { $null -ne $_ }).Count
$nQuestions = @($result.report.documentary_questions | Where-Object { $null -ne $_ }).Count
$traceVerifier = @($result.agents.trace | Where-Object { $_.stage -eq 'VERIFIER' })

if ($agentStatus -ne 'APPROVED' -or $reportStatus -ne 'APPROVED_RESEARCH_ONLY') {
    throw "Execution non approuvee : agents=$agentStatus ; report=$reportStatus. Ce peut etre un SAFE_FALLBACK. JSON : $out"
}
if ($traceVerifier.Count -eq 0) {
    throw "Le JSON a ete genere, mais aucun passage par VERIFIER n'est confirme. JSON : $out"
}

# Les extraits historiques sont des observations concernant d'autres patients.
foreach ($question in @($result.report.documentary_questions)) {
    if ($null -eq $question) { continue }
    if ($question.evidence_status -ne 'HISTORICAL_ONLY' -or $question.applies_to_current_patient -ne $false) {
        throw "Une question documentaire n'a pas la provenance HISTORICAL_ONLY attendue. JSON : $out"
    }
}

Write-Host ''
Write-Host '--- CNN : scores calibres (pas des probabilites de diagnostic) ---' -ForegroundColor White
foreach ($name in @('anormal', 'opacity', 'cardiomegaly', 'atelectasis')) {
    $probProperty = $result.vision.probabilities.PSObject.Properties[$name]
    $zoneProperty = $result.vision.zones.PSObject.Properties[$name]
    if ($null -ne $probProperty -and $null -ne $zoneProperty) {
        $pct = [math]::Round([double]$probProperty.Value * 100, 1)
        Write-Host ('  {0,-16} {1,5}%  [{2}]' -f $name, $pct, $zoneProperty.Value)
    }
}
Write-Host "Route RAG          : $route"
Write-Host "References RAG     : $nRefs"
Write-Host "Questions retenues : $nQuestions"
Write-Host "Agents             : $agentStatus"
Write-Host "Rapport            : $reportStatus"
Write-Host "Revisions          : $($result.agents.revisions)"
Write-Host "Temps agents       : $($result.agents.elapsed_s) s"
Write-Host "Passage VERIFIER   : OUI"

if ($nQuestions -gt 0) {
    Write-Host ''
    Write-Host '--- Questions documentaires du vrai rapport ---' -ForegroundColor White
    $i = 1
    foreach ($question in @($result.report.documentary_questions)) {
        Write-Host "  $i. Terme : $($question.historical_term)"
        Write-Host "     Reference : $($question.source_uid)"
        $i++
    }
}

if ($route -ne 'FINDING_SPECIFIC' -or $nRefs -eq 0 -or $nQuestions -eq 0) {
    Write-Host ''
    Write-Host 'ATTENTION : pipeline valide, mais cette execution ne produit pas une demo RAG complete.' -ForegroundColor Yellow
    Write-Host 'Cela peut arriver si le CNN est incertain ou si Writer choisit de s abstenir.' -ForegroundColor Yellow
    if ($RequireRichDemo) {
        throw "Le mode -RequireRichDemo exige FINDING_SPECIFIC, au moins une reference et une question. JSON : $out"
    }
} else {
    Write-Host ''
    Write-Host 'DEMO COMPLETE : CNN + RAG + question Writer + verification approuvee.' -ForegroundColor Green
}

Write-Host ''
Write-Host "SUCCES : JSON integral sauvegarde dans : $out" -ForegroundColor Green
Write-Host 'Pour consulter le detail : notepad.exe .\resultat_demo.json' -ForegroundColor Gray
Write-Host 'Important : resultat experimental ; aucune validation clinique.' -ForegroundColor Gray
