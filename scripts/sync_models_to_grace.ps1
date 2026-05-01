param(
    [Parameter(Mandatory = $true)]
    [string]$UserName,

    [string]$RemoteHost = "grace.hprc.tamu.edu",
    [string]$RemoteDir = "",
    [string[]]$ModelNames = @("flan-t5-xl", "Qwen2.5-7B")
)

$ErrorActionPreference = "Stop"

if (-not $RemoteDir) {
    $RemoteDir = "/scratch/user/$UserName/Semantic_ID_Recommender/models"
}

$RepoRoot = Split-Path -Parent $PSScriptRoot
$LocalModelsRoot = Join-Path $RepoRoot "models"
$Remote = "$UserName@$RemoteHost"

if (-not (Test-Path $LocalModelsRoot)) {
    throw "Local models directory not found: $LocalModelsRoot"
}

Write-Host "Ensuring remote models directory exists at $RemoteDir ..."
ssh $Remote "mkdir -p $RemoteDir"

foreach ($modelName in $ModelNames) {
    $localModelPath = Join-Path $LocalModelsRoot $modelName
    if (-not (Test-Path $localModelPath)) {
        Write-Warning "Skipping missing local model folder: $localModelPath"
        continue
    }

    Write-Host "Uploading $modelName to $Remote:$RemoteDir ..."
    scp -r $localModelPath "${Remote}:$RemoteDir/"
}

Write-Host ""
Write-Host "Model sync complete." -ForegroundColor Green
Write-Host "Remote models path: $RemoteDir" -ForegroundColor Cyan
