param(
    [Parameter(Mandatory = $true)]
    [string]$UserName,

    [string]$RemoteHost = "grace.hprc.tamu.edu",
    [string]$RemoteDir = "", # Unified directory for everything
    [switch]$IncludeData,
    [switch]$RunSetup,
    [switch]$PrefetchModels,
    [switch]$PrefetchEvalData
)

$ErrorActionPreference = "Stop"

# Everything now routes to the scratch directory to avoid home quotas
if (-not $RemoteDir) {
    $RemoteDir = "/scratch/user/$UserName/Semantic_ID_Recommender"
}

$RepoRoot = Split-Path -Parent $PSScriptRoot
$Remote = "$UserName@$RemoteHost"
$TempDir = Join-Path $RepoRoot ".codex_tmp"
$StagingRoot = Join-Path $TempDir "sid_repo_upload"
$ArchivePath = Join-Path $TempDir "sid_repo_upload.tar.gz"

Write-Host "Creating remote directory on $Remote at $RemoteDir..."
ssh $Remote "mkdir -p $RemoteDir"

# Note: Adjusted extensions based on your previous screenshot (e.g., GRACE_QUICKSTART vs GRACE_QUICKSTART.md)
$codeItems = @(
    "configs",
    "GRACE_QUICKSTART.md",
    "jobs",
    "scripts",
    "src",
    "PLAN.md",
    "Makefile",
    "requirements.txt"
)

if (-not (Test-Path $TempDir)) {
    New-Item -ItemType Directory -Path $TempDir | Out-Null
}
if (Test-Path $StagingRoot) {
    Remove-Item $StagingRoot -Recurse -Force
}
if (Test-Path $ArchivePath) {
    Remove-Item $ArchivePath -Force
}
New-Item -ItemType Directory -Path $StagingRoot | Out-Null

$existingItems = @()
foreach ($item in $codeItems) {
    $localPath = Join-Path $RepoRoot $item
    if (Test-Path $localPath) {
        $existingItems += $item
        Copy-Item -Path $localPath -Destination (Join-Path $StagingRoot $item) -Recurse -Force
    }
}

# Clean up pycache before archiving
Get-ChildItem -Path $StagingRoot -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
Get-ChildItem -Path $StagingRoot -Recurse -Include *.pyc,*.pyo | Remove-Item -Force -ErrorAction SilentlyContinue

Write-Host "Creating upload archive ..."
tar -czf $ArchivePath -C $StagingRoot .

Write-Host "Uploading repo archive to /tmp on Grace ..."
scp $ArchivePath "${Remote}:/tmp/sid_repo_upload.tar.gz"

Write-Host "Extracting repo archive on Grace into Scratch ..."
# Overwrites existing code files but leaves persistent folders (like data/ or checkpoints/) untouched
ssh $Remote "tar -xzf /tmp/sid_repo_upload.tar.gz -C $RemoteDir && rm -f /tmp/sid_repo_upload.tar.gz"

if ($IncludeData) {
    $dataPath = Join-Path $RepoRoot "data"
    if (Test-Path $dataPath) {
        Write-Host "Uploading local data/ to Scratch ($RemoteDir) ..."
        scp -r $dataPath "${Remote}:$RemoteDir/"
    }
}

if ($RunSetup) {
    $prefetchFlag = if ($PrefetchModels) { "SID_PREFETCH_MODELS=1 " } else { "" }
    $prefetchEvalFlag = if ($PrefetchEvalData) { "SID_PREFETCH_EVAL_DATA=1 " } else { "" }
    Write-Host "Running remote Grace setup from Scratch ..."
    # Navigate to the scratch dir before running the setup script
    ssh $Remote "cd $RemoteDir && ${prefetchFlag}${prefetchEvalFlag}bash jobs/setup_env.sh"
}

# Local Cleanup
if (Test-Path $ArchivePath) {
    Remove-Item $ArchivePath -Force
}
if (Test-Path $StagingRoot) {
    Remove-Item $StagingRoot -Recurse -Force
}

Write-Host ""
Write-Host "Sync complete. All items routed away from Home directory." -ForegroundColor Green
Write-Host "Remote Project Base: $RemoteDir" -ForegroundColor Cyan
