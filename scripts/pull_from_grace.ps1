param(
    [Parameter(Mandatory = $true)]
    [string]$UserName,

    [string]$RemoteHost = "grace.hprc.tamu.edu",
    [string]$RemoteScratchRoot = "",
    [string]$LocalResultsDir = "results"
)

$ErrorActionPreference = "Stop"

if (-not $RemoteScratchRoot) {
    $RemoteScratchRoot = "/scratch/user/$UserName/sid-recommender"
}

$RepoRoot = Split-Path -Parent $PSScriptRoot
$LocalTarget = Join-Path $RepoRoot $LocalResultsDir
if (-not (Test-Path $LocalTarget)) {
    New-Item -ItemType Directory -Path $LocalTarget | Out-Null
}

$Remote = "$UserName@$RemoteHost"
Write-Host "Pulling results from $Remote ..."
scp -r "${Remote}:$RemoteScratchRoot/results/*" $LocalTarget

Write-Host "Results copied to $LocalTarget"
