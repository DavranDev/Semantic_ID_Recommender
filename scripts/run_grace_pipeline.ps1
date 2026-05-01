param(
    [Parameter(Mandatory = $true)]
    [string]$UserName,

    [string]$RemoteHost = "grace.hprc.tamu.edu",
    [ValidateSet("full", "status", "resume", "eval-only")]
    [string]$Mode = "full",
    [string]$RemoteDir = "",
    [string]$ExtraArgs = ""
)

$ErrorActionPreference = "Stop"

# Default to the Scratch directory where the project now lives
if (-not $RemoteDir) {
    $RemoteDir = "/scratch/user/$UserName/Semantic_ID_Recommender"
}

$Remote = "$UserName@$RemoteHost"
$command = "cd $RemoteDir && source jobs/grace_env.sh && python scripts/orchestrate.py --mode $Mode"

if ($ExtraArgs) {
    $command = "$command $ExtraArgs"
}

Write-Host "Running remote pipeline command on $Remote ..." -ForegroundColor Cyan
Write-Host "Target Directory: $RemoteDir" -ForegroundColor DarkGray
ssh $Remote $command