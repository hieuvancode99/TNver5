<#
.SYNOPSIS
    One-command launcher for TNver5:
    1. Starts PostgreSQL 16 via Docker Compose (if not skipped)
    2. Starts Cloud Server (:8000 / :8080) & 3 Edge Clients (:8001-:8003 / :9001-:9003)
    3. Waits until Server + all 3 Edge Clients are connected
    4. Runs `prepare-data` automatically ONLY if `data/staged_graphs/dataset_manifest.json` does not exist
    5. Runs `distribute-data` and prints `clients` status
#>
param(
    [string]$ServerHost = "127.0.0.1",
    [ValidateSet("surgical", "strict_ip_drop")]
    [string]$MitigationMode = "surgical",
    [switch]$EnableScapy,
    [switch]$DisableScapy,
    [string]$ScapyIface = "",
    [switch]$SkipFirewall,
    [switch]$SkipPostgres,
    [int]$WaitTimeoutSec = 60
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

# 1 & 2. Start PostgreSQL + Cloud Server + 3 Edge Clients
$startArgs = @{
    ServerHost     = $ServerHost
    MitigationMode = $MitigationMode
}
if (-not $SkipPostgres) { $startArgs["StartPostgres"] = $true }
if ($DisableScapy)      { $startArgs["DisableScapy"]  = $true }
if ($ScapyIface)        { $startArgs["ScapyIface"]    = $ScapyIface }
if ($SkipFirewall)      { $startArgs["SkipFirewall"]  = $true }

& "$PSScriptRoot\start_all.ps1" @startArgs

# 3. Wait for Cloud Server & 3 Edge Clients to come online
$apiUrl = "http://$($ServerHost):8000/api/cli/clients"
Write-Host ""
Write-Host "[TNver5] Waiting for Cloud Server and 3 Edge Clients to connect..." -ForegroundColor Cyan

$deadline = (Get-Date).AddSeconds($WaitTimeoutSec)
$ready = $false
while ((Get-Date) -lt $deadline) {
    try {
        $resp = Invoke-RestMethod -Uri $apiUrl -Method Get -TimeoutSec 3
        # Edge clients count as online once their management WebSocket is up
        # (the same check distribute-data / reset use server-side).
        $connectedCount = @($resp.overview.connected_ws_clients).Count
        if ($connectedCount -ge 3) {
            $ready = $true
            break
        }
    } catch {
        # Server still starting up
    }
    Start-Sleep -Seconds 2
}

if (-not $ready) {
    Write-Warning "Timed out after ${WaitTimeoutSec}s waiting for all 3 clients. Check the spawned terminal windows, then run .\scripts\socctl.ps1 distribute-data manually."
    exit 1
}

Write-Host "[TNver5] Cloud Server + 3 Edge Clients are ONLINE!" -ForegroundColor Green

# 4. Prepare data only if staged graphs do not exist yet
$manifestPath = Join-Path $ProjectRoot "data\staged_graphs\dataset_manifest.json"
if (-not (Test-Path $manifestPath)) {
    Write-Host "[TNver5] First-time setup: running prepare-data..." -ForegroundColor Yellow
    & "$PSScriptRoot\socctl.ps1" prepare-data --csv data/UNSW_2018_IoT_Botnet_Final_10_Best.csv --clients 3
}

# 5. Distribute data & sync prototypes, then display status
Write-Host "[TNver5] Syncing data bundles & Base Prototypes to 3 Clients..." -ForegroundColor Cyan
& "$PSScriptRoot\socctl.ps1" distribute-data
& "$PSScriptRoot\socctl.ps1" clients
