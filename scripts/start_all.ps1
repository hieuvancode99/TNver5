<#
.SYNOPSIS
    Unified one-command launcher for TNver5 (used directly or via `socctl up`).
    Steps:
      0. Ensure `.env` exists (copies `.env.example` if missing)
      1. Guard against duplicate running instances (use `-Restart` to restart cleanly)
      2. Ensure Windows Firewall allows inbound TCP/UDP 9001-9003 (unless `-SkipFirewall`)
      3. Start PostgreSQL 16 via Docker Compose & wait until healthy (unless `-SkipPostgres`)
      4. Launch Cloud Server (:8000 / Flower gRPC :8080) & wait until ready
      5. Launch 3 Edge Clients (client1 :8001/:9001, client2 :8002/:9002, client3 :8003/:9003)
      6. Wait until all 3 Edge Clients connect, auto-run `prepare-data` (first run only),
         then run `distribute-data` & `clients` (unless `-SkipSync`)
#>
param(
    [string]$ServerHost = "127.0.0.1",
    [ValidateSet("surgical", "strict_ip_drop")]
    [string]$MitigationMode = "surgical",
    [switch]$DisableScapy,
    [string]$ScapyIface = "",
    [switch]$SkipPostgres,
    [switch]$SkipFirewall,
    [switch]$SkipSync,
    [switch]$Restart,
    [int]$WaitTimeoutSec = 60
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

# Detect PowerShell host for spawned service windows (pwsh 7+ preferred, fallback to Windows PowerShell 5.1)
$ShellExe = if (Get-Command pwsh -ErrorAction SilentlyContinue) { "pwsh" } else { "powershell" }

# 0. Ensure .env exists on fresh setups
$envPath = Join-Path $ProjectRoot ".env"
$envExamplePath = Join-Path $ProjectRoot ".env.example"
if (-not (Test-Path $envPath) -and (Test-Path $envExamplePath)) {
    Copy-Item $envExamplePath $envPath
    Write-Host "[TNver5] Created .env from .env.example (edit POSTGRES_PORT / DATABASE_URL if port 5432 is busy)." -ForegroundColor Yellow
}

# 1. Duplicate-instance guard
$existing = @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
    $_.Name -match '^pythonw?(\.exe)?$' -and $_.CommandLine -match '-m\s+(server\.app|edge_client\.main)\b'
})
if ($existing.Count -gt 0) {
    if ($Restart) {
        Write-Host "[TNver5] Restart requested: stopping $($existing.Count) running service(s)..." -ForegroundColor Yellow
        & "$PSScriptRoot\stop_all.ps1"
        Start-Sleep -Seconds 1
    } else {
        Write-Warning "TNver5 already has $($existing.Count) running service process(es) (PIDs: $(($existing.ProcessId) -join ', '))."
        Write-Host "  To restart cleanly: .\scripts\start_all.ps1 -Restart   (or: socctl up --restart)" -ForegroundColor Cyan
        Write-Host "  To stop services:   .\scripts\stop_all.ps1             (or: socctl down)" -ForegroundColor Cyan
        exit 1
    }
}

# 2. Ensure Windows Firewall inbound rules exist for IoT Gateways (TCP/UDP 9001-9003)
if (-not $SkipFirewall) {
    $tcpRuleName = "TNver5 IoT Gateways TCP (9001-9003)"
    $udpRuleName = "TNver5 IoT Gateways UDP (9001-9003)"
    $null = netsh advfirewall firewall show rule name="$tcpRuleName" 2>$null
    $hasTcp = ($LASTEXITCODE -eq 0)
    $null = netsh advfirewall firewall show rule name="$udpRuleName" 2>$null
    $hasUdp = ($LASTEXITCODE -eq 0)

    if (-not ($hasTcp -and $hasUdp)) {
        $isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
            [Security.Principal.WindowsBuiltInRole]::Administrator
        )
        $fwCmd = @(
            "if (-not (Get-NetFirewallRule -DisplayName '$tcpRuleName' -ErrorAction SilentlyContinue)) { New-NetFirewallRule -DisplayName '$tcpRuleName' -Direction Inbound -Protocol TCP -LocalPort 9001-9003 -Action Allow | Out-Null }",
            "if (-not (Get-NetFirewallRule -DisplayName '$udpRuleName' -ErrorAction SilentlyContinue)) { New-NetFirewallRule -DisplayName '$udpRuleName' -Direction Inbound -Protocol UDP -LocalPort 9001-9003 -Action Allow | Out-Null }"
        ) -join "; "

        if ($isAdmin) {
            Write-Host "[TNver5] Adding Windows Firewall allow rules for IoT Gateways (TCP/UDP 9001-9003)..." -ForegroundColor Yellow
            Invoke-Expression $fwCmd
            Write-Host "[TNver5] Firewall rules ready." -ForegroundColor Green
        } else {
            Write-Host "[TNver5] Requesting Administrator permission (UAC) once to open Windows Firewall TCP/UDP 9001-9003..." -ForegroundColor Yellow
            try {
                Start-Process $ShellExe -Verb RunAs -Wait -ArgumentList @("-NoProfile", "-Command", $fwCmd)
                Write-Host "[TNver5] Firewall rules ready." -ForegroundColor Green
            } catch {
                Write-Warning "Could not add Windows Firewall rules automatically (UAC cancelled). Run as Administrator or open TCP/UDP 9001-9003 manually."
            }
        }
    }
}

# 3. Start PostgreSQL 16 via Docker Compose and wait for healthy status
if (-not $SkipPostgres) {
    if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
        Write-Error "Docker CLI not found on PATH. Install/start Docker Desktop, or re-run with -SkipPostgres to use local SQLite fallback."
        exit 1
    }
    Write-Host "[TNver5] Starting PostgreSQL 16 container (tnver5_postgres)..." -ForegroundColor Cyan
    docker compose up -d
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Failed to start PostgreSQL via 'docker compose up -d'. Ensure Docker Desktop is running, or re-run with -SkipPostgres."
        exit 1
    }

    $pgDeadline = (Get-Date).AddSeconds(30)
    $pgReady = $false
    while ((Get-Date) -lt $pgDeadline) {
        $health = (docker inspect --format "{{if .State.Health}}{{.State.Health.Status}}{{else}}{{.State.Status}}{{end}}" tnver5_postgres 2>$null)
        if ($health -eq "healthy") {
            $pgReady = $true
            break
        }
        Start-Sleep -Seconds 1
    }
    if ($pgReady) {
        Write-Host "[TNver5] PostgreSQL 16 is healthy." -ForegroundColor Green
    } else {
        Write-Warning "PostgreSQL container did not report 'healthy' within 30s; continuing startup (check 'docker ps')."
    }
}

# 4. Launch Cloud Monitoring Server and wait until HTTP :8000 is listening
Write-Host "[TNver5] Launching Cloud Monitoring Server (:8000 | Flower gRPC :8080)..." -ForegroundColor Green
Start-Process $ShellExe -ArgumentList @(
    "-NoExit", "-Command",
    "`$Host.UI.RawUI.WindowTitle = 'TNver5 Cloud Server (:8000)'; Set-Location '$ProjectRoot'; python -m server.app"
) -WindowStyle Normal

$serverReadyUrl = "http://$($ServerHost):8000/api/dashboard/state"
$srvDeadline = (Get-Date).AddSeconds(25)
$srvReady = $false
while ((Get-Date) -lt $srvDeadline) {
    try {
        $null = Invoke-RestMethod -Uri $serverReadyUrl -Method Get -TimeoutSec 2
        $srvReady = $true
        break
    } catch {
        Start-Sleep -Seconds 1
    }
}
if (-not $srvReady) {
    Write-Warning "Cloud Server did not respond on $serverReadyUrl within 25s. Edge Clients will still launch and retry."
}

# 5. Launch 3 Edge Clients
$Clients = @(
    @{ Id = "client1"; Domain = "smart_home";     Ui = 8001; Gw = 9001 },
    @{ Id = "client2"; Domain = "smart_factory";  Ui = 8002; Gw = 9002 },
    @{ Id = "client3"; Domain = "smart_hospital"; Ui = 8003; Gw = 9003 }
)

$UseScapy = -not $DisableScapy
$ScapyFlag = if ($UseScapy) { " --enable-scapy" } else { "" }
if ($UseScapy -and $ScapyIface) {
    $ScapyFlag += " --scapy-iface `"$ScapyIface`""
}

foreach ($c in $Clients) {
    Write-Host "[TNver5] Launching $($c.Id) ($($c.Domain)) | UI :$($c.Ui) | Gateway :$($c.Gw)$ScapyFlag..." -ForegroundColor Cyan
    $title = "TNver5 $($c.Id) - $($c.Domain) (:$($c.Ui)/:$($c.Gw))"
    Start-Process $ShellExe -ArgumentList @(
        "-NoExit", "-Command",
        "`$Host.UI.RawUI.WindowTitle = '$title'; Set-Location '$ProjectRoot'; python -m edge_client.main --client-id $($c.Id) --server-host $ServerHost --mitigation-mode $MitigationMode$ScapyFlag"
    ) -WindowStyle Normal
    Start-Sleep -Milliseconds 700
}

# 6. Wait for all 3 Edge Clients, prepare staged graphs if needed, and distribute data
if (-not $SkipSync) {
    $apiUrl = "http://$($ServerHost):8000/api/cli/clients"
    Write-Host ""
    Write-Host "[TNver5] Waiting for Cloud Server and 3 Edge Clients to connect..." -ForegroundColor Cyan

    $deadline = (Get-Date).AddSeconds($WaitTimeoutSec)
    $ready = $false
    while ((Get-Date) -lt $deadline) {
        try {
            $resp = Invoke-RestMethod -Uri $apiUrl -Method Get -TimeoutSec 3
            $connectedCount = @($resp.overview.connected_ws_clients).Count
            if ($connectedCount -ge 3) {
                $ready = $true
                break
            }
        } catch {
            # Still starting up
        }
        Start-Sleep -Seconds 2
    }

    if (-not $ready) {
        Write-Warning "Timed out after ${WaitTimeoutSec}s waiting for all 3 clients. Check the spawned terminal windows, then run '.\scripts\socctl.ps1 distribute-data' manually."
        exit 1
    }

    Write-Host "[TNver5] Cloud Server + 3 Edge Clients are ONLINE!" -ForegroundColor Green

    $manifestPath = Join-Path $ProjectRoot "data\staged_graphs\dataset_manifest.json"
    $csvPath = Join-Path $ProjectRoot "data\UNSW_2018_IoT_Botnet_Final_10_Best.csv"
    if (-not (Test-Path $manifestPath)) {
        if (Test-Path $csvPath) {
            Write-Host "[TNver5] First-time setup: running prepare-data..." -ForegroundColor Yellow
            & "$PSScriptRoot\socctl.ps1" prepare-data --csv data/UNSW_2018_IoT_Botnet_Final_10_Best.csv --clients 3
        } else {
            Write-Warning "Staged graphs not found and CSV missing at '$csvPath'. Place the dataset CSV there and run 'socctl prepare-data' then 'socctl distribute-data'."
        }
    }

    if (Test-Path $manifestPath) {
        Write-Host "[TNver5] Syncing data bundles & Base Prototypes to 3 Clients..." -ForegroundColor Cyan
        & "$PSScriptRoot\socctl.ps1" distribute-data
    }
    & "$PSScriptRoot\socctl.ps1" clients
}

Write-Host ""
Write-Host "========================================================================" -ForegroundColor Cyan
Write-Host " TNver5 System Ready!" -ForegroundColor Green
Write-Host "  Cloud Console (7 pages): http://localhost:8000/fleet" -ForegroundColor White
Write-Host "  Incident & Labeling UI:  http://localhost:8000/retrain" -ForegroundColor Magenta
Write-Host "  M10 XAI Benchmark Lab:   http://localhost:8000/benchmark" -ForegroundColor White
Write-Host "  Edge Read-Only UIs:      :8001 (smart_home), :8002 (smart_factory), :8003 (smart_hospital)" -ForegroundColor White
Write-Host "  IoT Gateways (TCP+UDP):  :9001, :9002, :9003" -ForegroundColor White
Write-Host "  SOC CLI:                 socctl --help  (or .\scripts\socctl.ps1 --help)" -ForegroundColor Yellow
Write-Host "  Stop all services:       socctl down    (or .\scripts\stop_all.ps1)" -ForegroundColor Yellow
Write-Host "========================================================================" -ForegroundColor Cyan
