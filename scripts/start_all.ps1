<#
.SYNOPSIS
    Starts the TNver5 Cloud Monitoring Server (:8000 / Flower gRPC :8080) and all 3 Edge Clients
    (client1 :8001/:9001, client2 :8002/:9002, client3 :8003/:9003).
    Automatically ensures Windows Firewall allows inbound TCP/UDP 9001-9003 and enables Scapy L3/L4 sniffer.
#>
param(
    [string]$ServerHost = "127.0.0.1",
    [ValidateSet("surgical", "strict_ip_drop")]
    [string]$MitigationMode = "surgical",
    [switch]$StartPostgres,
    [switch]$EnableScapy,
    [switch]$DisableScapy,
    [string]$ScapyIface = "",
    [switch]$SkipFirewall
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

# 0. Ensure Windows Firewall inbound rules exist for IoT Gateways (TCP/UDP 9001-9003)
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
                Start-Process pwsh -Verb RunAs -Wait -ArgumentList @("-NoProfile", "-Command", $fwCmd)
                Write-Host "[TNver5] Firewall rules ready." -ForegroundColor Green
            } catch {
                Write-Warning "Could not add Windows Firewall rules automatically (UAC cancelled). Run as Administrator or open TCP/UDP 9001-9003 manually so Kali traffic can reach the Gateways."
            }
        }
    }
}

if ($StartPostgres) {
    Write-Host "[TNver5] Starting PostgreSQL 16 container via Docker Compose..." -ForegroundColor Cyan
    docker compose up -d
    Start-Sleep -Seconds 3
}

Write-Host "[TNver5] Launching Cloud Monitoring & Retraining Server (:8000 | Flower gRPC :8080)..." -ForegroundColor Green
Start-Process pwsh -ArgumentList @(
    "-NoExit", "-Command",
    "Set-Location '$ProjectRoot'; python -m server.app"
) -WindowStyle Normal

Start-Sleep -Seconds 3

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
    Start-Process pwsh -ArgumentList @(
        "-NoExit", "-Command",
        "Set-Location '$ProjectRoot'; python -m edge_client.main --client-id $($c.Id) --server-host $ServerHost --mitigation-mode $MitigationMode$ScapyFlag"
    ) -WindowStyle Normal
    Start-Sleep -Seconds 1
}

Write-Host ""
Write-Host "========================================================================" -ForegroundColor Cyan
Write-Host " TNver5 Cloud & 3 Edge Clients launched!" -ForegroundColor Green
Write-Host "  Cloud Console (7 pages): http://localhost:8000/fleet" -ForegroundColor White
Write-Host "  Model Retraining Studio: http://localhost:8000/retrain" -ForegroundColor Magenta
Write-Host "  M10 XAI Benchmark Lab:   http://localhost:8000/benchmark" -ForegroundColor White
Write-Host "  Edge Read-Only UIs:      :8001 (smart_home), :8002 (smart_factory), :8003 (smart_hospital)" -ForegroundColor White
Write-Host "  IoT Gateways (TCP+UDP):  :9001, :9002, :9003" -ForegroundColor White
Write-Host "  SOC CLI quick wrapper:   .\scripts\socctl.ps1 --help" -ForegroundColor Yellow
Write-Host "========================================================================" -ForegroundColor Cyan
