<#
.SYNOPSIS
    Cleanly stops the TNver5 Cloud Server and all 3 Edge Client processes (and their spawned windows).
    Pass -StopPostgres to also stop the Docker PostgreSQL 16 container.
#>
param(
    [switch]$StopPostgres
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

$pyProcs = @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
    $_.Name -match '^pythonw?(\.exe)?$' -and $_.CommandLine -match '-m\s+(server\.app|edge_client\.main)\b'
})

$shellProcs = @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
    $_.ProcessId -ne $PID -and
    $_.Name -match '^(pwsh|powershell)(\.exe)?$' -and
    $_.CommandLine -match 'python\s+-m\s+(server\.app|edge_client\.main)\b'
})

if ($pyProcs.Count -eq 0 -and $shellProcs.Count -eq 0) {
    Write-Host "[TNver5] No running Cloud Server or Edge Client processes found." -ForegroundColor Yellow
} else {
    foreach ($p in $pyProcs) {
        try {
            Stop-Process -Id $p.ProcessId -Force -ErrorAction Stop
            Write-Host "[TNver5] Stopped Python PID $($p.ProcessId)" -ForegroundColor Cyan
        } catch {
            # Already exited
        }
    }
    Start-Sleep -Milliseconds 300
    foreach ($s in $shellProcs) {
        try {
            Stop-Process -Id $s.ProcessId -Force -ErrorAction Stop
        } catch {
            # Already closed
        }
    }
    Write-Host "[TNver5] Stopped $($pyProcs.Count) Python service(s) and closed $($shellProcs.Count) terminal window(s)." -ForegroundColor Green
}

if ($StopPostgres) {
    if (Get-Command docker -ErrorAction SilentlyContinue) {
        Write-Host "[TNver5] Stopping PostgreSQL 16 container (tnver5_postgres)..." -ForegroundColor Cyan
        docker compose stop
        Write-Host "[TNver5] PostgreSQL container stopped." -ForegroundColor Green
    } else {
        Write-Warning "Docker CLI not found; skipping PostgreSQL stop."
    }
}
