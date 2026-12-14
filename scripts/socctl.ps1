<#
.SYNOPSIS
    SOC Terminal CLI wrapper for TNver5 (`.\scripts\socctl.ps1 <command> ...`).
#>
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Push-Location $ProjectRoot
try {
    python -m server.cli @args
}
finally {
    Pop-Location
}
