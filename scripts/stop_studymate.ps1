$ErrorActionPreference = "SilentlyContinue"

$Root = Split-Path -Parent $PSScriptRoot
$PidFile = Join-Path $Root "data\studymate_pids.json"

if (Test-Path $PidFile) {
    $info = Get-Content $PidFile -Raw | ConvertFrom-Json
    foreach ($p in @($info.frontend_listen_pid, $info.frontend_pid, $info.backend_listen_pid, $info.backend_pid)) {
        if ($p) {
            cmd /c "taskkill /PID $p /T /F >nul 2>&1"
        }
    }
    Remove-Item $PidFile -Force
}

# Always sweep ports 8000 & 5173 so child/orphan processes spawned by venv or npm wrappers are cleaned up
foreach ($port in @(8000, 5173)) {
    $conns = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
    foreach ($c in $conns) {
        if ($c.OwningProcess -and $c.OwningProcess -gt 0) {
            cmd /c "taskkill /PID $($c.OwningProcess) /T /F >nul 2>&1"
        }
    }
}

Write-Host "Stopped StudyMate processes cleanly." -ForegroundColor Yellow
