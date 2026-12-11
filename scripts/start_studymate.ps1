$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$BackendDir = Join-Path $Root "backend"
$FrontendDir = Join-Path $Root "frontend"
$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"
$AlembicExe = Join-Path $Root ".venv\Scripts\alembic.exe"
$DataDir = Join-Path $Root "data"
$PidFile = Join-Path $DataDir "studymate_pids.json"
$LogDir = "D:\StudyMateCache\logs"

New-Item -ItemType Directory -Force -Path $DataDir | Out-Null
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
New-Item -ItemType Directory -Force -Path "D:\StudyMateCache\temp" | Out-Null

$env:TEMP = "D:\StudyMateCache\temp"
$env:TMP = "D:\StudyMateCache\temp"
$env:HF_HOME = "D:\StudyMateCache\huggingface"
$env:TORCH_HOME = "D:\StudyMateCache\torch"
$env:PIP_CACHE_DIR = "D:\StudyMateCache\pip"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$env:PYTHONPATH = "$Root;$BackendDir"

$ExistingListeners = Get-NetTCPConnection -LocalPort 8000,5173 -State Listen -ErrorAction SilentlyContinue
if ((Test-Path $PidFile) -or $ExistingListeners) {
    Write-Host "Cleaning up existing StudyMate processes or listeners on ports 8000/5173..."
    & (Join-Path $PSScriptRoot "stop_studymate.ps1")
    Start-Sleep -Seconds 1
}

Write-Host "[1/3] Applying SQLite Alembic migrations..."
Push-Location $BackendDir
try {
    & $AlembicExe upgrade head
} finally {
    Pop-Location
}

$BackendOut = Join-Path $LogDir "backend_stdout.log"
$BackendErr = Join-Path $LogDir "backend_stderr.log"
$FrontendOut = Join-Path $LogDir "frontend_stdout.log"
$FrontendErr = Join-Path $LogDir "frontend_stderr.log"

Write-Host "[2/3] Starting FastAPI Backend on http://127.0.0.1:8000 ..."
$BackendProc = Start-Process -FilePath $VenvPython `
    -ArgumentList "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8000" `
    -WorkingDirectory $BackendDir `
    -WindowStyle Hidden `
    -RedirectStandardOutput $BackendOut `
    -RedirectStandardError $BackendErr `
    -PassThru

Write-Host "[3/3] Starting React Vite Frontend on http://127.0.0.1:5173 ..."
$FrontendProc = Start-Process -FilePath "npm.cmd" `
    -ArgumentList "run", "dev", "--", "--host", "127.0.0.1", "--port", "5173" `
    -WorkingDirectory $FrontendDir `
    -WindowStyle Hidden `
    -RedirectStandardOutput $FrontendOut `
    -RedirectStandardError $FrontendErr `
    -PassThru

# Wait up to 120s for backend /health AND frontend HTTP 200 readiness
$MaxWaitSeconds = 120
$BackendReady = $false
$FrontendReady = $false

for ($i = 1; $i -le $MaxWaitSeconds; $i++) {
    if (-not $BackendReady) {
        try {
            $resp = Invoke-WebRequest -Uri "http://127.0.0.1:8000/health" -UseBasicParsing -TimeoutSec 3
            if ($resp.StatusCode -eq 200) {
                $BackendReady = $true
                Write-Host "  Backend /health ready (${i}s)." -ForegroundColor Cyan
            }
        } catch {
            if ($BackendProc.HasExited) {
                $Port8000 = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue
                $ChildProc = Get-CimInstance Win32_Process -Filter "ParentProcessId = $($BackendProc.Id)" -ErrorAction SilentlyContinue
                if (-not $Port8000 -and -not $ChildProc) {
                    Write-Warning "Backend launcher exited early (exit code $($BackendProc.ExitCode)). Check ${BackendErr}:"
                    Get-Content $BackendErr -ErrorAction SilentlyContinue | Select-Object -Last 15
                    break
                }
            }
        }
    }

    if (-not $FrontendReady) {
        try {
            $fresp = Invoke-WebRequest -Uri "http://127.0.0.1:5173/" -UseBasicParsing -TimeoutSec 3
            if ($fresp.StatusCode -eq 200) {
                $FrontendReady = $true
                Write-Host "  Frontend Vite ready (${i}s)." -ForegroundColor Cyan
            }
        } catch {
            # continue waiting
        }
    }

    if ($BackendReady -and $FrontendReady) {
        break
    }

    if (($i % 10) -eq 0) {
        Write-Host "  Still waiting for services... (${i}s/${MaxWaitSeconds}s)"
    }
    Start-Sleep -Seconds 1
}

$BackendListenPid = (Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1).OwningProcess
$FrontendListenPid = (Get-NetTCPConnection -LocalPort 5173 -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1).OwningProcess

@{
    backend_pid         = $BackendProc.Id
    backend_listen_pid  = $BackendListenPid
    frontend_pid        = $FrontendProc.Id
    frontend_listen_pid = $FrontendListenPid
    started_at          = (Get-Date).ToString("o")
} | ConvertTo-Json | Set-Content -Path $PidFile -Encoding UTF8

if ($BackendReady -and $FrontendReady) {
    Write-Host ""
    Write-Host "StudyMate is running!" -ForegroundColor Green
    Write-Host "  Frontend UI : http://127.0.0.1:5173"
    Write-Host "  Swagger Docs: http://127.0.0.1:8000/docs"
    Write-Host "  Health Check: http://127.0.0.1:8000/health"
    Write-Host "  Logs Dir    : $LogDir"
    Write-Host "  Stop Command: .\scripts\stop_studymate.ps1"
} else {
    if (-not $BackendReady) {
        Write-Warning "Backend did not respond within ${MaxWaitSeconds}s. Last lines of ${BackendErr}:"
        Get-Content $BackendErr -ErrorAction SilentlyContinue | Select-Object -Last 15
    }
    if (-not $FrontendReady) {
        Write-Warning "Frontend did not respond within ${MaxWaitSeconds}s. Last lines of ${FrontendErr}:"
        Get-Content $FrontendErr -ErrorAction SilentlyContinue | Select-Object -Last 15
    }
    exit 1
}
