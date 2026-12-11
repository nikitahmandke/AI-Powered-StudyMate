# Reproducible Windows setup helper for StudyMate (keeps caches off C:\)
$ErrorActionPreference = "Stop"

$env:TEMP = "D:\StudyMateCache\temp"
$env:TMP = "D:\StudyMateCache\temp"
$env:UV_CACHE_DIR = "D:\StudyMateCache\uv"
$env:UV_PYTHON_INSTALL_DIR = "D:\Tools\Python"
$env:PIP_CACHE_DIR = "D:\StudyMateCache\pip"
$env:HF_HOME = "D:\StudyMateCache\huggingface"
$env:TORCH_HOME = "D:\StudyMateCache\torch"
$env:npm_config_cache = "D:\StudyMateCache\npm"

$env:UV_LINK_MODE = "copy"

$uvExe = "D:\Tools\uv\uv.exe"
if (-not (Test-Path $uvExe)) {
    Write-Error "uv.exe not found at $uvExe. Install uv to D:\Tools\uv first."
}

$venvPython = "E:\edi studymate\.venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    & $uvExe venv "E:\edi studymate\.venv" --python "D:\Tools\Python\cpython-3.11.18\python\python.exe" --seed
}

& $uvExe pip install --python $venvPython --extra-index-url "https://download.pytorch.org/whl/cpu" --index-strategy unsafe-best-match "torch>=2.4.0,<2.7.0" -r "E:\edi studymate\backend\requirements.txt"
Write-Output "StudyMate Python 3.11 environment ready at E:\edi studymate\.venv"
