# Launch Modelinfo Local Web Dashboard on Windows (PowerShell)
param(
    [string]$HostAddr = "127.0.0.1",
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$ModelinfoExe = Join-Path $RepoRoot ".venv\Scripts\modelinfo.exe"

if (-not (Test-Path $ModelinfoExe)) {
    Write-Error "Virtual environment not found. Run: uv venv .venv && uv pip install --python .venv\Scripts\python.exe -e 'backend[dev,collectors,web,llm]'"
}

& $ModelinfoExe serve --host $HostAddr --port $Port
