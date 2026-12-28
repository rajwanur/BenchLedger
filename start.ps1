# Launch BenchLedger Local Web Dashboard on Windows (PowerShell)
param(
    [string]$HostAddr = "127.0.0.1",
    [int]$Port = 8000,
    [switch]$Reload,
    [switch]$Debug
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$CliExe = Join-Path $RepoRoot ".venv\Scripts\benchledger.exe"
if (-not (Test-Path $CliExe)) {
    $CliExe = Join-Path $RepoRoot ".venv\Scripts\modelinfo.exe"
}

if (-not (Test-Path $CliExe)) {
    Write-Error "Virtual environment not found. Run: uv venv .venv && uv pip install --python .venv\Scripts\python.exe -e 'backend[dev,collectors,web,llm]'"
}

$ServeArgs = @("serve", "--host", $HostAddr, "--port", "$Port")
if ($Reload) {
    $ServeArgs += "--reload"
}
if ($Debug) {
    $ServeArgs += "--debug"
}

& $CliExe @ServeArgs
