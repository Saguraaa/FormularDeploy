[CmdletBinding()]
param(
    [ValidateRange(1, 65535)]
    [int]$Port = 8501
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw 'Cannot find .venv\Scripts\python.exe. Set up the project environment first.'
}

Push-Location -LiteralPath $ProjectRoot
try {
    & $Python -m streamlit run app.py --server.address 127.0.0.1 --server.port $Port
    $StreamlitExitCode = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $StreamlitExitCode
