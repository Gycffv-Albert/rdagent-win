param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$RemainingArgs
)

$ErrorActionPreference = "Stop"
$projectRoot = $PSScriptRoot
$candidatePython = Join-Path (Split-Path $projectRoot -Parent) ".venv-qmt\Scripts\python.exe"

if (Test-Path -LiteralPath $candidatePython) {
    $python = $candidatePython
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    $python = (Get-Command python).Source
} else {
    throw "Python was not found. Install Python 3.10+ or create a virtual environment. "
}

$env:PYTHONPATH = Join-Path $projectRoot "src"
& $python -m rdagent_win @RemainingArgs
exit $LASTEXITCODE
