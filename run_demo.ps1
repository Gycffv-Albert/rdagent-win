param(
    [int]$Rounds = 6,
    [int]$BatchSize = 8,
    [string]$Output = ""
)

$projectRoot = $PSScriptRoot
$argsList = @("demo", "--rounds", "$Rounds", "--batch-size", "$BatchSize")
if ($Output) {
    $argsList += @("--output", $Output)
}
& (Join-Path $projectRoot "run.ps1") @argsList
exit $LASTEXITCODE
