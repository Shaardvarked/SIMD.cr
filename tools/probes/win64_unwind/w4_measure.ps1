# Use only for the native measurement command. Treat 3 as a hold only when
# the completed listing contains a matching, explicitly unqualified summary.
param(
    [Parameter(Mandatory)][ValidateSet('baseline','h0-p','p-g')][string]$Experiment,
    [Parameter(Mandatory)][string]$Destination,
    [Parameter(Mandatory)][string[]]$Arguments
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
if (Test-Path -LiteralPath $Destination) { throw 'Refusing an existing measurement directory' }
$mode = if ($Experiment -eq 'baseline') { 'baseline' } else { 'pair' }
python -I -B "$PSScriptRoot/w4_pair.py" $mode $Destination @Arguments
$status = $LASTEXITCODE
if ($status -notin @(0, 3)) { exit $status }
$summaryPath = Join-Path $Destination 'results.json'
$listing = Get-Content -Raw -LiteralPath (Join-Path $Destination 'files.json') | ConvertFrom-Json -AsHashtable
$summary = Get-Content -Raw -LiteralPath $summaryPath | ConvertFrom-Json -AsHashtable
$hash = (Get-FileHash -LiteralPath $summaryPath -Algorithm SHA256).Hash.ToLowerInvariant()
$expected = if ($status -eq 3) { 'held' } else { 'measured' }
if (($Experiment -eq 'baseline' -and $status -ne 3) -or
    $listing['results.json'] -cne $hash -or $summary.experiment -cne $Experiment -or
    $summary.job -cne $env:GITHUB_JOB -or $summary.status -cne $expected -or
    $summary.qualification_credit -isnot [bool] -or $summary.qualification_credit -or
    $summary.holds -isnot [array] -or (($summary.holds.Count -gt 0) -ne ($status -eq 3))) {
    throw 'Measurement status disagrees with sealed summary'
}
"w4_status=$expected" >> $env:GITHUB_OUTPUT
exit 0
