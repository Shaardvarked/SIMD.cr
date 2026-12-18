# Without a stage this collects standalone controls. Paired jobs require a policy and roster.
param(
    [ValidateSet('controls', 'build', 'stage', 'baseline', 'h0-p', 'p-g',
        'entry-prepare', 'entry-seal', 'entry-observe',
        'diagnostic-prepare', 'diagnostic-seal', 'diagnostic-observe')][string]$Stage = 'controls',
    [string]$Inventory, [string]$Policy, [string]$Roster, [string]$GateB, [string]$GateA, [string]$H1
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
if (!$IsWindows -or $env:RUNNER_ARCH -ne 'X64') { throw 'Windows x64 required' }
if (($env:W4_EXPERIMENT -eq 'entry') -ne $Stage.StartsWith('entry-')) {
    throw 'Entry experiment and stage must match'
}
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$installations = & $vswhere -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -format json |
    ConvertFrom-Json
$vs = $installations | Where-Object { $_.isComplete -and $_.isLaunchable } |
    Sort-Object { [version]$_.installationVersion } -Descending | Select-Object -First 1
if (!$vs) { throw 'Missing x64 MSVC' }
& (Join-Path $vs.installationPath 'Common7\Tools\Launch-VsDevShell.ps1') -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
$env:PATH = "$env:ProgramFiles\LLVM\bin;$env:PATH"
foreach ($key in @('CL', '_CL_', 'LINK', '_LINK_', 'CC', 'CFLAGS', 'LDFLAGS',
        'CRYSTAL_OPTS', 'CRYSTAL_EXEC_PATH', 'SIMD_DISABLE_FEATURES',
        'SIMD_TRACE_DISPATCH', 'SIMD_TEST_HIGH_REGISTERS')) {
    if (Test-Path "Env:$key") { Remove-Item -LiteralPath "Env:$key" }
}
Write-Host "Inventory image $env:ImageOS $env:ImageVersion"
if ($Stage.StartsWith('entry-')) {
    python -I -B "$PSScriptRoot/w4c/entry_adapter.py" ($Stage.Substring(6))
    exit $LASTEXITCODE
}
if ($Stage.StartsWith('diagnostic-')) {
    python -I -B "$PSScriptRoot/w4c/diagnostic.py" ($Stage.Substring(11))
    exit $LASTEXITCODE
}
if ($Stage -eq 'build') {
    python -I -B "$PSScriptRoot/w4c/commission.py" build (Join-Path $env:RUNNER_TEMP 'w4-build')
    exit $LASTEXITCODE
}
if ($Stage -ne 'controls') {
    if (!$GateB) { throw 'Missing Gate B' }
    if ($Stage -ne 'stage' -and (!$Policy -or !$Roster -or !$env:W4_POLICY_SHA256 -or !$env:W4_ROSTER_SHA256)) {
        throw 'Missing reviewed policy or run roster'
    }
    $staged = Join-Path $env:RUNNER_TEMP 'w4-private-observers'
    if (!$Inventory) {
        $folder = Join-Path $env:RUNNER_TEMP "w4-inventory-$Stage"
        python -I -B "$PSScriptRoot/w4c/inventory.py" collect $folder
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        $Inventory = Join-Path $folder 'inventory.json'
    }
    $options = @('--lane', $env:GITHUB_JOB, '--inventory', $Inventory, '--gate-b', $GateB)
    if ($Stage -eq 'stage' -or ($Stage -eq 'baseline' -and !(Test-Path -LiteralPath $staged))) {
        python -I -B "$PSScriptRoot/w4_pair.py" stage $staged @options
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        if ($Stage -eq 'stage') { return }
    }
    $out = Join-Path $env:RUNNER_TEMP "w4-$Stage"
    $options += @('--policy', $Policy, '--roster', $Roster)
    if ($Stage -eq 'baseline') {
        if (!$H1) { throw 'Missing H1' }
        $options += @('--h1', $H1, '--staged', $staged)
    } else {
        if (!$GateA) { throw 'Missing Gate A' }
        $options += @('--gate-a', $GateA, '--experiment', $Stage)
    }
    & "$PSScriptRoot/w4_measure.ps1" -Experiment $Stage -Destination $out -Arguments $options
    exit $LASTEXITCODE
}
$dest = Join-Path $env:RUNNER_TEMP 'w4-inventory'
python -I -B "$PSScriptRoot/w4c/inventory.py" collect $dest
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
python -I -B "$PSScriptRoot/w4c/controls.py" collect (Join-Path $env:RUNNER_TEMP 'w4-controls')
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
