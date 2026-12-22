# One command for everything in the technical note.
#   .\run_all.ps1 -Synthetic      synthetic twin (safe to share, same as CI)
#   .\run_all.ps1                 challenge data from $env:SOILSENSE_DATA (team machines only)
#   .\run_all.ps1 -Fast           6 Optuna trials instead of 60 (for a quick check)
#   .\run_all.ps1 -Rehearse       score held-back train homes, leave the sealed validation split alone
param(
    [switch]$Synthetic,
    [switch]$Rehearse,
    [switch]$Fast,
    [switch]$SkipTests,
    [switch]$ForceVal
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = Join-Path $PSScriptRoot "..\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }
$env:PYTHONWARNINGS = "ignore"
$env:PYTHONIOENCODING = "utf-8"
if ($Fast) { $env:SOILSENSE_FAST = "1" } else { Remove-Item Env:SOILSENSE_FAST -ErrorAction SilentlyContinue }

if (-not $Synthetic -and -not $env:SOILSENSE_DATA) {
    $user = [Environment]::GetEnvironmentVariable("SOILSENSE_DATA", "User")
    if ($user) { $env:SOILSENSE_DATA = $user } else { throw "Set SOILSENSE_DATA to the statement_5 folder first (scripts\fetch_data.py does this)." }
}

Write-Host "== 1/4 public weather cache (NASA POWER, first run only) =="
& $py -m soilsense.prefetch
if ($LASTEXITCODE) { throw "weather prefetch failed" }

if (-not $SkipTests) {
    Write-Host "== 2/4 tests on the synthetic twin =="
    & $py -m pytest -q -p no:cacheprovider
    if ($LASTEXITCODE) { throw "tests failed" }
}

$extra = @()
if ($ForceVal) { $extra += "--force-val" }
if ($Rehearse) { $extra += "--rehearse" }
if ($Synthetic) {
    Write-Host "== 3/4 pipeline on the synthetic twin =="
    & $py -m soilsense.pipeline --synthetic @extra
    if ($LASTEXITCODE) { throw "pipeline failed" }
} else {
    Write-Host "== 3/4 pipeline on the challenge data (log stays in reports\real\logs) =="
    & $py scripts\safe_run.py pipeline @extra
    if ($LASTEXITCODE) { throw "pipeline failed" }
}

if (-not $Rehearse) {
    # second model: compared on training homes, scored on the sealed homes only if it met the fixed rule
    Write-Host "== second model and harder tests (training homes only) =="
    if ($Synthetic) {
        & $py -m soilsense.challenger --synthetic;        if ($LASTEXITCODE) { throw "comparison failed" }
        & $py -m soilsense.pipeline --synthetic --adopt;  if ($LASTEXITCODE) { throw "second model failed" }
        & $py -m soilsense.deep_checks --synthetic;       if ($LASTEXITCODE) { throw "harder tests failed" }
    } else {
        foreach ($step in "challenge", "adopt", "checks") {
            & $py scripts\safe_run.py $step
            if ($LASTEXITCODE) { throw "$step failed" }
        }
    }
}

Write-Host "== 4/4 business case =="
& $py -m soilsense.business
$leaf = $(if ($Synthetic) {'synthetic'} else {'real'})
if ($Rehearse) { $leaf += "_rehearsal" }
Write-Host "done. Metrics: reports\$leaf\metrics.json"
