$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = "D:\MyAnaconda\envs\onesavie-bastet-stage1\python.exe"

if (-not (Test-Path -LiteralPath $Python)) {
    throw "Python not found: $Python"
}

& $Python (Join-Path $ProjectRoot "tools\finalize_submission.py")
if ($LASTEXITCODE -ne 0) {
    throw "Submission generation failed with exit code $LASTEXITCODE"
}

Write-Host "Submission ready: $(Join-Path $ProjectRoot 'outputs\submission.csv')"
