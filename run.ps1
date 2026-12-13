param([int]$Episode = 1, [ValidateSet('orca', 'core-mujoco', 'euler')][string]$Backend = 'orca')
$ErrorActionPreference = 'Stop'
$runtime = Join-Path $env:LOCALAPPDATA 'orca-libero-pilot/venv/Scripts/python.exe'
$env:PYTHONIOENCODING = 'utf-8'
& $runtime (Join-Path $PSScriptRoot 'prepare_demos.py') --episode $Episode
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $runtime (Join-Path $PSScriptRoot 'run_pilot.py') --episode $Episode --backend $Backend
exit $LASTEXITCODE
