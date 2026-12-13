param(
    [ValidateSet('core-mujoco','orca','euler')][string]$Backend = 'core-mujoco',
    [ValidateRange(0,49)][int]$Episode = 1,
    [switch]$VerifyOnly
)
$ErrorActionPreference = 'Stop'
function Get-ArtifactHash([string]$Path) {
    $algorithm = [System.Security.Cryptography.SHA256]::Create()
    $stream = [IO.File]::OpenRead($Path)
    try {
        return [BitConverter]::ToString($algorithm.ComputeHash($stream)).Replace('-', '')
    } finally {
        $stream.Dispose()
        $algorithm.Dispose()
    }
}
$root = $PSScriptRoot
$runtimeDir = Join-Path $root '.run'
$base = Join-Path $runtimeDir 'python/python.exe'
$venv = Join-Path $runtimeDir 'venv'
$python = Join-Path $venv 'Scripts/python.exe'
$manifest = Get-Content -Encoding utf8 -Raw (Join-Path $root 'manifest.json') | ConvertFrom-Json
$archive = Join-Path $root $manifest.python_archive
$lock = Join-Path $root 'runtime/win311.lock'
$ready = Join-Path $runtimeDir 'installed'
$lockHash = Get-ArtifactHash $lock
$env:PYTHONUTF8 = '1'
$env:PYTHONNOUSERSITE = '1'
$env:PIP_NO_INDEX = '1'
$env:PIP_DISABLE_PIP_VERSION_CHECK = '1'
$env:HF_HUB_OFFLINE = '1'
$env:ORCA_LIBERO_CACHE = Join-Path $runtimeDir 'cache'
$env:ORCA_LIBERO_CHECKOUT = Join-Path $root 'source/LIBERO'
$env:ORCA_LIBERO_DATASETS = Join-Path $root 'datasets'
if (!(Test-Path -LiteralPath $base)) {
    if ((Get-ArtifactHash $archive) -ne $manifest.python_sha256) {
        throw 'Python archive checksum mismatch'
    }
    [void](New-Item -ItemType Directory -Path $runtimeDir -Force)
    & tar.exe -xzf $archive -C $runtimeDir
    if ($LASTEXITCODE -ne 0) { throw 'Python extraction failed' }
}
$installed = (Test-Path -LiteralPath $ready) -and (Test-Path -LiteralPath $python) -and ((Get-Content -Raw $ready).Trim() -eq $lockHash)
if ($VerifyOnly -or !$installed) {
    & $base (Join-Path $root 'verify_assets.py')
    if ($LASTEXITCODE -ne 0) { throw 'Asset verification failed' }
    if ($VerifyOnly) { exit 0 }
}
if (!$installed) {
    & $base -m venv --without-pip $venv
    if ($LASTEXITCODE -ne 0) { throw 'Virtual environment creation failed' }
    & $base -m pip --python $python install --no-index --no-cache-dir --no-deps --require-hashes --find-links (Join-Path $root 'runtime/wheels') -r $lock
    if ($LASTEXITCODE -ne 0) { throw 'Offline dependency installation failed' }
    & $base -m pip --python $python check
    if ($LASTEXITCODE -ne 0) { throw 'Dependency verification failed' }
    Set-Content -LiteralPath $ready -Value $lockHash -Encoding ascii
}
& $python (Join-Path $root 'pilot/prepare_runtime.py')
if ($LASTEXITCODE -ne 0) { throw 'robosuite preparation failed' }
& $python (Join-Path $root 'pilot/prepare_demos.py') --episode $Episode
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$resultDir = Join-Path $root ("runs/" + $Backend + "/demo_" + $Episode)
& $python (Join-Path $root 'pilot/run_pilot.py') --episode $Episode --backend $Backend --output $resultDir
exit $LASTEXITCODE
