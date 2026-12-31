$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location -LiteralPath $root
if (!(Get-Command ssh.exe -ErrorAction SilentlyContinue)) { throw 'Windows OpenSSH Client is required.' }
$python = Join-Path $root 'venv\Scripts\python.exe'
if (!(Test-Path $python)) {
    if (!(Get-Command py.exe -ErrorAction SilentlyContinue)) { throw 'Install 64-bit Python 3.14 with the Python launcher.' }
    py.exe -3.14 -m venv venv
    if ($LASTEXITCODE) { throw 'Install 64-bit Python 3.14.' }
}
$source = @()
if (Test-Path wheels) { $source = @('--no-index','--find-links','wheels') }
& $python -m pip install @source --require-hashes --only-binary :all: -r tools/deployment/windows.txt
if ($LASTEXITCODE) { throw 'Dependency installation failed.' }
& $python tools/run_receiver.py --help | Out-Null
if ($LASTEXITCODE) { throw 'Receiver import failed.' }
& $python tools/run_pi_session.py --help | Out-Null
if ($LASTEXITCODE) { throw 'Station import failed.' }
& (Join-Path $root 'tools\install_start_shortcuts.ps1')
Write-Host 'Use LJI Block Check - change setup to configure paired mode.'
Write-Host 'For independent slides, enter the Pi address here. Enter skips this step.'
if (!(Test-Path tools/stations.local.json)) {
    $pi = Read-Host 'Slide Pi IPv4 (blank for block PC)'
    if ($pi) {
        $index = [int](Read-Host 'C920 index (0 if only webcam)')
        @{role='slide'; slide_capture='pc'; slide_host=$pi; pc_camera_index=$index; main_pc=''} |
            ConvertTo-Json | Set-Content tools/stations.local.json -Encoding utf8
    }
}
