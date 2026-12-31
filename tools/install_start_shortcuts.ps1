# Adds "LJI Block Check" shortcuts to the Start menu and one desktop icon (rerun safely).
$ErrorActionPreference = 'Stop'
$folder = Join-Path ([Environment]::GetFolderPath('Programs')) 'LJI Block Check'
New-Item -ItemType Directory -Force -Path $folder | Out-Null
$script = Join-Path $PSScriptRoot 'start_stations.ps1'
$repo = Split-Path -Parent $PSScriptRoot
$shell = New-Object -ComObject WScript.Shell
$icon = "$(Join-Path $PSScriptRoot 'blockcheck.ico'),0"

$shortcuts = [ordered]@{
    'LJI Block Check'                      = ''
    'LJI Block Check (PC takes slides)'    = '-SlideCapture pc'
    'LJI Block Check - change setup'       = '-Setup'
}
foreach ($name in $shortcuts.Keys) {
    $lnk = $shell.CreateShortcut((Join-Path $folder "$name.lnk"))
    $lnk.TargetPath = 'powershell.exe'
    $lnk.Arguments = "-NoProfile -NoExit -ExecutionPolicy Bypass -File `"$script`" $($shortcuts[$name])"
    $lnk.WorkingDirectory = $repo
    $lnk.IconLocation = $icon
    $lnk.Save()
}
foreach ($tool in @('Focus', 'Color')) {
    $lnk = $shell.CreateShortcut((Join-Path $folder "LJI Webcam $tool.lnk"))
    $lnk.TargetPath = Join-Path $PSScriptRoot "webcam_$($tool.ToLower()).bat"
    $lnk.WorkingDirectory = $repo
    $lnk.IconLocation = $icon
    $lnk.Save()
}
Copy-Item -LiteralPath (Join-Path $folder 'LJI Block Check.lnk') -Force `
    -Destination ([Environment]::GetFolderPath('Desktop'))
Write-Host "Start menu shortcuts installed in $folder, plus an LJI Block Check desktop icon"
$actions = [ordered]@{
    'LJI Standalone slides' = 'run_standalone_slide.py'
    'LJI Slide light' = 'slide_light_switch.py'
    'LJI Lock Logi Tune settings' = 'lock_logitune.py'
    'LJI Export station data' = 'export_station.py'
}
foreach ($name in $actions.Keys) {
    $lnk = $shell.CreateShortcut((Join-Path $folder "$name.lnk"))
    $lnk.TargetPath = 'powershell.exe'
    $lnk.Arguments = "-NoProfile -NoExit -Command & '.\venv\Scripts\python.exe' 'tools\$($actions[$name])'"
    if ($name -eq 'LJI Slide light') {
        $lnk.TargetPath = Join-Path $repo 'venv\Scripts\pythonw.exe'
        $lnk.Arguments = 'tools\slide_light_switch.py'
    }
    $lnk.WorkingDirectory = $repo
    $lnk.Save()
}
