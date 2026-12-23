# One-time setup (one admin prompt): lets the app restart a frozen C920 with no replug.
# Installs reset_webcam.ps1 to Program Files (admin-only to edit) and registers an
# on-demand task "LJI Reset Webcam" that runs it with admin rights.
param([switch]$Elevated)
$taskName = 'LJI Reset Webcam'
if (-not $Elevated) {
    Start-Process powershell.exe -Verb RunAs -Wait -ArgumentList @(
        '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$PSCommandPath`"", '-Elevated')
    if (Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue) {
        Write-Host "Installed. The app can now restart the webcam by itself."
    } else {
        Write-Host "Not installed (admin prompt declined?)." -ForegroundColor Red
    }
    return
}
$dir = Join-Path $env:ProgramFiles 'LJI Block Check'
New-Item -ItemType Directory -Force -Path $dir | Out-Null
$script = Join-Path $dir 'reset_webcam.ps1'
Copy-Item -Force (Join-Path $PSScriptRoot 'reset_webcam.ps1') $script
$user = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$action = New-ScheduledTaskAction -Execute 'powershell.exe' `
    -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$script`""
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Highest
Register-ScheduledTask -TaskName $taskName -Action $action -Principal $principal -Force | Out-Null
