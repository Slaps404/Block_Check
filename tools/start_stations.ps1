<#
  One-click station start (Start menu shortcut target).
  First run asks what this PC does and the addresses, saved to tools\stations.local.json.
  -Setup re-asks; -SlideCapture pc makes this PC take the slide photos.

  Roles:
    both  - this one PC runs the receiver and both Pis (kiosks on 8080 and 8081).
    block - main PC: runs the receiver and the block Pi 5 (kiosk on 8080).
    slide - second PC: joins the main PC's open session with the slide Pi (kiosk on 8081).
  With two PCs, start the block PC first; the slide PC waits for it. The slide PC
  reaches the block PC's receiver through SSH (TCP 22), never directly.
#>
param(
    [switch]$Setup,
    [ValidateSet('', 'pi', 'pc')][string]$SlideCapture = ''
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$configPath = Join-Path $PSScriptRoot 'stations.local.json'
$receiverPort = 8077

function Read-Default([string]$prompt, [string]$current) {
    $answer = Read-Host "$prompt [$current]"
    if ([string]::IsNullOrWhiteSpace($answer)) { return $current }
    return $answer.Trim()
}

function Stop-WithMessage([string]$message) {
    Write-Host $message -ForegroundColor Red
    Read-Host 'Press Enter to close'
    exit 1
}

function Test-SafeToken([string]$value, [string]$pattern) {
    # These values become ssh arguments; a leading '-' would be read as an option.
    return $value -match "^[A-Za-z0-9_]$pattern*\z"
}

function Test-LocalPortInUse([int]$port) {
    $listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, $port)
    try { $listener.Start(); return $false } catch { return $true } finally { $listener.Stop() }
}

$config = [ordered]@{ role = 'both'; block_host = ''; slide_host = ''; slide_capture = 'pi'; main_pc = ''; main_pc_user = ''; block_camera = 'imx477' }
if (Test-Path -LiteralPath $configPath) {
    $saved = Get-Content -LiteralPath $configPath -Raw | ConvertFrom-Json
    foreach ($key in @($config.Keys)) { if ($saved.$key) { $config[$key] = $saved.$key } }
    # Windows may list the built-in webcam before the USB slide camera.
    if ($null -ne $saved.pc_camera_index) { $config['pc_camera_index'] = [int]$saved.pc_camera_index }
}
$needsBlock = $config.role -in @('both', 'block')
$needsSlide = $config.role -in @('both', 'slide')
$incomplete = ($needsBlock -and -not $config.block_host) -or ($needsSlide -and -not $config.slide_host) -or
    ($config.role -eq 'slide' -and -not ($config.main_pc -and $config.main_pc_user))
if ($Setup -or $incomplete) {
    Write-Host 'Station setup (press Enter to keep the value in brackets)' -ForegroundColor Cyan
    Write-Host '  both  = this PC runs both stations'
    Write-Host '  block = this is the main PC, with the block Pi 5'
    Write-Host '  slide = this is the second PC, with the slide Pi 3B+'
    do { $config.role = Read-Default 'What does this PC run: both, block or slide' $config.role }
    until ($config.role -in @('both', 'block', 'slide'))
    if ($config.role -in @('both', 'block')) {
        $config.block_host = Read-Default 'Block station Pi 5 IP' $config.block_host
        $config.block_camera = Read-Default 'Block camera (CAM 0): imx477 (HQ) or imx708 (Camera Module 3)' $config.block_camera
    }
    if ($config.role -in @('both', 'slide')) {
        $config.slide_host = Read-Default 'Slide station Pi 3B+ IP' $config.slide_host
        $config.slide_capture = Read-Default 'Who takes slide photos, pi or pc' $config.slide_capture
        if ($config.slide_capture -eq 'pc') {
            $index = [int]$config.pc_camera_index
            $config['pc_camera_index'] = [int](Read-Default 'USB webcam index (0 if only webcam)' "$index")
        }
    }
    if ($config.role -eq 'slide') {
        $config.main_pc = Read-Default 'Main (block) PC IP, shown in its window when it starts' $config.main_pc
        $config.main_pc_user = Read-Default 'Windows user on the main PC, shown in the same window' $config.main_pc_user
    }
    $config | ConvertTo-Json | Set-Content -LiteralPath $configPath -Encoding utf8
    Write-Host "Saved to $configPath"
}
if ($SlideCapture) { $config.slide_capture = $SlideCapture }

$hosts = @()
if ($config.role -in @('both', 'block')) { $hosts += $config.block_host }
if ($config.role -in @('both', 'slide')) { $hosts += $config.slide_host }
if ($config.role -eq 'slide') { $hosts += $config.main_pc }
foreach ($h in $hosts) {
    if (-not (Test-SafeToken $h '[A-Za-z0-9.-]')) {
        Stop-WithMessage "Not a valid address: '$h'. Run the 'change setup' shortcut."
    }
    if (-not (Test-Connection $h -Count 1 -Quiet)) {
        Stop-WithMessage "Can't reach $h. Is it on and on the same network? (Fix addresses: run the 'change setup' shortcut.)"
    }
}

$slideArgs = @('--slide-host', $config.slide_host)
if ($config.slide_capture -eq 'pc') {
    $slideArgs += @('--slide-capture', 'pc')
    if ($null -ne $config.pc_camera_index) {
        $slideArgs += @('--slide-camera-index', "$($config.pc_camera_index)")
    }
}
else { $slideArgs += @('--slide-camera', 'usb') }
$blockArgs = @('--block-host', $config.block_host, '--barcode-camera', 'pi:1',
    '--camera-profile', $config.block_camera)

$receiverUrl = "http://127.0.0.1:$receiverPort"
$tunnel = $null
if ($config.role -eq 'slide') {
    # Join the session the main PC's receiver has open, through an SSH tunnel.
    if (-not (Test-SafeToken $config.main_pc_user '[A-Za-z0-9._@\\-]')) {
        Stop-WithMessage "Not a valid Windows user: '$($config.main_pc_user)'. Run the 'change setup' shortcut."
    }
    if (Test-LocalPortInUse $receiverPort) {
        Stop-WithMessage "Port $receiverPort is already in use on this PC. Close the other station window or tunnel, then retry."
    }
    $mainTarget = "$($config.main_pc_user)@$($config.main_pc)"
    Write-Host "Opening an SSH tunnel to $mainTarget (start the block PC first). Leave its window open." -ForegroundColor Cyan
    $tunnel = Start-Process -FilePath 'ssh' -PassThru -ArgumentList @(
        '-N', '-o', 'StrictHostKeyChecking=yes', '-o', 'ExitOnForwardFailure=yes',
        '-o', 'ConnectTimeout=10', '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=3',
        '-o', 'ForwardAgent=no', '-o', 'ForwardX11=no',
        '-L', "127.0.0.1:${receiverPort}:127.0.0.1:${receiverPort}", $mainTarget)
    $session = $null
    $deadline = (Get-Date).AddMinutes(5)
    while ($null -eq $session -and -not $tunnel.HasExited -and (Get-Date) -lt $deadline) {
        try {
            $session = (Invoke-RestMethod "$receiverUrl/sessions/latest" -TimeoutSec 3).session
        } catch { Start-Sleep -Seconds 3 }
    }
    if ($tunnel.HasExited) {
        Stop-WithMessage "SSH to $mainTarget failed. Run 'ssh $mainTarget' once to check the login and host key."
    }
    if ($null -eq $session) {
        Stop-Process -Id $tunnel.Id -ErrorAction SilentlyContinue
        Stop-WithMessage "SSH works, but the block PC has no open session. Start it there first."
    }
    Write-Host "Joining SESSION $session  |  slide Pi $($config.slide_host)  |  slide photos by $($config.slide_capture)" -ForegroundColor Cyan
    $mode = 'pi'
    $launchArgs = @('--session', "$session", '--receiver-url', $receiverUrl) + $slideArgs
    $ports = @(8081)
}
else {
    # The address on the lab network (the one with a gateway), not a direct Pi cable.
    $pcIp = (Get-NetIPConfiguration | Where-Object IPv4DefaultGateway | Select-Object -First 1).IPv4Address.IPAddress
    $mode = 'full'
    $launchArgs = @('--receiver-url', $receiverUrl)
    if ($config.role -eq 'block') {
        Write-Host "Main PC $pcIp  |  block Pi $($config.block_host)" -ForegroundColor Cyan
        Write-Host "On the slide PC, the main PC IP is $pcIp and its user is $(whoami)" -ForegroundColor Yellow
        $launchArgs += $blockArgs
        $ports = @(8080)
    }
    else {
        Write-Host "PC $pcIp  |  block Pi $($config.block_host)  |  slide Pi $($config.slide_host)  |  slide photos by $($config.slide_capture)" -ForegroundColor Cyan
        $launchArgs += $blockArgs + $slideArgs
        $ports = @(8080, 8081)
    }
}
$launchArgs += '--no-chromium'

# Open each kiosk in the browser once its tunnel answers.
$opener = {
    param($ports)
    $deadline = (Get-Date).AddMinutes(4)
    $pending = [System.Collections.ArrayList]@($ports)
    while ($pending.Count -gt 0 -and (Get-Date) -lt $deadline) {
        foreach ($p in @($pending)) {
            try {
                Invoke-WebRequest "http://localhost:$p/" -UseBasicParsing -TimeoutSec 2 | Out-Null
                Start-Process "http://localhost:$p/"; $pending.Remove($p)
            } catch { }
        }
        Start-Sleep -Seconds 2
    }
}
Start-Job -ScriptBlock $opener -ArgumentList (, $ports) | Out-Null

Set-Location -LiteralPath $repo
try {
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'start_live_session.ps1') -Mode $mode @launchArgs
}
finally {
    if ($tunnel -and -not $tunnel.HasExited) { Stop-Process -Id $tunnel.Id -ErrorAction SilentlyContinue }
}
