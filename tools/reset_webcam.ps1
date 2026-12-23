# Restart the Logitech C920 (USB VID 046D, PID 08E5); same as unplugging it. Needs admin.
$devices = Get-PnpDevice -PresentOnly | Where-Object {
    $_.InstanceId -match '^USB\\VID_046D&PID_08E5\\'
}
foreach ($device in $devices) {
    pnputil /restart-device "$($device.InstanceId)" | Out-Null
}
