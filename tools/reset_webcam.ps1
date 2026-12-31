# Restart the Logitech C920 (USB VID 046D, PID 08E5, 082D or 0892); same as unplugging it. Needs admin.
# Runs elevated, so ignore module folders a normal user can write to.
$env:PSModulePath = "$PSHOME\Modules"
$devices = Get-PnpDevice -PresentOnly | Where-Object {
    $_.InstanceId -match '^USB\\VID_046D&PID_(08E5|082D|0892)\\'
}
foreach ($device in $devices) {
    pnputil /restart-device "$($device.InstanceId)" | Out-Null
}
