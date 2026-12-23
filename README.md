# BlockCheck station setup

The block PC stores the session and compares slides against reference blocks.
Start it first for paired work. The slide PC can also capture independently.

**Engineering alpha.** Use test material for commissioning. A REVIEW requires
human review. Independent slides have no reference blocks. Do not use the
results for clinical decisions.

| Station | Hardware | Local screen |
| --- | --- | --- |
| Block PC | Wi-Fi or Ethernet to Pi 5 with imaging camera on CAM 0 and barcode camera on CAM 1 | [Block kiosk](http://localhost:8080/) |
| Slide PC | C920 on PC USB, Wi-Fi or Ethernet to Pi 3B+ controlling the LED through a MOSFET on BCM 17 | [Slide kiosk](http://localhost:8081/) |

For slides alone, complete steps 1–4 and use **Standalone slides** below.
For pairing, also complete step 5. Set up [Mac access](#mac-access) before leaving the lab.

## 1. Connect the stations

### Wi-Fi (recommended for this rollout)

Connect **both PCs and both Pis to approved lab Wi-Fi**. Leave IPv4 on
automatic (DHCP). Each device needs its own address. Ask IT for DHCP
reservations so the saved addresses stay valid. No Ethernet setup is needed.

1. On each Pi use the desktop network menu to join Wi-Fi. For a headless
   Pi with a local console, use `sudo nmtui` and select **Activate a
   connection**. Ask IT about enrollment if the lab uses managed Wi-Fi.
2. Run `hostname` and `ip -4 addr show wlan0` on each Pi. Record the
   `inet` address before the slash beside the correct role (Pi 5 or Pi 3B+).
   On each PC use `ipconfig` to find the Wi-Fi IPv4 address.
3. Verify the lab permits device-to-device traffic. Guest Wi-Fi can isolate
   clients even when all four devices have internet access. Ask IT to limit
   access to the following paths before starting the services.

| From | To | Needed for |
| --- | --- | --- |
| Each PC | Its own Pi | Ping for launcher checks and TCP 22 for SSH |
| Block Pi | Block PC | TCP 8077 for images and session updates |
| Slide PC | Slide Pi | TCP 8090 for LED control |
| Slide PC | Block PC | TCP 22 for the paired session tunnel |

The receiver and light service use HTTP. Use a restricted lab network and
limit inbound access to the listed devices. If the network cannot isolate
these services, stop and ask IT before using them. Keep the kiosks local.

### Optional direct Ethernet for either Pi

Keep both PCs on lab Wi-Fi for pairing. To move one Pi off Wi-Fi, connect
it directly to its own PC with an Ethernet cable and power it separately.
Use an unused subnet that does not overlap Wi-Fi or VPN routes.

| Interface | Example manual IPv4 | Subnet mask | Gateway and DNS |
| --- | --- | --- | --- |
| PC Ethernet | 192.168.50.1 | 255.255.255.0 | Leave blank |
| Pi Ethernet | 192.168.50.2 | 255.255.255.0 | Leave blank |

On Windows open **Ethernet → IP assignment → Edit → Manual → IPv4**.
On the Pi edit the wired connection's IPv4 settings. Only reuse this pair
of addresses on separate, isolated cables. Verify the wired connection
before disconnecting Pi Wi-Fi. Use the wired Pi address in steps 2–5 and
restrict the corresponding Pi traffic to the direct link. If switching an
existing station, run **LJI Block Check - change setup** to update its Pi IP.

## 2. Install on each Windows PC

Install [Git for Windows](https://git-scm.com/download/win),
[64-bit Python 3.14](https://www.python.org/downloads/windows/) with the
Python launcher, pip and Tk, and Windows OpenSSH Client. Use the Windows
account that will run the station. Open PowerShell and run

```powershell
git --version
py -3.14 -c "import tkinter, pip"
ssh -V
cd $HOME
git clone --depth 1 https://github.com/Slaps404/Block_Check.git BlockCheck
cd BlockCheck
.\Install.bat
```

For the offline package, extract the entire ZIP to a writable folder outside
OneDrive and run **Install.bat** there instead. Keep the bundled wheels.
Use one installation folder per PC. The installer creates a virtual
environment and adds shortcuts under **Start → LJI Block Check**.

| Installer prompt | Block PC | Slide PC |
| --- | --- | --- |
| Slide Pi IPv4 | Press Enter to skip | Pi 3B+ IPv4 from step 1 |
| C920 index | Skipped | Try `0` for one webcam. Check `1` if the laptop camera opens. |

The installer skips these prompts if settings already exist. Use **LJI Block
Check - change setup** for paired settings. Record each PC's `hostname` and
approved login for remote access.

## 3. Check each Pi

The shortcuts expect a Pi account named `esears` with SSH enabled and the
runtime in `/home/esears/ljiblockcheck`. On each Windows PC, have its own
approved public key authorized on its Pi. Verify the host key fingerprint
against the Pi console before accepting. From PowerShell test the actual Pi IP

```powershell
$PiIP = Read-Host "This station's Pi IPv4"
ping -n 1 $PiIP
ssh esears@$PiIP hostname
ssh -o BatchMode=yes esears@$PiIP hostname
```

Both SSH commands should print the intended Pi name. If the last one fails,
check key authorization and the SSH agent before launching.

**Existing Pi** — check `git status --short` and `git remote -v` in the Pi
folder. Preserve local changes. Only run `git pull --ff-only` in a clean
public checkout. For an offline Pi with a compatible venv, first back up
local code. From the clean public Windows install folder, the following
replaces same-named runtime files on the Pi

```powershell
scp -r code tools esears@${PiIP}:ljiblockcheck/
```

**Fresh Pi** — use Raspberry Pi OS with internet access during installation.
Run these commands on the Pi as the station user in its home directory,
only if the project folder does not exist

```bash
sudo apt update
sudo apt install git python3-venv python3-picamera2 python3-gpiozero
cd ~
git clone --depth 1 https://github.com/Slaps404/Block_Check.git ljiblockcheck
cd ljiblockcheck
python3 -m venv --system-site-packages venv
./venv/bin/python -m pip install -r requirements.txt
```

Use the Pi's own Python environment. On the Pi 5, run
`rpicam-hello --list-cameras` and confirm both camera models and indices.
From the same Windows PowerShell window verify the installed runtime on each Pi

```powershell
ssh esears@$PiIP "cd ~/ljiblockcheck && ./venv/bin/python tools/run_pi_session.py --help"
```

## 4. Tune the slide camera

1. Open **LJI Slide light** on the slide PC. Press **ON** only while needed.
   The light stays on while selected. The five-second timeout covers lost
   communication. Press **OFF** and check the LED when finished.
2. In Logi Tune select the C920. Use a representative test slide. Let auto
   exposure and white balance settle, adjust focus, then disable autofocus,
   auto exposure and auto white balance once the image looks right.
3. Close Logi Tune completely so it releases the camera. Run **LJI Lock Logi
   Tune settings**. Compare focus, exposure, gain and white balance. Type
   `SAVE` only if they agree. The lock is per Windows user.
4. Reopen the camera in standalone mode to check sharpness and color. If the
   camera hangs, close all other previews and retry. Recheck after changing
   the camera, fixture or lighting.

### Standalone slides

Open **LJI Slide light**, switch **ON** and launch **LJI Standalone slides**.
Calibrate with the field empty, then capture a test slide. Confirm the kiosk
advances and files appear under `outputs/standalone_slides`. A REVIEW here
cannot establish a match. Switch **OFF** and close the manual switch and
standalone session before pairing.

## 5. Pair the two PCs

Ask IT to enable [Windows OpenSSH Server](https://learn.microsoft.com/windows-server/administration/openssh/openssh_install_firstuse)
on the block PC, allow local SSH forwarding for the approved slide account
and permit TCP 22 from the slide PC. Confirm the host fingerprint with IT.
Keep ports 8077, 8080, 8081 and 8090 off the public internet.

1. **Block PC** — open **LJI Block Check - change setup**. Choose `block`,
   enter the Pi 5 IP and choose the CAM 0 model, `imx477` for HQ or `imx708`
   for Camera Module 3. Record the printed receiver IP and session number.
2. **Slide PC** — in PowerShell enter the block PC's Wi-Fi address for
   SSH and its printed receiver address for the tunnel destination. With
   Wi-Fi only, these are usually the same. With a wired block Pi, the
   receiver address is the block PC's Ethernet IP (e.g. `192.168.50.1`).
   Keep this window open.

   ```powershell
   $BlockIP = Read-Host "Block PC Wi-Fi IPv4"
   $ReceiverIP = Read-Host "Receiver IPv4 printed by block launcher"
   $Login = Read-Host "Block PC user"
   ssh -N -o ExitOnForwardFailure=yes -L "127.0.0.1:8077:${ReceiverIP}:8077" "$Login@$BlockIP"
   ```

3. In a second slide PC PowerShell window run

   ```powershell
   Invoke-RestMethod http://127.0.0.1:8077/sessions/latest
   ```

   Confirm the number matches the block PC before capturing anything.
   If it fails, check that the receiver is running, the tunnel is open
   and its destination matches the printed address.
4. **Slide PC** — open **LJI Block Check - change setup**. Choose `slide`,
   enter the slide Pi IP, select `pc` for photos and enter the verified
   C920 index. **Enter `127.0.0.1` for Main PC** when using the tunnel.
   This address points to the local end of the SSH tunnel.
5. **First paired test** — calibrate with empty fields as prompted. Capture
   a test block, finish block intake, wait for slide mode and capture its
   labeled test slide. Confirm the correct ID and result are stored in the
   same session on the block PC. Investigate any REVIEW before relying on it.

If Wi-Fi addresses change, rerun **LJI Block Check - change setup** on
the affected PC and reopen the tunnel with the current block PC address.

For later sessions use **LJI Block Check** on the block PC first, open or
verify the tunnel, then launch **LJI Block Check** on the slide PC. Restart
the slide launcher for every new block session. Paired preview can keep the
LED on. Stop idle sessions, verify the light is off and close the tunnel
with Ctrl+C after uploads finish.

## Mac access

Use the lab's approved VPN or managed remote access. An SSH key alone cannot
connect you from home. On the Mac create a dedicated key with a passphrase.
If the file exists, keep it and skip key generation.

```bash
mkdir -p ~/.ssh
ssh-keygen -t ed25519 -f ~/.ssh/blockcheck_lab
cat ~/.ssh/blockcheck_lab.pub
```

Give IT only the public `.pub` line. Keep the private key on the Mac. Have IT
enable OpenSSH Server on both PCs, limit TCP 22 to approved VPN/admin
clients and the paired slide PC as needed, and authorize the Mac key for
the station account. Follow [Microsoft's key instructions](https://learn.microsoft.com/windows-server/administration/openssh/openssh_keymanagement)
for standard and administrator accounts. Do not forward router ports.

Connect to the VPN and verify each host fingerprint independently. Substitute
the actual account and host names. Each command should print the expected PC name.

```bash
ssh -i ~/.ssh/blockcheck_lab USER@BLOCK_HOST hostname
ssh -i ~/.ssh/blockcheck_lab USER@SLIDE_HOST hostname
```

Use approved remote desktop for interactive previews. SSH runs commands
outside the logged-in desktop. For timing comparisons outside live work,
add `--profile` to the normal `tools/start_live_session.ps1` arguments.
Compare `profile_summary.csv` and stage timings with identical inputs.

## Export data for training

1. Let uploads finish, then stop capture and receiver processes. On **both
   PCs** run **LJI Export station data**. Check the reported count and ZIP
   path under `exports`. If files changed during export, stop writers and retry.
2. For Pi-only logs or unsent captures, run
   `cd ~/ljiblockcheck && ./venv/bin/python tools/export_station.py` on that Pi.
3. Keep archives on approved encrypted storage. Verify the files against
   `sha256.json` after any approved copy. Keep originals until verified.

Exports can contain identifiable labels, SQLite snapshots, retained captures,
outbox files, logs and webcam settings. They exclude continuous video.
Never commit exports or copy them to a personal Mac without authorization.
Obtain independent labels and split training and evaluation by specimen.

## Update a Git installation

Stop the stations first. In each Windows installation folder run

```powershell
git status --short
git pull --ff-only
.\Install.bat
```

If local edits appear, pause before pulling and preserve them. Update the
Pis as in step 3. Keep existing outputs, local settings and virtual environments.
Repeat the paired test after updating.
