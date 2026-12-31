# BlockCheck station setup

The block PC stores the session and compares slides against reference blocks.
Start it first for paired work. The slide PC can also capture independently.

**Engineering alpha.** Use test material for commissioning. A REVIEW requires
human review. Independent slides have no reference blocks. Do not use the
results for clinical decisions.

| Station | Hardware | Local screen |
| --- | --- | --- |
| Block PC | Ethernet cable to Pi 5 with imaging camera on CAM 0 and barcode camera on CAM 1 | [Block kiosk](http://localhost:8080/) |
| Slide PC | C920 on PC USB, Ethernet cable to Pi 3B+ controlling the LED through a MOSFET on BCM 17 | [Slide kiosk](http://localhost:8081/) |

For slides alone, complete steps 1–4 and use **Standalone slides** below.
For pairing, also complete step 5. Set up [Mac access](#mac-access) before leaving the lab.

## 1. Connect the stations

Both PCs stay on the LJI network. Each Pi connects by cable to its own PC and
stays off the LJI network.

```text
Pi 5   --cable-- Block PC
                    |  LJI network, SSH only
Pi 3B+ --cable-- Slide PC
```

| From | To | Over | Allow |
| --- | --- | --- | --- |
| Block PC | Block Pi 5 | Direct cable | TCP 22 (SSH), ping |
| Slide PC | Slide Pi 3B+ | Direct cable | TCP 22 (SSH), ping |
| Slide PC | Block PC | LJI network | TCP 22 (SSH), ping |

Images, session updates and light commands all travel inside SSH. The
receiver (8077), kiosks (8080, 8081) and light service (8090) listen on
`127.0.0.1` only and refuse to start on a network address. **Do not open those
ports.** Give IT the [review checklist](#it-review-checklist).

### Direct Ethernet (planned setup)

A Pi on the cable has no internet. For a fresh Pi, do the **Fresh Pi**
install in step 3 on temporary approved Wi-Fi first.

1. Connect each Pi to its own PC. If the PC's Ethernet port is already in use,
   add a USB-to-Ethernet adapter for the Pi. Power the Pi separately.
2. On the PC, open **Settings → Network & internet → Ethernet**, pick the
   adapter that goes to the Pi, then **IP assignment → Edit → Manual → IPv4**.
   Do not change the adapter that goes to the LJI network.

   | Interface | IPv4 | Subnet mask | Gateway and DNS |
   | --- | --- | --- | --- |
   | PC, Pi-side adapter | 192.168.50.1 | 255.255.255.0 | Leave blank |
   | Pi, `eth0` | 192.168.50.2 | 255.255.255.0 | Leave blank |

   Both stations can use this pair because the cables are separate. Ask IT to
   confirm that LJI and VPN routes do not use `192.168.50.x`.
3. On the Pi, set the matching address

   ```bash
   sudo nmcli con add type ethernet ifname eth0 con-name pc-link ipv4.method manual ipv4.addresses 192.168.50.2/24 connection.autoconnect-priority 10
   sudo nmcli con up pc-link
   ```

4. From the PC run `ping 192.168.50.2`. Once SSH also works in step 3 below,
   turn off the Pi's Wi-Fi with `sudo nmcli radio wifi off`.

**Set the Pi 5 clock.** Block photos use the Pi's clock, which cannot correct
itself without internet. After the Pi has been unplugged, run this from
PowerShell on the block PC before a session. A wrong clock mislabels capture
times but does not affect matching.

```powershell
$now = (Get-Date).ToUniversalTime().ToString('yyyy-MM-dd HH:mm:ss')
ssh -t esears@192.168.50.2 "sudo date -u -s '$now'"
```

### Wi-Fi (temporary fallback)

Connect the Pi to approved lab Wi-Fi with the desktop network menu or
`sudo nmtui`. Leave IPv4 on automatic and find the address with
`ip -4 addr show wlan0`. Ask IT for a DHCP reservation and to allow the PC to
reach its Pi on TCP 22 and ping. Guest Wi-Fi can isolate devices even when all
of them have internet access. Image transfer can be slower.

If an existing station changes address, run **LJI Block Check - change setup**.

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
environment, adds shortcuts under **Start → LJI Block Check** and puts an
**LJI Block Check** icon on the desktop.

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
against the Pi console before accepting. The launchers refuse a Pi whose key
was never accepted here, or whose key changed. From PowerShell test the actual Pi IP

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

On **every Pi**, let SSH notice a dropped connection within a minute. Without
this, a dropped connection can block the next launch until the Pi restarts.

```bash
printf 'ClientAliveInterval 15\nClientAliveCountMax 3\n' | sudo tee /etc/ssh/sshd_config.d/lji.conf
sudo systemctl reload ssh
```

Use the Pi's own Python environment. On the Pi 5, run
`rpicam-hello --list-cameras` and confirm both camera models and indices.
From the same Windows PowerShell window verify the installed runtime on each Pi

```powershell
ssh esears@$PiIP "cd ~/ljiblockcheck && ./venv/bin/python tools/run_pi_session.py --help"
```

## 4. Tune the slide camera

1. Open **LJI Slide light** on the slide PC. Close it before starting a paired
   session, which needs the same local port. Press **ON** only while needed.
   The light stays on while selected. The five-second timeout covers lost
   communication. Press **OFF** and check the LED when finished.
2. In Logi Tune select the C920. Use a representative test slide. Let auto
   exposure and white balance settle, adjust focus, then disable autofocus,
   auto exposure and auto white balance once the image looks right.
3. Close Logi Tune completely so it releases the camera. Run **LJI Lock Logi
   Tune settings**. Compare focus, exposure, gain and white balance. Type
   `SAVE` only if they agree. The lock is per Windows user.
   **LJI Webcam Focus** does the same without Logi Tune. Run it with a labeled
   slide in view and the light on.
   If a webcam will not open or the wrong camera shows, run
   `.\tools\find_webcam.bat` from the install folder.
4. Take the slide out, keep the light on and run **LJI Webcam Color**. It
   removes any color cast, including green, which white balance alone cannot.
   Rerun it after changing the light or saving new Logi Tune settings.
5. Reopen the camera in standalone mode to check sharpness and color. If the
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
on the block PC, allow local port forwarding for the approved account and
permit TCP 22 from the slide PC only.

1. **Block PC**: open **LJI Block Check - change setup**. Choose `block`,
   enter the Pi 5 IP and choose the CAM 0 model, `imx477` for HQ or `imx708`
   for Camera Module 3. Its window prints the IP and Windows user that the
   slide PC needs.
2. **Slide PC**: trust the block PC once. Compare the fingerprint with IT
   before typing `yes`. Use the user and IP printed in step 1.

   ```powershell
   ssh "USER@BLOCK_PC_IP" hostname
   ```

3. **Slide PC**: open **LJI Block Check - change setup**. Choose `slide`,
   enter the slide Pi IP, select `pc` for photos, enter the verified C920
   index, then the block PC IP and user.
4. The launcher opens the SSH tunnel to the block PC in its own window. Enter
   the login there if asked and leave it open. Check that the session number
   matches the block PC before capturing anything.
5. **First paired test** — calibrate with empty fields as prompted. Capture
   a test block, finish block intake, wait for slide mode and capture its
   labeled test slide. Confirm the correct ID and result are stored in the
   same session on the block PC. Investigate any REVIEW before relying on it.

If an address changes, rerun **LJI Block Check - change setup** on the
affected PC and repeat the one-time SSH check.

For later sessions open **LJI Block Check** on the block PC first, then on the
slide PC. Restart the slide launcher for every new block session. Paired
preview can keep the LED on. Stop idle sessions and verify the light is off.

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

## IT review checklist

**What it is.** Two Windows PCs and two Raspberry Pis photograph tissue blocks
and slides. The block PC stores images and results. There is no cloud service.

| Device | Runs | Listens on the network |
| --- | --- | --- |
| Block PC | Receiver and storage, session launcher | OpenSSH Server, TCP 22 |
| Slide PC | Slide capture with a USB webcam | Nothing, unless remote Mac access is set up |
| Block Pi 5 | Block capture with two cameras | SSH, TCP 22 |
| Slide Pi 3B+ | Slide light switch | SSH, TCP 22 |

**Network.** Each Pi is on a direct cable to its own PC and is not on the LJI
network. The PCs start every SSH connection. The only LJI network traffic
between stations is the slide PC connecting to the block PC.

**Collect for registration.** On each PC run `getmac /v`. Request a DHCP
reservation for the block PC. The Pis need registration only if they use lab
Wi-Fi, including temporarily for installs. For those, run
`hostname; cat /sys/class/net/wlan0/address` on the Pi.

**Controls in the software**

- App ports 8077, 8080, 8081 and 8090 bind to `127.0.0.1`. Network addresses are refused.
- SSH carries all traffic between devices. Unknown or changed host keys are refused.
- Requests from other websites, oversized requests and unexpected host names are refused.
- Uploads and image views cannot reach files outside their session folder.
- Windows packages are pinned to exact versions and verified by hash.

**Ask IT to**

- [ ] Turn on OpenSSH Server on the block PC. Allow TCP 22 and ping to it from the slide PC. Block inbound internet.
- [ ] Approve the direct Pi cables and any USB-to-Ethernet adapters. Confirm `192.168.50.x` is unused.
- [ ] Decide how the Pis get updates, since they have no internet on the cable.
- [ ] Use SSH keys and turn off SSH password login on both Pis and the block PC.
- [ ] Limit who can log in to each PC and Pi. Change any default Pi password.
- [ ] Turn on disk encryption on both PCs and automatic security updates on both PCs.
- [ ] Allow outbound HTTPS to GitHub, PyPI and Raspberry Pi package sites for installs.

**Known limits**

- The receiver, kiosks and light service have no password. Another account
  logged in to the same PC or Pi can reach them.
- Saved images, databases and exports are not encrypted by the app. Export
  folders are limited to the current account, administrators and SYSTEM.
- A Pi on a direct cable gets no automatic updates and cannot correct its own clock.
- Pi packages come from Raspberry Pi OS and PyPI without pinned hashes.
- `tools/install_webcam_reset.ps1` is optional. It adds a scheduled task,
  **LJI Reset Webcam**, that runs one administrator-owned script with elevated
  rights to restart the C920. Skip it if policy forbids elevated tasks.
- The full two-PC workflow has not been tested on the permanent hardware.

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
