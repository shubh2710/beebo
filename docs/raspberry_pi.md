# Raspberry Pi deployment

Target: Raspberry Pi 4 Model B, Raspberry Pi OS (64-bit, Bookworm), Python 3.11+, a USB webcam, and a screen (the 800×480 official display matches the default window size).

The Pi runs only BODY. BRAIN and Ollama stay on the laptop.

## 1. Laptop (BRAIN)
1. In `.env` set `BEEBO_BRAIN_HOST=0.0.0.0`.
2. Allow inbound TCP 8000 in Windows Firewall (PowerShell as administrator):
   ```powershell
   New-NetFirewallRule -DisplayName "BEEBO BRAIN" -Direction Inbound -Protocol TCP -LocalPort 8000 -Action Allow -Profile Private
   ```
3. Find the laptop's LAN IP with `ipconfig` and start BRAIN: `python -m brain.main`.

## 2. Pi (BODY)
```bash
git clone <repo> beebo && cd beebo
bash scripts/setup.sh body
source .venv/bin/activate
```
For speech, install a voice and check the sound output (set it in the desktop sound menu or `raspi-config`):
```bash
sudo apt install espeak-ng
espeak-ng "Hello, I am BEEBO"
```
Edit `.env`:
```
BEEBO_BODY_BRAIN_HOST=192.168.1.50   # the laptop's LAN IP
BEEBO_BODY_FULLSCREEN=true
BEEBO_BODY_FPS=20
```
Check the link, then run:
```bash
curl http://192.168.1.50:8000/health
python -m body.main
```
Press `Esc` or `Q` to quit the eyes.

## 3. Start on boot
`scripts/beebo-body.service` assumes the repo is at `/home/pi/beebo` and the user is `pi`; edit both if yours differ.
```bash
sudo cp scripts/beebo-body.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now beebo-body
journalctl -u beebo-body -f
```
The unit starts after the desktop session so Pygame can open the screen. For a Pi without the desktop, uncomment `SDL_VIDEODRIVER=kmsdrm` in the unit.

## Troubleshooting
- **Eyes stay sleepy**: BODY cannot reach BRAIN. Check the IP, the firewall rule, and that both machines are on the same network.
- **"Could not open camera 0"**: run `v4l2-ctl --list-devices` (package `v4l-utils`) and set `BEEBO_BODY_CAMERA_INDEX`. The CSI Pi Camera Module is not supported through OpenCV here; use a USB webcam.
- **No sound**: run `espeak-ng "test"` in a terminal first. As a service, the user in `beebo-body.service` must be able to use the sound device; otherwise set `BEEBO_BODY_SPEECH_ENABLED=false`.
- **No screen over SSH**: set `BEEBO_BODY_DISPLAY_ENABLED=false`; expressions are logged instead.
- **Slow on the Pi**: lower `BEEBO_BODY_FPS`, or raise `BEEBO_BODY_LOOK_INTERVAL_SECONDS`.
