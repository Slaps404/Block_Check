"""Manual light switch for Logi Tune. Never opens the webcam."""
import json
from ipaddress import IPv4Address
from pathlib import Path
import subprocess
import time
import tkinter as tk
from urllib.request import Request, urlopen

config = json.loads(Path(__file__).with_name("stations.local.json").read_text("utf-8-sig"))
host = IPv4Address(config["slide_host"])
url = f"http://{host}:8090"
app = tk.Tk()
app.title("Slide light")
app.attributes("-topmost", True)
app.geometry("+40+60")
app.configure(bg="#182530", padx=16, pady=14)
status = tk.StringVar(value="Connecting to Pi...")
tk.Label(app, textvariable=status, font=("Segoe UI", 12), fg="white", bg="#182530").pack(pady=6)
row = tk.Frame(app, bg="#182530")
row.pack()
wanted = False
ready = False


def request(action):
    req = Request(url + "/" + action, data=None if action == "state" else b"")
    with urlopen(req, timeout=1) as response:
        return json.load(response)["on"]


def switch(on):
    global wanted
    wanted = False
    try:
        actual = request("on" if on else "off")
        wanted = on and actual
        status.set("Light is ON" if actual else "Light is OFF")
    except OSError:
        status.set("Check Pi connection")


def poll():
    global ready, wanted
    if proc.poll() is not None:
        status.set("SSH ended - check Pi")
        on_button.config(state="disabled")
        return
    try:
        if not ready:
            request("state")
            ready = True
            on_button.config(state="normal")
            switch(False)
        elif wanted:
            if not request("state"):
                wanted = False
                status.set("Light is OFF")
            else:
                switch(True)
        else:
            switch(False)
    except OSError:
        if ready:
            wanted = False
            status.set("Check Pi connection")
    app.after(1500 if ready else 500, poll)


def close():
    if ready:
        switch(False)
    proc.terminate()
    app.destroy()


on_button = tk.Button(row, text="ON", command=lambda: switch(True), bg="#9ce7bd", state="disabled")
off_button = tk.Button(row, text="OFF", command=lambda: switch(False), bg="#fafafa")
for button in (on_button, off_button):
    button.config(font=("Segoe UI", 15, "bold"), width=7, relief="flat", pady=10)
    button.pack(side="left", padx=5)
proc = subprocess.Popen(["ssh", "-tt", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
                         f"esears@{host}", "cd ~/ljiblockcheck && exec ./venv/bin/python "
                         f"tools/run_light_service.py --bind {host} --pin 17 --timeout 5"],
                        stdin=subprocess.DEVNULL)
app.protocol("WM_DELETE_WINDOW", close)
app.after(100, poll)
app.mainloop()
