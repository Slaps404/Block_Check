"""Run actual kiosk keyboard handlers in Node, without HTTP boot."""
import re
import shutil
import subprocess
from pathlib import Path

import pytest


def test_keyboard_settings_scanner_and_poll_safe_buttons():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js required")
    html = (Path(__file__).resolve().parents[1]
            / "code/kiosk/static/index.html").read_text(encoding="utf-8")
    script = re.search(r"<script>(.*?)</script>", html, re.S).group(1)
    script = script[:script.index("  // ---- boot: fetch catalog once")]
    harness = r'''

const assert = require("node:assert/strict");
class Element {
  constructor(id) {
    this.id = id; this.style = {}; this.dataset = {}; this.children = [];
    this.listeners = {}; this.clientWidth = 1200; this.clientHeight = 700;
    this.tagName = id.toUpperCase(); this.value = ""; this.classList = { add() {}, remove() {}, toggle() {}, contains() { return false; } };
  }
  set innerHTML(value) { this.children = []; }
  appendChild(child) { this.children.push(child); }
  replaceChildren() { this.children = []; }
  addEventListener(event, callback) { this.listeners[event] = callback; }
  focus() { document.activeElement = this; }
  select() { this.selected = true; }
  removeAttribute() {}
  setAttribute() {}
  querySelectorAll() { return []; }
}
const elements = new Map();
const document = {
  getElementById(id) {
    if (!elements.has(id)) elements.set(id, new Element(id));
    return elements.get(id);
  },
  createElement: tag => new Element(tag),
  querySelector: selector => new Element(selector),
  listeners: {},
  addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); },
};
const window = { location: { origin: "http://localhost" }, addEventListener() {} };
const setInterval = () => 1;
const clearInterval = () => {};
const fetched = [];
const fetch = async url => {
  fetched.push(url);
  return { ok: true, json: async () => ({ active_role: "block", settings: [] }) };
};
'''
    checks = r'''
const row = {name: "block.analogue_gain", type: "float", min: 1, max: 16,
             default: 1, step: .1, value: 1, group: "block", editable: true};
settingsOpen = true;
settingsData = {settings: [row]};
openKeypad(row, 1);
const box = $("settings-dialog-box");
const input = box.children.find(el => el.tagName === "INPUT");
assert.ok(input, "settings value must be a real input");
assert.equal(document.activeElement, input);
input.value = "2.5";
input.listeners.keydown({key: "Enter", preventDefault() {}});
assert.equal(settingsPending[row.name], 2.5);
openKeypad(row, 1);
const next = box.children.find(el => el.tagName === "INPUT");
const pad = box.children.find(el => el.className === "keypad");
next.value = "";
pad.children.find(el => el.textContent === "7").listeners.click();
assert.equal(next.value, "7", "touch pad must share the typed value");
let commands = [];
command = (name, ...args) => { commands.push([name, ...args]); return Promise.resolve(); };
const key = (k, target = {tagName: "BODY"}, extra = {}) => {
  const e = {key: k, target, preventDefault() {this.defaultPrevented = true;}, ...extra};
  for (const fn of document.listeners.keydown) fn(e);
};
key("9"); key("Enter");
assert.deepEqual(commands, [], "settings typing must never dispatch scans");
settingsOpen = false;
key("x", undefined, {ctrlKey: true});
for (const c of "12080_51137181_01_HE") key(c);
key("Enter");
assert.deepEqual(commands, [["scan_qr", "12080_51137181_01_HE"]]);
commands = [];
key(" ", {tagName: "BUTTON"}); key("Enter", {tagName: "BUTTON"});
assert.deepEqual(commands, [], "Space activation must not turn into a scan");
const entry = {variant: "idle", buttons: [{label: "START", action: "engage"}]};
renderButtons(entry, {});
const start = $("idle-top").children[0];
renderButtons(entry, {});
assert.equal($("idle-top").children[0], start, "poll must preserve focused button");
'''
    result = subprocess.run([node, "-"], input=harness + script + checks,
                            text=True, capture_output=True, timeout=15)
    assert result.returncode == 0, result.stdout + result.stderr


def test_snap_keyboard_activation_and_multiline_notes():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js required")
    html = (Path(__file__).resolve().parents[1]
            / "code/kiosk/static/snap.html").read_text(encoding="utf-8")
    handler = html[html.index('  document.addEventListener("keydown"'):]
    handler = handler[:handler.index('  $("snap-btn").addEventListener')]
    harness = r'''
const assert = require("node:assert/strict");
let onKey, captures = 0, burst = "", lastKeyAt = 0;
const SCAN_GAP_MS = 30, SCAN_MIN_CHARS = 4;
const document = {addEventListener(_, fn) {onKey = fn;}};
const performance = {now: () => 1000};
const snap = () => captures++;
const focusNote = () => {};
const stripScan = () => {};
'''
    checks = r'''
const press = (tagName, extra = {}) => onKey({key: "Enter", target: {tagName},
  preventDefault() {}, ...extra});press("BUTTON"); press("A"); press("SELECT");
press("INPUT", {target: {tagName: "INPUT", type: "checkbox"}});
press("TEXTAREA", {shiftKey: true});
assert.equal(captures, 0);
press("TEXTAREA");
assert.equal(captures, 1);
press("TEXTAREA", {repeat: true});
assert.equal(captures, 1);
'''
    result = subprocess.run([node, "-"], input=harness + handler + checks,
                            text=True, capture_output=True, timeout=15)
    assert result.returncode == 0, result.stdout + result.stderr


def test_snap_angle_selection_persistence_and_payload():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js required")
    html = (Path(__file__).resolve().parents[1]
            / "code/kiosk/static/snap.html").read_text(encoding="utf-8")
    script = re.search(r"<script>(.*?)</script>", html, re.S).group(1)
    harness = r'''
const assert = require("node:assert/strict");
const elements = new Map();
const saved = new Map([["snapCameraAngle", "12.5"], ["snapAngle", "45"]]);
const localStorage = {getItem: k => saved.get(k) ?? null,
                      setItem: (k, v) => saved.set(k, v)};
const document = {
  getElementById(id) {
    if (!elements.has(id)) elements.set(id, {
      value: "", checked: false, listeners: {},
      options: ["", "8", "15", "25", "full"].map(value => ({value})),
      addEventListener(k, fn) { this.listeners[k] = fn; },
      replaceChildren() {}, focus() {},
    });
    return elements.get(id);
  },
  addEventListener() {}, createElement: () => ({}),
};
const setInterval = () => {};
const requests = [];
const fetch = async (_, opts) => {
  requests.push(JSON.parse(opts.body));
  return {json: async () => ({ok: true, result: "Saved"})};
};
'''
    checks = r'''
(async () => {
  assert.equal($("camera-angle").value, "12.5");
  $("camera-angle").value = "17.5";
  $("camera-angle").listeners.input({target: $("camera-angle")});
  assert.equal(saved.get("snapCameraAngle"), "17.5");
  assert.equal($("light-angle").value, "", "old unsupported angles reset to blank");
  $("light-angle").value = "full";
  $("light-angle").listeners.change({target: $("light-angle")});
  assert.equal(saved.get("snapAngle"), "full");
  $("block-id").value = "123";
  $("tissue").value = "lung";
  $("note").value = "my note";
  await snap();
  assert.deepEqual(requests[0], {name: "snap_lit", args: ["led", "snap_angles", "123", "lung", "full", "17.5", "my note"]});
  $("capture-light").value = "neutral";
  $("capture-light").listeners.change({target: $("capture-light")});
  assert.equal(saved.get("snapLight"), "neutral");
  assert.equal($("camera-angle").value, "17.5");
  assert.equal($("light-angle").value, "full");
  assert.equal($("note").value, "");
  $("deskew-toggle").checked = true;
  $("camera-angle").value = "";
  await snap();
  assert.deepEqual(requests[1], {name: "snap_lit", args: ["neutral", "deskew_angles", "", "lung", "full", "", ""]});
  await snap(true);
  assert.equal(requests.length, 2, "checkerboard requires a camera angle");
  $("camera-angle").value = "45";
  $("block-id").value = "keep-block";
  $("note").value = "keep-note";
  await $("checkerboard-btn").listeners.click();
  assert.deepEqual(requests[2], {name: "snap_lit", args: ["neutral", "checkerboard", "45"]});
  assert.equal($("block-id").value, "keep-block");
  assert.equal($("note").value, "keep-note");
  assert.equal($("checkerboard-btn").disabled, false);
  $("capture-light").value = "current";
  await snap();
  assert.equal(requests[3].name, "deskew_angles");
})().catch(err => { console.error(err); process.exitCode = 1; });
'''
    result = subprocess.run([node, "-"], input=harness + script + checks,
                            text=True, capture_output=True, timeout=15)
    assert result.returncode == 0, result.stdout + result.stderr
