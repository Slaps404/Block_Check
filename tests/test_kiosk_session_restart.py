"""A completed kiosk session can start another run without a process restart."""
from pathlib import Path
import shutil
import subprocess

import pytest

from capture_session import CaptureState
from kiosk.relay import KioskRelay
from kiosk.router import select_screen
from session.workflow import LoopbackCaptureReceiver
from session.session_mode import SessionMode
from test_pi_session import _build_workflow, _new_session, _runtime


@pytest.mark.parametrize("mode", ["normal", "open_retrieval", "hybrid", "hybrid_shadow"])
def test_restart_finalized_session_over_real_receiver(tmp_path, mode):
    store, session = _new_session(tmp_path, session_mode=mode)
    try:
        with LoopbackCaptureReceiver(store) as receiver:
            workflow = _build_workflow(tmp_path, store, session, receiver.url)
            workflow.session_mode = SessionMode(mode)
            flags = {} if mode == "normal" else {mode: True}
            runtime = _runtime(workflow, **flags)
            relay = KioskRelay(runtime)
            runtime.confirm_empty()
            store.begin_block_drain(session.number)
            store.try_enter_slides(session.number)
            assert runtime.end_session(confirm=True).phase == "finalized"
            relay.command("start_session")
            new = runtime.workflow
            assert new.session.number != session.number
            assert new.session.session_mode == mode
            assert new.snapshot().phase == "blocks"
            assert store.snapshot(session).phase == "finalized"
            assert runtime.capture_session.state is CaptureState.AWAITING_BASELINE_CONFIRMATION
            with pytest.raises(RuntimeError, match="no block baseline"):
                new.baseline_for("block")
            assert runtime.work_order_open is False
            assert runtime.has_work_orders is False
            # Duplicate requests must keep the same newly attached session.
            relay.command("start_session")
            assert runtime.workflow is new
            runtime.confirm_empty()
            assert runtime.capture_session.state is CaptureState.WAITING_FOR_SCAN
    finally:
        store.wait_for_jobs()


@pytest.mark.parametrize("mode", ["normal", "open_retrieval", "hybrid", "hybrid_shadow"])
def test_finalized_routing_precedes_old_work_order_state(mode):
    state = dict(session_present=True, phase="finalized", mode=mode,
                 open_retrieval=mode == "open_retrieval", work_order_open=False,
                 has_work_orders=True, view_results_guard=True,
                 results_ready_work_orders=[1])
    assert select_screen(dict(state, engaged=True)) == "21"
    assert select_screen(dict(state, engaged=False)) == "01"


def test_profile_restart_keeps_previous_motion_curve(tmp_path):
    store, session = _new_session(tmp_path)
    with LoopbackCaptureReceiver(store) as receiver:
        runtime = _runtime(_build_workflow(tmp_path, store, session, receiver.url),
                           profile=True)
        try:
            runtime.confirm_empty()
            runtime.finish_blocks()
            assert runtime.end_session(confirm=True).phase == "finalized"
            old_path = runtime.motion_curve_path
            old_curve = old_path.read_bytes()
            runtime.start_session()
            assert runtime.motion_curve_path != old_path
            assert old_path.read_bytes() == old_curve
            runtime.motion_curve_writer.flush()
        finally:
            runtime.close()


def test_start_button_waits_for_success_and_clears_old_guards():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js required")
    html = (Path(__file__).resolve().parents[1]
            / "code/kiosk/static/index.html").read_text(encoding="utf-8")
    handler = html[html.index("  function onButton("):html.index("  function setFlag(")]
    commands = html[html.index("  async function command("):
                    html.index("  // Real input:")]
    harness = r'''
const assert = require('node:assert/strict');
let ui = {engaged: false, finish_slides_guard: true, view_results_guard: true};
let lastStateSnapshot = {phase: 'finalized'};
let dispatchLocked = false, refreshes = 0, requests = 0, allow = false;
function refresh() { refreshes++; }
function setFlag(name, value) { ui[name] = value; }
async function fetch(url, options) {
  requests++;
  assert.equal(JSON.parse(options.body).name, 'start_session');
  assert.equal(ui.engaged, false, 'must wait for server acknowledgement');
  return {ok: true, json: async () => ({ok: allow})};
}
'''
    checks = r'''
(async () => {
  const button = {disabled: false};
  onButton({action: 'engage'}, button);
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(ui.engaged, false, 'failed start must stay at startup');
  assert.equal(button.disabled, false);
  allow = true;
  onButton({action: 'engage'}, button);
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(ui, {engaged: true, finish_slides_guard: false, view_results_guard: false});
  assert.equal(requests, 2);
  assert.equal(refreshes, 2);
  lastStateSnapshot = {phase: 'blocks'};
  onButton({action: 'engage'}, button);
  assert.equal(requests, 2, 'an attached active session only needs engagement');
})().catch(error => { console.error(error); process.exitCode = 1; });
'''
    result = subprocess.run([node, "-e", harness + handler + commands + checks],
                            capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
