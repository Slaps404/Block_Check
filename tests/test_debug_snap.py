"""Debug snap: POST /debug/snap + HttpCaptureClient + PiCaptureRuntime.snap."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from session.workflow import (
    FramingCalibrationStore,
    HttpCaptureClient,
    LoopbackCaptureReceiver,
    PiOutbox,
    ProcessingStore,
    SessionWorkflow,
)
from illumination import IlluminationController

from app import pi_session as run_pi_session
from capture_fakes import _FakeBacklight, _FakeOutput


STARTED_AT = datetime(2026, 7, 9, 12, 0, 0, tzinfo=timezone.utc)


class _FakeCamera:
    def __init__(self):
        self.still_calls = 0
        self.still_settings = []
        self.resume_calls = 0

    def start_preview(self, **_kwargs):
        pass

    def preview_frame(self):
        return np.full((80, 120, 3), 180, dtype=np.uint8)

    def capture_still(self, path, **kwargs):
        self.still_calls += 1
        self.still_settings.append(kwargs["settings"])
        assert cv2.imwrite(str(path), np.full((100, 120), 90, dtype=np.uint8))

    def resume_preview(self):
        self.resume_calls += 1

    def close(self):
        pass


def _illumination(**kwargs):
    kwargs.setdefault("backlight", _FakeBacklight())
    return IlluminationController(
        kwargs.pop("output", None) or _FakeOutput(),
        sleep=lambda _seconds: None,
        **kwargs,
    )


@contextmanager
def _runtime(
    tmp_path, camera, *, illumination=None, open_debug_snaps=False, **runtime_kwargs
):
    """Started PiCaptureRuntime posting snaps to <tmp>/pi_captures."""
    store = ProcessingStore(tmp_path / "processing")
    session = store.start_session(started_at=STARTED_AT)
    with LoopbackCaptureReceiver(
        store,
        debug_snap_dir=tmp_path / "pi_captures",
        open_debug_snaps=open_debug_snaps,
    ) as receiver:
        workflow = SessionWorkflow(
            session=session,
            store=store,
            outbox=PiOutbox(tmp_path / "outbox"),
            transport=HttpCaptureClient(receiver.url),
            framing_calibration=FramingCalibrationStore(
                tmp_path / "framing_calibration.json"
            ),
        )
        runtime = run_pi_session.PiCaptureRuntime(
            workflow,
            camera,
            capture_root=tmp_path / "captures",
            illumination=illumination or _illumination(),
            **runtime_kwargs,
        )
        runtime.start(background=False)
        try:
            yield runtime
        finally:
            runtime.close()


def _leftover_temp_snaps(tmp_path):
    return list((tmp_path / "captures").rglob("debug-snap-*.png"))


@pytest.mark.parametrize("led_already_on", [False, True])
def test_runtime_snap_takes_one_still_with_led_on(tmp_path, led_already_on):
    camera = _FakeCamera()
    output = _FakeOutput()
    illumination = _illumination(output=output)
    if led_already_on:
        illumination.led_on(30)

    with _runtime(tmp_path, camera, illumination=illumination) as runtime:
        message = runtime.snap()
        led_on_after_snap = output.is_on

    assert message.startswith("Saved:")
    saved = Path(message.split(":", 1)[1].strip())
    assert saved.exists()
    assert "_still_" in saved.name
    assert camera.still_calls == 1
    # Defaults the LED on, and leaves an already-on LED alone.
    assert led_on_after_snap is True
    assert _leftover_temp_snaps(tmp_path) == []


def test_kiosk_snap_quiet_saves_without_opening_but_console_snap_opens(
    tmp_path, monkeypatch
):
    from session import outbox_transport
    from session.console import dispatch

    opened = []
    monkeypatch.setattr(outbox_transport, "open_saved_image", opened.append)

    with _runtime(tmp_path, _FakeCamera(), open_debug_snaps=True) as runtime:
        quiet = dispatch(runtime, "snap_quiet", "block 123 | note")
        assert opened == []
        dispatch(runtime, "snap")

    saved = Path(quiet.split(":", 1)[1].strip())
    assert saved.with_suffix(".txt").read_text(encoding="utf-8") == "block 123 | note\n"
    assert len(opened) == 1


def _neutral():
    neutral = _FakeBacklight()
    neutral.pin = 22
    return neutral


def test_runtime_snap_3_uploads_deletes_pi_temp_and_resumes(tmp_path):
    dest = tmp_path / "pi_captures"
    camera = _FakeCamera()
    backlight = _FakeBacklight()
    neutral = _neutral()
    illumination = _illumination(backlight=backlight, neutral_oblique=neutral)

    with _runtime(tmp_path, camera, illumination=illumination) as runtime:
        message = runtime.snap_3()
        snap_backlight_value = backlight.value

    assert message.startswith("Saved backlight:")
    saved_lines = message.splitlines()
    backlight_path = Path(saved_lines[0].split(":", 1)[1].strip())
    point_led_path = Path(saved_lines[1].split(":", 1)[1].strip())
    assert backlight_path.exists()
    assert point_led_path.exists()
    assert backlight_path.parent == dest
    assert point_led_path.parent == dest
    assert camera.still_calls == 2
    assert camera.resume_calls >= 1
    # The preview backlight is the only light detection sees; a snap must hand
    # it back lit or automatic capture stays blind afterwards.
    assert snap_backlight_value == 0.5
    assert neutral.value == 0.0
    assert len(list(dest.glob("snap_*_backlight_*.png"))) == 1
    assert len(list(dest.glob("snap_*_point_led_*.png"))) == 1
    assert _leftover_temp_snaps(tmp_path) == []


def _write_deskew_config(path, source_size=(120, 100)):
    path.write_text(json.dumps({
        "homography": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        "output_size": [60, 40],
        "source_size": list(source_size),
        "px_per_mm": 50.0,
        "grid": "20x20 @ 0.8mm",
        "matched": 400,
        "expected": 400,
        "residual_px": {"median": 0.5, "p95": 1.2, "max": 2.0},
        "source_image": "board.png",
        "fitted_at": "2026-10-13T00:00:00Z",
    }))
    return path


def test_runtime_deskew_without_config_does_not_capture(tmp_path):
    camera = _FakeCamera()

    with _runtime(
        tmp_path, camera, deskew_config_path=tmp_path / "missing.json"
    ) as runtime:
        with pytest.raises(Exception, match="grid-deskew"):
            runtime.deskew()

    assert camera.still_calls == 0


def test_runtime_deskew_refuses_wrong_resolution_but_keeps_raw(tmp_path):
    camera = _FakeCamera()
    config_path = _write_deskew_config(
        tmp_path / "deskew_grid.json", source_size=(4056, 3040)
    )

    with _runtime(tmp_path, camera, deskew_config_path=config_path) as runtime:
        with pytest.raises(Exception, match="4056x3040"):
            runtime.deskew()

    assert list((tmp_path / "pi_captures").glob("snap_*_deskewed_*.png")) == []


def test_kiosk_deskew_quiet_saves_both_with_note_without_opening(
    tmp_path, monkeypatch
):
    from session import outbox_transport
    from session.console import dispatch

    opened = []
    monkeypatch.setattr(outbox_transport, "open_saved_image", opened.append)
    config_path = _write_deskew_config(tmp_path / "deskew_grid.json")

    with _runtime(
        tmp_path, _FakeCamera(), open_debug_snaps=True, deskew_config_path=config_path
    ) as runtime:
        dispatch(runtime, "deskew_quiet", "block 123")

    captures = tmp_path / "pi_captures"
    raw = list(captures.glob("snap_*_raw_*.png"))
    warped = list(captures.glob("snap_*_deskewed_*.png"))
    assert len(raw) == 1 and len(warped) == 1
    for png in raw + warped:
        assert png.with_suffix(".txt").read_text(encoding="utf-8") == "block 123\n"
    assert opened == []


def _manifest_rows(captures):
    import csv

    with (captures / "manifest.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_save_debug_snap_meta_names_file_and_appends_manifest(tmp_path):
    from session.outbox_transport import save_debug_snap

    meta = {"block_id": "123", "tissue": "lung", "light_angle": "45"}
    first = save_debug_snap(b"png", dest_dir=tmp_path, label="still", meta=meta)
    save_debug_snap(b"png", dest_dir=tmp_path, label="still", meta=meta, note="hi")

    assert "_lung_45deg_still_" in first.name
    rows = _manifest_rows(tmp_path)
    assert len(rows) == 2
    assert rows[0]["image_path"] == str(first)
    assert rows[0]["block_id"] == "123"
    assert rows[0]["tissue"] == "lung"
    assert rows[0]["light_angle"] == "45"
    assert rows[0]["variant"] == "still"
    assert rows[1]["note"] == "hi"


def test_save_debug_snap_without_meta_writes_no_manifest(tmp_path):
    from session.outbox_transport import save_debug_snap

    save_debug_snap(b"png", dest_dir=tmp_path, label="still", note="x")

    assert not (tmp_path / "manifest.csv").exists()


@pytest.mark.parametrize("command", ["snap_angles", "deskew_angles"])
@pytest.mark.parametrize("camera_angle,light_angle", [("8", "25"), ("", "full")])
def test_snap_angle_dropdown_metadata(tmp_path, command, camera_angle, light_angle):
    from session.console import dispatch

    config_path = _write_deskew_config(tmp_path / "deskew_grid.json")
    if camera_angle:
        from checkerboard_deskew import calibration_paths
        _, angle_config = calibration_paths(config_path, camera_angle)
        angle_config.parent.mkdir(parents=True)
        _write_deskew_config(angle_config)
    with _runtime(tmp_path, _FakeCamera(), deskew_config_path=config_path) as runtime:
        dispatch(runtime, command, "123", "lung", light_angle, camera_angle, "my note")

    rows = _manifest_rows(tmp_path / "pi_captures")
    assert len(rows) == (2 if command == "deskew_angles" else 1)
    assert all(row["camera_angle"] == camera_angle for row in rows)
    assert all(row["light_angle"] == light_angle for row in rows)
    assert all(row["note"] == "my note" for row in rows)
    assert all(row["lights_on"] == "led" for row in rows)


def test_snap_adds_camera_column_to_existing_manifest(tmp_path):
    import csv
    from session.outbox_transport import save_debug_snap

    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["file_name", "light_angle", "note"])
        writer.writeheader()
        writer.writerow({"file_name": "old.png", "light_angle": "15", "note": "old note"})
    save_debug_snap(b"png", dest_dir=tmp_path,
                    meta={"camera_angle": "8", "light_angle": "full"})

    old, new = _manifest_rows(tmp_path)
    assert old["file_name"] == "old.png"
    assert old["note"] == "old note"
    assert old["camera_angle"] == ""
    assert new["camera_angle"] == "8"
    assert new["light_angle"] == "full"


def test_kiosk_snap_meta_records_block_tissue_angle_and_lights(tmp_path):
    from session.console import dispatch

    with _runtime(tmp_path, _FakeCamera()) as runtime:
        dispatch(runtime, "snap_meta", "123", "lung", "45", "a", "note")

    (row,) = _manifest_rows(tmp_path / "pi_captures")
    assert row["block_id"] == "123"
    assert row["tissue"] == "lung"
    assert row["light_angle"] == "45"
    assert row["note"] == "a note"
    assert row["lights_on"] == "led"
    assert Path(row["image_path"]).exists()


def test_kiosk_deskew_meta_records_raw_and_deskewed_rows(tmp_path):
    from session.console import dispatch

    config_path = _write_deskew_config(tmp_path / "deskew_grid.json")
    with _runtime(
        tmp_path, _FakeCamera(), deskew_config_path=config_path
    ) as runtime:
        dispatch(runtime, "deskew_meta", "", "colon", "30")

    rows = _manifest_rows(tmp_path / "pi_captures")
    assert [row["variant"] for row in rows] == ["raw", "deskewed"]
    assert all(row["tissue"] == "colon" for row in rows)
    assert all("_colon_30deg_" in Path(row["image_path"]).name for row in rows)


class _CheckerboardCamera(_FakeCamera):
    def capture_still(self, path, **kwargs):
        from test_checkerboard_deskew import checkerboard_image
        self.still_calls += 1
        assert cv2.imwrite(str(path), checkerboard_image())


def test_kiosk_checkerboard_capture_and_deskew_rebuild_cache(tmp_path):
    from checkerboard_deskew import calibration_paths
    from session.console import dispatch

    base = tmp_path / 'deskew_grid.json'
    camera = _CheckerboardCamera()
    with _runtime(tmp_path, camera, deskew_config_path=base) as runtime:
        result = dispatch(runtime, 'checkerboard', '45')
        assert '45' in result
        board, features = calibration_paths(base, '45')
        assert board.exists() and features.exists()
        features.unlink()
        result = dispatch(runtime, 'deskew_angles', '123', 'lung', '25', '45', '')
        assert features.exists()
        assert 'Saved deskewed:' in result
    rows = _manifest_rows(tmp_path / 'pi_captures')
    assert [row['variant'] for row in rows] == ['checkerboard', 'raw', 'deskewed']
    assert all(row['camera_angle'] == '45' for row in rows)
    assert _leftover_temp_snaps(tmp_path) == []


def test_kiosk_deskew_missing_angle_does_not_use_global_fit_or_capture(tmp_path):
    base = _write_deskew_config(tmp_path / 'deskew_grid.json')
    camera = _FakeCamera()
    with _runtime(tmp_path, camera, deskew_config_path=base) as runtime:
        with pytest.raises(Exception, match='Capture checkerboard'):
            runtime.deskew(meta={'camera_angle': '30'})
    assert camera.still_calls == 0


def test_checkerboard_without_angle_does_not_capture(tmp_path):
    camera = _FakeCamera()
    with _runtime(tmp_path, camera) as runtime:
        with pytest.raises(Exception, match='camera angle'):
            runtime.checkerboard('')
    assert camera.still_calls == 0
