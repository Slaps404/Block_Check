"""Keep libcamera's process-wide state replaceable without restarting a session."""
from __future__ import annotations

import functools
import multiprocessing
from threading import RLock

from camera_calibration import CameraCalibrationError
from constants import CAMERA_WORKER_TIMEOUT_S, CAMERA_WORKER_CLOSE_TIMEOUT_S


def _open_camera(camera_num: int | None = None):
    from picamera2_adapter import Picamera2Adapter

    return Picamera2Adapter() if camera_num is None else Picamera2Adapter(camera_num)


def pi_camera_factory(camera_num: int):
    """Picklable factory that opens Pi camera ``camera_num`` in the worker."""
    return functools.partial(_open_camera, camera_num)


def _camera_worker(connection, factory, state):
    """Only this process imports and owns the hardware driver."""
    camera = None
    try:
        camera = factory()
        if state is not None:
            camera.restore_recovery_state(state)
        connection.send(("ok", None, camera.recovery_state(),
                         camera.block_presence_noise_floor))
        while True:
            name, args, kwargs, led_only, roles = connection.recv()
            camera.led_only_blocks = led_only
            camera.role_settings = roles
            try:
                result = getattr(camera, name)(*args, **kwargs)
            except CameraCalibrationError as exc:
                connection.send(("calibration", (exc.mode, exc.reason, exc.diagnostics),
                                 camera.recovery_state(), camera.block_presence_noise_floor))
            except Exception as exc:
                # Exception objects can retain native state or fail to pickle.
                connection.send(("error", (type(exc).__name__, str(exc) or repr(exc)),
                                 None, None))
            else:
                connection.send(("ok", result, camera.recovery_state(),
                                 camera.block_presence_noise_floor))
            if name == "close":
                camera = None
                break
    except (EOFError, BrokenPipeError):
        pass
    except Exception as exc:
        connection.send(("error", (type(exc).__name__, str(exc) or repr(exc)), None, None))
    finally:
        connection.close()
        if camera is not None:
            camera.close()


class ProcessCameraAdapter:
    """Camera API with bounded calls and a fresh driver process on reconnect."""

    def __init__(self, *, camera_factory=_open_camera):
        self._factory = camera_factory
        self._context = multiprocessing.get_context("spawn")
        self._lock = RLock()
        self._process = None
        self._connection = None
        self._state = None
        self._timeout = CAMERA_WORKER_TIMEOUT_S
        self.led_only_blocks = False
        self.role_settings = {}
        self.block_presence_noise_floor = 8.0
        self._start_worker()

    def _start_worker(self):
        connection, child = self._context.Pipe()
        self._connection = connection
        self._process = self._context.Process(
            target=_camera_worker, args=(child, self._factory, self._state), daemon=True,
        )
        try:
            self._process.start()
            child.close()
            self._receive()
        except BaseException:
            child.close()
            self._discard_worker()
            raise

    def _receive(self):
        if not self._connection.poll(self._timeout):
            raise TimeoutError(f"camera worker did not respond within {self._timeout:g}s")
        try:
            kind, result, state, noise = self._connection.recv()
        except EOFError:
            raise OSError("camera worker exited before returning a result") from None
        if kind == "error":
            error_type, message = result
            error = TimeoutError if error_type == "TimeoutError" else OSError
            raise error(f"{error_type}: {message}")
        self._state = state
        self.block_presence_noise_floor = noise
        if kind == "calibration":
            raise CameraCalibrationError(*result)
        return result

    def _call(self, name, *args, **kwargs):
        with self._lock:
            if self._connection is None:
                raise OSError("camera worker unavailable; waiting for reconnect")
            try:
                self._connection.send((name, args, kwargs, self.led_only_blocks,
                                       self.role_settings))
                return self._receive()
            except CameraCalibrationError:
                raise
            except TimeoutError:
                self._discard_worker()
                raise
            except OSError:
                self._discard_worker()
                raise

    def _discard_worker(self):
        connection, process = self._connection, self._process
        self._connection = self._process = None
        if connection is not None:
            connection.close()
        if process is not None and process.pid is not None:
            # The closed pipe ends an idle worker, which then releases the camera.
            # Killing it mid-stream can leave a C920 frozen until replugged.
            process.join(timeout=CAMERA_WORKER_CLOSE_TIMEOUT_S)
            if process.is_alive():
                process.terminate()
            process.join(timeout=CAMERA_WORKER_CLOSE_TIMEOUT_S)
            if process.is_alive():
                process.kill()
                process.join(timeout=CAMERA_WORKER_CLOSE_TIMEOUT_S)
            if process.is_alive():
                self._process = process
                raise OSError("camera worker could not exit; refusing a second camera owner")

    def restart_preview(self):
        with self._lock:
            self._discard_worker()
            self._start_worker()

    def start_preview(self, *, settings, size, fps):
        return self._call("start_preview", settings=settings, size=size, fps=fps)

    def preview_frame(self):
        return self._call("preview_frame")

    def set_preview_exposure(self, exposure_us):
        return self._call("set_preview_exposure", exposure_us)

    def set_preview_settings(self, settings):
        return self._call("set_preview_settings", settings)

    def capture_still(self, path, *, settings, size):
        return self._call("capture_still", path, settings=settings, size=size)

    def resume_preview(self):
        # Still capture in Picamera2Adapter already restores preview on success.
        pass

    def activate_mode(self, mode):
        return self._call("activate_mode", mode)

    def calibration_metadata(self):
        return self._call("calibration_metadata")

    def close(self):
        with self._lock:
            try:
                if self._connection is not None:
                    self._connection.send(("close", (), {}, self.led_only_blocks,
                                           self.role_settings))
                    self._process.join(timeout=CAMERA_WORKER_CLOSE_TIMEOUT_S)
            except (OSError, EOFError):
                pass
            finally:
                self._discard_worker()
