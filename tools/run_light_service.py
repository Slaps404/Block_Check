"""Run the slide Pi's light switch so the PC can capture slides with the webcam."""
from pathlib import Path
import argparse
import signal
import sys
import threading

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT / "code", ROOT / "code" / "capture"):
    sys.path.insert(0, str(directory))

from constants import ILLUMINATION_GPIO_PIN  # noqa: E402
from light_service import (  # noqa: E402
    LIGHT_SAFETY_TIMEOUT_S,
    LIGHT_SERVICE_PORT,
    LightService,
    serve_light,
)
from transport.http_guard import is_loopback  # noqa: E402


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind", default="127.0.0.1", metavar="IP",
                        help="Loopback only; the PC connects through SSH. Default: %(default)s")
    parser.add_argument("--port", type=int, default=LIGHT_SERVICE_PORT,
                        help="Default: %(default)s")
    parser.add_argument("--pin", type=int, default=ILLUMINATION_GPIO_PIN, metavar="BCM",
                        help="Slide light MOSFET pin. Default: %(default)s (physical pin 11)")
    parser.add_argument("--timeout", type=float, default=LIGHT_SAFETY_TIMEOUT_S,
                        help="Auto-off after this many seconds without a refresh. "
                        "Default: %(default)s")
    return parser


def main(argv=None, *, light_factory=None, wait=None) -> int:
    args = build_arg_parser().parse_args(argv)
    if not is_loopback(args.bind):
        print("Refusing a network address; use 127.0.0.1 and an SSH tunnel.", file=sys.stderr)
        return 2
    if light_factory is None:
        from illumination import GpiozeroPwmOutput

        light_factory = GpiozeroPwmOutput
    stop = threading.Event()
    if wait is None:
        for name in ("SIGHUP", "SIGTERM"):
            if hasattr(signal, name):
                signal.signal(getattr(signal, name), lambda *_: stop.set())
    service = LightService(light_factory(args.pin), safety_timeout_s=args.timeout)
    httpd = None
    try:
        httpd = serve_light(service, args.bind, args.port, expiry_interval_s=0.1)
        print(f"Slide light BCM {args.pin} at http://{args.bind}:{httpd.server_address[1]} "
              f"(auto-off after {args.timeout:g}s); Ctrl+C to stop")
        (wait or stop.wait)()
    except KeyboardInterrupt:
        pass
    finally:
        service.off()
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()
        service.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
