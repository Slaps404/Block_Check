"""Export stopped BlockCheck stations to a local archive, with integrity checks."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import os
import socket
import sqlite3
import subprocess
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED


def snapshot(roots):
    files = {}
    for label, root in roots.items():
        if root.is_file() and not root.is_symlink():
            files[label] = (root, root.stat().st_size, root.stat().st_mtime_ns)
            continue
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
                raise ValueError(f"Unexpected link: {path}")
            if path.is_file() and not path.name.endswith(("-wal", "-shm", "-journal")):
                stat = path.stat()
                files[f"{label}/{path.relative_to(root).as_posix()}"] = (
                    path, stat.st_size, stat.st_mtime_ns)
    return files


def make_private(folder):
    """Only this account, plus Windows administrators and SYSTEM, can open the folder."""
    folder.mkdir(parents=True, exist_ok=True)
    if os.name != "nt":
        folder.chmod(0o700)
        return
    user = subprocess.run(["whoami"], check=True, capture_output=True, text=True).stdout.strip()
    grants = [f"{who}:(OI)(CI)F" for who in (user, "*S-1-5-18", "*S-1-5-32-544")]
    subprocess.run(["icacls", str(folder), "/inheritance:r", "/grant:r", *grants],
                   check=True, capture_output=True)


def export(roots, destination):
    files = snapshot(roots)
    if not files:
        raise ValueError("No station files found.")
    manifest = {}
    make_private(destination.parent)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        archive = Path(temp) / "export.zip"
        with ZipFile(archive, "w", ZIP_DEFLATED, compresslevel=1) as out:
            for name, (source, _, _) in files.items():
                if source.suffix in (".sqlite3", ".sqlite", ".db"):
                    copy = Path(temp) / "snapshot.db"
                    db = sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)
                    target = sqlite3.connect(copy)
                    try:
                        db.backup(target)
                        if target.execute("PRAGMA quick_check").fetchone() != ("ok",):
                            raise ValueError(f"Database integrity check failed: {name}")
                    finally:
                        target.close()
                        db.close()
                    source = copy
                digest = hashlib.sha256()
                with source.open("rb") as src, out.open(name, "w", force_zip64=True) as dst:
                    while chunk := src.read(1024 * 1024):
                        dst.write(chunk)
                        digest.update(chunk)
                manifest[name] = digest.hexdigest()
            out.writestr("sha256.json", json.dumps(manifest, indent=2))
        if files != snapshot(roots):
            raise RuntimeError("Files changed during export. Stop the stations and retry.")
        with ZipFile(archive) as check:
            if check.testzip() is not None:
                raise ValueError("Archive failed verification")
        if destination.exists():
            raise FileExistsError(destination)
        archive.rename(destination)
    return len(files)


if __name__ == "__main__":
    base = Path(__file__).resolve().parents[1]
    roots = {"receiver": base / "outputs/live_session",
             "standalone": base / "outputs/standalone_slides",
             "station": Path.home() / "lji_pi_session",
             "camera/webcam_lock.json": Path.home() / ".ljiblockcheck/webcam_lock.json"}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest = base / "exports" / f"{socket.gethostname()}-{stamp}.zip"
    print("Stop the station and receiver first. Contains sensitive specimen data.")
    print(export(roots, dest), "files verified:", dest)
