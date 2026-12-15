"""Offline black-box tests. All service and attestation commands are fixtures."""
import hashlib
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

CLI, VERSION = sys.argv[1:]
LINUX = sys.platform == "linux"
MANAGED = ("symlinks", "symlink-rollback")
FILES = ["bin/oxe", "bin/oxe-server"]
if LINUX:
    FILES.append("lib/oxe/dsp/liboxn_skel_v73.so")


def release(case, version):
    stem = f"oxe-v{version}-{'linux' if LINUX else 'darwin'}-aarch64"
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as archive:
        for path in FILES:
            data = f'#!/bin/sh\necho "$0" >> "$HOME/executed"\n[ "$1" = --version ] || exit 1\necho "{Path(path).name} {version}"\n'
            if case == "version" and path == "bin/oxe-server":
                data += "exit 1\n"
            entry = tarfile.TarInfo(f"{stem}/usr/{path}")
            entry.size = len(data)
            archive.addfile(entry, io.BytesIO(data.encode()))
        if case in ("link", "escape"):
            entry = tarfile.TarInfo(f"{stem}/../../escape")
            if case == "link":
                entry.name = f"{stem}/usr/bin/other"
                entry.type = tarfile.SYMTYPE
                entry.linkname = "../outside"
            archive.addfile(entry)
    data = stream.getvalue()
    digest = hashlib.sha256(data).hexdigest()
    root = f"/download/v{version}"
    routes = {
        "/latest": f'{{"tag_name":"v{version}"}}'.encode(),
        f"{root}/SHA256SUMS": f"{digest}  {stem}.tar.gz\n".encode(),
        f"{root}/{stem}.tar.gz": data if case != "checksum" else data[:-4],
        "/_local/status": b'{"active_requests":0}',
    }
    if case in ("attest", "no-gh", "verified"):
        routes[f"{root}/oxe-v{version}.provenance.jsonl"] = b"{}"
    if case == "busy":
        routes["/_local/status"] = b'{"active_requests":1}'
    if case == "legacy":
        del routes["/_local/status"]
    return routes


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.server.case == "late" and self.path.endswith(".tar.gz"):
            self.server.routes["/_local/status"] = b'{"active_requests":1}'
        data = self.server.routes.get(self.path)
        code = 200 if data is not None else 404
        if self.path == "/v1/models":
            code = 503 if self.server.case in ("rollback", "symlink-rollback") else 200
        self.send_response(code)
        self.end_headers()
        self.wfile.write(data or b"{}")


def exercise(server, prefix, case, *args, error=None):
    server.case = case
    managed = case in MANAGED
    version = "0.7.1" if managed else "99.1.2"
    server.routes = release(case, version)
    address = f"127.0.0.1:{server.server_port}"
    for folder in ("commands", "oxe", "bin", "lib/oxe/dsp"):
        (prefix / folder).mkdir(parents=True)
    for path in FILES:
        (prefix / path).write_text(f"old {path}")
    if managed:
        versioned = prefix / "lib/oxe/v0.7.0"
        versioned.mkdir()
        for name in ("oxe", "oxe-server"):
            live = prefix / "bin" / name
            live.rename(versioned / name)
            live.symlink_to(versioned / name)
    config = prefix / "oxe/models.toml"
    config.write_text(f'listen = "{address}"\n')
    for name in ("gh", "systemctl", "launchctl"):
        if name == "gh" and case == "no-gh":
            continue
        cmd = prefix / "commands" / name
        cmd.write_text('#!/bin/sh\necho "$*" >> "$HOME/log"\n' +
                       ("exit 1\n" if name == "gh" and case != "verified" else "exit 0\n"))
        cmd.chmod(0o755)
    env = dict(os.environ, HOME=str(prefix), XDG_CONFIG_HOME=str(prefix),
               PATH=f"{prefix}/commands:{os.environ['PATH']}", no_proxy="*", NO_PROXY="*")
    if managed and tuple(map(int, VERSION.split("."))) >= (0, 7, 1):
        args = (*args, "--force")
    if case == "no-gh":
        (prefix / "commands/curl").symlink_to(shutil.which("curl"))
        env["PATH"] = str(prefix / "commands")
    out = subprocess.run([CLI, "update", "--prefix", prefix, "--base-url", f"http://{address}", *args],
                         capture_output=True, text=True, timeout=40, env=env)
    assert (out.returncode == 0) == (error is None), (case, out)
    if error:
        assert error in out.stderr, out
    if case in ("missing", "idle-missing", "required", "no-gh", "attest", "checksum"):
        assert not (prefix / "executed").exists(), case
    if case == "verified":
        assert len((prefix / "executed").read_text().splitlines()) == 2
    assert not list(prefix.glob(".oxe-update-*"))
    assert config.read_text() == f'listen = "{address}"\n'
    for path in FILES:
        old = prefix / path
        if managed and path.startswith("bin/"):
            target = prefix / "lib/oxe/v0.7.1" if case == "symlinks" else versioned
            assert old.readlink() == target / old.name
        elif not managed:
            assert not old.is_symlink()
        if case == "symlinks" and path.startswith("lib/"):
            assert (prefix / "lib/oxe/v0.7.1/dsp" / old.name).read_bytes() == old.read_bytes()
        if case in ("install", "symlinks", "verified"):
            assert version in old.read_text()
            assert old.stat().st_mode & 0o777 == 0o755
            old = prefix / (path + ".prev")
        if case == "symlinks" and path.startswith("bin/"):
            assert old.readlink() == versioned / Path(path).name
        assert old.read_text() == f"old {path}", (case, path)
    log = (prefix / "log").read_text() if (prefix / "log").exists() else ""
    assert log.count("restart" if LINUX else "kickstart") == {
        "rollback": 2, "symlink-rollback": 2, "install": 1}.get(case, 0), (case, log)
    if case in ("attest", "verified"):
        assert "attestation verify" in log
    if case == "install":
        assert subprocess.check_output([prefix / "bin/oxe", "--version"]) == b"oxe 99.1.2\n"


with HTTPServer(("127.0.0.1", 0), Handler) as server:
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def check(case, *args, **kwargs):
        with tempfile.TemporaryDirectory() as directory:
            exercise(server, Path(directory), case, *args, **kwargs)

    check("check", "--check")
    check("equal", "--version", f"v{VERSION}")
    check("downgrade", "--version", "v0.0.1", error="downgrade requires")
    check("forced", "--version", "v0.0.1", "--force", error="download SHA256SUMS")
    opt_out = "--allow-unverified-provenance"
    check("missing", error="provenance missing")
    check("idle-missing", "--if-idle", error="provenance missing")
    check("no-gh", error="gh unavailable")
    check("verified", "--no-restart")
    check("conflict", "--require-attestation", opt_out, error="conflicts")
    check("checksum", opt_out, error="SHA256SUMS mismatch")
    check("escape", opt_out, error="unsafe archive")
    check("link", opt_out, error="archive link")
    check("version", opt_out, error="--version")
    check("attest", error="gh attestation")
    check("required", "--require-attestation", error="provenance missing")
    for case in ("busy", "late", "legacy", "install"):
        check(case, opt_out, "--if-idle")
    check("symlinks", opt_out, "--no-restart")
    check("symlink-rollback", opt_out, error="rolled back")
    check("rollback", opt_out, error="rolled back")
    server.shutdown()
