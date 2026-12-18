"""Offline black-box tests. All service and attestation commands are fixtures."""
import hashlib
import io
import json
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
DEV = ("dev", "dev-saved", "dev-rollback", "dev-check", "dev-check-env", "dev-attest", "dev-no-gh")
NO_GH = ("no-gh", "required-no-gh", "dev-no-gh")
# On macOS even the offline mirror flag cannot authorize unsigned scripts.
ATTESTED = ("verified", "dev", "dev-saved", "dev-rollback")
if not LINUX:
    ATTESTED += ("escape", "link", "version", "late", "install", "symlinks", "symlink-rollback", "rollback")
MANAGED = ("symlinks", "symlink-rollback", *DEV)
FILES = ["bin/oxe", "bin/oxe-server"]
if LINUX:
    FILES.append("lib/oxe/dsp/liboxn_skel_v73.so")


def release(case, version):
    file_version = version.replace("+", ".")
    stem = f"oxe-v{file_version}-{'linux' if LINUX else 'darwin'}-aarch64"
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
    root = "/download/dev" if case in DEV else f"/download/v{version}"
    routes = {
        "/latest": f'{{"tag_name":"v{version}"}}'.encode(),
        f"{root}/SHA256SUMS": f"{digest}  {stem}.tar.gz\n".encode(),
        f"{root}/{stem}.tar.gz": data if case != "checksum" else data[:-4],
        "/_local/status": b'{"active_requests":0}',
    }
    if case in DEV:
        del routes["/latest"]
        routes["/tags/dev"] = json.dumps({
            "tag_name": "dev", "assets": [{"name": f"{stem}.tar.gz"}]
        }).encode()
    if case in ("attest", *NO_GH, *ATTESTED, *DEV):
        routes[f"{root}/oxe-v{file_version}.provenance.jsonl"] = b"{}"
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
            code = 503 if self.server.case in ("rollback", "symlink-rollback", "dev-rollback") else 200
        self.send_response(code)
        self.end_headers()
        self.wfile.write(data or b"{}")


def exercise(server, prefix, case, *args, error=None):
    server.case = case
    managed = case in MANAGED
    version = "0.7.1" if managed else "99.1.2"
    if case in DEV:
        version = "99.1.3-dev.42+1a2b3c4"
    installed = case in ("install", "symlinks", "verified", "dev", "dev-saved")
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
    channel = prefix / "oxe/update-channel"
    legacy = prefix / "lib/oxe/update-channel"
    if case in DEV:
        legacy.write_text("dev\n" if case == "dev-saved" else "stable\n")
    if case == "stable-equal":
        channel.write_text("dev\n")
        server.routes["/latest"] = json.dumps({"tag_name": f"v{VERSION}"}).encode()
    config = prefix / "oxe/models.toml"
    original = f'listen = "{address}"\n'
    if case in ("rollback", "dev-rollback"):
        original += """default_model='chat:turbo'
[models.chat]
mode='fast'
model='/srv/weights.gguf'
arguments=['--engine', 'stub']
context_window=4096
max_output=64
[models.chat.allocation_budget]
kv_bytes_per_position=1
scratch_bytes=1
mtp_state_bytes=0
margin_bytes=1
"""
    config.write_text(original)
    for name in ("gh", "systemctl", "launchctl"):
        if name == "gh" and case in NO_GH:
            continue
        cmd = prefix / "commands" / name
        cmd.write_text('#!/bin/sh\necho "$*" >> "$HOME/log"\n' +
                       ("exit 1\n" if name == "gh" and case not in ATTESTED else "exit 0\n"))
        cmd.chmod(0o755)
    env = dict(os.environ, HOME=str(prefix), XDG_CONFIG_HOME=str(prefix),
               PATH=f"{prefix}/commands:{os.environ['PATH']}", no_proxy="*", NO_PROXY="*")
    env.pop("OXE_UPDATE_CHANNEL", None)
    if case == "stable-equal":
        env["OXE_UPDATE_CHANNEL"] = "dev"
    if case == "dev-check-env":
        env["OXE_UPDATE_CHANNEL"] = "dev"
    if managed and case not in DEV and tuple(map(int, VERSION.split("."))) >= (0, 7, 1):
        args = (*args, "--force")
    if case in NO_GH:
        (prefix / "commands/curl").symlink_to(shutil.which("curl"))
        env["PATH"] = str(prefix / "commands")
    out = subprocess.run([CLI, "update", "--prefix", prefix, "--base-url", f"http://{address}", *args],
                         capture_output=True, text=True, timeout=40, env=env)
    assert (out.returncode == 0) == (error is None), (case, out)
    if error:
        assert error in out.stderr, out
    if case in ("dev-attest", "dev-check", "missing", "idle-missing", "required", *NO_GH, "attest", "checksum"):
        assert not (prefix / "executed").exists(), case
    if case == "verified":
        assert len((prefix / "executed").read_text().splitlines()) == 2
    if case in DEV:
        assert legacy.read_text() == ("dev\n" if case == "dev-saved" else "stable\n")
        if case == "dev":
            assert channel.read_text() == "dev\n"
        else:
            assert not channel.exists()
    if case == "stable-equal":
        assert channel.read_text() == "stable\n"
    dest = prefix / "lib/oxe" / ("v" + version.replace("+", "."))
    assert not list(prefix.glob(".oxe-update-*"))
    assert config.read_text() == original
    for path in FILES:
        old = prefix / path
        if managed and path.startswith("bin/"):
            target = dest if installed else versioned
            assert old.readlink() == target / old.name
        elif not managed:
            assert not old.is_symlink()
        if managed and installed and path.startswith("lib/"):
            assert (dest / "dsp" / old.name).read_bytes() == old.read_bytes()
        if installed:
            assert version in old.read_text()
            assert old.stat().st_mode & 0o777 == 0o755
            old = prefix / (path + ".prev")
        if managed and installed and path.startswith("bin/"):
            assert old.readlink() == versioned / Path(path).name
        assert old.read_text() == f"old {path}", (case, path)
    log = (prefix / "log").read_text() if (prefix / "log").exists() else ""
    assert log.count("restart" if LINUX else "kickstart") == {
        "dev-rollback": 2, "rollback": 2, "symlink-rollback": 2, "install": 1}.get(case, 0), (case, log)
    if case in DEV and case not in ("dev-check", "dev-check-env", "dev-no-gh"):
        assert "--signer-workflow oxstack/oxe/.github/workflows/dev-build.yml" in log
        assert "--bundle oxe-v99.1.3-dev.42.1a2b3c4.provenance.jsonl" in log
    if case in ("attest", "verified"):
        assert "attestation verify" in log
    if case == "install":
        assert subprocess.check_output([prefix / "bin/oxe", "--version"]) == b"oxe 99.1.2\n"


with HTTPServer(("127.0.0.1", 0), Handler) as server:
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def check(case, *args, **kwargs):
        with tempfile.TemporaryDirectory() as directory:
            exercise(server, Path(directory), case, *args, **kwargs)

    if not LINUX:
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            exe = home / "OXE Arcade.app/Contents/MacOS/oxe"
            exe.parent.mkdir(parents=True)
            shutil.copy2(CLI, exe)
            link = home / ".local/bin/oxe"
            link.parent.mkdir(parents=True)
            link.symlink_to(exe)
            args = [link, "update", "--version", "v99.1.2", "--prefix", link.parent.parent]
            for flag in ("--check", "--force"):
                out = subprocess.run([*args, flag], capture_output=True, text=True, timeout=10)
                assert (out.returncode == 0) == (flag == "--check"), out
                assert "Install & Restart" in out.stderr, out
                assert link.readlink() == exe
                assert not list(link.parent.parent.glob(".oxe-update-*"))

    check("check", "--check")
    check("stable-equal", "--channel", "stable", "--no-restart")
    check("dev-check-env", "--check")
    check("dev-check", "--channel", "dev", "--check")
    check("dev", "--channel", "dev", "--no-restart")
    check("dev-saved", "--if-idle", "--no-restart")
    check("dev-attest", "--channel", "dev", error="gh attestation")
    check("dev-rollback", "--channel", "dev", "--if-idle", error="rolled back")
    check("invalid", "--channel", "nightly", error="expected channel")
    check("equal", "--version", f"v{VERSION}")
    check("downgrade", "--version", "v0.0.1", error="downgrade requires")
    check("forced", "--version", "v0.0.1", "--force", error="download SHA256SUMS")
    opt_out = "--allow-unverified-provenance"
    check("missing", error="provenance missing")
    check("idle-missing", "--if-idle", error="provenance missing")
    check("no-gh", error="gh unavailable" if LINUX else "Developer ID signed install")
    check("required-no-gh", "--require-attestation", error="gh unavailable")
    check("dev-no-gh", "--channel", "dev", opt_out, error="gh unavailable")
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
