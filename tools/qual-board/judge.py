"""Run only on a disposable judge machine. No model files mounted in the sandbox."""

import re
import signal
import subprocess as sp
import tempfile
from pathlib import Path

ROOT = sp.check_output(["rustc", "--print", "sysroot"], text=True).strip()


def run(d, args, inp=b"", build=False):
    cmd = [
        "prlimit",
        "--as=1610612736",
        "--cpu=" + ("25:26" if build else "3:4"),
        "--fsize=" + str(16777216 if build else 4194304),
        "--nofile=128",
        "--",
        "bwrap",
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--clearenv",
        "--ro-bind",
        "/usr",
        "/usr",
        "--dev",
        "/dev",
        "--proc",
        "/proc",
        "--size",
        "268435456",
        "--tmpfs",
        "/tmp",
        "--setenv",
        "PATH",
        "/usr/bin",
        "--setenv",
        "HOME",
        "/tmp",
    ]
    for s in ("lib", "lib64", "bin"):
        if Path("/" + s).exists():
            cmd += ["--ro-bind", "/" + s, "/" + s]
    if build:
        cmd += ["--ro-bind", ROOT, "/rust", "--bind", d, "/work"]
    else:
        cmd += ["--ro-bind", d + "/main", "/main"]
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        try:
            r = sp.run(
                cmd + ["/usr/bin/prlimit", "--nproc=64", "--"] + args,
                input=inp,
                check=False,
                stdout=out,
                stderr=err,
                timeout=35 if build else 5,
            )
        except sp.TimeoutExpired:
            return "timeout", b""
        out.seek(0)
        err.seek(0)
        e = err.read(65536)
        if e.startswith(b"bwrap:"):
            raise RuntimeError(e[:400])
        if r.returncode:
            if r.returncode in (-signal.SIGXCPU, 128 + signal.SIGXCPU):
                return "timeout", b""
            why = (
                "borrow"
                if re.search(rb"E0(499|502|382|597|507|515)", e)
                else (
                    "overflow"
                    if b"overflow" in e
                    else "compile"
                    if build
                    else "runtime"
                )
            )
            return why, b""
        return "ok", out.read()


def judge(src, cases):
    if len(src) > 150000:
        return "length"
    with tempfile.TemporaryDirectory() as d:
        Path(d, "main.rs").write_text(
            src
            + """
#[test]
fn qualification_case() {
    println!("__START_OUTPUT__");
    main();
    println!("__END_OUTPUT__");
}
"""
        )
        reason, _ = run(
            d,
            [
                "/rust/bin/rustc",
                "--test",
                "--edition=2021",
                "-Copt-level=2",
                "-Coverflow-checks=yes",
                "/work/main.rs",
                "-o",
                "/work/main",
            ],
            build=True,
        )
        if reason != "ok":
            return reason
        binary = Path(d, "main")
        if binary.is_symlink() or not binary.is_file():
            return "compile"
        if not cases:
            raise ValueError("empty cases")
        for inp, expected in cases:
            reason, out = run(
                d,
                ["/main", "--exact", "qualification_case", "--nocapture"],
                inp.encode(),
            )
            if reason != "ok":
                return reason
            _, start, body = out.partition(b"__START_OUTPUT__\n")
            out, end, _ = body.partition(b"__END_OUTPUT__")
            if not start or not end or out.split() != expected.encode().split():
                return "wrong"
        return "ok"
