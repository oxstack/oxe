"""Exercise the workspace attention implementation without changing its dependencies."""
import json
import os
from pathlib import Path
import subprocess
import tempfile


def main():
    probe = Path(__file__).resolve().with_name("gqa_probe.rs")
    build = subprocess.run(
        ["cargo", "build", "--locked", "--release", "-p", "oxn", "--message-format=json"],
        cwd=probe.parents[3], stdout=subprocess.PIPE, text=True, check=True,
    )
    libs = {}
    for line in build.stdout.splitlines():
        message = json.loads(line)
        for file in message.get("filenames", []):
            if file.endswith(".rlib"):
                libs[message["target"]["name"]] = Path(file)
    with tempfile.TemporaryDirectory() as directory:
        binary = Path(directory) / "gqa_probe"
        command = ["rustc", "--edition=2021", "-O", "-C", "panic=abort", "-C", "lto=thin", str(probe), "-o", str(binary)]
        for path in sorted({file.parent for file in libs.values()}):
            command.append(f"-Ldependency={path}")
        for name in ("oxn", "sched", "libc"):
            command.extend(["--extern", f"{name}={libs[name]}"])
        subprocess.run(command, check=True)
        subprocess.run([binary], check=True, env=dict(os.environ, OXE_VK_ATTN="1", OXE_VK_ATTN_F16="1"))


if __name__ == "__main__":
    main()
