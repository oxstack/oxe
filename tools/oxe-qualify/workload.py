"""Local CPU fixture, finite iterations or continuous until TERM."""
import hashlib
import signal
import sys

signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
block = bytes(65536)
remaining = int(sys.argv[1]) if len(sys.argv) > 1 else -1
while remaining:
    hashlib.sha256(block).digest()
    remaining -= 1
