"""Local HTTP fixtures for bench_agent_ttft. Run with unittest discovery."""

import argparse
import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

import bench_agent_ttft as bench


class Handler(BaseHTTPRequestHandler):
    fault = None

    def log_message(self, *args):
        pass

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"build_info":"mock"}')

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(200)
        self.end_headers()
        if self.path == "/apply-template":
            self.server.messages.append(body["messages"])
            rows = sum(m["content"].count("def f_") for m in body["messages"])
            self.wfile.write(
                json.dumps(
                    {"tokens": [1] * (rows * 12 + len(body["messages"]))}
                ).encode()
            )
            return
        if self.path.startswith("/slots/"):
            self.wfile.write(b'{"n_saved":10,"n_restored":10}')
            return
        self.server.requests.append(body)

        def emit(frame):
            self.wfile.write(b"data: " + json.dumps(frame).encode() + b"\n\n")

        if self.fault == "error":
            emit({"error": "bad prompt"})
            return
        if self.fault == "unicode":
            # Simulate llama.cpp v1.2.0 omitting intermediate byte-fallback token IDs
            # for a 3-token multi-byte UTF-8 character while emitting 1 frame and final stop.
            emit({"content": "—", "tokens": [999]})
            timings = {
                "cache_n": 0,
                "prompt_per_second": 55,
                "predicted_per_second": 11,
                "predicted_n": 3,
            }
            emit(
                {
                    "stop": True,
                    "content": "",
                    "tokens": [],
                    "tokens_evaluated": len(body["prompt"]),
                    "timings": timings,
                }
            )
            return
        oxe = body.get("exactness", False)
        emit({"content": ""})
        if self.fault != "empty":
            emit({"content": "ok", "tokens": [] if oxe else [8]})
        if self.fault == "partial":
            return
        timings = {
            "cache_n": 0,
            "prompt_per_second": 55,
            "predicted_per_second": 11,
            "predicted_n": 1,
        }
        if oxe and self.fault != "receipt":
            timings.update(exactness_sha256="a" * 64, exactness_tokens=1)
        emit(
            {
                "stop": True,
                "content": "",
                "tokens": [7] if oxe and self.fault != "ids" else [],
                "tokens_evaluated": len(body["prompt"]),
                "timings": timings,
            }
        )


class TestAgent(unittest.TestCase):
    def setUp(self):
        server = self.http = HTTPServer(("127.0.0.1", 0), Handler)
        server.requests, server.messages = [], []
        self.url = "http://127.0.0.1:" + str(server.server_port)
        thread = threading.Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)

    def test_content_clock(self):
        with patch.object(bench, "time") as clock:
            clock.monotonic.side_effect = [1, 1.025, 1.125, 1.375, 1.5]
            result = bench.measure(self.url, [1], 1, True)
        self.assertEqual((result["ttft_ms"], result["wall_ms"]), (125, 500))
        self.assertEqual(result["output_sha256"], bench.digest(b"ok"))

    def test_invalid_streams(self):
        for fault in ("error", "empty", "partial", "ids", "receipt"):
            with (
                self.subTest(fault=fault),
                patch.object(Handler, "fault", fault),
                self.assertRaises(ValueError),
            ):
                bench.measure(self.url, [1], 1, True)

    def test_process_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            executable = Path(tmp) / "server"
            executable.write_text(f"""#!{sys.executable}
import sys
sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})
from test_bench_agent_ttft import Handler, HTTPServer
server = HTTPServer(('127.0.0.1', int(sys.argv[sys.argv.index('--port')+1])), Handler)
server.messages, server.requests = [], []
server.serve_forever()
""")
            executable.chmod(0o700)
            args = argparse.Namespace(
                output=Path(tmp) / "results",
                cache_dir=tmp,
                model=executable,
                oxe=str(executable),
                llama=str(executable),
                tokens=1,
                exactness=False,
            )
            rows = bench.run(args)
            self.assertEqual(len({r["pid"] for r in rows}), 8)
            self.assertTrue(
                all(
                    r["id_match"]
                    and r["peak_rss_mib"] > 0
                    and r["build_info"] == "mock"
                    for r in rows
                )
            )

    def test_scoreboard(self):
        starts = []

        @contextlib.contextmanager
        def mock_server(args, engine, directory):
            starts.append((engine, directory))
            yield (
                self.url,
                argparse.Namespace(pid=os.getpid(), args=[engine], peak_mib=123),
            )

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(bench, "server", mock_server),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            stem = Path(tmp) / "scores"
            args = argparse.Namespace(
                output=stem,
                cache_dir=tmp,
                model=Path(__file__),
                oxe=__file__,
                llama=__file__,
                tokens=1,
                exactness=True,
            )
            bench.report(args)
            rows = json.loads(stem.with_suffix(".json").read_text())["rows"]
            table = stem.with_suffix(".md").read_text()
        self.assertEqual(len(starts), 8)
        self.assertEqual(starts[::2], starts[1::2])
        self.assertEqual(len(set(starts)), 4)
        self.assertEqual(len(rows), 16)
        self.assertIn("16384 | restart | llama", table)
        self.assertTrue(all(r["text_match"] and not r["id_match"] for r in rows))
        self.assertEqual(rows[0]["timings"]["exactness_sha256"], "a" * 64)
        self.assertGreater(rows[7]["slot_restore_ms"], 0)
        for offset in (0, 8):
            requests = self.http.requests[offset : offset + 8]
            for a, b in zip(requests[:4], requests[4:]):
                self.assertTrue(a.pop("exactness"))
                self.assertEqual(a, b)
                self.assertEqual(a["temperature"], 0)
        cold, append, edit, restart = self.http.messages[-4:]
        self.assertEqual(append[: len(cold)], cold)
        self.assertEqual(append[:3], edit[:3])
        self.assertIn("return x -", edit[3]["content"])
        self.assertEqual(restart[: len(edit)], edit)

    def test_llama_multibyte_unicode_stream(self):
        with patch.object(Handler, "fault", "unicode"):
            llama_row = bench.measure(
                self.url, [1], 8, False, require_complete_ids=False
            )
            with self.assertRaises(ValueError):
                bench.measure(self.url, [1], 8, False, require_complete_ids=True)
        self.assertFalse(llama_row["token_ids_complete"])
        self.assertEqual(llama_row["token_ids"], [999])
        self.assertEqual(llama_row["timings"]["predicted_n"], 3)
        self.assertEqual(llama_row["output_sha256"], bench.digest("—".encode()))
