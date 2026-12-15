import tempfile
import unittest
from pathlib import Path

from models import DRAFTS, TARGETS, resolve


class ShowcaseWeights(unittest.TestCase):
    def test_community_model_must_never_substitute_for_showcase(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            community = root / "community"
            community.mkdir()
            (community / "Qwen4-35B-A3B-OBLITERATED-Q4_K_M-00001-of-00003.gguf").touch()
            first, second = TARGETS["qwen"]
            draft = DRAFTS["qwen"]
            sizes = {first: 1, second: 1, draft: 1}
            with self.assertRaisesRegex(ValueError, first):
                resolve(root, "qwen", sizes, False)
            target = root / "target"
            target.mkdir()
            (target / first).write_bytes(b"x")
            with self.assertRaisesRegex(ValueError, second):
                resolve(root, "qwen", sizes, False)
            (target / second).write_bytes(b"x")
            (community / draft).write_bytes(b"x")
            self.assertEqual(
                resolve(root, "qwen", sizes, True),
                [target / first, target / second, community / draft],
            )
            (target / second).write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "unexpected size"):
                resolve(root, "qwen", sizes, False)
            (community / first).write_bytes(b"x")
            with self.assertRaisesRegex(ValueError, "found 2"):
                resolve(root, "qwen", sizes, False)
