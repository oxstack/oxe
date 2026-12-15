import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from classify_changes import classify


class ClassifyChangesTests(unittest.TestCase):
    def test_push_main_runs_everything_full(self) -> None:
        self.assertEqual(
            classify("push", ["docs/lab-notes/foo.md"]),
            {
                "code": True,
                "macos": True,
                "memlat": True,
                "qwen4exp": True,
                "full_macos": True,
            },
        )

    def test_docs_only_pr_skips_builds(self) -> None:
        self.assertEqual(
            classify("pull_request", ["README.md", "docs/lab-notes/V072.md"]),
            {
                "code": False,
                "macos": False,
                "memlat": False,
                "qwen4exp": False,
                "full_macos": False,
            },
        )

    def test_environment_doc_runs_linux_code_not_macos(self) -> None:
        self.assertEqual(
            classify("pull_request", ["docs/ENVIRONMENT.md"]),
            {
                "code": True,
                "macos": False,
                "memlat": False,
                "qwen4exp": False,
                "full_macos": False,
            },
        )

    def test_snapdragon_npu_only_pr_skips_macos(self) -> None:
        self.assertEqual(
            classify(
                "pull_request",
                ["npu/oxn/dsp/oxn_skel.c", "tools/lab/snapdragon/models.py"],
            ),
            {
                "code": True,
                "macos": False,
                "memlat": False,
                "qwen4exp": False,
                "full_macos": False,
            },
        )

    def test_memlat_only_pr_runs_linux_and_memlat_not_macos(self) -> None:
        self.assertEqual(
            classify("pull_request", ["crates/memlat/src/lib.rs"]),
            {
                "code": True,
                "macos": False,
                "memlat": True,
                "qwen4exp": False,
                "full_macos": False,
            },
        )

    def test_shared_crate_pr_runs_fast_macos(self) -> None:
        self.assertEqual(
            classify("pull_request", ["crates/model/src/dflash.rs"]),
            {
                "code": True,
                "macos": True,
                "memlat": False,
                "qwen4exp": False,
                "full_macos": False,
            },
        )

    def test_qwen4exp_pr_runs_qwen4exp_macos_tests(self) -> None:
        self.assertEqual(
            classify("pull_request", ["crates/qwen4exp/src/lib.rs"]),
            {
                "code": True,
                "macos": True,
                "memlat": False,
                "qwen4exp": True,
                "full_macos": False,
            },
        )

    def test_flash_patch_pr_runs_full_macos(self) -> None:
        self.assertEqual(
            classify("pull_request", ["patches/flash-demand-mapping.patch"]),
            {
                "code": True,
                "macos": True,
                "memlat": False,
                "qwen4exp": True,
                "full_macos": True,
            },
        )

    def test_empty_diff_fails_safe(self) -> None:
        self.assertEqual(
            classify("pull_request", []),
            {
                "code": True,
                "macos": True,
                "memlat": True,
                "qwen4exp": True,
                "full_macos": False,
            },
        )

    def test_leading_dot_paths_preserved(self) -> None:
        self.assertEqual(
            classify("pull_request", [".github/workflows/ci.yml"]),
            {
                "code": True,
                "macos": True,
                "memlat": True,
                "qwen4exp": False,
                "full_macos": False,
            },
        )
        self.assertEqual(
            classify("pull_request", ["./.gitignore", ".github/ISSUE_TEMPLATE/bug.md"]),
            {
                "code": False,
                "macos": False,
                "memlat": False,
                "qwen4exp": False,
                "full_macos": False,
            },
        )


if __name__ == "__main__":
    unittest.main()
