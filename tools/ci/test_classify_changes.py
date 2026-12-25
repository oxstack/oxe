import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from classify_changes import classify


class ClassifyChangesTests(unittest.TestCase):
    def test_arcade_paths(self) -> None:
        for path in (
            "apps/oxe-arcade/README.md",
            "Cargo.toml",
            "crates/oxe-cli/src/preferences.rs",
            "crates/oxe-cli/src/update_path.rs",
            "tools/ci/sign_notarize_macos_dmg.sh",
            ".github/workflows/release.yml",
        ):
            self.assertTrue(classify("pull_request", [path])["arcade"], path)
        self.assertFalse(classify("pull_request", ["crates/oxe-cli/src/run_cmd.rs"])["arcade"])

    def test_push_main_runs_everything_full(self) -> None:
        self.assertEqual(
            classify("push", ["docs/lab-notes/foo.md"]),
            {
                "arcade": True,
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
                "arcade": False,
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
                "arcade": False,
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
                "arcade": False,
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
                "arcade": False,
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
                "arcade": False,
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
                "arcade": False,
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
                "arcade": False,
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
                "arcade": True,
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
                "arcade": False,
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
                "arcade": False,
                "code": False,
                "macos": False,
                "memlat": False,
                "qwen4exp": False,
                "full_macos": False,
            },
        )


if __name__ == "__main__":
    unittest.main()
