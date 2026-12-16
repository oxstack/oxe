// Record the engine's git commit (plus "-dirty") in the M0 report.
mod build_support;

use std::process::Command;

fn main() {
    catalog();
    let rev = Command::new("git")
        .args(["rev-parse", "--short=12", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success());
    // --no-optional-locks: a plain `git status` refreshes and rewrites .git/index, which is
    // watched below, so every cargo call would see it changed and rerun this script.
    let dirty = Command::new("git")
        .args([
            "--no-optional-locks",
            "status",
            "--porcelain",
            "--untracked-files=no",
        ])
        .output()
        .ok()
        .map(|o| !o.stdout.is_empty())
        .unwrap_or(false);
    if let Some(o) = rev {
        let mut s = String::from_utf8_lossy(&o.stdout).trim().to_string();
        if dirty {
            s.push_str("-dirty");
        }
        println!("cargo:rustc-env=OXE_GIT_COMMIT={s}");
    }
    // Ask Git for the per-worktree metadata paths: in a linked worktree, `.git` is a
    // pointer file and HEAD/index live under the main repository's worktrees directory.
    let manifest = std::path::PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    for watched in build_support::git_metadata_paths(&manifest) {
        println!("cargo:rerun-if-changed={}", watched.display());
    }
}

// The standalone installer must remain usable via curl | sh. Read its pinned
// weight calls at build time so the CLI never ships a second set of URLs/hashes.
fn catalog() {
    let script = include_str!("../../install.sh");
    let weights = script
        .split_once("weights() {")
        .unwrap()
        .1
        .split_once("\n}")
        .unwrap()
        .0;
    let mut entries = String::from("&[\n");
    for (id, count) in [("qwen4", 2), ("minicpm5", 2), ("nanbeige", 2)] {
        let block = weights
            .split_once(&format!("{id})"))
            .unwrap()
            .1
            .split_once(";;")
            .unwrap()
            .0;
        let words: Vec<_> = block.split_whitespace().collect();
        assert_eq!(words.len(), count * 5);
        for call in words.as_chunks::<5>().0 {
            assert_eq!(call[0], "weight");
            let sha = call[1];
            assert!(sha.len() == 64 && sha.bytes().all(|b| b.is_ascii_hexdigit()));
            let path = call[3].strip_prefix("https://huggingface.co/").unwrap();
            let size = call[4].parse::<u64>().unwrap();
            entries.push_str(&format!("({id:?},{sha:?},{path:?},{size}),\n"));
        }
    }
    entries.push(']');
    let out = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    std::fs::write(out.join("weights.rs"), entries).unwrap();
    println!("cargo:rerun-if-changed=../../install.sh");
}
