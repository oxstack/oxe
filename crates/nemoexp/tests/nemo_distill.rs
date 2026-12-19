use std::process::Command;

#[test]
fn native_train_checkpoint_eval() {
    let dir = tempfile::tempdir().unwrap();
    let run = |args: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_nemo_distill"))
            .current_dir(dir.path())
            .env("RAYON_NUM_THREADS", "2")
            .arg("--synthetic-test")
            .args(args)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout).unwrap()
    };
    let train = run(&[
        "--steps",
        "20",
        "--checkpoint-every",
        "10",
        "--out",
        "student",
    ]);
    assert_eq!(train.matches("verified 6926464 bytes").count(), 2);
    assert!(train.contains("top1=0.00000"));
    assert_eq!(dir.path().read_dir().unwrap().count(), 1);
    let eval = run(&["--eval", "student"]);
    assert!(eval.contains("prefix3=1.00000"), "{eval}");
}
