//! Run in a separate test process so the allocation counter sees no other graphs.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]
use model::mlx::Model;

fn allocated() -> usize {
    unsafe extern "C" {
        fn oxe_mlx_allocated_bytes() -> usize;
    }
    // SAFETY: this reads the process-wide Metal allocation counter, with no inputs.
    unsafe { oxe_mlx_allocated_bytes() }
}

#[test]
#[ignore = "requires OXE_METAL=on and MLX_CHECKPOINT on Apple Silicon"]
fn mlx_reload_and_kv_isolation() {
    let path = std::path::PathBuf::from(std::env::var_os("MLX_CHECKPOINT").unwrap());
    let mut baseline = None;
    let mut reference = None;
    for cycle in 0..4 {
        let model = Model::open(&path).unwrap();
        let mut cache = model.cache(256).unwrap();
        assert!(cache.uses_metal());
        let prompt: Vec<_> = (0..135).map(|i| (17 * i + 11) % 63).collect();
        let first = model.forward(&mut cache, &prompt).unwrap();
        assert_eq!(&first, reference.get_or_insert_with(|| first.clone()));
        let before = allocated();
        let proposals = [5, 6, 11, 8, 42, 21, 34, 9, 1, 2, 3, 4, 5, 6, 7, 8];
        let rows = model.verify(&mut cache, &proposals).unwrap();
        cache.rewind(prompt.len()).unwrap();
        for (&token, row) in proposals.iter().zip(rows.chunks_exact(first.len())) {
            assert_eq!(model.forward(&mut cache, &[token]).unwrap(), row);
        }
        cache.rewind(0).unwrap();
        model.forward(&mut cache, &[cycle; 25]).unwrap();
        cache.rewind(0).unwrap();
        assert_eq!(first, model.forward(&mut cache, &prompt).unwrap());
        let after = allocated();
        drop(cache);
        drop(model);
        let unloaded = allocated();
        println!("cycle={cycle} resident={before} replay={after} unloaded={unloaded}");
        assert!(unloaded < before);
        assert!(unloaded <= *baseline.get_or_insert(unloaded));
    }
}
