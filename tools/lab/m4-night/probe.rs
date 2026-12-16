// Append to qwen4_engine.rs in a disposable build only. See lab note.
impl Qwen4Engine {
    pub fn night_probe(&mut self, ids: &[i32], profile: bool) {
        const V: usize = 248320;
        for n in [1, 4, 8, 25] {
            self.reset();
            let mut logits = vec![0.0_f32; V * n];
            let mut hidden = vec![0.0_f32; self.ctx.h_dim() * n];
            self.ctx.decode(&ids[..44], 8, &mut logits, None).unwrap();
            // Independent, teacher-forced widths with identical starting prefixes.
            let tokens = &ids[44..44 + n];
            self.ctx
                .verify(tokens, 8, &mut logits, &mut hidden)
                .unwrap();
            assert_eq!(self.ctx.active_lanes(), n);
            assert!(logits.iter().all(|v| v.is_finite()));
            let mut bytes = Vec::with_capacity(4 * logits.len());
            for v in &logits {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            std::fs::write(format!("width-{n}.bin"), bytes).unwrap();
            self.ctx.commit(n).unwrap();
            if !profile {
                continue;
            }
            let mut times = Vec::new();
            for _ in 0..11 {
                let begin = std::time::Instant::now();
                self.ctx
                    .verify(tokens, 8, &mut logits, &mut hidden)
                    .unwrap();
                times.push(begin.elapsed().as_secs_f64() * 1000.0);
                self.ctx.commit(n).unwrap();
            }
            times.sort_by(f64::total_cmp);
            eprintln!("width={n} verify_ms={:.4}", times[5]);
            let mut sample = std::process::Command::new("/usr/bin/sample")
                .args([
                    std::process::id().to_string(),
                    "2".into(),
                    "1".into(),
                    "-file".into(),
                    format!("width-{n}.txt"),
                ])
                .spawn()
                .unwrap();
            let start = std::time::Instant::now();
            let mut i = 0;
            while start.elapsed().as_secs_f64() < 2.5 && self.ctx.pos() + n < 8192 {
                let off = i % (ids.len() - n);
                self.ctx
                    .verify(&ids[off..off + n], 8, &mut logits, &mut hidden)
                    .unwrap();
                self.ctx.commit(n).unwrap();
                i += n;
            }
            eprintln!("sample={:?} tokens={i}", sample.wait().unwrap());
        }
    }
}
