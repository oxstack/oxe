//! CPU-only targets. Each owns its snapshots and retains all target state on Oryon.
use super::*;
use model::engine::{Engine, RecurrentSnapshot};
use qwen4exp::{
    graph::{FgOptions, GraphCtx, GraphModel},
    model::N_VOCAB,
    qwen4_experts::Qwen4Experts,
};

pub trait Target {
    fn restore(&mut self) -> R<()>;
    fn step(&mut self, token: u32) -> R<u32>;
    fn verify(&mut self, tokens: &[u32]) -> R<[u32; 16]>;
    fn logits(&self, lane: usize) -> &[f32];
    fn commit(&mut self, n: usize) -> R<()>;
}

pub struct Mini<'a> {
    pub engine: Engine<'a>,
    pub pool: &'a Pool,
    pub snapshot: RecurrentSnapshot,
}

impl Target for Mini<'_> {
    fn restore(&mut self) -> R<()> {
        self.engine.restore_recurrent(&self.snapshot);
        Ok(())
    }
    fn step(&mut self, token: u32) -> R<u32> {
        Ok(self.engine.step(self.pool, token))
    }
    fn verify(&mut self, tokens: &[u32]) -> R<[u32; 16]> {
        let mut out = [0; 16];
        let wins = self.engine.verify(self.pool, tokens);
        out[..tokens.len()].copy_from_slice(&wins[..tokens.len()]);
        Ok(out)
    }
    fn logits(&self, lane: usize) -> &[f32] {
        self.engine.logits_lane(lane)
    }
    fn commit(&mut self, n: usize) -> R<()> {
        self.engine.commit(n);
        Ok(())
    }
}

struct Qwen<'a> {
    ctx: &'a mut GraphCtx,
    snapshot: (usize, Vec<u8>),
    logits: Vec<f32>,
    hidden: Vec<f32>,
}

impl Target for Qwen<'_> {
    fn restore(&mut self) -> R<()> {
        self.ctx
            .restore_recurrent(self.snapshot.0, &self.snapshot.1)
    }
    fn step(&mut self, token: u32) -> R<u32> {
        self.ctx.decode(
            &[token as i32],
            CPUS.len(),
            &mut self.logits[..N_VOCAB],
            None,
        )?;
        Ok(top(self.logits(0)) as u32)
    }
    fn verify(&mut self, tokens: &[u32]) -> R<[u32; 16]> {
        let ids: Vec<_> = tokens.iter().map(|&id| id as i32).collect();
        self.ctx
            .verify(&ids, CPUS.len(), &mut self.logits, &mut self.hidden)?;
        let mut wins = [0; 16];
        for (i, w) in wins.iter_mut().enumerate().take(ids.len()) {
            *w = top(self.logits(i)) as u32
        }
        Ok(wins)
    }
    fn logits(&self, lane: usize) -> &[f32] {
        &self.logits[lane * N_VOCAB..(lane + 1) * N_VOCAB]
    }
    fn commit(&mut self, n: usize) -> R<()> {
        self.ctx.commit(n)
    }
}

pub fn qwen(
    path: &str,
    tok: &tokenizer::Tokenizer,
    prompt: [u32; 256],
    capture: Option<&str>,
) -> R<()> {
    if std::env::var("OXE_VK_QSA").as_deref() != Ok("0") {
        return Err("disable target Vulkan QSA".into());
    }
    let path = std::path::Path::new(path);
    let weights = gguf::qwen4::Weights::open(path)?;
    let model = GraphModel::qwen4_35b_from_weights(&weights)?;
    model.release_cold_mmap_pages();
    // Leave 4 GiB extra headroom for the desktop, logits and accelerator buffers.
    let experts = Qwen4Experts::open(&weights, path, 4u64 << 30)?;
    if experts.per_token_cap() < 16 {
        return Err("not enough expert slots for 16 lanes".into());
    }
    let mut ctx = GraphCtx::try_new_kv(&model, 512, false)?;
    // SAFETY: the boxed experts and model are allocated before ctx and outlive
    // its last synchronous dispatch and destructor, including on early return.
    unsafe {
        ctx.set_expert_fn(
            Some(Qwen4Experts::callback()),
            std::ptr::from_ref(&*experts).cast_mut().cast(),
        )
    }
    ctx.set_expert_async(true);
    ctx.set_options(&FgOptions {
        shexp_first: i32::from(experts.quota_per_layer < 230),
        batch_min_tokens: 1,
        rs_view: 1,
        executor: 1,
        fuse: 63,
        ..Default::default()
    });
    qwen4exp::graph::set_dense_gemm(true);
    let ids: Vec<_> = prompt.iter().map(|&id| id as i32).collect();
    let mut logits = vec![0.; 16 * N_VOCAB];
    let start = Instant::now();
    ctx.decode(&ids, CPUS.len(), &mut logits[..N_VOCAB], None)?;
    let next = top(&logits[..N_VOCAB]) as u32;
    println!("prefill {:.2} us next={next}", us(start));
    if let Some(dir) = capture {
        let dump = qwen4exp::graph::Dump {
            dir: dir.into(),
            names: vec!["result_norm".into()],
        };
        let dir = std::path::Path::new(dir);
        let mut bytes = Vec::with_capacity(CAPTURE_ROWS * HEAD_WIDTH * 4);
        let mut token = next;
        for _ in 0..CAPTURE_ROWS {
            ctx.decode(
                &[token as i32],
                CPUS.len(),
                &mut logits[..N_VOCAB],
                Some(&dump),
            )?;
            token = top(&logits[..N_VOCAB]) as u32;
            let file = dir.join("result_norm.bin");
            let row = std::fs::read(&file).map_err(|e| e.to_string())?;
            if row.len() != 40 + HEAD_WIDTH * 4 || &row[..8] != b"FGD1\0\0\0\0" {
                return Err("expected a 2048-element f32 result_norm dump".into());
            }
            bytes.extend_from_slice(&row[40..]);
            std::fs::remove_file(file).map_err(|e| e.to_string())?;
        }
        return std::fs::write(dir.join("hidden.f32"), bytes).map_err(|e| e.to_string());
    }
    let mut target = Qwen {
        snapshot: ctx.save_recurrent(),
        hidden: vec![0.; 16 * ctx.h_dim()],
        ctx: &mut ctx,
        logits,
    };
    strict::replay(&mut target, tok, prompt, next)
}
