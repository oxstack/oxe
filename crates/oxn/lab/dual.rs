//! Live device benchmark for the two GGUFs in docs/lab-notes/DUAL-SILICON-DECODE.md.
//! Fixed projection dimensions bound allocations independently of GGUF metadata.
use gguf::Gguf;
use kernels_sys::{self as cpu, QType};
use oxn::{device::Device, linear::*, wfmt::*, *};
use sched::Pool;
use std::time::{Duration, Instant};
type R<T> = Result<T, String>;

fn device() -> R<Device> {
    let d = Device::open(1)?;
    if d.vtcm_bytes() < 8 << 20 {
        return Err("need 8 MiB VTCM".into());
    }
    Ok(d)
}

fn context() -> R<NpuCtx> {
    NpuCtx::new(
        Box::new(device()?),
        NpuConfig {
            budget_bytes: 768 << 20,
            kc_max: 0,
            ycol: true,
            pack_threads: 8,
            cpu_rows_pct: 0,
            weights: WFmt::W8,
            max_blob_bytes: 96 << 20,
            audit: false,
            act_bytes: 2 << 20,
            out_bytes: 16 << 20,
        },
    )
}

fn median(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

fn us(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e6
}

fn measure(n: usize, mut run: impl FnMut() -> R<()>) -> R<f64> {
    let mut v = Vec::new();
    for i in 0..n + 4 {
        let t = Instant::now();
        run()?;
        if i >= 4 {
            v.push(us(t))
        }
    }
    Ok(median(v))
}

fn input(m: usize, k: usize) -> Vec<f32> {
    let mut state = 42u32;
    (0..m * k)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as f32 / 8388608. - 1.
        })
        .collect()
}

struct Matrix<'a> {
    raw: &'a [u8],
    packed: Vec<u8>,
    q: QType,
    k: usize,
    o: usize,
}

impl WeightRows for Matrix<'_> {
    fn shape(&self) -> (usize, usize) {
        (self.o, self.k)
    }
    fn read_row(&self, i: usize, dst: &mut [f32]) -> R<()> {
        let b = self.q.row_bytes(self.k);
        cpu::dequantize_row(self.q, &self.raw[i * b..(i + 1) * b], dst);
        Ok(())
    }
}

impl<'a> Matrix<'a> {
    fn load(g: &'a Gguf, name: &str, k: usize, o: usize, expert: Option<usize>) -> R<Self> {
        let t = g.header.tensor(name).ok_or(name)?;
        let q = match t.ty.0 {
            12 => QType::Q4K,
            14 => QType::Q6K,
            8 => QType::Q8_0,
            _ => return Err(name.into()),
        };
        let mut shape = vec![k as u64, o as u64];
        if expert.is_some() {
            shape.push(160)
        }
        if t.shape != shape {
            return Err(format!("{name} shape {:?}", t.shape));
        }
        let b = q.row_bytes(k) * o;
        let raw = g
            .tensor_data(t)
            .chunks_exact(b)
            .nth(expert.unwrap_or(0))
            .ok_or(name)?;
        Self::pack(raw, q, k, o)
    }
    fn pack(raw: &'a [u8], q: QType, k: usize, o: usize) -> R<Self> {
        if k == 0
            || o == 0
            || !k.is_multiple_of(256)
            || !o.is_multiple_of(64)
            || raw.len() != q.row_bytes(k) * o
        {
            return Err("incomplete matrix or invalid tile alignment".into());
        }
        let mut packed = vec![0; raw.len()];
        cpu::repack(q, raw, &mut packed, o, k);
        Ok(Self {
            raw,
            packed,
            q,
            k,
            o,
        })
    }
    fn project(&self, p: &Pool, x: &[f32], y: &mut [f32]) {
        let Self { q, k, o, .. } = *self;
        let m = x.len() / k;
        assert!(
            matches!(m, 8 | 16 | 32)
                && x.len() == m * k
                && y.len() == m * o
                && o % 64 == 0
                && matches!(p.nthreads(), 7 | 8)
        );
        let bytes = q.act().bytes(k);
        let mut a = vec![0; m * bytes];
        for (src, dst) in x.chunks_exact(4 * k).zip(a.chunks_exact_mut(4 * bytes)) {
            // SAFETY: one complete group of four rows, K divisible by 256.
            unsafe { cpu::quantize_mat4_raw(q.act(), src.as_ptr(), dst.as_mut_ptr(), k) }
        }
        let addr = y.as_mut_ptr().expose_provenance();
        p.run(|c| {
            let boundary = |i| (o / 8 * i / c.nthreads) * 8;
            let col = boundary(c.tid);
            let n = boundary(c.tid + 1) - col;
            // SAFETY: disjoint column ranges of n (multiple of 8), full
            // packed weights and m quantized rows. Pool joins before y is read.
            unsafe {
                cpu::gemm_tile_raw(
                    q,
                    k,
                    std::ptr::with_exposed_provenance_mut::<f32>(addr).add(col),
                    o,
                    self.packed.as_ptr().add(q.group_offset(col, k)),
                    a.as_ptr(),
                    m,
                    n,
                )
            }
        });
    }
    fn add(&self, ctx: &mut NpuCtx, w8: bool) -> R<NpuLinear> {
        if w8 {
            ctx.add_linear_w8a8_rows("proj", self, 1024, false, false)
        } else {
            let fmt = match self.q {
                QType::Q6K => DenseWFmt::Q6K,
                QType::Q4K => DenseWFmt::Q4K,
                _ => return Err("native format".into()),
            };
            ctx.add_linear_native_quant("proj", &self.packed, self.o, self.k, fmt)
        }?
        .ok_or("placement failed".into())
    }
}
// Follow the engine's first-winner convention even for exactly tied logits.
fn top(row: &[f32]) -> usize {
    row.iter()
        .enumerate()
        .fold(0, |best, (i, &v)| if v > row[best] { i } else { best })
}

fn similarity(a: &[f32], b: &[f32], o: usize) -> R<f64> {
    if a.len() != b.len() || a.is_empty() || o == 0 || !a.len().is_multiple_of(o) {
        return Err("incompatible output shapes".into());
    }
    let (mut aa, mut ab, mut bb) = (0., 0., 0.);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (x as f64, y as f64);
        aa += x * x;
        ab += x * y;
        bb += y * y
    }
    let cos = ab / (aa * bb).sqrt();
    if !cos.is_finite() {
        return Err(format!("invalid cosine {cos}"));
    }
    let hits = a
        .chunks_exact(o)
        .zip(b.chunks_exact(o))
        .filter(|(x, y)| top(x) == top(y))
        .count();
    print!(" top={hits}/{}", a.len() / o);
    Ok(cos)
}

fn act(ctx: &NpuCtx, x: &[f32], k: usize) -> R<NpuAct> {
    let a = ctx.act(0, 0, x.len() / k, k, k)?;
    for (i, row) in x.chunks_exact(k).enumerate() {
        // SAFETY: exclusive use of buffer zero until synchronous dispatch.
        unsafe { a.put(i, 0, row) }
    }
    Ok(a)
}

fn read(out: NpuOut, y: &mut [f32]) {
    for (i, row) in y.chunks_exact_mut(out.lay.o).enumerate() {
        // SAFETY: dispatch has returned and no other caller uses this context.
        unsafe { out.row(i, 0, row) }
    }
}

fn projection(p: &Pool, label: &str, w: &Matrix, w8: bool) -> R<()> {
    let mut ctx = context()?.with_pack_cpus(p.cpus());
    let lin = w.add(&mut ctx, w8)?;
    for m in [8, 16, 32] {
        let x = input(m, w.k);
        let mut a = vec![0.; m * w.o];
        let mut b = a.clone();
        let n = if w.o > 100000 { 15 } else { 51 };
        let cpu = measure(n, || {
            w.project(p, &x, &mut a);
            Ok(())
        })?;
        let fixed = act(&ctx, &x, w.k)?;
        let rpc = measure(n, || ctx.run(&lin, &fixed).map(drop))?;
        let full = measure(n, || {
            read(ctx.run(&lin, &act(&ctx, &x, w.k)?)?, &mut b);
            Ok(())
        })?;
        let cos = similarity(&a, &b, w.o)?;
        println!(
            " {label} {:?} {:?} M={m} cpu={cpu:.2} rpc={rpc:.2} full={full:.2} cos={cos:.8}",
            w.q,
            lin.dense_fmt()
        );
    }
    Ok(())
}

fn main() -> R<()> {
    let mut d = device()?;
    let mut seq = 0;
    let echo = measure(1001, || {
        seq += 1;
        d.echo(seq)
    })?;
    println!(
        "echo={echo:.2} us vtcm={} W4A8={}",
        d.vtcm_bytes(),
        d.supports_moe_ffn_w4a8()
    );
    d.close()?;
    let args: Vec<_> = std::env::args().collect();
    if args.len() == 1 {
        return Ok(());
    }
    if !(3..=4).contains(&args.len()) {
        return Err("dual MINI NAN [proj|ffn|ffn7|split|split7|verify]".into());
    }
    let mini = Gguf::open(&args[1]).map_err(|e| e.to_string())?;
    let nan = Gguf::open(&args[2]).map_err(|e| e.to_string())?;
    let mode = args.get(3).map_or("proj", String::as_str);
    if mode == "verify" {
        return verify(&nan);
    }
    let cores = if mode.ends_with('7') { 7 } else { 8 };
    let p = Pool::new(&[0, 1, 2, 3, 4, 5, 6, 7][..cores], Duration::from_millis(1))
        .map_err(|e| e.to_string())?;
    if matches!(mode, "split" | "split7") {
        return split(&p, &nan);
    }
    if mode == "ffn7" {
        return ffn(&p, &mini, 2048, 512);
    }
    if mode == "ffn" {
        ffn(&p, &mini, 2048, 512)?;
        ffn(&p, &mini, 2048, 8192)?;
        return ffn(&p, &nan, 3072, 10752);
    }
    if mode != "proj" {
        return Err("unknown mode".into());
    }
    let gate = Matrix::load(&nan, "blk.0.ffn_gate.weight", 3072, 10752, None)?;
    for mode in [false, true] {
        projection(&p, "nan.gate", &gate, mode)?;
    }
    let head = Matrix::load(&mini, "output.weight", 2048, 130560, None)?;
    for mode in [false, true] {
        projection(&p, "mini.head", &head, mode)?;
    }
    drop(head);
    let head = Matrix::load(&nan, "output.weight", 3072, 166144, None)?;
    projection(&p, "nan.head", &head, true)?;
    let n = 152064;
    projection(
        &p,
        "nan.slice",
        &Matrix::pack(&head.raw[..n * head.q.row_bytes(head.k)], head.q, head.k, n)?,
        true,
    )
}

struct Ffn<'a> {
    gate: Matrix<'a>,
    up: Matrix<'a>,
    down: Matrix<'a>,
}

impl<'a> Ffn<'a> {
    fn load(g: &'a Gguf, k: usize, f: usize, expert: Option<usize>) -> R<Self> {
        let (layer, suffix) = if expert.is_some() {
            (1, "_exps")
        } else if f == 512 {
            (1, "_shexp")
        } else {
            (0, "")
        };
        let load = |part: &str, k, f| {
            Matrix::load(
                g,
                &format!("blk.{layer}.ffn_{part}{suffix}.weight"),
                k,
                f,
                expert,
            )
        };
        Ok(Self {
            gate: load("gate", k, f)?,
            up: load("up", k, f)?,
            down: load("down", f, k)?,
        })
    }
    fn run(&self, p: &Pool, x: &[f32], y: &mut [f32], tmp: &mut [f32]) {
        let n = x.len() / self.gate.k * self.gate.o;
        let (g, rest) = tmp.split_at_mut(n);
        let (u, mid) = rest.split_at_mut(n);
        self.gate.project(p, x, g);
        self.up.project(p, x, u);
        cpu::ops::swiglu(g, u, mid);
        self.down.project(p, mid, y)
    }
    fn batch(&self, c: &mut NpuCtx) -> R<(NpuLinear, NpuLinear)> {
        let g = &self.gate;
        if g.q != self.up.q {
            return Err("gate/up type mismatch".into());
        }
        let strip = g.q.row_bytes(g.k) * 32;
        let mut gu = Vec::with_capacity(2 * g.packed.len());
        for (a, b) in g
            .packed
            .chunks_exact(strip)
            .zip(self.up.packed.chunks_exact(strip))
        {
            gu.extend_from_slice(a);
            gu.extend_from_slice(b);
        }
        let fmt = match g.q {
            QType::Q4K => DenseWFmt::Q4K,
            QType::Q6K => DenseWFmt::Q6K,
            _ => return Err("gate type".into()),
        };
        let first = c
            .add_linear_native_quant("gu", &gu, 2 * g.o, g.k, fmt)?
            .ok_or("gate placement")?;
        Ok((first, self.down.add(c, false)?))
    }
    fn w4(&self, c: &NpuCtx) -> R<MoeFfnArgs> {
        if !c.supports_moe_ffn_w4a8() {
            return Err("missing W4A8".into());
        }
        let kind = MOE_KIND_W4A8;
        let k = u32::try_from(self.gate.k).map_err(|_| "K too large")?;
        let f = u32::try_from(self.gate.o).map_err(|_| "FF too large")?;
        let gb = moe_matrix_bytes(kind, f, k);
        let db = moe_matrix_bytes(kind, k, f);
        let len = gb * 2 + db;
        let w = c.alloc_aux_buf(0, len.next_multiple_of(4096))?;
        let d = c.alloc_aux_buf(0, 4096)?;
        // SAFETY: separate fresh allocations, no concurrent dispatch, byte sizes
        // from the wire layout. One descriptor at the aligned page start.
        let buf = unsafe {
            d.ptr.cast::<MoeDesc>().write(MoeDesc::new(0, 0, 0, 1));
            std::slice::from_raw_parts_mut(w.ptr, len)
        };
        self.gate.pack4(&mut buf[..gb])?;
        self.up.pack4(&mut buf[gb..2 * gb])?;
        self.down.pack4(&mut buf[2 * gb..])?;
        Ok(MoeFfnArgs {
            x_slot: c.act_buf_info(0, 0)?.slot,
            w_slot: w.slot,
            y_slot: c.out_buf_info(0)?.slot,
            d_slot: d.slot,
            k,
            ff: f,
            experts: 1,
            gate_kind: kind,
            down_kind: kind,
            ..Default::default()
        })
    }
}

impl Matrix<'_> {
    fn pack4(&self, dst: &mut [u8]) -> R<()> {
        match self.q {
            QType::Q4K => pack_moe_w4a8_from_q45k_8x8(dst, &self.packed, self.o, self.k, false),
            QType::Q6K => pack_moe_w4a8_from_q6k_8x8(dst, &self.packed, self.o, self.k),
            _ => return Err("W4 source".into()),
        }
        Ok(())
    }
}

fn ffn(p: &Pool, g: &Gguf, k: usize, f: usize) -> R<()> {
    let w = Ffn::load(g, k, f, None)?;
    let mut c = context()?;
    let (gu, down) = w.batch(&mut c)?;
    let w4 = if f <= 4096 { Some(w.w4(&c)?) } else { None };
    let out = c.out_buf_info(0)?;
    let lay = tiles::OutLayout {
        t_pad: 32,
        o: k,
        nchunks: 1,
        ycol: true,
    };
    assert!(lay.bytes() <= out.len);
    for m in [8, 16, 32] {
        let x = input(m, k);
        let mut tmp = vec![0.; m * f * 3];
        let mut y = vec![0.; m * k];
        let mut b = y.clone();
        let n = if f == 512 { 101 } else { 31 };
        let mut host = || {
            w.run(p, &x, &mut y, &mut tmp);
            Ok(())
        };
        let cpu = measure(n, &mut host)?;
        for four in [false, true] {
            if four && w4.is_none() {
                continue;
            }
            let run = |dst: &mut [f32]| -> R<()> {
                let a = act(&c, &x, k)?;
                if four {
                    c.run_moe_ffn(0, w4.as_ref().ok_or("unsupported W4A8 shape")?)?;
                    let buf = &out;
                    for (i, row) in dst.chunks_exact_mut(k).enumerate() {
                        // SAFETY: one complete 32-row tile run fits in out, RPC done.
                        unsafe { tiles::read_out_row(buf.ptr.cast(), &lay, i, 0, row) }
                    }
                } else {
                    let mid = c.act(0, 1, m, f, f)?;
                    read(c.run_swiglu_and_down(&gu, &down, &a, &mid)?, dst)
                }
                Ok(())
            };
            let dsp = measure(n, || run(&mut b))?;
            let cos = similarity(&y, &b, k)?;
            println!(" FFN {k}x{f} M={m} w4={four} cpu={cpu:.2} full={dsp:.2} cos={cos:.8}");
            if f == 512 && m == 16 {
                let experts = (0..16)
                    .map(|i| Ffn::load(g, k, f, Some(i)))
                    .collect::<R<Vec<_>>>()?;
                let mut scratch = vec![0.; m * f * 3];
                let mut dest = vec![0.; m * k];
                let mut work = || {
                    for e in &experts {
                        e.run(p, &x, &mut dest, &mut scratch);
                        std::hint::black_box(&dest);
                    }
                };
                overlap(
                    p,
                    "routed",
                    &mut work,
                    || w.run(p, &x, &mut y, &mut tmp),
                    || run(&mut b),
                )?;
                let q = input(32 * m, 128);
                let kv = input(4 * 128, 128);
                overlap(
                    p,
                    "attention",
                    || attention(p, &q, &kv),
                    || w.run(p, &x, &mut y, &mut tmp),
                    || run(&mut b),
                )?;
            }
        }
    }
    Ok(())
}

// Independent microbatch, 32 query heads, two KV heads, 128 cached positions.
fn attention(p: &Pool, q: &[f32], kv: &[f32]) {
    p.run(|c| {
        for (i, row) in q
            .as_chunks::<128>()
            .0
            .iter()
            .enumerate()
            .skip(c.tid)
            .step_by(c.nthreads)
        {
            let (key, val) = kv[(i % 32 / 16) * 32768..][..32768].split_at(16384);
            let mut s = [0.; 128];
            let mut a = s;
            let mut tmp = s;
            let mut y = s;
            for (v, k) in s.iter_mut().zip(key.as_chunks::<128>().0.iter()) {
                *v = cpu::ops::dot_f32(row, k) / 128f32.sqrt()
            }
            cpu::ops::soft_max(&s, &mut a, &mut tmp);
            for (v, t) in y.iter_mut().zip(val.as_chunks::<128>().0.iter()) {
                *v = cpu::ops::dot_f32(&a, t)
            }
            std::hint::black_box(y);
        }
    })
}

fn overlap(
    p: &Pool,
    label: &str,
    mut cpu: impl FnMut(),
    mut shared: impl FnMut(),
    mut dsp: impl FnMut() -> R<()> + Send,
) -> R<()> {
    let solo = measure(51, || {
        cpu();
        Ok(())
    })?;
    let base = measure(51, || {
        cpu();
        shared();
        Ok(())
    })?;
    let isolated = measure(51, &mut dsp)?;
    let serial = measure(51, || {
        cpu();
        dsp()
    })?;
    let (tx, rx) = std::sync::mpsc::sync_channel(0);
    let (ready, started) = std::sync::mpsc::sync_channel(1);
    let (done, wait) = std::sync::mpsc::sync_channel(1);
    std::thread::scope(|scope| -> R<()> {
        let worker = p.unpinned(|| {
            scope.spawn(move || {
                if sched::pin_current_thread(7).is_err() {
                    return;
                }
                while rx.recv().is_ok() {
                    let t = Instant::now();
                    if ready.send(()).is_err() {
                        break;
                    }
                    let r = dsp().map(|_| (t, Instant::now()));
                    if done.send(r).is_err() {
                        break;
                    }
                }
            })
        });
        let mut concurrent = vec![];
        let mut ct = vec![];
        let mut dt = vec![];
        let mut times = vec![];
        for i in 0..55 {
            let t = Instant::now();
            tx.send(()).map_err(|e| e.to_string())?;
            started.recv().map_err(|e| e.to_string())?;
            let start = Instant::now();
            cpu();
            let end = Instant::now();
            let cpu_us = (end - start).as_secs_f64() * 1e6;
            let (a, b) = wait.recv().map_err(|e| e.to_string())??;
            let wall = us(t);
            let dsp_us = (b - a).as_secs_f64() * 1e6;
            if i >= 4 {
                concurrent.push(
                    end.min(b)
                        .saturating_duration_since(start.max(a))
                        .as_secs_f64()
                        * 1e6,
                );
                ct.push(cpu_us);
                dt.push(dsp_us);
                times.push(wall)
            }
        }
        drop(tx);
        worker.join().map_err(|_| "worker")?;
        let wall = median(times);
        let efficiency = 100. * (serial - wall) / solo.min(isolated);
        println!("{label} solo={solo:.2} isolated={isolated:.2} cpu_pair={base:.2} serial={serial:.2} parallel={wall:.2} cpu_busy={:.2} dsp_busy={:.2} intersection={:.2} efficiency={efficiency:.2}%",median(ct),median(dt),median(concurrent));
        Ok(())
    })
}

// Split output rows, so each weight is read by only one processor.
fn split(p: &Pool, g: &Gguf) -> R<()> {
    let k = 3072;
    let head = Matrix::load(g, "output.weight", k, 166144, None)?;
    let x = input(16, k);
    let mut all = vec![0.; 16 * head.o];
    let whole = measure(31, || {
        head.project(p, &x, &mut all);
        Ok(())
    })?;
    println!("whole={whole:.2}");
    for o in [32768, 49152] {
        let (a, b) = head.raw.split_at(o * head.q.row_bytes(k));
        let offload = Matrix::pack(a, head.q, k, o)?;
        let host = Matrix::pack(b, head.q, k, head.o - o)?;
        let mut c = context()?.with_pack_cpus(p.cpus());
        let l = offload.add(&mut c, true)?;
        let mut y = vec![0.; 16 * host.o];
        let mut z = vec![0.; 16 * o];
        let mut ref_part = z.clone();
        overlap(
            p,
            &format!("head-{o}"),
            || host.project(p, &x, &mut y),
            || offload.project(p, &x, &mut ref_part),
            || {
                read(c.run(&l, &act(&c, &x, k)?)?, &mut z);
                Ok(())
            },
        )?;
        let joined: Vec<_> = z
            .chunks_exact(o)
            .zip(y.chunks_exact(host.o))
            .flat_map(|(a, b)| a.iter().chain(b).copied())
            .collect();
        let cos = similarity(&all, &joined, head.o)?;
        println!(" split cos={cos:.8}");
        if o == 49152 {
            // A single matching argmax batch is weak evidence. Probe many
            // different inputs, leaving the rest of the vocabulary exact.
            let mut differences = 0;
            for batch in input(16 * 32, k).chunks_exact(16 * k) {
                head.project(p, batch, &mut all);
                read(c.run(&l, &act(&c, batch, k)?)?, &mut z);
                for (row, partial) in all.chunks_exact_mut(head.o).zip(z.chunks_exact(o)) {
                    let expected = top(row);
                    row[..o].copy_from_slice(partial);
                    differences += usize::from(top(row) != expected);
                }
            }
            println!("split argmax disagreements={differences}/512");
        }
    }
    Ok(())
}

// Run actual target verification with identical KV prefixes. No candidate KV
// from the experiment is committed or written to a state store.
fn verify(g: &Gguf) -> R<()> {
    use model::{
        engine::{Engine, EngineConfig, EngineOptions},
        npu_prefill, weights,
    };
    if g.header
        .tensor("output.weight")
        .ok_or("missing head")?
        .shape
        != [3072, 166144]
    {
        return Err("expected Nanbeige 3B".into());
    }
    let loaded = model::load::open(&g.path, 8, 512, &Default::default())?;
    let dir = weights::cache_dir(None)?;
    let sha = weights::model_sha256_opt(&g.path, &dir, false)?;
    let mut engine = Engine::with_options(
        &loaded.plan,
        &loaded.ws,
        EngineConfig {
            n_ctx: 512,
            logits: true,
            trace: false,
            profile: false,
        },
        EngineOptions {
            verify_lanes: 16,
            mtp: None,
            kv_type: None,
        },
    )?;
    let pool = Pool::new(&[0, 1, 2, 3, 4, 5, 6, 7], Duration::from_millis(1))
        .map_err(|e| e.to_string())?;
    let prompt: Vec<u32> = (1..=32).collect();
    let mut next = engine.prefill(&pool, &prompt, 256).ok_or("no next token")?;
    let snap = engine.save_recurrent();
    let mut tokens = vec![next];
    for _ in 0..16 {
        next = engine.step(&pool, next);
        tokens.push(next)
    }
    engine.restore_recurrent(&snap);
    let mut refs = Vec::new();
    for m in [8, 16] {
        let t = measure(7, || {
            let out = engine.verify(&pool, &tokens[..m]);
            if out[..m] != tokens[1..=m] {
                return Err("CPU verify mismatch".into());
            }
            engine.restore_recurrent(&snap);
            Ok(())
        })?;
        let logits: Vec<_> = (0..m)
            .flat_map(|i| engine.logits_lane(i).iter().copied())
            .collect();
        println!("CPU verify M={m} us={t:.2}");
        refs.push(logits);
    }
    let hidden: Vec<_> = (0..16)
        .flat_map(|i| engine.hidden(i).iter().copied())
        .collect();
    let cfg = npu_prefill::Config {
        dense_verify: true,
        weight_budget: npu_prefill::NANBEIGE_DEFAULT_WEIGHT_BUDGET,
        ..Default::default()
    };
    let st = engine.enable_npu_prefill(g, &sha, Box::new(device()?), cfg, pool.cpus())?;
    println!(
        "placed={} DMA={} error={:?}",
        st.prepared, st.reserved_dma_bytes, st.first_error
    );
    for (m, reference) in [8, 16].into_iter().zip(&refs) {
        let before = engine
            .npu_prefill_stats()
            .ok_or("missing device stats")?
            .verify_calls;
        let mut hits = 0;
        let t = measure(7, || {
            let out = engine.verify(&pool, &tokens[..m]);
            hits = out[..m]
                .iter()
                .zip(&tokens[1..])
                .filter(|(a, b)| a == b)
                .count();
            engine.restore_recurrent(&snap);
            Ok(())
        })?;
        let st = engine.npu_prefill_stats().ok_or("missing device stats")?;
        let calls = st.verify_calls - before;
        let got: Vec<_> = (0..m)
            .flat_map(|i| engine.logits_lane(i).iter().copied())
            .collect();
        let cos = similarity(reference, &got, 166144)?;
        println!(" HMX verify M={m} us={t:.2} verify_calls={calls} greedy={hits}/{m} cos={cos:.9} exact={} error={:?}",reference==&got,st.first_error);
        if calls == 0 || st.first_error.is_some() {
            return Err("device fallback".into());
        }
    }
    engine.release_npu_prefill();
    let n = 49152;
    let info = g.header.tensor("output.weight").ok_or("missing head")?;
    if info.ty.0 != 8 {
        return Err("expected Q8_0 head".into());
    }
    let part = Matrix::pack(
        &g.tensor_data(info)[..n * QType::Q8_0.row_bytes(3072)],
        QType::Q8_0,
        3072,
        n,
    )?;
    let mut c = context()?.with_pack_cpus(pool.cpus());
    let l = part.add(&mut c, true)?;
    let mut y = vec![0.; 16 * n];
    read(c.run(&l, &act(&c, &hidden, 3072)?)?, &mut y);
    let mut hybrid = refs[1].clone();
    for (row, partial) in hybrid
        .as_chunks_mut::<166144>()
        .0
        .iter_mut()
        .zip(y.chunks_exact(n))
    {
        row[..n].copy_from_slice(partial)
    }
    let cos = similarity(&refs[1], &hybrid, 166144)?;
    println!(" real split cos={cos:.9} exact={}", refs[1] == hybrid);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_checks_detect_invalid_rows_and_keep_first_tie() {
        assert_eq!(top(&[-2., 3., 3.]), 1);
        assert!(similarity(&[1., 2.], &[1.], 1).is_err());
        assert!(similarity(&[1.], &[f32::NAN], 1).is_err());
        assert!(similarity(&[0.], &[0.], 1).is_err());
        assert_eq!(similarity(&[1., 2.], &[1., 2.], 2).unwrap(), 1.);
    }

    #[test]
    fn reject_truncated_or_misaligned_weights_before_repack() {
        assert!(Matrix::pack(&[0; 64], QType::Q6K, 256, 64).is_err());
        assert!(Matrix::pack(&[], QType::Q4K, 255, 32).is_err());
    }

    #[test]
    fn input_rows_are_identical_across_tile_occupancies() {
        assert_eq!(input(8, 2048), input(32, 2048)[..8 * 2048]);
    }
}
