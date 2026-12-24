//! A team owns persistent workers until dropped. Keep its lifetime bounded to
//! active decoding. Offsets count f32 words, including packed Q8_0 storage.
use crate::{OxeBurstRing, Producer, INVALID};
use std::ffi::c_void;
#[repr(u32)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Op {
    GemvForged,
    RmsNorm,
    Rope,
    ResidualAdd,
    SwiGlu,
    Barrier,
    Argmax,
    EmitToken,
    GemvF32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Command {
    pub op: Op,
    pub dst: u32,
    pub x: u32,
    pub y: u32,
    pub n: u32,
    pub k: u32,
}
pub type Gemv = unsafe extern "C" fn(*mut f32, *const u8, *const u8, i32);
unsafe extern "C" {
    fn oxe_team_create(workers: u32) -> *mut c_void;
    fn oxe_team_destroy(team: *mut c_void);
    fn oxe_team_run(
        team: *mut c_void,
        ring: *mut OxeBurstRing,
        plan: *const Command,
        len: u32,
        steps: u32,
        data: *mut f32,
        kernel: Option<Gemv>,
    ) -> i32;
}
pub struct Team {
    ptr: *mut c_void,
    kernel: Option<(u32, Gemv)>,
}
impl Team {
    pub fn new(workers: u32) -> Option<Self> {
        // SAFETY: constructor checks the worker limit and returns null on failure.
        let ptr = unsafe { oxe_team_create(workers) };
        (!ptr.is_null()).then_some(Self { ptr, kernel: None })
    }
    /// Select an exact packed Q8_0 projection before submitting a plan.
    /// Unsupported builds and widths fail before the first command.
    #[cfg(feature = "forge")]
    pub fn bind_q8(&mut self, k: u32) -> Result<(), i32> {
        self.kernel = None;
        let kernel = kernels_sys::forge::burst_q8(k as usize).ok_or(INVALID)?;
        self.kernel = Some((k, kernel));
        Ok(())
    }
    /// Exactly one emission after argmax per repetition. Source spans may
    /// overlap each other but never the destination of the same command.
    pub fn run(
        &mut self,
        ring: &mut Producer<'_>,
        plan: &[Command],
        steps: u32,
        data: &mut [f32],
    ) -> Result<(), i32> {
        use Op::*;
        if !(1..=64).contains(&steps) || !(1..=4096).contains(&plan.len()) {
            return Err(INVALID);
        }
        let mut winner = false;
        let mut emissions = 0;
        for c in plan {
            let (d, x, y, n, k) = (
                u64::from(c.dst),
                u64::from(c.x),
                u64::from(c.y),
                u64::from(c.n),
                u64::from(c.k),
            );
            let len = data.len() as u64;
            if d > len || x > len || y > len || n > i32::MAX as u64 {
                return Err(INVALID);
            }
            let (a, b) = match c.op {
                Barrier => continue,
                EmitToken if winner => {
                    emissions += 1;
                    continue;
                }
                EmitToken => return Err(INVALID),
                Argmax => {
                    if n == 0 || x + n > len {
                        return Err(INVALID);
                    }
                    winner = true;
                    continue;
                }
                Rope if n % 2 != 0 => return Err(INVALID),
                GemvForged => match self.kernel {
                    Some((width, _)) if width == c.k && n % 4 == 0 => {
                        (k / 32 * 34 / 4, n * (k / 32) * 34 / 4)
                    }
                    _ => return Err(INVALID),
                },
                GemvF32 => (k, n * k),
                _ => (n, n),
            };
            if n == 0
                || a == 0
                || d + n > len
                || x + a > len
                || y.checked_add(b).is_none_or(|end| end > len)
                || (d < x + a && x < d + n)
                || (d < y + b && y < d + n)
            {
                return Err(INVALID);
            }
        }
        if emissions != 1 {
            return Err(INVALID);
        }
        // SAFETY: all addresses, arithmetic, lifetimes and disjoint writes
        // checked above. Workers publish completion before this call returns.
        let rc = unsafe {
            oxe_team_run(
                self.ptr,
                ring.as_ptr(),
                plan.as_ptr(),
                plan.len() as u32,
                steps,
                data.as_mut_ptr(),
                self.kernel.map(|v| v.1),
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(rc)
        }
    }
}
impl Drop for Team {
    fn drop(&mut self) {
        // SAFETY: unique live team, all synchronous calls have finished.
        unsafe { oxe_team_destroy(self.ptr) }
    }
}
/// Reusable RMSNorm, projection, rotary and residual tape. Arena layout
/// follows oxe_engine.h. The final rows*n words of the required span are output.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Layer {
    pub rows: u32,
    pub k: u32,
    pub n: u32,
    pub cluster: u32,
}
unsafe extern "C" {
    fn oxe_team_layer(team: *mut c_void, plan: *const Layer, data: *mut f32, words: usize) -> i32;
}
impl Team {
    pub fn layer(&mut self, plan: &Layer, data: &mut [f32]) -> Result<(), i32> {
        // SAFETY: exclusive team and arena, lengths checked before dispatch.
        // All participating workers finish before either borrow expires.
        match unsafe { oxe_team_layer(self.ptr, plan, data.as_mut_ptr(), data.len()) } {
            0 => Ok(()),
            e => Err(e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CANCELLED;
    use Op::*;
    fn cmd(op: Op, dst: u32, x: u32, y: u32) -> Command {
        Command {
            op,
            dst,
            x,
            y,
            n: 4,
            k: 4,
        }
    }
    const REPS: usize = 200;
    #[test]
    fn stream() {
        let mut ring = OxeBurstRing::default();
        ring.write_idx
            .store(u32::MAX - 50, std::sync::atomic::Ordering::Relaxed);
        ring.read_idx
            .store(u32::MAX - 50, std::sync::atomic::Ordering::Relaxed);
        let (mut tx, mut rx) = ring.split();
        let plan = [
            cmd(GemvF32, 20, 0, 4),
            cmd(RmsNorm, 24, 20, 0),
            cmd(Rope, 28, 24, 0),
            cmd(ResidualAdd, 32, 28, 0),
            cmd(SwiGlu, 36, 32, 0),
            cmd(Barrier, 0, 0, 0),
            cmd(Argmax, 0, 36, 0),
            cmd(EmitToken, 0, 0, 0),
        ];
        let mut v = [0f32; 40];
        for (i, x) in v[..20].iter_mut().enumerate() {
            *x = (i as f32 % 7. - 3.) * 0.25;
        }
        let mut r = v;
        for i in 0..4 {
            for j in 0..4 {
                r[20 + i] += r[j] * r[4 + i * 4 + j]
            }
        }
        let inv = 1. / (r[20..24].iter().map(|x| x * x).sum::<f32>() / 4. + 1e-5).sqrt();
        for i in 0..4 {
            r[24 + i] = r[20 + i] * inv * r[i];
        }
        for i in [0, 2] {
            r[28 + i] = r[24 + i] * r[i] - r[25 + i] * r[i + 1];
            r[29 + i] = r[24 + i] * r[i + 1] + r[25 + i] * r[i];
        }
        let mut best = 0;
        for i in 0..4 {
            r[32 + i] = r[28 + i] + r[i];
            r[36 + i] = r[32 + i] / (1. + (-r[32 + i]).exp()) * r[i];
            if r[36 + i] > r[36 + best] {
                best = i
            }
        }
        std::thread::scope(|s| {
            let h = s.spawn(move || {
                let mut team = Team::new(4).unwrap();
                assert_eq!(team.run(&mut tx, &plan, 0, &mut v), Err(INVALID));
                for _ in 0..REPS {
                    team.run(&mut tx, &plan, 64, &mut v).unwrap();
                    assert_eq!(v.map(f32::to_bits), r.map(f32::to_bits));
                }
                loop {
                    match team.run(&mut tx, &plan, 64, &mut v) {
                        Ok(()) => (),
                        Err(e) => {
                            assert_eq!(e, CANCELLED);
                            break;
                        }
                    }
                }
            });
            for _ in 0..REPS * 64 + 3 {
                loop {
                    if let Some(tok) = rx.pop() {
                        assert_eq!(tok.token_id, best as u32);
                        break;
                    }
                    assert!(!h.is_finished());
                    std::hint::spin_loop()
                }
            }
            rx.cancel();
        });
    }
}

#[cfg(all(test, feature = "forge", target_arch = "aarch64"))]
#[test]
fn packed_burst() {
    // Unit activation and row-constant Q8_0 weights with binary16 scales of one.
    for k in [2048, 2560] {
        let b = k / 32;
        let row = b * 34;
        let n = 16;
        let mut bytes = vec![1u8; row * (n + 1)];
        for block in bytes[..row].as_chunks_mut::<34>().0 {
            block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        }
        for (idx, panel) in bytes[row..].as_chunks_mut::<136>().0.iter_mut().enumerate() {
            for i in 0..4 {
                panel[2 * i..2 * i + 2].copy_from_slice(&0x3c00u16.to_le_bytes());
                for group in 0..4 {
                    let start = 8 + group * 32 + i * 8;
                    panel[start..start + 8].fill((4 * (idx / b) + i) as u8);
                }
            }
        }
        let mut buf: Vec<_> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| f32::from_le_bytes(*v))
            .collect();
        let d = buf.len();
        buf.resize(d + n, 0.);
        let gemv = Command {
            op: Op::GemvForged,
            dst: d as u32,
            x: 0,
            y: (row / 4) as u32,
            n: n as u32,
            k: k as u32,
        };
        let plan = [
            gemv,
            Command {
                op: Op::Argmax,
                x: d as u32,
                ..gemv
            },
            Command {
                op: Op::EmitToken,
                ..gemv
            },
        ];
        let mut team = Team::new(4).unwrap();
        let mut ring = OxeBurstRing::default();
        let (mut tx, mut rx) = ring.split();
        assert_eq!(team.run(&mut tx, &plan, 1, &mut buf), Err(INVALID));
        team.bind_q8(k as u32).unwrap();
        team.run(&mut tx, &plan, 64, &mut buf).unwrap();
        for _ in 0..64 {
            assert_eq!(rx.pop().unwrap().token_id, 15)
        }
        for i in 0..n {
            assert_eq!(buf[d + i], (k * i) as f32);
        }
    }
}
