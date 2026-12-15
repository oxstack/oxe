//! Continuous ATD feature extraction. This supplies encoder input only.
//! Input clock is mono PCM16 at 24 kHz, feature clock is 16 kHz.
use std::{
    array::from_fn,
    collections::VecDeque,
    f32::consts::{PI, TAU},
};

const WINDOW: usize = 400;
const HOP: usize = 160;
const BINS: usize = WINDOW / 2 + 1;
const MELS: usize = 128;
const TAPS: usize = 49;
const HISTORY: usize = 300;
pub type Frame = [f32; MELS];

pub(crate) fn resampler(phase: f32, cutoff: f32) -> [f32; TAPS] {
    // Causal polyphase low-pass with 24 source samples of fixed delay.
    let mut taps: [f32; TAPS] = from_fn(|i| {
        let x = i as f32 - 24. + phase;
        let omega = cutoff * PI;
        let sinc = if x == 0. {
            cutoff
        } else {
            (x * omega).sin() / (x * PI)
        };
        sinc * (0.5 + 0.5 * (PI * x / 24.).cos())
    });
    let sum = taps.iter().sum::<f32>();
    for t in &mut taps {
        *t /= sum;
    }
    taps
}

fn slaney() -> Vec<Vec<(usize, f32)>> {
    let step = 6.4f32.ln() / 27.;
    let top = 15. + 8f32.ln() / step;
    let hz = |i: usize| {
        let m = i as f32 * top / (MELS + 1) as f32;
        if m < 15. {
            m * 1000. / 15.
        } else {
            1000. * ((m - 15.) * step).exp()
        }
    };
    (0..MELS)
        .map(|j| {
            let (left, center, right) = (hz(j), hz(j + 1), hz(j + 2));
            (0..BINS)
                .filter_map(|i| {
                    let f = i as f32 * 40.;
                    let h = ((f - left) / (center - left)).min((right - f) / (right - center));
                    (h > 0.).then_some((i, h * 2. / (right - left)))
                })
                .collect()
        })
        .collect()
}

pub struct Listener {
    phases: [[f32; TAPS]; 2],
    delay: [f32; TAPS],
    source_phase: usize,
    basis: Vec<[f32; 2]>,
    filters: Vec<Vec<(usize, f32)>>,
    input: Vec<f32>,
    history: VecDeque<Frame>,
    frames: usize,
}
impl Default for Listener {
    fn default() -> Self {
        // Fold periodic Hann into the fixed 400-point real DFT basis.
        let basis = (0..BINS * WINDOW)
            .map(|idx| {
                let t = idx % WINDOW;
                let k = idx / WINDOW;
                let w = 0.5 - 0.5 * (TAU * t as f32 / WINDOW as f32).cos();
                let (s, c) = (TAU * ((k * t) % WINDOW) as f32 / WINDOW as f32).sin_cos();
                [w * c, w * s]
            })
            .collect();
        Self {
            phases: [resampler(0.5, 0.625), resampler(0., 0.625)],
            delay: [0.; TAPS],
            source_phase: 0,
            basis,
            filters: slaney(),
            input: Vec::with_capacity(WINDOW),
            history: VecDeque::with_capacity(HISTORY),
            frames: 0,
        }
    }
}
impl Listener {
    pub fn clear(&mut self) {
        self.delay.fill(0.);
        self.source_phase = 0;
        self.input.clear();
        self.history.clear();
        self.frames = 0;
    }
    /// Pass complete PCM16LE samples. No packet-level padding or normalization.
    pub fn append(&mut self, pcm: &[[u8; 2]], mut tick: impl FnMut(&VecDeque<Frame>)) {
        for &sample in pcm {
            self.delay.rotate_left(1);
            self.delay[TAPS - 1] = i16::from_le_bytes(sample) as f32 / 32768.;
            self.source_phase = (self.source_phase + 1) % 3;
            if self.source_phase == 1 {
                continue;
            }
            let taps = &self.phases[usize::from(self.source_phase == 0)];
            let x = self.delay.iter().zip(taps).map(|(x, t)| x * t).sum();
            self.input.push(x);
            if self.input.len() == WINDOW {
                let frame = self.mel();
                if self.history.len() == HISTORY {
                    self.history.pop_front();
                }
                self.history.push_back(frame);
                self.input.drain(..HOP);
                self.frames += 1;
                if self.frames.is_multiple_of(32) {
                    tick(&self.history);
                }
            }
        }
    }
    pub fn frames(&self) -> usize {
        self.frames
    }
    fn mel(&self) -> Frame {
        let mut power = [0.; BINS];
        for (p, bin) in power.iter_mut().zip(self.basis.as_chunks::<WINDOW>().0) {
            let (mut real, mut imag) = (0., 0.);
            for (x, [c, s]) in self.input.iter().zip(bin) {
                real += x * c;
                imag += x * s;
            }
            *p = real * real + imag * imag;
        }
        from_fn(|i| {
            let v = self.filters[i]
                .iter()
                .map(|&(k, w)| power[k] * w)
                .sum::<f32>();
            (v.max(1e-10).log10().max(-6.558_402_5) + 4.) * 0.25
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn timing_and_silence() {
        let mut l = Listener::default();
        l.append(&vec![[0; 2]; 8039], |_| panic!());
        assert_eq!(l.frames(), 31);
        let mut ticks = 0;
        l.append(&vec![[0; 2]; 7681], |window| {
            ticks += 1;
            assert!(window
                .back()
                .unwrap()
                .iter()
                .all(|&x| (x + 0.63960063).abs() < 1e-6));
        });
        assert_eq!(ticks, 2);
        assert_eq!(l.frames(), 64);
    }
    #[test]
    fn split_waveform() {
        let mut l = Listener::default();
        let pcm: Vec<_> = (0..80000)
            .map(|i| ((TAU * i as f32 / 24.).sin() * 15000.) as i16)
            .map(i16::to_le_bytes)
            .collect();
        l.append(&pcm, |_| {});
        assert_eq!(l.history.len(), 300);
        let reference = l.history.clone();
        let peak = reference[0]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(peak > 1.);
        l.clear();
        for packet in pcm.chunks(433) {
            l.append(packet, |_| {});
        }
        assert_eq!(l.history, reference);
    }
}
