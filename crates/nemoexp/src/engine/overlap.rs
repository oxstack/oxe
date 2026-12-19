use super::Lane;
use crate::descriptor::Mixer;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    On,
    Auto,
}

impl Mode {
    pub(super) fn read(key: &str) -> crate::Result<Self> {
        match std::env::var(key)
            .map(|v| v.trim().to_ascii_lowercase())
            .as_deref()
        {
            Err(std::env::VarError::NotPresent) | Ok("" | "0" | "false" | "off") => Ok(Self::Off),
            Ok("1" | "true" | "on") => Ok(Self::On),
            Ok("auto") => Ok(Self::Auto),
            _ => Err(format!("expected {key}=0, 1 or auto")),
        }
    }
}

impl std::fmt::Display for Mode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Off => "false",
            Self::On => "true",
            Self::Auto => "auto",
        })
    }
}

#[derive(Default)]
pub(crate) struct Controller([[Bucket; 2]; 6]);

#[derive(Default)]
struct Bucket {
    ns: [f64; 2],
    samples: u64,
}

impl Bucket {
    fn choose(&self) -> bool {
        // Alternate three pairs, then sample the other arm once per 64 blocks.
        if self.samples < 6 {
            return self.samples % 2 == 1;
        }
        (self.ns[1] < self.ns[0]) ^ self.samples.is_multiple_of(64)
    }

    fn observe(&mut self, overlap: bool, ns: u128) {
        let mean = &mut self.ns[usize::from(overlap)];
        let sample = ns.max(1) as f64;
        *mean = if *mean == 0. {
            sample
        } else {
            0.8 * *mean + 0.2 * sample
        };
        self.samples += 1;
    }
}

pub(crate) struct Schedule<'a> {
    pub overlap: bool,
    pub lane: Option<&'a Lane>,
    bucket: Option<&'a mut Bucket>,
}

impl Schedule<'_> {
    pub fn observe(self, ns: u128) {
        if let Some(bucket) = self.bucket {
            bucket.observe(self.overlap, ns);
        }
    }
}

impl Controller {
    pub fn schedule<'a>(
        &'a mut self,
        shared: &'a crate::NemoShared,
        rows: usize,
        mixer: Mixer,
        verifying: bool,
    ) -> Schedule<'a> {
        let lane = shared.lane.as_ref().filter(|_| rows <= 2);
        let mode = match (shared.expert_overlap, lane) {
            (Mode::Off, Some(l)) => l.mode,
            (mode, _) => mode,
        };
        let eligible = rows <= 8 || (verifying && rows <= super::MAX_VERIFY_ROWS);
        let mut overlap = mode == Mode::On && eligible;
        let bucket = if mode == Mode::Auto && eligible {
            let index = match rows {
                1 => 0,
                2 => 1,
                3..=4 => 2,
                5..=8 => 3,
                9..=16 => 4,
                _ => 5,
            };
            let bucket = &mut self.0[index][usize::from(mixer == Mixer::Dsa)];
            overlap = bucket.choose();
            Some(bucket)
        } else {
            None
        };
        Schedule {
            overlap,
            lane,
            bucket,
        }
    }
}

#[test]
fn learns_both_directions_and_reprobes() {
    for faster in [false, true] {
        let mut b = Bucket::default();
        for i in 0..200 {
            let arm = b.choose();
            assert_eq!(
                arm,
                if i < 6 {
                    i % 2 == 1
                } else {
                    faster ^ (i % 64 == 0)
                }
            );
            b.observe(arm, if arm == faster { 100 } else { 200 });
        }
        for _ in 0..128 {
            let arm = b.choose();
            b.observe(arm, if arm == faster { 400 } else { 100 });
        }
        assert_ne!(b.choose(), faster);
    }
}
