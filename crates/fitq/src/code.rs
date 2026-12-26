// SPDX-License-Identifier: MIT
use crate::{invalid, Result};

pub const K0: [u32; 4] = [0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423];
pub const K1: [u32; 4] = [0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37];
pub const SYAV: [u32; 4] = [0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED];
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CodeSpec {
    pub l: usize,
    pub b: usize,
    pub fine: usize,
    pub nibbles: usize,
    pub coarse_scale: u8,
    pub delta: u8,
    pub centre: f32,
    pub unit: f32,
    pub offset: i32,
    pub tile_bytes: usize,
}
macro_rules! codes {
    ($($id:ident $name:literal $b:literal $f:literal $q:literal $sc:literal
       $delta:literal $c:literal $u:literal $d:literal;)*) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        #[repr(u32)]
        pub enum CodeId { $($id,)* }

        impl CodeId {
            pub const ALL: &'static [Self] = &[$(Self::$id,)*];
            pub fn name(self) -> &'static str {
                match self { $(Self::$id => $name,)* }
            }
            pub fn spec(self) -> CodeSpec {
                match self {
                    $(Self::$id => CodeSpec {
                        l: if $b == 6 { 24 } else { 32 },
                        b: $b, fine: $f, nibbles: $q, coarse_scale: $sc, delta: $delta,
                        centre: $c, unit: f32::from_bits($u), offset: $d,
                        tile_bytes: 8 * ($b + 4 * $f),
                    },)*
                }
            }
        }
        impl std::str::FromStr for CodeId {
            type Err = std::io::Error;
            fn from_str(s: &str) -> Result<Self> {
                match s {
                    $($name => Ok(Self::$id),)*
                    "fq0p5" | "fq0p75" | "fq1" | "fq1p25" | "fq1p5" | "fq1p75" =>
                        Err(std::io::Error::new(std::io::ErrorKind::Unsupported,
                            "sub-2-bit FITQ lacks normative vectors")),
                    _ => Err(invalid()),
                }
            }
        }
    };
}
// Order is the native kernel ABI. Plain8 is raw row-major, not a trellis.
// ID, name, coarse bits/step, fine bits/lane, Q, coarse scale, delta, centre, unit bits, d.
codes! {
 Fq2 "fq2" 8 0 3 1 0 22.5 0x3E004030 0;
 Fq2p5 "fq2p5" 10 0 3 1 0 22.5 0x3E05617A 0;
 Fq3 "fq3" 8 1 2 1 8 19.0 0x3E18A01C 0;
 Fq3p5 "fq3p5" 6 2 2 1 4 21.0 0x3E14F4B8 0;
 Fq4 "fq4" 8 2 3 1 4 28.5 0x3DF62ACF 0;
 Fq4p5 "fq4p5" 10 2 3 1 4 28.5 0x3DFCE181 0;
 Fq5 "fq5" 8 3 3 4 7 114.5 0x3D073D59 128;
 Fq5p5 "fq5p5" 6 4 3 3 4 97.5 0x3D1DDC2B 128;
 Fq6 "fq6" 8 4 4 3 4 120.0 0x3D116618 120;
 Plain8 "plain8" 32 0 0 1 0 128.0 0x3F800000 128;
 T2 "t2" 8 0 0 1 0 126.35547 0x3C99E99B 128;
 T2p5 "t2p5" 10 0 0 1 0 126.35547 0x3CA84241 128;
 T3 "t3" 12 0 0 1 0 126.35547 0x3CAB35F1 128;
 T3p5 "t3p5" 6 2 2 1 4 21.0 0x3E14F4B8 0;
 T4 "t4" 8 2 3 1 4 28.5 0x3DF62ACF 0;
 T5 "t5" 8 3 3 4 7 114.5 0x3D073D59 128;
 T6 "t6" 8 4 3 4 3 112.5 0x3D16A4F8 128;
 T1p5 "t1p5" 6 0 0 1 0 126.35547 0x3C99E99B 128;
}

impl CodeId {
    /// Trellis wire numbers are independent of the native dispatch table.
    pub fn code_id(self) -> Option<u32> {
        Some(match self {
            Self::T1p5 => 7,
            Self::T2 => 0,
            Self::T2p5 => 1,
            Self::T3 => 2,
            Self::T3p5 => 3,
            Self::T4 => 4,
            Self::T5 => 5,
            Self::T6 => 6,
            _ => return None,
        })
    }
}

impl CodeId {
    /// Keep the default quality-gated conversion ladder independent of RCO.
    pub(crate) const PACK: [Self; 3] = [Self::Fq3p5, Self::Fq4, Self::Fq6];
    /// Input-major codes shared by the native CPU and NPU paths.
    pub const RCO: [Self; 6] = [
        Self::Fq2,
        Self::Fq2p5,
        Self::Fq3,
        Self::Fq3p5,
        Self::Fq4,
        Self::Fq6,
    ];
}
