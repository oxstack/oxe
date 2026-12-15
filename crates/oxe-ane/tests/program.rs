use oxe_ane::{f16, hwx, Chip, Program};
use sha2::{Digest, Sha256};

#[test]
fn upstream_matvec_headers_and_load_sections() {
    for (chip, head, digest) in [
        (
            Chip::H13,
            4736,
            "80f84c83a0907ba57b3fc626b7145fb615baa33ec49af7c33ac3f330f68d0e8b",
        ),
        (
            Chip::H14,
            4672,
            "e539e0cebce90180ffac54afe05e6cc45fc2bac41255c25f1ed997c77cc097a4",
        ),
    ] {
        let p = Program::new(chip, 1, 1, &[f16::ONE]).unwrap();
        let image = p.anec();
        assert_eq!(image.len(), head + chip.width().pow(2) * 2);
        assert_eq!(format!("{:x}", Sha256::digest(&image[..head])), digest);
        if let Some(sections) = hwx::sections(&p) {
            for (id, data) in sections {
                let expected = match id {
                    1 => "b4b1717c22f2a607baef8b0d3b3e59650def94b24c8eadfc5b5a5dacee0428fc",
                    2 => {
                        assert_eq!(data, image[head..]);
                        continue;
                    }
                    3 => "0f25e1c91686fa69a8adac4aa755096662cae6dc7e4340434dd803150eaef5a2",
                    4 => "bbb4541c3e46eb6dc9fd14690291f155fbd427118a3d25ce3836729e4457d7d8",
                    5 => "e1b5d004fbc7d729f6915d4c727a276bb4f1f2ead1b9b20c17897aa995d0e42d",
                    7 => "02a3a53b9f5e2792550500dfccc9157ffb3a3038193808728f960d774eccab36",
                    _ => panic!(),
                };
                assert_eq!(
                    format!("{:x}", Sha256::digest(data)),
                    expected,
                    "section {id}"
                );
            }
        }
    }
}

#[test]
fn interleaved_weights() {
    let weights: Vec<_> = (0..256 * 256)
        .map(|i| {
            let k = i / 256;
            let n = i % 256;
            f16::from_f32(((4 * n + k % 4) % 32 * 2 - 31) as f32 / 32.)
        })
        .collect();
    let p = Program::new(Chip::H14, 256, 256, &weights).unwrap();
    assert_eq!(
        format!("{:x}", Sha256::digest(&p.anec()[4672..])),
        "b5838c5c70cab1156c8c5be5c3c87b5ce2c15a22fdf35aa380b09e8c80030b77"
    );
    let weights: Vec<_> = (0..512).map(|n| f16::from_f32(n as f32)).collect();
    let p = Program::new(Chip::H13, 1, 512, &weights).unwrap();
    for (plane, n) in [0, 256, 16, 272, 32, 288].into_iter().enumerate() {
        assert_eq!(p.packed()[plane * 8192..][..16], weights[n..n + 16]);
    }
}

#[test]
fn h14_chained_panels() {
    for (d, n) in [(1024, 512), (2048, 256)] {
        let mut w = vec![f16::ZERO; d * d];
        for c in 0..d {
            w[3 * d + c] = f16::from_f32(c as f32);
        }
        let p = Program::h14(256, d, &w).unwrap();
        let size = 256 * d * 2;
        assert_eq!(p.surface_size(), size);
        let sections = hwx::sections(&p).unwrap();
        let words = |i: usize| {
            sections[i]
                .1
                .as_chunks::<4>()
                .0
                .iter()
                .map(|a| u32::from_le_bytes(*a) as usize)
                .collect::<Vec<_>>()
        };
        let generic = words(0);
        assert_eq!([generic[138], generic[150]], [size; 2]);
        let desc = words(2);
        assert_eq!(words(5)[3], 1 + d / n);
        assert_eq!(words(5)[8], desc.len() * 4);
        let mut pos = 4;
        assert_eq!(desc[pos] >> 16, 39);
        for panel in 0..d / n {
            pos = (pos + (desc[pos] >> 16)).next_multiple_of(4);
            assert_eq!(desc[pos] & 0xffff, panel + 1);
            let end = pos + (desc[pos] >> 16);
            assert_eq!(
                &desc[end - 6..end],
                &[
                    0x20808642,
                    panel * n * d * 2,
                    0,
                    0x22008542,
                    panel * n * 2,
                    0
                ]
            );
            // Physical order within each KDMA plane, independent of Emu.
            for block in 0..n / 16 {
                let col = panel * n + (block % (n / 256)) * 256 + block / (n / 256) * 16;
                let at = panel * n * d + block * d * 16 + 3 * 16;
                assert_eq!(p.packed()[at..at + 16], w[3 * d + col..3 * d + col + 16]);
            }
        }
        assert_eq!(pos + (desc[pos] >> 16), desc.len());
    }
}
