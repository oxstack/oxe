//! Run with python3 crates/gpu/tools/run_gqa_probe.py on Linux.
//! Set OXE_VK_ATTN=1 and OXE_VK_ATTN_F16=1 to require mixed GQA16.
#[allow(dead_code, unused_imports)]
#[path = "../../model/src/vk_attn.rs"]
mod vk_attn;
use oxn::tiles::{f32_to_half, half_to_f32};

fn main() {
    let mut engine = vk_attn::VkGqaAttn::open().unwrap();
    if std::env::var("OXE_VK_ATTN_F16").as_deref() == Ok("1") {
        assert!(vk_attn::mixed_gqa16_active(), "mixed pipeline unavailable");
    }
    for ratio in [1, 4, 8, 16] {
        // vk_attn accepts groups of 6 or multiples of 8. Replicate queries
        // for smaller logical groups and check every physical output lane.
        let group = ratio.max(8);
        for len in [1, 2, 16, 64, 512, 2048] {
            let h = group * 2;
            let mut q = vec![0.; h * 128];
            for head in 0..h {
                q[head * 128] = (head % ratio + 1) as f32;
            }
            let stride = len + 3;
            let mut k = vec![0u16; 2 * stride * 128];
            let mut v = vec![0x7e00u16; 2 * stride * 128];
            for channel in 0..256 {
                for t in 0..len {
                    v[channel * stride + t] =
                        f32_to_half(((channel % 31) as f32 - 15. + (t % 2) as f32) / 32.);
                }
            }
            for varied in [false, true] {
                if varied {
                    for g in 0..2 {
                        for t in 0..len {
                            k[(g * stride + t) * 128] = f32_to_half((t % 2) as f32);
                        }
                    }
                }
                let mut out = vec![f32::NAN; h * 128];
                // SAFETY: two KV heads, contiguous K rows and transposed V.
                // The synchronous call retains no borrow of these slices.
                unsafe {
                    engine
                        .run_gqa_f16_vt(
                            1,
                            h,
                            2,
                            len,
                            len - 1,
                            0.125,
                            q.as_ptr(),
                            k.as_ptr(),
                            stride * 128,
                            v.as_ptr(),
                            stride,
                            out.as_mut_ptr(),
                        )
                        .unwrap();
                }
                let mut max = 0f32;
                for (i, &value) in out.iter().enumerate() {
                    let base = (i / (128 * group) * 128 + i % 128) * stride;
                    let p = if varied {
                        (q[i / 128 * 128] * 0.125).exp()
                    } else {
                        1.
                    };
                    let mut expected = half_to_f32(v[base]);
                    if len > 1 {
                        expected = (expected + half_to_f32(v[base + 1]) * p) / (1. + p);
                    }
                    assert!(
                        value.to_bits() & 0x7f800000 != 0x7f800000,
                        "non-finite output at {i}"
                    );
                    max = max.max((value - expected).abs());
                }
                eprintln!("ratio={ratio} physical={group} kv={len} varied={varied} max={max}");
                assert!(max <= if varied { 0.0005 } else { 0. });
            }
        }
    }
}
