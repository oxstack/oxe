// SPDX-License-Identifier: MIT
#![cfg(feature = "device")]

use oxn::{
    Backend, PowerProfile, CAP2_CAP_INFO, CAP2_POWER_PROFILE, CAP2_RING_DOORBELL, MAX_SLOTS,
};

#[test]
#[ignore = "requires a v73 device and CAP_INFO skeleton"]
fn live_queue_foundation() {
    let mut dev = oxn::device::Device::open(1).unwrap();
    let info = dev.cap_info().unwrap();
    assert_eq!((info.abi_version, info.struct_bytes), (1, 64));
    assert_eq!(info.max_slots as usize, MAX_SLOTS);
    assert_eq!(info.reserved_cmd_slots, 1);
    let required = CAP2_CAP_INFO | CAP2_POWER_PROFILE | CAP2_RING_DOORBELL;
    assert_eq!(info.cap_words[1] & required, required);
    for _ in 1..MAX_SLOTS {
        dev.alloc(0, 4096).unwrap();
    }
    assert!(dev.alloc(0, 4096).is_err());
    assert_eq!(
        dev.alloc_commands(0, 4096).unwrap().slot as usize,
        MAX_SLOTS - 1
    );
    for profile in [
        PowerProfile::PrefillBurst,
        PowerProfile::DecodeQuiet,
        PowerProfile::PrefillBurst,
    ] {
        dev.power_profile(profile).unwrap();
        dev.echo(19).unwrap();
        assert_eq!(dev.cap_info().unwrap(), info);
    }
    dev.close().unwrap();
}

#[test]
#[ignore = "requires a v73 device and a skeleton advertising column-major MoE output"]
fn live_moe_ycol_capability() {
    let mut dev = oxn::device::Device::open(1).unwrap();
    let info = dev.cap_info().unwrap();
    assert_ne!(info.cap_words[1] & oxn::CAP2_MOE_YCOL, 0);
    assert!(dev.supports_moe_ycol());
}

#[test]
#[ignore = "requires v73 ordered reduction"]
fn live_ordered_moe() {
    let mut dev = oxn::device::Device::open(1).unwrap();
    let y = dev.alloc(0, 32 * 2048 * 2).unwrap();
    let routes = dev.alloc(0, 4096).unwrap();
    let out = dev.alloc(0, 2 * 8192).unwrap();
    assert!(dev
        .moe_full_layer(0, y.slot, routes.slot, y.slot, 1)
        .is_err());
    assert!(dev
        .moe_full_layer(0, y.slot, routes.slot, out.slot, 3)
        .is_err());
    let weights = [0.31f32, 0.17, 0., 0.09, 0.07, 0.23, 0.11, 0.02];
    let rows = [31usize, 0, 5, 16, 8, 7, 1, 22];
    // SAFETY: distinct page-aligned mappings, each initialized within the
    // requested extent, no in-flight work during host access.
    unsafe {
        for i in 0..65536 {
            let bits = [0x3c00u16, 0xc000, 0x0001, 0x3800, 0x4400][i % 5];
            y.ptr.cast::<u16>().add(i).write(bits);
        }
        routes.ptr.write_bytes(0, 4096);
        for (j, row) in rows.into_iter().enumerate() {
            let p = routes.ptr.cast::<u32>();
            p.add(j).write(((row / 2) * 128 + row % 2) as u32);
            p.add(8 + j).write(weights[j].to_bits());
        }
    }
    dev.moe_full_layer(0, y.slot, routes.slot, out.slot, 2)
        .unwrap();
    for i in 0..2048 {
        let mut sum = 0f32;
        for (row, w) in rows.into_iter().zip(weights) {
            let idx = i / 32 * 1024 + row / 2 * 64 + i % 32 * 2 + row % 2;
            sum += [1., -2., f32::from_bits(103 << 23), 0.5, 4.][idx % 5] * w;
        }
        // SAFETY: synchronous completion initialized both output rows.
        unsafe {
            assert_eq!(
                out.ptr.cast::<u32>().add(i).read(),
                sum.to_bits(),
                "column {i}"
            );
            assert_eq!(out.ptr.cast::<u32>().add(2048 + i).read(), 0);
        }
    }
    dev.close().unwrap();
}

#[test]
#[ignore = "requires v73 with 8 MiB VTCM"]
fn live_draft_survives_small_gdp() {
    use oxn::vdraft_v2::*;
    let mut payload = vec![0x88; VDRAFT_PAYLOAD_BYTES];
    for m in VDRAFT_MATRICES {
        for scale in payload[m.scales_off..][..m.rows * m.cols / 16]
            .as_chunks_mut::<2>()
            .0
        {
            scale.copy_from_slice(&0x2000u16.to_le_bytes());
        }
    }
    for norm in payload[VDRAFT_PACKED_BYTES..].as_chunks_mut::<4>().0 {
        norm.copy_from_slice(&1f32.to_le_bytes());
    }
    let pack =
        OxvdPack::from_payload_and_vocab(&payload, std::array::from_fn(|i| i as u32)).unwrap();
    let mut dev = oxn::device::Device::open(1).unwrap();
    let bank = dev.alloc(0, payload.len().next_multiple_of(4096)).unwrap();
    let mut page = || {
        let buf = dev.alloc(0, 4096).unwrap();
        // SAFETY: fresh, exclusively owned page.
        unsafe { buf.ptr.write_bytes(0, 4096) };
        buf.slot
    };
    let p = oxn::NemoGdpParams {
        mixed_slot: page(),
        mixed_off: 0,
        ab_slot: page(),
        alpha_off: 0,
        beta_off: 128,
        state_in_slot: page(),
        state_in_off: 0,
        state_out_slot: page(),
        state_out_off: 0,
        out_slot: page(),
        out_off: 0,
        t: 1,
        h: 1,
        dk: 32,
        dv: 32,
        flags: 0,
    };
    // SAFETY: bank has payload.len() bytes and no outstanding submissions.
    unsafe {
        bank.ptr
            .copy_from_nonoverlapping(payload.as_ptr(), payload.len())
    };
    dev.vtcm_draft_load(0, bank.slot, 0, payload.len() as u32, Some(pack.checksum))
        .unwrap();
    dev.vtcm_draft_step(0, p.mixed_slot, 0, 4096, 1, 0).unwrap();
    dev.nemo_gdp(0, &p).unwrap();
    let state = dev.vtcm_draft_crc(0).unwrap();
    assert!(state.ok);
    assert_eq!((state.live_crc, state.kv_pos), (pack.checksum, 1));
    dev.vtcm_draft_step(0, p.mixed_slot, 0, 4096, 1, 0).unwrap();
    assert_eq!(dev.vtcm_draft_crc(0).unwrap().kv_pos, 2);
    dev.close().unwrap();
}
