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
