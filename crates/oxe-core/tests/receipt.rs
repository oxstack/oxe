use oxe_core::{receipt::*, Mode::Strict};
const CLASS: Class = Class {
    format: 1,
    stride_align: 16,
    feature_mask: 1,
    tier: 2,
};
fn entry(first: u32, last: u32) -> Entry {
    Entry {
        interval: Interval {
            class: CLASS,
            first,
            last,
        },
        route: Route {
            kernel: KernelId(1.try_into().unwrap()),
            tail: KernelId(2.try_into().unwrap()),
            tile_rows: 32.try_into().unwrap(),
            backend: Stage::Npu,
            requires_store: true,
            slots: 2,
        },
    }
}
#[test]
fn coverage() {
    let domain = [entry(1, u32::MAX).interval];
    for split in [2, 3, 320, u32::MAX - 1] {
        for offset in 0..=2 {
            let entries = vec![entry(split, u32::MAX), entry(1, split - 1 + offset)];
            assert_eq!(
                CoverageTable::verify_coverage(&domain, entries).is_ok(),
                offset == 0
            );
        }
    }
    assert!(CoverageTable::verify_coverage(&[], vec![]).is_err());
}
#[test]
fn injected_traps() {
    let e = entry(1, 320);
    let table = CoverageTable::verify_coverage(&[e.interval], vec![e]).unwrap();
    let ids = [e.route.kernel, e.route.tail];
    let good = RouteReceipt {
        kernel_ids: &ids,
        useful_rows: 319,
        padded_rows: 1,
        tile_count: 10,
        mapped_bytes: 1024,
        copied_bytes: 0,
        rpc_count: 1,
        scalar_fallbacks: 0,
        mode: Strict,
        backend_stages: &[Stage::Npu, Stage::CpmStore],
        fallback_reason: None,
        compact: false,
        available_slots: 2,
    };
    good.assert_zero_fallbacks(&table, CLASS, 319, Strict);
    use Fallback::*;
    for (active, receipt, reason) in [
        (
            321,
            RouteReceipt {
                useful_rows: 321,
                padded_rows: 31,
                tile_count: 11,
                ..good
            },
            ActiveLimit,
        ),
        (
            319,
            RouteReceipt {
                compact: true,
                ..good
            },
            Compact,
        ),
        (
            319,
            RouteReceipt {
                backend_stages: &[Stage::Npu],
                ..good
            },
            MissingStore,
        ),
        (
            319,
            RouteReceipt {
                available_slots: 1,
                ..good
            },
            Slots,
        ),
        (
            319,
            RouteReceipt {
                scalar_fallbacks: 1,
                ..good
            },
            Scalar,
        ),
        (
            319,
            RouteReceipt {
                kernel_ids: &ids[..1],
                ..good
            },
            Unqualified,
        ),
        (
            319,
            RouteReceipt {
                fallback_reason: Some(Slots),
                ..good
            },
            Slots,
        ),
    ] {
        assert_eq!(receipt.check(&table, CLASS, active, Strict), Err(reason));
        assert!(std::panic::catch_unwind(
            || receipt.assert_zero_fallbacks(&table, CLASS, active, Strict)
        )
        .is_err());
    }
}
