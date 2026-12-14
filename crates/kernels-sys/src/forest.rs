//! Costing shared by the resident and streaming CPU verifiers.
use std::sync::OnceLock;

pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXE_ROUTE_FOREST").as_deref() == Ok("on"))
}

/// Maximize expected tokens/time over all topologically closed prefixes. In
/// units of one expert DDR read, SSD costs another 16 reads (BW/BW_ssd),
/// one lane's compute costs one read and fixed layer work costs two root
/// sets. The common expert size cancels. Compare whole prefixes so a shared
/// later sibling can amortize an expensive earlier one.
pub fn priced_width<I: IntoIterator<Item = i32>>(
    survival: &[f32],
    mut routes: impl FnMut(usize) -> I,
    mut resident: impl FnMut(usize) -> bool,
) -> usize {
    let mut seen = [0u64; 4];
    let mut cost = 0;
    let mut gain = 0.0;
    let mut best = 0.0;
    let mut width = 1;
    for (lane, &s) in survival.iter().enumerate() {
        if !(0.0..=1.0).contains(&s) {
            return survival.len();
        }
        gain += if lane == 0 { 1.0 } else { s };
        cost += 1;
        for id in routes(lane) {
            let Some(word) = seen.get_mut((id as usize) >> 6) else {
                return survival.len();
            };
            let bit = 1u64 << (id & 63);
            if *word & bit == 0 {
                *word |= bit;
                cost += 1 + 16 * i32::from(!resident(id as usize));
                if lane == 0 {
                    cost += 2;
                }
            }
        }
        let score = gain / cost as f32;
        if score >= best {
            best = score;
            width = lane + 1;
        }
    }
    width
}

#[test]
fn price_shared_cold_and_invalid() {
    let routes = [[0, 63, 64, 255], [0, 63, 64, 255], [1, 2, 3, 4]];
    let price = |s: f32, warm: bool| {
        priced_width(&[1., 0.14, s], |i| routes[i], |e| warm || e == 0 || e >= 63)
    };
    assert_eq!(price(0.14, true), 2);
    assert_eq!(price(0.9, true), 3);
    assert_eq!(price(0.9, false), 2);
    assert_eq!(price(f32::NAN, false), 3);
    assert_eq!(priced_width(&[1., 0.], |i| [i as i32], |_| true), 1);
    assert_eq!(priced_width(&[1., 0.], |_| [-1], |_| true), 2);
}
