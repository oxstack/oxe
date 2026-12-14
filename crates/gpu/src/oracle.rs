// Decode one scalar code at a time, independent of the packed shader.
fn oracle(q4: bool, w: &[u8], x: &[u8], r: usize) -> Vec<i32> {
    let mut result = vec![0; if q4 { 9 } else { 1 }];
    let offset = |i: usize| i / 8 * 64 + r * 8 + i % 8;
    for i in 0..256 {
        let a = x[4 + i] as i8 as i32;
        if q4 {
            let s = i / 32;
            let m = &w[32 + s * 12 + r % 4..];
            let meta = |j: usize| {
                if r < 4 {
                    m[j * 4] & 63
                } else {
                    ((m[j * 4] & 192) >> 2) | ((m[8] >> (j * 4)) & 15)
                }
            };
            let code = (w[128 + offset(i / 64 * 32 + i % 32)] >> (4 * (s % 2))) & 15;
            result[s] += a * code as i32 * meta(0) as i32;
            result[8] += a * meta(1) as i32;
        } else {
            let lo = w[144 + offset(i / 128 * 64 + i % 64)] >> (4 * (i / 64 % 2));
            let hi = w[1168 + offset(i / 128 * 32 + i % 32)] >> (2 * (i / 32 % 4));
            let code = ((lo & 15) | ((hi & 3) << 4)) as i32 - 32;
            result[0] += a * code * w[16 + i / 16 * 8 + r] as i8 as i32;
        }
    }
    result
}
