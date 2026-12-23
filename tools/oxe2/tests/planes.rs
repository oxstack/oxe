//! OXF-3 is an external cache. OXE2 retains its reversible record format.
use oxe2::Expert;

#[test]
fn distinct_gate_up_down_planes_survive_reconstruction() {
    let mut planes = [11u8, 37, 93].map(|seed| vec![seed; 256 * 144]);
    for (plane, bytes) in planes.iter_mut().enumerate() {
        for (r, b) in bytes.as_chunks_mut::<144>().0.iter_mut().enumerate() {
            b[..4].fill(0);
            if r % 4 == 0 || plane == 2 {
                b[1] = 0x20;
            }
            b[143] = r as u8;
        }
    }
    let expert = Expert::new(256, 256, [12; 3], planes.each_ref().map(Vec::as_slice)).unwrap();
    let id = [3, 2, 9];
    let record = expert.pack(id);
    let verified = expert.verify(id, &record).unwrap();
    verified.check_reconstruction().unwrap();
    assert_eq!(record, expert.pack(id));
}
