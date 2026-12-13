//! Consumer-side admission using only the public, device-independent API.
use qwen4exp::oxe2_sparse::Expert;

#[test]
fn packed_pair_is_bound_to_the_selected_expert() {
    let mut gate = vec![0; 144 * 256];
    let mut up = gate.clone();
    let down = vec![0; 210 * 256];
    for row in [0, 7, 8, 255] {
        for (data, code) in [(&mut gate, 0x11), (&mut up, 0x22)] {
            let block = &mut data[row * 144..(row + 1) * 144];
            block[1] = 0x3c;
            block[4] = 1;
            block[16..].fill(code);
        }
    }
    let e = Expert::new(256, 256, [12, 12, 14], [&gate, &up, &down]).unwrap();
    let id = [39, 1, 255];
    let record = e.pack(id);
    assert_eq!(e.scan().silent, 252);
    assert_eq!(record.len(), 8192);
    assert_eq!((record[64], record[65], record[95]), (0x7e, 0xfe, 0x7f));
    assert!(e.verify([39, 1, 0], &record).is_err());
    let v = e.verify(id, &record).unwrap();
    v.check_reconstruction().unwrap();
    let (hidden, _) = v.evaluate(&[1.0; 256], true).unwrap();
    for (i, value) in hidden.iter().enumerate() {
        let expected: f32 = if [0, 7, 8, 255].contains(&i) {
            2048.0
        } else {
            0.0
        };
        assert_eq!(value.to_bits(), expected.to_bits());
    }
    let changed = Expert::new(256, 256, [12, 12, 14], [&up, &gate, &down]).unwrap();
    assert!(changed.verify(id, &record).is_err());
}
