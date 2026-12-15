//! Minimal protobuf writer for Core ML Model.proto and MIL.proto. All names,
//! ranks and operations are fixed here. Only validated dimensions and weights
//! come from callers. NCHW width is the independent token axis.
use super::f16;

type Bytes = Vec<u8>;
fn var(mut n: usize) -> Bytes {
    let mut v = Vec::new();
    while n >= 128 {
        v.push(n as u8 | 128);
        n >>= 7;
    }
    v.push(n as u8);
    v
}
fn num(id: usize, n: usize) -> Bytes {
    [var(id * 8), var(n)].concat()
}
fn field(id: usize, data: impl AsRef<[u8]>) -> Bytes {
    let data = data.as_ref();
    let mut v = var(id * 8 + 2);
    v.extend(var(data.len()));
    v.extend_from_slice(data);
    v
}
fn entry(id: usize, key: &str, value: Bytes) -> Bytes {
    field(id, [field(1, key), field(2, value)].concat())
}
fn ty(dtype: usize, dims: &[usize]) -> Bytes {
    let mut t = [num(1, dtype), num(2, dims.len())].concat();
    for &d in dims {
        t.extend(field(3, field(1, num(1, d))))
    }
    field(1, t)
}
fn named(name: &str, dims: &[usize]) -> Bytes {
    [field(1, name), field(2, ty(10, dims))].concat()
}
fn val(dtype: usize, dims: &[usize], data: &[u8]) -> Bytes {
    let kind = match dtype {
        2 => 4,
        23 => 2,
        _ => 7,
    };
    [
        field(2, ty(dtype, dims)),
        field(3, field(1, field(kind, field(1, data)))),
    ]
    .concat()
}
fn op(kind: &str, out: &str, dims: &[usize], args: &[(&str, &str)], attrs: Bytes) -> Bytes {
    let mut o = field(1, kind);
    for &(k, v) in args {
        o.extend(entry(2, k, field(1, field(1, v))))
    }
    o.extend(field(3, named(out, dims)));
    o.extend(entry(5, "name", val(2, &[], out.as_bytes())));
    o.extend(attrs);
    field(3, o)
}
fn feature(name: &str, c: usize, m: usize) -> Bytes {
    let array = [num(1, 1), num(1, c), num(1, 1), num(1, m), num(2, 65552)].concat();
    [field(1, name), field(3, field(5, array))].concat()
}

pub(super) fn model(m: usize, k: usize, n: usize, weights: &[&[f16]], w8: bool) -> Bytes {
    let mut block = field(2, "y");
    for (name, dtype, dims, data) in [
        ("groups", 23, &[][..], &[1][..]),
        ("step", 23, &[2], &[1, 1]),
        ("pads", 23, &[4], &[0, 0, 0, 0]),
        ("valid", 2, &[], b"valid"),
    ] {
        block.extend(field(
            3,
            [
                field(1, "const"),
                field(3, [field(1, name), field(2, ty(dtype, dims))].concat()),
                entry(5, "name", val(2, &[], name.as_bytes())),
                entry(5, "val", val(dtype, dims, data)),
            ]
            .concat(),
        ));
    }
    let hidden = [1, n, 1, m];
    let output = if weights.len() == 1 { n } else { k };
    for (i, &w) in weights.iter().enumerate() {
        let (a, b) = if i == 2 { (n, k) } else { (k, n) };
        let dims = [b, a, 1, 1];
        let name = ["wg", "wu", "wd"][i];
        let constant = if w8 {
            let max = w.iter().map(|x| x.to_f32().abs()).fold(0f32, f32::max);
            let scale = f16::from_f32((max / 127.).max(f16::MIN_POSITIVE.to_f32()));
            let q: Vec<u8> = w
                .iter()
                .map(|x| (x.to_f32() / scale.to_f32()).round().clamp(-127., 127.) as i8 as u8)
                .collect();
            op(
                "constexpr_affine_dequantize",
                name,
                &dims,
                &[],
                [
                    entry(5, "quantized_data", val(21, &dims, &q)),
                    entry(5, "zero_point", val(21, &[], &[0])),
                    entry(5, "scale", val(10, &[], &scale.to_le_bytes())),
                    entry(5, "axis", val(23, &[], &[0])),
                ]
                .concat(),
            )
        } else {
            let data: Vec<_> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
            op(
                "const",
                name,
                &dims,
                &[],
                entry(5, "val", val(10, &dims, &data)),
            )
        };
        block.extend(constant);
        let dst = if weights.len() == 1 {
            "y"
        } else {
            ["gate", "up", "y"][i]
        };
        let src = if i == 2 { "prod" } else { "x" };
        block.extend(op(
            "conv",
            dst,
            &[1, b, 1, m],
            &[
                ("x", src),
                ("weight", name),
                ("groups", "groups"),
                ("strides", "step"),
                ("dilations", "step"),
                ("pad", "pads"),
                ("pad_type", "valid"),
            ],
            vec![],
        ));
        if i == 1 {
            block.extend(op("silu", "act", &hidden, &[("x", "gate")], vec![]));
            block.extend(op(
                "mul",
                "prod",
                &hidden,
                &[("x", "act"), ("y", "up")],
                vec![],
            ));
        }
    }
    let func = [
        field(1, named("x", &[1, k, 1, m])),
        field(2, "CoreML6"),
        entry(3, "CoreML6", block),
    ]
    .concat();
    let desc = [
        field(1, feature("x", k, m)),
        field(10, feature("y", output, m)),
    ]
    .concat();
    [
        num(1, 7),
        field(2, desc),
        field(502, [num(1, 1), entry(2, "main", func)].concat()),
    ]
    .concat()
}
