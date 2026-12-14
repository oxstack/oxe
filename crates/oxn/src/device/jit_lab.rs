// SPDX-License-Identifier: MIT
use super::*;
use std::os::unix::fs::PermissionsExt;
use std::{fs::File, io::Write, time::Instant};

#[test]
#[ignore = "requires private --jit-lab skeleton and attended v73 hardware"]
fn live_fp16() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::var("DSP_LIBRARY_PATH")?;
    let dir = std::path::Path::new(path.split(';').next().unwrap());
    assert!(dir.is_absolute() && dir.join("liboxn_skel_v73.so").is_file());
    assert_eq!(dir.metadata()?.permissions().mode() & 0o077, 0);
    let mut dev = Device::open(1)?;
    let fd = std::fs::read_dir("/proc/self/fd")?
        .filter_map(Result::ok)
        .find(|entry| {
            std::fs::read_link(entry.path()).is_ok_and(|p| {
                matches!(
                    p.to_str(),
                    Some("/dev/fastrpc-cdsp" | "/dev/fastrpc-cdsp-secure")
                )
            })
        })
        .ok_or("missing live CDSP file descriptor")?;
    println!(
        "{} -> {}",
        fd.path().display(),
        std::fs::read_link(fd.path())?.display()
    );
    println!("hmxclk={}", dev.set_hmxclk(0, true)?);
    let buf = dev.alloc(0, 4 * 128 * 512)?;
    for (index, (m, n, k)) in [
        (64, 32, 64),
        (64, 256, 2048),
        (128, 512, 2048),
        (32, 256, 2048),
    ]
    .into_iter()
    .enumerate()
    {
        let start = Instant::now();
        let (name, image) = crate::hex_jit::kernel_image(m, n, k)?;
        let emit = start.elapsed().as_secs_f64() * 1e6;
        println!("{name} emit_us={emit:.3} bytes={}", image.len());
        File::create_new(dir.join(name))?.write_all(&image)?;
        let args = [index as u32, buf.slot];
        let mut rsp = OxnRsp {
            status: 0,
            op: 0,
            v: [0; 12],
            magic: 0,
            pad: 0,
        };
        let mut err = [0 as c_char; ERR_LEN];
        // SAFETY: live session, fixed lab command and writable owned slot.
        // The synchronous call retains no references to the stack buffers.
        let rc = unsafe {
            oxn_host_cmd(
                dev.h,
                0,
                0x4a49,
                args.as_ptr(),
                2,
                &mut rsp,
                std::ptr::null_mut(),
                err.as_mut_ptr(),
                ERR_LEN,
            )
        };
        if rc != 0 {
            return Err(err_text(&err).into());
        }
        let len = (m * n) as usize;
        assert!(4 * len <= buf.len);
        // SAFETY: mapped page-aligned slot remains live and the DSP finished
        // writing and cleaning both matrices before the RPC returned.
        let (reference, jit) =
            unsafe { std::slice::from_raw_parts(buf.ptr.cast::<u16>(), 2 * len) }.split_at(len);
        let bad = reference.iter().zip(jit).filter(|(a, b)| a != b).count();
        let [load, reps, c, j, ..] = rsp.v;
        assert!(load > 0 && reps > 0 && c > 0 && j > 0);
        let us = |ticks: u32| f64::from(ticks) / 19.2 / f64::from(reps);
        let flops = |ticks| f64::from(2 * m * n * k) / us(ticks) / 1e6;
        println!(
            "ticks={:?} load_ms={:.4} C_us={:.5} C_TF={:.4} JIT_us={:.5} JIT_TF={:.4} \
             bad={bad}/{len} first={:04x?}",
            &rsp.v[..4],
            f64::from(load) / 19200.,
            us(c),
            flops(c),
            us(j),
            flops(j),
            &jit[..4]
        );
        assert!(reference.iter().all(|v| v & 0x7c00 != 0x7c00));
        assert!(reference.windows(2).any(|p| p[0] != p[1]));
        assert_eq!(bad, 0);
    }
    dev.close()?;
    Ok(())
}
