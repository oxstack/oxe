fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [model, output, rate] = args.as_slice() else {
        return Err("usage: qwen4-stq-pack MODEL.gguf OUTPUT.oxstq 2.0|2.25|2.5|3.0".into());
    };
    qwen4exp::stq::pack(
        model.as_ref(),
        output.as_ref(),
        rate.to_str().ok_or("invalid rate")?,
    )
}
