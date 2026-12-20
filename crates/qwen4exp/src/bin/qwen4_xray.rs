use qwen4exp::xray;
use std::path::PathBuf;
use tokenizer::Tokenizer;
const USAGE:&str="usage: qwen4_xray MODEL.gguf [--prompts-json ATLAS.json] --out PROFILE.json | --vocab-only MODEL.gguf";
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let first = args.next().ok_or(USAGE)?;
    if first == "--vocab-only" {
        let path = args.next().ok_or(USAGE)?;
        if args.next().is_some() {
            return Err(USAGE.into());
        }
        println!("{}", xray::vocabulary(&Tokenizer::from_gguf(path)?));
        return Ok(());
    }
    let mut prompts = None;
    let mut out = None;
    while let Some(flag) = args.next() {
        let dest = match flag.to_str() {
            Some("--prompts-json") if prompts.is_none() => &mut prompts,
            Some("--out") if out.is_none() => &mut out,
            _ => return Err(USAGE.into()),
        };
        *dest = Some(PathBuf::from(args.next().ok_or(USAGE)?));
    }
    let out = out.ok_or(USAGE)?;
    let doc = xray::profile(
        first.as_ref(),
        &Tokenizer::from_gguf(&first)?,
        prompts.as_deref(),
    )?;
    println!("{}", doc["vocabulary"]);
    let mut tmp = tempfile::NamedTempFile::new_in(out.parent().ok_or(USAGE)?)?;
    serde_json::to_writer(&mut tmp, &doc)?;
    tmp.persist_noclobber(out)?;
    Ok(())
}
