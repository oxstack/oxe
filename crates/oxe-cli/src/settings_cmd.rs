use crate::preferences;
use oxe_control::opt_ins::{globals, set_switch, LATIN};

use oxe_control::settings::{index_help, TERMINALS, THEMES};

fn help() -> String {
    format!(
        "usage: oxe settings [set endpoint|theme|terminal|{} VALUE]
oxe settings plan [PATH] validates and displays a saved plan and fingerprint.
oxe settings calibration [PATH] validates and displays a saved oxe.toml.
endpoint uses a local HTTP origin. {} Switches accept true, false, on or off (online_distill accepts auto, on or off). Sharing is on by default.
oxe settings unset latin_vocab_only restores the default (off).
online_distill defaults to auto (Fast only).
{}
oxe settings reset-drafter clears both managed caches. Stop serving first to prevent a running trainer from saving again.
Restart oxe serve to apply these changes. Run oxe status to see effective settings, hardware support and installed model files.
Use oxe update --channel stable|dev for release selection.",
        globals().map(|d|d.id).collect::<Vec<_>>().join("|"),index_help(), globals().map(|d|d.to_string()).collect::<Vec<_>>().join("\n")
    )
}

pub fn run(args: &[String]) -> Result<(), String> {
    if matches!(args, [flag] if flag == "--help" || flag == "-h") {
        println!("{}", help());
        return Ok(());
    }
    if matches!(args,[cmd] if cmd=="reset-drafter") {
        let n = oxe_control::settings::reset_drafter().map_err(|e| e.to_string())?;
        println!("Removed {n} local learning files. Restart the engine to clear its memory.");
        return Ok(());
    }
    if args.first().is_some_and(|s| s == "plan") && args.len() <= 2 {
        let default = oxe_control::settings::config().with_file_name("plan.json");
        let path = args.get(1).map(std::path::Path::new).unwrap_or(&default);
        let profile: oxe_core::calibrate::PlanProfile =
            oxe_control::settings::read_calibration(path)
                .map_err(|e| format!("Cannot read plan: {e}"))?;
        println!("{profile}\nFingerprint {}", profile.fingerprint());
        return Ok(());
    }
    if args.first().is_some_and(|s| s == "calibration") && args.len() <= 2 {
        let path = args.get(1).map_or("oxe.toml", String::as_str);
        let config: oxe_core::config::EngineConfig =
            oxe_control::settings::read_calibration(std::path::Path::new(path))
                .map_err(|e| format!("Cannot read calibration: {e}"))?;
        print!("{config}");
        return Ok(());
    }
    let old = preferences::load().map_err(|e| e.to_string())?;
    let mut new = old.clone();
    match args {
        [] => {}
        [cmd, key] if cmd == "unset" && key == "latin_vocab_only" => {
            new.latin_vocab_only = false;
            preferences::save(&old, &new).map_err(|e| e.to_string())?;
        }
        [set, key, value] if set == "set" => {
            let index = |valid: &[usize]| {
                value
                    .parse::<usize>()
                    .ok()
                    .filter(|n| valid.contains(n))
                    .ok_or_else(help)
            };
            match key.as_str() {
                "theme" => new.theme = index(THEMES)?,
                "terminal" => new.terminal = index(TERMINALS)?,
                "endpoint" => {
                    new.endpoint = format!("http://{}", oxe_control::launch::endpoint(value)?)
                }
                _ => set_switch(&mut new, key, value).map_err(|e| format!("{e}\n{}", help()))?,
            }
            preferences::save(&old, &new).map_err(|e| e.to_string())?;
        }
        _ => return Err(help()),
    }
    if !old.latin_vocab_only && new.latin_vocab_only {
        eprintln!("{LATIN}");
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&new).map_err(|e| e.to_string())?
    );
    Ok(())
}
