use crate::preferences;

use oxe_control::settings::{index_help, TERMINALS, THEMES};

fn help() -> String {
    format!(
        "usage: oxe settings [set endpoint|theme|terminal|multi_stream|online_distill|latin_vocab_only|auto_check|login_hint_dismissed VALUE]
endpoint uses a local HTTP origin. {} Switches use true or false. multi_stream (default on), online_distill and latin_vocab_only accept on or off.
latin_vocab_only restricts Qwen4 and Nemo CPU output even in strict mode.
oxe settings unset latin_vocab_only restores the default (off).
online_distill defaults to auto (fast only) for configured NemoChonk and Qwen4 VTCM packs.
oxe settings reset-drafter clears both managed caches. Stop serving first to prevent a running trainer from saving again.
Restart oxe serve to apply these changes. Run oxe status to see effective settings, live Hexagon capabilities and STQ siblings.
Use oxe update --channel stable|dev for release selection.",
        index_help()
    )
}

pub fn run(args: &[String]) -> Result<(), String> {
    if matches!(args, [flag] if flag == "--help" || flag == "-h") {
        println!("{}", help());
        return Ok(());
    }
    if matches!(args,[cmd] if cmd=="reset-drafter") {
        let n = oxe_control::settings::reset_drafter().map_err(|e| e.to_string())?;
        println!("Removed {n} cached drafter packs. Restart serving to discard in-memory weights.");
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
                "multi_stream" | "latin_vocab_only" | "online_distill" => {
                    let choice = match value.as_str() {
                        "true" | "on" => Some(true),
                        "false" | "off" => Some(false),
                        "auto" if key == "online_distill" => None,
                        _ => return Err(help()),
                    };
                    if key == "multi_stream" {
                        new.multi_stream = choice.ok_or_else(help)?;
                    } else if key == "latin_vocab_only" {
                        new.latin_vocab_only = choice.ok_or_else(help)?;
                    } else {
                        new.online_distill = choice;
                    }
                }
                "auto_check" => new.auto_check = value.parse().map_err(|_| help())?,
                "login_hint_dismissed" => {
                    new.login_hint_dismissed = value.parse().map_err(|_| help())?
                }
                _ => return Err(help()),
            }
            preferences::save(&old, &new).map_err(|e| e.to_string())?;
        }
        _ => return Err(help()),
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&new).map_err(|e| e.to_string())?
    );
    Ok(())
}
