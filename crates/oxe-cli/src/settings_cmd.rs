use crate::preferences;

use oxe_control::settings::{index_help, TERMINALS, THEMES};

fn help() -> String {
    format!(
        "usage: oxe settings [set endpoint|theme|terminal|multi_stream|online_distill|auto_check|login_hint_dismissed VALUE]
endpoint uses a local HTTP origin. {} Switches use true or false. multi_stream (default on) and online_distill (default off) also accept on or off.
Restart oxe serve to apply these changes.
Use oxe update --channel stable|dev for release selection.",
        index_help()
    )
}

pub fn run(args: &[String]) -> Result<(), String> {
    if matches!(args, [flag] if flag == "--help" || flag == "-h") {
        println!("{}", help());
        return Ok(());
    }
    let old = preferences::load().map_err(|e| e.to_string())?;
    let mut new = old.clone();
    match args {
        [] => {}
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
                "multi_stream" | "online_distill" => {
                    let field = if key == "multi_stream" {
                        &mut new.multi_stream
                    } else {
                        &mut new.online_distill
                    };
                    *field = match value.as_str() {
                        "true" | "on" => true,
                        "false" | "off" => false,
                        _ => return Err(help()),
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
