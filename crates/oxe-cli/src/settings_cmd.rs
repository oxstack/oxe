use crate::preferences;

const HELP: &str =
    "usage: oxe settings [set endpoint|theme|terminal|auto_check|login_hint_dismissed VALUE]
endpoint uses a local HTTP origin. Theme and terminal use indices 0–4. Switches use true or false.
Use oxe update --channel stable|dev for release selection.";

pub fn run(args: &[String]) -> Result<(), String> {
    if matches!(args, [flag] if flag == "--help" || flag == "-h") {
        println!("{HELP}");
        return Ok(());
    }
    let old = preferences::load().map_err(|e| e.to_string())?;
    let mut new = old.clone();
    match args {
        [] => {}
        [set, key, value] if set == "set" => {
            let index = || value.parse::<usize>().ok().filter(|n| *n < 5).ok_or(HELP);
            match key.as_str() {
                "theme" => new.theme = index()?,
                "terminal" => new.terminal = index()?,
                "endpoint" => {
                    new.endpoint = format!("http://{}", oxe_control::launch::endpoint(value)?)
                }
                "auto_check" => new.auto_check = value.parse().map_err(|_| HELP)?,
                "login_hint_dismissed" => {
                    new.login_hint_dismissed = value.parse().map_err(|_| HELP)?
                }
                _ => return Err(HELP.into()),
            }
            preferences::save(&old, &new).map_err(|e| e.to_string())?;
        }
        _ => return Err(HELP.into()),
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&new).map_err(|e| e.to_string())?
    );
    Ok(())
}
