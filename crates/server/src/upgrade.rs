//! Shared by the updater and the first managed server started by a v0.8 updater.
use std::{
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
};

const MAC: bool = cfg!(target_os = "macos");
const PAGER: &str = "OXE_QWEN4_NVME_KV";
const PINS: [&str; 2] = ["--draft", "--spec-draft-n-max"];

fn config_home() -> Option<PathBuf> {
    std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| std::env::home_dir().map(|p| p.join(".config")))
}

pub fn unit_path() -> Option<PathBuf> {
    Some(if MAC {
        std::env::home_dir()?.join("Library/LaunchAgents/eu.oxstack.oxe.plist")
    } else {
        config_home()?.join("systemd/user/oxe.service")
    })
}

fn managed(text: &str, mac: bool) -> bool {
    let marker = if mac {
        "<!-- Managed by oxe install.sh -->"
    } else {
        "# Managed by oxe install.sh"
    };
    text.lines().any(|line| line.trim() == marker)
}

// Parse only the installer formats. Never evaluate shell expressions or rewrite
// a quoted path that happens to contain a flag.
fn command(text: &str, mac: bool) -> Option<(&str, Vec<String>)> {
    if mac {
        let array = text
            .split_once("<key>ProgramArguments</key>")?
            .1
            .trim_start()
            .strip_prefix("<array>")?
            .split_once("</array>")?
            .0;
        let mut args = Vec::new();
        let mut rest = array.trim();
        while !rest.is_empty() {
            let (arg, tail) = rest.strip_prefix("<string>")?.split_once("</string>")?;
            args.push(
                arg.replace("&lt;", "<")
                    .replace("&gt;", ">")
                    .replace("&amp;", "&"),
            );
            rest = tail.trim_start();
        }
        Some((array, args))
    } else {
        let line = text.lines().find(|l| l.starts_with("ExecStart="))?;
        let cmd = line.strip_prefix("ExecStart=")?.trim_start_matches(':');
        Some((line, shlex::split(&cmd.replace("%%", "%"))?))
    }
}

fn external(flag: &str) -> bool {
    matches!(
        flag.split('=').next(),
        Some("--draft-model" | "-md" | "--oxe-dspark")
    )
}

fn legacy_pin(args: &[String]) -> Option<usize> {
    // The installer emitted a single native MTP option immediately
    // followed by the depth. Leave manual or ambiguous overrides alone.
    if args.iter().any(|a| external(a))
        || args.iter().filter(|a| a.as_str() == "--spec-type").count() != 1
        || args.iter().filter(|a| PINS.contains(&a.as_str())).count() != 1
    {
        return None;
    }
    args.windows(4)
        .position(|p| {
            p[0] == "--spec-type"
                && matches!(p[1].as_str(), "mtp" | "draft-mtp")
                && PINS.contains(&p[2].as_str())
                && p[3] == "3"
        })
        .map(|i| i + 2)
}

fn qwen(args: &[String]) -> bool {
    args.windows(2).any(|p| {
        matches!(p[0].as_str(), "--model" | "--alias" | "--engine")
            && p[1]
                .rsplit('/')
                .next()
                .unwrap_or("")
                .to_ascii_lowercase()
                .contains("qwen4")
    })
}

fn rewrite(text: &str, mac: bool, large: bool) -> Option<String> {
    if !managed(text, mac) {
        return None;
    }
    let (line, mut args) = command(text, mac)?;
    if !qwen(&args)
        || args
            .windows(2)
            .any(|a| a[0] == "--spec-type" && !matches!(a[1].as_str(), "mtp" | "draft-mtp"))
    {
        return None;
    }
    let mut out = text.to_owned();
    if let Some(i) = legacy_pin(&args) {
        let flag = &args[i];
        let mut edited = line.to_owned();
        if mac {
            let start = line.find(&format!("<string>{flag}</string>"))?;
            let end =
                line[start..].find("<string>3</string>")? + start + "<string>3</string>".len();
            edited.replace_range(start..end, "");
        } else {
            edited = line.replacen(&format!(" {flag} 3"), "", 1);
        }
        out = text.replacen(line, &edited, 1);
        args.drain(i..i + 2);
        // Includes a boundary check for e.g. --draft 30 and quoted values.
        if command(&out, mac)?.1 != args {
            return None;
        }
    }
    if large && !text.contains(PAGER) {
        if mac {
            let pair = format!("<key>{PAGER}</key><string>auto</string>");
            if let Some((prefix, tail)) = out.split_once("<key>EnvironmentVariables</key>") {
                let dict = tail.trim_start().strip_prefix("<dict>")?;
                out = format!("{prefix}<key>EnvironmentVariables</key><dict>{pair}{dict}");
            } else {
                out = out.replacen("<key>ProgramArguments</key>", &format!("<key>EnvironmentVariables</key><dict>{pair}</dict>\n<key>ProgramArguments</key>"),1);
            }
        } else {
            out = out.replacen(
                "ExecStart=",
                &format!("Environment={PAGER}=auto\nExecStart="),
                1,
            );
        }
    }
    (out != text).then_some(out)
}

fn replace(path: &Path, old: &str, new: &str) -> io::Result<()> {
    let mut tmp = tempfile::NamedTempFile::new_in(path.parent().unwrap())?;
    tmp.write_all(new.as_bytes())?;
    tmp.as_file()
        .set_permissions(path.metadata()?.permissions())?;
    tmp.as_file().sync_all()?;
    if path.is_symlink() || fs::read_to_string(path)? != old {
        return Err(io::Error::other("file changed during migration"));
    }
    tmp.persist(path)?;
    Ok(())
}

fn read(path: &Path) -> Option<String> {
    let meta = path.symlink_metadata().ok()?;
    if !meta.is_file() || meta.len() > 1024 * 1024 {
        return None;
    }
    fs::read_to_string(path).ok()
}

pub fn reload() -> io::Result<()> {
    if !MAC
        && !std::process::Command::new("systemctl")
            .args(["--user", "daemon-reload"])
            .status()?
            .success()
    {
        return Err(io::Error::other("systemctl --user daemon-reload failed"));
    }
    Ok(())
}

pub fn migrate_unit() -> io::Result<Option<(PathBuf, String, String)>> {
    let Some(path) = unit_path() else {
        return Ok(None);
    };
    let Some(old) = read(&path) else {
        return Ok(None);
    };
    let large = crate::cache::meminfo().0.is_some_and(|n| n >= 28 << 30);
    let Some(new) = rewrite(&old, MAC, large) else {
        return Ok(None);
    };
    replace(&path, &old, &new)?;
    eprintln!(
        "oxe: updated managed {} for adaptive Qwen4 defaults",
        path.display()
    );
    Ok(Some((path, old, new)))
}

pub fn restore((path, old, new): (PathBuf, String, String)) -> io::Result<()> {
    replace(&path, &new, &old)?;
    reload()
}

// Only the managed server that matched this exact command may commit its plan.
struct Plan {
    original: String,
    updated: Option<String>,
}
static PENDING: std::sync::OnceLock<Plan> = std::sync::OnceLock::new();

fn plan(text: String, args: &mut Vec<String>, mac: bool, large: bool) -> Option<Plan> {
    if !managed(&text, mac) {
        return None;
    }
    let (_, cmd) = command(&text, mac)?;
    if cmd.get(1..)? != args {
        // launchd may still have the previous plist cached.
        if !mac || !qwen(&cmd) {
            return None;
        }
        let i = legacy_pin(args)?;
        let mut clean = args.clone();
        clean.drain(i..i + 2);
        if cmd.get(1..)? != clean {
            return None;
        }
        *args = clean;
    }
    let updated = rewrite(&text, mac, large);
    if let Some(new) = &updated {
        *args = command(new, mac)?.1.into_iter().skip(1).collect();
    }
    Some(Plan {
        original: text,
        updated,
    })
}

impl Plan {
    fn auto_pager(&self) -> bool {
        let text = self.updated.as_ref().unwrap_or(&self.original);
        text.contains(&format!("<key>{PAGER}</key><string>auto</string>"))
            || text
                .lines()
                .any(|l| l == format!("Environment={PAGER}=auto"))
    }
}

pub fn first_launch(mut args: Vec<String>) -> Vec<String> {
    let service = if MAC {
        std::env::var("XPC_SERVICE_NAME").as_deref() == Ok("eu.oxstack.oxe")
    } else {
        std::env::var_os("INVOCATION_ID").is_some()
    };
    if service {
        if let Some(text) = unit_path().and_then(|p| read(&p)) {
            let large = crate::cache::meminfo().0.is_some_and(|n| n >= 28 << 30);
            if let Some(plan) = plan(text, &mut args, MAC, large) {
                if plan.auto_pager() && std::env::var_os(PAGER).is_none() {
                    // Before server threads start, including cached launchd restarts.
                    std::env::set_var(PAGER, "auto");
                }
                let _ = PENDING.set(plan);
            }
        }
    }
    args
}

fn commit_unit(path: &Path, plan: &Plan, reload: impl Fn() -> io::Result<()>) -> io::Result<()> {
    if let Some(new) = &plan.updated {
        replace(path, &plan.original, new)?;
        if let Err(e) = reload() {
            // Restore the old unit so the next managed start retries.
            replace(path, new, &plan.original)?;
            return Err(e);
        }
    }
    Ok(())
}

pub fn ready() -> io::Result<()> {
    if let (Some(plan), Some(path)) = (PENDING.get(), unit_path()) {
        commit_unit(&path, plan, reload)?;
        migrate_models()?;
    }
    Ok(())
}

pub fn doctor(tips: &mut Vec<String>) {
    let text = unit_path().and_then(|p| read(&p)).unwrap_or_default();
    diagnose(&text, MAC, tips);
}

fn diagnose(text: &str, mac: bool, tips: &mut Vec<String>) {
    let owner = if managed(text, mac) {
        "managed"
    } else {
        "unmanaged"
    };
    if command(text, mac).is_some_and(|(_, a)| qwen(&a) && legacy_pin(&a).is_some()) {
        tips.push(format!("Remove the depth-3 draft pin (--draft 3 or --spec-draft-n-max 3) in the {owner} service to allow adaptive Qwen4 MTP."));
    }
    for key in ["OXE_METAL_QWEN_STEP", "OXE_MTP_TREE"] {
        let unit = text
            .lines()
            .filter_map(|l| l.trim_start().strip_prefix("Environment="))
            .any(|l| {
                l.split_whitespace()
                    .any(|v| v.trim_matches('"') == format!("{key}=0"))
            })
            || text
                .split_once(&format!("<key>{key}</key>"))
                .is_some_and(|(_, v)| v.trim_start().starts_with("<string>0</string>"));
        if unit || std::env::var(key).as_deref() == Ok("0") {
            let source = if unit {
                format!("the {owner} service")
            } else {
                "your environment".into()
            };
            tips.push(format!("{key}=0 in {source} disables a Qwen4 default. Unset it to restore automatic selection."));
        }
    }
}

// fast_mode / turbo_mode and *_alias expose optional routes. They do not
// select the base route, so retain those explicit compatibility settings.
#[cfg(test)]
fn strict_defaults(text: &str) -> Option<String> {
    migrate_defaults(text.parse().unwrap())
}

fn migrate_defaults(mut doc: toml_edit::DocumentMut) -> Option<String> {
    if doc
        .get("version")
        .is_some_and(|v| v.as_integer() != Some(1))
    {
        return None;
    }
    let models = doc.get_mut("models")?.as_table_like_mut()?;
    let mut chat = Vec::new();
    let mut changed = false;
    for (id, entry) in models.iter_mut() {
        let table = entry.as_table_like_mut()?;
        if !matches!(
            table.get("kind").and_then(|k| k.as_str()),
            None | Some("chat" | "text" | "llm")
        ) || table
            .get("arguments")
            .and_then(|a| a.as_array())
            .is_some_and(|a| a.iter().any(|v| v.as_str() == Some("image")))
        {
            continue;
        }
        chat.push(id.get().to_owned());
        // v0.8 admission serialized an implicit --draft 3 immediately after
        // --spec-type mtp. Restrict removal to its generated Qwen4 layout.
        if let Some(a) = table.get_mut("arguments").and_then(|a| a.as_array_mut()) {
            let args = a.iter().filter_map(|v| v.as_str()).collect::<Vec<_>>();
            if args.len() == a.len()
                && !args.iter().any(|a| external(a))
                && args.starts_with(&["--engine", "qwen4", "--ctx-size"])
                && args
                    .windows(4)
                    .any(|w| w == ["--ctx-checkpoints", "2", "--session-ram-bytes", "0"])
            {
                if let Some(i) = args
                    .windows(4)
                    .position(|w| w == ["--spec-type", "mtp", "--draft", "3"])
                {
                    a.remove(i + 3);
                    a.remove(i + 2);
                    changed = true;
                }
            }
        }
        for key in ["mode", "default_mode"] {
            if let Some(item) = table.get_mut(key) {
                if matches!(item.as_str(), Some("fast" | "turbo")) {
                    *item = toml_edit::value("strict");
                    changed = true;
                }
            }
        }
    }
    for key in [
        "default_model",
        "default_alias",
        "default_model_id",
        "default",
    ] {
        let Some(item) = doc.get_mut(key) else {
            continue;
        };
        let Some((base, "fast" | "turbo")) = item.as_str().and_then(|s| s.rsplit_once(':')) else {
            continue;
        };
        if chat.iter().any(|id| id == base) {
            *item = toml_edit::value(base);
            changed = true;
        }
    }
    changed.then(|| doc.to_string())
}

pub struct CatalogueChange {
    path: PathBuf,
    old: String,
    new: String,
}

fn catalogue_lock(path: &Path) -> io::Result<fs::File> {
    let lock = fs::File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(path.with_added_extension("lock"))?;
    lock.lock()?;
    Ok(lock)
}

impl CatalogueChange {
    pub fn migrated(&self) -> &str {
        &self.new
    }

    pub fn apply(&self) -> io::Result<()> {
        let _lock = catalogue_lock(&self.path)?;
        replace(&self.path, &self.old, &self.new)
    }

    pub fn restore(self) -> io::Result<()> {
        let _lock = catalogue_lock(&self.path)?;
        replace(&self.path, &self.new, &self.old)
    }
}

pub fn migrate_models() -> io::Result<Option<CatalogueChange>> {
    let change = prepare_models()?;
    if let Some(change) = &change {
        change.apply()?;
    }
    Ok(change)
}

pub fn prepare_models() -> io::Result<Option<CatalogueChange>> {
    let Some(root) = config_home() else {
        return Ok(None);
    };
    prepare_catalogue(root.join("oxe/models.toml"))
}

fn prepare_catalogue(path: PathBuf) -> io::Result<Option<CatalogueChange>> {
    if !path.try_exists()? {
        return Ok(None);
    }
    let meta = path.symlink_metadata()?;
    if !meta.is_file() || meta.len() > 1024 * 1024 {
        return Err(io::Error::other("invalid or oversized models.toml"));
    }
    let old = fs::read_to_string(&path)?;
    let doc = old.parse().map_err(io::Error::other)?;
    let Some(new) = migrate_defaults(doc) else {
        return Ok(None);
    };
    Ok(Some(CatalogueChange { path, old, new }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reversible_catalogue_requires_unchanged_bytes() {
        let d = tempfile::tempdir().unwrap();
        let path = d.path().join("models.toml");
        let old = "[models.chat]\nmode='fast'\n";
        fs::write(&path, old).unwrap();
        let migrate = || {
            let change = prepare_catalogue(path.clone()).unwrap().unwrap();
            assert_eq!(fs::read_to_string(&path).unwrap(), old);
            assert!(change.migrated().contains("strict"));
            change.apply().unwrap();
            change
        };
        migrate().restore().unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), old);
        let change = migrate();
        fs::write(&path, "edited").unwrap();
        assert!(change.restore().is_err());
        assert_eq!(fs::read_to_string(&path).unwrap(), "edited");
        assert!(prepare_catalogue(path).is_err());
    }

    #[test]
    fn managed_start_defers_writes_and_retries_reload() {
        let d = tempfile::tempdir().unwrap();
        let path = d.path().join("unit");
        let unit = "# Managed by oxe install.sh\nExecStart=server --engine qwen4 --spec-type mtp --draft 3";
        fs::write(&path, unit).unwrap();
        let mut args = command(unit, false).unwrap().1[1..].to_vec();
        let pending = plan(unit.into(), &mut args, false, true).unwrap();
        assert!(!args.contains(&"--draft".into()));
        assert_eq!(fs::read_to_string(&path).unwrap(), unit);
        assert!(commit_unit(&path, &pending, || Err(io::Error::other("failed"))).is_err());
        assert_eq!(fs::read_to_string(&path).unwrap(), unit);
        commit_unit(&path, &pending, || Ok(())).unwrap();
        assert!(!fs::read_to_string(&path).unwrap().contains("--draft"));
        for flag in ["--draft-model", "-md", "--oxe-dspark"] {
            let external = format!("{unit} {flag} model");
            assert!(rewrite(&external, false, false).is_none());
            assert!(rewrite(&external, false, true)
                .unwrap()
                .contains("--draft 3"));
        }
        assert!(rewrite(&unit.replace("--spec-type mtp ", ""), false, false).is_none());
        assert!(rewrite(&unit.replace("--draft", "--custom x --draft"), false, false).is_none());
    }

    #[test]
    fn doctor_reports_unmanaged_overrides() {
        let mut tips = vec![];
        diagnose(
            "Environment=OXE_MTP_TREE=0\nExecStart=/bin/oxe-server --engine qwen4 --spec-type mtp --draft 3",
            false,
            &mut tips,
        );
        assert!(tips
            .iter()
            .any(|t| t.contains("unmanaged") && t.contains("--draft 3")));
        assert!(tips.iter().any(|t| t.contains("OXE_MTP_TREE=0")));
        diagnose(
            "<key>OXE_METAL_QWEN_STEP</key><string>0</string>",
            true,
            &mut tips,
        );
        assert!(tips.iter().any(|t| t.contains("OXE_METAL_QWEN_STEP=0")));
    }

    #[test]
    fn systemd_only_changes_installer_defaults() {
        let unit = "[Service]\nExecStart=:\"/bin/oxe-server\" --model \"/my files/qwen4.gguf\" --alias mine --port 8190 --spec-type mtp --draft 3 --custom value\n";
        assert_eq!(rewrite(unit, false, true), None);
        let managed = format!("# Managed by oxe install.sh\n{unit}");
        let new = rewrite(&managed, false, true).unwrap();
        assert_eq!(
            new,
            managed.replace(" --draft 3", "").replace(
                "ExecStart=",
                "Environment=OXE_QWEN4_NVME_KV=auto\nExecStart="
            )
        );
        assert_eq!(rewrite(&new, false, true), None);
        assert_eq!(
            rewrite(&managed.replace("qwen4", "other"), false, true),
            None
        );
        assert_eq!(
            rewrite(&managed.replace("--draft 3", "--draft 30"), false, false),
            None
        );
        let custom = managed.replace("[Service]", "[Service]\nEnvironment=OXE_QWEN4_NVME_KV=0");
        assert_eq!(
            rewrite(&custom, false, true),
            Some(custom.replace(" --draft 3", ""))
        );
    }

    #[test]
    fn launchd_preserves_environment_and_arguments() {
        let plist = "<plist><dict><key>ProgramArguments</key><array><string>oxe-server</string><string>--alias</string><string>qwen4</string><string>--spec-type</string><string>mtp</string><string>--spec-draft-n-max</string>\n<string>3</string><string>--custom</string></array><key>EnvironmentVariables</key><dict><key>PATH</key><string>/bin</string></dict></dict></plist>";
        assert_eq!(rewrite(plist, true, true), None);
        let managed = format!("<!-- Managed by oxe install.sh -->\n{plist}");
        let new = rewrite(&managed, true, true).unwrap();
        assert!(!new.contains("--spec-draft-n-max"));
        let mut cached = command(&managed, true).unwrap().1[1..].to_vec();
        assert!(plan(new.clone(), &mut cached, true, true)
            .unwrap()
            .auto_pager());
        assert_eq!(cached, command(&new, true).unwrap().1[1..]);
        let mut external = cached.clone();
        external.extend([
            "--draft-model".into(),
            "file".into(),
            "--draft".into(),
            "3".into(),
        ]);
        let custom = new.replace(
            "</array>",
            "<string>--draft-model</string><string>file</string></array>",
        );
        assert!(plan(custom, &mut external, true, true).is_none());
        assert!(new.contains("<string>--custom</string>"));
        assert!(new.contains("<key>OXE_QWEN4_NVME_KV</key><string>auto</string><key>PATH</key>"));
        assert_eq!(rewrite(&new, true, true), None);
        assert!(!rewrite(&managed, true, false).unwrap().contains(PAGER));
    }

    #[test]
    fn admission_pin_is_removed_only_from_generated_native_arguments() {
        let text = r#"[models.qwen]
arguments = ["--engine", "qwen4", "--ctx-size", "16384", "--ubatch-size", "2048", "--ctx-checkpoints", "2", "--session-ram-bytes", "0", "--spec-type", "mtp", "--draft", "3", "--oxe-npu-prefill", "auto"]
"#;
        assert_eq!(
            strict_defaults(text),
            Some(text.replace(r#", "--draft", "3""#, ""))
        );
        assert_eq!(strict_defaults(&text.replace("mtp", "draft-dflash2")), None);
        assert_eq!(strict_defaults(&text.replace(r#""3""#, r#""2""#)), None);
    }

    #[test]
    fn defaults_preserve_images_and_optional_routes() {
        for mode in ["fast", "turbo"] {
            let old = format!("default_model = 'chat:{mode}'\ndefault_alias = 'art:fast'\n[models.chat]\nmode = '{mode}'\nfast_mode = true\n[models.art]\nkind = 'image'\nmode = 'fast'\n");
            let new = strict_defaults(&old).unwrap();
            assert!(new.contains("default_model = \"chat\""));
            assert!(new.contains("mode = \"strict\""));
            assert!(new.contains("fast_mode = true"));
            assert!(new.contains("default_alias = 'art:fast'"));
            assert!(new.ends_with("mode = 'fast'\n"));
            assert_eq!(strict_defaults(&new), None);
        }
    }
}
