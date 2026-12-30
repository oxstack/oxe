//! `oxe models` and `oxe import-oxa`: the user model catalog in `models.toml`.
//!
//! The catalog is the only place `oxe serve` looks for models. `oxe admission` inspects
//! the checkpoint and prints the launch arguments and
//! allocation bounds, which are stored verbatim.
use oxe_control::advertise::VariantProfile;
use oxe_control::opt_ins;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

pub const CONFIG_VERSION: u64 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Budget {
    pub kv_bytes_per_position: u64,
    pub scratch_bytes: u64,
    pub mtp_state_bytes: u64,
    pub margin_bytes: u64,
}

impl Budget {
    pub fn to_json(self) -> Value {
        json!({
            "kv_bytes_per_position": self.kv_bytes_per_position,
            "scratch_bytes": self.scratch_bytes,
            "mtp_state_bytes": self.mtp_state_bytes,
            "margin_bytes": self.margin_bytes,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelConfig {
    pub model: PathBuf,
    pub arguments: Vec<String>,
    pub max_concurrent: usize,
    pub context_window: u32,
    pub max_output: u32,
    pub allocation_budget: Budget,
    /// Optional custom ID for the Fast route.
    pub fast_alias: Option<String>,
    /// Enables the default Fast alias for chat. For images this controls only the bare ID.
    pub fast_mode: bool,
    /// Optional custom ID for the Turbo route.
    pub turbo_alias: Option<String>,
    /// When `true` and `turbo_alias` is `None`, auto-derives `"{id}:turbo"`.
    pub turbo_mode: bool,
    pub long_ctx_1m: bool,
    pub advertised: bool,
    pub strict_profile: VariantProfile,
    pub fast_profile: VariantProfile,
    pub turbo_profile: VariantProfile,
}

pub const DEFAULT_CHAT_CONCURRENCY: usize = 2;

impl ModelConfig {
    pub fn audio_kind(&self) -> Option<&str> {
        match self.arguments.as_slice() {
            [flag, kind] if flag == "--engine" && matches!(kind.as_str(), "audio" | "realtime") => {
                Some(kind)
            }
            _ => None,
        }
    }

    pub fn image(&self) -> bool {
        self.arguments
            .windows(2)
            .any(|a| a == ["--engine", "image"])
    }

    /// Public IDs and modes, with the configured base first.
    pub fn routes(&self, id: &str) -> Vec<(String, &'static str)> {
        let fast = self.resolved_fast_alias(id);
        let turbo = self.resolved_turbo_alias(id);
        if self.image() {
            return image_flow::images::routes(id, self.fast_mode, fast, turbo);
        }
        let mut routes = Vec::new();
        if self.strict_profile.enabled.unwrap_or(true) {
            routes.push((
                self.strict_profile
                    .alias
                    .clone()
                    .unwrap_or_else(|| id.to_owned()),
                "strict",
            ));
        }
        routes.extend(fast.map(|alias| (alias, "fast")));
        routes.extend(turbo.map(|alias| (alias, "turbo")));
        routes
    }

    /// Resolve the effective `:fast` alias for model `id`, if enabled.
    pub fn resolved_fast_alias(&self, id: &str) -> Option<String> {
        let profile = &self.fast_profile;
        let alias = profile.alias.as_ref().or(self.fast_alias.as_ref());
        profile
            .enabled
            // For images fast_mode selects the bare ID's quality only.
            .unwrap_or(self.fast_mode || alias.is_some() || self.image())
            .then(|| alias.cloned().unwrap_or_else(|| format!("{id}:fast")))
    }

    /// Resolve the effective `:turbo` alias for model `id`, if enabled.
    pub fn resolved_turbo_alias(&self, id: &str) -> Option<String> {
        let profile = &self.turbo_profile;
        let alias = profile.alias.as_ref().or(self.turbo_alias.as_ref());
        profile
            .enabled
            .unwrap_or(self.turbo_mode || alias.is_some())
            .then(|| alias.cloned().unwrap_or_else(|| format!("{id}:turbo")))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Config {
    pub path: PathBuf,
    pub binary: Option<PathBuf>,
    pub recommended_model: Option<String>,
    pub listen: String,
    pub allow_remote: bool,
    pub idle_unload_seconds: u64,
    pub startup_timeout_seconds: u64,
    pub max_waiters: usize,
    pub environment: BTreeMap<String, String>,
    pub models: BTreeMap<String, ModelConfig>,
}

impl Config {
    pub fn empty(path: PathBuf) -> Config {
        Config {
            path,
            binary: None,
            recommended_model: None,
            listen: "127.0.0.1:8090".into(),
            allow_remote: false,
            idle_unload_seconds: 600,
            startup_timeout_seconds: 180,
            max_waiters: 8,
            environment: BTreeMap::new(),
            models: BTreeMap::new(),
        }
    }

    pub fn load(path: &Path) -> Result<Config, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Config::parse(path, &text)
    }

    pub fn parse(path: &Path, text: &str) -> Result<Config, String> {
        let doc: toml_edit::DocumentMut = text
            .parse()
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if let Some(version) = doc.get("version").and_then(|v| v.as_integer()) {
            if version != CONFIG_VERSION as i64 {
                return Err(format!(
                    "{}: config version {version} is not supported (expected {CONFIG_VERSION})",
                    path.display()
                ));
            }
        }
        let mut cfg = Config::empty(path.to_path_buf());
        cfg.recommended_model = doc
            .get("recommended_model")
            .map(|v| {
                v.as_str()
                    .map(str::to_owned)
                    .ok_or("recommended_model must be a route ID")
            })
            .transpose()?;
        cfg.binary = doc
            .get("binary")
            .and_then(|v| v.as_str())
            .map(PathBuf::from);
        cfg.listen = doc
            .get("listen")
            .and_then(|v| v.as_str())
            .unwrap_or(&cfg.listen)
            .to_string();
        cfg.allow_remote = doc
            .get("allow_remote")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        cfg.idle_unload_seconds = positive(&doc, "idle_unload_seconds", cfg.idle_unload_seconds)?;
        cfg.startup_timeout_seconds =
            positive(&doc, "startup_timeout_seconds", cfg.startup_timeout_seconds)?;
        // Zero is meaningful: no queued waiters, so an extra request
        // gets the documented 503 immediately.
        cfg.max_waiters = match doc.get("max_waiters") {
            None => cfg.max_waiters,
            Some(value) => usize::try_from(
                value
                    .as_integer()
                    .filter(|v| (0..=tokio::sync::Semaphore::MAX_PERMITS as i64).contains(v))
                    .ok_or(
                        "max_waiters must be a non-negative integer within the semaphore limit",
                    )?,
            )
            .map_err(|_| "max_waiters is out of range".to_string())?,
        };
        if let Some(env) = doc.get("environment") {
            let table = env
                .as_table_like()
                .ok_or_else(|| format!("{}: environment must be a table", path.display()))?;
            for (key, value) in table.iter() {
                let value = value.as_str().ok_or_else(|| {
                    format!("{}: environment.{key} must be a string", path.display())
                })?;
                cfg.environment.insert(key.to_string(), value.to_string());
            }
        }
        let Some(models) = doc.get("models") else {
            return Ok(cfg);
        };
        let models = models
            .as_table_like()
            .ok_or_else(|| format!("{}: models must be a table", path.display()))?;
        for (id, entry) in models.iter() {
            if id.is_empty() || id.len() > 128 || id.chars().any(char::is_control) {
                return Err(format!("{}: invalid model id {id:?}", path.display()));
            }
            let table = entry
                .as_table_like()
                .ok_or_else(|| format!("{}: models.{id} must be a table", path.display()))?;
            let model = table
                .get("model")
                .and_then(|v| v.as_str())
                .ok_or_else(|| format!("{}: models.{id}.model is required", path.display()))?;
            let mut arguments = match table.get("arguments") {
                None => Vec::new(),
                Some(value) => value
                    .as_array()
                    .ok_or_else(|| {
                        format!("{}: models.{id}.arguments must be an array", path.display())
                    })?
                    .iter()
                    .map(|v| {
                        v.as_str().map(str::to_owned).ok_or_else(|| {
                            format!("{}: models.{id}.arguments must be strings", path.display())
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            };
            if let Some(draft) = table.get("draft_model") {
                let path = draft
                    .as_str()
                    .ok_or_else(|| format!("models.{id}.draft_model must be a string"))?;
                if !arguments
                    .iter()
                    .any(|a| matches!(a.as_str(), "--draft-model" | "-md" | "--oxe-dspark"))
                {
                    arguments.extend(["--draft-model".into(), path.into()]);
                }
            }
            let kind = match table.get("kind").map(|v| v.as_str()) {
                None | Some(Some("chat" | "llm" | "text")) => "chat",
                Some(Some(k @ ("image" | "audio" | "realtime"))) => k,
                _ => return Err(format!("models.{id}: invalid kind")),
            };
            let (arguments, context_window, max_output, allocation_budget) = if kind != "chat" {
                if !arguments.is_empty() {
                    return Err(format!("models.{id}: {kind} models use manifest options"));
                }
                (
                    vec!["--engine".to_owned(), kind.to_owned()],
                    1,
                    1,
                    Budget {
                        margin_bytes: 256 << 20,
                        ..Default::default()
                    },
                )
            } else {
                let context_window =
                    u32_arg(table.get("context_window"), id, "context_window", path)?;
                let max_output = u32_arg(table.get("max_output"), id, "max_output", path)?;
                if max_output > context_window {
                    return Err(format!(
                    "{}: models.{id}.max_output ({max_output}) exceeds context_window ({context_window})",
                    path.display()
                ));
                }
                let budget_value = table.get("allocation_budget").ok_or_else(|| {
                    format!(
                        "{}: models.{id}.allocation_budget is required",
                        path.display()
                    )
                })?;
                let allocation_budget = budget_from_toml(budget_value, id, path)?;
                (arguments, context_window, max_output, allocation_budget)
            };
            let fast_alias = match table.get("fast_alias") {
                None => None,
                Some(value) => {
                    let s = value.as_str().ok_or_else(|| {
                        format!(
                            "{}: models.{id}.fast_alias must be a string",
                            path.display()
                        )
                    })?;
                    if s.is_empty() || s.len() > 128 || s.chars().any(char::is_control) {
                        return Err(format!(
                            "{}: models.{id}.fast_alias {s:?} is invalid",
                            path.display()
                        ));
                    }
                    Some(s.to_string())
                }
            };
            let fast_mode = match table.get("fast_mode") {
                None => {
                    kind == "image"
                        || (kind == "chat"
                            && !id.ends_with(":fast")
                            && !id.ends_with(":strict")
                            && !id.ends_with(":turbo")
                            && id.len() + ":fast".len() <= 128)
                }
                Some(value) => value.as_bool().ok_or_else(|| {
                    format!(
                        "{}: models.{id}.fast_mode must be a boolean",
                        path.display()
                    )
                })?,
            };
            let turbo_alias = match table.get("turbo_alias") {
                None => None,
                Some(value) => {
                    let s = value.as_str().ok_or_else(|| {
                        format!(
                            "{}: models.{id}.turbo_alias must be a string",
                            path.display()
                        )
                    })?;
                    if s.is_empty() || s.len() > 128 || s.chars().any(char::is_control) {
                        return Err(format!(
                            "{}: models.{id}.turbo_alias {s:?} is invalid",
                            path.display()
                        ));
                    }
                    Some(s.to_string())
                }
            };
            let turbo_mode = match table.get("turbo_mode") {
                None => kind == "image",
                Some(value) => value.as_bool().ok_or_else(|| {
                    format!(
                        "{}: models.{id}.turbo_mode must be a boolean",
                        path.display()
                    )
                })?,
            };
            let long_ctx_1m = match table.get("long_ctx_1m") {
                None => false,
                Some(v) => v
                    .as_bool()
                    .ok_or_else(|| format!("models.{id}.long_ctx_1m must be a boolean"))?,
            };
            if long_ctx_1m && (kind != "chat" || id.len() > 125) {
                return Err(format!(
                    "models.{id}: long_ctx_1m requires a chat model with room for the :1m suffix"
                ));
            }
            let audio = matches!(kind, "audio" | "realtime");
            if audio
                && ((!matches!(model, "dual-ar-fixture-v1" | "s2-q8-fixture-v1")
                    && !Path::new(model).is_absolute())
                    || fast_alias.is_some()
                    || turbo_alias.is_some()
                    || ["fast_mode", "turbo_mode"]
                        .iter()
                        .any(|key| table.get(key).and_then(|v| v.as_bool()) == Some(true)))
            {
                return Err(format!(
                    "models.{id}: expected an absolute S2-Pro directory or audio fixture without mode aliases"
                ));
            }
            if !audio
                && arguments
                    .windows(2)
                    .any(|a| a[0] == "--engine" && matches!(a[1].as_str(), "audio" | "realtime"))
            {
                return Err(format!("models.{id}: set kind for audio"));
            }
            let profile = |name: &str| -> Result<VariantProfile, String> {
                let Some(item) = table.get(name) else {
                    return Ok(VariantProfile::default());
                };
                if kind != "chat" {
                    return Err(format!("models.{id}: profiles require text models"));
                }
                let t = item
                    .clone()
                    .into_table()
                    .map_err(|_| format!("models.{id}.{name} must be a table"))?;
                let v: VariantProfile =
                    toml_edit::de::from_document(toml_edit::DocumentMut::from(t))
                        .map_err(|e| format!("models.{id}.{name}: {e}"))?;
                v.validate(name == "strict", max_output)?;
                Ok(v)
            };
            cfg.models.insert(
                id.to_string(),
                ModelConfig {
                    max_concurrent: match table.get("max_concurrent") {
                        None if kind == "chat" => DEFAULT_CHAT_CONCURRENCY,
                        None => 1,
                        Some(v) => v
                            .as_integer()
                            .and_then(|n| usize::try_from(n).ok())
                            .filter(|n| {
                                (1..=server::batch::MAX_BATCH_SEQS).contains(n) && kind == "chat"
                            })
                            .ok_or_else(|| {
                                format!("models.{id}.max_concurrent expects 1..=32 on a text model")
                            })?,
                    },
                    model: PathBuf::from(model),
                    arguments,
                    context_window,
                    max_output,
                    allocation_budget,
                    fast_alias,
                    fast_mode: fast_mode && !audio,
                    turbo_alias,
                    turbo_mode: turbo_mode && !audio,
                    long_ctx_1m,
                    advertised: table
                        .get("advertised")
                        .map(|v| v.as_bool().ok_or("advertised must be a boolean"))
                        .transpose()?
                        .unwrap_or(true),
                    strict_profile: profile("strict")?,
                    fast_profile: profile("fast")?,
                    turbo_profile: profile("turbo")?,
                },
            );
        }
        cfg.validate_aliases()?;
        Ok(cfg)
    }

    pub(crate) fn validate_aliases(&self) -> Result<(), String> {
        use oxe_control::advertise::validate_strict_alias;
        let reserved: BTreeMap<_, _> = self
            .models
            .iter()
            .filter(|(_, model)| model.audio_kind().is_none())
            .map(|(id, _)| (format!("{id}:strict"), id.as_str()))
            .collect();
        let mut seen_aliases = BTreeMap::new();
        for (id, model) in &self.models {
            validate_strict_alias(id, id, "base", &reserved)?;
            let mut routes = model.routes(id);
            if model.long_ctx_1m {
                routes.push((format!("{id}:1m"), "1m"));
            }
            for (alias, mode) in routes {
                validate_strict_alias(&alias, id, mode, &reserved)?;
                if alias.len() > 128 {
                    return Err(format!("Model {id:?} {mode} alias {alias:?} is too long. Choose an alias of up to 128 characters."));
                }
                let other = self
                    .models
                    .get_key_value(&alias)
                    .filter(|(owner, _)| *owner != id)
                    .map(|(owner, _)| (owner, "base"))
                    .or_else(|| seen_aliases.insert(alias.clone(), (id, mode)));
                if let Some((other_id, other_mode)) = other {
                    return Err(format!("Model {id:?} {mode} alias {alias:?} collides with the {other_mode} route on model {other_id:?}. Choose a different alias."));
                }
            }
        }
        Ok(())
    }

    /// Canonical TOML for this catalog. Comments and unknown keys are not preserved.
    pub fn to_toml(&self) -> String {
        let mut doc = toml_edit::DocumentMut::new();
        doc["version"] = toml_edit::value(CONFIG_VERSION as i64);
        if let Some(id) = &self.recommended_model {
            doc["recommended_model"] = toml_edit::value(id.as_str());
        }
        if let Some(binary) = &self.binary {
            doc["binary"] = toml_edit::value(binary.display().to_string());
        }
        doc["listen"] = toml_edit::value(self.listen.as_str());
        doc["allow_remote"] = toml_edit::value(self.allow_remote);
        doc["idle_unload_seconds"] = toml_edit::value(self.idle_unload_seconds as i64);
        doc["startup_timeout_seconds"] = toml_edit::value(self.startup_timeout_seconds as i64);
        doc["max_waiters"] = toml_edit::value(self.max_waiters as i64);
        if !self.environment.is_empty() {
            let mut env = toml_edit::Table::new();
            for (key, value) in &self.environment {
                env[key] = toml_edit::value(value.as_str());
            }
            doc["environment"] = toml_edit::Item::Table(env);
        }
        let mut models = toml_edit::Table::new();
        for (id, model) in &self.models {
            let mut table = toml_edit::Table::new();
            table["model"] = toml_edit::value(model.model.display().to_string());
            if let Some(kind) = model.audio_kind() {
                table["kind"] = toml_edit::value(kind);
            } else if model.image() {
                table["kind"] = toml_edit::value("image");
            } else {
                let mut arguments = toml_edit::Array::new();
                for argument in &model.arguments {
                    arguments.push(argument.as_str());
                }
                if !model.image() && model.max_concurrent != DEFAULT_CHAT_CONCURRENCY {
                    table["max_concurrent"] = toml_edit::value(model.max_concurrent as i64);
                }
                table["arguments"] = toml_edit::value(arguments);
                table["context_window"] = toml_edit::value(i64::from(model.context_window));
                table["max_output"] = toml_edit::value(i64::from(model.max_output));
                let mut budget = toml_edit::Table::new();
                budget["kv_bytes_per_position"] =
                    toml_edit::value(model.allocation_budget.kv_bytes_per_position as i64);
                budget["scratch_bytes"] =
                    toml_edit::value(model.allocation_budget.scratch_bytes as i64);
                budget["mtp_state_bytes"] =
                    toml_edit::value(model.allocation_budget.mtp_state_bytes as i64);
                budget["margin_bytes"] =
                    toml_edit::value(model.allocation_budget.margin_bytes as i64);
                table["allocation_budget"] = toml_edit::Item::Table(budget);
            }
            if let Some(fast_alias) = &model.fast_alias {
                table["fast_alias"] = toml_edit::value(fast_alias.as_str());
            }
            if model.audio_kind().is_none() {
                table["fast_mode"] = toml_edit::value(model.fast_mode);
            }
            if let Some(turbo_alias) = &model.turbo_alias {
                table["turbo_alias"] = toml_edit::value(turbo_alias.as_str());
            }
            if model.long_ctx_1m {
                table["long_ctx_1m"] = toml_edit::value(true);
            }
            if model.image() || model.turbo_mode {
                table["turbo_mode"] = toml_edit::value(model.turbo_mode);
            }
            if !model.advertised {
                table["advertised"] = toml_edit::value(false);
            }
            for (name, profile) in [
                ("strict", &model.strict_profile),
                ("fast", &model.fast_profile),
                ("turbo", &model.turbo_profile),
            ] {
                if profile != &VariantProfile::default() {
                    table[name] = toml_edit::Item::Table(
                        toml_edit::ser::to_document(profile)
                            .expect("typed profile")
                            .into_table(),
                    );
                }
            }
            models[id] = toml_edit::Item::Table(table);
        }
        doc["models"] = toml_edit::Item::Table(models);
        doc.to_string()
    }

    fn candidate(&self) -> Result<String, String> {
        let candidate = self.to_toml();
        Config::parse(&self.path, &candidate)?;
        Ok(candidate)
    }
}

// Lock a stable sibling inode because publication replaces the catalogue inode.
// Admission and import parsing must finish before entering this transaction.
fn update_catalogue(
    path: &Path,
    edit: impl FnOnce(&mut Config) -> Result<(), String>,
) -> Result<Config, String> {
    update_revision(path, None, edit)
}

pub(crate) fn revision(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    format!("sha256:{:x}", Sha256::digest(bytes))
}

pub(crate) const STALE: &str = "models.toml changed on disk, refresh";

pub(crate) fn update_revision(
    path: &Path,
    expected: Option<&str>,
    edit: impl FnOnce(&mut Config) -> Result<(), String>,
) -> Result<Config, String> {
    use std::fs::{self, File};
    use std::io::Write;

    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let error = |e: std::io::Error| format!("{}: {e}", path.display());
    fs::create_dir_all(parent).map_err(error)?;
    let lock = File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(path.with_added_extension("lock"))
        .map_err(error)?;
    lock.lock().map_err(error)?;

    let mut cfg = if let Some(expected) = expected {
        let text = match fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
            Err(e) => return Err(error(e)),
        };
        if revision(text.as_bytes()) != expected {
            return Err(STALE.into());
        }
        Config::parse(path, &text)?
    } else {
        load_or_empty(path)?
    };
    edit(&mut cfg)?;
    let candidate = cfg.candidate()?;
    let mut tmp = tempfile::NamedTempFile::new_in(parent).map_err(error)?;
    tmp.write_all(candidate.as_bytes()).map_err(error)?;
    tmp.as_file().sync_all().map_err(error)?;
    tmp.persist(path).map_err(|e| error(e.error))?;
    File::open(parent)
        .and_then(|dir| dir.sync_all())
        .map_err(error)?;
    Ok(cfg)
}

fn positive(doc: &toml_edit::DocumentMut, key: &str, default: u64) -> Result<u64, String> {
    match doc.get(key) {
        None => Ok(default),
        Some(value) => value
            .as_integer()
            .filter(|v| *v > 0)
            .map(|v| v as u64)
            .ok_or_else(|| format!("{key} must be a positive integer")),
    }
}

fn u32_arg(
    value: Option<&toml_edit::Item>,
    id: &str,
    key: &str,
    path: &Path,
) -> Result<u32, String> {
    value
        .and_then(|v| v.as_integer())
        .and_then(|v| u32::try_from(v).ok())
        .filter(|v| *v > 0)
        .ok_or_else(|| {
            format!(
                "{}: models.{id}.{key} must be a positive integer",
                path.display()
            )
        })
}

fn budget_from_toml(value: &toml_edit::Item, id: &str, path: &Path) -> Result<Budget, String> {
    let table = value.as_table_like().ok_or_else(|| {
        format!(
            "{}: models.{id}.allocation_budget must be a table",
            path.display()
        )
    })?;
    let bytes = |key: &str| -> Result<u64, String> {
        table
            .get(key)
            .and_then(|v| v.as_integer())
            .and_then(|v| u64::try_from(v).ok())
            .ok_or_else(|| {
                format!(
                    "{}: models.{id}.allocation_budget.{key} must be a non-negative integer",
                    path.display()
                )
            })
    };
    let budget = Budget {
        kv_bytes_per_position: bytes("kv_bytes_per_position")?,
        scratch_bytes: bytes("scratch_bytes")?,
        mtp_state_bytes: bytes("mtp_state_bytes")?,
        margin_bytes: bytes("margin_bytes")?,
    };
    if budget.margin_bytes == 0 {
        return Err(format!(
            "{}: models.{id}.allocation_budget.margin_bytes must be positive",
            path.display()
        ));
    }
    Ok(budget)
}

pub fn default_config_path() -> PathBuf {
    config_home().join("oxe/models.toml")
}

pub fn config_home() -> PathBuf {
    std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".config")))
        .unwrap_or_else(|| PathBuf::from(".config"))
}

pub fn load_or_empty(path: &Path) -> Result<Config, String> {
    if path
        .try_exists()
        .map_err(|e| format!("{}: {e}", path.display()))?
    {
        Config::load(path)
    } else {
        Ok(Config::empty(path.to_path_buf()))
    }
}

fn absolute(path: &Path) -> Result<PathBuf, String> {
    if path.is_absolute() {
        return Ok(path.to_path_buf());
    }
    std::env::current_dir()
        .map(|cwd| cwd.join(path))
        .map_err(|e| format!("cannot resolve {}: {e}", path.display()))
}

pub fn run_models(args: &[String]) -> ! {
    const USAGE: &str = concat!(
        "usage: oxe models list [--config PATH] | add <path> [--kind text|image] ",
        "[--id ID] [--ctx N] [--config PATH] [--streamed-experts] [--hot-experts-bytes N] [--multimodal] | rm ID"
    );
    if matches!(args, [flag] if flag=="--help" || flag=="-h") {
        println!("{}\n{USAGE}\n\nAvailable choices depend on the model and device. Edit profiles in models.toml or Arcade.{}", opt_ins::mode_guide(), opt_ins::model_help());
        std::process::exit(0);
    }
    match args.split_first() {
        Some((verb, rest)) if verb == "list" => {
            let path = match rest {
                [] => default_config_path(),
                [flag, path] if flag == "--config" => PathBuf::from(path),
                _ => usage("usage: oxe models list [--config PATH]"),
            };
            list(path)
        }
        Some((verb, rest)) if verb == "add" => add(rest),
        Some((verb, rest)) if verb == "rm" => rm(rest),
        _ => usage(USAGE),
    }
}

fn rest_config(flag: Option<&Path>) -> PathBuf {
    flag.map(Path::to_path_buf)
        .unwrap_or_else(default_config_path)
}

fn list(path: PathBuf) -> ! {
    match load_or_empty(&path) {
        Ok(cfg) if cfg.models.is_empty() => {
            println!("no models configured in {}", path.display());
            std::process::exit(0)
        }
        Ok(cfg) => {
            match route_list(&cfg) {
                Ok(list) => print!("{list}"),
                Err(error) => fail(&error),
            }
            std::process::exit(0)
        }
        Err(error) => fail(&error),
    }
}

fn route_list(cfg: &Config) -> Result<String, String> {
    use crate::serve_cmd::profiles;
    use std::fmt::Write as _;

    let routes = profiles::expand(&mut cfg.clone(), &profiles::capabilities(cfg))?;
    let mut out = String::new();
    for (id, model) in &cfg.models {
        writeln!(out, "{id}").unwrap();
        let mut variants = routes.iter().filter(|r| r.base == *id).peekable();
        if variants.peek().is_none() {
            writeln!(out, "  No active routes").unwrap();
        }
        for route in variants {
            let alias = &route.alias;
            if let Some(kind) = model.audio_kind() {
                writeln!(
                    out,
                    "  {alias}  [{}]",
                    if kind == "realtime" {
                        "Live audio"
                    } else {
                        "Audio"
                    }
                )
                .unwrap();
                continue;
            }
            if model.image() {
                if let Some(info) = opt_ins::IMAGE_MODES
                    .iter()
                    .find(|info| info.id == route.mode)
                {
                    writeln!(out, "  {alias}  [{}] · {}", info.title, info.summary).unwrap();
                }
                continue;
            }
            if let Some(info) = opt_ins::mode(route.mode) {
                let default = if route.mode == "strict" && alias == id {
                    " · default"
                } else {
                    ""
                };
                writeln!(
                    out,
                    "  {alias}  [{}{default}] · {} tokens · {} · {}",
                    info.title,
                    route.launch.context_window,
                    opt_ins::switch_label(route.reload_on_switch()),
                    info.summary,
                )
                .unwrap();
            }
        }
    }
    Ok(out)
}

#[test]
fn lists_effective_route_contexts_and_switch_costs() {
    let cfg = Config::parse(
        Path::new("models.toml"),
        r#"
[models.demo]
model = "/models/demo.gguf"
arguments = ["--engine", "stub"]
context_window = 4096
max_output = 256
fast_alias = "quick"
turbo_mode = true
long_ctx_1m = true
[models.demo.turbo]
context_window = 8192
[models.demo.allocation_budget]
kv_bytes_per_position = 1
scratch_bytes = 0
mtp_state_bytes = 0
margin_bytes = 1
"#,
    )
    .unwrap();
    let listed = route_list(&cfg).unwrap();
    for prefix in [
        "demo  [Exact · default] · 4096 tokens · Instant switch",
        "quick  [Fast] · 4096 tokens · Instant switch",
        "demo:turbo  [Turbo] · 8192 tokens · Reloads on switch",
        "demo:1m  [1M Context] · 1048576 tokens · Reloads on switch",
    ] {
        assert!(listed.contains(prefix), "{listed}");
    }
    assert!(!listed.contains("demo:fast"));
}

// Older servers list Flash flags even without the engine. Only warn on an
// explicit negative capability report, leaving custom and offline setups alone.
fn flash_missing(help: &[u8]) -> bool {
    help.split(|&b| b == b'\n')
        .any(|line| line == b"Compiled flash: no")
}

fn warn_missing_flash(arguments: &[String]) {
    if !arguments
        .windows(2)
        .any(|a| a[0] == "--engine" && matches!(a[1].as_str(), "qwen4" | "flash" | "fitq2"))
    {
        return;
    }
    let binary = std::env::current_exe()
        .ok()
        .map(|p| p.with_file_name("oxe-server"))
        .filter(|p| p.is_file())
        .unwrap_or_else(|| "oxe-server".into());
    if let Ok(output) = std::process::Command::new(binary).arg("--help").output() {
        if output.status.success() && flash_missing(&output.stdout) {
            eprintln!("oxe models: warning: oxe-server lacks Flash support. Install the prebuilt release with install.sh or rebuild oxe-server with --features flash.");
        }
    }
}

#[test]
fn flash_probe_requires_explicit_negative_report() {
    assert!(flash_missing(
        b"usage: --engine flash\nCompiled flash: no\n"
    ));
    assert!(!flash_missing(b"Compiled flash: yes\n"));
    assert!(!flash_missing(b"usage: --engine flash"));
}

pub(super) fn image_config(
    model_path: PathBuf,
    manifest: &image_flow::images::Manifest,
) -> ModelConfig {
    ModelConfig {
        max_concurrent: 1,
        model: model_path,
        arguments: vec!["--engine".into(), "image".into()],
        context_window: 1,
        max_output: 1,
        allocation_budget: Budget {
            margin_bytes: 256 << 20,
            ..Default::default()
        },
        fast_alias: None,
        fast_mode: true,
        turbo_alias: None,
        turbo_mode: !manifest.is_declarative(),
        long_ctx_1m: false,
        advertised: true,
        strict_profile: Default::default(),
        fast_profile: Default::default(),
        turbo_profile: Default::default(),
    }
}
pub fn image_setup(args: &[String]) -> Result<(), String> {
    let usage = concat!(
        "usage: oxe image inspect PATH_OR_REPO [--json] | ",
        "oxe image add PATH_OR_REPO [--alias NAME] [--config PATH] [--dry-run]"
    );
    let [command, input, flags @ ..] = args else {
        return Err(usage.into());
    };
    let inspect = command == "inspect";
    let mut json = false;
    let mut dry = false;
    let mut alias = None;
    let mut config = None;
    let mut flags = flags.iter();
    while let Some(arg) = flags.next() {
        match arg.as_str() {
            "--json" if inspect => json = true,
            "--dry-run" if !inspect => dry = true,
            "--config" if !inspect && config.is_none() => {
                config = Some(Path::new(flags.next().ok_or(usage)?));
            }
            "--alias" if !inspect && alias.is_none() => {
                alias = Some(flags.next().ok_or(usage)?.as_str())
            }
            _ => return Err(usage.into()),
        }
    }
    let report = resolve_image(input)?;
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
        return Ok(());
    }
    println!(
        "{} · {} · {}\nTransformer {:.2} GiB · recommended RAM ~{} GiB\nText encoder {} · VAE {}",
        report.family,
        report.variant.as_deref().unwrap_or("variant ambiguous"),
        opt_ins::image_readiness_label(match report.readiness {
            image_resolver::Readiness::RunnableNow => "RunnableNow",
            image_resolver::Readiness::NeedsSetup => "NeedsSetup",
            image_resolver::Readiness::RecognizedPending => "RecognizedPending",
        }),
        report.weight_bytes as f64 / 1073741824.,
        report.recommended_ram_gib,
        report.text_encoder,
        report.vae
    );
    if inspect || report.manifest.is_none() {
        println!("{}", report.next_step);
    }
    if inspect {
        return Ok(());
    }
    register_image(&absolute(&rest_config(config))?, report, alias, dry)
}

pub fn register_klein(config: &Path, manifest: serde_json::Value) -> Result<(), String> {
    // Resolve the exact pinned filenames, then persist the validated manifest
    // under the catalogue lock just like an inferred local Klein manifest.
    let mut plan = tempfile::Builder::new()
        .suffix(".json")
        .tempfile()
        .map_err(|e| e.to_string())?;
    serde_json::to_writer(&mut plan, &manifest).map_err(|e| e.to_string())?;
    let mut report = resolve_image(plan.path().to_str().ok_or("invalid manifest path")?)?;
    report.manifest_path = None;
    let config = std::path::absolute(config).map_err(|e| e.to_string())?;
    register_image(&config, report, Some("flux2-klein"), false)
}

fn resolve_image(input: &str) -> Result<image_resolver::ResolvedImageModel, String> {
    let mut report = image_resolver::resolve(input)?;
    if let Some(m) = &report.manifest {
        let checked = if let Some(path) = &report.manifest_path {
            image_flow::images::Manifest::open(path)
        } else {
            serde_json::from_value(m.clone()).map_err(|e| e.to_string())
        };
        if let Err(e) = checked.and_then(|m| m.required()) {
            report.needs_setup(e)
        }
    }
    Ok(report)
}

fn register_image(
    path: &Path,
    report: image_resolver::ResolvedImageModel,
    alias: Option<&str>,
    dry: bool,
) -> Result<(), String> {
    let Some(manifest) = report.manifest else {
        if dry {
            println!("Dry run · registration unavailable");
            return Ok(());
        }
        return Err(report.next_step);
    };
    let id = alias.unwrap_or(if report.family == "ZImage" {
        "z-image-turbo"
    } else if report.family == "Flux2Klein" {
        "flux2-klein"
    } else {
        "ideogram-46"
    });
    if matches!(id, "" | "." | "..")
        || id.len() > 128
        || !id
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
    {
        return Err("Use a short alias with letters, numbers, dots, underscores or hyphens".into());
    }
    let dir = path
        .parent()
        .ok_or("missing config directory")?
        .join("images")
        .join(id);
    let generated = report.manifest_path.is_none();
    let model_path = report
        .manifest_path
        .unwrap_or_else(|| dir.join("manifest.json"));
    let parsed = serde_json::from_value(manifest.clone()).map_err(|e| e.to_string())?;
    let insert = |cfg: &mut Config| -> Result<(), String> {
        if cfg.models.contains_key(id) {
            return Err(format!("{id} already exists, choose another --alias"));
        }
        // A removed image can leave its generated manifest behind. Only
        // replace an unreferenced regular file in the managed directory.
        let replace = generated && model_path.exists();
        if replace
            && (dir.is_symlink()
                || model_path.is_symlink()
                || !model_path.is_file()
                || image_flow::images::Manifest::open(&model_path).is_err()
                || cfg.models.values().any(|m| m.model == model_path))
        {
            return Err("Manifest exists, choose another --alias".into());
        }
        cfg.models
            .insert(id.into(), image_config(model_path.clone(), &parsed));
        cfg.candidate()?;
        if generated && !dry {
            use std::io::Write;
            std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
            let mut tmp = tempfile::NamedTempFile::new_in(&dir).map_err(|e| e.to_string())?;
            tmp.write_all(manifest.to_string().as_bytes())
                .map_err(|e| e.to_string())?;
            tmp.as_file().sync_all().map_err(|e| e.to_string())?;
            if replace {
                tmp.persist(&model_path)
            } else {
                tmp.persist_noclobber(&model_path)
            }
            .map_err(|e| e.to_string())?;
        }
        Ok(())
    };
    if dry {
        insert(&mut load_or_empty(path)?)?;
        println!("Dry run · would register {id} in {}", path.display());
    } else {
        update_catalogue(path, insert)?;
        println!("Registered {id} in {}. Restart oxe serve.", path.display());
    }
    Ok(())
}

fn add(args: &[String]) -> ! {
    let mut model_path = None;
    let mut id = None;
    let mut ctx = None;
    let mut config = None;
    let mut image = false;
    let mut npu_prefill = None;
    let mut draft_model = None;
    let mut spec_type = None;
    let mut extra = vec![];
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--streamed-experts" | "--multimodal" => extra.push(args[i].clone()),
            "--hot-experts-bytes" => {
                i += 1;
                extra.extend([
                    "--hot-experts-bytes".into(),
                    value(args, i, "--hot-experts-bytes").into(),
                ]);
            }
            "--kind" => {
                i += 1;
                image = match value(args, i, "--kind") {
                    "image" => true,
                    "text" | "chat" | "llm" => false,
                    _ => usage("--kind takes text or image"),
                };
            }
            "--id" => {
                i += 1;
                id = Some(value(args, i, "--id").to_string());
            }
            "--ctx" => {
                i += 1;
                ctx = Some(
                    value(args, i, "--ctx")
                        .parse::<u32>()
                        .unwrap_or_else(|_| usage("--ctx takes a positive integer")),
                );
            }
            "--config" => {
                i += 1;
                config = Some(PathBuf::from(value(args, i, "--config")));
            }
            "--oxe-npu-prefill" => {
                i += 1;
                npu_prefill = Some(value(args, i, "--oxe-npu-prefill").to_string());
            }
            "--draft-model" | "-md" => {
                i += 1;
                draft_model = Some(value(args, i, "--draft-model").to_string());
            }
            "--spec-type" => {
                i += 1;
                spec_type = Some(value(args, i, "--spec-type").to_string());
            }
            flag if flag.starts_with('-') => usage(&format!("unknown flag {flag}")),
            path if model_path.is_none() => model_path = Some(PathBuf::from(path)),
            extra => usage(&format!("unexpected argument {extra}")),
        }
        i += 1;
    }
    let Some(model_path) = model_path else {
        usage("models add needs GGUF, FITQ, a checkpoint directory or an image manifest");
    };
    let model_path = absolute(&model_path).unwrap_or_else(|e| fail(&e));
    let id = id.unwrap_or_else(|| {
        (if model_path.is_dir() {
            model_path.file_name()
        } else {
            model_path.file_stem()
        })
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "model".into())
    });
    let path = rest_config(config.as_deref());
    let model = if image {
        if !extra.is_empty()
            || ctx.is_some()
            || npu_prefill.is_some()
            || draft_model.is_some()
            || spec_type.is_some()
        {
            usage("image models use manifest options");
        }
        let manifest = image_flow::images::Manifest::open(&model_path).unwrap_or_else(|e| fail(&e));
        let model = image_config(model_path, &manifest);
        save_model(&path, &id, model)
    } else {
        extra.extend([
            "--oxe-npu-prefill".into(),
            npu_prefill.unwrap_or_else(|| "auto".into()),
        ]);
        register(
            &path,
            &id,
            &model_path,
            ctx,
            &extra,
            draft_model.as_deref(),
            spec_type.as_deref(),
        )
    }
    .unwrap_or_else(|e| fail(&e));
    warn_missing_flash(&model.arguments);
    println!(
        "oxe models: {id}: ctx={} arguments={} budget={}",
        model.context_window,
        model.arguments.len(),
        serde_json::to_string(&model.allocation_budget.to_json()).unwrap_or_default()
    );
    println!("oxe models: wrote {}", path.display());
    std::process::exit(0)
}

pub fn direct_config(path: &str) -> Result<Config, String> {
    direct_config_with_args(path, Vec::new())
}
pub fn direct_config_with_args(path: &str, mut args: Vec<String>) -> Result<Config, String> {
    args.extend(["--oxe-npu-prefill".into(), "auto".into()]);
    let path = absolute(Path::new(path))?;
    let report = admission_report_with_opts(&path, None, &args, None, None)?;
    let mut cfg = Config::empty(default_config_path());
    cfg.models
        .insert("local".into(), model_from_admission(&path, &report)?);
    Ok(cfg)
}

pub fn register(
    path: &Path,
    id: &str,
    checkpoint: &Path,
    ctx: Option<u32>,
    extra: &[String],
    draft: Option<&str>,
    spec: Option<&str>,
) -> Result<ModelConfig, String> {
    let report = admission_report_with_opts(checkpoint, ctx, extra, draft, spec)?;
    let mut model = model_from_admission(checkpoint, &report)?;
    if id.ends_with(":fast")
        || id.ends_with(":strict")
        || id.ends_with(":turbo")
        || id.len() + ":fast".len() > 128
    {
        model.fast_mode = false;
        model.turbo_mode = false;
    }
    if id.len() + ":turbo".len() > 128 {
        model.turbo_mode = false;
    }
    save_model(path, id, model)
}

fn save_model(path: &Path, id: &str, mut model: ModelConfig) -> Result<ModelConfig, String> {
    update_catalogue(path, |cfg| {
        if let Some(previous) = cfg.models.get(id) {
            // Reinstalling a preset preserves visibility and the chosen profiles.
            model.advertised = previous.advertised;
            if previous.image() == model.image()
                && previous.audio_kind().is_none()
                && model.audio_kind().is_none()
            {
                if !model.image() {
                    model.long_ctx_1m = previous.long_ctx_1m;
                    model.strict_profile.clone_from(&previous.strict_profile);
                    model.fast_profile.clone_from(&previous.fast_profile);
                    model.turbo_profile.clone_from(&previous.turbo_profile);
                }
                model.max_concurrent = previous.max_concurrent;
                model.fast_mode = previous.fast_mode;
                model.fast_alias.clone_from(&previous.fast_alias);
                if !model.image() || model.turbo_mode {
                    model.turbo_mode = previous.turbo_mode;
                    model.turbo_alias.clone_from(&previous.turbo_alias);
                }
            }
            eprintln!("oxe models: replacing existing model {id}");
        }
        cfg.models.insert(id.to_owned(), model.clone());
        Ok(())
    })?;
    Ok(model)
}

fn rm(args: &[String]) -> ! {
    let mut id = None;
    let mut config = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--config" => {
                i += 1;
                config = Some(PathBuf::from(value(args, i, "--config")));
            }
            flag if flag.starts_with('-') => usage(&format!("unknown flag {flag}")),
            model if id.is_none() => id = Some(model.to_string()),
            extra => usage(&format!("unexpected argument {extra}")),
        }
        i += 1;
    }
    let Some(id) = id else {
        usage("models rm needs a model id");
    };
    let path = rest_config(config.as_deref());
    update_catalogue(&path, |cfg| {
        cfg.models
            .remove(&id)
            .ok_or_else(|| format!("model {id} is not configured in {}", path.display()))?;
        Ok(())
    })
    .unwrap_or_else(|e| fail(&e));
    println!("oxe models: removed {id} from {}", path.display());
    std::process::exit(0)
}

pub fn admission_report_with_opts(
    checkpoint: &Path,
    ctx: Option<u32>,
    extra: &[String],
    draft_model: Option<&str>,
    spec_type: Option<&str>,
) -> Result<Value, String> {
    let exe = std::env::current_exe().map_err(|e| format!("current executable: {e}"))?;
    let mut command = Command::new(exe);
    command.arg("admission").arg("--model").arg(checkpoint);
    if let Some(ctx) = ctx {
        command.args(["--ctx", &ctx.to_string()]);
    }
    command.args(extra);
    if let Some(draft) = draft_model {
        command.args(["--draft-model", draft]);
    }
    if let Some(spec) = spec_type {
        command.args(["--spec-type", spec]);
    }
    command.arg("--json");
    let output = command
        .output()
        .map_err(|e| format!("run oxe admission: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "oxe admission failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    serde_json::from_slice(&output.stdout)
        .map_err(|e| format!("oxe admission printed invalid JSON: {e}"))
}

pub fn model_from_admission(checkpoint: &Path, report: &Value) -> Result<ModelConfig, String> {
    let arguments = report
        .get("arguments")
        .and_then(Value::as_array)
        .ok_or("the admission report has no arguments array")?
        .iter()
        .map(|v| {
            v.as_str()
                .map(str::to_owned)
                .ok_or_else(|| "the admission arguments must be strings".to_string())
        })
        .collect::<Result<Vec<_>, _>>()?;
    let limits = report
        .get("limits")
        .ok_or("the admission report has no limits")?;
    let context_window = u32_value(limits.get("context_window"), "context_window")?;
    let max_output = u32_value(limits.get("max_output"), "max_output")?;
    if max_output > context_window {
        return Err(format!(
            "the admission report has max_output {max_output} above context_window {context_window}; narrow it before adding"
        ));
    }
    let budget = limits
        .get("allocation_budget")
        .ok_or("the admission report has no allocation_budget")?;
    let bytes = |key: &str| {
        budget
            .get(key)
            .and_then(Value::as_u64)
            .ok_or_else(|| format!("the admission report has no allocation_budget.{key}"))
    };
    Ok(ModelConfig {
        max_concurrent: DEFAULT_CHAT_CONCURRENCY,
        model: absolute(checkpoint)?,
        arguments,
        context_window,
        max_output,
        allocation_budget: Budget {
            kv_bytes_per_position: bytes("kv_bytes_per_position")?,
            scratch_bytes: bytes("scratch_bytes")?,
            mtp_state_bytes: bytes("mtp_state_bytes")?,
            margin_bytes: bytes("margin_bytes")?,
        },
        fast_alias: None,
        fast_mode: report["speculative"] != false,
        long_ctx_1m: false,
        advertised: true,
        strict_profile: Default::default(),
        fast_profile: Default::default(),
        turbo_profile: Default::default(),
        turbo_alias: None,
        turbo_mode: report["speculative"] == true,
    })
}

fn u32_value(value: Option<&Value>, key: &str) -> Result<u32, String> {
    value
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .filter(|v| *v > 0)
        .ok_or_else(|| format!("the admission report has no positive {key}"))
}

pub fn run_import_oxa(args: &[String]) -> ! {
    let mut from = None;
    let mut dry_run = false;
    let mut force = false;
    let mut keep_binary = false;
    let mut config = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--from" => {
                i += 1;
                from = Some(PathBuf::from(value(args, i, "--from")));
            }
            "--config" => {
                i += 1;
                config = Some(PathBuf::from(value(args, i, "--config")));
            }
            "--dry-run" => dry_run = true,
            "--force" => force = true,
            "--keep-binary" => keep_binary = true,
            "-h" | "--help" => usage(
                "usage: oxe import-oxa [--from PATH] [--config PATH] [--dry-run] [--force] [--keep-binary]",
            ),
            flag => usage(&format!("unknown argument {flag}")),
        }
        i += 1;
    }
    let from = from.unwrap_or_else(|| {
        std::env::var_os("HOME")
            .map(|home| PathBuf::from(home).join(".oxa/agent/settings.json"))
            .unwrap_or_else(|| PathBuf::from(".oxa/agent/settings.json"))
    });
    let text = std::fs::read_to_string(&from)
        .unwrap_or_else(|e| fail(&format!("{}: {e}", from.display())));
    let value: Value =
        serde_json::from_str(&text).unwrap_or_else(|e| fail(&format!("{}: {e}", from.display())));
    let imported = import_value(&value).unwrap_or_else(|e| fail(&e));
    let path = rest_config(config.as_deref());
    let merge = |cfg: &mut Config| {
        let collisions: Vec<_> = imported
            .models
            .keys()
            .filter(|id| cfg.models.contains_key(*id))
            .cloned()
            .collect();
        if !collisions.is_empty() && !force {
            return Err(format!(
                "{} already configures {}; pass --force to overwrite",
                path.display(),
                collisions.join(", ")
            ));
        }
        // The default engine stays "oxe-server beside the oxe executable": the source's binary
        // path is another machine's install location, so it is copied only when asked for.
        if keep_binary {
            cfg.binary = imported.binary.or_else(|| cfg.binary.take());
        }
        cfg.idle_unload_seconds = imported.idle_unload_seconds;
        cfg.startup_timeout_seconds = imported.startup_timeout_seconds;
        cfg.environment = imported.environment;
        for (id, model) in imported.models {
            cfg.models.insert(id, model);
        }
        Ok(())
    };
    if dry_run {
        let mut cfg = load_or_empty(&path).unwrap_or_else(|e| fail(&e));
        merge(&mut cfg).unwrap_or_else(|e| fail(&e));
        print!("{}", cfg.candidate().unwrap_or_else(|e| fail(&e)));
        eprintln!(
            "oxe import-oxa: dry run; {} was not modified",
            path.display()
        );
        std::process::exit(0)
    }
    let cfg = update_catalogue(&path, merge).unwrap_or_else(|e| fail(&e));
    println!(
        "oxe import-oxa: imported {} model(s) from {} into {}",
        cfg.models.len(),
        from.display(),
        path.display()
    );
    println!("oxe import-oxa: {} was not modified", from.display());
    std::process::exit(0)
}

/// Convert an oxa settings document. Only `oxa.local` is read.
fn import_value(value: &Value) -> Result<Config, String> {
    let root = value.get("oxa").unwrap_or(value);
    let local = root
        .get("local")
        .ok_or("settings have no oxa.local section")?;
    let models = local
        .get("models")
        .and_then(Value::as_object)
        .filter(|m| !m.is_empty())
        .ok_or("oxa.local.models is missing or empty")?;
    let limits = local
        .get("limits")
        .and_then(Value::as_object)
        .ok_or("oxa.local.limits is missing")?;
    let mut cfg = Config::empty(default_config_path());
    cfg.binary = local
        .get("binary")
        .and_then(Value::as_str)
        .map(PathBuf::from);
    cfg.idle_unload_seconds = local
        .get("idle_unload_seconds")
        .and_then(Value::as_u64)
        .unwrap_or(cfg.idle_unload_seconds);
    cfg.startup_timeout_seconds = local
        .get("startup_timeout_seconds")
        .and_then(Value::as_u64)
        .unwrap_or(cfg.startup_timeout_seconds);
    if let Some(env) = local.get("environment") {
        let env = env
            .as_object()
            .ok_or("oxa.local.environment must be an object")?;
        for (key, value) in env {
            let value = value
                .as_str()
                .ok_or_else(|| format!("oxa.local.environment.{key} must be a string"))?;
            cfg.environment.insert(key.clone(), value.to_string());
        }
    }
    for (id, entry) in models {
        let model = entry
            .get("model")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("oxa.local.models.{id}.model is missing"))?;
        let arguments = match entry.get("arguments") {
            None => Vec::new(),
            Some(value) => value
                .as_array()
                .ok_or_else(|| format!("oxa.local.models.{id}.arguments must be an array"))?
                .iter()
                .map(|v| {
                    v.as_str()
                        .map(str::to_owned)
                        .ok_or_else(|| format!("oxa.local.models.{id}.arguments must be strings"))
                })
                .collect::<Result<Vec<_>, _>>()?,
        };
        let limit = limits
            .get(id)
            .ok_or_else(|| format!("oxa.local.limits.{id} is missing"))?;
        let positive = |key: &str| -> Result<u32, String> {
            limit
                .get(key)
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .filter(|v| *v > 0)
                .ok_or_else(|| format!("oxa.local.limits.{id}.{key} must be a positive integer"))
        };
        let budget = limit.get("allocation_budget").ok_or_else(|| {
            format!("oxa.local.limits.{id}.allocation_budget is missing; add the four allocation components")
        })?;
        let bytes = |key: &str| -> Result<u64, String> {
            budget.get(key).and_then(Value::as_u64).ok_or_else(|| {
                format!(
                    "oxa.local.limits.{id}.allocation_budget.{key} must be a non-negative integer"
                )
            })
        };
        let context_window = positive("context_window")?;
        let max_output = positive("max_output")?;
        if max_output > context_window {
            return Err(format!(
                "oxa.local.limits.{id}.max_output ({max_output}) exceeds context_window ({context_window})"
            ));
        }
        let fast_alias = match entry.get("fast_alias") {
            None | Some(Value::Null) => None,
            Some(Value::String(s))
                if !s.is_empty() && s.len() <= 128 && !s.chars().any(char::is_control) =>
            {
                Some(s.clone())
            }
            Some(_) => {
                return Err(format!(
                    "oxa.local.models.{id}.fast_alias must be a valid non-empty string"
                ))
            }
        };
        let image = arguments.windows(2).any(|a| a == ["--engine", "image"]);
        let fast_mode = match entry.get("fast_mode") {
            None | Some(Value::Null) => {
                image
                    || (!id.ends_with(":fast")
                        && !id.ends_with(":strict")
                        && !id.ends_with(":turbo")
                        && id.len() + ":fast".len() <= 128)
            }
            Some(Value::Bool(b)) => *b,
            Some(_) => return Err(format!("oxa.local.models.{id}.fast_mode must be a boolean")),
        };
        let turbo_alias = match entry.get("turbo_alias") {
            None | Some(Value::Null) => None,
            Some(Value::String(s))
                if !s.is_empty() && s.len() <= 128 && !s.chars().any(char::is_control) =>
            {
                Some(s.clone())
            }
            Some(_) => {
                return Err(format!(
                    "oxa.local.models.{id}.turbo_alias must be a valid non-empty string"
                ))
            }
        };
        let turbo_mode = match entry.get("turbo_mode") {
            None | Some(Value::Null) => image,
            Some(Value::Bool(b)) => *b,
            Some(_) => {
                return Err(format!(
                    "oxa.local.models.{id}.turbo_mode must be a boolean"
                ))
            }
        };
        cfg.models.insert(
            id.clone(),
            ModelConfig {
                max_concurrent: DEFAULT_CHAT_CONCURRENCY,
                model: PathBuf::from(model),
                arguments,
                context_window,
                max_output,
                allocation_budget: Budget {
                    kv_bytes_per_position: bytes("kv_bytes_per_position")?,
                    scratch_bytes: bytes("scratch_bytes")?,
                    mtp_state_bytes: bytes("mtp_state_bytes")?,
                    margin_bytes: bytes("margin_bytes")?,
                },
                fast_alias,
                fast_mode,
                turbo_alias,
                turbo_mode,
                long_ctx_1m: false,
                advertised: true,
                strict_profile: Default::default(),
                fast_profile: Default::default(),
                turbo_profile: Default::default(),
            },
        );
    }
    Ok(cfg)
}

fn value<'a>(args: &'a [String], i: usize, flag: &str) -> &'a str {
    args.get(i)
        .map(String::as_str)
        .unwrap_or_else(|| usage(&format!("missing value for {flag}")))
}

fn usage(message: &str) -> ! {
    eprintln!("{message}\n  oxe models list | add <path> [--kind text|image] [--id ID] [--ctx N] [--streamed-experts] [--hot-experts-bytes N] [--multimodal] | rm ID\n  oxe import-oxa [--from PATH] [--dry-run] [--force] [--keep-binary]");
    std::process::exit(2)
}

fn fail(message: &str) -> ! {
    eprintln!("oxe: {message}");
    std::process::exit(1)
}

#[cfg(test)]
mod fast_alias_tests {
    use super::*;

    #[test]
    fn reinstall_keeps_long_context_route() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("models.toml");
        std::fs::write(
            &path,
            r#"[models.qwen]
model="/old"
long_ctx_1m=true
arguments=["--engine","qwen4"]
context_window=16384
max_output=1024
[models.qwen.allocation_budget]
kv_bytes_per_position=1
scratch_bytes=1
mtp_state_bytes=0
margin_bytes=1
"#,
        )
        .unwrap();
        let mut model = Config::load(&path).unwrap().models["qwen"].clone();
        model.model = "/new".into();
        model.long_ctx_1m = false;
        save_model(&path, "qwen", model).unwrap();
        assert!(Config::load(&path).unwrap().models["qwen"].long_ctx_1m);
    }

    #[test]
    fn invalid_catalogue_never_replaces_live_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("models.toml");
        let original = "[models.art]\nkind='image'\nmodel='/srv/art.json'\n";
        std::fs::write(&path, original).unwrap();
        for id in ["bad\nid", "art:strict"] {
            let result = update_catalogue(&path, |cfg| {
                cfg.models.insert(id.into(), cfg.models["art"].clone());
                Ok(())
            });
            assert!(result.is_err(), "{id:?}");
            assert_eq!(std::fs::read_to_string(&path).unwrap(), original);
        }
    }

    #[test]
    fn concurrent_catalogue_edits_replace_inode_and_preserve_updates() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("models.toml");
        let snapshot = dir.path().join("original");
        update_catalogue(&path, |_| Ok(())).unwrap();
        std::fs::hard_link(&path, &snapshot).unwrap();
        std::thread::scope(|scope| {
            for id in ["one", "two", "three", "four"] {
                let path = &path;
                scope.spawn(move || {
                    update_catalogue(path, |cfg| {
                        cfg.environment.insert(id.into(), id.into());
                        Ok(())
                    })
                    .unwrap()
                });
            }
        });
        assert!(Config::load(&snapshot).unwrap().environment.is_empty());
        assert_eq!(Config::load(&path).unwrap().environment.len(), 4);
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 3);
    }

    #[test]
    fn voice_catalog_roundtrip() {
        let path = Path::new("models.toml");
        for kind in ["audio", "realtime"] {
            let text = format!("[models.voice]\nkind='{kind}'\nmodel='dual-ar-fixture-v1'");
            let cfg = Config::parse(path, &text).unwrap();
            assert_eq!(cfg.models["voice"].audio_kind(), Some(kind));
            assert_eq!(cfg.models["voice"].resolved_fast_alias("voice"), None);
            assert_eq!(Config::parse(path, &cfg.to_toml()).unwrap(), cfg);
            assert!(
                Config::parse(path, &text.replace("dual-ar-fixture-v1", "unverified")).is_err()
            );
        }
    }
    #[test]
    fn catalog_reserves_implicit_exact_aliases_for_text_models() {
        let catalog = |route: &str| {
            format!(
                r#"
[models.demo]
model = "/models/demo.gguf"
context_window = 4096
max_output = 64
allocation_budget = {{ kv_bytes_per_position = 1, scratch_bytes = 0, mtp_state_bytes = 0, margin_bytes = 1 }}
[models.demo.strict]
alias = "exact"

[models.other]
model = "/models/other.gguf"
context_window = 4096
max_output = 64
allocation_budget = {{ kv_bytes_per_position = 1, scratch_bytes = 0, mtp_state_bytes = 0, margin_bytes = 1 }}
{route}
"#
            )
        };
        let path = Path::new("models.toml");
        for mode in ["fast", "turbo"] {
            for alias in ["demo:strict", "other:strict"] {
                for context in [4096, 8192] {
                    let text = catalog(&format!(
                        "[models.other.{mode}]\nalias = '{alias}'\ncontext_window = {context}"
                    ));
                    let err = Config::parse(path, &text).unwrap_err();
                    assert!(err.contains("reserved for Exact"), "{err}");
                }
            }
        }
        assert!(Config::parse(
            path,
            &catalog("[models.other.strict]\nalias = 'other:strict'")
        )
        .is_ok());
    }

    #[test]
    fn image_modes_and_reserved_strict_alias() {
        let path = Path::new("models.toml");
        let base = "[models.art]\nkind='image'\nmodel='/srv/art.json'\n";
        let parse = |extra: &str| Config::parse(path, &format!("{base}{extra}"));
        for extra in ["", "fast_mode=true"] {
            assert_eq!(
                parse(extra).unwrap().models["art"].routes("art"),
                [
                    ("art".into(), "fast"),
                    ("art:strict".into(), "strict"),
                    ("art:fast".into(), "fast"),
                    ("art:turbo".into(), "turbo"),
                ]
            );
        }
        let mut exact = parse("fast_mode=false")
            .unwrap()
            .models
            .remove("art")
            .unwrap();
        assert_eq!(
            exact.routes("art"),
            [
                ("art".into(), "strict"),
                ("art:strict".into(), "strict"),
                ("art:fast".into(), "fast"),
                ("art:turbo".into(), "turbo"),
            ]
        );
        exact.fast_profile.enabled = Some(false);
        assert_eq!(exact.resolved_fast_alias("art"), None);
        let cfg = parse("fast_mode=false\nfast_alias='quick'\nturbo_mode=false").unwrap();
        assert_eq!(
            cfg.models["art"].routes("art"),
            [
                ("art".into(), "strict"),
                ("art:strict".into(), "strict"),
                ("quick".into(), "fast"),
            ]
        );
        assert_eq!(Config::parse(path, &cfg.to_toml()).unwrap(), cfg);
        assert!(parse("fast_alias='art:strict'").is_err());
        assert!(parse("[models.'art:strict']\nkind='image'\nmodel='/srv/b.json'").is_err());
    }

    #[test]
    fn image_catalog_roundtrip() {
        let path = Path::new("models.toml");
        let cfg =
            Config::parse(path, "[models.card]\nkind='image'\nmodel='/srv/card.json'").unwrap();
        let saved = cfg.to_toml();
        assert!(!saved.contains("context_window"));
        assert_eq!(Config::parse(path, &saved).unwrap(), cfg);
    }
    #[test]
    fn explicit_draft_model_survives_catalog_round_trip() {
        let path = Path::new("models.toml");
        let cfg = Config::parse(
            path,
            r#"
[models.qwen4]
model = "/models/qwen4.gguf"
draft_model = "/models/dflash2.gguf"
arguments = ["--engine", "qwen4"]
context_window = 16384
max_output = 4096
[models.qwen4.allocation_budget]
kv_bytes_per_position = 11520
scratch_bytes = 2147483648
mtp_state_bytes = 0
margin_bytes = 1073741824
"#,
        )
        .unwrap();
        assert_eq!(
            cfg.models["qwen4"].arguments,
            ["--engine", "qwen4", "--draft-model", "/models/dflash2.gguf"]
        );
        assert_eq!(Config::parse(path, &cfg.to_toml()).unwrap(), cfg);
    }

    #[test]
    fn fast_mode_auto_derives_alias_explicit_overrides_and_collisions_fail() {
        let toml = r#"
version = 1

[models.qwen4]
model = "/models/qwen4.gguf"
arguments = ["--engine", "qwen4"]
context_window = 16384
max_output = 4096
fast_mode = true

[models.qwen4.allocation_budget]
kv_bytes_per_position = 1024
scratch_bytes = 1024
mtp_state_bytes = 0
margin_bytes = 1048576

[models.minicpm5]
model = "/models/minicpm5.gguf"
arguments = ["--engine", "oxe"]
context_window = 16384
max_output = 4096
fast_alias = "minicpm5-turbo"

[models.minicpm5.allocation_budget]
kv_bytes_per_position = 1024
scratch_bytes = 1024
mtp_state_bytes = 0
margin_bytes = 1048576
"#;
        let cfg = Config::parse(Path::new("/tmp/models.toml"), toml).unwrap();
        assert_eq!(
            cfg.models["qwen4"].resolved_fast_alias("qwen4").as_deref(),
            Some("qwen4:fast")
        );
        assert_eq!(
            cfg.models["minicpm5"]
                .resolved_fast_alias("minicpm5")
                .as_deref(),
            Some("minicpm5-turbo")
        );
        // Round-trip through to_toml() preserves both fast_mode and explicit fast_alias.
        let reparsed = Config::parse(Path::new("/tmp/models.toml"), &cfg.to_toml()).unwrap();
        assert!(reparsed.models["qwen4"].fast_mode);
        assert_eq!(reparsed.models["qwen4"].fast_alias, None);
        assert_eq!(
            reparsed.models["minicpm5"].fast_alias.as_deref(),
            Some("minicpm5-turbo")
        );

        // Collision between fast_alias and another model id is refused.
        let colliding = toml.replace("minicpm5-turbo", "qwen4");
        assert!(Config::parse(Path::new("/tmp/models.toml"), &colliding).is_err());
    }

    #[test]
    fn turbo_mode_auto_derives_alias_explicit_overrides_and_collisions_fail() {
        let toml = r#"
version = 1

[models.qwen4]
model = "/models/qwen4.gguf"
arguments = ["--engine", "qwen4"]
context_window = 16384
max_output = 4096
fast_mode = true
turbo_mode = true

[models.qwen4.allocation_budget]
kv_bytes_per_position = 1024
scratch_bytes = 1024
mtp_state_bytes = 0
margin_bytes = 1048576

[models.minicpm5]
model = "/models/minicpm5.gguf"
arguments = ["--engine", "oxe"]
context_window = 16384
max_output = 4096
turbo_alias = "minicpm5-max"

[models.minicpm5.allocation_budget]
kv_bytes_per_position = 1024
scratch_bytes = 1024
mtp_state_bytes = 0
margin_bytes = 1048576
"#;
        let cfg = Config::parse(Path::new("/tmp/models.toml"), toml).unwrap();
        assert_eq!(
            cfg.models["qwen4"].resolved_turbo_alias("qwen4").as_deref(),
            Some("qwen4:turbo")
        );
        assert_eq!(
            cfg.models["minicpm5"]
                .resolved_turbo_alias("minicpm5")
                .as_deref(),
            Some("minicpm5-max")
        );
        let reparsed = Config::parse(Path::new("/tmp/models.toml"), &cfg.to_toml()).unwrap();
        assert!(reparsed.models["qwen4"].turbo_mode);
        assert_eq!(reparsed.models["qwen4"].turbo_alias, None);
        assert_eq!(
            reparsed.models["minicpm5"].turbo_alias.as_deref(),
            Some("minicpm5-max")
        );

        // Collision between turbo_alias and another model's fast_alias is refused.
        let colliding = toml.replace("minicpm5-max", "qwen4:fast");
        assert!(Config::parse(Path::new("/tmp/models.toml"), &colliding).is_err());
    }

    #[test]
    fn llm_defaults_to_fast_mode_and_explicit_opt_out_round_trips() {
        let toml = r#"
version = 1

[models.nano]
model = "/models/nano"
arguments = ["--engine", "nemochonk"]
context_window = 32768
max_output = 4096

[models.nano.allocation_budget]
kv_bytes_per_position = 1024
scratch_bytes = 1024
mtp_state_bytes = 0
margin_bytes = 1048576

[models.strict_only]
model = "/models/strict.gguf"
arguments = ["--engine", "qwen4"]
context_window = 16384
max_output = 4096
fast_mode = false

[models.strict_only.allocation_budget]
kv_bytes_per_position = 1024
scratch_bytes = 1024
mtp_state_bytes = 0
margin_bytes = 1048576
"#;
        let path = Path::new("/tmp/models.toml");
        let cfg = Config::parse(path, toml).unwrap();
        assert!(cfg.models["nano"].fast_mode);
        assert_eq!(
            cfg.models["nano"].routes("nano"),
            vec![("nano".into(), "strict"), ("nano:fast".into(), "fast")]
        );
        assert!(!cfg.models["strict_only"].fast_mode);
        assert_eq!(
            cfg.models["strict_only"].routes("strict_only"),
            vec![("strict_only".into(), "strict")]
        );

        let mut cfg = cfg;
        let model = cfg.models.get_mut("strict_only").unwrap();
        model.strict_profile = serde_json::from_value(json!({
            "prefill":"strict_hmx","placement":"quiet","kv_mode":"q8","context_window":8192
        }))
        .unwrap();
        let saved = cfg.to_toml();
        assert!(saved.contains("fast_mode = false"), "{saved}");
        let reparsed = Config::parse(path, &saved).unwrap();
        assert_eq!(reparsed, cfg);

        // Collision with a literal `nano:fast` model id fails unless nano opts out.
        let colliding = format!(
            "{toml}\n[models.'nano:fast']\nmodel = \"/models/other.gguf\"\narguments = []\ncontext_window = 4096\nmax_output = 1024\n[models.'nano:fast'.allocation_budget]\nkv_bytes_per_position = 1\nscratch_bytes = 0\nmtp_state_bytes = 0\nmargin_bytes = 1048576\n"
        );
        assert!(Config::parse(path, &colliding).is_err());

        // Audio models never expose :fast and refuse fast_mode = true.
        let audio = "[models.voice]\nkind='audio'\nmodel='dual-ar-fixture-v1'\n";
        let audio_cfg = Config::parse(path, audio).unwrap();
        assert!(!audio_cfg.models["voice"].fast_mode);
        assert!(!audio_cfg.to_toml().contains("fast_mode"));
        assert!(Config::parse(path, &format!("{audio}fast_mode = true\n")).is_err());
    }
}
