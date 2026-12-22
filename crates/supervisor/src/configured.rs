//! User-only local factory. The caller has already selected the default-off setting.
use crate::engine::StreamOpts;
use crate::launch_profile::{from_user_settings, InstalledLayout, InstalledModel};
use crate::lifecycle::{Model, Policy};
use crate::native::{LocalEngine, LocalModel};
use crate::proto::{codes, Engine, OxaError};
use crate::Config;
use oxe_control::advertise::{npu_active, remove_flags, KvMode, VariantProfile};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

pub const LOCAL_SETTING: &str = "oxa.engine.inProcessLocal";

/// Only pass the user settings' oxa.local subtree and private agent directory.
/// Merged project settings must never select a binary, arguments or environment.
/// Discovery does not inspect binaries/weights, credentials or sockets or start a process.
/// With no binary override, only the OS-reported oxa executable path is queried.
/// The embedding executable must call [`crate::platform::child_entry`] before its
/// own argument parsing so a scope-required child can wait safely before engine exec.
pub fn configured_engine(
    local: Option<&Value>,
    private_dir: PathBuf,
    opts: StreamOpts,
) -> Result<Arc<dyn Engine>, OxaError> {
    configured_local_engine(local, private_dir, opts).map(|engine| engine as Arc<dyn Engine>)
}

/// Build the same user-only native engine while retaining its guest entry point.
pub fn configured_local_engine(
    local: Option<&Value>,
    private_dir: PathBuf,
    opts: StreamOpts,
) -> Result<Arc<LocalEngine>, OxaError> {
    let mut expanded = local.cloned().ok_or_else(invalid)?;
    let sisters = expand_profiles(&mut expanded)?;
    let local = expanded.as_object().ok_or_else(invalid)?;
    if local.keys().any(|k| {
        !matches!(
            k.as_str(),
            "binary"
                | "models"
                | "limits"
                | "environment"
                | "idle_unload_seconds"
                | "startup_timeout_seconds"
        )
    }) {
        return Err(invalid());
    }
    let binary = match local.get("binary") {
        Some(value) => PathBuf::from(value.as_str().ok_or_else(invalid)?),
        None => sibling_binary(&std::env::current_exe().map_err(|_| invalid())?)?,
    };
    let entries = local
        .get("models")
        .and_then(Value::as_object)
        .filter(|v| !v.is_empty())
        .ok_or_else(invalid)?;
    let limits = local
        .get("limits")
        .and_then(Value::as_object)
        .ok_or_else(invalid)?;
    if limits.len() != entries.len() || limits.keys().any(|k| !entries.contains_key(k)) {
        return Err(invalid());
    }
    let environment = match local.get("environment") {
        None => BTreeMap::new(),
        Some(value) => value
            .as_object()
            .ok_or_else(invalid)?
            .iter()
            .map(|(key, value)| Ok((key.clone(), value.as_str().ok_or_else(invalid)?.to_owned())))
            .collect::<Result<_, OxaError>>()?,
    };
    let mut installed = BTreeMap::new();
    let mut fast_aliases: BTreeMap<String, Option<String>> = BTreeMap::new();
    let mut turbo_aliases: BTreeMap<String, Option<String>> = BTreeMap::new();
    let mut sanitized_local = local.clone();
    let sanitized_models = sanitized_local
        .get_mut("models")
        .and_then(Value::as_object_mut)
        .ok_or_else(invalid)?;
    for (alias, entry) in entries {
        let model = PathBuf::from(
            entry
                .get("model")
                .and_then(Value::as_str)
                .ok_or_else(invalid)?,
        );
        let arguments = match entry.get("arguments") {
            None => Vec::new(),
            Some(value) => value
                .as_array()
                .ok_or_else(invalid)?
                .iter()
                .map(|v| v.as_str().map(str::to_owned).ok_or_else(invalid))
                .collect::<Result<_, _>>()?,
        };
        let explicit_fast = match entry.get("fast_alias") {
            None | Some(Value::Null) => None,
            Some(v) => {
                let s = v.as_str().filter(|s| !s.is_empty()).ok_or_else(invalid)?;
                Some(s.to_owned())
            }
        };
        let fast_mode = match entry.get("fast_mode") {
            None | Some(Value::Null) => true,
            Some(v) => v.as_bool().ok_or_else(invalid)?,
        };
        let resolved_fast = explicit_fast.or_else(|| fast_mode.then(|| format!("{alias}:fast")));
        fast_aliases.insert(alias.clone(), resolved_fast);
        let explicit_turbo = match entry.get("turbo_alias") {
            None | Some(Value::Null) => None,
            Some(v) => {
                let s = v.as_str().filter(|s| !s.is_empty()).ok_or_else(invalid)?;
                Some(s.to_owned())
            }
        };
        let turbo_mode = match entry.get("turbo_mode") {
            None | Some(Value::Null) => true,
            Some(v) => v.as_bool().ok_or_else(invalid)?,
        };
        let resolved_turbo =
            explicit_turbo.or_else(|| turbo_mode.then(|| format!("{alias}:turbo")));
        turbo_aliases.insert(alias.clone(), resolved_turbo);
        if let Some(obj) = sanitized_models
            .get_mut(alias)
            .and_then(Value::as_object_mut)
        {
            obj.remove("fast_alias");
            obj.remove("fast_mode");
            obj.remove("turbo_alias");
            obj.remove("turbo_mode");
        }
        installed.insert(alias.clone(), InstalledModel { model, arguments });
    }
    let layout = Arc::new(InstalledLayout {
        binary,
        models: installed,
        environment,
    });
    let user = Arc::new(serde_json::json!({"oxa":{"local":sanitized_local}}));
    let startup = duration(
        local.get("startup_timeout_seconds"),
        Duration::from_secs(180),
    )?;
    let policy = Policy {
        idle_timeout: match local.get("idle_unload_seconds") {
            Some(Value::Null) => None,
            value => Some(duration(value, Duration::from_secs(7200))?),
        },
    };
    let mut models = Vec::new();
    for alias in entries.keys() {
        let value = &limits[alias];
        let fields = value.as_object().ok_or_else(invalid)?;
        if fields.contains_key("required_available_bytes") {
            return Err(crate::admission::invalid());
        }
        if fields.keys().any(|k| {
            !matches!(
                k.as_str(),
                "context_window" | "max_output" | "allocation_budget" | "thinking" | "images"
            )
        }) {
            return Err(invalid());
        }
        let context = limit(value, "context_window")?;
        let budget = value["allocation_budget"].clone();
        crate::admission::required(&budget, context, 0)?;
        let mut profile = from_user_settings(&user, &layout, alias, 1).map_err(|_| invalid())?;
        crate::admission::bind_context(&mut profile.arguments, context)?;
        if profile.arguments.iter().any(|word| {
            word.to_str().is_some_and(|word| {
                matches!(
                    word.split('=').next().unwrap_or(""),
                    "--api-key" | "--api-key-file"
                )
            })
        }) || profile
            .environment
            .keys()
            .any(|key| key.starts_with("OXE_API_KEY"))
        {
            return Err(invalid());
        }
        let npu = npu_active(&layout.models[alias].arguments);
        let sister = sisters.get(alias).cloned();
        let alias_owned = alias.clone();
        let fast_alias = fast_aliases.get(alias).cloned().flatten();
        let turbo_alias = turbo_aliases.get(alias).cloned().flatten();
        let fast_alias_launch = fast_alias.clone();
        let turbo_alias_launch = turbo_alias.clone();
        let layout = layout.clone();
        let user = user.clone();
        models.push(LocalModel {
            alias: alias.clone(),
            fast_alias,
            turbo_alias,
            context_window: context,
            max_output: limit(value, "max_output")?,
            thinking: optional_bool(value, "thinking")?,
            images: optional_bool(value, "images")?,
            launch: Arc::new(move |port| {
                let mut profile =
                    from_user_settings(&user, &layout, &alias_owned, port).map_err(|_| invalid())?;
                crate::admission::bind_context(&mut profile.arguments, context)?;
                if let Some((base, mode)) = &sister {
                    // Keep the public request ID as the child's relaxed alias.
                    // The supervisor gives this process its own lifecycle ID.
                    let i = profile.arguments.iter()
                        .position(|a| a == "--alias").ok_or_else(invalid)?;
                    *profile.arguments.get_mut(i + 1).ok_or_else(invalid)? = base.into();
                    profile.arguments.extend([
                        format!("--{mode}-alias").into(),
                        alias_owned.clone().into(),
                    ]);
                }
                append_mode_aliases(
                    &mut profile.arguments,
                    fast_alias_launch.as_deref(),
                    turbo_alias_launch.as_deref(),
                );
                // Check only at cold load/switch, before creating child authentication.
                // Discovery never inspects weights or runs the engine.
                let required = required_for_weights(&profile.model, &budget, context)?;
                use std::os::unix::fs::PermissionsExt;
                if !std::fs::metadata(&profile.binary)
                    .is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
                {
                    return Err(OxaError::new(codes::NOT_FOUND,
                        "Local engine binary is missing or not executable; install oxe-server beside oxa or set oxa.local.binary."));
                }
                if profile.arguments.windows(2).any(|pair| pair[0] == "--engine" && pair[1] == "flash")
                    || profile.arguments.iter().any(|word| word == "--engine=flash")
                {
                    return Err(OxaError::unsupported("Flash streaming-budget admission in the resident local factory"));
                }
                Ok(Model { name: alias_owned.clone(), required_available_bytes: required, config: Config {
                    executable: profile.binary,
                    arguments: profile.arguments,
                    environment: profile
                        .environment
                        .into_iter()
                        .map(|(k, v)| (k.into(), v.into()))
                        .collect(),
                    startup_timeout: startup,
                    health_interval: Duration::from_millis(250),
                    unhealthy_limit: 2,
                    term_grace: Duration::from_secs(if npu { 8 } else { 3 }),
                    restart_backoff: Duration::from_secs(1),
                    max_restarts: 1,
                }})
            }),
        });
    }
    Ok(Arc::new(LocalEngine::new(
        models,
        private_dir,
        opts,
        policy,
    )?))
}
/// Expand user-only profiles before the launch parser checks its closed schema.
/// No filesystem access or implicit hardware detection during discovery.
fn expand_profiles(
    local: &mut Value,
) -> Result<BTreeMap<String, (String, &'static str)>, OxaError> {
    let mut sisters = BTreeMap::new();
    let ids: Vec<_> = local
        .get("models")
        .and_then(Value::as_object)
        .ok_or_else(invalid)?
        .keys()
        .cloned()
        .collect();
    for id in ids {
        let original = local["models"][&id].clone();
        let mut entry = original.clone();
        let obj = entry.as_object_mut().ok_or_else(invalid)?;
        let modes = [
            ("fast", "fast_profile", "fast"),
            ("turbo", "turbo_profile", "turbo"),
        ];
        if !modes
            .iter()
            .any(|(_, key, table)| obj.contains_key(*key) || obj.contains_key(*table))
        {
            continue;
        }
        // Explicit profiles own their aliases. Pin the shared target's
        // precision even when the caller also supplies legacy tuning.
        let ctx = limit(&local["limits"][&id], "context_window")?;
        let max_output = limit(&local["limits"][&id], "max_output")?;
        let base = VariantProfile::default().resolve(ctx, false);
        let original_args: Vec<String> = obj
            .remove("arguments")
            .map(serde_json::from_value)
            .transpose()
            .map_err(|_| invalid())?
            .unwrap_or_default();
        let mut base_args = original_args.clone();
        base.configure(&mut base_args);
        for (mode, key, table) in modes {
            if obj.contains_key(key) && obj.contains_key(table) {
                return Err(invalid());
            }
            let Some(value) = obj.remove(key).or_else(|| obj.remove(table)) else {
                continue;
            };
            let p: VariantProfile = serde_json::from_value(value).map_err(|_| invalid())?;
            p.validate(false, max_output).map_err(|_| invalid())?;
            if mode == "fast" {
                remove_flags(&mut base_args, &["--fast-alias", "--no-fast-alias"]);
            } else {
                remove_flags(&mut base_args, &["--turbo-alias"]);
            }
            let alias_key = format!("{mode}_alias");
            let enabled_key = format!("{mode}_mode");
            let alias = p.alias.clone().or_else(|| {
                obj.get(&alias_key)
                    .and_then(Value::as_str)
                    .map(str::to_owned)
            });
            let enabled = p.enabled.unwrap_or(
                alias.is_some()
                    || obj
                        .get(&enabled_key)
                        .and_then(Value::as_bool)
                        .unwrap_or(true),
            );
            let launch = p.resolve(ctx, false);
            let separate = enabled && launch != base;
            obj.insert(enabled_key, Value::Bool(enabled && !separate));
            obj.remove(&alias_key);
            if !enabled {
                continue;
            }
            let alias = alias.unwrap_or_else(|| format!("{id}:{mode}"));
            if !separate {
                obj.insert(alias_key, Value::String(alias));
                continue;
            }
            if local["models"].get(&alias).is_some() {
                return Err(invalid());
            }
            // Admission scales KV only. Scratch and MTP bounds are qualified
            // for one launch, so a separate child needs its own limits.
            // The factory validates the full budget for every expanded entry.
            if local["limits"][&alias]["context_window"].as_u64()
                != Some(u64::from(launch.context_window))
            {
                return Err(OxaError::new(
                    codes::INVALID,
                    "A separate local profile requires oxa.local.limits.<alias> with a matching context_window and an allocation_budget qualified for its launch arguments.",
                ));
            }
            let mut sister = original.clone();
            let fields = sister.as_object_mut().ok_or_else(invalid)?;
            for key in [
                "fast_profile",
                "turbo_profile",
                "fast",
                "turbo",
                "fast_alias",
                "turbo_alias",
            ] {
                fields.remove(key);
            }
            let mut args = original_args.clone();
            remove_flags(
                &mut args,
                &[
                    "--ctx-size",
                    "-c",
                    "--fast-alias",
                    "--turbo-alias",
                    "--no-fast-alias",
                ],
            );
            launch.configure(&mut args);
            if mode == "turbo" {
                args.push("--no-fast-alias".into());
            }
            if launch.kv_mode == KvMode::NvmePaged {
                if sister.get("environment").is_some_and(|v| !v.is_object()) {
                    return Err(invalid());
                }
                sister["environment"]["OXE_QWEN4_NVME_KV"] = Value::from("on");
            }
            sister["arguments"] = serde_json::json!(args);
            sister["fast_mode"] = Value::Bool(false);
            sister["turbo_mode"] = Value::Bool(false);
            local["models"][&alias] = sister;
            sisters.insert(alias, (id.clone(), mode));
        }
        entry["arguments"] = serde_json::json!(base_args);
        local["models"][&id] = entry;
    }
    Ok(sisters)
}

fn append_mode_aliases(
    arguments: &mut Vec<std::ffi::OsString>,
    fast_alias: Option<&str>,
    turbo_alias: Option<&str>,
) {
    if let Some(fa) = fast_alias {
        if !arguments.iter().any(|word| {
            word == "--fast-alias" || word.to_string_lossy().starts_with("--fast-alias=")
        }) {
            arguments.extend(["--fast-alias".into(), fa.into()]);
        }
    }
    if fast_alias.is_none()
        && !arguments
            .iter()
            .any(|a| a == "--fast-alias" || a == "--no-fast-alias")
    {
        arguments.push("--no-fast-alias".into());
    }
    if let Some(ta) = turbo_alias {
        if !arguments.iter().any(|word| {
            word == "--turbo-alias" || word.to_string_lossy().starts_with("--turbo-alias=")
        }) {
            arguments.extend(["--turbo-alias".into(), ta.into()]);
        }
    }
}

fn required_for_weights(
    model: &std::path::Path,
    budget: &Value,
    context: u32,
) -> Result<u64, OxaError> {
    let weights = std::fs::metadata(model).ok().filter(|m| m.is_file()).ok_or_else(||
        OxaError::new(codes::NOT_FOUND, "Local weights are missing; set oxa.local.models.<alias>.model to an existing GGUF path. No download is attempted."))?;
    crate::admission::required(budget, context, weights.len())
}
fn sibling_binary(executable: &std::path::Path) -> Result<PathBuf, OxaError> {
    executable
        .parent()
        .filter(|p| p.is_absolute())
        .map(|p| p.join("oxe-server"))
        .ok_or_else(invalid)
}
fn invalid() -> OxaError {
    OxaError::new(
        codes::INVALID,
        "Invalid user local configuration in oxa.local.",
    )
}
fn limit(value: &Value, key: &str) -> Result<u32, OxaError> {
    value[key]
        .as_u64()
        .and_then(|v| u32::try_from(v).ok())
        .filter(|v| *v > 0)
        .ok_or_else(invalid)
}
fn optional_bool(value: &Value, key: &str) -> Result<Option<bool>, OxaError> {
    value
        .get(key)
        .map(|v| v.as_bool().ok_or_else(invalid))
        .transpose()
}
fn duration(value: Option<&Value>, default: Duration) -> Result<Duration, OxaError> {
    match value {
        None => Ok(default),
        Some(value) => {
            let v = value.as_f64().filter(|v| *v > 0.0).ok_or_else(invalid)?;
            Duration::try_from_secs_f64(v).map_err(|_| invalid())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fake::TestEnv;
    fn settings() -> Value {
        serde_json::json!({"binary":"/synthetic/oxe-server", "models":{"synthetic":{"model":"/synthetic/model.gguf","arguments":["--engine","stub"]}},"limits":{"synthetic":{"context_window":4096,"max_output":64,"allocation_budget":{"kv_bytes_per_position":1,"scratch_bytes":0,"mtp_state_bytes":0,"margin_bytes":1044480}}}})
    }
    #[test]
    fn typed_profiles_are_separate_only_for_launch_changes() {
        let env = TestEnv::new();
        let mut local = settings();
        local["models"]["synthetic"]["arguments"] = serde_json::json!([
            "--engine",
            "stub",
            "--oxe-npu-prefill",
            "auto",
            "--oxe-w4a8-moe",
            "on",
            "--fast-alias",
            "legacy"
        ]);
        local["models"]["synthetic"]["fast_profile"] =
            serde_json::json!({"context_window":8192,"prefill":"w4a8_hmx"});
        local["models"]["synthetic"]["turbo_profile"] =
            serde_json::json!({"enabled":true,"alias":"quick"});
        local["limits"]["synthetic:fast"] = serde_json::json!({
            "context_window":8192, "max_output":64,
            "allocation_budget":{"kv_bytes_per_position":1, "scratch_bytes":16777216,
                                 "mtp_state_bytes":0, "margin_bytes":1044480}
        });
        let engine = configured_local_engine(
            Some(&local),
            env.work().join("private"),
            StreamOpts::default(),
        )
        .unwrap();
        assert_eq!(engine.info(Some("synthetic:fast")).unwrap().n_ctx, 8192);
        assert_eq!(engine.info(Some("quick")).unwrap().n_ctx, 4096);
        let expanded = expand_profiles(&mut local).unwrap();
        assert_eq!(expanded.len(), 1);
        assert_eq!(
            local["limits"]["synthetic:fast"]["allocation_budget"]["scratch_bytes"],
            16777216
        );
        let base = local["models"]["synthetic"]["arguments"]
            .as_array()
            .unwrap();
        assert!(!base.iter().any(|a| a == "--fast-alias"));
        for flag in ["--oxe-w4a8-moe", "--oxe-w8a8"] {
            assert!(base.windows(2).any(|p| p[0] == flag && p[1] == "off"));
        }
        assert_eq!(expanded["synthetic:fast"].1, "fast");
        assert!(local["models"]["synthetic"].get("fast_profile").is_none());
        assert!(local["models"]["synthetic:fast"]["arguments"]
            .as_array()
            .unwrap()
            .windows(2)
            .any(|p| p[0] == "--oxe-w4a8-moe" && p[1] == "auto"));
    }

    #[test]
    fn changed_launch_requires_qualified_limits_for_its_alias_and_context() {
        use serde_json::json;
        let env = TestEnv::new();
        let private = env.work().join("private");
        let rejects = |local: &Value| {
            let error =
                configured_local_engine(Some(local), private.clone(), StreamOpts::default())
                    .err()
                    .expect("unqualified profile accepted");
            assert_eq!(error.code, codes::INVALID);
            assert!(error.message.contains("allocation_budget"));
            assert!(!private.exists());
        };
        for profile in [
            json!({"context_window":8192}),
            json!({"kv_mode":"q4"}),
            json!({"prefill":"w4a8_hmx"}),
        ] {
            let mut local = settings();
            local["models"]["synthetic"]["fast"] = profile;
            rejects(&local);
        }
        let mut local = settings();
        local["models"]["synthetic"]["turbo"] = json!({"alias":"quick","context_window":8192});
        local["limits"]["quick"] = local["limits"]["synthetic"].clone();
        rejects(&local);
        local["limits"]["quick"]["context_window"] = json!(8192);
        local["limits"]["quick"]["allocation_budget"]["scratch_bytes"] = Value::Null;
        rejects(&local);
    }

    #[test]
    fn opaque_total_without_allocation_components_refuses_clearly() {
        let env = TestEnv::new();
        let mut old = settings();
        old["limits"]["synthetic"]
            .as_object_mut()
            .unwrap()
            .remove("allocation_budget");
        old["limits"]["synthetic"]["required_available_bytes"] = serde_json::json!(1048576);
        let error = match configured_engine(
            Some(&old),
            env.work().join("private"),
            StreamOpts::default(),
        ) {
            Ok(_) => panic!("opaque total accepted without allocation components"),
            Err(error) => error,
        };
        assert!(error.message.contains("allocation_budget"));
    }
    #[test]
    fn cold_weights_requirement_uses_current_full_file_length_without_reading_contents() {
        let env = TestEnv::new();
        let path = env.work().join("synthetic-sparse.gguf");
        let file = std::fs::File::create(&path).unwrap();
        file.set_len(22_700_000_000).unwrap();
        let budget = serde_json::json!({"kv_bytes_per_position":22528,"scratch_bytes":1048576,"mtp_state_bytes":1048576,"margin_bytes":1048576});
        let first = required_for_weights(&path, &budget, 16384).unwrap();
        assert_eq!(first, 22_700_000_000 + 369_098_752 + 3 * 1048576);
        file.set_len(22_800_000_000).unwrap();
        assert_eq!(
            required_for_weights(&path, &budget, 16384).unwrap(),
            first + 100_000_000
        );
        assert!(required_for_weights(&env.work(), &budget, 16384).is_err());
    }
    #[test]
    fn metadata_factory_never_opens_launch_paths_or_private_storage() {
        let env = TestEnv::new();
        let private = env.work().join("not-created");
        let engine =
            configured_engine(Some(&settings()), private.clone(), StreamOpts::default()).unwrap();
        let info = engine.info(Some("synthetic")).unwrap();
        assert_eq!(info.n_ctx, 4096);
        assert_eq!(info.max_output, 64);
        assert!(!info.caps.remote);
        assert!(!private.exists());
    }
    #[test]
    fn absent_binary_uses_installed_sibling_without_launching() {
        let env = TestEnv::new();
        let mut local = settings();
        local.as_object_mut().unwrap().remove("binary");
        let private = env.work().join("private");
        let engine =
            configured_engine(Some(&local), private.clone(), StreamOpts::default()).unwrap();
        assert_eq!(engine.info(None).unwrap().model, "synthetic");
        assert!(!private.exists());
    }
    #[test]
    fn missing_weights_are_reported_before_child_authentication_or_launch() {
        use crate::proto::{CancelToken, ChatRequest, FrozenPrefix};
        let env = TestEnv::new();
        let private = env.work().join("private");
        let engine =
            configured_engine(Some(&settings()), private.clone(), StreamOpts::default()).unwrap();
        let prefix = FrozenPrefix {
            sections: vec![],
            tools_json: "[]".into(),
            sha256: [0; 32],
        };
        let error = engine
            .chat(
                &ChatRequest::new(&prefix, &[], "synthetic"),
                &CancelToken::new(),
                &mut |_| panic!("missing weights produced output"),
            )
            .unwrap_err();
        assert_eq!(error.code, codes::NOT_FOUND);
        assert!(error.message.contains("weights"));
        assert!(!private.exists());
    }
    #[test]
    fn configured_context_forms_refuse_before_launch_or_private_storage() {
        let env = TestEnv::new();
        let private = env.work().join("private");
        for arguments in [
            serde_json::json!(["-c16384"]),
            serde_json::json!(["-c4096"]),
            serde_json::json!(["-c=4096"]),
            serde_json::json!(["--ctx-size=4096"]),
            serde_json::json!(["-c", "16384"]),
            serde_json::json!(["--ctx-size", "16384"]),
            serde_json::json!(["-c", "4096", "--ctx-size", "4096"]),
            serde_json::json!(["--ctx-size", "4096", "-c", "16384"]),
            serde_json::json!(["--ctx-size", "4096", "-c4096"]),
        ] {
            let mut local = settings();
            local["models"]["synthetic"]["arguments"] = arguments.clone();
            let error =
                match configured_engine(Some(&local), private.clone(), StreamOpts::default()) {
                    Ok(_) => panic!("unsupported context accepted: {arguments}"),
                    Err(error) => error,
                };
            assert_eq!(error.code, codes::INVALID);
            assert!(error.message.contains("context must match one"));
            assert!(!private.exists());
        }
        for arguments in [
            serde_json::json!([]),
            serde_json::json!(["-c", "4096"]),
            serde_json::json!(["--ctx-size", "4096"]),
        ] {
            let mut local = settings();
            local["models"]["synthetic"]["arguments"] = arguments;
            let engine =
                configured_engine(Some(&local), private.clone(), StreamOpts::default()).unwrap();
            assert_eq!(engine.info(Some("synthetic")).unwrap().n_ctx, 4096);
            assert!(!private.exists());
        }
    }
    #[test]
    fn flash_spellings_refuse_before_child_authentication_or_spawn() {
        use std::os::unix::fs::PermissionsExt;
        let env = TestEnv::new();
        env.write("work/synthetic.gguf", "Synthetic placeholder; never loaded");
        env.write(
            "work/oxe-server",
            "Synthetic placeholder; must never execute",
        );
        let binary = env.work().join("oxe-server");
        std::fs::set_permissions(&binary, std::fs::Permissions::from_mode(0o700)).unwrap();
        let prefix = crate::proto::FrozenPrefix {
            sections: vec![],
            tools_json: "[]".into(),
            sha256: [0; 32],
        };
        for arguments in [
            serde_json::json!(["--engine", "flash"]),
            serde_json::json!(["--engine=flash"]),
        ] {
            let mut local = settings();
            local["binary"] = serde_json::json!(binary);
            local["models"]["synthetic"]["model"] =
                serde_json::json!(env.work().join("synthetic.gguf"));
            local["models"]["synthetic"]["arguments"] = arguments.clone();
            let private = env.work().join("private");
            let engine =
                configured_engine(Some(&local), private.clone(), StreamOpts::default()).unwrap();
            assert!(!private.exists());
            let error = engine
                .chat(
                    &crate::proto::ChatRequest::new(&prefix, &[], "synthetic"),
                    &crate::proto::CancelToken::new(),
                    &mut |_| panic!("Flash refusal generated output"),
                )
                .unwrap_err();
            assert_eq!(error.code, codes::UNSUPPORTED, "{arguments}");
            assert_eq!(
                error.message,
                "Flash streaming-budget admission in the resident local factory is not supported"
            );
            assert!(
                !private.exists(),
                "{arguments} reached child authentication"
            );
        }
    }
    #[test]
    fn binary_location_is_a_pure_sibling_not_a_path_or_cwd_search() {
        assert_eq!(
            sibling_binary(std::path::Path::new("/opt/example/bin/oxa")).unwrap(),
            PathBuf::from("/opt/example/bin/oxe-server")
        );
        assert!(sibling_binary(std::path::Path::new("relative/oxa")).is_err());
    }
    #[test]
    fn missing_or_nonexecutable_binary_has_install_guidance_before_launch() {
        let env = TestEnv::new();
        env.write(
            "work/synthetic.gguf",
            "Synthetic metadata placeholder; never loaded",
        );
        env.write(
            "work/not-executable",
            "Synthetic placeholder; never executed",
        );
        for binary in [
            env.work().join("missing-oxe"),
            env.work().join("not-executable"),
        ] {
            let mut local = settings();
            local["binary"] = serde_json::json!(binary);
            local["models"]["synthetic"]["model"] =
                serde_json::json!(env.work().join("synthetic.gguf"));
            let private = env.work().join("private");
            let engine =
                configured_engine(Some(&local), private.clone(), StreamOpts::default()).unwrap();
            let prefix = crate::proto::FrozenPrefix {
                sections: vec![],
                tools_json: "[]".into(),
                sha256: [0; 32],
            };
            let error = engine
                .chat(
                    &crate::proto::ChatRequest::new(&prefix, &[], "synthetic"),
                    &crate::proto::CancelToken::new(),
                    &mut |_| panic!("missing engine generated output"),
                )
                .unwrap_err();
            assert_eq!(error.code, codes::NOT_FOUND);
            assert!(error.message.contains("install oxe-server beside oxa"));
            assert!(!private.exists());
        }
    }
    #[test]
    fn malformed_limits_owned_auth_and_interpreter_launches_refuse() {
        let env = TestEnv::new();
        for kind in 0..5 {
            let mut settings = settings();
            match kind {
                0 => settings["limits"]["synthetic"]["context_window"] = serde_json::json!(0),
                1 => settings["limits"]["synthetic"]["max_output"] = serde_json::json!(8192),
                2 => {
                    settings["models"]["synthetic"]["arguments"] =
                        serde_json::json!(["--api-key-file", "/synthetic/forbidden"])
                }
                3 => settings["binary"] = serde_json::json!("/usr/bin/python3"),
                _ => {
                    settings["environment"] =
                        serde_json::json!({"OXE_API_KEY_FILE":"/synthetic/forbidden"})
                }
            }
            assert!(configured_engine(
                Some(&settings),
                env.work().join("private"),
                StreamOpts::default()
            )
            .is_err());
        }
        assert!(!env.work().join("private").exists());
    }

    #[test]
    fn fast_mode_and_fast_alias_advertise_side_by_side_without_launching() {
        let env = TestEnv::new();
        let mut local = settings();
        local["models"]["synthetic"]["turbo_mode"] = serde_json::json!(false);
        let private = env.work().join("private");
        let engine =
            configured_engine(Some(&local), private.clone(), StreamOpts::default()).unwrap();
        let info = engine.info(Some("synthetic:fast")).unwrap();
        assert_eq!(info.models, vec!["synthetic", "synthetic:fast"]);
        assert_eq!(info.limits_for, "synthetic:fast");
        assert_eq!(info.n_ctx, 4096);
        assert_eq!(info.max_output, 64);
        assert!(!private.exists());
    }

    #[test]
    fn turbo_mode_and_turbo_alias_advertise_side_by_side_and_forward_launch_arg() {
        let env = TestEnv::new();
        let local = settings();
        let private = env.work().join("private");
        let engine =
            configured_engine(Some(&local), private.clone(), StreamOpts::default()).unwrap();
        let info = engine.info(Some("synthetic:turbo")).unwrap();
        assert_eq!(
            info.models,
            vec!["synthetic", "synthetic:fast", "synthetic:turbo"]
        );
        assert_eq!(info.limits_for, "synthetic:turbo");
        assert_eq!(info.n_ctx, 4096);
        assert_eq!(info.max_output, 64);
        assert!(!private.exists());

        // Verify both --fast-alias and --turbo-alias are appended (and deduplicated if present).
        let mut args = vec![std::ffi::OsString::from("--ctx-size"), "4096".into()];
        append_mode_aliases(&mut args, Some("synthetic:fast"), Some("synthetic:turbo"));
        let strs: Vec<String> = args
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(
            strs.windows(2)
                .any(|w| w[0] == "--fast-alias" && w[1] == "synthetic:fast"),
            "expected --fast-alias synthetic:fast in {strs:?}"
        );
        assert!(
            strs.windows(2)
                .any(|w| w[0] == "--turbo-alias" && w[1] == "synthetic:turbo"),
            "expected --turbo-alias synthetic:turbo in {strs:?}"
        );
        // Calling again must not duplicate either flag.
        let before = args.len();
        append_mode_aliases(&mut args, Some("synthetic:fast"), Some("synthetic:turbo"));
        assert_eq!(args.len(), before);
    }
}
