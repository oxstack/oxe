//! Local agent configuration. Preview data only ever comes from our additions.
//! Snapshots are private and never included in reports or parser diagnostics.
use crate::launch::{endpoint, resolve, select};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    time::Duration,
};

type Result<T> = std::result::Result<T, String>;
const CONFLICT: &str = "conflict: reserved settings already exist or were edited";
const INVALID: &str = "invalid or unsupported config syntax";
const LIMIT: u64 = 4 << 20;

#[derive(Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Debug)]
#[serde(rename_all = "kebab-case")]
pub enum Agent {
    ClaudeCode,
    Codex,
    Cursor,
    Opencode,
    Continue,
}
pub const AGENTS: [Agent; 5] = [
    Agent::ClaudeCode,
    Agent::Codex,
    Agent::Cursor,
    Agent::Opencode,
    Agent::Continue,
];
impl Agent {
    pub fn id(self) -> &'static str {
        match self {
            Self::ClaudeCode => "claude-code",
            Self::Codex => "codex",
            Self::Cursor => "cursor",
            Self::Opencode => "opencode",
            Self::Continue => "continue",
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::ClaudeCode => "Claude Code",
            Self::Codex => "Codex",
            Self::Cursor => "Cursor",
            Self::Opencode => "OpenCode",
            Self::Continue => "Continue",
        }
    }
    fn path(self) -> &'static str {
        match self {
            Self::ClaudeCode => ".claude/settings.json",
            Self::Codex => ".codex/config.toml",
            Self::Cursor => ".cursor/mcp.json",
            Self::Opencode => ".config/opencode/opencode.json",
            Self::Continue => ".continue/config.yaml",
        }
    }
}

#[derive(Clone, Serialize, Deserialize, PartialEq, Debug)]
pub struct Options {
    pub url: String,
    pub model: String,
    pub mcp: bool,
    #[serde(default)]
    pub mcp_only: bool,
    #[serde(default)]
    pub mcp_command: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fast_model: Option<String>,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            url: "http://127.0.0.1:8090".into(),
            model: "qwen4".into(),
            mcp: true,
            mcp_only: false,
            mcp_command: None,
            fast_model: None,
        }
    }
}

impl Options {
    pub fn local() -> Self {
        Self {
            url: crate::settings::load().unwrap_or_default().local_endpoint(),
            ..Self::default()
        }
    }
}

#[derive(Serialize, PartialEq, Debug, Clone, Copy)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    NotConfigured,
    ConfiguredByOxe,
    Conflict,
}
#[derive(Serialize, Debug)]
pub struct Entry {
    pub agent: Agent,
    pub path: PathBuf,
    pub status: Status,
}

#[derive(Serialize, Debug)]
pub struct Report {
    pub agent: Agent,
    pub action: &'static str,
    pub changes: Vec<Change>,
    pub note: String,
}
#[derive(Serialize, Debug)]
pub struct Change {
    pub path: PathBuf,
    pub additions: Value,
}

struct Spec {
    file: &'static str,
    add: Value,
}
fn specs(agent: Agent, o: &Options, plain_fast_label: bool) -> Result<Vec<Spec>> {
    let base = format!("http://{}", endpoint(&o.url)?);
    let api = format!("{base}/v1");
    let model = select(&[&o.model], Some(&o.model), None)?;
    let command = o.mcp_command.as_deref().unwrap_or("oxe");
    let mut server = json!({"command":command,"args":["mcp","--endpoint",base]});
    let fast_model = match o.fast_model.as_deref() {
        Some(fast) => {
            let valid = select(&[fast], Some(fast), None)?;
            (valid != model).then(|| valid.to_string())
        }
        None => None,
    };
    let fast_label = if plain_fast_label {
        "Fast · shorter waits on long prompts"
    } else {
        "Fast"
    };
    let mut add = match agent {
        Agent::ClaudeCode => {
            json!({"env":{"ANTHROPIC_BASE_URL":base,"ANTHROPIC_API_KEY":"oxe-local","ANTHROPIC_MODEL":model}})
        }
        Agent::Codex => {
            json!({"model_provider":"oxe","model":model,"model_providers":{"oxe":{"name":"OXE","base_url":api,"wire_api":"responses","supports_websockets":false}}})
        }
        Agent::Cursor => json!({}),
        Agent::Opencode => {
            let mut models = serde_json::Map::new();
            models.insert(model.to_string(), json!({"name": model}));
            if let Some(fast) = &fast_model {
                models.insert(
                    fast.clone(),
                    json!({"name": format!("{fast} ({fast_label})")}),
                );
            }
            json!({"provider":{"oxe":{"npm":"@ai-sdk/openai-compatible","name":"OXE","options":{"baseURL":api,"apiKey":"oxe-local"},"models":models}}})
        }
        Agent::Continue => {
            let mut entries = vec![
                json!({"name":"OXE","provider":"openai","model":model,"apiBase":api,"apiKey":"oxe-local"}),
            ];
            if let Some(fast) = &fast_model {
                entries.push(
                    json!({"name":format!("OXE ({fast_label})"),"provider":"openai","model":fast,"apiBase":api,"apiKey":"oxe-local"}),
                );
            }
            json!({"models": entries})
        }
    };
    if o.mcp_only {
        if !o.mcp {
            return Err("--mcp-only conflicts with --no-mcp".into());
        }
        add = json!({});
    }
    let mut files = vec![];
    if o.mcp {
        match agent {
            Agent::ClaudeCode => files.push(Spec {
                file: ".claude.json",
                add: json!({"mcpServers":{"oxe":server}}),
            }),
            Agent::Cursor => add["mcpServers"] = json!({"oxe":server}),
            Agent::Codex => {
                server["tool_timeout_sec"] = json!(1800);
                add["mcp_servers"] = json!({"oxe":server});
            }
            Agent::Opencode => {
                add["mcp"] =
                    json!({"oxe":{"type":"local","command":[command,"mcp","--endpoint",base]}})
            }
            Agent::Continue => {
                add["mcpServers"] = json!([{"name":"OXE","command":command,"args":server["args"]}])
            }
        }
    }
    if !add.as_object().unwrap().is_empty() {
        files.insert(
            0,
            Spec {
                file: agent.path(),
                add,
            },
        );
    }
    Ok(files)
}

fn redact(v: &mut Value) {
    match v {
        Value::Object(map) => {
            for (k, v) in map {
                if matches!(k.as_str(), "apiKey" | "ANTHROPIC_API_KEY") {
                    *v = json!("[redacted]")
                } else {
                    redact(v)
                }
            }
        }
        Value::Array(a) => a.iter_mut().for_each(redact),
        _ => {}
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Action {
    Install,
    Check,
    Remove,
}

// Only touch named children and named array members. A pre-existing identical
// entry is still unowned. Never adopt it on install or delete it on removal.
fn edit(root: &mut Value, add: &Value, original: &Value, action: Action) -> Result<()> {
    let remove = action != Action::Install;
    let obj = root.as_object_mut().ok_or(INVALID)?;
    for (key, entries) in add.as_object().ok_or(INVALID)? {
        if action == Action::Remove && !obj.contains_key(key) {
            continue;
        }
        if key == "mcp" && entries.get("servers").is_some() {
            let group = obj.entry(key).or_insert(json!({}));
            edit(group, entries, &original[key], action)?;
            if remove
                && group.as_object().is_some_and(|m| m.is_empty())
                && original.get(key).is_none()
            {
                obj.remove(key);
            }
            continue;
        }
        if entries.is_string() {
            if remove {
                if obj.remove(key).as_ref() != Some(entries) {
                    return Err(CONFLICT.into());
                }
            } else if obj.insert(key.clone(), entries.clone()).is_some() {
                return Err(CONFLICT.into());
            }
            continue;
        }
        let empty = if entries.is_array() {
            let list = obj
                .entry(key)
                .or_insert(json!([]))
                .as_array_mut()
                .ok_or(CONFLICT)?;
            for item in entries.as_array().unwrap() {
                let mut matches = list
                    .iter()
                    .enumerate()
                    .filter(|(_, v)| v["name"] == item["name"]);
                if remove {
                    let Some((i, v)) = matches.next() else {
                        if action == Action::Remove {
                            continue;
                        }
                        return Err(CONFLICT.into());
                    };
                    if v != item || matches.next().is_some() {
                        return Err(CONFLICT.into());
                    }
                    list.remove(i);
                } else if matches.next().is_some() {
                    return Err(CONFLICT.into());
                } else {
                    list.push(item.clone())
                }
            }
            list.is_empty()
        } else {
            let map = obj
                .entry(key)
                .or_insert(json!({}))
                .as_object_mut()
                .ok_or(CONFLICT)?;
            for (name, item) in entries.as_object().ok_or(INVALID)? {
                if remove {
                    if action == Action::Remove && !map.contains_key(name) {
                        continue;
                    }
                    if map.remove(name).as_ref() != Some(item) {
                        return Err(CONFLICT.into());
                    }
                } else if map.insert(name.clone(), item.clone()).is_some() {
                    return Err(CONFLICT.into());
                }
            }
            map.is_empty()
        };
        if remove && empty && original.get(key).is_none() {
            obj.remove(key);
        }
    }
    Ok(())
}

fn codex(raw: &str, add: &Value, original: &str, action: Action) -> Result<String> {
    let remove = action != Action::Install;
    use toml_edit::{DocumentMut, Item, Table};
    let mut doc = raw.parse::<DocumentMut>().map_err(|_| INVALID)?;
    let before = original.parse::<DocumentMut>().map_err(|_| INVALID)?;
    let expected = toml_edit::ser::to_document(add).map_err(|_| INVALID)?;
    for (key, value) in expected.iter() {
        if action == Action::Remove && !doc.contains_key(key) {
            continue;
        }
        if value.is_str() {
            let conflict = || {
                let advice = match action {
                    Action::Install => "Back up the file, remove the existing top-level setting and retry setup.",
                    Action::Check | Action::Remove => "Restore the installed setting or remove the key and run `oxe setup codex --uninstall`.",
                };
                format!("conflict: `{key}` in ~/.codex/config.toml. {advice}")
            };
            if remove {
                if doc.get(key).and_then(Item::as_str) != value.as_str() {
                    return Err(conflict());
                }
                doc.remove(key);
            } else if doc.insert(key, value.clone()).is_some() {
                return Err(conflict());
            }
        } else {
            let group = doc
                .entry(key)
                .or_insert(Item::Table(Table::new()))
                .as_table_like_mut()
                .ok_or(CONFLICT)?;
            if remove {
                if action == Action::Remove && !group.contains_key("oxe") {
                    continue;
                }
                let actual = group.remove("oxe").ok_or(CONFLICT)?;
                let mut one = DocumentMut::new();
                one.insert("oxe", actual);
                let parsed: Value = toml_edit::de::from_document(one).map_err(|_| INVALID)?;
                if parsed != add[key] {
                    return Err(CONFLICT.into());
                }
                if group.is_empty() && !before.contains_key(key) {
                    doc.remove(key);
                }
            } else if group.insert("oxe", value["oxe"].clone()).is_some() {
                return Err(CONFLICT.into());
            }
        }
    }
    Ok(doc.to_string())
}

fn empty_yaml(raw: &str) -> bool {
    raw.lines()
        .all(|line| line.trim().is_empty() || line.trim_start().starts_with('#'))
}

fn parse(raw: &str, yaml: bool) -> Result<Value> {
    if raw.trim().is_empty() || (yaml && empty_yaml(raw)) {
        Ok(json!({}))
    } else if yaml {
        serde_yaml_ng::from_str(raw).map_err(|_| INVALID.into())
    } else {
        serde_json::from_str(raw).map_err(|_| INVALID.into())
    }
}

// Keep existing block sequences in place. A JSON object is a YAML flow mapping,
// so each owned item can be inserted and removed as one complete line. Always
// verify the result against the structural edit before writing it.
fn continue_yaml(raw: &str, add: &Value, expected: &Value, action: Action) -> Result<String> {
    let newline = if raw.contains("\r\n") { "\r\n" } else { "\n" };
    let mut candidate = raw.to_owned();
    if !candidate.is_empty() && !candidate.ends_with('\n') {
        candidate.push_str(newline);
    }
    for (key, value) in add.as_object().ok_or(INVALID)? {
        let header = format!("{key}:");
        let mut start = 0;
        let mut lines = candidate.split_inclusive('\n');
        let Some(line) = lines.find(|line| {
            if line.starts_with(&header) {
                return true;
            }
            start += line.len();
            false
        }) else {
            if action == Action::Install {
                candidate.push_str(&header);
                if value.is_string() {
                    candidate.push_str(&format!(" {value}{newline}"));
                } else {
                    for elem in value.as_array().ok_or(INVALID)? {
                        candidate.push_str(&format!("{newline}  - {elem}"));
                    }
                    candidate.push_str(newline);
                }
            }
            continue;
        };
        let header_end = start + line.len();
        let mut end = header_end;
        if value.is_string() {
            if action == Action::Remove && !line.contains('#') {
                candidate.replace_range(start..header_end, "");
            }
            continue;
        }
        let items: Vec<String> = value
            .as_array()
            .ok_or(INVALID)?
            .iter()
            .map(|elem| format!("- {elem}"))
            .collect();
        let mut indent = None;
        let mut owned = Vec::new();
        for row in lines {
            let text = row.trim_start();
            if text.starts_with("- ") {
                indent.get_or_insert(row.len() - text.len());
                if items.iter().any(|item| text.trim_end() == item) {
                    owned.push(end..end + row.len());
                }
            } else if text == row && !text.starts_with('#') {
                break;
            }
            end += row.len();
        }
        if action == Action::Install {
            let rest = line[header.len()..].trim_start();
            let empty = rest.starts_with("[]").then_some(header_end - rest.len());
            let pad = " ".repeat(indent.unwrap_or(2));
            let mut block = String::new();
            for item in &items {
                block.push_str(&format!("{pad}{item}{newline}"));
            }
            candidate.insert_str(end, &block);
            if let Some(pos) = empty {
                candidate.replace_range(pos..pos + 2, "");
            }
        } else if !owned.is_empty() {
            let remove_header = expected.get(key).is_none() && line.trim() == header;
            for range in owned.into_iter().rev() {
                candidate.replace_range(range, "");
            }
            if remove_header {
                candidate.replace_range(start..header_end, "");
            } else if expected[key] == json!([]) {
                candidate.insert_str(start + header.len(), " []");
            }
        }
    }
    if parse(&candidate, true).as_ref() == Ok(expected) {
        return Ok(candidate);
    }
    if raw.contains('#') {
        return Err("cannot preserve comments in ~/.continue/config.yaml. Use block lists for models and mcpServers or move comments aside before retrying.".into());
    }
    serde_yaml_ng::to_string(expected).map_err(|_| INVALID.into())
}

fn render(spec: &Spec, raw: &str, before: &str, action: Action) -> Result<String> {
    if spec.file.ends_with(".toml") {
        return codex(raw, &spec.add, before, action);
    }
    let yaml = spec.file.ends_with(".yaml");
    let mut root = parse(raw, yaml)?;
    let original = parse(before, yaml)?;
    let initial = (action == Action::Remove).then(|| root.clone());
    edit(&mut root, &spec.add, &original, action)?;
    if action == Action::Check || initial.as_ref() == Some(&root) {
        return Ok(raw.to_owned());
    }
    if yaml {
        continue_yaml(raw, &spec.add, &root, action)
    } else {
        Ok(format!(
            "{}\n",
            serde_json::to_string_pretty(&root).map_err(|_| INVALID)?
        ))
    }
}

#[derive(Serialize, Deserialize)]
struct Snapshot {
    options: Options,
    originals: Vec<Option<String>>,
    #[serde(default)]
    plain_fast_label: bool,
    #[serde(default)]
    long_mcp_timeout: bool,
}
fn home() -> Result<PathBuf> {
    std::env::home_dir()
        .filter(|p| p.is_absolute())
        .ok_or_else(|| "missing absolute home directory".into())
}
fn marker(dir: &Path, a: Agent) -> PathBuf {
    dir.join(".local/state/oxe/setup")
        .join(format!("{}.json", a.id()))
}
fn read(path: &Path) -> Result<Option<String>> {
    let meta = match fs::symlink_metadata(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        other => other.map_err(|e| e.to_string())?,
    };
    if !meta.is_file() {
        return Err("expected regular config file".into());
    }
    let mut raw = String::new();
    fs::File::open(path)
        .map_err(|e| e.to_string())?
        .take(LIMIT + 1)
        .read_to_string(&mut raw)
        .map_err(|_| INVALID)?;
    if raw.len() as u64 > LIMIT {
        return Err("config exceeds 4 MiB".into());
    }
    Ok(Some(raw))
}

fn write(path: &Path, content: Option<&str>) -> std::io::Result<()> {
    let Some(data) = content else {
        return fs::remove_file(path);
    };
    let parent = path.parent().unwrap();
    fs::create_dir_all(parent)?;
    let mut temp = tempfile::NamedTempFile::new_in(parent)?;
    temp.write_all(data.as_bytes())?;
    temp.as_file().sync_all()?;
    temp.persist(path)?;
    Ok(())
}

struct Update {
    path: PathBuf,
    old: Option<String>,
    new: Option<String>,
}
struct Transaction {
    report: Report,
    updates: Vec<Update>,
    options: Options,
    installed: bool,
}

impl Transaction {
    fn commit(self) -> Result<Report> {
        for (i, u) in self.updates.iter().enumerate() {
            let result = read(&u.path).and_then(|current| {
                if current != u.old {
                    return Err(format!("{CONFLICT} in {}", u.path.display()));
                }
                write(&u.path, u.new.as_deref()).map_err(|e| e.to_string())
            });
            if let Err(e) = result {
                for prev in self.updates[..i].iter().rev() {
                    if read(&prev.path)? != prev.new
                        || write(&prev.path, prev.old.as_deref()).is_err()
                    {
                        return Err(
                            "rollback incomplete; inspect the private setup snapshot".into()
                        );
                    }
                }
                return Err(e);
            }
        }
        Ok(self.report)
    }
}
fn normalize_spec(a: Agent, options: &Options, before: &str, spec: &mut Spec) -> Result<()> {
    if a == Agent::Continue && empty_yaml(before) {
        spec.add["name"] = json!("Local Config");
        spec.add["version"] = json!("1.0.0");
        spec.add["schema"] = json!("v1");
    }
    // Keep existing V1 providers in their native schema. New files use V2.
    if a == Agent::Opencode {
        let original = parse(before, false)?;
        if original.get("provider").is_none()
            && !original["mcp"]
                .as_object()
                .is_some_and(|m| !m.is_empty() && !m.contains_key("servers"))
        {
            if !options.mcp_only {
                let legacy = spec
                    .add
                    .as_object_mut()
                    .unwrap()
                    .remove("provider")
                    .unwrap();
                let provider = &legacy["oxe"];
                spec.add["providers"] = json!({"oxe":{"package":"aisdk:@ai-sdk/openai-compatible","name":"OXE","settings":provider["options"],"models":provider["models"]}});
            }
            if options.mcp {
                spec.add["mcp"] = json!({"servers":spec.add["mcp"]});
            }
        }
    }
    Ok(())
}

fn restore(
    a: Agent,
    spec: &Spec,
    current: Option<&str>,
    prior: &Option<String>,
) -> Result<Option<String>> {
    let before = prior.as_deref().unwrap_or_default();
    let Some(current) = current else {
        return Ok(None);
    };
    if current == before {
        return Ok(Some(current.into()));
    }
    // Older Continue installs serialized the entire document.
    let legacy_yaml = if a == Agent::Continue && !current.contains('#') {
        let mut root = parse(before, true)?;
        edit(&mut root, &spec.add, &Value::Null, Action::Install)?;
        Some(serde_yaml_ng::to_string(&root).map_err(|_| INVALID)?)
    } else {
        None
    };
    if legacy_yaml.as_deref() == Some(current)
        || render(spec, before, before, Action::Install).is_ok_and(|installed| installed == current)
    {
        return Ok(prior.clone());
    }
    render(spec, current, before, Action::Remove).map(Some)
}

fn prepare(dir: &Path, a: Agent, requested: Option<&Options>, remove: bool) -> Result<Transaction> {
    let path = marker(dir, a);
    let raw = read(&path)?;
    let snapshot = raw
        .as_deref()
        .map(serde_json::from_str::<Snapshot>)
        .transpose()
        .map_err(|_| "invalid setup snapshot")?;
    let installed = snapshot.is_some();
    let options = requested
        .cloned()
        .or_else(|| snapshot.as_ref().map(|s| s.options.clone()))
        .unwrap_or_default();
    let reapply = snapshot.as_ref().is_some_and(|s| s.options != options);
    let mut report = Report {
        agent: a,
        action: "preview",
        changes: vec![],
        note: String::new(),
    };
    if a == Agent::Cursor && !options.mcp_only {
        report.note = format!(
            "Cursor model {} requires manual Override OpenAI Base URL http://{}/v1. Cursor cloud cannot reach loopback. Only local MCP can be automated.",
            options.model, endpoint(&options.url)?
        );
    }

    let mut updates = vec![];
    if let Some(s) = &snapshot {
        let mut files = specs(a, &s.options, s.plain_fast_label)?;
        // Older snapshots own a 900-second timeout. Match it when checking or removing.
        if a == Agent::Codex && s.options.mcp && !s.long_mcp_timeout {
            files[0].add["mcp_servers"]["oxe"]["tool_timeout_sec"] = json!(900);
        }
        if s.originals.len() != files.len() {
            return Err(format!("{CONFLICT} in {}", path.display()));
        }
        for (mut spec, prior) in files.into_iter().zip(&s.originals) {
            let target = dir.join(spec.file);
            let old = read(&target)?;
            let current = old.as_deref().unwrap_or_default();
            let before = prior.as_deref().unwrap_or_default();
            let at_path = |error: String| format!("{}: {error}", target.display());
            normalize_spec(a, &s.options, before, &mut spec).map_err(at_path)?;
            if !remove {
                render(&spec, current, before, Action::Check).map_err(at_path)?;
            }
            if remove || reapply {
                let new = restore(a, &spec, old.as_deref(), prior).map_err(at_path)?;
                if remove && new != old {
                    redact(&mut spec.add);
                    report.changes.push(Change {
                        path: target.clone(),
                        additions: spec.add,
                    });
                }
                updates.push(Update {
                    path: target,
                    old,
                    new,
                });
            }
        }
    }

    if remove && installed {
        updates.retain(|update| update.old != update.new);
        updates.push(Update {
            path,
            old: raw,
            new: None,
        });
    } else if !remove && (!installed || reapply) {
        let files = specs(a, &options, true)?;
        let mut originals = Vec::new();
        for mut spec in files {
            let target = dir.join(spec.file);
            let prior = updates.iter().position(|update| update.path == target);
            let (old, original) = if let Some(i) = prior {
                let update = updates.remove(i);
                (update.old, update.new)
            } else {
                let old = read(&target)?;
                (old.clone(), old)
            };
            let before = original.as_deref().unwrap_or_default();
            let at_path = |error: String| format!("{}: {error}", target.display());
            normalize_spec(a, &options, before, &mut spec).map_err(at_path)?;
            let data = render(&spec, before, before, Action::Install).map_err(at_path)?;
            if data.len() as u64 > LIMIT {
                return Err("result exceeds size limit".into());
            }
            originals.push(original);
            redact(&mut spec.add);
            report.changes.push(Change {
                path: target.clone(),
                additions: spec.add,
            });
            updates.push(Update {
                path: target,
                old,
                new: Some(data),
            });
        }
        if !updates.is_empty() {
            let data = serde_json::to_string(&Snapshot {
                options: options.clone(),
                originals,
                plain_fast_label: true,
                long_mcp_timeout: true,
            })
            .map_err(|_| INVALID)?;
            if data.len() as u64 > LIMIT {
                return Err("backup exceeds size limit".into());
            }
            updates.retain(|update| update.old != update.new);
            updates.insert(
                0,
                Update {
                    path,
                    old: raw,
                    new: Some(data),
                },
            );
        }
    }
    Ok(Transaction {
        report,
        updates,
        options,
        installed,
    })
}

/// Resolve by route metadata so custom aliases work without guessing suffixes.
pub fn resolve_catalog_fast_alias<'a>(
    model: &str,
    routes: impl IntoIterator<Item = (&'a str, String, &'a str)>,
) -> Option<String> {
    let rows: Vec<_> = routes.into_iter().collect();
    let base = rows
        .iter()
        .find(|(_, id, _)| id == model)
        .map_or(model, |r| r.0);
    rows.iter()
        .find(|(b, id, mode)| *b == base && *mode == "fast" && id != model)
        .map(|r| r.1.clone())
}
pub fn list() -> Result<Vec<Entry>> {
    let dir = home()?;
    Ok(AGENTS
        .into_iter()
        .map(|agent| {
            let status = match prepare(&dir, agent, None, false) {
                Ok(t) if t.installed => Status::ConfiguredByOxe,
                Ok(_) => Status::NotConfigured,
                Err(_) => Status::Conflict,
            };
            Entry {
                agent,
                path: dir.join(agent.path()),
                status,
            }
        })
        .collect())
}

pub fn plan(a: Agent, o: &Options) -> Result<Report> {
    Ok(prepare(&home()?, a, Some(o), false)?.report)
}

fn change(a: Agent, o: Option<&Options>) -> Result<Report> {
    let dir = home()?;
    let lock = fs::File::open(&dir).map_err(|e| e.to_string())?;
    lock.try_lock().map_err(|_| "another setup is running")?;
    let mut tx = prepare(&dir, a, o, o.is_none())?;
    if a == Agent::Cursor && o.is_some_and(|o| !o.mcp) {
        tx.report.action = "manual setup";
        return Ok(tx.report);
    }
    tx.report.action = if o.is_none() { "remove" } else { "connect" };
    tx.commit()
}
pub fn apply(a: Agent, o: &Options) -> Result<Report> {
    change(a, Some(o))
}
pub fn uninstall(a: Agent) -> Result<Report> {
    change(a, None)
}

pub fn check(a: Agent, expected: Option<&Options>, live: bool) -> Result<Report> {
    let dir = home()?;
    let mut tx = prepare(&dir, a, None, false)?;
    if !tx.installed {
        return Err(format!(
            "Not connected through OXE yet. Run `oxe setup {} --apply` or click Connect first.",
            a.id()
        ));
    }
    if expected.is_some_and(|o| o != &tx.options) {
        return Err(format!(
            "Setup options differ in {}. Reapply the connection to update them.",
            dir.join(a.path()).display()
        ));
    }
    let command = tx.options.mcp_command.as_deref().unwrap_or("oxe");
    let local_cli = dir.join(".local/bin/oxe");
    if tx.options.mcp
        && resolve(command).is_none()
        && !(command == "oxe" && local_cli.to_str().and_then(resolve).is_some())
    {
        return Err(format!(
            "MCP command {command} is unavailable. Install OXE or set its executable path."
        ));
    }
    if live {
        check_live(&tx.options)?;
    }
    tx.report.action = "check";
    Ok(tx.report)
}

fn check_live(options: &Options) -> Result<()> {
    let addr = endpoint(&options.url)?;
    let client = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .proxy(None)
        .max_redirects(0)
        .timeout_global(Some(Duration::from_secs(3)))
        .build()
        .new_agent();
    if !crate::local_get(&client, &format!("http://{addr}/health"))?
        .call()
        .is_ok_and(|r| r.status().is_success())
    {
        return Err("local /health check failed".into());
    }

    let mut res = crate::local_get(&client, &format!("http://{addr}/v1/models"))?
        .call()
        .ok()
        .filter(|r| r.status().is_success())
        .ok_or("server reachable but /v1/models request failed")?;
    let bytes = res
        .body_mut()
        .with_config()
        .limit(LIMIT)
        .read_to_vec()
        .map_err(|_| "could not read /v1/models response (4 MiB limit)")?;
    if options.mcp_only {
        if !serde_json::from_slice::<Value>(&bytes).is_ok_and(|v| v["data"].is_array()) {
            return Err("invalid /v1/models response".into());
        }
        return Ok(());
    }
    check_model(&bytes, &options.model)
}

fn check_model(bytes: &[u8], model: &str) -> Result<()> {
    #[derive(Deserialize)]
    struct Models {
        data: Vec<Model>,
    }
    #[derive(Deserialize)]
    struct Model {
        id: String,
    }
    let models: Models =
        serde_json::from_slice(bytes).map_err(|_| "invalid /v1/models response")?;
    if !models.data.iter().any(|m| m.id == model) {
        return Err(format!(
            "server is reachable but /v1/models does not advertise configured model `{model}`"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arcade_sibling_command_survives_setup_snapshot() {
        let command = "/Applications/Oxe Arcade.app/Contents/MacOS/oxe";
        let options = Options {
            mcp_command: Some(command.into()),
            ..Default::default()
        };
        let restored = serde_json::from_value(serde_json::to_value(options).unwrap()).unwrap();
        for (agent, pointer) in [
            (Agent::ClaudeCode, "/mcpServers/oxe/command"),
            (Agent::Cursor, "/mcpServers/oxe/command"),
            (Agent::Codex, "/mcp_servers/oxe/command"),
            (Agent::Opencode, "/mcp/oxe/command/0"),
            (Agent::Continue, "/mcpServers/0/command"),
        ] {
            assert!(
                specs(agent, &restored, true)
                    .unwrap()
                    .iter()
                    .any(|spec| spec.add.pointer(pointer).and_then(Value::as_str) == Some(command)),
                "{agent:?}"
            );
        }
    }

    #[test]
    fn codex_conflict_names_key_and_resolution_without_disclosing_value() {
        let spec = specs(Agent::Codex, &Options::default(), true)
            .unwrap()
            .remove(0);
        for key in ["model", "model_provider"] {
            let raw = format!("{key} = \"PRIVATE\"\n");
            let error = render(&spec, &raw, &raw, Action::Install).unwrap_err();
            assert!(error.contains(&format!("`{key}`")));
            assert!(error.contains("~/.codex/config.toml") && error.contains("remove"));
            assert!(!error.contains("PRIVATE"));
        }
    }

    #[test]
    fn manually_deleted_file_does_not_prevent_uninstall() {
        for agent in AGENTS {
            let dir = tempfile::tempdir().unwrap();
            let dir = dir.path();
            prepare(dir, agent, Some(&Options::default()), false)
                .unwrap()
                .commit()
                .unwrap();
            let path = dir.join(agent.path());
            fs::remove_file(&path).unwrap();
            assert!(prepare(dir, agent, None, false).is_err());
            for _ in 0..2 {
                prepare(dir, agent, None, true).unwrap().commit().unwrap();
            }
            assert!(!path.exists() && !marker(dir, agent).exists());
            assert!(!dir.join(".claude.json").exists());
        }
    }

    #[test]
    fn partial_cleanup_removes_only_remaining_owned_entries() {
        for (agent, cleaned) in [
            (Agent::Codex, "keep = 42\nmodel_provider = 'oxe'\n"),
            (Agent::Continue, "keep: 42 # local\nschema: v1\n"),
            (
                Agent::ClaudeCode,
                r#"{"keep":42,"env":{"ANTHROPIC_MODEL":"qwen4"}}"#,
            ),
            (Agent::Cursor, r#"{"keep":42,"mcpServers":{"other":{}}}"#),
            (
                Agent::Opencode,
                r#"{"keep":42,"mcp":{"servers":{"other":{}}}}"#,
            ),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let dir = dir.path();
            prepare(dir, agent, Some(&Options::default()), false)
                .unwrap()
                .commit()
                .unwrap();
            let path = dir.join(agent.path());
            fs::write(&path, cleaned).unwrap();
            assert!(prepare(dir, agent, None, false).is_err());
            prepare(dir, agent, None, true).unwrap().commit().unwrap();
            let result = fs::read_to_string(path).unwrap();
            assert!(
                result.contains("42")
                    && !result.contains("oxe")
                    && !result.contains("qwen4")
                    && !result.contains("schema")
            );
            if cleaned.contains("other") {
                assert_eq!(result, cleaned);
            }
            assert!(!marker(dir, agent).exists());
        }
    }

    #[test]
    fn continue_keeps_comments_and_unrelated_edits() {
        let dir = tempfile::tempdir().unwrap();
        let dir = dir.path();
        let agent = Agent::Continue;
        let path = dir.join(agent.path());
        let raw = "# personal\nname: 'Mine' # quoted\nmodels: # existing\n    - name: Local # keep\n      model: other\n";
        write(&path, Some(raw)).unwrap();
        prepare(dir, agent, Some(&Options::default()), false)
            .unwrap()
            .commit()
            .unwrap();
        let installed = fs::read_to_string(&path).unwrap();
        assert!(installed.starts_with(raw));
        assert!(installed.contains("qwen4"));
        fs::write(&path, format!("{installed}extra: true # later\n")).unwrap();
        prepare(dir, agent, None, true).unwrap().commit().unwrap();
        assert_eq!(
            fs::read_to_string(path).unwrap(),
            format!("{raw}extra: true # later\n")
        );
    }

    #[test]
    fn continue_restores_comments_from_previously_serialized_install() {
        let home = tempfile::tempdir().unwrap();
        let dir = home.path();
        let agent = Agent::Continue;
        let path = dir.join(agent.path());
        let raw = "name: Mine # from before setup\nmodels: []\n";
        write(&path, Some(raw)).unwrap();
        prepare(dir, agent, Some(&Options::default()), false)
            .unwrap()
            .commit()
            .unwrap();
        let installed = fs::read_to_string(&path).unwrap();
        assert!(installed.contains("# from before setup"));
        let legacy = serde_yaml_ng::to_string(&parse(&installed, true).unwrap()).unwrap();
        fs::write(&path, legacy).unwrap();
        prepare(dir, agent, None, true).unwrap().commit().unwrap();
        assert_eq!(fs::read_to_string(path).unwrap(), raw);
    }

    #[test]
    fn continue_expands_empty_list_before_unicode_comment() {
        let spec = specs(Agent::Continue, &Options::default(), true)
            .unwrap()
            .remove(0);
        let raw = "models: []\n# existing models 🦀\n\n";
        let installed = render(&spec, raw, raw, Action::Install).unwrap();
        assert!(installed.starts_with("models: \n# existing models 🦀\n\n  - "));
    }

    #[test]
    fn continue_removes_edited_legacy_install_with_commented_flow_snapshot() {
        let home = tempfile::tempdir().unwrap();
        let dir = home.path();
        let agent = Agent::Continue;
        let path = dir.join(agent.path());
        let raw = "models: [{name: Local}] # keep\n";
        let options = Options::default();
        let spec = specs(agent, &options, true).unwrap().remove(0);
        let snapshot = Snapshot {
            options,
            originals: vec![Some(raw.into())],
            plain_fast_label: false,
            long_mcp_timeout: false,
        };
        write(
            &marker(dir, agent),
            Some(&serde_json::to_string(&snapshot).unwrap()),
        )
        .unwrap();

        let mut legacy = parse(raw, true).unwrap();
        edit(&mut legacy, &spec.add, &Value::Null, Action::Install).unwrap();
        legacy["extra"] = json!(true);
        write(&path, Some(&serde_yaml_ng::to_string(&legacy).unwrap())).unwrap();

        prepare(dir, agent, None, true).unwrap().commit().unwrap();
        assert_eq!(
            parse(&fs::read_to_string(path).unwrap(), true).unwrap(),
            json!({"models": [{"name": "Local"}], "extra": true})
        );
        assert!(!marker(dir, agent).exists());
    }

    #[test]
    fn continue_refuses_lossy_comment_rewrite() {
        let spec = specs(Agent::Continue, &Options::default(), true)
            .unwrap()
            .remove(0);
        let raw = "models: [{name: Local}] # keep\n";
        assert!(render(&spec, raw, raw, Action::Install)
            .unwrap_err()
            .contains("preserve comments"));
    }

    #[test]
    fn live_check_requires_exact_advertised_id() {
        let body = br#"{"data":[{"id":"other"},{"id":"qwen4-large"}]}"#;
        check_model(body, "qwen4-large").unwrap();
        let err = check_model(body, "qwen4").unwrap_err();
        assert!(err.contains("reachable") && err.contains("/v1/models") && err.contains("`qwen4`"));
        for invalid in [
            r#"{"data":{}}"#,
            r#"{"data":[{"name":"qwen4"}]}"#,
            "not json",
        ] {
            assert_eq!(
                check_model(invalid.as_bytes(), "qwen4").unwrap_err(),
                "invalid /v1/models response"
            );
        }
    }

    #[test]
    fn reapply_updates_managed_settings_and_preserves_user_edits() {
        for agent in AGENTS {
            let dir = tempfile::tempdir().unwrap();
            let dir = dir.path();
            let old = Options::default();
            prepare(dir, agent, Some(&old), false)
                .unwrap()
                .commit()
                .unwrap();
            let updated = Options {
                url: "http://127.0.0.1:9090".into(),
                model: "new-model".into(),
                ..old
            };
            prepare(dir, agent, Some(&updated), false)
                .unwrap()
                .commit()
                .unwrap();
            let checked = prepare(dir, agent, None, false).unwrap();
            assert_eq!(checked.options, updated);
            let path = dir.join(agent.path());
            let body = fs::read_to_string(&path).unwrap();
            let unrelated = if agent == Agent::Codex {
                format!("unrelated = 'keep'\n{body}")
            } else if agent == Agent::Continue {
                format!("{body}# keep\n")
            } else {
                let mut parsed: Value = serde_json::from_str(&body).unwrap();
                parsed["unrelated"] = json!("keep");
                parsed.to_string()
            };
            write(&path, Some(&unrelated)).unwrap();
            let tools_only = Options {
                mcp_only: true,
                ..updated
            };
            prepare(dir, agent, Some(&tools_only), false)
                .unwrap()
                .commit()
                .unwrap();
            assert_eq!(
                prepare(dir, agent, None, false).unwrap().options,
                tools_only
            );
            prepare(dir, agent, None, true).unwrap().commit().unwrap();
            let remaining = fs::read_to_string(path).unwrap();
            assert!(remaining.contains("keep"));
            assert!(!remaining.contains("new-model") && !remaining.contains("9090"));
            assert!(!marker(dir, agent).exists());
        }
    }

    #[test]
    fn mcp_only_round_trips_without_provider_edits() {
        let opts = Options {
            mcp_only: true,
            ..Default::default()
        };
        for agent in AGENTS {
            let home = tempfile::tempdir().unwrap();
            let dir = home.path();
            let path = dir.join(agent.path());
            let before = if agent == Agent::Codex {
                "model = 'kept'\nmodel_provider = 'other'\n"
            } else if agent == Agent::Continue {
                "models: []\n"
            } else {
                "{}"
            };
            write(&path, Some(before)).unwrap();
            let tx = prepare(dir, agent, Some(&opts), false).unwrap();
            assert_eq!(tx.report.changes.len(), 1);
            let add = &tx.report.changes[0].additions;
            for key in [
                "models",
                "model",
                "model_provider",
                "provider",
                "providers",
                "model_providers",
                "env",
            ] {
                assert!(add.get(key).is_none());
            }
            tx.commit().unwrap();
            prepare(dir, agent, None, false).unwrap();
            prepare(dir, agent, None, true).unwrap().commit().unwrap();
            assert_eq!(fs::read_to_string(path).unwrap(), before);
        }
    }

    #[test]
    fn codex_config_allows_long_local_calls() {
        let spec = specs(Agent::Codex, &Options::default(), true)
            .unwrap()
            .remove(0);
        let raw = codex("", &spec.add, "", Action::Install).unwrap();
        let doc = raw.parse::<toml_edit::DocumentMut>().unwrap();
        assert_eq!(
            doc["mcp_servers"]["oxe"]["tool_timeout_sec"].as_integer(),
            Some(1800)
        );
    }

    #[test]
    fn invalid_endpoint_and_alias_never_reach_output() {
        for url in [
            "https://example.org",
            "http://user:PRIVATE@127.0.0.1:80",
            "http://127.0.0.1:8090/?token=PRIVATE",
        ] {
            let opts = Options {
                url: url.into(),
                ..Default::default()
            };
            assert!(!specs(Agent::Cursor, &opts, true)
                .err()
                .unwrap()
                .contains("PRIVATE"));
        }
        assert!(specs(
            Agent::Opencode,
            &Options {
                model: "bad\nname".into(),
                ..Default::default()
            },
            true,
        )
        .is_err());
    }

    #[test]
    fn edited_owned_value_blocks_removal() {
        let dir = tempfile::tempdir().unwrap();
        for agent in AGENTS {
            let tx = prepare(dir.path(), agent, Some(&Options::default()), false).unwrap();
            tx.commit().unwrap();
            let path = dir.path().join(agent.path());
            let old = read(&path).unwrap().unwrap();
            let edited = old.replace("8090", "8111");
            assert_ne!(edited, old);
            fs::write(&path, &edited).unwrap();
            assert!(prepare(dir.path(), agent, None, true).is_err());
            assert_eq!(fs::read_to_string(path).unwrap(), edited);
        }
    }

    #[test]
    fn stale_second_file_rolls_back_first_and_snapshot() {
        let dir = tempfile::tempdir().unwrap();
        let tx = prepare(
            dir.path(),
            Agent::ClaudeCode,
            Some(&Options::default()),
            false,
        )
        .unwrap();
        fs::write(dir.path().join(".claude.json"), "{}").unwrap();
        assert!(tx.commit().is_err());
        assert!(!dir.path().join(Agent::ClaudeCode.path()).exists());
        assert!(!marker(dir.path(), Agent::ClaudeCode).exists());
    }

    #[test]
    fn custom_names_resolve_within_a_single_model() {
        let routes = || {
            [
                ("a", "quick".into(), "fast"),
                ("b", "main".into(), "strict"),
                ("b", "speed".into(), "fast"),
            ]
        };
        assert_eq!(
            resolve_catalog_fast_alias("main", routes()).as_deref(),
            Some("speed")
        );
        assert_eq!(resolve_catalog_fast_alias("speed", routes()), None);
        assert_eq!(resolve_catalog_fast_alias("unknown", routes()), None);
    }
    #[test]
    fn opencode_and_continue_register_configured_fast_route_only() {
        let dual = Options {
            model: "nemochonk-nano-95b".into(),
            fast_model: Some("nemochonk-nano-95b:fast".into()),
            ..Default::default()
        };
        let oc = specs(Agent::Opencode, &dual, true).unwrap().remove(0);
        let oc_models = oc.add["provider"]["oxe"]["models"].as_object().unwrap();
        assert!(oc_models.contains_key("nemochonk-nano-95b"));
        assert_eq!(
            oc_models["nemochonk-nano-95b:fast"]["name"],
            "nemochonk-nano-95b:fast (Fast · shorter waits on long prompts)"
        );

        let cont = specs(Agent::Continue, &dual, true).unwrap().remove(0);
        let cont_models = cont.add["models"].as_array().unwrap();
        assert_eq!(cont_models.len(), 2);
        assert_eq!(cont_models[0]["model"], "nemochonk-nano-95b");
        assert_eq!(cont_models[1]["model"], "nemochonk-nano-95b:fast");
        assert_eq!(
            cont_models[1]["name"],
            "OXE (Fast · shorter waits on long prompts)"
        );

        // Custom fast_alias is honored verbatim.
        let custom = Options {
            model: "nemochonk-nano-95b".into(),
            fast_model: Some("nano-quick".into()),
            ..Default::default()
        };
        let oc_c = specs(Agent::Opencode, &custom, true).unwrap().remove(0);
        assert!(oc_c.add["provider"]["oxe"]["models"]
            .as_object()
            .unwrap()
            .contains_key("nano-quick"));

        // When fast_model is None (e.g. fast_mode = false), only the base model is registered.
        let strict_only = Options {
            model: "nemochonk-nano-95b".into(),
            fast_model: None,
            ..Default::default()
        };
        let oc_s = specs(Agent::Opencode, &strict_only, true)
            .unwrap()
            .remove(0);
        assert_eq!(
            oc_s.add["provider"]["oxe"]["models"]
                .as_object()
                .unwrap()
                .len(),
            1
        );
        let cont_s = specs(Agent::Continue, &strict_only, true)
            .unwrap()
            .remove(0);
        assert_eq!(cont_s.add["models"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn legacy_fast_labels_still_check_and_uninstall() {
        for agent in [Agent::Opencode, Agent::Continue] {
            let dir = tempfile::tempdir().unwrap();
            let options = Options {
                model: "demo".into(),
                fast_model: Some("demo:fast".into()),
                ..Default::default()
            };
            let mut originals = vec![];
            for mut spec in specs(agent, &options, false).unwrap() {
                normalize_spec(agent, &options, "", &mut spec).unwrap();
                let installed = render(&spec, "", "", Action::Install).unwrap();
                write(&dir.path().join(spec.file), Some(&installed)).unwrap();
                originals.push(None::<String>);
            }
            let snapshot = json!({"options":options,"originals":originals});
            write(&marker(dir.path(), agent), Some(&snapshot.to_string())).unwrap();
            assert!(prepare(dir.path(), agent, None, false)
                .unwrap()
                .updates
                .is_empty());
            prepare(dir.path(), agent, None, true)
                .unwrap()
                .commit()
                .unwrap();
            assert!(!dir.path().join(agent.path()).exists());
        }
    }

    #[test]
    fn legacy_snapshot_uninstalls_and_edited_dual_continue_reports_conflict() {
        // 1) Legacy pre-fast JSON snapshots (no fast_model key) still check & uninstall cleanly.
        for agent in [Agent::Opencode, Agent::Continue] {
            let dir = tempfile::tempdir().unwrap();
            let legacy_opts = Options {
                model: "qwen4".into(),
                fast_model: None,
                ..Default::default()
            };
            let tx = prepare(dir.path(), agent, Some(&legacy_opts), false).unwrap();
            tx.commit().unwrap();
            let snap_path = marker(dir.path(), agent);
            // Strip fast_model if present to simulate an older snapshot schema.
            let raw = fs::read_to_string(&snap_path).unwrap();
            assert!(!raw.contains("fast_model"));

            let check_tx = prepare(dir.path(), agent, None, false).unwrap();
            assert!(check_tx.updates.is_empty());

            let rm_tx = prepare(dir.path(), agent, None, true).unwrap();
            rm_tx.commit().unwrap();
            assert!(!dir.path().join(agent.path()).exists());
            assert!(!snap_path.exists());
        }

        // 2) Editing apiBase on the managed OXE (Fast) entry of a dual-model Continue install
        // must fail both --check and --uninstall rather than downgrading to a single-model check.
        let dir = tempfile::tempdir().unwrap();
        let dual_opts = Options {
            model: "qwen4".into(),
            fast_model: Some("qwen4:fast".into()),
            ..Default::default()
        };
        let tx = prepare(dir.path(), Agent::Continue, Some(&dual_opts), false).unwrap();
        tx.commit().unwrap();
        let target = dir.path().join(Agent::Continue.path());
        let text = fs::read_to_string(&target).unwrap();
        let edited = text.replacen("qwen4:fast", "qwen4:tampered", 1);
        assert_ne!(text, edited);
        fs::write(&target, edited).unwrap();

        assert!(prepare(dir.path(), Agent::Continue, None, false).is_err());
        assert!(prepare(dir.path(), Agent::Continue, None, true).is_err());
    }
}
