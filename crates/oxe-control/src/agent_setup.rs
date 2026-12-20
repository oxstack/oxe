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
    pub mcp_command: Option<String>,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            url: "http://127.0.0.1:8090".into(),
            model: "qwen4".into(),
            mcp: true,
            mcp_command: None,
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
fn specs(agent: Agent, o: &Options) -> Result<Vec<Spec>> {
    specs_with_fast(agent, o, true)
}

fn specs_with_fast(agent: Agent, o: &Options, include_fast: bool) -> Result<Vec<Spec>> {
    let base = format!("http://{}", endpoint(&o.url)?);
    let api = format!("{base}/v1");
    let model = select(&[&o.model], Some(&o.model), None)?;
    let command = o.mcp_command.as_deref().unwrap_or("oxe");
    let mut server = json!({"command":command,"args":["mcp","--endpoint",base]});
    let fast_model = (include_fast
        && !model.ends_with(":fast")
        && !model.ends_with(":turbo")
        && !model.ends_with(":strict"))
    .then(|| format!("{model}:fast"));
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
                models.insert(fast.clone(), json!({"name": format!("{fast} (Fast)")}));
            }
            json!({"provider":{"oxe":{"npm":"@ai-sdk/openai-compatible","name":"OXE","options":{"baseURL":api,"apiKey":"oxe-local"},"models":models}}})
        }
        Agent::Continue => {
            let mut entries = vec![
                json!({"name":"OXE","provider":"openai","model":model,"apiBase":api,"apiKey":"oxe-local"}),
            ];
            if let Some(fast) = &fast_model {
                entries.push(
                    json!({"name":"OXE (Fast)","provider":"openai","model":fast,"apiBase":api,"apiKey":"oxe-local"}),
                );
            }
            json!({"models": entries})
        }
    };
    let mut files = vec![];
    if o.mcp {
        match agent {
            Agent::ClaudeCode => files.push(Spec {
                file: ".claude.json",
                add: json!({"mcpServers":{"oxe":server}}),
            }),
            Agent::Cursor => add["mcpServers"] = json!({"oxe":server}),
            Agent::Codex => {
                server["tool_timeout_sec"] = json!(900);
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
                    return Err(CONFLICT.into());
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
            let legacy = spec
                .add
                .as_object_mut()
                .unwrap()
                .remove("provider")
                .unwrap();
            let provider = &legacy["oxe"];
            spec.add["providers"] = json!({"oxe":{"package":"aisdk:@ai-sdk/openai-compatible","name":"OXE","settings":provider["options"],"models":provider["models"]}});
            if options.mcp {
                spec.add["mcp"] = json!({"servers":spec.add["mcp"]});
            }
        }
    }
    Ok(())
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
    let options = snapshot
        .as_ref()
        .map(|s| s.options.clone())
        .or_else(|| requested.cloned())
        .unwrap_or_default();
    if requested.is_some_and(|r| r != &options) {
        return Err("different setup already installed; remove it before changing options".into());
    }
    let files = specs(a, &options)?;
    if snapshot
        .as_ref()
        .is_some_and(|s| s.originals.len() != files.len())
    {
        return Err(CONFLICT.into());
    }
    let mut report = Report {
        agent: a,
        action: "preview",
        changes: vec![],
        note: String::new(),
    };
    if a == Agent::Cursor {
        report.note=format!("Cursor model {} requires manual Override OpenAI Base URL {}/v1. Cursor cloud cannot reach loopback. Only local MCP can be automated.",options.model,format_args!("http://{}",endpoint(&options.url)?));
    }
    let mut updates = vec![];
    let mut originals = vec![];
    for (i, mut spec) in files.into_iter().enumerate() {
        let target = dir.join(spec.file);
        let old = read(&target)?;
        let current = old.as_deref().unwrap_or_default();
        let before = snapshot
            .as_ref()
            .map_or(current, |s| s.originals[i].as_deref().unwrap_or_default());
        normalize_spec(a, &options, before, &mut spec)?;
        if snapshot.is_some()
            && matches!(a, Agent::Opencode | Agent::Continue)
            && !current.is_empty()
            && current != before
        {
            let matches_current = render(&spec, current, before, Action::Check).is_ok()
                || (a == Agent::Continue
                    && !current.contains('#')
                    && parse(before, true)
                        .ok()
                        .and_then(|mut root| {
                            edit(&mut root, &spec.add, &Value::Null, Action::Install).ok()?;
                            serde_yaml_ng::to_string(&root).ok()
                        })
                        .as_deref()
                        == Some(current));
            if !matches_current {
                if let Ok(mut legacy_files) = specs_with_fast(a, &options, false) {
                    if let Some(mut legacy_spec) = legacy_files.drain(..).nth(i) {
                        if normalize_spec(a, &options, before, &mut legacy_spec).is_ok() {
                            let matches_legacy =
                                render(&legacy_spec, current, before, Action::Check).is_ok()
                                    || (a == Agent::Continue
                                        && !current.contains('#')
                                        && parse(before, true)
                                            .ok()
                                            .and_then(|mut root| {
                                                edit(
                                                    &mut root,
                                                    &legacy_spec.add,
                                                    &Value::Null,
                                                    Action::Install,
                                                )
                                                .ok()?;
                                                serde_yaml_ng::to_string(&root).ok()
                                            })
                                            .as_deref()
                                            == Some(current));
                            if matches_legacy {
                                spec = legacy_spec;
                            }
                        }
                    }
                }
            }
        }
        let new = if let Some(s) = &snapshot {
            let prior = &s.originals[i];
            if !remove {
                render(&spec, current, before, Action::Check)?;
                continue;
            }
            if old.is_none() || current == before {
                continue;
            }
            // Older Continue installs serialized the whole document. Recognize
            // their exact output too, so the snapshot restores original comments.
            let legacy_yaml = if a == Agent::Continue && !current.contains('#') {
                let mut root = parse(before, true)?;
                edit(&mut root, &spec.add, &Value::Null, Action::Install)?;
                Some(serde_yaml_ng::to_string(&root).map_err(|_| INVALID)?)
            } else {
                None
            };
            if legacy_yaml.as_deref() == Some(current)
                || render(&spec, before, before, Action::Install)
                    .is_ok_and(|installed| installed == current)
            {
                prior.clone()
            } else {
                let restored = render(&spec, current, before, Action::Remove)?;
                if restored == current {
                    continue;
                }
                Some(restored)
            }
        } else {
            if remove {
                continue;
            }
            let data = render(&spec, current, current, Action::Install)?;
            if data.len() as u64 > LIMIT {
                return Err("result exceeds size limit".into());
            }
            originals.push(old.clone());
            Some(data)
        };
        redact(&mut spec.add);
        report.changes.push(Change {
            path: target.clone(),
            additions: spec.add,
        });
        updates.push(Update {
            path: target,
            old,
            new,
        });
    }
    if remove && installed {
        updates.push(Update {
            path,
            old: raw,
            new: None,
        });
    } else if !updates.is_empty() {
        let data = serde_json::to_string(&Snapshot {
            options: options.clone(),
            originals,
        })
        .map_err(|_| INVALID)?;
        if data.len() as u64 > LIMIT {
            return Err("backup exceeds size limit".into());
        }
        updates.insert(
            0,
            Update {
                path,
                old: None,
                new: Some(data),
            },
        );
    }
    Ok(Transaction {
        report,
        updates,
        options,
        installed,
    })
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
    let mut tx = prepare(&home()?, a, expected, false)?;
    if !tx.installed {
        return Err("no oxe installation found".into());
    }
    let command = tx.options.mcp_command.as_deref().unwrap_or("oxe");
    if tx.options.mcp && resolve(command).is_none() {
        return Err(format!("MCP command {command} is unavailable"));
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
        .proxy(None)
        .max_redirects(0)
        .timeout_global(Some(Duration::from_secs(3)))
        .build()
        .new_agent();
    if !client
        .get(format!("http://{addr}/health"))
        .call()
        .is_ok_and(|r| r.status().is_success())
    {
        return Err("local /health check failed".into());
    }

    let mut res = client
        .get(format!("http://{addr}/v1/models"))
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
                specs(agent, &restored).unwrap().iter().any(|spec| spec
                    .add
                    .pointer(pointer)
                    .and_then(Value::as_str)
                    == Some(command)),
                "{agent:?}"
            );
        }
    }

    #[test]
    fn codex_conflict_names_key_and_resolution_without_disclosing_value() {
        let spec = specs(Agent::Codex, &Options::default()).unwrap().remove(0);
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
        let spec = specs(Agent::Continue, &Options::default())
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
        let spec = specs(agent, &options).unwrap().remove(0);
        let snapshot = Snapshot {
            options,
            originals: vec![Some(raw.into())],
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
        let spec = specs(Agent::Continue, &Options::default())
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
    fn codex_config_allows_long_local_calls() {
        let spec = specs(Agent::Codex, &Options::default()).unwrap().remove(0);
        let raw = codex("", &spec.add, "", Action::Install).unwrap();
        let doc = raw.parse::<toml_edit::DocumentMut>().unwrap();
        assert_eq!(
            doc["mcp_servers"]["oxe"]["tool_timeout_sec"].as_integer(),
            Some(900)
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
            assert!(!specs(Agent::Cursor, &opts)
                .err()
                .unwrap()
                .contains("PRIVATE"));
        }
        assert!(specs(
            Agent::Opencode,
            &Options {
                model: "bad\nname".into(),
                ..Default::default()
            }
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
    fn opencode_and_continue_register_both_strict_and_fast_routes() {
        let opts = Options {
            model: "nemochonk-nano-95b".into(),
            ..Default::default()
        };
        let oc = specs(Agent::Opencode, &opts).unwrap().remove(0);
        let oc_models = oc.add["provider"]["oxe"]["models"].as_object().unwrap();
        assert!(oc_models.contains_key("nemochonk-nano-95b"));
        assert!(oc_models.contains_key("nemochonk-nano-95b:fast"));

        let cont = specs(Agent::Continue, &opts).unwrap().remove(0);
        let cont_models = cont.add["models"].as_array().unwrap();
        assert_eq!(cont_models.len(), 2);
        assert_eq!(cont_models[0]["model"], "nemochonk-nano-95b");
        assert_eq!(cont_models[1]["model"], "nemochonk-nano-95b:fast");
        assert_ne!(cont_models[0]["name"], cont_models[1]["name"]);

        // Already-suffixed model IDs do not duplicate the mode suffix.
        for suffixed in [
            "nemochonk-nano-95b:fast",
            "nemochonk-nano-95b:strict",
            "nemochonk-nano-95b:turbo",
        ] {
            let suff_opts = Options {
                model: suffixed.into(),
                ..Default::default()
            };
            let oc_s = specs(Agent::Opencode, &suff_opts).unwrap().remove(0);
            assert_eq!(
                oc_s.add["provider"]["oxe"]["models"]
                    .as_object()
                    .unwrap()
                    .len(),
                1
            );
            let cont_s = specs(Agent::Continue, &suff_opts).unwrap().remove(0);
            assert_eq!(cont_s.add["models"].as_array().unwrap().len(), 1);
        }
    }

    #[test]
    fn legacy_single_model_opencode_and_continue_snapshots_check_and_uninstall_cleanly() {
        for agent in [Agent::Opencode, Agent::Continue] {
            let dir = tempfile::tempdir().unwrap();
            let opts = Options {
                model: "qwen4".into(),
                ..Default::default()
            };
            let mut legacy = specs_with_fast(agent, &opts, false).unwrap().remove(0);
            normalize_spec(agent, &opts, "", &mut legacy).unwrap();
            let installed = render(&legacy, "", "", Action::Install).unwrap();
            let target = dir.path().join(agent.path());
            fs::create_dir_all(target.parent().unwrap()).unwrap();
            fs::write(&target, &installed).unwrap();
            let snap = Snapshot {
                options: opts.clone(),
                originals: vec![None],
            };
            let snap_path = marker(dir.path(), agent);
            fs::create_dir_all(snap_path.parent().unwrap()).unwrap();
            fs::write(&snap_path, serde_json::to_string(&snap).unwrap()).unwrap();

            // Check succeeds without reporting a conflict.
            let check_tx = prepare(dir.path(), agent, None, false).unwrap();
            assert!(check_tx.updates.is_empty());

            // Uninstall cleanly removes the legacy installation and snapshot.
            let rm_tx = prepare(dir.path(), agent, None, true).unwrap();
            rm_tx.commit().unwrap();
            assert!(!target.exists());
            assert!(!snap_path.exists());
        }
    }
}
