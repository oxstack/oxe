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
}
impl Default for Options {
    fn default() -> Self {
        Self {
            url: "http://127.0.0.1:8090".into(),
            model: "qwen4".into(),
            mcp: true,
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
    let base = format!("http://{}", endpoint(&o.url)?);
    let api = format!("{base}/v1");
    let model = select(&[&o.model], Some(&o.model), None)?;
    let mut server = json!({"command":"oxe","args":["mcp","--endpoint",base]});
    let mut add = match agent {
        Agent::ClaudeCode => {
            json!({"env":{"ANTHROPIC_BASE_URL":base,"ANTHROPIC_API_KEY":"oxe-local","ANTHROPIC_MODEL":model}})
        }
        Agent::Codex => {
            json!({"model_provider":"oxe","model":model,"model_providers":{"oxe":{"name":"OXE","base_url":api,"wire_api":"responses","supports_websockets":false}}})
        }
        Agent::Cursor => json!({}),
        Agent::Opencode => {
            json!({"provider":{"oxe":{"npm":"@ai-sdk/openai-compatible","name":"OXE","options":{"baseURL":api,"apiKey":"oxe-local"},"models":{(model):{"name":model}}}}})
        }
        Agent::Continue => {
            json!({"models":[{"name":"OXE","provider":"openai","model":model,"apiBase":api,"apiKey":"oxe-local"}]})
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
                    json!({"oxe":{"type":"local","command":["oxe","mcp","--endpoint",base]}})
            }
            Agent::Continue => {
                add["mcpServers"] = json!([{"name":"OXE","command":"oxe","args":server["args"]}])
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

// Only touch named children and named array members. A pre-existing identical
// entry is still unowned. Never adopt it on install or delete it on removal.
fn edit(root: &mut Value, add: &Value, original: &Value, remove: bool) -> Result<()> {
    let obj = root.as_object_mut().ok_or(INVALID)?;
    for (key, entries) in add.as_object().ok_or(INVALID)? {
        if key == "mcp" && entries.get("servers").is_some() {
            let group = obj.entry(key).or_insert(json!({}));
            edit(group, entries, &original[key], remove)?;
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
                    let (i, v) = matches.next().ok_or(CONFLICT)?;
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

fn codex(raw: &str, add: &Value, original: &str, remove: bool) -> Result<String> {
    use toml_edit::{DocumentMut, Item, Table};
    let mut doc = raw.parse::<DocumentMut>().map_err(|_| INVALID)?;
    let before = original.parse::<DocumentMut>().map_err(|_| INVALID)?;
    let expected = toml_edit::ser::to_document(add).map_err(|_| INVALID)?;
    for (key, value) in expected.iter() {
        if value.is_str() {
            if remove {
                if doc.get(key).and_then(Item::as_str) != value.as_str() {
                    return Err(CONFLICT.into());
                }
                doc.remove(key);
            } else if doc.insert(key, value.clone()).is_some() {
                return Err(CONFLICT.into());
            }
        } else {
            let group = doc
                .entry(key)
                .or_insert(Item::Table(Table::new()))
                .as_table_like_mut()
                .ok_or(CONFLICT)?;
            if remove {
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

fn parse(raw: &str, yaml: bool) -> Result<Value> {
    if raw.trim().is_empty() {
        Ok(json!({}))
    } else if yaml {
        serde_yaml_ng::from_str(raw).map_err(|_| INVALID.into())
    } else {
        serde_json::from_str(raw).map_err(|_| INVALID.into())
    }
}

fn render(spec: &Spec, raw: &str, before: &str, remove: bool) -> Result<String> {
    if spec.file.ends_with(".toml") {
        return codex(raw, &spec.add, before, remove);
    }
    let yaml = spec.file.ends_with(".yaml");
    let mut root = parse(raw, yaml)?;
    let original = parse(before, yaml)?;
    edit(&mut root, &spec.add, &original, remove)?;
    if yaml {
        serde_yaml_ng::to_string(&root).map_err(|_| INVALID.into())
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
        if a == Agent::Continue && before.trim().is_empty() {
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
        let new = if let Some(s) = &snapshot {
            let prior = &s.originals[i];
            let expected = render(&spec, before, before, false)?;
            let restored = render(&spec, current, before, true)?;
            if !remove {
                continue;
            }
            if current == expected {
                prior.clone()
            } else {
                Some(restored)
            }
        } else {
            if remove {
                continue;
            }
            let data = render(&spec, current, current, false)?;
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
    if tx.options.mcp && resolve("oxe").is_none() {
        return Err("MCP command oxe is missing from PATH".into());
    }
    if live {
        let addr = endpoint(&tx.options.url)?;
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
    }
    tx.report.action = "check";
    Ok(tx.report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codex_config_allows_long_local_calls() {
        let spec = specs(Agent::Codex, &Options::default()).unwrap().remove(0);
        let raw = codex("", &spec.add, "", false).unwrap();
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
}
