//! Local integrations only. The printable command is never executed by a shell here.
use serde::Serialize;
use std::{env, net::SocketAddr, os::unix::fs::PermissionsExt, path::PathBuf, process::Command};

#[derive(Clone, Copy)]
pub enum Integration {
    Claude,
    Codex,
}

pub fn endpoint(input: &str) -> Result<SocketAddr, String> {
    let invalid = "expected http://127.0.0.1:PORT or http://[::1]:PORT (optional /v1)";
    let authority = input
        .trim_end_matches('/')
        .strip_prefix("http://")
        .ok_or(invalid)?;
    let authority = authority.strip_suffix("/v1").unwrap_or(authority);
    let address: SocketAddr = authority
        .replacen("localhost:", "127.0.0.1:", 1)
        .parse()
        .map_err(|_| invalid)?;
    if !address.ip().is_loopback() || address.port() == 0 {
        return Err(invalid.into());
    }
    Ok(address)
}

#[derive(Serialize, Debug)]
pub struct LaunchPlan {
    binary: &'static str,
    executable: Option<PathBuf>,
    available: bool,
    argv: Vec<String>,
    unset: Vec<&'static str>,
    env: Vec<(&'static str, String)>,
    command: String,
}

pub(crate) fn resolve(binary: &str) -> Option<PathBuf> {
    let path = PathBuf::from(binary);
    if path.is_absolute() {
        return path
            .metadata()
            .is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
            .then_some(path);
    }
    env::split_paths(&env::var_os("PATH")?)
        .filter(|p| p.is_absolute())
        .map(|p| p.join(binary))
        .find(|p| {
            p.metadata()
                .is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
        })
}

fn quote(s: &str) -> String {
    if !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_./:=+-".contains(&b))
    {
        s.into()
    } else {
        format!("'{}'", s.replace('\'', "'\\''"))
    }
}

pub fn select<'a>(
    advertised: &[&'a str],
    requested: Option<&str>,
    preferred: Option<&str>,
) -> Result<&'a str, String> {
    let lookup = |name: &str| advertised.iter().copied().find(|s| *s == name);
    let model = match requested {
        Some(name) => lookup(name).ok_or("model is not an advertised local text model")?,
        None => preferred
            .and_then(lookup)
            .or_else(|| advertised.first().copied())
            .ok_or("no local text model, run oxe pull auto and start oxe serve")?,
    };
    if model.is_empty()
        || model.starts_with('-')
        || !model
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_./:+-".contains(&b))
    {
        return Err("invalid model ID".into());
    }
    Ok(model)
}

impl Integration {
    pub fn binary(self) -> &'static str {
        match self {
            Self::Claude => "claude",
            Self::Codex => "codex",
        }
    }
    pub fn available(self) -> bool {
        resolve(self.binary()).is_some()
    }

    pub fn plan(
        self,
        address: SocketAddr,
        advertised: &[&str],
        model: &str,
    ) -> Result<LaunchPlan, String> {
        if !address.ip().is_loopback() || address.port() == 0 {
            return Err("loopback endpoint required".into());
        }
        let model = select(advertised, Some(model), None)?;
        let binary = self.binary();
        let executable = resolve(binary);
        let base = format!("http://{address}");
        let mut plan = LaunchPlan {
            binary,
            available: executable.is_some(),
            executable,
            argv: vec![],
            unset: vec![],
            env: vec![],
            command: String::new(),
        };
        match self {
            Self::Claude => {
                plan.unset = vec![
                    "ANTHROPIC_AUTH_TOKEN",
                    "CLAUDE_CODE_USE_BEDROCK",
                    "CLAUDE_CODE_USE_VERTEX",
                    "CLAUDE_CODE_USE_FOUNDRY",
                    "CLAUDE_CODE_OAUTH_TOKEN",
                    "ANTHROPIC_CUSTOM_HEADERS",
                ];
                plan.env = vec![
                    ("ANTHROPIC_BASE_URL", base),
                    ("ANTHROPIC_API_KEY", "oxe-local".into()),
                ];
                plan.argv = vec!["--model".into(), model.into()];
            }
            Self::Codex => {
                for setting in [
                    r#"model_provider="oxe""#.to_string(),
                    r#"model_providers.oxe.name="OXE""#.into(),
                    format!(r#"model_providers.oxe.base_url="{base}/v1""#),
                    r#"model_providers.oxe.wire_api="responses""#.into(),
                    "model_providers.oxe.supports_websockets=false".into(),
                ] {
                    plan.argv.extend(["-c".into(), setting]);
                }
                plan.argv.extend(["-m".into(), model.into()]);
            }
        }
        let mut words = vec![];
        if !plan.unset.is_empty() {
            words.push("env".into());
        }
        for key in &plan.unset {
            words.extend(["-u".into(), key.to_string()]);
        }
        for (key, value) in &plan.env {
            words.push(quote(&format!("{key}={value}")));
        }
        words.push(binary.into());
        words.extend(plan.argv.iter().map(|arg| quote(arg)));
        plan.command = words.join(" ");
        Ok(plan)
    }
}

impl LaunchPlan {
    pub fn command(&self) -> &str {
        &self.command
    }
    pub fn child(&self) -> Result<Command, String> {
        let mut cmd = Command::new(
            self.executable
                .as_ref()
                .ok_or_else(|| format!("install {} and add it to PATH", self.binary))?,
        );
        for key in &self.unset {
            cmd.env_remove(key);
        }
        for (key, value) in &self.env {
            cmd.env(key, value);
        }
        cmd.args(&self.argv);
        Ok(cmd)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn local_only() {
        for url in [
            "http://10.0.0.1:80",
            "https://127.0.0.1:1",
            "http://user@localhost:3",
            "http://localhost:1/v1/x",
        ] {
            assert!(endpoint(url).is_err());
        }
        assert!(select(&["a"], Some("b"), None).is_err());
        assert!(select(&["--help"], None, None).is_err());
        assert_eq!(select(&["a", "b"], None, Some("b")).unwrap(), "b");
    }
    #[test]
    fn plans() {
        let addr = endpoint("http://localhost:1234/v1/").unwrap();
        let p = Integration::Claude.plan(addr, &["q"], "q").unwrap();
        assert!(p.command.starts_with("env -u ANTHROPIC_AUTH_TOKEN "));
        assert!(p.command.ends_with(
            "ANTHROPIC_BASE_URL=http://127.0.0.1:1234 ANTHROPIC_API_KEY=oxe-local claude --model q"
        ));
        assert!(!p.command.contains("/v1"));
        let c = Integration::Codex.plan(addr, &["q"], "q").unwrap();
        assert_eq!(
            c.argv,
            [
                "-c",
                "model_provider=\"oxe\"",
                "-c",
                "model_providers.oxe.name=\"OXE\"",
                "-c",
                "model_providers.oxe.base_url=\"http://127.0.0.1:1234/v1\"",
                "-c",
                "model_providers.oxe.wire_api=\"responses\"",
                "-c",
                "model_providers.oxe.supports_websockets=false",
                "-m",
                "q"
            ]
        );
        assert!(c.command.contains("'model_provider=\"oxe\"'"));
    }
}
