//! Client-facing HTTP checks shared by oxe serve and oxe-server.
//! Child credentials are independent and managed by child_auth.
use std::os::unix::fs::PermissionsExt;

pub const LOOPBACK_NAMES: [&str; 3] = ["127.0.0.1", "localhost", "[::1]"];

/// Split `name[:port]` (IPv6 in brackets) into a lower-case name and the port text.
pub fn split_host_port(h: &str) -> (String, Option<&str>) {
    let h = h.trim();
    let (name, port) = if h.starts_with('[') {
        match h.find(']') {
            Some(e) => (&h[..=e], h[e + 1..].strip_prefix(':')),
            None => (h, None),
        }
    } else {
        match h.rsplit_once(':') {
            Some((n, p)) => (n, Some(p)),
            None => (h, None),
        }
    };
    (name.to_ascii_lowercase(), port)
}

/// Constant-time byte comparison (the length is not secret; the content is).
pub fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    let mut d = 0u8;
    for i in 0..a.len().max(b.len()) {
        d |= a.get(i).copied().unwrap_or(0) ^ b.get(i).copied().unwrap_or(0xff);
    }
    std::hint::black_box(d) == 0 && a.len() == b.len()
}

/// Allow HTTP/1.0 clients without Host, but reject duplicate or foreign hosts.
pub fn check_host<'a>(
    mut hosts: impl Iterator<Item = &'a [u8]>,
    port_number: u16,
    extra_hosts: &[String],
) -> Result<(), &'static str> {
    let Some(host) = hosts.next() else {
        return Ok(());
    };
    if hosts.next().is_some() {
        return Err("more than one Host header");
    }
    let host = std::str::from_utf8(host).map_err(|_| "invalid Host header")?;
    let (name, port) = split_host_port(host);
    let port_ok = match port {
        Some(p) => p.parse::<u16>().ok() == Some(port_number),
        None => port_number == 80,
    };
    if port_ok && (LOOPBACK_NAMES.contains(&name.as_str()) || extra_hosts.contains(&name)) {
        Ok(())
    } else {
        Err("Host is not this loopback server (use 127.0.0.1, localhost or [::1] with the server port)")
    }
}

/// Parse an API key file (llama-server's `--api-key-file` format): every non-empty line,
/// whitespace trimmed, is a key. An empty result is an error (fail closed).
pub fn parse_key_file(text: &str) -> Result<Vec<Vec<u8>>, String> {
    let keys: Vec<Vec<u8>> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(|l| l.as_bytes().to_vec())
        .collect();
    if keys.is_empty() {
        return Err("API key file holds no key".into());
    }
    Ok(keys)
}

pub fn bearer_token(value: &str) -> Option<&[u8]> {
    let (scheme, token) = value.trim().split_once(' ')?;
    scheme
        .eq_ignore_ascii_case("bearer")
        .then(|| token.trim().as_bytes())
}

/// An explicit path takes precedence over the environment, even when invalid.
pub fn load_keys(path: Option<String>, program: &str) -> Result<Vec<Vec<u8>>, String> {
    let Some(path) = path.or_else(|| {
        std::env::var("OXE_API_KEY_FILE")
            .ok()
            .filter(|v| !v.is_empty())
    }) else {
        return Ok(Vec::new());
    };
    let keys = std::fs::read_to_string(&path)
        .map_err(|e| e.to_string())
        .and_then(|text| parse_key_file(&text))
        .map_err(|e| format!("API key file {path}: {e}"))?;
    if std::fs::metadata(&path).is_ok_and(|m| m.permissions().mode() & 0o077 != 0) {
        eprintln!("{program}: WARNING: API key file {path} is readable by other users (chmod 600)");
    }
    Ok(keys)
}
