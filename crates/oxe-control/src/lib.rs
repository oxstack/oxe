#![forbid(unsafe_code)]
pub mod admission;
pub mod advertise;
pub mod agent_setup;
pub mod capabilities;
pub mod catalog;
pub mod checkpoint;
pub mod jobs;
pub mod launch;
pub mod opt_ins;
pub mod settings;
pub mod status;

/// Preserve OpenAI-compatible error details before decoding a success payload.
pub fn check_response(response: &mut ureq::http::Response<ureq::Body>) -> Result<(), String> {
    let status = response.status();
    if status.is_success() {
        return Ok(());
    }
    let body = response
        .body_mut()
        .with_config()
        .limit(64 << 10)
        .read_to_vec()
        .ok()
        .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok());
    let message = body
        .as_ref()
        .and_then(|v| v["error"]["message"].as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty());
    Err(match message {
        Some(message) => format!("HTTP {status}: {message}"),
        None => format!("HTTP {status}"),
    })
}

/// Never forward local engine credentials to a remote endpoint.
pub fn local_auth(url: &str) -> Result<Option<String>, Box<dyn std::error::Error + Send + Sync>> {
    use std::io::Read;
    let uri = url.parse::<ureq::http::Uri>()?;
    if !uri.host().is_some_and(|host| {
        host == "localhost"
            || host
                .trim_matches(['[', ']'])
                .parse::<std::net::IpAddr>()
                .is_ok_and(|ip| ip.is_loopback())
    }) {
        return Ok(None);
    }
    let Some(path) = std::env::var_os("OXE_API_KEY_FILE").filter(|p| !p.is_empty()) else {
        return Ok(None);
    };
    let mut keys = String::new();
    std::fs::File::open(path)?
        .take(65537)
        .read_to_string(&mut keys)?;
    if keys.len() > 65536 {
        return Err("Oversized key file".into());
    }
    let key = keys
        .lines()
        .map(str::trim)
        .find(|s| !s.is_empty() && !s.starts_with('#'))
        .ok_or("Empty key file")?;
    Ok(Some(format!("Bearer {key}")))
}

/// Attach the local key only for loopback requests. Clients should disable redirects and proxies.
pub fn local_get(
    agent: &ureq::Agent,
    url: &str,
) -> Result<ureq::RequestBuilder<ureq::typestate::WithoutBody>, String> {
    let mut request = agent.get(url);
    if let Some(auth) = local_auth(url).map_err(|e| e.to_string())? {
        request = request.header("Authorization", auth);
    }
    Ok(request)
}

/// Ask the loopback supervisor to release its resident model.
pub fn unload(addr: std::net::SocketAddr) -> Result<serde_json::Value, String> {
    if !addr.ip().is_loopback() || addr.port() == 0 {
        return Err("Unload requires a loopback oxe serve endpoint".into());
    }
    let agent = ureq::Agent::config_builder()
        .proxy(None)
        .max_redirects(0)
        .http_status_as_error(false)
        .timeout_connect(Some(std::time::Duration::from_secs(3)))
        .timeout_global(Some(std::time::Duration::from_secs(20)))
        .build()
        .new_agent();
    let url = format!("http://{addr}/_control/v1/unload");
    let mut request = agent.post(&url);
    if let Some(auth) = local_auth(&url).map_err(|e| e.to_string())? {
        request = request.header("Authorization", auth);
    }
    let mut response = request
        .send_empty()
        .map_err(|e| format!("Cannot reach local oxe serve at {addr}: {e}"))?;
    let status = response.status();
    let body = response
        .body_mut()
        .with_config()
        .limit(64 << 10)
        .read_to_vec()
        .map_err(|e| format!("Cannot read unload response: {e}"))?;
    if !status.is_success() {
        let message = String::from_utf8_lossy(&body);
        return Err(match message.trim() {
            "" => format!("Unload failed (HTTP {status})"),
            message => format!("Unload failed (HTTP {status}): {message}"),
        });
    }
    serde_json::from_slice(&body).map_err(|e| format!("Invalid unload response: {e}"))
}

pub fn unload_message(result: &serde_json::Value) -> String {
    match result["unloaded"].as_str() {
        Some(model) => format!("Unloaded {model} from RAM"),
        None => "No model loaded in RAM".into(),
    }
}

pub const DECISION_CAPACITY: usize = 256;

pub fn decision_limit(query: Option<&str>) -> Result<usize, &'static str> {
    let Some(q) = query else { return Ok(32) };
    let digits = q
        .strip_prefix("limit=")
        .filter(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
        .ok_or("expected limit=N")?;
    Ok(digits
        .parse::<usize>()
        .unwrap_or(DECISION_CAPACITY)
        .clamp(1, DECISION_CAPACITY))
}

#[test]
fn decision_limits_are_bounded_and_unambiguous() {
    assert_eq!(decision_limit(None), Ok(32));
    assert_eq!(decision_limit(Some("limit=0")), Ok(1));
    assert_eq!(decision_limit(Some("limit=256")), Ok(256));
    assert_eq!(
        decision_limit(Some("limit=999999999999999999999999999999")),
        Ok(256)
    );
    for query in [
        "",
        "other=1",
        "limit=-1",
        "limit=",
        "limit=1&limit=2",
        "limit=+2",
    ] {
        assert!(decision_limit(Some(query)).is_err());
    }
}
