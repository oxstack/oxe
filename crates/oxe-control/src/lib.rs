#![forbid(unsafe_code)]
pub mod admission;
pub mod agent_setup;
pub mod capabilities;
pub mod catalog;
pub mod jobs;
pub mod launch;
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
