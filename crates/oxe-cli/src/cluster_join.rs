//! Foreground membership agent. Only a confirmed registration owns a drain.
use super::*;
use tokio::signal::unix::{signal, SignalKind};

async fn post(master: &Node, op: &str, data: &Bytes) -> Option<(StatusCode, Value)> {
    // Registration includes the master's reverse discovery dial to the worker.
    let budget = if op == "register" && mesh::active() {
        12
    } else {
        4
    };
    timeout(Duration::from_secs(budget), async {
        let req = Request::post(format!("/_cluster/nodes/{op}"))
            .header(header::CONTENT_TYPE, "application/json")
            .body(Full::new(data.clone()))
            .ok()?;
        let (r, _driver) = send(master, req).await.ok()?;
        let status = r.status();
        let bytes = Limited::new(r.into_body(), CONTROL_LIMIT)
            .collect()
            .await
            .ok()?
            .to_bytes();
        Some((status, serde_json::from_slice(&bytes).ok()?))
    })
    .await
    .ok()
    .flatten()
}
async fn leave(master: &Node, name: &Bytes, limit: u64) {
    let poll = async {
        loop {
            match post(master, "drain", name).await {
                Some((StatusCode::NOT_FOUND, _)) => return,
                Some((StatusCode::OK, v)) if v["in_flight"] == 0 => break,
                _ => tokio::time::sleep(Duration::from_millis(250)).await,
            }
        }
    };
    let _ = timeout(Duration::from_secs(limit), poll).await;
    let _ = post(master, "leave", name).await;
}
pub(super) async fn run(
    args: &[String],
    mut join_file: Option<String>,
    opts: &mesh::Options,
) -> Result<(), String> {
    let mut master = NodeConfig::default();
    let mut local = NodeConfig::default();
    let mut worker = NodeConfig::default();
    let mut name = String::new();
    let mut ttl = 30u64;
    let mut heartbeat = None;
    let mut drain = 30u64;
    let mut args = args.iter();
    while let Some(flag) = args.next() {
        let v = args.next().filter(|v| !v.starts_with("--")).ok_or(HELP)?;
        let number = || v.parse::<u64>().map_err(|_| format!("invalid {flag}"));
        match flag.as_str() {
            "--master" => master.url = v.clone(),
            "--master-host" => master.host = Some(v.clone()),
            "--join-key-file" => join_file = Some(v.clone()),
            "--local" => local.url = v.clone(),
            "--advertise" => worker.url = v.clone(),
            "--host" => worker.host = Some(v.clone()),
            "--worker-key-file" => worker.api_key = Some(read_worker_key(v)?),
            "--name" => name = v.clone(),
            "--priority" => worker.priority = v.parse().map_err(|_| "invalid priority")?,
            "--throughput" => {
                worker.throughput = Some(v.parse().map_err(|_| "invalid throughput")?)
            }
            "--role" => worker.role = Some(v.clone()),
            "--tags" => worker.tags = v.split(',').map(str::to_owned).collect(),
            "--lease-secs" => ttl = number()?,
            "--heartbeat-secs" => heartbeat = Some(number()?),
            "--drain-timeout-secs" => drain = number()?,
            _ => return Err(HELP.into()),
        }
    }
    let interval = heartbeat.unwrap_or(ttl / 3);
    if !(10..=300).contains(&ttl)
        || interval == 0
        || interval >= ttl
        || worker.role.as_deref() == Some("master")
    {
        return Err("expected worker role and 0 < heartbeat < lease (10..300 seconds)".into());
    }
    master.api_key = Some(read_key(
        &join_file.ok_or("join requires --join-key-file")?,
    )?);
    local.api_key = worker.api_key.clone();
    let master = Node::master(master)?;
    if master.peer.is_some() {
        mesh::mesh(master.branded()).await?;
    }
    if opts.listen && local.url.is_empty() {
        local.url = "http://127.0.0.1:8090".into();
    }
    let local = Node::new("local".into(), local)?;
    if opts.listen {
        let id = match (master.peer, opts.allowed.as_slice()) {
            (Some(id), []) => id,
            (None, [id]) => *id,
            _ => {
                return Err(
                    "use an iroh master or pin one --allow-peer ID for an HTTP master".into(),
                )
            }
        };
        if !worker.url.is_empty() || worker.host.is_some() || local.peer.is_some() {
            return Err("--iroh derives --advertise and --host from loopback --local".into());
        }
        let addr = local
            .uri
            .authority()
            .unwrap()
            .as_str()
            .parse::<SocketAddr>()
            .ok()
            .filter(|a| a.ip().is_loopback())
            .ok_or("--iroh requires a loopback IP and port for --local")?;
        let mesh = mesh::mesh(master.branded()).await?;
        worker.url = mesh.origin();
        worker.host = Some(addr.to_string());
        if name.is_empty() {
            name = mesh.id().to_string();
        }
        mesh::IrohListener::Worker(addr).start(mesh, vec![id]);
    }
    let identity = Bytes::from(json!({"name":name}).to_string());
    let registration = Registration {
        name,
        cfg: worker,
        lease_ttl_secs: Some(ttl),
    };
    let encoded = serde_json::to_vec(&registration).map_err(|_| "cannot encode registration")?;
    if encoded.len() > CONTROL_LIMIT {
        return Err("registration exceeds 16 KiB".into());
    }
    Node::new(registration.name, registration.cfg)?;
    let registration = Bytes::from(encoded);
    let mut term = signal(SignalKind::terminate()).map_err(|e| e.to_string())?;
    let mut interrupt = signal(SignalKind::interrupt()).map_err(|e| e.to_string())?;
    let mut registered = false;
    let mut renew = false;
    let mut backoff = 1;
    let mut last_status = "";
    loop {
        let healthy = get(&local, "/health")
            .await
            .is_some_and(|(h, _)| healthy_response(&h));
        let delay = if !healthy {
            if registered {
                leave(&master, &identity, drain).await;
                registered = false;
                renew = false;
            }
            1
        } else {
            let mut response = if renew {
                post(&master, "heartbeat", &identity).await
            } else {
                None
            };
            if !renew || matches!(response, Some((StatusCode::NOT_FOUND, _))) {
                response = post(&master, "register", &registration).await;
            }
            renew = matches!(response, Some((StatusCode::OK, _)));
            if renew {
                registered = true;
                backoff = 1;
                interval
            } else {
                if let Some((status, _)) = response {
                    eprintln!("cluster membership request failed: {status}");
                    if status == StatusCode::CONFLICT {
                        registered = false
                    }
                }
                let delay = backoff;
                backoff = (backoff * 2).min(10);
                delay
            }
        };
        // A live agent may still be retrying registration. Report transitions
        // without printing credentials, request bodies or per-heartbeat logs.
        let status = if !healthy {
            "local unavailable"
        } else if renew {
            "connected"
        } else {
            "retrying"
        };
        if status != last_status {
            eprintln!("oxe cluster membership: {status}");
            last_status = status;
        }
        tokio::select! {
            _ = term.recv() => break,
            _ = interrupt.recv() => break,
            _ = tokio::time::sleep(Duration::from_secs(delay)) => {}
        }
    }
    if registered {
        leave(&master, &identity, drain).await;
    }
    mesh::shutdown().await;
    Ok(())
}
