//! Protocol 1 is loopback-only. Dropping the subscription interrupts even an
//! idle socket read. The runtime and connection belong to this worker alone.
use crate::client::Result;
use async_channel::Sender;
use http_body_util::{BodyExt, Empty};
use hyper::{Request, body::Bytes, client::conn::http1};
use hyper_util::rt::TokioIo;
use serde_json::Value as Json;
use std::net::SocketAddr;

pub fn address(base: &str) -> Option<SocketAddr> {
    let addr: SocketAddr = base
        .strip_prefix("http://")?
        .replacen("localhost:", "127.0.0.1:", 1)
        .parse()
        .ok()?;
    (addr.ip().is_loopback() && addr.port() != 0).then_some(addr)
}

pub fn status(value: &Json) -> Json {
    let hw = &value["hardware"];
    let mut local = value.clone();
    if hw.is_object() {
        for (key, source) in [
            ("silicon", "silicon"),
            ("backend", "active_backend"),
            ("platform", "os"),
            ("total_memory_bytes", "total_bytes"),
            ("available_memory_bytes", "available_bytes"),
        ] {
            local[key] = hw[source].clone();
        }
    }
    if value.get("model").is_some() {
        local["active_model"] = value["model"].clone();
    }
    local
}

pub enum Update {
    Catalog(u64),
    Snapshot(Json, Json, u64),
    Status(Json),
    Jobs(Json),
    Disconnected(String),
}

#[derive(serde::Deserialize)]
struct CatalogEvent {
    #[serde(default)]
    catalog_revision: u64,
    #[serde(default)]
    status: Json,
    #[serde(default)]
    jobs: Json,
}

impl Update {
    pub fn refresh_revision(&self, last: u64, restored: bool) -> Option<u64> {
        match self {
            Self::Catalog(rev) => Some(*rev),
            Self::Snapshot(_, _, rev) if restored || *rev != last => Some(*rev),
            _ => None,
        }
    }
}

#[test]
fn replacement_snapshot_recovers_lost_catalog_without_reconnecting() {
    let old: CatalogEvent = serde_json::from_str("{}").unwrap();
    assert_eq!(old.catalog_revision, 0);
    let snapshot = Update::Snapshot(Json::Null, Json::Null, 3);
    assert_eq!(snapshot.refresh_revision(1, false), Some(3));
    assert_eq!(snapshot.refresh_revision(3, false), None);
    assert_eq!(snapshot.refresh_revision(3, true), Some(3));
    assert_eq!(Update::Catalog(0).refresh_revision(0, false), Some(0));
}

pub struct Subscription {
    // Closing the sender cancels the worker, including pending channel sends.
    _cancel: Sender<()>,
    pub updates: async_channel::Receiver<Update>,
}
pub fn subscribe(addr: SocketAddr) -> Subscription {
    let (cancel, stop) = async_channel::bounded(1);
    let (tx, updates) = async_channel::bounded(8);
    std::thread::spawn(move || {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_io()
            .enable_time()
            .build();
        match runtime {
            Ok(rt) => rt.block_on(futures_lite::future::race(
                async {
                    let _ = stop.recv().await;
                },
                async {
                    let mut delay = std::time::Duration::from_millis(250);
                    loop {
                        let start = std::time::Instant::now();
                        if let Err(e) = listen(addr, &tx).await
                            && tx.send(Update::Disconnected(e.to_string())).await.is_err()
                        {
                            break;
                        }
                        if start.elapsed().as_secs() >= 10 {
                            delay = std::time::Duration::from_millis(250);
                        }
                        tokio::time::sleep(delay).await;
                        delay = (delay * 2).min(std::time::Duration::from_secs(8));
                    }
                },
            )),
            Err(e) => {
                let _ = tx.try_send(Update::Disconnected(e.to_string()));
            }
        }
    });
    Subscription {
        _cancel: cancel,
        updates,
    }
}

async fn listen(addr: SocketAddr, tx: &Sender<Update>) -> Result<()> {
    let socket = tokio::net::TcpStream::connect(addr).await?;
    let (mut sender, connection) = http1::handshake(TokioIo::new(socket)).await?;
    tokio::spawn(connection);
    let mut req = Request::builder();
    if let Some(auth) = crate::client::local_auth(&format!("http://{addr}"))? {
        req = req.header("Authorization", auth);
    }
    let req = req
        .uri("/_control/v1/events")
        .header("Host", addr.to_string())
        .header("Accept", "text/event-stream")
        .body(Empty::<Bytes>::new())?;
    let mut response = sender.send_request(req).await?;
    if !response.status().is_success() {
        let status = response.status();
        let read = async {
            let body = http_body_util::Limited::new(response.into_body(), 64 << 10)
                .collect()
                .await
                .ok()?
                .to_bytes();
            let json: Json = serde_json::from_slice(&body).ok()?;
            Some(json["error"]["message"].as_str()?.to_owned())
        };
        let message = tokio::time::timeout(std::time::Duration::from_secs(3), read)
            .await
            .ok()
            .flatten()
            .unwrap_or_else(|| "control stream unavailable".into());
        return Err(format!("HTTP {status}: {message}").into());
    }
    let mut line = Vec::new();
    let mut event = String::new();
    while let Some(frame) = response.body_mut().frame().await {
        let Ok(bytes) = frame?.into_data() else {
            continue;
        };
        for byte in bytes {
            if byte != b'\n' {
                if line.len() >= 4 << 20 {
                    return Err("Oversized control event".into());
                }
                line.push(byte);
                continue;
            }
            let field = std::str::from_utf8(&line)?.trim_end();
            if field.is_empty() {
                event.clear();
            } else if let Some(name) = field.strip_prefix("event:") {
                event = name.trim().to_owned();
            } else if let Some(data) = field.strip_prefix("data:") {
                let value: Json = serde_json::from_str(data)?;
                let update = match event.as_str() {
                    "snapshot" => {
                        let data: CatalogEvent = serde_json::from_value(value)?;
                        Some(Update::Snapshot(
                            status(&data.status),
                            data.jobs,
                            data.catalog_revision,
                        ))
                    }
                    "status" => Some(Update::Status(status(&value))),
                    "catalog" => Some(Update::Catalog(
                        serde_json::from_value::<CatalogEvent>(value)?.catalog_revision,
                    )),
                    "jobs" => Some(Update::Jobs(value)),
                    _ => None,
                };
                if let Some(update) = update {
                    tx.send(update).await?;
                }
            }
            line.clear();
        }
    }
    Err("Control stream closed".into())
}

#[test]
fn dropping_subscription_closes_idle_stream() {
    use std::{
        io::{Read, Write},
        net::TcpListener,
        time::Duration,
    };
    let socket = TcpListener::bind("127.0.0.1:0").unwrap();
    let sub = subscribe(socket.local_addr().unwrap());
    let (mut stream, _) = socket.accept().unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(3)))
        .unwrap();
    let mut request = Vec::new();
    while !request.ends_with(b"\r\n\r\n") {
        let mut byte = [0];
        stream.read_exact(&mut byte).unwrap();
        request.push(byte[0]);
    }
    stream
        .write_all(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\nevent: jobs\ndata: []\n\nevent: catalog\ndata: {}\n\n",
        )
        .unwrap();
    assert!(matches!(sub.updates.recv_blocking(), Ok(Update::Jobs(_))));
    assert!(matches!(
        sub.updates.recv_blocking(),
        Ok(Update::Catalog(0))
    ));
    // A normal EOF should reconnect and deliver a fresh snapshot.
    drop(stream);
    assert!(matches!(
        sub.updates.recv_blocking(),
        Ok(Update::Disconnected(_))
    ));
    socket.set_nonblocking(true).unwrap();
    let start = std::time::Instant::now();
    let mut stream = loop {
        if let Ok((s, _)) = socket.accept() {
            break s;
        }
        assert!(start.elapsed() < Duration::from_secs(5));
        std::thread::sleep(Duration::from_millis(20));
    };
    stream.set_nonblocking(false).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(3)))
        .unwrap();
    request.clear();
    while !request.ends_with(b"\r\n\r\n") {
        let mut byte = [0];
        stream.read_exact(&mut byte).unwrap();
        request.push(byte[0]);
    }
    stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\nevent: snapshot\ndata: {\"catalog_revision\":7}\n\n").unwrap();
    assert!(matches!(
        sub.updates.recv_blocking(),
        Ok(Update::Snapshot(_, _, 7))
    ));
    drop(sub);
    assert_eq!(stream.read(&mut [0]).unwrap(), 0);
}
