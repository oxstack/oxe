//! Opt-in speech and audio fixture transport for the authenticated oxe serve listener.
use audio_realtime::{samples, transcribe, Synthesis, MAX_FRAMES, RATE};
use base64::{engine::general_purpose::STANDARD, Engine};
use bytes::Bytes;
use futures_util::{stream, SinkExt, StreamExt};
use http_body_util::{combinators::BoxBody, BodyExt, Full, Limited, StreamBody};
use hyper::{
    body::{Frame, Incoming},
    Request, Response, StatusCode,
};
use hyper_util::rt::TokioIo;
use serde_json::{json, Value};
use std::{
    convert::Infallible,
    time::{Duration, Instant},
};
use tokio::{sync::mpsc, time::timeout};
use tokio_tungstenite::{
    tungstenite::{
        handshake::derive_accept_key,
        protocol::{Role, WebSocketConfig},
        Message,
    },
    WebSocketStream,
};

type Reply = Response<BoxBody<Bytes, Infallible>>;
type Socket = WebSocketStream<TokioIo<hyper::upgrade::Upgraded>>;
const LIMIT: usize = 320 * 1024;
const STALL: Duration = Duration::from_secs(5);

pub fn hints(realtime: bool, full: bool, real: bool) -> Value {
    if real {
        return json!({"backend":"s2-pro-q8","synthetic":false,"speech":true,"asr":false,"realtime":realtime,"sample_rate":RATE,"channels":1,"format":"pcm16","voice":"fish"});
    }
    json!({"backend":if full{"s2-q8-fixture-v1"}else{"dual-ar-fixture-v1"},"synthetic":true,"speech":false,"asr":false,
    "realtime":realtime,"sample_rate":RATE,"channels":1,"format":"pcm16","voice":"fixture"})
}

pub enum Job {
    Socket(hyper::upgrade::OnUpgrade, String),
    Speech(String, bool, bool),
    Transcript(String, bool),
}
fn only(v: &Value, keys: &[&str]) -> bool {
    v.as_object()
        .is_some_and(|o| o.keys().all(|k| keys.contains(&k.as_str())))
}
fn wav(len: usize) -> Vec<u8> {
    let size = (len * 2) as u32;
    let mut h = b"RIFF".to_vec();
    h.extend((size + 36).to_le_bytes());
    h.extend(b"WAVEfmt ");
    for n in [16u32, 65537, RATE as u32, 2 * RATE as u32, (16 << 16) + 2] {
        h.extend(n.to_le_bytes());
    }
    h.extend(b"data");
    h.extend(size.to_le_bytes());
    h
}
pub async fn parse(mut req: Request<Incoming>) -> Result<(String, Job), &'static str> {
    if req.uri().path() == "/v1/realtime" {
        let headers = req.headers();
        let key = headers
            .get("sec-websocket-key")
            .ok_or("missing websocket key")?;
        if headers.contains_key("origin")
            || req.version() != hyper::Version::HTTP_11
            || !headers
                .get("upgrade")
                .is_some_and(|s| s.as_bytes().eq_ignore_ascii_case(b"websocket"))
            || !headers
                .get("connection")
                .and_then(|s| s.to_str().ok())
                .is_some_and(|s| {
                    s.split(',')
                        .any(|t| t.trim().eq_ignore_ascii_case("upgrade"))
                })
            || !headers
                .get("sec-websocket-version")
                .is_some_and(|s| s == "13")
            || STANDARD
                .decode(key.as_bytes())
                .map_or(true, |b| b.len() != 16)
        {
            return Err("expected native WebSocket v13 client without Origin");
        }
        let model = req
            .uri()
            .query()
            .and_then(|s| s.strip_prefix("model="))
            .filter(|s| !s.contains('&'))
            .ok_or("expected ?model=ID")?
            .to_owned();
        let accept = derive_accept_key(key.as_bytes());
        return Ok((model, Job::Socket(hyper::upgrade::on(&mut req), accept)));
    }
    let (parts, body) = req.into_parts();
    let data = timeout(STALL, Limited::new(body, LIMIT).collect())
        .await
        .map_err(|_| "upload timeout")?
        .map_err(|_| "invalid or oversized upload")?
        .to_bytes();
    if parts.uri.path() == "/v1/audio/speech" {
        let v: Value = serde_json::from_slice(&data).map_err(|_| "invalid JSON")?;
        if !only(&v, &["model", "input", "voice", "response_format"])
            || !matches!(v["voice"].as_str(), Some("fixture" | "fish"))
        {
            return Err("expected fish or fixture voice and supported speech fields");
        }
        let text = v["input"].as_str().ok_or("missing input")?;
        audio_realtime::validate(text)?;
        let wav = match v["response_format"].as_str() {
            Some("wav") => true,
            Some("pcm") => false,
            _ => return Err("choose pcm or wav"),
        };
        return Ok((
            v["model"].as_str().ok_or("missing model")?.into(),
            Job::Speech(text.into(), wav, v["voice"] == "fish"),
        ));
    }
    let boundary = parts
        .headers
        .get("content-type")
        .and_then(|s| s.to_str().ok())
        .and_then(|s| multer::parse_boundary(s).ok())
        .filter(|s| s.len() <= 70)
        .ok_or("expected multipart form")?;
    let mut form =
        multer::Multipart::new(stream::once(async { Ok::<_, Infallible>(data) }), boundary);
    let (mut model, mut file, mut format) = (None, None, None);
    let err = "invalid fixture transcription form";
    while let Some(f) = form.next_field().await.map_err(|_| err)? {
        match f.name() {
            Some("model") if model.is_none() => model = Some(f.text().await.map_err(|_| err)?),
            Some("file") if file.is_none() => file = Some(f.bytes().await.map_err(|_| err)?),
            Some("response_format") if format.is_none() => {
                format = Some(f.text().await.map_err(|_| err)?)
            }
            _ => return Err(err),
        }
    }
    let plain = match format.as_deref() {
        None | Some("json") => false,
        Some("text") => true,
        _ => return Err(err),
    };
    let file = file.ok_or(err)?;
    if file.len() < 44 || wav((file.len() - 44) / 2) != file[..44] {
        return Err("expected canonical 24 kHz mono PCM16 WAV");
    }
    Ok((
        model.ok_or(err)?,
        Job::Transcript(transcribe(&file[44..])?, plain),
    ))
}

// The many medium-sized DAC and projection buffers can leave over a GiB
// of free pages in glibc arenas. Return them after dropping the weights and
// before releasing the operation lease, including on failed model loads.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
struct ReleasePages;
#[cfg(all(target_os = "linux", target_env = "gnu"))]
impl Drop for ReleasePages {
    fn drop(&mut self) {
        // SAFETY: glibc's thread-safe allocator hint takes no pointers.
        // It only releases unused pages and may be ignored by the allocator.
        unsafe {
            libc::malloc_trim(0);
        }
    }
}

// One blocking producer per admitted session. Even repeated cancellation
// cannot enqueue an unbounded number of inference tasks. The worker owns
// the exclusive lease until all model storage has been dropped.
pub struct Worker {
    real: bool,
    full: bool,
    jobs: mpsc::Sender<(String, mpsc::Sender<Bytes>)>,
}
impl Worker {
    pub fn start(
        full: bool,
        root: Option<std::path::PathBuf>,
        lease: impl Send + 'static,
    ) -> std::io::Result<Self> {
        let real = root.is_some();
        let (jobs, mut rx) = mpsc::channel::<(String, mpsc::Sender<Bytes>)>(1);
        let (ready, wait) = std::sync::mpsc::sync_channel(1);
        std::thread::Builder::new()
            .name("audio-worker".into())
            .spawn(move || {
                let _lease = lease;
                #[cfg(all(target_os = "linux", target_env = "gnu"))]
                let _pages = if full { Some(ReleasePages) } else { None };
                let mut speech = match root
                    .as_deref()
                    .map(audio_realtime::fish::Speech::open)
                    .transpose()
                {
                    Ok(s) => s,
                    Err(e) => {
                        let _ = ready.send(Err(e));
                        return;
                    }
                };
                let weights = (full && !real).then(audio_realtime::s2::Model::synthetic);
                let pool = if full {
                    let mut cpus = sched::online_allowed_cpus();
                    cpus.truncate(8);
                    match sched::Pool::new(&cpus, Duration::from_micros(200)) {
                        Ok(p) => Some(p),
                        Err(e) => {
                            let _ = ready.send(Err(e));
                            return;
                        }
                    }
                } else {
                    None
                };
                if let (Some(speech), Some(pool)) = (&mut speech, &pool) {
                    speech.prepare(pool);
                }
                if ready.send(Ok(())).is_err() {
                    return;
                }
                while let Some((text, tx)) = rx.blocking_recv() {
                    if tx.is_closed() {
                        continue;
                    }
                    let send = |chunk: Vec<u8>| {
                        let mut data = Bytes::from(chunk);
                        let start = Instant::now();
                        loop {
                            match tx.try_send(data) {
                                Ok(()) => return true,
                                Err(mpsc::error::TrySendError::Full(v))
                                    if start.elapsed() < STALL =>
                                {
                                    data = v;
                                    std::thread::sleep(Duration::from_micros(200));
                                }
                                Err(_) => return false,
                            }
                        }
                    };
                    if let (Some(speech), Some(pool)) = (&speech, &pool) {
                        let _ = speech.generate(pool, &text, send);
                    } else if let (Some(model), Some(pool)) = (&weights, &pool) {
                        let _ = audio_realtime::loopback_full(model, pool, &text, send);
                    } else if let Ok(mut synth) = Synthesis::new(&text) {
                        synth.all(send);
                    }
                }
            })?;
        wait.recv().map_err(std::io::Error::other)??;
        Ok(Self { full, jobs, real })
    }
    fn generate(&self, text: String) -> Option<mpsc::Receiver<Bytes>> {
        let (tx, rx) = mpsc::channel(1);
        self.jobs.try_send((text, tx)).ok()?;
        Some(rx)
    }
}

pub async fn respond(model: String, job: Job, worker: Worker) -> Reply {
    let b = Response::builder();
    match job {
        Job::Socket(upgrade, accept) => {
            tokio::spawn(async move {
                if let Ok(Ok(io)) = timeout(STALL, upgrade).await {
                    let cfg = WebSocketConfig::default()
                        .max_message_size(Some(65536))
                        .max_frame_size(Some(65536));
                    let ws =
                        WebSocketStream::from_raw_socket(TokioIo::new(io), Role::Server, Some(cfg))
                            .await;
                    let _ = timeout(Duration::from_secs(300), session(ws, model, worker)).await;
                }
            });
            b.status(StatusCode::SWITCHING_PROTOCOLS)
                .header("upgrade", "websocket")
                .header("connection", "Upgrade")
                .header("sec-websocket-accept", accept)
                .body(Full::new(Bytes::new()).boxed())
                .unwrap()
        }
        Job::Speech(text, wave, real) => {
            let n = samples(text.len());
            let mut rx = worker.generate(text).expect("fresh worker");
            let first = if real {
                let Some(first) = rx.recv().await else {
                    return b
                        .status(StatusCode::UNPROCESSABLE_ENTITY)
                        .body(Full::new(Bytes::from_static(b"No audio generated")).boxed())
                        .unwrap();
                };
                if wave {
                    // Dynamic EOS. Buffer at most MAX_FRAMES for an exact RIFF length.
                    let mut pcm = first.to_vec();
                    while let Some(data) = rx.recv().await {
                        pcm.extend_from_slice(&data);
                    }
                    let mut out = wav(pcm.len() / 2);
                    out.extend(pcm);
                    return b
                        .header("content-type", "audio/wav")
                        .body(Full::new(Bytes::from(out)).boxed())
                        .unwrap();
                }
                Some(first)
            } else {
                wave.then(|| Bytes::from(wav(n)))
            };
            let chunks = stream::unfold((first, rx), |(h, mut rx)| async move {
                let bytes = match h {
                    Some(h) => h,
                    None => rx.recv().await?,
                };
                Some((Ok(Frame::data(bytes)), (None, rx)))
            });
            let b = if real {
                b
            } else {
                b.header("content-length", 2 * n + 44 * usize::from(wave))
            };
            b.header("content-type", if wave { "audio/wav" } else { "audio/pcm" })
                .body(BodyExt::boxed(StreamBody::new(chunks)))
                .unwrap()
        }
        Job::Transcript(text, plain) => {
            let (ct, data) = if plain {
                ("text/plain; charset=utf-8", text)
            } else {
                ("application/json", json!({"text":text}).to_string())
            };
            b.header("content-type", ct)
                .body(Full::new(Bytes::from(data)).boxed())
                .unwrap()
        }
    }
}

struct Events {
    socket: Socket,
    seq: u64,
}
impl Events {
    async fn send(&mut self, mut v: Value) -> Result<(), ()> {
        self.seq += 1;
        v["event_id"] = format!("evt_{}", self.seq).into();
        timeout(STALL, self.socket.send(Message::Text(v.to_string().into())))
            .await
            .map_err(|_| ())?
            .map_err(|_| ())
    }
}
struct Output {
    id: String,
    start: Instant,
    first: Option<f64>,
    bytes: usize,
    expected: usize,
    real: bool,
    rx: mpsc::Receiver<Bytes>,
}
impl Output {
    fn event(&self, kind: &str) -> Value {
        json!({"type":kind,"response_id":self.id,"item_id":format!("out_{}",self.id),"output_index":0,"content_index":0})
    }
    fn done(&self, status: &str) -> Value {
        let samples = self.bytes / 2;
        let rtf = (samples > 0)
            .then(|| self.start.elapsed().as_secs_f64() * RATE as f64 / samples as f64);
        json!({"type":"response.done","response":{"id":self.id,"status":status,"usage":{"output_audio_samples":samples},"oxe":{"synthetic":!self.real,"ttfa_ms":self.first,"rtf":rtf}}})
    }
}

async fn session(socket: Socket, model: String, worker: Worker) -> Result<(), ()> {
    let mut events = Events { socket, seq: 0 };
    let config = json!({"model":model,"input_audio_format":"pcm16","output_audio_format":"pcm16","turn_detection":null,"voice":if worker.real{"fish"}else{"fixture"},"oxe_hints":hints(true,worker.full,worker.real)});
    events
        .send(json!({"type":"session.created","session":config}))
        .await?;
    let mut listener = audio_realtime::listener::Listener::default();
    let mut pcm = Vec::new();
    let mut committed: Option<String> = None;
    let mut active: Option<Output> = None;
    loop {
        let msg = tokio::select! {
            msg=events.socket.next()=>msg.ok_or(())?.map_err(|_|())?,
            chunk=async{active.as_mut().unwrap().rx.recv().await},if active.is_some()=>{
                let out=active.as_mut().unwrap();
                if let Some(data)=chunk {
                    let mut delta=out.event("response.audio.delta");
                    delta["delta"]=STANDARD.encode(&data).into();
                    events.send(delta).await?;
                    out.first.get_or_insert_with(||out.start.elapsed().as_secs_f64()*1000.);
                    out.bytes+=data.len();
                }else{
                    events.send(out.event("response.audio.done")).await?;
                    events.send(out.done(if (out.real && out.bytes>0)||out.bytes==out.expected{"completed"}else{"failed"})).await?;
                    active=None;
                }
                continue
            }
        };
        let v: Value = match msg {
            Message::Close(_) => {
                let _ = events.socket.flush().await;
                return Ok(());
            }
            Message::Ping(_) => {
                timeout(STALL, events.socket.flush())
                    .await
                    .map_err(|_| ())?
                    .map_err(|_| ())?;
                continue;
            }
            Message::Pong(_) => continue,
            Message::Text(s) => serde_json::from_str(&s).unwrap_or_default(),
            _ => Value::Null,
        };
        let err = match v["type"].as_str().unwrap_or("") {
            "session.update"
                if only(
                    &v["session"],
                    &[
                        "input_audio_format",
                        "output_audio_format",
                        "turn_detection",
                        "voice",
                        "model",
                    ],
                ) && v["session"]
                    .as_object()
                    .unwrap()
                    .iter()
                    .all(|(k, val)| config[k] == *val) =>
            {
                events
                    .send(json!({"type":"session.updated","session":config}))
                    .await?;
                continue;
            }
            "input_audio_buffer.append" if !worker.real => {
                if let Some(b) = v["audio"]
                    .as_str()
                    .and_then(|s| STANDARD.decode(s).ok())
                    .filter(|b| {
                        !b.is_empty()
                            && b.len() % 2 == 0
                            && pcm.len() + b.len() <= 2 * samples(MAX_FRAMES)
                    })
                {
                    listener.append(b.as_chunks::<2>().0, |_| {});
                    pcm.extend(b);
                    continue;
                }
                "invalid or oversized PCM"
            }
            "input_audio_buffer.clear" => {
                pcm.clear();
                listener.clear();
                events
                    .send(json!({"type":"input_audio_buffer.cleared"}))
                    .await?;
                continue;
            }
            "input_audio_buffer.commit" if committed.is_none() => match transcribe(&pcm) {
                Ok(text) if audio_realtime::validate(&text).is_ok() => {
                    pcm.clear();
                    let frames = listener.frames();
                    listener.clear();
                    let item = format!("in_{}", events.seq);
                    events
                        .send(json!({"type":"input_audio_buffer.committed","item_id":item,"oxe":{"mel_frames":frames,"ticks":frames/32}}))
                        .await?;
                    committed = Some(text);
                    continue;
                }
                _ => "expected complete fixture signal",
            },
            "response.create"
                if active.is_none()
                    && (v.get("response").is_none() || only(&v["response"], &["instructions"])) =>
            {
                let start = Instant::now();
                let input = if let Some(s) = v["response"].get("instructions") {
                    s.as_str().map(str::to_owned)
                } else {
                    committed.clone()
                };
                if let Some(text) = input.filter(|s| audio_realtime::validate(s).is_ok()) {
                    let id = format!("resp_{}", events.seq);
                    let out = Output {
                        id,
                        start,
                        first: None,
                        bytes: 0,
                        real: worker.real,
                        expected: 2 * samples(text.len()),
                        rx: match worker.generate(text.clone()) {
                            Some(rx) => rx,
                            None => {
                                events.send(json!({"type":"error","error":{"code":"busy","message":"previous response draining","event_id":v["event_id"]}})).await?;
                                continue;
                            }
                        },
                    };
                    if v["response"].get("instructions").is_none() {
                        committed = None;
                    }
                    events.send(json!({"type":"response.created","response":{"id":out.id,"status":"in_progress"}})).await?;
                    let mut transcript = out.event("response.audio_transcript.delta");
                    transcript["delta"] = text.clone().into();
                    events.send(transcript).await?;
                    let mut end = out.event("response.audio_transcript.done");
                    end["transcript"] = text.into();
                    events.send(end).await?;
                    active = Some(out);
                    continue;
                }
                "commit fixture PCM or provide response.instructions"
            }
            "response.cancel"
                if active
                    .as_ref()
                    .is_some_and(|a| v.get("response_id").is_none_or(|id| id == &a.id)) =>
            {
                let out = active.take().unwrap();
                events.send(out.done("cancelled")).await?;
                continue;
            }
            _ => "unsupported event, session option or invalid state",
        };
        events.send(json!({"type":"error","error":{"type":"invalid_request_error","code":"invalid_event","message":err,"event_id":v["event_id"]}})).await?;
    }
}
