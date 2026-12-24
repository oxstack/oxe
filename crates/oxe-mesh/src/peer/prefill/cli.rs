// SPDX-License-Identifier: MIT
use crate::{
    peer::*,
    real::{self, ModelStage},
    wire::{LayerShardBackend, ALPN},
    Result,
};
use iroh::{endpoint::presets, Endpoint, EndpointAddr, EndpointId, RelayMode, SecretKey};
use std::{
    net::{SocketAddr, TcpListener},
    path::Path,
    time::Duration,
};
use tokio::runtime::Runtime;
/// A single session per connection. A dropped link invalidates every
/// tentative row, including a previously successful hop in a failed chain.
pub struct Shard {
    pub stage: ModelStage,
    pub tag: crate::fleet::Tag,
    pub format: Option<Format>,
}
impl Worker for Shard {
    fn end_session(&mut self) {
        // The next authenticated request must also pass rewind before use.
        if self.stage.rewind(0).is_err() {
            eprintln!("mesh shard failed to reset");
        }
    }
    fn prefill_v2(&mut self, tag: crate::fleet::Tag, c: prefill::Chunk) -> Result<Vec<f32>> {
        let s = c.shape;
        if self.format.is_some()
            || tag != self.tag
            || s.position != self.stage.pos() as u64
            || s.width as usize != self.stage.hidden_width()
            || self.stage.memory().layers != (s.start as usize..s.end as usize)
        {
            return Err("prefill identity, layer range or position mismatch".into());
        }
        self.stage.hidden(c.values)
    }
    fn on_authenticated(&mut self) -> Result<()> {
        self.stage.rewind(0)
    }

    fn forward(&mut self, tag: crate::fleet::Tag, q: &HiddenSlab) -> Result<TensorSlab> {
        let range = self.stage.memory().layers;
        if self.tag != tag
            || self.format != Some(q.hidden.format)
            || range != (q.start as usize..q.end as usize)
            || q.position != self.stage.pos() as u64
            || q.hidden.words.len() != self.stage.hidden_width()
        {
            return Err("pipeline identity, range, width or position mismatch".into());
        }
        let y = self.stage.hidden(q.hidden.values().collect())?;
        Ok(pack(q.hidden.format, y))
    }
}
pub fn pipeline_tag(args: &[String]) -> Result<(crate::fleet::Tag, Option<Format>)> {
    use crate::fleet::{BackendIdentity, Tag};
    let get = |key: &str| {
        args.windows(2)
            .find(|a| a[0] == key)
            .map(|a| a[1].as_str())
            .ok_or_else(|| format!("missing {key}"))
    };
    let tag = Tag {
        session: get("--session")?.parse()?,
        epoch: get("--epoch")?.parse()?,
        identity: BackendIdentity {
            backend: get("--backend")?.parse()?,
            kv_layout: get("--kv-layout")?.parse()?,
            arithmetic: get("--arithmetic")?.parse()?,
        },
        fast_taint_pos: get("--taint")?.parse()?,
    };
    let precision = match get("--precision")? {
        "fp16" => Some(Format::Fp16),
        "bf16" => Some(Format::Bf16),
        "a8" => None,
        _ => return Err("invalid precision".into()),
    };
    Ok((tag, precision))
}

pub fn pack(format: Format, values: Vec<f32>) -> TensorSlab {
    let words = values
        .into_iter()
        .map(|v| match format {
            Format::Fp16 => half::f16::from_f32(v).to_bits(),
            Format::Bf16 => half::bf16::from_f32(v).to_bits(),
        })
        .collect();
    TensorSlab { format, words }
}

fn arg<'a>(args: &'a [String], name: &str) -> Result<&'a str> {
    args.windows(2)
        .find(|v| v[0] == name)
        .map(|v| v[1].as_str())
        .ok_or_else(|| format!("missing {name}").into())
}
pub fn quic_requested(args: &[String]) -> Result<bool> {
    let mode = if args.iter().any(|s| s == "--transport") {
        arg(args, "--transport")?.to_owned()
    } else {
        std::env::var("OXE_MESH_TRANSPORT").unwrap_or_else(|_| "tcp".into())
    };
    match mode.as_str() {
        "tcp" => Ok(false),
        "quic" => Ok(true),
        _ => Err("expected tcp or quic".into()),
    }
}
async fn endpoint(args: &[String], addr: SocketAddr) -> Result<Endpoint> {
    use std::io::Read;
    let mut key = [0; 32];
    let mut file = std::fs::File::open(arg(args, "--key")?)?;
    file.read_exact(&mut key)?;
    if file.read(&mut [0])? != 0 {
        return Err("expected 32-byte endpoint key".into());
    }
    Ok(Endpoint::builder(presets::Minimal)
        .secret_key(SecretKey::from_bytes(&key))
        .relay_mode(RelayMode::Disabled)
        .clear_ip_transports()
        .bind_addr(addr)?
        .alpns(vec![ALPN.to_vec()])
        .bind()
        .await?)
}
pub struct Links {
    pub stream: prefill::Stream,
    _driver: Option<(Endpoint, Runtime)>,
}
pub fn connect(args: &[String], peers: &str, cuts: &[u32], secret: &[u8]) -> Result<Links> {
    let deadline = Duration::from_secs(10);
    if !quic_requested(args)? {
        let addrs = peers
            .split(',')
            .map(str::parse)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        return Ok(Links {
            stream: prefill::Stream::connect(&addrs, cuts, secret, deadline)?,
            _driver: None,
        });
    }
    let runtime = Runtime::new()?;
    let (stream, ep) = runtime.block_on(async {
        let ep = endpoint(args, arg(args, "--bind").unwrap_or("0.0.0.0:0").parse()?).await?;
        let mut links = vec![];
        for peer in peers.split(',') {
            let (pin, addr) = peer.split_once('@').ok_or("expected endpoint ID@address")?;
            let pin: EndpointId = pin.parse()?;
            let addr = EndpointAddr::new(pin).with_ip_addr(addr.parse()?);
            if links.len() >= 8 {
                return Err("too many peers".into());
            }
            links.push((
                tokio::time::timeout(deadline, ep.connect(addr, ALPN)).await??,
                pin,
            ));
        }
        Ok::<_, Box<dyn std::error::Error + Send + Sync>>((
            prefill::Stream::quic(links, cuts, secret).await?,
            ep,
        ))
    })?;
    Ok(Links {
        stream,
        _driver: Some((ep, runtime)),
    })
}
pub fn worker(args: &[String]) -> Result<()> {
    let arg = |key: &str| arg(args, key);
    let secret = std::env::var("OXE_MESH_SECRET")?;
    if secret.is_empty() {
        return Err("mesh secret required".into());
    }
    let addr: SocketAddr = arg("--listen")?.parse()?;
    let (start, end) = arg("--layers")?
        .split_once("..")
        .ok_or("expected START..END")?;
    let range = start.parse::<usize>()?..end.parse::<usize>()?;
    let path = Path::new(arg("--model")?);
    if range.start == 0 || range.is_empty() || range.end >= real::layer_count(path)? {
        return Err("expected interior layers".into());
    }
    let (tag, format) = pipeline_tag(args)?;
    let stage = ModelStage::open(path, range, false)?;
    if !stage.single_pass() {
        return Err("looped stage unsupported".into());
    }

    let mut shard = Shard { stage, tag, format };
    if !quic_requested(args)? {
        for socket in TcpListener::bind(addr)?.incoming() {
            if let Err(e) = serve(socket?, secret.as_bytes(), &mut shard) {
                eprintln!("mesh session ended ({e})")
            }
        }
        return Ok(());
    }
    if format.is_some() {
        return Err("QUIC requires A8".into());
    }
    let pin: EndpointId = arg("--pin")?.parse()?;
    Runtime::new()?.block_on(async {
        let ep = endpoint(args, addr).await?;
        while let Some(incoming) = ep.accept().await {
            if let Ok(Ok(conn)) = tokio::time::timeout(Duration::from_secs(10), incoming).await {
                if let Err(e) =
                    prefill::quic::serve(conn, pin, secret.as_bytes(), tag, &mut shard).await
                {
                    eprintln!("mesh session ended ({e})")
                }
            }
        }
        Ok(())
    })
}
