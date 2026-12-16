//! Two-machine smoke test. Start "driver", then "worker DRIVER_ID" on the second node.
//! Pass --relay-url https://... after either command to override the n0 relay set.
use iroh::{EndpointAddr, EndpointId};
use oxe_mesh::{
    codec::Codec,
    coordinator::{Link, Mesh},
    stage::{winner, V},
    wire::{self, Network},
    Result,
};
use std::time::Duration;
#[tokio::main]
async fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let driver = match args.next().as_deref() {
        Some("driver") => None,
        Some("worker") => Some(
            args.next()
                .ok_or("missing driver ID")?
                .parse::<EndpointId>()?,
        ),
        _ => return Err("expected driver or worker".into()),
    };
    let mode = match args.next().as_deref() {
        None => Network::N0,
        Some("--relay-url") => Network::Relay(args.next().ok_or("missing URL")?),
        _ => return Err("unexpected option".into()),
    };
    let ep = wire::endpoint(&mode).await?;
    tokio::time::timeout(Duration::from_secs(30), ep.online()).await?;
    eprintln!("Endpoint ID {}", ep.id());
    if let Some(peer) = driver {
        wire::serve(&ep, peer, 3..6).await?;
    } else {
        eprintln!("Enter the trusted worker ID");
        let mut line = String::new();
        std::io::stdin().read_line(&mut line)?;
        let worker = EndpointAddr::new(line.trim().parse()?);
        let mut mesh = Mesh::connect(&ep, &[worker], Codec::Fp32Raw, Link::default(), 1, 1).await?;
        let logits = mesh.prefill(&[1, 2, 3, 1, 2], 2).await?;
        let mut seed = winner(&logits[4 * V..]);
        for _ in 0..8 {
            let burst = mesh.adaptive(seed).await?;
            println!("{:?}", burst.emitted);
            seed = *burst.emitted.last().unwrap();
        }
        mesh.cancel().await?;
    }
    ep.close().await;
    Ok(())
}
