//! Tiny HTTP control surface (hand-rolled HTTP/1.1, no framework).
//!
//! Lets us gate the mic→ASR forward at runtime — so a capture run records both
//! streams (and still runs the filter) WITHOUT feeding the ASR/LLM, avoiding
//! the self-conversation interference — and query the live state.
//!
//! Endpoints (GET or POST both accepted, for easy `curl`/browser use):
//!   /            → help + current state
//!   /state       → JSON state (also /stats)
//!   /asr/on      → start forwarding mic→ASR, return state
//!   /asr/off     → stop forwarding mic→ASR, return state
//!   /asr         → toggle, return state

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// Shared live state between the processor and the HTTP server.
pub struct Shared {
    /// Forward cleaned mic frames to the ASR? When false, frames are still
    /// received, captured, and filtered — just not sent on (a software gate).
    pub asr_forward: AtomicBool,
    pub mic_frames: AtomicU64,
    pub ref_frames: AtomicU64,
    pub gated_frames: AtomicU64,
    /// Mic frames withheld from the ASR because the gate was closed.
    pub withheld: AtomicU64,
}

impl Shared {
    pub fn new(asr_forward: bool) -> Arc<Self> {
        Arc::new(Self {
            asr_forward: AtomicBool::new(asr_forward),
            mic_frames: AtomicU64::new(0),
            ref_frames: AtomicU64::new(0),
            gated_frames: AtomicU64::new(0),
            withheld: AtomicU64::new(0),
        })
    }

    fn state_json(&self) -> String {
        format!(
            "{{\"asr_forward\":{},\"mic_frames\":{},\"ref_frames\":{},\"gated_frames\":{},\"withheld\":{}}}\n",
            self.asr_forward.load(Ordering::Relaxed),
            self.mic_frames.load(Ordering::Relaxed),
            self.ref_frames.load(Ordering::Relaxed),
            self.gated_frames.load(Ordering::Relaxed),
            self.withheld.load(Ordering::Relaxed),
        )
    }
}

const HELP: &str = "rtp-aec control\n\
  GET /state          JSON state (alias /stats)\n\
  GET /asr/on         forward mic->ASR\n\
  GET /asr/off        stop forwarding mic->ASR (capture without feeding the LLM)\n\
  GET /asr            toggle\n";

pub async fn serve(listener: TcpListener, shared: Arc<Shared>) {
    loop {
        let (mut sock, _peer) = match listener.accept().await {
            Ok(p) => p,
            Err(e) => {
                eprintln!("http accept error: {e}");
                continue;
            }
        };
        let shared = shared.clone();
        tokio::spawn(async move {
            // Read just the request head (we ignore any body).
            let mut buf = [0u8; 2048];
            let n = match sock.read(&mut buf).await {
                Ok(0) | Err(_) => return,
                Ok(n) => n,
            };
            let head = String::from_utf8_lossy(&buf[..n]);
            let path = head
                .lines()
                .next()
                .and_then(|l| l.split_whitespace().nth(1))
                .unwrap_or("/");
            // Strip any query string.
            let path = path.split('?').next().unwrap_or("/");

            let (status, body) = match path {
                "/state" | "/stats" => ("200 OK", shared.state_json()),
                "/asr/on" => {
                    shared.asr_forward.store(true, Ordering::Relaxed);
                    ("200 OK", shared.state_json())
                }
                "/asr/off" => {
                    shared.asr_forward.store(false, Ordering::Relaxed);
                    ("200 OK", shared.state_json())
                }
                "/asr" => {
                    let prev = shared.asr_forward.fetch_xor(true, Ordering::Relaxed);
                    let _ = prev;
                    ("200 OK", shared.state_json())
                }
                "/" => ("200 OK", HELP.to_string()),
                _ => ("404 Not Found", "not found\n".to_string()),
            };

            let resp = format!(
                "HTTP/1.1 {status}\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = sock.write_all(resp.as_bytes()).await;
            let _ = sock.shutdown().await;
        });
    }
}
