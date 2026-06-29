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

use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

use crate::capture;

/// Always-on circular buffer of both decoded streams (same record format as
/// `--capture`), so a recent window can be dumped retroactively for debugging
/// ("grab the last 2 minutes") and fed straight into analyze/replay.
pub struct Ring {
    secs: u64,
    recs: VecDeque<(u8, u64, Vec<f32>)>, // (tag, t_us, samples)
}

impl Ring {
    fn new(secs: u64) -> Self {
        Self {
            secs,
            recs: VecDeque::new(),
        }
    }

    pub fn push(&mut self, tag: u8, t_us: u64, samples: &[f32]) {
        if self.secs == 0 {
            return;
        }
        self.recs.push_back((tag, t_us, samples.to_vec()));
        let horizon = self.secs * 1_000_000;
        while let Some((_, t, _)) = self.recs.front() {
            if t_us.saturating_sub(*t) > horizon {
                self.recs.pop_front();
            } else {
                break;
            }
        }
    }

    /// Write the buffered records (optionally only the last `last_secs`) to a
    /// capture file. Returns (records, duration_ms).
    fn dump(&self, path: &Path, last_secs: Option<u64>) -> std::io::Result<(usize, u64)> {
        let mut w = capture::Writer::create(path)?;
        let cutoff = match (last_secs, self.recs.back()) {
            (Some(s), Some((_, newest, _))) => newest.saturating_sub(s * 1_000_000),
            _ => 0,
        };
        let (mut count, mut first, mut last) = (0usize, None, 0u64);
        for (tag, t, samples) in &self.recs {
            if *t < cutoff {
                continue;
            }
            w.record(*tag, *t, samples)?;
            count += 1;
            first.get_or_insert(*t);
            last = *t;
        }
        w.flush()?;
        Ok((count, first.map(|f| (last - f) / 1000).unwrap_or(0)))
    }
}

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
    /// Duck the relayed TTS until this wall-clock ms (0 = full volume). Set by
    /// the gate on near-end/barge-in detection; read by the reference relay.
    pub duck_until_ms: AtomicU64,
    /// Always-on circular recording of both streams.
    pub ring: Mutex<Ring>,
}

impl Shared {
    pub fn new(asr_forward: bool, ring_secs: u64) -> Arc<Self> {
        Arc::new(Self {
            asr_forward: AtomicBool::new(asr_forward),
            mic_frames: AtomicU64::new(0),
            ref_frames: AtomicU64::new(0),
            gated_frames: AtomicU64::new(0),
            withheld: AtomicU64::new(0),
            duck_until_ms: AtomicU64::new(0),
            ring: Mutex::new(Ring::new(ring_secs)),
        })
    }

    fn state_json(&self) -> String {
        let (ring_recs, ring_ms) = {
            let r = self.ring.lock().expect("ring poisoned");
            let span = match (r.recs.front(), r.recs.back()) {
                (Some((_, a, _)), Some((_, b, _))) => (b - a) / 1000,
                _ => 0,
            };
            (r.recs.len(), span)
        };
        format!(
            "{{\"asr_forward\":{},\"mic_frames\":{},\"ref_frames\":{},\"gated_frames\":{},\"withheld\":{},\"ring_records\":{},\"ring_ms\":{}}}\n",
            self.asr_forward.load(Ordering::Relaxed),
            self.mic_frames.load(Ordering::Relaxed),
            self.ref_frames.load(Ordering::Relaxed),
            self.gated_frames.load(Ordering::Relaxed),
            self.withheld.load(Ordering::Relaxed),
            ring_recs,
            ring_ms,
        )
    }
}

/// Parse a `?k=v&k2=v2` query string into key/value lookups.
fn query_get<'a>(target: &'a str, key: &str) -> Option<&'a str> {
    let q = target.split_once('?')?.1;
    q.split('&').find_map(|kv| {
        let (k, v) = kv.split_once('=')?;
        if k == key { Some(v) } else { None }
    })
}

const HELP: &str = "rtp-aec control\n\
  GET /state                     JSON state + ring fill\n\
  GET /asr/on                    forward mic->ASR\n\
  GET /asr/off                   stop forwarding mic->ASR (capture without feeding the LLM)\n\
  GET /asr                       toggle\n\
  GET /dump?path=F&last=SECS     write recent ring window to a capture file (default all, /tmp/rtp-aec-dump.bin)\n";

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
            let target = head
                .lines()
                .next()
                .and_then(|l| l.split_whitespace().nth(1))
                .unwrap_or("/");
            // Route on the path; keep `target` (with query) for /dump.
            let path = target.split('?').next().unwrap_or("/");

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
                "/dump" => {
                    let path = query_get(target, "path").unwrap_or("/tmp/rtp-aec-dump.bin");
                    let last = query_get(target, "last").and_then(|s| s.parse::<u64>().ok());
                    let res = shared
                        .ring
                        .lock()
                        .expect("ring poisoned")
                        .dump(Path::new(path), last);
                    match res {
                        Ok((recs, ms)) => (
                            "200 OK",
                            format!(
                                "{{\"dumped\":\"{path}\",\"records\":{recs},\"duration_ms\":{ms}}}\n"
                            ),
                        ),
                        Err(e) => ("500 Internal Server Error", format!("dump failed: {e}\n")),
                    }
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
