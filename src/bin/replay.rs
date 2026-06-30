//! Replay a capture as live RTP/L16, real-time paced by the recorded arrival
//! timestamps. Lets us reproduce exactly what the streaming ASR saw — feed the
//! mic stream into a `transcribe_live` and watch the garbled echo fragments —
//! and, with both streams, drive `rtp-aec` itself for an offline closed loop.
//!
//! Usage:
//!   replay <capture.bin> [--mic-out HOST:PORT] [--ref-out HOST:PORT] [--speed S]
//!
//! Mic frames go out SSRC "NAMI" (like the Nabu), reference SSRC "NABU" (like
//! kokoro), matching the live senders so downstreams treat them identically.

use std::net::{SocketAddr, UdpSocket};
use std::path::PathBuf;
use std::thread;
use std::time::{Duration, Instant};

use rtp_aec::capture::{self, TAG_MIC, TAG_REF};
use rtp_aec::rtp::{self, ssrc};

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let path: PathBuf = args
        .next()
        .map(PathBuf::from)
        .ok_or_else(|| anyhow::anyhow!("usage: replay <capture.bin> [--mic-out H:P] [--ref-out H:P] [--speed S]"))?;
    let mut mic_out: Option<SocketAddr> = None;
    let mut ref_out: Option<SocketAddr> = None;
    let mut speed = 1.0f64;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--mic-out" => mic_out = Some(args.next().unwrap().parse()?),
            "--ref-out" => ref_out = Some(args.next().unwrap().parse()?),
            "--speed" => speed = args.next().unwrap().parse()?,
            other => anyhow::bail!("unknown arg {other}"),
        }
    }

    let recs = capture::read_all(&path)?;
    let sock = UdpSocket::bind("0.0.0.0:0")?;
    let mut mic_send = rtp::Sender::new(ssrc(*b"NAMI"));
    let mut ref_send = rtp::Sender::new(ssrc(*b"NABU"));

    eprintln!(
        "replay: {} records, speed {speed}x, mic-out={:?} ref-out={:?}",
        recs.len(),
        mic_out,
        ref_out
    );

    // Rebase to the first record's timestamp — a /dump window starts mid-stream
    // (large t_us), so absolute pacing would wait minutes before the 1st packet.
    let t0 = recs.first().map(|r| r.t_us).unwrap_or(0);

    let start = Instant::now();
    let mut sent_mic = 0u64;
    let mut sent_ref = 0u64;
    for r in &recs {
        // Pace to the recorded arrival time (rebased, scaled by speed).
        let target = Duration::from_micros(((r.t_us.saturating_sub(t0)) as f64 / speed) as u64);
        let elapsed = start.elapsed();
        if target > elapsed {
            thread::sleep(target - elapsed);
        }
        // RTP timestamp = true sample-clock position (rebased t_us × 16 kHz), so
        // it reflects silence gaps and BOTH streams share one origin — letting a
        // downstream assign a processing-lag-immune, cross-comparable time to each
        // decoded word.
        let ts = ((r.t_us.saturating_sub(t0)) as u128 * 16_000 / 1_000_000) as u32;
        match r.tag {
            TAG_MIC => {
                if let Some(dst) = mic_out {
                    let pkt = mic_send.build_at(&r.samples, ts);
                    let _ = sock.send_to(pkt, dst);
                    sent_mic += 1;
                }
            }
            TAG_REF => {
                if let Some(dst) = ref_out {
                    let pkt = ref_send.build_at(&r.samples, ts);
                    let _ = sock.send_to(pkt, dst);
                    sent_ref += 1;
                }
            }
            _ => {}
        }
    }
    eprintln!("replay done: sent {sent_mic} mic, {sent_ref} ref packets");
    Ok(())
}
