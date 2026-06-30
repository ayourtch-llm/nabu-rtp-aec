//! rtp-aec — software echo filter for the Nabu voice loop.
//!
//! Sits between the Nabu mic and the ASR, tapping kokoro's TTS reference:
//!
//! ```text
//!   kokoro --reference-out → :ref_listen ─┐ (relayed on to the Nabu)
//!                                          ├─ Filter ─→ cleaned RTP → ASR
//!   Nabu mic RTP ────────── → :mic_listen ─┘
//! ```
//!
//! Both inputs are RTP/L16 (16 kHz mono, PT 11). The reference is relayed
//! byte-for-byte on to the device (so the Nabu still hears TTS) *and* decoded
//! as the far-end tap for the filter.

mod control;

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result};
use clap::Parser;
use tokio::net::{TcpListener, UdpSocket};
use tokio::sync::mpsc;

use control::Shared;
use rtp_aec::filter::{Config, Filter, Gate, Mode};
use rtp_aec::{capture, rtp};

#[derive(Parser, Debug)]
#[command(about = "Software AEC/echo-suppression filter for the Nabu voice loop (RTP/L16 in, RTP/L16 out).")]
struct Args {
    /// Where the Nabu sends its mic RTP (near end). Point the device's
    /// `setasr <this-host> 9999` here.
    #[arg(long, default_value = "0.0.0.0:9999")]
    mic_listen: SocketAddr,

    /// Where to send the cleaned RTP. Point `transcribe_live --udp-listen` here.
    #[arg(long, default_value = "127.0.0.1:9990")]
    asr_out: SocketAddr,

    /// Where kokoro sends its TTS reference RTP (far end). Point
    /// speak-server's `--reference-out <this-host>:9998` here.
    #[arg(long, default_value = "0.0.0.0:9998")]
    ref_listen: SocketAddr,

    /// Relay the reference on to the Nabu so it still plays TTS. Set to the
    /// device's `settts` port. Empty = don't relay (e.g. for offline tests).
    #[arg(long, default_value = "192.168.0.183:9998")]
    ref_relay: String,

    /// Tee the CLEANED mic to a second ASR (e.g. tag_live --mic-listen), in
    /// addition to --asr-out. Stamped with a clock SHARED with --ref-out2 (the
    /// frame arrival time), so a dual-stream tagger can align the two streams.
    #[arg(long)]
    asr_out2: Option<SocketAddr>,
    /// Tee the reference to a second ASR (e.g. tag_live --ref-listen), on the
    /// same shared clock as --asr-out2.
    #[arg(long)]
    ref_out2: Option<SocketAddr>,

    /// Filtering mode.
    #[arg(long, value_parser = parse_mode, default_value = "passthrough")]
    mode: Mode,

    /// Capture both decoded streams (timestamped) to this file for offline
    /// DSP development. Passthrough still runs, so the live loop is unaffected.
    #[arg(long)]
    capture: Option<PathBuf>,

    /// HTTP control surface (gate mic→ASR, query state). See control.rs.
    #[arg(long, default_value = "127.0.0.1:9988")]
    http_listen: SocketAddr,

    /// Initial mic→ASR forwarding state. Set false to capture without feeding
    /// the ASR/LLM (avoids the self-conversation interference).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    asr_forward: bool,

    /// Always-on circular recording of both streams, in seconds (0 = off).
    /// Dump a recent window anytime via `GET /dump?last=SECS&path=FILE`.
    #[arg(long, default_value_t = 900)]
    ring_secs: u64,

    /// Duck (attenuate) the TTS relayed to the Nabu to this gain while a
    /// barge-in is detected — less echo when you talk + audible "I heard you"
    /// feedback. 1.0 disables. The relay ramps smoothly to avoid clicks.
    #[arg(long, default_value_t = 0.35)]
    duck_gain: f32,
    /// Keep ducking this long (ms) after the last barge-in frame.
    #[arg(long, default_value_t = 600)]
    duck_hold_ms: u64,

    // --- suppressor (Mode::Suppress) tuning; see filter::Config ---
    /// Gate strategy: energy (loudness-based) or xcorr (envelope correlation).
    #[arg(long, value_parser = parse_gate, default_value = "xcorr")]
    gate: Gate,
    /// Bulk echo delay D (ms): the mic echo lags the reference by this.
    #[arg(long, default_value_t = 480)]
    delay_ms: u64,
    /// Echo window back of (t-D) (ms): reverb tail + D under-estimate.
    #[arg(long, default_value_t = 250)]
    tail_ms: u64,
    /// Echo window forward of (t-D) (ms): D over-estimate / jitter.
    #[arg(long, default_value_t = 120)]
    guard_ms: u64,
    /// Far-end "active" RMS threshold (energy gate).
    #[arg(long, default_value_t = 0.02)]
    ref_thresh: f32,
    /// Mic gain while gated (0.0 = full mute).
    #[arg(long, default_value_t = 0.0)]
    gain: f32,
    /// [energy gate] pass the mic when its RMS > ratio × echo estimate.
    /// 0 disables (pure gate).
    #[arg(long, default_value_t = 0.0)]
    dtd_ratio: f32,
    /// [xcorr gate] mic envelope correlation window (ms).
    #[arg(long, default_value_t = 200)]
    win_ms: u64,
    /// [xcorr gate] suppress when best envelope correlation exceeds this.
    #[arg(long, default_value_t = 0.6)]
    xcorr_thresh: f32,
    /// [xcorr gate] echo-return-loss double-talk margin: pass a correlated
    /// frame anyway when mic energy > margin × learned echo prediction
    /// (barge-in on top of echo). 0 disables.
    #[arg(long, default_value_t = 2.8)]
    dtd_margin: f32,
    /// [xcorr gate] softer margin to start ducking the TTS (≤ dtd_margin) so
    /// the echo drops early and the barge-in locks on faster.
    #[arg(long, default_value_t = 1.5)]
    duck_margin: f32,
    /// [xcorr gate] double-talk hangover (ms): hold the gate open this long
    /// after detecting near-end so a barge-in isn't chopped by brief echo dips.
    #[arg(long, default_value_t = 400)]
    dtd_hold_ms: u64,
}

fn parse_gate(s: &str) -> std::result::Result<Gate, String> {
    match s {
        "energy" => Ok(Gate::Energy),
        "xcorr" => Ok(Gate::Xcorr),
        other => Err(format!("unknown gate '{other}' (energy|xcorr)")),
    }
}

fn parse_mode(s: &str) -> std::result::Result<Mode, String> {
    match s {
        "passthrough" => Ok(Mode::Passthrough),
        "suppress" => Ok(Mode::Suppress),
        other => Err(format!("unknown mode '{other}' (passthrough|suppress)")),
    }
}

/// One decoded frame arriving at the processor, tagged by which stream and
/// stamped with its arrival time (µs since start) for capture/alignment.
enum Frame {
    Mic(u64, Vec<f32>),
    Ref(u64, Vec<f32>),
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();

    let mic_sock = UdpSocket::bind(args.mic_listen)
        .await
        .with_context(|| format!("binding mic-listen {}", args.mic_listen))?;
    let ref_sock = UdpSocket::bind(args.ref_listen)
        .await
        .with_context(|| format!("binding ref-listen {}", args.ref_listen))?;
    let out_sock = Arc::new(
        UdpSocket::bind("0.0.0.0:0")
            .await
            .context("binding output socket")?,
    );

    let ref_relay: Option<SocketAddr> = if args.ref_relay.trim().is_empty() {
        None
    } else {
        Some(
            args.ref_relay
                .parse()
                .with_context(|| format!("parsing ref-relay '{}'", args.ref_relay))?,
        )
    };

    eprintln!(
        "rtp-aec: mode={:?} mic-listen={} asr-out={} ref-listen={} ref-relay={} asr-forward={}",
        args.mode,
        args.mic_listen,
        args.asr_out,
        args.ref_listen,
        ref_relay.map(|a| a.to_string()).unwrap_or_else(|| "(none)".into()),
        args.asr_forward,
    );

    let shared = Shared::new(args.asr_forward, args.ring_secs);
    let http = TcpListener::bind(args.http_listen)
        .await
        .with_context(|| format!("binding http-listen {}", args.http_listen))?;
    eprintln!("http control on http://{}/", args.http_listen);
    tokio::spawn(control::serve(http, shared.clone()));

    let (tx, mut rx) = mpsc::channel::<Frame>(256);
    let start = Instant::now();

    // Mic receiver: parse → forward decoded frame to the processor.
    let mic_tx = tx.clone();
    tokio::spawn(async move {
        let mut buf = vec![0u8; 65_536];
        let mut samples = Vec::with_capacity(rtp::PACKET_SAMPLES);
        loop {
            let n = match mic_sock.recv(&mut buf).await {
                Ok(n) => n,
                Err(e) => {
                    eprintln!("mic recv error: {e}");
                    continue;
                }
            };
            let t = start.elapsed().as_micros() as u64;
            if rtp::parse_l16(&buf[..n], &mut samples).is_none() {
                eprintln!("mic: dropping non-RTP datagram ({n} bytes)");
                continue;
            }
            if mic_tx.send(Frame::Mic(t, samples.clone())).await.is_err() {
                break;
            }
        }
    });

    // Reference receiver: relay to the Nabu *first* (lowest latency on the TTS
    // audio path) — ducking the volume (smooth per-sample ramp) while a
    // barge-in is detected — then decode the far-end tap for the filter.
    let ref_tx = tx.clone();
    let relay_sock = out_sock.clone();
    let ref_start = start;
    let shared_relay = shared.clone();
    let duck_gain = args.duck_gain;
    tokio::spawn(async move {
        let mut buf = vec![0u8; 65_536];
        let mut samples = Vec::with_capacity(rtp::PACKET_SAMPLES);
        let mut scaled = Vec::with_capacity(rtp::HEADER_BYTES + rtp::PACKET_SAMPLES * 2);
        let mut cur_gain = 1.0f32;
        loop {
            let n = match ref_sock.recv(&mut buf).await {
                Ok(n) => n,
                Err(e) => {
                    eprintln!("ref recv error: {e}");
                    continue;
                }
            };
            let t = ref_start.elapsed().as_micros() as u64;
            if let Some(dst) = ref_relay {
                let ducking = duck_gain < 0.999
                    && (t / 1000) < shared_relay.duck_until_ms.load(Ordering::Relaxed);
                let target = if ducking { duck_gain } else { 1.0 };
                let at_unity = (cur_gain - 1.0).abs() < 1e-4 && (target - 1.0).abs() < 1e-4;
                let send_buf: &[u8] = if at_unity || n < rtp::HEADER_BYTES + 2 || buf[0] != 0x80 {
                    &buf[..n] // full volume (or non-standard header) → verbatim
                } else {
                    // Scale the L16 payload, ramping cur_gain→target across the
                    // packet so volume changes glide (no click). Header (incl.
                    // seq/ts/ssrc) preserved so the device JB treats it as the
                    // same stream.
                    scaled.clear();
                    scaled.extend_from_slice(&buf[..n]);
                    let nsamp = (n - rtp::HEADER_BYTES) / 2;
                    for i in 0..nsamp {
                        let frac = if nsamp > 1 { i as f32 / (nsamp - 1) as f32 } else { 1.0 };
                        let g = cur_gain + (target - cur_gain) * frac;
                        let off = rtp::HEADER_BYTES + i * 2;
                        let s = i16::from_be_bytes([scaled[off], scaled[off + 1]]) as f32;
                        let v = (s * g).clamp(-32768.0, 32767.0) as i16;
                        scaled[off..off + 2].copy_from_slice(&v.to_be_bytes());
                    }
                    cur_gain = target;
                    &scaled[..n]
                };
                if let Err(e) = relay_sock.send_to(send_buf, dst).await {
                    eprintln!("ref relay error: {e}");
                }
            }
            if rtp::parse_l16(&buf[..n], &mut samples).is_none() {
                continue; // not audio; already relayed verbatim
            }
            if ref_tx.send(Frame::Ref(t, samples.clone())).await.is_err() {
                break;
            }
        }
    });
    drop(tx);

    // Processor: owns the filter, emits cleaned RTP to the ASR.
    let cfg = Config {
        gate: args.gate,
        delay_ms: args.delay_ms,
        tail_ms: args.tail_ms,
        guard_ms: args.guard_ms,
        ref_thresh: args.ref_thresh,
        gain: args.gain,
        dtd_ratio: args.dtd_ratio,
        win_ms: args.win_ms,
        xcorr_thresh: args.xcorr_thresh,
        dtd_margin: args.dtd_margin,
        duck_margin: args.duck_margin,
        dtd_hold_ms: args.dtd_hold_ms,
    };
    let mut filt = Filter::with_config(args.mode, cfg);
    let mut sender = rtp::Sender::new(rtp::ssrc(*b"ACLN"));
    // Tee senders for the dual-stream tagger. Both stamp packets with the frame
    // ARRIVAL time (µs→samples), a clock shared between the two streams so the
    // tagger can match echo to reference across the ~delay.
    let mut mic2_sender = rtp::Sender::new(rtp::ssrc(*b"TAGM"));
    let mut ref2_sender = rtp::Sender::new(rtp::ssrc(*b"TAGR"));
    let ts_of = |t_us: u64| -> u32 { (t_us as u128 * 16 / 1000) as u32 };
    let mut cap = match &args.capture {
        Some(p) => {
            let w = capture::Writer::create(p)
                .with_context(|| format!("creating capture file {}", p.display()))?;
            eprintln!("capturing both streams to {}", p.display());
            Some(w)
        }
        None => None,
    };
    let mut tick = tokio::time::interval(std::time::Duration::from_secs(5));
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    loop {
        tokio::select! {
            maybe = rx.recv() => {
                let Some(frame) = maybe else { break };
                match frame {
                    Frame::Ref(t, s) => {
                        if let Some(w) = cap.as_mut() {
                            let _ = w.record(capture::TAG_REF, t, &s);
                        }
                        shared.ring.lock().expect("ring poisoned").push(capture::TAG_REF, t, &s);
                        filt.push_reference(t / 1000, &s);
                        shared.ref_frames.fetch_add(1, Ordering::Relaxed);
                        if let Some(dst) = args.ref_out2 {
                            let pkt = ref2_sender.build_at(&s, ts_of(t));
                            let _ = out_sock.send_to(pkt, dst).await;
                        }
                    }
                    Frame::Mic(t, s) => {
                        if let Some(w) = cap.as_mut() {
                            let _ = w.record(capture::TAG_MIC, t, &s);
                        }
                        shared.ring.lock().expect("ring poisoned").push(capture::TAG_MIC, t, &s);
                        let out = filt.process_mic(t / 1000, &s);
                        if filt.last_bargein() {
                            shared
                                .duck_until_ms
                                .store(t / 1000 + args.duck_hold_ms, Ordering::Relaxed);
                        }
                        shared.mic_frames.fetch_add(1, Ordering::Relaxed);
                        if let Some(dst) = args.asr_out2 {
                            // RAW mic (with residual echo) — tag_live does its own
                            // echo removal via tagging, so it must see the echo.
                            let pkt = mic2_sender.build_at(&s, ts_of(t));
                            let _ = out_sock.send_to(pkt, dst).await;
                        }
                        if shared.asr_forward.load(Ordering::Relaxed) {
                            let pkt = sender.build(&out);
                            if let Err(e) = out_sock.send_to(pkt, args.asr_out).await {
                                eprintln!("asr-out send error: {e}");
                            }
                        } else {
                            shared.withheld.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            }
            _ = tick.tick() => {
                let (mic, refs, gated) = filt.stats();
                let gate = shared.asr_forward.load(Ordering::Relaxed);
                eprintln!("stats: mic_frames={mic} ref_frames={refs} gated={gated} asr_forward={gate}");
                shared.gated_frames.store(gated, Ordering::Relaxed);
                if let Some(w) = cap.as_mut() {
                    let _ = w.flush();
                }
            }
        }
    }

    if let Some(w) = cap.as_mut() {
        let _ = w.flush();
    }
    Ok(())
}
