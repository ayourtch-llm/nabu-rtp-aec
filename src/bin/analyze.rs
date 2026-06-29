//! Offline analysis of a capture: reconstruct both streams on a common
//! wall-clock timeline, report levels, and estimate the bulk echo delay D
//! (how much the mic echo lags the reference) by short-time-energy
//! cross-correlation — robust to the post-XMOS nonlinearity because the echo
//! *envelope* still tracks the reference even when the waveform doesn't.
//!
//! Usage: analyze <capture.bin> [--wav-prefix /tmp/cap]

use std::path::PathBuf;

use rtp_aec::capture::{self, TAG_MIC, TAG_REF};

const SR: usize = 16_000;
/// Short-time-energy bin: 5 ms.
const BIN: usize = SR / 200;
/// Search the echo delay up to ~1.2 s.
const MAX_LAG_MS: usize = 1200;

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let path: PathBuf = args
        .next()
        .map(PathBuf::from)
        .ok_or_else(|| anyhow::anyhow!("usage: analyze <capture.bin> [--wav-prefix PFX]"))?;
    let mut wav_prefix: Option<String> = None;
    while let Some(a) = args.next() {
        if a == "--wav-prefix" {
            wav_prefix = args.next();
        }
    }

    let recs = capture::read_all(&path)?;
    let (mic, rfr) = reconstruct(&recs);
    let dur = mic.len() as f64 / SR as f64;
    println!("capture: {} records, {:.1}s timeline", recs.len(), dur);
    println!(
        "mic: rms={:.4} ({:.1} dBFS), active {:.1}%",
        rms(&mic),
        dbfs(rms(&mic)),
        active_pct(&mic)
    );
    println!(
        "ref: rms={:.4} ({:.1} dBFS), active {:.1}%",
        rms(&rfr),
        dbfs(rms(&rfr)),
        active_pct(&rfr)
    );

    // Short-time energy envelopes.
    let env_mic = envelope(&mic);
    let env_ref = envelope(&rfr);
    let max_lag_bins = (MAX_LAG_MS * SR / 1000) / BIN;
    let (best_lag, peak, curve) = xcorr_delay(&env_ref, &env_mic, max_lag_bins);
    let best_ms = best_lag * BIN * 1000 / SR;
    println!(
        "\nestimated echo delay D ≈ {} ms (normalized peak {:.3})",
        best_ms, peak
    );
    // Show the correlation neighbourhood so we can sanity-check the peak.
    println!("xcorr around the peak (ms: score):");
    let lo = best_lag.saturating_sub(6);
    for l in lo..(best_lag + 7).min(curve.len()) {
        let ms = l * BIN * 1000 / SR;
        let marker = if l == best_lag { "  <<" } else { "" };
        println!("  {:>5}: {:.3}{}", ms, curve[l], marker);
    }

    if let Some(pfx) = wav_prefix {
        write_wav(&format!("{pfx}_mic.wav"), &mic)?;
        write_wav(&format!("{pfx}_ref.wav"), &rfr)?;
        println!("\nwrote {pfx}_mic.wav and {pfx}_ref.wav");
    }
    Ok(())
}

/// Place each frame on a common 16 kHz grid by its arrival timestamp; mic and
/// reference share the same t_us origin so they're aligned to one wall clock.
fn reconstruct(recs: &[capture::Record]) -> (Vec<f32>, Vec<f32>) {
    // Rebase to the earliest timestamp (a /dump window starts mid-stream).
    let t0 = recs.iter().map(|r| r.t_us).min().unwrap_or(0);
    let mut max_idx = 0usize;
    for r in recs {
        let idx = ((r.t_us - t0) as u128 * SR as u128 / 1_000_000) as usize;
        max_idx = max_idx.max(idx + r.samples.len());
    }
    let mut mic = vec![0f32; max_idx];
    let mut rfr = vec![0f32; max_idx];
    for r in recs {
        let idx = ((r.t_us - t0) as u128 * SR as u128 / 1_000_000) as usize;
        let dst = match r.tag {
            TAG_MIC => &mut mic,
            TAG_REF => &mut rfr,
            _ => continue,
        };
        for (k, &s) in r.samples.iter().enumerate() {
            if idx + k < dst.len() {
                dst[idx + k] = s;
            }
        }
    }
    (mic, rfr)
}

fn envelope(x: &[f32]) -> Vec<f32> {
    let n = x.len() / BIN;
    let mut e = Vec::with_capacity(n);
    for b in 0..n {
        let mut acc = 0f64;
        for &s in &x[b * BIN..(b + 1) * BIN] {
            acc += (s as f64) * (s as f64);
        }
        e.push((acc / BIN as f64).sqrt() as f32);
    }
    e
}

/// Normalized cross-correlation of two envelopes over lags `0..=max_lag`;
/// `mic[i+lag]` vs `ref[i]`. Returns (best_lag, peak_score, full_curve).
fn xcorr_delay(env_ref: &[f32], env_mic: &[f32], max_lag: usize) -> (usize, f32, Vec<f32>) {
    // Zero-mean the envelopes so silence doesn't bias the correlation.
    let mr = mean(env_ref);
    let mm = mean(env_mic);
    let r: Vec<f32> = env_ref.iter().map(|v| v - mr).collect();
    let m: Vec<f32> = env_mic.iter().map(|v| v - mm).collect();
    let norm_r = (r.iter().map(|v| v * v).sum::<f32>()).sqrt().max(1e-9);

    let mut curve = vec![0f32; max_lag + 1];
    let mut best = (0usize, f32::MIN);
    for lag in 0..=max_lag {
        let mut dot = 0f32;
        let mut nm = 0f32;
        let n = r.len().min(m.len().saturating_sub(lag));
        for i in 0..n {
            dot += r[i] * m[i + lag];
            nm += m[i + lag] * m[i + lag];
        }
        let score = dot / (norm_r * nm.sqrt().max(1e-9));
        curve[lag] = score;
        if score > best.1 {
            best = (lag, score);
        }
    }
    (best.0, best.1, curve)
}

fn mean(x: &[f32]) -> f32 {
    if x.is_empty() {
        0.0
    } else {
        x.iter().sum::<f32>() / x.len() as f32
    }
}
fn rms(x: &[f32]) -> f32 {
    if x.is_empty() {
        return 0.0;
    }
    (x.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / x.len() as f64).sqrt() as f32
}
fn dbfs(v: f32) -> f32 {
    20.0 * v.max(1e-9).log10()
}
fn active_pct(x: &[f32]) -> f32 {
    let thr = 0.003; // ~-50 dBFS
    let n = x.iter().filter(|v| v.abs() > thr).count();
    100.0 * n as f32 / x.len().max(1) as f32
}

fn write_wav(path: &str, x: &[f32]) -> std::io::Result<()> {
    use std::io::Write;
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    let data_len = (x.len() * 2) as u32;
    let sr = SR as u32;
    f.write_all(b"RIFF")?;
    f.write_all(&(36 + data_len).to_le_bytes())?;
    f.write_all(b"WAVE")?;
    f.write_all(b"fmt ")?;
    f.write_all(&16u32.to_le_bytes())?; // PCM fmt chunk size
    f.write_all(&1u16.to_le_bytes())?; // PCM
    f.write_all(&1u16.to_le_bytes())?; // mono
    f.write_all(&sr.to_le_bytes())?;
    f.write_all(&(sr * 2).to_le_bytes())?; // byte rate
    f.write_all(&2u16.to_le_bytes())?; // block align
    f.write_all(&16u16.to_le_bytes())?; // bits
    f.write_all(b"data")?;
    f.write_all(&data_len.to_le_bytes())?;
    for &s in x {
        let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        f.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}
