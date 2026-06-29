//! Offline probe for the "spectral novelty as a near-end signal" idea.
//!
//! Question: during echo (far-end active), can a *spectral* residual separate
//! near-end speech from echo better than broadband energy? If the mic's
//! spectrum is fully explained by the delayed reference's spectrum (scaled per
//! band by the learned echo coupling), there's no near-end; energy in bands
//! beyond that = near-end "novelty".
//!
//! We compute, per STFT frame where the delayed reference is active, a
//! normalized novelty = (mic spectral power NOT explained by the echo) / (mic
//! spectral power). Then we report its distribution. A discriminative signal
//! should read ≈0 on an echo-only capture and high on a double-talk capture.
//!
//! Usage: spectral <capture.bin> [--delay-ms 450]

use std::path::PathBuf;

use rustfft::{num_complex::Complex, FftPlanner};

use rtp_aec::capture::{self, TAG_MIC, TAG_REF};

const SR: usize = 16_000;
const N: usize = 512; // STFT window (32 ms)
const HOP: usize = 160; // 10 ms
const NB: usize = 20; // log-spaced bands

fn main() -> anyhow::Result<()> {
    let mut a = std::env::args().skip(1);
    let path: PathBuf = a
        .next()
        .map(PathBuf::from)
        .ok_or_else(|| anyhow::anyhow!("usage: spectral <capture.bin> [--delay-ms MS]"))?;
    let mut delay_ms = 450usize;
    while let Some(f) = a.next() {
        if f == "--delay-ms" {
            delay_ms = a.next().unwrap().parse()?;
        }
    }
    let d_frames = (delay_ms * SR / 1000) / HOP;

    let recs = capture::read_all(&path)?;
    let (mic, rfr) = reconstruct(&recs);

    // STFT both streams → per-frame band-power vectors.
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(N);
    let win: Vec<f32> = (0..N)
        .map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / (N as f32 - 1.0)).cos())
        .collect();
    let edges = band_edges();
    let mic_b = stft_bands(&mic, &fft, &win, &edges);
    let ref_b = stft_bands(&rfr, &fft, &win, &edges);
    let frames = mic_b.len().min(ref_b.len() + d_frames);

    // Frame is usable when the delay-aligned reference is active (echo present)
    // and the mic has energy.
    let ref_tot: Vec<f32> = ref_b.iter().map(|b| b.iter().sum()).collect();
    let mic_tot: Vec<f32> = mic_b.iter().map(|b| b.iter().sum()).collect();
    let ref_floor = percentile(&ref_tot, 0.6) * 0.25 + 1e-9;
    let mic_floor = percentile(&mic_tot, 0.6) * 0.25 + 1e-9;
    let active = |t: usize| -> bool {
        t >= d_frames
            && t < frames
            && ref_tot[t - d_frames] > ref_floor
            && mic_tot[t] > mic_floor
    };

    // Pass 1: per-band echo coupling α_b = 20th-percentile of mic/ref over the
    // echo-present frames (the echo floor; near-end pushes mic above it).
    let mut ratios: Vec<Vec<f32>> = vec![Vec::new(); NB];
    for t in 0..frames {
        if !active(t) {
            continue;
        }
        for b in 0..NB {
            let r = ref_b[t - d_frames][b];
            if r > 1e-9 {
                ratios[b].push(mic_b[t][b] / r);
            }
        }
    }
    let alpha: Vec<f32> = (0..NB).map(|b| percentile(&ratios[b], 0.2)).collect();

    // Pass 2: per-frame normalized novelty = unexplained mic power / mic power.
    let mut novelty = Vec::new();
    for t in 0..frames {
        if !active(t) {
            continue;
        }
        let (mut resid, mut total) = (0.0f32, 0.0f32);
        for b in 0..NB {
            let predicted = alpha[b] * ref_b[t - d_frames][b];
            resid += (mic_b[t][b] - predicted).max(0.0);
            total += mic_b[t][b];
        }
        if total > 1e-9 {
            novelty.push(resid / total);
        }
    }

    println!("capture: {} STFT frames, {} echo-present frames, D={delay_ms}ms ({d_frames} frames)",
        frames, novelty.len());
    if novelty.is_empty() {
        println!("  (no echo-present frames — nothing to measure)");
        return Ok(());
    }
    let mean = novelty.iter().sum::<f32>() / novelty.len() as f32;
    let hi = novelty.iter().filter(|&&v| v > 0.4).count() as f32 / novelty.len() as f32;
    println!(
        "  near-end NOVELTY during echo:  mean={:.3}  median={:.3}  p90={:.3}  frames>0.4={:.1}%",
        mean,
        percentile(&novelty, 0.5),
        percentile(&novelty, 0.9),
        hi * 100.0
    );
    println!("  (≈0 ⇒ mic explained by echo = no near-end; high ⇒ near-end rides on the echo)");
    Ok(())
}

fn band_edges() -> Vec<usize> {
    // Log-spaced bin edges from 1..N/2 into NB bands.
    let lo = 1.0f32;
    let hi = (N / 2) as f32;
    (0..=NB)
        .map(|i| {
            let f = lo * (hi / lo).powf(i as f32 / NB as f32);
            (f.round() as usize).clamp(1, N / 2)
        })
        .collect()
}

fn stft_bands(
    x: &[f32],
    fft: &std::sync::Arc<dyn rustfft::Fft<f32>>,
    win: &[f32],
    edges: &[usize],
) -> Vec<[f32; NB]> {
    let mut out = Vec::new();
    if x.len() < N {
        return out;
    }
    let mut buf = vec![Complex::<f32>::new(0.0, 0.0); N];
    let mut pos = 0;
    while pos + N <= x.len() {
        for i in 0..N {
            buf[i] = Complex::new(x[pos + i] * win[i], 0.0);
        }
        fft.process(&mut buf);
        let mut bands = [0f32; NB];
        for b in 0..NB {
            let mut p = 0.0f32;
            for k in edges[b]..edges[b + 1] {
                p += buf[k].norm_sqr();
            }
            bands[b] = p;
        }
        out.push(bands);
        pos += HOP;
    }
    out
}

fn percentile(v: &[f32], q: f32) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s[((q * (s.len() as f32 - 1.0)).round() as usize).min(s.len() - 1)]
}

/// Reconstruct mic + reference on a common 16 kHz grid (rebased to the earliest
/// timestamp so a mid-stream /dump window works).
fn reconstruct(recs: &[capture::Record]) -> (Vec<f32>, Vec<f32>) {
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
