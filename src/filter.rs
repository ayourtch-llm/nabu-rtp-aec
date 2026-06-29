//! The echo filter core.
//!
//! Fed two timelines on a common wall clock — the far-end *reference* (kokoro's
//! clean TTS PCM) and the near-end *mic* (XMOS-processed, still carrying weak
//! residual TTS echo) — it emits a cleaned mic stream for the ASR.
//!
//! Why reference-*gating* rather than linear NLMS: the offline analysis showed
//! the mic↔reference relationship is only weakly linear (broad xcorr peak ~0.27)
//! — the residual is post-XMOS *nonlinear* and the device further *compresses*
//! the mic, so a subtractive linear canceller has little to grab. But the echo
//! only EXISTS when the far-end was active ~D ms earlier, and the streaming ASR
//! only needs that residual *removed during those windows*. So we gate: when
//! the delay-aligned far-end was active, attenuate the mic — unless the near
//! end clearly dominates (double-talk → a real barge-in passes).
//!
//! Stages:
//!   - `Passthrough`           — mic out unchanged.
//!   - `Suppress` (gate only)  — delay-aligned reference-activity gate.
//!   - `Suppress` + dtd        — plus a double-talk detector so barge-in passes.

use std::collections::VecDeque;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Passthrough,
    Suppress,
}

#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// Bulk echo delay D: the mic echo lags the reference by this much.
    pub delay_ms: u64,
    /// Window back of (t-D): covers reverb tail + D under-estimate.
    pub tail_ms: u64,
    /// Window forward of (t-D): covers D over-estimate / jitter.
    pub guard_ms: u64,
    /// Far-end is "active" when a reference frame's RMS exceeds this.
    pub ref_thresh: f32,
    /// Gain applied to the mic while gated (0.0 = full mute).
    pub gain: f32,
    /// Double-talk: if mic RMS exceeds (dtd_ratio × the gated echo estimate),
    /// treat it as near-end speech and pass it through. 0 disables the DTD
    /// (pure gate).
    pub dtd_ratio: f32,
}

impl Default for Config {
    fn default() -> Self {
        // Defaults from analyze on echo-only-clean-02 (D~=450 ms, broad peak).
        Self {
            delay_ms: 450,
            tail_ms: 300,
            guard_ms: 90,
            ref_thresh: 0.02,
            gain: 0.0,
            dtd_ratio: 0.0,
        }
    }
}

/// One far-end activity sample: (arrival time ms, frame RMS).
struct RefMark {
    t_ms: u64,
    rms: f32,
}

pub struct Filter {
    mode: Mode,
    cfg: Config,
    /// Far-end activity history, pruned to what the gate window can reach.
    ref_marks: VecDeque<RefMark>,
    /// Adaptive estimate of the mic RMS *while gated* (= the residual echo
    /// level), used by the double-talk detector as the "expected echo".
    echo_est: f32,
    mic_frames: u64,
    ref_frames: u64,
    gated_frames: u64,
}

impl Filter {
    pub fn new(mode: Mode) -> Self {
        Self::with_config(mode, Config::default())
    }

    pub fn with_config(mode: Mode, cfg: Config) -> Self {
        Self {
            mode,
            cfg,
            ref_marks: VecDeque::new(),
            echo_est: 0.0,
            mic_frames: 0,
            ref_frames: 0,
            gated_frames: 0,
        }
    }

    /// Feed one decoded far-end (reference) frame, stamped with its arrival
    /// time (ms on the shared wall clock).
    pub fn push_reference(&mut self, t_ms: u64, samples: &[f32]) {
        self.ref_frames += 1;
        let rms = rms(samples);
        self.ref_marks.push_back(RefMark { t_ms, rms });
        // Keep enough history to cover the lookback window for future mics.
        let horizon = self.cfg.delay_ms + self.cfg.tail_ms + 1000;
        while let Some(front) = self.ref_marks.front() {
            if t_ms.saturating_sub(front.t_ms) > horizon {
                self.ref_marks.pop_front();
            } else {
                break;
            }
        }
    }

    /// Process one near-end (mic) frame at arrival time `t_ms`; return cleaned
    /// samples (same length).
    pub fn process_mic(&mut self, t_ms: u64, mic: &[f32]) -> Vec<f32> {
        self.mic_frames += 1;
        if self.mode == Mode::Passthrough {
            return mic.to_vec();
        }

        // Echo window in far-end time: references that could echo into now.
        let center = t_ms.saturating_sub(self.cfg.delay_ms);
        let lo = center.saturating_sub(self.cfg.tail_ms);
        let hi = center + self.cfg.guard_ms;
        let echo_risk = self
            .ref_marks
            .iter()
            .any(|m| m.t_ms >= lo && m.t_ms <= hi && m.rms > self.cfg.ref_thresh);

        if !echo_risk {
            return mic.to_vec();
        }

        let mic_rms = rms(mic);

        // Double-talk: near-end clearly louder than the expected echo → pass.
        if self.cfg.dtd_ratio > 0.0
            && self.echo_est > 1e-5
            && mic_rms > self.cfg.dtd_ratio * self.echo_est
        {
            return mic.to_vec();
        }

        // Gated: this is (mostly) echo. Track its level for the DTD, then
        // attenuate.
        self.gated_frames += 1;
        // Slow leaky average of the gated mic level = residual echo estimate.
        self.echo_est = 0.95 * self.echo_est + 0.05 * mic_rms;
        mic.iter().map(|s| s * self.cfg.gain).collect()
    }

    /// (mic_frames, ref_frames, gated_frames).
    pub fn stats(&self) -> (u64, u64, u64) {
        (self.mic_frames, self.ref_frames, self.gated_frames)
    }
}

fn rms(x: &[f32]) -> f32 {
    if x.is_empty() {
        return 0.0;
    }
    (x.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / x.len() as f64).sqrt() as f32
}
