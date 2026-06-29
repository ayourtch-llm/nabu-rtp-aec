//! The echo filter core.
//!
//! Fed two timelines on a common wall clock — the far-end *reference* (kokoro's
//! clean TTS PCM) and the near-end *mic* (XMOS-processed, still carrying weak
//! residual TTS echo) — it emits a cleaned mic stream for the ASR.
//!
//! Two gating strategies (the residual is post-XMOS *nonlinear* + the device
//! compresses the mic, so subtractive linear NLMS has little to grab):
//!
//!   - `Gate::Energy` — gate when the delay-aligned far-end was *active*, with
//!     an optional loudness double-talk pass. Simple, but level-based.
//!
//!   - `Gate::Xcorr`  — the principled one (user's idea): for each mic frame,
//!     measure the correlation between the recent mic *energy envelope* and the
//!     delayed reference envelope. High correlation ⇒ the mic IS the echo ⇒
//!     suppress. Near-zero ⇒ either the on-device AEC already removed it, or
//!     it's near-end speech (uncorrelated with the reference) ⇒ pass. One test
//!     handles both "AEC did its job" and "barge-in", and it's level-independent
//!     (robust to the device's AGC). Envelope (not waveform) so the XMOS
//!     nonlinearity doesn't kill the correlation.
//!
//! Modes: `Passthrough` (mic unchanged) and `Suppress` (apply the gate).

use std::collections::VecDeque;

/// Envelope bin = 5 ms.
const BIN_MS: u64 = 5;
const SR: usize = 16_000;
const BIN_SAMPLES: usize = SR * BIN_MS as usize / 1000; // 80

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Passthrough,
    Suppress,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gate {
    Energy,
    Xcorr,
}

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub gate: Gate,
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
    /// [Energy gate] pass the mic when its RMS > dtd_ratio × echo estimate.
    /// 0 disables (pure gate).
    pub dtd_ratio: f32,
    /// [Xcorr gate] correlation window (ms) of mic envelope to correlate.
    pub win_ms: u64,
    /// [Xcorr gate] suppress when the best envelope correlation exceeds this.
    pub xcorr_thresh: f32,
    /// [Xcorr gate] echo-return-loss double-talk margin: in a correlated
    /// (echo) region, pass anyway when the mic energy exceeds `dtd_margin` ×
    /// the learned echo prediction (near-end riding on the echo = barge-in).
    /// 0 disables (pure correlation gate).
    pub dtd_margin: f32,
    /// [Xcorr gate] softer margin to start DUCKING the TTS (vs `dtd_margin` to
    /// PASS audio to the ASR). Ducking on a weaker near-end hint drops the echo
    /// fast, so the confident pass fires sooner → faster barge-in lock-on, with
    /// no extra echo leaked to the ASR. Should be ≤ dtd_margin.
    pub duck_margin: f32,
    /// [Xcorr gate] double-talk hangover (ms): once near-end speech is
    /// detected, keep passing for this long so brief echo-dominant dips mid
    /// barge-in don't re-gate and chop the utterance into garbled fragments.
    pub dtd_hold_ms: u64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            gate: Gate::Xcorr,
            delay_ms: 480,
            tail_ms: 250,
            guard_ms: 120,
            ref_thresh: 0.02,
            gain: 0.0,
            dtd_ratio: 0.0,
            win_ms: 200,
            // Tuned on echo-only-clean-02 (must suppress) + doubletalk-greek
            // (must keep near-end): 0.6 = echo-only fully gated, most counted
            // numbers preserved, zero Greek-letter echo leak. >0.7 leaks echo.
            xcorr_thresh: 0.6,
            // Echo-return-loss double-talk margin. 2.8 tuned on the two
            // captures: near-all counted numbers preserved (vs ~half at
            // margin 0 / pure correlation) for one stray echo word over 30 s
            // of continuous echo-only — the barge-in fix the live test wanted.
            dtd_margin: 2.8,
            duck_margin: 1.5,
            dtd_hold_ms: 400,
        }
    }
}

/// A 5 ms-binned energy envelope on an absolute wall-clock bin axis, with
/// gap zero-fill and a bounded history.
struct EnvTrack {
    base: u64, // absolute bin index of bins.front()
    bins: VecDeque<f32>,
    cap: usize,
}

impl EnvTrack {
    fn new(cap: usize) -> Self {
        Self {
            base: 0,
            bins: VecDeque::with_capacity(cap + 8),
            cap,
        }
    }

    /// Add one frame's worth of envelope, its sub-bins placed at the absolute
    /// bins derived from `t_ms`. Gaps (silent reference) stay zero.
    fn push_frame(&mut self, t_ms: u64, samples: &[f32]) {
        let start_bin = t_ms / BIN_MS;
        let n = samples.len() / BIN_SAMPLES;
        for k in 0..n {
            let rms = rms(&samples[k * BIN_SAMPLES..(k + 1) * BIN_SAMPLES]);
            self.set(start_bin + k as u64, rms);
        }
    }

    fn set(&mut self, abs: u64, val: f32) {
        if self.bins.is_empty() {
            self.base = abs;
        }
        // Extend forward with zeros to reach `abs`.
        while self.base + self.bins.len() as u64 <= abs {
            self.bins.push_back(0.0);
        }
        // Prune old history.
        while self.bins.len() > self.cap {
            self.bins.pop_front();
            self.base += 1;
        }
        if abs >= self.base {
            let i = (abs - self.base) as usize;
            if i < self.bins.len() {
                self.bins[i] = val;
            }
        }
    }

    fn get(&self, abs: u64) -> f32 {
        if abs < self.base {
            return 0.0;
        }
        let i = (abs - self.base) as usize;
        self.bins.get(i).copied().unwrap_or(0.0)
    }
}

pub struct Filter {
    mode: Mode,
    cfg: Config,
    // Energy gate state.
    ref_marks: VecDeque<(u64, f32)>, // (t_ms, rms)
    echo_est: f32,
    // Xcorr gate state.
    mic_env: EnvTrack,
    ref_env: EnvTrack,
    last_corr: f32,
    /// Learned mic-to-reference echo coupling (envelope ratio).
    echo_gain: f32,
    /// Pass-through hold deadline (ms wall clock) after detecting near-end.
    hold_until_ms: u64,
    /// Did the last processed mic frame look like a TTS-overlap barge-in?
    /// (near-end on top of echo, or inside the hangover) — drives TTS ducking.
    last_bargein: bool,
    // Counters.
    mic_frames: u64,
    ref_frames: u64,
    gated_frames: u64,
}

impl Filter {
    pub fn new(mode: Mode) -> Self {
        Self::with_config(mode, Config::default())
    }

    pub fn with_config(mode: Mode, cfg: Config) -> Self {
        // History must cover D + tail + window comfortably.
        let cap_bins = ((cfg.delay_ms + cfg.tail_ms + cfg.win_ms + 500) / BIN_MS) as usize;
        Self {
            mode,
            cfg,
            ref_marks: VecDeque::new(),
            echo_est: 0.0,
            mic_env: EnvTrack::new(cap_bins),
            ref_env: EnvTrack::new(cap_bins),
            last_corr: 0.0,
            echo_gain: 1.0,
            hold_until_ms: 0,
            last_bargein: false,
            mic_frames: 0,
            ref_frames: 0,
            gated_frames: 0,
        }
    }

    pub fn push_reference(&mut self, t_ms: u64, samples: &[f32]) {
        self.ref_frames += 1;
        let rms = rms(samples);
        self.ref_marks.push_back((t_ms, rms));
        let horizon = self.cfg.delay_ms + self.cfg.tail_ms + 1000;
        while let Some(&(ft, _)) = self.ref_marks.front() {
            if t_ms.saturating_sub(ft) > horizon {
                self.ref_marks.pop_front();
            } else {
                break;
            }
        }
        self.ref_env.push_frame(t_ms, samples);
    }

    pub fn process_mic(&mut self, t_ms: u64, mic: &[f32]) -> Vec<f32> {
        self.mic_frames += 1;
        self.last_bargein = false;
        if self.mode == Mode::Passthrough {
            return mic.to_vec();
        }
        self.mic_env.push_frame(t_ms, mic);

        let suppress = match self.cfg.gate {
            Gate::Energy => self.energy_decide(t_ms, mic),
            Gate::Xcorr => self.xcorr_decide(t_ms),
        };

        if suppress {
            self.gated_frames += 1;
            mic.iter().map(|s| s * self.cfg.gain).collect()
        } else {
            mic.to_vec()
        }
    }

    fn energy_decide(&mut self, t_ms: u64, mic: &[f32]) -> bool {
        let center = t_ms.saturating_sub(self.cfg.delay_ms);
        let lo = center.saturating_sub(self.cfg.tail_ms);
        let hi = center + self.cfg.guard_ms;
        let echo_risk = self
            .ref_marks
            .iter()
            .any(|&(tm, r)| tm >= lo && tm <= hi && r > self.cfg.ref_thresh);
        if !echo_risk {
            return false;
        }
        let mic_rms = rms(mic);
        if self.cfg.dtd_ratio > 0.0
            && self.echo_est > 1e-5
            && mic_rms > self.cfg.dtd_ratio * self.echo_est
        {
            return false; // double-talk: near-end dominates
        }
        self.echo_est = 0.95 * self.echo_est + 0.05 * mic_rms;
        true
    }

    /// Correlate the recent mic envelope window against the delayed reference
    /// envelope, searching lags around D; suppress if the best normalized
    /// correlation exceeds the threshold.
    fn xcorr_decide(&mut self, t_ms: u64) -> bool {
        let end_bin = t_ms / BIN_MS; // exclusive end of the mic window
        let win = (self.cfg.win_ms / BIN_MS) as usize;
        if end_bin < win as u64 {
            return false;
        }
        let m_start = end_bin - win as u64;

        // Mic window (zero-mean).
        let mic_w: Vec<f32> = (0..win).map(|i| self.mic_env.get(m_start + i as u64)).collect();
        let mm = mean(&mic_w);
        let mic_c: Vec<f32> = mic_w.iter().map(|v| v - mm).collect();
        let mic_norm = norm(&mic_c);
        if mic_norm < 1e-6 {
            self.last_corr = 0.0;
            return false; // mic silent → nothing to suppress
        }

        // Lag search: reference is earlier than the mic by ~D. Express the lag
        // as how many bins back the reference window starts vs the mic window.
        let lag_lo = (self.cfg.delay_ms.saturating_sub(self.cfg.guard_ms)) / BIN_MS;
        let lag_hi = (self.cfg.delay_ms + self.cfg.tail_ms) / BIN_MS;
        let mut best = 0.0f32;
        let mut best_ref_mean = 0.0f32;
        for lag in lag_lo..=lag_hi {
            if m_start < lag {
                continue;
            }
            let r_start = m_start - lag;
            let ref_w: Vec<f32> = (0..win).map(|i| self.ref_env.get(r_start + i as u64)).collect();
            let rm = mean(&ref_w);
            let ref_norm2: f32 = ref_w.iter().map(|v| (v - rm) * (v - rm)).sum();
            if ref_norm2 < 1e-9 {
                continue; // no reference energy at this lag
            }
            let mut dot = 0.0f32;
            for i in 0..win {
                dot += mic_c[i] * (ref_w[i] - rm);
            }
            let corr = dot / (mic_norm * ref_norm2.sqrt());
            if corr > best {
                best = corr;
                best_ref_mean = rm;
            }
        }
        self.last_corr = best;

        // Low correlation ⇒ either no echo (the on-device AEC handled it) or
        // uncorrelated near-end speech ⇒ pass. Not a TTS-overlap barge-in.
        if best <= self.cfg.xcorr_thresh {
            self.last_bargein = false;
            return false;
        }

        // Correlated ⇒ we're in an echo region. Echo-return-loss check: how
        // much mic energy is there beyond what the echo explains? `echo_gain`
        // learns the mic-to-reference echo coupling on echo-only frames; if the
        // mic now exceeds that prediction by `dtd_margin`, near-end speech is
        // riding on top of the echo (barge-in) ⇒ pass.
        let mic_e = mean(&mic_w);
        let predicted_echo = self.echo_gain * best_ref_mean;
        let ok = predicted_echo > 1e-5;
        // PASS to ASR only on the strict margin (confident near-end on echo).
        let near_pass = self.cfg.dtd_margin > 0.0 && ok && mic_e > self.cfg.dtd_margin * predicted_echo;
        // DUCK the TTS on the softer margin (a hint of near-end) — drops the
        // echo early so the strict pass fires sooner (faster lock-on).
        let near_duck = self.cfg.duck_margin > 0.0 && ok && mic_e > self.cfg.duck_margin * predicted_echo;

        if near_pass {
            // Confident barge-in → pass + arm the hangover so the rest of the
            // utterance isn't chopped by brief echo dips.
            self.hold_until_ms = t_ms + self.cfg.dtd_hold_ms;
            self.last_bargein = true;
            return false;
        }
        if t_ms < self.hold_until_ms {
            self.last_bargein = true;
            return false; // hangover: still inside a detected barge-in
        }

        // Suppress this frame to the ASR — but DUCK the TTS if there's a near-end
        // hint, so the echo drops and the next frames lock on faster. Learn the
        // echo coupling only when there's NO near-end hint (so it isn't inflated).
        self.last_bargein = near_duck;
        if !near_duck && best_ref_mean > 1e-5 {
            let inst = mic_e / best_ref_mean;
            self.echo_gain = 0.9 * self.echo_gain + 0.1 * inst;
        }
        true
    }

    /// (mic_frames, ref_frames, gated_frames).
    pub fn stats(&self) -> (u64, u64, u64) {
        (self.mic_frames, self.ref_frames, self.gated_frames)
    }

    pub fn last_corr(&self) -> f32 {
        self.last_corr
    }

    /// Whether the last mic frame looked like a TTS-overlap barge-in (drives
    /// ducking of the relayed TTS).
    pub fn last_bargein(&self) -> bool {
        self.last_bargein
    }
}

fn rms(x: &[f32]) -> f32 {
    if x.is_empty() {
        return 0.0;
    }
    (x.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / x.len() as f64).sqrt() as f32
}
fn mean(x: &[f32]) -> f32 {
    if x.is_empty() {
        0.0
    } else {
        x.iter().sum::<f32>() / x.len() as f32
    }
}
fn norm(x: &[f32]) -> f32 {
    x.iter().map(|v| v * v).sum::<f32>().sqrt()
}
