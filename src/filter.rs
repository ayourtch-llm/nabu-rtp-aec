//! The echo filter core.
//!
//! Fed two timelines — the far-end *reference* (kokoro's clean TTS PCM, what
//! the Nabu is about to play) and the near-end *mic* (the XMOS-processed mic,
//! which still carries residual TTS echo) — it emits a cleaned mic stream for
//! the ASR.
//!
//! Staged on purpose (see the repo plan):
//!   - `Mode::Passthrough` — mic out unchanged. Proves the plumbing.
//!   - `Mode::Suppress`    — (later) delay-aligned reference-gated residual
//!                            suppression + NLMS. Robust to the XMOS's
//!                            *nonlinear* residual (we don't assume the echo
//!                            is a linear function of the reference).
//!
//! The reference and mic clocks are independent (separate SSRCs, separate
//! senders), so the far end is held in a delay ring and the bulk acoustic +
//! buffering + network delay is estimated by cross-correlation (Stage 1).

use std::collections::VecDeque;

use crate::rtp::{PACKET_SAMPLES, SAMPLE_RATE};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Passthrough,
    Suppress,
}

/// How much far-end history to retain. The echo can lag the reference by the
/// network hop + the device's ~140 ms jitter buffer + acoustic + XMOS +
/// return path — comfortably under a second. Keep 2 s of slack.
const REF_RING_SECONDS: usize = 2;
const REF_RING_SAMPLES: usize = REF_RING_SECONDS * SAMPLE_RATE as usize;

pub struct Filter {
    mode: Mode,
    /// Far-end reference samples on a continuous timeline (oldest at front).
    ref_ring: VecDeque<f32>,
    /// Running counts for the periodic stats line.
    mic_frames: u64,
    ref_frames: u64,
}

impl Filter {
    pub fn new(mode: Mode) -> Self {
        Self {
            mode,
            ref_ring: VecDeque::with_capacity(REF_RING_SAMPLES + PACKET_SAMPLES),
            mic_frames: 0,
            ref_frames: 0,
        }
    }

    /// Feed one decoded far-end (reference) frame.
    pub fn push_reference(&mut self, samples: &[f32]) {
        self.ref_frames += 1;
        self.ref_ring.extend(samples.iter().copied());
        while self.ref_ring.len() > REF_RING_SAMPLES {
            self.ref_ring.pop_front();
        }
    }

    /// Process one near-end (mic) frame, returning the cleaned samples to send
    /// on to the ASR. Length matches the input.
    pub fn process_mic(&mut self, mic: &[f32]) -> Vec<f32> {
        self.mic_frames += 1;
        match self.mode {
            Mode::Passthrough => mic.to_vec(),
            Mode::Suppress => {
                // Stage 1+ lands here.
                mic.to_vec()
            }
        }
    }

    /// (mic_frames, ref_frames, ref_ring_ms) for the periodic stats line.
    pub fn stats(&self) -> (u64, u64, u64) {
        let ms = (self.ref_ring.len() as u64 * 1000) / SAMPLE_RATE as u64;
        (self.mic_frames, self.ref_frames, ms)
    }
}
