//! RTP/L16 wire format, shared by both directions of the Nabu voice loop.
//!
//! Both ends are ours (kokoro speak-server `--reference-out`, the Nabu mic
//! `asr_stream`, nemotron `UdpSource`), so we speak the same dialect they do:
//! RFC 3550 RTP header (V=2, P=0, X=0, CC=0 → 12 bytes) carrying an L16
//! payload (RFC 3551 static PT 11): 16-bit signed PCM, big-endian / network
//! byte order, 16 kHz mono, 320 samples (= 20 ms) per packet.
//!
//! We *parse* defensively (honour CC + the extension header, like nemotron's
//! `UdpSource`) but *emit* the minimal 12-byte-header form everyone sends.

/// L16 mono payload type (RFC 3551 static PT 11).
pub const PAYLOAD_TYPE: u8 = 11;
/// Minimal RTP header: V=2, P=0, X=0, CC=0, no CSRC/extension.
pub const HEADER_BYTES: usize = 12;
/// Samples per packet for both directions (20 ms @ 16 kHz).
pub const PACKET_SAMPLES: usize = 320;
/// Pipeline sample rate.
pub const SAMPLE_RATE: u32 = 16_000;

/// Parse an RTP/L16 datagram into `f32` samples in `[-1.0, 1.0)`.
///
/// Returns `None` for a datagram that isn't RTP v2 or is too short — mirrors
/// the "drop with a warning" behaviour of nemotron's `UdpSource` so we treat
/// the same bytes as audio that the ASR would.
pub fn parse_l16(buf: &[u8], out: &mut Vec<f32>) -> Option<()> {
    if buf.len() < HEADER_BYTES + 2 || (buf[0] >> 6) != 2 {
        return None;
    }
    let cc = (buf[0] & 0x0f) as usize;
    let mut hdr = HEADER_BYTES + cc * 4;
    if buf[0] & 0x10 != 0 {
        // Extension header: 4 bytes + (length-in-words * 4).
        if buf.len() < hdr + 4 {
            return None;
        }
        let words = ((buf[hdr + 2] as usize) << 8) | buf[hdr + 3] as usize;
        hdr += 4 + words * 4;
    }
    if buf.len() <= hdr {
        return None;
    }
    let n = (buf.len() - hdr) / 2;
    out.clear();
    out.reserve(n);
    for i in 0..n {
        let off = hdr + i * 2;
        let s = i16::from_be_bytes([buf[off], buf[off + 1]]);
        out.push(s as f32 / 32768.0);
    }
    Some(())
}

/// Build one RTP/L16 packet from `samples` (clamped + rounded to i16-BE).
///
/// Reuses `seq`/`ts` state so successive calls form a valid stream; `ts`
/// advances by the sample count (16 kHz clock), matching kokoro's sender.
pub struct Sender {
    ssrc: u32,
    seq: u16,
    ts: u32,
    packet: Vec<u8>,
}

impl Sender {
    /// `ssrc` is the stream id the downstream sees; we use a fresh one
    /// ("ACLN" = AEC-cleaned) so a restart is detectable, distinct from the
    /// Nabu mic's "NAMI".
    pub fn new(ssrc: u32) -> Self {
        Self {
            ssrc,
            seq: 0,
            ts: 0,
            packet: Vec::with_capacity(HEADER_BYTES + PACKET_SAMPLES * 2),
        }
    }

    /// Serialize one packet; the returned slice is valid until the next call.
    /// Build with an explicit RTP timestamp (sample-clock position of the first
    /// sample). Use when the timestamp must reflect a true timeline *including*
    /// silence gaps (e.g. replaying a capture by recorded arrival time) rather
    /// than cumulative samples sent.
    pub fn build_at(&mut self, samples: &[f32], ts: u32) -> &[u8] {
        self.ts = ts;
        self.build(samples)
    }

    pub fn build(&mut self, samples: &[f32]) -> &[u8] {
        self.packet.clear();
        self.packet.resize(HEADER_BYTES, 0);
        self.packet[0] = 0x80; // V=2, P=0, X=0, CC=0
        self.packet[1] = PAYLOAD_TYPE; // M=0
        self.packet[2..4].copy_from_slice(&self.seq.to_be_bytes());
        self.packet[4..8].copy_from_slice(&self.ts.to_be_bytes());
        self.packet[8..12].copy_from_slice(&self.ssrc.to_be_bytes());
        for &s in samples {
            let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            self.packet.extend_from_slice(&v.to_be_bytes());
        }
        self.seq = self.seq.wrapping_add(1);
        self.ts = self.ts.wrapping_add(samples.len() as u32);
        &self.packet
    }
}

/// Pack four ASCII bytes into an SSRC (big-endian), matching how kokoro
/// encodes "NABU" and the Nabu encodes "NAMI".
pub const fn ssrc(tag: [u8; 4]) -> u32 {
    u32::from_be_bytes(tag)
}
