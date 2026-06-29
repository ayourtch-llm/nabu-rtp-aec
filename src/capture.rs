//! Timestamped capture of both decoded streams, so the DSP can be developed
//! offline against the *real* post-XMOS nonlinear residual (the project ethos:
//! capture the real signal, don't trust synthetic echo or acoustic FFT).
//!
//! File = a flat sequence of records, each:
//!   tag:   u8   (1 = mic / near, 2 = reference / far)
//!   t_us:  u64-LE  microseconds since capture start (arrival wall-clock)
//!   n:     u16-LE  sample count
//!   data:  n × i16-LE  (the L16 domain, exact to the wire)
//!
//! The offline harness reconstructs each stream on a common wall-clock
//! timeline (zero-filling reference gaps), which is exactly the view the
//! live filter has.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

pub const TAG_MIC: u8 = 1;
pub const TAG_REF: u8 = 2;

pub struct Writer {
    w: BufWriter<File>,
}

impl Writer {
    pub fn create(path: &Path) -> std::io::Result<Self> {
        Ok(Self {
            w: BufWriter::new(File::create(path)?),
        })
    }

    pub fn record(&mut self, tag: u8, t_us: u64, samples: &[f32]) -> std::io::Result<()> {
        self.w.write_all(&[tag])?;
        self.w.write_all(&t_us.to_le_bytes())?;
        self.w.write_all(&(samples.len() as u16).to_le_bytes())?;
        for &s in samples {
            let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            self.w.write_all(&v.to_le_bytes())?;
        }
        Ok(())
    }

    pub fn flush(&mut self) -> std::io::Result<()> {
        self.w.flush()
    }
}

/// One reconstructed record, read back by the offline harness.
pub struct Record {
    pub tag: u8,
    pub t_us: u64,
    pub samples: Vec<f32>,
}

/// Read all records from a capture file (offline harness helper).
pub fn read_all(path: &Path) -> std::io::Result<Vec<Record>> {
    let bytes = std::fs::read(path)?;
    let mut out = Vec::new();
    let mut i = 0;
    while i + 11 <= bytes.len() {
        let tag = bytes[i];
        let t_us = u64::from_le_bytes(bytes[i + 1..i + 9].try_into().unwrap());
        let n = u16::from_le_bytes(bytes[i + 9..i + 11].try_into().unwrap()) as usize;
        i += 11;
        if i + n * 2 > bytes.len() {
            break; // truncated tail (capture killed mid-write)
        }
        let mut samples = Vec::with_capacity(n);
        for k in 0..n {
            let s = i16::from_le_bytes([bytes[i + k * 2], bytes[i + k * 2 + 1]]);
            samples.push(s as f32 / 32768.0);
        }
        i += n * 2;
        out.push(Record { tag, t_us, samples });
    }
    Ok(out)
}
