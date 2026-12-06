use anyhow::{Context, Result};
use hound::{SampleFormat, WavSpec, WavWriter};
use std::path::Path;

pub fn write_wav_pcm16(path: &Path, samples: &[f32], sample_rate: u32) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let spec = WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut writer = WavWriter::create(path, spec)
        .with_context(|| format!("failed to create WAV {}", path.display()))?;

    let peak = samples
        .iter()
        .fold(0.0f32, |acc, &v| if v.is_finite() { acc.max(v.abs()) } else { acc });
    let gain = if peak > 0.995 { 0.995 / peak } else { 1.0 };

    for &s in samples {
        let v = if s.is_finite() { (s * gain).clamp(-0.9999, 0.9999) } else { 0.0 };
        writer.write_sample((v * 32767.0).round() as i16)?;
    }
    writer.finalize()?;
    Ok(())
}

pub fn write_wav_f32(path: &Path, samples: &[f32], sample_rate: u32) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let spec = WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 32,
        sample_format: SampleFormat::Float,
    };
    let mut writer = WavWriter::create(path, spec)
        .with_context(|| format!("failed to create WAV {}", path.display()))?;

    let peak = samples
        .iter()
        .fold(0.0f32, |acc, &v| if v.is_finite() { acc.max(v.abs()) } else { acc });
    let gain = if peak > 0.995 { 0.995 / peak } else { 1.0 };

    for &s in samples {
        let v = if s.is_finite() { s * gain } else { 0.0 };
        writer.write_sample(v)?;
    }
    writer.finalize()?;
    Ok(())
}
