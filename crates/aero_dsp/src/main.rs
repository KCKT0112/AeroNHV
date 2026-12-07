use aero_dsp::{npy, AeroDsp, DspOptions};
use anyhow::{bail, Result};
use clap::Parser;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Parser, Debug)]
#[command(
    name = "aero-dsp",
    version,
    about = "AeroDSP: Pure-Rust 48kHz/200Hz Acoustic Feature Preprocessor (powered by AeroSep) for AeroNHV Inference"
)]
struct Cli {
    /// Input `.wav` file or directory of `.wav` files
    #[arg(short, long)]
    input: PathBuf,

    /// Output `[T, 72]` `.npy` file or output directory
    #[arg(short, long)]
    output: PathBuf,

    /// Path to AeroSep `.aspm` model (auto-discovers `models/aerosep_48k_q8.aspm` or `fp16` if omitted)
    #[arg(long)]
    sep_model: Option<PathBuf>,

    /// Optional external 200Hz F0 `.npy` file (or directory of `<stem>.npy`); uses built-in harmonic tracker if omitted
    #[arg(long)]
    f0: Option<PathBuf>,

    /// Optional formant-preserving pitch shift in semitones (e.g. +3.0 or -2.0)
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    pitch_shift: f32,
}

pub fn resolve_default_sep_model(explicit: Option<PathBuf>) -> Result<PathBuf> {
    if let Some(p) = explicit {
        if p.is_file() {
            return Ok(p);
        }
        bail!("Specified AeroSep model not found: {}", p.display());
    }
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()))
        .unwrap_or_else(|| PathBuf::from("."));

    let names = ["aerosep_48k_q8.aspm", "aerosep_48k_fp16.aspm"];
    let mut candidates = Vec::new();
    for n in names {
        candidates.push(PathBuf::from("models").join(n));
        candidates.push(PathBuf::from(n));
        candidates.push(exe_dir.join("models").join(n));
        candidates.push(exe_dir.join(n));
        candidates.push(exe_dir.join("../../models").join(n));
    }
    for c in candidates {
        if c.is_file() {
            return Ok(c);
        }
    }
    bail!("Could not auto-discover AeroSep `.aspm` model; place `aerosep_48k_q8.aspm` in `./models/` or pass `--sep-model`")
}

fn run_one(dsp: &AeroDsp, in_wav: &Path, out_npy: &Path, f0_p: Option<&Path>, opts: &DspOptions) -> Result<()> {
    let ext_f0 = match f0_p {
        Some(p) if p.is_file() => Some(npy::read_npy_1d_f32(p)?),
        _ => None,
    };
    let t0 = Instant::now();
    let feat = dsp.extract_wav_file(in_wav, ext_f0.as_deref(), opts)?;
    let elapsed = t0.elapsed().as_secs_f64();
    let dur = (feat.wav_48k.len() as f64) / 48_000.0;
    npy::write_npy_final72(out_npy, feat.frames, &feat.final72)?;
    println!(
        "[aero-dsp] {} -> {} ([{}, 72]) | {:.2}s extracted in {:.1} ms ({:.1}x real-time)",
        in_wav.file_name().and_then(|s| s.to_str()).unwrap_or(""),
        out_npy.display(),
        feat.frames,
        dur,
        elapsed * 1000.0,
        dur / elapsed.max(1.0e-9)
    );
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let sep_path = resolve_default_sep_model(cli.sep_model)?;
    let dsp = AeroDsp::with_separator(&sep_path)?;
    let opts = DspOptions {
        pitch_shift_semitones: cli.pitch_shift,
        ..DspOptions::default()
    };

    if cli.input.is_dir() {
        fs::create_dir_all(&cli.output)?;
        let mut wavs: Vec<PathBuf> = fs::read_dir(&cli.input)?
            .filter_map(|e| e.ok().map(|v| v.path()))
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|s| s.to_str())
                        .map_or(false, |ext| ext.eq_ignore_ascii_case("wav"))
            })
            .collect();
        wavs.sort();
        if wavs.is_empty() {
            bail!("No .wav files found in {}", cli.input.display());
        }
        for wp in wavs {
            let stem = wp.file_stem().and_then(|s| s.to_str()).unwrap_or("utt");
            let op = cli.output.join(format!("{}.npy", stem));
            let fp = cli.f0.as_ref().map(|d| d.join(format!("{}.npy", stem)));
            run_one(&dsp, &wp, &op, fp.as_deref(), &opts)?;
        }
    } else {
        run_one(&dsp, &cli.input, &cli.output, cli.f0.as_deref(), &opts)?;
    }
    Ok(())
}
