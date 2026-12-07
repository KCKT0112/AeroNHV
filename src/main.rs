use aero_dsp::{shift_final72_pitch, AeroDsp, DspOptions};
use anyhow::{bail, Context, Result};
use clap::Parser;
use nhv_infer::npy::read_npy_final72;
use nhv_infer::wav::{write_wav_f32, write_wav_pcm16};
use nhv_infer::{SynthesisOptions, Vocoder};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Parser, Debug)]
#[command(
    name = "nhv-infer",
    version = "1.0.0",
    about = "Standalone pure-Rust 48kHz/hop240 AeroNHV vocoder inference CLI (supports direct .wav via AeroDSP/AeroSep or [T, 72] .npy)"
)]
struct Cli {
    /// Input `.wav` audio file or `[T, 72]` `.npy` feature file (or directory of `.wav` / `.npy` files)
    #[arg(short, long)]
    input: PathBuf,

    /// Output `.wav` file path (or output directory when `--input` is a directory)
    #[arg(short, long)]
    output: PathBuf,

    /// Path to slimmed `.nhvm` vocoder model file (auto-discovers `models/aeronhv_48k_q8.nhvm` or `fp16` if omitted)
    #[arg(short, long)]
    model: Option<PathBuf>,

    /// Path to AeroSep `.aspm` separator model file for `.wav` inputs (auto-discovers `models/aerosep_48k_q8.aspm` if omitted)
    #[arg(long)]
    sep_model: Option<PathBuf>,

    /// Optional external 200Hz F0 `.npy` file (or directory of `<stem>.npy`) when `--input` is `.wav`
    #[arg(long)]
    f0: Option<PathBuf>,

    /// Formant-preserving pitch transposition in semitones (e.g. -4.0 .. +6.0; works on both `.wav` and `.npy`)
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    pitch_shift: f32,

    /// Optional path (or directory) to save extracted `[T, 72]` `.npy` features when `--input` is `.wav`
    #[arg(long)]
    save_features: Option<PathBuf>,

    /// Random seed for subband breath noise synthesis
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Optional external `[T*30, 8]` float32 `.npy` noise file (for exact parity testing)
    #[arg(long)]
    noise_npy: Option<PathBuf>,

    /// Loudness shift in dB (e.g. -6.0 .. +6.0)
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    loudness_db: f32,

    /// Glottal tension shift (-1.0 soft/lax .. +1.0 bright/pressed)
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    tension: f32,

    /// Aspiration / breathiness shift (-1.0 dry .. +1.0 airy)
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    breathiness: f32,

    /// Harmonic voicing gain (0.0 whisper .. 1.0 full voiced)
    #[arg(long, default_value_t = 1.0, allow_hyphen_values = true)]
    voicing: f32,

    /// Vocal tract gender formant warp (-1.0 deeper/masculine .. +1.0 brighter/feminine)
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    gender: f32,

    /// Supraglottic growl / rock rasp / black-metal fry scream intensity (0.0 clean .. 0.4 rock grit .. 1.0 black scream)
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    growl: f32,

    /// Also save isolated `<stem>_plane_a.wav` (harmonic) and `<stem>_plane_b.wav` (breath)
    #[arg(long, default_value_t = false)]
    save_planes: bool,

    /// Write 32-bit IEEE float WAV instead of default 16-bit PCM WAV
    #[arg(long, default_value_t = false)]
    float32_wav: bool,

    /// Number of Rayon worker threads (0 = auto)
    #[arg(long, default_value_t = 0)]
    threads: usize,
}

fn find_model_file(explicit: Option<PathBuf>, names: &[&str], label: &str, flag: &str) -> Result<PathBuf> {
    if let Some(p) = explicit {
        if p.is_file() {
            return Ok(p);
        }
        bail!("Specified {} file not found: {}", label, p.display());
    }
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()))
        .unwrap_or_else(|| PathBuf::from("."));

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
    bail!("Could not auto-discover {}; place it in `./models/` or pass `{}`", label, flag)
}

fn resolve_default_vocoder(explicit: Option<PathBuf>) -> Result<PathBuf> {
    find_model_file(
        explicit,
        &[
            "aeronhv_48k_q8.nhvm",
            "aeronhv_48k_fp16.nhvm",
            "nhv_48k_q8.nhvm",
            "nhv_48k_fp16.nhvm",
            "vocoder_165k_q8.nhvm",
            "vocoder_165k_fp16.nhvm",
        ],
        "AeroNHV `.nhvm` model",
        "--model <path/to/model.nhvm>",
    )
}

fn resolve_default_separator(explicit: Option<PathBuf>) -> Result<PathBuf> {
    find_model_file(
        explicit,
        &["aerosep_48k_q8.aspm", "aerosep_48k_fp16.aspm"],
        "AeroSep `.aspm` model (required for `.wav` preprocessing)",
        "--sep-model <path/to/aerosep_48k_q8.aspm>",
    )
}

fn read_flat_f32_npy(path: &Path) -> Result<Vec<f32>> {
    let raw = std::fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;
    if raw.len() < 10 || &raw[0..6] != b"\x93NUMPY" {
        bail!("Invalid .npy file: {}", path.display());
    }
    let major = raw[6];
    let (hdr_len, off) = match major {
        1 => (u16::from_le_bytes([raw[8], raw[9]]) as usize, 10usize),
        _ => (u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize, 12usize),
    };
    let payload = &raw[off + hdr_len..];
    let mut v = Vec::with_capacity(payload.len() / 4);
    for ch in payload.chunks_exact(4) {
        v.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
    }
    Ok(v)
}

fn save_wav(path: &Path, samples: &[f32], sr: u32, float32_wav: bool) -> Result<()> {
    if float32_wav {
        write_wav_f32(path, samples, sr)
    } else {
        write_wav_pcm16(path, samples, sr)
    }
}

fn is_wav_path(p: &Path) -> bool {
    p.extension()
        .and_then(|s| s.to_str())
        .map_or(false, |e| e.eq_ignore_ascii_case("wav"))
}

fn process_one(
    vocoder: &Vocoder,
    dsp: Option<&AeroDsp>,
    in_path: &Path,
    out_wav: &Path,
    f0_path: Option<&Path>,
    feat_save_path: Option<&Path>,
    cli: &Cli,
    ext_noise: Option<&[f32]>,
) -> Result<()> {
    let t_dsp0 = Instant::now();
    let (frames, f72, dsp_ms) = if is_wav_path(in_path) {
        let dsp_eng = dsp.ok_or_else(|| anyhow::anyhow!("AeroDsp not initialized for WAV input"))?;
        let ext_f0 = match f0_path {
            Some(p) if p.is_file() => Some(aero_dsp::npy::read_npy_1d_f32(p)?),
            _ => None,
        };
        let dsp_opts = DspOptions {
            pitch_shift_semitones: cli.pitch_shift,
            ..DspOptions::default()
        };
        let feat = dsp_eng.extract_wav_file(in_path, ext_f0.as_deref(), &dsp_opts)?;
        if let Some(fp) = feat_save_path {
            aero_dsp::npy::write_npy_final72(fp, feat.frames, &feat.final72)?;
        }
        (feat.frames, feat.final72, t_dsp0.elapsed().as_secs_f64() * 1000.0)
    } else {
        let (frames, mut f72) = read_npy_final72(in_path)?;
        if cli.pitch_shift.abs() >= 1.0e-5 {
            shift_final72_pitch(&mut f72, frames, cli.pitch_shift);
        }
        (frames, f72, 0.0)
    };

    let opts = SynthesisOptions {
        seed: cli.seed,
        loudness_db: cli.loudness_db,
        tension: cli.tension,
        breathiness: cli.breathiness,
        voicing: cli.voicing,
        gender: cli.gender,
        growl: cli.growl,
        external_noise8: ext_noise,
    };

    let t0 = Instant::now();
    let res = vocoder.synthesize(&f72, frames, &opts)?;
    let voc_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let dur_sec = (res.waveform.len() as f64) / (res.sample_rate as f64);

    save_wav(out_wav, &res.waveform, res.sample_rate, cli.float32_wav)?;
    if cli.save_planes {
        let stem = out_wav.file_stem().and_then(|s| s.to_str()).unwrap_or("out");
        let parent = out_wav.parent().unwrap_or_else(|| Path::new("."));
        save_wav(&parent.join(format!("{}_plane_a.wav", stem)), &res.plane_a, res.sample_rate, cli.float32_wav)?;
        save_wav(&parent.join(format!("{}_plane_b.wav", stem)), &res.plane_b, res.sample_rate, cli.float32_wav)?;
    }

    if dsp_ms > 0.0 {
        let tot_s = (dsp_ms + voc_ms) / 1000.0;
        println!(
            "[nhv-infer] {} -> {} | {:.2}s audio | preprocess={:.1} ms + vocoder={:.1} ms (total {:.1}x real-time)",
            in_path.file_name().and_then(|s| s.to_str()).unwrap_or(""),
            out_wav.display(),
            dur_sec,
            dsp_ms,
            voc_ms,
            dur_sec / tot_s.max(1.0e-9),
        );
    } else {
        println!(
            "[nhv-infer] {} -> {} | {:.2}s audio rendered in {:.1} ms ({:.1}x real-time)",
            in_path.file_name().and_then(|s| s.to_str()).unwrap_or(""),
            out_wav.display(),
            dur_sec,
            voc_ms,
            dur_sec / (voc_ms / 1000.0).max(1.0e-9),
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    if cli.threads > 0 {
        let _ = rayon::ThreadPoolBuilder::new().num_threads(cli.threads).build_global();
    }

    let model_path = resolve_default_vocoder(cli.model.clone())?;
    let t_load = Instant::now();
    let vocoder = Vocoder::load(&model_path)?;
    println!(
        "[nhv-infer] Loaded {} (quant={}, step={}) in {:.1} ms",
        model_path.display(),
        vocoder.quant,
        vocoder.step,
        t_load.elapsed().as_secs_f64() * 1000.0,
    );

    let ext_noise = if let Some(ref np) = cli.noise_npy {
        Some(read_flat_f32_npy(np)?)
    } else {
        None
    };

    if cli.input.is_dir() {
        std::fs::create_dir_all(&cli.output)?;
        let mut entries: Vec<PathBuf> = std::fs::read_dir(&cli.input)?
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| {
                p.extension()
                    .and_then(|s| s.to_str())
                    .map_or(false, |e| e.eq_ignore_ascii_case("npy") || e.eq_ignore_ascii_case("wav"))
            })
            .collect();
        entries.sort();
        if entries.is_empty() {
            bail!("No .wav or .npy files found in directory {}", cli.input.display());
        }
        let needs_dsp = entries.iter().any(|p| is_wav_path(p));
        let dsp = if needs_dsp {
            let sep_p = resolve_default_separator(cli.sep_model.clone())?;
            let t_s = Instant::now();
            let d = AeroDsp::with_separator(&sep_p)?;
            println!(
                "[nhv-infer] Loaded AeroDSP + AeroSep ({}) in {:.1} ms",
                sep_p.display(),
                t_s.elapsed().as_secs_f64() * 1000.0
            );
            Some(d)
        } else {
            None
        };

        for p in entries {
            let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("utt");
            let out_p = cli.output.join(format!("{}.wav", stem));
            let f0_p = cli.f0.as_ref().map(|d| d.join(format!("{}.npy", stem)));
            let feat_p = cli.save_features.as_ref().map(|d| d.join(format!("{}.npy", stem)));
            process_one(
                &vocoder,
                dsp.as_ref(),
                &p,
                &out_p,
                f0_p.as_deref(),
                feat_p.as_deref(),
                &cli,
                ext_noise.as_deref(),
            )?;
        }
    } else {
        let dsp = if is_wav_path(&cli.input) {
            let sep_p = resolve_default_separator(cli.sep_model.clone())?;
            let t_s = Instant::now();
            let d = AeroDsp::with_separator(&sep_p)?;
            println!(
                "[nhv-infer] Loaded AeroDSP + AeroSep ({}) in {:.1} ms",
                sep_p.display(),
                t_s.elapsed().as_secs_f64() * 1000.0
            );
            Some(d)
        } else {
            None
        };
        process_one(
            &vocoder,
            dsp.as_ref(),
            &cli.input,
            &cli.output,
            cli.f0.as_deref(),
            cli.save_features.as_deref(),
            &cli,
            ext_noise.as_deref(),
        )?;
    }
    Ok(())
}
