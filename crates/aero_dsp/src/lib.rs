pub mod glottal;
pub mod npy;
pub mod pitch;
pub mod spectral;

use crate::glottal::{
    apply_lip_radiation, lf_glottal_spectrum_mag, smooth_rd_contour, GlottalRdSolver, LfShape,
};
use crate::pitch::{
    estimate_f0_200hz_harmonic, interpolate_continuous_f0, pitch_period_autocorr,
    refine_f0_instantaneous,
};
use crate::spectral::{
    analyze_aperiodic_psd, analyze_harmonic_partials, compute_harmonic_envelope_db,
    estimate_f0_slope, freq_to_mel, linear_interp1d, mel_to_freq, MelDctProjector,
};
use aerosep::{wav, SeparationOptions, Separator};
use anyhow::{bail, Result};
use rayon::prelude::*;
use realfft::RealFftPlanner;
use std::path::Path;

pub const SAMPLE_RATE: u32 = 48_000;
pub const HOP_SIZE: usize = 240;
pub const FINAL72_DIM: usize = 72;
pub const ORDER_SPEC: usize = 64;
pub const ORDER_BAP: usize = 5;

#[derive(Debug, Clone)]
pub struct DspOptions {
    pub f0_min: f64,
    pub f0_max: f64,
    pub refine_f0: bool,
    /// Optional formant-preserving pitch shift in semitones applied to `final72[:, 1]` (`default: 0.0`).
    pub pitch_shift_semitones: f32,
}

impl Default for DspOptions {
    fn default() -> Self {
        Self {
            f0_min: 50.0,
            f0_max: 1200.0,
            refine_f0: true,
            pitch_shift_semitones: 0.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ExtractedFeatures {
    pub frames: usize,
    /// Contiguous row-major `[frames, 72]` acoustic feature matrix for `AeroNHV`.
    pub final72: Vec<f32>,
    /// Voiced `200 Hz` F0 contour (`0.0` on unvoiced frames).
    pub f0_voiced_hz: Vec<f32>,
    /// Standardized `48,000 Hz` `hop = 240`-aligned input waveform.
    pub wav_48k: Vec<f32>,
    /// AeroSep-isolated `48,000 Hz` harmonic waveform.
    pub harmonic_48k: Vec<f32>,
}

/// Apply formant-preserving pitch transposition (in semitones) directly to a `[frames, 72]` feature buffer.
pub fn shift_final72_pitch(final72: &mut [f32], frames: usize, semitones: f32) {
    if semitones.abs() < 1.0e-5 {
        return;
    }
    let ratio = 2.0f32.powf(semitones / 12.0);
    for t in 0..frames {
        let idx = t * FINAL72_DIM + 1;
        if idx < final72.len() && final72[idx] > 0.0 {
            final72[idx] = (final72[idx] * ratio).clamp(35.0, 1800.0);
        }
    }
}

/// Pure-Rust `48 kHz / 200 Hz` inference acoustic preprocessor built on `AeroSep` for `AeroNHV`.
pub struct AeroDsp {
    separator: Option<Separator>,
    faxis: Vec<f64>,
    melaxis: Vec<f64>,
    dct_proj: MelDctProjector,
    rd_solver: GlottalRdSolver,
}

impl AeroDsp {
    const NSPEC: usize = 1025;
    const NFFT: usize = 2048;
    const NPSD: usize = 256;
    const MAX_HARMONICS: usize = 480;
    const LIP_RADIUS_CM: f64 = 1.5;

    /// Construct a standalone DSP encoder (requires caller-supplied `harmonic_48k`, or attach `AeroSep` via `with_separator`).
    pub fn new_encoder_only() -> Self {
        let fnyq = 24_000.0;
        let faxis: Vec<f64> = (0..Self::NSPEC)
            .map(|i| fnyq * 2.0 * (i as f64) / (Self::NFFT as f64))
            .collect();
        let m_lo = freq_to_mel(50.0);
        let m_hi = freq_to_mel(fnyq);
        let melaxis: Vec<f64> = (0..Self::NSPEC)
            .map(|i| mel_to_freq(m_lo + (m_hi - m_lo) * (i as f64) / (Self::NSPEC as f64)))
            .collect();

        Self {
            separator: None,
            faxis,
            melaxis,
            dct_proj: MelDctProjector::new(Self::NSPEC - 1, ORDER_SPEC),
            rd_solver: GlottalRdSolver::new(64, 80),
        }
    }

    /// Construct a full end-to-end Pure-Rust preprocessor loading an `AeroSep` `.aspm` model.
    pub fn with_separator(aerosep_model_path: &Path) -> Result<Self> {
        let sep = Separator::load(aerosep_model_path)?;
        Ok(Self::from_separator(sep))
    }

    /// Wrap an already-loaded `aerosep::Separator`.
    pub fn from_separator(sep: Separator) -> Self {
        let mut dsp = Self::new_encoder_only();
        dsp.separator = Some(sep);
        dsp
    }

    pub fn has_separator(&self) -> bool {
        self.separator.is_some()
    }

    /// Pad or trim a 48kHz mono waveform to an exact multiple of `HOP_SIZE = 240`.
    pub fn align_48k_hop(samples: &[f32], src_sr: u32) -> Vec<f32> {
        let mut w48 = if src_sr == SAMPLE_RATE {
            samples.to_vec()
        } else {
            wav::resample_sinc_mono(samples, src_sr, SAMPLE_RATE)
        };
        if w48.is_empty() {
            return vec![0.0; HOP_SIZE];
        }
        let rem = w48.len() % HOP_SIZE;
        if rem != 0 {
            w48.resize(w48.len() + (HOP_SIZE - rem), 0.0);
        }
        w48
    }

    /// Read any WAV file (`16k / 24k / 44.1k / 48k`, mono/stereo) and extract `[frames, 72]` features.
    pub fn extract_wav_file(
        &self,
        wav_path: &Path,
        external_f0_200hz: Option<&[f32]>,
        opts: &DspOptions,
    ) -> Result<ExtractedFeatures> {
        let (raw, sr) = wav::read_wav_mono_f32(wav_path)?;
        self.extract_samples(&raw, sr, external_f0_200hz, opts)
    }

    /// Extract `[frames, 72]` features from in-memory audio samples (any sample rate) using `AeroSep`.
    pub fn extract_samples(
        &self,
        samples: &[f32],
        sample_rate: u32,
        external_f0_200hz: Option<&[f32]>,
        opts: &DspOptions,
    ) -> Result<ExtractedFeatures> {
        let sep = self.separator.as_ref().ok_or_else(|| {
            anyhow::anyhow!("AeroDsp has no loaded AeroSep model; initialize via `AeroDsp::with_separator`")
        })?;
        let wav_48k = Self::align_48k_hop(samples, sample_rate);
        let nfrm = wav_48k.len() / HOP_SIZE;

        // Normalize optional external F0 length to `nfrm`
        let ext_f0: Option<Vec<f32>> = external_f0_200hz.map(|f0| {
            let mut v = vec![0.0f32; nfrm];
            let n_copy = f0.len().min(nfrm);
            v[..n_copy].copy_from_slice(&f0[..n_copy]);
            v
        });

        // Separate harmonic & breath via Pure-Rust AeroSep (F0-guided if provided, blind otherwise)
        let sep_out = sep.separate(
            &wav_48k,
            ext_f0.as_deref(),
            &SeparationOptions {
                f0_hop_size: HOP_SIZE,
                ..SeparationOptions::default()
            },
        )?;

        // Use caller F0 if supplied, otherwise run Pure-Rust CMNDF+Viterbi directly on isolated `harmonic`!
        let f0_coarse = match ext_f0 {
            Some(v) => v,
            None => estimate_f0_200hz_harmonic(
                &sep_out.harmonic,
                opts.f0_min,
                opts.f0_max,
                HOP_SIZE,
                SAMPLE_RATE as f64,
            ),
        };

        self.encode_from_separated(wav_48k, sep_out.harmonic, &f0_coarse, opts)
    }

    /// Encode `[frames, 72]` directly from `48 kHz` (`hop = 240` aligned) `wav_48k`, `harm_48k`, and `200 Hz` `f0_coarse`.
    pub fn encode_from_separated(
        &self,
        wav_48k: Vec<f32>,
        harm_48k: Vec<f32>,
        f0_coarse: &[f32],
        opts: &DspOptions,
    ) -> Result<ExtractedFeatures> {
        if wav_48k.is_empty() || wav_48k.len() % HOP_SIZE != 0 || wav_48k.len() != harm_48k.len() {
            bail!(
                "wav_48k ({}) and harm_48k ({}) must match and be multiples of {}",
                wav_48k.len(),
                harm_48k.len(),
                HOP_SIZE
            );
        }
        let nfrm = wav_48k.len() / HOP_SIZE;
        let fs = SAMPLE_RATE as f64;
        let fnyq = 0.5 * fs;

        // 1. Physical voicing verification against harmonic-to-noise ratio & pitch-period autocorrelation
        let mut frame_rms_h = vec![0.0f64; nfrm];
        let mut frame_sq_h = vec![0.0f64; nfrm];
        let mut frame_sq_n = vec![0.0f64; nfrm];
        let mut frame_hf_ratio = vec![0.0f64; nfrm];
        let mut max_rms_h = 0.0f64;

        for t in 0..nfrm {
            let s0 = t * HOP_SIZE;
            let s1 = s0 + HOP_SIZE;
            let (mut sq_w, mut sq_h, mut sq_n, mut sq_dw) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            let mut prev_w = if s0 > 0 { wav_48k[s0 - 1] as f64 } else { wav_48k[s0] as f64 };
            for (&w, &h) in wav_48k[s0..s1].iter().zip(harm_48k[s0..s1].iter()) {
                let wf = w as f64;
                let hf = h as f64;
                let nf = wf - hf;
                let dw = wf - prev_w;
                prev_w = wf;
                sq_w += wf * wf;
                sq_h += hf * hf;
                sq_n += nf * nf;
                sq_dw += dw * dw;
            }
            let rms_h = (sq_h / (HOP_SIZE as f64)).sqrt();
            frame_rms_h[t] = rms_h;
            frame_sq_h[t] = sq_h;
            frame_sq_n[t] = sq_n;
            frame_hf_ratio[t] = sq_dw / (sq_w + 1.0e-18);
            if rms_h > max_rms_h {
                max_rms_h = rms_h;
            }
        }

        let min_rms = (1.2e-4f64).max(max_rms_h * 0.003);
        let mut f0_gated = vec![0.0f32; nfrm];
        for t in 0..nfrm {
            let raw_f0 = f0_coarse.get(t).copied().unwrap_or(0.0);
            if raw_f0 >= (opts.f0_min as f32)
                && raw_f0 <= (opts.f0_max as f32)
                && frame_rms_h[t] > min_rms
                && frame_sq_h[t] > 0.22 * (frame_sq_n[t] + 1.0e-16)
                && frame_hf_ratio[t] < 0.55
            {
                let center = t * HOP_SIZE + HOP_SIZE / 2;
                let r_ac = pitch_period_autocorr(&wav_48k, center, raw_f0 as f64, fs)
                    .max(pitch_period_autocorr(&harm_48k, center, raw_f0 as f64, fs));
                if r_ac >= 0.38 {
                    f0_gated[t] = raw_f0;
                }
            }
        }

        // Suppress isolated 1–2 frame (5–10 ms) pitch blips surrounded by unvoiced audio
        if nfrm >= 4 {
            let mut t = 0usize;
            while t < nfrm {
                if f0_gated[t] > 0.0 {
                    let start = t;
                    while t < nfrm && f0_gated[t] > 0.0 {
                        t += 1;
                    }
                    if t - start <= 2 && start > 0 && t < nfrm {
                        for v in &mut f0_gated[start..t] {
                            *v = 0.0;
                        }
                    }
                } else {
                    t += 1;
                }
            }
        }

        let f0_voiced: Vec<f64> = if opts.refine_f0 {
            refine_f0_instantaneous(&harm_48k, fs, HOP_SIZE, &f0_gated)
                .into_iter()
                .map(|f| if f > 0.0 { f.clamp(opts.f0_min, opts.f0_max) } else { 0.0 })
                .collect()
        } else {
            f0_gated.iter().map(|&f| f as f64).collect()
        };

        let f0_positive = interpolate_continuous_f0(&f0_voiced, opts.f0_min, opts.f0_max, 200.0);
        let noise_48k: Vec<f32> = wav_48k
            .iter()
            .zip(harm_48k.iter())
            .map(|(&w, &h)| w - h)
            .collect();

        // 2. Parallel harmonic partial extraction + physical LF glottal `Rd` fitting
        let mut planner = RealFftPlanner::<f64>::new();
        let rd_rms_floor = (max_rms_h * 0.035).max(4.0e-4);

        let harm_rd_vec: Vec<(Vec<f64>, Option<f64>)> = (0..nfrm)
            .into_par_iter()
            .map(|t| {
                let f0 = f0_voiced[t];
                if f0 <= 0.0 {
                    return (Vec::new(), None);
                }
                let center = (t * HOP_SIZE) as isize;
                let slope = estimate_f0_slope(&f0_voiced, t, HOP_SIZE, fs);
                let ampl =
                    analyze_harmonic_partials(&harm_48k, center, fs, f0, slope, Self::MAX_HARMONICS, 4.0);
                if ampl.is_empty() {
                    return (Vec::new(), None);
                }
                let nh_target = (1800.0 / f0).round().clamp(5.0, 7.0) as usize;
                let nh_fit = ampl.len().min(nh_target).max(2.min(ampl.len()));
                let mut fit_sub = ampl[..nh_fit].to_vec();
                apply_lip_radiation(Self::LIP_RADIUS_CM, f0, &mut fit_sub, true);
                let rd_est = self.rd_solver.estimate_rd(&fit_sub).clamp(0.48, 2.05);
                let strong = if frame_rms_h[t] >= rd_rms_floor {
                    Some(rd_est)
                } else {
                    None
                };
                (ampl, strong)
            })
            .collect();

        let mut harm_ampls: Vec<Vec<f64>> = Vec::with_capacity(nfrm);
        let mut rd_anchors: Vec<(usize, f64)> = Vec::new();
        let mut strong_rds = Vec::new();
        for (t, (ampl, strong)) in harm_rd_vec.into_iter().enumerate() {
            if let Some(rd_v) = strong {
                rd_anchors.push((t, rd_v));
                strong_rds.push(rd_v);
            }
            harm_ampls.push(ampl);
        }

        let neutral_rd = if !strong_rds.is_empty() {
            strong_rds.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            strong_rds[strong_rds.len() / 2].clamp(0.80, 1.15)
        } else {
            0.95
        };

        let mut rd_pts = Vec::with_capacity(nfrm);
        let mut anchor_map = vec![None; nfrm];
        for (t, v) in rd_anchors {
            anchor_map[t] = Some(v);
        }
        for t in 0..nfrm {
            if let Some(v) = anchor_map[t] {
                rd_pts.push((t, v));
            } else if f0_voiced[t] <= 0.0 {
                let prev_u = t == 0 || f0_voiced[t - 1] <= 0.0;
                let next_u = t + 1 >= nfrm || f0_voiced[t + 1] <= 0.0;
                if prev_u && next_u {
                    rd_pts.push((t, neutral_rd));
                }
            }
        }

        let mut rd_interp = vec![neutral_rd; nfrm];
        if !rd_pts.is_empty() {
            for item in rd_interp.iter_mut().take(rd_pts[0].0 + 1) {
                *item = rd_pts[0].1;
            }
            for w in rd_pts.windows(2) {
                let (i0, v0) = w[0];
                let (i1, v1) = w[1];
                let span = (i1 - i0) as f64;
                for idx in i0..=i1 {
                    rd_interp[idx] = v0 + (v1 - v0) * ((idx - i0) as f64) / span;
                }
            }
            let last = *rd_pts.last().unwrap();
            for item in rd_interp.iter_mut().skip(last.0) {
                *item = last.1;
            }
        }
        let rd_smooth: Vec<f64> = smooth_rd_contour(&rd_interp, 6)
            .into_iter()
            .map(|r| r.clamp(0.20, 2.25))
            .collect();

        // 3. RTS Kalman residual breath PSD
        let noise_psds = analyze_aperiodic_psd(
            &wav_48k,
            &noise_48k,
            &f0_voiced,
            fs,
            HOP_SIZE,
            nfrm,
            Self::NPSD,
            &self.faxis,
            &mut planner,
        );

        // 4. Parallel per-frame encoding `[frames, 72]` = `[vuv(1), f0(1), rd(1), mel64(64), bap5(5)]`
        let mut final72 = vec![0.0f32; nfrm * FINAL72_DIM];
        let db_to_mag = std::f64::consts::LN_10 / 20.0;
        const HARM_BAND_COMP: [f64; ORDER_BAP] = [1.00, 1.05, 1.45, 1.85, 1.95];
        const EPS_FLOOR: f64 = 1.5e-9;

        final72
            .par_chunks_mut(FINAL72_DIM)
            .enumerate()
            .for_each_init(
                || RealFftPlanner::<f64>::new(),
                |lp, (t, row)| {
                    let mut spec_psd = noise_psds[t].clone();
                    let mut log_int = vec![0.0f64; Self::NSPEC];
                    let mut mel_psd = vec![0.0f64; Self::NSPEC];
                    let f0 = f0_voiced[t];
                    let is_voiced = f0 > 0.0 && !harm_ampls[t].is_empty();

                    row[0] = if is_voiced { 1.0 } else { 0.0 };
                    row[1] = f0_positive[t];
                    row[2] = rd_smooth[t] as f32;

                    if is_voiced {
                        let rd = rd_smooth[t];
                        let mut ampl = harm_ampls[t].clone();
                        let nhar = ampl.len();
                        let har_freqs: Vec<f64> = (1..=nhar).map(|k| f0 * (k as f64)).collect();

                        let glott = LfShape::from_rd(rd, 1.0 / f0, 1.0);
                        let mut vs_ampl = lf_glottal_spectrum_mag(glott, &har_freqs);
                        let vs0 = vs_ampl[0].max(1.0e-12);
                        for i in 1..nhar {
                            vs_ampl[i] = (vs_ampl[i] / (((i + 1) as f64) * vs0)).max(1.0e-12);
                        }
                        vs_ampl[0] = 1.0;

                        apply_lip_radiation(Self::LIP_RADIUS_CM, f0, &mut ampl, true);
                        for i in 0..nhar {
                            ampl[i] = (ampl[i] / vs_ampl[i]).max(1.0e-12);
                        }

                        let vt_db = compute_harmonic_envelope_db(&ampl, f0 / fs, Self::NFFT, lp);
                        let lf_resp = lf_glottal_spectrum_mag(glott, &self.faxis);
                        let lf_f0 = lf_glottal_spectrum_mag(glott, &[f0])[0].max(1.0e-12);
                        let mut spec_env = vec![0.0f64; Self::NSPEC];
                        for j in 1..Self::NSPEC {
                            spec_env[j] = (vt_db[j] * db_to_mag).exp() * lf_resp[j] / lf_f0 * f0
                                / self.faxis[j].max(1.0e-6);
                        }
                        spec_env[0] = spec_env[1];
                        apply_lip_radiation(
                            Self::LIP_RADIUS_CM,
                            fnyq / (Self::NSPEC as f64),
                            &mut spec_env,
                            false,
                        );
                        for j in 1..Self::NSPEC {
                            spec_env[j] = spec_env[j] * spec_env[j] * 44_100.0 / 4.0 / f0;
                        }
                        spec_env[0] = spec_env[1];

                        for j in 0..Self::NSPEC {
                            spec_psd[j] += spec_env[j];
                        }

                        let n_bins = Self::NSPEC - 1;
                        for b in 0..ORDER_BAP {
                            let n0 = b * n_bins / ORDER_BAP;
                            let n1 = (b + 1) * n_bins / ORDER_BAP;
                            let band_max = spec_psd[n0..n1].iter().copied().fold(1.0e-18f64, f64::max);
                            let comp = HARM_BAND_COMP[b];
                            let mut ap_sum = 0.0f64;
                            let mut w_tot = 0.0f64;
                            for k in n0..n1 {
                                let h_eff = spec_env[k] * comp;
                                let tot_eff = (spec_psd[k] - spec_env[k]).max(0.0) + h_eff;
                                let ratio =
                                    ((h_eff + 0.08 * EPS_FLOOR) / (tot_eff + EPS_FLOOR)).clamp(0.0, 1.0);
                                let w_k = (spec_psd[k] / band_max).powf(0.30).clamp(0.03, 1.0);
                                ap_sum += w_k * (1.0 - ratio);
                                w_tot += w_k;
                            }
                            row[3 + ORDER_SPEC + b] =
                                (ap_sum / w_tot.max(1.0e-12)).clamp(1.0e-3, 0.999) as f32;
                        }
                    } else {
                        for b in 0..ORDER_BAP {
                            row[3 + ORDER_SPEC + b] = 1.0;
                        }
                    }

                    for j in 0..Self::NSPEC {
                        log_int[j] = 0.5 * spec_psd[j].max(1.0e-24).ln();
                    }
                    linear_interp1d(&self.faxis, &log_int, &self.melaxis, &mut mel_psd);
                    self.dct_proj.project(&mel_psd, &mut row[3..3 + ORDER_SPEC]);
                },
            );

        // Light 1-pass `[0.2, 0.6, 0.2]` intra-voiced BAP5 de-jitter
        if nfrm >= 5 {
            let mut bap_prev = vec![[0.0f32; ORDER_BAP]; nfrm];
            for (t, slot) in bap_prev.iter_mut().enumerate() {
                let base = t * FINAL72_DIM + 3 + ORDER_SPEC;
                slot.copy_from_slice(&final72[base..base + ORDER_BAP]);
            }
            for t in 1..(nfrm - 1) {
                let v0 = final72[(t - 1) * FINAL72_DIM] >= 0.5;
                let v1 = final72[t * FINAL72_DIM] >= 0.5;
                let v2 = final72[(t + 1) * FINAL72_DIM] >= 0.5;
                if v0 && v1 && v2 {
                    let base = t * FINAL72_DIM + 3 + ORDER_SPEC;
                    for b in 0..ORDER_BAP {
                        final72[base + b] = (0.20 * bap_prev[t - 1][b]
                            + 0.60 * bap_prev[t][b]
                            + 0.20 * bap_prev[t + 1][b])
                            .clamp(1.0e-5, 1.0);
                    }
                }
            }
        }

        if opts.pitch_shift_semitones.abs() >= 1.0e-5 {
            shift_final72_pitch(&mut final72, nfrm, opts.pitch_shift_semitones);
        }

        let f0_voiced_hz = f0_voiced.into_iter().map(|v| v as f32).collect();
        Ok(ExtractedFeatures {
            frames: nfrm,
            final72,
            f0_voiced_hz,
            wav_48k,
            harmonic_48k: harm_48k,
        })
    }
}
