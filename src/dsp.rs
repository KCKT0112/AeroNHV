use crate::format::NhvmArchive;
use anyhow::Result;
use rayon::prelude::*;
use realfft::num_complex::Complex;
use realfft::RealFftPlanner;
use std::f32::consts::PI;

pub const NHV_SAMPLE_RATE: usize = 48_000;
pub const NHV_HOP_SIZE: usize = 240;
pub const NHV_FRAME_PERIOD: f32 = 0.005;
pub const NHV_MAX_HARMONICS: usize = 480;
pub const NHV_QUANTA_PER_FRAME: usize = 30;
pub const NHV_QUANTUM_WIDTH: usize = 8;

pub const LTV_SPECTRAL_WIDTH: usize = 512;
pub const LTV_HOP_SIZE: usize = 240;
pub const LTV_ANALYSIS_SIZE: usize = 480;
pub const LTV_FFT_SIZE: usize = 1024;
pub const LTV_ANALYSIS_OFFSET: usize = 272;
pub const LTV_OUTPUT_DELAY: usize = 512;
pub const LTV_EDGE_FADE: usize = 16;

pub const PQMF_CHANNELS: usize = 8;
pub const PQMF_HOP_SIZE: usize = 8;
pub const PQMF_KERNEL_SIZE: usize = 65;

pub struct InputRemap {
    pub lower: Vec<f32>,
    pub upper: Vec<f32>,
    pub norm_lo: f32,
    pub norm_hi: f32,
}

impl InputRemap {
    pub fn from_archive(ar: &NhvmArchive) -> Result<Self> {
        let nr = ar.get_1d("input_remap.normalized_range", 2)?;
        Ok(Self {
            lower: ar.get_1d("input_remap.physical_lower", 72)?,
            upper: ar.get_1d("input_remap.physical_upper", 72)?,
            norm_lo: nr[0],
            norm_hi: nr[1],
        })
    }

    pub fn normalize(&self, final72: &[f32], frames: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; frames * 72];
        let n_span = self.norm_hi - self.norm_lo;
        for t in 0..frames {
            let src = &final72[t * 72..(t + 1) * 72];
            let dst = &mut out[t * 72..(t + 1) * 72];
            for c in 0..72 {
                let v = if c == 1 { src[1].max(1.0).ln() } else { src[c] };
                let lo = self.lower[c];
                let hi = self.upper[c];
                let span = (hi - lo).max(1.0e-8);
                let unit = ((v.clamp(lo, hi) - lo) / span).clamp(0.0, 1.0);
                dst[c] = self.norm_lo + unit * n_span;
            }
        }
        out
    }
}

pub fn accumulate_phase_cycles(f0_hz: &[f32]) -> Vec<f64> {
    let mut out = Vec::with_capacity(f0_hz.len());
    let mut acc = 0.0f64;
    for &f0 in f0_hz {
        acc += (f0 * NHV_FRAME_PERIOD) as f64;
        out.push(acc);
    }
    out
}

pub struct BlitGlottalSource {
    pub keys: Vec<f32>,          // [256]
    pub params: Vec<[f32; 5]>,   // [256, 5]
    pub base_window: Vec<f32>,   // [480]
    pub log_window_scale: f32,
}

impl BlitGlottalSource {
    pub fn from_archive(ar: &NhvmArchive) -> Result<Self> {
        let keys = ar.get_1d("lf_table.keys", 256)?;
        let p_flat = ar.get_1d("lf_table.params", 256 * 5)?;
        let mut params = Vec::with_capacity(256);
        for ch in p_flat.chunks_exact(5) {
            params.push([ch[0], ch[1], ch[2], ch[3], ch[4]]);
        }
        let mut base_window = Vec::with_capacity(2 * NHV_HOP_SIZE);
        for pos in 0..(2 * NHV_HOP_SIZE) {
            base_window.push(0.5 * (1.0 - (PI * (pos as f32) / (NHV_HOP_SIZE as f32)).cos()));
        }
        let log_window_scale = ar.get_scalar("lf_source.log_window_scale")?;
        Ok(Self {
            keys,
            params,
            base_window,
            log_window_scale,
        })
    }

    #[inline]
    pub fn lookup(&self, rd: f32) -> [f32; 5] {
        let clipped = rd.clamp(self.keys[0], self.keys[255]);
        let right = self
            .keys
            .partition_point(|&k| k < clipped)
            .clamp(1, 255);
        let left = right - 1;
        let lo = self.keys[left];
        let hi = self.keys[right];
        let alpha = (clipped - lo) / (hi - lo).max(1.0e-8);
        let pl = &self.params[left];
        let pr = &self.params[right];
        let mut rec = [0.0f32; 5];
        for i in 0..5 {
            rec[i] = pl[i] + alpha * (pr[i] - pl[i]);
        }
        rec
    }

    #[inline]
    pub fn harmonic_transfer(rec: &[f32; 5], freq_hz: f32) -> (f32, f32) {
        let te = rec[0] * NHV_FRAME_PERIOD;
        let tp = rec[1] * NHV_FRAME_PERIOD;
        let ta = rec[2] * NHV_FRAME_PERIOD;
        let ee = rec[3].exp();
        let alpha = rec[4].exp();

        let w0 = PI / tp.max(1.0e-7);
        let (sine, cosine) = (te * w0).sin_cos();
        let exp_te = (te * alpha).exp();
        let omega = freq_hz.max(0.1) * (6.2831855 / 0.5);
        let om2 = omega * omega;

        let denom_re = alpha * alpha - om2 - w0 * w0;
        let denom_im = -2.0 * omega * alpha;
        let denom_inv = 1.0 / (denom_re * denom_re + denom_im * denom_im).max(1.0e-30);

        let first_scale = -1.0 / (sine * exp_te);
        let first_re = first_scale * denom_re * denom_inv;
        let first_im = -first_scale * denom_im * denom_inv;

        let env_re = alpha * sine - w0 * cosine;
        let env_im = -omega * sine;
        let (rot_s, rot_c) = (-omega * te).sin_cos();
        let er_c = exp_te * rot_c;
        let er_s = exp_te * rot_s;

        let u_re = w0 + (env_re * er_c - env_im * er_s);
        let u_im = env_re * er_s + env_im * er_c;
        let t1_re = first_re * u_re - first_im * u_im;
        let t1_im = first_re * u_im + first_im * u_re;

        let ta_ee = ta * ee;
        let return_rate = (1.0 - ta_ee) * ee;
        let rd_re = -ta_ee * om2;
        let rd_im = ta_ee * ee * omega;
        let rd_inv = 1.0 / (rd_re * rd_re + rd_im * rd_im).max(1.0e-30);
        let rrot_re = (rot_c * rd_re + rot_s * rd_im) * rd_inv;
        let rrot_im = (rot_s * rd_re - rot_c * rd_im) * rd_inv;

        let (ret_re, ret_im) = if return_rate >= 1.0 {
            let return_angle = (NHV_FRAME_PERIOD - te) * (-omega);
            (
                return_rate * (1.0 - return_angle.cos()),
                -return_rate * return_angle.sin() - ta_ee * omega,
            )
        } else {
            (0.0, -ta_ee * omega)
        };

        let re = t1_re + (rrot_re * ret_re - rrot_im * ret_im);
        let im = t1_im + (rrot_re * ret_im + rrot_im * ret_re);
        let mag_sq = re * re + im * im;
        let amp = (mag_sq + 1.0e-24).sqrt();
        let phase = if mag_sq > 1.0e-24 { im.atan2(re) } else { 0.0 };
        (amp, phase)
    }

    pub fn timbre_profile_log_mag(&self, shape: f32, harm_ord: &[f32], out: &mut [f32]) {
        let rec = self.lookup(shape);
        let (ref_amp, _) = Self::harmonic_transfer(&rec, 200.0);
        let ref_safe = ref_amp.max(1.0e-12);
        for (i, &ho) in harm_ord.iter().enumerate() {
            let (amp, _) = Self::harmonic_transfer(&rec, ho);
            out[i] = (amp.max(1.0e-12) / ref_safe).ln();
        }
    }

    pub fn synthesize(&self, f0_hz: &[f32], rd_like: &[f32], voiced: &[bool], phase_cycles: &[f64]) -> Vec<f32> {
        let frames = f0_hz.len();
        if frames == 0 {
            return Vec::new();
        }
        const K_LUT: usize = 8192;
        let gain = self.log_window_scale.clamp(-10.0, 2.0).exp();
        let mut w_frames = vec![0.0f32; frames * 2 * NHV_HOP_SIZE];

        w_frames
            .par_chunks_mut(64 * 2 * NHV_HOP_SIZE)
            .enumerate()
            .for_each(|(c_idx, chunk)| {
                let start_t = c_idx * 64;
                let n_f = chunk.len() / (2 * NHV_HOP_SIZE);
                let mut planner = RealFftPlanner::<f32>::new();
                let c2r = planner.plan_fft_inverse(K_LUT);
                let mut spec = vec![Complex::new(0.0f32, 0.0f32); K_LUT / 2 + 1];
                let mut scratch = c2r.make_scratch_vec();
                let mut lut = vec![0.0f32; K_LUT];
                let mut lut_pad = vec![0.0f32; K_LUT + 4];

                for f in 0..n_f {
                    let t = start_t + f;
                    let f0 = f0_hz[t];
                    let v = voiced[t] && f0 > 0.0;
                    let dst = &mut chunk[f * 2 * NHV_HOP_SIZE..(f + 1) * 2 * NHV_HOP_SIZE];
                    if !v {
                        dst.fill(0.0);
                        continue;
                    }
                    let freq_safe = f0.max(1.0);
                    let count = ((NHV_SAMPLE_RATE as f32 / (2.0 * freq_safe)) as usize).min(NHV_MAX_HARMONICS);
                    if count == 0 {
                        dst.fill(0.0);
                        continue;
                    }

                    let rec = self.lookup(rd_like[t]);
                    let (ref_mag, _) = Self::harmonic_transfer(&rec, 200.0);
                    let inv_ref = 1.0 / ref_mag.max(1.0e-12);
                    let (_, ph1) = Self::harmonic_transfer(&rec, 100.0);

                    let ph_frac = (phase_cycles[t] % 1.0) as f32;
                    let prev_phase = ph_frac - NHV_FRAME_PERIOD * f0;

                    spec.fill(Complex::new(0.0, 0.0));
                    for h in 1..=count {
                        let hf = h as f32;
                        let (mag_raw, ph_raw) = Self::harmonic_transfer(&rec, 100.0 * hf);
                        let mag = mag_raw * inv_ref * 0.5; // realfft c2r is unnormalized (cancels 8192 factor!)
                        let adj_ph = ph_raw - ph1 * hf + (2.0 * PI) * hf * prev_phase;
                        let (s, c) = adj_ph.sin_cos();
                        spec[h] = Complex::new(mag * c, mag * s);
                    }
                    c2r.process_with_scratch(&mut spec, &mut lut, &mut scratch)
                        .expect("8192-pt c2r failed");

                    lut_pad[0] = lut[K_LUT - 1];
                    lut_pad[1..=K_LUT].copy_from_slice(&lut);
                    lut_pad[K_LUT + 1] = lut[0];
                    lut_pad[K_LUT + 2] = lut[1];
                    lut_pad[K_LUT + 3] = lut[2];

                    let scale = (NHV_SAMPLE_RATE as f32) * 0.1 / ((count as f32) * freq_safe);
                    let step_pos = f0.max(0.0) * ((K_LUT as f32) / (NHV_SAMPLE_RATE as f32));

                    for s_idx in 0..(2 * NHV_HOP_SIZE) {
                        let pos = ((s_idx as f32) * step_pos).rem_euclid(K_LUT as f32);
                        let idx0 = (pos as usize).min(K_LUT - 1);
                        let frac = pos - (idx0 as f32);
                        let p0 = lut_pad[idx0];
                        let p1 = lut_pad[idx0 + 1];
                        let p2 = lut_pad[idx0 + 2];
                        let p3 = lut_pad[idx0 + 3];
                        let c1 = -p0 * (1.0 / 3.0) - 0.5 * p1 + p2 - p3 * (1.0 / 6.0);
                        let c2 = 0.5 * (p0 + p2) - p1;
                        let c3 = 0.5 * (p1 - p2) + (p3 - p0) * (1.0 / 6.0);
                        let val = scale * (p1 + frac * (c1 + frac * (c2 + frac * c3)));
                        dst[s_idx] = val * gain * self.base_window[s_idx];
                    }
                }
            });

        let mut lf240 = vec![0.0f32; frames * NHV_HOP_SIZE];
        for t in 0..frames {
            let right = &w_frames[t * 2 * NHV_HOP_SIZE + NHV_HOP_SIZE..(t + 1) * 2 * NHV_HOP_SIZE];
            let dst = &mut lf240[t * NHV_HOP_SIZE..(t + 1) * NHV_HOP_SIZE];
            dst.copy_from_slice(right);
            if t + 1 < frames {
                let next_left = &w_frames[(t + 1) * 2 * NHV_HOP_SIZE..(t + 1) * 2 * NHV_HOP_SIZE + NHV_HOP_SIZE];
                for i in 0..NHV_HOP_SIZE {
                    dst[i] += next_left[i];
                }
            }
        }
        lf240
    }
}

pub struct HarmonicModulator {
    pub ratios: [f32; 5],
    pub bias: f32,
    pub window: Vec<f32>,
}

impl HarmonicModulator {
    pub fn from_archive(ar: &NhvmArchive) -> Result<Self> {
        let r = ar.get_1d("harmonic_mod.additive_ratios", 5)?;
        let bias = ar.get_scalar("harmonic_mod.additive_source_bias")?;
        let mut window = Vec::with_capacity(2 * NHV_HOP_SIZE);
        for pos in 0..(2 * NHV_HOP_SIZE) {
            window.push(0.5 * (1.0 - (PI * (pos as f32) / (NHV_HOP_SIZE as f32)).cos()));
        }
        Ok(Self {
            ratios: [r[0], r[1], r[2], r[3], r[4]],
            bias,
            window,
        })
    }

    pub fn synthesize(&self, f0_hz: &[f32], phase_cycles: &[f64], control10: &[f32], lf240: &[f32]) -> Vec<f32> {
        let frames = f0_hz.len();
        let mut w_frames = vec![0.0f32; frames * 2 * NHV_HOP_SIZE];
        for t in 0..frames {
            let ctrl = &control10[t * 10..(t + 1) * 10];
            let f0 = f0_hz[t];
            let ph_c = phase_cycles[t];
            let mut amps = [0.0f32; 5];
            let mut init_ph = [0.0f32; 5];
            let mut adv = [0.0f32; 5];
            for k in 0..5 {
                amps[k] = ctrl[k].exp();
                init_ph[k] = ctrl[5 + k] + ((ph_c * (self.ratios[k] as f64)) as f32) * 6.2831855;
                adv[k] = f0 * self.ratios[k] * (6.2831855 / (NHV_SAMPLE_RATE as f32));
            }
            let dst = &mut w_frames[t * 2 * NHV_HOP_SIZE..(t + 1) * 2 * NHV_HOP_SIZE];
            for s in 0..(2 * NHV_HOP_SIZE) {
                let offset = (s as f32) - (NHV_HOP_SIZE as f32);
                let mut sum = 0.0f32;
                for k in 0..5 {
                    sum = amps[k].mul_add((init_ph[k] + offset * adv[k]).cos(), sum);
                }
                dst[s] = sum * self.window[s];
            }
        }

        let mut out = vec![0.0f32; frames * NHV_HOP_SIZE];
        for t in 0..frames {
            let right = &w_frames[t * 2 * NHV_HOP_SIZE + NHV_HOP_SIZE..(t + 1) * 2 * NHV_HOP_SIZE];
            let src = &lf240[t * NHV_HOP_SIZE..(t + 1) * NHV_HOP_SIZE];
            let dst = &mut out[t * NHV_HOP_SIZE..(t + 1) * NHV_HOP_SIZE];
            for i in 0..NHV_HOP_SIZE {
                let next_l = if t + 1 < frames {
                    w_frames[(t + 1) * 2 * NHV_HOP_SIZE + i]
                } else {
                    0.0
                };
                dst[i] = src[i] * (right[i] + next_l + self.bias);
            }
        }
        out
    }
}

pub struct PqmfFilterbank8x65 {
    pub ana_kernels: Vec<f32>, // [8, 65]
    pub syn_kernels: Vec<f32>, // [8, 65]
}

impl PqmfFilterbank8x65 {
    pub fn from_archive(ar: &NhvmArchive) -> Result<Self> {
        Ok(Self {
            ana_kernels: ar.get_1d("aspiration_core.filterbank.analysis_kernels", 8 * 65)?,
            syn_kernels: ar.get_1d("aspiration_core.filterbank.synthesis_kernels", 8 * 65)?,
        })
    }

    pub fn analyze(&self, waveform_flat: &[f32], frames: usize) -> Vec<f32> {
        let n_quanta = frames * NHV_QUANTA_PER_FRAME;
        let pad_l = 33usize;
        let pad_r = 32usize;
        let mut padded = vec![0.0f32; pad_l + waveform_flat.len() + pad_r];
        padded[pad_l..pad_l + waveform_flat.len()].copy_from_slice(waveform_flat);

        let mut out = vec![0.0f32; n_quanta * PQMF_CHANNELS];
        out.par_chunks_mut(256 * PQMF_CHANNELS)
            .enumerate()
            .for_each(|(c_idx, chunk)| {
                let start_q = c_idx * 256;
                let n_q = chunk.len() / PQMF_CHANNELS;
                for q in 0..n_q {
                    let tq = start_q + q;
                    let win = &padded[tq * PQMF_HOP_SIZE..tq * PQMF_HOP_SIZE + PQMF_KERNEL_SIZE];
                    let dst = &mut chunk[q * PQMF_CHANNELS..(q + 1) * PQMF_CHANNELS];
                    for b in 0..PQMF_CHANNELS {
                        let kw = &self.ana_kernels[b * PQMF_KERNEL_SIZE..(b + 1) * PQMF_KERNEL_SIZE];
                        let mut acc = 0.0f32;
                        for k in 0..PQMF_KERNEL_SIZE {
                            acc = win[k].mul_add(kw[k], acc);
                        }
                        dst[b] = acc;
                    }
                }
            });
        out
    }

    pub fn synthesize(&self, subband_frames: &[f32], frames: usize) -> Vec<f32> {
        let n_quanta = frames * NHV_QUANTA_PER_FRAME;
        let t_out = frames * NHV_HOP_SIZE;
        if n_quanta == 0 {
            return Vec::new();
        }
        let mut out = vec![0.0f32; t_out + PQMF_KERNEL_SIZE];

        // Edge quanta q = 0..4 clamped to position 0
        let edge_q = n_quanta.min(4);
        let mut edge_sum = [0.0f32; PQMF_CHANNELS];
        for q in 0..edge_q {
            for b in 0..PQMF_CHANNELS {
                edge_sum[b] += subband_frames[q * PQMF_CHANNELS + b];
            }
        }
        for b in 0..PQMF_CHANNELS {
            let s = edge_sum[b];
            let kw = &self.syn_kernels[b * PQMF_KERNEL_SIZE..(b + 1) * PQMF_KERNEL_SIZE];
            for k in 0..PQMF_KERNEL_SIZE {
                out[k] = s.mul_add(kw[k], out[k]);
            }
        }

        // Quanta q >= 4 placed at 8 * (q - 4)
        for q in 4..n_quanta {
            let base_idx = (q - 4) * PQMF_HOP_SIZE;
            let sq = &subband_frames[q * PQMF_CHANNELS..(q + 1) * PQMF_CHANNELS];
            let dst = &mut out[base_idx..base_idx + PQMF_KERNEL_SIZE];
            for b in 0..PQMF_CHANNELS {
                let s = sq[b];
                let kw = &self.syn_kernels[b * PQMF_KERNEL_SIZE..(b + 1) * PQMF_KERNEL_SIZE];
                for k in 0..PQMF_KERNEL_SIZE {
                    dst[k] = s.mul_add(kw[k], dst[k]);
                }
            }
        }
        out.truncate(t_out);
        out
    }
}

pub fn expand_conditioning_30x(frame_cond: &[f32], frames: usize, width: usize) -> Vec<f32> {
    if frames == 0 {
        return Vec::new();
    }
    let total_q = frames * NHV_QUANTA_PER_FRAME;
    let mut out = vec![0.0f32; total_q * width];
    let half = NHV_QUANTA_PER_FRAME / 2; // 15

    let first = &frame_cond[0..width];
    for q in 0..half {
        out[q * width..(q + 1) * width].copy_from_slice(first);
    }

    for t in 0..frames.saturating_sub(1) {
        let f0 = &frame_cond[t * width..(t + 1) * width];
        let f1 = &frame_cond[(t + 1) * width..(t + 2) * width];
        let base_q = half + t * NHV_QUANTA_PER_FRAME;
        for q in 0..NHV_QUANTA_PER_FRAME {
            let alpha = ((q as f32) + 0.5) / (NHV_QUANTA_PER_FRAME as f32);
            let dst = &mut out[(base_q + q) * width..(base_q + q + 1) * width];
            for c in 0..width {
                dst[c] = f0[c] + alpha * (f1[c] - f0[c]);
            }
        }
    }

    let last = &frame_cond[(frames - 1) * width..frames * width];
    let tail_start = total_q - (NHV_QUANTA_PER_FRAME - half);
    for q in tail_start..total_q {
        out[q * width..(q + 1) * width].copy_from_slice(last);
    }
    out
}

pub struct LtvControlArrays<'a> {
    pub f0_raw: &'a [f32],
    pub base_shape: &'a [f32],
    pub gender: &'a [f32],
    pub harmonic_control: Option<&'a [f32]>,
    pub growl_eq: Option<&'a [f32]>,
    pub aspiration_scale: Option<&'a [f32]>,
    pub aspiration_ratio: Option<&'a [f32]>,
    pub is_aspiration: bool,
}

pub struct LtvCepstralTransfer {
    pub hann480: Vec<f32>,
    pub w_low: Vec<f32>,
    pub w_high: Vec<f32>,
    pub edge_fade_scaled: Vec<f32>, // incorporates 1.0 / 1024.0!
    pub freq_axis512: Vec<f32>,
    pub growl_eq_unit: Vec<f32>,
}

impl LtvCepstralTransfer {
    pub fn new() -> Self {
        let mut hann480 = Vec::with_capacity(LTV_ANALYSIS_SIZE);
        for idx in 0..LTV_ANALYSIS_SIZE {
            hann480.push(0.5 * (1.0 - (2.0 * PI * (idx as f32) / (LTV_ANALYSIS_SIZE as f32)).cos()));
        }
        let w_low: Vec<f32> = (1..=257).map(|i| 10.0 / (i as f32)).collect();
        let w_high: Vec<f32> = (2..=256).rev().map(|i| 10.0 / (i as f32)).collect();

        let inv_n = 1.0 / (LTV_FFT_SIZE as f32);
        let mut edge_fade_scaled = vec![inv_n; LTV_FFT_SIZE];
        for i in 0..LTV_EDGE_FADE {
            let f_in = ((i + 1) as f32) / (LTV_EDGE_FADE as f32);
            edge_fade_scaled[i] = f_in * inv_n;
            let f_out = ((LTV_EDGE_FADE - 1 - i) as f32) / (LTV_EDGE_FADE as f32);
            edge_fade_scaled[LTV_FFT_SIZE - LTV_EDGE_FADE + i] = f_out * inv_n;
        }
        let freq_axis512: Vec<f32> = (0..LTV_SPECTRAL_WIDTH)
            .map(|k| (k as f32) * ((NHV_SAMPLE_RATE as f32) / (LTV_FFT_SIZE as f32)))
            .collect();

        let db_to_ln = 10.0f32.ln() / 20.0;
        let growl_eq_unit: Vec<f32> = freq_axis512
            .iter()
            .map(|&freq| {
                let low_cut_db = -6.5 / (1.0 + ((freq - 380.0) / 95.0).exp());
                let log_ratio = (freq.max(50.0) / 3100.0).log2() / 0.85;
                let epilarynx_db = 6.2 * (-0.5 * log_ratio * log_ratio).exp();
                (low_cut_db + epilarynx_db) * db_to_ln
            })
            .collect();

        Self {
            hann480,
            w_low,
            w_high,
            edge_fade_scaled,
            freq_axis512,
            growl_eq_unit,
        }
    }

    fn apply_gender_remap(&self, logmag: &mut [f32; 512], f0_raw: f32, gender: f32) {
        let remap_strength = (-0.5 * gender).exp();
        let axis_last = self.freq_axis512[511];
        if axis_last <= 0.0 || (remap_strength - 1.0).abs() <= 0.01 {
            return;
        }
        let y1 = f0_raw;
        let y2 = (remap_strength * 4000.0).clamp(100.0, 7000.0).max(f0_raw + 1.0).min(7999.0);
        let y3 = 8000.0f32;
        let y4 = axis_last;
        let axis_end = 24_000.0f32;

        let orig = *logmag;
        for (i, &freq) in self.freq_axis512.iter().enumerate() {
            let q = freq.clamp(0.0, y4);
            let remapped_pos = if q <= y1 {
                q * (y1 / y1.max(1.0e-6))
            } else if q <= y2 {
                y1 + (4000.0 - y1) * ((q - y1) / (y2 - y1).max(1.0e-6))
            } else if q <= y3 {
                4000.0 + 4000.0 * ((q - y2) / (y3 - y2).max(1.0e-6))
            } else {
                8000.0 + (y4 - 8000.0) * ((q - y3) / (y4 - y3).max(1.0e-6))
            };
            let u = (remapped_pos / axis_end * (LTV_SPECTRAL_WIDTH as f32)).clamp(0.0, 511.0);
            let idx0 = (u.floor() as usize).min(510);
            let frac = u - (idx0 as f32);
            logmag[i] = orig[idx0] + frac * (orig[idx0 + 1] - orig[idx0]);
        }
    }

    fn apply_aspiration_gain(&self, logmag: &mut [f32; 512], ratio: f32, scale: f32) {
        let amount = ratio.max(1.0e-8).log2().abs().min(1.0);
        for (i, &freq) in self.freq_axis512.iter().enumerate() {
            let shape = if ratio >= 1.0 {
                if freq < 500.0 {
                    0.0
                } else if freq < 2000.0 {
                    freq / 1500.0 - 1.0 / 3.0
                } else {
                    1.0
                }
            } else if freq < 3000.0 {
                0.0
            } else if freq < 7000.0 {
                freq / 4000.0 - 0.75
            } else {
                1.0
            };
            let weight = 1.0 - 0.3 * (1.0 - shape) * amount;
            let gain = if scale >= 1.0 {
                (scale + 1.0e-8).ln() * weight
            } else {
                (1.0 - weight * (1.0 - scale) + 1.0e-8).max(1.0e-8).ln()
            };
            logmag[i] += gain;
        }
    }

    pub fn filter(
        &self,
        cepstrum512: &[f32],
        waveform240: &[f32],
        frames: usize,
        ctrl: Option<&LtvControlArrays<'_>>,
        lf_src: &BlitGlottalSource,
    ) -> Vec<f32> {
        if frames == 0 {
            return Vec::new();
        }
        let mut faded_frames = vec![0.0f32; frames * LTV_FFT_SIZE];
        let chunk_f = 64usize;

        faded_frames
            .par_chunks_mut(chunk_f * LTV_FFT_SIZE)
            .enumerate()
            .for_each(|(c_idx, out_chunk)| {
                let start_t = c_idx * chunk_f;
                let n_f = out_chunk.len() / LTV_FFT_SIZE;
                let mut planner = RealFftPlanner::<f32>::new();
                let r2c = planner.plan_fft_forward(LTV_FFT_SIZE);
                let c2r = planner.plan_fft_inverse(LTV_FFT_SIZE);
                let mut scratch_r2c = r2c.make_scratch_vec();
                let mut scratch_c2r = c2r.make_scratch_vec();

                let mut expanded = vec![0.0f32; LTV_FFT_SIZE];
                let mut log_spec = vec![Complex::new(0.0f32, 0.0f32); LTV_FFT_SIZE / 2 + 1];
                let mut buf1024 = vec![0.0f32; LTV_FFT_SIZE];
                let mut wav_spec = vec![Complex::new(0.0f32, 0.0f32); LTV_FFT_SIZE / 2 + 1];
                let mut harm_ord = [0.0f32; 512];
                let mut prof_tgt = [0.0f32; 512];
                let mut prof_base = [0.0f32; 512];

                for f in 0..n_f {
                    let t = start_t + f;
                    let ceps = &cepstrum512[t * 512..(t + 1) * 512];
                    expanded.fill(0.0);
                    for i in 0..257 {
                        expanded[i] = ceps[i] * self.w_low[i];
                    }
                    for i in 0..255 {
                        expanded[769 + i] = ceps[257 + i] * self.w_high[i];
                    }
                    r2c.process_with_scratch(&mut expanded, &mut log_spec, &mut scratch_r2c)
                        .expect("1024-pt r2c failed");

                    buf1024.fill(0.0);
                    let cur_hop = &waveform240[t * 240..(t + 1) * 240];
                    if t > 0 {
                        let prev_hop = &waveform240[(t - 1) * 240..t * 240];
                        for i in 0..240 {
                            buf1024[LTV_ANALYSIS_OFFSET + i] = prev_hop[i] * self.hann480[i];
                        }
                    }
                    for i in 0..240 {
                        buf1024[LTV_ANALYSIS_OFFSET + 240 + i] = cur_hop[i] * self.hann480[240 + i];
                    }
                    r2c.process_with_scratch(&mut buf1024, &mut wav_spec, &mut scratch_r2c)
                        .expect("1024-pt wav r2c failed");

                    if let Some(c) = ctrl {
                        let mut lm = [0.0f32; 512];
                        for k in 0..512 {
                            lm[k] = log_spec[k].re;
                        }
                        let nyq_mag = log_spec[512].re.clamp(-35.0, 12.0).exp();
                        let f0_r = c.f0_raw[t].max(1.0);
                        self.apply_gender_remap(&mut lm, f0_r, c.gender[t]);

                        if c.is_aspiration {
                            if let (Some(ar), Some(as_sc)) = (c.aspiration_ratio, c.aspiration_scale) {
                                self.apply_aspiration_gain(&mut lm, ar[t], as_sc[t]);
                            }
                        } else {
                            if let Some(hc_arr) = c.harmonic_control {
                                let bs = c.base_shape[t];
                                let hc = hc_arr[t];
                                let target = if hc <= 0.0 {
                                    bs + (bs - 0.1) * hc
                                } else {
                                    bs + (3.0 - bs) * hc
                                };
                                if (target - bs).abs() > 0.01 {
                                    let max_ord = ((self.freq_axis512[511] / f0_r).floor() * 100.0).max(100.0);
                                    for k in 0..512 {
                                        harm_ord[k] = (self.freq_axis512[k] / f0_r * 100.0).clamp(100.0, max_ord);
                                    }
                                    lf_src.timbre_profile_log_mag(target, &harm_ord, &mut prof_tgt);
                                    lf_src.timbre_profile_log_mag(bs, &harm_ord, &mut prof_base);
                                    for k in 0..512 {
                                        lm[k] += prof_tgt[k] - prof_base[k];
                                    }
                                }
                            }
                            if let Some(geq_arr) = c.growl_eq {
                                let gw = geq_arr[t].clamp(0.0, 1.35);
                                if gw > 1.0e-4 {
                                    for k in 0..512 {
                                        lm[k] += gw * self.growl_eq_unit[k];
                                    }
                                }
                            }
                        }

                        for k in 0..512 {
                            let mag = lm[k].clamp(-35.0, 12.0).exp();
                            let (s, cs) = log_spec[k].im.sin_cos();
                            let tr = Complex::new(mag * cs, mag * s);
                            wav_spec[k] *= tr;
                        }
                        wav_spec[512] = Complex::new(wav_spec[512].re * nyq_mag, 0.0);
                        wav_spec[0].im = 0.0;
                    } else {
                        for k in 0..=512 {
                            let mag = log_spec[k].re.clamp(-35.0, 12.0).exp();
                            let (s, cs) = log_spec[k].im.sin_cos();
                            let tr = Complex::new(mag * cs, mag * s);
                            wav_spec[k] *= tr;
                        }
                        wav_spec[0].im = 0.0;
                        wav_spec[512].im = 0.0;
                    }

                    let dst = &mut out_chunk[f * LTV_FFT_SIZE..(f + 1) * LTV_FFT_SIZE];
                    c2r.process_with_scratch(&mut wav_spec, dst, &mut scratch_c2r)
                        .expect("1024-pt c2r failed");
                    for i in 0..LTV_FFT_SIZE {
                        dst[i] *= self.edge_fade_scaled[i];
                    }
                }
            });

        let fold_len = (frames - 1) * LTV_HOP_SIZE + LTV_FFT_SIZE;
        let mut folded = vec![0.0f32; fold_len];
        for t in 0..frames {
            let base = t * LTV_HOP_SIZE;
            let src = &faded_frames[t * LTV_FFT_SIZE..(t + 1) * LTV_FFT_SIZE];
            let dst = &mut folded[base..base + LTV_FFT_SIZE];
            for i in 0..LTV_FFT_SIZE {
                dst[i] += src[i];
            }
        }

        let s_total = frames * LTV_HOP_SIZE;
        let mut out = vec![0.0f32; s_total];
        if fold_len > LTV_OUTPUT_DELAY {
            let valid_end = fold_len.min(s_total);
            if valid_end > LTV_OUTPUT_DELAY {
                let copy_len = valid_end - LTV_OUTPUT_DELAY;
                out[..copy_len].copy_from_slice(&folded[LTV_OUTPUT_DELAY..valid_end]);
            }
        }
        out
    }
}

#[derive(Clone, Copy)]
enum BiquadMode {
    BandPass,
    HighPass,
    LowPass,
}

fn biquad_process_in_place(x: &mut [f32], sr: f64, fc: f64, q: f64, mode: BiquadMode) {
    let w0 = std::f64::consts::TAU * fc / sr;
    let cos_w = w0.cos();
    let sin_w = w0.sin();
    let alpha = sin_w / (2.0 * q);
    let (b0, b1, b2) = match mode {
        BiquadMode::BandPass => (alpha, 0.0, -alpha),
        BiquadMode::HighPass => (0.5 * (1.0 + cos_w), -(1.0 + cos_w), 0.5 * (1.0 + cos_w)),
        BiquadMode::LowPass => (0.5 * (1.0 - cos_w), 1.0 - cos_w, 0.5 * (1.0 - cos_w)),
    };
    let a0 = 1.0 + alpha;
    let a1 = -2.0 * cos_w / a0;
    let a2 = (1.0 - alpha) / a0;
    let (b0, b1, b2) = (b0 / a0, b1 / a0, b2 / a0);

    let mut x1 = 0.0f64;
    let mut x2 = 0.0f64;
    let mut y1 = 0.0f64;
    let mut y2 = 0.0f64;
    for s in x.iter_mut() {
        let xi = *s as f64;
        let yi = b0 * xi + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
        x2 = x1;
        x1 = xi;
        y2 = y1;
        y1 = yi;
        *s = yi as f32;
    }
}

struct FastRng(u64);

impl FastRng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15)
    }

    #[inline(always)]
    fn next_f64_open01(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        ((z >> 11) as f64 + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    fn standard_normal_vec(&mut self, len: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(len);
        while out.len() < len {
            let u1 = self.next_f64_open01();
            let u2 = self.next_f64_open01();
            let r = (-2.0 * u1.ln()).sqrt();
            let th = std::f64::consts::TAU * u2;
            out.push((r * th.cos()) as f32);
            if out.len() < len {
                out.push((r * th.sin()) as f32);
            }
        }
        out
    }
}

fn bandpass_norm_noise(rng: &mut FastRng, n: usize, sr: f64, fc: f64, q: f64) -> Vec<f32> {
    let warm = 2048usize;
    let mut buf = rng.standard_normal_vec(n + warm);
    biquad_process_in_place(&mut buf, sr, fc, q, BiquadMode::BandPass);
    let tail = &buf[warm..];
    let mean = tail.iter().map(|&v| v as f64).sum::<f64>() / (n.max(1) as f64);
    let var = tail
        .iter()
        .map(|&v| {
            let d = (v as f64) - mean;
            d * d
        })
        .sum::<f64>()
        / (n.max(1) as f64);
    let inv_std = (1.0 / var.sqrt().max(1.0e-8)) as f32;
    tail.iter().map(|&v| v * inv_std).collect()
}

/// Apply supraglottic F0 flutter and pressed glottal closure `Rd` compression for harsh/growl phonation.
pub fn apply_growl_pitch_and_rd(
    f0_hz: &[f32],
    rd_base: &[f32],
    voiced: &[bool],
    growl: f32,
    seed: u64,
) -> (Vec<f32>, Vec<f32>) {
    let frames = f0_hz.len();
    // Scale user [0.0 .. 1.0] so 1.0 reaches full black-metal fry scream (1.10 internal biomechanical drive)
    let g = (growl.max(0.0)) * 1.10;
    let mut rng = FastRng::new(seed.wrapping_add(77));
    let fl_slow = bandpass_norm_noise(&mut rng, frames, 200.0, 52.0, 0.9);
    let fl_fast = bandpass_norm_noise(&mut rng, frames, 200.0, 82.0, 1.2);

    let jit_depth = 0.018 * g + 0.038 * (g - 0.35).max(0.0).powf(1.3);
    let press = (0.88 * g).min(0.95);

    let mut f0_mod = Vec::with_capacity(frames);
    let mut rd_eff = Vec::with_capacity(frames);
    for t in 0..frames {
        if voiced[t] {
            let jit = 0.65 * fl_slow[t] + 0.35 * fl_fast[t];
            let mult = (1.0 + jit_depth * jit).clamp(0.75, 1.30);
            f0_mod.push((f0_hz[t] * mult).max(20.0));
        } else {
            f0_mod.push(f0_hz[t]);
        }
        let r = rd_base[t] * (1.0 - press) + 0.11 * press;
        rd_eff.push(r.clamp(0.10, 2.95));
    }
    (f0_mod, rd_eff)
}

/// Ventricular false-fold subharmonic bifurcation (`F0/2, F0/3, F0/4`) + creaky fry gating
/// + glottal-spike-locked turbulent jet (`550..7500 Hz`) prior to LTV vocal-tract formant filtering.
pub fn apply_growl_glottal_excitation(
    lf240: &[f32],
    f0_mod: &[f32],
    voiced: &[bool],
    growl: f32,
    seed: u64,
) -> Vec<f32> {
    let frames = f0_mod.len();
    let n_tot = frames * NHV_HOP_SIZE;
    if n_tot == 0 || growl <= 1.0e-5 {
        return lf240.to_vec();
    }
    let g = (growl.max(0.0)) * 1.10;
    let mut rng = FastRng::new(seed.wrapping_add(19937));
    let sr = NHV_SAMPLE_RATE as f64;

    let w2 = bandpass_norm_noise(&mut rng, n_tot, sr, 15.0, 0.7);
    let w3 = bandpass_norm_noise(&mut rng, n_tot, sr, 22.0, 0.7);
    let fry_lo = bandpass_norm_noise(&mut rng, n_tot, sr, 68.0, 0.75);
    let fry_hi = bandpass_norm_noise(&mut rng, n_tot, sr, 108.0, 0.90);

    let warm = 2048usize;
    let mut jet_buf = rng.standard_normal_vec(n_tot + warm);
    biquad_process_in_place(&mut jet_buf, sr, 550.0, std::f64::consts::FRAC_1_SQRT_2, BiquadMode::HighPass);
    biquad_process_in_place(&mut jet_buf, sr, 7500.0, std::f64::consts::FRAC_1_SQRT_2, BiquadMode::LowPass);
    let jet_slice = &jet_buf[warm..];
    let jet_var = jet_slice.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (n_tot as f64);
    let jet_inv_std = (1.0 / jet_var.sqrt().max(1.0e-8)) as f32;

    let mut creak_gate = vec![1.0f32; n_tot];
    let mut ph_s = 0.0f64;
    let tau_over_sr = std::f64::consts::TAU / sr;
    let fry_floor = (0.35 - 0.55 * g).max(0.0);
    let pow_exp = 1.0 + 0.55 * g;

    for t in 0..frames {
        let d_ph = (f0_mod[t] as f64) * tau_over_sr;
        let base = t * NHV_HOP_SIZE;
        for i in 0..NHV_HOP_SIZE {
            let idx = base + i;
            ph_s += d_ph;
            let sw2 = (0.6 + 0.5 * w2[idx]).clamp(0.0, 1.5);
            let sw3 = (0.5 + 0.6 * w3[idx]).clamp(0.0, 1.5);
            let sub_wave = 0.55 * sw2 * ((0.5 * ph_s).cos() as f32)
                + 0.38 * sw3 * (((1.0 / 3.0) * ph_s + 0.9).cos() as f32)
                + 0.25 * sw2 * ((0.25 * ph_s + 2.1).cos() as f32);
            let fry_lfo = 0.60 * fry_lo[idx] + 0.40 * fry_hi[idx];
            let raw_gate = 1.0 + (0.85 * g) * sub_wave + (0.95 * g) * fry_lfo;
            let cg = if raw_gate > 0.0 {
                raw_gate.powf(pow_exp)
            } else {
                -0.15 * fry_floor
            };
            creak_gate[idx] = cg.clamp(-0.2, 3.2);
        }
    }

    let mut out_src = lf240.to_vec();
    let scream_curve = ((g - 0.25).max(0.0) / 0.75).powf(1.15);
    let harm_w = (1.0 - 0.58 * scream_curve).max(0.22);
    let turb_w = 0.35 * g + 1.15 * scream_curve;
    let level_boost = 1.0 + 0.18 * g.min(1.2);

    for t in 0..frames {
        if !voiced[t] {
            continue;
        }
        let s_a = t * NHV_HOP_SIZE;
        let s_b = s_a + NHV_HOP_SIZE;
        let orig_hop = &lf240[s_a..s_b];
        let mut sq_orig = 0.0f32;
        for &v in orig_hop {
            sq_orig = v.mul_add(v, sq_orig);
        }
        let rms_orig = (sq_orig / (NHV_HOP_SIZE as f32)).sqrt() + 1.0e-8;
        let inv_ref = 1.0 / (rms_orig * 1.4 + 1.0e-8);

        let mut mixed_hop = [0.0f32; NHV_HOP_SIZE];
        let mut sq_mix = 0.0f32;
        for i in 0..NHV_HOP_SIZE {
            let idx = s_a + i;
            let cg = creak_gate[idx];
            let h_mod = orig_hop[i] * cg;
            let pulse_mask = (0.25 + 1.65 * h_mod.abs() * inv_ref).clamp(0.20, 3.5);
            let jn = jet_slice[idx] * jet_inv_std;
            let turb = jn * pulse_mask * cg.clamp(0.15, 2.5) * rms_orig;
            let m = harm_w * h_mod + turb_w * turb;
            mixed_hop[i] = m;
            sq_mix = m.mul_add(m, sq_mix);
        }
        let rms_mix = (sq_mix / (NHV_HOP_SIZE as f32)).sqrt() + 1.0e-8;
        let scale = (rms_orig / rms_mix) * level_boost;
        let dst = &mut out_src[s_a..s_b];
        for i in 0..NHV_HOP_SIZE {
            dst[i] = mixed_hop[i] * scale;
        }
    }
    out_src
}
