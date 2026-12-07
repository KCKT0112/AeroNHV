use rayon::prelude::*;
use std::f64::consts::PI;

#[derive(Debug, Clone, Copy)]
struct PitchCandidate {
    freq_hz: f64,
    prob: f64,
}

/// Pure-Rust multi-candidate parabolic CMNDF + Viterbi pitch estimator operating on
/// AeroSep's isolated harmonic waveform (`harm_48k`) at `hop = 240` (`200 Hz`).
pub fn estimate_f0_200hz_harmonic(
    harm_48k: &[f32],
    f0_min: f64,
    f0_max: f64,
    hop: usize,
    sample_rate: f64,
) -> Vec<f32> {
    let nfrm = harm_48k.len() / hop;
    if nfrm == 0 {
        return Vec::new();
    }

    // Decimate 48kHz -> 16kHz (3:1 lowpass) for fast, cache-hot CMNDF lag search `[14 .. 340]`
    let fs_sub = sample_rate / 3.0; // 16,000 Hz
    let n_sub = harm_48k.len() / 3;
    let mut sub = vec![0.0f64; n_sub];
    for i in 0..n_sub {
        let idx = i * 3;
        let s0 = if idx > 0 { harm_48k[idx - 1] as f64 } else { harm_48k[idx] as f64 };
        let s1 = harm_48k[idx] as f64;
        let s2 = if idx + 1 < harm_48k.len() { harm_48k[idx + 1] as f64 } else { s1 };
        let s3 = if idx + 2 < harm_48k.len() { harm_48k[idx + 2] as f64 } else { s2 };
        sub[i] = 0.15 * s0 + 0.35 * s1 + 0.35 * s2 + 0.15 * s3;
    }

    let tau_min = ((fs_sub / f0_max).floor() as usize).max(8);
    let tau_max = ((fs_sub / f0_min).ceil() as usize).max(tau_min + 4);
    let win_sub = (tau_max + 96).min(512); // ~32ms integration window @ 16kHz

    let mut global_peak_rms = 0.0f64;
    for ch in harm_48k.chunks_exact(hop) {
        let rms = (ch.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (hop as f64)).sqrt();
        if rms > global_peak_rms {
            global_peak_rms = rms;
        }
    }
    let silence_rms = (global_peak_rms * 0.004).max(1.2e-4);

    // Parallel per-frame candidate extraction
    let frame_cands: Vec<(Vec<PitchCandidate>, f64)> = (0..nfrm)
        .into_par_iter()
        .map(|t| {
            let s0_48 = t * hop;
            let rms_h = (harm_48k[s0_48..s0_48 + hop]
                .iter()
                .map(|&v| (v as f64) * (v as f64))
                .sum::<f64>()
                / (hop as f64))
                .sqrt();
            if rms_h < silence_rms {
                return (Vec::new(), 0.0);
            }

            let center_sub = (t * hop + hop / 2) / 3;
            let start = center_sub.saturating_sub(win_sub / 2);
            if start + win_sub + tau_max >= n_sub {
                return (Vec::new(), 0.0);
            }

            let mut diff = vec![0.0f64; tau_max + 2];
            for tau in 1..=(tau_max + 1) {
                let mut s = 0.0f64;
                let a = &sub[start..start + win_sub];
                let b = &sub[start + tau..start + tau + win_sub];
                for i in 0..win_sub {
                    let d = a[i] - b[i];
                    s += d * d;
                }
                diff[tau] = s;
            }

            let mut cmndf = vec![1.0f64; tau_max + 2];
            let mut running = 0.0f64;
            for tau in 1..=(tau_max + 1) {
                running += diff[tau];
                cmndf[tau] = if running > 1.0e-18 {
                    diff[tau] * (tau as f64) / running
                } else {
                    1.0
                };
            }

            let mut cands = Vec::new();
            let mut min_val = 1.0f64;
            let mut min_tau = 0usize;

            for tau in tau_min..=tau_max {
                let c = cmndf[tau];
                if c < min_val {
                    min_val = c;
                    min_tau = tau;
                }
                if c < 0.45 && c <= cmndf[tau - 1] && c < cmndf[tau + 1] {
                    let y0 = cmndf[tau - 1];
                    let y1 = c;
                    let y2 = cmndf[tau + 1];
                    let denom = 2.0 * (2.0 * y1 - y0 - y2);
                    let delta = if denom.abs() > 1.0e-12 {
                        ((y2 - y0) / denom).clamp(-0.5, 0.5)
                    } else {
                        0.0
                    };
                    let tau_refined = (tau as f64) + delta;
                    let freq = fs_sub / tau_refined;
                    if freq >= f0_min && freq <= f0_max {
                        // Prefer shortest-period (highest F0) local valley unless subharmonic valley is dramatically deeper
                        let prob = (1.0 - y1.clamp(0.0, 1.0)).powf(1.6)
                            * (1.0 - 0.08 * ((tau - tau_min) as f64) / ((tau_max - tau_min).max(1) as f64));
                        cands.push(PitchCandidate { freq_hz: freq, prob });
                    }
                }
            }

            if cands.is_empty() && min_tau >= tau_min && min_val < 0.55 {
                let freq = fs_sub / (min_tau as f64);
                if freq >= f0_min && freq <= f0_max {
                    cands.push(PitchCandidate {
                        freq_hz: freq,
                        prob: (1.0 - min_val).max(0.05) * 0.7,
                    });
                }
            }

            cands.sort_by(|a, b| b.prob.partial_cmp(&a.prob).unwrap_or(std::cmp::Ordering::Equal));
            cands.truncate(5);
            let v_prob = cands.first().map_or(0.0, |c| (c.prob * 1.15).clamp(0.0, 0.99));
            (cands, v_prob)
        })
        .collect();

    // Viterbi decoding over `[unvoiced_state_0, candidate_1..K]`
    let mut states: Vec<Vec<(f64, f64)>> = Vec::with_capacity(nfrm); // (freq_hz, log_emit)
    for (cands, v_prob) in &frame_cands {
        let mut st = Vec::with_capacity(cands.len() + 1);
        let unv_p = (1.0 - *v_prob).clamp(0.02, 0.99);
        st.push((0.0, unv_p.ln()));
        for c in cands {
            st.push((c.freq_hz, c.prob.max(1.0e-4).ln()));
        }
        states.push(st);
    }

    let mut dp: Vec<Vec<f64>> = states.iter().map(|s| vec![f64::NEG_INFINITY; s.len()]).collect();
    let mut back: Vec<Vec<usize>> = states.iter().map(|s| vec![0usize; s.len()]).collect();
    for (j, &(_, emit)) in states[0].iter().enumerate() {
        dp[0][j] = emit;
    }

    const UV_SWITCH_PENALTY: f64 = -2.4;
    const PITCH_JUMP_WEIGHT: f64 = 16.0; // penalizes octave jumps heavily

    for t in 1..nfrm {
        for (j, &(fj, emit_j)) in states[t].iter().enumerate() {
            let mut best_score = f64::NEG_INFINITY;
            let mut best_prev = 0usize;
            for (i, &(fi, _)) in states[t - 1].iter().enumerate() {
                let prev_s = dp[t - 1][i];
                if prev_s == f64::NEG_INFINITY {
                    continue;
                }
                let trans = match (fi > 0.0, fj > 0.0) {
                    (false, false) => -0.05,
                    (false, true) | (true, false) => UV_SWITCH_PENALTY,
                    (true, true) => {
                        let oct_diff = (fj / fi).log2().abs();
                        if oct_diff <= 0.12 {
                            -PITCH_JUMP_WEIGHT * oct_diff * oct_diff
                        } else {
                            -PITCH_JUMP_WEIGHT * (0.0144 + 0.35 * (oct_diff - 0.12))
                        }
                    }
                };
                let sc = prev_s + trans + emit_j;
                if sc > best_score {
                    best_score = sc;
                    best_prev = i;
                }
            }
            dp[t][j] = best_score;
            back[t][j] = best_prev;
        }
    }

    let mut idx = 0usize;
    let mut best_final = f64::NEG_INFINITY;
    for (j, &sc) in dp[nfrm - 1].iter().enumerate() {
        if sc > best_final {
            best_final = sc;
            idx = j;
        }
    }
    let mut out = vec![0.0f32; nfrm];
    for t in (0..nfrm).rev() {
        out[t] = states[t][idx].0 as f32;
        if t > 0 {
            idx = back[t][idx];
        }
    }
    out
}

/// Normalized pitch-period autocorrelation at `center` sample (`[-1.0, 1.0]`).
#[inline]
pub fn pitch_period_autocorr(wav: &[f32], center: usize, f0_hz: f64, fs: f64) -> f64 {
    if f0_hz <= 0.0 || wav.len() < 64 {
        return 0.0;
    }
    let lag = (fs / f0_hz).round() as usize;
    if lag < 16 || lag * 2 >= wav.len() {
        return 0.0;
    }
    let win = (lag * 2).clamp(96, 1920);
    let s0 = center.saturating_sub(win / 2);
    let s1 = (s0 + win).min(wav.len().saturating_sub(lag));
    if s1 <= s0 + 16 {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut e0 = 0.0f64;
    let mut e1 = 0.0f64;
    for (&a, &b) in wav[s0..s1].iter().zip(wav[s0 + lag..s1 + lag].iter()) {
        let x0 = a as f64;
        let x1 = b as f64;
        dot += x0 * x1;
        e0 += x0 * x0;
        e1 += x1 * x1;
    }
    let denom = (e0 * e1).sqrt();
    if denom <= 1.0e-18 {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0)
    }
}

fn instantaneous_freq_at(x: &[f32], center: isize, fc_norm: f64, fres_norm: f64) -> Option<f64> {
    if fres_norm <= 1.0e-6 || fc_norm <= 0.0 || fc_norm >= 0.49 {
        return None;
    }
    let nh = ((4.0 / fres_norm) as usize).max(8);
    if nh > 16384 {
        return None;
    }
    const NUTTALL: [f64; 4] = [0.338946, 0.481973, 0.161054, 0.018027];
    let omega = 2.0 * PI * fc_norm;
    let omegaw = 2.0 * PI / (nh as f64);
    let half = (nh / 2) as isize;
    let nx = x.len() as isize;

    let mut yr = 0.0f64;
    let mut yi = 0.0f64;
    let mut ydr = 0.0f64;
    let mut ydi = 0.0f64;

    for i in 0..nh {
        let idx = center + (i as isize) - half;
        if idx < 0 || idx >= nx {
            continue;
        }
        let s = x[idx as usize] as f64;
        if s == 0.0 {
            continue;
        }
        let dt = (i as isize - half) as f64;
        let mut w = NUTTALL[0];
        let mut wd = 0.0f64;
        for (k, &ak) in NUTTALL.iter().enumerate().skip(1) {
            let ang = (k as f64) * omegaw * dt;
            w += ak * ang.cos();
            wd -= omegaw * (k as f64) * ak * ang.sin();
        }
        let (sn, cs) = (omega * dt).sin_cos();
        yr += (w * cs) * s;
        yi += (w * sn) * s;
        ydr += (wd * cs - omega * w * sn) * s;
        ydi += (omega * w * cs + wd * sn) * s;
    }

    let denom = yr * yr + yi * yi;
    if denom <= 1.0e-18 {
        return None;
    }
    let est = (yr * ydi - yi * ydr) / denom / (2.0 * PI);
    if est.is_finite() && est > 0.0 {
        Some(est)
    } else {
        None
    }
}

/// Refine coarse F0 on isolated harmonic waveform using instantaneous phase derivatives of H1..H3.
pub fn refine_f0_instantaneous(harm_wav: &[f32], fs: f64, hop: usize, f0_in: &[f32]) -> Vec<f64> {
    let mut out = Vec::with_capacity(f0_in.len());
    for (i, &f0_raw) in f0_in.iter().enumerate() {
        let f0 = f0_raw as f64;
        if f0 <= 0.0 {
            out.push(0.0);
            continue;
        }
        let center = (i * hop) as isize;
        let f0_norm = f0 / fs;
        let mut sum = 0.0f64;
        let mut cnt = 0usize;
        for h in 1..=3 {
            let hf = h as f64;
            if f0_norm * hf >= 0.45 {
                break;
            }
            if let Some(fh) = instantaneous_freq_at(harm_wav, center, f0_norm * hf, f0_norm) {
                let est = fh / hf;
                if (est - f0_norm).abs() < f0_norm * 0.10 {
                    sum += est;
                    cnt += 1;
                }
            }
        }
        out.push(if cnt > 0 { (sum / (cnt as f64)) * fs } else { f0 });
    }
    out
}

/// Log-linear interpolation of voiced F0 across unvoiced gaps for continuous glottal phase synthesis.
pub fn interpolate_continuous_f0(
    f0_voiced: &[f64],
    min_hz: f64,
    max_hz: f64,
    fallback_hz: f64,
) -> Vec<f32> {
    let n = f0_voiced.len();
    if n == 0 {
        return Vec::new();
    }
    let mut valid: Vec<(usize, f64)> = Vec::new();
    for (i, &f) in f0_voiced.iter().enumerate() {
        if f > 0.0 {
            valid.push((i, f.clamp(min_hz, max_hz).ln()));
        }
    }
    if valid.is_empty() {
        return vec![fallback_hz as f32; n];
    }

    let mut out = vec![0.0f32; n];
    let first = valid[0];
    for item in out.iter_mut().take(first.0 + 1) {
        *item = first.1.exp() as f32;
    }
    for w in valid.windows(2) {
        let (i0, v0) = w[0];
        let (i1, v1) = w[1];
        let span = (i1 - i0) as f64;
        for idx in i0..=i1 {
            let alpha = ((idx - i0) as f64) / span;
            out[idx] = (v0 + alpha * (v1 - v0)).exp().clamp(min_hz, max_hz) as f32;
        }
    }
    let last = *valid.last().unwrap();
    for item in out.iter_mut().skip(last.0) {
        *item = last.1.exp() as f32;
    }
    out
}
