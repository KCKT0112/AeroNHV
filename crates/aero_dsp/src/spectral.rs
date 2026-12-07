use rayon::prelude::*;
use realfft::RealFftPlanner;
use rustfft::num_complex::Complex;
use std::f64::consts::PI;

const EULER_MASCHERONI: f64 = 0.57721566;
const LOG_CHI2_VAR: f64 = PI * PI / 6.0;

#[inline]
pub fn freq_to_mel(f: f64) -> f64 {
    1125.0 * (1.0 + f / 700.0).ln()
}

#[inline]
pub fn mel_to_freq(m: f64) -> f64 {
    700.0 * ((m / 1125.0).exp() - 1.0)
}

#[inline]
pub fn fetch_centered_frame(x: &[f32], center: isize, len: usize, dst: &mut [f64]) {
    let half = (len / 2) as isize;
    let nx = x.len() as isize;
    for (i, out) in dst.iter_mut().enumerate() {
        let idx = center + (i as isize) - half;
        *out = if idx >= 0 && idx < nx { x[idx as usize] as f64 } else { 0.0 };
    }
}

#[inline]
pub fn blackman_window(n: usize) -> Vec<f64> {
    let nf = n as f64;
    (0..n)
        .map(|i| {
            let u = (i as f64) / nf;
            0.42 - 0.5 * (2.0 * PI * u).cos() + 0.08 * (4.0 * PI * u).cos()
        })
        .collect()
}

#[inline]
pub fn hann_window(n: usize) -> Vec<f64> {
    let nf = n as f64;
    (0..n)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * (i as f64) / nf).cos()))
        .collect()
}

pub fn linear_interp1d(xi: &[f64], yi: &[f64], xq: &[f64], out: &mut [f64]) {
    let ni = xi.len();
    if ni == 0 {
        out.fill(0.0);
        return;
    }
    if ni == 1 {
        out.fill(yi[0]);
        return;
    }
    let mut s = 0usize;
    for (i, &q) in xq.iter().enumerate() {
        while s + 1 < ni && xi[s + 1] < q {
            s += 1;
        }
        if q <= xi[0] {
            out[i] = yi[0];
        } else if q >= xi[ni - 1] {
            out[i] = yi[ni - 1];
        } else {
            let i1 = (s + 1).min(ni - 1);
            let den = xi[i1] - xi[s];
            out[i] = if den.abs() > 1.0e-18 {
                yi[s] + (yi[i1] - yi[s]) * (q - xi[s]) / den
            } else {
                yi[s]
            };
        }
    }
}

/// Precomputed `[order_spec, n_full]` (`[64, 1024]`) low-order Mel-DCT smoothing & compression operator.
pub struct MelDctProjector {
    n_full: usize,
    order_spec: usize,
    matrix: Vec<f64>,
}

impl MelDctProjector {
    pub fn new(n_full: usize, order_spec: usize) -> Self {
        let mut dct_top = vec![0.0f64; order_spec * n_full];
        let inv_n = 1.0 / (n_full as f64);
        for m in 0..order_spec {
            let w = if m == 0 { 0.5 } else { 1.0 };
            for j in 0..n_full {
                dct_top[m * n_full + j] = w * (PI * (j as f64 + 0.5) * (m as f64) * inv_n).cos();
            }
        }

        let mut idct = vec![0.0f64; order_spec * order_spec];
        let scale = 2.0 / (n_full as f64);
        let inv_ord = 1.0 / (order_spec as f64);
        for k in 0..order_spec {
            for m in 0..order_spec {
                idct[k * order_spec + m] = scale * (PI * (m as f64) * (k as f64 + 0.5) * inv_ord).cos();
            }
        }

        let mut matrix = vec![0.0f64; order_spec * n_full];
        for k in 0..order_spec {
            for m in 0..order_spec {
                let b = idct[k * order_spec + m];
                let d_row = &dct_top[m * n_full..(m + 1) * n_full];
                let out_row = &mut matrix[k * n_full..(k + 1) * n_full];
                for j in 0..n_full {
                    out_row[j] += b * d_row[j];
                }
            }
        }
        Self {
            n_full,
            order_spec,
            matrix,
        }
    }

    #[inline]
    pub fn project(&self, mel_psd: &[f64], out: &mut [f32]) {
        debug_assert_eq!(out.len(), self.order_spec);
        let src = &mel_psd[..self.n_full];
        for (k, dst) in out.iter_mut().enumerate() {
            let row = &self.matrix[k * self.n_full..(k + 1) * self.n_full];
            let mut acc = 0.0f64;
            for j in 0..self.n_full {
                acc += row[j] * src[j];
            }
            *dst = acc as f32;
        }
    }
}

/// Estimate local F0 slope (Hz/sample) across neighboring voiced frames for chirp compensation.
#[inline]
pub fn estimate_f0_slope(f0_voiced: &[f64], t: usize, hop: usize, fs: f64) -> f64 {
    let f0 = f0_voiced[t];
    if f0 <= 0.0 || hop == 0 {
        return 0.0;
    }
    let hop_f = hop as f64;
    let prev_ok = t > 0 && f0_voiced[t - 1] > 0.0 && (f0 / f0_voiced[t - 1]).max(f0_voiced[t - 1] / f0) < 1.35;
    let next_ok = t + 1 < f0_voiced.len()
        && f0_voiced[t + 1] > 0.0
        && (f0_voiced[t + 1] / f0).max(f0 / f0_voiced[t + 1]) < 1.35;

    let slope = if prev_ok && next_ok {
        (f0_voiced[t + 1] - f0_voiced[t - 1]) / (2.0 * hop_f)
    } else if next_ok {
        (f0_voiced[t + 1] - f0) / hop_f
    } else if prev_ok {
        (f0 - f0_voiced[t - 1]) / hop_f
    } else {
        0.0
    };
    let lim = f0 * 3.0 / fs;
    slope.clamp(-lim, lim)
}

/// Pitch-synchronous chirp-demodulated harmonic partial amplitude extractor up to Nyquist (`max_harmonics`).
pub fn analyze_harmonic_partials(
    harm_wav: &[f32],
    center: isize,
    fs: f64,
    f0: f64,
    df0_per_sample: f64,
    max_harmonics: usize,
    periods: f64,
) -> Vec<f64> {
    let nhar = ((fs / (2.0 * f0)).floor() as usize).min(max_harmonics);
    if nhar == 0 || f0 <= 0.0 {
        return Vec::new();
    }
    let winsize = (((fs / f0 * periods * 0.5).round() as usize) * 2).clamp(32, 8192);
    let win = blackman_window(winsize);
    let win_sum: f64 = win.iter().sum::<f64>().max(1.0e-12);
    let mut frame = vec![0.0f64; winsize];
    fetch_centered_frame(harm_wav, center, winsize, &mut frame);

    let mut re = vec![0.0f64; nhar];
    let mut im = vec![0.0f64; nhar];
    let half = (winsize / 2) as isize;
    let w0 = 2.0 * PI * f0 / fs;
    let w_chirp = 2.0 * PI * df0_per_sample / fs;

    for i in 0..winsize {
        let xw = frame[i] * win[i];
        if xw == 0.0 {
            continue;
        }
        let n_rel = (i as isize - half) as f64;
        let theta = -(w0 * n_rel + 0.5 * w_chirp * n_rel * n_rel);
        let (ds, dc) = theta.sin_cos();
        let (mut cs, mut sn) = (dc, ds);
        for k in 0..nhar {
            re[k] += xw * cs;
            im[k] += xw * sn;
            let ncs = cs * dc - sn * ds;
            let nsn = cs * ds + sn * dc;
            cs = ncs;
            sn = nsn;
        }
    }

    let scale = 2.0 / win_sum;
    re.into_iter()
        .zip(im)
        .map(|(r, m)| ((r * r + m * m).sqrt() * scale).max(1.0e-12))
        .collect()
}

#[inline]
fn aliased_sinc(m: f64, omega: f64) -> f64 {
    let den = (0.5 * omega).sin();
    if den.abs() < 1.0e-4 {
        m
    } else {
        (0.5 * m * omega).sin() / den
    }
}

fn fractional_moving_avg(x: &[f64], half_width: f64) -> Vec<f64> {
    let nx = x.len();
    if nx == 0 || half_width <= 0.0 {
        return x.to_vec();
    }
    let pad = (half_width.ceil() as usize).max(1);
    let plen = nx + 2 * pad;
    let mut prefix = vec![0.0f64; plen + 1];
    for i in 0..plen {
        let v = if i < pad {
            x[0]
        } else if i < pad + nx {
            x[i - pad]
        } else {
            x[nx - 1]
        };
        prefix[i + 1] = prefix[i] + v;
    }
    let at = |pos: f64| -> f64 {
        let c = pos.clamp(0.0, plen as f64);
        let b = (c.floor() as usize).min(plen - 1);
        let f = c - (b as f64);
        prefix[b] + f * (prefix[b + 1] - prefix[b])
    };
    let inv = 0.5 / half_width;
    (0..nx)
        .map(|i| {
            let c = (pad + i) as f64 + 0.5;
            (at(c + half_width) - at(c - half_width)) * inv
        })
        .collect()
}

pub fn cepstral_liftered_log_envelope(
    mag_spec: &[f64],
    nfft: usize,
    f0_norm: f64,
    nhar: usize,
    planner: &mut RealFftPlanner<f64>,
) -> Vec<f64> {
    let ns = nfft / 2 + 1;
    let mut v = mag_spec[..ns].to_vec();
    let kf0 = ((f0_norm * (nfft as f64)).ceil() as usize).min(ns - 1);
    for i in 0..(kf0 / 2) {
        if kf0 - i < ns {
            v[i] = v[kf0 - i];
        }
    }
    let smooth_hw = (nfft as f64) / (3.0 / f0_norm.max(1.0e-5));
    let mut smoothed = fractional_moving_avg(&v, smooth_hw);
    if nhar > 2 {
        let top = ((f0_norm * ((nhar - 2) as f64) * (nfft as f64)).floor() as usize).clamp(1, ns);
        for i in top..ns {
            smoothed[i] = smoothed[i - 1];
        }
    }

    let r2c = planner.plan_fft_forward(nfft);
    let c2r = planner.plan_fft_inverse(nfft);
    let mut symm = vec![0.0f64; nfft];
    for i in 0..ns {
        symm[i] = (smoothed[i].max(0.0) + 1.0e-15).ln();
    }
    for i in ns..nfft {
        symm[i] = symm[nfft - i];
    }

    let mut cep: Vec<Complex<f64>> = vec![Complex::new(0.0, 0.0); ns];
    let _ = r2c.process(&mut symm, &mut cep);
    let inv_n = 1.0 / (nfft as f64);
    cep[0] = Complex::new(cep[0].re * inv_n, 0.0);
    for (i, c) in cep.iter_mut().enumerate().skip(1) {
        let x = (i as f64) * f0_norm * PI;
        let sinc = if x.abs() < 1.0e-8 { 1.0 } else { x.sin() / x };
        let lifter = sinc * (1.18 - 0.18 * (2.0 * x).cos());
        *c = Complex::new(c.re * inv_n * lifter, 0.0);
    }

    let mut env = vec![0.0f64; nfft];
    let _ = c2r.process(&mut cep, &mut env);
    env.truncate(ns);
    env
}

/// Reconstruct pitch-synchronous vocal-tract spectral envelope (in dB) from harmonic partial amplitudes.
pub fn compute_harmonic_envelope_db(
    ampl: &[f64],
    f0_norm: f64,
    nfft: usize,
    planner: &mut RealFftPlanner<f64>,
) -> Vec<f64> {
    let ns = nfft / 2 + 1;
    if ampl.is_empty() || f0_norm <= 0.0 {
        return vec![-120.0; ns];
    }
    let nhar = ampl.len();
    let peak = ampl.iter().copied().fold(1.0e-12f64, f64::max).ln();
    let comp_ampl: Vec<f64> = ampl
        .iter()
        .map(|&a| {
            let x = a.max(1.0e-12).ln() - peak;
            let cx = if x > -10.0 { x } else { 0.5 * (x + 10.0) - 10.0 };
            cx.exp()
        })
        .collect();

    let mut x_spec = vec![0.0f64; ns];
    let t_per = ((3.0 / f0_norm) as isize).max(3) as f64;
    let width = ((f0_norm * (nfft as f64) * 1.5).ceil() as isize).max(2);
    for (i, &ca) in comp_ampl.iter().enumerate() {
        let ifreq = f0_norm * ((i + 1) as f64);
        let center = (ifreq * (nfft as f64)).round() as isize;
        let j0 = (center - width).max(0) as usize;
        let j1 = ((center + width + 1).min(ns as isize)).max(0) as usize;
        for j in j0..j1 {
            let omega = ((j as f64) / (nfft as f64) - ifreq) * 2.0 * PI;
            let resp = 0.5 * aliased_sinc(t_per, omega)
                + 0.25 * aliased_sinc(t_per, omega - 2.0 * PI / t_per)
                + 0.25 * aliased_sinc(t_per, omega + 2.0 * PI / t_per);
            let val = resp * ca;
            if val > x_spec[j] {
                x_spec[j] = val;
            }
        }
    }
    for v in &mut x_spec {
        *v *= f0_norm;
    }

    let log_env = cepstral_liftered_log_envelope(&x_spec, nfft, f0_norm, nhar, planner);
    let log2db = 20.0 / std::f64::consts::LN_10;
    log_env
        .into_iter()
        .map(|v| {
            let dec = if v > -10.0 { v } else { 2.0 * (v + 10.0) - 10.0 };
            (dec + peak) * log2db
        })
        .collect()
}

fn rts_kalman_1d(obs: &[f64], process_var: &[f64], meas_var: f64) -> Vec<f64> {
    let n = obs.len();
    if n == 0 {
        return Vec::new();
    }
    let mut xf = vec![0.0f64; n];
    let mut pf = vec![0.0f64; n];
    let mut xpred = obs[0];
    let mut ppred = process_var[0];
    for t in 0..n {
        if t > 0 {
            ppred = pf[t - 1] + process_var[t];
            xpred = xf[t - 1];
        }
        let k = ppred / (ppred + meas_var);
        xf[t] = xpred + k * (obs[t] - xpred);
        pf[t] = ppred - k * ppred;
    }

    let mut xs = vec![0.0f64; n];
    let mut xb = xf[n - 1];
    for t in (1..n).rev() {
        xs[t] = xb;
        let den = pf[t - 1] + process_var[t];
        let gain = if den > 1.0e-18 { pf[t - 1] / den } else { 0.0 };
        xb = xf[t - 1] + gain * (xb - xf[t - 1]);
    }
    xs[0] = xb;
    xs
}

/// Forward-backward RTS Kalman residual breath/fricative PSD tracker (`[nfrm][ns_target]`).
pub fn analyze_aperiodic_psd(
    wav: &[f32],
    noise_wav: &[f32],
    f0_voiced: &[f64],
    fs: f64,
    hop: usize,
    nfrm: usize,
    npsd: usize,
    target_faxis: &[f64],
    planner: &mut RealFftPlanner<f64>,
) -> Vec<Vec<f64>> {
    let fnyq = 0.5 * fs;
    let thop = (hop as f64) / fs;
    let nwin_psd = ((thop * 4.0 * fs).round() as usize).max(64); // 960
    let nfft_psd = nwin_psd.next_power_of_two(); // 1024
    let nspec_psd = nfft_psd / 2 + 1; // 513

    let nfft_spgm = ((0.03 * fs).ceil() as usize).next_power_of_two(); // 2048
    let nspec_spgm = nfft_spgm / 2 + 1;

    let win_psd = blackman_window(nwin_psd);
    let win_psd_pow: f64 = win_psd.iter().map(|w| w * w).sum::<f64>().max(1.0e-12);

    // Parallel per-frame pitch-adaptive spectrogram envelope & Blackman residual PSD
    let per_frame: Vec<(Vec<f64>, Vec<f64>)> = (0..nfrm)
        .into_par_iter()
        .map_init(
            || {
                let mut lp = RealFftPlanner::<f64>::new();
                let r_psd = lp.plan_fft_forward(nfft_psd);
                let r_spgm = lp.plan_fft_forward(nfft_spgm);
                (lp, r_psd, r_spgm)
            },
            |(lp, r2c_psd, r2c_spgm), t| {
                let center = (t * hop) as isize;
                let f0 = f0_voiced[t];

                let w_len = if f0 <= 0.0 {
                    nwin_psd
                } else {
                    ((fs / f0 * 3.0).round() as usize).clamp(64, nfft_spgm)
                };
                let hann = hann_window(w_len);
                let hann_sum = hann.iter().sum::<f64>().max(1.0e-12);
                let mut x_frm = vec![0.0f64; w_len];
                fetch_centered_frame(wav, center, w_len, &mut x_frm);
                let mut spgm_in = vec![0.0f64; nfft_spgm];
                for i in 0..w_len {
                    spgm_in[i] = x_frm[i] * hann[i];
                }
                let mut spgm_out = vec![Complex::new(0.0, 0.0); nspec_spgm];
                let _ = r2c_spgm.process(&mut spgm_in, &mut spgm_out);
                let norm = 2.0 / hann_sum;
                let spgm_mag: Vec<f64> = spgm_out.iter().map(|c| c.norm() * norm).collect();

                let f0_sc = (if f0 <= 0.0 { 200.0 } else { f0 }) / fs;
                let nhar_sc = ((0.5 / f0_sc).round() as usize).saturating_sub(1).max(3);
                let env = cepstral_liftered_log_envelope(&spgm_mag, nfft_spgm, f0_sc, nhar_sc, lp);
                let mut env_sub = vec![0.0f64; nspec_psd];
                for j in 0..nspec_psd {
                    let idx = (j * nfft_spgm / nfft_psd).min(nspec_spgm - 1);
                    env_sub[j] = env[idx] * 2.0;
                }

                let mut wav_frm = vec![0.0f64; nwin_psd];
                fetch_centered_frame(wav, center, nwin_psd, &mut wav_frm);
                let mut psd_in = vec![0.0f64; nfft_psd];
                for i in 0..nwin_psd {
                    psd_in[i] = wav_frm[i] * win_psd[i];
                }
                let mut psd_out = vec![Complex::new(0.0, 0.0); nspec_psd];
                let _ = r2c_psd.process(&mut psd_in, &mut psd_out);

                let mut nos_lp = vec![0.0f64; nspec_psd];
                if f0 <= 0.0 {
                    for j in 0..nspec_psd {
                        nos_lp[j] = (psd_out[j].norm_sqr() / win_psd_pow).max(1.0e-11).ln();
                    }
                } else {
                    let wav_pow: Vec<f64> = psd_out
                        .iter()
                        .map(|c| (c.norm_sqr() / win_psd_pow).max(1.0e-12))
                        .collect();
                    let mut nos_frm = vec![0.0f64; nwin_psd];
                    fetch_centered_frame(noise_wav, center, nwin_psd, &mut nos_frm);
                    psd_in.fill(0.0);
                    for i in 0..nwin_psd {
                        psd_in[i] = nos_frm[i] * win_psd[i];
                    }
                    let _ = r2c_psd.process(&mut psd_in, &mut psd_out);
                    for j in 0..nspec_psd {
                        nos_lp[j] = (psd_out[j].norm_sqr() / win_psd_pow)
                            .min(wav_pow[j])
                            .max(1.0e-11)
                            .ln();
                    }
                }
                (env_sub, nos_lp)
            },
        )
        .collect();

    let mut env_logpow = vec![vec![0.0f64; nfrm]; nspec_psd];
    let mut nos_log_psd = vec![vec![0.0f64; nfrm]; nspec_psd];
    for (t, (es, nl)) in per_frame.into_iter().enumerate() {
        for j in 0..nspec_psd {
            env_logpow[j][t] = es[j];
            nos_log_psd[j][t] = nl[j];
        }
    }

    let _ = planner;
    let smoothed_bins: Vec<Vec<f64>> = (0..nspec_psd)
        .into_par_iter()
        .map(|j| {
            let er = &env_logpow[j];
            let mut q_vec = vec![0.0f64; nfrm];
            for i in 0..nfrm {
                let i0 = i.saturating_sub(1);
                let i2 = (i + 1).min(nfrm - 1);
                let m1 = er[i0] + er[i] + er[i2];
                let m2 = er[i0] * er[i0] + er[i] * er[i] + er[i2] * er[i2];
                q_vec[i] = (m2 / 3.0 - (m1 * m1) / 9.0).max(1.0e-8);
            }
            let mut s = rts_kalman_1d(&nos_log_psd[j], &q_vec, LOG_CHI2_VAR);
            for v in &mut s {
                *v += EULER_MASCHERONI;
            }
            s
        })
        .collect();

    let mut smoothed = vec![vec![0.0f64; nspec_psd]; nfrm];
    for (j, sb) in smoothed_bins.into_iter().enumerate() {
        for i in 0..nfrm {
            smoothed[i][j] = sb[i];
        }
    }

    let src_axis: Vec<f64> = (0..nspec_psd)
        .map(|j| fnyq * (j as f64) / ((nspec_psd - 1) as f64))
        .collect();
    let psd_axis: Vec<f64> = (0..npsd)
        .map(|j| fnyq * (j as f64) / ((npsd.saturating_sub(1).max(1)) as f64))
        .collect();

    let scale_ref = 44_100.0 / fs;
    let db_to_ln = std::f64::consts::LN_10 / 10.0;
    let ns_tgt = target_faxis.len();
    let mut log_sub = vec![0.0f64; npsd];
    let mut db_sub = vec![0.0f64; npsd];
    let mut db_tgt = vec![0.0f64; ns_tgt];
    let mut out = vec![vec![0.0f64; ns_tgt]; nfrm];

    for i in 0..nfrm {
        linear_interp1d(&src_axis, &smoothed[i], &psd_axis, &mut log_sub);
        for j in 0..npsd {
            db_sub[j] = 10.0 * (log_sub[j].exp() * scale_ref + 1.0e-12).log10();
        }
        linear_interp1d(&psd_axis, &db_sub, target_faxis, &mut db_tgt);
        for j in 0..ns_tgt {
            out[i][j] = (db_tgt[j] * db_to_ln).exp();
        }
    }
    out
}
