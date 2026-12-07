use std::f64::consts::PI;

#[derive(Clone, Copy, Debug)]
pub struct LfShape {
    pub t0: f64,
    pub te: f64,
    pub tp: f64,
    pub ta: f64,
    pub ee: f64,
}

impl LfShape {
    /// Map Fant glottal relaxation parameter `Rd` (`[0.02, 3.0]`) to normalized LF timing parameters.
    pub fn from_rd(rd: f64, t0: f64, ee: f64) -> Self {
        let rap = if rd < 0.21 {
            1.0e-6
        } else if rd < 2.7 {
            (-1.0 + 4.8 * rd) / 100.0
        } else {
            0.323 / rd
        };
        let oq_upp = 1.0 - 1.0 / (2.17 * rd);
        let (rkp, rgp) = if rd < 2.7 {
            let rkp = (22.4 + 11.8 * rd) / 100.0;
            let rgp = 0.25 * rkp / ((0.11 * rd) / (0.5 + 1.2 * rkp) - rap);
            (rkp, rgp)
        } else {
            let rgp = 9.3552e-3 + 5.96 / (7.96 - 2.0 * oq_upp);
            let rkp = 2.0 * rgp * oq_upp - 1.0428;
            (rkp, rgp)
        };
        let tp = 1.0 / (2.0 * rgp);
        let te = tp * (rkp + 1.0);
        Self {
            t0,
            te,
            tp,
            ta: rap,
            ee,
        }
    }
}

fn solve_brent_root<F: Fn(f64) -> f64>(func: F, xmin: f64, xmax: f64) -> f64 {
    const EPS: f64 = 1.0e-8;
    let mut a = xmin;
    let mut b = xmax;
    let mut fa = func(a);
    let mut fb = func(b);
    if fa * fb >= 0.0 {
        return 0.5 * (a + b);
    }
    if fa.abs() < fb.abs() {
        std::mem::swap(&mut a, &mut b);
        std::mem::swap(&mut fa, &mut fb);
    }
    let mut c = a;
    let mut fc = fa;
    let mut d = 0.0;
    let mut mflag = true;

    for _ in 0..100 {
        if fb.abs() <= EPS || (a - b).abs() <= EPS {
            break;
        }
        let mut s = if (fa - fc).abs() > 1e-15 && (fb - fc).abs() > 1e-15 {
            a * fb * fc / ((fa - fb) * (fa - fc))
                + b * fa * fc / ((fb - fa) * (fb - fc))
                + c * fa * fb / ((fc - fa) * (fc - fb))
        } else {
            b - fb * (b - a) / (fb - fa)
        };

        let bound = (3.0 * a + b) * 0.25;
        let out_of_bound = if bound <= b { s < bound || s > b } else { s > bound || s < b };
        let cond2 = mflag && (s - b).abs() >= (b - c).abs() * 0.5;
        let cond3 = !mflag && (s - b).abs() >= (c - d).abs() * 0.5;
        let cond4 = mflag && (b - c).abs() < EPS;
        let cond5 = !mflag && (c - d).abs() < EPS;

        if out_of_bound || cond2 || cond3 || cond4 || cond5 {
            s = 0.5 * (a + b);
            if s == b || s == a {
                break;
            }
            mflag = true;
        } else {
            mflag = false;
        }

        let fs = func(s);
        d = c;
        c = b;
        fc = fb;
        if fa * fs < 0.0 {
            b = s;
            fb = fs;
        } else {
            a = s;
            fa = fs;
        }
        if fa.abs() < fb.abs() {
            std::mem::swap(&mut a, &mut b);
            std::mem::swap(&mut fa, &mut fb);
        }
    }
    b
}

#[inline]
fn cmul(ar: f64, ai: f64, br: f64, bi: f64) -> (f64, f64) {
    (ar * br - ai * bi, ar * bi + ai * br)
}

#[inline]
fn cdiv(ar: f64, ai: f64, br: f64, bi: f64) -> (f64, f64) {
    let den = br * br + bi * bi + 1.0e-30;
    ((ar * br + ai * bi) / den, (ai * br - ar * bi) / den)
}

/// Evaluate analytic LF glottal flow derivative magnitude response at `freqs` (Hz).
pub fn lf_glottal_spectrum_mag(mut shape: LfShape, freqs: &[f64]) -> Vec<f64> {
    let mut scale = 1.0;
    const MAX_F0_SCALE: f64 = 800.0;
    if shape.t0 < 1.0 / MAX_F0_SCALE {
        scale = 1.0 / shape.t0 / MAX_F0_SCALE;
        shape.t0 = 1.0 / MAX_F0_SCALE;
    }
    let t0 = shape.t0;
    let te = t0 * shape.te;
    let tp = t0 * shape.tp;
    let ta = t0 * shape.ta;
    let wg = PI / tp;
    let (sin_wte, cos_wte) = (wg * te).sin_cos();

    let e = solve_brent_root(|x| 1.0 - ((te - t0) * x).exp() - ta * x, 1.0, 2.0 / (ta + 1.0e-9));
    let e_te_t0 = (e * (te - t0)).exp();
    let cap_a = (1.0 - e_te_t0) / (e * e * ta) + (te - t0) * e_te_t0 / (e * ta);

    let mut a = 0.0;
    let c_const = wg * wg * sin_wte * cap_a - wg * cos_wte;
    for _ in 0..8 {
        let f = sin_wte * cap_a * a * a + sin_wte * a + wg * (-a * te).exp() + c_const;
        let df = 2.0 * sin_wte * cap_a * a + sin_wte - wg * te * (-a * te).exp();
        if df.abs() > 1e-18 {
            a -= f / df;
        }
    }
    let e0 = -shape.ee / ((a * te).exp() * sin_wte);
    let e1_e_ta = e * (1.0 - e * ta);

    let mut out = Vec::with_capacity(freqs.len());
    for &f in freqs {
        let omega = 2.0 * PI * f / scale;
        if omega.abs() < 1.0e-12 {
            out.push(0.0);
            continue;
        }
        let (ar, ai) = (a, -omega);
        let (sqr, sqi) = cmul(ar, ai, ar, ai);
        let (p1r, p1i) = cdiv(e0, 0.0, sqr + wg * wg, sqi);

        let em = (ar * te).exp();
        let (er, ei) = (em * (ai * te).cos(), em * (ai * te).sin());
        let (m2r, m2i) = cmul(er, ei, ar * sin_wte - wg * cos_wte, ai * sin_wte);
        let (p2r, p2i) = (wg + m2r, m2i);

        let (n3r, n3i) = ((-omega * te).cos(), (-omega * te).sin());
        let (d3r, d3i) = cmul(0.0, e * ta * omega, e, omega);
        let (q3r, q3i) = cdiv(n3r, n3i, d3r, d3i);
        let (p3r, p3i) = (shape.ee * q3r, shape.ee * q3i);

        let (p4r, p4i) = if e1_e_ta < 1.0 {
            (0.0, -e * ta * omega)
        } else {
            let ang = -omega * (t0 - te);
            (e1_e_ta * (1.0 - ang.cos()), -e1_e_ta * ang.sin() - e * ta * omega)
        };

        let (g1r, g1i) = cmul(p1r, p1i, p2r, p2i);
        let (g2r, g2i) = cmul(p3r, p3i, p4r, p4i);
        let mag = ((g1r + g2r).powi(2) + (g1i + g2i).powi(2)).sqrt();
        out.push(if mag.is_finite() { mag } else { 0.0 });
    }
    out
}

/// Acoustic piston-in-baffle lip radiation impedance transfer function (`radius_cm = 1.5`).
pub fn apply_lip_radiation(radius_cm: f64, freq_step_hz: f64, ampl: &mut [f64], inverse: bool) {
    let rr = 128.0 / 9.0 / (PI * PI);
    let lr = 8.0 * radius_cm / 100.0 / (3.0 * PI * 340.0);
    for (i, a) in ampl.iter_mut().enumerate() {
        let omega = freq_step_hz * ((i + 1) as f64) * 2.0 * PI;
        let num = omega * lr * rr;
        let den = (rr * rr + (omega * lr).powi(2)).sqrt();
        let resp = (num / den).max(1.0e-12);
        if inverse {
            *a /= resp;
        } else {
            *a *= resp;
        }
    }
}

/// Precomputed LF glottal spectral template dictionary for robust Itakura-Saito `Rd` fitting.
pub struct GlottalRdSolver {
    candidates: Vec<f64>,
    templates: Vec<Vec<f64>>,
    max_harmonics: usize,
}

impl GlottalRdSolver {
    pub fn new(num_candidates: usize, max_harmonics: usize) -> Self {
        let mut candidates = Vec::with_capacity(num_candidates);
        for i in 0..num_candidates {
            candidates.push(0.02 + (3.0 - 0.02) * (i as f64) / ((num_candidates - 1) as f64));
        }
        let ref_f0 = 200.0;
        let freqs: Vec<f64> = (1..=max_harmonics).map(|k| ref_f0 * (k as f64)).collect();
        let mut templates = Vec::with_capacity(num_candidates);
        for &rd in &candidates {
            let lf = LfShape::from_rd(rd, 1.0 / ref_f0, 1.0);
            let mut spec = lf_glottal_spectrum_mag(lf, &freqs);
            for (j, v) in spec.iter_mut().enumerate() {
                let s = *v / ((j + 1) as f64);
                *v = (s * s).max(1.0e-24);
            }
            templates.push(spec);
        }
        Self {
            candidates,
            templates,
            max_harmonics,
        }
    }

    pub fn estimate_rd(&self, lip_equalized_ampl: &[f64]) -> f64 {
        let nh = lip_equalized_ampl.len().min(self.max_harmonics);
        if nh < 2 {
            return 0.95;
        }
        let obs: Vec<f64> = lip_equalized_ampl[..nh]
            .iter()
            .map(|&a| (a * a).max(1.0e-24))
            .collect();
        let n_cand = self.candidates.len();
        let mut costs = vec![0.0f64; n_cand];

        const HUBER_KNEE: f64 = 1.15;
        let f_hi = HUBER_KNEE.exp() - HUBER_KNEE - 1.0;
        let s_hi = HUBER_KNEE.exp() - 1.0;
        let f_lo = (-HUBER_KNEE).exp() + HUBER_KNEE - 1.0;
        let s_lo = 1.0 - (-HUBER_KNEE).exp();

        for i in 0..n_cand {
            let mut g_num = 0.0f64;
            let mut w_sum = 0.0f64;
            for j in 0..nh {
                let w = 1.0 / ((j + 1) as f64).powf(0.25);
                g_num += w * (obs[j] / self.templates[i][j]);
                w_sum += w;
            }
            let g0 = (g_num / w_sum.max(1.0e-12)).max(1.0e-24);
            let mut g_trimmed = 0.0f64;
            for j in 0..nh {
                let w = 1.0 / ((j + 1) as f64).powf(0.25);
                let rel = (obs[j] / (g0 * self.templates[i][j])).clamp(0.25, 4.0);
                g_trimmed += w * (rel * g0);
            }
            let g_ln = (g_trimmed / w_sum.max(1.0e-12)).max(1.0e-24).ln();

            let mut is_div = 0.0f64;
            for j in 0..nh {
                let w = 1.0 / ((j + 1) as f64).powf(0.25);
                let u = (obs[j].ln() - (self.templates[i][j].ln() + g_ln)).clamp(-12.0, 12.0);
                let d = if u > HUBER_KNEE {
                    f_hi + s_hi * (u - HUBER_KNEE)
                } else if u < -HUBER_KNEE {
                    f_lo + s_lo * (-HUBER_KNEE - u)
                } else {
                    u.exp() - u - 1.0
                };
                is_div += w * d;
            }
            let rd = self.candidates[i].max(0.05);
            let prior = 0.035 * (rd / 0.95).ln().powi(2);
            costs[i] = is_div / w_sum.max(1.0e-12) + prior;
        }

        let mut best_i = 0usize;
        for i in 1..n_cand {
            if costs[i] < costs[best_i] {
                best_i = i;
            }
        }
        if best_i > 0 && best_i + 1 < n_cand {
            let y0 = costs[best_i - 1];
            let y1 = costs[best_i];
            let y2 = costs[best_i + 1];
            let denom = 2.0 * (2.0 * y1 - y0 - y2);
            if denom.abs() > 1.0e-15 {
                let step = self.candidates[1] - self.candidates[0];
                let delta = ((y2 - y0) / denom).clamp(-0.5, 0.5);
                return self.candidates[best_i] + delta * step;
            }
        }
        self.candidates[best_i]
    }
}

/// Symmetric zero-phase triangular moving-average trajectory smoother for continuous `Rd`.
pub fn smooth_rd_contour(x: &[f64], half_window: usize) -> Vec<f64> {
    let n = x.len();
    if n == 0 || half_window == 0 {
        return x.to_vec();
    }
    let mut out = vec![0.0f64; n];
    for i in 0..n {
        let mut acc = 0.0f64;
        let mut w_sum = 0.0f64;
        for d in -(half_window as isize)..=(half_window as isize) {
            let w = (half_window + 1) as f64 - (d.unsigned_abs() as f64);
            let idx = (i as isize + d).clamp(0, (n - 1) as isize) as usize;
            acc += x[idx] * w;
            w_sum += w;
        }
        out[i] = acc / w_sum.max(1.0e-12);
    }
    out
}
