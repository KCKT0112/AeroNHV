use crate::format::NhvmArchive;
use anyhow::{bail, Result};
use rayon::prelude::*;

#[inline(always)]
pub fn gelu(x: f32) -> f32 {
    const INV_SQRT2: f32 = std::f32::consts::FRAC_1_SQRT_2;
    let z = x * INV_SQRT2;
    let a = z.abs();
    let erf_abs = if a >= 4.0 {
        1.0
    } else {
        let t = 1.0 / (1.0 + 0.3275911 * a);
        let poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t;
        1.0 - poly * (-a * a).exp()
    };
    let erf = if z < 0.0 { -erf_abs } else { erf_abs };
    0.5 * x * (1.0 + erf)
}

#[inline(always)]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-30.0, 30.0)).exp())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut sum0 = _mm256_setzero_ps();
    let mut sum1 = _mm256_setzero_ps();
    let mut sum2 = _mm256_setzero_ps();
    let mut sum3 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= n {
        sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), sum0);
        sum1 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i + 8)), _mm256_loadu_ps(bp.add(i + 8)), sum1);
        sum2 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i + 16)), _mm256_loadu_ps(bp.add(i + 16)), sum2);
        sum3 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i + 24)), _mm256_loadu_ps(bp.add(i + 24)), sum3);
        i += 32;
    }
    sum0 = _mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3));
    while i + 8 <= n {
        sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), sum0);
        i += 8;
    }
    let hi = _mm256_extractf128_ps(sum0, 1);
    let lo = _mm256_castps256_ps128(sum0);
    let s128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s128);
    let sums = _mm_add_ps(s128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    let mut acc = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
    while i < n {
        acc += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn linear_row_4x_avx2(
    x: &[f32],
    w0: &[f32],
    w1: &[f32],
    w2: &[f32],
    w3: &[f32],
) -> [f32; 4] {
    use std::arch::x86_64::*;
    let n = x.len();
    let xp = x.as_ptr();
    let p0 = w0.as_ptr();
    let p1 = w1.as_ptr();
    let p2 = w2.as_ptr();
    let p3 = w3.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let xv = _mm256_loadu_ps(xp.add(i));
        acc0 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(p0.add(i)), acc0);
        acc1 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(p1.add(i)), acc1);
        acc2 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(p2.add(i)), acc2);
        acc3 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(p3.add(i)), acc3);
        i += 8;
    }
    #[inline(always)]
    unsafe fn hsum256(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s128 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(s128);
        let sums = _mm_add_ps(s128, shuf);
        let shuf2 = _mm_movehl_ps(sums, sums);
        _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
    }
    let mut r0 = hsum256(acc0);
    let mut r1 = hsum256(acc1);
    let mut r2 = hsum256(acc2);
    let mut r3 = hsum256(acc3);
    while i < n {
        let xv = *xp.add(i);
        r0 += xv * *p0.add(i);
        r1 += xv * *p1.add(i);
        r2 += xv * *p2.add(i);
        r3 += xv * *p3.add(i);
        i += 1;
    }
    [r0, r1, r2, r3]
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32], use_avx2: bool) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if use_avx2 {
            // SAFETY: guarded by runtime feature detection
            return unsafe { dot_f32_avx2(a, b) };
        }
    }
    let _ = use_avx2;
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

pub struct Linear {
    pub in_dim: usize,
    pub out_dim: usize,
    pub weight: Vec<f32>, // [out_dim, in_dim]
    pub bias: Option<Vec<f32>>,
    use_avx2: bool,
}

impl Linear {
    pub fn from_archive(ar: &NhvmArchive, prefix: &str, out_dim: usize, in_dim: usize, has_bias: bool) -> Result<Self> {
        let wt = ar.get(&format!("{}.weight", prefix))?;
        if wt.shape != [out_dim, in_dim] {
            bail!("{}.weight shape mismatch: expected [{}, {}], got {:?}", prefix, out_dim, in_dim, wt.shape);
        }
        let bias = if has_bias {
            Some(ar.get_1d(&format!("{}.bias", prefix), out_dim)?)
        } else {
            None
        };
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;

        Ok(Self {
            in_dim,
            out_dim,
            weight: wt.data.clone(),
            bias,
            use_avx2,
        })
    }

    #[inline]
    pub fn forward_frame(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.in_dim);
        debug_assert_eq!(out.len(), self.out_dim);
        if let Some(ref b) = self.bias {
            out.copy_from_slice(b);
        } else {
            out.fill(0.0);
        }

        #[cfg(target_arch = "x86_64")]
        if self.use_avx2 {
            let mut o = 0usize;
            while o + 4 <= self.out_dim {
                let w0 = &self.weight[o * self.in_dim..(o + 1) * self.in_dim];
                let w1 = &self.weight[(o + 1) * self.in_dim..(o + 2) * self.in_dim];
                let w2 = &self.weight[(o + 2) * self.in_dim..(o + 3) * self.in_dim];
                let w3 = &self.weight[(o + 3) * self.in_dim..(o + 4) * self.in_dim];
                let sums = unsafe { linear_row_4x_avx2(x, w0, w1, w2, w3) };
                out[o] += sums[0];
                out[o + 1] += sums[1];
                out[o + 2] += sums[2];
                out[o + 3] += sums[3];
                o += 4;
            }
            while o < self.out_dim {
                let w = &self.weight[o * self.in_dim..(o + 1) * self.in_dim];
                out[o] += unsafe { dot_f32_avx2(x, w) };
                o += 1;
            }
            return;
        }

        for o in 0..self.out_dim {
            let w = &self.weight[o * self.in_dim..(o + 1) * self.in_dim];
            out[o] += dot_f32(x, w, self.use_avx2);
        }
    }

    pub fn forward_seq(&self, x: &[f32], frames: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; frames * self.out_dim];
        let chunk_frames = 32usize;
        out.par_chunks_mut(chunk_frames * self.out_dim)
            .enumerate()
            .for_each(|(c_idx, out_chunk)| {
                let start_f = c_idx * chunk_frames;
                let n_f = out_chunk.len() / self.out_dim;
                for f in 0..n_f {
                    let xf = &x[(start_f + f) * self.in_dim..(start_f + f + 1) * self.in_dim];
                    let yf = &mut out_chunk[f * self.out_dim..(f + 1) * self.out_dim];
                    self.forward_frame(xf, yf);
                }
            });
        out
    }
}

pub struct Conv1dEmbed {
    pub in_dim: usize,
    pub out_dim: usize,
    pub kernel_size: usize,
    proj: Linear,
}

impl Conv1dEmbed {
    pub fn from_archive(ar: &NhvmArchive, prefix: &str, out_dim: usize, in_dim: usize, kernel_size: usize) -> Result<Self> {
        let wt = ar.get(&format!("{}.weight", prefix))?;
        if wt.shape != [out_dim, in_dim, kernel_size] {
            bail!(
                "{}.weight shape mismatch: expected [{}, {}, {}], got {:?}",
                prefix,
                out_dim,
                in_dim,
                kernel_size,
                wt.shape
            );
        }
        // Permute [out_dim, in_dim, K] -> [out_dim, K * in_dim] so sliding window over [T_pad, in_dim] is contiguous!
        let mut perm = vec![0.0f32; out_dim * kernel_size * in_dim];
        for o in 0..out_dim {
            for c in 0..in_dim {
                for k in 0..kernel_size {
                    perm[(o * kernel_size + k) * in_dim + c] = wt.data[(o * in_dim + c) * kernel_size + k];
                }
            }
        }
        let bias = ar.get_1d(&format!("{}.bias", prefix), out_dim)?;
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;

        Ok(Self {
            in_dim,
            out_dim,
            kernel_size,
            proj: Linear {
                in_dim: kernel_size * in_dim,
                out_dim,
                weight: perm,
                bias: Some(bias),
                use_avx2,
            },
        })
    }

    pub fn forward_seq(&self, x: &[f32], frames: usize) -> Vec<f32> {
        let pad = self.kernel_size / 2;
        let t_pad = frames + 2 * pad;
        let mut x_pad = vec![0.0f32; t_pad * self.in_dim];
        x_pad[pad * self.in_dim..(pad + frames) * self.in_dim].copy_from_slice(x);

        let mut out = vec![0.0f32; frames * self.out_dim];
        let win_span = self.kernel_size * self.in_dim;
        let chunk_frames = 32usize;
        out.par_chunks_mut(chunk_frames * self.out_dim)
            .enumerate()
            .for_each(|(c_idx, out_chunk)| {
                let start_f = c_idx * chunk_frames;
                let n_f = out_chunk.len() / self.out_dim;
                for f in 0..n_f {
                    let tf = start_f + f;
                    let win = &x_pad[tf * self.in_dim..tf * self.in_dim + win_span];
                    let yf = &mut out_chunk[f * self.out_dim..(f + 1) * self.out_dim];
                    self.proj.forward_frame(win, yf);
                }
            });
        out
    }
}

pub struct DepthwiseConv1d {
    pub dim: usize,
    pub kernel_size: usize,
    pub weight_kc: Vec<f32>, // [K, dim]
    pub bias: Vec<f32>,
}

impl DepthwiseConv1d {
    pub fn from_archive(ar: &NhvmArchive, prefix: &str, dim: usize, kernel_size: usize) -> Result<Self> {
        let wt = ar.get(&format!("{}.weight", prefix))?;
        if wt.shape != [dim, 1, kernel_size] {
            bail!("{}.weight shape mismatch: expected [{}, 1, {}], got {:?}", prefix, dim, kernel_size, wt.shape);
        }
        let mut weight_kc = vec![0.0f32; kernel_size * dim];
        for c in 0..dim {
            for k in 0..kernel_size {
                weight_kc[k * dim + c] = wt.data[c * kernel_size + k];
            }
        }
        let bias = ar.get_1d(&format!("{}.bias", prefix), dim)?;
        Ok(Self {
            dim,
            kernel_size,
            weight_kc,
            bias,
        })
    }

    pub fn forward_seq(&self, x: &[f32], frames: usize) -> Vec<f32> {
        let pad = (self.kernel_size / 2) as isize;
        let t_isize = frames as isize;
        let mut out = vec![0.0f32; frames * self.dim];
        let chunk_frames = 64usize;
        out.par_chunks_mut(chunk_frames * self.dim)
            .enumerate()
            .for_each(|(c_idx, out_chunk)| {
                let start_f = c_idx * chunk_frames;
                let n_f = out_chunk.len() / self.dim;
                for f in 0..n_f {
                    let t = (start_f + f) as isize;
                    let dst = &mut out_chunk[f * self.dim..(f + 1) * self.dim];
                    dst.copy_from_slice(&self.bias);
                    for k in 0..self.kernel_size {
                        let src_t = t + (k as isize) - pad;
                        if src_t >= 0 && src_t < t_isize {
                            let xs = &x[(src_t as usize) * self.dim..(src_t as usize + 1) * self.dim];
                            let wk = &self.weight_kc[k * self.dim..(k + 1) * self.dim];
                            for c in 0..self.dim {
                                dst[c] = xs[c].mul_add(wk[c], dst[c]);
                            }
                        }
                    }
                }
            });
        out
    }
}

pub struct LayerNorm {
    pub dim: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl LayerNorm {
    pub fn from_archive(ar: &NhvmArchive, prefix: &str, dim: usize) -> Result<Self> {
        Ok(Self {
            dim,
            weight: ar.get_1d(&format!("{}.weight", prefix), dim)?,
            bias: ar.get_1d(&format!("{}.bias", prefix), dim)?,
        })
    }

    #[inline]
    pub fn forward_frame_in_place(&self, x: &mut [f32]) {
        let inv_n = 1.0 / (self.dim as f32);
        let mean = x.iter().copied().sum::<f32>() * inv_n;
        let var = x
            .iter()
            .map(|&v| {
                let d = v - mean;
                d * d
            })
            .sum::<f32>()
            * inv_n;
        let inv_std = 1.0 / (var + 1.0e-6).sqrt();
        for c in 0..self.dim {
            x[c] = (x[c] - mean) * inv_std * self.weight[c] + self.bias[c];
        }
    }

    pub fn forward_seq_in_place(&self, x: &mut [f32]) {
        x.par_chunks_mut(self.dim * 64).for_each(|chunk| {
            for frame in chunk.chunks_exact_mut(self.dim) {
                self.forward_frame_in_place(frame);
            }
        });
    }
}

pub struct ConvNeXtBlock {
    pub dim: usize,
    pub inter_dim: usize,
    pub dwconv: DepthwiseConv1d,
    pub norm: LayerNorm,
    pub pwconv1: Linear,
    pub pwconv2: Linear,
    pub gamma: Vec<f32>,
}

impl ConvNeXtBlock {
    pub fn from_archive(ar: &NhvmArchive, prefix: &str, dim: usize, inter_dim: usize, dw_k: usize) -> Result<Self> {
        Ok(Self {
            dim,
            inter_dim,
            dwconv: DepthwiseConv1d::from_archive(ar, &format!("{}.dwconv", prefix), dim, dw_k)?,
            norm: LayerNorm::from_archive(ar, &format!("{}.norm", prefix), dim)?,
            pwconv1: Linear::from_archive(ar, &format!("{}.pwconv1", prefix), inter_dim, dim, true)?,
            pwconv2: Linear::from_archive(ar, &format!("{}.pwconv2", prefix), dim, inter_dim, true)?,
            gamma: ar.get_1d(&format!("{}.gamma", prefix), dim)?,
        })
    }

    pub fn forward_seq(&self, x: &[f32], frames: usize) -> Vec<f32> {
        let mut h = self.dwconv.forward_seq(x, frames);
        let chunk_frames = 32usize;
        h.par_chunks_mut(chunk_frames * self.dim)
            .enumerate()
            .for_each(|(c_idx, h_chunk)| {
                let start_f = c_idx * chunk_frames;
                let n_f = h_chunk.len() / self.dim;
                let mut mid = vec![0.0f32; self.inter_dim];
                let mut proj = vec![0.0f32; self.dim];
                for f in 0..n_f {
                    let tf = start_f + f;
                    let hf = &mut h_chunk[f * self.dim..(f + 1) * self.dim];
                    self.norm.forward_frame_in_place(hf);
                    self.pwconv1.forward_frame(hf, &mut mid);
                    for v in mid.iter_mut() {
                        *v = gelu(*v);
                    }
                    self.pwconv2.forward_frame(&mid, &mut proj);
                    let res = &x[tf * self.dim..(tf + 1) * self.dim];
                    for c in 0..self.dim {
                        hf[c] = res[c] + proj[c] * self.gamma[c];
                    }
                }
            });
        h
    }
}

pub struct AdaConvNeXtBlock {
    pub dim: usize,
    pub inter_dim: usize,
    pub dwconv: DepthwiseConv1d,
    pub pwconv1: Linear,
    pub pwconv2: Linear,
    pub gamma: Vec<f32>,
}

impl AdaConvNeXtBlock {
    pub fn from_archive(ar: &NhvmArchive, prefix: &str, dim: usize, inter_dim: usize, dw_k: usize) -> Result<Self> {
        Ok(Self {
            dim,
            inter_dim,
            dwconv: DepthwiseConv1d::from_archive(ar, &format!("{}.dwconv", prefix), dim, dw_k)?,
            pwconv1: Linear::from_archive(ar, &format!("{}.pwconv1", prefix), inter_dim, dim, true)?,
            pwconv2: Linear::from_archive(ar, &format!("{}.pwconv2", prefix), dim, inter_dim, true)?,
            gamma: ar.get_1d(&format!("{}.gamma", prefix), dim)?,
        })
    }

    pub fn forward_seq(&self, x: &[f32], ada_all: &[f32], ada_stride: usize, ada_offset: usize, quanta: usize) -> Vec<f32> {
        let mut h = self.dwconv.forward_seq(x, quanta);
        let inv_n = 1.0 / (self.dim as f32);
        let chunk_q = 128usize;
        h.par_chunks_mut(chunk_q * self.dim)
            .enumerate()
            .for_each(|(c_idx, h_chunk)| {
                let start_q = c_idx * chunk_q;
                let n_q = h_chunk.len() / self.dim;
                let mut mid = vec![0.0f32; self.inter_dim];
                let mut proj = vec![0.0f32; self.dim];
                for q in 0..n_q {
                    let tq = start_q + q;
                    let hq = &mut h_chunk[q * self.dim..(q + 1) * self.dim];
                    let mean = hq.iter().copied().sum::<f32>() * inv_n;
                    let var = hq.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() * inv_n;
                    let inv_std = 1.0 / (var + 1.0e-6).sqrt();

                    let ada_row = &ada_all[tq * ada_stride..(tq + 1) * ada_stride];
                    let scale = &ada_row[ada_offset..ada_offset + self.dim];
                    let shift = &ada_row[ada_offset + self.dim..ada_offset + 2 * self.dim];
                    for c in 0..self.dim {
                        hq[c] = (hq[c] - mean) * inv_std * (1.0 + scale[c]) + shift[c];
                    }
                    self.pwconv1.forward_frame(hq, &mut mid);
                    for v in mid.iter_mut() {
                        *v = gelu(*v);
                    }
                    self.pwconv2.forward_frame(&mid, &mut proj);
                    let res = &x[tq * self.dim..(tq + 1) * self.dim];
                    for c in 0..self.dim {
                        hq[c] = res[c] + proj[c] * self.gamma[c];
                    }
                }
            });
        h
    }
}
