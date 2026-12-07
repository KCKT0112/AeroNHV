pub use aero_dsp;

pub mod dsp;
pub mod format;
pub mod npy;
pub mod ops;
pub mod wav;

use anyhow::{bail, Result};
use dsp::{
    accumulate_phase_cycles, apply_growl_glottal_excitation, apply_growl_pitch_and_rd,
    expand_conditioning_30x, BlitGlottalSource, HarmonicModulator, InputRemap, LtvCepstralTransfer,
    LtvControlArrays, PqmfFilterbank8x65, NHV_QUANTA_PER_FRAME, NHV_QUANTUM_WIDTH, NHV_SAMPLE_RATE,
};
use format::{ModelConfigMeta, NhvmArchive};
use ops::{gelu, sigmoid, AdaConvNeXtBlock, Conv1dEmbed, ConvNeXtBlock, DepthwiseConv1d, LayerNorm, Linear};
use rayon::prelude::*;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct SynthesisOptions<'a> {
    pub seed: u64,
    pub loudness_db: f32,
    pub tension: f32,
    pub breathiness: f32,
    pub voicing: f32,
    pub gender: f32,
    pub growl: f32,
    pub external_noise8: Option<&'a [f32]>,
}

impl<'a> Default for SynthesisOptions<'a> {
    fn default() -> Self {
        Self {
            seed: 42,
            loudness_db: 0.0,
            tension: 0.0,
            breathiness: 0.0,
            voicing: 1.0,
            gender: 0.0,
            growl: 0.0,
            external_noise8: None,
        }
    }
}

pub struct SynthesisOutput {
    pub sample_rate: u32,
    pub waveform: Vec<f32>,
    pub plane_a: Vec<f32>,
    pub plane_b: Vec<f32>,
}

struct ExcitationHead {
    embed: Conv1dEmbed,
    norm: LayerNorm,
    blocks: Vec<ConvNeXtBlock>,
    final_norm: LayerNorm,
    out_proj: Linear,
}

impl ExcitationHead {
    fn from_archive(ar: &NhvmArchive, cfg: &ModelConfigMeta) -> Result<Self> {
        let d = cfg.excitation_hidden_dim;
        let k = cfg.excitation_dw_kernel_size;
        let mut blocks = Vec::with_capacity(cfg.excitation_num_layers);
        for i in 0..cfg.excitation_num_layers {
            blocks.push(ConvNeXtBlock::from_archive(ar, &format!("excitation.blocks.{}", i), d, d * 3, k)?);
        }
        Ok(Self {
            embed: Conv1dEmbed::from_archive(ar, "excitation.embed", d, cfg.input_channels, k)?,
            norm: LayerNorm::from_archive(ar, "excitation.norm", d)?,
            blocks,
            final_norm: LayerNorm::from_archive(ar, "excitation.final_norm", d)?,
            out_proj: Linear::from_archive(ar, "excitation.out_proj", 1, d, true)?,
        })
    }

    fn forward(&self, primary72: &[f32], frames: usize) -> Vec<f32> {
        let mut x = self.embed.forward_seq(primary72, frames);
        self.norm.forward_seq_in_place(&mut x);
        for blk in &self.blocks {
            x = blk.forward_seq(&x, frames);
        }
        self.final_norm.forward_seq_in_place(&mut x);
        let mut raw = self.out_proj.forward_seq(&x, frames);
        for v in raw.iter_mut() {
            let r = v.clamp(-20.0, 20.0);
            *v = 2.9 / ((-r).exp() + 1.0) + 0.1;
        }
        raw
    }
}

struct VocosBackbone {
    embed: Conv1dEmbed,
    norm: LayerNorm,
    blocks: Vec<ConvNeXtBlock>,
    final_norm: LayerNorm,
}

impl VocosBackbone {
    fn from_archive(ar: &NhvmArchive, cfg: &ModelConfigMeta) -> Result<Self> {
        let d = cfg.backbone_dim;
        let inter = cfg.backbone_intermediate_dim;
        let mut blocks = Vec::with_capacity(cfg.backbone_num_layers);
        for i in 0..cfg.backbone_num_layers {
            blocks.push(ConvNeXtBlock::from_archive(
                ar,
                &format!("backbone.convnext.{}", i),
                d,
                inter,
                cfg.backbone_dw_kernel_size,
            )?);
        }
        Ok(Self {
            embed: Conv1dEmbed::from_archive(ar, "backbone.embed", d, cfg.input_channels, cfg.backbone_embed_kernel_size)?,
            norm: LayerNorm::from_archive(ar, "backbone.norm", d)?,
            blocks,
            final_norm: LayerNorm::from_archive(ar, "backbone.final_layer_norm", d)?,
        })
    }

    fn forward(&self, primary72: &[f32], frames: usize) -> Vec<f32> {
        let mut x = self.embed.forward_seq(primary72, frames);
        self.norm.forward_seq_in_place(&mut x);
        for blk in &self.blocks {
            x = blk.forward_seq(&x, frames);
        }
        self.final_norm.forward_seq_in_place(&mut x);
        x
    }
}

struct CepstrumHead {
    dim: usize,
    hidden_dim: usize,
    dwconv: DepthwiseConv1d,
    norm: LayerNorm,
    proj1: Linear,
    proj2: Linear,
}

impl CepstrumHead {
    fn from_archive(ar: &NhvmArchive, cfg: &ModelConfigMeta) -> Result<Self> {
        let d = cfg.backbone_dim;
        let h = cfg.cepstrum_hidden_dim;
        Ok(Self {
            dim: d,
            hidden_dim: h,
            dwconv: DepthwiseConv1d::from_archive(ar, "cepstrum_head.dwconv", d, 3)?,
            norm: LayerNorm::from_archive(ar, "cepstrum_head.norm", d)?,
            proj1: Linear::from_archive(ar, "cepstrum_head.proj1", h, d, true)?,
            proj2: Linear::from_archive(ar, "cepstrum_head.proj2", 1536, h, true)?,
        })
    }

    fn forward(&self, hidden: &[f32], frames: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut x = self.dwconv.forward_seq(hidden, frames);
        for i in 0..x.len() {
            x[i] += hidden[i];
        }
        self.norm.forward_seq_in_place(&mut x);

        let mut harm = vec![0.0f32; frames * 512];
        let mut aspir = vec![0.0f32; frames * 512];
        let mut add = vec![0.0f32; frames * 512];

        let chunk_f = 32usize;
        harm.par_chunks_mut(chunk_f * 512)
            .zip(aspir.par_chunks_mut(chunk_f * 512))
            .zip(add.par_chunks_mut(chunk_f * 512))
            .enumerate()
            .for_each(|(c_idx, ((hc, ac), adc))| {
                let start_f = c_idx * chunk_f;
                let n_f = hc.len() / 512;
                let mut mid = vec![0.0f32; self.hidden_dim];
                let mut out1536 = vec![0.0f32; 1536];
                for f in 0..n_f {
                    let tf = start_f + f;
                    let xf = &x[tf * self.dim..(tf + 1) * self.dim];
                    self.proj1.forward_frame(xf, &mut mid);
                    for v in mid.iter_mut() {
                        *v = gelu(*v);
                    }
                    self.proj2.forward_frame(&mid, &mut out1536);
                    hc[f * 512..(f + 1) * 512].copy_from_slice(&out1536[0..512]);
                    ac[f * 512..(f + 1) * 512].copy_from_slice(&out1536[512..1024]);
                    adc[f * 512..(f + 1) * 512].copy_from_slice(&out1536[1024..1536]);
                }
            });
        (harm, aspir, add)
    }
}

struct HarmonicHead {
    proj1: Linear,
    proj2: Linear,
}

impl HarmonicHead {
    fn from_archive(ar: &NhvmArchive, cfg: &ModelConfigMeta) -> Result<Self> {
        let d = cfg.backbone_dim;
        let h = cfg.harmonic_hidden_dim;
        Ok(Self {
            proj1: Linear::from_archive(ar, "harmonic_head.proj1", h, d, true)?,
            proj2: Linear::from_archive(ar, "harmonic_head.proj2", 10, h, true)?,
        })
    }

    fn forward(&self, hidden: &[f32], frames: usize) -> Vec<f32> {
        let mut h = self.proj1.forward_seq(hidden, frames);
        for v in h.iter_mut() {
            *v = gelu(*v);
        }
        self.proj2.forward_seq(&h, frames)
    }
}

struct AspirationCore {
    subband_dim: usize,
    num_layers: usize,
    filterbank: PqmfFilterbank8x65,
    cond_in_72: Linear,
    cond_in_backbone: Linear,
    cond_to_ada: Linear,
    subband_embed: Conv1dEmbed,
    subband_norm: LayerNorm,
    blocks: Vec<AdaConvNeXtBlock>,
    final_norm: LayerNorm,
    gate_proj1: Linear,
    gate_proj2: Linear,
}

impl AspirationCore {
    fn from_archive(ar: &NhvmArchive, cfg: &ModelConfigMeta) -> Result<Self> {
        let sd = cfg.subband_dim;
        let nl = cfg.subband_num_layers;
        let cond_hidden = ar.get("aspiration_core.cond_in_72.bias")?.shape[0];
        let ada_total = nl * 2 * sd;

        let mut blocks = Vec::with_capacity(nl);
        for i in 0..nl {
            blocks.push(AdaConvNeXtBlock::from_archive(
                ar,
                &format!("aspiration_core.blocks.{}", i),
                sd,
                cfg.subband_intermediate_dim,
                cfg.subband_dw_kernel_size,
            )?);
        }
        Ok(Self {
            subband_dim: sd,
            num_layers: nl,
            filterbank: PqmfFilterbank8x65::from_archive(ar)?,
            cond_in_72: Linear::from_archive(ar, "aspiration_core.cond_in_72", cond_hidden, cfg.input_channels, true)?,
            cond_in_backbone: Linear::from_archive(
                ar,
                "aspiration_core.cond_in_backbone",
                cond_hidden,
                cfg.backbone_dim,
                false,
            )?,
            cond_to_ada: Linear::from_archive(ar, "aspiration_core.cond_to_ada", ada_total, cond_hidden, true)?,
            subband_embed: Conv1dEmbed::from_archive(ar, "aspiration_core.subband_embed", sd, 16, 7)?,
            subband_norm: LayerNorm::from_archive(ar, "aspiration_core.subband_norm", sd)?,
            blocks,
            final_norm: LayerNorm::from_archive(ar, "aspiration_core.final_norm", sd)?,
            gate_proj1: Linear::from_archive(ar, "aspiration_core.gate_proj1", sd, sd, true)?,
            gate_proj2: Linear::from_archive(ar, "aspiration_core.gate_proj2", NHV_QUANTUM_WIDTH, sd, true)?,
        })
    }

    fn forward(
        &self,
        primary72: &[f32],
        backbone_hidden: &[f32],
        lf240: &[f32],
        frames: usize,
        gaussian8: &[f32],
    ) -> Vec<f32> {
        let quanta = frames * NHV_QUANTA_PER_FRAME;
        let analysis8 = self.filterbank.analyze(lf240, frames);

        let c72 = self.cond_in_72.forward_seq(primary72, frames);
        let cbb = self.cond_in_backbone.forward_seq(backbone_hidden, frames);
        let mut cond_frame = vec![0.0f32; c72.len()];
        for i in 0..c72.len() {
            cond_frame[i] = gelu(c72[i] + cbb[i]);
        }
        let ada_stride = self.num_layers * 2 * self.subband_dim;
        let ada_frame = self.cond_to_ada.forward_seq(&cond_frame, frames);
        let ada_quanta = expand_conditioning_30x(&ada_frame, frames, ada_stride);

        let mut in16 = vec![0.0f32; quanta * 16];
        for q in 0..quanta {
            in16[q * 16..q * 16 + 8].copy_from_slice(&analysis8[q * 8..(q + 1) * 8]);
            in16[q * 16 + 8..(q + 1) * 16].copy_from_slice(&gaussian8[q * 8..(q + 1) * 8]);
        }

        let mut x = self.subband_embed.forward_seq(&in16, quanta);
        self.subband_norm.forward_seq_in_place(&mut x);
        for (idx, blk) in self.blocks.iter().enumerate() {
            x = blk.forward_seq(&x, &ada_quanta, ada_stride, idx * 2 * self.subband_dim, quanta);
        }
        self.final_norm.forward_seq_in_place(&mut x);

        let mut g1 = self.gate_proj1.forward_seq(&x, quanta);
        for v in g1.iter_mut() {
            *v = gelu(*v);
        }
        let logits = self.gate_proj2.forward_seq(&g1, quanta);
        let mut gated8 = vec![0.0f32; quanta * 8];
        for i in 0..gated8.len() {
            gated8[i] = gaussian8[i] * sigmoid(logits[i]);
        }
        self.filterbank.synthesize(&gated8, frames)
    }
}

/// Deterministic fast SplitMix64 + Box-Muller standard normal generator.
fn generate_gaussian_noise(len: usize, seed: u64) -> Vec<f32> {
    #[inline(always)]
    fn next_u64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    #[inline(always)]
    fn next_f64_open01(state: &mut u64) -> f64 {
        ((next_u64(state) >> 11) as f64 + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    let mut st = seed ^ 0xd1b5_4a32_d192_ed03;
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        let u1 = next_f64_open01(&mut st);
        let u2 = next_f64_open01(&mut st);
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f64::consts::TAU * u2;
        out.push((r * theta.cos()) as f32);
        if out.len() < len {
            out.push((r * theta.sin()) as f32);
        }
    }
    out
}

pub struct Vocoder {
    pub quant: String,
    pub step: usize,
    input_remap: InputRemap,
    excitation: ExcitationHead,
    backbone: VocosBackbone,
    cepstrum_head: CepstrumHead,
    harmonic_head: HarmonicHead,
    lf_source: BlitGlottalSource,
    harmonic_mod: HarmonicModulator,
    aspiration_core: AspirationCore,
    ltv_transfer: LtvCepstralTransfer,
}

impl Vocoder {
    pub fn load(path: &Path) -> Result<Self> {
        let ar = NhvmArchive::load(path)?;
        let cfg = &ar.header.model_config;
        Ok(Self {
            quant: ar.header.quant.clone(),
            step: ar.header.step,
            input_remap: InputRemap::from_archive(&ar)?,
            excitation: ExcitationHead::from_archive(&ar, cfg)?,
            backbone: VocosBackbone::from_archive(&ar, cfg)?,
            cepstrum_head: CepstrumHead::from_archive(&ar, cfg)?,
            harmonic_head: HarmonicHead::from_archive(&ar, cfg)?,
            lf_source: BlitGlottalSource::from_archive(&ar)?,
            harmonic_mod: HarmonicModulator::from_archive(&ar)?,
            aspiration_core: AspirationCore::from_archive(&ar, cfg)?,
            ltv_transfer: LtvCepstralTransfer::new(),
        })
    }

    pub fn synthesize(&self, final72: &[f32], frames: usize, opts: &SynthesisOptions<'_>) -> Result<SynthesisOutput> {
        if final72.len() != frames * 72 {
            bail!("Expected final72 len {}, got {}", frames * 72, final72.len());
        }
        if frames == 0 {
            return Ok(SynthesisOutput {
                sample_rate: NHV_SAMPLE_RATE as u32,
                waveform: Vec::new(),
                plane_a: Vec::new(),
                plane_b: Vec::new(),
            });
        }

        let primary72 = self.input_remap.normalize(final72, frames);
        let mut f0_hz = Vec::with_capacity(frames);
        let mut f0_raw = Vec::with_capacity(frames);
        let mut voiced = Vec::with_capacity(frames);
        for t in 0..frames {
            let vuv = final72[t * 72];
            let f0 = final72[t * 72 + 1];
            voiced.push(vuv >= 0.5);
            f0_hz.push(f0.max(20.0));
            f0_raw.push(f0.max(1.0));
        }

        let rd_like = self.excitation.forward(&primary72, frames);
        let has_growl = opts.growl > 1.0e-5;
        let (f0_synth, rd_synth) = if has_growl {
            apply_growl_pitch_and_rd(&f0_hz, &rd_like, &voiced, opts.growl, opts.seed)
        } else {
            (f0_hz.clone(), rd_like.clone())
        };
        let phase_cycles = accumulate_phase_cycles(&f0_synth);
        let lf240_base = self
            .lf_source
            .synthesize(&f0_synth, &rd_synth, &voiced, &phase_cycles);

        let backbone_hidden = self.backbone.forward(&primary72, frames);

        let needed_noise = frames * NHV_QUANTA_PER_FRAME * NHV_QUANTUM_WIDTH;
        let owned_noise;
        let noise_slice: &[f32] = if let Some(ext) = opts.external_noise8 {
            if ext.len() < needed_noise {
                bail!("external_noise8 too short: expected {}, got {}", needed_noise, ext.len());
            }
            &ext[..needed_noise]
        } else {
            owned_noise = generate_gaussian_noise(needed_noise, opts.seed);
            &owned_noise
        };

        let aspir_src240 = self
            .aspiration_core
            .forward(&primary72, &backbone_hidden, &lf240_base, frames, noise_slice);
        let harm_ctl10 = self.harmonic_head.forward(&backbone_hidden, frames);
        let add_src240 = self
            .harmonic_mod
            .synthesize(&f0_synth, &phase_cycles, &harm_ctl10, &lf240_base);
        let (harm_ceps, aspir_ceps, add_ceps) = self.cepstrum_head.forward(&backbone_hidden, frames);

        let lf240 = if has_growl {
            apply_growl_glottal_excitation(&lf240_base, &f0_synth, &voiced, opts.growl, opts.seed)
        } else {
            lf240_base
        };

        let is_neutral = !has_growl
            && opts.loudness_db.abs() < 1.0e-6
            && opts.tension.abs() < 1.0e-6
            && opts.breathiness.abs() < 1.0e-6
            && (opts.voicing - 1.0).abs() < 1.0e-6
            && opts.gender.abs() < 1.0e-6;

        let (plane_a, plane_b) = if is_neutral {
            let ha = self.ltv_transfer.filter(&harm_ceps, &lf240, frames, None, &self.lf_source);
            let ad = self.ltv_transfer.filter(&add_ceps, &add_src240, frames, None, &self.lf_source);
            let pb = self.ltv_transfer.filter(&aspir_ceps, &aspir_src240, frames, None, &self.lf_source);
            let mut pa = vec![0.0f32; ha.len()];
            for i in 0..pa.len() {
                pa[i] = ha[i] + ad[i];
            }
            (pa, pb)
        } else {
            let g_eff = opts.growl.max(0.0) * 1.10;
            let eff_tension = opts.tension + 0.55 * g_eff.min(1.2);
            let eff_breath = opts.breathiness + 0.35 * g_eff.min(1.2);

            let base = 10.0f32.powf(opts.loudness_db / 20.0 - 0.300 * eff_tension - 0.275 * eff_breath);
            let aspiration = 10.0f32.powf(opts.loudness_db / 20.0 + 0.375 * eff_breath);
            let asp_ratio = (aspiration + 0.1) / (base + 0.1);
            let harm_ctrl = -0.5 * eff_tension - opts.loudness_db / 120.0;
            let non_asp_scale = base * opts.voicing;

            let gn_vec = vec![opts.gender; frames];
            let hc_vec = vec![harm_ctrl; frames];
            let as_vec = vec![aspiration; frames];
            let ar_vec = vec![asp_ratio; frames];
            let geq_vec: Vec<f32> = if has_growl {
                voiced.iter().map(|&v| if v { g_eff } else { 0.0 }).collect()
            } else {
                Vec::new()
            };

            let ctrl_harm = LtvControlArrays {
                f0_raw: &f0_raw,
                base_shape: &rd_like,
                gender: &gn_vec,
                harmonic_control: Some(&hc_vec),
                growl_eq: if has_growl { Some(&geq_vec) } else { None },
                aspiration_scale: None,
                aspiration_ratio: None,
                is_aspiration: false,
            };
            let ctrl_asp = LtvControlArrays {
                f0_raw: &f0_raw,
                base_shape: &rd_like,
                gender: &gn_vec,
                harmonic_control: None,
                growl_eq: None,
                aspiration_scale: Some(&as_vec),
                aspiration_ratio: Some(&ar_vec),
                is_aspiration: true,
            };

            let ha = self
                .ltv_transfer
                .filter(&harm_ceps, &lf240, frames, Some(&ctrl_harm), &self.lf_source);
            let ad = self
                .ltv_transfer
                .filter(&add_ceps, &add_src240, frames, Some(&ctrl_harm), &self.lf_source);
            let pb = self
                .ltv_transfer
                .filter(&aspir_ceps, &aspir_src240, frames, Some(&ctrl_asp), &self.lf_source);

            let mut pa = vec![0.0f32; ha.len()];
            for i in 0..pa.len() {
                pa[i] = (ha[i] + ad[i]) * non_asp_scale;
            }
            (pa, pb)
        };

        let mut waveform = vec![0.0f32; plane_a.len()];
        for i in 0..waveform.len() {
            waveform[i] = plane_a[i] + plane_b[i];
        }

        Ok(SynthesisOutput {
            sample_rate: NHV_SAMPLE_RATE as u32,
            waveform,
            plane_a,
            plane_b,
        })
    }
}
