use anyhow::{bail, Context, Result};
use serde::Deserialize;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

const MAGIC: &[u8; 8] = b"NHVM\x01\x00\x00\x00";

#[derive(Debug, Clone, Deserialize)]
pub struct ModelConfigMeta {
    #[serde(default = "default_72")]
    pub input_channels: usize,
    #[serde(default = "default_512")]
    pub backbone_dim: usize,
    #[serde(default = "default_1536")]
    pub backbone_intermediate_dim: usize,
    #[serde(default = "default_8")]
    pub backbone_num_layers: usize,
    #[serde(default = "default_7")]
    pub backbone_dw_kernel_size: usize,
    #[serde(default = "default_7")]
    pub backbone_embed_kernel_size: usize,
    #[serde(default = "default_256")]
    pub excitation_hidden_dim: usize,
    #[serde(default = "default_2")]
    pub excitation_num_layers: usize,
    #[serde(default = "default_7")]
    pub excitation_dw_kernel_size: usize,
    #[serde(default = "default_96")]
    pub subband_dim: usize,
    #[serde(default = "default_288")]
    pub subband_intermediate_dim: usize,
    #[serde(default = "default_4")]
    pub subband_num_layers: usize,
    #[serde(default = "default_21")]
    pub subband_dw_kernel_size: usize,
    #[serde(default = "default_512")]
    pub cepstrum_hidden_dim: usize,
    #[serde(default = "default_128")]
    pub harmonic_hidden_dim: usize,
}

fn default_72() -> usize { 72 }
fn default_512() -> usize { 512 }
fn default_1536() -> usize { 1536 }
fn default_8() -> usize { 8 }
fn default_7() -> usize { 7 }
fn default_256() -> usize { 256 }
fn default_2() -> usize { 2 }
fn default_96() -> usize { 96 }
fn default_288() -> usize { 288 }
fn default_4() -> usize { 4 }
fn default_21() -> usize { 21 }
fn default_128() -> usize { 128 }

#[derive(Debug, Clone, Deserialize)]
pub struct TensorEntryMeta {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: String,
    pub offset: usize,
    pub nbytes: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct NhvmHeader {
    pub format: String,
    pub quant: String,
    pub step: usize,
    pub model_config: ModelConfigMeta,
    pub tensors: Vec<TensorEntryMeta>,
}

pub struct LoadedTensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

pub struct NhvmArchive {
    pub header: NhvmHeader,
    tensors: HashMap<String, LoadedTensor>,
}

#[inline(always)]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x03ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127u32 - 14u32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

impl NhvmArchive {
    pub fn load(path: &Path) -> Result<Self> {
        let raw = fs::read(path).with_context(|| format!("failed to read model file {}", path.display()))?;
        if raw.len() < 16 || &raw[0..8] != MAGIC {
            bail!("Invalid NHVM model header in {}", path.display());
        }
        let hdr_len = u64::from_le_bytes(raw[8..16].try_into().unwrap()) as usize;
        if 16 + hdr_len > raw.len() {
            bail!("Truncated NHVM JSON header in {}", path.display());
        }
        let header: NhvmHeader = serde_json::from_slice(&raw[16..16 + hdr_len])
            .with_context(|| "failed to parse NHVM JSON header")?;
        let blob_start = ((16 + hdr_len + 63) / 64) * 64;
        if blob_start > raw.len() {
            bail!("Truncated NHVM tensor payload");
        }
        let blob = &raw[blob_start..];

        let mut tensors = HashMap::with_capacity(header.tensors.len());
        for meta in &header.tensors {
            let end = meta.offset.checked_add(meta.nbytes).context("tensor offset overflow")?;
            if end > blob.len() {
                bail!("Tensor {} exceeds file bounds ({} > {})", meta.name, end, blob.len());
            }
            let slice = &blob[meta.offset..end];
            let numel: usize = meta.shape.iter().copied().product();
            let mut data = Vec::with_capacity(numel);

            match meta.dtype.as_str() {
                "f32" => {
                    if slice.len() != numel * 4 {
                        bail!("f32 size mismatch for {}", meta.name);
                    }
                    for ch in slice.chunks_exact(4) {
                        data.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
                    }
                }
                "f16" => {
                    if slice.len() != numel * 2 {
                        bail!("f16 size mismatch for {}", meta.name);
                    }
                    for ch in slice.chunks_exact(2) {
                        data.push(f16_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
                    }
                }
                "q8_0" => {
                    if numel % 32 != 0 || slice.len() != (numel / 32) * 34 {
                        bail!("q8_0 size mismatch for {}", meta.name);
                    }
                    for blk in slice.chunks_exact(34) {
                        let scale = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                        for &qb in &blk[2..34] {
                            data.push((qb as i8 as f32) * scale);
                        }
                    }
                }
                other => bail!("Unsupported tensor dtype `{}` on {}", other, meta.name),
            }
            tensors.insert(meta.name.clone(), LoadedTensor { shape: meta.shape.clone(), data });
        }

        Ok(Self { header, tensors })
    }

    pub fn get(&self, name: &str) -> Result<&LoadedTensor> {
        self.tensors
            .get(name)
            .with_context(|| format!("Missing tensor `{}` in NHVM archive", name))
    }

    pub fn get_1d(&self, name: &str, expected_len: usize) -> Result<Vec<f32>> {
        let t = self.get(name)?;
        if t.data.len() != expected_len {
            bail!("Tensor `{}` expected len {}, got {:?}", name, expected_len, t.shape);
        }
        Ok(t.data.clone())
    }

    pub fn get_scalar(&self, name: &str) -> Result<f32> {
        let t = self.get(name)?;
        if t.data.len() != 1 {
            bail!("Tensor `{}` expected scalar, got {:?}", name, t.shape);
        }
        Ok(t.data[0])
    }
}
