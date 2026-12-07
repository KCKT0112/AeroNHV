use anyhow::{bail, Context, Result};
use std::fs;
use std::io::Write;
use std::path::Path;

pub use aerosep::npy::read_npy_1d_f32;

/// Write a `[frames, 72]` row-major `float32` feature matrix as a standard NumPy v1.0 `.npy` file.
pub fn write_npy_final72(path: &Path, frames: usize, data: &[f32]) -> Result<()> {
    if data.len() != frames * 72 {
        bail!(
            "final72 length mismatch: expected {} ({} * 72), got {}",
            frames * 72,
            frames,
            data.len()
        );
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let dict = format!(
        "{{'descr': '<f4', 'fortran_order': False, 'shape': ({}, 72), }}",
        frames
    );
    let base_len = 10 + dict.len() + 1;
    let pad_len = ((base_len + 63) / 64) * 64 - base_len;
    let hdr_len = dict.len() + pad_len + 1;

    let mut f = fs::File::create(path).with_context(|| format!("failed to create {}", path.display()))?;
    f.write_all(b"\x93NUMPY\x01\x00")?;
    f.write_all(&(hdr_len as u16).to_le_bytes())?;
    f.write_all(dict.as_bytes())?;
    if pad_len > 0 {
        f.write_all(&vec![b' '; pad_len])?;
    }
    f.write_all(b"\n")?;

    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    f.write_all(&bytes)?;
    Ok(())
}
