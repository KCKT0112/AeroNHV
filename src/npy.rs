use anyhow::{bail, Context, Result};
use std::fs;
use std::path::Path;

/// Read a float32 `.npy` file of shape `[T, 72]` or `[1, T, 72]` into `(frames, flat_f72)`.
pub fn read_npy_final72(path: &Path) -> Result<(usize, Vec<f32>)> {
    let raw = fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;
    if raw.len() < 10 || &raw[0..6] != b"\x93NUMPY" {
        bail!("Not a valid NumPy .npy file: {}", path.display());
    }
    let major = raw[6];
    let (hdr_len, data_offset) = match major {
        1 => (u16::from_le_bytes([raw[8], raw[9]]) as usize, 10usize),
        2 | 3 => (u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize, 12usize),
        _ => bail!("Unsupported .npy version {}", major),
    };
    let payload_start = data_offset + hdr_len;
    if payload_start > raw.len() {
        bail!("Truncated .npy header in {}", path.display());
    }
    let hdr_str = std::str::from_utf8(&raw[data_offset..payload_start])
        .unwrap_or("")
        .trim();

    if !(hdr_str.contains("'<f4'") || hdr_str.contains("\"<f4\"") || hdr_str.contains("'f4'")) {
        bail!("Expected little-endian float32 ('<f4') .npy file, got header: {}", hdr_str);
    }
    if hdr_str.contains("'fortran_order': True") || hdr_str.contains("\"fortran_order\": True") {
        bail!("Fortran-ordered .npy arrays are not supported; save contiguous C-order float32");
    }

    let shape = parse_npy_shape(hdr_str)?;
    let frames = match shape.as_slice() {
        [t, 72] => *t,
        [1, t, 72] => *t,
        _ => bail!("Expected final72 shape [T, 72] or [1, T, 72], got {:?}", shape),
    };

    let expected_bytes = frames * 72 * 4;
    let data_slice = &raw[payload_start..];
    if data_slice.len() < expected_bytes {
        bail!(
            "Truncated .npy payload in {}: expected {} bytes, got {}",
            path.display(),
            expected_bytes,
            data_slice.len()
        );
    }

    let mut out = Vec::with_capacity(frames * 72);
    for ch in data_slice[..expected_bytes].chunks_exact(4) {
        out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
    }
    Ok((frames, out))
}

fn parse_npy_shape(hdr: &str) -> Result<Vec<usize>> {
    let idx = hdr.find("shape").context("missing `shape` in .npy header")?;
    let after = &hdr[idx..];
    let lparen = after.find('(').context("missing `(` in .npy shape")?;
    let rparen = after[lparen..].find(')').context("missing `)` in .npy shape")? + lparen;
    let inner = &after[lparen + 1..rparen];
    let mut dims = Vec::new();
    for part in inner.split(',') {
        let s = part.trim();
        if !s.is_empty() {
            dims.push(s.parse::<usize>().with_context(|| format!("invalid dim `{}`", s))?);
        }
    }
    Ok(dims)
}
