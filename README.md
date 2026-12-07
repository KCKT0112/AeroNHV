<div align="center">

# AeroNHV

**48 kHz / 200 Hz Dual-Plane Neural Harmonic-Noise Singing Vocoder**  
*Zero-DLL Pure-Rust Native Inference Engine (`17.4 MB` Mixed-Precision `Q8_0` / `29.6 MB` `FP16`)*

[![Sample Rate](https://img.shields.io/badge/Audio-48%2C000%20Hz%20%2F%20hop%20240-0969da)](#1-overview--highlights)
[![Runtime](https://img.shields.io/badge/Inference-100%25%20Pure%20Rust%20(Zero%20DLLs)-dea584)](#4-quick-start-cli--rust-library)
[![Model Size](https://img.shields.io/badge/Weights-17.4%20MB%20(Q8__0)%20%7C%2029.6%20MB%20(FP16)-2da44e)](#5-pretrained-weights)
[![Code License](https://img.shields.io/badge/Code%20License-MIT-brightgreen)](./LICENSE)

</div>

---

## 1. Overview & Highlights

**AeroNHV** is a 48,000 Hz full-band **Dual-Plane Neural Harmonic-Noise Source-Filter Singing Vocoder** designed for Singing Voice Synthesis (SVS) and Singing Voice Conversion (SVC). Instead of relying on heavy black-box transposed-convolution upsamplers (e.g., HiFi-GAN / WaveNet) that suffer from phase discontinuities, pitch-breath entanglement, or 16 kHz bandwidth caps, **AeroNHV** explicitly decomposes singing voices into two physically interpretable acoustic planes at `hop_size = 240` (`200 Hz` frame rate):

- **Plane A (Phase-Locked Glottal Harmonics)**: Driven by a band-limited impulse train / Liljencrants-Fant (**BLIT/LF**) physical glottal source (`f64` exact phase accumulation + 8192-point cubic-Lagrange wavetable) and subharmonic modulator, shaped by a 1024-point Linear Time-Variant (**LTV**) cepstral vocal-tract filter. Produces pitch-exact vibrato, falsetto, and chest resonance with **zero unvoiced noise leakage**.
- **Plane B (Silky Subband Aspiration & Fricatives)**: Driven by an 8-band 65-tap Pseudo-QMF (**PQMF**) subband **AdaConvNeXt** core conditioned on glottal envelope and acoustic context, followed by a group-delay phase-regularized 1024-point LTV filter. Reconstructs transparent `0–24 kHz` full-band breath (`h`, `s`, `sh`, inter-phrase inhales) free of metallic phase buzz or circular wraparound artifacts.
- **100% Pure-Rust Native Inference (`nhv-infer` + `aero-dsp`)**: Zero Python, zero PyTorch, and zero `onnxruntime.dll` / C++ runtime dependencies. Compiles to standalone executables (`~2.4 MB`) with runtime **AVX2 + FMA** SIMD acceleration and **Rayon** multi-core parallelism (`10x–13.6x` real-time vocoding; `10.4x` real-time `.wav -> [T, 72]` preprocessing via built-in `aero-dsp` + [**AeroSep**](https://github.com/KCKT0112/AeroSep), achieving `5.5x` real-time end-to-end `.wav -> .wav` on CPU).
- **Continuous 6D Vocal Expression & Harsh/Growl Controls**: Real-time physical vocal-tract, glottal `Rd`, and ventricular subharmonic/fry reshaping (`--loudness-db`, `--tension`, `--breathiness`, `--voicing`, `--gender`, `--growl`) directly inside the source-filter domain without retraining.

> **Note on Open-Source Scope**: This repository releases the **complete standalone Pure-Rust inference library, CLI, and weight-packing toolchain**. Pretrained weights (`ckpt` and `.nhvm` formats) are provided as separate release packages. Training pipelines are currently not included in this repository.

---

## 2. Visual Spectrogram Comparison

### 2.1 Multi-Model 48 kHz Mel & High-Frequency Air Comparison
Comparison against official pretrained checkpoints from [`openvpi/SingingVocoders`](https://github.com/openvpi/SingingVocoders) (`NSF-HiFiGAN` and `PC-NSF-HiFiGAN 2025.02`) on breathy female singing (`48 kHz`):

![48 kHz Mel-Spectrogram Comparison](./assets/mel_comparison.png)

### 2.2 Dual-Plane Physical Decomposition (`Waveform = Plane A + Plane B`)
AeroNHV cleanly separates deterministic vocal-fold harmonics (**Plane A**) from stochastic full-band aspiration and consonants (**Plane B**):

![Dual-Plane Physical Source-Filter Synthesis](./assets/dual_plane_decomposition.png)

---

## 3. Architecture & Benchmark vs. `openvpi/SingingVocoders`

### 3.1 Generator Inference Architecture

```text
[T, 72] Acoustic & Pitch Features (200 Hz, hop = 240 @ 48 kHz)
   │
   ├──► Physical Input Remap ──► Excitation ConvNeXt ──► Rd(t) + f64 Phase ──► BLIT/LF Glottal Source
   │                                                                                 │
   └──► Vocos 1D ConvNeXt Backbone (512d × 8L)                                       ├──► Subharmonic Modulator
           │                                                                         │          │
           ├──► Cepstrum Head (dwconv + MLP) ──► [harm_ceps, aspir_ceps, add_ceps]   │          │
           │                                             │                           ▼          ▼
           └──► 8-Band PQMF AdaConvNeXt Core ◄───────────┼─── PQMF Analysis ◄────── Plane A Excitation
                   (Subband Gated Gaussian)              │                               │
                              │                          ▼                               ▼
                              └──► PQMF Synthesis ──► LTV Filter (Plane B)       LTV Filter (Plane A)
                                                         │                               │
                                                         └───────────► ( + ) ◄───────────┘
                                                                         │
                                                                         ▼
                                                           48,000 Hz Output Waveform
```

### 3.2 Quantitative Evaluation vs. [`openvpi/SingingVocoders`](https://github.com/openvpi/SingingVocoders)

Evaluated across multi-style singing vocals (breathy female pop, high soprano/vibrato, male mixed voice, and 25.6s out-of-domain fast Japanese pop). Because `NSF-HiFiGAN` and `PC-NSF-HiFiGAN` operate at `44.1 kHz` with a `16 kHz` Mel ceiling, we report **both** fair common-passband `MCD (40–16k Hz)` and full-band `48 kHz` metrics (`MCD 40–24k Hz`, `LSD 0–24k Hz`, `HF-LSD 10–24k Hz`):

| Vocoder Model | SR / Hop | Runtime & Footprint | `MCD` (`40–16k` ↓) | `MCD` (`40–24k` ↓) | `LSD` (`0–24k` ↓) | `HF-LSD` (`10–24k` ↓) | `V/UV F1` (↑) | CPU Speed (`RTF⁻¹` ↑) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NSF-HiFiGAN** (`SingingVocoders`) | 44.1k / 512 | PyTorch (`54.2 MB`) | `1.88 dB` | `3.32 dB` | `14.46 dB` | `17.86 dB` | `0.9821` | `2.44x` |
| **PC-NSF-HiFiGAN (`2025.02` v1.0)** | 44.1k / 512 | ONNX (`54.0 MB` + ORT) | `1.73 dB` | `3.34 dB` | `14.52 dB` | `18.00 dB` | `0.9824` | `4.04x` |
| **SubbandWavehax** (`48k` SVS) | 48.0k / 480 | ONNX (`4.0 MB` + ORT) | `1.94 dB` | `2.84 dB` | `9.59 dB` | `10.91 dB` | `0.9711` | `4.38x` |
| **AeroNHV v1.0** (`FP32` ONNX) | **48.0k / 240** | ONNX (`59.3 MB` + ORT) | `1.14 dB` | `1.02 dB` | `7.36 dB` | `7.95 dB` | `0.9901` | `8.46x` |
| **AeroNHV v1.0 (`FP16` Rust)** | **48.0k / 240** | **Pure Rust (`29.6 MB`, 0 DLL)** | **`1.13 dB`** | **`1.02 dB`** | **`7.35 dB`** | **`7.94 dB`** | `0.9907` | **`10.25x–13.6x`** |
| **AeroNHV v1.0 (`Q8_0` Rust)** | **48.0k / 240** | **Pure Rust (`17.4 MB`, 0 DLL)** | **`1.13 dB`** | **`1.02 dB`** | **`7.36 dB`** | **`7.94 dB`** | **`0.9908`** | **`9.88x–12.2x`** |

- **GTSinger 48 kHz Validation Benchmark (`SingMOS-Pro` & Fidelity)**: On the held-out 48 kHz validation split, **AeroNHV v1.0** achieves **`SingMOS-Pro = 4.710`** (vs. Ground Truth **`4.723`**, gap `-0.013`), **`MCD = 1.169 dB`**, and **`LSD = 7.358 dB`**. On 25.6s out-of-domain fast Japanese singing, AeroNHV outperforms `PC-NSF-HiFiGAN (2025.02)` by **`+0.39` SingMOS-Pro points** (`3.92` vs. `3.53`) and cuts full-band `MCD` from `3.64 dB` to **`1.035 dB`**.
- **Lossless Mixed-Precision `Q8_0` (`17.43 MB`)**: Only redundant `ConvNeXt` linear projections are quantized to 32-element symmetric `Q8_0`, while physical PQMF kernels remain `FP32` and the subband aspiration core + final 512-bin cepstrum head remain `FP16` (`43.9 dB` waveform SNR vs. `FP32`, `< 0.0004 dB` MCD delta).

---

## 4. Quick Start (CLI & Rust Library)

### 4.1 Build Standalone Binary from Source

Requires Rust `1.75+` (`cargo`):

```bash
git clone https://github.com/KCKT0112/AeroNHV.git
cd AeroNHV
cargo build --release --workspace
```

This produces two zero-dependency native executables under `target/release/`:
- **`nhv-infer`** (`nhv-infer.exe`): End-to-end 48 kHz vocoder CLI accepting **both direct `.wav` audio** (via built-in `aero-dsp` + [**AeroSep**](https://github.com/KCKT0112/AeroSep)) and pre-extracted `[T, 72]` `.npy` feature files.
- **`aero-dsp`** (`aero-dsp.exe`): Standalone Pure-Rust `48 kHz / 200 Hz` acoustic feature preprocessor (`.wav -> [T, 72] .npy`).

Place `aeronhv_48k_q8.nhvm` (and `aerosep_48k_q8.aspm` from [**AeroSep Releases**](https://github.com/KCKT0112/AeroSep/releases) when feeding raw `.wav` inputs) inside `./models/`.

### 4.2 Command-Line Inference

```bash
# 0. Direct end-to-end WAV resynthesis & expression editing (100% Pure Rust via aero-dsp + AeroSep)
./target/release/nhv-infer \
  --input vocal.wav \
  --output out_resynth.wav \
  --pitch-shift 2.0 \
  --growl 0.65

# Standalone [T, 72] feature extraction (.wav -> .npy, with optional external 200Hz --f0 vocal_f0.npy)
./target/release/aero-dsp --input vocal.wav --output sample_final72.npy

# 1. Standard synthesis from [T, 72] features (auto-discovers models/aeronhv_48k_q8.nhvm)
./target/release/nhv-infer --input sample_final72.npy --output out.wav

# 2. Lossless FP16 synthesis + export isolated harmonic (plane_a) & breath (plane_b) tracks
./target/release/nhv-infer \
  --model models/aeronhv_48k_fp16.nhvm \
  --input sample_final72.npy \
  --output out_fp16.wav \
  --save-planes

# 3. Real-time 6D vocal expression reshaping (including rock rasp / harsh fry scream via --growl)
./target/release/nhv-infer \
  --input sample_final72.npy \
  --output out_expressive.wav \
  --loudness-db 1.5 \
  --tension 0.30 \
  --breathiness 0.15 \
  --voicing 1.0 \
  --gender 0.10 \
  --growl 0.0

# 4. Rock grit / growl (0.35) or intense black-metal fry scream (1.0) — zero retraining needed
./target/release/nhv-infer --input sample_final72.npy --output out_growl.wav --growl 0.70
./target/release/nhv-infer --input sample_final72.npy --output out_scream.wav --growl 1.00

# 5. Batch directory rendering
./target/release/nhv-infer --input ./features_dir --output ./rendered_wavs
```

### 4.3 Embed as a Pure-Rust Crate

```rust
use nhv_infer::aero_dsp::{AeroDsp, DspOptions};
use nhv_infer::{SynthesisOptions, Vocoder};
use std::path::Path;

fn main() -> anyhow::Result<()> {
    let dsp = AeroDsp::with_separator(Path::new("models/aerosep_48k_q8.aspm"))?;
    let vocoder = Vocoder::load(Path::new("models/aeronhv_48k_q8.nhvm"))?;

    // Extract [T, 72] @ 200 Hz directly from any WAV file in pure Rust
    let feat = dsp.extract_wav_file(Path::new("vocal.wav"), None, &DspOptions::default())?;

    let opts = SynthesisOptions {
        tension: 0.20,
        breathiness: 0.05,
        ..SynthesisOptions::default()
    };
    let out = vocoder.synthesize(&feat.final72, feat.frames, &opts)?;
    nhv_infer::wav::write_wav_pcm16(Path::new("utt.wav"), &out.waveform, out.sample_rate)?;
    Ok(())
}
```

### 4.4 Input Feature Specification (`[T, 72]` @ `200 Hz`)

`nhv-infer` accepts contiguous little-endian `float32` NumPy `.npy` arrays of shape `[T, 72]` (or `[1, T, 72]`) at `200 Hz` (`5 ms` frame shift = `240` samples at `48,000 Hz`):
- `ch[0]`: Voiced / Unvoiced flag (`>= 0.5` voiced, `< 0.5` unvoiced)
- `ch[1]`: Fundamental frequency `F0` in Hz (e.g., extracted via RMVPE)
- `ch[2..72]`: 70-channel full-band `48 kHz` acoustic & harmonic-noise cepstral envelope features

---

## 5. Pretrained Weights

Pretrained checkpoints are packaged **separately** from this source repository on the [**GitHub Releases**](https://github.com/KCKT0112/AeroNHV/releases) page:

| Package Archive | Format & Precision | Size | Intended Use |
| :--- | :--- | :---: | :--- |
| **`AeroNHV-48k-v1.0-nhvm-q8.zip`** | `.nhvm` Mixed-Precision `Q8_0` (`FP16` heads + `FP32` DSP) | **`16.6 MB`** | **Recommended default** for `nhv-infer` CLI & Rust SDK |
| **`AeroNHV-48k-v1.0-nhvm-fp16.zip`** | `.nhvm` IEEE `FP16` + `FP32` DSP | **`27.4 MB`** | Lossless archival / workstation CPU inference (`64.7 dB` SNR) |
| **`AeroNHV-48k-v1.0-ckpt.zip`** | PyTorch `.ckpt` (`aeronhv_48k_v1_ema.ckpt`) | **`54.8 MB`** | Standalone `FP32` EMA generator weights (re-packing / research) |
| **`AeroNHV-48k-v1.0-win-x64-bin.zip`** | Windows x64 Standalone Executable (`nhv-infer.exe`) | **`0.9 MB`** | Zero-DLL prebuilt CLI binary (AVX2+FMA & Rayon) |

To convert a standalone generator `.ckpt` into `.nhvm` yourself:

```bash
python scripts/pack_ckpt.py --ckpt aeronhv_48k_v1_ema.ckpt --output models/aeronhv_48k_q8.nhvm --quant q8
python scripts/pack_ckpt.py --ckpt aeronhv_48k_v1_ema.ckpt --output models/aeronhv_48k_fp16.nhvm --quant fp16
```

---

## 6. Training Data, Acknowledgments & Citations

### Training Corpus
The pretrained **AeroNHV v1.0** weights were trained on **GTSinger** (~98 hours of 48 kHz multilingual singing vocals across multiple singing techniques, vocal ranges, and phonation styles). Please ensure usage of the pretrained model weights complies with the [GTSinger dataset license terms](https://github.com/GTSinger/GTSinger) (research / non-commercial use unless otherwise authorized).

### Acknowledgments
- [**GTSinger**](https://github.com/GTSinger/GTSinger) for the high-resolution 48 kHz multi-technique singing voice dataset.
- [**Vocos**](https://github.com/gemelo-ai/vocos) for the 1D `ConvNeXt` acoustic backbone design inspiration, and **SingMOS** ([`South-Twilight/SingMOS`](https://github.com/South-Twilight/SingMOS)) for singing naturalness MOS evaluation.

```bibtex
@inproceedings{zhang2024gtsinger,
  title     = {GTSinger: A Global Multi-Technique Singing Corpus with Realistic Music Scores for All Singing Tasks},
  author    = {Zhang, Yu and Pan, Changhao and Guo, Wenxiang and Li, Ruiqi and Zhu, Zhiyuan and Wang, Jiale and Xu, Wenhao and Lu, Jingyu and He, Jinzheng and Zhao, Zhou},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS) Datasets and Benchmarks Track},
  year      = {2024}
}
```

---

## 7. License

- **Source Code (`src/`, `scripts/`, `Cargo.toml`)**: Licensed under the [MIT License](./LICENSE).
- **Pretrained Model Weights (`.nhvm`, `.ckpt`)**: Subject to the non-commercial research terms of the underlying **GTSinger** training corpus.
