# image-upscale

[![CI](https://github.com/niuhuan/image-upscale/actions/workflows/ci.yml/badge.svg)](https://github.com/niuhuan/image-upscale/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/image-upscale.svg)](https://crates.io/crates/image-upscale)
[![docs.rs](https://docs.rs/image-upscale/badge.svg)](https://docs.rs/image-upscale)

Pure-Rust CPU image upscalers aimed at comics and manga. No platform-specific
code and no native dependencies, so the same crate builds for Android, iOS,
macOS, Linux and Windows.

```rust
use image_upscale::{Anime4kModel, Image, Method, upscale};

let src = Image::new(width, height, rgba_bytes)?;
let out = upscale(&src, width * 2, height * 2, Method::Anime4k(Anime4kModel::UpscaleM))?;
let rgba: Vec<u8> = out.into_rgba();
```

## Algorithms

Every algorithm is a Cargo feature. `default = ["all", "rayon"]`; pick a subset
with `default-features = false, features = ["anime4k", "rayon"]`.

| Feature | `Method` | Notes |
|---|---|---|
| `nearest` | `Nearest` | |
| `bilinear` | `Bilinear` | |
| `bicubic` | `Bicubic` | Catmull-Rom |
| `lanczos` | `Lanczos3` | |
| `area` | `Area` | Pixel-area averaging, best for shrinking |
| `cas` | `Cas { sharpness }` | Lanczos3 to size, then AMD CAS |
| `rcas` | `Rcas { stops }` | Lanczos3 to size, then AMD FSR1 RCAS |
| `fsr1` | `Fsr1 { stops }` | AMD FSR1 EASU + RCAS |
| `nis` | `Nis { sharpness }` | NVIDIA Image Scaling, at most 2x per step |
| `anime4k` | `Anime4k(UpscaleS \| UpscaleM \| RestoreUpscaleS)` | Upstream GLSL interpreted on the CPU |
| `acnet` | `Acnet` | ACNet F8B4 on luma |
| `artcnn` | `ArtCnn(C4F16 \| C4F32)` | ArtCNN C-series on luma |
| `rayon` | | Multi-threading |

Fixed 2x networks repeat until the target is covered and are then fitted to
the exact size. Networks run in tiles, so memory stays bounded on phones.

## Quality and speed

Round trip on manga pages: shrink 1984x2806 to 1/2 with `Area`, upscale back, then
compare against the original (Apple Silicon, `rayon`, 2.8 MP output):

| Method | PSNR dB | ms |
|---|---|---|
| Lanczos3 | 28.4 | 31 |
| FSR1 | 28.8 | 90 |
| Anime4K S / M | 31.0 / 31.8 | 127 / 214 |
| ACNet | 31.7 | 248 |
| ArtCNN C4F16 / C4F32 | 32.7 / 33.3 | 624 / 2346 |

Run your own comparison with
`cargo run --release --example demo -- --roundtrip page1.jpg page2.png`.

## Licence

MIT. Ported and embedded third-party work (all MIT) is listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
