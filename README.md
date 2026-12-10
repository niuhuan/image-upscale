# image-upscale

[![CI](https://github.com/niuhuan/image-upscale/actions/workflows/ci.yml/badge.svg)](https://github.com/niuhuan/image-upscale/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/image-upscale.svg)](https://crates.io/crates/image-upscale)
[![docs.rs](https://docs.rs/image-upscale/badge.svg)](https://docs.rs/image-upscale)

Pure-Rust image upscalers aimed at comics and manga. They run on the CPU with
no platform-specific code and no native dependencies, so the same crate builds
for Android, iOS, macOS, Linux and Windows. The optional `wgpu` feature runs
every algorithm on the GPU as well.

```rust
use image_upscale::{Anime4kModel, Device, Image, Method, upscale};

let src = Image::new(width, height, rgba_bytes)?;
let method = Method::Anime4k(Anime4kModel::UpscaleM);
let out = upscale(&Device::cpu(), &src, width * 2, height * 2, method)?;
let rgba: Vec<u8> = out.into_rgba();
```

An `Upscaler` bundles a device and a method for repeated use:

```rust
use image_upscale::{Device, Method, Upscaler};

let up = Upscaler::new(Device::cpu(), Method::Lanczos3);
let out = up.scale(&src, width * 2, height * 2)?;
```

## Algorithms

Every algorithm is a Cargo feature. `default = ["all", "rayon"]`; pick a subset
with `default-features = false, features = ["anime4k", "rayon"]`.

| Feature | `Method` | GPU | Notes |
|---|---|---|---|
| `nearest` | `Nearest` | yes | |
| `bilinear` | `Bilinear` | yes | |
| `bicubic` | `Bicubic` | yes | Catmull-Rom |
| `lanczos` | `Lanczos3` | yes | |
| `area` | `Area` | yes | Pixel-area averaging, best for shrinking |
| `cas` | `Cas { sharpness }` | yes | Lanczos3 to size, then AMD CAS |
| `rcas` | `Rcas { stops }` | yes | Lanczos3 to size, then AMD FSR1 RCAS |
| `fsr1` | `Fsr1 { stops }` | yes | AMD FSR1 EASU + RCAS |
| `nis` | `Nis { sharpness }` | yes | NVIDIA Image Scaling, at most 2x per step |
| `anime4k` | `Anime4k(UpscaleS \| UpscaleM \| RestoreUpscaleS)` | yes | Upstream GLSL, interpreted on the CPU and mapped onto the GPU convolution kernel |
| `acnet` | `Acnet` | yes | ACNet F8B4 on luma |
| `artcnn` | `ArtCnn(C4F16 \| C4F32)` | yes | ArtCNN C-series on luma |
| `rayon` | | | Multi-threading on the CPU |
| `wgpu` | | | GPU backend, see [GPU](#gpu); off by default and not in `all` |

"GPU: yes" means the method runs on a GPU `Device` when the `wgpu` feature is
on (`Method::runs_on_gpu()`). GPU output matches the CPU within ±1 per channel.

Fixed 2x networks repeat until the target is covered and are then fitted to
the exact size. Networks run in tiles, so memory stays bounded on phones.

### Copyleft algorithms (opt-in)

LGPL/GPL algorithms live in separately licensed workspace crates and are
**never** part of `default` or `all`. An algorithm feature only compiles
together with its licence gate; the `*-full` features enable the gate and every
algorithm under it.

| Feature | `Method` | GPU | Crate / licence |
|---|---|---|---|
| `lgpl` + `cunny` | `Cunny(VeryFastSoft \| FastSoft \| FastDs)` | yes | [`image-upscale-lgpl`](crates/image-upscale-lgpl), LGPL-3.0-or-later |
| `lgpl` + `ravu` | `Ravu(LiteR3 \| LiteArR3)` | yes | [`image-upscale-lgpl`](crates/image-upscale-lgpl), LGPL-3.0-or-later |
| `gpl` + `xbrz` | `Xbrz` | yes | [`image-upscale-gpl`](crates/image-upscale-gpl), GPL-3.0-only |
| `lgpl-full` | all LGPL methods | | = `lgpl` + `cunny` + `ravu` |
| `gpl-full` | all LGPL and GPL methods | | = `gpl` + `xbrz` + `lgpl-full` |

```toml
image-upscale = { version = "0.1", features = ["lgpl", "ravu"] }
```

Enabling `cunny` without `lgpl` (or `xbrz` without `gpl`) is a compile error,
so copyleft code cannot slip in by accident. `image-upscale` itself stays MIT;
the obligations come with the dependency you opt into:

- **LGPL** (`lgpl`): when distributing, recipients must be able to relink your
  application with a modified `image-upscale-lgpl`. Rust links statically, so
  ship your object files and build instructions, or your source.
- **GPL** (`gpl`): the whole distributed binary must be GPL-3.0 compatible and
  come with its complete source.

CuNNy and RAVU work on luma (chroma is upscaled bilinearly). The CuNNy *fast*
variants sharpen harder than *veryfast* and score lower on round-trip PSNR.
xBRZ is a rule-based pixel-art scaler (2x–6x per step).

The GPU shaders of copyleft algorithms (the RAVU and xBRZ WGSL) ship in their
copyleft crates under the same licence; CuNNy runs on the MIT convolution
kernel with weights taken from `image-upscale-lgpl`.

## GPU

```toml
image-upscale = { version = "0.1", features = ["wgpu"] }
```

The `wgpu` feature adds GPU devices through [wgpu](https://wgpu.rs) (Metal,
Vulkan, DirectX 12, and OpenGL ES as a last resort) on desktop, Android and
iOS; the GPU calls block, so `wasm32` builds should leave it off. It needs
Rust 1.87+; the crate's MSRV of 1.85 applies without it.

```rust
use image_upscale::{Device, Error, Method, Upscaler, gpu_devices};

// Best discrete, then integrated GPU; software adapters are skipped.
let device = Device::default_gpu().unwrap_or(Device::cpu());

// Or let the user choose. The list is re-probed on every call.
let list = gpu_devices();
for gpu in &list.gpus {
    println!("{} ({}, {:?})", gpu.name, gpu.backend, gpu.kind);
}
let device = list.gpus.first().map(|g| g.open()).transpose()?.unwrap_or(Device::cpu());

let up = Upscaler::new(device, Method::Lanczos3);
let out = match up.scale(&src, w, h) {
    Err(Error::Gpu(e)) => {
        eprintln!("GPU failed: {e}");
        Upscaler::new(Device::cpu(), up.method()).scale(&src, w, h)?
    }
    other => other?,
};
```

**A GPU failure is an error.** The library never falls back to the CPU on its
own: out of memory, device loss, driver errors or an image too large for the
device's buffer limits come back as `Error::Gpu(GpuError)`, and the application
decides whether to retry on `Device::cpu()`, as above. `Device` is cheap to
clone and can be shared across threads; keep a single opened device (for
example in an `RwLock<Upscaler>`) instead of reopening it per image.

Without the `wgpu` feature, `gpu_devices()` is empty, `Device::default_gpu()`
returns `GpuError::NotCompiled`, and only `Device::cpu()` is available.

Large images are processed in bands (filters) or tiles (networks) sized to the
device's buffer limits. Each call uploads the source and reads the result back,
so the light filters are often no faster than the multi-threaded CPU path; the
convolutional networks (ArtCNN, CuNNy, Anime4K, ACNet) gain the most.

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
`cargo run --release --example demo -- --roundtrip page1.jpg pages/`
(directories are scanned recursively). Add `--features wgpu` and
`--device list`, `--device gpu` or `--device N` to try the GPU; failed GPU
runs are redone on the CPU by the demo.

## Licence

`image-upscale` is MIT. Ported and embedded third-party work in this crate (all
MIT) is listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

The optional workspace crates carry their own licences:
[`image-upscale-lgpl`](crates/image-upscale-lgpl) is LGPL-3.0-or-later and
[`image-upscale-gpl`](crates/image-upscale-gpl) is GPL-3.0-only. See their
`NOTICE.md` files.
