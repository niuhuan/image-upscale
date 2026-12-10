# image-upscale-lgpl

LGPL-3.0-or-later upscalers for [`image-upscale`](https://crates.io/crates/image-upscale), running on the CPU (and on the GPU through `image-upscale`'s `wgpu` feature):

- **CuNNy** (funnyplanter): `veryfast-SOFT`, `fast-SOFT`, `fast-DS`.
- **RAVU-lite r3** (bjin/mpv-prescalers), with an optional anti-ringing variant.

The upstream mpv shaders are embedded unmodified (`upstream/`) and parsed at runtime. For the GPU, this crate also exports the CuNNy layer weights (`cunny_layers`), the RAVU weights (`ravu_weights`) and the RAVU compute shader (`RAVU_WGSL`, from `src/ravu.wgsl`); these are covered by the same licence.

This crate is split out of `image-upscale` (MIT) so that the copyleft obligation only applies when you opt in:

```toml
image-upscale = { version = "0.1", features = ["lgpl", "cunny"] } # or "lgpl-full"
```

When distributing a binary that contains this crate you must comply with the LGPL-3.0. In particular, recipients must be able to replace this library with a modified version. Rust links statically by default, so you typically need to provide either your application's object files and build instructions, or the full source code. See `NOTICE.md`.
