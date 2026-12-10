# image-upscale-gpl

GPL-3.0-only upscalers for [`image-upscale`](https://crates.io/crates/image-upscale):

- **xBRZ** (2x–6x), a pure-Rust port of Zenju's xBRZ 1.4 (ARGB mode).

The GPU version used by `image-upscale`'s `wgpu` feature is the WGSL shader returned by `xbrz_wgsl()` (from `src/xbrz.wgsl`), also GPL-3.0-only.

This crate is split out of `image-upscale` (MIT) so that the copyleft obligation only applies when you opt in:

```toml
image-upscale = { version = "0.1", features = ["gpl", "xbrz"] } # or "gpl-full"
```

**Any binary you distribute that links this crate must be distributed under the GPL-3.0.** See `NOTICE.md` and `LICENSE-GPL-3.0`.
