# Notice

This crate is licensed under the GNU Lesser General Public License, version 3 or (at your option) any later version. See `LICENSE-LGPL-3.0`, which supplements `LICENSE-GPL-3.0`.

## Bundled third-party works (unmodified, in `upstream/`)

| File | Project | Copyright | Licence |
| --- | --- | --- | --- |
| `CuNNy-veryfast-SOFT.glsl`, `CuNNy-fast-SOFT.glsl`, `CuNNy-fast-DS.glsl` | [CuNNy](https://github.com/funnyplanter/CuNNy) | (c) 2024 funnyplanter | LGPL-3.0-or-later (`upstream/CuNNy-LICENSE`) |
| `ravu-lite-r3.hook`, `ravu-lite-ar-r3.hook` | [mpv-prescalers](https://github.com/bjin/mpv-prescalers) | (c) bjin | LGPL-3.0-or-later (`upstream/mpv-prescalers-LICENSE`) |

## Derived code

`src/cunny.rs` and `src/ravu.rs` (2026, niuhuan) evaluate the above shaders on the CPU in f32. They are modified works of the shaders and are distributed under the same licence.

`src/ravu.wgsl` (2026, niuhuan) is a WGSL compute-shader port of the RAVU-lite shaders for the GPU path of `image-upscale`; the CuNNy layer tables exported by `src/cunny.rs` feed that crate's generic convolution kernel. Both are distributed under the same licence.
