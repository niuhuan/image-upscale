# Notice

`src/lib.rs` is a modified Rust translation of xBRZ 1.4:

- xBRZ: "Scale by rules" – high quality image upscaling filter by Zenju
- Copyright (C) Zenju (zenju AT gmx DOT de)
- Licensed under the GNU General Public License version 3 (GPL-3.0-only)
- Source: <https://sourceforge.net/projects/xbrz/> (mirror used: <https://github.com/janisozaur/xbrz>)

Modifications (2026, niuhuan):

- translated from C++ to Rust;
- the 64 MB `DistYCbCrBuffer` lookup table is replaced by direct BT.2020 YCbCr distance computation;
- only the ARGB colour format is provided; RGBA8 input is converted to and from ARGB;
- `src/xbrz.wgsl` is a WGSL compute-shader port of the same algorithm for the GPU path of `image-upscale`; its blend tables are generated from `src/lib.rs`;
- the "MAME and HqMAME" linking exception of the original is not carried over, as permitted by its terms.

The full licence text is in `LICENSE-GPL-3.0`. The upstream sources used for the port are kept in the repository under `crates/image-upscale-gpl/upstream/` but are not published in the crate package.
