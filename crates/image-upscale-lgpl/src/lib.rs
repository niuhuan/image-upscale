// image-upscale-lgpl: LGPL-3.0 upscalers for image-upscale.
// Copyright (C) 2026 niuhuan
//
// CuNNy weights: Copyright (c) 2024 funnyplanter.
// RAVU weights and algorithm: Copyright (C) bjin (mpv-prescalers).
//
// This library is free software; you can redistribute it and/or modify it
// under the terms of the GNU Lesser General Public License as published by the
// Free Software Foundation; either version 3 of the License, or (at your
// option) any later version.
//
// This library is distributed in the hope that it will be useful, but WITHOUT
// ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
// FITNESS FOR A PARTICULAR PURPOSE. See the GNU Lesser General Public License
// for more details. You should have received a copy of the GNU Lesser General
// Public License along with this library. If not, see
// <https://www.gnu.org/licenses/>.
//
// Modifications: the upstream mpv GLSL shaders (shipped unmodified under
// `upstream/`) are parsed at runtime and evaluated on the CPU in f32; RAVU is
// also ported to a WGSL compute kernel (`src/ravu.wgsl`).

//! LGPL-3.0 upscalers used by the `lgpl` features of `image-upscale`.
//!
//! All functions work on a single-channel luma plane in `0.0..=1.0`, row-major,
//! and return a plane of exactly twice the width and height.
//!
//! For GPU backends, [`cunny_layers`] exposes the CuNNy weights and
//! [`RAVU_WGSL`] / [`ravu_weights`] provide a RAVU compute kernel.

mod cunny;
mod ravu;

pub use cunny::{
    CUNNY_RADIUS, CunnyActivation, CunnyLayer, CunnyModel, cunny_layers, cunny_luma_2x,
};
pub use ravu::{RAVU_RADIUS, RAVU_WGSL, RavuModel, RavuWeights, ravu_luma_2x, ravu_weights};

/// Bilinear sample where integer coordinates hit texel centres, clamped to edge.
#[inline(always)]
pub(crate) fn bilinear(src: &[f32], w: usize, h: usize, x: f32, y: f32) -> f32 {
    let fx = x.floor();
    let fy = y.floor();
    let (tx, ty) = (x - fx, y - fy);
    let cx = |v: isize| v.clamp(0, w as isize - 1) as usize;
    let cy = |v: isize| v.clamp(0, h as isize - 1) as usize * w;
    let (x0, y0) = (fx as isize, fy as isize);
    let (xa, xb, ya, yb) = (cx(x0), cx(x0 + 1), cy(y0), cy(y0 + 1));
    let top = src[ya + xa] + (src[ya + xb] - src[ya + xa]) * tx;
    let bottom = src[yb + xa] + (src[yb + xb] - src[yb + xa]) * tx;
    top + (bottom - top) * ty
}

pub(crate) fn check(luma: &[f32], w: usize, h: usize) {
    assert!(w > 0 && h > 0, "image dimensions must be non-zero");
    assert_eq!(luma.len(), w * h, "luma buffer does not match dimensions");
}
