// image-upscale-gpl: GPL-3.0 upscalers for image-upscale.
//
// xBRZ: "Scale by rules" - high quality image upscaling filter by Zenju.
// Copyright (C) Zenju (zenju AT gmx DOT de) - All Rights Reserved
// Rust port Copyright (C) 2026 niuhuan
//
// This program is free software: you can redistribute it and/or modify it
// under the terms of the GNU General Public License version 3 as published by
// the Free Software Foundation.
//
// This program is distributed in the hope that it will be useful, but WITHOUT
// ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
// FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for
// more details. You should have received a copy of the GNU General Public
// License along with this program. If not, see <https://www.gnu.org/licenses/>.
//
// Modifications from xBRZ 1.4 (HqMAME): translated from C++ to Rust; the
// 64 MB YCbCr distance lookup table is replaced by direct computation; the
// MAME linking exception is removed as permitted by its own terms.

//! GPL-3.0 upscalers used by the `gpl` features of `image-upscale`.
//!
//! Depending on this crate makes any distributed binary subject to the GPL-3.0.

/// Tuning parameters of xBRZ (defaults match upstream `ScalerCfg`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct XbrzConfig {
    pub luminance_weight: f64,
    pub equal_color_tolerance: f64,
    pub dominant_direction_threshold: f64,
    pub steep_direction_threshold: f64,
}

impl Default for XbrzConfig {
    fn default() -> Self {
        Self {
            luminance_weight: 1.0,
            equal_color_tolerance: 30.0,
            dominant_direction_threshold: 3.6,
            steep_direction_threshold: 2.2,
        }
    }
}

/// Scales a straight-alpha RGBA8 image by an integer `factor` in `2..=6`.
///
/// Returns `None` for an unsupported factor or a buffer that does not match
/// `width * height * 4`.
pub fn xbrz_rgba(
    factor: usize,
    rgba: &[u8],
    width: usize,
    height: usize,
    cfg: &XbrzConfig,
) -> Option<Vec<u8>> {
    if !(2..=6).contains(&factor) || width == 0 || height == 0 || rgba.len() != width * height * 4 {
        return None;
    }
    let src: Vec<u32> = rgba
        .chunks_exact(4)
        .map(|p| (p[3] as u32) << 24 | (p[0] as u32) << 16 | (p[1] as u32) << 8 | p[2] as u32)
        .collect();
    let out = xbrz_argb(factor, &src, width, height, cfg);
    Some(
        out.iter()
            .flat_map(|&p| [red(p), green(p), blue(p), alpha(p)])
            .collect(),
    )
}

/// Scales an ARGB (`0xAARRGGBB`) image by `factor` in `2..=6`.
///
/// # Panics
/// If `factor` is outside `2..=6` or `src.len() != width * height`.
pub fn xbrz_argb(
    factor: usize,
    src: &[u32],
    width: usize,
    height: usize,
    cfg: &XbrzConfig,
) -> Vec<u32> {
    assert!((2..=6).contains(&factor), "xBRZ factor must be 2..=6");
    assert_eq!(src.len(), width * height);
    let mut trg = vec![0u32; width * factor * height * factor];
    scale_image(factor, src, &mut trg, width, height, cfg);
    trg
}

#[inline(always)]
fn alpha(p: u32) -> u8 {
    (p >> 24) as u8
}
#[inline(always)]
fn red(p: u32) -> u8 {
    (p >> 16) as u8
}
#[inline(always)]
fn green(p: u32) -> u8 {
    (p >> 8) as u8
}
#[inline(always)]
fn blue(p: u32) -> u8 {
    p as u8
}

#[inline(always)]
fn make_pixel(a: u8, r: u8, g: u8, b: u8) -> u32 {
    (a as u32) << 24 | (r as u32) << 16 | (g as u32) << 8 | b as u32
}

/// Colour between two pixels with alpha channels (no alpha blending), weight `m / n` on `front`.
#[inline(always)]
fn gradient_argb(m: u32, n: u32, front: u32, back: u32) -> u32 {
    let weight_front = alpha(front) as u32 * m;
    let weight_back = alpha(back) as u32 * (n - m);
    let weight_sum = weight_front + weight_back;
    if weight_sum == 0 {
        return 0;
    }
    let mix =
        |f: u8, b: u8| ((f as u32 * weight_front + b as u32 * weight_back) / weight_sum) as u8;
    make_pixel(
        (weight_sum / n) as u8,
        mix(red(front), red(back)),
        mix(green(front), green(back)),
        mix(blue(front), blue(back)),
    )
}

/// BT.2020 YCbCr distance on unscaled 0..255 differences, as `distYCbCr` upstream.
#[inline(always)]
fn dist_ycbcr(p1: u32, p2: u32, luma_weight: f64) -> f64 {
    let r = red(p1) as i32 - red(p2) as i32;
    let g = green(p1) as i32 - green(p2) as i32;
    let b = blue(p1) as i32 - blue(p2) as i32;
    const K_B: f64 = 0.0593;
    const K_R: f64 = 0.2627;
    const K_G: f64 = 1.0 - K_B - K_R;
    const SCALE_B: f64 = 0.5 / (1.0 - K_B);
    const SCALE_R: f64 = 0.5 / (1.0 - K_R);
    let y = K_R * r as f64 + K_G * g as f64 + K_B * b as f64;
    let c_b = SCALE_B * (b as f64 - y);
    let c_r = SCALE_R * (r as f64 - y);
    ((luma_weight * y).powi(2) + c_b * c_b + c_r * c_r).sqrt()
}

/// `ColorDistanceARGB::dist`.
#[inline(always)]
fn dist(p1: u32, p2: u32, cfg: &XbrzConfig) -> f64 {
    let a1 = alpha(p1) as f64 / 255.0;
    let a2 = alpha(p2) as f64 / 255.0;
    let d = dist_ycbcr(p1, p2, cfg.luminance_weight);
    if a1 < a2 {
        a1 * d + 255.0 * (a2 - a1)
    } else {
        a2 * d + 255.0 * (a1 - a2)
    }
}

const BLEND_NONE: u8 = 0;
const BLEND_NORMAL: u8 = 1;
const BLEND_DOMINANT: u8 = 2;

#[derive(Default)]
struct BlendResult {
    f: u8,
    g: u8,
    j: u8,
    k: u8,
}

/// 4x4 kernel `a..p` row-major; the input pixel is `f`.
struct Kernel4 {
    a: u32,
    b: u32,
    c: u32,
    e: u32,
    f: u32,
    g: u32,
    h: u32,
    i: u32,
    j: u32,
    k: u32,
    l: u32,
    n: u32,
    o: u32,
}

/// Detects blend direction for the corners between F, G, J, K.
fn pre_process_corners(ker: &Kernel4, cfg: &XbrzConfig) -> BlendResult {
    let mut result = BlendResult::default();
    if (ker.f == ker.g && ker.j == ker.k) || (ker.f == ker.j && ker.g == ker.k) {
        return result;
    }
    let d = |a, b| dist(a, b, cfg);
    const WEIGHT: f64 = 4.0;
    let jg = d(ker.i, ker.f)
        + d(ker.f, ker.c)
        + d(ker.n, ker.k)
        + d(ker.k, ker.h)
        + WEIGHT * d(ker.j, ker.g);
    let fk = d(ker.e, ker.j)
        + d(ker.j, ker.o)
        + d(ker.b, ker.g)
        + d(ker.g, ker.l)
        + WEIGHT * d(ker.f, ker.k);
    if jg < fk {
        let dominant = cfg.dominant_direction_threshold * jg < fk;
        let bt = if dominant {
            BLEND_DOMINANT
        } else {
            BLEND_NORMAL
        };
        if ker.f != ker.g && ker.f != ker.j {
            result.f = bt;
        }
        if ker.k != ker.j && ker.k != ker.g {
            result.k = bt;
        }
    } else if fk < jg {
        let dominant = cfg.dominant_direction_threshold * fk < jg;
        let bt = if dominant {
            BLEND_DOMINANT
        } else {
            BLEND_NORMAL
        };
        if ker.j != ker.f && ker.j != ker.k {
            result.j = bt;
        }
        if ker.g != ker.f && ker.g != ker.k {
            result.g = bt;
        }
    }
    result
}

#[inline(always)]
fn top_r(b: u8) -> u8 {
    (b >> 2) & 3
}
#[inline(always)]
fn bottom_r(b: u8) -> u8 {
    (b >> 4) & 3
}
#[inline(always)]
fn bottom_l(b: u8) -> u8 {
    (b >> 6) & 3
}
#[inline(always)]
fn set_top_l(b: &mut u8, bt: u8) {
    *b |= bt;
}
#[inline(always)]
fn set_top_r(b: &mut u8, bt: u8) {
    *b |= bt << 2;
}
#[inline(always)]
fn set_bottom_r(b: &mut u8, bt: u8) {
    *b |= bt << 4;
}
#[inline(always)]
fn set_bottom_l(b: &mut u8, bt: u8) {
    *b |= bt << 6;
}

#[inline(always)]
fn rotate_blend_info(b: u8, rot: usize) -> u8 {
    match rot {
        0 => b,
        1 => b.rotate_left(2),
        2 => b.rotate_left(4),
        _ => b.rotate_left(6),
    }
}

/// Clockwise-rotated view of the `n x n` output block of one source pixel.
struct OutBlock<'a> {
    trg: &'a mut [u32],
    base: usize,
    stride: usize,
    n: usize,
    rot: usize,
}

impl OutBlock<'_> {
    /// Coordinates before rotation, as upstream `MatrixRotation`.
    #[inline(always)]
    fn index(&self, i: usize, j: usize) -> usize {
        let (mut i_old, mut j_old) = (i, j);
        for _ in 0..self.rot {
            (i_old, j_old) = (self.n - 1 - j_old, i_old);
        }
        self.base + i_old * self.stride + j_old
    }

    #[inline(always)]
    fn set(&mut self, i: usize, j: usize, col: u32) {
        let idx = self.index(i, j);
        self.trg[idx] = col;
    }

    #[inline(always)]
    fn grad(&mut self, i: usize, j: usize, m: u32, n: u32, col: u32) {
        let idx = self.index(i, j);
        self.trg[idx] = gradient_argb(m, n, col, self.trg[idx]);
    }
}

fn blend_line_shallow(s: usize, col: u32, out: &mut OutBlock) {
    match s {
        2 => {
            out.grad(s - 1, 0, 1, 4, col);
            out.grad(s - 1, 1, 3, 4, col);
        }
        3 => {
            out.grad(s - 1, 0, 1, 4, col);
            out.grad(s - 2, 2, 1, 4, col);
            out.grad(s - 1, 1, 3, 4, col);
            out.set(s - 1, 2, col);
        }
        4 => {
            out.grad(s - 1, 0, 1, 4, col);
            out.grad(s - 2, 2, 1, 4, col);
            out.grad(s - 1, 1, 3, 4, col);
            out.grad(s - 2, 3, 3, 4, col);
            out.set(s - 1, 2, col);
            out.set(s - 1, 3, col);
        }
        5 => {
            out.grad(s - 1, 0, 1, 4, col);
            out.grad(s - 2, 2, 1, 4, col);
            out.grad(s - 3, 4, 1, 4, col);
            out.grad(s - 1, 1, 3, 4, col);
            out.grad(s - 2, 3, 3, 4, col);
            out.set(s - 1, 2, col);
            out.set(s - 1, 3, col);
            out.set(s - 1, 4, col);
            out.set(s - 2, 4, col);
        }
        _ => {
            out.grad(s - 1, 0, 1, 4, col);
            out.grad(s - 2, 2, 1, 4, col);
            out.grad(s - 3, 4, 1, 4, col);
            out.grad(s - 1, 1, 3, 4, col);
            out.grad(s - 2, 3, 3, 4, col);
            out.grad(s - 3, 5, 3, 4, col);
            out.set(s - 1, 2, col);
            out.set(s - 1, 3, col);
            out.set(s - 1, 4, col);
            out.set(s - 1, 5, col);
            out.set(s - 2, 4, col);
            out.set(s - 2, 5, col);
        }
    }
}

fn blend_line_steep(s: usize, col: u32, out: &mut OutBlock) {
    match s {
        2 => {
            out.grad(0, s - 1, 1, 4, col);
            out.grad(1, s - 1, 3, 4, col);
        }
        3 => {
            out.grad(0, s - 1, 1, 4, col);
            out.grad(2, s - 2, 1, 4, col);
            out.grad(1, s - 1, 3, 4, col);
            out.set(2, s - 1, col);
        }
        4 => {
            out.grad(0, s - 1, 1, 4, col);
            out.grad(2, s - 2, 1, 4, col);
            out.grad(1, s - 1, 3, 4, col);
            out.grad(3, s - 2, 3, 4, col);
            out.set(2, s - 1, col);
            out.set(3, s - 1, col);
        }
        5 => {
            out.grad(0, s - 1, 1, 4, col);
            out.grad(2, s - 2, 1, 4, col);
            out.grad(4, s - 3, 1, 4, col);
            out.grad(1, s - 1, 3, 4, col);
            out.grad(3, s - 2, 3, 4, col);
            out.set(2, s - 1, col);
            out.set(3, s - 1, col);
            out.set(4, s - 1, col);
            out.set(4, s - 2, col);
        }
        _ => {
            out.grad(0, s - 1, 1, 4, col);
            out.grad(2, s - 2, 1, 4, col);
            out.grad(4, s - 3, 1, 4, col);
            out.grad(1, s - 1, 3, 4, col);
            out.grad(3, s - 2, 3, 4, col);
            out.grad(5, s - 3, 3, 4, col);
            out.set(2, s - 1, col);
            out.set(3, s - 1, col);
            out.set(4, s - 1, col);
            out.set(5, s - 1, col);
            out.set(4, s - 2, col);
            out.set(5, s - 2, col);
        }
    }
}

fn blend_line_steep_and_shallow(s: usize, col: u32, out: &mut OutBlock) {
    match s {
        2 => {
            out.grad(1, 0, 1, 4, col);
            out.grad(0, 1, 1, 4, col);
            out.grad(1, 1, 5, 6, col);
        }
        3 => {
            out.grad(2, 0, 1, 4, col);
            out.grad(0, 2, 1, 4, col);
            out.grad(2, 1, 3, 4, col);
            out.grad(1, 2, 3, 4, col);
            out.set(2, 2, col);
        }
        4 => {
            out.grad(3, 1, 3, 4, col);
            out.grad(1, 3, 3, 4, col);
            out.grad(3, 0, 1, 4, col);
            out.grad(0, 3, 1, 4, col);
            out.grad(2, 2, 1, 3, col);
            out.set(3, 3, col);
            out.set(3, 2, col);
            out.set(2, 3, col);
        }
        5 => {
            out.grad(0, s - 1, 1, 4, col);
            out.grad(2, s - 2, 1, 4, col);
            out.grad(1, s - 1, 3, 4, col);
            out.grad(s - 1, 0, 1, 4, col);
            out.grad(s - 2, 2, 1, 4, col);
            out.grad(s - 1, 1, 3, 4, col);
            out.grad(3, 3, 2, 3, col);
            out.set(2, s - 1, col);
            out.set(3, s - 1, col);
            out.set(4, s - 1, col);
            out.set(s - 1, 2, col);
            out.set(s - 1, 3, col);
        }
        _ => {
            out.grad(0, s - 1, 1, 4, col);
            out.grad(2, s - 2, 1, 4, col);
            out.grad(1, s - 1, 3, 4, col);
            out.grad(3, s - 2, 3, 4, col);
            out.grad(s - 1, 0, 1, 4, col);
            out.grad(s - 2, 2, 1, 4, col);
            out.grad(s - 1, 1, 3, 4, col);
            out.grad(s - 2, 3, 3, 4, col);
            out.set(2, s - 1, col);
            out.set(3, s - 1, col);
            out.set(4, s - 1, col);
            out.set(5, s - 1, col);
            out.set(4, s - 2, col);
            out.set(5, s - 2, col);
            out.set(s - 1, 2, col);
            out.set(s - 1, 3, col);
        }
    }
}

fn blend_line_diagonal(s: usize, col: u32, out: &mut OutBlock) {
    match s {
        2 => out.grad(1, 1, 1, 2, col),
        3 => {
            out.grad(1, 2, 1, 8, col);
            out.grad(2, 1, 1, 8, col);
            out.grad(2, 2, 7, 8, col);
        }
        4 => {
            out.grad(s - 1, s / 2, 1, 2, col);
            out.grad(s - 2, s / 2 + 1, 1, 2, col);
            out.set(s - 1, s - 1, col);
        }
        5 => {
            out.grad(s - 1, s / 2, 1, 8, col);
            out.grad(s - 2, s / 2 + 1, 1, 8, col);
            out.grad(s - 3, s / 2 + 2, 1, 8, col);
            out.grad(4, 3, 7, 8, col);
            out.grad(3, 4, 7, 8, col);
            out.set(4, 4, col);
        }
        _ => {
            out.grad(s - 1, s / 2, 1, 2, col);
            out.grad(s - 2, s / 2 + 1, 1, 2, col);
            out.grad(s - 3, s / 2 + 2, 1, 2, col);
            out.set(s - 2, s - 1, col);
            out.set(s - 1, s - 1, col);
            out.set(s - 1, s - 2, col);
        }
    }
}

fn blend_corner(s: usize, col: u32, out: &mut OutBlock) {
    match s {
        2 => out.grad(1, 1, 21, 100, col),
        3 => out.grad(2, 2, 45, 100, col),
        4 => {
            out.grad(3, 3, 68, 100, col);
            out.grad(3, 2, 9, 100, col);
            out.grad(2, 3, 9, 100, col);
        }
        5 => {
            out.grad(4, 4, 86, 100, col);
            out.grad(4, 3, 23, 100, col);
            out.grad(3, 4, 23, 100, col);
        }
        _ => {
            out.grad(5, 5, 97, 100, col);
            out.grad(4, 5, 42, 100, col);
            out.grad(5, 4, 42, 100, col);
            out.grad(5, 3, 6, 100, col);
            out.grad(3, 5, 6, 100, col);
        }
    }
}

/// 3x3 kernel `[a, b, c, d, e, f, g, h, i]` viewed after clockwise rotation.
#[inline(always)]
fn rotated(ker: &[u32; 9], rot: usize) -> [u32; 9] {
    // Indices of a..i for each rotation, from upstream DEF_GETTER tables.
    const MAP: [[usize; 9]; 4] = [
        [0, 1, 2, 3, 4, 5, 6, 7, 8],
        [6, 3, 0, 7, 4, 1, 8, 5, 2],
        [8, 7, 6, 5, 4, 3, 2, 1, 0],
        [2, 5, 8, 1, 4, 7, 0, 3, 6],
    ];
    std::array::from_fn(|k| ker[MAP[rot][k]])
}

fn blend_pixel(s: usize, ker: &[u32; 9], out: &mut OutBlock, blend_info: u8, cfg: &XbrzConfig) {
    let [_, b, c, d, e, f, g, h, i] = rotated(ker, out.rot);
    let blend = rotate_blend_info(blend_info, out.rot);
    if bottom_r(blend) < BLEND_NORMAL {
        return;
    }
    let eq = |p1, p2| dist(p1, p2, cfg) < cfg.equal_color_tolerance;
    let dst = |p1, p2| dist(p1, p2, cfg);

    let do_line_blend = (|| {
        if bottom_r(blend) >= BLEND_DOMINANT {
            return true;
        }
        // No second blend in an adjacent rotation (insular pixels), but allow 90° corners.
        if top_r(blend) != BLEND_NONE && !eq(e, g) {
            return false;
        }
        if bottom_l(blend) != BLEND_NONE && !eq(e, c) {
            return false;
        }
        // No full blending for L-shapes; blend corner only.
        !(!eq(e, i) && eq(g, h) && eq(h, i) && eq(i, f) && eq(f, c))
    })();

    let px = if dst(e, f) <= dst(e, h) { f } else { h };

    if do_line_blend {
        let fg = dst(f, g);
        let hc = dst(h, c);
        let shallow = cfg.steep_direction_threshold * fg <= hc && e != g && d != g;
        let steep = cfg.steep_direction_threshold * hc <= fg && e != c && b != c;
        match (shallow, steep) {
            (true, true) => blend_line_steep_and_shallow(s, px, out),
            (true, false) => blend_line_shallow(s, px, out),
            (false, true) => blend_line_steep(s, px, out),
            (false, false) => blend_line_diagonal(s, px, out),
        }
    } else {
        blend_corner(s, px, out);
    }
}

fn kernel4(src: &[u32], w: usize, h: usize, x: usize, y: usize) -> Kernel4 {
    let row = |yy: isize| yy.clamp(0, h as isize - 1) as usize * w;
    let col = |xx: isize| xx.clamp(0, w as isize - 1) as usize;
    let (x, y) = (x as isize, y as isize);
    let (rm1, r0, rp1, rp2) = (row(y - 1), row(y), row(y + 1), row(y + 2));
    let (cm1, c0, cp1, cp2) = (col(x - 1), col(x), col(x + 1), col(x + 2));
    Kernel4 {
        a: src[rm1 + cm1],
        b: src[rm1 + c0],
        c: src[rm1 + cp1],
        e: src[r0 + cm1],
        f: src[r0 + c0],
        g: src[r0 + cp1],
        h: src[r0 + cp2],
        i: src[rp1 + cm1],
        j: src[rp1 + c0],
        k: src[rp1 + cp1],
        l: src[rp1 + cp2],
        n: src[rp2 + c0],
        o: src[rp2 + cp1],
    }
}

fn scale_image(s: usize, src: &[u32], trg: &mut [u32], w: usize, h: usize, cfg: &XbrzConfig) {
    let trg_w = w * s;
    let mut pre = vec![0u8; w];
    for y in 0..h {
        let mut blend_xy1 = 0u8;
        for x in 0..w {
            let ker4 = kernel4(src, w, h, x, y);
            let res = pre_process_corners(&ker4, cfg);
            let mut blend_xy = pre[x];
            set_bottom_r(&mut blend_xy, res.f);
            set_top_r(&mut blend_xy1, res.j);
            pre[x] = blend_xy1;
            blend_xy1 = 0;
            set_top_l(&mut blend_xy1, res.k);
            if x + 1 < w {
                set_bottom_l(&mut pre[x + 1], res.g);
            }

            let base = y * s * trg_w + x * s;
            for row in 0..s {
                trg[base + row * trg_w..base + row * trg_w + s].fill(ker4.f);
            }
            if blend_xy != 0 {
                let ker3 = [
                    ker4.a, ker4.b, ker4.c, ker4.e, ker4.f, ker4.g, ker4.i, ker4.j, ker4.k,
                ];
                for rot in 0..4 {
                    let mut out = OutBlock {
                        trg,
                        base,
                        stride: trg_w,
                        n: s,
                        rot,
                    };
                    blend_pixel(s, &ker3, &mut out, blend_xy, cfg);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_image_stays_flat() {
        let src = vec![0xff40_8020u32; 7 * 5];
        for f in 2..=6 {
            let out = xbrz_argb(f, &src, 7, 5, &XbrzConfig::default());
            assert!(out.iter().all(|&p| p == 0xff40_8020), "factor {f}");
        }
    }

    #[test]
    fn diagonal_edge_gets_blended() {
        let (w, h) = (8, 8);
        let src: Vec<u32> = (0..w * h)
            .map(|i| {
                if i % w > i / w {
                    0xffff_ffff
                } else {
                    0xff00_0000
                }
            })
            .collect();
        let out = xbrz_argb(2, &src, w, h, &XbrzConfig::default());
        assert!(
            out.iter().any(|&p| p != 0xffff_ffff && p != 0xff00_0000),
            "expected anti-aliased pixels"
        );
    }

    #[test]
    fn rotation_matches_upstream_matrix_rotation() {
        let mut trg = vec![0u32; 9];
        let out = OutBlock {
            trg: &mut trg,
            base: 0,
            stride: 3,
            n: 3,
            rot: 1,
        };
        // ROT_90: (I, J) -> (N - 1 - J, I)
        assert_eq!(out.index(0, 0), 2 * 3);
        assert_eq!(out.index(0, 2), 0);
    }
}
