//! RAVU-lite r3 (bjin/mpv-prescalers): gradient-classified 5x5 linear filters.

use std::f32::consts::PI;
use std::sync::OnceLock;

/// Pixels of source context each output pixel depends on (for tiling).
pub const RAVU_RADIUS: usize = 2;

#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RavuModel {
    /// `ravu-lite-r3`.
    LiteR3,
    /// `ravu-lite-ar-r3`: with anti-ringing.
    LiteArR3,
}

const ROWS: usize = 288;
const TEXELS: usize = 13;

struct Lut {
    /// `[row][texel][rgba]`.
    weights: Vec<f32>,
    /// Taps `k < 12` that take part in anti-ringing (the centre always does).
    ar_taps: Vec<usize>,
}

fn lut(model: RavuModel) -> &'static Lut {
    static LITE: OnceLock<Lut> = OnceLock::new();
    static LITE_AR: OnceLock<Lut> = OnceLock::new();
    let (cell, src) = match model {
        RavuModel::LiteR3 => (&LITE, include_str!("../upstream/ravu-lite-r3.hook")),
        RavuModel::LiteArR3 => (&LITE_AR, include_str!("../upstream/ravu-lite-ar-r3.hook")),
    };
    cell.get_or_init(|| parse(src).unwrap_or_else(|e| panic!("embedded RAVU hook must parse: {e}")))
}

fn parse(src: &str) -> Result<Lut, String> {
    let mut lines = src
        .lines()
        .skip_while(|l| !l.starts_with("//!TEXTURE ravu_lite_lut3"));
    if !lines.any(|l| l.trim() == "//!SIZE 13 288") {
        return Err("missing 13x288 LUT".into());
    }
    let hex = lines
        .find(|l| l.len() > 1000)
        .ok_or("missing LUT data")?
        .trim();
    // Declared rgba16f, but the payload is little-endian f32 (upload converts).
    let expected = ROWS * TEXELS * 4 * 8;
    if hex.len() != expected {
        return Err(format!(
            "LUT has {} hex digits, expected {expected}",
            hex.len()
        ));
    }
    let weights = hex
        .as_bytes()
        .chunks_exact(8)
        .map(|c| {
            let s = std::str::from_utf8(c).map_err(|e| e.to_string())?;
            let bits = u32::from_str_radix(s, 16).map_err(|e| e.to_string())?;
            Ok(f32::from_bits(bits.swap_bytes()))
        })
        .collect::<Result<Vec<_>, String>>()?;
    let ar_taps = src
        .lines()
        .filter_map(|l| l.strip_prefix("cg4 = vec4(0.1 + luma"))
        .map(|r| {
            let n: String = r.chars().take_while(char::is_ascii_digit).collect();
            n.parse::<usize>().map_err(|e| e.to_string())
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Lut { weights, ar_taps })
}

/// WGSL compute kernel equivalent to [`ravu_luma_2x`], entry point `main`.
///
/// Uses image-upscale's band binding layout (declared in the source): luma in
/// `src[i].x`, [`RavuWeights::lut`] in `aux`, `q0 = (anti_ringing,
/// ar_taps_mask, _, _)`, one invocation per source pixel writing its 2x2 block.
pub const RAVU_WGSL: &str = include_str!("ravu.wgsl");

/// Data a GPU port of RAVU needs besides [`RAVU_WGSL`].
#[derive(Clone, Copy, Debug)]
pub struct RavuWeights {
    /// `[288][13][4]` filter LUT, row = (angle * 4 + strength) * 3 + coherence.
    pub lut: &'static [f32],
    pub anti_ringing: bool,
    /// Bit `k` set when tap `k < 12` takes part in anti-ringing.
    pub ar_taps_mask: u32,
}

pub fn ravu_weights(model: RavuModel) -> RavuWeights {
    let lut = lut(model);
    RavuWeights {
        lut: &lut.weights,
        anti_ringing: model == RavuModel::LiteArR3,
        ar_taps_mask: lut.ar_taps.iter().fold(0, |m, &k| m | 1 << k),
    }
}

const W_CORNER: f32 = 0.101_868_06;
const W_EDGE: f32 = 0.115_431_64;
const W_CENTRE: f32 = 0.130_801_18;

/// Intermediate 4 subpixels for source pixel `(x, y)`.
#[inline]
fn step1(lut: &Lut, ar: bool, src: &[f32], w: usize, h: usize, x: usize, y: usize) -> [f32; 4] {
    // luma[i * 5 + j] sits at offset (i - 2, j - 2), as in the hook.
    let mut l = [0.0f32; 25];
    for i in 0..5 {
        let sx = (x + i).saturating_sub(2).min(w - 1);
        for j in 0..5 {
            let sy = (y + j).saturating_sub(2).min(h - 1);
            l[i * 5 + j] = src[sy * w + sx];
        }
    }

    let (mut a, mut b, mut d) = (0.0f32, 0.0f32, 0.0f32);
    for i in 1..4 {
        for j in 1..4 {
            let gx = (l[(i + 1) * 5 + j] - l[(i - 1) * 5 + j]) / 2.0;
            let gy = (l[i * 5 + j + 1] - l[i * 5 + j - 1]) / 2.0;
            let wt = match (i == 2, j == 2) {
                (true, true) => W_CENTRE,
                (false, false) => W_CORNER,
                _ => W_EDGE,
            };
            a += gx * gx * wt;
            b += gx * gy * wt;
            d += gy * gy * wt;
        }
    }
    let t = a + d;
    let det = a * d - b * b;
    let delta = (t * t / 4.0 - det).max(0.0).sqrt();
    let l1 = t / 2.0 + delta;
    let l2 = t / 2.0 - delta;
    let (sqrt_l1, sqrt_l2) = (l1.max(0.0).sqrt(), l2.max(0.0).sqrt());
    let theta = if b.abs() < 1.192_092_9e-7 {
        0.0
    } else {
        (f32::atan2(l1 - a, b) + PI).rem_euclid(PI)
    };
    let lambda = sqrt_l1;
    let mu = if sqrt_l1 + sqrt_l2 < 1.192_092_9e-7 {
        0.0
    } else {
        (sqrt_l1 - sqrt_l2) / (sqrt_l1 + sqrt_l2)
    };
    let angle = ((theta * 24.0 / PI).floor() as usize).min(23);
    let strength = if lambda >= 0.016 {
        if lambda >= 0.05 { 3 } else { 2 }
    } else if lambda >= 0.004 {
        1
    } else {
        0
    };
    let coherence = if mu >= 0.5 {
        2
    } else if mu >= 0.25 {
        1
    } else {
        0
    };
    let row = (angle * 4 + strength) * 3 + coherence;
    let texel = |k: usize| -> [f32; 4] {
        let o = (row * TEXELS + k) * 4;
        lut.weights[o..o + 4].try_into().unwrap()
    };

    let mut res = [0.0f32; 4];
    let (mut lo, mut hi, mut lo2, mut hi2) = ([0.0f32; 4], [0.0f32; 4], [0.0f32; 4], [0.0f32; 4]);
    for k in 0..12 {
        let wv = texel(k);
        let (p, q) = (l[k], l[24 - k]);
        for c in 0..4 {
            res[c] += p * wv[c] + q * wv[3 - c];
        }
        if ar && lut.ar_taps.contains(&k) {
            let cg = [0.1 + p, 1.1 - p, 0.1 + q, 1.1 - q];
            let p32 = cg.map(|v| v.powi(32));
            for c in 0..4 {
                let (wg, wr) = (wv[c].max(0.0), wv[3 - c].max(0.0));
                hi[c] += p32[0] * wg + p32[2] * wr;
                lo[c] += p32[1] * wg + p32[3] * wr;
                hi2[c] += p32[0] * cg[0] * wg + p32[2] * cg[2] * wr;
                lo2[c] += p32[1] * cg[1] * wg + p32[3] * cg[3] * wr;
            }
        }
    }
    let wv = texel(12);
    let centre = l[12];
    for c in 0..4 {
        res[c] += centre * wv[c];
    }
    if !ar {
        return res.map(|v| v.clamp(0.0, 1.0));
    }
    let cg = [0.1 + centre, 1.1 - centre];
    let p32 = cg.map(|v| v.powi(32));
    for c in 0..4 {
        let wg = wv[c].max(0.0);
        hi[c] += p32[0] * wg;
        lo[c] += p32[1] * wg;
        hi2[c] += p32[0] * cg[0] * wg;
        lo2[c] += p32[1] * cg[1] * wg;
    }
    std::array::from_fn(|c| {
        let lo = 1.1 - lo2[c] / lo[c];
        let hi = hi2[c] / hi[c] - 0.1;
        let clamped = res[c].max(lo).min(hi);
        res[c] + (clamped - res[c]) * 0.8
    })
}

/// Upscales a luma plane by 2x with RAVU-lite r3.
///
/// # Panics
/// If `w` or `h` is zero or `luma.len() != w * h`.
pub fn ravu_luma_2x(luma: &[f32], w: usize, h: usize, model: RavuModel) -> Vec<f32> {
    crate::check(luma, w, h);
    let lut = lut(model);
    let ar = model == RavuModel::LiteArR3;
    let ow = w * 2;
    let mut out = vec![0.0f32; ow * h * 2];
    for y in 0..h {
        for x in 0..w {
            let sub = step1(lut, ar, luma, w, h, x, y);
            // Step 2: idx = (x odd) * 2 + (y odd).
            out[(2 * y) * ow + 2 * x] = sub[0];
            out[(2 * y + 1) * ow + 2 * x] = sub[1];
            out[(2 * y) * ow + 2 * x + 1] = sub[2];
            out[(2 * y + 1) * ow + 2 * x + 1] = sub[3];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lut_rows_are_normalised() {
        for m in [RavuModel::LiteR3, RavuModel::LiteArR3] {
            let lut = lut(m);
            assert_eq!(lut.weights.len(), ROWS * TEXELS * 4);
            for row in 0..ROWS {
                let r = &lut.weights[row * TEXELS * 4..][..TEXELS * 4];
                for c in 0..4 {
                    let mut s: f32 = (0..12).map(|k| r[k * 4 + c] + r[k * 4 + 3 - c]).sum();
                    s += r[48 + c];
                    assert!((s - 1.0).abs() < 1e-3, "{m:?} row {row} ch {c}: {s}");
                }
            }
        }
        assert_eq!(lut(RavuModel::LiteArR3).ar_taps, [2, 6, 7, 8, 10, 11]);
        assert!(lut(RavuModel::LiteR3).ar_taps.is_empty());
    }

    #[test]
    fn flat_input_stays_flat() {
        let (w, h) = (6, 5);
        let src = vec![0.3f32; w * h];
        for m in [RavuModel::LiteR3, RavuModel::LiteArR3] {
            let out = ravu_luma_2x(&src, w, h, m);
            assert!(out.iter().all(|v| (v - 0.3).abs() < 1e-3), "{m:?}");
        }
    }
}
