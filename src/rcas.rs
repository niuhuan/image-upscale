//! AMD FidelityFX Super Resolution 1 RCAS (Robust Contrast Adaptive Sharpening), from `ffx_fsr1.h` (MIT).

use crate::plane::{Plane, Rgba, saturate};
use crate::{Device, Error};

const FSR_RCAS_LIMIT: f32 = 0.25 - 1.0 / 16.0;

pub(crate) fn run(
    dev: &Device,
    src: &Plane<Rgba>,
    stops: f32,
    denoise: bool,
) -> Result<Plane<Rgba>, Error> {
    #[cfg(feature = "wgpu")]
    if let Some(g) = dev.gpu() {
        return g.rcas(src, stops, denoise);
    }
    let _ = dev;
    Ok(rcas(src, stops, denoise))
}

/// `stops`: 0 = maximum sharpness, each +1 halves it (FSR default 0.2).
pub(crate) fn rcas(src: &Plane<Rgba>, stops: f32, denoise: bool) -> Plane<Rgba> {
    let sharpness = (-stops).exp2();
    Plane::from_fn(src.w, src.h, |x, y| {
        let (x, y) = (x as isize, y as isize);
        let b = src.clamped(x, y - 1);
        let d = src.clamped(x - 1, y);
        let e = src.clamped(x, y);
        let f = src.clamped(x + 1, y);
        let h = src.clamped(x, y + 1);
        let luma = |p: Rgba| p[2] * 0.5 + (p[0] * 0.5 + p[1]);
        let (bl, dl, el, fl, hl) = (luma(b), luma(d), luma(e), luma(f), luma(h));
        let range = bl.max(dl).max(el).max(fl).max(hl) - bl.min(dl).min(el).min(fl).min(hl);
        let nz = if range > 0.0 {
            saturate((0.25 * (bl + dl + fl + hl) - el).abs() / range)
        } else {
            0.0
        };
        let nz = -0.5 * nz + 1.0;

        let mut lobe = f32::NEG_INFINITY;
        for c in 0..3 {
            let mn4 = b[c].min(d[c]).min(f[c]).min(h[c]);
            let mx4 = b[c].max(d[c]).max(f[c]).max(h[c]);
            let hit_min = if mx4 > 0.0 {
                mn4.min(e[c]) / (4.0 * mx4)
            } else {
                0.0
            };
            let denom = 4.0 * mn4 - 4.0;
            let hit_max = if denom != 0.0 {
                (1.0 - mx4.max(e[c])) / denom
            } else {
                f32::NEG_INFINITY
            };
            lobe = lobe.max((-hit_min).max(hit_max));
        }
        let mut lobe = (-FSR_RCAS_LIMIT).max(lobe.min(0.0)) * sharpness;
        if denoise {
            lobe *= nz;
        }
        let rcp = 1.0 / (4.0 * lobe + 1.0);
        let mut out = [0.0, 0.0, 0.0, e[3]];
        for c in 0..3 {
            out[c] = saturate((lobe * (b[c] + d[c] + h[c] + f[c]) + e[c]) * rcp);
        }
        out
    })
}
