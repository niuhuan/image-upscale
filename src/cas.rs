//! AMD FidelityFX Contrast Adaptive Sharpening, sharpen-only path of `ffx_cas.h` (MIT).

use crate::plane::{Plane, Rgba, saturate};
use crate::{Device, Error};

pub(crate) fn run(dev: &Device, src: &Plane<Rgba>, sharpness: f32) -> Result<Plane<Rgba>, Error> {
    #[cfg(feature = "wgpu")]
    if let Some(g) = dev.gpu() {
        return g.cas(src, sharpness);
    }
    let _ = dev;
    Ok(cas(src, sharpness))
}

/// `sharpness` in 0..=1, as in `CasSetup`.
pub(crate) fn cas(src: &Plane<Rgba>, sharpness: f32) -> Plane<Rgba> {
    let peak = -1.0 / (8.0 + (5.0 - 8.0) * saturate(sharpness));
    Plane::from_fn(src.w, src.h, |x, y| {
        let (x, y) = (x as isize, y as isize);
        let b = src.clamped(x, y - 1);
        let d = src.clamped(x - 1, y);
        let e = src.clamped(x, y);
        let f = src.clamped(x + 1, y);
        let h = src.clamped(x, y + 1);
        let mut out = [0.0, 0.0, 0.0, e[3]];
        // Green drives the weight for all channels, like the default (non CAS_SLOW) build.
        let g = 1;
        let mn = b[g].min(d[g]).min(e[g]).min(f[g]).min(h[g]);
        let mx = b[g].max(d[g]).max(e[g]).max(f[g]).max(h[g]);
        let amp = if mx > 0.0 {
            saturate(mn.min(1.0 - mx) / mx).sqrt()
        } else {
            0.0
        };
        let w = amp * peak;
        let rcp = 1.0 / (1.0 + 4.0 * w);
        for c in 0..3 {
            out[c] = saturate((b[c] * w + d[c] * w + f[c] * w + h[c] * w + e[c]) * rcp);
        }
        out
    })
}
