use crate::plane::{Plane, Rgba};
use crate::resample::fit_on;
use crate::{Device, Error};
use image_upscale_gpl::{XbrzConfig, xbrz_argb};

const TILE: usize = 128;
/// Reads +-2 source pixels, and corner blend info comes from neighbours' kernels.
const HALO: usize = 4;

fn to_argb(c: Rgba) -> u32 {
    let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
    q(c[3]) << 24 | q(c[0]) << 16 | q(c[1]) << 8 | q(c[2])
}

fn from_argb(p: u32) -> Rgba {
    let f = |s: u32| ((p >> s) & 0xff) as f32 / 255.0;
    [f(16), f(8), f(0), f(24)]
}

pub(crate) fn upscale(
    dev: &Device,
    src: Plane<Rgba>,
    width: usize,
    height: usize,
) -> Result<Plane<Rgba>, Error> {
    let cfg = XbrzConfig::default();
    let mut cur = src;
    while cur.w < width || cur.h < height {
        let ratio = (width as f64 / cur.w as f64).max(height as f64 / cur.h as f64);
        let factor = (ratio.ceil() as usize).clamp(2, 6);
        #[cfg(feature = "wgpu")]
        if let Some(g) = dev.gpu() {
            cur = g.xbrz(&cur, factor, &cfg)?;
            continue;
        }
        let argb = cur.map(to_argb);
        let big = crate::tile::run(&argb, factor, TILE, HALO, |t| Plane {
            w: t.w * factor,
            h: t.h * factor,
            data: xbrz_argb(factor, &t.data, t.w, t.h, &cfg),
        });
        cur = big.map(from_argb);
    }
    fit_on(dev, cur, width, height)
}
