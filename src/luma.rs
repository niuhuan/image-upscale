use crate::Error;
use crate::plane::{Plane, Rgba, rgb_to_ycbcr, ycbcr_to_rgb};

/// Upscales luma with `f` (which must return exactly 2x) and chroma/alpha bilinearly.
pub(crate) fn upscale_2x(
    src: &Plane<Rgba>,
    f: impl FnOnce(&Plane<f32>) -> Result<Plane<f32>, Error>,
) -> Result<Plane<Rgba>, Error> {
    let ycc = src.map(|p| {
        let [y, cb, cr] = rgb_to_ycbcr(p);
        [y, cb, cr, p[3]]
    });
    let y = ycc.map(|p| p[0]);
    let big = f(&y)?;
    assert_eq!((big.w, big.h), (src.w * 2, src.h * 2));
    Ok(Plane::from_fn(big.w, big.h, |x, yy| {
        let c = ycc.bilinear((x as f32 + 0.5) * 0.5 - 0.5, (yy as f32 + 0.5) * 0.5 - 0.5);
        let [r, g, b] = ycbcr_to_rgb(big.at(x, yy), c[1], c[2]);
        [
            r.clamp(0.0, 1.0),
            g.clamp(0.0, 1.0),
            b.clamp(0.0, 1.0),
            c[3],
        ]
    }))
}
