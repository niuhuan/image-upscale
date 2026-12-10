use crate::plane::{Plane, Rgba};
use crate::{Device, Error};
use image_upscale_lgpl::{RAVU_RADIUS, RavuModel, ravu_luma_2x};

const TILE: usize = 256;

pub(crate) fn upscale_2x(
    dev: &Device,
    src: &Plane<Rgba>,
    model: RavuModel,
) -> Result<Plane<Rgba>, Error> {
    crate::luma::upscale_2x(src, |y| {
        #[cfg(feature = "wgpu")]
        if let Some(g) = dev.gpu() {
            return g.ravu(y, model);
        }
        let _ = dev;
        Ok(crate::tile::run(y, 2, TILE, RAVU_RADIUS + 2, |t| Plane {
            w: t.w * 2,
            h: t.h * 2,
            data: ravu_luma_2x(&t.data, t.w, t.h, model),
        }))
    })
}
