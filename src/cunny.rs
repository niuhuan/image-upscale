use crate::plane::{Plane, Rgba};
use image_upscale_lgpl::{CUNNY_RADIUS, CunnyModel, cunny_luma_2x};

const TILE: usize = 128;

pub(crate) fn upscale_2x(src: &Plane<Rgba>, model: CunnyModel) -> Plane<Rgba> {
    crate::luma::upscale_2x(src, |y| {
        crate::tile::run(y, 2, TILE, CUNNY_RADIUS + 2, |t| Plane {
            w: t.w * 2,
            h: t.h * 2,
            data: cunny_luma_2x(&t.data, t.w, t.h, model),
        })
    })
}
