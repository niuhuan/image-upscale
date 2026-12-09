//! Runs a fixed-ratio network on overlapping tiles so memory stays bounded.
//!
//! A tile is extended by `halo` pixels only where it does not touch the image
//! border, so edge handling (clamp or zero padding) matches a whole-image run.

use crate::plane::Plane;

#[derive(Clone, Copy)]
struct Tile {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    ex: usize,
    ey: usize,
    ew: usize,
    eh: usize,
}

pub(crate) fn run<I, O>(
    src: &Plane<I>,
    scale: usize,
    tile: usize,
    halo: usize,
    f: impl Fn(Plane<I>) -> Plane<O> + Sync + Send,
) -> Plane<O>
where
    I: Copy + Default + Send + Sync,
    O: Copy + Default + Send + Sync,
{
    let mut out = Plane::new(src.w * scale, src.h * scale);
    let mut y = 0;
    while y < src.h {
        let h = tile.min(src.h - y);
        let ey = y.saturating_sub(halo);
        let eh = (y + h + halo).min(src.h) - ey;
        let mut row = Vec::new();
        let mut x = 0;
        while x < src.w {
            let w = tile.min(src.w - x);
            let ex = x.saturating_sub(halo);
            let ew = (x + w + halo).min(src.w) - ex;
            row.push(Tile {
                x,
                y,
                w,
                h,
                ex,
                ey,
                ew,
                eh,
            });
            x += w;
        }
        let results = crate::par::map(&row, |t| {
            let res = f(src.crop(t.ex, t.ey, t.ew, t.eh));
            debug_assert_eq!((res.w, res.h), (t.ew * scale, t.eh * scale));
            res
        });
        for (t, res) in row.iter().zip(results) {
            out.paste(
                &res,
                (t.x - t.ex) * scale,
                (t.y - t.ey) * scale,
                t.w * scale,
                t.h * scale,
                t.x * scale,
                t.y * scale,
            );
        }
        y += h;
    }
    out
}
