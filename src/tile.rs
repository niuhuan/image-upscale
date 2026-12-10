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

/// Tiles grouped by row.
fn layout(w: usize, h: usize, tile: usize, halo: usize) -> Vec<Vec<Tile>> {
    let mut rows = Vec::new();
    let mut y = 0;
    while y < h {
        let th = tile.min(h - y);
        let ey = y.saturating_sub(halo);
        let eh = (y + th + halo).min(h) - ey;
        let mut row = Vec::new();
        let mut x = 0;
        while x < w {
            let tw = tile.min(w - x);
            let ex = x.saturating_sub(halo);
            let ew = (x + tw + halo).min(w) - ex;
            row.push(Tile {
                x,
                y,
                w: tw,
                h: th,
                ex,
                ey,
                ew,
                eh,
            });
            x += tw;
        }
        rows.push(row);
        y += th;
    }
    rows
}

fn paste<O: Copy + Default>(out: &mut Plane<O>, t: &Tile, res: &Plane<O>, scale: usize) {
    debug_assert_eq!((res.w, res.h), (t.ew * scale, t.eh * scale));
    out.paste(
        res,
        (t.x - t.ex) * scale,
        (t.y - t.ey) * scale,
        t.w * scale,
        t.h * scale,
        t.x * scale,
        t.y * scale,
    );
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
    for row in layout(src.w, src.h, tile, halo) {
        let results = crate::par::map(&row, |t| f(src.crop(t.ex, t.ey, t.ew, t.eh)));
        for (t, res) in row.iter().zip(results) {
            paste(&mut out, t, &res, scale);
        }
    }
    out
}

/// Sequential, fallible [`run`]; stops at the first error.
#[allow(dead_code)]
pub(crate) fn try_run<I, O, E>(
    src: &Plane<I>,
    scale: usize,
    tile: usize,
    halo: usize,
    mut f: impl FnMut(Plane<I>) -> Result<Plane<O>, E>,
) -> Result<Plane<O>, E>
where
    I: Copy + Default,
    O: Copy + Default,
{
    let mut out = Plane::new(src.w * scale, src.h * scale);
    for t in layout(src.w, src.h, tile, halo).iter().flatten() {
        let res = f(src.crop(t.ex, t.ey, t.ew, t.eh))?;
        paste(&mut out, t, &res, scale);
    }
    Ok(out)
}
