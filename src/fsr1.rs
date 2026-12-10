//! AMD FidelityFX Super Resolution 1 EASU (Edge Adaptive Spatial Upsampling), from `ffx_fsr1.h` (MIT).

use crate::plane::{Plane, Rgba};
use crate::{Device, Error};

pub(crate) fn run(
    dev: &Device,
    src: &Plane<Rgba>,
    out_w: usize,
    out_h: usize,
) -> Result<Plane<Rgba>, Error> {
    #[cfg(feature = "wgpu")]
    if let Some(g) = dev.gpu() {
        return g.easu(src, out_w, out_h);
    }
    let _ = dev;
    Ok(easu(src, out_w, out_h))
}

#[inline(always)]
fn luma2(p: Rgba) -> f32 {
    p[2] * 0.5 + (p[0] * 0.5 + p[1])
}

#[inline(always)]
fn set(dir: &mut [f32; 2], len: &mut f32, w: f32, la: f32, lb: f32, lc: f32, ld: f32, le: f32) {
    let dc = ld - lc;
    let cb = lc - lb;
    let len_x = dc.abs().max(cb.abs());
    let dir_x = ld - lb;
    dir[0] += dir_x * w;
    let len_x = if len_x > 0.0 {
        (dir_x.abs() / len_x).clamp(0.0, 1.0)
    } else {
        0.0
    };
    *len += len_x * len_x * w;

    let ec = le - lc;
    let ca = lc - la;
    let len_y = ec.abs().max(ca.abs());
    let dir_y = le - la;
    dir[1] += dir_y * w;
    let len_y = if len_y > 0.0 {
        (dir_y.abs() / len_y).clamp(0.0, 1.0)
    } else {
        0.0
    };
    *len += len_y * len_y * w;
}

#[inline(always)]
fn tap(
    acc: &mut [f32; 3],
    aw: &mut f32,
    off: [f32; 2],
    dir: [f32; 2],
    len: [f32; 2],
    lob: f32,
    clp: f32,
    c: Rgba,
) {
    let vx = (off[0] * dir[0] + off[1] * dir[1]) * len[0];
    let vy = (off[0] * -dir[1] + off[1] * dir[0]) * len[1];
    let d2 = (vx * vx + vy * vy).min(clp);
    let wb = 2.0 / 5.0 * d2 - 1.0;
    let wa = lob * d2 - 1.0;
    let wb = 25.0 / 16.0 * wb * wb - (25.0 / 16.0 - 1.0);
    let w = wb * wa * wa;
    for i in 0..3 {
        acc[i] += c[i] * w;
    }
    *aw += w;
}

pub(crate) fn easu(src: &Plane<Rgba>, out_w: usize, out_h: usize) -> Plane<Rgba> {
    let sx = src.w as f32 / out_w as f32;
    let sy = src.h as f32 / out_h as f32;
    let alpha_needed = src.data.iter().any(|p| p[3] < 1.0);
    Plane::from_fn(out_w, out_h, |ox, oy| {
        let ppx = ox as f32 * sx + (0.5 * sx - 0.5);
        let ppy = oy as f32 * sy + (0.5 * sy - 0.5);
        let fx = ppx.floor();
        let fy = ppy.floor();
        let pp = [ppx - fx, ppy - fy];
        let (x, y) = (fx as isize, fy as isize);
        let t = |dx: isize, dy: isize| src.clamped(x + dx, y + dy);
        //    b c
        //  e f g h
        //  i j k l
        //    n o
        let (b, c) = (t(0, -1), t(1, -1));
        let (e, f, g, h) = (t(-1, 0), t(0, 0), t(1, 0), t(2, 0));
        let (i, j, k, l) = (t(-1, 1), t(0, 1), t(1, 1), t(2, 1));
        let (n, o) = (t(0, 2), t(1, 2));
        let (bl, cl) = (luma2(b), luma2(c));
        let (el, fl, gl, hl) = (luma2(e), luma2(f), luma2(g), luma2(h));
        let (il, jl, kl, ll) = (luma2(i), luma2(j), luma2(k), luma2(l));
        let (nl, ol) = (luma2(n), luma2(o));

        let mut dir = [0.0f32; 2];
        let mut len = 0.0f32;
        set(
            &mut dir,
            &mut len,
            (1.0 - pp[0]) * (1.0 - pp[1]),
            bl,
            el,
            fl,
            gl,
            jl,
        );
        set(
            &mut dir,
            &mut len,
            pp[0] * (1.0 - pp[1]),
            cl,
            fl,
            gl,
            hl,
            kl,
        );
        set(
            &mut dir,
            &mut len,
            (1.0 - pp[0]) * pp[1],
            fl,
            il,
            jl,
            kl,
            nl,
        );
        set(&mut dir, &mut len, pp[0] * pp[1], gl, jl, kl, ll, ol);

        let dir_r = dir[0] * dir[0] + dir[1] * dir[1];
        let zero = dir_r < 1.0 / 32768.0;
        let dir_r = if zero { 1.0 } else { 1.0 / dir_r.sqrt() };
        if zero {
            dir[0] = 1.0;
        }
        dir[0] *= dir_r;
        dir[1] *= dir_r;
        let len = len * 0.5;
        let len = len * len;
        let stretch = (dir[0] * dir[0] + dir[1] * dir[1]) / dir[0].abs().max(dir[1].abs());
        let len2 = [1.0 + (stretch - 1.0) * len, 1.0 - 0.5 * len];
        let lob = 0.5 + ((1.0 / 4.0 - 0.04) - 0.5) * len;
        let clp = 1.0 / lob;

        let mut acc = [0.0f32; 3];
        let mut aw = 0.0f32;
        for (off, px) in [
            ([0.0, -1.0], b),
            ([1.0, -1.0], c),
            ([-1.0, 1.0], i),
            ([0.0, 1.0], j),
            ([0.0, 0.0], f),
            ([-1.0, 0.0], e),
            ([1.0, 1.0], k),
            ([2.0, 1.0], l),
            ([2.0, 0.0], h),
            ([1.0, 0.0], g),
            ([1.0, 2.0], o),
            ([0.0, 2.0], n),
        ] {
            tap(
                &mut acc,
                &mut aw,
                [off[0] - pp[0], off[1] - pp[1]],
                dir,
                len2,
                lob,
                clp,
                px,
            );
        }
        let mut out = [0.0f32; 4];
        for ch in 0..3 {
            let mn = f[ch].min(g[ch]).min(j[ch]).min(k[ch]);
            let mx = f[ch].max(g[ch]).max(j[ch]).max(k[ch]);
            out[ch] = (acc[ch] / aw).max(mn).min(mx);
        }
        out[3] = if alpha_needed {
            src.bilinear(ppx, ppy)[3]
        } else {
            1.0
        };
        out
    })
}
