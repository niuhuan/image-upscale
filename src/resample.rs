//! Separable classic resamplers. Always compiled because the other algorithms
//! use them to reach an exact output size; the matching features only expose
//! them through [`crate::Method`].

use crate::plane::{Plane, Rgba};
use crate::{Device, Error};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Filter {
    Nearest,
    Triangle,
    /// Catmull-Rom (Keys a = -0.5).
    Bicubic,
    Lanczos3,
    /// Pixel-area coverage, the same idea as OpenCV `INTER_AREA`.
    Area,
}

impl Filter {
    fn support(self) -> f32 {
        match self {
            Filter::Nearest | Filter::Area => 0.5,
            Filter::Triangle => 1.0,
            Filter::Bicubic => 2.0,
            Filter::Lanczos3 => 3.0,
        }
    }

    fn weight(self, x: f32) -> f32 {
        let x = x.abs();
        match self {
            Filter::Nearest | Filter::Area => (x < 0.5) as u8 as f32,
            Filter::Triangle => (1.0 - x).max(0.0),
            Filter::Bicubic => {
                const A: f32 = -0.5;
                if x < 1.0 {
                    ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
                } else if x < 2.0 {
                    ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A
                } else {
                    0.0
                }
            }
            Filter::Lanczos3 => {
                if x < 1e-6 {
                    1.0
                } else if x < 3.0 {
                    let px = std::f32::consts::PI * x;
                    3.0 * px.sin() * (px / 3.0).sin() / (px * px)
                } else {
                    0.0
                }
            }
        }
    }
}

pub(crate) struct Taps {
    /// First source index of each output's window.
    pub start: Vec<usize>,
    /// Window length shared by all outputs.
    pub len: usize,
    /// `[output][len]`.
    pub weights: Vec<f32>,
}

pub(crate) fn taps(src: usize, dst: usize, filter: Filter) -> Taps {
    let ratio = src as f32 / dst as f32;
    let mut start = Vec::with_capacity(dst);
    let mut rows: Vec<Vec<(usize, f32)>> = Vec::with_capacity(dst);
    for i in 0..dst {
        let mut row: Vec<(usize, f32)> = Vec::new();
        let add = |row: &mut Vec<(usize, f32)>, j: isize, w: f32| {
            let j = j.clamp(0, src as isize - 1) as usize;
            match row.iter_mut().find(|(k, _)| *k == j) {
                Some(entry) => entry.1 += w,
                None => row.push((j, w)),
            }
        };
        match filter {
            Filter::Nearest => {
                let j = (((i as f32 + 0.5) * ratio) as usize).min(src - 1);
                row.push((j, 1.0));
            }
            Filter::Area => {
                let lo = i as f32 * ratio;
                let hi = lo + ratio;
                let mut j = lo.floor() as isize;
                while (j as f32) < hi {
                    let overlap = (hi.min(j as f32 + 1.0) - lo.max(j as f32)).max(0.0);
                    if overlap > 0.0 {
                        add(&mut row, j, overlap);
                    }
                    j += 1;
                }
            }
            _ => {
                let center = (i as f32 + 0.5) * ratio - 0.5;
                let scale = ratio.max(1.0);
                let support = filter.support() * scale;
                let lo = (center - support).floor() as isize;
                let hi = (center + support).ceil() as isize;
                for j in lo..=hi {
                    let w = filter.weight((j as f32 - center) / scale);
                    if w != 0.0 {
                        add(&mut row, j, w);
                    }
                }
            }
        }
        row.sort_by_key(|(j, _)| *j);
        let sum: f32 = row.iter().map(|(_, w)| w).sum();
        if sum != 0.0 {
            row.iter_mut().for_each(|(_, w)| *w /= sum);
        }
        rows.push(row);
    }
    // Store as dense windows so the inner loop is a contiguous dot product.
    let len = rows
        .iter()
        .map(|r| r.last().map_or(1, |l| l.0 - r[0].0 + 1))
        .max()
        .unwrap_or(1)
        .min(src);
    let mut weights = vec![0.0; dst * len];
    for (i, row) in rows.iter().enumerate() {
        let first = row[0].0.min(src - len);
        start.push(first);
        for &(j, w) in row {
            weights[i * len + (j - first)] += w;
        }
    }
    Taps {
        start,
        len,
        weights,
    }
}

pub(crate) fn resize(src: &Plane<Rgba>, w: usize, h: usize, filter: Filter) -> Plane<Rgba> {
    if src.w == w && src.h == h {
        return src.clone();
    }
    let horizontal = if src.w == w {
        src.clone()
    } else {
        let t = taps(src.w, w, filter);
        Plane::from_fn(w, src.h, |x, y| {
            let row = &src.data[y * src.w + t.start[x]..][..t.len];
            let ws = &t.weights[x * t.len..][..t.len];
            let mut acc = [0.0f32; 4];
            for (p, &k) in row.iter().zip(ws) {
                for c in 0..4 {
                    acc[c] += p[c] * k;
                }
            }
            acc
        })
    };
    if horizontal.h == h {
        return horizontal;
    }
    let t = taps(horizontal.h, h, filter);
    Plane::from_fn(w, h, |x, y| {
        let ws = &t.weights[y * t.len..][..t.len];
        let mut acc = [0.0f32; 4];
        for (k, &wt) in ws.iter().enumerate() {
            let p = horizontal.data[(t.start[y] + k) * w + x];
            for c in 0..4 {
                acc[c] += p[c] * wt;
            }
        }
        acc
    })
}

pub(crate) fn resize_on(
    dev: &Device,
    src: &Plane<Rgba>,
    w: usize,
    h: usize,
    filter: Filter,
) -> Result<Plane<Rgba>, Error> {
    #[cfg(feature = "wgpu")]
    if let Some(g) = dev.gpu() {
        return g.resize(src, w, h, filter);
    }
    let _ = dev;
    Ok(resize(src, w, h, filter))
}

/// Final fitting step used after fixed-ratio upscalers: area when shrinking, Lanczos3 when growing.
pub(crate) fn fit_on(
    dev: &Device,
    src: Plane<Rgba>,
    w: usize,
    h: usize,
) -> Result<Plane<Rgba>, Error> {
    if src.w == w && src.h == h {
        return Ok(src);
    }
    let filter = if w <= src.w && h <= src.h {
        Filter::Area
    } else {
        Filter::Lanczos3
    };
    resize_on(dev, &src, w, h, filter)
}
