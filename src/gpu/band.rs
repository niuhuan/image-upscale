//! Per-pixel image kernels run over horizontal bands of output rows. Each band
//! uploads only the source rows it reads, so buffers stay within the budget.

use super::{Context, Layout, dispatch, groups8};
use crate::Error;
use crate::device::GpuError;
use crate::plane::{Plane, Rgba};
use crate::resample::{Filter, taps};

const PRELUDE: &str = include_str!("shaders/band.wgsl");

/// Mirrors `struct Band` in `band.wgsl`.
#[derive(Clone, Copy, Default)]
struct Band {
    src_w: u32,
    src_h: u32,
    sy0: u32,
    src_rows: u32,
    out_w: u32,
    out_h: u32,
    oy0: u32,
    out_rows: u32,
    p: [f32; 16],
    q: [u32; 4],
}

impl Band {
    fn bytes(&self) -> Vec<u8> {
        let head = [
            self.src_w,
            self.src_h,
            self.sy0,
            self.src_rows,
            self.out_w,
            self.out_h,
            self.oy0,
            self.out_rows,
        ];
        let mut v: Vec<u8> = head.iter().flat_map(|x| x.to_le_bytes()).collect();
        v.extend(self.p.iter().flat_map(|x| x.to_le_bytes()));
        v.extend(self.q.iter().flat_map(|x| x.to_le_bytes()));
        v
    }
}

/// Source rows `[lo, hi)` read by output rows `[oy0, oy1)`, clamped to the image.
type RowsFn<'a> = &'a dyn Fn(usize, usize) -> (usize, usize);

fn rgba_bytes(rows: &[Rgba]) -> Vec<u8> {
    rows.iter()
        .flatten()
        .flat_map(|v| v.to_le_bytes())
        .collect()
}

fn to_rgba(v: Vec<f32>) -> Vec<Rgba> {
    v.chunks_exact(4)
        .map(|c| [c[0], c[1], c[2], c[3]])
        .collect()
}

/// Rows `[base + lo, base + hi]` around a sampling position, clamped to `0..h`.
fn span(lo: f32, hi: f32, before: isize, after: isize, h: usize) -> (usize, usize) {
    let a = (lo.floor() as isize + before).clamp(0, h as isize - 1) as usize;
    let b = (hi.floor() as isize + after).clamp(0, h as isize - 1) as usize;
    (a, b + 1)
}

/// One per-pixel kernel over a whole image.
struct Job<'a> {
    module: &'static str,
    entry: &'static str,
    source: fn() -> String,
    src: &'a Plane<Rgba>,
    out_w: usize,
    out_h: usize,
    /// Band heights are multiples of this (the scale of block-writing kernels).
    quantum: usize,
    rows: RowsFn<'a>,
    /// Workgroups for a band of `n` output rows.
    groups: &'a dyn Fn(usize) -> (u32, u32),
    p: [f32; 16],
    q: [u32; 4],
    aux: &'a [f32],
}

fn prelude(body: &str) -> String {
    format!("{PRELUDE}\n{body}")
}

impl Context {
    /// Splits `out_h` rows into bands whose buffers each fit in half the budget.
    fn plan(
        &self,
        out_h: usize,
        quantum: usize,
        bytes: impl Fn(usize, usize) -> u64,
    ) -> Result<Vec<(usize, usize)>, Error> {
        let limit = self.budget() / 2;
        let mut bands = Vec::new();
        let mut oy0 = 0;
        while oy0 < out_h {
            let mut rows = out_h - oy0;
            while bytes(oy0, oy0 + rows) > limit {
                rows = rows / 2 / quantum * quantum;
                if rows == 0 {
                    return Err(Error::Gpu(GpuError::TooLarge));
                }
            }
            bands.push((oy0, oy0 + rows));
            oy0 += rows;
        }
        Ok(bands)
    }

    fn run_job(&self, job: &Job) -> Result<Plane<Rgba>, Error> {
        let pipeline = self.pipeline(Layout::Band, job.module, job.entry, job.source)?;
        let src = job.src;
        let row_bytes = |w: usize, n: usize| (w * n * 16) as u64;
        let bands = self.plan(job.out_h, job.quantum, |a, b| {
            let (lo, hi) = (job.rows)(a, b);
            row_bytes(src.w, hi - lo).max(row_bytes(job.out_w, b - a))
        })?;
        self.scoped(|| {
            let aux = self.upload(job.aux)?;
            let mut out = Vec::with_capacity(job.out_w * job.out_h);
            for (oy0, oy1) in bands {
                let (sy0, sy1) = (job.rows)(oy0, oy1);
                let input = self.upload_bytes(
                    &rgba_bytes(&src.data[sy0 * src.w..sy1 * src.w]),
                    wgpu::BufferUsages::STORAGE,
                )?;
                let n = job.out_w * (oy1 - oy0);
                let dst = self.scratch(n * 4)?;
                let band = Band {
                    src_w: src.w as u32,
                    src_h: src.h as u32,
                    sy0: sy0 as u32,
                    src_rows: (sy1 - sy0) as u32,
                    out_w: job.out_w as u32,
                    out_h: job.out_h as u32,
                    oy0: oy0 as u32,
                    out_rows: (oy1 - oy0) as u32,
                    p: job.p,
                    q: job.q,
                };
                let uniform = self.uniform(&band.bytes())?;
                let bind = self.bind(Layout::Band, [&input, &dst, &aux, &uniform]);
                let mut enc = self.encoder();
                let (gx, gy) = (job.groups)(oy1 - oy0);
                dispatch(&mut enc, &pipeline, &bind, (gx, gy, 1));
                out.extend(to_rgba(self.finish_read(enc, &dst, 0, n * 4)?));
            }
            Ok(Plane {
                w: job.out_w,
                h: job.out_h,
                data: out,
            })
        })
    }

    /// Per-output-pixel job over `src` with `rows` from a vertical mapping.
    fn pixel_job<'a>(
        &self,
        module: &'static str,
        source: fn() -> String,
        src: &'a Plane<Rgba>,
        out_w: usize,
        out_h: usize,
        rows: RowsFn<'a>,
        p: [f32; 16],
        q: [u32; 4],
        aux: &'a [f32],
    ) -> Result<Plane<Rgba>, Error> {
        let groups = |n: usize| (groups8(out_w), groups8(n));
        self.run_job(&Job {
            module,
            entry: "main",
            source,
            src,
            out_w,
            out_h,
            quantum: 1,
            rows,
            groups: &groups,
            p,
            q,
            aux,
        })
    }

    pub(crate) fn resize(
        &self,
        src: &Plane<Rgba>,
        w: usize,
        h: usize,
        filter: Filter,
    ) -> Result<Plane<Rgba>, Error> {
        if src.w == w && src.h == h {
            return Ok(src.clone());
        }
        let axis = |n: usize, m: usize| {
            (n != m).then(|| {
                let t = taps(n, m, filter);
                let mut aux: Vec<f32> = t.start.iter().map(|&s| s as f32).collect();
                aux.extend(&t.weights);
                (t, aux)
            })
        };
        let hz = axis(src.w, w);
        let vt = axis(src.h, h);
        let source = || prelude(include_str!("shaders/resample.wgsl"));
        let horizontal = self.pipeline(Layout::Band, "resample", "horizontal", source)?;
        let vertical = self.pipeline(Layout::Band, "resample", "vertical", source)?;
        let rows = |a: usize, b: usize| match &vt {
            Some((t, _)) => (t.start[a], t.start[b - 1] + t.len),
            None => (a, b),
        };
        let bytes = |a: usize, b: usize| {
            let (lo, hi) = rows(a, b);
            ((hi - lo) * src.w.max(w) * 16).max((b - a) * w * 16) as u64
        };
        let bands = self.plan(h, 1, bytes)?;
        self.scoped(|| {
            let empty = [0.0f32; 4];
            let aux_h = self.upload(hz.as_ref().map_or(&empty[..], |(_, a)| a))?;
            let aux_v = self.upload(vt.as_ref().map_or(&empty[..], |(_, a)| a))?;
            let mut out = Vec::with_capacity(w * h);
            for (oy0, oy1) in bands {
                let (sy0, sy1) = rows(oy0, oy1);
                let n_src = sy1 - sy0;
                let input = self.upload_bytes(
                    &rgba_bytes(&src.data[sy0 * src.w..sy1 * src.w]),
                    wgpu::BufferUsages::STORAGE,
                )?;
                let mut enc = self.encoder();
                let mut band = Band {
                    src_w: src.w as u32,
                    src_h: src.h as u32,
                    sy0: sy0 as u32,
                    src_rows: n_src as u32,
                    out_w: w as u32,
                    out_h: h as u32,
                    ..Default::default()
                };
                // Horizontal pass: same rows, new width.
                let mid = match &hz {
                    Some((t, _)) => {
                        let mid = self.scratch(w * n_src * 4)?;
                        let mut b = band;
                        b.oy0 = sy0 as u32;
                        b.out_rows = n_src as u32;
                        b.q[0] = t.len as u32;
                        let u = self.uniform(&b.bytes())?;
                        let bind = self.bind(Layout::Band, [&input, &mid, &aux_h, &u]);
                        dispatch(
                            &mut enc,
                            &horizontal,
                            &bind,
                            (groups8(w), groups8(n_src), 1),
                        );
                        mid
                    }
                    None => input,
                };
                let n = w * (oy1 - oy0);
                let result = match &vt {
                    Some((t, _)) => {
                        let dst = self.scratch(n * 4)?;
                        band.src_w = w as u32;
                        band.oy0 = oy0 as u32;
                        band.out_rows = (oy1 - oy0) as u32;
                        band.q[0] = t.len as u32;
                        let u = self.uniform(&band.bytes())?;
                        let bind = self.bind(Layout::Band, [&mid, &dst, &aux_v, &u]);
                        dispatch(
                            &mut enc,
                            &vertical,
                            &bind,
                            (groups8(w), groups8(oy1 - oy0), 1),
                        );
                        dst
                    }
                    None => mid,
                };
                out.extend(to_rgba(self.finish_read(enc, &result, 0, n * 4)?));
            }
            Ok(Plane { w, h, data: out })
        })
    }

    #[cfg(feature = "cas")]
    pub(crate) fn cas(&self, src: &Plane<Rgba>, sharpness: f32) -> Result<Plane<Rgba>, Error> {
        let peak = -1.0 / (8.0 + (5.0 - 8.0) * sharpness.clamp(0.0, 1.0));
        let mut p = [0.0; 16];
        p[0] = peak;
        let rows = |a: usize, b: usize| span(a as f32, (b - 1) as f32, -1, 1, src.h);
        let source = || prelude(include_str!("shaders/cas.wgsl"));
        self.pixel_job("cas", source, src, src.w, src.h, &rows, p, [0; 4], &[0.0])
    }

    #[cfg(feature = "rcas")]
    pub(crate) fn rcas(
        &self,
        src: &Plane<Rgba>,
        stops: f32,
        denoise: bool,
    ) -> Result<Plane<Rgba>, Error> {
        let mut p = [0.0; 16];
        p[0] = (-stops).exp2();
        let rows = |a: usize, b: usize| span(a as f32, (b - 1) as f32, -1, 1, src.h);
        let source = || prelude(include_str!("shaders/rcas.wgsl"));
        self.pixel_job(
            "rcas",
            source,
            src,
            src.w,
            src.h,
            &rows,
            p,
            [denoise as u32, 0, 0, 0],
            &[0.0],
        )
    }

    #[cfg(feature = "fsr1")]
    pub(crate) fn easu(
        &self,
        src: &Plane<Rgba>,
        out_w: usize,
        out_h: usize,
    ) -> Result<Plane<Rgba>, Error> {
        let sx = src.w as f32 / out_w as f32;
        let sy = src.h as f32 / out_h as f32;
        let alpha_needed = src.data.iter().any(|p| p[3] < 1.0);
        let mut p = [0.0; 16];
        p[..3].copy_from_slice(&[sx, sy, alpha_needed as u32 as f32]);
        let pos = |oy: usize| oy as f32 * sy + (0.5 * sy - 0.5);
        let rows = |a: usize, b: usize| span(pos(a), pos(b - 1), -1, 2, src.h);
        let source = || prelude(include_str!("shaders/easu.wgsl"));
        self.pixel_job("easu", source, src, out_w, out_h, &rows, p, [0; 4], &[0.0])
    }

    #[cfg(feature = "nis")]
    pub(crate) fn nis(
        &self,
        src: &Plane<Rgba>,
        out_w: usize,
        out_h: usize,
        config: &[f32; 11],
    ) -> Result<Plane<Rgba>, Error> {
        use crate::nis::{COEF_SCALE, COEF_USM};
        let sx = src.w as f32 / out_w as f32;
        let sy = src.h as f32 / out_h as f32;
        let mut aux: Vec<f32> = COEF_SCALE.iter().flatten().copied().collect();
        aux.extend(COEF_USM.iter().flatten());
        aux.extend(config);
        let mut p = [0.0; 16];
        p[..2].copy_from_slice(&[sx, sy]);
        let pos = |oy: usize| (0.5 + oy as f32) * sy - 0.5;
        let rows = |a: usize, b: usize| span(pos(a), pos(b - 1), -2, 3, src.h);
        let source = || prelude(include_str!("shaders/nis.wgsl"));
        self.pixel_job("nis", source, src, out_w, out_h, &rows, p, [0; 4], &aux)
    }

    #[cfg(all(feature = "ravu", feature = "lgpl"))]
    pub(crate) fn ravu(
        &self,
        luma: &Plane<f32>,
        model: image_upscale_lgpl::RavuModel,
    ) -> Result<Plane<f32>, Error> {
        let weights = image_upscale_lgpl::ravu_weights(model);
        let src = luma.map(|v| [v, 0.0, 0.0, 0.0]);
        let rows = |a: usize, b: usize| {
            let lo = (a / 2).saturating_sub(2);
            (lo, (b / 2 + 2).min(src.h))
        };
        let groups = |n: usize| (groups8(src.w), groups8(n / 2));
        let out = self.run_job(&Job {
            module: "ravu",
            entry: "main",
            source: || image_upscale_lgpl::RAVU_WGSL.into(),
            src: &src,
            out_w: src.w * 2,
            out_h: src.h * 2,
            quantum: 2,
            rows: &rows,
            groups: &groups,
            p: [0.0; 16],
            q: [weights.anti_ringing as u32, weights.ar_taps_mask, 0, 0],
            aux: weights.lut,
        })?;
        Ok(out.map(|p| p[0]))
    }

    #[cfg(all(feature = "xbrz", feature = "gpl"))]
    pub(crate) fn xbrz(
        &self,
        src: &Plane<Rgba>,
        factor: usize,
        cfg: &image_upscale_gpl::XbrzConfig,
    ) -> Result<Plane<Rgba>, Error> {
        let source = || image_upscale_gpl::xbrz_wgsl();
        let prep = self.pipeline(Layout::Band, "xbrz", "prep", source)?;
        let blend = self.pipeline(Layout::Band, "xbrz", "blend", source)?;
        let (w, h) = (src.w, src.h);
        let (ow, oh) = (w * factor, h * factor);
        // Output rows [a, b) come from source rows [a / s, b / s); blending reads
        // corner info from the row above, whose kernel reads two rows further up.
        let rows = |a: usize, b: usize| ((a / factor).saturating_sub(2), (b / factor + 2).min(h));
        let bands = self.plan(oh, factor, |a, b| {
            let (lo, hi) = rows(a, b);
            ((hi - lo) * w * 16).max((b - a) * ow * 16) as u64
        })?;
        let mut p = [0.0; 16];
        p[..4].copy_from_slice(&[
            cfg.luminance_weight as f32,
            cfg.equal_color_tolerance as f32,
            cfg.dominant_direction_threshold as f32,
            cfg.steep_direction_threshold as f32,
        ]);
        self.scoped(|| {
            let mut out = Vec::with_capacity(ow * oh);
            for (oy0, oy1) in bands {
                let (y0, y1) = (oy0 / factor, oy1 / factor);
                let (sy0, sy1) = rows(oy0, oy1);
                let ry0 = y0.saturating_sub(1);
                let input = self.upload_bytes(
                    &rgba_bytes(&src.data[sy0 * w..sy1 * w]),
                    wgpu::BufferUsages::STORAGE,
                )?;
                let res = self.scratch(w * (y1 - ry0) * 4)?;
                let n = ow * (oy1 - oy0);
                let dst = self.scratch(n * 4)?;
                let base = Band {
                    src_w: w as u32,
                    src_h: h as u32,
                    sy0: sy0 as u32,
                    src_rows: (sy1 - sy0) as u32,
                    p,
                    ..Default::default()
                };
                let prep_band = Band {
                    out_w: w as u32,
                    out_h: h as u32,
                    oy0: ry0 as u32,
                    out_rows: (y1 - ry0) as u32,
                    ..base
                };
                let blend_band = Band {
                    out_w: ow as u32,
                    out_h: oh as u32,
                    oy0: oy0 as u32,
                    out_rows: (oy1 - oy0) as u32,
                    q: [factor as u32, ry0 as u32, y0 as u32, 0],
                    ..base
                };
                let dummy = self.upload(&[0.0])?;
                let u0 = self.uniform(&prep_band.bytes())?;
                let u1 = self.uniform(&blend_band.bytes())?;
                let bind0 = self.bind(Layout::Band, [&input, &res, &dummy, &u0]);
                let bind1 = self.bind(Layout::Band, [&input, &dst, &res, &u1]);
                let mut enc = self.encoder();
                dispatch(&mut enc, &prep, &bind0, (groups8(w), groups8(y1 - ry0), 1));
                dispatch(&mut enc, &blend, &bind1, (groups8(w), groups8(y1 - y0), 1));
                out.extend(to_rgba(self.finish_read(enc, &dst, 0, n * 4)?));
            }
            Ok(Plane {
                w: ow,
                h: oh,
                data: out,
            })
        })
    }
}
