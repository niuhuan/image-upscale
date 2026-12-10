//! NVIDIA Image Scaling (NVScaler, SDR path) from `NIS_Scaler.h` / `NIS_Config.h` (MIT).
//! Supports scale factors between 1x and 2x per pass.

mod coef;

use crate::plane::{Lerp, Plane, Rgba, luma709, saturate};
use crate::{Device, Error};
pub(crate) use coef::{COEF_SCALE, COEF_USM};

const PHASES: usize = 64;

pub(crate) fn run(
    dev: &Device,
    src: &Plane<Rgba>,
    out_w: usize,
    out_h: usize,
    sharpness: f32,
) -> Result<Plane<Rgba>, Error> {
    #[cfg(feature = "wgpu")]
    if let Some(g) = dev.gpu() {
        return g.nis(src, out_w, out_h, &Config::new(sharpness).to_array());
    }
    let _ = dev;
    Ok(nis(src, out_w, out_h, sharpness))
}

struct Config {
    detect_ratio: f32,
    detect_thres: f32,
    min_contrast_ratio: f32,
    ratio_norm: f32,
    eps: f32,
    sharp_start_y: f32,
    sharp_scale_y: f32,
    sharp_strength_min: f32,
    sharp_strength_scale: f32,
    sharp_limit_min: f32,
    sharp_limit_scale: f32,
}

impl Config {
    fn new(sharpness: f32) -> Self {
        let slider = sharpness.clamp(0.0, 1.0) - 0.5;
        let max_scale = if slider >= 0.0 { 1.25 } else { 1.75 };
        let min_scale = if slider >= 0.0 { 1.25 } else { 1.0 };
        let limit_scale = if slider >= 0.0 { 1.25 } else { 1.0 };
        let min_contrast_ratio = 2.0;
        let max_contrast_ratio = 10.0;
        let sharp_start_y = 0.45;
        let sharp_end_y = 0.9;
        let strength_min = (0.4 + slider * min_scale * 1.2f32).max(0.0);
        let strength_max = 1.6 + slider * max_scale * 1.8;
        let limit_min = (0.14 + slider * limit_scale * 0.32f32).max(0.1);
        let limit_max = 0.5 + slider * limit_scale * 0.6;
        Self {
            detect_ratio: 2.0 * 1127.0 / 1024.0,
            detect_thres: 64.0 / 1024.0,
            min_contrast_ratio,
            ratio_norm: 1.0 / (max_contrast_ratio - min_contrast_ratio),
            eps: 1.0 / 255.0,
            sharp_start_y,
            sharp_scale_y: 1.0 / (sharp_end_y - sharp_start_y),
            sharp_strength_min: strength_min,
            sharp_strength_scale: strength_max - strength_min,
            sharp_limit_min: limit_min,
            sharp_limit_scale: limit_max - limit_min,
        }
    }

    /// Field order shared with the GPU shader.
    #[allow(dead_code)]
    fn to_array(&self) -> [f32; 11] {
        [
            self.detect_ratio,
            self.detect_thres,
            self.min_contrast_ratio,
            self.ratio_norm,
            self.eps,
            self.sharp_start_y,
            self.sharp_scale_y,
            self.sharp_strength_min,
            self.sharp_strength_scale,
            self.sharp_limit_min,
            self.sharp_limit_scale,
        ]
    }

    /// `GetEdgeMap` on the 3x3 window `p`.
    fn edge(&self, p: &[[f32; 3]; 3]) -> [f32; 4] {
        let g_0 = (p[0][0] + p[0][1] + p[0][2] - p[2][0] - p[2][1] - p[2][2]).abs();
        let g_45 = (p[1][0] + p[0][0] + p[0][1] - p[2][1] - p[2][2] - p[1][2]).abs();
        let g_90 = (p[0][0] + p[1][0] + p[2][0] - p[0][2] - p[1][2] - p[2][2]).abs();
        let g_135 = (p[1][0] + p[2][0] + p[2][1] - p[0][1] - p[0][2] - p[1][2]).abs();
        let g_0_90_max = g_0.max(g_90);
        let g_0_90_min = g_0.min(g_90);
        let g_45_135_max = g_45.max(g_135);
        let g_45_135_min = g_45.min(g_135);
        if g_0_90_max + g_45_135_max == 0.0 {
            return [0.0; 4];
        }
        let e_0_90 = (g_0_90_max / (g_0_90_max + g_45_135_max)).min(1.0);
        let e_45_135 = 1.0 - e_0_90;
        let c_0_90 = g_0_90_max > g_0_90_min * self.detect_ratio
            && g_0_90_max > self.detect_thres
            && g_0_90_max > g_45_135_min;
        let c_45_135 = g_45_135_max > g_45_135_min * self.detect_ratio
            && g_45_135_max > self.detect_thres
            && g_45_135_max > g_0_90_min;
        let c_g_0_90 = g_0_90_max == g_0;
        let c_g_45_135 = g_45_135_max == g_45;
        let f_e_0_90 = if c_0_90 && c_45_135 { e_0_90 } else { 1.0 };
        let f_e_45_135 = if c_0_90 && c_45_135 { e_45_135 } else { 1.0 };
        [
            if c_0_90 && c_g_0_90 { f_e_0_90 } else { 0.0 },
            if c_0_90 && !c_g_0_90 { f_e_0_90 } else { 0.0 },
            if c_45_135 && c_g_45_135 {
                f_e_45_135
            } else {
                0.0
            },
            if c_45_135 && !c_g_45_135 {
                f_e_45_135
            } else {
                0.0
            },
        ]
    }

    fn lti(&self, p: &[f32; 6], phase: usize) -> f32 {
        let selector = phase <= PHASES / 2;
        let sel = if selector { p[0] } else { p[3] };
        let a_min = p[1].min(p[2]).min(sel);
        let a_max = p[1].max(p[2]).max(sel);
        let sel = if selector { p[2] } else { p[5] };
        let b_min = p[3].min(p[4]).min(sel);
        let b_max = p[3].max(p[4]).max(sel);
        let a_cont = a_max - a_min;
        let b_cont = b_max - b_min;
        let cont_ratio = a_cont.max(b_cont) / (a_cont.min(b_cont) + self.eps);
        1.0 - saturate((cont_ratio - self.min_contrast_ratio) * self.ratio_norm)
    }

    fn poly6(&self, p: &[f32; 6], phase: usize) -> f32 {
        let phase = phase.min(PHASES - 1);
        let mut y = 0.0;
        let mut y_usm = 0.0;
        for i in 0..6 {
            y += COEF_SCALE[phase][i] * p[i];
            y_usm += COEF_USM[phase][i] * p[i];
        }
        let y_scale = 1.0 - saturate((y - self.sharp_start_y) * self.sharp_scale_y);
        let y_sharpness = y_scale * self.sharp_strength_scale + self.sharp_strength_min;
        y_usm *= y_sharpness;
        let limit = (y_scale * self.sharp_limit_scale + self.sharp_limit_min) * y;
        y_usm = y_usm.max(-limit).min(limit);
        y_usm *= self.lti(p, phase);
        y + y_usm
    }

    fn dir_filters(
        &self,
        p: &[[f32; 6]; 6],
        fx: f32,
        fy: f32,
        fx_int: usize,
        fy_int: usize,
        w: [f32; 4],
    ) -> f32 {
        let lerp = <f32 as Lerp>::lerp;
        let mut f = 0.0;
        if w[0] > 0.0 {
            let interp: [f32; 6] = std::array::from_fn(|i| lerp(p[i][2], p[i][3], fx));
            f += self.poly6(&interp, fy_int) * w[0];
        }
        if w[1] > 0.0 {
            let interp: [f32; 6] = std::array::from_fn(|i| lerp(p[2][i], p[3][i], fy));
            f += self.poly6(&interp, fx_int) * w[1];
        }
        if w[2] > 0.0 {
            let mut ph = 0.5 + 0.5 * (fx - fy);
            let mut t = [0.0f32; 7];
            t[1] = lerp(p[2][1], p[1][2], ph);
            t[3] = lerp(p[3][2], p[2][3], ph);
            t[5] = lerp(p[4][3], p[3][4], ph);
            ph -= 0.5;
            let pos = ph >= 0.0;
            let a = if pos { p[0][2] } else { p[2][0] };
            let b = if pos { p[1][3] } else { p[3][1] };
            let c = if pos { p[2][4] } else { p[4][2] };
            let d = if pos { p[3][5] } else { p[5][3] };
            t[0] = lerp(p[1][1], a, ph.abs());
            t[2] = lerp(p[2][2], b, ph.abs());
            t[4] = lerp(p[3][3], c, ph.abs());
            t[6] = lerp(p[4][4], d, ph.abs());
            let mut pp = fx + fy;
            let shift = if pp >= 1.0 {
                pp -= 1.0;
                1
            } else {
                0
            };
            let interp: [f32; 6] = std::array::from_fn(|i| t[i + shift]);
            f += self.poly6(&interp, (pp * 64.0) as usize) * w[2];
        }
        if w[3] > 0.0 {
            let mut ph = 0.5 * (fx + fy);
            let mut t = [0.0f32; 7];
            t[1] = lerp(p[3][1], p[4][2], ph);
            t[3] = lerp(p[2][2], p[3][3], ph);
            t[5] = lerp(p[1][3], p[2][4], ph);
            ph -= 0.5;
            let pos = ph >= 0.0;
            let a = if pos { p[5][2] } else { p[3][0] };
            let b = if pos { p[4][3] } else { p[2][1] };
            let c = if pos { p[3][4] } else { p[1][2] };
            let d = if pos { p[2][5] } else { p[0][3] };
            t[0] = lerp(p[4][1], a, ph.abs());
            t[2] = lerp(p[3][2], b, ph.abs());
            t[4] = lerp(p[2][3], c, ph.abs());
            t[6] = lerp(p[1][4], d, ph.abs());
            let mut pp = 1.0 + (fx - fy);
            let shift = if pp >= 1.0 {
                pp -= 1.0;
                1
            } else {
                0
            };
            let interp: [f32; 6] = std::array::from_fn(|i| t[i + shift]);
            f += self.poly6(&interp, (pp * 64.0) as usize) * w[3];
        }
        f
    }
}

fn filter_normal(p: &[[f32; 6]; 6], fx_int: usize, fy_int: usize) -> f32 {
    let cy = &COEF_SCALE[fy_int.min(PHASES - 1)];
    let cx = &COEF_SCALE[fx_int.min(PHASES - 1)];
    let mut h = 0.0;
    for j in 0..6 {
        let mut v = 0.0;
        for i in 0..6 {
            v += p[i][j] * cy[i];
        }
        h += v * cx[j];
    }
    h
}

/// Upscales by a factor in 1..=2 on each axis. `sharpness` in 0..=1 (NIS default 0.5).
pub(crate) fn nis(src: &Plane<Rgba>, out_w: usize, out_h: usize, sharpness: f32) -> Plane<Rgba> {
    let cfg = Config::new(sharpness);
    let luma = src.map(luma709);
    let edges = Plane::from_fn(src.w, src.h, |x, y| {
        let (x, y) = (x as isize, y as isize);
        let p: [[f32; 3]; 3] = std::array::from_fn(|i| {
            std::array::from_fn(|j| luma.clamped(x + j as isize - 1, y + i as isize - 1))
        });
        cfg.edge(&p)
    });
    let scale_x = src.w as f32 / out_w as f32;
    let scale_y = src.h as f32 / out_h as f32;
    Plane::from_fn(out_w, out_h, |dx, dy| {
        let src_x = (0.5 + dx as f32) * scale_x - 0.5;
        let src_y = (0.5 + dy as f32) * scale_y - 0.5;
        let (x0, y0) = (src_x.floor(), src_y.floor());
        let (fx, fy) = (src_x - x0, src_y - y0);
        let (fx_int, fy_int) = ((fx * PHASES as f32) as usize, (fy * PHASES as f32) as usize);
        let (x0, y0) = (x0 as isize, y0 as isize);

        let e = |i: isize, j: isize| edges.clamped(x0 + j, y0 + i);
        let h0 = <Rgba as Lerp>::lerp(e(0, 0), e(0, 1), fx);
        let h1 = <Rgba as Lerp>::lerp(e(1, 0), e(1, 1), fx);
        let w = <Rgba as Lerp>::lerp(h0, h1, fy);

        let p: [[f32; 6]; 6] = std::array::from_fn(|i| {
            std::array::from_fn(|j| luma.clamped(x0 + j as isize - 2, y0 + i as isize - 2))
        });
        let base = 1.0 - w[0] - w[1] - w[2] - w[3];
        let op_y = filter_normal(&p, fx_int, fy_int) * base
            + cfg.dir_filters(&p, fx, fy, fx_int, fy_int, w);

        let mut op = src.bilinear(src_x, src_y);
        let corr = op_y - luma709(op);
        for c in 0..3 {
            op[c] = saturate(op[c] + corr);
        }
        op
    })
}
