//! CuNNy (funnyplanter): small 3x3 convolutional networks with a 2x pixel shuffle.

use std::sync::OnceLock;

/// Pixels of source context each output pixel depends on (for tiling).
pub const CUNNY_RADIUS: usize = 6;

/// Bundled CuNNy variants, from fastest to slowest.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CunnyModel {
    /// `CuNNy-veryfast-SOFT`: 8 channels, softer output.
    VeryFastSoft,
    /// `CuNNy-fast-SOFT`: 12 channels, softer output.
    FastSoft,
    /// `CuNNy-fast-DS`: 12 channels, trained with denoise + sharpen.
    FastDs,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Act {
    Identity,
    Clamp01,
    Relu,
}

struct Layer {
    cin: usize,
    cout: usize,
    /// `[tap][cin][cout]`, tap = dy * 3 + dx.
    weights: Vec<f32>,
    bias: Vec<f32>,
    act: Act,
}

struct Net {
    layers: Vec<Layer>,
}

fn net(model: CunnyModel) -> &'static Net {
    static VERYFAST_SOFT: OnceLock<Net> = OnceLock::new();
    static FAST_SOFT: OnceLock<Net> = OnceLock::new();
    static FAST_DS: OnceLock<Net> = OnceLock::new();
    let (cell, src) = match model {
        CunnyModel::VeryFastSoft => (
            &VERYFAST_SOFT,
            include_str!("../upstream/CuNNy-veryfast-SOFT.glsl"),
        ),
        CunnyModel::FastSoft => (&FAST_SOFT, include_str!("../upstream/CuNNy-fast-SOFT.glsl")),
        CunnyModel::FastDs => (&FAST_DS, include_str!("../upstream/CuNNy-fast-DS.glsl")),
    };
    cell.get_or_init(|| {
        parse(src).unwrap_or_else(|e| panic!("embedded CuNNy shader must parse: {e}"))
    })
}

fn numbers(s: &str) -> Result<Vec<f32>, String> {
    s.split(',')
        .map(|t| {
            t.trim()
                .parse::<f32>()
                .map_err(|e| format!("bad number {t:?}: {e}"))
        })
        .collect()
}

fn parse(src: &str) -> Result<Net, String> {
    let mut layers = Vec::new();
    for pass in src.split("//!DESC ").skip(1) {
        let name = pass.lines().next().unwrap_or_default().trim();
        let groups = pass.lines().filter(|l| l.starts_with("#define l")).count();
        let scalar_in = pass.contains("shared F G[");
        let cin = if scalar_in { 1 } else { groups * 4 };
        let regs = pass
            .lines()
            .map(str::trim)
            .find_map(|l| l.strip_prefix("V4 r0"))
            .map(|rest| 1 + rest.matches(", r").count())
            .ok_or_else(|| format!("{name}: no output registers"))?;
        let cout = regs * 4;
        let mut weights = vec![0.0f32; 9 * cin * cout];
        let mut bias = vec![0.0f32; cout];
        let mut act = Act::Identity;

        for line in pass.lines().map(str::trim) {
            let Some(rest) = line.strip_prefix('r') else {
                continue;
            };
            let digits = rest.chars().take_while(char::is_ascii_digit).count();
            let Ok(reg) = rest[..digits].parse::<usize>() else {
                continue;
            };
            let stmt = rest[digits..].trim_start();
            if let Some(expr) = stmt.strip_prefix("+=") {
                let expr = expr.trim();
                let (is_mat, args_start) = if let Some(e) = expr.strip_prefix("M4(") {
                    (true, e)
                } else if let Some(e) = expr.strip_prefix("V4(") {
                    (false, e)
                } else {
                    return Err(format!("{name}: unexpected term {line:?}"));
                };
                let close = args_start
                    .find(')')
                    .ok_or_else(|| format!("{name}: unclosed {line:?}"))?;
                let vals = numbers(&args_start[..close])?;
                let tail = args_start[close + 1..].trim().trim_end_matches(';').trim();
                if tail.is_empty() {
                    if is_mat || vals.len() != 4 {
                        return Err(format!("{name}: bad bias {line:?}"));
                    }
                    bias[reg * 4..reg * 4 + 4].copy_from_slice(&vals);
                    continue;
                }
                let sample = tail
                    .strip_prefix("* s")
                    .ok_or_else(|| format!("{name}: unexpected operand {line:?}"))?;
                let idx: Vec<usize> = sample
                    .split('_')
                    .map(|t| {
                        t.parse::<usize>()
                            .map_err(|e| format!("{name}: bad sample {line:?}: {e}"))
                    })
                    .collect::<Result<_, _>>()?;
                let [g, i, j] = idx[..] else {
                    return Err(format!("{name}: bad sample {line:?}"));
                };
                let tap = i * 3 + j;
                if is_mat {
                    if scalar_in || vals.len() != 16 {
                        return Err(format!("{name}: bad matrix {line:?}"));
                    }
                    // GLSL mat4 is column-major: out[r] += m[c * 4 + r] * in[c].
                    for c in 0..4 {
                        for r in 0..4 {
                            weights[(tap * cin + g * 4 + c) * cout + reg * 4 + r] +=
                                vals[c * 4 + r];
                        }
                    }
                } else {
                    if !scalar_in || vals.len() != 4 || g != 0 {
                        return Err(format!("{name}: bad vector term {line:?}"));
                    }
                    for r in 0..4 {
                        weights[tap * cout + reg * 4 + r] += vals[r];
                    }
                }
            } else if let Some(expr) = stmt.strip_prefix('=') {
                let expr = expr.trim();
                if expr.starts_with("clamp(") {
                    act = Act::Clamp01;
                } else if expr.starts_with("max(") {
                    act = Act::Relu;
                }
            }
        }
        let is_out = pass.contains("LUMA_tex(");
        if is_out != name.ends_with("-out-shuffle") || (is_out && cout != 4) {
            return Err(format!("{name}: unexpected output pass layout"));
        }
        let prev = layers.last().map_or(cin, |l: &Layer| l.cout);
        if prev != cin {
            return Err(format!(
                "{name}: expects {cin} inputs, previous pass has {prev}"
            ));
        }
        layers.push(Layer {
            cin,
            cout,
            weights,
            bias,
            act,
        });
    }
    match (layers.first(), layers.last()) {
        (Some(f), Some(l)) if f.cin == 1 && l.cout == 4 => Ok(Net { layers }),
        _ => Err("shader has no in/out-shuffle passes".into()),
    }
}

/// Activation applied after a CuNNy layer's bias.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CunnyActivation {
    Identity,
    Clamp01,
    Relu,
}

/// One 3x3 convolution of a CuNNy network, for running it on another backend
/// (e.g. a GPU). Padding is clamp-to-edge; after the last layer the 4 outputs
/// are pixel-shuffled in the order (0,0), (1,0), (0,1), (1,1) and added to a
/// bilinear 2x upsample of the input luma.
#[derive(Clone, Copy, Debug)]
pub struct CunnyLayer {
    pub cin: usize,
    pub cout: usize,
    /// `[tap][cin][cout]`, tap = dy * 3 + dx, offsets `-1..=1`.
    pub weights: &'static [f32],
    pub bias: &'static [f32],
    pub activation: CunnyActivation,
}

/// The layers of a bundled CuNNy model, first to last.
pub fn cunny_layers(model: CunnyModel) -> Vec<CunnyLayer> {
    net(model)
        .layers
        .iter()
        .map(|l| CunnyLayer {
            cin: l.cin,
            cout: l.cout,
            weights: &l.weights,
            bias: &l.bias,
            activation: match l.act {
                Act::Identity => CunnyActivation::Identity,
                Act::Clamp01 => CunnyActivation::Clamp01,
                Act::Relu => CunnyActivation::Relu,
            },
        })
        .collect()
}

/// One 3x3 conv with clamp-to-edge padding over an HWC feature map.
fn conv(layer: &Layer, input: &[f32], w: usize, h: usize) -> Vec<f32> {
    let (cin, cout) = (layer.cin, layer.cout);
    let mut out = vec![0.0f32; w * h * cout];
    let mut acc = vec![0.0f32; cout];
    for y in 0..h {
        for x in 0..w {
            acc.copy_from_slice(&layer.bias);
            for dy in 0..3 {
                let sy = (y + dy).saturating_sub(1).min(h - 1);
                for dx in 0..3 {
                    let sx = (x + dx).saturating_sub(1).min(w - 1);
                    let px = &input[(sy * w + sx) * cin..][..cin];
                    let tap = &layer.weights[(dy * 3 + dx) * cin * cout..][..cin * cout];
                    for (v, wrow) in px.iter().zip(tap.chunks_exact(cout)) {
                        for (a, wt) in acc.iter_mut().zip(wrow) {
                            *a += v * wt;
                        }
                    }
                }
            }
            let dst = &mut out[(y * w + x) * cout..][..cout];
            for (d, &a) in dst.iter_mut().zip(&acc) {
                *d = match layer.act {
                    Act::Identity => a,
                    Act::Clamp01 => a.clamp(0.0, 1.0),
                    Act::Relu => a.max(0.0),
                };
            }
        }
    }
    out
}

/// Upscales a luma plane by 2x with CuNNy.
///
/// The network predicts a residual over bilinear upsampling, as in mpv.
/// Output is not clamped.
///
/// # Panics
/// If `w` or `h` is zero or `luma.len() != w * h`.
pub fn cunny_luma_2x(luma: &[f32], w: usize, h: usize, model: CunnyModel) -> Vec<f32> {
    crate::check(luma, w, h);
    let net = net(model);
    let mut feat = luma.to_vec();
    for layer in &net.layers {
        feat = conv(layer, &feat, w, h);
    }
    let ow = w * 2;
    let mut out = vec![0.0f32; ow * h * 2];
    for y in 0..h {
        for x in 0..w {
            let r = &feat[(y * w + x) * 4..][..4];
            for (k, (dx, dy)) in [(0, 0), (1, 0), (0, 1), (1, 1)].into_iter().enumerate() {
                let (ox, oy) = (x * 2 + dx, y * 2 + dy);
                let base = crate::bilinear(
                    luma,
                    w,
                    h,
                    (ox as f32 + 0.5) * 0.5 - 0.5,
                    (oy as f32 + 0.5) * 0.5 - 0.5,
                );
                out[oy * ow + ox] = r[k] + base;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_models_parse() {
        for (m, ch) in [
            (CunnyModel::VeryFastSoft, 8),
            (CunnyModel::FastSoft, 12),
            (CunnyModel::FastDs, 12),
        ] {
            let n = net(m);
            assert_eq!(n.layers.len(), 4, "{m:?}");
            assert_eq!(n.layers[0].cin, 1);
            assert_eq!(n.layers[0].cout, ch);
            assert_eq!(n.layers.last().unwrap().cout, 4);
            assert!(n.layers.iter().all(|l| l.weights.iter().any(|&v| v != 0.0)));
        }
    }

    #[test]
    fn flat_input_stays_close_to_flat() {
        let (w, h) = (9, 7);
        let src = vec![0.5f32; w * h];
        for m in [
            CunnyModel::VeryFastSoft,
            CunnyModel::FastSoft,
            CunnyModel::FastDs,
        ] {
            let out = cunny_luma_2x(&src, w, h, m);
            assert_eq!(out.len(), w * h * 4);
            let max_dev = out.iter().map(|v| (v - 0.5).abs()).fold(0.0f32, f32::max);
            assert!(max_dev < 0.05, "{m:?}: {max_dev}");
        }
    }
}
