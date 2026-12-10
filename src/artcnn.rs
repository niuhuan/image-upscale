//! ArtCNN C-series 2x luma models (MIT, João Chrisóstomo). Weights are converted
//! from the upstream ONNX by `scripts/convert_models.py`.
//!
//! Graph: conv0 (1->F), conv1..4 (F->F, ReLU), conv5 (F->F), add conv0,
//! conv6 (F->4), DepthToSpace(2, DCR), clip.

use std::sync::OnceLock;

use crate::plane::{Plane, Rgba};
use crate::{Device, Error};

/// Which ArtCNN C-series weights to use.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ArtCnnModel {
    /// C4F16: 16 filters, fastest.
    C4F16,
    /// C4F32: 32 filters, ~4x the work of C4F16.
    C4F32,
}

const TILE: usize = 128;

struct Conv {
    cout: usize,
    cin: usize,
    weights: Vec<f32>,
    bias: Vec<f32>,
}

struct Net {
    convs: Vec<Conv>,
    clip: (f32, f32),
}

fn parse(bytes: &[u8]) -> Result<Net, String> {
    let mut pos = 0;
    let u32_at = |pos: &mut usize| -> Result<u32, String> {
        let b = bytes.get(*pos..*pos + 4).ok_or("truncated")?;
        *pos += 4;
        Ok(u32::from_le_bytes(b.try_into().unwrap()))
    };
    if bytes.get(..4) != Some(b"ACNN") {
        return Err("bad magic".into());
    }
    pos += 4;
    let version = u32_at(&mut pos)?;
    let count = u32_at(&mut pos)? as usize;
    let lo = f32::from_bits(u32_at(&mut pos)?);
    let hi = f32::from_bits(u32_at(&mut pos)?);
    if version != 1 || count != 7 {
        return Err(format!("unsupported version {version} / {count} convs"));
    }
    let floats = |pos: &mut usize, n: usize| -> Result<Vec<f32>, String> {
        let b = bytes.get(*pos..*pos + n * 4).ok_or("truncated")?;
        *pos += n * 4;
        Ok(b.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    };
    let mut convs = Vec::with_capacity(count);
    for _ in 0..count {
        let cout = u32_at(&mut pos)? as usize;
        let cin = u32_at(&mut pos)? as usize;
        let weights = floats(&mut pos, cout * cin * 9)?;
        let bias = floats(&mut pos, cout)?;
        convs.push(Conv {
            cout,
            cin,
            weights,
            bias,
        });
    }
    Ok(Net {
        convs,
        clip: (lo, hi),
    })
}

fn net(model: ArtCnnModel) -> &'static Net {
    static C4F16: OnceLock<Net> = OnceLock::new();
    static C4F32: OnceLock<Net> = OnceLock::new();
    let (cell, bytes): (_, &[u8]) = match model {
        ArtCnnModel::C4F16 => (&C4F16, include_bytes!("../models/artcnn_c4f16.bin")),
        ArtCnnModel::C4F32 => (&C4F32, include_bytes!("../models/artcnn_c4f32.bin")),
    };
    cell.get_or_init(|| parse(bytes).expect("embedded ArtCNN weights must parse"))
}

/// 3x3 convolution with zero padding (ONNX `SAME_UPPER`), planar channels.
fn conv3x3(conv: &Conv, input: &[Vec<f32>], w: usize, h: usize, relu: bool) -> Vec<Vec<f32>> {
    debug_assert_eq!(input.len(), conv.cin);
    let mut out = Vec::with_capacity(conv.cout);
    for o in 0..conv.cout {
        let mut acc = vec![conv.bias[o]; w * h];
        for (i, plane) in input.iter().enumerate() {
            let k = &conv.weights[(o * conv.cin + i) * 9..][..9];
            for ky in 0..3 {
                for kx in 0..3 {
                    let wt = k[ky * 3 + kx];
                    // Output x range whose source x + kx - 1 stays inside the tile.
                    let x_lo = if kx == 0 { 1 } else { 0 };
                    let x_hi = if kx == 2 { w - 1 } else { w };
                    for y in 0..h {
                        let sy = y as isize + ky as isize - 1;
                        if sy < 0 || sy >= h as isize {
                            continue;
                        }
                        let src = &plane[sy as usize * w..][..w];
                        let dst = &mut acc[y * w..][..w];
                        let src = &src[x_lo + kx - 1..x_hi + kx - 1];
                        for (d, s) in dst[x_lo..x_hi].iter_mut().zip(src) {
                            *d += wt * s;
                        }
                    }
                }
            }
        }
        if relu {
            acc.iter_mut().for_each(|v| *v = v.max(0.0));
        }
        out.push(acc);
    }
    out
}

fn run_tile(net: &Net, y: Plane<f32>) -> Plane<f32> {
    let (w, h) = (y.w, y.h);
    let c = &net.convs;
    let x0 = conv3x3(&c[0], &[y.data], w, h, false);
    let mut x = conv3x3(&c[1], &x0, w, h, true);
    for conv in &c[2..5] {
        x = conv3x3(conv, &x, w, h, true);
    }
    let mut x = conv3x3(&c[5], &x, w, h, false);
    for (a, b) in x.iter_mut().zip(&x0) {
        a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
    }
    let sub = conv3x3(&c[6], &x, w, h, false);
    let (lo, hi) = net.clip;
    let mut out = Plane::new(w * 2, h * 2);
    for yy in 0..h * 2 {
        for xx in 0..w * 2 {
            let v = sub[(yy & 1) * 2 + (xx & 1)][(yy / 2) * w + xx / 2];
            out.data[yy * w * 2 + xx] = v.clamp(lo, hi);
        }
    }
    out
}

#[cfg(feature = "wgpu")]
fn graph(model: ArtCnnModel) -> &'static crate::gpu::Graph {
    use crate::gpu::{Graph, Post, ShuffleMode, Tap};
    static C4F16: OnceLock<Graph> = OnceLock::new();
    static C4F32: OnceLock<Graph> = OnceLock::new();
    let cell = match model {
        ArtCnnModel::C4F16 => &C4F16,
        ArtCnnModel::C4F32 => &C4F32,
    };
    cell.get_or_init(|| {
        let net = net(model);
        let c = &net.convs;
        let mut g = Graph::new(1);
        let conv = |g: &mut Graph, conv: &Conv, src: usize, post: Post, add: Option<usize>| {
            // `[o][i][ky][kx]` -> one tap per kernel offset with `[o][i]` weights.
            let taps = (0..9)
                .map(|k| {
                    let w = (0..conv.cout * conv.cin)
                        .map(|oi| conv.weights[oi * 9 + k])
                        .collect();
                    Tap::new(src, k as i32 % 3 - 1, k as i32 / 3 - 1, conv.cin, w)
                })
                .collect();
            g.conv(conv.cout, conv.bias.clone(), taps, post, true, None, add)
        };
        let x0 = conv(&mut g, &c[0], 0, Post::None, None);
        let mut x = conv(&mut g, &c[1], x0, Post::Relu, None);
        for cv in &c[2..5] {
            x = conv(&mut g, cv, x, Post::Relu, None);
        }
        let x = conv(&mut g, &c[5], x, Post::None, Some(x0));
        let sub = conv(&mut g, &c[6], x, Post::None, None);
        let (lo, hi) = net.clip;
        let out = g.shuffle(sub, ShuffleMode::Clamp(lo, hi), 1);
        g.finish(out)
    })
}

pub(crate) fn upscale_2x(
    dev: &Device,
    src: &Plane<Rgba>,
    model: ArtCnnModel,
) -> Result<Plane<Rgba>, Error> {
    crate::luma::upscale_2x(src, |y| {
        #[cfg(feature = "wgpu")]
        if let Some(g) = dev.gpu() {
            return g.run_luma(graph(model), 8, y);
        }
        let _ = dev;
        let net = net(model);
        Ok(crate::tile::run(y, 2, TILE, 8, |t| run_tile(net, t)))
    })
}
