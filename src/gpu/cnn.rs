//! Executes a [`Graph`] tile by tile. All textures of a tile live in one
//! `arena` buffer, channel-planar; texture offsets are stored in units of one
//! tile plane (`w * h` floats) so the uploaded tap table is tile-independent.

use std::sync::Arc;

use super::graph::{Act, Graph, Pass, Post, ShuffleMode};
use super::{Context, Layout, dispatch, groups8, u32_bytes};
use crate::Error;
use crate::device::GpuError;
use crate::plane::{Plane, Rgba};

const NONE: u32 = u32::MAX;
const SHADER: &str = include_str!("shaders/conv.wgsl");

/// Uploaded weights of one graph plus per-pass uniform templates.
pub(crate) struct Weights {
    params: wgpu::Buffer,
    taps: wgpu::Buffer,
    /// Plane units per tile pixel over all textures.
    total_units: usize,
    out_units: usize,
    out_channels: usize,
    passes: Vec<PassDesc>,
}

struct PassDesc {
    shuffle: bool,
    /// Matches `Cfg` in `conv.wgsl`; slots 0 and 1 take the tile size.
    cfg: [u32; 12],
}

fn build(ctx: &Context, g: &Graph) -> Result<Weights, Error> {
    let mut units = Vec::with_capacity(g.textures.len());
    let mut total = 0;
    for t in &g.textures {
        units.push(total);
        total += t.channels * t.scale * t.scale;
    }
    let unit = |t: usize| units[t] as u32;
    let mut params: Vec<f32> = Vec::new();
    let mut taps: Vec<u32> = Vec::new();
    let mut passes = Vec::new();
    for pass in &g.passes {
        match pass {
            Pass::Conv(c) => {
                let bias = params.len() as u32;
                params.extend(&c.bias);
                let (post, alpha) = match &c.post {
                    Post::None => (0, 0),
                    Post::Relu => (1, 0),
                    Post::Clamp01 => (2, 0),
                    Post::Prelu(a) => {
                        let off = params.len() as u32;
                        params.extend(a);
                        (3, off)
                    }
                };
                let tap_start = (taps.len() / 8) as u32;
                for t in &c.taps {
                    let w = params.len() as u32;
                    params.extend(&t.weights);
                    let act = match t.act {
                        Act::Identity => 0,
                        Act::Relu => 1,
                        Act::NegRelu => 2,
                    };
                    taps.extend([
                        unit(t.src),
                        t.cin as u32,
                        t.dx as u32,
                        t.dy as u32,
                        act,
                        w,
                        0,
                        0,
                    ]);
                }
                passes.push(PassDesc {
                    shuffle: false,
                    cfg: [
                        0,
                        0,
                        c.cout as u32,
                        unit(c.dst),
                        tap_start,
                        c.taps.len() as u32,
                        bias,
                        post,
                        alpha,
                        c.add_scalar.map_or(NONE, unit),
                        c.add_tex.map_or(NONE, unit),
                        c.zero_pad as u32,
                    ],
                });
            }
            Pass::Shuffle(s) => {
                let lohi = params.len() as u32;
                let (mode, lo, hi, base) = match s.mode {
                    ShuffleMode::Broadcast => (0, 0.0, 0.0, None),
                    ShuffleMode::Clamp(lo, hi) => (1, lo, hi, None),
                    ShuffleMode::AddBilinear(t) => (2, 0.0, 0.0, Some(t)),
                };
                params.extend([lo, hi]);
                passes.push(PassDesc {
                    shuffle: true,
                    cfg: [
                        0,
                        0,
                        g.textures[s.dst].channels as u32,
                        unit(s.dst),
                        unit(s.src),
                        0,
                        lohi,
                        mode,
                        base.map_or(0, |t| g.textures[t].channels as u32),
                        0,
                        base.map_or(NONE, unit),
                        0,
                    ],
                });
            }
        }
    }
    let out = &g.textures[g.output];
    Ok(Weights {
        params: ctx.upload(&params)?,
        taps: ctx.upload_bytes(&u32_bytes(&taps), wgpu::BufferUsages::STORAGE)?,
        total_units: total,
        out_units: units[g.output],
        out_channels: out.channels,
        passes,
    })
}

impl Context {
    fn weights(&self, graph: &'static Graph) -> Result<Arc<Weights>, Error> {
        let key = graph as *const Graph as usize;
        if let Some(w) = self
            .graphs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
        {
            return Ok(w.clone());
        }
        let w = Arc::new(self.scoped(|| build(self, graph))?);
        self.graphs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, w.clone());
        Ok(w)
    }

    /// Runs `graph` over `src` in tiles extended by `halo`; returns the output
    /// texture channel-planar for each tile.
    fn run_graph<T: Copy + Default>(
        &self,
        graph: &'static Graph,
        halo: usize,
        src: &Plane<T>,
        to_chw: impl Fn(&Plane<T>) -> Vec<f32>,
        from_chw: impl Fn(Vec<f32>, usize, usize) -> Plane<T>,
    ) -> Result<Plane<T>, Error> {
        let scale = graph.scale();
        let weights = self.weights(graph)?;
        let conv = self.pipeline(Layout::Conv, "conv", "conv", || SHADER.into())?;
        let shuffle = self.pipeline(Layout::Conv, "conv", "shuffle", || SHADER.into())?;
        let bytes_per_px = weights.total_units as u64 * 4;
        let side = ((self.budget() / bytes_per_px) as f64).sqrt() as usize;
        let tile = side.saturating_sub(2 * halo).min(1024);
        if tile < 16 {
            return Err(Error::Gpu(GpuError::TooLarge));
        }
        let ext_w = (tile + 2 * halo).min(src.w);
        let ext_h = (tile + 2 * halo).min(src.h);
        self.scoped(|| {
            let arena = self.scratch(ext_w * ext_h * weights.total_units)?;
            let uniforms = weights
                .passes
                .iter()
                .map(|_| self.upload_bytes(&[0; 48], wgpu::BufferUsages::UNIFORM))
                .collect::<Result<Vec<_>, _>>()?;
            let binds: Vec<_> = uniforms
                .iter()
                .map(|u| self.bind(Layout::Conv, [&arena, &weights.params, &weights.taps, u]))
                .collect();
            crate::tile::try_run(src, scale, tile, halo, |t| {
                let (w, h) = (t.w, t.h);
                let plane = w * h;
                self.queue
                    .write_buffer(&arena, 0, &super::f32_bytes(&to_chw(&t)));
                let mut enc = self.encoder();
                for ((p, u), b) in weights.passes.iter().zip(&uniforms).zip(&binds) {
                    let mut cfg = p.cfg;
                    cfg[0] = w as u32;
                    cfg[1] = h as u32;
                    self.queue.write_buffer(u, 0, &u32_bytes(&cfg));
                    if p.shuffle {
                        dispatch(&mut enc, &shuffle, b, (groups8(2 * w), groups8(2 * h), 1));
                    } else {
                        dispatch(&mut enc, &conv, b, (groups8(w), groups8(h), cfg[2]));
                    }
                }
                let n = weights.out_channels * plane * scale * scale;
                let out = self.finish_read(enc, &arena, weights.out_units * plane, n)?;
                Ok(from_chw(out, w * scale, h * scale))
            })
        })
    }

    pub(crate) fn run_rgba(
        &self,
        graph: &'static Graph,
        halo: usize,
        src: &Plane<Rgba>,
    ) -> Result<Plane<Rgba>, Error> {
        assert_eq!(graph.textures[0].channels, 4);
        assert_eq!(graph.textures[graph.output].channels, 4);
        self.run_graph(
            graph,
            halo,
            src,
            |t| {
                (0..4)
                    .flat_map(|c| t.data.iter().map(move |p| p[c]))
                    .collect()
            },
            |v, w, h| {
                let n = w * h;
                Plane {
                    w,
                    h,
                    data: (0..n)
                        .map(|i| [v[i], v[n + i], v[2 * n + i], v[3 * n + i]])
                        .collect(),
                }
            },
        )
    }

    pub(crate) fn run_luma(
        &self,
        graph: &'static Graph,
        halo: usize,
        src: &Plane<f32>,
    ) -> Result<Plane<f32>, Error> {
        assert_eq!(graph.textures[0].channels, 1);
        assert_eq!(graph.textures[graph.output].channels, 1);
        self.run_graph(
            graph,
            halo,
            src,
            |t| t.data.clone(),
            |v, w, h| Plane { w, h, data: v },
        )
    }
}
