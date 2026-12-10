//! Interpreter for the subset of mpv user-shader hooks emitted by the Anime4K
//! and ACNet-GLSL generators: per-pass 3x3/1x1 convolutions written as
//! `mat4(...) * tex_texOff(vec2(dx, dy))` sums, CReLU/PReLU activations,
//! residual adds and a final 2x depth-to-space pass.

use crate::plane::{Plane, Rgba};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Act {
    Identity,
    Relu,
    NegRelu,
}

#[derive(Clone, Copy, Debug)]
struct Input {
    tex: usize,
    act: Act,
    dx: isize,
    dy: isize,
    /// `.x` swizzle: the scalar first component is broadcast against a `vec4` weight.
    scalar: bool,
}

#[derive(Clone, Debug)]
enum Weight {
    /// Column-major GLSL `mat4`.
    Mat([f32; 16]),
    Vec([f32; 4]),
}

#[derive(Clone, Debug)]
struct Conv {
    save: usize,
    bias: [f32; 4],
    terms: Vec<(Input, Weight)>,
    prelu: Option<[f32; 4]>,
    add_scalar: Option<usize>,
    add_main: Option<usize>,
}

#[derive(Clone, Debug)]
struct DepthToSpace {
    save: usize,
    src: usize,
    add_main: Option<usize>,
    clamp_luma: bool,
}

#[derive(Clone, Debug)]
enum Pass {
    Conv(Conv),
    DepthToSpace(DepthToSpace),
}

#[derive(Clone, Debug)]
pub(crate) struct Program {
    passes: Vec<Pass>,
    textures: usize,
    /// Receptive-field radius, used as the tile halo.
    pub halo: usize,
    pub scale: usize,
    #[cfg(feature = "wgpu")]
    graph: std::sync::OnceLock<crate::gpu::Graph>,
}

struct Macro {
    tex: String,
    act: Act,
}

fn parse_floats(s: &str) -> Result<Vec<f32>, String> {
    let open = s.find('(').ok_or("missing (")?;
    let close = s[open..].find(')').ok_or("missing )")? + open;
    s[open + 1..close]
        .split(',')
        .map(|v| v.trim().parse::<f32>().map_err(|e| format!("{v}: {e}")))
        .collect()
}

fn parse_weight(s: &str) -> Result<Weight, String> {
    let s = s.trim();
    let v = parse_floats(s)?;
    if s.starts_with("mat4(") && v.len() == 16 {
        Ok(Weight::Mat(v.try_into().unwrap()))
    } else if s.starts_with("vec4(") && v.len() == 4 {
        Ok(Weight::Vec(v.try_into().unwrap()))
    } else {
        Err(format!("bad weight: {s}"))
    }
}

fn vec4(s: &str) -> Result<[f32; 4], String> {
    let v = parse_floats(s.trim())?;
    v.try_into().map_err(|_| format!("expected vec4: {s}"))
}

/// `NAME_texOff(...)` / `NAME_tex(...)` -> `NAME`.
fn tex_name(s: &str) -> Option<&str> {
    let end = s.find("_texOff(").or_else(|| s.find("_tex("))?;
    let start = s[..end]
        .rfind(|c: char| !(c.is_alphanumeric() || c == '_'))
        .map_or(0, |i| i + 1);
    Some(&s[start..end])
}

fn offsets(s: &str) -> Result<(isize, isize), String> {
    let v = parse_floats(&s[s.find("vec2(").unwrap_or(0)..])?;
    if v.len() != 2 {
        return Err(format!("bad offset: {s}"));
    }
    Ok((v[0] as isize, v[1] as isize))
}

struct Parser {
    names: Vec<String>,
}

impl Parser {
    fn id(&mut self, name: &str) -> usize {
        if let Some(i) = self.names.iter().position(|n| n == name) {
            return i;
        }
        self.names.push(name.to_string());
        self.names.len() - 1
    }
}

impl Program {
    /// `input` is the hooked texture name (`MAIN` or `LUMA`), always texture 0.
    pub fn parse(src: &str, input: &str) -> Result<Self, String> {
        let mut parser = Parser {
            names: vec![input.to_string()],
        };
        let mut passes = Vec::new();
        let mut halo = 0usize;
        let mut scale = 1;
        for block in src.split("//!DESC").skip(1) {
            let mut hook = input.to_string();
            let mut save = None;
            let mut macros: Vec<(String, Macro)> = Vec::new();
            for line in block.lines() {
                let line = line.trim();
                if let Some(v) = line.strip_prefix("//!HOOK") {
                    hook = v.trim().to_string();
                } else if let Some(v) = line.strip_prefix("//!SAVE") {
                    save = Some(v.trim().to_string());
                } else if let Some(def) = line.strip_prefix("#define ") {
                    let name_end = def.find(['(', ' ']).ok_or("bad define")?;
                    let name = def[..name_end].to_string();
                    let body = &def[name_end..];
                    let tex = tex_name(body)
                        .ok_or_else(|| format!("bad define: {def}"))?
                        .to_string();
                    let act = if body.contains("max(-(") {
                        Act::NegRelu
                    } else if body.contains("max((") {
                        Act::Relu
                    } else {
                        Act::Identity
                    };
                    macros.push((name, Macro { tex, act }));
                }
            }
            if hook != input {
                return Err(format!("unsupported hook {hook}"));
            }
            let save = parser.id(save.as_deref().unwrap_or(input));
            let body_start = block.find("hook()").ok_or("missing hook()")?;
            let body = &block[body_start..];
            let body = &body
                [body.find('{').ok_or("missing {")? + 1..body.rfind('}').ok_or("missing }")?];

            if body.contains("fract(") {
                let name = tex_name(body).ok_or("depth-to-space without texture")?;
                let src = parser.id(name);
                let add_main = body
                    .contains("MAIN_tex(MAIN_pos)")
                    .then(|| parser.id("MAIN"));
                passes.push(Pass::DepthToSpace(DepthToSpace {
                    save,
                    src,
                    add_main,
                    clamp_luma: body.contains("clamp(c0"),
                }));
                scale = 2;
                continue;
            }
            if scale != 1 {
                return Err("convolution after depth-to-space".into());
            }

            let mut conv = Conv {
                save,
                bias: [0.0; 4],
                terms: Vec::new(),
                prelu: None,
                add_scalar: None,
                add_main: None,
            };
            let mut radius = 0isize;
            for stmt in body.split(';').map(str::trim).filter(|s| !s.is_empty()) {
                if let Some(rest) = stmt.strip_prefix("return") {
                    if rest.contains("MAIN_tex(MAIN_pos)") {
                        conv.add_main = Some(parser.id("MAIN"));
                    }
                } else if let Some(rest) = stmt.strip_prefix("result = max(result") {
                    let alpha = &rest[rest.find("+ vec4(").ok_or("bad prelu")? + 2..];
                    conv.prelu = Some(vec4(alpha)?);
                } else if let Some(rest) = stmt.strip_prefix("result = result +") {
                    conv.add_scalar = Some(parser.id(tex_name(rest).ok_or("bad residual")?));
                } else {
                    let expr = stmt
                        .strip_prefix("vec4 result =")
                        .or_else(|| stmt.strip_prefix("result +="))
                        .ok_or_else(|| format!("unsupported statement: {stmt}"))?
                        .trim();
                    let Some(split) = expr.find(") *") else {
                        let b = vec4(expr)?;
                        conv.bias.iter_mut().zip(b).for_each(|(a, b)| *a += b);
                        continue;
                    };
                    let weight = parse_weight(&expr[..=split])?;
                    let operand = expr[split + 3..].trim();
                    let input = if let Some(idx) =
                        operand.find('(').filter(|_| operand.starts_with("go_"))
                    {
                        let m = &macros
                            .iter()
                            .find(|(n, _)| *n == operand[..idx])
                            .ok_or("unknown macro")?
                            .1;
                        let (dx, dy) = offsets(operand)?;
                        Input {
                            tex: parser.id(&m.tex),
                            act: m.act,
                            dx,
                            dy,
                            scalar: false,
                        }
                    } else if operand.starts_with("g_") {
                        let m = &macros
                            .iter()
                            .find(|(n, _)| n == operand)
                            .ok_or("unknown macro")?
                            .1;
                        Input {
                            tex: parser.id(&m.tex),
                            act: m.act,
                            dx: 0,
                            dy: 0,
                            scalar: false,
                        }
                    } else {
                        let name =
                            tex_name(operand).ok_or_else(|| format!("bad operand: {operand}"))?;
                        let (dx, dy) = if operand.contains("_texOff(") {
                            offsets(operand)?
                        } else {
                            (0, 0)
                        };
                        Input {
                            tex: parser.id(name),
                            act: Act::Identity,
                            dx,
                            dy,
                            scalar: operand.ends_with(".x"),
                        }
                    };
                    if input.scalar != matches!(weight, Weight::Vec(_)) {
                        return Err(format!("weight/operand mismatch: {stmt}"));
                    }
                    radius = radius.max(input.dx.abs()).max(input.dy.abs());
                    conv.terms.push((input, weight));
                }
            }
            halo += radius as usize;
            passes.push(Pass::Conv(conv));
        }
        Ok(Program {
            passes,
            textures: parser.names.len(),
            halo,
            scale,
            #[cfg(feature = "wgpu")]
            graph: std::sync::OnceLock::new(),
        })
    }

    /// The same program as a GPU graph with 4-channel textures.
    #[cfg(feature = "wgpu")]
    pub fn graph(&self) -> &crate::gpu::Graph {
        use crate::gpu::{Graph, GraphAct, Post, ShuffleMode, Tap};
        self.graph.get_or_init(|| {
            let mut g = Graph::new(4);
            // Current GPU texture of each named texture; passes never write in place.
            let mut cur: Vec<Option<usize>> = vec![None; self.textures];
            cur[0] = Some(0);
            let id = |cur: &[Option<usize>], t: usize| cur[t].expect("texture used before written");
            for pass in &self.passes {
                match pass {
                    Pass::Conv(c) => {
                        let taps = c
                            .terms
                            .iter()
                            .map(|(inp, wt)| {
                                let (cin, weights) = match wt {
                                    // Column-major: out[o] += m[i * 4 + o] * in[i].
                                    Weight::Mat(m) => {
                                        (4, (0..16).map(|k| m[(k % 4) * 4 + k / 4]).collect())
                                    }
                                    Weight::Vec(v) => (1, v.to_vec()),
                                };
                                Tap {
                                    src: id(&cur, inp.tex),
                                    dx: inp.dx as i32,
                                    dy: inp.dy as i32,
                                    act: match inp.act {
                                        Act::Identity => GraphAct::Identity,
                                        Act::Relu => GraphAct::Relu,
                                        Act::NegRelu => GraphAct::NegRelu,
                                    },
                                    cin,
                                    weights,
                                }
                            })
                            .collect();
                        let post = c.prelu.map_or(Post::None, |a| Post::Prelu(a.to_vec()));
                        let add_scalar = c.add_scalar.map(|t| id(&cur, t));
                        let add_main = c.add_main.map(|t| id(&cur, t));
                        let dst =
                            g.conv(4, c.bias.to_vec(), taps, post, false, add_scalar, add_main);
                        cur[c.save] = Some(dst);
                    }
                    Pass::DepthToSpace(d) => {
                        let mode = if d.clamp_luma {
                            ShuffleMode::Clamp(0.0, 1.0)
                        } else if let Some(m) = d.add_main {
                            ShuffleMode::AddBilinear(id(&cur, m))
                        } else {
                            ShuffleMode::Broadcast
                        };
                        let dst = g.shuffle(id(&cur, d.src), mode, 4);
                        cur[d.save] = Some(dst);
                    }
                }
            }
            g.finish(id(&cur, 0))
        })
    }

    /// Runs the program on one (tile) image held in texture 0.
    pub fn run(&self, input: Plane<Rgba>) -> Plane<Rgba> {
        let (w, h) = (input.w, input.h);
        let mut tex: Vec<Option<Plane<Rgba>>> = vec![None; self.textures];
        tex[0] = Some(input);
        for pass in &self.passes {
            match pass {
                Pass::Conv(c) => {
                    let mut out = Plane::<Rgba>::new(w, h);
                    for y in 0..h {
                        for x in 0..w {
                            let mut r = c.bias;
                            for (inp, wt) in &c.terms {
                                let t = tex[inp.tex].as_ref().expect("texture used before written");
                                let v = t.clamped(x as isize + inp.dx, y as isize + inp.dy);
                                let v = match inp.act {
                                    Act::Identity => v,
                                    Act::Relu => v.map(|a| a.max(0.0)),
                                    Act::NegRelu => v.map(|a| (-a).max(0.0)),
                                };
                                match wt {
                                    Weight::Vec(k) => {
                                        for i in 0..4 {
                                            r[i] += k[i] * v[0];
                                        }
                                    }
                                    Weight::Mat(m) => {
                                        for col in 0..4 {
                                            let s = v[col];
                                            for row in 0..4 {
                                                r[row] += m[col * 4 + row] * s;
                                            }
                                        }
                                    }
                                }
                            }
                            if let Some(a) = c.prelu {
                                for i in 0..4 {
                                    r[i] = r[i].max(0.0) + a[i] * r[i].min(0.0);
                                }
                            }
                            if let Some(t) = c.add_scalar {
                                let s = tex[t].as_ref().unwrap().at(x, y)[0];
                                r.iter_mut().for_each(|v| *v += s);
                            }
                            if let Some(t) = c.add_main {
                                let m = tex[t].as_ref().unwrap().at(x, y);
                                for i in 0..4 {
                                    r[i] += m[i];
                                }
                            }
                            out.data[y * w + x] = r;
                        }
                    }
                    tex[c.save] = Some(out);
                }
                Pass::DepthToSpace(d) => {
                    let s = tex[d.src].as_ref().unwrap();
                    let main = d.add_main.map(|t| tex[t].as_ref().unwrap());
                    let mut out = Plane::<Rgba>::new(w * 2, h * 2);
                    for y in 0..h * 2 {
                        for x in 0..w * 2 {
                            let c0 = s.at(x / 2, y / 2)[(y & 1) * 2 + (x & 1)];
                            let px = if d.clamp_luma {
                                [c0.clamp(0.0, 1.0), 0.0, 0.0, 1.0]
                            } else if let Some(m) = main {
                                let m = m.bilinear(
                                    (x as f32 + 0.5) * 0.5 - 0.5,
                                    (y as f32 + 0.5) * 0.5 - 0.5,
                                );
                                [m[0] + c0, m[1] + c0, m[2] + c0, m[3]]
                            } else {
                                [c0, c0, c0, 1.0]
                            };
                            out.data[y * w * 2 + x] = px;
                        }
                    }
                    tex[d.save] = Some(out);
                }
            }
        }
        tex.swap_remove(0).unwrap()
    }
}
