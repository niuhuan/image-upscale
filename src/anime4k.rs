//! Anime4K v3.2/v4 CNN shaders (MIT, bloc97), interpreted from the upstream GLSL.

use std::sync::OnceLock;

use crate::mpvhook::Program;
use crate::plane::{Plane, Rgba};
use crate::{Device, Error};

/// Which Anime4K shader chain to run for each 2x step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Anime4kModel {
    /// `Anime4K_Upscale_CNN_x2_S`: fastest.
    UpscaleS,
    /// `Anime4K_Upscale_CNN_x2_M`: better lines, ~3x the work of S.
    UpscaleM,
    /// `Anime4K_Restore_CNN_S` before the first `Upscale_CNN_x2_S` (similar to mpv preset "Mode A (Fast)").
    RestoreUpscaleS,
}

const TILE: usize = 160;

fn program(src: &'static str, cell: &'static OnceLock<Program>) -> &'static Program {
    cell.get_or_init(|| Program::parse(src, "MAIN").expect("embedded Anime4K shader must parse"))
}

fn upscale_s() -> &'static Program {
    static P: OnceLock<Program> = OnceLock::new();
    program(
        include_str!("../models/src/Anime4K_Upscale_CNN_x2_S.glsl"),
        &P,
    )
}

fn upscale_m() -> &'static Program {
    static P: OnceLock<Program> = OnceLock::new();
    program(
        include_str!("../models/src/Anime4K_Upscale_CNN_x2_M.glsl"),
        &P,
    )
}

fn restore_s() -> &'static Program {
    static P: OnceLock<Program> = OnceLock::new();
    program(include_str!("../models/src/Anime4K_Restore_CNN_S.glsl"), &P)
}

fn apply(dev: &Device, p: &'static Program, src: &Plane<Rgba>) -> Result<Plane<Rgba>, Error> {
    #[cfg(feature = "wgpu")]
    let out = match dev.gpu() {
        Some(g) => g.run_rgba(p.graph(), p.halo, src)?,
        None => crate::tile::run(src, p.scale, TILE, p.halo, |t| p.run(t)),
    };
    #[cfg(not(feature = "wgpu"))]
    let out = {
        let _ = dev;
        crate::tile::run(src, p.scale, TILE, p.halo, |t| p.run(t))
    };
    Ok(out.map(|c| c.map(|v| v.clamp(0.0, 1.0))))
}

/// One 2x step. `first` marks the first step of a chain (restore runs only once).
pub(crate) fn upscale_2x(
    dev: &Device,
    src: &Plane<Rgba>,
    model: Anime4kModel,
    first: bool,
) -> Result<Plane<Rgba>, Error> {
    match model {
        Anime4kModel::UpscaleS => apply(dev, upscale_s(), src),
        Anime4kModel::UpscaleM => apply(dev, upscale_m(), src),
        Anime4kModel::RestoreUpscaleS if first => {
            apply(dev, upscale_s(), &apply(dev, restore_s(), src)?)
        }
        Anime4kModel::RestoreUpscaleS => apply(dev, upscale_s(), src),
    }
}
