//! Anime4K v3.2/v4 CNN shaders (MIT, bloc97), interpreted from the upstream GLSL.

use std::sync::OnceLock;

use crate::mpvhook::Program;
use crate::plane::{Plane, Rgba};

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

fn apply(p: &Program, src: &Plane<Rgba>) -> Plane<Rgba> {
    let out = crate::tile::run(src, p.scale, TILE, p.halo, |t| p.run(t));
    out.map(|c| c.map(|v| v.clamp(0.0, 1.0)))
}

/// One 2x step. `first` marks the first step of a chain (restore runs only once).
pub(crate) fn upscale_2x(src: &Plane<Rgba>, model: Anime4kModel, first: bool) -> Plane<Rgba> {
    match model {
        Anime4kModel::UpscaleS => apply(upscale_s(), src),
        Anime4kModel::UpscaleM => apply(upscale_m(), src),
        Anime4kModel::RestoreUpscaleS if first => apply(upscale_s(), &apply(restore_s(), src)),
        Anime4kModel::RestoreUpscaleS => apply(upscale_s(), src),
    }
}
