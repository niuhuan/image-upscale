//! ACNet F8B4 (MIT, TianZer ACNetGLSL), interpreted from the upstream GLSL; runs on luma.

use std::sync::OnceLock;

use crate::mpvhook::Program;
use crate::plane::{Plane, Rgba};
use crate::{Device, Error};

const TILE: usize = 160;

fn program() -> &'static Program {
    static P: OnceLock<Program> = OnceLock::new();
    P.get_or_init(|| {
        Program::parse(include_str!("../models/src/acnet_f8b4.glsl"), "LUMA")
            .expect("embedded ACNet shader must parse")
    })
}

pub(crate) fn upscale_2x(dev: &Device, src: &Plane<Rgba>) -> Result<Plane<Rgba>, Error> {
    let p = program();
    crate::luma::upscale_2x(src, |y| {
        let y4 = y.map(|v| [v, 0.0, 0.0, 1.0]);
        #[cfg(feature = "wgpu")]
        if let Some(g) = dev.gpu() {
            return Ok(g.run_rgba(p.graph(), p.halo, &y4)?.map(|v| v[0]));
        }
        let _ = dev;
        Ok(crate::tile::run(&y4, p.scale, TILE, p.halo, |t| p.run(t)).map(|v| v[0]))
    })
}
