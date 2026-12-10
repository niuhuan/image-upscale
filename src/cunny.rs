use crate::plane::{Plane, Rgba};
use crate::{Device, Error};
use image_upscale_lgpl::{CUNNY_RADIUS, CunnyModel, cunny_luma_2x};

const TILE: usize = 128;

#[cfg(feature = "wgpu")]
fn graph(model: CunnyModel) -> &'static crate::gpu::Graph {
    use crate::gpu::{Graph, Post, ShuffleMode, Tap};
    use image_upscale_lgpl::{CunnyActivation, cunny_layers};
    use std::sync::OnceLock;
    static GRAPHS: [OnceLock<Graph>; 3] = [OnceLock::new(), OnceLock::new(), OnceLock::new()];
    let idx = match model {
        CunnyModel::VeryFastSoft => 0,
        CunnyModel::FastSoft => 1,
        CunnyModel::FastDs => 2,
        _ => unreachable!("every CuNNy model has a graph slot"),
    };
    GRAPHS[idx].get_or_init(|| {
        let mut g = Graph::new(1);
        let mut x = 0;
        for layer in cunny_layers(model) {
            let (cin, cout) = (layer.cin, layer.cout);
            // `[tap][cin][cout]` -> per-tap `[cout][cin]`; clamp-to-edge padding.
            let taps = (0..9)
                .map(|tap| {
                    let w = (0..cout * cin)
                        .map(|oi| layer.weights[(tap * cin + oi % cin) * cout + oi / cin])
                        .collect();
                    Tap::new(x, tap as i32 % 3 - 1, tap as i32 / 3 - 1, cin, w)
                })
                .collect();
            let post = match layer.activation {
                CunnyActivation::Identity => Post::None,
                CunnyActivation::Clamp01 => Post::Clamp01,
                CunnyActivation::Relu => Post::Relu,
            };
            x = g.conv(cout, layer.bias.to_vec(), taps, post, false, None, None);
        }
        let out = g.shuffle(x, ShuffleMode::AddBilinear(0), 1);
        g.finish(out)
    })
}

pub(crate) fn upscale_2x(
    dev: &Device,
    src: &Plane<Rgba>,
    model: CunnyModel,
) -> Result<Plane<Rgba>, Error> {
    crate::luma::upscale_2x(src, |y| {
        #[cfg(feature = "wgpu")]
        if let Some(g) = dev.gpu() {
            return g.run_luma(graph(model), CUNNY_RADIUS + 2, y);
        }
        let _ = dev;
        Ok(crate::tile::run(y, 2, TILE, CUNNY_RADIUS + 2, |t| Plane {
            w: t.w * 2,
            h: t.h * 2,
            data: cunny_luma_2x(&t.data, t.w, t.h, model),
        }))
    })
}
