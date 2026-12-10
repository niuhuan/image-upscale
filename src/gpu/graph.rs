//! Backend-neutral description of the convolution networks (Anime4K, ACNet,
//! ArtCNN, CuNNy) that one generic WGSL kernel executes.
//!
//! Every pass writes a fresh texture, so no pass reads what it writes.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Act {
    Identity,
    Relu,
    NegRelu,
}

/// One shifted read of a texture multiplied by a `[cout][cin]` matrix.
#[derive(Clone, Debug)]
pub(crate) struct Tap {
    pub src: usize,
    pub dx: i32,
    pub dy: i32,
    pub act: Act,
    pub cin: usize,
    pub weights: Vec<f32>,
}

impl Tap {
    pub fn new(src: usize, dx: i32, dy: i32, cin: usize, weights: Vec<f32>) -> Self {
        Self {
            src,
            dx,
            dy,
            act: Act::Identity,
            cin,
            weights,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) enum Post {
    None,
    Relu,
    #[allow(dead_code)]
    Clamp01,
    /// `max(x, 0) + alpha * min(x, 0)` per output channel.
    Prelu(Vec<f32>),
}

#[derive(Clone, Debug)]
pub(crate) struct Conv {
    pub dst: usize,
    pub cout: usize,
    pub bias: Vec<f32>,
    pub taps: Vec<Tap>,
    pub post: Post,
    /// Zero padding outside the image instead of clamp-to-edge.
    pub zero_pad: bool,
    /// Adds channel 0 of this texture to every output channel.
    pub add_scalar: Option<usize>,
    /// Adds this texture channel by channel.
    pub add_tex: Option<usize>,
}

/// 2x depth-to-space of channel `(y & 1) * 2 + (x & 1)`.
#[derive(Clone, Copy, Debug)]
pub(crate) enum ShuffleMode {
    /// `[c, c, c, 1]`.
    Broadcast,
    /// `[clamp(c, lo, hi), 0, 0, 1]`.
    Clamp(f32, f32),
    /// Bilinear 2x sample of this texture plus `c` on its colour channels.
    AddBilinear(usize),
}

#[derive(Clone, Debug)]
pub(crate) struct Shuffle {
    pub dst: usize,
    pub src: usize,
    pub mode: ShuffleMode,
}

#[derive(Clone, Debug)]
pub(crate) enum Pass {
    Conv(Conv),
    Shuffle(Shuffle),
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Texture {
    pub channels: usize,
    /// 1 for tile size, 2 for depth-to-space outputs.
    pub scale: usize,
}

#[derive(Clone, Debug)]
pub(crate) struct Graph {
    /// Texture 0 is the input.
    pub textures: Vec<Texture>,
    pub passes: Vec<Pass>,
    pub output: usize,
}

impl Graph {
    pub fn new(input_channels: usize) -> Self {
        Self {
            textures: vec![Texture {
                channels: input_channels,
                scale: 1,
            }],
            passes: Vec::new(),
            output: 0,
        }
    }

    fn texture(&mut self, channels: usize, scale: usize) -> usize {
        self.textures.push(Texture { channels, scale });
        self.textures.len() - 1
    }

    /// Adds a convolution and returns its output texture.
    pub fn conv(
        &mut self,
        cout: usize,
        bias: Vec<f32>,
        taps: Vec<Tap>,
        post: Post,
        zero_pad: bool,
        add_scalar: Option<usize>,
        add_tex: Option<usize>,
    ) -> usize {
        assert_eq!(bias.len(), cout);
        for t in &taps {
            assert_eq!(t.weights.len(), cout * t.cin);
            assert!(t.cin <= self.textures[t.src].channels);
        }
        let dst = self.texture(cout, 1);
        self.passes.push(Pass::Conv(Conv {
            dst,
            cout,
            bias,
            taps,
            post,
            zero_pad,
            add_scalar,
            add_tex,
        }));
        dst
    }

    /// Adds a 2x depth-to-space with `channels` (1 or 4) outputs.
    pub fn shuffle(&mut self, src: usize, mode: ShuffleMode, channels: usize) -> usize {
        assert!(self.textures[src].channels >= 4 && matches!(channels, 1 | 4));
        let dst = self.texture(channels, 2);
        self.passes.push(Pass::Shuffle(Shuffle { dst, src, mode }));
        dst
    }

    pub fn finish(mut self, output: usize) -> Self {
        self.output = output;
        self
    }

    /// Scale of the output relative to the input.
    pub fn scale(&self) -> usize {
        self.textures[self.output].scale
    }
}
