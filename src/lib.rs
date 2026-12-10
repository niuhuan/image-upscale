//! Pure-Rust image upscalers aimed at comics and manga, on the CPU and, with
//! the `wgpu` feature, on the GPU.
//!
//! Every algorithm sits behind its own Cargo feature so mobile builds can drop
//! the ones they do not need. The CPU path has no platform-specific code and
//! builds unchanged for Android, iOS, macOS, Windows, Linux and WebAssembly.
//!
//! ```no_run
//! use image_upscale::{Device, Image, Method, upscale};
//! # let rgba = vec![255u8; 4 * 4 * 4];
//! let src = Image::new(4, 4, rgba).unwrap();
//! let out = upscale(&Device::cpu(), &src, 8, 8, Method::Lanczos3).unwrap();
//! assert_eq!((out.width(), out.height()), (8, 8));
//! ```
//!
//! # Reusing settings
//!
//! [`Upscaler`] fixes the device and method once; the target size is passed
//! per image because it usually changes with every page.
//!
//! ```no_run
//! # use image_upscale::{Device, Image, Method, Upscaler};
//! # let src = Image::new(4, 4, vec![255u8; 64]).unwrap();
//! let up = Upscaler::new(Device::cpu(), Method::Lanczos3);
//! let out = up.scale(&src, 8, 8).unwrap();
//! ```
//!
//! # GPU
//!
//! With the `wgpu` feature, [`gpu_devices`] lists GPUs and
//! [`Device::default_gpu`] opens the best one. Every method runs on the GPU
//! (see [`Method::runs_on_gpu`]). GPU failures are returned as
//! [`Error::Gpu`]; the library never silently falls back to the CPU, so the
//! caller decides whether to retry:
//!
//! ```no_run
//! # use image_upscale::{Device, Error, Image, Method, Upscaler};
//! # let src = Image::new(4, 4, vec![255u8; 64]).unwrap();
//! let device = Device::default_gpu().unwrap_or_else(|_| Device::cpu());
//! let up = Upscaler::new(device, Method::Lanczos3);
//! let out = match up.scale(&src, 8, 8) {
//!     Err(Error::Gpu(e)) => {
//!         eprintln!("GPU failed ({e}), using the CPU");
//!         Upscaler::new(Device::cpu(), up.method()).scale(&src, 8, 8)
//!     }
//!     other => other,
//! }
//! .unwrap();
//! ```

// Shared helpers are partly unused when only a subset of algorithms is enabled.
#![cfg_attr(not(feature = "all"), allow(dead_code, unreachable_patterns))]
// Ported shader code keeps the upstream function signatures and per-channel index loops.
#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

#[cfg(all(feature = "cunny", not(feature = "lgpl")))]
compile_error!("feature `cunny` is LGPL-3.0 licensed: enable `lgpl` as well (or use `lgpl-full`)");
#[cfg(all(feature = "ravu", not(feature = "lgpl")))]
compile_error!("feature `ravu` is LGPL-3.0 licensed: enable `lgpl` as well (or use `lgpl-full`)");
#[cfg(all(feature = "xbrz", not(feature = "gpl")))]
compile_error!("feature `xbrz` is GPL-3.0 licensed: enable `gpl` as well (or use `gpl-full`)");

mod device;
mod par;
mod plane;
mod resample;
mod tile;

#[cfg(feature = "acnet")]
mod acnet;
#[cfg(feature = "anime4k")]
mod anime4k;
#[cfg(feature = "artcnn")]
mod artcnn;
#[cfg(feature = "cas")]
mod cas;
#[cfg(all(feature = "cunny", feature = "lgpl"))]
mod cunny;
#[cfg(feature = "fsr1")]
mod fsr1;
#[cfg(feature = "wgpu")]
mod gpu;
#[cfg(any(
    feature = "acnet",
    feature = "artcnn",
    all(feature = "lgpl", any(feature = "cunny", feature = "ravu"))
))]
mod luma;
#[cfg(any(feature = "anime4k", feature = "acnet"))]
mod mpvhook;
#[cfg(feature = "nis")]
mod nis;
#[cfg(all(feature = "ravu", feature = "lgpl"))]
mod ravu;
#[cfg(feature = "rcas")]
mod rcas;
#[cfg(all(feature = "xbrz", feature = "gpl"))]
mod xbrz;

#[cfg(feature = "anime4k")]
pub use anime4k::Anime4kModel;
#[cfg(feature = "artcnn")]
pub use artcnn::ArtCnnModel;
pub use device::{Device, DeviceList, GpuDeviceInfo, GpuError, GpuKind, gpu_devices};
#[cfg(all(feature = "cunny", feature = "lgpl"))]
pub use image_upscale_lgpl::CunnyModel;
#[cfg(all(feature = "ravu", feature = "lgpl"))]
pub use image_upscale_lgpl::RavuModel;

use plane::{Plane, Rgba};
#[allow(unused_imports)]
use resample::{Filter, fit_on, resize_on};

/// Straight-alpha RGBA8 image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    width: usize,
    height: usize,
    data: Vec<u8>,
}

impl Image {
    pub fn new(width: usize, height: usize, rgba: Vec<u8>) -> Result<Self, Error> {
        if width == 0 || height == 0 {
            return Err(Error::InvalidSize);
        }
        if rgba.len() != width * height * 4 {
            return Err(Error::InvalidBuffer {
                expected: width * height * 4,
                actual: rgba.len(),
            });
        }
        Ok(Self {
            width,
            height,
            data: rgba,
        })
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    pub fn as_rgba(&self) -> &[u8] {
        &self.data
    }

    pub fn into_rgba(self) -> Vec<u8> {
        self.data
    }

    fn to_plane(&self) -> Plane<Rgba> {
        let data = self
            .data
            .chunks_exact(4)
            .map(|p| {
                [
                    p[0] as f32 / 255.0,
                    p[1] as f32 / 255.0,
                    p[2] as f32 / 255.0,
                    p[3] as f32 / 255.0,
                ]
            })
            .collect();
        Plane {
            w: self.width,
            h: self.height,
            data,
        }
    }

    fn from_plane(p: &Plane<Rgba>) -> Self {
        let data = p
            .data
            .iter()
            .flat_map(|c| c.map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8))
            .collect();
        Self {
            width: p.w,
            height: p.h,
            data,
        }
    }
}

#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidSize,
    InvalidBuffer {
        expected: usize,
        actual: usize,
    },
    /// GPU work failed and produced nothing. Retry with [`Device::cpu()`] if a
    /// CPU result is acceptable.
    Gpu(GpuError),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::InvalidSize => write!(f, "image dimensions must be non-zero"),
            Error::InvalidBuffer { expected, actual } => {
                write!(f, "RGBA buffer has {actual} bytes, expected {expected}")
            }
            Error::Gpu(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<GpuError> for Error {
    fn from(e: GpuError) -> Self {
        Error::Gpu(e)
    }
}

/// Scaling algorithm. Variants exist only when their feature is enabled.
///
/// Fixed-ratio networks (Anime4K, ACNet, ArtCNN) are applied in 2x steps until
/// the target is covered, then fitted to the exact size (area when shrinking,
/// Lanczos3 when growing). Any method falls back to area when the target is
/// smaller than the source on both axes.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Method {
    #[cfg(feature = "nearest")]
    Nearest,
    #[cfg(feature = "bilinear")]
    Bilinear,
    /// Catmull-Rom.
    #[cfg(feature = "bicubic")]
    Bicubic,
    #[cfg(feature = "lanczos")]
    Lanczos3,
    /// Pixel-area averaging; best for shrinking.
    #[cfg(feature = "area")]
    Area,
    /// Lanczos3 to size, then AMD CAS. `sharpness` 0..=1.
    #[cfg(feature = "cas")]
    Cas { sharpness: f32 },
    /// Lanczos3 to size, then AMD FSR1 RCAS. `stops` 0 = strongest (FSR default 0.2).
    #[cfg(feature = "rcas")]
    Rcas { stops: f32 },
    /// AMD FSR1: EASU upscale followed by RCAS. `stops` as in [`Method::Rcas`].
    #[cfg(feature = "fsr1")]
    Fsr1 { stops: f32 },
    /// NVIDIA Image Scaling. `sharpness` 0..=1 (default 0.5). Steps of at most 2x.
    #[cfg(feature = "nis")]
    Nis { sharpness: f32 },
    #[cfg(feature = "anime4k")]
    Anime4k(Anime4kModel),
    /// ACNet F8B4 on luma.
    #[cfg(feature = "acnet")]
    Acnet,
    /// ArtCNN C-series on luma.
    #[cfg(feature = "artcnn")]
    ArtCnn(ArtCnnModel),
    /// CuNNy on luma. **LGPL-3.0**: needs features `lgpl` + `cunny`.
    #[cfg(all(feature = "cunny", feature = "lgpl"))]
    Cunny(CunnyModel),
    /// RAVU-lite r3 on luma. **LGPL-3.0**: needs features `lgpl` + `ravu`.
    #[cfg(all(feature = "ravu", feature = "lgpl"))]
    Ravu(RavuModel),
    /// xBRZ (2x..6x per step) for pixel art and flat line art.
    /// **GPL-3.0**: needs features `gpl` + `xbrz`.
    #[cfg(all(feature = "xbrz", feature = "gpl"))]
    Xbrz,
}

impl Method {
    /// Whether this method has a GPU implementation in this build: `true` for
    /// every method with the `wgpu` feature, `false` without it.
    pub const fn runs_on_gpu(&self) -> bool {
        cfg!(feature = "wgpu")
    }
}

/// A device and method fixed once and reused for many images.
///
/// Cheap to clone (the device is reference counted). To switch devices at
/// runtime, build a new `Upscaler`; e.g. keep one in an `RwLock`, clone it
/// under the read lock and scale outside the lock.
#[derive(Clone, Debug, PartialEq)]
pub struct Upscaler {
    device: Device,
    method: Method,
}

impl Upscaler {
    pub fn new(device: Device, method: Method) -> Self {
        Self { device, method }
    }

    /// Resizes `src` to exactly `width` x `height`. Same as [`upscale`].
    pub fn scale(&self, src: &Image, width: usize, height: usize) -> Result<Image, Error> {
        upscale(&self.device, src, width, height, self.method)
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn method(&self) -> Method {
        self.method
    }
}

#[allow(dead_code)]
fn repeat_2x(
    dev: &Device,
    mut cur: Plane<Rgba>,
    w: usize,
    h: usize,
    step: impl Fn(&Plane<Rgba>, bool) -> Result<Plane<Rgba>, Error>,
) -> Result<Plane<Rgba>, Error> {
    let mut first = true;
    while cur.w < w || cur.h < h {
        cur = step(&cur, first)?;
        first = false;
    }
    fit_on(dev, cur, w, h)
}

/// Resizes `src` to exactly `width` x `height` with `method` on `device`.
///
/// On a GPU device any failure is returned as [`Error::Gpu`]; nothing is
/// computed on the CPU instead.
pub fn upscale(
    device: &Device,
    src: &Image,
    width: usize,
    height: usize,
    method: Method,
) -> Result<Image, Error> {
    if width == 0 || height == 0 {
        return Err(Error::InvalidSize);
    }
    if device.is_gpu() && !method.runs_on_gpu() {
        return Err(Error::Gpu(GpuError::MethodUnsupported));
    }
    let out = run(device, src.to_plane(), width, height, method)?;
    Ok(Image::from_plane(&out))
}

fn run(
    dev: &Device,
    p: Plane<Rgba>,
    width: usize,
    height: usize,
    method: Method,
) -> Result<Plane<Rgba>, Error> {
    let shrinking = width <= p.w && height <= p.h && (width, height) != (p.w, p.h);
    match method {
        #[cfg(feature = "nearest")]
        Method::Nearest => resize_on(dev, &p, width, height, Filter::Nearest),
        #[cfg(feature = "bilinear")]
        Method::Bilinear => resize_on(dev, &p, width, height, Filter::Triangle),
        #[cfg(feature = "bicubic")]
        Method::Bicubic => resize_on(dev, &p, width, height, Filter::Bicubic),
        #[cfg(feature = "lanczos")]
        Method::Lanczos3 => resize_on(dev, &p, width, height, Filter::Lanczos3),
        #[cfg(feature = "area")]
        Method::Area => resize_on(dev, &p, width, height, Filter::Area),
        _ if shrinking => resize_on(dev, &p, width, height, Filter::Area),
        #[cfg(feature = "cas")]
        Method::Cas { sharpness } => {
            let up = resize_on(dev, &p, width, height, Filter::Lanczos3)?;
            cas::run(dev, &up, sharpness)
        }
        #[cfg(feature = "rcas")]
        Method::Rcas { stops } => {
            let up = resize_on(dev, &p, width, height, Filter::Lanczos3)?;
            rcas::run(dev, &up, stops, false)
        }
        #[cfg(feature = "fsr1")]
        Method::Fsr1 { stops } => {
            let up = if width >= p.w && height >= p.h {
                fsr1::run(dev, &p, width, height)?
            } else {
                resize_on(dev, &p, width, height, Filter::Lanczos3)?
            };
            rcas::run(dev, &up, stops, false)
        }
        #[cfg(feature = "nis")]
        Method::Nis { sharpness } => {
            let mut cur = p;
            while cur.w < width || cur.h < height {
                let w = width.min(cur.w * 2).max(cur.w);
                let h = height.min(cur.h * 2).max(cur.h);
                cur = nis::run(dev, &cur, w, h, sharpness)?;
            }
            fit_on(dev, cur, width, height)
        }
        #[cfg(feature = "anime4k")]
        Method::Anime4k(model) => repeat_2x(dev, p, width, height, |c, first| {
            anime4k::upscale_2x(dev, c, model, first)
        }),
        #[cfg(feature = "acnet")]
        Method::Acnet => repeat_2x(dev, p, width, height, |c, _| acnet::upscale_2x(dev, c)),
        #[cfg(feature = "artcnn")]
        Method::ArtCnn(model) => repeat_2x(dev, p, width, height, |c, _| {
            artcnn::upscale_2x(dev, c, model)
        }),
        #[cfg(all(feature = "cunny", feature = "lgpl"))]
        Method::Cunny(model) => repeat_2x(dev, p, width, height, |c, _| {
            cunny::upscale_2x(dev, c, model)
        }),
        #[cfg(all(feature = "ravu", feature = "lgpl"))]
        Method::Ravu(model) => repeat_2x(dev, p, width, height, |c, _| {
            ravu::upscale_2x(dev, c, model)
        }),
        #[cfg(all(feature = "xbrz", feature = "gpl"))]
        Method::Xbrz => xbrz::upscale(dev, p, width, height),
        #[allow(unreachable_patterns)]
        _ => resize_on(dev, &p, width, height, Filter::Lanczos3),
    }
}
