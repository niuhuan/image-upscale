//! GPU checks. Comparisons against the CPU need an adapter (a software one
//! such as llvmpipe is fine) and are skipped when none exists.
//!
//! Dx12 software adapters (WARP) are skipped: hardware Dx12 matches the CPU,
//! but WARP returns a black image for xBRZ. Vulkan software adapters stay.

use image_upscale::{
    Anime4kModel, ArtCnnModel, Device, Error, GpuKind, Image, Method, gpu_devices, upscale,
};

#[test]
fn devices_can_be_shared_across_threads() {
    fn send_sync<T: Send + Sync>() {}
    send_sync::<Device>();
    send_sync::<image_upscale::Upscaler>();
}

fn methods() -> Vec<Method> {
    #[allow(unused_mut)]
    let mut v = vec![
        Method::Nearest,
        Method::Bilinear,
        Method::Bicubic,
        Method::Lanczos3,
        Method::Area,
        Method::Cas { sharpness: 0.5 },
        Method::Rcas { stops: 0.2 },
        Method::Fsr1 { stops: 0.2 },
        Method::Nis { sharpness: 0.5 },
        Method::Anime4k(Anime4kModel::UpscaleS),
        Method::Anime4k(Anime4kModel::UpscaleM),
        Method::Anime4k(Anime4kModel::RestoreUpscaleS),
        Method::Acnet,
        Method::ArtCnn(ArtCnnModel::C4F16),
        Method::ArtCnn(ArtCnnModel::C4F32),
    ];
    #[cfg(all(feature = "lgpl", feature = "cunny"))]
    v.extend([
        Method::Cunny(image_upscale::CunnyModel::VeryFastSoft),
        Method::Cunny(image_upscale::CunnyModel::FastSoft),
        Method::Cunny(image_upscale::CunnyModel::FastDs),
    ]);
    #[cfg(all(feature = "lgpl", feature = "ravu"))]
    v.extend([
        Method::Ravu(image_upscale::RavuModel::LiteR3),
        Method::Ravu(image_upscale::RavuModel::LiteArR3),
    ]);
    #[cfg(all(feature = "gpl", feature = "xbrz"))]
    v.push(Method::Xbrz);
    v
}

/// Edges, gradients, flat areas and some transparency.
fn test_image(w: usize, h: usize) -> Image {
    let mut data = Vec::with_capacity(w * h * 4);
    for y in 0..h {
        for x in 0..w {
            let block = (x / 4 + y / 3) % 2 == 0;
            let r = if block { 220 } else { (x * 255 / w) as u8 };
            let g = if x > y { 30 } else { 200 };
            let b = ((x * 7 + y * 13) % 256) as u8;
            let a = if x < 3 && y < 3 { 0 } else { 255 };
            data.extend_from_slice(&[r, g, b, a]);
        }
    }
    Image::new(w, h, data).unwrap()
}

fn any_gpu() -> Option<Device> {
    let list = gpu_devices();
    if let Some(e) = &list.probe_error {
        eprintln!("probe: {e}");
    }
    list.gpus.iter().find_map(|g| {
        // WARP executes the xBRZ shader as a black image. Hardware Dx12 does not.
        if g.kind == GpuKind::Software && g.backend == "Dx12" {
            eprintln!(
                "skipping {} ({}, {:?}): Dx12 software rasterizer",
                g.name, g.backend, g.kind
            );
            return None;
        }
        match g.open() {
            Ok(d) => {
                eprintln!("using {} ({}, {:?})", g.name, g.backend, g.kind);
                Some(d)
            }
            Err(e) => {
                eprintln!("cannot open {}: {e}", g.name);
                None
            }
        }
    })
}

#[test]
fn default_gpu_never_hands_back_the_cpu() {
    match Device::default_gpu() {
        Ok(d) => assert!(d.is_gpu()),
        Err(Error::Gpu(_)) => {}
        Err(e) => panic!("unexpected error {e}"),
    }
    assert!(Device::cpu().is_cpu());
    assert!(Method::Lanczos3.runs_on_gpu());
}

#[test]
fn gpu_matches_cpu() {
    let Some(gpu) = any_gpu() else {
        eprintln!("no GPU adapter, skipping");
        return;
    };
    let src = test_image(37, 23);
    let cpu = Device::cpu();
    for m in methods() {
        for (w, h) in [(74, 46), (100, 61), (20, 12)] {
            let a = upscale(&cpu, &src, w, h, m).unwrap();
            let b = upscale(&gpu, &src, w, h, m).unwrap_or_else(|e| panic!("{m:?}: {e}"));
            assert_eq!((b.width(), b.height()), (w, h));
            let diffs: Vec<i32> = a
                .as_rgba()
                .iter()
                .zip(b.as_rgba())
                .map(|(&x, &y)| (x as i32 - y as i32).abs())
                .collect();
            let max = *diffs.iter().max().unwrap();
            let off = diffs.iter().filter(|&&d| d > 2).count() as f64 / diffs.len() as f64;
            let mean = diffs.iter().sum::<i32>() as f64 / diffs.len() as f64;
            eprintln!(
                "{m:?} {w}x{h}: max {max}, mean {mean:.4}, >2: {:.3}%",
                off * 100.0
            );
            assert!(
                mean < 0.25 && off < 0.01,
                "{m:?} {w}x{h}: GPU output diverges from CPU"
            );
        }
    }
}
