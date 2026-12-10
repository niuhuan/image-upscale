use image_upscale::{Anime4kModel, ArtCnnModel, Device, Image, Method, upscale};

fn copyleft_methods() -> Vec<Method> {
    #[allow(unused_mut)]
    let mut v = Vec::new();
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

fn all_methods() -> Vec<Method> {
    let mut v = mit_methods();
    v.extend(copyleft_methods());
    v
}

fn mit_methods() -> Vec<Method> {
    vec![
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
    ]
}

fn pattern(w: usize, h: usize) -> Image {
    let mut data = Vec::with_capacity(w * h * 4);
    for y in 0..h {
        for x in 0..w {
            let v = if (x / 3 + y / 5) % 2 == 0 { 230 } else { 20 };
            data.extend_from_slice(&[v, v, v, 255]);
        }
    }
    Image::new(w, h, data).unwrap()
}

#[test]
fn every_method_hits_exact_size() {
    let src = pattern(37, 23);
    for m in all_methods() {
        for (w, h) in [(74, 46), (100, 61), (37, 23), (20, 12)] {
            let out = upscale(&Device::cpu(), &src, w, h, m).unwrap();
            assert_eq!((out.width(), out.height()), (w, h), "{m:?}");
        }
    }
}

#[test]
fn flat_grey_stays_flat() {
    let src = Image::new(19, 300, [128u8, 128, 128, 255].repeat(19 * 300)).unwrap();
    for m in all_methods() {
        let out = upscale(&Device::cpu(), &src, 38, 600, m).unwrap();
        for p in out.as_rgba().chunks_exact(4) {
            for c in 0..3 {
                assert!((p[c] as i32 - 128).abs() <= 3, "{m:?} produced {p:?}");
            }
            assert_eq!(p[3], 255, "{m:?} alpha");
        }
    }
}

/// Tiles span more than one tile so seams would show as a mismatch against a
/// strip computed in one go.
#[test]
fn tiling_has_no_seams() {
    let big = pattern(400, 9);
    let small = pattern(120, 9);
    let mut methods = vec![
        Method::Anime4k(Anime4kModel::UpscaleM),
        Method::Acnet,
        Method::ArtCnn(ArtCnnModel::C4F16),
    ];
    methods.extend(copyleft_methods());
    for m in methods {
        let a = upscale(&Device::cpu(), &big, 800, 18, m).unwrap();
        let b = upscale(&Device::cpu(), &small, 240, 18, m).unwrap();
        // Columns well inside both images and away from the right border of `small` must agree.
        for y in 0..18 {
            for x in 0..200 {
                let pa = &a.as_rgba()[(y * 800 + x) * 4..][..4];
                let pb = &b.as_rgba()[(y * 240 + x) * 4..][..4];
                for c in 0..3 {
                    assert!(
                        (pa[c] as i32 - pb[c] as i32).abs() <= 1,
                        "{m:?} at {x},{y}: {pa:?} vs {pb:?}"
                    );
                }
            }
        }
    }
}
