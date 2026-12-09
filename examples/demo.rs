//! Runs every algorithm over sample pages and writes PNGs, a timing table and a
//! crop comparison sheet.
//!
//! cargo run --release --example demo -- [--scale 2] [--limit 2] [--methods lanczos3,fsr1] [--out tmp/out] [--roundtrip] [inputs...]
//!
//! Without inputs it takes the first `--limit` pages of every chapter under `tmp/*/ep*/`.
//! `--roundtrip` shrinks each page by `--scale` first and reports PSNR of the upscaled result.

use std::path::{Path, PathBuf};
use std::time::Instant;

use image_upscale::{Anime4kModel, ArtCnnModel, Image, Method, upscale};

fn methods() -> Vec<(&'static str, Method)> {
    #[allow(unused_mut)]
    let mut v = mit_methods();
    #[cfg(all(feature = "lgpl", feature = "cunny"))]
    v.extend([
        (
            "cunny_veryfast_soft",
            Method::Cunny(image_upscale::CunnyModel::VeryFastSoft),
        ),
        (
            "cunny_fast_soft",
            Method::Cunny(image_upscale::CunnyModel::FastSoft),
        ),
        (
            "cunny_fast_ds",
            Method::Cunny(image_upscale::CunnyModel::FastDs),
        ),
    ]);
    #[cfg(all(feature = "lgpl", feature = "ravu"))]
    v.extend([
        (
            "ravu_lite_r3",
            Method::Ravu(image_upscale::RavuModel::LiteR3),
        ),
        (
            "ravu_lite_ar_r3",
            Method::Ravu(image_upscale::RavuModel::LiteArR3),
        ),
    ]);
    #[cfg(all(feature = "gpl", feature = "xbrz"))]
    v.push(("xbrz", Method::Xbrz));
    v
}

fn mit_methods() -> Vec<(&'static str, Method)> {
    vec![
        ("nearest", Method::Nearest),
        ("bilinear", Method::Bilinear),
        ("bicubic", Method::Bicubic),
        ("lanczos3", Method::Lanczos3),
        ("area", Method::Area),
        ("cas", Method::Cas { sharpness: 0.5 }),
        ("rcas", Method::Rcas { stops: 0.2 }),
        ("fsr1", Method::Fsr1 { stops: 0.2 }),
        ("nis", Method::Nis { sharpness: 0.5 }),
        ("anime4k_s", Method::Anime4k(Anime4kModel::UpscaleS)),
        ("anime4k_m", Method::Anime4k(Anime4kModel::UpscaleM)),
        (
            "anime4k_restore_s",
            Method::Anime4k(Anime4kModel::RestoreUpscaleS),
        ),
        ("acnet", Method::Acnet),
        ("artcnn_c4f16", Method::ArtCnn(ArtCnnModel::C4F16)),
        ("artcnn_c4f32", Method::ArtCnn(ArtCnnModel::C4F32)),
    ]
}

fn default_inputs(limit: usize) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Ok(comics) = std::fs::read_dir("tmp") else {
        return out;
    };
    let mut comics: Vec<_> = comics
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir() && !p.ends_with("out"))
        .collect();
    comics.sort();
    for comic in comics {
        let Ok(eps) = std::fs::read_dir(&comic) else {
            continue;
        };
        let mut eps: Vec<_> = eps
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        eps.sort();
        for ep in eps {
            let Ok(files) = std::fs::read_dir(&ep) else {
                continue;
            };
            let mut files: Vec<_> = files
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    matches!(
                        p.extension().and_then(|e| e.to_str()),
                        Some("jpg" | "jpeg" | "png" | "webp")
                    )
                })
                .collect();
            files.sort();
            out.extend(files.into_iter().take(limit));
        }
    }
    out
}

fn load(path: &Path) -> Image {
    let img = image::open(path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        .to_rgba8();
    let (w, h) = img.dimensions();
    Image::new(w as usize, h as usize, img.into_raw()).unwrap()
}

fn save(img: &Image, path: &Path) {
    image::save_buffer(
        path,
        img.as_rgba(),
        img.width() as u32,
        img.height() as u32,
        image::ColorType::Rgba8,
    )
    .unwrap();
}

fn main() {
    let mut scale = 2.0f32;
    let mut limit = 1usize;
    let mut filter: Option<Vec<String>> = None;
    let mut out_dir = PathBuf::from("tmp/out");
    let mut inputs = Vec::new();
    let mut roundtrip = false;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--scale" => scale = args.next().unwrap().parse().unwrap(),
            "--limit" => limit = args.next().unwrap().parse().unwrap(),
            "--methods" => {
                filter = Some(args.next().unwrap().split(',').map(String::from).collect())
            }
            "--out" => out_dir = args.next().unwrap().into(),
            "--roundtrip" => roundtrip = true,
            _ => inputs.push(PathBuf::from(a)),
        }
    }
    if inputs.is_empty() {
        inputs = default_inputs(limit);
    }
    assert!(!inputs.is_empty(), "no input images found");
    let methods: Vec<_> = methods()
        .into_iter()
        .filter(|(n, _)| filter.as_ref().is_none_or(|f| f.iter().any(|x| x == n)))
        .collect();

    let mut report = String::from(
        "| image | input | method | output | ms | PSNR dB |\n|---|---|---|---|---|---|\n",
    );
    for (idx, input) in inputs.iter().enumerate() {
        let original = load(input);
        // Round trip: shrink by `scale` with area averaging, upscale back, score against the original.
        let (w, h) = (original.width(), original.height());
        let src = if roundtrip {
            let (sw, sh) = (
                (w as f32 / scale).round() as usize,
                (h as f32 / scale).round() as usize,
            );
            upscale(&original, sw, sh, Method::Area).unwrap()
        } else {
            original.clone()
        };
        let (w, h) = if roundtrip {
            (w, h)
        } else {
            (
                (w as f32 * scale).round() as usize,
                (h as f32 * scale).round() as usize,
            )
        };
        let stem = format!("{idx:02}_{}", input.file_stem().unwrap().to_string_lossy());
        println!(
            "{} {}x{} -> {w}x{h}",
            input.display(),
            src.width(),
            src.height()
        );
        let mut results = Vec::new();
        for (name, method) in &methods {
            let t = Instant::now();
            let out = upscale(&src, w, h, *method).unwrap();
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            let score = if roundtrip {
                format!("{:.2}", psnr(&original, &out))
            } else {
                "-".into()
            };
            println!("  {name:<18} {ms:>9.1} ms  {score}");
            report += &format!(
                "| {stem} | {}x{} | {name} | {w}x{h} | {ms:.1} | {score} |\n",
                src.width(),
                src.height()
            );
            let dir = out_dir.join(name);
            std::fs::create_dir_all(&dir).unwrap();
            save(&out, &dir.join(format!("{stem}.png")));
            results.push((*name, out));
        }
        compare_sheet(&results, &out_dir.join(format!("compare_{stem}.png")));
    }
    std::fs::create_dir_all(&out_dir).unwrap();
    std::fs::write(out_dir.join("timings.md"), &report).unwrap();
    println!("\n{report}");
}

fn psnr(a: &Image, b: &Image) -> f64 {
    let mut se = 0.0f64;
    for (p, q) in a.as_rgba().chunks_exact(4).zip(b.as_rgba().chunks_exact(4)) {
        for c in 0..3 {
            let d = p[c] as f64 - q[c] as f64;
            se += d * d;
        }
    }
    let mse = se / (a.width() * a.height() * 3) as f64;
    10.0 * (255.0f64 * 255.0 / mse).log10()
}

/// Crops the same centre region from every output into a grid, row-major in method order.
fn compare_sheet(results: &[(&str, Image)], path: &Path) {
    const CROP: usize = 320;
    const COLS: usize = 4;
    let (w, h) = (results[0].1.width(), results[0].1.height());
    let (cw, ch) = (CROP.min(w), CROP.min(h));
    let (x0, y0) = ((w - cw) / 2, (h - ch) * 2 / 5);
    let rows = results.len().div_ceil(COLS);
    let sheet_w = COLS * (cw + 4);
    let mut sheet = vec![40u8; sheet_w * rows * (ch + 4) * 4];
    for (i, (_, img)) in results.iter().enumerate() {
        let (gx, gy) = ((i % COLS) * (cw + 4) + 2, (i / COLS) * (ch + 4) + 2);
        for y in 0..ch {
            let s = ((y0 + y) * w + x0) * 4;
            let d = ((gy + y) * sheet_w + gx) * 4;
            sheet[d..d + cw * 4].copy_from_slice(&img.as_rgba()[s..s + cw * 4]);
        }
    }
    image::save_buffer(
        path,
        &sheet,
        sheet_w as u32,
        (rows * (ch + 4)) as u32,
        image::ColorType::Rgba8,
    )
    .unwrap();
    let names: Vec<_> = results.iter().map(|(n, _)| *n).collect();
    println!("  sheet {} order: {}", path.display(), names.join(", "));
}
