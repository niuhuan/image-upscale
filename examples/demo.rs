//! Upscales images with every enabled method and writes PNGs, a timing table
//! and a crop comparison sheet per image.
//!
//! ```text
//! cargo run --release --example demo -- [options] <file-or-dir>...
//! cargo run --release --example demo --features wgpu -- --device list
//! cargo run --release --example demo --features wgpu -- --device gpu pages/
//! ```
//!
//! Directories are scanned recursively for jpg/jpeg/png/webp. Options:
//!
//! - `--scale F`: output size factor (default 2).
//! - `--methods a,b`: method names to run (default all; see `--help`).
//! - `--device D`: `cpu` (default), `gpu` (best GPU), `list`, or an index
//!   from `--device list`. When a GPU run fails, the image is redone on the
//!   CPU; the library itself never falls back.
//! - `--out DIR`: output directory (default `demo-out`).
//! - `--limit N`: process at most N images.
//! - `--roundtrip`: shrink each image by `--scale` first and report the PSNR
//!   of the upscaled result against the original.

use std::path::{Path, PathBuf};
use std::process::exit;
use std::time::Instant;

use image_upscale::{
    Anime4kModel, ArtCnnModel, Device, Error, Image, Method, Upscaler, gpu_devices,
};

fn methods() -> Vec<(&'static str, Method)> {
    #[allow(unused_mut)]
    let mut v = vec![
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
    ];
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

fn usage() -> ! {
    let names: Vec<_> = methods().iter().map(|(n, _)| *n).collect();
    eprintln!(
        "usage: demo [--scale F] [--methods a,b] [--device cpu|gpu|list|N] [--out DIR] \
         [--limit N] [--roundtrip] <file-or-dir>...\nmethods: {}",
        names.join(", ")
    );
    exit(2);
}

fn fail(msg: impl std::fmt::Display) -> ! {
    eprintln!("error: {msg}");
    exit(1);
}

fn is_image(p: &Path) -> bool {
    p.extension().and_then(|e| e.to_str()).is_some_and(|e| {
        matches!(
            e.to_ascii_lowercase().as_str(),
            "jpg" | "jpeg" | "png" | "webp"
        )
    })
}

/// Image files under `dir`, sorted, with their path relative to `dir`.
fn scan(dir: &Path, rel: &Path, out: &mut Vec<(PathBuf, PathBuf)>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        eprintln!("warning: cannot read {}", dir.display());
        return;
    };
    let mut entries: Vec<_> = entries.flatten().map(|e| e.path()).collect();
    entries.sort();
    for p in entries {
        let name = rel.join(p.file_name().unwrap());
        if p.is_dir() {
            scan(&p, &name, out);
        } else if is_image(&p) {
            out.push((p, name));
        }
    }
}

/// (path, output name) pairs. A directory input keeps its own name and
/// subfolders in the output name so pages from different folders stay apart.
fn collect_inputs(args: &[PathBuf]) -> Vec<(PathBuf, PathBuf)> {
    let mut out = Vec::new();
    for a in args {
        if a.is_dir() {
            let root = a
                .canonicalize()
                .ok()
                .and_then(|p| p.file_name().map(PathBuf::from))
                .unwrap_or_default();
            scan(a, &root, &mut out);
        } else if a.is_file() {
            out.push((a.clone(), PathBuf::from(a.file_name().unwrap())));
        } else {
            fail(format!("{} does not exist", a.display()));
        }
    }
    out
}

fn pick_device(arg: &str) -> Device {
    match arg {
        "cpu" => Device::cpu(),
        "gpu" => Device::default_gpu().unwrap_or_else(|e| fail(format!("no GPU: {e}"))),
        "list" => {
            let list = gpu_devices();
            if !cfg!(feature = "wgpu") {
                println!("built without the `wgpu` feature: only the CPU is available");
            }
            for (i, g) in list.gpus.iter().enumerate() {
                println!("{i}: {} ({}, {:?}) {}", g.name, g.backend, g.kind, g.driver);
            }
            if list.gpus.is_empty() {
                println!("no GPU found");
            }
            if let Some(e) = list.probe_error {
                println!("note: {e}");
            }
            exit(0);
        }
        n => {
            let i: usize = n.parse().unwrap_or_else(|_| usage());
            let list = gpu_devices();
            let info = list.gpus.get(i).unwrap_or_else(|| {
                fail(format!(
                    "no GPU #{i} ({} found, see --device list)",
                    list.gpus.len()
                ))
            });
            info.open()
                .unwrap_or_else(|e| fail(format!("cannot open {}: {e}", info.name)))
        }
    }
}

fn load(path: &Path) -> Option<Image> {
    match image::open(path) {
        Ok(img) => {
            let img = img.to_rgba8();
            let (w, h) = img.dimensions();
            Some(Image::new(w as usize, h as usize, img.into_raw()).unwrap())
        }
        Err(e) => {
            eprintln!("warning: skipping {}: {e}", path.display());
            None
        }
    }
}

fn save(img: &Image, path: &Path) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    image::save_buffer(
        path,
        img.as_rgba(),
        img.width() as u32,
        img.height() as u32,
        image::ColorType::Rgba8,
    )
    .unwrap_or_else(|e| fail(format!("{}: {e}", path.display())));
}

/// Scales on the chosen device; on a GPU error, redoes the image on the CPU.
/// Returns the image and the device that produced it.
fn scale_with_retry(up: &Upscaler, src: &Image, w: usize, h: usize) -> (Image, &'static str) {
    let used = if up.device().is_gpu() { "gpu" } else { "cpu" };
    match up.scale(src, w, h) {
        Ok(out) => (out, used),
        Err(Error::Gpu(e)) => {
            eprintln!("  GPU failed ({e}); redoing on the CPU");
            let cpu = Upscaler::new(Device::cpu(), up.method());
            (cpu.scale(src, w, h).unwrap(), "cpu")
        }
        Err(e) => fail(e),
    }
}

fn main() {
    let mut scale = 2.0f32;
    let mut limit = usize::MAX;
    let mut filter: Option<Vec<String>> = None;
    let mut out_dir = PathBuf::from("demo-out");
    let mut device = Device::cpu();
    let mut roundtrip = false;
    let mut args_in = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = || args.next().unwrap_or_else(|| usage());
        match a.as_str() {
            "--scale" => scale = value().parse().unwrap_or_else(|_| usage()),
            "--limit" => limit = value().parse().unwrap_or_else(|_| usage()),
            "--methods" => filter = Some(value().split(',').map(String::from).collect()),
            "--device" => device = pick_device(&value()),
            "--out" => out_dir = value().into(),
            "--roundtrip" => roundtrip = true,
            "-h" | "--help" => usage(),
            s if s.starts_with("--") => usage(),
            _ => args_in.push(PathBuf::from(a)),
        }
    }
    if args_in.is_empty() {
        usage();
    }
    let inputs: Vec<_> = collect_inputs(&args_in).into_iter().take(limit).collect();
    if inputs.is_empty() {
        fail("no jpg/jpeg/png/webp images found");
    }
    let all = methods();
    if let Some(f) = &filter {
        if let Some(bad) = f.iter().find(|n| !all.iter().any(|(m, _)| m == n)) {
            fail(format!("unknown method {bad:?}"));
        }
    }
    let upscalers: Vec<_> = all
        .into_iter()
        .filter(|(n, _)| filter.as_ref().is_none_or(|f| f.iter().any(|x| x == n)))
        .map(|(n, m)| (n, Upscaler::new(device.clone(), m)))
        .collect();
    println!("device: {}", device.name());

    let mut report = String::from(
        "| image | input | method | device | output | ms | PSNR dB |\n|---|---|---|---|---|---|---|\n",
    );
    for (path, name) in &inputs {
        let Some(original) = load(path) else {
            continue;
        };
        let (ow, oh) = (original.width(), original.height());
        let sized = |f: f32| {
            let r = |n: usize| ((n as f32 * f).round() as usize).max(1);
            (r(ow), r(oh))
        };
        // Round trip: shrink by `scale` with area averaging, upscale back, score against the original.
        let (src, w, h) = if roundtrip {
            let (sw, sh) = sized(1.0 / scale);
            let shrink = Upscaler::new(Device::cpu(), Method::Area);
            (shrink.scale(&original, sw, sh).unwrap(), ow, oh)
        } else {
            let (w, h) = sized(scale);
            (original.clone(), w, h)
        };
        let stem = name.with_extension("");
        println!(
            "{} {}x{} -> {w}x{h}",
            path.display(),
            src.width(),
            src.height()
        );
        let mut results = Vec::new();
        for (method, up) in &upscalers {
            let t = Instant::now();
            let (out, used) = scale_with_retry(up, &src, w, h);
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            let score = if roundtrip {
                format!("{:.2}", psnr(&original, &out))
            } else {
                "-".into()
            };
            println!("  {method:<20} {used} {ms:>9.1} ms  {score}");
            report += &format!(
                "| {} | {}x{} | {method} | {used} | {w}x{h} | {ms:.1} | {score} |\n",
                stem.display(),
                src.width(),
                src.height()
            );
            save(
                &out,
                &out_dir.join(method).join(&stem).with_extension("png"),
            );
            results.push((*method, out));
        }
        let sheet = out_dir.join("compare").join(&stem).with_extension("png");
        compare_sheet(&results, &sheet);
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
    let Some((_, first)) = results.first() else {
        return;
    };
    let (w, h) = (first.width(), first.height());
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
    let sheet = Image::new(sheet_w, rows * (ch + 4), sheet).unwrap();
    save(&sheet, path);
    let names: Vec<_> = results.iter().map(|(n, _)| *n).collect();
    println!("  sheet {} order: {}", path.display(), names.join(", "));
}
