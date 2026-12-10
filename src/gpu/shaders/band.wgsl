// Band ABI shared by the per-pixel kernels (see src/gpu/band.rs). The
// image-upscale-lgpl and image-upscale-gpl kernels declare the same layout.
//
// `src` holds source rows [sy0, sy0 + src_rows) of a src_w x src_h image;
// `dst` receives output rows [oy0, oy0 + out_rows) of an out_w x out_h image.

struct Band {
    src_w: u32,
    src_h: u32,
    sy0: u32,
    src_rows: u32,
    out_w: u32,
    out_h: u32,
    oy0: u32,
    out_rows: u32,
    p0: vec4<f32>,
    p1: vec4<f32>,
    p2: vec4<f32>,
    p3: vec4<f32>,
    q0: vec4<u32>,
}

@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> aux: array<f32>;
@group(0) @binding(3) var<uniform> u: Band;

// Source pixel with clamp-to-edge addressing in full-image coordinates.
fn fetch(x: i32, y: i32) -> vec4<f32> {
    let cx = clamp(x, 0, i32(u.src_w) - 1);
    let cy = clamp(y, 0, i32(u.src_h) - 1) - i32(u.sy0);
    return src[u32(cy) * u.src_w + u32(cx)];
}

// Bilinear sample where integer coordinates hit texel centres.
fn bilinear(x: f32, y: f32) -> vec4<f32> {
    let fx = floor(x);
    let fy = floor(y);
    let tx = x - fx;
    let ty = y - fy;
    let x0 = i32(fx);
    let y0 = i32(fy);
    let top = lerp4(fetch(x0, y0), fetch(x0 + 1, y0), tx);
    let bottom = lerp4(fetch(x0, y0 + 1), fetch(x0 + 1, y0 + 1), tx);
    return lerp4(top, bottom, ty);
}

// `a + (b - a) * t`, the CPU code's rounding (WGSL `mix` may differ).
fn lerp4(a: vec4<f32>, b: vec4<f32>, t: f32) -> vec4<f32> {
    return a + (b - a) * t;
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    return a + (b - a) * t;
}

fn saturate3(v: vec3<f32>) -> vec3<f32> {
    return clamp(v, vec3<f32>(0.0), vec3<f32>(1.0));
}
