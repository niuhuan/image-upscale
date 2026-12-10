// image-upscale-gpl: xBRZ compute kernels.
// xBRZ: Copyright (C) Zenju (zenju AT gmx DOT de) - All Rights Reserved
// Rust and WGSL port Copyright (C) 2026 niuhuan
//
// This program is free software: you can redistribute it and/or modify it
// under the terms of the GNU General Public License version 3 as published by
// the Free Software Foundation. See the LICENSE file of this crate.
//
// Port of `scale_image` in lib.rs in two passes. `prep` stores the corner
// blend result of every source pixel in rows [oy0, oy0 + out_rows) of `dst`
// (as f32 in .x). `blend` reads them back through `aux` and writes the
// scale x scale block of each source pixel.
//
// Bindings follow image-upscale's band layout. p0 = (luminance_weight,
// equal_color_tolerance, dominant_direction_threshold,
// steep_direction_threshold). For `blend`, q0 = (scale, first stored blend
// row, first source row of the band, _).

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

// ARGB8 of a source pixel, clamp-to-edge.
fn px(x: i32, y: i32) -> u32 {
    let cx = clamp(x, 0, i32(u.src_w) - 1);
    let cy = clamp(y, 0, i32(u.src_h) - 1) - i32(u.sy0);
    let c = clamp(src[u32(cy) * u.src_w + u32(cx)], vec4<f32>(0.0), vec4<f32>(1.0));
    let q = vec4<u32>(c * 255.0 + 0.5);
    return (q.w << 24u) | (q.x << 16u) | (q.y << 8u) | q.z;
}

fn unpack(p: u32) -> vec4<f32> {
    return vec4<f32>(
        f32((p >> 16u) & 255u),
        f32((p >> 8u) & 255u),
        f32(p & 255u),
        f32(p >> 24u),
    ) / 255.0;
}

fn channel(p: u32, shift: u32) -> f32 {
    return f32((p >> shift) & 255u);
}

fn dist_ycbcr(p1: u32, p2: u32) -> f32 {
    let r = channel(p1, 16u) - channel(p2, 16u);
    let g = channel(p1, 8u) - channel(p2, 8u);
    let b = channel(p1, 0u) - channel(p2, 0u);
    let k_b = 0.0593;
    let k_r = 0.2627;
    let k_g = 1.0 - k_b - k_r;
    let scale_b = 0.5 / (1.0 - k_b);
    let scale_r = 0.5 / (1.0 - k_r);
    let y = k_r * r + k_g * g + k_b * b;
    let c_b = scale_b * (b - y);
    let c_r = scale_r * (r - y);
    let ly = u.p0.x * y;
    return sqrt(ly * ly + c_b * c_b + c_r * c_r);
}

fn dist(p1: u32, p2: u32) -> f32 {
    let a1 = channel(p1, 24u) / 255.0;
    let a2 = channel(p2, 24u) / 255.0;
    let d = dist_ycbcr(p1, p2);
    if (a1 < a2) {
        return a1 * d + 255.0 * (a2 - a1);
    }
    return a2 * d + 255.0 * (a1 - a2);
}

fn eq(p1: u32, p2: u32) -> bool {
    return dist(p1, p2) < u.p0.y;
}

// Corner blend types packed as f | g << 2 | j << 4 | k << 6.
@compute @workgroup_size(8, 8, 1)
fn prep(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= u.out_w || id.y >= u.out_rows) {
        return;
    }
    let x = i32(id.x);
    let y = i32(u.oy0 + id.y);
    let b = px(x, y - 1);
    let c = px(x + 1, y - 1);
    let e = px(x - 1, y);
    let f = px(x, y);
    let g = px(x + 1, y);
    let h = px(x + 2, y);
    let i = px(x - 1, y + 1);
    let j = px(x, y + 1);
    let k = px(x + 1, y + 1);
    let l = px(x + 2, y + 1);
    let n = px(x, y + 2);
    let o = px(x + 1, y + 2);
    var res = 0u;
    if (!((f == g && j == k) || (f == j && g == k))) {
        let jg = dist(i, f) + dist(f, c) + dist(n, k) + dist(k, h) + 4.0 * dist(j, g);
        let fk = dist(e, j) + dist(j, o) + dist(b, g) + dist(g, l) + 4.0 * dist(f, k);
        if (jg < fk) {
            let bt = select(1u, 2u, u.p0.z * jg < fk);
            if (f != g && f != j) {
                res = res | bt;
            }
            if (k != j && k != g) {
                res = res | (bt << 6u);
            }
        } else if (fk < jg) {
            let bt = select(1u, 2u, u.p0.z * fk < jg);
            if (j != f && j != k) {
                res = res | (bt << 4u);
            }
            if (g != f && g != k) {
                res = res | (bt << 2u);
            }
        }
    }
    dst[id.y * u.out_w + id.x] = vec4<f32>(f32(res), 0.0, 0.0, 0.0);
}

var<private> blk: array<u32, 36>;
var<private> blk_scale: u32;
var<private> blk_rot: u32;

// Index into the block after `blk_rot` clockwise rotations.
fn blk_index(i: u32, j: u32) -> u32 {
    var io = i;
    var jo = j;
    for (var r = 0u; r < blk_rot; r = r + 1u) {
        let t = io;
        io = blk_scale - 1u - jo;
        jo = t;
    }
    return io * blk_scale + jo;
}

fn gradient(m: u32, n: u32, front: u32, back: u32) -> u32 {
    let wf = (front >> 24u) * m;
    let wb = (back >> 24u) * (n - m);
    let ws = wf + wb;
    if (ws == 0u) {
        return 0u;
    }
    let r = (((front >> 16u) & 255u) * wf + ((back >> 16u) & 255u) * wb) / ws;
    let g = (((front >> 8u) & 255u) * wf + ((back >> 8u) & 255u) * wb) / ws;
    let b = ((front & 255u) * wf + (back & 255u) * wb) / ws;
    return ((ws / n) << 24u) | (r << 16u) | (g << 8u) | b;
}

fn put(i: u32, j: u32, col: u32) {
    blk[blk_index(i, j)] = col;
}

fn grad(i: u32, j: u32, m: u32, n: u32, col: u32) {
    let idx = blk_index(i, j);
    blk[idx] = gradient(m, n, col, blk[idx]);
}

//@BLEND_OPS@

fn rotate_info(b: u32, rot: u32) -> u32 {
    let s = rot * 2u;
    return ((b << s) | (b >> (8u - s))) & 255u;
}

fn blend_pixel(ker_in: array<u32, 9>, info: u32, rot: u32) {
    var ker = ker_in;
    // Kernel a..i viewed after `rot` clockwise rotations.
    var v: array<u32, 9>;
    for (var k = 0u; k < 9u; k = k + 1u) {
        var r = k / 3u;
        var c = k % 3u;
        for (var t = 0u; t < rot; t = t + 1u) {
            let tr = r;
            r = 2u - c;
            c = tr;
        }
        v[k] = ker[r * 3u + c];
    }
    let b = v[1];
    let c = v[2];
    let d = v[3];
    let e = v[4];
    let f = v[5];
    let g = v[6];
    let h = v[7];
    let i = v[8];
    let bl = rotate_info(info, rot);
    let bottom_r = (bl >> 4u) & 3u;
    let top_r = (bl >> 2u) & 3u;
    let bottom_l = (bl >> 6u) & 3u;
    if (bottom_r < 1u) {
        return;
    }
    var line = true;
    if (bottom_r < 2u) {
        if (top_r != 0u && !eq(e, g)) {
            line = false;
        } else if (bottom_l != 0u && !eq(e, c)) {
            line = false;
        } else {
            line = !(!eq(e, i) && eq(g, h) && eq(h, i) && eq(i, f) && eq(f, c));
        }
    }
    let col = select(h, f, dist(e, f) <= dist(e, h));
    let s = blk_scale;
    if (line) {
        let fg = dist(f, g);
        let hc = dist(h, c);
        let shallow = u.p0.w * fg <= hc && e != g && d != g;
        let steep = u.p0.w * hc <= fg && e != c && b != c;
        var kind = 3u;
        if (shallow && steep) {
            kind = 2u;
        } else if (shallow) {
            kind = 0u;
        } else if (steep) {
            kind = 1u;
        }
        apply_ops(kind, s, col);
    } else {
        apply_ops(4u, s, col);
    }
}

fn stored(x: i32, y: i32) -> u32 {
    if (x < 0 || y < i32(u.q0.y)) {
        return 0u;
    }
    return u32(aux[((u32(y) - u.q0.y) * u.src_w + u32(x)) * 4u]);
}

@compute @workgroup_size(8, 8, 1)
fn blend(@builtin(global_invocation_id) id: vec3<u32>) {
    let s = u.q0.x;
    if (id.x >= u.src_w || id.y >= u.out_rows / s) {
        return;
    }
    let x = i32(id.x);
    let y = i32(u.q0.z + id.y);
    blk_scale = s;
    let f = px(x, y);
    for (var t = 0u; t < s * s; t = t + 1u) {
        blk[t] = f;
    }
    // Corners of this pixel: bottom-right from its own kernel, the others from
    // the kernels of the pixels above, left and above-left.
    let info = ((stored(x, y) & 3u) << 4u)
        | (((stored(x, y - 1) >> 4u) & 3u) << 2u)
        | ((stored(x - 1, y - 1) >> 6u) & 3u)
        | (((stored(x - 1, y) >> 2u) & 3u) << 6u);
    if (info != 0u) {
        let ker = array<u32, 9>(
            px(x - 1, y - 1), px(x, y - 1), px(x + 1, y - 1),
            px(x - 1, y), f, px(x + 1, y),
            px(x - 1, y + 1), px(x, y + 1), px(x + 1, y + 1),
        );
        for (var rot = 0u; rot < 4u; rot = rot + 1u) {
            blk_rot = rot;
            blend_pixel(ker, info, rot);
        }
    }
    for (var i = 0u; i < s; i = i + 1u) {
        for (var j = 0u; j < s; j = j + 1u) {
            dst[(id.y * s + i) * u.out_w + id.x * s + j] = unpack(blk[i * s + j]);
        }
    }
}
