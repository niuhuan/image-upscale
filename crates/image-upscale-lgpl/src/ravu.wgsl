// image-upscale-lgpl: RAVU-lite r3 compute kernel.
// RAVU algorithm and weights: Copyright (C) bjin (mpv-prescalers).
// WGSL port Copyright (C) 2026 niuhuan
//
// This library is free software; you can redistribute it and/or modify it
// under the terms of the GNU Lesser General Public License as published by the
// Free Software Foundation; either version 3 of the License, or (at your
// option) any later version. See the LICENSE files of this crate.
//
// Port of `ravu.rs`. One invocation per source pixel; it writes the 2x2 block.
// Bindings follow image-upscale's band layout: `src` rows [sy0, sy0 + src_rows)
// with luma in .x, `dst` output rows [oy0, oy0 + out_rows), `aux` the LUT.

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
    // (anti_ringing, ar_taps_mask, _, _)
    q0: vec4<u32>,
}

@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> aux: array<f32>;
@group(0) @binding(3) var<uniform> u: Band;

const PI: f32 = 3.14159265358979;
const EPS: f32 = 1.1920929e-7;
const W_CORNER: f32 = 0.10186806;
const W_EDGE: f32 = 0.11543164;
const W_CENTRE: f32 = 0.13080118;
const TEXELS: u32 = 13u;

fn luma(x: i32, y: i32) -> f32 {
    let cx = clamp(x, 0, i32(u.src_w) - 1);
    let cy = clamp(y, 0, i32(u.src_h) - 1) - i32(u.sy0);
    return src[u32(cy) * u.src_w + u32(cx)].x;
}

fn texel(row: u32, k: u32) -> vec4<f32> {
    let o = (row * TEXELS + k) * 4u;
    return vec4<f32>(aux[o], aux[o + 1u], aux[o + 2u], aux[o + 3u]);
}

fn pow32(v: vec4<f32>) -> vec4<f32> {
    let v2 = v * v;
    let v4 = v2 * v2;
    let v8 = v4 * v4;
    let v16 = v8 * v8;
    return v16 * v16;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let rows = u.out_rows / 2u;
    if (id.x >= u.src_w || id.y >= rows) {
        return;
    }
    let x = i32(id.x);
    let y = i32(u.oy0 / 2u + id.y);

    // l[i * 5 + j] sits at offset (i - 2, j - 2), as in the hook.
    var l: array<f32, 25>;
    for (var i = 0; i < 5; i = i + 1) {
        for (var j = 0; j < 5; j = j + 1) {
            l[i * 5 + j] = luma(x + i - 2, y + j - 2);
        }
    }

    var a = 0.0;
    var b = 0.0;
    var d = 0.0;
    for (var i = 1; i < 4; i = i + 1) {
        for (var j = 1; j < 4; j = j + 1) {
            let gx = (l[(i + 1) * 5 + j] - l[(i - 1) * 5 + j]) / 2.0;
            let gy = (l[i * 5 + j + 1] - l[i * 5 + j - 1]) / 2.0;
            var wt = W_EDGE;
            if (i == 2 && j == 2) {
                wt = W_CENTRE;
            } else if (i != 2 && j != 2) {
                wt = W_CORNER;
            }
            a = a + gx * gx * wt;
            b = b + gx * gy * wt;
            d = d + gy * gy * wt;
        }
    }
    let t = a + d;
    let det = a * d - b * b;
    let delta = sqrt(max(t * t / 4.0 - det, 0.0));
    let l1 = t / 2.0 + delta;
    let l2 = t / 2.0 - delta;
    let sqrt_l1 = sqrt(max(l1, 0.0));
    let sqrt_l2 = sqrt(max(l2, 0.0));
    var theta = 0.0;
    if (abs(b) >= EPS) {
        let v = atan2(l1 - a, b) + PI;
        theta = v - PI * floor(v / PI);
    }
    let lambda = sqrt_l1;
    var mu = 0.0;
    if (sqrt_l1 + sqrt_l2 >= EPS) {
        mu = (sqrt_l1 - sqrt_l2) / (sqrt_l1 + sqrt_l2);
    }
    let angle = min(u32(max(floor(theta * 24.0 / PI), 0.0)), 23u);
    var strength = 0u;
    if (lambda >= 0.05) {
        strength = 3u;
    } else if (lambda >= 0.016) {
        strength = 2u;
    } else if (lambda >= 0.004) {
        strength = 1u;
    }
    var coherence = 0u;
    if (mu >= 0.5) {
        coherence = 2u;
    } else if (mu >= 0.25) {
        coherence = 1u;
    }
    let row = (angle * 4u + strength) * 3u + coherence;

    let ar = u.q0.x != 0u;
    var res = vec4<f32>(0.0);
    var lo = vec4<f32>(0.0);
    var hi = vec4<f32>(0.0);
    var lo2 = vec4<f32>(0.0);
    var hi2 = vec4<f32>(0.0);
    for (var k = 0u; k < 12u; k = k + 1u) {
        let wv = texel(row, k);
        let wr = wv.wzyx;
        let p = l[k];
        let q = l[24u - k];
        res = res + p * wv + q * wr;
        if (ar && ((u.q0.y >> k) & 1u) != 0u) {
            let cg = vec4<f32>(0.1 + p, 1.1 - p, 0.1 + q, 1.1 - q);
            let p32 = pow32(cg);
            let wg = max(wv, vec4<f32>(0.0));
            let wrr = max(wr, vec4<f32>(0.0));
            hi = hi + p32.x * wg + p32.z * wrr;
            lo = lo + p32.y * wg + p32.w * wrr;
            hi2 = hi2 + p32.x * cg.x * wg + p32.z * cg.z * wrr;
            lo2 = lo2 + p32.y * cg.y * wg + p32.w * cg.w * wrr;
        }
    }
    let wv = texel(row, 12u);
    let centre = l[12];
    res = res + centre * wv;
    var sub: vec4<f32>;
    if (!ar) {
        sub = clamp(res, vec4<f32>(0.0), vec4<f32>(1.0));
    } else {
        let cg = vec2<f32>(0.1 + centre, 1.1 - centre);
        let p32 = pow32(vec4<f32>(cg, 0.0, 0.0));
        let wg = max(wv, vec4<f32>(0.0));
        hi = hi + p32.x * wg;
        lo = lo + p32.y * wg;
        hi2 = hi2 + p32.x * cg.x * wg;
        lo2 = lo2 + p32.y * cg.y * wg;
        let lo_b = 1.1 - lo2 / lo;
        let hi_b = hi2 / hi - 0.1;
        let clamped = min(max(res, lo_b), hi_b);
        sub = res + (clamped - res) * 0.8;
    }

    // Step 2: out(2x + dx, 2y + dy) = sub[dx * 2 + dy].
    let ow = u.out_w;
    let r0 = (2u * id.y) * ow + 2u * id.x;
    let r1 = r0 + ow;
    dst[r0] = vec4<f32>(sub.x, 0.0, 0.0, 0.0);
    dst[r1] = vec4<f32>(sub.y, 0.0, 0.0, 0.0);
    dst[r0 + 1u] = vec4<f32>(sub.z, 0.0, 0.0, 0.0);
    dst[r1 + 1u] = vec4<f32>(sub.w, 0.0, 0.0, 0.0);
}
