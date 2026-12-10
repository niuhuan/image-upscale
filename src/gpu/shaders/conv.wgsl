// Generic convolution-network kernels (see src/gpu/cnn.rs).
// Textures are channel-planar inside `arena`; offsets are in units of one
// tile plane (`w * h` floats).

struct Cfg {
    w: u32,
    h: u32,
    // conv: output channels; shuffle: output channels (1 or 4).
    cout: u32,
    dst: u32,
    // conv: first tap; shuffle: source texture.
    tap_start: u32,
    tap_count: u32,
    // conv: bias offset in `params`; shuffle: offset of (lo, hi).
    bias: u32,
    // conv: 0 none, 1 relu, 2 clamp01, 3 prelu; shuffle: 0 broadcast, 1 clamp, 2 add bilinear.
    post: u32,
    // conv: prelu slopes offset; shuffle: channels of the bilinear base texture.
    alpha: u32,
    add_scalar: u32,
    // conv: residual texture; shuffle: bilinear base texture.
    add_tex: u32,
    zero_pad: u32,
}

struct Tap {
    src: u32,
    cin: u32,
    dx: i32,
    dy: i32,
    act: u32,
    weights: u32,
    pad0: u32,
    pad1: u32,
}

const NONE: u32 = 0xffffffffu;

@group(0) @binding(0) var<storage, read_write> arena: array<f32>;
@group(0) @binding(1) var<storage, read> params: array<f32>;
@group(0) @binding(2) var<storage, read> taps: array<Tap>;
@group(0) @binding(3) var<uniform> cfg: Cfg;

@compute @workgroup_size(8, 8, 1)
fn conv(@builtin(global_invocation_id) id: vec3<u32>) {
    let w = cfg.w;
    let h = cfg.h;
    if (id.x >= w || id.y >= h || id.z >= cfg.cout) {
        return;
    }
    let plane = w * h;
    let oc = id.z;
    var acc = params[cfg.bias + oc];
    for (var t = 0u; t < cfg.tap_count; t = t + 1u) {
        let tap = taps[cfg.tap_start + t];
        var sx = i32(id.x) + tap.dx;
        var sy = i32(id.y) + tap.dy;
        if (cfg.zero_pad != 0u) {
            if (sx < 0 || sy < 0 || sx >= i32(w) || sy >= i32(h)) {
                continue;
            }
        } else {
            sx = clamp(sx, 0, i32(w) - 1);
            sy = clamp(sy, 0, i32(h) - 1);
        }
        let base = tap.src * plane + u32(sy) * w + u32(sx);
        let wb = tap.weights + oc * tap.cin;
        for (var c = 0u; c < tap.cin; c = c + 1u) {
            var v = arena[base + c * plane];
            if (tap.act == 1u) {
                v = max(v, 0.0);
            } else if (tap.act == 2u) {
                v = max(-v, 0.0);
            }
            acc = acc + params[wb + c] * v;
        }
    }
    if (cfg.post == 1u) {
        acc = max(acc, 0.0);
    } else if (cfg.post == 2u) {
        acc = clamp(acc, 0.0, 1.0);
    } else if (cfg.post == 3u) {
        acc = max(acc, 0.0) + params[cfg.alpha + oc] * min(acc, 0.0);
    }
    let pix = id.y * w + id.x;
    if (cfg.add_scalar != NONE) {
        acc = acc + arena[cfg.add_scalar * plane + pix];
    }
    if (cfg.add_tex != NONE) {
        acc = acc + arena[cfg.add_tex * plane + oc * plane + pix];
    }
    arena[cfg.dst * plane + oc * plane + pix] = acc;
}

fn texel(base: u32, channels: u32, x: i32, y: i32) -> vec4<f32> {
    let w = cfg.w;
    let h = cfg.h;
    let cx = u32(clamp(x, 0, i32(w) - 1));
    let cy = u32(clamp(y, 0, i32(h) - 1));
    let i = base * w * h + cy * w + cx;
    if (channels == 1u) {
        return vec4<f32>(arena[i], 0.0, 0.0, 1.0);
    }
    let p = w * h;
    return vec4<f32>(arena[i], arena[i + p], arena[i + 2u * p], arena[i + 3u * p]);
}

// Bilinear sample where integer coordinates hit texel centres, clamped to edge.
fn bilinear(base: u32, channels: u32, x: f32, y: f32) -> vec4<f32> {
    let fx = floor(x);
    let fy = floor(y);
    let tx = x - fx;
    let ty = y - fy;
    let x0 = i32(fx);
    let y0 = i32(fy);
    let a = texel(base, channels, x0, y0);
    let b = texel(base, channels, x0 + 1, y0);
    let c = texel(base, channels, x0, y0 + 1);
    let d = texel(base, channels, x0 + 1, y0 + 1);
    let top = a + (b - a) * tx;
    let bottom = c + (d - c) * tx;
    return top + (bottom - top) * ty;
}

@compute @workgroup_size(8, 8, 1)
fn shuffle(@builtin(global_invocation_id) id: vec3<u32>) {
    let w = cfg.w;
    let h = cfg.h;
    let ow = w * 2u;
    let oh = h * 2u;
    if (id.x >= ow || id.y >= oh) {
        return;
    }
    let plane = w * h;
    let k = (id.y & 1u) * 2u + (id.x & 1u);
    let c0 = arena[cfg.tap_start * plane + k * plane + (id.y / 2u) * w + id.x / 2u];
    var px = vec4<f32>(c0, c0, c0, 1.0);
    if (cfg.post == 1u) {
        px = vec4<f32>(clamp(c0, params[cfg.bias], params[cfg.bias + 1u]), 0.0, 0.0, 1.0);
    } else if (cfg.post == 2u) {
        let m = bilinear(
            cfg.add_tex,
            cfg.alpha,
            (f32(id.x) + 0.5) * 0.5 - 0.5,
            (f32(id.y) + 0.5) * 0.5 - 0.5,
        );
        px = vec4<f32>(m.x + c0, m.y + c0, m.z + c0, m.w);
    }
    let oplane = ow * oh;
    let o = cfg.dst * plane + id.y * ow + id.x;
    for (var c = 0u; c < cfg.cout; c = c + 1u) {
        arena[o + c * oplane] = px[c];
    }
}
