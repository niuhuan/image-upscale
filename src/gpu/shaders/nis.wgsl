// NVIDIA Image Scaling, SDR path (src/nis/mod.rs).
// aux = COEF_SCALE[64][6], COEF_USM[64][6], config[11]; p0 = (scale_x, scale_y, _, _).

const PHASES: u32 = 64u;
const USM: u32 = 384u;
const CFG: u32 = 768u;

fn cfgv(i: u32) -> f32 {
    return aux[CFG + i];
}

fn luma_at(x: i32, y: i32) -> f32 {
    let c = fetch(x, y);
    return 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
}

// GetEdgeMap at an already clamped pixel.
fn edge_at(x: i32, y: i32) -> vec4<f32> {
    var p: array<array<f32, 3>, 3>;
    for (var i = 0; i < 3; i = i + 1) {
        for (var j = 0; j < 3; j = j + 1) {
            p[i][j] = luma_at(x + j - 1, y + i - 1);
        }
    }
    let g_0 = abs(p[0][0] + p[0][1] + p[0][2] - p[2][0] - p[2][1] - p[2][2]);
    let g_45 = abs(p[1][0] + p[0][0] + p[0][1] - p[2][1] - p[2][2] - p[1][2]);
    let g_90 = abs(p[0][0] + p[1][0] + p[2][0] - p[0][2] - p[1][2] - p[2][2]);
    let g_135 = abs(p[1][0] + p[2][0] + p[2][1] - p[0][1] - p[0][2] - p[1][2]);
    let g_0_90_max = max(g_0, g_90);
    let g_0_90_min = min(g_0, g_90);
    let g_45_135_max = max(g_45, g_135);
    let g_45_135_min = min(g_45, g_135);
    if (g_0_90_max + g_45_135_max == 0.0) {
        return vec4<f32>(0.0);
    }
    let e_0_90 = min(g_0_90_max / (g_0_90_max + g_45_135_max), 1.0);
    let e_45_135 = 1.0 - e_0_90;
    let detect_ratio = cfgv(0u);
    let detect_thres = cfgv(1u);
    let c_0_90 = g_0_90_max > g_0_90_min * detect_ratio
        && g_0_90_max > detect_thres
        && g_0_90_max > g_45_135_min;
    let c_45_135 = g_45_135_max > g_45_135_min * detect_ratio
        && g_45_135_max > detect_thres
        && g_45_135_max > g_0_90_min;
    let c_g_0_90 = g_0_90_max == g_0;
    let c_g_45_135 = g_45_135_max == g_45;
    let both = c_0_90 && c_45_135;
    let f_e_0_90 = select(1.0, e_0_90, both);
    let f_e_45_135 = select(1.0, e_45_135, both);
    return vec4<f32>(
        select(0.0, f_e_0_90, c_0_90 && c_g_0_90),
        select(0.0, f_e_0_90, c_0_90 && !c_g_0_90),
        select(0.0, f_e_45_135, c_45_135 && c_g_45_135),
        select(0.0, f_e_45_135, c_45_135 && !c_g_45_135),
    );
}

fn lti(p: array<f32, 6>, phase: u32) -> f32 {
    let selector = phase <= PHASES / 2u;
    let sel_a = select(p[3], p[0], selector);
    let a_min = min(min(p[1], p[2]), sel_a);
    let a_max = max(max(p[1], p[2]), sel_a);
    let sel_b = select(p[5], p[2], selector);
    let b_min = min(min(p[3], p[4]), sel_b);
    let b_max = max(max(p[3], p[4]), sel_b);
    let a_cont = a_max - a_min;
    let b_cont = b_max - b_min;
    let cont_ratio = max(a_cont, b_cont) / (min(a_cont, b_cont) + cfgv(4u));
    return 1.0 - clamp((cont_ratio - cfgv(2u)) * cfgv(3u), 0.0, 1.0);
}

fn poly6(p_in: array<f32, 6>, phase_in: u32) -> f32 {
    var p = p_in;
    let phase = min(phase_in, PHASES - 1u);
    var y = 0.0;
    var y_usm = 0.0;
    for (var i = 0u; i < 6u; i = i + 1u) {
        y = y + aux[phase * 6u + i] * p[i];
        y_usm = y_usm + aux[USM + phase * 6u + i] * p[i];
    }
    let y_scale = 1.0 - clamp((y - cfgv(5u)) * cfgv(6u), 0.0, 1.0);
    let y_sharpness = y_scale * cfgv(8u) + cfgv(7u);
    y_usm = y_usm * y_sharpness;
    let limit = (y_scale * cfgv(10u) + cfgv(9u)) * y;
    y_usm = min(max(y_usm, -limit), limit);
    y_usm = y_usm * lti(p, phase);
    return y + y_usm;
}

fn filter_normal(p: ptr<function, array<array<f32, 6>, 6>>, fx_int: u32, fy_int: u32) -> f32 {
    let cy = min(fy_int, PHASES - 1u) * 6u;
    let cx = min(fx_int, PHASES - 1u) * 6u;
    var h = 0.0;
    for (var j = 0u; j < 6u; j = j + 1u) {
        var v = 0.0;
        for (var i = 0u; i < 6u; i = i + 1u) {
            v = v + (*p)[i][j] * aux[cy + i];
        }
        h = h + v * aux[cx + j];
    }
    return h;
}

fn dir_filters(
    p: ptr<function, array<array<f32, 6>, 6>>,
    fx: f32,
    fy: f32,
    fx_int: u32,
    fy_int: u32,
    w: vec4<f32>,
) -> f32 {
    var f = 0.0;
    if (w.x > 0.0) {
        var interp: array<f32, 6>;
        for (var i = 0u; i < 6u; i = i + 1u) {
            interp[i] = lerp((*p)[i][2], (*p)[i][3], fx);
        }
        f = f + poly6(interp, fy_int) * w.x;
    }
    if (w.y > 0.0) {
        var interp: array<f32, 6>;
        for (var i = 0u; i < 6u; i = i + 1u) {
            interp[i] = lerp((*p)[2][i], (*p)[3][i], fy);
        }
        f = f + poly6(interp, fx_int) * w.y;
    }
    if (w.z > 0.0) {
        var ph = 0.5 + 0.5 * (fx - fy);
        var t: array<f32, 7>;
        t[1] = lerp((*p)[2][1], (*p)[1][2], ph);
        t[3] = lerp((*p)[3][2], (*p)[2][3], ph);
        t[5] = lerp((*p)[4][3], (*p)[3][4], ph);
        ph = ph - 0.5;
        let pos = ph >= 0.0;
        let a = select((*p)[2][0], (*p)[0][2], pos);
        let b = select((*p)[3][1], (*p)[1][3], pos);
        let c = select((*p)[4][2], (*p)[2][4], pos);
        let d = select((*p)[5][3], (*p)[3][5], pos);
        t[0] = lerp((*p)[1][1], a, abs(ph));
        t[2] = lerp((*p)[2][2], b, abs(ph));
        t[4] = lerp((*p)[3][3], c, abs(ph));
        t[6] = lerp((*p)[4][4], d, abs(ph));
        var pp = fx + fy;
        var shift = 0u;
        if (pp >= 1.0) {
            pp = pp - 1.0;
            shift = 1u;
        }
        var interp: array<f32, 6>;
        for (var i = 0u; i < 6u; i = i + 1u) {
            interp[i] = t[i + shift];
        }
        f = f + poly6(interp, u32(pp * 64.0)) * w.z;
    }
    if (w.w > 0.0) {
        var ph = 0.5 * (fx + fy);
        var t: array<f32, 7>;
        t[1] = lerp((*p)[3][1], (*p)[4][2], ph);
        t[3] = lerp((*p)[2][2], (*p)[3][3], ph);
        t[5] = lerp((*p)[1][3], (*p)[2][4], ph);
        ph = ph - 0.5;
        let pos = ph >= 0.0;
        let a = select((*p)[3][0], (*p)[5][2], pos);
        let b = select((*p)[2][1], (*p)[4][3], pos);
        let c = select((*p)[1][2], (*p)[3][4], pos);
        let d = select((*p)[0][3], (*p)[2][5], pos);
        t[0] = lerp((*p)[4][1], a, abs(ph));
        t[2] = lerp((*p)[3][2], b, abs(ph));
        t[4] = lerp((*p)[2][3], c, abs(ph));
        t[6] = lerp((*p)[1][4], d, abs(ph));
        var pp = 1.0 + (fx - fy);
        var shift = 0u;
        if (pp >= 1.0) {
            pp = pp - 1.0;
            shift = 1u;
        }
        var interp: array<f32, 6>;
        for (var i = 0u; i < 6u; i = i + 1u) {
            interp[i] = t[i + shift];
        }
        f = f + poly6(interp, u32(pp * 64.0)) * w.w;
    }
    return f;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= u.out_w || id.y >= u.out_rows) {
        return;
    }
    let src_x = (0.5 + f32(id.x)) * u.p0.x - 0.5;
    let src_y = (0.5 + f32(u.oy0 + id.y)) * u.p0.y - 0.5;
    let x0f = floor(src_x);
    let y0f = floor(src_y);
    let fx = src_x - x0f;
    let fy = src_y - y0f;
    let fx_int = u32(fx * f32(PHASES));
    let fy_int = u32(fy * f32(PHASES));
    let x0 = i32(x0f);
    let y0 = i32(y0f);

    let mw = i32(u.src_w) - 1;
    let mh = i32(u.src_h) - 1;
    let e00 = edge_at(clamp(x0, 0, mw), clamp(y0, 0, mh));
    let e01 = edge_at(clamp(x0 + 1, 0, mw), clamp(y0, 0, mh));
    let e10 = edge_at(clamp(x0, 0, mw), clamp(y0 + 1, 0, mh));
    let e11 = edge_at(clamp(x0 + 1, 0, mw), clamp(y0 + 1, 0, mh));
    let h0 = lerp4(e00, e01, fx);
    let h1 = lerp4(e10, e11, fx);
    let w = lerp4(h0, h1, fy);

    var p: array<array<f32, 6>, 6>;
    for (var i = 0; i < 6; i = i + 1) {
        for (var j = 0; j < 6; j = j + 1) {
            p[i][j] = luma_at(x0 + j - 2, y0 + i - 2);
        }
    }
    let base = 1.0 - w.x - w.y - w.z - w.w;
    let op_y = filter_normal(&p, fx_int, fy_int) * base + dir_filters(&p, fx, fy, fx_int, fy_int, w);

    let op = bilinear(src_x, src_y);
    let corr = op_y - (0.2126 * op.x + 0.7152 * op.y + 0.0722 * op.z);
    dst[id.y * u.out_w + id.x] = vec4<f32>(saturate3(op.xyz + corr), op.w);
}
