// AMD FidelityFX FSR1 RCAS (src/rcas.rs). p0.x = sharpness, q0.x = denoise.

const LIMIT: f32 = 0.25 - 1.0 / 16.0;
const NEG_MAX: f32 = -3.402823e38;

fn luma2(p: vec4<f32>) -> f32 {
    return p.z * 0.5 + (p.x * 0.5 + p.y);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= u.out_w || id.y >= u.out_rows) {
        return;
    }
    let x = i32(id.x);
    let y = i32(u.oy0 + id.y);
    let b = fetch(x, y - 1);
    let d = fetch(x - 1, y);
    let e = fetch(x, y);
    let f = fetch(x + 1, y);
    let h = fetch(x, y + 1);
    let bl = luma2(b);
    let dl = luma2(d);
    let el = luma2(e);
    let fl = luma2(f);
    let hl = luma2(h);
    let range = max(max(max(bl, dl), max(el, fl)), hl) - min(min(min(bl, dl), min(el, fl)), hl);
    var nz = 0.0;
    if (range > 0.0) {
        nz = clamp(abs(0.25 * (bl + dl + fl + hl) - el) / range, 0.0, 1.0);
    }
    nz = -0.5 * nz + 1.0;

    let mn4 = min(min(b.xyz, d.xyz), min(f.xyz, h.xyz));
    let mx4 = max(max(b.xyz, d.xyz), max(f.xyz, h.xyz));
    let hit_min = select(vec3<f32>(0.0), min(mn4, e.xyz) / (4.0 * mx4), mx4 > vec3<f32>(0.0));
    let denom = 4.0 * mn4 - 4.0;
    let hit_max = select(vec3<f32>(NEG_MAX), (1.0 - max(mx4, e.xyz)) / denom, denom != vec3<f32>(0.0));
    let l = max(-hit_min, hit_max);
    var lobe = max(-LIMIT, min(max(max(l.x, l.y), l.z), 0.0)) * u.p0.x;
    if (u.q0.x != 0u) {
        lobe = lobe * nz;
    }
    let rcp = 1.0 / (4.0 * lobe + 1.0);
    let rgb = saturate3((lobe * (b.xyz + d.xyz + h.xyz + f.xyz) + e.xyz) * rcp);
    dst[id.y * u.out_w + id.x] = vec4<f32>(rgb, e.w);
}
