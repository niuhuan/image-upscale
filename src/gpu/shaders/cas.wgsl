// AMD FidelityFX CAS, sharpen-only (src/cas.rs). p0.x = peak.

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
    // Green drives the weight for all channels.
    let mn = min(min(min(b.y, d.y), min(e.y, f.y)), h.y);
    let mx = max(max(max(b.y, d.y), max(e.y, f.y)), h.y);
    var amp = 0.0;
    if (mx > 0.0) {
        amp = sqrt(clamp(min(mn, 1.0 - mx) / mx, 0.0, 1.0));
    }
    let w = amp * u.p0.x;
    let rcp = 1.0 / (1.0 + 4.0 * w);
    let rgb = saturate3((b.xyz * w + d.xyz * w + f.xyz * w + h.xyz * w + e.xyz) * rcp);
    dst[id.y * u.out_w + id.x] = vec4<f32>(rgb, e.w);
}
