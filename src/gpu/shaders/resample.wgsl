// Separable resampling (src/resample.rs). `aux` holds each output's first
// source index (as f32) followed by `[output][len]` weights; q0.x = len.

@compute @workgroup_size(8, 8, 1)
fn horizontal(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= u.out_w || id.y >= u.out_rows) {
        return;
    }
    let len = u.q0.x;
    let start = u32(aux[id.x]);
    let row = id.y * u.src_w + start;
    let wo = u.out_w + id.x * len;
    var acc = vec4<f32>(0.0);
    for (var k = 0u; k < len; k = k + 1u) {
        acc = acc + src[row + k] * aux[wo + k];
    }
    dst[id.y * u.out_w + id.x] = acc;
}

@compute @workgroup_size(8, 8, 1)
fn vertical(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= u.out_w || id.y >= u.out_rows) {
        return;
    }
    let len = u.q0.x;
    let y = u.oy0 + id.y;
    let start = u32(aux[y]) - u.sy0;
    let wo = u.out_h + y * len;
    var acc = vec4<f32>(0.0);
    for (var k = 0u; k < len; k = k + 1u) {
        acc = acc + src[(start + k) * u.src_w + id.x] * aux[wo + k];
    }
    dst[id.y * u.out_w + id.x] = acc;
}
