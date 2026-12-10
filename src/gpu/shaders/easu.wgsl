// AMD FidelityFX FSR1 EASU (src/fsr1.rs).
// p0 = (src_w / out_w, src_h / out_h, alpha needed, _).

fn luma2(p: vec4<f32>) -> f32 {
    return p.z * 0.5 + (p.x * 0.5 + p.y);
}

struct DirLen {
    dir: vec2<f32>,
    len: f32,
}

fn accumulate(acc: DirLen, w: f32, la: f32, lb: f32, lc: f32, ld: f32, le: f32) -> DirLen {
    var o = acc;
    let dc = ld - lc;
    let cb = lc - lb;
    let len_x0 = max(abs(dc), abs(cb));
    let dir_x = ld - lb;
    o.dir.x = o.dir.x + dir_x * w;
    var len_x = 0.0;
    if (len_x0 > 0.0) {
        len_x = clamp(abs(dir_x) / len_x0, 0.0, 1.0);
    }
    o.len = o.len + len_x * len_x * w;

    let ec = le - lc;
    let ca = lc - la;
    let len_y0 = max(abs(ec), abs(ca));
    let dir_y = le - la;
    o.dir.y = o.dir.y + dir_y * w;
    var len_y = 0.0;
    if (len_y0 > 0.0) {
        len_y = clamp(abs(dir_y) / len_y0, 0.0, 1.0);
    }
    o.len = o.len + len_y * len_y * w;
    return o;
}

struct Acc {
    c: vec3<f32>,
    w: f32,
}

fn tap(a: Acc, off: vec2<f32>, dir: vec2<f32>, len: vec2<f32>, lob: f32, clp: f32, c: vec4<f32>) -> Acc {
    let vx = (off.x * dir.x + off.y * dir.y) * len.x;
    let vy = (off.x * -dir.y + off.y * dir.x) * len.y;
    let d2 = min(vx * vx + vy * vy, clp);
    var wb = 2.0 / 5.0 * d2 - 1.0;
    let wa = lob * d2 - 1.0;
    wb = 25.0 / 16.0 * wb * wb - (25.0 / 16.0 - 1.0);
    let w = wb * wa * wa;
    return Acc(a.c + c.xyz * w, a.w + w);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= u.out_w || id.y >= u.out_rows) {
        return;
    }
    let sx = u.p0.x;
    let sy = u.p0.y;
    let ppx = f32(id.x) * sx + (0.5 * sx - 0.5);
    let ppy = f32(u.oy0 + id.y) * sy + (0.5 * sy - 0.5);
    let fx = floor(ppx);
    let fy = floor(ppy);
    let pp = vec2<f32>(ppx - fx, ppy - fy);
    let x = i32(fx);
    let y = i32(fy);
    //    b c
    //  e f g h
    //  i j k l
    //    n o
    let b = fetch(x, y - 1);
    let c = fetch(x + 1, y - 1);
    let e = fetch(x - 1, y);
    let f = fetch(x, y);
    let g = fetch(x + 1, y);
    let h = fetch(x + 2, y);
    let i = fetch(x - 1, y + 1);
    let j = fetch(x, y + 1);
    let k = fetch(x + 1, y + 1);
    let l = fetch(x + 2, y + 1);
    let n = fetch(x, y + 2);
    let o = fetch(x + 1, y + 2);
    let bl = luma2(b);
    let cl = luma2(c);
    let el = luma2(e);
    let fl = luma2(f);
    let gl = luma2(g);
    let hl = luma2(h);
    let il = luma2(i);
    let jl = luma2(j);
    let kl = luma2(k);
    let ll = luma2(l);
    let nl = luma2(n);
    let ol = luma2(o);

    var dl = DirLen(vec2<f32>(0.0), 0.0);
    dl = accumulate(dl, (1.0 - pp.x) * (1.0 - pp.y), bl, el, fl, gl, jl);
    dl = accumulate(dl, pp.x * (1.0 - pp.y), cl, fl, gl, hl, kl);
    dl = accumulate(dl, (1.0 - pp.x) * pp.y, fl, il, jl, kl, nl);
    dl = accumulate(dl, pp.x * pp.y, gl, jl, kl, ll, ol);

    var dir = dl.dir;
    let dir_len2 = dir.x * dir.x + dir.y * dir.y;
    var dir_r = 1.0;
    if (dir_len2 < 1.0 / 32768.0) {
        dir.x = 1.0;
    } else {
        dir_r = 1.0 / sqrt(dir_len2);
    }
    dir = dir * dir_r;
    var len = dl.len * 0.5;
    len = len * len;
    let stretch = (dir.x * dir.x + dir.y * dir.y) / max(abs(dir.x), abs(dir.y));
    let len2 = vec2<f32>(1.0 + (stretch - 1.0) * len, 1.0 - 0.5 * len);
    let lob = 0.5 + ((1.0 / 4.0 - 0.04) - 0.5) * len;
    let clp = 1.0 / lob;

    var a = Acc(vec3<f32>(0.0), 0.0);
    a = tap(a, vec2<f32>(0.0, -1.0) - pp, dir, len2, lob, clp, b);
    a = tap(a, vec2<f32>(1.0, -1.0) - pp, dir, len2, lob, clp, c);
    a = tap(a, vec2<f32>(-1.0, 1.0) - pp, dir, len2, lob, clp, i);
    a = tap(a, vec2<f32>(0.0, 1.0) - pp, dir, len2, lob, clp, j);
    a = tap(a, vec2<f32>(0.0, 0.0) - pp, dir, len2, lob, clp, f);
    a = tap(a, vec2<f32>(-1.0, 0.0) - pp, dir, len2, lob, clp, e);
    a = tap(a, vec2<f32>(1.0, 1.0) - pp, dir, len2, lob, clp, k);
    a = tap(a, vec2<f32>(2.0, 1.0) - pp, dir, len2, lob, clp, l);
    a = tap(a, vec2<f32>(2.0, 0.0) - pp, dir, len2, lob, clp, h);
    a = tap(a, vec2<f32>(1.0, 0.0) - pp, dir, len2, lob, clp, g);
    a = tap(a, vec2<f32>(1.0, 2.0) - pp, dir, len2, lob, clp, o);
    a = tap(a, vec2<f32>(0.0, 2.0) - pp, dir, len2, lob, clp, n);

    let mn = min(min(f.xyz, g.xyz), min(j.xyz, k.xyz));
    let mx = max(max(f.xyz, g.xyz), max(j.xyz, k.xyz));
    let rgb = min(max(a.c / a.w, mn), mx);
    var alpha = 1.0;
    if (u.p0.z > 0.5) {
        alpha = bilinear(ppx, ppy).w;
    }
    dst[id.y * u.out_w + id.x] = vec4<f32>(rgb, alpha);
}
