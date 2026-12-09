pub(crate) type Rgba = [f32; 4];

#[derive(Clone)]
pub(crate) struct Plane<T> {
    pub w: usize,
    pub h: usize,
    pub data: Vec<T>,
}

impl<T: Copy + Default> Plane<T> {
    pub fn new(w: usize, h: usize) -> Self {
        Self {
            w,
            h,
            data: vec![T::default(); w * h],
        }
    }

    #[inline(always)]
    pub fn at(&self, x: usize, y: usize) -> T {
        self.data[y * self.w + x]
    }

    #[inline(always)]
    pub fn clamped(&self, x: isize, y: isize) -> T {
        let x = x.clamp(0, self.w as isize - 1) as usize;
        let y = y.clamp(0, self.h as isize - 1) as usize;
        self.data[y * self.w + x]
    }

    pub fn map<U: Copy + Default>(&self, f: impl Fn(T) -> U) -> Plane<U> {
        Plane {
            w: self.w,
            h: self.h,
            data: self.data.iter().map(|&v| f(v)).collect(),
        }
    }

    pub fn crop(&self, x0: usize, y0: usize, w: usize, h: usize) -> Plane<T> {
        let mut data = Vec::with_capacity(w * h);
        for y in y0..y0 + h {
            data.extend_from_slice(&self.data[y * self.w + x0..y * self.w + x0 + w]);
        }
        Plane { w, h, data }
    }

    pub fn paste(
        &mut self,
        src: &Plane<T>,
        sx: usize,
        sy: usize,
        w: usize,
        h: usize,
        dx: usize,
        dy: usize,
    ) {
        for y in 0..h {
            let s = (sy + y) * src.w + sx;
            let d = (dy + y) * self.w + dx;
            self.data[d..d + w].copy_from_slice(&src.data[s..s + w]);
        }
    }
}

pub(crate) trait Lerp: Copy {
    fn lerp(a: Self, b: Self, t: f32) -> Self;
}

impl Lerp for f32 {
    #[inline(always)]
    fn lerp(a: Self, b: Self, t: f32) -> Self {
        a + (b - a) * t
    }
}

impl Lerp for Rgba {
    #[inline(always)]
    fn lerp(a: Self, b: Self, t: f32) -> Self {
        [
            a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t,
            a[3] + (b[3] - a[3]) * t,
        ]
    }
}

impl<T: Copy + Default + Lerp> Plane<T> {
    /// Bilinear sample where integer coordinates hit texel centres, clamped to edge.
    #[inline(always)]
    pub fn bilinear(&self, x: f32, y: f32) -> T {
        let fx = x.floor();
        let fy = y.floor();
        let tx = x - fx;
        let ty = y - fy;
        let (x0, y0) = (fx as isize, fy as isize);
        let top = T::lerp(self.clamped(x0, y0), self.clamped(x0 + 1, y0), tx);
        let bottom = T::lerp(self.clamped(x0, y0 + 1), self.clamped(x0 + 1, y0 + 1), tx);
        T::lerp(top, bottom, ty)
    }
}

impl<T: Copy + Default + Send + Sync> Plane<T> {
    /// Builds a plane by evaluating `f(x, y)` for every pixel, in parallel by rows.
    pub fn from_fn(w: usize, h: usize, f: impl Fn(usize, usize) -> T + Sync + Send) -> Self {
        let mut out = Plane::new(w, h);
        crate::par::rows(&mut out.data, w, |y, row| {
            for (x, v) in row.iter_mut().enumerate() {
                *v = f(x, y);
            }
        });
        out
    }
}

#[inline(always)]
pub(crate) fn luma709(c: Rgba) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// Full-range BT.709 RGB -> (Y, Cb, Cr) with Cb/Cr centred on 0.
#[inline(always)]
pub(crate) fn rgb_to_ycbcr(c: Rgba) -> [f32; 3] {
    let y = luma709(c);
    [y, (c[2] - y) / 1.8556, (c[0] - y) / 1.5748]
}

#[inline(always)]
pub(crate) fn ycbcr_to_rgb(y: f32, cb: f32, cr: f32) -> [f32; 3] {
    let r = y + 1.5748 * cr;
    let b = y + 1.8556 * cb;
    let g = (y - 0.2126 * r - 0.0722 * b) / 0.7152;
    [r, g, b]
}

#[inline(always)]
pub(crate) fn saturate(v: f32) -> f32 {
    v.clamp(0.0, 1.0)
}
