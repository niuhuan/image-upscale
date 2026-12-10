//! wgpu compute backend. Images live in storage buffers as `f32`; kernels are
//! WGSL ports of the CPU code in the sibling modules.
//!
//! Two binding layouts are used:
//! - band: `src` (read), `dst` (read-write), `aux` (read), uniform `Band`;
//!   for per-pixel image kernels run over horizontal bands of rows.
//! - conv: `arena` (read-write), `params` (read), `taps` (read), uniform;
//!   for the convolution networks, see [`cnn`].

mod band;
#[cfg(any(
    feature = "anime4k",
    feature = "acnet",
    feature = "artcnn",
    all(feature = "lgpl", feature = "cunny")
))]
mod cnn;
#[cfg(any(
    feature = "anime4k",
    feature = "acnet",
    feature = "artcnn",
    all(feature = "lgpl", feature = "cunny")
))]
mod graph;

use std::collections::HashMap;
use std::future::Future;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use wgpu::util::DeviceExt;

use crate::Error;
use crate::device::{DeviceList, GpuDeviceInfo, GpuError, GpuKind};

#[cfg(any(feature = "anime4k", feature = "acnet"))]
pub(crate) use graph::Act as GraphAct;
#[cfg(any(
    feature = "anime4k",
    feature = "acnet",
    feature = "artcnn",
    all(feature = "lgpl", feature = "cunny")
))]
pub(crate) use graph::{Graph, Post, ShuffleMode, Tap};

/// Upper bound for one buffer, also below every adapter's binding limit.
const MAX_BUDGET: u64 = 128 << 20;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Layout {
    Band,
    Conv,
}

pub(crate) struct Context {
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: GpuDeviceInfo,
    band_layout: wgpu::BindGroupLayout,
    conv_layout: wgpu::BindGroupLayout,
    band_pipeline_layout: wgpu::PipelineLayout,
    conv_pipeline_layout: wgpu::PipelineLayout,
    pipelines: Mutex<HashMap<(&'static str, &'static str), wgpu::ComputePipeline>>,
    #[cfg(any(
        feature = "anime4k",
        feature = "acnet",
        feature = "artcnn",
        all(feature = "lgpl", feature = "cunny")
    ))]
    graphs: Mutex<HashMap<usize, Arc<cnn::Weights>>>,
    lost: Arc<Mutex<Option<String>>>,
    /// Bytes allowed in one buffer.
    budget: AtomicU64,
}

/// Minimal executor: wgpu futures on native backends resolve during `poll`.
fn block_on<F: Future>(fut: F) -> F::Output {
    struct ThreadWaker(std::thread::Thread);
    impl std::task::Wake for ThreadWaker {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
    }
    let waker = Arc::new(ThreadWaker(std::thread::current())).into();
    let mut cx = std::task::Context::from_waker(&waker);
    let mut fut = std::pin::pin!(fut);
    loop {
        match fut.as_mut().poll(&mut cx) {
            std::task::Poll::Ready(v) => return v,
            std::task::Poll::Pending => std::thread::park(),
        }
    }
}

fn backend_err(e: impl std::fmt::Display) -> Error {
    Error::Gpu(GpuError::Backend(e.to_string()))
}

fn info_of(adapter: wgpu::Adapter) -> GpuDeviceInfo {
    let i = adapter.get_info();
    let kind = match i.device_type {
        wgpu::DeviceType::DiscreteGpu => GpuKind::Discrete,
        wgpu::DeviceType::IntegratedGpu => GpuKind::Integrated,
        wgpu::DeviceType::VirtualGpu => GpuKind::Virtual,
        wgpu::DeviceType::Cpu => GpuKind::Software,
        wgpu::DeviceType::Other => GpuKind::Other,
    };
    let driver = [i.driver.as_str(), i.driver_info.as_str()]
        .iter()
        .filter(|s| !s.is_empty())
        .copied()
        .collect::<Vec<_>>()
        .join(" ");
    GpuDeviceInfo {
        name: i.name,
        backend: format!("{:?}", i.backend),
        kind,
        vendor: i.vendor,
        device: i.device,
        driver,
        adapter,
    }
}

fn panic_message(p: Box<dyn std::any::Any + Send>) -> String {
    p.downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| p.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "driver panicked".into())
}

pub(crate) fn enumerate() -> DeviceList {
    let probe = std::panic::catch_unwind(|| {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let wanted = wgpu::Backends::from_env();
        // GL duplicates the native adapters on desktop; use it only when nothing else exists.
        let mut adapters =
            block_on(instance.enumerate_adapters(wanted.unwrap_or(wgpu::Backends::PRIMARY)));
        if adapters.is_empty() && wanted.is_none() {
            adapters = block_on(instance.enumerate_adapters(wgpu::Backends::GL));
        }
        adapters
    });
    let adapters = match probe {
        Ok(a) => a,
        Err(p) => {
            return DeviceList {
                gpus: Vec::new(),
                probe_error: Some(panic_message(p)),
            };
        }
    };
    let mut skipped = Vec::new();
    let mut gpus = Vec::new();
    for a in adapters {
        let caps = a.get_downlevel_capabilities();
        if caps.flags.contains(wgpu::DownlevelFlags::COMPUTE_SHADERS) {
            gpus.push(info_of(a));
        } else {
            skipped.push(a.get_info().name);
        }
    }
    let probe_error = (!skipped.is_empty()).then(|| {
        format!(
            "skipped adapters without compute shaders: {}",
            skipped.join(", ")
        )
    });
    DeviceList { gpus, probe_error }
}

fn layout_entry(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bind_layout(device: &wgpu::Device, label: &str, first_read_only: bool) -> wgpu::BindGroupLayout {
    use wgpu::BufferBindingType::{Storage, Uniform};
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &[
            layout_entry(
                0,
                Storage {
                    read_only: first_read_only,
                },
            ),
            layout_entry(
                1,
                Storage {
                    read_only: !first_read_only,
                },
            ),
            layout_entry(2, Storage { read_only: true }),
            layout_entry(3, Uniform),
        ],
    })
}

impl Context {
    pub(crate) fn open(info: &GpuDeviceInfo) -> Result<Self, Error> {
        let adapter = &info.adapter;
        let caps = adapter.get_downlevel_capabilities();
        if !caps.flags.contains(wgpu::DownlevelFlags::COMPUTE_SHADERS) {
            return Err(Error::Gpu(GpuError::Unsupported(
                "no compute shaders".into(),
            )));
        }
        let limits = adapter.limits();
        if limits.max_storage_buffers_per_shader_stage < 3 {
            return Err(Error::Gpu(GpuError::Unsupported(
                "fewer than 3 storage buffers per stage".into(),
            )));
        }
        let desc = wgpu::DeviceDescriptor {
            label: Some("image-upscale"),
            required_limits: limits.clone(),
            memory_hints: wgpu::MemoryHints::MemoryUsage,
            ..Default::default()
        };
        let (device, queue) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            block_on(adapter.request_device(&desc))
        }))
        .map_err(|p| Error::Gpu(GpuError::RequestDevice(panic_message(p))))?
        .map_err(|e| Error::Gpu(GpuError::RequestDevice(e.to_string())))?;

        let lost = Arc::new(Mutex::new(None));
        let flag = lost.clone();
        device.set_device_lost_callback(move |reason, msg| {
            *flag.lock().unwrap_or_else(|e| e.into_inner()) = Some(format!("{reason:?}: {msg}"));
        });
        // Errors are collected through error scopes; this only keeps wgpu from panicking.
        device.on_uncaptured_error(Arc::new(|_e: wgpu::Error| {}));

        let band_layout = bind_layout(&device, "band", true);
        let conv_layout = bind_layout(&device, "conv", false);
        let pipeline_layout = |l: &wgpu::BindGroupLayout| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(l)],
                immediate_size: 0,
            })
        };
        let band_pipeline_layout = pipeline_layout(&band_layout);
        let conv_pipeline_layout = pipeline_layout(&conv_layout);
        let budget = MAX_BUDGET
            .min(limits.max_storage_buffer_binding_size)
            .min(limits.max_buffer_size);
        Ok(Self {
            device,
            queue,
            info: info.clone(),
            band_layout,
            conv_layout,
            band_pipeline_layout,
            conv_pipeline_layout,
            pipelines: Mutex::new(HashMap::new()),
            #[cfg(any(
                feature = "anime4k",
                feature = "acnet",
                feature = "artcnn",
                all(feature = "lgpl", feature = "cunny")
            ))]
            graphs: Mutex::new(HashMap::new()),
            lost,
            budget: AtomicU64::new(budget),
        })
    }

    pub(crate) fn info(&self) -> &GpuDeviceInfo {
        &self.info
    }

    fn budget(&self) -> u64 {
        self.budget.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn set_budget(&self, bytes: u64) {
        self.budget.store(bytes, Ordering::Relaxed);
    }

    fn check_lost(&self) -> Result<(), Error> {
        match self.lost.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            Some(why) => Err(Error::Gpu(GpuError::DeviceLost(why.clone()))),
            None => Ok(()),
        }
    }

    /// Runs `f` inside error scopes so validation, OOM and internal errors
    /// surface as [`Error::Gpu`] instead of the uncaptured handler.
    fn scoped<T>(&self, f: impl FnOnce() -> Result<T, Error>) -> Result<T, Error> {
        self.check_lost()?;
        let oom = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let validation = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let internal = self.device.push_error_scope(wgpu::ErrorFilter::Internal);
        let result = f();
        let internal = block_on(internal.pop());
        let validation = block_on(validation.pop());
        let oom = block_on(oom.pop());
        self.check_lost()?;
        if oom.is_some() {
            return Err(Error::Gpu(GpuError::OutOfMemory));
        }
        if let Some(e) = validation.or(internal) {
            return Err(backend_err(e));
        }
        result
    }

    fn pipeline(
        &self,
        layout: Layout,
        module: &'static str,
        entry: &'static str,
        source: impl FnOnce() -> String,
    ) -> Result<wgpu::ComputePipeline, Error> {
        let key = (module, entry);
        if let Some(p) = self
            .pipelines
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
        {
            return Ok(p.clone());
        }
        let pipeline = self.scoped(|| {
            let shader = self
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(module),
                    source: wgpu::ShaderSource::Wgsl(source().into()),
                });
            let layout = match layout {
                Layout::Band => &self.band_pipeline_layout,
                Layout::Conv => &self.conv_pipeline_layout,
            };
            Ok(self
                .device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(layout),
                    module: &shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                }))
        })?;
        self.pipelines
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, pipeline.clone());
        Ok(pipeline)
    }

    fn check_size(&self, bytes: u64) -> Result<(), Error> {
        if bytes > self.budget() {
            return Err(Error::Gpu(GpuError::TooLarge));
        }
        Ok(())
    }

    /// Storage buffer holding `data`, padded to at least 16 bytes.
    fn upload(&self, data: &[f32]) -> Result<wgpu::Buffer, Error> {
        self.upload_bytes(&f32_bytes(data), wgpu::BufferUsages::STORAGE)
    }

    fn upload_bytes(&self, bytes: &[u8], usage: wgpu::BufferUsages) -> Result<wgpu::Buffer, Error> {
        self.check_size(bytes.len() as u64)?;
        let mut contents = bytes.to_vec();
        contents.resize(contents.len().max(16).next_multiple_of(4), 0);
        Ok(self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: &contents,
                usage: usage | wgpu::BufferUsages::COPY_DST,
            }))
    }

    /// Zero-filled read-write storage buffer of `floats` elements that can be read back.
    fn scratch(&self, floats: usize) -> Result<wgpu::Buffer, Error> {
        let size = (floats as u64 * 4).max(16);
        self.check_size(size)?;
        Ok(self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }))
    }

    fn uniform(&self, bytes: &[u8]) -> Result<wgpu::Buffer, Error> {
        self.upload_bytes(bytes, wgpu::BufferUsages::UNIFORM)
    }

    fn bind(&self, layout: Layout, buffers: [&wgpu::Buffer; 4]) -> wgpu::BindGroup {
        let layout = match layout {
            Layout::Band => &self.band_layout,
            Layout::Conv => &self.conv_layout,
        };
        let entries: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout,
            entries: &entries,
        })
    }

    fn encoder(&self) -> wgpu::CommandEncoder {
        self.device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None })
    }

    /// Submits `enc` after copying `floats` elements at `offset` out of `buf`, and waits for them.
    fn finish_read(
        &self,
        mut enc: wgpu::CommandEncoder,
        buf: &wgpu::Buffer,
        offset: usize,
        floats: usize,
    ) -> Result<Vec<f32>, Error> {
        let size = floats as u64 * 4;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: size.max(16),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        enc.copy_buffer_to_buffer(buf, offset as u64 * 4, &staging, 0, size);
        self.queue.submit([enc.finish()]);
        let done = Arc::new(Mutex::new(None));
        let slot = done.clone();
        staging.map_async(wgpu::MapMode::Read, ..size, move |r| {
            *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(r);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(backend_err)?;
        match done.lock().unwrap_or_else(|e| e.into_inner()).take() {
            Some(Ok(())) => {}
            Some(Err(e)) => return Err(backend_err(e)),
            None => return Err(backend_err("buffer map did not complete")),
        }
        let view = staging.get_mapped_range(..size).map_err(backend_err)?;
        let out = view
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        drop(view);
        staging.unmap();
        Ok(out)
    }
}

fn dispatch(
    enc: &mut wgpu::CommandEncoder,
    pipeline: &wgpu::ComputePipeline,
    bind: &wgpu::BindGroup,
    groups: (u32, u32, u32),
) {
    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind, &[]);
    pass.dispatch_workgroups(groups.0, groups.1, groups.2);
}

fn f32_bytes(data: &[f32]) -> Vec<u8> {
    data.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u32_bytes(data: &[u32]) -> Vec<u8> {
    data.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Workgroups of 8 needed to cover `n` invocations.
fn groups8(n: usize) -> u32 {
    n.div_ceil(8) as u32
}

#[cfg(all(test, feature = "all"))]
mod tests {
    use crate::{Anime4kModel, ArtCnnModel, Device, Error, GpuError, Image, Method, upscale};

    fn gpu() -> Option<Device> {
        crate::gpu_devices().gpus.iter().find_map(|g| g.open().ok())
    }

    fn image(w: usize, h: usize) -> Image {
        let data = (0..w * h)
            .flat_map(|i| {
                let (x, y) = (i % w, i / w);
                let v = if (x / 5 + y / 3) % 2 == 0 { 220 } else { 30 };
                [v, (x * 3) as u8, (y * 5) as u8, 255]
            })
            .collect();
        Image::new(w, h, data).unwrap()
    }

    #[test]
    fn exceeding_the_buffer_budget_is_an_error() {
        let Some(dev) = gpu() else {
            return;
        };
        dev.gpu().unwrap().set_budget(256);
        let r = upscale(&dev, &image(64, 64), 128, 128, Method::Lanczos3);
        assert_eq!(r, Err(Error::Gpu(GpuError::TooLarge)));
    }

    /// A small budget splits images into many bands and tiles; the result
    /// must match a run that fits in one.
    #[test]
    fn bands_and_tiles_have_no_seams() {
        let Some(whole) = gpu() else {
            return;
        };
        let Some(split) = gpu() else {
            return;
        };
        let src = image(150, 90);
        #[allow(unused_mut)]
        let mut methods = vec![
            Method::Lanczos3,
            Method::Cas { sharpness: 0.5 },
            Method::Rcas { stops: 0.2 },
            Method::Fsr1 { stops: 0.2 },
            Method::Nis { sharpness: 0.5 },
            Method::Anime4k(Anime4kModel::UpscaleM),
            Method::Acnet,
            Method::ArtCnn(ArtCnnModel::C4F32),
        ];
        #[cfg(all(feature = "lgpl", feature = "cunny", feature = "ravu"))]
        methods.extend([
            Method::Cunny(crate::CunnyModel::FastDs),
            Method::Ravu(crate::RavuModel::LiteArR3),
        ]);
        #[cfg(all(feature = "gpl", feature = "xbrz"))]
        methods.push(Method::Xbrz);
        for m in methods {
            let a = upscale(&whole, &src, 300, 180, m).unwrap();
            split.gpu().unwrap().set_budget(64 << 10);
            let b = match upscale(&split, &src, 300, 180, m) {
                Err(Error::Gpu(GpuError::TooLarge)) => {
                    // Networks need more than 64 KiB per tile; 4 MiB still splits them.
                    split.gpu().unwrap().set_budget(4 << 20);
                    upscale(&split, &src, 300, 180, m).unwrap()
                }
                r => r.unwrap(),
            };
            let max = a
                .as_rgba()
                .iter()
                .zip(b.as_rgba())
                .map(|(&x, &y)| (x as i32 - y as i32).abs())
                .max()
                .unwrap();
            assert!(max <= 1, "{m:?}: split run differs by {max}");
        }
    }
}
