//! Execution devices: the always-available CPU and, with the `wgpu` feature,
//! GPUs discovered at runtime.

use crate::Error;

/// Where [`upscale`](crate::upscale) runs.
///
/// Cloning is cheap: a GPU device is reference counted and shared by every
/// clone. [`Device::cpu()`] is always available, whether or not GPUs were ever
/// listed and whether or not the `wgpu` feature is enabled.
#[derive(Clone, Default)]
pub struct Device {
    inner: Inner,
}

#[derive(Clone, Default)]
enum Inner {
    #[default]
    Cpu,
    #[cfg(feature = "wgpu")]
    Gpu(std::sync::Arc<crate::gpu::Context>),
}

impl Device {
    /// The CPU. Infallible and free to create.
    pub const fn cpu() -> Self {
        Self { inner: Inner::Cpu }
    }

    /// Opens the most capable hardware GPU: discrete before integrated, never a
    /// software rasterizer. Probes the system on every call, so keep the
    /// returned device instead of calling this per image.
    ///
    /// Fails with [`GpuError::NotCompiled`] without the `wgpu` feature and with
    /// [`GpuError::NoAdapter`] when no usable GPU exists.
    pub fn default_gpu() -> Result<Self, Error> {
        let list = gpu_devices();
        let mut candidates: Vec<&GpuDeviceInfo> = list
            .gpus
            .iter()
            .filter(|g| g.kind != GpuKind::Software)
            .collect();
        candidates.sort_by_key(|g| match g.kind {
            GpuKind::Discrete => 0,
            GpuKind::Integrated => 1,
            GpuKind::Virtual => 2,
            _ => 3,
        });
        let mut last = Error::Gpu(if cfg!(feature = "wgpu") {
            GpuError::NoAdapter
        } else {
            GpuError::NotCompiled
        });
        for info in candidates {
            match info.open() {
                Ok(dev) => return Ok(dev),
                Err(e) => last = e,
            }
        }
        Err(last)
    }

    pub fn is_cpu(&self) -> bool {
        matches!(self.inner, Inner::Cpu)
    }

    pub fn is_gpu(&self) -> bool {
        !self.is_cpu()
    }

    /// `"CPU"` or the adapter name reported by the driver.
    pub fn name(&self) -> &str {
        match &self.inner {
            Inner::Cpu => "CPU",
            #[cfg(feature = "wgpu")]
            Inner::Gpu(g) => &g.info().name,
        }
    }

    /// Adapter details for a GPU device, `None` for the CPU.
    pub fn gpu_info(&self) -> Option<&GpuDeviceInfo> {
        match &self.inner {
            Inner::Cpu => None,
            #[cfg(feature = "wgpu")]
            Inner::Gpu(g) => Some(g.info()),
        }
    }

    #[cfg(feature = "wgpu")]
    pub(crate) fn gpu(&self) -> Option<&crate::gpu::Context> {
        match &self.inner {
            Inner::Cpu => None,
            Inner::Gpu(g) => Some(g),
        }
    }
}

impl PartialEq for Device {
    /// Two devices are equal when both are the CPU or both share one opened GPU.
    fn eq(&self, other: &Self) -> bool {
        match (&self.inner, &other.inner) {
            (Inner::Cpu, Inner::Cpu) => true,
            #[cfg(feature = "wgpu")]
            (Inner::Gpu(a), Inner::Gpu(b)) => std::sync::Arc::ptr_eq(a, b),
            #[cfg(feature = "wgpu")]
            _ => false,
        }
    }
}

impl Eq for Device {}

impl std::fmt::Debug for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.gpu_info() {
            None => f.write_str("Device::Cpu"),
            Some(info) => f
                .debug_tuple("Device::Gpu")
                .field(&info.name)
                .field(&info.backend)
                .finish(),
        }
    }
}

/// Kind of GPU adapter, as reported by the driver.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GpuKind {
    Discrete,
    Integrated,
    /// A GPU exposed through a hypervisor.
    Virtual,
    /// Software rasterizer (llvmpipe, lavapipe, WARP, SwiftShader). Usually
    /// slower than this crate's CPU path.
    Software,
    Other,
}

/// A GPU found by [`gpu_devices`]. Holds no opened device; call
/// [`open`](Self::open) to get a [`Device`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct GpuDeviceInfo {
    pub name: String,
    /// Graphics API used to drive it, e.g. `"Metal"`, `"Vulkan"`, `"Dx12"`, `"Gl"`.
    pub backend: String,
    pub kind: GpuKind,
    /// PCI vendor id (0 when unknown).
    pub vendor: u32,
    /// PCI device id (0 when unknown).
    pub device: u32,
    /// Driver name and version, when the backend reports them.
    pub driver: String,
    #[cfg(feature = "wgpu")]
    pub(crate) adapter: wgpu::Adapter,
}

impl GpuDeviceInfo {
    /// Opens this GPU. Each call creates a separate logical device; open once
    /// and share the returned [`Device`] by cloning it.
    pub fn open(&self) -> Result<Device, Error> {
        #[cfg(feature = "wgpu")]
        {
            let ctx = crate::gpu::Context::open(self)?;
            Ok(Device {
                inner: Inner::Gpu(std::sync::Arc::new(ctx)),
            })
        }
        #[cfg(not(feature = "wgpu"))]
        Err(Error::Gpu(GpuError::NotCompiled))
    }
}

/// Result of [`gpu_devices`].
#[derive(Clone, Debug, Default)]
pub struct DeviceList {
    /// Usable GPUs in driver order. May be empty; the CPU is never listed.
    pub gpus: Vec<GpuDeviceInfo>,
    /// Why probing failed or skipped adapters, if it did. `None` with an empty
    /// list simply means the system has no GPU wgpu can use.
    pub probe_error: Option<String>,
}

/// Lists the GPUs that can run this crate's compute shaders. Probes the system
/// again on every call, so it also picks up hot-plugged or recovered GPUs.
///
/// Always returns an empty list without the `wgpu` feature.
pub fn gpu_devices() -> DeviceList {
    #[cfg(feature = "wgpu")]
    {
        crate::gpu::enumerate()
    }
    #[cfg(not(feature = "wgpu"))]
    DeviceList::default()
}

/// Why GPU work failed. The library never retries on the CPU by itself; match
/// on this to decide whether to call again with [`Device::cpu()`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GpuError {
    /// The crate was built without the `wgpu` feature.
    NotCompiled,
    /// No usable GPU adapter was found.
    NoAdapter,
    /// The adapter lacks compute shaders or a required limit.
    Unsupported(String),
    /// The driver refused to open the device.
    RequestDevice(String),
    /// The method has no GPU implementation.
    MethodUnsupported,
    /// The GPU ran out of memory.
    OutOfMemory,
    /// One row band or tile of the image needs more memory than a single GPU
    /// buffer may hold on this adapter.
    TooLarge,
    /// The device was lost (driver reset, removal, app backgrounded on mobile).
    /// Open it again to keep using the GPU.
    DeviceLost(String),
    /// Validation, internal or other backend error.
    Backend(String),
}

impl std::fmt::Display for GpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GpuError::NotCompiled => write!(f, "built without the `wgpu` feature"),
            GpuError::NoAdapter => write!(f, "no usable GPU adapter"),
            GpuError::Unsupported(why) => write!(f, "GPU unsupported: {why}"),
            GpuError::RequestDevice(why) => write!(f, "failed to open GPU: {why}"),
            GpuError::MethodUnsupported => write!(f, "method has no GPU implementation"),
            GpuError::OutOfMemory => write!(f, "GPU out of memory"),
            GpuError::TooLarge => write!(f, "image too large for one GPU buffer"),
            GpuError::DeviceLost(why) => write!(f, "GPU device lost: {why}"),
            GpuError::Backend(why) => write!(f, "GPU error: {why}"),
        }
    }
}
