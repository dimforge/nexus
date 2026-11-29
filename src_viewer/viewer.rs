//! Generic, scene-agnostic rendering/runtime resources.
//!
//! [`NexusViewer`] is the viewer analogue of kiss3d's `Window`: it owns the window,
//! cameras, GPU backends and UI state, but knows nothing about a particular
//! physics scene. Examples build a scene into a [`NexusState`] and register
//! render shapes via [`NexusViewer::insert_shape`], then own the loop:
//!
//! ```ignore
//! let mut viewer = NexusViewer::new(vec![]).await;
//! let mut scene = viewer.set_rbd(state).await;
//! while viewer.render(&mut scene).await {
//!     scene.simulate(&mut viewer).await;
//! }
//! scene.detach(&mut viewer);
//! ```

use glamx::Vec4;
use khal::Shader;
use khal::backend::{
    Backend, GpuBackend as KhalGpuBackend, GpuBackendError, GpuBufferSliceMut, GpuTimestamps,
    WebGpu,
};
use khal::re_exports::wgpu::{Features, Limits};
use std::time::Duration;

use kiss3d::prelude::Color;
#[cfg(feature = "dim3")]
use kiss3d::renderer::RayTracer;
#[cfg(feature = "dim2")]
use kiss3d::scene::InstanceData2d;
#[cfg(feature = "dim3")]
use kiss3d::scene::InstanceData3d;
use kiss3d::scene::{SceneNode2d, SceneNode3d};
use kiss3d::window::{NumSamples, Window};

/// Viewer-owned scene node type for the active dimension.
#[cfg(feature = "dim2")]
type SceneNodeX = SceneNode2d;
#[cfg(feature = "dim3")]
type SceneNodeX = SceneNode3d;

#[cfg(feature = "dim3")]
use kiss3d::camera::{FixedView2d, OrbitCamera3d};
#[cfg(feature = "dim2")]
use kiss3d::camera::{FixedView3d, PanZoomCamera2d};
use nexus::mpm::solver::prep_readback::{
    GpuReadbackData, ReadbackData, RenderConfig, WgPrepReadback,
};
use nexus::prelude::NexusPipeline;
use nexus::rbd::dynamics::WgRbdPrepRender;
use nexus::rbd::math::{Pose, Vector};
use nexus::rbd::pipeline::RunStats;
use nexus::state::{NexusCounts, NexusState};
use rapier::prelude::{RigidBodyHandle, SharedShape};

use crate::backend::BackendType;
use crate::debug_render::{DebugRenderSettings, DebugRenderer, LbvhStatus};
use crate::graphics::RenderContext;
#[cfg(feature = "dim3")]
use crate::graphics::VisualTexture;
#[cfg(feature = "dim3")]
use crate::sensors::SensorCamera;
use crate::{DemoKind, RunState, Transition, UiSection};

/// Per-particle coloring mode for MPM rendering, written into the
/// `WgPrepReadback` render config. Mirrors the `mode` values understood by the
/// `gpu_prep_readback` shader.
#[derive(Copy, Clone, PartialEq, Eq, Debug, Default)]
pub enum MpmRenderMode {
    #[default]
    Default = 0,
    Volume = 1,
    Velocity = 2,
    Phase = 3,
    CdfNormals = 4,
    CdfDistances = 5,
    CdfSigns = 6,
}

impl MpmRenderMode {
    pub const ALL: &'static [MpmRenderMode] = &[
        Self::Default,
        Self::Volume,
        Self::Velocity,
        Self::Phase,
        Self::CdfNormals,
        Self::CdfDistances,
        Self::CdfSigns,
    ];

    pub fn text(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Volume => "volume",
            Self::Velocity => "velocity",
            Self::Phase => "phase",
            Self::CdfNormals => "cdf (normals)",
            Self::CdfDistances => "cdf (distances)",
            Self::CdfSigns => "cdf (signs)",
        }
    }
}

/// UI / runtime state that is independent from the GPU/window resources. Kept in
/// its own struct so [`NexusViewer::render_frame`] can split-borrow it from `window`.
pub struct UiState {
    #[cfg(all(feature = "tilelang", feature = "dim3", not(target_arch = "wasm32")))]
    pub tilelang: crate::tilelang::TileLangUi,
    pub run_state: RunState,
    pub run_stats: RunStats,
    pub sync_time: Duration,
    /// The tab currently shown, or `None` if the panel is closed.
    pub ui_section: Option<UiSection>,
    pub backend_type: BackendType,
    /// Replay each frame's GPU work through a compute graph (backends with graph support only).
    pub compute_graphs: bool,
    /// Wait for each frame's rendering to finish on the GPU before stepping, so the GPU pass
    /// timings don't include rendering work running concurrently.
    pub wait_for_render: bool,
    pub gpu_init_error: Option<String>,
    /// Names + kinds of all registered demos, used to populate the demo picker.
    pub demos: Vec<(String, DemoKind)>,
    /// Index (into `demos`) of the currently selected demo.
    pub selected_demo: usize,
    /// Pending loop transition requested via the UI (demo switch / quit).
    pub(crate) transition: Option<Transition>,
    /// User-editable per-scene simulation settings, surfaced in the Settings panel.
    pub sim_settings: SimSettings,
    /// Index of the demo [`sim_settings`](Self::sim_settings) was seeded from.
    /// The settings are pulled FROM the scene only when this differs from the
    /// selected demo (i.e. a genuine demo switch) and pushed back TO the scene
    /// otherwise — so restarts and backend switches keep the user's edits.
    pub(crate) settings_demo: Option<usize>,
    /// Which sub-systems the current scene contains (drives which settings show).
    pub(crate) has_mpm: bool,
    pub(crate) has_rbd: bool,
    /// Current scene entity counts, refreshed every `sync` for the UI.
    pub(crate) counts: NexusCounts,
    /// Number of steps of the current scene, updated by `sync`.
    pub(crate) steps: u64,
    /// Per-particle coloring mode for MPM rendering (view-only; not a sim
    /// setting). Drives the `WgPrepReadback` render config in `sync`.
    pub mpm_render_mode: MpmRenderMode,
    /// Debug rendering of the physics state. Off by default: it reads the
    /// state back from the GPU every frame.
    pub debug_render: DebugRenderSettings,
    /// What the debug renderer found when drawing the LBVH (for the UI).
    pub(crate) debug_lbvh: LbvhStatus,
}

/// Editable simulation settings exposed in the viewer UI. The viewer pulls
/// these from the [`NexusState`] when a demo loads and pushes edits back each
/// frame (see [`NexusViewer::sync`]).
#[derive(Clone)]
pub struct SimSettings {
    /// MPM substeps per rendered frame.
    pub mpm_substeps: u32,
    /// MPM CPIC rigid-body coupling toggle.
    pub mpm_use_cpic: bool,
    /// Gravity applied to the MPM particles.
    pub mpm_gravity: Vector,
    /// Rigid-body solver steps advanced per rendered frame.
    pub rbd_steps_per_frame: u32,
    /// TGS substeps per rigid-body solver step.
    pub rbd_substeps: u32,
    /// Simulation-wide rigid-body contact friction model.
    #[cfg(feature = "dim3")]
    pub rbd_friction_model: nexus::rbd::dynamics::FrictionModel,
    /// Identical runs (see [`NexusState::set_deterministic`]). A viewer setting,
    /// kept across demos.
    pub deterministic: bool,
}

impl Default for SimSettings {
    fn default() -> Self {
        Self {
            mpm_substeps: 20,
            mpm_use_cpic: true,
            mpm_gravity: Vector::ZERO,
            rbd_steps_per_frame: 1,
            rbd_substeps: nexus::rbd::dynamics::RbdSimParams::default().num_solver_iterations,
            #[cfg(feature = "dim3")]
            rbd_friction_model: nexus::rbd::dynamics::FrictionModel::Coulomb,
            deterministic: false,
        }
    }
}

#[cfg(feature = "dim2")]
pub type SceneNode = SceneNode2d;
#[cfg(feature = "dim3")]
pub type SceneNode = SceneNode3d;

/// Number of frames to render the "compiling shaders" banner before the
/// (blocking) pipeline preload, so the browser actually *presents* it first. On
/// the web, `create_compute_pipeline` stalls the JS thread without yielding, so
/// a banner drawn but not yet composited would never reach the screen before
/// the freeze; rendering a few real frames first forces the paint.
const COMPILE_BANNER_PRESENT_FRAMES: u32 = 10;

/// MSAA sample count of new sensor cameras.
#[cfg(feature = "dim3")]
const DEFAULT_SENSOR_SAMPLES: u32 = 4;
/// Shadow-edge softness of the window and of new sensor cameras: kiss3d's
/// default PCF penumbra (about five shadow texels wide).
const DEFAULT_SHADOW_SOFTNESS: f32 = 1.0;
/// Far bound (meters) of the highest-resolution directional shadow cascade of
/// the window and of new sensor cameras: desk-sized scenes, not landscapes.
const DEFAULT_SHADOW_FIRST_CASCADE: f32 = 3.0;
/// Shadow map texels per atlas layer for the window and new sensor cameras.
const DEFAULT_SHADOW_RESOLUTION: u32 = 4096;
/// Shadow atlas layers for the window and new sensor cameras: one directional
/// light's four cascades.
const DEFAULT_SHADOW_ATLAS_LAYERS: u32 = 4;

pub struct NexusViewer {
    #[cfg(all(feature = "tilelang", feature = "dim3", not(target_arch = "wasm32")))]
    tilelang: Option<crate::tilelang::TileLangDriver>,
    #[cfg(all(feature = "tilelang", feature = "dim3", not(target_arch = "wasm32")))]
    tilelang_previous: Option<crate::tilelang::TileLangDriver>,
    window: Window,
    scene2d: SceneNode2d,
    scene3d: SceneNode3d,
    #[cfg(feature = "dim3")]
    camera3d: OrbitCamera3d,
    /// Camera up axis (default +Y). Re-applied whenever the camera is rebuilt so
    /// it survives [`Self::set_camera`]. Set to `Vec3::Z` for Z-up scenes (MJCF).
    #[cfg(feature = "dim3")]
    up_axis: glamx::Vec3,
    #[cfg(feature = "dim3")]
    camera2d: FixedView2d,
    #[cfg(feature = "dim2")]
    camera3d: FixedView3d,
    #[cfg(feature = "dim2")]
    camera2d: PanZoomCamera2d,
    // TODO: the backends shouldn’t be stored by the viewer.
    webgpu: Option<KhalGpuBackend>,
    /// Whether [`Self::webgpu`] was built on top of kiss3d's wgpu device (shared
    /// device/queue). When true, `sync` can write render data straight into
    /// kiss3d's GPU instance buffers instead of reading back to the CPU.
    webgpu_shared: bool,
    #[cfg(feature = "cuda")]
    cuda: Option<KhalGpuBackend>,
    #[cfg(feature = "metal")]
    metal: Option<KhalGpuBackend>,
    /// CPU backend, stored so [`Self::backend`] can hand out a reference for the
    /// `Cpu`/`Rapier` selections. `None` when compiled without the `cpu` feature.
    cpu: Option<KhalGpuBackend>,
    nexus_render: RenderContext,
    /// GPU kernel that writes rigid-body render data straight into kiss3d's
    /// instance buffers on the shared-device (WebGPU) path. Compiled lazily on
    /// the first direct sync; reused across demos.
    rbd_prep_render: Option<WgRbdPrepRender>,
    /// Published TileLang body poses on the renderer's shared WebGPU device.
    #[cfg(all(feature = "tilelang", feature = "dim3", not(target_arch = "wasm32")))]
    tilelang_render_poses: Option<vortx::tensor::Tensor<Pose>>,
    /// Viewer-owned point-cloud node for MPM particles (lazily created in `sync`).
    mpm_node: Option<SceneNodeX>,
    /// GPU kernel that turns raw MPM particle state into per-particle render data
    /// (deformed position + mode-dependent color). Compiled lazily on the first
    /// MPM frame; reused across demos.
    mpm_readback: Option<WgPrepReadback>,
    /// Output/staging buffers for [`Self::mpm_readback`], sized to the current
    /// particle count. Recreated when the particle count changes (emitters).
    mpm_readback_data: Option<GpuReadbackData>,
    /// `(num_particles, num_rigid_particles)` the `mpm_readback_data` buffers
    /// are sized for. A mismatch means they need reallocating.
    mpm_readback_counts: (usize, usize),
    /// Palette indexed by each particle's group id, set by the scene through
    /// [`Self::set_particle_group_colors`]. Empty means the built-in palette.
    mpm_group_colors: Vec<Vec4>,
    /// Backend the cached render-prep shaders/buffers (`rbd_prep_render`,
    /// `mpm_readback*`, …) were built for. When the active
    /// backend changes, those resources belong to a different device and must be
    /// dropped and rebuilt, otherwise using them crashes.
    render_resources_backend: Option<BackendType>,
    /// Last GPU pass timings harvested from the non-blocking timestamp readback.
    /// Re-applied to `run_stats` every frame so the profiler UI keeps showing the
    /// latest values between readbacks (which only complete every few frames)
    /// instead of flickering to empty.
    last_gpu_pass_times: Vec<(String, f64)>,
    /// Total GPU time matching [`Self::last_gpu_pass_times`].
    last_gpu_total_time_ms: f64,
    /// Whether [`Self::render_frame`] draws the built-in egui panel. Disable
    /// for clean frame capture ([`Self::snap_rgb`]).
    draw_ui: bool,
    /// Frame to save as an image, and where (see [`Self::with_snapshot`]).
    #[cfg(not(target_arch = "wasm32"))]
    snapshot: Option<(u32, std::path::PathBuf)>,
    /// Friction model forced on every newly loaded scene (see [`Self::with_rbd_friction_model`]).
    #[cfg(feature = "dim3")]
    rbd_friction_model: Option<nexus::rbd::dynamics::FrictionModel>,
    /// Number of frames rendered so far.
    frames_rendered: u32,
    /// Lazily-created path tracer for [`Self::raytrace_frame`]. Kept across
    /// frames so samples keep accumulating while the scene is static.
    #[cfg(feature = "dim3")]
    raytracer: Option<RayTracer>,
    /// Offscreen sensor cameras (see [`crate::sensors`]), indexed by id; a
    /// removed camera leaves `None` so later ids stay stable. While any exists,
    /// `sync` takes the readback path so attached cameras can follow their body
    /// and the per-object passes see world-posed nodes.
    #[cfg(feature = "dim3")]
    sensors: Vec<Option<SensorCamera>>,
    /// MSAA sample count given to every new sensor camera (default 4).
    #[cfg(feature = "dim3")]
    sensor_samples: u32,
    /// Shadow-edge softness given to every new sensor camera (default 1.0,
    /// kiss3d's PCF penumbra; 0.0 gives hard edges).
    #[cfg(feature = "dim3")]
    sensor_shadow_softness: f32,
    /// Directional-shadow cascade layout given to every new sensor camera:
    /// `(first cascade far bound, shadow distance)` in meters.
    #[cfg(feature = "dim3")]
    sensor_shadow_range: (f32, f32),
    /// Shadow map `(resolution, atlas layers)` given to every new sensor camera.
    #[cfg(feature = "dim3")]
    sensor_shadow_resolution: (u32, u32),
    /// Body-origin poses from the last readback sync, indexed by GPU pose slot.
    /// Empty on the zero-readback path.
    #[cfg(feature = "dim3")]
    body_pose_cache: Vec<Pose>,
    /// Debug geometry, rebuilt by [`Self::sync`] and drawn by [`Self::render_frame`].
    debug_renderer: DebugRenderer,
    /// Whether the current scene got the viewer settings with a first [`Self::sync`].
    /// Reset by [`Self::clear_scene`].
    scene_synced: bool,
    pub ui: UiState,
}

impl NexusViewer {
    /// Creates a viewer, opening the window and probing the WebGPU backend.
    ///
    /// `demos` is the list of `(name, kind)` shown in the demo picker; pass an
    /// empty vec for a standalone single-example viewer (no picker).
    pub async fn new(demos: Vec<(String, DemoKind)>) -> Self {
        Self::new_with_size(demos, 1200, 900).await
    }

    /// Like [`Self::new`] but with an explicit window/render resolution.
    pub async fn new_with_size(demos: Vec<(String, DemoKind)>, width: u32, height: u32) -> Self {
        let window = Window::new_with_setup("nexus demos", width, height, Self::setup()).await;
        Self::with_window(window, demos).await
    }

    /// Like [`Self::new_with_size`] but headless: no OS window, no swapchain,
    /// no vsync — frames render straight into an off-screen texture, which is
    /// what you want for video capture or on a machine with no display server.
    pub async fn new_headless_with_size(
        demos: Vec<(String, DemoKind)>,
        width: u32,
        height: u32,
    ) -> Self {
        let window = Window::new_headless_with_setup(width, height, Self::setup()).await;
        Self::with_window(window, demos).await
    }

    // NOTE: PASSTHROUGH_SHADERS is required for compute shaders with spirv_passthrough on
    //       platforms running vulkan (to work around some naga limitations).
    fn setup() -> kiss3d::window::CanvasSetup {
        kiss3d::window::CanvasSetup {
            required_features: Features::PASSTHROUGH_SHADERS,
            ..Default::default()
        }
    }

    async fn with_window(mut window: Window, demos: Vec<(String, DemoKind)>) -> Self {
        window.set_background_color(Color::new(245.0 / 255.0, 245.0 / 255.0, 236.0 / 255.0, 1.0));
        // Disable MSAA, this puts extra load on the GPU that ends up
        // falsifying the gpu physics timestamps.
        window.set_samples(NumSamples::One);
        // A short first cascade: crisper contact shadows on the small geometry
        // physics scenes are made of.
        window.set_shadow_softness(DEFAULT_SHADOW_SOFTNESS);
        window.set_first_cascade_far_bound(DEFAULT_SHADOW_FIRST_CASCADE);
        // Physics scenes light with directional lights only: four cascade
        // layers instead of kiss3d's sixteen pay for a finer shadow map.
        window.set_shadow_atlas_layers(DEFAULT_SHADOW_ATLAS_LAYERS);
        window.set_shadow_resolution(DEFAULT_SHADOW_RESOLUTION);
        // Textures (visual meshes, labels, floors) get mip chains and
        // anisotropic filtering so they stay sharp at grazing angles.
        kiss3d::resource::TextureManager::get_global_manager(|tm| {
            tm.set_generate_mipmaps(true);
            tm.set_anisotropy(16);
        });

        #[cfg(feature = "dim2")]
        let (camera2d, camera3d) = {
            let mut sidescroll = PanZoomCamera2d::default();
            sidescroll.look_at(glamx::Vec2::new(0.0, 100.0), 7.5);
            (sidescroll, FixedView3d::default())
        };
        #[cfg(feature = "dim3")]
        let (camera2d, camera3d) = {
            let arc_ball = OrbitCamera3d::new(
                glamx::Vec3::new(-100.0, 100.0, -100.0),
                glamx::Vec3::new(0.0, 40.0, 0.0),
            );
            (FixedView2d::default(), arc_ball)
        };

        let scene3d = SceneNode3d::empty();
        let scene2d = SceneNode2d::empty();

        let mut viewer = Self {
            window,
            scene2d,
            scene3d,
            camera3d,
            #[cfg(feature = "dim3")]
            up_axis: glamx::Vec3::Y,
            camera2d,
            webgpu: None,
            webgpu_shared: false,
            #[cfg(feature = "cuda")]
            cuda: None,
            #[cfg(feature = "metal")]
            metal: None,
            cpu: {
                #[cfg(feature = "cpu")]
                {
                    Some(KhalGpuBackend::Cpu)
                }
                #[cfg(not(feature = "cpu"))]
                {
                    None
                }
            },
            #[cfg(all(feature = "tilelang", feature = "dim3", not(target_arch = "wasm32")))]
            tilelang: None,
            #[cfg(all(feature = "tilelang", feature = "dim3", not(target_arch = "wasm32")))]
            tilelang_previous: None,
            nexus_render: RenderContext::new(),
            rbd_prep_render: None,
            #[cfg(all(feature = "tilelang", feature = "dim3", not(target_arch = "wasm32")))]
            tilelang_render_poses: None,
            mpm_node: None,
            mpm_readback: None,
            mpm_readback_data: None,
            mpm_readback_counts: (0, 0),
            mpm_group_colors: Vec::new(),
            render_resources_backend: None,
            last_gpu_pass_times: Vec::new(),
            last_gpu_total_time_ms: 0.0,
            draw_ui: true,
            #[cfg(not(target_arch = "wasm32"))]
            snapshot: None,
            #[cfg(feature = "dim3")]
            rbd_friction_model: None,
            frames_rendered: 0,
            #[cfg(feature = "dim3")]
            raytracer: None,
            #[cfg(feature = "dim3")]
            sensors: Vec::new(),
            #[cfg(feature = "dim3")]
            sensor_samples: DEFAULT_SENSOR_SAMPLES,
            #[cfg(feature = "dim3")]
            sensor_shadow_softness: DEFAULT_SHADOW_SOFTNESS,
            #[cfg(feature = "dim3")]
            sensor_shadow_range: (DEFAULT_SHADOW_FIRST_CASCADE, f32::INFINITY),
            #[cfg(feature = "dim3")]
            sensor_shadow_resolution: (DEFAULT_SHADOW_RESOLUTION, DEFAULT_SHADOW_ATLAS_LAYERS),
            #[cfg(feature = "dim3")]
            body_pose_cache: Vec::new(),
            debug_renderer: DebugRenderer::default(),
            scene_synced: false,
            ui: UiState {
                #[cfg(all(feature = "tilelang", feature = "dim3", not(target_arch = "wasm32")))]
                tilelang: crate::tilelang::TileLangUi::default(),
                run_state: RunState::Paused,
                run_stats: RunStats::default(),
                sync_time: Duration::default(),
                ui_section: Some(UiSection::Examples),
                backend_type: BackendType::Gpu,
                compute_graphs: false,
                wait_for_render: false,
                gpu_init_error: None,
                demos,
                selected_demo: 0,
                transition: None,
                sim_settings: SimSettings::default(),
                settings_demo: None,
                has_mpm: false,
                has_rbd: false,
                counts: NexusCounts::default(),
                steps: 0,
                mpm_render_mode: MpmRenderMode::default(),
                debug_render: DebugRenderSettings::default(),
                debug_lbvh: LbvhStatus::Off,
            },
        };

        // Always probe the WebGPU backend at startup so the UI knows whether to
        // offer it as an option, independent of the initial backend choice.
        viewer.webgpu = viewer.init_webgpu().await;
        viewer
    }

    pub fn with_backend(mut self, backend_type: BackendType) -> Self {
        self.ui.backend_type = backend_type;
        self
    }

    /// Replay each frame's physics through a compute graph (backends with graph support only;
    /// no effect elsewhere). Also toggled from the backend panel.
    pub fn with_compute_graphs(mut self, enabled: bool) -> Self {
        self.ui.compute_graphs = enabled;
        self
    }

    /// Waits for each frame's rendering to finish on the GPU before stepping. Also toggled from
    /// the performance panel.
    pub fn with_wait_for_render(mut self, enabled: bool) -> Self {
        self.ui.wait_for_render = enabled;
        self
    }

    pub fn with_cpu(mut self) -> Self {
        self.ui.backend_type = BackendType::Cpu;
        self
    }

    /// Starts with the deterministic mode enabled (see [`NexusState::set_deterministic`]).
    pub fn with_deterministic(mut self, enabled: bool) -> Self {
        self.ui.sim_settings.deterministic = enabled;
        self
    }

    /// Runs every newly loaded scene with the friction model `model` instead of the one it
    /// was built with. The UI can still change it afterwards.
    #[cfg(feature = "dim3")]
    pub fn with_rbd_friction_model(mut self, model: nexus::rbd::dynamics::FrictionModel) -> Self {
        self.rbd_friction_model = Some(model);
        self
    }

    /// Saves the `frame`-th rendered frame (counting from 1) as an image at `path`, then quits.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn with_snapshot(mut self, frame: u32, path: impl Into<std::path::PathBuf>) -> Self {
        self.snapshot = Some((frame, path.into()));
        self
    }

    pub fn with_running(mut self) -> Self {
        self.ui.run_state = RunState::Running;
        self
    }

    pub fn with_selected_demo(mut self, idx: usize) -> Self {
        self.ui.selected_demo = idx;
        self
    }

    pub fn selected_demo(&self) -> usize {
        self.ui.selected_demo
    }

    /// Whether the loop should stop entirely (window closed).
    pub fn quitting(&self) -> bool {
        matches!(self.ui.transition, Some(Transition::Quit))
    }

    /// Clears a pending demo-switch transition. Call between two example runs.
    pub fn clear_transition(&mut self) {
        self.ui.transition = None;
    }

    async fn init_webgpu(&mut self) -> Option<KhalGpuBackend> {
        // Prefer sharing kiss3d's wgpu device/queue: `Window::new` (called in
        // `Self::new`, before this) initializes the global kiss3d `Context`, so
        // both the renderer and khal's compute work run on one device. That lets
        // `sync` write render data straight into kiss3d's GPU instance buffers
        // (no GPU→CPU readback), which matters where synchronization is slow
        // (e.g. Firefox/WebGPU). kiss3d requests the adapter's full limits, a
        // superset of the explicit limits the standalone path requested below.
        if kiss3d::context::Context::is_initialized() {
            let ctxt = kiss3d::context::Context::get();
            let wgpu = WebGpu::from_device(
                (*ctxt.instance).clone(),
                (*ctxt.adapter).clone(),
                (*ctxt.device).clone(),
                (*ctxt.queue).clone(),
            );
            self.webgpu_shared = true;
            return Some(KhalGpuBackend::WebGpu(wgpu));
        }

        self.webgpu_shared = false;
        let limits = Limits {
            max_buffer_size: 1 << 30, // Firefox’s limit
            max_storage_buffer_binding_size: 1 << 30,
            max_compute_workgroup_storage_size: 19904,
            ..Default::default()
        };
        match WebGpu::new(Default::default(), limits).await.map(|wgpu| {
            // NOTE: Uncomment this to make debugging easier (all buffers
            //       become host-readable).
            // wgpu.force_buffer_copy_src = true;
            KhalGpuBackend::WebGpu(wgpu)
        }) {
            Ok(gpu) => Some(gpu),
            Err(e) => {
                self.ui.gpu_init_error = Some(format!(
                    "GPU backend not available, initialization failed:\n\"{}\"\n",
                    e
                ));
                None
            }
        }
    }

    /// Whether the active backend can write render data directly into kiss3d's
    /// GPU instance buffers (WebGPU sharing kiss3d's device). When false, `sync`
    /// falls back to the GPU→CPU readback path.
    fn direct_render_path(&self) -> bool {
        let native = self.ui.backend_type == BackendType::Gpu;
        #[cfg(all(feature = "tilelang", feature = "dim3", not(target_arch = "wasm32")))]
        let ready = native || (self.ui.backend_type.is_tilelang() && self.tilelang.is_some());
        #[cfg(not(all(feature = "tilelang", feature = "dim3", not(target_arch = "wasm32"))))]
        let ready = native;
        self.webgpu_shared
            && !self.rt_active()
            && !self.sensors_active()
            && ready
            && matches!(self.webgpu, Some(KhalGpuBackend::WebGpu(_)))
    }

    /// Whether the path tracer has been used/configured. The tracer rebuilds its
    /// acceleration structure from the CPU-side instance buffers, so while it is
    /// active `sync` must take the readback path — the zero-readback kernel only
    /// updates kiss3d's GPU instance buffers, which the tracer never reads.
    fn rt_active(&self) -> bool {
        #[cfg(feature = "dim3")]
        {
            self.raytracer.is_some()
        }
        #[cfg(not(feature = "dim3"))]
        {
            false
        }
    }

    /// Whether sensor cameras exist. Attached cameras need the CPU body poses
    /// and the depth/segmentation passes need world-posed nodes, both of which
    /// only the readback path provides.
    fn sensors_active(&self) -> bool {
        #[cfg(feature = "dim3")]
        {
            self.sensors.iter().any(Option::is_some)
        }
        #[cfg(not(feature = "dim3"))]
        {
            false
        }
    }

    #[cfg(feature = "cuda")]
    fn init_cuda(&mut self) -> Option<KhalGpuBackend> {
        match khal::backend::cuda::Cuda::new(0) {
            Ok(cuda) => {
                // Also report on stderr: the UI banner is invisible to
                // scripted/headless runs (`--cuda --run`).
                match cuda.compute_capability() {
                    Ok((maj, min)) => {
                        eprintln!("[nexus] backend = native CUDA (sm_{maj}{min})")
                    }
                    Err(_) => eprintln!("[nexus] backend = native CUDA"),
                }
                Some(KhalGpuBackend::Cuda(cuda))
            }
            Err(e) => {
                let msg = format!(
                    "CUDA backend not available, initialization failed:\n\"{:?}\"\n",
                    e
                );
                eprintln!("[nexus] {msg}");
                self.ui.gpu_init_error = Some(msg);
                None
            }
        }
    }

    #[cfg(feature = "metal")]
    fn init_metal(&mut self) -> Option<KhalGpuBackend> {
        match khal::backend::metal::Metal::new() {
            Ok(metal) => {
                eprintln!("[nexus] backend = native Metal");
                Some(KhalGpuBackend::Metal(metal))
            }
            Err(e) => {
                let msg = format!(
                    "Metal backend not available, initialization failed:\n\"{:?}\"\n",
                    e
                );
                eprintln!("[nexus] {msg}");
                self.ui.gpu_init_error = Some(msg);
                None
            }
        }
    }

    /// Lazily initializes the GPU backend matching the currently selected backend
    /// type if it has not been created yet. WebGPU is always probed at startup, so
    /// only the (synchronous) CUDA/Metal backends are created on demand here.
    fn ensure_backend_initialized(&mut self) {
        match self.ui.backend_type {
            #[cfg(feature = "cuda")]
            BackendType::Cuda if self.cuda.is_none() => {
                self.cuda = self.init_cuda();
            }
            #[cfg(feature = "metal")]
            BackendType::Metal if self.metal.is_none() => {
                self.metal = self.init_metal();
            }
            _ => {}
        }
    }

    /// Returns the active GPU backend for the current backend type, if available.
    pub fn gpu(&self) -> Option<&KhalGpuBackend> {
        match self.ui.backend_type {
            BackendType::Gpu => self.webgpu.as_ref(),
            #[cfg(feature = "cuda")]
            BackendType::Cuda => self.cuda.as_ref(),
            #[cfg(feature = "metal")]
            BackendType::Metal => self.metal.as_ref(),
            _ => None,
        }
    }

    pub fn scene2d_mut(&mut self) -> &mut SceneNode2d {
        &mut self.scene2d
    }

    pub fn scene3d_mut(&mut self) -> &mut SceneNode3d {
        &mut self.scene3d
    }

    pub fn backend(&self) -> &KhalGpuBackend {
        match self.ui.backend_type {
            BackendType::Gpu => self.webgpu.as_ref().unwrap(),
            #[cfg(feature = "cuda")]
            BackendType::Cuda => self.cuda.as_ref().unwrap(),
            #[cfg(feature = "metal")]
            BackendType::Metal => self.metal.as_ref().unwrap(),
            #[cfg(all(feature = "tilelang", feature = "dim3", not(target_arch = "wasm32")))]
            bt if bt.is_tilelang() => self.cpu.as_ref().expect("tilelang enables cpu"),
            BackendType::Cpu => self
                .cpu
                .as_ref()
                .expect("CPU backend unavailable: compile with the 'cpu' feature"),
            #[allow(unreachable_patterns)]
            _ => panic!("selected backend is not available in this build"),
        }
    }

    /// Whether the WebGPU backend is available (used by the UI backend selector).
    pub fn gpu_available(&self) -> bool {
        self.webgpu.is_some()
    }

    #[cfg(feature = "dim3")]
    pub fn set_camera(&mut self, eye: glamx::Vec3, target: glamx::Vec3) {
        let mut camera = OrbitCamera3d::new(eye, target);
        camera.set_up_axis(self.up_axis);
        self.camera3d = camera;
    }

    /// Sets the camera's up axis (e.g. `Vec3::Z` for Z-up scenes like MJCF
    /// models). Applied immediately and preserved across [`Self::set_camera`],
    /// so callers can pick the world convention instead of rotating their data.
    #[cfg(feature = "dim3")]
    pub fn set_up_axis(&mut self, up: glamx::Vec3) {
        self.up_axis = up;
        self.camera3d.set_up_axis(up);
    }

    #[cfg(feature = "dim2")]
    pub fn set_camera_2d(&mut self, center: glamx::Vec2, zoom: f32) {
        self.camera2d.look_at(center, zoom);
    }

    /// Ensures the GPU backend for the current backend type exists. Call once,
    /// before the demo loop, so [`Self::backend`] is usable by the examples that
    /// drive a [`NexusState`] directly.
    pub fn init_backend(&mut self) {
        self.ensure_backend_initialized();
    }

    /// Registers a render shape for a body in environment 0.
    pub fn insert_shape(&mut self, handle: RigidBodyHandle, shape: &SharedShape, local_pose: Pose) {
        self.insert_shape_in(0, handle, shape, local_pose, None)
    }

    pub fn insert_shape_with_color(
        &mut self,
        handle: RigidBodyHandle,
        shape: &SharedShape,
        local_pose: Pose,
        color: Vec4,
    ) {
        self.insert_shape_in(0, handle, shape, local_pose, Some(color))
    }

    /// Registers a render shape for a body in environment `env` (batch).
    pub fn insert_shape_in(
        &mut self,
        env: u32,
        handle: RigidBodyHandle,
        shape: &SharedShape,
        local_pose: Pose,
        color: Option<Vec4>,
    ) {
        self.nexus_render.insert_shape(
            #[cfg(feature = "dim2")]
            &mut self.scene2d,
            #[cfg(feature = "dim3")]
            &mut self.scene3d,
            env,
            handle,
            shape,
            local_pose,
            color,
        )
    }

    /// Registers a render shape with a body-local pose offset (e.g. a URDF
    /// visual mesh whose frame differs from its proxy collider).
    pub fn insert_visual_shape(
        &mut self,
        env: u32,
        handle: RigidBodyHandle,
        shape: &SharedShape,
        local_pose: Pose,
    ) {
        self.nexus_render.insert_shape(
            #[cfg(feature = "dim2")]
            &mut self.scene2d,
            #[cfg(feature = "dim3")]
            &mut self.scene3d,
            env,
            handle,
            shape,
            local_pose,
            None,
        )
    }

    /// Registers a body-attached visual mesh with full material support: base
    /// color, texture (loaded from a file path), per-vertex UVs and normals, and
    /// PBR material parameters. Unlike [`Self::insert_visual_shape`] — which is
    /// instanced and color-only — each mesh becomes its own node, so it can
    /// carry a distinct texture/material. This renders MJCF `<geom>` visuals the
    /// way MuJoCo's own viewer does. Its pose follows the body's world pose every
    /// frame (synced in [`Self::sync`]).
    #[cfg(feature = "dim3")]
    pub fn insert_visual_mesh(
        &mut self,
        env: u32,
        handle: RigidBodyHandle,
        shape: &SharedShape,
        local_pose: Pose,
        color: [f32; 4],
        uvs: Option<&[[f32; 2]]>,
        normals: Option<&[[f32; 3]]>,
        texture: Option<&std::path::Path>,
        material: Option<crate::graphics::RenderMaterial>,
    ) {
        let texture = match texture {
            Some(path) => VisualTexture::File(path),
            None => VisualTexture::None,
        };
        self.insert_visual_mesh_textured(
            env, handle, shape, local_pose, color, uvs, normals, texture, material,
        );
    }

    /// [`Self::insert_visual_mesh`] with any texture source, including encoded
    /// image bytes generated at runtime.
    #[cfg(feature = "dim3")]
    pub fn insert_visual_mesh_textured(
        &mut self,
        env: u32,
        handle: RigidBodyHandle,
        shape: &SharedShape,
        local_pose: Pose,
        color: [f32; 4],
        uvs: Option<&[[f32; 2]]>,
        normals: Option<&[[f32; 3]]>,
        texture: VisualTexture<'_>,
        material: Option<crate::graphics::RenderMaterial>,
    ) {
        self.nexus_render.insert_visual_mesh(
            &mut self.scene3d,
            env,
            handle,
            shape,
            local_pose,
            color,
            uvs,
            normals,
            texture,
            material,
        );
    }

    // --- sensor cameras -----------------------------------------------------

    /// Makes every later `insert_shape*` register one node per body instead of
    /// GPU instances (see `RenderContext::prefer_visual_nodes`). Required for
    /// bodies that sensor cameras must see in their depth and segmentation
    /// passes, and for [`Self::set_body_segmentation_id`]. Call before
    /// inserting the shapes.
    #[cfg(feature = "dim3")]
    pub fn set_sensor_rendering(&mut self, enabled: bool) {
        self.nexus_render.prefer_visual_nodes = enabled;
    }

    /// Adds an offscreen sensor camera of `width x height` pixels with a
    /// vertical field of view `fov_y` (radians) and the given clip planes, and
    /// returns its index. The camera starts at the identity pose; position it
    /// with [`Self::set_sensor_camera_pose`] or [`Self::attach_sensor_camera`].
    #[cfg(feature = "dim3")]
    pub async fn add_sensor_camera(
        &mut self,
        width: u32,
        height: u32,
        fov_y: f32,
        znear: f32,
        zfar: f32,
    ) -> usize {
        let mut sensor = SensorCamera::new(width, height, fov_y, znear, zfar).await;
        sensor.generation = self.nexus_render.generation;
        sensor.set_samples(self.sensor_samples);
        sensor.set_shadow_softness(self.sensor_shadow_softness);
        sensor.set_shadow_range(self.sensor_shadow_range.0, self.sensor_shadow_range.1);
        sensor.set_shadow_resolution(
            self.sensor_shadow_resolution.0,
            self.sensor_shadow_resolution.1,
        );
        self.sensors.push(Some(sensor));
        self.sensors.len() - 1
    }

    /// Removes sensor camera `id` and frees its GPU resources (render targets,
    /// shadow atlas). Its id is not reused, and later calls with it find no
    /// camera. Returns whether a camera was removed.
    #[cfg(feature = "dim3")]
    pub fn remove_sensor_camera(&mut self, id: usize) -> bool {
        self.sensors.get_mut(id).and_then(Option::take).is_some()
    }

    /// MSAA sample count of the sensor cameras' shaded renders, existing and
    /// future ones (`1` disables antialiasing, `4` is the default).
    #[cfg(feature = "dim3")]
    pub fn set_sensor_antialiasing(&mut self, samples: u32) {
        self.sensor_samples = samples.max(1);
        for sensor in self.sensors.iter_mut().flatten() {
            sensor.set_samples(self.sensor_samples);
        }
    }

    /// Shadow-edge softness of the sensor cameras' shaded renders, existing
    /// and future ones (`1.0` kiss3d's PCF penumbra, the default; `0.0` hard
    /// edges).
    #[cfg(feature = "dim3")]
    pub fn set_sensor_shadow_softness(&mut self, softness: f32) {
        self.sensor_shadow_softness = softness.max(0.0);
        for sensor in self.sensors.iter_mut().flatten() {
            sensor.set_shadow_softness(self.sensor_shadow_softness);
        }
    }

    /// Shadow-edge softness of the main window's shaded render (`1.0`
    /// kiss3d's PCF penumbra, the default; `0.0` hard edges).
    pub fn set_shadow_softness(&mut self, softness: f32) {
        self.window.set_shadow_softness(softness.max(0.0));
    }

    /// Directional-shadow cascade layout of the sensor cameras' renders,
    /// existing and future ones: the highest-resolution cascade covers the
    /// camera's first `first_cascade_far_bound` meters (default 3) and shadows
    /// stop at `shadow_distance` (default: the camera far plane). A short first
    /// cascade keeps hard shadow edges crisp on a desk-sized scene.
    #[cfg(feature = "dim3")]
    pub fn set_sensor_shadow_range(&mut self, first_cascade_far_bound: f32, shadow_distance: f32) {
        self.sensor_shadow_range = (first_cascade_far_bound.max(0.01), shadow_distance.max(0.0));
        for sensor in self.sensors.iter_mut().flatten() {
            sensor.set_shadow_range(self.sensor_shadow_range.0, self.sensor_shadow_range.1);
        }
    }

    /// Shadow map resolution (texels per atlas layer, default 4096) and atlas
    /// layer count (default 4: one directional light's cascades; a point light
    /// needs 6, a spot light 1) of the sensor cameras' renders, existing and
    /// future ones. Memory per camera is `resolution² × layers × 8` bytes.
    #[cfg(feature = "dim3")]
    pub fn set_sensor_shadow_resolution(&mut self, resolution: u32, layers: u32) {
        self.sensor_shadow_resolution = (resolution.max(1), layers.max(1));
        for sensor in self.sensors.iter_mut().flatten() {
            sensor.set_shadow_resolution(
                self.sensor_shadow_resolution.0,
                self.sensor_shadow_resolution.1,
            );
        }
    }

    /// Shadow map resolution and atlas layer count of the main window's render
    /// (see `set_sensor_shadow_resolution`, the 3D sensor-camera counterpart).
    pub fn set_shadow_resolution(&mut self, resolution: u32, layers: u32) {
        self.window.set_shadow_atlas_layers(layers.max(1));
        self.window.set_shadow_resolution(resolution.max(1));
    }

    /// Directional-shadow cascade layout of the main window's render (see
    /// `set_sensor_shadow_range`, the 3D sensor-camera counterpart).
    pub fn set_shadow_range(&mut self, first_cascade_far_bound: f32, shadow_distance: f32) {
        self.window
            .set_first_cascade_far_bound(first_cascade_far_bound.max(0.01));
        self.window.set_shadow_distance(shadow_distance.max(0.0));
    }

    /// Starts a new scene generation (see `RenderContext::next_generation`):
    /// visual nodes and sensor cameras created afterwards belong to it, and it
    /// becomes the active one; the previous scene's nodes leave the graph and
    /// its attached cameras stop tracking. Call when a new simulation state is
    /// built on a viewer that already showed another.
    #[cfg(feature = "dim3")]
    pub fn begin_scene(&mut self) -> u32 {
        self.nexus_render.next_generation()
    }

    /// The active (most recently begun) scene generation.
    #[cfg(feature = "dim3")]
    pub fn active_scene(&self) -> u32 {
        self.nexus_render.active_generation
    }

    /// Number of live (not removed) sensor cameras.
    #[cfg(feature = "dim3")]
    pub fn num_sensor_cameras(&self) -> usize {
        self.sensors.iter().flatten().count()
    }

    /// The sensor camera at `id`.
    #[cfg(feature = "dim3")]
    pub fn sensor_camera(&self, id: usize) -> Option<&SensorCamera> {
        self.sensors.get(id)?.as_ref()
    }

    /// The sensor camera at `id`, mutably (pose, attachment, ambient, ...).
    #[cfg(feature = "dim3")]
    pub fn sensor_camera_mut(&mut self, id: usize) -> Option<&mut SensorCamera> {
        self.sensors.get_mut(id)?.as_mut()
    }

    /// Sets sensor camera `id`'s pose (OpenGL convention: looking down local
    /// -Z, +Y up). Overridden at the next `sync` while the camera is attached.
    #[cfg(feature = "dim3")]
    pub fn set_sensor_camera_pose(&mut self, id: usize, pose: Pose) {
        if let Some(sensor) = self.sensor_camera_mut(id) {
            sensor.set_pose(pose);
        }
    }

    /// Attaches sensor camera `id` to body `handle` of environment `env` with
    /// the mount pose `local_pose` (body frame to camera frame). The camera pose
    /// is refreshed from the readback body poses at every `sync`, and once
    /// right away if a readback already happened.
    #[cfg(feature = "dim3")]
    pub fn attach_sensor_camera(
        &mut self,
        id: usize,
        env: u32,
        handle: RigidBodyHandle,
        local_pose: Pose,
        state: &NexusState,
    ) {
        if let Some(sensor) = self.sensor_camera_mut(id) {
            sensor.attach(env, handle.0, local_pose);
        }
        self.update_sensor_attachments(state);
    }

    /// Body-origin pose of `handle` in `env` from the last readback `sync`.
    #[cfg(feature = "dim3")]
    pub fn cached_body_pose(
        &self,
        state: &NexusState,
        env: u32,
        handle: RigidBodyHandle,
    ) -> Option<Pose> {
        let slot = state
            .rbd2gpu
            .get(env as usize)?
            .get(handle.0)
            .map(|r| r.gpu_id)?;
        self.body_pose_cache.get(slot as usize).copied()
    }

    /// Re-poses every attached sensor camera from the cached body poses.
    #[cfg(feature = "dim3")]
    fn update_sensor_attachments(&mut self, state: &NexusState) {
        if self.body_pose_cache.is_empty() {
            return;
        }
        let active = self.nexus_render.active_generation;
        for sensor in self.sensors.iter_mut().flatten() {
            if sensor.generation != active {
                continue;
            }
            let Some(att) = sensor.attachment() else {
                continue;
            };
            let slot = state
                .rbd2gpu
                .get(att.env as usize)
                .and_then(|env| env.get(att.handle))
                .map(|r| r.gpu_id);
            if let Some(body_pose) = slot.and_then(|s| self.body_pose_cache.get(s as usize)) {
                sensor.set_pose(*body_pose * att.local_pose);
            }
        }
    }

    /// Renders sensor camera `id`'s shaded RGB image (row-major, top-left
    /// origin, `width * height * 3` bytes).
    #[cfg(feature = "dim3")]
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn render_sensor_rgb(&mut self, id: usize) -> Option<Vec<u8>> {
        let sensor = self.sensors.get_mut(id)?.as_mut()?;
        Some(sensor.render_rgb(&mut self.scene3d).await)
    }

    /// Renders sensor camera `id`'s linear metric depth (`0.0` = background).
    #[cfg(feature = "dim3")]
    #[cfg(not(target_arch = "wasm32"))]
    pub fn render_sensor_depth(&mut self, id: usize) -> Option<Vec<f32>> {
        let sensor = self.sensors.get_mut(id)?.as_mut()?;
        Some(sensor.render_depth(&mut self.scene3d))
    }

    /// Renders sensor camera `id`'s per-pixel segmentation ids (`0` = background).
    #[cfg(feature = "dim3")]
    #[cfg(not(target_arch = "wasm32"))]
    pub fn render_sensor_segmentation(&mut self, id: usize) -> Option<Vec<u32>> {
        let sensor = self.sensors.get_mut(id)?.as_mut()?;
        Some(sensor.render_segmentation(&mut self.scene3d))
    }

    /// Tags every visual node of body `handle` in `env` with segmentation id
    /// `id` (avoid `0`, the background). Returns the number of nodes tagged.
    #[cfg(feature = "dim3")]
    pub fn set_body_segmentation_id(
        &mut self,
        env: u32,
        handle: RigidBodyHandle,
        id: u32,
    ) -> usize {
        self.nexus_render.set_body_segmentation_id(env, handle, id)
    }

    /// Sets the base color of every visual node of body `handle` in `env`.
    #[cfg(feature = "dim3")]
    pub fn set_body_color(&mut self, env: u32, handle: RigidBodyHandle, color: [f32; 4]) {
        self.nexus_render.set_body_color(env, handle, color)
    }

    /// Whether body `handle`'s visual nodes cast shadows (default `true`).
    /// Turn it off for a floor slab so the shadow map covers only the objects
    /// above it.
    #[cfg(feature = "dim3")]
    pub fn set_body_casts_shadows(&mut self, env: u32, handle: RigidBodyHandle, casts: bool) {
        self.nexus_render.set_body_casts_shadows(env, handle, casts)
    }

    /// Ambient light level of the main window's shaded render.
    pub fn set_ambient(&mut self, ambient: f32) {
        self.window.set_ambient(ambient);
    }

    /// Adds a directional light to the 3D scene, shared by the window and
    /// every sensor camera.
    #[cfg(feature = "dim3")]
    pub fn add_directional_light(&mut self, direction: glamx::Vec3) {
        self.scene3d.add_directional_light(direction);
    }

    async fn sync_timestamps(&mut self, timestamps: Option<&mut GpuTimestamps>) {
        if let Some(timestamps) = timestamps
            && let Some(results) = timestamps.try_take(self.backend())
        {
            if !results.is_empty() {
                let mut aggregated: Vec<(String, f64)> = Vec::new();
                for r in &results {
                    if let Some(existing) =
                        aggregated.iter_mut().find(|(label, _)| label == &r.label)
                    {
                        existing.1 += r.duration_ms;
                    } else {
                        aggregated.push((r.label.clone(), r.duration_ms));
                    }
                }

                self.last_gpu_total_time_ms = aggregated.iter().map(|e| e.1).sum();
                self.last_gpu_pass_times = aggregated;
            }
            // Clear the query set so `simulate` can record the next frame.
            timestamps.reset();
        }
    }

    async fn sync_with_readback(&mut self, state: &mut NexusState) -> Result<(), GpuBackendError> {
        // Rigid bodies: collider poses → instanced shapes.
        if let Some(rbd) = state.rbd.as_ref() {
            #[cfg(all(feature = "tilelang", feature = "dim3", not(target_arch = "wasm32")))]
            let published = self
                .tilelang
                .as_ref()
                .filter(|_| self.ui.backend_type.is_tilelang())
                .map(|driver| driver.displayed_poses(&self.ui.tilelang));
            #[cfg(not(all(feature = "tilelang", feature = "dim3", not(target_arch = "wasm32"))))]
            let published: Option<&[Pose]> = None;
            let cache = if let Some(poses) = published {
                std::borrow::Cow::Borrowed(poses)
            } else {
                let poses = rbd.body_poses();
                let mut cache = vec![Pose::default(); poses.len() as usize];
                let _ = self
                    .backend()
                    .slow_read_buffer(poses.buffer(), &mut cache)
                    .await;
                std::borrow::Cow::Owned(cache)
            };
            self.nexus_render.update_instances_from_poses(state, &cache);

            // Body-attached visual meshes follow the body-origin poses, since
            // their local poses are body-relative. Attached sensor cameras use
            // the same poses.
            #[cfg(feature = "dim3")]
            if self.nexus_render.has_visual_nodes() || self.sensors.iter().any(Option::is_some) {
                self.nexus_render.update_visual_nodes(state, &cache);
                self.body_pose_cache = cache.into_owned();
                self.update_sensor_attachments(state);
            }
        }

        if let Some(mpm) = state.mpm.as_ref() {
            let num_particles = mpm.particles.len();
            if num_particles > 0 {
                let backend = self.backend().clone();
                let num_rigid = mpm.rigid_particles.len() as usize;
                let mode = self.ui.mpm_render_mode as u32;

                // Lazily compile the readback kernel (reused across demos).
                if self.mpm_readback.is_none() {
                    self.mpm_readback = WgPrepReadback::from_backend(&backend).ok();
                }
                // (Re)allocate the readback buffers when the particle count
                // changes (emitters growing the particle set, for instance).
                if self.mpm_readback_data.is_none()
                    || self.mpm_readback_counts != (num_particles, num_rigid)
                {
                    self.mpm_readback_data = GpuReadbackData::new(
                        &backend,
                        num_particles,
                        num_rigid,
                        mode,
                        &self.mpm_group_colors,
                    )
                    .ok();
                    self.mpm_readback_counts = (num_particles, num_rigid);
                }

                let instances = if let (Some(shader), Some(readback)) =
                    (self.mpm_readback.as_ref(), self.mpm_readback_data.as_mut())
                {
                    // Push the current coloring mode (cheap; applies UI switches).
                    let _ = backend.write_buffer(
                        readback.mode.buffer_mut(),
                        0,
                        &[RenderConfig {
                            mode,
                            num_groups: readback.num_groups,
                            ..Default::default()
                        }],
                    );
                    let mut enc = backend.begin_encoding();
                    let launched = shader
                        .launch(
                            &mut enc,
                            None,
                            readback,
                            &mpm.sim_params,
                            &mpm.grid,
                            &mpm.particles,
                            &mpm.rigid_particles,
                        )
                        .is_ok();
                    if launched && backend.submit(enc).is_ok() {
                        let _ = backend.synchronize();
                        let mut v = vec![ReadbackData::default(); num_particles];
                        if backend
                            .read_buffer(readback.instances_staging.buffer(), v.as_mut_slice())
                            .await
                            .is_ok()
                        {
                            Some(v)
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };

                if let Some(instances) = instances {
                    if self.mpm_node.is_none() {
                        self.mpm_node = Some(self.new_point_node());
                    }
                    let data = build_mpm_instances(&instances);
                    self.mpm_node.as_mut().unwrap().set_instances(&data);
                }
            }
        }

        Ok(())
    }
    async fn sync_without_readback(
        &mut self,
        state: &mut NexusState,
    ) -> Result<(), GpuBackendError> {
        // Rigid bodies: collider poses → instanced shapes.
        if let Some(rbd) = state.rbd.as_ref() {
            let backend = self.webgpu.as_ref().unwrap().clone();
            if self.rbd_prep_render.is_none() {
                self.rbd_prep_render = WgRbdPrepRender::from_backend(&backend).ok();
            }
            if let Some(shader) = self.rbd_prep_render.as_ref() {
                let body_poses = rbd.body_poses();
                #[cfg(all(feature = "tilelang", feature = "dim3", not(target_arch = "wasm32")))]
                let body_poses = if self.ui.backend_type.is_tilelang() {
                    let poses = self
                        .tilelang
                        .as_ref()
                        .unwrap()
                        .displayed_poses(&self.ui.tilelang);
                    let buffer = &mut self.tilelang_render_poses;
                    if let Some(tensor) =
                        buffer.as_mut().filter(|t| t.len() as usize == poses.len())
                    {
                        backend.write_buffer(tensor.buffer_mut(), 0, poses)?;
                    } else {
                        *buffer = Some(vortx::tensor::Tensor::vector(
                            &backend,
                            poses,
                            khal::BufferUsages::STORAGE | khal::BufferUsages::COPY_DST,
                        )?);
                    }
                    buffer.as_ref().unwrap()
                } else {
                    body_poses
                };
                let mut enc = backend.begin_encoding();
                self.nexus_render
                    .update_instances_direct(&backend, state, body_poses, shader, &mut enc)?;
                // Body-attached visual meshes (e.g. MJCF `<geom>` visuals)
                // follow the body-origin poses; drawn as 1-instance nodes so
                // they too avoid the readback (their local poses are
                // body-relative, composed onto the body pose in the kernel).
                #[cfg(feature = "dim3")]
                if self.nexus_render.has_visual_nodes() {
                    self.nexus_render.update_visual_nodes_direct(
                        &backend, state, body_poses, shader, &mut enc,
                    )?;
                }
                backend.submit(enc)?;
            } else if self.ui.backend_type.is_tilelang() {
                return self.sync_with_readback(state).await;
            }
        }

        if let Some(mpm) = state.mpm.as_ref() {
            let num_particles = mpm.particles.len();
            if num_particles > 0 {
                let backend = self.backend().clone();
                let num_rigid = mpm.rigid_particles.len() as usize;
                let mode = self.ui.mpm_render_mode as u32;

                // Lazily compile the readback kernel (reused across demos).
                if self.mpm_readback.is_none() {
                    self.mpm_readback = WgPrepReadback::from_backend(&backend).ok();
                }
                // (Re)allocate the readback buffers when the particle count
                // changes (emitters growing the particle set, for instance).
                if self.mpm_readback_data.is_none()
                    || self.mpm_readback_counts != (num_particles, num_rigid)
                {
                    self.mpm_readback_data = GpuReadbackData::new(
                        &backend,
                        num_particles,
                        num_rigid,
                        mode,
                        &self.mpm_group_colors,
                    )
                    .ok();
                    self.mpm_readback_counts = (num_particles, num_rigid);
                }

                // Zero-readback: a compute kernel writes per-particle render
                // data straight into the point node's GPU instance buffers.
                if self.mpm_node.is_none() {
                    self.mpm_node = Some(self.new_point_node());
                }
                let bufs = self
                    .mpm_node
                    .as_mut()
                    .unwrap()
                    .instance_compute_buffers(num_particles);
                if let (Some(shader), Some(readback)) =
                    (self.mpm_readback.as_ref(), self.mpm_readback_data.as_mut())
                {
                    let _ = backend.write_buffer(
                        readback.mode.buffer_mut(),
                        0,
                        &[RenderConfig {
                            mode,
                            num_groups: readback.num_groups,
                            ..Default::default()
                        }],
                    );
                    let mut positions = GpuBufferSliceMut::<f32>::from_wgpu(&bufs.positions);
                    let mut deformations = GpuBufferSliceMut::<f32>::from_wgpu(&bufs.deformations);
                    let mut colors = GpuBufferSliceMut::<f32>::from_wgpu(&bufs.colors);
                    let mut enc = backend.begin_encoding();
                    let _ = shader.launch_render(
                        &mut enc,
                        &mut positions,
                        &mut deformations,
                        &mut colors,
                        readback,
                        &mpm.sim_params,
                        &mpm.grid,
                        &mpm.particles,
                    );
                    let _ = backend.submit(enc);
                }
            }
        }

        Ok(())
    }

    /// Reads the latest state from a [`NexusState`] back from the GPU and pushes
    /// it into the viewer-owned render instances: rigid-body collider poses and
    /// the MPM particle point cloud.
    pub async fn sync(
        &mut self,
        state: &mut NexusState,
        timestamps: Option<&mut GpuTimestamps>,
    ) -> Result<(), GpuBackendError> {
        // A backend switch leaves the cached render-prep shaders/buffers bound to
        // the previous device; drop them so they're recompiled/reallocated on the
        // current backend (rebuilt lazily below). Without this, using them on the
        // new backend crashes.
        if self.render_resources_backend != Some(self.ui.backend_type) {
            self.invalidate_render_resources();
            self.last_gpu_pass_times.clear();
            self.last_gpu_total_time_ms = 0.0;
            self.render_resources_backend = Some(self.ui.backend_type);
        }

        if !self.direct_render_path() {
            // Synchronize so the on-gpu physics runtime doesn’t pollute the
            // sync time measurements.
            self.backend().synchronize()?;
        }

        let t0 = web_time::Instant::now();
        // Settings: seed the UI from the scene only when a different demo is
        // loaded; on a restart / backend switch (same demo) keep the user's
        // current settings and push them back into the freshly-built scene.
        if self.ui.settings_demo != Some(self.ui.selected_demo) {
            self.ui.has_rbd = state.rbd.is_some();
            self.ui.has_mpm = state.has_mpm();
            self.ui.sim_settings.mpm_substeps = state.mpm_substeps();
            self.ui.sim_settings.mpm_use_cpic = state.mpm_use_cpic();
            self.ui.sim_settings.mpm_gravity = state.mpm_gravity();
            self.ui.sim_settings.rbd_steps_per_frame = state.rbd_steps_per_frame();
            self.ui.sim_settings.rbd_substeps = state.rbd_substeps();
            #[cfg(feature = "dim3")]
            {
                if let Some(model) = self.rbd_friction_model {
                    state.set_rbd_friction_model(model);
                }
                self.ui.sim_settings.rbd_friction_model = state
                    .rbd_sim_params(0)
                    .map(|params| params.friction_model)
                    .unwrap_or_default();
            }
            self.ui.settings_demo = Some(self.ui.selected_demo);
        } else {
            let s = self.ui.sim_settings.clone();
            state.set_mpm_substeps(s.mpm_substeps);
            state.set_mpm_use_cpic(s.mpm_use_cpic);
            state.set_mpm_gravity(s.mpm_gravity);
            state.set_rbd_steps_per_frame(s.rbd_steps_per_frame);
            state.set_rbd_substeps(self.backend(), s.rbd_substeps);
            #[cfg(feature = "dim3")]
            state.set_rbd_friction_model(s.rbd_friction_model);
        }
        // The compute-graph toggle is a testbed-wide choice, not a scene
        // setting: it always flows from the backend panel into the scene.
        state.set_compute_graphs_enabled(self.ui.compute_graphs);

        // Set every frame, demo switches included. Does nothing if unchanged.
        state.set_deterministic(self.backend(), self.ui.sim_settings.deterministic);

        if self.direct_render_path() {
            self.sync_without_readback(state).await?;
        } else {
            self.sync_with_readback(state).await?;
        }

        if self.ui.backend_type.is_tilelang() {
            self.ui.debug_render.enabled = false;
        }
        let debug_settings = self.ui.debug_render.clone();
        let debug_backend = self.backend().clone();
        self.debug_renderer
            .sync(state, &debug_backend, &debug_settings)
            .await;
        self.ui.debug_lbvh = self.debug_renderer.lbvh_status();
        self.sync_timestamps(timestamps).await;

        // `pipeline.step` overwrites `run_stats` (with empty pass timings) every
        // frame, but the timestamp readback only completes every few frames.
        // Re-apply the last harvested timings so the profiler UI keeps showing
        // them between readbacks instead of flickering to empty.
        if !self.last_gpu_pass_times.is_empty() {
            state.run_stats.gpu_pass_times = self.last_gpu_pass_times.clone();
            state.run_stats.gpu_total_time_ms = self.last_gpu_total_time_ms;
        }

        self.ui.steps = state.steps();
        #[cfg(all(feature = "tilelang", feature = "dim3", not(target_arch = "wasm32")))]
        if self.ui.backend_type.is_tilelang() {
            self.ui.steps = self.ui.tilelang.frames;
        }
        self.ui.run_stats = state.run_stats.clone();
        self.ui.sync_time = t0.elapsed();
        self.ui.counts = state.counts();
        self.scene_synced = true;
        Ok(())
    }

    /// Adds the debug geometry to the point/line renderers of this frame.
    /// They are drawn and cleared by the next `window.render`.
    fn draw_debug_render(&mut self) {
        let line_width = self.ui.debug_render.line_width;
        let point_size = self.ui.debug_render.point_size;

        for line in self.debug_renderer.lines() {
            let color = debug_color(line.color);
            #[cfg(feature = "dim3")]
            self.window
                .draw_line(line.a, line.b, color, line_width, false);
            #[cfg(feature = "dim2")]
            self.window.draw_line_2d(line.a, line.b, color, line_width);
        }

        for pt in self.debug_renderer.points() {
            let color = debug_color(pt.color);
            #[cfg(feature = "dim3")]
            self.window.draw_point(pt.point, color, point_size);
            #[cfg(feature = "dim2")]
            self.window.draw_point_2d(pt.point, color, point_size);
        }
    }

    /// Creates a unit point-cloud base node (a cube in 3D, a rectangle in 2D)
    /// that subsequent per-particle/per-vertex instances are drawn from.
    fn new_point_node(&mut self) -> SceneNodeX {
        #[cfg(feature = "dim2")]
        let mut node = self.scene2d.add_rectangle(1.0, 1.0);
        #[cfg(feature = "dim3")]
        let mut node = self.scene3d.add_cube(1.0, 1.0, 1.0);
        node.enable_backface_culling_recursive(false);
        node
    }

    /// The backend currently selected in the UI.
    pub fn backend_type(&self) -> BackendType {
        self.ui.backend_type
    }

    /// Renders the "Compiling shaders…" overlay for a few frames and presents
    /// them. Call right before a blocking pipeline compilation so the banner is
    /// on screen during the freeze — and, on the web, actually composited first:
    /// rendering several real frames forces the browser to paint before the
    /// (blocking, non-yielding) `create_compute_pipeline` (see
    /// `COMPILE_BANNER_PRESENT_FRAMES`).
    pub async fn show_compile_banner(&mut self) {
        for _ in 0..COMPILE_BANNER_PRESENT_FRAMES {
            let gpu_available = self.webgpu.is_some();
            self.window.draw_ui(|ctx| {
                crate::ui::setup_custom_theme(ctx);
                crate::ui::main_panel(ctx, &mut self.ui, gpu_available);
                crate::ui::compiling_overlay(ctx, self.ui.backend_type.is_tilelang());
            });
            let _ = self
                .window
                .render(
                    Some(&mut self.scene3d),
                    Some(&mut self.scene2d),
                    Some(&mut self.camera3d),
                    Some(&mut self.camera2d),
                    None,
                    None,
                )
                .await;
        }
    }

    /// Drops the cached GPU render-prep shaders and their buffers so they're
    /// rebuilt on the next `sync`. Called when the active backend changes, since
    /// those resources belong to the previous backend's device.
    fn invalidate_render_resources(&mut self) {
        self.rbd_prep_render = None;
        #[cfg(all(feature = "tilelang", feature = "dim3", not(target_arch = "wasm32")))]
        {
            self.tilelang_render_poses = None;
        }
        self.mpm_readback = None;
        self.mpm_readback_data = None;
        self.mpm_readback_counts = (0, 0);
    }

    /// Sets the color palette that MPM particle group ids index into.
    ///
    /// A particle's group is set with [`Particle::with_group`](nexus::mpm::solver::Particle::with_group);
    /// ids past the end of the palette wrap around. Passing an empty slice
    /// restores the built-in palette.
    pub fn set_particle_group_colors(&mut self, colors: &[Vec4]) {
        self.mpm_group_colors = colors.to_vec();
        // Force a reallocation so the new palette reaches the GPU.
        self.mpm_readback_data = None;
        self.mpm_readback_counts = (0, 0);
    }

    /// Tears down the viewer-owned `NexusState` render nodes. A no-op for legacy
    /// `RbdScene` demos (which detach their own nodes). Call between two runs.
    pub fn clear_scene(&mut self) {
        self.scene3d = SceneNode3d::empty();
        self.scene2d = SceneNode2d::empty();
        self.nexus_render.clear();
        self.mpm_node = None;
        self.debug_renderer.clear_scene();
        self.scene_synced = false;
        #[cfg(all(feature = "tilelang", feature = "dim3", not(target_arch = "wasm32")))]
        {
            if let Some(driver) = self.tilelang.take() {
                self.tilelang_previous = self.ui.tilelang.error.is_none().then_some(driver);
            }
            self.ui.tilelang.clear_run();
        }
    }

    /// Advance the selected solver. Demos must use this entry point so the
    /// selected backend owns physics as well as rendering.
    pub async fn simulate(
        &mut self,
        pipeline: &mut NexusPipeline,
        state: &mut NexusState,
        timestamps: Option<&mut GpuTimestamps>,
    ) -> Result<(), GpuBackendError> {
        #[cfg(all(feature = "tilelang", feature = "dim3", not(target_arch = "wasm32")))]
        if self.ui.backend_type.is_tilelang() {
            if self.ui.tilelang.error.is_some() {
                return Ok(());
            }
            if self.tilelang.is_none() {
                self.show_compile_banner().await;
            }
            let result: Result<(), String> = async {
                if self.tilelang.is_none() {
                    let capacity = state
                        .rbd
                        .as_ref()
                        .map(|r| r.collision_pairs_capacity())
                        .unwrap_or(1);
                    let options = crate::tilelang::options(self.ui.backend_type, capacity)?;
                    eprintln!("Loading/preparing {:?} kernels (new specializations can take several minutes)", self.ui.backend_type);
                    // SAFETY: these paths are explicitly selected trusted local
                    // compiler code; options() creates a fresh artifact path.
                    self.tilelang = Some(unsafe {
                        crate::tilelang::TileLangDriver::start(
                            state,
                            options,
                            self.tilelang_previous.take(),
                            &mut self.ui.tilelang,
                        )
                        .await?
                    });
                    eprintln!("TileLang ready in {:.2}s: loaded restart={}, cache={:?}", self.ui.tilelang.preparation_ms / 1000.0, self.ui.tilelang.reused_runtime, self.ui.tilelang.cache);
                    if !self.ui.tilelang.preparation_timings.is_empty() {
                        eprintln!("TileLang preparation phases (seconds): {:?}", self.ui.tilelang.preparation_timings);
                    }
                }
                self.tilelang
                    .as_mut()
                    .unwrap()
                    .step(state, pipeline, &mut self.ui.tilelang)
                    .await
            }
            .await;
            if let Err(error) = result {
                eprintln!("TileLang stopped: {error}");
                self.ui.tilelang.error = Some(error);
                self.ui.run_state = RunState::Paused;
                // Headless snapshot runs must fail instead of saving a plausible
                // image of a solver which did not advance.
                if self.snapshot.is_some() {
                    return Err(GpuBackendError::Unsupported(
                        "TileLang simulation failed; see stderr",
                    ));
                }
            }
            return Ok(());
        }
        pipeline.simulate(self.backend(), state, timestamps).await
    }

    #[cfg(all(feature = "tilelang", feature = "dim3", not(target_arch = "wasm32")))]
    pub fn with_tilelang_comparison(mut self, compare: bool, show_reference: bool) -> Self {
        self.ui.tilelang.compare = compare;
        self.ui.tilelang.show_reference = show_reference;
        self
    }

    #[cfg(all(feature = "tilelang", feature = "dim3", not(target_arch = "wasm32")))]
    pub fn tilelang_error(&self) -> Option<&str> {
        self.ui.tilelang.error.as_deref()
    }

    #[cfg(all(feature = "tilelang", feature = "dim3", not(target_arch = "wasm32")))]
    pub fn tilelang_status(&self) -> &crate::tilelang::TileLangUi {
        &self.ui.tilelang
    }

    /// Whether the simulation should advance this frame, honoring the
    /// run/pause/step UI state. A pending single-step (`Step`) is consumed: this
    /// returns `true` once and then latches the run state back to `Paused`.
    ///
    /// Examples driving a [`NexusState`] gate their `simulate` call on this, the
    /// way the legacy `RbdScene::simulate` did internally.
    ///
    /// Always `false` before the first [`Self::sync`] of a scene, so the first step
    /// already uses the viewer settings (e.g. the deterministic mode).
    pub fn simulating(&mut self) -> bool {
        #[cfg(all(feature = "tilelang", feature = "dim3", not(target_arch = "wasm32")))]
        if self.ui.backend_type.is_tilelang() && self.ui.tilelang.error.is_some() {
            self.ui.run_state = RunState::Paused;
            return false;
        }
        if !self.scene_synced {
            return false;
        }
        match self.ui.run_state {
            RunState::Paused => false,
            RunState::Running => true,
            RunState::Step => {
                self.ui.run_state = RunState::Paused;
                true
            }
        }
    }

    /// Renders one frame of the viewer-owned `NexusState` scene and the UI.
    /// Returns `false` when the loop should end (window closed or a new demo
    /// selected). This is the no-scene-argument counterpart of the legacy
    /// scene-argument `render`.
    pub async fn render_frame(&mut self) -> bool {
        // Build the panel after the caller's last sync, so diagnostics and
        // snapshots describe the body poses rendered in this same frame.
        let gpu_available = self.webgpu.is_some();
        // Disjoint closure capture (edition 2024): the closure borrows `self.ui`
        // and `scene_ui` while `self.window` is the receiver.
        if self.draw_ui {
            self.window.draw_ui(|ctx| {
                crate::ui::setup_custom_theme(ctx);
                crate::ui::main_panel(ctx, &mut self.ui, gpu_available);
            });
        }

        // Finish the egui pass even if a control requested a transition; the
        // next demo must not inherit this scene's unfinished panel.
        // Added before `render`, which draws then clears the point/line renderers.
        self.draw_debug_render();

        // To hide the regular rendering, render empty scenes instead of the real ones.
        let hide_scene =
            self.ui.debug_render.enabled && self.ui.debug_render.hide_regular_rendering;
        let mut empty_scene3d = SceneNode3d::empty();
        let mut empty_scene2d = SceneNode2d::empty();
        let (scene3d, scene2d) = if hide_scene {
            (&mut empty_scene3d, &mut empty_scene2d)
        } else {
            (&mut self.scene3d, &mut self.scene2d)
        };

        let cont = self
            .window
            .render(
                Some(scene3d),
                Some(scene2d),
                Some(&mut self.camera3d),
                Some(&mut self.camera2d),
                None,
                None,
            )
            .await;

        if !cont {
            self.ui.transition = Some(Transition::Quit);
            return false;
        }

        self.frames_rendered += 1;
        if self.ui.wait_for_render {
            Self::wait_for_render().await;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some((frame, path)) = &self.snapshot
            && self.frames_rendered == *frame
        {
            if let Err(err) = self.window.snap_image().save(path) {
                eprintln!("Failed to save the snapshot to {}: {err}", path.display());
            }
            self.ui.transition = Some(Transition::Quit);
            return false;
        }

        self.ui.transition.is_none()
    }

    /// Waits until the work submitted to kiss3d's queue (this frame's rendering) is done.
    async fn wait_for_render() {
        if !kiss3d::context::Context::is_initialized() {
            return;
        }
        let ctxt = kiss3d::context::Context::get();
        let (sender, receiver) = futures::channel::oneshot::channel();
        ctxt.queue.on_submitted_work_done(move || {
            let _ = sender.send(());
        });
        #[cfg(not(target_arch = "wasm32"))]
        let _ = ctxt
            .device
            .poll(khal::re_exports::wgpu::PollType::wait_indefinitely());
        let _ = receiver.await;
    }

    /// Captures the last rendered frame as `(width, height, rgb)`, where `rgb`
    /// is row-major, top-to-bottom, 3 bytes (R, G, B) per pixel.
    ///
    /// This is the off-screen counterpart of the on-window presentation done by
    /// [`Self::render_frame`]: call `render_frame` to draw the scene, then this
    /// to read the framebuffer back to the CPU (e.g. to export a video).
    pub fn snap_rgb(&mut self) -> (u32, u32, Vec<u8>) {
        let img = self.window.snap_image();
        (img.width(), img.height(), img.into_raw())
    }

    /// Pipelined frame capture: completes the capture started by the previous
    /// call (returning *that* frame, one frame late) and starts a non-blocking
    /// capture of the frame just rendered. Returns `None` on the first call.
    /// Unlike [`Self::snap_rgb`] this never stalls waiting for the GPU, since
    /// the copy of frame N is collected only after frame N+1 was rendered.
    /// Call [`Self::snap_rgb_flush`] after the loop to collect the last frame.
    pub fn snap_rgb_async(&mut self) -> Option<(u32, u32, Vec<u8>)> {
        let prev = self.snap_rgb_flush();
        self.window.snap_begin();
        prev
    }

    /// Completes and returns a capture left in flight by
    /// [`Self::snap_rgb_async`], or `None` when there is none.
    pub fn snap_rgb_flush(&mut self) -> Option<(u32, u32, Vec<u8>)> {
        let img = self.window.snap_finish()?;
        Some((img.width(), img.height(), img.into_raw()))
    }

    /// Whether presentation is vsync-locked (windowed viewers only; always
    /// `false` headless).
    pub fn vsync(&self) -> bool {
        self.window.vsync()
    }

    /// Enables/disables vsync on the window's swapchain. With vsync off,
    /// [`Self::render_frame`] no longer blocks on the display refresh —
    /// essential when capturing video faster than real time. No-op headless.
    pub fn set_vsync(&mut self, enabled: bool) {
        self.window.set_vsync(enabled);
    }

    /// Whether [`Self::render_frame`] draws the built-in egui panel (default
    /// `true`). Disable for clean frame capture.
    pub fn set_draw_ui(&mut self, enabled: bool) {
        self.draw_ui = enabled;
    }

    /// Renders one path-traced frame of the viewer-owned scene with kiss3d's
    /// GPU path tracer, instead of the rasterizer used by
    /// [`Self::render_frame`].
    ///
    /// The tracer accumulates samples across calls while the scene and camera
    /// are static, and restarts accumulation automatically when either changes.
    /// Call it several times per video frame (or raise
    /// [`Self::set_raytracer_samples_per_frame`]) to converge before grabbing
    /// the image with [`Self::snap_rgb`]. Returns `false` when the loop
    /// should end (window closed).
    #[cfg(feature = "dim3")]
    pub async fn raytrace_frame(&mut self) -> bool {
        let raytracer = self.raytracer.get_or_insert_with(RayTracer::new);
        let cont = self
            .window
            .raytrace_3d(&mut self.scene3d, &mut self.camera3d, raytracer)
            .await;
        if !cont {
            self.ui.transition = Some(Transition::Quit);
        }
        cont
    }

    /// Number of path-tracing samples accumulated per [`Self::raytrace_frame`]
    /// call (default: chosen by kiss3d from the GPU tier).
    #[cfg(feature = "dim3")]
    pub fn set_raytracer_samples_per_frame(&mut self, samples: u32) {
        self.raytracer
            .get_or_insert_with(RayTracer::new)
            .set_samples_per_frame(samples);
    }

    /// Maximum path-tracing bounce depth.
    #[cfg(feature = "dim3")]
    pub fn set_raytracer_max_bounces(&mut self, bounces: u32) {
        self.raytracer
            .get_or_insert_with(RayTracer::new)
            .set_max_bounces(bounces);
    }

    /// Which intersection backend the path tracer uses: hardware ray queries
    /// (RT cores, when the device supports them) or the portable
    /// compute-shader BVH fallback.
    #[cfg(feature = "dim3")]
    pub fn raytracer_backend(&mut self) -> kiss3d::renderer::RayBackend {
        self.raytracer.get_or_insert_with(RayTracer::new).backend()
    }

    /// [`Self::raytracer_backend`] as a string (`"hardware"` / `"software"`),
    /// for consumers that don't depend on kiss3d directly (e.g. the Python
    /// bindings).
    #[cfg(feature = "dim3")]
    pub fn raytracer_backend_name(&mut self) -> &'static str {
        match self.raytracer_backend() {
            kiss3d::renderer::RayBackend::Hardware => "hardware",
            kiss3d::renderer::RayBackend::Software => "software",
        }
    }

    /// Enables/disables the path tracer's denoiser.
    #[cfg(feature = "dim3")]
    pub fn set_raytracer_denoise(&mut self, enabled: bool) {
        self.raytracer
            .get_or_insert_with(RayTracer::new)
            .set_denoise(enabled);
    }

    /// Draws example-specific egui widgets into the current frame's UI pass.
    ///
    /// Call this once per frame, after [`Self::render_frame`], to overlay a
    /// custom panel or window (e.g. a model picker) on top of the viewer's
    /// built-in UI. Because kiss3d merges every `draw_ui` call of a frame into
    /// the same egui pass, the widgets composite with the main panel and are
    /// presented on the next `render_frame`.
    pub fn draw_custom_ui(&mut self, ui_fn: impl FnOnce(&kiss3d::egui::Context)) {
        self.window.draw_ui(ui_fn);
    }
}

/// Builds MPM particle render instances from `WgPrepReadback` output: each
/// particle's position, mode-dependent color, and deformation transform (so
/// stretched/sheared particles render deformed rather than as fixed dots).
#[cfg(feature = "dim3")]
fn build_mpm_instances(instances: &[ReadbackData]) -> Vec<InstanceData3d> {
    use nexus::mpm::mpm_shaders::PaddingExt;
    instances
        .iter()
        .map(|d| InstanceData3d {
            position: d.position,
            color: Color::new(d.color.x, d.color.y, d.color.z, d.color.w),
            deformation: d.deformation.remove_padding(),
            ..Default::default()
        })
        .collect()
}

#[cfg(feature = "dim2")]
fn build_mpm_instances(instances: &[ReadbackData]) -> Vec<InstanceData2d> {
    instances
        .iter()
        .map(|d| InstanceData2d {
            position: d.position,
            color: [d.color.x, d.color.y, d.color.z, d.color.w],
            deformation: d.deformation,
            ..Default::default()
        })
        .collect()
}

/// Converts a debug color from sRGB to the linear color kiss3d expects.
/// Without it, all the debug colors look too bright.
fn debug_color([r, g, b, a]: [f32; 4]) -> Color {
    fn to_linear(c: f32) -> f32 {
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    }
    Color::new(to_linear(r), to_linear(g), to_linear(b), a)
}

#[cfg(all(
    test,
    feature = "tilelang",
    feature = "dim3",
    not(target_arch = "wasm32")
))]
mod tilelang_viewer_tests {
    use super::*;

    #[test]
    #[ignore = "requires an offscreen graphics adapter"]
    fn backend_transition_finishes_the_pending_ui_frame() {
        const CHILD: &str = "NEXUS_TESTBED_UI_TEST_CHILD";
        if std::env::var_os(CHILD).is_none() {
            // Match kiss3d's process-scoped application lifetime. wgpu's TLS
            // teardown is not supported on a returning libtest worker thread.
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "viewer::tilelang_viewer_tests::backend_transition_finishes_the_pending_ui_frame", "--ignored", "--test-threads=1"])
                .env(CHILD, "1")
                .output().unwrap();
            assert!(
                output.status.success(),
                "{}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }
        futures::executor::block_on(async {
            // Keep the graphics window process-scoped, like kiss3d::main. This
            // test checks the UI pass boundary, not library GPU/TLS teardown.
            let mut viewer = std::mem::ManuallyDrop::new(
                NexusViewer::new_headless_with_size(vec![], 128, 96).await,
            );
            viewer.ui.transition = Some(Transition::Switch);
            assert!(!viewer.render_frame().await);
            // Dropping out before render leaves kiss3d's egui pass open. The
            // next demo would append a second panel to that unfinished pass.
            assert_eq!(viewer.frames_rendered, 1);
        });
        std::process::exit(0);
    }
}
