use inflector::Inflector;
use nexus_viewer3d::{BackendType, DemoKind, NexusViewer};
use nexus3d::prelude::{NexusPipeline, NexusPipelineMask};

mod rbd_balls3;
mod rbd_boxes3;
mod rbd_boxes_and_balls3;
mod rbd_compound3;
mod rbd_dynamic3;
mod rbd_joint_ball3;
mod rbd_joint_fixed3;
mod rbd_joint_prismatic3;
mod rbd_joint_revolute3;
mod rbd_joint_revolute_batch3;
mod rbd_joints3;
mod rbd_keva3;
mod rbd_many_pyramids3;
mod rbd_many_pyramids_batch3;
mod rbd_tilelang_comparison3;
// The robot loaders read URDF/MJCF assets from the filesystem, so they are
// native-only.
#[cfg(not(target_arch = "wasm32"))]
mod rbd_mujoco_menagerie3;
mod rbd_multibody_pendulum3;
mod rbd_primitives3;
mod rbd_pyramid3;
mod rbd_trimesh3;
#[cfg(not(target_arch = "wasm32"))]
mod rbd_urdf3;

// MPM examples.
mod mpm_centilever_beam3;
// mod mpm_dam_break3;
mod mpm_elastic_cut3;
mod mpm_emitter3;
mod mpm_erosion3;
mod mpm_heightfield3;
mod mpm_jelly_drop3;
mod mpm_sand3;
mod mpm_snow3;

// Large stress scenes, listed in their own picker group.
mod stress_scenes;

/// Declares the demo registry: a `(name, kind)` list for the picker UI and a
/// name -> `run()` dispatcher. Keeping both in one macro keeps them in sync.
/// Entries can carry attributes (e.g. `#[cfg(...)]`) to exclude a demo from
/// some targets.
macro_rules! demos {
    ( $( $(#[$attr:meta])* $name:literal => $kind:ident : $module:ident ),* $(,)? ) => {
        // Built with `push` (not `vec![]`) so per-entry `#[cfg]` attributes
        // can exclude entries on some targets.
        #[allow(clippy::vec_init_then_push)]
        fn demo_list() -> Vec<(String, DemoKind)> {
            let mut demos: Vec<(String, DemoKind)> = Vec::new();
            $(
                $(#[$attr])*
                demos.push(($name.to_string(), DemoKind::$kind));
            )*
            demos.extend(stress_scenes::demo_list());
            // Lexicographic sort, with stress tests (names starting with '(')
            // moved to the end of the list.
            demos.sort_by(|a, b| match (a.0.starts_with('('), b.0.starts_with('(')) {
                (true, true) | (false, false) => a.0.cmp(&b.0),
                (true, false) => std::cmp::Ordering::Greater,
                (false, true) => std::cmp::Ordering::Less,
            });
            demos
        }

        async fn dispatch(name: &str, viewer: &mut NexusViewer, pipeline: &mut NexusPipeline) {
            match name {
                // `run` may return `()` (legacy demos) or a `Result` (demos
                // migrated to the `NexusState` API); discard whatever it yields
                // so every arm has the same `()` type.
                $( $(#[$attr])* $name => { let _ = $module::run(viewer, pipeline).await; }, )*
                _ => {
                    if stress_scenes::run(name, viewer, pipeline).await.is_none() {
                        eprintln!("Unknown demo: '{name}'");
                    }
                }
            }
        }
    };
}

demos! {
    "TileLang comparison" => Rbd : rbd_tilelang_comparison3,
    "Balls" => Rbd : rbd_balls3,
    "Boxes" => Rbd : rbd_boxes3,
    "Boxes & balls" => Rbd : rbd_boxes_and_balls3,
    "Compound" => Rbd : rbd_compound3,
    "Dynamic insertion" => Rbd : rbd_dynamic3,
    "Primitives" => Rbd : rbd_primitives3,
    "Pyramid" => Rbd : rbd_pyramid3,
    "Many pyramids" => Rbd : rbd_many_pyramids3,
    "Many pyramids (batched)" => Rbd : rbd_many_pyramids_batch3,
    "Keva tower" => Rbd : rbd_keva3,
    "Joints (multibody)" => Rbd : rbd_joints3,
    "Joints (Spherical)" => Rbd : rbd_joint_ball3,
    "Joints (Fixed)" => Rbd : rbd_joint_fixed3,
    "Joints (Prismatic)" => Rbd : rbd_joint_prismatic3,
    "Joints (Revolute)" => Rbd : rbd_joint_revolute3,
    "Joints (Revolute - Batched)" => Rbd : rbd_joint_revolute_batch3,
    "Multibody (Pendulum)" => Rbd : rbd_multibody_pendulum3,
    "Trimesh" => Rbd : rbd_trimesh3,
    #[cfg(not(target_arch = "wasm32"))]
    "URDF (multibody)" => Rbd : rbd_urdf3,
    #[cfg(not(target_arch = "wasm32"))]
    "MuJoCo Menagerie" => Rbd : rbd_mujoco_menagerie3,
    // MPM demos.
    "Cantilever beam" => Mpm : mpm_centilever_beam3,
    "Sand" => Mpm : mpm_sand3,
    "Sand emitter" => Mpm : mpm_emitter3,
    "Heightfield" => Mpm : mpm_heightfield3,
    "Elastic cut" => Mpm : mpm_elastic_cut3,
    // "Dam break" => Mpm : mpm_dam_break3,
    "Erosion" => Mpm : mpm_erosion3,
    "Snow" => Mpm : mpm_snow3,
    "Jelly drop" => Mpm : mpm_jelly_drop3,
}

struct CliOptions {
    example: Option<String>,
    list: bool,
    tilelang: Option<String>,
    compare: bool,
    reference_view: bool,
    cpu: bool,
    cuda: bool,
    compute_graphs: bool,
    metal: bool,
    run: bool,
    deterministic: bool,
    snapshot: Option<(u32, String)>,
    headless: bool,
}

fn parse_command_line() -> CliOptions {
    let mut args = std::env::args();
    let mut opts = CliOptions {
        example: None,
        list: false,
        tilelang: None,
        compare: false,
        reference_view: false,
        cpu: false,
        cuda: false,
        compute_graphs: false,
        metal: false,
        run: false,
        deterministic: false,
        snapshot: None,
        headless: false,
    };

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--example" => opts.example = args.next(),
            "--list" => opts.list = true,
            "--tilelang" => {
                opts.tilelang = Some(
                    args.next()
                        .expect("--tilelang requires c, metal, cuda or ascend"),
                )
            }
            "--compare" => opts.compare = true,
            "--reference-view" => {
                opts.compare = true;
                opts.reference_view = true;
            }
            "--cpu" => opts.cpu = true,
            "--cuda" => opts.cuda = true,
            "--compute-graphs" => opts.compute_graphs = true,
            "--metal" => opts.metal = true,
            "--run" => opts.run = true,
            "--deterministic" => opts.deterministic = true,
            "--snapshot" => {
                let frame = args.next().and_then(|f| f.parse().ok());
                opts.snapshot = frame.zip(args.next());
            }
            "--headless" => opts.headless = true,
            _ => {}
        }
    }

    opts
}

#[kiss3d::main]
pub async fn main() {
    env_logger::init();
    let opts = parse_command_line();
    #[cfg(target_os = "windows")]
    if opts.headless {
        // kiss3d caches GPU resources in thread locals. A joined render thread
        // drops them while the Vulkan driver is still active on Windows.
        std::thread::spawn(move || pollster::block_on(run_testbed(opts)))
            .join()
            .unwrap();
        return;
    }
    run_testbed(opts).await;
}

async fn run_testbed(opts: CliOptions) {
    if let Some(target) = &opts.tilelang {
        if !matches!(target.as_str(), "c" | "metal" | "cuda" | "ascend") {
            panic!("--tilelang expects c, metal, cuda or ascend");
        }
        if !cfg!(all(feature = "tilelang", not(target_arch = "wasm32"))) {
            panic!("Rebuild with --features tilelang on a native target");
        }
        if target == "metal" && !cfg!(feature = "metal") {
            panic!("Rebuild with --features tilelang,metal");
        }
    } else if opts.compare {
        panic!("--compare/--reference-view require --tilelang c, metal, cuda or ascend");
    }
    let demos = demo_list();

    if opts.list {
        for (name, _) in &demos {
            println!("{}", name.to_camel_case());
        }
        return;
    }

    // Resolve `--example NAME` to a starting demo index.
    let mut selected = 0;
    if let Some(ref demo) = opts.example {
        match demos
            .iter()
            .position(|(name, _)| name.to_camel_case().as_str() == demo.as_str())
        {
            Some(i) => selected = i,
            None => {
                eprintln!("Invalid example to run provided: '{demo}'");
                return;
            }
        }
    }

    let mut viewer = if opts.headless {
        NexusViewer::new_headless_with_size(demos.clone(), 1600, 1200).await
    } else {
        NexusViewer::new(demos.clone()).await
    };
    // The testbed runs every demo with the twist friction model by default.
    viewer = viewer
        .with_selected_demo(selected)
        .with_wait_for_render(true)
        .with_rbd_friction_model(nexus3d::rbd::dynamics::FrictionModel::Simplified);
    if opts.cpu {
        viewer = viewer.with_cpu();
    }
    #[cfg(feature = "cuda")]
    if opts.cuda {
        viewer = viewer.with_backend(nexus_viewer3d::BackendType::Cuda);
    }
    if opts.compute_graphs {
        viewer = viewer.with_compute_graphs(true);
    }
    #[cfg(feature = "metal")]
    if opts.metal {
        viewer = viewer.with_backend(nexus_viewer3d::BackendType::Metal);
    }
    #[cfg(all(feature = "tilelang", not(target_arch = "wasm32")))]
    if let Some(target) = &opts.tilelang {
        let backend = match target.as_str() {
            "c" => BackendType::TileLangC,
            "cuda" => BackendType::TileLangCuda,
            "ascend" => BackendType::TileLangAscend,
            #[cfg(feature = "metal")]
            "metal" => BackendType::TileLangMetal,
            _ => unreachable!(),
        };
        viewer = viewer
            .with_backend(backend)
            .with_tilelang_comparison(opts.compare, opts.reference_view);
    }
    if opts.run {
        viewer = viewer.with_running();
    }
    if opts.deterministic {
        viewer = viewer.with_deterministic(true);
    }
    #[cfg(not(target_arch = "wasm32"))]
    if let Some((frame, path)) = opts.snapshot.clone() {
        viewer = viewer.with_snapshot(frame, path);
    }

    // The GPU pipelines are owned here (not by `NexusState`) so they can be
    // compiled once up-front and reused across demos. A backend switch drops and
    // recompiles them.
    let mut pipeline = NexusPipeline::default();
    let mut compiled_backend: Option<BackendType> = None;

    // Each selected demo owns its own loop (`run`); it returns when the user
    // closes the window or picks another demo (via the picker, which makes
    // `viewer.render()` return false).
    loop {
        // Initialize the currently-selected backend (it may have just changed
        // via the UI backend selector). Idempotent for already-created backends.
        viewer.init_backend();

        // Compile all pipelines up-front the first time each backend is used,
        // showing the "Compiling shaders…" banner while it blocks — so the
        // freeze is explained and never happens mid-demo. A backend switch
        // drops the stale (other-device) pipelines and recompiles.
        let backend_type = viewer.backend_type();
        if compiled_backend != Some(backend_type) {
            pipeline = NexusPipeline::default();
            #[cfg(all(feature = "tilelang", not(target_arch = "wasm32")))]
            viewer.set_tilelang_presentation(None);
            #[cfg(all(feature = "tilelang", not(target_arch = "wasm32")))]
            if backend_type.is_tilelang() {
                let (driver, presentation) = nexus_viewer3d::tilelang::TileLangPipeline::new(
                    backend_type,
                    opts.snapshot.is_some(),
                )
                .expect("selected TileLang backend");
                pipeline.simulation_driver = Some(Box::new(driver));
                viewer.set_tilelang_presentation(Some(presentation));
            }
            if !backend_type.is_tilelang() {
                if backend_type != BackendType::Cpu {
                    viewer.show_compile_banner().await;
                }
                if let Err(err) =
                    pipeline.preload_pipelines(viewer.backend(), NexusPipelineMask::all())
                {
                    eprintln!("Failed to preload GPU pipelines: {err:?}");
                }
            }
            compiled_backend = Some(backend_type);
        }

        // The application starts a fresh simulation; the viewer only clears
        // presentation resources. Solver code can be reused across demos.
        #[cfg(all(feature = "tilelang", not(target_arch = "wasm32")))]
        if let Some(driver) = pipeline.simulation_driver.as_mut() {
            driver.reset();
        }
        let sel = viewer.selected_demo();
        let demo_backend = viewer.backend().clone();
        dispatch(&demos[sel].0, &mut viewer, &mut pipeline).await;
        #[cfg(all(feature = "tilelang", not(target_arch = "wasm32")))]
        {
            if opts.snapshot.is_some() && viewer.tilelang_error().is_some() {
                std::process::exit(1);
            }
            if viewer.backend_type().is_tilelang() {
                println!("TileLang testbed result: {:?}", viewer.tilelang_status());
            }
        }
        // The demo's state is dropped: let its backend release that memory. CUDA frees
        // asynchronously and only hands the memory back on a synchronization, which never
        // comes once the UI switched to another backend.
        let _ = khal::backend::Backend::synchronize(&demo_backend);
        if viewer.quitting() {
            break;
        }
        viewer.clear_scene();
        viewer.clear_transition();
    }
}
