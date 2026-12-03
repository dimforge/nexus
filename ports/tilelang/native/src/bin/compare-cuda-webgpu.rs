//! Bounded, synchronized warm frame comparison using one native scene upload.
use khal::backend::{Backend, GpuBackend, WebGpu};
use nexus_rbd3d::{
    pipeline::{RbdPipeline, RbdState},
    rapier::prelude::*,
    shaders::dynamics::RbdSimParams,
};
use nexus_tilelang_native::{
    runtime::{RuntimeOptions, TileLangBackend, TileLangSimulation},
    upload_cases::{capacities, scene, wide_scene},
};
use std::{path::PathBuf, time::Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    futures::executor::block_on(run())
}

async fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let python = PathBuf::from(args.next().ok_or("Expected Python executable")?).canonicalize()?;
    let workspace = PathBuf::from(args.next().ok_or("Expected fresh workspace path")?);
    let workload = args.next().unwrap_or_else(|| "wide".into());
    let kernel_cache = args.next().map(PathBuf::from);
    if std::env::var_os("NEXUS_DISABLE_BF").is_none() {
        return Err("Set NEXUS_DISABLE_BF=1 to select LBVH on both backends".into());
    }
    let mut webgpu = WebGpu::default().await?;
    println!("WebGPU adapter: {:?}", webgpu.device().adapter_info());
    webgpu.force_buffer_copy_src = true;
    let backend = GpuBackend::WebGpu(webgpu);
    let mesh = workload == "mesh";
    let scenes = if mesh {
        let triangle = SharedShape::trimesh_with_flags(
            vec![
                Vec3::new(-2., 0., -2.),
                Vec3::new(2., 0., -2.),
                Vec3::new(0., 0., 2.),
            ],
            vec![[0, 1, 2]],
            TriMeshFlags::MERGE_DUPLICATE_VERTICES,
        )?;
        vec![scene(0., triangle)]
    } else if workload == "wide" || workload == "batched" {
        let batches = if workload == "batched" { 16 } else { 1 };
        (0..batches).map(|i| wide_scene(i as f32 * 10.)).collect()
    } else {
        return Err("Expected wide, batched, or mesh".into());
    };
    let mb = MultibodyJointSet::new();
    let mut params = RbdSimParams::tgs_soft();
    params.dt = 0.03;
    params.num_solver_iterations = 3;
    params.num_internal_pgs_iterations = 5;
    let mut caps = capacities(scenes.len() as u32);
    if !mesh {
        caps.body_capacity = 66;
    }
    caps.collisions_capacity = if mesh { 64 } else { 512 };
    let refs: Vec<_> = scenes
        .iter()
        .map(|(b, c, j)| (b, c, j, &mb, &params))
        .collect();
    let mut state = RbdState::from_rapier(&backend, &refs, caps);
    if mesh {
        let mut poses = backend.slow_read_vec(state.body_poses().buffer()).await?;
        poses[0].translation.y -= 2.45;
        backend.write_buffer(state.body_poses_mut().buffer_mut(), 0, &poses)?;
    }
    state.set_gravity(
        &backend,
        if mesh {
            [0., -3., 0.5]
        } else {
            [0., -9.81, 0.]
        },
    );
    state.set_deterministic(&backend, true);
    let upload = state.read_scene_upload(&backend).await?;
    let capacity = upload.batch_indices.collision_pairs_capacity;
    let pipeline = RbdPipeline::new(&backend)?;
    let mut cuda = unsafe {
        TileLangSimulation::from_upload(
            &upload,
            RuntimeOptions {
                backend: TileLangBackend::Cuda,
                python,
                workspace,
                port_directory: PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .parent()
                    .unwrap()
                    .into(),
                initial_pair_capacity: capacity,
                max_pair_capacity: capacity,
                contact_reduction: pipeline.contact_reduction,
                kernel_cache,
                trace_steps: None,
            },
        )
    }?;
    let mut elapsed = Vec::new();
    for frame in 1..=35 {
        let start = Instant::now();
        pipeline.step(&backend, &mut state, None)?;
        backend.synchronize()?;
        let webgpu_ms = start.elapsed().as_secs_f64() * 1000.;
        let start = Instant::now();
        cuda.step()?;
        let cuda_ms = start.elapsed().as_secs_f64() * 1000.;
        if frame > 5 {
            elapsed.push([webgpu_ms, cuda_ms]);
        }
        if frame == 1 || frame == 35 {
            let poses = backend.slow_read_vec(state.body_poses().buffer()).await?;
            let other = cuda.body_poses()?;
            let live =
                (upload.batch_indices.bodies_len * upload.batch_indices.num_batches) as usize;
            let velocities = backend.slow_read_vec(state.vels().buffer()).await?;
            let cuda_velocities = cuda.velocities()?;
            let mut maxima = [0.0f32; 4];
            for i in 0..live {
                let (a, b) = (poses[i], other[i]);
                let (u, v) = (velocities[i], cuda_velocities[i]);
                let deltas = [
                    (a.translation - b.translation).length(),
                    (a.rotation - b.rotation)
                        .length()
                        .min((a.rotation + b.rotation).length()),
                    (u.linear - v.linear).length(),
                    (u.angular - v.angular).length(),
                ];
                for (value, delta) in maxima.iter_mut().zip(deltas) {
                    if !delta.is_finite() {
                        return Err("Non-finite body state difference".into());
                    }
                    *value = value.max(delta);
                }
            }
            println!(
                "Frame {frame} max errors [position, quaternion, linear velocity, angular velocity]: {maxima:?}"
            );
        }
    }
    println!(
        "Warm frame times in ms [WebGPU, CUDA]: {}",
        serde_json::to_string(&elapsed)?
    );
    Ok(())
}
