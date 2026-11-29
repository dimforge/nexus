//! Regenerate a small motorized contact case with the checkout's actual WebGPU shaders.
use khal::backend::{Backend, GpuBackend, WebGpu};
use nexus_rbd3d::{
    pipeline::{RbdCapacities, RbdPipeline, RbdState},
    rapier::prelude::*,
    shaders::dynamics::RbdSimParams,
};
use nexus_tilelang_native::runtime::{RuntimeOptions, TileLangBackend, TileLangSimulation};
use nexus_tilelang_native::{multibody_comparison::capture_contact_solve, upload::write_inputs};
use std::{fs, path::PathBuf};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    futures::executor::block_on(run())
}

async fn run() -> Result<(), Box<dyn std::error::Error>> {
    let dir = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .ok_or("Expected output directory")?,
    );
    fs::create_dir_all(&dir)?;
    let mut web = WebGpu::default().await?;
    web.force_buffer_copy_src = true;
    let gpu = GpuBackend::WebGpu(web);
    let mut bodies = RigidBodySet::new();
    let mut colliders = ColliderSet::new();
    let ground = bodies.insert(RigidBodyBuilder::fixed().translation(Vec3::new(0., -0.1, 0.)));
    colliders.insert_with_parent(ColliderBuilder::cuboid(3., 0.1, 3.), ground, &mut bodies);
    let mut mb = MultibodyJointSet::new();
    let mut parent = None;
    for k in 0..3 {
        let rb = bodies.insert(
            RigidBodyBuilder::dynamic()
                .translation(Vec3::new(k as f32 * 0.36, 0.14, 0.0))
                .can_sleep(false),
        );
        colliders.insert_with_parent(ColliderBuilder::ball(0.15).density(500.), rb, &mut bodies);
        if let Some(p) = parent {
            let joint = RevoluteJointBuilder::new(Vec3::Z)
                .local_anchor1(Vec3::new(0.18, 0., 0.))
                .local_anchor2(Vec3::new(-0.18, 0., 0.))
                .motor_position(-0.1 * k as f32, 30., 2.)
                .limits([-0.4, 0.4]);
            mb.insert(p, rb, joint, true)
                .ok_or("Failed to insert test articulation")?;
        }
        parent = Some(rb);
    }
    for (_, rb) in bodies.iter_mut() {
        rb.recompute_mass_properties_from_colliders(&colliders);
    }
    let joints = ImpulseJointSet::new();
    let params = RbdSimParams {
        dt: 1. / 240.,
        num_solver_iterations: 1,
        num_internal_pgs_iterations: 4,
        ..Default::default()
    };
    let batch = (&bodies, &colliders, &joints, &mb, &params);
    let caps = RbdCapacities {
        batches: 3,
        body_capacity: 8,
        collisions_capacity: 48,
        mb_contact_constraints_capacity: 48,
        ..Default::default()
    };
    let mut state = RbdState::from_rapier(&gpu, &[batch; 3], caps);
    state.set_implicit_coriolis(&gpu, false);
    state.set_substep_refresh(false, false);
    state.set_gravity(&gpu, [0., -9.81, 0.]);
    state.set_deterministic(&gpu, true);
    let upload = state.read_scene_upload(&gpu).await?;
    write_inputs(&upload, &dir.join("upload"))?;
    let mut cuda = if let Some(python) = std::env::args_os().nth(2) {
        let options = RuntimeOptions {
            backend: TileLangBackend::Cuda,
            python: python.into(),
            port_directory: PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .parent()
                .unwrap()
                .into(),
            workspace: dir.join("resident"),
            kernel_cache: std::env::args_os().nth(3).map(PathBuf::from),
            initial_pair_capacity: 48,
            max_pair_capacity: 48,
            trace_steps: None,
            contact_reduction: false,
        };
        // The replay creates the workspace and uses the port and Python interpreter supplied by the developer.
        Some(unsafe { TileLangSimulation::from_upload(&upload, options) }?)
    } else {
        None
    };

    let mut counts = Vec::new();
    let pipeline = RbdPipeline::new(&gpu)?;
    for step in 1..=8 {
        if let Some(simulation) = &mut cuda {
            let progress = simulation.step()?;
            counts.push(progress.counts["mb_contact_rows"]);
            fs::write(
                dir.join(format!("cuda-poses-{step}.bin")),
                bytemuck::cast_slice(&simulation.body_poses()?),
            )?;
            fs::write(
                dir.join(format!("cuda-dofs-{step}.bin")),
                bytemuck::cast_slice(&simulation.read_words("Dofs")?),
            )?;
            if step == 4 {
                let checkpoint = simulation.checkpoint()?;
                // This checkpoint came from this running simulation at the same frame.
                unsafe { simulation.restore_checkpoint(&checkpoint) }?;
            }
        }
        pipeline.step(&gpu, &mut state, None)?;
        gpu.synchronize()?;
        let poses = gpu.slow_read_vec(state.body_poses().buffer()).await?;
        let dofs = gpu
            .slow_read_vec(state.multibodies().dof_state().buffer())
            .await?;
        fs::write(
            dir.join(format!("dofs-{step}.bin")),
            bytemuck::cast_slice(&dofs),
        )?;
        fs::write(
            dir.join(format!("poses-{step}.bin")),
            bytemuck::cast_slice(&poses),
        )?;
    }
    fs::write(dir.join("counts.json"), serde_json::to_vec(&counts)?)?;
    capture_contact_solve(&gpu, &state, params.dt, &dir.join("solve")).await
}
