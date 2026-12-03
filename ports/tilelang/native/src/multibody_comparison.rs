//! Identical-input multibody stage comparison for any initialized 3D RbdState.
use super::multibody_joint_comparison::JointReference;
use khal::backend::{Backend, Encoder, GpuBackend};
use nexus_rbd3d::{SPIRV_DIR, pipeline::RbdState, shaders::dynamics::*};
use serde_json::json;
use std::{fs, path::Path};
pub(super) type CaptureResult<T> = Result<T, Box<dyn std::error::Error>>;

/// Freeze one state's generalized accelerations and replay integration and kinematics
/// on independent WebGPU storage. The caller can continue using the original simulation.
pub async fn capture_kinematics(
    gpu: &GpuBackend,
    state: &RbdState,
    dt: f32,
    iterations: u32,
    directory: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    capture(gpu, state, dt, iterations, directory, Stages::Kinematics).await
}

/// Recompute Jacobians, mass matrices and generalized accelerations at every step.
/// This reference runs articulated free dynamics without joint or contact constraints.
pub async fn capture_forward_dynamics(
    gpu: &GpuBackend,
    state: &RbdState,
    dt: f32,
    iterations: u32,
    directory: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    capture(
        gpu,
        state,
        dt,
        iterations,
        directory,
        Stages::ForwardDynamics,
    )
    .await
}

/// Replay a single substep per frame with native motor, limit, coupling and friction rows.
pub async fn capture_joint_dynamics(
    gpu: &GpuBackend,
    state: &RbdState,
    dt: f32,
    iterations: u32,
    directory: &Path,
) -> CaptureResult<()> {
    capture(gpu, state, dt, iterations, directory, Stages::Joints).await
}

/// Rebuild contact response columns and solve both normal and Coulomb friction
/// rows from the manifold geometry assembled in the preceding native step.
pub async fn capture_contact_solve(
    gpu: &GpuBackend,
    state: &RbdState,
    dt: f32,
    directory: &Path,
) -> CaptureResult<()> {
    capture(gpu, state, dt, 1, directory, Stages::Contacts).await
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum Stages {
    Kinematics,
    ForwardDynamics,
    Joints,
    Contacts,
}

async fn capture(
    gpu: &GpuBackend,
    state: &RbdState,
    dt: f32,
    iterations: u32,
    directory: &Path,
    stages: Stages,
) -> Result<(), Box<dyn std::error::Error>> {
    let dynamics = stages != Stages::Kinematics;
    let joints = matches!(stages, Stages::Joints | Stages::Contacts);
    if !matches!(gpu, GpuBackend::WebGpu(_)) || iterations == 0 || !dt.is_finite() || dt <= 0.0 {
        return Err("Expected WebGPU, a positive timestep and at least one iteration".into());
    }
    let mb = state.multibodies();
    let ids = gpu.slow_read_vec(state.batch_indices().buffer()).await?;
    let count = ids[0].num_batches * ids[0].multibodies_len;
    if dynamics && (ids[0].mass_matrix_acc_section_offset != 0 || count == 0) {
        return Err("Forward dynamics capture requires a nonempty explicit-Coriolis scene".into());
    }
    let groups = count.div_ceil(64).max(1);
    let vel = GpuMbIntegrateVelocities::from_dir(gpu, &SPIRV_DIR)?;
    let pos = GpuMbIntegrate::from_dir(gpu, &SPIRV_DIR)?;
    let fk = GpuMbKinematicsSerial::from_dir(gpu, &SPIRV_DIR)?;
    let mut sizes = serde_json::Map::new();
    fs::create_dir_all(directory)?;
    let mut write = |name: &str, bytes: &[u8]| -> std::io::Result<()> {
        sizes.insert(name.into(), json!(bytes.len() / 4));
        fs::write(directory.join(format!("{name}.bin")), bytes)
    };
    macro_rules! snapshot {
        ($name:literal,$tensor:expr) => {{
            let data = gpu.slow_read_vec($tensor.buffer()).await?;
            write($name, bytemuck::cast_slice(&data))?;
            data
        }};
    }
    let mut infos = gpu.slow_read_vec(mb.multibody_info().buffer()).await?;
    if stages == Stages::Joints {
        for info in &mut infos {
            info.contact_constraint_count = 0;
        }
    }
    write("Infos", bytemuck::cast_slice(&infos))?;
    let info_buf = gpu.init_buffer(&infos, khal::BufferUsages::STORAGE)?;
    snapshot!("Statics", mb.links_static());
    let storage = khal::BufferUsages::STORAGE | khal::BufferUsages::COPY_SRC;
    let mut acc = gpu.init_buffer(&snapshot!("Accelerations", mb.gen_accelerations()), storage)?;
    let mut dofs = gpu.init_buffer(&snapshot!("Dofs", mb.dof_state()), storage)?;
    let mut ws = gpu.init_buffer(&snapshot!("Workspace", mb.links_workspace()), storage)?;
    let mut poses = gpu.init_buffer(&snapshot!("Poses", state.body_poses()), storage)?;
    write("BatchIds", bytemuck::cast_slice(&ids))?;
    write("Dt", bytemuck::bytes_of(&dt))?;
    let dt = gpu.init_buffer(&[dt], khal::BufferUsages::UNIFORM)?;
    let b = state.batch_indices().buffer();
    let info = &info_buf;
    let stat = mb.links_static().buffer();
    let mut model = if dynamics {
        let jac = gpu.init_buffer(&snapshot!("Jacobians", mb.body_jacobians()), storage)?;
        let mat = gpu.init_buffer(&snapshot!("Matrices", mb.mass_matrices()), storage)?;
        let zeros = vec![0u32; (ids[0].dof_batch_capacity * ids[0].num_batches) as usize];
        write("Pivots", bytemuck::cast_slice(&zeros))?;
        let piv = gpu.init_buffer(&zeros, storage)?;
        write(
            "Wrenches",
            bytemuck::cast_slice(&vec![
                0f32;
                (ids[0].links_batch_capacity * ids[0].num_batches * 6)
                    as usize
            ]),
        )?;
        snapshot!("Gravity", state.gravity());
        let scratch = gpu.uninit_buffer::<f32>(
            (ids[0].coriolis_batch_capacity * ids[0].num_batches * 4).max(1) as usize,
            storage,
        )?;
        Some((
            GpuMbComputeDynamicsPre::from_dir(gpu, &SPIRV_DIR)?,
            GpuMbGravityAndLu::from_dir(gpu, &SPIRV_DIR)?,
            jac,
            mat,
            piv,
            scratch,
        ))
    } else {
        None
    };
    let mut joint = if joints {
        Some(JointReference::new(gpu, state, ids[0], directory, &mut sizes).await?)
    } else {
        None
    };
    if stages == Stages::Contacts
        && let Some(joint) = &mut joint
    {
        joint
            .with_contacts(gpu, state, directory, &mut sizes)
            .await?;
    }
    let mut encoder = gpu.begin_encoding();
    {
        let mut pass = encoder.begin_pass("multibody kinematics reference", None);
        for _ in 0..iterations {
            if let Some((pre, solve, jac, mat, piv, scratch)) = &mut model {
                pre.call(
                    &mut pass,
                    khal::backend::DispatchGrid::Grid([
                        count.div_ceil(64 / ids[0].mb_pack_lanes),
                        1,
                        1,
                    ]),
                    info,
                    stat,
                    &mut ws,
                    &mut poses,
                    jac,
                    mat,
                    scratch,
                    &dofs,
                    &dt,
                    b,
                )?;
                solve.call(
                    &mut pass,
                    khal::backend::DispatchGrid::Grid([
                        ids[0].multibodies_len,
                        ids[0].num_batches,
                        1,
                    ]),
                    info,
                    stat,
                    &mut ws,
                    jac,
                    &mut acc,
                    mat,
                    piv,
                    &dofs,
                    state.gravity().buffer(),
                    b,
                    &dt,
                )?;
            }
            vel.call(
                &mut pass,
                [groups * 64, 1, 1],
                info,
                &mut dofs,
                &acc,
                &dt,
                b,
            )?;
            if let (Some(joint), Some((_, _, jac, mat, piv, _))) = (&mut joint, &model) {
                joint.prepare(&mut pass, state, info, &ws, &dofs, mat, piv, jac)?;
                joint.solve(&mut pass, state, info, &mut dofs, true)?;
            }
            pos.call(
                &mut pass,
                [groups * 64, 1, 1],
                info,
                stat,
                &mut ws,
                &dofs,
                &dt,
                b,
            )?;
            if let Some(joint) = &mut joint {
                joint.solve(&mut pass, state, info, &mut dofs, false)?;
            }
            fk.call(
                &mut pass,
                [groups * 64, 1, 1],
                info,
                stat,
                &mut ws,
                &mut poses,
                &dofs,
                b,
            )?;
        }
    }
    gpu.submit(encoder)?;
    macro_rules! result {
        ($name:literal, $buffer:expr) => {
            fs::write(
                directory.join(concat!($name, ".expected.bin")),
                bytemuck::cast_slice(&gpu.slow_read_vec(&$buffer).await?),
            )?;
        };
    }
    result!("Dofs", dofs);
    result!("Workspace", ws);
    result!("Poses", poses);
    if let Some(joint) = &joint {
        joint.save(gpu, directory).await?;
    }
    if let Some((_, _, jac, mat, piv, _)) = model {
        result!("Jacobians", jac);
        result!("Matrices", mat);
        result!("Pivots", piv);
        result!("Accelerations", acc);
    }
    fs::write(
        directory.join("case.json"),
        serde_json::to_vec_pretty(&json!({
            "name":"webgpu_capture", "count":count, "groups":groups,
            "iterations":iterations, "buffer_words":sizes, "reference":"rust-gpu/webgpu",
            "dynamics":dynamics, "joints":joints,"contacts":stages==Stages::Contacts,"friction_in_bias":false, "batches":ids[0].num_batches,"pgs":joint.as_ref().map_or(0,JointReference::pgs),
            "max_ndofs":ids[0].mb_max_ndofs,"pack_lanes":ids[0].mb_pack_lanes
        }))?,
    )?;
    Ok(())
}
