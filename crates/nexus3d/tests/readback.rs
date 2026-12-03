//! Reads multibody state back on the WebGPU backend, which validates buffer usages (native
//! Metal does not). A readback from a buffer without `COPY_SRC` panics with a wgpu error.
//! Needs a GPU: `cargo test -p nexus3d --release --features rbd,mpm --test readback -- --ignored`.

use khal::backend::{Backend, GpuBackend, WebGpu};
use nexus3d::prelude::{NexusCapacities, NexusPipeline, NexusState, RbdCoupling};
use rapier3d::prelude::{ColliderBuilder, RevoluteJointBuilder, RigidBodyBuilder, Vec3};

const NUM_LINKS: usize = 4;

#[test]
#[ignore = "needs a GPU"]
fn multibody_state_reads_back_on_webgpu() {
    pollster::block_on(async {
        let backend = GpuBackend::WebGpu(WebGpu::default().await.unwrap());
        let mut state = NexusState::new(NexusCapacities::default());
        state.insert_rigid_body(
            RigidBodyBuilder::fixed().build(),
            ColliderBuilder::cuboid(40.0, 1.0, 40.0).build(),
            RbdCoupling::None,
        );
        let half = 0.4f32;
        let mut links = Vec::new();
        for l in 0..NUM_LINKS {
            let handle = state.insert_rigid_body(
                RigidBodyBuilder::dynamic()
                    .translation(Vec3::new(0.0, 8.0 - l as f32 * 2.0 * half, 0.0))
                    .build(),
                ColliderBuilder::cuboid(half, half, half).build(),
                RbdCoupling::None,
            );
            if let Some(&parent) = links.last() {
                let joint = RevoluteJointBuilder::new(Vec3::Z)
                    .local_anchor1(Vec3::new(0.0, -half, 0.0))
                    .local_anchor2(Vec3::new(0.0, half, 0.0));
                state.insert_multibody_joint(parent, handle, joint);
            }
            links.push(handle);
        }

        let mut pipeline = NexusPipeline::default();
        state.finalize(&backend).await.unwrap();
        for _ in 0..3 {
            pipeline.simulate(&backend, &mut state, None).await.unwrap();
        }

        // `dof_state`: the generalized velocities.
        let vels = state
            .multibody_joint_velocities(&backend, 0, links[0])
            .await
            .unwrap();
        // A free root (6 DoFs) and one revolute DoF per joint.
        assert_eq!(vels.len(), 6 + NUM_LINKS - 1);

        // `links_static` and `dof_state`, read by the env-reset snapshot.
        let rbd = state.rbd.as_mut().unwrap();
        let _ = rbd.snapshot(&backend).await;

        // `multibody_info`, reallocated when joint friction reserves constraint slots.
        let ndofs = (rbd.multibodies().dofs_per_batch() * rbd.multibodies().num_batches()) as usize;
        rbd.set_dof_frictionloss(&backend, &vec![0.1; ndofs]);
        let (layout, _) = rbd.multibodies().debug_cons_layout(&backend).await;
        assert!(!layout.is_empty());
    });
}

/// Exercises real motor/contact rows as well as both reallocation paths.
#[test]
#[ignore = "needs a GPU"]
fn multibody_debug_buffers_read_back_before_and_after_growth() {
    use nexus3d::rbd::dynamics::GpuMultibodySet;
    use nexus3d::rbd::shaders::dynamics::{MultibodyInfo, MultibodyJointConstraint};

    async fn read_debug(backend: &GpuBackend, mb: &GpuMultibodySet, active: bool) {
        let joints: Vec<MultibodyJointConstraint> = backend
            .slow_read_vec(mb.joint_constraints().buffer())
            .await
            .unwrap();
        let columns: Vec<f32> = backend
            .slow_read_vec(mb.contact_jac_cols().buffer())
            .await
            .unwrap();
        assert_eq!(
            joints.len(),
            (mb.joint_constraints_per_batch() * mb.num_batches()) as usize
        );
        assert_eq!(
            columns.len(),
            (2 * mb.contact_constraints_capacity() * mb.dofs_per_batch()) as usize
        );
        assert!(columns.iter().all(|v| v.is_finite()));
        if active {
            let infos: Vec<MultibodyInfo> = backend
                .slow_read_vec(mb.multibody_info().buffer())
                .await
                .unwrap();
            let motor_rows = joints.iter().filter(|row| row.kind == 2).count();
            assert_eq!(motor_rows, NUM_LINKS - 1);
            let contact_rows: u32 = infos.iter().map(|info| info.contact_constraint_count).sum();
            assert!(contact_rows > 0);
            for info in infos.iter().filter(|info| info.num_links > 0) {
                assert!(info.first_constraint + info.max_constraints <= joints.len() as u32);
                assert!(
                    info.contact_constraint_start + info.contact_constraint_count
                        <= mb.contact_constraints_capacity()
                );
            }
            assert!(joints.iter().all(|row| row.impulse.is_finite()));
            assert!(columns.iter().any(|v| *v != 0.0));
        }
    }

    pollster::block_on(async {
        let backend = GpuBackend::WebGpu(WebGpu::default().await.unwrap());
        let mut state = NexusState::new(
            NexusCapacities::default()
                .rbd_bodies(16)
                .rbd_collisions(64)
                .rbd_mb_contact_constraints(1),
        );
        state.insert_rigid_body(
            RigidBodyBuilder::fixed().build(),
            ColliderBuilder::cuboid(40.0, 1.0, 40.0).build(),
            RbdCoupling::None,
        );
        let half = 0.4;
        let mut links = Vec::new();
        for l in 0..NUM_LINKS {
            let handle = state.insert_rigid_body(
                RigidBodyBuilder::dynamic()
                    .translation(Vec3::new(l as f32 * 2.0 * half, 1.0 + half - 0.001, 0.0))
                    .build(),
                ColliderBuilder::cuboid(half, half, half).build(),
                RbdCoupling::None,
            );
            if let Some(&parent) = links.last() {
                state.insert_multibody_joint(
                    parent,
                    handle,
                    RevoluteJointBuilder::new(Vec3::Z)
                        .local_anchor1(Vec3::new(half, 0.0, 0.0))
                        .local_anchor2(Vec3::new(-half, 0.0, 0.0))
                        .motor_position(0.0, 10.0, 1.0),
                );
            }
            links.push(handle);
        }
        state.finalize(&backend).await.unwrap();
        let mb = state.rbd.as_ref().unwrap().multibodies();
        let initial_contacts = mb.contact_constraints_capacity();
        let initial_joints = mb.joint_constraints_per_batch();
        read_debug(&backend, mb, false).await;

        let mut pipeline = NexusPipeline::default();
        // Readbacks complete each step, allowing the asynchronous capacity feedback
        // to be consumed on the next step. Keep running once after reallocation so
        // the newly allocated buffers contain active rows again.
        for _ in 0..8 {
            pipeline.simulate(&backend, &mut state, None).await.unwrap();
            let before = state.read_rigid_body_poses(&backend).await;
            let velocities_before = state.read_rigid_body_velocities(&backend).await;
            assert!(!before.is_empty());
            assert_eq!(before.len(), velocities_before.len());
            read_debug(&backend, state.rbd.as_ref().unwrap().multibodies(), false).await;
            let after = state.read_rigid_body_poses(&backend).await;
            assert_eq!(before, after, "diagnostic reads must not mutate body poses");
            assert_eq!(
                velocities_before,
                state.read_rigid_body_velocities(&backend).await,
                "diagnostic reads must not mutate body velocities"
            );
        }
        let rbd = state.rbd.as_mut().unwrap();
        assert!(rbd.multibodies().contact_constraints_capacity() > initial_contacts);
        read_debug(&backend, rbd.multibodies(), true).await;
        let ndofs = (rbd.multibodies().dofs_per_batch() * rbd.multibodies().num_batches()) as usize;
        rbd.set_dof_frictionloss(&backend, &vec![0.1; ndofs]);
        assert!(rbd.multibodies().joint_constraints_per_batch() > initial_joints);
        read_debug(&backend, rbd.multibodies(), false).await;
        pipeline.simulate(&backend, &mut state, None).await.unwrap();
        read_debug(&backend, state.rbd.as_ref().unwrap().multibodies(), true).await;
    });
}
