//! Initialization of [`RbdState`] from CPU-side Rapier data structures.

use crate::broad_phase::{FIXED_BODY_KEY, LbvhState, PfmSortState};
use crate::dynamics::GpuImpulseJointSet;
#[cfg(feature = "dim3")]
use crate::dynamics::GpuMultibodySet;
use crate::math::{Pose, Vector};
use crate::queries::GpuColliderMaterial;
use crate::shaders::broad_phase::ContactPlan;
use crate::shaders::dynamics::{
    LocalMassProperties as GpuLocalMassProperties, RbdSimParams, Velocity as GpuVelocity,
    WorldMassProperties as GpuWorldMassProperties,
};
use crate::shaders::utils::BatchIndices;
use crate::utils::PrefixSumWorkspace;

use super::rbd_state::*;
use crate::dynamics::HubState;
use khal::BufferUsages;
use khal::backend::{GpuBackend, GpuReadback};
use vortx::tensor::Tensor;
use {
    crate::math::Point,
    crate::rapier::dynamics::{ImpulseJointSet, MultibodyJointSet, RigidBodySet},
    crate::rapier::geometry::ColliderSet,
    crate::shapes::ShapeBuffers,
    crate::shapes::shape_from_parry,
    std::collections::HashMap,
};

impl RbdState {
    /// Creates a new GPU physics state from per-environment Rapier data structures.
    ///
    /// Environments with fewer colliders/joints are padded with dummy fixed bodies.
    /// Multiple colliders may share one body; body and collider indices are distinct.
    pub fn from_rapier(
        backend: &GpuBackend,
        environments: &[(
            &RigidBodySet,
            &ColliderSet,
            &ImpulseJointSet,
            &MultibodyJointSet,
            &RbdSimParams,
        )],
        capacities: RbdCapacities,
    ) -> Self {
        let num_batches = environments.len() as u32;

        // Equal-topology invariant: every environment must share the same
        // collider count, joint count, multibody count and solver-iteration
        // count. Only collider shapes and dynamic state may differ. This lets
        // the per-batch topology counts collapse to scalar uniforms instead of
        // padded per-batch storage arrays.
        if let Some(((b0, c0, ij0, mj0, sp0), rest)) = environments.split_first() {
            for (i, (b, c, ij, mj, sp)) in rest.iter().enumerate() {
                let env = i + 1;
                assert_eq!(
                    c.len(),
                    c0.len(),
                    "batched rbd requires the same collider count in every environment \
                     (env 0 has {}, env {env} has {})",
                    c0.len(),
                    c.len()
                );
                assert_eq!(
                    b.len(),
                    b0.len(),
                    "batched rbd requires the same rigid-body count in every environment \
                     (env 0 has {}, env {env} has {})",
                    b0.len(),
                    b.len()
                );
                assert_eq!(
                    ij.len(),
                    ij0.len(),
                    "batched rbd requires the same impulse-joint count in every environment \
                     (env 0 has {}, env {env} has {})",
                    ij0.len(),
                    ij.len()
                );
                assert_eq!(
                    mj.multibodies().count(),
                    mj0.multibodies().count(),
                    "batched rbd requires the same multibody count in every environment"
                );
                assert_eq!(
                    sp.num_solver_iterations, sp0.num_solver_iterations,
                    "batched rbd requires the same solver-iteration count in every environment \
                     (env 0 has {}, env {env} has {})",
                    sp0.num_solver_iterations, sp.num_solver_iterations
                );
                assert!(
                    sp == sp0,
                    "batched rbd requires identical simulation parameters in every \
                     environment (env {env} differs from env 0)"
                );
            }
        }

        // Equal across all environments by the invariant above, so the
        // first environment's collider count is the per-batch count and there
        // is no padding.
        let num_colliders = environments
            .first()
            .map(|(_, c, _, _, _)| c.len())
            .unwrap_or(0);
        // Body slots are independent of colliders: every collider-parented body,
        // every parentless collider's synthetic body, AND every multibody link
        // (even collider-less ones — visual-only links, spacers) gets a slot, so
        // rapier-style collider-less bodies need no placeholder collider. Bodies
        // and colliders still share one per-batch stride; size it to fit whichever
        // is larger. Equal topology across batches → env 0's counts are the
        // per-batch counts.
        let num_bodies_capacity = environments
            .first()
            .map(|(_bodies, colliders, _imp, mbj, _sp)| {
                let _ = &mbj;
                let mut parents = std::collections::HashSet::new();
                let mut parentless = 0usize;
                for (_, co) in colliders.iter() {
                    match co.parent() {
                        Some(h) => {
                            parents.insert(h);
                        }
                        None => parentless += 1,
                    }
                }
                #[cfg(feature = "dim3")]
                for mb in mbj.multibodies() {
                    for link in mb.links() {
                        parents.insert(link.rigid_body_handle());
                    }
                }
                parents.len() + parentless
            })
            .unwrap_or(0);
        let max_colliders = num_colliders.max(num_bodies_capacity);

        let mut all_poses = Vec::new();
        let mut all_vels = Vec::new();
        let mut all_local_mprops = Vec::new();
        let mut all_mprops = Vec::new();
        let mut all_shapes = Vec::new();
        let mut all_collision_groups: Vec<crate::rapier::geometry::InteractionGroups> = Vec::new();
        let mut all_collider_materials: Vec<GpuColliderMaterial> = Vec::new();
        let mut all_collider_local_poses: Vec<Pose> = Vec::new();
        // Per-collider map to the owning rigid body's slot (env-local index).
        // Bodies and colliders share the `max_colliders` per-batch stride but
        // form distinct index spaces — a body may own several colliders.
        let mut all_collider_parent: Vec<u32> = Vec::new();
        let mut all_pair_filter: Vec<[u32; 2]> = Vec::new();
        // Per-environment count of *active* rigid bodies (distinct collider
        // parents + one synthetic body per parentless collider). Used to assert
        // the equal-topology invariant and to set `BatchIndices::bodies_len`.
        let mut all_env_body_counts: Vec<usize> = Vec::new();
        let mut shape_buffers = ShapeBuffers::default();
        // A `SharedShape` cloned across envs (e.g. shared terrain) is
        // serialized into `shape_buffers` once, keyed by its parry data
        // pointer, and every clone reuses the resulting `Shape` descriptor.
        let mut trimesh_cache: HashMap<usize, crate::shaders::shapes::Shape> = HashMap::new();
        let mut joint_envs: Vec<(
            &ImpulseJointSet,
            HashMap<crate::rapier::dynamics::RigidBodyHandle, u32>,
        )> = Vec::new();

        // Simulation parameters are global: every batch shares one struct,
        // bound as a uniform. Identical across environments by the invariant
        // asserted above, so the first environment's is authoritative.
        let sim_params = environments
            .first()
            .map(|(_, _, _, _, sp)| {
                let mut sp = **sp;
                sp.dt /= sp.num_solver_iterations as f32;
                sp
            })
            .unwrap_or_else(|| {
                let mut sp = RbdSimParams::default();
                sp.dt /= sp.num_solver_iterations as f32;
                sp
            });
        // Unchanged by the dt division above, so this is every environment's
        // solver-iteration count (and 4, the default, when there are none).
        let num_solver_iterations = sim_params.num_solver_iterations;
        // Pick representative dt (outer dt, not the per-substep one) from any batch.
        #[cfg(feature = "dim3")]
        let multibody_dt = environments
            .first()
            .map(|(_, _, _, _, sp)| sp.dt)
            .unwrap_or(1.0 / 60.0);

        // Dummy data for padding shorter environments.
        let dummy_pose = Pose::default();
        let dummy_local_mprops = GpuLocalMassProperties::default();
        let dummy_mprops = GpuWorldMassProperties::default();

        #[cfg(feature = "dim3")]
        let mut multibody_envs: Vec<(
            &MultibodyJointSet,
            HashMap<crate::rapier::dynamics::RigidBodyHandle, u32>,
            &RigidBodySet,
        )> = Vec::new();

        #[cfg_attr(not(feature = "dim3"), allow(unused_variables))]
        for (bodies, colliders, impulse_joints, multibody_joints, _sim_params) in environments {
            let env_collider_count = colliders.len();
            // `body_ids` maps a rigid-body handle to its env-local body slot.
            // A body slot is allocated the first time one of the body's
            // colliders is visited (so multi-collider bodies get one slot).
            let mut body_ids = HashMap::new();
            // Body-indexed data is appended in body-slot order; the first
            // `env_body_idx` entries of this env's body region are real bodies.
            let mut env_body_idx = 0u32;

            // Helper: compute a body's (local, world) mass properties. The world
            // mass properties aggregate ALL of the body's colliders because
            // rapier's `RigidBody::mass_properties()` already does so (the host
            // calls `recompute_mass_properties_from_colliders` beforehand).
            // Non-dynamic / parentless bodies get a zero (static) mass.
            let make_body_mprops =
                |body_pose: &Pose, dynamic_body: Option<&crate::rapier::dynamics::RigidBody>| {
                    if let Some(b) = dynamic_body {
                        let m = b.mass_properties();
                        let local = local_mprops_from_rapier(&m.local_mprops);
                        let world = world_mprops_from_local(body_pose, &local);
                        (local, world)
                    } else {
                        let mut local = GpuLocalMassProperties::default();
                        let mut world = GpuWorldMassProperties {
                            com: body_pose.translation,
                            ..Default::default()
                        };
                        local.inv_mass = Vector::ZERO;
                        world.inv_mass = Vector::ZERO;
                        #[cfg(feature = "dim3")]
                        {
                            local.inv_principal_inertia = glamx::Vec3::ZERO;
                            world.inv_inertia = glamx::Mat4::ZERO;
                        }
                        #[cfg(feature = "dim2")]
                        {
                            local.inv_inertia = 0.0;
                            world.inv_inertia = 0.0;
                        }
                        (local, world)
                    }
                };

            // Handle bodies whose multibody disables self-contacts.
            #[cfg(feature = "dim3")]
            let no_self_collide: HashMap<
                crate::rapier::dynamics::RigidBodyHandle,
                u32,
            > = {
                let mut map = HashMap::new();
                for (mb_ord, mb) in multibody_joints.multibodies().enumerate() {
                    if !mb.self_contacts_enabled() {
                        for link in mb.links() {
                            map.insert(link.rigid_body_handle(), mb_ord as u32 + 1);
                        }
                    }
                }
                map
            };

            for (_, co) in colliders.iter() {
                // Resolve (allocating if needed) the parent body's env-local slot.
                //
                // Mirror rapier: bodies hold a world-origin pose, colliders hold
                // their local offset and a world pose `body * local`. Joint /
                // solver / integrator / mprops_update / multibody-FK consume
                // `body_poses`. Broad-phase, narrow-phase and contact-to-constraint
                // consume `collider_world_poses`, which the
                // `gpu_sync_collider_poses` kernel keeps in sync each step.
                // Parentless colliders become an implicit fixed body anchored at
                // the world origin: the body pose is IDENTITY and the collider's
                // world transform is folded into its body-local offset.
                let (body_local, collider_local_pose) = match co.parent() {
                    Some(h) => {
                        let collider_local_pose =
                            co.position_wrt_parent().copied().unwrap_or(Pose::IDENTITY);
                        let body_local = *body_ids.entry(h).or_insert_with(|| {
                            let idx = env_body_idx;
                            env_body_idx += 1;
                            let b = &bodies[h];
                            let body_pose = *b.position();
                            let (local_mprops, mprops) =
                                make_body_mprops(&body_pose, b.is_dynamic().then_some(b));
                            all_poses.push(body_pose);
                            all_vels.push(GpuVelocity::new(b.linvel(), b.angvel()));
                            all_local_mprops.push(local_mprops);
                            all_mprops.push(mprops);
                            idx
                        });
                        (body_local, collider_local_pose)
                    }
                    None => {
                        let idx = env_body_idx;
                        env_body_idx += 1;
                        let body_pose = Pose::IDENTITY;
                        let (local_mprops, mprops) = make_body_mprops(&body_pose, None);
                        all_poses.push(body_pose);
                        all_vels.push(GpuVelocity::default());
                        all_local_mprops.push(local_mprops);
                        all_mprops.push(mprops);
                        (idx, *co.position())
                    }
                };

                let gpu_shape = match co.shape().as_typed_shape() {
                    crate::parry::shape::TypedShape::TriMesh(tm) => {
                        let key = tm as *const _ as *const u8 as usize;
                        match trimesh_cache.get(&key) {
                            Some(&s) => s,
                            None => {
                                let s = shape_from_parry(co.shape(), &mut shape_buffers)
                                    .expect("Unsupported shape");
                                trimesh_cache.insert(key, s);
                                s
                            }
                        }
                    }
                    _ => {
                        shape_from_parry(co.shape(), &mut shape_buffers).expect("Unsupported shape")
                    }
                };
                all_shapes.push(gpu_shape);
                all_collider_local_poses.push(collider_local_pose);
                all_collision_groups.push(co.collision_groups());
                all_collider_materials.push(collider_material_from_rapier(co));
                // Env-local body slot; the kernels apply the per-batch stride.
                all_collider_parent.push(body_local);

                // Broad-phase pair-filter key.
                #[cfg(feature = "dim3")]
                let mb_key = co
                    .parent()
                    .and_then(|h| no_self_collide.get(&h).copied())
                    .unwrap_or(0);
                #[cfg(feature = "dim2")]
                let mb_key = 0u32;
                // Use the body type, not inverse mass: kinematic bodies and
                // dynamic multibody links also have zero shared inverse mass.
                let fixed = co.parent().is_none_or(|h| bodies[h].is_fixed());
                let body_key = if fixed { FIXED_BODY_KEY } else { body_local };
                all_pair_filter.push([body_key, mb_key]);
            }

            // Give every multibody link a body slot too, even collider-less ones
            // (rapier's bodies exist independently of colliders). Without this a
            // collider-less link's FK pose would fall back to slot 0. Slots are
            // appended after the collider-parented bodies, in multibody-link
            // order; `state.rs`'s `rbd2gpu` rebuild mirrors this exact order.
            #[cfg(feature = "dim3")]
            for mb in multibody_joints.multibodies() {
                for link in mb.links() {
                    let h = link.rigid_body_handle();
                    body_ids.entry(h).or_insert_with(|| {
                        let idx = env_body_idx;
                        env_body_idx += 1;
                        let b = &bodies[h];
                        let body_pose = *b.position();
                        let (local_mprops, mprops) =
                            make_body_mprops(&body_pose, b.is_dynamic().then_some(b));
                        all_poses.push(body_pose);
                        all_vels.push(GpuVelocity::new(b.linvel(), b.angvel()));
                        all_local_mprops.push(local_mprops);
                        all_mprops.push(mprops);
                        idx
                    });
                }
            }

            let env_body_count = env_body_idx as usize;
            all_env_body_counts.push(env_body_count);

            // Pad colliders to `max_colliders` with dummy colliders that never
            // collide (zero membership AND zero filter).
            let dummy_shape = all_shapes.last().copied().unwrap_or_default();
            for _ in env_collider_count..max_colliders {
                all_collider_local_poses.push(Pose::IDENTITY);
                all_shapes.push(dummy_shape);
                all_collision_groups.push(crate::rapier::geometry::InteractionGroups::new(
                    crate::rapier::geometry::Group::NONE,
                    crate::rapier::geometry::Group::NONE,
                    crate::rapier::geometry::InteractionTestMode::And,
                ));
                all_collider_materials.push(GpuColliderMaterial::default());
                all_collider_parent.push(0);
                all_pair_filter.push([u32::MAX, 0]);
            }

            // Pad bodies to the shared per-batch stride (`max_colliders` =
            // `max(num_colliders, num_bodies)`) with dummy fixed bodies.
            for _ in env_body_count..max_colliders {
                all_poses.push(dummy_pose);
                all_vels.push(GpuVelocity::default());
                all_local_mprops.push(dummy_local_mprops);
                all_mprops.push(dummy_mprops);
            }

            #[cfg(feature = "dim3")]
            multibody_envs.push((multibody_joints, body_ids.clone(), bodies));
            joint_envs.push((impulse_joints, body_ids));
        }

        // Equal-topology invariant also covers the body count: every batch must
        // expose the same number of rigid bodies in the same slot order.
        let num_bodies = all_env_body_counts.first().copied().unwrap_or(0);
        for (env, count) in all_env_body_counts.iter().enumerate() {
            assert_eq!(
                *count, num_bodies,
                "batched rbd requires the same rigid-body count in every environment \
                 (env {env} has {count}, env 0 has {num_bodies})"
            );
        }

        // NOTE: GPU doesn't like empty storage buffer bindings so add dummy data
        //       instead of leaving them empty (which is fine considering they are
        //       not referenced by any collider).
        if shape_buffers.vertices.is_empty() {
            shape_buffers.vertices.push(Point::ZERO.into());
        }
        if shape_buffers.indices.is_empty() {
            shape_buffers.indices.extend_from_slice(&[0; 3]);
        }

        let vertex_buffers = Tensor::vector(
            backend,
            &shape_buffers.vertices,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        )
        .unwrap();
        let index_buffers = Tensor::vector(
            backend,
            &shape_buffers.indices,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        )
        .unwrap();

        let joint_env_refs: Vec<(
            &ImpulseJointSet,
            &HashMap<crate::rapier::dynamics::RigidBodyHandle, u32>,
        )> = joint_envs
            .iter()
            .map(|(joints, body_ids)| (*joints, body_ids))
            .collect();

        // Per-environment "graph group" table: each body local id maps to either
        // its own id (free body) or a shared multibody-group id. Bodies in the
        // same multibody collapse to a single node for impulse-joint coloring,
        // matching rapier's rule.
        //
        // We also build `is_mb_body[env][body_local]` — true iff the body is
        // part of some multibody. The regular `GpuImpulseJointSet` skips any
        // joint touching such a body; those joints are routed to
        // `GpuMultibodySet::set_impulse_joints` instead so they go through
        // the generic `M⁻¹·Jᵀ` solver path.
        #[cfg(feature = "dim3")]
        let (multibody_groups, is_mb_body): (Vec<Vec<u32>>, Vec<Vec<bool>>) = {
            let mut all_groups: Vec<Vec<u32>> = Vec::with_capacity(num_batches as usize);
            let mut all_is_mb: Vec<Vec<bool>> = Vec::with_capacity(num_batches as usize);
            for (env_idx, (mb_set, body_ids, _)) in multibody_envs.iter().enumerate() {
                let _ = env_idx;
                let max_id = body_ids.values().copied().max().unwrap_or_default();
                let mut group: Vec<u32> = (0..=max_id).collect();
                let mut is_mb: Vec<bool> = vec![false; (max_id + 1) as usize];
                for (g, mb) in (max_id + 1..).zip(mb_set.multibodies()) {
                    for link in mb.links() {
                        if let Some(&id) = body_ids.get(&link.rigid_body_handle()) {
                            group[id as usize] = g;
                            is_mb[id as usize] = true;
                        }
                    }
                }
                all_groups.push(group);
                all_is_mb.push(is_mb);
            }
            (all_groups, all_is_mb)
        };
        #[cfg(not(feature = "dim3"))]
        let (multibody_groups, is_mb_body): (Vec<Vec<u32>>, Vec<Vec<bool>>) =
            (Vec::new(), Vec::new());

        let joints = GpuImpulseJointSet::from_rapier_filtered(
            backend,
            &joint_env_refs,
            &multibody_groups,
            &is_mb_body,
        );

        // Convert multibodies (3D only).
        #[cfg(feature = "dim3")]
        let mut multibodies = {
            let mb_refs: Vec<(
                &MultibodyJointSet,
                &HashMap<crate::rapier::dynamics::RigidBodyHandle, u32>,
                &RigidBodySet,
            )> = multibody_envs
                .iter()
                .map(|(mb, ids, bodies)| (*mb, ids, *bodies))
                .collect();
            let mut mb = GpuMultibodySet::from_rapier(
                backend,
                &mb_refs,
                max_colliders as u32,
                capacities.mb_contact_constraints_capacity,
            );
            // `set_visible_dt` divides by the substep count, so that has to be
            // in place first or the multibody integrates at the wrong rate.
            mb.set_num_solver_iterations(num_solver_iterations);
            mb.set_num_internal_pgs_iterations(sim_params.num_internal_pgs_iterations);
            mb.set_visible_dt(backend, multibody_dt);
            // Soft contact coefficients (rapier TGS-soft) from the substep sim
            // params, so multibody-vs-floor contacts use the same soft ERP + CFM
            // as the free-body path (and as rapier) instead of a rigid `1/dt`.
            mb.set_constraint_softness(backend, &sim_params);

            // Route MB-touching impulse joints (those skipped by the
            // regular `GpuImpulseJointSet`) to the multibody generic
            // constraint path.
            let imp_refs: Vec<(
                &crate::rapier::dynamics::ImpulseJointSet,
                &MultibodyJointSet,
                &HashMap<crate::rapier::dynamics::RigidBodyHandle, u32>,
                &RigidBodySet,
            )> = joint_envs
                .iter()
                .zip(multibody_envs.iter())
                .map(|((imp, body_ids), (mb_set, _, bodies))| (*imp, *mb_set, body_ids, *bodies))
                .collect();
            mb.set_impulse_joints(backend, &imp_refs);
            mb
        };

        // Mark multibody-controlled bodies as kinematic (inv_mass = 0) in the shared
        // body buffers so the rigid-body pipeline leaves them alone. The multibody
        // solver owns their masses internally.
        #[cfg(feature = "dim3")]
        {
            for (batch_idx, (mb_set, body_ids, _)) in multibody_envs.iter().enumerate() {
                let batch_offset = batch_idx * max_colliders;
                for mb in mb_set.multibodies() {
                    for link in mb.links() {
                        if let Some(&rb_local_id) = body_ids.get(&link.rigid_body_handle()) {
                            let global = batch_offset + rb_local_id as usize;
                            all_local_mprops[global].inv_mass = Vector::ZERO;
                            all_local_mprops[global].inv_principal_inertia = glamx::Vec3::ZERO;
                            // Multibody links must have a zero local COM in the
                            // shared body buffer: the multibody substep writes
                            // body-origin poses to `solver_body_poses`, and we
                            // need `init_solver_bodies` / `finalize` (which
                            // shift by ±local_com) to be no-ops here so the
                            // multibody apply_substep can treat solver poses
                            // as body-origin poses.
                            all_local_mprops[global].com = Vector::ZERO;
                            all_mprops[global].inv_mass = Vector::ZERO;
                            all_mprops[global].inv_inertia = glamx::Mat4::ZERO;
                        }
                    }
                }
            }
        }

        let rb_contacts_inert = all_env_body_counts
            .iter()
            .enumerate()
            .all(|(batch, &count)| {
                let start = batch * max_colliders;
                all_local_mprops[start..start + count]
                    .iter()
                    .all(|m| m.inv_mass == Vector::ZERO)
            });

        // Build the per-body "graph group" lookup. Free bodies map to themselves
        // (one body = one graph node). Bodies belonging to a multibody all map
        // to a single shared group id (= the body id of the multibody's root
        // link). Coloring kernels read `body_group[body_id]` instead of `body_id`
        // when computing constraint adjacency, so contacts touching different
        // bodies of the same multibody correctly conflict and never share a
        // color.
        // `body_group` stores global group ids (indexed by global body id):
        // free bodies map to themselves, every link of a multibody maps to the
        // multibody root's global body id. Built with LOCAL values batch-major
        // here; globalized and interleaved with the other per-body vecs below.
        let mut all_body_group: Vec<u32> = Vec::with_capacity(max_colliders * num_batches as usize);
        for _batch_idx in 0..num_batches as usize {
            for b in 0..max_colliders {
                all_body_group.push(b as u32);
            }
        }
        #[cfg(feature = "dim3")]
        for (batch_idx, (mb_set, body_ids, _)) in multibody_envs.iter().enumerate() {
            let base = batch_idx * max_colliders;
            for mb in mb_set.multibodies() {
                let group_local = mb
                    .links()
                    .next()
                    .and_then(|root| body_ids.get(&root.rigid_body_handle()).copied());
                let Some(group_local) = group_local else {
                    continue;
                };
                for link in mb.links() {
                    if let Some(&local) = body_ids.get(&link.rigid_body_handle()) {
                        all_body_group[base + local as usize] = group_local;
                    }
                }
            }
        }

        // Per-body multibody-link flag (batch-major here, interleaved below).
        #[cfg_attr(not(feature = "dim3"), allow(unused_mut))]
        let mut all_body_is_mb: Vec<u32> = vec![0; max_colliders * num_batches as usize];
        #[cfg(feature = "dim3")]
        for (batch_idx, (mb_set, body_ids, _)) in multibody_envs.iter().enumerate() {
            let base = batch_idx * max_colliders;
            for mb in mb_set.multibodies() {
                for link in mb.links() {
                    if let Some(&local) = body_ids.get(&link.rigid_body_handle()) {
                        all_body_is_mb[base + local as usize] = 1;
                    }
                }
            }
        }

        let num_colliders_per_batch = max_colliders;
        let num_bodies_total = num_colliders_per_batch * num_batches as usize;

        /*
         * Re-layout: the per-body/per-collider buffers are batch-interleaved
         * (global id = local * num_batches + batch), so the batch-major vecs
         * built above are transposed before upload, and buffers holding body
         * ids switch from env-local to global values.
         */
        let nb = num_batches as usize;
        fn interleave_batches<T: Copy>(v: &[T], nb: usize) -> Vec<T> {
            let per_batch = v.len() / nb.max(1);
            let mut out = Vec::with_capacity(v.len());
            for local in 0..per_batch {
                for b in 0..nb {
                    out.push(v[b * per_batch + local]);
                }
            }
            out
        }
        // Env-local body ids → global (interleaved) ids, still batch-major
        // positioned; the position transpose follows.
        for (idx, v) in all_collider_parent.iter_mut().enumerate() {
            let batch = idx / max_colliders;
            *v = *v * nb as u32 + batch as u32;
        }
        for (idx, v) in all_body_group.iter_mut().enumerate() {
            let batch = idx / max_colliders;
            *v = *v * nb as u32 + batch as u32;
        }
        let all_poses = interleave_batches(&all_poses, nb);
        let all_vels = interleave_batches(&all_vels, nb);
        let all_local_mprops = interleave_batches(&all_local_mprops, nb);
        let all_mprops = interleave_batches(&all_mprops, nb);
        let all_shapes = interleave_batches(&all_shapes, nb);
        let all_collider_local_poses = interleave_batches(&all_collider_local_poses, nb);
        let all_collider_parent = interleave_batches(&all_collider_parent, nb);
        let all_collision_groups = interleave_batches(&all_collision_groups, nb);
        let all_pair_filter = interleave_batches(&all_pair_filter, nb);
        let all_collider_materials = interleave_batches(&all_collider_materials, nb);
        let all_body_group = interleave_batches(&all_body_group, nb);
        let body_group = Tensor::vector(backend, &all_body_group, BufferUsages::STORAGE).unwrap();
        let all_body_is_mb = interleave_batches(&all_body_is_mb, nb);
        let body_is_multibody =
            Tensor::vector(backend, &all_body_is_mb, BufferUsages::STORAGE).unwrap();

        // Initial body velocities were accumulated in body-slot order alongside
        // `all_poses`; zero-filling here would silently drop each body's initial
        // linvel/angvel (gravity used to mask the linear part, but e.g. an
        // initial spin was lost entirely).
        debug_assert_eq!(all_vels.len(), num_bodies_total);
        let storage: BufferUsages = BufferUsages::STORAGE | BufferUsages::COPY_SRC;
        let has_composite_shapes = all_shapes.iter().any(|s| s.is_composite());
        let shapes = Tensor::vector(backend, &all_shapes, storage).unwrap();
        let collider_local_poses =
            Tensor::vector(backend, &all_collider_local_poses, storage).unwrap();
        let collider_parent = Tensor::vector(backend, &all_collider_parent, storage).unwrap();
        let collision_groups = Tensor::vector(backend, &all_collision_groups, storage).unwrap();
        let pair_filter = Tensor::vector(backend, &all_pair_filter, storage).unwrap();
        let collider_materials = Tensor::vector(backend, &all_collider_materials, storage).unwrap();

        // The flat pair buffer is shared by every batch: `collisions_capacity`
        // stays a per-batch sizing hint, so the initial total is `× num_batches`
        // (within what the backend can bind).
        let pairs_capacity = capacities
            .collisions_capacity
            .saturating_mul(num_batches)
            .min(max_collision_pairs(backend));
        let collision_pairs = Tensor::vector_uninit(backend, pairs_capacity, storage).unwrap();
        // Single global pair counter.
        let collision_pairs_len = Tensor::vector(
            backend,
            [0u32],
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        )
        .unwrap();
        // Readback: pair count, PFM count, uncolored count (+ the multibody
        // contact-constraint demand on dim3).
        let resize_readback = GpuReadback::new(backend, ResizeFeedback::WORDS).unwrap();
        let collision_pairs_indirect =
            Tensor::scalar_uninit(backend, BufferUsages::STORAGE | BufferUsages::INDIRECT).unwrap();

        // Positional contact slots: pair `t` owns slot `t`, PFM entry `i` owns
        // slot `pairs_total + i`, so the contacts buffer (and every
        // contacts-keyed buffer) is sized `pairs + pfm = 2 ×` the pair capacity.
        let contacts_capacity = pairs_capacity * 2;
        let contacts = Tensor::vector_uninit(backend, contacts_capacity, storage).unwrap();
        #[cfg(feature = "dim3")]
        let mb_contact_index = Tensor::vector_uninit(backend, contacts_capacity, storage).unwrap();
        let contacts_indirect =
            Tensor::scalar_uninit(backend, BufferUsages::STORAGE | BufferUsages::INDIRECT).unwrap();
        let mb_dispatch_indirect =
            Tensor::scalar_uninit(backend, BufferUsages::STORAGE | BufferUsages::INDIRECT).unwrap();
        let pfm_pairs_indirect =
            Tensor::scalar_uninit(backend, BufferUsages::STORAGE | BufferUsages::INDIRECT).unwrap();
        let pfm_pairs = Tensor::vector_uninit(backend, pairs_capacity, storage).unwrap();
        // Single global PFM work-list counter.
        let pfm_pairs_len = Tensor::vector(
            backend,
            [0u32],
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        )
        .unwrap();
        let old_constraints = crate::dynamics::ContactConstraints::new(
            backend,
            contacts_capacity,
            storage,
            &sim_params,
        )
        .unwrap();
        let new_constraints = crate::dynamics::ContactConstraints::new(
            backend,
            contacts_capacity,
            storage,
            &sim_params,
        )
        .unwrap();
        let recycle_states =
            crate::dynamics::ContactRecycleStates::new(backend, contacts_capacity, storage)
                .unwrap();
        let constraints_colors =
            Tensor::vector_uninit(backend, contacts_capacity, storage).unwrap();
        let constraints_pending_colors =
            Tensor::vector_uninit(backend, contacts_capacity, storage).unwrap();
        let old_constraints_colors =
            Tensor::vector(backend, vec![0u32; contacts_capacity as usize], storage).unwrap();
        let colored = Tensor::vector_uninit(backend, contacts_capacity, storage).unwrap();
        let constraints_rands = Tensor::vector_uninit(backend, contacts_capacity, storage).unwrap();
        let max_colors = capacities.minimum_solver_colors(num_colliders as u32, None);
        let color_buckets_stride = max_colors + 3;
        let color_buckets =
            Tensor::vector_uninit(backend, color_buckets_stride * num_batches, storage).unwrap();
        // Clamped per-frame list totals (see `gpu_contact_plan`).
        // Zero-initialized: a resize readback can race the first step.
        // Written as a storage buffer by `gpu_contact_plan`, read as a uniform
        // by every consumer.
        let contact_plan = Tensor::scalar(
            backend,
            ContactPlan::default(),
            storage | BufferUsages::UNIFORM,
        )
        .unwrap();
        let pfm_sort = PfmSortState::new(backend, pairs_capacity);
        let sorted_links = Tensor::vector_uninit(backend, contacts_capacity, storage).unwrap();
        // Zeroed (not uninit): the first frame's warmstart transfer walks the
        // "old" counts before any step has written them; zero counts = empty
        // ranges.
        let old_constraints_counts = Tensor::vector(
            backend,
            vec![0u32; (num_colliders_per_batch as u32 * num_batches) as usize],
            storage,
        )
        .unwrap();
        let new_constraints_counts = Tensor::vector_uninit(
            backend,
            num_colliders_per_batch as u32 * num_batches,
            storage,
        )
        .unwrap();
        let old_body_constraint_ids =
            Tensor::vector_uninit(backend, contacts_capacity * 2, storage).unwrap();
        let new_body_constraint_ids =
            Tensor::vector_uninit(backend, contacts_capacity * 2, storage).unwrap();

        // `COPY_SRC` so the LBVH validation and the debug-renderer can read the tree.
        let lbvh_usages = BufferUsages::STORAGE | BufferUsages::COPY_SRC;

        let contacts_capacity_cpu = contacts_capacity;
        let collision_pairs_capacity_cpu = pairs_capacity;
        #[allow(unused_mut)] // Only mutated with the dim3 (multibody) feature.
        let mut bi = BatchIndices {
            num_batches,
            colliders_batch_capacity: num_colliders_per_batch as u32,
            colliders_len: num_colliders as u32,
            bodies_len: num_bodies as u32,
            collision_pairs_capacity: collision_pairs_capacity_cpu,
            contacts_capacity: contacts_capacity_cpu,
            impulse_joints_len: joints.num_active_joints(),
            solver_color_buckets_stride: color_buckets_stride,
            ..Default::default()
        };
        #[cfg(feature = "dim3")]
        multibodies.fill_batch_indices(&mut bi);
        let batch_indices = Tensor::scalar(
            backend,
            bi,
            BufferUsages::STORAGE | BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        )
        .unwrap();

        Self {
            capacities,
            num_batches,
            num_colliders_per_batch: num_colliders_per_batch as u32,
            num_solver_iterations,
            sim_params: Tensor::scalar(
                backend,
                sim_params,
                BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            )
            .unwrap(),
            sim_params_cpu: sim_params,
            vels: Tensor::vector(backend, &all_vels, storage | BufferUsages::COPY_DST).unwrap(),
            #[cfg(feature = "dim3")]
            reset_templates_bodies: None,
            solver_vels: HubState::solver_vels(backend, &all_vels, storage),
            solver_vels_inc: Tensor::vector(backend, &all_vels, storage).unwrap(),
            hubs: HubState::new(backend, all_vels.len()),
            joints,
            #[cfg(feature = "dim3")]
            multibodies,
            gravity: RbdState::gravity_tensor(backend, [0.0, -9.81, 0.0]),
            body_group,
            body_is_multibody,
            local_mprops: Tensor::vector(backend, &all_local_mprops, storage).unwrap(),
            mprops: Tensor::vector(backend, &all_mprops, storage).unwrap(),
            body_poses: Tensor::vector(
                backend,
                &all_poses,
                BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            )
            .unwrap(),
            // Sized like `body_poses`. Will be (re-)seeded each step before
            // the solver runs; the initial contents don't matter, but using
            // the body poses here keeps the buffer in a sensible state.
            solver_body_poses: Tensor::vector(
                backend,
                &all_poses,
                BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            )
            .unwrap(),
            // Sized like `body_poses`. Refreshed by `gpu_sync_collider_poses`
            // once per step before broad-phase / narrow-phase /
            // contact-to-constraint init.
            collider_world_poses: Tensor::vector(
                backend,
                &all_poses,
                BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            )
            .unwrap(),
            vertex_buffers,
            index_buffers,
            shapes,
            collider_local_poses,
            collider_parent,
            collision_groups,
            pair_filter,
            fixed_colliders: all_pair_filter
                .iter()
                .map(|key| key[0] == FIXED_BODY_KEY)
                .collect(),
            collider_materials,
            collision_pairs,
            collision_pairs_len,
            resize_readback,
            collision_pairs_indirect,
            contacts_capacity_cpu,
            collision_pairs_capacity_cpu,
            collision_pairs_len_cpu: None,
            stepped_since_readback: false,
            graph_generation: 0,
            compute_graph: Default::default(),
            #[cfg(feature = "dim3")]
            mb_cons_demand_cpu: 0,
            batch_indices,
            contacts,
            contacts_indirect,
            contact_plan,
            pfm_sort,
            #[cfg(feature = "dim3")]
            mb_contact_index,
            mb_dispatch_indirect,
            pfm_pairs,
            pfm_pairs_len,
            pfm_pairs_indirect,
            old_constraints,
            old_constraints_counts,
            new_constraints,
            recycle_states,
            new_constraints_counts,
            constraints_colors,
            old_constraints_colors,
            colored,
            constraints_rands,
            color_buckets,
            sorted_links,
            curr_color: Tensor::scalar(
                backend,
                0u32,
                BufferUsages::STORAGE
                    | BufferUsages::UNIFORM
                    | BufferUsages::COPY_DST
                    | BufferUsages::COPY_SRC,
            )
            .unwrap(),
            color_uniforms: Vec::new(),
            uncolored: Tensor::scalar(
                backend,
                0,
                BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            )
            .unwrap(),
            coloring_dispatch: ColoringDispatch::new(backend),
            uncolored_staging: Tensor::scalar(
                backend,
                0,
                BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            )
            .unwrap(),
            old_body_constraint_ids,
            new_body_constraint_ids,
            prefix_sum_workspace: PrefixSumWorkspace::default(),
            bucket_prefix_workspace: PrefixSumWorkspace::default(),
            lbvh: LbvhState::with_usages(backend, lbvh_usages),
            max_colors,
            rb_contacts_inert,
            num_active_colliders: num_colliders as u32,
            num_active_bodies: num_bodies as u32,
            determinism: RbdDeterminismState::new(
                backend,
                has_composite_shapes,
                constraints_pending_colors,
            ),
        }
    }
}
