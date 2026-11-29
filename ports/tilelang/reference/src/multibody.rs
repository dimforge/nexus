//! Export stage inputs, the native layouts, and the results of the Rust shader entry points.
mod multibody_layout;
use bytemuck::{NoUninit, Zeroable};
use nexus_rbd_shaders3d::{
    Pose,
    dynamics::*,
    glamx::{Quat, UVec3, Vec3, Vec4},
    utils::BatchIndices,
};
use serde_json::{Value, json};
use std::{fs, path::Path};

fn write<T: NoUninit>(dir: &Path, name: &str, data: &[T]) {
    fs::write(dir.join(format!("{name}.bin")), bytemuck::cast_slice(data)).unwrap();
}

fn fixture(root: &Path, batches: u32, count: u32, steps: u32) -> Value {
    let name = format!("b{batches}-m{count}-s{steps}");
    let dir = root.join(&name);
    fs::create_dir_all(&dir).unwrap();
    // Two disjoint trees, each with roots, fixed, sliding, hinge, two-axis and spherical joints.
    // A leading gap and per-tree gaps expose accidental use of global rather than local offsets.
    let masks = [0, 0x3f, 0x3d, 0x37, 0x2f, 0x1f, 0x0f, 0x07];
    let links = 1 + (masks.len() as u32 + 1) * count;
    let dofs = 1 + 17 * count;
    let ids = BatchIndices {
        num_batches: batches,
        multibodies_len: count,
        dof_batch_capacity: dofs,
        links_batch_capacity: links,
        bodies_len: links,
        ..Default::default()
    };
    let mut infos = vec![MultibodyInfo::default(); ((count + 1) * batches) as usize];
    let mut stat = vec![MultibodyLinkStatic::zeroed(); (links * batches) as usize];
    let mut ws = vec![Vec4::splat(3.25); (links * WS_QUADS * batches) as usize];
    let mut poses = vec![Pose::IDENTITY; (links * batches) as usize];
    let mut vel: Vec<_> = (0..3 * dofs * batches)
        .map(|j| ((j % 73) as f32 - 29.0) * 0.014)
        .collect();
    let acc: Vec<_> = (0..dofs * batches)
        .map(|j| ((j % 47) as f32 - 21.0) * 0.24)
        .collect();
    let dt = 1.0 / 120.0;
    for env in 0..batches {
        for mb in 0..count {
            let first = 1 + mb * (masks.len() as u32 + 1);
            let first_dof = 1 + mb * 17;
            let fixed = mb % 2 != 0;
            let mut aid = 0;
            let wa = WsAddr::new(first as usize, batches, env);
            for (i, &mask) in masks.iter().enumerate() {
                let k = i as u32;
                let locked: u32 = if k == 0 && fixed { 63 } else { mask };
                let link = &mut stat[ids.mbi(env, (first + k) as usize)];
                link.assembly_id = aid;
                link.rb_id = first + k;
                link.ndofs = 6 - locked.count_ones();
                link.parent_link_id = if k == 0 { MULTIBODY_ROOT } else { (k - 1) / 2 };
                link.data.locked_axes = locked;
                link.data.local_frame_a = Pose::from_parts(
                    Vec3::new(0.1, -0.2, 0.04 * k as f32),
                    Quat::from_rotation_z(0.23),
                );
                link.data.local_frame_b =
                    Pose::from_parts(Vec3::new(-0.08, 0.15, -0.02), Quat::from_rotation_y(-0.17));
                link.local_mprops.com = Vec3::new(0.07, -0.11, 0.08);
                poses[ids.mbi(env, link.rb_id as usize)] =
                    Pose::from_parts(Vec3::new(1.0, 2.0, -1.0), Quat::from_rotation_y(0.31));
                ws_set_rot(&mut ws, wa, k, WS_JOINT_ROT, Quat::from_rotation_x(-0.12));
                for axis in 0..6 {
                    ws_set_coord(&mut ws, wa, k, axis, (k + axis + env) as f32 * 0.001);
                }
                aid += link.ndofs;
            }
            assert!(aid <= 17);
            infos[ids.mbi(env, mb as usize)] = MultibodyInfo {
                first_link: first,
                first_dof,
                ndofs: aid,
                num_links: masks.len() as u32,
                root_is_dynamic: (!fixed).into(),
                ..Default::default()
            };
        }
    }
    let stat = ls_soa_from_structs(&stat, batches);
    write(&dir, "Infos", &infos);
    write(&dir, "Statics", &stat);
    write(&dir, "Workspace", &ws);
    write(&dir, "Poses", &poses);
    write(&dir, "Dofs", &vel);
    write(&dir, "Accelerations", &acc);
    write(&dir, "Dt", &[dt]);
    write(&dir, "BatchIds", &[ids]);
    let groups = (count * batches).div_ceil(64).max(1);
    for _ in 0..steps {
        for i in 0..groups * 64 {
            let id = UVec3::new(i, 0, 0);
            gpu_mb_integrate_velocities(id, &infos, &mut vel, &acc, &dt, &ids);
            gpu_mb_integrate(id, &infos, &stat, &mut ws, &vel, &dt, &ids);
            gpu_mb_kinematics_serial(id, &infos, &stat, &mut ws, &mut poses, &vel, &ids);
        }
    }
    write(&dir, "Dofs.expected", &vel);
    write(&dir, "Workspace.expected", &ws);
    write(&dir, "Poses.expected", &poses);
    let sizes: serde_json::Map<_, _> = [
        "Infos",
        "Statics",
        "Workspace",
        "Poses",
        "Dofs",
        "Accelerations",
        "Dt",
        "BatchIds",
    ]
    .into_iter()
    .map(|n| {
        (
            n.to_owned(),
            json!(fs::metadata(dir.join(format!("{n}.bin"))).unwrap().len() / 4),
        )
    })
    .collect();
    json!({"name": name, "groups": groups, "count": count*batches, "iterations": steps, "buffer_words":sizes})
}

fn main() {
    let out = std::env::args().nth(1).expect("fixture directory");
    let root = Path::new(&out);
    let op = root.join("multibody_kinematics");
    fs::create_dir_all(&op).unwrap();
    fs::write(
        root.join("layout.json"),
        serde_json::to_vec_pretty(&multibody_layout::layout()).unwrap(),
    )
    .unwrap();
    let cases: Vec<_> = [(1, 0, 1), (1, 1, 1), (3, 2, 5), (33, 2, 8)]
        .into_iter()
        .map(|(b, m, s)| fixture(&op, b, m, s))
        .collect();
    fs::write(
        op.join("suite.json"),
        serde_json::to_vec_pretty(&json!({"cases":cases})).unwrap(),
    )
    .unwrap();
}
