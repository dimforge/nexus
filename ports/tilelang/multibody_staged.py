"""CUDA staging for one homogeneous articulation per environment.

One block gathers a tree in native link order. The serial tree recurrences use
the same mirrored macros with a unit batch stride and shared link storage.
"""

import tilelang.language as T
from kernel_support import f32
from shaders.dynamics.multibody.compute_dynamics_pre import (
    forward_kinematics,
    propagate_velocities,
)
from shaders.dynamics.multibody.recursive_forces import gpu_mb_recursive_forces


def tree_shape(l, infos, batches, bodies, dof_capacity):
    if len(infos) != batches:
        return None

    def uniform(key):
        values = infos[:, l["mb"][key]]
        return int(values[0]) if (values == values[0]).all() else None

    if any(uniform(key) != 0 for key in ("first_link", "first_dof", "jacobian_offset")):
        return None
    links, dofs = uniform("num_links"), uniform("ndofs")
    if not links or not dofs:
        return None
    link_words = links * 4 * (l["ws_quads"] + l["ls_quads"])
    shared_words = link_words + max(
        bodies * l["pose_words"] + dofs, 7 * dofs + 6 * links + dofs
    )
    if shared_words * 4 > 48 * 1024:
        return None
    return {
        "links": links,
        "dofs": dofs,
        "bodies": bodies,
        "dof_capacity": dof_capacity,
    }


def make_stages(l, c):
    s = c["buffer_words"]
    batches = c["batches"]
    shape = c["staged_tree"]
    links, nd, bodies, cap = (
        shape[k] for k in ("links", "dofs", "bodies", "dof_capacity")
    )
    stat_words = 4 * links * l["ls_quads"]
    ws_words = 4 * links * l["ws_quads"]
    pose_words = l["pose_words"]
    forward = forward_kinematics(l)
    velocities = propagate_velocities(l)
    forces = gpu_mb_recursive_forces(l)

    def tensor(name):
        return T.Tensor((s[name],), "uint32")

    @T.macro
    def gather_quads(src, dst, env, lane, words):
        for tile in T.serial((words + 63) // 64):
            i = tile * 64 + lane
            if i < words:
                dst[i] = src[(i // 4 * batches + env) * 4 + i % 4]

    @T.macro
    def scatter_quads(src, dst, env, lane, words):
        for tile in T.serial((words + 63) // 64):
            i = tile * 64 + lane
            if i < words:
                dst[(i // 4 * batches + env) * 4 + i % 4] = src[i]

    @T.prim_func
    def kinematics(
        Infos: tensor("Infos"),
        Statics: tensor("Statics"),
        Workspace: tensor("Workspace"),
        Poses: tensor("Poses"),
        Dofs: tensor("Dofs"),
    ):
        with T.Kernel(batches, threads=64) as env:
            lane = T.get_thread_binding()
            stat = T.alloc_shared((stat_words,), "uint32")
            ws = T.alloc_shared((ws_words,), "uint32")
            poses = T.alloc_shared((bodies * pose_words,), "uint32")
            speed = T.alloc_shared((nd,), "uint32")
            gather_quads(Statics, stat, env, lane, stat_words)
            gather_quads(Workspace, ws, env, lane, ws_words)
            for tile in T.serial((bodies * pose_words + 63) // 64):
                i = tile * 64 + lane
                if i < bodies * pose_words:
                    poses[i] = Poses[
                        (i // pose_words * batches + env) * pose_words + i % pose_words
                    ]
            for tile in T.serial((nd + 63) // 64):
                i = tile * 64 + lane
                if i < nd:
                    speed[i] = Dofs[i * batches + env]
            T.sync_threads()
            if lane == 0:
                forward(
                    stat,
                    ws,
                    poses,
                    0,
                    links,
                    T.cast(
                        Infos[env * l["mb_words"] + l["mb"]["root_is_dynamic"]], "int32"
                    ),
                    1,
                    0,
                )
                velocities(stat, ws, speed, 0, links, 0, 1, 0)
            T.sync_threads()
            scatter_quads(ws, Workspace, env, lane, ws_words)
            for tile in T.serial((bodies * pose_words + 63) // 64):
                i = tile * 64 + lane
                if i < bodies * pose_words:
                    Poses[
                        (i // pose_words * batches + env) * pose_words + i % pose_words
                    ] = poses[i]

    @T.prim_func
    def rhs(
        Statics: tensor("Statics"),
        Workspace: tensor("Workspace"),
        Dofs: tensor("Dofs"),
        Gravity: tensor("Gravity"),
        Jacobians: tensor("Jacobians"),
        Accelerations: tensor("Accelerations"),
        Wrenches: tensor("Wrenches"),
        Dt: tensor("Dt"),
    ):
        with T.Kernel(batches, threads=64) as env:
            lane = T.get_thread_binding()
            stat = T.alloc_shared((stat_words,), "uint32")
            ws = T.alloc_shared((ws_words,), "uint32")
            dofs = T.alloc_shared((7 * nd,), "uint32")
            w = T.alloc_shared((6 * links,), "uint32")
            acceleration = T.alloc_shared((nd,), "uint32")
            gather_quads(Statics, stat, env, lane, stat_words)
            gather_quads(Workspace, ws, env, lane, ws_words)
            for tile in T.serial((7 * nd + 63) // 64):
                i = tile * 64 + lane
                if i < 7 * nd:
                    dofs[i] = Dofs[((i // nd) * cap + i % nd) * batches + env]
            T.sync_threads()
            if lane == 0:
                forces(
                    stat,
                    ws,
                    dofs,
                    Gravity,
                    Jacobians,
                    acceleration,
                    w,
                    0,
                    links,
                    0,
                    nd,
                    env * links * 6 * nd,
                    0,
                    nd,
                    1,
                    0,
                    f32(Dt, 0),
                )
            T.sync_threads()
            scatter_quads(ws, Workspace, env, lane, ws_words)
            for tile in T.serial((6 * links + 63) // 64):
                i = tile * 64 + lane
                if i < 6 * links:
                    Wrenches[(i // 6 * batches + env) * 6 + i % 6] = w[i]
            for tile in T.serial((nd + 63) // 64):
                i = tile * 64 + lane
                if i < nd:
                    Accelerations[env * nd + i] = acceleration[i]

    return kinematics, rhs
