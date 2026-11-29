"""Serial FK and spatial velocity propagation, as in gpu_mb_kinematics_serial."""

import tilelang.language as T
from kernel_support import cross, f32, quat_mul, quat_rotate

from .jacobian import joint_jacobian_column
from .link_static_soa import ls_float, ls_int, ls_word_index
from .utils import body_to_parent
from .ws_soa import ws_load, ws_set_vec, ws_word


def forward_kinematics(l):
    transform = body_to_parent(l)
    r, t = l["pose"]["rotation"], l["pose"]["translation"]

    @T.macro
    def traverse(Statics, Workspace, Poses, first, links, dynamic, stride, batch):
        for k in T.serial(links):
            link = first + k
            rb = T.cast(
                Statics[ls_word_index(link, l["rb_id"], stride, batch, l)], "int32"
            )
            pose = (rb * stride + batch) * l["pose_words"]
            aq, bq, jq = (
                T.alloc_local((4,), "float32"),
                T.alloc_local((4,), "float32"),
                T.alloc_local((4,), "float32"),
            )
            at, bt, com = (
                T.alloc_local((3,), "float32"),
                T.alloc_local((3,), "float32"),
                T.alloc_local((3,), "float32"),
            )
            for j in T.unroll(4):
                aq[j] = f32(
                    Statics, ls_word_index(link, l["frame_a"] + r + j, stride, batch, l)
                )
                bq[j] = f32(
                    Statics, ls_word_index(link, l["frame_b"] + r + j, stride, batch, l)
                )
            for j in T.unroll(3):
                at[j] = f32(
                    Statics, ls_word_index(link, l["frame_a"] + t + j, stride, batch, l)
                )
                bt[j] = f32(
                    Statics, ls_word_index(link, l["frame_b"] + t + j, stride, batch, l)
                )
                com[j] = f32(
                    Statics, ls_word_index(link, l["local_com"] + j, stride, batch, l)
                )
            ws_load(
                Workspace, ws_word(link, l["ws_joint_rot"], stride, batch, l), jq, 4
            )
            local_q, world_q = (
                T.alloc_local((4,), "float32"),
                T.alloc_local((4,), "float32"),
            )
            local_t, world_t = (
                T.alloc_local((3,), "float32"),
                T.alloc_local((3,), "float32"),
            )
            if k == 0 and dynamic == 0:
                ws_load(Poses, pose + r, local_q, 4)
                ws_load(Poses, pose + t, local_t, 3)
            else:
                locked = T.cast(
                    Statics[ls_word_index(link, l["locked_axes"], stride, batch, l)],
                    "int32",
                )
                transform(
                    Workspace,
                    link,
                    stride,
                    batch,
                    locked,
                    jq,
                    aq,
                    at,
                    bq,
                    bt,
                    local_q,
                    local_t,
                )
            if k == 0:
                for j in T.unroll(4):
                    world_q[j] = local_q[j]
                for j in T.unroll(3):
                    world_t[j] = local_t[j]
            else:
                parent = first + T.cast(
                    Statics[ls_word_index(link, l["parent_link_id"], stride, batch, l)],
                    "int32",
                )
                parent_q = T.alloc_local((4,), "float32")
                ws_load(
                    Workspace,
                    ws_word(parent, l["ws_ltw"], stride, batch, l),
                    parent_q,
                    4,
                )
                quat_mul(parent_q, local_q, world_q)
                quat_rotate(parent_q, local_t, world_t)
                for j in T.unroll(3):
                    world_t[j] += f32(
                        Workspace,
                        ws_word(parent, l["ws_ltw"] + 1, stride, batch, l) + j,
                    )
            for j in T.unroll(4):
                Workspace[ws_word(link, l["ws_ltp"], stride, batch, l) + j] = (
                    T.reinterpret(local_q[j], "uint32")
                )
                Workspace[ws_word(link, l["ws_ltw"], stride, batch, l) + j] = (
                    T.reinterpret(world_q[j], "uint32")
                )
            ws_set_vec(
                Workspace, ws_word(link, l["ws_ltp"] + 1, stride, batch, l), local_t
            )
            ws_set_vec(
                Workspace, ws_word(link, l["ws_ltw"] + 1, stride, batch, l), world_t
            )
            if k != 0 or dynamic != 0:
                for j in T.unroll(4):
                    Poses[pose + r + j] = T.reinterpret(world_q[j], "uint32")
                for j in T.unroll(3):
                    Poses[pose + t + j] = T.reinterpret(world_t[j], "uint32")
                Poses[pose + l["pose"]["padding"]] = T.uint32(0)
            world_com = T.alloc_local((3,), "float32")
            quat_rotate(world_q, com, world_com)
            for j in T.unroll(3):
                world_com[j] += world_t[j]
            ws_set_vec(
                Workspace, ws_word(link, l["ws_world_com"], stride, batch, l), world_com
            )
            if k != 0:
                parent = first + T.cast(
                    Statics[ls_word_index(link, l["parent_link_id"], stride, batch, l)],
                    "int32",
                )
                anchor, shift02, shift23 = (
                    T.alloc_local((3,), "float32"),
                    T.alloc_local((3,), "float32"),
                    T.alloc_local((3,), "float32"),
                )
                quat_rotate(world_q, bt, anchor)
                for j in T.unroll(3):
                    anchor[j] += world_t[j]
                    shift02[j] = anchor[j] - f32(
                        Workspace,
                        ws_word(parent, l["ws_world_com"], stride, batch, l) + j,
                    )
                    shift23[j] = world_com[j] - anchor[j]
                ws_set_vec(
                    Workspace, ws_word(link, l["ws_shift02"], stride, batch, l), shift02
                )
                ws_set_vec(
                    Workspace, ws_word(link, l["ws_shift23"], stride, batch, l), shift23
                )

    return traverse


def propagate_velocities(l):
    @T.macro
    def traverse(Statics, Workspace, Dofs, first, links, first_dof, stride, batch):
        for k in T.serial(links):
            link = first + k
            locked = T.cast(
                Statics[ls_word_index(link, l["locked_axes"], stride, batch, l)],
                "int32",
            )
            aid = T.cast(
                Statics[ls_word_index(link, l["assembly_id"], stride, batch, l)],
                "int32",
            )
            dof = (first_dof + aid) * stride + batch
            curr = T.alloc_var("int32", init=0)
            local_lin, local_ang = (
                T.alloc_local((3,), "float32"),
                T.alloc_local((3,), "float32"),
            )
            for j in T.unroll(3):
                local_lin[j] = 0.0
                if (locked & (1 << j)) == 0:
                    local_lin[j] = f32(Dofs, dof + curr * stride)
                    curr += 1
            mask = (locked >> 3) & 7
            for j in T.unroll(3):
                local_ang[j] = 0.0
                if mask == 0:
                    local_ang[j] = f32(Dofs, dof + (curr + j) * stride)
                elif mask == (7 ^ (1 << j)):
                    local_ang[j] = f32(Dofs, dof + curr * stride)
            jl, ja = T.alloc_local((3,), "float32"), T.alloc_local((3,), "float32")
            vl, va = T.alloc_local((3,), "float32"), T.alloc_local((3,), "float32")
            if k == 0:
                for j in T.unroll(3):
                    jl[j], ja[j] = local_lin[j], local_ang[j]
                    vl[j], va[j] = local_lin[j], local_ang[j]
            else:
                parent = first + T.cast(
                    Statics[ls_word_index(link, l["parent_link_id"], stride, batch, l)],
                    "int32",
                )
                pq, aq, rot = (
                    T.alloc_local((4,), "float32"),
                    T.alloc_local((4,), "float32"),
                    T.alloc_local((4,), "float32"),
                )
                ws_load(
                    Workspace, ws_word(parent, l["ws_ltw"], stride, batch, l), pq, 4
                )
                for j in T.unroll(4):
                    aq[j] = f32(
                        Statics,
                        ls_word_index(
                            link,
                            l["frame_a"] + l["pose"]["rotation"] + j,
                            stride,
                            batch,
                            l,
                        ),
                    )
                quat_mul(pq, aq, rot)
                quat_rotate(rot, local_lin, jl)
                quat_rotate(rot, local_ang, ja)
                pw, shift, shift23 = (
                    T.alloc_local((3,), "float32"),
                    T.alloc_local((3,), "float32"),
                    T.alloc_local((3,), "float32"),
                )
                ws_load(
                    Workspace,
                    ws_word(parent, l["ws_rb_vels"] + 1, stride, batch, l),
                    pw,
                    3,
                )
                ws_load(
                    Workspace,
                    ws_word(link, l["ws_shift23"], stride, batch, l),
                    shift23,
                    3,
                )
                for j in T.unroll(3):
                    shift[j] = f32(
                        Workspace,
                        ws_word(link, l["ws_world_com"], stride, batch, l) + j,
                    ) - f32(
                        Workspace,
                        ws_word(parent, l["ws_world_com"], stride, batch, l) + j,
                    )
                parent_cross, joint_cross = (
                    T.alloc_local((3,), "float32"),
                    T.alloc_local((3,), "float32"),
                )
                cross(pw, shift, parent_cross)
                cross(ja, shift23, joint_cross)
                for j in T.unroll(3):
                    vl[j] = (
                        f32(
                            Workspace,
                            ws_word(parent, l["ws_rb_vels"], stride, batch, l) + j,
                        )
                        + jl[j]
                        + parent_cross[j]
                        + joint_cross[j]
                    )
                    va[j] = pw[j] + ja[j]
            ws_set_vec(
                Workspace, ws_word(link, l["ws_joint_vel"], stride, batch, l), jl
            )
            ws_set_vec(
                Workspace, ws_word(link, l["ws_joint_vel"] + 1, stride, batch, l), ja
            )
            ws_set_vec(Workspace, ws_word(link, l["ws_rb_vels"], stride, batch, l), vl)
            ws_set_vec(
                Workspace, ws_word(link, l["ws_rb_vels"] + 1, stride, batch, l), va
            )

    return traverse


def gpu_mb_kinematics_serial(l):
    forward = forward_kinematics(l)
    velocities = propagate_velocities(l)
    m, b = l["mb"], l["batch"]

    @T.macro
    def one(Infos, Statics, Workspace, Poses, Dofs, BatchIds, i):
        count = T.cast(BatchIds[b["multibodies_len"]], "int32")
        stride = T.cast(BatchIds[b["num_batches"]], "int32")
        if i < count * stride:
            batch = i // count
            mb = (i % count * stride + batch) * l["mb_words"]
            first = T.cast(Infos[mb + m["first_link"]], "int32")
            links = T.cast(Infos[mb + m["num_links"]], "int32")
            forward(
                Statics,
                Workspace,
                Poses,
                first,
                links,
                T.cast(Infos[mb + m["root_is_dynamic"]], "int32"),
                stride,
                batch,
            )
            velocities(
                Statics,
                Workspace,
                Dofs,
                first,
                links,
                T.cast(Infos[mb + m["first_dof"]], "int32"),
                stride,
                batch,
            )

    return one


def dof_owner(l):
    @T.macro
    def find(Statics, first, links, stride, batch, dof, result):
        result[0] = 0
        for k in T.serial(links):
            link = first + k
            aid = ls_int(Statics, link, "assembly_id", stride, batch, l)
            width = ls_int(Statics, link, "ndofs", stride, batch, l)
            if aid <= dof and dof - aid < width:
                result[0] = k

    return find


def update_body_jacobians_direct(l):
    find = dof_owner(l)

    @T.macro
    def column(
        Statics, Workspace, Jacobians, first, links, ndofs, jac0, stride, batch, dof
    ):
        owner = T.alloc_local((1,), "int32")
        find(Statics, first, links, stride, batch, dof, owner)
        link = first + owner[0]
        parent_q = T.alloc_local((4,), "float32")
        if owner[0] == 0:
            for j in T.unroll(4):
                parent_q[j] = T.if_then_else(j == 3, 1.0, 0.0)
        else:
            parent = first + ls_int(Statics, link, "parent_link_id", stride, batch, l)
            ws_load(
                Workspace, ws_word(parent, l["ws_ltw"], stride, batch, l), parent_q, 4
            )
        frame = T.alloc_local((4,), "float32")
        rotation = T.alloc_local((4,), "float32")
        for j in T.unroll(4):
            frame[j] = ls_float(
                Statics,
                link,
                l["frame_a"] + l["pose"]["rotation"] + j,
                stride,
                batch,
                l,
            )
        quat_mul(parent_q, frame, rotation)
        v, w = T.alloc_local((3,), "float32"), T.alloc_local((3,), "float32")
        aid = ls_int(Statics, link, "assembly_id", stride, batch, l)
        joint_jacobian_column(
            ls_int(Statics, link, "locked_axes", stride, batch, l),
            rotation,
            dof - aid,
            v,
            w,
        )
        anchor = T.alloc_local((3,), "float32")
        for j in T.unroll(3):
            anchor[j] = f32(
                Workspace, ws_word(link, l["ws_world_com"], stride, batch, l) + j
            ) - f32(Workspace, ws_word(link, l["ws_shift23"], stride, batch, l) + j)
        for k in T.serial(links):
            child = first + k
            bits = Statics[
                ls_word_index(child, l["ancestor_dofs"] + dof // 32, stride, batch, l)
            ]
            active = (bits & (T.uint32(1) << (dof % 32))) != 0
            shift, omega_cross = (
                T.alloc_local((3,), "float32"),
                T.alloc_local((3,), "float32"),
            )
            for j in T.unroll(3):
                shift[j] = (
                    f32(
                        Workspace,
                        ws_word(child, l["ws_world_com"], stride, batch, l) + j,
                    )
                    - anchor[j]
                )
            cross(w, shift, omega_cross)
            ix = jac0 + (k * ndofs + dof) * 6
            for j in T.unroll(3):
                Jacobians[ix + j] = T.reinterpret(
                    T.if_then_else(active, v[j] + omega_cross[j], 0.0), "uint32"
                )
                Jacobians[ix + 3 + j] = T.reinterpret(
                    T.if_then_else(active, w[j], 0.0), "uint32"
                )

    return column
