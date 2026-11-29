"""3D counterparts of both entry points in multibody/integrate.rs."""

import tilelang.language as T
from kernel_support import f32, quat_mul

from .link_static_soa import ls_word_index
from .ws_soa import ws_coord, ws_word


def gpu_mb_integrate_velocities(layout):
    m = layout["mb"]
    b = layout["batch"]

    @T.macro
    def one(Infos, Dofs, Accelerations, Dt, BatchIds, i):
        count = T.cast(BatchIds[b["multibodies_len"]], "int32")
        stride = T.cast(BatchIds[b["num_batches"]], "int32")
        if i < count * stride:
            batch = i // count
            mb = (i % count * stride + batch) * layout["mb_words"]
            first = T.cast(Infos[mb + m["first_dof"]], "int32")
            ndofs = T.cast(Infos[mb + m["ndofs"]], "int32")
            acc0 = first * stride + batch * ndofs
            for d in T.serial(ndofs):
                j = (first + d) * stride + batch
                Dofs[j] = T.reinterpret(
                    f32(Dofs, j) + f32(Accelerations, acc0 + d) * f32(Dt, 0), "uint32"
                )

    return one


def gpu_mb_integrate(layout):
    m = layout["mb"]
    b = layout["batch"]

    @T.macro
    def one(Infos, Statics, Workspace, Dofs, Dt, BatchIds, i):
        count = T.cast(BatchIds[b["multibodies_len"]], "int32")
        stride = T.cast(BatchIds[b["num_batches"]], "int32")
        if i < count * stride:
            batch = i // count
            mb = (i % count * stride + batch) * layout["mb_words"]
            dt = f32(Dt, 0)
            for k in T.serial(T.cast(Infos[mb + m["num_links"]], "int32")):
                link = T.cast(Infos[mb + m["first_link"]], "int32") + k
                locked = T.cast(
                    Statics[
                        ls_word_index(
                            link, layout["locked_axes"], stride, batch, layout
                        )
                    ],
                    "int32",
                )
                aid = T.cast(
                    Statics[
                        ls_word_index(
                            link, layout["assembly_id"], stride, batch, layout
                        )
                    ],
                    "int32",
                )
                dof = (
                    T.cast(Infos[mb + m["first_dof"]], "int32") + aid
                ) * stride + batch
                free_lin = T.alloc_var("int32", init=0)
                for axis in T.unroll(3):
                    if (locked & (1 << axis)) == 0:
                        w = ws_coord(link, axis, stride, batch, layout)
                        Workspace[w] = T.reinterpret(
                            f32(Workspace, w) + f32(Dofs, dof + free_lin * stride) * dt,
                            "uint32",
                        )
                        free_lin += 1
                angular = (locked >> 3) & 7
                rot = ws_word(link, layout["ws_joint_rot"], stride, batch, layout)
                if angular == 3 or angular == 5 or angular == 6:
                    axis = T.if_then_else(
                        angular == 3, 2, T.if_then_else(angular == 5, 1, 0)
                    )
                    w = ws_coord(link, 3 + axis, stride, batch, layout)
                    coordinate = (
                        f32(Workspace, w) + f32(Dofs, dof + free_lin * stride) * dt
                    )
                    Workspace[w] = T.reinterpret(coordinate, "uint32")
                    for j in T.unroll(3):
                        Workspace[rot + j] = T.reinterpret(
                            T.if_then_else(j == axis, T.sin(coordinate * 0.5), 0.0),
                            "uint32",
                        )
                    Workspace[rot + 3] = T.reinterpret(
                        T.cos(coordinate * 0.5), "uint32"
                    )
                elif angular == 0:
                    delta = T.alloc_local((4,), "float32")
                    previous = T.alloc_local((4,), "float32")
                    result = T.alloc_local((4,), "float32")
                    for j in T.unroll(3):
                        delta[j] = f32(Dofs, dof + (free_lin + j) * stride) * dt
                        w = ws_coord(link, 3 + j, stride, batch, layout)
                        Workspace[w] = T.reinterpret(
                            f32(Workspace, w) + delta[j], "uint32"
                        )
                    angle = T.sqrt(
                        delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]
                    )
                    for j in T.unroll(3):
                        delta[j] = T.if_then_else(
                            angle == 0.0, 0.0, (delta[j] / angle) * T.sin(angle * 0.5)
                        )
                    delta[3] = T.cos(angle * 0.5)
                    for j in T.unroll(4):
                        previous[j] = f32(Workspace, rot + j)
                    quat_mul(delta, previous, result)
                    norm = T.sqrt(
                        result[0] * result[0]
                        + result[1] * result[1]
                        + result[2] * result[2]
                        + result[3] * result[3]
                    )
                    for j in T.unroll(4):
                        Workspace[rot + j] = T.reinterpret(result[j] / norm, "uint32")

    return one
