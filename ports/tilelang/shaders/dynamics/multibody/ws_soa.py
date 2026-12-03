"""WsAddr::at and coordinate addressing in the native quad layout."""

import tilelang.language as T
from kernel_support import f32, quat_mul, quat_to_mat3

from .link_static_soa import ls_float


def ws_word(link, quad, stride, shift, layout):
    return 4 * ((link * layout["ws_quads"] + quad) * stride + shift)


def ws_coord(link, axis, stride, shift, layout):
    return (
        ws_word(link, layout["ws_coords"] + axis // 4, stride, shift, layout) + axis % 4
    )


@T.macro
def ws_set_vec(Workspace, index, vector):
    for j in T.unroll(3):
        Workspace[index + j] = T.reinterpret(vector[j], "uint32")
    Workspace[index + 3] = T.uint32(0)


@T.macro
def ws_load(Workspace, index, dest, length):
    for j in T.unroll(length):
        dest[j] = f32(Workspace, index + j)


def ws_world_inertia(l):
    @T.macro
    def compute(Statics, Workspace, link, stride, batch, inertia):
        q, frame, world = (
            T.alloc_local((4,), "float32"),
            T.alloc_local((4,), "float32"),
            T.alloc_local((4,), "float32"),
        )
        ws_load(Workspace, ws_word(link, l["ws_ltw"], stride, batch, l), q, 4)
        for j in T.unroll(4):
            frame[j] = ls_float(
                Statics, link, l["inertia_ref_frame"] + j, stride, batch, l
            )
        quat_mul(q, frame, world)
        r, scaled = T.alloc_local((3, 3), "float32"), T.alloc_local((3, 3), "float32")
        quat_to_mat3(world, r)
        for c in T.unroll(3):
            inv = ls_float(
                Statics, link, l["inv_principal_inertia"] + c, stride, batch, l
            )
            principal = T.if_then_else(inv != 0.0, 1.0 / inv, 0.0)
            for j in T.unroll(3):
                scaled[c, j] = r[c, j] * principal
        for c in T.unroll(3):
            for j in T.unroll(3):
                inertia[c, j] = (
                    scaled[0, j] * r[0, c]
                    + scaled[1, j] * r[1, c]
                    + scaled[2, j] * r[2, c]
                )

    return compute
