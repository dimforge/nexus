"""MultibodyLinkStatic::body_to_parent in 3D."""

import tilelang.language as T
from kernel_support import f32, quat_mul, quat_rotate

from .ws_soa import ws_coord


def body_to_parent(layout):
    @T.macro
    def transform(
        Workspace, link, stride, batch, locked, joint_q, aq, at, bq, bt, out_q, out_t
    ):
        inv_q = T.alloc_local((4,), "float32")
        inv_t = T.alloc_local((3,), "float32")
        local_q = T.alloc_local((4,), "float32")
        local_t = T.alloc_local((3,), "float32")
        for d in T.unroll(3):
            inv_q[d] = -bq[d]
        inv_q[3] = bq[3]
        quat_rotate(inv_q, bt, inv_t)
        for d in T.unroll(3):
            inv_t[d] = -inv_t[d]
        quat_mul(joint_q, inv_q, local_q)
        quat_rotate(joint_q, inv_t, local_t)
        for d in T.unroll(3):
            if (locked & (1 << d)) == 0:
                local_t[d] += f32(Workspace, ws_coord(link, d, stride, batch, layout))
        quat_mul(aq, local_q, out_q)
        quat_rotate(aq, local_t, out_t)
        for d in T.unroll(3):
            out_t[d] += at[d]

    return transform
