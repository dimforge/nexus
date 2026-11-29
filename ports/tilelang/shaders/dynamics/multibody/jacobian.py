"""MultibodyLinkStatic::joint_jacobian_column (world-frame joint twist)."""

import tilelang.language as T
from kernel_support import quat_rotate, quat_to_mat3


@T.macro
def joint_jacobian_column(locked, rotation, column, lin, ang):
    curr = T.alloc_var("int32", init=0)
    axis = T.alloc_local((3,), "float32")
    for j in T.unroll(3):
        axis[j], lin[j], ang[j] = 0.0, 0.0, 0.0
    for j in T.unroll(3):
        if (locked & (1 << j)) == 0:
            if curr == column:
                axis[j] = 1.0
            curr += 1
    quat_rotate(rotation, axis, lin)
    mask = (locked >> 3) & 7
    if mask == 0:
        mat = T.alloc_local((3, 3), "float32")
        quat_to_mat3(rotation, mat)
        for j in T.unroll(3):
            if curr + j == column:
                for r in T.unroll(3):
                    ang[r] = mat[j, r]
    elif column == curr:
        for j in T.unroll(3):
            axis[j] = T.if_then_else(mask == (7 ^ (1 << j)), 1.0, 0.0)
        quat_rotate(rotation, axis, ang)
