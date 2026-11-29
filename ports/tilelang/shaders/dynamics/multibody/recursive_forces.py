"""Explicit generalized forces, with the Newton–Euler backward pass from Rust."""

import tilelang.language as T
from kernel_support import cross, dot, f32

from .gravity_and_lu import apply_spring_forces, link_wrench
from .link_static_soa import ls_int
from .ws_soa import ws_load, ws_word


def gpu_mb_recursive_forces(l):
    wrench, springs = link_wrench(l), apply_spring_forces(l)

    @T.macro
    def compute(
        Statics,
        Workspace,
        Dofs,
        Gravity,
        Jacobians,
        Accelerations,
        Wrenches,
        first,
        links,
        first_dof,
        ndofs,
        jac0,
        gen0,
        capacity,
        stride,
        batch,
        dt,
    ):
        for d in T.serial(ndofs):
            Accelerations[gen0 + d] = T.uint32(0)
        for k in T.serial(links):
            f, t = T.alloc_local((3,), "float32"), T.alloc_local((3,), "float32")
            wrench(Statics, Workspace, Gravity, first, k, stride, batch, f, t)
            slot = ((first + k) * stride + batch) * 6
            for j in T.unroll(3):
                Wrenches[slot + j] = T.reinterpret(f[j], "uint32")
                Wrenches[slot + 3 + j] = T.reinterpret(t[j], "uint32")
        for reverse in T.serial(links):
            k = links - 1 - reverse
            link = first + k
            aid = ls_int(Statics, link, "assembly_id", stride, batch, l)
            width = ls_int(Statics, link, "ndofs", stride, batch, l)
            slot = (link * stride + batch) * 6
            f, t = T.alloc_local((3,), "float32"), T.alloc_local((3,), "float32")
            ws_load(Wrenches, slot, f, 3)
            ws_load(Wrenches, slot + 3, t, 3)
            for local in T.serial(width):
                dof = aid + local
                col = jac0 + (k * ndofs + dof) * 6
                v, w = T.alloc_local((3,), "float32"), T.alloc_local((3,), "float32")
                ws_load(Jacobians, col, v, 3)
                ws_load(Jacobians, col + 3, w, 3)
                Accelerations[gen0 + dof] = T.reinterpret(
                    dot(v, f) + dot(w, t), "uint32"
                )
            if k != 0:
                parent = first + ls_int(
                    Statics, link, "parent_link_id", stride, batch, l
                )
                pslot = (parent * stride + batch) * 6
                shift, arm = (
                    T.alloc_local((3,), "float32"),
                    T.alloc_local((3,), "float32"),
                )
                for j in T.unroll(3):
                    shift[j] = f32(
                        Workspace,
                        ws_word(link, l["ws_world_com"], stride, batch, l) + j,
                    ) - f32(
                        Workspace,
                        ws_word(parent, l["ws_world_com"], stride, batch, l) + j,
                    )
                cross(shift, f, arm)
                for j in T.unroll(3):
                    Wrenches[pslot + j] = T.reinterpret(
                        f32(Wrenches, pslot + j) + f[j], "uint32"
                    )
                    Wrenches[pslot + j + 3] = T.reinterpret(
                        f32(Wrenches, pslot + j + 3) + t[j] + arm[j], "uint32"
                    )
        for d in T.serial(ndofs):
            ix = (first_dof + d) * stride + batch
            rhs = f32(Accelerations, gen0 + d) - f32(
                Dofs, ix + capacity * stride
            ) * f32(Dofs, ix)
            Accelerations[gen0 + d] = T.reinterpret(rhs, "uint32")
        springs(
            Statics,
            Workspace,
            Dofs,
            Accelerations,
            first,
            links,
            gen0,
            first_dof,
            capacity,
            stride,
            batch,
            dt,
        )
        for d in T.serial(ndofs):
            if f32(Dofs, (5 * capacity + first_dof + d) * stride + batch) != 0.0:
                Accelerations[gen0 + d] = T.uint32(0)

    return compute
