"""Subtree inertia and projection for one generalized mass-matrix column."""

import tilelang.language as T
from kernel_support import cross, dot, f32

from .compute_dynamics_pre import dof_owner
from .link_static_soa import ls_float, ls_word_index
from .ws_soa import ws_load, ws_word, ws_world_inertia


def mass_column(l):
    find_owner, world_inertia = dof_owner(l), ws_world_inertia(l)

    @T.macro
    def compute(
        Statics,
        Workspace,
        Jacobians,
        Matrices,
        first,
        links,
        ndofs,
        jac0,
        mat0,
        stride,
        batch,
        dof,
    ):
        owner = T.alloc_local((1,), "int32")
        find_owner(Statics, first, links, stride, batch, dof, owner)
        origin, moment = T.alloc_local((3,), "float32"), T.alloc_local((3,), "float32")
        inertia = T.alloc_local((3, 3), "float32")
        mass = T.alloc_var("float32", init=0.0)
        ws_load(
            Workspace,
            ws_word(first + owner[0], l["ws_world_com"], stride, batch, l),
            origin,
            3,
        )
        for j in T.unroll(3):
            moment[j] = 0.0
            for c in T.unroll(3):
                inertia[c, j] = 0.0
        for k in T.serial(links):
            link = first + k
            bits = Statics[
                ls_word_index(link, l["ancestor_dofs"] + dof // 32, stride, batch, l)
            ]
            im = ls_float(Statics, link, l["inv_mass"], stride, batch, l)
            if (bits & (T.uint32(1) << (dof % 32))) != 0 and im != 0.0:
                m = 1.0 / im
                r = T.alloc_local((3,), "float32")
                local_i = T.alloc_local((3, 3), "float32")
                world_inertia(Statics, Workspace, link, stride, batch, local_i)
                for j in T.unroll(3):
                    r[j] = (
                        f32(
                            Workspace,
                            ws_word(link, l["ws_world_com"], stride, batch, l) + j,
                        )
                        - origin[j]
                    )
                    moment[j] += r[j] * m
                mass += m
                rr = dot(r, r)
                for c in T.unroll(3):
                    for j in T.unroll(3):
                        parallel_axis = T.if_then_else(c == j, rr, 0.0) - r[c] * r[j]
                        inertia[c, j] += local_i[c, j] + parallel_axis * m
        base = jac0 + owner[0] * ndofs * 6
        v, w = T.alloc_local((3,), "float32"), T.alloc_local((3,), "float32")
        force, torque = T.alloc_local((3,), "float32"), T.alloc_local((3,), "float32")
        ws_load(Jacobians, base + dof * 6, v, 3)
        ws_load(Jacobians, base + dof * 6 + 3, w, 3)
        cross(w, moment, force)
        cross(moment, v, torque)
        for j in T.unroll(3):
            force[j] += v[j] * mass
            torque[j] += (
                inertia[0, j] * w[0] + inertia[1, j] * w[1] + inertia[2, j] * w[2]
            )
        for c in T.serial(dof + 1):
            ws_load(Jacobians, base + c * 6, v, 3)
            ws_load(Jacobians, base + c * 6 + 3, w, 3)
            value = T.reinterpret(dot(v, force) + dot(w, torque), "uint32")
            Matrices[mat0 + c * ndofs + dof] = value
            if c != dof:
                Matrices[mat0 + dof * ndofs + c] = value

    return compute
