"""Explicit Coriolis, gravity, damping and spring RHS from gravity_and_lu.rs."""

import tilelang.language as T
from kernel_support import cross, f32

from .link_static_soa import ls_float, ls_int
from .ws_soa import ws_coord, ws_load, ws_set_vec, ws_word, ws_world_inertia


def apply_spring_forces(l):
    @T.macro
    def apply(
        Statics,
        Workspace,
        Dofs,
        Forces,
        first,
        links,
        gen0,
        first_dof,
        capacity,
        stride,
        batch,
        dt,
    ):
        for k in T.serial(links):
            link = first + k
            locked = ls_int(Statics, link, "locked_axes", stride, batch, l)
            aid = ls_int(Statics, link, "assembly_id", stride, batch, l)
            curr = T.alloc_var("int32", init=0)
            for axis in T.unroll(6):
                if (locked & (1 << axis)) == 0:
                    d = aid + curr
                    ix = (first_dof + d) * stride + batch
                    spring = f32(Dofs, ix + 3 * capacity * stride)
                    if spring != 0.0:
                        q = f32(Workspace, ws_coord(link, axis, stride, batch, l))
                        rest = f32(Dofs, ix + 4 * capacity * stride)
                        force = (
                            f32(Forces, gen0 + d)
                            - spring * (q - rest)
                            - spring * dt * f32(Dofs, ix)
                        )
                        Forces[gen0 + d] = T.reinterpret(force, "uint32")
                    curr += 1

    return apply


def link_wrench(l):
    inertia_at = ws_world_inertia(l)

    @T.macro
    def compute(Statics, Workspace, Gravity, first, k, stride, batch, force, torque):
        link = first + k
        jl, ja, omega = (
            T.alloc_local((3,), "float32"),
            T.alloc_local((3,), "float32"),
            T.alloc_local((3,), "float32"),
        )
        s02, s23 = T.alloc_local((3,), "float32"), T.alloc_local((3,), "float32")
        ws_load(Workspace, ws_word(link, l["ws_joint_vel"], stride, batch, l), jl, 3)
        ws_load(
            Workspace, ws_word(link, l["ws_joint_vel"] + 1, stride, batch, l), ja, 3
        )
        ws_load(
            Workspace, ws_word(link, l["ws_rb_vels"] + 1, stride, batch, l), omega, 3
        )
        ws_load(Workspace, ws_word(link, l["ws_shift02"], stride, batch, l), s02, 3)
        ws_load(Workspace, ws_word(link, l["ws_shift23"], stride, batch, l), s23, 3)
        al, aa = T.alloc_local((3,), "float32"), T.alloc_local((3,), "float32")
        tmp, term = T.alloc_local((3,), "float32"), T.alloc_local((3,), "float32")
        for j in T.unroll(3):
            al[j], aa[j] = 0.0, 0.0
        if k != 0:
            parent = first + ls_int(Statics, link, "parent_link_id", stride, batch, l)
            pw, pa = T.alloc_local((3,), "float32"), T.alloc_local((3,), "float32")
            ws_load(
                Workspace, ws_word(parent, l["ws_kin_acc"], stride, batch, l), al, 3
            )
            ws_load(
                Workspace, ws_word(parent, l["ws_kin_acc"] + 1, stride, batch, l), pa, 3
            )
            ws_load(
                Workspace, ws_word(parent, l["ws_rb_vels"] + 1, stride, batch, l), pw, 3
            )
            cross(pw, jl, term)
            for j in T.unroll(3):
                al[j] += 2.0 * term[j]
            cross(pw, ja, term)
            for j in T.unroll(3):
                aa[j] = pa[j] + term[j]
            cross(pw, s02, tmp)
            cross(pw, tmp, term)
            for j in T.unroll(3):
                al[j] += term[j]
            cross(pa, s02, term)
            for j in T.unroll(3):
                al[j] += term[j]
        cross(omega, s23, tmp)
        cross(omega, tmp, term)
        for j in T.unroll(3):
            al[j] += term[j]
        cross(aa, s23, term)
        for j in T.unroll(3):
            al[j] += term[j]
        ws_set_vec(Workspace, ws_word(link, l["ws_kin_acc"], stride, batch, l), al)
        ws_set_vec(Workspace, ws_word(link, l["ws_kin_acc"] + 1, stride, batch, l), aa)
        im = ls_float(Statics, link, l["inv_mass"], stride, batch, l)
        for j in T.unroll(3):
            force[j], torque[j] = 0.0, 0.0
        if im != 0.0:
            mass = 1.0 / im
            inertia = T.alloc_local((3, 3), "float32")
            inertia_at(Statics, Workspace, link, stride, batch, inertia)
            for j in T.unroll(3):
                tmp[j] = (
                    inertia[0, j] * omega[0]
                    + inertia[1, j] * omega[1]
                    + inertia[2, j] * omega[2]
                )
            cross(omega, tmp, term)
            ext = ws_word(link, l["ws_ext_force"], stride, batch, l)
            ext_t = ws_word(link, l["ws_ext_torque"], stride, batch, l)
            scale = f32(Workspace, ext + 3)
            for j in T.unroll(3):
                i_acc = (
                    inertia[0, j] * aa[0]
                    + inertia[1, j] * aa[1]
                    + inertia[2, j] * aa[2]
                )
                force[j] = (
                    f32(Gravity, j) * (mass * scale)
                    + f32(Workspace, ext + j)
                    - al[j] * mass
                )
                torque[j] = f32(Workspace, ext_t + j) - term[j] - i_acc

    return compute
