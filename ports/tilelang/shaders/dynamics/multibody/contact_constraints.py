"""Articulated contact Jacobians and effective masses in native row and column storage."""

import tilelang.language as T
from kernel_support import cross, dot, f32, quat_rotate

from shaders.utils.linalg import lu_solve_in_place

from .link_static_soa import ls_int
from .ws_soa import ws_word


def mb_contact_owner(l, scene):
    m, contact = l["mb"], scene["contact"]

    @T.macro
    def owner(Manifolds, BodyToLink, Infos, slot, stride, out):
        rw = slot * scene["contact_words"]
        out[0] = -1
        if Manifolds[rw + contact["contact"] + scene["manifold"]["len"]] != 0:
            a = T.cast(Manifolds[rw + contact["bodies"]], "int32")
            b = T.cast(Manifolds[rw + contact["bodies"] + 1], "int32")
            am, bm = BodyToLink[2 * a], BodyToLink[2 * b]
            al, bl = (
                T.cast(BodyToLink[2 * a + 1], "int32"),
                T.cast(BodyToLink[2 * b + 1], "int32"),
            )
            on_a = am != T.uint32(0xFFFFFFFF)
            on_b = bm != T.uint32(0xFFFFFFFF)
            self_contact = on_a and on_b
            if (on_a or on_b) and (not self_contact or (am == bm and al != bl)):
                mb = T.cast(T.if_then_else(on_a, am, bm), "int32") * stride + a % stride
                if Infos[mb * l["mb_words"] + m["ndofs"]] != 0 and (
                    not self_contact
                    or Infos[mb * l["mb_words"] + m["self_contacts_enabled"]] != 0
                ):
                    out[0] = mb
                    out[1] = T.if_then_else(on_a, al, bl)
                    out[2] = T.if_then_else(self_contact, bl, -1)
                    out[3] = T.if_then_else(on_a, 1, 0)

    return owner


def gpu_mb_init_contact_constraints(l, scene):
    """Freeze both anchors on the first substep, as in the native 3D emitter."""
    m, r, soft = l["mb"], l["contact_row"], l["softness"]
    im, mf, mp = scene["contact"], scene["manifold"], scene["manifold_point"]

    @T.macro
    def emit(
        Manifolds,
        ColliderPoses,
        SolverPoses,
        WorldMass,
        Workspace,
        Infos,
        Index,
        ContactRows,
        Softness,
        idx,
        stride,
    ):
        mb = idx * l["mb_words"]
        first = T.cast(Infos[mb + m["first_link"]], "int32")
        start = T.cast(Infos[mb + m["contact_constraint_start"]], "int32")
        room = T.cast(Infos[mb + m["contact_constraint_count"]], "int32")
        entries = T.cast(Infos[mb + m["contact_index_len"]], "int32")
        base = T.cast(Infos[mb + m["contact_index_start"]], "int32")
        env = idx % stride
        used = T.alloc_var("int32", init=0)
        for entry in T.serial(entries):
            e = 4 * (base + entry)
            slot = T.cast(Index[e], "int32") * scene["contact_words"]
            length = T.cast(Manifolds[slot + im["contact"] + mf["len"]], "int32")
            if used + length * 3 > room:
                break
            link_a, link_b = (
                T.cast(Index[e + 1], "int32"),
                T.cast(Index[e + 2], "int32"),
            )
            self_contact = Index[e + 2] != T.uint32(0xFFFFFFFF)
            side = T.cast(Index[e + 3], "int32")
            free = T.if_then_else(
                self_contact, -1, T.cast(Manifolds[slot + im["bodies"] + side], "int32")
            )
            pa = (
                T.cast(Manifolds[slot + im["colliders"]], "int32") * scene["pose_words"]
            )
            qa, qb, qc = (
                T.alloc_local((4,), "float32"),
                T.alloc_local((4,), "float32"),
                T.alloc_local((4,), "float32"),
            )
            ta, tb, tc = (
                T.alloc_local((3,), "float32"),
                T.alloc_local((3,), "float32"),
                T.alloc_local((3,), "float32"),
            )
            com_a, com_b = (
                T.alloc_local((3,), "float32"),
                T.alloc_local((3,), "float32"),
            )
            an = T.alloc_local((3,), "float32")
            wn = T.alloc_local((3,), "float32")
            wm = T.max(free, 0) * scene["world_words"]
            for k in T.unroll(4):
                qc[k] = f32(ColliderPoses, pa + scene["pose_rotation"] + k)
                qa[k] = f32(
                    Workspace, ws_word(first + link_a, l["ws_ltw"], stride, env, l) + k
                )
                if self_contact:
                    qb[k] = f32(
                        Workspace,
                        ws_word(first + link_b, l["ws_ltw"], stride, env, l) + k,
                    )
                else:
                    qb[k] = f32(
                        SolverPoses,
                        free * scene["pose_words"] + scene["pose_rotation"] + k,
                    )
            for k in T.unroll(3):
                tc[k] = f32(ColliderPoses, pa + scene["pose_translation"] + k)
                ta[k] = f32(
                    Workspace,
                    ws_word(first + link_a, l["ws_ltw"] + 1, stride, env, l) + k,
                )
                com_a[k] = f32(
                    Workspace,
                    ws_word(first + link_a, l["ws_world_com"], stride, env, l) + k,
                )
                if self_contact:
                    tb[k] = f32(
                        Workspace,
                        ws_word(first + link_b, l["ws_ltw"] + 1, stride, env, l) + k,
                    )
                    com_b[k] = f32(
                        Workspace,
                        ws_word(first + link_b, l["ws_world_com"], stride, env, l) + k,
                    )
                else:
                    tb[k] = f32(
                        SolverPoses,
                        free * scene["pose_words"] + scene["pose_translation"] + k,
                    )
                    com_b[k] = tb[k]
                an[k] = f32(Manifolds, slot + im["contact"] + mf["normal_a"] + k)
            quat_rotate(qc, an, wn)
            normal, t0, t1 = (
                T.alloc_local((3,), "float32"),
                T.alloc_local((3,), "float32"),
                T.alloc_local((3,), "float32"),
            )
            for k in T.unroll(3):
                normal[k] = T.if_then_else(side != 0 or self_contact, -wn[k], wn[k])
            sign = T.if_then_else(normal[2] < 0.0, -1.0, 1.0)
            a = -1.0 / (sign + normal[2])
            t0[0], t0[1], t0[2] = (
                normal[0] * normal[1] * a,
                sign + normal[1] * normal[1] * a,
                -normal[1],
            )
            cross(normal, t0, t1)
            contact_is_static = (
                not self_contact
                and f32(WorldMass, wm + scene["world_inv_mass"]) == 0.0
                and f32(WorldMass, wm + scene["world_inv_mass"] + 1) == 0.0
                and f32(WorldMass, wm + scene["world_inv_mass"] + 2) == 0.0
            )
            erp = T.if_then_else(
                contact_is_static,
                f32(Softness, soft["static_erp_inv_dt"]),
                f32(Softness, soft["erp_inv_dt"]),
            )
            cfm = T.if_then_else(
                contact_is_static,
                f32(Softness, soft["static_cfm_factor"]),
                f32(Softness, soft["cfm_factor"]),
            )
            for point in T.serial(length):
                p = (
                    slot
                    + im["contact"]
                    + mf["points_a"]
                    + point * scene["manifold_point_words"]
                )
                dist = f32(Manifolds, p + mp["dist"])
                local, world = (
                    T.alloc_local((3,), "float32"),
                    T.alloc_local((3,), "float32"),
                )
                for k in T.unroll(3):
                    local[k] = f32(Manifolds, p + mp["pt"] + k) + an[k] * (dist * 0.5)
                quat_rotate(qc, local, world)
                shift_a, shift_b = (
                    T.alloc_local((3,), "float32"),
                    T.alloc_local((3,), "float32"),
                )
                anchor_a, anchor_b = (
                    T.alloc_local((3,), "float32"),
                    T.alloc_local((3,), "float32"),
                )
                for k in T.unroll(3):
                    world[k] += tc[k]
                for body in T.unroll(2):
                    inv = T.alloc_local((4,), "float32")
                    for k in T.unroll(3):
                        inv[k] = -qa[k] if body == 0 else -qb[k]
                        local[k] = world[k] - (ta[k] if body == 0 else tb[k])
                    inv[3] = qa[3] if body == 0 else qb[3]
                    if body == 0:
                        quat_rotate(inv, local, anchor_a)
                    else:
                        quat_rotate(inv, local, anchor_b)
                p1, p2 = T.alloc_local((3,), "float32"), T.alloc_local((3,), "float32")
                quat_rotate(qa, anchor_a, p1)
                quat_rotate(qb, anchor_b, p2)
                for k in T.unroll(3):
                    p1[k] += ta[k]
                    p2[k] += tb[k]
                    shift_a[k] = p1[k] - com_a[k]
                    shift_b[k] = p2[k] - com_b[k]
                    local[k] = p1[k] - p2[k]
                gap = dist + dot(local, normal)
                limit = f32(Softness, soft["max_corr_velocity"])
                unbiased = T.max(0.0, gap) * f32(Softness, soft["inv_dt"])
                bias = T.min(0.0, T.max(-limit, erp * gap))
                for axis in T.unroll(3):
                    rw = (start + used + axis) * l["contact_row_words"]
                    direction, opposite = (
                        T.alloc_local((3,), "float32"),
                        T.alloc_local((3,), "float32"),
                    )
                    tor_a, tor_b = (
                        T.alloc_local((3,), "float32"),
                        T.alloc_local((3,), "float32"),
                    )
                    for k in T.unroll(3):
                        direction[k] = (
                            normal[k] if axis == 0 else (t0[k] if axis == 1 else t1[k])
                        )
                        opposite[k] = -direction[k]
                    cross(shift_a, direction, tor_a)
                    cross(shift_b, opposite, tor_b)
                    for k in T.serial(l["contact_row_words"]):
                        ContactRows[rw + k] = T.uint32(0)
                    ContactRows[rw + r["multibody_id"]] = T.cast(
                        idx // stride, "uint32"
                    )
                    ContactRows[rw + r["link_id"]] = T.cast(link_a, "uint32")
                    ContactRows[rw + r["link_id_b"]] = T.cast(link_b, "uint32")
                    ContactRows[rw + r["free_body_id"]] = T.cast(free, "uint32")
                    ContactRows[rw + r["kind"]] = T.uint32(
                        l["contact_kinds"]["normal"]
                        if axis == 0
                        else l["contact_kinds"]["tangent"]
                    )
                    ContactRows[rw + r["normal_constraint_slot"]] = T.cast(
                        used, "uint32"
                    )
                    ContactRows[rw + r["friction_coeff"]] = Manifolds[
                        slot + im["friction"]
                    ]
                    ContactRows[rw + r["restitution"]] = Manifolds[
                        slot + im["restitution"]
                    ]
                    ContactRows[rw + r["cfm_factor"]] = T.reinterpret(cfm, "uint32")
                    ContactRows[rw + r["base_dist"]] = T.reinterpret(dist, "uint32")
                    if axis == 0:
                        ContactRows[rw + r["rhs"]] = T.reinterpret(
                            unbiased + bias, "uint32"
                        )
                        ContactRows[rw + r["rhs_wo_bias"]] = T.reinterpret(
                            unbiased, "uint32"
                        )
                    if not self_contact:
                        ContactRows[rw + r["free_body_im"]] = WorldMass[
                            wm + scene["world_inv_mass"]
                        ]
                    for k in T.unroll(3):
                        ContactRows[rw + r["lin_jac"] + k] = T.reinterpret(
                            opposite[k], "uint32"
                        )
                        ContactRows[rw + r["torque_a"] + k] = T.reinterpret(
                            tor_a[k], "uint32"
                        )
                        ContactRows[rw + r["local_p1"] + k] = T.reinterpret(
                            anchor_a[k], "uint32"
                        )
                        ContactRows[rw + r["local_p2"] + k] = T.reinterpret(
                            anchor_b[k], "uint32"
                        )
                        if self_contact:
                            ContactRows[rw + r["torque_b"] + k] = T.reinterpret(
                                tor_b[k], "uint32"
                            )
                        else:
                            ContactRows[rw + r["ang_jac"] + k] = T.reinterpret(
                                tor_b[k], "uint32"
                            )
                            z = T.alloc_var("float32", init=0.0)
                            for h in T.unroll(3):
                                z += (
                                    f32(
                                        WorldMass,
                                        wm + scene["world_inertia"] + 4 * h + k,
                                    )
                                    * tor_b[h]
                                )
                            ContactRows[rw + r["ii_ang_jac"] + k] = T.reinterpret(
                                z, "uint32"
                            )
                used += 3
        Infos[mb + m["contact_constraint_count"]] = T.cast(used, "uint32")

    return emit


def fill_contact_jac_row(l):
    r = l["contact_row"]

    @T.macro
    def fill(Jacobians, Contacts, ContactColumns, rw, jac0, dst, n, second):
        link = T.cast(
            Contacts[rw + (r["link_id_b"] if second else r["link_id"])], "int32"
        )
        torque = r["torque_b"] if second else r["torque_a"]
        for d in T.serial(n):
            j = jac0 + (link * n + d) * 6
            value = T.alloc_var("float32", init=0.0)
            for k in T.unroll(3):
                force = f32(Contacts, rw + r["lin_jac"] + k)
                value += (force if second else -force) * f32(Jacobians, j + k)
            for k in T.unroll(3):
                value += f32(Contacts, rw + torque + k) * f32(Jacobians, j + 3 + k)
            if second:
                value += f32(ContactColumns, dst + d)
            ContactColumns[dst + d] = T.reinterpret(value, "uint32")

    return fill


def gpu_mb_finalize_contact_constraints(l):
    r, fill = l["contact_row"], fill_contact_jac_row(l)

    @T.macro
    def finalize(
        Contacts,
        ContactColumns,
        Jacobians,
        Matrices,
        Pivots,
        Statics,
        slot,
        jac0,
        mat0,
        piv0,
        first,
        links,
        n,
        cap,
        stride,
        env,
    ):
        rw, dst = slot * l["contact_row_words"], slot * 2 * cap
        response = dst + cap
        self_contact = Contacts[rw + r["free_body_id"]] == T.uint32(0xFFFFFFFF)
        fill(Jacobians, Contacts, ContactColumns, rw, jac0, dst, n, False)
        if self_contact:
            fill(Jacobians, Contacts, ContactColumns, rw, jac0, dst, n, True)
        for d in T.serial(n):
            ContactColumns[response + d] = ContactColumns[dst + d]
        lu_solve_in_place(Matrices, mat0, Pivots, piv0, ContactColumns, response, n)
        for k in T.serial(links):
            if ls_int(Statics, first + k, "kinematic", stride, env, l) != 0:
                base = ls_int(Statics, first + k, "assembly_id", stride, env, l)
                for d in T.serial(ls_int(Statics, first + k, "ndofs", stride, env, l)):
                    ContactColumns[response + base + d] = 0
        inv_r = T.alloc_var("float32", init=0.0)
        for d in T.serial(n):
            inv_r += f32(ContactColumns, dst + d) * f32(ContactColumns, response + d)
        if not self_contact:
            free = T.alloc_var("float32", init=0.0)
            for k in T.unroll(3):
                free += f32(Contacts, rw + r["ang_jac"] + k) * f32(
                    Contacts, rw + r["ii_ang_jac"] + k
                )
            inv_r += f32(Contacts, rw + r["free_body_im"]) + free
        Contacts[rw + r["inv_lhs"]] = T.reinterpret(
            T.if_then_else(inv_r > 0.0, 1.0 / inv_r, 0.0), "uint32"
        )

    return finalize


def gpu_mb_transfer_contact_warmstart(l):
    r, w = l["contact_row"], l["contact_row_words"]

    @T.macro
    def transfer(New, Old, slot, old_start, old_count, coefficient):
        rw = slot * w
        best = T.alloc_var("int32", init=-1)
        distance = T.alloc_var("float32", init=0.1 * 0.1)
        for point in T.serial(old_count // 3):
            ow = (old_start + 3 * point) * w
            if (
                New[rw + r["link_id"]] == Old[ow + r["link_id"]]
                and New[rw + r["link_id_b"]] == Old[ow + r["link_id_b"]]
                and New[rw + r["free_body_id"]] == Old[ow + r["free_body_id"]]
            ):
                a, b = T.alloc_local((3,), "float32"), T.alloc_local((3,), "float32")
                for k in T.unroll(3):
                    a[k] = f32(New, rw + r["local_p1"] + k) - f32(
                        Old, ow + r["local_p1"] + k
                    )
                    b[k] = f32(New, rw + r["local_p2"] + k) - f32(
                        Old, ow + r["local_p2"] + k
                    )
                sq = T.max(dot(a, a), dot(b, b))
                if sq < distance:
                    distance = sq
                    best = ow
        if best >= 0:
            New[rw + r["impulse"]] = T.reinterpret(
                f32(Old, best + r["impulse"]) * coefficient, "uint32"
            )
            world = T.alloc_local((3,), "float32")
            for k in T.unroll(3):
                world[k] = (
                    -f32(Old, best + w + r["lin_jac"] + k)
                    * f32(Old, best + w + r["impulse"])
                    - f32(Old, best + 2 * w + r["lin_jac"] + k)
                    * f32(Old, best + 2 * w + r["impulse"])
                ) * coefficient
            for t in T.unroll(2):
                base = rw + (1 + t) * w
                tangent = T.alloc_local((3,), "float32")
                for k in T.unroll(3):
                    tangent[k] = -f32(New, base + r["lin_jac"] + k)
                New[base + r["impulse"]] = T.reinterpret(dot(world, tangent), "uint32")

    return transfer
