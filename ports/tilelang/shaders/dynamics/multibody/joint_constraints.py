"""Reduced-coordinate motor, limit, coupling and dry-friction row assembly."""

import tilelang.language as T
from kernel_support import f32

from shaders.dynamics.joint import motor_coefficients
from shaders.utils.linalg import lu_solve_in_place

from .link_static_soa import ls_float, ls_int, ls_word_index
from .ws_soa import ws_coord


def gpu_mb_init_joint_constraints(l):
    row, kind, mbinfo, b = l["joint_row"], l["joint_kinds"], l["mb"], l["batch"]
    motor, lim, coupling, soft = l["motor"], l["limit"], l["coupling"], l["softness"]

    @T.macro
    def emit(
        Rows,
        slot,
        dof,
        tag,
        extra,
        dof2,
        extra2,
        rhs,
        unbiased,
        lo,
        hi,
        cfm,
        gain,
        coeff,
        offset,
    ):
        base = slot * l["joint_row_words"]
        for j in T.serial(l["joint_row_words"]):
            Rows[base + j] = T.uint32(0)
        Rows[base + row["dof_id"]] = T.cast(dof, "uint32")
        Rows[base + row["kind"]] = T.cast(tag, "uint32")
        Rows[base + row["_kind_extra"]] = T.cast(extra, "uint32")
        Rows[base + row["dof2_id"]] = T.cast(dof2, "uint32")
        Rows[base + row["_kind_extra2"]] = T.cast(extra2, "uint32")
        Rows[base + row["rhs"]] = T.reinterpret(T.float32(rhs), "uint32")
        Rows[base + row["rhs_wo_bias"]] = T.reinterpret(T.float32(unbiased), "uint32")
        Rows[base + row["impulse_lo"]] = T.reinterpret(T.float32(lo), "uint32")
        Rows[base + row["impulse_hi"]] = T.reinterpret(T.float32(hi), "uint32")
        Rows[base + row["cfm_coeff"]] = T.reinterpret(T.float32(cfm), "uint32")
        Rows[base + row["cfm_gain"]] = T.reinterpret(T.float32(gain), "uint32")
        Rows[base + row["coupling_coeff"]] = T.reinterpret(T.float32(coeff), "uint32")
        Rows[base + row["coupling_offset"]] = T.reinterpret(T.float32(offset), "uint32")

    @T.macro
    def one(
        Infos,
        Statics,
        Workspace,
        Dofs,
        Rows,
        Couplings,
        Delay,
        Softness,
        BatchIds,
        mb,
        stride,
        batch,
    ):
        first = T.cast(Infos[mb + mbinfo["first_link"]], "int32")
        links = T.cast(Infos[mb + mbinfo["num_links"]], "int32")
        n = T.cast(Infos[mb + mbinfo["ndofs"]], "int32")
        first_dof = T.cast(Infos[mb + mbinfo["first_dof"]], "int32")
        limit = T.cast(Infos[mb + mbinfo["max_constraints"]], "int32")
        start = batch * T.cast(
            BatchIds[b["mb_joint_constraints_batch_capacity"]], "int32"
        ) + T.cast(Infos[mb + mbinfo["first_constraint"]], "int32")
        dbase = batch * (2 + T.cast(BatchIds[b["links_batch_capacity"]], "int32"))
        capacity = T.cast(BatchIds[b["dof_batch_capacity"]], "int32")
        dt = f32(Softness, soft["dt"])
        erp = f32(Softness, soft["joint_erp_inv_dt"])
        cfm = f32(Softness, soft["joint_cfm_coeff"])
        inv_dt = T.if_then_else(dt != 0.0, 1.0 / dt, 0.0)
        max_flt = T.reinterpret(T.uint32(l["max_float_bits"]), "float32")
        slot = T.alloc_var("int32", init=0)
        if n != 0:
            for s in T.serial(limit):
                Rows[(start + s) * l["joint_row_words"] + row["kind"]] = T.uint32(0)
                Rows[(start + s) * l["joint_row_words"] + row["impulse"]] = T.uint32(0)
            for k in T.serial(links):
                link = first + k
                locked = ls_int(Statics, link, "locked_axes", stride, batch, l)
                limits = ls_int(Statics, link, "limit_axes", stride, batch, l) & ~locked
                motors = ls_int(Statics, link, "motor_axes", stride, batch, l) & ~locked
                if (limits | motors) != 0 and ls_int(
                    Statics, link, "kinematic", stride, batch, l
                ) == 0:
                    dof = T.alloc_var(
                        "int32",
                        init=ls_int(Statics, link, "assembly_id", stride, batch, l),
                    )
                    for axis in T.serial(6):
                        if (locked & (1 << axis)) == 0:
                            pos = f32(Workspace, ws_coord(link, axis, stride, batch, l))
                            has_limit = (limits & (1 << axis)) != 0
                            lw = l["limits"] + axis * l["limit_words"]
                            lo = ls_float(
                                Statics, link, lw + lim["min"], stride, batch, l
                            )
                            hi = ls_float(
                                Statics, link, lw + lim["max"], stride, batch, l
                            )
                            # Linear rows put motors first. Angular rows put limits first.
                            for pass_id in T.unroll(2):
                                is_motor = (axis < 3 and pass_id == 0) or (
                                    axis >= 3 and pass_id == 1
                                )
                                if (
                                    is_motor
                                    and (motors & (1 << axis)) != 0
                                    and slot < limit
                                ):
                                    mw = l["motors"] + axis * l["motor_words"]
                                    coeffs = T.alloc_local((3,), "float32")
                                    stiffness = ls_float(
                                        Statics,
                                        link,
                                        mw + motor["stiffness"],
                                        stride,
                                        batch,
                                        l,
                                    )
                                    damping = ls_float(
                                        Statics,
                                        link,
                                        mw + motor["damping"],
                                        stride,
                                        batch,
                                        l,
                                    )
                                    model = Statics[
                                        ls_word_index(
                                            link, mw + motor["model"], stride, batch, l
                                        )
                                    ]
                                    motor_coefficients(
                                        dt, stiffness, damping, model, coeffs
                                    )
                                    target = T.if_then_else(
                                        f32(Delay, dbase) <= f32(Delay, dbase + 1),
                                        f32(Delay, dbase + 2 + link),
                                        ls_float(
                                            Statics,
                                            link,
                                            mw + motor["target_pos"],
                                            stride,
                                            batch,
                                            l,
                                        ),
                                    )
                                    tv = ls_float(
                                        Statics,
                                        link,
                                        mw + motor["target_vel"],
                                        stride,
                                        batch,
                                        l,
                                    )
                                    vel = T.if_then_else(
                                        has_limit,
                                        T.min(
                                            T.max(tv, (lo - pos) * inv_dt),
                                            (hi - pos) * inv_dt,
                                        ),
                                        tv,
                                    )
                                    rhs = (
                                        T.if_then_else(
                                            coeffs[0] != 0.0,
                                            (pos - target) * coeffs[0],
                                            0.0,
                                        )
                                        - vel
                                    )
                                    impulse = (
                                        ls_float(
                                            Statics,
                                            link,
                                            mw + motor["max_force"],
                                            stride,
                                            batch,
                                            l,
                                        )
                                        * dt
                                    )
                                    emit(
                                        Rows,
                                        start + slot,
                                        dof,
                                        kind["motor"],
                                        k | (axis << 16),
                                        0,
                                        0,
                                        rhs,
                                        rhs,
                                        -impulse,
                                        impulse,
                                        coeffs[1],
                                        coeffs[2],
                                        0.0,
                                        0.0,
                                    )
                                    slot += 1
                                if not is_motor and has_limit and slot < limit:
                                    tag = T.if_then_else(
                                        pos < lo or pos > hi,
                                        kind["limit"],
                                        kind["inactive_limit"],
                                    )
                                    rhs = (
                                        T.max(pos - hi, 0.0) - T.max(lo - pos, 0.0)
                                    ) * erp
                                    emit(
                                        Rows,
                                        start + slot,
                                        dof,
                                        tag,
                                        k | (axis << 16),
                                        0,
                                        0,
                                        rhs,
                                        0.0,
                                        T.if_then_else(pos < lo, -max_flt, 0.0),
                                        T.if_then_else(pos > hi, max_flt, 0.0),
                                        cfm,
                                        0.0,
                                        0.0,
                                        0.0,
                                    )
                                    slot += 1
                            dof += 1
            coupling_base = batch * T.cast(
                BatchIds[b["mb_dof_couplings_batch_capacity"]], "int32"
            ) + T.cast(Infos[mb + mbinfo["first_coupling"]], "int32")
            for ci in T.serial(T.cast(Infos[mb + mbinfo["num_couplings"]], "int32")):
                if slot < limit:
                    cw = (coupling_base + ci) * l["coupling_words"]
                    a = T.cast(Couplings[cw + coupling["link_axis1"]], "int32")
                    z = T.cast(Couplings[cw + coupling["link_axis2"]], "int32")
                    qa = f32(
                        Workspace,
                        ws_coord(first + (a & 65535), a >> 16, stride, batch, l),
                    )
                    qz = f32(
                        Workspace,
                        ws_coord(first + (z & 65535), z >> 16, stride, batch, l),
                    )
                    coeff = f32(Couplings, cw + coupling["coeff"])
                    offset = f32(Couplings, cw + coupling["offset"])
                    emit(
                        Rows,
                        start + slot,
                        Couplings[cw + coupling["dof2"]],
                        kind["coupling"],
                        z,
                        Couplings[cw + coupling["dof1"]],
                        a,
                        (qz - coeff * qa - offset) * erp,
                        0.0,
                        -max_flt,
                        max_flt,
                        0.0,
                        0.0,
                        coeff,
                        offset,
                    )
                    slot += 1
            for d in T.serial(n):
                ix = (first_dof + d) * stride + batch
                loss = f32(Dofs, ix + 6 * capacity * stride)
                if (
                    loss > 0.0
                    and f32(Dofs, ix + 5 * capacity * stride) == 0.0
                    and slot < limit
                ):
                    emit(
                        Rows,
                        start + slot,
                        d,
                        kind["friction"],
                        0,
                        0,
                        0,
                        0.0,
                        0.0,
                        -loss * dt,
                        loss * dt,
                        cfm,
                        0.0,
                        0.0,
                        0.0,
                    )
                    slot += 1

    return one


def gpu_mb_finalize_joint_constraints(l):
    row = l["joint_row"]

    @T.macro
    def finalize(Rows, Columns, Matrices, Pivots, slot, col, mat0, piv0, n):
        rw = slot * l["joint_row_words"]
        if Rows[rw + row["kind"]] != 0:
            d = T.cast(Rows[rw + row["dof_id"]], "int32")
            d2 = T.cast(Rows[rw + row["dof2_id"]], "int32")
            coeff = f32(Rows, rw + row["coupling_coeff"])
            for i in T.serial(n):
                x = T.if_then_else(i == d, 1.0, 0.0) - T.if_then_else(
                    i == d2, coeff, 0.0
                )
                Columns[col + i] = T.reinterpret(x, "uint32")
            lu_solve_in_place(Matrices, mat0, Pivots, piv0, Columns, col, n)
            lhs = f32(Columns, col + d) - coeff * f32(Columns, col + d2)
            gain = lhs * f32(Rows, rw + row["cfm_coeff"]) + f32(
                Rows, rw + row["cfm_gain"]
            )
            Rows[rw + row["cfm_gain"]] = T.reinterpret(gain, "uint32")
            Rows[rw + row["inv_lhs"]] = T.reinterpret(
                T.if_then_else(lhs + gain != 0.0, 1.0 / (lhs + gain), 0.0), "uint32"
            )

    return finalize
