"""Multibody PGS, with ordered scalar rows and parallel generalized-velocity updates."""

import tilelang.language as T
from kernel_support import f32


def solve_joint_rows(layout, use_bias):
    row, kinds = layout["joint_row"], layout["joint_kinds"]
    rhs_field = row["rhs"] if use_bias else row["rhs_wo_bias"]

    @T.macro
    def sweep(Rows, Columns, v, delta, lane, n, start, cols, slots, capacity):
        for s in T.serial(slots):
            rw = (start + s) * layout["joint_row_words"]
            if lane == 0:
                delta[0] = 0.0
                kind = Rows[rw + row["kind"]]
                if (
                    kind == kinds["motor"]
                    or kind == kinds["limit"]
                    or kind == kinds["coupling"]
                    or kind == kinds["friction"]
                ):
                    d = T.cast(Rows[rw + row["dof_id"]], "int32")
                    d2 = T.cast(Rows[rw + row["dof2_id"]], "int32")
                    jd = v[d] - f32(Rows, rw + row["coupling_coeff"]) * v[d2]
                    impulse = f32(Rows, rw + row["impulse"])
                    raw = impulse + f32(Rows, rw + row["inv_lhs"]) * (
                        jd
                        + f32(Rows, rw + rhs_field)
                        - f32(Rows, rw + row["cfm_gain"]) * impulse
                    )
                    updated = T.min(
                        T.max(raw, f32(Rows, rw + row["impulse_lo"])),
                        f32(Rows, rw + row["impulse_hi"]),
                    )
                    Rows[rw + row["impulse"]] = T.reinterpret(updated, "uint32")
                    delta[0] = updated - impulse
            T.sync_threads()
            if lane < n and delta[0] != 0.0:
                v[lane] -= delta[0] * f32(Columns, cols + s * capacity + lane)
            T.sync_threads()

    return sweep


def solve_contact_rows(l, bias, friction_in_bias):
    r, vw = l["contact_row"], l["velocity_words"]
    rw = l["contact_row_words"]
    rhs = r["rhs"] if bias else r["rhs_wo_bias"]

    @T.macro
    def sweep(Contacts, Columns, FreeVel, v, delta, lane, n, start, count, cap):
        # A manifold point always emits a normal followed by both tangents.
        for point in T.serial(count // 3):
            for tangent in T.unroll(2 if not bias or friction_in_bias else 1):
                slot = start + 3 * point + tangent
                if lane == 0:
                    raw = T.alloc_local((2,), "float32")
                    old = T.alloc_local((2,), "float32")
                    for axis in T.unroll(1 + tangent):
                        base = (slot + axis) * rw
                        dst = (slot + axis) * 2 * cap
                        jd = T.alloc_var("float32", init=0.0)
                        for k in T.serial(n):
                            jd += f32(Columns, dst + k) * v[k]
                        free = Contacts[base + r["free_body_id"]]
                        if free != T.uint32(0xFFFFFFFF):
                            ix = T.cast(free, "int32") * vw
                            lin, ang = (
                                T.alloc_var("float32", init=0.0),
                                T.alloc_var("float32", init=0.0),
                            )
                            for k in T.unroll(3):
                                lin += f32(Contacts, base + r["lin_jac"] + k) * f32(
                                    FreeVel, ix + l["velocity"]["linear"] + k
                                )
                                ang += f32(Contacts, base + r["ang_jac"] + k) * f32(
                                    FreeVel, ix + l["velocity"]["angular"] + k
                                )
                            jd += lin + ang
                        cfm = (
                            f32(Contacts, base + r["cfm_factor"])
                            if bias and tangent == 0
                            else T.float32(1.0)
                        )
                        old[axis] = f32(Contacts, base + r["impulse"])
                        raw[axis] = cfm * (
                            old[axis]
                            - f32(Contacts, base + r["inv_lhs"])
                            * (jd + f32(Contacts, base + rhs))
                        )
                    if tangent == 0:
                        raw[0] = T.max(raw[0], 0.0)
                    else:
                        limit = f32(Contacts, slot * rw + r["friction_coeff"]) * f32(
                            Contacts, (slot - 1) * rw + r["impulse"]
                        )
                        squared = raw[0] * raw[0] + raw[1] * raw[1]
                        if squared > limit * limit and squared > 0.0:
                            scale = limit / T.sqrt(squared)
                            raw[0] *= scale
                            raw[1] *= scale
                    for axis in T.unroll(1 + tangent):
                        base = (slot + axis) * rw
                        dx = raw[axis] - old[axis]
                        delta[axis] = dx
                        Contacts[base + r["impulse"]] = T.reinterpret(
                            raw[axis], "uint32"
                        )
                        free = Contacts[base + r["free_body_id"]]
                        if dx != 0.0 and free != T.uint32(0xFFFFFFFF):
                            ix = T.cast(free, "int32") * vw
                            im = f32(Contacts, base + r["free_body_im"])
                            for k in T.unroll(3):
                                iv, iw = (
                                    ix + l["velocity"]["linear"] + k,
                                    ix + l["velocity"]["angular"] + k,
                                )
                                a = f32(Contacts, base + r["ii_ang_jac"] + k)
                                if im != 0.0:
                                    FreeVel[iv] = T.reinterpret(
                                        f32(FreeVel, iv)
                                        + f32(Contacts, base + r["lin_jac"] + k)
                                        * (im * dx),
                                        "uint32",
                                    )
                                if a != 0.0:
                                    FreeVel[iw] = T.reinterpret(
                                        f32(FreeVel, iw) + a * dx, "uint32"
                                    )
                T.sync_threads()
                if lane < n:
                    for axis in T.unroll(1 + tangent):
                        if delta[axis] != 0.0:
                            v[lane] += delta[axis] * f32(
                                Columns, (slot + axis) * 2 * cap + cap + lane
                            )
                T.sync_threads()

    return sweep
