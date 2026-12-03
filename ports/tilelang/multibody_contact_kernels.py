"""Native contact column finalization and joint/contact PGS with common workgroup state."""

import tilelang.language as T
from kernel_support import f32
from shaders.dynamics.multibody.contact_constraints import (
    gpu_mb_finalize_contact_constraints,
)
from shaders.dynamics.multibody.solve_constraints import (
    solve_contact_rows,
    solve_joint_rows,
)


def make_phases(l, c):
    m, b, s = l["mb"], l["batch"], c["buffer_words"]
    count, batches = c["count"], c["batches"]
    width = 32 if c["max_ndofs"] <= 32 else 64
    lanes = 8 if width == 32 and batches >= 1024 else 64
    groups = (count + 64 // lanes - 1) // (64 // lanes)
    finalize = gpu_mb_finalize_contact_constraints(l)

    def tensor(name):
        return T.Tensor((s[name],), "uint32")

    @T.prim_func
    def columns(
        Infos: tensor("Infos"),
        Statics: tensor("Statics"),
        Jacobians: tensor("Jacobians"),
        Matrices: tensor("Matrices"),
        Pivots: tensor("Pivots"),
        ContactRows: tensor("ContactRows"),
        ContactColumns: tensor("ContactColumns"),
        BatchIds: tensor("BatchIds"),
    ):
        with T.Kernel(groups, threads=64) as block:
            lane = T.get_thread_binding() % lanes
            i = block * (64 // lanes) + T.get_thread_binding() // lanes
            if i < count:
                env = i // (count // batches)
                mb = (i % (count // batches) * batches + env) * l["mb_words"]
                cap = T.cast(BatchIds[b["dof_batch_capacity"]], "int32")
                n = T.cast(Infos[mb + m["ndofs"]], "int32")
                first = T.cast(Infos[mb + m["first_link"]], "int32")
                links = T.cast(Infos[mb + m["num_links"]], "int32")
                start = T.cast(Infos[mb + m["contact_constraint_start"]], "int32")
                rows = T.cast(Infos[mb + m["contact_constraint_count"]], "int32")
                mat0 = (
                    T.cast(Infos[mb + m["mass_matrix_offset"]], "int32") * batches
                    + env * n * n
                )
                jac0 = (
                    T.cast(Infos[mb + m["jacobian_offset"]], "int32") * batches
                    + env * links * 6 * n
                )
                piv0 = T.cast(Infos[mb + m["first_dof"]], "int32") * batches + env * n
                for tile in T.serial((rows + lanes - 1) // lanes):
                    slot = tile * lanes + lane
                    if n != 0 and slot < rows:
                        finalize(
                            ContactRows,
                            ContactColumns,
                            Jacobians,
                            Matrices,
                            Pivots,
                            Statics,
                            start + slot,
                            jac0,
                            mat0,
                            piv0,
                            first,
                            links,
                            n,
                            cap,
                            batches,
                            env,
                        )

    def solve(bias, iterations):
        joints = solve_joint_rows(l, bias)
        contacts = solve_contact_rows(l, bias, c["friction_in_bias"])

        @T.prim_func
        def kernel(
            Infos: tensor("Infos"),
            Rows: tensor("Rows"),
            Columns: tensor("Columns"),
            Dofs: tensor("Dofs"),
            BatchIds: tensor("BatchIds"),
            ContactRows: tensor("ContactRows"),
            ContactColumns: tensor("ContactColumns"),
            FreeVel: tensor("FreeVel"),
        ):
            with T.Kernel(count, threads=width) as i:
                lane = T.get_thread_binding()
                env = i // (count // batches)
                mb = (i % (count // batches) * batches + env) * l["mb_words"]
                cap = T.cast(BatchIds[b["dof_batch_capacity"]], "int32")
                n = T.cast(Infos[mb + m["ndofs"]], "int32")
                nc = T.cast(Infos[mb + m["max_constraints"]], "int32")
                base = T.cast(Infos[mb + m["first_constraint"]], "int32")
                start = (
                    env
                    * T.cast(
                        BatchIds[b["mb_joint_constraints_batch_capacity"]], "int32"
                    )
                    + base
                )
                cols = (
                    env
                    * T.cast(
                        BatchIds[b["mb_joint_constraint_columns_batch_capacity"]],
                        "int32",
                    )
                    + base * cap
                )
                cs = T.cast(Infos[mb + m["contact_constraint_start"]], "int32")
                cn = T.cast(Infos[mb + m["contact_constraint_count"]], "int32")
                dof = (
                    T.cast(Infos[mb + m["first_dof"]], "int32") + lane
                ) * batches + env
                v = T.alloc_shared((width,), "float32")
                delta = T.alloc_shared((2,), "float32")
                if lane < n:
                    v[lane] = f32(Dofs, dof)
                T.sync_threads()
                if n != 0:
                    for iteration in T.serial(iterations):
                        joints(Rows, Columns, v, delta, lane, n, start, cols, nc, cap)
                        contacts(
                            ContactRows,
                            ContactColumns,
                            FreeVel,
                            v,
                            delta,
                            lane,
                            n,
                            cs,
                            cn,
                            cap,
                        )
                if lane < n:
                    Dofs[dof] = T.reinterpret(v[lane], "uint32")

        return kernel

    def stage(name, kernel, blocks, threads):
        return {
            "name": name,
            "kernel": kernel,
            "blocks": blocks,
            "threads": threads,
            "buffer_map": {n: n for n in s},
        }

    return [
        stage("gpu_mb_finalize_contact_constraints", columns, groups, 64),
        stage(
            "gpu_mb_solve_constraints_contact_bias", solve(True, c["pgs"]), count, width
        ),
        stage(
            "gpu_mb_solve_constraints_contact_no_bias", solve(False, 1), count, width
        ),
    ]
