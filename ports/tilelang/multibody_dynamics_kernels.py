"""Ordered explicit-Coriolis forward dynamics with packed native multibody layouts."""

import tilelang.language as T
from kernel_support import f32
from multibody_kernels import make_program as kinematics_program
from shaders.dynamics.multibody.compute_dynamics_pre import update_body_jacobians_direct
from shaders.dynamics.multibody.crba import mass_column
from shaders.dynamics.multibody.lu import factor_solve
from shaders.dynamics.multibody.recursive_forces import gpu_mb_recursive_forces


def make_program(l, case, target, *, integrate=True):
    if target not in ("cuda", "metal"):
        raise ValueError("Cooperative forward dynamics requires a GPU target")
    sizes = case["buffer_words"]
    kin = kinematics_program(l, case, target)
    if not case["count"]:
        return kin if integrate else [kin[2]]
    width, max_n = case["pack_lanes"], case["max_ndofs"]
    slots = 64 // width
    groups = (case["count"] + slots - 1) // slots
    b, m = l["batch"], l["mb"]
    jac, crba = update_body_jacobians_direct(l), mass_column(l)
    forces = gpu_mb_recursive_forces(l)
    factor = factor_solve(width, max_n)

    @T.prim_func
    def dynamics(
        Infos: T.Tensor((sizes["Infos"],), "uint32"),
        Statics: T.Tensor((sizes["Statics"],), "uint32"),
        Workspace: T.Tensor((sizes["Workspace"],), "uint32"),
        Dofs: T.Tensor((sizes["Dofs"],), "uint32"),
        Jacobians: T.Tensor((sizes["Jacobians"],), "uint32"),
        Matrices: T.Tensor((sizes["Matrices"],), "uint32"),
        Dt: T.Tensor((1,), "uint32"),
        BatchIds: T.Tensor((sizes["BatchIds"],), "uint32"),
    ):
        with T.Kernel(groups, threads=64) as group:
            lane = T.get_thread_binding() % width
            robot = group * slots + T.get_thread_binding() // width
            stride = T.cast(BatchIds[b["num_batches"]], "int32")
            count = T.cast(BatchIds[b["multibodies_len"]], "int32")
            active = robot < stride * count
            idx = T.min(robot, stride * count - 1)
            batch = idx // count
            mb = ((idx % count) * stride + batch) * l["mb_words"]
            first = T.cast(Infos[mb + m["first_link"]], "int32")
            links = T.cast(Infos[mb + m["num_links"]], "int32")
            ndofs = T.cast(Infos[mb + m["ndofs"]], "int32")
            first_dof = T.cast(Infos[mb + m["first_dof"]], "int32")
            jac0 = (
                T.cast(Infos[mb + m["jacobian_offset"]], "int32") * stride
                + batch * links * 6 * ndofs
            )
            mat0 = (
                T.cast(Infos[mb + m["mass_matrix_offset"]], "int32") * stride
                + batch * ndofs * ndofs
            )
            if active and lane < ndofs:
                jac(
                    Statics,
                    Workspace,
                    Jacobians,
                    first,
                    links,
                    ndofs,
                    jac0,
                    stride,
                    batch,
                    lane,
                )
            T.sync_threads()
            if active and lane < ndofs:
                crba(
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
                    lane,
                )
            T.sync_threads()
            if active and lane < ndofs:
                section = T.cast(BatchIds[b["dof_batch_capacity"]], "int32") * stride
                ix = (first_dof + lane) * stride + batch
                dt = f32(Dt, 0)
                diag = (
                    f32(Dofs, ix + section) * dt
                    + f32(Dofs, ix + 2 * section)
                    + f32(Dofs, ix + 3 * section) * dt * dt
                )
                d = mat0 + lane * ndofs + lane
                Matrices[d] = T.reinterpret(f32(Matrices, d) + diag, "uint32")
                # Each lane owns one column, including both sides of the kinematic mask.
                for r in T.serial(ndofs):
                    if (
                        f32(Dofs, ix + 5 * section) != 0.0
                        or f32(Dofs, (first_dof + r) * stride + batch + 5 * section)
                        != 0.0
                    ):
                        Matrices[mat0 + lane * ndofs + r] = T.reinterpret(
                            T.if_then_else(r == lane, 1.0, 0.0), "uint32"
                        )

    @T.prim_func
    def rhs(
        Infos: T.Tensor((sizes["Infos"],), "uint32"),
        Statics: T.Tensor((sizes["Statics"],), "uint32"),
        Workspace: T.Tensor((sizes["Workspace"],), "uint32"),
        Dofs: T.Tensor((sizes["Dofs"],), "uint32"),
        Jacobians: T.Tensor((sizes["Jacobians"],), "uint32"),
        Wrenches: T.Tensor((sizes["Wrenches"],), "uint32"),
        Accelerations: T.Tensor((sizes["Accelerations"],), "uint32"),
        Gravity: T.Tensor((sizes["Gravity"],), "uint32"),
        Dt: T.Tensor((1,), "uint32"),
        BatchIds: T.Tensor((sizes["BatchIds"],), "uint32"),
    ):
        with T.Kernel(case["groups"], threads=64) as group:
            i = group * 64 + T.get_thread_binding()
            stride = T.cast(BatchIds[b["num_batches"]], "int32")
            count = T.cast(BatchIds[b["multibodies_len"]], "int32")
            if i < count * stride:
                batch = i // count
                mb = ((i % count) * stride + batch) * l["mb_words"]
                first = T.cast(Infos[mb + m["first_link"]], "int32")
                links = T.cast(Infos[mb + m["num_links"]], "int32")
                ndofs = T.cast(Infos[mb + m["ndofs"]], "int32")
                first_dof = T.cast(Infos[mb + m["first_dof"]], "int32")
                jac0 = (
                    T.cast(Infos[mb + m["jacobian_offset"]], "int32") * stride
                    + batch * links * 6 * ndofs
                )
                gen0 = first_dof * stride + batch * ndofs
                forces(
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
                    T.cast(BatchIds[b["dof_batch_capacity"]], "int32"),
                    stride,
                    batch,
                    f32(Dt, 0),
                )

    @T.prim_func
    def gravity_solve(
        Infos: T.Tensor((sizes["Infos"],), "uint32"),
        Matrices: T.Tensor((sizes["Matrices"],), "uint32"),
        Accelerations: T.Tensor((sizes["Accelerations"],), "uint32"),
        Pivots: T.Tensor((sizes["Pivots"],), "uint32"),
        BatchIds: T.Tensor((sizes["BatchIds"],), "uint32"),
    ):
        with T.Kernel(groups, threads=64) as group:
            slot = T.get_thread_binding() // width
            lane = T.get_thread_binding() % width
            robot = group * slots + slot
            stride = T.cast(BatchIds[b["num_batches"]], "int32")
            count = T.cast(BatchIds[b["multibodies_len"]], "int32")
            active = robot < count * stride
            idx = T.min(robot, stride * count - 1)
            batch = idx // count
            mb = (idx % count * stride + batch) * l["mb_words"]
            n = T.cast(Infos[mb + m["ndofs"]], "int32")
            mat0 = (
                T.cast(Infos[mb + m["mass_matrix_offset"]], "int32") * stride
                + batch * n * n
            )
            gen0 = T.cast(Infos[mb + m["first_dof"]], "int32") * stride + batch * n
            factor(Matrices, Accelerations, Pivots, mat0, gen0, n, slot, lane, active)

    plans = [
        {
            "name": name,
            "kernel": kernel,
            "blocks": blocks,
            "threads": 64,
            "buffer_map": {n: n for n in sizes},
        }
        for name, kernel, blocks in (
            ("gpu_mb_compute_dynamics_parallel", dynamics, groups),
            ("gpu_mb_recursive_forces", rhs, case["groups"]),
            ("gpu_mb_gravity_and_lu", gravity_solve, groups),
        )
    ]
    pre = dict(kin[2], name="kinematics_before_dynamics")
    if integrate and case.get("joints"):
        from multibody_joint_kernels import make_phases

        tick, rows, columns, biased, relaxation = make_phases(l, case)
        if case.get("contacts"):
            from multibody_contact_kernels import make_phases as contact_phases

            contact_columns, biased, relaxation = contact_phases(l, case)
            return [
                pre,
                *plans,
                kin[0],
                tick,
                rows,
                columns,
                contact_columns,
                biased,
                kin[1],
                relaxation,
                kin[2],
            ]
        return [
            pre,
            *plans,
            kin[0],
            tick,
            rows,
            columns,
            biased,
            kin[1],
            relaxation,
            kin[2],
        ]
    return [pre, *plans, *kin] if integrate else [pre, *plans]
