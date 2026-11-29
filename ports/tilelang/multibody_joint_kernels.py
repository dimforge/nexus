"""Production phases for multibody joint rows on the explicit 3D path."""

import tilelang.language as T
from kernel_support import f32
from shaders.dynamics.multibody.joint_constraints import (
    gpu_mb_finalize_joint_constraints,
    gpu_mb_init_joint_constraints,
)
from shaders.dynamics.multibody.scatter_motor import gpu_mb_delay_tick
from shaders.dynamics.multibody.solve_constraints import solve_joint_rows


def make_phases(l, c):
    sizes, m, b = c["buffer_words"], l["mb"], l["batch"]
    init, finalize = (
        gpu_mb_init_joint_constraints(l),
        gpu_mb_finalize_joint_constraints(l),
    )
    groups, count, batches = c["groups"], c["count"], c["batches"]
    small = c["max_ndofs"] <= 32 and batches >= 1024
    lanes = 8 if small else 64
    column_groups = (count + 64 // lanes - 1) // (64 // lanes)
    width = 32 if c["max_ndofs"] <= 32 else 64

    @T.prim_func
    def tick(
        Delay: T.Tensor((sizes["Delay"],), "uint32"),
        BatchIds: T.Tensor((sizes["BatchIds"],), "uint32"),
    ):
        with T.Kernel((batches + 63) // 64, threads=64) as block:
            gpu_mb_delay_tick(
                Delay,
                block * 64 + T.get_thread_binding(),
                batches,
                2 + T.cast(BatchIds[b["links_batch_capacity"]], "int32"),
            )

    @T.prim_func
    def prepare(
        Infos: T.Tensor((sizes["Infos"],), "uint32"),
        Statics: T.Tensor((sizes["Statics"],), "uint32"),
        Workspace: T.Tensor((sizes["Workspace"],), "uint32"),
        Dofs: T.Tensor((sizes["Dofs"],), "uint32"),
        Rows: T.Tensor((sizes["Rows"],), "uint32"),
        Couplings: T.Tensor((sizes["Couplings"],), "uint32"),
        Delay: T.Tensor((sizes["Delay"],), "uint32"),
        Softness: T.Tensor((sizes["Softness"],), "uint32"),
        BatchIds: T.Tensor((sizes["BatchIds"],), "uint32"),
    ):
        with T.Kernel(groups, threads=64) as block:
            i = block * 64 + T.get_thread_binding()
            if i < count:
                num_mb = count // batches
                env = i // num_mb
                mb = ((i % num_mb) * batches + env) * l["mb_words"]
                init(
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
                    batches,
                    env,
                )

    @T.prim_func
    def columns(
        Infos: T.Tensor((sizes["Infos"],), "uint32"),
        Rows: T.Tensor((sizes["Rows"],), "uint32"),
        Columns: T.Tensor((sizes["Columns"],), "uint32"),
        Matrices: T.Tensor((sizes["Matrices"],), "uint32"),
        Pivots: T.Tensor((sizes["Pivots"],), "uint32"),
        BatchIds: T.Tensor((sizes["BatchIds"],), "uint32"),
    ):
        with T.Kernel(column_groups, threads=64) as block:
            i = block * (64 // lanes) + T.get_thread_binding() // lanes
            lane = T.get_thread_binding() % lanes
            if i < count:
                env = i // (count // batches)
                mb = ((i % (count // batches)) * batches + env) * l["mb_words"]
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
                mat0 = (
                    T.cast(Infos[mb + m["mass_matrix_offset"]], "int32") * batches
                    + env * n * n
                )
                piv0 = T.cast(Infos[mb + m["first_dof"]], "int32") * batches + env * n
                for tile in T.serial((nc + lanes - 1) // lanes):
                    s = tile * lanes + lane
                    if n != 0 and s < nc:
                        finalize(
                            Rows,
                            Columns,
                            Matrices,
                            Pivots,
                            start + s,
                            cols + s * cap,
                            mat0,
                            piv0,
                            n,
                        )

    def solve(bias, iterations):
        sweep = solve_joint_rows(l, bias)

        @T.prim_func
        def kernel(
            Infos: T.Tensor((sizes["Infos"],), "uint32"),
            Rows: T.Tensor((sizes["Rows"],), "uint32"),
            Columns: T.Tensor((sizes["Columns"],), "uint32"),
            Dofs: T.Tensor((sizes["Dofs"],), "uint32"),
            BatchIds: T.Tensor((sizes["BatchIds"],), "uint32"),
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
                dof = (
                    T.cast(Infos[mb + m["first_dof"]], "int32") + lane
                ) * batches + env
                v = T.alloc_shared((width,), "float32")
                delta = T.alloc_shared((1,), "float32")
                if lane < n:
                    v[lane] = f32(Dofs, dof)
                T.sync_threads()
                if n != 0:
                    for iteration in T.serial(iterations):
                        sweep(Rows, Columns, v, delta, lane, n, start, cols, nc, cap)
                if lane < n:
                    Dofs[dof] = T.reinterpret(v[lane], "uint32")

        return kernel

    def stage(name, kernel, blocks, threads=64):
        return {
            "name": name,
            "kernel": kernel,
            "blocks": blocks,
            "threads": threads,
            "buffer_map": {n: n for n in sizes},
        }

    return [
        stage("gpu_mb_delay_tick", tick, (batches + 63) // 64),
        stage("gpu_mb_init_joint_constraints", prepare, groups),
        stage("gpu_mb_finalize_joint_constraints", columns, column_groups),
        stage("gpu_mb_solve_constraints_bias", solve(True, c["pgs"]), count, width),
        stage("gpu_mb_solve_constraints_no_bias", solve(False, 1), count, width),
    ]
