"""Launches shared by articulated scene specializations and the Rust oracle replay."""
# TileLang requires separate nested launch scopes.
# ruff: noqa: SIM117

import tilelang.language as T
from shaders.dynamics.multibody.compute_dynamics_pre import gpu_mb_kinematics_serial
from shaders.dynamics.multibody.integrate import (
    gpu_mb_integrate,
    gpu_mb_integrate_velocities,
)


def make_program(layout, case, target):
    sizes, groups = case["buffer_words"], case["groups"]
    velocity = gpu_mb_integrate_velocities(layout)
    position = gpu_mb_integrate(layout)
    kinematics = gpu_mb_kinematics_serial(layout)
    if target == "ascend":
        import tilelang.ascend.language as A

    def stage(phase):
        @T.macro
        def one(Infos, Statics, Workspace, Poses, Dofs, Accelerations, Dt, BatchIds, i):
            if phase == "gpu_mb_integrate_velocities":
                velocity(Infos, Dofs, Accelerations, Dt, BatchIds, i)
            elif phase == "gpu_mb_integrate":
                position(Infos, Statics, Workspace, Dofs, Dt, BatchIds, i)
            else:
                kinematics(Infos, Statics, Workspace, Poses, Dofs, BatchIds, i)

        @T.prim_func
        def kernel(
            Infos: T.Tensor((sizes["Infos"],), "uint32"),
            Statics: T.Tensor((sizes["Statics"],), "uint32"),
            Workspace: T.Tensor((sizes["Workspace"],), "uint32"),
            Poses: T.Tensor((sizes["Poses"],), "uint32"),
            Dofs: T.Tensor((sizes["Dofs"],), "uint32"),
            Accelerations: T.Tensor((sizes["Accelerations"],), "uint32"),
            Dt: T.Tensor((sizes["Dt"],), "uint32"),
            BatchIds: T.Tensor((sizes["BatchIds"],), "uint32"),
        ):
            if target == "c":
                with T.Kernel(1):
                    for i in T.serial(groups * 64):
                        one(
                            Infos,
                            Statics,
                            Workspace,
                            Poses,
                            Dofs,
                            Accelerations,
                            Dt,
                            BatchIds,
                            i,
                        )
            elif target == "ascend":
                with A.Kernel(groups) as block:
                    with A.SimtVF(threads=64):
                        one(
                            Infos,
                            Statics,
                            Workspace,
                            Poses,
                            Dofs,
                            Accelerations,
                            Dt,
                            BatchIds,
                            block * 64 + A.get_thread_binding(),
                        )
            else:
                with T.Kernel(groups, threads=64) as block:
                    one(
                        Infos,
                        Statics,
                        Workspace,
                        Poses,
                        Dofs,
                        Accelerations,
                        Dt,
                        BatchIds,
                        block * 64 + T.get_thread_binding(),
                    )

        return {
            "name": phase,
            "kernel": kernel,
            "blocks": groups,
            "threads": 64,
            "buffer_map": {n: n for n in sizes},
        }

    if target not in ("c", "metal", "cuda", "ascend"):
        raise ValueError(f"Multibody kinematics lowering is unavailable for {target}")
    return [
        stage(name)
        for name in (
            "gpu_mb_integrate_velocities",
            "gpu_mb_integrate",
            "gpu_mb_kinematics_serial",
        )
    ]
