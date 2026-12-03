"""Replay a native capture_kinematics archive on the NVIDIA device."""

import argparse
import json
from pathlib import Path

import numpy as np
from device_compiler import compile_workers
from device_replay import execute_program
from kernel_cache import KernelCache
from multibody_kernels import make_program
from multibody_validation import BUFFERS, check_outputs, output_masks
from ordered import CompilationSession, lower_program
from replay import HERE


def compare(directory, layout, target="cuda", *, cache_directory=None):
    case = json.loads((directory / "case.json").read_text())
    if case.get("reference") != "rust-gpu/webgpu":
        raise ValueError("Expected a WebGPU kinematics capture")
    dynamics = case.get("dynamics", False)
    names = (
        (*BUFFERS, "Jacobians", "Matrices", "Pivots", "Gravity", "Wrenches")
        if dynamics
        else BUFFERS
    )
    if case.get("joints"):
        names = (*names, "Rows", "Columns", "Delay", "Softness", "Couplings")
    if case.get("contacts"):
        names = (*names, "ContactRows", "ContactColumns", "FreeVel")
    before = {n: np.fromfile(directory / f"{n}.bin", dtype=np.uint32) for n in names}
    kinematic_case = dict(
        case, buffer_words={n: case["buffer_words"][n] for n in BUFFERS}
    )
    masks = output_masks(layout, kinematic_case, before)
    actual = {n: v.copy() for n, v in before.items()}
    if dynamics:
        from multibody_dynamics_kernels import make_program as dynamics_program
        from multibody_dynamics_validation import dynamics_masks

        dynamics_masks(layout, case, before, masks)
        plans = dynamics_program(layout, case, target)
    else:
        plans = make_program(layout, case, target)
    session = CompilationSession(
        workers=compile_workers(),
        persistent_cache=KernelCache(
            cache_directory or directory.parent / "multibody-cache"
        ),
    )
    sources, program = lower_program(
        plans, actual, target, case["iterations"], session=session
    )
    environment = execute_program(
        sources, program, directory / "device-build", actual, target
    )
    contract = json.loads((HERE / "contracts/multibody_kinematics.json").read_text())
    outputs = set(contract["outputs"])
    if dynamics:
        outputs.update(["Matrices", "Jacobians", "Pivots", "Accelerations"])
    if case.get("joints"):
        outputs.update(["Rows", "Columns", "Delay"])
    if case.get("contacts"):
        outputs.update(["ContactRows", "ContactColumns", "FreeVel"])
    expected = {
        n: np.fromfile(directory / f"{n}.expected.bin", dtype=np.uint32)
        if n in outputs
        else v
        for n, v in before.items()
    }
    if dynamics:
        from multibody_dynamics_validation import compare_dynamics

        errors = compare_dynamics(
            before,
            actual,
            expected,
            masks,
            layout,
            json.loads((HERE / "contracts/multibody_dynamics.json").read_text()),
        )
    else:
        errors = check_outputs(layout, case, before, actual, expected, contract)
    return {
        "iterations": case["iterations"],
        "articulations": case["count"],
        "max_absolute_errors": errors,
        "environment": environment,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "layout",
        type=Path,
        help="layout.json from the matching multibody Rust exporter",
    )
    parser.add_argument("captures", nargs="+", type=Path)
    args = parser.parse_args()
    for path in args.captures:
        result = compare(path, json.loads(args.layout.read_text()))
        (path / "cuda-comparison.json").write_text(json.dumps(result, indent=2) + "\n")
        print(path.name, result["max_absolute_errors"], flush=True)
