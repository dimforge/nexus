"""Generate current Rust/WebGPU inputs and compare the articulated CUDA solver."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from cpu_oracle import export_fixtures, native_cargo
from multibody_capture import compare
from parity import evidence_inputs
from replay import HERE, ROOT, write_json


def compare_frames(archive, layout, contract):
    rows = json.loads((archive / "counts.json").read_text())
    pose_words = layout["pose_words"]
    rot, pos = layout["pose"]["rotation"], layout["pose"]["translation"]
    worst = {"translation_m": 0.0, "orientation_rad": 0.0, "generalized_velocity": 0.0}
    if len(rows) != 8 or min(rows) <= 0:
        raise AssertionError(f"Expected a loaded motor chain on every step: {rows}")

    def read(name, step):
        return np.fromfile(archive / f"{name}-{step}.bin", np.float32)

    for step in range(1, 9):
        actual = read("cuda-poses", step).reshape(-1, pose_words)
        expected = read("poses", step).reshape(-1, pose_words)[: len(actual)]
        q, ref = actual[:, rot : rot + 4], expected[:, rot : rot + 4]
        chord = np.minimum(
            np.linalg.norm(q - ref, axis=1), np.linalg.norm(q + ref, axis=1)
        )
        distance = np.linalg.norm(
            actual[:, pos : pos + 3] - expected[:, pos : pos + 3], axis=1
        )
        errors = (
            distance.max(),
            4 * np.arcsin(np.clip(chord.max() / 2, 0, 1)),
            np.abs(read("cuda-dofs", step) - read("dofs", step)).max(),
        )
        for key, value in zip(worst, errors, strict=True):
            if not np.isfinite(value) or value > contract["frame_tolerances"][key]:
                raise AssertionError(f"Frame {step} {key}: {value}")
            worst[key] = max(worst[key], float(value))
    return {"steps": 8, "contact_rows": rows, "max_errors": worst}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", default="cuda")
    p.add_argument(
        "--operation", choices=["multibody_dynamics"], default="multibody_dynamics"
    )
    p.add_argument("--output", type=Path, default=HERE / "results")
    p.add_argument("--compile-only", action="store_true")
    args = p.parse_args()
    if args.target != "cuda" or args.compile_only:
        p.error("This differential requires both WebGPU and CUDA hardware execution")
    before = evidence_inputs(ROOT)
    directory = (args.output / args.operation).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        root = Path(temp)
        export_fixtures("multibody", root / "reference")
        native_cargo(
            [
                "run",
                "--locked",
                "--release",
                "--no-default-features",
                "--features",
                "webgpu-comparison",
                "--bin",
                "multibody-reference",
                "--",
                root / "motor-chain",
                sys.executable,
                directory / "kernel-cache",
            ]
        )
        layout = json.loads((root / "reference/layout.json").read_text())
        result = compare(
            root / "motor-chain/solve",
            layout,
            cache_directory=directory / "kernel-cache",
        )
        contract = json.loads((HERE / "contracts/multibody_dynamics.json").read_text())
        result["cold_frames"] = compare_frames(root / "motor-chain", layout, contract)
        if "ContactRows" not in result["max_absolute_errors"]:
            raise AssertionError("The regression must exercise active contact rows")
    if before != evidence_inputs(ROOT):
        raise RuntimeError("Sources changed during the articulated comparison")
    record = {
        "schema": 1,
        "feature": "rbd.multibody.dynamics3d",
        "target": args.target,
        "status": "passed",
        "suite": "webgpu_differential",
        "inputs": before,
        "cases": [dict(name="motor-chain-3", status="passed", **result)],
    }
    write_json(directory / "cuda.json", record)
    print(json.dumps(result["max_absolute_errors"], indent=2))


if __name__ == "__main__":
    main()
