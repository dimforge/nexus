"""Compiler/export helpers for ordered kernels over persistent native buffers."""

import hashlib
import os
import re
from collections import OrderedDict


class CompilationSession:
    """Bounded reuse within one runner process; no fixtures or outputs are cached."""

    def __init__(self, capacity=256, *, persistent_cache=None, workers=1):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("Invalid compiler session capacity")
        if type(workers) is not int or not 1 <= workers <= 16:
            raise ValueError("Compiler workers must be between 1 and 16")
        self.workers = workers
        self.lowering_timings = []
        self.capacity = capacity
        self.persistent_cache = persistent_cache
        self.lowered = OrderedDict()
        self.compiled = OrderedDict()
        self.hits = {"lowering": 0, "c_compilation": 0}

    def get(self, cache, key, build, counter):
        if key in cache:
            self.hits[counter] += 1
            cache.move_to_end(key)
            return cache[key]
        value = build()
        cache[key] = value
        if len(cache) > self.capacity:
            cache.popitem(last=False)
        return value

    def lower(self, kernel, target):
        import tilelang
        from tilelang import tvm

        # Serialize the complete IR, including buffers, constants and attributes.
        # Target and full IR equality are required, not a function name or shape.
        key = (target, tvm.ir.save_json(kernel))
        requested = {"kind": "cuda", "arch": "sm_80"} if target == "cuda" else target

        def build():
            return tilelang.lower(
                kernel,
                target=requested,
                enable_host_codegen=False,
                enable_device_compile=False,
            )

        return self.get(
            self.lowered,
            key,
            lambda: (
                self.persistent_cache.lower(kernel, target, build)
                if self.persistent_cache is not None
                else build()
            ),
            "lowering",
        )

    def lower_many(self, kernels, target):
        """Lower distinct full IRs in isolated processes; warm hits spawn none."""
        from concurrent.futures import ProcessPoolExecutor
        from multiprocessing import get_context
        from tilelang import tvm
        from lowering_worker import decode_artifact, lower_serialized

        unique, by_id, artifacts, missing = {}, {}, {}, []
        for kernel in kernels:
            ir = tvm.ir.save_json(kernel)
            by_id[id(kernel)] = ir
            unique.setdefault(ir, kernel)
        for ir in unique:
            key = (target, ir)
            if key in self.lowered:
                artifacts[ir] = self.lowered[key]
                self.hits["lowering"] += 1
                continue
            payload = (
                self.persistent_cache.lookup("lowering", {"target": target, "ir": ir})
                if self.persistent_cache is not None
                else None
            )
            if payload is None:
                missing.append(ir)
            else:
                artifacts[ir] = decode_artifact(payload)
        # Start large kernels first to reduce the tail of the compilation batch.
        missing.sort(key=len, reverse=True)

        def accept(ir, result):
            payload, seconds = result
            self.lowering_timings.append(
                {
                    "ir_sha256": hashlib.sha256(ir.encode()).hexdigest(),
                    "ir_bytes": len(ir),
                    "seconds": seconds,
                }
            )
            if self.persistent_cache is not None:
                self.persistent_cache.publish(
                    "lowering", {"target": target, "ir": ir}, payload
                )
            artifacts[ir] = decode_artifact(payload)

        if len(missing) > 1 and self.workers > 1:
            with ProcessPoolExecutor(
                max_workers=min(self.workers, len(missing)),
                mp_context=get_context("spawn"),
            ) as pool:
                results = pool.map(
                    lower_serialized, [(ir, target) for ir in missing], chunksize=1
                )
                for ir, result in zip(missing, results, strict=True):
                    accept(ir, result)
        else:
            for ir in missing:
                accept(ir, lower_serialized((ir, target)))
        for ir, artifact in artifacts.items():
            self.lowered[(target, ir)] = artifact
            if len(self.lowered) > self.capacity:
                self.lowered.popitem(last=False)
        return {key: artifacts[ir] for key, ir in by_id.items()}

    def compile_c(self, source, bindings, directory):
        from replay import compile_c

        key = (
            os.environ.get("CXX", "c++"),
            source,
            bindings["entry"],
            tuple(bindings["buffers"]),
        )

        def build():
            # dlopen may return an already loaded library at the same pathname.
            # Give changed source/ABI/compiler settings a distinct native path.
            native_dir = directory / hashlib.sha256(repr(key).encode()).hexdigest()
            native_dir.mkdir(parents=True, exist_ok=True)
            return compile_c(source, bindings, native_dir)

        return self.get(self.compiled, key, build, "c_compilation")


def validate_launch(kernel, target, blocks, threads):
    """Reject GPU dispatches that disagree with the original, unfused kernel IR.

    Optimizers can replace a singleton block index with zero. Overlaunching that
    kernel then runs the same writes concurrently, even when its bounds guard is
    correct. The original IR retains these extents; generated source need not.
    C executes its serial loop once and does not consume GPU launch dimensions.
    """
    if target == "c":
        return
    from tilelang import tvm

    tir = getattr(tvm, "tir", None) or tvm.tirx
    axes = {}

    def record(axis, value):
        if not isinstance(value, tir.IntImm) or int(value) < 1:
            raise ValueError(f"Nonconstant or empty launch axis {axis}")
        extent = int(value)
        if axis in axes and axes[axis] != extent:
            raise ValueError(f"Conflicting launch axis {axis}")
        axes[axis] = extent

    def visit(node):
        if isinstance(node, tir.For) and node.thread_binding is not None:
            record(node.thread_binding.thread_tag, node.extent)
        if isinstance(node, tir.AttrStmt) and node.attr_key == "thread_extent":
            record(node.node.thread_tag, node.value)
        annotations = getattr(node, "annotations", {})
        if "tl.launch_threads" in annotations:
            for axis, extent in zip(
                "xyz", annotations["tl.launch_threads"], strict=True
            ):
                record(f"threadIdx.{axis}", extent)

    tir.stmt_functor.post_order_visit(kernel.body, visit)
    if set(axes) - {
        f"{kind}.{axis}" for kind in ("blockIdx", "threadIdx") for axis in "xyz"
    }:
        raise ValueError("Unsupported kernel launch axis")
    if "blockIdx.x" not in axes or "threadIdx.x" not in axes:
        raise ValueError("Missing kernel launch extents")
    if any(
        axes.get(f"{kind}.{axis}", 1) != 1
        for kind in ("blockIdx", "threadIdx")
        for axis in "yz"
    ):
        raise ValueError("Only one-dimensional kernel launches are supported")
    expected = (axes["blockIdx.x"], axes["threadIdx.x"])
    if (blocks, threads) != expected:
        raise ValueError(
            f"Kernel launch mismatch: requested {(blocks, threads)}, IR requires {expected}"
        )


def validate_program(program):
    """Validate the export ABI without importing a compiler or executing code."""

    def positive(value):
        return type(value) is int and 0 < value <= (1 << 64) - 1

    def storage(manifest):
        names = manifest.get("storage_buffers", [])
        sizes = manifest.get("buffer_bytes", {})
        if (
            not names
            or len(names) != len(set(names))
            or set(names) != set(sizes)
            or any(not re.fullmatch(r"[A-Za-z0-9_]+", n) for n in names)
            or any(not positive(n) or n % 4 for n in sizes.values())
        ):
            raise ValueError("Invalid program storage")
        if (
            not positive(manifest.get("iterations"))
            or manifest["iterations"] > 0xFFFFFFFF
        ):
            raise ValueError("Invalid program iteration count")
        return sizes

    if program.get("schema") != 2 or not program.get("stages"):
        raise ValueError("Unsupported or empty ordered program")
    physical = storage(program)
    names = set()
    for stage in program["stages"]:
        name = stage.get("name")
        source = stage.get("source", "")
        if (
            not isinstance(name, str)
            or not name
            or name in names
            or not re.fullmatch(r"[A-Za-z0-9_.-]+", source)
            or source in (".", "..")
        ):
            raise ValueError("Invalid program stage name or source")
        names.add(name)
        bindings = stage["bindings"]
        local = storage(bindings)
        order = bindings.get("buffers", [])
        if (
            bindings.get("schema") != 1
            or not bindings.get("entry")
            or len(order) != len(set(order))
            or not set(order).issubset(local)
            or not positive(bindings.get("blocks"))
            or not positive(bindings.get("threads"))
            or bindings["blocks"] * bindings["threads"] > (1 << 64) - 1
        ):
            raise ValueError("Invalid program kernel ABI")
        shared = bindings.get("shared_memory_bytes", 0)
        if type(shared) is not int or not 0 <= shared <= 0xFFFFFFFF:
            raise ValueError("Invalid dynamic shared-memory size")
        virtual = stage.get("virtual_grid")
        if virtual is not None:
            if (
                not isinstance(virtual, dict)
                or set(virtual) != {"buffer", "word", "capacity_blocks"}
                or not isinstance(virtual["buffer"], str)
                or type(virtual["word"]) is not int
                or virtual["word"] < 0
                or (virtual["word"] + 3) * 4 > physical.get(virtual["buffer"], 0)
                or not positive(virtual["capacity_blocks"])
                or bindings["blocks"] > virtual["capacity_blocks"]
                or stage.get("buffer_map", {}).get("NexusDispatch") != virtual["buffer"]
                or "NexusDispatch" not in bindings["buffers"]
                or "indirect" in stage
            ):
                raise ValueError("Invalid virtual-grid dispatch contract")
        indirect = stage.get("indirect")
        if "dispatch_word_offset" in bindings and (
            virtual is None
            or type(bindings["dispatch_word_offset"]) is not int
            or bindings["dispatch_word_offset"] != virtual["word"]
        ):
            raise ValueError(
                "Dispatch pointer offset differs from validated virtual grid"
            )
        if indirect is not None:
            if (
                not isinstance(indirect, dict)
                or set(indirect) != {"buffer", "word"}
                or not isinstance(indirect["buffer"], str)
                or type(indirect["word"]) is not int
                or indirect["word"] < 0
                or (indirect["word"] + 3) * 4 > physical.get(indirect["buffer"], 0)
            ):
                raise ValueError("Invalid indirect dispatch buffer/offset")
        mapping = stage["buffer_map"]
        if (
            set(mapping) != set(local)
            or len(set(mapping.values())) != len(mapping)
            or any(physical.get(p) != local[n] for n, p in mapping.items())
        ):
            raise ValueError("Missing, invalid or aliased program buffer mapping")
    return program


def lower_program(plans, arrays, target, iterations=1, *, session=None):
    from compiler_intrinsics import register_intrinsics
    from device_compiler import launch_metadata

    register_intrinsics(target)
    if target in ("cuda", "ascend"):
        from functools import cache
        from virtual_dispatch import virtual_kernel, virtualize

        build_kernel = cache(virtual_kernel)
        plans = [
            virtualize(
                plan,
                arrays,
                bind_descriptor=target == "cuda",
                build_kernel=build_kernel,
            )
            for plan in plans
        ]

    program = {
        "schema": 2,
        "storage_buffers": list(arrays),
        "buffer_bytes": {n: a.nbytes for n, a in arrays.items()},
        "iterations": iterations,
        "stages": [],
    }
    sources = {}
    lowered = {}
    session = session or CompilationSession()
    checked = set()
    for plan in plans:
        launch_key = (id(plan["kernel"]), plan["blocks"], plan["threads"])
        if launch_key in checked:
            continue
        checked.add(launch_key)
        try:
            validate_launch(plan["kernel"], target, plan["blocks"], plan["threads"])
        except ValueError as error:
            raise ValueError(f"{plan['name']}: {error}") from error
    if session.workers > 1:
        lowered = session.lower_many(
            list({id(p["kernel"]): p["kernel"] for p in plans}.values()), target
        )
    for i, plan in enumerate(plans):
        # Repeated stages may deliberately share the same immutable PrimFunc.
        # Reuse lowering only within this program, by object identity.
        key = id(plan["kernel"])
        if key not in lowered:
            lowered[key] = session.lower(plan["kernel"], target)
        artifact = lowered[key]
        functions = list(artifact.device_mod.functions.values())
        if len(functions) != 1:
            raise ValueError("Expected one entry point per ordered stage")
        function = functions[0]
        mapping = plan["buffer_map"]
        order = [str(p.name) for p in function.params]
        source = artifact.kernel_source
        if target == "metal":
            source = "#pragma clang fp contract(off)\n" + source
        filename = f"kernel{'.' + str(i) if i else ''}.{target}"
        sources[filename] = source
        bindings = {
            "schema": 1,
            "entry": str(function.attrs["global_symbol"]),
            "buffers": order,
            "storage_buffers": list(mapping),
            "buffer_bytes": {n: arrays[p].nbytes for n, p in mapping.items()},
            "blocks": plan["blocks"],
            "threads": plan["threads"],
            "iterations": 1,
            **(launch_metadata(function) if target in ("cuda", "ascend") else {}),
        }
        if "dispatch_word_offset" in plan:
            bindings["dispatch_word_offset"] = plan["dispatch_word_offset"]
        program["stages"].append(
            {
                "name": plan["name"],
                "source": filename,
                "bindings": bindings,
                "buffer_map": mapping,
                **({"indirect": plan["indirect"]} if "indirect" in plan else {}),
                **(
                    {"virtual_grid": plan["virtual_grid"]}
                    if "virtual_grid" in plan
                    else {}
                ),
            }
        )
    return sources, validate_program(program)


def execute_c_program(sources, program, directory, arrays, *, session=None):
    from replay import execute_c

    validate_program(program)
    environment = {}
    session = session or CompilationSession()
    compiled = {}
    # All stages receive views of the same physical arrays. No CPU arithmetic or
    # intermediate readback substitutes for generated kernels.
    for _ in range(program["iterations"]):
        for i, stage in enumerate(program["stages"]):
            stage_dir = directory / f"stage-{i}"
            stage_dir.mkdir(exist_ok=True)
            local = {n: arrays[p] for n, p in stage["buffer_map"].items()}
            source, bindings = sources[stage["source"]], stage["bindings"]
            key = (source, bindings["entry"], tuple(bindings["buffers"]))
            if key not in compiled:
                compiled[key] = session.compile_c(source, bindings, stage_dir)
            environment.update(
                execute_c(source, bindings, stage_dir, local, compiled=compiled[key])
            )
    return environment
