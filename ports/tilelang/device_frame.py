"""Resident CUDA/Ascend control using the same transactional gates as C.

The device interface owns allocations, binaries and a single ordered stream.
Only capacity counters and explicit application/checkpoint reads reach the CPU.
"""

from frame_cpu import CpuFrameSession


class DeviceFrameSession(CpuFrameSession):
    def __init__(self, variants, directory, device, *, owns_device=True):
        self.device = device
        self.owns_device = owns_device
        self.condition_gates = {}
        try:
            super().__init__(variants, directory)
            self.environment.update(device.environment)
        except Exception:
            if self.owns_device:
                device.close()
            raise

    def _allocate(self, initial):
        result = {}
        try:
            for name, words in initial.items():
                result[name] = self.device.upload(words)
            return result
        except Exception:
            self._discard(result)
            raise

    def _discard(self, storage):
        for allocation in storage.values():
            self.device.free(allocation)

    def _synchronize(self):
        try:
            self.device.synchronize()
        except Exception:
            self.poisoned = True
            raise

    def _read(self, buffer, start, count):
        try:
            return self.device.read(buffer, start, count)
        except Exception:
            self.poisoned = True
            raise

    def _write(self, buffer, start, words):
        try:
            self.device.write(buffer, start, words)
        except Exception:
            self.poisoned = True
            raise

    def _copy(self, destination, dst_start, source, src_start, count):
        self.device.copy(destination, dst_start, source, src_start, count)

    def _compile(self, index):
        if index not in self.loaded_programs:
            v = self.variants[index]
            self.condition_gates[index] = tuple(
                sorted(
                    {
                        condition["gate"]
                        for condition in v["manifest"].get("conditions", {}).values()
                    }
                )
            )
            stages = v["manifest"]["program"]["stages"]
            compile_program = getattr(self.device, "compile_program", None)
            if compile_program is not None:
                self.loaded_programs[index] = compile_program(
                    v["sources"], stages, self.directory
                )
            else:
                self.loaded_programs[index] = [
                    self.device.compile(
                        v["sources"][s["source"]], s["bindings"], self.directory
                    )
                    for s in stages
                ]
        return self.loaded_programs[index]

    def _range(self, start, end, counts=None):
        v = self.variants[self.current]
        manifest = v["manifest"]
        stages = manifest["program"]["stages"]
        if not 0 <= start <= end <= len(stages):
            raise ValueError("Invalid stage range")
        capture = getattr(self.device, "capture_range", None)
        if capture is not None and end - start > 1 and manifest["gates"]:
            # Gate readbacks stay outside capture. Only conditional gate values
            # and the current cache bindings can change a segment's launches.
            gates = self.condition_gates[self.current]
            key = (
                id(self.storage),
                self.current,
                start,
                end,
                tuple(counts[g] for g in gates) if counts is not None else (),
                tuple(id(self.storage[a]) for a, _ in manifest.get("swaps", [])),
            )
            with capture(key) as record:
                if record:
                    self._launch_range(manifest, start, end, counts)
        else:
            self._launch_range(manifest, start, end, counts)

    def _launch_range(self, manifest, start, end, counts):
        stages = manifest["program"]["stages"]
        for i in range(start, end):
            s = stages[i]
            condition = manifest.get("conditions", {}).get(s["name"])
            if (
                condition is not None
                and counts[condition["gate"]] < condition["minimum"]
            ):
                continue
            # CUDA/Ascend indirect descriptors must already be lowered to a
            # device-side virtual grid, never read to choose a host launch size.
            if "indirect" in s:
                raise ValueError(
                    "Native indirect dispatch requires virtual-grid lowering"
                )
            args = [self.storage[s["buffer_map"][n]] for n in s["bindings"]["buffers"]]
            for _ in range(s["bindings"]["iterations"]):
                self.device.launch(self.compiled[i], args, s["bindings"])

    def close(self):
        try:
            super().close()
        finally:
            if self.owns_device:
                self.device.close()
