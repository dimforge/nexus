"""Build command/cache contracts with a fake compiler; no vendor compilation claim."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from device_compiler import DeviceCompiler


class DeviceCompilerTests(unittest.TestCase):
    def test_cuda_builds_distinct_abis_concurrently_and_loads_on_context_thread(self):
        import threading
        from unittest.mock import Mock
        from device_cuda import CudaDevice

        device = CudaDevice.__new__(CudaDevice)
        device.compiler = Mock()
        device.environment = {}
        caller = threading.get_ident()
        barrier = threading.Barrier(2)

        def build(source, bindings, directory):
            self.assertNotEqual(threading.get_ident(), caller)
            barrier.wait(timeout=5)
            return source, {}

        def load(binary, receipt, bindings):
            self.assertEqual(threading.get_ident(), caller)
            return binary

        device.compiler.compile.side_effect = build
        device._load_function = load
        stages = [
            {
                "source": name,
                "bindings": {"entry": "k", "buffers": ["X"], "blocks": i + 1},
            }
            for i, name in enumerate(("a", "b", "a"))
        ]
        with patch.dict(os.environ, NEXUS_TILELANG_COMPILE_JOBS="2"):
            result = device.compile_program(
                {"a": "first", "b": "second"}, stages, Path(".")
            )
        self.assertEqual(result, ["first", "second", "first"])
        self.assertEqual(device.compiler.compile.call_count, 2)

    def test_nvcc_uses_conforming_host_preprocessor_on_windows(self):
        compiler = DeviceCompiler.__new__(DeviceCompiler)
        compiler.target, compiler.executable = "cuda", "nvcc"
        compiler.architecture, compiler.templates = "compute_80", Path("templates")
        paths = Path("x.cu"), Path("x.ptx")
        command = compiler.command(*paths)
        self.assertEqual("-Xcompiler=/Zc:preprocessor" in command, os.name == "nt")

    def test_strict_flags_cache_reuse_corruption_and_failed_build_logs(self):
        with (
            tempfile.TemporaryDirectory(prefix="compiler fixture ") as tmp,
            patch.dict(os.environ),
        ):
            os.environ.pop("NEXUS_TILELANG_DEVICE_CACHE", None)
            root = Path(tmp)
            for target in ("cuda", "ascend"):
                (root / "src/tl_templates" / target).mkdir(parents=True)
            script = root / "fake-compiler.py"
            script.write_text(
                f"#!{sys.executable}\n"
                + """import sys
from pathlib import Path

if "--version" in sys.argv:
    print("TEST ONLY compiler 1")
    raise SystemExit(0)

source = next(Path(arg) for arg in sys.argv if arg.endswith((".cu", ".asc")))
if "FAIL_TEST" in source.read_text():
    print("TEST ONLY intentional compile failure")
    raise SystemExit(2)

output = Path(sys.argv[sys.argv.index("-o") + 1])
output.write_bytes(b"TEST ONLY binary")
""",
                encoding="utf8",
            )
            if os.name == "nt":
                executable = root / "fake-compiler.cmd"
                executable.write_text(f'@echo off\n"{sys.executable}" "{script}" %*\n')
            else:
                executable = script
                executable.chmod(0o755)
            compiler = DeviceCompiler("cuda", executable=executable, templates=root)
            bindings = {"entry": "kernel", "buffers": ["X"], "shared_memory_bytes": 256}
            binary, receipt = compiler.compile("example", bindings, root / "cache")
            original = binary.stat().st_mtime_ns
            self.assertEqual(receipt["device_execution"], "not_run")
            compiler.compile("example", bindings, root / "cache")
            self.assertEqual(binary.stat().st_mtime_ns, original)
            binary.write_bytes(b"corrupt")
            compiler.compile("example", bindings, root / "cache")
            self.assertEqual(binary.read_bytes(), b"TEST ONLY binary")
            second, _ = compiler.compile(
                "example", dict(bindings, shared_memory_bytes=512), root / "cache"
            )
            self.assertNotEqual(binary, second)
            original_command = compiler.command
            with patch.object(
                compiler,
                "command",
                side_effect=lambda source, output: [
                    *original_command(source, output),
                    "-DTEST_CHANGED_COMPILER_FLAG=1",
                ],
            ):
                changed_flags, _ = compiler.compile("example", bindings, root / "cache")
            self.assertNotEqual(binary, changed_flags)
            with self.assertRaisesRegex(RuntimeError, "source and log"):
                compiler.compile("FAIL_TEST", bindings, root / "cache")
            failed = list((root / "cache").glob("*.failed"))
            self.assertEqual(len(failed), 1)
            self.assertEqual((failed[0] / "kernel.cu").read_text(), "FAIL_TEST")
            self.assertIn(
                "intentional compile failure", (failed[0] / "build.json").read_text()
            )
            command = compiler.command(Path("x.cu"), Path("x.ptx"))
            for flag in (
                "--fmad=false",
                "--ftz=false",
                "--prec-div=true",
                "--prec-sqrt=true",
                "-arch=compute_80",
            ):
                self.assertIn(flag, command)
            ascend = DeviceCompiler("ascend", executable=executable, templates=root)
            command = ascend.command(Path("x.asc"), Path("x.so"))
            self.assertIn("--npu-arch=dav-3510", command)
            self.assertIn("-ffp-contract=off", command)
