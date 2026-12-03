"""Per-substep actuator delay tick in native environment-major storage."""

import tilelang.language as T
from kernel_support import f32


@T.macro
def gpu_mb_delay_tick(Delay, env, count, delay_stride):
    if env < count:
        ix = env * delay_stride
        Delay[ix] = T.reinterpret(f32(Delay, ix) + 1.0, "uint32")
