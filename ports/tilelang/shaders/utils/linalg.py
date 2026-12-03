"""Column-major native LU triangular solve for individual constraint right-hand sides."""

import tilelang.language as T
from kernel_support import f32


@T.macro
def lu_solve_in_place(Matrices, mat0, Pivots, piv0, Rhs, rhs0, n):
    for k in T.serial(n):
        p = T.cast(Pivots[piv0 + k], "int32")
        if p != k:
            tmp = Rhs[rhs0 + k]
            Rhs[rhs0 + k] = Rhs[rhs0 + p]
            Rhs[rhs0 + p] = tmp
    for i in T.serial(n):
        value = T.alloc_var("float32", init=f32(Rhs, rhs0 + i))
        for j in T.serial(i):
            value -= f32(Matrices, mat0 + j * n + i) * f32(Rhs, rhs0 + j)
        Rhs[rhs0 + i] = T.reinterpret(value, "uint32")
    for k in T.serial(n):
        i = n - 1 - k
        value = T.alloc_var("float32", init=f32(Rhs, rhs0 + i))
        for step in T.serial(k):
            j = i + 1 + step
            value -= f32(Matrices, mat0 + j * n + i) * f32(Rhs, rhs0 + j)
        diag = f32(Matrices, mat0 + i * n + i)
        Rhs[rhs0 + i] = T.reinterpret(
            T.if_then_else(diag != 0.0, value / diag, 0.0), "uint32"
        )
