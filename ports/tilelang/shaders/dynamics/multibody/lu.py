"""Packed partial-pivot LU and triangular solves over independent articulated systems."""

import tilelang.language as T
from kernel_support import f32


def lu_factor_in_shared_packed(width, max_n):
    @T.macro
    def factor(mat, piv, inv_diag, slot, lane, active, n, Pivots, offset):
        for k in T.serial(max_n):
            if active and lane == 0 and k < n:
                pivot = T.alloc_var("int32", init=k)
                largest = T.alloc_var("float32", init=T.abs(mat[slot, k, k]))
                for rr in T.serial(n - k - 1):
                    r = k + 1 + rr
                    av = T.abs(mat[slot, k, r])
                    if av > largest:
                        pivot, largest = r, av
                piv[slot] = pivot
                Pivots[offset + k] = T.cast(pivot, "uint32")
            T.sync_threads()
            if active and k < n and lane < n and piv[slot] != k:
                v = mat[slot, lane, k]
                mat[slot, lane, k] = mat[slot, lane, piv[slot]]
                mat[slot, lane, piv[slot]] = v
            T.sync_threads()
            if active and k < n and lane == 0:
                akk = mat[slot, k, k]
                inv_diag[slot] = T.if_then_else(akk != 0.0, 1.0 / akk, 0.0)
            T.sync_threads()
            if active and k < lane and lane < n:
                mat[slot, k, lane] *= inv_diag[slot]
            T.sync_threads()
            if active and k < lane and lane < n:
                akj = mat[slot, lane, k]
                for rr in T.serial(n - k - 1):
                    r = k + 1 + rr
                    mat[slot, lane, r] -= mat[slot, k, r] * akj
            T.sync_threads()

    return factor


def lu_triangular_solve_in_place_packed(width, max_n):
    rounds = width.bit_length() - 1

    @T.macro
    def solve(mat, x, partial, slot, lane, active, n, Pivots, offset):
        if active and lane == 0:
            for k in T.serial(n):
                p = T.cast(Pivots[offset + k], "int32")
                if p != k:
                    old = x[slot, k]
                    x[slot, k] = x[slot, p]
                    x[slot, p] = old
        T.sync_threads()
        for phase in T.unroll(2):
            for k in T.serial(max_n):
                row = T.if_then_else(phase == 0, k, T.max(n - 1 - k, 0))
                partial[slot, lane] = 0.0
                if (
                    active
                    and k < n
                    and lane < n
                    and ((phase == 0 and lane < row) or (phase == 1 and lane > row))
                ):
                    partial[slot, lane] = mat[slot, lane, row] * x[slot, lane]
                T.sync_threads()
                for level in T.unroll(rounds):
                    step = width >> (level + 1)
                    if lane < step:
                        partial[slot, lane] += partial[slot, lane + step]
                    T.sync_threads()
                if active and k < n and lane == 0:
                    value = x[slot, row] - partial[slot, 0]
                    if phase == 0:
                        x[slot, row] = value
                    else:
                        diag = mat[slot, row, row]
                        x[slot, row] = T.if_then_else(diag != 0.0, value / diag, 0.0)
                T.sync_threads()

    return solve


def factor_solve(width, max_n):
    factor = lu_factor_in_shared_packed(width, max_n)
    solve = lu_triangular_solve_in_place_packed(width, max_n)
    slots = 64 // width

    @T.macro
    def one(Matrices, Accelerations, Pivots, mat0, gen0, n, slot, lane, active):
        mat = T.alloc_shared((slots, width, width), "float32")
        x = T.alloc_shared((slots, width), "float32")
        partial = T.alloc_shared((slots, width), "float32")
        piv = T.alloc_shared((slots,), "int32")
        inv = T.alloc_shared((slots,), "float32")
        if active and lane < n:
            for r in T.serial(n):
                mat[slot, lane, r] = f32(Matrices, mat0 + lane * n + r)
            x[slot, lane] = f32(Accelerations, gen0 + lane)
        T.sync_threads()
        factor(mat, piv, inv, slot, lane, active, n, Pivots, gen0)
        solve(mat, x, partial, slot, lane, active, n, Pivots, gen0)
        if active and lane < n:
            for r in T.serial(n):
                Matrices[mat0 + lane * n + r] = T.reinterpret(
                    mat[slot, lane, r], "uint32"
                )
            Accelerations[gen0 + lane] = T.reinterpret(x[slot, lane], "uint32")

    return one
