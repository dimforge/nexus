"""Live manifold ownership, row allocation, warmstarting and link-state publication."""

import tilelang.language as T
from kernel_support import f32
from shaders.dynamics.multibody.contact_constraints import (
    gpu_mb_init_contact_constraints,
    gpu_mb_transfer_contact_warmstart,
    mb_contact_owner,
)


def make_phases(l, scene, c):
    s = c["buffer_words"]
    m, r = l["mb"], l["contact_row"]
    batches, count, capacity = c["batches"], c["count"], c["row_capacity"]
    slots = c["manifold_capacity"]
    owner = mb_contact_owner(l, scene)
    emit = gpu_mb_init_contact_constraints(l, scene)
    transfer = gpu_mb_transfer_contact_warmstart(l)

    def tensor(name):
        return T.Tensor((s[name],), "uint32")

    def index_stage(scatter):
        @T.prim_func
        def apply(
            Manifolds: tensor("Manifolds"),
            BodyToLink: tensor("BodyToLink"),
            Infos: tensor("Infos"),
            Plan: tensor("Plan"),
            MbCounts: tensor("MbCounts"),
            MbIndex: tensor("MbIndex"),
            Demand: tensor("Demand"),
        ):
            with T.Kernel((slots + 63) // 64, threads=64) as block:
                i = block * 64 + T.get_thread_binding()
                if i < T.cast(Plan[scene["plan"]["bound"]], "int32"):
                    who = T.alloc_local((4,), "int32")
                    owner(Manifolds, BodyToLink, Infos, i, batches, who)
                    if who[0] >= 0:
                        if scatter:
                            ix = T.atomic_add(
                                MbCounts[2 * who[0] + 1],
                                T.uint32(0xFFFFFFFF),
                                return_prev=True,
                            )
                            p = 4 * T.cast(
                                Infos[who[0] * l["mb_words"] + m["contact_index_start"]]
                                + ix
                                - 1,
                                "int32",
                            )
                            MbIndex[p] = T.cast(i, "uint32")
                            for k in T.unroll(3):
                                MbIndex[p + 1 + k] = T.cast(who[k + 1], "uint32")
                        else:
                            sz = Manifolds[
                                i * scene["contact_words"]
                                + scene["contact"]["contact"]
                                + scene["manifold"]["len"]
                            ]
                            T.atomic_add(MbCounts[2 * who[0]], sz * 3)
                            T.atomic_add(MbCounts[2 * who[0] + 1], T.uint32(1))
                            T.atomic_add(Demand[0], sz * 3)

        return apply

    @T.prim_func
    def scan(
        Infos: tensor("Infos"), MbCounts: tensor("MbCounts"), Demand: tensor("Demand")
    ):
        with T.Kernel(1, threads=256):
            lane = T.get_thread_binding()
            chunk = (count + 255) // 256
            totals = T.alloc_shared((3, 256), "uint32")
            prefix = T.alloc_local((3,), "uint32")
            for j in T.unroll(3):
                prefix[j] = T.uint32(0)
            for i in T.serial(lane * chunk, T.min((lane + 1) * chunk, count)):
                demand = MbCounts[2 * i]
                reserve = T.min(demand, T.uint32(l["slot_reserve"]))
                prefix[0] += reserve
                prefix[1] += demand - reserve
                prefix[2] += MbCounts[2 * i + 1]
            for j in T.unroll(3):
                totals[j, lane] = prefix[j]
            for level in T.unroll(8):
                T.sync_threads()
                if lane >= 1 << level:
                    for j in T.unroll(3):
                        prefix[j] += totals[j, lane - (1 << level)]
                T.sync_threads()
                for j in T.unroll(3):
                    totals[j, lane] = prefix[j]
            T.sync_threads()
            for j in T.unroll(3):
                prefix[j] = T.if_then_else(
                    lane == 0, T.uint32(0), totals[j, T.max(lane - 1, 0)]
                )
            extra_budget = T.uint32(capacity) - T.min(
                T.uint32(capacity), totals[0, 255]
            )
            for i in T.serial(lane * chunk, T.min((lane + 1) * chunk, count)):
                mb = i * l["mb_words"]
                reserve = T.min(MbCounts[2 * i], T.uint32(l["slot_reserve"]))
                extra = MbCounts[2 * i] - reserve
                start = T.min(
                    T.uint32(capacity), prefix[0] + T.min(extra_budget, prefix[1])
                )
                Infos[mb + m["old_contact_constraint_start"]] = Infos[
                    mb + m["contact_constraint_start"]
                ]
                Infos[mb + m["old_contact_constraint_count"]] = Infos[
                    mb + m["contact_constraint_count"]
                ]
                Infos[mb + m["contact_constraint_start"]] = start
                Infos[mb + m["contact_constraint_count"]] = T.min(
                    T.uint32(capacity) - start,
                    reserve
                    + T.min(extra, extra_budget - T.min(prefix[1], extra_budget)),
                )
                Infos[mb + m["contact_index_start"]] = prefix[2]
                Infos[mb + m["contact_index_len"]] = MbCounts[2 * i + 1]
                prefix[0] += reserve
                prefix[1] += extra
                prefix[2] += MbCounts[2 * i + 1]
                MbCounts[2 * i] = T.uint32(0)
            if lane == 0:
                Demand[0] = totals[0, 255] + totals[1, 255]

    @T.prim_func
    def initialize(
        Manifolds: tensor("Manifolds"),
        ColliderPoses: tensor("ColliderPoses"),
        SolverPoses: tensor("SolverPoses"),
        WorldMass: tensor("WorldMass"),
        Workspace: tensor("Workspace"),
        Infos: tensor("Infos"),
        MbIndex: tensor("MbIndex"),
        ContactRows: tensor("ContactRows"),
        Softness: tensor("Softness"),
    ):
        with T.Kernel((count + 63) // 64, threads=64) as block:
            i = block * 64 + T.get_thread_binding()
            if i < count:
                emit(
                    Manifolds,
                    ColliderPoses,
                    SolverPoses,
                    WorldMass,
                    Workspace,
                    Infos,
                    MbIndex,
                    ContactRows,
                    Softness,
                    i,
                    batches,
                )

    @T.prim_func
    def warm(
        Infos: tensor("Infos"),
        ContactRows: tensor("ContactRows"),
        OldContactRows: tensor("OldContactRows"),
        ContactColumns: tensor("ContactColumns"),
        Softness: tensor("Softness"),
        Dofs: tensor("Dofs"),
        BatchIds: tensor("BatchIds"),
    ):
        with T.Kernel(count, threads=64) as i:
            lane = T.get_thread_binding()
            mb = i * l["mb_words"]
            base = T.cast(Infos[mb + m["contact_constraint_start"]], "int32")
            sz = T.cast(Infos[mb + m["contact_constraint_count"]], "int32")
            old = T.cast(Infos[mb + m["old_contact_constraint_start"]], "int32")
            nold = T.cast(Infos[mb + m["old_contact_constraint_count"]], "int32")
            coeff = f32(Softness, l["softness"]["warmstart_coefficient"])
            for tile in T.serial((sz // 3 + 63) // 64):
                slot = 3 * (tile * 64 + lane)
                if slot < sz and coeff != 0.0:
                    transfer(ContactRows, OldContactRows, base + slot, old, nold, coeff)
            T.sync_threads()
            if (
                lane < T.cast(Infos[mb + m["ndofs"]], "int32")
                and sz > 0
                and coeff != 0.0
            ):
                dof = (
                    T.cast(Infos[mb + m["first_dof"]], "int32") + lane
                ) * batches + i % batches
                cap = T.cast(BatchIds[l["batch"]["dof_batch_capacity"]], "int32")
                v = T.alloc_var("float32", init=f32(Dofs, dof))
                for j in T.serial(sz):
                    impulse = f32(
                        ContactRows, (base + j) * l["contact_row_words"] + r["impulse"]
                    )
                    if impulse != 0.0:
                        v += impulse * f32(
                            ContactColumns, (2 * (base + j) + 1) * cap + lane
                        )
                Dofs[dof] = T.reinterpret(v, "uint32")

    def stage(name, k, blocks, threads):
        return {
            "name": name,
            "kernel": k,
            "blocks": blocks,
            "threads": threads,
            "buffer_map": {n: n for n in s},
        }

    groups = (slots + 63) // 64

    @T.prim_func
    def reset(MbCounts: tensor("MbCounts")):
        with T.Kernel((2 * count + 63) // 64, threads=64) as block:
            i = block * 64 + T.get_thread_binding()
            if i < 2 * count:
                MbCounts[i] = T.uint32(0)

    counted = stage("gpu_mb_count_contact_constraints", index_stage(False), groups, 64)
    counted["capacity_gate"] = {
        "id": "mb_contact_rows",
        "capacity": capacity,
        "counters": [{"buffer": "Demand", "word": 0}],
    }
    return [
        stage("clear_mb_contact_counts", reset, (2 * count + 63) // 64, 64),
        counted,
        stage("gpu_mb_cons_offsets_scan", scan, 1, 256),
        stage("gpu_mb_scatter_contact_index", index_stage(True), groups, 64),
        stage("gpu_mb_init_contact_constraints", initialize, (count + 63) // 64, 64),
        stage("gpu_mb_transfer_contact_warmstart", warm, count, 64),
    ]
