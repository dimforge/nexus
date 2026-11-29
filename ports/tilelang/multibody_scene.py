"""Build a resident articulated frame from typed Nexus uploads and ordinary collision storage."""

import json

import numpy as np
from multibody_dynamics_validation import dynamics_masks
from multibody_validation import BUFFERS, output_masks

ALIASES = {"BatchIds": "MbBatchIds", "Manifolds": "Contacts", "FreeVel": "Velocities"}


def prepare(archive, output, scene, c, initial, target):
    if target != "cuda":
        raise ValueError("Articulated scene execution requires the CUDA backend")
    metadata = json.loads((archive / "scene.json").read_text())
    if (
        c["substeps"] != 1
        or c.get("joint_count")
        or any(metadata["articulations"].values())
    ):
        raise ValueError(
            "Articulated CUDA scenes currently require one substep, internal joints and no contact sensors"
        )
    l = json.loads((output / "native/multibody-layout.json").read_text())

    def read(name):
        data = np.fromfile(archive / (name + ".bin"), np.uint32)
        if data.nbytes != metadata["buffer_bytes"][name]:
            raise ValueError(f"Articulated upload length differs for {name}")
        return data

    data = {
        n: read("Mb" + n)
        for n in (
            "Infos",
            "Statics",
            "Workspace",
            "Dofs",
            "Delay",
            "Couplings",
            "BodyToLink",
            "Softness",
        )
    }
    ids = read("BatchIds")

    def field(key):
        return int(ids[l["batch"][key]])

    batches = field("num_batches")
    count = batches * field("multibodies_len")
    cap = field("dof_batch_capacity")
    row_cap = max(field("mb_contact_constraints_capacity"), 3 * c["pair_capacity"])
    infos = data["Infos"].reshape(-1, l["mb_words"])[:count]
    body_map = data["BodyToLink"].reshape(-1, 2)
    local = initial["LocalMass"].reshape(-1, scene["local_words"]).view(np.float32)
    n = c["body_count"]
    if len(body_map) < n:
        raise ValueError("Incomplete body-to-link mapping")
    free = body_map[:n, 0] == 0xFFFFFFFF
    for key in ("local_inv_mass", "local_inv_inertia"):
        i = scene[key]
        if np.any(local[:n, i : i + 3][free]):
            raise ValueError(
                "The articulated scene schedule supports links and static scenery"
            )
    if np.any(initial["Velocities"].reshape(-1, scene["velocity_words"])[:n][free]):
        raise ValueError(
            "Moving free bodies require the mixed rigid/articulated solver"
        )
    materials = initial["Materials"].reshape(-1, scene["material_words"])[
        : c["collider_count"]
    ]
    if np.any(materials[:, scene["material"]["restitution"]].view(np.float32) != 0.0):
        raise ValueError("Articulated restitution requires the end-of-step bounce pass")
    for fieldname in (
        "contact_constraint_start",
        "contact_constraint_count",
        "old_contact_constraint_start",
        "old_contact_constraint_count",
        "contact_index_start",
        "contact_index_len",
    ):
        infos[:, l["mb"][fieldname]] = 0

    def extent(offset, nwords):
        return max(
            (
                int(row[l["mb"][offset]]) * batches + (i % batches + 1) * nwords(row)
                for i, row in enumerate(infos)
            ),
            default=1,
        )

    def nd(row):
        return int(row[l["mb"]["ndofs"]])

    def nl(row):
        return int(row[l["mb"]["num_links"]])

    sizes = {
        "Jacobians": extent("jacobian_offset", lambda row: nl(row) * 6 * nd(row)),
        "Matrices": extent("mass_matrix_offset", lambda row: nd(row) ** 2),
        "Pivots": cap * batches,
        "Accelerations": cap * batches,
        "Wrenches": 6 * field("links_batch_capacity") * batches,
        "Rows": field("mb_joint_constraints_batch_capacity")
        * batches
        * l["joint_row_words"],
        "Columns": field("mb_joint_constraint_columns_batch_capacity") * batches,
        "ContactRows": row_cap * l["contact_row_words"],
        "OldContactRows": row_cap * l["contact_row_words"],
        "ContactColumns": row_cap * 2 * cap,
        "MbIndex": c["contact_capacity"] * 4,
        "MbCounts": count * 2,
        "Demand": 1,
    }
    deterministic = bool(ids[scene["batch"]["deterministic"]])
    if deterministic:
        sizes["StableMbIndex"] = sizes["MbIndex"]
    for name, size in sizes.items():
        data[name] = np.zeros(max(size, 1), np.uint32)
    data["FrameWorkspace"] = np.zeros_like(data["Workspace"])
    data["FramePoses"] = np.zeros_like(initial["Poses"])
    data["Dt"] = initial["RbdParams"][
        scene["rbd_params"]["dt"] : scene["rbd_params"]["dt"] + 1
    ].copy()
    initial.update(data, MbBatchIds=ids)
    mb = {
        "count": count,
        "groups": (count + 63) // 64,
        "batches": batches,
        "pack_lanes": field("mb_pack_lanes"),
        "max_ndofs": field("mb_max_ndofs"),
        "joints": True,
        "contacts": True,
        "pgs": c["pgs"],
        "iterations": 1,
        "row_capacity": row_cap,
        "manifold_capacity": c["contact_capacity"],
        "friction_in_bias": bool(
            initial["RbdParams"][scene["rbd_params"]["friction_in_bias_pass"]]
        ),
    }
    names = (
        *BUFFERS,
        "Jacobians",
        "Matrices",
        "Pivots",
        "Wrenches",
        "Gravity",
        "Rows",
        "Columns",
        "Delay",
        "Couplings",
        "Softness",
        "ContactRows",
        "ContactColumns",
        "FreeVel",
    )
    arrays = {n: initial[ALIASES.get(n, n)] for n in names}
    mb["buffer_words"] = {n: len(v) for n, v in arrays.items()}
    masks = output_masks(
        l, dict(mb, buffer_words={n: len(arrays[n]) for n in BUFFERS}), arrays
    )
    dynamics_masks(l, mb, arrays, masks)
    for n in (
        "OldContactRows",
        "BodyToLink",
        "Manifolds",
        "SolverPoses",
        "ColliderPoses",
        "Plan",
        "WorldMass",
        "MbCounts",
        "MbIndex",
        "Demand",
    ):
        mb["buffer_words"][n] = len(initial[ALIASES.get(n, n)])
    for i, row in enumerate(infos):
        env = i % batches
        stat = data["Statics"].reshape(-1, l["ls_quads"], batches, 4)
        first = int(row[l["mb"]["first_link"]])
        for k in range(nl(row)):
            rb = int(stat[first + k, l["rb_id"] // 4, env, l["rb_id"] % 4])
            if rb >= c["bodies_per_batch"] or tuple(body_map[rb * batches + env]) != (
                i // batches,
                k,
            ):
                raise ValueError(
                    "Link-to-body mapping disagrees with the body topology"
                )
    if deterministic:
        mb["buffer_words"]["StableMbIndex"] = sizes["StableMbIndex"]
    from multibody_staged import tree_shape

    mb["staged_tree"] = tree_shape(l, infos, batches, c["bodies_per_batch"], cap)
    initial["BatchIds"][scene["batch"]["deterministic"]] = int(deterministic)
    c.update(articulations=mb, color_checks=False, canonicalize_contacts=deterministic)
    if metadata.get("articulated_brute_force"):
        c["broadphase"] = "brute_force"
    c["buffer_words"].update({n: len(a) for n, a in initial.items()})
    scene["multibody"] = l


def append_frame(plans, scene, c, target):
    from multibody_dynamics_kernels import make_program
    from multibody_scene_kernels import make_phases

    mb, l = c["articulations"], scene["multibody"]
    device = make_program(l, mb, target)
    if mb["staged_tree"]:
        from multibody_staged import make_stages

        fk, rhs = make_stages(l, mb)
        replacements = {
            "kinematics_before_dynamics": fk,
            "gpu_mb_recursive_forces": rhs,
        }
        for stage in device:
            if stage["name"] in replacements:
                stage.update(kernel=replacements[stage["name"]], blocks=mb["batches"])
    clear, count, scan, scatter, emit, warm = make_phases(l, scene, mb)
    import memory_kernels

    reset = {
        "name": "reset_multibody_demand",
        "kernel": memory_kernels.reset(1, target),
        "blocks": 1,
        "threads": 64,
        "buffer_map": {"Data": "Demand"},
    }
    contact_stages = [scan, scatter]
    if c["canonicalize_contacts"]:
        from shaders.dynamics.canonical_order import gpu_stabilize_mb_contact_index

        contact_stages.append(
            {
                "name": "gpu_stabilize_mb_contact_index",
                "kernel": gpu_stabilize_mb_contact_index(l, mb),
                "blocks": mb["count"],
                "threads": 64,
                "buffer_map": {n: n for n in ("Infos", "MbIndex", "StableMbIndex")},
            }
        )
        del emit["buffer_map"]["StableMbIndex"]
        emit["buffer_map"]["MbIndex"] = "StableMbIndex"
    contact_stages.append(emit)
    stages = [reset, clear, count]
    # Native init_step publishes FK before collision. Generalized coordinates
    # advance later in the step, and become visible poses on the next init_step.
    pre = device[0]
    if pre["name"] != "kinematics_before_dynamics":
        raise ValueError("Articulated dynamics requires initial forward kinematics")
    for stage in device[1:]:
        if stage["name"] == "gpu_mb_kinematics_serial":
            continue
        if stage["name"] == "gpu_mb_finalize_contact_constraints":
            stages.extend(contact_stages)
        stages.append(stage)
        if stage["name"] == "gpu_mb_finalize_contact_constraints":
            stages.append(warm)
    aliases = dict(ALIASES)
    if not c["canonicalize_contacts"]:
        aliases["Manifolds"] = "RawContacts"
    for stage in stages:
        plans.append(
            dict(
                stage,
                buffer_map={
                    n: aliases.get(v, v) for n, v in stage["buffer_map"].items()
                },
            )
        )

    # Keep public state transactional through all three capacity checks.
    scratch = {"Workspace": "FrameWorkspace", "Poses": "FramePoses"}
    plans.insert(
        0,
        dict(
            pre, buffer_map={n: aliases.get(v, v) for n, v in pre["buffer_map"].items()}
        ),
    )
    for stage in plans:
        stage["buffer_map"] = {
            n: scratch.get(v, v) for n, v in stage["buffer_map"].items()
        }
    copies = []
    for source, dest in scratch.items():
        words = c["buffer_words"][source]
        copies.append(
            {
                "name": "stage_" + source,
                "kernel": memory_kernels.copy(words, target),
                "blocks": (words + 63) // 64,
                "threads": 64,
                "buffer_map": {"Source": source, "Dest": dest},
            }
        )
    plans[:0] = copies
