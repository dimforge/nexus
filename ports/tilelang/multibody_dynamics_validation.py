"""Validate native reduced-coordinate storage before specializing a GPU dispatch."""

import numpy as np


def dynamics_masks(l, case, arrays, masks):
    b = arrays["BatchIds"]

    def field(name):
        return int(b[l["batch"][name]])

    stride, count = field("num_batches"), field("multibodies_len")
    width, max_n = case["pack_lanes"], case["max_ndofs"]
    if (
        field("mass_matrix_acc_section_offset") != 0
        or width not in (1, 2, 4, 8, 16, 32, 64)
        or width < max_n
        or width != field("mb_pack_lanes")
        or max_n != field("mb_max_ndofs")
    ):
        raise ValueError("Unsupported multibody dynamics layout")
    if (
        case["buffer_words"] != {n: len(v) for n, v in arrays.items()}
        or len(arrays["Dt"]) != 1
        or len(arrays["Gravity"]) != 4
    ):
        raise ValueError("Invalid dynamics tensor sizes")
    if (
        len(arrays["Dofs"]) < 6 * field("dof_batch_capacity") * stride
        or len(arrays["Wrenches"]) < 6 * field("links_batch_capacity") * stride
    ):
        raise ValueError("Invalid parameter or wrench capacity")
    for n in ("Jacobians", "Matrices", "Pivots", "Gravity", "Wrenches"):
        masks[n] = np.zeros(len(arrays[n]), dtype=bool)
    records = arrays["Infos"].reshape(-1, l["mb_words"])
    if case.get("contacts"):
        for name in ("ContactRows", "ContactColumns", "FreeVel"):
            masks[name] = np.zeros(len(arrays[name]), dtype=bool)
        contact_rows = arrays["ContactRows"].reshape(-1, l["contact_row_words"])
        free_vel = arrays["FreeVel"].reshape(-1, l["velocity_words"])
        free_owners = {}
    if case.get("joints"):
        if (
            case["batches"] != stride
            or not isinstance(case["pgs"], int)
            or case["pgs"] < 1
        ):
            raise ValueError("Invalid joint solve configuration")
        if len(arrays["Dofs"]) < 7 * field("dof_batch_capacity") * stride:
            raise ValueError("Missing joint friction section")
        for name in ("Rows", "Columns", "Softness", "Delay", "Couplings"):
            masks[name] = np.zeros(len(arrays[name]), dtype=bool)
        if len(arrays["Delay"]) < (2 + field("links_batch_capacity")) * stride or max(
            l["softness"].values()
        ) >= len(arrays["Softness"]):
            raise ValueError("Incomplete actuator or coefficient buffers")
        masks["Delay"][
            : (2 + field("links_batch_capacity")) * stride : 2
            + field("links_batch_capacity")
        ] = True
    for idx in range(count):
        for env in range(stride):
            info = records[idx * stride + env]

            def mb(name, info=info):
                return int(info[l["mb"][name]])

            n, links, first = mb("ndofs"), mb("num_links"), mb("first_link")
            if n > max_n:
                raise ValueError("Articulation exceeds packed LU width")
            if case.get("contacts"):
                r = l["contact_row"]
                start, num = (
                    mb("contact_constraint_start"),
                    mb("contact_constraint_count"),
                )
                cap = field("dof_batch_capacity")
                if (
                    num % 3
                    or start + num > len(contact_rows)
                    or (start + num) * 2 * cap > len(arrays["ContactColumns"])
                ):
                    raise ValueError("Invalid multibody contact segment")
                for j in range(num):
                    i = start + j
                    row = contact_rows[i]
                    if (
                        row[r["kind"]]
                        != l["contact_kinds"]["tangent" if j % 3 else "normal"]
                        or row[r["normal_constraint_slot"]] != j - j % 3
                        or row[r["link_id"]] >= links
                    ):
                        raise ValueError("Invalid contact row or friction triplet")
                    free = int(row[r["free_body_id"]])
                    if free == 0xFFFFFFFF:
                        if row[r["link_id_b"]] >= links:
                            raise ValueError("Invalid second link in self contact")
                    else:
                        if free >= len(free_vel) or free % stride != env:
                            raise ValueError("Invalid free contact body")
                        im = row[r["free_body_im"]].view(np.float32)
                        angular = row[r["ii_ang_jac"] : r["ii_ang_jac"] + 3].view(
                            np.float32
                        )
                        if im or np.any(angular):
                            if free_owners.setdefault(free, (idx, env)) != (idx, env):
                                raise ValueError(
                                    "Contact sweeps share a writable free-body velocity"
                                )
                            for fieldname in ("linear", "angular"):
                                w = (
                                    free * l["velocity_words"]
                                    + l["velocity"][fieldname]
                                )
                                masks["FreeVel"][w : w + 3] = True
                    off = i * l["contact_row_words"]
                    if masks["ContactRows"][off + r["impulse"]]:
                        raise ValueError("Multibody contact segments overlap")
                    for key in ("impulse", "inv_lhs"):
                        masks["ContactRows"][off + r[key]] = True
                    for off in (2 * i * cap, (2 * i + 1) * cap):
                        masks["ContactColumns"][off : off + n] = True
            if case.get("joints"):
                slots = mb("max_constraints")
                start = env * field("mb_joint_constraints_batch_capacity") + mb(
                    "first_constraint"
                )
                col = env * field("mb_joint_constraint_columns_batch_capacity") + mb(
                    "first_constraint"
                ) * field("dof_batch_capacity")
                c0 = env * field("mb_dof_couplings_batch_capacity") + mb(
                    "first_coupling"
                )
                if (
                    (start + slots) * l["joint_row_words"] > len(arrays["Rows"])
                    or col + slots * field("dof_batch_capacity")
                    > len(arrays["Columns"])
                    or (c0 + mb("num_couplings")) * l["coupling_words"]
                    > len(arrays["Couplings"])
                ):
                    raise ValueError("Invalid joint row, column or coupling range")
                couplings = arrays["Couplings"].reshape(-1, l["coupling_words"])
                for coupling in couplings[c0 : c0 + mb("num_couplings")]:
                    for side in ("1", "2"):
                        joint_axis = int(coupling[l["coupling"]["link_axis" + side]])
                        if (
                            (joint_axis & 65535) >= links
                            or joint_axis >> 16 >= 6
                            or coupling[l["coupling"]["dof" + side]] >= n
                        ):
                            raise ValueError("Invalid coupled multibody coordinate")
                if np.any(
                    masks["Rows"][
                        start * l["joint_row_words"] : (start + slots)
                        * l["joint_row_words"]
                    ]
                ):
                    raise ValueError("Overlapping joint row regions")
                for j in range(slots):
                    masks["Rows"][
                        (start + j) * l["joint_row_words"] : (start + j + 1)
                        * l["joint_row_words"]
                    ] = True
                    i = col + j * field("dof_batch_capacity")
                    masks["Columns"][i : i + n] = True
            for name, offset, size in (
                ("Jacobians", mb("jacobian_offset"), links * 6 * n),
                ("Matrices", mb("mass_matrix_offset"), n * n),
                ("Pivots", mb("first_dof"), n),
                ("Accelerations", mb("first_dof"), n),
            ):
                start = offset * stride + env * size
                region = masks[name][start : start + size]
                if len(region) != size or np.any(region):
                    raise ValueError(f"Invalid or overlapping {name} region")
                region[:] = True
            for k in range(first, first + links):
                masks["Workspace"].reshape(-1, l["ws_quads"], stride, 4)[
                    k, l["ws_kin_acc"] : l["ws_kin_acc"] + 2, env
                ] = True
                masks["Wrenches"].reshape(-1, stride, 6)[k, env] = True
    return masks


def joint_column_residuals(arrays, layout):
    """Check normalized backward error of each active M x = J-transpose in f64."""
    b = arrays["BatchIds"]

    def field(name):
        return int(b[layout["batch"][name]])

    stride, count, capacity = (
        field("num_batches"),
        field("multibodies_len"),
        field("dof_batch_capacity"),
    )
    infos = arrays["Infos"].reshape(-1, layout["mb_words"])
    rows = arrays["Rows"].reshape(-1, layout["joint_row_words"])
    r = layout["joint_row"]
    worst = 0.0
    for idx in range(count * stride):
        env = idx % stride

        def mb(name, info=infos[idx]):
            return int(info[layout["mb"][name]])

        n, slots = mb("ndofs"), mb("max_constraints")
        if not n:
            continue
        mat = mb("mass_matrix_offset") * stride + env * n * n
        lu = (
            arrays["Matrices"][mat : mat + n * n]
            .view(np.float32)
            .reshape(n, n)
            .T.astype(float)
        )
        pm = (np.tril(lu, -1) + np.eye(n)) @ np.triu(lu)
        pv = mb("first_dof") * stride + env * n
        piv = arrays["Pivots"][pv : pv + n]
        cols = (
            env * field("mb_joint_constraint_columns_batch_capacity")
            + mb("first_constraint") * capacity
        )
        row0 = env * field("mb_joint_constraints_batch_capacity") + mb(
            "first_constraint"
        )
        for j in range(slots):
            row = rows[row0 + j]
            if row[r["kind"]] == 0:
                continue
            rhs = np.zeros(n)
            rhs[row[r["dof_id"]]] = 1.0
            rhs[row[r["dof2_id"]]] -= row[r["coupling_coeff"]].view(np.float32)
            for i, p in enumerate(piv):
                rhs[i], rhs[p] = rhs[p], rhs[i]
            x = (
                arrays["Columns"][cols + j * capacity : cols + j * capacity + n]
                .view(np.float32)
                .astype(float)
            )
            residual = np.linalg.norm(pm @ x - rhs, np.inf)
            scale = np.linalg.norm(pm, np.inf) * np.linalg.norm(
                x, np.inf
            ) + np.linalg.norm(rhs, np.inf)
            worst = max(worst, residual / max(scale, 1.0e-30))
    if worst > 8 * np.finfo(np.float32).eps:
        raise AssertionError(f"Joint response column backward error {worst}")
    return worst


def compare_dynamics(before, actual, expected, masks, layout, contract):
    errors = {}
    for n, mask in masks.items():
        out, ref = actual[n], expected[n]
        np.testing.assert_array_equal(out[~mask], before[n][~mask], err_msg=n)
        np.testing.assert_array_equal(ref[~mask], before[n][~mask], err_msg=n)
        if not mask.any() or n == "Wrenches":
            continue
        if n == "Pivots" or n == "Delay":
            np.testing.assert_array_equal(out, ref, err_msg=n)
        else:
            if n == "Rows":
                rw = layout["joint_row_words"]
                structural = np.ones(rw, dtype=bool)
                for key in (
                    "rhs",
                    "rhs_wo_bias",
                    "inv_lhs",
                    "impulse",
                    "impulse_lo",
                    "impulse_hi",
                    "cfm_coeff",
                    "cfm_gain",
                    "coupling_coeff",
                    "coupling_offset",
                ):
                    structural[layout["joint_row"][key]] = False
                integer = np.tile(structural, len(mask) // rw)
                np.testing.assert_array_equal(
                    out[mask & integer],
                    ref[mask & integer],
                    err_msg="joint identities and row order",
                )
                mask = mask & ~integer
            x, y = out[mask].view(np.float32), ref[mask].view(np.float32)
            assert np.isfinite(x).all() and np.isfinite(y).all(), n
            # Reducing wrench projections and solving the f32 mass matrix amplify
            # cancellation in accelerations, particularly near resting equilibrium.
            atol = contract["absolute_tolerances"].get(n, contract["atol"])
            np.testing.assert_allclose(
                x, y, atol=atol, rtol=contract["rtol"], err_msg=n
            )
            errors[n] = float(np.max(np.abs(x - y)))
    if "Rows" in before:
        for state in (actual, expected):
            joint_column_residuals(state, layout)
    return errors
