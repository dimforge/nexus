"""Validate native multibody storage and compare writable kinematics outputs."""

import numpy as np

BUFFERS = (
    "Infos",
    "Statics",
    "Workspace",
    "Poses",
    "Dofs",
    "Accelerations",
    "Dt",
    "BatchIds",
)


def output_masks(l, case, arrays):
    b = arrays["BatchIds"]

    def field(key):
        return int(b[l["batch"][key]])

    stride, count = field("num_batches"), field("multibodies_len")
    if (
        stride < 1
        or case["count"] != stride * count
        or case["groups"] != max(1, (stride * count + 63) // 64)
    ):
        raise ValueError("Invalid multibody dispatch")
    if case["buffer_words"] != {n: len(arrays[n]) for n in BUFFERS}:
        raise ValueError("Invalid multibody buffer sizes")
    masks = {n: np.zeros(len(arrays[n]), dtype=bool) for n in BUFFERS}
    infos = arrays["Infos"].reshape(-1, l["mb_words"])
    poses = arrays["Poses"].reshape(-1, l["pose_words"])
    stat = arrays["Statics"].reshape(-1, l["ls_quads"], stride, 4)
    ws = masks["Workspace"].reshape(-1, l["ws_quads"], stride, 4)
    if len(infos) < count * stride:
        raise ValueError("Missing multibody information records")
    for env in range(stride):
        visited = set()
        visited_links = set()
        for mb in range(count):
            record = infos[mb * stride + env]

            def value(name, record=record):
                return int(record[l["mb"][name]])

            first, links, first_dof, ndofs = (
                value(k) for k in ("first_link", "num_links", "first_dof", "ndofs")
            )
            if (
                first + links > len(ws)
                or first + links > len(stat)
                or first_dof + ndofs > field("dof_batch_capacity")
            ):
                raise ValueError("Multibody region exceeds its allocation")
            if first_dof * stride + (env + 1) * ndofs > len(
                arrays["Accelerations"]
            ) or (first_dof + ndofs) * stride > len(arrays["Dofs"]):
                raise ValueError("Generalized storage too short")
            dof_mask = masks["Dofs"][
                first_dof * stride + env : (first_dof + ndofs) * stride : stride
            ]
            if np.any(dof_mask):
                raise ValueError("Overlapping generalized velocity regions")
            dof_mask[:] = True
            owned = np.zeros(ndofs, dtype=bool)
            for k in range(links):
                link = first + k

                def read(name, link=link, env=env):
                    return int(stat[link, l[name] // 4, env, l[name] % 4])

                rb, aid, locked = (
                    read("rb_id"),
                    read("assembly_id"),
                    read("locked_axes") & 63,
                )
                pose = rb * stride + env
                degrees = 6 - locked.bit_count()
                if (
                    pose >= len(poses)
                    or pose in visited
                    or link in visited_links
                    or (k and read("parent_link_id") >= k)
                    or read("ndofs") != degrees
                    or aid + degrees > ndofs
                    or np.any(owned[aid : aid + degrees])
                ):
                    raise ValueError("Invalid articulated tree or DOF range")
                visited.add(pose)
                visited_links.add(link)
                owned[aid : aid + degrees] = True
                if k or value("root_is_dynamic"):
                    masks["Poses"].reshape(poses.shape)[pose] = True
                fields = ["ws_ltp", "ws_ltw", "ws_joint_vel", "ws_rb_vels"]
                for key in fields:
                    ws[link, l[key] : l[key] + 2, env] = True
                for key in (
                    ["ws_world_com", "ws_shift02", "ws_shift23"]
                    if k
                    else ["ws_world_com"]
                ):
                    ws[link, l[key], env] = True
                angular = (locked >> 3).bit_count()
                if angular in (0, 2):
                    ws[link, l["ws_joint_rot"], env] = True
                for axis in range(6):
                    if not (locked & (1 << axis)) and (axis < 3 or angular in (0, 2)):
                        ws[link, l["ws_coords"] + axis // 4, env, axis % 4] = True
            if not np.all(owned):
                raise ValueError("Generalized coordinate without an owning link")
    return masks


def check_outputs(l, case, before, actual, expected, contract):
    masks = output_masks(l, case, before)
    errors = {}
    for n, writable in masks.items():
        ref, out = expected[n], actual[n]
        np.testing.assert_array_equal(ref[~writable], before[n][~writable], err_msg=n)
        np.testing.assert_array_equal(out[~writable], before[n][~writable], err_msg=n)
        if writable.any():
            x, y = out[writable].view("float32"), ref[writable].view("float32")
            assert np.isfinite(x).all() and np.isfinite(y).all(), n
            np.testing.assert_allclose(
                x, y, atol=contract["atol"], rtol=contract["rtol"], err_msg=n
            )
            errors[n] = float(np.max(np.abs(x - y)))
    return errors
