use nexus_rbd_shaders3d::{Pose, dynamics::*, utils::BatchIndices};
use serde_json::{Value, json};
use std::mem::{offset_of, size_of};

pub fn layout() -> Value {
    macro_rules! words {
        ($ty:ty, $($field:ident),+) => {json!({$(stringify!($field): offset_of!($ty,$field)/4),+})};
    }
    let joint = offset_of!(MultibodyLinkStatic, data);
    let mut l = json!({
        "mb_words": size_of::<MultibodyInfo>() / 4,
        "mb": words!(MultibodyInfo, first_link, num_links, first_dof, ndofs, root_is_dynamic, jacobian_offset, mass_matrix_offset),
        "batch_words": size_of::<BatchIndices>() / 4,
        "batch": words!(BatchIndices, num_batches, multibodies_len, dof_batch_capacity, links_batch_capacity, bodies_len, mb_pack_lanes, mb_max_ndofs, mass_matrix_acc_section_offset),
        "ls_quads": LS_QUADS, "ws_quads": WS_QUADS,
        "ws_coords": WS_COORDS, "ws_joint_rot": WS_JOINT_ROT,
        "ws_ltp": WS_LTP, "ws_ltw": WS_LTW, "ws_world_com": WS_WORLD_COM,
        "ws_shift02": WS_SHIFT02, "ws_shift23": WS_SHIFT23,
        "ws_joint_vel": WS_JOINT_VEL, "ws_rb_vels": WS_RB_VELS,
        "ws_kin_acc": WS_KIN_ACC, "ws_ext_force": WS_EXT_FORCE, "ws_ext_torque": WS_EXT_TORQUE,
        "ndofs": offset_of!(MultibodyLinkStatic, ndofs) / 4,
        "ancestor_dofs": offset_of!(MultibodyLinkStatic, ancestor_dofs) / 4,
        "inv_mass": (offset_of!(MultibodyLinkStatic, local_mprops) + offset_of!(LocalMassProperties, inv_mass)) / 4,
        "inv_principal_inertia": (offset_of!(MultibodyLinkStatic, local_mprops) + offset_of!(LocalMassProperties, inv_principal_inertia)) / 4,
        "inertia_ref_frame": (offset_of!(MultibodyLinkStatic, local_mprops) + offset_of!(LocalMassProperties, inertia_ref_frame)) / 4,
        "assembly_id": offset_of!(MultibodyLinkStatic, assembly_id) / 4,
        "locked_axes": (joint + offset_of!(GenericJoint, locked_axes)) / 4,
        "rb_id": offset_of!(MultibodyLinkStatic, rb_id) / 4,
        "parent_link_id": offset_of!(MultibodyLinkStatic, parent_link_id) / 4,
        "local_com": (offset_of!(MultibodyLinkStatic, local_mprops) + offset_of!(LocalMassProperties, com)) / 4,
        "frame_a": (joint + offset_of!(GenericJoint, local_frame_a)) / 4,
        "frame_b": (joint + offset_of!(GenericJoint, local_frame_b)) / 4,
        "pose_words": size_of::<Pose>() / 4,
        "pose": words!(Pose, translation, rotation, padding),
    });
    l["mb"].as_object_mut().unwrap().extend(
        words!(
            MultibodyInfo,
            first_constraint,
            max_constraints,
            first_coupling,
            num_couplings,
            contact_constraint_start,
            contact_constraint_count
        )
        .as_object()
        .unwrap()
        .clone(),
    );
    l["batch"].as_object_mut().unwrap().extend(
        words!(
            BatchIndices,
            mb_joint_constraints_batch_capacity,
            mb_joint_constraint_columns_batch_capacity,
            mb_dof_couplings_batch_capacity
        )
        .as_object()
        .unwrap()
        .clone(),
    );
    l["joint_row_words"] = json!(size_of::<MultibodyJointConstraint>() / 4);
    l["joint_row"] = words!(
        MultibodyJointConstraint,
        dof_id,
        kind,
        _kind_extra,
        dof2_id,
        rhs,
        rhs_wo_bias,
        inv_lhs,
        impulse,
        impulse_lo,
        impulse_hi,
        cfm_coeff,
        cfm_gain,
        coupling_coeff,
        coupling_offset,
        _kind_extra2
    );
    l["joint_kinds"] = json!({"limit":MB_JOINT_KIND_LIMIT,"inactive_limit":MB_JOINT_KIND_LIMIT_INACTIVE,"motor":MB_JOINT_KIND_MOTOR,"friction":MB_JOINT_KIND_FRICTION,"coupling":MB_JOINT_KIND_COUPLING});
    l["kinematic"] = json!(offset_of!(MultibodyLinkStatic, kinematic) / 4);
    l["motor_axes"] = json!(ls_motor_axes_word());
    l["limit_axes"] = json!((joint + offset_of!(GenericJoint, limit_axes)) / 4);
    l["motors"] = json!((joint + offset_of!(GenericJoint, motors)) / 4);
    l["limits"] = json!((joint + offset_of!(GenericJoint, limits)) / 4);
    l["motor_words"] = json!(size_of::<JointMotor>() / 4);
    l["motor"] = words!(
        JointMotor, target_pos, target_vel, stiffness, damping, max_force, model
    );
    l["limit_words"] = json!(size_of::<JointLimits>() / 4);
    l["limit"] = words!(JointLimits, min, max);
    l["coupling_words"] = json!(size_of::<MbDofCoupling>() / 4);
    l["coupling"] = words!(
        MbDofCoupling,
        dof1,
        dof2,
        link_axis1,
        link_axis2,
        coeff,
        offset
    );
    l["softness"] = words!(
        ConstraintSoftness,
        dt,
        joint_erp_inv_dt,
        joint_cfm_coeff,
        inv_dt,
        static_erp_inv_dt,
        erp_inv_dt,
        static_cfm_factor,
        cfm_factor,
        max_corr_velocity,
        warmstart_coefficient
    );
    l["mb"].as_object_mut().unwrap().extend(
        words!(
            MultibodyInfo,
            self_contacts_enabled,
            contact_index_start,
            contact_index_len,
            old_contact_constraint_start,
            old_contact_constraint_count
        )
        .as_object()
        .unwrap()
        .clone(),
    );
    l["batch"].as_object_mut().unwrap().extend(
        words!(BatchIndices, mb_contact_constraints_capacity)
            .as_object()
            .unwrap()
            .clone(),
    );
    l["slot_reserve"] = json!(MB_CONS_SLOT_RESERVE);
    l["max_float_bits"] = json!(nexus_rbd_shaders3d::MAX_FLT.to_bits());
    l["contact_row_words"] = json!(size_of::<MultibodyContactConstraint>() / 4);
    l["contact_row"] = words!(
        MultibodyContactConstraint,
        multibody_id,
        link_id,
        kind,
        free_body_id,
        free_body_im,
        friction_coeff,
        normal_constraint_slot,
        link_id_b,
        lin_jac,
        ang_jac,
        ii_ang_jac,
        inv_lhs,
        rhs,
        rhs_wo_bias,
        impulse,
        cfm_factor,
        restitution_seed,
        restitution,
        torque_a,
        torque_b,
        local_p1,
        base_dist,
        local_p2
    );
    l["contact_kinds"] = json!({"normal":MB_CONTACT_KIND_NORMAL,"tangent":MB_CONTACT_KIND_TANGENT});
    l["velocity_words"] = json!(size_of::<Velocity>() / 4);
    l["velocity"] = words!(Velocity, linear, angular);
    l
}
