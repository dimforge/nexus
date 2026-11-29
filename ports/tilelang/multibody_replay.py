"""Compare generalized integration, FK and spatial velocities on native buffer layouts."""

from multibody_validation import BUFFERS, check_outputs, output_masks


if __name__ == "__main__":
    from multibody_kernels import make_program
    from stage_replay import parse_args, run_stage

    run_stage(
        parse_args(["multibody_kinematics"], "multibody_kinematics"),
        oracle="multibody",
        buffers=BUFFERS,
        make_kernel=None,
        make_program=make_program,
        validate_case=output_masks,
        check_outputs=check_outputs,
        launch=None,
    )
