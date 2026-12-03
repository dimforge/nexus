//! WebGPU joint-only reference passes. Contact-free rows use a private MultibodyInfo copy.
use super::multibody_comparison::CaptureResult;
use khal::backend::{Backend, Buffer, DispatchGrid, GpuBackend, GpuBuffer, GpuPass};
use nexus_rbd3d::{
    SPIRV_DIR,
    glamx::Vec4,
    pipeline::RbdState,
    shaders::{dynamics::*, utils::BatchIndices},
};
use std::{fs, path::Path};

pub(super) struct JointReference {
    tick: GpuMbDelayTick,
    init: GpuMbInitJointConstraints,
    finalize: GpuMbFinalizeJointConstraints,
    solve: GpuMbSolveConstraints,
    delay: GpuBuffer<f32>,
    tick_params: GpuBuffer<MbDelayTickParams>,
    rows: GpuBuffer<MultibodyJointConstraint>,
    columns: GpuBuffer<f32>,
    refresh: GpuBuffer<Vec4>,
    contacts: GpuBuffer<MultibodyContactConstraint>,
    jac_cols: GpuBuffer<f32>,
    free_vel: GpuBuffer<Velocity>,
    bias: GpuBuffer<u32>,
    zero: GpuBuffer<u32>,
    one: GpuBuffer<u32>,
    iterations: GpuBuffer<u32>,
    pg_count: u32,
    ids: BatchIndices,
    contact_finalize: Option<GpuMbFinalizeContactConstraints>,
}

impl JointReference {
    pub(super) async fn new(
        gpu: &GpuBackend,
        state: &RbdState,
        ids: BatchIndices,
        dir: &Path,
        sizes: &mut serde_json::Map<String, serde_json::Value>,
    ) -> CaptureResult<Self> {
        let mb = state.multibodies();
        let storage = khal::BufferUsages::STORAGE | khal::BufferUsages::COPY_SRC;
        let uniform = khal::BufferUsages::UNIFORM;
        macro_rules! initial {
            ($name:literal,$data:expr) => {{
                let data = $data;
                let bytes = bytemuck::cast_slice(&data);
                fs::write(dir.join(concat!($name, ".bin")), bytes)?;
                sizes.insert($name.into(), serde_json::json!(bytes.len() / 4));
                data
            }};
        }
        initial!(
            "Couplings",
            gpu.slow_read_vec(mb.dof_couplings().buffer()).await?
        );
        initial!(
            "Softness",
            gpu.slow_read_vec(mb.constraint_softness().buffer()).await?
        );
        let delay = gpu.init_buffer(
            &initial!(
                "Delay",
                gpu.slow_read_vec(mb.motor_delay_state().buffer()).await?
            ),
            storage,
        )?;
        let rows = gpu.init_buffer(
            &initial!(
                "Rows",
                gpu.slow_read_vec(mb.joint_constraints().buffer()).await?
            ),
            storage,
        )?;
        let len = (ids.mb_joint_constraint_columns_batch_capacity as usize
            * ids.num_batches as usize)
            .max(1);
        let columns = gpu.init_buffer(&initial!("Columns", vec![0f32; len]), storage)?;
        let pg_count = mb.num_internal_pgs_iterations();
        Ok(Self {
            tick: GpuMbDelayTick::from_dir(gpu, &SPIRV_DIR)?,
            init: GpuMbInitJointConstraints::from_dir(gpu, &SPIRV_DIR)?,
            finalize: GpuMbFinalizeJointConstraints::from_dir(gpu, &SPIRV_DIR)?,
            solve: GpuMbSolveConstraints::from_dir(gpu, &SPIRV_DIR)?,
            tick_params: gpu.init_buffer(
                &[MbDelayTickParams {
                    num_envs: ids.num_batches,
                    stride: 2 + ids.links_batch_capacity,
                }],
                uniform,
            )?,
            delay,
            rows,
            columns,
            refresh: gpu.uninit_buffer(
                (2 * ids.mb_joint_constraints_batch_capacity * ids.num_batches).max(1) as usize,
                storage,
            )?,
            contacts: gpu.uninit_buffer(1, storage)?,
            jac_cols: gpu.uninit_buffer(1, storage)?,
            free_vel: gpu.uninit_buffer(1, storage)?,
            bias: gpu.init_buffer(&[BIAS_MODE_BIAS], uniform)?,
            zero: gpu.init_buffer(&[0], uniform)?,
            one: gpu.init_buffer(&[1], uniform)?,
            iterations: gpu.init_buffer(&[pg_count], uniform)?,
            pg_count,
            ids,
            contact_finalize: None,
        })
    }
    pub(super) async fn with_contacts(
        &mut self,
        gpu: &GpuBackend,
        state: &RbdState,
        dir: &Path,
        sizes: &mut serde_json::Map<String, serde_json::Value>,
    ) -> CaptureResult<()> {
        let storage = khal::BufferUsages::STORAGE | khal::BufferUsages::COPY_SRC;
        let mb = state.multibodies();
        let mut rows = gpu.slow_read_vec(mb.contact_constraints().buffer()).await?;
        // This diagnostic starts both solvers with the same contact geometry and zero impulse.
        for row in &mut rows {
            row.impulse = 0.;
        }
        let cols = vec![0f32; mb.contact_jac_cols().buffer().len()];
        let v = gpu.slow_read_vec(state.vels().buffer()).await?;
        for (name, data) in [
            ("ContactRows", bytemuck::cast_slice(&rows)),
            ("FreeVel", bytemuck::cast_slice(&v)),
            ("ContactColumns", bytemuck::cast_slice(&cols)),
        ] {
            let data: &[u8] = data;
            fs::write(dir.join(format!("{name}.bin")), data)?;
            sizes.insert(name.into(), serde_json::json!(data.len() / 4));
        }
        self.contacts = gpu.init_buffer(&rows, storage)?;
        self.free_vel = gpu.init_buffer(&v, storage)?;
        self.jac_cols = gpu.init_buffer(&cols, storage)?;
        self.contact_finalize = Some(GpuMbFinalizeContactConstraints::from_dir(gpu, &SPIRV_DIR)?);
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare(
        &mut self,
        pass: &mut GpuPass,
        state: &RbdState,
        info: &GpuBuffer<MultibodyInfo>,
        ws: &GpuBuffer<Vec4>,
        dofs: &GpuBuffer<f32>,
        mat: &GpuBuffer<f32>,
        piv: &GpuBuffer<u32>,
        jac: &GpuBuffer<f32>,
    ) -> CaptureResult<()> {
        let mb = state.multibodies();
        let ids = &self.ids;
        let batch = state.batch_indices().buffer();
        let count = ids.num_batches * ids.multibodies_len;
        self.tick
            .call(pass, ids.num_batches, &mut self.delay, &self.tick_params)?;
        self.init.call(
            pass,
            count,
            info,
            mb.links_static().buffer(),
            ws,
            &mut self.rows,
            mb.dof_couplings().buffer(),
            &self.delay,
            dofs,
            mb.constraint_softness().buffer(),
            batch,
            &mut self.refresh,
        )?;
        let grid = if ids.mb_max_ndofs <= 32 && ids.num_batches >= 1024 {
            [count.div_ceil(8), 1, 1]
        } else {
            [ids.multibodies_len, ids.num_batches, 1]
        };
        self.finalize.call(
            pass,
            DispatchGrid::Grid(grid),
            info,
            &mut self.rows,
            &mut self.columns,
            mat,
            piv,
            batch,
        )?;
        if let Some(finalize) = &self.contact_finalize {
            finalize.call(
                pass,
                DispatchGrid::Grid(grid),
                info,
                mat,
                piv,
                &mut self.contacts,
                &mut self.jac_cols,
                mb.links_static().buffer(),
                jac,
                batch,
            )?;
        }
        Ok(())
    }
    pub(super) fn solve(
        &mut self,
        pass: &mut GpuPass,
        state: &RbdState,
        info: &GpuBuffer<MultibodyInfo>,
        dofs: &mut GpuBuffer<f32>,
        bias: bool,
    ) -> CaptureResult<()> {
        let grid = DispatchGrid::Grid([self.ids.multibodies_len, self.ids.num_batches, 1]);
        self.solve.call(
            pass,
            grid,
            info,
            &mut self.rows,
            &self.columns,
            &mut self.contacts,
            &self.jac_cols,
            if bias { &self.bias } else { &self.zero },
            state.batch_indices().buffer(),
            &self.zero,
            dofs,
            &mut self.free_vel,
            if bias { &self.iterations } else { &self.one },
        )?;
        Ok(())
    }
    pub(super) fn pgs(&self) -> u32 {
        self.pg_count
    }
    pub(super) async fn save(&self, gpu: &GpuBackend, dir: &Path) -> CaptureResult<()> {
        macro_rules! output {
            ($name:literal,$buffer:expr) => {
                fs::write(
                    dir.join(concat!($name, ".expected.bin")),
                    bytemuck::cast_slice(&gpu.slow_read_vec($buffer).await?),
                )?
            };
        }
        output!("Rows", &self.rows);
        output!("Columns", &self.columns);
        output!("Delay", &self.delay);
        if self.contact_finalize.is_some() {
            output!("FreeVel", &self.free_vel);
            output!("ContactRows", &self.contacts);
            output!("ContactColumns", &self.jac_cols);
        }
        Ok(())
    }
}
