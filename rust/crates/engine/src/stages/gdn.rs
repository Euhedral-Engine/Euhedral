//! The Gated DeltaNet stages: the joint A/B projection with its control, the convolution over the sequence's
//! convolution state, the recurrence over its recurrent state, and the gated RMSNorm (`Stages.GdnProjectControl`,
//! `GdnConvolution`, `GdnRecurrence`, `GdnGatedNorm`).
//!
//! A verification's convolution and recurrence kernels checkpoint each layer's state and record the rows they ran, so
//! that the rows the verifier accepted can be rebuilt: the state has run past them (ReplaySSM, `docs/speculation/MTP_CONTRACT.md`). Once acceptance is known,
//! the sequence's owner sets the number of accepted rows on the next quantum it admits
//! (`SequenceRefs::with_replay_rows`); that quantum's convolution stage of the layer restores the checkpoint and
//! replays those rows, row-exact, before it runs its own rows. The owner clears the rows when the quantum is
//! admitted: the stage only reads them.

use euhedral_graph::{Stage, StageCx, StageError, Submitted};
use euhedral_inference_cuda::{ChunkControl, ConvolutionRecord, CudaError, DevicePtr, KernelOps, RecurrenceRecord};

use super::{DenseQuantum, Launch, QuantumKind, Segment, eager, fatal, launch_u32};
use euhedral_inference_model::state::gdn::{GdnSpeculative, GdnState};
use euhedral_inference_model::workspace_layout::BufferSlot;

/// The GDN state of `layer`.
fn layer_state(segment: &Segment, layer: usize) -> Result<&GdnState, StageError> {
    segment
        .refs
        .device()
        .gdn
        .layer(layer)
        .ok_or_else(|| fatal(format!("layer {layer} has no GDN state")))
}

/// The buffers a verification checkpoints into, sized for `rows`.
fn speculative(state: &GdnState, rows: usize) -> Result<&GdnSpeculative, StageError> {
    let buffers = state
        .speculative()
        .ok_or_else(|| fatal("the sequence's GDN state has no speculative buffers"))?;
    if rows as u64 > buffers.capacity {
        return Err(fatal(format!(
            "{rows} rows exceed the {} the speculative buffers hold",
            buffers.capacity
        )));
    }
    Ok(buffers)
}

/// The scale of the recurrence's output: one over the square root of the key head dimension.
fn output_scale(key_head_dim: usize) -> f32 {
    (1.0 / (key_head_dim as f64).sqrt()) as f32
}

/// The joint A/B projection and control of a layer: `alpha` and `beta` in FP32 from the normalized input
/// (`gdn_project_control_fp32`).
#[derive(Clone, Debug)]
pub struct GdnProjectControl {
    input: BufferSlot,
    a_weight: DevicePtr,
    b_weight: DevicePtr,
    a_log: DevicePtr,
    dt_bias: DevicePtr,
    alpha: BufferSlot,
    beta: BufferSlot,
}

impl GdnProjectControl {
    pub fn new(
        input: BufferSlot,
        a_weight: DevicePtr,
        b_weight: DevicePtr,
        a_log: DevicePtr,
        dt_bias: DevicePtr,
        alpha: BufferSlot,
        beta: BufferSlot,
    ) -> Self {
        Self {
            input,
            a_weight,
            b_weight,
            a_log,
            dt_bias,
            alpha,
            beta,
        }
    }
}

impl Launch for GdnProjectControl {
    fn launch(&self, quantum: &DenseQuantum, kernels: &mut dyn KernelOps) -> Result<(), StageError> {
        kernels
            .gdn_project_control_fp32(
                quantum.slot(self.input),
                self.a_weight,
                self.b_weight,
                self.a_log,
                self.dt_bias,
                quantum.slot(self.alpha),
                quantum.slot(self.beta),
                quantum.rows_u32()?,
                launch_u32(quantum.config.hidden_size, "the hidden size")?,
                launch_u32(quantum.config.linear_num_value_heads, "the value heads")?,
            )
            .map_err(fatal)
    }
}

/// The convolution of layer `layer` over the sequence's convolution state. A verification's kernel checkpoints the
/// state and records its input rows as it reads them; a verification before it that accepted only part of its rows
/// leaves a replay, which this stage runs before its own rows.
#[derive(Clone, Debug)]
pub struct GdnConvolution {
    layer: usize,
    query_key: BufferSlot,
    value_z: BufferSlot,
    weights: DevicePtr,
    output: BufferSlot,
}

impl GdnConvolution {
    /// The convolution of model layer `layer`, with the kernel at `weights`.
    pub fn new(
        layer: usize,
        query_key: BufferSlot,
        value_z: BufferSlot,
        weights: DevicePtr,
        output: BufferSlot,
    ) -> Self {
        Self {
            layer,
            query_key,
            value_z,
            weights,
            output,
        }
    }

    /// Restores the layer's state from the checkpoint of the last verification and runs the accepted rows through
    /// the same convolution and recurrence kernels, row-exact, so that the state is bit for bit what one-row decode
    /// of those rows leaves.
    fn replay(
        &self,
        quantum: &DenseQuantum,
        kernels: &mut dyn KernelOps,
        state: &GdnState,
        rows: usize,
    ) -> Result<(), StageError> {
        let config = &quantum.config;
        let buffers = speculative(state, rows)?;
        let (query_key_width, value_width, channels) = widths(quantum)?;
        let kernel = launch_u32(config.linear_conv_kernel_dim, "the convolution kernel")?;
        let rows = rows as u32;
        let key_heads = launch_u32(config.linear_num_key_heads, "the key heads")?;
        let value_heads = launch_u32(config.linear_num_value_heads, "the value heads")?;
        let key_head_dim = launch_u32(config.linear_key_head_dim, "the key head dimension")?;
        let value_head_dim = launch_u32(config.linear_value_head_dim, "the value head dimension")?;
        kernels.set_row_exact(true);
        let replayed = (|| {
            kernels.copy_device_to_device(
                state.convolution().ptr(),
                buffers.convolution_checkpoint.ptr(),
                state.convolution().bytes() as u64,
            )?;
            kernels.gdn_convolution_bf16(
                buffers.query_key_rows.ptr(),
                buffers.value_z_rows.ptr(),
                self.weights,
                state.convolution().ptr(),
                buffers.replay_convolved.ptr(),
                rows,
                query_key_width,
                value_width,
                channels,
                kernel,
            )?;
            kernels.copy_device_to_device(
                state.recurrent().ptr(),
                buffers.recurrent_checkpoint.ptr(),
                state.recurrent().bytes() as u64,
            )?;
            kernels.gdn_recurrence_bf16(
                buffers.replay_convolved.ptr(),
                buffers.alpha_rows.ptr(),
                buffers.beta_rows.ptr(),
                state.recurrent().ptr(),
                buffers.replay_output.ptr(),
                rows,
                key_heads,
                value_heads,
                key_head_dim,
                value_head_dim,
                output_scale(config.linear_key_head_dim),
            )?;
            Ok::<(), CudaError>(())
        })();
        // The rest of the stage runs as the quantum does.
        kernels.set_row_exact(quantum.mode.row_exact);
        replayed.map_err(fatal)
    }
}

/// The widths of the GDN query/key rows, the value rows and the convolved channels, as launches take them.
fn widths(quantum: &DenseQuantum) -> Result<(u32, u32, u32), StageError> {
    let config = &quantum.config;
    Ok((
        launch_u32(config.gdn_query_key_width(), "the query/key width")?,
        launch_u32(config.gdn_value_width(), "the value width")?,
        launch_u32(config.gdn_convolution_channels(), "the convolution channels")?,
    ))
}

impl Launch for GdnConvolution {
    fn launch(&self, quantum: &DenseQuantum, kernels: &mut dyn KernelOps) -> Result<(), StageError> {
        let config = &quantum.config;
        let (query_key_width, value_width, channels) = widths(quantum)?;
        // Each segment runs against its own sequence's state; its rows are those from its offset on.
        for segment in quantum.segments() {
            let state = layer_state(segment, self.layer)?;
            let offset = segment.row_offset as u64;
            let query_key = quantum
                .slot(self.query_key)
                .offset(offset * u64::from(query_key_width) * 2);
            let value_z = quantum
                .slot(self.value_z)
                .offset(offset * 2 * u64::from(value_width) * 2);
            // A verification before this quantum accepted only part of its rows: rebuild this layer's state first.
            let replay = segment.refs.replay_rows(self.layer) as usize;
            if replay > 0 {
                self.replay(quantum, kernels, state, replay)?;
            }
            // A verification records the state and the inputs the kernel reads, for the replay of a partial acceptance.
            let record = if quantum.kind == QuantumKind::Verify {
                let buffers = speculative(state, segment.rows)?;
                ConvolutionRecord {
                    state: buffers.convolution_checkpoint.ptr(),
                    query_key: buffers.query_key_rows.ptr(),
                    value_z: buffers.value_z_rows.ptr(),
                }
            } else {
                ConvolutionRecord::NONE
            };
            kernels
                .gdn_convolution_recording_bf16(
                    query_key,
                    value_z,
                    self.weights,
                    state.convolution().ptr(),
                    quantum.slot(self.output).offset(offset * u64::from(channels) * 2),
                    launch_u32(segment.rows, "the rows")?,
                    query_key_width,
                    value_width,
                    channels,
                    launch_u32(config.linear_conv_kernel_dim, "the convolution kernel")?,
                    record,
                )
                .map_err(fatal)?;
        }
        Ok(())
    }
}

/// The recurrence of layer `layer` over the sequence's recurrent state; a verification's kernel checkpoints it, and
/// records the control rows it runs, as it reads them.
#[derive(Clone, Debug)]
pub struct GdnRecurrence {
    layer: usize,
    convolved: BufferSlot,
    alpha: BufferSlot,
    beta: BufferSlot,
    control: BufferSlot,
    output: BufferSlot,
}

impl GdnRecurrence {
    pub fn new(
        layer: usize,
        convolved: BufferSlot,
        alpha: BufferSlot,
        beta: BufferSlot,
        control: BufferSlot,
        output: BufferSlot,
    ) -> Self {
        Self {
            layer,
            convolved,
            alpha,
            beta,
            control,
            output,
        }
    }
}

impl Launch for GdnRecurrence {
    fn launch(&self, quantum: &DenseQuantum, kernels: &mut dyn KernelOps) -> Result<(), StageError> {
        let config = &quantum.config;
        let value_heads = launch_u32(config.linear_num_value_heads, "the value heads")?;
        let (_, value_width, channels) = widths(quantum)?;
        for segment in quantum.segments() {
            let state = layer_state(segment, self.layer)?;
            let offset = segment.row_offset as u64;
            let (rows_bytes, control) = segment_arguments(
                offset,
                segment.start_position,
                value_heads,
                quantum.slot(self.control),
                quantum.slot_bytes(self.control),
            );
            let alpha = quantum.slot(self.alpha).offset(rows_bytes);
            let beta = quantum.slot(self.beta).offset(rows_bytes);
            // A verification records the state and the control rows the kernel reads, for the replay of a partial
            // acceptance.
            let record = if quantum.kind == QuantumKind::Verify {
                let buffers = speculative(state, segment.rows)?;
                RecurrenceRecord {
                    state: buffers.recurrent_checkpoint.ptr(),
                    alpha: buffers.alpha_rows.ptr(),
                    beta: buffers.beta_rows.ptr(),
                }
            } else {
                RecurrenceRecord::NONE
            };
            kernels
                .gdn_recurrence_recording_bf16(
                    quantum.slot(self.convolved).offset(offset * u64::from(channels) * 2),
                    alpha,
                    beta,
                    state.recurrent().ptr(),
                    quantum.slot(self.output).offset(offset * u64::from(value_width) * 2),
                    launch_u32(segment.rows, "the rows")?,
                    launch_u32(config.linear_num_key_heads, "the key heads")?,
                    value_heads,
                    launch_u32(config.linear_key_head_dim, "the key head dimension")?,
                    launch_u32(config.linear_value_head_dim, "the value head dimension")?,
                    output_scale(config.linear_key_head_dim),
                    record,
                    control,
                )
                .map_err(fatal)?;
        }
        Ok(())
    }
}

/// The gated RMSNorm of the recurrence's output by the z rows.
#[derive(Clone, Debug)]
pub struct GdnGatedRmsNorm {
    recurrent: BufferSlot,
    value_z: BufferSlot,
    weight: DevicePtr,
    output: BufferSlot,
}

impl GdnGatedRmsNorm {
    pub fn new(recurrent: BufferSlot, value_z: BufferSlot, weight: DevicePtr, output: BufferSlot) -> Self {
        Self {
            recurrent,
            value_z,
            weight,
            output,
        }
    }
}

impl Launch for GdnGatedRmsNorm {
    fn launch(&self, quantum: &DenseQuantum, kernels: &mut dyn KernelOps) -> Result<(), StageError> {
        let config = &quantum.config;
        kernels
            .gdn_gated_rms_norm_bf16(
                quantum.slot(self.recurrent),
                quantum.slot(self.value_z),
                self.weight,
                quantum.slot(self.output),
                quantum.rows_u32()?,
                launch_u32(config.linear_num_value_heads, "the value heads")?,
                launch_u32(config.linear_value_head_dim, "the value head dimension")?,
                quantum.epsilon(),
            )
            .map_err(fatal)
    }
}

/// What a segment's launch reads at its place: the bytes into the alpha and beta slots of its first row (4 bytes a
/// value head, from the segment's row offset among the quantum's rows), and the chunk control, which is the whole
/// control slot whatever the segment's rows and the position in its sequence of its first row (not its row offset). A
/// quantum's segments launch in order on one lane, so each one's control is written and read before the next one's
/// launch begins.
fn segment_arguments(
    row_offset: u64,
    start_position: u64,
    value_heads: u32,
    control_base: DevicePtr,
    control_bytes: u64,
) -> (u64, ChunkControl) {
    let control = ChunkControl {
        pointer: control_base,
        bytes: control_bytes,
        start_row: start_position,
    };
    (row_offset * u64::from(value_heads) * 4, control)
}

eager!(GdnProjectControl, GdnConvolution, GdnRecurrence, GdnGatedRmsNorm);

#[cfg(test)]
mod tests {
    use super::*;

    fn address(address: u64) -> DevicePtr {
        // SAFETY: the address is only compared, never dereferenced.
        unsafe { DevicePtr::from_raw(address) }
    }

    #[test]
    fn each_segment_gets_the_whole_control_slot_at_its_start_position_and_its_rows_scalars() {
        // (row offset, start position): the offset counts rows of the quantum, the position rows of the sequence.
        for (row_offset, start_position) in [(0, 4096), (7, 0), (40, 16)] {
            let (scalars, control) = segment_arguments(row_offset, start_position, 48, address(0x4000), 48 * 3328 * 3);
            assert_eq!(scalars, row_offset * 48 * 4);
            assert_eq!(control.pointer, address(0x4000));
            assert_eq!(control.bytes, 48 * 3328 * 3);
            assert_eq!(control.start_row, start_position);
        }
    }

    #[test]
    fn the_recurrence_scale_is_the_float_of_the_double_root() {
        assert_eq!(output_scale(128), (1.0f64 / 128f64.sqrt()) as f32);
        assert_eq!(output_scale(128), 0.088_388_346);
    }
}
