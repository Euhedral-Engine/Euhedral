//! NVFP4 linears: the routes of the decode, reference and native kernels.
//!
//! The route is a function of the rows, the shape and the layout (plain or SD4 scale tables), whether the launch is a
//! verification, and whether the device has the native Blackwell route:
//!
//! - **1 to 8 rows**: the tensor-core decode kernels on BF16 activations, one kernel per row count; a launch of M rows
//!   computes each row bit for bit as a one-row launch.
//! - **9 to 32 rows** of a verification (or where the native route is not there): the grouped twins of those kernels,
//!   in groups of 8 rows, row-exact as well.
//! - **9 rows and more** otherwise: the native route, which quantizes the activations to two NVFP4 terms into the
//!   scratch and multiplies with block-scaled FP4 tensor cores; a skinny kernel up to 64 rows, split over K to occupy
//!   the device, a tile kernel beyond. The native route declines shapes it has no kernel for.
//! - **A prompt's rows** ([`LinearMode::prefill`]) at any count: the native route's tile kernel, so a row's bits do
//!   not depend on how the prompt is cut; the scalar reference where the device has no native route.
//! - **Anything else**, and every launch under exact numerics: the scalar reference.
//!
//! The tile kernel of a prompt's rows quantizes the activations to two terms, or to one for the projections that
//! `kernels.nvfp4-single-term` selects by kind and layer ([`Nvfp4Linear::single_term`]): the choice is the mask's and
//! the launch's mode, never the rows. It is made once for each weight when the linears are built.

use std::collections::HashSet;

use euhedral_inference_cuda::launch::nvfp4::{NATIVE_MIN_ROWS, SKINNY_MAX_ROWS, gate_up_swiglu_shape};
pub use euhedral_inference_cuda::launch::nvfp4::{Nvfp4Route, nvfp4_native_scratch_bytes, route};
use euhedral_inference_cuda::types::{Modes, skinny_target_ctas};
use euhedral_inference_cuda::{CudaError, CudaLibrary, DevicePtr, KernelOps};
use euhedral_inference_edrl::{WeightFormat, WeightLayout};
use euhedral_inference_settings::{ProjectionKind, SingleTermMask};

use crate::formats::{LinearFormat, LinearMode, ScratchRegion};
use crate::model::WeightRef;
use euhedral_inference_cuda::shapes::ShapeRecorder;

/// The library's status for a route that declines a launch (`EUHEDRAL_CUDA_ROUTE_UNAVAILABLE`).
pub(crate) const ROUTE_UNAVAILABLE: i32 = -5;

/// The NVFP4 linears of a device.
#[derive(Debug)]
pub struct Nvfp4Linear {
    native_available: bool,
    record: bool,
    /// The grid the skinny kernels split over K to fill: two blocks per multiprocessor of the device.
    target_ctas: u64,
    /// The names of the weights whose prompt rows run single-term; fixed for the life of the linears.
    single_term: HashSet<String>,
}

impl Nvfp4Linear {
    /// Linears on `library`'s device: the native route runs where the device has it, and every prompt row takes two
    /// activation terms.
    pub fn new(library: &CudaLibrary) -> Self {
        Self {
            native_available: library.nvfp4_native_available(),
            record: false,
            target_ctas: skinny_target_ctas(library.device().sm_count),
            single_term: HashSet::new(),
        }
    }

    /// Linears on a device of `sm_count` streaming multiprocessors that has the native route or does not (for tests).
    pub fn with_native_route(native_available: bool, sm_count: u32) -> Self {
        Self {
            native_available,
            record: false,
            target_ctas: skinny_target_ctas(sm_count),
            single_term: HashSet::new(),
        }
    }

    /// The same linears with the prompt rows of the weights among `names` that `mask` selects on one activation term.
    pub fn with_single_term<'a>(mut self, mask: &SingleTermMask, names: impl IntoIterator<Item = &'a str>) -> Self {
        self.single_term = names
            .into_iter()
            .filter(|name| projection_of(name).is_some_and(|(kind, layer)| mask.selects(kind, layer)))
            .map(str::to_owned)
            .collect();
        self
    }

    /// Whether the native tile kernel quantizes the activations of `weight` to one term in a launch of `modes`: the
    /// weight was selected when the linears were built, and the rows are a prompt's. A function of those alone, never
    /// of the rows, the chunk, the batch or the device; decode and verification have no single-term kernel.
    pub fn single_term(&self, weight: &WeightRef, modes: Modes) -> bool {
        modes.prompt && !modes.row_exact && !modes.exact_numerics && self.single_term.contains(&weight.name)
    }

    /// Linears that list each launch they queue on [`ShapeRecorder`] (for tests).
    pub fn with_shape_recording(mut self) -> Self {
        self.record = true;
        self
    }

    /// The route of a launch of `rows` rows over `weight` in `modes`, or `None` for a weight that is not a
    /// two-dimensional NVFP4 object. `modes.exact_numerics` is the library's process-wide oracle selection.
    pub fn route_of(&self, weight: &WeightRef, rows: usize, modes: Modes) -> Option<Nvfp4Route> {
        let (out_features, in_features) = matrix(weight).ok()?;
        Some(route(
            u32::try_from(rows).ok()?,
            in_features,
            out_features,
            weight.layout == WeightLayout::RowSplitK128Sd4V1,
            modes,
            self.native_available,
        ))
    }
}

impl LinearFormat for Nvfp4Linear {
    fn submit(
        &self,
        kernels: &mut dyn KernelOps,
        weight: &WeightRef,
        x: DevicePtr,
        y: DevicePtr,
        rows: usize,
        scratch: ScratchRegion,
        mode: LinearMode,
    ) -> Result<(), CudaError> {
        let (out_features, in_features) = matrix(weight)?;
        let rows = u32::try_from(rows)
            .ok()
            .filter(|rows| *rows > 0)
            .ok_or_else(|| CudaError::Argument(format!("an NVFP4 launch takes at least one row, not {rows}")))?;
        // A verification may be selected on the lane as well as asked for by the stage.
        let row_exact = mode.row_exact || kernels.row_exact();
        let sd4 = weight.layout == WeightLayout::RowSplitK128Sd4V1;
        // Exact numerics are the library's selection: its native route declines under them and the dispatch below
        // runs the reference, so the route is predicted without them.
        let modes = Modes {
            row_exact,
            exact_numerics: false,
            prompt: mode.prefill,
        };
        let route = route(rows, in_features, out_features, sd4, modes, self.native_available);
        if self.record {
            let single_term = self.single_term(weight, modes);
            for line in route.lines(rows, in_features, out_features, sd4, self.target_ctas, single_term) {
                ShapeRecorder::record(line);
            }
        }
        if matches!(route, Nvfp4Route::Native { .. }) {
            let native = kernels.linear_nvfp4_native_bf16(
                x,
                weight.ptr,
                y,
                scratch.ptr,
                rows,
                in_features,
                out_features,
                weight.bytes,
                scratch.bytes as u64,
                self.single_term(weight, modes),
            );
            match native {
                // The native route declines under exact numerics and for shapes it has no kernel for.
                Err(CudaError::Call {
                    status: ROUTE_UNAVAILABLE,
                    ..
                }) => {}
                other => return other,
            }
        }
        kernels.linear_nvfp4_bf16(x, weight.ptr, y, rows, in_features, out_features, weight.bytes)
    }

    /// A prompt's rows of a gate/up weight the tile kernel takes (plain or SD4 scales, one or two activation terms by
    /// the single-term mask), on a device with the native route.
    fn fuses_gate_up_swiglu(&self, weight: &WeightRef, rows: usize, mode: LinearMode) -> bool {
        self.native_available
            && mode.prefill
            && !mode.row_exact
            && rows > 0
            && matrix(weight)
                .is_ok_and(|(out_features, in_features)| gate_up_swiglu_shape(in_features, out_features, weight.bytes))
    }

    fn submit_gate_up_swiglu(
        &self,
        kernels: &mut dyn KernelOps,
        weight: &WeightRef,
        x: DevicePtr,
        y: DevicePtr,
        rows: usize,
        scratch: ScratchRegion,
        mode: LinearMode,
    ) -> Result<bool, CudaError> {
        if !self.fuses_gate_up_swiglu(weight, rows, mode) || kernels.row_exact() || kernels.exact_numerics() {
            return Ok(false);
        }
        let (out_features, in_features) = matrix(weight)?;
        let rows = u32::try_from(rows)
            .map_err(|_| CudaError::Argument(format!("an NVFP4 launch of {rows} rows exceeds 32 bits")))?;
        let modes = Modes {
            row_exact: false,
            exact_numerics: false,
            prompt: true,
        };
        let queued = kernels.linear_nvfp4_native_gate_up_swiglu_bf16(
            x,
            weight.ptr,
            y,
            scratch.ptr,
            rows,
            in_features,
            out_features,
            weight.bytes,
            scratch.bytes as u64,
            self.single_term(weight, modes),
        );
        match queued {
            Ok(()) => Ok(true),
            // The device declines what its tile kernel does not take.
            Err(CudaError::Call {
                status: ROUTE_UNAVAILABLE,
                ..
            }) => Ok(false),
            Err(other) => Err(other),
        }
    }

    /// Enough for any launch of up to `rows` rows. The skinny kernels split over K and keep FP32 partials, which grow
    /// with the rows up to 64 and are gone above it, so the tile route's scratch at 65 rows is smaller than the
    /// skinny route's at 64: the answer is the larger of the two routes' at `rows`, and of the skinny route's at its
    /// most rows. Below 9 rows only a prompt's rows (`mode.prefill`) take scratch, the tile route's.
    fn scratch_bytes(&self, weight: &WeightRef, rows: usize, mode: LinearMode) -> usize {
        let Ok((out_features, in_features)) = matrix(weight) else {
            return 0;
        };
        if !self.native_available || rows == 0 || (rows < NATIVE_MIN_ROWS as usize && !mode.prefill) {
            return 0;
        }
        let (inputs, outputs) = (u64::from(in_features), u64::from(out_features));
        let rows = rows as u64;
        let bytes = nvfp4_native_scratch_bytes(rows, inputs, outputs, self.target_ctas).max(
            nvfp4_native_scratch_bytes(rows.min(u64::from(SKINNY_MAX_ROWS)), inputs, outputs, self.target_ctas),
        );
        usize::try_from(bytes).unwrap_or(usize::MAX)
    }
}

/// Refuses a mask that would change nothing on this model and device: a layer past the model's `layers`, a clause that
/// selects none of the NVFP4 decoder linears named `nvfp4_names`, or a non-empty mask on a device without the native
/// route (its prompts take the reference path, which has no single-term kernel). The refusal names the value and why.
pub fn check_single_term<'a>(
    mask: &SingleTermMask,
    layers: usize,
    nvfp4_names: impl IntoIterator<Item = &'a str>,
    native_available: bool,
) -> Result<(), String> {
    if mask.is_empty() {
        return Ok(());
    }
    if !native_available {
        return Err(format!(
            "kernels.nvfp4-single-term is `{}`, but this device has no native NVFP4 route, so prompts run the reference \
             kernels, which have no single-term form",
            mask.text()
        ));
    }
    mask.validate(layers, &projections_of(nvfp4_names))
}

/// The kind and decoder layer of every projection among the weights named `names`: the linears a mask can select.
pub fn projections_of<'a>(names: impl IntoIterator<Item = &'a str>) -> Vec<(ProjectionKind, u32)> {
    names.into_iter().filter_map(projection_of).collect()
}

/// The kind and decoder layer of the projection the weight named `name` is, or `None` for any other weight (the
/// drafters' and the head's included).
fn projection_of(name: &str) -> Option<(ProjectionKind, u32)> {
    let (layer, tail) = name.strip_prefix("text/layers/")?.split_once('/')?;
    let kind = match tail {
        "gdn/query_key" => ProjectionKind::GdnQueryKey,
        "gdn/value_z" => ProjectionKind::GdnValueZ,
        "gdn/output" => ProjectionKind::GdnOutput,
        "gdn/a_projection" => ProjectionKind::GdnA,
        "gdn/b_projection" => ProjectionKind::GdnB,
        "attention/query_key" => ProjectionKind::AttentionQueryKey,
        "attention/gate_value" => ProjectionKind::AttentionGateValue,
        "attention/output" => ProjectionKind::AttentionOutput,
        "mlp/gate_up" => ProjectionKind::MlpGateUp,
        "mlp/down" => ProjectionKind::MlpDown,
        _ => return None,
    };
    Some((kind, layer.parse().ok()?))
}

/// `(out_features, in_features)` of an NVFP4 object.
fn matrix(weight: &WeightRef) -> Result<(u32, u32), CudaError> {
    let refuse = || CudaError::Argument(format!("{} is not a two-dimensional NVFP4 object", weight.name));
    if weight.format != WeightFormat::Nvfp4 {
        return Err(refuse());
    }
    match weight.shape.as_slice() {
        [out, input] => Ok((
            u32::try_from(*out).map_err(|_| refuse())?,
            u32::try_from(*input).map_err(|_| refuse())?,
        )),
        _ => Err(refuse()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use euhedral_inference_cuda::launch::nvfp4::{Nvfp4Layout, nvfp4_byte_size};
    use euhedral_inference_edrl::TensorDataType;

    use crate::model::Residence;

    fn weight(name: &str) -> WeightRef {
        WeightRef {
            name: name.to_owned(),
            shape: vec![256, 256],
            dtype: TensorDataType::Bf16,
            format: WeightFormat::Nvfp4,
            layout: WeightLayout::RowSplitK128V1,
            ptr: DevicePtr::NULL,
            bytes: 0,
            residence: Residence::Device,
            trellis: None,
        }
    }

    const PROMPT: Modes = Modes {
        row_exact: false,
        exact_numerics: false,
        prompt: true,
    };

    const NAMES: [&str; 12] = [
        "text/layers/22/mlp/down",
        "text/layers/63/mlp/gate_up",
        "text/layers/21/mlp/down",
        "text/layers/64/mlp/down",
        "text/layers/30/gdn/output",
        "text/layers/3/attention/output",
        "text/layers/4/attention/output",
        "mtp/layer/mlp/down",
        "dflash2/layers/30/mlp/down",
        "text/output_head",
        "text/layers/x/mlp/down",
        "text/layers/30/mlp/down",
    ];

    fn linears(mask: &str) -> Nvfp4Linear {
        Nvfp4Linear::with_native_route(true, 70).with_single_term(&SingleTermMask::parse(mask).unwrap(), NAMES)
    }

    #[test]
    fn the_projections_of_a_table_are_its_decoder_linears_by_kind_and_layer() {
        assert_eq!(
            projections_of(NAMES),
            [
                (ProjectionKind::MlpDown, 22),
                (ProjectionKind::MlpGateUp, 63),
                (ProjectionKind::MlpDown, 21),
                (ProjectionKind::MlpDown, 64),
                (ProjectionKind::GdnOutput, 30),
                (ProjectionKind::AttentionOutput, 3),
                (ProjectionKind::AttentionOutput, 4),
                (ProjectionKind::MlpDown, 30),
            ]
        );
    }

    #[test]
    fn a_prompt_runs_single_term_exactly_where_the_mask_covers_its_kind_and_layer() {
        let linears = linears("mlp@22-63;attn_out@3-3");
        for (name, expected) in [
            ("text/layers/22/mlp/down", true),
            ("text/layers/63/mlp/gate_up", true),
            ("text/layers/21/mlp/down", false),
            ("text/layers/64/mlp/down", false),
            ("text/layers/30/gdn/output", false),
            ("text/layers/3/attention/output", true),
            ("text/layers/4/attention/output", false),
            ("mtp/layer/mlp/down", false),
            ("dflash2/layers/30/mlp/down", false),
            ("text/output_head", false),
            ("text/layers/x/mlp/down", false),
        ] {
            assert_eq!(linears.single_term(&weight(name), PROMPT), expected, "{name}");
        }
    }

    #[test]
    fn decode_verification_and_exact_numerics_never_run_single_term() {
        let linears = linears("all");
        let covered = weight("text/layers/30/mlp/down");
        assert!(linears.single_term(&covered, PROMPT));
        for modes in [
            Modes::default(),
            Modes {
                row_exact: true,
                ..PROMPT
            },
            Modes {
                exact_numerics: true,
                ..PROMPT
            },
        ] {
            assert!(!linears.single_term(&covered, modes), "{modes:?}");
        }
    }

    #[test]
    fn the_default_mask_runs_two_terms_everywhere() {
        let linears = Nvfp4Linear::with_native_route(true, 70);
        for layer in [0, 22, 63] {
            assert!(!linears.single_term(&weight(&format!("text/layers/{layer}/mlp/down")), PROMPT));
        }
    }

    #[test]
    fn a_mask_that_would_change_nothing_is_refused_at_start() {
        let nvfp4 = [
            "text/layers/30/mlp/down",
            "text/layers/30/mlp/gate_up",
            "mtp/layer/mlp/down",
            "text/output_head",
        ];
        let check = |mask: &str, layers, native| {
            check_single_term(&SingleTermMask::parse(mask).unwrap(), layers, nvfp4, native)
        };
        assert!(check("none", 0, false).is_ok());
        assert!(check("mlp@22-63", 64, true).is_ok());
        let why = check("mlp@22-63", 64, false).unwrap_err();
        assert!(
            why.contains("`mlp@22-63`") && why.contains("no native NVFP4 route"),
            "{why}"
        );
        let why = check("mlp@22-63", 48, true).unwrap_err();
        assert!(why.contains("layer 63") && why.contains("48 layers"), "{why}");
        // Only the head and the MTP layer are NVFP4: no decoder linear is there to select.
        let why = SingleTermMask::parse("all")
            .map(|mask| check_single_term(&mask, 64, ["mtp/layer/mlp/down", "text/output_head"], true))
            .unwrap()
            .unwrap_err();
        assert!(why.contains("selects none") && why.contains("0 NVFP4"), "{why}");
        let why = check("gdn_ab", 64, true).unwrap_err();
        assert!(why.contains("the clause `gdn_ab`"), "{why}");
        let why = check("down@0-5", 64, true).unwrap_err();
        assert!(why.contains("the clause `down@0-5`"), "{why}");
    }

    fn gate_up(out_features: u32, in_features: u32, layout: Nvfp4Layout) -> WeightRef {
        WeightRef {
            shape: vec![out_features.into(), in_features.into()],
            bytes: nvfp4_byte_size(out_features, in_features, layout),
            layout: if layout == Nvfp4Layout::Sd4 {
                WeightLayout::RowSplitK128Sd4V1
            } else {
                WeightLayout::RowSplitK128V1
            },
            ..weight("text/layers/30/mlp/gate_up")
        }
    }

    #[test]
    fn a_prompts_gate_up_weight_fuses_with_its_swiglu_at_any_row_count_in_either_layout() {
        let linears = linears("mlp@22-63");
        let prompt = LinearMode {
            row_exact: false,
            prefill: true,
        };
        for layout in [Nvfp4Layout::Plain, Nvfp4Layout::Sd4] {
            let weight = gate_up(34816, 5120, layout);
            for rows in [1, 8, 9, 64, 65, 2048] {
                assert!(
                    linears.fuses_gate_up_swiglu(&weight, rows, prompt),
                    "{layout:?} {rows} rows"
                );
            }
        }
    }

    #[test]
    fn a_gate_up_weight_does_not_fuse_where_the_tile_kernel_does_not_run() {
        let linears = linears("none");
        let prompt = LinearMode {
            row_exact: false,
            prefill: true,
        };
        let plain = gate_up(34816, 5120, Nvfp4Layout::Plain);
        // Decode and verification rows, no rows, a device without the native route.
        assert!(!linears.fuses_gate_up_swiglu(&plain, 64, LinearMode::default()));
        assert!(!linears.fuses_gate_up_swiglu(
            &plain,
            64,
            LinearMode {
                row_exact: true,
                ..prompt
            }
        ));
        assert!(!linears.fuses_gate_up_swiglu(&plain, 0, prompt));
        assert!(!Nvfp4Linear::with_native_route(false, 70).fuses_gate_up_swiglu(&plain, 64, prompt));
        // Shapes the paired kernel has no tiles for: outputs not a multiple of 4, inputs short of the scale unit
        // (256 plain, 512 SD4), a byte size that is no layout's, another format.
        assert!(!linears.fuses_gate_up_swiglu(&gate_up(34814, 5120, Nvfp4Layout::Plain), 64, prompt));
        assert!(!linears.fuses_gate_up_swiglu(&gate_up(34816, 128, Nvfp4Layout::Plain), 64, prompt));
        assert!(!linears.fuses_gate_up_swiglu(&gate_up(34816, 256, Nvfp4Layout::Sd4), 64, prompt));
        assert!(!linears.fuses_gate_up_swiglu(
            &WeightRef {
                bytes: 1000,
                ..plain.clone()
            },
            64,
            prompt
        ));
        assert!(!linears.fuses_gate_up_swiglu(
            &WeightRef {
                format: WeightFormat::Q3G64Fp16,
                ..plain
            },
            64,
            prompt
        ));
    }
}
