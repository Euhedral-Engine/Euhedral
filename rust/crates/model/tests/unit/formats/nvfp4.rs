use super::*;

use euhedral_inference_cuda::launch::nvfp4::{Nvfp4Layout, nvfp4_byte_size};
use euhedral_inference_edrl::TensorDataType;

use crate::weights::Residence;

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
    let check =
        |mask: &str, layers, native| check_single_term(&SingleTermMask::parse(mask).unwrap(), layers, nvfp4, native);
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
