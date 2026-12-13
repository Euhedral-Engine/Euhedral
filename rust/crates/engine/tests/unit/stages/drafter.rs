use euhedral_inference_cuda::DevicePtr;

use super::*;
use euhedral_inference_model::formats::Nvfp4Linear;

fn weight(name: &str, shape: &[u64], format: WeightFormat, layout: WeightLayout) -> WeightRef {
    WeightRef {
        name: name.to_string(),
        shape: shape.to_vec(),
        dtype: TensorDataType::Bf16,
        format,
        layout,
        ptr: DevicePtr::NULL,
        bytes: 0,
        residence: Residence::Device,
        trellis: None,
    }
}

fn bf16(shape: &[u64]) -> WeightRef {
    weight("w", shape, WeightFormat::Bf16, WeightLayout::ContiguousLeV1)
}

#[test]
fn a_projection_takes_nvfp4_and_bf16_of_its_shape() {
    let nvfp4 = weight("w", &[64, 32], WeightFormat::Nvfp4, WeightLayout::RowSplitK128V1);
    assert!(DrafterProjection::new(nvfp4, 64, 32).is_ok());
    assert!(DrafterProjection::new(bf16(&[64, 32]), 64, 32).is_ok());
}

#[test]
fn a_projection_refuses_a_shape_that_is_not_its_own() {
    let error = DrafterProjection::new(bf16(&[32, 64]), 64, 32).unwrap_err().to_string();
    assert!(error.contains("[32, 64]") && error.contains("[64, 32]"), "{error}");
}

#[test]
fn a_projection_refuses_a_format_the_drafter_does_not_run() {
    let trellis = weight("w", &[64, 32], WeightFormat::Trellis, WeightLayout::TrellisTile16V1);
    assert!(matches!(
        DrafterProjection::new(trellis, 64, 32),
        Err(PlanBuildError::Format { .. })
    ));
    let other_layout = weight("w", &[64, 32], WeightFormat::Nvfp4, WeightLayout::ContiguousLeV1);
    assert!(matches!(
        DrafterProjection::new(other_layout, 64, 32),
        Err(PlanBuildError::Format { .. })
    ));
}

#[test]
fn a_projection_refuses_weights_that_are_not_on_the_device() {
    let held = WeightRef {
        residence: Residence::Host { offset: 0 },
        ..bf16(&[64, 32])
    };
    let error = DrafterProjection::new(held, 64, 32).unwrap_err().to_string();
    assert!(error.contains("device"), "{error}");
}

fn config() -> Dflash2Config {
    Dflash2Config {
        layers: 2,
        hidden: 5120,
        intermediate: 17_408,
        heads: 32,
        kv_heads: 8,
        head_dim: 128,
        block_size: 8,
        mask_token: 248_070,
        conv_kernel: 2,
        conv_group: 16,
        selector_top_k: 16,
        selector_rank: 256,
        sliding_window: 2048,
        vocab: 248_320,
        eps: 1e-6,
        theta: 1e7,
        taps: vec![5, 19, 33, 47, 61],
    }
}

/// The weights of `config` as the artifact lays them out: every projection NVFP4, the rest BF16.
fn weights(config: &Dflash2Config) -> DrafterWeights {
    let hidden = config.hidden as u64;
    DrafterWeights::new(config, |_, role| {
        let nvfp4 = |shape: &[u64]| weight("w", shape, WeightFormat::Nvfp4, WeightLayout::RowSplitK128V1);
        Ok(match role {
            DrafterRole::Fc => nvfp4(&[hidden, config.tap_width() as u64]),
            DrafterRole::Query => nvfp4(&[config.query_width() as u64, hidden]),
            DrafterRole::KeyValue => nvfp4(&[2 * config.kv_width() as u64, hidden]),
            DrafterRole::Output => nvfp4(&[hidden, config.query_width() as u64]),
            DrafterRole::GateUp => nvfp4(&[2 * config.intermediate as u64, hidden]),
            DrafterRole::Down => nvfp4(&[hidden, config.intermediate as u64]),
            DrafterRole::AttentionConvProjection | DrafterRole::MlpConvProjection => {
                nvfp4(&[config.conv_projection_width() as u64, hidden])
            }
            DrafterRole::AttentionConvBase | DrafterRole::MlpConvBase => bf16(&[2, config.conv_kernel as u64, hidden]),
            DrafterRole::HiddenNorm
            | DrafterRole::FinalNorm
            | DrafterRole::InputNorm
            | DrafterRole::PostAttentionNorm => bf16(&[hidden]),
            DrafterRole::QueryNorm | DrafterRole::KeyNorm => bf16(&[config.head_dim as u64]),
            DrafterRole::SelectorHidden => bf16(&[config.selector_rank as u64, hidden]),
            DrafterRole::SelectorPredecessor | DrafterRole::SelectorSuccessor => {
                bf16(&[config.vocab as u64, config.selector_rank as u64])
            }
        })
    })
    .unwrap()
}

const DEVICE_SMS: u32 = 170;

fn with_route(native: bool) -> (DrafterContext, Arc<Nvfp4Linear>) {
    let format = Arc::new(Nvfp4Linear::with_native_route(native, DEVICE_SMS));
    let update = DrafterContext::new(Arc::new(weights(&config())), format.clone(), Some(0));
    (update, format)
}

/// The mode a context quantum's linears run in: not a verification, not a prefill chunk.
const CONTEXT: LinearMode = LinearMode {
    row_exact: false,
    prefill: false,
};

#[test]
fn a_prompt_chunk_update_needs_the_scratch_of_its_widest_projection() {
    let (update, format) = with_route(true);
    let fc = &update.weights.fc.weight;
    let key_value = &update.weights.layers[0].key_value.weight;
    let expected = [fc, key_value]
        .into_iter()
        .map(|weight| format.scratch_bytes(weight, 512, CONTEXT))
        .max()
        .unwrap_or(0);
    assert!(
        expected > 0,
        "512 rows of the input projection run the native route, which takes scratch"
    );
    assert_eq!(update.scratch_bytes(512, CONTEXT), expected);
}

#[test]
fn a_context_update_of_fewer_than_nine_rows_or_without_the_native_route_needs_no_scratch() {
    let (update, _) = with_route(true);
    assert_eq!(update.scratch_bytes(8, CONTEXT), 0, "below the native route's 9 rows");
    let (without, _) = with_route(false);
    assert_eq!(without.scratch_bytes(512, CONTEXT), 0);
}

#[test]
fn a_bf16_projection_needs_no_scratch() {
    let (_, format) = with_route(true);
    let projection = DrafterProjection::new(bf16(&[64, 32]), 64, 32).unwrap();
    assert_eq!(projection.scratch_bytes(format.as_ref(), 512, CONTEXT), 0);
}

#[test]
fn a_norm_refuses_a_width_that_is_not_its_own() {
    assert!(bf16_object(&bf16(&[128]), &[128]).is_ok());
    assert!(bf16_object(&bf16(&[64]), &[128]).is_err());
    let quantized = weight("w", &[128], WeightFormat::Nvfp4, WeightLayout::RowSplitK128V1);
    assert!(bf16_object(&quantized, &[128]).is_err());
}
