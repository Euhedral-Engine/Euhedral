//! The tensor table of the RCO artifact and the model around it, for the tests that need neither the file nor a device.

#![allow(dead_code, reason = "each test file uses some of these helpers")]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test helper: a failed unwrap is the failure"
)]

use euhedral_inference_edrl::{HEADER_BYTES, Header, LayerType, ModelMetadata, TensorTable};
use euhedral_inference_model::config::ModelConfig;
use euhedral_inference_model::dflash2::Dflash2Config;
use euhedral_inference_settings::{Auto, ModelSettings, Settings};

pub fn fixture() -> &'static str {
    include_str!("../fixtures/rco_table.tsv")
}

pub fn put_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_be_bytes());
}

pub fn put_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_be_bytes());
}

/// The RCO artifact's table, rebuilt in the container's binary form with synthetic offsets, and parsed.
pub fn rco_table_without(skip: impl Fn(&str) -> bool) -> TensorTable {
    table_of(fixture(), skip)
}

/// A tensor table listed in a fixture's rows (`name`, `shape`, ordinals of dtype, format and layout, bytes), rebuilt in
/// the container's binary form with synthetic offsets, and parsed.
pub fn table_of(fixture: &str, skip: impl Fn(&str) -> bool) -> TensorTable {
    let rows: Vec<Vec<&str>> = fixture
        .lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| line.split('\t').collect::<Vec<_>>())
        .filter(|columns| !skip(columns[0]))
        .collect();
    let mut table = Vec::new();
    let mut entries: Vec<(Vec<u8>, u64)> = Vec::new();
    for columns in &rows {
        let shape: Vec<u64> = columns[1].split('x').map(|d| d.parse().unwrap()).collect();
        let mut entry = Vec::new();
        put_u32(&mut entry, columns[0].len() as u32);
        entry.extend_from_slice(columns[0].as_bytes());
        put_u32(&mut entry, shape.len() as u32);
        for dimension in &shape {
            put_u64(&mut entry, *dimension);
        }
        for ordinal in &columns[2..5] {
            put_u32(&mut entry, ordinal.parse().unwrap());
        }
        entries.push((entry, columns[5].parse().unwrap()));
    }
    let table_bytes: usize = entries.iter().map(|(entry, _)| entry.len() + 16).sum();
    let table_offset = HEADER_BYTES as u64;
    let data_offset = table_offset + table_bytes as u64;
    let mut offset = data_offset.div_ceil(4096) * 4096;
    for (entry, bytes) in &entries {
        table.extend_from_slice(entry);
        put_u64(&mut table, offset);
        put_u64(&mut table, *bytes);
        offset = (offset + bytes).div_ceil(4096) * 4096;
    }
    let mut header = Vec::new();
    put_u32(&mut header, 0x5157_454E);
    put_u32(&mut header, 2);
    put_u64(&mut header, HEADER_BYTES as u64);
    put_u64(&mut header, 0);
    put_u64(&mut header, table_offset);
    put_u32(&mut header, entries.len() as u32);
    put_u32(&mut header, 0);
    put_u64(&mut header, data_offset);
    let header = Header::parse(header.as_slice().try_into().unwrap()).unwrap();
    TensorTable::parse(&table, &header, offset).unwrap()
}

/// The drafter configuration words of the DFlash2 artifact.
pub fn drafter_words() -> Vec<i32> {
    vec![
        1,
        5,
        5120,
        17_408,
        32,
        8,
        128,
        8,
        248_070,
        2,
        16,
        16,
        256,
        2048,
        248_320,
        1e-6f32.to_bits() as i32,
        1e7f32.to_bits() as i32,
        5,
        5,
        19,
        33,
        47,
        61,
    ]
}

/// The model's configuration with the drafter's, as the engine holds them once the artifact's file is open.
pub fn dflash2_config() -> ModelConfig {
    let bytes: Vec<u8> = drafter_words().iter().flat_map(|word| word.to_le_bytes()).collect();
    ModelConfig {
        dflash2: Some(Dflash2Config::parse(&bytes).unwrap()),
        ..config()
    }
}

/// The rows of the drafter's objects (`name`, shape, dtype, format and layout ordinals, bytes), as the fixture lists
/// them; the projections are NVFP4 when `nvfp4`, else BF16.
pub fn drafter_rows(nvfp4: bool) -> String {
    let drafter = dflash2_config().dflash2.unwrap();
    let mut rows = String::new();
    let mut put = |name: &str, shape: &[usize], dtype: u32, format: u32, layout: u32| {
        let elements: usize = shape.iter().product();
        let bytes = match format {
            3 => 4 * elements,
            7 => {
                // NVFP4 in the K128 row split: codes, then one scale per 16 columns, each plane aligned, then a trailer.
                let (rows, k) = (shape[0], shape[1].div_ceil(128) * 128);
                let scales = (rows * k / 2).div_ceil(256) * 256;
                (scales + rows * (k / 16)).div_ceil(256) * 256 + 4
            }
            _ => 2 * elements,
        };
        let shape: Vec<String> = shape.iter().map(ToString::to_string).collect();
        rows.push_str(&format!(
            "{name}\t{}\t{dtype}\t{format}\t{layout}\t{bytes}\n",
            shape.join("x")
        ));
    };
    let words = drafter_words();
    put("dflash2/config", &[words.len()], 6, 3, 0);
    let (hidden, rank) = (drafter.hidden, drafter.selector_rank);
    let (projected_format, projected_layout) = if nvfp4 { (7, 1) } else { (0, 0) };
    put(
        "dflash2/fc",
        &[hidden, drafter.tap_width()],
        0,
        projected_format,
        projected_layout,
    );
    put("dflash2/hidden_norm", &[hidden], 0, 0, 0);
    put("dflash2/final_norm", &[hidden], 0, 0, 0);
    put("dflash2/selector/hidden_projection", &[rank, hidden], 0, 0, 0);
    put("dflash2/selector/predecessor", &[drafter.vocab, rank], 0, 0, 0);
    put("dflash2/selector/successor", &[drafter.vocab, rank], 0, 0, 0);
    for layer in 0..drafter.layers {
        let at = |tail: &str| format!("dflash2/layers/{layer}/{tail}");
        put(&at("input_norm"), &[hidden], 0, 0, 0);
        put(&at("post_attention_norm"), &[hidden], 0, 0, 0);
        put(
            &at("attention/query"),
            &[drafter.query_width(), hidden],
            0,
            projected_format,
            projected_layout,
        );
        put(
            &at("attention/key_value"),
            &[2 * drafter.kv_width(), hidden],
            0,
            projected_format,
            projected_layout,
        );
        put(
            &at("attention/output"),
            &[hidden, drafter.query_width()],
            0,
            projected_format,
            projected_layout,
        );
        put(&at("attention/query_norm"), &[drafter.head_dim], 0, 0, 0);
        put(&at("attention/key_norm"), &[drafter.head_dim], 0, 0, 0);
        put(
            &at("mlp/gate_up"),
            &[2 * drafter.intermediate, hidden],
            0,
            projected_format,
            projected_layout,
        );
        put(
            &at("mlp/down"),
            &[hidden, drafter.intermediate],
            0,
            projected_format,
            projected_layout,
        );
        for conv in ["attention_conv", "mlp_conv"] {
            put(&at(&format!("{conv}/base")), &[2, drafter.conv_kernel, hidden], 0, 0, 0);
            put(
                &at(&format!("{conv}/projection")),
                &[drafter.conv_projection_width(), hidden],
                0,
                projected_format,
                projected_layout,
            );
        }
    }
    rows
}

/// The RCO artifact's table with the drafter's objects added (the DFlash2 artifact keeps the MTP layer), less the
/// objects `skip` names.
pub fn dflash2_table_without(nvfp4: bool, skip: impl Fn(&str) -> bool) -> TensorTable {
    let base = fixture().to_string();
    table_of(&(base + &drafter_rows(nvfp4)), skip)
}

pub fn rco_table() -> TensorTable {
    rco_table_without(|_| false)
}

pub fn metadata() -> ModelMetadata {
    ModelMetadata {
        vocab_size: 248_320,
        hidden_size: 5120,
        num_hidden_layers: 64,
        num_attention_heads: 24,
        num_key_value_heads: 4,
        attention_head_dim: 256,
        intermediate_size: 17_408,
        linear_num_key_heads: 16,
        linear_num_value_heads: 48,
        linear_key_head_dim: 128,
        linear_value_head_dim: 128,
        linear_conv_kernel_dim: 4,
        rms_norm_epsilon: 1e-6,
        rope_theta: 1e7,
        partial_rotary_factor: 0.25,
        max_position_embeddings: 262_144,
        hidden_activation: "silu".to_string(),
        layer_types: (0..64)
            .map(|layer| {
                if layer % 4 == 3 {
                    LayerType::FullAttention
                } else {
                    LayerType::GatedDeltaNet
                }
            })
            .collect(),
        num_experts: 0,
        num_experts_per_token: 0,
        moe_intermediate_size: 0,
        shared_expert_intermediate_size: 0,
        tie_word_embeddings: false,
        attention_output_gate: true,
        mtp_layer_count: 1,
        draft_depth: Some(4),
    }
}

pub fn config() -> ModelConfig {
    ModelConfig::from(&metadata())
}

/// The prefill chunk the tests that count chunk boundaries and chunk-sized workspaces run at.
pub const PREFILL_CHUNK: u32 = 512;

pub fn settings(max_tokens: u32) -> Settings {
    let mut settings = Settings::with_model(ModelSettings::default());
    settings.context.max_tokens = max_tokens;
    settings.batching.prefill_chunk_tokens = Auto::Value(PREFILL_CHUNK);
    settings
}
