use euhedral_inference_edrl::tiny_flash::{TinyFlash, tiny_config};
use euhedral_inference_model::flash::buffers::ALIGNMENT;
use euhedral_inference_model::flash_config::FlashModelConfig;
use euhedral_inference_model::residency::{
    budget::HostBudget,
    flash::{FlashMode, FlashPlanInputs, plan_flash_with_compact},
};
use euhedral_inference_settings::{KvFormat, MemorySettings};

use super::*;
use crate::flash::load::FixedLayout;
use crate::flash::ple::{MemoryShard, NgramRows, ShardBytes};
use crate::flash::startup::PaddedDown;

#[test]
fn the_allocation_admits_complete_kv_and_rejects_a_short_plan_before_allocation() {
    for pages in [1u64, 2, 3, 128, 129, 512] {
        for tokens in [256 * (pages - 1) + 1, 256 * pages] {
            let tables = (0..=pages.next_power_of_two().ilog2())
                .map(|shift| 16 << shift)
                .sum::<u64>();
            let expected = 10 * (2 * pages * 256 * 272 * 2 + tables);
            assert_eq!(flash_kv_device_bytes(10, 512, tokens, KvFormat::Fp8), Some(expected));
            assert!(check_allocation("KV pages and tables", &[expected], expected).is_ok());
            assert!(check_allocation("KV pages and tables", &[expected], expected - 1).is_err());
        }
    }
}

#[test]
fn the_plan_admits_the_entire_blueprint_workspace_and_verifier_checkpoint() {
    let mut config = tiny_config();
    config.text.max_position_embeddings = 32768;
    config.attention.head_dim = 256;
    config.gdn.key_head_dim = 128;
    config.gdn.value_head_dim = 128;
    config.qsa.head_dim = 128;
    config.qsa.num_heads = 4;
    config.qsa.compress_ratio = 4;
    config.qsa.indexer_budget = 2048;
    config.hyper_connection.lowrank = 8;
    let fixture = TinyFlash::new(config);
    let config = &fixture.config;
    let dimensions = FlashModelConfig::from_flash(config).unwrap();
    let plan = plan_flash_with_compact(
        &dimensions,
        &fixture.tensors,
        &fixture.banks,
        &MemorySettings::default(),
        FlashPlanInputs {
            kv_format: KvFormat::Fp8,
            max_context_tokens: 32768,
            mode: FlashMode::TEXT,
            device_free: 24 << 30,
            host: HostBudget::stated(4 << 30),
        },
        4096,
        false,
        1 << 20,
    )
    .unwrap();
    // SAFETY: the layout only performs address arithmetic, and these addresses are never submitted.
    let device = unsafe { euhedral_inference_cuda::DevicePtr::from_raw(0x1_0000_0000) };
    // SAFETY: the same applies to the synthetic host mapping.
    let host = unsafe { euhedral_inference_cuda::DevicePtr::from_raw(0x2_0000_0000) };
    let weights = FixedLayout::of(&plan, &fixture.tensors)
        .unwrap()
        .resolve(device, Some(host))
        .unwrap();
    let total_rows = config
        .ngram
        .heads_offsets
        .iter()
        .zip(&config.ngram.heads_vocab_sizes)
        .map(|(offset, rows)| offset + rows)
        .max()
        .unwrap() as u64;
    let width = config.ple.embed_dim / config.ngram.heads_per_ngram;
    let shard_rows = config.ngram.shard_rows as u64;
    let shards = (0..total_rows.div_ceil(shard_rows))
        .map(|shard| {
            let bytes = NgramRows::shard_extent(shard, shard_rows, total_rows, width).unwrap().0;
            Arc::new(MemoryShard(vec![0; bytes as usize])) as Arc<dyn ShardBytes>
        })
        .collect::<Vec<_>>();
    let scales = vec![1.0; shards.len()];
    let table = NgramRows::new(shards, shard_rows, total_rows, width, scales).unwrap();
    let tables = [(config.ple.layers[0] as u32, Arc::new(table))];
    let spec = sequence_spec(config, 32768).unwrap();

    for rows in [1, 257, 4096] {
        let blueprint = Blueprint::new(&Ingredients {
            config,
            weights: &weights,
            padded_down: &PaddedDown::none(),
            tables: &tables,
            banks: &fixture.banks,
            buckets: Buckets::new(rows, config.moe.num_experts, config.moe.experts_per_token).unwrap(),
            device: Nvfp4Device::with_native_route(false, 1),
            max_tokens: 32768,
        })
        .unwrap();
        let actual_rows = blueprint.capacity_rows();
        let regions = FlashRegions::over(device, actual_rows, blueprint.streams(), blueprint.scratch()).unwrap();
        let extent = regions.expansion.get() - device.get() + blueprint.scratch().expansion;
        let region_bytes = extent.next_multiple_of(ALIGNMENT);
        assert_eq!(region_bytes, blueprint.region_bytes());
        let carrier = carrier_config(config.text.vocab_size as usize);
        let workspace = Workspace::allocation_bytes(
            &carrier,
            WorkspaceRows {
                rows: u64::from(rows),
                logits_rows: 1,
            },
            &[],
            1,
        );
        let extents = [
            spec.bytes(),
            region_bytes,
            workspace,
            u64::from(config.text.vocab_size) * 2,
            8,
        ];
        let required: u64 = extents.iter().sum();
        let verifier = Checkpoint::bytes(&spec, config.gdn.num_value_heads) + 16;
        let independently_sized_kv = 2 * 128 * 256 * 272 + 16 * 255;
        let mut exact = plan.device;
        exact.workspace = required;
        exact.gdn_state = 0;
        exact.indexer = 0;
        exact.kv = independently_sized_kv;
        let admit = |budget, verifier| {
            admit_sequence(
                config,
                &spec,
                &blueprint,
                workspace,
                budget,
                KvFormat::Fp8,
                Some(verifier),
            )
        };
        let admitted = admit(&exact, verifier).unwrap();
        assert_eq!(admitted.region_bytes, region_bytes);
        assert_eq!(admitted.attention_layers, 1);
        assert_eq!(admitted.kv_width, 256);

        let mut short_workspace = exact;
        short_workspace.workspace -= 1;
        assert!(
            admit(&short_workspace, verifier)
                .err()
                .unwrap()
                .to_string()
                .contains("state and workspaces")
        );
        let mut short_kv = exact;
        short_kv.kv -= 1;
        assert!(
            admit(&short_kv, verifier)
                .err()
                .unwrap()
                .to_string()
                .contains("KV pages and tables")
        );
        assert!(
            admit(&exact, verifier - 1)
                .err()
                .unwrap()
                .to_string()
                .contains("verification state and prefix restore")
        );
    }
}
