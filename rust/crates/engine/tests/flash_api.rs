use std::sync::Arc;
use std::time::Instant;

use euhedral_inference_cuda::SubmitMode;
use euhedral_inference_cuda::lanes::LaneTable;
use euhedral_inference_engine::flash::generate::{Message, Retired, Score, Step};
use euhedral_inference_engine::flash::moe::block::MoeBlock;
use euhedral_inference_engine::flash::ple::PleRows;
use euhedral_inference_engine::flash::quantum::{FlashQuantum, Scoring};
use euhedral_inference_engine::generation::CancelHandle;
use euhedral_inference_engine::stages::QuantumError;
use euhedral_inference_model::config::ModelConfig;
use euhedral_inference_model::flash::chunk::ChunkPlacement;
use euhedral_inference_model::workspace::Workspace;

type ConstructFlashQuantum = fn(
    Vec<u32>,
    Scoring,
    Arc<ChunkPlacement>,
    Arc<PleRows>,
    Arc<MoeBlock>,
    Arc<Workspace>,
    SubmitMode,
    &ModelConfig,
    LaneTable,
    CancelHandle,
) -> Result<FlashQuantum, QuantumError>;

#[test]
fn flash_struct_literals_and_allocating_quantum_constructor_remain_public() {
    let _constructor: ConstructFlashQuantum = FlashQuantum::new;
    let step = Step {
        tokens: vec![1],
        score: Score::None,
        prefill: true,
        fresh: true,
    };
    let retired = Retired {
        result: Ok(Box::new([1])),
        at: Instant::now(),
    };
    assert_eq!(step.tokens, [1]);
    assert_eq!(retired.result.unwrap().as_ref(), &[1]);
    match Message::Retired(Retired {
        result: Ok(Box::new([1])),
        at: Instant::now(),
    }) {
        Message::Retired(_) => {}
    }
}
