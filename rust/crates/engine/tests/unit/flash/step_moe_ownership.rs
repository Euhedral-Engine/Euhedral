//! The Flash step's block ownership through dispatch refusal and graph retirement.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use euhedral_graph::{Gate, LaneId, QuantumOutcome, Stage, StageCx, StageError, StageId, Submitted};
use euhedral_inference_cuda::flash_error::FlashError;
use euhedral_inference_cuda::{PinnedPool, SubmitMode};
use euhedral_inference_edrl::tiny_flash::tiny_config;
use euhedral_inference_engine::flash::moe::block::{MoeBlock, MoeStaging};
use euhedral_inference_engine::flash::moe::routing::DescriptorLayout;
use euhedral_inference_engine::flash::plan::NodeKind;
use euhedral_inference_engine::flash::ple::PleRows;
use euhedral_inference_engine::flash::quantum::{FlashQuantum, Scoring};
use euhedral_inference_engine::flash::step::{Buckets, FlashStep, NodeStages, StepError};
use euhedral_inference_engine::generation::CancelHandle;
use euhedral_inference_model::flash::chunk::ChunkPlacement;
use euhedral_inference_model::workspace::Workspace;
use euhedral_inference_model::workspace_layout::WorkspaceRows;
use euhedral_inference_runtime::Handoff;
use euhedral_inference_settings::KvFormat;

use crate::{common, linear_gpu, typed};

const GUARD: Duration = Duration::from_secs(20);

struct EmbedGate {
    hold_next: AtomicBool,
    waiting: Handoff<Gate>,
}

impl Stage<FlashQuantum> for EmbedGate {
    fn run(&self, _: &FlashQuantum, cx: &StageCx<'_>) -> Result<Submitted, StageError> {
        if self.hold_next.swap(false, Ordering::AcqRel) {
            self.waiting.send(cx.hold());
            return Err(StageError::Held);
        }
        Ok(Submitted::done())
    }
}

struct Pass;

impl Stage<FlashQuantum> for Pass {
    fn run(&self, _: &FlashQuantum, _: &StageCx<'_>) -> Result<Submitted, StageError> {
        Ok(Submitted::done())
    }
}

struct Stages(Arc<EmbedGate>);

impl NodeStages for Stages {
    fn stage(&self, _: u32, kind: NodeKind) -> Result<Arc<dyn Stage<FlashQuantum>>, FlashError> {
        if kind == NodeKind::Embed {
            return Ok(self.0.clone());
        }
        Ok(Arc::new(Pass))
    }
}

#[test]
#[ignore = "needs a GPU and the native library"]
fn flash_dispatch_returns_moe_block_ownership_on_refusal_and_retirement() {
    let _light = common::light();
    let Some(rig) = linear_gpu::rig() else { return };
    let host = typed::host();
    let model = common::config();
    let workspace = Arc::new(
        Workspace::allocate(
            &rig.library,
            &model,
            WorkspaceRows {
                rows: 1,
                logits_rows: 1,
            },
            &[],
        )
        .unwrap(),
    );
    let layout = DescriptorLayout::new(3, 2, 1).unwrap();
    let pool = PinnedPool::new(&rig.library, 1 << 20);
    let block = Arc::new(MoeBlock::new(MoeStaging::new(&pool, layout).unwrap(), &layout).unwrap());
    let quantum = || {
        FlashQuantum::new(
            vec![0],
            Scoring::None,
            Arc::new(ChunkPlacement::new(0, 0, KvFormat::Fp8, Vec::new()).unwrap()),
            Arc::new(PleRows::new(Box::new([]))),
            Arc::clone(&block),
            Arc::clone(&workspace),
            SubmitMode {
                pdl: false,
                row_exact: false,
                prompt: false,
            },
            &model,
            rig.typed.table.clone(),
            CancelHandle::default(),
        )
        .unwrap()
    };
    let controlled = Arc::new(EmbedGate {
        hold_next: AtomicBool::new(false),
        waiting: Handoff::empty(),
    });
    let retired = Arc::new(Handoff::empty());
    let notify = Arc::clone(&retired);
    let step = FlashStep::new(
        &tiny_config(),
        Buckets::new(1, 3, 2).unwrap(),
        &rig.typed.seat(&host),
        LaneId(0),
        &Stages(Arc::clone(&controlled)),
        move |quantum, outcome| notify.send((quantum, outcome)),
    )
    .unwrap();
    let (mut predecessor, old, old_refusal) = {
        controlled.hold_next.store(true, Ordering::Release);
        let accepted = step.start(quantum(), &[]).unwrap();
        let gate = controlled
            .waiting
            .wait(GUARD)
            .expect("the admitted Flash step never held embed");
        let (error, refused) = step.start(quantum(), &[]).unwrap_err();
        assert!(error.to_string().contains("another live quantum"));
        assert!(Arc::ptr_eq(refused.moe_block(), &block));
        gate.release();
        let (retired, outcome) = retired.wait(GUARD).expect("the first Flash step never retired");
        assert_eq!(outcome, QuantumOutcome::Completed);
        (accepted, retired, refused)
    };

    // The invalid external edge makes the graph refuse after the step claimed the block.
    predecessor.sink = StageId(usize::MAX);
    let (error, refused) = step.start(quantum(), &[&predecessor]).unwrap_err();
    assert!(matches!(error, StepError::Graph(_)));
    assert!(Arc::ptr_eq(refused.moe_block(), &block));
    controlled.hold_next.store(true, Ordering::Release);
    let accepted = step.start(*refused, &[]).unwrap();
    let gate = controlled
        .waiting
        .wait(GUARD)
        .expect("the reacquired Flash step never held embed");
    drop(old);
    drop(old_refusal);
    let (error, refused) = step.start(quantum(), &[]).unwrap_err();
    assert!(error.to_string().contains("another live quantum"));
    drop(refused);
    gate.release();
    assert_eq!(
        retired.wait(GUARD).expect("the retried Flash step never retired").1,
        QuantumOutcome::Completed
    );
    drop(accepted);
    drop(predecessor);
    host.close();
}
