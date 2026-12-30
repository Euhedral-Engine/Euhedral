//! The mixture-of-experts launches of Flash-Next on a GPU, each against a host reference at a small synthetic shape:
//! the router with its readback, the expert stages (gate and up with SwiGLU, down, combine) over a description the
//! host planner wrote, and the shared expert's padded SwiGLU with the finish and the zero fill of a block without
//! routed pairs. The expert records are NVFP4 tensors built here, so the reference dequantizes the codes itself.

use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use euhedral_inference_cuda::shapes::Launch;
use euhedral_inference_cuda::{DeviceBuffer, PinnedPool, PooledPinned};
use euhedral_inference_engine::flash::moe::block::{MoeBlock, MoeStaging};
use euhedral_inference_engine::flash::moe::ops::{
    ExpertGeometry, ExpertItems, expert_combine, expert_down, expert_gate_up, moe_finish, router, swiglu, swiglu_padded,
};
use euhedral_inference_engine::flash::moe::routing::{DescriptorLayout, Routing};
use euhedral_inference_model::flash::sequence::Op;

use super::{E2M1, e4m3, gaussians, on_device, queue, read, round, sigmoid, silu};
use crate::common;
use crate::linear_gpu::{Random, Rig, assert_close, bf16, empty, rig, upload};

const HIDDEN: u32 = 128;
const INTER: u32 = 128;
const EXPERTS: u32 = 4;
const TOP_K: u32 = 2;
const ROWS: u32 = 3;
/// The block scale codes the tensors draw from: E4M3 exponents 6 and 7, so scales between 0.5 and 2.
const SCALE_CODES: Range<u8> = 0x30..0x40;
const GLOBAL: f32 = 0.03125;

fn launches(rig: &Rig, launches: Vec<Launch>) {
    let ops: Vec<Op<'_>> = launches.into_iter().map(Op::Launch).collect();
    queue(rig, &ops);
}

fn align256(bytes: usize) -> usize {
    bytes.next_multiple_of(256)
}

/// A plain NVFP4 tensor of `rows` rows of `k` values (`k` a multiple of 128) with random codes and scales: its bytes,
/// then its values as the kernel reads them before the global scale.
fn tensor(random: &mut Random, rows: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
    let scales_at = align256(rows * k / 2);
    let global_at = align256(scales_at + rows * k / 16);
    let mut bytes = vec![0u8; align256(global_at + 4)];
    let mut values = vec![0.0f32; rows * k];
    for row in 0..rows {
        for block in 0..k / 16 {
            let scale = SCALE_CODES.start + (random.next_u64() % u64::from(SCALE_CODES.len() as u8)) as u8;
            bytes[scales_at + row * k / 16 + block] = scale;
            for at in block * 16..block * 16 + 16 {
                let nibble = (random.next_u64() % 16) as u8;
                let byte = &mut bytes[row * k / 2 + at / 2];
                *byte |= nibble << (4 * (at % 2));
                let sign = if nibble & 8 == 0 { 1.0 } else { -1.0 };
                values[row * k + at] = sign * E2M1[usize::from(nibble & 7)] * e4m3(scale);
            }
        }
    }
    bytes[global_at..global_at + 4].copy_from_slice(&GLOBAL.to_le_bytes());
    (bytes, values)
}

/// `rows` rows of `values` (`k` wide) times the rows of `weights`, BF16-rounded after the global scale.
fn project(weights: &[f32], x: &[f32], n: usize, k: usize) -> Vec<f32> {
    (0..n)
        .map(|row| {
            let sum: f32 = (0..k).map(|at| weights[row * k + at] * x[at]).sum();
            round(sum * GLOBAL)
        })
        .collect()
}

fn pinned_words(pool: &Arc<PinnedPool>, bytes: usize) -> PooledPinned {
    pool.acquire(bytes).unwrap()
}

#[test]
#[ignore = "needs a GPU and the native library"]
fn router_picks_the_top_experts_and_reads_them_back() {
    let _card = common::card();
    let Some(rig) = rig() else { return };
    let (rows, experts, k) = (3u32, 16u32, 4u32);
    let mut random = Random::new(21);
    let mut logits = gaussians(&mut random, (rows * experts) as usize, 2.0);
    // The last row is all ties: the lowest experts win and share the weight equally.
    logits[(2 * experts) as usize..].fill(0.5);
    let logits_device = on_device(&rig, &logits);
    let ids_device = empty(&rig.library, (rows * k) as usize * 4);
    let weights_device = empty(&rig.library, (rows * k) as usize * 2);
    let pool = PinnedPool::new(&rig.library, 1 << 20);
    let ids_host = pinned_words(&pool, (rows * k) as usize * 4);
    let weights_host = pinned_words(&pool, ((rows * k) as usize * 2).next_multiple_of(4));
    let launch = router(
        logits_device.ptr(),
        ids_device.ptr(),
        weights_device.ptr(),
        rows,
        experts,
        k,
    )
    .unwrap();
    queue(
        &rig,
        &[
            Op::Launch(launch),
            Op::Readback {
                destination: ids_host.buffer(),
                offset: 0,
                source: ids_device.ptr(),
                bytes: (rows * k) as usize * 4,
            },
            Op::Readback {
                destination: weights_host.buffer(),
                offset: 0,
                source: weights_device.ptr(),
                bytes: (rows * k) as usize * 2,
            },
        ],
    );
    for row in 0..rows as usize {
        let row_logits = &logits[row * experts as usize..][..experts as usize];
        let top = row_logits.iter().copied().fold(f32::MIN, f32::max);
        let exponentials: Vec<f32> = row_logits.iter().map(|value| (value - top).exp()).collect();
        let total: f32 = exponentials.iter().sum();
        let probabilities: Vec<f32> = exponentials.iter().map(|value| value / total).collect();
        let mut order: Vec<usize> = (0..experts as usize).collect();
        order.sort_by(|a, b| probabilities[*b].total_cmp(&probabilities[*a]).then(a.cmp(b)));
        let picked = &order[..k as usize];
        let sum: f32 = picked.iter().map(|id| probabilities[*id]).sum();
        for (slot, id) in picked.iter().enumerate() {
            let at = row * k as usize + slot;
            let found = ids_host.buffer().word(at).load(Ordering::Relaxed) as i32;
            assert_eq!(found, *id as i32, "row {row} pick {slot}");
            let word = weights_host.buffer().word(at / 2).load(Ordering::Relaxed);
            let bits = (word >> (16 * (at % 2))) as u16;
            let wanted = round(probabilities[*id] / sum);
            let found = f32::from_bits(u32::from(bits) << 16);
            assert!(
                (found - wanted).abs() <= 0.01 * wanted,
                "row {row} weight {slot}: {found} against {wanted}"
            );
        }
    }
}

#[test]
#[ignore = "needs a GPU and the native library"]
fn router_marks_invalid_rows_and_keeps_routing_finite_work() {
    let _card = common::card();
    let Some(rig) = rig() else { return };
    let (rows, experts, k) = (5usize, 512usize, 4usize);
    let mut logits = vec![0.0; rows * experts];
    logits[experts - 1] = f32::NAN;
    logits[2 * experts - 1] = f32::INFINITY;
    logits[2 * experts..4 * experts].fill(f32::NEG_INFINITY);
    logits[3 * experts + 3] = 0.0;
    logits[4 * experts - 1] = 0.0;
    // The lowest finite BF16 value is below the router's previous maximum seed.
    logits[4 * experts..].fill(f32::from_bits(0xff7f_0000));

    let ids = upload(&rig.library, &[0x5a; 5 * 4 * 4]);
    let weights = upload(&rig.library, &[0x5a; 5 * 4 * 2]);
    let run = |logits: &[f32]| {
        let input = on_device(&rig, logits);
        let rows = logits.len() / experts;
        let launch = router(
            input.ptr(),
            ids.ptr(),
            weights.ptr(),
            rows as u32,
            experts as u32,
            k as u32,
        )
        .unwrap();
        launches(&rig, vec![launch]);
        let mut bytes = vec![0; rows * k * 4];
        ids.copy_to_host(0, &mut bytes).unwrap();
        let ids: Vec<_> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(i32::from_le_bytes)
            .collect();
        (ids, read(&weights, rows * k))
    };
    let (found_ids, found_weights) = run(&logits);
    assert_eq!(&found_ids[..3 * k], &[-1; 12]);
    assert_eq!(&found_weights[..3 * k], &[0.0; 12]);
    assert_eq!(&found_ids[3 * k..4 * k], &[3, 511, 0, 1]);
    assert_eq!(&found_weights[3 * k..4 * k], &[0.5, 0.5, 0.0, 0.0]);
    assert_eq!(&found_ids[4 * k..], &[0, 1, 2, 3]);
    assert_eq!(&found_weights[4 * k..], &[0.25; 4]);

    // The same lane and output storage can route the next finite request.
    let (next_ids, next_weights) = run(&[0.0; 512]);
    assert_eq!(next_ids, [0, 1, 2, 3]);
    assert_eq!(next_weights, [0.25; 4]);
}

#[test]
#[ignore = "needs a GPU and the native library"]
fn expert_stages_over_a_planned_description_match_the_host_reference() {
    let _card = common::card();
    let Some(rig) = rig() else { return };
    let (hidden, inter) = (HIDDEN as usize, INTER as usize);
    let mut random = Random::new(33);
    // The records: gate_up [2 inter][hidden], then down [hidden][inter], each at its 256-aligned offset.
    let mut records = Vec::new();
    let mut dequantized = Vec::new();
    let (mut gate_up_offset, mut down_offset, mut record_bytes) = (0, 0, 0);
    for _ in 0..EXPERTS {
        let (gate_up, gate_up_values) = tensor(&mut random, 2 * inter, hidden);
        let (down, down_values) = tensor(&mut random, hidden, inter);
        (gate_up_offset, down_offset) = (0, gate_up.len());
        record_bytes = gate_up.len() + down.len();
        records.extend_from_slice(&gate_up);
        records.extend_from_slice(&down);
        dequantized.push((gate_up_values, down_values));
    }
    let geometry = ExpertGeometry::new(HIDDEN, INTER, gate_up_offset as u64, down_offset as u64).unwrap();
    let experts_device = upload(&rig.library, &records);
    let x = gaussians(&mut random, ROWS as usize * hidden, 1.0);
    let x_device = on_device(&rig, &x);

    // The router's answer, planned by the host: row 0 takes experts 2 and 0, row 1 takes 2 and 3, row 2 takes 0 and 2.
    let ids = [2i32, 0, 2, 3, 0, 2];
    let weights = [0.625f32, 0.375, 0.5, 0.5, 0.75, 0.25];
    let layout = DescriptorLayout::new(EXPERTS, TOP_K, ROWS).unwrap();
    let mut routing = Routing::new(layout);
    routing.plan(ROWS, |i| ids[i], |i| bf16(weights[i])).unwrap();
    let pool = PinnedPool::new(&rig.library, 1 << 20);
    let staged = pinned_words(&pool, layout.bytes());
    routing.fill(&mut |word, value| staged.buffer().word(word).store(value, Ordering::Relaxed));
    for index in 0..routing.active_experts() {
        let expert = routing.active_expert(index).unwrap() as usize;
        let address = experts_device.ptr().get() + (expert * record_bytes) as u64;
        for (word, value) in layout.slot_words(index, address) {
            staged.buffer().word(word).store(value, Ordering::Relaxed);
        }
    }
    let description = empty(&rig.library, layout.bytes());
    let pairs = routing.pair_count();
    let act = empty(&rig.library, pairs as usize * inter * 2);
    let weighted = empty(&rig.library, pairs as usize * hidden * 2);
    let routed = upload(&rig.library, &vec![0xffu8; ROWS as usize * hidden * 2]);
    let at = |offset: usize| description.ptr().offset(offset as u64);

    queue(
        &rig,
        &[Op::Upload {
            destination: description.ptr(),
            source: staged.buffer(),
            offset: 0,
            bytes: layout.bytes(),
        }],
    );
    for index in 0..routing.active_experts() {
        let first = routing.item_start(index).unwrap() as usize;
        let items = ExpertItems {
            slots: at(layout.slots_offset()),
            items: at(layout.items_offset() + 16 * first),
            item_count: routing.item_count(index).unwrap(),
            pairs: at(layout.pairs_offset()),
        };
        launches(
            &rig,
            vec![
                expert_gate_up(&geometry, &items, x_device.ptr(), act.ptr()).unwrap(),
                expert_down(&geometry, &items, act.ptr(), weighted.ptr()).unwrap(),
            ],
        );
    }
    launches(
        &rig,
        vec![
            expert_combine(
                &geometry,
                weighted.ptr(),
                at(layout.row_offsets_offset()),
                at(layout.row_pairs_offset()),
                routed.ptr(),
                ROWS,
            )
            .unwrap(),
        ],
    );

    // The reference: every (row, expert) pair, added into its row in expert order from zero.
    let mut wanted = vec![0.0f32; ROWS as usize * hidden];
    for (expert, (gate_up, down)) in dequantized.iter().enumerate() {
        for row in 0..ROWS as usize {
            let Some(slot) = (0..TOP_K as usize).find(|slot| ids[row * 2 + slot] == expert as i32) else {
                continue;
            };
            let input = &x[row * hidden..][..hidden];
            let projected = project(gate_up, input, 2 * inter, hidden);
            let hidden_act: Vec<f32> = (0..inter)
                .map(|j| round(round(silu(projected[j])) * projected[inter + j]))
                .collect();
            let y = project(down, &hidden_act, hidden, inter);
            let weight = round(weights[row * 2 + slot]);
            for (column, value) in y.iter().enumerate() {
                let at = row * hidden + column;
                wanted[at] = round(wanted[at] + round(value * weight));
            }
        }
    }
    assert_close(&wanted, &read(&routed, ROWS as usize * hidden), hidden, 3e-2, "routed");
}

fn finished(
    rig: &Rig,
    routed: &DeviceBuffer,
    shared: &DeviceBuffer,
    gate: &DeviceBuffer,
    rows: u32,
    width: u32,
) -> Vec<f32> {
    let output = empty(&rig.library, (rows * width) as usize * 2);
    launches(
        rig,
        vec![moe_finish(routed.ptr(), shared.ptr(), gate.ptr(), output.ptr(), rows, width).unwrap()],
    );
    read(&output, (rows * width) as usize)
}

#[test]
#[ignore = "needs a GPU and the native library"]
fn shared_swiglu_and_finish_match_the_host_reference_with_and_without_routed_pairs() {
    let _card = common::card();
    let Some(rig) = rig() else { return };
    let (rows, width, cols, padded) = (3u32, 128u32, 192u32, 256u32);
    let mut random = Random::new(45);
    let gate_values = gaussians(&mut random, (rows * cols) as usize, 1.5);
    let up_values = gaussians(&mut random, (rows * cols) as usize, 1.5);
    let gate = on_device(&rig, &gate_values);
    let up = on_device(&rig, &up_values);
    let padded_act = upload(&rig.library, &vec![0xffu8; (rows * padded) as usize * 2]);
    let plain_act = empty(&rig.library, (rows * cols) as usize * 2);
    launches(
        &rig,
        vec![
            swiglu_padded(gate.ptr(), up.ptr(), padded_act.ptr(), rows, cols, padded).unwrap(),
            swiglu(gate.ptr(), up.ptr(), plain_act.ptr(), rows * cols).unwrap(),
        ],
    );
    let wanted: Vec<f32> = gate_values
        .iter()
        .zip(&up_values)
        .map(|(gate, up)| round(round(silu(*gate)) * up))
        .collect();
    assert_close(&wanted, &read(&plain_act, wanted.len()), cols as usize, 1e-2, "swiglu");
    let stored = read(&padded_act, (rows * padded) as usize);
    for row in 0..rows as usize {
        let at = row * padded as usize;
        assert_close(
            &wanted[row * cols as usize..][..cols as usize],
            &stored[at..at + cols as usize],
            cols as usize,
            1e-2,
            "padded swiglu",
        );
        assert!(
            stored[at + cols as usize..at + padded as usize]
                .iter()
                .all(|value| *value == 0.0),
            "row {row} pad"
        );
    }

    let shared_values = gaussians(&mut random, (rows * width) as usize, 1.0);
    let routed_values = gaussians(&mut random, (rows * width) as usize, 1.0);
    let gate_raw = gaussians(&mut random, rows as usize, 2.0);
    let shared = on_device(&rig, &shared_values);
    let gate_raw_device = on_device(&rig, &gate_raw);
    let expected = |routed: &[f32]| -> Vec<f32> {
        (0..(rows * width) as usize)
            .map(|at| {
                let scale = round(sigmoid(gate_raw[at / width as usize]));
                round(routed[at] + round(scale * shared_values[at]))
            })
            .collect()
    };
    // A block with routed pairs adds the shared expert to the combined output.
    let routed = on_device(&rig, &routed_values);
    assert_close(
        &expected(&routed_values),
        &finished(&rig, &routed, &shared, &gate_raw_device, rows, width),
        width as usize,
        1e-2,
        "finish",
    );
    // A block without pairs zeroes stale scratch first, so only the shared part is left.
    let stale = upload(&rig.library, &vec![0xffu8; (rows * width) as usize * 2]);
    queue(
        &rig,
        &[Op::Zero {
            address: stale.ptr(),
            bytes: u64::from(rows * width) * 2,
        }],
    );
    assert_close(
        &expected(&vec![0.0; (rows * width) as usize]),
        &finished(&rig, &stale, &shared, &gate_raw_device, rows, width),
        width as usize,
        1e-2,
        "finish without pairs",
    );
}

#[test]
#[ignore = "needs a GPU and the native library"]
fn a_moe_block_uses_the_layout_of_its_staging() {
    let _light = common::light();
    let Some(rig) = rig() else { return };
    let pool = PinnedPool::new(&rig.library, 1 << 20);
    let layout = DescriptorLayout::new(8, 2, 4).unwrap();
    let mismatched = DescriptorLayout::new(8, 4, 2).unwrap();
    let staging = MoeStaging::new(&pool, layout).unwrap();
    assert_eq!(layout.max_active(), mismatched.max_active());
    let error = MoeBlock::new(staging, &mismatched).unwrap_err().to_string();
    assert!(error.contains(&format!("{layout:?}")));
    assert!(error.contains(&format!("{mismatched:?}")));
    let staging = MoeStaging::new(&pool, layout).unwrap();
    let block = MoeBlock::new(staging, &layout).unwrap();
    assert_eq!(block.plan().width(), layout.max_active());
}

mod retirement {
    use std::ffi::c_void;
    use std::mem::{forget, transmute};
    use std::num::NonZeroUsize;
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
    use std::time::Duration;

    use euhedral_gpu::cuda::CudaQueue;
    use euhedral_gpu::{Lane, LaneStream};
    use euhedral_graph::{
        ControlError, FailureDomain, LaneControl, LaneId, LanePool, Marker, QuantumOutcome, QueueId, RetireSlot, Stage,
        StageCx, StageError, StageGraph, StageId, Submitted, Timeline,
    };
    use euhedral_inference_cuda::{CudaLibrary, DeviceBuffer, DevicePtr, KernelOps, PinnedBuffer, SubmitMode};
    use euhedral_inference_edrl::tiny_flash::tiny_config;
    use euhedral_inference_engine::flash::load::FixedLinear;
    use euhedral_inference_engine::flash::moe::block::BlockPlan;
    use euhedral_inference_engine::flash::moe::expert::MoeExpert;
    use euhedral_inference_engine::flash::moe::host::{MoeHost, MoeWork};
    use euhedral_inference_engine::flash::moe::layer::{MoeLayer, MoeShape, MoeWeights};
    use euhedral_inference_engine::flash::moe::ops::ExpertGeometry;
    use euhedral_inference_engine::flash::moe::routing::{DescriptorLayout, Routing};
    use euhedral_inference_engine::flash::moe::source::{Arrival, ExpertSource, HeldExpert};
    use euhedral_inference_engine::flash::plan::{DensePlan, NodeKind};
    use euhedral_inference_engine::residency::experts::ExpertId;
    use euhedral_inference_engine::stages::{LaneTable, Launch, StageQuantum, Unmarked, await_failed, run_eager};
    use euhedral_inference_model::flash::buffers::{FlashRegions, StreamShape, Weight};
    use euhedral_inference_model::formats::flash_nvfp4::{Nvfp4Device, Nvfp4Weight};
    use euhedral_inference_runtime::Handoff;
    use euhedral_memory::cuda::{CuDevicePtr, CuResult, CuStream};

    use crate::common;
    use crate::linear_gpu::empty;
    use crate::typed::{self, Typed};

    const HOME: LaneId = LaneId(0);
    const EXPERT: LaneId = LaneId(1);
    const RECORD: [u8; 4] = [0xd3, 0x8f, 0x10, 0x59];
    const FAILED: &str = "expert stopped after the record read";
    const GUARD: Duration = Duration::from_secs(20);

    type HostAddress = unsafe extern "system" fn(*mut c_void, i32, CuDevicePtr) -> CuResult;
    type WaitValue = unsafe extern "system" fn(CuStream, CuDevicePtr, u32, u32) -> CuResult;

    struct Gate<'a> {
        typed: &'a Typed,
        flag: Arc<PinnedBuffer>,
        record: Arc<DeviceBuffer>,
        output: Arc<DeviceBuffer>,
    }

    impl Gate<'_> {
        fn hold(&self) {
            let driver = &self.typed.gpu.device().driver;
            let address = driver.symbol(c"cuPointerGetAttribute");
            let wait = driver.symbol(c"cuStreamWaitValue32_v2");
            assert!(
                !address.is_null(),
                "CUDA could not resolve the mapped host address function"
            );
            assert!(
                !wait.is_null(),
                "CUDA could not resolve the stream memory wait function"
            );
            // SAFETY: these exact driver symbols use the CUDA ABI declared by HostAddress and WaitValue.
            let (address, wait) = unsafe {
                (
                    transmute::<*mut c_void, HostAddress>(address),
                    transmute::<*mut c_void, WaitValue>(wait),
                )
            };
            self.typed
                .lane(EXPERT.0)
                .submit(|stream| {
                    const DEVICE_POINTER: i32 = 3;
                    let mut device_flag: CuDevicePtr = 0;
                    // SAFETY: submission has made the context current. The live pinned word stays mapped
                    // until after the release and drain, including when the test unwinds.
                    let status = unsafe {
                        address(
                            (&mut device_flag as *mut CuDevicePtr).cast(),
                            DEVICE_POINTER,
                            self.flag.as_ptr().addr() as CuDevicePtr,
                        )
                    };
                    assert_eq!(status, 0, "CUDA could not resolve the gate word’s device address");
                    assert_ne!(device_flag, 0, "the gate word has no device address");
                    let raw = stream.raw_stream().unwrap().as_raw();
                    // SAFETY: this is the live device alias of the pinned word. GEQ waits until
                    // the host stores one. No CUDA work or callback has to run to open the gate.
                    let status = unsafe { wait(raw, device_flag, 1, 0) };
                    assert_eq!(status, 0, "CUDA refused the expert lane gate");
                    Ok(())
                })
                .expect("the expert gate was submitted");
        }

        fn open(&self) {
            self.flag.word(0).store(1, Ordering::Release);
        }
    }

    impl Drop for Gate<'_> {
        fn drop(&mut self) {
            self.open();
            if self.typed.library.synchronize().is_err() {
                // A failed fence cannot establish that the queued accesses stopped.
                forget(Arc::clone(&self.flag));
                forget(Arc::clone(&self.record));
                forget(Arc::clone(&self.output));
            }
        }
    }

    #[derive(Debug)]
    struct ObservedHome {
        lane: Arc<CudaQueue>,
        awaited: Handoff<Marker>,
        armed: Handoff<()>,
    }

    impl Timeline for ObservedHome {
        fn id(&self) -> QueueId {
            self.lane.id()
        }

        fn completed(&self) -> u64 {
            self.lane.completed()
        }

        fn issued(&self) -> u64 {
            self.lane.issued()
        }

        fn name(&self) -> &str {
            self.lane.name()
        }

        fn control(&self) -> Option<&dyn LaneControl> {
            Some(self)
        }

        fn failure_domain(&self) -> Option<Arc<FailureDomain>> {
            self.lane.failure_domain()
        }
    }

    impl LaneControl for ObservedHome {
        fn await_marker(&self, marker: Marker) -> Result<(), ControlError> {
            LaneControl::await_marker(&*self.lane, marker)?;
            self.awaited.send(marker);
            Ok(())
        }

        fn notify_retired(&self, slot: &Arc<RetireSlot>) -> Result<(), ControlError> {
            LaneControl::notify_retired(&*self.lane, slot)?;
            self.armed.send(());
            Ok(())
        }

        fn confirm_retired(&self, status: i32) -> Option<ControlError> {
            LaneControl::confirm_retired(&*self.lane, status)
        }
    }

    struct Lease {
        record: Arc<DeviceBuffer>,
        expert: Arc<CudaQueue>,
        submitted: Arc<AtomicU64>,
        dropped: Arc<Handoff<(u64, u64)>>,
    }

    impl HeldExpert for Lease {
        fn device_address(&self) -> u64 {
            self.record.ptr().get()
        }

        fn ready(&self) -> Option<Marker> {
            None
        }

        fn fence_after(&mut self, _: Marker) {
            panic!("the failed expert must return its lease at retirement");
        }
    }

    impl Drop for Lease {
        fn drop(&mut self) {
            self.dropped
                .send((self.submitted.load(Ordering::Acquire), self.expert.completed()));
        }
    }

    struct UnusedSource;

    impl ExpertSource for UnusedSource {
        fn fetch(&self, _: ExpertId, _: bool, _: Arc<AtomicBool>, _: Arrival) -> Result<(), String> {
            Err("the test already holds the slot".to_owned())
        }
    }

    fn layer(library: &Arc<CudaLibrary>, layout: DescriptorLayout) -> (DeviceBuffer, DeviceBuffer, Arc<MoeLayer>) {
        let geometry = ExpertGeometry::new(128, 128, 0, 4096).unwrap();
        let shape = MoeShape::new(layout, geometry, 192).unwrap();
        let device = Nvfp4Device::with_native_route(false, 8);
        let stream = StreamShape::new(128, 2).unwrap();
        let spare = empty(library, 4096);
        let weight = || Weight {
            address: spare.ptr(),
            bytes: 4096,
        };
        let nvfp4 = || {
            FixedLinear::Nvfp4(Nvfp4Weight {
                weight: weight(),
                sd4: false,
            })
        };
        let weights = MoeWeights {
            router: weight(),
            shared_gate: nvfp4(),
            shared_up: nvfp4(),
            shared_down: nvfp4(),
            shared_down_padded: None,
            shared_expert_gate: weight(),
        };
        let sizes = MoeLayer::scratch_sizes(&shape, &weights, &device);
        let rows = layout.max_rows();
        let regions = empty(library, FlashRegions::bytes(rows, stream, sizes) as usize);
        let flash = FlashRegions::over(regions.ptr(), rows, stream, sizes).unwrap();
        let layer = MoeLayer::new(0, 0, shape, weights, flash, device, Arc::new(UnusedSource)).unwrap();
        // Hold the layer's weights and scratch through graph shutdown.
        (spare, regions, Arc::new(layer))
    }

    struct Quantum {
        lanes: LaneTable,
        plan: Arc<BlockPlan>,
        failed: Unmarked,
        cancel: Arc<AtomicBool>,
        record: DevicePtr,
        slot: [AtomicU32; 2],
        output: Arc<DeviceBuffer>,
        submitted: Arc<AtomicU64>,
        abandoned: Arc<Handoff<(u64, Option<u64>)>>,
        await_expert: bool,
    }

    impl StageQuantum for Quantum {
        fn lanes(&self) -> &LaneTable {
            &self.lanes
        }

        fn submit_mode(&self) -> SubmitMode {
            SubmitMode {
                pdl: false,
                row_exact: false,
                prompt: false,
            }
        }

        fn failed_markers(&self) -> &Unmarked {
            &self.failed
        }

        fn check_prepared(&self) -> Result<(), StageError> {
            Ok(())
        }
    }

    struct ReadRecord<'a>(&'a [Marker]);

    impl Launch<Quantum> for ReadRecord<'_> {
        fn waits(&self, _: &Quantum) -> Vec<Marker> {
            self.0.to_vec()
        }

        fn launch(&self, quantum: &Quantum, kernels: &mut dyn KernelOps) -> Result<(), StageError> {
            kernels
                .copy_device_to_device(quantum.output.ptr(), quantum.record, RECORD.len() as u64)
                .map_err(|error| StageError::Fatal(error.to_string()))?;
            Err(StageError::Fatal(FAILED.to_owned()))
        }
    }

    impl MoeHost for Quantum {
        fn verifies(&self) -> bool {
            false
        }

        fn block_plan(&self) -> Result<&Arc<BlockPlan>, StageError> {
            Ok(&self.plan)
        }

        fn cancel_flag(&self) -> Arc<AtomicBool> {
            Arc::clone(&self.cancel)
        }

        fn rows(&self) -> usize {
            1
        }

        fn check_staging(&self, _: &DescriptorLayout) -> Result<(), StageError> {
            Ok(())
        }

        fn take_routing(&self) -> Result<Box<Routing>, StageError> {
            unreachable!("the test publishes routing before it starts the graph")
        }

        fn give_back(&self, _: Box<Routing>) {
            unreachable!("the test publishes routing before it starts the graph");
        }

        fn router_pick(&self, _: usize) -> (i32, u16) {
            unreachable!("the test publishes routing before it starts the graph")
        }

        fn put_word(&self, word: usize, value: u32) {
            self.slot[word].store(value, Ordering::Relaxed);
        }

        fn await_unmarked(&self, home: &dyn Timeline) {
            assert_eq!(home.id(), self.lanes.get(HOME).unwrap().id());
            let marker = self.failed.latest(EXPERT).expect("the failed expert left no marker");
            self.submitted.store(marker, Ordering::Release);
            if self.await_expert {
                await_failed(self, Some(home));
            }
            self.abandoned.send((marker, self.failed.latest(EXPERT)));
        }

        fn queue(
            &self,
            cx: &StageCx<'_>,
            _: &MoeLayer,
            waits: &[Marker],
            work: MoeWork,
        ) -> Result<Submitted, StageError> {
            assert!(matches!(work, MoeWork::Expert { index: 0, .. }));
            assert_eq!(cx.lane, Some(EXPERT));
            let [lo, hi] = self.slot.each_ref().map(|word| u64::from(word.load(Ordering::Relaxed)));
            assert_eq!(lo | (hi << 32), self.record.get());
            run_eager(&ReadRecord(waits), self, cx)
        }
    }

    struct Pass;

    impl Stage<Quantum> for Pass {
        fn run(&self, _: &Quantum, _: &StageCx<'_>) -> Result<Submitted, StageError> {
            Ok(Submitted::done())
        }
    }

    fn retiring_expert_keeps_its_slot_until_the_reader_stops(typed: &Typed, await_expert: bool) {
        let host = typed::host();
        let layout = DescriptorLayout::new(3, 2, 1).unwrap();
        let (_weights, _regions, layer) = layer(&typed.library, layout);
        let record = Arc::new(empty(&typed.library, RECORD.len()));
        let output = Arc::new(empty(&typed.library, RECORD.len()));
        typed::upload_to(&typed.table, typed.lane(HOME.0), &record, 0, &RECORD);
        typed::upload_to(&typed.table, typed.lane(HOME.0), &output, 0, &[0xa1; RECORD.len()]);

        let plan = Arc::new(BlockPlan::new(layout.max_active()));
        let mut routing = Routing::new(layout);
        routing.plan(1, |pair| pair as i32, |_| 0x3f80).unwrap();
        plan.publish(&routing).unwrap();
        let submitted = Arc::new(AtomicU64::new(0));
        let dropped = Arc::new(Handoff::empty());
        let expert = typed.lane(EXPERT.0);
        plan.hold(
            0,
            Box::new(Lease {
                record: Arc::clone(&record),
                expert: Arc::clone(expert),
                submitted: Arc::clone(&submitted),
                dropped: Arc::clone(&dropped),
            }),
        );
        let retired = Arc::new(Handoff::empty());
        let abandoned = Arc::new(Handoff::empty());
        let graph_plan = DensePlan::with_moe(&tiny_config(), 2).unwrap();
        let target = NodeKind::MoeExpert(0, 0);
        let stage_id = StageId(graph_plan.index_of(target).unwrap());
        let stages = graph_plan
            .nodes()
            .iter()
            .map(|node| -> Arc<dyn Stage<Quantum>> {
                if node.kind == target {
                    Arc::new(MoeExpert::new(Arc::clone(&layer), 0))
                } else {
                    Arc::new(Pass)
                }
            })
            .collect();
        let home = Arc::new(ObservedHome {
            lane: Arc::clone(typed.lane(HOME.0)),
            awaited: Handoff::empty(),
            armed: Handoff::empty(),
        });
        let mut runtime = typed.runtime();
        runtime.lanes = Arc::new(LanePool::new(vec![home.clone(), expert.clone()]).unwrap());
        let graph = StageGraph::new(
            graph_plan.spec_on(HOME, &[EXPERT]).unwrap(),
            stages,
            runtime,
            host.lattice(),
            NonZeroUsize::MIN,
            {
                let retired = Arc::clone(&retired);
                let dropped = Arc::clone(&dropped);
                move |_, outcome| retired.send((outcome, dropped.is_set()))
            },
        )
        .unwrap();
        let gate = Gate {
            typed,
            flag: Arc::new(PinnedBuffer::alloc(&typed.library, size_of::<u32>()).unwrap()),
            record: Arc::clone(&record),
            output: Arc::clone(&output),
        };
        gate.flag.word(0).store(0, Ordering::Relaxed);
        gate.hold();
        assert!(
            graph
                .start(
                    Quantum {
                        lanes: typed.table.clone(),
                        plan: Arc::clone(&plan),
                        failed: Unmarked::new(2),
                        cancel: Arc::new(AtomicBool::new(false)),
                        record: record.ptr(),
                        slot: [AtomicU32::new(0), AtomicU32::new(0)],
                        output: Arc::clone(&output),
                        submitted,
                        abandoned: Arc::clone(&abandoned),
                        await_expert,
                    },
                    [],
                    Some(0)
                )
                .is_ok()
        );
        let (marker, kept) = abandoned.wait(GUARD).expect("the failed expert was never abandoned");
        assert!(expert.completed() < marker, "the expert's record read escaped its gate");
        assert_eq!(kept, (!await_expert).then_some(marker));

        // Without the handoff, retirement can release the slot while the reader is still behind the gate.
        // Keep both buffers in this scope until the negative control has drained.
        let drained = Arc::new(Handoff::empty());
        let notify = Arc::clone(&drained);
        assert!(graph.on_complete(Box::new(move || notify.send(()))).is_ok());
        graph.complete_gracefully();
        home.armed.wait(GUARD).expect("home never armed quantum retirement");
        let expected = Marker::new(expert.id(), EXPERT, marker);
        if await_expert {
            assert_eq!(
                home.awaited.take(),
                Some(expected),
                "home discarded the failed expert marker"
            );
            assert!(
                !dropped.is_set() && !drained.is_set(),
                "the graph returned the slot or drained while the expert lane was gated"
            );
            gate.open();
        } else {
            assert!(
                !home.awaited.is_set(),
                "the control unexpectedly joined the expert lane"
            );
        }
        let (outcome, released_at_retirement) = retired.wait(GUARD).expect("the failed quantum never retired");
        assert!(
            released_at_retirement,
            "the lease was still held in the retirement callback"
        );
        let (read_marker, completed) = dropped.wait(GUARD).expect("retirement never returned the slot lease");
        assert_eq!(read_marker, marker);
        assert_eq!(
            completed >= marker,
            await_expert,
            "lease release relative to the actual queued reader"
        );
        assert_eq!(
            outcome,
            QuantumOutcome::Failed {
                stage: stage_id,
                error: StageError::Fatal(FAILED.to_owned())
            },
        );
        drained
            .wait(GUARD)
            .expect("graceful close never drained the failed expert graph");
        // Opening the gate on drop lets the negative control's queued read complete.
        drop(gate);
        assert_eq!(typed.download(output.ptr(), RECORD.len()), RECORD);
        host.close();
        drop(plan);
    }

    #[test]
    #[ignore = "needs a GPU and the native library"]
    fn a_failed_expert_on_another_lane_returns_its_slot_after_its_reader_stops() {
        let _light = common::light();
        let Some(path) = test_support::require_property("euhedral.cuda.library") else {
            return;
        };
        let library = CudaLibrary::load(&PathBuf::from(path)).unwrap();
        let typed = Typed::plain(&library, 2, 16);
        retiring_expert_keeps_its_slot_until_the_reader_stops(&typed, true);
        retiring_expert_keeps_its_slot_until_the_reader_stops(&typed, false);
    }
}

#[path = "../../unit/flash/step_moe_ownership.rs"]
mod step_moe_ownership;
