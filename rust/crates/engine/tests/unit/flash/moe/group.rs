use std::sync::atomic::AtomicBool;
use std::time::Duration;

use euhedral_graph::LaneId;
use euhedral_graph::testing::{FakeTimeline, GateEvent, StageHarness};

use super::*;
use crate::flash::moe::expert::MoeExpert;
use crate::flash::moe::fetch::MoeFetch;
use crate::flash::moe::routing::{DescriptorLayout, Routing};
use crate::flash::moe::source::{Arrival, ExpertSource};
use crate::flash::moe::testing::{Host, Lease, Log, Source, layer};

fn rig() -> (MoeGroup, StageHarness, Arc<BlockPlan>, Log, Marker) {
    rig_with(Arc::new(Source::default()))
}

fn rig_with(source: Arc<dyn ExpertSource>) -> (MoeGroup, StageHarness, Arc<BlockPlan>, Log, Marker) {
    let stage = MoeGroup(Arc::new(layer(source, true)));
    let (lanes, devices) = FakeTimeline::pool(&["lane"]);
    let harness = StageHarness::new(lanes).on_lane(LaneId(0)).unwrap();
    let layout = DescriptorLayout::new(8, 4, 4).unwrap();
    let mut routing = Routing::new(layout);
    routing.plan(1, |i| [7, 5, 1, 3][i], |_| 0x3f80).unwrap();
    let plan = Arc::new(BlockPlan::new(layout.max_active()));
    plan.publish(&routing).unwrap();
    let log = Log::default();
    let marker = devices[0].submit(Duration::ZERO, &[]);
    (stage, harness, plan, log, marker)
}

#[test]
fn ready_runs_exclude_the_cold_slot_without_reordering_the_pairs() {
    let (stage, harness, plan, log, marker) = rig();
    for (slot, address) in [(0, 0x1000), (2, 0x3000), (3, 0x4000)] {
        plan.hold(slot, Lease::boxed(address, None, &log));
    }
    let host = Host::new(plan.clone()).answering(Ok(Submitted::marker(marker)));
    assert!(harness.run(&stage as &dyn Stage<Host>, &host).result.is_ok());
    assert!(!plan.grouped(0) && !plan.grouped(1) && plan.grouped(2) && plan.grouped(3));
    assert!(plan.ready(0) && !plan.ready(1));
    assert_eq!(
        log.lines(),
        [
            format!("fence 0x3000 behind {}", marker.value),
            "close 0x3000".to_owned(),
            format!("fence 0x4000 behind {}", marker.value),
            "close 0x4000".to_owned(),
        ]
    );
}

#[test]
fn the_group_holds_partially_submitted_leases_until_retirement() {
    let (stage, harness, plan, log, _) = rig();
    plan.hold(0, Lease::boxed(0x1000, None, &log));
    plan.hold(1, Lease::boxed(0x2000, None, &log));
    let host = Host::new(plan.clone()).answering(Err(fatal("the second group launch failed")));
    assert!(matches!(
        harness.run(&stage as &dyn Stage<Host>, &host).result,
        Err(StageError::Fatal(_))
    ));
    harness.abandoned(&stage as &dyn Stage<Host>, &host, LaneId(0)).unwrap();
    assert_eq!(host.log.lines().last().map(String::as_str), Some("await unmarked"));
    assert!(log.lines().is_empty());
    <MoeGroup as Stage<Host>>::retired(&stage, &host, false);
    assert_eq!(log.lines(), ["close 0x1000", "close 0x2000"]);
}

#[test]
fn all_miss_and_canceled_groups_queue_no_device_work() {
    let (stage, harness, plan, log, _) = rig();
    let host = Host::new(plan.clone());
    assert!(harness.run(&stage as &dyn Stage<Host>, &host).result.is_ok());
    assert!(host.log.lines().is_empty());
    plan.hold(0, Lease::boxed(0x1000, None, &log));
    plan.hold(1, Lease::boxed(0x2000, None, &log));
    host.cancel.store(true, Ordering::Release);
    assert!(harness.run(&stage as &dyn Stage<Host>, &host).result.is_ok());
    assert!(host.log.lines().is_empty());
    assert!(log.lines().is_empty());
    <MoeGroup as Stage<Host>>::retired(&stage, &host, false);
    assert_eq!(log.lines(), ["close 0x1000", "close 0x2000"]);
}

#[test]
fn a_retried_group_leaves_every_lease_in_its_original_slot() {
    let (stage, harness, plan, log, _) = rig();
    plan.hold(0, Lease::boxed(0x1000, None, &log));
    plan.hold(1, Lease::boxed(0x2000, None, &log));
    let host = Host::new(plan.clone()).answering(Err(StageError::Retry));
    assert!(matches!(
        harness.run(&stage as &dyn Stage<Host>, &host).result,
        Err(StageError::Retry)
    ));
    assert!(!plan.grouped(0) && !plan.grouped(1));
    assert!(log.lines().is_empty());
    assert_eq!(plan.take(0).unwrap().device_address(), 0x1000);
    assert_eq!(plan.take(1).unwrap().device_address(), 0x2000);
}

type ReadyPacket = [Option<(ExpertId, ReadyArrival)>; 8];

struct PacketSource {
    ready: Handoff<ReadyPacket>,
    cold: Handoff<(ExpertId, Arrival)>,
}

impl PacketSource {
    fn new() -> Self {
        Self {
            ready: Handoff::empty(),
            cold: Handoff::empty(),
        }
    }
}

impl ExpertSource for PacketSource {
    fn fetch(&self, id: ExpertId, scan: bool, _cancel: Arc<AtomicBool>, arrival: Arrival) -> Result<(), String> {
        assert!(!scan);
        self.cold.send((id, arrival));
        Ok(())
    }

    fn claim_ready(&self, experts: ReadyPacket, _cancel: Arc<AtomicBool>) {
        self.ready.send(experts);
    }
}

fn fetch_packet(harness: &StageHarness, fetch_all: &MoeFetchAll, host: &Host, source: &PacketSource) -> ReadyPacket {
    let gate = harness.pass_gate(fetch_all as &dyn Stage<Host>, host);
    assert!(!gate.open && gate.held && gate.contract_breach().is_none());
    let requests = source.ready.take().unwrap();
    for (i, expert) in [1, 3, 5, 7].into_iter().enumerate() {
        assert_eq!(
            requests[i].as_ref().map(|(id, _)| *id),
            Some(ExpertId { bank: 5, expert })
        );
    }
    assert!(requests[4..].iter().all(Option::is_none));
    requests
}

#[test]
fn ready_claims_publish_together_and_the_singleton_and_cold_slot_reach_the_scalar_experts() {
    let source = Arc::new(PacketSource::new());
    let (group, harness, plan, log, marker) = rig_with(source.clone());
    let layer = &group.0;
    let fetch_all = MoeFetchAll(Arc::clone(layer));
    let mut host = Host::new(plan.clone()).answering(Ok(Submitted::marker(marker)));
    let mut claimed = fetch_packet(&harness, &fetch_all, &host, &source);
    for (slot, answer) in [
        (3, Some(Arrived::Held(Lease::boxed(0x4000, None, &log)))),
        (0, Some(Arrived::Held(Lease::boxed(0x1000, None, &log)))),
        (1, None),
    ] {
        claimed[slot].take().unwrap().1(answer);
        assert!(harness.gate_events().is_empty());
        assert!((0..4).all(|i| !plan.ready(i)));
    }
    claimed[2].take().unwrap().1(Some(Arrived::Held(Lease::boxed(0x3000, Some(marker), &log))));
    assert_eq!(harness.gate_events(), [GateEvent::Released]);
    assert!((0..4).all(|i| plan.ready(i) == (i != 1)));

    let run = harness.run(&group as &dyn Stage<Host>, &host);
    assert_eq!(run.result.unwrap().marker.map(|m| m.value), Some(marker.value));
    let submissions = host.log.lines();
    assert_eq!(submissions.len(), 1);
    assert!(submissions[0].starts_with("queue CalibratedGroups"));
    assert!(submissions[0].ends_with(&format!("after [{}]", marker.value)));

    for index in 0..4 {
        let fetch = MoeFetch::new(Arc::clone(layer), index);
        let gate = harness.pass_gate(&fetch as &dyn Stage<Host>, &host);
        assert!(gate.contract_breach().is_none());
        if index == 1 {
            assert!(!gate.open && gate.held);
            let (id, arrive) = source.cold.take().unwrap();
            assert_eq!(id, ExpertId { bank: 5, expert: 3 });
            arrive(Arrived::Held(Lease::boxed(0x2000, None, &log)));
        } else {
            assert!(gate.open && !gate.held);
            assert!(!source.cold.is_set());
        }
    }
    assert_eq!(harness.gate_events(), [GateEvent::Released, GateEvent::Released]);

    for index in 0..4 {
        let expert = MoeExpert::new(Arc::clone(layer), index);
        let scalar = index < 2;
        if scalar {
            host = host.answering(Ok(Submitted::marker(marker)));
        }
        let run = harness.run(&expert as &dyn Stage<Host>, &host);
        assert_eq!(run.result.unwrap().marker.is_some(), scalar);
    }
    assert_eq!(host.log.lines().len(), 3);
    <MoeGroup as Stage<Host>>::retired(&group, &host, true);
    let events = log.lines();
    assert_eq!(events.len(), 8);
    for address in [0x1000, 0x2000, 0x3000, 0x4000] {
        let fence = format!("fence {address:#x} behind {}", marker.value);
        let close = format!("close {address:#x}");
        let fence_at = events.iter().position(|event| *event == fence).unwrap();
        let close_at = events.iter().position(|event| *event == close).unwrap();
        assert!(fence_at < close_at);
    }
}

#[test]
fn a_failed_ready_packet_waits_for_every_answer_and_releases_its_claimed_leases_when_retired() {
    let source = Arc::new(PacketSource::new());
    let (group, harness, plan, log, _) = rig_with(source.clone());
    let host = Host::new(plan);
    let fetch_all = MoeFetchAll(Arc::clone(&group.0));
    let mut claimed = fetch_packet(&harness, &fetch_all, &host, &source);
    for (slot, answer) in [
        (0, Some(Arrived::Failed("record lost".to_owned()))),
        (1, Some(Arrived::Held(Lease::boxed(0x2000, None, &log)))),
        (3, Some(Arrived::Cancelled)),
    ] {
        claimed[slot].take().unwrap().1(answer);
        assert!(harness.gate_events().is_empty());
    }
    claimed[2].take().unwrap().1(None);
    assert!(matches!(
        harness.gate_events().as_slice(),
        [GateEvent::Failed(StageError::Fatal(why))] if why.contains("record lost")
    ));
    assert!(host.log.lines().is_empty());
    <MoeGroup as Stage<Host>>::retired(&group, &host, false);
    assert_eq!(log.lines(), ["close 0x2000"]);
}

#[test]
fn mixed_ready_pair_packets_respect_sorted_pair_spans_and_retire_every_lease() {
    let (stage, harness, _, log, marker) = rig();
    let layout = DescriptorLayout::new(16, 4, 3).unwrap();
    let mut routing = Routing::new(layout);
    routing.plan(2, |i| [0, 1, 3, 5, 0, 2, 3, 6][i], |_| 0x3f80).unwrap();
    let plan = Arc::new(BlockPlan::new(layout.max_active()));
    plan.publish(&routing).unwrap();
    let ready = 0b11_1011;
    let groups = pair_runs(&plan, ready).unwrap();
    assert_eq!(
        groups.as_slice(),
        [
            PairRun {
                first: 0,
                rows: 3,
                slots: 0b000011
            },
            PairRun {
                first: 4,
                rows: 4,
                slots: 0b111000
            },
        ]
    );
    let records = array::from_fn(|slot| {
        // SAFETY: Graph fakes inspect addresses without dereferencing them.
        unsafe { DevicePtr::from_raw((slot as u64 + 1) * 0x1000) }
    });
    let packet = pair_records(&plan, &records, groups[1]).unwrap();
    assert_eq!(&packet[..4], &[records[3], records[3], records[4], records[5]]);
    assert!(pair_records(&plan, &records, PairRun { first: 3, ..groups[1] }).is_err());
    for i in 0..6 {
        if ready & (1 << i) != 0 {
            plan.hold(i, Lease::boxed(records[i as usize].get(), None, &log));
        }
    }
    let host = Host::new(plan.clone())
        .picking(&[], 2)
        .answering(Ok(Submitted::marker(marker)));
    assert!(harness.run(&stage as &dyn Stage<Host>, &host).result.is_ok());
    assert!((0..6).all(|i| plan.grouped(i) == (ready & (1 << i) != 0)));
    assert!(!plan.ready(2));
    assert!(host.log.lines()[0].starts_with("queue CalibratedD2Groups"));
    <MoeGroup as Stage<Host>>::retired(&stage, &host, false);
    assert_eq!(log.lines().len(), 10);
    for i in [0, 1, 3, 4, 5] {
        assert_eq!(
            log.lines()
                .iter()
                .filter(|event| **event == format!("close {:#x}", records[i].get()))
                .count(),
            1
        );
    }
}

struct WideSource {
    packets: [Handoff<ReadyPacket>; 2],
    miss: Handoff<(ExpertId, Arrival)>,
}

impl Default for WideSource {
    fn default() -> Self {
        Self {
            packets: array::from_fn(|_| Handoff::empty()),
            miss: Handoff::empty(),
        }
    }
}

impl ExpertSource for WideSource {
    fn fetch(&self, id: ExpertId, scan: bool, _cancel: Arc<AtomicBool>, arrival: Arrival) -> Result<(), String> {
        assert!(scan);
        self.miss.send((id, arrival));
        Ok(())
    }

    fn claim_ready(&self, experts: ReadyPacket, _cancel: Arc<AtomicBool>) {
        let index = usize::from(experts[0].as_ref().unwrap().0.expert != 0);
        self.packets[index].send(experts);
    }
}

#[test]
fn two_ready_packets_publish_once_and_send_cold_experts_through_their_ordinary_gate() {
    let source = Arc::new(WideSource::default());
    let (group, harness, _, log, marker) = rig_with(source.clone());
    let layout = DescriptorLayout::new(32, 8, 2).unwrap();
    let mut routing = Routing::new(layout);
    // Closing slot 0 owns two rows. Slots across the ready request boundary have nonzero pair offsets.
    routing
        .plan(
            2,
            |i| [0, 1, 2, 3, 4, 5, 6, 7, 0, 8, 9, 10, 11, 12, 13, 14][i],
            |_| 0x3f80,
        )
        .unwrap();
    let plan = Arc::new(BlockPlan::new(layout.max_active()));
    plan.publish(&routing).unwrap();
    let host = Host::new(plan.clone())
        .picking(&[], 2)
        .answering(Ok(Submitted::marker(marker)));
    let fetch_all = MoeFetchAll(Arc::clone(&group.0));
    let gate = harness.pass_gate(&fetch_all as &dyn Stage<Host>, &host);
    assert!(!gate.open && gate.held);
    let mut packets = source.packets.each_ref().map(|packet| packet.take().unwrap());
    assert!(packets[1][7].is_none());
    for (packet, slots) in packets.iter_mut().enumerate().rev() {
        for (i, cell) in slots.iter_mut().enumerate().rev() {
            let Some((expert, callback)) = cell.take() else {
                continue;
            };
            let index = packet * 8 + i;
            assert_eq!(expert.expert as usize, index);
            assert!(harness.gate_events().is_empty());
            let lease = (index != 8).then(|| Arrived::Held(Lease::boxed((index as u64 + 1) * 0x1000, None, &log)));
            callback(lease);
        }
    }
    assert_eq!(harness.gate_events(), [GateEvent::Released]);
    assert!(harness.run(&group as &dyn Stage<Host>, &host).result.is_ok());
    assert!(!plan.grouped(8));
    let fetch = MoeFetch::new(Arc::clone(&group.0), 8);
    let gate = harness.pass_gate(&fetch as &dyn Stage<Host>, &host);
    assert!(gate.held && !gate.open);
    let (expert, callback) = source.miss.take().unwrap();
    assert_eq!(expert.expert, 8);
    callback(Arrived::Held(Lease::boxed(0x9000, None, &log)));
    let compute = MoeExpert::new(Arc::clone(&group.0), 8);
    let host = host.answering(Ok(Submitted::marker(marker)));
    assert!(harness.run(&compute as &dyn Stage<Host>, &host).result.is_ok());
    <MoeGroup as Stage<Host>>::retired(&group, &host, false);
    for i in 0..15 {
        let closing = format!("close {:#x}", (i + 1) * 0x1000);
        assert_eq!(log.lines().iter().filter(|e| **e == closing).count(), 1);
    }
}

#[test]
fn an_expert_at_the_last_pair_of_a_packet_moves_both_rows_to_the_next_packet() {
    let layout = DescriptorLayout::new(32, 8, 2).unwrap();
    let mut routing = Routing::new(layout);
    routing
        .plan(
            2,
            |i| [0, 1, 2, 3, 4, 5, 6, 7, 0, 6, 8, 9, 10, 11, 12, 13][i],
            |_| 0x3f80,
        )
        .unwrap();
    let plan = BlockPlan::new(layout.max_active());
    plan.publish(&routing).unwrap();
    assert_eq!(plan.expert_pairs(6), Some((7, 2)));
    let all = (1 << plan.active()) - 1;
    let groups = pair_runs(&plan, all).unwrap();
    assert_eq!(
        groups[0],
        PairRun {
            first: 0,
            rows: 7,
            slots: 0b11_1111
        }
    );
    assert_eq!(groups[1].first, 7);
    assert_eq!(groups[1].slots & (1 << 6), 1 << 6);
    assert_eq!(groups.iter().filter(|packet| packet.slots & (1 << 6) != 0).count(), 1);
    let records = array::from_fn(|slot| {
        // SAFETY: Graph fakes inspect addresses without dereferencing them.
        unsafe { DevicePtr::from_raw((slot as u64 + 1) * 0x1000) }
    });
    let packet = pair_records(&plan, &records, groups[1]).unwrap();
    assert_eq!(&packet[..2], &[records[6], records[6]]);
    let without_loading = pair_runs(&plan, all & !(1 << 6)).unwrap();
    assert!(without_loading.iter().all(|packet| packet.slots & (1 << 6) == 0));
    assert_eq!(without_loading[1].first, 9);
}

#[test]
fn wider_rows_and_ordinary_pairs_use_fallback_while_one_row_remains_eligible() {
    let layout = DescriptorLayout::new(8, 4, 4).unwrap();
    let mut routing = Routing::new(layout);
    let plan = Arc::new(BlockPlan::new(layout.max_active()));
    for (rows, row_exact, expected) in [
        (1, false, true),
        (2, false, false),
        (2, true, true),
        (3, false, false),
        (4, false, false),
    ] {
        routing.plan(rows, |i| (i % 4) as i32, |_| 0x3f80).unwrap();
        plan.publish(&routing).unwrap();
        let host = Host::new(plan.clone()).picking(&[], if row_exact { 2 } else { rows.max(3) as usize });
        assert_eq!(eligible(&host, &plan), expected);
    }
}
