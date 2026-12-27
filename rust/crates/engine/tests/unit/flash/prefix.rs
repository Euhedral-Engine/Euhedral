use super::*;
use euhedral_inference_model::flash::sequence::lines;

fn address(raw: u64) -> DevicePtr {
    // SAFETY: The address is only inspected by host tests.
    unsafe { DevicePtr::from_raw(raw) }
}

#[test]
fn recovery_copies_the_live_history_suffix_and_only_the_first_new_row() {
    let mut ops = OpList::new();
    retain_history(&mut ops, address(0x1000), address(0x2000), address(0x3000), 8, 3);
    assert_eq!(lines(&ops), ["copy p1010,p3000,i32", "copy p2000,p3020,i16"]);
    ops.clear();
    retain_history(&mut ops, address(0x1000), address(0x2000), address(0x3000), 8, 1);
    assert_eq!(lines(&ops), ["copy p2000,p3000,i16"]);
    ops.clear();
    retain_history(&mut ops, address(0x1000), address(0x2000), address(0x3000), 8, 0);
    assert!(ops.is_empty());
}

#[test]
fn a_stale_graph_or_repair_retirement_cannot_settle_a_live_attempt() {
    let graph = Progress::Verifying { id: 11, proposed: 41 };
    assert_eq!(graph.proposed(11), Some(41));
    assert_eq!(graph.proposed(10), None);
    assert!(!graph.repairing(11));

    let repair = Progress::Repairing(11);
    assert_eq!(repair.proposed(11), None);
    assert!(!repair.repairing(10));
    assert!(repair.repairing(11));
}
