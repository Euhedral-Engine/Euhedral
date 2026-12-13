use super::*;
use euhedral_inference_model::workspace_layout::BufferSlot::{
    self, FfnDelta, HiddenState, InputNormalized, MixerDelta, TokenIds,
};

fn access(reads: &[BufferSlot], writes: &[BufferSlot]) -> Access {
    Access {
        reads: reads.to_vec(),
        writes: writes.to_vec(),
        ..Access::default()
    }
}

#[test]
fn a_reader_follows_the_last_writer_and_a_writer_follows_the_readers_since() {
    // 0 writes the hidden state, 1 and 2 read it (unordered), 3 writes it again.
    let nodes = [
        access(&[], &[HiddenState]),
        access(&[HiddenState], &[MixerDelta]),
        access(&[HiddenState], &[FfnDelta]),
        access(&[], &[HiddenState]),
    ];
    let deps = vec![vec![], vec![], vec![], vec![]];
    let edges = with_hazards(&nodes, &deps, 1, 0);
    assert_eq!(edges[0], Vec::<usize>::new());
    assert_eq!(edges[1], vec![0], "a reader after the writer");
    assert_eq!(edges[2], vec![0]);
    assert_eq!(
        edges[3],
        vec![2, 1],
        "a writer after its readers, latest first; the first writer is reached"
    );
}

#[test]
fn an_edge_the_dependencies_imply_is_not_added() {
    // 1 depends on 0 and reads what 0 wrote: the dependency is the edge, nothing is added twice.
    let nodes = [access(&[], &[HiddenState]), access(&[HiddenState], &[InputNormalized])];
    let edges = with_hazards(&nodes, &[vec![], vec![0]], 1, 0);
    assert_eq!(edges[1], vec![0]);
    // 2 writes the hidden state: it must follow 1 (a reader) and 0 (the writer), but 0 is an ancestor of 1.
    let nodes = [
        access(&[], &[HiddenState]),
        access(&[HiddenState], &[InputNormalized]),
        access(&[], &[HiddenState]),
    ];
    let edges = with_hazards(&nodes, &[vec![], vec![0], vec![]], 1, 0);
    assert_eq!(edges[2], vec![1], "the reader implies the writer before it");
}

#[test]
fn the_stages_of_one_scratch_region_take_it_one_after_another() {
    let mut nodes = vec![access(&[], &[]); 4];
    nodes[0].scratch = Some(0);
    nodes[1].scratch = Some(1);
    nodes[2].scratch = Some(0);
    nodes[3].scratch = Some(1);
    let edges = with_hazards(&nodes, &vec![vec![]; 4], 2, 0);
    assert_eq!(edges[2], vec![0], "region 0 in turn");
    assert_eq!(edges[3], vec![1], "region 1 in turn");
    assert_eq!(edges[1], Vec::<usize>::new(), "the regions are independent");
}

#[test]
fn the_input_record_orders_nothing() {
    let nodes = [access(&[], &[TokenIds]), access(&[TokenIds], &[])];
    let edges = with_hazards(&nodes, &[vec![], vec![]], 1, 0);
    assert_eq!(edges[1], Vec::<usize>::new());
}

#[test]
fn a_transfer_follows_the_last_reader_of_its_slot_and_a_reader_its_transfer() {
    let transfer = |slot| Access {
        slot_write: Some(slot),
        ..Access::default()
    };
    let reader = |slot| Access {
        slot_read: Some(slot),
        ..Access::default()
    };
    // Transfers 0 and 1 fill slots 0 and 1, readers 2 and 3 use them, transfers 4 and 5 refill them.
    let nodes = [transfer(0), transfer(1), reader(0), reader(1), transfer(0), transfer(1)];
    let edges = with_hazards(&nodes, &vec![vec![]; 6], 1, 2);
    assert_eq!(edges[0], Vec::<usize>::new());
    assert_eq!(edges[1], Vec::<usize>::new(), "the slots are independent");
    assert_eq!(edges[2], vec![0], "a reader follows its transfer");
    assert_eq!(edges[3], vec![1]);
    assert_eq!(
        edges[4],
        vec![2],
        "a refill follows the reader, which follows the first fill"
    );
    assert_eq!(edges[5], vec![3]);
}
