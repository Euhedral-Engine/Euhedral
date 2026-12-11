use super::*;

/// A lane that is only a timeline: it has an identity and no control side.
#[derive(Debug)]
struct QueryLane {
    id: QueueId,
}

impl QueryLane {
    fn new() -> Self {
        Self { id: QueueId::next() }
    }
}

impl Timeline for QueryLane {
    fn id(&self) -> QueueId {
        self.id
    }

    fn completed(&self) -> u64 {
        0
    }

    fn name(&self) -> &str {
        "query"
    }
}

fn pool(lanes: Vec<Arc<QueryLane>>) -> LanePool<QueryLane> {
    LanePool::typed(lanes).expect("1 to 64 lanes")
}

#[test]
fn a_pool_of_distinct_queues_is_accepted() {
    let lanes = pool(vec![Arc::new(QueryLane::new()), Arc::new(QueryLane::new())]);

    assert_eq!(check_distinct_queues(&lanes), Ok(()));
}

#[test]
fn a_queue_that_holds_two_lanes_is_refused_naming_both_lanes_and_the_queue() {
    let shared = Arc::new(QueryLane::new());
    let lanes = pool(vec![
        Arc::new(QueryLane::new()),
        shared.clone(),
        Arc::new(QueryLane::new()),
        shared.clone(),
    ]);

    let refusal = check_distinct_queues(&lanes).expect_err("lanes 1 and 3 are one queue");

    assert_eq!(
        refusal,
        LaneTableError::DuplicateQueue {
            first: LaneId(1),
            second: LaneId(3),
            queue: shared.id,
        }
    );
    let message = refusal.to_string();
    assert!(message.contains("lanes 1 and 3"), "{message}");
    assert!(message.contains(&shared.id.to_string()), "{message}");
}
