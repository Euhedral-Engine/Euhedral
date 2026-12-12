//! The graphs of the quanta that run as one body: one stage graph for each captured variant, run on every stage lane.
//!
//! A quantum's home is a hash of its id and the time it starts ([`home`](super::home)). The graph is started with that
//! hash, and its compute lanes are exactly the stage lanes, so the quantum's body runs on its home lane and a graph
//! serves every home.

use std::sync::Arc;

use euhedral_graph::{GraphError, LaneId, QuantumOutcome, Stage, StageGraph, StageGraphSpec, StageSpec};

use crate::runtime::{Drains, GraphSeat};

/// What receives a quantum with its outcome once its graph retired it.
pub(super) type Retire<Q> = Arc<dyn Fn(Q, QuantumOutcome) + Send + Sync>;

/// The body graph of each variant, by the variant's index; none for a variant that is not captured.
pub(super) struct BodyGraphs<Q: Send + Sync + 'static> {
    graphs: Vec<Option<Arc<StageGraph<Q>>>>,
}

impl<Q: Send + Sync + 'static> BodyGraphs<Q> {
    /// The graph of each of `bodies` (`None` for a variant that is not captured) on `seat`, running its one stage on any
    /// of the lanes `0..stage_lanes`. `retire` receives each quantum with its outcome.
    pub(super) fn new(
        seat: &GraphSeat,
        stage_lanes: usize,
        bodies: Vec<Option<Arc<dyn Stage<Q>>>>,
        retire: &Retire<Q>,
    ) -> Result<Self, GraphError> {
        let lanes: Vec<LaneId> = (0..stage_lanes).map(|lane| LaneId(lane as u16)).collect();
        let mut graphs = Vec::with_capacity(bodies.len());
        for body in bodies {
            let Some(body) = body else {
                graphs.push(None);
                continue;
            };
            let mut spec = StageGraphSpec::new();
            spec.stage(StageSpec {
                name: "graph",
                lanes: lanes.clone(),
            });
            seat.fit(&mut spec, 0..stage_lanes);
            let again = Arc::clone(retire);
            graphs.push(Some(StageGraph::new(
                spec,
                vec![body],
                seat.runtime.clone(),
                &seat.lattice,
                seat.partitions,
                move |quantum, outcome| again(quantum, outcome),
            )?));
        }
        Ok(Self { graphs })
    }

    /// Whether no variant has a body.
    pub(super) fn is_empty(&self) -> bool {
        self.graphs.iter().all(Option::is_none)
    }

    /// The graph of the variant at `index`, if it has a body. Start a quantum on it with the hash of the quantum's home
    /// ([`home::hash_of`](super::home::hash_of)): the graph's compute lanes are the stage lanes, so the hash picks the lane
    /// [`home::lane_of_hash`](super::home::lane_of_hash) does.
    pub(super) fn get(&self, index: usize) -> Option<&Arc<StageGraph<Q>>> {
        self.graphs.get(index)?.as_ref()
    }

    /// The graphs, to be drained by the teardown.
    pub(super) fn layers(&self) -> impl Iterator<Item = Arc<dyn Drains>> + '_ {
        self.graphs
            .iter()
            .flatten()
            .map(|graph| Arc::clone(graph) as Arc<dyn Drains>)
    }
}

#[cfg(test)]
#[path = "../../tests/unit/quantum/variants.rs"]
mod tests;
