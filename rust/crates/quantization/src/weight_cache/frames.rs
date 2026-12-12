//! Where the cache's loads run.

use std::sync::Arc;

use euhedral_inference_runtime::HostRuntime;

/// A place to run a task as a frame of its own.
///
/// A task that is refused is dropped without running; the owner of what it holds reports that (the cache's loader
/// does, in its `Drop`).
pub trait Frames: Send + Sync {
    fn submit(&self, task: Box<dyn FnOnce() + Send>);
}

/// Tasks as unordered frames of the host runtime.
#[derive(Debug)]
pub struct HostFrames {
    host: Arc<HostRuntime>,
}

impl HostFrames {
    pub fn new(host: Arc<HostRuntime>) -> HostFrames {
        HostFrames { host }
    }
}

impl Frames for HostFrames {
    fn submit(&self, task: Box<dyn FnOnce() + Send>) {
        // A runtime that finished hands the frame back; dropping it drops the task unrun.
        drop(self.host.spawn_unordered(move |ran| {
            if ran {
                task();
            }
        }));
    }
}
