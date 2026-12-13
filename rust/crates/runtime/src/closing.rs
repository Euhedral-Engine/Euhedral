//! The close of a pool over an I/O over dead letters over a lattice: gracefully from the top down, forced from the
//! bottom up.

use std::sync::atomic::{AtomicU16, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use euhedral_data_structures::sync::{Callback, CompletionHook};

/// A layer a [`Closing`] steps through above the lattice, top to bottom.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Layer {
    /// The pool of frames; it ends once every frame it admitted was called.
    Pool,
    /// The I/O the pool's frames submit to.
    Io,
    /// The dead letters, which take the frames the layers above refuse once they have ended.
    DeadLetters,
}

/// The layers, top to bottom.
const LAYERS: [Layer; 3] = [Layer::Pool, Layer::Io, Layer::DeadLetters];

/// The [`Layer`]s a [`Closing`] steps through and the lattice under them.
pub(crate) trait Layers: Send + Sync + 'static {
    /// Asks `layer` to end once it holds nothing.
    fn complete_gracefully(&self, layer: Layer);
    /// Ends `layer` at once, dropping what it holds.
    fn complete(&self, layer: Layer);
    /// Runs `callback` once `layer` has ended; hands it back when the layer's one slot is taken.
    fn on_complete(&self, layer: Layer, callback: Callback) -> Result<(), Callback>;
    /// Starts the lattice's close once its workers have run every frame queued in them, or at `deadline` if they have
    /// not by then, and returns at once.
    fn lattice_close_gracefully(&self, deadline: Instant);
    /// Starts the lattice's close at once, freeing the frames queued in it unrun, and returns at once. It ends the wait
    /// of a [`lattice_close_gracefully`](Self::lattice_close_gracefully) under way.
    fn lattice_close(&self);
}

/// A forced close was asked for.
const FORCED: u16 = 1;
/// The lattice's close was started, by either path.
const LATTICE: u16 = 1 << 1;

/// The bit set once `layer` was asked to end gracefully; the pool's is the graceful close itself.
const fn asked(layer: Layer) -> u16 {
    1 << (2 + 2 * layer as u16)
}

/// The bit set once `layer` reported it has ended.
const fn ended(layer: Layer) -> u16 {
    1 << (3 + 2 * layer as u16)
}

/// The close of a [`Layers`]. Each step runs at most once, whichever path reaches it, and none waits:
/// - [`close_gracefully`](Self::close_gracefully): the pool ends gracefully; on its report the I/O does; on the I/O's
///   report the dead letters do; on theirs the lattice closes once it has run the frames queued in it;
/// - [`force`](Self::force): the lattice closes at once, then the pool, the I/O and the dead letters end at once. It
///   takes over a graceful close under way: the graceful steps not yet started never start, and the lattice's
///   graceful wait ends.
///
/// [`on_complete`](Self::on_complete) fires once the lattice's close has started, by either path; after a graceful
/// start the lattice still runs its queued frames, unless a force cuts it short.
pub(crate) struct Closing<L: Layers> {
    layers: L,
    /// The bits above; each is set once.
    steps: AtomicU16,
    completion: CompletionHook,
    /// The time by which the lattice's graceful wait ends, set by the graceful close.
    deadline: OnceLock<Instant>,
}

impl<L: Layers> Closing<L> {
    /// Takes `layers` and hears each layer's report. Call before anyone else can register on a layer: each has one
    /// slot. Each report's callback holds the closing until it fires, and every close fires them all, so a graceful
    /// close goes on after the last handle is dropped.
    pub(crate) fn attach(layers: L) -> Arc<Self> {
        let closing = Arc::new(Self {
            layers,
            steps: AtomicU16::new(0),
            completion: CompletionHook::new(),
            deadline: OnceLock::new(),
        });
        for layer in LAYERS {
            let reported = Arc::clone(&closing);
            let registered = closing
                .layers
                .on_complete(layer, Box::new(move || reported.ended(layer)));
            debug_assert!(registered.is_ok(), "a new layer has no callback");
        }
        closing
    }

    /// The layers.
    pub(crate) fn layers(&self) -> &L {
        &self.layers
    }

    /// Starts the graceful close, whose lattice step waits for the frames queued in the lattice until `deadline` and
    /// no longer. Returns at once; idempotent, a no-op after [`force`](Self::force). Thread safe.
    pub(crate) fn close_gracefully(&self, deadline: Instant) {
        let before = self.steps.fetch_or(asked(Layer::Pool), Ordering::AcqRel);
        if before & (asked(Layer::Pool) | FORCED) != 0 {
            return;
        }
        self.deadline.set(deadline).ok();
        self.layers.complete_gracefully(Layer::Pool);
        self.advance();
    }

    /// Starts the forced close: the lattice's close at once, also when a graceful one is under way, then each layer's.
    /// Returns at once; idempotent. Thread safe.
    pub(crate) fn force(&self) {
        if !self.mark(FORCED) {
            return;
        }
        let closes = self.mark(LATTICE);
        self.layers.lattice_close();
        for layer in LAYERS {
            self.layers.complete(layer);
        }
        if closes {
            self.completion.fire();
        }
    }

    /// Whether either close was asked for.
    pub(crate) fn started(&self) -> bool {
        self.steps.load(Ordering::Acquire) & (asked(Layer::Pool) | FORCED) != 0
    }

    /// Runs `callback` once the lattice's close has started, at once on the caller if it has; hands it back when a
    /// callback is registered already or another registration is in progress. Thread safe.
    pub(crate) fn on_complete(&self, callback: Callback) -> Result<(), Callback> {
        self.completion.register(callback)
    }

    /// Sets `bit`; whether this call set it.
    fn mark(&self, bit: u16) -> bool {
        self.steps.fetch_or(bit, Ordering::AcqRel) & bit == 0
    }

    fn ended(&self, layer: Layer) {
        self.steps.fetch_or(ended(layer), Ordering::AcqRel);
        self.advance();
    }

    /// Takes the graceful steps the reports so far allow: a layer is asked to end once the layer above was asked and
    /// has ended, and the lattice closes once the last layer was asked and has ended. A forced close stops it.
    fn advance(&self) {
        for pair in LAYERS.windows(2) {
            let &[above, below] = pair else {
                continue;
            };
            let both = asked(above) | ended(above);
            let steps = self.steps.load(Ordering::Acquire);
            if steps & FORCED == 0 && steps & both == both && self.mark(asked(below)) {
                self.layers.complete_gracefully(below);
            }
        }
        let last = asked(Layer::DeadLetters) | ended(Layer::DeadLetters);
        let steps = self.steps.load(Ordering::Acquire);
        if steps & FORCED == 0 && steps & last == last && self.mark(LATTICE) {
            let deadline = self.deadline.get().copied().unwrap_or_else(Instant::now);
            self.layers.lattice_close_gracefully(deadline);
            self.completion.fire();
        }
    }
}

#[cfg(test)]
#[path = "../tests/unit/closing.rs"]
mod tests;
