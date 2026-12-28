/// Releases the prior ownership before entering a notification that can run the recipient inline.
pub(super) fn after_release<H, T>(held: H, value: T, notify: impl FnOnce(T)) {
    drop(held);
    notify(value);
}

/// A scratch host trigger may arm once after graph start and flight installation succeed.
#[must_use]
pub(super) struct AcceptedStart(());

impl AcceptedStart {
    pub(super) fn after<T, E>(started: Result<T, E>) -> Result<Self, E> {
        started.map(|_| Self(()))
    }

    pub(super) fn arm(self, trigger: impl FnOnce()) {
        trigger();
    }
}

#[cfg(test)]
#[path = "../../tests/unit/flash/ple/release_handoff.rs"]
mod tests;
