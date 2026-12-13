//! Applies `stop` strings to decoded text before it reaches the client.

use std::mem::take;

/// Text that could still become a stop string is held back, so a match spanning chunks is never partially emitted.
/// After a match, the stop string and everything after it are discarded.
#[derive(Debug)]
pub struct StopSequenceFilter {
    stops: Vec<String>,
    pending: String,
    matched: bool,
    matched_stop: Option<String>,
}

impl StopSequenceFilter {
    pub fn new(stops: &[String]) -> Self {
        Self {
            stops: stops.to_vec(),
            pending: String::new(),
            matched: false,
            matched_stop: None,
        }
    }

    /// Returns the text that is now safe to emit; empty when all of it may still begin a stop string.
    pub fn accept(&mut self, chunk: &str) -> String {
        if self.matched {
            return String::new();
        }
        if self.stops.is_empty() {
            return chunk.to_string();
        }
        self.pending.push_str(chunk);
        match self.earliest_match() {
            Some((position, stop)) => {
                // A stop that starts at or before this one and could still complete would win over it.
                if self.hold_start().is_some_and(|start| start <= position) {
                    return self.release_before_hold();
                }
                self.settle(position, stop)
            }
            None => self.release_before_hold(),
        }
    }

    /// Releases held-back text at the natural end of generation; a complete stop still waiting for a longer one to
    /// finish is decided now, as nothing more can arrive.
    pub fn finish(&mut self) -> String {
        match self.earliest_match() {
            Some((position, stop)) => self.settle(position, stop),
            None => take(&mut self.pending),
        }
    }

    pub fn matched(&self) -> bool {
        self.matched
    }

    /// The stop string that matched: of those matching at the earliest position, the longest, if any.
    pub fn matched_stop(&self) -> Option<&str> {
        self.matched_stop.as_deref()
    }

    fn settle(&mut self, position: usize, stop: usize) -> String {
        self.matched_stop = Some(self.stops[stop].clone());
        self.matched = true;
        let emitted = self.pending[..position].to_string();
        self.pending.clear();
        emitted
    }

    /// Emits the text before the earliest point where a stop could still begin; the rest stays held.
    fn release_before_hold(&mut self) -> String {
        let safe = self.hold_start().unwrap_or(self.pending.len());
        self.pending.drain(..safe).collect()
    }

    /// The earliest complete stop in the pending text: its position and index; the longest at that position.
    fn earliest_match(&self) -> Option<(usize, usize)> {
        let mut best: Option<(usize, usize)> = None;
        for (index, stop) in self.stops.iter().enumerate() {
            let Some(position) = self.pending.find(stop.as_str()) else {
                continue;
            };
            let better = match best {
                None => true,
                Some((at, held)) => position < at || (position == at && stop.len() > self.stops[held].len()),
            };
            if better {
                best = Some((position, index));
            }
        }
        best
    }

    /// The start of the earliest suffix of the pending text that is a proper prefix of some stop string. It is
    /// shorter than the longest stop, so the hold never exceeds that.
    fn hold_start(&self) -> Option<usize> {
        self.pending.char_indices().map(|(start, _)| start).find(|&start| {
            let suffix = &self.pending[start..];
            self.stops
                .iter()
                .any(|stop| stop.len() > suffix.len() && stop.starts_with(suffix))
        })
    }
}

#[cfg(test)]
#[path = "../../tests/unit/pipeline/stop_sequence_filter.rs"]
mod tests;
