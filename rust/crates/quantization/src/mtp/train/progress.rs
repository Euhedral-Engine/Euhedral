//! Where a run is, and what each outcome of the device does to it: the sequence order, the trained lineages waiting for
//! an update, the held-out evaluation's tallies, the best evaluation so far, and the header of the saved state. Nothing
//! here touches a device or a file: the run's frames feed it what the device returned and do what it decides.

use std::fmt::Write;
use std::mem::take;
use std::str::FromStr;

use thiserror::Error;

use super::settings::{MOST_DEPTHS, Settings, rates, shuffled};
use crate::resume::Header;

const DEPTH_SLOTS: usize = MOST_DEPTHS as usize;
/// The rows a draft is checked against that mean "no target": a prompt token or a position past the sequence.
pub const NO_TARGET: i32 = -1;
/// The checked row of an answer token that is outside the draft head: a draft of it is rejected.
pub const OUTSIDE_HEAD: i32 = -2;
/// How often a training report is made, in updates.
const REPORT_EVERY: u32 = 10;

/// The headers' keys. The identity has one key per part, so that a refusal can name which part differs.
const CORPUS: &str = "identity.corpus";
const MODEL: &str = "identity.model";
const ARTIFACT: &str = "identity.artifact";
const SETTINGS: &str = "identity.settings";
const IDENTITY_KEYS: [&str; 4] = [CORPUS, MODEL, ARTIFACT, SETTINGS];
const EPOCH: &str = "epoch";
const CURSOR: &str = "cursor";
const STEP: &str = "step";
const BEST: &str = "best";
/// The header key of the step the best parameters that the state knows were found at. A state without it knows of no
/// best file newer than itself.
const BEST_STEP: &str = "best.step";
const PENDING: &str = "pending";
/// The header key of the best parameters' accepted drafts.
const ACCEPTED: &str = "accepted";

/// Why a saved state is refused.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum StateError {
    /// The state is the run's own but a field is missing or does not parse.
    #[error("the saved state has no valid {0}")]
    Field(&'static str),
    /// The file is there but holds no run's header: it was cut short, or it is not a state.
    #[error("the saved state has no header of a run: it is torn or not a state; --fresh starts over")]
    Torn,
    /// The state is another run's: the parts of the identity that differ are named.
    #[error("the saved state is of another run: its {} differ; --fresh starts over", .differs.join(", "))]
    Foreign { differs: Vec<&'static str> },
    /// The best parameters of a run are there but its state is not.
    #[error("best.bin is there but no saved state to continue from; --fresh starts over")]
    Leftover,
    /// The state is further on than the run can be.
    #[error("the saved state is at epoch {epoch} cursor {cursor}, past the {epochs} epochs of {sequences} sequences")]
    Past {
        epoch: u32,
        cursor: usize,
        epochs: u32,
        sequences: usize,
    },
}

/// What a run is: the content of its corpus, of the model's starting parameters and of the artifact, and the settings
/// that shape its state. A saved state continues only a run of the same identity; where the files lie does not matter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Identity {
    /// A digest of the corpus's content.
    pub corpus: String,
    /// A digest of the drafter's starting parameters.
    pub model: String,
    /// A digest of the artifact's draft head and embedding.
    pub artifact: String,
    settings: String,
}

impl Identity {
    /// The identity of a run over `sequences` sequences of the corpus, with the digests of its inputs.
    pub fn new(corpus: String, model: String, artifact: String, settings: &Settings, sequences: usize) -> Identity {
        Identity {
            corpus,
            model,
            artifact,
            settings: format!(
                "sequences={sequences} depths={} rows={} keys={} tokens={} epochs={} rates={}/{} warmup={} holdout={}",
                settings.depths,
                settings.rows,
                settings.keys,
                settings.tokens,
                settings.epochs,
                settings.projection_rate,
                settings.norm_rate,
                settings.warmup,
                settings.holdout,
            ),
        }
    }

    fn parts(&self) -> [(&'static str, &str); 4] {
        [
            (CORPUS, &self.corpus),
            (MODEL, &self.model),
            (ARTIFACT, &self.artifact),
            (SETTINGS, &self.settings),
        ]
    }

    fn write(&self, header: &mut Header) {
        for (key, value) in self.parts() {
            header.set(key, value);
        }
    }

    /// The names of the parts that `header` does not hold the same as this identity; none when it is this run's.
    fn differing(&self, header: &Header) -> Vec<&'static str> {
        self.parts()
            .into_iter()
            .filter(|(key, value)| header.get(key) != Some(*value))
            .map(|(key, _)| key.strip_prefix("identity.").unwrap_or(key))
            .collect()
    }
}

/// What the run does next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Next {
    /// Train on this sequence of the corpus.
    Sequence(usize),
    /// The last epoch is done: the final evaluation.
    Final,
}

/// The device's answer for one training window.
#[derive(Debug)]
pub struct Trained<'a> {
    /// Whether the window had labels, and so was trained.
    pub labelled: bool,
    /// The lineages of the window.
    pub count: usize,
    /// What each draft is checked against, depth-major `[depths][count]`.
    pub checked: &'a [i32],
    /// The draft head's argmax of each draft, laid out as `checked`.
    pub predicted: &'a [i32],
    /// The window's summed loss of each depth.
    pub losses: &'a [f64],
}

/// An optimiser step the run owes the device.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Update {
    /// The step, from 1.
    pub step: u32,
    pub projection_rate: f32,
    pub norm_rate: f32,
}

/// The training statistics since the last report.
#[derive(Clone, Debug, Default)]
struct Tally {
    loss: [f64; DEPTH_SLOTS],
    correct: [u64; DEPTH_SLOTS],
    count: [u64; DEPTH_SLOTS],
}

/// `best.bin` as the start found it.
#[derive(Clone, Copy, Debug)]
pub enum Best<'a> {
    /// There is no file.
    Missing,
    /// The file is there but holds no readable header.
    Unread,
    /// The file's header.
    Header(&'a Header),
}

/// The saved state's file as the start found it.
#[derive(Clone, Copy, Debug)]
pub enum Found<'a> {
    /// There is no file.
    Missing,
    /// The file's header: empty when the file is shorter than a header.
    Header(&'a Header),
}

/// How a run continues from a saved state.
#[derive(Debug)]
pub enum Resume {
    /// There is no state of this run: start from the checkpoint.
    Fresh,
    /// Continue from the state.
    Continue(Progress),
    /// The state is of a run that finished: there is nothing to train.
    Complete(Progress),
}

/// The run's progress.
#[derive(Clone, Debug)]
pub struct Progress {
    settings: Settings,
    training: Vec<usize>,
    expected: u64,
    order: Vec<usize>,
    epoch: u32,
    cursor: usize,
    step: u32,
    /// Trained lineages waiting for an update.
    pending: u32,
    best: f64,
    /// The step the best parameters were found at.
    best_step: u32,
    evaluation_due: bool,
    tally: Tally,
}

impl Progress {
    /// A run at its start over `training` (indices of the corpus's sequences), whose epochs are `expected` updates long.
    pub fn new(settings: Settings, training: Vec<usize>, expected: u64) -> Progress {
        let order = shuffled(&training, 0);
        Progress {
            settings,
            training,
            expected,
            order,
            epoch: 0,
            cursor: 0,
            step: 0,
            pending: 0,
            best: -1.0,
            best_step: 0,
            evaluation_due: false,
            tally: Tally::default(),
        }
    }

    pub fn step(&self) -> u32 {
        self.step
    }

    pub fn epoch(&self) -> u32 {
        self.epoch
    }

    pub fn best(&self) -> f64 {
        self.best
    }

    /// The training sequences of the epoch, with the cursor: how far through it the run is.
    pub fn position(&self) -> (usize, usize) {
        (self.cursor, self.order.len())
    }

    /// What follows: the next sequence of the epoch, the first of the next one (reshuffled), or, once the last epoch
    /// ends, the final evaluation.
    pub fn advance(&mut self) -> Next {
        if self.cursor >= self.order.len() {
            self.epoch += 1;
            self.cursor = 0;
            if self.epoch >= self.settings.epochs {
                return Next::Final;
            }
            self.order = shuffled(&self.training, self.epoch);
        }
        let sequence = self.order[self.cursor];
        self.cursor += 1;
        Next::Sequence(sequence)
    }

    /// Takes in a trained window. Returns the update the run owes once `tokens` lineages are waiting; the run applies it
    /// before its next window.
    pub fn trained(&mut self, window: &Trained<'_>) -> Option<Update> {
        if window.labelled {
            self.tally(window);
            let first = window.checked.get(..window.count).unwrap_or_default();
            self.pending += first.iter().filter(|&&row| row != NO_TARGET).count() as u32;
        }
        if self.pending < self.settings.tokens {
            return None;
        }
        self.step += 1;
        self.pending = 0;
        if self.settings.evaluate_every > 0 && self.step.is_multiple_of(self.settings.evaluate_every) {
            self.evaluation_due = true;
        }
        let (projection_rate, norm_rate) = rates(&self.settings, self.step, self.expected);
        Some(Update {
            step: self.step,
            projection_rate,
            norm_rate,
        })
    }

    fn tally(&mut self, window: &Trained<'_>) {
        let count = window.count;
        for k in 0..self.settings.depths as usize {
            self.tally.loss[k] += window.losses.get(k).copied().unwrap_or(0.0);
            let (checked, predicted) = (
                window.checked.get(k * count..(k + 1) * count).unwrap_or_default(),
                window.predicted.get(k * count..(k + 1) * count).unwrap_or_default(),
            );
            for (&row, &draft) in checked.iter().zip(predicted) {
                if row < 0 {
                    continue;
                }
                self.tally.count[k] += 1;
                self.tally.correct[k] += u64::from(draft == row);
            }
        }
    }

    /// The training report of an update, every tenth (and then the statistics start again).
    pub fn report(&mut self, update: &Update) -> Option<String> {
        if !update.step.is_multiple_of(REPORT_EVERY) {
            return None;
        }
        let mut line = format!(
            "step {} (epoch {}, {}/{}):",
            update.step,
            self.epoch,
            self.cursor,
            self.order.len()
        );
        for k in 0..self.settings.depths as usize {
            let count = self.tally.count[k].max(1) as f64;
            let _ = write!(
                line,
                " d{} loss {:.3} top-1 {:.3}",
                k + 1,
                self.tally.loss[k] / count,
                self.tally.correct[k] as f64 / count
            );
        }
        self.tally = Tally::default();
        Some(line)
    }

    /// Whether a sequence has just ended with an evaluation due; the due flag is cleared.
    pub fn take_evaluation_due(&mut self) -> bool {
        take(&mut self.evaluation_due)
    }

    /// Takes in a finished evaluation. `initial` is the one before training, `last` the one after the final epoch.
    pub fn evaluated(&mut self, evaluation: &Evaluation, initial: bool, last: bool) -> Verdict {
        let mean = evaluation.mean();
        let improved = mean > self.best;
        if improved {
            self.best = mean;
            self.best_step = self.step;
        }
        let name = if initial {
            "before training".to_owned()
        } else {
            format!("step {}", self.step)
        };
        Verdict {
            mean,
            improved,
            save_state: !initial,
            finished: last,
            line: format!("{name}: {}", evaluation.line(mean)),
        }
    }

    /// The header of the state: the identity of the run and where it is.
    pub fn header(&self, identity: &Identity) -> Header {
        let mut header = Header::new();
        identity.write(&mut header);
        header.set(EPOCH, self.epoch.to_string());
        header.set(CURSOR, self.cursor.to_string());
        header.set(STEP, self.step.to_string());
        header.set(BEST, self.best.to_string());
        header.set(BEST_STEP, self.best_step.to_string());
        header.set(PENDING, self.pending.to_string());
        header
    }

    /// The header of the best parameters: the step they were found at and their accepted drafts per lineage.
    pub fn best_header(&self, identity: &Identity) -> Header {
        let mut header = Header::new();
        identity.write(&mut header);
        header.set(STEP, self.step.to_string());
        header.set(ACCEPTED, self.best.to_string());
        header
    }

    /// What the saved state `found` means for a run of `settings` over `training`, whose identity is `identity`.
    ///
    /// `best_file` is what the start found of `best.bin`. The best parameters are sealed before the state,
    /// so a stop between the two leaves `best.bin` ahead of the state. When the state records the step of the best it
    /// knows and its header is this run's own and found at a later step with a better accepted value, that value is the
    /// best to beat: a replay of the steps in between, which need not come out the same, must not replace parameters
    /// that were better. A best file of another run or without a readable step is not used, and a state without the
    /// record knows of no newer best: it continues as it always did.
    ///
    /// Nothing that a run has saved is ever started over by accident: a state of another run, a torn one, or best
    /// parameters without a state refuse and say what differs. Only `fresh`, which the caller sets when the user asked
    /// to start over, takes the checkpoint again.
    pub fn resume(
        settings: Settings,
        training: Vec<usize>,
        expected: u64,
        identity: &Identity,
        found: Found<'_>,
        best_file: Best<'_>,
        fresh: bool,
    ) -> Result<Resume, StateError> {
        if fresh {
            return Ok(Resume::Fresh);
        }
        let header = match found {
            Found::Missing if !matches!(best_file, Best::Missing) => return Err(StateError::Leftover),
            Found::Missing => return Ok(Resume::Fresh),
            Found::Header(header) => header,
        };
        let differs = identity.differing(header);
        if differs.len() == IDENTITY_KEYS.len() {
            return Err(StateError::Torn);
        }
        if !differs.is_empty() {
            return Err(StateError::Foreign { differs });
        }
        fn field<T: FromStr>(header: &Header, key: &'static str) -> Result<T, StateError> {
            header
                .get(key)
                .and_then(|text| text.parse().ok())
                .ok_or(StateError::Field(key))
        }
        let (epoch, cursor, step): (u32, usize, u32) =
            (field(header, EPOCH)?, field(header, CURSOR)?, field(header, STEP)?);
        let (best, pending): (f64, u32) = (field(header, BEST)?, field(header, PENDING)?);
        if !best.is_finite() {
            return Err(StateError::Field(BEST));
        }
        let mut progress = Progress::new(settings, training, expected);
        let sequences = progress.training.len();
        let finished = epoch == settings.epochs && cursor == 0;
        if epoch > settings.epochs || cursor > sequences || (epoch == settings.epochs && !finished) {
            return Err(StateError::Past {
                epoch,
                cursor,
                epochs: settings.epochs,
                sequences,
            });
        }
        progress.epoch = epoch;
        progress.cursor = cursor;
        progress.step = step;
        progress.best = best;
        progress.pending = pending;
        let file = match best_file {
            Best::Header(file) => Some(file),
            Best::Missing | Best::Unread => None,
        };
        if let Ok(known) = field::<u32>(header, BEST_STEP) {
            progress.best_step = known;
            if let Some((step, accepted)) = file.and_then(|file| newer_best(identity, file, known, best)) {
                progress.best = accepted;
                progress.best_step = step;
            }
        }
        if !finished {
            progress.order = shuffled(&progress.training, epoch);
        }
        Ok(if finished {
            Resume::Complete(progress)
        } else {
            Resume::Continue(progress)
        })
    }
}

/// The step and accepted value of the best parameters `file` holds, when they are this run's own, found after step
/// `known` (the one a state knows) and strictly better than `best`.
fn newer_best(identity: &Identity, file: &Header, known: u32, best: f64) -> Option<(u32, f64)> {
    if !identity.differing(file).is_empty() {
        return None;
    }
    let step: u32 = file.get(STEP)?.parse().ok()?;
    let accepted: f64 = file.get(ACCEPTED)?.parse().ok()?;
    (step > known && accepted.is_finite() && accepted > best).then_some((step, accepted))
}

/// What an evaluation decided.
#[derive(Clone, Debug, PartialEq)]
pub struct Verdict {
    /// The accepted drafts per lineage.
    pub mean: f64,
    /// Whether it is the best so far: the parameters are saved as the best.
    pub improved: bool,
    /// Whether the state is saved (every evaluation after training began).
    pub save_state: bool,
    /// Whether the run ends here.
    pub finished: bool,
    /// What to tell.
    pub line: String,
}

/// The tallies of an evaluation over the held-out sequences: of the lineages whose every draft has a target, how many
/// leading drafts the base model's own tokens confirm.
#[derive(Clone, Debug)]
pub struct Evaluation {
    depths: usize,
    lineages: u64,
    accepted: [u64; DEPTH_SLOTS + 1],
    reached: [u64; DEPTH_SLOTS],
    kind_lineages: [u64; 2],
    kind_accepted: [u64; 2],
}

impl Evaluation {
    pub fn new(depths: u32) -> Evaluation {
        Evaluation {
            depths: depths as usize,
            lineages: 0,
            accepted: [0; DEPTH_SLOTS + 1],
            reached: [0; DEPTH_SLOTS],
            kind_lineages: [0; 2],
            kind_accepted: [0; 2],
        }
    }

    /// Takes in a window of a sequence (`sampled` or greedy) whose drafts were checked against `checked` and drafted
    /// `predicted`, both depth-major `[depths][count]`.
    pub fn add(&mut self, sampled: bool, count: usize, checked: &[i32], predicted: &[i32]) {
        let at = |k: usize, r: usize| {
            (
                checked.get(k * count + r).copied(),
                predicted.get(k * count + r).copied(),
            )
        };
        for r in 0..count {
            let complete = (0..self.depths).all(|k| at(k, r).0.is_some_and(|row| row != NO_TARGET));
            if !complete {
                continue;
            }
            self.lineages += 1;
            let mut run = 0;
            while run < self.depths {
                let (row, draft) = at(run, r);
                match row {
                    Some(row) if row >= 0 && Some(row) == draft => run += 1,
                    _ => break,
                }
            }
            self.accepted[run] += 1;
            for reached in &mut self.reached[..run] {
                *reached += 1;
            }
            self.kind_lineages[usize::from(sampled)] += 1;
            self.kind_accepted[usize::from(sampled)] += run as u64;
        }
    }

    /// The lineages counted.
    pub fn lineages(&self) -> u64 {
        self.lineages
    }

    /// The accepted drafts per lineage.
    pub fn mean(&self) -> f64 {
        let sum: f64 = (0..=self.depths)
            .map(|run| run as f64 * self.accepted[run] as f64)
            .sum();
        sum / self.lineages.max(1) as f64
    }

    fn line(&self, mean: f64) -> String {
        let mut line = format!(
            "held-out accepted drafts {mean:.4} per lineage ({} lineages), conditional",
            self.lineages
        );
        for k in 0..self.depths {
            let before = if k == 0 { self.lineages } else { self.reached[k - 1] };
            let _ = write!(line, " d{} {:.3}", k + 1, self.reached[k] as f64 / before.max(1) as f64);
        }
        let rate = |kind: usize| self.kind_accepted[kind] as f64 / self.kind_lineages[kind].max(1) as f64;
        let _ = write!(
            line,
            "; greedy {:.4} ({}), sampled {:.4} ({})",
            rate(0),
            self.kind_lineages[0],
            rate(1),
            self.kind_lineages[1]
        );
        line
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/mtp/train/progress.rs"]
mod tests;
