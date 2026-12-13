use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use euhedral_inference_edrl::WeightFormat;
use euhedral_inference_model::formats::LinearMode;

use super::cost_table::{CostTable, Key, Shape};
use super::error::MixedError;
use super::option::QuantOption;
use super::space::Sources;

/// The most rows of a launch that is a verification, not a prefill chunk: the MTP drafts verify at most this many
/// positions.
pub const VERIFY_MAX_ROWS: u32 = 8;

/// The row counts the command times when none is given: the one-row decode step, the verifications of the drafts,
/// and the prefill chunk the cost table charges a prompt token at.
pub const DEFAULT_ROWS: [u32; 7] = [1, 2, 3, 4, 5, 6, 512];

/// The timed launches of a measurement when none is given.
pub const DEFAULT_REPEATS: u32 = 50;

/// The least payload bytes the copies of an object span when none is given, in MiB: enough that the weights of the
/// next launch are not in the L2 cache.
pub const DEFAULT_ROTATE_MIB: u64 = 256;

/// The mode the engine launches a linear of `rows` rows in: a single row is a decode step, two to
/// [`VERIFY_MAX_ROWS`] rows are a verification (every row computes as a one-row launch does), and more are a prefill
/// chunk. The format picks its route from the rows and this mode, so the route a row count takes here is the route
/// the engine takes for it.
pub fn launch_mode(rows: u32) -> LinearMode {
    LinearMode {
        row_exact: rows > 1 && rows <= VERIFY_MAX_ROWS,
        prefill: rows > VERIFY_MAX_ROWS,
    }
}

/// Refuses a source whose objects are not stored in the format `option` names: the cost of an option is the cost of
/// its own format's launch, so an artifact of another format under its name would time the wrong kernels.
pub fn check_format(option: QuantOption, format: WeightFormat) -> Result<(), MixedError> {
    let wanted = if option == QuantOption::Nvfp4 {
        WeightFormat::Nvfp4
    } else {
        WeightFormat::Trellis
    };
    if format == wanted {
        return Ok(());
    }
    Err(MixedError::invalid(format!(
        "the source of {option} stores {format:?} objects, not {wanted:?}"
    )))
}

/// The device side of a measurement: the launches of one option's linear of one object. A bench holds one object at
/// a time.
pub trait Bench {
    /// Loads `copies` copies of `object` as `option` stores it, replacing the object it held, with room for launches
    /// of up to `max_rows` rows. The copies are numbered from 0.
    fn load(
        &mut self,
        option: QuantOption,
        object: &str,
        shape: Shape,
        copies: usize,
        max_rows: u32,
    ) -> Result<(), MixedError>;

    /// Launches the linear over `rows` rows once for each copy in `order` (indices into the copies, in launch order)
    /// and returns when they ended.
    fn run(&mut self, rows: u32, order: &[usize]) -> Result<(), MixedError>;

    /// As [`Bench::run`], and returns the device time from the first launch's start to the last launch's end.
    fn time(&mut self, rows: u32, order: &[usize]) -> Result<Duration, MixedError>;
}

/// What to measure: the options that have a source, the row counts, the timed launches of each measurement and the
/// least payload bytes the copies of an object span.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    options: BTreeSet<QuantOption>,
    rows: Vec<u32>,
    repeats: u32,
    rotate_bytes: u64,
}

impl Plan {
    /// A plan over `options` and `rows`; `repeats` and `rotate_bytes` as [`Plan`] says. Refuses no option, no row
    /// count, a row count of 0 and no repeats.
    pub fn new(
        options: impl IntoIterator<Item = QuantOption>,
        rows: Vec<u32>,
        repeats: u32,
        rotate_bytes: u64,
    ) -> Result<Plan, MixedError> {
        let options: BTreeSet<QuantOption> = options.into_iter().collect();
        if options.is_empty() {
            return Err(MixedError::invalid("no option to measure"));
        }
        if rows.is_empty() {
            return Err(MixedError::invalid("no row counts"));
        }
        if rows.contains(&0) {
            return Err(MixedError::invalid(format!("a row count of 0 in {rows:?}")));
        }
        if repeats < 1 {
            return Err(MixedError::invalid(format!("repeats must be positive: {repeats}")));
        }
        Ok(Plan {
            options,
            rows,
            repeats,
            rotate_bytes,
        })
    }

    /// The options of the plan, in order.
    pub fn options(&self) -> impl Iterator<Item = QuantOption> + '_ {
        self.options.iter().copied()
    }

    fn max_rows(&self) -> u32 {
        self.rows.iter().copied().max().unwrap_or(1)
    }
}

/// One finished measurement, for the progress the command reports.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Timed {
    pub key: Key,
    pub micros: f64,
}

/// The copies of an object that span `rotate_bytes` of payload, and at least one.
fn copies_for(payload: i64, rotate_bytes: u64) -> Result<usize, MixedError> {
    let payload = u64::try_from(payload)
        .ok()
        .filter(|bytes| *bytes > 0)
        .ok_or_else(|| MixedError::invalid(format!("an object of {payload} bytes cannot be launched")))?;
    usize::try_from(rotate_bytes.div_ceil(payload).max(1)).map_err(|_| MixedError::invalid("too many copies"))
}

/// The objects `measure` loads, in order: the first projection of the base of each distinct shape.
pub fn measured_objects(sources: &dyn Sources) -> Result<Vec<(Shape, &str)>, MixedError> {
    let mut first_of_shape: Vec<(Shape, &str)> = Vec::new();
    for name in sources.projections() {
        let shape = sources.shape(sources.base(), name)?;
        if first_of_shape.iter().all(|(known, _)| *known != shape) {
            first_of_shape.push((shape, name));
        }
    }
    Ok(first_of_shape)
}

/// The time of the launches of one timed run, behind a gate of as many copies as it takes to hide them.
///
/// `attempt(copies)` makes one timed run behind a gate of `copies` and returns the time of the launches, or `None` when
/// the gate had ended before the last launch was queued (the time then holds a host gap and is not a measurement). A
/// run that was not hidden is repeated behind a gate twice as long, up to `max_copies`, which is where it is refused.
/// Refuses a gate of no copies. Returns the time and the length of the gate that hid the launches, which the next run may start from. An attempt's
/// own error ends the loop at once and is returned as it is.
pub fn hide_launches(
    start_copies: usize,
    max_copies: usize,
    mut attempt: impl FnMut(usize) -> Result<Option<Duration>, MixedError>,
) -> Result<(Duration, usize), MixedError> {
    if start_copies == 0 {
        return Err(MixedError::invalid("a gate of 0 copies hides nothing"));
    }
    let mut copies = start_copies;
    loop {
        if let Some(elapsed) = attempt(copies)? {
            return Ok((elapsed, copies));
        }
        if copies >= max_copies {
            return Err(MixedError::invalid(format!(
                "the launches outran a gate of {copies} copies, so their time holds a host gap: use fewer --repeats"
            )));
        }
        copies = copies.saturating_mul(2).min(max_copies);
    }
}

/// Times one launch of each option's linear for every distinct projection shape of `sources`, at each row count of
/// `plan`, on `bench`: the cost table (with no fixed terms) the allocation search reads.
///
/// A shape is measured on the first projection of the base that has it, once for each option, one object at a time.
/// An object is loaded as enough copies to span the plan's rotation bytes. A measurement launches every copy once
/// (the warmup), then times `repeats` launches round-robin over the copies; its cost is the device time over the
/// repeats, the mean of one launch. `report` is told each measurement as it ends. A failing launch ends the run, and
/// no table is made.
pub fn measure(
    sources: &dyn Sources,
    plan: &Plan,
    bench: &mut dyn Bench,
    report: &mut dyn FnMut(&Timed),
) -> Result<CostTable, MixedError> {
    let mut micros = BTreeMap::new();
    for (shape, name) in measured_objects(sources)? {
        for option in QuantOption::ALL
            .into_iter()
            .filter(|option| plan.options.contains(option))
        {
            let copies = copies_for(sources.bytes(option, name)?, plan.rotate_bytes)?;
            bench.load(option, name, shape, copies, plan.max_rows())?;
            let warmup: Vec<usize> = (0..copies).collect();
            let timed: Vec<usize> = (0..plan.repeats as usize).map(|repeat| repeat % copies).collect();
            for &rows in &plan.rows {
                bench.run(rows, &warmup)?;
                let elapsed = bench.time(rows, &timed)?;
                let measured = Timed {
                    key: Key { shape, option, rows },
                    micros: elapsed.as_secs_f64() * 1e6 / f64::from(plan.repeats),
                };
                micros.insert(measured.key, measured.micros);
                report(&measured);
            }
        }
    }
    Ok(CostTable::new(micros, 0.0, BTreeMap::new()))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "a test: a failed unwrap is the failure")]
#[path = "../../tests/unit/mixed/cost.rs"]
mod tests;
