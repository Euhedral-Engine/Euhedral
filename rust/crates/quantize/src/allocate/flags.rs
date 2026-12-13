//! The flags of `allocate`: what each takes, its default and its limit. A value outside its limit is refused here,
//! naming the flag, the value and the limit, before a file is opened or the card is touched.

use std::collections::BTreeMap;
use std::fmt::Display;
use std::path::PathBuf;
use std::str::FromStr;

use euhedral_inference_eval::reference::DEFAULT_ROWS;
use euhedral_inference_quantization::mixed::rco::{self, DEFAULT_STEPS};
use euhedral_inference_quantization::mixed::search::{
    MOST_BANDS, MOST_CANDIDATES, MOST_KNAPSACK_STEPS, MOST_MEMBERS, MOST_WEIGHTS,
};
use euhedral_inference_quantization::mixed::{DEFAULT_BANDS, QuantOption, VERIFY_MAX_ROWS};

/// The most rows in flight at once while scoring: `--score-rows` times `--score-batch`.
const MOST_IN_FLIGHT: usize = 32;
/// The most rows of a scored verification.
const MOST_SCORE_ROWS: usize = 8;
/// The default bound on one wave of host tasks, in seconds: a day.
const DEFAULT_WAVE_SECS: u64 = 24 * 60 * 60;
/// The most a wave may be given, in seconds: a year, so that the deadline stays a time the clock can hold.
const MOST_WAVE_SECS: u64 = 366 * 24 * 60 * 60;
/// The default target context in tokens.
const DEFAULT_CONTEXT: u32 = 32_768;

/// What the command was asked for.
#[derive(Debug, Clone)]
pub(super) struct Flags {
    pub sources: BTreeMap<QuantOption, PathBuf>,
    pub base: QuantOption,
    pub costs: PathBuf,
    pub priors: PathBuf,
    pub references: Vec<PathBuf>,
    pub context: u32,
    pub state: PathBuf,
    pub out: PathBuf,
    pub seed_file: Option<PathBuf>,
    pub import_state: Option<PathBuf>,
    /// Free device bytes to plan against, in MiB; unset reads them from the card.
    pub free_mib: Option<u64>,
    pub workers: Option<u32>,
    pub host_mib: Option<u64>,
    /// Rows of a scored verification.
    pub score_rows: usize,
    /// Chunks scored at once; 0 lets the engine's sequences and the references decide.
    pub score_batch: usize,
    pub batch: usize,
    pub explore: f64,
    pub patience: u32,
    pub random: usize,
    pub bands: usize,
    pub verify_rows: u32,
    /// The most host tasks of the search the lake holds at once; unset takes the lake's workers.
    pub host_sinks: Option<usize>,
    /// The longest, in seconds, the search waits for one wave of host tasks before it gives the run up.
    pub wave_secs: u64,
    pub members: usize,
    pub ridge: f64,
    pub lambdas: Vec<f64>,
    pub budget_fractions: Vec<f64>,
    pub rco: rco::Settings,
    pub knapsack_steps: u32,
    pub max_rounds: u32,
    pub seed: i64,
    pub config: Option<PathBuf>,
    pub library: Option<PathBuf>,
}

fn whole<T: FromStr + PartialOrd + Display + Copy>(flag: &str, value: &str, least: T, most: T) -> Result<T, String> {
    value
        .parse::<T>()
        .ok()
        .filter(|number| (least..=most).contains(number))
        .ok_or_else(|| format!("{flag} {value} is not a whole number from {least} to {most}"))
}

fn real(flag: &str, value: &str, low: f64, high: f64) -> Result<f64, String> {
    value
        .parse::<f64>()
        .ok()
        .filter(|number| number.is_finite() && (low..=high).contains(number))
        .ok_or_else(|| format!("{flag} {value} is not a number from {low} to {high}"))
}

fn reals(flag: &str, value: &str, low: f64, high: f64) -> Result<Vec<f64>, String> {
    let list: Vec<f64> = value
        .split(',')
        .map(|each| {
            each.trim()
                .parse::<f64>()
                .ok()
                .filter(|number| number.is_finite() && (low..=high).contains(number))
        })
        .collect::<Option<_>>()
        .ok_or_else(|| format!("{flag} {value} is not a comma-separated list of numbers from {low} to {high}"))?;
    if list.len() > MOST_WEIGHTS {
        return Err(format!(
            "{flag} {value} has {} values, not from 1 to {MOST_WEIGHTS}",
            list.len()
        ));
    }
    Ok(list)
}

fn concurrent(flag: &str, value: &str) -> Result<(), String> {
    Err(format!(
        "{flag} {value}: concurrent scoring is not yet ported; the search scores one candidate at a time"
    ))
}

/// The flags in `args`. Every value is checked against its limit; a flag the command does not know, a flag with no
/// value, a base without a source and fewer than two sources are refused.
pub(super) fn parse(args: &[String]) -> Result<Flags, String> {
    let mut flags = Flags {
        sources: BTreeMap::new(),
        base: QuantOption::Nvfp4,
        costs: PathBuf::new(),
        priors: PathBuf::new(),
        references: Vec::new(),
        context: DEFAULT_CONTEXT,
        state: PathBuf::new(),
        out: PathBuf::new(),
        seed_file: None,
        import_state: None,
        free_mib: None,
        workers: None,
        host_mib: None,
        score_rows: DEFAULT_ROWS,
        score_batch: 0,
        batch: 8,
        explore: 0.3,
        patience: 3,
        random: 16,
        bands: DEFAULT_BANDS,
        verify_rows: 5,
        host_sinks: None,
        wave_secs: DEFAULT_WAVE_SECS,
        members: 8,
        ridge: 1e-3,
        lambdas: vec![0.0, 0.002, 0.005, 0.01, 0.02],
        budget_fractions: vec![1.0, 0.8],
        rco: rco::Settings::new(DEFAULT_STEPS, 0.1, 8, 4).map_err(|error| error.to_string())?,
        knapsack_steps: 512,
        max_rounds: i32::MAX.unsigned_abs(),
        seed: 1,
        config: None,
        library: None,
    };
    let (mut base, mut rco_steps, mut rco_lr, mut rco_samples, mut rco_restarts) = (None, DEFAULT_STEPS, 0.1, 8, 4);
    let (mut costs, mut priors, mut state, mut out) = (None, None, None, None);
    let mut words = args.iter();
    while let Some(flag) = words.next() {
        let value = words.next().ok_or_else(|| format!("{flag} needs a value"))?;
        let path = || PathBuf::from(value);
        match flag.as_str() {
            "--source" => {
                let (key, artifact) = value
                    .split_once('=')
                    .ok_or_else(|| format!("--source {value} is not OPTION=ARTIFACT"))?;
                let option = QuantOption::of(key).map_err(|error| error.to_string())?;
                if flags.sources.insert(option, PathBuf::from(artifact)).is_some() {
                    return Err(format!("--source {key} is given twice"));
                }
            }
            "--base" => base = Some(QuantOption::of(value).map_err(|error| error.to_string())?),
            "--costs" => costs = Some(path()),
            "--priors" => priors = Some(path()),
            "--reference" => flags.references.push(path()),
            "--context" => flags.context = whole(flag, value, 1, u32::MAX)?,
            "--state" => state = Some(path()),
            "--out" => out = Some(path()),
            "--seed-file" => flags.seed_file = Some(path()),
            "--import-state" => flags.import_state = Some(path()),
            "--free-mib" => flags.free_mib = Some(whole(flag, value, 1, i64::MAX as u64 >> 20)?),
            "--workers" => flags.workers = Some(whole(flag, value, 1, u32::MAX)?),
            "--host-mib" => flags.host_mib = Some(whole(flag, value, 1, i64::MAX as u64 >> 20)?),
            "--score-rows" => flags.score_rows = whole(flag, value, 1, MOST_SCORE_ROWS)?,
            "--score-batch" => flags.score_batch = whole(flag, value, 0, MOST_IN_FLIGHT)?,
            "--batch" => flags.batch = whole(flag, value, 1, MOST_CANDIDATES)?,
            "--explore" => flags.explore = real(flag, value, 0.0, 1.0)?,
            "--patience" => flags.patience = whole(flag, value, 1, u32::MAX)?,
            "--random" => flags.random = whole(flag, value, 0, MOST_CANDIDATES)?,
            "--bands" => flags.bands = whole(flag, value, 1, MOST_BANDS)?,
            "--verify-rows" => flags.verify_rows = whole(flag, value, 2, VERIFY_MAX_ROWS)?,
            "--host-sinks" => flags.host_sinks = Some(whole(flag, value, 1, MOST_CANDIDATES)?),
            "--wave-secs" => flags.wave_secs = whole(flag, value, 1, MOST_WAVE_SECS)?,
            "--members" => flags.members = whole(flag, value, 1, MOST_MEMBERS)?,
            "--ridge" => flags.ridge = real(flag, value, 0.0, f64::MAX)?,
            "--lambdas" => flags.lambdas = reals(flag, value, 0.0, f64::MAX)?,
            "--budget-fractions" => flags.budget_fractions = reals(flag, value, 0.0, 1.0)?,
            "--rco-steps" => rco_steps = whole(flag, value, 1, usize::MAX)?,
            "--rco-lr" => rco_lr = real(flag, value, f64::MIN_POSITIVE, f64::MAX)?,
            "--rco-samples" => rco_samples = whole(flag, value, 1, usize::MAX)?,
            "--rco-restarts" => rco_restarts = whole(flag, value, 1, usize::MAX)?,
            "--knapsack-steps" => flags.knapsack_steps = whole(flag, value, 1, MOST_KNAPSACK_STEPS)?,
            "--max-rounds" => flags.max_rounds = whole(flag, value, 1, i32::MAX.unsigned_abs())?,
            "--seed" => flags.seed = whole(flag, value, i64::MIN, i64::MAX)?,
            "--max-concurrent" if value != "1" => return concurrent(flag, value).map(|()| flags),
            "--max-concurrent" => {}
            "--concurrent-margin-mib" => return concurrent(flag, value).map(|()| flags),
            "--config" => flags.config = Some(path()),
            "--cuda-library" | "--library" => flags.library = Some(path()),
            other => return Err(format!("unknown flag {other}")),
        }
    }
    flags.rco = rco::Settings::new(rco_steps, rco_lr, rco_samples, rco_restarts).map_err(|error| error.to_string())?;
    if flags.budget_fractions.is_empty() {
        return Err("--budget-fractions has no value".to_owned());
    }
    if flags.lambdas.is_empty() {
        return Err("--lambdas has no value".to_owned());
    }
    flags.base = base.ok_or("--base is required")?;
    if !flags.sources.contains_key(&flags.base) {
        return Err(format!("no --source for the base {}", flags.base));
    }
    if flags.sources.len() < 2 {
        return Err("allocate needs at least two --source options to choose between".to_owned());
    }
    if flags.references.is_empty() {
        return Err("--reference is required, once or more".to_owned());
    }
    if flags.score_batch > 0 && flags.score_rows * flags.score_batch > MOST_IN_FLIGHT {
        return Err(format!(
            "--score-rows {} times --score-batch {} is more than the {MOST_IN_FLIGHT} rows that can be in flight",
            flags.score_rows, flags.score_batch
        ));
    }
    flags.costs = costs.ok_or("--costs is required")?;
    flags.priors = priors.ok_or("--priors is required")?;
    flags.state = state.ok_or("--state is required")?;
    flags.out = out.ok_or("--out is required")?;
    Ok(flags)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "a test: a failed unwrap is the failure")]
#[path = "../../tests/unit/allocate/flags.rs"]
mod tests;
