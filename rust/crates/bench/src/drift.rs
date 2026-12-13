//! Long-horizon drift of a candidate numeric route against the all-GPU route:
//! the same forced tokens are decoded twice, and each step compares the second run's final hidden state and logits row
//! with the first's.
//!
//! The first run is kept in memory ([`RowStore`]); the second compares each row with the first's in a frame of the
//! `host` lake (the quantization library's `rows`). Per step: the relative error of the final hidden state (before the final norm), the
//! KL divergence of the first run's distribution from the second's, whether the top-1 token agrees, the first run's
//! logit lead of its top-1 over the second's when they differ, whether both rows are bitwise equal, and each row's negative
//! log likelihood of the forced token the row predicts.

use std::sync::{Arc, OnceLock};

use euhedral_inference_engine::EngineRuntime;
use euhedral_inference_engine::generation::FinishReason;
use euhedral_inference_eval::rows::{self, RowInput, RowTask};
use euhedral_inference_runtime::HostRuntime;

use crate::await_value;
use crate::error::ConfigError;

/// Steps of a window of the hidden-error peak.
pub const WINDOW: usize = 32;
/// Steps before the hidden error is judged for growth: it rises from nothing to its level within about 150 positions.
pub const BURN_IN: usize = 128;
/// A top-1 flip whose lead is at or below this is a near-tie.
pub const NEAR_TIE: f64 = 0.25;
/// Mean KL at or above which a prefix fails.
pub const MAX_MEAN_KL: f64 = 1.0e-2;
/// Share of steps that may flip top-1 with a lead above [`NEAR_TIE`].
pub const MAX_DECIDED_FLIPS: f64 = 0.02;
/// Median peak window hidden error at or above which the candidate fails.
pub const MAX_PEAK: f64 = 0.12;
/// Median late/early hidden error above which the candidate fails.
pub const MAX_GROWTH: f64 = 1.5;

/// The candidate route the second run takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Candidate {
    /// The engine as configured (host-backed layers computed by the CPU): bounded error, not equality.
    HostTier,
    /// The first run's configuration again: the runs must agree bitwise.
    Identical,
    /// The first run on the exact reference kernels, the second on the production kernels, both with the same
    /// settings: bounded error, not equality.
    ExactNumerics,
}

impl Candidate {
    /// The candidate the command line names, or the refusal sentence naming the accepted names.
    pub fn parse(name: &str) -> Result<Candidate, String> {
        match name {
            "host-tier" => Ok(Candidate::HostTier),
            "identical" => Ok(Candidate::Identical),
            "exact-numerics" => Ok(Candidate::ExactNumerics),
            other => Err(format!(
                "--candidate is host-tier, identical or exact-numerics, not {other}"
            )),
        }
    }

    /// Whether `--config` may be given with this candidate: the host-tier candidate needs it, the others refuse it
    /// because they run the second pass on the first pass's settings.
    pub fn check_config(self, config_given: bool) -> Result<(), String> {
        match (self, config_given) {
            (Candidate::HostTier, false) => {
                Err("the host-tier candidate needs --config, the settings that put layers on the host tier".to_string())
            }
            (Candidate::Identical | Candidate::ExactNumerics, true) => Err(format!(
                "--config is only for the host-tier candidate: the {self:?} candidate runs both passes on the same settings"
            )),
            _ => Ok(()),
        }
    }
}

/// The values of one step, in the order a [`Compare`] stores them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepMetrics {
    pub hidden_relative: f64,
    pub kl: f64,
    pub top_agrees: bool,
    pub flip_lead: f64,
    pub bitwise: bool,
    /// The first run's negative log likelihood of the forced token; not a number when the token is outside the row.
    pub nll_first: f64,
    /// The second run's negative log likelihood of the forced token; not a number when the token is outside the row.
    pub nll_second: f64,
}

const METRICS: usize = 7;

impl StepMetrics {
    fn from_values(values: &[f64]) -> StepMetrics {
        StepMetrics {
            hidden_relative: values[0],
            kl: values[1],
            top_agrees: values[2] != 0.0,
            flip_lead: values[3],
            bitwise: values[4] != 0.0,
            nll_first: values[5],
            nll_second: values[6],
        }
    }
}

fn bf16(bytes: &[u8], index: usize) -> f64 {
    f64::from(f32::from_bits(
        u32::from(u16::from_le_bytes([bytes[2 * index], bytes[2 * index + 1]])) << 16,
    ))
}

/// The first maximum of a BF16 row: its index and value.
fn top(row: &[u8]) -> (usize, f64) {
    let (mut best, mut at) = (f64::NEG_INFINITY, 0);
    for index in 0..row.len() / 2 {
        let value = bf16(row, index);
        if value > best {
            (best, at) = (value, index);
        }
    }
    (at, best)
}

/// `log Z` of a BF16 row of maximum `max`.
fn log_z(row: &[u8], max: f64) -> f64 {
    max + (0..row.len() / 2)
        .map(|index| (bf16(row, index) - max).exp())
        .sum::<f64>()
        .ln()
}

/// The negative log likelihood `log Z - logit[token]` of `token` under a BF16 row of maximum `max`; not a number when
/// `token` is not an index of the row.
fn token_nll(row: &[u8], max: f64, token: u32) -> f64 {
    let index = token as usize;
    if index >= row.len() / 2 {
        return f64::NAN;
    }
    log_z(row, max) - bf16(row, index)
}

/// One step's comparison of the first run's rows (`a`, the oracle) with the second's (`b`); `forced` is the token both
/// rows predict, scored by each row's negative log likelihood.
pub fn compare_step(a_logits: &[u8], b_logits: &[u8], a_hidden: &[u8], b_hidden: &[u8], forced: u32) -> StepMetrics {
    let (mut norm, mut difference) = (0.0, 0.0);
    for index in 0..a_hidden.len() / 2 {
        let (x, y) = (bf16(a_hidden, index), bf16(b_hidden, index));
        norm += x * x;
        difference += (x - y) * (x - y);
    }
    let ((top_a, max_a), (top_b, max_b)) = (top(a_logits), top(b_logits));
    let (log_z_a, log_z_b) = (log_z(a_logits, max_a), log_z(b_logits, max_b));
    let mut kl = 0.0;
    for index in 0..a_logits.len() / 2 {
        let log_p = bf16(a_logits, index) - log_z_a;
        kl += log_p.exp() * (log_p - (bf16(b_logits, index) - log_z_b));
    }
    StepMetrics {
        hidden_relative: (difference / norm).sqrt(),
        kl: kl.max(0.0),
        top_agrees: top_a == top_b,
        flip_lead: max_a - bf16(a_logits, top_b),
        bitwise: a_logits == b_logits && a_hidden == b_hidden,
        nll_first: token_nll(a_logits, max_a, forced),
        nll_second: token_nll(b_logits, max_b, forced),
    }
}

/// The rows of the first run, kept for the second to compare with.
#[derive(Debug)]
pub struct RowStore {
    rows: Vec<OnceLock<(Vec<u8>, Vec<u8>)>>,
}

impl RowStore {
    /// A store for a run of `steps` steps.
    pub fn new(steps: usize) -> RowStore {
        RowStore {
            rows: (0..steps).map(|_| OnceLock::new()).collect(),
        }
    }

    /// Whether every step's row arrived.
    pub fn is_complete(&self) -> bool {
        self.rows.iter().all(|row| row.get().is_some())
    }
}

impl RowTask for RowStore {
    fn fields(&self) -> usize {
        0
    }

    fn wants_hidden(&self) -> bool {
        true
    }

    fn compute(&self, input: &RowInput, _out: &mut [f64]) {
        let _ = self.rows[input.step].set((input.logits.clone(), input.hidden.clone()));
    }
}

/// The second run's task: compares each row with the store's.
struct Compare {
    store: Arc<RowStore>,
}

impl RowTask for Compare {
    fn fields(&self) -> usize {
        METRICS
    }

    fn wants_hidden(&self) -> bool {
        true
    }

    fn compute(&self, input: &RowInput, out: &mut [f64]) {
        let Some((logits, hidden)) = self.store.rows[input.step].get() else {
            return;
        };
        let metrics = compare_step(logits, &input.logits, hidden, &input.hidden, input.forced);
        out.copy_from_slice(&[
            metrics.hidden_relative,
            metrics.kl,
            f64::from(u8::from(metrics.top_agrees)),
            metrics.flip_lead,
            f64::from(u8::from(metrics.bitwise)),
            metrics.nll_first,
            metrics.nll_second,
        ]);
    }
}

fn run(
    runtime: &Arc<EngineRuntime>,
    host: &Arc<HostRuntime>,
    prefix: Vec<u32>,
    forced: Vec<u32>,
    task: Arc<dyn RowTask>,
) -> Result<Vec<f64>, ConfigError> {
    let steps = forced.len();
    let (engine, values) = rows::start(runtime, host, prefix, forced, task)?;
    let outcome = await_value(&engine);
    let values = await_value(&values);
    if outcome.reason != FinishReason::Length || outcome.generated != steps {
        return Err(ConfigError::Invalid(format!(
            "the run ended with {:?} after {} of {steps} steps",
            outcome.reason, outcome.generated
        )));
    }
    values.map_err(|why| ConfigError::Invalid(format!("the run failed: {why}")))
}

/// Runs the first sequence on `runtime`, its rows' work running in `host`, keeping its rows in `store` (which holds `forced.len()` steps). Waits for the
/// run: called by the binary's main thread only.
pub fn collect(
    runtime: &Arc<EngineRuntime>,
    host: &Arc<HostRuntime>,
    prefix: Vec<u32>,
    forced: Vec<u32>,
    store: &Arc<RowStore>,
) -> Result<(), ConfigError> {
    run(runtime, host, prefix, forced, Arc::clone(store) as Arc<dyn RowTask>)?;
    if store.is_complete() {
        Ok(())
    } else {
        Err(ConfigError::Invalid(
            "the first run delivered fewer rows than it has steps".to_string(),
        ))
    }
}

/// Runs the second sequence on `runtime`, its rows' work running in `host`, and compares each step with the first's rows in `store`; the metrics of steps
/// `1..` (step 0 is the prefill's row, which both sequences compute alike). Waits for the run: called by the binary's
/// main thread only.
pub fn compare(
    runtime: &Arc<EngineRuntime>,
    host: &Arc<HostRuntime>,
    prefix: Vec<u32>,
    forced: Vec<u32>,
    store: &Arc<RowStore>,
) -> Result<Vec<StepMetrics>, ConfigError> {
    let task = Arc::new(Compare {
        store: Arc::clone(store),
    });
    let values = run(runtime, host, prefix, forced, task)?;
    Ok(values.chunks(METRICS).skip(1).map(StepMetrics::from_values).collect())
}

/// What one starting position came to.
#[derive(Clone, Debug, PartialEq)]
pub struct PrefixSummary {
    pub steps: usize,
    pub mean_kl: f64,
    /// The KL at the 99th percentile of the steps (the smallest step value with 99% of the steps at or below it).
    pub p99_kl: f64,
    pub top_agreements: usize,
    /// Steps whose top-1 flipped with a lead above [`NEAR_TIE`].
    pub decided_flips: usize,
    /// The largest mean hidden error of a window of [`WINDOW`] steps.
    pub peak: f64,
    /// Late over early mean hidden error after the burn-in.
    pub growth: f64,
    pub bitwise: bool,
    /// The mean negative log likelihood of the forced tokens under the first run.
    pub mean_nll_first: f64,
    /// The mean negative log likelihood of the forced tokens under the second run.
    pub mean_nll_second: f64,
    /// The mean over the steps of the second run's NLL minus the first's.
    pub mean_nll_diff: f64,
    /// The standard error of [`Self::mean_nll_diff`]: the sample standard deviation of the per-step differences over
    /// the square root of their number; not a number below two steps.
    pub nll_diff_se: f64,
}

fn average(values: impl Iterator<Item = f64>) -> f64 {
    let (sum, count) = values.fold((0.0, 0usize), |(sum, count), value| (sum + value, count + 1));
    sum / count as f64
}

/// The standard error of the mean of `values`: the sample (n - 1) standard deviation over the square root of n; not a
/// number below two values.
fn standard_error(values: &[f64]) -> f64 {
    let n = values.len();
    if n < 2 {
        return f64::NAN;
    }
    let mean = average(values.iter().copied());
    let variance = values.iter().map(|value| (value - mean) * (value - mean)).sum::<f64>() / (n - 1) as f64;
    (variance / n as f64).sqrt()
}

/// The summary of `metrics`, the steps of one starting position.
pub fn summarize(metrics: &[StepMetrics]) -> PrefixSummary {
    let peak = metrics
        .chunks(WINDOW)
        .map(|window| average(window.iter().map(|step| step.hidden_relative)))
        .fold(0.0f64, |peak, window| {
            if peak.is_nan() || window.is_nan() {
                f64::NAN
            } else {
                peak.max(window)
            }
        });
    let burn_in = BURN_IN.min(metrics.len() / 2);
    let settled = &metrics[burn_in..];
    let half = settled.len() / 2;
    let early = average(settled[..half].iter().map(|step| step.hidden_relative));
    let late = average(settled[half..].iter().map(|step| step.hidden_relative));
    let nll_diffs: Vec<f64> = metrics.iter().map(|step| step.nll_second - step.nll_first).collect();
    PrefixSummary {
        steps: metrics.len(),
        mean_kl: average(metrics.iter().map(|step| step.kl)),
        p99_kl: percentile(&metrics.iter().map(|step| step.kl).collect::<Vec<_>>(), 0.99),
        top_agreements: metrics.iter().filter(|step| step.top_agrees).count(),
        decided_flips: metrics
            .iter()
            .filter(|step| !step.top_agrees && step.flip_lead > NEAR_TIE)
            .count(),
        peak,
        growth: late / (early + 1.0e-4),
        bitwise: metrics.iter().all(|step| step.bitwise),
        mean_nll_first: average(metrics.iter().map(|step| step.nll_first)),
        mean_nll_second: average(metrics.iter().map(|step| step.nll_second)),
        mean_nll_diff: average(nll_diffs.iter().copied()),
        nll_diff_se: standard_error(&nll_diffs),
    }
}

/// Whether `value` is at or above `limit`, or not a number: a run that measured nothing must not pass.
fn exceeds(value: f64, limit: f64) -> bool {
    value.is_nan() || value >= limit
}

/// The smallest of `values` with at least `fraction` of them at or below it; not a number when there are none.
fn percentile(values: &[f64], fraction: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    match sorted.len() {
        0 => f64::NAN,
        n => sorted[((fraction * n as f64).ceil() as usize).clamp(1, n) - 1],
    }
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
    }
}

/// The thresholds `summaries` (one per starting position) breach, as sentences; none means the candidate passes. The
/// hidden-state bounds apply to the median over the starting positions: a wrong kernel raises every position. `Identical`
/// must also agree bitwise at every step; the other candidates are bounded.
pub fn breaches(summaries: &[PrefixSummary], candidate: Candidate) -> Vec<String> {
    let mut breaches = Vec::new();
    for (index, summary) in summaries.iter().enumerate() {
        if exceeds(summary.mean_kl, MAX_MEAN_KL) {
            breaches.push(format!(
                "position {index}: mean KL {:.3e} is at or above {MAX_MEAN_KL:.0e}, or not a number",
                summary.mean_kl
            ));
        }
        if summary.decided_flips as f64 > MAX_DECIDED_FLIPS * summary.steps as f64 {
            breaches.push(format!(
                "position {index}: {} of {} steps flip top-1 with a lead above {NEAR_TIE}, more than {:.0}%",
                summary.decided_flips,
                summary.steps,
                100.0 * MAX_DECIDED_FLIPS
            ));
        }
        if candidate == Candidate::Identical && !summary.bitwise {
            breaches.push(format!(
                "position {index}: the identical candidate differs from the first run"
            ));
        }
        if candidate == Candidate::ExactNumerics && summary.bitwise {
            breaches.push(format!(
                "position {index}: the production run agrees bitwise with the exact run: the switch did not reach the second engine"
            ));
        }
    }
    let peak = median(&summaries.iter().map(|summary| summary.peak).collect::<Vec<_>>());
    let growth = median(&summaries.iter().map(|summary| summary.growth).collect::<Vec<_>>());
    if exceeds(peak, MAX_PEAK) {
        breaches.push(format!(
            "median peak window hidden error {peak:.4} is at or above {MAX_PEAK}"
        ));
    }
    if growth.is_nan() || growth > MAX_GROWTH {
        breaches.push(format!("median hidden error growth {growth:.3} is above {MAX_GROWTH}"));
    }
    breaches
}

/// The report of a drift run: one line per starting position, then the medians.
pub fn report(summaries: &[PrefixSummary], prefixes: &[usize], candidate: Candidate) -> String {
    let mut text = format!("candidate {candidate:?}\n");
    for (summary, prefix) in summaries.iter().zip(prefixes) {
        text += &format!(
            "prefix {prefix}: peak window hidden error {:.4}, late/early {:.3}, mean KL {:.2e}, p99 KL {:.2e}, top-1 {}/{}, decided flips {}, bitwise {}, NLL first {:.4}, NLL second {:.4}, dNLL {:+.4} +- {:.4}\n",
            summary.peak,
            summary.growth,
            summary.mean_kl,
            summary.p99_kl,
            summary.top_agreements,
            summary.steps,
            summary.decided_flips,
            summary.bitwise,
            summary.mean_nll_first,
            summary.mean_nll_second,
            summary.mean_nll_diff,
            summary.nll_diff_se
        );
    }
    text += &format!(
        "median peak {:.4}, median growth {:.3}\n",
        median(&summaries.iter().map(|summary| summary.peak).collect::<Vec<_>>()),
        median(&summaries.iter().map(|summary| summary.growth).collect::<Vec<_>>())
    );
    text
}
