//! The `train-drafter` command: trains the MTP drafter from the corpus `generate` writes, from the base checkpoint, with
//! the draft head and the token embedding of the artifact. The output is `best.bin` (the best held-out parameters) and
//! `resume.bin` (the state a stopped run continues from) in `--out`.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use euhedral_inference_quantization::mtp::train::settings::Settings as Training;
use euhedral_inference_quantization::mtp::train::wait::STALL;
use euhedral_inference_quantization::mtp::train::{Host, Log, Options, train};
use euhedral_inference_settings::{Settings, load_for_tool, process_env};

use crate::flags_common::default_library;
use crate::rig::Rig;
use crate::{EXIT_OK, EXIT_RUN_FAILED, EXIT_USAGE, Outcome};

/// What the command line accepts, for the message that refuses another option.
const OPTIONS: &str = "--corpus, --model, --artifact, --out, --cuda-libraries, --depths, --rows, --keys, --tokens, \
--epochs, --projection-rate, --norm-rate, --warmup, --holdout, --evaluate-every, --limit, --stop-after-saves, \
--library, --fresh, --poison-memory, --fail-in-save, --stall-seconds";

/// The flags of the command.
#[derive(Debug, PartialEq)]
struct Flags {
    corpus: PathBuf,
    model: PathBuf,
    artifact: PathBuf,
    out: PathBuf,
    math: PathBuf,
    library: Option<PathBuf>,
    settings: Training,
    stop_after_saves: u32,
    fresh: bool,
    poison: Option<u8>,
    fail_in_save: u32,
    stall: Duration,
}

/// What `--poison-memory` fills unwritten memory with: a NaN in every float format.
const POISON: u8 = 0xff;

fn flags(args: &[String]) -> Result<Flags, String> {
    let (mut corpus, mut model, mut artifact, mut out, mut math, mut library) = (None, None, None, None, None, None);
    let (mut settings, mut stop_after_saves) = (Training::default(), 0);
    let (mut fresh, mut poison, mut fail_in_save, mut stall) = (false, None, 0, STALL);
    let mut rest = args.iter();
    while let Some(arg) = rest.next() {
        // The flags that take no value.
        match arg.as_str() {
            "--fresh" => {
                fresh = true;
                continue;
            }
            "--poison-memory" => {
                poison = Some(POISON);
                continue;
            }
            _ => {}
        }
        let value = rest.next().ok_or_else(|| format!("{arg} needs a value"))?;
        let whole = || {
            value
                .parse::<u32>()
                .map_err(|_| format!("{arg} needs a whole number, not {value:?}"))
        };
        let real = || {
            value
                .parse::<f32>()
                .map_err(|_| format!("{arg} needs a number, not {value:?}"))
        };
        match arg.as_str() {
            "--corpus" => corpus = Some(PathBuf::from(value)),
            "--model" => model = Some(PathBuf::from(value)),
            "--artifact" => artifact = Some(PathBuf::from(value)),
            "--out" => out = Some(PathBuf::from(value)),
            "--cuda-libraries" => math = Some(PathBuf::from(value)),
            "--library" => library = Some(PathBuf::from(value)),
            "--depths" => settings.depths = whole()?,
            "--rows" => settings.rows = whole()?,
            "--keys" => settings.keys = whole()?,
            "--tokens" => settings.tokens = whole()?,
            "--epochs" => settings.epochs = whole()?,
            "--projection-rate" => settings.projection_rate = real()?,
            "--norm-rate" => settings.norm_rate = real()?,
            "--warmup" => settings.warmup = whole()?,
            "--holdout" => {
                settings.holdout = value
                    .parse()
                    .map_err(|_| format!("{arg} needs a whole number, not {value:?}"))?;
            }
            "--evaluate-every" => settings.evaluate_every = whole()?,
            "--limit" => {
                settings.limit = value
                    .parse()
                    .map_err(|_| format!("{arg} needs a whole number, not {value:?}"))?;
            }
            "--stop-after-saves" => stop_after_saves = whole()?,
            "--fail-in-save" => fail_in_save = whole()?,
            "--stall-seconds" => {
                stall = match whole()? {
                    0 => return Err(format!("{arg} needs at least 1 second")),
                    seconds => Duration::from_secs(u64::from(seconds)),
                };
            }
            other => {
                return Err(format!(
                    "unknown train-drafter option {other}; the options are {OPTIONS}"
                ));
            }
        }
    }
    let (Some(corpus), Some(model), Some(artifact), Some(out), Some(math)) = (corpus, model, artifact, out, math)
    else {
        return Err("train-drafter needs --corpus, --model, --artifact, --out and --cuda-libraries".to_owned());
    };
    settings.check().map_err(|error| error.to_string())?;
    Ok(Flags {
        corpus,
        model,
        artifact,
        out,
        math,
        library,
        settings,
        stop_after_saves,
        fresh,
        poison,
        fail_in_save,
        stall,
    })
}

/// The line of the log: the seconds since the run began, then the message.
#[allow(clippy::print_stderr, reason = "a binary's progress log")]
fn logger() -> Log {
    let started = Instant::now();
    Arc::new(move |line| eprintln!("[{:7.0} s] {line}", started.elapsed().as_secs_f64()))
}

fn usage_error(message: &str) -> Outcome {
    Outcome {
        code: EXIT_USAGE,
        message: format!("{message}\n"),
    }
}

/// Runs `train-drafter` with the flags in `args`.
#[allow(
    clippy::disallowed_methods,
    reason = "a binary: its main thread loads the run and waits for it"
)]
pub(crate) fn run(args: &[String]) -> Outcome {
    let flags = match flags(args) {
        Ok(flags) => flags,
        Err(message) => return usage_error(&message),
    };
    let Some(library) = flags.library.clone().or_else(default_library) else {
        return usage_error("train-drafter needs --library on this platform");
    };
    let settings = match load_for_tool(&[], &process_env) {
        Ok(settings) => settings,
        Err(errors) => return usage_error(&errors.to_string()),
    };
    let rig = match start(&settings) {
        Ok(rig) => rig,
        Err(message) => {
            return Outcome {
                code: EXIT_RUN_FAILED,
                message: format!("{message}\n"),
            };
        }
    };
    let options = Options {
        corpus: flags.corpus,
        model: flags.model,
        artifact: flags.artifact,
        out: flags.out,
        settings: flags.settings,
        library,
        math: flags.math,
        stop_after_saves: flags.stop_after_saves,
        fresh: flags.fresh,
        poison: flags.poison,
        fail_in_save: flags.fail_in_save,
        stall: flags.stall,
    };
    let host = Host { runtime: rig.host() };
    let result = train(&options, &host, &logger());
    rig.stop();
    match result {
        Ok(summary) => Outcome {
            code: EXIT_OK,
            message: format!(
                "{}: best held-out accepted drafts {:.4}, {} state saves\n",
                if summary.stopped { "stopped" } else { "finished" },
                summary.best,
                summary.saves
            ),
        },
        Err(error) => Outcome {
            code: EXIT_RUN_FAILED,
            message: format!("train-drafter failed: {error}\n"),
        },
    }
}

fn start(settings: &Settings) -> Result<Rig, String> {
    Rig::start(settings)
}

#[cfg(test)]
#[path = "../tests/unit/train_drafter.rs"]
mod tests;
