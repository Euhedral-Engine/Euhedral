//! The `generate` command: the artifact answers chat prompts, and the answers are written as the drafter's training
//! corpus: tokens, the base model's greedy choice at each position, and the hidden of every row the model ran.

use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use euhedral_inference_engine::EngineRuntime;
use euhedral_inference_eval::generate::run::{Answerer, Options, start};
use euhedral_inference_eval::generate::{PROMPT_TOKENS, Prompt, Summary, prompt};
use euhedral_inference_eval::reference::read_tokenizer;
use euhedral_inference_quantization::corpus::{self, Writer};
use euhedral_inference_settings::{Auto, ByteSize, ModelSettings, Settings, load_file, process_env};

use crate::flags_common::LONGEST_RUN;
use crate::flags_common::default_library;
use crate::rig::Rig;
use crate::{EXIT_OK, EXIT_RUN_FAILED, EXIT_USAGE, Outcome};

/// The tokens of an answer when `--max-tokens` is not given.
const DEFAULT_MAX_TOKENS: usize = 4096;
/// The prompts answered at once when `--batch` is not given.
const DEFAULT_BATCH: usize = 12;
/// The most prompts answered at once.
const MOST_BATCH: usize = 32;
/// The share of prompts answered greedily when `--greedy-fraction` is not given.
const DEFAULT_GREEDY_FRACTION: f64 = 0.25;
/// What the command line accepts, for the message that refuses another option.
const OPTIONS: &str = "--artifact, --tokenizer (a checkpoint directory or an artifact), --out, --prompts (repeatable), \
--max-tokens, --batch, --greedy-fraction, --limit, --host-mib, --workers, --config, --library (or --cuda-library)";

#[derive(Debug)]
struct Flags {
    artifact: PathBuf,
    tokenizer: PathBuf,
    out: PathBuf,
    prompts: Vec<PathBuf>,
    /// The tokens of an answer the model runs; the answer holds one more.
    max_tokens: usize,
    /// Prompts answered at once.
    batch: usize,
    greedy_fraction: f64,
    /// The most prompts to answer in this run, over all the files; 0 is no limit.
    limit: usize,
    config: Option<PathBuf>,
    library: Option<PathBuf>,
    /// Host memory for host-backed weights, in MiB; unset leaves the engine to size it.
    host_mib: Option<u64>,
    /// Workers taking host work at once; unset keeps the engine's default.
    workers: Option<u32>,
}

fn flags(args: &[String]) -> Result<Flags, String> {
    let (mut artifact, mut tokenizer, mut out, mut prompts) = (None, None, None, Vec::new());
    let (mut max_tokens, mut batch, mut greedy_fraction, mut limit) =
        (DEFAULT_MAX_TOKENS, DEFAULT_BATCH, DEFAULT_GREEDY_FRACTION, 0);
    let (mut config, mut library, mut host_mib, mut workers) = (None, None, None, None);
    let mut rest = args.iter();
    while let Some(arg) = rest.next() {
        let value = rest.next().ok_or_else(|| format!("{arg} needs a value"))?;
        let number = || {
            value
                .parse::<usize>()
                .map_err(|_| format!("{arg} needs a whole number"))
        };
        match arg.as_str() {
            "--artifact" => artifact = Some(PathBuf::from(value)),
            "--tokenizer" => tokenizer = Some(PathBuf::from(value)),
            "--out" => out = Some(PathBuf::from(value)),
            "--prompts" => prompts.push(PathBuf::from(value)),
            "--max-tokens" => max_tokens = number()?,
            "--batch" => batch = number()?,
            "--greedy-fraction" => {
                greedy_fraction = value.parse().map_err(|_| format!("{arg} needs a number"))?;
            }
            "--limit" => limit = number()?,
            "--config" => config = Some(PathBuf::from(value)),
            "--cuda-library" | "--library" => library = Some(PathBuf::from(value)),
            "--host-mib" => host_mib = Some(number()?.try_into().map_err(|_| format!("{arg} is too large"))?),
            "--workers" => workers = Some(number()?.try_into().map_err(|_| format!("{arg} is too large"))?),
            other => return Err(format!("unknown generate option {other}; the options are {OPTIONS}")),
        }
    }
    let (Some(artifact), Some(out)) = (artifact, out) else {
        return Err("generate needs --artifact, --out and at least one --prompts".to_owned());
    };
    if prompts.is_empty() {
        return Err("generate needs --artifact, --out and at least one --prompts".to_owned());
    }
    if !(1..=MOST_BATCH).contains(&batch) {
        return Err(format!("--batch is 1 to {MOST_BATCH} sequences"));
    }
    if max_tokens < 1 {
        return Err("--max-tokens needs a positive number".to_owned());
    }
    if !(0.0..=1.0).contains(&greedy_fraction) {
        return Err("--greedy-fraction is a share, 0 to 1".to_owned());
    }
    if host_mib == Some(0) || workers == Some(0) {
        return Err("--host-mib and --workers need a positive number".to_owned());
    }
    Ok(Flags {
        tokenizer: tokenizer.unwrap_or_else(|| artifact.clone()),
        artifact,
        out,
        prompts,
        max_tokens,
        batch,
        greedy_fraction,
        limit,
        config,
        library,
        host_mib,
        workers,
    })
}

/// The engine's settings for a run: the file `config` names, or the defaults, with the artifact, a context that holds
/// the longest prompt and answer, a sequence for each prompt in flight and no prefix cache, which prompts that start
/// fresh do not use.
fn settings(flags: &Flags) -> Result<Settings, String> {
    let model = ModelSettings {
        artifact: flags.artifact.clone(),
        name: flags
            .artifact
            .file_stem()
            .map_or_else(|| "model".to_owned(), |stem| stem.to_string_lossy().into_owned()),
    };
    let mut settings = match &flags.config {
        None => Settings::with_model(model.clone()),
        Some(path) => load_file(path, &process_env).map_err(|errors| format!("{}: {errors}", path.display()))?,
    };
    settings.model = model;
    // The prompt, the answer's run tokens and the one it chose and never ran.
    let context = PROMPT_TOKENS + flags.max_tokens + 1;
    settings.context.max_tokens = u32::try_from(context.next_multiple_of(512))
        .map_err(|_| format!("--max-tokens {} is too large", flags.max_tokens))?;
    settings.prefix_cache.size = ByteSize::mib(0);
    settings.batching.max_sequences = u32::try_from(flags.batch).map_err(|_| "--batch is too large".to_owned())?;
    if let Some(mib) = flags.host_mib {
        settings.memory.host_weights_limit = Auto::Value(ByteSize::mib(mib));
    }
    if let Some(workers) = flags.workers {
        settings.host.task_parallelism = workers;
    }
    Ok(settings)
}

/// Adds the prompts of one file to `chosen`, in order: those whose id is not in `seen` (the corpus's and the earlier
/// ones), up to `limit` in all (0: no limit). Refuses a prompt that is too long for the context. Returns whether
/// `chosen` is full.
fn choose(
    chosen: &mut Vec<Prompt>,
    seen: &mut HashSet<String>,
    prompts: Vec<Prompt>,
    limit: usize,
) -> Result<bool, String> {
    for prompt in prompts {
        if limit > 0 && chosen.len() >= limit {
            return Ok(true);
        }
        if seen.contains(&prompt.id) {
            continue;
        }
        if prompt.tokens.len() > PROMPT_TOKENS {
            return Err(format!(
                "prompt {} has {} tokens; the most is {PROMPT_TOKENS}",
                prompt.id,
                prompt.tokens.len()
            ));
        }
        seen.insert(prompt.id.clone());
        chosen.push(prompt);
    }
    Ok(limit > 0 && chosen.len() >= limit)
}

fn failed(message: String) -> Outcome {
    Outcome {
        code: EXIT_RUN_FAILED,
        message: format!("{message}\n"),
    }
}

/// Answers `prompts` on `runtime` into the corpus the flags name, on `rig`'s host.
fn answered(
    rig: &Rig,
    runtime: &Arc<EngineRuntime>,
    flags: &Flags,
    settings: &Settings,
    prompts: Vec<Prompt>,
    stops: Vec<u32>,
) -> Result<Summary, String> {
    let max_tokens = u32::try_from(flags.max_tokens).map_err(|_| "--max-tokens does not fit".to_owned())?;
    let (hidden, vocabulary) = (runtime.config().hidden_size, runtime.config().vocab_size);
    let writer = Writer::open(&flags.out, hidden, Arc::clone(rig.io()))
        .map_err(|error| format!("{}: {error}", flags.out.display()))?;
    let answers: Arc<dyn Answerer> = Arc::clone(runtime) as Arc<dyn Answerer>;
    let ended = start(
        rig.host(),
        answers,
        writer,
        prompts,
        Options {
            max_tokens,
            greedy_fraction: flags.greedy_fraction,
            batch: flags.batch,
            sampling: settings.sampling,
            stops,
            vocabulary,
        },
    );
    ended
        .wait(LONGEST_RUN)
        .map_err(|_| "the run did not finish in time".to_owned())
        .and_then(|ended| ended.map_err(|error| error.to_string()))
}

/// Runs `generate` with the flags in `args`.
#[allow(
    clippy::disallowed_methods,
    reason = "a binary: its main thread reads the prompts and waits for the run"
)]
pub(crate) fn run(args: &[String]) -> Outcome {
    let flags = match flags(args) {
        Ok(flags) => flags,
        Err(message) => {
            return Outcome {
                code: EXIT_USAGE,
                message: format!("{message}\n"),
            };
        }
    };
    let Some(library) = flags.library.clone().or_else(default_library) else {
        return Outcome {
            code: EXIT_USAGE,
            message: "generate needs --cuda-library on this platform\n".to_owned(),
        };
    };
    let settings = match settings(&flags) {
        Ok(settings) => settings,
        Err(message) => return failed(message),
    };
    let tokenizer = match read_tokenizer(&flags.tokenizer) {
        Ok(tokenizer) => tokenizer,
        Err(message) => return failed(format!("{}: {message}", flags.tokenizer.display())),
    };
    let mut seen: HashSet<String> = match corpus::entries(&flags.out) {
        Ok(entries) => entries.into_iter().map(|entry| entry.id).collect(),
        Err(error) => return failed(format!("{}: {error}", flags.out.display())),
    };
    let done = seen.len();
    let mut prompts = Vec::new();
    for file in &flags.prompts {
        let source = file.display().to_string();
        let read = fs::read_to_string(file)
            .map_err(|error| format!("{source}: {error}"))
            .and_then(|text| prompt::read(&text, &source, &tokenizer));
        match read.and_then(|read| choose(&mut prompts, &mut seen, read, flags.limit)) {
            Ok(false) => {}
            Ok(true) => break,
            Err(message) => return failed(message),
        }
    }
    let mut message = format!("{} prompts to answer, {done} done\n", prompts.len());
    if prompts.is_empty() {
        return Outcome { code: EXIT_OK, message };
    }
    let stops = tokenizer.eos_ids().to_vec();
    drop(tokenizer);
    let (owner, waiting) = EngineRuntime::start(&settings, &library);
    let runtime = match waiting.wait(LONGEST_RUN) {
        Ok(Ok(runtime)) => runtime,
        Ok(Err(error)) => return failed(format!("the engine did not load: {error}")),
        Err(_) => return failed("the engine did not finish loading".to_owned()),
    };
    let rig = Rig::over(runtime.host());
    let result = answered(&rig, &runtime, &flags, &settings, prompts, stops);
    rig.stop();
    let shutdown = owner
        .shutdown(runtime)
        .err()
        .map_or_else(String::new, |error| format!("shutdown: {error}\n"));
    let mut outcome = match result {
        Ok(summary) => {
            message.push_str(&format!(
                "answered {} prompts ({} answer tokens) into {}\n",
                summary.answered,
                summary.tokens,
                flags.out.display()
            ));
            Outcome { code: EXIT_OK, message }
        }
        Err(why) => failed(why),
    };
    outcome.message.push_str(&shutdown);
    outcome
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "a test: a failed unwrap is the failure")]
#[path = "../tests/unit/generate.rs"]
mod tests;
