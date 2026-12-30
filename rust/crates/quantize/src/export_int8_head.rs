//! Command line for the offline frozen Qwen4 INT8 head export.

use std::path::{Path, PathBuf};

use euhedral_inference_quantization::head_pack;

use crate::{EXIT_OK, EXIT_RUN_FAILED, EXIT_USAGE, Outcome};

pub(crate) const FLAGS: &str = "--artifact ARTIFACT --out PACK";

pub(crate) fn paths(args: &[String]) -> Result<(PathBuf, PathBuf), String> {
    let (mut artifact, mut out) = (None, None);
    let mut words = args.iter().map(String::as_str);
    while let Some(word) = words.next() {
        let (flag, inline) = word
            .split_once('=')
            .map_or((word, None), |(flag, value)| (flag, Some(value)));
        let slot = match flag {
            "--artifact" => &mut artifact,
            "--out" => &mut out,
            _ => return Err(format!("unknown flag '{flag}'")),
        };
        let value = inline
            .or_else(|| words.next())
            .filter(|value| !value.is_empty() && !value.starts_with("--"))
            .ok_or_else(|| format!("{flag} needs a path"))?;
        if slot.replace(PathBuf::from(value)).is_some() {
            return Err(format!("{flag} is given twice"));
        }
    }
    Ok((
        artifact.ok_or("--artifact is required")?,
        out.ok_or("--out is required")?,
    ))
}

fn export(artifact: &Path, out: &Path) -> Outcome {
    match head_pack::export(artifact, out) {
        Ok(pack) => Outcome {
            code: EXIT_OK,
            message: format!(
                "{}: {} bytes; source CRC32 {} SHA-256 {}; code CRC32 {} SHA-256 {}; scale CRC32 {} SHA-256 {}\n",
                out.display(),
                pack.bytes,
                pack.source.0,
                pack.source.1,
                pack.codes.0,
                pack.codes.1,
                pack.scales.0,
                pack.scales.1,
            ),
        },
        Err(error) => Outcome {
            code: EXIT_RUN_FAILED,
            message: format!(
                "cannot export INT8 head from {} to {}: {error}\n",
                artifact.display(),
                out.display()
            ),
        },
    }
}

pub(crate) fn run(args: &[String]) -> Outcome {
    let usage = || format!("usage: quantization export-int8-head {FLAGS}\n");
    if args == ["--help"] {
        return Outcome {
            code: EXIT_OK,
            message: usage(),
        };
    }
    match paths(args) {
        Ok((artifact, out)) => export(&artifact, &out),
        Err(error) => Outcome {
            code: EXIT_USAGE,
            message: format!("{error}\n{}", usage()),
        },
    }
}
