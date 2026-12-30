//! Command line for the lossless Qwen4 expert companion.

use euhedral_inference_quantization::compact_experts;

use crate::{EXIT_OK, EXIT_RUN_FAILED, EXIT_USAGE, Outcome, export_int8_head};

pub(crate) const FLAGS: &str = "--artifact ARTIFACT --out COMPANION";

pub(crate) fn run(args: &[String]) -> Outcome {
    let usage = || format!("usage: quantization export-compact-experts {FLAGS}\n");
    if args == ["--help"] {
        return Outcome {
            code: EXIT_OK,
            message: usage(),
        };
    }
    match export_int8_head::paths(args) {
        Ok((artifact, output)) => match compact_experts::export(&artifact, &output) {
            Ok(bytes) => Outcome {
                code: EXIT_OK,
                message: format!("{}: {bytes} bytes\n", output.display()),
            },
            Err(error) => Outcome {
                code: EXIT_RUN_FAILED,
                message: format!(
                    "cannot export compact experts from {} to {}: {error}\n",
                    artifact.display(),
                    output.display()
                ),
            },
        },
        Err(error) => Outcome {
            code: EXIT_USAGE,
            message: format!("{error}\n{}", usage()),
        },
    }
}
