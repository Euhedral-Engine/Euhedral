#!/usr/bin/env python3
"""Convert a Qwen3.8-Flash-Next or NVIDIA Qwen4-35B MoE checkpoint to an EDRL version 3 artifact.

The checkpoint is already NVFP4 (E2M1 codes, E4M3 block scales, FP32 global scales); nothing is quantized again.
Every code, scale and global scale is copied into the artifact's runtime objects: fixed tensors in the row-split
NVFP4 layout, routed experts as one contiguous record each in per-layer expert banks, n-gram embedding rows
interleaved with their scales. Qwen4 MoE text imports preserve BF16 fixed tensors, separate FP8 PLE rows from their
shared scale, and fuse routed gate/up rows only after validating their scale equality. The Qwen4 tokenizer data is
written beside the artifact in ARTIFACT.edrl.tokenizer. See docs/flash-next/FLASH_NEXT_ARTIFACT.md.

    convert_flash_next.py convert CHECKPOINT_DIR ARTIFACT.edrl [--jobs N] [--force] [--include-draft]
    convert_flash_next.py verify  ARTIFACT.edrl [--checkpoint CHECKPOINT_DIR] [--jobs N]

`convert` is restartable (ARTIFACT.edrl.partial and ARTIFACT.edrl.progress hold the work done so far), writes the
header last, and ends with ARTIFACT.edrl.manifest.json. `verify` checks every range's CRC-32 and, with
--checkpoint, every byte against the checkpoint.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from euhedral_artifacts.qwen4_edrl import convert, verify  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    convert_parser = commands.add_parser("convert")
    convert_parser.add_argument("checkpoint", type=Path)
    convert_parser.add_argument("artifact", type=Path)
    convert_parser.add_argument("--jobs", type=int, default=4)
    convert_parser.add_argument("--force", action="store_true")
    convert_parser.add_argument("--include-draft", action="store_true", help="include the optional Qwen4 BF16 draft")
    verify_parser = commands.add_parser("verify")
    verify_parser.add_argument("artifact", type=Path)
    verify_parser.add_argument("--checkpoint", type=Path)
    verify_parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args(argv)
    try:
        if args.command == "convert":
            result = convert(args.checkpoint, args.artifact, args.jobs, args.force, include_draft=args.include_draft)
        else:
            result = verify(args.artifact, args.checkpoint, args.jobs)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
