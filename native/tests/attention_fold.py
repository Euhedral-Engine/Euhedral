"""Launch of the folded FlashAttention-2 prefill (attention/nvfp4_prefill_fa2_fold.cuh) for the native tests: its
work items (one CTA each), its state bytes, and the counter reset before the kernel."""
import ctypes as C

P, U = C.c_uint64, C.c_uint
KT = 32  # fa2::KT, keys per tile
PIECE_TILES = 128  # fa2fold::kPieceTiles
STATE_FLOATS = 258  # fa2fold::kStateFloats
SHARED = 2 * 2 * 32 * 264 * 2  # fa2::kSharedBytes


def tiles_of(q, rows, length, start):
    """The key tiles of query tile q."""
    return (min(length, start + min(16 * (q + 1), rows)) + KT - 1) // KT


def items(rows, heads, length, start):
    """The (unit, piece) work items of a launch."""
    return heads * sum((tiles_of(q, rows, length, start) + PIECE_TILES - 1) // PIECE_TILES
                       for q in range((rows + 15) // 16))


def state_bytes(rows, heads, query_heads):
    """The counters, rounded up to 256 bytes, then each unit's fold state."""
    units = (rows + 15) // 16 * heads
    return (4 * (units + 1) + 255) // 256 * 256 + units * (query_heads // heads) * 16 * STATE_FLOATS * 4


def launch(gpu, state, kind, qp, gp, kt, vt, out, rows, query_heads, heads, length, start):
    """Resets the counters in `state` and runs the fold of `kind` ('nvfp4', 'fp8' or 'bf16'), one CTA per work item."""
    units = (rows + 15) // 16 * heads
    gpu.launch('euhedral_attention_prefill_fold_reset', (units + 256) // 256, [P(state), U(units)], block=256)
    gpu.launch('euhedral_attention_prefill_fold_' + kind, items(rows, heads, length, start),
               [P(qp), P(gp), P(kt), P(vt), P(out), P(state), U(rows), U(query_heads), U(heads), U(length), P(start)],
               block=32 * (query_heads // heads + 2), shared=SHARED)
