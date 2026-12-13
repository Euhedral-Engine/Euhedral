use euhedral_inference_cuda::DevicePtr;
use euhedral_inference_cuda::launch::attention::{CausalShape, plan_causal};
use euhedral_inference_cuda::types::Modes;
use euhedral_inference_cuda::types::{DEFAULT_FUSED_VERIFY_FROM, Partials};

use super::*;

fn default_geometry(start: u64, rows: u64, group: u64) -> u64 {
    split_geometry(
        start,
        rows,
        group,
        KEY_HEADS,
        CacheFormat::Nvfp4,
        0,
        &DEFAULT_FUSED_VERIFY_FROM,
    )
}

#[test]
fn a_configured_table_moves_where_the_key_says_the_fused_verifier_runs() {
    // Rows 4, group 6: fused from 4096 keys by default, from 2048 under an earlier table, never under a late one.
    let mut early = DEFAULT_FUSED_VERIFY_FROM;
    early[4] = 2048;
    let mut never = DEFAULT_FUSED_VERIFY_FROM;
    never[4] = u32::MAX;
    let fused = |table: &[u32; FUSED_ROWS], last: u64| {
        split_geometry(last - 4, 4, GROUP, KEY_HEADS, CacheFormat::Nvfp4, 0, table) >> 16 == 1
    };
    assert!(!fused(&DEFAULT_FUSED_VERIFY_FROM, 3000));
    assert!(fused(&early, 3000));
    assert!(!fused(&early, 2047));
    assert!(fused(&DEFAULT_FUSED_VERIFY_FROM, 5000));
    assert!(!fused(&never, 5000));
}

type Change = (&'static str, fn(&mut CaptureKey));

const GROUP: u64 = 6;
const KEY_HEADS: u64 = 4;

fn key() -> CaptureKey {
    CaptureKey {
        view: View::Verify { rows: 4 },
        kind: QuantumKind::Verify,
        rows: 4,
        logits: 4,
        selects: true,
        copies_rows: None,
        seeds_draft: false,
        draft_seed: Some(0x10),
        draft_read: Some(1),
        draft_write: Some((2, 0x20)),
        writes_current_token: false,
        input_record: 1,
        token_from: Some(AllocationId(7)),
        row_exact: true,
        prompt: false,
        programmatic: true,
        split_geometry: 64,
        reserved_host_pages: [3, 5],
        replay_rows: vec![0, 2],
        buffer_generations: vec![AllocationId(1), AllocationId(2)],
    }
}

#[test]
fn the_two_halves_of_the_digest_differ() {
    let digest = key().digest();
    assert_ne!(digest >> 64, digest & u128::from(u64::MAX));
}

#[test]
fn equal_keys_have_equal_digests() {
    assert_eq!(key().digest(), key().clone().digest());
}

#[test]
fn changing_any_one_field_changes_the_digest() {
    let base = key().digest();
    let changes: Vec<Change> = vec![
        ("view", |k| k.view = View::Draft { rows: 4 }),
        ("view rows", |k| k.view = View::Verify { rows: 5 }),
        ("kind", |k| k.kind = QuantumKind::Draft),
        ("rows", |k| k.rows = 5),
        ("logits", |k| k.logits = 5),
        ("selects", |k| k.selects = false),
        ("copies_rows last", |k| k.copies_rows = Some(SelectedRows::Last)),
        ("copies_rows each", |k| k.copies_rows = Some(SelectedRows::Each)),
        ("seeds_draft", |k| k.seeds_draft = true),
        ("draft_seed", |k| k.draft_seed = Some(0x11)),
        ("draft_seed absent", |k| k.draft_seed = None),
        ("draft_read", |k| k.draft_read = Some(2)),
        ("draft_write slot", |k| k.draft_write = Some((3, 0x20))),
        ("draft_write address", |k| k.draft_write = Some((2, 0x21))),
        ("draft_write absent", |k| k.draft_write = None),
        ("writes_current_token", |k| k.writes_current_token = true),
        ("input_record", |k| k.input_record = 0),
        ("token_from", |k| k.token_from = Some(AllocationId(8))),
        ("token_from absent", |k| k.token_from = None),
        ("row_exact", |k| k.row_exact = false),
        ("prompt", |k| k.prompt = true),
        ("programmatic", |k| k.programmatic = false),
        ("split_geometry", |k| k.split_geometry = 65),
        ("reserved_host_pages first", |k| k.reserved_host_pages = [4, 5]),
        ("reserved_host_pages second", |k| k.reserved_host_pages = [3, 6]),
        ("replay_rows", |k| k.replay_rows = vec![0, 3]),
        ("buffer_generations", |k| {
            k.buffer_generations = vec![AllocationId(1), AllocationId(3)]
        }),
    ];
    for (name, change) in changes {
        let mut other = key();
        change(&mut other);
        assert_ne!(other.digest(), base, "{name}");
    }
}

#[test]
fn a_sampled_verification_is_keyed_apart_from_a_greedy_one_and_the_greedy_key_names_no_copy() {
    let greedy = key();
    assert!(
        greedy.selects && greedy.copies_rows.is_none(),
        "a greedy quantum selects on the device"
    );
    // A sampled verification copies every row to its readback and runs no argmax; its graph holds another readback.
    let mut sampled = key();
    sampled.selects = false;
    sampled.copies_rows = Some(SelectedRows::Each);
    sampled.buffer_generations.push(AllocationId(9));
    assert_ne!(sampled.digest(), greedy.digest());
    // Two readbacks are two graphs: the launch bakes the address in.
    let mut other = sampled.clone();
    other.buffer_generations.pop();
    other.buffer_generations.push(AllocationId(10));
    assert_ne!(sampled.digest(), other.digest());
    // A decode that copies its last row is not a verification that copies each.
    let mut decode = sampled.clone();
    decode.copies_rows = Some(SelectedRows::Last);
    assert_ne!(sampled.digest(), decode.digest());
}

#[test]
fn a_prompt_context_update_is_keyed_apart_from_a_decode_one_of_the_same_rows() {
    let mut decode = key();
    decode.view = View::Context { rows: 3 };
    decode.kind = QuantumKind::Context;
    decode.rows = 3;
    let mut prompt = decode.clone();
    prompt.prompt = true;
    assert_ne!(prompt, decode);
    assert_ne!(prompt.digest(), decode.digest());
}

#[test]
fn variable_length_parts_do_not_run_into_each_other() {
    let mut a = key();
    a.replay_rows = vec![1, 2];
    a.buffer_generations = vec![AllocationId(3)];
    let mut b = key();
    b.replay_rows = vec![1];
    b.buffer_generations = vec![AllocationId(2), AllocationId(3)];
    assert_ne!(a.digest(), b.digest());
}

#[test]
fn the_split_counts_change_every_48_positions_below_2048_keys() {
    let mut changes = Vec::new();
    let mut previous = default_geometry(0, 1, GROUP);
    assert_eq!(previous, 1 << 8, "one key, one split of 48");
    for start in 1..2047u64 {
        let geometry = default_geometry(start, 1, GROUP);
        if geometry != previous {
            changes.push(start);
            previous = geometry;
        }
    }
    assert_eq!(changes.len(), 42, "43 values in all");
    assert!(changes.iter().all(|start| start % 48 == 0), "{changes:?}");
    assert_eq!(changes[0], 48);
    assert_eq!(previous, 43 << 8, "2047 keys take 43 splits of 48");
}

#[test]
fn the_split_counts_are_constant_from_2048_keys() {
    let wanted = default_geometry(2047, 1, GROUP);
    assert_eq!(
        wanted, 64,
        "no span below, 64 of 32 keys, and one row never takes the fused verifier"
    );
    for start in (2047..140_000u64).step_by(7) {
        assert_eq!(default_geometry(start, 1, GROUP), wanted, "{start}");
    }
    for rows in 2..=8u64 {
        // Past every fused threshold the key is constant too.
        let beyond = default_geometry(131_000, rows, GROUP);
        assert_eq!(beyond, default_geometry(100_000, rows, GROUP), "{rows} rows");
        assert_eq!(beyond & 0xffff, 64, "{rows} rows");
    }
}

/// The fused-kernel thresholds and the tiles of rows x 6 query heads per KV head.
#[test]
fn the_fused_verifier_choice_flips_at_its_thresholds_for_two_to_eight_rows() {
    let thresholds = [
        (2u64, 49152u64),
        (3, 16384),
        (4, 4096),
        (5, 2048),
        (6, 16384),
        (7, 16384),
        (8, 12288),
    ];
    for (rows, from) in thresholds {
        let mut flips = Vec::new();
        let mut previous = default_geometry(2047, rows, GROUP) >> 16;
        assert_eq!(previous, u64::from(from <= 2047 + rows), "{rows} rows");
        for start in 2048..70_000u64 {
            let fused = default_geometry(start, rows, GROUP) >> 16;
            if fused != previous {
                flips.push(start);
                previous = fused;
            }
        }
        // The last row reaches `from` keys at start + rows = from.
        let expected = if from > 2047 + rows {
            vec![from - rows]
        } else {
            Vec::new()
        };
        assert_eq!(
            flips, expected,
            "{rows} rows flip where the last row reaches {from} keys"
        );
        assert_eq!(previous, 1, "{rows} rows end on the fused verifier");
    }
    // One row has no fused verifier, and a group of more than 8 has no GQA kernel at all.
    assert_eq!(default_geometry(60_000, 1, GROUP) >> 16, 0);
    assert_eq!(default_geometry(60_000, 4, 9) >> 16, 0);
}

#[test]
fn rows_that_cross_2048_keys_have_both_counts() {
    // 2044 + 5 reaches 2049 keys: 5 rows serve the fused verifier from 2048 keys.
    assert_eq!(default_geometry(2044, 5, GROUP), 1 << 16 | 43 << 8 | 64);
    // A group wider than 8 never takes the 32-key spans.
    assert_eq!(default_geometry(5000, 1, 9), 64 << 8);
}

#[test]
fn the_key_names_the_split_count_one_wave_of_the_device_holds() {
    let geometry = |start, rows, sm_count| {
        split_geometry(
            start,
            rows,
            GROUP,
            KEY_HEADS,
            CacheFormat::Nvfp4,
            sm_count,
            &DEFAULT_FUSED_VERIFY_FROM,
        ) & 0xff
    };
    // One wave of 170 multiprocessors over 4 key heads, whatever the rows (one row included).
    assert_eq!(geometry(4000, 7, 170), 42);
    assert_eq!(geometry(4000, 4, 170), 42);
    assert_eq!(geometry(4000, 1, 170), 42);
    // Short rows keep one split per 32 keys, and no device information keeps the cap.
    assert_eq!(geometry(2100, 7, 170), 42);
    assert_eq!(geometry(2049, 7, 8), 2);
    assert_eq!(geometry(4000, 7, 0), 64);
}

#[test]
fn the_key_names_the_split_count_the_planner_launches_for_each_cache_format() {
    // SAFETY: the planner only puts these addresses into launch arguments; it never reads or writes them.
    let address = |value: u64| unsafe { DevicePtr::from_raw(value) };
    let planned = |format: CacheFormat, rows: u32, start: u64| {
        let shape = CausalShape {
            query_key: address(0x1000),
            gate: address(0x2000),
            keys: address(0x3000),
            values: address(0x4000),
            output: address(0x5000),
            scratch: address(0x6000),
            position: address(0x7000),
            partials: Partials::NONE,
            rows,
            query_heads: GROUP as u32 * KEY_HEADS as u32,
            key_heads: KEY_HEADS as u32,
            head_dim: 256,
            cache_length: 100_000,
            start,
        };
        let mut launches = Vec::new();
        plan_causal(
            format,
            &shape,
            Modes {
                row_exact: false,
                exact_numerics: false,
                prompt: false,
            },
            170,
            &mut |launch| launches.push(launch),
        )
        .unwrap();
        let gqa = launches
            .iter()
            .find(|launch| launch.kernel.name().contains("gqa"))
            .unwrap();
        u64::from(gqa.grid[0]) / KEY_HEADS
    };
    for format in [CacheFormat::Nvfp4, CacheFormat::Bf16] {
        for rows in [1, 3] {
            let key = split_geometry(4000, rows, GROUP, KEY_HEADS, format, 170, &DEFAULT_FUSED_VERIFY_FROM) & 0xff;
            assert_eq!(key, planned(format, rows as u32, 4000), "{format:?}, {rows} rows");
        }
    }
}

#[test]
fn a_quantum_with_no_cache_attention_is_keyed_the_same_at_every_position() {
    for rows in [1, 8] {
        let wanted = keyed_split_geometry(None, 0, rows, GROUP, KEY_HEADS, 0, &DEFAULT_FUSED_VERIFY_FROM);
        for start in [1, 47, 48, 2047, 9000, 131_000] {
            assert_eq!(
                keyed_split_geometry(None, start, rows, GROUP, KEY_HEADS, 0, &DEFAULT_FUSED_VERIFY_FROM),
                wanted,
                "{rows} rows at {start}"
            );
        }
    }
    assert_eq!(
        keyed_split_geometry(
            Some(CacheFormat::Nvfp4),
            100,
            1,
            GROUP,
            KEY_HEADS,
            0,
            &DEFAULT_FUSED_VERIFY_FROM
        ),
        default_geometry(100, 1, GROUP)
    );
}

#[test]
fn replay_rows_compare_without_their_trailing_zeros() {
    assert_eq!(trimmed(&[0, 3, 0, 0]), vec![0, 3]);
    assert_eq!(trimmed(&[0, 0]), Vec::<u32>::new());
    assert_eq!(trimmed(&[]), Vec::<u32>::new());
}
