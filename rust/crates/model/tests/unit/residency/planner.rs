use std::slice;

use euhedral_inference_cuda::launch::q3::{P2E2_EXPAND_LIMIT, linear_scratch_bytes, q3_byte_size};

use euhedral_inference_edrl::TensorDataType;

use super::*;

#[test]
fn a_plan_drafts_with_its_speculation_only_when_its_depth_is_above_zero() {
    for speculation in [Speculation::None, Speculation::Mtp, Speculation::Dflash2] {
        assert_eq!(drafts_with(0, speculation), Speculation::None, "{speculation:?}");
        assert_eq!(drafts_with(3, speculation), speculation, "{speculation:?}");
    }
}

/// The rows of a forced step size nothing unless they ask for more than one, and a pass holds as many of them as
/// the settings allow.
#[test]
fn forced_rows_size_the_passes_only_when_they_are_several() {
    let mut batching = BatchingSettings::default();
    assert_eq!(forced_rows_of(&batching), 0, "the default asks for nothing");
    batching.forced_rows = 1;
    assert_eq!(forced_rows_of(&batching), 0, "one row is the decode path");
    batching.forced_rows = 8;
    assert_eq!(forced_rows_of(&batching), 8);
    let (rows, parts) = pass_bounds(&batching, 4, 8);
    assert_eq!(parts, 4);
    assert_eq!(rows, 32.min(pass_rows_limit(&batching)));
}

fn nvfp4(shape: &[u64]) -> Placement {
    Placement {
        name: "object".to_string(),
        source: PlacementSource::Object,
        shape: shape.to_vec(),
        dtype: TensorDataType::Bf16,
        format: WeightFormat::Nvfp4,
        layout: WeightLayout::RowInterleavedNvfp4V1,
        file_offset: 0,
        bytes: 0,
        offset: 0,
        tier: Tier::Device,
    }
}

fn p2e2(name: &str, shape: &[u64]) -> Placement {
    Placement {
        name: name.to_string(),
        format: WeightFormat::Q3G64Fp16,
        layout: WeightLayout::RowSplitP2e2V1,
        ..nvfp4(shape)
    }
}

/// A compressed head over the expansion limit is run in chunks that grow as the rows shrink, so the plan covers
/// the scratch of a launch of any row count up to the head's rows, not only of the most rows; the largest head
/// that fits is sized for its whole expansion. The fused decode reads a head of few rows in place, so only the
/// exact kernels give it scratch there.
#[test]
fn a_compressed_head_over_the_expansion_limit_is_planned_for_every_launch_up_to_its_rows() {
    let width = 5120u32;
    let mut fits = 1024u32;
    while q3_byte_size(fits + 16, width) <= P2E2_EXPAND_LIMIT {
        fits += 16;
    }
    let largest = p2e2("text/draft_head", &[fits.into(), width.into()]);
    let over = p2e2("text/draft_head", &[u64::from(fits) + 16, width.into()]);
    let whole = q3_byte_size(fits, width);
    let needed = |out: u32, launch: u32, exact| linear_scratch_bytes(true, launch, width, out, true, Some(70), exact);
    for exact in [false, true] {
        for logits_rows in [1, 8, 9, 17, 18, 24, 64, 512] {
            let planned = grouped_scratch(slice::from_ref(&largest), 64, 8, logits_rows, Some(70), exact);
            assert!(
                exact || logits_rows > 8 || planned == 0,
                "{logits_rows} rows: no scratch for a decode"
            );
            assert!(
                !exact || planned >= whole,
                "{logits_rows} rows: {planned} for a head of {whole} bytes"
            );
            let chunked = grouped_scratch(slice::from_ref(&over), 64, 8, logits_rows, Some(70), exact);
            for launch in 1..=logits_rows as u32 {
                let wanted = needed(fits + 16, launch, exact);
                assert!(
                    chunked >= wanted,
                    "{logits_rows} rows, a launch of {launch}, exact {exact}: planned {chunked}, needed {wanted}"
                );
            }
            assert!(exact || logits_rows <= 8 || chunked > 0);
        }
    }
}

/// An artifact with no trellis objects has the native route's scratch as its first region: the largest of its
/// NVFP4 objects at the chunk's rows, which only the NVFP4 objects decide.
#[test]
fn the_native_scratch_is_the_largest_of_the_nvfp4_objects_and_nothing_else_decides_it() {
    let objects = [nvfp4(&[4096, 1024]), nvfp4(&[1024, 17_408]), nvfp4(&[8, 8, 8])];
    let target = skinny_target_ctas(70);
    let scratch = nvfp4_native_scratch(&objects, 512, target);
    assert_eq!(
        scratch,
        nvfp4_native_scratch_bytes(512, 1024, 4096, target).max(nvfp4_native_scratch_bytes(512, 17_408, 1024, target))
    );
    assert!(scratch > 0);
    assert!(nvfp4_native_scratch(&objects, 2048, target) > scratch);
    // Past 64 rows the skinny route's partials at 64 rows are larger than the tile route's scratch: a chunk of 65
    // rows is sized by them, as is the linear's own answer.
    let wide = [nvfp4(&[5120, 17_408])];
    let skinny = nvfp4_native_scratch_bytes(64, 17_408, 5120, target);
    assert!(skinny > nvfp4_native_scratch_bytes(65, 17_408, 5120, target));
    assert_eq!(nvfp4_native_scratch(&wide, 65, target), skinny);
    assert_eq!(nvfp4_native_scratch(&wide, 64, target), skinny);
    // A device that is not known is sized for the widest split.
    assert!(nvfp4_native_scratch(&objects, 8, u64::MAX) >= nvfp4_native_scratch(&objects, 8, target));
    let mut other = nvfp4(&[4096, 1024]);
    other.format = WeightFormat::Trellis;
    assert_eq!(nvfp4_native_scratch(&[other], 512, 140), 0);
    assert_eq!(nvfp4_native_scratch(&[], 512, 140), 0);
}

/// A model of 1550 device bytes with the whole cache on the device, and the same with a part of the cache
/// (250 bytes of the device's 400) moved to 300 bytes of pinned host pages.
fn layouts() -> (Layout, Layout) {
    let whole = Layout {
        weights: 1000,
        runtime_reserve: 100,
        scratch: 50,
        cache_device: 400,
        cache_host: 0,
        sequences: 1,
        extra_sequence_bytes: 0,
        staging_ring: 0,
        host_weights: 0,
        disk_window: 0,
    };
    let split = Layout {
        cache_device: 150,
        cache_host: 300,
        ..whole
    };
    (whole, split)
}

#[test]
fn the_whole_layout_is_chosen_whenever_the_device_holds_it() {
    let (whole, split) = layouts();
    assert_eq!(whole.device_bytes(), 1550);
    assert_eq!(split.device_bytes(), 1300);
    for host in [0, 300, u64::MAX] {
        for with_split in [None, Some(split)] {
            let budgets = Budgets { device: 1550, host };
            let Ok((layout, spills)) = decide(budgets, whole, with_split) else {
                panic!("the device holds the whole layout at host {host}");
            };
            assert!(!spills && layout.cache_host == 0 && layout.cache_device == 400);
        }
    }
}

#[test]
fn the_cache_spills_when_the_device_is_short_and_the_host_holds_the_pages() {
    let (whole, split) = layouts();
    for (device, host) in [(1549, 300), (1300, 300), (1300, u64::MAX), (u64::MAX - 1, u64::MAX)] {
        let Ok((layout, spilled)) = decide(Budgets { device, host }, whole, Some(split)) else {
            panic!("device {device}, host {host} holds the split layout");
        };
        let short = device < 1550;
        assert_eq!(spilled, short, "device {device}, host {host}");
        assert_eq!(layout.cache_host, if short { 300 } else { 0 });
    }
}

#[test]
fn a_refusal_reports_the_split_layout_only_when_the_host_holds_its_pages() {
    let (whole, split) = layouts();
    // The device is short of the split, the host holds its pages: the split's numbers are reported.
    let Err(reported) = decide(
        Budgets {
            device: 1299,
            host: 300,
        },
        whole,
        Some(split),
    ) else {
        panic!("1299 device bytes cannot hold the split layout");
    };
    assert_eq!((reported.cache_device, reported.cache_host), (150, 300));
    // The host is short of the pages by a byte: the whole layout's numbers are reported, whatever the device.
    for device in [0, 1300, 1549] {
        let Err(reported) = decide(Budgets { device, host: 299 }, whole, Some(split)) else {
            panic!("299 host bytes cannot hold the pages");
        };
        assert_eq!(
            (reported.cache_device, reported.cache_host),
            (400, 0),
            "device {device}"
        );
    }
    // With no split the whole layout is refused one byte short of it.
    let Err(reported) = decide(
        Budgets {
            device: 1549,
            host: u64::MAX,
        },
        whole,
        None,
    ) else {
        panic!("1549 device bytes cannot hold 1550");
    };
    assert_eq!(reported.cache_device, 400);
}

#[test]
fn a_need_above_the_cap_is_judged_against_the_budget_itself() {
    let (mut whole, _) = layouts();
    whole.runtime_reserve = u64::MAX / 4 + 1;
    let need = whole.device_bytes();
    for device in [u64::MAX, need] {
        assert!(
            decide(Budgets { device, host: u64::MAX }, whole, None).is_ok(),
            "device {device}"
        );
    }
    assert!(
        decide(
            Budgets {
                device: need - 1,
                host: u64::MAX
            },
            whole,
            None
        )
        .is_err()
    );
}

#[test]
fn unknown_budgets_do_not_overflow() {
    let whole = Layout {
        weights: 1 << 40,
        runtime_reserve: 1 << 30,
        scratch: 1 << 30,
        cache_device: 1 << 36,
        cache_host: 0,
        sequences: 1,
        extra_sequence_bytes: 0,
        staging_ring: 0,
        host_weights: 0,
        disk_window: 0,
    };
    let budgets = Budgets {
        device: u64::MAX,
        host: u64::MAX,
    };
    assert!(matches!(decide(budgets, whole, None), Ok((_, false))));
}
