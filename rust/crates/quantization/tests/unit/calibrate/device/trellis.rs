use std::sync::Mutex;

use super::*;

fn shape(n: u64, k: u64, bits: f64) -> Shape {
    Shape { n, k, bits }
}

#[test]
fn the_steps_are_the_distinct_shapes_and_the_layer_that_holds_most() {
    let layers = [
        vec![shape(4, 8, 3.0), shape(4, 8, 3.0)],
        vec![shape(4, 8, 3.0), shape(16, 8, 3.0), shape(4, 8, 4.0)],
    ];
    let (shapes, held, most) = steps(&layers, &[(2, 8)]).unwrap();
    // 4x8 at 3 bits twice is one shape; 4x8 at 4 bits and 16x8 are two more; the MTP shape has no Hessian.
    assert_eq!(shapes.len(), 4);
    assert!(shapes.contains(&(2, 8, f64::from(MTP_BITS).to_bits(), false)));
    assert!(shapes.contains(&(16, 8, 3.0f64.to_bits(), true)));
    // the second layer holds a gathered and a decoded copy of 32 + 128 + 32 weights, 2 bytes each.
    assert_eq!(held, 2 * 2 * (32 + 128 + 32));
    assert_eq!(most, 3);
}

#[test]
fn a_layer_with_more_linears_than_a_lane_pool_has_is_capped_and_a_model_with_none_has_one() {
    let many = [(0..12).map(|_| shape(4, 8, 3.0)).collect::<Vec<_>>()];
    assert_eq!(steps(&many, &[]).unwrap().2, MOST_LINEARS);
    assert_eq!(steps(&[], &[]).unwrap().2, 1);
}

#[test]
fn a_dimension_past_32_bits_is_refused() {
    assert!(steps(&[vec![shape(1 << 33, 8, 3.0)]], &[]).is_err());
    assert!(steps(&[], &[(2, 1 << 33)]).is_err());
}

#[test]
fn the_width_is_what_the_scarcer_memory_holds_after_the_layer_s_weights() {
    let peak = StepBytes { device: 10, pinned: 4 };
    // 100 device bytes less 30 held: 7 steps; 12 pinned bytes: 3 steps.
    assert_eq!(width_of(peak, (100, 30, 12), 8).unwrap(), 3);
    assert_eq!(width_of(peak, (100, 30, 1000), 5).unwrap(), 5);
}

#[test]
fn a_card_that_holds_no_step_is_refused_with_the_sizes() {
    let peak = StepBytes { device: 10, pinned: 4 };
    let refused = width_of(peak, (35, 30, 12), 8).unwrap_err().to_string();
    assert!(refused.contains("10 device and 4 pinned"), "{refused}");
    assert!(refused.contains("30"), "{refused}");
    assert!(
        width_of(peak, (20, 30, 12), 8).is_err(),
        "the weights alone fill the card"
    );
}

type Log = Arc<Mutex<Vec<String>>>;

fn log(events: &Log, event: &str) {
    events.lock().unwrap().push(event.to_owned());
}

fn outcome(events: &Log) -> Once<()> {
    let events = Arc::clone(events);
    single(Box::new(move |result| {
        log(&events, if result.is_ok() { "ended ok" } else { "ended failed" });
    }))
}

fn written_with(written: Result<(), CalibrateError>, listed: bool) -> Vec<String> {
    let events: Log = Arc::default();
    let (writing, listing, passing) = (Arc::clone(&events), Arc::clone(&events), Arc::clone(&events));
    written_layer(
        move |done| {
            log(&writing, "write");
            done(written);
        },
        move || {
            log(&listing, "list");
            listed
        },
        move |then| {
            log(&passing, "pass");
            end(&then, Ok(()));
        },
        outcome(&events),
    );
    events.lock().unwrap().clone()
}

#[test]
fn a_layer_is_written_then_listed_then_passed() {
    assert_eq!(written_with(Ok(()), true), ["write", "list", "pass", "ended ok"]);
}

#[test]
fn a_layer_that_failed_to_write_is_not_listed_and_has_no_pass() {
    let failed = written_with(Err(CalibrateError::Failed("disk".to_owned())), true);
    assert_eq!(failed, ["write", "ended failed"]);
}

#[test]
fn a_manifest_in_use_ends_the_layer_without_its_pass() {
    assert_eq!(written_with(Ok(()), false), ["write", "list", "ended failed"]);
}

#[test]
fn every_lane_is_given_back_and_the_first_failure_is_reported_after_all_were_freed() {
    let mut freed = Vec::new();
    let (returned, outcome) = reclaim_all(vec![0, 1, 2, 3], |lane: &mut i32| {
        freed.push(*lane);
        if *lane == 1 || *lane == 2 {
            Err(format!("lane {lane}"))
        } else {
            Ok(())
        }
    });
    assert_eq!(returned, [0, 1, 2, 3]);
    assert_eq!(freed, [0, 1, 2, 3]);
    let refused = outcome.unwrap_err().to_string();
    assert!(refused.contains("lane 1") && !refused.contains("lane 2"), "{refused}");
}

#[test]
fn lanes_that_all_freed_are_given_back_with_no_failure() {
    let (returned, outcome) = reclaim_all(vec![7, 8], |_: &mut i32| Ok::<(), String>(()));
    assert_eq!(returned, [7, 8]);
    assert!(outcome.is_ok());
}

#[test]
fn the_output_listing_leaves_out_the_heads_directory_and_keeps_the_source_as_given() {
    let manifest = ["a.safetensors", "heads/text/output_head.safetensors", "mtp.safetensors"]
        .map(str::to_owned)
        .to_vec();
    let source = ["config.json".to_owned()];
    let listing = listing_of(manifest, &source);
    assert_eq!(listing.out, ["a.safetensors", "mtp.safetensors"]);
    assert_eq!(listing.source, ["config.json"]);
}

type Listed = Arc<Mutex<Vec<Result<Vec<String>, CalibrateError>>>>;

#[test]
fn the_heads_files_are_listed_in_the_heads_directory_and_a_failure_passes_through() {
    let seen = Listed::default();
    let (first, second) = (Arc::clone(&seen), Arc::clone(&seen));
    listed_in_heads(Box::new(move |result| first.lock().unwrap().push(result)))(Ok(vec![
        "a".to_owned(),
        "b.json".to_owned(),
    ]));
    listed_in_heads(Box::new(move |result| second.lock().unwrap().push(result)))(Err(CalibrateError::Failed(
        "x".to_owned(),
    )));
    let mut seen = seen.lock().unwrap().drain(..).collect::<Vec<_>>().into_iter();
    assert_eq!(seen.next().unwrap().unwrap(), ["heads/a", "heads/b.json"]);
    assert!(seen.next().unwrap().is_err());
}
