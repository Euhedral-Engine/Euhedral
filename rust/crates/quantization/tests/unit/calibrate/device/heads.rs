use std::collections::HashMap;

use super::super::staging::{HeadStaging, capacity_of};
use super::*;

/// The names each call reads in a checkpoint with these tensors; the stem and the output head use their object's
/// tensor, `projection` and `head`.
fn names_of(call: Call) -> Result<Vec<String>, CalibrateError> {
    match call {
        Call::Embedding => Ok(vec![EMBEDDING.to_owned()]),
        Call::FinalNorm => Ok(vec![FINAL_NORM.to_owned()]),
        Call::Stem => Ok(stem_names("projection")),
        Call::OutputHead => Ok(vec!["head".to_owned()]),
        Call::TrellisMtp => Ok(mtp_tensors()),
    }
}

fn sizes() -> HashMap<String, usize> {
    let mut sizes = HashMap::from([
        (EMBEDDING.to_owned(), 9000),
        (FINAL_NORM.to_owned(), 10),
        (EMBEDDING_NORM.to_owned(), 10),
        (HIDDEN_NORM.to_owned(), 10),
        (MTP_NORM.to_owned(), 10),
        ("projection".to_owned(), 5000),
        ("head".to_owned(), 9000),
    ]);
    sizes.extend(mtp_tensors().into_iter().map(|name| (name, 3000)));
    sizes
}

#[test]
fn every_call_a_run_makes_fits_the_staging_buffer_sized_for_the_run() {
    let sizes = sizes();
    for trellis in [false, true] {
        let groups = head_groups(trellis, names_of, |name| sizes.get(name).copied());
        let capacity = capacity_of(&groups).unwrap();
        let staging = HeadStaging::<Vec<u8>>::open_with(vec![0; capacity], capacity);
        for call in Call::ALL.into_iter().filter(|call| call.made_by(trellis)) {
            let wanted: Vec<usize> = names_of(call).unwrap().iter().map(|name| sizes[name]).collect();
            assert!(
                staging.lease(&wanted).is_ok(),
                "{call:?} is refused by the buffer of a {} run",
                if trellis { "trellis" } else { "GPTQ" }
            );
        }
    }
}

#[test]
fn a_run_is_sized_only_for_the_mtp_calls_it_makes() {
    let sizes = sizes();
    let gptq = head_groups(false, names_of, |name| sizes.get(name).copied());
    let trellis = head_groups(true, names_of, |name| sizes.get(name).copied());
    assert!(gptq.contains(&vec![9000, 10, 10, 10, 5000]), "the stem");
    assert!(
        !gptq.iter().any(|group| group.len() == 8),
        "no trellis MTP in a GPTQ run"
    );
    assert!(trellis.iter().any(|group| group.len() == 8), "the trellis MTP");
    assert!(
        !trellis.contains(&vec![9000, 10, 10, 10, 5000]),
        "no stem in a trellis run"
    );
}

#[test]
fn the_stem_parts_are_numbered_in_the_order_its_names_come() {
    let names = stem_names("projection");
    for (part, name) in [
        (StemPart::Table, EMBEDDING),
        (StemPart::EmbeddingNorm, EMBEDDING_NORM),
        (StemPart::HiddenNorm, HIDDEN_NORM),
        (StemPart::MtpNorm, MTP_NORM),
        (StemPart::Projection, "projection"),
    ] {
        assert_eq!(names[part as usize], name);
    }
}

#[test]
fn a_tensor_the_checkpoint_lacks_is_left_out_of_the_sizing() {
    let groups = head_groups(false, names_of, |name| (name != "head").then_some(7));
    assert!(
        groups.contains(&vec![]),
        "the output head's group is empty, not an error"
    );
}
